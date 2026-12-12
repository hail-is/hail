import http
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import gidgethub
import yaml

from ci.events import (
    ERROR_EVENTS,
    MAX_MESSAGE_LENGTH,
    CIEvent,
    error_condition,
    is_error,
    record_event,
    truncate_message,
)
from ci.github import PR, describe_exception
from hailtop.utils import CalledProcessError

SQL_DIR = Path(__file__).parent.parent / 'sql'
OPENAPI_PATH = Path(__file__).parent.parent / 'ci' / 'templates' / 'openapi.yaml'


def test_event_values_fit_the_column():
    m = re.search(r'event VARCHAR\((\d+)\) NOT NULL', (SQL_DIR / 'estimated-current.sql').read_text())
    assert m is not None
    assert all(len(e.value) <= int(m.group(1)) for e in CIEvent)


def test_openapi_event_enum_matches_python_enum():
    spec = yaml.safe_load(OPENAPI_PATH.read_text())
    assert spec['components']['schemas']['CIEvent']['properties']['event']['enum'] == [e.value for e in CIEvent]


def test_is_error_counts_failure_events_and_failed_deploys():
    assert is_error('update_failed', None)
    assert is_error('merge_expired', 'whatever')
    assert is_error('deploy_finished', 'failure')
    assert is_error('batch_callback_failed', 'batch not found')
    assert not is_error('deploy_finished', 'success')
    assert not is_error('build_started', None)
    assert not is_error('deploy_failure_alerted', None)


def test_error_condition_lists_every_error_event():
    sql, args = error_condition()
    assert sql.count('%s') == len(args)
    assert set(args[: len(ERROR_EVENTS)]) == {e.value for e in ERROR_EVENTS}
    assert args[len(ERROR_EVENTS) :] == ['deploy_finished', 'failure']


def test_truncate_message_keeps_short_messages():
    assert truncate_message('short') == 'short'


def test_truncate_message_keeps_the_tail():
    message = 'head' + 'x' * MAX_MESSAGE_LENGTH + 'tail'
    truncated = truncate_message(message)
    assert len(truncated) == MAX_MESSAGE_LENGTH
    assert truncated.startswith('[truncated]')
    assert truncated.endswith('tail')


async def test_record_event_swallows_failures():
    db = MagicMock()
    db.execute_insertone = AsyncMock(side_effect=RuntimeError('db down'))
    await record_event(db, CIEvent.CI_STARTED, message='hello')
    db.execute_insertone.assert_awaited_once()


def test_describe_exception_includes_process_output():
    e = CalledProcessError(['git', 'merge'], 1, (b'Auto-merging foo', b'CONFLICT (content): Merge conflict in foo'))
    message = describe_exception(e)
    assert 'status 1' in message
    assert 'Auto-merging foo' in message
    assert 'CONFLICT (content)' in message


def test_describe_exception_other_exceptions():
    assert describe_exception(ValueError('bad build.yaml')) == 'ValueError: bad build.yaml\n'


def _make_pr():
    target_branch = MagicMock()
    target_branch.branch.short_str.return_value = 'hail-is/hail:main'
    target_branch.sha = 'cafef00d'
    with patch('ci.github.TRACKED_PRS'):
        return PR(
            number=123,
            title='Test PR',
            body='',
            source_branch=MagicMock(),
            source_sha='deadbeef',
            target_branch=target_branch,
            author='testuser',
            assignees=set(),
            reviewers=set(),
            labels=set(),
            developers=[],
        )


async def test_request_build_records_reason_changes_only():
    pr = _make_pr()
    with patch('ci.github.record_event', new_callable=AsyncMock) as record:
        await pr.request_build(MagicMock(), 'new commit deadbeef')
        await pr.request_build(MagicMock(), 'new commit deadbeef')
        await pr.request_build(MagicMock(), 'retry by someone')
    assert pr.pending_build_reason == 'retry by someone'
    assert [c.args[1] for c in record.await_args_list] == [CIEvent.BUILD_REQUESTED, CIEvent.BUILD_REQUESTED]
    assert [c.kwargs['message'] for c in record.await_args_list] == ['new commit deadbeef', 'retry by someone']


async def test_request_build_does_not_record_unknown():
    pr = _make_pr()
    pr.pending_build_reason = 'initial build'
    with patch('ci.github.record_event', new_callable=AsyncMock) as record:
        await pr.request_build(MagicMock(), 'unknown')
    assert pr.pending_build_reason == 'unknown'
    record.assert_not_awaited()


async def test_merge_success_records_requested_then_succeeded():
    pr = _make_pr()
    gh = MagicMock()
    gh.put = AsyncMock(return_value={'status': 'merged'})
    with patch('ci.github.record_event', new_callable=AsyncMock) as record:
        assert await pr.merge(MagicMock(), gh) == ('merged', None)
    assert [c.args[1] for c in record.await_args_list] == [CIEvent.MERGE_REQUESTED, CIEvent.MERGE_SUCCEEDED]
    assert record.await_args_list[0].kwargs['target_sha'] == 'cafef00d'


async def test_merge_failure_records_github_error():
    pr = _make_pr()
    gh = MagicMock()
    gh.put = AsyncMock(side_effect=gidgethub.BadRequest(http.HTTPStatus(405), 'Base branch was modified'))
    with patch('ci.github.record_event', new_callable=AsyncMock) as record:
        assert await pr.merge(MagicMock(), gh) == ('failed', None)
    assert [c.args[1] for c in record.await_args_list] == [CIEvent.MERGE_REQUESTED, CIEvent.MERGE_FAILED]
    assert record.await_args_list[1].kwargs['message'] == '405 BadRequest: Base branch was modified'


async def test_merge_pending_records_only_requested():
    pr = _make_pr()
    gh = MagicMock()
    gh.put = AsyncMock(return_value={'status': 'pending', 'details': {'uuid': 'u1'}})
    with patch('ci.github.record_event', new_callable=AsyncMock) as record:
        assert await pr.merge(MagicMock(), gh) == ('pending', 'u1')
    assert [c.args[1] for c in record.await_args_list] == [CIEvent.MERGE_REQUESTED]


def _finished_batch(batch_id: int, state: str):
    batch = MagicMock()
    batch.id = batch_id
    batch.attributes = {'target_sha': 'cafef00d'}
    batch.status = AsyncMock(return_value={'state': state, 'complete': True, 'time_completed': '2026-11-12T10:00:00Z'})
    return batch


def _batch_client(*batches):
    async def list_batches(_query):
        for b in batches:
            yield b

    client = MagicMock()
    client.list_batches = list_batches
    return client


async def test_update_batch_records_build_finished_once():
    pr = _make_pr()
    db = MagicMock()
    db.select_and_fetchone = AsyncMock(return_value=None)
    client = _batch_client(_finished_batch(7, 'success'))
    with (
        patch.object(pr, 'is_invalidated_batch', AsyncMock(return_value=False)),
        patch('ci.github.record_event', new_callable=AsyncMock) as record,
    ):
        await pr._update_batch(client, db)
        await pr._update_batch(client, db)
    assert pr.build_state == 'success'
    assert [c.args[1] for c in record.await_args_list] == [CIEvent.BUILD_FINISHED]
    assert record.await_args_list[0].kwargs['batch_id'] == 7
    assert record.await_args_list[0].kwargs['message'].startswith('success')


async def test_update_batch_skips_build_finished_already_recorded():
    # e.g. CI restarted after the build finished
    pr = _make_pr()
    db = MagicMock()
    db.select_and_fetchone = AsyncMock(return_value={'1': 1})
    with (
        patch.object(pr, 'is_invalidated_batch', AsyncMock(return_value=False)),
        patch('ci.github.record_event', new_callable=AsyncMock) as record,
    ):
        await pr._update_batch(_batch_client(_finished_batch(7, 'failure')), db)
    assert pr.build_state == 'failure'
    record.assert_not_awaited()
