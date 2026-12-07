"""Unit tests for _fetch_pr_github_data and PR._apply_github_data.

These mock out the GitHub API client so no network access is needed.
"""

import http
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import gidgethub
import pytest

from ci.events import CIEvent
from ci.github import (
    PR,
    FQBranch,
    GitHubCallFailed,
    GraphQLRateLimit,
    Repo,
    Review,
    ReviewRequest,
    WatchedBranch,
    _fetch_pr_github_data,
    _PrGithubData,
    describe_exception,
)
from ci.utils import GithubStatus

# ── Mock helpers ─────────────────────────────────────────────────────────────


class MockGH:
    """Records calls and returns pre-canned responses in order, raising any that are exceptions."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0
        self.queries: list = []

    async def post(self, url: str, *, data: Any) -> Any:  # pylint: disable=unused-argument
        assert self.call_count < len(self._responses), (
            f'Unexpected API call #{self.call_count + 1} (only {len(self._responses)} response(s) queued)'
        )
        response = self._responses[self.call_count]
        self.call_count += 1
        self.queries.append(data['query'])
        if isinstance(response, BaseException):
            raise response
        return response


def graphql_response(pr_data_by_number: dict, *, rate_limit=None) -> dict:
    data: dict = {"repository": {f"pr_{n}": data for n, data in pr_data_by_number.items()}}
    if rate_limit is not None:
        data["rateLimit"] = rate_limit
    return {"data": data}


def rate_limit(cost, remaining, reset_at='2026-10-22T12:00:00Z'):
    return {"cost": cost, "remaining": remaining, "limit": 5000, "resetAt": reset_at}


def review_fields(review_requests=(), reviews=(), requested_events=()):
    """The review fragments the query only asks for on a PR's first page."""
    return {
        "reviewRequests": {"nodes": list(review_requests)},
        "latestOpinionatedReviews": {"nodes": list(reviews)},
        "timelineItems": {"nodes": list(requested_events)},
    }


def user(login):
    return {"__typename": "User", "login": login}


def team(slug):
    return {"__typename": "Team", "slug": slug}


def pr_response(review_decision, check_nodes, *, has_next_page=False, end_cursor=None, first_page=True, **review):
    """Minimal pullRequest fragment matching the shape _fetch_pr_github_data expects."""
    return {
        "reviewDecision": review_decision,
        **(review_fields(**review) if first_page else {}),
        "commits": {
            "nodes": [
                {
                    "commit": {
                        "statusCheckRollup": {
                            "contexts": {
                                "nodes": check_nodes,
                                "pageInfo": {"hasNextPage": has_next_page, "endCursor": end_cursor},
                            }
                        }
                    }
                }
            ]
        },
    }


def pr_response_no_rollup(review_decision):
    """PR with no CI runs yet — statusCheckRollup is null."""
    return {
        "reviewDecision": review_decision,
        **review_fields(),
        "commits": {"nodes": [{"commit": {"statusCheckRollup": None}}]},
    }


def check_run(name, conclusion, *, is_required=True):
    return {"__typename": "CheckRun", "name": name, "conclusion": conclusion, "isRequired": is_required}


def status_context(context, state, *, is_required=True):
    return {"__typename": "StatusContext", "context": context, "state": state, "isRequired": is_required}


def gh_data(review_decision, check_nodes, review_requests=(), reviews=()):
    return _PrGithubData(review_decision, check_nodes, list(review_requests), list(reviews))


def make_pr(number=123):
    """Construct a minimal PR with a MagicMock target_branch, bypassing prometheus metrics."""
    tb = MagicMock()
    tb.state_changed = False
    tb.batch_changed = False
    with patch('ci.github.TRACKED_PRS'):
        pr = PR(
            number=number,
            title='Test PR',
            body='',
            source_branch=MagicMock(),
            source_sha='deadbeef',
            target_branch=tb,
            author='testuser',
            assignees=set(),
            reviewers=set(),
            labels=set(),
            developers=[],
        )
    tb.state_changed = False  # reset; constructor sets it
    return pr


def bad_gateway():
    return gidgethub.GitHubBroken(http.HTTPStatus.BAD_GATEWAY)


@pytest.fixture(autouse=True)
def no_retry_delays():
    with patch('ci.github._GITHUB_5XX_RETRY_DELAYS_SECS', (0, 0)):
        yield


# ── _fetch_pr_github_data ─────────────────────────────────────────────────────


async def test_single_pr_no_pagination():
    nodes = [check_run('ci-test', 'SUCCESS'), status_context('lint', 'SUCCESS', is_required=False)]
    gh = MockGH([graphql_response({123: pr_response('APPROVED', nodes)})])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [123])

    assert gh.call_count == 1
    review_decision, check_nodes = result[123].review_decision, result[123].check_nodes
    assert review_decision == 'APPROVED'
    assert check_nodes == nodes


async def test_multiple_prs_in_single_request():
    nodes_a = [check_run('ci-test', 'SUCCESS')]
    nodes_b = [check_run('ci-test', 'FAILURE')]
    gh = MockGH([
        graphql_response({
            1: pr_response('APPROVED', nodes_a),
            2: pr_response('REVIEW_REQUIRED', nodes_b),
        })
    ])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [1, 2])

    assert gh.call_count == 1
    assert result[1] == gh_data('APPROVED', nodes_a)
    assert result[2] == gh_data('REVIEW_REQUIRED', nodes_b)


async def test_pagination_fires_multiple_requests_and_accumulates_nodes():
    page1 = [check_run('check-a', 'SUCCESS')]
    page2 = [check_run('check-b', 'FAILURE')]
    page3 = [check_run('check-c', 'SUCCESS')]

    gh = MockGH([
        graphql_response({42: pr_response('APPROVED', page1, has_next_page=True, end_cursor='cursor-1')}),
        # reviewDecision is ignored on subsequent pages (already captured from page 1)
        graphql_response({42: pr_response(None, page2, has_next_page=True, end_cursor='cursor-2', first_page=False)}),
        graphql_response({42: pr_response(None, page3, has_next_page=False, first_page=False)}),
    ])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [42])

    assert gh.call_count == 3
    review_decision, check_nodes = result[42].review_decision, result[42].check_nodes
    assert review_decision == 'APPROVED'
    assert check_nodes == page1 + page2 + page3


async def test_pagination_only_re_requests_prs_that_need_it():
    """PRs that finish on page 1 are dropped from subsequent requests; only lagging PRs continue."""
    page1_pr1 = [check_run('check-a', 'SUCCESS')]
    page2_pr1 = [check_run('check-b', 'SUCCESS')]
    page3_pr1 = [check_run('check-c', 'SUCCESS')]
    nodes_pr2 = [check_run('check-a', 'FAILURE')]

    # Request 1: both PRs. PR 2 finishes; PR 1 needs 2 more pages.
    # Requests 2 and 3: only PR 1 — mock would error if PR 2 appeared again.
    gh = MockGH([
        graphql_response({
            1: pr_response('APPROVED', page1_pr1, has_next_page=True, end_cursor='cur-1'),
            2: pr_response('REVIEW_REQUIRED', nodes_pr2, has_next_page=False),
        }),
        graphql_response({1: pr_response(None, page2_pr1, has_next_page=True, end_cursor='cur-2', first_page=False)}),
        graphql_response({1: pr_response(None, page3_pr1, has_next_page=False, first_page=False)}),
    ])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [1, 2])

    assert gh.call_count == 3
    assert result[1] == gh_data('APPROVED', page1_pr1 + page2_pr1 + page3_pr1)
    assert result[2] == gh_data('REVIEW_REQUIRED', nodes_pr2)


async def test_null_review_decision_becomes_api_none():
    gh = MockGH([graphql_response({5: pr_response(None, [])})])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [5])

    assert result[5].review_decision == 'API_NONE'


async def test_null_status_rollup_returns_empty_nodes():
    gh = MockGH([graphql_response({7: pr_response_no_rollup('REVIEW_REQUIRED')})])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [7])

    review_decision, check_nodes = result[7].review_decision, result[7].check_nodes
    assert review_decision == 'REVIEW_REQUIRED'
    assert check_nodes == []


async def test_empty_pr_list_makes_no_request():
    gh = MockGH([])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [])

    assert result == {}
    assert gh.call_count == 0


async def test_chunks_prs_into_separate_requests():
    numbers = list(range(1, 46))
    gh = MockGH([
        graphql_response({n: pr_response('APPROVED', []) for n in numbers[0:20]}),
        graphql_response({n: pr_response('APPROVED', []) for n in numbers[20:40]}),
        graphql_response({n: pr_response('APPROVED', []) for n in numbers[40:45]}),
    ])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', numbers)

    assert gh.call_count == 3
    assert set(result) == set(numbers)


async def test_5xx_is_retried_with_the_same_query():
    nodes = [check_run('ci-test', 'SUCCESS')]
    gh = MockGH([bad_gateway(), bad_gateway(), graphql_response({123: pr_response('APPROVED', nodes)})])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [123])

    assert gh.call_count == 3
    assert gh.queries[0] == gh.queries[1] == gh.queries[2]
    assert result[123].check_nodes == nodes


async def test_5xx_after_retries_names_the_failing_call():
    gh = MockGH([bad_gateway(), bad_gateway(), bad_gateway()])

    with pytest.raises(GitHubCallFailed) as exc_info:
        await _fetch_pr_github_data(gh, 'hail-is', 'hail', [123])

    assert gh.call_count == 3
    assert describe_exception(exc_info.value) == 'POST /graphql for PRs [123]: 502 GitHubBroken: Bad Gateway'


async def test_4xx_is_not_retried():
    gh = MockGH([gidgethub.BadRequest(http.HTTPStatus.FORBIDDEN)])

    with pytest.raises(gidgethub.BadRequest):
        await _fetch_pr_github_data(gh, 'hail-is', 'hail', [123])

    assert gh.call_count == 1


async def test_review_data_parsed_with_latest_request_time():
    gh = MockGH([
        graphql_response({
            9: pr_response(
                'REVIEW_REQUIRED',
                [],
                review_requests=[
                    {"asCodeOwner": True, "requestedReviewer": team('appsec')},
                    {"asCodeOwner": False, "requestedReviewer": user('carol')},
                    {"asCodeOwner": False, "requestedReviewer": None},  # deleted account
                ],
                reviews=[
                    {"author": {"login": "dave"}, "state": "APPROVED"},
                    {"author": None, "state": "APPROVED"},  # deleted account
                ],
                requested_events=[
                    {"createdAt": "2026-10-01T00:00:00Z", "requestedReviewer": user('carol')},
                    {"createdAt": "2026-10-05T00:00:00Z", "requestedReviewer": user('carol')},  # re-requested
                    {"createdAt": "2026-10-02T00:00:00Z", "requestedReviewer": team('appsec')},
                    {"createdAt": "2026-10-03T00:00:00Z", "requestedReviewer": user('appsec')},  # not the team
                    {},  # some other timeline item type
                ],
            )
        })
    ])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [9])

    assert result[9].review_requests == [
        ReviewRequest('appsec', True, True, '2026-10-02T00:00:00Z'),
        ReviewRequest('carol', False, False, '2026-10-05T00:00:00Z'),
    ]
    assert result[9].reviews == [Review('dave', 'APPROVED')]


async def test_hidden_codeowner_request_kept_without_reviewer():
    # Without the org Members permission, GitHub nulls out team reviewers and reports an error alongside the data
    response = graphql_response({
        9: pr_response(
            'REVIEW_REQUIRED',
            [],
            review_requests=[
                {"asCodeOwner": True, "requestedReviewer": None},
                {"asCodeOwner": False, "requestedReviewer": None},
            ],
            requested_events=[
                {"createdAt": "2026-10-01T00:00:00Z", "requestedReviewer": None},
                {"createdAt": "2026-10-04T00:00:00Z", "requestedReviewer": None},
                {"createdAt": "2026-10-06T00:00:00Z", "requestedReviewer": user('carol')},
            ],
        )
    })
    response["errors"] = [{"message": "Resource not accessible by personal access token"}] * 2
    gh = MockGH([response])

    with patch('ci.github.log') as log:
        result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [9])

    assert result[9].review_requests == [ReviewRequest(None, False, True, '2026-10-04T00:00:00Z')]
    log.warning.assert_called_once()
    assert 'Resource not accessible by personal access token' in log.warning.call_args.args[0]


async def test_null_review_connections_and_nodes_are_skipped():
    pr_data = pr_response('APPROVED', [], review_requests=[None], reviews=[None])
    pr_data["timelineItems"] = None
    gh = MockGH([graphql_response({9: pr_data})])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [9])

    assert result[9].review_decision == 'APPROVED'
    assert result[9].review_requests == []
    assert result[9].reviews == []


async def test_review_request_without_event_has_no_time():
    gh = MockGH([
        graphql_response({
            9: pr_response(
                'REVIEW_REQUIRED', [], review_requests=[{"asCodeOwner": False, "requestedReviewer": user('x')}]
            )
        })
    ])

    result, _ = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [9])

    assert result[9].review_requests == [ReviewRequest('x', False, False, None)]


async def test_review_fields_only_requested_on_first_page():
    gh = MockGH([
        graphql_response({42: pr_response('APPROVED', [], has_next_page=True, end_cursor='cursor-1')}),
        graphql_response({42: pr_response(None, [], first_page=False)}),
    ])

    await _fetch_pr_github_data(gh, 'hail-is', 'hail', [42])

    assert 'reviewRequests' in gh.queries[0]
    assert 'reviewRequests' not in gh.queries[1]
    assert all('rateLimit' in q for q in gh.queries)


async def test_rate_limit_sums_cost_and_keeps_last_remaining():
    gh = MockGH([
        graphql_response(
            {42: pr_response('APPROVED', [], has_next_page=True, end_cursor='c')}, rate_limit=rate_limit(2, 4990)
        ),
        graphql_response(
            {42: pr_response(None, [], first_page=False)}, rate_limit=rate_limit(1, 4989, '2026-10-22T13:00:00Z')
        ),
    ])

    _, limit = await _fetch_pr_github_data(gh, 'hail-is', 'hail', [42])

    assert limit == GraphQLRateLimit(3, 4989, 5000, '2026-10-22T13:00:00Z')


async def test_rate_limit_is_none_without_requests():
    _, limit = await _fetch_pr_github_data(MockGH([]), 'hail-is', 'hail', [])
    assert limit is None


# ── PR._apply_github_data ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    'review_decision,expected_state',
    [
        ('APPROVED', 'approved'),
        ('CHANGES_REQUESTED', 'changes_requested'),
        ('REVIEW_REQUIRED', 'pending'),
        ('API_NONE', 'pending'),
    ],
)
def test_review_decision_mapping(review_decision, expected_state):
    pr = make_pr()
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data(review_decision, []))
    assert pr.review_state == expected_state
    assert pr.target_branch.state_changed is True


def test_review_state_unchanged_does_not_set_state_changed():
    pr = make_pr()
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', []))
        pr.target_branch.state_changed = False
        pr._apply_github_data(gh_data('APPROVED', []))
    assert pr.target_branch.state_changed is False


def test_required_check_run_appears_in_status():
    pr = make_pr()
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', [check_run('ci-test', 'SUCCESS', is_required=True)]))
    assert pr.last_known_github_status == {'ci-test': GithubStatus.SUCCESS}


def test_required_status_context_appears_in_status():
    pr = make_pr()
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', [status_context('ci-status', 'FAILURE', is_required=True)]))
    assert pr.last_known_github_status == {'ci-status': GithubStatus.FAILURE}


def test_non_required_checks_are_ignored():
    pr = make_pr()
    nodes = [
        check_run('required', 'SUCCESS', is_required=True),
        check_run('optional', 'FAILURE', is_required=False),
        status_context('optional-status', 'FAILURE', is_required=False),
    ]
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', nodes))
    assert list(pr.last_known_github_status.keys()) == ['required']


def test_github_status_unchanged_does_not_set_state_changed():
    pr = make_pr()
    nodes = [check_run('ci-test', 'SUCCESS', is_required=True)]
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', nodes))
        pr.target_branch.state_changed = False
        pr._apply_github_data(gh_data('APPROVED', nodes))
    assert pr.target_branch.state_changed is False


def test_check_run_failure_status():
    pr = make_pr()
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', [check_run('ci-test', 'FAILURE', is_required=True)]))
    assert pr.last_known_github_status['ci-test'] == GithubStatus.FAILURE


def test_check_run_pending_conclusion():
    pr = make_pr()
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', [check_run('ci-test', 'ACTION_REQUIRED', is_required=True)]))
    assert pr.last_known_github_status['ci-test'] == GithubStatus.PENDING


def test_review_data_stored_without_setting_state_changed():
    pr = make_pr()
    requests = [ReviewRequest('appsec', True, True, '2026-10-02T00:00:00Z')]
    reviews = [Review('dave', 'APPROVED')]
    with patch('ci.github.TRACKED_PRS'):
        pr._apply_github_data(gh_data('APPROVED', []))
        pr.target_branch.state_changed = False
        pr._apply_github_data(gh_data('APPROVED', [], requests, reviews))
    assert pr.review_requests == requests
    assert pr.reviews == reviews
    assert pr.target_branch.state_changed is False


# ── WatchedBranch._update ─────────────────────────────────────────────────────


async def test_webhook_triggered_update_failure_is_recorded():
    wb = WatchedBranch(0, FQBranch(Repo('hail-is', 'hail'), 'main'), deployable=False, mergeable=True, developers=[])
    gh = MagicMock()
    gh.getitem = AsyncMock(side_effect=bad_gateway())

    with patch('ci.github.record_event', new_callable=AsyncMock) as record_event:
        with pytest.raises(GitHubCallFailed):
            await wb.notify_github_changed(MagicMock(), MagicMock(), gh, frozen=False)

    assert gh.getitem.await_count == 3
    record_event.assert_awaited_once()
    call = record_event.await_args
    assert call is not None
    assert call.args[1] == CIEvent.UPDATE_FAILED
    assert call.kwargs == {
        'target_branch': 'hail-is/hail:main',
        'message': 'update github: GET /repos/hail-is/hail/git/refs/heads/main: 502 GitHubBroken: Bad Gateway',
    }
    assert not wb.updating
    assert wb.last_update is not None and wb.last_update.error is not None
    assert wb.last_github_api_error is not None
    assert wb.last_github_api_error.operation == 'GET /repos/hail-is/hail/git/refs/heads/main'
    assert wb.last_github_api_error.status == 502
