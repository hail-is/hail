import asyncio
import concurrent.futures
import json
import logging
import os
import re
import time
import traceback
from collections import defaultdict
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, NoReturn, Optional, Set, Tuple, TypedDict, Union

import aiohttp_session  # type: ignore
import gidgethub
import kubernetes_asyncio
import kubernetes_asyncio.client
import kubernetes_asyncio.config
import yaml
from aiohttp import ClientError, web
from dateutil.parser import isoparse
from gidgethub import aiohttp as gh_aiohttp
from gidgethub import routing as gh_routing
from gidgethub import sansio as gh_sansio
from prometheus_async.aio.web import server_stats  # type: ignore

from gear import (
    AuthServiceAuthenticator,
    CommonAiohttpAppKeys,
    Database,
    SystemPermission,
    UserData,
    check_csrf_token,
    json_request,
    json_response,
    monitor_endpoints_middleware,
    setup_aiohttp_session,
    version_response,
)
from gear.profiling import install_profiler_if_requested
from hailtop import __version__, aiotools, httpx, uvloopx
from hailtop.auth import hail_credentials
from hailtop.batch_client.aioclient import Batch, BatchClient
from hailtop.config import get_deploy_config
from hailtop.hail_logging import AccessLogger
from hailtop.utils import (
    collect_aiter,
    humanize_timedelta_msecs,
    periodically_call,
    retry_transient_errors,
    time_msecs,
)
from web_common import (
    render_template,
    set_message,
    setup_aiohttp_jinja2,
    setup_common_static_routes,
    web_security_headers,
    web_security_headers_inline_styles,
    web_security_headers_swagger,
)

from . import status as ci_status
from .constants import AUTHORIZED_USERS, TEAMS, User
from .environment import CLOUD, DEFAULT_NAMESPACE, DOMAIN, GITHUB_WEBHOOK_SECRET, STORAGE_URI
from .envoy import Service, create_cds_response, create_rds_response
from .events import CIEvent, cleanup_old_events, error_condition, is_error, record_event
from .github import (
    PR,
    WIP,
    FQBranch,
    GitHubCallFailed,
    GitHubGraphQLError,
    MergeFailureBatch,
    Repo,
    StackedPr,
    StackInfo,
    UnwatchedBranch,
    WatchedBranch,
    describe_exception,
    fetch_pr_summary,
    select_random_teammate,
)
from .utils import gcp_logging_queries, record_success

with open(os.environ.get('HAIL_CI_OAUTH_TOKEN', 'oauth-token/oauth-token'), 'r', encoding='utf-8') as f:
    oauth_token = f.read().strip()

log = logging.getLogger('ci')

CI_ROOT = os.path.dirname(__file__)

deploy_config = get_deploy_config()

# Must match auth's, which sets the cookie, for the dashboard's "Back to classic layout" to clear it
REACT_UI_TRIAL_COOKIE_ATTRS = (
    f'Domain={deploy_config._domain}; Path={deploy_config._base_path or "/"}; SameSite=Lax; Secure'
)

watched_branches: List[WatchedBranch] = []

routes = web.RouteTableDef()

auth = AuthServiceAuthenticator()


class PRConfig(TypedDict):
    number: int
    title: str
    batch_id: Optional[int]
    build_state: Optional[str]
    gh_statuses: Dict[str, str]
    source_branch_name: str
    review_state: Optional[str]
    author: str
    assignees: Set[str]
    reviewers: Set[str]
    labels: Set[str]
    out_of_date: Optional[bool]  # None for an upper-stack PR, as CI doesn't build it
    review_requests: List[Dict[str, Any]]
    reviews: List[Dict[str, Any]]
    merge_blockers: Optional[List[str]]  # None for an upper-stack PR, as CI doesn't merge it
    stack_entry: Optional[Dict[str, int]]
    stack: Optional[Dict[str, Any]]
    display_only: bool  # an upper-stack PR: listed, but never built or merged


def stack_json(stack: Optional[StackInfo]) -> Optional[Dict[str, Any]]:
    if stack is None:
        return None
    return {
        'number': stack.number,
        'base_ref_name': stack.base_ref_name,
        'size': stack.size,
        'entries': [e._asdict() for e in stack.entries],
        'name': stack.name,
        'doc_url': stack.doc_url,
        'meta': stack.meta,
    }


def stack_entry_json(position: Optional[int]) -> Optional[Dict[str, int]]:
    return {'position': position} if position is not None else None


def _branch_stack_json(wb: WatchedBranch, stack_number: Optional[int]) -> Optional[Dict[str, Any]]:
    return stack_json(wb.stacks.get(stack_number)) if stack_number is not None else None


def stacked_pr_config(wb: WatchedBranch, pr: StackedPr) -> PRConfig:
    gh = pr.github
    return {
        'number': gh.number,
        'title': gh.title,
        'batch_id': None,
        'build_state': None,
        'gh_statuses': {k: v.value for k, v in pr.github_statuses.items()},
        'source_branch_name': gh.source_branch.name,
        'review_state': pr.review_state,
        'author': gh.author,
        'assignees': set(gh.assignees),
        'reviewers': set(gh.reviewers),
        'labels': set(gh.labels),
        'out_of_date': None,
        'review_requests': [r._asdict() for r in pr.review_requests],
        'reviews': [r._asdict() for r in pr.reviews],
        'merge_blockers': None,
        'stack_entry': stack_entry_json(gh.stack_position),
        'stack': _branch_stack_json(wb, gh.stack.number if gh.stack is not None else None),
        'display_only': True,
    }


async def pr_config(app: web.Application, pr: PR) -> PRConfig:
    batch_id = pr.batch.id if pr.batch and isinstance(pr.batch, Batch) else None
    build_state = pr.build_state if await pr.authorized(app[AppKeys.DB]) else 'unauthorized'
    if build_state is None and batch_id is not None:
        build_state = 'building'
    return {
        'number': pr.number,
        'title': pr.title,
        # FIXME generate links to the merge log
        'batch_id': batch_id,
        'build_state': build_state,
        'gh_statuses': {k: v.value for k, v in pr.last_known_github_status.items()},
        'source_branch_name': pr.source_branch.name,
        'review_state': pr.review_state,
        'author': pr.author,
        'assignees': pr.assignees,
        'reviewers': pr.reviewers,
        'labels': pr.labels,
        'out_of_date': pr.build_state in ['failure', 'success', None] and not pr.is_up_to_date(),
        'review_requests': [r._asdict() for r in pr.review_requests],
        'reviews': [r._asdict() for r in pr.reviews],
        'merge_blockers': pr.merge_blockers(),
        'stack_entry': stack_entry_json(pr.stack_position),
        'stack': _branch_stack_json(pr.target_branch, pr.stack_number),
        'display_only': False,
    }


class WatchedBranchConfig(TypedDict):
    index: int
    branch: str
    sha: Optional[str]
    deploy_batch_id: Optional[int]
    deploy_state: Optional[str]
    repo: str
    prs: List[PRConfig]
    gh_status_names: Set[str]
    merge_candidate: Optional[str]


async def watched_branch_config(app: web.Application, wb: WatchedBranch, index: int) -> WatchedBranchConfig:
    # Snapshot before awaiting: a PR can move between the two while pr_config awaits
    prs = list(wb.prs.values())
    stacked_prs = [pr for number, pr in wb.stacked_prs.items() if number not in wb.prs]
    pr_configs = [await pr_config(app, pr) for pr in prs]
    pr_configs += [stacked_pr_config(wb, pr) for pr in stacked_prs]
    # FIXME recent deploy history
    gh_status_names = {k for pr in pr_configs for k in pr['gh_statuses'].keys()}
    return {
        'index': index,
        'branch': wb.branch.short_str(),
        'sha': wb.sha,
        # FIXME generate links to the merge log
        'deploy_batch_id': wb.deploy_batch.id if wb.deploy_batch and isinstance(wb.deploy_batch, Batch) else None,
        'deploy_state': wb.deploy_state,
        'repo': wb.branch.repo.short_str(),
        'prs': pr_configs,
        'gh_status_names': gh_status_names,
        'merge_candidate': wb.merge_candidate.short_str() if wb.merge_candidate else None,
    }


@routes.get('')
@routes.get('/')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def index(request: web.Request, userdata: UserData) -> web.Response:
    if request.cookies.get('hail_react_ui_trial') == '1':
        return await render_template(
            'ci',
            request,
            userdata,
            'dashboard.html',
            {'use_tailwind': True, 'react_ui_cookie_attrs': REACT_UI_TRIAL_COOKIE_ATTRS},
        )

    wb_configs = [await watched_branch_config(request.app, wb, i) for i, wb in enumerate(watched_branches)]
    page_context = {
        'watched_branches': wb_configs,
        'frozen_merge_deploy': request.app[AppKeys.FROZEN_MERGE_DEPLOY],
        # Kept out of WatchedBranchConfig, which read_ci JSON endpoints also return
        'graphql_rate_limits': [wb.graphql_rate_limit for wb in watched_branches],
    }
    return await render_template('ci', request, userdata, 'index.html', page_context)


def wb_and_pr_from_request(request: web.Request) -> Tuple[WatchedBranch, PR]:
    watched_branch_index = int(request.match_info['watched_branch_index'])
    pr_number = int(request.match_info['pr_number'])

    if watched_branch_index < 0 or watched_branch_index >= len(watched_branches):
        raise web.HTTPNotFound()
    wb = watched_branches[watched_branch_index]

    if not wb.prs or pr_number not in wb.prs:
        raise web.HTTPNotFound()
    return wb, wb.prs[pr_number]


def _wb_by_branch(branch_name: str) -> WatchedBranch:
    for wb in watched_branches:
        if wb.branch.name == branch_name:
            return wb
    raise web.HTTPNotFound()


def filter_jobs(jobs):
    filtered: Dict[str, list] = {
        state: []
        # the order of this list is the order in which the states will be displayed on the page
        for state in ["failed", "error", "cancelled", "running", "pending", "ready", "creating", "success"]
    }
    for job in jobs:
        filtered[job["state"].lower()].append(job)
    return {"jobs": filtered}


async def _populate_batch_context(page_context: Dict[str, Any], batch: Batch) -> None:
    status = await batch.last_known_status()
    jobs = await collect_aiter(batch.jobs())
    for j in jobs:
        j['duration'] = humanize_timedelta_msecs(j['duration'])  # type: ignore
    page_context['batch'] = status
    page_context.update(filter_jobs(jobs))
    artifacts_uri = f'{STORAGE_URI}/build/{batch.attributes["token"]}'
    page_context['artifacts_uri'] = artifacts_uri
    page_context['artifacts_url'] = storage_uri_to_url(artifacts_uri)
    if CLOUD == 'gcp':
        start_time = status['time_created']
        end_time = status['time_completed']
        assert start_time is not None
        page_context['logging_queries'] = gcp_logging_queries(batch.attributes['namespace'], start_time, end_time)
    else:
        page_context['logging_queries'] = None


async def _active_pr_json(wb: WatchedBranch, pr: PR, db: Database) -> dict:
    _do_not_merge = frozenset(('WIP', 'stacked PR'))
    deploy_batch = wb.deploy_batch
    blocking_deploy_batch_id = (
        deploy_batch.id if deploy_batch and isinstance(deploy_batch, Batch) and wb.deploy_state is None else None
    )
    batch = pr.batch
    batch_summary = None
    exception = None
    if batch:
        if isinstance(batch, Batch):
            status = await batch.last_known_status()
            batch_summary = {
                'id': batch.id,
                'state': status.get('state'),
                'cost': status.get('cost'),
                'artifacts_uri': f'{STORAGE_URI}/build/{batch.attributes["token"]}',
            }
        else:
            exception = '\n'.join(traceback.format_exception(None, batch.exception, batch.exception.__traceback__))
    failed_merge = wb.failed_merge(pr)
    pending_merge = wb.pending_merge if wb.pending_merge and wb.pending_merge.pr_number == pr.number else None
    return {
        'review_approved': pr.review_state == 'approved',
        'checks_all_pass': len(pr.last_known_github_status) > 0 and pr.build_succeeding_on_all_platforms(),
        'is_up_to_date': pr.is_up_to_date(),
        'blocking_labels': [label for label in pr.labels if label in ('WIP', 'stacked PR')],
        'is_mergeable': pr.is_mergeable(),
        'prs_ahead_in_queue': [
            {'number': p.number, 'title': p.title, 'is_merge_candidate': p is wb.merge_candidate}
            for p in wb.prs_in_merge_priority_order()
            if p.number != pr.number
            and p.merge_priority() > pr.merge_priority()
            and p.review_state == 'approved'
            and not any(label in _do_not_merge for label in p.labels)
            and not p.build_failed_on_at_least_one_platform()
        ],
        'is_merge_candidate': wb.merge_candidate is not None and wb.merge_candidate.number == pr.number,
        'merge_pending': pending_merge is not None,
        'merge_pending_uuid': pending_merge.uuid if pending_merge else None,
        'merge_requested_at_ms': pending_merge.requested_at_ms if pending_merge else None,
        'merge_failures': failed_merge.failures if failed_merge else 0,
        'merge_retry_after_ms': failed_merge.retry_after_ms if failed_merge else None,
        'blocking_deploy_batch_id': blocking_deploy_batch_id,
        'batch': batch_summary,
        'pr_authorized': await pr.authorized(db),
        'exception': exception,
        'source_sha': pr.source_sha,
        'pending_build_reason': pr.pending_build_reason if pr.pending_build_reason != 'unknown' else None,
    }


async def _populate_active_pr_context(
    page_context: Dict[str, Any], wb: WatchedBranch, pr_number: int, db: Database
) -> None:
    pr = wb.prs[pr_number]
    page_context['pr'] = pr
    page_context['active_pr'] = True
    page_context['pr_authorized'] = await pr.authorized(db)
    page_context['build_failing'] = pr.build_failed_on_at_least_one_platform()

    active_data = await _active_pr_json(wb, pr, db)
    page_context.update(active_data)
    page_context.pop('batch', None)

    batch = pr.batch
    if batch:
        if isinstance(batch, Batch):
            await _populate_batch_context(page_context, batch)
        else:
            page_context['exception'] = '\n'.join(
                traceback.format_exception(None, batch.exception, batch.exception.__traceback__)
            )


async def _populate_historical_pr_context(
    page_context: Dict[str, Any], gh_client: gh_aiohttp.GitHubAPI, wb: WatchedBranch, pr_number: int
) -> None:
    try:
        gh_pr = await gh_client.getitem(f'/repos/{wb.branch.repo.short_str()}/pulls/{pr_number}')
        page_context['pr'] = {
            'title': gh_pr['title'],
            'number': gh_pr['number'],
            'labels': [label['name'] for label in gh_pr.get('labels', [])],
            'merged': gh_pr['merged'],
            'merge_commit_sha': gh_pr.get('merge_commit_sha') if gh_pr['merged'] else None,
        }
    except gidgethub.HTTPException as e:
        if e.status_code == 404:
            raise web.HTTPNotFound()
        log.warning(f'GitHub API error fetching PR {pr_number}: {e}')
        page_context['pr'] = {'title': '', 'number': pr_number, 'labels': [], 'merged': None}
    except ClientError as e:
        log.warning(f'GitHub connectivity error fetching PR {pr_number}: {e}')
        page_context['pr'] = {'title': '', 'number': pr_number, 'labels': [], 'merged': None}
    page_context['active_pr'] = False


@routes.get('/watched_branches/{watched_branch_index}/pr/{pr_number}')
@web_security_headers_inline_styles
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_pr(request: web.Request, userdata: UserData) -> web.Response:
    watched_branch_index = int(request.match_info['watched_branch_index'])
    pr_number = int(request.match_info['pr_number'])

    if watched_branch_index < 0 or watched_branch_index >= len(watched_branches):
        raise web.HTTPNotFound()
    wb = watched_branches[watched_branch_index]

    if request.cookies.get('hail_react_ui_trial') == '1':
        return await render_template(
            'ci',
            request,
            userdata,
            'pr_react.html',
            {
                'use_tailwind': True,
                'watched_branch_index': watched_branch_index,
                'pr_number': pr_number,
            },
        )

    page_context: Dict[str, Any] = {'repo': wb.branch.repo.short_str(), 'wb': wb}

    if wb.prs and pr_number in wb.prs:
        await _populate_active_pr_context(page_context, wb, pr_number, request.app[AppKeys.DB])
    else:
        await _populate_historical_pr_context(page_context, request.app[AppKeys.GH_CLIENT], wb, pr_number)

    batch_client = request.app[AppKeys.BATCH_CLIENT]
    batches = sorted(
        [
            b
            async for b in batch_client.list_batches(
                f'test=1 pr={pr_number} target_branch={wb.branch.short_str()} user:ci'
            )
        ],
        key=lambda b: b.id,
        reverse=True,
    )
    if not page_context['active_pr'] and batches:
        await _populate_batch_context(page_context, batches[0])
    page_context['history'] = [await b.last_known_status() for b in batches]

    deploy_batches = []
    pr_data = page_context.get('pr')
    if (
        not page_context['active_pr']
        and isinstance(pr_data, dict)
        and pr_data.get('merged')
        and pr_data.get('merge_commit_sha')
    ):
        merge_commit_sha = pr_data['merge_commit_sha']
        deploy_batches = sorted(
            [
                b
                async for b in batch_client.list_batches(
                    f'deploy=1 target_branch={wb.branch.short_str()} sha={merge_commit_sha} user:ci'
                )
            ],
            key=lambda b: b.id,
            reverse=True,
        )
    page_context['deploy_batches'] = [await b.last_known_status() for b in deploy_batches]

    return await render_template('ci', request, userdata, 'pr.html', page_context)


def storage_uri_to_url(uri: str) -> str:
    if uri.startswith('gs://'):
        path = uri.removeprefix('gs://')
        return f'https://console.cloud.google.com/storage/browser/{path}'
    return uri


async def _retry_pr_core(
    wb: WatchedBranch,
    pr: PR,
    app: web.Application,
    username: str,
    tactical: bool = False,
    wait_for_build: bool = True,
) -> Optional[str]:
    """Executes the retry logic. Returns an error message on failure, None on success."""
    if pr.batch is None:
        log.info(f'retry cannot be requested for PR #{pr.number} because it has no batch')
        return 'Retry cannot be requested because this PR has no batch.'

    if isinstance(pr.batch, MergeFailureBatch):
        log.info(f'retry cannot be requested for PR #{pr.number} because it was a merge failure')
        return 'Retry cannot be requested because this PR had a merge failure.'

    batch_id = pr.batch.id
    db = app[AppKeys.DB]

    async for job in pr.batch.jobs():
        if job['state'] in ('Failed', 'Error'):
            await db.execute_insertone(
                '''INSERT INTO retried_tests
                   (batch_id, job_id, job_name, state, exit_code, pr_number, target_branch, source_branch, source_sha, retried_by)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)''',
                (
                    job['batch_id'],
                    job['job_id'],
                    job.get('name'),
                    job['state'],
                    job.get('exit_code'),
                    pr.number,
                    wb.branch.short_str(),
                    pr.source_branch.name,
                    pr.source_sha,
                    username,
                ),
            )

    await db.execute_insertone('INSERT INTO invalidated_batches (batch_id) VALUES (%s);', batch_id)
    pr.tactical = tactical
    pr.batch = None
    pr.set_build_state(None)
    # request_build sets the reason before its first await, so the PR's state is consistent before any event write
    await pr.request_build(db, f'{"tactical " if tactical else ""}retry by {username}')
    await record_event(
        db,
        CIEvent.RETRY_REQUESTED,
        target_branch=wb.branch.short_str(),
        pr_number=pr.number,
        username=username,
        batch_id=batch_id,
        source_sha=pr.source_sha,
        message='tactical' if tactical else 'full',
    )
    notify = wb.notify_batch_changed(
        db, app[AppKeys.BATCH_CLIENT], app[AppKeys.GH_CLIENT], app[AppKeys.FROZEN_MERGE_DEPLOY]
    )
    if wait_for_build:
        await notify
    else:
        app[AppKeys.TASK_MANAGER].ensure_future(notify)
    log.info(f'retry requested for PR: {pr.number}')
    return None


async def retry_pr(wb: WatchedBranch, pr: PR, request: web.Request, userdata: UserData):
    session = await aiohttp_session.get_session(request)
    post_data = await request.post()
    tactical = post_data.get('tactical') == 'true'
    error = await _retry_pr_core(wb, pr, request.app, userdata['username'], tactical=tactical)
    if error:
        set_message(session, error, 'error')
    else:
        set_message(session, f'{"Tactical retry" if tactical else "Retry"} requested for PR #{pr.number}.', 'info')


@routes.post('/watched_branches/{watched_branch_index}/pr/{pr_number}/retry')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def post_retry_pr(request: web.Request, userdata: UserData) -> NoReturn:
    wb, pr = wb_and_pr_from_request(request)

    await asyncio.shield(retry_pr(wb, pr, request, userdata))
    raise web.HTTPFound(deploy_config.external_url('ci', f'/watched_branches/{wb.index}/pr/{pr.number}'))


@routes.get('/batches')
async def get_batches(request: web.Request) -> NoReturn:
    raise web.HTTPFound(deploy_config.external_url('batch', '/batches'))


@routes.get('/batches/{batch_id}')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_batch(request: web.Request, _: UserData):
    batch_id = int(request.match_info['batch_id'])
    batch_client = request.app[AppKeys.BATCH_CLIENT]
    pr_url = None
    try:
        b = await batch_client.get_batch(batch_id)
        attrs = b.attributes
        if 'target_branch' in attrs and 'pr' in attrs:
            pr_number = int(attrs['pr'])
            branch = attrs['target_branch']
            wbs = [wb for wb in watched_branches if wb.branch.short_str() == branch]
            if wbs and wbs[0].prs and pr_number in wbs[0].prs:
                pr_url = deploy_config.external_url('ci', f'/watched_branches/{wbs[0].index}/pr/{pr_number}')
    except Exception:  # pylint: disable=broad-except
        log.warning(f'Failed to look up batch {batch_id} for PR redirect; falling back to batch page', exc_info=True)
    raise web.HTTPFound(pr_url or deploy_config.external_url('batch', f'/batches/{batch_id}'))


def filter_wbs(wbs: List[WatchedBranchConfig], pred: Callable[[PRConfig], bool]):
    return [{**wb, 'prs': [pr for pr in wb['prs'] if pred(pr)]} for wb in wbs]


def is_pr_author(gh_username: str, pr_config: PRConfig) -> bool:
    return gh_username == pr_config['author']


def is_pr_reviewer(gh_username: str, pr_config: PRConfig) -> bool:
    return gh_username in pr_config['assignees'] or gh_username in pr_config['reviewers']


def pr_requires_action(gh_username: str, pr_config: PRConfig) -> bool:
    build_state = pr_config['build_state']
    review_state = pr_config['review_state']
    return (
        is_pr_author(gh_username, pr_config)
        and (build_state == 'failure' or review_state == 'changes_requested' or WIP in pr_config['labels'])
    ) or (is_pr_reviewer(gh_username, pr_config) and review_state == 'pending')


@routes.get('/me')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_user(request: web.Request, userdata: UserData) -> web.Response:
    for authorized_user in AUTHORIZED_USERS:
        if authorized_user.hail_username == userdata['username']:
            user = authorized_user
            break
    else:
        raise web.HTTPForbidden()

    wbs = [await watched_branch_config(request.app, wb, i) for i, wb in enumerate(watched_branches)]
    pr_wbs = filter_wbs(wbs, lambda pr: is_pr_author(user.gh_username, pr))
    review_wbs = filter_wbs(wbs, lambda pr: is_pr_reviewer(user.gh_username, pr))
    actionable_wbs = filter_wbs(wbs, lambda pr: pr_requires_action(user.gh_username, pr))

    batch_client = request.app[AppKeys.BATCH_CLIENT]
    dev_deploys = batch_client.list_batches(f'user={user.hail_username} dev_deploy=1', limit=10)
    dev_deploys = sorted([b async for b in dev_deploys], key=lambda b: b.id, reverse=True)

    team_random_member = {team: select_random_teammate(team).gh_username for team in TEAMS}

    page_context = {
        'username': user.hail_username,
        'gh_username': user.gh_username,
        'pr_wbs': pr_wbs,
        'review_wbs': review_wbs,
        'actionable_wbs': actionable_wbs,
        'team_member': team_random_member,
        'dev_deploys': [await b.last_known_status() for b in dev_deploys],
    }
    return await render_template('ci', request, userdata, 'user.html', page_context)


_FULL_SHA_RE = re.compile(r'[0-9a-f]{40}')


def is_full_sha(sha: str) -> bool:
    return _FULL_SHA_RE.fullmatch(sha) is not None


@routes.post('/authorize_source_sha')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def post_authorized_source_sha(request: web.Request, userdata: UserData) -> NoReturn:
    app = request.app
    db = app[AppKeys.DB]
    post = await request.post()
    sha = str(post['sha']).strip().lower()
    if not is_full_sha(sha):
        session = await aiohttp_session.get_session(request)
        set_message(session, f'Invalid SHA {sha!r}: expected 40 hex characters.', 'error')
        raise web.HTTPFound(deploy_config.external_url('ci', '/'))
    await db.execute_insertone('INSERT INTO authorized_shas (sha) VALUES (%s);', sha)
    log.info(f'authorized sha: {sha}')
    await record_event(db, CIEvent.SHA_AUTHORIZED, username=userdata['username'], source_sha=sha)
    session = await aiohttp_session.get_session(request)
    set_message(session, f'SHA {sha} authorized.', 'info')
    raise web.HTTPFound(deploy_config.external_url('ci', '/'))


@routes.get('/healthcheck')
async def healthcheck(_) -> web.Response:
    return web.Response(status=200)


@routes.get('/swagger')
@web_security_headers_swagger
async def swagger(request):
    """UI for exploring the API documentation."""
    page_context = {'service': 'ci', 'base_path': deploy_config.base_path('ci')}
    return await render_template('ci', request, None, 'swagger/index.html', page_context)


@routes.get('/openapi.yaml')
@web_security_headers
async def openapi(request):
    """OpenAPI specification for the CI service."""
    page_context = {'base_path': deploy_config.base_path('ci'), 'spec_version': __version__}
    return await render_template('ci', request, None, 'openapi.yaml', page_context)


gh_router = gh_routing.Router()
# Event types with a registered handler; only these are recorded in LAST_WEBHOOK_MS, so request-supplied event names
# can't grow it.
HANDLED_GITHUB_EVENTS: Set[str] = set()


def handles_github_event(event_type: str):
    HANDLED_GITHUB_EVENTS.add(event_type)
    return gh_router.register(event_type)


@handles_github_event('pull_request')
async def pull_request_callback(event):
    gh_pr = event.data['pull_request']
    number = gh_pr['number']
    base = FQBranch.from_gh_json(gh_pr['base'])
    for wb in watched_branches:
        if wb.tracks_pr_event(number, base):
            app: web.Application = event.app
            await wb.notify_github_changed(
                app[AppKeys.DB], app[AppKeys.BATCH_CLIENT], app[AppKeys.GH_CLIENT], app[AppKeys.FROZEN_MERGE_DEPLOY]
            )


@handles_github_event('push')
async def push_callback(event):
    data = event.data
    ref = data['ref']
    if ref.startswith('refs/heads/'):
        branch_name = ref.removeprefix('refs/heads/')
        branch = FQBranch(Repo.from_gh_json(data['repository']), branch_name)
        for wb in watched_branches:
            if wb.branch == branch:
                app: web.Application = event.app
                await wb.notify_github_changed(
                    app[AppKeys.DB], app[AppKeys.BATCH_CLIENT], app[AppKeys.GH_CLIENT], app[AppKeys.FROZEN_MERGE_DEPLOY]
                )


@handles_github_event('pull_request_review')
async def pull_request_review_callback(event):
    gh_pr = event.data['pull_request']
    number = gh_pr['number']
    base = FQBranch.from_gh_json(gh_pr['base'])
    for wb in watched_branches:
        if wb.tracks_pr_event(number, base):
            app: web.Application = event.app
            await wb.notify_github_changed(
                app[AppKeys.DB], app[AppKeys.BATCH_CLIENT], app[AppKeys.GH_CLIENT], app[AppKeys.FROZEN_MERGE_DEPLOY]
            )


GITHUB_WEBHOOK_REJECTION_EVENT_INTERVAL_SECS = 600
_last_github_webhook_rejection_event: Optional[float] = None


async def record_github_webhook_rejection(db: Database, message: str):
    # Rate limited: rejected deliveries are unauthenticated, so they mustn't be able to flood ci_events.
    global _last_github_webhook_rejection_event
    now = time.monotonic()
    if (
        _last_github_webhook_rejection_event is not None
        and now - _last_github_webhook_rejection_event < GITHUB_WEBHOOK_REJECTION_EVENT_INTERVAL_SECS
    ):
        return
    _last_github_webhook_rejection_event = now
    await record_event(db, CIEvent.GITHUB_WEBHOOK_REJECTED, message=message)


async def dispatch_github_event(app: web.Application, event: gh_sansio.Event):
    event.app = app  # type: ignore
    if event.event in HANDLED_GITHUB_EVENTS:
        app[AppKeys.LAST_WEBHOOK_MS][event.event] = time_msecs()
    await gh_router.dispatch(event)


@routes.post('/github_callback')
async def github_callback(request: web.Request):
    headers = request.headers
    body = await request.read()
    delivery_id = headers.get('X-GitHub-Delivery', '<none>')[:64]
    event_type = headers.get('X-GitHub-Event', '<none>')[:64]
    delivery = f'delivery {delivery_id!r}, event {event_type!r}'

    # Require SHA-256 explicitly: gidgethub would otherwise fall back to the legacy SHA-1 header.
    if GITHUB_WEBHOOK_SECRET is not None and 'X-Hub-Signature-256' not in headers:
        log.warning(f'rejected github webhook ({delivery}): missing X-Hub-Signature-256')
        raise web.HTTPUnauthorized()

    try:
        event = gh_sansio.Event.from_http(headers, body, secret=GITHUB_WEBHOOK_SECRET)
    except gidgethub.ValidationFailure as e:
        log.warning(f'rejected github webhook ({delivery}): {e}')
        if 'X-Hub-Signature-256' in headers or 'X-Hub-Signature' in headers:
            await record_github_webhook_rejection(request.app[AppKeys.DB], f'{delivery}: {e}')
        raise web.HTTPUnauthorized()
    except (gidgethub.BadRequest, KeyError) as e:
        log.warning(f'rejected github webhook ({delivery}): malformed: {e!r}')
        raise web.HTTPBadRequest()

    request.app[AppKeys.TASK_MANAGER].ensure_future(dispatch_github_event(request.app, event))
    return web.Response(status=200)


async def remove_namespace_from_db(db: Database, namespace: str) -> bool:
    assert namespace != 'default'
    n_deleted = await db.execute_update(
        'DELETE FROM active_namespaces WHERE namespace = %s',
        (namespace,),
    )
    return n_deleted > 0


async def batch_callback_handler(app: web.Application, batch_id: int, username: str):
    db = app[AppKeys.DB]
    batch_client = app[AppKeys.BATCH_CLIENT]
    log.info(f'batch callback for batch {batch_id} from {username}')

    # What to do depends on the batch's attributes, so read them from Batch rather than trusting the caller.
    try:
        batch = await retry_transient_errors(batch_client.get_batch, batch_id)
    except httpx.ClientResponseError as e:
        if e.status not in (403, 404):
            await record_event(
                db, CIEvent.BATCH_CALLBACK_FAILED, batch_id=batch_id, username=username, message=describe_exception(e)
            )
            raise
        await record_event(
            db, CIEvent.BATCH_CALLBACK_FAILED, batch_id=batch_id, username=username, message='batch not found'
        )
        raise web.HTTPNotFound() from e
    except Exception as e:
        await record_event(
            db, CIEvent.BATCH_CALLBACK_FAILED, batch_id=batch_id, username=username, message=describe_exception(e)
        )
        raise
    status = await batch.last_known_status()
    if status['user'] != 'ci':
        log.info(f'ignoring batch callback for batch {batch_id} owned by {status["user"]}')
        await record_event(
            db,
            CIEvent.BATCH_CALLBACK_FAILED,
            batch_id=batch_id,
            username=username,
            message=f'batch is owned by {status["user"]}, not ci',
        )
        return

    attrs = batch.attributes
    target_branch = attrs.get('target_branch')
    pr = attrs.get('pr')
    wb = next((wb for wb in watched_branches if wb.branch.short_str() == target_branch), None)
    await record_event(
        db,
        CIEvent.BATCH_CALLBACK_RECEIVED,
        batch_id=batch_id,
        username=username,
        target_branch=target_branch,
        pr_number=int(pr) if pr is not None and pr.isdigit() else None,
        message=f'batch {status["state"]}; '
        + ('notifying watched branch' if wb is not None else 'no matching watched branch'),
    )
    if wb is None:
        return

    log.info(f'watched_branch {wb.branch.short_str()} notify batch changed')
    if 'test' in attrs and status['complete']:
        assert 'deploy' not in attrs
        assert 'dev' not in attrs
        namespace = attrs['namespace']
        if DEFAULT_NAMESPACE == 'default' and await remove_namespace_from_db(db, namespace):
            await record_event(
                db,
                CIEvent.NAMESPACE_DELETED,
                batch_id=batch_id,
                username=username,
                target_branch=target_branch,
                namespace=namespace,
                message='test batch completed',
            )

    await wb.notify_batch_changed(db, batch_client, app[AppKeys.GH_CLIENT], app[AppKeys.FROZEN_MERGE_DEPLOY])


@routes.get('/api/v1alpha/version')
@auth.maybe_authenticated_user
async def get_version(_, userdata: Optional[UserData]) -> web.Response:
    return version_response(userdata)


@routes.get('/api/v1alpha/deploy_status')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def deploy_status(request: web.Request, _) -> web.Response:
    batch_client = request.app[AppKeys.BATCH_CLIENT]

    async def get_failure_information(batch: Union[Batch, MergeFailureBatch]) -> Any:
        if isinstance(batch, MergeFailureBatch):
            exc = batch.exception
            return traceback.format_exception(type(exc), value=exc, tb=exc.__traceback__)
        jobs = await collect_aiter(batch.jobs())

        async def fetch_job_and_log(j):
            full_job = await batch_client.get_job(j['batch_id'], j['job_id'])
            log = await full_job.log()
            status = await full_job.status()
            return {**status, 'log': log}

        return await asyncio.gather(*[fetch_job_and_log(j) for j in jobs if j['state'] in ('Error', 'Failed')])

    async def wb_config(wb: WatchedBranch) -> Dict[str, Any]:
        if wb.deploy_state in ('failure', 'checkout_failure'):
            assert wb.deploy_batch is not None
            failure_information = await get_failure_information(wb.deploy_batch)
        else:
            failure_information = None
        return {
            'branch': wb.branch.short_str(),
            'sha': wb.sha,
            'deploy_batch_id': wb.deploy_batch.id if wb.deploy_batch and isinstance(wb.deploy_batch, Batch) else None,
            'deploy_state': wb.deploy_state,
            'repo': wb.branch.repo.short_str(),
            'failure_information': failure_information,
        }

    wb_configs = [await wb_config(wb) for wb in watched_branches]
    return json_response(wb_configs)


@routes.post('/api/v1alpha/update')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def post_update(request: web.Request, userdata: UserData) -> web.Response:
    log.info('developer triggered update')
    db = request.app[AppKeys.DB]
    await record_event(db, CIEvent.UPDATE_TRIGGERED, username=userdata['username'])
    batch_client = request.app[AppKeys.BATCH_CLIENT]
    gh_client = request.app[AppKeys.GH_CLIENT]
    frozen = request.app[AppKeys.FROZEN_MERGE_DEPLOY]

    async def update_all():
        for wb in watched_branches:
            await wb.update(db, batch_client, gh_client, frozen)

    request.app[AppKeys.TASK_MANAGER].ensure_future(update_all())
    return web.Response(status=200)


@routes.post('/api/v1alpha/dev_deploy_branch')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def dev_deploy_branch(request: web.Request, userdata: UserData) -> web.Response:
    app = request.app
    try:
        params = await json_request(request)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        message = 'could not read body as JSON'
        log.info('dev deploy failed: ' + message, exc_info=True)
        raise web.HTTPBadRequest(text=message) from e

    try:
        branch = FQBranch.from_short_str(params['branch'])
        steps = params['steps']
        excluded_steps = params['excluded_steps']
        extra_config = params.get('extra_config', {})
    except asyncio.CancelledError:
        raise
    except Exception as e:
        message = f'parameters are wrong; check the branch and steps syntax.\n\n{params}'
        log.info('dev deploy failed: ' + message, exc_info=True)
        raise web.HTTPBadRequest(text=message) from e

    gh = app[AppKeys.GH_CLIENT]
    request_string = f'/repos/{branch.repo.owner}/{branch.repo.name}/git/refs/heads/{branch.name}'

    try:
        branch_gh_json = await gh.getitem(request_string)
        sha = branch_gh_json['object']['sha']
    except asyncio.CancelledError:
        raise
    except Exception as e:
        message = f'error finding {branch} at GitHub'
        log.info('dev deploy failed: ' + message, exc_info=True)
        raise web.HTTPBadRequest(text=message) from e

    unwatched_branch = UnwatchedBranch(branch, sha, userdata, app[AppKeys.DEVELOPERS], extra_config=extra_config)

    batch_client = app[AppKeys.BATCH_CLIENT]

    try:
        batch_id = await unwatched_branch.deploy(app[AppKeys.DB], batch_client, steps, excluded_steps=excluded_steps)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # pylint: disable=broad-except
        message = traceback.format_exc()
        raise web.HTTPBadRequest(text=f'starting the deploy failed due to\n{message}') from e
    await record_event(
        app[AppKeys.DB],
        CIEvent.DEV_DEPLOY_REQUESTED,
        username=userdata['username'],
        batch_id=batch_id,
        source_sha=sha,
        namespace=userdata['namespace_name'],
        message=f'branch: {branch.short_str()}\nsteps: {steps}\nexcluded steps: {excluded_steps}',
    )
    return json_response({'sha': sha, 'batch_id': batch_id})


@routes.post(r'/api/v1alpha/batch_callback/{batch_id:\d+}')
@auth.authenticated_users_only(redirect=False)
async def batch_callback(request: web.Request, userdata: UserData) -> web.Response:
    # The batch driver calls this when a ci batch completes; developers may also nudge CI by hand.
    if userdata['username'] != 'batch' and not userdata['system_permissions'].get(SystemPermission.MANAGE_CI, False):
        raise web.HTTPUnauthorized()
    batch_id = int(request.match_info['batch_id'])
    await asyncio.shield(batch_callback_handler(request.app, batch_id, userdata['username']))
    return web.Response(status=200)


@routes.post('/freeze_merge_deploy')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI)
async def freeze_deploys(request: web.Request, userdata: UserData) -> NoReturn:
    app = request.app
    db = app[AppKeys.DB]
    session = await aiohttp_session.get_session(request)

    if app[AppKeys.FROZEN_MERGE_DEPLOY]:
        set_message(session, 'CI is already frozen.', 'info')
        raise web.HTTPFound(deploy_config.external_url('ci', '/'))

    await db.execute_update("""
UPDATE globals SET frozen_merge_deploy = 1;
""")

    app[AppKeys.FROZEN_MERGE_DEPLOY] = True
    await record_event(db, CIEvent.FROZEN, username=userdata['username'])

    set_message(session, 'Froze all merges and deploys.', 'info')

    raise web.HTTPFound(deploy_config.external_url('ci', '/'))


@routes.post('/unfreeze_merge_deploy')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI)
async def unfreeze_deploys(request: web.Request, userdata: UserData) -> NoReturn:
    app = request.app
    db = app[AppKeys.DB]
    session = await aiohttp_session.get_session(request)

    if not app[AppKeys.FROZEN_MERGE_DEPLOY]:
        set_message(session, 'CI is already unfrozen.', 'info')
        raise web.HTTPFound(deploy_config.external_url('ci', '/'))

    await db.execute_update("""
UPDATE globals SET frozen_merge_deploy = 0;
""")

    app[AppKeys.FROZEN_MERGE_DEPLOY] = False
    await record_event(db, CIEvent.UNFROZEN, username=userdata['username'])

    set_message(session, 'Unfroze all merges and deploys.', 'info')

    raise web.HTTPFound(deploy_config.external_url('ci', '/'))


async def _fetch_active_namespaces(db: Database, namespace: Optional[str] = None) -> list:
    where = 'WHERE active_namespaces.namespace = %s' if namespace is not None else ''
    args = (namespace,) if namespace is not None else ()
    namespaces = [
        r
        async for r in db.execute_and_fetchall(
            f"""
SELECT active_namespaces.*, JSON_OBJECTAGG(service, rate_limit_rps) as services
FROM active_namespaces
LEFT JOIN deployed_services
ON active_namespaces.namespace = deployed_services.namespace
{where}
GROUP BY active_namespaces.namespace""",
            args,
        )
    ]
    for ns in namespaces:
        ns['services'] = json.loads(ns['services'] or '{}') or {}
    return namespaces


@routes.get('/namespaces')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_active_namespaces(request: web.Request, userdata: UserData) -> web.Response:
    namespaces = await _fetch_active_namespaces(request.app[AppKeys.DB])
    return await render_template('ci', request, userdata, 'namespaces.html', {'namespaces': namespaces})


@routes.post('/namespaces/{namespace}/services/add')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI)
async def add_namespaced_service(request: web.Request, userdata: UserData) -> NoReturn:
    db = request.app[AppKeys.DB]
    post = await request.post()
    service = post['service']
    namespace = request.match_info['namespace']

    record = await db.select_and_fetchone(
        """
SELECT 1 FROM deployed_services
WHERE namespace = %s AND service = %s
""",
        (namespace, service),
    )

    if record:
        session = await aiohttp_session.get_session(request)
        set_message(session, 'Service already registered', 'info')
    else:
        await db.execute_insertone(
            'INSERT INTO deployed_services (`namespace`, `service`) VALUES (%s, %s)',
            (namespace, service),
        )
        await record_event(
            db, CIEvent.SERVICE_ADDED, username=userdata['username'], namespace=namespace, service=str(service)
        )

    raise web.HTTPFound(deploy_config.external_url('ci', '/namespaces'))


@routes.post('/namespaces/{namespace}/services/{service}/edit')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI)
async def update_namespaced_service(request: web.Request, userdata: UserData) -> NoReturn:
    db = request.app[AppKeys.DB]
    service = request.match_info['service']
    namespace = request.match_info['namespace']
    post = await request.post()
    rate_limit = post['rate_limit'] or None

    await db.execute_update(
        """UPDATE deployed_services SET rate_limit_rps = %s WHERE namespace = %s AND service = %s""",
        (rate_limit, namespace, service),
    )
    await record_event(
        db,
        CIEvent.SERVICE_EDITED,
        username=userdata['username'],
        namespace=namespace,
        service=service,
        message=f'rate_limit_rps: {rate_limit}',
    )

    session = await aiohttp_session.get_session(request)
    set_message(session, f'Set {service} in {namespace} rate limit to {rate_limit}.', 'info')
    raise web.HTTPFound(deploy_config.external_url('ci', '/namespaces'))


@routes.post('/namespaces/add')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI)
async def add_namespace(request: web.Request, userdata: UserData) -> NoReturn:
    db = request.app[AppKeys.DB]
    post = await request.post()
    namespace = post['namespace']

    record = await db.execute_and_fetchone(
        'SELECT 1 FROM active_namespaces where namespace = %s',
        (namespace,),
    )

    if record:
        session = await aiohttp_session.get_session(request)
        set_message(session, 'Namespace already registered', 'info')
    else:
        await db.execute_insertone(
            'INSERT INTO active_namespaces (`namespace`) VALUES (%s)',
            (namespace,),
        )
        await record_event(db, CIEvent.NAMESPACE_CREATED, username=userdata['username'], namespace=str(namespace))

    raise web.HTTPFound(deploy_config.external_url('ci', '/namespaces'))


@routes.get('/envoy-config/{proxy}')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE, redirect=False)
async def get_envoy_configs(request: web.Request, _) -> web.Response:
    proxy = request.match_info['proxy']
    if proxy not in ('gateway', 'internal-gateway'):
        raise web.HTTPBadRequest(text=f'Proxy must be either gateway or internal-gateway, found: {proxy}')
    db = request.app[AppKeys.DB]
    cds, rds = await generate_envoy_configs(db, proxy)
    return json_response({'cds': cds, 'rds': rds})


@routes.get('/flaky_tests')
@web_security_headers_inline_styles
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_flaky_tests(request: web.Request, userdata: UserData) -> web.Response:
    return await render_template('ci', request, userdata, 'flaky_tests.html', {'use_tailwind': True})


@routes.get('/prs')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_all_prs(request: web.Request, userdata: UserData) -> web.Response:
    if len(watched_branches) == 1:
        raise web.HTTPFound(deploy_config.external_url('ci', '/watched_branches/0/prs'))
    page_context = {'branches': [{'index': i, 'name': wb.branch.short_str()} for i, wb in enumerate(watched_branches)]}
    return await render_template('ci', request, userdata, 'prs-index.html', page_context)


@routes.get(r'/watched_branches/{watched_branch_index:\d+}/prs')
@web_security_headers
@auth.authenticated_users_with_permission(SystemPermission.READ_CI)
async def get_prs(request: web.Request, userdata: UserData) -> web.Response:
    watched_branch_index = int(request.match_info['watched_branch_index'])
    if watched_branch_index >= len(watched_branches):
        raise web.HTTPNotFound()
    return await render_template(
        'ci',
        request,
        userdata,
        'prs.html',
        {'use_tailwind': True, 'watched_branch_index': watched_branch_index},
    )


@routes.get('/api/v1alpha/retried_tests')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_retried_tests(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]

    after = request.rel_url.query.get('after')
    cursor = request.rel_url.query.get('cursor')
    try:
        limit = min(int(request.rel_url.query.get('limit', 500)), 500)
    except ValueError as exc:
        raise web.HTTPBadRequest(text='limit must be an integer') from exc
    if limit <= 0:
        raise web.HTTPBadRequest(text='limit must be a positive integer')

    conditions = []
    args: list = []

    if after is not None:
        try:
            after_dt = isoparse(after)
        except ValueError as exc:
            raise web.HTTPBadRequest(
                text=f'invalid value for after: {after!r} (expected ISO 8601 timestamp with timezone, e.g. 2026-02-24T00:00:00Z)'
            ) from exc
        if after_dt.tzinfo is None:
            raise web.HTTPBadRequest(
                text=f'invalid value for after: {after!r} (must include timezone info, e.g. 2026-02-24T00:00:00Z)'
            )
        after_utc = after_dt.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        conditions.append('retried_at >= %s')
        args.append(after_utc)
    else:
        conditions.append('retried_at >= NOW() - INTERVAL 14 DAY')

    if cursor is not None:
        try:
            conditions.append('id < %s')
            args.append(int(cursor))
        except ValueError as exc:
            raise web.HTTPBadRequest(text='cursor must be an integer') from exc

    where = 'WHERE ' + ' AND '.join(conditions)

    rows = [
        row
        async for row in db.execute_and_fetchall(
            f"""
SELECT id, batch_id, job_id, job_name, state, exit_code, pr_number,
       target_branch, source_branch, source_sha, retried_by, retried_at
FROM retried_tests
{where}
ORDER BY id DESC
LIMIT %s
""",
            [*args, limit + 1],
        )
    ]

    has_more = len(rows) > limit
    if has_more:
        rows = rows[:limit]

    return json_response({
        'rows': [
            {
                'id': r['id'],
                'batch_id': r['batch_id'],
                'job_id': r['job_id'],
                'job_name': r['job_name'],
                'state': r['state'],
                'exit_code': r['exit_code'],
                'pr_number': r['pr_number'],
                'target_branch': r['target_branch'],
                'source_branch': r['source_branch'],
                'source_sha': r['source_sha'],
                'retried_by': r['retried_by'],
                'retried_at': r['retried_at'].replace(tzinfo=timezone.utc).isoformat(),
            }
            for r in rows
        ],
        'cursor': rows[-1]['id'] if has_more else None,
        'has_more': has_more,
    })


_EVENT_COLUMNS = (
    'id',
    'event',
    'target_branch',
    'pr_number',
    'username',
    'batch_id',
    'source_sha',
    'target_sha',
    'previous_sha',
    'namespace',
    'service',
    'merge_uuid',
    'message',
)


def _bool_query_param(query, name: str, *, default: bool) -> bool:
    value = query.get(name)
    if value is None:
        return default
    if value in ('true', '1'):
        return True
    if value in ('false', '0'):
        return False
    raise web.HTTPBadRequest(text=f'{name} must be true or false')


@routes.get('/api/v1alpha/events')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_events(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    query = request.rel_url.query

    try:
        limit = min(int(query.get('limit', 100)), 500)
    except ValueError as exc:
        raise web.HTTPBadRequest(text='limit must be an integer') from exc
    if limit <= 0:
        raise web.HTTPBadRequest(text='limit must be a positive integer')

    conditions = []
    args: list = []

    if (target_branch := query.get('target_branch')) is not None:
        conditions.append('target_branch = %s')
        args.append(target_branch)

    if (pr := query.get('pr')) is not None:
        try:
            args.append(int(pr))
        except ValueError as exc:
            raise web.HTTPBadRequest(text='pr must be an integer') from exc
        conditions.append('pr_number = %s')

    if (event := query.get('event')) is not None:
        try:
            args.append(CIEvent(event).value)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=f'unknown event: {event!r}') from exc
        conditions.append('event = %s')

    if (since_ms := query.get('since_ms')) is not None:
        try:
            since = datetime.fromtimestamp(int(since_ms) / 1000, tz=timezone.utc)
        except (ValueError, OverflowError, OSError) as exc:
            raise web.HTTPBadRequest(text='since_ms must be an integer timestamp') from exc
        # time is stored as naive UTC
        conditions.append('time >= %s')
        args.append(since.replace(tzinfo=None))

    error_sql, error_args = error_condition()
    if _bool_query_param(query, 'errors_only', default=False):
        conditions.append(error_sql)
        args.extend(error_args)
    if not _bool_query_param(query, 'include_pr_events', default=True):
        # PR-scoped errors stay, so a PR's failures still show without its routine events
        conditions.append(f'(pr_number IS NULL OR {error_sql})')
        args.extend(error_args)

    if (cursor := query.get('cursor')) is not None:
        try:
            args.append(int(cursor))
        except ValueError as exc:
            raise web.HTTPBadRequest(text='cursor must be an integer') from exc
        conditions.append('id < %s')

    where = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''

    rows = [
        row
        async for row in db.execute_and_fetchall(
            f"""
SELECT {', '.join(_EVENT_COLUMNS)}, time
FROM ci_events
{where}
ORDER BY id DESC
LIMIT %s
""",
            [*args, limit + 1],
        )
    ]

    has_more = len(rows) > limit
    if has_more:
        rows = rows[:limit]

    return json_response({
        'rows': [
            {
                **{column: r[column] for column in _EVENT_COLUMNS},
                'time': r['time'].replace(tzinfo=timezone.utc).isoformat(),
                'is_error': is_error(r['event'], r['message']),
            }
            for r in rows
        ],
        'cursor': rows[-1]['id'] if has_more else None,
        'has_more': has_more,
    })


def _pr_config_json(cfg: PRConfig) -> dict:
    return {
        **cfg,
        'assignees': list(cfg['assignees']),
        'reviewers': list(cfg['reviewers']),
        'labels': list(cfg['labels']),
    }


def _pr_flat_json(cfg: PRConfig, wb: WatchedBranchConfig) -> dict:
    return {
        'number': cfg['number'],
        'title': cfg['title'],
        'wb_index': wb['index'],
        'wb_name': wb['branch'],
        'build_state': cfg['build_state'],
        'out_of_date': cfg['out_of_date'],
        'gh_statuses': cfg['gh_statuses'],
        'labels': list(cfg['labels']),
        'source_branch_name': cfg['source_branch_name'],
        'review_state': cfg['review_state'],
        'author': cfg['author'],
        'stack_entry': cfg['stack_entry'],
        'stack': cfg['stack'],
        'display_only': cfg['display_only'],
    }


def _wb_config_json(cfg: Dict[str, Any]) -> dict:
    return {
        **cfg,
        'prs': [_pr_config_json(pr) for pr in cfg['prs']],
        'gh_status_names': list(cfg['gh_status_names']),
    }


@routes.get('/api/v1alpha/watched_branches')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_watched_branches(_request: web.Request, _) -> web.Response:
    # Branch identity and config only; CI state is on the status endpoints
    result = [
        {
            'index': wb.index,
            'branch': wb.branch.name,
            'branch_fqn': wb.branch.short_str(),
            'repo': wb.branch.repo.short_str(),
            'sha': wb.sha,
            'deployable': wb.deployable,
            'mergeable': wb.mergeable,
        }
        for wb in watched_branches
    ]
    return json_response({'branches': result})


@routes.get('/api/v1alpha/watched_branches/{branch}/prs')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_watched_branch_prs(request: web.Request, _) -> web.Response:
    wb = _wb_by_branch(request.match_info['branch'])
    config = await watched_branch_config(request.app, wb, wb.index)
    return json_response([_pr_config_json(pr) for pr in config['prs']])


@routes.get('/api/v1alpha/watched_branches/{branch}/prs/{number}')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_watched_branch_pr(request: web.Request, _) -> web.Response:
    wb = _wb_by_branch(request.match_info['branch'])
    try:
        pr_number = int(request.match_info['number'])
    except ValueError as exc:
        raise web.HTTPBadRequest(text='PR number must be an integer') from exc

    if wb.prs and pr_number in wb.prs:
        pr = wb.prs[pr_number]
        result = _pr_config_json(await pr_config(request.app, pr))
        result.update(await _active_pr_json(wb, pr, request.app[AppKeys.DB]))
        return json_response(result)

    if pr_number in wb.stacked_prs:
        return json_response(_pr_config_json(stacked_pr_config(wb, wb.stacked_prs[pr_number])))

    try:
        summary = await fetch_pr_summary(
            request.app[AppKeys.GH_CLIENT], wb.branch.repo.owner, wb.branch.repo.name, pr_number
        )
    except (GitHubGraphQLError, GitHubCallFailed, gidgethub.HTTPException) as exc:
        log.exception('GitHub API error fetching PR %s', pr_number)
        raise web.HTTPBadGateway(text='GitHub API error') from exc
    except ClientError as exc:
        log.exception('GitHub API network error fetching PR %s', pr_number)
        raise web.HTTPBadGateway(text='GitHub API unreachable') from exc
    if summary is None:
        raise web.HTTPNotFound()
    return json_response({
        'number': summary.number,
        'title': summary.title,
        'labels': summary.labels,
        'merged': summary.merged,
        'merge_commit_sha': summary.merge_commit_sha,
        'stack_entry': stack_entry_json(summary.stack_position),
        # a stack based on another branch isn't this branch's
        'stack': (
            stack_json(summary.stack)
            if summary.stack is not None and summary.stack.base_ref_name == wb.branch.name
            else None
        ),
    })


@routes.get('/api/v1alpha/namespaces')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_namespaces(request: web.Request, _) -> web.Response:
    namespaces = await _fetch_active_namespaces(request.app[AppKeys.DB])
    return json_response(namespaces)


def _lookup_developer(username: str, userdata: UserData) -> User:
    if username == 'me':
        username = userdata['username']
    user = next((u for u in AUTHORIZED_USERS if u.hail_username == username), None)
    if user is None:
        raise web.HTTPNotFound(text='No such dev-authorized user. Check AUTHORIZED_USERS in constants.py.')
    return user


@routes.get('/api/v1alpha/developers')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developers(_request: web.Request, _: UserData) -> web.Response:
    return json_response([{'hail_username': u.hail_username, 'gh_username': u.gh_username} for u in AUTHORIZED_USERS])


@routes.get('/api/v1alpha/developers/{username}')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developer(request: web.Request, userdata: UserData) -> web.Response:
    user = _lookup_developer(request.match_info['username'], userdata)
    return json_response({'hail_username': user.hail_username, 'gh_username': user.gh_username})


@routes.get('/api/v1alpha/developers/{username}/prs')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developer_prs(request: web.Request, userdata: UserData) -> web.Response:
    user = _lookup_developer(request.match_info['username'], userdata)
    wbs = [await watched_branch_config(request.app, wb, i) for i, wb in enumerate(watched_branches)]
    open_prs = [_pr_flat_json(pr, wb) for wb in wbs for pr in wb['prs'] if is_pr_author(user.gh_username, pr)]
    reviewer_prs = [_pr_flat_json(pr, wb) for wb in wbs for pr in wb['prs'] if is_pr_reviewer(user.gh_username, pr)]
    action_required_prs = [
        _pr_flat_json(pr, wb) for wb in wbs for pr in wb['prs'] if pr_requires_action(user.gh_username, pr)
    ]
    return json_response({'open': open_prs, 'reviewer': reviewer_prs, 'action_required': action_required_prs})


@routes.get('/api/v1alpha/developers/{username}/prs/open')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developer_prs_open(request: web.Request, userdata: UserData) -> web.Response:
    user = _lookup_developer(request.match_info['username'], userdata)
    wbs = [await watched_branch_config(request.app, wb, i) for i, wb in enumerate(watched_branches)]
    return json_response([
        _pr_flat_json(pr, wb) for wb in wbs for pr in wb['prs'] if is_pr_author(user.gh_username, pr)
    ])


@routes.get('/api/v1alpha/developers/{username}/prs/reviewer')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developer_prs_reviewer(request: web.Request, userdata: UserData) -> web.Response:
    user = _lookup_developer(request.match_info['username'], userdata)
    wbs = [await watched_branch_config(request.app, wb, i) for i, wb in enumerate(watched_branches)]
    return json_response([
        _pr_flat_json(pr, wb) for wb in wbs for pr in wb['prs'] if is_pr_reviewer(user.gh_username, pr)
    ])


@routes.get('/api/v1alpha/developers/{username}/prs/action_required')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developer_prs_action_required(request: web.Request, userdata: UserData) -> web.Response:
    user = _lookup_developer(request.match_info['username'], userdata)
    wbs = [await watched_branch_config(request.app, wb, i) for i, wb in enumerate(watched_branches)]
    return json_response([
        _pr_flat_json(pr, wb) for wb in wbs for pr in wb['prs'] if pr_requires_action(user.gh_username, pr)
    ])


@routes.get('/api/v1alpha/developers/{username}/dev_deploys')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_developer_dev_deploys(request: web.Request, userdata: UserData) -> web.Response:
    user = _lookup_developer(request.match_info['username'], userdata)
    batch_client = request.app[AppKeys.BATCH_CLIENT]
    dev_deploys_iter = batch_client.list_batches(f'user={user.hail_username} dev_deploy=1', limit=10)
    dev_deploys = sorted([b async for b in dev_deploys_iter], key=lambda b: b.id, reverse=True)
    return json_response([await b.last_known_status() for b in dev_deploys])


@routes.get('/api/v1alpha/authorized_shas')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_authorized_shas(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    rows = [r['sha'] async for r in db.execute_and_fetchall('SELECT sha FROM authorized_shas ORDER BY sha')]
    return json_response(rows)


@routes.get('/api/v1alpha/teams')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_teams(_request: web.Request, _) -> web.Response:
    result: Dict[str, list] = {team: [] for team in TEAMS}
    for user in AUTHORIZED_USERS:
        for team in user.teams:
            if team in result:
                result[team].append({'gh_username': user.gh_username, 'hail_username': user.hail_username})
    return json_response(result)


@routes.post('/api/v1alpha/freeze')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_freeze(request: web.Request, userdata: UserData) -> web.Response:
    app = request.app
    if app[AppKeys.FROZEN_MERGE_DEPLOY]:
        raise web.HTTPConflict(text='CI is already frozen.')
    await app[AppKeys.DB].execute_update('UPDATE globals SET frozen_merge_deploy = 1;')
    app[AppKeys.FROZEN_MERGE_DEPLOY] = True
    await record_event(app[AppKeys.DB], CIEvent.FROZEN, username=userdata['username'])
    return json_response({'frozen': True})


@routes.post('/api/v1alpha/unfreeze')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_unfreeze(request: web.Request, userdata: UserData) -> web.Response:
    app = request.app
    if not app[AppKeys.FROZEN_MERGE_DEPLOY]:
        raise web.HTTPConflict(text='CI is already unfrozen.')
    await app[AppKeys.DB].execute_update('UPDATE globals SET frozen_merge_deploy = 0;')
    app[AppKeys.FROZEN_MERGE_DEPLOY] = False
    await record_event(app[AppKeys.DB], CIEvent.UNFROZEN, username=userdata['username'])
    return json_response({'frozen': False})


def _expected_background_loops() -> Dict[str, int]:
    loops = {cleanup_old_events.__name__: ci_status.HOURLY_LOOP_STALE_MS}
    if DEFAULT_NAMESPACE == 'default':
        loops[update_envoy_configs.__name__] = ci_status.LOOP_STALE_MS
        loops[cleanup_expired_namespaces.__name__] = ci_status.LOOP_STALE_MS
    return loops


def _health_problems(app: web.Application) -> List[str]:
    return ci_status.health_problems(
        watched_branches,
        now_ms=time_msecs(),
        started_at_ms=app[AppKeys.STARTED_AT_MS],
        last_webhook_ms=app[AppKeys.LAST_WEBHOOK_MS],
        loop_last_success_ms=app[AppKeys.LOOP_LAST_SUCCESS_MS],
        expected_loops=_expected_background_loops(),
    )


@routes.get('/api/v1alpha/ci_developer_status')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_ci_developer_status(request: web.Request, _) -> web.Response:
    app = request.app
    frozen = app[AppKeys.FROZEN_MERGE_DEPLOY]
    return json_response({
        'started_at_ms': app[AppKeys.STARTED_AT_MS],
        'ci_unhealthy': bool(_health_problems(app)),
        'frozen': frozen,
        'branches': [await ci_status.developer_branch_status(wb, app[AppKeys.DB], frozen) for wb in watched_branches],
    })


@routes.get('/api/v1alpha/ci_operator_status')
@auth.authenticated_users_with_permission(SystemPermission.READ_DEPLOYED_SYSTEM_STATE, redirect=False)
async def api_ci_operator_status(request: web.Request, _) -> web.Response:
    app = request.app
    loop_last_success_ms = app[AppKeys.LOOP_LAST_SUCCESS_MS]
    return json_response({
        'started_at_ms': app[AppKeys.STARTED_AT_MS],
        'health_problems': _health_problems(app),
        'github': {
            'last_webhook_ms': app[AppKeys.LAST_WEBHOOK_MS],
            'last_api_error': ci_status.latest_github_api_error(watched_branches),
        },
        'loops': {loop: {'last_success_ms': loop_last_success_ms.get(loop)} for loop in _expected_background_loops()},
        'branches': [ci_status.operator_branch_status(wb) for wb in watched_branches],
    })


@routes.post('/api/v1alpha/watched_branches/{branch}/prs/{number}/retry')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_retry_pr(request: web.Request, userdata: UserData) -> web.Response:
    wb = _wb_by_branch(request.match_info['branch'])
    try:
        pr_number = int(request.match_info['number'])
    except ValueError as exc:
        raise web.HTTPBadRequest(text='PR number must be an integer') from exc
    if pr_number in wb.stacked_prs:
        raise web.HTTPBadRequest(
            text='Retry cannot be requested because this PR is stacked on another PR, so is not built.'
        )
    if pr_number not in wb.prs:
        raise web.HTTPNotFound()
    pr = wb.prs[pr_number]
    params = {}
    if request.content_type == 'application/json' and request.content_length:
        params = await json_request(request)
    tactical = params.get('tactical', False)
    if not isinstance(tactical, bool):
        raise web.HTTPBadRequest(text="'tactical' must be a JSON boolean")
    error = await asyncio.shield(
        _retry_pr_core(wb, pr, request.app, userdata['username'], tactical=tactical, wait_for_build=False)
    )
    if error:
        raise web.HTTPBadRequest(text=error)
    return web.Response(status=200)


@routes.post('/api/v1alpha/authorize_sha')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_authorize_sha(request: web.Request, userdata: UserData) -> web.Response:
    params = await json_request(request)
    if not isinstance(params, dict):
        raise web.HTTPBadRequest(text='Request body must be a JSON object')
    sha = str(params.get('sha', '')).strip().lower()
    if not is_full_sha(sha):
        raise web.HTTPBadRequest(text='sha must be 40 hex characters')
    db = request.app[AppKeys.DB]
    await db.execute_insertone('INSERT INTO authorized_shas (sha) VALUES (%s);', sha)
    log.info(f'authorized sha: {sha}')
    await record_event(db, CIEvent.SHA_AUTHORIZED, username=userdata['username'], source_sha=sha)
    return web.Response(status=201)


@routes.get('/api/v1alpha/namespaces/{namespace}')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_get_namespace(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    namespaces = await _fetch_active_namespaces(db, namespace=namespace)
    if not namespaces:
        raise web.HTTPNotFound()
    return json_response(namespaces[0])


@routes.put('/api/v1alpha/namespaces/{namespace}')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_put_namespace(request: web.Request, userdata: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    existing = await db.execute_and_fetchone('SELECT 1 FROM active_namespaces WHERE namespace = %s', (namespace,))
    if existing:
        return json_response({'namespace': namespace})
    await db.execute_insertone('INSERT INTO active_namespaces (`namespace`) VALUES (%s)', (namespace,))
    await record_event(db, CIEvent.NAMESPACE_CREATED, username=userdata['username'], namespace=namespace)
    return web.Response(status=201)


@routes.delete('/api/v1alpha/namespaces/{namespace}')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_delete_namespace(request: web.Request, userdata: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    if await remove_namespace_from_db(db, namespace):
        await record_event(db, CIEvent.NAMESPACE_DELETED, username=userdata['username'], namespace=namespace)
    return web.Response(status=204)


@routes.get('/api/v1alpha/namespaces/{namespace}/services/{service}')
@auth.authenticated_users_with_permission(SystemPermission.READ_CI, redirect=False)
async def api_get_namespace_service(request: web.Request, _) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    service = request.match_info['service']
    record = await db.select_and_fetchone(
        'SELECT * FROM deployed_services WHERE namespace = %s AND service = %s', (namespace, service)
    )
    if not record:
        raise web.HTTPNotFound()
    return json_response(dict(record))


@routes.put('/api/v1alpha/namespaces/{namespace}/services/{service}')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_put_namespace_service(request: web.Request, userdata: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    service = request.match_info['service']
    existing = await db.select_and_fetchone(
        'SELECT 1 FROM deployed_services WHERE namespace = %s AND service = %s', (namespace, service)
    )
    if existing:
        return json_response({'namespace': namespace, 'service': service})
    await db.execute_insertone(
        'INSERT INTO deployed_services (`namespace`, `service`) VALUES (%s, %s)', (namespace, service)
    )
    await record_event(db, CIEvent.SERVICE_ADDED, username=userdata['username'], namespace=namespace, service=service)
    return web.Response(status=201)


@routes.patch('/api/v1alpha/namespaces/{namespace}/services/{service}')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_update_namespace_service(request: web.Request, userdata: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    service = request.match_info['service']
    params = await json_request(request)
    if not isinstance(params, dict):
        raise web.HTTPBadRequest(text='Request body must be a JSON object')
    rate_limit_rps = params.get('rate_limit_rps')
    await db.execute_update(
        'UPDATE deployed_services SET rate_limit_rps = %s WHERE namespace = %s AND service = %s',
        (rate_limit_rps, namespace, service),
    )
    await record_event(
        db,
        CIEvent.SERVICE_EDITED,
        username=userdata['username'],
        namespace=namespace,
        service=service,
        message=f'rate_limit_rps: {rate_limit_rps}',
    )
    return web.Response(status=200)


@routes.delete('/api/v1alpha/namespaces/{namespace}/services/{service}')
@auth.authenticated_users_with_permission(SystemPermission.MANAGE_CI, redirect=False)
async def api_delete_namespace_service(request: web.Request, userdata: UserData) -> web.Response:
    db = request.app[AppKeys.DB]
    namespace = request.match_info['namespace']
    service = request.match_info['service']
    await db.execute_update('DELETE FROM deployed_services WHERE namespace = %s AND service = %s', (namespace, service))
    await record_event(db, CIEvent.SERVICE_DELETED, username=userdata['username'], namespace=namespace, service=service)
    return web.Response(status=204)


async def cleanup_expired_namespaces(db: Database):
    assert DEFAULT_NAMESPACE == 'default'
    expired_namespaces = [
        record['namespace']
        async for record in db.execute_and_fetchall(
            'SELECT namespace FROM active_namespaces WHERE expiration_time < UTC_TIMESTAMP()'
        )
    ]
    for namespace in expired_namespaces:
        assert namespace != 'default'
        log.info(f'Cleaning up expired namespace: {namespace}')
        await remove_namespace_from_db(db, namespace)
        await record_event(db, CIEvent.NAMESPACE_EXPIRED_CLEANUP, namespace=namespace)


# Re-apply unchanged configs this often so manual edits to the configmaps are still reverted.
ENVOY_CONFIG_REAPPLY_SECS = 300


async def update_envoy_configs(db: Database, k8s_client, last_applied: Dict[str, Tuple[dict, dict, float]]):
    assert DEFAULT_NAMESPACE == 'default'
    api_response = await k8s_client.list_namespace()
    live_namespaces = list(ns.metadata.name for ns in api_response.items)

    for proxy in ('gateway', 'internal-gateway'):
        cds, rds = await generate_envoy_configs(db, proxy, live_namespaces)
        previous = last_applied.get(proxy)
        if (
            previous is not None
            and previous[:2] == (cds, rds)
            and time.monotonic() - previous[2] < ENVOY_CONFIG_REAPPLY_SECS
        ):
            continue
        configmap_name = f'{proxy}-xds-config'
        configmap = await k8s_client.read_namespaced_config_map(
            name=configmap_name,
            namespace=DEFAULT_NAMESPACE,
        )
        configmap.data['cds.yaml'] = yaml.dump(cds)
        configmap.data['rds.yaml'] = yaml.dump(rds)
        await k8s_client.patch_namespaced_config_map(
            name=configmap_name,
            namespace=DEFAULT_NAMESPACE,
            body=configmap,
        )
        last_applied[proxy] = (cds, rds, time.monotonic())


async def generate_envoy_configs(db: Database, proxy: str, namespaces: Optional[List[str]] = None) -> Tuple[dict, dict]:
    if namespaces is None:
        namespace_filter = ''
    else:
        namespace_filter = "WHERE active_namespaces.namespace IN (" + ",".join('%s' for _ in namespaces) + ")"

    services_per_namespace: Dict[str, List[Service]] = defaultdict(list)
    async for r in db.execute_and_fetchall(
        f"""
SELECT active_namespaces.namespace, service, rate_limit_rps
FROM active_namespaces
LEFT JOIN deployed_services
ON active_namespaces.namespace = deployed_services.namespace
{namespace_filter}
""",
        namespaces,
    ):
        services_per_namespace[r['namespace']].append(Service(r['service'], r['rate_limit_rps']))

    assert DEFAULT_NAMESPACE in services_per_namespace
    default_services = services_per_namespace.pop(DEFAULT_NAMESPACE)
    assert set(['batch', 'auth', 'batch-driver', 'ci']).issubset(set(s.name for s in default_services)), (
        default_services
    )

    cds_config = create_cds_response(default_services, services_per_namespace, proxy)
    rds_config = create_rds_response(default_services, services_per_namespace, proxy, domain=DOMAIN)
    return cds_config, rds_config


async def update_loop(app: web.Application):
    wb: Optional[WatchedBranch] = None
    while True:
        try:
            for wb in watched_branches:
                log.info(f'updating {wb.branch.short_str()}')
                await wb.update(
                    app[AppKeys.DB], app[AppKeys.BATCH_CLIENT], app[AppKeys.GH_CLIENT], app[AppKeys.FROZEN_MERGE_DEPLOY]
                )
        except concurrent.futures.CancelledError:
            raise
        except Exception:  # pylint: disable=broad-except
            # WatchedBranch._update records the update_failed event
            if wb:
                log.exception(f'{wb.branch.short_str()} update failed due to exception')
        await asyncio.sleep(300)


class AppKeys(CommonAiohttpAppKeys):
    DB = web.AppKey('db', Database)
    GH_CLIENT = web.AppKey('github_client', gh_aiohttp.GitHubAPI)
    BATCH_CLIENT = web.AppKey('batch_client', BatchClient)
    FROZEN_MERGE_DEPLOY = web.AppKey('frozen_merge_deploy', bool)
    TASK_MANAGER = web.AppKey('task_manager', aiotools.BackgroundTaskManager)
    DEVELOPERS = web.AppKey('developers', List[UserData])
    EXIT_STACK = web.AppKey('exit_stack', AsyncExitStack)
    STARTED_AT_MS = web.AppKey('started_at_ms', int)
    LAST_WEBHOOK_MS = web.AppKey('last_webhook_ms', Dict[str, int])
    LOOP_LAST_SUCCESS_MS = web.AppKey('loop_last_success_ms', Dict[str, int])


async def on_startup(app: web.Application):
    app[AppKeys.STARTED_AT_MS] = time_msecs()
    app[AppKeys.LAST_WEBHOOK_MS] = {}
    app[AppKeys.LOOP_LAST_SUCCESS_MS] = {}

    exit_stack = AsyncExitStack()
    app[AppKeys.EXIT_STACK] = exit_stack

    # 60s timeout: bulk GitHub GraphQL PR status fetches can take 10-30s.
    client_session = httpx.client_session(timeout=60)
    exit_stack.push_async_callback(client_session.close)

    app[AppKeys.CLIENT_SESSION] = client_session
    app[AppKeys.GH_CLIENT] = gh_aiohttp.GitHubAPI(client_session.client_session, 'ci', oauth_token=oauth_token)
    app[AppKeys.BATCH_CLIENT] = await BatchClient.create('ci')
    exit_stack.push_async_callback(app[AppKeys.BATCH_CLIENT].close)

    app[AppKeys.DB] = Database()
    await app[AppKeys.DB].async_init()
    exit_stack.push_async_callback(app[AppKeys.DB].async_close)

    row = await app[AppKeys.DB].select_and_fetchone("""
SELECT frozen_merge_deploy FROM globals;
""")

    app[AppKeys.FROZEN_MERGE_DEPLOY] = bool(row['frozen_merge_deploy'])
    app[AppKeys.TASK_MANAGER] = aiotools.BackgroundTaskManager()
    exit_stack.callback(app[AppKeys.TASK_MANAGER].shutdown)

    await record_event(
        app[AppKeys.DB],
        CIEvent.CI_STARTED,
        message=f'version: {os.environ.get("HAIL_SHA")}\npod: {os.environ.get("HOSTNAME")}',
    )
    app[AppKeys.TASK_MANAGER].ensure_future(
        periodically_call(3600, record_success(cleanup_old_events, app[AppKeys.LOOP_LAST_SUCCESS_MS]), app[AppKeys.DB])
    )

    if GITHUB_WEBHOOK_SECRET is not None:
        log.info('github webhook signature verification: enabled')
    elif DEFAULT_NAMESPACE == 'default':
        log.error('github webhook signature verification: DISABLED')
        await record_event(
            app[AppKeys.DB],
            CIEvent.GITHUB_WEBHOOK_VERIFICATION_DISABLED,
            message='no webhook secret configured; see dev-docs/services/ci/github-webhook-secret.md',
        )
    else:
        log.warning('github webhook signature verification: DISABLED')

    if DEFAULT_NAMESPACE == 'default':
        kubernetes_asyncio.config.load_incluster_config()
        k8s_client = kubernetes_asyncio.client.CoreV1Api()
        last_applied_envoy_configs: Dict[str, Tuple[dict, dict, float]] = {}
        app[AppKeys.TASK_MANAGER].ensure_future(
            periodically_call(
                10,
                record_success(update_envoy_configs, app[AppKeys.LOOP_LAST_SUCCESS_MS]),
                app[AppKeys.DB],
                k8s_client,
                last_applied_envoy_configs,
            )
        )
        app[AppKeys.TASK_MANAGER].ensure_future(
            periodically_call(
                10, record_success(cleanup_expired_namespaces, app[AppKeys.LOOP_LAST_SUCCESS_MS]), app[AppKeys.DB]
            )
        )

    async with hail_credentials() as creds:
        headers = await creds.auth_headers()
    users = await retry_transient_errors(
        client_session.get_read_json,
        deploy_config.url('auth', '/api/v1alpha/users'),
        headers=headers,
    )
    app[AppKeys.DEVELOPERS] = [
        u for u in users if u['system_permissions'].get(SystemPermission.MANAGE_CI, False) and u['state'] == 'active'
    ]

    global watched_branches
    watched_branches = [
        WatchedBranch(index, FQBranch.from_short_str(bss), deployable, mergeable, app[AppKeys.DEVELOPERS])
        for (index, [bss, deployable, mergeable]) in enumerate(
            json.loads(os.environ.get('HAIL_WATCHED_BRANCHES', '[]'))
        )
    ]

    app[AppKeys.TASK_MANAGER].ensure_future(update_loop(app))


async def on_cleanup(app: web.Application):
    await app[AppKeys.EXIT_STACK].aclose()


def run():
    uvloopx.install()

    install_profiler_if_requested('ci')

    app = web.Application(
        middlewares=[
            check_csrf_token,
            monitor_endpoints_middleware,
        ]
    )
    setup_aiohttp_jinja2(app, 'ci')
    setup_aiohttp_session(app)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    setup_common_static_routes(routes)
    routes.static('/ci/static/compiled-js', f'{CI_ROOT}/static/compiled-js')
    app.add_routes(routes)
    app.router.add_get("/metrics", server_stats)

    web.run_app(
        deploy_config.prefix_application(app, 'ci'),
        host='0.0.0.0',
        port=5000,
        access_log_class=AccessLogger,
        ssl_context=deploy_config.server_ssl_context(),
    )
