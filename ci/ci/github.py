import asyncio
import concurrent.futures
import datetime
import functools
import json
import logging
import os
import random
import re
import secrets
import time
import traceback
from shlex import quote as shq
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)

import aiohttp
import aiohttp.client_exceptions
import gidgethub
import prometheus_client as pc  # type: ignore
import yaml
import zulip
from gidgethub import aiohttp as gh_aiohttp

from gear import Database, UserData
from hailtop.batch_client.aioclient import Batch, BatchClient
from hailtop.config import get_deploy_config
from hailtop.utils import RETRY_FUNCTION_SCRIPT, CalledProcessError, check_shell, check_shell_output, time_msecs

from .build import BuildConfiguration, Code
from .build_selection import compute_requested_steps
from .constants import AUTHORIZED_USERS, COMPILER_TEAM, GITHUB_CLONE_URL, GITHUB_STATUS_CONTEXT, SERVICES_TEAM
from .environment import CLOUD, DEPLOY_STEPS, REGION
from .events import CIEvent, record_event
from .globals import is_test_deployment
from .utils import GithubStatus, add_deployed_services, github_status

repos_lock = asyncio.Lock()

log = logging.getLogger('ci')

deploy_config = get_deploy_config()

zulip_client: Optional[zulip.Client] = None
if os.path.exists("/zulip-config/.zuliprc"):
    zulip_client = zulip.Client(config_file="/zulip-config/.zuliprc")

TRACKED_PRS = pc.Gauge('ci_tracked_prs', 'PRs currently being monitored by CI', ['build_state', 'review_state'])
WATCHED_BRANCH_UPDATE_LATENCY = pc.Gauge(
    'ci_watched_branch_update_latency_seconds',
    'Duration of the most recent WatchedBranch update cycle',
)

MAX_CONCURRENT_PR_BATCHES = 3


def select_random_teammate(team):
    return random.choice([user for user in AUTHORIZED_USERS if team in user.teams])


async def sha_already_alerted(db: Database, sha: str) -> bool:
    record = await db.select_and_fetchone(
        """
SELECT sha
FROM alerted_failed_shas
WHERE sha = %s
""",
        (sha,),
    )
    return record is not None


async def send_zulip_deploy_failure_message(message: str, db: Database, target_branch: str, sha: Optional[str]):
    if zulip_client is None:
        log.info('Zulip integration is not enabled. No config file found')
        return

    if sha is not None:
        alerted = await sha_already_alerted(db, sha)
        if alerted:
            log.info(f'Already alerted failure to Zulip for sha {sha}')
            return

    request = {
        'type': 'stream',
        'to': 'team',
        'topic': 'CI Deploy Failure',
        'content': message,
    }
    result = zulip_client.send_message(request)
    log.info(result)
    await record_event(db, CIEvent.DEPLOY_FAILURE_ALERTED, target_branch=target_branch, target_sha=sha)

    if sha is not None:
        await db.execute_insertone(
            """
INSERT INTO alerted_failed_shas (sha) VALUES (%s)
""",
            (sha,),
        )


class Repo:
    def __init__(self, owner, name):
        assert isinstance(owner, str)
        assert isinstance(name, str)
        self.owner = owner
        self.name = name
        self.url = f'{GITHUB_CLONE_URL}{owner}/{name}.git'

    def __eq__(self, other):
        return self.owner == other.owner and self.name == other.name

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((self.owner, self.name))

    def __str__(self):
        return json.dumps(self.to_dict())

    @staticmethod
    def from_short_str(s):
        pieces = s.split("/")
        assert len(pieces) == 2, f'{pieces} {s}'
        return Repo(pieces[0], pieces[1])

    def short_str(self):
        return f'{self.owner}/{self.name}'

    @staticmethod
    def from_json(d):
        assert isinstance(d, dict), f'{type(d)} {d}'
        assert 'owner' in d, d
        assert 'name' in d, d
        return Repo(d['owner'], d['name'])

    def to_dict(self):
        return {'owner': self.owner, 'name': self.name}

    @staticmethod
    def from_gh_json(d):
        assert isinstance(d, dict), f'{type(d)} {d}'
        assert 'owner' in d, d
        assert 'login' in d['owner'], d
        assert 'name' in d, d
        return Repo(d['owner']['login'], d['name'])


class FQBranch:
    def __init__(self, repo, name):
        assert isinstance(repo, Repo)
        assert isinstance(name, str)
        self.repo = repo
        self.name = name

    def __eq__(self, other):
        return self.repo == other.repo and self.name == other.name

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((self.repo, self.name))

    def __str__(self):
        return json.dumps(self.to_dict())

    @staticmethod
    def from_short_str(s):
        pieces = s.split(":")
        assert len(pieces) == 2, f'{pieces} {s}'
        return FQBranch(Repo.from_short_str(pieces[0]), pieces[1])

    def short_str(self) -> str:
        return f'{self.repo.short_str()}:{self.name}'

    @staticmethod
    def from_gh_json(d):
        assert isinstance(d, dict), f'{type(d)} {d}'
        assert 'repo' in d, d
        assert 'ref' in d, d
        return FQBranch(Repo.from_gh_json(d['repo']), d['ref'])

    @staticmethod
    def from_json(d):
        assert isinstance(d, dict), f'{type(d)} {d}'
        assert 'repo' in d, d
        assert 'name' in d, d
        return FQBranch(Repo.from_json(d['repo']), d['name'])

    def to_dict(self):
        return {'repo': self.repo.to_dict(), 'name': self.name}


# record the context for a merge failure
class MergeFailureBatch:
    def __init__(self, exception: BaseException, attributes: Dict[str, str]):
        self.exception = exception
        self.attributes = attributes


class GitHubCallFailed(Exception):
    """A GitHub call that still failed after retries, with which call it was."""

    def __init__(self, what: str, cause: BaseException):
        super().__init__(f'{what}: {cause}')
        self.what = what
        self.cause = cause


def describe_exception(e: BaseException) -> str:
    if isinstance(e, GitHubCallFailed):
        return f'{e.what}: {describe_exception(e.cause)}'
    if isinstance(e, CalledProcessError):
        stdout = e.stdout.decode('utf-8', errors='replace')
        stderr = e.stderr.decode('utf-8', errors='replace')
        return f'command exited with status {e.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}'
    if isinstance(e, gidgethub.HTTPException):
        return f'{int(e.status_code)} {type(e).__name__}: {e}'
    return ''.join(traceback.format_exception_only(type(e), e))


ASSIGN_SERVICES = '#assign services'
ASSIGN_COMPILER = '#assign compiler'

HIGH_PRIORITY = 'prio:high'
STACKED_PR = 'stacked PR'
WIP = 'WIP'
DO_NOT_TEST = 'do-not-test'
RERUN_ALL_TESTS = 'rerun all tests'

DO_NOT_MERGE = {STACKED_PR, WIP}

GITHUB_ASYNC_MERGE_HEADERS = {'X-GitHub-Api-Version': '2026-03-10'}

MergeResult = Literal['merged', 'pending', 'failed']
MergePausedReason = Literal['frozen', 'deploying']


class PendingMerge(NamedTuple):
    pr_number: int
    # None if GitHub reported the merge as already in flight without telling us its uuid
    uuid: Optional[str]
    source_sha: str
    target_sha: str
    requested_at_ms: int


class MergeAttempt(NamedTuple):
    pr_number: int
    source_sha: str
    target_sha: str


class ReviewRequest(NamedTuple):
    # User login or team slug. None for a codeowner request whose reviewer GitHub hides from our token
    # (reading a team needs the org Members permission); is_team is then False.
    reviewer: Optional[str]
    is_team: bool
    as_code_owner: bool
    requested_at: Optional[str]  # ISO 8601, from the latest matching REVIEW_REQUESTED_EVENT


class Review(NamedTuple):
    author: str
    state: str  # GraphQL PullRequestReviewState, e.g. APPROVED / CHANGES_REQUESTED / DISMISSED


class UnreadablePr(Exception):
    """GitHub returned a PR without a field CI needs, e.g. its head repository was deleted."""


class StackEntry(NamedTuple):
    position: int  # 1 is nearest the stack's base branch
    number: int
    state: str  # GraphQL PullRequestState: OPEN / CLOSED / MERGED
    title: str


class GitHubStack(NamedTuple):
    """A native GitHub PR stack (`gh stack`). Linear; merged and closed PRs stay in it."""

    number: int  # identifies the stack; not a PR number
    base_ref_name: str
    size: int
    entries: Optional[Tuple[StackEntry, ...]]  # by position; None when not fetched

    @staticmethod
    def from_graphql(node: Dict[str, Any]) -> 'GitHubStack':
        entries = None
        if 'entries' in node:
            entries = tuple(
                sorted(
                    (
                        StackEntry(
                            e['position'],
                            e['pullRequest']['number'],
                            e['pullRequest']['state'],
                            e['pullRequest']['title'],
                        )
                        for e in node['entries']['nodes']
                        if e is not None and e['pullRequest'] is not None
                    ),
                    key=lambda e: e.position,
                )
            )
        return GitHubStack(node['number'], node['baseRefName'], node['size'], entries)


class StackInfo(NamedTuple):
    """A stack based on a watched branch, as the API shows it: entries plus the position-1 PR's Stack Meta."""

    number: int
    base_ref_name: str
    size: int
    entries: Tuple[StackEntry, ...]
    name: Optional[str]
    doc_url: Optional[str]
    meta: Dict[str, str]  # Stack Meta keys other than name and reference doc


_STACK_META_HEADING = re.compile(r'^\s*#{1,6}\s*stack\s+meta\s*#*\s*$', re.IGNORECASE)
_MARKDOWN_HEADING = re.compile(r'^\s*#{1,6}\s')
_STACK_META_LINE = re.compile(r'^\s*(?:[-*]\s+)?([A-Za-z][A-Za-z0-9 _-]*?)\s*:\s*(.*?)\s*$')


def _stack_meta_key(key: str) -> str:
    return ' '.join(key.lower().split())


def parse_stack_meta(body: Optional[str]) -> Dict[str, str]:
    """The `key: value` lines of a PR body's `## Stack Meta` section, keys lower-cased with spaces collapsed.

    Skips blank lines, lines without a key, and placeholder values (`<...>`) as the PR template ships them.
    """
    meta: Dict[str, str] = {}
    in_section = False
    for line in (body or '').splitlines():
        if _STACK_META_HEADING.match(line):
            in_section = True
            continue
        if not in_section:
            continue
        if _MARKDOWN_HEADING.match(line):
            break
        match = _STACK_META_LINE.match(line)
        if match is None:
            continue
        key, value = _stack_meta_key(match.group(1)), match.group(2)
        # `https://...` on its own line isn't a key
        if not value or value.startswith('//') or (value.startswith('<') and value.endswith('>')):
            continue
        meta[key] = value
    return meta


def stack_info(stack: GitHubStack, position_one_body: Optional[str]) -> StackInfo:
    """Name the stack from its position-1 PR's Stack Meta, falling back to its lowest open entry's title."""
    entries = stack.entries or ()
    meta = parse_stack_meta(position_one_body)
    by_spaceless_key = {key.replace(' ', ''): key for key in meta}
    name = meta.pop(by_spaceless_key.get('name', 'name'), None)
    doc_url = meta.pop(by_spaceless_key.get('referencedoc', 'reference doc'), None)
    if name is None:
        name = next((e.title for e in entries if e.state == 'OPEN'), None)
    return StackInfo(stack.number, stack.base_ref_name, stack.size, entries, name, doc_url, meta)


class GitHubPr(NamedTuple):
    """A PR's fields as GitHub reports them, read from a GraphQL PullRequest node."""

    number: int
    title: str
    body: str
    author: str
    assignees: FrozenSet[str]
    reviewers: FrozenSet[str]  # users with an open review request; teams are left out, as REST did
    labels: FrozenSet[str]
    source_branch: FQBranch
    source_sha: str
    state: str  # GraphQL PullRequestState: OPEN / CLOSED / MERGED
    base_ref_name: str
    stack_position: Optional[int] = None  # None when not in a native stack
    stack: Optional[GitHubStack] = None

    @staticmethod
    def from_graphql(node: Dict[str, Any]) -> 'GitHubPr':
        head_repo = node['headRepository']
        if head_repo is None:
            raise UnreadablePr('head repository is unavailable (deleted fork, or not readable by our token)')
        reviewers = frozenset(
            key[0]
            for request in _graphql_nodes(node, 'reviewRequests')
            if (key := _graphql_reviewer(request['requestedReviewer'])) is not None and not key[1]
        )
        author = node['author']
        return GitHubPr(
            number=node['number'],
            title=node['title'],
            body=node['body'],
            # REST reports a deleted account as 'ghost'; GraphQL as null
            author=author['login'] if author is not None else 'ghost',
            assignees=frozenset(user['login'] for user in node['assignees']['nodes']),
            reviewers=reviewers,
            labels=frozenset(label['name'] for label in node['labels']['nodes']),
            source_branch=FQBranch(Repo(head_repo['owner']['login'], head_repo['name']), node['headRefName']),
            source_sha=node['headRefOid'],
            state=node['state'],
            base_ref_name=node['baseRefName'],
            stack_position=stack_entry['position'] if (stack_entry := node.get('stackEntry')) is not None else None,
            stack=GitHubStack.from_graphql(stack) if (stack := node.get('stack')) is not None else None,
        )


class GraphQLRateLimit(NamedTuple):
    last_update_cost: int  # summed over every request in one GitHub update
    remaining: int
    limit: int
    reset_at: str  # ISO 8601


class FailedMerge(NamedTuple):
    failures: int
    retry_after_ms: int


class LastUpdate(NamedTuple):
    started_ms: int
    finished_ms: int
    error: Optional[str]


class GitHubApiError(NamedTuple):
    at_ms: int
    operation: str
    status: Optional[int]
    message: str


class RestRateLimit(NamedTuple):
    remaining: int
    limit: int
    reset_at: str  # ISO 8601


MERGE_RETRY_BACKOFF_SECS = [60, 600, 3600]


def _async_merge_url(repo: str, pr_number: int) -> str:
    return f'/repos/{repo}/pulls/{pr_number}/merge-async'


def _merge_result(response: Dict[str, Any]) -> MergeResult:
    # Anything other than a definite outcome (e.g. 'enqueued') might still land, so keep waiting on it
    status = response['status']
    if status in ('merged', 'failed'):
        return status
    return 'pending'


async def record_merge_result(db: Database, result: MergeResult, response: Dict[str, Any], **fields) -> None:
    if result == 'merged':
        await record_event(db, CIEvent.MERGE_SUCCEEDED, **fields)
    elif result == 'failed':
        await record_event(db, CIEvent.MERGE_FAILED, **fields, message=str(response))


def clone_or_fetch_script(repo):
    return f"""
{RETRY_FUNCTION_SCRIPT}

function clone() {{
    rm -rf ./{{*,.*}}
    git clone {shq(repo)} ./
}}

if [ ! -d .git ]; then
  time retry clone

  git config user.email ci@hail.is
  git config user.name ci
else
  git reset --hard
  time retry git fetch -q origin
fi
"""


def _read_pip_version(repo_dir: str) -> Optional[str]:
    makefile_path = f'{repo_dir}/hail/Makefile'
    try:
        with open(makefile_path, 'r', encoding='utf-8') as f:
            makefile = f.read()
    except FileNotFoundError:
        return None

    major_minor_m = re.search(r'^HAIL_MAJOR_MINOR_VERSION\s*:=\s*(\S+)', makefile, re.MULTILINE)
    patch_m = re.search(r'^HAIL_PATCH_VERSION\s*:=\s*(\S+)', makefile, re.MULTILINE)
    if not major_minor_m or not patch_m:
        raise ValueError(f'could not parse HAIL_PIP_VERSION from {makefile_path}')
    pip_version = f'{major_minor_m.group(1)}.{patch_m.group(1)}'

    generated_path = f'{repo_dir}/hail/env/HAIL_PIP_VERSION'
    if os.path.exists(generated_path):
        with open(generated_path, 'r', encoding='utf-8') as f:
            generated = f.read().strip()
        if generated != pip_version:
            raise ValueError(
                f'HAIL_PIP_VERSION mismatch: Makefile says {pip_version!r}, generated file says {generated!r}'
            )

    return pip_version


def review_state_from_decision(review_decision: str, pr_name: str) -> str:
    """CI's review state (approved / changes_requested / pending) from GitHub's PullRequestReviewDecision."""
    if review_decision == 'APPROVED':
        return 'approved'
    if review_decision == 'CHANGES_REQUESTED':
        return 'changes_requested'
    if review_decision == 'REVIEW_REQUIRED':
        return 'pending'
    if review_decision == "API_NONE":
        # This probably means the repo has no "required reviews" configuration. But CI shouldn't merge without
        # at least one approval, so we'll treat this as "pending":
        return 'pending'
    # Should be impossible, per https://docs.github.com/en/graphql/reference/enums#pullrequestreviewdecision
    log.error(f'{pr_name}: unexpected review decision from github: {review_decision}')
    return 'pending'


def required_github_statuses(check_nodes: List[Dict[str, Any]]) -> Dict[str, GithubStatus]:
    """Each required check's status, by check name, from a statusCheckRollup's contexts."""
    statuses = {}
    for check in check_nodes:
        if check["isRequired"]:
            if (typename := check["__typename"]) == "StatusContext":
                statuses[check["context"]] = github_status(check["state"])
            elif typename == "CheckRun":
                statuses[check["name"]] = github_status(check["conclusion"])
            else:
                raise ValueError(f"Unexpected statusCheckRollup type: {typename}")
    return statuses


class PR(Code):
    def __init__(
        self,
        number,
        title,
        body,
        source_branch,
        source_sha,
        target_branch,
        author,
        assignees,
        reviewers,
        labels,
        developers,
    ):
        self.number: int = number
        self.title: str = title
        self.body: str = body
        self.source_branch: FQBranch = source_branch
        self.source_sha: str = source_sha
        self.target_branch: 'WatchedBranch' = target_branch
        self.author: str = author
        self.assignees: Set[str] = assignees
        self.reviewers: Set[str] = reviewers
        self.labels: Set[str] = labels

        # pending, changes_requested, approve
        self.review_state: Optional[str] = None
        # Open review requests and each reviewer's latest approve / request-changes review
        self.review_requests: List[ReviewRequest] = []
        self.reviews: List[Review] = []

        # Display-only: where this PR sits in a native stack, if it's in one
        self.stack_position: Optional[int] = None
        self.stack_number: Optional[int] = None

        self.sha: Optional[str] = None
        self.batch: Union[Batch, MergeFailureBatch, None] = None
        self.source_sha_failed: Optional[bool] = None

        # 'error', 'success', 'failure', None
        self.build_state: Optional[str] = None

        self.pending_build_reason: str = 'unknown'
        self.tactical: bool = False

        self.pip_version: Optional[str] = None

        self.intended_github_status: GithubStatus = self.github_status_from_build_state()
        self.last_known_github_status: Dict[str, GithubStatus] = {}

        # don't need to set github_changed because we are refreshing github
        self.target_branch.batch_changed = True
        self.target_branch.state_changed = True

        self.developers = developers

    def set_build_state(self, build_state):
        if build_state != self.build_state:
            log.info(f'{self.short_str()}: build state changing: {self.build_state} => {build_state}')
            self.decrement_pr_metric()
            self.build_state = build_state
            self.increment_pr_metric()

            intended_github_status = self.github_status_from_build_state()
            if intended_github_status != self.intended_github_status:
                self.intended_github_status = intended_github_status
                self.target_branch.state_changed = True

    def set_review_state(self, review_state):
        self.decrement_pr_metric()
        self.review_state = review_state
        self.increment_pr_metric()

    def decrement_pr_metric(self):
        TRACKED_PRS.labels(build_state=self.build_state, review_state=self.review_state).dec()

    def increment_pr_metric(self):
        TRACKED_PRS.labels(build_state=self.build_state, review_state=self.review_state).inc()

    async def request_build(self, db: Database, reason: str):
        if reason == self.pending_build_reason:
            return
        self.pending_build_reason = reason
        if reason != 'unknown':
            await record_event(
                db,
                CIEvent.BUILD_REQUESTED,
                target_branch=self.target_branch.branch.short_str(),
                pr_number=self.number,
                source_sha=self.source_sha,
                target_sha=self.target_branch.sha,
                message=reason,
            )

    async def authorized(self, db: Database):
        if self.author in {user.gh_username for user in AUTHORIZED_USERS}:
            return True

        row = await db.execute_and_fetchone('SELECT * from authorized_shas WHERE sha = %s;', self.source_sha)
        return row is not None

    def build_succeeding_on_all_platforms(self):
        return all(gh_status == GithubStatus.SUCCESS for gh_status in self.last_known_github_status.values())

    def build_failed_on_at_least_one_platform(self):
        return any(gh_status == GithubStatus.FAILURE for gh_status in self.last_known_github_status.values())

    def testable(self):
        return DO_NOT_TEST not in self.labels

    async def could_be_merge_candidate(self, db: Database) -> bool:
        # an up-to-date passing build, or one that's pending but hasn't failed yet
        return (
            self.review_state == 'approved'
            and not self.build_failed_on_at_least_one_platform()
            and await self.authorized(db)
        )

    async def needs_build(self, db: Database, on_deck: bool) -> bool:
        """Whether _heal should start a build, if a build slot is free. The on-deck PR is rebuilt when out of date."""
        if self.target_branch.sha is None or not await self.authorized(db) or not self.testable():
            return False
        return not self.batch or (on_deck and self.batch.attributes['target_sha'] != self.target_branch.sha)

    def merge_priority(self):
        # passed > unknown > failed
        if self.build_succeeding_on_all_platforms():
            source_sha_failed_prio = 2
        elif self.build_failed_on_at_least_one_platform():
            source_sha_failed_prio = 0
        else:
            source_sha_failed_prio = 1

        return (
            HIGH_PRIORITY in self.labels,
            all(label not in DO_NOT_MERGE for label in self.labels),
            source_sha_failed_prio,
            # oldest first
            -self.number,
        )

    def short_str(self):
        return f'pr-{self.number}'

    def update_from_github(self, gh_pr: GitHubPr):
        assert self.number == gh_pr.number
        self.title = gh_pr.title
        self.body = gh_pr.body
        self.author = gh_pr.author
        self.assignees = set(gh_pr.assignees)
        self.reviewers = set(gh_pr.reviewers)

        if gh_pr.labels != self.labels:
            self.labels = set(gh_pr.labels)
            self.target_branch.state_changed = True

        new_source_sha = gh_pr.source_sha
        if self.source_sha != new_source_sha:
            log.info(f'{self.short_str()} source sha changed: {self.source_sha} => {new_source_sha}')
            self.source_sha = new_source_sha
            self.sha = None
            self.batch = None
            self.source_sha_failed = None
            self.set_build_state(None)
            self.target_branch.batch_changed = True
            self.target_branch.state_changed = True

        self.source_branch = gh_pr.source_branch
        self._set_stack(gh_pr)

    def _set_stack(self, gh_pr: GitHubPr):
        self.stack_position = gh_pr.stack_position
        self.stack_number = gh_pr.stack.number if gh_pr.stack is not None else None

    @staticmethod
    def from_github(gh_pr: GitHubPr, target_branch: 'WatchedBranch') -> 'PR':
        pr = PR(
            gh_pr.number,
            gh_pr.title,
            gh_pr.body,
            gh_pr.source_branch,
            gh_pr.source_sha,
            target_branch,
            gh_pr.author,
            set(gh_pr.assignees),
            set(gh_pr.reviewers),
            set(gh_pr.labels),
            target_branch.developers,
        )
        pr._set_stack(gh_pr)
        pr.increment_pr_metric()
        return pr

    def repo_dir(self):
        return self.target_branch.repo_dir()

    def config(self):
        assert self.sha is not None
        source_repo = self.source_branch.repo
        target_repo = self.target_branch.branch.repo
        return {
            'checkout_script': self.checkout_script(),
            'developers': self.developers,
            'number': self.number,
            'pip_version': self.pip_version or '',
            'source_repo': source_repo.short_str(),
            'source_repo_url': source_repo.url,
            'source_sha': self.source_sha,
            'target_repo': target_repo.short_str(),
            'target_repo_url': target_repo.url,
            'target_sha': self.target_branch.sha,
            'sha': self.sha,
        }

    def github_status_from_build_state(self) -> GithubStatus:
        if self.build_state in ('failure', 'error'):
            return GithubStatus.FAILURE
        if self.build_state == 'success' and self.batch:
            return GithubStatus.SUCCESS
        return GithubStatus.PENDING

    async def post_github_status(self, db: Database, gh_client, gh_status: GithubStatus):
        assert self.source_sha is not None

        log.info(f'{self.short_str()}: notify github state: {gh_status}')
        target_url = deploy_config.external_url('ci', f'/watched_branches/{self.target_branch.index}/pr/{self.number}')
        data = {
            'state': gh_status.value,
            'target_url': target_url,
            # FIXME improve
            'description': gh_status.value,
            'context': GITHUB_STATUS_CONTEXT,
        }
        try:
            await gh_client.post(
                f'/repos/{self.target_branch.branch.repo.short_str()}/statuses/{self.source_sha}', data=data
            )
        except (gidgethub.HTTPException, TypeError) as e:
            log.exception(
                f'{self.short_str()}: notify github of build state failed due to exception: {f"/repos/{self.target_branch.branch.repo.short_str()}/statuses/{self.source_sha}"} / {data} / {e}'
            )
            self.target_branch.record_github_api_error(f'post status {self.number}', e)
            await self._record_status_post_failed(db, gh_status, e)
        except aiohttp.client_exceptions.ClientResponseError as e:
            log.exception(f'{self.short_str()}: Unexpected exception in post to github: {data}')
            self.target_branch.record_github_api_error(f'post status {self.number}', e)
            await self._record_status_post_failed(db, gh_status, e)

    async def _record_status_post_failed(self, db: Database, gh_status: GithubStatus, e: BaseException):
        await record_event(
            db,
            CIEvent.STATUS_POST_FAILED,
            target_branch=self.target_branch.branch.short_str(),
            pr_number=self.number,
            source_sha=self.source_sha,
            message=f'{gh_status.value}: {describe_exception(e)}',
        )

    async def assign_gh_reviewer_if_requested(self, db: Database, gh_client):
        if len(self.assignees) == 0 and len(self.reviewers) == 0 and self.body is not None:
            assignees = set()
            if ASSIGN_SERVICES in self.body:
                assignees.add(select_random_teammate(SERVICES_TEAM).gh_username)
            if ASSIGN_COMPILER in self.body:
                assignees.add(select_random_teammate(COMPILER_TEAM).gh_username)
            if not assignees:
                return
            data = {'assignees': list(assignees)}
            log.info(f'{self.short_str()}: assigning reviewers: {data}')
            target_branch = self.target_branch.branch.short_str()
            try:
                await gh_client.post(
                    f'/repos/{self.target_branch.branch.repo.short_str()}/issues/{self.number}/assignees', data=data
                )
            except (gidgethub.HTTPException, aiohttp.client_exceptions.ClientResponseError) as e:
                if isinstance(e, gidgethub.HTTPException):
                    log.exception(f'{self.short_str()}: post assignees to github failed due to exception: {data}')
                else:
                    log.exception(f'{self.short_str()}: Unexpected exception in post to github: {data}')
                self.target_branch.record_github_api_error(f'assign reviewers {self.number}', e)
                await record_event(
                    db,
                    CIEvent.REVIEWER_ASSIGN_FAILED,
                    target_branch=target_branch,
                    pr_number=self.number,
                    message=f'{sorted(assignees)}: {describe_exception(e)}',
                )
            else:
                await record_event(
                    db,
                    CIEvent.REVIEWER_ASSIGNED,
                    target_branch=target_branch,
                    pr_number=self.number,
                    message=', '.join(sorted(assignees)),
                )

    def _apply_github_data(self, data: '_PrGithubData'):
        # Display-only: no merge or build decision depends on these, so no state_changed
        self.review_requests = data.review_requests
        self.reviews = data.reviews

        review_state = review_state_from_decision(data.review_decision, self.short_str())
        if review_state != self.review_state:
            log.info(f'{self.short_str()}: review state changing from {self.review_state} => {review_state}')
            self.set_review_state(review_state)
            self.target_branch.state_changed = True

        last_known_github_status = required_github_statuses(data.check_nodes)
        if last_known_github_status != self.last_known_github_status:
            log.info(
                f'{self.short_str()}: new github statuses: {self.last_known_github_status} => {last_known_github_status}'
            )
            self.last_known_github_status = last_known_github_status
            self.target_branch.state_changed = True

    async def _start_build(self, db: Database, batch_client: BatchClient):
        assert await self.authorized(db)

        reason = self.pending_build_reason
        self.pending_build_reason = 'unknown'

        # clear current batch
        self.batch = None
        self.set_build_state(None)

        batch = None
        submitted = False
        try:
            log.info(f'merging for {self.number}')
            repo_dir = self.repo_dir()
            await check_shell(f"""
set -ex
mkdir -p {shq(repo_dir)}
(cd {shq(repo_dir)}; {self.checkout_script()})
""")

            self.pip_version = _read_pip_version(repo_dir)

            sha_out, _ = await check_shell_output(f'git -C {shq(repo_dir)} rev-parse HEAD')
            self.sha = sha_out.decode('utf-8').strip()

            assert self.target_branch.sha is not None
            diff_out, _ = await check_shell_output(
                f'git -C {shq(repo_dir)} diff --name-only {shq(self.target_branch.sha)}...HEAD'
            )
            changed_files = [f for f in diff_out.decode('utf-8').strip().split('\n') if f]
            log.info(f'PR #{self.number} changed files ({len(changed_files)}): {changed_files}')

            with open(f'{repo_dir}/build.yaml', 'r', encoding='utf-8') as f:
                build_yaml = f.read()
            always_run_steps = set(yaml.safe_load(build_yaml).get('alwaysRunSteps', []))
            # None means run everything; a list (possibly empty) means run only those steps + label-forced.
            if RERUN_ALL_TESTS in self.labels or 'build.yaml' in changed_files:
                log.info(f'PR #{self.number} running full test suite (rerun all tests label or build.yaml changed)')
                requested_step_names: Optional[List[str]] = None
                if self.tactical:
                    # Still attempt every step, but name them explicitly so the tactical scan
                    # below can drop the ones that already succeeded.
                    requested_step_names = BuildConfiguration(
                        self, build_yaml, scope='test', pr_labels=frozenset(self.labels)
                    ).built_step_names('test')
            else:
                requested_steps_set = compute_requested_steps(build_yaml, changed_files, scope='test', cloud=CLOUD)
                log.info(f'PR #{self.number} selected steps ({len(requested_steps_set)})')
                requested_step_names = list(requested_steps_set)

            tactical = self.tactical
            tactical_skipped: Dict[str, int] = {}
            tactically_succeeded_always_run_steps: FrozenSet[str] = frozenset()
            if tactical and requested_step_names is not None:
                succeeded_steps: Dict[str, int] = {}
                # See select_steps' docstring for why alwaysRunSteps need to be in this scan too.
                requested_steps_set = set(requested_step_names) | always_run_steps
                async for b in batch_client.list_batches(
                    f'test=1 pr={self.number} source_sha={self.source_sha} target_sha={self.target_branch.sha} user:ci',
                    limit=50,
                ):
                    step_states: Dict[str, List[str]] = {}
                    async for job in b.jobs():
                        if job['name']:
                            name = job['name']
                            if name in requested_steps_set:
                                step_name = name
                            else:
                                stripped = re.sub(r'_\d+$', '', name)
                                if stripped not in requested_steps_set:
                                    continue
                                step_name = stripped
                            step_states.setdefault(step_name, []).append(job['state'])
                    # list_batches is newest-first; overwriting on each older batch means we
                    # end up pointing to the oldest batch where every shard of the step passed.
                    for step_name, states in step_states.items():
                        if all(s == 'Success' for s in states):
                            succeeded_steps[step_name] = b.id
                    if succeeded_steps.keys() >= requested_steps_set:
                        break
                tactical_skipped = {s: succeeded_steps[s] for s in requested_step_names if s in succeeded_steps}
                requested_step_names = [s for s in requested_step_names if s not in succeeded_steps]
                tactically_succeeded_always_run_steps = frozenset(always_run_steps & succeeded_steps.keys())
                log.info(
                    f'PR #{self.number} tactical retry: skipping {len(tactical_skipped)} already-succeeded steps: {list(tactical_skipped)}'
                )

            config = BuildConfiguration(
                self,
                build_yaml,
                scope='test',
                requested_step_names=requested_step_names,
                tactically_succeeded_always_run_steps=tactically_succeeded_always_run_steps,
                pr_labels=frozenset(self.labels),
            )
            namespace: Optional[str] = config.namespace()
            services: List[str] = config.deployed_services()
            with open(f'{repo_dir}/ci/test/resources/build.yaml', 'r', encoding='utf-8') as f:
                test_services = BuildConfiguration(self, f.read(), scope='test').deployed_services()
            services.extend(test_services)

            # namespace is None when no service deploy steps are selected (e.g. hail-only PRs).
            if namespace is not None:
                tomorrow = datetime.datetime.utcnow() + datetime.timedelta(days=1)
                await add_deployed_services(db, namespace, services, tomorrow)

            log.info(f'creating test batch for {self.number}')
            batch = batch_client.create_batch(
                attributes={
                    'token': secrets.token_hex(16),
                    'test': '1',
                    'source_branch': self.source_branch.short_str(),
                    'target_branch': self.target_branch.branch.short_str(),
                    'pr': str(self.number),
                    'namespace': namespace or 'N/A',
                    'source_sha': self.source_sha,
                    'target_sha': self.target_branch.sha,
                    'name': f'PR test #{self.number}: {self.source_branch.name} @ {self.source_sha[:8]} -> {self.target_branch.branch.name} @ {(self.target_branch.sha or "unknown")[:8]}',
                    'batch_type': 'ci/test/pr',
                    'reason': reason,
                }
            )
            if tactical_skipped:
                # A step removed from requested_step_names may still run if it's a transitive
                # dependency of another step that is still required. Only show steps that are
                # genuinely absent from the batch.
                actually_running = {step.name for step in config.steps}
                tactical_skipped = {s: bid for s, bid in tactical_skipped.items() if s not in actually_running}
            if tactical_skipped:
                skipped_log_lines = ['Skipped (already succeeded with matching source and target SHA):']
                skipped_log_lines += [
                    f'  * {step}: {deploy_config.external_url("batch", f"/batches/{batch_id}")}'
                    for step, batch_id in sorted(tactical_skipped.items())
                ]
                shell_script = '\n'.join(f'echo {shq(line)}' for line in skipped_log_lines)
                batch.create_job(
                    'ubuntu:24.04',
                    command=['/bin/sh', '-c', shell_script],
                    attributes={'name': 'Tactical Retry Skipped Test Log'},
                    always_run=True,
                    regions=[REGION],
                )
            config.build(batch, self, scope='test')
            await batch.submit()
            submitted = True
            self.tactical = False
            self.batch = batch
            await record_event(
                db,
                CIEvent.BUILD_STARTED,
                target_branch=self.target_branch.branch.short_str(),
                pr_number=self.number,
                batch_id=batch.id,
                source_sha=self.source_sha,
                target_sha=self.target_branch.sha,
                message=reason,
            )
        except concurrent.futures.CancelledError:
            raise
        except Exception as e:  # pylint: disable=broad-except
            assert self.target_branch.sha is not None
            await record_event(
                db,
                CIEvent.BUILD_START_FAILED,
                target_branch=self.target_branch.branch.short_str(),
                pr_number=self.number,
                source_sha=self.source_sha,
                target_sha=self.target_branch.sha,
                message=describe_exception(e),
            )
            self.batch = MergeFailureBatch(
                e,
                attributes={
                    'test': '1',
                    'target_branch': self.target_branch.branch.short_str(),
                    'pr': str(self.number),
                    'source_sha': self.source_sha,
                    'target_sha': self.target_branch.sha,
                },
            )
            self.set_build_state('error')
            self.source_sha_failed = True
            self.target_branch.state_changed = True
        finally:
            if batch is not None and not submitted:
                if batch.is_created:
                    log.info(f'cancelling partial test batch {batch.id} for PR #{self.number}: build failed')
                    await batch.cancel()
                else:
                    log.info(f'test batch for PR #{self.number} was never created because build failed')

    @staticmethod
    async def is_invalidated_batch(batch, db: Database):
        assert batch is not None
        row = await db.execute_and_fetchone('SELECT * from invalidated_batches WHERE batch_id = %s;', batch.id)
        return row is not None

    async def _update_batch(self, batch_client, db: Database):
        # Finds the current build batch for this source: the most recent non-cancelled,
        # non-invalidated batch. Batches are returned newest-first, and any invalidated
        # batch implies that anything older than it is excluded automatically.
        # In general, no current build batch is a signal that a new build should be started.

        batches = batch_client.list_batches(
            f'test=1 target_branch={self.target_branch.branch.short_str()} source_sha={self.source_sha} user:ci'
        )

        current: Optional[Tuple[Batch, dict]] = None
        async for b in batches:
            if await self.is_invalidated_batch(b, db):
                break
            try:
                s = await b.status()
            except Exception:
                log.exception(f'failed to get the status for batch {b.id}')
                raise
            if s['state'] != 'cancelled':
                current = (b, s)
                break
        self.batch = current[0] if current is not None else None
        self.source_sha_failed = None

        if current is None:
            self.set_build_state(None)
            return

        batch, status = current
        if status['complete']:
            build_state = 'success' if status['state'] == 'success' else 'failure'
            if build_state != self.build_state:
                await self._record_build_finished(db, batch, status, build_state)
            self.set_build_state(build_state)
            self.source_sha_failed = build_state == 'failure'
            self.target_branch.state_changed = True

    async def _record_build_finished(self, db: Database, batch: Batch, status: dict, build_state: str):
        # Build state lives in memory, so after a CI restart every finished build looks newly
        # finished. Only record the first time each batch is seen to finish.
        try:
            already_recorded = await db.select_and_fetchone(
                "SELECT 1 FROM ci_events WHERE event = 'build_finished' AND batch_id = %s LIMIT 1;",
                (batch.id,),
            )
        except Exception:  # pylint: disable=broad-except
            log.exception(f'failed to check for a build_finished event for batch {batch.id}')
            return
        if already_recorded:
            return
        await record_event(
            db,
            CIEvent.BUILD_FINISHED,
            target_branch=self.target_branch.branch.short_str(),
            pr_number=self.number,
            batch_id=batch.id,
            source_sha=self.source_sha,
            target_sha=batch.attributes.get('target_sha'),
            message=f'{build_state}; batch completed at {status.get("time_completed")}',
        )

    async def _determine_build_reason(self, batch_client, db: Database) -> str:
        most_recent = None
        async for b in batch_client.list_batches(
            f'test=1 pr={self.number} target_branch={self.target_branch.branch.short_str()} user:ci',
            limit=1,
        ):
            most_recent = b
        if most_recent is None:
            return 'initial build'
        most_recent_status = await most_recent.last_known_status()
        prior_source_sha = most_recent_status.get('attributes', {}).get('source_sha')
        if prior_source_sha and prior_source_sha != self.source_sha:
            return f'new commit {self.source_sha[:8]}'
        if await self.is_invalidated_batch(most_recent, db):
            return 'old batch invalidated'
        return 'unknown'

    async def _heal(self, batch_client, db: Database, on_deck, gh):
        # can't merge target if we don't know what it is
        if self.target_branch.sha is None:
            return

        if self.source_sha:
            last_posted_status = self.last_known_github_status.get(GITHUB_STATUS_CONTEXT)
            if self.intended_github_status != last_posted_status:
                log.info(f'Intended github status for {self.short_str()} is: {self.intended_github_status}')
                log.info(f'Last known github status for {self.short_str()} is: {last_posted_status}')
                await self.post_github_status(db, gh, self.intended_github_status)
                self.last_known_github_status[GITHUB_STATUS_CONTEXT] = self.intended_github_status

        if await self.needs_build(db, on_deck):
            if self.batch:
                old_target = self.batch.attributes['target_sha']
                await self.request_build(db, f'target sha updated {old_target[:8]} -> {self.target_branch.sha[:8]}')
            elif self.pending_build_reason == 'unknown':
                await self.request_build(db, await self._determine_build_reason(batch_client, db))
            if on_deck or self.target_branch.n_running_batches < MAX_CONCURRENT_PR_BATCHES:
                self.target_branch.n_running_batches += 1
                async with repos_lock:
                    await self._start_build(db, batch_client)

    def is_up_to_date(self):
        return self.batch is not None and self.target_branch.sha == self.batch.attributes['target_sha']

    def merge_blockers(self) -> List[str]:
        """Human-readable reasons this PR can't be merged right now; empty if it can."""
        blockers = []
        if self.review_state != 'approved':
            blockers.append('changes requested' if self.review_state == 'changes_requested' else 'not approved')
        if not self.last_known_github_status:
            blockers.append('no status checks reported')
        failing = sorted(c for c, s in self.last_known_github_status.items() if s == GithubStatus.FAILURE)
        if failing:
            blockers.append(f'checks failing: {", ".join(failing)}')
        pending = sorted(
            c for c, s in self.last_known_github_status.items() if s not in (GithubStatus.SUCCESS, GithubStatus.FAILURE)
        )
        if pending:
            blockers.append(f'checks pending: {", ".join(pending)}')
        if self.batch is None:
            blockers.append('not built')
        elif not self.is_up_to_date():
            blockers.append(f'not built against current {self.target_branch.branch.name}')
        blockers.extend(f'label: {label}' for label in sorted(self.labels & DO_NOT_MERGE))
        return blockers

    def is_mergeable(self) -> bool:
        return not self.merge_blockers()

    async def merge(self, db: Database, gh) -> Tuple[MergeResult, Optional[str]]:
        # Only called from try_to_merge, right after _heal has synced our build state to GitHub
        if self.last_known_github_status.get(GITHUB_STATUS_CONTEXT) == GithubStatus.SUCCESS:
            assert self.build_state == 'success', (
                self.last_known_github_status[GITHUB_STATUS_CONTEXT],
                self.build_state,
            )
        event_fields = {
            'target_branch': self.target_branch.branch.short_str(),
            'pr_number': self.number,
            'source_sha': self.source_sha,
            'target_sha': self.target_branch.sha,
        }
        await record_event(db, CIEvent.MERGE_REQUESTED, **event_fields)
        url = _async_merge_url(self.target_branch.branch.repo.short_str(), self.number)
        try:
            response = await gh.put(
                url,
                data={'merge_method': 'squash', 'merge_action': 'direct_merge', 'sha': self.source_sha},
                extra_headers=GITHUB_ASYNC_MERGE_HEADERS,
            )
        except gidgethub.HTTPException as e:
            if e.status_code == 409:
                log.info(f'merge {self.target_branch.branch.short_str()} {self.number} already in flight')
                return 'pending', None
            log.info(f'merge {self.target_branch.branch.short_str()} {self.number} failed', exc_info=True)
            self.target_branch.record_github_api_error(f'merge {self.number}', e)
            await record_event(db, CIEvent.MERGE_FAILED, **event_fields, message=describe_exception(e))
            return 'failed', None
        except aiohttp.client_exceptions.ClientResponseError as e:
            log.info(f'merge {self.target_branch.branch.short_str()} {self.number} failed', exc_info=True)
            self.target_branch.record_github_api_error(f'merge {self.number}', e)
            await record_event(db, CIEvent.MERGE_FAILED, **event_fields, message=describe_exception(e))
            return 'failed', None

        result = _merge_result(response)
        if result != 'merged':
            log.info(f'merge {self.target_branch.branch.short_str()} {self.number} {result}: {response}')
        await record_merge_result(db, result, response, **event_fields)
        if result == 'pending':
            return result, response.get('details', {}).get('uuid')
        return result, None

    def checkout_script(self):
        assert self.target_branch.sha
        return f"""
{clone_or_fetch_script(self.target_branch.branch.repo.url)}

git remote add {shq(self.source_branch.repo.short_str())} {shq(self.source_branch.repo.url)} || true

time retry git fetch -q {shq(self.source_branch.repo.short_str())}
git checkout {shq(self.target_branch.sha)}
git merge {shq(self.source_sha)} -m 'merge PR'
"""


class _GitHubGraphQL(Protocol):
    async def post(self, url: str, *, data: Any) -> Any: ...


_GITHUB_GRAPHQL_PR_CHUNK_SIZE = 20
_GITHUB_GRAPHQL_PR_LIST_PAGE_SIZE = 100

# GitHub answers with a 502 or 504 now and then, most often to the larger GraphQL queries
_GITHUB_5XX_RETRY_DELAYS_SECS: Tuple[float, ...] = (2, 5)

_T = TypeVar('_T')


async def _retry_github_5xx(what: str, f: Callable[[], Awaitable[_T]]) -> _T:
    for delay in _GITHUB_5XX_RETRY_DELAYS_SECS:
        try:
            return await f()
        except gidgethub.GitHubBroken as e:
            log.warning(f'{what}: {describe_exception(e)}; retrying in {delay}s')
        await asyncio.sleep(delay)
    try:
        return await f()
    except gidgethub.GitHubBroken as e:
        raise GitHubCallFailed(what, e) from e


_GRAPHQL_REVIEWER_FIELDS = """
  __typename
  ... on User { login }
  ... on Team { slug }
  ... on Bot { login }
  ... on Mannequin { login }
"""

# Fetched on each PR's first page only; the check-context pagination doesn't repeat them.
# The connection limits are generous: REST returned every assignee, label and requested reviewer.
_GRAPHQL_PR_FIELDS = f"""
  number
  title
  body
  state
  baseRefName
  headRefName
  headRefOid
  headRepository {{ name owner {{ login }} }}
  author {{ login }}
  assignees(first: 100) {{ nodes {{ login }} }}
  labels(first: 100) {{ nodes {{ name }} }}
  reviewDecision
  reviewRequests(first: 100) {{
    nodes {{
      asCodeOwner
      requestedReviewer {{ {_GRAPHQL_REVIEWER_FIELDS} }}
    }}
  }}
  latestOpinionatedReviews(first: 10, writersOnly: true) {{
    nodes {{
      author {{ login }}
      state
    }}
  }}
  timelineItems(itemTypes: [REVIEW_REQUESTED_EVENT], last: 10) {{
    nodes {{
      ... on ReviewRequestedEvent {{
        createdAt
        requestedReviewer {{ {_GRAPHQL_REVIEWER_FIELDS} }}
      }}
    }}
  }}
  stackEntry {{ position }}
"""

_GITHUB_GRAPHQL_STACK_ENTRIES_LIMIT = 30
_GRAPHQL_STACK_FIELDS = 'number baseRefName size'
_GRAPHQL_STACK_ENTRIES = f"""
  entries(first: {_GITHUB_GRAPHQL_STACK_ENTRIES_LIMIT}) {{
    nodes {{ position pullRequest {{ number state title }} }}
  }}
"""


def _graphql_pr_fields(stack_entries: bool) -> str:
    # A stack's entries are the same for every member, so they're fetched once per stack: on the PR targeting the branch
    entries = _GRAPHQL_STACK_ENTRIES if stack_entries else ''
    return f'{_GRAPHQL_PR_FIELDS} stack {{ {_GRAPHQL_STACK_FIELDS} {entries} }}'


class _PrGithubData(NamedTuple):
    pr: GitHubPr
    review_decision: str  # raw GraphQL PullRequestReviewDecision, or "API_NONE" when null
    check_nodes: List[Dict[str, Any]]
    review_requests: List[ReviewRequest]
    reviews: List[Review]


_UNREADABLE_PR_ERROR_TYPES = ('NOT_FOUND', 'FORBIDDEN')


class UnreadablePrInfo(NamedTuple):
    source_sha: Optional[str]  # None when GitHub didn't return the PR at all
    message: str


class _PrFetch(NamedTuple):
    prs: Dict[int, _PrGithubData]
    unreadable: Dict[int, UnreadablePrInfo]  # GitHub says gone or hidden from us: drop the PR
    unexplained: Dict[int, UnreadablePrInfo]  # nulled for another reason, maybe transient: keep the PR as it was


class _BranchPrs(NamedTuple):
    numbers: List[int]  # open PRs targeting the branch, newest first
    prs: Dict[int, _PrGithubData]
    unreadable: Dict[int, UnreadablePrInfo]  # targeting the branch or upper-stack
    unexplained: Dict[int, UnreadablePrInfo]  # targeting the branch
    rate_limit: Optional[GraphQLRateLimit]
    stacked_numbers: List[int]  # open upper-stack PRs (in a stack based on the branch, not targeting it), newest first
    stacked: Dict[int, _PrGithubData]
    stacked_unexplained: Dict[int, UnreadablePrInfo]
    stacks: Dict[int, StackInfo]  # stacks based on the branch, by stack number


def _graphql_reviewer(node: Optional[Dict[str, Any]]) -> Optional[Tuple[str, bool]]:
    """(login or team slug, is_team), or None for a deleted account or one our token can't read."""
    if node is None:
        return None
    if node['__typename'] == 'Team':
        return node['slug'], True
    login = node.get('login')
    return (login, False) if login is not None else None


def _graphql_nodes(pr_data: Dict[str, Any], connection: str) -> List[Dict[str, Any]]:
    """A connection's nodes, skipping any GitHub nulled out on a partial error."""
    return [n for n in ((pr_data.get(connection) or {}).get('nodes') or []) if n is not None]


def _parse_review_data(pr_data: Dict[str, Any]) -> Tuple[List[ReviewRequest], List[Review]]:
    # Latest event per reviewer, so a removed-then-re-requested review shows the newer time.
    # ISO 8601 UTC strings from GitHub sort chronologically.
    # Hidden reviewers share the None key, so a hidden codeowner request takes the latest hidden-reviewer event.
    requested_at: Dict[Optional[Tuple[str, bool]], str] = {}
    for event in _graphql_nodes(pr_data, 'timelineItems'):
        if 'createdAt' not in event:  # some other timeline item type
            continue
        key = _graphql_reviewer(event.get('requestedReviewer'))
        if event['createdAt'] > requested_at.get(key, ''):
            requested_at[key] = event['createdAt']

    requests = []
    for node in _graphql_nodes(pr_data, 'reviewRequests'):
        key = _graphql_reviewer(node['requestedReviewer'])
        if key is not None:
            requests.append(ReviewRequest(key[0], key[1], node['asCodeOwner'], requested_at.get(key)))
        elif node['asCodeOwner']:
            # Still blocks the merge, so keep it even though we can't say who it's waiting on
            requests.append(ReviewRequest(None, False, True, requested_at.get(None)))

    reviews = [
        Review(node['author']['login'], node['state'])
        for node in _graphql_nodes(pr_data, 'latestOpinionatedReviews')
        if node['author'] is not None
    ]
    return requests, reviews


class _GraphQLCost:
    """Sums query cost over one GitHub update and keeps the rate limit from the last request."""

    def __init__(self):
        self.total_cost = 0
        self.last: Optional[Dict[str, Any]] = None

    def add(self, rate_limit: Optional[Dict[str, Any]]):
        if rate_limit is not None:
            self.total_cost += rate_limit["cost"]
            self.last = rate_limit

    def rate_limit(self) -> Optional[GraphQLRateLimit]:
        if self.last is None:
            return None
        return GraphQLRateLimit(self.total_cost, self.last["remaining"], self.last["limit"], self.last["resetAt"])


class GitHubGraphQLError(Exception):
    pass


class _GraphQLResponse(NamedTuple):
    data: Dict[str, Any]
    errors: List[Dict[str, Any]]  # each with a `path` to the field GitHub nulled; GitHub adds a `type`, e.g. NOT_FOUND


async def _graphql(
    gh: _GitHubGraphQL, query: str, cost: _GraphQLCost, variables: Optional[Dict[str, Any]] = None, *, what: str
) -> _GraphQLResponse:
    """Run `query` (the body inside `query { ... }`, with variable declarations in `variables`' keys).
    Also asks for the rate limit, adding it to `cost`. Raises GitHubGraphQLError if GitHub returned no data at all."""
    declarations = ''
    if variables:
        declarations = '(' + ', '.join(f'${name}: String!' for name in variables) + ')'
    request: Dict[str, Any] = {
        "query": f'query{declarations} {{ rateLimit {{ cost remaining limit resetAt }} {query} }}'
    }
    if variables:
        request["variables"] = variables
    response = await _retry_github_5xx(f'POST /graphql ({what})', functools.partial(gh.post, "/graphql", data=request))
    errors = response.get("errors") or []
    messages = sorted({e.get("message", str(e)) for e in errors})
    data = response.get("data")
    if data is None:
        # e.g. GitHub's query timeout: "Something went wrong while executing your query..."
        raise GitHubGraphQLError(f'no data returned: {messages}')
    if errors:
        # GitHub returns partial data with nulls where a field failed (e.g. the token can't read it), rather than failing
        log.warning(f'GitHub GraphQL: {len(errors)} errors: {messages}')
    cost.add(data.get("rateLimit"))
    return _GraphQLResponse(data, errors)


async def _list_open_pr_numbers(
    gh: _GitHubGraphQL, owner: str, repo_name: str, branch: str, cost: _GraphQLCost
) -> List[int]:
    """Numbers of the open PRs targeting `branch`, newest first (the REST listing's order)."""
    numbers: List[int] = []
    cursor: Optional[str] = None
    while True:
        variables = {"owner": owner, "name": repo_name, "branch": branch}
        after = ''
        if cursor is not None:
            variables["after"] = cursor
            after = ', after: $after'
        data, _ = await _graphql(
            gh,
            f"""
            repository(owner: $owner, name: $name) {{
              pullRequests(
                states: OPEN, baseRefName: $branch, first: {_GITHUB_GRAPHQL_PR_LIST_PAGE_SIZE}{after},
                orderBy: {{field: CREATED_AT, direction: DESC}}
              ) {{
                nodes {{ number }}
                pageInfo {{ endCursor hasNextPage }}
              }}
            }}
            """,
            cost,
            variables,
            what='list open PRs',
        )
        page = data["repository"]["pullRequests"]
        numbers.extend(node["number"] for node in page["nodes"])
        if not page["pageInfo"]["hasNextPage"]:
            return numbers
        end_cursor = page["pageInfo"]["endCursor"]
        if end_cursor is None or end_cursor == cursor:
            raise GitHubGraphQLError(f'open PR listing has a next page but no new cursor: {end_cursor!r}')
        cursor = end_cursor


async def _fetch_pr_github_data(
    gh: _GitHubGraphQL,
    owner: str,
    repo_name: str,
    pr_numbers: List[int],
    cost: Optional[_GraphQLCost] = None,
    *,
    stack_entries: bool = True,
) -> _PrFetch:
    """Fetch each PR's fields, review decision, review requests / reviews and status check rollup, batched in chunks.

    Uses GraphQL aliases (pr_N: pullRequest(number: N) {{ ... }}) to reduce round-trips.
    Chunks requests to avoid GitHub query complexity timeouts.
    Paginates if any PR has more than 20 check contexts, which is not expected in practice.

    A PR GitHub says is gone or hidden from us, or returns without a field CI needs, goes in `unreadable`; a PR GitHub
    nulls for any other reason goes in `unexplained`. Neither fails the fetch.
    """
    if cost is None:
        cost = _GraphQLCost()
    pr_fields: Dict[int, GitHubPr] = {}
    accumulated_nodes: Dict[int, List[Dict[str, Any]]] = {n: [] for n in pr_numbers}
    review_decisions: Dict[int, str] = {}
    review_data: Dict[int, Tuple[List[ReviewRequest], List[Review]]] = {}
    unreadable: Dict[int, UnreadablePrInfo] = {}
    unexplained: Dict[int, UnreadablePrInfo] = {}

    def build_query(remaining: Dict[int, Optional[str]]) -> str:
        aliases = []
        for pr_number, cursor in remaining.items():
            cursor_arg = f', after: "{cursor}"' if cursor is not None else ''
            first_page_fields = _graphql_pr_fields(stack_entries) if cursor is None else ''
            aliases.append(f"""
                pr_{pr_number}: pullRequest(number: {pr_number}) {{
                  {first_page_fields}
                  commits(last: 1) {{
                    nodes {{
                      commit {{
                        statusCheckRollup {{
                          contexts(first: 20{cursor_arg}) {{
                            nodes {{
                              __typename
                              ... on CheckRun {{
                                name
                                conclusion
                                isRequired(pullRequestNumber: {pr_number})
                              }}
                              ... on StatusContext {{
                                context
                                state
                                isRequired(pullRequestNumber: {pr_number})
                              }}
                            }}
                            pageInfo {{
                              endCursor
                              hasNextPage
                            }}
                          }}
                        }}
                      }}
                    }}
                  }}
                }}
            """)
        return f'repository(owner: "{owner}", name: "{repo_name}") {{ {"".join(aliases)} }}'

    chunks = [
        pr_numbers[i : i + _GITHUB_GRAPHQL_PR_CHUNK_SIZE]
        for i in range(0, len(pr_numbers), _GITHUB_GRAPHQL_PR_CHUNK_SIZE)
    ]
    for chunk in chunks:
        # remaining maps pr_number -> cursor (None = first page)
        remaining: Dict[int, Optional[str]] = {n: None for n in chunk}

        while remaining:
            response = await _graphql(gh, build_query(remaining), cost, what=f'PR data for {list(remaining)}')
            repo_data = response.data["repository"]
            pr_errors: Dict[str, Dict[str, Any]] = {}
            # Errors on a field below the PR, which GitHub nulls without failing the PR: reading the PR anyway would
            # take e.g. a nulled `labels` or `reviewRequests` as empty
            nested_pr_errors: Dict[str, Dict[str, Any]] = {}
            for e in response.errors:
                path = e.get("path") or []
                if path[:1] == ["repository"] and len(path) == 2:
                    pr_errors[path[1]] = e
                elif path[:1] == ["repository"] and len(path) > 2:
                    nested_pr_errors.setdefault(path[1], e)

            next_remaining: Dict[int, Optional[str]] = {}
            for pr_number, cursor in remaining.items():
                pr_data = repo_data.get(f"pr_{pr_number}")
                try:
                    nested_error = nested_pr_errors.get(f"pr_{pr_number}")
                    if pr_data is not None and nested_error is not None:
                        reason = nested_error.get("message", str(nested_error))
                        field = '.'.join(str(p) for p in nested_error["path"][2:])
                        message = f"PR kept at its previous state: GitHub failed to return {field} ({reason})"
                        log.warning(f'_fetch_pr_github_data: PR {pr_number} {message}')
                        unexplained[pr_number] = UnreadablePrInfo(None, message)
                        continue
                    if pr_data is None:
                        error = pr_errors.get(f"pr_{pr_number}")
                        if error is not None and error.get("type") in _UNREADABLE_PR_ERROR_TYPES:
                            raise UnreadablePr(error.get("message", error["type"]))
                        # Anything else (e.g. a partial timeout) may be transient: don't drop the PR and whatever CI
                        # was doing with it, just skip its update this time
                        reason = error.get("message", str(error)) if error is not None else 'no error given'
                        message = f"PR kept at its previous state: missing from GitHub's response ({reason})"
                        log.warning(f'_fetch_pr_github_data: PR {pr_number} {message}')
                        unexplained[pr_number] = UnreadablePrInfo(None, message)
                        continue
                    if cursor is None:
                        pr_fields[pr_number] = GitHubPr.from_graphql(pr_data)
                        review_data[pr_number] = _parse_review_data(pr_data)
                        raw = pr_data["reviewDecision"]
                        review_decisions[pr_number] = raw if raw is not None else "API_NONE"
                    rollup = pr_data["commits"]["nodes"][0]["commit"]["statusCheckRollup"]
                    if rollup is not None:
                        accumulated_nodes[pr_number].extend(rollup["contexts"]["nodes"])
                        if rollup["contexts"]["pageInfo"]["hasNextPage"]:
                            next_remaining[pr_number] = rollup["contexts"]["pageInfo"]["endCursor"]
                except (UnreadablePr, KeyError, TypeError, IndexError) as e:
                    message = str(e) if isinstance(e, UnreadablePr) else f'unexpected response: {type(e).__name__}: {e}'
                    log.warning(f'_fetch_pr_github_data: skipping PR {pr_number}: {message}')
                    source_sha = pr_data.get("headRefOid") if isinstance(pr_data, dict) else None
                    unreadable[pr_number] = UnreadablePrInfo(source_sha, f'PR skipped: {message}')
                    next_remaining.pop(pr_number, None)

            if next_remaining:
                log.warning(f'_fetch_pr_github_data: pagination required for PRs {list(next_remaining.keys())}')
            remaining = next_remaining

    prs = {
        n: _PrGithubData(pr_fields[n], review_decisions[n], accumulated_nodes[n], *review_data[n])
        for n in pr_numbers
        if n not in unreadable and n not in unexplained
    }
    return _PrFetch(prs, unreadable, unexplained)


def upper_stack_pr_numbers(branch: str, branch_prs: Sequence[GitHubPr]) -> List[int]:
    """Open members of the native stacks based on `branch` that don't target it, newest first.
    Found through each stack's entries, as fetched on the PRs that do target it."""
    targeting = {pr.number for pr in branch_prs}
    found: Set[int] = set()
    for pr in branch_prs:
        if pr.stack is not None and pr.stack.base_ref_name == branch and pr.stack.entries is not None:
            found.update(e.number for e in pr.stack.entries if e.state == 'OPEN')
    return sorted(found - targeting, reverse=True)


def is_upper_stack_pr(pr: GitHubPr, branch: str) -> bool:
    """Open, in a native stack based on `branch`, and targeting another PR in it rather than `branch`."""
    return (
        pr.state == 'OPEN' and pr.stack is not None and pr.stack.base_ref_name == branch and pr.base_ref_name != branch
    )


async def _fetch_pr_bodies(
    gh: _GitHubGraphQL, owner: str, repo_name: str, pr_numbers: Sequence[int], cost: _GraphQLCost
) -> Dict[int, str]:
    """Each PR's description. A PR GitHub doesn't return is left out."""
    if not pr_numbers:
        return {}
    aliases = ' '.join(f'pr_{n}: pullRequest(number: {n}) {{ body }}' for n in pr_numbers)
    data, _ = await _graphql(
        gh,
        f'repository(owner: "{owner}", name: "{repo_name}") {{ {aliases} }}',
        cost,
        what=f'bodies of PRs {list(pr_numbers)}',
    )
    repo_data = data.get("repository") or {}
    return {n: pr["body"] for n in pr_numbers if isinstance(pr := repo_data.get(f"pr_{n}"), dict) and "body" in pr}


async def _stack_infos(
    gh: _GitHubGraphQL,
    owner: str,
    repo_name: str,
    stacks: Iterable[GitHubStack],
    bodies: Dict[int, str],
    cost: _GraphQLCost,
) -> Dict[int, StackInfo]:
    """Name each stack from its position-1 PR's body: from `bodies` when already fetched, else fetched here."""
    position_one = {
        stack.number: next((e.number for e in stack.entries or () if e.position == 1), None) for stack in stacks
    }
    missing = sorted({n for n in position_one.values() if n is not None and n not in bodies})
    bodies = {**bodies, **await _fetch_pr_bodies(gh, owner, repo_name, missing, cost)}
    return {
        stack.number: stack_info(stack, bodies.get(n) if (n := position_one[stack.number]) is not None else None)
        for stack in stacks
    }


async def _fetch_branch_prs(gh: _GitHubGraphQL, owner: str, repo_name: str, branch: str) -> _BranchPrs:
    """Everything CI reads from GitHub about the open PRs targeting `branch` and the stacks based on it.

    Phase 1 lists the PRs targeting `branch`; phase 2 fetches their details, with stack entries; phase 3 fetches the
    open upper-stack PRs those entries name, and any position-1 PR body phase 2 didn't fetch (for Stack Meta).
    """
    cost = _GraphQLCost()
    numbers = await _list_open_pr_numbers(gh, owner, repo_name, branch, cost)
    fetched = await _fetch_pr_github_data(gh, owner, repo_name, numbers, cost)
    prs: Dict[int, _PrGithubData] = {}
    for number in numbers:
        data = fetched.prs.get(number)
        if data is None:
            continue
        if data.pr.state != 'OPEN' or data.pr.base_ref_name != branch:
            # Merged, closed or retargeted between the listing and the details fetch
            log.info(f'PR {number} is now {data.pr.state} targeting {data.pr.base_ref_name}; skipped for this update')
            continue
        prs[number] = data

    branch_prs = [data.pr for data in prs.values()]
    stacked_numbers = upper_stack_pr_numbers(branch, branch_prs)
    upper = await _fetch_pr_github_data(gh, owner, repo_name, stacked_numbers, cost, stack_entries=False)
    stacked: Dict[int, _PrGithubData] = {}
    for number in stacked_numbers:
        data = upper.prs.get(number)
        if data is None:
            continue
        if not is_upper_stack_pr(data.pr, branch):
            log.info(f'upper-stack PR {number} is now {data.pr.state} targeting {data.pr.base_ref_name}; skipped')
            continue
        stacked[number] = data

    stacks = {
        pr.stack.number: pr.stack
        for pr in branch_prs
        if pr.stack is not None and pr.stack.base_ref_name == branch and pr.stack.entries is not None
    }
    bodies = {number: data.pr.body for number, data in [*prs.items(), *stacked.items()]}
    stack_infos = await _stack_infos(gh, owner, repo_name, stacks.values(), bodies, cost)

    return _BranchPrs(
        numbers,
        prs,
        {**fetched.unreadable, **upper.unreadable},
        fetched.unexplained,
        cost.rate_limit(),
        stacked_numbers,
        stacked,
        upper.unexplained,
        stack_infos,
    )


class StackedPr(NamedTuple):
    """An open PR in a native stack based on a watched branch, targeting another PR in the stack rather than the branch.

    Display only: CI never builds, merges or assigns reviewers to it. When the PR below merges, GitHub retargets it onto
    the branch and it becomes a `PR`.
    """

    github: GitHubPr
    review_state: str
    review_requests: List[ReviewRequest]
    reviews: List[Review]
    github_statuses: Dict[str, GithubStatus]  # required checks only, as for `PR`

    @staticmethod
    def from_github_data(data: _PrGithubData) -> 'StackedPr':
        return StackedPr(
            data.pr,
            review_state_from_decision(data.review_decision, f'pr-{data.pr.number}'),
            data.review_requests,
            data.reviews,
            required_github_statuses(data.check_nodes),
        )


class PrSummary(NamedTuple):
    """A PR CI doesn't hold in memory (e.g. merged or closed), read from GitHub for the PR details page."""

    number: int
    title: str
    labels: List[str]
    merged: bool
    merge_commit_sha: Optional[str]
    stack_position: Optional[int]
    stack: Optional[StackInfo]


async def fetch_pr_summary(gh: _GitHubGraphQL, owner: str, repo_name: str, number: int) -> Optional[PrSummary]:
    """None if GitHub has no such PR. Raises GitHubGraphQLError if GitHub returned nothing at all, or nulled the PR
    for any reason other than not finding it."""
    cost = _GraphQLCost()
    data, errors = await _graphql(
        gh,
        f"""
        repository(owner: "{owner}", name: "{repo_name}") {{
          pullRequest(number: {number}) {{
            number title body merged
            mergeCommit {{ oid }}
            labels(first: 100) {{ nodes {{ name }} }}
            stackEntry {{ position }}
            stack {{ {_GRAPHQL_STACK_FIELDS} {_GRAPHQL_STACK_ENTRIES} }}
          }}
        }}
        """,
        cost,
        what=f'summary of PR {number}',
    )
    pr = (data.get("repository") or {}).get("pullRequest")
    if pr is None:
        # e.g. a timeout, which must not read as the PR not existing
        other_errors = sorted({e.get("message", str(e)) for e in errors if e.get("type") != "NOT_FOUND"})
        if other_errors:
            raise GitHubGraphQLError(f'PR {number} not returned: {other_errors}')
        return None
    stack = None
    if pr["stack"] is not None:
        stack_infos = await _stack_infos(
            gh, owner, repo_name, [GitHubStack.from_graphql(pr["stack"])], {number: pr["body"]}, cost
        )
        stack = next(iter(stack_infos.values()))
    merge_commit = pr["mergeCommit"]
    return PrSummary(
        number=pr["number"],
        title=pr["title"],
        labels=[label["name"] for label in pr["labels"]["nodes"]],
        merged=pr["merged"],
        merge_commit_sha=merge_commit["oid"] if pr["merged"] and merge_commit is not None else None,
        stack_position=pr["stackEntry"]["position"] if pr["stackEntry"] is not None else None,
        stack=stack,
    )


class WatchedBranch(Code):
    def __init__(
        self,
        index: int,
        branch: FQBranch,
        deployable: bool,
        mergeable: bool,
        developers: List[UserData],
    ):
        self.index = index
        self.branch = branch
        self.deployable = deployable
        self.mergeable = mergeable
        self.developers = developers

        self.prs: Dict[int, PR] = {}
        # Display only: build, merge, heal and #assign code reads `prs`, never these
        self.stacked_prs: Dict[int, StackedPr] = {}
        self.stacks: Dict[int, StackInfo] = {}
        self.sha: Optional[str] = None
        self.last_seen_sha: Optional[str] = None

        self.pip_version: Optional[str] = None

        self.deploy_batch: Union[Batch, MergeFailureBatch, None] = None
        # success, failure, pending
        self._deploy_state: Optional[str] = None

        self.updating: bool = False
        self.github_changed: bool = True
        self.batch_changed: bool = True
        self.state_changed: bool = True

        self.n_running_batches: int = 0

        # From the last GitHub update's PR GraphQL queries; None until the first one
        self.graphql_rate_limit: Optional[GraphQLRateLimit] = None
        # (PR number, head SHA) of the PRs CI couldn't read last update, so each is recorded as an event once
        self.pr_read_errors: Set[Tuple[int, Optional[str]]] = set()

        # Recorded for display only; nothing reads these to make a decision
        self.last_update_started_ms: Optional[int] = None
        self.last_update: Optional[LastUpdate] = None
        self.last_github_api_error: Optional[GitHubApiError] = None
        # Snapshot after the REST ref fetch, before the GraphQL queries overwrite gh.rate_limit
        self.rest_rate_limit: Optional[RestRateLimit] = None

        self.merge_candidate: Optional[PR] = None

        # Remember an async merge that was requested but not (observed to be) completed yet
        self.pending_merge: Optional[PendingMerge] = None

        # Async merge failures are only observed on a later pass, so remember them to give other PRs a turn
        self.failed_merges: Dict[MergeAttempt, FailedMerge] = {}

    def tracks_pr_event(self, number: int, base: FQBranch) -> bool:
        """Whether a webhook about PR `number`, whose base is `base`, should trigger a GitHub update. True for a PR CI
        holds, one targeting this branch, or one targeting a held PR's head branch (e.g. a new upper-stack PR)."""
        if number in self.prs or number in self.stacked_prs or base == self.branch:
            return True
        return any(pr.source_branch == base for pr in self.prs.values()) or any(
            pr.github.source_branch == base for pr in self.stacked_prs.values()
        )

    def running_prs(self) -> List[PR]:
        return [pr for pr in self.prs.values() if pr.batch and not pr.build_state]

    def prs_in_merge_priority_order(self) -> Iterable[PR]:
        return sorted(self.prs.values(), key=lambda pr: pr.merge_priority(), reverse=True)

    @property
    def deploy_state(self):
        return self._deploy_state

    @deploy_state.setter
    def deploy_state(self, new_state):
        self._deploy_state = new_state

    def short_str(self):
        return f'br-{self.branch.repo.owner}-{self.branch.repo.name}-{self.branch.name}'

    def repo_dir(self):
        return f'repos/{self.branch.repo.short_str()}'

    def config(self):
        assert self.sha is not None
        return {
            'checkout_script': self.checkout_script(),
            'branch': self.branch.name,
            'pip_version': self.pip_version or '',
            'repo': self.branch.repo.short_str(),
            'repo_url': self.branch.repo.url,
            'sha': self.sha,
            'developers': self.developers,
        }

    async def notify_github_changed(
        self, db: Database, batch_client: BatchClient, gh: gh_aiohttp.GitHubAPI, frozen: bool
    ):
        self.github_changed = True
        await self._update(db, batch_client, gh, frozen)

    async def notify_batch_changed(
        self, db: Database, batch_client: BatchClient, gh: gh_aiohttp.GitHubAPI, frozen: bool
    ):
        self.batch_changed = True
        await self._update(db, batch_client, gh, frozen)

    async def update(self, db: Database, batch_client: BatchClient, gh: gh_aiohttp.GitHubAPI, frozen: bool):
        # update everything
        self.github_changed = True
        self.batch_changed = True
        self.state_changed = True
        await self._update(db, batch_client, gh, frozen)

    async def _update(self, db: Database, batch_client: BatchClient, gh: gh_aiohttp.GitHubAPI, frozen: bool):
        if self.updating:
            log.info(f'already updating {self.short_str()}')
            return

        t_update_start = time.monotonic()
        started_ms = self.last_update_started_ms = time_msecs()
        error: Optional[str] = None
        stage = 'start'
        try:
            log.info(f'start update {self.short_str()}')
            self.updating = True

            while self.github_changed or self.batch_changed or self.state_changed:
                if self.github_changed:
                    self.github_changed = False
                    stage = 'update github'
                    await self._update_github(db, gh)

                if self.batch_changed:
                    self.batch_changed = False
                    stage = 'update batch'
                    await self._update_batch(batch_client, db)

                if self.state_changed:
                    self.state_changed = False
                    stage = 'heal'
                    await self._heal(db, batch_client, gh, frozen)
                    if self.mergeable and self.merge_paused_reason(frozen) is None:
                        stage = 'merge'
                        await self.try_to_merge(db, gh)
        except BaseException as e:
            error = f'{type(e).__name__}: {e}'
            if isinstance(e, GitHubCallFailed):
                self.record_github_api_error(e.what, e.cause)
            if isinstance(e, Exception):
                # Recorded here rather than by the caller, so updates triggered by webhooks and callbacks are recorded too
                await record_event(
                    db,
                    CIEvent.UPDATE_FAILED,
                    target_branch=self.branch.short_str(),
                    message=f'{stage}: {describe_exception(e)}',
                )
            raise
        finally:
            t_total = time.monotonic() - t_update_start
            WATCHED_BRANCH_UPDATE_LATENCY.set(t_total)
            log.info(f'update done {self.short_str()} in {t_total:.1f}s')
            self.updating = False
            self.last_update = LastUpdate(started_ms, time_msecs(), error)

    def record_github_api_error(self, operation: str, e: BaseException):
        status = getattr(e, 'status_code', None) or getattr(e, 'status', None)
        self.last_github_api_error = GitHubApiError(
            time_msecs(), operation, int(status) if status is not None else None, str(e)
        )

    def merge_paused_reason(self, frozen: bool) -> Optional[MergePausedReason]:
        """Why merging is paused branch-wide, if it is. A pending merge isn't a pause."""
        if frozen:
            return 'frozen'
        if self.deploy_batch is not None and self.deploy_state is None:
            return 'deploying'
        return None

    async def try_to_merge(self, db: Database, gh):
        assert self.mergeable
        current_attempts = {self._merge_attempt(pr) for pr in self.prs.values() if pr.source_sha and self.sha}
        self.failed_merges = {a: f for a, f in self.failed_merges.items() if a in current_attempts}
        if (
            self.pending_merge is not None
            and self.pending_merge.uuid is None
            and self.pending_merge.pr_number not in self.prs
        ):
            # still open but unreadable: re-requesting the merge needs the PR, so wait until it can be read again
            log.info(f'pending merge {self.branch.short_str()} {self.pending_merge.pr_number} unreadable; waiting')
            return
        if (
            self.pending_merge is not None
            and self.pending_merge.uuid is None
            and not self.prs[self.pending_merge.pr_number].is_mergeable()
        ):
            # checking a merge without a uuid means requesting it again, which is only right while the PR is mergeable
            log.info(f'pending merge {self.branch.short_str()} {self.pending_merge.pr_number} no longer mergeable')
            self.pending_merge = None
        if self.pending_merge is not None:
            pending = self.pending_merge
            result = await self._check_pending_merge(db, gh)
            if result == 'merged':
                self._target_merged()
            if result != 'failed':
                return
            self._record_failed_merge(MergeAttempt(pending.pr_number, pending.source_sha, pending.target_sha))
        for pr in self.prs_in_merge_priority_order():
            if pr.is_mergeable() and not self._backing_off(pr):
                result, uuid = await pr.merge(db, gh)
                if result == 'merged':
                    self._target_merged()
                    return
                if result == 'pending':
                    attempt = self._merge_attempt(pr)
                    self.pending_merge = PendingMerge(
                        pr.number, uuid, attempt.source_sha, attempt.target_sha, requested_at_ms=time_msecs()
                    )
                    return

    def _merge_attempt(self, pr: PR) -> MergeAttempt:
        assert pr.source_sha is not None and self.sha is not None
        return MergeAttempt(pr.number, pr.source_sha, self.sha)

    def _record_failed_merge(self, attempt: MergeAttempt):
        previous = self.failed_merges.get(attempt)
        failures = previous.failures + 1 if previous else 1
        backoff = MERGE_RETRY_BACKOFF_SECS[min(failures, len(MERGE_RETRY_BACKOFF_SECS)) - 1]
        self.failed_merges[attempt] = FailedMerge(failures, time_msecs() + backoff * 1000)
        log.info(
            f'merge {self.branch.short_str()} {attempt.pr_number} failed {failures} time(s), backing off {backoff}s'
        )

    def failed_merge(self, pr: PR) -> Optional[FailedMerge]:
        if pr.source_sha is None or self.sha is None:
            return None
        return self.failed_merges.get(self._merge_attempt(pr))

    def _backing_off(self, pr: PR) -> bool:
        failed = self.failed_merge(pr)
        return failed is not None and time_msecs() < failed.retry_after_ms

    def _pending_merge_event_fields(self) -> Dict[str, Any]:
        assert self.pending_merge is not None
        return {
            'target_branch': self.branch.short_str(),
            'pr_number': self.pending_merge.pr_number,
            'source_sha': self.pending_merge.source_sha,
            'target_sha': self.pending_merge.target_sha,
            'merge_uuid': self.pending_merge.uuid,
        }

    async def _check_pending_merge(self, db: Database, gh) -> MergeResult:
        assert self.pending_merge is not None
        pr_number, uuid = self.pending_merge.pr_number, self.pending_merge.uuid
        if uuid is None:
            # Without a uuid we can't poll, so re-request the merge: a 409 means it is still in flight.
            pr = self.prs[pr_number]
            result, uuid = await pr.merge(db, gh)
            self.pending_merge = self.pending_merge._replace(uuid=uuid) if result == 'pending' else None
            return result
        url = f'{_async_merge_url(self.branch.repo.short_str(), pr_number)}/{uuid}'
        try:
            response = await gh.getitem(url, extra_headers=GITHUB_ASYNC_MERGE_HEADERS)
        except gidgethub.HTTPException as e:
            if e.status_code == 404:
                # async merge results expire after 24 hours
                log.info(f'pending merge {self.branch.short_str()} {pr_number} expired')
                self.pending_merge = None
                return 'failed'
            log.info(f'checking pending merge {self.branch.short_str()} {pr_number} failed', exc_info=True)
            self.record_github_api_error(f'poll pending merge {pr_number}', e)
            return 'pending'
        except aiohttp.client_exceptions.ClientResponseError as e:
            log.info(f'checking pending merge {self.branch.short_str()} {pr_number} failed', exc_info=True)
            self.record_github_api_error(f'poll pending merge {pr_number}', e)
            return 'pending'

        result = _merge_result(response)
        if result == 'pending':
            return result
        log.info(f'pending merge {self.branch.short_str()} {pr_number} finished: {response}')
        await record_merge_result(db, result, response, **self._pending_merge_event_fields())
        self.pending_merge = None
        return result

    def _target_merged(self):
        self.github_changed = True
        self.sha = None
        self.state_changed = True
        self.merge_candidate = None

    async def _update_github(self, db: Database, gh):
        log.info(f'update github {self.short_str()}')

        repo_ss = self.branch.repo.short_str()

        ref_url = f'/repos/{repo_ss}/git/refs/heads/{self.branch.name}'
        branch_gh_json = await _retry_github_5xx(f'GET {ref_url}', lambda: gh.getitem(ref_url))
        new_sha = branch_gh_json['object']['sha']
        if new_sha != self.sha:
            log.info(f'{self.branch.short_str()} sha changed: {self.sha} => {new_sha}')
            self.sha = new_sha
            self.state_changed = True
        # self.sha is reset to None after a merge to force a refetch, so track the last seen sha separately
        if new_sha != self.last_seen_sha:
            if self.last_seen_sha is not None:
                await record_event(
                    db,
                    CIEvent.TARGET_MOVED,
                    target_branch=self.branch.short_str(),
                    target_sha=new_sha,
                    previous_sha=self.last_seen_sha,
                )
            self.last_seen_sha = new_sha

        if gh.rate_limit is not None:
            self.rest_rate_limit = RestRateLimit(
                gh.rate_limit.remaining, gh.rate_limit.limit, gh.rate_limit.reset_datetime.isoformat()
            )

        fetched = await _fetch_branch_prs(gh, self.branch.repo.owner, self.branch.repo.name, self.branch.name)
        self.graphql_rate_limit = fetched.rate_limit
        await self._record_pr_read_errors(
            db, {**fetched.unreadable, **fetched.unexplained, **fetched.stacked_unexplained}
        )

        new_prs: Dict[int, PR] = {}
        for number in fetched.numbers:
            pr_data = fetched.prs.get(number)
            if pr_data is None:
                if number in fetched.unexplained and number in self.prs:
                    new_prs[number] = self.prs[number]
                continue
            if number in self.prs:
                pr = self.prs[number]
                old_source_sha = pr.source_sha
                pr.update_from_github(pr_data.pr)
                if pr.source_sha != old_source_sha:
                    await pr.request_build(db, f'new commit {pr.source_sha[:8]}')
            else:
                pr = PR.from_github(pr_data.pr, self)
                if self.prs:
                    await pr.request_build(db, 'initial build')
            new_prs[number] = pr
        for number, pr in self.prs.items():
            if number not in new_prs:
                pr.decrement_pr_metric()
        self.prs = new_prs

        if self.pending_merge is not None and self.pending_merge.pr_number not in fetched.numbers:
            # Not when the PR is merely unreadable this update. The target sha fetched above may predate this PR's
            # merge, so refetch it
            log.info(f'pending merge {self.branch.short_str()} {self.pending_merge.pr_number} no longer open')
            self.pending_merge = None
            self._target_merged()

        for number in fetched.prs:
            # Not PRs kept at their previous state: their assignees may be stale
            await new_prs[number].assign_gh_reviewer_if_requested(db, gh)

        summary = []
        for pr_number, pr_data in fetched.prs.items():
            review_decision, check_nodes = pr_data.review_decision, pr_data.check_nodes
            required_nodes = [c for c in check_nodes if c["isRequired"]]
            required_statuses = [
                github_status(c["conclusion"] if c["__typename"] == "CheckRun" else c["state"]) for c in required_nodes
            ]
            if any(s == GithubStatus.FAILURE for s in required_statuses):
                check_decision = 'failing'
            elif required_statuses and all(s == GithubStatus.SUCCESS for s in required_statuses):
                check_decision = 'passing'
            else:
                check_decision = 'pending'
            summary.append((pr_number, review_decision, len(check_nodes), len(required_nodes), check_decision))
        log.info(
            f'update github {self.short_str()}: PR data fetched '
            f'(pr_number, review_decision, total_checks, required_checks, check_decision): {summary}; '
            f'graphql rate limit: {fetched.rate_limit}'
        )

        for number, pr_data in fetched.prs.items():
            new_prs[number]._apply_github_data(pr_data)

        stacked_prs: Dict[int, StackedPr] = {}
        for number in fetched.stacked_numbers:
            if (pr_data := fetched.stacked.get(number)) is not None:
                stacked_prs[number] = StackedPr.from_github_data(pr_data)
            elif number in fetched.stacked_unexplained and number in self.stacked_prs:
                stacked_prs[number] = self.stacked_prs[number]
        self.stacked_prs = stacked_prs
        self.stacks = fetched.stacks

    async def _record_pr_read_errors(self, db: Database, unreadable: Dict[int, UnreadablePrInfo]):
        """Record an update_failed event, with its pr_number, for each PR newly unreadable (or at a new head SHA).
        The update itself carried on without that PR."""
        current = {(number, info.source_sha) for number, info in unreadable.items()}
        for number, info in unreadable.items():
            if (number, info.source_sha) not in self.pr_read_errors:
                await record_event(
                    db,
                    CIEvent.UPDATE_FAILED,
                    target_branch=self.branch.short_str(),
                    pr_number=number,
                    source_sha=info.source_sha,
                    message=info.message,
                )
        self.pr_read_errors = current

    async def _update_deploy(self, batch_client, db: Database):
        assert self.deployable

        if self.deploy_state:
            assert self.deploy_batch
            return

        if self.deploy_batch is None:
            running_deploy_batches = batch_client.list_batches(
                f'!complete deploy=1 target_branch={self.branch.short_str()} user:ci'
            )
            running_deploy_batches = [b async for b in running_deploy_batches]
            if running_deploy_batches:
                self.deploy_batch = max(running_deploy_batches, key=lambda b: b.id)
            else:
                deploy_batches = batch_client.list_batches(
                    f'deploy=1 target_branch={self.branch.short_str()} sha={self.sha} user:ci'
                )
                deploy_batches = [b async for b in deploy_batches]
                if deploy_batches:
                    self.deploy_batch = max(deploy_batches, key=lambda b: b.id)

        if self.deploy_batch:
            assert isinstance(self.deploy_batch, Batch)
            try:
                status = await self.deploy_batch.status()
            except aiohttp.client_exceptions.ClientResponseError as exc:
                log.exception(
                    f'Could not update deploy_batch status due to exception {exc}, setting deploy_batch to None'
                )
                await record_event(
                    db,
                    CIEvent.DEPLOY_STATUS_FAILED,
                    target_branch=self.branch.short_str(),
                    batch_id=self.deploy_batch.id,
                    message=describe_exception(exc),
                )
                self.deploy_batch = None
                return
            if status['complete']:
                if status['state'] == 'success':
                    self.deploy_state = 'success'
                else:
                    self.deploy_state = 'failure'
                await record_event(
                    db,
                    CIEvent.DEPLOY_FINISHED,
                    target_branch=self.branch.short_str(),
                    batch_id=self.deploy_batch.id,
                    target_sha=self.deploy_batch.attributes.get('sha'),
                    message=self.deploy_state,
                )

                if not is_test_deployment and self.deploy_state == 'failure':
                    url = deploy_config.external_url('batch', f'/batches/{self.deploy_batch.id}')
                    deploy_failure_message = f"""
state: {self.deploy_state}
branch: {self.branch.short_str()}
sha: {self.sha}
url: {url}
"""
                    await send_zulip_deploy_failure_message(
                        deploy_failure_message, db, self.branch.short_str(), self.sha
                    )
                self.state_changed = True

    async def _heal_deploy(self, db: Database, batch_client: BatchClient, frozen: bool):
        assert self.deployable

        if not self.sha:
            return

        if not frozen and (
            self.deploy_batch is None or (self.deploy_state and self.deploy_batch.attributes['sha'] != self.sha)
        ):
            async with repos_lock:
                await self._start_deploy(db, batch_client)

    async def _update_batch(self, batch_client: BatchClient, db: Database):
        log.info(f'update batch {self.short_str()}')

        if self.deployable:
            await self._update_deploy(batch_client, db)

        for pr in self.prs.values():
            await pr._update_batch(batch_client, db)

    async def _heal(self, db: Database, batch_client: BatchClient, gh: gh_aiohttp.GitHubAPI, frozen: bool):
        log.info(f'heal {self.short_str()}')

        if self.deployable:
            await self._heal_deploy(db, batch_client, frozen)

        merge_candidate = None
        merge_candidate_pri = None
        for pr in self.prs.values():
            if await pr.could_be_merge_candidate(db):
                pri = pr.merge_priority()
                if not merge_candidate or (merge_candidate_pri is not None and pri > merge_candidate_pri):
                    merge_candidate = pr
                    merge_candidate_pri = pri

        self.merge_candidate = merge_candidate

        if merge_candidate:
            log.info(f'merge candidate {merge_candidate.number}')

        self.n_running_batches = len(self.running_prs())

        prs_by_prio = self.prs_in_merge_priority_order()

        for pr in prs_by_prio:
            await pr._heal(batch_client, db, pr == merge_candidate, gh)

        # cancel orphan builds
        running_batches = batch_client.list_batches(
            f'!complete !open test=1 target_branch={self.branch.short_str()} user:ci'
        )
        seen_batch_ids = set(pr.batch.id for pr in self.prs.values() if pr.batch and isinstance(pr.batch, Batch))
        async for batch in running_batches:
            if batch.id not in seen_batch_ids:
                attrs = batch.attributes
                log.info(f'cancel batch {batch.id} for {attrs["pr"]} {attrs["source_sha"]} => {attrs["target_sha"]}')
                await batch.cancel()
                await record_event(
                    db,
                    CIEvent.BUILD_CANCELLED,
                    target_branch=self.branch.short_str(),
                    pr_number=int(attrs['pr']),
                    batch_id=batch.id,
                    source_sha=attrs['source_sha'],
                    target_sha=attrs['target_sha'],
                    message='no longer the current build for its PR (new commit, retry, or PR closed)',
                )

    async def _start_deploy(self, db: Database, batch_client: BatchClient):
        # not deploying
        assert not self.deploy_batch or self.deploy_state

        self.deploy_batch = None
        self.deploy_state = None

        deploy_batch = None
        assert self.sha is not None
        try:
            repo_dir = self.repo_dir()
            await check_shell(f"""
mkdir -p {shq(repo_dir)}
(cd {shq(repo_dir)}; {self.checkout_script()})
""")
            self.pip_version = _read_pip_version(repo_dir)
            pip_version = self.pip_version
            if pip_version is None:
                raise ValueError(f'could not determine HAIL_PIP_VERSION: hail/Makefile not found in {repo_dir}')
            is_release = False
            try:
                await check_shell_output(
                    f'git -C {shq(repo_dir)} ls-remote --exit-code --tags origin {shq(pip_version)}'
                )
            except CalledProcessError as e:
                if e.returncode == 2:
                    is_release = True
                else:
                    raise
            log.info(f'deploy for {self.branch.short_str()} @ {self.sha[:8]}: is_release={is_release}')

            with open(f'{repo_dir}/build.yaml', 'r', encoding='utf-8') as f:
                config = BuildConfiguration(
                    self, f.read(), requested_step_names=DEPLOY_STEPS or None, scope='deploy', is_release=is_release
                )
                namespace = config.namespace()
                services = config.deployed_services()
            with open(f'{repo_dir}/ci/test/resources/build.yaml', 'r', encoding='utf-8') as f:
                test_services = BuildConfiguration(self, f.read(), scope='deploy').deployed_services()

            services.extend(test_services)
            assert namespace is not None
            await add_deployed_services(db, namespace, services, None)

            log.info(f'creating deploy batch for {self.branch.short_str()}')
            batch_name = f'Deploy {self.branch.name} @ {self.sha[:8]}'
            if is_release:
                batch_name += f' / Release {pip_version}'
            deploy_batch = batch_client.create_batch(
                attributes={
                    'token': secrets.token_hex(16),
                    'deploy': '1',
                    'target_branch': self.branch.short_str(),
                    'sha': self.sha,
                    'name': batch_name,
                    'batch_type': 'ci/release/prod' if is_release else 'ci/deploy/prod',
                }
            )
            try:
                config.build(deploy_batch, self, scope='deploy')
            except Exception as e:
                deploy_failure_message = f"""
branch: {self.branch.short_str()}
sha: {self.sha}
Deploy config failed to build with exception:
```python
{e}
```
"""
                await send_zulip_deploy_failure_message(deploy_failure_message, db, self.branch.short_str(), self.sha)
                raise
            await deploy_batch.submit()
            self.deploy_batch = deploy_batch
            await record_event(
                db,
                CIEvent.DEPLOY_STARTED,
                target_branch=self.branch.short_str(),
                batch_id=deploy_batch.id,
                target_sha=self.sha,
                message=batch_name,
            )
        except concurrent.futures.CancelledError:
            raise
        except Exception as e:  # pylint: disable=broad-except
            log.exception('could not start deploy')
            await record_event(
                db,
                CIEvent.DEPLOY_START_FAILED,
                target_branch=self.branch.short_str(),
                target_sha=self.sha,
                message=describe_exception(e),
            )
            self.deploy_batch = MergeFailureBatch(
                e, attributes={'deploy': '1', 'target_branch': self.branch.short_str(), 'sha': self.sha}
            )
            self.deploy_state = 'checkout_failure'
        finally:
            if deploy_batch and not self.deploy_batch:
                log.info(f'deleting partially deployed batch {deploy_batch.id}')
                await deploy_batch.delete()

    def checkout_script(self) -> str:
        assert self.sha
        return f"""
{clone_or_fetch_script(self.branch.repo.url)}

git checkout {shq(self.sha)}
"""


class UnwatchedBranch(Code):
    def __init__(
        self,
        branch: FQBranch,
        sha: str,
        userdata: UserData,
        developers: List[UserData],
        *,
        extra_config: Optional[Dict[str, Any]] = None,
    ):
        self.branch = branch
        self.user: str = userdata['username']
        self.namespace: str = userdata['namespace_name']
        self.developers = developers
        self.sha = sha
        self.extra_config = extra_config

        self.deploy_batch: Optional[Batch] = None

    def short_str(self) -> str:
        return f'br-{self.branch.repo.owner}-{self.branch.repo.name}-{self.branch.name}'

    def repo_dir(self) -> str:
        return f'repos/{self.branch.repo.short_str()}'

    def config(self) -> Dict[str, str]:
        config = {
            'checkout_script': self.checkout_script(),
            'branch': self.branch.name,
            'repo': self.branch.repo.short_str(),
            'repo_url': self.branch.repo.url,
            'sha': self.sha,
            'user': self.user,
            'developers': self.developers,
        }
        if self.extra_config is not None:
            config.update(self.extra_config)
        return config

    async def deploy(
        self, db: Database, batch_client: BatchClient, steps: Sequence[str], excluded_steps: Sequence[str] = ()
    ):
        assert not self.deploy_batch

        deploy_batch = None
        try:
            repo_dir = self.repo_dir()
            await check_shell(f"""
mkdir -p {shq(repo_dir)}
(cd {shq(repo_dir)}; {self.checkout_script()})
""")
            log.info(f'User {self.user} requested these steps for dev deploy: {steps}')
            with open(f'{repo_dir}/build.yaml', 'r', encoding='utf-8') as f:
                config = BuildConfiguration(
                    self, f.read(), scope='dev', requested_step_names=steps, excluded_step_names=excluded_steps
                )
                namespace = config.namespace()
                services = config.deployed_services()
            with open(f'{repo_dir}/ci/test/resources/build.yaml', 'r', encoding='utf-8') as f:
                test_services = BuildConfiguration(self, f.read(), scope='dev').deployed_services()
            if namespace is not None:
                services.extend(test_services)
                await add_deployed_services(db, namespace, services, None)

            log.info(f'creating dev deploy batch for {self.branch.short_str()} and user {self.user}')

            deploy_batch = batch_client.create_batch(
                attributes={
                    'token': secrets.token_hex(16),
                    'target_branch': self.branch.short_str(),
                    'sha': self.sha,
                    'user': self.user,
                    'dev_deploy': '1',
                    'name': f'Dev deploy {self.branch.name} by {self.user} @ {self.sha[:8]}',
                    'batch_type': 'hailctl/dev_deploy/deploy_batch',
                }
            )
            config.build(deploy_batch, self, scope='dev')
            await deploy_batch.submit()
            self.deploy_batch = deploy_batch
            return deploy_batch.id
        finally:
            if deploy_batch and not self.deploy_batch and isinstance(deploy_batch, Batch):
                log.info(f'deleting partially created deploy batch {deploy_batch.id}')
                await deploy_batch.delete()

    def checkout_script(self) -> str:
        return f"""
{clone_or_fetch_script(self.branch.repo.url)}

git checkout {shq(self.sha)}
"""
