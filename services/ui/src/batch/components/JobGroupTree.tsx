import { useState } from 'react';
import { ROOT_JOB_GROUP_ID } from '../../shared/batchApi';
import type { HailApi, JobGroup, JobListEntry, JobListPageLink } from '../../shared/batchApi';
import { SegmentedBar } from '../../shared/SegmentedBar';
import type { Segment } from '../../shared/SegmentedBar';
import { SpinnerIcon } from '../../shared/SpinnerIcon';
import { useFillingJobListPage } from '../../shared/useJobList';
import { useJobGroupChildren } from '../hooks/useJobGroups';
import { CollapsibleItem } from './CollapsibleItem';
import { StateIcon } from './StateIcon';

export const GROUP_PAGE_SIZE = 50;

function groupSegments(g: JobGroup): Segment[] {
  const inProgress = g.n_jobs - g.n_completed;
  return [
    [g.n_succeeded, 'bg-green-500', `Succeeded: ${g.n_succeeded}`],
    [inProgress, 'bg-sky-400', `In progress: ${inProgress}`],
    [g.n_failed, 'bg-red-500', `Failed: ${g.n_failed}`],
    [g.n_cancelled, 'bg-zinc-400', `Cancelled: ${g.n_cancelled}`],
  ];
}

function groupLabel(g: JobGroup): string {
  return g.attributes?.name ?? (g.job_group_id === ROOT_JOB_GROUP_ID ? 'All jobs' : `Job group ${g.job_group_id}`);
}

interface TreeContext {
  api: HailApi;
  basePath: string;
  batchId: string;
  refetchInterval: number | false;
}

function GroupJobList({ basePath, batchId, jobs }: { basePath: string; batchId: string; jobs: JobListEntry[] }): JSX.Element {
  return (
    <ul className="divide-y divide-zinc-100 border border-zinc-200 rounded">
      {jobs.map((job) => (
        <li key={job.job_id} className="flex items-center gap-2 px-3 py-1.5 text-sm">
          <StateIcon state={job.state} />
          <a href={`${basePath}/batches/${batchId}/jobs/${job.job_id}`} className="text-sky-600 hover:underline">
            {job.job_id}
          </a>
          <span className={job.name ? 'text-zinc-600' : 'text-zinc-400 italic'}>{job.name ?? 'no name'}</span>
          {job.exit_code != null && <span className="text-zinc-400">(exit {job.exit_code})</span>}
        </li>
      ))}
    </ul>
  );
}

// The jobs directly in a group (not its sub-groups'), a page at a time.
function GroupOwnJobs({ ctx, group }: { ctx: TreeContext; group: JobGroup }): JSX.Element | null {
  const [start, setStart] = useState<JobListPageLink | null>(null);
  const page = useFillingJobListPage(ctx.api, ctx.batchId, {
    jobGroupIds: [group.job_group_id],
    recursive: false,
    include: ['exit_code'],
    scanStartJobId: start?.scan_start_job_id,
    scanDirection: start?.scan_direction,
  }, { pageSize: GROUP_PAGE_SIZE, refetchInterval: ctx.refetchInterval });

  if (page.error && page.jobs == null) {
    return <p className="text-xs text-red-600 mt-2">Error loading jobs: {page.error instanceof Error ? page.error.message : String(page.error)}</p>;
  }
  if (page.jobs == null) return <p className="text-xs text-zinc-400 mt-2">Loading jobs&hellip;</p>;
  if (page.jobs.length === 0 && start == null && !page.filling) return null;
  const busy = page.filling || (page.isFetching && page.isPlaceholderData);
  return (
    <div className={`mt-2 transition-opacity ${busy ? 'opacity-60' : ''}`}>
      <p className="text-xs text-zinc-400 mb-1 flex items-center gap-1">
        Jobs directly in this group
        {busy && <SpinnerIcon className="text-zinc-400" />}
      </p>
      <GroupJobList basePath={ctx.basePath} batchId={ctx.batchId} jobs={page.jobs} />
      {page.error && (
        <p className="text-xs text-red-600 mt-1 flex items-center gap-2">
          Error loading more jobs: {page.error instanceof Error ? page.error.message : String(page.error)}
          <button type="button" onClick={page.rescan} className="text-sky-600 hover:underline">
            Retry
          </button>
        </p>
      )}
      {/* A page that took several scan windows isn't polled, so it refreshes when asked. */}
      {(page.previousPage || page.nextPage || (page.chunkCount > 1 && !page.filling)) && (
        <div className="mt-1 flex justify-end gap-2 text-xs">
          {page.chunkCount > 1 && !page.filling && (
            <button type="button" disabled={busy} onClick={page.rescan} className="text-sky-600 hover:underline disabled:opacity-50">
              Refresh
            </button>
          )}
          {page.previousPage && (
            <button type="button" disabled={busy} onClick={() => { setStart(page.previousPage); }} className="text-sky-600 hover:underline disabled:opacity-50">
              Previous {GROUP_PAGE_SIZE}
            </button>
          )}
          {page.nextPage && (
            <button type="button" disabled={busy} onClick={() => { setStart(page.nextPage); }} className="text-sky-600 hover:underline disabled:opacity-50">
              Next {GROUP_PAGE_SIZE}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

// Mounted only while the group is expanded, so nothing is fetched for collapsed groups.
function GroupContents({ ctx, group }: { ctx: TreeContext; group: JobGroup }): JSX.Element {
  const children = useJobGroupChildren(ctx.api, ctx.batchId, group.job_group_id, { refetchInterval: ctx.refetchInterval });
  return (
    <div className="pl-4">
      {children.error && children.data == null ? (
        <p className="text-xs text-red-600">
          Error loading sub-groups: {children.error instanceof Error ? children.error.message : String(children.error)}
        </p>
      ) : children.data == null ? (
        <p className="text-xs text-zinc-400">Checking for sub-groups&hellip;</p>
      ) : children.data.groups.length > 0 ? (
        <>
          <ul className="border-l border-zinc-200">
            {children.data.groups.map((child) => <GroupRow key={child.job_group_id} ctx={ctx} group={child} />)}
          </ul>
          {children.data.truncated && (
            <p className="text-xs text-zinc-400 mt-1">Showing the first {children.data.groups.length.toLocaleString()} sub-groups.</p>
          )}
        </>
      ) : null}
      <GroupOwnJobs ctx={ctx} group={group} />
    </div>
  );
}

function GroupRow({ ctx, group, startOpen = false }: { ctx: TreeContext; group: JobGroup; startOpen?: boolean }): JSX.Element {
  return (
    <CollapsibleItem
      title={groupLabel(group)}
      startOpen={startOpen}
      summary={
        <span className="flex items-center gap-2">
          <SegmentedBar segments={groupSegments(group)} total={group.n_jobs} className="h-3 w-32" />
          <span>{group.n_completed.toLocaleString()}/{group.n_jobs.toLocaleString()} jobs</span>
        </span>
      }
    >
      <GroupContents ctx={ctx} group={group} />
    </CollapsibleItem>
  );
}

// A batch's job groups as an expandable tree, starting from `root`. Each expanded group loads its
// sub-groups and its own jobs, and polls them at `refetchInterval`.
export function JobGroupTree({ api, basePath, batchId, root, refetchInterval }: {
  api: HailApi;
  basePath: string;
  batchId: string;
  root: JobGroup;
  refetchInterval: number | false;
}): JSX.Element {
  const ctx: TreeContext = { api, basePath, batchId, refetchInterval };
  return (
    <ul className="border border-zinc-200 rounded divide-y divide-zinc-100">
      <GroupRow ctx={ctx} group={root} startOpen />
    </ul>
  );
}
