import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { batchQueryKeys } from '../../shared/batchApi';
import type { Batch, JobListEntry, JobState } from '../../shared/batchApi';
import { StateIcon, BatchStateIcon } from './StateIcon';
import { CollapsibleItem } from './CollapsibleItem';
import { CostDisplay } from './CostDisplay';
import { BatchActionDialog, type BatchAction } from './BatchActionDialog';
import { AutoRefreshBar } from '../../shared/AutoRefreshBar';
import { SpinnerIcon } from '../../shared/SpinnerIcon';
import { formatDuration, formatTimestamp } from '../../shared/timeUtils';
import { useNow } from '../../shared/useNow';
import { QueryBuilder } from '../../shared/QueryBuilder';
import { JOB_LIST_STATES, jobListQueryFields } from '../../shared/queryFields';
import { jobListFilterText } from '../../shared/querySyntax';
import { useBatchDetails } from '../hooks/useBatchDetails';
import { rootJobGroup } from '../hooks/useJobGroups';
import { JobGroupTree } from './JobGroupTree';
import { BatchTimingPanel } from './BatchTimingPanel';
import { BatchGraphPanel } from './BatchGraphPanel';
import type { ScanProgress } from '../../shared/useJobList';

interface Props {
  basePath: string;
  batchId: string;
}

function BillingProjectBadge({ billingProject, accruedCost, limit }: {
  billingProject: string;
  accruedCost: number;
  limit?: number | null;
}): JSX.Element {
  const fraction = limit != null && limit > 0 ? accruedCost / limit : limit === 0 ? 1 : null;
  const level = fraction == null ? 'no_limit' : fraction >= 1 ? 'error' : fraction >= 0.8 ? 'warning' : 'ok';
  return (
    <span className="relative group cursor-default inline-flex items-center gap-0.5">
      <span className="material-symbols-outlined text-base text-zinc-400">info</span>
      <span className="underline decoration-dotted decoration-zinc-400">{billingProject}</span>
      <span className="absolute left-0 bottom-full mb-1 hidden group-hover:block bg-zinc-800 text-white text-xs rounded px-2 py-1 whitespace-nowrap z-10 pointer-events-none">
        {level === 'error' ? 'Billing project over limit: ' : level === 'warning' ? 'Billing project nearing limit: ' : 'Billing project spend: '}
        <CostDisplay cost={accruedCost} />{limit != null && <> / <CostDisplay cost={limit} /></>}
      </span>
      {level === 'error' && <span className="material-symbols-outlined text-base text-red-600">error</span>}
      {level === 'warning' && <span className="material-symbols-outlined text-base text-yellow-500">warning</span>}
    </span>
  );
}

function StatusFilterLinks({ onFilter, onExclude }: { onFilter: () => void; onExclude: () => void }): JSX.Element {
  return (
    <>
      <button type="button" onClick={onFilter} className="hover:text-sky-600" title="Filter to these jobs">
        <span className="material-symbols-outlined text-sm">filter_alt</span>
      </button>
      <button type="button" onClick={onExclude} className="hover:text-sky-600" title="Filter to everything else">
        <span className="material-symbols-outlined text-sm">filter_alt_off</span>
      </button>
    </>
  );
}

function StatusCountRow({ label, count, onFilter, onExclude }: {
  label: string;
  count: number;
  onFilter: () => void;
  onExclude: () => void;
}): JSX.Element {
  return (
    <tr>
      <td className="py-1 pr-2 text-zinc-500">{label}</td>
      <td className="py-1 text-right">
        <div className="inline-flex items-center gap-1">
          {count}
          {count > 0 && <StatusFilterLinks onFilter={onFilter} onExclude={onExclude} />}
        </div>
      </td>
    </tr>
  );
}

// A filter for jobs in `states`, or (exclude) in every other state. /job-list has no `not in`,
// so an exclusion of several states is an `in` over the rest.
function stateFilter(states: readonly JobState[], exclude: boolean): string {
  if (states.length === 1) {
    return jobListFilterText({ and: [{ field: 'state', op: exclude ? '!=' : '=', value: states[0] }] });
  }
  const value = exclude ? JOB_LIST_STATES.filter((s) => !states.includes(s)) : [...states];
  return jobListFilterText({ and: [{ field: 'state', op: 'in', value }] });
}

const INCOMPLETE_STATES: readonly JobState[] = ['Pending', 'Ready', 'Creating', 'Running'];
const BAD_STATES: readonly JobState[] = ['Failed', 'Error'];

function JobStatusTable({ batch, onSearch }: { batch: Batch; onSearch: (_filter: string) => void }): JSX.Element {
  const incomplete = batch.n_jobs - batch.n_completed;
  const row = (label: string, count: number, states: readonly JobState[]) => (
    <StatusCountRow
      label={label}
      count={count}
      onFilter={() => { onSearch(stateFilter(states, false)); }}
      onExclude={() => { onSearch(stateFilter(states, true)); }}
    />
  );
  return (
    <table className="text-xs w-full">
      <tbody className="divide-y">
        {row('Incomplete (Blocked, Queued or Running)', incomplete, INCOMPLETE_STATES)}
        {row('Succeeded', batch.n_succeeded, ['Success'])}
        {row('Failure or error', batch.n_failed, BAD_STATES)}
        {row('Cancelled', batch.n_cancelled, ['Cancelled'])}
      </tbody>
    </table>
  );
}

// The whole job, retries included: earliest attempt start to latest attempt end. The API only
// returns end_time once the job is finished.
function wallClockMs(job: JobListEntry): number | null {
  return job.start_time != null && job.end_time != null ? job.end_time - job.start_time : null;
}

// A running job's time since its first attempt started, counting up, next to the spinner.
function ElapsedSoFar({ startMs }: { startMs: number }): JSX.Element {
  const now = useNow(1000);
  return (
    <span className="inline-flex items-center gap-1">
      {formatDuration(Math.max(0, now - startMs))}
      <SpinnerIcon className="text-zinc-400" />
    </span>
  );
}

function TotalDurationCell({ job }: { job: JobListEntry }): JSX.Element {
  const total = wallClockMs(job);
  if (total == null && job.state === 'Running' && job.start_time != null) {
    return <td className="hidden lg:table-cell font-light"><ElapsedSoFar startMs={job.start_time} /></td>;
  }
  return <DurationCell ms={total} running={job.state === 'Running'} />;
}

function DurationCell({ ms, running }: { ms: number | null; running: boolean }): JSX.Element {
  return (
    <td className="hidden lg:table-cell font-light">
      {ms != null
        ? formatDuration(ms)
        : running ? <SpinnerIcon className="text-zinc-400" /> : <span className="text-zinc-400">--</span>}
    </td>
  );
}

function JobRow({ basePath, batchId, job }: { basePath: string; batchId: string; job: JobListEntry }): JSX.Element {
  return (
    <tr className="border border-collapse hover:bg-slate-100">
      <td className="font-light pl-4 w-20">
        <a
          href={`${basePath}/batches/${batchId}/jobs/${job.job_id}`}
          className="hover:text-sky-600 hover:underline underline-offset-2"
        >
          {job.job_id}
        </a>
      </td>
      <td className="py-1 block overflow-x-auto">
        <div className="flex flex-col space-x-0 md:space-x-2 md:flex-row md:flex-wrap items-start md:items-center">
          <a
            href={`${basePath}/batches/${batchId}/jobs/${job.job_id}`}
            className={`hover:text-sky-600 hover:underline underline-offset-2 ${job.name ? '' : 'text-zinc-400 italic'}`}
          >
            {job.name ?? 'no name'}
          </a>
          <span className="flex items-center">
            <StateIcon state={job.state} />
          </span>
        </div>
      </td>
      <td className="hidden lg:table-cell font-light">
        {job.exit_code ?? (job.state === 'Running' ? <SpinnerIcon className="text-zinc-400" /> : <span className="text-zinc-400">--</span>)}
      </td>
      <TotalDurationCell job={job} />
      <DurationCell ms={job.latest_attempt_duration} running={job.state === 'Running'} />
      <td className="hidden md:table-cell font-light">
        {job.cost != null ? <CostDisplay cost={job.cost} /> : <span className="text-zinc-400">--</span>}
      </td>
    </tr>
  );
}

type JobsTab = 'list' | 'groups' | 'timing' | 'graph';

const TABS: readonly (readonly [JobsTab, string])[] = [
  ['list', 'Jobs'], ['groups', 'Job groups'], ['timing', 'Timing'], ['graph', 'Graph'],
];

function TabBar({ tab, onChange }: { tab: JobsTab; onChange: (_t: JobsTab) => void }): JSX.Element {
  return (
    <div role="tablist" className="flex gap-4 mb-4 border-b border-zinc-200 text-sm">
      {TABS.map(([t, label]) => (
        <button
          key={t}
          type="button"
          role="tab"
          aria-selected={tab === t}
          onClick={() => { onChange(t); }}
          className={`pb-1.5 -mb-px border-b-2 cursor-pointer ${
            tab === t ? 'border-sky-600 text-sky-700 font-medium' : 'border-transparent text-zinc-500 hover:text-zinc-700'
          }`}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

function ScanFooter({ progress, onStop }: { progress: ScanProgress; onStop: () => void }): JSX.Element {
  const { found, searched, total, stopped, direction } = progress;
  const summary = `${searched.toLocaleString()} of ${total.toLocaleString()} job IDs · ${found.toLocaleString()} found`;
  return (
    <div className="py-4 flex flex-col items-center gap-2 text-sm text-zinc-500">
      <div className="w-full max-w-md h-1.5 bg-slate-200 rounded overflow-hidden">
        <div
          className={`h-full rounded transition-[width] ${stopped ? 'bg-zinc-400' : 'bg-sky-600'}`}
          style={{ width: `${total > 0 ? (100 * searched) / total : 0}%` }}
        />
      </div>
      {stopped ? (
        <span>
          Stopped after searching {summary}. {direction === 'forward' ? 'Next' : 'Previous'} page continues the search.
        </span>
      ) : (
        <div className="flex items-center gap-2">
          <SpinnerIcon className="text-sky-600" />
          <span>Searched {summary}</span>
          <button type="button" onClick={onStop} className="px-2 py-0.5 bg-slate-200 rounded hover:bg-slate-300">
            Stop
          </button>
        </div>
      )}
    </div>
  );
}

export function BatchDetailsPage({ basePath, batchId }: Props): JSX.Element {
  const [tab, setTab] = useState<JobsTab>('list');
  const {
    api,
    batch,
    pollInterval,
    jobs,
    billingProjectInfo,
    error,
    loading,
    autoRefresh,
    setAutoRefresh,
    countdownKey,
    refreshIntervalMs,
    batchRefreshing,
    jobsLoading,
    jobsError,
    totalJobs,
    filterSyntax,
    filter,
    hasPreviousPage,
    hasNextPage,
    ranOffEnd,
    scanProgress,
    stopScan,
    pageRefreshPaused,
    rescanning,
    rescan,
    setSearch,
    goToNextPage,
    goToPreviousPage,
    cancelBatch,
    deleteBatch,
  } = useBatchDetails(basePath, batchId, tab === 'list');
  const queryClient = useQueryClient();

  const [actionError, setActionError] = useState<string | null>(null);
  const [queryDirty, setQueryDirty] = useState(false);
  const [deleted, setDeleted] = useState(false);
  const [confirming, setConfirming] = useState<BatchAction | null>(null);
  // A tab is mounted the first time it's opened and kept, so it keeps its state (search, expanded
  // groups) when hidden; hidden tabs don't poll.
  const [opened, setOpened] = useState<ReadonlySet<JobsTab>>(() => new Set(['list']));
  const openTab = (t: JobsTab) => {
    // Hidden tabs don't poll, so a tab coming back into view fetches now rather than at its next poll.
    if (t !== tab) {
      // A group's own jobs are job-list queries too.
      const prefixes = t === 'list'
        ? [batchQueryKeys.jobListPrefix(batchId)]
        : t === 'timing'
          ? [batchQueryKeys.jobListBlockPrefix(batchId)]
          : t === 'graph'
            // The group tree is built from the groupChildren cache, so that needs invalidating too.
            ? [batchQueryKeys.jobListBlockPrefix(batchId), batchQueryKeys.groupChildrenPrefix(batchId), batchQueryKeys.groupTree(batchId)]
            : [batchQueryKeys.groupChildrenPrefix(batchId), batchQueryKeys.jobListPrefix(batchId)];
      for (const queryKey of prefixes) void queryClient.invalidateQueries({ queryKey });
    }
    setTab(t);
    setOpened((prev) => (prev.has(t) ? prev : new Set(prev).add(t)));
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center mt-24">
        <span className="text-5xl font-light text-sky-600">Loading…</span>
      </div>
    );
  }

  if (deleted) {
    return (
      <div className="flex flex-col items-center justify-center mt-24 gap-4">
        <span className="text-xl font-light">Batch {batchId} deleted</span>
        <a href={`${basePath}/batches`} className="text-sky-600 hover:underline">
          Back to batches
        </a>
      </div>
    );
  }

  if (!batch) {
    return (
      <div className="mt-8 text-red-600">
        Error loading batch: {error ?? 'unknown error'}
      </div>
    );
  }

  const handleCancel = async () => {
    setActionError(null);
    await cancelBatch().catch((e: unknown) => { setActionError(String(e)); });
  };

  const handleDelete = async () => {
    setActionError(null);
    await deleteBatch()
      .then(() => { setDeleted(true); })
      .catch((e: unknown) => { setActionError(String(e)); });
  };

  return (
    <div className="pb-8">
      {/* Breadcrumb */}
      <nav className="flex items-center gap-2 text-xl font-light text-zinc-500 flex-wrap">
        <a href={`${basePath}/batches`} className="hover:text-sky-600">Batches</a>
        <span className="text-zinc-300">›</span>
        <span className="text-zinc-800">
          Batch {batchId}{batch.attributes?.name ? <span className="text-zinc-400"> ({batch.attributes.name})</span> : null}
        </span>
      </nav>
      <div className="flex flex-wrap justify-around pt-6 gap-y-4">
        <div className="drop-shadow-sm w-full md:basis-2/3 lg:basis-1/3">
          <ul className="border border-collapse divide-y bg-slate-50 rounded">
            <li className="p-4">
              <div className="flex w-full justify-between items-center">
                <div className="text-xl font-light">Batch {batch.id}</div>
                <span className="flex items-center">
                  <BatchStateIcon state={batch.state} nJobs={batch.n_jobs} nCompleted={batch.n_completed} />
                </span>
              </div>
              {!batch.complete && (
                <div className="mt-2">
                  <AutoRefreshBar
                    autoRefresh={autoRefresh}
                    onToggle={setAutoRefresh}
                    countdownKey={countdownKey}
                    refreshing={batchRefreshing}
                    intervalMs={refreshIntervalMs}
                  />
                </div>
              )}
              <div className="flex justify-between items-center mt-2">
                <div>
                  <div className="font-light text-zinc-500">Submitted by {batch.user}</div>
                  <div className="font-light text-zinc-500 flex items-center gap-1">
                    Billed to{' '}
                    {billingProjectInfo ? (
                      <BillingProjectBadge
                        billingProject={batch.billing_project}
                        accruedCost={billingProjectInfo.accrued_cost}
                        limit={billingProjectInfo.limit}
                      />
                    ) : (
                      batch.billing_project
                    )}
                  </div>
                </div>
                {!batch.complete && batch.state !== 'cancelled' && (
                  <button
                    type="button"
                    onClick={() => { setConfirming('cancel'); }}
                    className="px-3 py-1 bg-red-600 text-white rounded text-sm hover:bg-red-700"
                  >
                    Cancel
                  </button>
                )}
                {batch.complete && (
                  <button
                    type="button"
                    onClick={() => { setConfirming('delete'); }}
                    className="px-3 py-1 bg-red-600 text-white rounded text-sm hover:bg-red-700"
                  >
                    Delete
                  </button>
                )}
              </div>
              {actionError && <div className="mt-2 text-sm text-red-600">{actionError}</div>}
              {confirming && (
                <BatchActionDialog
                  action={confirming}
                  batch={batch}
                  onConfirm={confirming === 'cancel' ? handleCancel : handleDelete}
                  onClose={() => { setConfirming(null); }}
                />
              )}
            </li>

            <CollapsibleItem title="Jobs" summary={batch.n_jobs} startOpen>
              <JobStatusTable batch={batch} onSearch={(f) => { setSearch(f); openTab('list'); }} />
            </CollapsibleItem>

            {batch.attributes && Object.keys(batch.attributes).length > 0 && (
              <CollapsibleItem title="Attributes">
                <table className="text-xs w-full">
                  <tbody className="divide-y">
                    {Object.entries(batch.attributes).map(([k, v]) => (
                      <tr key={k}>
                        <td className="py-1 pr-2 text-zinc-500">{k}</td>
                        <td className="py-1 text-right">{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CollapsibleItem>
            )}

            <CollapsibleItem title="Duration" summary={batch.duration ?? ''}>
              <table className="text-xs w-full">
                <tbody className="divide-y">
                  <tr><td className="py-1 pr-2 text-zinc-500">Created</td><td className="py-1 text-right">{formatTimestamp(batch.time_created)}</td></tr>
                  <tr><td className="py-1 pr-2 text-zinc-500">Completed</td><td className="py-1 text-right">{formatTimestamp(batch.time_completed)}</td></tr>
                </tbody>
              </table>
            </CollapsibleItem>

            <CollapsibleItem title="Cost" summary={<CostDisplay cost={batch.cost} />}>
              {batch.cost_breakdown && (
                <table className="text-xs w-full">
                  <tbody className="divide-y">
                    {[...batch.cost_breakdown].sort((a, b) => a.resource.localeCompare(b.resource)).map(({ resource, cost }) => (
                      <tr key={resource}>
                        <td className="py-1 pr-2 text-zinc-500">{resource}</td>
                        <td className="py-1 text-right"><CostDisplay cost={cost} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </CollapsibleItem>
          </ul>
        </div>

        <div className="flex flex-col w-full lg:basis-3/5">
          <TabBar tab={tab} onChange={openTab} />
          {opened.has('groups') && (
            <div hidden={tab !== 'groups'}>
              <JobGroupTree
                api={api}
                basePath={basePath}
                batchId={batchId}
                root={rootJobGroup(batch)}
                refetchInterval={tab === 'groups' ? pollInterval : false}
              />
            </div>
          )}
          {opened.has('timing') && (
            <div hidden={tab !== 'timing'}>
              <BatchTimingPanel api={api} basePath={basePath} batch={batch} live={tab === 'timing' && pollInterval !== false} />
            </div>
          )}
          {opened.has('graph') && (
            <div hidden={tab !== 'graph'}>
              <BatchGraphPanel api={api} basePath={basePath} batch={batch} live={tab === 'graph' && pollInterval !== false} />
            </div>
          )}
          <div className={tab === 'list' ? 'flex flex-col' : 'hidden'}>
            <QueryBuilder fields={jobListQueryFields} syntax={filterSyntax} q={filter} onSearch={setSearch} onDirtyChange={setQueryDirty} />

            {ranOffEnd && !jobsLoading && jobs != null && jobs.length > 0 && (
              <div className="mt-4 px-4 py-2 flex items-center gap-2 bg-slate-100 rounded text-sm text-zinc-600">
                <svg className="h-4 w-4 flex-shrink-0 text-sky-600" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                  <circle cx="12" cy="12" r="9" />
                  <path strokeLinecap="round" d="M12 11v5M12 8h.01" />
                </svg>
                <span>
                  No matches {ranOffEnd} job ID {(ranOffEnd === 'after' ? jobs[jobs.length - 1] : jobs[0]).job_id.toLocaleString()}.
                </span>
              </div>
            )}
            {jobsError && jobs == null ? (
              <div className="mt-4 text-red-600">Error loading jobs: {jobsError}</div>
            ) : (
              <div className={`relative flex flex-col mt-4 transition-opacity ${jobsLoading || queryDirty ? 'opacity-50' : ''}`}>
                {jobsLoading && (
                  <div className="absolute inset-0 flex items-center justify-center z-10 pointer-events-none">
                    <SpinnerIcon className="h-8 w-8 text-sky-600" />
                  </div>
                )}
                <table className="table-auto w-full" id="batch">
                  <thead>
                    <tr>
                      <th rowSpan={2} className="h-12 bg-slate-200 font-light text-md text-left px-4 rounded-tl">ID</th>
                      <th rowSpan={2} className="h-12 bg-slate-200 font-light text-md text-left rounded-tr md:rounded-tr-none">Name</th>
                      <th rowSpan={2} className="h-12 bg-slate-200 font-light text-md text-left hidden lg:table-cell">Exit Code</th>
                      <th colSpan={2} className="pt-2 bg-slate-200 font-light text-md text-left hidden lg:table-cell">Duration</th>
                      <th rowSpan={2} className="h-12 bg-slate-200 font-light text-md text-left hidden md:table-cell rounded-tr">Cost</th>
                    </tr>
                    <tr>
                      <th
                        className="pb-2 pr-4 bg-slate-200 font-light text-xs text-zinc-500 text-left hidden lg:table-cell"
                        title="Wall-clock time of the whole job, including retries"
                      >
                        Total
                      </th>
                      <th
                        className="pb-2 pr-4 bg-slate-200 font-light text-xs text-zinc-500 text-left hidden lg:table-cell"
                        title="Run time of the latest attempt"
                      >
                        Last attempt
                      </th>
                    </tr>
                  </thead>
                  <tbody className="border border-collapse border-slate-50">
                    {(jobs ?? []).map((job) => <JobRow key={job.job_id} basePath={basePath} batchId={batchId} job={job} />)}
                  </tbody>
                </table>
              </div>
            )}

            {jobsError && jobs != null && (
              <div className="pt-4 text-center text-sm text-red-600">Error loading more jobs: {jobsError}</div>
            )}
            {jobs != null && !jobsLoading && (scanProgress ? (
              <ScanFooter progress={scanProgress} onStop={stopScan} />
            ) : jobs.length === 0 && (
              <div className="py-4 text-center text-sm text-zinc-500">No jobs on this page.</div>
            ))}
            {pageRefreshPaused != null && (
              <div className="pt-2 flex items-center justify-center gap-2 text-sm text-zinc-500">
                <span>
                  {pageRefreshPaused === 'stopped'
                    ? "This page's search was stopped, so it isn't refreshed automatically."
                    : "This page took several searches to fill, so it isn't refreshed automatically."}
                </span>
                <button
                  type="button"
                  onClick={rescan}
                  disabled={rescanning}
                  className="px-2 py-0.5 bg-slate-200 rounded hover:bg-slate-300 disabled:opacity-50"
                >
                  {rescanning ? 'Refreshing…' : 'Refresh'}
                </button>
              </div>
            )}

            <div className="pt-2 flex w-full justify-end items-center gap-2">
              {totalJobs != null && (
                <span className="mr-auto text-sm text-zinc-500">
                  {totalJobs.toLocaleString()} {filter ? 'matching ' : ''}{totalJobs === 1 ? 'job' : 'jobs'}
                </span>
              )}
              {hasPreviousPage && (
                <button
                  type="button"
                  onClick={goToPreviousPage}
                  disabled={jobsLoading || (scanProgress != null && !scanProgress.stopped)}
                  className="px-3 py-1 bg-slate-200 rounded text-sm hover:bg-slate-300 disabled:opacity-50"
                >
                  Previous page
                </button>
              )}
              {hasNextPage && (
                <button
                  type="button"
                  onClick={goToNextPage}
                  disabled={jobsLoading || (scanProgress != null && !scanProgress.stopped)}
                  className="px-3 py-1 bg-slate-200 rounded text-sm hover:bg-slate-300 disabled:opacity-50"
                >
                  Next page
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
