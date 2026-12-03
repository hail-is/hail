import type { Batch, HailApi, JobListInclude } from '../../shared/batchApi';
import { SpinnerIcon } from '../../shared/SpinnerIcon';
import { CHART_POLL_INTERVAL_MS, useChartJobs } from '../hooks/useChartJobs';
import { useJobGroupTree } from '../hooks/useJobGroups';
import { errorMessage } from './BatchTimingPanel';
import { JobGraphView } from './JobGraphView';

// The browser lays out and draws every node, without virtualizing, so the graph is kept small.
export const GRAPH_MAX_JOBS = 300;
const GRAPH_INCLUDE: JobListInclude[] = ['parent_ids'];

// Loads every job and the group tree once mounted; polls while `live`.
export function BatchGraphPanel({ api, basePath, batch, live }: {
  api: HailApi;
  basePath: string;
  batch: Batch;
  live: boolean;
}): JSX.Element {
  const { jobs, tooLarge, error } = useChartJobs(api, batch, GRAPH_INCLUDE, GRAPH_MAX_JOBS, { enabled: true, live });
  const tree = useJobGroupTree(api, batch.id, {
    enabled: !tooLarge,
    refetchInterval: live ? CHART_POLL_INTERVAL_MS : false,
  });

  if (tooLarge) {
    return (
      <p className="text-sm text-zinc-500">
        The job graph is only shown for batches of up to {GRAPH_MAX_JOBS.toLocaleString()} jobs.
      </p>
    );
  }
  const loadError = error ?? tree.error;
  if (jobs == null || tree.data == null) {
    return loadError != null ? (
      <p className="text-sm text-red-600">Error loading the job graph: {errorMessage(loadError)}</p>
    ) : (
      <div className="flex items-center gap-2 text-sm text-zinc-500"><SpinnerIcon className="text-sky-600" /> Loading job graph&hellip;</div>
    );
  }
  return (
    <>
      {loadError != null && (
        <p className="mb-2 text-xs text-red-600">Couldn&apos;t refresh the job graph, showing the last loaded data: {errorMessage(loadError)}</p>
      )}
      {tree.data.truncated && (
        <p className="mb-2 text-xs text-zinc-500">This batch has too many job groups to list them all; jobs in the rest are drawn under the batch.</p>
      )}
      <JobGraphView
        jobs={jobs}
        groupTree={tree.data.groups}
        rootName={batch.attributes?.name ?? `Batch ${batch.id}`}
        basePath={basePath}
        batchId={batch.id}
      />
    </>
  );
}
