import type { Batch, HailApi, JobListInclude } from '../../shared/batchApi';
import { SpinnerIcon } from '../../shared/SpinnerIcon';
import { useChartJobs } from '../hooks/useChartJobs';
import { JobTimingChart } from './JobTimingChart';

// One bar per job stops being readable well before the fetch gets expensive.
export const TIMING_MAX_JOBS = 1000;
// The job's end_time bounds a finished job's last attempt when the attempt has none.
const TIMING_INCLUDE: JobListInclude[] = ['end_time', 'attempts', 'attempts.cost_per_hour'];

export function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

// Loads every job once mounted; polls while `live`.
export function BatchTimingPanel({ api, basePath, batch, live }: {
  api: HailApi;
  basePath: string;
  batch: Batch;
  live: boolean;
}): JSX.Element {
  const { jobs, tooLarge, error } = useChartJobs(api, batch, TIMING_INCLUDE, TIMING_MAX_JOBS, { enabled: true, live });
  if (tooLarge) {
    return (
      <p className="text-sm text-zinc-500">
        The timing chart is only shown for batches of up to {TIMING_MAX_JOBS.toLocaleString()} jobs.
      </p>
    );
  }
  if (jobs == null) {
    return error != null ? (
      <p className="text-sm text-red-600">Error loading job timing: {errorMessage(error)}</p>
    ) : (
      <div className="flex items-center gap-2 text-sm text-zinc-500"><SpinnerIcon className="text-sky-600" /> Loading job timing&hellip;</div>
    );
  }
  return (
    <>
      {error != null && (
        <p className="mb-2 text-xs text-red-600">Couldn&apos;t refresh job timing, showing the last loaded data: {errorMessage(error)}</p>
      )}
      <JobTimingChart jobs={jobs} basePath={basePath} batchId={batch.id} />
    </>
  );
}
