import type { Batch, HailApi, JobListInclude } from '../../shared/batchApi';
import { useAllJobs } from '../../shared/useAllJobs';
import type { AllJobsResult } from '../../shared/useAllJobs';

// Unfinished blocks re-poll this often; finished ones stop.
export const CHART_POLL_INTERVAL_MS = 60_000;

// Every job in the batch, for a chart that draws them all, as long as there are at most `maxJobs`.
// Larger batches fetch nothing and report `tooLarge`: both the committed job count and the
// range of job ids (which also counts jobs in updates not yet committed) must be within the cap.
export function useChartJobs(
  api: HailApi,
  batch: Batch,
  include: JobListInclude[],
  maxJobs: number,
  { enabled, live }: { enabled: boolean; live: boolean },
): AllJobsResult {
  const overCount = batch.n_jobs > maxJobs;
  const result = useAllJobs(api, batch.id, { jobGroupIds: [0], recursive: true, include }, {
    enabled: enabled && !overCount,
    refetchInterval: live ? CHART_POLL_INTERVAL_MS : false,
    maxRangeWidth: maxJobs,
  });
  return overCount ? { ...result, jobs: null, tooLarge: true } : result;
}
