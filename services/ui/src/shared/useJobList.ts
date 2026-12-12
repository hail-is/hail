import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { batchQueryKeys } from './batchApi';
import type { HailApi, JobListFilter, JobListParams } from './batchApi';

interface PollOptions {
  enabled?: boolean;
  refetchInterval?: number | false;
}

// One page of /job-list. The previous page stays on screen while the next one loads, and a
// response only ever lands in the cache entry for its own params, so a slow response for an
// earlier page or filter can't replace the current one.
export function useJobListPage(
  api: HailApi,
  batchId: number | string,
  params: JobListParams,
  { enabled = true, refetchInterval = false }: PollOptions = {},
) {
  return useQuery({
    queryKey: batchQueryKeys.jobList(batchId, params),
    queryFn: ({ signal }) => api.getJobList(batchId, params, signal),
    placeholderData: keepPreviousData,
    enabled,
    refetchInterval,
  });
}

// The number of jobs matching a group and filter (metadata only, no scan). Null when the server
// can't count it cheaply.
export function useJobListCount(
  api: HailApi,
  batchId: number | string,
  scope: { jobGroupIds?: number[]; recursive: boolean; filter?: JobListFilter | null },
  { enabled = true, refetchInterval = false }: PollOptions = {},
) {
  const params: JobListParams = { ...scope, limit: 0, include: ['total_jobs'] };
  return useQuery({
    queryKey: batchQueryKeys.jobList(batchId, params),
    queryFn: ({ signal }) => api.getJobList(batchId, params, signal),
    select: (resp) => resp.pagination.total_jobs,
    enabled,
    refetchInterval,
  });
}
