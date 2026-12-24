import { useQuery } from '@tanstack/react-query';
import { batchQueryKeys, ROOT_JOB_GROUP_ID } from '../../shared/batchApi';
import type { Batch, HailApi, JobGroup } from '../../shared/batchApi';

// A group with more sub-groups than this shows only the first ones (the API pages 50 at a time).
export const MAX_CHILD_GROUPS = 1000;

export interface JobGroupChildren {
  groups: JobGroup[];
  truncated: boolean;
}

export async function fetchJobGroupChildren(
  api: HailApi, batchId: number | string, jobGroupId: number, signal?: AbortSignal,
): Promise<JobGroupChildren> {
  const groups: JobGroup[] = [];
  let last: number | undefined;
  for (;;) {
    const page = await api.getJobGroupChildren(batchId, jobGroupId, last, signal);
    groups.push(...page.job_groups);
    last = page.last_job_group_id;
    if (last == null) return { groups, truncated: false };
    if (groups.length >= MAX_CHILD_GROUPS) return { groups: groups.slice(0, MAX_CHILD_GROUPS), truncated: true };
  }
}

// Shared so other views walking the group tree (e.g. a job graph) fill the same cache entries.
export function jobGroupChildrenQuery(api: HailApi, batchId: number | string, jobGroupId: number) {
  return {
    queryKey: batchQueryKeys.groupChildren(batchId, jobGroupId),
    queryFn: ({ signal }: { signal: AbortSignal }) => fetchJobGroupChildren(api, batchId, jobGroupId, signal),
  };
}

export function useJobGroupChildren(
  api: HailApi,
  batchId: number | string,
  jobGroupId: number,
  { enabled = true, refetchInterval = false }: { enabled?: boolean; refetchInterval?: number | false } = {},
) {
  return useQuery({ ...jobGroupChildrenQuery(api, batchId, jobGroupId), enabled, refetchInterval });
}

// The root group's counts are the batch's own, so it needs no request.
export function rootJobGroup(batch: Batch): JobGroup {
  return {
    job_group_id: ROOT_JOB_GROUP_ID,
    state: batch.state === 'open' ? 'running' : batch.state,
    complete: batch.complete,
    n_jobs: batch.n_jobs,
    n_completed: batch.n_completed,
    n_succeeded: batch.n_succeeded,
    n_failed: batch.n_failed,
    n_cancelled: batch.n_cancelled,
    cost: batch.cost,
    attributes: batch.attributes,
  };
}
