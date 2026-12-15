import { useQuery, useQueryClient } from '@tanstack/react-query';
import type { QueryClient } from '@tanstack/react-query';
import { batchQueryKeys, ROOT_JOB_GROUP_ID } from '../../shared/batchApi';
import type { Batch, HailApi, JobGroup } from '../../shared/batchApi';
import { createLimiter } from '../../shared/useAllJobs';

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

export interface GroupTreeEntry {
  group: JobGroup;
  parentId: number;
}

// Stop walking past this many groups; deeper ones are left out of the tree.
export const MAX_TREE_GROUPS = 1000;
const MAX_TREE_REQUESTS_IN_FLIGHT = 6;

// Every group under the root, breadth first, each with its parent. Each group's children come
// from (and land in) the same cache entries the group tree uses.
export async function fetchJobGroupTree(
  queryClient: QueryClient, api: HailApi, batchId: number | string,
): Promise<{ groups: GroupTreeEntry[]; truncated: boolean }> {
  const limit = createLimiter(MAX_TREE_REQUESTS_IN_FLIGHT);
  const groups: GroupTreeEntry[] = [];
  let found = 0;
  let truncated = false;
  let frontier = [ROOT_JOB_GROUP_ID];
  while (frontier.length > 0 && !truncated) {
    // The budget is checked as each request starts, not once a level is done: a level can be
    // hundreds of groups wide.
    const levels = await Promise.all(frontier.map((id) => limit(async () => {
      if (found > MAX_TREE_GROUPS) return null;
      const children = await queryClient.fetchQuery(jobGroupChildrenQuery(api, batchId, id));
      found += children.groups.length;
      return { parentId: id, children };
    })));
    const next: number[] = [];
    for (const level of levels) {
      if (level == null) {
        truncated = true;
        continue;
      }
      const { parentId, children } = level;
      truncated ||= children.truncated;
      for (const group of children.groups) {
        groups.push({ group, parentId });
        next.push(group.job_group_id);
      }
    }
    if (groups.length > MAX_TREE_GROUPS) truncated = true;
    frontier = next;
  }
  return { groups, truncated };
}

export function useJobGroupTree(
  api: HailApi,
  batchId: number | string,
  { enabled = true, refetchInterval = false }: { enabled?: boolean; refetchInterval?: number | false } = {},
) {
  const queryClient = useQueryClient();
  return useQuery({
    queryKey: batchQueryKeys.groupTree(batchId),
    queryFn: () => fetchJobGroupTree(queryClient, api, batchId),
    enabled,
    refetchInterval,
  });
}
