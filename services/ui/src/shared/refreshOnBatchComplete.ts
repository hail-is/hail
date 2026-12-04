import { useEffect, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import type { InfiniteData, Query, QueryClient } from '@tanstack/react-query';
import { batchQueryKeys, TERMINAL_JOB_STATES } from './batchApi';
import type { Block } from './useAllJobs';

// A block whose jobs had all finished can't have changed since.
function isFinishedBlock(query: Query): boolean {
  const data = query.state.data as Partial<Block> | undefined;
  return typeof data?.stableBelow === 'number' && (data.jobs ?? []).every((j) => TERMINAL_JOB_STATES.includes(j.state));
}

// A table page that took several scan windows to fill isn't polled either, and refetching it would
// re-run the whole scan; it has its own Refresh button.
function isMultiWindowPage(query: Query): boolean {
  const data = query.state.data as Partial<InfiniteData<unknown>> | undefined;
  return (data?.pages?.length ?? 0) > 1;
}

// Job queries stop polling once their batch is complete, but each one's last poll can predate the
// final job states, so they're fetched once more.
export function refreshJobsAfterCompletion(queryClient: QueryClient, batchId: number | string): Promise<void> {
  return Promise.all([
    queryClient.invalidateQueries({
      queryKey: batchQueryKeys.jobListPrefix(batchId),
      predicate: (query) => !isMultiWindowPage(query),
    }),
    queryClient.invalidateQueries({
      queryKey: batchQueryKeys.jobListBlockPrefix(batchId),
      predicate: (query) => !isFinishedBlock(query),
    }),
    // Group states and counts.
    queryClient.invalidateQueries({ queryKey: batchQueryKeys.groupChildrenPrefix(batchId) }),
    queryClient.invalidateQueries({ queryKey: batchQueryKeys.groupTree(batchId) }),
  ]).then(() => undefined);
}

// Only when this page saw the batch complete: one that was already complete when loaded has
// nothing to catch up on.
export function useRefreshOnBatchComplete(batchId: number | string | undefined, complete: boolean | undefined): void {
  const queryClient = useQueryClient();
  const wasComplete = useRef(complete);
  useEffect(() => {
    if (batchId !== undefined && wasComplete.current === false && complete === true) {
      void refreshJobsAfterCompletion(queryClient, batchId);
    }
    wasComplete.current = complete;
  }, [queryClient, batchId, complete]);
}
