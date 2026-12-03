import { useEffect, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import type { Query, QueryClient } from '@tanstack/react-query';
import { batchQueryKeys, TERMINAL_JOB_STATES } from './batchApi';
import type { Block } from './useAllJobs';

// A block whose jobs had all finished can't have changed since.
function isFinishedBlock(query: Query): boolean {
  const data = query.state.data as Partial<Block> | undefined;
  return typeof data?.stableBelow === 'number' && (data.jobs ?? []).every((j) => TERMINAL_JOB_STATES.includes(j.state));
}

// Job queries stop polling once their batch is complete, but each one's last poll can predate the
// final job states, so they're fetched once more. That includes table pages that took several scan
// windows to fill: re-running their scan once is the only way their rows catch up.
export function refreshJobsAfterCompletion(queryClient: QueryClient, batchId: number | string): Promise<void> {
  return Promise.all([
    queryClient.invalidateQueries({
      queryKey: batchQueryKeys.jobListPrefix(batchId),
    }),
    queryClient.invalidateQueries({
      queryKey: batchQueryKeys.jobListBlockPrefix(batchId),
      predicate: (query) => !isFinishedBlock(query),
    }),
    // Group states and counts.
    queryClient.invalidateQueries({ queryKey: batchQueryKeys.groupChildrenPrefix(batchId) }),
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
