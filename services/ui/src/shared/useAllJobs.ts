import { useRef, useState } from 'react';
import { useQueries, useQuery } from '@tanstack/react-query';
import { batchQueryKeys, TERMINAL_JOB_STATES } from './batchApi';
import type { HailApi, JobListEntry, JobListParams, ScanRange } from './batchApi';

// Blocks are aligned to absolute multiples of this many job ids (not to scan_range.min), so a
// change in the range doesn't shift every block and lose its cache entry.
export const BLOCK_SIZE = 1000;
const MAX_BLOCKS_IN_FLIGHT = 6;

// No `filter`: a block only stops polling once every job it could contain was returned and is
// finished. With a filter, a job outside the results could start matching later.
export type AllJobsParams = Pick<JobListParams, 'jobGroupIds' | 'recursive' | 'include'>;

export function blockStarts(range: ScanRange): number[] {
  if (range.min == null || range.max == null) return [];
  const first = Math.floor((range.min - 1) / BLOCK_SIZE);
  const last = Math.floor((range.max - 1) / BLOCK_SIZE);
  return Array.from({ length: last - first + 1 }, (_, i) => (first + i) * BLOCK_SIZE + 1);
}

export function blockEnd(start: number): number {
  return start + BLOCK_SIZE - 1;
}

export interface Block {
  jobs: JobListEntry[];
  // stable_below_job_id as of the block's first request: only ids below it are sure to be all
  // there in `jobs`.
  stableBelow: number;
}

// Every job in the block [start, start + BLOCK_SIZE - 1]. A block only continues inside itself
// when the parent-edge budget cut the page short; the continuation keeps the block's end, or it
// would spill into the next block.
export async function fetchBlock(
  api: HailApi, batchId: number | string, params: AllJobsParams, start: number, signal?: AbortSignal,
): Promise<Block> {
  const end = blockEnd(start);
  const jobs: JobListEntry[] = [];
  let stableBelow: number | null = null;
  let from: number | null = start;
  do {
    const resp = await api.getJobList(batchId, {
      ...params, scanStartJobId: from, scanDirection: 'forward', limit: BLOCK_SIZE, maxScanSize: end - from + 1,
    }, signal);
    jobs.push(...resp.jobs);
    stableBelow ??= resp.pagination.scan_range.stable_below_job_id;
    const next = resp.pagination.next_page;
    from = next != null && next.scan_start_job_id <= end ? next.scan_start_job_id : null;
  } while (from != null);
  return { jobs, stableBelow };
}

// A block stops polling once nothing in it can change: no update could still add jobs to it when
// it was fetched (it was below that response's stable_below_job_id; the range query's watermark is
// from a different moment), and every job in it has finished. The block holding scan_range.max
// never stops, so later updates that raise max are still noticed.
export function isBlockFrozen(start: number, block: Block, range: ScanRange): boolean {
  const end = blockEnd(start);
  if (range.max != null && start <= range.max && range.max <= end) return false;
  if (end >= block.stableBelow) return false;
  return block.jobs.every((j) => TERMINAL_JOB_STATES.includes(j.state));
}

type Limiter = <T>(_fn: () => Promise<T>) => Promise<T>;

// At most `max` calls running at once; the rest wait their turn. A finishing call hands its slot
// straight to the next waiter, so a new caller can't slip in between and exceed the limit.
export function createLimiter(max: number): Limiter {
  let active = 0;
  const waiting: (() => void)[] = [];
  return async <T>(fn: () => Promise<T>): Promise<T> => {
    if (active >= max) await new Promise<void>((resolve) => { waiting.push(resolve); });
    else active += 1;
    try {
      return await fn();
    } finally {
      const next = waiting.shift();
      if (next) next(); else active -= 1;
    }
  };
}

// How many job ids the range spans, which bounds how many jobs it can hold.
export function rangeWidth(range: ScanRange): number {
  return range.min == null || range.max == null ? 0 : range.max - range.min + 1;
}

export interface AllJobsResult {
  // In job id order. Null until every block has loaded once; after that, a new block (the batch
  // grew) shows the previous complete list until it arrives.
  jobs: JobListEntry[] | null;
  // The range spans more than `maxRangeWidth` ids, so no blocks were fetched.
  tooLarge: boolean;
  error: unknown;
  isFetching: boolean;
  dataUpdatedAt: number;
}

// Every job in a batch or group, fetched in parallel fixed-size blocks.
export function useAllJobs(
  api: HailApi,
  batchId: number | string,
  params: AllJobsParams,
  { enabled = true, refetchInterval = false, maxRangeWidth = Infinity }:
    { enabled?: boolean; refetchInterval?: number | false; maxRangeWidth?: number } = {},
): AllJobsResult {
  const [limit] = useState(() => createLimiter(MAX_BLOCKS_IN_FLIGHT));
  const lastComplete = useRef<{ identity: string; jobs: JobListEntry[] } | null>(null);
  const identity = JSON.stringify([String(batchId), params]);

  // limit=0 is metadata only: just the scan range, no scan. Polled so the block list follows the
  // batch as updates add jobs.
  const rangeQuery = useQuery({
    queryKey: batchQueryKeys.jobListBlock(batchId, params, 'range'),
    queryFn: ({ signal }) => api.getJobList(batchId, { ...params, limit: 0 }, signal),
    select: (resp) => resp.pagination.scan_range,
    enabled,
    refetchInterval,
  });
  const range = rangeQuery.data;
  const tooLarge = range != null && rangeWidth(range) > maxRangeWidth;
  const starts = range && !tooLarge ? blockStarts(range) : [];

  const blocks = useQueries({
    queries: starts.map((start) => ({
      queryKey: batchQueryKeys.jobListBlock(batchId, params, start),
      queryFn: ({ signal }: { signal: AbortSignal }) => limit(() => fetchBlock(api, batchId, params, start, signal)),
      enabled,
      refetchInterval: (query: { state: { data?: Block } }) => {
        const block = query.state.data;
        return range && block && isBlockFrozen(start, block, range) ? false : refetchInterval;
      },
    })),
  });

  if (range && !tooLarge && blocks.every((b) => b.data)) {
    lastComplete.current = { identity, jobs: blocks.flatMap((b) => b.data?.jobs ?? []) };
  }

  return {
    jobs: !tooLarge && lastComplete.current?.identity === identity ? lastComplete.current.jobs : null,
    tooLarge,
    error: rangeQuery.error ?? blocks.find((b) => b.error)?.error ?? null,
    isFetching: rangeQuery.isFetching || blocks.some((b) => b.isFetching),
    dataUpdatedAt: Math.max(rangeQuery.dataUpdatedAt, ...blocks.map((b) => b.dataUpdatedAt)),
  };
}
