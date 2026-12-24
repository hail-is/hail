import { useEffect, useState } from 'react';
import { hashKey, keepPreviousData, useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query';
import type { InfiniteData } from '@tanstack/react-query';
import { batchQueryKeys } from './batchApi';
import type {
  HailApi, JobListEntry, JobListFilter, JobListPageLink, JobListPagination, JobListParams, JobListResponse, ScanDirection,
} from './batchApi';

interface PollOptions {
  enabled?: boolean;
  refetchInterval?: number | false;
}

// Job ids per request while filling a page. A sparse `text contains` filter on a 275k-job batch
// took ~0.4–1 s per 20,000-id window (vs ~0.7–1.6 s at the 50,000 cap), so rows appear and Stop
// responds within about a second.
export const SCAN_CHUNK_SIZE = 20_000;

interface ChunkParam {
  scan_start_job_id?: number;
  scan_direction?: ScanDirection;
  limit: number;
}

function linkInDirection(pagination: JobListPagination, direction: ScanDirection): JobListPageLink | null {
  return direction === 'forward' ? pagination.next_page : pagination.previous_page;
}

function countJobs(chunks: JobListResponse[]): number {
  return chunks.reduce((n, c) => n + c.jobs.length, 0);
}

// How far a page that's still filling (or was stopped) has got, in job ids: from the page's start
// to the end of the batch in its direction. The scan often stops sooner, once the page is full.
export interface ScanProgress {
  direction: ScanDirection;
  found: number;
  searched: number;
  // Can grow between windows while a running batch commits more jobs.
  total: number;
  stopped: boolean;
}

export function scanProgress(
  chunks: JobListResponse[],
  start: { scan_start_job_id?: number; scan_direction?: ScanDirection },
  stopped: boolean,
): ScanProgress | null {
  const last = chunks[chunks.length - 1];
  if (last == null) return null;
  const direction = start.scan_direction ?? 'forward';
  const { min, max } = last.pagination.scan_range;
  const link = linkInDirection(last.pagination, direction);
  if (min == null || max == null || link == null) return null;
  const frontier = link.scan_start_job_id;
  const [total, searched] = direction === 'forward'
    ? [max - Math.max(start.scan_start_job_id ?? min, min) + 1, frontier - Math.max(start.scan_start_job_id ?? min, min)]
    : [Math.min(start.scan_start_job_id ?? max, max) - min + 1, Math.min(start.scan_start_job_id ?? max, max) - frontier];
  const clampedTotal = Math.max(total, 0);
  return {
    direction,
    found: countJobs(chunks),
    searched: Math.min(Math.max(searched, 0), clampedTotal),
    total: clampedTotal,
    stopped,
  };
}

// One page of /job-list, filled in progressively: the page is requested in windows of
// `chunkSize` ids, each asking for the rows still needed, until it has `pageSize` rows or the scan
// reaches the end of the range. Rows show as each window arrives. The previous page stays on screen
// until the new one's first window lands, and a response only ever lands in the cache entry for
// its own params.
//
// Polling re-runs the whole scan, so it only happens for a page that filled in one window; a
// sparser page refreshes when asked (`rescan`).
export function useFillingJobListPage(
  api: HailApi,
  batchId: number | string,
  params: JobListParams,
  { pageSize, chunkSize = SCAN_CHUNK_SIZE, refetchInterval = false }:
    { pageSize: number; chunkSize?: number; refetchInterval?: number | false },
) {
  const queryClient = useQueryClient();
  const direction = params.scanDirection ?? 'forward';
  const queryParams: JobListParams = { ...params, limit: pageSize, maxScanSize: chunkSize };
  const queryKey = batchQueryKeys.jobList(batchId, queryParams);
  const keyHash = hashKey(queryKey);
  // Stopping applies to the page it was pressed on; another page or filter scans afresh.
  const [stoppedKey, setStoppedKey] = useState<string | null>(null);
  const stopped = stoppedKey === keyHash;
  // Forget a stop once the user leaves the page it was pressed on.
  useEffect(() => {
    setStoppedKey((k) => (k === keyHash ? k : null));
  }, [keyHash]);

  const query = useInfiniteQuery({
    queryKey,
    queryFn: ({ pageParam, signal }) => api.getJobList(batchId, {
      ...queryParams,
      scanStartJobId: pageParam.scan_start_job_id,
      scanDirection: pageParam.scan_direction,
      limit: pageParam.limit,
    }, signal),
    initialPageParam: { scan_start_job_id: params.scanStartJobId, scan_direction: params.scanDirection, limit: pageSize } as ChunkParam,
    // Only a window that ran out of ids continues: `limit` means the page is full, and `limit=0`
    // (nothing left to find) would be a metadata-only request.
    getNextPageParam: (last, chunks): ChunkParam | undefined => {
      const found = countJobs(chunks);
      const link = linkInDirection(last.pagination, direction);
      if (found >= pageSize || last.pagination.page_end_reason !== 'scan_size' || link == null) return undefined;
      return { ...link, limit: pageSize - found };
    },
    placeholderData: keepPreviousData,
    refetchInterval: (q) => {
      const data = q.state.data as InfiniteData<JobListResponse, ChunkParam> | undefined;
      return data?.pages.length === 1 && !stopped ? refetchInterval : false;
    },
  });

  const { hasNextPage, isFetching, isPlaceholderData, isError, fetchNextPage, dataUpdatedAt } = query;
  const filling = hasNextPage && !isPlaceholderData && !stopped && !isError;
  useEffect(() => {
    // fetchNextPage cancels a fetch in flight, so only start the next window once the last landed.
    // Keyed on dataUpdatedAt too: a window's fetching and landing can render as one update, leaving
    // the other deps unchanged.
    if (filling && !isFetching && !isError) void fetchNextPage();
  }, [filling, isFetching, isError, fetchNextPage, dataUpdatedAt]);

  const chunks = query.data?.pages ?? null;
  // Rows are ascending whatever the direction, and a backward page's later windows hold lower ids.
  const ordered = chunks && (direction === 'forward' ? chunks : [...chunks].reverse());
  const first = chunks?.[0]?.pagination;
  const last = chunks?.[chunks.length - 1]?.pagination;
  // The link back the way the page came is from where its scan started; the one onward is from
  // where it got to.
  const [nextPage, previousPage] = direction === 'forward'
    ? [last?.next_page ?? null, first?.previous_page ?? null]
    : [first?.next_page ?? null, last?.previous_page ?? null];

  return {
    jobs: ordered ? ordered.flatMap((c): JobListEntry[] => c.jobs) : null,
    nextPage,
    previousPage,
    chunkCount: chunks?.length ?? 0,
    filling,
    stopped,
    // The scan ran to the end of the range, or the page filled up.
    complete: chunks != null && !isPlaceholderData && !hasNextPage && !isError,
    // A failed window ends the fill, like Stop, keeping what was found.
    progress: chunks && !isPlaceholderData && hasNextPage
      ? scanProgress(chunks, { scan_start_job_id: params.scanStartJobId, scan_direction: params.scanDirection }, stopped || isError)
      : null,
    isPending: query.isPending,
    isFetching,
    isPlaceholderData,
    error: query.error,
    stop: () => {
      setStoppedKey(keyHash);
      // Reverts to the windows already found.
      void queryClient.cancelQueries({ queryKey, exact: true });
    },
    rescan: () => {
      setStoppedKey(null);
      void query.refetch();
    },
  };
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
