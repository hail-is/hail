import { useCallback, useEffect, useMemo, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { batchQueryKeys, createHailApi } from '../../shared/batchApi';
import type {
  Batch, BillingProject, HailApi, JobListEntry, JobListInclude, JobListParams, ScanDirection,
} from '../../shared/batchApi';
import { createJobListFilterSyntax, parseJobListFilter } from '../../shared/querySyntax';
import type { QuerySyntax } from '../../shared/querySyntax';
import { useRefreshOnBatchComplete } from '../../shared/refreshOnBatchComplete';
import { useFillingJobListPage, useJobListCount } from '../../shared/useJobList';
import type { ScanProgress } from '../../shared/useJobList';

export interface UseBatchDetailsResult {
  api: HailApi;
  batch: Batch | null;
  // For other views of the batch: how often to poll, or false once it's complete or auto-refresh is off.
  pollInterval: number | false;
  jobs: JobListEntry[] | null;
  // Jobs matching the filter, or null if unknown (still loading, or too many to count cheaply).
  totalJobs: number | null;
  billingProjectInfo: BillingProject | null;
  error: string | null;
  jobsError: string | null;
  loading: boolean;
  autoRefresh: boolean;
  setAutoRefresh: (_v: boolean) => void;
  countdownKey: number;
  refreshIntervalMs: number;
  batchRefreshing: boolean;
  jobsLoading: boolean;
  filterSyntax: QuerySyntax;
  filter: string;
  hasPreviousPage: boolean;
  hasNextPage: boolean;
  // Set when paging ran past the last match (or before the first) and landed on the last (or
  // first) page of results instead.
  ranOffEnd: RanOffEnd | null;
  // Set while a sparse filter's page is still filling in, or after it was stopped short.
  scanProgress: ScanProgress | null;
  stopScan: () => void;
  // Why auto-refresh is on but this page isn't polled: it was stopped, or took more than one
  // request to fill. `rescan` refreshes it by hand.
  pageRefreshPaused: 'stopped' | 'multiWindow' | null;
  rescanning: boolean;
  rescan: () => void;
  setSearch: (_filter: string) => void;
  goToNextPage: () => void;
  goToPreviousPage: () => void;
  cancelBatch: () => Promise<void>;
  deleteBatch: () => Promise<void>;
}

export const REFRESH_INTERVAL_MS = 30_000;
// A complete batch can reopen when a later update commits, so it's still checked occasionally.
export const COMPLETE_REFRESH_INTERVAL_MS = 5 * 60_000;
// Slower than the table: with a state filter the count drifts, but it isn't worth a scan every poll.
const COUNT_REFRESH_INTERVAL_MS = 60_000;
export const PAGE_SIZE = 50;
const TABLE_INCLUDE: JobListInclude[] = ['start_time', 'end_time', 'exit_code', 'latest_attempt_duration', 'cost'];

// `after`: landed on the last page of results, so nothing matches after its last row; `before`:
// the first page, nothing before its first row.
export type RanOffEnd = 'after' | 'before';

interface PageState {
  // Not in the URL: only for the page it was redirected to.
  ranOffEnd?: RanOffEnd;
  filter: string;
  // Absent: the first page. A direction without a start job id starts from that end of the
  // batch, so `backward` alone is the last page.
  start: { scan_start_job_id?: number; scan_direction: ScanDirection } | null;
}

function readPageFromUrl(syntax: QuerySyntax): PageState {
  const params = new URLSearchParams(window.location.search);
  const rawFilter = params.get('filter') ?? '';
  const filter = syntax.validate(rawFilter) == null ? syntax.normalize(rawFilter) : '';
  const startS = params.get('scan_start_job_id');
  const direction = params.get('scan_direction');
  const startId = startS != null && /^\d+$/.test(startS) ? Number(startS) : undefined;
  const start: PageState['start'] = direction === 'forward' || direction === 'backward'
    ? { scan_start_job_id: startId, scan_direction: direction }
    : null;
  return { filter, start };
}

function syncUrl({ filter, start }: PageState): void {
  const params = new URLSearchParams(window.location.search);
  // The old v2 `q` and `last_job_id` don't apply to /job-list.
  params.delete('q');
  params.delete('last_job_id');
  if (filter) params.set('filter', filter); else params.delete('filter');
  if (start?.scan_start_job_id != null) params.set('scan_start_job_id', String(start.scan_start_job_id));
  else params.delete('scan_start_job_id');
  if (start) {
    params.set('scan_direction', start.scan_direction);
  } else {
    params.delete('scan_direction');
  }
  const search = params.toString();
  window.history.replaceState(null, '', search ? `?${search}` : window.location.pathname);
}

function errorText(e: unknown): string | null {
  return e == null ? null : e instanceof Error ? e.message : String(e);
}

// `jobsVisible`: whether the jobs list is on screen; it isn't polled while hidden.
export function useBatchDetails(basePath: string, batchId: string, jobsVisible = true): UseBatchDetailsResult {
  const api = useMemo(() => createHailApi(basePath), [basePath]);
  const filterSyntax = useMemo(() => createJobListFilterSyntax(`${basePath}/swagger`), [basePath]);
  const queryClient = useQueryClient();

  const [page, setPageState] = useState<PageState>(() => readPageFromUrl(filterSyntax));
  const setPage = useCallback((next: PageState) => {
    setPageState(next);
    syncUrl(next);
  }, []);

  const [autoRefresh, setAutoRefreshState] = useState<boolean>(() => {
    try {
      return localStorage.getItem('batch.batchPage.autoRefresh') !== 'false';
    } catch {
      return true;
    }
  });
  const setAutoRefresh = useCallback((v: boolean) => {
    setAutoRefreshState(v);
    try {
      localStorage.setItem('batch.batchPage.autoRefresh', String(v));
    } catch { /* ignore */ }
  }, []);

  const batchQuery = useQuery({
    queryKey: batchQueryKeys.batch(batchId),
    queryFn: () => api.getBatch(batchId),
    refetchInterval: (query) => {
      if (!autoRefresh) return false;
      return query.state.data?.complete ? COMPLETE_REFRESH_INTERVAL_MS : REFRESH_INTERVAL_MS;
    },
  });
  const batch = batchQuery.data ?? null;
  const live = batch != null && !batch.complete && autoRefresh;
  useRefreshOnBatchComplete(batchId, batch?.complete);

  // Only for the badge's tooltip; a failure just leaves the plain billing project name.
  const billingProjectQuery = useQuery({
    queryKey: batchQueryKeys.billingProject(batch?.billing_project ?? ''),
    queryFn: () => api.getBillingProject(batch?.billing_project ?? ''),
    enabled: batch != null,
    staleTime: Infinity,
    retry: false,
  });

  const filter = useMemo(() => parseJobListFilter(page.filter), [page.filter]);
  const tableParams: JobListParams = {
    // The whole batch: the API's default is the root group's own jobs only.
    jobGroupIds: [0],
    recursive: true,
    filter,
    include: TABLE_INCLUDE,
    scanStartJobId: page.start?.scan_start_job_id,
    scanDirection: page.start?.scan_direction,
  };
  const jobsQuery = useFillingJobListPage(api, batchId, tableParams, {
    pageSize: PAGE_SIZE,
    refetchInterval: live && jobsVisible ? REFRESH_INTERVAL_MS : false,
  });
  const countQuery = useJobListCount(
    api, batchId, { jobGroupIds: [0], recursive: true, filter },
    { refetchInterval: live && jobsVisible ? COUNT_REFRESH_INTERVAL_MS : false },
  );

  const { nextPage, previousPage } = jobsQuery;

  // Paging past the last match (or before the first) scans to the end of the batch and finds
  // nothing; show the last (or first) page of results instead. Only from a page that starts at a
  // job id, so a filter with no matches at all settles on an empty end page rather than bouncing.
  const ranOffEnd = jobsQuery.complete && jobsQuery.jobs?.length === 0 && page.start?.scan_start_job_id != null;
  useEffect(() => {
    if (!ranOffEnd) return;
    setPage(page.start?.scan_direction === 'forward'
      ? { filter: page.filter, start: { scan_direction: 'backward' }, ranOffEnd: 'after' }
      : { filter: page.filter, start: null, ranOffEnd: 'before' });
  }, [ranOffEnd, page, setPage]);

  const setSearch = useCallback((newFilter: string) => {
    setPage({ filter: newFilter, start: null });
  }, [setPage]);

  const goToNextPage = useCallback(() => {
    if (nextPage) setPage({ filter: page.filter, start: nextPage });
  }, [nextPage, page.filter, setPage]);

  const goToPreviousPage = useCallback(() => {
    if (previousPage) setPage({ filter: page.filter, start: previousPage });
  }, [previousPage, page.filter, setPage]);

  const cancelBatch = useCallback(async () => {
    await api.cancelBatch(batchId);
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: batchQueryKeys.batch(batchId) }),
      queryClient.invalidateQueries({ queryKey: batchQueryKeys.jobListPrefix(batchId) }),
    ]);
  }, [api, batchId, queryClient]);

  const deleteBatch = useCallback(async () => {
    await api.deleteBatch(batchId);
  }, [api, batchId]);

  return {
    api,
    batch,
    pollInterval: live ? REFRESH_INTERVAL_MS : false,
    jobs: jobsQuery.jobs,
    totalJobs: countQuery.data ?? null,
    billingProjectInfo: billingProjectQuery.data ?? null,
    error: errorText(batchQuery.error),
    jobsError: errorText(jobsQuery.error),
    loading: batchQuery.isPending,
    autoRefresh,
    setAutoRefresh,
    countdownKey: batchQuery.dataUpdatedAt,
    refreshIntervalMs: REFRESH_INTERVAL_MS,
    batchRefreshing: batchQuery.isFetching && !batchQuery.isPending,
    // A new page or filter, not a background poll of the current one.
    jobsLoading: jobsQuery.isPending || (jobsQuery.isFetching && jobsQuery.isPlaceholderData),
    filterSyntax,
    filter: page.filter,
    hasPreviousPage: previousPage != null,
    hasNextPage: nextPage != null,
    ranOffEnd: page.ranOffEnd ?? null,
    scanProgress: jobsQuery.progress,
    stopScan: jobsQuery.stop,
    pageRefreshPaused: !live || jobsQuery.filling || jobsQuery.isPlaceholderData ? null
      : jobsQuery.stopped ? 'stopped' : jobsQuery.chunkCount > 1 ? 'multiWindow' : null,
    rescanning: jobsQuery.isFetching && !jobsQuery.filling && !jobsQuery.isPlaceholderData,
    rescan: jobsQuery.rescan,
    setSearch,
    goToNextPage,
    goToPreviousPage,
    cancelBatch,
    deleteBatch,
  };
}
