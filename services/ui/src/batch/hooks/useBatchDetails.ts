import { useCallback, useMemo, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { batchQueryKeys, createHailApi } from '../../shared/batchApi';
import type {
  Batch, BillingProjectInfo, JobListEntry, JobListInclude, JobListPagination, JobListParams, ScanDirection,
} from '../../shared/batchApi';
import { createJobListFilterSyntax, parseJobListFilter } from '../../shared/querySyntax';
import type { QuerySyntax } from '../../shared/querySyntax';
import { useRefreshOnBatchComplete } from '../../shared/refreshOnBatchComplete';
import { useJobListCount, useJobListPage } from '../../shared/useJobList';

export interface UseBatchDetailsResult {
  batch: Batch | null;
  jobs: JobListEntry[] | null;
  // Jobs matching the filter, or null if unknown (still loading, or too many to count cheaply).
  totalJobs: number | null;
  billingProjectInfo: BillingProjectInfo | null;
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
  // Set when the page ended because it ran out of ids to scan rather than filling up (a sparse
  // filter): the job ids it searched, so a short or empty page can say so.
  scannedRange: ScannedRange | null;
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

interface PageState {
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

// The job ids a page searched, when it stopped at the scan limit rather than filling up: from the
// requested start (or that end of the scan range) to just before the link in the scan direction.
export interface ScannedRange {
  from: number;
  to: number;
  direction: ScanDirection;
}

export function scannedRange(pagination: JobListPagination, start: PageState['start']): ScannedRange | null {
  const { min, max } = pagination.scan_range;
  if (pagination.page_end_reason !== 'scan_size' || min == null || max == null) return null;
  if ((start?.scan_direction ?? 'forward') === 'forward') {
    const from = Math.max(start?.scan_start_job_id ?? min, min);
    const to = pagination.next_page ? pagination.next_page.scan_start_job_id - 1 : max;
    return to >= from ? { from, to, direction: 'forward' } : null;
  }
  const to = Math.min(start?.scan_start_job_id ?? max, max);
  const from = pagination.previous_page ? pagination.previous_page.scan_start_job_id + 1 : min;
  return to >= from ? { from, to, direction: 'backward' } : null;
}

function errorText(e: unknown): string | null {
  return e == null ? null : e instanceof Error ? e.message : String(e);
}

export function useBatchDetails(basePath: string, batchId: string): UseBatchDetailsResult {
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
    limit: PAGE_SIZE,
    scanStartJobId: page.start?.scan_start_job_id,
    scanDirection: page.start?.scan_direction,
  };
  const jobsQuery = useJobListPage(api, batchId, tableParams, { refetchInterval: live ? REFRESH_INTERVAL_MS : false });
  const countQuery = useJobListCount(
    api, batchId, { jobGroupIds: [0], recursive: true, filter },
    { refetchInterval: live ? COUNT_REFRESH_INTERVAL_MS : false },
  );

  const pagination = jobsQuery.data?.pagination;
  const nextPage = pagination?.next_page ?? null;
  const previousPage = pagination?.previous_page ?? null;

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
    batch,
    jobs: jobsQuery.data?.jobs ?? null,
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
    // Placeholder data is the previous page's, so its range would be for the wrong request.
    scannedRange: pagination && !jobsQuery.isPlaceholderData ? scannedRange(pagination, page.start) : null,
    setSearch,
    goToNextPage,
    goToPreviousPage,
    cancelBatch,
    deleteBatch,
  };
}
