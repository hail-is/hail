import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, cleanup, waitFor } from '@testing-library/react';
import { renderHookWithClient } from '../../shared/testQueryClient';
import { useBatchDetails } from './useBatchDetails';
import type { JobListPageLink, JobListPagination, JobListResponse } from '../../shared/batchApi';

const BATCH = {
  id: 7, user: 'alice', billing_project: 'proj', state: 'running', complete: false,
  n_jobs: 120, n_completed: 0, n_succeeded: 0, n_failed: 0, n_cancelled: 0, cost: 0,
};

function job(id: number) {
  return {
    job_id: id, job_group_id: 0, name: `job ${id}`, state: 'Running', start_time: null, end_time: null,
    latest_attempt_duration: null, exit_code: null, cost: null, attempts: null, parent_ids: null, parent_ids_truncated: null,
  };
}

function page(ids: number[], next: JobListPageLink | null, previous: JobListPageLink | null, totalJobs: number | null = null): JobListResponse {
  return {
    jobs: ids.map(job) as JobListResponse['jobs'],
    include: [],
    pagination: {
      first_job_id: ids[0] ?? null, last_job_id: ids[ids.length - 1] ?? null,
      next_page: next, previous_page: previous, page_end_reason: next ? 'limit' : 'boundary',
      scan_range: { min: 1, max: 120, stable_below_job_id: 121 }, total_jobs: totalJobs,
    },
  };
}

function ok(body: unknown) {
  return Promise.resolve({ ok: true, status: 200, headers: new Headers(), text: () => Promise.resolve(JSON.stringify(body)) });
}

// Job-list requests whose responses the test releases by hand; anything else is answered at once.
let jobListHandler: (_params: URLSearchParams) => Promise<unknown>;
let fetchMock: ReturnType<typeof vi.fn>;

function jobListCalls(): URLSearchParams[] {
  return fetchMock.mock.calls
    .map(([url]) => new URL(url as string, 'http://localhost'))
    .filter((u) => u.pathname.endsWith('/job-list'))
    .map((u) => u.searchParams);
}

beforeEach(() => {
  window.history.replaceState(null, '', '/batches/7');
  jobListHandler = (params) => ok(params.get('limit') === '0' ? page([], null, null, 120) : page([1, 2], { scan_start_job_id: 51, scan_direction: 'forward' }, null));
  fetchMock = vi.fn((url: string) => {
    const { pathname, searchParams } = new URL(url, 'http://localhost');
    if (pathname.endsWith('/job-list')) return jobListHandler(searchParams);
    if (pathname.includes('/billing_projects/')) return ok({ billing_project: 'proj', accrued_cost: 1, limit: null });
    return ok(BATCH);
  });
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('the job table', () => {
  it('asks /job-list for the whole batch with the table columns, plus a separate count', async () => {
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1, 2]); });
    await waitFor(() => { expect(result.current.totalJobs).toBe(120); });

    const [table, count] = [jobListCalls().find((p) => p.get('limit') === '50'), jobListCalls().find((p) => p.get('limit') === '0')];
    expect(table?.get('job_group_ids')).toBe('0');
    expect(table?.get('recursive')).toBe('true');
    expect(table?.get('include')).toBe('start_time,end_time,exit_code,latest_attempt_duration,cost');
    expect(table?.has('filter')).toBe(false);
    expect(count?.get('include')).toBe('total_jobs');
  });

  it('pages with the links the server returned, and records them in the URL', async () => {
    jobListHandler = (params) => {
      const start = params.get('scan_start_job_id');
      if (start === '51') return ok(page([51, 52], null, { scan_start_job_id: 50, scan_direction: 'backward' }));
      if (start === '50') return ok(page([1, 2], { scan_start_job_id: 51, scan_direction: 'forward' }, null));
      return ok(page([1, 2], { scan_start_job_id: 51, scan_direction: 'forward' }, null));
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.hasNextPage).toBe(true); });
    expect(result.current.hasPreviousPage).toBe(false);

    act(() => { result.current.goToNextPage(); });
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([51, 52]); });
    expect(window.location.search).toBe('?scan_start_job_id=51&scan_direction=forward');
    expect(result.current.hasNextPage).toBe(false);

    act(() => { result.current.goToPreviousPage(); });
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1, 2]); });
    expect(window.location.search).toBe('?scan_start_job_id=50&scan_direction=backward');
  });

  it('shows the latest search even when an earlier one responds after it', async () => {
    const releases = new Map<string, () => void>();
    jobListHandler = (params) => {
      const filter = params.get('filter') ?? '';
      if (params.get('limit') === '0' || filter === '') return ok(page(filter ? [] : [1], null, null));
      return new Promise((resolve) => {
        releases.set(filter.includes('Failed') ? 'slow' : 'fast', () => {
          resolve({ ok: true, status: 200, headers: new Headers(), text: () => Promise.resolve(JSON.stringify(page(filter.includes('Failed') ? [3] : [4], null, null))) });
        });
      });
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1]); });

    act(() => { result.current.setSearch('{"and":[{"field":"state","op":"=","value":"Failed"}]}'); });
    act(() => { result.current.setSearch('{"and":[{"field":"state","op":"=","value":"Success"}]}'); });
    await waitFor(() => { expect(releases.size).toBe(2); });

    act(() => { releases.get('fast')?.(); });
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([4]); });
    act(() => { releases.get('slow')?.(); });
    // Give the late response every chance to land.
    await act(async () => { await new Promise((r) => setTimeout(r, 20)); });
    expect(result.current.jobs?.map((j) => j.job_id)).toEqual([4]);
  });

  it('starts a new search from the first page', async () => {
    window.history.replaceState(null, '', '/batches/7?scan_start_job_id=51&scan_direction=forward');
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs).not.toBeNull(); });
    expect(jobListCalls().find((p) => p.get('limit') === '50')?.get('scan_start_job_id')).toBe('51');

    act(() => { result.current.setSearch('{"and":[{"field":"name","op":"contains","value":"x"}]}'); });
    await waitFor(() => { expect(jobListCalls().some((p) => p.has('filter') && p.get('limit') === '50')).toBe(true); });
    const searched = jobListCalls().find((p) => p.has('filter') && p.get('limit') === '50');
    expect(searched?.has('scan_start_job_id')).toBe(false);
    expect(window.location.search).toBe(`?filter=${encodeURIComponent('{"and":[{"field":"name","op":"contains","value":"x"}]}')}`);
  });
});

describe('the URL', () => {
  it('reads a filter from the URL in canonical form, and drops the old q and last_job_id', async () => {
    const filter = '{"op":"=","field":"state","value":"Failed"}';
    window.history.replaceState(null, '', `/batches/7?q=state%3Dbad&last_job_id=40&filter=${encodeURIComponent(filter)}`);
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    expect(result.current.filter).toBe('{"and":[{"field":"state","op":"=","value":"Failed"}]}');
    await waitFor(() => { expect(result.current.jobs).not.toBeNull(); });

    act(() => { result.current.goToNextPage(); });
    expect(window.location.search).not.toContain('q=');
    expect(window.location.search).not.toContain('last_job_id');
  });

  it('takes a direction without a start as that end of the batch, so backward alone is the last page', async () => {
    window.history.replaceState(null, '', '/batches/7?scan_direction=backward');
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs).not.toBeNull(); });
    const table = jobListCalls().find((p) => p.get('limit') === '50');
    expect(table?.get('scan_direction')).toBe('backward');
    expect(table?.has('scan_start_job_id')).toBe(false);
  });

  it('ignores a filter in the URL that is not valid JSON', () => {
    window.history.replaceState(null, '', '/batches/7?filter=state%20%3D%20bad');
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    expect(result.current.filter).toBe('');
  });
});

describe('the batch', () => {
  it('refetches the batch and its jobs after cancelling', async () => {
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.batch).not.toBeNull(); });
    const before = fetchMock.mock.calls.length;

    await act(async () => { await result.current.cancelBatch(); });
    const after = fetchMock.mock.calls.slice(before).map(([url, init]) => `${(init as RequestInit | undefined)?.method ?? 'GET'} ${new URL(url as string, 'http://localhost').pathname}`);
    expect(after).toContain('PATCH /batch/api/v1alpha/batches/7/cancel');
    expect(after).toContain('GET /batch/api/v1alpha/batches/7');
    expect(after).toContain('GET /batch/api/v2alpha/batches/7/job-list');
  });
});

// One scan window's response for the fill-in tests, over a 100,000-job batch.
function windowOf(ids: number[], overrides: Partial<JobListPagination>): JobListResponse {
  return {
    jobs: ids.map(job) as JobListResponse['jobs'],
    include: [],
    pagination: {
      first_job_id: ids[0] ?? null, last_job_id: ids[ids.length - 1] ?? null,
      next_page: null, previous_page: null, page_end_reason: 'scan_size',
      scan_range: { min: 1, max: 100_000, stable_below_job_id: 100_001 }, total_jobs: null,
      ...overrides,
    },
  };
}
const fwd = (id: number): JobListPageLink => ({ scan_start_job_id: id, scan_direction: 'forward' });
const back = (id: number): JobListPageLink => ({ scan_start_job_id: id, scan_direction: 'backward' });
const range = (from: number, n: number) => Array.from({ length: n }, (_, i) => from + i);
const tableCalls = () => jobListCalls().filter((p) => p.get('limit') !== '0');

describe('filling a page', () => {
  it('scans in windows, asking each for the rows still needed, until the page is full', async () => {
    jobListHandler = (params) => {
      if (params.get('limit') === '0') return ok(page([], null, null));
      const start = params.get('scan_start_job_id');
      if (start === '20001') return ok(windowOf([20_005], { next_page: fwd(40_001), previous_page: back(20_000) }));
      if (start === '40001') return ok(windowOf(range(40_001, 47), { page_end_reason: 'limit', next_page: fwd(40_048), previous_page: back(40_000) }));
      return ok(windowOf([1, 2], { next_page: fwd(20_001) }));
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs).toHaveLength(50); });

    expect(tableCalls().map((p) => [p.get('scan_start_job_id'), p.get('limit'), p.get('max_scan_size')]))
      .toEqual([[null, '50', '20000'], ['20001', '48', '20000'], ['40001', '47', '20000']]);
    expect(result.current.jobs?.slice(0, 3).map((j) => j.job_id)).toEqual([1, 2, 20_005]);
    expect(result.current.scanProgress).toBeNull();
    expect(result.current.hasPreviousPage).toBe(false);
    // A live batch, but this page took three requests: it isn't polled.
    expect(result.current.pageRefreshPaused).toBe('multiWindow');

    act(() => { result.current.goToNextPage(); });
    await waitFor(() => { expect(tableCalls().some((p) => p.get('scan_start_job_id') === '40048')).toBe(true); });
  });

  it('polls a page that filled in one window', async () => {
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1, 2]); });
    expect(result.current.pageRefreshPaused).toBe(null);
    // `limit` ended the window, so it isn't continued even though the page is short.
    expect(tableCalls()).toHaveLength(1);
  });

  it('shows how far it has got, and Stop keeps what was found', async () => {
    jobListHandler = (params) => {
      if (params.get('limit') === '0') return ok(page([], null, null));
      if (params.get('scan_start_job_id') === '20001') return new Promise(() => {});
      return ok(windowOf([1, 2], { next_page: fwd(20_001) }));
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.scanProgress).toBeTruthy(); });
    expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1, 2]);
    expect(result.current.scanProgress).toEqual({ direction: 'forward', found: 2, searched: 20_000, total: 100_000, stopped: false });

    act(() => { result.current.stopScan(); });
    await waitFor(() => { expect(result.current.scanProgress?.stopped).toBe(true); });
    expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1, 2]);
    expect(result.current.pageRefreshPaused).toBe('stopped');
    await act(async () => { await new Promise((r) => setTimeout(r, 20)); });
    expect(tableCalls()).toHaveLength(2);

    // The next page carries on from where the scan stopped.
    act(() => { result.current.goToNextPage(); });
    expect(window.location.search).toBe('?scan_start_job_id=20001&scan_direction=forward');
  });

  it('shows the last page of results after paging forward past the last match', async () => {
    window.history.replaceState(null, '', '/batches/7?scan_start_job_id=90001&scan_direction=forward');
    jobListHandler = (params) => {
      if (params.get('limit') === '0') return ok(page([], null, null));
      if (params.get('scan_direction') === 'backward') {
        return ok(windowOf([89_000], { page_end_reason: 'boundary', next_page: fwd(100_001) }));
      }
      return ok(windowOf([], { page_end_reason: 'boundary', previous_page: back(90_000) }));
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([89_000]); });
    expect(window.location.search).toBe('?scan_direction=backward');
    expect(result.current.ranOffEnd).toBe('after');

    // Gone once you page on.
    act(() => { result.current.goToNextPage(); });
    expect(result.current.ranOffEnd).toBeNull();
  });

  it('shows the first page of results after paging back past the first match', async () => {
    window.history.replaceState(null, '', '/batches/7?scan_start_job_id=1000&scan_direction=backward');
    jobListHandler = (params) => {
      if (params.get('limit') === '0') return ok(page([], null, null));
      if (params.get('scan_direction') === 'backward') return ok(windowOf([], { page_end_reason: 'boundary', next_page: fwd(1001) }));
      return ok(windowOf([5_000], { page_end_reason: 'boundary' }));
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([5_000]); });
    expect(window.location.search).toBe('');
    expect(result.current.ranOffEnd).toBe('before');
  });

  it('stays on an empty last page when nothing matches at all', async () => {
    window.history.replaceState(null, '', '/batches/7?scan_direction=backward');
    jobListHandler = (params) => ok(params.get('limit') === '0' ? page([], null, null) : windowOf([], { page_end_reason: 'boundary' }));
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs).toEqual([]); });
    await act(async () => { await new Promise((r) => setTimeout(r, 20)); });
    expect(tableCalls()).toHaveLength(1);
    expect(window.location.search).toBe('?scan_direction=backward');
  });

  it('fills a backward page downwards, with rows ascending and links from where it started and ended', async () => {
    window.history.replaceState(null, '', '/batches/7?scan_start_job_id=90000&scan_direction=backward');
    jobListHandler = (params) => {
      if (params.get('limit') === '0') return ok(page([], null, null));
      if (params.get('scan_start_job_id') === '70000') {
        return ok(windowOf([60_000], { page_end_reason: 'boundary', next_page: fwd(70_001) }));
      }
      return ok(windowOf([89_000], { next_page: fwd(90_001), previous_page: back(70_000) }));
    };
    const { result } = renderHookWithClient(() => useBatchDetails('/batch', '7'));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([60_000, 89_000]); });
    expect(tableCalls().map((p) => [p.get('scan_start_job_id'), p.get('scan_direction'), p.get('limit')]))
      .toEqual([['90000', 'backward', '50'], ['70000', 'backward', '49']]);
    expect(result.current.hasPreviousPage).toBe(false);

    act(() => { result.current.goToNextPage(); });
    expect(window.location.search).toBe('?scan_start_job_id=90001&scan_direction=forward');
  });
});
