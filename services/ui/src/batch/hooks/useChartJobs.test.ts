import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { waitFor } from '@testing-library/react';
import { createHailApi } from '../../shared/batchApi';
import type { Batch } from '../../shared/batchApi';
import { renderHookWithClient } from '../../shared/testQueryClient';
import { useChartJobs } from './useChartJobs';

function batch(nJobs: number): Batch {
  return {
    id: 7, user: 'u', billing_project: 'p', state: 'running', complete: false, n_jobs: nJobs, n_completed: 0,
    n_succeeded: 0, n_failed: 0, n_cancelled: 0, cost: 0,
  };
}

function ok(body: unknown) {
  return Promise.resolve({ ok: true, status: 200, headers: new Headers(), text: () => Promise.resolve(JSON.stringify(body)) });
}

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  fetchMock = vi.fn(() => ok({
    jobs: [], include: [],
    pagination: {
      first_job_id: null, last_job_id: null, next_page: null, previous_page: null, page_end_reason: 'boundary',
      scan_range: { min: 1, max: 5, stable_below_job_id: 6 }, total_jobs: null,
    },
  }));
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('useChartJobs', () => {
  it('fetches nothing for a batch with more committed jobs than the cap', () => {
    const { result } = renderHookWithClient(() => useChartJobs(createHailApi('/batch'), batch(301), ['parent_ids'], 300, { enabled: true, live: false }));
    expect(result.current.tooLarge).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('fetches the whole batch, recursively, with the given includes', async () => {
    const { result } = renderHookWithClient(() => useChartJobs(createHailApi('/batch'), batch(5), ['parent_ids'], 300, { enabled: true, live: false }));
    await waitFor(() => { expect(result.current.jobs).toEqual([]); });
    const params = new URL(fetchMock.mock.calls[0][0] as string, 'http://localhost').searchParams;
    expect(params.get('job_group_ids')).toBe('0');
    expect(params.get('recursive')).toBe('true');
    expect(params.get('include')).toBe('parent_ids');
  });
});
