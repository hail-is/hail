import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { waitFor } from '@testing-library/react';
import { createHailApi } from './batchApi';
import type { JobListEntry, JobListResponse, JobState, ScanRange } from './batchApi';
import { renderHookWithClient } from './testQueryClient';
import { BLOCK_SIZE, blockStarts, createLimiter, fetchBlock, isBlockFrozen, useAllJobs } from './useAllJobs';

function job(id: number, state: JobState = 'Success'): JobListEntry {
  return {
    job_id: id, job_group_id: 0, name: null, state, start_time: null, end_time: null, latest_attempt_duration: null,
    exit_code: null, cost: null, attempts: null, parent_ids: null, parent_ids_truncated: null,
  };
}

function range(min: number | null, max: number | null, stableBelow: number): ScanRange {
  return { min, max, stable_below_job_id: stableBelow };
}

function response(jobs: JobListEntry[], nextStart: number | null, scanRange: ScanRange = range(1, 1, 2)): JobListResponse {
  return {
    jobs,
    include: [],
    pagination: {
      first_job_id: jobs[0]?.job_id ?? null, last_job_id: jobs[jobs.length - 1]?.job_id ?? null,
      next_page: nextStart == null ? null : { scan_start_job_id: nextStart, scan_direction: 'forward' },
      previous_page: null, page_end_reason: nextStart == null ? 'boundary' : 'scan_size', scan_range: scanRange, total_jobs: null,
    },
  };
}

function ok(body: unknown) {
  return Promise.resolve({ ok: true, status: 200, headers: new Headers(), text: () => Promise.resolve(JSON.stringify(body)) });
}

let fetchMock: ReturnType<typeof vi.fn>;

function calls(): URLSearchParams[] {
  return fetchMock.mock.calls.map(([url]) => new URL(url as string, 'http://localhost').searchParams);
}

beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('blockStarts', () => {
  it('aligns blocks to fixed multiples of the block size, whatever the range starts at', () => {
    expect(blockStarts(range(1, 1000, 1001))).toEqual([1]);
    expect(blockStarts(range(1, 1001, 1002))).toEqual([1, 1001]);
    expect(blockStarts(range(1500, 3200, 3201))).toEqual([1001, 2001, 3001]);
  });

  it('has no blocks for an empty batch or group', () => {
    expect(blockStarts(range(null, null, 1))).toEqual([]);
  });
});

describe('fetchBlock', () => {
  const api = createHailApi('/batch');

  it('asks for the block as one bounded window', async () => {
    fetchMock.mockImplementation(() => ok(response([job(1001)], 2001)));
    expect((await fetchBlock(api, 7, { recursive: true }, 1001)).jobs.map((j) => j.job_id)).toEqual([1001]);
    expect(calls()).toHaveLength(1);
    expect(calls()[0].get('scan_start_job_id')).toBe('1001');
    expect(calls()[0].get('max_scan_size')).toBe(String(BLOCK_SIZE));
    expect(calls()[0].get('limit')).toBe(String(BLOCK_SIZE));
  });

  it('continues a page cut short inside the block, keeping the block end', async () => {
    fetchMock
      .mockImplementationOnce(() => ok(response([job(1001), job(1002)], 1003)))
      .mockImplementationOnce(() => ok(response([job(1003)], 2001)));
    expect((await fetchBlock(api, 7, { recursive: true, include: ['parent_ids'] }, 1001)).jobs.map((j) => j.job_id)).toEqual([1001, 1002, 1003]);
    expect(calls()[1].get('scan_start_job_id')).toBe('1003');
    // 1003..2000: the rest of the block, not another 1,000 ids.
    expect(calls()[1].get('max_scan_size')).toBe('998');
  });

  it("keeps the first response's stable_below_job_id, which the whole block was read under", async () => {
    fetchMock
      .mockImplementationOnce(() => ok(response([job(1001)], 1002, range(1, 3000, 1500))))
      .mockImplementationOnce(() => ok(response([job(1002)], 2001, range(1, 3000, 3001))));
    expect((await fetchBlock(api, 7, { recursive: true }, 1001)).stableBelow).toBe(1500);
  });
});

describe('isBlockFrozen', () => {
  const done = { jobs: [job(1), job(2, 'Failed')], stableBelow: 2501 };

  it('freezes a finished block that no update can still add to', () => {
    expect(isBlockFrozen(1, done, range(1, 2500, 2501))).toBe(true);
  });

  it('never freezes the block holding scan_range.max, even when everything is finished', () => {
    expect(isBlockFrozen(2001, done, range(1, 2500, 2501))).toBe(false);
  });

  it('keeps polling a block an uncommitted update could still add jobs to', () => {
    expect(isBlockFrozen(1, { ...done, stableBelow: 900 }, range(1, 2500, 2501))).toBe(false);
  });

  it('keeps polling while any job in the block is unfinished', () => {
    expect(isBlockFrozen(1, { ...done, jobs: [job(1), job(2, 'Running')] }, range(1, 2500, 2501))).toBe(false);
  });
});

describe('createLimiter', () => {
  it('never runs more than the limit at once, and runs everything', async () => {
    const limit = createLimiter(2);
    let running = 0;
    let peak = 0;
    const task = async () => {
      running += 1;
      peak = Math.max(peak, running);
      await new Promise((r) => setTimeout(r, 1));
      running -= 1;
    };
    await Promise.all(Array.from({ length: 7 }, () => limit(task)));
    expect(peak).toBe(2);
    expect(running).toBe(0);
  });
});

describe('useAllJobs', () => {
  it('reads the range, then fetches and concatenates every block in id order', async () => {
    const scanRange = range(1, 2002, 2003);
    fetchMock.mockImplementation((url: string) => {
      const params = new URL(url, 'http://localhost').searchParams;
      if (params.get('limit') === '0') return ok(response([], null, scanRange));
      const start = Number(params.get('scan_start_job_id'));
      // Answer later blocks first, to check the order doesn't come from arrival.
      const ids = start === 1 ? [1, 2] : start === 1001 ? [1001] : [2001, 2002];
      return new Promise((resolve) => setTimeout(() => { resolve(ok(response(ids.map((i) => job(i)), null, scanRange))); }, start === 1 ? 30 : start === 1001 ? 15 : 1));
    });
    const { result } = renderHookWithClient(() => useAllJobs(createHailApi('/batch'), 7, { jobGroupIds: [0], recursive: true }));
    await waitFor(() => { expect(result.current.jobs?.map((j) => j.job_id)).toEqual([1, 2, 1001, 2001, 2002]); });
    expect(calls().filter((p) => p.get('limit') === '0')).toHaveLength(1);
    expect(calls().every((p) => p.get('recursive') === 'true' && !p.has('filter'))).toBe(true);
  });

  it('returns an empty list for an empty batch', async () => {
    fetchMock.mockImplementation(() => ok(response([], null, range(null, null, 1))));
    const { result } = renderHookWithClient(() => useAllJobs(createHailApi('/batch'), 7, { recursive: true }));
    await waitFor(() => { expect(result.current.jobs).toEqual([]); });
  });

  it('fetches no blocks when the range is wider than maxRangeWidth', async () => {
    fetchMock.mockImplementation(() => ok(response([], null, range(1, 1001, 1002))));
    const { result } = renderHookWithClient(() => useAllJobs(createHailApi('/batch'), 7, { recursive: true }, { maxRangeWidth: 1000 }));
    await waitFor(() => { expect(result.current.tooLarge).toBe(true); });
    expect(result.current.jobs).toBeNull();
    expect(calls()).toHaveLength(1);
  });
});
