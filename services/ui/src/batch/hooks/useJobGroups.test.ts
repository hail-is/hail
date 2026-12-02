import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { createHailApi } from '../../shared/batchApi';
import type { JobGroup } from '../../shared/batchApi';
import { fetchJobGroupChildren, MAX_CHILD_GROUPS } from './useJobGroups';

function group(id: number): JobGroup {
  return {
    job_group_id: id, state: 'running', complete: false, n_jobs: 1, n_completed: 0, n_succeeded: 0, n_failed: 0,
    n_cancelled: 0, cost: 0,
  };
}

function ok(body: unknown) {
  return Promise.resolve({ ok: true, status: 200, headers: new Headers(), text: () => Promise.resolve(JSON.stringify(body)) });
}

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('fetchJobGroupChildren', () => {
  it('follows last_job_group_id until the last page', async () => {
    fetchMock.mockImplementation((url: string) => {
      const last = new URL(url, 'http://localhost').searchParams.get('last_job_group_id');
      return ok(last == null ? { job_groups: [group(1), group(2)], last_job_group_id: 2 } : { job_groups: [group(3)] });
    });
    const result = await fetchJobGroupChildren(createHailApi('/batch'), 7, 0);
    expect(result).toEqual({ groups: [group(1), group(2), group(3)], truncated: false });
    expect(fetchMock.mock.calls.map(([u]) => u)).toEqual([
      '/batch/api/v1alpha/batches/7/job-groups/0/job-groups',
      '/batch/api/v1alpha/batches/7/job-groups/0/job-groups?last_job_group_id=2',
    ]);
  });

  it(`stops after ${MAX_CHILD_GROUPS} sub-groups and says so`, async () => {
    fetchMock.mockImplementation((url: string) => {
      const last = Number(new URL(url, 'http://localhost').searchParams.get('last_job_group_id') ?? 0);
      const groups = Array.from({ length: 50 }, (_, i) => group(last + i + 1));
      return ok({ job_groups: groups, last_job_group_id: last + 50 });
    });
    const result = await fetchJobGroupChildren(createHailApi('/batch'), 7, 0);
    expect(result.truncated).toBe(true);
    expect(result.groups).toHaveLength(MAX_CHILD_GROUPS);
    expect(fetchMock).toHaveBeenCalledTimes(MAX_CHILD_GROUPS / 50);
  });
});
