import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react';
import { createHailApi } from '../../shared/batchApi';
import type { JobGroup, JobListResponse } from '../../shared/batchApi';
import { renderWithClient } from '../../shared/testQueryClient';
import { JobGroupTree } from './JobGroupTree';

function group(id: number, name?: string): JobGroup {
  return {
    job_group_id: id, state: 'running', complete: false, n_jobs: 2, n_completed: 1, n_succeeded: 1, n_failed: 0,
    n_cancelled: 0, cost: 0, attributes: name ? { name } : undefined,
  };
}

function jobs(groupId: number, ids: number[]): JobListResponse {
  return {
    jobs: ids.map((id) => ({
      job_id: id, job_group_id: groupId, name: `job ${id}`, state: 'Success', start_time: null, end_time: null,
      latest_attempt_duration: null, exit_code: 0, cost: null, attempts: null, parent_ids: null, parent_ids_truncated: null,
    })),
    include: ['exit_code'],
    pagination: {
      first_job_id: ids[0] ?? null, last_job_id: ids[ids.length - 1] ?? null, next_page: null, previous_page: null,
      page_end_reason: 'boundary', scan_range: { min: 1, max: 10, stable_below_job_id: 11 }, total_jobs: null,
    },
  };
}

function ok(body: unknown) {
  return Promise.resolve({ ok: true, status: 200, headers: new Headers(), text: () => Promise.resolve(JSON.stringify(body)) });
}

let fetchMock: ReturnType<typeof vi.fn>;

function requested(): string[] {
  return fetchMock.mock.calls.map(([u]) => {
    const url = new URL(u as string, 'http://localhost');
    return url.pathname.endsWith('/job-list') ? `job-list ${url.searchParams.get('job_group_ids')}` : url.pathname;
  });
}

beforeEach(() => {
  fetchMock = vi.fn((u: string) => {
    const url = new URL(u, 'http://localhost');
    if (url.pathname.endsWith('/job-groups/0/job-groups')) return ok({ job_groups: [group(1, 'align'), group(2)] });
    if (url.pathname.endsWith('/job-groups')) return ok({ job_groups: [] });
    const gid = Number(url.searchParams.get('job_group_ids'));
    return ok(gid === 0 ? jobs(0, [1]) : jobs(gid, [gid * 10, gid * 10 + 1]));
  });
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderTree() {
  return renderWithClient(
    <JobGroupTree api={createHailApi('/batch')} basePath="/batch" batchId="7" root={group(0)} refetchInterval={false} />,
  );
}

describe('JobGroupTree', () => {
  it('opens the root, showing its sub-groups and its own jobs', async () => {
    renderTree();
    expect(await screen.findByText('align')).toBeTruthy();
    expect(screen.getByText('Job group 2')).toBeTruthy();
    expect(await screen.findByText('job 1')).toBeTruthy();
  });

  it("loads a sub-group's own jobs and children only when it's expanded", async () => {
    renderTree();
    await screen.findByText('align');
    expect(requested()).not.toContain('job-list 1');

    fireEvent.click(screen.getByText('align'));
    expect(await screen.findByText('job 10')).toBeTruthy();
    expect(screen.getByText('job 11')).toBeTruthy();
    await waitFor(() => { expect(requested()).toContain('/batch/api/v1alpha/batches/7/job-groups/1/job-groups'); });

    const params = fetchMock.mock.calls
      .map(([u]) => new URL(u as string, 'http://localhost').searchParams)
      .find((p) => p.get('job_group_ids') === '1');
    expect(params?.get('recursive')).toBe('false');
    expect(params?.get('limit')).toBe('50');
    expect(requested()).not.toContain('job-list 2');
  });
});
