import { describe, it, expect } from 'vitest';
import { batchQueryKeys } from './batchApi';
import type { JobListEntry, JobState } from './batchApi';
import { createTestQueryClient } from './testQueryClient';
import { refreshJobsAfterCompletion } from './refreshOnBatchComplete';

function job(id: number, state: JobState): JobListEntry {
  return {
    job_id: id, job_group_id: 0, name: null, state, start_time: null, end_time: null, latest_attempt_duration: null,
    exit_code: null, cost: null, attempts: null, parent_ids: null, parent_ids_truncated: null,
  };
}

describe('refreshJobsAfterCompletion', () => {
  it('invalidates job lists, job groups, the block range and unfinished or still-open blocks, but not finished blocks or other batches', async () => {
    const client = createTestQueryClient();
    const params = { recursive: true };
    const keys = {
      count: batchQueryKeys.jobList(7, { recursive: true, limit: 0 }),
      range: batchQueryKeys.jobListBlock(7, params, 'range'),
      running: batchQueryKeys.jobListBlock(7, params, 1001),
      finished: batchQueryKeys.jobListBlock(7, params, 1),
      openAllDone: batchQueryKeys.jobListBlock(7, params, 2001),
      otherBatch: batchQueryKeys.jobList(8, { recursive: true, limit: 0 }),
      groupChildren: batchQueryKeys.groupChildren(7, 0),
      groupTree: batchQueryKeys.groupTree(7),
      onePage: batchQueryKeys.jobList(7, { recursive: true, limit: 50 }),
      multiWindowPage: batchQueryKeys.jobList(7, { recursive: true, limit: 50, filter: { field: 'name', op: 'contains', value: 'x' } }),
    };
    client.setQueryData(keys.count, {});
    client.setQueryData(keys.range, { jobs: [] });
    client.setQueryData(keys.running, { jobs: [job(1001, 'Running')], stableBelow: 2001 });
    client.setQueryData(keys.finished, { jobs: [job(1, 'Success')], stableBelow: 2001 });
    // Its jobs have all finished, but the block reaches past stableBelow, so it could still gain jobs.
    client.setQueryData(keys.openAllDone, { jobs: [job(2001, 'Success')], stableBelow: 2500 });
    client.setQueryData(keys.otherBatch, {});
    client.setQueryData(keys.groupChildren, { groups: [], truncated: false });
    client.setQueryData(keys.groupTree, { groups: [], truncated: false });
    client.setQueryData(keys.onePage, { pages: [{}], pageParams: [{}] });
    client.setQueryData(keys.multiWindowPage, { pages: [{}, {}], pageParams: [{}, {}] });

    await refreshJobsAfterCompletion(client, 7);

    const invalidated = (key: readonly unknown[]) => client.getQueryState(key)?.isInvalidated;
    expect(invalidated(keys.count)).toBe(true);
    expect(invalidated(keys.range)).toBe(true);
    expect(invalidated(keys.running)).toBe(true);
    expect(invalidated(keys.finished)).toBe(false);
    expect(invalidated(keys.openAllDone)).toBe(true);
    expect(invalidated(keys.otherBatch)).toBe(false);
    expect(invalidated(keys.groupChildren)).toBe(true);
    expect(invalidated(keys.groupTree)).toBe(true);
    expect(invalidated(keys.onePage)).toBe(true);
    expect(invalidated(keys.multiWindowPage)).toBe(true);
  });
});
