import { describe, it, expect } from 'vitest';
import type { JobListAttempt, JobListEntry, JobState } from '../../shared/batchApi';
import { buildTimingRows } from './JobTimingChart';

function attempt(start: number | null, end: number | null, reason: string | null = null): JobListAttempt {
  return { attempt_id: `a${start}`, instance_name: null, start_time: start, end_time: end, reason, cost_per_hour: 0.5 };
}

function job(id: number, state: JobState, attempts: JobListAttempt[], name: string | null = `job ${id}`): JobListEntry {
  return {
    job_id: id, job_group_id: 0, name, state, start_time: null, end_time: null, latest_attempt_duration: null,
    exit_code: null, cost: null, attempts, parent_ids: null, parent_ids_truncated: null,
  };
}

describe('buildTimingRows', () => {
  const jobs = [
    job(2, 'Success', [attempt(5000, 9000), attempt(1000, 3000)]),
    job(1, 'Running', [attempt(2000, null)], null),
    job(3, 'Ready', []),
  ];

  it('gives each started job a row in order of first start, with a segment per attempt', () => {
    const rows = buildTimingRows(jobs, true, 10_000);
    expect(rows.map((r) => r.jobId)).toEqual([2, 1]);
    expect(rows[0].segments.map((s) => [s.startMs, s.endMs, s.outcome, s.reason])).toEqual([
      [1000, 3000, 'Retried', null],
      [5000, 9000, 'Success', null],
    ]);
    expect(rows[1].label).toBe('Job 1');
    // Still running: up to now.
    expect(rows[1].segments[0].endMs).toBe(10_000);
  });

  it('collapses attempts into one span per job', () => {
    const rows = buildTimingRows(jobs, false, 10_000);
    expect(rows[0].segments).toEqual([{ outcome: 'Success', reason: null, costPerHour: 0.5, startMs: 1000, endMs: 9000 }]);
  });

  it('labels a retried attempt with its own reason', () => {
    const rows = buildTimingRows([job(4, 'Failed', [attempt(1, 2, 'preempted'), attempt(3, 4)])], true, 10);
    expect(rows[0].segments[0]).toMatchObject({ outcome: 'Retried', reason: 'preempted' });
    expect(rows[0].segments[1]).toMatchObject({ outcome: 'Failed', reason: null });
  });
});
