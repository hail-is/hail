import { describe, it, expect } from 'vitest';
import { jobListSearchParams } from './batchApi';

describe('jobListSearchParams', () => {
  it('always sends the group and recursive explicitly, and nothing it was not given', () => {
    expect(jobListSearchParams({ recursive: false }).toString()).toBe('job_group_ids=0&recursive=false');
  });

  it('encodes every parameter in the spec', () => {
    const search = jobListSearchParams({
      jobGroupIds: [3, 7],
      recursive: true,
      filter: { and: [{ field: 'state', op: 'in', value: ['Failed', 'Error'] }] },
      include: ['exit_code', 'total_jobs'],
      scanStartJobId: 1000,
      scanDirection: 'backward',
      limit: 0,
      maxScanSize: 1000,
    });
    expect(search.get('job_group_ids')).toBe('3,7');
    expect(search.get('recursive')).toBe('true');
    expect(JSON.parse(search.get('filter') ?? '')).toEqual({
      and: [{ field: 'state', op: 'in', value: ['Failed', 'Error'] }],
    });
    expect(search.get('include')).toBe('exit_code,total_jobs');
    expect(search.get('scan_start_job_id')).toBe('1000');
    expect(search.get('scan_direction')).toBe('backward');
    // limit=0 is meaningful (metadata only), so it must not be dropped as falsy.
    expect(search.get('limit')).toBe('0');
    expect(search.get('max_scan_size')).toBe('1000');
  });

  it('omits an empty include list rather than sending include=', () => {
    expect(jobListSearchParams({ recursive: true, include: [] }).has('include')).toBe(false);
  });
});
