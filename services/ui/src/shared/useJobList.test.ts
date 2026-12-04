import { describe, it, expect } from 'vitest';
import { scanProgress } from './useJobList';
import type { JobListPageLink, JobListPagination, JobListResponse } from './batchApi';

function chunk(n: number, overrides: Partial<JobListPagination>): JobListResponse {
  return {
    jobs: Array.from({ length: n }, () => ({})) as JobListResponse['jobs'],
    include: [],
    pagination: {
      first_job_id: null, last_job_id: null, next_page: null, previous_page: null, page_end_reason: 'scan_size',
      scan_range: { min: 1, max: 250_000, stable_below_job_id: 250_001 }, total_jobs: null,
      ...overrides,
    },
  };
}
const fwd = (id: number): JobListPageLink => ({ scan_start_job_id: id, scan_direction: 'forward' });
const back = (id: number): JobListPageLink => ({ scan_start_job_id: id, scan_direction: 'backward' });

describe('scanProgress', () => {
  it('counts from the page start to the last window\'s link, out of the ids left to the end of the batch', () => {
    expect(scanProgress([chunk(2, { next_page: fwd(60_001) }), chunk(3, { next_page: fwd(80_001) })], fwd(40_001), false))
      .toEqual({ direction: 'forward', found: 5, searched: 40_000, total: 210_000, stopped: false });
  });

  it('starts at the range minimum on the first page', () => {
    expect(scanProgress([chunk(0, { next_page: fwd(20_001) })], {}, false)).toMatchObject({ searched: 20_000, total: 250_000 });
  });

  it('mirrors for a backward page, from the range maximum when there is no start', () => {
    expect(scanProgress([chunk(1, { previous_page: back(230_000) })], { scan_direction: 'backward' }, true))
      .toEqual({ direction: 'backward', found: 1, searched: 20_000, total: 250_000, stopped: true });
  });

  it('counts nothing searched while the windows so far lay before the range', () => {
    const before = chunk(0, { next_page: fwd(20_001), scan_range: { min: 60_001, max: 250_000, stable_below_job_id: 250_001 } });
    expect(scanProgress([before], {}, false)).toMatchObject({ searched: 0, total: 190_000 });
  });

  it('is absent once there is nothing more to scan', () => {
    expect(scanProgress([chunk(3, { page_end_reason: 'boundary' })], {}, false)).toBeNull();
  });
});
