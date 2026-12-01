import { describe, it, expect } from 'vitest';
import { HailApiError } from './hailApiFetch';
import { retryDelayMs, shouldRetry } from './queryClient';

describe('shouldRetry', () => {
  it('never retries a 4xx', () => {
    expect(shouldRetry(0, new HailApiError('bad filter', 400, 'bad filter', null))).toBe(false);
    expect(shouldRetry(0, new HailApiError('no such group', 404, 'no such group', null))).toBe(false);
  });

  it('retries 5xx and network errors a bounded number of times', () => {
    const busy = new HailApiError('busy', 503, 'busy', 1000);
    expect(shouldRetry(0, busy)).toBe(true);
    expect(shouldRetry(2, busy)).toBe(true);
    expect(shouldRetry(3, busy)).toBe(false);
    expect(shouldRetry(0, new TypeError('Failed to fetch'))).toBe(true);
  });
});

describe('retryDelayMs', () => {
  it('honours Retry-After when the server sent one', () => {
    expect(retryDelayMs(2, new HailApiError('busy', 503, 'busy', 1000))).toBe(1000);
  });

  it('otherwise backs off exponentially, capped', () => {
    expect(retryDelayMs(0, new Error('x'))).toBe(1000);
    expect(retryDelayMs(2, new Error('x'))).toBe(4000);
    expect(retryDelayMs(10, new Error('x'))).toBe(30_000);
  });
});
