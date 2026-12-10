import { describe, it, expect } from 'vitest';
import { compareCells, exceedsInCents } from './fmt';

describe('compareCells', () => {
  it('sorts names as strings even when they look like dollar amounts', () => {
    const names = ['$3', 'alpha', '$20'];
    const asc = [...names].sort((a, b) => compareCells(a, b, false));
    expect([...names].reverse().sort((a, b) => compareCells(a, b, false))).toEqual(asc);
    expect(asc).toEqual(['$20', '$3', 'alpha']);
  });

  it('sorts costs numerically, with <$0.01 above $0', () => {
    const costs = ['$1,200.00', '$0', '<$0.01', '$3.50'];
    expect(costs.sort((a, b) => compareCells(a, b, true))).toEqual(['$0', '<$0.01', '$3.50', '$1,200.00']);
  });
});

describe('exceedsInCents', () => {
  it('accepts an exact-cent amount that float subtraction puts just over the cap', () => {
    expect(0.3 - 0.1 < 0.2).toBe(true);
    expect(exceedsInCents(0.2, 0.3 - 0.1)).toBe(false);
  });

  it('rejects an amount a cent over the cap', () => {
    expect(exceedsInCents(0.21, 0.3 - 0.1)).toBe(true);
  });
});
