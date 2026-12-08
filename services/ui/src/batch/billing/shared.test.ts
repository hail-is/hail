import { describe, it, expect } from 'vitest';
import type { BillingProject, QuoteSummary } from '../../shared/batchApi';
import { quoteRows } from './shared';

function quote(id: number, name: string): QuoteSummary {
  return {
    id, name, state: 'open', quote_number: null, cost_object: 'CO', authorized_amount: 1000,
    pi_name: null, pm_designee: null, description: null, time_created: 1767225600000,
  };
}

function bp(name: string, quoteId: number, accruedCost: number, limit: number | null): BillingProject {
  return {
    billing_project: name, status: 'open', users: [], user_roles: [], limit, quote_id: quoteId,
    quote_name: `q${quoteId}`, can_view_quote: true, remaining: null, accrued_cost: accruedCost, description: null,
  };
}

describe('quoteRows', () => {
  it('sums spend and limits of each quote\'s billing projects', () => {
    const rows = quoteRows([quote(1, 'a'), quote(2, 'b')], [bp('x', 1, 10, 100), bp('y', 1, 5, 50), bp('z', 2, 7, 20)]);
    expect(rows.map(({ name, spent, allocated }) => ({ name, spent, allocated }))).toEqual([
      { name: 'a', spent: 15, allocated: 150 },
      { name: 'b', spent: 7, allocated: 20 },
    ]);
  });

  it('gives zero totals to a quote with no billing projects', () => {
    expect(quoteRows([quote(1, 'a')], [])).toMatchObject([{ name: 'a', spent: 0, allocated: 0 }]);
  });

  it('counts a billing project with no limit as allocating nothing', () => {
    expect(quoteRows([quote(1, 'a')], [bp('x', 1, 3, null)])).toMatchObject([{ spent: 3, allocated: 0 }]);
  });

  it('ignores billing projects under quotes not in the list', () => {
    expect(quoteRows([quote(1, 'a')], [bp('x', 2, 9, 90)])).toMatchObject([{ spent: 0, allocated: 0 }]);
  });

  it('keeps the quote\'s own fields', () => {
    expect(quoteRows([quote(1, 'a')], [])[0]).toMatchObject({ id: 1, cost_object: 'CO', authorized_amount: 1000 });
  });
});
