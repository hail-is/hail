import { describe, it, expect } from 'vitest';
import type { BillingProject, BillingRecord } from '../../shared/batchApi';
import { explicitlyManagedQuotes, groupSpend, memberBillingProjects, scopeRecords, tabLabel } from './spend';

function rec(quote: string, bp: string, user: string, spent: number): BillingRecord {
  return { quote_name: quote, billing_project: bp, user, total_spent: spent };
}

function bp(name: string, quote: string, users: string[], userRoles: BillingProject['user_roles']): BillingProject {
  return {
    billing_project: name, status: 'open', users, user_roles: userRoles, limit: null, quote_id: 1,
    quote_name: quote, can_view_quote: true, remaining: null, accrued_cost: 0, description: null,
  };
}

const records = [
  rec('q1', 'bp1', 'alice', 1),
  rec('q1', 'bp1', 'bob', 2),
  rec('q1', 'bp2', 'alice', 4),
  rec('q2', 'bp3', 'bob', 8),
];

describe('groupSpend', () => {
  it('sums over the given dimensions, sorted by key', () => {
    expect(groupSpend(records, ['quote'])).toEqual([
      { keys: ['q1'], cost: 7 },
      { keys: ['q2'], cost: 8 },
    ]);
    expect(groupSpend(records, ['quote', 'user'])).toEqual([
      { keys: ['q1', 'alice'], cost: 5 },
      { keys: ['q1', 'bob'], cost: 2 },
      { keys: ['q2', 'bob'], cost: 8 },
    ]);
  });
});

describe('tabLabel', () => {
  it('joins dimension names', () => {
    expect(tabLabel(['user'])).toBe('By User');
    expect(tabLabel(['bp', 'user'])).toBe('By Billing Project and User');
    expect(tabLabel(['quote', 'bp', 'user'])).toBe('By Quote, Billing Project and User');
  });
});

describe('roles', () => {
  // alice is a member of bp1 and manages q2; bob is a member of bp3 only. A billing project named
  // like a quote must not make its members look like quote managers.
  const bps = [
    bp('bp1', 'q1', ['alice'], [{ user: 'alice', roles: ['bp1:member'] }, { user: 'carol', roles: ['q1:owner'] }]),
    bp('bp3', 'q2', ['bob'], [{ user: 'bob', roles: ['bp3:member'] }, { user: 'alice', roles: ['q2:manager'] }]),
    bp('q1', 'q1', ['bob'], [{ user: 'bob', roles: ['q1:member'] }]),
  ];

  it('finds explicitly managed quotes', () => {
    expect(explicitlyManagedQuotes(bps, 'alice')).toEqual(new Set(['q2']));
    expect(explicitlyManagedQuotes(bps, 'bob')).toEqual(new Set());
    expect(explicitlyManagedQuotes(bps, 'carol')).toEqual(new Set(['q1']));
  });

  it('finds actual memberships', () => {
    expect(memberBillingProjects(bps, 'alice')).toEqual(new Set(['bp1']));
    expect(memberBillingProjects(bps, 'carol')).toEqual(new Set());
  });

  it('scopes records per mode', () => {
    const managed = explicitlyManagedQuotes(bps, 'alice');
    const member = memberBillingProjects(bps, 'alice');
    expect(scopeRecords(records, 'global', 'alice', managed, member)).toHaveLength(4);
    expect(scopeRecords(records, 'quote-manager', 'alice', managed, member)).toEqual([records[3]]);
    expect(scopeRecords(records, 'member', 'alice', managed, member)).toEqual([records[0], records[1]]);
    expect(scopeRecords(records, 'just-me', 'alice', managed, member)).toEqual([records[0], records[2]]);
  });
});
