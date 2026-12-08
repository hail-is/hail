import type { BillingProject, BillingRecord } from '../../shared/batchApi';

// Who the billing page is showing spend for. Each mode is offered only to callers it applies to.
export type Mode = 'global' | 'quote-manager' | 'member' | 'just-me';

export type Dim = 'quote' | 'bp' | 'user';

export const DIM_LABEL: Record<Dim, string> = { quote: 'Quote', bp: 'Billing Project', user: 'User' };
const DIM_CSV_COLUMN: Record<Dim, string> = { quote: 'quote_name', bp: 'billing_project', user: 'user' };

const QUOTE_TABS: Dim[][] = [
  ['quote'],
  ['quote', 'bp'],
  ['quote', 'user'],
  ['quote', 'bp', 'user'],
];

export const MODE_TABS: Record<Mode, Dim[][]> = {
  'global': [...QUOTE_TABS, ['user']],
  'quote-manager': QUOTE_TABS,
  'member': [['bp']],
  'just-me': [['bp', 'user']],
};

// The tab each mode opens on.
export const MODE_DEFAULT_TAB: Record<Mode, Dim[]> = {
  'global': ['quote', 'bp'],
  'quote-manager': ['quote', 'bp'],
  'member': ['bp'],
  'just-me': ['bp', 'user'],
};

export function tabKey(dims: Dim[]): string {
  return dims.join('+');
}

// "By Quote, Billing Project and User"
export function tabLabel(dims: Dim[]): string {
  const labels = dims.map((d) => DIM_LABEL[d]);
  const last = labels.pop();
  return `By ${labels.length > 0 ? `${labels.join(', ')} and ` : ''}${last ?? ''}`;
}

export function csvColumns(dims: Dim[]): string[] {
  return [...dims.map((d) => DIM_CSV_COLUMN[d]), 'total_spent'];
}

function dimValue(r: BillingRecord, d: Dim): string {
  switch (d) {
    case 'quote': return r.quote_name;
    case 'bp': return r.billing_project;
    case 'user': return r.user;
  }
}

export interface SpendRow {
  keys: string[];
  cost: number;
}

// Sums the per-(billing project, user) records over the given dimensions, sorted by key.
export function groupSpend(records: BillingRecord[], dims: Dim[]): SpendRow[] {
  const acc = new Map<string, SpendRow>();
  for (const r of records) {
    const keys = dims.map((d) => dimValue(r, d));
    const id = keys.join('\u0000');
    const row = acc.get(id);
    if (row === undefined) acc.set(id, { keys, cost: r.total_spent });
    else row.cost += r.total_spent;
  }
  return [...acc.values()].sort((a, b) => {
    for (let i = 0; i < a.keys.length; i++) {
      const cmp = a.keys[i].localeCompare(b.keys[i]);
      if (cmp !== 0) return cmp;
    }
    return 0;
  });
}

// Quotes the user is explicitly an owner or manager of. `GET /quotes` can't tell this for a global
// billing manager (it returns every quote), so read the user's own roles on each billing project.
// Quotes with no billing projects are missed, but they have no spend either.
export function explicitlyManagedQuotes(bps: BillingProject[], username: string): Set<string> {
  const quotes = new Set<string>();
  for (const bp of bps) {
    const mine = bp.user_roles.find((ur) => ur.user === username);
    if (mine?.roles.some((role) => role.endsWith(':owner') || role.endsWith(':manager'))) {
      quotes.add(bp.quote_name);
    }
  }
  return quotes;
}

// Billing projects the user is actually a member of, not ones they see as a quote or global billing manager.
export function memberBillingProjects(bps: BillingProject[], username: string): Set<string> {
  return new Set(bps.filter((bp) => bp.users.includes(username)).map((bp) => bp.billing_project));
}

export function scopeRecords(
  records: BillingRecord[],
  mode: Mode,
  username: string,
  managedQuotes: Set<string>,
  memberBps: Set<string>,
): BillingRecord[] {
  switch (mode) {
    case 'global': return records;
    case 'quote-manager': return records.filter((r) => managedQuotes.has(r.quote_name));
    case 'member': return records.filter((r) => memberBps.has(r.billing_project));
    case 'just-me': return records.filter((r) => r.user === username);
  }
}
