export function fmtDollars(v: number | null): string {
  if (v === null) return 'Unlimited';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function fmtCost(v: number): string {
  if (v === 0) return '$0';
  if (v < 0.01) return '<$0.01';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

// Inverse of fmtCost, for sorting.
function costSortVal(v: string): number {
  if (v.startsWith('<$')) return Number.EPSILON;
  return parseFloat(v.replace(/[$,]/g, '')) || 0;
}

// Only the cost column sorts numerically; dimension columns are names, which may themselves look like dollar amounts.
export function compareCells(a: string, b: string, numeric: boolean): number {
  return numeric ? costSortVal(a) - costSortVal(b) : a.localeCompare(b);
}

export function fmtTimestamp(ms: number | null | undefined): string {
  if (ms == null) return '';
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return String(ms);
  return d.toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric',
    hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

// Compared in whole cents, as the backend does, so float error can't reject an exact-cent amount.
export function exceedsInCents(amount: number, cap: number): boolean {
  return Math.round(amount * 100) > Math.round(cap * 100);
}
