import { useState, useRef, useEffect } from 'react';
import type { BillingProject, BillingRecord } from '../../shared/batchApi';
import { createHailApi } from '../../shared/batchApi';
import { userFacingErrorMessage } from '../../shared/hailApiFetch';
import { compareCells, fmtCost } from './fmt';
import { ErrorBanner, SortTh } from './shared';
import {
  type Dim, type Mode, type SpendRow,
  dimLabel, modeTabs, modeDefaultTab, tabKey, tabLabel, csvColumns, groupSpend, explicitlyManagedQuotes, memberBillingProjects, scopeRecords,
} from './spend';

interface Props {
  basePath: string;
  isGlobalBm: boolean;
  username: string;
  initialStart: string;
  initialEnd: string;
}

function csvEscape(val: string): string {
  if (val.includes(',') || val.includes('"') || val.includes('\n')) {
    return `"${val.replace(/"/g, '""')}"`;
  }
  return val;
}

function spendContext(mode: Mode): string {
  switch (mode) {
    case 'global': return 'All spend';
    case 'quote-manager': return 'Across the quotes you manage';
    case 'member': return "In the billing projects you're a member of";
    case 'just-me': return 'Your personal spend';
  }
}

// The detail goes on a second line; the buttons are fixed at two lines high so they don't jump as counts load in.
function modeLabel(mode: Mode, nQuotes: number, nBps: number): [string, string] {
  switch (mode) {
    case 'global': return ['A global billing manager', ''];
    case 'quote-manager': return ['A quote manager', `(of ${nQuotes} quotes)`];
    case 'member': return ['A member', `(of ${nBps} billing projects)`];
    case 'just-me': return ['Just me', ''];
  }
}

// Names are user-chosen; a leading formula character would otherwise be evaluated when the CSV is opened in a spreadsheet.
function neutralizeFormula(val: string): string {
  return /^[=+\-@\t\r\n]/.test(val) ? `'${val}` : val;
}

function toCsv(rows: string[][], columns: string[]): string {
  const lines = [columns.join(',')];
  for (const row of rows) {
    lines.push(row.map(csvEscape).join(','));
  }
  return lines.join('\n');
}

// The billing API expects MM/DD/YYYY and silently returns no records for anything it can't parse.
function isValidMmddyyyy(s: string): boolean {
  const m = /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/.exec(s);
  if (m === null) return false;
  const [month, day, year] = [parseInt(m[1], 10), parseInt(m[2], 10), parseInt(m[3], 10)];
  const d = new Date(year, month - 1, day);
  return d.getFullYear() === year && d.getMonth() === month - 1 && d.getDate() === day;
}

function mmddyyyyToIso(s: string): string {
  const [mm, dd, yyyy] = s.split('/');
  return `${yyyy}-${mm.padStart(2, '0')}-${dd.padStart(2, '0')}`;
}

function todayIso(): string {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
}

function firstOfMonthIso(): string {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-01`;
}

function firstOfMonthMmDdYyyy(): string {
  const now = new Date();
  return `${String(now.getMonth() + 1).padStart(2, '0')}/01/${now.getFullYear()}`;
}

function buildCsv(
  rows: SpendRow[],
  dims: Dim[],
  appliedStart: string,
  appliedEnd: string,
): { csv: string; filename: string } {
  const startIso = appliedStart ? mmddyyyyToIso(appliedStart) : firstOfMonthIso();
  const endIso = appliedEnd ? mmddyyyyToIso(appliedEnd) : todayIso();
  const csv = toCsv(rows.map((r) => [...r.keys.map(neutralizeFormula), String(r.cost)]), csvColumns(dims));
  return { csv, filename: `Hail billing export ${startIso} to ${endIso} ${tabLabel(dims).toLowerCase()}.csv` };
}

function TabButton({ label, active, onClick }: { label: string; active: boolean; onClick: () => void }) {
  return (
    <button type="button"
      onClick={onClick}
      className={`px-4 pt-4 pb-2 text-lg hover:opacity-100 hover:cursor-pointer border-black ${active ? 'border-b opacity-100' : 'opacity-50'}`}
    >
      {label}
    </button>
  );
}

function ClipboardIcon() {
  return (
    <svg aria-hidden="true" xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
    </svg>
  );
}

function DownloadIcon() {
  return (
    <svg aria-hidden="true" xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
      <polyline points="7 10 12 15 17 10"></polyline>
      <line x1="12" y1="15" x2="12" y2="3"></line>
    </svg>
  );
}

function SortableTable({ rows, columns, numericCol }: { rows: string[][]; columns: string[]; numericCol: number }) {
  const [sortCol, setSortCol] = useState(0);
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');

  const cell = (row: string[], col: number) => row.at(col) ?? '';

  const handleSort = (col: number) => {
    if (sortCol === col) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else {
      setSortCol(col);
      setSortDir(col === numericCol ? 'desc' : 'asc');
    }
  };

  const sorted = [...rows].sort((a, b) => {
    const cmp = compareCells(cell(a, sortCol), cell(b, sortCol), sortCol === numericCol);
    return sortDir === 'asc' ? cmp : -cmp;
  });

  return (
    <table className="w-full overflow-auto">
      <thead>
        <tr className="border-b bg-slate-50">
          {columns.map((col, i) => (
            <SortTh key={col} label={col} sortKey={i} current={sortCol} dir={sortDir} onSort={handleSort} />
          ))}
        </tr>
      </thead>
      <tbody>
        {sorted.map((row) => (
          <tr key={row.join('\u0000')} className="border-y">
            {row.map((v, i) => <td key={columns.at(i)} className="p-2">{v}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function BillingPage({ basePath, isGlobalBm, username, initialStart, initialEnd }: Props) {
  const api = useRef(createHailApi(basePath)).current;
  const initialStartVal = initialStart || firstOfMonthMmDdYyyy();
  const [start, setStart] = useState(initialStartVal);
  const [end, setEnd] = useState(initialEnd);
  const [appliedStart, setAppliedStart] = useState(initialStartVal);
  const [appliedEnd, setAppliedEnd] = useState(initialEnd);
  const [records, setRecords] = useState<BillingRecord[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Until the user picks one, the first mode and tab that apply to them.
  const [chosenMode, setChosenMode] = useState<Mode | null>(null);
  const [chosenTab, setChosenTab] = useState<string | null>(null);
  const [exportStatus, setExportStatus] = useState('');
  const exportStatusTimeout = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [bps, setBps] = useState<BillingProject[] | null>(null);
  const [bpsError, setBpsError] = useState<string | null>(null);

  const isDirty = start !== appliedStart || end !== appliedEnd;

  const fetchData = async (startVal: string, endVal: string) => {
    if (!isValidMmddyyyy(startVal) || (endVal !== '' && !isValidMmddyyyy(endVal))) {
      setError('Dates must be valid and in MM/DD/YYYY format.');
      return;
    }
    if (endVal !== '' && mmddyyyyToIso(startVal) > mmddyyyyToIso(endVal)) {
      setError('Start must not be after End.');
      return;
    }
    setLoading(true);
    setError(null);
    setRecords(null);
    try {
      const data = await api.getBilling({ start: startVal, end: endVal });
      setRecords(data);
      setAppliedStart(startVal);
      setAppliedEnd(endVal);
    } catch (e) {
      setError(userFacingErrorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void fetchData(start, end);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadBps = () => {
    setBpsError(null);
    api.getBillingProjects()
      .then(setBps)
      .catch((e: unknown) => {
        // Fall back to personal spend only, but say so: a failed load is not evidence of having no billing roles.
        setBps((prev) => prev ?? []);
        setBpsError(userFacingErrorMessage(e));
      });
  };

  useEffect(() => {
    loadBps();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api]);

  const handleApply = async (e: React.FormEvent) => {
    e.preventDefault();
    await fetchData(start, end);
  };

  const handleUndo = () => {
    setStart(appliedStart);
    setEnd(appliedEnd);
  };

  const managedQuotes = explicitlyManagedQuotes(bps ?? [], username);
  const memberBps = memberBillingProjects(bps ?? [], username);

  const availableModes: Mode[] = [
    ...(isGlobalBm ? ['global' as const] : []),
    ...(managedQuotes.size > 0 ? ['quote-manager' as const] : []),
    ...(memberBps.size > 0 ? ['member' as const] : []),
    'just-me' as const,
  ];
  const mode = chosenMode !== null && availableModes.includes(chosenMode) ? chosenMode : availableModes[0];
  const tabs = modeTabs(mode);
  const tabKeyToShow = chosenTab ?? tabKey(modeDefaultTab(mode));
  const dims = tabs.find((t) => tabKey(t) === tabKeyToShow) ?? tabs[0];

  const handleModeChange = (newMode: Mode) => {
    setChosenMode(newMode);
    setChosenTab(null);
  };

  const activeRecords = records ? scopeRecords(records, mode, username, managedQuotes, memberBps) : null;
  const totalCost = activeRecords ? fmtCost(activeRecords.reduce((s, r) => s + r.total_spent, 0)) : null;

  // "Just me" always shows the user's own row, even with no spend.
  const spendRows: SpendRow[] = activeRecords
    ? (() => {
        const rows = groupSpend(activeRecords, dims);
        if (mode === 'just-me' && rows.length === 0) {
          return [{ keys: dims.map((d) => (d === 'user' ? username : '')), cost: 0 }];
        }
        return rows;
      })()
    : [];

  const doExport = (action: 'download' | 'copy') => {
    if (!activeRecords) return;
    const { csv, filename } = buildCsv(spendRows, dims, appliedStart, appliedEnd);

    if (action === 'download') {
      const blob = new Blob([csv], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showExportStatus('✓ Done');
    } else {
      navigator.clipboard.writeText(csv).then(() => { showExportStatus('✓ Done'); }).catch(() => { showExportStatus('Failed'); });
    }
  };

  const showExportStatus = (msg: string) => {
    setExportStatus(msg);
    if (exportStatusTimeout.current) clearTimeout(exportStatusTimeout.current);
    exportStatusTimeout.current = setTimeout(() => { setExportStatus(''); }, 1500);
  };

  const context = `${spendContext(mode)}, ${appliedStart} – ${appliedEnd || 'today'}`;

  return (
    <div className="flex flex-wrap justify-around items-start md:mt-16">
      {/* LEFT: Settings */}
      <div className="lg:basis-1/3">
        <h1 className="text-2xl font-light mb-4">Billing</h1>


        <form onSubmit={(e) => void handleApply(e)}>
          <div className="flex flex-wrap justify-between space-y-2 items-end">
            <div className="flex flex-col">
              <label className="mb-1" htmlFor="billing-start">Start</label>
              <input
                id="billing-start"
                className="border rounded p-2"
                name="start"
                type="text"
                required
                value={start}
                onChange={(e) => { setStart(e.target.value); }}
                placeholder="MM/DD/YYYY"
              />
            </div>
            <div className="flex flex-col">
              <label className="mb-1" htmlFor="billing-end">End (inclusive)</label>
              <input
                id="billing-end"
                className="border rounded p-2"
                name="end"
                type="text"
                value={end}
                onChange={(e) => { setEnd(e.target.value); }}
                placeholder="MM/DD/YYYY (optional)"
              />
            </div>
            <div className="h-1/2 flex items-center gap-3">
              <button
                type="submit"
                disabled={loading}
                className="bg-blue-600 text-white px-4 py-2 rounded hover:bg-blue-700 disabled:opacity-50"
              >
                {loading ? 'Loading…' : 'Apply'}
              </button>
              {isDirty && (
                <button
                  type="button"
                  onClick={handleUndo}
                  className="text-sm text-zinc-500 hover:text-zinc-800 underline hover:cursor-pointer"
                >
                  Undo changes
                </button>
              )}
            </div>
          </div>
        </form>

        <div className="mt-6">
          <p className="text-sm text-zinc-500 mb-2">View spending as:</p>
          {/* Which options apply is known once the billing projects load; until then, hold their space. */}
          <div className={`flex h-14 rounded overflow-hidden ${bps !== null ? 'border border-zinc-300' : ''}`}>
            {bps !== null && availableModes.map((m, i) => {
              const [line1, line2] = modeLabel(m, managedQuotes.size, memberBps.size);
              return (
                <button
                  key={m}
                  type="button"
                  onClick={() => { handleModeChange(m); }}
                  className={`flex-1 px-4 flex flex-col items-center justify-center text-sm hover:cursor-pointer ${i > 0 ? 'border-l border-zinc-300' : ''} ${mode === m ? 'bg-blue-600 text-white' : 'bg-white text-zinc-600 hover:bg-zinc-50'}`}
                >
                  <span className="block">{line1}</span>
                  {line2 && <span className="block">{line2}</span>}
                </button>
              );
            })}
          </div>
        </div>

        <p className="text-zinc-500 text-balance py-8">
          Start must be a date in the format MM/DD/YYYY. End is an optional date in the format
          MM/DD/YYYY. Leave End empty to include currently running batches. If End is not empty,
          then no currently running batches are included. All dates search for batches that have
          completed within that time interval (inclusive).
        </p>
      </div>

      {/* RIGHT: Results */}
      <div className={`bg-slate-100 border rounded overflow-hidden lg:basis-1/2 transition-opacity ${isDirty && !loading ? 'opacity-40 pointer-events-none' : ''}`}>
        {error && <ErrorBanner message={error} />}
        {bpsError && (
          <div className="bg-amber-50 border border-amber-200 text-amber-800 px-4 py-2 rounded text-sm m-4 flex items-center gap-3">
            <span>Couldn&apos;t load your billing projects, so some views may be missing: {bpsError}</span>
            <button type="button" onClick={loadBps} className="ml-auto underline hover:text-amber-950">Retry</button>
          </div>
        )}

        {loading && (
          <div className="flex items-center justify-center p-12">
            <span className="text-3xl font-light text-sky-600">Loading&hellip;</span>
          </div>
        )}

        {!loading && records && bps && (
          <>
            <div className="m-4 p-4 bg-white border rounded">
              <p className="text-xs text-zinc-400 uppercase tracking-wide font-medium mb-1">Total spend</p>
              <p className="text-zinc-400 text-sm mb-2">{context}</p>
              <p className="text-2xl font-bold">{totalCost}</p>
            </div>

            <div className="bg-white">
              <div className="flex border-b text-lg flex-wrap items-center">
                {tabs.map((t) => (
                  <TabButton key={tabKey(t)} label={tabLabel(t)} active={t === dims} onClick={() => { setChosenTab(tabKey(t)); }} />
                ))}
                <div className="ml-auto flex items-center gap-1 px-3 pb-1">
                  {exportStatus && <span className="text-sm text-zinc-400">{exportStatus}</span>}
                  <button type="button"
                    onClick={() => { doExport('copy'); }}
                    title="Copy to clipboard"
                    aria-label="Copy to clipboard"
                    className="p-2 text-zinc-400 hover:text-zinc-700 hover:cursor-pointer"
                  >
                    <ClipboardIcon />
                  </button>
                  <button type="button"
                    onClick={() => { doExport('download'); }}
                    title="Download CSV"
                    aria-label="Download CSV"
                    className="p-2 text-zinc-400 hover:text-zinc-700 hover:cursor-pointer"
                  >
                    <DownloadIcon />
                  </button>
                </div>
              </div>

              <SortableTable
                key={tabKey(dims)}
                rows={spendRows.map((r) => [...r.keys.map((k) => k || '—'), fmtCost(r.cost) || '$0'])}
                columns={[...dims.map(dimLabel), 'Cost']}
                numericCol={dims.length}
              />
            </div>
          </>
        )}

        {!loading && !records && !error && (
          <div className="p-8 text-slate-500 text-sm">No results.</div>
        )}
      </div>
    </div>
  );
}
