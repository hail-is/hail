import { useState, useEffect } from 'react';
import type { Batch } from '../../shared/batchApi';
import { costByCategory, hasFieldTerm, jobCountBreakdown, withFieldTerm } from './batchModels';
import { BatchStateIcon } from './StateIcon';
import { BatchActionDialog, type BatchAction } from './BatchActionDialog';
import { CostDisplay } from './CostDisplay';
import { HoverTip } from './HoverTip';
import { RelativeTime } from './RelativeTime';
import { AutoRefreshBar } from '../../shared/AutoRefreshBar';
import { SegmentedBar } from '../../shared/SegmentedBar';
import { SpinnerIcon } from '../../shared/SpinnerIcon';
import { QueryBuilder } from '../../shared/QueryBuilder';
import { batchQueryFields } from '../../shared/queryFields';
import { qLineSyntax } from '../../shared/querySyntax';
import { defaultBatchQuery, useBatchList } from '../hooks/useBatchList';
import { disableReactUi } from '../../shared/reactUiCookie';
import { formatDuration } from '../../shared/timeUtils';

interface Props {
  basePath: string;
  username: string;
}

function useNow(intervalMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => { setNow(Date.now()); }, intervalMs);
    return () => { clearInterval(id); };
  }, [intervalMs]);
  return now;
}

function parseIso(iso: string | null | undefined): number | null {
  if (iso == null) return null;
  const ms = Date.parse(iso);
  return Number.isNaN(ms) ? null : ms;
}

function stateLabel(batch: Batch): { label: string; color: string } {
  const finished = batch.n_jobs === batch.n_completed;
  switch (batch.state) {
    case 'open': return { label: 'Open', color: 'text-zinc-500' };
    case 'success': return { label: 'Success', color: 'text-green-700' };
    case 'failure': return { label: batch.complete ? 'Failed' : 'Failing', color: 'text-red-700' };
    case 'cancelled': return { label: finished ? 'Cancelled' : 'Cancelling', color: 'text-yellow-700' };
    default: return { label: 'Running', color: 'text-sky-700' };
  }
}

function BatchStatus({ batch }: { batch: Batch }): JSX.Element {
  const { label, color } = stateLabel(batch);
  return (
    <span className={`inline-flex items-center gap-1 text-sm ${color}`}>
      <span className="inline-flex w-4 justify-center">
        <BatchStateIcon state={batch.state} nJobs={batch.n_jobs} nCompleted={batch.n_completed} />
      </span>
      {label}
    </span>
  );
}

function JobCounts({ batch }: { batch: Batch }): JSX.Element {
  const breakdown = jobCountBreakdown(batch);
  const tip = (
    <table>
      <tbody>
        {breakdown.map(({ label, count }) => (
          <tr key={label}>
            <td className="pr-3">{label}</td>
            <td className="text-right tabular-nums">{count.toLocaleString()}</td>
          </tr>
        ))}
        <tr className="border-t border-zinc-600">
          <td className="pr-3">total</td>
          <td className="text-right tabular-nums">{batch.n_jobs.toLocaleString()}</td>
        </tr>
      </tbody>
    </table>
  );
  return (
    <HoverTip tip={tip} className="block pr-4 cursor-help">
      <SegmentedBar
        className="h-1.5 w-full"
        total={batch.n_jobs}
        segments={[
          [batch.n_succeeded, 'bg-green-500', 'succeeded'],
          [batch.n_failed, 'bg-red-500', 'failed'],
          [batch.n_cancelled, 'bg-yellow-400', 'cancelled'],
        ]}
      />
      <span className="mt-0.5 flex justify-between gap-2 text-sm text-zinc-600 tabular-nums whitespace-nowrap">
        <span>{batch.n_completed.toLocaleString()} / {batch.n_jobs.toLocaleString()}</span>
        <span className="truncate">
          {batch.n_failed > 0 && <span className="text-red-700">{batch.n_failed.toLocaleString()} failed</span>}
          {batch.n_failed > 0 && batch.n_cancelled > 0 && ', '}
          {batch.n_cancelled > 0 && <span className="text-yellow-700">{batch.n_cancelled.toLocaleString()} cancelled</span>}
        </span>
      </span>
    </HoverTip>
  );
}

// A cell value with hover buttons to narrow the query to it, or to exclude it.
function TermFilterButton({ field, value, q, onSearch }: {
  field: string;
  value: string;
  q: string;
  onSearch: (_q: string) => void;
}): JSX.Element {
  const filteredIn = hasFieldTerm(q, field, value);
  const iconButton = 'material-symbols-outlined text-sm leading-none text-zinc-400 hover:text-sky-600';
  return (
    <span className="group flex max-w-full items-center gap-0.5 font-light">
      <span className={`truncate ${filteredIn ? 'text-zinc-800' : 'text-zinc-500'}`} title={value}>{value}</span>
      <span className="sr-only group-hover:not-sr-only group-hover:inline-flex group-focus-within:not-sr-only group-focus-within:inline-flex shrink-0 items-center">
        {!filteredIn && (
          <button
            type="button"
            onClick={() => { onSearch(withFieldTerm(q, field, value)); }}
            title={`Filter to ${field} = ${value}`}
            aria-label={`Filter to ${field} = ${value}`}
            className={iconButton}
          >
            filter_alt
          </button>
        )}
        <button
          type="button"
          onClick={() => { onSearch(withFieldTerm(q, field, value, '!=')); }}
          title={`Exclude ${field} = ${value}`}
          aria-label={`Exclude ${field} = ${value}`}
          className={iconButton}
        >
          filter_alt_off
        </button>
      </span>
    </span>
  );
}

// Each preset replaces the whole query, and shows as on while the query is exactly that preset —
// so All my batches is on at page load, since it's the default query.
function QuickFilters({ q, username, onSearch }: {
  q: string;
  username: string;
  onSearch: (_q: string) => void;
}): JSX.Element {
  const presets = [
    ...(username ? [
      { label: 'All my batches', query: defaultBatchQuery(username) },
      { label: 'My running batches', query: `${defaultBatchQuery(username)}\nstate = running` },
      { label: 'My failed batches', query: `${defaultBatchQuery(username)}\nstate = failure` },
    ] : []),
    { label: 'All running batches', query: 'state = running' },
  ];
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="text-sm text-zinc-500 mr-1">Quick filters:</span>
      {presets.map(({ label, query }) => {
        const active = q.trim() === query;
        return (
          <button
            type="button"
            key={label}
            aria-pressed={active}
            onClick={() => { onSearch(query); }}
            className={`text-xs px-2.5 py-0.5 rounded-full border transition-colors ${active ? 'bg-sky-500 border-sky-500 text-white' : 'border-zinc-300 text-zinc-500 hover:border-sky-400 hover:text-sky-600 bg-white'}`}
          >
            {label}
          </button>
        );
      })}
    </div>
  );
}

function RowActions({ batch, onCancel, onDelete }: {
  batch: Batch;
  onCancel: () => Promise<void>;
  onDelete: () => Promise<void>;
}): JSX.Element | null {
  // The action the dialog was opened for, so a refresh that completes the batch mid-confirmation
  // drops the dialog rather than turning a Cancel confirmation into a Delete.
  const [openFor, setOpenFor] = useState<BatchAction | null>(null);

  const action = batch.complete
    ? { kind: 'delete' as const, label: 'Delete', icon: 'delete', run: onDelete }
    : batch.state !== 'cancelled'
      ? { kind: 'cancel' as const, label: 'Cancel', icon: 'cancel', run: onCancel }
      : null;
  if (action == null) return null;

  return (
    <>
      <button
        type="button"
        onClick={() => { setOpenFor(action.kind); }}
        title={`${action.label} batch ${batch.id}`}
        aria-label={`${action.label} batch ${batch.id}`}
        className="text-zinc-400 hover:text-red-600"
      >
        <span aria-hidden="true" className="material-symbols-outlined text-lg leading-none">{action.icon}</span>
      </button>
      {openFor === action.kind && (
        <BatchActionDialog
          action={action.kind}
          batch={batch}
          onConfirm={action.run}
          onClose={() => { setOpenFor(null); }}
        />
      )}
    </>
  );
}

function CostCell({ batch }: { batch: Batch }): JSX.Element {
  const categories = batch.cost_breakdown ? costByCategory(batch.cost_breakdown).filter((c) => c.cost > 0) : [];
  if (categories.length === 0) return <span className="tabular-nums"><CostDisplay cost={batch.cost} /></span>;
  const tip = (
    <table>
      <tbody>
        {categories.map(({ resource, cost }) => (
          <tr key={resource}>
            <td className="pr-3">{resource}</td>
            <td className="text-right"><CostDisplay cost={cost} /></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
  return (
    <HoverTip tip={tip} align="right" className="inline-block tabular-nums">
      <span className="underline decoration-dotted decoration-zinc-300 cursor-help">
        <CostDisplay cost={batch.cost} />
      </span>
    </HoverTip>
  );
}

// Ticks on its own so that only running rows re-render each second, not the whole table.
function ElapsedDuration({ since }: { since: number }): JSX.Element {
  const now = useNow(1000);
  return (
    <span className="inline-flex items-center gap-1 text-sky-700" title="Elapsed so far">
      {formatDuration(now - since)}
      <SpinnerIcon className="h-3 w-3" />
    </span>
  );
}

function DurationCell({ batch }: { batch: Batch }): JSX.Element {
  if (batch.duration_ms != null) return <>{formatDuration(batch.duration_ms)}</>;
  const created = parseIso(batch.time_created);
  if (!batch.complete && created != null) return <ElapsedDuration since={created} />;
  return <span className="text-zinc-400">--</span>;
}

function TimeCell({ iso, fallback }: { iso: string | null | undefined; fallback: string }): JSX.Element {
  const ms = parseIso(iso);
  return ms != null ? <RelativeTime ms={ms} /> : <span className="text-zinc-400">{fallback}</span>;
}

function BatchRow({ basePath, batch, q, onSearch, onCancel, onDelete }: {
  basePath: string;
  batch: Batch;
  q: string;
  onSearch: (_q: string) => void;
  onCancel: () => Promise<void>;
  onDelete: () => Promise<void>;
}): JSX.Element {
  const href = `${basePath}/batches/${batch.id}`;
  const name = batch.attributes?.name;
  return (
    <tr className="border border-collapse hover:bg-slate-100">
      <td className="pl-3 py-2"><BatchStatus batch={batch} /></td>
      <td className="font-light pr-3">
        <a href={href} className="hover:text-sky-600 hover:underline underline-offset-2">{batch.id}</a>
      </td>
      <td className="pr-4">
        <a
          href={href}
          title={name}
          className={`inline-block max-w-full align-bottom truncate hover:text-sky-600 hover:underline underline-offset-2 ${name ? '' : 'text-zinc-400 italic'}`}
        >
          {name ?? 'no name'}
        </a>
      </td>
      <td className="hidden lg:table-cell pr-4">
        <TermFilterButton field="user" value={batch.user} q={q} onSearch={onSearch} />
      </td>
      <td className="hidden lg:table-cell pr-4">
        <TermFilterButton field="billing_project" value={batch.billing_project} q={q} onSearch={onSearch} />
      </td>
      <td className="hidden lg:table-cell"><JobCounts batch={batch} /></td>
      <td className="hidden lg:table-cell font-light"><TimeCell iso={batch.time_created} fallback="" /></td>
      <td className="hidden 2xl:table-cell font-light">
        <TimeCell iso={batch.time_completed} fallback="--" />
      </td>
      <td className="hidden xl:table-cell font-light tabular-nums"><DurationCell batch={batch} /></td>
      <td className="hidden md:table-cell font-light text-right pr-4"><CostCell batch={batch} /></td>
      <td className="hidden md:table-cell text-center"><RowActions batch={batch} onCancel={onCancel} onDelete={onDelete} /></td>
    </tr>
  );
}

const PAGE_BUTTON = 'px-3 py-1 bg-slate-200 rounded text-sm hover:bg-slate-300 disabled:opacity-50';

export function BatchesPage({ basePath, username }: Props): JSX.Element {
  const {
    batches,
    error,
    loading,
    batchesLoading,
    refreshing,
    autoRefresh,
    setAutoRefresh,
    refreshActive,
    countdownKey,
    refreshIntervalMs,
    q,
    hasPreviousPage,
    isFirstPage,
    hasNextPage,
    setSearch,
    goToNextPage,
    goToPreviousPage,
    goToFirstPage,
    cancelBatch,
    deleteBatch,
  } = useBatchList(basePath, username);

  const [queryDirty, setQueryDirty] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const runAction = (run: () => Promise<void>) => async () => {
    setActionError(null);
    try {
      await run();
    } catch (e) {
      setActionError(String(e));
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center mt-24">
        <span className="text-5xl font-light text-sky-600">Loading…</span>
      </div>
    );
  }

  return (
    <div className="pb-8">
      <div className="flex items-start justify-between gap-4">
        <div>
          {/* Breadcrumb */}
          <nav className="flex items-center gap-2 text-xl font-light text-zinc-800 flex-wrap">
            <span>Batches</span>
          </nav>
          <div className="mt-1 text-sm">
            <button
              type="button"
              onClick={disableReactUi}
              className="text-sky-600 hover:underline cursor-pointer"
            >
              Back to classic layout
            </button>
          </div>
        </div>
        {refreshActive && (
          <div className="w-44 shrink-0 border rounded bg-slate-50 px-3 py-2">
            <AutoRefreshBar
              autoRefresh={autoRefresh}
              onToggle={setAutoRefresh}
              countdownKey={countdownKey}
              refreshing={refreshing}
              intervalMs={refreshIntervalMs}
            />
          </div>
        )}
      </div>

      <div className="flex flex-col w-full mt-4 space-y-4">
        <QueryBuilder
          fields={batchQueryFields}
          syntax={qLineSyntax}
          q={q}
          onSearch={setSearch}
          onDirtyChange={setQueryDirty}
          emptyLabel="Showing all batches in your billing projects"
          header={<QuickFilters q={q} username={username} onSearch={setSearch} />}
        />

        {error && <div className="text-red-600">Error loading batches: {error}</div>}
        {actionError && <div className="text-red-600">{actionError}</div>}

        {batches != null && (
          <div className={`relative transition-opacity ${batchesLoading || queryDirty ? 'opacity-50' : ''}`}>
            {batchesLoading && (
              <div className="absolute inset-0 flex items-center justify-center z-10 pointer-events-none">
                <SpinnerIcon className="h-8 w-8 text-sky-600" />
              </div>
            )}
            <table className="table-fixed w-full" id="batches">
              <thead>
                <tr>
                  <th className="h-12 bg-slate-200 font-light text-md text-left pl-3 rounded-tl w-28">Status</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left w-20">ID</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left rounded-tr md:rounded-tr-none">Batch Name</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left hidden lg:table-cell w-24">User</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left hidden lg:table-cell w-32">Billing Project</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left hidden lg:table-cell w-44">Jobs</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left hidden lg:table-cell w-24">Created</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left hidden 2xl:table-cell w-24">Completed</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-left hidden xl:table-cell w-20">Duration</th>
                  <th className="h-12 bg-slate-200 font-light text-md text-right pr-4 hidden md:table-cell w-24">Cost</th>
                  <th className="h-12 bg-slate-200 font-light text-md hidden md:table-cell rounded-tr w-24"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="border border-collapse border-slate-50">
                {batches.map((batch) => (
                  <BatchRow
                    key={batch.id}
                    basePath={basePath}
                    batch={batch}
                    q={q}
                    onSearch={setSearch}
                    onCancel={runAction(() => cancelBatch(batch.id))}
                    onDelete={runAction(() => deleteBatch(batch.id))}
                  />
                ))}
                {batches.length === 0 && (
                  <tr>
                    <td colSpan={11} className="py-8 text-center text-zinc-400 italic">No batches match this query</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        <div className="flex w-full justify-end gap-2">
          {!isFirstPage && !hasPreviousPage && (
            <button type="button" onClick={goToFirstPage} disabled={batchesLoading} className={PAGE_BUTTON}>
              First page
            </button>
          )}
          {hasPreviousPage && (
            <button type="button" onClick={goToPreviousPage} disabled={batchesLoading} className={PAGE_BUTTON}>
              Previous page
            </button>
          )}
          {hasNextPage && (
            <button type="button" onClick={goToNextPage} disabled={batchesLoading} className={PAGE_BUTTON}>
              Next page
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
