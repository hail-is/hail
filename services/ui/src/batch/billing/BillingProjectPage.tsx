import { useState, useEffect, useCallback, useRef } from 'react';
import type { BillingProject, BillingProjectFields, BillingEvent, QuoteSummary } from '../../shared/batchApi';
import { createHailApi, INTERNAL_QUOTE_NAME } from '../../shared/batchApi';
import { userFacingErrorMessage } from '../../shared/hailApiFetch';
import { fmtDollars, fmtTimestamp } from './fmt';
import { can } from './permissions';
import { SectionHeader, ErrorBanner, EditableRow, EventLog, ConfirmModal, BudgetBar, type EventLogColumn } from './shared';

function MoveQuoteModal({ basePath, bpName, currentQuoteName, accruedCost, onClose, onMoved }: {
  basePath: string;
  bpName: string;
  currentQuoteName: string;
  accruedCost: number;
  onClose: () => void;
  onMoved: () => void;
}) {
  const api = useRef(createHailApi(basePath)).current;
  const [quotes, setQuotes] = useState<QuoteSummary[] | null>(null);
  const [destQuote, setDestQuote] = useState('');
  const [acknowledged, setAcknowledged] = useState(false);
  const [comment, setComment] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getQuotes()
      .then((qs) => {
        const others = qs.filter((q) => q.name !== currentQuoteName && q.state === 'open');
        setQuotes(others);
        if (others.length > 0) setDestQuote(others[0].name);
      })
      .catch(() => { setQuotes([]); });
  }, [api, currentQuoteName]);

  const handleSubmit = async () => {
    if (!destQuote) { setError('Select a destination quote.'); return; }
    setSaving(true);
    setError(null);
    try {
      await api.changeBillingProjectQuote(bpName, destQuote, comment);
      onMoved();
      onClose();
    } catch (e) {
      setError(userFacingErrorMessage(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-30 flex items-center justify-center z-50">
      <div className="bg-white rounded shadow-lg w-full max-w-md p-6">
        <h2 className="text-xl font-light mb-4">Move to another quote</h2>
        <div className="space-y-3 text-sm">
          <div>
            <label htmlFor="move-quote-destination" className="block mb-1 text-slate-600">Destination quote <span className="text-red-500">*</span></label>
            {quotes === null ? (
              <span className="text-slate-400 text-xs">Loading…</span>
            ) : quotes.length === 0 ? (
              <span className="text-slate-500 text-xs">No other quotes available.</span>
            ) : (
              <select
                id="move-quote-destination"
                value={destQuote}
                onChange={(e) => { setDestQuote(e.target.value); setAcknowledged(false); }}
                className="border rounded px-2 py-1 w-full"
              >
                {quotes.map((q) => <option key={q.id} value={q.name}>{q.name}</option>)}
              </select>
            )}
          </div>
          {destQuote && (
            <div className="border border-red-300 bg-red-50 text-red-800 rounded p-3 space-y-2">
              <p className="font-medium">
                {bpName}&apos;s whole spend history ({fmtDollars(accruedCost)} so far) moves with it.
              </p>
              <ul className="list-disc pl-5 space-y-1">
                <li>{destQuote}&apos;s owners and managers will see all of it, including spend {currentQuoteName} paid for.</li>
                <li>{currentQuoteName}&apos;s owners and managers will no longer see any of it.</li>
                <li>Its limit is still checked against all-time spend, so it must cover past spend for jobs to keep running.</li>
              </ul>
              <label className="flex items-start gap-2">
                <input
                  type="checkbox"
                  checked={acknowledged}
                  onChange={(e) => { setAcknowledged(e.target.checked); }}
                  className="mt-0.5"
                />
                <span>I understand that this billing project&apos;s spend history moves to {destQuote}.</span>
              </label>
            </div>
          )}
          <div>
            <label htmlFor="move-quote-comment" className="block mb-1 text-slate-600">Comment <span className="text-slate-400">(optional)</span></label>
            <textarea
              id="move-quote-comment"
              value={comment} onChange={(e) => { setComment(e.target.value); }}
              rows={3} className="border rounded px-2 py-1 w-full text-sm resize-none"
              placeholder="Reason for moving…"
            />
          </div>
        </div>
        {error && <div className="text-red-600 text-xs mt-2">{error}</div>}
        <div className="flex justify-end gap-2 mt-4">
          <button type="button" onClick={onClose} className="border border-gray-300 px-3 py-1.5 rounded text-sm hover:bg-slate-50">
            Cancel
          </button>
          <button type="button"
            onClick={() => void handleSubmit()}
            disabled={saving || !destQuote || !acknowledged || (quotes !== null && quotes.length === 0)}
            className="bg-red-600 text-white px-4 py-1.5 rounded text-sm hover:bg-red-700 disabled:opacity-50"
          >
            Move
          </button>
        </div>
      </div>
    </div>
  );
}

interface Props {
  basePath: string;
  bpName: string;
  username: string;
}

const BP_EVENT_COLUMNS: EventLogColumn[] = [
  { label: 'Time', render: (e) => <span className="whitespace-nowrap text-slate-500">{fmtTimestamp(e.timestamp)}</span> },
  { label: 'Actor', render: (e) => e.actor },
  { label: 'Action', render: (e) => e.action },
  { label: 'Target', render: (e) => e.target_user ?? '' },
  { label: 'Detail', render: (e) => e.detail ?? '' },
  { label: 'Comment', render: (e) => <span className="text-slate-500 italic">{e.comment ?? ''}</span> },
];

export function BillingProjectPage({ basePath, bpName, username }: Props) {
  const api = useRef(createHailApi(basePath)).current;
  const [bp, setBp] = useState<BillingProject | null>(null);
  // null when the caller can see the billing project (e.g. via read_all_billing_projects) but not its events.
  const [events, setEvents] = useState<BillingEvent[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [addUser, setAddUser] = useState('');
  const [memberError, setMemberError] = useState<string | null>(null);
  const [modal, setModal] = useState<'close' | 'reopen' | 'move' | null>(null);

  const fetchData = useCallback(async () => {
    try {
      const bpData = await api.getBillingProject(bpName);
      const evData = can(bpData.billing_role, 'view_events') ? await api.getBillingProjectEvents(bpName) : null;
      setBp(bpData);
      setEvents(evData);
      setError(null);
    } catch (e) {
      setError(userFacingErrorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [api, bpName]);

  useEffect(() => { void fetchData(); }, [fetchData]);

  const patch = async (updates: BillingProjectFields) => {
    await api.updateBillingProject(bpName, updates);
    await fetchData();
  };

  const handleClose = async (comment: string) => {
    await api.closeBillingProject(bpName, comment);
    window.location.reload();
  };

  const handleReopen = async (comment: string) => {
    await api.reopenBillingProject(bpName, comment);
    window.location.reload();
  };

  const removeMember = async (user: string) => {
    setMemberError(null);
    try {
      await api.removeBillingProjectUser(bpName, user);
      await fetchData();
    } catch (e) {
      setMemberError(userFacingErrorMessage(e));
    }
  };

  const leaveProject = async () => {
    if (!window.confirm(`Leave billing project ${bpName}? You will no longer be able to submit jobs to it.`)) return;
    setMemberError(null);
    try {
      await api.removeBillingProjectUser(bpName, username);
      window.location.assign(`${basePath}/billing_projects`);
    } catch (e) {
      setMemberError(userFacingErrorMessage(e));
    }
  };

  const addMember = async () => {
    const u = addUser.trim();
    if (!u) return;
    setMemberError(null);
    try {
      await api.addBillingProjectUser(bpName, u);
      setAddUser('');
      await fetchData();
    } catch (e) {
      setMemberError(userFacingErrorMessage(e));
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center mt-24">
        <span className="text-5xl font-light text-sky-600">Loading&hellip;</span>
      </div>
    );
  }

  if (error) return <ErrorBanner message={error} />;
  if (!bp) return null;

  const billingRole = bp.billing_role ?? null;
  const canEditLimit = can(billingRole, 'edit_bp_limit');
  const canEditDescription = can(billingRole, 'edit_bp_metadata');
  const canBeUnlimited = bp.quote_name === INTERNAL_QUOTE_NAME && billingRole === 'global_bm';
  const canAddMembers = can(billingRole, 'add_bp_member');
  const canManageMembers = can(billingRole, 'manage_bp_members');
  const canCloseReopen = can(billingRole, 'close_reopen_bp');
  const canChangeQuote = can(billingRole, 'change_bp_quote');
  const canViewQuote = can(billingRole, 'view_quote');

  return (
    <div className="max-w-4xl">
      <div className="flex items-center gap-2 mb-6 text-2xl font-light">
        <span className="text-slate-400">Billing</span>
        <span className="text-slate-300">›</span>
        {canViewQuote ? (
          <a href={`${basePath}/billing/quotes`} className="text-slate-400 hover:text-slate-600">Quotes</a>
        ) : (
          <span className="text-slate-400">Quotes</span>
        )}
        <span className="text-slate-300">›</span>
        {canViewQuote ? (
          <a href={`${basePath}/billing/quotes/${encodeURIComponent(bp.quote_name)}`} className="text-slate-400 hover:text-slate-600">{bp.quote_name}</a>
        ) : (
          <span className="text-slate-400">{bp.quote_name}</span>
        )}
        <span className="text-slate-300">›</span>
        <span>{bpName}</span>
        {bp.status === 'open' ? (
          <span className="text-xs bg-green-100 text-green-800 px-2 py-0.5 rounded-full">open</span>
        ) : (
          <span className="text-xs bg-gray-200 text-gray-600 px-2 py-0.5 rounded-full italic">{bp.status}</span>
        )}
      </div>

      {/* Funding */}
      <section className="border rounded mb-6">
        <SectionHeader label="Funding" />
        <table className="w-full text-sm">
          <tbody>
            <tr className="border-b border-slate-100">
              <td className="py-2 pl-4 pr-8 text-slate-500 w-40 align-middle">Quote</td>
              <td className="py-2 align-middle" colSpan={2}>
                {canViewQuote ? (
                  <a href={`${basePath}/billing/quotes/${encodeURIComponent(bp.quote_name)}`} className="text-blue-600 hover:underline">
                    {bp.quote_name}
                  </a>
                ) : (
                  bp.quote_name
                )}
              </td>
            </tr>
            <EditableRow
              label="Description"
              value={bp.description ?? ''}
              canEdit={canEditDescription}
              onSave={(val) => patch({ description: val || null })}
            />
            <EditableRow
              label="Limit"
              value={bp.limit !== null ? String(bp.limit) : ''}
              displayValue={fmtDollars(bp.limit)}
              canEdit={canEditLimit && bp.status === 'open'}
              inputType="number"
              prefix="$"
              placeholder={canBeUnlimited ? 'blank = unlimited' : undefined}
              onSave={async (val) => {
                if (val === '' && !canBeUnlimited) {
                  throw new Error('A limit is required. Only billing projects under the INTERNAL quote can be unlimited.');
                }
                await patch({ limit: val === '' ? null : parseFloat(val) });
              }}
            />
            <tr className="border-b border-slate-100">
              <td className="py-2 pl-4 pr-8 text-slate-500 w-40 align-middle">Spent</td>
              <td className="py-2 pr-4 align-middle" colSpan={2}>
                <BudgetBar accrued={bp.accrued_cost} limit={bp.limit} />
              </td>
            </tr>
          </tbody>
        </table>
      </section>

      {/* Members */}
      <section className="border rounded mb-6">
        <SectionHeader label="Members" />
        <div className="p-4">
          <table className="w-full text-sm">
            <tbody>
              {bp.user_roles.map((entry) => {
                const isExplicitMember = entry.roles.includes(`${bpName}:member`);
                const quoteRoles = entry.roles.filter((r) => !r.endsWith(':member'));
                return (
                  <tr key={entry.user} className="hover:bg-slate-50">
                    <td className="py-1 pr-4">
                      {entry.user}
                      {quoteRoles.map((r) => {
                        // Quote names may contain colons; the role is always the last component.
                        const role = r.slice(r.lastIndexOf(':') + 1);
                        return (
                          <span key={r} className="ml-2 text-xs bg-blue-100 text-blue-700 px-1.5 py-0.5 rounded-full">
                            {role === 'owner' ? 'quote owner' : 'quote manager'}
                          </span>
                        );
                      })}
                    </td>
                    <td className="py-1 text-right">
                      {bp.status === 'open' && isExplicitMember && entry.user === username ? (
                        <button
                          type="button"
                          onClick={() => { void leaveProject(); }}
                          className="text-red-500 hover:text-red-700 text-xs"
                        >
                          Leave
                        </button>
                      ) : canManageMembers && bp.status === 'open' && isExplicitMember && (
                        <button
                          type="button"
                          onClick={() => { void removeMember(entry.user); }}
                          className="text-red-400 hover:text-red-600"
                          aria-label={`Remove ${entry.user}`}
                        >
                          <span className="material-symbols-outlined text-base" aria-hidden="true">close</span>
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {memberError && <div className="text-red-600 text-xs mt-1">{memberError}</div>}
          {canAddMembers && bp.status === 'open' && (
            <div className="mt-3 flex items-center gap-2">
              <input
                type="text"
                value={addUser}
                onChange={(e) => { setAddUser(e.target.value); }}
                placeholder="username"
                spellCheck={false}
                autoComplete="off"
                data-lpignore="true"
                data-1p-ignore
                className="border rounded px-2 py-1 text-sm w-48"
                onKeyDown={(e) => { if (e.key === 'Enter') void addMember(); }}
              />
              <button type="button"
                onClick={() => void addMember()}
                className="bg-blue-600 text-white px-3 py-1 rounded text-sm hover:bg-blue-700"
              >
                Add
              </button>
            </div>
          )}
        </div>
      </section>

      {/* Actions */}
      {(canCloseReopen || canChangeQuote) && (
        <section className="border rounded mb-6">
          <SectionHeader label="Actions" />
          <div className="p-4 flex flex-wrap gap-2">
            {canCloseReopen && (bp.status === 'open' ? (
              <button type="button"
                onClick={() => { setModal('close'); }}
                className="bg-red-600 text-white px-3 py-1.5 rounded text-sm hover:bg-red-700"
              >
                Close billing project
              </button>
            ) : (
              <button type="button"
                onClick={() => { setModal('reopen'); }}
                className="bg-blue-600 text-white px-3 py-1.5 rounded text-sm hover:bg-blue-700"
              >
                Reopen billing project
              </button>
            ))}
            {canChangeQuote && (
              <button type="button"
                onClick={() => { setModal('move'); }}
                className="border border-slate-300 px-3 py-1.5 rounded text-sm hover:bg-slate-50"
              >
                Move to another quote
              </button>
            )}
          </div>
        </section>
      )}

      {modal === 'close' && (
        <ConfirmModal
          title={`Close "${bpName}"?`}
          message="Closing will prevent new batch submissions against this billing project."
          confirmLabel="Close billing project"
          danger
          onConfirm={handleClose}
          onClose={() => { setModal(null); }}
        />
      )}
      {modal === 'reopen' && (
        <ConfirmModal
          title={`Reopen "${bpName}"?`}
          confirmLabel="Reopen billing project"
          onConfirm={handleReopen}
          onClose={() => { setModal(null); }}
        />
      )}
      {modal === 'move' && (
        <MoveQuoteModal
          basePath={basePath}
          bpName={bpName}
          currentQuoteName={bp.quote_name}
          accruedCost={bp.accrued_cost}
          onClose={() => { setModal(null); }}
          onMoved={() => void fetchData()}
        />
      )}

      {/* Event Log */}
      {events !== null && (
        <section className="border rounded mb-6">
          <SectionHeader label="Event Log" />
          <EventLog events={events} columns={BP_EVENT_COLUMNS} />
        </section>
      )}
    </div>
  );
}
