import { useState, useRef, useEffect } from 'react';
import type { ReactNode } from 'react';
import type { QueryFieldConfig } from './queryFields';
import { needsValue, withRowIds } from './querySyntax';
import type { FreeTextRow, QuerySyntax, Row, StructuredRow } from './querySyntax';

// Query values aren't credentials; keep browser autofill and password-manager widgets (LastPass,
// 1Password) out of these inputs, which they otherwise latch onto for fields like "user".
const NO_AUTOFILL = { autoComplete: 'off', 'data-lpignore': 'true', 'data-1p-ignore': 'true' } as const;

function StructuredRowEditor({ row, fields, onChange, onRemove }: {
  row: StructuredRow;
  fields: readonly QueryFieldConfig[];
  onChange: (_row: StructuredRow) => void;
  onRemove: () => void;
}): JSX.Element {
  const config = fields.find((f) => f.field === row.field);

  return (
    <div className="flex space-x-2 items-center">
      <select
        value={row.field}
        onChange={(e) => { onChange({ ...row, field: e.target.value, operator: '', key: '', value: '' }); }}
        className="p-2 bg-white rounded border"
      >
        <option value="">Select a field...</option>
        {fields.map((f) => <option key={f.field} value={f.field}>{f.label}</option>)}
      </select>

      <select
        value={row.operator}
        onChange={(e) => { onChange({ ...row, operator: e.target.value }); }}
        disabled={!config}
        className="p-2 bg-white rounded border"
      >
        <option value="">Select operator...</option>
        {config?.operators.map((op) => <option key={op} value={op}>{op}</option>)}
      </select>

      {config?.hasKey && (
        <input
          type="text"
          value={row.key}
          onChange={(e) => { onChange({ ...row, key: e.target.value }); }}
          placeholder="Key..."
          aria-label="Key"
          {...NO_AUTOFILL}
          className="p-2 bg-white rounded border w-32"
        />
      )}

      {!needsValue(config, row.operator) ? (
        <span className="flex-grow" />
      ) : config?.valueKind === 'enum' && row.operator !== 'in' ? (
        <select
          value={row.value}
          onChange={(e) => { onChange({ ...row, value: e.target.value }); }}
          className="p-2 bg-white rounded border flex-grow"
        >
          <option value="">Select value...</option>
          {config.enumValues?.map((v) => <option key={v} value={v}>{v}</option>)}
        </select>
      ) : (
        <input
          type="text"
          value={row.value}
          onChange={(e) => { onChange({ ...row, value: e.target.value }); }}
          placeholder={row.operator === 'in' ? 'Comma-separated values...' : (config?.placeholder ?? 'Enter value...')}
          {...NO_AUTOFILL}
          className="p-2 bg-white rounded border flex-grow"
        />
      )}

      <button
        type="button"
        onClick={onRemove}
        className="text-red-500 hover:text-red-700"
        title="Remove criterion"
      >
        <span className="material-symbols-outlined text-sm">close</span>
      </button>
    </div>
  );
}

function FreeTextRowEditor({ row, placeholder, onChange, onRemove }: {
  row: FreeTextRow;
  placeholder: string;
  onChange: (_row: FreeTextRow) => void;
  onRemove: () => void;
}): JSX.Element {
  return (
    <div className="flex space-x-2 items-center">
      <span className="text-xs bg-slate-300 rounded px-2 py-1 shrink-0">free text</span>
      <input
        type="text"
        value={row.value}
        onChange={(e) => { onChange({ ...row, value: e.target.value }); }}
        placeholder={placeholder}
        {...NO_AUTOFILL}
        className="p-2 bg-white rounded border flex-grow"
      />
      <button
        type="button"
        onClick={onRemove}
        className="text-red-500 hover:text-red-700"
        title="Remove free-text term"
      >
        <span className="material-symbols-outlined text-sm">close</span>
      </button>
    </div>
  );
}

export function QueryBuilder({ fields, syntax, q, onSearch, onDirtyChange, emptyLabel = 'Showing all jobs', header }: {
  fields: readonly QueryFieldConfig[];
  syntax: QuerySyntax;
  q: string;
  emptyLabel?: string;
  // Rendered at the top of the query box in builder mode (e.g. preset queries).
  header?: ReactNode;
  onSearch: (_q: string) => void;
  onDirtyChange?: (_dirty: boolean) => void;
}): JSX.Element {
  const parseRows = (query: string): Row[] | null => {
    const drafts = syntax.parse(query, fields);
    return drafts == null ? null : withRowIds(drafts);
  };

  const [rows, setRows] = useState<Row[]>(() => parseRows(q) ?? []);
  // A query the rows can't express opens (and stays) in text mode.
  const [mode, setMode] = useState<'builder' | 'text'>(() => (syntax.parse(q, fields) == null ? 'text' : 'builder'));
  const [textValue, setTextValue] = useState(q);
  const lastSyncedQ = useRef(q);
  const [prevQ, setPrevQ] = useState(q);

  const loadQuery = (query: string) => {
    const parsed = parseRows(query);
    setRows(parsed ?? []);
    setTextValue(query);
    if (parsed == null) setMode('text');
  };

  // Reparse synchronously during render (not in a useEffect) so an external `q` change (initial
  // load, status-count filters) paints correctly the first time, with no dirty-flag flash.
  // Skipped when `q` is just the echo of our own submit, so it doesn't clobber later edits.
  if (q !== prevQ) {
    setPrevQ(q);
    if (q !== lastSyncedQ.current) {
      lastSyncedQ.current = q;
      loadQuery(q);
    }
  }

  const textError = mode === 'text' ? syntax.validate(textValue) : null;
  const textRepresentable = mode === 'text' && textError == null && syntax.parse(textValue, fields) != null;
  const draftQuery = mode === 'builder' ? syntax.build(rows, fields) : syntax.normalize(textValue);
  // Rows can build a filter that's too large too.
  const builderError = mode === 'builder' ? syntax.validate(draftQuery) : null;
  const draftError = textError ?? builderError;
  const dirty = draftQuery !== q;

  const onDirtyChangeRef = useRef(onDirtyChange);
  onDirtyChangeRef.current = onDirtyChange;
  useEffect(() => { onDirtyChangeRef.current?.(dirty); }, [dirty]);

  const commit = () => {
    if (draftError != null) return;
    lastSyncedQ.current = draftQuery;
    onSearch(draftQuery);
  };

  const reset = () => {
    lastSyncedQ.current = q;
    loadQuery(q);
  };

  const updateRow = (id: string, updated: Row) => {
    setRows((prev) => prev.map((r) => (r.id === id ? updated : r)));
  };

  const removeRow = (id: string) => {
    setRows((prev) => prev.filter((r) => r.id !== id));
  };

  const addStructuredRow = () => {
    setRows((prev) => [...prev, ...withRowIds([{ kind: 'structured', field: '', operator: '', key: '', value: '' }])]);
  };

  const addFreeTextRow = () => {
    setRows((prev) => [...prev, ...withRowIds([{ kind: 'freetext', value: '' }])]);
  };

  const switchToText = () => {
    if (mode === 'text') return;
    setTextValue(syntax.build(rows, fields));
    setMode('text');
  };

  const switchToBuilder = () => {
    if (mode === 'builder' || !textRepresentable) return;
    setRows(parseRows(textValue) ?? []);
    setMode('builder');
  };

  const actionRow = (
    <div className="flex justify-end items-center gap-2">
      {dirty && (
        <span className="flex items-center gap-1 text-sm text-yellow-700">
          <span className="material-symbols-outlined text-base leading-none">warning</span>
          Filters changed, search to apply
        </span>
      )}
      {dirty && (
        <button
          type="button"
          onClick={reset}
          className="px-3 py-1 bg-white rounded border text-sm hover:bg-slate-50"
        >
          Reset
        </button>
      )}
      <button
        type="submit"
        disabled={!dirty || draftError != null}
        className="px-3 py-1 bg-blue-500 text-white rounded text-sm hover:bg-blue-600 disabled:opacity-50 disabled:hover:bg-blue-500"
      >
        Search
      </button>
    </div>
  );

  return (
    <form
      className="flex space-x-4"
      onSubmit={(e) => { e.preventDefault(); commit(); }}
    >
      <div className="flex-grow">
        <div className="flex gap-1">
          <button
            type="button"
            onClick={switchToBuilder}
            disabled={mode === 'text' && !textRepresentable}
            title={mode === 'text' && !textRepresentable
              ? 'This query can only be edited as text (it uses or, nesting, or isn\'t valid yet)'
              : undefined}
            className={`px-3 py-1 text-sm rounded-t disabled:opacity-50 disabled:cursor-not-allowed ${
              mode === 'builder' ? 'bg-slate-200 font-medium' : 'bg-slate-100 text-zinc-500 hover:bg-slate-200'
            }`}
          >
            Query Builder
          </button>
          <button
            type="button"
            onClick={switchToText}
            className={`px-3 py-1 text-sm rounded-t ${
              mode === 'text' ? 'bg-slate-200 font-medium' : 'bg-slate-100 text-zinc-500 hover:bg-slate-200'
            }`}
          >
            {syntax.textTabLabel}
          </button>
          {mode === 'text' && syntax.helpHref && (
            <a
              href={syntax.helpHref}
              target="_blank"
              rel="noreferrer"
              title="Query syntax help"
              className="ml-auto self-center text-zinc-500 hover:text-sky-600"
            >
              <span aria-hidden="true" className="material-symbols-outlined">help</span>
              <span className="sr-only">Query syntax help</span>
            </a>
          )}
        </div>

        {mode === 'builder' ? (
          <div className="min-h-24 w-full p-4 bg-slate-200 rounded-b rounded-tr space-y-3">
            {header}
            {rows.length === 0 && (
              <div className="p-2 bg-white rounded border text-sm text-zinc-500">{emptyLabel}</div>
            )}
            {rows.map((row) => (row.kind === 'structured' ? (
              <StructuredRowEditor
                key={row.id}
                row={row}
                fields={fields}
                onChange={(r) => { updateRow(row.id, r); }}
                onRemove={() => { removeRow(row.id); }}
              />
            ) : (
              <FreeTextRowEditor
                key={row.id}
                row={row}
                placeholder={syntax.freeTextPlaceholder}
                onChange={(r) => { updateRow(row.id, r); }}
                onRemove={() => { removeRow(row.id); }}
              />
            )))}

            <div className="flex justify-between items-center flex-wrap gap-2">
              <div className="flex items-center gap-2 text-sm">
                <span className="text-zinc-500">Add:</span>
                <button
                  type="button"
                  onClick={addStructuredRow}
                  className="px-3 py-1 bg-blue-500 text-white rounded text-sm hover:bg-blue-600"
                >
                  Search Criterion
                </button>
                <button
                  type="button"
                  onClick={addFreeTextRow}
                  className="px-3 py-1 bg-blue-500 text-white rounded text-sm hover:bg-blue-600"
                >
                  Free text filter
                </button>
              </div>

              {actionRow}
            </div>
            {builderError != null && <div className="text-sm text-red-600">{builderError}</div>}
          </div>
        ) : (
          <div className="min-h-32 w-full p-4 bg-slate-200 rounded-b rounded-tr space-y-3">
            <textarea
              value={textValue}
              onChange={(e) => { setTextValue(e.target.value); }}
              placeholder={syntax.textPlaceholder}
              spellCheck={false}
              autoCorrect="off"
              {...NO_AUTOFILL}
              className="h-32 w-full p-4 bg-white rounded resize whitespace-pre border"
            />
            {textError != null && <div className="text-sm text-red-600">{textError}</div>}
            {textError == null && !textRepresentable && textValue.trim() !== '' && (
              <div className="text-sm text-zinc-500">
                This query uses features the Query Builder can&apos;t show (such as or, or nesting), so it can only be edited here.
              </div>
            )}

            {actionRow}
          </div>
        )}
      </div>
    </form>
  );
}
