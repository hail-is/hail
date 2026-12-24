import type { JobListFilter, JobListFilterLeaf, JobListFilterValue } from './batchApi';
import type { QueryFieldConfig } from './queryFields';

export interface StructuredRow {
  kind: 'structured';
  id: string;
  field: string;
  operator: string;
  // Only for fields with `hasKey` (e.g. an attribute's name).
  key: string;
  value: string;
}

export interface FreeTextRow {
  kind: 'freetext';
  id: string;
  value: string;
}

export type Row = StructuredRow | FreeTextRow;

type RowDraft = Omit<StructuredRow, 'id'> | Omit<FreeTextRow, 'id'>;

let rowIdCounter = 0;
function newRowId(): string {
  rowIdCounter += 1;
  return `qb-row-${rowIdCounter}`;
}

export function withRowIds(drafts: RowDraft[]): Row[] {
  return drafts.map((d) => ({ ...d, id: newRowId() }) as Row);
}

export function needsValue(config: QueryFieldConfig | undefined, operator: string): boolean {
  return !(config?.noValueOperators?.includes(operator) ?? false);
}

// A complete structured row: everything its field and operator need is filled in.
export function isCompleteRow(row: StructuredRow, fields: readonly QueryFieldConfig[]): boolean {
  const config = fields.find((f) => f.field === row.field);
  if (!config || !row.operator) return false;
  if (config.hasKey && !row.key.trim()) return false;
  return !needsValue(config, row.operator) || row.value.trim().length > 0;
}

// How QueryBuilder reads and writes one query language. The query itself is always a string:
// it's what the page keeps in its URL and passes to the API.
export interface QuerySyntax {
  // Rows for the builder, or null when the query can't be shown as rows (e.g. JSON with `or`),
  // in which case only the text mode can edit it.
  parse: (_query: string, _fields: readonly QueryFieldConfig[]) => RowDraft[] | null;
  build: (_rows: Row[], _fields: readonly QueryFieldConfig[]) => string;
  // The canonical form of text-mode input, so equivalent text isn't reported as a change.
  normalize: (_text: string) => string;
  // An error to show under the text box, or null if the text can be submitted.
  validate: (_text: string) => string | null;
  textTabLabel: string;
  textPlaceholder: string;
  freeTextPlaceholder: string;
  helpHref?: string;
}

const LINE_PATTERN = /^(\w+)\s*(=~|!~|<=|>=|!=|==|=|<|>)\s*(.+)$/;

function classifyLine(line: string, fields: readonly QueryFieldConfig[]): RowDraft {
  const match = LINE_PATTERN.exec(line.trim());
  if (match) {
    const [, field, operator, value] = match;
    const config = fields.find((f) => f.field === field);
    if (config?.operators.includes(operator)) {
      return { kind: 'structured', field, operator, key: '', value };
    }
  }
  return { kind: 'freetext', value: line.trim() };
}

// The v1/v2 `q` language: one term per line, ANDed.
export const qLineSyntax: QuerySyntax = {
  parse: (q, fields) => q.split('\n').map((l) => l.trim()).filter((l) => l.length > 0).map((l) => classifyLine(l, fields)),
  build: (rows) => rows
    .map((row) => {
      if (row.kind === 'freetext') return row.value.trim();
      if (row.field && row.operator && row.value) return `${row.field} ${row.operator} ${row.value}`;
      return '';
    })
    .filter((part) => part.length > 0)
    .join('\n'),
  normalize: (text) => text.trim(),
  validate: () => null,
  textTabLabel: 'Text Query',
  textPlaceholder: 'Enter search query (e.g., "cost > 5.00")',
  freeTextPlaceholder: 'partial match — wrap in "quotes" for exact match',
  helpHref: 'https://hail.is/docs/batch/advanced_search_help.html',
};

// The server's limit on the filter's JSON, in UTF-8 bytes (MAX_FILTER_BYTES), so the URL-encoded
// request line stays within aiohttp's limit.
export const MAX_FILTER_BYTES = 2048;

function isPlainObject(x: unknown): x is Record<string, unknown> {
  return typeof x === 'object' && x !== null && !Array.isArray(x);
}

function isLeaf(node: unknown): node is JobListFilterLeaf {
  return isPlainObject(node) && typeof node.field === 'string' && typeof node.op === 'string';
}

// Fixed key order, and a bare leaf wrapped in a top-level `and`, so the same filter always has
// the same text whichever mode (or hand-typed key order) produced it.
function canonicalNode(node: unknown): unknown {
  if (isLeaf(node)) {
    const out: Record<string, unknown> = { field: node.field };
    if (node.key !== undefined) out.key = node.key;
    out.op = node.op;
    if (node.value !== undefined) out.value = node.value;
    return out;
  }
  if (isPlainObject(node) && Array.isArray(node.and) && Object.keys(node).length === 1) return { and: node.and.map(canonicalNode) };
  if (isPlainObject(node) && Array.isArray(node.or) && Object.keys(node).length === 1) return { or: node.or.map(canonicalNode) };
  return node;
}

function canonicalFilterText(parsed: unknown): string {
  return JSON.stringify(canonicalNode(isLeaf(parsed) ? { and: [parsed] } : parsed));
}

// The page's query string as the API's `filter`; '' means no filter. Only call this on text
// that passed `validate`.
export function parseJobListFilter(q: string): JobListFilter | null {
  return q.trim() === '' ? null : (JSON.parse(q) as JobListFilter);
}

export function jobListFilterText(filter: JobListFilter | null): string {
  return filter == null ? '' : canonicalFilterText(filter);
}

function leafToDraft(leaf: JobListFilterLeaf, fields: readonly QueryFieldConfig[]): RowDraft | null {
  if (leaf.field === 'text' && typeof leaf.value === 'string') {
    // A quoted free-text row means an exact match, so a substring that's itself quoted is text-only.
    if (leaf.op === 'contains') return /^".*"$/.test(leaf.value) ? null : { kind: 'freetext', value: leaf.value };
    if (leaf.op === '=') return { kind: 'freetext', value: `"${leaf.value}"` };
    return null;
  }
  const config = fields.find((f) => f.field === leaf.field);
  if (!config?.operators.includes(leaf.op)) return null;
  if ((config.hasKey ?? false) !== (leaf.key !== undefined)) return null;
  if (leaf.key !== undefined && typeof leaf.key !== 'string') return null;
  const { value } = leaf;
  if (!needsValue(config, leaf.op)) {
    if (value !== undefined) return null;
  } else if (Array.isArray(value)) {
    if (leaf.op !== 'in') return null;
  } else if (typeof value !== 'string' && typeof value !== 'number') {
    return null;
  } else if (value === '') {
    // The builder drops a row with no value, which would silently clear this filter.
    return null;
  }
  // The builder trims what it sends, so a padded value or key would change on a round trip.
  if (typeof value === 'string' && value !== value.trim()) return null;
  if (leaf.key !== undefined && leaf.key !== leaf.key.trim()) return null;
  return {
    kind: 'structured',
    field: leaf.field,
    operator: leaf.op,
    key: leaf.key ?? '',
    value: Array.isArray(value) ? value.join(', ') : value === undefined ? '' : String(value),
  };
}

function toWireScalar(raw: string, config: QueryFieldConfig): string | number {
  const trimmed = raw.trim();
  // Times: digits are ms since the epoch, anything else is passed on as an ISO string.
  const numeric = config.valueKind === 'number' || (config.valueKind === 'datetime' && /^\d+$/.test(trimmed));
  if (numeric && trimmed !== '' && Number.isFinite(Number(trimmed))) return Number(trimmed);
  return trimmed;
}

function rowToLeaf(row: Row, fields: readonly QueryFieldConfig[]): JobListFilterLeaf | null {
  if (row.kind === 'freetext') {
    const text = row.value.trim();
    if (!text) return null;
    const quoted = /^"(.*)"$/.exec(text);
    return quoted ? { field: 'text', op: '=', value: quoted[1] } : { field: 'text', op: 'contains', value: text };
  }
  if (!isCompleteRow(row, fields)) return null;
  const config = fields.find((f) => f.field === row.field);
  if (!config) return null;
  const leaf: JobListFilterLeaf = { field: row.field, op: row.operator };
  if (config.hasKey) leaf.key = row.key.trim();
  if (needsValue(config, row.operator)) {
    const value: JobListFilterValue = row.operator === 'in'
      ? row.value.split(',').map((v) => v.trim()).filter((v) => v !== '').map((v) => toWireScalar(v, config))
      : toWireScalar(row.value, config);
    leaf.value = value;
  }
  return leaf;
}

// /job-list's JSON filter. The builder shows a single leaf or a top-level `and` of leaves; any
// `or` or nesting is text-only.
export function createJobListFilterSyntax(helpHref?: string): QuerySyntax {
  return {
    parse: (q, fields) => {
      if (q.trim() === '') return [];
      let parsed: unknown;
      try {
        parsed = JSON.parse(q);
      } catch {
        return null;
      }
      const leaves = isLeaf(parsed)
        ? [parsed]
        : isPlainObject(parsed) && Array.isArray(parsed.and) && Object.keys(parsed).length === 1 ? parsed.and : null;
      if (!leaves?.every(isLeaf)) return null;
      const drafts = leaves.map((leaf) => leafToDraft(leaf, fields));
      return drafts.every((d) => d != null) ? drafts : null;
    },
    build: (rows, fields) => {
      const leaves = rows.map((r) => rowToLeaf(r, fields)).filter((l): l is JobListFilterLeaf => l != null);
      return leaves.length === 0 ? '' : canonicalFilterText({ and: leaves });
    },
    normalize: (text) => {
      if (text.trim() === '') return '';
      try {
        return canonicalFilterText(JSON.parse(text));
      } catch {
        return text.trim();
      }
    },
    validate: (text) => {
      if (text.trim() === '') return null;
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch (e) {
        return `Not valid JSON: ${e instanceof Error ? e.message : String(e)}`;
      }
      if (!isPlainObject(parsed)) return 'The filter must be a JSON object: a leaf, {"and": [...]} or {"or": [...]}.';
      // Bytes, not characters: a CJK character is 1 in .length but 3 bytes of UTF-8.
      const bytes = new TextEncoder().encode(canonicalFilterText(parsed)).length;
      if (bytes > MAX_FILTER_BYTES) return `The filter is ${bytes.toLocaleString()} bytes; the limit is ${MAX_FILTER_BYTES.toLocaleString()}.`;
      return null;
    },
    textTabLabel: 'JSON',
    textPlaceholder: '{"and": [{"field": "state", "op": "in", "value": ["Failed", "Error"]}, {"field": "name", "op": "contains", "value": "test"}]}',
    freeTextPlaceholder: 'matches any attribute or instance name \u2014 wrap in "quotes" for exact match',
    helpHref,
  };
}
