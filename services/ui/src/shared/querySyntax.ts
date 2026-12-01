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
