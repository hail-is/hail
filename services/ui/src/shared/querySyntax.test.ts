import { describe, it, expect } from 'vitest';
import { batchQueryFields, jobListQueryFields } from './queryFields';
import { createJobListFilterSyntax, jobListFilterText, qLineSyntax, withRowIds } from './querySyntax';

describe('qLineSyntax', () => {
  it('round-trips structured terms and free text, dropping blank lines', () => {
    const q = 'user = alice\n\nmy batch\nstate != running';
    const drafts = qLineSyntax.parse(q, batchQueryFields);
    expect(drafts).toEqual([
      { kind: 'structured', field: 'user', operator: '=', key: '', value: 'alice' },
      { kind: 'freetext', value: 'my batch' },
      { kind: 'structured', field: 'state', operator: '!=', key: '', value: 'running' },
    ]);
    expect(qLineSyntax.build(withRowIds(drafts ?? []), batchQueryFields)).toBe('user = alice\nmy batch\nstate != running');
  });

  it('treats an unknown field or operator as free text', () => {
    expect(qLineSyntax.parse('colour = red\nuser =~ al', batchQueryFields)).toEqual([
      { kind: 'freetext', value: 'colour = red' },
      { kind: 'freetext', value: 'user =~ al' },
    ]);
  });
});

describe('jobListFilterSyntax', () => {
  const syntax = createJobListFilterSyntax();
  const fields = jobListQueryFields;
  const roundTrip = (q: string) => syntax.build(withRowIds(syntax.parse(q, fields) ?? []), fields);

  it('round-trips a flat and of leaves without reporting a change', () => {
    const q = jobListFilterText({
      and: [
        { field: 'state', op: 'in', value: ['Failed', 'Error'] },
        { field: 'attribute', key: 'shard', op: '=', value: '3' },
        { field: 'attribute', key: 'retry', op: 'exists' },
        { field: 'exit_code', op: 'in', value: [1, 137] },
        { field: 'cost', op: '>', value: 0.5 },
        { field: 'start_time', op: '>=', value: '2026-11-01T00:00:00Z' },
        { field: 'end_time', op: '<', value: 1767225600000 },
        { field: 'text', op: 'contains', value: 'hail' },
        { field: 'text', op: '=', value: 'exact' },
      ],
    });
    expect(roundTrip(q)).toBe(q);
  });

  it('shows free-text rows as text leaves, quoted for an exact match', () => {
    expect(syntax.parse('{"and":[{"field":"text","op":"=","value":"x y"}]}', fields)).toEqual([{ kind: 'freetext', value: '"x y"' }]);
  });

  it('cannot show or, nesting, unknown fields or invalid JSON as rows', () => {
    expect(syntax.parse('{"or":[{"field":"state","op":"=","value":"Failed"}]}', fields)).toBeNull();
    expect(syntax.parse('{"and":[{"or":[{"field":"state","op":"=","value":"Failed"}]}]}', fields)).toBeNull();
    expect(syntax.parse('{"and":[{"field":"colour","op":"=","value":"red"}]}', fields)).toBeNull();
    expect(syntax.parse('{"and":[{"field":"cost","op":"=","value":1}]}', fields)).toBeNull();
    expect(syntax.parse('{"and": [', fields)).toBeNull();
    expect(syntax.parse('{"and":[{"field":"attribute","key":7,"op":"exists"}]}', fields)).toBeNull();
    expect(syntax.parse('{"and":[{"field":"text","op":"contains","value":"\\"x\\""}]}', fields)).toBeNull();
  });

  it('normalizes key order, whitespace and a bare leaf to one canonical text', () => {
    const canonical = '{"and":[{"field":"name","op":"contains","value":"x"}]}';
    expect(syntax.normalize('  {"value": "x", "op": "contains", "field": "name"}  ')).toBe(canonical);
    expect(syntax.normalize('{ "and": [ {"op":"contains","field":"name","value":"x"} ] }')).toBe(canonical);
  });

  it('skips incomplete rows, emits nothing for no rows, and sends `in` values as a list', () => {
    const rows = withRowIds([
      { kind: 'structured', field: 'state', operator: '', key: '', value: '' },
      { kind: 'structured', field: 'job_id', operator: 'in', key: '', value: '3, 5,, 8' },
      { kind: 'structured', field: 'attribute', operator: '=', key: '', value: 'no key' },
    ]);
    expect(syntax.build(rows, fields)).toBe('{"and":[{"field":"job_id","op":"in","value":[3,5,8]}]}');
    expect(syntax.build([], fields)).toBe('');
  });

  it('validates JSON, the object shape, and the byte limit in UTF-8 bytes', () => {
    expect(syntax.validate('')).toBeNull();
    expect(syntax.validate('{"and": [')).toMatch(/^Not valid JSON/);
    expect(syntax.validate('[1, 2]')).toMatch(/must be a JSON object/);
    // ~700 CJK characters: well under 2,048 by .length, but over it in bytes.
    const cjk = '\u4e00'.repeat(700);
    const filter = JSON.stringify({ field: 'name', op: 'contains', value: cjk });
    expect(filter.length).toBeLessThan(2048);
    expect(syntax.validate(filter)).toMatch(/limit is 2,048/);
  });
});
