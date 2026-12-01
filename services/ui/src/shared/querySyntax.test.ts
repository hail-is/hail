import { describe, it, expect } from 'vitest';
import { batchQueryFields } from './queryFields';
import { qLineSyntax, withRowIds } from './querySyntax';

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
