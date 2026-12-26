import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { OWN_ADAPTER_IDS } from './registry.ts';

describe('renderer registry', () => {
  // `pt-mk-lod-corr` was listed but had no case, so its quiet-pass row could only fail with "unknown renderer".
  it('has a case for every id it lists', () => {
    const text = readFileSync(new URL('./registry.ts', import.meta.url), 'utf8');
    expect(OWN_ADAPTER_IDS.filter((id) => !text.includes(`case '${id}':`))).toEqual([]);
  });
});
