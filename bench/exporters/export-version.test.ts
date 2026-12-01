import { describe, expect, it } from 'vitest';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { EXPORTER_SOURCES_SHA256, EXPORTER_VERSION } from './export-version.ts';

/** Files whose edits change the bytes of a web glb (relative to bench/): the exporter, its helpers and the scene code it calls. */
export const EXPORTER_SOURCES = [
  'exporters/gltf.ts',
  'exporters/gltf-openpbr.ts',
  'exporters/common.ts',
  'scenes/geometry.ts',
  'scenes/openpbr.ts',
  'adapters/export-scenes.ts',
] as const;

export function exporterSourcesHash(): string {
  const h = createHash('sha256');
  for (const name of EXPORTER_SOURCES) {
    h.update(`${name}\n`);
    h.update(readFileSync(fileURLToPath(new URL(`../${name}`, import.meta.url)), 'utf8').replace(/\r\n/g, '\n'));
    h.update('\n');
  }
  return h.digest('hex');
}

describe('glTF exporter version (P0.22)', () => {
  it('EXPORTER_VERSION is a positive integer', () => {
    expect(Number.isInteger(EXPORTER_VERSION) && EXPORTER_VERSION > 0).toBe(true);
  });
  it('the exporter sources match the pinned hash (edited the exporter? bump EXPORTER_VERSION and update the hash)', () => {
    const actual = exporterSourcesHash();
    expect(
      actual,
      `exporter sources changed. In bench/exporters/export-version.ts: bump EXPORTER_VERSION (now ${EXPORTER_VERSION}) and set EXPORTER_SOURCES_SHA256 = '${actual}', then re-run node bench/adapters/export-scenes.ts`,
    ).toBe(EXPORTER_SOURCES_SHA256);
  });
});
