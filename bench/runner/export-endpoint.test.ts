import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { WEB_DIR } from '../adapters/export-scenes.ts';
import { staleReason } from '../adapters/shared/glb.ts';
import { EXPORTER_VERSION } from '../exporters/export-version.ts';
import { getLocalScene } from '../scenes/local-scenes.ts';
import { exportIsCurrent, exportPostedScene, parseExportBody } from './export-endpoint.ts';

describe('export-on-demand endpoint (P0.22)', () => {
  it('rejects a body that is not a scene or has an unsafe name', () => {
    expect(parseExportBody('nope')).toMatch(/not JSON/);
    expect(parseExportBody(JSON.stringify({ name: '../etc', materials: {}, meshes: [] }))).toMatch(/scene.name/);
    expect(parseExportBody(JSON.stringify({ name: 'x' }))).toMatch(/not a SceneDesc/);
  });

  it('exports the posted scene and hashes the posted text (what the page compares)', async () => {
    const scene = getLocalScene('cornell');
    // A page that resized the film posts a different scene than the Node default: the sidecar must carry the posted text's hash.
    const resized = { ...scene, name: 'cornell-export-endpoint-test', film: { ...scene.film, width: 64, height: 64 } };
    const body = JSON.stringify(resized);
    const result = await exportPostedScene(body);
    expect(typeof result).toBe('object');
    const meta = JSON.parse(readFileSync(join(WEB_DIR, 'cornell-export-endpoint-test.json'), 'utf8')) as { sceneHash: string; exporterVersion: number };
    expect(meta.sceneHash).toBe(createHash('sha256').update(body).digest('hex'));
    expect(meta.exporterVersion).toBe(EXPORTER_VERSION);
    expect(staleReason(meta as never, meta.sceneHash, 'x')).toBeNull();
    // asking again changes nothing; a different text (another film size) exports again
    expect(exportIsCurrent(WEB_DIR, 'cornell-export-endpoint-test', body)).toBe(true);
    expect(exportIsCurrent(WEB_DIR, 'cornell-export-endpoint-test', body + ' ')).toBe(false);
    expect(await exportPostedScene(body)).toMatchObject({ exported: false });
  });

  it('staleReason names missing, changed scene and old exporter', () => {
    const meta = { sceneHash: 'a', exporterVersion: EXPORTER_VERSION, approximations: [] };
    expect(staleReason(null, 'a', 's')).toMatch(/no exported glTF/);
    expect(staleReason(meta, 'b', 's')).toMatch(/scene definition changed/);
    expect(staleReason({ ...meta, exporterVersion: EXPORTER_VERSION - 1 }, 'a', 's')).toMatch(/exporter version/);
    expect(staleReason({ sceneHash: 'a', approximations: [] }, 'a', 's')).toMatch(/exporter version none/);
  });
});
