/**
 * Export-on-demand endpoint of the bench server (P0.22). Before reading a scene's web glTF a page POSTs the scene it holds
 * to `/__bench/export-scene`; the server runs the Node exporter (`bench/adapters/export-scenes.ts`: Buffer + fs, which is why
 * it cannot run in the page) on exactly that SceneDesc when the files are missing or stale (scene hash or exporter version
 * differs), and does nothing when they are current. A stale export is never served and nobody has to remember
 * `node bench/adapters/export-scenes.ts` after editing a scene, the exporter or a film size.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { EXPORTER_VERSION } from '../exporters/export-version.ts';
import type { SceneDesc } from '../scenes/schema.ts';

export const EXPORT_SCENE_PATH = '/__bench/export-scene';
/** A SceneDesc is JSON of a few KB (inline geometry is described, not stored); 16 MiB is generous. */
export const MAX_EXPORT_BYTES = 16 * 1024 * 1024;

export interface ExportResult {
  scene: string;
  glb: string;
  /** False when the files on disk were already current and nothing was written. */
  exported: boolean;
}

/** Parses the body and returns the scene, or a message for the 400 response. Only a plain scene name is accepted (it becomes a file name). */
export function parseExportBody(body: string): SceneDesc | string {
  let scene: unknown;
  try {
    scene = JSON.parse(body);
  } catch {
    return 'body is not JSON.';
  }
  const name = (scene as { name?: unknown } | null)?.name;
  if (typeof name !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/.test(name)) return 'scene.name must match [A-Za-z0-9][A-Za-z0-9._-]* (max 100 characters).';
  if (typeof (scene as { materials?: unknown }).materials !== 'object' || !Array.isArray((scene as { meshes?: unknown }).meshes)) return 'body is not a SceneDesc (materials / meshes missing).';
  return scene as SceneDesc;
}

/** True when `<dir>/<name>.json` carries this scene text's hash, the current exporter version, and the glb exists. */
export function exportIsCurrent(dir: string, name: string, body: string): boolean {
  try {
    if (!existsSync(join(dir, `${name}.glb`))) return false;
    const meta = JSON.parse(readFileSync(join(dir, `${name}.json`), 'utf8')) as { sceneHash?: string; exporterVersion?: number };
    return meta.sceneHash === createHash('sha256').update(body).digest('hex') && meta.exporterVersion === EXPORTER_VERSION;
  } catch {
    return false;
  }
}

/**
 * Makes sure the scene's web export is current: nothing happens when it is (the page asks before every load, so it never fetches a missing file and logs no 404),
 * otherwise the exporter runs on the posted scene. The sidecar hash is taken over the posted text itself, which is what the page hashes.
 */
export async function exportPostedScene(body: string): Promise<ExportResult | string> {
  const scene = parseExportBody(body);
  if (typeof scene === 'string') return scene;
  const { exportScene, WEB_DIR } = await import('../adapters/export-scenes.ts');
  if (exportIsCurrent(WEB_DIR, scene.name, body)) return { scene: scene.name, glb: join(WEB_DIR, `${scene.name}.glb`), exported: false };
  return { scene: scene.name, glb: exportScene(scene, body), exported: true };
}
