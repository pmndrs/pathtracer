/**
 * Saved network per scene (N11.9): the trained weights of the radiance cache, kept in the browser (IndexedDB) so a scene the visitor has
 * seen before starts warm instead of showing plain path tracing through the warm-up gate.
 *
 * An entry is found by its key (scene description hash + everything that changes what the network means) and carries the lighting it was
 * trained under: a network trained for other lighting is stale and is not loaded. One entry per key: a save replaces it.
 */

/** Bump when the encoding, the network inputs or the training target change meaning: every older entry is then ignored. */
export const NETWORK_STORE_VERSION = 1;

import type { OptimizerState } from './optimizer-state.ts';

export interface SavedNetwork {
  key: string;
  /** The lighting the network learned (the controls' state as a string); a different value on load means stale. */
  lighting: string;
  weights: Float32Array;
  trained: { frames: number; steps: number };
  savedAt: number;
  /**
   * Adam state (master weights, moments, step; 2x the size, V475). Optional and absent by default, so entries without it keep their meaning
   * and `NETWORK_STORE_VERSION` stays: a loader that ignores it starts a new optimiser, as before.
   */
  optimizer?: OptimizerState;
}

export interface NetworkKeyParts {
  /** sha256 of the scene description, as `export-scenes.ts` computes it. */
  sceneHash: string;
  /** Network shape name, cache model, factorisation, material inputs, direction input: anything that changes the weights' meaning. */
  network: string;
  /** Path length the cache's training target is rendered at. */
  maxDepth: number;
  /**
   * Content fingerprint of the scene copy the shaders read (geometry, materials, emitters as built: `SceneCopy.fingerprint`). The SceneDesc
   * hash cannot see an edited model file or texture behind a name, nor a change in how the description is built into the copy (V476).
   */
  fingerprint?: string;
  /** The cache settings that change what a trained network means: query / train depth, termination, factorisation (`NrcCache.networkIdentity`). */
  target?: string;
}

export function networkKey(parts: NetworkKeyParts): string {
  return `v${NETWORK_STORE_VERSION}|${parts.sceneHash}|${parts.network}|d${parts.maxDepth}${parts.fingerprint ? `|c${parts.fingerprint}` : ''}${parts.target ? `|t${parts.target}` : ''}`;
}

/** A saved entry is usable for this session: same key, same lighting, the right number of finite weights. */
export function usableNetwork(entry: SavedNetwork | undefined, key: string, lighting: string, weightCount: number): entry is SavedNetwork {
  if (!entry || entry.key !== key || entry.lighting !== lighting) return false;
  if (!(entry.weights instanceof Float32Array) || entry.weights.length !== weightCount) return false;
  return entry.weights.every(Number.isFinite) && entry.trained.steps > 0;
}

/**
 * A file for a saved network (bench / Node path, V477): a 16-byte header (magic 'PTNN', format 1, JSON length, weight count), the JSON
 * (key, lighting, trained counts, optimiser scalars) padded to 4 bytes, then the f32 blocks: weights, and with an optimiser master + moments.
 */
const FILE_MAGIC = 0x4e4e5450; // 'PTNN' little-endian
const FILE_FORMAT = 1;

export function encodeNetworkFile(entry: SavedNetwork): Uint8Array {
  const o = entry.optimizer;
  const header = new TextEncoder().encode(JSON.stringify({ key: entry.key, lighting: entry.lighting, trained: entry.trained, savedAt: entry.savedAt, ...(o ? { optimizer: { step: o.step, beta1t: o.beta1t, beta2t: o.beta2t } } : {}) }));
  const jsonBytes = Math.ceil(header.length / 4) * 4;
  const n = entry.weights.length;
  const out = new Uint8Array(16 + jsonBytes + n * 4 + (o ? n * 12 : 0));
  const view = new DataView(out.buffer);
  view.setUint32(0, FILE_MAGIC, true);
  view.setUint32(4, FILE_FORMAT, true);
  view.setUint32(8, header.length, true);
  view.setUint32(12, n, true);
  out.set(header, 16);
  let at = 16 + jsonBytes;
  const put = (a: Float32Array) => {
    out.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), at);
    at += a.byteLength;
  };
  put(entry.weights);
  if (o) {
    put(o.master);
    put(o.moments);
  }
  return out;
}

export function decodeNetworkFile(bytes: Uint8Array): SavedNetwork {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 16 || view.getUint32(0, true) !== FILE_MAGIC) throw new Error('network file: bad magic');
  if (view.getUint32(4, true) !== FILE_FORMAT) throw new Error(`network file: format ${view.getUint32(4, true)} is not ${FILE_FORMAT}`);
  const jsonLength = view.getUint32(8, true);
  const n = view.getUint32(12, true);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(16, 16 + jsonLength))) as Omit<SavedNetwork, 'weights' | 'optimizer'> & { optimizer?: { step: number; beta1t: number; beta2t: number } };
  const base = 16 + Math.ceil(jsonLength / 4) * 4;
  const expected = base + n * 4 + (head.optimizer ? n * 12 : 0);
  if (bytes.byteLength !== expected) throw new Error(`network file: ${bytes.byteLength} bytes, expected ${expected}`);
  // Copies, so the arrays are aligned whatever the caller's byteOffset.
  const block = (index: number, count: number) => new Float32Array(bytes.slice(base + index * 4, base + (index + count) * 4).buffer);
  const entry: SavedNetwork = { key: head.key, lighting: head.lighting, trained: head.trained, savedAt: head.savedAt, weights: block(0, n) };
  if (head.optimizer) entry.optimizer = { ...head.optimizer, master: block(n, n), moments: block(2 * n, 2 * n) };
  return entry;
}

export async function sceneHash(scene: unknown): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(JSON.stringify(scene)));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

const DB = 'pathtracer-nrc';
const STORE = 'networks';

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: 'key' });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function run<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  try {
    return await new Promise<T>((resolve, reject) => {
      const request = work(db.transaction(STORE, mode).objectStore(STORE));
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  } finally {
    db.close();
  }
}

// Storage can be missing or blocked (private window, cleared site data): every call fails soft, the demo then simply starts cold.
export async function loadNetwork(key: string): Promise<SavedNetwork | undefined> {
  try {
    return await run<SavedNetwork | undefined>('readonly', (store) => store.get(key));
  } catch {
    return undefined;
  }
}

export async function saveNetwork(entry: SavedNetwork): Promise<boolean> {
  try {
    await run('readwrite', (store) => store.put(entry));
    return true;
  } catch {
    return false;
  }
}

export async function forgetNetwork(key: string): Promise<void> {
  try {
    await run('readwrite', (store) => store.delete(key));
  } catch {
    // nothing to forget
  }
}
