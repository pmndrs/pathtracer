import { describe, expect, it } from 'vitest';
import { decodeNetworkFile, encodeNetworkFile, networkKey, usableNetwork, type SavedNetwork } from './network-store.ts';
import { usableOptimizer, type OptimizerState } from './optimizer-state.ts';

const parts = { sceneHash: 'abc', network: 'mlp-64x3|lambert', maxDepth: 4 };
const entry = (over: Partial<SavedNetwork> = {}): SavedNetwork => ({ key: networkKey(parts), lighting: 'L', weights: new Float32Array([0.1, -0.2, 0.3]), trained: { frames: 50, steps: 200 }, savedAt: 1, ...over });

describe('saved network', () => {
  it('keys on the scene, the network and the path length', () => {
    const key = networkKey(parts);
    expect(networkKey({ ...parts })).toBe(key);
    expect(networkKey({ ...parts, sceneHash: 'abd' })).not.toBe(key);
    expect(networkKey({ ...parts, network: 'mlp-64x3|off' })).not.toBe(key);
    expect(networkKey({ ...parts, maxDepth: 5 })).not.toBe(key);
  });

  it('is usable only for the same key, lighting and weight count', () => {
    const key = networkKey(parts);
    expect(usableNetwork(entry(), key, 'L', 3)).toBe(true);
    expect(usableNetwork(undefined, key, 'L', 3)).toBe(false);
    expect(usableNetwork(entry(), key + 'x', 'L', 3)).toBe(false);
    expect(usableNetwork(entry(), key, 'lamps off', 3)).toBe(false);
    expect(usableNetwork(entry(), key, 'L', 4)).toBe(false);
  });

  it('refuses a network that never trained or holds a non-finite weight', () => {
    const key = networkKey(parts);
    expect(usableNetwork(entry({ trained: { frames: 0, steps: 0 } }), key, 'L', 3)).toBe(false);
    expect(usableNetwork(entry({ weights: new Float32Array([0.1, NaN, 0.3]) }), key, 'L', 3)).toBe(false);
  });
});

describe('stale entries (V476)', () => {
  const full = { ...parts, fingerprint: 'f00d', target: '["mlp","default",1,4]' };

  it('keys on the scene copy and the training target as well', () => {
    const key = networkKey(full);
    expect(networkKey({ ...full })).toBe(key);
    expect(networkKey({ ...full, fingerprint: 'f00e' })).not.toBe(key);
    expect(networkKey({ ...full, target: '["mlp","default",1,3]' })).not.toBe(key);
    // Without the new parts the key is the old one: existing entries keep their meaning.
    expect(networkKey(parts)).toBe('v1|abc|mlp-64x3|lambert|d4');
    expect(networkKey(parts)).not.toBe(key);
  });

  it('refuses an entry saved before a material or an emitter was edited (same SceneDesc hash, other scene copy)', () => {
    const before = entry({ key: networkKey(full) });
    const edited = networkKey({ ...full, fingerprint: 'beef' });
    expect(usableNetwork(before, networkKey(full), 'L', 3)).toBe(true);
    expect(usableNetwork(before, edited, 'L', 3)).toBe(false);
  });

  it('refuses an entry saved with other cache settings (path depth of the training target)', () => {
    const before = entry({ key: networkKey(full) });
    expect(usableNetwork(before, networkKey({ ...full, target: '["mlp","default",1,8]' }), 'L', 3)).toBe(false);
  });
});

describe('optimiser state (V475)', () => {
  const state = (n: number, over: Partial<OptimizerState> = {}): OptimizerState => ({ master: new Float32Array(n).fill(0.5), moments: new Float32Array(2 * n).fill(0.01), step: 10, beta1t: 0.35, beta2t: 0.99, ...over });

  it('fits an engine of the same size only, and only when finite', () => {
    expect(usableOptimizer(state(3), 3)).toBe(true);
    expect(usableOptimizer(undefined, 3)).toBe(false);
    expect(usableOptimizer(state(3), 4)).toBe(false);
    expect(usableOptimizer(state(3, { moments: new Float32Array(3) }), 3)).toBe(false);
    expect(usableOptimizer(state(3, { master: new Float32Array([1, NaN, 2]) }), 3)).toBe(false);
    expect(usableOptimizer(state(3, { step: 0 }), 3)).toBe(false);
  });
});

describe('network file (V477)', () => {
  it('round-trips an entry without the optimiser', () => {
    const e = entry({ savedAt: 42 });
    const back = decodeNetworkFile(encodeNetworkFile(e));
    expect(back).toEqual(e);
    expect(back.optimizer).toBeUndefined();
  });

  it('round-trips the optimiser bit for bit, at an unaligned offset', () => {
    const n = 5;
    const weights = Float32Array.from({ length: n }, (_, i) => Math.fround(Math.sin(i + 1)));
    const optimizer: OptimizerState = { master: Float32Array.from({ length: n }, (_, i) => Math.fround(i * 0.37 - 1)), moments: Float32Array.from({ length: 2 * n }, (_, i) => Math.fround(1 / (i + 3))), step: 123, beta1t: Math.fround(0.9 ** 123), beta2t: Math.fround(0.999 ** 123) };
    const e = entry({ weights, optimizer, key: 'k|ünï|d4' });
    const bytes = encodeNetworkFile(e);
    expect(bytes.length).toBeGreaterThan(n * 16);
    const shifted = new Uint8Array(bytes.length + 3);
    shifted.set(bytes, 3);
    const back = decodeNetworkFile(shifted.subarray(3));
    expect(back).toEqual(e);
    expect(back.optimizer!.moments).toEqual(optimizer.moments);
  });

  it('rejects a file that is not one, a newer format and a truncated one', () => {
    const bytes = encodeNetworkFile(entry());
    expect(() => decodeNetworkFile(new Uint8Array(32))).toThrow(/magic/);
    const newer = bytes.slice();
    new DataView(newer.buffer).setUint32(4, 2, true);
    expect(() => decodeNetworkFile(newer)).toThrow(/format/);
    expect(() => decodeNetworkFile(bytes.subarray(0, bytes.length - 4))).toThrow(/bytes/);
  });
});
