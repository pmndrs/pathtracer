import { describe, expect, it } from 'vitest';
import { RESERVED, balanced, declaredIdentifiers } from '../../raytracer/src/wgsl-names.testutil.ts';
import type { MlpShape } from './config.ts';
import { DEFAULT_HASH_GRID, DEFAULT_HASH_GRID_TRAIN, HashGridAdam, hashGridAccumulate, hashGridBatchGradient, encodeHashGridInput, hashGridEncode, hashGridEncodeWgsl, hashGridFixedClip, hashGridIndex, hashGridLayout, hashGridUpdateWgsl, initHashGrid, validateHashGrid, type HashGridConfig } from './hashgrid.ts';
import { DEFAULT_TRAIN } from './config.ts';
import { forward, initWeights, luminance } from './oracle.ts';
import { Rng } from './rng.ts';

const SMALL: MlpShape = { inputs: 16, width: 8, hidden: 2, outputs: 3 };
const CFG2: HashGridConfig = { dims: 2, levels: 4, features: 2, log2TableSize: 6, baseResolution: 4, perLevelScale: 2 };
const CFG3: HashGridConfig = { dims: 3, levels: 3, features: 1, log2TableSize: 6, baseResolution: 3, perLevelScale: 2 };

describe('hash grid layout', () => {
  it('stores a level densely when (res+1)^D fits in T, else hashed at T entries', () => {
    const l = hashGridLayout({ ...CFG2, log2TableSize: 8 });
    expect(l.resolutions).toEqual([4, 8, 16, 32]);
    expect(l.sizes).toEqual([25, 81, 256, 256]);
    expect(l.hashed).toEqual([false, false, true, true]);
    expect(l.entries).toBe(25 + 81 + 256 + 256);
    expect(l.params).toBe(l.entries * 2);
    expect(l.width).toBe(8);
  });

  it('indices stay inside their level', () => {
    const l = hashGridLayout(CFG3);
    for (let lev = 0; lev < CFG3.levels; lev++) {
      const res = l.resolutions[lev] as number;
      for (let x = 0; x <= res; x++) for (let y = 0; y <= res; y++) for (let z = 0; z <= res; z++) {
        const i = hashGridIndex(CFG3, l, lev, x, y, z);
        expect(i).toBeGreaterThanOrEqual(l.offsets[lev] as number);
        expect(i).toBeLessThan(l.offsets[lev + 1] as number);
      }
    }
  });

  it('a dense level is a bijection of its vertices', () => {
    const cfg = { ...CFG2, log2TableSize: 8 };
    const l = hashGridLayout(cfg);
    const seen = new Set<number>();
    for (let x = 0; x <= 8; x++) for (let y = 0; y <= 8; y++) seen.add(hashGridIndex(cfg, l, 1, x, y, 0));
    expect(seen.size).toBe(81);
  });

  it('rejects bad configs', () => {
    expect(() => validateHashGrid({ ...CFG2, features: 3 as 2 })).toThrow(/features/);
    expect(() => validateHashGrid({ ...CFG2, perLevelScale: 0.5 })).toThrow(/perLevelScale/);
  });
});

describe('hash grid forward', () => {
  it('a constant table reproduces the constant (weights sum to one)', () => {
    for (const cfg of [CFG2, CFG3]) {
      const l = hashGridLayout(cfg);
      const table = new Float32Array(l.params).fill(0.5);
      const out = new Float64Array(l.width);
      const rng = new Rng(3);
      for (let i = 0; i < 50; i++) {
        hashGridEncode(cfg, table, [rng.next(), rng.next(), rng.next()], out);
        for (const v of out) expect(v).toBeCloseTo(0.5, 12);
      }
    }
  });

  it('is continuous across cell boundaries and clamps outside [0, 1]', () => {
    const table = initHashGrid(CFG2, 5).map((v) => v * 1e4);
    const a = new Float64Array(8);
    const b = new Float64Array(8);
    hashGridEncode(CFG2, table, [0.25 - 1e-9, 0.6], a);
    hashGridEncode(CFG2, table, [0.25 + 1e-9, 0.6], b);
    for (let i = 0; i < 8; i++) expect(Math.abs((a[i] as number) - (b[i] as number))).toBeLessThan(1e-6);
    hashGridEncode(CFG2, table, [-3, 7], a);
    hashGridEncode(CFG2, table, [0, 1], b);
    expect(Array.from(a)).toEqual(Array.from(b));
  });

  it('interpolates linearly between two vertices of a dense level', () => {
    const cfg: HashGridConfig = { dims: 2, levels: 1, features: 1, log2TableSize: 8, baseResolution: 4, perLevelScale: 1 };
    const l = hashGridLayout(cfg);
    const table = new Float32Array(l.params);
    for (let i = 0; i < table.length; i++) table[i] = i;
    const out = new Float64Array(1);
    hashGridEncode(cfg, table, [0.25, 0.25], out); // exactly vertex (1, 1): index 1 + 5
    expect(out[0]).toBeCloseTo(6, 12);
    hashGridEncode(cfg, table, [0.375, 0.25], out); // halfway to vertex (2, 1): index 7
    expect(out[0]).toBeCloseTo(6.5, 12);
  });
});

describe('hash grid gradient', () => {
  it('accumulate equals the finite difference of the encoding, per table entry', () => {
    for (const cfg of [CFG2, CFG3]) {
      const l = hashGridLayout(cfg);
      const table = Float64Array.from(initHashGrid(cfg, 11), (v) => v * 1e4);
      const rng = new Rng(9);
      const pos = [rng.next(), rng.next(), rng.next()];
      const dOut = Float64Array.from({ length: l.width }, () => rng.next() - 0.5);
      const grad = new Float64Array(l.params);
      hashGridAccumulate(cfg, pos, dOut, grad);
      const f = (t: Float64Array) => {
        const o = new Float64Array(l.width);
        hashGridEncode(cfg, t, pos, o);
        return o.reduce((s, v, i) => s + v * (dOut[i] as number), 0);
      };
      let touched = 0;
      for (let i = 0; i < l.params; i++) {
        const h = 1e-3;
        const up = Float64Array.from(table);
        const dn = Float64Array.from(table);
        up[i] = (up[i] as number) + h;
        dn[i] = (dn[i] as number) - h;
        expect((f(up) - f(dn)) / (2 * h)).toBeCloseTo(grad[i] as number, 8);
        if (grad[i] !== 0) touched++;
      }
      expect(touched).toBeGreaterThan(0);
    }
  });

  it('batch table gradient equals the finite difference of the mean loss (through the MLP)', () => {
    const weights = initWeights(SMALL, 2);
    const table = Float64Array.from(initHashGrid(CFG2, 4), (v) => v * 2e3);
    const rng = new Rng(21);
    const n = 6;
    const positions = Float64Array.from({ length: n * 2 }, () => rng.next());
    const targets = Float64Array.from({ length: n * 3 }, () => rng.next() * 2);
    const g = hashGridBatchGradient(CFG2, SMALL, weights, table, positions, targets, n);
    // The oracle's loss holds the luminance denominator constant (no gradient through it), so differentiate the same loss with the
    // denominators frozen at the base table.
    const outputs = (t: Float64Array) =>
      Array.from({ length: n }, (_, r) => {
        const x = encodeHashGridInput(CFG2, t, [positions[2 * r] as number, positions[2 * r + 1] as number], SMALL.inputs, new Float64Array(SMALL.inputs));
        return forward(SMALL, weights, x).output;
      });
    const denominators = outputs(table).map((y) => luminance(y) ** 2 + DEFAULT_TRAIN.lossEpsilon);
    const loss = (t: Float64Array) =>
      outputs(t).reduce((acc, y, r) => acc + [0, 1, 2].reduce((s, c) => s + ((y[c] as number) - (targets[3 * r + c] as number)) ** 2, 0) / (denominators[r] as number) / n, 0);
    const l = hashGridLayout(CFG2);
    let checked = 0;
    for (let i = 0; i < l.params; i += 3) {
      const h = 1e-4;
      const up = Float64Array.from(table);
      const dn = Float64Array.from(table);
      up[i] = (up[i] as number) + h;
      dn[i] = (dn[i] as number) - h;
      const fd = (loss(up) - loss(dn)) / (2 * h);
      const a = g.tableGradient[i] as number;
      expect(Math.abs(fd - a)).toBeLessThan(1e-4 * Math.max(1, Math.abs(a)));
      checked++;
    }
    expect(checked).toBeGreaterThan(10);
  });

  it('Adam moves only touched parameters when sparse, all with momentum when dense', () => {
    const l = hashGridLayout(CFG2);
    const table = new Float32Array(l.params);
    const grad = new Float64Array(l.params);
    grad[5] = 0.25;
    const dense = new HashGridAdam(table, { ...DEFAULT_HASH_GRID_TRAIN, sparse: false });
    const sparse = new HashGridAdam(table, { ...DEFAULT_HASH_GRID_TRAIN, sparse: true });
    dense.apply(grad);
    sparse.apply(grad);
    expect(dense.table[5]).toBeCloseTo(-0.01, 6); // first Adam step is lr times the sign
    expect(sparse.table[5]).toBe(dense.table[5]);
    dense.apply(new Float64Array(l.params));
    sparse.apply(new Float64Array(l.params));
    expect(dense.table[5]).not.toBe(sparse.table[5]); // momentum keeps moving the dense one
    expect(dense.table[6]).toBe(0);
  });
});

describe('hash grid WGSL text', () => {
  const shape: MlpShape = { inputs: 64, width: 64, hidden: 5, outputs: 3 };
  it('lookup and update modules are balanced and use no reserved identifier', () => {
    const hooks = 'fn nnHgRecordPos(r: u32) -> vec3f { return vec3f(f32(r), 0.0, 0.0); }';
    for (const cfg of [DEFAULT_HASH_GRID, { ...DEFAULT_HASH_GRID, dims: 3 as const, features: 4 as const }]) {
      for (const scatter of ['cas', 'fixed'] as const) {
        const code = hashGridUpdateWgsl(cfg, { ...DEFAULT_HASH_GRID_TRAIN, scatter }, shape, 'f32', 16384, hooks);
        expect(balanced(code)).toBe(true);
        expect(balanced(hashGridEncodeWgsl(cfg))).toBe(true);
        expect([...declaredIdentifiers(code)].filter((n) => RESERVED.has(n))).toEqual([]);
        expect([...declaredIdentifiers(hashGridEncodeWgsl(cfg))].filter((n) => RESERVED.has(n))).toEqual([]);
        expect(code).toContain(scatter === 'cas' ? 'atomicCompareExchangeWeak' : 'atomic<i32>');
      }
    }
  });

  it('the fixed-point clip leaves i32 headroom for the whole batch', () => {
    expect(hashGridFixedClip(16384, 1024)).toBe(64);
    expect(16384 * 64 * 1024).toBeLessThanOrEqual(2 ** 30);
  });
});
