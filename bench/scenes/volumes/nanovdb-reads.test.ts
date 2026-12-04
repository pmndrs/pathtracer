// VDB-P1.10: the read-counting twin of the lean NanoVDB reader returns the library's samples (so it reads the right words) and counts what the layout says it must.
import { NvdbFile, vdbSampleTrilinearCpu, writeNvdb } from '@pmndrs/vdb/tools';
import { describe, expect, it } from 'vitest';
import { NANOVDB_CACHES, NanovdbReadCounter } from './nanovdb-reads.ts';
import { nanovdbImageFromDense, nanovdbModuleWgsl } from './vdb-nanovdb.ts';

const RES = [40, 24, 33] as const;
function block(): Float32Array {
  const [nx, ny, nz] = RES;
  const d = new Float32Array(nx * ny * nz);
  let s = 0x1234567;
  const rnd = (): number => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const r = rnd();
    d[i + nx * (j + ny * k)] = i >= 16 && i < 32 && j < 8 ? 0 : Math.fround(0.05 + r * 2); // two empty leaves through z; every other voxel > 0
  }
  return d;
}
const DENSE = block();
const IMAGE = nanovdbImageFromDense(DENSE, RES);

describe('NanovdbReadCounter (VDB-P1.10)', () => {
  it('reads the index bounding box of the image (the box the file metadata reports)', () => {
    const c = new NanovdbReadCounter(IMAGE);
    const meta = NvdbFile.fromArrayBuffer(writeNvdb([IMAGE])).grids[0]!;
    expect(c.lo).toEqual(meta.indexBBox.min);
    expect(c.hi).toEqual(meta.indexBBox.max);
    expect(c.lo).toEqual([0, 0, 0]);
    expect(c.hi).toEqual([RES[0] - 1, RES[1] - 1, RES[2] - 1]);
  });

  it.each(NANOVDB_CACHES)("cache '%s': returns vdbSampleTrilinearCpu's value (outside 'zero') at 20,000 points inside, across the faces and outside, with a cold or a carried accessor", (cache) => {
    const c = new NanovdbReadCounter(IMAGE, cache);
    let s = 99;
    const rnd = (): number => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
    const warm = c.accessor();
    let worst = 0, nonZero = 0;
    for (let n = 0; n < 20000; n++) {
      const p: [number, number, number] = [Math.fround(-3 + rnd() * (RES[0] + 5)), Math.fround(-3 + rnd() * (RES[1] + 5)), Math.fround(-3 + rnd() * (RES[2] + 5))];
      const ref = vdbSampleTrilinearCpu(IMAGE, p, { outside: 'zero' });
      if (ref !== 0) nonZero++;
      worst = Math.max(worst, Math.abs(c.sample(c.accessor(), p[0], p[1], p[2]) - ref), Math.abs(c.sample(warm, p[0], p[1], p[2]) - ref));
    }
    expect(nonZero).toBeGreaterThan(8000);
    expect(worst).toBeLessThanOrEqual(1e-6); // the library sums in f64, the WGSL (and this twin) in f32
  });

  it("cache 'leaf' counts: 8 value words + one tree descent (1 tile count, 2 key words, 1 child, 2 mask + 2 offset words) when all taps share a leaf; nothing outside the box", () => {
    const c = new NanovdbReadCounter(IMAGE, 'leaf');
    // base voxel (2, 10, 3): taps 2..3, 10..11, 3..4, all in the leaf at (0, 8, 0)
    c.sample(c.accessor(), 2.5, 10.5, 3.5);
    expect(c.reads).toBe(8 + 8);
    // carried accessor, next lookup in the same leaf: only the 8 values
    const acc = c.accessor();
    c.sample(acc, 2.5, 10.5, 3.5);
    c.reset();
    c.sample(acc, 4.25, 12.75, 5.5);
    expect(c.reads).toBe(8);
    // far outside the box: no read at all
    c.reset();
    expect(c.sample(c.accessor(), -5, 3, 3)).toBe(0);
    expect(c.sample(c.accessor(), 3, 3, RES[2] + 2)).toBe(0);
    expect(c.reads).toBe(0);
    // taps straddling a leaf face in x (7 | 8): the one-leaf cache flips at every x step, 8 descents
    c.reset();
    c.sample(c.accessor(), 7.5, 10.5, 3.5);
    expect(c.reads).toBe(8 * 8 + 8);
    // an empty leaf (a lower-node tile, never cached): every tap descends to the lower node's mask (tile count, 2 key words, child, upper mask, upper offset, lower mask: 7 words)
    // and reads the tile value
    c.reset();
    expect(c.sample(c.accessor(), 20.5, 2.5, 3.5)).toBe(0);
    expect(c.reads).toBe(8 * (7 + 1));
  });

  // The words of pmndrs/vdb's P1.16 table ("one trilinear sample is, per cache"), on this grid: one root tile, so root -> lower node is 6 words (tile count, 2 key words, child,
  // upper mask bit, upper entry), the lower node's child lookup 2 (mask bit, table entry), a voxel 1.
  it("cache 'lowerLeaf' counts: 8 in the cached leaf, 10 in another leaf of the cached lower node, 12 / 16 / 24 across a leaf face in z / y / x, 6 more in a new lower node", () => {
    const c = new NanovdbReadCounter(IMAGE, 'lowerLeaf');
    const acc = c.accessor();
    c.sample(acc, 2.5, 10.5, 3.5); // cold: lower node 6 + leaf 2 + 8 values
    expect(c.reads).toBe(6 + 2 + 8);
    const next = (x: number, y: number, z: number): number => {
      c.reset();
      c.sample(acc, x, y, z);
      return c.reads;
    };
    expect(next(4.25, 12.75, 5.5)).toBe(8); // the cached leaf
    expect(next(34.5, 18.5, 2.5)).toBe(2 + 8); // another leaf, same lower node
    expect(next(34.5, 18.5, 7.5)).toBe(8 + 2); // z face from the lower of its two leaves: one change (taps run x fastest, z slowest)
    expect(next(2.5, 10.5, 3.5)).toBe(2 + 8);
    expect(next(34.5, 18.5, 7.5)).toBe(8 + 2 * 2); // z face from elsewhere: two changes
    expect(next(34.5, 15.5, 2.5)).toBe(8 + 4 * 2); // y face: four changes
    expect(next(7.5, 10.5, 3.5)).toBe(8 + 8 * 2); // x face: every tap changes leaf
    expect(next(7.5, 15.5, 7.5)).toBe(8 + 8 * 2); // a leaf corner: 8 leaves
    // an empty leaf is a tile of the lower node: mask bit + the tile value per tap, never cached as a leaf
    expect(next(20.5, 2.5, 3.5)).toBe(8 * (1 + 1));
    // a new accessor in the cached-leaf case costs the lower-node walk again: what one accessor per segment saves, besides the 15 words of its set-up
    c.reset();
    c.sample(c.accessor(), 4.25, 12.75, 5.5);
    expect(c.reads).toBe(6 + 2 + 8);
  });

  it("cache 'lower' counts: 24 words per sample wherever the taps fall in the cached lower node (child lookup 2 + value 1 per tap)", () => {
    const c = new NanovdbReadCounter(IMAGE, 'lower');
    const acc = c.accessor();
    c.sample(acc, 2.5, 10.5, 3.5);
    expect(c.reads).toBe(6 + 24);
    for (const p of [[4.25, 12.75, 5.5], [34.5, 18.5, 2.5], [34.5, 18.5, 7.5], [34.5, 15.5, 2.5], [7.5, 10.5, 3.5], [7.5, 15.5, 7.5]] as const) {
      c.reset();
      c.sample(acc, p[0], p[1], p[2]);
      expect(c.reads, p.join(' ')).toBe(24);
    }
    c.reset();
    c.sample(acc, 20.5, 2.5, 3.5); // tiles: mask bit + tile value
    expect(c.reads).toBe(8 * 2);
  });

  it("a lower-node change costs the root walk again: 'lowerLeaf' and 'lower' re-walk once per change, 'leaf' per leaf", () => {
    // a grid that spans two lower nodes along x (128 voxels each)
    const res = [136, 8, 8] as const;
    const d = Float32Array.from({ length: res[0] * res[1] * res[2] }, (_, n) => 1 + (n % 7) * 0.125); // not constant: a constant leaf is stored as a tile of its lower node
    const image = nanovdbImageFromDense(d, res);
    const at = (cache: (typeof NANOVDB_CACHES)[number], x: number): number => {
      const c = new NanovdbReadCounter(image, cache);
      const acc = c.accessor();
      c.sample(acc, 100.5, 2.5, 2.5);
      c.reset();
      expect(c.sample(acc, x, 2.5, 2.5)).toBeGreaterThan(1);
      return c.reads;
    };
    // taps x = 127 | 128: the first tap is in the cached lower node (child lookup + value), then the lower node changes at every x step (7 walks from the root)
    expect(at('lowerLeaf', 127.5)).toBe(2 + 1 + 7 * (6 + 2 + 1));
    expect(at('lower', 127.5)).toBe(2 + 1 + 7 * (6 + 2 + 1));
    expect(at('leaf', 127.5)).toBe(8 * (8 + 1));
    // inside the second lower node, coming from the first: one walk
    expect(at('lowerLeaf', 130.5)).toBe(6 + 2 + 8);
    expect(at('lower', 130.5)).toBe(6 + 24);
    expect(at('leaf', 130.5)).toBe(8 + 8);
  });

  it('distinct words: a word read twice in one sample counts once', () => {
    const c = new NanovdbReadCounter(IMAGE, 'lower');
    const acc = c.accessor();
    c.sample(acc, 2.5, 10.5, 3.5);
    c.reset();
    c.sample(acc, 4.25, 12.75, 5.5); // 8 taps in one leaf: the same mask word and table entry 8 times, 8 values
    expect(c.reads).toBe(24);
    expect(c.distinct).toBe(1 + 1 + 8);
  });

  it('the constants of accessor and walk set-up match the module text (a reader change must be re-counted)', () => {
    const text = nanovdbModuleWgsl({ brick: true, minima: true });
    const body = (name: string, from = text): string => from.slice(from.indexOf(`fn ${name}(`), from.indexOf('\nfn ', from.indexOf(`fn ${name}(`) + 4));
    const init = body('vdbAccessorInit');
    expect(init.match(/vdbGridType\(g\)/g)).toHaveLength(1);
    expect(init.match(/vdb_rec\(/g)).toHaveLength(1);
    expect(init.match(/vdb_ln_w\(/g)).toHaveLength(1);
    expect(init).toContain('vdbIndexMin(g)');
    expect(init).toContain('vdbIndexMax(g)');
    expect(body('vdbIndexMin').match(/vdb_rec\(/g)).toHaveLength(3);
    expect(body('vdb_live')).toContain('vdbGridCount() && (vdb_rec(g, VDB_REC_FLAGS)');
    const walk = body('vdbMajorantInit');
    expect(walk.slice(0, walk.indexOf('let c = vdb_maj_clip(vec3f(vdbIndexMin')).match(/vdb_rec\(|vdb_load\(/g)).toHaveLength(3 + 1 + 3 + 3 + 1); // + vdb_live (2) = 13
    const next = body('vdbMajorantNext');
    expect(next.match(/vdb_load\(/g)).toHaveLength(2); // the bound, and the minimum when the range has minima
    // the default module caches the lower node: the descent is split in two, and the twin's `lower` / `down` follow these loads
    const lower = body('vdb_ln_lower');
    expect(lower.match(/for \(/g)).toHaveLength(1);
    expect(lower.match(/vdb_ln_w\(|vdb_ln_bit\(/g)).toHaveLength(1 + 2 + 2 + 1 + 1); // tile count; 2 key words; child (+ the tile state when it is 0); upper mask bit; upper entry
    expect(body('vdb_ln_down').match(/vdb_ln_w\(|vdb_ln_bit\(/g)).toHaveLength(2);
    expect(body('vdbReadValue')).toContain('(*acc).la == 0u || any((ijk & vec3i(-128)) != (*acc).lk)');
    expect(text).not.toContain('qk');
    expect(text).not.toContain('fn vdb_ln_find(');
    // cache 'leaf' is the reader of the first build: one descent function
    const leaf = nanovdbModuleWgsl({ brick: true, minima: true, cache: 'leaf' });
    expect(body('vdb_ln_find', leaf).match(/for \(/g)).toHaveLength(1);
    expect(leaf).not.toContain('fn vdb_ln_lower(');
    // cache 'lowerLeaf': the leaf in the leaf slot and a second key for the lower node, the same two descent functions
    const both = nanovdbModuleWgsl({ brick: true, minima: true, cache: 'lowerLeaf' });
    expect(body('vdbReadValue', both)).toContain('(*acc).qa == 0u || any((ijk & vec3i(-128)) != (*acc).qk)');
    expect(body('vdb_ln_lower', both)).toBe(lower);
  });
});
