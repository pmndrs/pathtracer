// VDB-P1.10: the read-counting twin of the lean NanoVDB reader returns the library's samples (so it reads the right words) and counts what the layout says it must.
import { NvdbFile, vdbSampleTrilinearCpu, writeNvdb } from '@pmndrs/vdb/tools';
import { describe, expect, it } from 'vitest';
import { NanovdbReadCounter } from './nanovdb-reads.ts';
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

  it("returns vdbSampleTrilinearCpu's value (outside 'zero') at 20,000 points inside, across the faces and outside, with a cold or a carried accessor", () => {
    const c = new NanovdbReadCounter(IMAGE);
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

  it('counts: 8 value words + one tree descent (1 tile count, 2 key words, 1 child, 2 mask + 2 offset words) when all taps share a leaf; nothing outside the box', () => {
    const c = new NanovdbReadCounter(IMAGE);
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

  it('the constants of accessor and walk set-up match the module text (a reader change must be re-counted)', () => {
    const text = nanovdbModuleWgsl({ brick: true, minima: true });
    const body = (name: string): string => text.slice(text.indexOf(`fn ${name}(`), text.indexOf('\nfn ', text.indexOf(`fn ${name}(`) + 4));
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
    expect(body('vdb_ln_find').match(/for \(/g)).toHaveLength(1);
  });
});
