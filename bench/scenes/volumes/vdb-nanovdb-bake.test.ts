// VDB-P1.8: the `.nvdb` asset of a dense density file holds the same voxels, bit for bit, in the same index space.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { NvdbFile, vdbReadValueF32Cpu } from '@pmndrs/vdb/tools';
import { describe, expect, it } from 'vitest';
import { getScene } from '../index.ts';
import { GENERATED_DIR } from './vdb-grid.ts';
import { bakeNvdbBytes, nvdbVoxelDifferences, readDense } from './vdb-nanovdb-bake.ts';

describe('bakeNvdbBytes (VDB-P1.8)', () => {
  const res = [19, 11, 23] as const;
  const dense = new Float32Array(res[0] * res[1] * res[2]);
  for (let n = 0; n < dense.length; n++) dense[n] = n % 7 === 0 ? 0 : Math.fround(Math.sin(n * 0.37) ** 2 * 5.38671875);

  it('writes a ZIP .nvdb whose every voxel centre reads the dense value bit for bit', () => {
    const { bytes, differing, imageBytes } = bakeNvdbBytes(dense, res);
    expect(differing).toBe(0);
    const file = NvdbFile.fromArrayBuffer(bytes);
    expect(file.grids).toHaveLength(1);
    expect(file.grids[0]!.name).toBe('density');
    expect(file.grids[0]!.gridType).toBe('Float');
    expect(file.grids[0]!.gridClass).toBe('FogVolume');
    expect(file.grids[0]!.indexBBox.min).toEqual([0, 0, 0]);
    expect(file.gridImage(0).byteLength).toBe(imageBytes);
    expect(bytes.byteLength).toBeLessThan(imageBytes); // compressed
    expect(vdbReadValueF32Cpu(file.gridImage(0), [3, 4, 5])).toBe(dense[3 + res[0] * (4 + res[1] * 5)]);
  });

  it('the check can fail: one voxel changed by one ulp, a -0, and a transposed grid are all counted', () => {
    const image = NvdbFile.fromArrayBuffer(bakeNvdbBytes(dense, res).bytes).gridImage(0);
    expect(nvdbVoxelDifferences(image, dense, res)).toBe(0);
    const ulp = dense.slice();
    const at = 5 + res[0] * (6 + res[1] * 7);
    const bits = new Uint32Array(ulp.buffer);
    bits[at]! += 1;
    expect(nvdbVoxelDifferences(image, ulp, res)).toBe(1);
    const negZero = dense.slice();
    negZero[0] = -0; // the image holds +0 there
    expect(dense[0]).toBe(0);
    expect(nvdbVoxelDifferences(image, negZero, res)).toBe(1);
    expect(nvdbVoxelDifferences(image, dense, [res[2], res[1], res[0]])).toBeGreaterThan(100);
    expect(() => bakeNvdbBytes(dense, [19, 11, 22])).toThrow(/values for/);
  });
});

const smokeF32 = join(GENERATED_DIR, 'vdb-smoke.f32');
describe.skipIf(!existsSync(smokeF32))('vdb-smoke.nvdb (VDB-P1.8; needs `node bench/scenes/volumes/vdb-grid.ts`)', () => {
  it('reproduces all 414,000 voxels of vdb-smoke.f32 (the grid the pbrt / Mitsuba references were rendered from), at the resolution the scene declares', () => {
    const { density, resolution } = readDense('vdb-smoke');
    const med = getScene('vol-vdb-smoke').media!.plume!;
    expect(med.type).toBe('grid');
    if (med.type !== 'grid') return;
    expect(resolution).toEqual([...med.resolution]);
    expect(density.length).toBe(414_000);
    const { bytes, differing } = bakeNvdbBytes(density, resolution);
    expect(differing).toBe(0);
    // independent of the builder's own check: every voxel again, and the peak the scene relies on
    const image = NvdbFile.fromArrayBuffer(bytes).gridImage(0);
    const [nx, ny, nz] = resolution;
    let max = 0, same = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const v = vdbReadValueF32Cpu(image, [i, j, k]);
      if (Object.is(v, density[i + nx * (j + ny * k)])) same++;
      max = Math.max(max, v);
    }
    expect(same).toBe(414_000);
    expect(max).toBe(1);
    // outside the grid the image reads its background, 0 (what pbrt and our dense lookup read there)
    for (const p of [[-1, 5, 5], [nx, 5, 5], [5, ny, 5], [5, 5, -1]] as [number, number, number][]) expect(vdbReadValueF32Cpu(image, p)).toBe(0);
  });

  const nvdb = join(GENERATED_DIR, 'vdb-smoke.nvdb');
  it.skipIf(!existsSync(nvdb))('the baked file on disk is that grid (run `node bench/scenes/volumes/vdb-nanovdb-bake.ts` after regenerating the .f32)', () => {
    const { density, resolution } = readDense('vdb-smoke');
    const raw = readFileSync(nvdb);
    const image = NvdbFile.fromArrayBuffer(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer).gridImage(0);
    expect(nvdbVoxelDifferences(image, density, resolution)).toBe(0);
  });
});
