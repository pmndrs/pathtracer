import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { getScene } from '../index.ts';
import { SMOKE_VDB, convertVdb } from './vdb-grid.ts';

// The OpenVDB smoke sample is a git-ignored download: `node bench/assets/fetch.ts --only vdb-smoke-sample` (VDB-P1.11: no sibling checkout, no WEBVDB_DIR).
const have = existsSync(SMOKE_VDB);

describe.skipIf(!have)('the OpenVDB smoke.vdb sample as a dense density (P5.v7)', () => {
  it('converts (in process: `parseVdb` comes from the `@pmndrs/vdb` dependency) to the grid the vol-vdb-smoke scene declares: peak 1, a zero border, the source mass', async () => {
    const out = await convertVdb(SMOKE_VDB);
    const meta = { resolution: out.resolution as number[], bounds: out.bounds as number[][], peakBeforeNormalisation: out.peak, source: out.source };
    const density = out.density;
    const med = getScene('vol-vdb-smoke').media!.plume!;
    expect(med.type).toBe('grid');
    if (med.type !== 'grid') return;
    expect(meta.resolution).toEqual([...med.resolution]);
    // the scene's box is the grid's bounds recentred on their centre (the mesh transform places it)
    for (let a = 0; a < 3; a++) expect((meta.bounds[1]![a]! - meta.bounds[0]![a]!) / 2).toBeCloseTo(med.bounds[1][a]!, 6);
    const [nx, ny, nz] = meta.resolution as [number, number, number];
    expect(density.length).toBe(nx * ny * nz);
    expect(density.reduce((a, v) => Math.max(a, v), 0)).toBe(1);
    let border = 0, sum = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const v = density[i + nx * (j + ny * k)]!;
      sum += v;
      if (Math.min(i, j, k, nx - 1 - i, ny - 1 - j, nz - 1 - k) < 2) border += v;
    }
    expect(border).toBe(0);
    expect(sum).toBeGreaterThan(0);
    expect(meta.source.activeVoxels).toBe(1049275);
    expect(meta.peakBeforeNormalisation).toBeCloseTo(5.38671875, 6);
    // the sample's voxels are cubic: all three sizes are the x size, so the bounds are what the x-only code gave
    expect(meta.source.voxelSizeXYZ).toEqual([meta.source.voxelSize, meta.source.voxelSize, meta.source.voxelSize]);
    expect(meta.source.sha256).toBe('09e5727dab14d1ef46532b9b731a8d2de4c1de333a97c443516fd8ae8ca8c03b');
  });
});
