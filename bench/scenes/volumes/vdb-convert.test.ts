// VDB-P1.11: `convertVdbFile` reads all three voxel sizes (it used the x size for every axis), on a synthetic parsed file (no .vdb, no @pmndrs/vdb).
import { describe, expect, it } from 'vitest';
import { convertVdbFile, type VdbFileLike } from './vdb-convert.ts';

/** One 8^3 leaf at `origin` with every voxel active; value = 1 + (x + 2 y + 3 z) / 64 of the leaf-local voxel (OpenVDB leaf order, x slowest). */
function oneLeaf(voxelSize: number[], origin: [number, number, number] = [8, 16, -8]): VdbFileLike {
  const values = new Float32Array(512);
  for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) for (let z = 0; z < 8; z++) values[x * 64 + y * 8 + z] = 1 + (x + 2 * y + 3 * z) / 64;
  const valueMask = new Uint32Array(16).fill(0xffffffff);
  return {
    grids: [{
      name: 'density',
      gridType: 'Tree_float_5_4_3',
      indexBBox: { min: [...origin], max: origin.map((o) => o + 7) },
      activeVoxelCount: 512n,
      transform: { voxelSize },
      iterLeaves: () => [{ origin: [...origin], values, valueMask }],
    }],
  };
}

describe('convertVdbFile voxel sizes (VDB-P1.11)', () => {
  it('a non-cubic voxel gives per-axis bounds: extent = cells x downsample x that axis voxel size', () => {
    const vs = [0.5, 1, 2];
    for (const [down, border] of [[2, 2], [1, 0], [4, 1]] as const) {
      const out = convertVdbFile(oneLeaf(vs), 'synthetic.vdb', 'sha', { downsample: down, border });
      const cells = Math.ceil(8 / down) + 2 * border;
      expect(out.resolution).toEqual([cells, cells, cells]);
      const origin = [8, 16, -8];
      for (let a = 0; a < 3; a++) {
        expect(out.bounds[1][a]! - out.bounds[0][a]!).toBeCloseTo(cells * down * vs[a]!, 10);
        // the first cell block starts half a voxel before the first voxel centre, `border` blocks earlier
        expect(out.bounds[0][a]).toBeCloseTo((origin[a]! - 0.5 - border * down) * vs[a]!, 10);
      }
      expect(out.source.voxelSizeXYZ).toEqual(vs);
      expect(out.source.voxelSize).toBe(0.5); // the x size, as the sidecars of existing assets record it
    }
  });

  it('a cubic voxel gives the bounds of before (x size on every axis), and the density does not depend on the voxel size', () => {
    const cubic = convertVdbFile(oneLeaf([0.25, 0.25, 0.25]), 'synthetic.vdb', 'sha');
    const res = cubic.resolution;
    for (let a = 0; a < 3; a++) expect(cubic.bounds[1][a]! - cubic.bounds[0][a]!).toBeCloseTo(res[a]! * 2 * 0.25, 12);
    const skewed = convertVdbFile(oneLeaf([0.5, 1, 2]), 'synthetic.vdb', 'sha');
    expect(skewed.density).toEqual(cubic.density);
    expect(skewed.peak).toBe(cubic.peak);
    expect(Math.max(...cubic.density)).toBe(1);
  });

  it('a mirrored axis (negative voxel size) still gives a box with min < max', () => {
    const out = convertVdbFile(oneLeaf([-0.5, 1, 2]), 'synthetic.vdb', 'sha');
    for (let a = 0; a < 3; a++) expect(out.bounds[1][a]!).toBeGreaterThan(out.bounds[0][a]!);
    expect(out.source.voxelSizeXYZ).toEqual([0.5, 1, 2]);
  });
});
