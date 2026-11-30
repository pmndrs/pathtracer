/**
 * P1.7 (`volumes.gridSource: 'nanovdb'`): a scene's dense density grid as a NanoVDB image in a `@pmndrs/vdb` grid pool, plus the WGSL module the kernels read it with.
 * Browser-safe (no node imports); the Node half that writes `.nvdb` assets is `vdb-nanovdb-bake.ts` (P1.8).
 *
 * The image keeps the dense grid's index space: voxel (i, j, k) of the array is index (i, j, k), background 0, so `gridWorldToIndex` (the medium table's rows) is unchanged and
 * the pool's own index-to-world map is never read. With the module's `outside: 'zero'` a trilinear `vdbSample` equals `gridDensity` (zero outside `[0, n - 1]`), and the
 * `align: 'pathtracer'` bricks equal `brickMajorants` (cell c covers voxels `[8c - 1, 8c + 7)`, `floor((n + 8) / 8)` cells per axis): checked in `vdb-nanovdb.test.ts`.
 */
import { PT_NANOVDB_SLOT } from '@pmndrs/pathtracer';
import { VDBGridPool, vdbCheckModule, vdbModuleWgsl, type VDBSlotModuleOptions } from '@pmndrs/vdb';
import { NvdbFile, vdbBrickMajorant, vdbBuildFromDense } from '@pmndrs/vdb/tools';

type Res = readonly [number, number, number];

/** x fastest (`i + nx (j + ny k)`: this repo's arrays, textures) -> x-major (`(i ny + j) nz + k`, z fastest: what `vdbBuildFromDense` reads). */
export function toXMajor(density: Float32Array, [nx, ny, nz]: Res): Float32Array {
  if (density.length !== nx * ny * nz) throw new RangeError(`toXMajor: ${density.length} values for ${nx} x ${ny} x ${nz}`);
  const out = new Float32Array(density.length);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out[(i * ny + j) * nz + k] = density[i + nx * (j + ny * k)] as number;
  return out;
}

/** The NanoVDB image (FloatGrid, fog volume, background 0) of a dense grid, in the grid's own index space. */
export function nanovdbImageFromDense(density: Float32Array, resolution: Res): Uint32Array {
  return vdbBuildFromDense(toXMajor(density, resolution), [resolution[0], resolution[1], resolution[2]], { gridName: 'density' });
}

/** The first grid image of a `.nvdb` file (`vdb-nanovdb-bake.ts` writes one grid per file). */
export function nanovdbImageFromFile(bytes: ArrayBuffer): Uint32Array {
  return NvdbFile.fromArrayBuffer(bytes).gridImage(0);
}

/** The module options of a kernel: the pool at group 2 binding 16, the lean reader, zero outside the grid; the brick walk (and its minima) only when the estimator uses them. */
export function nanovdbModuleOptions(o: { brick: boolean; minima: boolean; types?: VDBSlotModuleOptions['types'] }): VDBSlotModuleOptions {
  return {
    slot: { ...PT_NANOVDB_SLOT },
    types: o.types ?? ['float'],
    profile: o.brick ? 'majorant' : 'sample',
    ...(o.brick ? { majorant: 'brick' as const, minima: o.minima } : {}),
    outside: 'zero',
    reader: 'lean',
  };
}

/** The module text alone (no pool, no device): kernel-text tests and `bench/kernel-variants.ts`. */
export function nanovdbModuleWgsl(o: { brick: boolean; minima: boolean }): string {
  return vdbModuleWgsl(nanovdbModuleOptions(o));
}

export interface NanovdbBuild {
  /** Owned by the caller: `dispose()` it after the kernels that read it. */
  pool: VDBGridPool;
  wgsl: string;
  gridId: number;
  /** Bytes of the NanoVDB image and of its brick range in the pool (0 without bricks), against `denseBytes` (the r32float texture). */
  memory: { imageBytes: number; majorantBytes: number; poolBytes: number; denseBytes: number };
}

/**
 * One grid in a new pool. `nvdb`: the bytes of the scene's `.nvdb` asset when the page fetched one (P1.8), else the image is built from the dense array here.
 * `brick`: the pool also gets the brick majorants (`minima` when a residual / telescoping / decomposition estimator reads them).
 */
export async function buildNanovdb(device: GPUDevice, grid: { resolution: Res; density: Float32Array }, o: { brick: boolean; minima: boolean; nvdb?: ArrayBuffer }): Promise<NanovdbBuild> {
  const resolution: [number, number, number] = [grid.resolution[0], grid.resolution[1], grid.resolution[2]];
  const image = o.nvdb ? nanovdbImageFromFile(o.nvdb) : nanovdbImageFromDense(grid.density, resolution);
  const pool = await VDBGridPool.create(device, { label: 'pt nanovdb pool' });
  const majorant = o.brick ? vdbBrickMajorant(image, { align: 'pathtracer', resolution, minima: o.minima, outside: 'zero' }) : undefined;
  const gridId = pool.add(image, { label: 'pt grid', ...(majorant ? { majorant } : {}) });
  pool.flush();
  await pool.settled();
  const options = nanovdbModuleOptions({ brick: o.brick, minima: o.minima, types: [...pool.types] });
  vdbCheckModule(pool, options);
  const majorantBytes = majorant ? majorant.data.byteLength + (majorant.minima?.byteLength ?? 0) : 0;
  return { pool, wgsl: vdbModuleWgsl(options), gridId, memory: { imageBytes: image.byteLength, majorantBytes, poolBytes: pool.usedBytes, denseBytes: grid.density.byteLength } };
}
