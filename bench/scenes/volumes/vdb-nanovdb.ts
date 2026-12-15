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

/** The NanoVDB image (FloatGrid, fog volume, background 0) of a dense grid, in the grid's own index space. Our arrays are x fastest (`i + nx (j + ny k)`): read as they are. */
export function nanovdbImageFromDense(density: Float32Array, resolution: Res): Uint32Array {
  return vdbBuildFromDense(density, [resolution[0], resolution[1], resolution[2]], { gridName: 'density', layout: 'x-fastest' });
}

/** The first grid image of a `.nvdb` file (`vdb-nanovdb-bake.ts` writes one grid per file). */
export function nanovdbImageFromFile(bytes: ArrayBuffer): Uint32Array {
  return NvdbFile.fromArrayBuffer(bytes).gridImage(0);
}

/** What the lean accessor remembers between taps and lookups (`vdbModuleWgsl`'s `cache`, pmndrs/vdb P1.16). `'leaf'` is the reader of the first build. */
export type NanovdbCache = 'leaf' | 'lower' | 'lowerLeaf';

/** Where the walk's bounds come from (`brick` = the kernel runs the DDA-style walk `vdbMajorantInit` / `vdbMajorantNext`): `'brick'` the pool's 8^3 brick range (this repo's bricks), `'nodeMax'` the NanoVDB tree's own node maxima (no range, no extra data; #70). */
export type NanovdbWalk = 'brick' | 'nodeMax';

export interface NanovdbModuleChoice {
  brick: boolean;
  minima: boolean;
  /**
   * Only with `brick: true`. Default `'brick'`. `'nodeMax'` (pmndrs/vdb `majorant: 'nodeMax'`, issue #70) walks the tree's HDDA (leaf size 8, widening over tiles): the pool holds no brick range, and the module has to take the vendored
   * reader (`reader: 'lean'` has no march layer; the vendored accessor has its own cache, so `cache` does not apply). `vdbMajorantMinimum` is 0 there (a minorant of a non-negative field), so residual / decomposition read like plain.
   */
  walk?: NanovdbWalk;
  /**
   * Default `'lower'`: 23-26 words per lookup with one accessor per ray segment, every tap the same work (COUNTERS.md). `'lowerLeaf'` reads the fewest words (12-14) but is NOT
   * the default: on Apple Metal (M5 Pro, Chrome 158) the brick megakernel with `volumes.outputs`, one accessor per segment and this cache renders a wrong image (the same text
   * is right on SwiftShader; every other combination is right on Metal: TASKS VDB-P1.14, CLAUDE.md Traps). The quiet pass times both.
   */
  cache?: NanovdbCache;
  /** Default true: the module is cut to `nanovdbKeep` (the functions the kernels call). False: the whole API of the profile (the first build). */
  keep?: boolean;
}

/** The `@pmndrs/vdb` functions the kernels call (`volume-wgsl.ts`): the module's `keep` list. */
export function nanovdbKeep(o: { brick: boolean; minima: boolean }): string[] {
  return ['vdbAccessorInit', 'vdbSample', ...(o.brick ? ['vdbMajorantInit', 'vdbMajorantNext'] : []), ...(o.brick && o.minima ? ['vdbMajorantMinimum'] : [])];
}

/** The module options of a kernel: the pool at group 2 binding 16, the lean reader, zero outside the grid; the brick walk (and its minima) only when the estimator uses them. */
export function nanovdbModuleOptions(o: NanovdbModuleChoice & { types?: VDBSlotModuleOptions['types'] }): VDBSlotModuleOptions {
  return {
    slot: { ...PT_NANOVDB_SLOT },
    types: o.types ?? ['float'],
    profile: o.brick ? 'majorant' : 'sample',
    ...(o.brick ? { majorant: o.walk === 'nodeMax' ? ('nodeMax' as const) : ('brick' as const), minima: o.minima } : {}),
    outside: 'zero',
    ...(o.brick && o.walk === 'nodeMax' ? { reader: 'vendored' as const } : { reader: 'lean' as const, cache: o.cache ?? 'lower' }),
    ...(o.keep === false ? {} : { keep: nanovdbKeep(o) }),
  };
}

/** The module text alone (no pool, no device): kernel-text tests and `bench/kernel-variants.ts`. */
export function nanovdbModuleWgsl(o: NanovdbModuleChoice): string {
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
export async function buildNanovdb(device: GPUDevice, grid: { resolution: Res; density: Float32Array }, o: NanovdbModuleChoice & { nvdb?: ArrayBuffer }): Promise<NanovdbBuild> {
  const resolution: [number, number, number] = [grid.resolution[0], grid.resolution[1], grid.resolution[2]];
  const image = o.nvdb ? nanovdbImageFromFile(o.nvdb) : nanovdbImageFromDense(grid.density, resolution);
  const pool = await VDBGridPool.create(device, { label: 'pt nanovdb pool' });
  const majorant = o.brick && o.walk !== 'nodeMax' ? vdbBrickMajorant(image, { align: 'pathtracer', resolution, minima: o.minima, outside: 'zero' }) : undefined;
  const gridId = pool.add(image, { label: 'pt grid', ...(majorant ? { majorant } : {}) });
  pool.flush();
  await pool.settled();
  const options = nanovdbModuleOptions({ brick: o.brick, minima: o.minima, ...(o.walk ? { walk: o.walk } : {}), ...(o.cache ? { cache: o.cache } : {}), ...(o.keep === false ? { keep: false } : {}), types: [...pool.types] });
  vdbCheckModule(pool, options);
  const majorantBytes = majorant ? majorant.data.byteLength + (majorant.minima?.byteLength ?? 0) : 0;
  return { pool, wgsl: vdbModuleWgsl(options), gridId, memory: { imageBytes: image.byteLength, majorantBytes, poolBytes: pool.usedBytes, denseBytes: grid.density.byteLength } };
}
