/**
 * V810 (issue #22): tile-level retirement for the allocated adaptive sampler. Pure logic and the compaction kernel's text; `PtMegakernel.renderAllocatedTiled` drives them.
 *
 * Layout (`integrator.volumes.tiles`): the accumulator tail after the volume outputs holds, for T = tilesX * tilesY tiles of PT_WORKGROUP pixels,
 *   table[t]  = vec4f(budget, count, 0, 0)   samples this tile may take / has been given (exact small integers in f32)
 *   list[k]   = vec4f(tileId, 0, 0, 0)       the live tiles, rebuilt by `ptTileCompactWgsl` (k < the live count in the indirect args)
 * A tile is live while count < budget. The compaction kernel appends it to the list and advances its count by `step` (the number of passes the caller will dispatch over this list,
 * so a budget that is a multiple of `step` retires the tile exactly), then writes the indirect args (x = live count). The main kernel's workgroup `wid.x` is a list index.
 */
import type { PtVolumeOutputs } from '../volume/volume.ts';
import { ptAllocateBudgets, ptStopMeasure, ptPerPixelStats, type PtAllocatedOptions, type PtAllocatedResult, type PtStopTarget } from './render-until.ts';

/** Pixels per tile side (the megakernel's workgroup is 8 x 8). */
export const PT_TILE = 8;

export interface PtTileGrid { tilesX: number; tilesY: number; count: number }

export function ptTileGrid(width: number, height: number): PtTileGrid {
  const tilesX = Math.ceil(width / PT_TILE), tilesY = Math.ceil(height / PT_TILE);
  return { tilesX, tilesY, count: tilesX * tilesY };
}

/** V875 (`volumes.tileSplit`): the split options of the kernel, as the tile helpers need them. */
export interface PtTileSplitKernel { mode: 'slices' | 'lanes'; max: number }

/**
 * Accumulator tail of the tile mode, in vec4 (table + list). With `split` the list holds up to `max` entries per tile ((tile, slice) pairs) and, in `slices` mode, `max - 1` further copies of the
 * per-pixel accumulator (radiance + the volume-output planes, `4 * pixels` vec4 each) follow the list.
 */
export function ptTileTailVec4(width: number, height: number, split?: PtTileSplitKernel): number {
  const t = ptTileGrid(width, height).count;
  if (!split) return 2 * t;
  return t * (1 + split.max) + (split.mode === 'slices' ? (split.max - 1) * 4 * width * height : 0);
}

export interface PtTileBudgetOptions {
  /** Share of the tile's pixels whose per-pixel budget the tile must cover (1 = the largest, default; 0.9 = the 90th percentile pixel). Any value keeps the render unbiased (the budgets come from the pilot alone). */
  quantile?: number;
  /** Round a tile's budget up to a multiple of this (the compaction step; default 1). */
  grid?: number;
}

/**
 * V810 (pure): per-tile budgets from per-pixel ones. Every tile gets the `quantile` of its pixels' budgets (edge tiles count only their real pixels), rounded up to `grid`.
 * Since the tile's pixels are all traced `budget` times, the pixels below it get more samples than they asked for (lower noise than needed) and the ones above it fewer when quantile < 1.
 */
export function ptTileBudgets(pixelBudgets: ArrayLike<number>, width: number, height: number, o: PtTileBudgetOptions = {}): Float32Array {
  if (pixelBudgets.length !== width * height) throw new RangeError(`ptTileBudgets: ${pixelBudgets.length} budgets for ${width * height} pixels`);
  const { tilesX, tilesY, count } = ptTileGrid(width, height);
  const q = Math.min(1, Math.max(0, o.quantile ?? 1)), grid = Math.max(1, Math.floor(o.grid ?? 1));
  const out = new Float32Array(count);
  const vals: number[] = [];
  for (let ty = 0; ty < tilesY; ty++) for (let tx = 0; tx < tilesX; tx++) {
    vals.length = 0;
    for (let y = ty * PT_TILE; y < Math.min(height, (ty + 1) * PT_TILE); y++) for (let x = tx * PT_TILE; x < Math.min(width, (tx + 1) * PT_TILE); x++) vals.push(pixelBudgets[y * width + x] as number);
    vals.sort((a, b) => a - b);
    const b = vals[Math.min(vals.length - 1, Math.max(0, Math.ceil(q * vals.length) - 1))] as number;
    out[ty * tilesX + tx] = Math.ceil(b / grid) * grid;
  }
  return out;
}

/**
 * V810 (pure): clamps every budget at the `quantile` of all budgets (rounded up to `grid`). The p99 pixel target does not ask for the hottest 1% of pixels, but the wall time of a dispatch-per-pass
 * render is (largest budget) x (the slowest live tile's pass time): without a cap the hot tail alone sets the time. Still decided from the pilot only, so still unbiased.
 */
export function ptCapBudgets(budgets: ArrayLike<number>, quantile: number, grid = 1): Float32Array {
  const n = budgets.length;
  const sorted = Float32Array.from(budgets as ArrayLike<number>).sort();
  const cap = n ? (sorted[Math.min(n - 1, Math.max(0, Math.ceil(Math.min(1, Math.max(0, quantile)) * n) - 1))] as number) : 0;
  const c = Math.ceil(cap / Math.max(1, grid)) * Math.max(1, grid);
  return Float32Array.from(budgets as ArrayLike<number>, (b) => Math.min(b, c));
}

/** The table as the kernel reads it: vec4 (budget, count 0, splits, 0) per tile (`splits` = K, 0 reads as 1). */
export function ptTileTable(budgets: ArrayLike<number>, splits?: ArrayLike<number>) {
  const t = new Float32Array(budgets.length * 4);
  for (let i = 0; i < budgets.length; i++) { t[i * 4] = budgets[i] as number; if (splits) t[i * 4 + 2] = splits[i] as number; }
  return t;
}

export interface PtTileSplitOptions {
  /** Largest K (2, 4 or 8; the kernel's `tileSplit.max`). */
  max: number;
  /** Passes a split tile should need at most (default: the largest budget / max, at least `step`): a tile of budget b gets K = the smallest power of two >= b / target, up to `max`. */
  targetPasses?: number;
}

/**
 * V875 (pure): per tile sample budgets -> (K, passes). K is a power of two (the lanes mode needs it), `passes` = ceil(budget / K) rounded up to a multiple of `step`, so the tile takes
 * `passes * K >= budget` samples per pixel (at most `step * K - 1` more than asked: more samples, same estimator, the pixel's own count is in its accumulator).
 */
export function ptTileSplits(budgets: ArrayLike<number>, step: number, o: PtTileSplitOptions): { splits: Uint8Array; passes: Float32Array } {
  if (![1, 2, 4, 8].includes(o.max)) throw new RangeError(`ptTileSplits: max must be 1, 2, 4 or 8, got ${o.max}`);
  let top = 0;
  for (let i = 0; i < budgets.length; i++) top = Math.max(top, budgets[i] as number);
  const target = Math.max(step, o.targetPasses ?? Math.ceil(top / o.max / step) * step);
  const splits = new Uint8Array(budgets.length), passes = new Float32Array(budgets.length);
  for (let i = 0; i < budgets.length; i++) {
    const b = budgets[i] as number;
    let k = 1;
    while (k < o.max && b / k > target) k *= 2;
    splits[i] = k;
    passes[i] = b > 0 ? Math.ceil(Math.ceil(b / k) / step) * step : 0;
  }
  return { splits, passes };
}

/** TypeScript twin of the compaction kernel: the live tile ids (any order; sorted here) and the table after advancing every live tile's count by `step`. */
export function ptTileCompactSim(table: Float32Array, step: number): { live: number[]; table: Float32Array } {
  const t = table.slice();
  const live: number[] = [];
  for (let i = 0; i < t.length / 4; i++) if ((t[i * 4 + 1] as number) < (t[i * 4] as number)) { live.push(i); t[i * 4 + 1] = (t[i * 4 + 1] as number) + step; }
  return { live, table: t };
}

/** V875 twin of the split compaction: the live (tile, slice) entries (sorted) of a table whose lane z holds K. */
export function ptTileCompactSplitSim(table: Float32Array, step: number): { entries: Array<[number, number]>; table: Float32Array } {
  const { live, table: t } = ptTileCompactSim(table, step);
  const entries: Array<[number, number]> = [];
  for (const i of live) for (let k = 0; k < Math.max(1, table[i * 4 + 2] as number); k++) entries.push([i, k]);
  return { entries, table: t };
}

/**
 * The compaction kernel (its own module, group 0: binding 0 = the accumulator, binding 1 = the 4-word indirect args). One workgroup of 256 invocations scans the table
 * (a few thousand tiles at most), appends live tiles through a workgroup atomic (the list order is arbitrary: a pixel's samples depend on its coordinates and the pass index, not on its slot)
 * and the first invocation writes the args. `step` is baked in, so the pipeline is keyed on (pixel count, tile count, step).
 */
export function ptTileCompactWgsl(width: number, height: number, step: number, split?: PtTileSplitKernel): string {
  const { count } = ptTileGrid(width, height);
  const base = (1 + 3) * width * height; // PT_VOLUME_OUTPUT_VEC4 = 3 (checked by a test)
  return `@group(0) @binding(0) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> args: array<u32, 4>;
var<workgroup> live: atomic<u32>;
const TILES = ${count}u;
const BASE = ${base}u;
const STEP = ${step}.0;
@compute @workgroup_size(256)
fn ptTileCompact(@builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        atomicStore(&live, 0u);
    }
    workgroupBarrier();
    for (var j = 0u; j < ${Math.ceil(count / 256)}u; j++) {
        let t = li + j * 256u;
        if (t < TILES) {
            let e = accum[BASE + t];
            if (e.y < e.x) {${split ? `
                let kk = max(1u, u32(e.z));
                let k0 = atomicAdd(&live, kk);
                for (var s = 0u; s < kk; s++) {
                    accum[BASE + TILES + k0 + s] = vec4f(f32(t), f32(s), 0.0, 0.0);
                }
                accum[BASE + t] = vec4f(e.x, e.y + STEP, e.z, 0.0);` : `
                let k = atomicAdd(&live, 1u);
                accum[BASE + TILES + k] = vec4f(f32(t), 0.0, 0.0, 0.0);
                accum[BASE + t] = vec4f(e.x, e.y + STEP, 0.0, 0.0);`}
            }
        }
    }
    workgroupBarrier();
    if (li == 0u) {
        args[0] = atomicLoad(&live);
        args[1] = 1u;
        args[2] = 1u;
    }
}
`;
}

/**
 * V875 (`tileSplit.mode: 'slices'`): sums the slice accumulators of every split tile into the main accumulator and clears them (so a second call adds nothing). One thread per pixel; the slice
 * k (1 <= k < K of the pixel's tile) holds `4 * pixels` vec4 at `4 * pixels + tiles * (max + 1) + (k - 1) * 4 * pixels`, in the main layout (radiance, then the three volume-output planes).
 */
export function ptTileReduceWgsl(width: number, height: number, split: PtTileSplitKernel): string {
  const { count, tilesX } = ptTileGrid(width, height);
  const px = width * height;
  return `@group(0) @binding(0) var<storage, read_write> accum: array<vec4f>;
const PX = ${px}u;
const W = ${width}u;
const TILES_X = ${tilesX}u;
const BASE = ${4 * px}u;
const SLICES = ${4 * px + count * (split.max + 1)}u;
@compute @workgroup_size(256)
fn ptTileReduce(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= PX) {
        return;
    }
    let tile = (i / W / ${PT_TILE}u) * TILES_X + (i % W) / ${PT_TILE}u;
    let kk = u32(accum[BASE + tile].z);
    for (var k = 1u; k < kk; k++) {
        let o = SLICES + (k - 1u) * 4u * PX + i;
        for (var p = 0u; p < 4u; p++) {
            accum[p * PX + i] = accum[p * PX + i] + accum[o + p * PX];
            accum[o + p * PX] = vec4f(0.0);
        }
    }
}
`;
}

/** What `ptRenderAllocatedTiled` needs from a kernel. */
export interface PtTileKernel {
  /** Clears the image and starts the next one on `seed`. */
  restart(seed: number): Promise<void>;
  /** Writes the tile table: budgets (passes), counts zero; with `splits` the K of every tile (V875). */
  writeTileBudgets(budgets: ArrayLike<number>, splits?: ArrayLike<number>): void;
  /** Dispatches `passes` sample passes over the live tiles in groups of `step` (compaction + `step` indirect dispatches), no readback; resolves when the GPU is done. */
  runTiles(passes: number, step: number): Promise<void>;
  /** Reads the volume outputs (one readback). */
  read(): Promise<PtVolumeOutputs>;
  now?(): number;
}

export interface PtTiledOptions extends Omit<PtAllocatedOptions, 'seed'> {
  seed: number;
  /** Seed of the pilot image (default: a hash of `seed`; must differ from it). */
  pilotSeed?: number;
  /** Tile budget quantile (see `PtTileBudgetOptions`, default 1). */
  tileQuantile?: number;
  /** Clamp the pixel budgets at this quantile of all pixel budgets before the tiles are formed (`ptCapBudgets`; default off). `pixelRelSe.quantile` is the natural value: the target does not ask for more. */
  capQuantile?: number;
  /** V875: split the hot tiles over `max` times more threads (needs a kernel built with `volumes.tileSplit`; see `ptTileSplits`). */
  split?: PtTileSplitOptions;
}

export interface PtTiledResult extends PtAllocatedResult {
  tiles: { count: number; budgets: Float32Array; /** pixel-samples traced by the tiles (sum over tiles of budget x pixels in the tile) */ pixelSamples: number;
    /** V875 (with `split`): K per tile, passes per tile and the largest number of passes (the render's pass count) */ splits?: Uint8Array; passes?: Float32Array; maxPasses?: number };
  /** Wall time of the phases, ms: the pilot (passes + its readback), the allocation (CPU), the fresh render (passes only, no readback in it) and the final readback. */
  phases: { pilotMs: number; allocMs: number; renderMs: number; readMs: number };
}

/**
 * V810: "allocate, then render fresh" with tile-level retirement and no readback between the pilot and the end. Same unbiasedness argument as `ptRenderAllocated` (the budgets come
 * from the pilot image only; the fresh image has its own seed and its tile list does not depend on its samples). The fresh render runs `max(tile budget)` passes in one go
 * (`step` passes per compaction): retired tiles cost one table read per compaction, nothing else.
 */
export async function ptRenderAllocatedTiled(kernel: PtTileKernel, width: number, height: number, options: PtTiledOptions): Promise<PtTiledResult> {
  const q = options.pixelRelSe;
  if (!q) throw new Error('ptRenderAllocatedTiled: needs pixelRelSe');
  const now = kernel.now ?? (() => performance.now());
  const P = Math.max(2, Math.floor(options.pilotSamples ?? 64));
  const lo = Math.max(2, Math.floor(options.minSamples ?? 16));
  const hi = options.maxSamples ?? 4096;
  const step = Math.max(1, Math.floor(options.firstBatch ?? 16));
  const grid = ptTileGrid(width, height);
  const px = width * height;
  let t = now();
  await kernel.restart(options.pilotSeed ?? ((options.seed ^ 0x9e3779b9) >>> 0));
  kernel.writeTileBudgets(new Float32Array(grid.count).fill(P));
  await kernel.runTiles(P, P);
  const pilot = await kernel.read();
  const pilotMs = now() - t;
  t = now();
  const raw = ptAllocateBudgets(pilot, { below: q.below, ...(q.floor !== undefined ? { floor: q.floor } : {}), min: lo, max: hi, pilotSamples: P, ...(options.dilate !== undefined ? { dilate: options.dilate } : {}), grid: step });
  const scale = options.budgetScale ?? 1;
  const pixelBudgets = scale === 1 ? raw : raw.map((b) => Math.min(Math.ceil(hi / step) * step, Math.ceil((b * scale) / step) * step));
  const capped = options.capQuantile === undefined ? pixelBudgets : ptCapBudgets(pixelBudgets, options.capQuantile, step);
  const budgets = ptTileBudgets(capped, width, height, { quantile: options.tileQuantile ?? 1, grid: step });
  const sp = options.split ? ptTileSplits(budgets, step, options.split) : undefined;
  let maxBudget = 0, pixelSamples = 0;
  for (let i = 0; i < grid.count; i++) {
    const b = sp ? (sp.passes[i] as number) * (sp.splits[i] as number) : (budgets[i] as number);
    const passesI = sp ? (sp.passes[i] as number) : b;
    if (passesI > maxBudget) maxBudget = passesI;
    const tx = i % grid.tilesX, ty = Math.floor(i / grid.tilesX);
    pixelSamples += b * (Math.min(width, (tx + 1) * PT_TILE) - tx * PT_TILE) * (Math.min(height, (ty + 1) * PT_TILE) - ty * PT_TILE);
  }
  const allocMs = now() - t;
  await kernel.restart(options.seed);
  if (sp) kernel.writeTileBudgets(sp.passes, sp.splits); else kernel.writeTileBudgets(budgets);
  t = now();
  await kernel.runTiles(maxBudget, step);
  const renderMs = now() - t;
  t = now();
  const outputs = await kernel.read();
  const readMs = now() - t;
  const target: PtStopTarget = { pixelRelSe: q, ...(options.measure ? { measure: options.measure } : {}) };
  const achieved = ptStopMeasure(outputs, target);
  const perPixel = ptPerPixelStats(outputs);
  return {
    samples: maxBudget, met: true, reason: 'target', achieved, history: [], outputs, perPixel,
    pilotSamplesPerPixel: P, totalWithPilot: perPixel.total + P * px, budgets: capped,
    tiles: { count: grid.count, budgets, pixelSamples, ...(sp ? { splits: sp.splits, passes: sp.passes, maxPasses: maxBudget } : {}) },
    phases: { pilotMs, allocMs, renderMs, readMs },
  };
}
