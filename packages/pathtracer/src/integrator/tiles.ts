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

/** Accumulator tail of the tile mode, in vec4 (table + list). */
export function ptTileTailVec4(width: number, height: number): number {
  return 2 * ptTileGrid(width, height).count;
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

/** The table as the kernel reads it: vec4 (budget, count 0, 0, 0) per tile. */
export function ptTileTable(budgets: ArrayLike<number>) {
  const t = new Float32Array(budgets.length * 4);
  for (let i = 0; i < budgets.length; i++) t[i * 4] = budgets[i] as number;
  return t;
}

/** TypeScript twin of the compaction kernel: the live tile ids (any order; sorted here) and the table after advancing every live tile's count by `step`. */
export function ptTileCompactSim(table: Float32Array, step: number): { live: number[]; table: Float32Array } {
  const t = table.slice();
  const live: number[] = [];
  for (let i = 0; i < t.length / 4; i++) if ((t[i * 4 + 1] as number) < (t[i * 4] as number)) { live.push(i); t[i * 4 + 1] = (t[i * 4 + 1] as number) + step; }
  return { live, table: t };
}

/**
 * The compaction kernel (its own module, group 0: binding 0 = the accumulator, binding 1 = the 4-word indirect args). One workgroup of 256 invocations scans the table
 * (a few thousand tiles at most), appends live tiles through a workgroup atomic (the list order is arbitrary: a pixel's samples depend on its coordinates and the pass index, not on its slot)
 * and the first invocation writes the args. `step` is baked in, so the pipeline is keyed on (pixel count, tile count, step).
 */
export function ptTileCompactWgsl(width: number, height: number, step: number): string {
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
            if (e.y < e.x) {
                let k = atomicAdd(&live, 1u);
                accum[BASE + TILES + k] = vec4f(f32(t), 0.0, 0.0, 0.0);
                accum[BASE + t] = vec4f(e.x, e.y + STEP, 0.0, 0.0);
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

/** What `ptRenderAllocatedTiled` needs from a kernel. */
export interface PtTileKernel {
  /** Clears the image and starts the next one on `seed`. */
  restart(seed: number): Promise<void>;
  /** Writes the tile table: budgets, counts zero. */
  writeTileBudgets(budgets: ArrayLike<number>): void;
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
}

export interface PtTiledResult extends PtAllocatedResult {
  tiles: { count: number; budgets: Float32Array; /** pixel-samples traced by the tiles (sum over tiles of budget x pixels in the tile) */ pixelSamples: number };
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
  let maxBudget = 0, pixelSamples = 0;
  for (let i = 0; i < grid.count; i++) {
    const b = budgets[i] as number;
    if (b > maxBudget) maxBudget = b;
    const tx = i % grid.tilesX, ty = Math.floor(i / grid.tilesX);
    pixelSamples += b * (Math.min(width, (tx + 1) * PT_TILE) - tx * PT_TILE) * (Math.min(height, (ty + 1) * PT_TILE) - ty * PT_TILE);
  }
  const allocMs = now() - t;
  await kernel.restart(options.seed);
  kernel.writeTileBudgets(budgets);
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
    tiles: { count: grid.count, budgets, pixelSamples },
    phases: { pilotMs, allocMs, renderMs, readMs },
  };
}
