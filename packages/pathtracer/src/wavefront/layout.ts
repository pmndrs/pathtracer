/**
 * Memory layout and queue protocol of the wavefront scheduler (P3.1) and its TypeScript twins. The WGSL in `wavefront-wgsl.ts`
 * is generated from the same constants; `layout.test.ts` checks the packing and simulates the counter protocol.
 *
 * One path per pixel, so a path's index is its pixel index (`path = y * width + x`). Slice 1 keeps no refill (P3.2).
 *
 * Refill mode (P3.2, `PtWavefrontOptions.refill`; two flavours: `true` / 'inline' starts the next sample at once in the shade thread, 'batch' queues the slot
 * is counted as idle and, when the live queue drops below a fraction of the slots (Cycles' rule), the args kernel dispatches the camera kernel over the whole film once: it scans
 * the slots in pixel order and starts every one that is not live and still has a sample, so restarted primary rays stay coherent; inline refill appends in random order): a path SLOT is `layer * N + pixel` (N = width * height, K = `layers` slots per pixel, the
 * state / hit / queue buffers are sized for M = K * N slots, `n` in every SoA index below is M). A slot runs the samples
 * `layer, layer + K, layer + 2K, ...` of its pixel one after the other: when its path ends, the shade thread itself starts the slot's next
 * sample (inline refill) and appends it to the next queue, so the queues stay full instead of draining over `maxDepth` iterations. The
 * accumulator is per slot (`ptAccum[slot]`, w = samples STARTED in this slot, no two slots ever write one accumulator); the readback sums
 * the K layers per pixel and divides by the summed w. Sample indices are deterministic: sample `s` of pixel `p` is always run exactly once
 * (slot `s % K` of `p`, its `floor(s / K)`-th), so the Owen-Sobol streams, and the image after T complete samples, equal the megakernel's.
 * A slot that has nothing left to start is dormant: the live bit (bit 29 of the state's depth word) is clear. The queues, counters and
 * path state persist across `encode` calls (the parity of the iteration counter continues), so an encode need not finish its paths.
 *
 * Path state, SoA, `array<vec4u>` (floats are stored as their bit patterns: a small u32 is a denormal f32 and a load is allowed
 * to flush it; u32 never is). Section `k` of path `p` is element `k * N + p`, N = width * height:
 *
 *     0  origin.xyz, prevPdf                       ray the next intersect traces, and the MIS pdf of the last BSDF sample
 *     1  direction.xyz, etaScale
 *     2  beta.xyz, depth | specularBounce << 31    scattering events so far; the last bounce was a delta lobe
 *     3  prevP.xyz, coneSpread                     previous vertex (emission MIS); ray-cone spread (textures only, else 0)
 *     4  sigma.xyz, coneWidth                      interior medium attenuation + ray-cone width (only with medium or textures)
 *                                                  with `integrator.volumes` (V270): volume RNG state, medium id | interface skips << 16, 0, coneWidth
 *
 * = 64 B (plain), 80 B (medium or textures), under the 96 B budget (spec section 5). Radiance is not state: each path adds its
 * emission straight into the accumulator (a pixel has one path, so no two threads write it in one dispatch) and its shadow
 * rays add their light after the shade dispatch; this saves 12 B and the final resolve pass.
 *
 * Hit record, written by `intersect`, read by `shade` (transient, 48 B/path, `array<vec4u>`):
 *     0  t, instance, triangle, material           1  bary.xy, frontFace, 0           2  normal.xyz, 0
 * Shadow ray record, written by `shade`, read by `shadow` (48 B/path): 0 origin.xyz, tMin; 1 direction.xyz, tMax; 2 contribution.xyz, 0.
 * With media (V270) a 4th section: start medium, ratio-tracking stream seed, 0, 0. With spectral transport the contribution is already RGB (the conversion is linear).
 *
 * Queues (`ptwfQueue`, u32 path indices, three regions of N): Q0, Q1 (the extension queue ping-pongs by iteration parity) and the
 * shadow queue. Counters (`ptwfCount`, atomics): `[Q0, Q1, shadow0, shadow1]`. Iteration `d` reads `Q[d & 1]`, shade appends to
 * `Q[(d + 1) & 1]` and to the shadow queue counted in `shadow[d & 1]`.
 */

/** Threads per workgroup of the queue kernels. */
export const PTWF_WORKGROUP = 64;
/** Workgroups per row of an indirect dispatch: larger queues fold into y (`maxComputeWorkgroupsPerDimension` is 65535). */
export const PTWF_STRIDE = 4096;
/** `iter` value of the frame-start step (camera kernel and the args kernel's initialisation). */
export const PTWF_INIT = 0xffffffff;
/** Words of the counter array: `[Q0, Q1, shadow0, shadow1, idle]` (idle = slots that finished a path and wait for a refill, batch mode only). */
export const PTWF_COUNTERS = 5;
export const PTWF_COUNT_IDLE = 4;
/**
 * P1.13a (`integrator.walkTripBudget`): the walk trip log is the TAIL of the counter array, four words at `PTWF_TRIP_WORD` (`trip-log.ts`: trips, invocations, ~first id, spare).
 * Both kernels with a walk (intersect, shadow) already bind the counters, so the log costs no storage binding. Zero = empty.
 */
export const PTWF_TRIP_WORD = 8;
export const PTWF_TRIP_WORDS = 4;
/** Bytes of the indirect args buffer: main dispatch at 0, shadow dispatch at 16, refill dispatch at 32 (batch refill). */
export const PTWF_ARGS_BYTES = 48;
/**
 * Primary-ray queue (P3.5 follow-up, `refill: 'primary'`, V660): the slots a shade thread restarted this iteration are appended, in slot (pixel) order, to their OWN queue
 * `P[parity]` (counter words 5 / 6, queue regions 3 / 4) instead of the extension queue, and are traced in their own dispatches (args at `PTWF_ARGS_PRIMARY`) before the extension queue.
 * A kernel dispatched for the primary queue sees `iter` = `PTWF_PRIMARY_ITER` | parity, so it reads `P[parity]` and appends to the same next queues as the extension dispatch.
 */
export const PTWF_COUNT_PRIMARY = 5;
export const PTWF_COUNTERS_PRIMARY = 7;
export const PTWF_ARGS_PRIMARY = 48;
export const PTWF_ARGS_BYTES_PRIMARY = 64;
/** Queue regions of the primary queue (0 / 1 are the extension queue, 2 the shadow queue): P0 = 3, P1 = 4. */
export const PTWF_QUEUE_REGION_PRIMARY = 3;
export const PTWF_PRIMARY_ITER = 4;
/** Uniform records of one refill encode with a primary queue: parity 0 / 1, start 2 / 3, primary dispatches 4 / 5. */
export const PTWF_RECORDS_PER_ENCODE_PRIMARY = 6;
export const PTWF_ARGS_MAIN = 0;
export const PTWF_ARGS_SHADOW = 16;
export const PTWF_ARGS_REFILL = 32;
/** Uniform slots in the ring: one record per iteration plus one for the frame start. */
export const PTWF_PARAM_SLOTS = 4096;

export const PTWF_STATE_VEC4_BASE = 4;
export const PTWF_HIT_VEC4 = 3;
export const PTWF_SHADOW_VEC4 = 3;

export interface PtwfStateOptions {
  /** The path carries an interior-medium attenuation (`features.medium`). */
  medium: boolean;
  /** The path carries a ray cone (`textures`). */
  textures: boolean;
  /** P5 media (V270): the path carries its volume random stream, medium id and interface skip count in section 4 (16 B, shared with the medium / cone slot); shadow rays get a 4th section. */
  volumes?: boolean;
  /** P1.13a: the counter buffer carries the walk trip log in its tail (`integrator.walkTripBudget`). */
  tripLog?: boolean;
  /** `refill: 'primary'`: two more queue regions (the primary queue ping-pongs) and two more counters. */
  primaryQueue?: boolean;
}

/** vec4s per path in the state buffer. */
export function ptwfStateVec4s(o: PtwfStateOptions): number {
  return o.medium || o.textures || o.volumes ? PTWF_STATE_VEC4_BASE + 1 : PTWF_STATE_VEC4_BASE;
}

/** Bytes of path state per path (the spec's budget is 96). */
export function ptwfStateBytes(o: PtwfStateOptions): number {
  return ptwfStateVec4s(o) * 16;
}

/** Bytes of every per-path buffer for `paths` paths: `{ state, hit, shadow, queue, counters, total }`. */
export function ptwfBufferBytes(paths: number, o: PtwfStateOptions): { state: number; hit: number; shadow: number; queue: number; counters: number; total: number } {
  const state = paths * ptwfStateBytes(o);
  const hit = paths * PTWF_HIT_VEC4 * 16;
  const shadow = paths * (o.volumes ? PTWF_SHADOW_VEC4 + 1 : PTWF_SHADOW_VEC4) * 16;
  const queue = paths * (o.primaryQueue ? 5 : 3) * 4;
  const counters = (o.tripLog ? PTWF_TRIP_WORD + PTWF_TRIP_WORDS : o.primaryQueue ? PTWF_COUNTERS_PRIMARY : PTWF_COUNTERS) * 4;
  return { state, hit, shadow, queue, counters, total: state + hit + shadow + queue + counters };
}

/** The live bit of the depth word (set on every stored path; clear = the slot is dormant, refill mode). Bit 30 is the AOV `aovDone` flag (`integrator.aovs`). */
export const PTWF_LIVE = 0x20000000;

/** `depth | live << 29 | aovDone << 30 | specularBounce << 31` (state section 2, word w). Depth must fit 29 bits. */
export function ptwfPackDepth(depth: number, specular: boolean): number {
  if (!(depth >= 0 && depth < PTWF_LIVE)) throw new RangeError(`ptwfPackDepth: depth ${depth} does not fit 29 bits`);
  return ((specular ? 0x80000000 : 0) | PTWF_LIVE | depth) >>> 0;
}

export function ptwfUnpackDepth(word: number): { depth: number; specular: boolean; live: boolean } {
  return { depth: word & 0x1fffffff, specular: (word >>> 31) === 1, live: (word & PTWF_LIVE) !== 0 };
}

/** Workgroup counts `[x, y, z]` of an indirect dispatch for `count` queued paths: x folds at `PTWF_STRIDE`. TS twin of WGSL `ptwfGroups`. */
export function ptwfGroups(count: number): [number, number, number] {
  const g = Math.ceil(count / PTWF_WORKGROUP);
  return [Math.min(g, PTWF_STRIDE), Math.ceil(g / PTWF_STRIDE), 1];
}

/** Queue slot of a thread of an indirect dispatch (WGSL: `(wid.y * PTWF_STRIDE + wid.x) * 64 + li`). */
export function ptwfSlot(wid: readonly [number, number], localIndex: number): number {
  return (wid[1] * PTWF_STRIDE + wid[0]) * PTWF_WORKGROUP + localIndex;
}

/** Word offset of the three queue regions in `ptwfQueue`. */
export function ptwfQueueOffsets(paths: number): { extension: [number, number]; shadow: number } {
  return { extension: [0, paths], shadow: 2 * paths };
}

/** Uniform records one sample pass writes: the frame start plus one per iteration (`maxDepth + 1` iterations: depths 0..maxDepth). */
export function ptwfRecordsPerSample(maxDepth: number): number {
  return 1 + maxDepth + 1;
}

/** Params ring size for a sample of `records` records: the default ring, or exactly one sample's worth when that is more (a ring that wraps inside one encoder keeps only the last records). */
export function ptwfRingSlots(records: number): number {
  return Math.max(PTWF_PARAM_SLOTS, records);
}

/** Dispatches one sample pass encodes: camera + init, then per iteration intersect, shade and (except the last) args + shadow. */
export function ptwfDispatchesPerSample(maxDepth: number): number {
  return 2 + 2 * (maxDepth + 1) + 2 * maxDepth;
}

/**
 * The counter protocol, as the args kernel runs it (TS twin of WGSL `ptwfArgs`): `counters` is `[Q0, Q1, shadow0, shadow1]`,
 * `iter` the iteration whose shade just finished (or `PTWF_INIT` before the first). Returns the dispatch args it writes.
 *
 *  - INIT: Q0 = paths, the other counters 0; main args for `paths`.
 *  - iteration d: main args = count of the queue shade just filled (`Q[(d + 1) & 1]`), shadow args = `shadow[d & 1]`; then it zeroes
 *    the queue shade read (`Q[d & 1]`, refilled by iteration d + 1) and `shadow[(d + 1) & 1]` (filled by shade d + 1; its last user,
 *    shadow d - 1, has finished).
 */
export function ptwfArgsStep(counters: Uint32Array, iter: number, paths: number): { main: [number, number, number]; shadow: [number, number, number] } {
  if (iter === PTWF_INIT) {
    counters.set([paths, 0, 0, 0]);
    return { main: ptwfGroups(paths), shadow: [0, 0, 1] };
  }
  const cur = iter & 1;
  const nxt = cur ^ 1;
  const main = ptwfGroups(counters[nxt] as number);
  const shadow = ptwfGroups(counters[2 + cur] as number);
  counters[cur] = 0;
  counters[2 + nxt] = 0;
  return { main, shadow };
}

/**
 * Refill protocol (P3.2). Iteration records: parity 0 and 1 (`iter` 0 / 1) and the start records (`iter` 2 / 3: parity in bit 0). Only the
 * parity of an iteration is ever read by a kernel, so one encode needs 4 uniform slots whatever its length (no ring limit on passes).
 */
export const PTWF_RECORDS_PER_ENCODE = 4;
export const PTWF_START_ITER = 2;

/** Sample index of the `started`-th sample (0-based) of layer `layer` of a pixel, with `layers` slots per pixel. */
export function ptwfSampleOf(started: number, layer: number, layers: number): number {
  return started * layers + layer;
}

/** Does a slot that has started `started` samples have another one to start for a target of `target` samples per pixel? */
export function ptwfHasNext(started: number, layer: number, layers: number, target: number): boolean {
  return ptwfSampleOf(started, layer, layers) < target;
}

/** The args kernel's step for a start record (`iter` 2 | parity): main args for the queue the camera kernel appended to; nothing is zeroed. */
export function ptwfArgsStart(counters: Uint32Array, iter: number): { main: [number, number, number] } {
  return { main: ptwfGroups(counters[iter & 1] as number) };
}

/** Uniform records and dispatches of an encode of `iterations` iterations: camera + args (when `start`), then 4 per iteration. */
export function ptwfRefillDispatches(iterations: number, start: boolean): number {
  return (start ? 2 : 0) + 4 * iterations;
}

/**
 * Batch refill, the args kernel's decision (TS twin of the WGSL): after shade, `live` paths are queued for the next iteration and `idle` slots wait
 * for a next sample. If `live` is below `threshold` x slots (or zero) the camera kernel is dispatched over the film (`refillGrid`, else zero groups) and starts
 * every idle slot (appended to the live queue), so the next main dispatch covers `live + idle`.
 */
export function ptwfRefillDecision(live: number, idle: number, slots: number, threshold: number, width: number, height: number, layers: number): { refill: number; main: [number, number, number]; refillGrid: [number, number, number] } {
  const refill = idle > 0 && (live === 0 || live < Math.floor(slots * threshold)) ? idle : 0;
  return { refill, main: ptwfGroups(live + refill), refillGrid: refill > 0 ? [Math.ceil(width / 8), Math.ceil(height / 8), layers] : [0, 0, 0] };
}

/**
 * P3.3: subgroup-aggregated append (TS twin of WGSL `ptwfAppend`). `wants[i]` = lane i of one subgroup wants a queue slot; one `atomicAdd` of the number of
 * wanting lanes reserves a contiguous range at `counter` and each lane takes `base + (wanting lanes before it)`, so the lanes keep their order. Returns the
 * slot of every wanting lane (-1 for the others) and the new counter.
 */
export function ptwfSubgroupAppend(wants: readonly boolean[], counter: number): { slots: number[]; counter: number } {
  const total = wants.filter(Boolean).length;
  let rank = 0;
  const slots = wants.map((w) => (w ? counter + rank++ : -1));
  return { slots, counter: counter + total };
}

/**
 * P3.4: block-wise counting sort of one queue block (TS twin of WGSL `ptwfSort`): returns, for every entry, its new position inside the block. Position =
 * entries with a smaller key + earlier entries with the same key (stable). `keys.length` is at most `PTWF_WORKGROUP`.
 */
export function ptwfBlockSortPositions(keys: readonly number[]): number[] {
  return keys.map((key, i) => keys.reduce((pos, k, j) => pos + (k < key || (k === key && j < i) ? 1 : 0), 0));
}

/** P3.4 key of the `hit` sort (TS twin of the WGSL): 0 for a miss, else 1 + material % 15. */
export function ptwfHitSortKey(hitT: number, material: number): number {
  return hitT < 0 ? 0 : 1 + (material % 15);
}

/** P3.4 key of the `ray` sort (octant): the sign bits of the direction, x | y << 1 | z << 2. */
export function ptwfRaySortKey(dir: readonly [number, number, number]): number {
  return (dir[0] < 0 ? 1 : 0) | (dir[1] < 0 ? 2 : 0) | (dir[2] < 0 ? 4 : 0);
}

/**
 * P3.10 ordered restart (TS twin of WGSL `ptwfPrimary`): the slots flagged in one 64-slot block are appended to the queue in slot order with one
 * range reservation. `flags[i]` = slot `block * 64 + i` was restarted this iteration. Returns the queue entries written (slot ids) and the new counter.
 */
export function ptwfOrderedAppend(flags: readonly boolean[], block: number, counter: number): { entries: number[]; counter: number } {
  const entries: number[] = [];
  flags.forEach((f, i) => {
    if (f) entries.push(block * PTWF_WORKGROUP + i);
  });
  return { entries, counter: counter + entries.length };
}

/**
 * `refill: 'primary'` (V660), the primary kernel and the args kernel (TS twins of WGSL `ptwfPrimary` / `ptwfArgsMain`) for an iteration of parity `cur`.
 * `counters` = `[Q0, Q1, shadow0, shadow1, idle, P0, P1]`. After shade: the primary kernel appends `restarted` slots to `P[nxt]`; the args kernel writes the main args
 * (`Q[nxt]`), the shadow args (`shadow[cur]`) and the primary args (`P[nxt]`), then zeroes `Q[cur]`, `shadow[nxt]` and `P[cur]` (consumed this iteration by the primary dispatch).
 */
export function ptwfPrimaryArgsStep(counters: Uint32Array, cur: number, restarted: number): { main: [number, number, number]; shadow: [number, number, number]; primary: [number, number, number] } {
  const nxt = cur ^ 1;
  counters[PTWF_COUNT_PRIMARY + nxt] = (counters[PTWF_COUNT_PRIMARY + nxt] as number) + restarted;
  const main = ptwfGroups(counters[nxt] as number);
  const shadow = ptwfGroups(counters[2 + cur] as number);
  const primary = ptwfGroups(counters[PTWF_COUNT_PRIMARY + nxt] as number);
  counters[cur] = 0;
  counters[2 + nxt] = 0;
  counters[PTWF_COUNT_PRIMARY + cur] = 0;
  return { main, shadow, primary };
}

/** R1b: which shade kernel handles a path of `depth` when `materialLod: 'secondary'` runs with refill (the gate of `ptwfShadeWgsl`). */
export function ptwfLodClass(depth: number, lodDepth: number): 'first' | 'second' {
  return depth < lodDepth ? 'first' : 'second';
}

/**
 * P3.5 tile mode: the film is rendered in full-width row slabs, each a complete sample pass (camera -> depth loop) over `rows` rows, so the per-path buffers are sized for ONE slab
 * (`maxPaths`) instead of the film. A slab's accumulator is a sub-range of the film accumulator (`first row x width x 16 B`, a storage-buffer binding offset: it must be a multiple
 * of `minStorageBufferOffsetAlignment`, which fixes the slab height to a multiple of `ptwfTileRowStep`; only the last slab may be shorter).
 */
export interface PtwfTilePlan {
  /** Rows of every slab but the last. */
  rows: number;
  /** Slabs in render order: first film row and row count. */
  tiles: { y0: number; rows: number }[];
  /** Paths of the largest slab (the buffers are sized for it). */
  maxPaths: number;
}

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));

/** Smallest slab height whose accumulator offset (`rows x width x 16`) is a multiple of `offsetAlign`. */
export function ptwfTileRowStep(width: number, offsetAlign: number): number {
  return offsetAlign / gcd(width * 16, offsetAlign);
}

export interface PtwfTileLimits {
  width: number;
  height: number;
  /** Bytes of the largest per-path binding (state, hit, shadow ray, queue, accumulator): the limit applies to `paths x this`. */
  bytesPerPath: number;
  /** `maxStorageBufferBindingSize`. */
  maxBinding: number;
  /** `minStorageBufferOffsetAlignment`. */
  offsetAlign: number;
  /** Ask for this many rows per slab (rounded down to the offset step, or up to it when below it and it fits); default: as many as fit. */
  rows?: number;
  /** Cap on the paths of a slab (tests, or a memory budget). */
  maxPaths?: number;
}

/** Bytes of the largest per-path buffer of a wavefront with these state options (what `maxStorageBufferBindingSize` limits per path). */
export function ptwfMaxBytesPerPath(o: PtwfStateOptions): number {
  return Math.max(ptwfStateBytes(o), PTWF_HIT_VEC4 * 16, (o.volumes ? PTWF_SHADOW_VEC4 + 1 : PTWF_SHADOW_VEC4) * 16, 3 * 4, 16);
}

/** Plans the slabs of a film (see `PtwfTilePlan`). Throws a RangeError when not even one aligned slab fits the limits. */
export function ptwfPlanTiles(l: PtwfTileLimits): PtwfTilePlan {
  const { width, height } = l;
  if (!(Number.isInteger(width) && width > 0 && Number.isInteger(height) && height > 0)) throw new RangeError(`ptwfPlanTiles: film must be positive integers, got ${width}x${height}`);
  const step = ptwfTileRowStep(width, l.offsetAlign);
  const byLimit = Math.floor(Math.min(l.maxBinding / l.bytesPerPath, l.maxPaths ?? Infinity) / width);
  let rows = Math.min(l.rows !== undefined ? Math.max(1, Math.floor(l.rows)) : height, byLimit, height);
  if (rows < height) {
    // a slab that is not the whole film: its accumulator offset must be aligned, so the height is a multiple of `step` (rounded down: the limit is a ceiling; a requested height below the step is rounded up when that still fits)
    const down = Math.floor(rows / step) * step;
    rows = down > 0 ? down : l.rows !== undefined && l.rows < step && step <= byLimit ? step : 0;
    if (rows >= height) rows = height;
  }
  if (rows < 1) throw new RangeError(`ptwfPlanTiles: not even ${step} rows of a ${width}-wide film fit (${(l.maxBinding / 2 ** 20).toFixed(0)} MiB per binding${l.maxPaths ? `, at most ${l.maxPaths} paths` : ''}, ${l.bytesPerPath} B per path)`);
  const tiles: { y0: number; rows: number }[] = [];
  for (let y0 = 0; y0 < height; y0 += rows) tiles.push({ y0, rows: Math.min(rows, height - y0) });
  return { rows, tiles, maxPaths: rows * width };
}

/**
 * V650: readers of the optional outputs for `layers > 1` and slab (tile) mode. They are pure so the index algebra is unit-tested (`layout.test.ts`) without a GPU.
 *
 * Layers: a slot is `layer * pixels + pixel`; the accumulator holds `slots` radiance vec4s, then the AOV tail `2 * slots` vec4s (`ptAovPrimary(path, n, ...)`), and the counters `slots * words`.
 * Every output is a plain sum over samples, so the pixel's value is the sum over its layers (integers: the counters are word for word those of one layer).
 */
export function ptwfFoldAovLayers(sums: Float32Array, pixels: number, layers: number, aovVec4 = 2): Float32Array {
  const slots = pixels * layers;
  const out = new Float32Array(pixels * 4 * (1 + aovVec4));
  const tail = slots * 4;
  for (let p = 0; p < pixels; p++) {
    for (let l = 0; l < layers; l++) {
      const from = tail + (l * pixels + p) * aovVec4 * 4;
      const to = pixels * 4 + p * aovVec4 * 4;
      for (let k = 0; k < aovVec4 * 4; k++) out[to + k]! += sums[from + k] as number;
    }
  }
  return out;
}

/** `PT_COUNTER_WORDS` u32 per slot -> per pixel (`raw` holds `pixels * layers` slots). u32 addition wraps like the kernels' `+=`, so packed words (the policy halves) stay exact. */
export function ptwfFoldCounterLayers(raw: Uint32Array, pixels: number, layers: number, words: number): Uint32Array {
  if (layers === 1) return raw.slice(0, pixels * words);
  const out = new Uint32Array(pixels * words);
  for (let l = 0; l < layers; l++) for (let i = 0; i < pixels * words; i++) out[i] = (out[i]! + (raw[l * pixels * words + i] as number)) >>> 0;
  return out;
}

/** Bytes of the accumulator before the slab starting at row `y0`, when each film pixel owns `vec4PerPixel` vec4s (1 = radiance only, `1 + PT_AOV_VEC4` with aovs: slab-major, `[radiance | aov tail]` per slab). */
export function ptwfSlabAccumOffset(width: number, y0: number, vec4PerPixel: number): number {
  return y0 * width * vec4PerPixel * 16;
}

/** Slab-major accumulator -> the canonical image-major layout `ptDecodeAovs` / `readImage` read: `[width * height radiance vec4s][2 * width * height AOV vec4s]` (just the radiance with `aovVec4` 0). */
export function ptwfGatherSlabs(sums: Float32Array, tiles: readonly { y0: number; rows: number }[], width: number, height: number, aovVec4: number): Float32Array {
  const pixels = width * height;
  const out = new Float32Array(pixels * 4 * (1 + aovVec4));
  const per = 1 + aovVec4;
  for (const t of tiles) {
    const base = (t.y0 * width * per) * 4; // floats
    const n = t.rows * width;
    out.set(sums.subarray(base, base + n * 4), t.y0 * width * 4);
    if (aovVec4 > 0) out.set(sums.subarray(base + n * 4, base + n * 4 + n * aovVec4 * 4), pixels * 4 + t.y0 * width * aovVec4 * 4);
  }
  return out;
}
