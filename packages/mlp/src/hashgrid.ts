/**
 * Multiresolution hash-grid input encoding (Müller, Evans, Schied, Keller, "Instant Neural Graphics Primitives with a
 * Multiresolution Hash Encoding", SIGGRAPH 2022), research track N4 (issue #44). Ideas from the paper only: no instant-ngp
 * code is used (non-commercial); the structure follows the paper and tiny-cuda-nn's documented behaviour (BSD-3).
 *
 * L levels, F features per entry, a table of T entries per level (at most). Level l has `res_l = floor(base · scale^l)` cells
 * per axis; a position in [0, 1]^D lands in a cell and its 2^D corner entries are blended with (bi/tri)linear weights.
 * A level whose dense grid ((res_l + 1)^D vertices) fits in T entries is stored densely (no hash, no collisions);
 * every other level hashes the integer vertex with the paper's spatial hash (primes 1, 2654435761, 805459861; the
 * first prime being 1 keeps the first axis coherent) into T slots. The table is a trained parameter: the encoding
 * outputs L·F features that replace the frequency / one-blob inputs of the MLP.
 *
 * This file holds the layout, the CPU f64 oracle (forward, gradient, Adam) and the WGSL (forward lookup for the hooks,
 * scatter of dL/dx into the table gradient, Adam for the table) plus `HashGridEncoder`, the GPU host that plugs into
 * `MlpEngine.encodeTrainStep(..., updateInputs)`.
 *
 * Backward (WGSL has no float atomics): the table gradient is a scatter-add, one thread per training record, two arms:
 *  - `cas`: an f32 add emulated with `atomicCompareExchangeWeak` on the bit pattern. Exact f32 range, the summation
 *    order is not deterministic (rounding-level differences between runs).
 *  - `fixed`: an `atomic<i32>` fixed-point add (scale `fixedScale`, per-record contribution clipped so the batch cannot
 *    overflow i32). Integer adds commute, so it is bit-deterministic, at the cost of quantisation and a clip (V426).
 * Then one thread per table parameter runs Adam (dense: every parameter every step; `sparse`: only the parameters that
 * received a gradient, with the global step for bias correction).
 */

import { header, type Precision } from './wgsl.ts';
import { layerIn, type MlpShape } from './config.ts';
import type { MlpEngine } from './engine.ts';
import { batchGradient } from './oracle.ts';
import { Rng } from './rng.ts';

export interface HashGridConfig {
  /** 2 (images) or 3 (positions). A 2-D grid is a 3-D one with z = 0 (same hash, same weights). */
  dims: 2 | 3;
  levels: number;
  /** Features per table entry: 1, 2 or 4. */
  features: 1 | 2 | 4;
  /** log2 of the entries per level at most (the paper's T). */
  log2TableSize: number;
  /** Cells per axis of the coarsest level. */
  baseResolution: number;
  /** Growth factor of the resolution from level to level (the paper's b). */
  perLevelScale: number;
}

export interface HashGridTrain {
  learningRate: number;
  beta1: number;
  beta2: number;
  epsilon: number;
  /** Adam only on parameters that received a gradient this step (lazy Adam, global step for bias correction). */
  sparse: boolean;
  scatter: 'cas' | 'fixed';
  /** Fixed-point scale of the `fixed` scatter. */
  fixedScale: number;
}

export const DEFAULT_HASH_GRID: HashGridConfig = { dims: 2, levels: 8, features: 2, log2TableSize: 10, baseResolution: 16, perLevelScale: 1.5 };
export const DEFAULT_HASH_GRID_TRAIN: HashGridTrain = { learningRate: 0.01, beta1: 0.9, beta2: 0.99, epsilon: 1e-8, sparse: false, scatter: 'cas', fixedScale: 1024 };

/** Initial table values are uniform in ±this (as in the paper). */
export const HASH_GRID_INIT = 1e-4;

export const HASH_PRIMES = [1, 2654435761, 805459861] as const;

export interface HashGridLayout {
  resolutions: number[];
  /** Entries per level. */
  sizes: number[];
  /** First entry of each level (levels + 1 values). */
  offsets: number[];
  hashed: boolean[];
  entries: number;
  /** Trained scalars: entries × features. */
  params: number;
  /** Encoded values: levels × features. */
  width: number;
}

export function validateHashGrid(c: HashGridConfig): void {
  if (c.dims !== 2 && c.dims !== 3) throw new Error(`hash grid: dims must be 2 or 3, got ${c.dims}`);
  if (!Number.isInteger(c.levels) || c.levels < 1 || c.levels > 32) throw new Error(`hash grid: levels must be 1..32, got ${c.levels}`);
  if (c.features !== 1 && c.features !== 2 && c.features !== 4) throw new Error(`hash grid: features must be 1, 2 or 4, got ${c.features}`);
  if (!Number.isInteger(c.log2TableSize) || c.log2TableSize < 4 || c.log2TableSize > 24) throw new Error(`hash grid: log2TableSize must be 4..24, got ${c.log2TableSize}`);
  if (!Number.isInteger(c.baseResolution) || c.baseResolution < 1) throw new Error(`hash grid: baseResolution must be a positive integer, got ${c.baseResolution}`);
  if (!(c.perLevelScale >= 1)) throw new Error(`hash grid: perLevelScale must be >= 1, got ${c.perLevelScale}`);
}

export function hashGridLayout(c: HashGridConfig): HashGridLayout {
  validateHashGrid(c);
  const T = 2 ** c.log2TableSize;
  const resolutions: number[] = [];
  const sizes: number[] = [];
  const hashed: boolean[] = [];
  const offsets = [0];
  for (let l = 0; l < c.levels; l++) {
    const res = Math.floor(c.baseResolution * c.perLevelScale ** l + 1e-9);
    const dense = (res + 1) ** c.dims;
    resolutions.push(res);
    hashed.push(dense > T);
    sizes.push(dense > T ? T : dense);
    offsets.push((offsets[l] as number) + (sizes[l] as number));
  }
  const entries = offsets[c.levels] as number;
  return { resolutions, sizes, offsets, hashed, entries, params: entries * c.features, width: c.levels * c.features };
}

/** Table index of an integer vertex (x, y, z; z = 0 for 2-D) at `level`. u32 arithmetic, the same as the WGSL. */
export function hashGridIndex(c: HashGridConfig, layout: HashGridLayout, level: number, x: number, y: number, z: number): number {
  const begin = layout.offsets[level] as number;
  if (!layout.hashed[level]) {
    const side = (layout.resolutions[level] as number) + 1;
    return begin + x + side * (y + side * z);
  }
  const h = (Math.imul(x, HASH_PRIMES[0]) ^ Math.imul(y, HASH_PRIMES[1]) ^ Math.imul(z, HASH_PRIMES[2])) >>> 0;
  return begin + (h & (2 ** c.log2TableSize - 1));
}

/** Per-level cell and fraction of a position (clamped to [0, 1]^D): the corner weights are products of t / (1 − t). */
function cellOf(c: HashGridConfig, layout: HashGridLayout, level: number, pos: ArrayLike<number>): { base: number[]; t: number[] } {
  const res = layout.resolutions[level] as number;
  const base = [0, 0, 0];
  const t = [0, 0, 0];
  for (let d = 0; d < c.dims; d++) {
    const x = Math.min(Math.max(pos[d] as number, 0), 1);
    const p = x * res;
    const b = Math.min(Math.floor(p), res - 1);
    base[d] = b;
    t[d] = p - b;
  }
  return { base, t };
}

function forEachCorner(c: HashGridConfig, layout: HashGridLayout, level: number, pos: ArrayLike<number>, fn: (entry: number, weight: number) => void): void {
  const { base, t } = cellOf(c, layout, level, pos);
  for (let corner = 0; corner < 1 << c.dims; corner++) {
    let w = 1;
    const v = [0, 0, 0];
    for (let d = 0; d < c.dims; d++) {
      const bit = (corner >> d) & 1;
      w *= bit ? (t[d] as number) : 1 - (t[d] as number);
      v[d] = (base[d] as number) + bit;
    }
    fn(hashGridIndex(c, layout, level, v[0] as number, v[1] as number, v[2] as number), w);
  }
}

/** Forward (f64 arithmetic on the table's values): writes `levels × features` values at `out[offset]`. */
export function hashGridEncode(c: HashGridConfig, table: ArrayLike<number>, pos: ArrayLike<number>, out: Float32Array | Float64Array, offset = 0, layout: HashGridLayout = hashGridLayout(c)): void {
  const F = c.features;
  for (let l = 0; l < c.levels; l++) {
    const acc = [0, 0, 0, 0];
    forEachCorner(c, layout, l, pos, (entry, w) => {
      for (let f = 0; f < F; f++) acc[f] = (acc[f] as number) + w * (table[entry * F + f] as number);
    });
    for (let f = 0; f < F; f++) out[offset + l * F + f] = acc[f] as number;
  }
}

/** Backward: adds dL/dtable of one record, given dL/d(encoded values) `dOut` (levels × features, from `dOutOffset`), into `grad`. */
export function hashGridAccumulate(c: HashGridConfig, pos: ArrayLike<number>, dOut: ArrayLike<number>, grad: Float64Array, dOutOffset = 0, layout: HashGridLayout = hashGridLayout(c)): void {
  const F = c.features;
  for (let l = 0; l < c.levels; l++) {
    forEachCorner(c, layout, l, pos, (entry, w) => {
      for (let f = 0; f < F; f++) grad[entry * F + f] = (grad[entry * F + f] as number) + w * (dOut[dOutOffset + l * F + f] as number);
    });
  }
}

export function initHashGrid(c: HashGridConfig, seed: number): Float32Array {
  const layout = hashGridLayout(c);
  const rng = new Rng(seed);
  const table = new Float32Array(layout.params);
  for (let i = 0; i < table.length; i++) table[i] = (rng.next() * 2 - 1) * HASH_GRID_INIT;
  return table;
}

/** Adam on the table: f32 storage like the GPU, f64 moments. */
export class HashGridAdam {
  readonly table: Float32Array;
  readonly m: Float64Array;
  readonly v: Float64Array;
  step = 0;
  private readonly t: HashGridTrain;
  constructor(table: Float32Array, train: HashGridTrain = DEFAULT_HASH_GRID_TRAIN) {
    this.table = Float32Array.from(table);
    this.m = new Float64Array(table.length);
    this.v = new Float64Array(table.length);
    this.t = train;
  }
  /** `gradient` is dL/dtable of the mean loss. */
  apply(gradient: ArrayLike<number>): void {
    const { learningRate, beta1, beta2, epsilon, sparse } = this.t;
    this.step++;
    const c1 = 1 - beta1 ** this.step;
    const c2 = 1 - beta2 ** this.step;
    for (let i = 0; i < this.table.length; i++) {
      const g = gradient[i] as number;
      if (sparse && g === 0) continue;
      const m = beta1 * (this.m[i] as number) + (1 - beta1) * g;
      const v = beta2 * (this.v[i] as number) + (1 - beta2) * g * g;
      this.m[i] = m;
      this.v[i] = v;
      this.table[i] = (this.table[i] as number) - (learningRate * (m / c1)) / (Math.sqrt(v / c2) + epsilon);
    }
  }
}

/**
 * Encoded network input of one position: the hash-grid values, a constant one (the bias input the other encodings carry), zero
 * padding to `width`. This is what both the WGSL hooks and the oracle feed the MLP.
 */
export function encodeHashGridInput(c: HashGridConfig, table: ArrayLike<number>, pos: ArrayLike<number>, width: number, out: Float32Array | Float64Array = new Float32Array(width), layout?: HashGridLayout): typeof out {
  const l = layout ?? hashGridLayout(c);
  if (l.width + 1 > width) throw new Error(`hash grid needs ${l.width + 1} inputs, the net has ${width}`);
  out.fill(0);
  hashGridEncode(c, table, pos, out, 0, l);
  out[l.width] = 1;
  return out;
}

/** Stateful CPU twin of the GPU training step (MLP weights excluded): encode, MLP gradient, table gradient. For replays. */
export function hashGridBatchGradient(
  c: HashGridConfig,
  shape: MlpShape,
  weights: ArrayLike<number>,
  table: ArrayLike<number>,
  positions: ArrayLike<number>,
  targets: ArrayLike<number>,
  n: number,
): { weightGradient: Float64Array; tableGradient: Float64Array; loss: number } {
  const layout = hashGridLayout(c);
  const inputs = new Float32Array(n * shape.inputs);
  const pos = new Float32Array(3);
  for (let r = 0; r < n; r++) {
    for (let d = 0; d < c.dims; d++) pos[d] = positions[r * c.dims + d] as number;
    encodeHashGridInput(c, table, pos, shape.inputs, inputs.subarray(r * shape.inputs, (r + 1) * shape.inputs), layout);
  }
  const g = batchGradient(shape, weights, inputs, targets, n, undefined, true);
  const tableGradient = new Float64Array(layout.params);
  for (let r = 0; r < n; r++) {
    for (let d = 0; d < c.dims; d++) pos[d] = positions[r * c.dims + d] as number;
    hashGridAccumulate(c, pos, g.inputGradient as Float64Array, tableGradient, r * shape.inputs, layout);
  }
  return { weightGradient: g.gradient, tableGradient, loss: g.loss };
}

// ─── WGSL ───────────────────────────────────────────────────────────────────────────────────────────────

function u32List(values: number[]): string {
  return values.map((v) => `${v}u`).join(', ');
}

/** `@group(g) @binding(b)` declaration of the table the lookup reads (the caller's hooks own the binding). */
export function hashGridTableBindingWgsl(group: number, binding: number): string {
  return `@group(${group}) @binding(${binding}) var<storage, read> nnHgTable: array<f32>;`;
}

/**
 * Lookup: `fn nnHgEncode(pos: vec3f, out: ptr<function, array<f32, NN_IN>>)` writes levels × features values at out[0]
 * (z is ignored for a 2-D grid). Needs `nnHgTable` declared by the caller (`hashGridTableBindingWgsl`) and NN_IN.
 */
export function hashGridEncodeWgsl(c: HashGridConfig): string {
  const layout = hashGridLayout(c);
  const L = c.levels;
  const F = c.features;
  return /* wgsl */ `
const NN_HG_DIMS = ${c.dims}u;
const NN_HG_LEVELS = ${L}u;
const NN_HG_F = ${F}u;
const NN_HG_T = ${2 ** c.log2TableSize}u;
const NN_HG_RES = array<u32, ${L}>(${u32List(layout.resolutions)});
const NN_HG_OFF = array<u32, ${L}>(${u32List(layout.offsets.slice(0, L))});
const NN_HG_HASHED = array<u32, ${L}>(${u32List(layout.hashed.map((h) => (h ? 1 : 0)))});

fn nnHgIndex(level: u32, v: vec3u) -> u32 {
  let begin = NN_HG_OFF[level];
  if (NN_HG_HASHED[level] == 0u) {
    let side = NN_HG_RES[level] + 1u;
    return begin + v.x + side * (v.y + side * v.z);
  }
  let h = v.x ^ (v.y * 2654435761u) ^ (v.z * 805459861u);
  return begin + (h & (NN_HG_T - 1u));
}

fn nnHgCorner(c: u32) -> vec3u { return vec3u(c & 1u, (c >> 1u) & 1u, (c >> 2u) & 1u); }

fn nnHgWeight(t: vec3f, corner: vec3u) -> f32 {
  let wx = select(1.0 - t.x, t.x, corner.x == 1u);
  let wy = select(1.0 - t.y, t.y, corner.y == 1u);
  let wz = select(1.0, select(1.0 - t.z, t.z, corner.z == 1u), NN_HG_DIMS == 3u);
  return wx * wy * wz;
}

fn nnHgEncode(pos: vec3f, out: ptr<function, array<f32, NN_IN>>) {
  let q = clamp(pos, vec3f(0.0), vec3f(1.0));
  for (var l = 0u; l < NN_HG_LEVELS; l++) {
    let res = NN_HG_RES[l];
    let p = q * f32(res);
    let base = min(vec3u(p), vec3u(res - 1u));
    let t = p - vec3f(base);
    var acc = vec4f(0.0);
    for (var c = 0u; c < ${1 << c.dims}u; c++) {
      let corner = nnHgCorner(c);
      let entry = nnHgIndex(l, base + corner);
      let w = nnHgWeight(t, corner);
      for (var f = 0u; f < NN_HG_F; f++) { acc[f] += w * nnHgTable[entry * NN_HG_F + f]; }
    }
    for (var f = 0u; f < NN_HG_F; f++) { (*out)[l * NN_HG_F + f] = acc[f]; }
  }
}
`;
}

/** Largest per-record, per-entry contribution the fixed-point scatter can carry without overflowing an i32 over `capacity` records. */
export function hashGridFixedClip(capacity: number, fixedScale: number): number {
  return Math.floor(2 ** 30 / (capacity * fixedScale));
}

const GROUP = 64;

/**
 * Scatter + Adam module. Group 0 (internal): 0 nnState, 1 first-layer weights, 2 deltas, 3 gradient atomics, 4 table, 5 moments.
 * Group 1 (the caller's, scatter only): must define `fn nnHgRecordPos(r: u32) -> vec3f`, the position record r of THIS step used
 * in its training hook (same hash of the step counter, so the scatter sees the positions the forward saw).
 */
export function hashGridUpdateWgsl(c: HashGridConfig, train: HashGridTrain, shape: MlpShape, precision: Precision, capacity: number, recordPosWgsl: string): string {
  const layout = hashGridLayout(c);
  const F = c.features;
  const LF = layout.width;
  const fixed = train.scatter === 'fixed';
  const clip = hashGridFixedClip(capacity, train.fixedScale);
  if (fixed && clip < 1) throw new Error(`hash grid: capacity ${capacity} × fixedScale ${train.fixedScale} leaves no i32 headroom`);
  const g = (x: number) => (Number.isInteger(x) ? `${x}.0` : String(x));
  const add = fixed
    ? /* wgsl */ `
fn nnHgAdd(i: u32, v: f32) {
  let q = i32(round(clamp(v, -${g(clip)}, ${g(clip)}) * ${g(train.fixedScale)}));
  if (q != 0) { atomicAdd(&nnHgGrad[i], q); }
}`
    : /* wgsl */ `
fn nnHgAdd(i: u32, v: f32) {
  if (v == 0.0) { return; }
  var old = atomicLoad(&nnHgGrad[i]);
  for (var s = 0u; s < 0xffffffffu; s++) {
    let r = atomicCompareExchangeWeak(&nnHgGrad[i], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (r.exchanged) { return; }
    old = r.old_value;
  }
}`;
  const read = fixed ? `f32(atomicExchange(&nnHgGrad[i], 0)) / (f32(nnState.count) * ${g(train.fixedScale)})` : `bitcast<f32>(atomicExchange(&nnHgGrad[i], 0u)) / f32(nnState.count)`;
  return /* wgsl */ `
${header({ shape, precision })}
${hashGridEncodeWgsl(c).replace(/fn nnHgEncode[\s\S]*$/, '')}
const NN_HG_LF = ${LF}u;
const NN_HG_PARAMS = ${layout.params}u;

@group(0) @binding(0) var<storage, read> nnState: NnState;
@group(0) @binding(1) var<storage, read> nnHgWeights: array<T4>;
@group(0) @binding(2) var<storage, read> nnHgDeltas: array<T4>;
@group(0) @binding(3) var<storage, read_write> nnHgGrad: array<atomic<${fixed ? 'i32' : 'u32'}>>;
@group(0) @binding(4) var<storage, read_write> nnHgParams: array<f32>;
@group(0) @binding(5) var<storage, read_write> nnHgMoments: array<f32>;

${recordPosWgsl}
${add}

var<workgroup> nnHgW0: array<f32, ${shape.width * LF}>;

@compute @workgroup_size(${GROUP})
fn nnHgScatter(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  // First-layer weights of the hash-grid inputs: W0[j][i], i < levels × features.
  for (var k = lid; k < ${shape.width * LF}u; k += ${GROUP}u) {
    let j = k / NN_HG_LF;
    let i = k % NN_HG_LF;
    let w = j * NN_IN + i;
    nnHgW0[k] = f32(nnHgWeights[w / 4u][w % 4u]);
  }
  workgroupBarrier();
  let r = gid.x;
  if (r >= nnState.count) { return; }

  // dL/dx = W0^T dz0 (the layer-0 deltas already carry the ReLU derivative).
  var dx: array<f32, ${LF}>;
  for (var j = 0u; j < NN_W; j++) {
    let d = f32(nnHgDeltas[r * NN_S4 + j / 4u][j % 4u]);
    for (var i = 0u; i < NN_HG_LF; i++) { dx[i] += nnHgW0[j * NN_HG_LF + i] * d; }
  }
  let q = clamp(nnHgRecordPos(r), vec3f(0.0), vec3f(1.0));
  for (var l = 0u; l < NN_HG_LEVELS; l++) {
    let res = NN_HG_RES[l];
    let p = q * f32(res);
    let base = min(vec3u(p), vec3u(res - 1u));
    let t = p - vec3f(base);
    for (var c = 0u; c < ${1 << c.dims}u; c++) {
      let corner = nnHgCorner(c);
      let entry = nnHgIndex(l, base + corner);
      let w = nnHgWeight(t, corner);
      for (var f = 0u; f < NN_HG_F; f++) { nnHgAdd(entry * NN_HG_F + f, dx[l * NN_HG_F + f] * w); }
    }
  }
}

@compute @workgroup_size(${GROUP})
fn nnHgAdam(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NN_HG_PARAMS || nnState.count == 0u) { return; }
  let g = ${read};
  ${train.sparse ? 'if (g == 0.0) { return; }' : ''}
  let m = ${g(train.beta1)} * nnHgMoments[2u * i] + ${g(1 - train.beta1)} * g;
  let v = ${g(train.beta2)} * nnHgMoments[2u * i + 1u] + ${g(1 - train.beta2)} * g * g;
  nnHgMoments[2u * i] = m;
  nnHgMoments[2u * i + 1u] = v;
  let step = f32(nnState.step);
  let c1 = 1.0 - pow(${g(train.beta1)}, step);
  let c2 = 1.0 - pow(${g(train.beta2)}, step);
  nnHgParams[i] -= ${g(train.learningRate)} * (m / c1) / (sqrt(v / c2) + ${train.epsilon});
}
`;
}

/**
 * GPU host of the hash-grid table: parameters, gradient accumulator, Adam moments, and the scatter + Adam pipelines.
 * Plug `updater(recordHooks)` into `MlpEngine.encodeTrainStep(..., updateInputs)`; the forward lookup lives in the caller's
 * hooks (`hashGridEncodeWgsl` + `hashGridTableBindingWgsl` over `encoder.table`).
 */
export class HashGridEncoder {
  readonly config: HashGridConfig;
  readonly train: HashGridTrain;
  readonly layout: HashGridLayout;
  readonly table: GPUBuffer;
  readonly gradient: GPUBuffer;
  readonly moments: GPUBuffer;
  private readonly mlp: MlpEngine;
  private readonly scatter: GPUComputePipeline;
  private readonly adam: GPUComputePipeline;
  private readonly scatterGroup: GPUBindGroup;
  private readonly adamGroup: GPUBindGroup;

  private constructor(mlp: MlpEngine, config: HashGridConfig, train: HashGridTrain, scatter: GPUComputePipeline, adam: GPUComputePipeline) {
    this.mlp = mlp;
    this.config = config;
    this.train = train;
    this.layout = hashGridLayout(config);
    this.scatter = scatter;
    this.adam = adam;
    const device = mlp.device;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const buffer = (label: string, bytes: number) => device.createBuffer({ label: `nn hashgrid ${label}`, size: Math.ceil(bytes / 16) * 16, usage });
    this.table = buffer('table', this.layout.params * 4);
    this.gradient = buffer('gradient', this.layout.params * 4);
    this.moments = buffer('moments', this.layout.params * 8);
    const bind = (pipeline: GPUComputePipeline, buffers: [number, GPUBuffer][]) =>
      device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map(([binding, b]) => ({ binding, resource: { buffer: b } })) });
    this.scatterGroup = bind(scatter, [[0, mlp.trainState], [1, mlp.trainWeights], [2, mlp.deltas], [3, this.gradient]]);
    this.adamGroup = bind(adam, [[0, mlp.trainState], [3, this.gradient], [4, this.table], [5, this.moments]]);
  }

  /** `recordPosWgsl` defines `nnHgRecordPos(r)` (and its group-1 bindings). */
  static async create(mlp: MlpEngine, config: HashGridConfig, train: HashGridTrain, recordPosWgsl: string): Promise<HashGridEncoder> {
    if (mlp.forwardKind === 'sgm') throw new Error('hash grid: needs the portable or tiled forward-backward (the sgm one keeps its layer-0 deltas elsewhere)');
    const layout = hashGridLayout(config);
    if (layout.width + 1 > mlp.shape.inputs) throw new Error(`hash grid needs ${layout.width + 1} inputs, the net has ${mlp.shape.inputs}`);
    if (layerIn(mlp.shape, 0) !== mlp.shape.inputs) throw new Error('hash grid: unexpected first layer');
    const device = mlp.device;
    const code = hashGridUpdateWgsl(config, train, mlp.shape, mlp.precision, mlp.capacity, recordPosWgsl);
    const module = device.createShaderModule({ label: 'nn hashgrid update', code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(`hash grid update failed to compile:\n${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n')}`);
    const make = (entryPoint: string) => device.createComputePipelineAsync({ label: `nn hashgrid ${entryPoint}`, layout: 'auto', compute: { module, entryPoint } });
    const [scatter, adam] = await Promise.all([make('nnHgScatter'), make('nnHgAdam')]);
    return new HashGridEncoder(mlp, config, train, scatter, adam);
  }

  /** Layout of group 1 of the scatter pipeline: build the bind group of `recordPosWgsl`'s bindings from it. */
  get recordLayout(): GPUBindGroupLayout {
    return this.scatter.getBindGroupLayout(1);
  }

  /** Callback for `encodeTrainStep(..., updateInputs)`: scatter dL/dx into the table gradient, then Adam on the table. Runs before the MLP's own Adam. */
  updater(recordHooks: GPUBindGroup): (pass: GPUComputePassEncoder) => void {
    return (pass) => {
      pass.setPipeline(this.scatter);
      pass.setBindGroup(0, this.scatterGroup);
      pass.setBindGroup(1, recordHooks);
      pass.dispatchWorkgroups(Math.ceil(this.mlp.capacity / GROUP));
      pass.setPipeline(this.adam);
      pass.setBindGroup(0, this.adamGroup);
      pass.dispatchWorkgroups(Math.ceil(this.layout.params / GROUP));
    };
  }

  /** Uploads the table and clears the gradient accumulator and the moments (also restart `mlp.resetOptimizer()` for the step counter). */
  reset(table: Float32Array): void {
    if (table.length !== this.layout.params) throw new Error(`hash grid reset: expected ${this.layout.params} values, got ${table.length}`);
    const device = this.mlp.device;
    device.queue.writeBuffer(this.table, 0, table.buffer, table.byteOffset, table.byteLength);
    const encoder = device.createCommandEncoder({ label: 'nn hashgrid reset' });
    encoder.clearBuffer(this.gradient);
    encoder.clearBuffer(this.moments);
    device.queue.submit([encoder.finish()]);
  }

  /** Total bytes of table + accumulator + moments. */
  get bytes(): number {
    return this.table.size + this.gradient.size + this.moments.size;
  }

  destroy(): void {
    for (const b of [this.table, this.gradient, this.moments]) b.destroy();
  }
}
