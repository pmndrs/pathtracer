/**
 * env-map-check (P2.8a item 3): the GPU twin of the environment map's WGSL (`rtEnvMapLookup`, `rtEnvMapPdf`, `rtSampleEnvMap`) for
 * every sampler variant (`cdf`, `alias2d`, `aliasHier`, scene copy option `envSampler`). Correctness only, no timing.
 *
 * Per map x sampler (a scene copy with just the map, and a kernel built for it):
 *  - lookup: `rtEnvMapLookup` at random directions against the TypeScript twin (`envMapLookup`), relative to max(1, |L|);
 *  - pdf: `rtEnvMapPdf` against `envMapPdf` away from pixel edges (a direction within 2e-3 of an edge may decode to either pixel);
 *    the pdf integrates to 1 over the sphere (midpoint grid in (u, v), `pdf * 2 pi^2 sin(theta)`, exact for a piecewise-constant pdf);
 *  - sample vs twin: for a (u0, u1) grid and random pairs, the GPU sample's direction against `sampleEnvMap` (the pixel decision is
 *    bit-identical by construction: f32 CDF compares, exact `u * n` for power-of-two bins; a flip is a bug, not noise);
 *  - sample -> pdf: the pdf a sample reports is `rtEnvMapPdf` of its direction (the sample lies inside its pixel);
 *  - histogram: N samples (random u, or `u=stratified`: an `n0 x n1` grid with n1 = 4096 row strata) counted per pixel against
 *    N * p_ij (p = the CDF probabilities): chi-square per degree of freedom over bins with expected count >= 5, total variation, and
 *    zero hits on zero-weight pixels. Random u reads 1 +- a few sqrt(2 / dof). A stratified grid needs MORE strata than bins in each
 *    dimension (n0 >= W for the columns, `alias2d`: n0 >= the padded pixel count) or its own quantisation shows up as error
 *    (a 64-column map with 64 strata in u0 reads chi-square 27 per dof even for the CDF sampler): only use it with a small map and a big n.
 * A wrong alias table (a coin with too few bits, a bad padding) shows in the histogram first, with a pdf that still looks right.
 *
 * Args: maps=sky64,sky512,odd   samplers=cdf,alias2d,aliasHier   packing=split|packed   u=random|stratified   n=4194240 (samples)
 */
import {
  buildSceneCopy,
  detectCaps,
  envMapLookup,
  envMapPdf,
  envMapViewOfTable,
  envUvToDir,
  envWorldToMap,
  f32Bits,
  readLight,
  requestDeviceForCaps,
  rtLightSampleWgsl,
  rtModuleWgsl,
  rtPackSceneAccess,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  sampleEnvMap,
  uploadSceneCopy,
  ENV_SAMPLERS,
  type EnvMapInput,
  type EnvMapView,
  type EnvSampler,
  type SceneCopy,
  type SceneCopyPacking,
} from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

const ROTATION = 0.4;
const Y = (c: readonly number[]) => 0.2126 * (c[0] as number) + 0.7152 * (c[1] as number) + 0.0722 * (c[2] as number);

const KERNELS = /* wgsl */ `
struct TParams { count: u32, a: u32, b: u32, c: u32 }
@group(1) @binding(0) var<storage, read> tIn: array<u32>;
@group(1) @binding(1) var<storage, read_write> tOut: array<u32>;
@group(1) @binding(2) var<uniform> tParams: TParams;

@compute @workgroup_size(64)
fn tSample(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tParams.count) { return; }
    let s = rtSampleEnvMap(rtEnvironment(), vec2f(bitcast<f32>(tIn[id.x * 2u]), bitcast<f32>(tIn[id.x * 2u + 1u])));
    let o = id.x * 7u;
    tOut[o] = bitcast<u32>(s.wi.x); tOut[o + 1u] = bitcast<u32>(s.wi.y); tOut[o + 2u] = bitcast<u32>(s.wi.z);
    tOut[o + 3u] = bitcast<u32>(s.pdf);
    tOut[o + 4u] = bitcast<u32>(s.radiance.x); tOut[o + 5u] = bitcast<u32>(s.radiance.y); tOut[o + 6u] = bitcast<u32>(s.radiance.z);
}

@compute @workgroup_size(64)
fn tDirections(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tParams.count) { return; }
    let d = vec3f(bitcast<f32>(tIn[id.x * 3u]), bitcast<f32>(tIn[id.x * 3u + 1u]), bitcast<f32>(tIn[id.x * 3u + 2u]));
    let e = rtEnvironment();
    let l = rtEnvMapLookup(e, d);
    let o = id.x * 4u;
    tOut[o] = bitcast<u32>(l.x); tOut[o + 1u] = bitcast<u32>(l.y); tOut[o + 2u] = bitcast<u32>(l.z);
    tOut[o + 3u] = bitcast<u32>(rtEnvMapPdf(e, d));
}
`;

// ---------------------------------------------------------------------------------------------------------------
// Maps
// ---------------------------------------------------------------------------------------------------------------

/** A sky with a hot spot (like env-sphere's sun), a dim ground and a few exactly black pixels. */
function skyMap(w: number, h: number, black = true): EnvMapInput {
  const data = new Float32Array(w * h * 3);
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const d = envUvToDir((i + 0.5) / w, (j + 0.5) / h);
      const angle = Math.acos(Math.min(1, Math.max(-1, 0.5 * d[0] + 0.7 * d[1] - 0.5 * d[2])));
      const sun = 40 * Math.exp(-0.5 * (angle / 0.1) ** 2);
      const base = d[1] >= 0 ? 0.3 + 0.7 * (1 - d[1]) : 0.2;
      const dead = black && (i + 3 * j) % 11 === 0;
      data.set(dead ? [0, 0, 0] : [base + sun, base * 0.9 + sun * 0.8, base + sun * 0.5], (j * w + i) * 3);
    }
  }
  return { width: w, height: h, channels: 3, data };
}

const MAPS: Record<string, () => EnvMapInput> = {
  sky64: () => skyMap(64, 32),
  sky512: () => skyMap(512, 256),
  // Not a power of two in either direction: the flat table pads to a power of two, the hierarchical one divides by W and H.
  odd: () => skyMap(100, 37),
};

// ---------------------------------------------------------------------------------------------------------------
// GPU runner
// ---------------------------------------------------------------------------------------------------------------

interface Runner {
  bytes: number;
  run(entry: string, input: Uint32Array, count: number, outWords: number, scene: ReturnType<typeof uploadSceneCopy>): Promise<Uint32Array>;
}

async function makeRunner(device: GPUDevice, code: string, packing: SceneCopyPacking): Promise<Runner> {
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(`env-map-check shader errors:\n${errors.map((m) => `${m.lineNum}: ${m.message}`).join('\n')}`);
  const sceneLayout = device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries(0, undefined, packing) });
  const ioLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  });
  const emptyLayout = device.createBindGroupLayout({ entries: [] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [emptyLayout, ioLayout, sceneLayout] });
  const pipelines = new Map<string, GPUComputePipeline>();
  const pipeline = async (entry: string) => {
    let p = pipelines.get(entry);
    if (!p) {
      p = await device.createComputePipelineAsync({ label: entry, layout, compute: { module, entryPoint: entry } });
      pipelines.set(entry, p);
    }
    return p;
  };
  return {
    bytes: code.length,
    async run(entry, input, count, outWords, scene) {
      const pipe = await pipeline(entry);
      const make = (usage: number, size: number) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
      const inBuffer = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, input.byteLength);
      if (input.byteLength) device.queue.writeBuffer(inBuffer, 0, input.buffer as ArrayBuffer, input.byteOffset, input.byteLength);
      const outBytes = Math.max(16, outWords * 4);
      const outBuffer = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, outBytes);
      const read = make(GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, outBytes);
      const params = make(GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 16);
      device.queue.writeBuffer(params, 0, new Uint32Array([count, 0, 0, 0]));
      const io = device.createBindGroup({ layout: ioLayout, entries: [{ binding: 0, resource: { buffer: inBuffer } }, { binding: 1, resource: { buffer: outBuffer } }, { binding: 2, resource: { buffer: params } }] });
      const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: rtSceneCopyBindGroupEntries(scene) });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(1, io);
      pass.setBindGroup(2, sceneGroup);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(count / 64)));
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, read, 0, outBytes);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const result = new Uint32Array(read.getMappedRange().slice(0)).subarray(0, outWords);
      read.unmap();
      for (const b of [inBuffer, outBuffer, read, params]) b.destroy();
      return result;
    },
  };
}

// ---------------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------------

const f32 = (words: Uint32Array): Float32Array => new Float32Array(words.buffer, words.byteOffset, words.length);

function rng(seed: number): () => number {
  let counter = seed >>> 0;
  return () => {
    // lowbias32 of a counter: independent-looking 24-bit values, exactly representable in f32 like the sampler's u.
    let x = (counter = (counter + 0x9e3779b9) >>> 0);
    x ^= x >>> 16;
    x = Math.imul(x, 0x7feb352d) >>> 0;
    x ^= x >>> 15;
    x = Math.imul(x, 0x846ca68b) >>> 0;
    x ^= x >>> 16;
    return (x >>> 8) / 2 ** 24;
  };
}

function randomDirection(r: () => number): [number, number, number] {
  const z = 1 - 2 * r();
  const s = Math.sqrt(Math.max(0, 1 - z * z));
  const phi = 2 * Math.PI * r();
  return [s * Math.cos(phi), z, s * Math.sin(phi)];
}

/** Pixel of a world direction under the view's rotation, and how far (in pixels) it is from the nearest pixel edge. */
function pixelOf(view: EnvMapView, d: readonly number[]): { i: number; j: number; edge: number } {
  const m = envWorldToMap(view.rotationY, d as [number, number, number]);
  let u = Math.atan2(m[0], -m[2]) / (2 * Math.PI);
  u -= Math.floor(u);
  const v = Math.acos(Math.min(1, Math.max(-1, m[1]))) / Math.PI;
  const fx = u * view.width;
  const fy = v * view.height;
  const i = Math.min(view.width - 1, Math.floor(fx));
  const j = Math.min(view.height - 1, Math.floor(fy));
  const e = (f: number) => Math.min(f - Math.floor(f), Math.ceil(f) - f);
  return { i, j, edge: Math.min(e(fx), e(fy)) };
}

class Tally {
  mismatches: string[] = [];
  metrics: Record<string, number> = {};
  worst(key: string, value: number): void {
    this.metrics[key] = Math.max(this.metrics[key] ?? 0, value);
  }
  add(key: string, value: number): void {
    this.metrics[key] = (this.metrics[key] ?? 0) + value;
  }
  fail(message: string): void {
    this.mismatches.push(message);
  }
}

/** The CDF probabilities of the pixels: Y(texel) sin(theta_j) / S (what every sampler must reproduce). */
function pixelProbabilities(img: EnvMapInput): Float64Array {
  const { width: w, height: h } = img;
  const p = new Float64Array(w * h);
  let total = 0;
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const o = (j * w + i) * 3;
      const v = Y([img.data[o] as number, img.data[o + 1] as number, img.data[o + 2] as number]) * Math.sin((Math.PI * (j + 0.5)) / h);
      p[j * w + i] = v;
      total += v;
    }
  }
  return p.map((v) => v / total);
}

// ---------------------------------------------------------------------------------------------------------------
// One (map, sampler)
// ---------------------------------------------------------------------------------------------------------------

async function checkOne(tag: string, img: EnvMapInput, sampler: EnvSampler, device: GPUDevice, caps: ReturnType<typeof detectCaps>, packing: SceneCopyPacking, mode: string, samples: number, tally: Tally, notes: Record<string, unknown>): Promise<void> {
  const { width: w, height: h } = img;
  const copy: SceneCopy = buildSceneCopy({ meshes: [], instances: [], materials: [], environment: { map: img, scale: 1, rotationY: ROTATION }, options: { envSampler: sampler } });
  const env = readLight(copy, copy.environmentLight).light;
  if (env.kind !== 'environment') throw new Error('no environment light');
  const view: EnvMapView = { words: copy.data, base: env.mapBase, width: w, height: h, rotationY: ROTATION, pdfNorm: env.pdfNorm, sampler };

  const extra = rtLightSampleWgsl({ envMap: true, envImportance: true, envSampler: sampler }) + KERNELS;
  const code = rtModuleWgsl(caps, { scene: { slot: { group: 2, firstBinding: 0 }, layout: copy.layout, packing } }) + '\n' + (packing === 'packed' ? rtPackSceneAccess(extra) : extra);
  const runner = await makeRunner(device, code, packing);
  const gpu = uploadSceneCopy(device, copy, { label: tag, packing });
  const truth = pixelProbabilities(img);
  const at = (k: string) => `${tag}/${k}`;

  // ---- lookup and pdf at random directions -------------------------------------------------------------------
  {
    const r = rng(0x1234);
    const n = 20000;
    const dirs: [number, number, number][] = Array.from({ length: n }, () => randomDirection(r).map(Math.fround) as [number, number, number]);
    const input = new Uint32Array(n * 3);
    dirs.forEach((d, k) => input.set([f32Bits(d[0]), f32Bits(d[1]), f32Bits(d[2])], k * 3));
    const out = await runner.run('tDirections', input, n, n * 4, gpu);
    const v = f32(out);
    let skipped = 0;
    for (let k = 0; k < n; k++) {
      const d = dirs[k] as [number, number, number];
      const cpu = envMapLookup(view, d);
      for (let c = 0; c < 3; c++) tally.worst(at('lookup_rel'), Math.abs((v[k * 4 + c] as number) - (cpu[c] as number)) / Math.max(1, Math.abs(cpu[c] as number)));
      const px = pixelOf(view, d);
      if (px.edge < 2e-3) {
        skipped++;
        continue;
      }
      const cpuPdf = envMapPdf(view, d);
      const m = envWorldToMap(ROTATION, d);
      const sinTheta = Math.sqrt(Math.max(0, 1 - m[1] * m[1]));
      const rel = cpuPdf > 0 ? Math.abs((v[k * 4 + 3] as number) / cpuPdf - 1) : (v[k * 4 + 3] as number) === 0 ? 0 : 1;
      // 1 - y^2 loses digits next to the poles (f32 sqrt of a difference): judge those separately.
      tally.worst(at(sinTheta > 0.05 ? 'pdf_rel' : 'pdf_rel_pole'), rel);
    }
    notes[at('pdf_edge_skipped')] = skipped;
  }

  // ---- the pdf integrates to 1 ---------------------------------------------------------------------------------
  {
    // A whole number of cells per pixel in each direction (a midpoint rule over a piecewise-constant pdf is then exact; 512 cells over 100 pixels read 1.7e-3 off).
    const nu = w * Math.ceil(512 / w);
    const nv = h * Math.ceil(256 / h);
    const dirs = new Uint32Array(nu * nv * 3);
    const weight = new Float64Array(nu * nv);
    for (let b = 0; b < nv; b++) {
      for (let a = 0; a < nu; a++) {
        const m = envUvToDir((a + 0.5) / nu, (b + 0.5) / nv);
        // map space -> world: rotate by +ROTATION about Y (the inverse of envWorldToMap)
        const c = Math.cos(ROTATION);
        const s = Math.sin(ROTATION);
        const d: [number, number, number] = [c * m[0] + s * m[2], m[1], -s * m[0] + c * m[2]];
        const k = b * nu + a;
        dirs.set([f32Bits(d[0]), f32Bits(d[1]), f32Bits(d[2])], k * 3);
        weight[k] = 2 * Math.PI * Math.PI * Math.sin(Math.PI * ((b + 0.5) / nv));
      }
    }
    const out = f32(await runner.run('tDirections', dirs, nu * nv, nu * nv * 4, gpu));
    let sum = 0;
    for (let k = 0; k < nu * nv; k++) sum += (out[k * 4 + 3] as number) * (weight[k] as number);
    sum /= nu * nv;
    tally.worst(at('pdf_integral_error'), Math.abs(sum - 1));
  }

  // ---- samples: twin, sample -> pdf, histogram -------------------------------------------------------------------
  {
    // Stratified n0 x n1 grid (n1 = 4096 row strata: fewer and the sin-weighted rows quantise the quadrature to 1%), or random pairs.
    const n1 = 4096;
    const n0 = Math.max(1, Math.floor(samples / n1));
    const n = mode === 'random' ? samples : n0 * n1;
    const r = rng(0xbeef);
    const us = new Float32Array(n * 2);
    for (let k = 0; k < n; k++) {
      if (mode === 'random') {
        us[k * 2] = r();
        us[k * 2 + 1] = r();
      } else {
        us[k * 2] = (Math.floor(k / n1) + 0.5) / n0;
        us[k * 2 + 1] = ((k % n1) + 0.5) / n1;
      }
    }
    const out = await runner.run('tSample', new Uint32Array(us.buffer), n, n * 7, gpu);
    const o = f32(out);

    // Twin on the first 20000 samples (spread over the whole sequence).
    let flips = 0;
    let checked = 0;
    const stride = Math.max(1, Math.floor(n / 20000));
    for (let k = 0; k < n; k += stride) {
      const cpu = sampleEnvMap(view, us[k * 2] as number, us[k * 2 + 1] as number);
      const wi = [o[k * 7] as number, o[k * 7 + 1] as number, o[k * 7 + 2] as number];
      const dist = Math.hypot(wi[0]! - cpu.wi[0], wi[1]! - cpu.wi[1], wi[2]! - cpu.wi[2]);
      checked++;
      tally.worst(at('sample_len_error'), Math.abs(Math.hypot(...wi) - 1));
      if (dist > 1e-3) flips++;
      else tally.worst(at('sample_twin_dist'), dist);
    }
    tally.add(at('sample_twin_flips'), flips);
    notes[at('sample_twin_checked')] = checked;
    // GPU division is not correctly rounded and `u * n` with a non-power-of-two n differs by an ulp from the twin's f64 product: a flip is
    // one pixel decision in a million at most. More than 0.1% is a bug.
    if (flips > Math.max(2, checked * 1e-3)) tally.fail(`${at('sample_twin')}: ${flips} of ${checked} samples differ from the TypeScript twin`);

    // Sample -> pdf: the density a sample reports is the pdf of its direction; histogram of the pixel it fell in.
    const counts = new Float64Array(w * h);
    let pdfBad = 0;
    let dead = 0;
    let edgeHits = 0;
    for (let k = 0; k < n; k++) {
      const wi = [o[k * 7] as number, o[k * 7 + 1] as number, o[k * 7 + 2] as number];
      const px = pixelOf(view, wi);
      // A point ON a pixel edge (the cdf sampler's du = 0 when u hits a CDF value) decodes to either neighbour in f32: counted, not judged.
      if (px.edge < 1e-4 && !((truth[px.j * w + px.i] as number) > 0)) {
        edgeHits++;
        continue;
      }
      counts[px.j * w + px.i] = (counts[px.j * w + px.i] as number) + 1;
      if (k % 7 === 0 && px.edge > 2e-3) {
        const reported = o[k * 7 + 3] as number;
        const direct = envMapPdf(view, wi as [number, number, number]);
        const m = envWorldToMap(ROTATION, wi as [number, number, number]);
        if (Math.sqrt(Math.max(0, 1 - m[1] * m[1])) > 0.05 && !(Math.abs(reported / direct - 1) < 1e-3)) pdfBad++;
      }
      if (!((o[k * 7 + 3] as number) > 0)) dead++;
    }
    tally.add(at('sample_pdf_mismatch'), pdfBad);
    tally.add(at('sample_zero_pdf'), dead);
    tally.add(at('zero_weight_edge_hits'), edgeHits);
    if (pdfBad > Math.max(2, n * 1e-4)) tally.fail(`${at('sample_pdf')}: ${pdfBad} samples report a pdf other than rtEnvMapPdf of their direction`);
    if (dead > n * 1e-3) tally.fail(`${at('sample_zero_pdf')}: ${dead} of ${n} samples have pdf 0`);

    // Histogram vs p_ij: chi-square over bins with expected >= 5 (the rest merged), total variation, no hits on zero-weight pixels.
    let chi = 0;
    let dof = 0;
    let restExpected = 0;
    let restCount = 0;
    let zeroHits = 0;
    let tv = 0;
    for (let k = 0; k < w * h; k++) {
      const expected = n * (truth[k] as number);
      tv += Math.abs((counts[k] as number) / n - (truth[k] as number));
      if (!(truth[k] as number > 0)) {
        zeroHits += counts[k] as number;
        continue;
      }
      if (expected >= 5) {
        chi += ((counts[k] as number) - expected) ** 2 / expected;
        dof++;
      } else {
        restExpected += expected;
        restCount += counts[k] as number;
      }
    }
    if (restExpected >= 5) {
      chi += (restCount - restExpected) ** 2 / restExpected;
      dof++;
    }
    tally.metrics[at('chi2_per_dof')] = chi / Math.max(1, dof);
    tally.metrics[at('total_variation')] = tv / 2;
    tally.add(at('zero_weight_hits'), zeroHits);
    notes[at('histogram')] = { n, mode, bins: dof, pixels: w * h };
    if (zeroHits > 0) tally.fail(`${at('histogram')}: ${zeroHits} samples fell on zero-weight pixels`);
    // Stratified: far below 1 is fine (a wrong table is orders above); random: 1 +- a few sqrt(2 / dof).
    const limit = mode === 'random' ? 1 + 6 * Math.sqrt(2 / Math.max(1, dof)) : 1.5;
    if (!(chi / Math.max(1, dof) < limit)) tally.fail(`${at('histogram')}: chi-square per dof ${(chi / dof).toFixed(3)} over ${dof} bins (limit ${limit.toFixed(3)})`);
  }

  notes[at('words')] = { dataWords: copy.data.length, mapBase: env.mapBase, kernelBytes: runner.bytes };
  gpu.destroy();
}

try {
  const args = getArgs();
  const maps = (args.maps ?? 'sky64,sky512,odd').split(',').filter(Boolean);
  const samplers = (args.samplers ?? ENV_SAMPLERS.join(',')).split(',').filter(Boolean) as EnvSampler[];
  const packing = (args.packing ?? 'split') as SceneCopyPacking;
  const mode = args.u ?? 'random';
  const samples = numberArg(args, 'n', 4194240);
  for (const s of samplers) if (!ENV_SAMPLERS.includes(s)) throw new Error(`unknown sampler '${s}'`);
  for (const m of maps) if (!MAPS[m]) throw new Error(`unknown map '${m}' (${Object.keys(MAPS).join(', ')})`);
  if (!['stratified', 'random'].includes(mode)) throw new Error('u must be stratified or random');
  if (samples > 64 * 65535) throw new Error('n is at most 4194240 (one dispatch)');

  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'env-map-check' });
  deviceErrors = watchDevice(device);

  const tally = new Tally();
  const notes: Record<string, unknown> = {};
  for (const name of maps) {
    const img = (MAPS[name] as () => EnvMapInput)();
    for (const sampler of samplers) await checkOne(`${name}/${sampler}`, img, sampler, device, caps, packing, mode, samples, tally, notes);
  }
  await drainDevice(device);

  // Gates (worst case over everything above; the per-case numbers are in the metrics).
  const gate = (suffix: string, limit: number) => {
    for (const [k, v] of Object.entries(tally.metrics)) if (k.endsWith(suffix) && !(v <= limit)) tally.fail(`${k} = ${v} (limit ${limit})`);
  };
  gate('/lookup_rel', 5e-3);
  gate('/pdf_rel', 1e-3);
  gate('/pdf_rel_pole', 2e-2);
  gate('/pdf_integral_error', 2e-3);
  gate('/sample_len_error', 1e-5);
  gate('/sample_twin_dist', 1e-4);
  if (deviceErrors.length) tally.fail(`device errors: ${deviceErrors.join('; ')}`);
  if (tally.mismatches.length) throw new Error(`env-map-check failed: ${tally.mismatches.length} mismatches\n${tally.mismatches.slice(0, 40).join('\n')}`);

  reportResult({ scene: maps.join('+'), renderer: 'rt-env-map-check', config: { maps, samplers, packing, u: mode, samples, caps: { tier: caps.tier, subgroups: caps.subgroups } }, metrics: { ...tally.metrics, mismatches: tally.mismatches.length }, notes }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
