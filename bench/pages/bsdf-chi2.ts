/**
 * Distribution test of the GPU BSDF sampler (issue #31 finding 2), used by `bsdf-check` (`check=chi2`, and for every per-value
 * mismatch it classifies). A per-value comparison of `ptBsdfSample` (same u on GPU and CPU) cannot tell a wrong sampler from a
 * right sampler whose u -> wi map moved a little (GPU `sin` / `cos` are not correctly rounded; D3D allows ~1e-4 absolute error),
 * which on a narrow lobe moves f and pdf of ONE sample by a percent. This test asks the question that matters to an integrator:
 * do GPU samples follow the pdf the CPU twin evaluates, and is E[f |cos| / pdf] the lobe's albedo?
 *
 * - GPU draws n samples wi for one (params, wo) with u from a PCG hash (independent of the CPU stream).
 * - Bins: polar coordinates around the lobe centres (pass A: mirror direction, wo-side hemisphere; pass B: refracted
 *   direction, other hemisphere) with the radial warp psi = pi t^3 of `bruteForceAlbedo`, so a lobe of alpha 0.01 is
 *   resolved (a uniform (theta, phi) grid is not); plus one bin for failed samples.
 * - Expected counts: the CPU twin's pdf (f64) integrated over each bin on a sub x sub midpoint grid in (t, chi).
 * - Chi-square with bins of expected count < 5 pooled. The same binning is run on the CPU twin's own sampler with the same n
 *   (`cpu_chi2`): the test's floor (quadrature error of the expected counts), so a GPU number is read against it.
 * - Aggregates: mean of f |cos| / pdf per channel (GPU, CPU sampler) against `bruteForceAlbedo` (z with the sample SE),
 *   and the sampled pdf against the evaluated pdf at the sampled wi (GPU self-consistency and against the TS twin).
 */

import { ptBsdfEval, ptBsdfSample, ptFrameFromNormal, ptRefract, type PtBsdfOptions, type PtBsdfParams, type PtVec3 } from '../../packages/pathtracer/src/bsdf/bsdf.ts';
import { ptBsdfWgsl } from '../../packages/pathtracer/src/bsdf/bsdf-wgsl.ts';
import { bruteForceAlbedo, chiSquarePValue, rng } from '../../packages/pathtracer/src/bsdf/bsdf.testutil.ts';

export interface Chi2Lobe {
  name: string;
  p: PtBsdfParams;
  wo: PtVec3;
  options: PtBsdfOptions;
  /** Evaluate the expected counts from these parameters instead (negative control: the test must reject them). */
  pdfParams?: PtBsdfParams;
}

export interface Chi2Side {
  stat: number;
  dof: number;
  p: number;
  /** largest |o - e| / sqrt(e) over the unpooled bins */
  maxZ: number;
  failures: number;
  /** mean of f |cos| / pdf per channel over all n (failures count 0) and its standard error */
  mean: [number, number, number];
  se: [number, number, number];
}

export interface Chi2Result {
  name: string;
  n: number;
  bins: number;
  expectedFailures: number;
  gpu: Chi2Side;
  cpu: Chi2Side | null;
  /** bruteForceAlbedo refl + trans per channel */
  albedo: [number, number, number];
  /** max over channels of |gpu mean - albedo| / se */
  albedoZ: number;
  /** GPU sampled pdf vs GPU eval pdf at the sampled wi: mean, p99, max of the relative difference (Infinity: eval pdf 0) */
  pdfSelf: [number, number, number];
  /** GPU sampled pdf vs the TS twin's eval pdf at the GPU's wi (f64) */
  pdfTwin: [number, number, number];
}

const IN_FLOATS = 24;
const OUT_FLOATS = 12;

function kernel(options: PtBsdfOptions): string {
  return `${ptBsdfWgsl(options)}
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<uniform> job: vec4u;

fn c2Hash(v0: u32) -> u32 {
  var v = v0 * 747796405u + 2891336453u;
  let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
  return (w >> 22u) ^ w;
}
fn c2U(i: u32, k: u32) -> f32 { return f32(c2Hash(c2Hash(i * 3u + k) ^ job.y) >> 8u) * (1.0 / 16777216.0); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= job.x) { return; }
  var p: PtBsdfParams;
  p.kind = u32(inp[0]);
  p.ior = inp[1];
  p.alpha = vec2f(inp[2], inp[3]);
  p.reflectance = vec3f(inp[4], inp[5], inp[6]);
  p.eta = vec3f(inp[7], inp[8], inp[9]);
  p.k = vec3f(inp[10], inp[11], inp[12]);
  let wo = vec3f(inp[13], inp[14], inp[15]);
  let u = vec3f(c2U(i, 0u), c2U(i, 1u), c2U(i, 2u));
  let s = ptBsdfSample(p, wo, u);
  let o = i * ${OUT_FLOATS}u;
  outp[o] = s.wi.x; outp[o + 1u] = s.wi.y; outp[o + 2u] = s.wi.z; outp[o + 3u] = f32(s.flags);
  if (s.flags == 0u) {
    for (var k = 4u; k < ${OUT_FLOATS}u; k++) { outp[o + k] = 0.0; }
    return;
  }
  let w = s.f * abs(s.wi.z) / s.pdf;
  let e = ptBsdfEval(p, wo, s.wi);
  outp[o + 4u] = w.x; outp[o + 5u] = w.y; outp[o + 6u] = w.z;
  outp[o + 7u] = s.pdf; outp[o + 8u] = e.pdf;
}
`;
}

interface Geometry {
  sign: number;
  centres: [PtVec3, PtVec3];
  frames: [{ t: PtVec3; b: PtVec3 }, { t: PtVec3; b: PtVec3 }];
}

function geometry(p: PtBsdfParams, wo: PtVec3): Geometry {
  const mirror: PtVec3 = [-wo[0], -wo[1], wo[2]];
  const refr = ptRefract(wo, [0, 0, 1], p.ior || 1.5);
  const through: PtVec3 = refr ? refr.wt : [-wo[0], -wo[1], -wo[2]];
  const fa = ptFrameFromNormal(mirror);
  const fb = ptFrameFromNormal(through);
  return { sign: wo[2] >= 0 ? 1 : -1, centres: [mirror, through], frames: [fa, fb] };
}

function d3(a: PtVec3, b: PtVec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Bin index of a direction (f64-normalised), or -1 on the horizon. */
function binOf(g: Geometry, wi: PtVec3, nr: number, nphi: number): number {
  if (wi[2] === 0) return -1;
  const pass = wi[2] * g.sign > 0 ? 0 : 1;
  const c = g.centres[pass];
  const f = g.frames[pass];
  const x = d3(wi, f.t);
  const y = d3(wi, f.b);
  const z = d3(wi, c);
  const psi = Math.atan2(Math.hypot(x, y), z);
  const t = Math.cbrt(psi / Math.PI);
  const ir = Math.min(nr - 1, Math.floor(t * nr));
  let chi = Math.atan2(y, x);
  if (chi < 0) chi += 2 * Math.PI;
  const ip = Math.min(nphi - 1, Math.floor((chi / (2 * Math.PI)) * nphi));
  return (pass * nr + ir) * nphi + ip;
}

function expectedCounts(g: Geometry, p: PtBsdfParams, wo: PtVec3, options: PtBsdfOptions, n: number, nr: number, nphi: number, sub: number): Float64Array {
  const e = new Float64Array(2 * nr * nphi);
  for (let pass = 0; pass < 2; pass++) {
    const c = g.centres[pass] as PtVec3;
    const f = g.frames[pass] as { t: PtVec3; b: PtVec3 };
    for (let ir = 0; ir < nr; ir++) {
      for (let a = 0; a < sub; a++) {
        const t = (ir + (a + 0.5) / sub) / nr;
        const psi = Math.PI * t * t * t;
        const dpsi = (3 * Math.PI * t * t) / (nr * sub);
        const sp = Math.sin(psi);
        const cp = Math.cos(psi);
        const w = sp * dpsi * ((2 * Math.PI) / (nphi * sub)) * n;
        for (let ip = 0; ip < nphi; ip++) {
          let acc = 0;
          for (let b = 0; b < sub; b++) {
            const chi = ((ip + (b + 0.5) / sub) / nphi) * 2 * Math.PI;
            const cc = Math.cos(chi) * sp;
            const ss = Math.sin(chi) * sp;
            const wi: PtVec3 = [c[0] * cp + f.t[0] * cc + f.b[0] * ss, c[1] * cp + f.t[1] * cc + f.b[1] * ss, c[2] * cp + f.t[2] * cc + f.b[2] * ss];
            if (wi[2] === 0 || (wi[2] * g.sign > 0 ? 0 : 1) !== pass) continue;
            acc += ptBsdfEval(p, wo, wi, options).pdf;
          }
          const k = (pass * nr + ir) * nphi + ip;
          e[k] = (e[k] as number) + acc * w;
        }
      }
    }
  }
  return e;
}

function chi2(observed: Float64Array, expected: Float64Array, failures: number, n: number): { stat: number; dof: number; p: number; maxZ: number; bins: number; expectedFailures: number } {
  let expSum = 0;
  for (const e of expected) expSum += e;
  const failExp = Math.max(0, n - expSum);
  let stat = 0;
  let bins = 0;
  let maxZ = 0;
  let po = 0;
  let pe = 0;
  for (let i = 0; i < expected.length; i++) {
    const e = expected[i] as number;
    const o = observed[i] as number;
    if (e < 5) {
      po += o;
      pe += e;
      continue;
    }
    stat += ((o - e) * (o - e)) / e;
    maxZ = Math.max(maxZ, Math.abs(o - e) / Math.sqrt(e));
    bins++;
  }
  po += failures;
  pe += failExp;
  if (pe >= 5 || po > 0) {
    const e = Math.max(pe, 5);
    stat += ((po - e) * (po - e)) / e;
    maxZ = Math.max(maxZ, Math.abs(po - e) / Math.sqrt(e));
    bins++;
  }
  const dof = bins - 1;
  return { stat, dof, p: chiSquarePValue(stat, dof), maxZ, bins, expectedFailures: failExp };
}

function unit(v: PtVec3): PtVec3 {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
}

function quantiles(values: Float64Array, count: number): [number, number, number] {
  if (count === 0) return [0, 0, 0];
  const a = values.slice(0, count).sort();
  let sum = 0;
  for (const v of a) sum += v;
  return [sum / count, a[Math.min(count - 1, Math.floor(count * 0.99))] as number, a[count - 1] as number];
}

function cpuSide(lobe: Chi2Lobe, g: Geometry, expected: Float64Array, n: number, seed: number, nr: number, nphi: number): Chi2Side {
  const { p, wo } = lobe;
  const rand = rng(seed ^ 0x9e3779b9);
  const cobs = new Float64Array(expected.length);
  let cf = 0;
  const cs = [0, 0, 0];
  const csq = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const smp = ptBsdfSample(p, wo, [rand(), rand(), rand()], lobe.options);
    if (smp.flags === 0) {
      cf++;
      continue;
    }
    const b = binOf(g, unit(smp.wi), nr, nphi);
    if (b < 0) cf++;
    else cobs[b] = (cobs[b] as number) + 1;
    const k = Math.abs(smp.wi[2]) / smp.pdf;
    for (let c = 0; c < 3; c++) {
      const v = (smp.f[c] as number) * k;
      cs[c] = (cs[c] as number) + v;
      csq[c] = (csq[c] as number) + v * v;
    }
  }
  const cst = chi2(cobs, expected, cf, n);
  const cm = cs.map((x) => x / n) as [number, number, number];
  return { stat: cst.stat, dof: cst.dof, p: cst.p, maxZ: cst.maxZ, failures: cf, mean: cm, se: [0, 1, 2].map((c) => Math.sqrt(Math.max(0, (csq[c] as number) / n - (cm[c] as number) ** 2) / n)) as [number, number, number] };
}

/** The CPU twin's sampler through the same binned test (Node-usable: no GPU). */
export function cpuChi2(lobe: Chi2Lobe, s: Chi2Settings): Chi2Side {
  const nr = s.nr ?? 64;
  const nphi = s.nphi ?? 32;
  const sub = s.sub ?? 24;
  const g = geometry(lobe.p, lobe.wo);
  const expected = expectedCounts(g, lobe.pdfParams ?? lobe.p, lobe.wo, lobe.options, s.n, nr, nphi, sub);
  return cpuSide(lobe, g, expected, s.n, s.seed, nr, nphi);
}

export interface Chi2Settings {
  n: number;
  seed: number;
  nr?: number;
  nphi?: number;
  sub?: number;
  /** also run the CPU twin's sampler through the same bins (the test's floor) */
  cpu?: boolean;
  /** TS-twin pdf comparison on the first m GPU samples (cost) */
  twinPdfSamples?: number;
}

/** Runs one lobe. The pipeline cache is keyed on the options' JSON (one compile per module configuration). */
export async function gpuChi2(device: GPUDevice, lobe: Chi2Lobe, s: Chi2Settings, cache: Map<string, GPUComputePipeline>): Promise<Chi2Result> {
  const { n, seed } = s;
  const nr = s.nr ?? 64;
  const nphi = s.nphi ?? 32;
  const sub = s.sub ?? 24;
  const key = JSON.stringify(lobe.options);
  let pipeline = cache.get(key);
  if (!pipeline) {
    const module = device.createShaderModule({ code: kernel(lobe.options) });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) throw new Error(`chi2 WGSL failed to compile:\n${errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
    pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    cache.set(key, pipeline);
  }
  const { p, wo } = lobe;
  const input = new Float32Array(IN_FLOATS);
  input.set([p.kind, p.ior, p.alpha[0], p.alpha[1], ...p.reflectance, ...p.eta, ...p.k, ...wo]);
  const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input);
  const jobBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(jobBuf, 0, new Uint32Array([n, seed >>> 0, 0, 0]));
  const outBytes = n * OUT_FLOATS * 4;
  const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: inBuf } },
      { binding: 1, resource: { buffer: outBuf } },
      { binding: 2, resource: { buffer: jobBuf } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  const groups = Math.ceil(n / 64);
  const maxX = device.limits.maxComputeWorkgroupsPerDimension;
  if (groups > maxX) throw new Error(`chi2: ${n} samples need ${groups} workgroups (limit ${maxX})`);
  pass.dispatchWorkgroups(groups);
  pass.end();
  encoder.copyBufferToBuffer(outBuf, 0, readback, 0, outBytes);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  inBuf.destroy();
  jobBuf.destroy();
  outBuf.destroy();
  readback.destroy();

  const g = geometry(p, wo);
  const expected = expectedCounts(g, lobe.pdfParams ?? p, wo, lobe.options, n, nr, nphi, sub);
  const twinM = Math.min(n, s.twinPdfSamples ?? 200_000);

  // GPU side
  const obs = new Float64Array(expected.length);
  let failures = 0;
  const sum = [0, 0, 0];
  const sq = [0, 0, 0];
  const selfRel = new Float64Array(n);
  const twinRel = new Float64Array(twinM);
  let selfCount = 0;
  let twinCount = 0;
  for (let i = 0; i < n; i++) {
    const o = i * OUT_FLOATS;
    const flags = out[o + 3] as number;
    if (flags === 0) {
      failures++;
      continue;
    }
    const wiRaw: PtVec3 = [out[o] as number, out[o + 1] as number, out[o + 2] as number];
    const b = binOf(g, unit(wiRaw), nr, nphi);
    if (b < 0) failures++;
    else obs[b] = (obs[b] as number) + 1;
    for (let c = 0; c < 3; c++) {
      const v = out[o + 4 + c] as number;
      sum[c] = (sum[c] as number) + v;
      sq[c] = (sq[c] as number) + v * v;
    }
    const sp = out[o + 7] as number;
    const ep = out[o + 8] as number;
    selfRel[selfCount++] = ep > 0 ? Math.abs(sp / ep - 1) : Infinity;
    if (i < twinM) {
      const ev = ptBsdfEval(p, wo, wiRaw, lobe.options).pdf;
      twinRel[twinCount++] = ev > 0 ? Math.abs(sp / ev - 1) : Infinity;
    }
  }
  const stats = chi2(obs, expected, failures, n);
  const mean = sum.map((x) => x / n) as [number, number, number];
  const se = [0, 1, 2].map((c) => Math.sqrt(Math.max(0, (sq[c] as number) / n - (mean[c] as number) ** 2) / n)) as [number, number, number];
  const gpu: Chi2Side = { stat: stats.stat, dof: stats.dof, p: stats.p, maxZ: stats.maxZ, failures, mean, se };

  // CPU twin through the same bins (the floor of the test)
  const cpu = (s.cpu ?? true) ? cpuSide(lobe, g, expected, n, seed, nr, nphi) : null;

  const alb = bruteForceAlbedo(p, wo, lobe.options, 800, 360);
  const albedo: [number, number, number] = [alb.refl[0] + alb.trans[0], alb.refl[1] + alb.trans[1], alb.refl[2] + alb.trans[2]];
  let albedoZ = 0;
  for (let c = 0; c < 3; c++) albedoZ = Math.max(albedoZ, Math.abs((mean[c] as number) - (albedo[c] as number)) / Math.max(se[c] as number, 1e-12));
  return { name: lobe.name, n, bins: stats.bins, expectedFailures: stats.expectedFailures, gpu, cpu, albedo, albedoZ, pdfSelf: quantiles(selfRel, selfCount), pdfTwin: quantiles(twinRel, twinCount) };
}

/** The lobes of `bsdf-check check=chi2`: the narrow ones of #31 finding 2, the tangent threshold, controls, and one negative control. */
export function defaultChi2Lobes(): Chi2Lobe[] {
  const f = Math.fround;
  const dir = (thetaDeg: number, phiDeg: number, below = false): PtVec3 => {
    const t = (thetaDeg * Math.PI) / 180;
    const ph = (phiDeg * Math.PI) / 180;
    const v: PtVec3 = [f(Math.sin(t) * Math.cos(ph)), f(Math.sin(t) * Math.sin(ph)), f((below ? -1 : 1) * Math.cos(t))];
    return v;
  };
  const gold = (a: number): PtBsdfParams => ({ kind: 1, ior: f(1.5), alpha: [f(a), f(a)], reflectance: [0, 0, 0], eta: [0.143, 0.375, 1.442].map(f) as unknown as PtVec3, k: [3.983, 2.386, 1.603].map(f) as unknown as PtVec3 });
  const glass = (a: number, ior = 1.5): PtBsdfParams => ({ kind: 2, ior: f(ior), alpha: [f(a), f(a)], reflectance: [0, 0, 0], eta: [0, 0, 0], k: [0, 0, 0] });
  const std: PtBsdfOptions = { vndf: 'standard', transport: 'radiance' };
  // tan(theta) = sqrt(1 / 0.99999^2 - 1) / alpha puts wh.z exactly on the tangent threshold of the standard VNDF sampler
  const thr = (Math.atan(Math.sqrt(1 / (0.99999 * 0.99999) - 1) / 0.01) * 180) / Math.PI;
  return [
    { name: 'conductor-a0.01-th60', p: gold(0.01), wo: dir(60, 20), options: std },
    { name: 'conductor-a0.01-threshold', p: gold(0.01), wo: dir(thr, 35), options: std },
    { name: 'conductor-a0.0625-grazing', p: gold(0.0625), wo: dir(82.5, 246), options: std },
    { name: 'dielectric-a0.01-inside', p: glass(0.01), wo: dir(13.3, 0.2, true), options: std },
    { name: 'dielectric-a0.0625-th45', p: glass(0.0625), wo: dir(45, 10), options: std },
    { name: 'dielectric-a0.0625-inside30', p: glass(0.0625), wo: dir(30, 10, true), options: std },
    { name: 'conductor-a0.01-cap', p: gold(0.01), wo: dir(60, 20), options: { vndf: 'cap', transport: 'radiance' } },
    { name: 'control-conductor-a0.3', p: gold(0.3), wo: dir(45, 10), options: std },
    { name: 'control-dielectric-a0.3', p: glass(0.3), wo: dir(45, 10), options: std },
    // Negative control: samples of alpha 0.01 against the pdf of alpha 0.0103 (3% wider). Must FAIL (p ~ 0), else the test has no power.
    { name: 'negative-conductor-a0.01-vs-0.0103', p: gold(0.01), wo: dir(60, 20), options: std, pdfParams: gold(0.0103) },
  ];
}

/** GPU sin / cos / sqrt against f64 on the f32 arguments the GPU itself formed (theta = 2 pi u as in `ptGgxSampleWm`). */
export async function trigProbe(device: GPUDevice, n: number): Promise<{ sinMaxAbs: number; cosMaxAbs: number; sinP99: number; sqrtMaxRel: number; worstU: number }> {
  const code = `
const PI: f32 = 3.14159265358979323846;
@group(0) @binding(0) var<storage, read_write> outp: array<f32>;
@group(0) @binding(1) var<uniform> job: vec4u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= job.x) { return; }
  let u = (f32(i) + 0.5) / f32(job.x);
  let theta = 2.0 * PI * u;
  outp[i * 5u] = u; outp[i * 5u + 1u] = theta; outp[i * 5u + 2u] = sin(theta); outp[i * 5u + 3u] = cos(theta); outp[i * 5u + 4u] = sqrt(u);
}`;
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const bytes = n * 5 * 4;
  const outBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const jobBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(jobBuf, 0, new Uint32Array([n, 0, 0, 0]));
  const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: outBuf } }, { binding: 1, resource: { buffer: jobBuf } }] });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  enc.copyBufferToBuffer(outBuf, 0, readback, 0, bytes);
  device.queue.submit([enc.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const o = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  outBuf.destroy();
  jobBuf.destroy();
  readback.destroy();
  let sinMaxAbs = 0;
  let cosMaxAbs = 0;
  let sqrtMaxRel = 0;
  let worstU = 0;
  const sinErr = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const u = o[i * 5] as number;
    const th = o[i * 5 + 1] as number;
    const es = Math.abs((o[i * 5 + 2] as number) - Math.sin(th));
    const ec = Math.abs((o[i * 5 + 3] as number) - Math.cos(th));
    sinErr[i] = Math.max(es, ec);
    if (es > sinMaxAbs) {
      sinMaxAbs = es;
      worstU = u;
    }
    cosMaxAbs = Math.max(cosMaxAbs, ec);
    if (u > 0) sqrtMaxRel = Math.max(sqrtMaxRel, Math.abs((o[i * 5 + 4] as number) / Math.sqrt(u) - 1));
  }
  sinErr.sort();
  return { sinMaxAbs, cosMaxAbs, sinP99: sinErr[Math.floor(n * 0.99)] as number, sqrtMaxRel, worstU };
}
