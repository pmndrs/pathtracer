/**
 * bsdf-check: correctness only (no timing). Runs `ptBsdfEval` and `ptBsdfSample` (WGSL, packages/pathtracer/src/bsdf)
 * on the GPU for a fixed seeded set of inputs and compares with the TS twin (f64, inputs rounded to f32 first).
 *
 * Four module configurations: VNDF standard + radiance transport, VNDF spherical cap + radiance, standard + importance, and the diffuse-transmission build (P2.29).
 * Cases mix diffuse, smooth/rough conductor (gold, isotropic and anisotropic alpha), smooth/rough dielectric (ior 1.5,
 * wo on both sides), black. Tolerance: |gpu - cpu| <= tol * max(|gpu|, |cpu|) + abs for f and pdf, direction 1e-3 abs.
 * A flag mismatch (u at a Fresnel decision boundary, grazing TIR) is counted, not compared, and must stay under 0.5 %.
 *
 * Sampled values off by more than tol are accepted only as RIM PRECISION (#31 finding 2): u on the rim of the VNDF disk (u0 >= 0.98), error <= rimrel,
 * and the case's own lobe passes the distribution test of `bsdf-chi2.ts` (GPU samples vs the TS pdf, chi-square p >= pmin, albedo z < 4); they are counted
 * (`*_sample_rim_precision`, limit rimlimit x compared) and listed in notes. `check=chi2` runs the distribution test on the narrow lobes of #31, the tangent
 * threshold, controls and a negative control (must be rejected), plus a GPU sin / cos / sqrt probe.
 *
 * Args: cases=3000 (per configuration), tol=5e-3, check=values|chi2, chi2n=2097152, chi2seed, pmin=1e-3, rimrel=0.05, rimlimit=1e-3
 */

import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { PT_BSDF_BLACK, PT_BSDF_CONDUCTOR, PT_BSDF_DIELECTRIC, PT_BSDF_DIFFTRANS, PT_BSDF_DIFFUSE, ptBsdfEval, ptBsdfSample, type PtBsdfOptions, type PtBsdfParams, type PtVec3 } from '../../packages/pathtracer/src/bsdf/bsdf.ts';
import { ptBsdfWgsl } from '../../packages/pathtracer/src/bsdf/bsdf-wgsl.ts';
import { defaultChi2Lobes, gpuChi2, trigProbe, type Chi2Lobe, type Chi2Result, type Chi2Settings } from './bsdf-chi2.ts';

const IN_STRIDE = 24;
const OUT_STRIDE = 16;

function shaderSource(options: PtBsdfOptions): string {
  return `${ptBsdfWgsl(options)}
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&inp) / ${IN_STRIDE}u) { return; }
  let b = i * ${IN_STRIDE}u;
  var p: PtBsdfParams;
  p.kind = u32(inp[b]);
  p.ior = inp[b + 1u];
  p.alpha = vec2f(inp[b + 2u], inp[b + 3u]);
  p.reflectance = vec3f(inp[b + 4u], inp[b + 5u], inp[b + 6u]);
  p.eta = vec3f(inp[b + 7u], inp[b + 8u], inp[b + 9u]);
  p.k = vec3f(inp[b + 10u], inp[b + 11u], inp[b + 12u]);
  let wo = vec3f(inp[b + 13u], inp[b + 14u], inp[b + 15u]);
  let wi = vec3f(inp[b + 16u], inp[b + 17u], inp[b + 18u]);
  let u = vec3f(inp[b + 19u], inp[b + 20u], inp[b + 21u]);
  let e = ptBsdfEval(p, wo, wi);
  let s = ptBsdfSample(p, wo, u);
  let o = i * ${OUT_STRIDE}u;
  outp[o] = e.f.x; outp[o + 1u] = e.f.y; outp[o + 2u] = e.f.z; outp[o + 3u] = e.pdf;
  outp[o + 4u] = s.wi.x; outp[o + 5u] = s.wi.y; outp[o + 6u] = s.wi.z;
  outp[o + 7u] = s.f.x; outp[o + 8u] = s.f.y; outp[o + 9u] = s.f.z;
  outp[o + 10u] = s.pdf; outp[o + 11u] = f32(s.flags); outp[o + 12u] = s.etap;
}
`;
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const f32 = Math.fround;
const GOLD_ETA: PtVec3 = [0.143, 0.375, 1.442];
const GOLD_K: PtVec3 = [3.983, 2.386, 1.603];
const ROUGH_ALPHA = [0, 0.05, 0.1, 0.25, 0.5, 1].map((r) => r * r);

interface Case {
  p: PtBsdfParams;
  wo: PtVec3;
  wi: PtVec3;
  u: PtVec3;
}

function unit(rand: () => number, upperOnly: boolean): PtVec3 {
  const z0 = 2 * rand() - 1;
  const z = upperOnly ? Math.abs(z0) : z0;
  const s = Math.sqrt(Math.max(0, 1 - z * z));
  const phi = 2 * Math.PI * rand();
  const v: PtVec3 = [f32(s * Math.cos(phi)), f32(s * Math.sin(phi)), f32(z)];
  const l = Math.hypot(v[0], v[1], v[2]);
  return [f32(v[0] / l), f32(v[1] / l), f32(v[2] / l)];
}

function makeCases(n: number, seed: number, diffTrans = false, diffRough = false): Case[] {
  const rand = rng(seed);
  const cases: Case[] = [];
  for (let i = 0; i < n; i++) {
    const kind = (diffTrans ? [PT_BSDF_DIFFUSE, PT_BSDF_DIFFTRANS, PT_BSDF_DIFFTRANS, PT_BSDF_DIFFTRANS, PT_BSDF_DIELECTRIC, PT_BSDF_BLACK] : [PT_BSDF_DIFFUSE, PT_BSDF_CONDUCTOR, PT_BSDF_CONDUCTOR, PT_BSDF_DIELECTRIC, PT_BSDF_DIELECTRIC, PT_BSDF_BLACK])[Math.floor(rand() * 6)] as number;
    const a = ROUGH_ALPHA[Math.floor(rand() * ROUGH_ALPHA.length)] as number;
    const aniso = rand() < 0.2;
    const alpha: [number, number] = aniso ? [f32(a), f32(Math.max(0.05, a * (0.3 + rand())))] : [f32(a), f32(a)];
    // S12 (V840): a Lambert with alpha.x > 0 is the EON rough diffuse in the TS twin, but WGSL compiles it only with `diffRough`.
    // Without the option the diffuse cases are plain Lambert (alpha 0); the random stream is unchanged.
    if (kind === PT_BSDF_DIFFUSE && !diffRough) {
      alpha[0] = 0;
      alpha[1] = 0;
    }
    const p: PtBsdfParams = {
      kind,
      reflectance: [f32(rand()), f32(rand()), f32(rand())],
      eta: kind === PT_BSDF_CONDUCTOR ? GOLD_ETA.map(f32) as unknown as PtVec3 : kind === PT_BSDF_DIFFTRANS ? [f32(rand()), f32(rand()), f32(rand())] : [0, 0, 0],
      k: kind === PT_BSDF_CONDUCTOR ? GOLD_K.map(f32) as unknown as PtVec3 : [0, 0, 0],
      alpha,
      ior: f32(rand() < 0.5 ? 1.5 : 1.33),
    };
    // Dielectric: both sides; others: upper hemisphere (Lambert and the conductor also accept the lower one, test some).
    const wo = unit(rand, kind !== PT_BSDF_DIELECTRIC && kind !== PT_BSDF_DIFFTRANS && rand() < 0.9);
    // Half of the eval directions are far from the lobes (uniform), keep that; the sampled direction is checked in the sample path.
    const wi = unit(rand, false);
    cases.push({ p, wo, wi, u: [f32(rand()), f32(rand()), f32(rand())] });
  }
  return cases;
}

function pack(cases: Case[]): Float32Array<ArrayBuffer> {
  const data = new Float32Array(new ArrayBuffer(cases.length * IN_STRIDE * 4));
  cases.forEach((c, i) => {
    data.set([c.p.kind, c.p.ior, c.p.alpha[0], c.p.alpha[1], ...c.p.reflectance, ...c.p.eta, ...c.p.k, ...c.wo, ...c.wi, ...c.u], i * IN_STRIDE);
  });
  return data;
}

interface Stats {
  evalCompared: number;
  evalBad: number;
  evalMaxRel: number;
  sampleCompared: number;
  sampleBad: number;
  sampleMaxRel: number;
  flagMismatch: number;
  nonFinite: number;
  failedSamples: number;
  basisSkips: number;
  firstBad: string[];
  /** sampled values off by more than tol, with the case they belong to (classified after the run) */
  sampleMismatches: SampleMismatch[];
}

interface SampleMismatch {
  index: number;
  what: string;
  rel: number;
  /** u lands on the rim of the VNDF disk (standard: u0 >= RIM_U) / cap (u1 >= RIM_U), where pz -> 0 amplifies GPU sin / cos error */
  rim: boolean;
  text: string;
}

/** Rim of the sampler's disk: r = sqrt(u0) >= 0.99. There pz^2 = 1 - px^2 - py^2 is ~1e-2 and an absolute sin / cos error of the GPU is amplified ~100x. */
const RIM_U = 0.98;

function rel(a: number, b: number, abs: number): number {
  return Math.abs(a - b) / (Math.max(Math.abs(a), Math.abs(b)) + abs / 1);
}

function compare(cases: Case[], out: Float32Array, options: PtBsdfOptions, tol: number): Stats {
  const st: Stats = { evalCompared: 0, evalBad: 0, evalMaxRel: 0, sampleCompared: 0, sampleBad: 0, sampleMaxRel: 0, flagMismatch: 0, nonFinite: 0, failedSamples: 0, basisSkips: 0, firstBad: [], sampleMismatches: [] };
  const note = (m: string) => {
    if (st.firstBad.length < 8) st.firstBad.push(m);
  };
  cases.forEach((c, i) => {
    const o = i * OUT_STRIDE;
    const g = Array.from(out.subarray(o, o + OUT_STRIDE));
    if (g.some((x) => !Number.isFinite(x))) {
      st.nonFinite++;
      note(`case ${i} kind ${c.p.kind} non-finite output`);
      return;
    }
    const e = ptBsdfEval(c.p, c.wo, c.wi, options);
    // eval: f (3) and pdf
    for (const [gv, cv, what] of [
      [g[0], e.f[0], 'f.r'],
      [g[1], e.f[1], 'f.g'],
      [g[2], e.f[2], 'f.b'],
      [g[3], e.pdf, 'pdf'],
    ] as [number, number, string][]) {
      st.evalCompared++;
      const r = rel(gv, cv, 1e-3);
      if (r > st.evalMaxRel) st.evalMaxRel = r;
      if (r > tol) {
        st.evalBad++;
        note(`eval ${what} case ${i} kind ${c.p.kind} alpha ${c.p.alpha} wo ${c.wo} wi ${c.wi}: gpu ${gv} cpu ${cv}`);
      }
    }
    const s = ptBsdfSample(c.p, c.wo, c.u, options);
    const gflags = g[11] as number;
    if (gflags === 0) st.failedSamples++;
    if (gflags !== s.flags) {
      st.flagMismatch++;
      return;
    }
    if (s.flags === 0) return;
    // The standard VNDF sampler (pbrt) picks its tangent t1 by `wh.z < 0.99999`: next to that threshold a 1 ulp-scale
    // difference in the GPU's normalize() flips the basis, which is a different (equally valid) u -> wi mapping.
    if (options.vndf !== 'cap' && c.p.kind !== PT_BSDF_DIFFUSE && c.p.kind !== PT_BSDF_DIFFTRANS) {
      const wx = c.p.alpha[0] * c.wo[0];
      const wy = c.p.alpha[1] * c.wo[1];
      const whz = Math.abs(c.wo[2]) / Math.hypot(wx, wy, c.wo[2]);
      if (Math.abs(whz - 0.99999) < 4e-6) {
        st.basisSkips++;
        return;
      }
    }
    const pairs: [number, number, string][] = [
      [g[4] as number, s.wi[0], 'wi.x'],
      [g[5] as number, s.wi[1], 'wi.y'],
      [g[6] as number, s.wi[2], 'wi.z'],
      [g[7] as number, s.f[0], 'f.r'],
      [g[8] as number, s.f[1], 'f.g'],
      [g[9] as number, s.f[2], 'f.b'],
      [g[10] as number, s.pdf, 'pdf'],
      [g[12] as number, s.etap, 'etap'],
    ];
    for (const [gv, cv, what] of pairs) {
      st.sampleCompared++;
      const isDir = what.startsWith('wi');
      const r = isDir ? Math.abs(gv - cv) / 1e-3 * tol : rel(gv, cv, 1e-3);
      if (r > st.sampleMaxRel) st.sampleMaxRel = r;
      if (r > tol) {
        st.sampleBad++;
        const text = `sample ${what} case ${i} kind ${c.p.kind} alpha ${c.p.alpha} ior ${c.p.ior} wo ${c.wo} u ${c.u} flags ${s.flags}: gpu ${gv} cpu ${cv} (rel ${r.toPrecision(3)})`;
        const rim = c.p.kind !== PT_BSDF_DIFFUSE && c.p.kind !== PT_BSDF_DIFFTRANS && (options.vndf === 'cap' ? c.u[2] : c.u[1]) >= RIM_U;
        st.sampleMismatches.push({ index: i, what, rel: r, rim, text });
      }
    }
  });
  return st;
}

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

try {
  const args = getArgs();
  const count = numberArg(args, 'cases', 3000);
  const tol = numberArg(args, 'tol', 5e-3);
  const check = args.check ?? 'values';
  if (check !== 'values' && check !== 'chi2') throw new Error(`check=${check}: expected values or chi2`);
  const chi2N = numberArg(args, 'chi2n', 1 << 21);
  const chi2Seed = numberArg(args, 'chi2seed', 0x5eed31);
  const pMin = numberArg(args, 'pmin', 1e-3);
  const rimRelMax = numberArg(args, 'rimrel', 0.05);
  const rimLimit = numberArg(args, 'rimlimit', 1e-3);

  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const device = await adapter.requestDevice();
  deviceErrors = watchDevice(device);

  const configs: { name: string; options: PtBsdfOptions }[] = [
    { name: 'standard-radiance', options: { vndf: 'standard', transport: 'radiance' } },
    { name: 'cap-radiance', options: { vndf: 'cap', transport: 'radiance' } },
    { name: 'standard-importance', options: { vndf: 'standard', transport: 'importance' } },
    { name: 'standard-turquin', options: { vndf: 'standard', transport: 'radiance', msCompensation: 'turquin' } },
    // P2.29: the diffuse-transmission lobe (kind 6) is compiled only with the option; its cases mix it with Lambert, a dielectric and black.
    { name: 'difftrans', options: { vndf: 'standard', transport: 'radiance', diffTrans: true } },
    // S12 (V840): the EON rough diffuse (a Lambert with alpha.x > 0) is compiled only with `diffRough`.
    { name: 'diffrough', options: { vndf: 'standard', transport: 'radiance', diffRough: true } },
  ];
  const metrics: Record<string, number> = {};
  const problems: string[] = [];
  const problemsRim: string[] = [];
  let seed = 20261114;
  const pipelines = new Map<string, GPUComputePipeline>();
  const notes: Record<string, unknown> = { kind: 'correctness only, no timing' };
  const chi2Rows: Chi2Result[] = [];
  const chi2Settings: Chi2Settings = { n: chi2N, seed: chi2Seed };
  const chi2Metrics = (r: Chi2Result) => {
    const k = `chi2_${r.name.replace(/[^A-Za-z0-9]+/g, '_')}`;
    metrics[`${k}_gpu_chi2_dof`] = r.gpu.stat / r.gpu.dof;
    metrics[`${k}_gpu_p`] = r.gpu.p;
    if (r.cpu) {
      metrics[`${k}_cpu_chi2_dof`] = r.cpu.stat / r.cpu.dof;
      metrics[`${k}_cpu_p`] = r.cpu.p;
    }
    metrics[`${k}_dof`] = r.gpu.dof;
    metrics[`${k}_albedo_z`] = r.albedoZ;
    metrics[`${k}_gpu_mean_g`] = r.gpu.mean[1];
    metrics[`${k}_albedo_g`] = r.albedo[1];
    metrics[`${k}_pdf_twin_p99`] = r.pdfTwin[1];
    metrics[`${k}_pdf_self_p99`] = r.pdfSelf[1];
    chi2Rows.push(r);
  };
  // The GPU must match the TS pdf (p >= pmin), or at least be no worse than the TS twin's own sampler in the same bins: pbrt-v4's standard VNDF
  // sampler uses t1 = (1, 0, 0) for wh.z >= 0.99999 although wh is not exactly +z there (a non-orthogonal frame), a real but tiny distribution
  // error that the CPU twin shares (chi2/dof 1.21-1.23 at 16M samples for wh.z = 0.999995, p ~1e-9; 1.00 at wh.z = 0.9999).
  const chi2Ok = (r: Chi2Result) => r.albedoZ < 4 && (r.gpu.p >= pMin || (r.cpu !== null && r.gpu.stat / r.gpu.dof <= r.cpu.stat / r.cpu.dof + 4 * Math.sqrt(2 / r.gpu.dof)));
  const configCases = new Map<string, Case[]>();

  for (const config of configs) {
    const cases = makeCases(count, seed++, config.options.diffTrans === true, config.options.diffRough === true);
    configCases.set(config.name, cases);
    if (check === 'chi2') continue;
    const input = pack(cases);
    const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(inBuf, 0, input);
    const outBytes = count * OUT_STRIDE * 4;
    const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    const module = device.createShaderModule({ code: shaderSource(config.options) });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) throw new Error(`WGSL (${config.name}) failed to compile:\n${errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readback, 0, outBytes);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const st = compare(cases, out, config.options, tol);
    const key = config.name.replace('-', '_');
    metrics[`${key}_eval_max_rel`] = st.evalMaxRel;
    metrics[`${key}_eval_bad`] = st.evalBad;
    metrics[`${key}_sample_max_rel`] = st.sampleMaxRel;
    metrics[`${key}_sample_bad`] = st.sampleBad;
    metrics[`${key}_flag_mismatch`] = st.flagMismatch;
    metrics[`${key}_failed_samples`] = st.failedSamples;
    metrics[`${key}_basis_skips`] = st.basisSkips;
    if (st.nonFinite > 0) problems.push(`${config.name}: ${st.nonFinite} non-finite outputs`);
    if (st.evalBad > 0) problems.push(`${config.name}: ${st.evalBad}/${st.evalCompared} eval values off by more than ${tol}`);
    // #31 finding 2: a sampled value off by more than tol is accepted ONLY as rim precision: u on the rim of the sampler's disk
    // (where GPU sin / cos error is amplified), a bounded error, and the case's own lobe passes the GPU distribution test (chi-square
    // over lobe-centred bins against the TS twin's pdf, and E[f cos / pdf] = albedo). Counted and listed, never hidden.
    let rimOk = 0;
    const unexplained: SampleMismatch[] = [];
    const tested = new Map<number, Chi2Result>();
    for (const m of st.sampleMismatches) {
      if (!m.rim || m.rel > rimRelMax) {
        unexplained.push(m);
        continue;
      }
      let r = tested.get(m.index);
      if (!r) {
        const c = cases[m.index] as Case;
        r = await gpuChi2(device, { name: `${config.name}-case${m.index}`, p: c.p, wo: c.wo, options: config.options }, chi2Settings, pipelines);
        tested.set(m.index, r);
        chi2Metrics(r);
      }
      if (chi2Ok(r)) {
        rimOk++;
        problemsRim.push(`${m.text}; lobe chi2/dof ${(r.gpu.stat / r.gpu.dof).toFixed(3)} p ${r.gpu.p.toPrecision(3)}, albedo z ${r.albedoZ.toFixed(2)}`);
      } else unexplained.push(m);
    }
    metrics[`${key}_sample_rim_precision`] = rimOk;
    if (rimOk > Math.max(1, st.sampleCompared * rimLimit)) problems.push(`${config.name}: ${rimOk} rim-precision values (limit ${Math.max(1, st.sampleCompared * rimLimit)})`);
    if (unexplained.length > 0) {
      problems.push(`${config.name}: ${unexplained.length}/${st.sampleCompared} sample values off by more than ${tol}${rimOk > 0 ? ` (plus ${rimOk} classified rim precision)` : ''}`);
      for (const m of unexplained.slice(0, 8)) problems.push(`  ${m.text}${tested.has(m.index) ? ` [lobe distribution FAILED: chi2/dof ${((tested.get(m.index) as Chi2Result).gpu.stat / (tested.get(m.index) as Chi2Result).gpu.dof).toFixed(3)} p ${(tested.get(m.index) as Chi2Result).gpu.p.toPrecision(3)} albedo z ${(tested.get(m.index) as Chi2Result).albedoZ.toFixed(2)}]` : ''}`);
    }
    if (st.flagMismatch > count * 0.005) problems.push(`${config.name}: ${st.flagMismatch} flag mismatches (limit ${count * 0.005})`);
    for (const m of st.firstBad) problems.push(`  ${m}`);
  }

  if (check === 'chi2') {
    const probe = await trigProbe(device, 1 << 20);
    metrics.trig_sin_max_abs = probe.sinMaxAbs;
    metrics.trig_cos_max_abs = probe.cosMaxAbs;
    metrics.trig_sincos_p99_abs = probe.sinP99;
    metrics.trig_sqrt_max_rel = probe.sqrtMaxRel;
    notes.trig = probe;
    const std = configCases.get('standard-radiance') as Case[];
    const lobes: Chi2Lobe[] = defaultChi2Lobes();
    // The two cases of the Intel UHD mismatches (W17, #31 finding 2) at the default seed and case count.
    for (const i of [2676, 2979]) {
      const c = std[i];
      if (c) lobes.push({ name: `standard-radiance-case${i}`, p: c.p, wo: c.wo, options: configs[0]?.options as PtBsdfOptions });
    }
    for (const lobe of lobes) {
      const r = await gpuChi2(device, lobe, chi2Settings, pipelines);
      chi2Metrics(r);
      const negative = lobe.pdfParams !== undefined;
      if (negative ? r.gpu.p > 1e-6 : !chi2Ok(r)) problems.push(`${r.name}: ${negative ? 'negative control NOT rejected' : 'distribution test failed'}: chi2/dof ${(r.gpu.stat / r.gpu.dof).toFixed(3)} (dof ${r.gpu.dof}) p ${r.gpu.p.toPrecision(3)}, albedo z ${r.albedoZ.toFixed(2)}`);
    }
  }
  notes.chi2 = chi2Rows.map((r) => ({
    lobe: r.name,
    n: r.n,
    dof: r.gpu.dof,
    gpu: `chi2/dof ${(r.gpu.stat / r.gpu.dof).toFixed(3)} p ${r.gpu.p.toPrecision(3)} maxZ ${r.gpu.maxZ.toFixed(2)} fail ${r.gpu.failures}`,
    cpu: r.cpu ? `chi2/dof ${(r.cpu.stat / r.cpu.dof).toFixed(3)} p ${r.cpu.p.toPrecision(3)} maxZ ${r.cpu.maxZ.toFixed(2)} fail ${r.cpu.failures}` : 'n/a',
    expectedFailures: Number(r.expectedFailures.toFixed(1)),
    albedo: r.albedo.map((x) => Number(x.toPrecision(6))),
    gpuMean: r.gpu.mean.map((x) => Number(x.toPrecision(6))),
    gpuSe: r.gpu.se.map((x) => Number(x.toPrecision(3))),
    cpuMean: r.cpu ? r.cpu.mean.map((x) => Number(x.toPrecision(6))) : null,
    albedoZ: Number(r.albedoZ.toFixed(2)),
    pdfSelf: r.pdfSelf.map((x) => Number(x.toPrecision(3))),
    pdfTwin: r.pdfTwin.map((x) => Number(x.toPrecision(3))),
  }));
  if (problemsRim.length > 0) notes.rimPrecision = problemsRim;
  for (const row of notes.chi2 as unknown[]) console.log(`chi2 ${JSON.stringify(row)}`);
  for (const m of problemsRim) console.log(`rim precision: ${m}`);

  await drainDevice(device);
  if (problems.length > 0) throw new Error(`GPU BSDF differs from the TS twin:\n${problems.join('\n')}`);
  reportResult(
    { renderer: 'bsdf-check', config: { cases: count, tol, check, chi2N, configs: configs.map((c) => c.name) }, metrics, valid: true, notes },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
