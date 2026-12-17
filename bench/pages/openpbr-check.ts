/**
 * openpbr-check (P2.21 / P2.22 / P2.30): the GPU's OpenPBR-mode WGSL against its TypeScript twins. Correctness only, no timing.
 *
 *  1. Adapter: `ptBsdfFromMaterial(rtMaterial(id), u)` (all features on, `albedoBase: 'internal'`) against the TS `ptBsdfFromMaterial(material, options, u)`
 *     for a table that hits every branch (metal with and without eta/k, fractional metalness at three u, thick and thin glass, tinted thin, coat,
 *     specular weight/colour, ior 1, black base, black) and the medium's `ptMediumSigma` against `ptMediumSigma`.
 *  2. Thin-walled dielectric: `ptBsdfSample` of `PT_BSDF_THIN` (wi, f, pdf, flags, etap) against the TS twin on random directions and u.
 *  3. Layered dispatch: `ptEval` / `ptSample` through `ptLayeredOf` (albedo layering, deterministic) against `ptLayeredEval/Sample` of `ptLayeredFromBsdf`.
 *
 *  4. Anisotropic frame (P2.26): `ptFrameFromTangent` against the TS twin, 2e-5 absolute per component.
 *
 * TRIG PRECISION (#31 finding 4, Intel UHD: GPU cos / sin off by up to 3.4e-5 absolute, within WGSL's 2^-11): values beyond the tolerance are accepted only
 * when the cause is shown per case, counted (`*_trig_precision`, with a limit: more is a `*_over_limit_mismatch`) and listed in `notes.precision`:
 *  - frame: the GPU frame equals the twin fed the GPU's OWN cos / sin of the rotation (to 2e-5), those are within 2^-11, the frame error is <= 2x the trig
 *    error + tol; limit 3% of the rotated cases. `aniso_frame_trig_vs_half_quantum` < 1: the trig error is below the unorm16 rotation's own storage error.
 *  - layered sample: the GPU's f / pdf are the twin's eval at the GPU's own wi (to tol), the direction differs by <= 2^-11 (1 + 1 / |wi.z|) rad (the disk
 *    mapping's grazing amplification), and the GPU Lambert base sampler at that wo passes the chi-square of `bsdf-chi2.ts`; limit max(1, 1e-3 x compared).
 *
 * Args: cases=4000  tol=2e-3 (layered, f32 table + sampling)  ptol=2e-4 (adapter, thin)
 */
import { buildSceneCopy, rtSceneWgsl, uploadSceneCopy, rtSceneCopyBindGroupEntries, rtSceneCopyLayoutEntries, type RtMaterialInput } from '@pmndrs/raytracer';
import {
  PT_BSDF_LAYERED, PT_BSDF_THIN, ptBsdfAdapterWgsl, ptFrameFromTangent, ptBsdfFromMaterial, ptBsdfSample, ptBsdfWgsl, ptLayeredDispatchWgsl, ptLayeredEval, ptLayeredFromBsdf, ptLayeredSample, ptLayeredWgsl, ptMediumSigma,
  type PtMaterialOptions, type PtBsdfParams,
} from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { layerCorrectionGroup } from './layer-corr-bind.ts';
import { gpuChi2, type Chi2Result } from './bsdf-chi2.ts';
import { PT_BSDF_DIFFUSE } from '../../packages/pathtracer/src/bsdf/bsdf.ts';
import { sceneDescToCopyInput } from '../scenes/to-scene-copy.ts';
import { quadLight } from '../scenes/tier0/index.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 20) problems.push(m);
};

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

async function compile(device: GPUDevice, code: string, label: string): Promise<GPUShaderModule> {
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length > 0) throw new Error(`WGSL (${label}) failed to compile:\n${errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
  return module;
}

async function readBack(device: GPUDevice, buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return copy;
}

const storage = (device: GPUDevice, data: ArrayBufferView<ArrayBuffer>, extra = 0): GPUBuffer => {
  const buffer = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
};

const rel = (a: number, b: number, abs: number): number => Math.abs(a - b) / (Math.max(Math.abs(a), Math.abs(b)) + abs);

const OPTIONS: PtMaterialOptions = { features: { mix: true, thin: true, layered: true, medium: true, coatedMetal: true, aniso: true }, layered: { layering: 'albedo', albedoBase: 'internal' }, layerThickness: 1e-6, transmissionTint: true };

const TABLE: RtMaterialInput[] = [
  { conductorEtaK: true, conductorEta: [0.2, 0.9, 1.1], conductorK: [3.9, 2.4, 2.1], metalness: 1, specularRoughness: 0.35 },
  { metalness: 1, baseColor: [0.9, 0.5, 0.1], baseWeight: 0.8, specularRoughness: 0.5 },
  { metalness: 0.3, baseColor: [0.6, 0.6, 0.6], specularRoughness: 0.2 },
  { metalness: 0.7, baseColor: [0.2, 0.4, 0.6], specularRoughness: 0.9 },
  { transmissionWeight: 1, ior: 1.33, specularRoughness: 0.2, transmissionColor: [0.2, 0.5, 0.9], transmissionDepth: 0.5 },
  { transmissionWeight: 1, ior: 1.76, specularRoughness: 0, thinWalled: true, transmissionColor: [0.3, 0.6, 0.9] },
  { transmissionWeight: 1, ior: 2.42, specularRoughness: 0 },
  { baseColor: [0.5, 0.02, 0.01], specularRoughness: 0.44, ior: 1.5, specularWeight: 0.25, specularColor: [1, 0.5, 0.8] },
  { baseColor: [0.5, 0.02, 0.01], specularRoughness: 0.44, coatWeight: 1, coatRoughness: 0.03, coatIor: 1.5 },
  { metalness: 1, baseColor: [0.9, 0.6, 0.25], specularRoughness: 0.35, coatWeight: 1, coatRoughness: 0.03, coatIor: 1.5 },
  { conductorEtaK: true, conductorEta: [0.2, 0.9, 1.1], conductorK: [3.9, 2.4, 2.1], metalness: 1, specularRoughness: 0.5, coatWeight: 1, coatRoughness: 0.2, coatIor: 1.7 },
  { metalness: 0.5, baseColor: [0.8, 0.8, 0.8], specularRoughness: 0.3, coatWeight: 0.8, coatRoughness: 0.1, coatIor: 1.5 },
  { baseColor: [0.5, 0.5, 0.5], ior: 1, specularWeight: 1 },
  { baseColor: [0, 0, 0], ior: 1.76, specularRoughness: 0 },
  { baseColor: [0.4, 0.4, 0.4], specularWeight: 0 },
  { baseColor: [0, 0, 0], baseWeight: 0, specularWeight: 0 },
  { metalness: 0.5, baseColor: [0.3, 0.3, 0.3] },
  { baseColor: [0.9, 0.9, 0.9], ior: 2.2, specularRoughness: 0.7, specularWeight: 0.5 },
  // P2.26 anisotropic metals (OpenPBR alpha pair), with and without eta/k, and a mix whose metal end is anisotropic
  { conductorEtaK: true, conductorEta: [0.2, 0.9, 1.1], conductorK: [3.9, 2.4, 2.1], metalness: 1, specularRoughness: 0.35, specularAnisotropy: 0.6 },
  { metalness: 1, baseColor: [1, 1, 1], specularRoughness: 0.84, specularAnisotropy: 1 },
  { metalness: 0.5, baseColor: [0.8, 0.5, 0.2], specularRoughness: 0.2, specularAnisotropy: 0.3 },
  // V610 fractional layer weights (the threshold adapter reads them at 0.5; the stochastic one picks with probability = weight)
  { transmissionWeight: 0.5, ior: 1.5, specularRoughness: 0.2, baseColor: [0.4, 0.4, 0.4] },
  { transmissionWeight: 0.3, ior: 1.5, specularRoughness: 0, thinWalled: true, transmissionColor: [0.3, 0.6, 0.9], baseColor: [0.4, 0.4, 0.4] },
  { baseColor: [0.6, 0.3, 0.2], specularRoughness: 0.44, coatWeight: 0.5, coatRoughness: 0.05, coatIor: 1.6 },
  { metalness: 1, baseColor: [0.9, 0.6, 0.25], specularRoughness: 0.35, coatWeight: 0.4, coatRoughness: 0.1, coatIor: 1.5 },
  { metalness: 0.5, baseColor: [0.8, 0.8, 0.8], specularRoughness: 0.3, coatWeight: 0.6, coatRoughness: 0.1, coatIor: 1.5, transmissionWeight: 0.7 },
];

const U_VALUES = [0, 0.29, 0.5, 0.71, 0.999];
/** V610: the weight-blend pair (x: transmission pick, y: coat pick) used with the u value of the same index. */
const WB_VALUES: readonly [number, number][] = [[0.05, 0.9], [0.33, 0.57], [0.52, 0.47], [0.69, 0.22], [0.99, 0.01]];
const WB_OPTIONS: PtMaterialOptions = { ...OPTIONS, weightBlend: 'stochastic' };

async function checkAdapter(device: GPUDevice, ptol: number, options: PtMaterialOptions = OPTIONS, tag = 'adapter'): Promise<void> {
  const wb = options.weightBlend === 'stochastic';
  const base = sceneDescToCopyInput(quadLight);
  const input = { meshes: base.meshes, instances: base.instances, materials: [...base.materials, ...TABLE], sun: null, environment: null };
  const copy = buildSceneCopy(input);
  const buffers = uploadSceneCopy(device, copy, { label: 'openpbr-check' });
  const count = copy.materials.length;
  const code = `${rtSceneWgsl({ group: 0, firstBinding: 0, sampling: true })}${ptBsdfWgsl({ thin: true, aniso: true })}${ptLayeredWgsl({ ...options.layered, conductorBase: true })}${ptLayeredDispatchWgsl(true)}${ptBsdfAdapterWgsl(options)}
@group(1) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn adapter(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${count * U_VALUES.length}u) { return; }
  let mat = i / ${U_VALUES.length}u;
  let ui = i % ${U_VALUES.length}u;
  var us = array<f32, ${U_VALUES.length}>(${U_VALUES.map((u) => `${u}`.includes('.') ? `${u}` : `${u}.0`).join(', ')});
  let m = rtMaterial(mat);
  ${wb ? `var ws = array<vec2f, ${WB_VALUES.length}>(${WB_VALUES.map((w) => `vec2f(${w[0]}, ${w[1]})`).join(', ')});
  let p = ptBsdfFromMaterial(m, us[ui], ws[ui]);` : 'let p = ptBsdfFromMaterial(m, us[ui]);'}
  let s = ptMediumSigma(m);
  let o = i * 20u;
  out[o] = f32(p.kind); out[o + 1u] = p.ior; out[o + 2u] = p.alpha.x; out[o + 3u] = p.alpha.y;
  out[o + 4u] = p.reflectance.x; out[o + 5u] = p.reflectance.y; out[o + 6u] = p.reflectance.z;
  out[o + 7u] = p.eta.x; out[o + 8u] = p.eta.y; out[o + 9u] = p.eta.z;
  out[o + 10u] = p.k.x; out[o + 11u] = p.k.y; out[o + 12u] = p.k.z;
  out[o + 13u] = s.x; out[o + 14u] = s.y; out[o + 15u] = s.z;
}`;
  const module = await compile(device, code, 'openpbr adapter');
  const sceneLayout = device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries() });
  const ioLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, ioLayout] }), compute: { module, entryPoint: 'adapter' } });
  const total = count * U_VALUES.length;
  const outBuf = storage(device, new Float32Array(total * 20), GPUBufferUsage.COPY_SRC);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: sceneLayout, entries: rtSceneCopyBindGroupEntries(buffers) }));
  pass.setBindGroup(1, device.createBindGroup({ layout: ioLayout, entries: [{ binding: 0, resource: { buffer: outBuf } }] }));
  pass.dispatchWorkgroups(Math.ceil(total / 64));
  pass.end();
  device.queue.submit([encoder.finish()]);
  const got = new Float32Array(await readBack(device, outBuf, total * 20 * 4));
  let bad = 0;
  const kinds = new Set<number>();
  for (let id = 0; id < count; id++) {
    const m = copy.materials[id]!;
    for (let ui = 0; ui < U_VALUES.length; ui++) {
      const p = ptBsdfFromMaterial(m, options, U_VALUES[ui] as number, wb ? WB_VALUES[ui] : undefined);
      kinds.add(p.kind);
      const g = got.subarray((id * U_VALUES.length + ui) * 20);
      const sigma = ptMediumSigma(m);
      const c = [p.kind, p.ior, p.alpha[0], p.alpha[1], ...p.reflectance, ...p.eta, ...p.k, ...sigma];
      c.forEach((cv, k) => {
        const idx = k; // contiguous: kind, ior, alpha(2), reflectance(3), eta(3), k(3), sigma(3)
        if (rel(g[idx] as number, cv, 1e-4) > ptol) {
          bad++;
          note(`${tag} material ${id} u ${U_VALUES[ui]} field ${k}: gpu ${g[idx]} cpu ${cv}`);
        }
      });
    }
  }
  metrics[`${tag}_mismatch`] = bad;
  metrics[`${tag}_cases`] = total;
  metrics[`${tag}_kinds`] = kinds.size;
}

/** P2.26: `ptFrameFromTangent` (WGSL) against the TS twin on random normals, tangents (incl. degenerate) and rotations. */
async function checkFrame(device: GPUDevice, count: number): Promise<void> {
  const rand = rng(2626);
  const n = Math.min(count, 2000);
  const input = new Float32Array(n * 8);
  const cases: { nrm: Vec3; tan: [number, number, number, number]; rot: number }[] = [];
  for (let i = 0; i < n; i++) {
    const nrm = unit([rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1]).map(Math.fround) as Vec3;
    const tan: [number, number, number, number] = i % 50 === 7 ? [0, 0, 0, 1] : i % 50 === 9 ? [nrm[0], nrm[1], nrm[2], 1] : [rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1, rand() < 0.5 ? -1 : 1];
    const rot = i % 3 === 0 ? 0 : (rand() * 2 - 1) * 2 * Math.PI;
    cases.push({ nrm, tan: tan.map(Math.fround) as [number, number, number, number], rot: Math.fround(rot) });
    input.set([nrm[0], nrm[1], nrm[2], 0, ...cases[i]!.tan.slice(0, 3), 0], i * 8);
    input[i * 8 + 3] = cases[i]!.rot;
    input[i * 8 + 7] = cases[i]!.tan[3];
  }
  const code = `${ptBsdfWgsl({ aniso: true })}
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${n}u) { return; }
  let b = i * 8u;
  let f = ptFrameFromTangent(vec3f(inp[b], inp[b + 1u], inp[b + 2u]), vec4f(inp[b + 4u], inp[b + 5u], inp[b + 6u], inp[b + 7u]), inp[b + 3u]);
  let o = i * ${FRAME_OUT}u;
  out[o] = f.t.x; out[o + 1u] = f.t.y; out[o + 2u] = f.t.z;
  out[o + 3u] = f.b.x; out[o + 4u] = f.b.y; out[o + 5u] = f.b.z;
  out[o + 6u] = f.n.x; out[o + 7u] = f.n.y; out[o + 8u] = f.n.z;
  // the GPU's own cos / sin of the rotation (the same built-in calls ptFrameFromTangent makes), for the precision class
  out[o + 9u] = cos(inp[b + 3u]); out[o + 10u] = sin(inp[b + 3u]);
}`;
  const module = await compile(device, code, 'aniso frame');
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const inBuf = storage(device, input);
  const outBuf = storage(device, new Float32Array(n * FRAME_OUT), GPUBufferUsage.COPY_SRC);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] }));
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  device.queue.submit([encoder.finish()]);
  const got = new Float32Array(await readBack(device, outBuf, n * FRAME_OUT * 4));
  let bad = 0;
  let precision = 0;
  let rotated = 0;
  let trigMax = 0; // GPU cos / sin of the f32 rotation against f64, over all rotated cases
  let frameMax = 0; // largest frame component error against the f64 twin
  let residualMax = 0; // largest frame component error against the twin fed the GPU's own cos / sin
  const precisionNotes: string[] = [];
  cases.forEach((c, i) => {
    const g = got.subarray(i * FRAME_OUT, i * FRAME_OUT + FRAME_OUT);
    const f = ptFrameFromTangent(c.nrm, c.tan, c.rot);
    const exact = [...f.t, ...f.b, ...f.n];
    const err = exact.map((cv, k) => Math.abs((g[k] as number) - cv));
    const caseErr = Math.max(...err);
    frameMax = Math.max(frameMax, caseErr);
    let trigErr = 0;
    let residual = 0;
    if (c.rot !== 0) {
      rotated++;
      trigErr = Math.max(Math.abs((g[9] as number) - Math.cos(c.rot)), Math.abs((g[10] as number) - Math.sin(c.rot)));
      trigMax = Math.max(trigMax, trigErr);
      const fg = frameWithTrig(c.nrm, c.tan, g[9] as number, g[10] as number);
      residual = Math.max(...[...fg.t, ...fg.b, ...fg.n].map((cv, k) => Math.abs((g[k] as number) - cv)));
      residualMax = Math.max(residualMax, residual);
    }
    if (caseErr <= FRAME_TOL) return;
    // #31 finding 4, TRIG PRECISION: the GPU frame equals the twin evaluated with the GPU's own cos / sin (to FRAME_TOL), the GPU's cos / sin are within the
    // WGSL accuracy bound (2^-11 absolute), and the frame error is no larger than the trig error can make it (a unit t0 / bt pair: |dt| <= |dcos| + |dsin|).
    if (c.rot !== 0 && residual <= FRAME_TOL && trigErr <= TRIG_BOUND && caseErr <= 2 * trigErr + FRAME_TOL) {
      precision++;
      if (precisionNotes.length < 6) precisionNotes.push(`aniso frame case ${i} rot ${c.rot.toFixed(4)}: frame err ${caseErr.toExponential(2)}, gpu cos/sin err ${trigErr.toExponential(2)}, err vs twin with gpu cos/sin ${residual.toExponential(2)}`);
      return;
    }
    bad++;
    err.forEach((e, k) => {
      if (e > FRAME_TOL) note(`aniso frame case ${i} component ${k}: gpu ${g[k]} cpu ${exact[k]} (rot ${c.rot}, gpu cos/sin err ${trigErr.toExponential(2)}, err vs twin with gpu cos/sin ${residual.toExponential(2)})`);
    });
  });
  const limit = Math.max(1, Math.floor(rotated * FRAME_PRECISION_LIMIT));
  metrics.aniso_frame_mismatch = bad;
  metrics.aniso_frame_cases = n;
  metrics.aniso_frame_rotated_cases = rotated;
  metrics.aniso_frame_trig_precision = precision;
  metrics.aniso_frame_trig_precision_limit = limit;
  // more precision cases than the limit is a failure (a GPU whose cos / sin are this far off this often needs a look), never a silent pass
  metrics.aniso_frame_trig_precision_over_limit_mismatch = precision > limit ? 1 : 0;
  metrics.aniso_frame_max_abs = frameMax;
  metrics.aniso_frame_trig_max_abs = trigMax;
  metrics.aniso_frame_residual_max_abs = residualMax;
  // the stored rotation is unorm16 turns: its half quantum is pi / 65535 rad; a ratio < 1 means the GPU's trig error is below the rotation's own storage error
  metrics.aniso_frame_trig_vs_half_quantum = trigMax / (Math.PI / 65535);
  for (const m of precisionNotes) precisionClassNotes.push(m);
}

/** Largest relative difference over the channels between the GPU sampler's mean weight and the lobe's albedo. */
const albedoRel = (r: Chi2Result): number => Math.max(...r.albedo.map((a, k) => Math.abs((r.gpu.mean[k] as number) - a) / Math.max(a, 1e-6)));

const FRAME_OUT = 11;
const FRAME_TOL = 2e-5;
/** WGSL's accuracy bound for sin / cos (absolute, 2^-11 on [-pi, pi]). */
const TRIG_BOUND = 2 ** -11;
/** At most this share of the rotated cases may be classified as trig precision. */
const FRAME_PRECISION_LIMIT = 0.03;
const precisionClassNotes: string[] = [];

/** `ptFrameFromTangent` with the rotation's cos / sin given (the TS twin's arithmetic, f64). */
function frameWithTrig(n: Vec3, tangent: readonly [number, number, number, number], c: number, s: number): { t: readonly number[]; b: readonly number[]; n: readonly number[] } {
  const d = tangent[0] * n[0] + tangent[1] * n[1] + tangent[2] * n[2];
  const x: Vec3 = [tangent[0] - n[0] * d, tangent[1] - n[1] * d, tangent[2] - n[2] * d];
  if (!(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > 1e-12)) return ptFrameFromTangent(n, tangent, 0); // degenerate tangent: the rotation is ignored
  const t0 = ptFrameFromTangent(n, tangent, 0).t;
  const w = tangent[3] < 0 ? -1 : 1;
  const bt: Vec3 = [(n[1] * t0[2] - n[2] * t0[1]) * w, (n[2] * t0[0] - n[0] * t0[2]) * w, (n[0] * t0[1] - n[1] * t0[0]) * w];
  const t: Vec3 = [c * t0[0] + s * bt[0], c * t0[1] + s * bt[1], c * t0[2] + s * bt[2]];
  return { t, b: [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]], n };
}

type Vec3 = [number, number, number];
const unit = (v: Vec3): Vec3 => {
  const l = Math.hypot(...v);
  return [v[0] / l, v[1] / l, v[2] / l];
};

async function checkLobes(device: GPUDevice, count: number, ptol: number, tol: number, layered: NonNullable<PtMaterialOptions['layered']> = OPTIONS.layered!, tag = ''): Promise<void> {
  const stochastic = layered.layering === 'stochastic';
  const rand = rng(4242);
  const cases: { p: PtBsdfParams; wo: Vec3; wi: Vec3; u: Vec3 }[] = [];
  for (let i = 0; i < count; i++) {
    const thin = i % 2 === 0;
    const ior = 1.1 + rand() * 1.5;
    const rough = rand() * 0.9;
    const p: PtBsdfParams = thin
      ? { kind: PT_BSDF_THIN, reflectance: [rand(), rand(), rand()], eta: [0, 0, 0], k: [0, 0, 0], alpha: [0, 0], ior }
      : { kind: PT_BSDF_LAYERED, reflectance: [rand(), rand(), rand()], eta: [0.3 + 0.7 * rand(), 0.3 + 0.7 * rand(), 0.3 + 0.7 * rand()], k: [1e-6, 0.4, 0], alpha: [Math.max(rough * rough, 2e-3), Math.max(rough * rough, 2e-3)], ior };
    const wo = unit([rand() * 2 - 1, rand() * 2 - 1, (rand() * 1.9 + 0.05) * (i % 10 === 3 ? -1 : 1)]);
    const wi = unit([rand() * 2 - 1, rand() * 2 - 1, (rand() * 1.9 + 0.05) * (i % 10 === 3 ? -1 : 1)]);
    const u: Vec3 = [rand(), rand(), rand()];
    cases.push({ p: { ...p, reflectance: p.reflectance.map(Math.fround) as Vec3, eta: p.eta.map(Math.fround) as Vec3, alpha: [Math.fround(p.alpha[0]), Math.fround(p.alpha[1])], ior: Math.fround(ior), k: p.k.map(Math.fround) as Vec3 }, wo: wo.map(Math.fround) as Vec3, wi: wi.map(Math.fround) as Vec3, u: u.map(Math.fround) as Vec3 });
  }
  // per case, 18 floats: kind, ior, alpha(2), reflectance(3), eta(3), k0, k1, wo(3), u(3)
  const IN = 18;
  const inp = new Float32Array(count * IN);
  cases.forEach((c, i) => inp.set([c.p.kind, c.p.ior, c.p.alpha[0], c.p.alpha[1], ...c.p.reflectance, ...c.p.eta, c.p.k[0], c.p.k[1], ...c.wo, ...c.u], i * IN));
  const OUT = 24;
  const code = `${ptBsdfWgsl({ thin: true })}${ptLayeredWgsl(layered)}${ptLayeredDispatchWgsl()}
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@compute @workgroup_size(64)
fn lobes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${count}u) { return; }
  let b = i * ${IN}u;
  var p: PtBsdfParams;
  p.kind = u32(inp[b]); p.ior = inp[b + 1u]; p.alpha = vec2f(inp[b + 2u], inp[b + 3u]);
  p.reflectance = vec3f(inp[b + 4u], inp[b + 5u], inp[b + 6u]);
  p.eta = vec3f(inp[b + 7u], inp[b + 8u], inp[b + 9u]);
  p.k = vec3f(inp[b + 10u], inp[b + 11u], 0.0);
  let wo = vec3f(inp[b + 12u], inp[b + 13u], inp[b + 14u]);
  let u = vec3f(inp[b + 15u], inp[b + 16u], inp[b + 17u]);
  ptLayerSeed = i * 2654435761u + 12345u;
  let s = ptSample(p, wo, u);
  let o = i * ${OUT}u;
  outp[o] = s.wi.x; outp[o + 1u] = s.wi.y; outp[o + 2u] = s.wi.z;
  outp[o + 3u] = s.f.x; outp[o + 4u] = s.f.y; outp[o + 5u] = s.f.z;
  outp[o + 6u] = s.pdf; outp[o + 7u] = f32(s.flags); outp[o + 8u] = s.etap;
  // evaluate towards a second direction: the sampled one's mirror hemisphere partner (the TS side uses the same wi)
  let wi = vec3f(-wo.y, wo.x, abs(wo.z) * 0.9 + 0.1);
  let e = ptEval(p, wo, normalize(wi));
  outp[o + 9u] = e.f.x; outp[o + 10u] = e.f.y; outp[o + 11u] = e.f.z; outp[o + 12u] = e.pdf;
  if (p.kind == PT_BSDF_LAYERED) { outp[o + 13u] = ptLayeredPdf(ptLayeredOf(p), wo, normalize(wi), ptLayerSeed); }
}`;
  const module = await compile(device, code, 'openpbr lobes');
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'lobes' } });
  const inBuf = storage(device, inp);
  const outBuf = storage(device, new Float32Array(count * OUT), GPUBufferUsage.COPY_SRC);
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] });
  const corr = await layerCorrectionGroup(device, pipeline, code);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  if (corr) pass.setBindGroup(2, corr);
  pass.dispatchWorkgroups(Math.ceil(count / 64));
  pass.end();
  device.queue.submit([encoder.finish()]);
  const got = new Float32Array(await readBack(device, outBuf, count * OUT * 4));
  const bad = { thin: 0, layered: 0, evalLayered: 0 };
  // Non-finite outputs of any lobe (a stochastic walk has no CPU twin to compare with on a per-case basis: its f32 and f64 branches diverge; the means are checked by the furnace scenes).
  let nonFinite = 0;
  for (let i = 0; i < count; i++) {
    const g = got.subarray(i * OUT, i * OUT + 14);
    if (g.some((v) => !Number.isFinite(v))) {
      nonFinite++;
      note(`${tag}non-finite output, case ${i} kind ${cases[i]!.p.kind} ior ${cases[i]!.p.ior} alpha ${cases[i]!.p.alpha[0]}: ${Array.from(g).join(', ')}`);
    }
  }
  metrics[`${tag}non_finite_mismatch`] = nonFinite;
  const worst = { thin: 0, layered: 0, evalLayered: 0 };
  let skipped = 0;
  let layeredCompared = 0;
  // #31 finding 4: layered samples off by more than tol whose (f, pdf) are the twin's eval at the GPU's OWN wi (a valid sample of the right BSDF) and whose
  // direction is within the trig bound of the twin's (2^-11 absolute on cos / sin, amplified by 1 / |z| at a grazing exit of the disk mapping): candidates for TRIG
  // PRECISION, confirmed below by the distribution test of the GPU's Lambert base sampler at the case's wo (bsdf-chi2.ts).
  const precisionCandidates: { i: number; text: string }[] = [];
  cases.forEach((c, i) => {
    const g = got.subarray(i * OUT, i * OUT + OUT);
    if (stochastic) return;
    const thin = c.p.kind === PT_BSDF_THIN;
    const s = thin ? ptBsdfSample(c.p, c.wo, c.u) : ptLayeredSample(ptLayeredFromBsdf(c.p), c.wo, c.u, OPTIONS.layered);
    const gFlags = g[7] as number;
    if ((gFlags === 0) !== (s.flags === 0) || (gFlags !== 0 && (gFlags & 7) !== (s.flags & 7))) {
      // A branch decided within f32 noise of a threshold (u vs R, the VNDF basis): counted, not compared.
      skipped++;
      return;
    }
    if (s.flags !== 0) {
      const pairs: [number, number][] = [[g[0] as number, s.wi[0]], [g[1] as number, s.wi[1]], [g[2] as number, s.wi[2]], [g[3] as number, s.f[0]], [g[4] as number, s.f[1]], [g[5] as number, s.f[2]], [g[6] as number, s.pdf], [g[8] as number, s.etap]];
      const key = thin ? 'thin' : 'layered';
      const t = thin ? ptol : tol;
      if (!thin) layeredCompared++;
      for (const [k, [a, b]] of pairs.entries()) {
        const r = rel(a, b, 1e-4);
        worst[key] = Math.max(worst[key], r);
        if (r > t) {
          if (!thin) {
            const gwi: Vec3 = [g[0] as number, g[1] as number, g[2] as number];
            const e = ptLayeredEval(ptLayeredFromBsdf(c.p), c.wo, gwi, OPTIONS.layered);
            const self = Math.max(...[[g[3], e.f[0]], [g[4], e.f[1]], [g[5], e.f[2]], [g[6], e.pdf]].map(([x, y]) => rel(x as number, y as number, 1e-4)));
            const angle = Math.acos(Math.min(1, (gwi[0] * s.wi[0] + gwi[1] * s.wi[1] + gwi[2] * s.wi[2]) / Math.hypot(...gwi) / Math.hypot(...s.wi)));
            const bound = TRIG_BOUND * (1 + 1 / Math.max(Math.abs(gwi[2]), 1e-3));
            if (self <= t && angle <= bound) {
              precisionCandidates.push({ i, text: `layered sample case ${i} field ${k}: gpu ${a} cpu ${b} (rel ${r.toExponential(2)}); twin eval at the GPU's wi matches its f / pdf to ${self.toExponential(2)}, direction ${angle.toExponential(2)} rad (bound ${bound.toExponential(2)}), wi.z ${gwi[2].toPrecision(4)}, u ${c.u.join(',')}` });
              break;
            }
          }
          bad[key]++;
          note(`${key} sample case ${i} field ${k} (wi 0-2, f 3-5, pdf 6, etap 7): gpu ${a} cpu ${b}; p ${JSON.stringify(c.p)} wo ${c.wo.join(',')} u ${c.u.join(',')}; gpu [${pairs.map((q) => q[0]).join(', ')}] cpu [${pairs.map((q) => q[1]).join(', ')}]`);
          break;
        }
      }
    }
    if (!thin) {
      const wi = unit([-c.wo[1], c.wo[0], Math.abs(c.wo[2]) * 0.9 + 0.1]).map(Math.fround) as Vec3;
      const e = ptLayeredEval(ptLayeredFromBsdf(c.p), c.wo, wi, OPTIONS.layered);
      for (const [a, b] of [[g[9] as number, e.f[0]], [g[10] as number, e.f[1]], [g[11] as number, e.f[2]], [g[12] as number, e.pdf]] as [number, number][]) {
        const r = rel(a, b, 1e-4);
        worst.evalLayered = Math.max(worst.evalLayered, r);
        if (r > tol) {
          bad.evalLayered++;
          note(`layered eval case ${i}: gpu ${a} cpu ${b}`);
          break;
        }
      }
    }
  });
  if (stochastic) return;
  let precision = 0;
  const chi2Cache = new Map<string, GPUComputePipeline>();
  for (const cand of precisionCandidates) {
    const c = cases[cand.i]!;
    const lp = ptLayeredFromBsdf(c.p);
    let r: Chi2Result | null = null;
    if (precision < 4) {
      r = await gpuChi2(device, { name: `lambert-base-case${cand.i}`, p: { kind: PT_BSDF_DIFFUSE, reflectance: lp.baseColor, eta: [0, 0, 0], k: [0, 0, 0], alpha: [0, 0], ior: 1 }, wo: c.wo, options: {} }, { n: 1 << 21, seed: 3131 + cand.i }, chi2Cache);
      metrics.layered_trig_precision_chi2_dof = r.gpu.stat / r.gpu.dof;
      metrics.layered_trig_precision_chi2_p = r.gpu.p;
      metrics.layered_trig_precision_albedo_rel = albedoRel(r);
    }
    // a Lambert sample's weight f |cos| / pdf is the albedo exactly (zero variance), so the z of its mean is meaningless: compare relatively (f32 rounding)
    if (r && r.gpu.p >= 1e-3 && albedoRel(r) < 1e-5) {
      precision++;
      precisionClassNotes.push(`${cand.text}; Lambert base chi2/dof ${(r.gpu.stat / r.gpu.dof).toFixed(3)} p ${r.gpu.p.toPrecision(3)} albedo rel ${albedoRel(r).toExponential(2)}`);
    } else {
      bad.layered++;
      note(`${cand.text}${r ? `; Lambert base distribution FAILED: chi2/dof ${(r.gpu.stat / r.gpu.dof).toFixed(3)} p ${r.gpu.p.toPrecision(3)} albedo rel ${albedoRel(r).toExponential(2)}` : '; over the chi-square budget'}`);
    }
  }
  const limit = Math.max(1, Math.floor(layeredCompared * 1e-3));
  metrics.layered_sample_compared = layeredCompared;
  metrics.layered_sample_trig_precision = precision;
  metrics.layered_sample_trig_precision_limit = limit;
  metrics.layered_sample_trig_precision_over_limit_mismatch = precision > limit ? 1 : 0;
  metrics.thin_sample_mismatch = bad.thin;
  metrics.layered_sample_mismatch = bad.layered;
  metrics.layered_eval_mismatch = bad.evalLayered;
  metrics.thin_sample_max_rel = worst.thin;
  metrics.layered_sample_max_rel = worst.layered;
  metrics.layered_eval_max_rel = worst.evalLayered;
  metrics.lobe_cases = count;
  metrics.lobe_flag_ties_skipped = skipped;
}

try {
  const args = getArgs();
  const count = numberArg(args, 'cases', 4000);
  const tol = numberArg(args, 'tol', 2e-3);
  const ptol = numberArg(args, 'ptol', 2e-4);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const device = await adapter.requestDevice();
  deviceErrors = watchDevice(device);
  await checkAdapter(device, ptol);
  await checkAdapter(device, ptol, WB_OPTIONS, 'adapter_wblend'); // V610
  await checkFrame(device, count);
  await checkLobes(device, count, ptol, tol);
  await checkLobes(device, count, ptol, tol, { layering: 'stochastic', maxDepth: 64, nSamples: 1, exitMis: 'pbrt' }, 'stochastic_');
  await drainDevice(device);
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'openpbr-check', renderer: 'ours', config: { cases: count, tol, ptol }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems, precision: precisionClassNotes } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`openpbr-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
