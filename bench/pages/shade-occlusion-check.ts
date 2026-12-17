/**
 * shade-occlusion-check (issue #52): the opt-in glTF occlusion map of L2 `rtShade` (`shade.occlusion`) on the GPU.
 *
 * Scene: a 40 m Lambert ground (albedo 0.5, uvs) under a sun and a uniform sky, `cache: 'external'` with a constant indirect hook, mode LAMBERT. The ground's material
 * names a SOLID occlusion texture (every texel k / 255) with strength s; a second material without a map is the `nomap` case (same scene copy, table present).
 * Two modules over the SAME scene copy and the same rays and light numbers: plain (`occlusion` off) and occ (on). Per ray:
 *  - ratio: occ / plain = ao = 1 + s (o - 1) on the environment sample and on the indirect term, 1 on the sun sample and on the emission (max relative error);
 *  - o = 1 (k = 255) and `nomap`: occ equals plain per ray (bit-identical count and max relative difference);
 *  - twin: the occ output against `shade()` (f64) with `p.occlusion` = `occlusionFactor(o, s)`;
 *  - closed form: the Monte Carlo mean of the green channel over `mc` samples at one point = (a / pi) E cos(theta) + ao (a Ls + Lind), within 4 sigma (at least 0.5%).
 *
 * Args: rays=4096  mc=262144  tol=1e-5 (ratio)  twinTol=2e-3  packing=split|packed
 */
import { buildTraceScene, createMeshBvhBuilder, uploadTraceScene, type TraceSceneBuffers } from '@pmndrs/bvh';
import {
  buildSceneCopy,
  DEFAULT_SCENE_PACKING,
  detectCaps,
  occlusionFactor,
  readMaterial,
  readMaterialOcclusion,
  requestDeviceForCaps,
  rtMinifyWgsl,
  rtModuleWgsl,
  rtPackSceneAccess,
  rtSceneBindGroupEntries,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  rtWalkEntries,
  sceneFormatOf,
  shade,
  shadeAlbedo,
  uploadSceneCopy,
  withBindings,
  type Caps,
  type RtShadeOptions,
  type SceneCopy,
  type SceneCopyBuffers,
  type SceneCopyInput,
  type SceneCopyPacking,
  type ShadePoint,
} from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};

type V3 = [number, number, number];
type F32 = Float32Array<ArrayBuffer>;
const OUT = 12;
const ALBEDO = 0.5;
const SKY: V3 = [0.3, 0.4, 0.5];
const SUN_DIR: V3 = [-0.5, -0.7, -0.3];
const SUN_E = 3;
const INDIRECT: V3 = [0.2, 0.3, 0.4];
let PACKING: SceneCopyPacking = DEFAULT_SCENE_PACKING;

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

const KERNEL = /* wgsl */ `
struct OcParams { count: u32, mode: u32, mask: u32, pad: u32 }
@group(2) @binding(0) var<storage, read> ocRays: array<vec4f>;
@group(2) @binding(1) var<storage, read> ocU: array<vec4f>;
@group(2) @binding(2) var<storage, read_write> ocOut: array<f32>;
@group(2) @binding(3) var<uniform> ocParams: OcParams;

fn rtShadeIndirect(p: RtShadePoint) -> vec3f {
    return vec3f(${INDIRECT.map((v) => v.toFixed(1)).join(', ')});
}

@compute @workgroup_size(64)
fn ocRun(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= ocParams.count) {
        return;
    }
    let a = ocRays[i * 2u];
    let b = ocRays[i * 2u + 1u];
    let ray = RtRay(a.xyz, a.w, b.xyz, b.w);
    let hit = rtClosest(ray, RT_MASK_ALL);
    let s = rtShade(hit, ray, ocParams.mode, ocU[i].xyz, ocParams.mask);
    let o = i * ${OUT}u;
    ocOut[o] = s.emission.x;
    ocOut[o + 1u] = s.emission.y;
    ocOut[o + 2u] = s.emission.z;
    ocOut[o + 3u] = s.direct.x;
    ocOut[o + 4u] = s.direct.y;
    ocOut[o + 5u] = s.direct.z;
    ocOut[o + 6u] = s.indirect.x;
    ocOut[o + 7u] = s.indirect.y;
    ocOut[o + 8u] = s.indirect.z;
    ocOut[o + 9u] = select(-1.0, f32(s.light), s.light != RT_NONE);
    ocOut[o + 10u] = select(0.0, 1.0, s.occluded);
    ocOut[o + 11u] = hit.t;
}
`;

/** Ground (y = 0, normal +y, uv over [0, 1]^2) with materials [mapped, not mapped] and one solid linear texture of value `texel`. */
function scene(texel: number, strength: number, instanceMaterial: number): SceneCopyInput {
  const h = 20;
  return {
    meshes: [{ positions: new Float32Array([-h, 0, -h, h, 0, -h, h, 0, h, -h, 0, h]), normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]), uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), indices: new Uint32Array([0, 2, 1, 0, 3, 2]) }],
    instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: instanceMaterial }],
    materials: [
      { baseColor: [ALBEDO, ALBEDO, ALBEDO], specularWeight: 0, occlusionTexture: 0, occlusionStrength: strength },
      { baseColor: [ALBEDO, ALBEDO, ALBEDO], specularWeight: 0 },
    ],
    textures: [{ width: 8, height: 8, data: new Uint8Array(8 * 8 * 4).fill(texel), colorSpace: 'linear', label: `occlusion ${texel}` }],
    sun: { direction: SUN_DIR, irradiance: [SUN_E, SUN_E, SUN_E] },
    environment: { radiance: SKY, scale: 1 },
  };
}

class Rig {
  readonly copy: SceneCopy;
  private readonly trace: TraceSceneBuffers;
  private readonly buffers: SceneCopyBuffers;
  private readonly device: GPUDevice;
  private readonly layouts: GPUBindGroupLayout[];
  private readonly walkGroup: GPUBindGroup;
  private readonly sceneGroup: GPUBindGroup;
  private readonly pipelines = new Map<string, GPUComputePipeline>();
  readonly bytes: Record<string, number> = {};

  private constructor(device: GPUDevice, copy: SceneCopy, trace: TraceSceneBuffers, buffers: SceneCopyBuffers) {
    this.device = device;
    this.copy = copy;
    this.trace = trace;
    this.buffers = buffers;
    const COMPUTE = 0x4;
    this.layouts = [
      device.createBindGroupLayout({ entries: withBindings(rtWalkEntries(sceneFormatOf(trace))) }),
      device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries(0, copy.textureLayout, PACKING) }),
      device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 1, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: COMPUTE, buffer: { type: 'uniform' } },
        ],
      }),
    ];
    this.walkGroup = device.createBindGroup({ layout: this.layouts[0] as GPUBindGroupLayout, entries: rtSceneBindGroupEntries(trace) });
    this.sceneGroup = device.createBindGroup({ layout: this.layouts[1] as GPUBindGroupLayout, entries: rtSceneCopyBindGroupEntries(buffers) });
  }

  static async create(device: GPUDevice, input: SceneCopyInput, name: string): Promise<Rig> {
    const builder = createMeshBvhBuilder();
    const data = await buildTraceScene(
      input.meshes.map((mesh) => ({ positions: mesh.positions, indices: mesh.indices ? Uint32Array.from(mesh.indices) : null })),
      input.instances.map((instance) => ({ ...instance, static: true })),
      { build: (geometry) => builder.build(geometry), mergeStaticInstances: true },
    );
    builder.dispose();
    const trace = uploadTraceScene(device, data, name);
    const copy = buildSceneCopy(input);
    const buffers = uploadSceneCopy(device, copy, { label: `${name} scene`, packing: PACKING });
    return new Rig(device, copy, trace, buffers);
  }

  private async pipeline(caps: Caps, shadeOptions: RtShadeOptions): Promise<GPUComputePipeline> {
    const key = JSON.stringify(shadeOptions);
    const have = this.pipelines.get(key);
    if (have) return have;
    const module = rtModuleWgsl(caps, { ...sceneFormatOf(this.trace), rayMasks: false, traceSlot: { group: 0, firstBinding: 0 }, scene: { slot: { group: 1, firstBinding: 0 }, layout: this.copy.layout, packing: PACKING, textures: this.copy.textureLayout }, shade: shadeOptions });
    const text = `${module}\n${KERNEL}`;
    const code = rtMinifyWgsl(PACKING === 'packed' ? rtPackSceneAccess(text) : text);
    this.bytes[key] = code.length;
    const shaderModule = this.device.createShaderModule({ label: `occ ${key}`, code });
    const info = await shaderModule.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(`WGSL (${key}) failed to compile:\n${errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
    const pipeline = await this.device.createComputePipelineAsync({ label: `occ ${key}`, layout: this.device.createPipelineLayout({ bindGroupLayouts: this.layouts }), compute: { module: shaderModule, entryPoint: 'ocRun' } });
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  async run(caps: Caps, shadeOptions: RtShadeOptions, rays: F32, u: F32): Promise<F32> {
    const d = this.device;
    const pipeline = await this.pipeline(caps, shadeOptions);
    const count = rays.length / 8;
    const storage = (data: ArrayBufferView<ArrayBuffer>, extra = 0) => {
      const b = d.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra });
      d.queue.writeBuffer(b, 0, data);
      return b;
    };
    const raysBuf = storage(rays);
    const uBuf = storage(u);
    const outBuf = storage(new Float32Array(count * OUT), GPUBufferUsage.COPY_SRC);
    const params = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(params, 0, new Uint32Array([count, 1, 0xff, 0]));
    const group = d.createBindGroup({
      layout: this.layouts[2] as GPUBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: raysBuf } },
        { binding: 1, resource: { buffer: uBuf } },
        { binding: 2, resource: { buffer: outBuf } },
        { binding: 3, resource: { buffer: params } },
      ],
    });
    const staging = d.createBuffer({ size: count * OUT * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = d.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.walkGroup);
    pass.setBindGroup(1, this.sceneGroup);
    pass.setBindGroup(2, group);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, staging, 0, count * OUT * 4);
    d.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out: F32 = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    for (const b of [raysBuf, uBuf, outBuf, params, staging]) b.destroy();
    return out;
  }

  destroy(): void {
    this.trace.destroy();
    this.buffers.destroy();
  }
}

/** Straight-down rays from 1 m above random ground points (|x|, |z| < 5), random light numbers. With `point`, every ray hits that point. */
function groundRays(count: number, rand: () => number, point?: [number, number]): { rays: F32; u: F32 } {
  const rays = new Float32Array(count * 8);
  const u = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const x = point ? point[0] : (rand() - 0.5) * 10;
    const z = point ? point[1] : (rand() - 0.5) * 10;
    rays.set([x, 1, z, 0, 0, -1, 0, 1e30], i * 8);
    u.set([rand(), rand(), rand(), 0], i * 4);
  }
  return { rays, u };
}

const rel = (a: number, b: number): number => Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), 1e-12);

async function checkCase(device: GPUDevice, caps: Caps, name: string, texel: number, strength: number, instanceMaterial: number, count: number, mc: number, tol: number, twinTol: number): Promise<void> {
  const rig = await Rig.create(device, scene(texel, strength, instanceMaterial), name);
  const occ = readMaterialOcclusion(rig.copy, instanceMaterial);
  const mapped = !!occ && occ.slot !== 0xffff;
  const o = Math.fround(texel / 255);
  const ao = mapped ? occlusionFactor(o, strength) : 1;
  metrics[`${name}_ao`] = ao;
  const plainOptions: RtShadeOptions = { cache: 'external' };
  const occOptions: RtShadeOptions = { cache: 'external', occlusion: true };
  const { rays, u } = groundRays(count, rng(1234));
  const plain = await rig.run(caps, plainOptions, rays, u);
  const on = await rig.run(caps, occOptions, rays, u);
  const envIndex = rig.copy.environmentLight;
  let maxRatioErr = 0;
  let maxSameErr = 0;
  let bitSame = 0;
  let envPicks = 0;
  let sunPicks = 0;
  let twinMax = 0;
  let twinBad = 0;
  let structural = 0;
  const material = readMaterial(rig.copy, instanceMaterial);
  for (let i = 0; i < count; i++) {
    const a = plain.subarray(i * OUT, i * OUT + OUT);
    const b = on.subarray(i * OUT, i * OUT + OUT);
    if (a[9] !== b[9] || a[10] !== b[10] || !((a[11] as number) > 0)) {
      structural++;
      note(`${name} ray ${i}: light ${a[9]} / ${b[9]}, occluded ${a[10]} / ${b[10]}, t ${a[11]}`);
      continue;
    }
    const light = a[9] as number;
    if (light === envIndex) envPicks++;
    else if (light >= 0) sunPicks++;
    let same = true;
    for (let c = 0; c < 9; c++) {
      if (!Object.is(a[c], b[c])) same = false;
      // Expected factor: ao on the indirect (6-8) and on the environment sample (3-5 when the picked light is the environment); 1 elsewhere.
      const k = c >= 6 || (c >= 3 && light === envIndex) ? ao : 1;
      const err = rel(b[c] as number, Math.fround((a[c] as number) * k));
      maxRatioErr = Math.max(maxRatioErr, err);
      if (ao === 1) maxSameErr = Math.max(maxSameErr, rel(b[c] as number, a[c] as number));
    }
    if (same) bitSame++;
    // Twin (f64) with the factor the shader should have used.
    const t = a[11] as number;
    const position: V3 = [(rays[i * 8] as number), 1 - t, (rays[i * 8 + 2] as number)];
    const p: ShadePoint = { position, normal: [0, 1, 0], geometricNormal: [0, 1, 0], wo: [0, 1, 0], frontFace: true, material, albedo: shadeAlbedo(material), occlusion: ao };
    const ref = shade(rig.copy, p, 'lambert', [u[i * 4] as number, u[i * 4 + 1] as number, u[i * 4 + 2] as number], () => b[10] !== 1, { indirect: () => [...INDIRECT] }, occOptions);
    const tv = [...ref.emission, ...ref.direct, ...ref.indirect];
    for (let c = 0; c < 9; c++) {
      const e = Math.abs((b[c] as number) - (tv[c] as number)) / (Math.max(Math.abs(b[c] as number), Math.abs(tv[c] as number)) + 1e-6);
      twinMax = Math.max(twinMax, e);
      if (e > twinTol) {
        twinBad++;
        note(`${name} ray ${i} twin [${c}]: gpu ${b[c]} twin ${tv[c]}`);
      }
    }
  }
  const key = `occ_${name}`;
  metrics[`${key}_env_picks`] = envPicks;
  metrics[`${key}_sun_picks`] = sunPicks;
  metrics[`${key}_ratio_max_rel`] = maxRatioErr;
  metrics[`${key}_bit_identical_rays`] = bitSame;
  metrics[`${key}_rays`] = count;
  metrics[`${key}_twin_max_rel`] = twinMax;
  metrics[`${key}_twin_mismatch`] = twinBad;
  metrics[`${key}_structural_mismatch`] = structural;
  const ratioBad = maxRatioErr > tol || envPicks === 0 || sunPicks === 0;
  metrics[`${key}_ratio_mismatch`] = ratioBad ? 1 : 0;
  if (ratioBad) note(`${name}: ratio max rel ${maxRatioErr} (tol ${tol}), env picks ${envPicks}, sun picks ${sunPicks}`);
  if (ao === 1) {
    metrics[`${key}_same_max_rel`] = maxSameErr;
    // o = 1 or no map: the occ module must give the plain answer per ray (the multiply by 1.0 is exact).
    const sameBad = bitSame !== count - structural;
    metrics[`${key}_same_mismatch`] = sameBad ? 1 : 0;
    if (sameBad) note(`${name}: ${count - structural - bitSame} rays not bit-identical to plain (max rel ${maxSameErr})`);
  }

  // Closed form at one point (green channel): sun (a / pi) E cos + ao * (a * Ls + Lind).
  {
    const { rays: r1, u: u1 } = groundRays(mc, rng(99), [0.25, -0.5]);
    const out = await rig.run(caps, occOptions, r1, u1);
    let sum = 0;
    let sq = 0;
    for (let i = 0; i < mc; i++) {
      const v = (out[i * OUT + 1] as number) + (out[i * OUT + 4] as number) + (out[i * OUT + 7] as number);
      sum += v;
      sq += v * v;
    }
    const mean = sum / mc;
    const std = Math.sqrt(Math.max(0, sq / mc - mean * mean));
    const cos = -SUN_DIR[1] / Math.hypot(...SUN_DIR);
    const expected = (ALBEDO / Math.PI) * SUN_E * cos + ao * (ALBEDO * SKY[1] + INDIRECT[1]);
    const tolerance = Math.max(0.005, (4 * std) / Math.sqrt(mc) / expected);
    metrics[`${key}_closed_mean`] = mean;
    metrics[`${key}_closed_expected`] = expected;
    metrics[`${key}_closed_rel_dev`] = mean / expected - 1;
    const bad = Math.abs(mean / expected - 1) > tolerance;
    metrics[`${key}_closed_mismatch`] = bad ? 1 : 0;
    if (bad) note(`${name} closed form: mean ${mean} expected ${expected} (tolerance ${tolerance})`);
  }
  if (name === 'k128_s05') for (const [k, v] of Object.entries(rig.bytes)) metrics[`kernel_bytes_${JSON.parse(k).occlusion ? 'occ' : 'plain'}`] = v;
  rig.destroy();
}

try {
  const args = getArgs();
  const count = numberArg(args, 'rays', 4096);
  const mc = numberArg(args, 'mc', 262144);
  const tol = numberArg(args, 'tol', 1e-5);
  const twinTol = numberArg(args, 'twinTol', 2e-3);
  if (args.packing && args.packing !== 'split' && args.packing !== 'packed') throw new Error(`packing must be split or packed, got '${args.packing}'`);
  PACKING = (args.packing as SceneCopyPacking | undefined) ?? DEFAULT_SCENE_PACKING;
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'shade-occlusion-check' });
  deviceErrors = watchDevice(device);

  const cases: [string, number, number, number][] = [
    ['k0_s1', 0, 1, 0],
    ['k0_s05', 0, 0.5, 0],
    ['k128_s1', 128, 1, 0],
    ['k128_s05', 128, 0.5, 0],
    ['k255_s1', 255, 1, 0],
    ['k64_s0', 64, 0, 0],
    ['nomap', 64, 1, 1],
  ];
  for (const [name, texel, strength, material] of cases) await checkCase(device, caps, name, texel, strength, material, count, mc, tol, twinTol);
  await drainDevice(device);

  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'shade-occlusion-check', renderer: 'ours', config: { rays: count, mc, tol, twinTol, packing: PACKING }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`shade-occlusion-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
