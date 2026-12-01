/**
 * shared-buffer-check (issue #36 option 2): the walk AND the scene copy in ONE storage buffer (`walkPacking: 'shared'`, `rtPackShared`).
 *
 * A host-style kernel (one storage buffer of its own, the way `@pmndrs/reflections` pastes `rtModuleWgsl`) runs `rtClosest` + `rtShade` (full mode, a sun and a
 * sky, so the light table, the environment and the materials are all read through the shared header) over a camera grid, on four layouts of the same scene:
 *
 *   split   walkPacking 'split'  + scene 'split'   (3 + 2 module buffers)
 *   two     walkPacking 'packed' + scene 'packed'  (1 + 1: PR #83's layout)
 *   shared  walkPacking 'shared'                   (1 in all)
 *   shared+ the same buffer after `update(encoder)` (walk repacked) and `writeScene(device, copy)` (scene part rewritten)
 *
 * Checks, per scene: the module declares the number of storage buffers `rtModuleStorageBuffers` / `GpuScene.storageBuffers` say; every pixel of `shared`
 * equals `two` and `split` (hit instance / triangle / material bit-identical, radiance within `tol`, default 1e-5 relative: a differently compiled kernel may
 * contract floats differently, as P3.11 found); the repack and the rewrite change nothing; an oversize shared buffer throws a RangeError naming every part.
 *
 * `tex-checker` adds the texture arrays: their bindings start at the scene slot's first binding with `shared` (one or two buffer bindings before them otherwise).
 *
 * Args: size=96 (square film)  passes=4  tol=1e-5  scenes=cornell,quad-light,tex-checker
 */
import {
  buildGpuScene,
  detectCaps,
  requestDeviceForCaps,
  rtModuleStorageBuffers,
  rtModuleWgsl,
  rtPackShared,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  rtWalkBindGroupEntries,
  rtWalkEntries,
  withBindings,
  type Caps,
  type GpuScene,
  type SceneCopyInput,
} from '@pmndrs/raytracer';
import { ptCameraBasis, type PtLookAtCamera } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { sceneDescToCopyInput } from '../scenes/to-scene-copy.ts';
import { cornell, quadLight } from '../scenes/tier0/index.ts';
import { texChecker } from '../scenes/tier1/textured.ts';
import type { SceneDesc } from '../scenes/schema.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const notes: Record<string, unknown> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};

/** The host kernel: ONE storage buffer of its own (`hostOut`), one uniform. Everything else is the module's. */
const HOST = /* wgsl */ `
struct HostCam { dims: vec4u, origin: vec4f, right: vec4f, up: vec4f, forward: vec4f }
@group(2) @binding(0) var<storage, read_write> hostOut: array<vec4f>;
@group(2) @binding(1) var<uniform> hostCam: HostCam;

fn hostHash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hostRand(seed: u32, k: u32) -> f32 {
    return f32(hostHash(seed ^ hostHash(k + 0x9e3779b9u)) >> 8u) * 0.000000059604644775390625;
}

@compute @workgroup_size(8, 8)
fn hostMain(@builtin(global_invocation_id) id: vec3u) {
    let dims = hostCam.dims;
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let index = id.y * dims.x + id.x;
    var sum = vec3f(0.0);
    var first = RtHit();
    for (var s = 0u; s < dims.z; s++) {
        let seed = hostHash(index * 2654435761u + s * 40503u);
        let jx = hostRand(seed, 0u);
        let jy = hostRand(seed, 1u);
        let u = vec3f(hostRand(seed, 2u), hostRand(seed, 3u), hostRand(seed, 4u));
        let ndc = vec2f(((f32(id.x) + jx) / f32(dims.x)) * 2.0 - 1.0, 1.0 - ((f32(id.y) + jy) / f32(dims.y)) * 2.0);
        let ray = RtRay(hostCam.origin.xyz, 0.0, normalize(hostCam.forward.xyz + hostCam.right.xyz * ndc.x + hostCam.up.xyz * ndc.y), 1.0e30);
        let hit = rtClosest(ray, RT_MASK_ALL);
        let shaded = rtShade(hit, ray, 2u, u, 0xffu);
        sum += rtShadeTotal(shaded);
        if (s == 0u) {
            first = hit;
        }
    }
    hostOut[index * 2u] = vec4f(sum, f32(first.instance));
    hostOut[index * 2u + 1u] = vec4f(first.t, f32(first.triangle), f32(first.material), 0.0);
}
`;

type Layout = 'split' | 'two' | 'shared';
const LAYOUTS: Record<Layout, { walkPacking: 'split' | 'packed' | 'shared'; packing?: 'split' | 'packed' }> = {
  split: { walkPacking: 'split', packing: 'split' },
  two: { walkPacking: 'packed', packing: 'packed' },
  shared: { walkPacking: 'shared' },
};

interface Rendered {
  data: Float32Array;
  storageDeclared: number;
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

class Renderer {
  readonly pipeline: GPUComputePipeline;
  readonly layouts: GPUBindGroupLayout[];
  readonly code: string;

  private constructor(readonly device: GPUDevice, readonly scene: GpuScene, pipeline: GPUComputePipeline, layouts: GPUBindGroupLayout[], code: string) {
    this.pipeline = pipeline;
    this.layouts = layouts;
    this.code = code;
  }

  static async create(device: GPUDevice, caps: Caps, scene: GpuScene, name: string): Promise<Renderer> {
    const options = {
      ...scene.format,
      rayMasks: false,
      walkPacking: scene.walkPacking,
      traceSlot: { group: 0, firstBinding: 0 },
      scene: { slot: { group: 1, firstBinding: 0 }, layout: scene.copy.layout, packing: scene.packing, ...(scene.copy.textureLayout ? { textures: scene.copy.textureLayout } : {}) },
      shade: true,
      minify: true,
    } as const;
    const module = rtModuleWgsl(caps, options);
    const expected = rtModuleStorageBuffers(options);
    if (expected !== scene.storageBuffers.total) throw new Error(`${name}: rtModuleStorageBuffers says ${expected}, GpuScene.storageBuffers.total says ${scene.storageBuffers.total}`);
    const code = `${module}\n${HOST}`;
    const COMPUTE = 0x4;
    const layouts = [
      device.createBindGroupLayout({ label: `${name} walk`, entries: withBindings(rtWalkEntries({ ...scene.format, walkPacking: scene.walkPacking })) }),
      device.createBindGroupLayout({ label: `${name} scene`, entries: rtSceneCopyLayoutEntries(0, scene.copy.textureLayout, scene.packing) }),
      device.createBindGroupLayout({
        label: `${name} host`,
        entries: [
          { binding: 0, visibility: COMPUTE, buffer: { type: 'storage' } },
          { binding: 1, visibility: COMPUTE, buffer: { type: 'uniform' } },
        ],
      }),
    ];
    const shaderModule = device.createShaderModule({ label: name, code });
    const errors = (await shaderModule.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(`WGSL (${name}) failed to compile:\n${errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
    const pipeline = await device.createComputePipelineAsync({ label: name, layout: device.createPipelineLayout({ bindGroupLayouts: layouts }), compute: { module: shaderModule, entryPoint: 'hostMain' } });
    return new Renderer(device, scene, pipeline, layouts, code);
  }

  declaredStorageBuffers(): number {
    return this.code.match(/var<storage[^;]*;/g)?.length ?? 0;
  }

  /** One frame; `before` may record extra work (a repack) into the same encoder. */
  async render(camera: PtLookAtCamera, size: number, passes: number, before?: (encoder: GPUCommandEncoder) => void): Promise<Rendered> {
    const d = this.device;
    const basis = ptCameraBasis(camera, size, size);
    const cam = d.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const words = new ArrayBuffer(112);
    new Uint32Array(words, 0, 4).set([size, size, passes, 0]);
    new Float32Array(words, 16, 16).set([...basis.origin, 0, ...basis.right, 0, ...basis.up, 0, ...basis.forward, 0]);
    d.queue.writeBuffer(cam, 0, words);
    const out = d.createBuffer({ size: size * size * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const encoder = d.createCommandEncoder();
    before?.(encoder);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, d.createBindGroup({ layout: this.layouts[0] as GPUBindGroupLayout, entries: rtWalkBindGroupEntries(this.scene) }));
    pass.setBindGroup(1, d.createBindGroup({ layout: this.layouts[1] as GPUBindGroupLayout, entries: rtSceneCopyBindGroupEntries(this.scene.buffers) }));
    pass.setBindGroup(2, d.createBindGroup({ layout: this.layouts[2] as GPUBindGroupLayout, entries: [{ binding: 0, resource: { buffer: out } }, { binding: 1, resource: { buffer: cam } }] }));
    pass.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8));
    pass.end();
    d.queue.submit([encoder.finish()]);
    const data = new Float32Array(await readBack(d, out, size * size * 32));
    out.destroy();
    cam.destroy();
    return { data, storageDeclared: this.declaredStorageBuffers() };
  }
}

interface Diff {
  pixels: number;
  differing: number;
  geometryMismatch: number;
  maxRel: number;
  nonFinite: number;
}

function compare(a: Float32Array, b: Float32Array): Diff {
  const pixels = a.length / 8;
  const diff: Diff = { pixels, differing: 0, geometryMismatch: 0, maxRel: 0, nonFinite: 0 };
  for (let p = 0; p < pixels; p++) {
    const o = p * 8;
    let differs = false;
    // Instance, hit t, triangle, material: the walk and the surface reads must agree exactly.
    for (const k of [3, 4, 5, 6]) if (a[o + k] !== b[o + k]) { diff.geometryMismatch++; differs = true; break; }
    let big = 0;
    let scale = 1e-6;
    for (let c = 0; c < 3; c++) {
      const x = a[o + c] as number;
      const y = b[o + c] as number;
      if (!Number.isFinite(x) || !Number.isFinite(y)) { diff.nonFinite++; continue; }
      big = Math.max(big, Math.abs(x - y));
      scale = Math.max(scale, Math.abs(x), Math.abs(y));
      if (x !== y) differs = true;
    }
    diff.maxRel = Math.max(diff.maxRel, big / scale);
    if (differs) diff.differing++;
  }
  return diff;
}

async function checkScene(device: GPUDevice, caps: Caps, name: string, desc: SceneDesc, size: number, passes: number, tol: number): Promise<void> {
  const base = sceneDescToCopyInput(desc);
  const input: SceneCopyInput = { ...base, sun: { direction: [-0.3, -0.8, -0.2], irradiance: [20, 18, 15], angularRadius: 0.03 }, environment: { radiance: [0.3, 0.4, 0.5], scale: 1 } };
  const camera = desc.camera as unknown as PtLookAtCamera;
  const frames: Record<string, Float32Array> = {};
  let sharedScene: GpuScene | null = null;
  for (const layout of ['split', 'two', 'shared'] as const) {
    const spec = LAYOUTS[layout];
    const scene = await buildGpuScene(device, input, { label: `${name} ${layout}`, walkPacking: spec.walkPacking, ...(spec.packing ? { packing: spec.packing } : {}) });
    const renderer = await Renderer.create(device, caps, scene, `${name} ${layout}`);
    const rendered = await renderer.render(camera, size, passes);
    frames[layout] = rendered.data;
    const hostBuffers = 1;
    const declared = rendered.storageDeclared;
    metrics[`${name}_${layout}_storage_buffers_declared`] = declared;
    metrics[`${name}_${layout}_storage_buffers_total`] = scene.storageBuffers.total;
    if (declared !== scene.storageBuffers.total + hostBuffers) {
      metrics[`${name}_${layout}_mismatch`] = 1;
      note(`${name} ${layout}: kernel declares ${declared} storage buffers, rtModuleStorageBuffers + host says ${scene.storageBuffers.total + hostBuffers}`);
    }
    if (layout === 'shared' && scene.storageBuffers.total !== 1) {
      metrics[`${name}_shared_budget_mismatch`] = 1;
      note(`${name} shared: expected 1 module storage buffer, got ${scene.storageBuffers.total}`);
    }
    if (layout === 'shared') {
      sharedScene = scene;
      notes[`${name}_shared_bytes`] = { shared: scene.shared?.byteLength, layout: scene.shared?.layout.walkBases, scene: scene.copy.byteLength, textures: scene.buffers.byteLength };
      // Repack the walk and rewrite the scene part in place: the image must not change.
      const shared = scene.shared as NonNullable<GpuScene['shared']>;
      const ok = shared.writeScene(device, scene.copy);
      const again = await renderer.render(camera, size, passes, (encoder) => shared.update(encoder));
      frames.sharedRewritten = again.data;
      metrics[`${name}_shared_writeScene_ok`] = ok ? 1 : 0;
      if (!ok) note(`${name}: writeScene refused an identical copy`);
      // A copy with another table length must be refused, nothing written.
      const bigger = { table: new Uint32Array(scene.copy.table.length + 4), data: scene.copy.data };
      metrics[`${name}_shared_writeScene_refuses_resize`] = shared.writeScene(device, bigger) ? 0 : 1;
      // Oversize: both sizes named in the error, the two-buffer layout suggested.
      const small = { ...device.limits, maxStorageBufferBindingSize: 1024, maxBufferSize: 1024 };
      try {
        // The size check runs before any device call, so a limits-only stand-in is enough.
        rtPackShared({ limits: small } as unknown as GPUDevice, scene.trace, scene.copy);
        metrics[`${name}_shared_oversize_throws`] = 0;
        note(`${name}: an oversize shared buffer did not throw`);
      } catch (error) {
        const text = (error as Error).message;
        const good = error instanceof RangeError && /scene table/.test(text) && /walk nodes/.test(text) && /two-buffer/.test(text);
        metrics[`${name}_shared_oversize_throws`] = good ? 1 : 0;
        if (!good) note(`${name}: oversize error text is missing parts: ${text}`);
        notes[`${name}_oversize_message`] = text;
      }
    }
    if (layout !== 'shared') scene.destroy();
  }
  for (const [label, a, b] of [['shared_vs_two', 'shared', 'two'], ['shared_vs_split', 'shared', 'split'], ['two_vs_split', 'two', 'split'], ['shared_rewritten_vs_shared', 'sharedRewritten', 'shared']] as const) {
    const d = compare(frames[a] as Float32Array, frames[b] as Float32Array);
    metrics[`${name}_${label}_differing_pixels`] = d.differing;
    metrics[`${name}_${label}_geometry_mismatch`] = d.geometryMismatch;
    metrics[`${name}_${label}_max_rel`] = d.maxRel;
    metrics[`${name}_${label}_non_finite`] = d.nonFinite;
    // `two_vs_split` is a control (P3.11 measured <= 3.2e-7): not a gate on the new layout.
    const bad = label === 'two_vs_split' ? d.geometryMismatch > 0 : d.geometryMismatch > 0 || d.maxRel > tol || d.nonFinite > 0;
    metrics[`${name}_${label}_mismatch`] = bad ? 1 : 0;
    if (bad) note(`${name} ${label}: ${d.differing}/${d.pixels} pixels differ, geometry ${d.geometryMismatch}, max rel ${d.maxRel}, non-finite ${d.nonFinite}`);
  }
  // A frame that is all black would make every comparison vacuous.
  const f = frames.shared as Float32Array;
  let lit = 0;
  for (let p = 0; p < f.length / 8; p++) if ((f[p * 8] as number) + (f[p * 8 + 1] as number) + (f[p * 8 + 2] as number) > 0) lit++;
  metrics[`${name}_lit_fraction`] = lit / (f.length / 8);
  if (lit / (f.length / 8) < 0.5) {
    metrics[`${name}_lit_mismatch`] = 1;
    note(`${name}: only ${lit} lit pixels, the comparison would be vacuous`);
  }
  sharedScene?.destroy();
}

try {
  const args = getArgs();
  const size = numberArg(args, 'size', 96);
  const passes = numberArg(args, 'passes', 4);
  const tol = numberArg(args, 'tol', 1e-5);
  const names = (args.scenes ?? 'cornell,quad-light,tex-checker').split(',').filter(Boolean);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'shared-buffer-check' });
  deviceErrors = watchDevice(device);
  const scenes: Record<string, SceneDesc> = { cornell, 'quad-light': quadLight, 'tex-checker': texChecker };
  for (const name of names) {
    const desc = scenes[name];
    if (!desc) throw new Error(`unknown scene '${name}' (cornell, quad-light, tex-checker)`);
    await checkScene(device, caps, name.replace('-', '_'), desc, size, passes, tol);
    await drainDevice(device);
  }
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch') || k.endsWith('_budget_mismatch')).reduce((sum, [, v]) => sum + v, 0)
    + Object.entries(metrics).filter(([k]) => /_(writeScene_ok|writeScene_refuses_resize|oversize_throws)$/.test(k)).reduce((sum, [, v]) => sum + (v === 1 ? 0 : 1), 0);
  reportResult(
    { scene: names.join('+'), renderer: 'ours', config: { size, passes, tol }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems, ...notes } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`shared-buffer-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
