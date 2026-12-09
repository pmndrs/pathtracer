/**
 * texture-transform-check (P1.4c1): `KHR_texture_transform` per texture slot in the shader. Correctness only, no timing.
 *
 *  1. Lookups: a scene copy whose five textures each carry a different `uvTransform` (one a normal map: its (x, y) is turned into the mesh frame):
 *     `rtTexSampleRecord`, `rtTexLodOf` (the cone footprint times the transform's magnification) and `rtApplyMaterialTextures` against the CPU
 *     twin (`sampleSceneTexture`, `textureLod`), uvs far outside [0, 1]. Hardware filtering has 8-bit weights: 0.01 absolute.
 *  2. A/B, one transform for every slot: the transform in the scene copy (`TextureDesc.uvTransform`, mesh uvs untouched) against the transform
 *     baked into the mesh uvs (`MeshDesc.uv.matrix`, what the loader's `uvTransform: 'bake'` does), whole image, per pixel, on both schedulers:
 *     base colour; base colour + a tangent-space normal map (rotation + uniform scale, where the frame turn is exact).
 *  3. Two slots with DIFFERENT transforms on one material (base colour and emission), closed form at the pixels whose footprint lies in one checker
 *     cell: radiance = emissive * twin(emission) + twin(base) / pi * E * cos. Baking cannot express this (one uv set per mesh): it is the point.
 *
 * Args: cases=2000  tol=0.01  spp=16
 */
import {
  applyNormalMap,
  buildSceneCopy,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  rtSceneWgsl,
  sampleSceneTexture,
  srgbToLinear,
  textureLod,
  uploadSceneCopy,
  uvTransformMagnification,
  uvTransformMatrix,
  type SceneCopyInput,
  type TextureInput,
  type TextureUvTransform,
} from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { generateTexture } from '../scenes/textures.ts';
import type { SceneDesc, TextureDesc } from '../scenes/schema.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

void applyNormalMap;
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

// ---- 1. lookups ---------------------------------------------------------------------------------------------------------

function randomTexture(rand: () => number, w: number, h: number, colorSpace: 'srgb' | 'linear', wrap: 'repeat' | 'clamp' | 'mirror', label: string, uvTransform?: TextureUvTransform): TextureInput {
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < data.length; i++) data[i] = Math.floor(rand() * 256);
  return { width: w, height: h, data, colorSpace, wrap, label, ...(uvTransform ? { uvTransform } : {}) };
}

const L_IN = 4;
const L_OUT = 16;

async function checkLookups(device: GPUDevice, count: number, tol: number): Promise<void> {
  const rand = rng(91);
  const xf = [uvTransformMatrix([0.3, -0.2], 0.9, [2, 2]), uvTransformMatrix([0, 0], 0, [3, 0.5]), uvTransformMatrix([0.1, 0.4], -2.2, [1.5, 1.5]), uvTransformMatrix([-0.25, 0], Math.PI / 2, [1, 1])];
  const textures: TextureInput[] = [
    randomTexture(rand, 64, 64, 'srgb', 'repeat', 'colour', xf[0]),
    randomTexture(rand, 100, 60, 'linear', 'clamp', 'mr', xf[1]),
    randomTexture(rand, 32, 32, 'linear', 'mirror', 'normal', xf[2]),
    randomTexture(rand, 64, 64, 'srgb', 'repeat', 'emission', xf[3]),
    randomTexture(rand, 64, 64, 'srgb', 'repeat', 'plain (no transform)'),
  ];
  const quad = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]), uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]) };
  const input: SceneCopyInput = {
    meshes: [quad],
    instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
    materials: [{ baseColor: [0.8, 0.6, 0.4], specularRoughness: 0.7, metalness: 0.9, emissionColor: [1, 2, 3], baseColorTexture: 0, roughnessMetalTexture: 1, normalTexture: 2, emissionTexture: 3 }],
    textures,
  };
  const copy = buildSceneCopy(input);
  if (!copy.textureLayout?.transforms) throw new Error('texture-transform-check: the scene copy has no transform layout');
  const twin = buildSceneCopy({ ...input, options: { textures: { mips: 'cpu' } } }).textures!;
  const buffers = uploadSceneCopy(device, copy, { label: 'texture-transform-check' });
  const material = copy.materials[0]!;

  const code = `${rtSceneWgsl({ group: 0, firstBinding: 0, textures: copy.textureLayout })}
@group(1) @binding(0) var<storage, read> inp: array<u32>;
@group(1) @binding(1) var<storage, read_write> outp: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&inp) / ${L_IN}u) { return; }
  let b = i * ${L_IN}u;
  let slot = inp[b];
  let uv = vec2f(bitcast<f32>(inp[b + 1u]), bitcast<f32>(inp[b + 2u]));
  let fp = bitcast<f32>(inp[b + 3u]);
  let r = rtTexRecord(slot);
  let lod = rtTexLodOf(r, fp);
  let s = rtTexSampleRecord(r, uv, lod);
  let m = rtApplyMaterialTextures(rtMaterial(0u), uv, fp);
  let o = i * ${L_OUT}u;
  outp[o] = lod;
  outp[o + 1u] = s.x; outp[o + 2u] = s.y; outp[o + 3u] = s.z; outp[o + 4u] = s.w;
  outp[o + 5u] = m.baseColor.x; outp[o + 6u] = m.baseColor.y; outp[o + 7u] = m.baseColor.z; outp[o + 8u] = m.opacity;
  outp[o + 9u] = m.specularRoughness; outp[o + 10u] = m.metalness;
  outp[o + 11u] = m.emissionColor.x; outp[o + 12u] = m.emissionColor.y; outp[o + 13u] = m.emissionColor.z;
}`;
  const module = device.createShaderModule({ label: 'texture-transform-check lookups', code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length > 0) throw new Error(`WGSL (texture-transform-check) failed to compile:\n${errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
  const sceneLayout = device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries(0, copy.textureLayout) });
  const ioLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, ioLayout] }), compute: { module, entryPoint: 'main' } });

  const input32 = new Float32Array(new ArrayBuffer(count * L_IN * 4));
  const inputBits = new Uint32Array(input32.buffer);
  const cases: { slot: number; u: number; v: number; fp: number }[] = [];
  for (let i = 0; i < count; i++) {
    const slot = i % 5;
    const u = Math.fround(-1.5 + 4 * rand());
    const v = Math.fround(-1.5 + 4 * rand());
    const fp = Math.fround(i % 3 === 0 ? 0 : 10 ** (-4 + 4.3 * rand()));
    cases.push({ slot, u, v, fp });
    inputBits[i * L_IN] = slot;
    input32.set([u, v, fp], i * L_IN + 1);
  }
  const mk = (data: Float32Array<ArrayBuffer>, extra = 0) => {
    const buffer = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const inBuf = mk(input32);
  const outBuf = mk(new Float32Array(count * L_OUT), GPUBufferUsage.COPY_SRC);
  const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: rtSceneCopyBindGroupEntries(buffers) });
  const ioGroup = device.createBindGroup({ layout: ioLayout, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, sceneGroup);
  pass.setBindGroup(1, ioGroup);
  pass.dispatchWorkgroups(Math.ceil(count / 64));
  pass.end();
  device.queue.submit([encoder.finish()]);
  const out = new Float32Array(await readBack(device, outBuf, count * L_OUT * 4));

  const stats = { sample: 0, lod: 0, material: 0 };
  const bad = { sample: 0, lod: 0, material: 0 };
  cases.forEach((c, i) => {
    const g = out.subarray(i * L_OUT, i * L_OUT + L_OUT);
    const slot = twin.slots[c.slot]!;
    const magnification = slot.uvTransform ? uvTransformMagnification(slot.uvTransform) : 1;
    const lod = textureLod(slot.width, slot.height, c.fp, magnification);
    const s = sampleSceneTexture(twin, c.slot, c.u, c.v, lod);
    const lodErr = Math.abs((g[0] as number) - lod);
    stats.lod = Math.max(stats.lod, lodErr);
    if (lodErr > 1e-3) {
      bad.lod++;
      note(`lod case ${i} slot ${c.slot} fp ${c.fp}: gpu ${g[0]} cpu ${lod}`);
    }
    const sampleErr = Math.max(...s.map((v, k) => Math.abs((g[1 + k] as number) - v)));
    stats.sample = Math.max(stats.sample, sampleErr);
    if (sampleErr > tol) {
      bad.sample++;
      note(`sample case ${i} slot ${c.slot}${slot.normalMap ? ' (normal map)' : ''} uv ${c.u},${c.v} lod ${lod}: gpu ${Array.from(g.subarray(1, 5))} cpu ${s}`);
    }
    const t = (k: number) => {
      const sl = twin.slots[k]!;
      return sampleSceneTexture(twin, k, c.u, c.v, textureLod(sl.width, sl.height, c.fp, sl.uvTransform ? uvTransformMagnification(sl.uvTransform) : 1));
    };
    const base = t(0);
    const mr = t(1);
    const em = t(3);
    const want = [...material.baseColor.map((v, k) => v * (base[k] as number)), material.opacity * base[3], material.specularRoughness * mr[1], material.metalness * mr[2], ...material.emissionColor.map((v, k) => v * (em[k] as number))];
    const matErr = Math.max(...want.map((v, k) => Math.abs((g[5 + k] as number) - v)));
    stats.material = Math.max(stats.material, matErr);
    if (matErr > 3 * tol) {
      bad.material++;
      note(`material case ${i}: gpu ${Array.from(g.subarray(5, 14))} cpu ${want}`);
    }
  });
  for (const k of ['sample', 'lod', 'material'] as const) {
    metrics[`lookup_${k}_max_err`] = stats[k];
    metrics[`lookup_${k}_mismatch`] = bad[k];
  }
  metrics.lookup_cases = count;
}

// ---- 2 + 3. end to end ---------------------------------------------------------------------------------------------------

const SUN: [number, number, number] = [-0.5, -0.7, -0.3];
const E = 3;
const SIZE = 64;
const QUAD = 4;
const HEIGHT = 3;
const FOV = 40;
const lightToward = (): [number, number, number] => {
  const l = Math.hypot(...SUN);
  return [-SUN[0] / l, -SUN[1] / l, -SUN[2] / l];
};

function plane(name: string, textures: Record<string, TextureDesc>, materials: SceneDesc['materials'], uv: { scale: [number, number]; matrix?: TextureUvTransform }): SceneDesc {
  return {
    version: 1,
    name,
    purpose: 'Textured plane under a delta sun seen from straight above: per-slot uv transforms (P1.4c1).',
    tier: 1,
    camera: { type: 'perspective', position: [0, HEIGHT, 0], target: [0, 0, 0], up: [0, 0, -1], yFovDeg: FOV },
    film: { width: SIZE, height: SIZE, filter: 'box' },
    integrator: { maxDepth: 1 },
    textures,
    materials,
    meshes: [{ name: 'plane', geometry: { type: 'quad', size: [QUAD, QUAD] }, material: 'm', uv }],
    lights: [{ type: 'directional', direction: SUN, irradiance: [E, E, E] }],
  };
}

const checker = (a: [number, number, number], b: [number, number, number], marker: [number, number, number], cells = 8): TextureDesc => ({ generator: 'checker', cells, a, b, marker, width: 128, height: 128, colorSpace: 'srgb' });
const bumps: TextureDesc = { generator: 'bumps', periods: 3, amplitude: 1, width: 128, height: 128, colorSpace: 'linear' };

type Scheduler = 'megakernel' | 'wavefront';
async function render(scene: SceneDesc, spp: number, scheduler: Scheduler): Promise<Float32Array> {
  const adapter = new PtMegakernelAdapter({ scheduler });
  await adapter.load(scene);
  const result = await adapter.render({ spp });
  adapter.dispose();
  return Float32Array.from(result.image.data);
}

function compare(name: string, a: Float32Array, b: Float32Array, relMseLimit: number): void {
  let se = 0;
  let ref = 0;
  let max = 0;
  let differing = 0;
  for (let i = 0; i < a.length; i++) {
    if (i % 4 === 3) continue;
    const d = (a[i] as number) - (b[i] as number);
    se += d * d;
    ref += (b[i] as number) * (b[i] as number);
    max = Math.max(max, Math.abs(d));
    if (Math.abs(d) > 1e-5 * Math.max(1, Math.abs(b[i] as number))) differing++;
  }
  const relmse = se / Math.max(ref, 1e-30);
  metrics[`${name}_relmse`] = relmse;
  metrics[`${name}_max_diff`] = max;
  metrics[`${name}_pixel_values_over_1e-5`] = differing;
  metrics[`${name}_mean`] = ref > 0 ? Math.sqrt(ref / ((a.length / 4) * 3)) : 0;
  const bad = !(relmse <= relMseLimit);
  metrics[`${name}_mismatch`] = bad ? 1 : 0;
  if (bad) note(`${name}: relMSE ${relmse} (limit ${relMseLimit}), max diff ${max}`);
}

async function checkAB(spp: number): Promise<void> {
  const M = uvTransformMatrix([0.15, -0.3], 0.6, [1.6, 1.6]);
  const base = checker([200, 60, 40], [30, 160, 220], [250, 250, 20]);
  for (const scheduler of ['megakernel', 'wavefront'] as const) {
    {
      const mat = (): SceneDesc['materials'] => ({ m: { type: 'pbr', baseColor: [1, 1, 1], roughness: 1, metalness: 0, baseColorTexture: 'c' } });
      const slot = await render(plane('xf-ab-base-slot', { c: { ...base, uvTransform: M } }, mat(), { scale: [1, 1] }), spp, scheduler);
      const baked = await render(plane('xf-ab-base-baked', { c: base }, mat(), { scale: [1, 1], matrix: M }), spp, scheduler);
      compare(`ab_base_${scheduler}`, slot, baked, 1e-4);
      const none = await render(plane('xf-ab-base-none', { c: base }, mat(), { scale: [1, 1] }), spp, scheduler);
      // The control: without the transform the picture is a different one (the test can fail).
      let diff = 0;
      for (let i = 0; i < none.length; i++) diff = Math.max(diff, Math.abs((none[i] as number) - (slot[i] as number)));
      metrics[`ab_base_${scheduler}_control_diff`] = diff;
      if (!(diff > 0.05)) {
        metrics[`ab_base_${scheduler}_control_mismatch`] = 1;
        note(`ab_base_${scheduler}: transformed and untransformed pictures are alike (${diff}): the check cannot fail`);
      }
    }
    {
      const mat = (): SceneDesc['materials'] => ({ m: { type: 'pbr', baseColor: [1, 1, 1], roughness: 1, metalness: 0, baseColorTexture: 'c', normalTexture: 'n' } });
      const slot = await render(plane('xf-ab-normal-slot', { c: { ...base, uvTransform: M }, n: { ...bumps, uvTransform: M } }, mat(), { scale: [1, 1] }), spp, scheduler);
      const baked = await render(plane('xf-ab-normal-baked', { c: base, n: bumps }, mat(), { scale: [1, 1], matrix: M }), spp, scheduler);
      compare(`ab_normal_${scheduler}`, slot, baked, 1e-4);
      // Control: the same scene with the normal map's tangent frame NOT turned would differ; compare against the untransformed normal map under transformed colour.
      const wrong = await render(plane('xf-ab-normal-wrongframe', { c: { ...base, uvTransform: M }, n: bumps }, mat(), { scale: [1, 1] }), spp, scheduler);
      let diff = 0;
      for (let i = 0; i < wrong.length; i++) diff = Math.max(diff, Math.abs((wrong[i] as number) - (slot[i] as number)));
      metrics[`ab_normal_${scheduler}_control_diff`] = diff;
    }
  }
}

async function checkMulti(spp: number): Promise<void> {
  const l = lightToward();
  const Mbase = uvTransformMatrix([0.1, 0.2], 0.4, [2, 2]);
  const Memis = uvTransformMatrix([-0.3, 0.05], -0.9, [1.5, 3]);
  const baseDesc = checker([200, 60, 40], [30, 160, 220], [250, 250, 20]);
  const emisDesc = checker([255, 128, 10], [10, 128, 255], [255, 255, 255], 6);
  const emissive = 0.5;
  const scene = plane('xf-multi', { c: { ...baseDesc, uvTransform: Mbase }, e: { ...emisDesc, uvTransform: Memis } }, { m: { type: 'pbr', baseColor: [1, 1, 1], roughness: 1, metalness: 0, emissive: [emissive, emissive, emissive], baseColorTexture: 'c', emissiveTexture: 'e' } }, { scale: [1, 1] });
  const toInput = (d: TextureDesc, uvTransform: TextureUvTransform): TextureInput => ({ ...generateTexture(d), uvTransform });
  const twin = buildSceneCopy({
    meshes: [{ positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1]), indices: new Uint32Array([0, 1, 2]), normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]) }],
    instances: [],
    materials: [{ baseColorTexture: 0, emissionTexture: 1 }],
    textures: [toInput(baseDesc, Mbase), toInput(emisDesc, Memis)],
    options: { textures: { mips: 'cpu' } },
  }).textures!;
  const half = HEIGHT * Math.tan((FOV * Math.PI) / 360);
  const uvOf = (px: number, py: number): [number, number] => {
    const x = (2 * px / SIZE - 1) * half;
    const z = (2 * py / SIZE - 1) * half;
    return [x / QUAD + 0.5, z / QUAD + 0.5]; // MeshDesc quad uv: u = x / size + 1/2, v = z / size + 1/2
  };
  const radiance = (u: number, v: number): [number, number, number] => {
    const b = sampleSceneTexture(twin, 0, u, v);
    const e = sampleSceneTexture(twin, 1, u, v);
    const cos = l[1];
    return [0, 1, 2].map((k) => emissive * (e[k] as number) + ((b[k] as number) / Math.PI) * E * cos) as [number, number, number];
  };
  for (const scheduler of ['megakernel', 'wavefront'] as const) {
    const img = await render(scene, spp, scheduler);
    let flat = 0;
    let worst = 0;
    let bad = 0;
    for (let j = 0; j < SIZE; j++) {
      for (let i = 0; i < SIZE; i++) {
        const c = radiance(...uvOf(i + 0.5, j + 0.5));
        let isFlat = true;
        for (const [dx, dy] of [[0, 0], [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]] as const) {
          const q = radiance(...uvOf(i + 0.5 + dx, j + 0.5 + dy));
          if (Math.max(...q.map((v, k) => Math.abs(v - (c[k] as number)))) > 2e-4) isFlat = false;
        }
        if (!isFlat) continue;
        flat++;
        // 0.5% relative plus 2e-4 absolute: a dark channel (0.011) differs by the sRGB 8-bit decode of the hardware (8e-5).
        const dev = Math.max(...c.map((w, k) => Math.max(0, Math.abs((img[(j * SIZE + i) * 4 + k] as number) - w) - 2e-4) / Math.max(w, 1e-3)));
        worst = Math.max(worst, dev);
        if (dev > 5e-3) {
          bad++;
          note(`multi ${scheduler} pixel ${i},${j}: image ${Array.from(img.subarray((j * SIZE + i) * 4, (j * SIZE + i) * 4 + 3))} closed form ${c}`);
        }
      }
    }
    metrics[`multi_${scheduler}_flat_pixels`] = flat;
    metrics[`multi_${scheduler}_worst_rel_dev`] = worst;
    metrics[`multi_${scheduler}_mismatch`] = bad > 0 || flat < 200 ? 1 : 0;
    if (flat < 200) note(`multi ${scheduler}: only ${flat} flat pixels, the check is too weak`);
  }
  void srgbToLinear;
}

try {
  const args = getArgs();
  const count = numberArg(args, 'cases', 2000);
  const tol = numberArg(args, 'tol', 0.01);
  const spp = numberArg(args, 'spp', 16);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const device = await adapter.requestDevice();
  deviceErrors = watchDevice(device);
  await checkLookups(device, count, tol);
  await drainDevice(device);
  await checkAB(spp);
  await checkMulti(spp);

  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'texture-transform-check', renderer: 'ours', config: { cases: count, tol, spp }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`texture-transform-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
