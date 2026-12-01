/**
 * texture-texcoord-check (P1.4c1): the second uv set per texture slot (`TextureInput.texCoord` 1, glTF `texCoord`). Correctness only, no timing.
 *
 *  1. Surface + lookups: `rtSurface` on hand-made hits of a scene with two meshes that carry a second uv set (one mirrored) and one that does not,
 *     under rotated instance transforms, against the CPU twins (`readSurfaceFromTable`, `triangleTextureFrame`, `uvFrameMatrix`, `sampleSceneTexture`,
 *     `textureLod`): the uv and uv1 at the hit, the second set's density ratio and frame matrix (`rtUv1`, `rtUv1Frame`), and the lookups of four slots
 *     (set 0 colour, set 1 metallic-roughness with a uv transform, set 1 normal map, set 1 emission) with their level of detail. Hardware filtering has
 *     8-bit weights: 0.01 absolute.
 *  2. A/B, set 1 against set 0: a plane whose texture reads `uv1` (= the file uvs times a rotation + scale M) must equal the plane whose ONLY uvs are M times the
 *     file uvs and whose texture reads set 0, whole image, per pixel, on both schedulers: base colour; base colour + a tangent-space normal map (where the frame
 *     turn from set 1 into set 0 is exact for a conformal M). Control: the same normal map read from set 0 gives a different picture.
 *  3. Two slots on two different uv sets of one material (colour on set 0, emission on set 1 with its own mapping), closed form at the pixels whose footprint lies
 *     in one checker cell: radiance = emissive * twin(emission, uv1) + twin(base, uv0) / pi * E * cos.
 *
 * Args: cases=2000  tol=0.01  spp=16
 */
import {
  buildSceneCopy,
  detectCaps,
  readSurfaceFromTable,
  requestDeviceForCaps,
  rtModuleWgsl,
  rtPackSceneAccess,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  sampleSceneTexture,
  textureLod,
  triangleTextureFrame,
  uploadSceneCopy,
  uvFrameMatrix,
  uvTransformMagnification,
  uvTransformMatrix,
  f32Bits,
  SURFACE,
  type SceneCopyInput,
  type TextureInput,
  type TextureUvTransform,
} from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { generateTexture } from '../scenes/textures.ts';
import type { SceneDesc, TextureDesc } from '../scenes/schema.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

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

// ---- 1. surface + lookups -------------------------------------------------------------------------------------------------

function randomTexture(rand: () => number, w: number, h: number, colorSpace: 'srgb' | 'linear', label: string, extra: Partial<TextureInput> = {}): TextureInput {
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < data.length; i++) data[i] = Math.floor(rand() * 256);
  return { width: w, height: h, data, colorSpace, wrap: 'repeat', label, ...extra };
}

/** A grid of n x n quads in the xz plane (y = 0), normal +y, with the uv maps `uv0` and (optionally) `uv1` of the plane coordinates. */
function gridMesh(n: number, uv0: (x: number, z: number) => [number, number], uv1?: (x: number, z: number) => [number, number]) {
  const positions: number[] = [];
  const uvs: number[] = [];
  const uvs1: number[] = [];
  const indices: number[] = [];
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const x = (2 * i) / n - 1;
      const z = (2 * j) / n - 1;
      positions.push(x, 0, z);
      uvs.push(...uv0(x, z));
      if (uv1) uvs1.push(...uv1(x, z));
    }
  }
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * (n + 1) + i;
      indices.push(a, a + n + 2, a + 1, a, a + n + 1, a + n + 2);
    }
  }
  const normals = new Float32Array(positions.length / 3 * 3);
  for (let v = 0; v < positions.length / 3; v++) normals[v * 3 + 1] = 1;
  return { positions: new Float32Array(positions), normals, indices: new Uint32Array(indices), uvs: new Float32Array(uvs), ...(uv1 ? { uvs1: new Float32Array(uvs1) } : {}) };
}

/** Column-major object-to-world: uniform scale `s`, a rotation about y by `a`, then a fixed tilt about x (0.5 rad) so no frame is axis aligned, then `t`. */
const rotY = (a: number, t: [number, number, number], s = 1): number[] => {
  const c = Math.cos(a) * s;
  const n = Math.sin(a) * s;
  const ry = [[c, 0, n], [0, s, 0], [-n, 0, c]];
  const rx = [[1, 0, 0], [0, Math.cos(0.5), -Math.sin(0.5)], [0, Math.sin(0.5), Math.cos(0.5)]];
  const m = (row: number, col: number): number => (rx[row] as number[]).reduce((sum, v, k) => sum + v * (ry[k] as number[])[col]!, 0);
  return [m(0, 0), m(1, 0), m(2, 0), 0, m(0, 1), m(1, 1), m(2, 1), 0, m(0, 2), m(1, 2), m(2, 2), 0, t[0], t[1], t[2], 1];
};

const L_OUT = 48;

async function checkSurface(count: number, tol: number): Promise<void> {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'texture-texcoord-check' });
  deviceErrors = watchDevice(device);
  const rand = rng(77);
  const rot = (a: number) => (x: number, z: number): [number, number] => [Math.cos(a) * x * 0.9 - Math.sin(a) * z * 0.9 + 0.3, Math.sin(a) * x * 0.9 + Math.cos(a) * z * 0.9 - 0.2];
  const uv0 = (x: number, z: number): [number, number] => [0.4 * x + 0.5, 0.4 * z + 0.5];
  const xf = uvTransformMatrix([0.15, -0.1], 0.5, [1.5, 1.5]);
  const textures: TextureInput[] = [
    randomTexture(rand, 64, 64, 'srgb', 'colour (set 0)'),
    randomTexture(rand, 100, 60, 'linear', 'mr (set 1, transformed)', { texCoord: 1, uvTransform: xf, wrap: 'clamp' }),
    randomTexture(rand, 32, 32, 'linear', 'normal (set 1)', { texCoord: 1, wrap: 'mirror' }),
    randomTexture(rand, 64, 64, 'srgb', 'emission (set 1)', { texCoord: 1 }),
  ];
  const mirrorUv1 = (x: number, z: number): [number, number] => {
    const [u, v] = rot(-0.7)(x, z);
    return [-u, v];
  };
  const input: SceneCopyInput = {
    meshes: [gridMesh(3, uv0, rot(0.9)), gridMesh(2, uv0), gridMesh(3, uv0, mirrorUv1)],
    instances: [
      { meshIndex: 0, instanceIndex: 0, objectToWorld: rotY(0.4, [0.5, 0.2, -0.3]), material: 0 },
      { meshIndex: 1, instanceIndex: 1, objectToWorld: rotY(-1.1, [-1, 0.5, 0.4], 1.7), material: 0 },
      { meshIndex: 2, instanceIndex: 2, objectToWorld: rotY(2.2, [0.1, -0.4, 0.9], 0.6), material: 0 },
    ],
    materials: [{ baseColor: [0.8, 0.6, 0.4], specularRoughness: 0.7, metalness: 0.9, emissionColor: [1, 2, 3], baseColorTexture: 0, roughnessMetalTexture: 1, normalTexture: 2, emissionTexture: 3 }],
    textures,
  };
  const copy = buildSceneCopy(input);
  if (!copy.textureLayout?.uvSets || !copy.layout.uvs1) throw new Error('texture-texcoord-check: the scene copy has no second uv set');
  const twin = buildSceneCopy({ ...input, options: { textures: { mips: 'cpu' } } }).textures!;
  const packing = 'packed' as const;
  const gpuScene = uploadSceneCopy(device, copy, { label: 'texture-texcoord-check', packing });
  const KERNEL = /* wgsl */ `
struct TParams { count: u32, a: u32, b: u32, c: u32 }
@group(1) @binding(0) var<storage, read> tIn: array<u32>;
@group(1) @binding(1) var<storage, read_write> tOut: array<f32>;
@group(1) @binding(2) var<uniform> tParams: TParams;

@compute @workgroup_size(64)
fn tSet(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tParams.count) { return; }
    let q = id.x * 16u;
    let f = array<f32, 16>(
        bitcast<f32>(tIn[q]), bitcast<f32>(tIn[q + 1u]), bitcast<f32>(tIn[q + 2u]), bitcast<f32>(tIn[q + 3u]),
        bitcast<f32>(tIn[q + 4u]), bitcast<f32>(tIn[q + 5u]), bitcast<f32>(tIn[q + 6u]), 0.0,
        bitcast<f32>(tIn[q + 8u]), bitcast<f32>(tIn[q + 9u]), 0.0, 0.0,
        bitcast<f32>(tIn[q + 12u]), bitcast<f32>(tIn[q + 13u]), bitcast<f32>(tIn[q + 14u]), 0.0);
    let ray = RtRay(vec3f(f[0], f[1], f[2]), 0.0, vec3f(f[4], f[5], f[6]), 1.0e30);
    let hit = RtHit(f[3], tIn[q + 7u], tIn[q + 10u], tIn[q + 11u] != 0u, vec2f(f[8], f[9]), tIn[q + 15u], vec3f(f[12], f[13], f[14]), 0.0);
    let s = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_UV | RT_SURF_TEXFRAME);
    let o = id.x * ${L_OUT}u;
    tOut[o] = s.uv.x; tOut[o + 1u] = s.uv.y;
    tOut[o + 2u] = rtUv1.x; tOut[o + 3u] = rtUv1.y; tOut[o + 4u] = rtUv1.z;
    tOut[o + 5u] = rtUv1Frame.x; tOut[o + 6u] = rtUv1Frame.y; tOut[o + 7u] = rtUv1Frame.z; tOut[o + 8u] = rtUv1Frame.w;
    tOut[o + 9u] = s.uvDensity;
    let fp0 = 0.02 * s.uvDensity;
    for (var k = 0u; k < 4u; k++) {
        let r = rtTexRecord(k);
        let lod = rtTexLodOf(r, fp0);
        let t = rtTexSampleRecord(r, s.uv, lod);
        let b = o + 10u + k * 5u;
        tOut[b] = lod; tOut[b + 1u] = t.x; tOut[b + 2u] = t.y; tOut[b + 3u] = t.z; tOut[b + 4u] = t.w;
    }
    let m = rtApplyMaterialTextures(rtMaterial(0u), s.uv, fp0);
    tOut[o + 30u] = m.baseColor.x; tOut[o + 31u] = m.baseColor.y; tOut[o + 32u] = m.baseColor.z; tOut[o + 33u] = m.specularRoughness; tOut[o + 34u] = m.metalness;
    tOut[o + 35u] = m.emissionColor.x; tOut[o + 36u] = m.emissionColor.y; tOut[o + 37u] = m.emissionColor.z;
}
`;
  const code = rtModuleWgsl(caps, { scene: { slot: { group: 2, firstBinding: 0 }, layout: copy.layout, textures: copy.textureLayout, packing } }) + rtPackSceneAccess(KERNEL);
  const module = device.createShaderModule({ label: 'texture-texcoord-check', code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(`WGSL (texture-texcoord-check) failed to compile:\n${errors.slice(0, 10).map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
  const sceneLayout = device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries(0, copy.textureLayout, packing) });
  const ioLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  });
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries: [] }), ioLayout, sceneLayout] }), compute: { module, entryPoint: 'tSet' } });

  // Hits: random triangles and barycentrics of the three instances; the ray only supplies the (unused) position.
  const worldOf = (instance: number, vertex: number): [number, number, number] => {
    const mesh = input.meshes[instance]!;
    const m = input.instances[instance]!.objectToWorld;
    const p = [mesh.positions[vertex * 3]!, mesh.positions[vertex * 3 + 1]!, mesh.positions[vertex * 3 + 2]!];
    return [0, 1, 2].map((r) => m[r]! * p[0]! + m[4 + r]! * p[1]! + m[8 + r]! * p[2]! + m[12 + r]!) as [number, number, number];
  };
  const hits: { instance: number; triangle: number; bary: [number, number]; normal: [number, number, number] }[] = [];
  const words = new Uint32Array(count * 16);
  for (let i = 0; i < count; i++) {
    const instance = i % 3;
    const mesh = input.meshes[instance]!;
    const triangles = mesh.indices!.length / 3;
    const triangle = Math.floor(rand() * triangles);
    const b: [number, number] = [Math.fround(rand() * 0.5), Math.fround(rand() * 0.5)];
    const ids = [0, 1, 2].map((k) => mesh.indices![triangle * 3 + k]!);
    const [p0, p1, p2] = ids.map((id) => worldOf(instance, id)) as [number, number, number][];
    const e1 = [p1![0] - p0![0], p1![1] - p0![1], p1![2] - p0![2]];
    const e2 = [p2![0] - p0![0], p2![1] - p0![1], p2![2] - p0![2]];
    const c = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
    const cl = Math.hypot(c[0]!, c[1]!, c[2]!);
    const normal = c.map((v) => Math.fround(v / cl)) as [number, number, number];
    hits.push({ instance, triangle, bary: b, normal });
    words.set([f32Bits(0), f32Bits(1), f32Bits(0), f32Bits(1), f32Bits(0), f32Bits(-1), f32Bits(0), instance, f32Bits(b[0]), f32Bits(b[1]), triangle, 1, f32Bits(normal[0]), f32Bits(normal[1]), f32Bits(normal[2]), 0], i * 16);
  }
  const mk = (size: number, usage: number) => device.createBuffer({ size: Math.max(16, size), usage });
  const inBuf = mk(words.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(inBuf, 0, words);
  const outBuf = mk(count * L_OUT * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const read = mk(count * L_OUT * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  const params = mk(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(params, 0, new Uint32Array([count, 0, 0, 0]));
  const io = device.createBindGroup({ layout: ioLayout, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }, { binding: 2, resource: { buffer: params } }] });
  const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: rtSceneCopyBindGroupEntries(gpuScene) });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(1, io);
  pass.setBindGroup(2, sceneGroup);
  pass.dispatchWorkgroups(Math.ceil(count / 64));
  pass.end();
  encoder.copyBufferToBuffer(outBuf, 0, read, 0, count * L_OUT * 4);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(read.getMappedRange().slice(0));
  read.unmap();

  const worst = { uv: 0, uv1: 0, ratio: 0, frame: 0, lod: 0, sample: 0, material: 0 };
  const bad = { uv: 0, uv1: 0, ratio: 0, frame: 0, lod: 0, sample: 0, material: 0 };
  const track = (what: keyof typeof worst, err: number, limit: number, text: () => string) => {
    worst[what] = Math.max(worst[what], err);
    if (err > limit) {
      bad[what]++;
      note(`${what}: ${text()}`);
    }
  };
  const material = copy.materials[0]!;
  hits.forEach((h, i) => {
    const g = out.subarray(i * L_OUT, i * L_OUT + L_OUT);
    const hasSet = h.instance !== 1;
    const mesh = input.meshes[h.instance]!;
    const cpu = readSurfaceFromTable(copy.surface, { t: 1, instance: h.instance, triangle: h.triangle, barycentrics: h.bary, frontFace: true, material: 0, normal: h.normal }, { origin: [0, 1, 0], direction: [0, -1, 0] }, SURFACE.ALL);
    const tag = `instance ${h.instance} tri ${h.triangle}`;
    track('uv', Math.max(Math.abs((g[0] as number) - cpu.uv[0]), Math.abs((g[1] as number) - cpu.uv[1])), 5e-6, () => `${tag}: gpu ${g[0]},${g[1]} cpu ${cpu.uv}`);
    const cpuUv1 = cpu.uv1 as [number, number];
    track('uv1', Math.max(Math.abs((g[2] as number) - cpuUv1[0]), Math.abs((g[3] as number) - cpuUv1[1])), 5e-6, () => `${tag}: gpu ${g[2]},${g[3]} cpu ${cpuUv1}`);
    // The frame twins: densities and tangents from the world triangle of each set.
    const ids = [0, 1, 2].map((k) => mesh.indices![h.triangle * 3 + k]!);
    const P = ids.map((id) => worldOf(h.instance, id));
    const uvOf = (set: 'uvs' | 'uvs1', id: number): number[] => {
      const arr = (set === 'uvs1' && hasSet ? mesh.uvs1 : mesh.uvs)!;
      return [arr[id * 2]!, arr[id * 2 + 1]!];
    };
    const f0 = triangleTextureFrame(P[0]!, P[1]!, P[2]!, uvOf('uvs', ids[0]!), uvOf('uvs', ids[1]!), uvOf('uvs', ids[2]!));
    const f1 = triangleTextureFrame(P[0]!, P[1]!, P[2]!, uvOf('uvs1', ids[0]!), uvOf('uvs1', ids[1]!), uvOf('uvs1', ids[2]!));
    const ratio = hasSet ? f1.uvDensity / f0.uvDensity : 1;
    track('ratio', Math.abs((g[4] as number) / ratio - 1), 2e-3, () => `${tag}: gpu ${g[4]} cpu ${ratio}`);
    const frame = hasSet ? uvFrameMatrix(h.normal, f0, f1) : ([1, 0, 0, 1] as [number, number, number, number]);
    track('frame', Math.max(...frame.map((v, k) => Math.abs((g[5 + k] as number) - v))), 5e-3, () => `${tag}: gpu ${Array.from(g.subarray(5, 9))} cpu ${frame}`);
    const fp0 = 0.02 * (g[9] as number);
    const slotTwin = (k: number) => {
      const slot = twin.slots[k]!;
      const mag = slot.uvTransform ? uvTransformMagnification(slot.uvTransform) : 1;
      const lod = textureLod(slot.width, slot.height, fp0 * (slot.texCoord === 1 ? ratio : 1), mag);
      return { lod, texel: sampleSceneTexture(twin, k, cpu.uv[0], cpu.uv[1], lod, { uv: cpuUv1, frame }) };
    };
    const texels: number[][] = [];
    for (let k = 0; k < 4; k++) {
      const s = slotTwin(k);
      texels.push(s.texel);
      const b = 10 + k * 5;
      track('lod', Math.abs((g[b] as number) - s.lod), 2e-3, () => `${tag} slot ${k}: gpu ${g[b]} cpu ${s.lod}`);
      track('sample', Math.max(...s.texel.map((v, c) => Math.abs((g[b + 1 + c] as number) - v))), tol, () => `${tag} slot ${k}: gpu ${Array.from(g.subarray(b + 1, b + 5))} cpu ${s.texel}`);
    }
    const want = [...material.baseColor.map((v, c) => v * (texels[0]![c] as number)), material.specularRoughness * (texels[1]![1] as number), material.metalness * (texels[1]![2] as number), ...material.emissionColor.map((v, c) => v * (texels[3]![c] as number))];
    track('material', Math.max(...want.map((v, c) => Math.abs((g[30 + c] as number) - v))), 3 * tol, () => `${tag}: gpu ${Array.from(g.subarray(30, 38))} cpu ${want}`);
  });
  for (const k of Object.keys(worst) as (keyof typeof worst)[]) {
    metrics[`surface_${k}_max_err`] = worst[k];
    metrics[`surface_${k}_mismatch`] = bad[k];
  }
  metrics.surface_cases = count;
  gpuScene.destroy();
  await drainDevice(device);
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

function plane(name: string, textures: Record<string, TextureDesc>, materials: SceneDesc['materials'], uv: { scale: [number, number]; matrix?: TextureUvTransform }, uv1?: { scale: [number, number]; matrix?: TextureUvTransform }): SceneDesc {
  return {
    version: 1,
    name,
    purpose: 'Textured plane under a delta sun seen from straight above: texture slots on two uv sets (P1.4c1).',
    tier: 1,
    camera: { type: 'perspective', position: [0, HEIGHT, 0], target: [0, 0, 0], up: [0, 0, -1], yFovDeg: FOV },
    film: { width: SIZE, height: SIZE, filter: 'box' },
    integrator: { maxDepth: 1 },
    textures,
    materials,
    meshes: [{ name: 'plane', geometry: { type: 'quad', size: [QUAD, QUAD] }, material: 'm', uv, ...(uv1 ? { uv1 } : {}) }],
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
  const bad = !(relmse <= relMseLimit);
  metrics[`${name}_mismatch`] = bad ? 1 : 0;
  if (bad) note(`${name}: relMSE ${relmse} (limit ${relMseLimit}), max diff ${max}`);
}

const maxDiff = (a: Float32Array, b: Float32Array): number => {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs((a[i] as number) - (b[i] as number)));
  return d;
};

async function checkAB(spp: number): Promise<void> {
  const M = uvTransformMatrix([0.15, -0.3], 0.6, [1.6, 1.6]);
  const base = checker([200, 60, 40], [30, 160, 220], [250, 250, 20]);
  for (const scheduler of ['megakernel', 'wavefront'] as const) {
    {
      const mat = (): SceneDesc['materials'] => ({ m: { type: 'pbr', baseColor: [1, 1, 1], roughness: 1, metalness: 0, baseColorTexture: 'c' } });
      const set1 = await render(plane('tc-ab-base-set1', { c: { ...base, texCoord: 1 } }, mat(), { scale: [1, 1] }, { scale: [1, 1], matrix: M }), spp, scheduler);
      const set0 = await render(plane('tc-ab-base-set0', { c: base }, mat(), { scale: [1, 1], matrix: M }), spp, scheduler);
      compare(`ab_base_${scheduler}`, set1, set0, 1e-10);
      const control = await render(plane('tc-ab-base-control', { c: base }, mat(), { scale: [1, 1] }), spp, scheduler);
      metrics[`ab_base_${scheduler}_control_diff`] = maxDiff(control, set1);
      if (!(metrics[`ab_base_${scheduler}_control_diff`]! > 0.05)) {
        metrics[`ab_base_${scheduler}_control_mismatch`] = 1;
        note(`ab_base_${scheduler}: set 0 and set 1 pictures are alike: the check cannot fail`);
      }
    }
    {
      const mat = (): SceneDesc['materials'] => ({ m: { type: 'pbr', baseColor: [1, 1, 1], roughness: 1, metalness: 0, baseColorTexture: 'c', normalTexture: 'n' } });
      const set1 = await render(plane('tc-ab-normal-set1', { c: { ...base, texCoord: 1 }, n: { ...bumps, texCoord: 1 } }, mat(), { scale: [1, 1] }, { scale: [1, 1], matrix: M }), spp, scheduler);
      const set0 = await render(plane('tc-ab-normal-set0', { c: base, n: bumps }, mat(), { scale: [1, 1], matrix: M }), spp, scheduler);
      compare(`ab_normal_${scheduler}`, set1, set0, 1e-4);
      // Control: the normal map read from set 0 (its bumps unrotated) under the same set-1 colour is a different picture.
      const wrong = await render(plane('tc-ab-normal-wrong', { c: { ...base, texCoord: 1 }, n: bumps }, mat(), { scale: [1, 1] }, { scale: [1, 1], matrix: M }), spp, scheduler);
      metrics[`ab_normal_${scheduler}_control_diff`] = maxDiff(wrong, set1);
      if (!(metrics[`ab_normal_${scheduler}_control_diff`]! > 0.01)) {
        metrics[`ab_normal_${scheduler}_control_mismatch`] = 1;
        note(`ab_normal_${scheduler}: normal map on the wrong set gives the same picture (${metrics[`ab_normal_${scheduler}_control_diff`]}): the check cannot fail`);
      }
    }
  }
}

async function checkMulti(spp: number): Promise<void> {
  const l = lightToward();
  const Mem = uvTransformMatrix([-0.3, 0.05], -0.9, [1.5, 3]);
  const baseDesc = checker([200, 60, 40], [30, 160, 220], [250, 250, 20]);
  const emisDesc = checker([255, 128, 10], [10, 128, 255], [255, 255, 255], 6);
  const emissive = 0.5;
  const scene = plane('tc-multi', { c: baseDesc, e: { ...emisDesc, texCoord: 1 } }, { m: { type: 'pbr', baseColor: [1, 1, 1], roughness: 1, metalness: 0, emissive: [emissive, emissive, emissive], baseColorTexture: 'c', emissiveTexture: 'e' } }, { scale: [1, 1] }, { scale: [1, 1], matrix: Mem });
  const toInput = (d: TextureDesc, texCoord?: 1): TextureInput => ({ ...generateTexture(d), ...(texCoord ? { texCoord } : {}) });
  const twin = buildSceneCopy({
    meshes: [{ positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1]), indices: new Uint32Array([0, 1, 2]), normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]) }],
    instances: [],
    materials: [{ baseColorTexture: 0, emissionTexture: 1 }],
    textures: [toInput(baseDesc), toInput(emisDesc, 1)],
    options: { textures: { mips: 'cpu' } },
  }).textures!;
  const half = HEIGHT * Math.tan((FOV * Math.PI) / 360);
  const uvOf = (px: number, py: number): [number, number] => {
    const x = (2 * px / SIZE - 1) * half;
    const z = (2 * py / SIZE - 1) * half;
    return [x / QUAD + 0.5, z / QUAD + 0.5]; // MeshDesc quad uv: u = x / size + 1/2, v = z / size + 1/2
  };
  const radiance = (u: number, v: number): [number, number, number] => {
    const [u1, v1] = [Mem[0] * u + Mem[1] * v + Mem[2], Mem[3] * u + Mem[4] * v + Mem[5]];
    const b = sampleSceneTexture(twin, 0, u, v);
    const e = sampleSceneTexture(twin, 1, u, v, 0, { uv: [u1, v1] });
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
}

try {
  const args = getArgs();
  const count = numberArg(args, 'cases', 2000);
  const tol = numberArg(args, 'tol', 0.01);
  const spp = numberArg(args, 'spp', 16);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  await checkSurface(count, tol);
  await checkAB(spp);
  await checkMulti(spp);

  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'texture-texcoord-check', renderer: 'ours', config: { cases: count, tol, spp }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`texture-texcoord-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
