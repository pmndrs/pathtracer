/**
 * tex-lod-check (issue #52, V885-V889): ray-cone curvature spread and elliptical (anisotropic) texture footprints. Correctness first, then a quality A/B. Timing is best effort only.
 *
 * check=footprint  The WGSL against the TypeScript twins, on random triangles of a stretched / rotated plane and of spheres (module built with `texFilter` `taps` and `grad`):
 *     - `rtSurface` dp/du, dp/dv (uvJacobian) against the 2x2 solve of the world triangle;
 *     - `rtTexSetFootprint` (the footprint ellipse) against `coneFootprintUv` (the plane at a known grazing angle is a case of it: major w / cos along the trace, minor w);
 *     - `rtSurfaceCurvature` against `triangleMeanCurvature` (a sphere of radius R reads 1/R);
 *     - the `taps` lookup against `sampleAnisoTaps` (8-bit filter weights: 1e-2), the `grad` lookup of a SOLID texture (a hardware anisotropic sampler with a bad resource reads black).
 * check=ab  1-spp-per-frame texture lookups against a 4096 spp level-0 (box filtered by the pixel jitter) reference, mean over hashed seeds, on
 *     - `plane`: an emissive checker floor seen at grazing angles (isotropic cone vs aniso grad / taps);
 *     - `mirror`: a smooth mirror ball reflecting that floor (isotropic cone vs curvature spread, + aniso).
 *   Emission only (no shading noise): the pixel is the filtered texel, so the error is the filter's (blur bias, jitter noise), nothing else. Per variant: mean over K frames of the
 *   masked per-frame relMSE and of the LDR-FLIP (8 frames), relMSE of the K-frame mean split into noise (per-pixel variance / K) and bias, ms per frame (best effort).
 *   A control pair (the `cone` variant on a second seed set) must read about 1 against itself.
 *
 * check=sched  megakernel vs wavefront per pixel with curvature + aniso on (also on a plane whose texture carries a `uvTransform`: the gradient goes through its linear part).
 *
 * Args: check=footprint,sched,ab scales=1,0.5,0.25,0.125 (cone scales swept per variant)  cases=1500 (footprint)  frames=32  spp=4096 (reference)  w=192 h=144  scenes=plane,mirror,plane-xf  variants=lod0,cone,... (names below)  upload=1 (PFMs: reference, mean image per variant)
 */
import {
  buildSceneCopy,
  coneFootprintUv,
  detectCaps,
  f32Bits,
  anisoTapPlan,
  requestDeviceForCaps,
  rtModuleWgsl,
  rtPackSceneAccess,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  sampleAnisoTaps,
  textureLod,
  triangleMeanCurvature,
  uploadSceneCopy,
  type SceneCopyInput,
  type TextureInput,
} from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, uploadImage, watchDevice } from '../runner/page-client.ts';
import { compose, translation } from '../scenes/geometry.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { flipLdr } from '../metrics/flip.ts';
import { REL_MSE_EPS } from '../metrics/metrics.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const notes: Record<string, unknown> = {};
const note = (m: string) => {
  if (problems.length < 25) problems.push(m);
};

/** lowbias32 (`rtHash32`): consecutive small seeds give correlated images (X-seed), so every mean test hashes them. */
const hashSeed = (v: number): number => {
  let x = v >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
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

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / l, a[1] / l, a[2] / l];
};

// ---- check=footprint -------------------------------------------------------------------------------------------------------------

/** A grid of n x n quads in the xz plane (y = 0), normal +y, with uv map `uv`. */
function gridMesh(n: number, uv: (x: number, z: number) => [number, number]) {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const x = (2 * i) / n - 1;
      const z = (2 * j) / n - 1;
      positions.push(x, 0, z);
      uvs.push(...uv(x, z));
    }
  }
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * (n + 1) + i;
      indices.push(a, a + n + 2, a + 1, a, a + n + 1, a + n + 2);
    }
  }
  const normals = new Float32Array((positions.length / 3) * 3);
  for (let v = 0; v < positions.length / 3; v++) normals[v * 3 + 1] = 1;
  return { positions: new Float32Array(positions), normals, indices: new Uint32Array(indices), uvs: new Float32Array(uvs) };
}

/** A unit UV sphere with outward vertex normals. */
function sphereMesh(slices: number, stacks: number) {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  for (let j = 0; j <= stacks; j++) {
    const phi = (Math.PI * j) / stacks;
    for (let i = 0; i <= slices; i++) {
      const th = (2 * Math.PI * i) / slices;
      positions.push(Math.sin(phi) * Math.cos(th), Math.cos(phi), Math.sin(phi) * Math.sin(th));
      uvs.push(i / slices, j / stacks);
    }
  }
  for (let j = 0; j < stacks; j++) {
    for (let i = 0; i < slices; i++) {
      const a = j * (slices + 1) + i;
      const b = a + slices + 1;
      if (j > 0) indices.push(a, a + 1, b);
      if (j < stacks - 1) indices.push(a + 1, b + 1, b);
    }
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(positions), indices: new Uint32Array(indices), uvs: new Float32Array(uvs) };
}

/** Column-major object to world: uniform scale `s`, rotation about y by `a`, a tilt about x by `tilt`, translation `t`. */
const xform = (a: number, tilt: number, t: V3, s: number): number[] => {
  const c = Math.cos(a) * s;
  const n = Math.sin(a) * s;
  const ry = [[c, 0, n], [0, s, 0], [-n, 0, c]];
  const rx = [[1, 0, 0], [0, Math.cos(tilt), -Math.sin(tilt)], [0, Math.sin(tilt), Math.cos(tilt)]];
  const m = (row: number, col: number): number => (rx[row] as number[]).reduce((sum, v, k) => sum + v * (ry[k] as number[])[col]!, 0);
  return [m(0, 0), m(1, 0), m(2, 0), 0, m(0, 1), m(1, 1), m(2, 1), 0, m(0, 2), m(1, 2), m(2, 2), 0, t[0], t[1], t[2], 1];
};

function randomTexture(rand: () => number, w: number, h: number, extra: Partial<TextureInput> = {}): TextureInput {
  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < data.length; i++) data[i] = Math.floor(rand() * 256);
  return { width: w, height: h, data, colorSpace: 'linear', wrap: 'repeat', ...extra };
}

const L_IN = 20;
const L_OUT = 32;

async function checkFootprint(count: number, tol: number): Promise<void> {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'tex-lod-check' });
  deviceErrors = watchDevice(device);
  const rand = rng(52);
  const stretched = (x: number, z: number): [number, number] => [0.9 * x + 0.5, 0.15 * z + 0.3 + 0.2 * x]; // anisotropic and skewed: the exact 2x2 inverse matters
  const textures: TextureInput[] = [randomTexture(rand, 256, 256, { colorSpace: 'srgb' }), { width: 64, height: 64, data: new Uint8Array(64 * 64 * 4).fill(0).map((_, i) => (i % 4 === 3 ? 255 : 150)), colorSpace: 'linear', wrap: 'repeat' }];
  const input: SceneCopyInput = {
    meshes: [gridMesh(4, stretched), sphereMesh(24, 12), sphereMesh(16, 8)],
    instances: [
      { meshIndex: 0, instanceIndex: 0, objectToWorld: xform(0.4, 0.5, [0.5, 0.2, -0.3], 1.3), material: 0 },
      { meshIndex: 1, instanceIndex: 1, objectToWorld: xform(-1.1, 0.3, [-1, 0.5, 0.4], 0.5), material: 0 },
      { meshIndex: 2, instanceIndex: 2, objectToWorld: xform(2.2, -0.2, [0.1, -0.4, 0.9], 4), material: 0 },
    ],
    materials: [{ baseColor: [1, 1, 1], specularRoughness: 0.7, metalness: 0, baseColorTexture: 0, normalTexture: 1 }],
    textures,
  };
  const copy = buildSceneCopy({ ...input, options: { textures: { mips: 'cpu' } } }); // the CPU chain: the twin and the GPU read the same levels
  const packing = 'packed' as const;
  const stats: Record<string, number> = {};
  const track = (key: string, err: number, limit: number, text: () => string) => {
    stats[key] = Math.max(stats[key] ?? 0, err);
    stats[`${key}_bad`] = (stats[`${key}_bad`] ?? 0) + (err > limit ? 1 : 0);
    if (err > limit) note(`${key}: ${text()}`);
  };

  const KERNEL = /* wgsl */ `
struct TParams { count: u32, a: u32, b: u32, c: u32 }
@group(1) @binding(0) var<storage, read> tIn: array<u32>;
@group(1) @binding(1) var<storage, read_write> tOut: array<f32>;
@group(1) @binding(2) var<uniform> tParams: TParams;

@compute @workgroup_size(64)
fn tCheck(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tParams.count) { return; }
    let q = id.x * ${L_IN}u;
    let f = array<f32, 16>(
        bitcast<f32>(tIn[q]), bitcast<f32>(tIn[q + 1u]), bitcast<f32>(tIn[q + 2u]), bitcast<f32>(tIn[q + 3u]),
        bitcast<f32>(tIn[q + 4u]), bitcast<f32>(tIn[q + 5u]), bitcast<f32>(tIn[q + 6u]), 0.0,
        bitcast<f32>(tIn[q + 8u]), bitcast<f32>(tIn[q + 9u]), 0.0, 0.0,
        bitcast<f32>(tIn[q + 12u]), bitcast<f32>(tIn[q + 13u]), bitcast<f32>(tIn[q + 14u]), 0.0);
    let ray = RtRay(vec3f(f[0], f[1], f[2]), 0.0, vec3f(f[4], f[5], f[6]), 1.0e30);
    let hit = RtHit(f[3], tIn[q + 7u], tIn[q + 10u], tIn[q + 11u] != 0u, vec2f(f[8], f[9]), tIn[q + 15u], vec3f(f[12], f[13], f[14]), 0.0);
    let s = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_UV | RT_SURF_TEXFRAME);
    let w = bitcast<f32>(tIn[q + 16u]);
    let o = id.x * ${L_OUT}u;
    rtTexSetFootprint(w, hit.normal, ray.direction, s.dpdu, s.dpdv);
    tOut[o] = rtTexGrad.x; tOut[o + 1u] = rtTexGrad.y; tOut[o + 2u] = rtTexGrad.z; tOut[o + 3u] = rtTexGrad.w;
    tOut[o + 4u] = rtSurfaceCurvature(hit);
    tOut[o + 5u] = s.dpdu.x; tOut[o + 6u] = s.dpdu.y; tOut[o + 7u] = s.dpdu.z;
    tOut[o + 8u] = s.dpdv.x; tOut[o + 9u] = s.dpdv.y; tOut[o + 10u] = s.dpdv.z;
    tOut[o + 11u] = s.uv.x; tOut[o + 12u] = s.uv.y; tOut[o + 13u] = s.uvDensity;
    let fp = w * s.uvDensity / max(abs(dot(hit.normal, ray.direction)), 0.001);
    for (var k = 0u; k < 2u; k++) {
        let r = rtTexRecord(k);
        let lod = rtTexLodOf(r, fp);
        let t = rtTexSampleRecord(r, s.uv, lod);
        let b = o + 14u + k * 5u;
        tOut[b] = lod; tOut[b + 1u] = t.x; tOut[b + 2u] = t.y; tOut[b + 3u] = t.z; tOut[b + 4u] = t.w;
    }
}
`;

  const worldOf = (instance: number, vertex: number): V3 => {
    const mesh = input.meshes[instance]!;
    const m = input.instances[instance]!.objectToWorld;
    const p = [mesh.positions[vertex * 3]!, mesh.positions[vertex * 3 + 1]!, mesh.positions[vertex * 3 + 2]!];
    return [0, 1, 2].map((r) => m[r]! * p[0]! + m[4 + r]! * p[1]! + m[8 + r]! * p[2]! + m[12 + r]!) as V3;
  };
  const worldNormal = (instance: number, vertex: number): V3 => {
    const mesh = input.meshes[instance]!;
    const m = input.instances[instance]!.objectToWorld;
    const n = [mesh.normals![vertex * 3]!, mesh.normals![vertex * 3 + 1]!, mesh.normals![vertex * 3 + 2]!];
    return norm([0, 1, 2].map((r) => m[r]! * n[0]! + m[4 + r]! * n[1]! + m[8 + r]! * n[2]!) as V3);
  };

  for (const aniso of ['taps', 'grad'] as const) {
    const gpuScene = uploadSceneCopy(device, copy, { label: `tex-lod-check ${aniso}`, packing, ...(aniso === 'grad' ? { textureAnisotropy: 16 } : {}) });
    const code = rtModuleWgsl(caps, { scene: { slot: { group: 2, firstBinding: 0 }, layout: copy.layout, textures: copy.textureLayout, packing, texFilter: { curvature: true, aniso, anisoMax: 8 } } }) + rtPackSceneAccess(KERNEL);
    const module = device.createShaderModule({ label: `tex-lod-check ${aniso}`, code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(`WGSL (tex-lod-check ${aniso}) failed to compile:\n${errors.slice(0, 10).map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n')}`);
    metrics[`module_bytes_${aniso}`] = code.length;
    const sceneLayout = device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries(0, copy.textureLayout, packing) });
    const ioLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries: [] }), ioLayout, sceneLayout] }), compute: { module, entryPoint: 'tCheck' } });

    const words = new Uint32Array(count * L_IN);
    const cases: { instance: number; triangle: number; bary: [number, number]; normal: V3; dir: V3; w: number; ids: number[] }[] = [];
    for (let i = 0; i < count; i++) {
      const instance = i % 3;
      const mesh = input.meshes[instance]!;
      const triangle = Math.floor(rand() * (mesh.indices!.length / 3));
      const b: [number, number] = [Math.fround(rand() * 0.5), Math.fround(rand() * 0.5)];
      const ids = [0, 1, 2].map((k) => mesh.indices![triangle * 3 + k]!);
      const P = ids.map((id) => worldOf(instance, id));
      let normal = norm(cross(sub(P[1]!, P[0]!), sub(P[2]!, P[0]!)));
      normal = normal.map((v) => Math.fround(v)) as V3;
      // A direction from the hemisphere of the normal, biased to grazing (cos 0.02 .. 1), random azimuth; `w` spans a pixel's cone from 1 mm to 3 cm.
      const cosT = Math.max(0.02, rand() ** 2);
      const sinT = Math.sqrt(1 - cosT * cosT);
      const az = 2 * Math.PI * rand();
      const t1 = norm(Math.abs(normal[0]) < 0.9 ? cross(normal, [1, 0, 0]) : cross(normal, [0, 1, 0]));
      const t2 = cross(normal, t1);
      const dir = norm([0, 1, 2].map((k) => -normal[k]! * cosT + sinT * (Math.cos(az) * t1[k]! + Math.sin(az) * t2[k]!)) as V3).map((v) => Math.fround(v)) as V3;
      const w = Math.fround(0.001 * 30 ** rand());
      cases.push({ instance, triangle, bary: b, normal, dir, w, ids });
      words.set([f32Bits(0), f32Bits(1), f32Bits(0), f32Bits(1), f32Bits(dir[0]), f32Bits(dir[1]), f32Bits(dir[2]), instance, f32Bits(b[0]), f32Bits(b[1]), triangle, 1, f32Bits(normal[0]), f32Bits(normal[1]), f32Bits(normal[2]), 0, f32Bits(w), 0, 0, 0], i * L_IN);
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

    const pre = `${aniso}_`;
    let tapsHist = 0;
    cases.forEach((c, i) => {
      const g = out.subarray(i * L_OUT, i * L_OUT + L_OUT);
      const mesh = input.meshes[c.instance]!;
      const P = c.ids.map((id) => worldOf(c.instance, id)) as [V3, V3, V3];
      const N = c.ids.map((id) => worldNormal(c.instance, id)) as [V3, V3, V3];
      const uv = c.ids.map((id) => [mesh.uvs![id * 2]!, mesh.uvs![id * 2 + 1]!]);
      const e1 = sub(P[1], P[0]);
      const e2 = sub(P[2], P[0]);
      const du1 = uv[1]![0]! - uv[0]![0]!, dv1 = uv[1]![1]! - uv[0]![1]!, du2 = uv[2]![0]! - uv[0]![0]!, dv2 = uv[2]![1]! - uv[0]![1]!;
      const det = du1 * dv2 - du2 * dv1;
      const tag = `case ${i} instance ${c.instance} tri ${c.triangle}`;
      if (!(Math.abs(det) > 1e-9)) return; // a degenerate uv triangle (the poles of the sphere): the shader leaves the footprint empty
      const dpdu = [0, 1, 2].map((k) => (e1[k]! * dv2 - e2[k]! * dv1) / det) as V3;
      const dpdv = [0, 1, 2].map((k) => (e2[k]! * du1 - e1[k]! * du2) / det) as V3;
      const lenU = Math.hypot(...dpdu);
      const lenV = Math.hypot(...dpdv);
      track(`${pre}dpdu`, Math.hypot(g[5]! - dpdu[0], g[6]! - dpdu[1], g[7]! - dpdu[2]) / lenU, 2e-3, () => `${tag}: gpu ${Array.from(g.subarray(5, 8))} cpu ${dpdu}`);
      track(`${pre}dpdv`, Math.hypot(g[8]! - dpdv[0], g[9]! - dpdv[1], g[10]! - dpdv[2]) / lenV, 2e-3, () => `${tag}: gpu ${Array.from(g.subarray(8, 11))} cpu ${dpdv}`);
      const twin = coneFootprintUv(c.w, c.normal, c.dir, dpdu, dpdv);
      if (twin) {
        const scale = Math.max(Math.hypot(twin[0], twin[1]), Math.hypot(twin[2], twin[3]));
        track(`${pre}footprint`, Math.max(...twin.map((v, k) => Math.abs((g[k] as number) - v))) / scale, 5e-3, () => `${tag}: gpu ${Array.from(g.subarray(0, 4))} cpu ${twin} (w ${c.w}, cos ${Math.abs(c.normal[0] * c.dir[0] + c.normal[1] * c.dir[1] + c.normal[2] * c.dir[2])})`);
        // The ellipse itself: major length w / cos in world metres, minor w (conformal maps only: instance 1 and 2 are spheres, the plane's uv is skewed so test its axes through dp/du, dp/dv)
        const world = (a: number, b: number): V3 => [0, 1, 2].map((k) => a * dpdu[k]! + b * dpdv[k]!) as V3;
        const major = world(twin[0], twin[1]);
        const minor = world(twin[2], twin[3]);
        const cosT = Math.abs(c.normal[0] * c.dir[0] + c.normal[1] * c.dir[1] + c.normal[2] * c.dir[2]);
        track(`${pre}ellipse_major`, Math.abs(Math.hypot(...major) / (c.w / Math.max(cosT, 1e-3)) - 1), 1e-9 + 1e-6, () => `${tag}: major ${Math.hypot(...major)} want ${c.w / cosT}`);
        track(`${pre}ellipse_minor`, Math.abs(Math.hypot(...minor) / c.w - 1), 1e-6, () => `${tag}: minor ${Math.hypot(...minor)} want ${c.w}`);
      }
      // Curvature from the world triangle; a sphere of radius R: 1/R.
      const kTwin = triangleMeanCurvature(P, N, true);
      track(`${pre}curvature`, Math.abs((g[4] as number) - kTwin) / Math.max(Math.abs(kTwin), 1e-3), 1e-3, () => `${tag}: gpu ${g[4]} cpu ${kTwin}`);
      if (c.instance === 1) track(`${pre}sphere_radius`, Math.abs((g[4] as number) * 0.5 - 1), 1e-3, () => `${tag}: curvature ${g[4]} for R 0.5 (every edge of a sphere reads exactly 1/R)`);
      // Lookups. slot 0 = random texture: GPU `taps` against the twin; `grad` is hardware: slot 1 = a SOLID texture reads the constant whichever filter.
      const fpIso = (c.w * (g[13] as number)) / Math.max(cosOf(c), 1e-3);
      const slot = twin && g[14] !== undefined ? 0 : 0;
      void slot;
      const gpuLod = g[14] as number;
      const lodTwin = textureLod(256, 256, fpIso);
      track(`${pre}lod`, Math.abs(gpuLod - lodTwin), 2e-3, () => `${tag}: gpu ${gpuLod} cpu ${lodTwin}`);
      const solid = Math.max(...[g[20], g[21], g[22]].map((v) => Math.abs((v as number) - 150 / 255)));
      track(`${pre}solid_texture`, solid, 1e-2, () => `${tag}: gpu ${Array.from(g.subarray(19, 24))} (a solid 150 texture reads 0.588)`);
      if (aniso === 'taps' && twin && fpIso > 0) {
        const gAxes: [number, number, number, number] = [g[0]!, g[1]!, g[2]!, g[3]!]; // the twin of the lookup plan takes the shader's own axes: the footprint was checked above
        const plan = anisoTapPlan(gAxes, 256, 256, 8);
        tapsHist += plan.taps > 1 ? 1 : 0;
        const t = sampleAnisoTaps(copy.textures!, 0, g[11]!, g[12]!, gAxes, 8);
        const lodOk = gpuLod > 0;
        const gpuT = [g[15]!, g[16]!, g[17]!, g[18]!];
        // 8 taps through the 8-bit hardware weights: 1e-2; near a ceil(pmax / pmin) boundary the shader and the twin may differ by one tap, counted, not failed on its own
        if (lodOk) track(`${pre}lookup`, Math.max(...t.map((v, k) => Math.abs(gpuT[k]! - v))), 2.5e-2, () => `${tag}: gpu ${gpuT} cpu ${t} taps ${plan.taps} lod ${plan.lod}`);
      }
    });
    stats[`${pre}multi_tap_cases`] = tapsHist;
    for (const [k, v] of Object.entries(stats)) if (k.startsWith(pre)) metrics[`footprint_${k}`] = v;
    metrics.footprint_cases = count;
    gpuScene.destroy();
  }
  const bad = Object.entries(stats).filter(([k]) => k.endsWith('_bad')).reduce((s, [, v]) => s + v, 0);
  metrics.footprint_bad_total = bad;
  if (bad > 0) note(`footprint: ${bad} cases over tolerance`);
  await drainDevice(device);

  function cosOf(c: { normal: V3; dir: V3 }): number {
    return Math.abs(c.normal[0] * c.dir[0] + c.normal[1] * c.dir[1] + c.normal[2] * c.dir[2]);
  }
}

// ---- check=ab --------------------------------------------------------------------------------------------------------------------

interface Variant { name: string; settings: Record<string, unknown> }
const VARIANTS: Variant[] = [
  { name: 'lod0', settings: {} },
  { name: 'cone', settings: { textureLod: 'cone' } },
  { name: 'cone-curv', settings: { textureLod: 'cone', textureFilter: { curvature: true } } },
  { name: 'cone-grad', settings: { textureLod: 'cone', textureFilter: { aniso: 'grad' } } },
  { name: 'cone-taps', settings: { textureLod: 'cone', textureFilter: { aniso: 'taps' } } },
  { name: 'cone-curv-grad', settings: { textureLod: 'cone', textureFilter: { curvature: true, aniso: 'grad' } } },
  { name: 'cone-curv-taps', settings: { textureLod: 'cone', textureFilter: { curvature: true, aniso: 'taps' } } },
];

type SceneKind = 'plane' | 'mirror' | 'plane-xf';

function abScene(kind: SceneKind, width: number, height: number): { scene: SceneDesc; mask: (x: number, y: number) => boolean } {
  const checker = { generator: 'checker' as const, ...(kind === 'plane-xf' ? { uvTransform: [0.8, 0.3, 0.1, -0.3, 0.9, 0.2] as [number, number, number, number, number, number] } : {}), cells: 16, a: [235, 235, 235] as [number, number, number], b: [25, 30, 60] as [number, number, number], width: 512, height: 512, colorSpace: 'srgb' as const };
  const camera = kind !== 'mirror'
    ? { type: 'perspective' as const, position: [0, 0.5, 0] as V3, target: [0, 0.15, -6] as V3, up: [0, 1, 0] as V3, yFovDeg: 40 }
    : { type: 'perspective' as const, position: [0, 1.0, 2.2] as V3, target: [0, 0.45, 0] as V3, up: [0, 1, 0] as V3, yFovDeg: 36 };
  const scene: SceneDesc = {
    version: 1,
    name: `tex-lod-${kind}`,
    purpose: 'tex-lod A/B: an emissive checker floor (no shading noise: the pixel is the filtered texel)' + (kind === 'mirror' ? ' reflected by a smooth mirror ball' : ' at grazing angles'),
    tier: 1,
    camera,
    film: { width, height, filter: 'box' },
    integrator: { maxDepth: kind !== 'mirror' ? 1 : 4 },
    textures: { floor: checker },
    materials: {
      floor: { type: 'pbr', baseColor: [0, 0, 0], roughness: 1, metalness: 0, emissive: [1, 1, 1], emissiveTexture: 'floor' },
      mirror: { type: 'conductor', eta: [0.15, 0.15, 0.15], k: [3.5, 3.5, 3.5], roughness: 0 },
    },
    meshes: [
      { name: 'floor', geometry: { type: 'quad', size: [60, 60] }, material: 'floor', uv: { scale: [12, 12] } },
      ...(kind === 'mirror' ? [{ name: 'ball', geometry: { type: 'sphere' as const, radius: 0.6, segments: 96, rings: 48 }, material: 'mirror', transform: compose(translation(0, 0.6, 0)) }] : []),
    ],
    lights: [],
    environment: { type: 'uniform', radiance: [0, 0, 0] },
  };
  // masks: below the horizon for the plane; a pinhole test against the ball (a slightly smaller radius: the limb is a sub-pixel question) for the mirror
  const f = norm(sub(camera.target, camera.position));
  const right = norm(cross(f, camera.up));
  const upv = cross(right, f);
  const th = Math.tan((camera.yFovDeg * Math.PI) / 360);
  const aspect = width / height;
  const dirOf = (x: number, y: number): V3 => {
    const nx = ((x + 0.5) / width) * 2 - 1;
    const ny = 1 - ((y + 0.5) / height) * 2;
    return norm([0, 1, 2].map((k) => f[k]! + right[k]! * nx * th * aspect + upv[k]! * ny * th) as V3);
  };
  const mask = kind !== 'mirror'
    ? (x: number, y: number) => dirOf(x, y)[1] < -0.012 // some rows under the horizon
    : (x: number, y: number) => {
        const d = dirOf(x, y);
        const oc = sub(camera.position as V3, [0, 0.6, 0]);
        const b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
        const r = 0.6 * 0.96;
        return b * b - (oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r * r) > 0;
      };
  return { scene, mask };
}

async function runAb(args: Record<string, string>): Promise<void> {
  const frames = numberArg(args, 'frames', 32);
  const refSpp = numberArg(args, 'spp', 4096);
  const W = numberArg(args, 'w', 192);
  const H = numberArg(args, 'h', 144);
  const scales = (args.scales ?? '1,0.5,0.25,0.125').split(',').map(Number);
  const flipFrames = Math.min(frames, numberArg(args, 'flipframes', 8));
  const upload = args.upload === '1';
  const sceneNames = (args.scenes ?? 'plane,mirror,plane-xf').split(',') as SceneKind[];
  const wanted = args.variants ? new Set(args.variants.split(',')) : null;
  const variants = VARIANTS.filter((v) => !wanted || wanted.has(v.name));

  const renderOnce = async (adapter: PtMegakernelAdapter, spp: number, seed: number): Promise<{ data: Float32Array; ms: number }> => {
    const t0 = performance.now();
    const r = await adapter.render({ spp, seed });
    return { data: Float32Array.from(r.image.data as ArrayLike<number>), ms: performance.now() - t0 };
  };

  for (const kind of sceneNames) {
    const { scene, mask } = abScene(kind, W, H);
    const px = W * H;
    const maskIdx: number[] = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask(x, y)) maskIdx.push(y * W + x);
    metrics[`${kind}_mask_pixels`] = maskIdx.length;
    if (maskIdx.length < 200) throw new Error(`${kind}: mask has only ${maskIdx.length} pixels (the camera model disagrees with the page's pinhole)`);

    // the reference: level-0 lookups, jitter-box-filtered at 4096 spp; a second one on other seeds is its noise floor
    const refAdapter = new PtMegakernelAdapter({ textureLod: 0, maxDepth: scene.integrator.maxDepth, sampler: 'owen-sobol' });
    await refAdapter.load(scene);
    const ref = (await renderOnce(refAdapter, refSpp, hashSeed(7001))).data;
    const ref2 = (await renderOnce(refAdapter, refSpp, hashSeed(7002))).data;
    refAdapter.dispose();

    const relMse = (test: Float32Array, truth: Float32Array): number => {
      let s = 0;
      for (const i of maskIdx) for (let c = 0; c < 3; c++) {
        const t = test[i * 4 + c]!;
        const r = truth[i * 4 + c]!;
        s += (t - r) ** 2 / (r * r + REL_MSE_EPS);
      }
      return s / (maskIdx.length * 3);
    };
    const maskedImage = (img: Float32Array): { width: number; height: number; channels: 4; data: Float32Array } => {
      const data = new Float32Array(px * 4);
      for (const i of maskIdx) for (let c = 0; c < 4; c++) data[i * 4 + c] = img[i * 4 + c]!;
      return { width: W, height: H, channels: 4, data };
    };
    const flipMasked = (test: Float32Array, truth: Float32Array): number => {
      const { map } = flipLdr(maskedImage(test), maskedImage(truth));
      let s = 0;
      for (const i of maskIdx) s += map[i]!;
      return s / maskIdx.length;
    };
    metrics[`${kind}_reference_noise_relmse`] = relMse(ref2, ref);
    if (upload) await uploadImage(`tex-lod-${kind}-reference`, { width: W, height: H, channels: 4, data: ref });

    const seeds = Array.from({ length: frames }, (_, s) => hashSeed(1000 + s));
    const seeds2 = Array.from({ length: frames }, (_, s) => hashSeed(5000 + s));
    const table: Record<string, Record<string, number>> = {};
    const jobs = variants.flatMap((v) => (v.name === 'lod0' ? [{ v, scale: 1, key: 'lod0' }] : scales.map((scale) => ({ v, scale, key: `${v.name}@${scale}` }))));
    for (const { v, scale, key } of jobs) {
      const adapter = new PtMegakernelAdapter({ maxDepth: scene.integrator.maxDepth, sampler: 'owen-sobol', ...(v.name === 'lod0' ? {} : { textureConeScale: scale }), ...v.settings } as never);
      await adapter.load(scene);
      await renderOnce(adapter, 1, hashSeed(1)); // warm-up (pipeline, first dispatch)
      const run = async (set: number[]) => {
        const imgs: Float32Array[] = [];
        const times: number[] = [];
        for (const seed of set) {
          const r = await renderOnce(adapter, 1, seed);
          imgs.push(r.data);
          times.push(r.ms);
        }
        return { imgs, times };
      };
      const { imgs, times } = await run(seeds);
      const mean = new Float32Array(px * 4);
      for (const img of imgs) for (let i = 0; i < mean.length; i++) mean[i] = mean[i]! + img[i]! / frames;
      let frameMse = 0;
      for (const img of imgs) frameMse += relMse(img, ref) / frames;
      // the noise of the K-frame mean: per-pixel variance over the frames / K, in the same units; the rest of relMSE(mean) is the filter's bias
      let noise = 0;
      for (const i of maskIdx) for (let c = 0; c < 3; c++) {
        let m = 0, m2 = 0;
        for (const img of imgs) { const x = img[i * 4 + c]!; m += x; m2 += x * x; }
        m /= frames;
        const varc = Math.max(0, (m2 / frames - m * m) * (frames / (frames - 1)));
        noise += varc / frames / (ref[i * 4 + c]! ** 2 + REL_MSE_EPS);
      }
      noise /= maskIdx.length * 3;
      const meanMse = relMse(mean, ref);
      let flip = 0;
      for (let f = 0; f < flipFrames; f++) flip += flipMasked(imgs[f]!, ref) / flipFrames;
      const meanFlip = flipMasked(mean, ref);
      const sorted = [...times].sort((a, b) => a - b);
      const row: Record<string, number> = { frame_relmse: frameMse, mean_relmse: meanMse, mean_noise: noise, mean_bias: Math.max(0, meanMse - noise), frame_flip: flip, mean_flip: meanFlip, ms_p50: sorted[Math.floor(sorted.length / 2)]!, ms_min: sorted[0]! };
      if (key === `cone@${scales[0]}`) {
        const second = await run(seeds2); // a control pair: the same variant on other seeds must read the same
        let fm2 = 0;
        for (const img of second.imgs) fm2 += relMse(img, ref) / frames;
        row.control_ratio = fm2 / frameMse;
      }
      table[key] = row;
      for (const [k, val] of Object.entries(row)) metrics[`${kind}_${key}_${k}`] = val as number;
      if (upload) await uploadImage(`tex-lod-${kind}-${key.replace("@", "_s")}-mean`, { width: W, height: H, channels: 4, data: mean });
      adapter.dispose();
    }
    notes[`${kind}_table`] = table;
    // verdicts: each variant at its best cone scale (by frame relMSE and by frame FLIP), against the isotropic `cone` at ITS best scale. A prefilter AND the pixel jitter blur: the right scale is
    // below 1 pixel and differs by variant (curvature widens the cone), so a fixed scale compares a filter's width, not its shape.
    const best = (name: string, by: 'frame_relmse' | 'frame_flip'): { key: string; row: Record<string, number> } => {
      const keys = Object.keys(table).filter((k) => k === name || k.startsWith(`${name}@`));
      keys.sort((a, b) => table[a]![by]! - table[b]![by]!);
      return { key: keys[0]!, row: table[keys[0]!]! };
    };
    for (const v of variants) {
      for (const by of ['frame_relmse', 'frame_flip'] as const) {
        const b = best(v.name, by);
        const c = best('cone', by);
        metrics[`${kind}_best_${by}_${v.name}`] = b.row[by]!;
        metrics[`${kind}_best_${by}_${v.name}_scale`] = Number(b.key.split('@')[1] ?? 1);
        metrics[`${kind}_best_${by}_${v.name}_vs_cone`] = b.row[by]! / c.row[by]!;
      }
    }
  }
}

/** Megakernel against wavefront, same seed, per pixel, with every option on (curvature + aniso, both backends): the schedulers share the sampler dimensions, so the images must agree to rounding. */
async function checkSchedulers(args: Record<string, string>): Promise<void> {
  const W = numberArg(args, 'w', 96);
  const H = numberArg(args, 'h', 72);
  const spp = numberArg(args, 'schedspp', 8);
  for (const kind of ['mirror', 'plane-xf'] as SceneKind[]) {
    const { scene } = abScene(kind, W, H);
    for (const filter of [{ curvature: true, aniso: 'taps' as const }, { curvature: true, aniso: 'grad' as const }]) {
      const imgs: Float32Array[] = [];
      for (const scheduler of ['megakernel', 'wavefront'] as const) {
        const adapter = new PtMegakernelAdapter({ scheduler, maxDepth: scene.integrator.maxDepth, textureLod: 'cone', textureConeScale: 0.5, textureFilter: filter, seed: 3 } as never);
        await adapter.load(scene);
        const r = await adapter.render({ spp, seed: hashSeed(11) });
        imgs.push(Float32Array.from(r.image.data as ArrayLike<number>));
        adapter.dispose();
      }
      let maxRel = 0, over = 0, sum = 0;
      for (let i = 0; i < W * H; i++) {
        let d = 0, m = 1e-3;
        for (let c = 0; c < 3; c++) { d = Math.max(d, Math.abs(imgs[0]![i * 4 + c]! - imgs[1]![i * 4 + c]!)); m = Math.max(m, Math.abs(imgs[1]![i * 4 + c]!)); }
        maxRel = Math.max(maxRel, d / m);
        sum += imgs[1]![i * 4]!;
        if (d / m > 1e-4) over++;
      }
      const key = `sched_${kind}_${filter.aniso}`;
      metrics[`${key}_relpx_max`] = maxRel;
      metrics[`${key}_pixels_over_1e-4`] = over;
      metrics[`${key}_mean`] = sum / (W * H);
      if (!(sum > 0)) note(`${key}: black image`);
      if (over > W * H * 0.002) note(`${key}: ${over} pixels differ by more than 1e-4 (relpx max ${maxRel})`);
    }
  }
}

try {
  const args = getArgs();
  const checks = (args.check ?? 'footprint,sched,ab').split(',');
  if (checks.includes('footprint')) await checkFootprint(numberArg(args, 'cases', 1500), numberArg(args, 'tol', 0.01));
  if (checks.includes('sched')) await checkSchedulers(args);
  if (checks.includes('ab')) await runAb(args);
  if (deviceErrors.length) problems.push(`device errors: ${deviceErrors.join('; ')}`);
  reportResult(
    { scene: 'tex-lod-check', renderer: 'ours', config: { checks: checks.join(',') }, valid: problems.length === 0 && deviceErrors.length === 0, metrics, notes: { problems, ...notes } },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
