/**
 * light-tree-check (P2.35): the WGSL light tree walk against its TypeScript twin. No timing.
 *
 * For each scene (`lights-mix-lamps`, `many-lights-64`, `many-lights-256` from the bench scene list, `synthetic`: 3000 random emissive triangles of
 * seven power levels and a sun), built with `lightSelection: 'tree'` and uploaded split and packed:
 *  - `rtLightPmfTree(index, p)` for (point, light) pairs against `lightTreeSelectionPmf` (the twin reads the f32 node data the GPU reads, in doubles);
 *  - `rtSampleLightTree(u, p)` for random (u, p) against `lightTreeSelect`: the index must agree except where a f32 rounding flips a branch, and the pmf it returns
 *    must equal `rtLightPmfTree(index, p)` (the walk down and the re-walk by bit trail are one number on the GPU too);
 *  - the pmf summed over every light at a point against the twin's sum.
 * The module is the full inline module with `scene.lightTree`, so a WGSL compile error anywhere fails the page.
 *
 * Args: scenes=lights-mix-lamps,many-lights-64,many-lights-256,synthetic   points=200 (shading points per scene)   samples=2000 (pairs / picks per point)   packing=both|split|packed
 */
import {
  buildSceneCopy,
  createMaterial,
  detectCaps,
  lightTreeSelect,
  lightTreeSelectionPmf,
  requestDeviceForCaps,
  rtModuleWgsl,
  rtPackSceneAccess,
  rtSceneCopyBindGroupEntries,
  rtSceneCopyLayoutEntries,
  uploadSceneCopy,
  type SceneCopy,
  type SceneCopyPacking,
} from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { buildSceneCopyFromDesc } from '../scenes/to-scene-copy.ts';
import { getScene } from '../scenes/index.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

const KERNELS = /* wgsl */ `
struct TParams { count: u32, a: u32, b: u32, c: u32 }
@group(1) @binding(0) var<storage, read> tIn: array<u32>;
@group(1) @binding(1) var<storage, read_write> tOut: array<u32>;
@group(1) @binding(2) var<uniform> tParams: TParams;

@compute @workgroup_size(64)
fn tPmf(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= tParams.count) { return; }
    let p = vec3f(bitcast<f32>(tIn[i * 4u]), bitcast<f32>(tIn[i * 4u + 1u]), bitcast<f32>(tIn[i * 4u + 2u]));
    tOut[i] = bitcast<u32>(rtLightPmfTree(tIn[i * 4u + 3u], p));
}

@compute @workgroup_size(64)
fn tSelect(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= tParams.count) { return; }
    let p = vec3f(bitcast<f32>(tIn[i * 4u]), bitcast<f32>(tIn[i * 4u + 1u]), bitcast<f32>(tIn[i * 4u + 2u]));
    let s = rtSampleLightTree(bitcast<f32>(tIn[i * 4u + 3u]), p);
    tOut[i * 4u] = s.index;
    tOut[i * 4u + 1u] = bitcast<u32>(s.pmf);
    tOut[i * 4u + 2u] = bitcast<u32>(select(0.0, rtLightPmfTree(s.index, p), s.index != RT_NONE));
    tOut[i * 4u + 3u] = 0u;
}
`;

function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

function syntheticInput(count: number) {
  const rnd = random(11);
  const positions = new Float32Array(count * 9);
  const indices = new Uint32Array(count * 3);
  for (let t = 0; t < count; t++) {
    const base = [rnd() * 10, rnd() * 4, rnd() * 10];
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) positions[t * 9 + k * 3 + c] = (base[c] as number) + (k === 0 ? 0 : (rnd() - 0.5) * 0.4);
    indices.set([t * 3, t * 3 + 1, t * 3 + 2], t * 3);
  }
  const triangleMaterials = new Uint16Array(count).map((_, t) => 1 + (t % 7));
  const materials = [createMaterial({}), ...[0.01, 0.1, 1, 10, 100, 1000, 100].map((v, i) => createMaterial({ emissionColor: [v, v * 0.5, v * 0.25], emissionTwoSided: i % 3 === 0 }))];
  return {
    meshes: [{ positions, indices, triangleMaterials }],
    instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
    materials,
    sun: { direction: [0, -1, 0] as [number, number, number], irradiance: [5, 5, 5] as [number, number, number] },
    options: { lightSelection: 'tree' as const },
  };
}

function loadScene(name: string): SceneCopy {
  if (name === 'synthetic') return buildSceneCopy(syntheticInput(3000));
  return buildSceneCopyFromDesc(getScene(name), { copy: { lightSelection: 'tree' } }).copy;
}

interface Runner {
  run(entry: string, input: Uint32Array, count: number, outWords: number, scene: ReturnType<typeof uploadSceneCopy>): Promise<Uint32Array>;
  bytes: number;
}

async function makeRunner(device: GPUDevice, code: string, packing: SceneCopyPacking): Promise<Runner> {
  const module = device.createShaderModule({ label: 'light-tree test', code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(`WGSL compile errors:\n${errors.slice(0, 10).map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n')}`);
  const sceneLayout = device.createBindGroupLayout({ entries: rtSceneCopyLayoutEntries(0, undefined, packing) });
  const ioLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  });
  const emptyLayout = device.createBindGroupLayout({ entries: [] });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [emptyLayout, ioLayout, sceneLayout] });
  const pipelines = new Map<string, GPUComputePipeline>();
  return {
    bytes: code.length,
    async run(entry, input, count, outWords, scene) {
      let pipe = pipelines.get(entry);
      if (!pipe) {
        pipe = await device.createComputePipelineAsync({ label: entry, layout: pipelineLayout, compute: { module, entryPoint: entry } });
        pipelines.set(entry, pipe);
      }
      const make = (usage: number, size: number) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
      const inBuffer = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, input.byteLength);
      device.queue.writeBuffer(inBuffer, 0, input.buffer as ArrayBuffer, input.byteOffset, input.byteLength);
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
      const copy = Uint32Array.from(result);
      read.unmap();
      for (const b of [inBuffer, outBuffer, read, params]) b.destroy();
      return copy;
    },
  };
}

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);
const asF32 = (w: number): number => {
  u32View[0] = w;
  return f32View[0] as number;
};
const bitsOf = (v: number): number => {
  f32View[0] = v;
  return u32View[0] as number;
};

try {
  const args = getArgs();
  const sceneNames = (args.scenes ?? 'lights-mix-lamps,many-lights-64,many-lights-256,synthetic').split(',').filter(Boolean);
  const points = numberArg(args, 'points', 200);
  const perPoint = numberArg(args, 'samples', 2000);
  const packingArg = args.packing ?? 'both';
  const packings: SceneCopyPacking[] = packingArg === 'both' ? ['split', 'packed'] : [packingArg as SceneCopyPacking];

  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'light-tree-check' });
  deviceErrors = watchDevice(device);

  const metrics: Record<string, number> = {};
  const notes: Record<string, unknown> = {};
  const problems: string[] = [];
  for (const name of sceneNames) {
    const copy = loadScene(name);
    const tree = copy.lightTree;
    if (!tree) throw new Error(`${name}: no light tree in the scene copy`);
    const nTri = copy.triangleLightCount;
    const b = copy.bounds;
    const rnd = random(77);
    // Shading points: inside the scene box, grown by 20% (so some are outside).
    const pts: [number, number, number][] = [];
    for (let i = 0; i < points; i++) pts.push([0, 1, 2].map((k) => b.min[k]! + (rnd() * 1.4 - 0.2) * (b.max[k]! - b.min[k]!)) as [number, number, number]);
    for (const packing of packings) {
      const code = rtModuleWgsl(caps, { scene: { slot: { group: 2, firstBinding: 0 }, layout: copy.layout, lightTree: true, packing } }) + (packing === 'packed' ? rtPackSceneAccess(KERNELS) : KERNELS);
      const runner = await makeRunner(device, code, packing);
      const gpu = uploadSceneCopy(device, copy, { label: `${name} ${packing}`, packing });
      const tag = `${name}/${packing}`;

      // (1) pmf of (point, light) pairs.
      const pairs: { p: [number, number, number]; light: number }[] = [];
      for (const p of pts) for (let j = 0; j < perPoint / 20; j++) pairs.push({ p, light: Math.floor(rnd() * nTri) });
      const input = new Uint32Array(pairs.length * 4);
      pairs.forEach((q, i) => {
        input[i * 4] = bitsOf(q.p[0]);
        input[i * 4 + 1] = bitsOf(q.p[1]);
        input[i * 4 + 2] = bitsOf(q.p[2]);
        input[i * 4 + 3] = q.light;
      });
      const out = await runner.run('tPmf', input, pairs.length, pairs.length, gpu);
      let worst = 0;
      const errors: number[] = [];
      let zeroFlips = 0;
      let positive = 0;
      pairs.forEach((q, i) => {
        const g = asF32(out[i] as number);
        const t = lightTreeSelectionPmf(tree, q.light, Array.from(q.p.map(Math.fround)));
        if (t > 0) positive++;
        if ((g > 0) !== (t > 0)) {
          zeroFlips++;
          return;
        }
        if (t > 0) {
          const e = Math.abs(g - t) / t;
          errors.push(e);
          worst = Math.max(worst, e);
        }
      });
      errors.sort((x, y) => x - y);
      metrics[`${tag}/pmf_p99_rel`] = errors[Math.floor(errors.length * 0.99)] ?? 0;
      metrics[`${tag}/pmf_p999_rel`] = errors[Math.floor(errors.length * 0.999)] ?? 0;
      metrics[`${tag}/pmf_pairs`] = pairs.length;
      metrics[`${tag}/pmf_positive`] = positive;
      metrics[`${tag}/pmf_worst_rel`] = worst;
      metrics[`${tag}/pmf_zero_flips`] = zeroFlips;
      if ((metrics[`${tag}/pmf_p999_rel`] as number) > 5e-3) problems.push(`${tag}: pmf p99.9 relative error ${metrics[`${tag}/pmf_p999_rel`]} (worst ${worst})`);
      if (zeroFlips > pairs.length * 0.002) problems.push(`${tag}: ${zeroFlips} of ${pairs.length} pairs disagree on pmf > 0`);

      // (2) picks.
      const picks: { p: [number, number, number]; u: number }[] = [];
      for (const p of pts) for (let j = 0; j < perPoint / 20; j++) picks.push({ p, u: rnd() });
      const input2 = new Uint32Array(picks.length * 4);
      picks.forEach((q, i) => {
        input2[i * 4] = bitsOf(q.p[0]);
        input2[i * 4 + 1] = bitsOf(q.p[1]);
        input2[i * 4 + 2] = bitsOf(q.p[2]);
        input2[i * 4 + 3] = bitsOf(q.u);
      });
      const out2 = await runner.run('tSelect', input2, picks.length, picks.length * 4, gpu);
      let same = 0;
      let selfWorst = 0;
      let pmfWorst = 0;
      let none = 0;
      picks.forEach((q, i) => {
        const gi = out2[i * 4] as number;
        const gp = asF32(out2[i * 4 + 1] as number);
        const gr = asF32(out2[i * 4 + 2] as number);
        if (gi === 0xffffffff) none++;
        else if (gr > 0) selfWorst = Math.max(selfWorst, Math.abs(gp - gr) / gr);
        const t = lightTreeSelect(tree, Math.fround(q.u), Array.from(q.p.map(Math.fround)));
        if (t.index === gi) {
          same++;
          if (gi !== 0xffffffff && t.pmf > 0) pmfWorst = Math.max(pmfWorst, Math.abs(gp - t.pmf) / t.pmf);
        }
      });
      metrics[`${tag}/pick_same_fraction`] = same / picks.length;
      metrics[`${tag}/pick_none_fraction`] = none / picks.length;
      metrics[`${tag}/pick_pmf_worst_rel`] = pmfWorst;
      metrics[`${tag}/pick_walk_vs_rewalk_worst_rel`] = selfWorst;
      if (same / picks.length < 0.995) problems.push(`${tag}: only ${(100 * same / picks.length).toFixed(2)}% of picks agree with the twin`);
      if (pmfWorst > 1e-2) problems.push(`${tag}: pick pmf worst relative error ${pmfWorst}`);
      if (selfWorst > 1e-3) problems.push(`${tag}: walk pmf and re-walk pmf differ by ${selfWorst}`);

      // (3) the pmf summed over all lights at a few points.
      const sumPts = pts.slice(0, Math.min(10, pts.length));
      const all = new Uint32Array(sumPts.length * nTri * 4);
      sumPts.forEach((p, k) => {
        for (let l = 0; l < nTri; l++) {
          const o = (k * nTri + l) * 4;
          all[o] = bitsOf(p[0]);
          all[o + 1] = bitsOf(p[1]);
          all[o + 2] = bitsOf(p[2]);
          all[o + 3] = l;
        }
      });
      const out3 = await runner.run('tPmf', all, sumPts.length * nTri, sumPts.length * nTri, gpu);
      let worstSum = 0;
      sumPts.forEach((p, k) => {
        let gs = 0;
        let ts = 0;
        for (let l = 0; l < nTri; l++) {
          gs += asF32(out3[k * nTri + l] as number);
          ts += lightTreeSelectionPmf(tree, l, Array.from(p.map(Math.fround)));
        }
        if (gs > 1 + 1e-3) problems.push(`${tag}: pmf sums to ${gs} at point ${k}`);
        worstSum = Math.max(worstSum, Math.abs(gs - ts));
      });
      metrics[`${tag}/pmf_sum_vs_twin_worst_abs`] = worstSum;
      if (worstSum > 5e-3) problems.push(`${tag}: pmf sum differs from the twin by ${worstSum}`);
      notes[tag] = { lights: copy.lights.length, triangleLights: nTri, treeNodes: tree.nodes.length, treeDepth: tree.depth, slots: tree.slots, moduleBytes: runner.bytes, tableBytes: copy.table.byteLength };
      gpu.destroy();
    }
  }

  await drainDevice(device);
  if (deviceErrors.length) problems.push(`device errors: ${deviceErrors.join('; ')}`);
  if (problems.length) throw new Error(`light-tree-check failed:\n${problems.join('\n')}\n${JSON.stringify(metrics)}`);
  reportResult({ scene: sceneNames.join('+'), renderer: 'rt-light-tree', config: { scenes: sceneNames, points, samples: perPoint, packings, caps: { tier: caps.tier, subgroups: caps.subgroups } }, metrics, notes }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
