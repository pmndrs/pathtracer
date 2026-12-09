/**
 * light-grid-check (R5): the GPU's light grid selection against its TypeScript twin. No timing.
 *
 * Builds lamp rooms (N small down-facing lamps over a floor, a sun and an environment) with `lightSelection: 'grid'`, uploads them (split and packed) and on the GPU:
 *  - `rtLightPmfAt(index, p)` for every light at random points inside and outside the scene: against `lightPmfAt` (f32, relative 2e-6), and the sum over the lights per point is 1;
 *  - `rtSampleLightAt(u, p)` for random u and points: the index against `sampleLightAt` (a pick can differ only where u sits within an ulp of a threshold: counted, must stay under 0.05%),
 *    the returned pmf is `rtLightPmfAt` of the pick.
 * Args: lamps=64,256  points=300  packing=both|split|packed
 */
import { buildSceneCopy, detectCaps, f32Bits, lightPmfAt, requestDeviceForCaps, rtModuleWgsl, rtPackSceneAccess, rtSceneCopyBindGroupEntries, rtSceneCopyLayoutEntries, sampleLightAt, uploadSceneCopy, type SceneCopyInput, type SceneCopyPacking } from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

const KERNELS = /* wgsl */ `
struct TParams { count: u32, lights: u32, b: u32, c: u32 }
@group(1) @binding(0) var<storage, read> tIn: array<u32>;
@group(1) @binding(1) var<storage, read_write> tOut: array<u32>;
@group(1) @binding(2) var<uniform> tParams: TParams;

fn tPoint(i: u32) -> vec3f {
    return vec3f(bitcast<f32>(tIn[i * 4u]), bitcast<f32>(tIn[i * 4u + 1u]), bitcast<f32>(tIn[i * 4u + 2u]));
}

@compute @workgroup_size(64)
fn tPmf(@builtin(global_invocation_id) id: vec3u) {
    let n = tParams.count * tParams.lights;
    if (id.x >= n) { return; }
    let point = id.x / tParams.lights;
    let light = id.x % tParams.lights;
    tOut[id.x] = bitcast<u32>(rtLightPmfAt(light, tPoint(point)));
}

@compute @workgroup_size(64)
fn tSampleAt(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tParams.count) { return; }
    let s = rtSampleLightAt(bitcast<f32>(tIn[id.x * 4u + 3u]), tPoint(id.x));
    tOut[id.x * 2u] = s.index;
    tOut[id.x * 2u + 1u] = bitcast<u32>(s.pmf);
}
`;

const lamp = () => ({ positions: new Float32Array([0, 0, 0, 0.3, 0, 0, 0.3, 0, 0.3, 0, 0, 0.3]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]) });
const floor = () => ({ positions: new Float32Array([0, 0, 0, 0, 0, 20, 20, 0, 20, 20, 0, 0]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]) });
const at = (x: number, y: number, z: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];

function lampRoom(lamps: number): SceneCopyInput {
  const side = Math.ceil(Math.sqrt(lamps));
  const instances: SceneCopyInput['instances'][number][] = [{ meshIndex: 1, instanceIndex: 0, objectToWorld: at(0, 0, 0), material: 0 }];
  for (let i = 0; i < lamps; i++) instances.push({ meshIndex: 0, instanceIndex: 1 + i, objectToWorld: at(0.5 + ((i % side) + 0.5) * (19 / side), 3 + 0.01 * (i % 3), 0.5 + (Math.floor(i / side) + 0.5) * (19 / side)), material: 1 + (i % 4) });
  return {
    meshes: [lamp(), floor()],
    instances,
    materials: [{ baseColor: [0.6, 0.6, 0.6] }, { emissionColor: [20, 20, 20] }, { emissionColor: [60, 40, 20] }, { emissionColor: [5, 5, 5] }, { emissionColor: [200, 200, 200] }],
    sun: { direction: [0.3, -0.8, 0.4], irradiance: [50, 46, 40], angularRadius: 0.00465 },
    environment: { radiance: [0.5, 0.6, 0.8] },
  };
}

function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

try {
  const args = getArgs();
  const lampCounts = (args.lamps ?? '64,256').split(',').map(Number);
  const pointCount = numberArg(args, 'points', 300);
  const packingArg = args.packing ?? 'both';
  const packings: SceneCopyPacking[] = packingArg === 'both' ? ['split', 'packed'] : [packingArg as SceneCopyPacking];
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'light-grid-check' });
  deviceErrors = watchDevice(device);

  const metrics: Record<string, number> = {};
  const notes: Record<string, unknown> = {};
  const failures: string[] = [];
  for (const packing of packings) {
    const code = rtModuleWgsl(caps, { scene: { slot: { group: 2, firstBinding: 0 }, layout: buildSceneCopy(lampRoom(4)).layout, lightGrid: true, packing } }) + (packing === 'packed' ? rtPackSceneAccess(KERNELS) : KERNELS);
    const module = device.createShaderModule({ label: 'light-grid-check', code });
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
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries: [] }), ioLayout, sceneLayout] });
    const run = async (entry: string, scene: ReturnType<typeof uploadSceneCopy>, input: Uint32Array, count: number, lights: number, outWords: number): Promise<Uint32Array> => {
      const pipe = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint: entry } });
      const make = (usage: number, size: number) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
      const inBuffer = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, input.byteLength);
      device.queue.writeBuffer(inBuffer, 0, input.buffer as ArrayBuffer, input.byteOffset, input.byteLength);
      const outBuffer = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, outWords * 4);
      const read = make(GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, outWords * 4);
      const params = make(GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 16);
      device.queue.writeBuffer(params, 0, new Uint32Array([count, lights, 0, 0]));
      const io = device.createBindGroup({ layout: ioLayout, entries: [{ binding: 0, resource: { buffer: inBuffer } }, { binding: 1, resource: { buffer: outBuffer } }, { binding: 2, resource: { buffer: params } }] });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(1, io);
      pass.setBindGroup(2, device.createBindGroup({ layout: sceneLayout, entries: rtSceneCopyBindGroupEntries(scene) }));
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(Math.max(count, count * lights) / 64)));
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, read, 0, outWords * 4);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const result = new Uint32Array(read.getMappedRange().slice(0));
      read.unmap();
      for (const b of [inBuffer, outBuffer, read, params]) b.destroy();
      return result;
    };
    for (const lamps of lampCounts) {
      const copy = buildSceneCopy({ ...lampRoom(lamps), options: { lightSelection: 'grid', lightGrid: { cells: 1024, candidates: 8, pGlobal: 0.25 } } });
      const scene = uploadSceneCopy(device, copy, { label: `lamps ${lamps} ${packing}`, packing });
      const rnd = random(1234 + lamps);
      const pts = new Uint32Array(pointCount * 4);
      const points: number[][] = [];
      for (let i = 0; i < pointCount; i++) {
        const p = i < pointCount * 0.8 ? [rnd() * 20, rnd() * 4, rnd() * 20] : [(rnd() - 0.5) * 80, (rnd() - 0.5) * 80, (rnd() - 0.5) * 80];
        points.push(p);
        pts.set([f32Bits(p[0] as number), f32Bits(p[1] as number), f32Bits(p[2] as number), f32Bits(rnd())], i * 4);
      }
      const lights = copy.lights.length;
      const key = `lamps${lamps}_${packing}`;
      const pmf = await run('tPmf', scene, pts, pointCount, lights, pointCount * lights);
      const pmfF = new Float32Array(pmf.buffer);
      let worst = 0;
      let worstSum = 0;
      for (let i = 0; i < pointCount; i++) {
        let sum = 0;
        for (let l = 0; l < lights; l++) {
          const gpu = pmfF[i * lights + l] as number;
          const cpu = lightPmfAt(copy, l, points[i] as number[]);
          worst = Math.max(worst, Math.abs(gpu - cpu) / Math.max(cpu, 1e-6));
          sum += gpu;
        }
        worstSum = Math.max(worstSum, Math.abs(sum - 1));
      }
      metrics[`${key}_pmf_worst_rel`] = worst;
      metrics[`${key}_pmf_sum_worst`] = worstSum;
      if (!(worst < 2e-6)) failures.push(`${key}: pmf worst relative error ${worst}`);
      if (!(worstSum < 5e-6)) failures.push(`${key}: pmf sums to 1 within ${worstSum}`);
      const out = await run('tSampleAt', scene, pts, pointCount, 0, pointCount * 2);
      const outF = new Float32Array(out.buffer);
      const ptsF = new Float32Array(pts.buffer);
      let indexMismatch = 0;
      let pmfBad = 0;
      for (let i = 0; i < pointCount; i++) {
        const cpu = sampleLightAt(copy, ptsF[i * 4 + 3] as number, points[i] as number[]);
        if (out[i * 2] !== cpu.index) indexMismatch++;
        else if (Math.abs((outF[i * 2 + 1] as number) - cpu.pmf) > 2e-6 * Math.max(cpu.pmf, 1e-6)) pmfBad++;
      }
      metrics[`${key}_sample_index_mismatch`] = indexMismatch;
      metrics[`${key}_sample_pmf_bad`] = pmfBad;
      if (indexMismatch > Math.max(1, 0.0005 * pointCount)) failures.push(`${key}: ${indexMismatch} sample index mismatches of ${pointCount}`);
      if (pmfBad) failures.push(`${key}: ${pmfBad} sample pmfs off`);
      notes[key] = { lights, grid: copy.lightGrid!.stats, dims: copy.lightGrid!.dims };
      scene.destroy();
    }
  }
  await drainDevice(device);
  if (deviceErrors.length) failures.push(`device errors: ${deviceErrors.join('; ')}`);
  if (failures.length) throw new Error(`light-grid-check failed:\n${failures.join('\n')}`);
  reportResult({ scene: `lamp-room-${lampCounts.join('+')}`, renderer: 'rt-light-grid', config: { lamps: lampCounts, points: pointCount, packings, caps: { tier: caps.tier, subgroups: caps.subgroups } }, metrics, notes }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
