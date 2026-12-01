// P1.13 (issue #50): the CPU tree validator and the GPU walk trip counter, on the same corrupted scene.
//   node bench/runner/run.ts --page trip-check [--args budget=512 nodeFormat=quantized]
// 1. a valid sphere + plane scene: `rtValidateTraceScene` passes; a batch tracer with `walkTripBudget` gives the same hits as one without it, bit for
//    bit, and its trip log reads 0 (the guard costs no results);
// 2. the same scene with one inner child pointing back at its parent (a cycle): the validator names the node; the guarded tracer finishes (the step
//    loop ends at the budget) and its log counts the rays that ran away. This is the one dispatch of the page that would not end without the bound:
//    keep `budget` small (the default is 512 steps per ray).
import { buildTraceScene, createMeshBvhBuilder, uploadTraceScene } from '@pmndrs/bvh';
import type { NodeFormat, TraceSceneData } from '@pmndrs/bvh';
import { RtBatchTracer, detectCaps, requestDeviceForCaps, rtValidateTraceScene, sceneFormatOf } from '@pmndrs/raytracer';
import { makeCycle } from './trip-corrupt.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

function sphere(nu = 32, nv = 32): { positions: Float32Array; indices: Uint32Array } {
  const p: number[] = [];
  for (let j = 0; j <= nv; j++) {
    for (let i = 0; i <= nu; i++) {
      const th = (Math.PI * j) / nv;
      const ph = (2 * Math.PI * i) / nu;
      p.push(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph));
    }
  }
  const idx: number[] = [];
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i;
      const b = a + nu + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  return { positions: new Float32Array(p), indices: new Uint32Array(idx) };
}

function rays(n: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(n * 8);
  const side = Math.ceil(Math.sqrt(n));
  for (let i = 0; i < n; i++) {
    const x = ((i % side) / side - 0.5) * 2.4;
    const z = (Math.floor(i / side) / side - 0.5) * 2.4;
    out.set([x, 5, z, 0, 0, -1, 0, 100], i * 8);
  }
  return out;
}

try {
  const args = getArgs();
  const budget = numberArg(args, 'budget', 512);
  const nodeFormat = (args.nodeFormat ?? 'quantized') as NodeFormat;
  const rayCount = numberArg(args, 'rays', 4096);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'trip-check' });
  deviceErrors = watchDevice(device);

  const builder = createMeshBvhBuilder();
  const scene = await buildTraceScene([sphere()], [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }], { build: (g) => builder.build(g), nodeFormat });
  builder.dispose();
  const failures: string[] = [];
  const metrics: Record<string, number> = {};

  const valid = rtValidateTraceScene(scene);
  if (!valid.ok) failures.push(`valid scene rejected: ${valid.problems[0]!.message}`);
  metrics.validate_ms_valid = valid.stats.milliseconds;

  const format = sceneFormatOf({ nodeFormat: scene.nodeFormat, triangleLeaves: scene.triangleLeaves, positionLayout: scene.positionLayout });
  const plain = await RtBatchTracer.create(device, caps, { ...format, mode: 'closest', label: 'trip-check plain' });
  const guarded = await RtBatchTracer.create(device, caps, { ...format, mode: 'closest', walkTripBudget: budget, label: 'trip-check guarded' });
  const rayData = rays(rayCount);
  const rayBuffer = device.createBuffer({ size: rayData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(rayBuffer, 0, rayData);
  const resultBytes = rayCount * plain.resultBytes;
  const makeResults = () => device.createBuffer({ size: resultBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = async (buffer: GPUBuffer): Promise<Uint32Array> => {
    const staging = device.createBuffer({ size: resultBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, resultBytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  };
  const run = async (tracer: RtBatchTracer, trace: ReturnType<typeof uploadTraceScene>): Promise<Uint32Array> => {
    const results = makeResults();
    const encoder = device.createCommandEncoder();
    tracer.encode(encoder, trace, { rays: rayBuffer, results, count: rayCount });
    device.queue.submit([encoder.finish()]);
    const out = await read(results);
    results.destroy();
    return out;
  };

  // 1. valid scene: identical results, empty log.
  const trace = uploadTraceScene(device, scene, 'trip-check valid');
  const a = await run(plain, trace);
  guarded.resetTripLog();
  const b = await run(guarded, trace);
  let differing = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) differing++;
  const logValid = await guarded.readTripLog();
  let hits = 0;
  const af = new Float32Array(a.buffer);
  for (let i = 0; i < rayCount; i++) if (af[i * (plain.resultBytes / 4)]! >= 0) hits++;
  metrics.rays = rayCount;
  metrics.hits_valid = hits;
  metrics.differing_words_valid = differing;
  metrics.trips_valid = logValid.trips;
  if (hits === 0) failures.push('the rays hit nothing: the check cannot tell a guarded walk from a broken one');
  if (differing > 0) failures.push(`${differing} result words differ between the plain and the guarded tracer on a valid scene`);
  if (logValid.trips !== 0) failures.push(`valid scene tripped ${logValid.trips} times`);

  // 2. cyclic scene: the validator names it, the guarded walk ends and counts.
  const broken = { ...scene, nodes: scene.nodes };
  const what = makeCycle(broken as TraceSceneData, scene.nodeFormat ?? 'f32');
  const verdict = rtValidateTraceScene(broken as TraceSceneData);
  if (verdict.ok) failures.push(`validator accepted the cyclic scene (${what})`);
  const brokenTrace = uploadTraceScene(device, broken as TraceSceneData, 'trip-check cyclic');
  guarded.resetTripLog();
  const t0 = performance.now();
  await run(guarded, brokenTrace);
  const logBroken = await guarded.readTripLog();
  metrics.cyclic_dispatch_ms = performance.now() - t0;
  metrics.trips_cyclic = logBroken.trips;
  metrics.rays_tripped_cyclic = logBroken.invocations;
  metrics.first_tripped_ray = logBroken.firstId ?? -1;
  if (logBroken.trips === 0) failures.push(`the cyclic scene did not trip the ${budget}-step budget (${what})`);

  await device.queue.onSubmittedWorkDone();
  if (deviceErrors.length) failures.push(`device errors: ${deviceErrors.join('; ')}`);
  if (failures.length) throw new Error(`trip-check failed: ${failures.join('; ')}`);
  reportResult(
    { scene: 'trip-check', renderer: 'rt-trip-check', config: { budget, nodeFormat, rays: rayCount }, metrics, notes: { corruption: what, firstProblem: verdict.problems[0]?.message ?? '', problems: verdict.problems.length } },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
