/**
 * scene-update (P1.4b): the change-list update (`updateSceneCopy` + `writeSceneCopyUpdate`) against a full rebuild, on the GPU buffers. No timing results.
 *
 *  1. Buffers: Cornell (with a sun and an environment added) is uploaded in each packing (split, packed, and both with the data chunked), then a sequence of edits is applied
 *     through the change list (an instance move, a plain material edit, an emitter edit, an emitter switched off and on again, a plain instance hidden, an emissive one hidden and
 *     shown, a sun edit). After every edit the uploaded words (table, data and, packed, the header) are read back and compared with an upload of `buildSceneCopy` of the edited
 *     scene. `mismatch_<packing>_<step>` counts differing words. A step whose light set grew past the upload returns false and is uploaded again (counted in `reuploads`).
 *  2. Images: the Cornell box rendered by `PtMegakernel` from the updated buffers equals the render from a fresh upload of the rebuilt copy, same seed, per pixel (material edit, emitter
 *     edit, emitter off, emitter on). `image_<packing>_<step>_mismatch` = differing pixel values.
 *  3. CPU cost (best effort, Node-side numbers are in `bench/scene-update-timing.ts`): median ms of `updateSceneCopy` vs `buildSceneCopy` on Cornell here; not a result.
 *
 * Args: spp=4 (image check)   size=64 (image side)   packings=split,packed,split:chunk,packed:chunk
 */
import { buildTraceScene, createMeshBvhBuilder, uploadTraceScene } from '@pmndrs/bvh';
import {
  buildSceneCopy,
  detectCaps,
  requestDeviceForCaps,
  rtSceneCopyBindGroupEntries,
  scenePackingIsPacked,
  sceneCopyChunkedPacking,
  sceneFormatOf,
  updateSceneCopy,
  uploadSceneCopy,
  writeSceneCopyUpdate,
  type SceneCopy,
  type SceneCopyBuffers,
  type SceneCopyChanges,
  type SceneCopyInput,
  type SceneCopyPacking,
} from '@pmndrs/raytracer';
import { PtMegakernel, type PtLookAtCamera } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { sceneDescToCopyInput } from '../scenes/to-scene-copy.ts';
import { cornell } from '../scenes/tier0/index.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const notes: Record<string, unknown> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};

const MAP_READ = 1;
const COPY_DST = 8;

type Input = SceneCopyInput;
const translate = (x: number, y: number, z: number): number[] => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
const withMaterial = (input: Input, id: number, material: Input['materials'][number]): Input => ({ ...input, materials: input.materials.map((m, i) => (i === id ? material : m)) });
const withInstance = (input: Input, index: number, patch: Record<string, unknown>): Input => ({ ...input, instances: input.instances.map((i) => (i.instanceIndex === index ? { ...i, ...patch } : i)) });

interface Step {
  name: string;
  edit: (i: Input) => Input;
  changes: SceneCopyChanges;
}

/** The words a kernel reads from the uploaded buffers (table, data, packed header), whatever the packing. */
async function readLogical(device: GPUDevice, buffers: SceneCopyBuffers, copy: SceneCopy): Promise<{ table: Uint32Array; data: Uint32Array; header: Uint32Array }> {
  const list = rtSceneCopyBindGroupEntries(buffers)
    .map((e) => (e.resource as { buffer?: GPUBuffer }).buffer)
    .filter((b): b is GPUBuffer => !!b);
  const words: Uint32Array[] = [];
  for (const buffer of list) {
    const staging = device.createBuffer({ size: buffer.size, usage: MAP_READ | COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1);
    words.push(new Uint32Array(staging.getMappedRange().slice(0)));
    staging.unmap();
    staging.destroy();
  }
  const packed = scenePackingIsPacked(buffers.packing);
  const head = words[0] as Uint32Array;
  const base = packed ? 4 : 0;
  const table = head.slice(base, base + copy.table.length);
  let data: Uint32Array;
  if (buffers.dataChunks) {
    const size = 2 ** Number(buffers.packing.split('x')[1]);
    data = Uint32Array.from({ length: copy.data.length }, (_, i) => (words[1 + Math.floor(i / size)] as Uint32Array)[i % size] as number);
  } else if (packed) {
    const at = (1 + copy.table.length / 4) * 4;
    data = head.slice(at, at + copy.data.length);
  } else data = (words[1] as Uint32Array).slice(0, copy.data.length);
  return { table, data, header: packed ? head.slice(0, 4) : new Uint32Array(0) };
}

const differing = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
  let n = Math.abs(a.length - b.length);
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) n++;
  return n;
};

async function buffersCheck(device: GPUDevice, base: Input, packingName: string, steps: Step[]): Promise<void> {
  let current = base;
  const copy0 = buildSceneCopy(current);
  const chunkLog2 = Math.max(4, Math.ceil(Math.log2(copy0.data.length / 3)));
  const packing: SceneCopyPacking = packingName.endsWith(':chunk') ? sceneCopyChunkedPacking(packingName.startsWith('packed') ? 'packed' : 'split', Math.ceil(copy0.data.length / 2 ** chunkLog2), chunkLog2) : (packingName as SceneCopyPacking);
  const copy = buildSceneCopy(current);
  let buffers = uploadSceneCopy(device, copy, { packing, copySrc: true });
  let reuploads = 0;
  let written = 0;
  for (const step of steps) {
    current = step.edit(current);
    const update = updateSceneCopy(copy, current, step.changes);
    let ok = writeSceneCopyUpdate(device, buffers, copy, update);
    if (!ok) {
      reuploads++;
      buffers.destroy();
      buffers = uploadSceneCopy(device, copy, { packing, copySrc: true });
      ok = true;
    }
    const fresh = buildSceneCopy(current);
    const freshBuffers = uploadSceneCopy(device, fresh, { packing, copySrc: true });
    const mine = await readLogical(device, buffers, fresh);
    const theirs = await readLogical(device, freshBuffers, fresh);
    freshBuffers.destroy();
    const key = `${packingName.replace(':', '_')}_${step.name}`;
    const bad = differing(mine.table, theirs.table) + differing(mine.data, theirs.data) + differing(mine.header, theirs.header) + differing(mine.table, fresh.table) + differing(mine.data, fresh.data);
    metrics[`mismatch_${key}`] = bad;
    metrics[`words_${key}`] = update.tableRanges.reduce((s, [a, b]) => s + (b - a), 0) + update.dataRanges.reduce((s, [a, b]) => s + (b - a), 0);
    notes[`path_${key}`] = update.path + (update.reason ? `: ${update.reason}` : '');
    written += metrics[`words_${key}`] as number;
    if (bad) note(`${key}: ${bad} words differ from an upload of the rebuilt copy`);
  }
  metrics[`reuploads_${packingName.replace(':', '_')}`] = reuploads;
  metrics[`words_written_${packingName.replace(':', '_')}`] = written;
  buffers.destroy();
}

async function imageCheck(device: GPUDevice, caps: Awaited<ReturnType<typeof requestDeviceForCaps>>['caps'], base: Input, packing: 'split' | 'packed', steps: Step[], size: number, spp: number): Promise<void> {
  const builder = createMeshBvhBuilder();
  const data = await buildTraceScene(
    base.meshes.map((mesh) => ({ positions: mesh.positions, indices: mesh.indices ? Uint32Array.from(mesh.indices) : null })),
    base.instances.map((instance) => ({ ...instance, static: true })),
    { build: (geometry) => builder.build(geometry), mergeStaticInstances: true },
  );
  builder.dispose();
  const trace = uploadTraceScene(device, data, 'scene-update');
  let current = base;
  const copy = buildSceneCopy(current);
  let buffers = uploadSceneCopy(device, copy, { packing });
  const pt = await PtMegakernel.create(device, caps, { format: sceneFormatOf(trace), layout: copy.layout, scenePacking: packing, integrator: {}, label: 'scene-update' });
  const camera = cornell.camera as unknown as PtLookAtCamera;
  const render = async (b: SceneCopyBuffers): Promise<Float32Array> => {
    pt.setScene(trace, b);
    pt.setFilm(size, size);
    pt.setCamera(camera);
    pt.setLimits({ maxDepth: 3 });
    pt.setSeed(5);
    let encoder = device.createCommandEncoder();
    pt.reset(encoder);
    device.queue.submit([encoder.finish()]);
    encoder = device.createCommandEncoder();
    pt.encode(encoder, spp);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    return Float32Array.from((await pt.readImage()).data);
  };
  for (const step of steps) {
    current = step.edit(current);
    const update = updateSceneCopy(copy, current, step.changes);
    if (!writeSceneCopyUpdate(device, buffers, copy, update)) {
      buffers.destroy();
      buffers = uploadSceneCopy(device, copy, { packing });
      notes[`image_${packing}_${step.name}_reupload`] = true;
    }
    const fresh = uploadSceneCopy(device, buildSceneCopy(current), { packing });
    const updated = await render(buffers);
    const rebuilt = await render(fresh);
    fresh.destroy();
    let bad = 0;
    let maxDiff = 0;
    let finite = 0;
    for (let i = 0; i < updated.length; i++) {
      if (updated[i] !== rebuilt[i] && !(Number.isNaN(updated[i]) && Number.isNaN(rebuilt[i]))) bad++;
      maxDiff = Math.max(maxDiff, Math.abs((updated[i] as number) - (rebuilt[i] as number)));
      if (Number.isFinite(updated[i])) finite += updated[i] as number;
    }
    const key = `image_${packing}_${step.name}`;
    metrics[`${key}_mismatch`] = bad;
    metrics[`${key}_max_abs_diff`] = maxDiff;
    metrics[`${key}_mean`] = finite / updated.length;
    if (bad) note(`${key}: ${bad} of ${updated.length} values differ between the updated and the rebuilt scene (max ${maxDiff})`);
  }
  pt.destroy();
  buffers.destroy();
}

const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] as number;

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 4);
  const size = numberArg(args, 'size', 64);
  const packings = (args.packings ?? 'split,packed,split:chunk,packed:chunk').split(',');
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'scene-update' });
  deviceErrors = watchDevice(device);

  const desc = sceneDescToCopyInput(cornell);
  const emitter = desc.materials.findIndex((m) => (m.emissionColor ?? [0, 0, 0]).some((v) => v > 0));
  const wall = desc.materials.findIndex((m, i) => i !== emitter);
  if (emitter < 0) throw new Error('cornell has no emissive material');
  const lastInstance = desc.instances[desc.instances.length - 1]!.instanceIndex;
  const emitterInstance = desc.instances.find((i) => i.material === emitter)?.instanceIndex ?? -1;
  const plainInstance = desc.instances.find((i) => i.material !== emitter && i.instanceIndex !== lastInstance)?.instanceIndex ?? lastInstance;
  notes.cornell = { instances: desc.instances.length, emitterMaterial: emitter, wallMaterial: wall, emitterInstance, lastInstance, plainInstance };
  const emitterMaterial = desc.materials[emitter] as Input['materials'][number];
  const wallMaterial = desc.materials[wall] as Input['materials'][number];

  const steps: Step[] = [
    { name: 'move', edit: (i) => withInstance(i, lastInstance, { objectToWorld: translate(0.02, 0, -0.03) }), changes: { instances: [lastInstance] } },
    { name: 'wall', edit: (i) => withMaterial(i, wall, { ...wallMaterial, baseColor: [0.2, 0.4, 0.9] }), changes: { materials: [wall] } },
    { name: 'emitter', edit: (i) => withMaterial(i, emitter, { ...emitterMaterial, emissionColor: [30, 10, 4] }), changes: { materials: [emitter] } },
    { name: 'off', edit: (i) => withMaterial(i, emitter, { ...emitterMaterial, emissionColor: [0, 0, 0] }), changes: { materials: [emitter] } },
    { name: 'on', edit: (i) => withMaterial(i, emitter, { ...emitterMaterial, emissionColor: [18.4, 14, 6.75] }), changes: { materials: [emitter] } },
    { name: 'hide', edit: (i) => withInstance(i, plainInstance, { visible: false }), changes: { instances: [plainInstance] } },
    { name: 'hide_light', edit: (i) => withInstance(i, emitterInstance, { visible: false }), changes: { instances: [emitterInstance] } },
    { name: 'show_light', edit: (i) => withInstance(i, emitterInstance, { visible: true }), changes: { instances: [emitterInstance] } },
    { name: 'sun', edit: (i) => ({ ...i, sun: { direction: [0.2, -1, 0.1], irradiance: [2, 2, 2] } }), changes: { lights: true } },
  ];
  // The buffer check also covers a sun and an environment (the radius feeds their power).
  const baseWithSky: Input = { ...desc, sun: { direction: [0.3, -1, 0.2], irradiance: [3, 3, 3], angularRadius: 0.0046 }, environment: { radiance: [0.2, 0.3, 0.5] } };
  for (const packing of packings) await buffersCheck(device, baseWithSky, packing, steps);
  await drainDevice(device);

  // Images: Cornell as it is (no sky), edits that leave the BVH alone.
  const imageSteps = steps.filter((s) => ['wall', 'emitter', 'off', 'on'].includes(s.name));
  for (const packing of packings.filter((p) => p === 'split' || p === 'packed') as Array<'split' | 'packed'>) await imageCheck(device, caps, desc, packing, imageSteps, size, spp);
  await drainDevice(device);

  // CPU cost on this page's Cornell (best effort: the page runs on a shared machine).
  {
    const copy = buildSceneCopy(desc);
    const full: number[] = [];
    const upd: number[] = [];
    let k = 0;
    for (let r = 0; r < 15; r++) {
      let t = performance.now();
      buildSceneCopy(withInstance(desc, lastInstance, { objectToWorld: translate(0.01 * (r + 1), 0, 0) }));
      full.push(performance.now() - t);
      const next = withInstance(desc, lastInstance, { objectToWorld: translate(0.01 * (r + 1), 0, 0) });
      t = performance.now();
      updateSceneCopy(copy, next, { instances: [lastInstance] });
      upd.push(performance.now() - t);
      k++;
    }
    metrics.cpu_rebuild_ms_median = median(full);
    metrics.cpu_update_ms_median = median(upd);
    notes.cpu = `best effort, ${k} rounds, shared machine: not a result`;
  }

  const total = Object.entries(metrics).filter(([key]) => key.startsWith('mismatch_') || key.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'scene-update', renderer: 'ours', config: { spp, size, packings }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems, ...notes } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`scene-update: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
