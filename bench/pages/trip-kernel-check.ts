/**
 * trip-kernel-check (P1.13a / P1.13b, issue #50): the walk trip budget in the INTEGRATORS (`integrator.walkTripBudget`, pt-megakernel `pt_trip_budget=N`, `pt_validate=1`).
 *   node bench/runner/run.ts --page trip-kernel-check [--args cases=cornell,cornell-restir,tex-mask,vol-fog size=32 spp=8 budget=512]
 *
 * Per case, on a valid scene:
 *   1. the same render with and without the budget (65536 steps, the suggested size) is IDENTICAL per pixel (every float bit), for the megakernel and the wavefront (plain and refill batch),
 *      and the guarded run's log reads 0 trips (`pt_validate=1` is on for the guarded run: it must accept the scene);
 * and on a deliberately cyclic tree (one inner node lists itself as a child, as `trip-check` builds it), at a tiny film and a small budget:
 *   2. the guarded megakernel and wavefront (plain, refill batch) FINISH (a bounded wait: a hang would be a device loss), their image is finite, and the log counts the runaway walks
 *      (a trip is a ray that ended as a miss); ReSTIR cases count the passes' walks too.
 * Never run a cyclic tree at a big film: it is `size` x `size` here (default 16 for the cyclic part) at `budget` steps per ray.
 *
 * Args: cases=cornell,cornell-restir,tex-mask,vol-fog  size=32 (Cornell side)  spp=8  budget=512 (cyclic part)  cyc=16 (cyclic film side)  nodeFormat=quantized|f32|bvh4|cwbvh8
 */
import { buildTraceScene, createMeshBvhBuilder, uploadTraceScene } from '@pmndrs/bvh';
import type { NodeFormat, TraceSceneData } from '@pmndrs/bvh';
import { RT_WALK_TRIP_BUDGET, rtValidateTraceScene } from '@pmndrs/raytracer';
import { PtWavefront, type PtMegakernel } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter, type PtAdapterSettings } from '../adapters/pt-megakernel/index.ts';
import { makeCycle } from './trip-corrupt.ts';

let adapterSummary: AdapterSummary | null = null;
const deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const notes: Record<string, string> = {};
const note = (m: string): void => {
  if (problems.length < 40) problems.push(m);
};

interface Case {
  scene: string;
  /** Cornell-style scenes are resized to `size`; file scenes keep their film. */
  resize?: boolean;
  settings?: PtAdapterSettings;
  /** ReSTIR runs on the megakernel and the plain wavefront only. */
  noRefill?: boolean;
}

const CASES: Record<string, Case> = {
  cornell: { scene: 'cornell', resize: true, settings: { maxDepth: 3 } },
  // ReSTIR DI at the first vertex: the G-buffer / init / temporal / spatial passes hold walks too
  'cornell-restir': { scene: 'cornell', resize: true, settings: { maxDepth: 2, restir: {} }, noRefill: true },
  // alpha MASK: the intersect kernel's cutout loop and the shadow kernel's masked walk
  'tex-mask': { scene: 'tex-mask', settings: { maxDepth: 2, alphaShadow: 'policy' } },
  // media: the intersect and shadow kernels' free-flight / transmittance loops around the walk
  'vol-fog': { scene: 'vol-cornell-fog', resize: true, settings: { maxDepth: 3 } },
};

type Scheduler = { name: string; settings: PtAdapterSettings };
const SCHEDULERS: Scheduler[] = [
  { name: 'mk', settings: {} },
  { name: 'wf', settings: { scheduler: 'wavefront' } },
  { name: 'wf_batch', settings: { scheduler: 'wavefront', refill: 'batch' } },
];

function sized(c: Case, size: number) {
  const scene = getScene(c.scene);
  return c.resize ? { ...scene, film: { ...scene.film, width: size, height: size } } : scene;
}

function bitsEqual(a: Float32Array, b: Float32Array): { differing: number; nonFinite: number } {
  const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
  const ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
  let differing = 0;
  let nonFinite = 0;
  for (let i = 0; i < ua.length; i++) {
    if (ua[i] !== ub[i]) differing++;
    if (!Number.isFinite(a[i] as number)) nonFinite++;
  }
  return { differing, nonFinite };
}

async function agreement(tag: string, c: Case, size: number, spp: number): Promise<void> {
  for (const s of SCHEDULERS.filter((x) => !(c.noRefill && x.settings.refill))) {
    const base: PtAdapterSettings = { seed: 5, volumeForcedNee: false, volumeEquiangular: false, ...(c.settings ?? {}), ...s.settings }; // D38: no forced / equiangular (the wavefront has neither)
    const off = new PtMegakernelAdapter(base);
    const on = new PtMegakernelAdapter({ ...base, walkTripBudget: RT_WALK_TRIP_BUDGET, validate: true });
    try {
      const scene = sized(c, size);
      await off.load(scene);
      await on.load(scene);
      const a = await off.render({ spp });
      const b = await on.render({ spp });
      const { differing, nonFinite } = bitsEqual(a.image.data, b.image.data);
      const stats = (b.stats ?? {}) as Record<string, number>;
      const k = `${tag}_${s.name}`;
      metrics[`${k}_differing_values`] = differing;
      metrics[`${k}_non_finite`] = nonFinite;
      metrics[`${k}_trip_walks`] = stats.trip_walks ?? -1;
      metrics[`${k}_validate_ms`] = stats.validate_ms ?? -1;
      metrics[`${k}_kernel_bytes_off`] = (a.stats as Record<string, number>).kernel_bytes ?? 0;
      metrics[`${k}_kernel_bytes_on`] = stats.kernel_bytes ?? 0;
      if (differing > 0) note(`${k}: ${differing} values differ between the plain and the guarded kernel on a valid scene`);
      if (stats.trip_walks !== 0) note(`${k}: the valid scene tripped (${stats.trip_walks} walks)`);
      if (stats.validate_ms === undefined) note(`${k}: pt_validate did not run`);
    } catch (e) {
      note(`${tag}_${s.name}: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      off.dispose();
      on.dispose();
    }
  }
}

async function runKernel(kernel: PtMegakernel | PtWavefront, device: GPUDevice, side: number): Promise<{ ms: number; finite: boolean }> {
  kernel.setFilm(side, side);
  const t0 = performance.now();
  const encoder = device.createCommandEncoder();
  kernel.reset(encoder);
  kernel.encode(encoder, 1);
  device.queue.submit([encoder.finish()]);
  if (kernel instanceof PtWavefront) await kernel.finish();
  await device.queue.onSubmittedWorkDone();
  const ms = performance.now() - t0;
  const image = await kernel.readImage();
  return { ms, finite: image.data.every((v) => Number.isFinite(v)) };
}

async function cyclic(tag: string, c: Case, size: number, budget: number, cyc: number, nodeFormat: NodeFormat | undefined): Promise<void> {
  const adapter = new PtMegakernelAdapter({ seed: 5, volumeForcedNee: false, volumeEquiangular: false, ...(c.settings ?? {}), ...(nodeFormat ? { bvh: { nodeFormat } } : {}) });
  try {
    await adapter.load(sized(c, size));
    const dbg = adapter.debug;
    const device = adapter.gpuContext!.device;
    // the same tree the adapter built, with one node listing itself as a child
    const builder = createMeshBvhBuilder();
    const data = await buildTraceScene(
      dbg.input.meshes.map((mesh) => ({ positions: mesh.positions, indices: mesh.indices ? Uint32Array.from(mesh.indices) : null })),
      dbg.input.instances.map((instance) => ({ ...instance, static: true })),
      { build: (geometry) => builder.build(geometry), mergeStaticInstances: true, ...(nodeFormat ? { nodeFormat } : {}) },
    );
    builder.dispose();
    let what: string;
    try {
      what = makeCycle(data as TraceSceneData, data.nodeFormat ?? 'f32');
    } catch (e) {
      // a scene of tiny meshes (cutout cards) has no tree with an inner node below the root to corrupt: nothing to run
      notes[`${tag}_cyclic`] = `skipped: ${e instanceof Error ? e.message : String(e)}`;
      return;
    }
    notes[`${tag}_corruption`] = what;
    const verdict = rtValidateTraceScene(data as TraceSceneData);
    if (verdict.ok) {
      // makeCycle's cwbvh8 recipe (child base + offsets) does not make a real cycle: nothing to run there (the valid-scene agreement above still covers the format)
      if (data.nodeFormat === 'cwbvh8') {
        notes[`${tag}_cyclic`] = 'skipped: the cwbvh8 corruption recipe did not produce an invalid tree';
        return;
      }
      note(`${tag}: the validator accepted the cyclic tree`);
    }
    const broken = uploadTraceScene(device, data, `${tag} cyclic`);
    const integrator = { walkTripBudget: budget };
    const kernels: [string, PtMegakernel | PtWavefront][] = [
      ['mk', await adapter.createKernel({ integrator })],
      ['wf', await adapter.createWavefrontKernel({ integrator })],
      ...(c.noRefill ? [] : [['wf_batch', await adapter.createWavefrontKernel({ integrator, wavefront: { refill: 'batch' } })] as [string, PtWavefront]]),
    ];
    for (const [name, kernel] of kernels) {
      kernel.setScene(broken, dbg.sceneBuffers);
      const r = await runKernel(kernel, device, cyc);
      const log = await kernel.readTripLog();
      const k = `${tag}_cyclic_${name}`;
      metrics[`${k}_ms`] = r.ms;
      metrics[`${k}_trip_walks`] = log.trips;
      metrics[`${k}_trip_invocations`] = log.invocations;
      metrics[`${k}_first_id`] = log.firstId ?? -1;
      metrics[`${k}_finite`] = r.finite ? 1 : 0;
      if (log.trips === 0) note(`${k}: the cyclic tree did not trip the ${budget}-step budget (${what})`);
      if (!r.finite) note(`${k}: non-finite pixels after a tripped walk`);
      kernel.destroy();
    }
    broken.destroy();
  } catch (e) {
    note(`${tag} cyclic: ${e instanceof Error ? e.message : String(e)}`);
  } finally {
    adapter.dispose();
  }
}

try {
  const args = getArgs();
  const size = numberArg(args, 'size', 32);
  const spp = numberArg(args, 'spp', 8);
  const budget = numberArg(args, 'budget', 512);
  const cyc = numberArg(args, 'cyc', 16);
  const nodeFormat = args.nodeFormat as NodeFormat | undefined;
  const names = (args.cases ?? 'cornell,cornell-restir,tex-mask,vol-fog').split(',').filter(Boolean);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  for (const name of names) {
    const c = CASES[name];
    if (!c) throw new Error(`unknown case '${name}' (${Object.keys(CASES).join(', ')})`);
    await agreement(name, c, size, spp);
    await cyclic(name, c, size, budget, cyc, nodeFormat);
  }
  if (problems.length) throw new Error(`trip-kernel-check failed: ${problems.join('; ')}`);
  reportResult(
    { scene: 'trip-kernel-check', renderer: 'pt-trip-kernel-check', config: { cases: names.join(','), size, spp, budget, cyc, nodeFormat: nodeFormat ?? 'quantized' }, metrics, notes },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
