/**
 * wf-frame-check (P4.1b, P4.2a): the wavefront scheduler's real-time frames against the megakernel's, PER PIXEL. Correctness only, no timing.
 *
 * Both kernels are built from the same adapter settings (`PtMegakernelAdapter`: the megakernel is the adapter's own, the wavefront is `createWavefrontKernel`, plain scheduler)
 * and run lock-step along a short camera path, one 1 spp frame per camera, with the same seed and frame indices. After each frame both are read back (`readFrame`) and every
 * plane is compared: beauty, diffuse, specular, normal + viewZ, motion + roughness, albedo factor, specular factor. The estimator, the sampler dimensions and the ReSTIR passes
 * are the same text / module, so the two differ only by float summation order (the megakernel adds into registers, the wavefront through memory): the gate is a relative
 * difference <= `tol` (default 1e-5) per pixel, the pixel's size being the largest |component| of the two vec4s. The wavefront's planes must also recompose its own radiance
 * (diffuse x albedo factor + specular x specular factor).
 *
 * Cases (`cases=` list, default `cornell,sponza-white,tex-checker,pbr`): each is a scene + settings, `mode: 'realtime'` (frame planes, blue noise, secondary material LOD, packed
 * scene, maxDepth 2). `restir=unbiased|biased` runs every case with ReSTIR DI at the first vertex on both kernels (same reservoirs expected: same passes, same inputs).
 *
 * `timing=1` (P4.1b / P4.2a; BEST EFFORT, the quiet pass owns the numbers): after the agreement, the SAME kernels timed ABBA in this one page: `rounds` rounds of `batch` frames (1 spp, `nextFrame`
 * between two cameras, the real-time frame loop) recorded back to back into ONE command buffer per sample, awaited with `onSubmittedWorkDone` before the next (one batch in flight), the
 * megakernel and the wavefront interleaved (A B B A ...). Reports ms per frame (min / median / max over the rounds) and the paired wavefront / megakernel ratio per round (min..max).
 * `res=960x540` sets the film of both kernels after the load (a file scene cannot be resized by its description; the kernels can).
 *
 * Args: sharedhit=false|natural (ReSTIR `sharedHit`: false on both kernels by default; `natural` = the preset's, timing only)  maxdepth=2 (path length of every case; the realtime preset's)  cases=cornell,...  frames=6  step=1 (degrees)  restir=off|unbiased|biased|gi|giu  emit=none|primary|mirror (frameEmission)  tol=1e-5  size=128 (Cornell side; file scenes keep their film)  scheduler=plain|  packing=packed|split
 */
import type { PtLookAtCamera, PtMegakernel, PtRestirOptions, PtWavefront, PtWavefrontOptions, PtFrame } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter, type PtAdapterSettings } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
const deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string): void => {
  if (problems.length < 40) problems.push(m);
};

type V3 = [number, number, number];

const PLANES = ['radiance', 'diffuse', 'specular', 'normalViewZ', 'motionRoughness', 'albedo', 'specularFactor', 'emission'] as const;

interface Case {
  scene: string;
  /** Pan instead of orbit (a camera inside a closed building must not orbit). */
  pan?: boolean;
  size?: number;
  settings?: PtAdapterSettings;
  /** Planes compared on rgb only: the alpha of the diffuse plane is the first bounce distance, which differs by design on an alpha MASK scene (V211: a cutout skip moves the first bounce). */
  rgbOnly?: readonly (typeof PLANES)[number][];
}

const CASES: Record<string, Case> = {
  cornell: { scene: 'cornell', size: 128 },
  'sponza-white': { scene: 'sponza-white', pan: true },
  'tex-checker': { scene: 'tex-checker' },
  pbr: { scene: 'restir-pbr-lamps' },
  // OpenPBR + ReSTIR GI: the realtime preset's reduced secondary material is refused with GI, so this case keeps the full material
  'pbr-full': { scene: 'restir-pbr-lamps', settings: { materialLod: 'full' } },
  'restir-tex': { scene: 'restir-tex-lamps' },
  'many-lights': { scene: 'many-lights-64' },
  lamps: { scene: 'sponza-lamps', pan: true },
  'lights-mix-lamps': { scene: 'lights-mix-lamps' },
  // alpha MASK with the exact shadow policy (alphaShadow 'policy' with alphaPolicy exact; the weighted policies hash their own per-ray random numbers: not per-pixel comparable)
  // the same without the realtime preset (full materials, level-0 textures, Owen-Sobol): separates a preset effect from a frame-plane effect
  'foliage-plain': { scene: 'foliage-mask', rgbOnly: ['diffuse'], settings: { mode: undefined, frame: true, alphaShadow: 'policy' } },
  'foliage-tex0': { scene: 'foliage-mask', rgbOnly: ['diffuse'], settings: { alphaShadow: 'policy', textureLod: 0 } },
  'foliage-matfull': { scene: 'foliage-mask', rgbOnly: ['diffuse'], settings: { alphaShadow: 'policy', materialLod: 'full' } },
  foliage: { scene: 'foliage-mask', rgbOnly: ['diffuse'], settings: { alphaShadow: 'policy' } },
  // P4.1c regression: the cutout test of the wavefront's intersect kernel must read the texture with the same (widened, depth >= materialLodDepth) footprint as the megakernel (`PtwfConfig.lodTexDepth`)
  // `foliage` above is the depth-1 case (every indirect hit reduced); this one moves the threshold to depth 2 over 4 bounces, so the bias is applied at some depths and not at others
  'foliage-lod2': { scene: 'foliage-mask', rgbOnly: ['diffuse'], settings: { alphaShadow: 'policy', maxDepth: 4, materialLodDepth: 2 } },
  'tex-mask': { scene: 'tex-mask', rgbOnly: ['diffuse'], settings: { alphaShadow: 'policy', maxDepth: 3 } },
  // V830: the wavefront has no frameMedia (V7.5), so these cases pin it off on both schedulers (V5.1d: the scatter point is the guide).
  // V5.1d: media (free flight and interface skips in the intersect kernel, the scatter vertex at the top of shade). The realtime preset's materialLod 'secondary' is refused with media on the wavefront.
  'vol-smoke': { scene: 'vol-cornell-smoke', settings: { frameMedia: false, materialLod: 'full' } },
  'vol-cloud': { scene: 'vol-grid-cloud', settings: { frameMedia: false, materialLod: 'full' } },
  'vol-emit': { scene: 'vol-emit-sphere', settings: { frameMedia: false, materialLod: 'full' } },
  'vol-smoke-d4': { scene: 'vol-cornell-smoke', settings: { frameMedia: false, materialLod: 'full', maxDepth: 4 } },
  // the smoke cube 1 mm off the floor: vol-cornell-smoke's coplanar cube-bottom / floor faces make ~0.1% of paths depend on the last bit of a scatter point (compiler contraction), see the scene's comment
  'vol-smoke-lift': { scene: 'vol-cornell-smoke-lift', settings: { frameMedia: false, materialLod: 'full', maxDepth: 4 } },
  // control: the same without the realtime preset (Owen-Sobol, full materials): separates a preset effect from a frame-plane effect
  'vol-smoke-plain': { scene: 'vol-cornell-smoke', settings: { frameMedia: false, mode: undefined, frame: true } },
};

function orbit(scene: SceneDesc, frames: number, stepDeg: number, pan: boolean): PtLookAtCamera[] {
  const c = scene.camera;
  if (pan) {
    const f: V3 = [c.target[0] - c.position[0], c.target[1] - c.position[1], c.target[2] - c.position[2]];
    const right: V3 = [-f[2] / Math.hypot(f[0], f[2]), 0, f[0] / Math.hypot(f[0], f[2])];
    return Array.from({ length: frames }, (_, i): PtLookAtCamera => {
      const a = ((i - (frames - 1) / 2) * stepDeg * Math.PI) / 180;
      const cs = Math.cos(a);
      const sn = Math.sin(a);
      const k = 0.03 * (i - (frames - 1) / 2);
      const pos: V3 = [c.position[0] + right[0] * k, c.position[1], c.position[2] + right[2] * k];
      return { position: pos, target: [pos[0] + f[0] * cs + f[2] * sn, pos[1] + f[1], pos[2] - f[0] * sn + f[2] * cs], up: [c.up[0], c.up[1], c.up[2]], yFovDeg: c.yFovDeg };
    });
  }
  const d: V3 = [c.position[0] - c.target[0], c.position[1] - c.target[1], c.position[2] - c.target[2]];
  return Array.from({ length: frames }, (_, i): PtLookAtCamera => {
    const a = ((i - (frames - 1) / 2) * stepDeg * Math.PI) / 180;
    const cs = Math.cos(a);
    const sn = Math.sin(a);
    return { position: [c.target[0] + d[0] * cs + d[2] * sn, c.position[1], c.target[2] - d[0] * sn + d[2] * cs], target: [c.target[0], c.target[1], c.target[2]], up: [c.up[0], c.up[1], c.up[2]], yFovDeg: c.yFovDeg };
  });
}

interface Agree {
  maxRel: number;
  /** Pixels (over all frames) with a relative difference above the tolerance. */
  over: number;
  /** Pixels whose four floats are bit-identical. */
  same: number;
  total: number;
  /** Per-channel relative difference, floor 1e-6 absolute (a strict view; cancellation in `radiance - direct` shows up here). */
  maxRelChannel: number;
  sumRel: number;
  rels: number[];
  /** The first pixels over the tolerance: `pixel: megakernel | wavefront` (all four floats), for the notes. */
  examples: string[];
}

/** Mean |value| of the first three channels (the floor of the per-pixel relative difference: 1e-3 of it, as in wf-p5-check, so a dim pixel's last-ulp sums do not read as a disagreement). */
function meanAbs(a: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 4) s += Math.abs(a[i] as number) + Math.abs(a[i + 1] as number) + Math.abs(a[i + 2] as number);
  return s / Math.max(1, (a.length / 4) * 3);
}

function compare(a: Float32Array, b: Float32Array, tol: number, into: Agree, channels = 4): void {
  const floor = 1e-3 * meanAbs(a);
  for (let i = 0; i < a.length; i += 4) {
    let diff = 0;
    let size = 0;
    let identical = true;
    for (let k = 0; k < channels; k++) {
      const x = a[i + k] as number;
      const y = b[i + k] as number;
      if (!Object.is(x, y)) identical = false;
      if (Number.isNaN(x) || Number.isNaN(y)) {
        diff = Infinity;
        continue;
      }
      diff = Math.max(diff, Math.abs(x - y));
      size = Math.max(size, Math.abs(x), Math.abs(y), floor);
      into.maxRelChannel = Math.max(into.maxRelChannel, Math.abs(x - y) / Math.max(Math.abs(x), Math.abs(y), 1e-6));
    }
    const rel = size > 0 ? diff / size : diff > 0 ? Infinity : 0;
    into.maxRel = Math.max(into.maxRel, rel);
    into.sumRel += rel;
    if (rel > tol) {
      into.over++;
      if (into.examples.length < 3) into.examples.push(`px ${i / 4}: [${Array.from(a.subarray(i, i + 4), (v) => v.toPrecision(6)).join(', ')}] | [${Array.from(b.subarray(i, i + 4), (v) => v.toPrecision(6)).join(', ')}]`);
    }
    if (identical) into.same++;
    into.total++;
    if (rel > 1e-7 && into.rels.length < 4096) into.rels.push(rel);
  }
}

const fresh = (): Agree => ({ maxRel: 0, over: 0, same: 0, total: 0, maxRelChannel: 0, sumRel: 0, rels: [], examples: [] });

interface Opts {
  frames: number;
  step: number;
  tol: number;
  restir: PtRestirOptions | null;
  frameEmission?: 'none' | 'primary' | 'mirror';
  packing: 'packed' | 'split';
  size: number;
  res: [number, number] | null;
  timing: boolean;
  rounds: number;
  batch: number;
  minMs: number;
  agree: boolean;
  /** Also render the megakernel built for the other scene packing (same maths, other compiled code) and report its radiance disagreement with the first (`<case>_control_*`, not gated). */
  control: boolean;
  wavefront: Partial<PtWavefrontOptions>;
  maxDepth: number;
}

/** ms per frame of `n` frames recorded back to back into one command buffer (nothing read back; the one wait is the end of the batch). */
async function timeBatch(device: GPUDevice, kernel: PtMegakernel | PtWavefront, cams: PtLookAtCamera[], n: number): Promise<number> {
  const e = device.createCommandEncoder({ label: 'timing batch' });
  for (let i = 0; i < n; i++) {
    kernel.nextFrame(cams[i & 1] as PtLookAtCamera);
    kernel.encode(e, 1);
  }
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  device.queue.submit([e.finish()]);
  await device.queue.onSubmittedWorkDone();
  return (performance.now() - t0) / n;
}

async function timeCase(tag: string, device: GPUDevice, mk: PtMegakernel, wf: PtWavefront, cams: PtLookAtCamera[], o: Opts): Promise<void> {
  mk.setCamera(cams[0] as PtLookAtCamera);
  wf.setCamera(cams[0] as PtLookAtCamera);
  // warm up (pipelines, bind groups, clocks) and size the batch from a probe: >= minMs per sample
  await timeBatch(device, mk, cams, 4);
  await timeBatch(device, wf, cams, 4);
  const probe = Math.max(await timeBatch(device, mk, cams, 8), await timeBatch(device, wf, cams, 8));
  const n = o.batch > 0 ? o.batch : Math.max(8, Math.min(200, Math.ceil(o.minMs / Math.max(probe, 0.05))));
  const a: number[] = [];
  const b: number[] = [];
  for (let r = 0; r < o.rounds; r++) {
    // ABBA: even rounds mk first, odd rounds wavefront first
    if (r % 2 === 0) {
      a.push(await timeBatch(device, mk, cams, n));
      b.push(await timeBatch(device, wf, cams, n));
    } else {
      b.push(await timeBatch(device, wf, cams, n));
      a.push(await timeBatch(device, mk, cams, n));
    }
  }
  const sorted = (v: number[]) => [...v].sort((x, y) => x - y);
  const med = (v: number[]) => sorted(v)[Math.floor(v.length / 2)] as number;
  metrics[`${tag}_time_batch_frames`] = n;
  metrics[`${tag}_time_megakernel_ms_min`] = Math.min(...a);
  metrics[`${tag}_time_megakernel_ms_median`] = med(a);
  metrics[`${tag}_time_megakernel_ms_max`] = Math.max(...a);
  metrics[`${tag}_time_wavefront_ms_min`] = Math.min(...b);
  metrics[`${tag}_time_wavefront_ms_median`] = med(b);
  metrics[`${tag}_time_wavefront_ms_max`] = Math.max(...b);
  const ratios = b.map((v, i) => v / (a[i] as number));
  metrics[`${tag}_time_ratio_wf_over_mk_min`] = Math.min(...ratios);
  metrics[`${tag}_time_ratio_wf_over_mk_median`] = med(ratios);
  metrics[`${tag}_time_ratio_wf_over_mk_max`] = Math.max(...ratios);
}

async function runCase(name: string, c: Case, o: Opts): Promise<void> {
  const tag = `${name}${o.restir ? (o.restir.gi ? '_restirgi' : '_restir') : ''}`;
  let scene = getScene(c.scene);
  if (c.size ?? (c.scene === 'cornell' ? o.size : 0)) {
    const s = c.size ?? o.size;
    scene = { ...scene, film: { ...scene.film, width: s, height: s } };
  }
  const settings: PtAdapterSettings = { nee: true, mode: 'realtime', scenePacking: o.packing, maxDepth: o.maxDepth, rrStartDepth: 0, ...(o.restir ? { restir: o.restir } : {}), ...(o.frameEmission ? { frameEmission: o.frameEmission } : {}), ...(c.settings ?? {}) };
  const adapter = new PtMegakernelAdapter(settings);
  await adapter.load(scene);
  const mk = adapter.renderer as PtMegakernel;
  const wf: PtWavefront = await adapter.createWavefrontKernel({ wavefront: o.wavefront });
  metrics[`${tag}_wavefront_max_kernel_bytes`] = wf.wgslBytes;
  for (const [k, v] of Object.entries(wf.kernelBytes)) metrics[`${tag}_wavefront_${k}_bytes`] = v as number;
  metrics[`${tag}_megakernel_bytes`] = mk.wgslBytes;
  const device = adapter.gpuContext!.device;
  if (o.res) {
    mk.setFilm(o.res[0], o.res[1]);
    wf.setFilm(o.res[0], o.res[1]);
  }
  const w = o.res ? o.res[0] : scene.film.width;
  const h = o.res ? o.res[1] : scene.film.height;
  const cams = orbit(scene, o.frames, o.step, !!c.pan);
  mk.setFrameIndex(0);
  wf.setFrameIndex(0);
  mk.setPrevCamera(null);
  wf.setPrevCamera(null);
  mk.setCamera(cams[0] as PtLookAtCamera);
  wf.setCamera(cams[0] as PtLookAtCamera);
  if (!o.agree) {
    await timeCase(tag, device, mk, wf, cams, o);
    wf.destroy();
    adapter.dispose();
    return;
  }
  const agree = Object.fromEntries(PLANES.map((p) => [p, fresh()])) as Record<(typeof PLANES)[number], Agree>;
  let identityWorst = 0;
  let nonFinite = 0;
  // control: a second megakernel for the other scene packing, compared with the first (the floor of "per pixel" for a scene whose paths amplify ulp noise)
  const ctlAdapter = o.control ? new PtMegakernelAdapter({ ...settings, scenePacking: o.packing === 'packed' ? 'split' : 'packed' }) : null;
  if (ctlAdapter) await ctlAdapter.load(scene);
  const ctl = ctlAdapter ? (ctlAdapter.renderer as PtMegakernel) : null;
  const ctlAgree = fresh();
  if (ctl) {
    if (o.res) ctl.setFilm(o.res[0], o.res[1]);
    ctl.setFrameIndex(0);
    ctl.setPrevCamera(null);
    ctl.setCamera(cams[0] as PtLookAtCamera);
  }
  for (let f = 0; f < cams.length; f++) {
    if (f > 0) {
      mk.nextFrame(cams[f] as PtLookAtCamera);
      wf.nextFrame(cams[f] as PtLookAtCamera);
    }
    const e1 = device.createCommandEncoder({ label: 'mk frame' });
    mk.encode(e1, 1);
    device.queue.submit([e1.finish()]);
    const e2 = device.createCommandEncoder({ label: 'wf frame' });
    wf.encode(e2, 1);
    device.queue.submit([e2.finish()]);
    const a: PtFrame = await mk.readFrame();
    const b: PtFrame = await wf.readFrame();
    if (ctl) {
      if (f > 0) ctl.nextFrame(cams[f] as PtLookAtCamera);
      const dev = ctlAdapter!.gpuContext!.device;
      const e3 = dev.createCommandEncoder({ label: 'control frame' });
      ctl.encode(e3, 1);
      dev.queue.submit([e3.finish()]);
      compare(a.radiance, (await ctl.readFrame()).radiance, o.tol, ctlAgree, 3);
    }
    for (const p of PLANES) compare(a[p], b[p], o.tol, agree[p], c.rgbOnly?.includes(p) ? 3 : 4);
    for (let i = 0; i < b.radiance.length; i += 4) {
      for (let k = 0; k < 3; k++) {
        const rec = (b.diffuse[i + k] as number) * (b.albedo[i + k] as number) + (b.specular[i + k] as number) * (b.specularFactor[i + k] as number) + (b.emission[i + k] as number);
        const want = b.radiance[i + k] as number;
        if (!Number.isFinite(rec) || !Number.isFinite(want)) nonFinite++;
        else identityWorst = Math.max(identityWorst, Math.abs(rec - want) / Math.max(Math.abs(want), 1e-3));
      }
    }
  }
  let worstPlane = 0;
  for (const p of PLANES) {
    const g = agree[p];
    metrics[`${tag}_${p}_rel_max`] = g.maxRel;
    metrics[`${tag}_${p}_rel_mean`] = g.sumRel / Math.max(1, g.total);
    metrics[`${tag}_${p}_pixels_over_tol`] = g.over;
    metrics[`${tag}_${p}_bit_identical_frac`] = g.same / Math.max(1, g.total);
    metrics[`${tag}_${p}_rel_channel_max`] = g.maxRelChannel;
    worstPlane = Math.max(worstPlane, g.maxRel);
    if (g.over > 0) note(`${tag}: plane ${p}: ${g.over} of ${g.total} pixels differ by more than ${o.tol} (max ${g.maxRel}); first: ${g.examples.join('; ')}`);
  }
  if (ctl) {
    metrics[`${tag}_control_packing_radiance_rel_max`] = ctlAgree.maxRel;
    metrics[`${tag}_control_packing_radiance_over_tol`] = ctlAgree.over;
    if (ctlAgree.over > 0) note(`${tag}: CONTROL (megakernel vs megakernel, other packing, not gated): ${ctlAgree.over} of ${ctlAgree.total} radiance pixels differ (max ${ctlAgree.maxRel})`);
    ctlAdapter!.dispose();
  }
  metrics[`${tag}_plane_rel_max`] = worstPlane;
  metrics[`${tag}_identity_rel_max`] = identityWorst;
  metrics[`${tag}_non_finite`] = nonFinite;
  metrics[`${tag}_pixels`] = w * h;
  metrics[`${tag}_disagree_mismatch`] = worstPlane > o.tol ? 1 : 0;
  metrics[`${tag}_identity_mismatch`] = identityWorst > 1e-5 || nonFinite > 0 ? 1 : 0;
  if (o.timing) await timeCase(tag, device, mk, wf, cams, o);
  wf.destroy();
  adapter.dispose();
}

try {
  const args = getArgs();
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  const names = (args.cases ?? 'cornell,sponza-white,tex-checker,pbr').split(',');
  // `gi` / `giu` (P5): ReSTIR GI on top of DI (biased defaults / both unbiased): the wavefront's shade reads the same GI reservoirs the megakernel's does
  // `sharedHit: false` on both: the megakernel's realtime preset adds `sharedHit` (V-buffer barycentrics, unorm16: viewZ differs by 7e-5 from a traced hit), which the wavefront does not have (D32)
  const restirBase: PtRestirOptions | null = args.restir === undefined || args.restir === 'off' ? null : args.restir === 'biased' ? {} : args.restir === 'gi' ? { gi: {} } : args.restir === 'giu' ? { bias: 'unbiased', initialVisibility: false, gi: { bias: 'unbiased' } } : { bias: 'unbiased', initialVisibility: false };
  // `sharedhit=natural` (issue #20, Q.1124b): leave `sharedHit` to the realtime preset (the megakernel then shares the primary hit, the wavefront cannot), as `realtime-pipeline` runs it. The two kernels then differ per pixel at
  // the shared hits' edges (not an error): use it with `agree=0` for timing only.
  const restir: PtRestirOptions | null = restirBase && (args.sharedhit === 'natural' ? restirBase : { ...restirBase, sharedHit: false });
  const wavefront: Partial<PtWavefrontOptions> = { ...(args.appends ? { appends: args.appends as 'atomic' | 'subgroup' | 'auto' } : {}), ...(args.sort ? { sort: args.sort as 'none' | 'material' | 'octant' | 'both' } : {}) };
  const opts: Opts = {
    frames: numberArg(args, 'frames', 6),
    step: numberArg(args, 'step', 1),
    tol: numberArg(args, 'tol', 1e-5),
    restir,
    ...(args.emit ? { frameEmission: args.emit as 'none' | 'primary' | 'mirror' } : {}),
    packing: (args.packing ?? 'packed') as 'packed' | 'split',
    size: numberArg(args, 'size', 128),
    res: args.res ? (args.res.split('x').map(Number) as [number, number]) : null,
    timing: numberArg(args, 'timing', 0) === 1,
    rounds: numberArg(args, 'rounds', 5),
    batch: numberArg(args, 'batch', 0),
    minMs: numberArg(args, 'minms', 250),
    agree: numberArg(args, 'agree', 1) === 1,
    control: numberArg(args, 'control', 0) === 1,
    wavefront,
    maxDepth: numberArg(args, 'maxdepth', 2),
  };
  if (opts.timing) metrics.timing_best_effort = 1;
  for (const n of names) {
    const c = CASES[n];
    if (!c) throw new Error(`unknown case '${n}' (have ${Object.keys(CASES).join(', ')})`);
    await runCase(n, c, opts);
  }
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult({ scene: 'wf-frame-check', renderer: 'ours', config: { cases: names.join(','), frames: opts.frames, restir: args.restir ?? 'off', emit: args.emit ?? 'default', packing: opts.packing, res: args.res ?? 'film', timing: opts.timing, wavefront: JSON.stringify(wavefront) }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } }, { adapter: adapterSummary, deviceErrors });
  if (total > 0) throw new Error(`wf-frame-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
