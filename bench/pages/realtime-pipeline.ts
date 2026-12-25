/**
 * realtime-pipeline (P4.5 / P4.6 / P4.7; docs/internal/design/realtime.md section 5): the library's real-time path through the shared chain, NO cache.
 *
 *   node bench/runner/run.ts --page realtime-pipeline --timeout 3600000 --load-wait 0 --args scenes=sponza-white scenarios=static,path,timing
 *
 * Kernel (`mode: 'realtime'`, frame planes, maxDepth 2, optional ReSTIR) at `res` (960x540) -> Denoiser SVGF -> [reactive mask] -> pmndrs/upscaler, 2x
 * (1920x1080) -> tonemap. References are OUR OWN plain path tracer at the same path length (maxDepth 2, no RR), rendered at the display size and box-
 * resampled to the render size, so every stage is compared with the same estimator's expectation (the pbrt / Mitsuba references are 8 vertices).
 *
 *  static   a cut to the scene's camera, `frames` frames, per variant; checkpoints `checkpoints` (frames after the cut): raw / denoised / final against the
 *           reference: relMSE, relBias, LDR-FLIP (flip=1; final and denoised only). Flicker (per-pixel mean |dL| over frames stableFrom..frames / reference luma)
 *           per stage. Lag = first checkpoint whose final relMSE is within 10% of the last.
 *  control  N11.5: the upscaler alone, fed the noise-free reference (resampled to the render size) for `controlFrames` static frames: its mean bias.
 *  path     a `pathFrames`-frame orbit + dolly around the camera target, per variant: boil (Denoiser scorecard calm, bench/realtime/boil.ts) of the final and the
 *           denoised stage, k = 1 and 4; per-pose error against our own references (`pathRefs` poses, `pathRefSpp` spp) of the final stage.
 *  timing   provisional per-stage wall times (batched submissions, `session.timeStages`) at the render / display size.
 *
 *  schedtiming  issue #20 (Q.1124b): the schedulers INTERLEAVED per round in one page (same device, scene copy, chain and clocks), instead of `timing` run once per `scheduler=`. Arms (`sched=`, default
 *           `mk,wf`; with ReSTIR `mk,mkns,wf`): `mk` the adapter's own megakernel (the realtime preset adds restir.sharedHit), `mkns` a megakernel with sharedHit false (what the wavefront has), `wf` the plain
 *           wavefront with the same options. First a per-pixel agreement run (`agreeFrames` frames of a short orbit, f32 planes read back; `wf` against `mkns` (or `mk` without ReSTIR) is the gate, `mk` against `mkns`
 *           is reported, not gated: shared hits move edge pixels), then per stage (`schedStages=trace,pack,post,frame`) `schedRounds` rounds, one batch per arm per round, order alternating (ABBA for two arms): ms per
 *           iteration (median, min, max), the per-round ratio against the first arm, and the CPU ms per iteration spent before the final wait (`_cpu`: encode + writeBuffer for trace / pack, the whole queueing loop for
 *           frame). `frame - (trace + pack + post + tonemap)` per arm is the queued-frame overlap loss. BEST EFFORT: the load is recorded by the runner.
 *  confcheck R7: the confidence pass against closed forms (moved-object boxes vs the CPU twin; the local light detector's noise floor and response on rt-gate-lamp).
 *  gate     R8 (bench/realtime/gate.ts): the gate scenes and failure scenarios (alpha, glossy, open, thin, cut, spin, disocclusion, lamp-switch, lamp-fade) per variant:
 *           mean / max final relMSE, relBias, FLIP, boil and lag against our own references; one command: `--args scenarios=gate [gate=cut,spin] [gateVariants=svgf,svgf-reactive]
 *           [res=480x270] [gateRefSpp=256] [gateStaticFrames=32]` (docs/internal/design/realtime.md section 6).
 *
 * Args: scheduler=megakernel|wavefront (the kernel of the chain; P4.1b / P4.2a)  scenes=sponza-white,sponza-lamps  restir=off,on,gi,giu (P5: DI + GI, GI unbiased)  scenarios=static,control,path,timing  variants=svgf,none (static)  pathVariants=svgf,svgf-reactive,recurrent,oidn-fast,none
 *       res=960x540 (display 2x; a scene whose film is not 16:9 uses its film as the render size)  frames=64  checkpoints=1,2,4,8,16,32,64  stableFrom=32
 *       pathFrames=64  pathUpload=16,32 (final frames of the path uploaded as PFM; path metrics also count flashes, `_flash_up|spike_final1|den1_k2|k4`, boil.ts)
 *       pathRefs=3  pathRefSpp=512  pathRefFrom=<url dir of an earlier run's pathref PFMs>  pathRefHave=21,42 (the poses that dir has)  refSpp=2048  refFile=<url> (static reference of the FIRST scene)
 *       flip=1  upload=1  maxDepth=2
 *       jitter=sampler,upscaler,centre (N11.2: who owns the camera jitter, one chain per value, tags get `_j<owner>`; `upscaler` = the upscaler core's per-frame offset through
 *       `integrator.cameraJitter: 'engine'`, megakernel without ReSTIR only; `control` runs for `sampler` only)
 *       emisT=off,on,on:0.1:1,on:0.1:0:0.02 (P4.5c / V925: the emission plane's temporal pass per config: `off` = the plain plane, the upscaler alone accumulates it; `on[:alpha[:clip[:validateDepth]]]` (validateDepth > 0 = history validity test, max relative depth error per tap, normals cos >= 0.9) = reprojected history, V7.4; default: the session default, one config)
 *       spp=1,2,4 (R3: samples per pixel and frame, a list = one pass per value, `_spp<N>` in the keys)  policy=cap,rr1,thr0.05,rr2+thr0.02 (R3 termination: `cap` = depth cap only, the real-time default; `rrN` = Russian roulette from depth N; `thrV` = `integrator.throughputCutoff` V, biased; a list = one kernel per policy, `_<policy>` in the keys; use maxDepth=4)
 *       restT=off,on (V890 timing, `timing` scenario only: the chain's denoiser per value, `off` = the timing variant's built-in denoiser (SVGF), `on` = the rest-plane
 *       accumulator (`RestTemporalArm`, `RealtimeSessionOptions.restTemporal`) in its place; the values are INTERLEAVED per round (`timingRounds`=5, order alternates, `restWarm`=32
 *       frames after each switch so the accumulator is past its young-history extra blur), keys `<tag>_restOff_time_*` / `<tag>_restOn_time_*`, paired per-round ratios
 *       `<tag>_rest_ratio_<v>_vs_<first>_<stage>`; needs a `frameMedia` kernel, i.e. a media scene: scenes=vol-cornell-fog. Unset: the timing scenario is unchanged)
 *       emitThreshold=0 (>0: luminance of the reference above which a pixel is an emitter: per-region relMSE / flicker, `_emit` / `_rest`)  ad=frameEmission:none,k:v (extra adapter settings of the kernel)  candidates=8 spatial=2 historyCap=20 bias=biased|unbiased vis=0|1 (ReSTIR initialVisibility)  reactiveCap=8  dn=k:v;diffuse.k:v (SVGF options of the static / path chains, bench/realtime/denoiser-arg.ts)  timingMin=250  timingVariant=svgf|oidn-fast|none (the chain's denoiser in the timing scenario)
 */
import type { PtFrame, PtIntegratorOptions, PtLookAtCamera, PtMegakernel, PtRestirOptions } from '@pmndrs/pathtracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { compareImages, relMseMap } from '../metrics/metrics.ts';
import { flipLdr } from '../metrics/flip.ts';
import { readPFM } from '../metrics/pfm.ts';
import type { Image } from '../src/adapter.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, uploadImage, watchDevice } from '../runner/page-client.ts';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import { getScene } from '../scenes/index.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { BoilMeter, tonemappedLuma } from '../realtime/boil.ts';
import { readTextureR32f as readR32f, readTextureRgba16f, resample, type PipelineStage } from '../realtime/chain.ts';
import { autoExposureCpu } from '../realtime/chain-math.ts';
import { RealtimePipelineSession } from '../realtime/session.ts';
import { parseDenoiserArg } from '../realtime/denoiser-arg.ts';
import { accumulateAgreement, freshAgreement, FRAME_PLANES, worstRel } from '../realtime/frame-agree.ts';
import { GATE_ENTRIES, combineRefs, gateEntry, summariseScores, type GateEntry } from '../realtime/gate.ts';
import { lampEditor } from '../realtime/gate-lights.ts';
import { growBox, insideBoxes, lightChangeMagnitude, worldPositionOf, type ConfidenceSettings } from '../realtime/confidence.ts';
import { RestTemporalArm } from '../realtime/rest-temporal.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

type Img = { width: number; height: number; channels: number; data: Float32Array };
const metrics: Record<string, number> = {};
const notes: Record<string, unknown> = {};
const STAGES = ['raw', 'denoised', 'final'] as const;

/** Chain variants: the denoiser (and the reactive mask) of the arm. */
const VARIANTS: Record<string, { denoise: 'svgf' | 'recurrent' | 'oidn' | 'none'; reactive: boolean; oidn?: { moving: 'fast'; stillSamples: number; hold: boolean }; /** R7: renderer-driven history confidence (needs a session built with `confidence`) */ conf?: ConfidenceSettings; /** R7 comparator: a light edit cuts every history (what the daylight controls do) */ cutOnLight?: boolean }> = {
  svgf: { denoise: 'svgf', reactive: false },
  'svgf-reactive': { denoise: 'svgf', reactive: true },
  recurrent: { denoise: 'recurrent', reactive: false },
  'oidn-fast': { denoise: 'oidn', reactive: false, oidn: { moving: 'fast', stillSamples: Infinity, hold: false } },
  none: { denoise: 'none', reactive: false },
  // R7 (docs/internal/design/realtime.md section 7): the renderer tells the chain a light changed.
  'svgf-cut': { denoise: 'svgf', reactive: false, cutOnLight: true },
  'svgf-conf-global': { denoise: 'svgf', reactive: true, conf: { light: 'global' } },
  'svgf-conf-local': { denoise: 'svgf', reactive: true, conf: { light: 'local' } },
  'svgf-conf-motion': { denoise: 'svgf', reactive: false, conf: { light: 'global', reactive: false } },
  'svgf-conf-motion-g1': { denoise: 'svgf', reactive: false, conf: { light: 'global', reactive: false, gain: 1 } },
  'svgf-conf-motion-h8': { denoise: 'svgf', reactive: false, conf: { light: 'global', reactive: false, hold: 8 } },
  'svgf-conf-local-motion': { denoise: 'svgf', reactive: false, conf: { light: 'local', reactive: false } },
  'svgf-conf-mask': { denoise: 'svgf', reactive: true, conf: { light: 'global', motion: false } },
  'svgf-conf-objects': { denoise: 'svgf', reactive: true, conf: { light: 'off', objects: true } },
};

async function fetchPfmOrNull(path: string): Promise<Img | null> {
  const r = await fetch(path);
  if (!r.ok) return null;
  const buf = new Uint8Array(await r.arrayBuffer());
  if (buf[0] !== 0x50 || (buf[1] !== 0x46 && buf[1] !== 0x66)) return null; // Vite answers unknown paths with index.html
  return readPFM(buf) as unknown as Img;
}

/** Our own reference: the accumulating plain kernel (NEE, maxDepth `maxDepth`, no RR) at `spp`, size w x h, camera `camera`. */
async function ownReference(scene: SceneDesc, w: number, h: number, spp: number, camera: PtLookAtCamera, maxDepth: number, seed = 4242, lamps?: [number, number]): Promise<Img> {
  const adapter = new PtMegakernelAdapter({ nee: true, ...(lamps ? { scenePacking: 'packed' } : {}) });
  await adapter.load(scene);
  if (lamps) lampEditor(adapter).set(lamps); // the gate's lamp room: emission scales of the two lamps (the image is linear in them)
  const kernel = adapter.renderer as PtMegakernel;
  const device = adapter.gpuContext!.device;
  kernel.setFilm(w, h);
  kernel.setCamera(camera);
  kernel.setLimits({ maxDepth, rrStartDepth: 0 });
  kernel.setSeed(seed);
  {
    const e = device.createCommandEncoder();
    kernel.reset(e);
    device.queue.submit([e.finish()]);
  }
  for (let n = 0; n < spp; n += 8) {
    const e = device.createCommandEncoder();
    kernel.encode(e, Math.min(8, spp - n));
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone(); // one ~0.5 s chunk in flight
  }
  const img = await kernel.readImage();
  adapter.dispose();
  return { width: img.width, height: img.height, channels: 4, data: img.data };
}

const lum = (d: Float32Array, i: number, c: number) => 0.2126 * (d[i * c] as number) + 0.7152 * (d[i * c + 1] as number) + 0.0722 * (d[i * c + 2] as number);

/** Emitter mask of a reference: luminance above `threshold`, dilated by one pixel (the silhouette). 1 = emitter pixel. */
function emitterMask(ref: Img, threshold: number): Uint8Array {
  const { width: w, height: h } = ref;
  const hot = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) hot[i] = lum(ref.data, i, ref.channels) > threshold ? 1 : 0;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (!hot[y * w + x]) continue;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (x + dx >= 0 && y + dy >= 0 && x + dx < w && y + dy < h) out[(y + dy) * w + x + dx] = 1;
    }
  return out;
}

/** Mean of `values` over the mask pixels (`inside` true) or the others; NaN when empty. */
function maskedMean(values: ArrayLike<number>, mask: Uint8Array, inside: boolean): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < mask.length; i++) if ((mask[i] === 1) === inside) {
    s += values[i] as number;
    n++;
  }
  return n ? s / n : NaN;
}

/** Pixels of an rgba16float texture readback with a channel at the f16 clamp of `pipePack` (65000 rounds to >= 64992), over the three signal textures. */
async function clampHits(device: GPUDevice, textures: GPUTexture[]): Promise<number> {
  let hits = 0;
  for (const t of textures) {
    const img = await readTextureRgba16f(device, t);
    for (let i = 0; i < img.width * img.height; i++) if ((img.data[i * 4] as number) >= 64000 || (img.data[i * 4 + 1] as number) >= 64000 || (img.data[i * 4 + 2] as number) >= 64000) hits++;
  }
  return hits;
}

/** Orbit + dolly around the camera target: yaw +-5 degrees about the target, 12% dolly in, smoothstep ends. */
function pathCamera(base: PtLookAtCamera, s: number): PtLookAtCamera {
  const k = s * s * (3 - 2 * s);
  const yaw = ((10 * Math.PI) / 180) * (k - 0.5);
  const d = [base.position[0] - base.target[0], base.position[1] - base.target[1], base.position[2] - base.target[2]] as const;
  const scale = 1 - 0.12 * k;
  const c = Math.cos(yaw);
  const sn = Math.sin(yaw);
  const pos: [number, number, number] = [base.target[0] + scale * (d[0] * c + d[2] * sn), base.target[1] + scale * d[1], base.target[2] + scale * (-d[0] * sn + d[2] * c)];
  return { ...base, position: pos };
}

function halfBits(v: number): number {
  const f32 = new Float32Array([v]);
  const x = new Uint32Array(f32.buffer)[0] as number;
  const sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (e <= 0) return e < -10 ? sign : sign | ((m | 0x800000) >> (14 - e));
  if (e >= 31) return sign | 0x7c00;
  m = m + 0x1000;
  if (m & 0x800000) {
    m = 0;
    e++;
  }
  return sign | (e << 10) | (m >> 13);
}

/** Linear RGBA f32 -> an rgba16float texture (row 0 = top). */
function writeRgba16f(device: GPUDevice, texture: GPUTexture, img: Img): void {
  const { width: w, height: h } = img;
  const half = new Uint16Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    for (let c = 0; c < 3; c++) half[i * 4 + c] = halfBits(img.data[i * img.channels + c] as number);
    half[i * 4 + 3] = 0x3c00;
  }
  device.queue.writeTexture({ texture }, half, { bytesPerRow: w * 8 }, { width: w, height: h });
}

/**
 * Gate scenario (R8): every entry of `GATE_ENTRIES` (bench/realtime/gate.ts) through the chain, per variant. Truth = our own references (plain tracer at the
 * chain's path length, `gateRefSpp`), combined linearly per frame; per scored frame: final relMSE / relBias against the truth, FLIP on a few frames, boil on
 * camera paths, lag after an event. Plus one static control per scene (the settled error with no motion: what the path numbers are to be read against).
 */
async function runGate(args: Record<string, string>, gateRows: string[]): Promise<void> {
  const ids = (args.gate ?? 'all') === 'all' ? GATE_ENTRIES.map((e) => e.id) : args.gate!.split(',');
  const variants = (args.gateVariants ?? 'svgf').split(',');
  const [width, height] = (args.res ?? '480x270').split('x').map(Number) as [number, number];
  const displayWidth = 2 * width;
  const displayHeight = 2 * height;
  const refSpp = numberArg(args, 'gateRefSpp', 256);
  const maxDepth = numberArg(args, 'maxDepth', 2);
  const doFlip = numberArg(args, 'flip', 1) === 1;
  const staticFrames = numberArg(args, 'gateStaticFrames', 32);
  const warm = numberArg(args, 'gateWarm', 4);
  const reactiveCap = numberArg(args, 'reactiveCap', 8);
  const adapterExtra = Object.fromEntries((args.ad ?? '').split(',').filter(Boolean).map((kv) => { const [k, v] = kv.split(':'); return [k, v === 'true' ? true : v === 'false' ? false : Number.isFinite(Number(v)) ? Number(v) : v]; }));
  const refCache = new Map<string, Img>();
  const refFor = async (scene: SceneDesc, camera: PtLookAtCamera, lamps?: [number, number]): Promise<Img> => {
    const key = `${scene.name}|${JSON.stringify(camera)}|${lamps ? lamps.join(',') : ''}`;
    let r = refCache.get(key);
    if (!r) {
      const t0 = performance.now();
      r = await ownReference(scene, displayWidth, displayHeight, refSpp, camera, maxDepth, 4242, lamps);
      refCache.set(key, r);
      notes[`gate_ref_${refCache.size}`] = `${key.slice(0, 90)}: ${((performance.now() - t0) / 1000).toFixed(1)} s, ${refSpp} spp`;
    }
    return r;
  };
  for (const id of ids) {
    const e = gateEntry(id);
    const scene = getScene(e.scene);
    const base = scene.camera as PtLookAtCamera;
    const isLamp = !!e.lamps;
    const refs: Img[] = [];
    for (const r of e.refs) refs.push(await refFor(scene, r.camera(base), r.lamps));
    const needReactive = variants.includes('svgf-reactive');
    const session = await RealtimePipelineSession.create({ scene, width, height, displayWidth, displayHeight, maxDepth, adapter: { ...adapterExtra, ...(args.scheduler === 'wavefront' ? { scheduler: 'wavefront' } : {}) }, ...(needReactive ? { reactive: { cap: reactiveCap } } : {}), ...gateSessionExtras(variants) });
    const device = session.device;
    deviceErrors = watchDevice(device);
    adapterSummary = session.adapter.gpuContext!.summary;
    const lamps = isLamp ? lampEditor(session.adapter) : null;
    // Static control (baseline svgf chain, no motion, `gateStaticFrames` frames) at the entry's truth poses: the path numbers are read against it (a view's own
    // error floor differs a lot between poses and scenes). Camera paths: every truth frame; events: the last frame (its final lamp state / pose).
    const staticAt: number[] = [];
    {
      const staticFramesOf = !isLamp && e.eventAt === undefined ? Array.from({ length: e.frames }, (_, f) => f).filter((f) => e.truth(f)) : [e.frames - 1];
      applyGateVariant(session, 'svgf');
      for (const f of staticFramesOf) {
        const w = e.truth(f) as number[];
        const truth = combineRefs(refs, w) as unknown as Img;
        lamps?.set(e.lamps ? e.lamps(f) : [1, 1]);
        session.cutNext();
        const cam = e.camera(base, f);
        for (let k = 0; k < staticFrames; k++) await session.frame(cam, { tonemap: false });
        await device.queue.onSubmittedWorkDone();
        const fin = await readTextureRgba16f(device, session.arm.stage('final'));
        const m = compareImages(fin as unknown as Image, truth as unknown as Image);
        metrics[`gate_${id}_static_f${f}_relmse`] = m.relMse;
        metrics[`gate_${id}_static_f${f}_relbias`] = m.relBias;
        staticAt.push(m.relMse);
      }
    }
    const staticMean = staticAt.reduce((a, v) => a + v, 0) / staticAt.length;
    metrics[`gate_${id}_static_relmse`] = staticMean;
    for (const variant of variants) {
      applyGateVariant(session, variant);
      const meter = new BoilMeter(1, 2);
      const relmse: number[] = new Array(e.frames).fill(NaN);
      const relbias: number[] = new Array(e.frames).fill(NaN);
      const flips: number[] = [];
      const key = `gate_${id}_${variant}`;
      const flipFrames = new Set<number>([e.frames - 1, ...(e.eventAt !== undefined ? [e.eventAt + 1, e.eventAt + 4] : [])]);
      let prevLamps: [number, number] | null = null;
      lamps?.set([1, 1]);
      session.cutNext();
      for (let f = 0; f < e.frames; f++) {
        if (lamps && e.lamps) {
          const k = e.lamps(f);
          if (!prevLamps || k[0] !== prevLamps[0] || k[1] !== prevLamps[1]) {
            lamps.set(k);
            signalLightChange(session, variant, prevLamps, k);
          }
          prevLamps = k;
        }
        const cam = e.camera(base, f);
        await session.frame(cam, { tonemap: false });
        await device.queue.onSubmittedWorkDone();
        const w = f < warm ? null : e.truth(f); // the first frames after the start cut are not scored (the upscaler's first frame varies between runs: 0.016-0.33)
        const needBoil = !isLamp;
        if (w || needBoil) {
          const fin = await readTextureRgba16f(device, session.arm.stage('final'));
          if (w) {
            const truth = combineRefs(refs, w) as unknown as Img;
            const m = compareImages(fin as unknown as Image, truth as unknown as Image);
            relmse[f] = m.relMse;
            relbias[f] = m.relBias;
            if (doFlip && (flipFrames.has(f) || !isLamp)) flips.push(flipLdr(fin as unknown as Image, truth as unknown as Image).mean);
          }
          if (needBoil) {
            const mo = await readTextureRgba16f(device, session.arm.tex.motion);
            const vz = await readR32f(device, session.arm.tex.viewZ);
            const mz = await readR32f(device, session.arm.tex.motionZ);
            const motion = new Float32Array(width * height * 2);
            for (let i = 0; i < width * height; i++) {
              motion[i * 2] = mo.data[i * 4] as number;
              motion[i * 2 + 1] = mo.data[i * 4 + 1] as number;
            }
            if (f === 0) meter.restart();
            meter.push({ luma: tonemappedLuma(fin.data, displayWidth, displayHeight), width: displayWidth, height: displayHeight, motion, viewZ: vz, motionZ: mz, mw: width, mh: height });
          }
        }
      }
      const sum = summariseScores(relmse, e.eventAt);
      const scored = relbias.filter(Number.isFinite);
      metrics[`${key}_relmse_mean`] = sum.mean;
      metrics[`${key}_relmse_max`] = sum.max;
      metrics[`${key}_relmse_settled`] = sum.settled;
      metrics[`${key}_relbias_mean`] = scored.reduce((a, v) => a + v, 0) / Math.max(1, scored.length);
      metrics[`${key}_relbias_absmax`] = scored.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
      if (flips.length) metrics[`${key}_flip_mean`] = flips.reduce((a, v) => a + v, 0) / flips.length;
      if (e.eventAt !== undefined) {
        metrics[`${key}_lag_frames`] = sum.lag;
        metrics[`${key}_pre_relmse`] = relmse[e.eventAt - 1] as number;
        for (const d of [0, 1, 2, 4, 8, 16]) if (e.eventAt + d < e.frames) {
          metrics[`${key}_post${d}_relmse`] = relmse[e.eventAt + d] as number;
          metrics[`${key}_post${d}_relbias`] = relbias[e.eventAt + d] as number;
        }
      }
      if (!isLamp) metrics[`${key}_boil_final1`] = meter.result().boil;
      notes[`${key}_relmse_series`] = relmse.map((v, f) => (Number.isFinite(v) ? `f${f}:${Number(v.toPrecision(3))}` : '')).filter(Boolean).join(' ');
      notes[`${key}_relbias_series`] = relbias.map((v, f) => (Number.isFinite(v) ? `f${f}:${Number((100 * v).toPrecision(3))}%` : '')).filter(Boolean).join(' ');
      const st = staticMean;
      metrics[`${key}_motion_ratio`] = sum.mean / st;
      gateRows.push(`| ${id} | ${e.scene} | ${variant} | ${sum.mean.toExponential(2)} | ${sum.max.toExponential(2)} | ${st.toExponential(2)} | ${(sum.mean / st).toFixed(2)} | ${(100 * (metrics[`${key}_relbias_absmax`] as number)).toFixed(1)}% | ${metrics[`${key}_flip_mean`] !== undefined ? (metrics[`${key}_flip_mean`] as number).toFixed(4) : '-'} | ${e.eventAt !== undefined ? sum.lag : '-'} | ${isLamp ? '-' : (metrics[`${key}_boil_final1`] as number).toFixed(4)} |`);
    }
    lamps?.set([1, 1]);
    session.destroy();
  }
}

/** Extra session options of the gate variants (R7 confidence settings are wired here). */
function gateSessionExtras(variants: string[]): Record<string, unknown> {
  return variants.some((v) => VARIANTS[v]?.conf) ? { confidence: { light: 'off' } } : {};
}

/** Variant switch of the gate: the denoiser / reactive mask of `VARIANTS`. */
function applyGateVariant(session: RealtimePipelineSession, name: string): void {
  const v = VARIANTS[name];
  if (!v) throw new Error(`unknown variant ${name} (${Object.keys(VARIANTS).join(', ')})`);
  session.setDenoiser(v.denoise, v.oidn ?? {});
  session.arm.reactiveEnabled = v.reactive;
  if (session.arm.confidence) session.arm.setConfidence(v.conf ?? null);
}

/** A renderer-side light edit happened between two frames: tell the chain (R7). `svgf-cut` cuts every history instead (the daylight controls' behaviour); the baselines ignore it. */
function signalLightChange(session: RealtimePipelineSession, variant: string, before: [number, number] | null, after: [number, number]): void {
  if (!before) return; // the first state is not a change
  if (VARIANTS[variant]?.cutOnLight) session.cutNext();
  else session.arm.signalLightChange(lightChangeMagnitude(before, after));
}

async function readRgba8(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const { width: w, height: h } = texture;
  const stride = Math.ceil((w * 4) / 256) * 256;
  const staging = device.createBuffer({ size: stride * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: stride, rowsPerImage: h }, { width: w, height: h });
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(raw.subarray(y * stride, y * stride + w * 4), y * w * 4);
  return out;
}

/**
 * confcheck (R7): the confidence pass against closed forms on `rt-gate-lamp`. (1) moved-object boxes: the pass's mask against the CPU twin (the box around `mover`, position rebuilt
 * from the kernel's viewZ). (2) the local light detector: its mask in a static scene with the level forced to 1 (the noise floor: what a region that did not change reads) and
 * after lamp A switches off (inside the pixels that lose > 30% of their light vs the pixels that lose < 5%: where the detector fires).
 */
async function runConfCheck(args: Record<string, string>): Promise<void> {
  const [width, height] = (args.res ?? '480x270').split('x').map(Number) as [number, number];
  const scene = getScene('rt-gate-lamp');
  const base = scene.camera as PtLookAtCamera;
  const session = await RealtimePipelineSession.create({ scene, width, height, displayWidth: 2 * width, displayHeight: 2 * height, maxDepth: 2, adapter: {}, confidence: { light: 'off' } });
  const device = session.device;
  deviceErrors = watchDevice(device);
  adapterSummary = session.adapter.gpuContext!.summary;
  const lamps = lampEditor(session.adapter);
  session.setDenoiser('svgf');
  const arm = session.arm;
  // (1) boxes
  arm.setConfidence({ light: 'off', objects: true, motion: false });
  const box = growBox({ min: [-1.55, 0, -1.15], max: [-0.85, 0.9, -0.45] }, 0.02);
  arm.setMovedBoxes([box]);
  session.cutNext();
  for (let f = 0; f < 3; f++) await session.frame(base, { tonemap: false });
  await device.queue.onSubmittedWorkDone();
  {
    const mask = await readRgba8(device, arm.confidence!.mask);
    const vz = await readR32f(device, arm.tex.viewZ);
    let inside = 0;
    let mismatch = 0;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const z = vz[y * width + x] as number;
      const want = z < 0 && insideBoxes(worldPositionOf(base, width / height, width, height, x, y, z), [box]);
      const got = (mask[(y * width + x) * 4] as number) > 127;
      if (want) inside++;
      if (want !== got) mismatch++;
    }
    metrics.confcheck_objects_inside_px = inside;
    metrics.confcheck_objects_mismatch_px = mismatch;
  }
  // (2) the local detector: noise floor (no change, level forced to 1 every frame), then lamp A off
  arm.setConfidence({ light: 'local', motion: false });
  arm.setMovedBoxes([]);
  lamps.set([1, 1]);
  session.cutNext();
  const refA = await ownReference(scene, width, height, 128, base, 2, 4242, [1, 0]);
  const refB = await ownReference(scene, width, height, 128, base, 2, 4242, [0, 1]);
  const changed = new Uint8Array(width * height);
  const unchanged = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const a = lum(refA.data, i, refA.channels);
    const share = a / (a + lum(refB.data, i, refB.channels) + 1e-4);
    changed[i] = share > 0.3 ? 1 : 0;
    unchanged[i] = share < 0.05 ? 1 : 0;
  }
  metrics.confcheck_changed_px = changed.reduce((a, b) => a + b, 0);
  metrics.confcheck_unchanged_px = unchanged.reduce((a, b) => a + b, 0);
  const maskStats = async (tag: string) => {
    const m = await readRgba8(device, arm.confidence!.mask);
    let ac = 0, nc = 0, au = 0, nu = 0, all = 0;
    for (let i = 0; i < width * height; i++) {
      const v = (m[i * 4] as number) / 255;
      all += v;
      if (changed[i]) { ac += v; nc++; }
      if (unchanged[i]) { au += v; nu++; }
    }
    metrics[`confcheck_${tag}_mask_all`] = all / (width * height);
    metrics[`confcheck_${tag}_mask_changed`] = nc ? ac / nc : NaN;
    metrics[`confcheck_${tag}_mask_unchanged`] = nu ? au / nu : NaN;
  };
  for (let f = 0; f < 12; f++) {
    arm.signalLightChange(0.5); // level 1 every frame, nothing changed
    await session.frame(base, { tonemap: false });
    if (f === 4 || f === 11) { await device.queue.onSubmittedWorkDone(); await maskStats(`still_f${f}`); }
  }
  lamps.set([0, 1]);
  for (let d = 0; d < 6; d++) {
    if (d === 0) arm.signalLightChange(0.5);
    await session.frame(base, { tonemap: false });
    await device.queue.onSubmittedWorkDone();
    await maskStats(`switch_post${d}`);
  }
  lamps.set([1, 1]);
  session.destroy();
}

try {
  const args = getArgs();
  const sceneNames = (args.scenes ?? 'sponza-white').split(',');
  const restirModes = (args.restir ?? 'off').split(',');
  // N11.2: who owns the camera jitter, one chain per value (sampler = today; upscaler = its per-frame sequence through `integrator.cameraJitter: 'engine'`; centre = no jitter)
  const jitters = (args.jitter ?? 'sampler').split(',') as Array<'sampler' | 'upscaler' | 'centre'>;
  const scenarios = (args.scenarios ?? 'static,path,timing').split(',');
  const staticVariants = (args.variants ?? 'svgf,none').split(',');
  const pathVariants = (args.pathVariants ?? 'svgf,svgf-reactive,oidn-fast,none').split(',');
  // #27: path frames whose final image is uploaded whatever `upload` says (by-eye flash check), e.g. `pathUpload=16,32,48`.
  const pathUpload = (args.pathUpload ?? '').split(',').filter(Boolean).map(Number);
  const frames = numberArg(args, 'frames', 64);
  const checkpoints = (args.checkpoints ?? '1,2,4,8,16,32,64').split(',').map(Number).filter((f) => f <= frames);
  const stableFrom = numberArg(args, 'stableFrom', Math.min(32, frames - 1));
  const pathFrames = numberArg(args, 'pathFrames', 64);
  const pathRefs = numberArg(args, 'pathRefs', 3);
  const pathRefSpp = numberArg(args, 'pathRefSpp', 512);
  const refSpp = numberArg(args, 'refSpp', 2048);
  const maxDepth = numberArg(args, 'maxDepth', 2);
  const doFlip = numberArg(args, 'flip', 1) === 1;
  const doUpload = numberArg(args, 'upload', 1) === 1;
  const controlFrames = numberArg(args, 'controlFrames', 32);
  const reactiveCap = numberArg(args, 'reactiveCap', 8);
  const emitThreshold = numberArg(args, 'emitThreshold', 0);
  // P4.5c: emission-plane temporal configs; R3: samples per frame and termination policies.
  const emisConfigs = (args.emisT ?? '').split(',').filter(Boolean).map((c) => {
    const [kind, a, k, v, rg, sp] = c.split(':');
    if (kind !== 'off' && kind !== 'on') throw new Error(`emisT ${c}: use off | on[:alpha[:clip[:validateDepth[:r|s[:spill]]]]]`);
    // P4.5e spill flags: t = tonemapped blend + clip, g = no history where this frame's 3x3 emission is zero, n = nearest tap across a lamp edge
    const spill = [...(sp ?? '')].reduce((m, ch) => m | ({ t: 1, g: 2, n: 4 } as Record<string, number>)[ch]!, 0);
    if ([...(sp ?? '')].some((ch) => !'tgn'.includes(ch))) throw new Error(`emisT ${c}: spill flags are t, g, n`);
    return { name: kind === 'off' ? 'emisOff' : `emisOn${a ? `_a${a}` : ''}${k ? `_c${k}` : ''}${v ? `_v${v}` : ''}${rg === 'r' ? '_range' : rg === 's' ? '_still' : ''}${sp ? `_sp${sp}` : ''}`, enabled: kind === 'on', alpha: a ? Number(a) : 0.1, clip: k ? Number(k) : 0, validateDepth: v ? Number(v) : 0, validateRange: rg === 'r', validateStill: rg === 's', spill };
  });
  const emisList: ({ name: string; enabled: boolean; alpha: number; clip: number; validateDepth: number; validateRange: boolean; validateStill: boolean; spill: number } | null)[] = emisConfigs.length ? emisConfigs : [null];
  // V890: rest-plane accumulator off / on in the timing scenario (interleaved per round).
  const restList = (args.restT ?? '').split(',').filter(Boolean);
  for (const r of restList) if (r !== 'off' && r !== 'on') throw new Error(`restT ${r}: use off | on`);
  const sppList = (args.spp ?? '').split(',').filter(Boolean).map(Number);
  const sppIter: (number | null)[] = sppList.length ? sppList : [null];
  const policyNames = (args.policy ?? '').split(',').filter(Boolean);
  const parsePolicy = (name: string): { rrStartDepth: number; throughputCutoff: number } => {
    let rrStartDepth = 0;
    let throughputCutoff = 0;
    for (const part of name.split('+')) {
      if (part === 'cap') continue;
      const m = /^(rr|thr)(\d*\.?\d+)$/.exec(part);
      if (!m) throw new Error(`policy ${name}: use cap | rr<depth> | thr<value>, joined with +`);
      if (m[1] === 'rr') rrStartDepth = Number(m[2]);
      else throughputCutoff = Number(m[2]);
    }
    return { rrStartDepth, throughputCutoff };
  };
  const policyIter: (string | null)[] = policyNames.length ? policyNames : [null];
  const denoiserArg = parseDenoiserArg(args.dn);
  const adapterExtra = Object.fromEntries((args.ad ?? '').split(',').filter(Boolean).map((kv) => { const [k, v] = kv.split(':'); return [k, v === 'true' ? true : v === 'false' ? false : Number.isFinite(Number(v)) ? Number(v) : v]; }));
  const needReactive = [...staticVariants, ...pathVariants, args.timingVariant ?? ''].includes('svgf-reactive');
  const needConf = [...staticVariants, ...pathVariants, args.timingVariant ?? ''].some((v) => v.startsWith('svgf-conf'));
  // restir=on: DI; gi: DI + GI (both `bias`); giu: DI + GI, both unbiased (DI without initial visibility); gi_spatial / gi_temporal / gi_radius tune the GI passes (P5).
  const restirOptions = (mode = 'on'): PtRestirOptions => {
    const unbiased = mode === 'giu';
    const bias = unbiased ? 'unbiased' : ((args.bias ?? 'unbiased') as 'biased' | 'unbiased');
    return { candidates: numberArg(args, 'candidates', 8), spatial: numberArg(args, 'spatial', 2), ...(args.historyCap !== undefined ? { historyCap: numberArg(args, 'historyCap', 20) } : {}), bias, ...(unbiased ? { initialVisibility: false } : args.vis !== undefined ? { initialVisibility: args.vis === '1' } : {}), ...(mode === 'gi' || unbiased ? { gi: { bias: unbiased ? 'unbiased' : (args.gi_bias ?? 'biased') as 'biased' | 'unbiased', spatial: numberArg(args, 'gi_spatial', 1), temporal: numberArg(args, 'gi_temporal', 1) === 1, spatialRadius: numberArg(args, 'gi_radius', 16) } } : {}) };
  };
  const rows: string[] = [];
  const pathRows: string[] = [];
  const gateRows: string[] = [];
  let firstConfig = true;
  if (scenarios.includes('gate')) await runGate(args, gateRows);
  if (scenarios.includes('confcheck')) await runConfCheck(args);

  for (const sceneName of scenarios.every((x) => x === 'gate' || x === 'confcheck') ? [] : sceneNames) {
    const scene = isInterior(sceneName) ? await loadInterior(sceneName) : getScene(sceneName);
    const film = scene.film;
    const wide = Math.abs(film.width / film.height - 16 / 9) < 0.01;
    const [width, height] = wide ? ((args.res ?? '960x540').split('x').map(Number) as [number, number]) : [film.width, film.height];
    const displayWidth = 2 * width;
    const displayHeight = 2 * height;
    const baseCam = scene.camera as PtLookAtCamera;
    // Static reference (display size, box-resampled to the render size). Rendered once per scene.
    let staticRef: Img | null = null;
    let refRender: Img | null = null;
    let refDisplay: Img | null = null;
    let masks: Record<PipelineStage, Uint8Array> | null = null;
    const needStatic = scenarios.some((s) => ['static', 'control'].includes(s));
    if (needStatic) {
      if (args.refFile && sceneName === sceneNames[0]) {
        staticRef = await fetchPfmOrNull(args.refFile);
        if (!staticRef) throw new Error(`refFile ${args.refFile}: not found`);
        notes[`${sceneName}_reference`] = `refFile ${args.refFile}`;
      } else {
        const t0 = performance.now();
        staticRef = await ownReference(scene, displayWidth, displayHeight, refSpp, baseCam, maxDepth);
        notes[`${sceneName}_reference`] = `ours: plain megakernel, NEE, maxDepth ${maxDepth}, no RR, ${refSpp} spp, ${displayWidth}x${displayHeight}`;
        notes[`${sceneName}_reference_render_s`] = (performance.now() - t0) / 1000;
        if (doUpload) await uploadImage(`reference-${sceneName}-${refSpp}spp`, staticRef as never);
      }
      refDisplay = staticRef.width === displayWidth ? staticRef : resample(staticRef, displayWidth, displayHeight);
      refRender = resample(refDisplay, width, height);
      let mean = 0;
      for (let i = 0; i < refDisplay.width * refDisplay.height; i++) mean += lum(refDisplay.data, i, refDisplay.channels);
      metrics[`${sceneName}_reference_mean_luma`] = mean / (refDisplay.width * refDisplay.height);
      if (emitThreshold > 0) {
        masks = { final: emitterMask(refDisplay, emitThreshold), denoised: emitterMask(refRender, emitThreshold), raw: emitterMask(refRender, emitThreshold) };
        metrics[`${sceneName}_emitter_pixel_frac`] = (masks.final as Uint8Array).reduce((a, b) => a + b, 0) / (refDisplay.width * refDisplay.height);
      }
    }
    const refFor = (stage: PipelineStage) => (stage === 'final' ? (refDisplay as Img) : (refRender as Img));

    // Path references (our own, a few poses at the display size).
    const poses = Array.from({ length: pathRefs }, (_, i) => Math.round(((i + 1) * (pathFrames - 1)) / pathRefs));
    const pathRefImgs = new Map<number, Img>();
    if (scenarios.includes('path') && pathRefs > 0) {
      for (const f of poses) {
        const t0 = performance.now();
        // P4.5e: `pathRefFrom=<url dir>` reuses the path references an earlier run uploaded (`pathref-<scene>-f<f>-<pathRefSpp>spp.pfm`)
        // `pathRefHave=21,42`: only these poses are fetched, the others are rendered (a fetch of a missing file is a console 404, which fails the run)
        const have = args.pathRefHave === undefined || args.pathRefHave.split(',').map(Number).includes(f);
        const reused = args.pathRefFrom && have ? await fetchPfmOrNull(`${args.pathRefFrom}/pathref-${sceneName}-f${f}-${pathRefSpp}spp.pfm`) : null;
        if (args.pathRefFrom && have && !reused) throw new Error(`pathRefFrom ${args.pathRefFrom}: no pathref for pose ${f}`);
        const r = reused ?? (await ownReference(scene, displayWidth, displayHeight, pathRefSpp, pathCamera(baseCam, f / (pathFrames - 1)), maxDepth, 777 + f));
        pathRefImgs.set(f, r);
        notes[`${sceneName}_pathref_${f}_s`] = (performance.now() - t0) / 1000;
        if (doUpload && !reused) await uploadImage(`pathref-${sceneName}-f${f}-${pathRefSpp}spp`, r as never);
      }
    }

    for (const [restirMode, jitter] of restirModes.flatMap((m) => jitters.map((j): [string, 'sampler' | 'upscaler' | 'centre'] => [m, j]))) for (const policy of policyIter) {
      const pol = policy ? parsePolicy(policy) : { rrStartDepth: 0, throughputCutoff: 0 };
      const tag = `${sceneName}_${restirMode === 'off' ? 'nee' : restirMode === 'on' ? 'restir' : restirMode}${args.jitter === undefined ? '' : `_j${jitter}`}${policy ? `_${policy.replace('+', '_')}` : ''}`;
      const session = await RealtimePipelineSession.create({ scene, width, height, displayWidth, displayHeight, maxDepth, jitter, rrStartDepth: pol.rrStartDepth, ...(emisConfigs.length ? { emissionTemporal: {} } : {}), adapter: { ...adapterExtra, ...(pol.throughputCutoff > 0 ? { throughputCutoff: pol.throughputCutoff } : {}), ...(args.scheduler === 'wavefront' ? { scheduler: 'wavefront' } : {}) }, ...(restirMode !== 'off' ? { restir: restirOptions(restirMode) } : {}), ...(needReactive ? { reactive: { cap: reactiveCap } } : {}), ...(needConf ? { confidence: { light: 'off' } } : {}), ...(denoiserArg ? { denoiser: denoiserArg } : {}) });
      const device = session.device;
      deviceErrors = watchDevice(device);
      adapterSummary = session.adapter.gpuContext!.summary;
      notes[`${tag}_sampler`] = 'bluenoise (realtime preset; ReSTIR binds the texture too since P4.2e)';
      notes[`${tag}_jitter`] = jitter;
      notes[`${tag}_scheduler`] = args.scheduler === 'wavefront' ? 'wavefront (plain, P4.1b / P4.2a)' : 'megakernel';
      notes[`${tag}_adapter`] = JSON.stringify(session.adapter.info.config);
      if (policy) notes[`${tag}_policy`] = `${policy}: maxDepth ${maxDepth}, RR from depth ${pol.rrStartDepth || 'off'}, throughput cutoff ${pol.throughputCutoff || 'off'}`;
      const setEmis = (e: (typeof emisList)[number]): void => {
        if (e) session.arm.emissionTemporal = { enabled: e.enabled, alpha: e.alpha, clip: e.clip, validateDepth: e.validateDepth, validateRange: e.validateRange, validateStill: e.validateStill, spill: e.spill };
      };
      const setVariant = (name: string) => {
        const v = VARIANTS[name];
        if (!v) throw new Error(`unknown variant ${name} (${Object.keys(VARIANTS).join(', ')})`);
        session.setDenoiser(v.denoise, v.oidn ?? {});
        session.arm.reactiveEnabled = v.reactive;
        if (session.arm.confidence) session.arm.setConfidence(v.conf ?? null);
      };
      const uploadEmissionPlanes = async (prefix: string): Promise<void> => {
        const arm = session.arm as unknown as { tex: Record<string, GPUTexture>; emisHist?: [GPUTexture, GPUTexture]; emisIndex: number };
        await uploadImage(`${prefix}-emission`, await readTextureRgba16f(device, arm.tex.emission as GPUTexture));
        if (arm.emisHist) await uploadImage(`${prefix}-emishist`, await readTextureRgba16f(device, arm.emisHist[arm.emisIndex] as GPUTexture));
      };
      const measure = async (prefix: string, upload: boolean, stages: readonly PipelineStage[] = STAGES): Promise<void> => {
        await device.queue.onSubmittedWorkDone();
        for (const stage of stages) {
          const img = await readTextureRgba16f(device, session.arm.stage(stage));
          const r = refFor(stage);
          const m = compareImages(img as unknown as Image, r as unknown as Image);
          metrics[`${prefix}_${stage}_relmse`] = m.relMse;
          metrics[`${prefix}_${stage}_relbias`] = m.relBias;
          metrics[`${prefix}_${stage}_firefly_pct`] = m.fireflyPct;
          if (doFlip && stage !== 'raw') {
            const fl = flipLdr(img as unknown as Image, r as unknown as Image);
            metrics[`${prefix}_${stage}_flip`] = fl.mean;
            let mx = 0;
            for (let i = 0; i < fl.map.length; i++) if (fl.map[i]! > mx) mx = fl.map[i]!;
            metrics[`${prefix}_${stage}_flip_max`] = mx;
          }
          if (masks) {
            const map = relMseMap(img as unknown as Image, r as unknown as Image);
            metrics[`${prefix}_${stage}_relmse_emit`] = maskedMean(map, masks[stage], true);
            metrics[`${prefix}_${stage}_relmse_rest`] = maskedMean(map, masks[stage], false);
            // energy in the emitter region and outside it: sum(test) / sum(reference) - 1 (the emitters dominate the total of a scene with lamps: a global relBias is mostly theirs)
            for (const inside of [true, false]) {
              let st = 0;
              let sr = 0;
              for (let i = 0; i < masks[stage].length; i++) if ((masks[stage][i] === 1) === inside) for (let c = 0; c < 3; c++) {
                st += img.data[i * img.channels + c] as number;
                sr += r.data[i * r.channels + c] as number;
              }
              metrics[`${prefix}_${stage}_relbias_${inside ? 'emit' : 'rest'}`] = st / sr - 1;
            }
          }
          if (upload && doUpload) await uploadImage(`${prefix}-${stage}`, img);
        }
        // P4.5e: the emission plane and the emission history at the render size, for the spill split (bench/realtime/emission-spill.ts)
        if (upload && doUpload && emitThreshold > 0) await uploadEmissionPlanes(prefix);
        metrics[`${prefix}_clamp_hits`] = await clampHits(device, [session.arm.tex.diffuse, session.arm.tex.specular, session.arm.tex.raw]);
      };

      // ---- static
      if (scenarios.includes('static')) {
        for (const variantBase of staticVariants) for (const emis of emisList) for (const sp of sppIter) {
          const variant = `${variantBase}${emis ? `_${emis.name}` : ''}${sp !== null ? `_spp${sp}` : ''}`;
          setVariant(variantBase);
          setEmis(emis);
          if (sp !== null) session.spp = sp;
          session.cutNext();
          for (let f = 1; f <= frames; f++) {
            await session.frame(baseCam, { tonemap: f === frames });
            if (f === stableFrom) session.arm.startFlicker();
            if (f >= stableFrom) session.arm.stepFlicker();
            if (checkpoints.includes(f)) await measure(`${tag}_static_${variant}_f${f}`, f === 1 || f === frames);
            else await device.queue.onSubmittedWorkDone();
          }
          if (frames > stableFrom) {
            const fl = await session.arm.readFlicker();
            for (const stage of STAGES) {
              const { map, width: fw, height: fh } = fl[stage];
              const r = refFor(stage);
              let s = 0;
              for (let i = 0; i < map.length; i++) s += (map[i] as number) / (lum(r.data, i, r.channels) + 0.01);
              if (r.width !== fw || r.height !== fh) throw new Error('flicker: size mismatch');
              metrics[`${tag}_static_${variant}_${stage}_flicker`] = s / map.length;
              if (masks) {
                const rel = new Float32Array(map.length);
                for (let i = 0; i < map.length; i++) rel[i] = (map[i] as number) / (lum(r.data, i, r.channels) + 0.01);
                metrics[`${tag}_static_${variant}_${stage}_flicker_emit`] = maskedMean(rel, masks[stage], true);
                metrics[`${tag}_static_${variant}_${stage}_flicker_rest`] = maskedMean(rel, masks[stage], false);
                metrics[`${tag}_static_${variant}_${stage}_absflicker_emit`] = maskedMean(map, masks[stage], true);
              }
            }
          }
          // lag: first checkpoint within 10% of the last checkpoint's final relMSE
          const last = metrics[`${tag}_static_${variant}_f${checkpoints[checkpoints.length - 1]}_final_relmse`] as number;
          const lagAt = checkpoints.find((f) => (metrics[`${tag}_static_${variant}_f${f}_final_relmse`] as number) <= 1.1 * last);
          metrics[`${tag}_static_${variant}_lag_frames`] = lagAt ?? -1;
          for (const f of checkpoints) {
            const k = `${tag}_static_${variant}_f${f}`;
            rows.push(`| ${tag} | ${variant} | ${f} | ${(metrics[`${k}_raw_relmse`] as number).toExponential(2)} | ${(metrics[`${k}_denoised_relmse`] as number).toExponential(2)} | ${(metrics[`${k}_final_relmse`] as number).toExponential(2)} | ${(100 * (metrics[`${k}_raw_relbias`] as number)).toFixed(1)}% / ${(100 * (metrics[`${k}_denoised_relbias`] as number)).toFixed(1)}% / ${(100 * (metrics[`${k}_final_relbias`] as number)).toFixed(1)}% | ${doFlip ? (metrics[`${k}_final_flip`] as number).toFixed(4) : '-'} |`);
          }
        }
        // The plane identity of the real-time kernel (diffuse x albedo + specular x specFactor + emission = beauty).
        const fr = await session.kernel.readFrame();
        let worst = 0;
        const n = fr.width * fr.height;
        for (let i = 0; i < n; i++)
          for (let c = 0; c < 3; c++) {
            const j = i * 4 + c;
            const b = fr.radiance[j] as number;
            worst = Math.max(worst, Math.abs((fr.diffuse[j] as number) * (fr.albedo[j] as number) + (fr.specular[j] as number) * (fr.specularFactor[j] as number) + (fr.emission[j] as number) - b) / (Math.abs(b) + 1e-3));
          }
        metrics[`${tag}_plane_identity_max_rel`] = worst;
        // Auto-exposure (X5): the GPU reduction of the `final` stage (@pmndrs/downsampler ScalarReduction) against its CPU twin on the same texels.
        if (args.autoExposure === '1') {
          session.arm.tonemap('auto');
          await device.queue.onSubmittedWorkDone();
          const gpuExposure = await session.arm.readExposure();
          const cpu = autoExposureCpu((await readTextureRgba16f(device, session.arm.stage('final'))).data);
          metrics[`${tag}_auto_exposure_gpu`] = gpuExposure;
          metrics[`${tag}_auto_exposure_cpu`] = cpu.exposure;
          metrics[`${tag}_auto_exposure_rel_err`] = Math.abs(gpuExposure - cpu.exposure) / cpu.exposure;
          // Provisional cost: 32 back-to-back tonemaps, auto vs fixed (wall clock of queued submissions, one wait; the cost of the two reduction dispatches).
          for (const mode of ['fixed', 'auto'] as const) {
            const t0 = performance.now();
            for (let i = 0; i < 32; i++) session.arm.tonemap(mode === 'auto' ? 'auto' : 1);
            await device.queue.onSubmittedWorkDone();
            metrics[`${tag}_tonemap_${mode}_ms`] = (performance.now() - t0) / 32;
          }
        }
      }

      // ---- control (N11.5): the upscaler alone on a noise-free input
      if (scenarios.includes('control') && restirMode === 'off' && jitter === 'sampler') {
        setVariant('none');
        session.cutNext();
        await session.frame(baseCam); // depth / motion guides of the reference view
        for (let f = 0; f < controlFrames; f++) {
          writeRgba16f(device, session.arm.color, refRender as Img);
          session.arm.upscale(baseCam, f === 0);
          await device.queue.onSubmittedWorkDone();
        }
        const img = await readTextureRgba16f(device, session.arm.stage('final'));
        const m = compareImages(img as unknown as Image, refDisplay as unknown as Image);
        metrics[`${tag}_control_final_relbias`] = m.relBias;
        metrics[`${tag}_control_final_relmse`] = m.relMse;
        // Baseline: the same chain without the upscaler's temporal path = the reference through the f16 round trip and the 2x resampling.
        const soft = resample(refRender as Img, displayWidth, displayHeight);
        const ms = compareImages(soft as unknown as Image, refDisplay as unknown as Image);
        metrics[`${tag}_control_resample_relbias`] = ms.relBias;
        metrics[`${tag}_control_resample_relmse`] = ms.relMse;
        if (doUpload) await uploadImage(`${tag}-control-final`, img);
      }

      // ---- path
      if (scenarios.includes('path')) {
        for (const variantBase of pathVariants) for (const emis of emisList) for (const sp of sppIter) {
          const variant = `${variantBase}${emis ? `_${emis.name}` : ''}${sp !== null ? `_spp${sp}` : ''}`;
          setVariant(variantBase);
          setEmis(emis);
          if (sp !== null) session.spp = sp;
          const meters = { final1: new BoilMeter(1, 2), final4: new BoilMeter(4, 2), den1: new BoilMeter(1, 1), albedo1: new BoilMeter(1, 1) };
          session.cutNext();
          const errs: string[] = [];
          for (let f = 0; f < pathFrames; f++) {
            const cam = pathCamera(baseCam, f / (pathFrames - 1));
            await session.frame(cam, { tonemap: false });
            await device.queue.onSubmittedWorkDone();
            // Readbacks (outside any timing): final + denoised luma, the motion planes of the frame.
            const fin = await readTextureRgba16f(device, session.arm.stage('final'));
            const den = await readTextureRgba16f(device, session.arm.stage('denoised'));
            const mo = await readTextureRgba16f(device, session.arm.tex.motion);
            const vz = await readR32f(device, session.arm.tex.viewZ);
            const mz = await readR32f(device, session.arm.tex.motionZ);
            const alb = await readTextureRgba16f(device, session.arm.tex.albedo);
            const motion = new Float32Array(width * height * 2);
            for (let i = 0; i < width * height; i++) {
              motion[i * 2] = mo.data[i * 4] as number;
              motion[i * 2 + 1] = mo.data[i * 4 + 1] as number;
            }
            const guides = { motion, viewZ: vz, motionZ: mz, mw: width, mh: height };
            const lf = tonemappedLuma(fin.data, displayWidth, displayHeight);
            if (f === 0) for (const m of Object.values(meters)) m.restart();
            meters.final1.push({ luma: lf, width: displayWidth, height: displayHeight, ...guides });
            meters.final4.push({ luma: lf, width: displayWidth, height: displayHeight, ...guides });
            meters.den1.push({ luma: tonemappedLuma(den.data, width, height), width, height, ...guides });
            meters.albedo1.push({ luma: tonemappedLuma(alb.data, width, height), width, height, ...guides });
            if (pathUpload.includes(f)) await uploadImage(`${tag}-path-${variant}-f${f}-final`, fin);
            const ref = pathRefImgs.get(f);
            if (ref) {
              const m = compareImages(fin as unknown as Image, ref as unknown as Image);
              const fl = doFlip ? flipLdr(fin as unknown as Image, ref as unknown as Image).mean : null;
              const key = `${tag}_path_${variant}_pose${f}`;
              metrics[`${key}_final_relmse`] = m.relMse;
              metrics[`${key}_final_relbias`] = m.relBias;
              metrics[`${key}_final_firefly_pct`] = m.fireflyPct;
              if (fl !== null) metrics[`${key}_final_flip`] = fl;
              if (emitThreshold > 0) {
                // emitter region of this pose's own reference (P4.5c): relMSE / energy of the lamps, as the static `_emit` metrics
                const mask = emitterMask(ref, emitThreshold);
                metrics[`${key}_final_relmse_emit`] = maskedMean(relMseMap(fin as unknown as Image, ref as unknown as Image), mask, true);
                let st = 0;
                let sr = 0;
                for (let i = 0; i < mask.length; i++) if (mask[i] === 1) for (let c = 0; c < 3; c++) {
                  st += fin.data[i * fin.channels + c] as number;
                  sr += ref.data[i * ref.channels + c] as number;
                }
                metrics[`${key}_final_relbias_emit`] = sr > 0 ? st / sr - 1 : NaN;
              }
              errs.push(`f${f}: relMSE ${m.relMse.toExponential(2)}, bias ${(100 * m.relBias).toFixed(1)}%${fl !== null ? `, FLIP ${fl.toFixed(4)}` : ''}`);
              if (doUpload) await uploadImage(`${tag}-path-${variant}-f${f}-final`, fin);
              if (doUpload && emitThreshold > 0) {
                await uploadImage(`${tag}-path-${variant}-f${f}-denoised`, den);
                await uploadEmissionPlanes(`${tag}-path-${variant}-f${f}`);
              }
            }
          }
          for (const [name, m] of Object.entries(meters)) {
            const r = m.result();
            metrics[`${tag}_path_${variant}_boil_${name}`] = r.boil;
            metrics[`${tag}_path_${variant}_boil_${name}_valid`] = r.validFrac;
            if (name === 'final1' || name === 'den1')
              for (const [k, fl] of Object.entries(r.flash)) {
                metrics[`${tag}_path_${variant}_flash_up_${name}_k${k}`] = fl.up;
                metrics[`${tag}_path_${variant}_flash_spike_${name}_k${k}`] = fl.spike;
              }
          }
          pathRows.push(`| ${tag} | ${variant} | ${(metrics[`${tag}_path_${variant}_boil_final1`] as number).toFixed(4)} | ${(metrics[`${tag}_path_${variant}_boil_final4`] as number).toFixed(4)} | ${(metrics[`${tag}_path_${variant}_boil_den1`] as number).toFixed(4)} | ${(metrics[`${tag}_path_${variant}_boil_albedo1`] as number).toFixed(4)} | ${(100 * (metrics[`${tag}_path_${variant}_boil_final1_valid`] as number)).toFixed(0)}% | ${errs.join('; ')} |`);
        }
      }

      // ---- schedtiming (issue #20)
      if (scenarios.includes('schedtiming')) {
        const armNames = (args.sched ?? (restirMode === 'off' ? 'mk,wf' : 'mk,mkns,wf')).split(',');
        const restirBase = (session.kernel.options.integrator?.restir ?? null) as PtRestirOptions | null | boolean;
        const noShared: PtIntegratorOptions | undefined = restirBase && typeof restirBase === 'object' ? { restir: { ...restirBase, sharedHit: false } } : restirBase ? { restir: { sharedHit: false } } : undefined;
        const wavefront = { ...(args.appends ? { appends: args.appends as 'atomic' | 'subgroup' | 'auto' } : {}), ...(args.sort ? { sort: args.sort as 'none' | 'material' | 'octant' | 'both' } : {}) };
        const sessionName = (n: string): string => (n === 'mk' ? 'main' : n);
        for (const n of armNames) {
          if (n === 'mk') continue;
          if (n === 'mkns') session.addKernel(n, await session.adapter.createKernel(noShared ? { integrator: noShared } : {}));
          else if (n === 'wf') session.addKernel(n, (await session.adapter.createWavefrontKernel({ ...(noShared ? { integrator: noShared } : {}), wavefront })) as unknown as PtMegakernel);
          else throw new Error(`sched arm '${n}': mk, mkns or wf`);
        }
        const used = armNames.map(sessionName);
        notes[`${tag}_sched_arms`] = armNames.join(',');
        notes[`${tag}_sched_restir`] = JSON.stringify(session.kernel.options.integrator?.restir ?? null);
        setVariant(args.timingVariant ?? 'svgf');
        // -- agreement: every arm from a cut, same frame indices and cameras, planes read back; the reference arm's frames are kept (`agreeFrames` of them), the others compared as they come
        const agreeFrames = numberArg(args, 'agreeFrames', 2);
        const agreeTol = numberArg(args, 'agreeTol', 1e-5);
        const refArm = armNames.includes('mkns') ? 'mkns' : 'mk';
        const refFrames: PtFrame[] = [];
        const order = [refArm, ...armNames.filter((n) => n !== refArm)];
        let gateBad = 0;
        if (agreeFrames > 0) {
          for (const n of order) {
            session.useKernel(sessionName(n));
            session.cutNext();
            session.kernel.setFrameIndex(0);
            const g = freshAgreement();
            for (let f = 0; f < agreeFrames; f++) {
              await session.frame(pathCamera(baseCam, agreeFrames > 1 ? f / (agreeFrames - 1) : 0), { denoise: false, upscale: false });
              await device.queue.onSubmittedWorkDone();
              const fr = await session.kernel.readFrame();
              if (n === refArm) {
                refFrames.push(fr);
                let sum = 0;
                for (let i = 0; i < fr.radiance.length; i += 4) sum += lum(fr.radiance, i / 4, 4);
                metrics[`${tag}_sched_agree_ref_radiance_mean_luma_f${f}`] = sum / (fr.radiance.length / 4);
              }
              else accumulateAgreement(refFrames[f] as PtFrame, fr, agreeTol, g);
            }
            if (n === refArm) continue;
            const key = `${tag}_sched_agree_${n}_vs_${refArm}`;
            for (const p of FRAME_PLANES) {
              metrics[`${key}_${p}_rel_max`] = g[p].maxRel;
              metrics[`${key}_${p}_over_tol`] = g[p].over;
              metrics[`${key}_${p}_non_finite`] = g[p].nonFinite;
            }
            metrics[`${key}_rel_max`] = worstRel(g);
            metrics[`${key}_pixels`] = g.radiance.total;
            // only the wavefront is gated (same estimator, same dimensions: float summation order only); the shared-hit megakernel differs at edges by design
            if (n === 'wf') {
              metrics[`${key}_mismatch`] = worstRel(g) > agreeTol ? 1 : 0;
              gateBad += metrics[`${key}_mismatch`] as number;
            }
          }
          refFrames.length = 0;
        }
        metrics[`${tag}_sched_agree_mismatch`] = gateBad;
        // -- timing, interleaved
        for (const n of order) {
          // every arm gets the same history of the timed (static) camera
          session.useKernel(sessionName(n));
          session.cutNext();
          await session.frame(baseCam);
          await session.frame(baseCam);
        }
        const stages = (args.schedStages ?? 'trace,pack,post,frame').split(',');
        const t = await session.timeArms(used, { stages, minMs: numberArg(args, 'timingMin', 250), rounds: numberArg(args, 'schedRounds', 5) });
        for (const [stage, st] of Object.entries(t)) {
          metrics[`${tag}_sched_${stage}_iterations`] = st.iterations;
          for (const [i, a] of Object.entries(st.arms)) {
            const n = armNames[used.indexOf(i)] as string;
            const k = `${tag}_sched_${stage}_${n}`;
            metrics[`${k}_ms`] = a.median;
            metrics[`${k}_min_ms`] = a.min;
            metrics[`${k}_max_ms`] = a.max;
            metrics[`${k}_cpu_ms`] = a.cpuMedian;
            if (i !== st.reference) {
              metrics[`${k}_ratio_min`] = a.ratioMin;
              metrics[`${k}_ratio_median`] = a.ratioMedian;
              metrics[`${k}_ratio_max`] = a.ratioMax;
            }
          }
        }
        // queued-frame overlap loss: the whole queued frame less the sum of its stages (the tonemap is ~0.04 ms and is left in the loss)
        if (t.trace && t.pack && t.post && t.frame) {
          for (const i of used) {
            const n = armNames[used.indexOf(i)] as string;
            metrics[`${tag}_sched_frame_overlap_loss_${n}_ms`] = (t.frame.arms[i] as { median: number }).median - (t.trace.arms[i] as { median: number }).median - (t.pack.arms[i] as { median: number }).median - (t.post.arms[i] as { median: number }).median;
          }
        }
        notes[`${tag}_sched_timing`] = 'BEST EFFORT: arms interleaved per round in one page (order alternates), wall clock of batched submissions (no GPU timestamps); ratios are arm / first arm per round; load recorded by the runner';
      }

      // ---- timing
      if (scenarios.includes('timing')) {
        setVariant(args.timingVariant ?? 'svgf');
        session.spp = sppList[0] ?? 1;
        session.cutNext();
        await session.frame(baseCam);
        if (restList.length) {
          // V890: rest accumulator off / on, one `timeStages` round per value per round, order alternating (ABBA for two values).
          const rounds = numberArg(args, 'timingRounds', 5);
          const warm = numberArg(args, 'restWarm', 32);
          const names = restList.map((r) => (r === 'on' ? 'restOn' : 'restOff'));
          const per: Record<string, Record<string, number[]>> = {};
          const iters: Record<string, number> = {};
          let current: string | null = null;
          for (let round = 0; round < rounds; round++) {
            const order = round % 2 === 0 ? restList.map((_, i) => i) : restList.map((_, i) => restList.length - 1 - i);
            for (const i of order) {
              const name = names[i] as string;
              if (name !== current) {
                session.arm.setArm(name === 'restOn' ? await RestTemporalArm.create(device, {}) : null);
                current = name;
                session.cutNext();
                for (let f = 0; f < warm; f++) await session.frame(baseCam);
                await device.queue.onSubmittedWorkDone();
              }
              const t = await session.timeStages({ minMs: numberArg(args, 'timingMin', 250), rounds: 1 });
              t.denoiseComposite = { median: Math.max(0, t.post!.median - t.postNoDenoise!.median), min: 0, max: 0, iterations: 0, rounds: 1 };
              const p = (per[name] ??= {});
              for (const [k, v] of Object.entries(t)) (p[k] ??= []).push(v.median);
              iters[`${name}_post`] = t.post!.iterations;
            }
          }
          session.arm.setArm(null);
          const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)] as number; };
          for (const name of new Set(names)) {
            for (const [k, v] of Object.entries(per[name] as Record<string, number[]>)) {
              const key = k === 'denoiseComposite' ? 'denoise_composite' : k;
              metrics[`${tag}_${name}_time_${key}_ms`] = med(v);
              metrics[`${tag}_${name}_time_${key}_min_ms`] = Math.min(...v);
              metrics[`${tag}_${name}_time_${key}_max_ms`] = Math.max(...v);
            }
            metrics[`${tag}_${name}_time_fps`] = 1000 / med((per[name] as Record<string, number[]>).frame as number[]);
            metrics[`${tag}_${name}_post_iterations`] = iters[`${name}_post`] as number;
          }
          const first = names[0] as string;
          for (const name of new Set(names)) {
            if (name === first) continue;
            for (const k of ['post', 'denoiseComposite', 'frame']) {
              const a = (per[name] as Record<string, number[]>)[k] as number[];
              const b = (per[first] as Record<string, number[]>)[k] as number[];
              const ratios = a.map((x, r) => x / (b[r] as number)).filter(Number.isFinite);
              if (ratios.length) metrics[`${tag}_rest_ratio_${name}_vs_${first}_${k === 'denoiseComposite' ? 'denoise_composite' : k}`] = med(ratios);
            }
          }
          notes[`${tag}_rest_timing`] = `BEST EFFORT (V890): restT=${restList.join(',')} interleaved over ${rounds} rounds (order alternates), ${warm} warm-up frames after each switch; per round one timeStages round (>= ${numberArg(args, 'timingMin', 250)} ms per stage); values are medians over rounds of the per-round ms per iteration, ratios are the median per-round ratio; restOff = the '${args.timingVariant ?? 'svgf'}' denoiser, restOn = RestTemporalArm defaults; wall clock, no GPU timestamps`;
        } else {
        const t = await session.timeStages({ minMs: numberArg(args, 'timingMin', 250) });
        for (const [k, v] of Object.entries(t)) {
          metrics[`${tag}_time_${k}_ms`] = v.median;
          metrics[`${tag}_time_${k}_min_ms`] = v.min;
          metrics[`${tag}_time_${k}_max_ms`] = v.max;
        }
        metrics[`${tag}_time_denoise_composite_ms`] = Math.max(0, t.post!.median - t.postNoDenoise!.median);
        metrics[`${tag}_time_upscale_ms`] = t.postNoDenoise!.median;
        metrics[`${tag}_time_fps`] = 1000 / t.frame!.median;
        notes[`${tag}_timing`] = 'PROVISIONAL: wall clock of batched submissions (>= 250 ms per round, 5 rounds, median; no GPU timestamps); machine load recorded by the runner';
        }
      }

      session.destroy();
      firstConfig = false;
      void pol;
    }
  }
  void firstConfig;

  notes.staticTable = ['| config | variant | frame | raw relMSE | denoised relMSE | final relMSE | bias raw / den / final | final FLIP |', '|---|---|---|---|---|---|---|---|', ...rows].join('\n');
  notes.pathTable = ['| config | variant | boil final k=1 | k=4 | denoised k=1 | albedo control k=1 | valid | per-pose final error |', '|---|---|---|---|---|---|---|---|', ...pathRows].join('\n');
  notes.gateTable = ['| entry | scene | variant | mean relMSE | max relMSE | static relMSE (same poses) | mean / static | max abs bias | FLIP | lag (frames) | boil k=1 |', '|---|---|---|---|---|---|---|---|---|---|---|', ...gateRows].join('\n');
  if (gateRows.length) console.log(notes.gateTable);
  if (rows.length) console.log(notes.staticTable);
  if (pathRows.length) console.log(notes.pathTable);

  reportResult(
    { scene: sceneNames.join('+'), renderer: 'realtime-pipeline', config: { scenes: sceneNames, restir: restirModes, jitter: jitters, scenarios, staticVariants, pathVariants, frames, checkpoints, stableFrom, pathFrames, pathRefs, pathRefSpp, refSpp, maxDepth }, valid: deviceErrors.length === 0, metrics, notes },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
