/**
 * moving-clamp-check (issue #40 items (c) and 5; TASKS N11.13 follow-up; DIVERGES V505-V509): the Classroom hero while the camera moves.
 *
 *   node bench/runner/run.ts --page moving-clamp-check --no-lock --load-wait 0 --timeout 1500000 --args scene=hero-classroom res=480x270
 *
 * One scripted camera path per variant, still `still` frames -> a pan of `move` frames (`degPerFrame` degrees each) -> still again, through the nrc-pipeline
 * chain (frame planes -> SVGF -> composite -> temporal upscaler). "Moving" is the page's state: the camera changed, held `hold` frames after the last change
 * (the page holds 250 ms); while moving the upscaler history is capped at `upHistoryMoving` and the cache trains `stepsMoving` steps (the hero's N11.13 caps,
 * `caps=0` switches them off). Variants (each its own session, the same seeds, the same warm-up):
 *
 *  off    no second kernel (the library as before)
 *  on     `integrator.sampleClamp: 'indirect'` at `clamp` (default 10) while moving, the base kernel otherwise
 *  off2   a second run of `off`: the run-to-run floor of the comparison (the cache arm trains with atomics)
 *  noop   the same switching with a limit no contribution reaches (1e30): the kernel text differs, the image must not. Plain arm: bit-identical to `off`
 *         at every frame is the proof that the switch (film sharing, state hand-over) is lossless.
 *
 * Per capture frame (moving ones and the still ones after) every stage (raw / denoised at the render size, final at the display size) of both arms is
 * compared with OUR OWN unclamped reference at that pose (plain kernel, the scene's path length, `refSpp`, box-resampled): relMSE, relBias, firefly %, LDR-FLIP.
 *
 * Item 5: scenario `delta` (plain arm, training off, 320x180): the upscaler fed a fixed 1/60 s or a varying real frame time (`deltaTime`, clamped to
 * 1/240..1/10 s as the page does), with its auto pre-exposure off (the page's default) and on: max / mean |difference| of the final frame, per frame.
 *
 * Args: scene=hero-classroom  res=480x270 (display 2x)  warm=150  still=24  move=24  hold=5  tail=12  degPerFrame=1.5  clamp=10  refSpp=256  variants=off,on,noop,off2
 *       caps=1  stepsMoving=1  steps=2  upHistory=24  upHistoryMoving=8  flip=1  upload=1  scenarios=path,delta  captures=<frame list>  deltaRes=320x180
 */
import type { PtLookAtCamera, PtMegakernel } from '@pmndrs/pathtracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { compareImages } from '../metrics/metrics.ts';
import { flipLdr } from '../metrics/flip.ts';
import type { Image } from '../src/adapter.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, uploadImage, watchDevice } from '../runner/page-client.ts';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { sponzaWhite } from '../scenes/tier2/sponza-white.ts';
import { NrcPipelineSession, type ArmName } from '../nrc/pipeline-session.ts';
import { phase10Settings } from '../nrc/phase10.ts';
import { readTextureRgba16f, resample, type PipelineStage } from '../realtime/chain.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

type Img = { width: number; height: number; channels: number; data: Float32Array };
const STAGES = ['raw', 'denoised', 'final'] as const;
const ARMS = ['plain', 'nrc'] as const;

/** The camera `deg` degrees of yaw (about its up axis) away from `base`: position kept, the view direction turned. */
function yawed(base: PtLookAtCamera, deg: number): PtLookAtCamera {
  const [px, py, pz] = base.position as [number, number, number];
  const [tx, ty, tz] = base.target as [number, number, number];
  const [ux, uy, uz] = base.up as [number, number, number];
  const ul = Math.hypot(ux, uy, uz);
  const k: [number, number, number] = [ux / ul, uy / ul, uz / ul];
  const v: [number, number, number] = [tx - px, ty - py, tz - pz];
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  const kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
  const cross: [number, number, number] = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
  const r = [0, 1, 2].map((i) => v[i]! * c + cross[i]! * s + k[i]! * kv * (1 - c)) as [number, number, number];
  return { ...base, target: [px + r[0], py + r[1], pz + r[2]] };
}

/** Our own reference: the unclamped accumulating plain kernel at `spp` for `camera`, at the render size. */
async function ownReference(scene: SceneDesc, w: number, h: number, spp: number, camera: PtLookAtCamera, maxDepth: number, seed = 4242): Promise<Img> {
  const adapter = new PtMegakernelAdapter({ nee: true });
  await adapter.load(scene);
  const kernel = adapter.renderer as PtMegakernel;
  const device = adapter.gpuContext!.device;
  kernel.setFilm(w, h);
  kernel.setCamera(camera);
  kernel.setLimits({ maxDepth, ...(scene.integrator.rrStartDepth ? { rrStartDepth: scene.integrator.rrStartDepth } : {}) });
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
    await device.queue.onSubmittedWorkDone();
  }
  const img = await kernel.readImage();
  adapter.dispose();
  return { width: img.width, height: img.height, channels: 4, data: img.data };
}

function diff(a: Img, b: Img): { max: number; mean: number; differing: number; n: number } {
  let max = 0;
  let sum = 0;
  let differing = 0;
  let n = 0;
  for (let i = 0; i < a.data.length; i++) {
    if (i % a.channels === 3) continue; // alpha
    const d = Math.abs((a.data[i] as number) - (b.data[i] as number));
    if (d > 0) differing++;
    if (d > max) max = d;
    sum += d;
    n++;
  }
  return { max, mean: sum / n, differing, n };
}

const clone = (img: Img): Img => ({ ...img, data: new Float32Array(img.data) });

try {
  const args = getArgs();
  const sceneId = args.scene ?? 'hero-classroom';
  if (sceneId !== sponzaWhite.name && !isInterior(sceneId)) throw new Error(`moving-clamp-check: unknown scene ${sceneId}`);
  const scene = isInterior(sceneId) ? await loadInterior(sceneId) : sponzaWhite;
  const [width, height] = (args.res ?? '480x270').split('x').map(Number) as [number, number];
  const displayWidth = 2 * width;
  const displayHeight = 2 * height;
  const warm = numberArg(args, 'warm', 150);
  const still = numberArg(args, 'still', 24);
  const move = numberArg(args, 'move', 24);
  const hold = numberArg(args, 'hold', 5);
  const tail = numberArg(args, 'tail', 12);
  const deg = numberArg(args, 'degPerFrame', 1.5);
  const clamp = numberArg(args, 'clamp', 10);
  const refSpp = numberArg(args, 'refSpp', 256);
  const caps = numberArg(args, 'caps', 1) === 1;
  const steps = numberArg(args, 'steps', 2);
  const stepsMoving = numberArg(args, 'stepsMoving', 1);
  const upHistory = numberArg(args, 'upHistory', 24);
  const upHistoryMoving = numberArg(args, 'upHistoryMoving', 8);
  const doFlip = numberArg(args, 'flip', 1) === 1;
  const doUpload = numberArg(args, 'upload', 1) === 1;
  const rawAllFrames = numberArg(args, 'rawAll', 0) === 1;
  const scenarios = (args.scenarios ?? 'path,delta').split(',');
  const variants = (args.variants ?? 'off,on,noop,off2').split(',');
  const metrics: Record<string, number> = {};
  const notes: Record<string, unknown> = {};
  const base = scene.camera as PtLookAtCamera;
  const total = still + move + hold + tail;
  /** Yaw of frame f: still at 0, then `deg` per frame for `move` frames, then still at the end pose. */
  const yawAt = (f: number): number => Math.max(0, Math.min(move, f - still + 1)) * deg;
  const lastMove = still + move - 1;
  /** Frames the page would call moving: from the first changed camera until `hold` frames after the last change. */
  const movingAt = (f: number): boolean => f >= still && f <= lastMove + hold;
  const captureFrames = (args.captures ? args.captures.split(',').map(Number) : [still + 3, still + Math.floor(move / 2), lastMove, lastMove + hold + 2, total - 1]).filter((f) => f >= 0 && f < total);
  notes.path = { still, move, hold, tail, degPerFrame: deg, total, captureFrames, movingFrames: [still, lastMove + hold] };

  const limits = NrcPipelineSession.limits({ scene, width, height, displayWidth, displayHeight } as never);

  if (scenarios.includes('path')) {
    // References: one per captured pose, shared by every variant.
    const t0 = performance.now();
    const refs = new Map<number, { render: Img; display: Img }>();
    for (const f of captureFrames) {
      const cam = yawed(base, yawAt(f));
      const ref = await ownReference(scene, displayWidth, displayHeight, refSpp, cam, limits.maxDepth);
      refs.set(f, { render: resample(ref, width, height) as Img, display: ref });
    }
    notes.reference = `ours: plain megakernel, ${refSpp} spp, ${displayWidth}x${displayHeight}, unclamped, box-resampled for raw / denoised`;
    notes.reference_render_s = (performance.now() - t0) / 1000;

    const captured: Record<string, Map<string, Img>> = {}; // variant -> `${frame}/${arm}/${stage}` -> image
    const rawAll: Record<string, Map<number, Img>> = {}; // variant -> frame -> the plain arm's raw frame, EVERY frame (rawAll=1)
    for (const variant of variants) {
      const clampMax = variant === 'on' ? clamp : variant === 'noop' ? 1e30 : /^on\d/.test(variant) ? Number(variant.slice(2)) : 0;
      const session = await NrcPipelineSession.create({
        scene,
        width,
        height,
        displayWidth,
        displayHeight,
        cache: { ...phase10Settings('mlp'), stepsPerFrame: steps },
        ...(clampMax > 0 ? { movingClamp: { max: clampMax } } : {}),
      });
      const device = session.device;
      adapterSummary = session.adapter.gpuContext!.summary;
      deviceErrors = watchDevice(device);
      await session.arms.plain.ready();
      notes[`${variant}_kernel_bytes`] = { base: session.plain.options.label ?? '', clampedBuilt: clampMax > 0 };
      // Warm-up at the start pose (a user who has been looking around), then a cut: the same for every variant.
      session.cutNext();
      for (let f = 0; f < warm; f += 25) {
        session.trainOnly(base, Math.min(25, warm - f));
        await device.queue.onSubmittedWorkDone();
      }
      session.setGate(0);
      session.plainSpp = 1;
      session.accumulateStill = false;
      session.cutNext();
      const store = (captured[variant] = new Map<string, Img>());
      const allRaw = (rawAll[variant] = new Map<number, Img>());
      let switches = 0;
      let wasMoving = false;
      const samplesAcross: { before: number; after: number }[] = [];
      for (let f = 0; f < total; f++) {
        const moving = movingAt(f);
        if (caps) {
          session.cache.settings.stepsPerFrame = moving ? Math.min(steps, stepsMoving) : steps;
          for (const arm of Object.values(session.arms)) arm.upscaler.settings.maxAccumulation = moving ? Math.min(upHistory, upHistoryMoving) : upHistory;
        }
        if (moving !== wasMoving) {
          const before = session.plain.samples;
          session.setMovingClamp(moving);
          samplesAcross.push({ before, after: session.plain.samples });
          if (clampMax > 0) switches++;
          wasMoving = moving;
        }
        await session.frame(yawed(base, yawAt(f)), { train: true });
        await device.queue.onSubmittedWorkDone();
        if (rawAllFrames) allRaw.set(f, clone((await readTextureRgba16f(device, session.arms.plain.stage('raw'))) as unknown as Img));
        if (captureFrames.includes(f)) {
          const r = refs.get(f) as { render: Img; display: Img };
          for (const arm of ARMS) {
            for (const stage of STAGES) {
              const img = clone((await readTextureRgba16f(device, session.arms[arm].stage(stage as PipelineStage))) as unknown as Img);
              store.set(`${f}/${arm}/${stage}`, img);
              const ref = stage === 'final' ? r.display : r.render;
              const m = compareImages(img as unknown as Image, ref as unknown as Image);
              const key = `${variant}_f${f}${movingAt(f) ? 'm' : 's'}_${arm}_${stage}`;
              metrics[`${key}_relmse`] = m.relMse;
              metrics[`${key}_relbias`] = m.relBias;
              metrics[`${key}_firefly_pct`] = m.fireflyPct;
              metrics[`${key}_nonfinite`] = m.nonFiniteTest;
              if (doFlip) metrics[`${key}_flip`] = flipLdr(img as unknown as Image, ref as unknown as Image).mean;
              if (doUpload && stage === 'final' && arm === 'nrc' && (f === captureFrames[1] || f === captureFrames[captureFrames.length - 1])) await uploadImage(`${variant}-f${f}-${arm}-${stage}`, img as never);
            }
          }
        }
      }
      metrics[`${variant}_switches`] = switches;
      metrics[`${variant}_trained_steps`] = session.cache.trained.steps;
      // The sample / frame counter must continue across a switch (no reset): the kernel after the switch starts at the index the old one stopped at.
      notes[`${variant}_frame_index_across_switch`] = samplesAcross;
      session.destroy();
    }

    // The lossless-switch proof: `noop` (and `off2`, a second `off` run: the run-to-run floor) against `off`, per stage and frame. The plain arm has no atomics in
    // training, so a difference above the floor is the kernel text or the switch; the cache arm trains with atomics and has a run-to-run floor of its own.
    for (const other of ['noop', 'off2']) {
      if (!captured.off || !captured[other]) continue;
      for (const arm of ARMS) {
        let max = 0;
        let differing = 0;
        for (const [k, a] of captured.off) {
          if (!k.includes(`/${arm}/`)) continue;
          const d = diff(a, (captured[other] as Map<string, Img>).get(k) as Img);
          max = Math.max(max, d.max);
          differing += d.differing;
          metrics[`${other}_vs_off_${arm}_${k.replace(/\//g, '_')}_maxdiff`] = d.max;
          metrics[`${other}_vs_off_${arm}_${k.replace(/\//g, '_')}_differing`] = d.differing;
        }
        metrics[`${other}_vs_off_${arm}_maxdiff`] = max;
        metrics[`${other}_vs_off_${arm}_differing_values`] = differing;
      }
    }
    // Where the first difference between `noop` / `off2` and `off` appears in the plain arm's raw frame (every frame): in the kernel's own output, or only downstream.
    if (rawAllFrames) {
      for (const other of ['noop', 'off2', 'on']) {
        if (!rawAll.off || !rawAll[other]) continue;
        let first = -1;
        let total = 0;
        let max = 0;
        for (const [f, a] of rawAll.off) {
          const d = diff(a, rawAll[other]!.get(f) as Img);
          if (d.differing > 0 && first < 0) first = f;
          total += d.differing;
          max = Math.max(max, d.max);
          if (d.differing > 0) metrics[`rawall_${other}_vs_off_f${f}_differing`] = d.differing;
        }
        metrics[`rawall_${other}_vs_off_first_differing_frame`] = first;
        metrics[`rawall_${other}_vs_off_differing_values`] = total;
        metrics[`rawall_${other}_vs_off_maxdiff`] = max;
      }
    }
    // Still frames before the first move: off vs on with the clamp not yet engaged (the first capture is a moving one, so check the still-after ones against `off` too).
    for (const on of Object.keys(captured).filter((v) => v === 'on' || /^on\d/.test(v))) {
      if (!captured.off) break;
      for (const arm of ARMS) {
        for (const f of captureFrames) {
          for (const stage of STAGES) {
            const k = `${f}/${arm}/${stage}`;
            const d = diff(captured.off.get(k) as Img, (captured[on] as Map<string, Img>).get(k) as Img);
            metrics[`${on}_vs_off_${arm}_f${f}${movingAt(f) ? 'm' : 's'}_${stage}_meandiff`] = d.mean;
            metrics[`${on}_vs_off_${arm}_f${f}${movingAt(f) ? 'm' : 's'}_${stage}_maxdiff`] = d.max;
          }
        }
      }
    }
  }

  if (scenarios.includes('delta')) {
    const [dw, dh] = (args.deltaRes ?? '320x180').split('x').map(Number) as [number, number];
    const frames = numberArg(args, 'deltaFrames', 40);
    // A frame time that varies like a real one (3 ms .. 30 ms), clamped as the page does.
    const realDt = (f: number): number => Math.min(1 / 10, Math.max(1 / 240, (1 / 60) * (1 + 0.8 * Math.sin(1.7 * f))));
    const dDeg = numberArg(args, 'deltaDeg', deg);
    const yaw = (f: number): number => (f < 8 ? 0 : Math.min(f - 7, 24) * dDeg);
    const finals: Record<string, Img[]> = {};
    for (const autoExposure of [false, true]) {
      for (const mode of ['fixed', 'real', 'slow'] as const) {
        const session = await NrcPipelineSession.create({ scene, width: dw, height: dh, displayWidth: 2 * dw, displayHeight: 2 * dh, cache: { ...phase10Settings('mlp'), stepsPerFrame: 0 }, upscaler: { autoExposure } });
        const device = session.device;
        adapterSummary = session.adapter.gpuContext!.summary;
        deviceErrors = watchDevice(device);
        await session.arms.plain.ready();
        session.plainSpp = 1;
        session.cutNext();
        const out: Img[] = [];
        for (let f = 0; f < frames; f++) {
          await session.frame(yawed(base, yaw(f)), { arms: ['plain'] as ArmName[], train: false, ...(mode === 'real' ? { deltaTime: realDt(f) } : mode === 'slow' ? { deltaTime: 0.1 } : {}) });
          await device.queue.onSubmittedWorkDone();
          out.push(clone((await readTextureRgba16f(device, session.arms.plain.stage('final'))) as unknown as Img));
        }
        finals[`${autoExposure ? 'auto' : 'fixedexp'}/${mode}`] = out;
        notes[`delta_${autoExposure ? 'auto' : 'fixedexp'}_upscaler_autoExposure`] = session.arms.plain.upscaler.settings.autoExposure;
        session.destroy();
      }
    }
    for (const ae of ['fixedexp', 'auto']) {
      const a = finals[`${ae}/fixed`] as Img[];
      for (const mode of ['real', 'slow'] as const) {
      const b = finals[`${ae}/${mode}`] as Img[];
      let worst = 0;
      let sum = 0;
      let differingFrames = 0;
      for (let f = 0; f < frames; f++) {
        const d = diff(a[f] as Img, b[f] as Img);
        worst = Math.max(worst, d.max);
        sum += d.mean;
        if (d.differing > 0) differingFrames++;
        if (f % 8 === 7 || f === frames - 1) metrics[`delta_${ae}_${mode}_f${f}_maxdiff`] = d.max;
      }
      metrics[`delta_${ae}_${mode}_maxdiff`] = worst;
      metrics[`delta_${ae}_${mode}_meandiff`] = sum / frames;
      metrics[`delta_${ae}_${mode}_differing_frames`] = differingFrames;
      }
    }
    // Control: auto pre-exposure on vs off at the fixed frame time. If this reads 0 too, the switch changed nothing in this test and the zeros above prove nothing.
    {
      let worst = 0;
      let sum = 0;
      for (let f = 0; f < frames; f++) {
        const d = diff((finals['auto/fixed'] as Img[])[f] as Img, (finals['fixedexp/fixed'] as Img[])[f] as Img);
        worst = Math.max(worst, d.max);
        sum += d.mean;
      }
      metrics.delta_control_autoexposure_on_vs_off_maxdiff = worst;
      metrics.delta_control_autoexposure_on_vs_off_meandiff = sum / frames;
    }
    notes.delta = `plain arm, ${dw}x${dh}, ${frames} frames (8 still, 24 of ${dDeg} deg, rest still); real = 1/60 (1 + 0.8 sin(1.7 f)) clamped to 1/240..1/10 s; slow = 0.1 s every frame (a sensitivity control: does the output read the frame time at all)`;
  }

  console.log(JSON.stringify(metrics, null, 1));
  reportResult(
    { scene: scene.name, renderer: 'moving-clamp-check', config: { width, height, displayWidth, displayHeight, warm, still, move, hold, tail, degPerFrame: deg, clamp, refSpp, caps, variants, scenarios }, valid: deviceErrors.length === 0, metrics, notes },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
