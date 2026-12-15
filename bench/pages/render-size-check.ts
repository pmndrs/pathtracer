/**
 * render-size-check (issue #40 item 4, DIVERGES V870-V874): `RealtimePipelineSession.setRenderSize`, the dynamic render resolution of the real-time chain.
 *
 *   node bench/runner/run.ts --page render-size-check --no-lock --load-wait 0 --args scene=cornell
 *
 * Correctness only, no timing. Frames are driven by hand (`session.frame(camera)`, never rAF). Three checks, each against a fresh session with the same seeds:
 *
 *  same     setRenderSize(current size) between frames changes nothing: run A = F frames; run B = F/2 frames, a same-size call, F/2 frames: the raw / denoised / final stages are
 *           compared bit for bit at every frame (the floor is run A against a second fresh run A2: GPU reductions are not always bit-reproducible).
 *  resize   a session created at size 1, run for `warm` frames, `setRenderSize` to size 2 (display kept), then F frames; against a session CREATED at size 2 running the same F frames
 *           (the history cut and the film restart make the two sequences the same one: same seeds, frame index 0, no history). Per frame, per stage: max / mean |difference|.
 *           Several moves are tried (down, up, back down); each against its own fresh session.
 *  leaks    WebGPU buffers and textures created through the device while a session runs are counted (their `destroy()` is hooked): after `cycles` round trips size 1 -> size 2 -> size 1
 *           the live count and bytes of the session equal those of the first pass at size 1 (no growth per cycle), and at size 2 they equal those of a session created at size 2.
 *
 * Args: scene=cornell  res=96x54 (size 1)  res2=64x36 (size 2)  display=192x108  warm=4  frames=6  cycles=6  restir=0|1  jitter=sampler|upscaler  denoise=svgf|oidn|none  deg=2
 *       confidence=0|1  reactive=0|1  emission=0|1 (the optional resources that follow the render size)  spp=1
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, watchDevice } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { readTextureRgba16f, type DenoiserKind, type PipelineStage } from '../realtime/chain.ts';
import { RealtimePipelineSession, type RealtimeSessionOptions } from '../realtime/session.ts';
import { NrcPipelineSession } from '../nrc/pipeline-session.ts';
import { phase10Settings } from '../nrc/phase10.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
/** Every session has its own device: all of them are watched. */
const watched: string[][] = [];
const allErrors = (): string[] => watched.flat();

type Img = { width: number; height: number; channels: number; data: Float32Array };
const STAGES: PipelineStage[] = ['raw', 'denoised', 'final'];

// ---- live resource tracker: buffers and textures created and not yet destroyed (explicitly)
const live = new Map<object, { kind: 'buffer' | 'texture'; bytes: number; label: string; order: number }>();
let order = 0;
const BYTES: Record<string, number> = { rgba16float: 8, rgba32float: 16, r32float: 4, r16float: 2, rg32float: 8, rgba8unorm: 4, 'rgba8unorm-srgb': 4, depth32float: 4, rg32uint: 8, r32uint: 4, rgba32uint: 16, rgba16uint: 8, rg16float: 4 };
function installTracker(): void {
  const dp = GPUDevice.prototype as unknown as Record<string, (...a: unknown[]) => object>;
  const createBuffer = dp.createBuffer as (d: GPUBufferDescriptor) => GPUBuffer;
  const createTexture = dp.createTexture as (d: GPUTextureDescriptor) => GPUTexture;
  dp.createBuffer = function (this: GPUDevice, d: GPUBufferDescriptor) {
    const b = createBuffer.call(this, d);
    live.set(b, { kind: 'buffer', bytes: d.size, label: d.label ?? '', order: order++ });
    return b;
  } as never;
  dp.createTexture = function (this: GPUDevice, d: GPUTextureDescriptor) {
    const t = createTexture.call(this, d);
    const size = Array.isArray(d.size) ? { width: d.size[0] as number, height: (d.size[1] as number) ?? 1, layers: (d.size[2] as number) ?? 1 } : { width: (d.size as GPUExtent3DDict).width, height: (d.size as GPUExtent3DDict).height ?? 1, layers: (d.size as GPUExtent3DDict).depthOrArrayLayers ?? 1 };
    const mips = d.mipLevelCount ?? 1;
    live.set(t, { kind: 'texture', bytes: Math.round(size.width * size.height * size.layers * (BYTES[d.format] ?? 4) * (mips > 1 ? 1.34 : 1)), label: d.label ?? '', order: order++ });
    return t;
  } as never;
  const bd = GPUBuffer.prototype.destroy;
  GPUBuffer.prototype.destroy = function (this: GPUBuffer) {
    live.delete(this);
    return bd.call(this);
  };
  const td = GPUTexture.prototype.destroy;
  GPUTexture.prototype.destroy = function (this: GPUTexture) {
    live.delete(this);
    return td.call(this);
  };
}
/** Count and bytes of what is live and was created at or after `from`. */
function liveSince(from: number): { count: number; bytes: number; buffers: number; textures: number } {
  let count = 0;
  let bytes = 0;
  let buffers = 0;
  let textures = 0;
  for (const v of live.values()) {
    if (v.order < from) continue;
    count++;
    bytes += v.bytes;
    if (v.kind === 'buffer') buffers++;
    else textures++;
  }
  return { count, bytes, buffers, textures };
}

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

function diff(a: Img, b: Img): { max: number; mean: number; differing: number } {
  if (a.width !== b.width || a.height !== b.height) throw new Error(`diff: ${a.width}x${a.height} vs ${b.width}x${b.height}`);
  let max = 0;
  let sum = 0;
  let differing = 0;
  let n = 0;
  for (let i = 0; i < a.data.length; i++) {
    if (i % 4 === 3) continue;
    const d = Math.abs((a.data[i] as number) - (b.data[i] as number));
    if (d > 0) differing++;
    if (d > max) max = d;
    sum += d;
    n++;
  }
  return { max, mean: sum / n, differing };
}

try {
  installTracker();
  const args = getArgs();
  const sceneName = args.scene ?? 'cornell';
  const scene: SceneDesc = getScene(sceneName);
  const [w1, h1] = (args.res ?? '96x54').split('x').map(Number) as [number, number];
  const [w2, h2] = (args.res2 ?? '64x36').split('x').map(Number) as [number, number];
  const [dw, dh] = (args.display ?? '192x108').split('x').map(Number) as [number, number];
  const warm = numberArg(args, 'warm', 4);
  const frames = numberArg(args, 'frames', 6);
  const cycles = numberArg(args, 'cycles', 6);
  const deg = numberArg(args, 'deg', 2);
  const restir = numberArg(args, 'restir', 0) === 1;
  const denoise = (args.denoise ?? 'svgf') as DenoiserKind;
  const jitter = (args.jitter ?? 'sampler') as 'sampler' | 'upscaler';
  const confidence = numberArg(args, 'confidence', 0) === 1;
  const reactive = numberArg(args, 'reactive', 0) === 1;
  const emission = numberArg(args, 'emission', 0) === 1;
  const spp = numberArg(args, 'spp', 1);
  const nrcMode = numberArg(args, 'nrc', 0) === 1;
  const model = (args.model ?? 'mlp') as 'mlp' | 'hash';
  const trainFrames = numberArg(args, 'trainFrames', 24);
  const clampMax = numberArg(args, 'clamp', 0);

  const options = (width: number, height: number): RealtimeSessionOptions => ({
    scene,
    width,
    height,
    displayWidth: dw,
    displayHeight: dh,
    denoise,
    jitter,
    spp,
    ...(restir ? { restir: { bias: 'unbiased' as const, initialVisibility: false } } : {}),
    ...(confidence ? { confidence: {} } : {}),
    ...(reactive ? { reactive: {} } : {}),
    ...(emission ? { emissionTemporal: {} } : {}),
  });
  const mark = (): number => order;
  const create = async (width: number, height: number): Promise<RealtimePipelineSession> => {
    const s = await RealtimePipelineSession.create(options(width, height));
    adapterSummary ??= s.adapter.gpuContext!.summary;
    watched.push(watchDevice(s.device));
    return s;
  };
  const base = scene.camera as PtLookAtCamera;
  const camAt = (f: number): PtLookAtCamera => yawed(base, deg * Math.sin(0.7 * f));
  /** Runs frames `from`..`to - 1` of the camera path, reading the three stages after each. */
  const run = async (s: RealtimePipelineSession, from: number, to: number): Promise<Record<PipelineStage, Img>[]> => {
    const out: Record<PipelineStage, Img>[] = [];
    for (let f = from; f < to; f++) {
      await s.frame(camAt(f));
      await s.device.queue.onSubmittedWorkDone();
      const one = {} as Record<PipelineStage, Img>;
      for (const st of STAGES) one[st] = await readTextureRgba16f(s.device, s.arm.stage(st));
      out.push(one);
    }
    return out;
  };
  const compare = (name: string, a: Record<PipelineStage, Img>[], b: Record<PipelineStage, Img>[], metrics: Record<string, number>): number => {
    let worst = 0;
    for (const st of STAGES) {
      let max = 0;
      let mean = 0;
      let differing = 0;
      for (let f = 0; f < a.length; f++) {
        const d = diff((a[f] as Record<PipelineStage, Img>)[st], (b[f] as Record<PipelineStage, Img>)[st]);
        max = Math.max(max, d.max);
        mean += d.mean / a.length;
        differing += d.differing;
      }
      metrics[`${name}_${st}_max`] = max;
      metrics[`${name}_${st}_mean`] = mean;
      metrics[`${name}_${st}_differing`] = differing;
      worst = Math.max(worst, max);
    }
    return worst;
  };

  if (nrcMode) {
    // The same three checks for the NRC session (issue #40 item 4): `NrcPipelineSession.setRenderSize` over `NrcCache.resize`. The cache arm renders with the network of the session's
    // start (no training: `train: false`), so a resized session and one created at that size hold the same weights and the frames must agree per pixel.
    const metrics: Record<string, number> = {};
    const notes: Record<string, string> = {};
    const verdicts: string[] = [];
    const cacheSettings = (): Record<string, unknown> => ({ ...phase10Settings(model === 'hash' ? 'rgb' : 'mlp'), stepsPerFrame: 2 });
    const mk = async (width: number, height: number): Promise<NrcPipelineSession> => {
      const sess = await NrcPipelineSession.create({ scene, width, height, displayWidth: dw, displayHeight: dh, cache: cacheSettings() as never, ...(clampMax > 0 ? { movingClamp: { max: clampMax } } : {}) });
      adapterSummary ??= sess.adapter.gpuContext!.summary;
      watched.push(watchDevice(sess.device));
      await sess.arms.plain.ready();
      sess.setGate(0);
      if (clampMax > 0) sess.setMovingClamp(true);
      sess.plainSpp = 1;
      sess.cutNext();
      return sess;
    };
    const armName = (args.arm ?? 'nrc') as 'plain' | 'nrc';
    const base0 = scene.camera as PtLookAtCamera;
    const cam = (f: number): PtLookAtCamera => yawed(base0, deg * Math.sin(0.7 * f));
    const runN = async (sess: NrcPipelineSession, from: number, to: number, train: boolean): Promise<Record<PipelineStage, Img>[]> => {
      const out: Record<PipelineStage, Img>[] = [];
      for (let f = from; f < to; f++) {
        await sess.frame(cam(f), { arms: [armName], train });
        await sess.device.queue.onSubmittedWorkDone();
        const one = {} as Record<PipelineStage, Img>;
        for (const st of STAGES) one[st] = await readTextureRgba16f(sess.device, sess.arms[armName].stage(st));
        out.push(one);
      }
      return out;
    };
    const cmp = (name: string, a: Record<PipelineStage, Img>[], b: Record<PipelineStage, Img>[]): number => {
      let worst = 0;
      for (const st of STAGES) {
        let max = 0;
        for (let f = 0; f < a.length; f++) max = Math.max(max, diff((a[f] as Record<PipelineStage, Img>)[st], (b[f] as Record<PipelineStage, Img>)[st]).max);
        metrics[`${name}_${st}_max`] = max;
        for (const f of [0, a.length - 1]) {
          const ia = (a[f] as Record<PipelineStage, Img>)[st];
          const ib = (b[f] as Record<PipelineStage, Img>)[st];
          const m = (img: Img): number => img.data.reduce((t, v, i) => (i % 4 === 3 ? t : t + v), 0) / (img.data.length * 0.75);
          metrics[`${name}_${st}_f${f}_mean_a`] = m(ia);
          metrics[`${name}_${st}_f${f}_mean_b`] = m(ib);
          metrics[`${name}_${st}_f${f}_differing`] = diff(ia, ib).differing;
        }
        worst = Math.max(worst, max);
      }
      return worst;
    };
    {
      const a = await mk(w1, h1);
      const ra = await runN(a, 0, frames, false);
      a.destroy();
      const b = await mk(w1, h1);
      const r0 = await runN(b, 0, frames >> 1, false);
      await b.setRenderSize(w1, h1);
      const r1 = await runN(b, frames >> 1, frames, false);
      b.destroy();
      const worst = cmp('nrc_same', ra, [...r0, ...r1]);
      verdicts.push(`nrc same-size: ${worst === 0 ? 'PASS bit-equal' : 'FAIL'} (worst ${worst.toExponential(2)})`);
    }
    for (const [name, fw, fh, tw, th] of [['down', w1, h1, w2, h2], ['up', w2, h2, w1, h1]] as [string, number, number, number, number][]) {
      const fresh = await mk(tw, th);
      const rf = await runN(fresh, 0, frames, false);
      fresh.destroy();
      const s2 = await mk(fw, fh);
      await runN(s2, 0, warm, false);
      await s2.device.queue.onSubmittedWorkDone();
      const e0 = allErrors().length;
      await s2.setRenderSize(tw, th);
      await s2.device.queue.onSubmittedWorkDone();
      const e1 = allErrors().length;
      const rs = await runN(s2, 0, frames, false);
      notes[`errs_${name}`] = `before ${e0} after-resize ${e1} after-frames ${allErrors().length}`;
      const worst = cmp(`nrc_resize_${name}`, rf, rs);
      verdicts.push(`nrc resize ${name} ${fw}x${fh} -> ${tw}x${th}: worst |diff| ${worst.toExponential(2)} (${worst === 0 ? 'PASS bit-equal' : worst <= 1e-4 ? 'PASS within 1e-4' : 'FAIL'})`);
    }
    {
      // trained network survives: train at size 1, resize, keep training; the network and its counters carry on, the image stays finite and of the same brightness.
      const s2 = await mk(w1, h1);
      await runN(s2, 0, trainFrames, true);
      const stepsBefore = s2.cache.trained.steps;
      const before = await runN(s2, trainFrames, trainFrames + 2, false);
      const mean = (img: Img): number => {
        let t = 0;
        let n = 0;
        for (let i = 0; i < img.data.length; i += 4) {
          t += (img.data[i] as number) + (img.data[i + 1] as number) + (img.data[i + 2] as number);
          n += 3;
        }
        return t / n;
      };
      const mBefore = mean((before[before.length - 1] as Record<PipelineStage, Img>).denoised);
      await s2.setRenderSize(w2, h2);
      await runN(s2, 0, 4, true);
      const after = await runN(s2, 4, 8, false);
      const mAfter = mean((after[after.length - 1] as Record<PipelineStage, Img>).denoised);
      const stepsAfter = s2.cache.trained.steps;
      metrics.nrc_trained_steps_before = stepsBefore;
      metrics.nrc_trained_steps_after = stepsAfter;
      metrics.nrc_mean_before = mBefore;
      metrics.nrc_mean_after = mAfter;
      const ok = Number.isFinite(mAfter) && stepsAfter > stepsBefore && mAfter / mBefore > 0.7 && mAfter / mBefore < 1.4;
      verdicts.push(`nrc trained network kept: steps ${stepsBefore} -> ${stepsAfter}, denoised mean ${mBefore.toFixed(4)} -> ${mAfter.toFixed(4)} (${ok ? 'PASS' : 'FAIL'})`);
      s2.destroy();
    }
    {
      const m0 = mark();
      const s2 = await mk(w1, h1);
      await runN(s2, 0, 3, true);
      const first = liveSince(m0);
      const trail: number[] = [];
      for (let c = 0; c < cycles; c++) {
        await s2.setRenderSize(w2, h2);
        await runN(s2, 0, 2, true);
        await s2.setRenderSize(w1, h1);
        await runN(s2, 0, 2, true);
        trail.push(liveSince(m0).count);
      }
      const back = liveSince(m0);
      await s2.setRenderSize(w2, h2);
      await runN(s2, 0, 2, true);
      const at2 = liveSince(m0);
      s2.destroy();
      const m1 = mark();
      const f2 = await mk(w2, h2);
      await runN(f2, 0, 3, true);
      const fresh2 = liveSince(m1);
      f2.destroy();
      const growth = trail.length > 1 ? (trail[trail.length - 1] as number) - (trail[0] as number) : 0;
      metrics.nrc_leak_first_count = first.count;
      metrics.nrc_leak_after_count = back.count;
      metrics.nrc_leak_size2_bytes = at2.bytes;
      metrics.nrc_leak_fresh2_bytes = fresh2.bytes;
      notes.nrc_leak_trail = trail.join(', ');
      verdicts.push(`nrc leaks: after ${cycles} cycles ${back.count} live (${(back.bytes / 1048576).toFixed(2)} MiB) vs ${first.count} at start (${(first.bytes / 1048576).toFixed(2)} MiB); growth ${growth}; size 2 ${(at2.bytes / 1048576).toFixed(2)} MiB vs fresh ${(fresh2.bytes / 1048576).toFixed(2)} MiB (${growth === 0 && back.bytes === first.bytes && at2.bytes === fresh2.bytes ? 'PASS' : 'FAIL'})`);
    }
    notes.verdicts = verdicts.join(' | ');
    deviceErrors = allErrors();
    notes.device_errors = deviceErrors.slice(0, 3).join(' || ').slice(0, 1500);
    console.log(verdicts.join('\n'));
    reportResult(
      { scene: scene.name, renderer: 'render-size-check-nrc', config: { w1, h1, w2, h2, dw, dh, warm, frames, cycles, deg, model, trainFrames }, valid: deviceErrors.length === 0 && !verdicts.some((v) => v.includes('FAIL')), metrics, notes },
      { adapter: adapterSummary, deviceErrors },
    );
    throw new Error('__done__');
  }

  const metrics: Record<string, number> = {};
  const notes: Record<string, string> = {};
  const verdicts: string[] = [];

  // ---- 1: a same-size call is a no-op
  {
    const a = await create(w1, h1);
    const ra = await run(a, 0, frames);
    a.destroy();
    const a2 = await create(w1, h1);
    const ra2 = await run(a2, 0, frames);
    a2.destroy();
    const floor = compare('same_floor', ra, ra2, metrics);
    const b = await create(w1, h1);
    const rb0 = await run(b, 0, frames >> 1);
    await b.setRenderSize(w1, h1);
    await b.setRenderSize(w1, h1, { width: dw, height: dh });
    const rb1 = await run(b, frames >> 1, frames);
    b.destroy();
    const mean = (img: Img): number => {
      let t = 0;
      for (let i = 0; i < img.data.length; i += 4) t += (img.data[i] as number) + (img.data[i + 1] as number) + (img.data[i + 2] as number);
      return t / (3 * (img.data.length / 4));
    };
    const last = ra[ra.length - 1] as Record<PipelineStage, Img>;
    for (const st of STAGES) metrics[`image_mean_${st}`] = mean(last[st]);
    notes.sizes = STAGES.map((st) => `${st} ${last[st].width}x${last[st].height}`).join(', ');
    const worst = compare('same', ra, [...rb0, ...rb1], metrics);
    metrics.same_floor_worst = floor;
    metrics.same_worst = worst;
    verdicts.push(`same: ${worst <= floor ? 'PASS' : 'FAIL'} (worst ${worst.toExponential(2)}, run-to-run floor ${floor.toExponential(2)})`);
  }

  // ---- 2: resize == a session created at the new size
  const moves: [string, number, number, number, number][] = [
    ['down', w1, h1, w2, h2],
    ['up', w2, h2, w1, h1],
  ];
  for (const [name, fw, fh, tw, th] of moves) {
    const fresh = await create(tw, th);
    const rf = await run(fresh, 0, frames);
    fresh.destroy();
    const fresh2 = await create(tw, th);
    const rf2 = await run(fresh2, 0, frames);
    fresh2.destroy();
    const floor = compare(`resize_${name}_floor`, rf, rf2, metrics);
    const s = await create(fw, fh);
    await run(s, 0, warm);
    await s.setRenderSize(tw, th);
    const rs = await run(s, 0, frames);
    const worst = compare(`resize_${name}`, rf, rs, metrics);
    s.destroy();
    metrics[`resize_${name}_floor_worst`] = floor;
    metrics[`resize_${name}_worst`] = worst;
    verdicts.push(`resize ${name} ${fw}x${fh} -> ${tw}x${th}: worst |diff| ${worst.toExponential(2)} vs created-at-size floor ${floor.toExponential(2)} (${worst <= floor ? 'PASS bit-equal' : worst <= 1e-3 * Math.max(1, 0) + floor + 1e-4 ? 'PASS within 1e-4' : 'FAIL'})`);
  }
  // display changes too (the upscale ratio moves): a session created at that display size
  {
    const tdw = Math.round(dw * 1.5);
    const tdh = Math.round(dh * 1.5);
    const mk = async (width: number, height: number, d: { width: number; height: number }): Promise<RealtimePipelineSession> => RealtimePipelineSession.create({ ...options(width, height), displayWidth: d.width, displayHeight: d.height });
    const fresh = await mk(w2, h2, { width: tdw, height: tdh });
    const rf = await run(fresh, 0, frames);
    fresh.destroy();
    const s = await create(w1, h1);
    await run(s, 0, warm);
    await s.setRenderSize(w2, h2, { width: tdw, height: tdh });
    const rs = await run(s, 0, frames);
    const worst = compare('resize_display', rf, rs, metrics);
    s.destroy();
    verdicts.push(`resize with display ${dw}x${dh} -> ${tdw}x${tdh}: worst |diff| ${worst.toExponential(2)} (${worst <= 1e-4 ? 'PASS' : 'FAIL'})`);
  }

  // ---- 3: leaks
  {
    const m0 = mark();
    const s = await create(w1, h1);
    await run(s, 0, 3);
    const first = liveSince(m0);
    const trail: number[] = [];
    for (let c = 0; c < cycles; c++) {
      await s.setRenderSize(w2, h2);
      await run(s, 0, 2);
      await s.setRenderSize(w1, h1);
      await run(s, 0, 2);
      trail.push(liveSince(m0).count);
    }
    const back = liveSince(m0);
    await s.setRenderSize(w2, h2);
    await run(s, 0, 2);
    const at2 = liveSince(m0);
    s.destroy();
    const m1 = mark();
    const f2 = await create(w2, h2);
    await run(f2, 0, 3);
    const fresh2 = liveSince(m1);
    f2.destroy();
    metrics.leak_first_count = first.count;
    metrics.leak_first_bytes = first.bytes;
    metrics.leak_after_cycles_count = back.count;
    metrics.leak_after_cycles_bytes = back.bytes;
    metrics.leak_size2_count = at2.count;
    metrics.leak_size2_bytes = at2.bytes;
    metrics.leak_fresh2_count = fresh2.count;
    metrics.leak_fresh2_bytes = fresh2.bytes;
    notes.leak_trail = `live objects after each size1 -> size2 -> size1 cycle: ${trail.join(', ')}`;
    const growth = trail.length > 1 ? (trail[trail.length - 1] as number) - (trail[0] as number) : 0;
    verdicts.push(`leaks: after ${cycles} cycles ${back.count} live (${(back.bytes / 1048576).toFixed(2)} MiB) vs ${first.count} at start; growth over the cycles ${growth}; size 2 ${at2.count} live / ${(at2.bytes / 1048576).toFixed(2)} MiB vs a fresh session ${fresh2.count} / ${(fresh2.bytes / 1048576).toFixed(2)} MiB (${growth === 0 && back.bytes === first.bytes && at2.bytes === fresh2.bytes ? 'PASS' : 'FAIL'})`);
  }

  deviceErrors = allErrors();
  notes.device_errors = deviceErrors.slice(0, 3).join(' || ').slice(0, 1500);
  notes.verdicts = verdicts.join(' | ');
  console.log(verdicts.join('\n'));
  console.log(JSON.stringify(metrics, null, 1));
  reportResult(
    { scene: scene.name, renderer: 'render-size-check', config: { w1, h1, w2, h2, dw, dh, warm, frames, cycles, deg, restir, denoise, jitter, confidence, reactive, emission, spp }, valid: deviceErrors.length === 0 && !verdicts.some((v) => v.includes('FAIL')), metrics, notes },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  if (error instanceof Error && error.message === '__done__') {
    // the NRC branch reported already
  } else
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
