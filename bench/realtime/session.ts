/**
 * Real-time pipeline session (P4.5 / P4.6 / P4.7, docs/internal/design/realtime.md section 5): the library's real-time path through the shared chain
 * (`chain.ts`), with NO cache. The plain path tracer is the input:
 *
 *   PtMegakernel { mode: 'realtime', frame planes, maxDepth 2, optional ReSTIR DI }   half resolution (960 x 540)
 *     -> PipelineArm: accumulate / pack (planes -> textures, depth guide from viewZ)
 *     -> Denoiser `DiffuseSpecularDenoiser` (SVGF + anti-lag) -> composite -> (reactive mask from the history length)
 *     -> pmndrs/upscaler temporal path (jitter: false)                                  full resolution (1920 x 1080)
 *     -> tonemap (ACES, sRGB, rgba8unorm)
 *
 * The P4.7 preview pipeline is the same session with `preview: true`: maxDepth 4, OIDN small (`moving: 'fast'`, every frame), no history hold.
 *
 * Jitter owner (`jitter`, N11.2): by default the path tracer's sampler (pair 0, per pixel; Owen-Sobol with ReSTIR, blue noise without), as in the track N chain
 * (nrc-pipeline.md section 4): the upscaler runs with `jitter: false`, the denoiser gets `jitter` [0, 0], and motion is jitter-free by construction.
 * `jitter: 'upscaler'` hands the upscaler core's per-frame sequence to the kernel (`integrator.cameraJitter: 'engine'`) and the denoiser; the upscaler then reconstructs with it.
 */
import { resolveIntegratorOptions, type PtLookAtCamera, type PtMegakernel, type PtRestirOptions } from '@pmndrs/pathtracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { PIPE_FAR } from './chain-math.ts';
import { PipelineArm, type DenoiserKind, type OidnArmSettings, type PipelineSettings } from './chain.ts';
import { RestTemporalArm, type RestTemporalOptions } from './rest-temporal.ts';

export interface RealtimeSessionOptions {
  scene: SceneDesc;
  width: number;
  height: number;
  displayWidth: number;
  displayHeight: number;
  /** Path length (the `realtime` preset's 2; the preview pipeline's 4). */
  maxDepth?: number;
  /** R3: Russian roulette start depth (0 = off, the real-time default: a depth cap is the termination). The kernel's `integrator.throughputCutoff` (adapter setting) is the other policy. */
  rrStartDepth?: number;
  /** R3: samples per pixel and frame (default 1); each is one `encode(1)` + accumulate into the planes, which `pack` averages. */
  spp?: number;
  /** ReSTIR DI at the first vertex (`integrator.restir`). Owen-Sobol sampler then (modes.ts: the passes do not bind the blue-noise texture yet). */
  restir?: PtRestirOptions | false;
  /** Denoiser of the chain: 'svgf' (default), 'oidn', 'none'. */
  denoise?: DenoiserKind;
  oidn?: Partial<OidnArmSettings>;
  denoiser?: PipelineSettings['denoiser'];
  upscaler?: PipelineSettings['upscaler'];
  /** Reactive mask for the upscaler from the SVGF history length (default off). */
  reactive?: PipelineSettings['reactive'];
  /** R7: renderer-driven history confidence (bench/realtime/confidence.ts); built here, switched per variant with `arm.setConfidence`. */
  confidence?: PipelineSettings['confidence'];
  /** V7.4: temporal accumulation of the emission plane before it is added back (with `adapter.frameMedia`: the camera ray's single scattering). */
  emissionTemporal?: PipelineSettings['emissionTemporal'];
  /**
   * V890 (#27): replace SVGF by the rest-plane temporal accumulator (`rest-temporal.ts`: reprojected history + geometry-only a-trous blur, no luminance weight) for a
   * `frameMedia` kernel. `true` = its defaults. Default off: the chain is unchanged (the built-in denoiser runs).
   */
  restTemporal?: Partial<RestTemporalOptions> | boolean;
  /** The P4.7 preview pipeline: maxDepth 4 and OIDN small every frame unless the options above say otherwise. */
  preview?: boolean;
  /** V7.4: run on the device of another session (textures of the two can then be combined, e.g. in a live split view). */
  shareDeviceWith?: RealtimePipelineSession;
  /**
   * Who owns the camera jitter (N11.2; one owner per pipeline, `PipelineSettings.jitter`): 'sampler' (default: the sampler's per-pixel point, the upscaler runs `jitter: false`),
   * 'upscaler' (one per-frame offset of the upscaler core's sequence for the whole image: the kernel is built with `integrator.cameraJitter: 'engine'`, the denoiser's camera and
   * the upscaler get the same offset; megakernel without ReSTIR only, the others throw) or 'centre' (pixel centres, for diagnosis).
   */
  jitter?: PipelineSettings['jitter'];
  /** Extra adapter settings (A/B knobs: `sampler`, `blueNoiseShift`, `materialLod` ...). */
  adapter?: Record<string, unknown>;
}

export interface BatchTime {
  /** Per-iteration ms: median, min, max over the rounds. */
  median: number;
  min: number;
  max: number;
  iterations: number;
  rounds: number;
}

export interface ArmStageTime {
  /** Wall ms per iteration over the rounds. */
  median: number;
  min: number;
  max: number;
  /** CPU ms per iteration before the final wait (recording / submitting; see `timeArms`). */
  cpuMedian: number;
  /** This arm's per-round time over the reference arm's (the first name), min / median / max over the rounds. */
  ratioMin: number;
  ratioMedian: number;
  ratioMax: number;
}
export type ArmTimes = Record<string, { iterations: number; rounds: number; reference: string; arms: Record<string, ArmStageTime> }>;

/**
 * SVGF despike limit of the diffuse signal for a media scene (#27, bench/results/media-firefly-ab-1217.md): 0 = off. The Denoiser's default (16 since
 * denoiser 95cef08) takes the rare bright multiple-scattering samples of a medium for spikes: -2.4% of the rest plane at frame 256 on `vol-cornell-fog`,
 * -16% on `vol-lamp-fog` (-1.2% / -1.6% of the image), and off reads within 5% of its relMSE (FLIP equal on fog, 35% lower on lamp fog) for
 * 5-8% more still-camera flicker. A larger k only shrinks the loss (64: -0.3% / -4.6% of the rest plane). Surface scenes keep the Denoiser default (16).
 */
export const MEDIA_FIREFLY_CLAMP = 0;

/** `settings.denoiser` of the chain: the caller's options; for a kernel with volumes, `diffuse.fireflyClamp` is MEDIA_FIREFLY_CLAMP unless the caller sets a clamp (shared or diffuse). */
export function denoiserFor(denoiser: PipelineSettings['denoiser'] | undefined, volumes: boolean): { denoiser?: PipelineSettings['denoiser'] } {
  const d = (denoiser ?? {}) as Record<string, unknown>;
  const diffuse = (d.diffuse ?? {}) as Record<string, unknown>;
  if (!volumes || 'fireflyClamp' in d || 'fireflyClamp' in diffuse) return denoiser ? { denoiser } : {};
  return { denoiser: { ...d, diffuse: { ...diffuse, fireflyClamp: MEDIA_FIREFLY_CLAMP } } as PipelineSettings['denoiser'] };
}

export class RealtimePipelineSession {
  readonly adapter!: PtMegakernelAdapter;
  readonly device!: GPUDevice;
  /** The ACTIVE scheduler arm: the adapter's own kernel unless `useKernel` switched (issue #20, `addKernel`). */
  kernel!: PtMegakernel;
  readonly arm!: PipelineArm;
  readonly options!: RealtimeSessionOptions;
  readonly limits!: { maxDepth: number; rrStartDepth: number };
  private camera: PtLookAtCamera | null = null;
  private cut = true;
  /** Scheduler arms (issue #20): the adapter's kernel as `main`, others added with `addKernel`; they share the device, scene copy and chain. */
  private readonly arms = new Map<string, PtMegakernel>();
  /** Frames since the last cut. */
  frames = 0;
  /** Samples per pixel and frame (R3; change between frames, not within one). */
  spp = 1;

  private constructor(init: Record<string, unknown>) {
    Object.assign(this, init);
  }

  static async create(o: RealtimeSessionOptions): Promise<RealtimePipelineSession> {
    const maxDepth = o.maxDepth ?? (o.preview ? 4 : 2);
    const limits = { maxDepth, rrStartDepth: o.rrStartDepth ?? 0 };
    const adapter = new PtMegakernelAdapter({ nee: true, mode: 'realtime', scenePacking: 'packed', maxDepth, rrStartDepth: o.rrStartDepth ?? 0, ...(o.restir ? { restir: o.restir } : {}), ...(o.jitter && o.jitter !== 'sampler' ? { cameraJitter: 'engine' as const } : {}), ...(o.adapter ?? {}) });
    if (o.shareDeviceWith?.adapter.deviceHandle) adapter.sharedDevice = o.shareDeviceWith.adapter.deviceHandle;
    await adapter.load(o.scene);
    const device = adapter.gpuContext!.device;
    const kernel = adapter.renderer as PtMegakernel;
    kernel.setFilm(o.width, o.height);
    kernel.setLimits(limits);
    kernel.setCamera(o.scene.camera as PtLookAtCamera);
    const denoise: DenoiserKind = o.denoise ?? (o.preview ? 'oidn' : 'svgf');
    const oidn: Partial<OidnArmSettings> | undefined = o.oidn ?? (o.preview ? { moving: 'fast', stillSamples: Infinity, hold: false } : undefined);
    const ps: PipelineSettings = {
      width: o.width,
      height: o.height,
      displayWidth: o.displayWidth,
      displayHeight: o.displayHeight,
      denoise,
      ...(oidn ? { oidn } : {}),
      ...denoiserFor(o.denoiser, !!resolveIntegratorOptions(kernel.options.integrator ?? {}).volumes),
      ...(o.upscaler ? { upscaler: o.upscaler } : {}),
      ...(o.jitter ? { jitter: o.jitter } : {}),
      ...(o.reactive ? { reactive: o.reactive } : {}),
      ...(o.confidence ? { confidence: o.confidence } : {}),
      // The denoiser reads viewZ beyond `far` as sky (output 0): raise the 200 m default for a scene that reaches past it (V7.5b, the WDAS cloud at ~1250 read -29%).
      ...sceneFar(adapter, o.scene.camera as PtLookAtCamera),
      // V7.5: a kernel with `frameMedia` gets the emission temporal pass by default (an explicit `emissionTemporal: false` wins).
      ...(o.emissionTemporal !== undefined ? (o.emissionTemporal ? { emissionTemporal: o.emissionTemporal } : {}) : resolveIntegratorOptions(kernel.options.integrator ?? {}).frameMedia ? { emissionTemporal: {} } : {}),
    };
    const arm = await PipelineArm.create(device, ps, o.preview ? 'preview' : 'realtime');
    if (o.restTemporal) arm.setArm(await RestTemporalArm.create(device, o.restTemporal === true ? {} : o.restTemporal));
    const session = new RealtimePipelineSession({ adapter, device, kernel, arm, options: { ...o }, limits });
    session.spp = Math.max(1, Math.round(o.spp ?? 1));
    return session;
  }

  private armMap(): Map<string, PtMegakernel> {
    if (!this.arms.has('main')) this.arms.set('main', this.kernel);
    return this.arms;
  }

  /** Names of the scheduler arms (`main` first). */
  get kernelNames(): string[] {
    return [...this.armMap().keys()];
  }

  /**
   * Issue #20: another kernel (a wavefront, a megakernel with other ReSTIR settings) on this session's device and scene copy, built by the caller from the adapter
   * (`createKernel` / `createWavefrontKernel`). It gets the session's film and limits; `useKernel` makes it the one `frame` / `encodeTrace` drive. The session owns it from here (`destroy`).
   */
  addKernel(name: string, kernel: PtMegakernel): void {
    if (this.armMap().has(name)) throw new Error(`RealtimePipelineSession.addKernel: '${name}' exists`);
    kernel.setFilm(this.options.width, this.options.height);
    kernel.setLimits(this.limits);
    this.arms.set(name, kernel);
  }

  /** Makes arm `name` the active kernel. Its camera and previous camera become the session's last one (a static camera: zero motion), its frame index and ReSTIR history are left alone; `cutNext()` + `setFrameIndex(0)` restart it. */
  useKernel(name: string): void {
    const k = this.armMap().get(name);
    if (!k) throw new Error(`RealtimePipelineSession.useKernel: unknown arm '${name}' (have ${this.kernelNames.join(', ')})`);
    this.kernel = k;
    if (this.camera) {
      k.setCamera(this.camera);
      k.setPrevCamera(this.camera);
    }
  }

  /** The render (path tracer, denoiser) size and the display size now. */
  get size(): { width: number; height: number; displayWidth: number; displayHeight: number } {
    const { width, height, displayWidth, displayHeight } = this.options;
    return { width, height, displayWidth, displayHeight };
  }

  /**
   * Issue #40 item 4: changes the render resolution (and, with `display`, the display size) of a running session WITHOUT a rebuild: no kernel, scene copy, pipeline or shader is
   * recompiled or uploaded again. Every scheduler arm's film (`PtMegakernel.setFilm`: accumulator, frame planes, ReSTIR G-buffer and reservoirs) and the chain's render-size textures
   * (`PipelineArm.setRenderSize`: reallocated at the new size, see there for why not "largest size seen") are replaced; the display stays as it is unless `display` is given, so
   * the upscale ratio changes. Call it BETWEEN frames (no frame of this session in flight: `await` the last `frame()`).
   *
   * Histories are CUT: the next frame is a camera cut (zero motion, SVGF / upscaler / OIDN / emission / ReSTIR histories restart; the kernels' frame index restarts at 0, as a session
   * created at the new size). A call with the current size does nothing (no cut), so the frames that follow are bit-identical to a run without the call. The camera is not touched:
   * the same `PtLookAtCamera` renders at the new aspect. Kernel limits (`textureConeScale` and the like) are not changed here; a caller that ties the cone scale to the
   * render / display ratio sets it with `kernel.setLimits` (the NRC session does).
   */
  async setRenderSize(width: number, height: number, display?: { width: number; height: number }): Promise<void> {
    width = Math.round(width);
    height = Math.round(height);
    const o = this.options;
    const dw = display ? Math.round(display.width) : o.displayWidth;
    const dh = display ? Math.round(display.height) : o.displayHeight;
    if (width === o.width && height === o.height && dw === o.displayWidth && dh === o.displayHeight) return;
    for (const k of this.armMap().values()) k.setFilm(width, height);
    await this.arm.setRenderSize(width, height, { width: dw, height: dh });
    o.width = width;
    o.height = height;
    o.displayWidth = dw;
    o.displayHeight = dh;
    this.cutNext();
  }

  /** A camera cut on the next frame: zero motion, the denoiser and upscaler histories (and ReSTIR's) restart. */
  cutNext(): void {
    this.cut = true;
  }

  /** The kernel's camera bookkeeping for one frame (first frame / cut: no motion; else the old camera becomes the previous one). */
  private setCamera(camera: PtLookAtCamera): void {
    if (this.cut || !this.camera) {
      this.kernel.setCamera(camera);
      this.kernel.setPrevCamera(camera);
      this.kernel.restir?.dropHistory();
      this.arm.resetHistory();
      this.cut = false;
      this.frames = 0;
    } else {
      this.kernel.nextFrame(camera);
    }
    this.camera = camera;
    this.frames++;
  }

  /** Records the path tracing of one frame and the pack into `encoder` (one sample per pixel). */
  encodeTrace(encoder: GPUCommandEncoder): void {
    const n = Math.max(1, Math.round(this.spp));
    this.arm.beginFrame(encoder);
    this.applyJitter();
    for (let k = 0; k < n; k++) {
      this.kernel.encode(encoder, 1);
      this.arm.accumulate(encoder, this.kernel.frameBuffers);
    }
    this.arm.pack(encoder, n);
  }

  /** This frame's jitter (the upscaler core's next offset, or 0 for 'centre') onto the kernel; with the sampler as the owner nothing is set. Once per rendered frame, before its `encode`. */
  private applyJitter(): void {
    const j = this.arm.nextJitter();
    if ((this.options.jitter ?? 'sampler') !== 'sampler') this.kernel.setCameraJitter(j.x, j.y);
  }

  /** The kernel's own pass only (no accumulate / pack): the path-trace stage on its own. */
  encodeKernel(encoder: GPUCommandEncoder): void {
    this.kernel.encode(encoder, 1);
  }

  /**
   * One frame: trace + pack in one submit, then denoise + composite + upscale (+ tonemap). `denoise: false` sends the raw sample to the upscaler.
   * No readback; OIDN is awaited by the chain.
   */
  async frame(camera: PtLookAtCamera, o: { denoise?: boolean; tonemap?: boolean; upscale?: boolean } = {}): Promise<void> {
    this.setCamera(camera);
    const encoder = this.device.createCommandEncoder({ label: 'realtime frame' });
    this.encodeTrace(encoder);
    this.device.queue.submit([encoder.finish()]);
    await this.arm.post(camera, { ...(o.denoise === false ? { denoise: false } : {}), ...(o.tonemap ? { tonemap: true } : {}), ...(o.upscale === false ? { upscale: false } : {}) });
  }

  /** Switch the chain's denoiser (resets the histories). */
  setDenoiser(kind: DenoiserKind, oidn: Partial<OidnArmSettings> = {}): void {
    this.arm.setDenoiser(kind, oidn);
  }

  /**
   * Wall time of a repeated piece of GPU work, per iteration: N iterations recorded into ONE command buffer (>= ~0.25 s), `rounds` rounds, each
   * awaited with `onSubmittedWorkDone` before the next (one batch in flight: CLAUDE.md Traps). Best effort: the machine's load is the caller's to record.
   */
  async timeEncoded(record: (encoder: GPUCommandEncoder) => void, o: { minMs?: number; rounds?: number; maxIterations?: number } = {}): Promise<BatchTime> {
    const minMs = o.minMs ?? 250;
    const rounds = o.rounds ?? 5;
    const batch = async (n: number): Promise<number> => {
      const e = this.device.createCommandEncoder({ label: 'realtime timing' });
      for (let i = 0; i < n; i++) record(e);
      const t0 = performance.now();
      this.device.queue.submit([e.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      return performance.now() - t0;
    };
    await batch(2);
    const probe = (await batch(4)) / 4;
    const n = Math.max(2, Math.min(o.maxIterations ?? 64, Math.ceil(minMs / Math.max(probe, 0.05))));
    const ms: number[] = [];
    for (let r = 0; r < rounds; r++) ms.push((await batch(n)) / n);
    ms.sort((a, b) => a - b);
    return { median: ms[Math.floor(ms.length / 2)] as number, min: ms[0] as number, max: ms[ms.length - 1] as number, iterations: n, rounds };
  }

  /** Same for work that submits its own command buffers (`arm.post`): `call` is invoked N times back to back, then awaited once. */
  async timeCalls(call: () => Promise<void>, o: { minMs?: number; rounds?: number; maxIterations?: number } = {}): Promise<BatchTime> {
    const minMs = o.minMs ?? 250;
    const rounds = o.rounds ?? 5;
    const batch = async (n: number): Promise<number> => {
      await this.device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let i = 0; i < n; i++) await call();
      await this.device.queue.onSubmittedWorkDone();
      return performance.now() - t0;
    };
    await batch(2);
    const probe = (await batch(4)) / 4;
    const n = Math.max(2, Math.min(o.maxIterations ?? 64, Math.ceil(minMs / Math.max(probe, 0.05))));
    const ms: number[] = [];
    for (let r = 0; r < rounds; r++) ms.push((await batch(n)) / n);
    ms.sort((a, b) => a - b);
    return { median: ms[Math.floor(ms.length / 2)] as number, min: ms[0] as number, max: ms[ms.length - 1] as number, iterations: n, rounds };
  }

  /**
   * Per-stage timing at the current camera (set one with a `frame` first): the kernel pass (with ReSTIR: its passes included), accumulate + pack,
   * the post chain without the denoiser (copy + upscale), the full post (denoise + composite + upscale), the tonemap, and the whole frame
   * (trace + pack + post + tonemap, frames queued back to back). Provisional: wall clock of batched submissions, no GPU timestamps.
   */
  async timeStages(o: { minMs?: number; rounds?: number } = {}): Promise<Record<string, BatchTime>> {
    const camera = this.camera ?? (this.options.scene.camera as PtLookAtCamera);
    if (!this.camera) await this.frame(camera);
    const r: Record<string, BatchTime> = {};
    r.trace = await this.timeEncoded((e) => this.encodeKernel(e), o);
    r.pack = await this.timeEncoded((e) => {
      this.arm.beginFrame(e);
      this.arm.accumulate(e, this.kernel.frameBuffers);
      this.arm.pack(e, 1);
    }, o);
    r.postNoDenoise = await this.timeCalls(() => this.arm.post(camera, { denoise: false }), o);
    r.post = await this.timeCalls(() => this.arm.post(camera), o);
    r.tonemap = await this.timeCalls(async () => this.arm.tonemap(), o);
    r.frame = await this.timeCalls(() => this.frame(camera, { tonemap: true }), o);
    return r;
  }

  /**
   * Issue #20: per-stage wall time of several scheduler arms measured INTERLEAVED in this one page (same device, scene copy, chain, clocks): for each stage, `rounds` rounds of one
   * batch per arm (>= `minMs`, the same iteration count for every arm, one batch in flight), the arm order alternating forward / reversed per round (ABBA for two arms). Stages:
   * `trace` (the kernel's encode, N recorded into ONE command buffer: `timeEncoded`), `pack` (begin + accumulate + pack of that arm's planes), `post` (denoise + composite + upscale: does not
   * depend on the arm, a control for the page), `frame` (N whole frames queued back to back: `timeCalls`, tonemap included). Per arm and stage: wall ms per iteration (median / min / max over the rounds),
   * the CPU ms per iteration spent recording / submitting before the wait (`cpu`: for `trace` and `pack` the time to record the N encodes, for `frame` the time the N calls took before the
   * final wait, which is the whole frame when the loop is CPU-bound), and the paired ratio against the first arm per round. Best effort: the load is the caller's to record.
   */
  async timeArms(names: string[], o: { stages?: string[]; minMs?: number; rounds?: number; maxIterations?: number } = {}): Promise<ArmTimes> {
    const stages = o.stages ?? ['trace', 'pack', 'post', 'frame'];
    const minMs = o.minMs ?? 250;
    const rounds = o.rounds ?? 5;
    const maxIt = o.maxIterations ?? 64;
    const camera = this.camera ?? (this.options.scene.camera as PtLookAtCamera);
    const out: ArmTimes = {};
    const one = async (stage: string, name: string, n: number): Promise<{ ms: number; cpu: number }> => {
      this.useKernel(name);
      await this.device.queue.onSubmittedWorkDone();
      if (stage === 'trace' || stage === 'pack') {
        const c0 = performance.now();
        const e = this.device.createCommandEncoder({ label: `arm timing ${stage}` });
        for (let i = 0; i < n; i++) {
          if (stage === 'trace') this.encodeKernel(e);
          else {
            this.arm.beginFrame(e);
            this.arm.accumulate(e, this.kernel.frameBuffers);
            this.arm.pack(e, 1);
          }
        }
        const cmd = e.finish();
        const cpu = performance.now() - c0;
        const t0 = performance.now();
        this.device.queue.submit([cmd]);
        await this.device.queue.onSubmittedWorkDone();
        return { ms: (performance.now() - t0) / n, cpu: cpu / n };
      }
      const t0 = performance.now();
      for (let i = 0; i < n; i++) {
        if (stage === 'post') await this.arm.post(camera);
        else await this.frame(camera, { tonemap: true });
      }
      const cpu = performance.now() - t0;
      await this.device.queue.onSubmittedWorkDone();
      return { ms: (performance.now() - t0) / n, cpu: cpu / n };
    };
    const med = (v: number[]): number => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] as number;
    for (const stage of stages) {
      // the same iteration count for every arm: from the slowest arm's probe
      let probe = 0;
      for (const name of names) {
        await one(stage, name, 2);
        probe = Math.max(probe, (await one(stage, name, 4)).ms);
      }
      const n = Math.max(2, Math.min(maxIt, Math.ceil(minMs / Math.max(probe, 0.05))));
      const ms: Record<string, number[]> = Object.fromEntries(names.map((k) => [k, [] as number[]]));
      const cpu: Record<string, number[]> = Object.fromEntries(names.map((k) => [k, [] as number[]]));
      for (let r = 0; r < rounds; r++) {
        for (const name of r % 2 === 0 ? names : [...names].reverse()) {
          const t = await one(stage, name, n);
          (ms[name] as number[]).push(t.ms);
          (cpu[name] as number[]).push(t.cpu);
        }
      }
      const ref = names[0] as string;
      const arms: Record<string, ArmStageTime> = {};
      for (const name of names) {
        const v = ms[name] as number[];
        const ratios = v.map((x, i) => x / ((ms[ref] as number[])[i] as number));
        arms[name] = { median: med(v), min: Math.min(...v), max: Math.max(...v), cpuMedian: med(cpu[name] as number[]), ratioMin: Math.min(...ratios), ratioMedian: med(ratios), ratioMax: Math.max(...ratios) };
      }
      out[stage] = { iterations: n, rounds, reference: ref, arms };
    }
    return out;
  }

  destroy(): void {
    for (const [name, k] of this.arms) if (name !== 'main' && k !== this.adapter.renderer) (k as unknown as { destroy?: () => void }).destroy?.();
    this.arm.destroy();
    this.adapter.dispose();
  }
}

/** `{ far }` when the scene's bounding sphere reaches past PIPE_FAR from the camera (2x margin for camera motion), else nothing (every smaller scene keeps the old chain). */
function sceneFar(adapter: PtMegakernelAdapter, camera: PtLookAtCamera): { far?: number } {
  const b = adapter.debug.copy.bounds;
  const p = camera.position;
  const reach = Math.hypot(p[0] - b.center[0], p[1] - b.center[1], p[2] - b.center[2]) + b.radius;
  return Number.isFinite(reach) && reach > PIPE_FAR ? { far: 2 * reach } : {};
}
