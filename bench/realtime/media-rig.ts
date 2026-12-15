/**
 * V7.4: media in the real-time chain. A rig of two (three, V890) kernels fed the same cameras and seed:
 *
 *   A  (`frameMedia` off)  arms `raw` (the frame's own 1 spp beauty), `raw-acc` (the mean of the raw frames since the cut) and `svgf-all`
 *                          (SVGF on everything: the chain as it is; the medium's single scattering sits in the demodulated planes)
 *   B  (`frameMedia` on)   arm `svgf-split`: the camera ray's single scattering (orders 0-1 of the medium) is plane 6, accumulated over time with a
 *                          reprojected exponential history and NOT spatially filtered (`emissionTemporal`); SVGF filters only the rest (surfaces + multiple scattering)
 *
 *   C  (V890, `kernels` has 'rest') arm `rest-temporal`: kernel B's frames, but the rest plane goes through the rest-plane temporal accumulator (`rest-temporal.ts`) instead of SVGF
 *
 * Both run the same path length and the same estimator (forced + equiangular on homogeneous media), so `raw` of A and B are the same image up to float rounding.
 * The upscaler is created by the chain but never run (`post(..., { upscale: false })`): the denoised stage is what is measured.
 *
 * Browser side (WebGPU); the metrics are in `media-metrics.ts` (pure).
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import type { SceneDesc } from '../scenes/schema.ts';
import { readTextureRgba16f, type PipelineStage } from './chain.ts';
import { RealtimePipelineSession } from './session.ts';
import type { RestTemporalOptions } from './rest-temporal.ts';

export type MediaArm = 'raw' | 'raw-acc' | 'svgf-all' | 'svgf-split' | 'rest-temporal';
export const MEDIA_ARMS: readonly MediaArm[] = ['raw', 'raw-acc', 'svgf-all', 'svgf-split', 'rest-temporal'];

export interface MediaImg {
  width: number;
  height: number;
  channels: 4;
  data: Float32Array;
}

export interface MediaRigOptions {
  scene: SceneDesc;
  width: number;
  height: number;
  maxDepth: number;
  /** Adapter settings of the media estimator (`volumeForcedNee`, `volumeEquiangular`, `volumeMarch`, ...). */
  media: Record<string, unknown>;
  seed: number;
  /** Which kernels to build (default both). */
  kernels?: ('all' | 'split' | 'rest')[];
  /** Options of the rest-plane temporal accumulator of kernel C (`rest`). */
  rest?: Partial<RestTemporalOptions>;
  /** The plane's history floor and variance clip (`emissionTemporal`). */
  alpha?: number;
  clip?: number;
  /** Keep a CPU mean of the raw frames (`raw-acc`; one readback per frame, never in a timed region). */
  trackRaw?: boolean;
  /** SVGF options passed to the chain's denoiser (diagnostics). */
  denoiser?: Record<string, unknown>;
  /** V760: build kernel B WITHOUT `frameMedia` (and without `emissionTemporal`), i.e. the library default for `frame` + `volumes`: it must equal the explicit `frameMedia: true` arm. */
  autoSplit?: boolean;
}

export class MediaRig {
  readonly a?: RealtimePipelineSession;
  readonly b?: RealtimePipelineSession;
  readonly c?: RealtimePipelineSession;
  readonly o!: MediaRigOptions;
  frames = 0;
  private rawSum: Float64Array | null = null;
  private cutNext = true;

  private constructor(init: Record<string, unknown>) {
    Object.assign(this, init);
  }

  static async create(o: MediaRigOptions): Promise<MediaRig> {
    const kernels = o.kernels ?? ['all', 'split'];
    const mk = (split: boolean, share?: RealtimePipelineSession, rest = false) =>
      RealtimePipelineSession.create({
        scene: o.scene,
        width: o.width,
        height: o.height,
        displayWidth: 2 * o.width,
        displayHeight: 2 * o.height,
        maxDepth: o.maxDepth,
        ...(o.denoiser ? { denoiser: o.denoiser } : {}),
        ...(share ? { shareDeviceWith: share } : {}),
        adapter: { ...o.media, seed: o.seed, ...(split && o.autoSplit ? {} : { frameMedia: split }) },
        ...(split && o.autoSplit ? {} : { emissionTemporal: split ? { alpha: o.alpha ?? 0.1, clip: o.clip ?? 0 } : false }),
        ...(rest ? { restTemporal: o.rest ?? true } : {}),
      });
    const a = kernels.includes('all') ? await mk(false) : undefined;
    const b = kernels.includes('split') ? await mk(true, a) : undefined;
    const c = kernels.includes('rest') ? await mk(true, a ?? b, true) : undefined;
    return new MediaRig({ a, b, c, o });
  }

  /** A camera cut on the next frame (histories restart; the frame counter and the raw mean too). */
  cut(): void {
    this.cutNext = true;
    this.a?.cutNext();
    this.b?.cutNext();
    this.c?.cutNext();
  }

  /** One frame of every kernel at `camera` (denoised stage only; no upscaler). */
  async frame(camera: PtLookAtCamera): Promise<void> {
    if (this.cutNext) {
      this.cutNext = false;
      this.frames = 0;
      this.rawSum = null;
    }
    for (const s of [this.a, this.b, this.c]) if (s) await s.frame(camera, { upscale: false });
    this.frames++;
    if (this.o.trackRaw && this.a) {
      const img = await readTextureRgba16f(this.a.device, this.a.arm.tex.raw);
      this.rawSum ??= new Float64Array(img.data.length);
      for (let i = 0; i < img.data.length; i++) this.rawSum[i] = (this.rawSum[i] as number) + (img.data[i] as number);
    }
  }

  async device(): Promise<GPUDevice[]> {
    return [this.a?.device, this.b?.device, this.c?.device].filter((d): d is GPUDevice => !!d);
  }

  /** Stage images of the split kernel B for the bias hunt (V760): raw beauty, the raw emission plane, the temporal emission history, the denoised colour. */
  async stages(which: 'split' | 'rest' = 'split'): Promise<Record<'raw' | 'emission' | 'emissionTemporal' | 'denoised', MediaImg>> {
    const s = which === 'rest' ? this.c : this.b;
    if (!s) throw new Error(`stages: build the ${which} kernel`);
    const arm = s.arm as unknown as { tex: Record<string, GPUTexture>; emisHist?: [GPUTexture, GPUTexture]; emisIndex: number };
    const read = (t: GPUTexture) => readTextureRgba16f(s.device, t);
    const hist = arm.emisHist ? (arm.emisHist[arm.emisIndex] as GPUTexture) : (arm.tex.emission as GPUTexture);
    return { raw: await read(arm.tex.raw as GPUTexture), emission: await read(arm.tex.emission as GPUTexture), emissionTemporal: await read(hist), denoised: await read(s.arm.stage('denoised')) };
  }

  /** The image of an arm at the current frame (linear RGBA f32, render size). */
  async image(arm: MediaArm): Promise<MediaImg> {
    if (arm === 'raw-acc') {
      if (!this.rawSum) throw new Error('raw-acc: construct the rig with trackRaw');
      const data = new Float32Array(this.rawSum.length);
      for (let i = 0; i < data.length; i++) data[i] = (this.rawSum[i] as number) / this.frames;
      return { width: this.o.width, height: this.o.height, channels: 4, data };
    }
    const session = arm === 'svgf-split' ? this.b : arm === 'rest-temporal' ? this.c : this.a;
    if (!session) throw new Error(`arm ${arm}: its kernel was not built`);
    const stage: PipelineStage = arm === 'raw' ? 'raw' : 'denoised';
    return readTextureRgba16f(session.device, session.arm.stage(stage));
  }

  destroy(): void {
    this.a?.destroy();
    this.b?.destroy();
    this.c?.destroy();
  }
}
