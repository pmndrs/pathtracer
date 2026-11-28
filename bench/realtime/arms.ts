/**
 * The denoiser arms of the shoot-out (docs/internal/design/denoiser-shootout.md section 4): every denoiser the live page can put on either side
 * of the split view. Each one is a `DenoiserArm` (`denoiser-arm.ts`) wired to classes of the linked `denoiser` package (public exports only:
 * `denoiser/realtime`, `denoiser/ffx`); this file writes no filter. The chain's built-in SVGF / OIDN / none branches are listed too (`builtin`).
 *
 * Inputs for every den arm: the chain's packed textures. Diffuse `{ radiance: tex.diffuse, hitDistance: tex.hitD }`, specular
 * `{ radiance: tex.specular, hitDistance: tex.hitS, demodulation: tex.specF }`, guides `{ depth, normal, motion, roughness, albedo, viewZ, motionZ }`.
 */
import { DiffuseDenoiser, DiffuseSpecularDenoiser, SpecularDenoiser } from 'denoiser/realtime';
import { FfxReflectionDenoiser, Gi1Denoiser } from 'denoiser/ffx';
import type { OidnArmSettings } from './chain.ts';
import type { ArmCamera, ArmEntry, ArmInputs, ArmOutput, DenoiserArm } from './denoiser-arm.ts';

/** What the denoiser classes take as guides (`FrameGuides`). */
export function armGuides(i: ArmInputs): Record<'depth' | 'normal' | 'motion' | 'roughness' | 'albedo' | 'viewZ' | 'motionZ', GPUTexture> {
  const t = i.tex;
  return { depth: i.depth, normal: t.normal, motion: t.motion, roughness: t.roughness, albedo: t.albedo, viewZ: t.viewZ, motionZ: t.motionZ };
}

/** Sum of the last per-pass GPU times of a den denoiser (ms), null when the map is missing or empty (no `timestamp-query`). */
export function sumTimings(timings: ReadonlyMap<string, number> | undefined): number | null {
  if (!timings || timings.size === 0) return null;
  let sum = 0;
  for (const v of timings.values()) sum += v;
  return sum;
}

/** `DiffuseSpecularDenoiser` (one joint dispatch for both signals) with the given options; `remodulate` is on, so the chain composites as it does for its own SVGF. */
class JointArm implements DenoiserArm {
  private den: DiffuseSpecularDenoiser | null = null;
  constructor(
    readonly id: string,
    readonly label: string,
    private readonly device: GPUDevice,
    private readonly options: Record<string, unknown>,
  ) {}

  configure(width: number, height: number): void {
    this.den?.dispose();
    this.den = new DiffuseSpecularDenoiser(this.device, { ...this.options, remodulate: true, timestamps: true } as never);
    this.den.configure({ width, height });
  }

  dispatch(i: ArmInputs): ArmOutput {
    const t = i.tex;
    const out = (this.den as DiffuseSpecularDenoiser).dispatchBoth(
      { diffuse: { radiance: t.diffuse, hitDistance: t.hitD }, specular: { radiance: t.specular, hitDistance: t.hitS, demodulation: t.specF } } as never,
      armGuides(i) as never,
      i.camera as ArmCamera as never,
    );
    return { kind: 'split', diffuse: out.diffuse, specular: out.specular, remodulated: true };
  }

  resetHistory(): void {
    this.den?.resetHistory();
  }

  gpuMs(): number | null {
    return sumTimings(this.den?.gpuTimings);
  }

  dispose(): void {
    this.den?.dispose();
    this.den = null;
  }
}

/** The part of a one-signal den denoiser the pair arm uses. */
interface SignalDenoiser {
  readonly gpuTimings?: ReadonlyMap<string, number>;
  configure(config: { width: number; height: number }): void;
  dispatch(inputs: never, guides: never, camera: never): GPUTexture;
  resetHistory(): void;
  dispose(): void;
}

/** Two different denoisers, one per signal. They return demodulated signals: the chain multiplies by the albedo and specular factors. */
class PairArm implements DenoiserArm {
  private d: SignalDenoiser | null = null;
  private s: SignalDenoiser | null = null;
  constructor(
    readonly id: string,
    readonly label: string,
    private readonly device: GPUDevice,
    private readonly makeDiffuse: (device: GPUDevice) => SignalDenoiser,
    private readonly makeSpecular: (device: GPUDevice) => SignalDenoiser,
  ) {}

  configure(width: number, height: number): void {
    this.dispose();
    this.d = this.makeDiffuse(this.device);
    this.s = this.makeSpecular(this.device);
    this.d.configure({ width, height });
    this.s.configure({ width, height });
  }

  dispatch(i: ArmInputs): ArmOutput {
    const t = i.tex;
    const guides = armGuides(i) as never;
    const camera = i.camera as ArmCamera as never;
    const diffuse = (this.d as SignalDenoiser).dispatch({ radiance: t.diffuse, hitDistance: t.hitD } as never, guides, camera);
    const specular = (this.s as SignalDenoiser).dispatch({ radiance: t.specular, hitDistance: t.hitS } as never, guides, camera);
    return { kind: 'split', diffuse, specular, remodulated: false };
  }

  resetHistory(): void {
    this.d?.resetHistory();
    this.s?.resetHistory();
  }

  gpuMs(): number | null {
    const a = sumTimings(this.d?.gpuTimings);
    const b = sumTimings(this.s?.gpuTimings);
    return a === null && b === null ? null : (a ?? 0) + (b ?? 0);
  }

  dispose(): void {
    this.d?.dispose();
    this.s?.dispose();
    this.d = null;
    this.s = null;
  }
}

/** One arm of the shoot-out list. `builtin` arms run the chain's own branches; the others are `DenoiserArm`s made by `create`; `disabled` says why an arm cannot run. */
export interface ShootoutArm extends Partial<ArmEntry> {
  id: string;
  label: string;
  /** Two plain sentences for the page: what this denoiser is and what to look for. */
  blurb: string;
  builtin?: { kind: 'svgf' | 'oidn' | 'none'; oidn?: Partial<OidnArmSettings> };
  /** Why the arm is not selectable (one line, shown in the page). */
  disabled?: string;
}

/** The paper's SVGF as den's `svgf` id pins it (the package defaults moved on since: anti-lag, young-pixel weights, soft normal test, f16 rounding). */
const SVGF_PINNED = { antiLag: 'off', youngNormalPower: 0, normalTest: 'center', f16Rounding: 'store' };

export const ARMS: ShootoutArm[] = [
  {
    id: 'chain',
    label: "Chain's own SVGF",
    blurb: "The filter the real-time chain ships with: it averages the last frames, drops history where the light changed, and blurs what is left. Look for soft detail and short trails behind moving things.",
    builtin: { kind: 'svgf' },
  },
  {
    id: 'svgf',
    label: 'SVGF (paper)',
    blurb: 'The classic filter from the SVGF paper: it averages the last frames, then blurs the leftover noise along edges. Look for smeared lighting when the lights or the camera change.',
    create: async (device) => new JointArm('svgf', 'svgf (paper)', device, SVGF_PINNED),
  },
  {
    id: 'svgf-auto',
    label: 'A-SVGF (lag detector)',
    blurb: 'The same filter with a built-in lag detector that throws away old frames when the light changes. Look for fewer trails than plain SVGF, and a bit more noise right after a change.',
    create: async (device) => new JointArm('svgf-auto', 'a-svgf', device, { antiLag: 'auto' }),
  },
  {
    id: 'recurrent',
    label: 'Recurrent filter',
    blurb: 'A newer filter that keeps one blurred history and follows reflections back to where they came from. Look for steadier reflections; edges can go soft.',
    create: async (device) => new JointArm('recurrent', 'recurrent', device, { filter: 'recurrent', diffuse: { filter: 'recurrent' }, specular: { filter: 'recurrent' } }),
  },
  {
    id: 'gi1+svgf-auto',
    label: 'GI-1.0 + A-SVGF reflections',
    blurb: "AMD's GI-1.0 denoiser for bounce light, with the lag-detecting filter on reflections. Look for smooth, stable light on the walls and floor.",
    create: async (device) =>
      new PairArm(
        'gi1+svgf-auto',
        'gi-1.0 + a-svgf',
        device,
        (d) => new Gi1Denoiser(d, { timestamps: true }) as unknown as SignalDenoiser,
        (d) => new SpecularDenoiser(d, { antiLag: 'auto', timestamps: true } as never) as unknown as SignalDenoiser,
      ),
  },
  {
    id: 'svgf-auto+ffx',
    label: 'A-SVGF + FFX reflections',
    blurb: "The lag-detecting filter on bounce light and AMD's reflection denoiser on shiny surfaces. Look for sharper, steadier reflections on the metal floor (Sponza glossy).",
    create: async (device) =>
      new PairArm(
        'svgf-auto+ffx',
        'a-svgf + ffx reflections',
        device,
        (d) => new DiffuseDenoiser(d, { antiLag: 'auto', timestamps: true } as never) as unknown as SignalDenoiser,
        (d) => new FfxReflectionDenoiser(d, { timestamps: true }) as unknown as SignalDenoiser,
      ),
  },
];

export const armById = (id: string): ShootoutArm | undefined => ARMS.find((a) => a.id === id);
