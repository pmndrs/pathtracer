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
import { cameraKey } from './chain-math.ts';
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
  readonly id: string;
  readonly label: string;
  private readonly device: GPUDevice;
  private readonly options: Record<string, unknown>;
  constructor(id: string, label: string, device: GPUDevice, options: Record<string, unknown>) {
    this.id = id;
    this.label = label;
    this.device = device;
    this.options = options;
  }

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
  readonly id: string;
  readonly label: string;
  private readonly device: GPUDevice;
  private readonly makeDiffuse: (device: GPUDevice) => SignalDenoiser;
  private readonly makeSpecular: (device: GPUDevice) => SignalDenoiser;
  constructor(id: string, label: string, device: GPUDevice, makeDiffuse: (device: GPUDevice) => SignalDenoiser, makeSpecular: (device: GPUDevice) => SignalDenoiser) {
    this.id = id;
    this.label = label;
    this.device = device;
    this.makeDiffuse = makeDiffuse;
    this.makeSpecular = makeSpecular;
  }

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

/**
 * Plain accumulation of the raw frame while the camera stays still (the OIDN prep's progressive mean, without a network); any change of the
 * camera or a cut restarts it. The reference for how clean a still image gets; as soon as you move it is the raw 1-spp frame again.
 */
const ACCUMULATE_WGSL = /* wgsl */ `
struct P { reset: u32, w: u32, h: u32, count: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var raw: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> mean: array<vec4f>;
@group(0) @binding(3) var outColor: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn armAccumulate(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.w || gid.y >= p.h) { return; }
  let i = gid.y * p.w + gid.x;
  let c = textureLoad(raw, gid.xy, 0).xyz;
  var m = c;
  if (p.reset == 0u) { m = mix(mean[i].xyz, c, 1.0 / p.count); }
  mean[i] = vec4f(m, 1.0);
  textureStore(outColor, gid.xy, vec4f(m, 1.0));
}
`;

class AccumulateArm implements DenoiserArm {
  readonly id = 'accumulate';
  readonly label = 'accumulate';
  private pipe: GPUComputePipeline | null = null;
  private params: GPUBuffer | null = null;
  private mean: GPUBuffer | null = null;
  private out: GPUTexture | null = null;
  private group: GPUBindGroup | null = null;
  private raw: GPUTexture | null = null;
  private w = 0;
  private h = 0;
  private count = 0;
  private key = '';
  private readonly device: GPUDevice;
  constructor(device: GPUDevice) {
    this.device = device;
  }

  configure(width: number, height: number): void {
    this.dispose();
    const d = this.device;
    this.w = width;
    this.h = height;
    this.pipe = d.createComputePipeline({ label: 'arm accumulate', layout: 'auto', compute: { module: d.createShaderModule({ label: 'arm accumulate', code: ACCUMULATE_WGSL }), entryPoint: 'armAccumulate' } });
    this.params = d.createBuffer({ label: 'arm accumulate params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.mean = d.createBuffer({ label: 'arm accumulate mean', size: width * height * 16, usage: GPUBufferUsage.STORAGE });
    this.out = d.createTexture({ label: 'arm accumulate out', size: { width, height }, format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.group = null;
    this.count = 0;
  }

  dispatch(i: ArmInputs): ArmOutput {
    const moved = i.reset || cameraKey(i.ptCamera) !== this.key;
    this.key = cameraKey(i.ptCamera);
    this.count = moved ? 1 : this.count + 1;
    const p = new ArrayBuffer(16);
    new Uint32Array(p, 0, 3).set([moved ? 1 : 0, this.w, this.h]);
    new Float32Array(p, 12, 1).set([this.count]);
    this.device.queue.writeBuffer(this.params as GPUBuffer, 0, p);
    if (!this.group || this.raw !== i.tex.raw) {
      this.raw = i.tex.raw;
      this.group = this.device.createBindGroup({
        layout: (this.pipe as GPUComputePipeline).getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.params as GPUBuffer } }, { binding: 1, resource: i.tex.raw.createView() }, { binding: 2, resource: { buffer: this.mean as GPUBuffer } }, { binding: 3, resource: (this.out as GPUTexture).createView() }],
      });
    }
    const encoder = this.device.createCommandEncoder({ label: 'arm accumulate' });
    const pass = encoder.beginComputePass({ label: 'arm accumulate' });
    pass.setPipeline(this.pipe as GPUComputePipeline);
    pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(Math.ceil(this.w / 8), Math.ceil(this.h / 8));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return { kind: 'beauty', color: this.out as GPUTexture };
  }

  resetHistory(): void {
    this.key = '';
    this.count = 0;
  }

  gpuMs(): number | null {
    return null;
  }

  dispose(): void {
    this.params?.destroy();
    this.mean?.destroy();
    this.out?.destroy();
    this.params = this.mean = this.out = this.group = this.raw = null;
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

/**
 * The paper's SVGF as den's `svgf` id pins it (the package defaults moved on since: anti-lag, young-pixel weights, soft normal test, f16 rounding,
 * and, since 2026-11-29, the steadier lag detector `antiLagRobust` and the diffuse output stabilizer `stabilize`). Both new ones are pinned off here
 * on purpose: without them the arm no longer depends on what the package defaults are.
 */
const SVGF_PINNED = { antiLag: 'off', youngNormalPower: 0, normalTest: 'center', f16Rounding: 'nearest', stabilize: false, antiLagRobust: false };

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
    blurb: 'The classic filter from the SVGF paper, with every later addition switched off (no lag detector, no output smoothing): it averages the last frames, then blurs the leftover noise along edges. Look for smeared lighting when the lights or the camera change.',
    create: async (device) => new JointArm('svgf', 'svgf (paper)', device, SVGF_PINNED),
  },
  {
    id: 'svgf-auto',
    label: 'A-SVGF (lag detector)',
    blurb: "The same filter at the package's own settings: a lag detector that throws away old frames when the light changes, and a steadier version of it on noisy areas (its output smoothing stays off in this arm, because the filter also puts the surface colour back). Look for fewer trails than plain SVGF, and a bit more noise right after a change.",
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
    blurb: "AMD's GI-1.0 denoiser for bounce light, with the lag-detecting filter on reflections at the package's own settings. Look for smooth, stable light on the walls and floor.",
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
    blurb: "The lag-detecting filter on bounce light, at the package's own settings including its output smoothing, and AMD's reflection denoiser on shiny surfaces. Look for sharper, steadier reflections on the metal floor (Sponza glossy).",
    create: async (device) =>
      new PairArm(
        'svgf-auto+ffx',
        'a-svgf + ffx reflections',
        device,
        (d) => new DiffuseDenoiser(d, { antiLag: 'auto', timestamps: true } as never) as unknown as SignalDenoiser,
        (d) => new FfxReflectionDenoiser(d, { timestamps: true }) as unknown as SignalDenoiser,
      ),
  },
  {
    id: 'oidn2',
    label: 'OIDN 2 (fast, every frame)',
    blurb: "Intel's neural network denoiser with the small network, run on every frame. Look for very clean flat areas and a loss of fine texture.",
    builtin: { kind: 'oidn', oidn: { moving: 'fast', stillSamples: Infinity, hold: false } },
  },
  {
    id: 'oidn2-progressive',
    label: 'OIDN 2 (progressive)',
    blurb: 'The same network, but it averages frames while the camera is still and switches to a bigger network once there are enough. Hold the camera still and watch the picture sharpen.',
    builtin: { kind: 'oidn' },
  },
  {
    id: 'accumulate',
    label: 'Accumulate (no denoiser)',
    blurb: 'Just averages frames while the camera is still, with no denoiser at all. It shows how clean a still picture gets, and the moment you move it is grainy again.',
    create: async (device) => new AccumulateArm(device),
  },
  {
    id: 'raw',
    label: 'Raw (1 sample per pixel)',
    blurb: 'The noisy frame straight from the path tracer. Look at it to see how much noise every other entry has to remove (it is for looking only, not for numbers).',
    builtin: { kind: 'none' },
  },
  {
    id: 'oidn3',
    label: 'OIDN 3',
    blurb: 'The next version of the neural denoiser.',
    disabled: 'not released yet',
  },
];

export const armById = (id: string): ShootoutArm | undefined => ARMS.find((a) => a.id === id);
