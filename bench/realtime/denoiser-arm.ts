/**
 * `DenoiserArm`: the open list of denoisers the real-time chain (`chain.ts`) can run, in place of the closed `'svgf' | 'oidn' | 'none'`
 * (docs/internal/design/denoiser-shootout.md section 4). An arm is handed the packed frame textures of a `PipelineArm` and returns either two
 * split signals (diffuse + specular, the chain composites them) or a finished beauty frame.
 *
 * The chain's built-in SVGF, OIDN and none branches stay where they are; `PipelineArm.setArm(arm)` runs an external arm in front of them.
 * Lifecycle: `ArmEntry.create` (async: pipelines, weights), `configure`, `dispatch` once per frame, `resetHistory` on a cut, `dispose`.
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import type { PipelineArm } from './chain.ts';

/** The camera of a frame, exactly what the chain's SVGF branch builds. */
export interface ArmCamera {
  view: Float32Array;
  projection: Float32Array;
  prevView: Float32Array;
  prevProjection: Float32Array;
  near: number;
  far: number;
  jitter: [number, number];
  position: [number, number, number];
}

export interface ArmInputs {
  /** Render-res textures: diffuse / specular demodulated (rgba16f), albedo, specF, normal (world), motion (xy NDC cur-prev, z flag, w prev depth), emission, raw; viewZ, motionZ, roughness, hitD, hitS (r32f). */
  tex: PipelineArm['tex'];
  /** depth32float made from viewZ. */
  depth: GPUTexture;
  camera: ArmCamera;
  /** The unjittered look-at camera, for still-camera logic. */
  ptCamera: PtLookAtCamera;
  /** A cut, the first frame, or an arm switch: drop history. */
  reset: boolean;
}

export type ArmOutput =
  /** The chain composites: + emission, and x albedo / specF when `remodulated` is false. */
  | { kind: 'split'; diffuse: GPUTexture; specular: GPUTexture; remodulated: boolean }
  /** Final linear radiance including emission and sky, render res, rgba16float. */
  | { kind: 'beauty'; color: GPUTexture };

export interface DenoiserArm {
  readonly id: string;
  readonly label: string;
  /** Allocate for a size. Called once after `create` and on every resize. */
  configure(width: number, height: number): void;
  /** After the frame's pack was submitted; may submit its own command buffers. Async arms return a promise, the chain awaits it. */
  dispatch(i: ArmInputs): ArmOutput | Promise<ArmOutput>;
  resetHistory(): void;
  /** Sum of the last resolved per-pass GPU timestamps (ms), null if there are none. */
  gpuMs(): number | null;
  dispose(): void;
}

export interface ArmEntry {
  label: string;
  /** Two plain sentences for the page: what this denoiser is, what to look for. */
  blurb: string;
  create(device: GPUDevice): Promise<DenoiserArm>;
}
