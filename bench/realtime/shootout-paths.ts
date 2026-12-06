/**
 * Camera paths and the lamp switch of the denoiser shoot-out captures (bench/pages/shootout-export.ts). No GPU globals: unit tests import it.
 *
 *   still   the scene camera, every frame
 *   orbit   `pathCamera(base, f / (frames - 1))`: +-5 degrees of yaw about the target and a 12% dolly, smoothstep ends (same path as realtime-pipeline)
 *   switch  the scene camera, lamps on until `switchFrame - 1`, off from `switchFrame`
 *   strafe  the scene camera moved sideways by 0.15 m * sin(2 pi f / 120) (camera and target together), one pose per frame
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';

export type ShootoutPath = 'still' | 'orbit' | 'switch' | 'strafe';
export const SHOOTOUT_PATHS: readonly ShootoutPath[] = ['still', 'orbit', 'switch', 'strafe'];

/** Orbit + dolly around the camera target: yaw +-5 degrees about the target, 12% dolly in, smoothstep ends. Copy of `pathCamera` in realtime-pipeline.ts. */
export function pathCamera(base: PtLookAtCamera, s: number): PtLookAtCamera {
  const k = s * s * (3 - 2 * s);
  const yaw = ((10 * Math.PI) / 180) * (k - 0.5);
  const d = [base.position[0] - base.target[0], base.position[1] - base.target[1], base.position[2] - base.target[2]] as const;
  const scale = 1 - 0.12 * k;
  const c = Math.cos(yaw);
  const sn = Math.sin(yaw);
  const pos: [number, number, number] = [base.target[0] + scale * (d[0] * c + d[2] * sn), base.target[1] + scale * d[1], base.target[2] + scale * (-d[0] * sn + d[2] * c)];
  return { ...base, position: pos };
}

/** Sideways move: camera and target shifted along the camera's right vector by `amplitude * sin(2 pi f / period)` metres. */
export function strafeCamera(base: PtLookAtCamera, f: number, amplitude = 0.15, period = 120): PtLookAtCamera {
  const d = [base.target[0] - base.position[0], base.target[1] - base.position[1], base.target[2] - base.position[2]] as const;
  // right = forward x up, with up = +y
  const len = Math.hypot(d[2], d[0]) || 1;
  const r = [-d[2] / len, 0, d[0] / len] as const;
  const k = amplitude * Math.sin((2 * Math.PI * f) / period);
  return { ...base, position: [base.position[0] + k * r[0], base.position[1], base.position[2] + k * r[2]], target: [base.target[0] + k * r[0], base.target[1], base.target[2] + k * r[2]] };
}

export interface ShootoutFrame {
  camera: PtLookAtCamera;
  /** Index of the pose (and of its reference) this frame uses. */
  pose: number;
  /** Lamp strength for the frame: 1 on, 0 off. */
  lamps: 0 | 1;
}

/** The frames of a capture. `still` and `switch` reuse their poses (1 and 2 references); `orbit` has one pose per frame. */
export function shootoutFrames(path: ShootoutPath, base: PtLookAtCamera, frames: number, switchFrame = Math.floor(frames / 2)): ShootoutFrame[] {
  return Array.from({ length: frames }, (_, f): ShootoutFrame => {
    if (path === 'strafe') return { camera: strafeCamera(base, f), pose: f, lamps: 1 };
    if (path === 'orbit') return { camera: pathCamera(base, frames > 1 ? f / (frames - 1) : 0), pose: f, lamps: 1 };
    if (path === 'switch') return f < switchFrame ? { camera: base, pose: 0, lamps: 1 } : { camera: base, pose: 1, lamps: 0 };
    return { camera: base, pose: 0, lamps: 1 };
  });
}

/** Number of distinct references a path needs. */
export function poseCount(list: readonly ShootoutFrame[]): number {
  return Math.max(...list.map((f) => f.pose)) + 1;
}

/** Capture folder name: `pt-<scene>-<path>` with the scene's own name (lowercase, dashes). */
export function captureName(sceneName: string, path: ShootoutPath): string {
  const stem = sceneName.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  return `pt-${stem}-${path}`;
}
