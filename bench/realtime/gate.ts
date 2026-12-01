/**
 * Real-time gate table (R8; docs/internal/design/realtime.md section 6): the scenes and the failure scenarios of `realtime-pipeline scenarios=gate`.
 * Pure data and camera / schedule math (no GPU), so it is unit-tested; the page runs each entry through the chain and scores it.
 *
 * An entry is a scene, a camera path (or a static camera) and, for dynamic-light entries, a lamp schedule. Its truth images are OUR OWN plain tracer at the
 * chain's path length, rendered at the display size: `refs` lists them (a camera and optionally a lamp state each), `truth(f)` says which linear combination
 * of them is the right answer at frame `f` (null: no truth at that frame, it is not scored). The lamp room's image is linear in the two lamp scales (no other
 * light), so two references (lamp A alone, lamp B alone) give the truth of every frame of a switch or a fade.
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';

type V3 = [number, number, number];

export interface GateRef {
  /** The camera of this reference (display size). */
  camera: (base: PtLookAtCamera) => PtLookAtCamera;
  /** `rt-gate-lamp` only: the lamp scales (A, B) the reference is rendered with. */
  lamps?: [number, number];
}

export interface GateEntry {
  id: string;
  scene: string;
  /** What the entry is the failure scenario of. */
  failure: string;
  frames: number;
  camera: (base: PtLookAtCamera, f: number) => PtLookAtCamera;
  /** Lamp scales (A, B) at frame f (`rt-gate-lamp`); default (1, 1). */
  lamps?: (f: number) => [number, number];
  /** Frame of the event (a lamp switch, a camera cut), for the `post` rows: error at event + {0, 1, 2, 4, 8, 16}. */
  eventAt?: number;
  refs: GateRef[];
  /** Weights over `refs` at frame f, or null when the frame has no truth. */
  truth: (f: number) => number[] | null;
}

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

/** Rotates the view direction of `cam` about its own (up = +Y) axis by `yawRad`, keeping the position. */
export function yawCamera(cam: PtLookAtCamera, yawRad: number): PtLookAtCamera {
  const d = sub(cam.target as V3, cam.position as V3);
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  const r: V3 = [d[0] * c + d[2] * s, d[1], -d[0] * s + d[2] * c];
  return { ...cam, target: add(cam.position as V3, r) };
}

/** Moves position and target together by `delta` (a strafe or a dolly: no rotation, so every pixel's disocclusion is pure parallax). */
export function shiftCamera(cam: PtLookAtCamera, delta: V3): PtLookAtCamera {
  return { ...cam, position: add(cam.position as V3, delta), target: add(cam.target as V3, delta) };
}

/** The orbit + dolly of the page's `path` scenario: yaw +-5 degrees about the target, 12% dolly in, smoothstep ends. `s` in [0, 1]. */
export function orbitCamera(base: PtLookAtCamera, s: number): PtLookAtCamera {
  const k = s * s * (3 - 2 * s);
  const yaw = ((10 * Math.PI) / 180) * (k - 0.5);
  const d = sub(base.position as V3, base.target as V3);
  const scale = 1 - 0.12 * k;
  const c = Math.cos(yaw);
  const sn = Math.sin(yaw);
  const pos: V3 = [base.target[0] + scale * (d[0] * c + d[2] * sn), base.target[1] + scale * d[1], base.target[2] + scale * (-d[0] * sn + d[2] * c)];
  return { ...base, position: pos };
}

const deg = (d: number) => (d * Math.PI) / 180;
/** `n` evenly spread frames of a path of `frames` frames (the last one included): where its references are rendered. */
export const poseFrames = (frames: number, n = 3): number[] => Array.from({ length: n }, (_, i) => Math.round(((i + 1) * (frames - 1)) / n));

function pathEntry(id: string, scene: string, failure: string, frames: number, camera: GateEntry['camera']): GateEntry {
  const poses = poseFrames(frames);
  return { id, scene, failure, frames, camera, refs: poses.map((f) => ({ camera: (b: PtLookAtCamera) => camera(b, f) })), truth: (f) => (poses.includes(f) ? poses.map((p) => (p === f ? 1 : 0)) : null) };
}

/** Lamp-room reference states: A alone and B alone; truth(f) = kA R_A + kB R_B. */
const LAMP_REFS: GateRef[] = [
  { camera: (b) => b, lamps: [1, 0] },
  { camera: (b) => b, lamps: [0, 1] },
];

const SWITCH_AT = 24;
const CUT_AT = 24;
const CUT_YAW = deg(110);

export const GATE_ENTRIES: readonly GateEntry[] = [
  pathEntry('alpha', 'rt-gate-foliage', 'alpha-heavy: 36 cutout cards, orbit + dolly (cutout silhouettes disocclude and thin leaf edges flicker)', 48, (b, f) => orbitCamera(b, f / 47)),
  pathEntry('glossy', 'sponza-glossy', 'glossy interior: polished floor and satin columns, orbit + dolly (view-dependent radiance lags in motion; motion vectors follow the surface, not the reflection)', 48, (b, f) => orbitCamera(b, f / 47)),
  pathEntry('open', 'rt-gate-open', 'open world: fly forward 1.2 m per frame with a slow turn through 15-900 m of trees and towers (far plane, big depth range, minification)', 48, (b, f) => shiftCamera(yawCamera(b, deg(0.4) * f), [0, 0, -1.2 * f])),
  pathEntry('thin', 'rt-gate-thin', 'thin geometry: 12 mm bars and 8 mm wires (about one pixel) in a slow sub-pixel strafe', 48, (b, f) => shiftCamera(b, [0.008 * f, 0, 0])),
  {
    id: 'cut',
    scene: 'sponza-white',
    failure: 'camera cut the chain is NOT told about: the pose jumps 110 degrees at frame 24 (history must be rejected by depth / normal tests alone)',
    frames: 40,
    camera: (b, f) => (f < CUT_AT ? b : yawCamera(b, CUT_YAW)),
    eventAt: CUT_AT,
    refs: [{ camera: (b) => b }, { camera: (b) => yawCamera(b, CUT_YAW) }],
    truth: (f) => (f === CUT_AT - 1 ? [1, 0] : f >= CUT_AT ? [0, 1] : null),
  },
  pathEntry('spin', 'sponza-white', 'fast rotation: 8 degrees per frame for 24 frames (192 degrees, the whole image is disocclusion at the edges, reprojection reaches far)', 24, (b, f) => yawCamera(b, deg(8) * f)),
  pathEntry('disocclusion', 'sponza-white', 'disocclusion: a 0.125 m per frame lateral strafe past the colonnade (parallax uncovers what the columns hid)', 40, (b, f) => shiftCamera(b, [0, 0, -2.5 + 0.125 * f])),
  {
    id: 'lamp-switch',
    scene: 'rt-gate-lamp',
    failure: 'dynamic light: lamp A switches off at frame 24 (a light change with no camera motion; history holds the old light)',
    frames: 40,
    camera: (b) => b,
    lamps: (f) => (f < SWITCH_AT ? [1, 1] : [0, 1]),
    eventAt: SWITCH_AT,
    refs: LAMP_REFS,
    truth: (f) => (f < SWITCH_AT ? [1, 1] : [0, 1]),
  },
  {
    id: 'lamp-fade',
    scene: 'rt-gate-lamp',
    failure: 'animated emissive: the two lamps cross-fade sinusoidally with a 24-frame period (a moving light as a smooth, continuous light change)',
    frames: 48,
    camera: (b) => b,
    lamps: (f) => [0.5 + 0.5 * Math.sin((2 * Math.PI * f) / 24), 0.5 - 0.5 * Math.sin((2 * Math.PI * f) / 24)],
    refs: LAMP_REFS,
    truth: (f) => [0.5 + 0.5 * Math.sin((2 * Math.PI * f) / 24), 0.5 - 0.5 * Math.sin((2 * Math.PI * f) / 24)],
  },
];

export function gateEntry(id: string): GateEntry {
  const e = GATE_ENTRIES.find((x) => x.id === id);
  if (!e) throw new Error(`unknown gate entry '${id}' (have: ${GATE_ENTRIES.map((x) => x.id).join(', ')})`);
  return e;
}

/** `a * ref0 + b * ref1 + ...` of equally sized float images (the truth of a frame). */
export function combineRefs(refs: readonly { width: number; height: number; channels: number; data: Float32Array }[], weights: readonly number[]): { width: number; height: number; channels: number; data: Float32Array } {
  const first = refs[0];
  if (!first) throw new Error('combineRefs: no references');
  const out = new Float32Array(first.data.length);
  refs.forEach((r, i) => {
    const w = weights[i] ?? 0;
    if (w === 0) return;
    if (r.data.length !== out.length) throw new Error('combineRefs: size mismatch');
    for (let j = 0; j < out.length; j++) out[j] = (out[j] as number) + w * (r.data[j] as number);
  });
  // alpha-like fourth channel of an rgba image stays the first reference's
  if (first.channels === 4) for (let j = 3; j < out.length; j += 4) out[j] = first.data[j] as number;
  return { width: first.width, height: first.height, channels: first.channels, data: out };
}

/**
 * Summary of a run of per-frame scores (`relmse[f]`, NaN where the frame has no truth): mean and max over scored frames, and for an entry with an event the
 * lag = frames after the event until the error is within `tol` x the settled value (mean of the last `settle` scored frames); -1 if it never settles.
 */
export function summariseScores(relmse: readonly number[], eventAt: number | undefined, tol = 1.25, settle = 4): { mean: number; max: number; lag: number; settled: number } {
  const scored = relmse.map((v, f) => ({ v, f })).filter((x) => Number.isFinite(x.v));
  const mean = scored.reduce((a, x) => a + x.v, 0) / Math.max(1, scored.length);
  const max = scored.reduce((a, x) => Math.max(a, x.v), 0);
  const tail = scored.slice(-settle);
  const settled = tail.reduce((a, x) => a + x.v, 0) / Math.max(1, tail.length);
  let lag = -1;
  if (eventAt !== undefined) {
    const after = scored.filter((x) => x.f >= eventAt);
    // the first frame from which EVERY later scored frame stays within tol of the settled value
    for (let i = 0; i < after.length; i++) if (after.slice(i).every((x) => x.v <= tol * settled)) {
      lag = (after[i] as { f: number }).f - eventAt;
      break;
    }
  }
  return { mean, max, lag, settled };
}
