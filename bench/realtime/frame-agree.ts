/**
 * Per-pixel agreement of two kernels' frame planes (issue #20: `realtime-pipeline scenarios=schedtiming` checks that every scheduler arm renders the same image
 * before it is timed). The same measure as `wf-frame-check`: the relative difference of a pixel is its largest |component| difference over the largest |component|
 * of the two vec4s, floored at 1e-3 of the plane's mean |value| (so a dim pixel's last-ulp sums do not read as a disagreement).
 */
import type { PtFrame } from '@pmndrs/pathtracer';

export const FRAME_PLANES = ['radiance', 'diffuse', 'specular', 'normalViewZ', 'motionRoughness', 'albedo', 'specularFactor', 'emission'] as const;
export type FramePlane = (typeof FRAME_PLANES)[number];

export interface PlaneAgreement {
  /** Largest per-pixel relative difference. */
  maxRel: number;
  /** Pixels above the tolerance, over all compared frames. */
  over: number;
  total: number;
  /** Pixels whose floats are bit-identical. */
  same: number;
  nonFinite: number;
}

export type FrameAgreement = Record<FramePlane, PlaneAgreement>;

export const freshAgreement = (): FrameAgreement => Object.fromEntries(FRAME_PLANES.map((p) => [p, { maxRel: 0, over: 0, total: 0, same: 0, nonFinite: 0 }])) as FrameAgreement;

function meanAbs(a: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 4) s += Math.abs(a[i] as number) + Math.abs(a[i + 1] as number) + Math.abs(a[i + 2] as number);
  return s / Math.max(1, (a.length / 4) * 3);
}

/** Accumulates the comparison of one frame of `a` and `b` into `into` (all four lanes of every plane; a NaN counts as a non-finite pixel and a difference). */
export function accumulateAgreement(a: PtFrame, b: PtFrame, tol: number, into: FrameAgreement, planes: readonly FramePlane[] = FRAME_PLANES): void {
  for (const p of planes) {
    const x = a[p];
    const y = b[p];
    const g = into[p];
    const floor = 1e-3 * meanAbs(x);
    for (let i = 0; i < x.length; i += 4) {
      let diff = 0;
      let size = 0;
      let identical = true;
      let finite = true;
      for (let k = 0; k < 4; k++) {
        const u = x[i + k] as number;
        const v = y[i + k] as number;
        if (!Object.is(u, v)) identical = false;
        if (!Number.isFinite(u) || !Number.isFinite(v)) {
          finite = false;
          continue;
        }
        diff = Math.max(diff, Math.abs(u - v));
        size = Math.max(size, Math.abs(u), Math.abs(v), floor);
      }
      const rel = !finite ? Infinity : size > 0 ? diff / size : 0;
      if (!finite) g.nonFinite++;
      g.maxRel = Math.max(g.maxRel, rel);
      if (rel > tol) g.over++;
      if (identical) g.same++;
      g.total++;
    }
  }
}

/** The worst plane's largest relative difference. */
export const worstRel = (g: FrameAgreement): number => Math.max(...FRAME_PLANES.map((p) => g[p].maxRel));
