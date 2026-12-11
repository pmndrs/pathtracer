/**
 * Reference-noise estimate and floor-corrected relMSE (P0.29, DIVERGES V380).
 *
 * relMSE of a test image T against a finite-spp reference R_a = truth + n_a is
 *     E[(T - R_a)^2 / (R_a^2 + eps)]  =  E[(e_T)^2 / (R_a^2+eps)]  +  E[(n_a)^2 / (R_a^2+eps)]   (T independent of R_a)
 * i.e. the test image's own error PLUS the reference's noise, which is a floor no renderer can beat (Sponza: pbrt vs Mitsuba
 * reads 4.1e-3, so a target of 1e-2 waits for the test's own error to fall to ~6e-3).
 *
 * With a second reference R_b that is independent of R_a (another renderer, or another seed of the same one),
 *     R_b - R_a = n_b - n_a    =>    E[(R_b - R_a)^2 / (R_a^2+eps)] = noise_a + noise_b     (same denominator as the raw metric)
 * and with sample counts n_a, n_b (variance ~ 1/n) noise_a = pair * n_b / (n_a + n_b): half of the pair relMSE for equal spp.
 * The corrected error is  raw - noise_a  (never replacing the raw one).
 *
 * Caveats, both reported rather than hidden:
 *  - If R_a and R_b are different renderers, their systematic difference (bias^2) is inside the pair relMSE, so `noise` is an
 *    UPPER bound and the corrected error an optimistic one. Two seeds of one renderer give the clean estimate.
 *  - The estimate has its own statistical error (`se`, from the per-pixel terms, pixels taken as independent; fireflies make it
 *    a lower bound). A corrected value within 2 `se` of zero is "below the floor", not a measurement.
 */
import type { Image } from '../src/adapter.ts';
import { REL_MSE_EPS } from './metrics.ts';

export interface ReferenceNoise {
  /** Estimated E[n_a^2 / (R_a^2 + eps)], the part of `relMse(x, a)` that is the reference's own noise. */
  noise: number;
  /** Standard error of `noise` (independent pixels). */
  se: number;
  /** relMSE(b -> reference a): the raw pair value the estimate is a share of. */
  pairRelMse: number;
  /** Share of the pair value taken as a's noise (0.5 for equal sample counts). */
  share: number;
  /** Pixels used (finite in both). */
  pixels: number;
  /** Where the second reference came from: another seed of the same renderer (`seeds`, clean, P0.27) or another renderer (`cross-renderer`, an upper bound: their bias is inside it). Absent = unknown. */
  source?: 'seeds' | 'cross-renderer';
}

export interface NoiseOptions {
  eps?: number;
  /** Samples per pixel of `a` and `b`; default equal. */
  sppA?: number;
  sppB?: number;
}

/**
 * Noise of reference `a` from an independent second reference `b` of the same scene (same size).
 * The denominator uses `a` (the reference whose noise is estimated), exactly like `compareImages(x, a)`.
 */
export function estimateReferenceNoise(a: Image, b: Image, opts: NoiseOptions = {}): ReferenceNoise {
  if (a.width !== b.width || a.height !== b.height) throw new Error(`reference size mismatch: ${a.width}x${a.height} vs ${b.width}x${b.height}`);
  const eps = opts.eps ?? REL_MSE_EPS;
  const sppA = opts.sppA ?? 1;
  const sppB = opts.sppB ?? sppA;
  if (!(sppA > 0 && sppB > 0)) throw new Error('spp must be positive');
  const share = sppB / (sppA + sppB);
  const n = a.width * a.height;
  let sum = 0;
  let sumSq = 0;
  let used = 0;
  for (let i = 0; i < n; i++) {
    let term = 0;
    let ok = true;
    for (let c = 0; c < 3; c++) {
      const x = a.data[i * a.channels + c]!;
      const y = b.data[i * b.channels + c]!;
      if (!Number.isFinite(x) || !Number.isFinite(y)) { ok = false; break; }
      term += ((y - x) * (y - x)) / (x * x + eps);
    }
    if (!ok) continue;
    term /= 3;
    used++;
    sum += term;
    sumSq += term * term;
  }
  const m = used === 0 ? 0 : sum / used;
  const varTerm = used > 1 ? Math.max(sumSq / used - m * m, 0) * (used / (used - 1)) : 0;
  const se = used > 1 ? Math.sqrt(varTerm / used) : 0;
  return { noise: m * share, se: se * share, pairRelMse: m, share, pixels: used };
}

export interface CorrectedError {
  raw: number;
  /** max(raw - noise, 0). */
  corrected: number;
  noise: number;
  /** raw - noise is within 2 standard errors of the noise estimate of zero: the test error is not resolved against this reference. */
  belowFloor: boolean;
}

/** Floor-corrected relMSE next to the raw one. */
export function floorCorrected(raw: number, ref: Pick<ReferenceNoise, 'noise' | 'se'>): CorrectedError {
  const diff = raw - ref.noise;
  return { raw, corrected: Math.max(diff, 0), noise: ref.noise, belowFloor: diff < 2 * ref.se };
}

/** One cell of the reference-noise row of a metric table (P0.33): what a metric reads for a perfect renderer, given a second reference. */
export interface NoiseRowCell {
  /** The reference's noise share (`share`) or the raw pair value R2 vs R (`pair`). */
  value: number;
  /**
   * `share`: pair x share, an estimate of the part of the test's number that is the reference's noise (linear metrics MSE, relMSE);
   * `pair`: the metric of (R2 vs R), an upper bound only (non-linear metric, no clean split); `none`: not meaningful.
   */
  kind: 'share' | 'pair' | 'none';
  /** Test value minus the share (linear metrics only; never below 0). */
  corrected?: number;
}

export type NoiseRow = Record<'mse' | 'relMse' | 'smape' | 'psnr' | 'bias' | 'fireflyPct' | 'flip' | 'flipHdr', NoiseRowCell>;

interface RowMetrics {
  mse: number;
  relMse: number;
  smape: number;
  flip?: number | undefined;
  flipHdr?: number | undefined;
}

/**
 * Reference-noise row next to a test's metrics. `test` is the test-vs-R metrics, `pair` the metrics of a second, independent reference R2 against the same R
 * (same eps and tonemap). MSE and relMSE are linear in the noise variance, so their noise is `pair x share` (share 0.5 for equal sample counts,
 * `sppB / (sppA + sppB)` otherwise) and the corrected value is `test - noise`. SMAPE and the FLIPs are not linear: the row shows the pair value itself (R2 vs R)
 * as an upper bound of what a perfect renderer would read, not a correction. PSNR (taken on a tonemapped image), bias (signed) and firefly % get no cell.
 */
export function referenceNoiseRow(test: RowMetrics, pair: RowMetrics, share = 0.5): NoiseRow {
  const none: NoiseRowCell = { value: NaN, kind: 'none' };
  const linear = (t: number, p: number): NoiseRowCell => ({ value: p * share, kind: 'share', corrected: Math.max(t - p * share, 0) });
  const pairOnly = (p: number | undefined): NoiseRowCell => (p === undefined || !Number.isFinite(p) ? none : { value: p, kind: 'pair' });
  return {
    mse: linear(test.mse, pair.mse),
    relMse: linear(test.relMse, pair.relMse),
    smape: pairOnly(pair.smape),
    psnr: none,
    bias: none,
    fireflyPct: none,
    flip: pairOnly(pair.flip),
    flipHdr: pairOnly(pair.flipHdr),
  };
}
