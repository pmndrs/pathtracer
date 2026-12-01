/**
 * Heatmap display of integrator counter images (R4): files named `counter_*` (`counter_depth`, `counter_rays`, `counter_shadow_rays`, `counter_alpha_steps`, ...)
 * hold a per-pixel count (mean over samples) in a grey PFM. The viewer shows them through a colour map with a legend instead of the tonemapped image path.
 * This module is the pure part (value range, normalisation, colour, tick values); the fragment shader in `renderer.ts` implements `heatNormalize`
 * with the same formula and reads the same turbo LUT as `heatColor`, and `heatmap.test.ts` pins the formula.
 */
import { colormap } from '../../metrics/colormap.ts';

/** Log scale: t = ln(1 + K u) / ln(1 + K) with u = (v - lo) / (hi - lo): about three decades of the range above `lo`, zero stays zero, no singularity at 0. */
export const HEAT_LOG_K = 1000;

/** File names the heatmap mode applies to: `counter_depth.pfm`, `pt-megakernel__tex-mask__counter_alpha_steps.pfm`. */
export function isHeatmapName(name: string): boolean {
  const base = name.split(/[\\/]/).pop() ?? name;
  return /(^|__)counter_[a-z0-9_]+(\.pfm)?$/i.test(base);
}

export interface HeatRange { lo: number; hi: number; /** finite values counted */ count: number }

/**
 * Value range of a grey image stored as RGB (the red channel is read, `channels` is 3 or 4). Non-finite values and negatives are skipped (a counter is a count);
 * `lo` is the smallest, `hi` the largest. An image with no usable value gives lo = hi = 0.
 */
export function heatRange(data: Float32Array, channels = 3): HeatRange {
  let lo = Infinity;
  let hi = -Infinity;
  let count = 0;
  for (let i = 0; i < data.length; i += channels) {
    const v = data[i] as number;
    if (!Number.isFinite(v) || v < 0) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
    count++;
  }
  return count === 0 ? { lo: 0, hi: 0, count: 0 } : { lo, hi, count };
}

/** Union of several ranges (two counter images shown side by side share one scale). */
export function mergeHeatRanges(ranges: readonly HeatRange[]): HeatRange {
  let lo = Infinity;
  let hi = -Infinity;
  let count = 0;
  for (const r of ranges) {
    if (r.count === 0) continue;
    lo = Math.min(lo, r.lo);
    hi = Math.max(hi, r.hi);
    count += r.count;
  }
  return count === 0 ? { lo: 0, hi: 0, count: 0 } : { lo, hi, count };
}

/** Value -> [0, 1] on the legend. A flat range (hi <= lo) maps everything to 0; values outside clamp; NaN maps to 0. */
export function heatNormalize(v: number, lo: number, hi: number, log: boolean): number {
  if (!(hi > lo) || !(v === v)) return 0;
  const u = Math.min(1, Math.max(0, (v - lo) / (hi - lo)));
  return log ? Math.log(1 + HEAT_LOG_K * u) / Math.log(1 + HEAT_LOG_K) : u;
}

/** Inverse of `heatNormalize`: the value a legend position t stands for. */
export function heatTickValue(t: number, lo: number, hi: number, log: boolean): number {
  const tc = Math.min(1, Math.max(0, t));
  const u = log ? (Math.exp(tc * Math.log(1 + HEAT_LOG_K)) - 1) / HEAT_LOG_K : tc;
  return lo + u * (hi - lo);
}

/** Display colour (turbo) of a value, [r, g, b] in [0, 1], display-encoded (the legend bar and the shader's LUT use the same ramp). */
export function heatColor(v: number, lo: number, hi: number, log: boolean): [number, number, number] {
  return colormap('turbo', heatNormalize(v, lo, hi, log));
}

/** Number as the legend writes it: integers plain, small values with 3 significant digits. */
export function heatFormat(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 0.01) return v.toFixed(a >= 1 ? 2 : 3);
  return v.toExponential(1);
}

/** Legend tick labels at t = 0, 0.25, 0.5, 0.75, 1 for the current range and scale. */
export function heatTicks(lo: number, hi: number, log: boolean): string[] {
  return [0, 0.25, 0.5, 0.75, 1].map((t) => heatFormat(heatTickValue(t, lo, hi, log)));
}
