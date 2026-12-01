/**
 * Region-mean agreement of two render sets (P0.33, DIVERGES V552; idea from ThreeRT's `unbiased-check`, notes/16-threert.md section 5).
 *
 * Two renders of the same scene by two traversals (CPU walk vs GPU walk, BVH2 vs BVH4, quantized vs f32 nodes) must agree in
 * EXPECTATION, not per pixel: a different tie order or a different fused multiply flips a few edge samples, which is noise-sized
 * at high spp. What a real traversal bug does (a watertight slip, a culled hit at a box boundary) is shift a region's MEAN by a
 * constant fraction, and that shows up at high spp even when relMSE against a noisy reference does not.
 *
 * Standard errors come from independent seeds: each side renders K >= 2 images with different (hashed!) seeds; a region's mean
 * per image is one sample, so the standard error of the side's mean is s / sqrt(K), where s is the sample standard deviation over
 * images. No reference is needed. With few seeds the sample variance is itself noisy (the z of a pair is t-distributed with about
 * K_A + K_B - 2 degrees of freedom): `expectedChi2PerDof` is the matching expectation of mean(z^2) when the sides agree, and
 * the verdict uses a z limit that accounts for the number of regions.
 *
 * Pure functions, no GPU: the check page (`walk-agreement`) feeds them GPU renders, tests feed them synthetic noise.
 */
import type { Image } from '../src/adapter.ts';

/** Mean luminance (Rec.709 weights, or the plain channel for a 1-channel image) of every cell of an nx x ny grid, row-major, top row first. */
export interface RegionMeans {
  nx: number;
  ny: number;
  means: Float64Array;
  /** Pixels left out because a channel was not finite (counted, never silently dropped). */
  nonFinite: number;
}

export function regionMeans(image: Image, nx: number, ny: number = nx): RegionMeans {
  if (!(nx >= 1 && ny >= 1)) throw new Error('grid must be at least 1x1');
  const { width, height, channels, data } = image;
  const sum = new Float64Array(nx * ny);
  const count = new Float64Array(nx * ny);
  let nonFinite = 0;
  for (let y = 0; y < height; y++) {
    const gy = Math.min(ny - 1, Math.floor((y * ny) / height));
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * channels;
      const r = data[o]!;
      const g = channels >= 3 ? data[o + 1]! : r;
      const b = channels >= 3 ? data[o + 2]! : r;
      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
        nonFinite++;
        continue;
      }
      const cell = gy * nx + Math.min(nx - 1, Math.floor((x * nx) / width));
      sum[cell]! += channels >= 3 ? 0.2126 * r + 0.7152 * g + 0.0722 * b : r;
      count[cell]! += 1;
    }
  }
  const means = new Float64Array(nx * ny);
  for (let i = 0; i < means.length; i++) means[i] = count[i]! > 0 ? sum[i]! / count[i]! : NaN;
  return { nx, ny, means, nonFinite };
}

export interface RegionRow {
  index: number;
  /** Grid column / row of the region. */
  gx: number;
  gy: number;
  meanA: number;
  meanB: number;
  /** Standard errors of the two side means (over seeds). */
  seA: number;
  seB: number;
  /** meanB - meanA, its standard error and the ratio. 0 / 0 reads 0; a nonzero difference with no spread reads +-Infinity. */
  diff: number;
  se: number;
  z: number;
  /** meanB / meanA - 1 (NaN for a zero mean). */
  rel: number;
}

export interface RegionComparison {
  nx: number;
  ny: number;
  seedsA: number;
  seedsB: number;
  rows: RegionRow[];
  /** Whole-image mean of each side (mean over seeds of the per-seed image mean), its standard error, and B / A - 1 with its standard error. */
  global: { meanA: number; meanB: number; seA: number; seB: number; rel: number; relSe: number; z: number };
  maxAbsZ: number;
  worst: RegionRow | null;
  /** Mean of z^2 over regions; compare with `expectedChi2PerDof`. */
  chi2PerDof: number;
  /** E[z^2] when the sides agree: nu / (nu - 2) for a t statistic with nu = seedsA + seedsB - 2 (Infinity-safe: 1 for nu > 200). */
  expectedChi2PerDof: number;
  /** |z| above this fails (Bonferroni over the regions at 1% family-wise, normal quantile, widened for the t tail). */
  zLimit: number;
  /** Regions with |z| > zLimit. */
  failing: number;
  nonFinite: number;
  ok: boolean;
}

function meanVar(values: readonly number[]): { mean: number; variance: number } {
  const n = values.length;
  let m = 0;
  for (const v of values) m += v / n;
  let s = 0;
  for (const v of values) s += (v - m) * (v - m);
  return { mean: m, variance: n > 1 ? s / (n - 1) : NaN };
}

/** x with P(Z > x) = p for a standard normal Z (bisection on erfc: Q(x) = erfc(x / sqrt 2) / 2). */
export function normalQuantileUpper(p: number): number {
  const q = (x: number): number => 0.5 * erfc(x / Math.SQRT2);
  let lo = 0;
  let hi = 40;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (q(mid) > p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** Complementary error function (Numerical Recipes erfcc, fractional error < 1.2e-7: enough for a test limit). */
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

export interface CompareOptions {
  /** Family-wise false-alarm rate for the per-region test (default 0.01). */
  alpha?: number;
  /** A whole-image |z| above this also fails (default 4). */
  globalZLimit?: number;
}

/**
 * `a` and `b` are the per-seed region means of the two sides (`regionMeans(...).means`, one array per independent seed, same grid).
 * Passes when no region is beyond `zLimit`, the global mean agrees and mean(z^2) is not above twice its expectation (a spread of
 * small shifts across many regions is a bias too, even when no single region is beyond the limit).
 */
export function compareRegionMeans(a: readonly Float64Array[], b: readonly Float64Array[], nx: number, ny: number, nonFinite = 0, options: CompareOptions = {}): RegionComparison {
  if (a.length < 2 || b.length < 2) throw new Error(`need at least 2 seeds per side (got ${a.length} and ${b.length}): the standard error comes from the spread over seeds`);
  const cells = nx * ny;
  for (const m of [...a, ...b]) if (m.length !== cells) throw new Error(`region mean array has ${m.length} cells, grid is ${nx}x${ny}`);
  const alpha = options.alpha ?? 0.01;
  const nu = a.length + b.length - 2;
  const expectedChi2PerDof = nu > 200 ? 1 : nu > 2 ? nu / (nu - 2) : Infinity;
  // Bonferroni over the regions, then a t-tail allowance: the normal limit times sqrt(nu / (nu - 2)) (the t's inflated spread).
  const zNormal = normalQuantileUpper(alpha / cells / 2);
  const zLimit = nu > 2 ? zNormal * Math.sqrt(nu / (nu - 2)) * (nu < 30 ? 1.25 : 1) : Infinity;

  const rows: RegionRow[] = [];
  let sumZ2 = 0;
  let used = 0;
  let maxAbsZ = 0;
  let worst: RegionRow | null = null;
  let failing = 0;
  for (let i = 0; i < cells; i++) {
    const sa = meanVar(a.map((m) => m[i]!));
    const sb = meanVar(b.map((m) => m[i]!));
    const seA = Math.sqrt(sa.variance / a.length);
    const seB = Math.sqrt(sb.variance / b.length);
    const diff = sb.mean - sa.mean;
    const se = Math.hypot(seA, seB);
    const z = diff === 0 ? 0 : se > 0 ? diff / se : diff > 0 ? Infinity : -Infinity;
    const row: RegionRow = { index: i, gx: i % nx, gy: Math.floor(i / nx), meanA: sa.mean, meanB: sb.mean, seA, seB, diff, se, z, rel: sa.mean !== 0 ? sb.mean / sa.mean - 1 : NaN };
    rows.push(row);
    if (Number.isFinite(z)) {
      sumZ2 += z * z;
      used++;
    }
    if (Math.abs(z) > Math.abs(worst?.z ?? -1) || worst === null) worst = row;
    maxAbsZ = Math.max(maxAbsZ, Math.abs(z));
    if (Math.abs(z) > zLimit) failing++;
  }
  const gA = meanVar(a.map((m) => m.reduce((s, v) => s + v, 0) / cells));
  const gB = meanVar(b.map((m) => m.reduce((s, v) => s + v, 0) / cells));
  const seA = Math.sqrt(gA.variance / a.length);
  const seB = Math.sqrt(gB.variance / b.length);
  const gse = Math.hypot(seA, seB);
  const gdiff = gB.mean - gA.mean;
  const globalZ = gdiff === 0 ? 0 : gse > 0 ? gdiff / gse : Infinity * Math.sign(gdiff);
  const global = { meanA: gA.mean, meanB: gB.mean, seA, seB, rel: gB.mean / gA.mean - 1, relSe: Math.hypot(seB / gA.mean, (gB.mean * seA) / (gA.mean * gA.mean)), z: globalZ };
  const chi2PerDof = used > 0 ? sumZ2 / used : NaN;
  const globalLimit = options.globalZLimit ?? 4;
  const ok = failing === 0 && Math.abs(globalZ) <= globalLimit * (nu < 30 ? 1.25 : 1) && !(chi2PerDof > 2 * expectedChi2PerDof);
  return { nx, ny, seedsA: a.length, seedsB: b.length, rows, global, maxAbsZ, worst, chi2PerDof, expectedChi2PerDof, zLimit, failing, nonFinite, ok };
}

/** One-paragraph text of a comparison for a report or a console. */
export function describeComparison(c: RegionComparison, labelA = 'A', labelB = 'B'): string {
  const w = c.worst;
  const pct = (v: number): string => `${(v * 100).toFixed(3)}%`;
  return [
    `${labelB} vs ${labelA}: ${c.nx}x${c.ny} regions, ${c.seedsA}+${c.seedsB} seeds, global ${pct(c.global.rel)} (+-${pct(c.global.relSe)}, z ${c.global.z.toFixed(2)})`,
    `max |z| ${c.maxAbsZ.toFixed(2)} (limit ${c.zLimit.toFixed(2)}, ${c.failing} failing), mean z^2 ${c.chi2PerDof.toFixed(2)} (expected ${c.expectedChi2PerDof.toFixed(2)} if equal)`,
    w ? `worst region (${w.gx},${w.gy}): ${pct(w.rel)} (z ${w.z.toFixed(2)})` : '',
    c.nonFinite ? `${c.nonFinite} non-finite pixels excluded` : '',
    c.ok ? 'PASS' : 'FAIL',
  ].filter(Boolean).join('; ');
}
