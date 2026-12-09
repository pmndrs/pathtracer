/**
 * Guide-table light selection (P2.35, third arm next to the power alias table and the light tree).
 *
 * Same selection PROBABILITIES as the alias table (`lightSelectionWeights`, so every `lightSelection` strategy applies), a different
 * way to read them: an inclusive CDF over the lights plus a guide table of K buckets (Chen and Asau 1974, "guide table" in
 * Devroye's terms). The pick is `i = guide[floor(u K)]`, then a short forward walk `while cdf[i] <= u: i++`. The alias table costs
 * two dependent random reads (the light record's `prob`, then `pmf`) and ONE division; the guide costs one guide read, then
 * about `n / K` CDF reads (1-2 at K = n) that sit next to each other in memory. The pmf a pick reports is the light record's
 * (identical to the alias table's), so MIS weights and every consumer of `rtLightPmf` are untouched.
 *
 * Scene copy section (only with `SCENE_FLAG.lightGuide`), directly after the light records:
 *
 *     meta    (cdfBase, guideBase, K, n)         absolute vec4 indices into the table
 *     cdf     ceil(n / 4) vec4u                  f32 bit patterns, inclusive cumulative probability; zero-width entries are never picked
 *     guide   ceil(K / 4) vec4u                  first light index whose cdf exceeds b / K (rounded down by 2^-22, so a start is never late)
 *
 * The TypeScript twin of WGSL `rtSampleLight` is `sampleGuide` (same f32 operations in the same order).
 */
import { LIGHT_RECORD_VEC4S, SCENE_NONE } from './constants.ts';
import type { LightSample } from './lights.ts';

export interface GuideTable {
  /** Inclusive cumulative probability, f32; the last positive entry and every entry after it are exactly 1. */
  cdf: Float32Array;
  /** Per bucket: the first light index whose cdf exceeds the bucket's lower edge (never later than the true pick of any u in the bucket). */
  guide: Uint32Array;
  /** Bucket count K. */
  buckets: number;
}

const BELOW_ONE = 1 - 2 ** -24;

/** Default bucket count: one per light (about one CDF read after the guide read), at least 1. */
export function defaultGuideBuckets(n: number): number {
  return Math.max(1, n);
}

/** Builds the CDF and guide from selection probabilities (`AliasTable.pmf`: they sum to 1, or are uniform when nothing has power). */
export function buildGuideTable(pmf: ArrayLike<number>, buckets = defaultGuideBuckets(pmf.length)): GuideTable {
  const n = pmf.length;
  if (!(buckets >= 1) || !Number.isInteger(buckets)) throw new RangeError(`guide table: bucket count must be a positive integer, got ${buckets}`);
  const cdf = new Float32Array(n);
  let total = 0;
  for (let i = 0; i < n; i++) {
    const p = pmf[i] as number;
    if (!(p >= 0) || !Number.isFinite(p)) throw new RangeError(`guide table: probability ${i} is ${p}`);
    total += p;
  }
  let last = -1;
  for (let i = 0; i < n; i++) if ((pmf[i] as number) > 0) last = i;
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += total > 0 ? (pmf[i] as number) / total : 0;
    cdf[i] = i >= last ? 1 : Math.min(run, 1);
    if (i > 0 && (cdf[i] as number) < (cdf[i - 1] as number)) cdf[i] = cdf[i - 1] as number;
  }
  const guide = new Uint32Array(buckets);
  let i = 0;
  for (let b = 0; b < buckets; b++) {
    const lo = (b / buckets) * (1 - 2 ** -22);
    while (i < n - 1 && (cdf[i] as number) <= lo) i++;
    guide[b] = i;
  }
  return { cdf, guide, buckets };
}

/** vec4s of the section (meta + cdf + guide). */
export function guideTableVec4s(table: GuideTable): number {
  return 1 + Math.ceil(table.cdf.length / 4) + Math.ceil(table.buckets / 4);
}

/** Writes the section at vec4 `base` of `table` (a `Uint32Array` view of the scene table). */
export function packGuideTable(guide: GuideTable, words: Uint32Array, base: number): void {
  const n = guide.cdf.length;
  const cdfBase = base + 1;
  const guideBase = cdfBase + Math.ceil(n / 4);
  words.set([cdfBase, guideBase, guide.buckets, n], base * 4);
  const f = new Float32Array(1);
  const u = new Uint32Array(f.buffer);
  for (let i = 0; i < n; i++) {
    f[0] = guide.cdf[i] as number;
    words[cdfBase * 4 + i] = u[0] as number;
  }
  words.set(guide.guide, guideBase * 4);
}

/** Where the section starts: right after `lightCount` light records at vec4 `lightBase`. */
export function guideSectionBase(lightBase: number, lightCount: number): number {
  return lightBase + lightCount * LIGHT_RECORD_VEC4S;
}

/** TypeScript twin of the guide `rtSampleLight`: same f32 operations in the same order. `pmf` is the per-light selection probability (the light record's). */
export function sampleGuide(table: GuideTable, pmf: ArrayLike<number>, u: number): LightSample {
  const n = table.cdf.length;
  if (n === 0) return { index: SCENE_NONE, pmf: 0, u };
  const k = table.buckets;
  const bucket = Math.min(Math.floor(Math.fround(u * k)), k - 1);
  let i = table.guide[bucket] as number;
  while (i + 1 < n && (table.cdf[i] as number) <= u) i++;
  const lo = i > 0 ? (table.cdf[i - 1] as number) : 0;
  const hi = table.cdf[i] as number;
  const remap = Math.min(Math.max(Math.fround(Math.fround(u - lo) / Math.max(Math.fround(hi - lo), 1e-30)), 0), BELOW_ONE);
  return { index: i, pmf: pmf[i] as number, u: remap };
}

/** The probability a guide table gives light `i`: the width of its CDF interval (what `sampleGuide` really does for a uniform u, up to the f32 rounding of u K). */
export function guideProbabilityOf(table: Pick<GuideTable, 'cdf'>, i: number): number {
  return (table.cdf[i] as number) - (i > 0 ? (table.cdf[i - 1] as number) : 0);
}
