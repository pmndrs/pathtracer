/**
 * Textured emitters in next-event estimation (P1.4c6, DIVERGES V490-V494).
 *
 * An emissive triangle whose material has an emission texture is a light like any other (`texturedEmitters` scene copy option),
 * with radiance `emissionColor * texture(uv)` read at the sampled point. How a point is chosen is the setting:
 *  - `uniform`: uniform over the triangle (pbrt's `SampleUniformTriangle`), the area density 1 / area. Unbiased, noisy where the
 *    texture is dark or has a few bright texels;
 *  - `luminance`: proportional to the texture's luminance over the triangle. The triangle's uv footprint is tabulated on an N x N grid
 *    over the unit square that `SampleUniformTriangle` maps area-uniformly onto the triangle; a cell's weight is the mean luminance
 *    (emission colour included) of K x K taps of the level-0 texture inside it, mixed with a uniform floor `TEXTURED_EMITTER_FLOOR` so
 *    every point has a positive density (the GPU's filtered lookup may read a little light where a tap read none). The table is
 *    piecewise constant: a point is picked by the marginal CDF over rows, then the conditional CDF within the row, then uniformly
 *    inside the cell; the density at a point is `d(cell) / area` with `d` the cell's density relative to uniform (mean 1).
 *
 * A BSDF-sampled hit on such a triangle needs the same density for its MIS weight: it has the hit's barycentrics, inverts the warp
 * to the unit square and reads `d(cell)` (`rtTlHitFactor`; `texturedEmitterDensity` is the twin).
 *
 * Light power (for light selection only, never the mean): `pi * area * meanLuminance` (x2 two-sided), the mean over the same taps.
 *
 * Table layout, f32 words in the scene copy's `data` buffer, N = grid:
 *     [0, N)                  marginal CDF over rows, cumulative, last entry exactly 1
 *     [N, N + N^2)            per-row conditional CDFs (row j at N + j N), cumulative, last entry exactly 1
 *     [N + N^2, N + 2 N^2)    cell density d (row-major), mean 1
 * The light record (lights.ts) holds the table's word index in `data` and N (N = 0: no table, uniform).
 */

/** Weight of the uniform floor in every cell's density: `d = (1 - floor) * luminance / mean + floor`. */
export const TEXTURED_EMITTER_FLOOR = 1 / 64;
/** Taps per cell side. */
export const TEXTURED_EMITTER_TAPS = 4;
/** Default largest grid side (tables of N + 2 N^2 words per light: 136 words at 8). */
export const TEXTURED_EMITTER_DEFAULT_GRID = 8;

export type TexturedEmitters = 'off' | 'uniform' | 'luminance';

/** `SampleUniformTriangle` (pbrt-v4): the weights (w1, w2) of vertices 1 and 2 for `u` on the unit square; area-uniform. */
export function uniformTriangleWeights(u0: number, u1: number): [number, number] {
  let b0: number;
  let b1: number;
  if (u0 < u1) {
    b0 = u0 / 2;
    b1 = u1 - b0;
  } else {
    b1 = u1 / 2;
    b0 = u0 - b1;
  }
  return [b1, 1 - b0 - b1];
}

/** The inverse of `uniformTriangleWeights`: the unit-square point that maps to the weights (w1, w2). */
export function uniformTriangleInverse(w1: number, w2: number): [number, number] {
  const b0 = 1 - w1 - w2;
  return b0 < w1 ? [2 * b0, b0 + w1] : [b0 + w1, 2 * w1];
}

export interface TexturedEmitterTable {
  /** Grid side N. */
  grid: number;
  /** `N + 2 N^2` f32 words (layout above). */
  words: Float32Array;
  /** Mean luminance of the taps over the triangle (what the power uses). */
  meanLuminance: number;
}

/**
 * Tabulates `value(w1, w2)` (a luminance, >= 0) for a triangle. `grid` >= 1; taps per cell side `taps`. A mean of 0 (a black emitter)
 * gives the uniform table (all densities 1) and `meanLuminance` 0.
 */
export function buildTexturedEmitterTable(value: (w1: number, w2: number) => number, grid: number, taps = TEXTURED_EMITTER_TAPS): TexturedEmitterTable {
  const n = Math.max(1, Math.floor(grid));
  const cells = new Float64Array(n * n);
  let sum = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let b = 0; b < taps; b++) {
        for (let a = 0; a < taps; a++) {
          const [w1, w2] = uniformTriangleWeights((i + (a + 0.5) / taps) / n, (j + (b + 0.5) / taps) / n);
          const v = value(w1, w2);
          acc += v > 0 && Number.isFinite(v) ? v : 0;
        }
      }
      cells[j * n + i] = acc / (taps * taps);
      sum += cells[j * n + i] as number;
    }
  }
  const mean = sum / (n * n);
  const density = new Float64Array(n * n);
  for (let k = 0; k < n * n; k++) density[k] = mean > 0 ? (1 - TEXTURED_EMITTER_FLOOR) * ((cells[k] as number) / mean) + TEXTURED_EMITTER_FLOOR : 1;
  const words = new Float32Array(n + 2 * n * n);
  const rowMass = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let row = 0;
    for (let i = 0; i < n; i++) row += density[j * n + i] as number;
    rowMass[j] = row;
    let c = 0;
    for (let i = 0; i < n; i++) {
      c += (density[j * n + i] as number) / row;
      words[n + j * n + i] = i === n - 1 ? 1 : c;
    }
  }
  let total = 0;
  for (let j = 0; j < n; j++) total += rowMass[j] as number;
  let c = 0;
  for (let j = 0; j < n; j++) {
    c += (rowMass[j] as number) / total;
    words[j] = j === n - 1 ? 1 : c;
  }
  for (let k = 0; k < n * n; k++) words[n + n * n + k] = density[k] as number;
  return { grid: n, words, meanLuminance: mean };
}

/** First index k in [0, n) whose CDF value `at(k)` exceeds `u` (the last when none does): WGSL `rtTlSearch`. */
function search(at: (k: number) => number, n: number, u: number): number {
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (at(mid) > u) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

function fraction(at: (k: number) => number, k: number, u: number): number {
  const lo = k > 0 ? at(k - 1) : 0;
  const hi = at(k);
  return hi > lo ? Math.min(Math.max((u - lo) / (hi - lo), 0), 1 - 2 ** -24) : 0.5;
}

export interface TexturedEmitterSample {
  /** Weights of vertices 1 and 2 at the sampled point. */
  w1: number;
  w2: number;
  /** Area density relative to uniform: `pdfArea = density / area`. */
  density: number;
}

/** TypeScript twin of WGSL `rtSampleTriangleLiT`'s point choice: `u0` picks the column, `u1` the row. */
export function sampleTexturedEmitter(table: TexturedEmitterTable, u0: number, u1: number): TexturedEmitterSample {
  const n = table.grid;
  const w = table.words;
  const marginal = (k: number) => w[k] as number;
  const j = search(marginal, n, u1);
  const dv = fraction(marginal, j, u1);
  const row = (k: number) => w[n + j * n + k] as number;
  const i = search(row, n, u0);
  const du = fraction(row, i, u0);
  const [w1, w2] = uniformTriangleWeights((i + du) / n, (j + dv) / n);
  return { w1, w2, density: w[n + n * n + j * n + i] as number };
}

/** The density relative to uniform at the point with weights (w1, w2): the MIS side of a BSDF-sampled hit (WGSL `rtTlHitFactor`). */
export function texturedEmitterDensity(table: TexturedEmitterTable, w1: number, w2: number): number {
  const n = table.grid;
  const [u0, u1] = uniformTriangleInverse(w1, w2);
  const i = Math.min(Math.max(Math.floor(u0 * n), 0), n - 1);
  const j = Math.min(Math.max(Math.floor(u1 * n), 0), n - 1);
  return table.words[n + n * n + j * n + i] as number;
}

/** Grid side for a triangle that covers `texels` texels of its emission texture: about one cell per texel side, 2 .. `maxGrid`. */
export function texturedEmitterGrid(texels: number, maxGrid: number): number {
  return Math.min(Math.max(2, Math.ceil(Math.sqrt(Math.max(texels, 0)))), Math.max(2, Math.floor(maxGrid)));
}

/**
 * WGSL (prefix `rtTl`): `rtSampleTriangleLiT(index, l, p, u)` (replaces `rtSampleTriangleLi` in `rtSampleLightLi`) and `rtTlHitFactor(index, bary)`.
 * Needs the scene module's textures and `rtSurface` with uvs (a textured scene copy has both), `rtSampleUniformTriangle`, `rtTriangleSolidAnglePdf`
 * and `RtLightLi` of `rtLightSampleWgsl`. No comments in the text (kernel size).
 */
export function rtTexturedEmitterWgsl(): string {
  return /* wgsl */ `
const RT_LIGHT_TEXTURED: u32 = 2u;

fn rtTlRadiance(l: RtLight, w: vec2f) -> vec3f {
    let m = rtMaterial(l.material);
    let h = RtHit(1.0, l.instance, l.triangle, true, w, l.material, l.normal, 0.0);
    let uv = rtSurface(h, RtRay(vec3f(0.0), 0.0, vec3f(0.0, 0.0, 1.0), 1.0), RT_SURF_UV).uv;
    return m.emissionColor * rtTexSample(m.emissionTexture, uv, 0.0).rgb;
}

fn rtTlSearch(base: u32, n: u32, u: f32) -> u32 {
    var lo = 0u;
    var hi = n - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (bitcast<f32>(rtSceneData[base + mid]) > u) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

fn rtTlFrac(base: u32, k: u32, u: f32) -> f32 {
    var lo = 0.0;
    if (k > 0u) {
        lo = bitcast<f32>(rtSceneData[base + k - 1u]);
    }
    let hi = bitcast<f32>(rtSceneData[base + k]);
    if (hi > lo) {
        return clamp((u - lo) / (hi - lo), 0.0, 0.99999994);
    }
    return 0.5;
}

fn rtSampleTriangleLiT(index: u32, l: RtLight, p: vec3f, u: vec2f) -> RtLightLi {
    let b = rtLightBase(index);
    if ((rtSceneTable[b + 5u].y & RT_LIGHT_TEXTURED) == 0u) {
        return rtSampleTriangleLi(l, p, u);
    }
    let r4 = rtSceneTable[b + 4u];
    let base = r4.x;
    let n = r4.y;
    var w = vec2f(0.0);
    var dens = 1.0;
    if (n > 0u) {
        let j = rtTlSearch(base, n, u.y);
        let dv = rtTlFrac(base, j, u.y);
        let rowBase = base + n + j * n;
        let i = rtTlSearch(rowBase, n, u.x);
        let du = rtTlFrac(rowBase, i, u.x);
        w = rtSampleUniformTriangle(vec2f((f32(i) + du) / f32(n), (f32(j) + dv) / f32(n)));
        dens = bitcast<f32>(rtSceneData[base + n + n * n + j * n + i]);
    } else {
        w = rtSampleUniformTriangle(u);
    }
    let point = l.position + l.edge1 * w.x + l.edge2 * w.y;
    let d = point - p;
    let dist2 = dot(d, d);
    if (!(dist2 > 0.0)) {
        return rtLightLiNone();
    }
    let distance = sqrt(dist2);
    let wi = d / distance;
    let cosLight = -dot(l.normal, wi);
    if (!l.twoSided && cosLight <= 0.0) {
        return rtLightLiNone();
    }
    let pdf = dens * rtTriangleSolidAnglePdf(l.area, distance, cosLight);
    if (!(pdf > 0.0) || pdf > 3.0e38) {
        return rtLightLiNone();
    }
    return RtLightLi(wi, distance, point, pdf, l.normal, false, rtTlRadiance(l, w), true);
}

fn rtTlHitFactor(index: u32, w: vec2f) -> f32 {
    let b = rtLightBase(index);
    if ((rtSceneTable[b + 5u].y & RT_LIGHT_TEXTURED) == 0u) {
        return 1.0;
    }
    let r4 = rtSceneTable[b + 4u];
    let n = r4.y;
    if (n == 0u) {
        return 1.0;
    }
    let b0 = 1.0 - w.x - w.y;
    var s = vec2f(b0 + w.x, 2.0 * w.x);
    if (b0 < w.x) {
        s = vec2f(2.0 * b0, b0 + w.x);
    }
    let i = min(u32(max(s.x, 0.0) * f32(n)), n - 1u);
    let j = min(u32(max(s.y, 0.0) * f32(n)), n - 1u);
    return bitcast<f32>(rtSceneData[r4.x + n + n * n + j * n + i]);
}
`;
}
