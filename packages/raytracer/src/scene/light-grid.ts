/**
 * World-space light grid (R5, `lightSelection: 'grid'`): adaptive light selection for next-event estimation at any shading point,
 * with a global fallback. The idea is ReGIR's at a high level (Boksansky, Wyman and Benty, "Rendering Many Lights with Grid-Based
 * Reservoirs", Ray Tracing Gems II ch. 23): a uniform grid over the scene, a small set of candidate lights per cell. Ours is a
 * static CPU build per scene (no per-frame reservoir resampling); the table is sampled directly, not through RIS.
 *
 * Selection at a shading point p, with G the global alias pmf (`lightSelectionWeights`, the fallback), `pg` = `pGlobal`:
 *
 *     P(i; p) = pg G[i] + (1 - pg) C(i; cell(p)),
 *     C(i; c) = Tm w_ic / sum_k w_kc   for a candidate triangle light i of cell c   (Tm = sum of G over the triangle lights),
 *             = 0                       for any other triangle light,
 *             = G[i]                    for the sun and the environment (infinite lights keep their global share),
 *     C = G                             for a cell with no candidate (no emissive triangle can reach it).
 *
 * Every light with G[i] > 0 keeps P >= pg G[i] > 0 everywhere, so the estimator stays unbiased whatever the cell tables hold;
 * the tables only move noise. `P(i; p)` is a function of the point alone, so the BSDF-hit MIS term of an emitter uses the cell of
 * the PREVIOUS shading point (`rtLightPmfAt(index, prevP)`), not the light's.
 *
 * Cell weights (a heuristic bound, any positive value is unbiased): w = power x cosBound / max(d^2, s^2), with d the distance between
 * the triangle's box and the cell's box, s the cell edge, cosBound 0 when the cell lies entirely behind a one-sided emitter's
 * plane, 1 when the cell straddles the plane, else the largest cosine from the emitter's centroid to a corner. The best `candidates` per
 * cell are kept (descending weight).
 *
 * Layout. Table: three vec4u right after the light records (`gridHeaderBase`, in vec4 units; the texture records move down by 3):
 *   v0 (nx, ny, nz, dataBase)   v1 (origin.xyz f32, 1 / cell f32)   v2 (pGlobal f32, candidates K, 0, 0)
 * Data (from `dataBase`): per cell K entries of 2 words (light index, pmf f32 = C), best first, `SCENE_NONE` after the last
 * candidate; a cell whose first index is `SCENE_NONE` is empty. Cells are x-fastest: `(z ny + y) nx + x`.
 * Twins of the WGSL are `lightPmfAt` / `sampleLightAt` below (f32 operations in the WGSL order); WGSL is `rtLightGridWgsl`.
 */
import { LIGHT_RECORD_VEC4S, SCENE_NONE } from './constants.ts';
import { bitsF32, f32Bits } from './material.ts';
import { sampleAlias, type AliasTable, type LightSample, type LightSelection, type RtLight, type RtTriangleLight } from './lights.ts';

/** vec4u the grid header takes in the table. */
export const LIGHT_GRID_HEADER_VEC4S = 3;
/** Most candidates a cell can hold (the WGSL loops are bounded by it). */
export const LIGHT_GRID_MAX_CANDIDATES = 64;
export const DEFAULT_LIGHT_GRID = { cells: 4096, candidates: 16, pGlobal: 0.5 } as const;
const BELOW_ONE = 1 - 2 ** -24;

export interface LightGridOptions {
  /** Target cell count (cubic cells over the scene box; the real count is within about 2x). Default 4096. */
  cells?: number;
  /** Candidate lights per cell, 1..64. Default 16 (8 truncated too many lamps: 1.7x the noise of alias on 256 lamps). */
  candidates?: number;
  /** Probability of taking the global table instead of the cell's, in [0, 1). Default 0.5 (0.25 left the lamps outside a cell's candidates too rarely sampled). */
  pGlobal?: number;
  /** The global fallback's weights (any `lightSelection` except `grid`). Default `pbrt`. */
  global?: Exclude<LightSelection, 'grid'>;
}

export interface LightGrid {
  dims: [number, number, number];
  /** f32 corner of the grid. */
  origin: [number, number, number];
  /** Cell edge and its f32 reciprocal (the lookup multiplies by it). */
  cell: number;
  invCell: number;
  candidates: number;
  pGlobal: number;
  /** Sum of the global pmf over the triangle lights (the mass the cell tables share). */
  triangleMass: number;
  /** `cells * 2 * candidates` words (index, pmf bits). */
  entries: Uint32Array;
  stats: { cells: number; cellsWithLights: number; meanCandidates: number; triangleLights: number };
}

export interface BoundsLike {
  min: readonly number[];
  max: readonly number[];
}

/** Builds the grid over `bounds` for the triangle lights (`lights` as the scene copy lists them; `globalPmf` per light, the alias table's `pmf`). */
export function buildLightGrid(lights: readonly RtLight[], globalPmf: ArrayLike<number>, bounds: BoundsLike, options: LightGridOptions = {}): LightGrid {
  const f = Math.fround;
  const cellsWanted = Math.max(1, Math.floor(options.cells ?? DEFAULT_LIGHT_GRID.cells));
  const K = Math.floor(options.candidates ?? DEFAULT_LIGHT_GRID.candidates);
  const pGlobal = f(options.pGlobal ?? DEFAULT_LIGHT_GRID.pGlobal);
  if (!(K >= 1 && K <= LIGHT_GRID_MAX_CANDIDATES)) throw new RangeError(`light grid: candidates ${K} must be in 1..${LIGHT_GRID_MAX_CANDIDATES}`);
  if (!(pGlobal >= 0 && pGlobal < 1)) throw new RangeError(`light grid: pGlobal ${pGlobal} must be in [0, 1)`);
  const lo = [bounds.min[0] as number, bounds.min[1] as number, bounds.min[2] as number];
  const hi = [bounds.max[0] as number, bounds.max[1] as number, bounds.max[2] as number];
  const maxExtent = Math.max(hi[0]! - lo[0]!, hi[1]! - lo[1]!, hi[2]! - lo[2]!, 1e-3);
  const pad = 1e-4 * maxExtent;
  const ext = [0, 1, 2].map((k) => Math.max(hi[k]! - lo[k]! + 2 * pad, 1e-3 * maxExtent));
  // Cell edge s with prod(max(1, ext / s)) = cellsWanted (bisection; a flat scene gets fewer, bigger cells in its thin axis).
  const count = (s: number) => ext.reduce((a, e) => a * Math.max(1, e / s), 1);
  let sLo = 1e-9 * maxExtent;
  let sHi = maxExtent;
  for (let it = 0; it < 80; it++) {
    const mid = Math.sqrt(sLo * sHi);
    if (count(mid) > cellsWanted) sLo = mid;
    else sHi = mid;
  }
  const s = f(sHi);
  const dims = ext.map((e) => Math.max(1, Math.min(1024, Math.ceil(e / s)))) as [number, number, number];
  const origin = [0, 1, 2].map((k) => f(lo[k]! - pad)) as [number, number, number];
  const invCell = f(1 / s);
  const cells = dims[0] * dims[1] * dims[2];
  const entries = new Uint32Array(cells * 2 * K).fill(SCENE_NONE);

  const tri: { index: number; light: RtTriangleLight; lo: number[]; hi: number[]; centroid: number[] }[] = [];
  let triangleMass = 0;
  lights.forEach((l, index) => {
    if (l.kind !== 'triangle') return;
    triangleMass += globalPmf[index] as number;
    if (!(l.power > 0)) return;
    const p0 = l.p0;
    const p1 = [p0[0] + l.edge1[0], p0[1] + l.edge1[1], p0[2] + l.edge1[2]];
    const p2 = [p0[0] + l.edge2[0], p0[1] + l.edge2[1], p0[2] + l.edge2[2]];
    const tlo = [0, 1, 2].map((k) => Math.min(p0[k]!, p1[k]!, p2[k]!));
    const thi = [0, 1, 2].map((k) => Math.max(p0[k]!, p1[k]!, p2[k]!));
    tri.push({ index, light: l, lo: tlo, hi: thi, centroid: [0, 1, 2].map((k) => (p0[k]! + p1[k]! + p2[k]!) / 3) });
  });

  let withLights = 0;
  let candidateTotal = 0;
  const s2 = s * s;
  const blo = [0, 0, 0];
  const bhi = [0, 0, 0];
  const top: { w: number; index: number }[] = [];
  if (triangleMass > 0 && tri.length > 0) {
    for (let cz = 0; cz < dims[2]; cz++) {
      for (let cy = 0; cy < dims[1]; cy++) {
        for (let cx = 0; cx < dims[0]; cx++) {
          blo[0] = origin[0] + cx * s; bhi[0] = blo[0] + s;
          blo[1] = origin[1] + cy * s; bhi[1] = blo[1] + s;
          blo[2] = origin[2] + cz * s; bhi[2] = blo[2] + s;
          top.length = 0;
          for (const t of tri) {
            const w = cellImportance(t.light, t.lo, t.hi, t.centroid, blo, bhi, s2);
            if (!(w > 0)) continue;
            if (top.length === K && !(w > (top[K - 1] as { w: number }).w)) continue;
            // Insertion into the descending list (ties keep the lower light index first).
            let at = top.length < K ? top.length : K - 1;
            while (at > 0 && w > (top[at - 1] as { w: number }).w) at--;
            if (top.length < K) top.push({ w, index: t.index });
            for (let m = Math.min(top.length - 1, K - 1); m > at; m--) top[m] = top[m - 1] as { w: number; index: number };
            top[at] = { w, index: t.index };
          }
          if (top.length === 0) continue;
          const c = (cz * dims[1] + cy) * dims[0] + cx;
          let sum = 0;
          for (const e of top) sum += e.w;
          top.forEach((e, k) => {
            entries[(c * K + k) * 2] = e.index;
            entries[(c * K + k) * 2 + 1] = f32Bits((triangleMass * e.w) / sum);
          });
          withLights++;
          candidateTotal += top.length;
        }
      }
    }
  }
  return { dims, origin, cell: s, invCell, candidates: K, pGlobal, triangleMass, entries, stats: { cells, cellsWithLights: withLights, meanCandidates: withLights ? candidateTotal / withLights : 0, triangleLights: tri.length } };
}

/** Importance of one triangle light for the points of a cell box (see the file header). 0 = unreachable from the cell. */
function cellImportance(l: RtTriangleLight, tlo: number[], thi: number[], centroid: number[], blo: number[], bhi: number[], s2: number): number {
  let d2 = 0;
  for (let k = 0; k < 3; k++) {
    const gap = Math.max(0, (tlo[k] as number) - (bhi[k] as number), (blo[k] as number) - (thi[k] as number));
    d2 += gap * gap;
  }
  const n = l.normal;
  let dmin = Infinity;
  let dmax = -Infinity;
  let cosMax = 0;
  for (let c = 0; c < 8; c++) {
    const vx = ((c & 1 ? bhi[0] : blo[0]) as number) - (centroid[0] as number);
    const vy = ((c & 2 ? bhi[1] : blo[1]) as number) - (centroid[1] as number);
    const vz = ((c & 4 ? bhi[2] : blo[2]) as number) - (centroid[2] as number);
    const d = n[0] * vx + n[1] * vy + n[2] * vz;
    if (d < dmin) dmin = d;
    if (d > dmax) dmax = d;
    const len = Math.hypot(vx, vy, vz);
    const cos = len > 0 ? (l.twoSided ? Math.abs(d) : d) / len : 1;
    if (cos > cosMax) cosMax = cos;
  }
  let cosBound: number;
  if (!l.twoSided && dmax <= 0) return 0;
  if (dmin <= 0 && dmax >= 0) cosBound = 1;
  else cosBound = Math.min(1, cosMax);
  return (l.power * cosBound) / Math.max(d2, s2);
}

/** The header words (3 vec4u = 12 words) the table carries; `dataBase` is where the entries start in `data`. */
export function packLightGridHeader(grid: LightGrid, dataBase: number): Uint32Array {
  const h = new Uint32Array(LIGHT_GRID_HEADER_VEC4S * 4);
  h[0] = grid.dims[0]; h[1] = grid.dims[1]; h[2] = grid.dims[2]; h[3] = dataBase;
  h[4] = f32Bits(grid.origin[0]); h[5] = f32Bits(grid.origin[1]); h[6] = f32Bits(grid.origin[2]); h[7] = f32Bits(grid.invCell);
  h[8] = f32Bits(grid.pGlobal); h[9] = grid.candidates;
  return h;
}

// ---------------------------------------------------------------------------------------------------------------
// CPU twins of the WGSL (they read the packed words of a scene copy, not the grid object)
// ---------------------------------------------------------------------------------------------------------------

/** What the twins read of a scene copy. */
export interface LightGridSource {
  table: Uint32Array;
  data: Uint32Array;
  alias: Pick<AliasTable, 'prob' | 'alias' | 'pmf'>;
}

const T = { lightCount: 6, lightBase: 7, triangleLightCount: 8, sunLight: 9, envLight: 10 } as const;

function headerWord(src: LightGridSource, i: number): number {
  return src.table[((src.table[T.lightBase] as number) + (src.table[T.lightCount] as number) * LIGHT_RECORD_VEC4S) * 4 + i] as number;
}

/** Twin of `rtGridCellBase(p)`: data word of the first entry of the cell holding `p` (outside points clamp to the border cell). */
export function gridCellBase(src: LightGridSource, p: readonly number[]): number {
  const f = Math.fround;
  const inv = bitsF32(headerWord(src, 7));
  const q = [0, 1, 2].map((k) => {
    const n = headerWord(src, k);
    const v = Math.floor(f(f((p[k] as number) - bitsF32(headerWord(src, 4 + k))) * inv));
    return Math.min(Math.max(v, 0), n - 1);
  });
  const K = headerWord(src, 9);
  return headerWord(src, 3) + ((q[2] as number) * headerWord(src, 1) + (q[1] as number)) * headerWord(src, 0) * 2 * K + (q[0] as number) * 2 * K;
}

/** Twin of `rtLightPmfAt(index, p)`: the probability `sampleLightAt` returns `index` at the point `p`. */
export function lightPmfAt(src: LightGridSource, index: number, p: readonly number[]): number {
  const f = Math.fround;
  const g = src.alias.pmf[index] as number;
  const cell = gridCellBase(src, p);
  if (src.data[cell] === SCENE_NONE) return g;
  const pg = bitsF32(headerWord(src, 8));
  const K = headerWord(src, 9);
  let e = g;
  if (index < (src.table[T.triangleLightCount] as number)) {
    e = 0;
    for (let j = 0; j < K; j++) {
      const id = src.data[cell + j * 2] as number;
      if (id === SCENE_NONE) break;
      if (id === index) {
        e = bitsF32(src.data[cell + j * 2 + 1] as number);
        break;
      }
    }
  }
  return f(f(pg * g) + f(f(1 - pg) * e));
}

/** Twin of `rtSampleLightAt(u, p)`. */
export function sampleLightAt(src: LightGridSource, u: number, p: readonly number[]): LightSample {
  const f = Math.fround;
  const n = src.alias.prob.length;
  if (n === 0) return { index: SCENE_NONE, pmf: 0, u };
  const cell = gridCellBase(src, p);
  if (src.data[cell] === SCENE_NONE) return sampleAlias(src.alias, u);
  const pg = bitsF32(headerWord(src, 8));
  const K = headerWord(src, 9);
  if (u < pg) {
    const s = sampleAlias(src.alias, Math.min(f(u / pg), BELOW_ONE));
    return { index: s.index, pmf: lightPmfAt(src, s.index, p), u: s.u };
  }
  const x = Math.min(f(f(u - pg) / f(1 - pg)), BELOW_ONE);
  let acc = 0;
  let pick = SCENE_NONE;
  let last = SCENE_NONE;
  for (let j = 0; j < K && pick === SCENE_NONE; j++) {
    const id = src.data[cell + j * 2] as number;
    if (id === SCENE_NONE) break;
    acc = f(acc + bitsF32(src.data[cell + j * 2 + 1] as number));
    last = id;
    if (x < acc) pick = id;
  }
  for (const infinite of [src.table[T.sunLight] as number, src.table[T.envLight] as number]) {
    if (pick !== SCENE_NONE || infinite === SCENE_NONE) continue;
    const g = src.alias.pmf[infinite] as number;
    if (!(g > 0)) continue;
    acc = f(acc + g);
    last = infinite;
    if (x < acc) pick = infinite;
  }
  if (pick === SCENE_NONE) pick = last;
  return { index: pick, pmf: pick === SCENE_NONE ? 0 : lightPmfAt(src, pick, p), u: x };
}

// ---------------------------------------------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------------------------------------------

/** Emitted after the light functions (`rtSceneWgsl` with `lightGrid`). Uses `rtSceneTable` / `rtSceneData`, so it goes through `rtPackSceneAccess` like the rest. */
export function rtLightGridWgsl(): string {
  return `
fn rtGridHeaderBase() -> u32 {
    return rtSceneTable[1].w + rtSceneTable[1].z * ${LIGHT_RECORD_VEC4S}u;
}

fn rtGridCellBase(p: vec3f) -> u32 {
    let hb = rtGridHeaderBase();
    let h0 = rtSceneTable[hb];
    let h1 = rtSceneTable[hb + 1u];
    let k = rtSceneTable[hb + 2u].y;
    let q = vec3u(clamp(floor((p - bitcast<vec3f>(h1.xyz)) * bitcast<f32>(h1.w)), vec3f(0.0), vec3f(h0.xyz) - vec3f(1.0)));
    return h0.w + ((q.z * h0.y + q.y) * h0.x + q.x) * 2u * k;
}

fn rtLightPmfAt(index: u32, p: vec3f) -> f32 {
    let g = rtLightPmf(index);
    let cell = rtGridCellBase(p);
    if (rtSceneData[cell] == RT_NONE) {
        return g;
    }
    let h2 = rtSceneTable[rtGridHeaderBase() + 2u];
    let pg = bitcast<f32>(h2.x);
    var e = g;
    if (index < rtSceneTable[2].x) {
        e = 0.0;
        for (var j = 0u; j < ${LIGHT_GRID_MAX_CANDIDATES}u; j++) {
            if (j >= h2.y) {
                break;
            }
            let id = rtSceneData[cell + j * 2u];
            if (id == RT_NONE) {
                break;
            }
            if (id == index) {
                e = bitcast<f32>(rtSceneData[cell + j * 2u + 1u]);
                break;
            }
        }
    }
    return pg * g + (1.0 - pg) * e;
}

fn rtSampleLightAt(u: f32, p: vec3f) -> RtLightSample {
    let n = rtSceneTable[1].z;
    if (n == 0u) {
        return RtLightSample(RT_NONE, 0.0, u);
    }
    let cell = rtGridCellBase(p);
    if (rtSceneData[cell] == RT_NONE) {
        return rtSampleLight(u);
    }
    let h2 = rtSceneTable[rtGridHeaderBase() + 2u];
    let pg = bitcast<f32>(h2.x);
    if (u < pg) {
        let s = rtSampleLight(min(u / pg, 0.99999994));
        return RtLightSample(s.index, rtLightPmfAt(s.index, p), s.u);
    }
    let x = min((u - pg) / (1.0 - pg), 0.99999994);
    var acc = 0.0;
    var pick = RT_NONE;
    var last = RT_NONE;
    for (var j = 0u; j < ${LIGHT_GRID_MAX_CANDIDATES}u; j++) {
        if (j >= h2.y) {
            break;
        }
        let id = rtSceneData[cell + j * 2u];
        if (id == RT_NONE) {
            break;
        }
        acc += bitcast<f32>(rtSceneData[cell + j * 2u + 1u]);
        last = id;
        if (x < acc) {
            pick = id;
            break;
        }
    }
    let sun = rtSceneTable[2].y;
    if (pick == RT_NONE && sun != RT_NONE && rtLightPmf(sun) > 0.0) {
        acc += rtLightPmf(sun);
        last = sun;
        if (x < acc) {
            pick = sun;
        }
    }
    let env = rtSceneTable[2].z;
    if (pick == RT_NONE && env != RT_NONE && rtLightPmf(env) > 0.0) {
        acc += rtLightPmf(env);
        last = env;
        if (x < acc) {
            pick = env;
        }
    }
    if (pick == RT_NONE) {
        pick = last;
    }
    return RtLightSample(pick, rtLightPmfAt(pick, p), x);
}
`;
}
