/**
 * Light tree (P2.35, `lightSelection: 'tree'`): a BVH over the emissive triangles with per-node bounds, power and an orientation cone,
 * walked per shading point with importance = power x cos-bound / max(d^2, r^2) (Conty Estevez and Kulla 2018, "Importance Sampling of
 * Many Lights with Adaptive Tree Splitting"). The design, the importance bound and the SAH-like build follow pbrt-v4's `BVHLightSampler`
 * (BSD-2, Matt Pharr, Wenzel Jakob, Greg Humphreys; THIRD_PARTY.md); departures are listed in DIVERGES.md V510-V514.
 *
 * Selection is pbrt's: the powered infinite lights (sun, environment) and "the tree" are `slots` equal choices; a triangle's probability is
 * `1/slots` times the product of the child probabilities along its path. The PMF a BSDF-sampled hit needs is recomputed by walking the
 * path to the light (`trail`: one bit per level, kept per light), so the same shading point gives the same number from both strategies.
 *
 * Everything here is plain CPU code and the TypeScript twin of the WGSL in `rtLightTreeWgsl` (the tree section of the scene copy:
 * constants.ts `LIGHT_TREE`). The twin works on the f32-rounded node data the GPU reads, in doubles.
 */
import { LIGHT_RECORD_VEC4S, LIGHT_TREE, SCENE_NONE } from './constants.ts';
import { bitsF32, f32Bits } from './material.ts';
import type { RtLight, RtTriangleLight, Vec3Tuple } from './lights.ts';

/** One node. A leaf has `child0 === SCENE_NONE` and names its light; bounds, cone and power are those of everything below it. */
export interface LightTreeNode {
  min: Vec3Tuple;
  max: Vec3Tuple;
  /** Orientation cone: axis (unit) and cos of the half angle (1 = a single direction). The emission spread is always pi/2 (diffuse). */
  axis: Vec3Tuple;
  cosThetaO: number;
  twoSided: boolean;
  /** Luminance-weighted power below this node. */
  phi: number;
  child0: number;
  child1: number;
  /** Leaf: light index. Interior: SCENE_NONE. */
  light: number;
}

export interface LightTree {
  nodes: LightTreeNode[];
  /** Per triangle light (index = light index): the child taken at each depth, bit d = depth d (0 = child 0). Lights with no power get 0 and are never reached. */
  trails: Uint32Array;
  triangleLightCount: number;
  /** Light indices of the powered infinite lights (sun, environment) in index order. */
  infinite: number[];
  /** `infinite.length + 1` when the tree has nodes, else 0. */
  slots: number;
  depth: number;
}

const f32 = Math.fround;
const sub = (a: readonly number[], b: readonly number[]): Vec3Tuple => [(a[0] as number) - (b[0] as number), (a[1] as number) - (b[1] as number), (a[2] as number) - (b[2] as number)];
const dot = (a: readonly number[], b: readonly number[]): number => (a[0] as number) * (b[0] as number) + (a[1] as number) * (b[1] as number) + (a[2] as number) * (b[2] as number);
const cross = (a: readonly number[], b: readonly number[]): Vec3Tuple => [
  (a[1] as number) * (b[2] as number) - (a[2] as number) * (b[1] as number),
  (a[2] as number) * (b[0] as number) - (a[0] as number) * (b[2] as number),
  (a[0] as number) * (b[1] as number) - (a[1] as number) * (b[0] as number),
];
const safeSqrt = (x: number): number => Math.sqrt(Math.max(x, 0));

// ---------------------------------------------------------------------------------------------------------------
// Orientation cones (pbrt `DirectionCone`) and the build-time bound
// ---------------------------------------------------------------------------------------------------------------

interface Bound {
  min: Vec3Tuple;
  max: Vec3Tuple;
  axis: Vec3Tuple;
  cosO: number;
  twoSided: boolean;
  phi: number;
}

function coneUnion(aw: Vec3Tuple, aCos: number, bw: Vec3Tuple, bCos: number): { w: Vec3Tuple; cos: number } {
  const thetaA = Math.acos(Math.min(Math.max(aCos, -1), 1));
  const thetaB = Math.acos(Math.min(Math.max(bCos, -1), 1));
  const thetaD = Math.acos(Math.min(Math.max(dot(aw, bw), -1), 1));
  if (Math.min(thetaD + thetaB, Math.PI) <= thetaA) return { w: aw, cos: aCos };
  if (Math.min(thetaD + thetaA, Math.PI) <= thetaB) return { w: bw, cos: bCos };
  const thetaO = (thetaA + thetaD + thetaB) / 2;
  if (thetaO >= Math.PI) return { w: aw, cos: -1 };
  const thetaR = thetaO - thetaA;
  const wr = cross(aw, bw);
  const len = Math.hypot(wr[0], wr[1], wr[2]);
  if (!(len > 0)) return { w: aw, cos: -1 };
  const k: Vec3Tuple = [wr[0] / len, wr[1] / len, wr[2] / len];
  // Rodrigues: rotate aw about k by thetaR.
  const c = Math.cos(thetaR);
  const s = Math.sin(thetaR);
  const kxv = cross(k, aw);
  const kdv = dot(k, aw);
  const w: Vec3Tuple = [aw[0] * c + kxv[0] * s + k[0] * kdv * (1 - c), aw[1] * c + kxv[1] * s + k[1] * kdv * (1 - c), aw[2] * c + kxv[2] * s + k[2] * kdv * (1 - c)];
  const wl = Math.hypot(w[0], w[1], w[2]);
  return { w: [w[0] / wl, w[1] / wl, w[2] / wl], cos: Math.cos(thetaO) };
}

function unionBound(a: Bound, b: Bound): Bound {
  if (!(a.phi > 0)) return b;
  if (!(b.phi > 0)) return a;
  const cone = coneUnion(a.axis, a.cosO, b.axis, b.cosO);
  return {
    min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])],
    max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])],
    axis: cone.w,
    cosO: cone.cos,
    twoSided: a.twoSided || b.twoSided,
    phi: a.phi + b.phi,
  };
}

const EMPTY_BOUND: Bound = { min: [0, 0, 0], max: [0, 0, 0], axis: [0, 0, 1], cosO: 1, twoSided: false, phi: 0 };

function surfaceArea(b: Bound): number {
  const d = sub(b.max, b.min);
  return 2 * (d[0] * d[1] + d[0] * d[2] + d[1] * d[2]);
}

/** pbrt's split cost: power x orientation measure M_omega x aspect factor Kr x surface area (theta_e = pi/2 for a diffuse emitter). */
function evaluateCost(b: Bound, whole: Bound, dim: number): number {
  if (!(b.phi > 0)) return 0;
  const thetaO = Math.acos(Math.min(Math.max(b.cosO, -1), 1));
  const thetaE = Math.PI / 2;
  const thetaW = Math.min(thetaO + thetaE, Math.PI);
  const sinO = safeSqrt(1 - b.cosO * b.cosO);
  const mOmega = 2 * Math.PI * (1 - b.cosO) + (Math.PI / 2) * (2 * thetaW * sinO - Math.cos(thetaO - 2 * thetaW) - 2 * thetaO * sinO + b.cosO);
  const wd = sub(whole.max, whole.min);
  const kr = Math.max(wd[0], wd[1], wd[2]) / (wd[dim] as number);
  return b.phi * mOmega * kr * surfaceArea(b);
}

function leafBound(light: RtTriangleLight): Bound {
  const p0 = light.p0;
  const p1: Vec3Tuple = [p0[0] + light.edge1[0], p0[1] + light.edge1[1], p0[2] + light.edge1[2]];
  const p2: Vec3Tuple = [p0[0] + light.edge2[0], p0[1] + light.edge2[1], p0[2] + light.edge2[2]];
  return {
    min: [Math.min(p0[0], p1[0], p2[0]), Math.min(p0[1], p1[1], p2[1]), Math.min(p0[2], p1[2], p2[2])],
    max: [Math.max(p0[0], p1[0], p2[0]), Math.max(p0[1], p1[1], p2[1]), Math.max(p0[2], p1[2], p2[2])],
    axis: light.normal,
    cosO: 1,
    twoSided: light.twoSided,
    phi: light.power,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------------------------------------------

const BUCKETS = 12;

interface BuildItem {
  light: number;
  bound: Bound;
  centroid: Vec3Tuple;
}

/**
 * Builds the tree over the emissive triangles of `lights` that have power (the others get probability 0, as in every selection strategy).
 * Bucketed SAH-like split as in pbrt-v4 (12 buckets per axis, cost = power x orientation measure x aspect x area); a degenerate split or a
 * path that would pass `LIGHT_TREE.MAX_DEPTH` falls back to a median split, so a bit trail always fits 32 bits.
 */
export function buildLightTree(lights: readonly RtLight[]): LightTree {
  const triangleLightCount = lights.reduce((n, l) => n + (l.kind === 'triangle' ? 1 : 0), 0);
  const items: BuildItem[] = [];
  lights.forEach((l, i) => {
    if (l.kind !== 'triangle' || !(l.power > 0)) return;
    const bound = leafBound(l);
    items.push({ light: i, bound, centroid: [(bound.min[0] + bound.max[0]) / 2, (bound.min[1] + bound.max[1]) / 2, (bound.min[2] + bound.max[2]) / 2] });
  });
  const infinite: number[] = [];
  lights.forEach((l, i) => {
    if (l.kind !== 'triangle' && l.power > 0) infinite.push(i);
  });
  const nodes: LightTreeNode[] = [];
  const trails = new Uint32Array(triangleLightCount);
  let maxDepth = 0;

  const makeNode = (b: Bound, child0: number, child1: number, light: number): number => {
    nodes.push({ min: b.min, max: b.max, axis: b.axis, cosThetaO: b.cosO, twoSided: b.twoSided, phi: b.phi, child0, child1, light });
    return nodes.length - 1;
  };

  const boundOf = (list: BuildItem[]): Bound => list.reduce((acc, it) => unionBound(acc, it.bound), EMPTY_BOUND);

  const build = (list: BuildItem[], depth: number, trail: number): number => {
    maxDepth = Math.max(maxDepth, depth);
    const whole = boundOf(list);
    if (list.length === 1) {
      const item = list[0] as BuildItem;
      trails[item.light] = trail >>> 0;
      return makeNode(whole, SCENE_NONE, SCENE_NONE, item.light);
    }
    let left: BuildItem[] | null = null;
    let right: BuildItem[] | null = null;
    const needBalanced = depth + Math.ceil(Math.log2(list.length)) >= LIGHT_TREE.MAX_DEPTH;
    if (!needBalanced) {
      let cmin = [Infinity, Infinity, Infinity];
      let cmax = [-Infinity, -Infinity, -Infinity];
      for (const it of list) for (let k = 0; k < 3; k++) {
        cmin[k] = Math.min(cmin[k] as number, it.centroid[k] as number);
        cmax[k] = Math.max(cmax[k] as number, it.centroid[k] as number);
      }
      let best = Infinity;
      let bestDim = -1;
      let bestSplit = -1;
      for (let dim = 0; dim < 3; dim++) {
        const lo = cmin[dim] as number;
        const ext = (cmax[dim] as number) - lo;
        const wd = (whole.max[dim] as number) - (whole.min[dim] as number);
        if (!(ext > 0) || !(wd > 0)) continue;
        const buckets: Bound[] = Array.from({ length: BUCKETS }, () => EMPTY_BOUND);
        const counts = new Array<number>(BUCKETS).fill(0);
        for (const it of list) {
          const b = Math.min(Math.floor(((it.centroid[dim] as number) - lo) / ext * BUCKETS), BUCKETS - 1);
          buckets[b] = unionBound(buckets[b] as Bound, it.bound);
          counts[b] = (counts[b] as number) + 1;
        }
        const prefix: Bound[] = [];
        const suffix: Bound[] = new Array(BUCKETS);
        let acc = EMPTY_BOUND;
        for (let i = 0; i < BUCKETS; i++) {
          acc = unionBound(acc, buckets[i] as Bound);
          prefix.push(acc);
        }
        acc = EMPTY_BOUND;
        for (let i = BUCKETS - 1; i >= 0; i--) {
          acc = unionBound(acc, buckets[i] as Bound);
          suffix[i] = acc;
        }
        let nBelow = 0;
        for (let i = 0; i < BUCKETS - 1; i++) {
          nBelow += counts[i] as number;
          if (nBelow === 0 || nBelow === list.length) continue;
          const cost = evaluateCost(prefix[i] as Bound, whole, dim) + evaluateCost(suffix[i + 1] as Bound, whole, dim);
          if (cost < best) {
            best = cost;
            bestDim = dim;
            bestSplit = i;
          }
        }
      }
      if (bestDim >= 0) {
        const lo = cmin[bestDim] as number;
        const ext = (cmax[bestDim] as number) - lo;
        left = [];
        right = [];
        for (const it of list) {
          const b = Math.min(Math.floor(((it.centroid[bestDim] as number) - lo) / ext * BUCKETS), BUCKETS - 1);
          (b <= bestSplit ? left : right).push(it);
        }
        if (left.length === 0 || right.length === 0) left = right = null;
      }
    }
    if (!left || !right) {
      // Median split along the widest centroid axis (also the escape for coincident centroids and the depth cap).
      let axis = 0;
      let widest = -1;
      for (let k = 0; k < 3; k++) {
        let lo = Infinity;
        let hi = -Infinity;
        for (const it of list) {
          lo = Math.min(lo, it.centroid[k] as number);
          hi = Math.max(hi, it.centroid[k] as number);
        }
        if (hi - lo > widest) {
          widest = hi - lo;
          axis = k;
        }
      }
      const sorted = [...list].sort((a, b) => (a.centroid[axis] as number) - (b.centroid[axis] as number) || a.light - b.light);
      const mid = sorted.length >> 1;
      left = sorted.slice(0, mid);
      right = sorted.slice(mid);
    }
    const self = makeNode(whole, 0, 0, SCENE_NONE);
    const c0 = build(left, depth + 1, trail);
    const c1 = build(right, depth + 1, (trail | (1 << depth)) >>> 0);
    const node = nodes[self] as LightTreeNode;
    node.child0 = c0;
    node.child1 = c1;
    return self;
  };

  if (items.length > 0) build(items, 0, 0);
  // Round the stored fields the way the table does, so the twin reads exactly what the GPU reads.
  const rounded = nodes.map((n): LightTreeNode => {
    return {
      min: [f32(n.min[0]), f32(n.min[1]), f32(n.min[2])],
      max: [f32(n.max[0]), f32(n.max[1]), f32(n.max[2])],
      axis: [f32(n.axis[0]), f32(n.axis[1]), f32(n.axis[2])],
      cosThetaO: f32(n.cosThetaO),
      twoSided: n.twoSided,
      phi: f32(n.phi),
      child0: n.child0,
      child1: n.child1,
      light: n.light,
    };
  });
  return { nodes: rounded, trails, triangleLightCount, infinite, slots: rounded.length > 0 ? infinite.length + 1 : 0, depth: maxDepth };
}

// ---------------------------------------------------------------------------------------------------------------
// Table section
// ---------------------------------------------------------------------------------------------------------------

/** vec4u the section takes: meta, nodes, trails. */
export function lightTreeVec4s(tree: LightTree): number {
  return LIGHT_TREE.META_VEC4S + tree.nodes.length * LIGHT_TREE.NODE_VEC4S + Math.ceil(tree.triangleLightCount / 4);
}

/** Writes the section at vec4 `base` of `table` (absolute indices inside the meta vec4). */
export function packLightTree(tree: LightTree, table: Uint32Array, base: number): void {
  const nodeBase = base + LIGHT_TREE.META_VEC4S;
  const trailBase = nodeBase + tree.nodes.length * LIGHT_TREE.NODE_VEC4S;
  const w = base * 4;
  table[w] = nodeBase;
  table[w + 1] = trailBase;
  table[w + 2] = tree.slots;
  table[w + 3] = tree.nodes.length;
  table[w + 4] = tree.infinite[0] ?? SCENE_NONE;
  table[w + 5] = tree.infinite[1] ?? SCENE_NONE;
  tree.nodes.forEach((n, i) => {
    const o = (nodeBase + i * LIGHT_TREE.NODE_VEC4S) * 4;
    table[o] = f32Bits(n.min[0]);
    table[o + 1] = f32Bits(n.min[1]);
    table[o + 2] = f32Bits(n.min[2]);
    table[o + 3] = f32Bits(n.phi);
    table[o + 4] = f32Bits(n.max[0]);
    table[o + 5] = f32Bits(n.max[1]);
    table[o + 6] = f32Bits(n.max[2]);
    table[o + 7] = f32Bits(n.cosThetaO);
    table[o + 8] = f32Bits(n.axis[0]);
    table[o + 9] = f32Bits(n.axis[1]);
    table[o + 10] = f32Bits(n.axis[2]);
    table[o + 11] = n.twoSided ? 1 : 0;
    table[o + 12] = n.child0;
    table[o + 13] = n.child1;
    table[o + 14] = n.light;
    table[o + 15] = 0;
  });
  table.set(tree.trails, trailBase * 4);
}

/** Reads the section back (what the GPU sees). `base` is the vec4 index of its meta. */
export function unpackLightTree(table: ArrayLike<number>, base: number, triangleLightCount: number): LightTree {
  const w = base * 4;
  const u = (i: number) => (table[i] as number) >>> 0;
  const nodeBase = u(w);
  const trailBase = u(w + 1);
  const slots = u(w + 2);
  const count = u(w + 3);
  const infinite = [u(w + 4), u(w + 5)].filter((x) => x !== SCENE_NONE);
  const nodes: LightTreeNode[] = [];
  for (let i = 0; i < count; i++) {
    const o = (nodeBase + i * LIGHT_TREE.NODE_VEC4S) * 4;
    const f = (k: number) => bitsF32(u(o + k));
    nodes.push({ min: [f(0), f(1), f(2)], phi: f(3), max: [f(4), f(5), f(6)], cosThetaO: f(7), axis: [f(8), f(9), f(10)], twoSided: (u(o + 11) & 1) !== 0, child0: u(o + 12), child1: u(o + 13), light: u(o + 14) });
  }
  const trails = new Uint32Array(triangleLightCount);
  for (let i = 0; i < triangleLightCount; i++) trails[i] = u(trailBase * 4 + i);
  return { nodes, trails, triangleLightCount, infinite, slots, depth: 0 };
}

/** Where the section starts in the table. */
export function lightTreeBase(lightBase: number, lightCount: number): number {
  return lightBase + lightCount * LIGHT_RECORD_VEC4S;
}

// ---------------------------------------------------------------------------------------------------------------
// TypeScript twin of the WGSL walk
// ---------------------------------------------------------------------------------------------------------------

const cosSub = (sinA: number, cosA: number, sinB: number, cosB: number): number => (cosA > cosB ? 1 : cosA * cosB + sinA * sinB);
const sinSub = (sinA: number, cosA: number, sinB: number, cosB: number): number => (cosA > cosB ? 0 : sinA * cosB - cosA * sinB);

/**
 * Importance of a node at point `p` (pbrt-v4 `LightBounds::Importance` without the receiver cosine: V511): `phi cos(theta') / max(d^2, r^2)`
 * where theta' is the angle between the node's cone (widened by the angle the bounds subtend) and the direction to `p`, 0 when no emitter below can face `p`.
 */
export function lightTreeImportance(n: LightTreeNode, p: readonly number[]): number {
  const pc: Vec3Tuple = [(n.min[0] + n.max[0]) / 2, (n.min[1] + n.max[1]) / 2, (n.min[2] + n.max[2]) / 2];
  const diag = sub(n.max, n.min);
  const r2 = 0.25 * dot(diag, diag);
  const toP = sub(p, pc);
  const dist2 = dot(toP, toP);
  const d2 = Math.max(dist2, r2);
  const inv = 1 / Math.sqrt(Math.max(dist2, 1e-30));
  const wi: Vec3Tuple = [toP[0] * inv, toP[1] * inv, toP[2] * inv];
  let cosW = dot(n.axis, wi);
  if (n.twoSided) cosW = Math.abs(cosW);
  const sinW = safeSqrt(1 - cosW * cosW);
  const cosB = dist2 >= r2 ? safeSqrt(1 - r2 / dist2) : -1;
  const sinB = safeSqrt(1 - cosB * cosB);
  const sinO = safeSqrt(1 - n.cosThetaO * n.cosThetaO);
  const cosX = cosSub(sinW, cosW, sinO, n.cosThetaO);
  const sinX = sinSub(sinW, cosW, sinO, n.cosThetaO);
  const cosP = cosSub(sinX, cosX, sinB, cosB);
  if (cosP <= 0) return 0;
  return Math.max((n.phi * cosP) / d2, 0);
}

export interface LightTreePick {
  /** Light index, `SCENE_NONE` when nothing can be chosen. */
  index: number;
  pmf: number;
}

/** Twin of `rtSampleLightTree` for the tree part (the infinite lights are picked by the caller, see `lightTreeSelect`). Returns the pmf WITHOUT the 1/slots factor. */
export function sampleLightTree(tree: LightTree, u: number, p: readonly number[]): LightTreePick {
  let node = 0;
  let pmf = 1;
  let x = u;
  for (let s = 0; s < 32; s++) {
    const n = tree.nodes[node] as LightTreeNode;
    if (n.child0 === SCENE_NONE) {
      if (node === 0 && !(lightTreeImportance(n, p) > 0)) return { index: SCENE_NONE, pmf: 0 };
      return { index: n.light, pmf };
    }
    const i0 = lightTreeImportance(tree.nodes[n.child0] as LightTreeNode, p);
    const i1 = lightTreeImportance(tree.nodes[n.child1] as LightTreeNode, p);
    const total = i0 + i1;
    if (!(total > 0)) return { index: SCENE_NONE, pmf: 0 };
    const p0 = i0 / total;
    if (x < p0) {
      node = n.child0;
      pmf *= p0;
      x = Math.min(x / p0, 1 - 2 ** -24);
    } else {
      node = n.child1;
      pmf *= i1 / total;
      x = Math.min((x - p0) / (1 - p0), 1 - 2 ** -24);
    }
  }
  return { index: SCENE_NONE, pmf: 0 };
}

/** Twin of `rtLightPmfTree` for a triangle light: probability that `sampleLightTree` returns `index` at `p`, by re-walking its bit trail (no 1/slots factor). */
export function lightTreePmf(tree: LightTree, index: number, p: readonly number[]): number {
  if (tree.nodes.length === 0 || index >= tree.triangleLightCount) return 0;
  const trail = tree.trails[index] as number;
  let node = 0;
  let pmf = 1;
  for (let s = 0; s < 32; s++) {
    const n = tree.nodes[node] as LightTreeNode;
    if (n.child0 === SCENE_NONE) {
      if (n.light !== index) return 0;
      if (node === 0 && !(lightTreeImportance(n, p) > 0)) return 0;
      return pmf;
    }
    const i0 = lightTreeImportance(tree.nodes[n.child0] as LightTreeNode, p);
    const i1 = lightTreeImportance(tree.nodes[n.child1] as LightTreeNode, p);
    const total = i0 + i1;
    if (!(total > 0)) return 0;
    if (((trail >>> s) & 1) === 0) {
      node = n.child0;
      pmf *= i0 / total;
    } else {
      node = n.child1;
      pmf *= i1 / total;
    }
  }
  return pmf;
}

/**
 * The whole selection at point `p`: `slots` equal choices (each powered infinite light, then the tree). `infinitePmf` is the stored pmf of an infinite light
 * (the alias table of the `pbrt` rule: exactly 1/slots). Twin of `rtSampleLightTree`; `index` is `SCENE_NONE` for no pick.
 */
export function lightTreeSelect(tree: LightTree, u: number, p: readonly number[]): LightTreePick {
  if (tree.slots === 0) return { index: SCENE_NONE, pmf: 0 };
  const x = Math.fround(u * tree.slots);
  const k = Math.min(Math.floor(x), tree.slots - 1);
  const frac = Math.min(Math.fround(x - k), 1 - 2 ** -24);
  if (k < tree.infinite.length) return { index: tree.infinite[k] as number, pmf: 1 / tree.slots };
  const pick = sampleLightTree(tree, frac, p);
  return { index: pick.index, pmf: pick.pmf / tree.slots };
}

/** Selection probability of triangle light `index` at `p` under the tree (1/slots x the tree's). */
export function lightTreeSelectionPmf(tree: LightTree, index: number, p: readonly number[]): number {
  if (tree.slots === 0) return 0;
  return lightTreePmf(tree, index, p) / tree.slots;
}

// ---------------------------------------------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------------------------------------------

/**
 * WGSL of the tree walk (prefix `rt`): `rtSampleLightTree(u, p) -> RtLightSample` and `rtLightPmfTree(index, p) -> f32`. Emitted only with `lightTree: true`;
 * a scene copy without a tree section reads garbage (the kernel and the copy are checked in `setScene`). With no triangle power the tree is empty
 * (`nodeCount` 0) and both fall back to the alias table, which is the `pbrt` rule there. Loops have a literal bound (D3D12 Tint trap) and the build keeps
 * depth under 31, so the bound is never what ends a walk.
 */
export function rtLightTreeWgsl(): string {
  return /* wgsl */ `
fn rtTreeMeta() -> vec4u {
    return rtSceneTable[rtSceneTable[1].w + rtSceneTable[1].z * ${LIGHT_RECORD_VEC4S}u];
}

fn rtTreeCosSub(sinA: f32, cosA: f32, sinB: f32, cosB: f32) -> f32 {
    if (cosA > cosB) {
        return 1.0;
    }
    return cosA * cosB + sinA * sinB;
}

fn rtTreeSinSub(sinA: f32, cosA: f32, sinB: f32, cosB: f32) -> f32 {
    if (cosA > cosB) {
        return 0.0;
    }
    return sinA * cosB - cosA * sinB;
}

fn rtTreeImportance(b: u32, p: vec3f) -> f32 {
    let v0 = rtSceneTable[b];
    let v1 = rtSceneTable[b + 1u];
    let v2 = rtSceneTable[b + 2u];
    let bmin = bitcast<vec3f>(v0.xyz);
    let bmax = bitcast<vec3f>(v1.xyz);
    let phi = bitcast<f32>(v0.w);
    let cosO = bitcast<f32>(v1.w);
    let axis = bitcast<vec3f>(v2.xyz);
    let pc = 0.5 * (bmin + bmax);
    let diag = bmax - bmin;
    let r2 = 0.25 * dot(diag, diag);
    let toP = p - pc;
    let dist2 = dot(toP, toP);
    let d2 = max(dist2, r2);
    let wi = toP * inverseSqrt(max(dist2, 1.0e-30));
    var cosW = dot(axis, wi);
    if ((v2.w & 1u) != 0u) {
        cosW = abs(cosW);
    }
    let sinW = sqrt(max(1.0 - cosW * cosW, 0.0));
    var cosB = -1.0;
    if (dist2 >= r2) {
        cosB = sqrt(max(1.0 - r2 / dist2, 0.0));
    }
    let sinB = sqrt(max(1.0 - cosB * cosB, 0.0));
    let sinO = sqrt(max(1.0 - cosO * cosO, 0.0));
    let cosX = rtTreeCosSub(sinW, cosW, sinO, cosO);
    let sinX = rtTreeSinSub(sinW, cosW, sinO, cosO);
    let cosP = rtTreeCosSub(sinX, cosX, sinB, cosB);
    if (cosP <= 0.0) {
        return 0.0;
    }
    return max(phi * cosP / d2, 0.0);
}

fn rtSampleLightTree(u: f32, p: vec3f) -> RtLightSample {
    let m0 = rtTreeMeta();
    if (m0.w == 0u) {
        return rtSampleLight(u);
    }
    let slots = m0.z;
    let x = u * f32(slots);
    let k = min(u32(x), slots - 1u);
    var xi = min(x - f32(k), 0.99999994);
    if (k < slots - 1u) {
        let m1 = rtSceneTable[rtSceneTable[1].w + rtSceneTable[1].z * ${LIGHT_RECORD_VEC4S}u + 1u];
        let pick = select(m1.y, m1.x, k == 0u);
        return RtLightSample(pick, rtLightPmf(pick), xi);
    }
    var ni = 0u;
    var pmf = 1.0 / f32(slots);
    for (var s = 0u; s < 32u; s++) {
        let nb = m0.x + ni * ${LIGHT_TREE.NODE_VEC4S}u;
        let v3 = rtSceneTable[nb + 3u];
        if (v3.x == RT_NONE) {
            if (ni == 0u && !(rtTreeImportance(nb, p) > 0.0)) {
                return RtLightSample(RT_NONE, 0.0, xi);
            }
            return RtLightSample(v3.z, pmf, xi);
        }
        let i0 = rtTreeImportance(m0.x + v3.x * ${LIGHT_TREE.NODE_VEC4S}u, p);
        let i1 = rtTreeImportance(m0.x + v3.y * ${LIGHT_TREE.NODE_VEC4S}u, p);
        let tot = i0 + i1;
        if (!(tot > 0.0)) {
            return RtLightSample(RT_NONE, 0.0, xi);
        }
        let p0 = i0 / tot;
        if (xi < p0) {
            ni = v3.x;
            pmf = pmf * p0;
            xi = min(xi / p0, 0.99999994);
        } else {
            ni = v3.y;
            pmf = pmf * (i1 / tot);
            xi = min((xi - p0) / (1.0 - p0), 0.99999994);
        }
    }
    return RtLightSample(RT_NONE, 0.0, xi);
}

fn rtLightPmfTree(index: u32, p: vec3f) -> f32 {
    let m0 = rtTreeMeta();
    if (m0.w == 0u || index >= rtSceneTable[2].x) {
        return rtLightPmf(index);
    }
    if (!(rtLightPmf(index) > 0.0)) {
        return 0.0;
    }
    let trail = rtSceneTable[m0.y + (index >> 2u)][index & 3u];
    var ni = 0u;
    var pmf = 1.0 / f32(m0.z);
    for (var s = 0u; s < 32u; s++) {
        let nb = m0.x + ni * ${LIGHT_TREE.NODE_VEC4S}u;
        let v3 = rtSceneTable[nb + 3u];
        if (v3.x == RT_NONE) {
            if (ni == 0u && !(rtTreeImportance(nb, p) > 0.0)) {
                return 0.0;
            }
            return pmf;
        }
        let i0 = rtTreeImportance(m0.x + v3.x * ${LIGHT_TREE.NODE_VEC4S}u, p);
        let i1 = rtTreeImportance(m0.x + v3.y * ${LIGHT_TREE.NODE_VEC4S}u, p);
        let tot = i0 + i1;
        if (!(tot > 0.0)) {
            return 0.0;
        }
        if (((trail >> s) & 1u) == 0u) {
            ni = v3.x;
            pmf = pmf * (i0 / tot);
        } else {
            ni = v3.y;
            pmf = pmf * (i1 / tot);
        }
    }
    return pmf;
}
`;
}
