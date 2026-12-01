/**
 * CPU validation of a bvh trace scene BEFORE it is uploaded (P1.13, issue #50): a tree the walk cannot finish (a child index out of
 * range, a cycle, a leaf range past the triangle buffer, a NaN plane) hangs or corrupts a GPU dispatch, and on macOS a hung dispatch can
 * take the window server down with it (ThreeRT). bvh's own walk loops are literal-bounded since 0.1.1, which turns a hang into a wrong
 * image after a long stall; this finds the bad record on the CPU first, at the cost of one linear pass over the node and triangle
 * buffers (`rtValidateTraceScene`; opt-in, never run by default).
 *
 * What it checks, per node format (`f32`, `quantized`, `bvh4`, `cwbvh8`; the layouts are bvh 0.1.1's `gpu-layout.d.ts` and
 * `wide-nodes.d.ts`, repeated below because the package index does not export the wide ones):
 * - the top level: header counts against the buffer size, every instance record reachable from the root exactly once, child
 *   references in range, instance transforms finite and invertible (merged records: identity), each record's mesh root and triangle
 *   offset naming one mesh of the scene;
 * - every mesh tree (including merged groups): the nodes form one tree from node 0 (each reached once, none left over), child
 *   indices in range, leaf triangle ranges inside the mesh's triangles and every triangle in exactly one leaf, bounds finite and
 *   ordered, frames / exponents finite, depth against the walk's stack (`TRACE_STACK_SIZE`, binary formats);
 * - triangles: corners finite (records) or vertex indices inside the mesh's vertices and positions finite (indexed leaves).
 *
 * It does NOT check that a box contains its children (bvh's `checkGpuLayout` does, against the source mesh) and it only sees CPU
 * data: a scene built by the GPU builders (`SceneTrees`) is never on the CPU. Plain typed-array loops; it handles the Sponza-size
 * scenes in well under a second (see TASKS P1.13 for the measured cost).
 */
import { INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_BYTES, TRACE_STACK_SIZE } from '@pmndrs/bvh';
import type { TraceSceneData } from '@pmndrs/bvh';

/** `f32` child index of a child that does not exist (a single-primitive tree's right child). */
const EMPTY_CHILD = 0xffffffff;
const MAX_LEAF = 8;
const REF_COUNT_SHIFT = 28;
const REF_INDEX_MASK = 0x0fffffff;
const INSTANCE_FLAG_MERGED = 8;
const INSTANCE_WORDS = 16;
const NODE_WORDS_F32 = 16;
/** Slot sizes in 32-bit words: bvh `GPU_LAYOUT_NODE_BYTES`, `GPU_LAYOUT_QUANTIZED_NODE_BYTES`, `BVH4_NODE_BYTES`, `CWBVH_NODE_BYTES`. */
const NODE_SLOT_WORDS = { f32: 16, quantized: 8, bvh4: 16, cwbvh8: 20 } as const;
type NodeFormatName = keyof typeof NODE_SLOT_WORDS;

export type RtTraceProblemCode =
  | 'buffer-size'
  | 'format'
  | 'top-header'
  | 'top-node-child'
  | 'top-node-revisited'
  | 'top-node-unreachable'
  | 'top-record-unreachable'
  | 'top-stack-depth'
  | 'instance-transform'
  | 'instance-mesh'
  | 'mesh-region'
  | 'mesh-frame'
  | 'node-child-index'
  | 'node-revisited'
  | 'node-unreachable'
  | 'node-box'
  | 'node-encoding'
  | 'leaf-range'
  | 'leaf-count'
  | 'triangle-uncovered'
  | 'triangle-shared'
  | 'triangle-corner'
  | 'triangle-vertex-index'
  | 'position-nonfinite'
  | 'mesh-stack-depth';

/** One bad record: what is wrong and where, in words an error message can carry. */
export interface RtTraceProblem {
  readonly code: RtTraceProblemCode;
  /** `'top level'`, `'mesh 3'`, `'merged group 0'`, `'scene'`. */
  readonly scope: string;
  /** The record kind and its index in the scope (node / leaf slot / triangle / instance record), when there is one. */
  readonly record?: { readonly kind: 'node' | 'triangle' | 'instance' | 'vertex' | 'header'; readonly index: number };
  readonly message: string;
}

export interface RtTraceValidationStats {
  readonly nodeFormat: string;
  readonly meshes: number;
  readonly nodes: number;
  readonly triangles: number;
  readonly instances: number;
  readonly topLevelNodes: number;
  /** Deepest mesh tree walked (nodes on the longest path). */
  readonly maxMeshDepth: number;
  readonly topLevelDepth: number;
  readonly milliseconds: number;
}

export interface RtTraceValidation {
  readonly ok: boolean;
  /** At most `maxProblems`; the first is the first one found (top level, then each mesh in order). */
  readonly problems: readonly RtTraceProblem[];
  /** True when the scan stopped at `maxProblems`: there may be more. */
  readonly truncated: boolean;
  readonly stats: RtTraceValidationStats;
}

export interface RtTraceValidateOptions {
  /** Stop after this many problems. Default 16 (one broken tree usually breaks thousands of records). */
  maxProblems?: number;
}

/** Thrown by `rtAssertTraceScene`; the message names the first bad record, `problems` has the rest. */
export class RtTraceValidationError extends Error {
  readonly problems: readonly RtTraceProblem[];
  readonly truncated: boolean;
  constructor(result: RtTraceValidation) {
    const first = result.problems[0]!;
    const more = result.problems.length - 1;
    super(`invalid trace scene: ${first.scope}: ${first.message}${more > 0 ? ` (and ${more}${result.truncated ? '+' : ''} more problem${more === 1 ? '' : 's'})` : ''}`);
    this.name = 'RtTraceValidationError';
    this.problems = result.problems;
    this.truncated = result.truncated;
  }
}

/** Where a mesh (or merged group) lives in the shared buffers, and what its instances must agree with. */
interface Region {
  scope: string;
  nodeOffset: number;
  nodeCount: number;
  triangleOffset: number;
  triangleCount: number;
  vertexBase: number | undefined;
  vertexCount: number | undefined;
}

class Stop extends Error {}

class Collector {
  readonly problems: RtTraceProblem[] = [];
  truncated = false;
  readonly max: number;
  constructor(max: number) {
    this.max = max;
  }
  add(problem: RtTraceProblem): void {
    if (this.problems.length >= this.max) {
      this.truncated = true;
      throw new Stop();
    }
    this.problems.push(problem);
  }
}

const isFiniteBits = (word: number): boolean => ((word >>> 23) & 0xff) !== 0xff;

/**
 * Validates the CPU data of a bvh trace scene (`buildTraceScene`, `assembleTraceScene`, a deserialised scene). Never throws for a bad
 * scene (see `rtAssertTraceScene`); it does throw a TypeError for something that is not scene data at all.
 */
export function rtValidateTraceScene(scene: TraceSceneData, options: RtTraceValidateOptions = {}): RtTraceValidation {
  const t0 = performance.now();
  const out = new Collector(options.maxProblems ?? 16);
  const format = (scene.nodeFormat ?? 'f32') as string;
  const stats = { meshes: 0, nodes: 0, triangles: 0, instances: 0, topLevelNodes: 0, maxMeshDepth: 0, topLevelDepth: 0 };
  try {
    run(scene, format, out, stats);
  } catch (e) {
    if (!(e instanceof Stop)) throw e;
  }
  return {
    ok: out.problems.length === 0,
    problems: out.problems,
    truncated: out.truncated,
    stats: { nodeFormat: format, ...stats, milliseconds: performance.now() - t0 },
  };
}

/** `rtValidateTraceScene`, throwing an `RtTraceValidationError` that names the first bad record. Returns the stats when the scene is fine. */
export function rtAssertTraceScene(scene: TraceSceneData, options: RtTraceValidateOptions = {}): RtTraceValidationStats {
  const result = rtValidateTraceScene(scene, options);
  if (!result.ok) throw new RtTraceValidationError(result);
  return result.stats;
}

function run(scene: TraceSceneData, format: string, out: Collector, stats: { meshes: number; nodes: number; triangles: number; instances: number; topLevelNodes: number; maxMeshDepth: number; topLevelDepth: number }): void {
  const known = format in NODE_SLOT_WORDS;
  if (!known) {
    out.add({ code: 'format', scope: 'scene', message: `unknown node format '${format}'` });
    return;
  }
  const fmt = format as NodeFormatName;
  const slotWords = NODE_SLOT_WORDS[fmt];
  const leaves = scene.triangleLeaves ?? 'records';
  const triWords = leaves === 'indexed' ? 4 : 12;
  const nodes = new Uint32Array(scene.nodes);
  const nodesF = new Float32Array(scene.nodes);
  const tris = new Uint32Array(scene.triangles);
  const trisF = new Float32Array(scene.triangles);
  const nodeSlots = Math.floor(nodes.length / slotWords);
  const triSlots = Math.floor(tris.length / triWords);
  if (scene.nodes.byteLength % (slotWords * 4) !== 0) {
    out.add({ code: 'buffer-size', scope: 'scene', message: `node buffer is ${scene.nodes.byteLength} bytes, not a whole number of ${slotWords * 4}-byte ${format} nodes` });
  }
  if (scene.triangles.byteLength % (triWords * 4) !== 0) {
    out.add({ code: 'buffer-size', scope: 'scene', message: `triangle buffer is ${scene.triangles.byteLength} bytes, not a whole number of ${triWords * 4}-byte ${leaves} triangles` });
  }

  // ---- the meshes' regions ----
  const regions: Region[] = [];
  const addRegion = (scope: string, p: { nodeOffset: number; nodeCount: number; triangleOffset: number; triangleCount: number; vertexBase?: number; vertexCount?: number }): void => {
    if (p.nodeCount === 0) return; // merged-into sources and clustered meshes own no tree
    regions.push({ scope, nodeOffset: p.nodeOffset, nodeCount: p.nodeCount, triangleOffset: p.triangleOffset, triangleCount: p.triangleCount, vertexBase: p.vertexBase, vertexCount: p.vertexCount });
  };
  scene.meshes.forEach((m, i) => addRegion(`mesh ${i}`, m));
  scene.mergedGroups.forEach((g, i) => addRegion(`merged group ${i}`, g));
  stats.meshes = regions.length;
  const byRoot = new Map<number, Region>();
  for (const r of regions) {
    const first = fmt === 'quantized' ? r.nodeOffset - 1 : r.nodeOffset; // a quantized mesh keeps its frame slot right before its root
    const end = r.nodeOffset + r.nodeCount;
    if (!Number.isInteger(r.nodeOffset) || !Number.isInteger(r.nodeCount) || first < 0 || end > nodeSlots) {
      out.add({ code: 'mesh-region', scope: r.scope, message: `node range [${first}, ${end}) is outside the node buffer (${nodeSlots} ${format} slots)` });
      continue;
    }
    if (r.triangleOffset < (leaves === 'indexed' ? 1 : 0) || r.triangleOffset + r.triangleCount > triSlots) {
      out.add({ code: 'mesh-region', scope: r.scope, message: `triangle range [${r.triangleOffset}, ${r.triangleOffset + r.triangleCount}) is outside the triangle buffer (${triSlots} ${leaves} triangles)` });
      continue;
    }
    if (byRoot.has(r.nodeOffset)) {
      out.add({ code: 'mesh-region', scope: r.scope, message: `root node offset ${r.nodeOffset} is also the root of ${byRoot.get(r.nodeOffset)!.scope}` });
      continue;
    }
    byRoot.set(r.nodeOffset, r);
  }
  // Regions overlapping each other in the node buffer would make one tree's bytes another's.
  const sorted = [...byRoot.values()].sort((a, b) => a.nodeOffset - b.nodeOffset);
  for (let i = 1; i < sorted.length; i++) {
    const a = sorted[i - 1]!;
    const b = sorted[i]!;
    if (a.nodeOffset + a.nodeCount > (fmt === 'quantized' ? b.nodeOffset - 1 : b.nodeOffset)) {
      out.add({ code: 'mesh-region', scope: b.scope, message: `node range overlaps ${a.scope}'s (${a.nodeOffset}+${a.nodeCount} against root ${b.nodeOffset})` });
    }
  }

  // ---- positions (indexed leaves) ----
  if (leaves === 'indexed') {
    const stride = scene.positionLayout === 'packed' ? 3 : 4;
    const count = scene.vertexCount;
    if (scene.positions.byteLength < count * stride * 4) {
      out.add({ code: 'buffer-size', scope: 'scene', message: `positions buffer is ${scene.positions.byteLength} bytes, ${count} ${scene.positionLayout} vertices need ${count * stride * 4}` });
    } else {
      const pw = new Uint32Array(scene.positions);
      for (let v = 0; v < count; v++) {
        const o = v * stride;
        if (!isFiniteBits(pw[o]!) || !isFiniteBits(pw[o + 1]!) || !isFiniteBits(pw[o + 2]!)) {
          out.add({ code: 'position-nonfinite', scope: 'scene', record: { kind: 'vertex', index: v }, message: `vertex ${v} has a non-finite position` });
        }
      }
    }
  }

  // ---- the top level ----
  const top = new Uint32Array(scene.topLevel.buffer);
  const topF = new Float32Array(scene.topLevel.buffer);
  const topDepth = validateTopLevel(scene, top, topF, byRoot, out, stats);
  stats.topLevelDepth = topDepth;

  // ---- each mesh ----
  for (const r of byRoot.values()) {
    const depth = validateMesh(fmt, r, nodes, nodesF, tris, trisF, leaves, scene, out);
    stats.nodes += r.nodeCount;
    stats.triangles += r.triangleCount;
    if (depth > stats.maxMeshDepth) stats.maxMeshDepth = depth;
    if ((fmt === 'f32' || fmt === 'quantized') && topDepth + 1 + depth > TRACE_STACK_SIZE) {
      out.add({ code: 'mesh-stack-depth', scope: r.scope, message: `the walk stack holds ${TRACE_STACK_SIZE} entries but top level ${topDepth} + marker + this tree's ${depth} levels need ${topDepth + 1 + depth}` });
    }
  }
}

function validateTopLevel(scene: TraceSceneData, top: Uint32Array, topF: Float32Array, byRoot: Map<number, Region>, out: Collector, stats: { instances: number; topLevelNodes: number }): number {
  const where = 'top level';
  const headerWords = TOP_LEVEL_HEADER_BYTES / 4;
  if (top.length < headerWords) {
    out.add({ code: 'top-header', scope: where, record: { kind: 'header', index: 0 }, message: `buffer is ${top.byteLength} bytes, shorter than its ${TOP_LEVEL_HEADER_BYTES}-byte header` });
    return 0;
  }
  const instanceCount = top[TOP_HEADER_WORD.instanceCount]!;
  const nodeCount = top[TOP_HEADER_WORD.nodeCount]!;
  const need = headerWords + instanceCount * INSTANCE_WORDS + nodeCount * NODE_WORDS_F32;
  if (!Number.isFinite(need) || need > top.length) {
    out.add({ code: 'top-header', scope: where, record: { kind: 'header', index: 0 }, message: `header says ${instanceCount} instances and ${nodeCount} nodes (${need * 4} bytes) but the buffer holds ${top.byteLength}` });
    return 0;
  }
  stats.instances = instanceCount;
  stats.topLevelNodes = nodeCount;
  if (instanceCount === 0) return 0;
  if (nodeCount === 0) {
    out.add({ code: 'top-header', scope: where, record: { kind: 'header', index: 0 }, message: `${instanceCount} instances but no top-level nodes` });
    return 0;
  }

  // Instance records.
  for (let r = 0; r < instanceCount; r++) {
    const b = headerWords + r * INSTANCE_WORDS;
    const rec = { kind: 'instance' as const, index: r };
    let finite = true;
    for (let k = 0; k < 12; k++) finite = finite && isFiniteBits(top[b + k]!);
    if (!finite) {
      out.add({ code: 'instance-transform', scope: where, record: rec, message: `instance record ${r}: world-to-object transform has a non-finite entry` });
    } else {
      const m = (row: number, col: number): number => topF[b + row * 4 + col]!;
      const det =
        m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) -
        m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) +
        m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
      if (!Number.isFinite(det) || det === 0) {
        out.add({ code: 'instance-transform', scope: where, record: rec, message: `instance record ${r}: transform is not invertible (determinant ${det})` });
      }
      if ((top[b + INSTANCE_WORD.flags]! & INSTANCE_FLAG_MERGED) !== 0) {
        const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
        if (identity.some((v, k) => topF[b + k] !== v)) {
          out.add({ code: 'instance-transform', scope: where, record: rec, message: `instance record ${r}: a merged record's transform must be the identity` });
        }
      }
    }
    const root = top[b + INSTANCE_WORD.rootNodeOffset]!;
    const region = byRoot.get(root);
    if (region === undefined) {
      out.add({ code: 'instance-mesh', scope: where, record: rec, message: `instance record ${r} (instance ${top[b + INSTANCE_WORD.instanceIndex]}): root node offset ${root} is not the root of any mesh` });
    } else if (top[b + INSTANCE_WORD.triangleOffset] !== region.triangleOffset) {
      out.add({ code: 'instance-mesh', scope: where, record: rec, message: `instance record ${r}: triangle offset ${top[b + INSTANCE_WORD.triangleOffset]} is not ${region.scope}'s (${region.triangleOffset})` });
    }
  }

  // The top-level tree: f32 binary nodes, one instance per leaf.
  const nodeBase = headerWords + instanceCount * INSTANCE_WORDS;
  const seen = new Uint8Array(nodeCount);
  const recSeen = new Uint8Array(instanceCount);
  const stack: number[] = [0, 1];
  seen[0] = 1;
  let maxDepth = 0;
  while (stack.length > 0) {
    const depth = stack.pop()!;
    const n = stack.pop()!;
    if (depth > maxDepth) maxDepth = depth;
    if (depth > TRACE_STACK_SIZE) {
      out.add({ code: 'top-stack-depth', scope: where, record: { kind: 'node', index: n }, message: `node ${n} is ${depth} levels deep, past the walk stack (${TRACE_STACK_SIZE})` });
      continue;
    }
    const w = nodeBase + n * NODE_WORDS_F32;
    for (let side = 0; side < 2; side++) {
      const index = top[w + (side === 0 ? 3 : 7)]!;
      const count = top[w + (side === 0 ? 11 : 15)]!;
      if (index === EMPTY_CHILD) {
        if (side === 0) out.add({ code: 'top-node-child', scope: where, record: { kind: 'node', index: n }, message: `top-level node ${n}: the left child is empty` });
        continue;
      }
      const o = w + side * 8;
      let boxOk = true;
      for (let k = 0; k < 3; k++) {
        const lo = topF[o + k]!;
        const hi = topF[o + 4 + k]!;
        if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) boxOk = false;
      }
      if (!boxOk) out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `top-level node ${n}: the ${side === 0 ? 'left' : 'right'} child box is not finite and ordered` });
      if (count > 0) {
        if (count !== 1 || index >= instanceCount) {
          out.add({ code: 'top-node-child', scope: where, record: { kind: 'node', index: n }, message: `top-level node ${n}: leaf of ${count} at record ${index} (one instance per leaf, ${instanceCount} records)` });
        } else if (recSeen[index]! > 0) {
          out.add({ code: 'top-node-revisited', scope: where, record: { kind: 'instance', index }, message: `instance record ${index} is in more than one leaf (top-level node ${n})` });
        } else {
          recSeen[index] = 1;
        }
      } else if (index >= nodeCount || index === 0) {
        out.add({ code: 'top-node-child', scope: where, record: { kind: 'node', index: n }, message: `top-level node ${n}: child index ${index} is ${index === 0 ? 'the root (a cycle)' : `out of range (${nodeCount} nodes)`}` });
      } else if (seen[index]! > 0) {
        out.add({ code: 'top-node-revisited', scope: where, record: { kind: 'node', index }, message: `top-level node ${index} is reached more than once (cycle or shared child; second parent ${n})` });
      } else {
        seen[index] = 1;
        stack.push(index, depth + 1);
      }
    }
  }
  for (let n = 0; n < nodeCount; n++) {
    if (seen[n] === 0) {
      out.add({ code: 'top-node-unreachable', scope: where, record: { kind: 'node', index: n }, message: `top-level node ${n} is not reachable from the root` });
      break;
    }
  }
  for (let r = 0; r < instanceCount; r++) {
    if (recSeen[r] === 0) {
      out.add({ code: 'top-record-unreachable', scope: where, record: { kind: 'instance', index: r }, message: `instance record ${r} is in no leaf (the walk never tests it)` });
      break;
    }
  }
  void scene;
  return maxDepth;
}

/** Walks one mesh's tree from its root; returns the number of node levels on the deepest path seen. */
function validateMesh(
  fmt: NodeFormatName,
  r: Region,
  nodes: Uint32Array,
  nodesF: Float32Array,
  tris: Uint32Array,
  trisF: Float32Array,
  leaves: string,
  scene: TraceSceneData,
  out: Collector,
): number {
  const slotWords = NODE_SLOT_WORDS[fmt];
  const base = r.nodeOffset * slotWords;
  const nodeCount = r.nodeCount;
  const where = r.scope;
  const seen = new Uint8Array(nodeCount);
  const covered = new Uint8Array(r.triangleCount);
  const maxLeaf = fmt === 'cwbvh8' ? 3 : MAX_LEAF;

  if (fmt === 'quantized') {
    const f = (r.nodeOffset - 1) * 8;
    for (let k = 0; k < 3; k++) {
      const origin = nodesF[f + k]!;
      const step = nodesF[f + 4 + k]!;
      if (!Number.isFinite(origin) || !Number.isFinite(step) || !(step > 0)) {
        out.add({ code: 'mesh-frame', scope: where, record: { kind: 'header', index: r.nodeOffset - 1 }, message: `quantization frame (slot ${r.nodeOffset - 1}) has origin ${origin} / step ${step} on axis ${'xyz'[k]}` });
        break;
      }
    }
  }

  const leaf = (n: number, first: number, count: number): void => {
    if (count < 1 || count > maxLeaf) {
      out.add({ code: 'leaf-count', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: a leaf of ${count} triangles (the format holds 1 to ${maxLeaf})` });
      return;
    }
    if (first + count > r.triangleCount) {
      out.add({ code: 'leaf-range', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: leaf triangles [${first}, ${first + count}) run past the mesh's ${r.triangleCount} triangles` });
      return;
    }
    for (let t = first; t < first + count; t++) covered[t] = Math.min(255, covered[t]! + 1);
  };

  // A depth-first walk with an explicit stack: (node, depth) pairs.
  const stack: number[] = [0, 1];
  seen[0] = 1;
  let maxDepth = 0;
  const child = (n: number, depth: number, index: number): void => {
    if (index === 0) {
      out.add({ code: 'node-child-index', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: an inner child points at the root (a cycle)` });
    } else if (index >= nodeCount) {
      out.add({ code: 'node-child-index', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: child index ${index} is out of range (${nodeCount} nodes)` });
    } else if (seen[index]! > 0) {
      out.add({ code: 'node-revisited', scope: where, record: { kind: 'node', index }, message: `node ${index} is reached more than once (cycle or shared child; second parent ${n})` });
    } else {
      seen[index] = 1;
      stack.push(index, depth + 1);
    }
  };
  const boxOrdered = (n: number, side: string, lo: number, hi: number): void => {
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) {
      out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: ${side} bound is not finite and ordered (${lo}, ${hi})` });
    }
  };

  while (stack.length > 0) {
    const depth = stack.pop()!;
    const n = stack.pop()!;
    if (depth > maxDepth) maxDepth = depth;
    const w = base + n * slotWords;
    if (fmt === 'f32') {
      for (let side = 0; side < 2; side++) {
        const index = nodes[w + (side === 0 ? 3 : 7)]!;
        const count = nodes[w + (side === 0 ? 11 : 15)]!;
        if (index === EMPTY_CHILD) {
          if (side === 0) out.add({ code: 'node-encoding', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: the left child is empty` });
          continue;
        }
        const o = w + side * 8;
        for (let k = 0; k < 3; k++) {
          const lo = nodesF[o + k]!;
          const hi = nodesF[o + 4 + k]!;
          if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) {
            out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: ${side === 0 ? 'left' : 'right'} child bound on ${'xyz'[k]} is not finite and ordered (${lo}, ${hi})` });
            break;
          }
        }
        if (count > 0) leaf(n, index, count);
        else child(n, depth, index);
      }
    } else if (fmt === 'quantized') {
      for (let side = 0; side < 2; side++) {
        const ref = nodes[w + side * 4 + 3]!;
        if (ref === EMPTY_CHILD) {
          if (side === 0) out.add({ code: 'node-encoding', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: the left child is empty` });
          continue;
        }
        for (let k = 0; k < 3; k++) {
          const word = nodes[w + side * 4 + k]!;
          if ((word & 0xffff) > word >>> 16) {
            out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: ${side === 0 ? 'left' : 'right'} child plane on ${'xyz'[k]} has min above max (${word & 0xffff} > ${word >>> 16})` });
            break;
          }
        }
        const count = ref >>> REF_COUNT_SHIFT;
        const index = ref & REF_INDEX_MASK;
        if (count > 0) leaf(n, index, count);
        else child(n, depth, index);
      }
    } else if (fmt === 'bvh4') {
      for (let c = 0; c < 4; c++) {
        const word = nodes[w + 12 + c]!;
        if (word === 0) continue;
        // Planes decode as corner + q * scale (one f32 rounding): a zero-extent parent has a tiny scale, where min 255 / max 0 decode to the same plane.
        for (const [axis, name, off] of [[0, 'x', 3], [1, 'y', 8], [2, 'z', 10]] as const) {
          const qLo = (nodes[w + off]! >>> (8 * c)) & 0xff;
          const qHi = (nodes[w + off + (axis === 0 ? 4 : 1)]! >>> (8 * c)) & 0xff;
          const lo = Math.fround(nodesF[w + axis]! + qLo * nodesF[w + 4 + axis]!);
          const hi = Math.fround(nodesF[w + axis]! + qHi * nodesF[w + 4 + axis]!);
          if (!(lo <= hi)) {
            out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: child ${c} plane on ${name} decodes to min ${lo} above max ${hi} (q ${qLo} > ${qHi})` });
            break;
          }
        }
        if ((word & 0x80000000) !== 0) leaf(n, word & REF_INDEX_MASK, ((word >>> 28) & 7) + 1);
        else child(n, depth, word);
      }
      for (let k = 0; k < 3; k++) {
        const origin = nodesF[w + k]!;
        const scale = nodesF[w + 4 + k]!;
        if (!Number.isFinite(origin) || !Number.isFinite(scale) || !(scale >= 0)) {
          out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: corner ${origin} / plane scale ${scale} on ${'xyz'[k]}` });
          break;
        }
      }
    } else {
      // cwbvh8: Ylitie's node (see bvh's wide-nodes.d.ts, CWBVH_NODE_WORD).
      for (let k = 0; k < 3; k++) boxOrdered(n, `corner ${'xyz'[k]}`, nodesF[w + k]!, nodesF[w + k]!);
      const e4 = nodes[w + 3]!;
      for (let k = 0; k < 3; k++) {
        const exponent = (e4 >>> (8 * k)) & 0xff;
        if (exponent === 0xff) {
          out.add({ code: 'node-encoding', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: plane exponent byte 255 on ${'xyz'[k]} is not a finite power of two` });
          break;
        }
      }
      const imask = e4 >>> 24;
      const childBase = nodes[w + 4]!;
      const triBase = nodes[w + 5]!;
      const meta: number[] = [];
      for (let s = 0; s < 8; s++) meta.push((nodes[w + 6 + (s >> 2)]! >>> (8 * (s & 3))) & 0xff);
      // Inner children, by their slot value 24 + v; their rank among the inner slots is the child's index after childBase.
      const inner: { v: number; s: number }[] = [];
      let innerMaskSeen = 0;
      for (let s = 0; s < 8; s++) {
        const m = meta[s]!;
        if (m === 0) continue;
        for (const [axis, name, lo, hi] of [[0, 'x', 8, 14], [1, 'y', 10, 16], [2, 'z', 12, 18]] as const) {
          const a = (nodes[w + lo + (s >> 2)]! >>> (8 * (s & 3))) & 0xff;
          const b = (nodes[w + hi + (s >> 2)]! >>> (8 * (s & 3))) & 0xff;
          const scale = 2 ** (((e4 >>> (8 * axis)) & 0xff) - 127); // the walk takes the exponent byte as the f32 exponent field: byte 0 is scale 0
          const pLo = Math.fround(nodesF[w + axis]! + a * ((e4 >>> (8 * axis)) & 0xff ? scale : 0));
          const pHi = Math.fround(nodesF[w + axis]! + b * ((e4 >>> (8 * axis)) & 0xff ? scale : 0));
          if (!(pLo <= pHi)) {
            out.add({ code: 'node-box', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: slot ${s} plane on ${name} decodes to min ${pLo} above max ${pHi} (q ${a} > ${b})` });
            break;
          }
        }
        const low = m & 31;
        if (m >>> 5 === 1 && low >= 24) {
          inner.push({ v: low - 24, s });
          innerMaskSeen |= 1 << (low - 24);
        } else {
          const bits = m >>> 5;
          if (bits !== 1 && bits !== 3 && bits !== 7) {
            out.add({ code: 'node-encoding', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: slot ${s} meta byte 0x${m.toString(16)} is neither an inner child nor a leaf of 1-3 triangles` });
          } else {
            leaf(n, triBase + low, bits === 1 ? 1 : bits === 3 ? 2 : 3);
          }
        }
      }
      if (innerMaskSeen !== imask) {
        out.add({ code: 'node-encoding', scope: where, record: { kind: 'node', index: n }, message: `node ${n}: inner-child mask 0x${imask.toString(16)} disagrees with the slots' meta bytes (0x${innerMaskSeen.toString(16)})` });
      }
      inner.sort((a, b) => a.v - b.v);
      inner.forEach((_, rank) => child(n, depth, childBase + rank));
    }
  }

  for (let n = 0; n < nodeCount; n++) {
    if (seen[n] === 0) {
      out.add({ code: 'node-unreachable', scope: where, record: { kind: 'node', index: n }, message: `node ${n} is not reachable from the root (${nodeCount} nodes in the range)` });
      break;
    }
  }
  for (let t = 0; t < r.triangleCount; t++) {
    if (covered[t] === 0) {
      out.add({ code: 'triangle-uncovered', scope: where, record: { kind: 'triangle', index: t }, message: `triangle ${t} is in no leaf (the walk never tests it)` });
      break;
    }
  }
  for (let t = 0; t < r.triangleCount; t++) {
    if (covered[t]! > 1) {
      out.add({ code: 'triangle-shared', scope: where, record: { kind: 'triangle', index: t }, message: `triangle ${t} is in ${covered[t]} leaves` });
      break;
    }
  }

  // Triangle records.
  if (leaves === 'records') {
    let bad = false;
    for (let t = 0; t < r.triangleCount && !bad; t++) {
      const o = (r.triangleOffset + t) * 12;
      for (const k of [0, 1, 2, 4, 5, 6, 8, 9, 10]) {
        if (!Number.isFinite(trisF[o + k]!)) {
          out.add({ code: 'triangle-corner', scope: where, record: { kind: 'triangle', index: t }, message: `triangle ${t}: corner word ${k} is not finite` });
          bad = true;
          break;
        }
      }
    }
  } else {
    const limit = r.vertexCount ?? scene.vertexCount;
    const vertexBase = r.vertexBase;
    if (vertexBase !== undefined) {
      const header = (r.triangleOffset - 1) * 4;
      if (tris[header]! !== vertexBase) {
        out.add({ code: 'mesh-region', scope: where, record: { kind: 'header', index: r.triangleOffset - 1 }, message: `mesh header names vertex base ${tris[header]} but the mesh starts at vertex ${vertexBase}` });
      }
      if (vertexBase + limit > scene.vertexCount) {
        out.add({ code: 'mesh-region', scope: where, message: `vertices [${vertexBase}, ${vertexBase + limit}) run past the scene's ${scene.vertexCount}` });
      }
    }
    for (let t = 0; t < r.triangleCount; t++) {
      const o = (r.triangleOffset + t) * 4;
      if (tris[o]! >= limit || tris[o + 1]! >= limit || tris[o + 2]! >= limit) {
        out.add({ code: 'triangle-vertex-index', scope: where, record: { kind: 'triangle', index: t }, message: `triangle ${t}: vertex indices (${tris[o]}, ${tris[o + 1]}, ${tris[o + 2]}) must be below the mesh's ${limit} vertices` });
        break;
      }
    }
  }
  return maxDepth;
}
