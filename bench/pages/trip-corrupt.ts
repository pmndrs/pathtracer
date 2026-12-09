// Shared by the trip-check pages (P1.13): corrupts a bvh trace scene's node data so one inner node lists itself as a child (a cycle), in any node format.
import type { TraceSceneData } from '@pmndrs/bvh';

const SLOT_WORDS: Record<string, number> = { f32: 16, quantized: 8, bvh4: 16, cwbvh8: 20 };

/** Points an inner child of the root's first inner child back at that child itself (a cycle), whatever the node format. */
export function makeCycle(scene: TraceSceneData, format: string): string {
  const mesh = [...scene.meshes, ...scene.mergedGroups].reduce((a, b) => (b.nodeCount > a.nodeCount ? b : a));
  if (mesh.nodeCount < 3) throw new Error('makeCycle: no mesh with at least 3 nodes to corrupt');
  const copy = scene.nodes.slice(0);
  const w = new Uint32Array(copy);
  const slot = SLOT_WORDS[format]!;
  const at = mesh.nodeOffset * slot;
  let childWord = -1;
  let child = 0;
  if (format === 'f32') { childWord = w[at + 11] === 0 ? at + 3 : at + 7; child = w[childWord]!; }
  else if (format === 'quantized') { childWord = w[at + 3]! >>> 28 === 0 ? at + 3 : at + 7; child = w[childWord]! & 0x0fffffff; }
  else if (format === 'bvh4') { childWord = [12, 13, 14, 15].map((k) => at + k).find((k) => w[k] !== 0 && (w[k]! & 0x80000000) === 0)!; child = w[childWord]!; }
  else { child = w[at + 4]!; childWord = at + 4; }
  // The child's own first inner reference now names the child itself.
  const cat = (mesh.nodeOffset + child) * slot;
  let target = -1;
  if (format === 'f32') target = w[cat + 11] === 0 ? cat + 3 : cat + 7;
  else if (format === 'quantized') target = w[cat + 3]! >>> 28 === 0 ? cat + 3 : cat + 7;
  else if (format === 'bvh4') target = [12, 13, 14, 15].map((k) => cat + k).find((k) => w[k] !== 0 && (w[k]! & 0x80000000) === 0) ?? -1;
  else target = cat + 4;
  if (target < 0) throw new Error('trip-check: no inner child to corrupt');
  w[target] = (format === 'quantized' ? w[target]! & 0xf0000000 : 0) | child;
  void childWord;
  (scene as { nodes: ArrayBuffer }).nodes = copy;
  return `node ${child} of mesh at ${mesh.nodeOffset} now lists itself as a child`;
}

