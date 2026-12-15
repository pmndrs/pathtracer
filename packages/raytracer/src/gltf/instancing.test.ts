import { describe, expect, it } from 'vitest';
import { normalMatrixRows } from '../trace/surface-table.ts';
import { buildSceneCopy } from '../scene/scene-copy.ts';
import { loadGltf } from './load.ts';
import type { GltfJson } from './read.ts';
import { gltfSceneFromJson } from './scene.ts';
import { determinant3 } from './math.ts';

/** Two triangles (a bent quad: smooth normals, uvs, tangents), one mesh used by several nodes plus a second mesh used once. */
function sceneJson(nodes: GltfJson['nodes']): { json: GltfJson; bin: Uint8Array } {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0.2, 0, 1, 0, 1, 1, 0.3]);
  const rawNormals = [-0.2, -0.1, 1, -0.3, 0.1, 1, 0.1, -0.2, 1, 0.2, 0.2, 1];
  const normals = new Float32Array(rawNormals.map((v, i) => v / Math.hypot(...rawNormals.slice(Math.floor(i / 3) * 3, Math.floor(i / 3) * 3 + 3))));
  const uvs = new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]);
  const tangents = new Float32Array([1, 0, 0, 1, 1, 0.1, 0, 1, 1, 0, 0.1, -1, 1, 0.05, 0, -1]);
  const indices = new Uint32Array([0, 1, 2, 2, 1, 3]);
  const parts = [positions, normals, uvs, tangents, indices].map((a) => new Uint8Array(a.buffer));
  const bin = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
  let offset = 0;
  for (const p of parts) { bin.set(p, offset); views.push({ buffer: 0, byteOffset: offset, byteLength: p.byteLength }); offset += p.byteLength; }
  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: views,
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 4, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 4, type: 'VEC2' },
      { bufferView: 3, componentType: 5126, count: 4, type: 'VEC4' },
      { bufferView: 4, componentType: 5125, count: 6, type: 'SCALAR' },
    ],
    materials: [{ name: 'a', pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.5 } }, { name: 'b', pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 1] } }],
    meshes: [
      { name: 'shared', primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TANGENT: 3 }, indices: 4, material: 0 }, { attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TANGENT: 3 }, indices: 4, material: 1 }] },
      { name: 'single', primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TANGENT: 3 }, indices: 4, material: 0 }] },
    ],
    nodes,
    scenes: [{ nodes: nodes!.map((_, i) => i).filter((i) => !nodes!.some((n) => n.children?.includes(i))) }],
  } as GltfJson;
  return { json, bin };
}

const s2 = Math.SQRT1_2;
/** Rotation, non-uniform scale, a mirror (negative scale), a mirror under a rotated parent, and a node with a different mesh. */
const NODES: GltfJson['nodes'] = [
  { mesh: 0, translation: [1, 2, 3], rotation: [0, s2, 0, s2] },
  { mesh: 0, scale: [1, 3, 0.5], rotation: [s2, 0, 0, s2], translation: [0, -1, 0] },
  { mesh: 0, scale: [-1, 1, 1], translation: [5, 0, 0] },
  { rotation: [0, 0, s2, s2], translation: [0, 7, 0], children: [4] },
  { mesh: 0, scale: [2, -0.5, 1.5] },
  { mesh: 1, translation: [9, 9, 9] },
];

type Row = string;
/** Per-vertex rows (position, normal, uv, tangent) of an un-welded triangle list, optionally transformed by a column-major matrix, as sorted strings. */
function rows(g: { positions: Float32Array; normals: Float32Array; uvs?: Float32Array; tangents?: Float32Array }, m?: readonly number[]): Row[] {
  const f = (v: number) => (Math.abs(v) < 5e-5 ? 0 : v).toFixed(3);
  const out: Row[] = [];
  const nm = m ? normalMatrixRows(m) : undefined;
  for (let i = 0; i < g.positions.length / 3; i++) {
    let p = [g.positions[i * 3]!, g.positions[i * 3 + 1]!, g.positions[i * 3 + 2]!];
    let n = [g.normals[i * 3]!, g.normals[i * 3 + 1]!, g.normals[i * 3 + 2]!];
    let t = g.tangents ? [g.tangents[i * 4]!, g.tangents[i * 4 + 1]!, g.tangents[i * 4 + 2]!] : [0, 0, 0];
    if (m && nm) {
      p = [0, 1, 2].map((r) => m[r]! * p[0]! + m[4 + r]! * p[1]! + m[8 + r]! * p[2]! + m[12 + r]!);
      n = [0, 1, 2].map((r) => nm[r * 3]! * n[0]! + nm[r * 3 + 1]! * n[1]! + nm[r * 3 + 2]! * n[2]!);
      t = [0, 1, 2].map((r) => m[r]! * t[0]! + m[4 + r]! * t[1]! + m[8 + r]! * t[2]!);
    }
    const nl = Math.hypot(...n) || 1, tl = Math.hypot(...t) || 1;
    out.push([...p, ...n.map((v) => v / nl), g.uvs ? g.uvs[i * 2]! : 0, g.uvs ? g.uvs[i * 2 + 1]! : 0, ...t.map((v) => v / tl), g.tangents ? g.tangents[i * 4 + 3]! : 0].map(f).join(','));
  }
  return out.sort();
}

describe('glTF instancing (S8)', () => {
  const { json, bin } = sceneJson(NODES);
  const bake = gltfSceneFromJson(json, [bin], { normals: 'shading', tangents: true });
  const keep = gltfSceneFromJson(json, [bin], { normals: 'shading', tangents: true, instancing: 'keep' });

  it('bake is the default and has no instances', () => {
    expect(gltfSceneFromJson(json, [bin], { normals: 'shading' }).instanced).toEqual([]);
    expect(bake.instanced).toEqual([]);
    expect(bake.stats.instancedTriangles).toBe(0);
  });

  it('keeps a shared mesh once per primitive and handedness, and bakes a mesh one node uses', () => {
    // mesh 0: 2 primitives x {plain, mirrored}; its nodes: 0, 1 plain; 2 mirrored; 4 (under a rotated parent) mirrored (negative y scale).
    expect(keep.instanced.map((i) => [i.mesh, i.primitive, i.mirrored, i.instances.length])).toEqual([[0, 0, false, 2], [0, 0, true, 2], [0, 1, false, 2], [0, 1, true, 2]]);
    // mesh 1 (one node) stays baked, into material 0's group.
    expect(keep.groups.map((g) => [g.materialIndex, g.triangles])).toEqual([[0, 2]]);
    expect(keep.stats.instancedTriangles).toBe(2 * 4);
    expect(keep.stats.triangles).toBe(bake.stats.triangles);
    expect(keep.stats.fileTriangles).toBe(bake.stats.fileTriangles);
    expect(keep.stats.primitives).toBe(bake.stats.primitives);
    expect(keep.stats.bounds.min).toEqual(bake.stats.bounds.min);
    expect(keep.stats.bounds.max).toEqual(bake.stats.bounds.max);
  });

  it('transformed instances equal the baked vertices: positions, normals (inverse transpose), uvs, tangent direction and handedness', () => {
    for (const material of [0, 1]) {
      const baked = bake.groups.find((g) => g.materialIndex === material)!.mesh;
      // The baked group of material 0 also holds mesh 1 (one node); leave its triangles out by comparing only the shared nodes' rows.
      const expected = rows(baked);
      const got: Row[] = [];
      for (const inst of keep.instanced.filter((i) => i.materialIndex === material)) for (const n of inst.instances) got.push(...rows(inst.geometry, n.objectToWorld));
      if (material === 0) {
        const single = bake.groups.find((g) => g.materialIndex === 0)!;
        expect(single.triangles).toBe(2 * 4 + 2);
        got.push(...rows(keep.groups[0]!.mesh));
      }
      expect(got.sort()).toEqual(expected);
    }
  });

  it('a mirror twin has the winding flipped, so the world cross product points along the transformed normal', () => {
    const geometric = gltfSceneFromJson(json, [bin], { normals: 'geometric', instancing: 'keep' });
    let checked = 0;
    for (const inst of geometric.instanced) {
      const g = inst.geometry;
      for (const n of inst.instances) {
        const m = n.objectToWorld, nm = normalMatrixRows(m);
        expect(determinant3(m) < 0).toBe(inst.mirrored);
        for (let t = 0; t < g.positions.length / 9; t++) {
          const w = [0, 1, 2].map((k) => [0, 1, 2].map((r) => m[r]! * g.positions[t * 9 + k * 3]! + m[4 + r]! * g.positions[t * 9 + k * 3 + 1]! + m[8 + r]! * g.positions[t * 9 + k * 3 + 2]! + m[12 + r]!));
          const e1 = [0, 1, 2].map((r) => w[1]![r]! - w[0]![r]!), e2 = [0, 1, 2].map((r) => w[2]![r]! - w[0]![r]!);
          const c = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
          const ln = [g.normals[t * 9]!, g.normals[t * 9 + 1]!, g.normals[t * 9 + 2]!];
          const wn = [0, 1, 2].map((r) => nm[r * 3]! * ln[0]! + nm[r * 3 + 1]! * ln[1]! + nm[r * 3 + 2]! * ln[2]!);
          expect(c[0]! * wn[0]! + c[1]! * wn[1]! + c[2]! * wn[2]!).toBeGreaterThan(0);
          checked++;
        }
      }
    }
    expect(checked).toBe(2 * 2 * 4);
  });

  it('a singular instance is dropped with a note; a mesh used by one node is never instanced', () => {
    const { json: j, bin: b } = sceneJson([{ mesh: 0 }, { mesh: 0, scale: [1, 0, 1] }, { mesh: 1 }]);
    const s = gltfSceneFromJson(j, [b], { instancing: 'keep' });
    expect(s.instanced.flatMap((i) => i.instances).length).toBe(2); // one plain instance per primitive
    expect(s.notes.join('\n')).toMatch(/singular/);
    const { json: j1, bin: b1 } = sceneJson([{ mesh: 0 }, { mesh: 1 }]);
    expect(gltfSceneFromJson(j1, [b1], { instancing: 'keep' }).instanced).toEqual([]);
  });

  it('loadGltf: instancing keep gives a scene copy with one mesh and an instance per node; bake gives the old shape', async () => {
    const glbBytes = (() => {
      const text = new TextEncoder().encode(JSON.stringify(json));
      const pad = (n: number) => (n + 3) & ~3;
      const out = new Uint8Array(12 + 8 + pad(text.byteLength) + 8 + pad(bin.byteLength));
      const v = new DataView(out.buffer);
      v.setUint32(0, 0x46546c67, true); v.setUint32(4, 2, true); v.setUint32(8, out.byteLength, true);
      v.setUint32(12, pad(text.byteLength), true); v.setUint32(16, 0x4e4f534a, true); out.fill(0x20, 20, 20 + pad(text.byteLength)); out.set(text, 20);
      v.setUint32(20 + pad(text.byteLength), pad(bin.byteLength), true); v.setUint32(24 + pad(text.byteLength), 0x004e4942, true); out.set(bin, 28 + pad(text.byteLength));
      return out;
    })();
    const baked = await loadGltf(glbBytes, { normals: 'geometric' });
    const kept = await loadGltf(glbBytes, { normals: 'geometric', instancing: 'keep' });
    expect(baked.meshes.length).toBe(2);
    expect(baked.instances.length).toBe(2);
    expect(kept.meshes.length).toBe(1 + 4);
    expect(kept.instances.length).toBe(1 + 8);
    expect(kept.instances.map((i) => i.instanceIndex)).toEqual(kept.instances.map((_, i) => i));
    expect(kept.bounds).toEqual(baked.bounds);
    const copy = buildSceneCopy({ meshes: kept.meshes, instances: kept.instances, materials: kept.materials, sun: null, environment: null });
    expect(copy.bounds.min.map((v) => +v.toFixed(4))).toEqual(baked.bounds.min.map((v) => +v.toFixed(4)));
  });
});
