/**
 * Kept glTF instancing through the bench path (S8, V915): MeshDesc.instances -> scene copy, web glb (written once + matrix nodes, read back), native exporters (baked), and the real
 * model's scene pair (`gltf-instancing-baked` / `-kept`, needs `node bench/assets/fetch.ts`).
 */
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { glbInstancedMesh, glbSceneMeshes, placeGlbInstances, readGlbMeshes, readGlbNodes, readGlbWorldMeshes } from '../adapters/shared/glb.ts';
import { toGltf, toMitsuba, toPbrt } from '../exporters/index.ts';
import { worldMeshes } from '../exporters/common.ts';
import { multiply, mirrorTwin, rotationY, scaling, tessellateBox, transformMesh, translation } from './geometry.ts';
import { loadFileGeometry } from './file-geometry.ts';
import { gltfInstancedBuild } from './gltf-scene-desc.ts';
import { loadGltfScene } from './gltf-scene.ts';
import { getScene } from './index.ts';
import { ROTATION_TEST_INSTANCES } from './ab/gltf-instancing.ts';
import { ASSETS_DIR } from './assets-dir.ts';
import { sceneDescToCopyInput } from './to-scene-copy.ts';
import type { MeshDesc, SceneDesc } from './schema.ts';

/** An asymmetric mesh (a box with a skewed vertex) so a wrong winding or placement shows. */
const local = (() => {
  const m = tessellateBox([1, 2, 3]);
  const positions = Float32Array.from(m.positions);
  positions[0] = positions[0]! + 0.3;
  return { ...m, positions };
})();
const asTriangles = (m: { positions: Float32Array; normals: Float32Array; indices: Uint32Array }): MeshDesc['geometry'] => ({ type: 'triangles', positions: [...m.positions], indices: [...m.indices], normals: [...m.normals] });

const plain = [translation(2, 0, 0), multiply(translation(-2, 1, 0), rotationY(0.7)), multiply(translation(0, -2, 1), scaling(1.5, 0.5, 1))];
const mirrors = [multiply(translation(0, 3, 0), scaling(-1, 1, 1)), multiply(translation(4, 0, 0), scaling(-1.4, 0.8, 1.1))];

function scene(): SceneDesc {
  return {
    version: 1, name: 'instancing-unit', purpose: 'unit', tier: 0,
    camera: { type: 'perspective', position: [0, 0, 20], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 40 },
    film: { width: 8, height: 8, filter: 'box' }, integrator: { maxDepth: 1 },
    materials: { m: { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] } },
    meshes: [
      { name: 'single', geometry: { type: 'box', size: [1, 1, 1] }, material: 'm', transform: translation(0, 0, -3) },
      { name: 'shared', geometry: asTriangles(local), material: 'm', instances: plain },
      // the mirrored placements pair with the mirror twin of the local mesh (what the glTF loader's `instancing: 'keep'` makes)
      { name: 'shared-mirrored', geometry: asTriangles(mirrorTwin(local)), material: 'm', instances: mirrors },
    ],
  };
}

const f32 = (a: Float32Array): number[] => [...a];

describe('MeshDesc.instances (S8, V915)', () => {
  it('the scene copy gets one mesh and one instance per matrix, in order', () => {
    const input = sceneDescToCopyInput(scene());
    expect(input.meshes).toHaveLength(3);
    expect(input.instances.map((i) => i.meshIndex)).toEqual([0, 1, 1, 1, 2, 2]);
    expect(input.instances.map((i) => i.instanceIndex)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(input.instances[2]!.objectToWorld).toEqual(plain[1]);
    expect(input.instances[5]!.objectToWorld).toEqual(mirrors[1]);
  });
  it('baking (worldMeshes: pbrt, Mitsuba) equals transforming the ORIGINAL mesh, mirrors included', () => {
    const baked = worldMeshes(scene());
    expect(baked).toHaveLength(1 + 3 + 2);
    const want = [...plain.map((m) => transformMesh(local, m)), ...mirrors.map((m) => transformMesh(local, m))];
    baked.slice(1).forEach((w, k) => {
      expect(f32(w.mesh.positions)).toEqual(f32(want[k]!.positions));
      expect(Array.from(w.mesh.indices)).toEqual(Array.from(want[k]!.indices));
      expect(f32(w.mesh.normals)).toEqual(f32(want[k]!.normals));
    });
    expect(new Set(baked.map((w) => w.stem)).size).toBe(baked.length);
  });
  it('rejects instances together with transform', () => {
    const s = scene();
    s.meshes[1] = { ...s.meshes[1]!, transform: translation(1, 0, 0) };
    expect(() => sceneDescToCopyInput(s)).toThrow(/instances.*transform/);
    expect(() => worldMeshes(s)).toThrow(/instances.*transform/);
  });
  it('the web glb stores the mesh once with a matrix node per instance and reads back (mirrored: the twin again)', () => {
    const s = scene();
    const out = toGltf(s, { assetsDir: ASSETS_DIR, spp: 0 });
    const data = out.files[0]!.data as Buffer;
    const glb = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
    const nodes = readGlbNodes(glb).filter((n) => n.sceneMesh !== undefined || n.matrix === undefined);
    expect(nodes).toHaveLength(1 + 3 + 2); // camera has no mesh
    // one decoded primitive per shared mesh
    expect(nodes[1]!.prim).toBe(nodes[2]!.prim);
    expect(nodes[4]!.prim).toBe(nodes[5]!.prim);
    expect(nodes[1]!.prim).not.toBe(nodes[4]!.prim);
    const shared = glbInstancedMesh(nodes, 1);
    expect(shared.matrices).toEqual(plain);
    expect(f32(shared.mesh.positions)).toEqual(f32(local.positions));
    expect(Array.from(shared.mesh.indices)).toEqual(Array.from(local.indices));
    // the mirrored file keeps the ORIGINAL winding (glTF flips a negative-determinant node itself); the reader makes the twin the kernel needs
    expect(Array.from(nodes[4]!.prim.indices)).toEqual(Array.from(local.indices));
    const back = glbInstancedMesh(nodes, 2);
    expect(back.matrices).toEqual(mirrors);
    expect(Array.from(back.mesh.indices)).toEqual(Array.from(mirrorTwin(local).indices));
    // an old-style reader refuses matrix nodes instead of reading them in the wrong space
    expect(() => readGlbMeshes(glb)).toThrow(/instances/);
    expect(out.approximations.some((a) => a.startsWith('instances:'))).toBe(true);
  });
  it('a scene without instances writes the same node layout as before (no matrices, no extras)', () => {
    const s = scene();
    s.meshes = [s.meshes[0]!];
    const data = toGltf(s, { assetsDir: ASSETS_DIR, spp: 0 }).files[0]!.data as Buffer;
    const glb = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
    expect(readGlbMeshes(glb)).toHaveLength(1);
    expect(readGlbNodes(glb)[0]!.sceneMesh).toBeUndefined();
  });
  it('pbrt and Mitsuba bake the instances and say so', () => {
    const s = scene();
    const pbrt = toPbrt(s, { assetsDir: ASSETS_DIR, spp: 1 });
    const mitsuba = toMitsuba(s, { assetsDir: ASSETS_DIR, spp: 1 });
    expect(pbrt.files.filter((f) => f.path.endsWith('.ply'))).toHaveLength(6);
    expect(mitsuba.files.filter((f) => f.path.endsWith('.ply'))).toHaveLength(6);
    expect(pbrt.approximations.some((a) => a.includes('instanced meshes'))).toBe(true);
    expect(mitsuba.approximations.some((a) => a.includes('instanced meshes'))).toBe(true);
  });
});

const modelFile = join(ASSETS_DIR, 'downloads/tier1/AnisotropyRotationTest/AnisotropyRotationTest.glb');
describe.skipIf(!existsSync(modelFile))('AnisotropyRotationTest as kept instances (needs node bench/assets/fetch.ts)', () => {
  const kept = getScene('gltf-instancing-kept');
  const baked = getScene('gltf-instancing-baked');
  it('the committed instance table is the model\'s', () => {
    const loaded = loadGltfScene(modelFile, { instancing: 'keep', uvs: true });
    expect(loaded.instanced).toHaveLength(1);
    expect(gltfInstancedBuild(loaded)).toEqual(ROTATION_TEST_INSTANCES);
    expect(loaded.groups.map((g) => g.materialIndex)).toEqual([1, 2, 3, 4, 5]);
  });
  it('kept stores the mesh once, baked stores it six times, and the world triangles are the same set', () => {
    const keptInput = sceneDescToCopyInput(kept, { resolveFile: (g) => loadFileGeometry(g).mesh });
    const bakedInput = sceneDescToCopyInput(baked, { resolveFile: (g) => loadFileGeometry(g).mesh });
    const tris = (m: { indices?: ArrayLike<number> | null; positions: ArrayLike<number> }) => (m.indices ? m.indices.length : m.positions.length / 3) / 3;
    expect(keptInput.instances.length).toBe(bakedInput.instances.length + 5);
    expect(keptInput.meshes.reduce((n, m) => n + tris(m), 0)).toBe(bakedInput.meshes.reduce((n, m) => n + tris(m), 0) - 5 * 1280);
    const key = (w: { mesh: { positions: Float32Array; indices: Uint32Array } }) => {
      const out: string[] = [];
      for (let t = 0; t < w.mesh.indices.length; t += 3) out.push([0, 1, 2].map((c) => Array.from(w.mesh.positions.subarray(w.mesh.indices[t + c]! * 3, w.mesh.indices[t + c]! * 3 + 3), (v) => v.toFixed(4)).join(' ')).join('|'));
      return out;
    };
    const a = worldMeshes(kept, ASSETS_DIR).flatMap(key).sort();
    const b = worldMeshes(baked, ASSETS_DIR).flatMap(key).sort();
    expect(a.length).toBe(b.length);
    expect(a).toEqual(b);
  });
});

/** Oriented triangles as sorted keys: each triangle's three vertices rotated so the smallest comes first (a rotation keeps the winding, a flipped triangle gets another key). */
function orientedTriangles(meshes: readonly { positions: Float32Array; indices: Uint32Array }[]): string[] {
  const out: string[] = [];
  for (const m of meshes) {
    for (let t = 0; t < m.indices.length; t += 3) {
      const v = [0, 1, 2].map((c) => Array.from(m.positions.subarray(m.indices[t + c]! * 3, m.indices[t + c]! * 3 + 3), (x) => x.toFixed(5)).join(' '));
      const first = v.indexOf([...v].sort()[0]!);
      out.push([v[first], v[(first + 1) % 3], v[(first + 2) % 3]].join('|'));
    }
  }
  return out.sort();
}
const glbOf = (s: SceneDesc): ArrayBuffer => {
  const data = toGltf(s, { assetsDir: ASSETS_DIR, spp: 0 }).files[0]!.data as Buffer;
  return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
};

describe('world-space and per-scene-mesh reads of any web glb (issue #52 pages: trace-scenes, shade-check, rc-cascades)', () => {
  it('readGlbWorldMeshes of an instanced glb is the baked world (worldMeshes) as an oriented triangle set, mirrors included', () => {
    const s = scene();
    const world = readGlbWorldMeshes(glbOf(s));
    expect(world).toHaveLength(1 + 3 + 2);
    expect(orientedTriangles(world)).toEqual(orientedTriangles(worldMeshes(s).map((w) => w.mesh)));
    // and the winding is the baked one per placement, not only as a set (node order = scene order, instance order)
    const baked = worldMeshes(s);
    world.forEach((w, k) => expect(Array.from(w.indices)).toEqual(Array.from(baked[k]!.mesh.indices)));
  });
  it('readGlbWorldMeshes of a glb without instances equals readGlbMeshes', () => {
    const s = scene();
    s.meshes = [s.meshes[0]!];
    const glb = glbOf(s);
    expect(readGlbWorldMeshes(glb)).toEqual(readGlbMeshes(glb));
  });
  it('the mirrored kept and baked scenes give the same oriented world triangles', () => {
    const kept = readGlbWorldMeshes(glbOf(getScene('gltf-instancing-mirror-kept')));
    const baked = readGlbWorldMeshes(glbOf(getScene('gltf-instancing-mirror-baked')));
    expect(kept.length).toBe(baked.length);
    const a = orientedTriangles(kept);
    expect(a.length).toBeGreaterThan(0);
    expect(a).toEqual(orientedTriangles(baked));
  });
  it('glbSceneMeshes maps scene meshes to nodes (twin for mirrors) and placeGlbInstances puts the glb matrices on the scene-copy instances', () => {
    const s = scene();
    const placed = glbSceneMeshes(s, readGlbNodes(glbOf(s)), 'test')!;
    expect(placed).toHaveLength(3);
    expect(placed[0]!.matrices).toBeUndefined();
    expect(placed[1]!.matrices).toEqual(plain);
    expect(placed[2]!.matrices).toEqual(mirrors);
    expect(Array.from(placed[2]!.mesh.indices)).toEqual(Array.from(mirrorTwin(local).indices));
    const input = sceneDescToCopyInput(s);
    for (const inst of input.instances) inst.objectToWorld = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    placeGlbInstances(input.instances, placed, [0, 1, 2]);
    expect(input.instances[0]!.objectToWorld).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(input.instances.slice(1, 4).map((i) => Array.from(i.objectToWorld))).toEqual(plain);
    expect(input.instances.slice(4).map((i) => Array.from(i.objectToWorld))).toEqual(mirrors);
    // more nodes than meshes (one merged file mesh): null; a node count that does not match an instanced scene: throws
    const single = scene();
    single.meshes = [single.meshes[0]!];
    expect(glbSceneMeshes({ ...single, meshes: [] }, readGlbNodes(glbOf(single)), 'test')).toBeNull();
    expect(() => glbSceneMeshes(s, readGlbNodes(glbOf(s)).slice(1), 'test')).toThrow();
  });
});
