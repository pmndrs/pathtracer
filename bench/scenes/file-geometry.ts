/** Node-side loader for the schema's `file` geometry (kept out of geometry.ts so browser code never pulls in node:fs). */
import { resolve } from 'node:path';
import { loadGltfTriangles } from './gltf-loader.ts';
import type { GltfLoadStats } from './gltf-loader.ts';
import { loadGltfScene } from './gltf-scene.ts';
import type { GltfScene } from './gltf-scene.ts';
import type { TriangleMesh } from './geometry.ts';
import type { GeometryDesc } from './schema.ts';
import { ASSETS_DIR } from './assets-dir.ts';
import './gltf-images.ts'; // registers the image texture decoder

export { ASSETS_DIR };

type FileGeometry = Extract<GeometryDesc, { type: 'file' }>;

// A scene with N materials resolves N `select` meshes from one file: keep the last loaded scene so the file is read once.
let lastScene: { key: string; scene: GltfScene } | undefined;

function sceneOf(path: string, g: FileGeometry): GltfScene {
  // uvs are always loaded (only textured materials have any) and stripped per mesh below, so meshes that differ only in `uvs` share one load.
  const a = g.attributes ?? {};
  const key = `${path}|${g.sha256 ?? ''}|${a.normals ?? 'geometric'}|${a.tangents ? 1 : 0}|${a.colors ? 1 : 0}|${a.uvs1 ? 1 : 0}|${g.instancing ?? 'bake'}`;
  if (lastScene?.key !== key) {
    lastScene = { key, scene: loadGltfScene(path, { ...(g.sha256 ? { sha256: g.sha256 } : {}), ...(a.normals ? { normals: a.normals } : {}), uvs: true, tangents: a.tangents ?? false, colors: a.colors ?? false, ...(a.uvs1 ? { uvSets: 'slot' as const } : {}), ...(g.instancing === 'keep' ? { instancing: 'keep' as const } : {}) }) };
  }
  return lastScene.scene;
}

/** Local-space triangles of a `file` geometry (assets resolved against `assetsDir`, default bench/assets). */
export function loadFileGeometry(g: FileGeometry, assetsDir: string = ASSETS_DIR): { mesh: TriangleMesh; stats?: GltfLoadStats } {
  const path = resolve(assetsDir, g.path);
  switch (g.format) {
    case 'glb':
    case 'gltf': {
      if (g.dedupe && (g.select || g.attributes)) throw new Error(`file geometry '${g.path}': \`dedupe\` is only supported on the flat mesh (no select / attributes)`);
      if (!g.select && !g.attributes) return loadGltfTriangles(path, { sha256: g.sha256, ...(g.dedupe ? { dedupe: g.dedupe } : {}) });
      const scene = sceneOf(path, g);
      if (g.select?.instance !== undefined) {
        // S8 (V915): one kept instanced mesh in local space (the placements are the MeshDesc's `instances`).
        if (g.instancing !== 'keep') throw new Error(`file geometry '${g.path}': \`select.instance\` needs \`instancing: 'keep'\``);
        const inst = scene.instanced[g.select.instance];
        if (!inst) throw new Error(`file geometry '${g.path}': the model has ${scene.instanced.length} kept instanced meshes, no number ${g.select.instance}`);
        if (inst.materialIndex !== g.select.material) throw new Error(`file geometry '${g.path}': kept instanced mesh ${g.select.instance} uses glTF material ${inst.materialIndex}, not ${g.select.material}`);
        const { uvs, uvs1, ...rest } = inst.geometry;
        return { mesh: { ...rest, ...(g.attributes?.uvs && uvs ? { uvs } : {}), ...(g.attributes?.uvs1 && uvs1 ? { uvs1 } : {}) }, stats: { fileTriangles: inst.triangles, degenerateDropped: 0, duplicatesDropped: 0, triangles: inst.triangles, primitives: 0, bounds: scene.stats.bounds } };
      }
      const wanted = g.select?.material;
      const groups = wanted === undefined ? [] : scene.groups.filter((x) => x.materialIndex === wanted);
      if (wanted !== undefined && groups.length === 0) throw new Error(`file geometry '${g.path}': no triangles use glTF material ${wanted}`);
      if (wanted === undefined) throw new Error(`file geometry '${g.path}': \`attributes\` without \`select\` is not supported (use select.material, or leave both off for the flat mesh)`);
      const group = groups[0]!;
      const { uvs, uvs1, ...rest } = group.mesh;
      return { mesh: { ...rest, ...(g.attributes?.uvs && uvs ? { uvs } : {}), ...(g.attributes?.uvs1 && uvs1 ? { uvs1 } : {}) }, stats: { fileTriangles: group.triangles, degenerateDropped: 0, duplicatesDropped: 0, triangles: group.triangles, primitives: 0, bounds: scene.stats.bounds } };
    }
    default:
      throw new Error(`file geometry '${g.path}': format '${g.format}' is not supported by the Node loader yet (glb/gltf only)`);
  }
}
