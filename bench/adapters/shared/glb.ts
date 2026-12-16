/**
 * The scene's glTF, as written by the shared exporter (bench/exporters/gltf.ts). The exporter runs on Node only (it uses
 * Buffer and, for `file` meshes, the filesystem), so `node bench/adapters/export-scenes.ts` writes
 * bench/assets/generated/web/<scene>.glb plus a <scene>.json sidecar (scene hash, exporter approximations), and the
 * page fetches them. The hash of the SceneDesc JSON is checked so an edited scene cannot silently render stale geometry.
 */
import type { SceneDesc } from '../../scenes/schema.ts';

import { benchAssets } from '../../site-paths.ts';
import { EXPORTER_VERSION } from '../../exporters/export-version.ts';
import { determinant3, mirrorTwin } from '../../scenes/geometry.ts';

export const WEB_EXPORT_DIR = benchAssets + '/generated/web';

/** A texture of the scene as written beside the glb: raw RGBA8 (`<scene>.tex<N>.rgba`, row 0 = top), already decoded by the Node loader so no browser decoder can change a texel. */
export interface WebTexture { key: string; file: string; width: number; height: number }

export interface SceneGlb {
  glb: ArrayBuffer;
  /** `generator: 'image'` textures of the scene (`path#image` keys), their pixels fetched; `loadWebTextures` registers them. */
  images: Map<string, { width: number; height: number; data: Uint8Array }>;
  /** What glTF could not express exactly (from the exporter). */
  approximations: string[];
}

export async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** Where the bench server exports a posted scene (bench/runner/export-endpoint.ts). */
const EXPORT_SCENE_URL = '/__bench/export-scene';

type Sidecar = { sceneHash: string; exporterVersion?: number; approximations: string[]; textures?: WebTexture[] };

/** Why the exported files cannot be used (null when they are current). */
export function staleReason(meta: Sidecar | null, hash: string, name: string): string | null {
  if (!meta) return `no exported glTF for scene "${name}"`;
  if (hash !== meta.sceneHash) return `exported glTF for "${name}" is stale (scene definition changed)`;
  if (meta.exporterVersion !== EXPORTER_VERSION) return `exported glTF for "${name}" is stale (exporter version ${meta.exporterVersion ?? 'none'}, current ${EXPORTER_VERSION}: the glTF exporter changed after it was written)`;
  return null;
}

async function readSidecar(scene: SceneDesc): Promise<{ meta: Sidecar | null; status: number }> {
  const side = await fetch(`${WEB_EXPORT_DIR}/${scene.name}.json`, { cache: 'no-store' });
  return { meta: side.ok ? ((await side.json()) as Sidecar) : null, status: side.status };
}

/**
 * The scene's glTF. Served by the bench server, the page first asks it to make the export current (P0.22: the scene is POSTed to `/__bench/export-scene`; the Node
 * exporter runs only when the files are missing or stale, so a stale export is never read and no missing file is requested). With another server the sidecar is read
 * as it is and a missing or stale one throws an error naming the command to run.
 */
export async function fetchSceneGlb(scene: SceneDesc): Promise<SceneGlb> {
  const hint = 'Run: node bench/adapters/export-scenes.ts';
  const sceneJson = JSON.stringify(scene);
  const hash = await sha256Hex(sceneJson);
  const posted = await fetch(EXPORT_SCENE_URL, { method: 'POST', body: sceneJson }).catch(() => null);
  if (posted && posted.status !== 404 && !posted.ok) throw new Error(`the bench server could not export scene "${scene.name}" (HTTP ${posted.status}: ${await posted.text()}). ${hint}`);
  const { meta, status } = await readSidecar(scene);
  const why = staleReason(meta, hash, scene.name);
  if (why) throw new Error(`${why}${meta ? '' : ` (HTTP ${status})`}${posted?.ok ? ' even after the bench server exported it' : ''}. ${hint}`);
  if (!meta) throw new Error(`no exported glTF for scene "${scene.name}" (HTTP ${status}). ${hint}`);
  const glb = await fetch(`${WEB_EXPORT_DIR}/${scene.name}.glb`, { cache: 'no-store' });
  if (!glb.ok) throw new Error(`no exported glb for scene "${scene.name}" (HTTP ${glb.status}). ${hint}`);
  const images = new Map<string, { width: number; height: number; data: Uint8Array }>();
  for (const t of meta.textures ?? []) {
    const r = await fetch(`${WEB_EXPORT_DIR}/${t.file}`, { cache: 'no-store' });
    if (!r.ok) throw new Error(`no exported texture ${t.file} for scene "${scene.name}" (HTTP ${r.status}). ${hint}`);
    const data = new Uint8Array(await r.arrayBuffer());
    if (data.length !== t.width * t.height * 4) throw new Error(`exported texture ${t.file}: ${data.length} bytes, expected ${t.width}x${t.height}x4`);
    images.set(t.key, { width: t.width, height: t.height, data });
  }
  return { glb: await glb.arrayBuffer(), approximations: meta.approximations, images };
}

export interface GlbPrimitive { positions: Float32Array; normals: Float32Array; indices: Uint32Array; uvs?: Float32Array; uvs1?: Float32Array; tangents?: Float32Array }
/** One mesh node of the bench export: its primitive (the SAME object for every node that uses one glTF mesh) and, for an instance (S8, V915), its matrix. */
export interface GlbNode { prim: GlbPrimitive; /** Column-major node matrix; absent for the ordinary world-space nodes. */ matrix?: number[]; /** `extras.sceneMesh`: the index of the scene mesh an instance node belongs to. */ sceneMesh?: number; instance?: number }

type GlbJson = { accessors: { bufferView: number; byteOffset?: number; componentType: number; count: number; type: string }[]; bufferViews: { byteOffset?: number; byteLength: number; byteStride?: number }[]; meshes: { primitives: { attributes: Record<string, number>; indices?: number }[] }[]; nodes: { mesh?: number; matrix?: number[]; extras?: { sceneMesh?: number; instance?: number } }[] };

/** Minimal GLB reader for the bench's own export (bench/exporters/gltf.ts): float VEC3 POSITION/NORMAL, optional float VEC2 TEXCOORD_0 / TEXCOORD_1, u32 indices. Every mesh node, in node order. */
export function readGlbNodes(glb: ArrayBuffer): GlbNode[] {
  const view = new DataView(glb);
  if (view.getUint32(0, true) !== 0x46546c67) throw new Error('not a GLB');
  let offset = 12;
  let json: GlbJson | null = null;
  let bin: Uint8Array | null = null;
  while (offset + 8 <= glb.byteLength) {
    const length = view.getUint32(offset, true);
    const type = view.getUint32(offset + 4, true);
    const data = new Uint8Array(glb, offset + 8, length);
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(data));
    else if (type === 0x004e4942) bin = data;
    offset += 8 + length;
  }
  if (!json || !bin) throw new Error('GLB without JSON or BIN chunk');
  const binary = bin;
  const doc = json;
  const read = (index: number, kind: 'f32' | 'u32') => {
    const accessor = doc.accessors[index];
    if (!accessor) throw new Error(`accessor ${index} missing`);
    const bufferView = doc.bufferViews[accessor.bufferView];
    if (!bufferView || bufferView.byteStride) throw new Error('strided views are not supported');
    const components = accessor.type === 'VEC4' ? 4 : accessor.type === 'VEC3' ? 3 : accessor.type === 'VEC2' ? 2 : 1;
    const byteOffset = binary.byteOffset + (bufferView.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
    const bytes = binary.buffer.slice(byteOffset, byteOffset + accessor.count * components * 4);
    if (kind === 'f32' && accessor.componentType !== 5126) throw new Error('positions must be float');
    if (kind === 'u32' && accessor.componentType !== 5125) throw new Error('indices must be u32');
    return kind === 'f32' ? new Float32Array(bytes) : new Uint32Array(bytes);
  };
  // One decoded primitive per (mesh, primitive): the nodes that share a glTF mesh share the object (S8, V915).
  const decoded = new Map<string, GlbPrimitive>();
  const out: GlbNode[] = [];
  for (const node of doc.nodes) {
    if (node.mesh === undefined) continue;
    const primitives = doc.meshes[node.mesh]?.primitives ?? [];
    primitives.forEach((primitive, pi) => {
      const key = `${node.mesh}/${pi}`;
      let prim = decoded.get(key);
      if (!prim) {
        prim = {
          positions: read(primitive.attributes.POSITION as number, 'f32') as Float32Array,
          normals: read(primitive.attributes.NORMAL as number, 'f32') as Float32Array,
          indices: read(primitive.indices as number, 'u32') as Uint32Array,
          ...(primitive.attributes.TEXCOORD_0 !== undefined ? { uvs: read(primitive.attributes.TEXCOORD_0, 'f32') as Float32Array } : {}),
          ...(primitive.attributes.TEXCOORD_1 !== undefined ? { uvs1: read(primitive.attributes.TEXCOORD_1, 'f32') as Float32Array } : {}),
          ...(primitive.attributes.TANGENT !== undefined ? { tangents: read(primitive.attributes.TANGENT, 'f32') as Float32Array } : {}),
        };
        decoded.set(key, prim);
      }
      out.push({ prim, ...(node.matrix ? { matrix: node.matrix } : {}), ...(node.extras?.sceneMesh !== undefined ? { sceneMesh: node.extras.sceneMesh } : {}), ...(node.extras?.instance !== undefined ? { instance: node.extras.instance } : {}) });
    });
  }
  return out;
}

/** Minimal GLB reader for the bench's own export, one primitive per mesh node (world space: the exporter bakes every ordinary mesh). A node with a matrix (an instance, S8) throws: use `readGlbNodes`. */
export function readGlbMeshes(glb: ArrayBuffer): GlbPrimitive[] {
  return readGlbNodes(glb).map((n) => {
    if (n.matrix) throw new Error('mesh nodes with a matrix (instances) are not expected here: use readGlbNodes');
    return n.prim;
  });
}

/**
 * The instances of one instanced scene mesh as the kernel wants them (S8, V915): the glb's node matrices, and the local mesh with the winding the kernel needs. The file keeps the original
 * winding (glTF flips a negative-determinant node itself), the path tracer's instance transform never reads the sign, so a mirrored instance gets the mirror twin of the mesh.
 */
export function glbInstancedMesh(nodes: readonly GlbNode[], sceneMesh: number): { mesh: GlbPrimitive; matrices: number[][] } {
  const mine = nodes.filter((n) => n.sceneMesh === sceneMesh);
  if (mine.length === 0) throw new Error(`the web export has no instance nodes for scene mesh ${sceneMesh}`);
  const first = mine[0]!;
  const mirrored = determinant3(first.matrix!) < 0;
  for (const n of mine) {
    if (!n.matrix || n.prim !== first.prim) throw new Error(`scene mesh ${sceneMesh}: its instance nodes do not share one mesh`);
    if ((determinant3(n.matrix) < 0) !== mirrored) throw new Error(`scene mesh ${sceneMesh}: instances mix positive and negative determinants`);
  }
  mine.sort((a, b) => (a.instance ?? 0) - (b.instance ?? 0));
  return { mesh: mirrored ? mirrorTwin(first.prim) : first.prim, matrices: mine.map((n) => n.matrix!) };
}
