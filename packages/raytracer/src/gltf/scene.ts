/**
 * glTF 2.0 scene reader (pure, no I/O): geometry grouped by material, texture coordinates, tangents and colours, plus the textures,
 * cameras and punctual lights the file declares. `loadGltf` (load.ts) fetches a file and turns this into a scene-copy input; the bench
 * wraps it for its reference scenes (bench/scenes/gltf-scene.ts).
 *
 * Geometry policy: world space (node hierarchy baked, TRS and `matrix`), **un-welded** (3 vertices per triangle), zero-area triangles
 * dropped, mirrored transforms flip winding. Vertex normals are the flat **geometric** normal by default; `normals: 'shading'` keeps the
 * file's `NORMAL` (transformed by the inverse transpose, still un-welded; a primitive without `NORMAL` falls back to geometric).
 * Instancing is baked by default; `instancing: 'keep'` keeps a mesh that several nodes reference as one local-space mesh plus one instance per node (`GltfScene.instanced`).
 *
 * Materials: `gltfMaterialToOpenPbr` per entry of `json.materials`, plus the texture slots the scene copy has (baseColor,
 * metallic-roughness, normal, emissive; `KHR_materials_unlit` base colour textures become the emissive texture). Every other texture slot
 * is listed in `notes`, never silently dropped. `KHR_texture_transform` is applied to the uvs at load time (exact: uv' = T R S uv with the
 * spec's matrices) when the material's texture slots agree on one transform and uv set; when they do not, the first slot (base colour,
 * metallic-roughness, normal, emissive) wins and a note says so.
 */
import { compose, cross3, determinant3, multiply, transformPoint } from './math.ts';
import { gltfMaterialToOpenPbr } from './material.ts';
import type { GltfMaterialJson, GltfOpenPbrResult, GltfTextureInfo } from './material.ts';
import type { OpenPbrExtTextureKey, OpenPbrParams } from './openpbr.ts';
import { gltfLocalMatrix as localMatrix, gltfReadAccessor as readAccessor, gltfRootNodes as rootNodes } from './read.ts';
import type { GltfJson, GltfPrimitive } from './read.ts';
import { isIdentityUvTransform, uvTransformMatrix } from '../scene/texture.ts';
import type { TextureUvTransform } from '../scene/texture.ts';

type Vec3 = [number, number, number];

export type GltfNormalMode = 'geometric' | 'shading';

export interface GltfSceneOptions {
  /** Vertex normals: flat geometric (default) or the file's. */
  normals?: GltfNormalMode;
  /** Carry the material's texture coordinates (default true; only primitives whose material uses a mapped texture get any). */
  uvs?: boolean;
  /** Carry `TANGENT` (xyzw, transformed) when present, and TEXCOORD_0 on the primitives of anisotropic materials (the uv frame the references derive the tangent from). Default false. */
  tangents?: boolean;
  /** Carry `COLOR_0` as rgba when present. Default false. */
  colors?: boolean;
  /** Size of `json.images[image]` (the caller decodes or reads headers). A throw costs that texture, not the geometry: a note says so. */
  imageSize?: (image: number) => { width: number; height: number };
  /**
   * Where `KHR_texture_transform` is applied (P1.4c1). `bake` (default): to the mesh uvs at load time, one transform per material (its first texture
   * slot's); slots that disagree use the first and a note says so. `slot`: the mesh keeps the file's uvs and every texture entry carries its own
   * 2x3 matrix (`GltfTextureEntry.uvTransform`, `TextureInput.uvTransform`), so slots with different transforms are all exact; one texture used
   * with two transforms is two entries (keys `t3~1`). Slots that read different `texCoord` sets still share the first slot's set (note).
   */
  uvTransform?: 'bake' | 'slot';
  /**
   * Which uv sets a material's texture slots read (P1.4c1). `first` (default): the whole material reads the uv set of its first slot (`GltfSceneMaterial.texCoord`),
   * the mesh carries that one set, and a slot that names another set reads the first's with a note. `slot`: the mesh carries the first slot's set as `uvs` AND the
   * first other set a slot names as `uvs1` (glTF `TEXCOORD_<n>`; only for materials that need it, so other meshes are unchanged), and each texture entry says which it
   * reads (`GltfTextureEntry.texCoord`, 1 = `uvs1`); a third set falls back to the first with a note. A slot's `KHR_texture_transform` on the second set is always
   * its own matrix (the mesh's baked transform, with `uvTransform: 'bake'`, belongs to the first set). One texture read from both sets is two entries (keys `t3~1`).
   */
  uvSets?: 'first' | 'slot';
  /**
   * Meshes that several nodes reference (S8). `bake` (default): every node's triangles are transformed to world space and merged into the per-material group
   * (what the reference scenes and the Tier 1 goldens use; their bytes do not move). `keep`: such a mesh is emitted ONCE in its local space per primitive
   * (`GltfScene.instanced`, one entry per primitive and one list of node world matrices) and the path tracer's instance transform does the rest; a mesh that
   * only one node uses is still baked. An instance whose matrix mirrors (negative determinant) is paired with a MIRROR TWIN of the mesh (winding flipped,
   * tangent handedness negated, normals as authored) so front faces, glass and normal-map handedness come out as in the baked scene: the kernel does not
   * read the matrix's sign. A singular matrix (determinant 0) drops its instance. Non-uniform scale needs nothing extra: normals use the inverse transpose.
   *
   * `EXT_mesh_gpu_instancing` follows the same switch: a node that carries it places its mesh once per entry of the TRANSLATION / ROTATION / SCALE
   * accessors (each under the node's own world matrix), so `keep` gives one mesh and that many instances and `bake` writes every copy's triangles out.
   * Custom instance attributes (`_ID`, ...) are not read.
   */
  instancing?: 'bake' | 'keep';
  /**
   * Map `occlusionTexture` (issue #52, opt-in): the material gets a linear texture slot (`GltfSceneMaterial.slots.occlusionTexture`) and its `strength`
   * (`occlusionStrength`), which `gltfSceneToInput` turns into `RtMaterial.occlusionTexture` / `occlusionStrength`. Only `rtShade` with `shade.occlusion` reads them
   * (the path tracer computes occlusion itself). Default false: the map is listed as not mapped, and every other scene keeps its bytes.
   */
  occlusion?: boolean;
}

/** The four texture slots the scene copy's materials have, in the order a material's uv set is chosen. */
export const GLTF_TEXTURE_SLOTS = ['baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'emissiveTexture'] as const;
export type GltfTextureSlot = (typeof GLTF_TEXTURE_SLOTS)[number];
/**
 * The extension maps the scene copy has slots for (P1.4c5): the `OpenPbrParams` key, the glTF channel it reads and its colour space. Not here (a note says so): the clearcoat
 * normal map, the volume thickness map (a thin-wall proxy, the path tracer traces the real interior), iridescence, anisotropy, diffuse transmission, occlusion (a path tracer computes it).
 */
export const GLTF_EXT_TEXTURE_SLOTS = ['transmissionTexture', 'clearcoatTexture', 'clearcoatRoughnessTexture', 'specularTexture', 'specularColorTexture', 'sheenColorTexture', 'sheenRoughnessTexture'] as const satisfies readonly OpenPbrExtTextureKey[];
export type GltfExtTextureSlot = (typeof GLTF_EXT_TEXTURE_SLOTS)[number];
type TextureSlot = GltfTextureSlot | GltfExtTextureSlot | 'occlusionTexture';
const SRGB_SLOTS: ReadonlySet<TextureSlot> = new Set<TextureSlot>(['baseColorTexture', 'emissiveTexture', 'specularColorTexture', 'sheenColorTexture']);

export interface GltfUvTransform { offset: readonly [number, number]; rotation: number; scale: readonly [number, number] }

export interface GltfTextureEntry {
  /** Key the material parameters use (`t<texture>`, `_lin` for a linear copy). */
  key: string;
  /** glTF texture index and its image index. */
  texture: number;
  image: number;
  colorSpace: 'srgb' | 'linear';
  width: number;
  height: number;
  wrap: 'repeat' | 'clamp' | 'mirror';
  filter: 'linear' | 'nearest';
  /** `uvTransform: 'slot'` only, and only for a non-identity transform: read the texture at this 2x3 matrix applied to the mesh uv. */
  uvTransform?: TextureUvTransform;
  /** `uvSets: 'slot'` only: 1 = this entry reads the mesh's second uv set (`GltfMesh.uvs1`). Absent = the first. */
  texCoord?: 1;
}

export interface GltfSceneMaterial {
  index: number;
  name?: string;
  /** `gltfMaterialToOpenPbr` output, no texture references. */
  converted: GltfOpenPbrResult;
  /** The OpenPBR parameters with texture keys filled in. */
  params: OpenPbrParams;
  /** `GltfSceneOptions.occlusion` only: `occlusionTexture.strength` (glTF default 1) when the occlusion slot is mapped. */
  occlusionStrength?: number;
  /** Slots that carry a texture, with the glTF info they came from. */
  slots: Partial<Record<TextureSlot, { key: string; texCoord: number }>>;
  /** The uv set the material's textures read (undefined: no mapped texture) and the transform applied to it. */
  texCoord?: number;
  uvTransform?: GltfUvTransform;
  /** `uvSets: 'slot'` only: the glTF uv set some slot reads besides `texCoord` (it goes into the mesh's `uvs1`). */
  texCoord1?: number;
  notes: string[];
}

/** Un-welded world-space triangles (3 vertices each, `indices` = 0, 1, 2, ...). */
export interface GltfMesh {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  uvs?: Float32Array;
  /** `uvSets: 'slot'` only: the second uv set the material's slots read (`GltfSceneMaterial.texCoord1`), no transform applied. */
  uvs1?: Float32Array;
  /** xyzw, w = handedness. */
  tangents?: Float32Array;
  /** rgba. */
  colors?: Float32Array;
}

export interface GltfMaterialGroup {
  /** glTF material index; -1 = primitives without a material (the glTF default material). */
  materialIndex: number;
  name: string;
  mesh: GltfMesh;
  triangles: number;
  /** Node names that contributed. */
  nodes: string[];
}

/** A perspective camera (look-at form, the path tracer's `PtLookAtCamera` plus `type`). */
export interface GltfCameraDesc { type: 'perspective'; position: Vec3; target: Vec3; up: Vec3; /** Vertical, degrees. */ yFovDeg: number }
export interface GltfCamera { name: string; camera: GltfCameraDesc; aspectRatio?: number; znear: number }
/** A directional light: `direction` is the way the light travels, `irradiance` in W/m^2 (lux taken 1:1). */
export interface GltfDirectionalLight { type: 'directional'; direction: Vec3; irradiance: Vec3 }

/** A `KHR_lights_punctual` point light: world position, `intensity` = colour x candela, taken 1:1 as W/sr. */
export interface GltfPointLight { type: 'point'; position: Vec3; intensity: Vec3 }
/** A `KHR_lights_punctual` spot light: `direction` is the node's -Z axis (the way it points); angles in radians (defaults 0 and pi/4). */
export interface GltfSpotLight { type: 'spot'; position: Vec3; direction: Vec3; intensity: Vec3; innerConeAngle: number; outerConeAngle: number }
export type GltfPunctualLight = GltfPointLight | GltfSpotLight;

/** One glTF mesh primitive kept for instancing (`instancing: 'keep'`): its triangles in the mesh's local space and the node world matrices that place it. */
export interface GltfInstancedMesh {
  /** glTF mesh index and primitive index. */
  mesh: number;
  primitive: number;
  /** glTF material index; -1 = the glTF default material. */
  materialIndex: number;
  name: string;
  /** Un-welded local-space triangles (same layout as `GltfMaterialGroup.mesh`). For a mirror twin: winding flipped, tangent w negated. */
  geometry: GltfMesh;
  /** The mirror twin of the mesh: every instance has a negative-determinant matrix. */
  mirrored: boolean;
  /** Local triangles (per instance). */
  triangles: number;
  /** Node world matrices (column-major 4x4) and the names of the nodes. */
  instances: { objectToWorld: number[]; node: string }[];
}

export interface GltfScene {
  /** One per `json.materials` entry, in order. */
  materials: GltfSceneMaterial[];
  /** The glTF default material (used by primitives with no `material`), when any primitive has none. */
  defaultMaterial?: GltfSceneMaterial;
  /** Triangles by material, sorted by material index (default material last). */
  groups: GltfMaterialGroup[];
  /** `instancing: 'keep'`: meshes several nodes use, in local space with their instance matrices (empty otherwise). */
  instanced: GltfInstancedMesh[];
  textures: GltfTextureEntry[];
  cameras: GltfCamera[];
  /** `KHR_lights_punctual` directional lights (travel direction, lux taken 1:1 as W/m^2). */
  lights: GltfDirectionalLight[];
  /** `KHR_lights_punctual` point and spot lights in node order (world space, candela taken 1:1 as W/sr; `range` is ignored: it is only a hint that the light may be cut off). */
  punctual: GltfPunctualLight[];
  /** Lights not mapped (an unknown `type`, a spot with impossible cone angles): `"<type> <name>"`. */
  unsupportedLights: string[];
  extensionsUsed: string[];
  /** Whole-file notes: dropped textures per material, uv conflicts, unsupported extensions. */
  notes: string[];
  stats: { fileTriangles: number; degenerateDropped: number; triangles: number; /** Triangles stored once for instancing (`triangles` counts them once per instance). */ instancedTriangles: number; primitives: number; bounds: { min: [number, number, number]; max: [number, number, number] } };
}

// ---------------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------------

/** Growable Float32 array (3M un-welded vertices would be tens of millions of boxed numbers as `number[]`). */
class FloatBuf {
  data = new Float32Array(1024);
  length = 0;
  push(...v: number[]): void {
    if (this.length + v.length > this.data.length) {
      const next = new Float32Array(Math.max(this.data.length * 2, this.length + v.length));
      next.set(this.data.subarray(0, this.length));
      this.data = next;
    }
    for (let i = 0; i < v.length; i++) this.data[this.length++] = v[i]!;
  }
  done(): Float32Array { return this.data.slice(0, this.length); }
}

/** KHR_texture_transform: uv' = T * R * S * uv. */
export function applyGltfUvTransform(t: GltfUvTransform, u: number, v: number): [number, number] {
  const c = Math.cos(t.rotation), s = Math.sin(t.rotation);
  return [c * t.scale[0] * u + s * t.scale[1] * v + t.offset[0], -s * t.scale[0] * u + c * t.scale[1] * v + t.offset[1]];
}

const IDENTITY_UV: GltfUvTransform = { offset: [0, 0], rotation: 0, scale: [1, 1] };
const sameUv = (a: GltfUvTransform, b: GltfUvTransform): boolean => a.rotation === b.rotation && a.offset[0] === b.offset[0] && a.offset[1] === b.offset[1] && a.scale[0] === b.scale[0] && a.scale[1] === b.scale[1];

function textureUv(info: GltfTextureInfo): { texCoord: number; transform: GltfUvTransform } {
  const t = info.extensions?.['KHR_texture_transform'] as { offset?: number[]; rotation?: number; scale?: number[]; texCoord?: number } | undefined;
  return {
    texCoord: t?.texCoord ?? info.texCoord ?? 0,
    transform: t ? { offset: [t.offset?.[0] ?? 0, t.offset?.[1] ?? 0], rotation: t.rotation ?? 0, scale: [t.scale?.[0] ?? 1, t.scale?.[1] ?? 1] } : IDENTITY_UV,
  };
}

const WRAP: Record<number, 'repeat' | 'clamp' | 'mirror'> = { 10497: 'repeat', 33071: 'clamp', 33648: 'mirror' };

/** Cofactor matrix (3x3 upper-left of a column-major 4x4), sign-corrected so it equals the inverse transpose up to a positive scale. */
function normalMatrix(m: readonly number[]): number[] {
  const a = m[0]!, b = m[4]!, c = m[8]!, d = m[1]!, e = m[5]!, f = m[9]!, g = m[2]!, h = m[6]!, i = m[10]!; // rows (a b c; d e f; g h i)
  const sign = determinant3(m) < 0 ? -1 : 1;
  // row-major cofactors C(r, c)
  return [
    (e * i - f * h) * sign, (f * g - d * i) * sign, (d * h - e * g) * sign,
    (c * h - b * i) * sign, (a * i - c * g) * sign, (b * g - a * h) * sign,
    (b * f - c * e) * sign, (c * d - a * f) * sign, (a * e - b * d) * sign,
  ];
}

// ---------------------------------------------------------------------------------------------------------------
// materials and textures
// ---------------------------------------------------------------------------------------------------------------

function buildMaterials(json: GltfJson, imageSize: GltfSceneOptions['imageSize'], notes: string[], uvMode: 'bake' | 'slot', setMode: 'first' | 'slot', occlusion = false): { materials: GltfSceneMaterial[]; defaultMaterial: GltfSceneMaterial; textures: GltfTextureEntry[] } {
  const textures: GltfTextureEntry[] = [];
  const textureKey = new Map<string, GltfTextureEntry>();
  const imageSizeCache = new Map<number, { width: number; height: number }>();
  const entry = (texture: number, colorSpace: 'srgb' | 'linear', owner: string, uvMatrix?: TextureUvTransform, set1 = false): GltfTextureEntry | undefined => {
    const k = `${texture}:${colorSpace}${uvMatrix || set1 ? `:${uvMatrix ? uvMatrix.join(',') : ''}${set1 ? '@1' : ''}` : ''}`;
    const have = textureKey.get(k);
    if (have) return have;
    const tex = json.textures?.[texture];
    if (!tex || tex.source === undefined) { notes.push(`${owner}: texture ${texture} has no image source (extension-only formats such as KTX2/WebP are not decoded)`); return undefined; }
    if (!imageSizeCache.has(tex.source)) {
      try {
        if (!imageSize) throw new Error('no image size callback');
        imageSizeCache.set(tex.source, imageSize(tex.source));
      } catch (error) {
        // An image that cannot be read (not downloaded, unsupported format) costs the texture, not the geometry.
        notes.push(`${owner}: image ${tex.source} cannot be read (${(error as Error).message}); the texture slot is dropped`);
        return undefined;
      }
    }
    const size = imageSizeCache.get(tex.source)!;
    const sampler = tex.sampler !== undefined ? json.samplers?.[tex.sampler] : undefined;
    const wrapS = WRAP[sampler?.wrapS ?? 10497] ?? 'repeat', wrapT = WRAP[sampler?.wrapT ?? 10497] ?? 'repeat';
    if (wrapS !== wrapT) notes.push(`${owner}: texture ${texture} wraps ${wrapS}/${wrapT} (S/T); the scene description has one wrap, S is used`);
    // A second use of the same image with another transform or uv set is its own entry (also when the first use has none): the key says which (`t3~1`), in order of first use.
    const variant = [...textureKey.keys()].filter((q) => q === `${texture}:${colorSpace}` || q.startsWith(`${texture}:${colorSpace}:`)).length;
    const e: GltfTextureEntry = {
      key: `t${texture}${colorSpace === 'linear' ? '_lin' : ''}${variant > 0 ? `~${variant}` : ''}`, texture, image: tex.source, colorSpace, width: size.width, height: size.height,
      wrap: wrapS, filter: sampler?.magFilter === 9728 ? 'nearest' : 'linear', ...(uvMatrix ? { uvTransform: uvMatrix } : {}), ...(set1 ? { texCoord: 1 as const } : {}),
    };
    textureKey.set(k, e);
    textures.push(e);
    return e;
  };

  const convert = (m: GltfMaterialJson, index: number, converted: GltfOpenPbrResult): GltfSceneMaterial => {
    const owner = `material ${index}${m.name ? ` '${m.name}'` : ''}`;
    const mNotes = [...converted.notes];
    const pmr = m.pbrMetallicRoughness ?? {};
    const unlit = !!m.extensions?.['KHR_materials_unlit'];
    const infos: [TextureSlot, GltfTextureInfo | undefined][] = [
      ['baseColorTexture', pmr.baseColorTexture], ['metallicRoughnessTexture', pmr.metallicRoughnessTexture], ['normalTexture', m.normalTexture], ['emissiveTexture', m.emissiveTexture],
    ];
    const ext = m.extensions;
    infos.push(
      ['transmissionTexture', ext?.KHR_materials_transmission?.transmissionTexture], ['clearcoatTexture', ext?.KHR_materials_clearcoat?.clearcoatTexture], ['clearcoatRoughnessTexture', ext?.KHR_materials_clearcoat?.clearcoatRoughnessTexture],
      ['specularTexture', ext?.KHR_materials_specular?.specularTexture], ['specularColorTexture', ext?.KHR_materials_specular?.specularColorTexture],
      ['sheenColorTexture', ext?.KHR_materials_sheen?.sheenColorTexture], ['sheenRoughnessTexture', ext?.KHR_materials_sheen?.sheenRoughnessTexture],
    );
    // Issue #52 (opt-in): the occlusion map, last so it never decides the material's uv set.
    if (occlusion) infos.push(['occlusionTexture', m.occlusionTexture]);
    const slots: GltfSceneMaterial['slots'] = {};
    const used: { slot: TextureSlot; texCoord: number; transform: GltfUvTransform; set1: boolean }[] = [];
    // uvSets 'slot': the first slot's set is the mesh's `uvs`, the first other set a slot names its `uvs1`.
    const wanted = infos.filter(([, info]) => !!info).map(([, info]) => textureUv(info!).texCoord);
    const primary = wanted[0];
    const secondary = setMode === 'slot' ? wanted.find((t) => t !== primary) : undefined;
    for (const [slot, info] of infos) {
      if (!info) continue;
      // Unlit: the base colour texture is the displayed colour, i.e. the emission (gltf-openpbr.ts maps the factor the same way).
      const target: TextureSlot = unlit && slot === 'baseColorTexture' ? 'emissiveTexture' : slot;
      const uv = textureUv(info);
      const set1 = secondary !== undefined && uv.texCoord === secondary;
      const matrix = (uvMode === 'slot' || set1) && !sameUv(uv.transform, IDENTITY_UV) ? uvTransformMatrix(uv.transform.offset as [number, number], uv.transform.rotation, uv.transform.scale as [number, number]) : undefined;
      const e = entry(info.index, SRGB_SLOTS.has(target) ? 'srgb' : 'linear', owner, matrix && !isIdentityUvTransform(matrix) ? matrix : undefined, set1);
      if (!e) continue;
      slots[target] = { key: e.key, texCoord: uv.texCoord };
      used.push({ slot: target, ...uv, set1 });
    }
    const out: GltfSceneMaterial = { index, ...(m.name !== undefined ? { name: m.name } : {}), converted, params: { ...converted.params }, slots, notes: mNotes };
    for (const slot of [...GLTF_TEXTURE_SLOTS, ...GLTF_EXT_TEXTURE_SLOTS]) if (slots[slot]) out.params[slot] = slots[slot]!.key;
    if (slots.occlusionTexture) out.occlusionStrength = m.occlusionTexture?.strength ?? 1;
    if (used.length > 0) {
      const first = used[0]!;
      out.texCoord = setMode === 'slot' ? (primary as number) : first.texCoord;
      if (secondary !== undefined) out.texCoord1 = secondary;
      const firstPrimary = used.find((u) => !u.set1) ?? first;
      if (uvMode === 'bake') out.uvTransform = firstPrimary.transform;
      const conflict = used.find((u) => (setMode === 'slot' ? !u.set1 && u.texCoord !== firstPrimary.texCoord : u.texCoord !== first.texCoord) || (uvMode === 'bake' && !u.set1 && !sameUv(u.transform, firstPrimary.transform)));
      if (conflict) mNotes.push(`textures read different uv sets${uvMode === 'bake' ? ' or transforms' : ''} (${firstPrimary.slot} vs ${conflict.slot}): the scene copy has ${setMode === 'slot' ? 'two uv sets' : 'one uv set'} per mesh, ${firstPrimary.slot}'s is used`);
    }
    // Texture slots that have no scene-copy slot: report, never silently drop.
    const mapped = new Set<string>([...GLTF_TEXTURE_SLOTS, ...GLTF_EXT_TEXTURE_SLOTS, ...(occlusion ? ['occlusionTexture'] : [])]);
    const dropped = converted.textures.filter((t) => !mapped.has(t));
    if (dropped.length) mNotes.push(`texture slots not mapped (no scene-copy slot): ${dropped.join(', ')}`);
    return out;
  };

  const materials = (json.materials ?? []).map((m, i) => convert(m, i, gltfMaterialToOpenPbr(m)));
  const defaultJson: GltfMaterialJson = { name: 'glTF default material' };
  const defaultMaterial = convert(defaultJson, -1, gltfMaterialToOpenPbr(defaultJson));
  return { materials, defaultMaterial, textures };
}

// ---------------------------------------------------------------------------------------------------------------
// the loader
// ---------------------------------------------------------------------------------------------------------------

interface Group { bufs: { pos: FloatBuf; nor: FloatBuf; uv: FloatBuf; uv1: FloatBuf; tan: FloatBuf; col: FloatBuf }; triangles: number; nodes: Set<string>; hasUv: boolean; hasUv1: boolean; hasTan: boolean; hasCol: boolean }

/** Groups of triangles by material plus materials, textures, cameras and lights of a parsed glTF. `buffers[i]` holds `json.buffers[i]`. */
export function gltfSceneFromJson(json: GltfJson, buffers: readonly Uint8Array[], opts: GltfSceneOptions = {}): GltfScene {
  const normalsMode = opts.normals ?? 'geometric', wantUv = opts.uvs ?? true;
  const meshes = json.meshes ?? [], nodes = json.nodes ?? [];
  const notes: string[] = [];
  const { materials, defaultMaterial, textures } = buildMaterials(json, opts.imageSize, notes, opts.uvTransform ?? 'bake', opts.uvSets ?? 'first', opts.occlusion ?? false);
  const lightDefs = json.extensions?.KHR_lights_punctual?.lights ?? [];
  const groups = new Map<number, Group>();
  const emptyGroup = (): Group => ({ bufs: { pos: new FloatBuf(), nor: new FloatBuf(), uv: new FloatBuf(), uv1: new FloatBuf(), tan: new FloatBuf(), col: new FloatBuf() }, triangles: 0, nodes: new Set(), hasUv: false, hasUv1: false, hasTan: false, hasCol: false });
  const usedInstancedMaterial = new Set<number>();
  const group = (m: number): Group => {
    let g = groups.get(m);
    if (!g) groups.set(m, g = emptyGroup());
    return g;
  };
  const cameras: GltfCamera[] = [], lights: GltfDirectionalLight[] = [], punctual: GltfPunctualLight[] = [], unsupportedLights: string[] = [];
  let fileTriangles = 0, degenerate = 0, primitives = 0;
  const min: [number, number, number] = [Infinity, Infinity, Infinity], max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  const cache = new Map<string, Float64Array>();
  const read = (a: number): Float64Array => {
    let v = cache.get(String(a));
    if (!v) { v = readAccessor(json, buffers, a); if (cache.size > 64) cache.clear(); cache.set(String(a), v); }
    return v;
  };

  /**
   * Appends the triangles of one primitive, transformed by `world`, to `g`. `local` = a mesh kept for instancing: `world` is the identity, nothing is
   * counted in the file statistics or the bounds, and `mirrorOverride` (a mirror twin, see `instancing`) flips the winding and the tangent handedness
   * as a negative-determinant `world` would.
   */
  const emitPrimitive = (prim: GltfPrimitive, world: readonly number[], nodeName: string, g: Group, local: boolean, mirrorOverride?: boolean): void => {
    const mirror = mirrorOverride ?? determinant3(world) < 0;
    const nm = normalMatrix(world);
    const mode = prim.mode ?? 4;
    if (mode !== 4) throw new Error(`primitive mode ${mode} is not triangles (only mode 4 is supported)`);
    const mi = prim.material ?? -1;
    const sm = mi >= 0 ? materials[mi] : defaultMaterial;
    if (!sm) throw new Error(`primitive uses material ${mi}, which does not exist`);
    g.nodes.add(nodeName);
    const p = read(prim.attributes['POSITION']!);
    const idx = prim.indices !== undefined ? read(prim.indices) : Array.from({ length: p.length / 3 }, (_, i) => i);
    const useShading = normalsMode === 'shading' && prim.attributes['NORMAL'] !== undefined;
    const nIn = useShading ? read(prim.attributes['NORMAL']!) : undefined;
    // An anisotropic material (P2.26) with `tangents` on also carries TEXCOORD_0: pbrt and Mitsuba take the GGX axis from dp/du of the mesh uvs.
    const uvSlot = sm.texCoord ?? (opts.tangents && (sm.params.specularRoughnessAnisotropy ?? 0) > 0 ? 0 : undefined);
    const uvAttr = wantUv && uvSlot !== undefined ? prim.attributes[`TEXCOORD_${uvSlot}`] : undefined;
    if (wantUv && uvSlot !== undefined && uvAttr === undefined) notes.push(`material ${mi}: primitive of '${nodeName}' lacks TEXCOORD_${uvSlot}; uvs are zero`);
    const uvIn = uvAttr !== undefined ? read(uvAttr) : undefined;
    const emitUv = wantUv && uvSlot !== undefined;
    const uv1Slot = wantUv ? sm.texCoord1 : undefined;
    const uv1Attr = uv1Slot !== undefined ? prim.attributes[`TEXCOORD_${uv1Slot}`] : undefined;
    if (uv1Slot !== undefined && uv1Attr === undefined) notes.push(`material ${mi}: primitive of '${nodeName}' lacks TEXCOORD_${uv1Slot}; its second uv set is zero`);
    const uv1In = uv1Attr !== undefined ? read(uv1Attr) : undefined;
    const tanIn = opts.tangents && prim.attributes['TANGENT'] !== undefined ? read(prim.attributes['TANGENT']!) : undefined;
    const colIn = opts.colors && prim.attributes['COLOR_0'] !== undefined ? read(prim.attributes['COLOR_0']!) : undefined;
    const colN = colIn ? (json.accessors![prim.attributes['COLOR_0']!]!.type === 'VEC3' ? 3 : 4) : 0;
    const handed = mirror ? -1 : 1;
    // A mirror twin of a local mesh stores the OUTWARD normal of the original winding: the flipped winding makes its own cross product point inward in local space.
    const flat = local && mirror ? -1 : 1;
    for (let t = 0; t + 2 < idx.length; t += 3) {
      if (!local) fileTriangles++;
      const order = mirror ? [0, 2, 1] : [0, 1, 2];
      const vi = order.map((k) => idx[t + k]!);
      const v = vi.map((i) => transformPoint(world, [p[i * 3]!, p[i * 3 + 1]!, p[i * 3 + 2]!]));
      const f = v.map((q) => q.map(Math.fround) as unknown as Vec3);
      const e1: Vec3 = [f[1]![0] - f[0]![0], f[1]![1] - f[0]![1], f[1]![2] - f[0]![2]];
      const e2: Vec3 = [f[2]![0] - f[0]![0], f[2]![1] - f[0]![1], f[2]![2] - f[0]![2]];
      const c = cross3(e1, e2);
      const len = Math.hypot(c[0], c[1], c[2]);
      if (!(len > 0)) { if (!local) degenerate++; continue; }
      g.triangles++;
      for (let k = 0; k < 3; k++) {
        const q = f[k]!, i = vi[k]!;
        g.bufs.pos.push(q[0], q[1], q[2]);
        if (nIn) {
          const nx = nIn[i * 3]!, ny = nIn[i * 3 + 1]!, nz = nIn[i * 3 + 2]!;
          const x = nm[0]! * nx + nm[1]! * ny + nm[2]! * nz, y = nm[3]! * nx + nm[4]! * ny + nm[5]! * nz, z = nm[6]! * nx + nm[7]! * ny + nm[8]! * nz;
          const l = Math.hypot(x, y, z);
          if (l > 0) g.bufs.nor.push(x / l, y / l, z / l); else g.bufs.nor.push((flat * c[0]) / len, (flat * c[1]) / len, (flat * c[2]) / len);
        } else g.bufs.nor.push((flat * c[0]) / len, (flat * c[1]) / len, (flat * c[2]) / len);
        if (!local) for (let a = 0; a < 3; a++) { min[a] = Math.min(min[a]!, q[a]!); max[a] = Math.max(max[a]!, q[a]!); }
        if (emitUv) {
          g.hasUv = true;
          if (uvIn) {
            let u = uvIn[i * 2]!, w = uvIn[i * 2 + 1]!;
            if (sm.uvTransform && sm.uvTransform !== IDENTITY_UV) [u, w] = applyGltfUvTransform(sm.uvTransform, u, w);
            g.bufs.uv.push(u, w);
          } else g.bufs.uv.push(0, 0);
        }
        if (uv1Slot !== undefined) {
          g.hasUv1 = true;
          if (uv1In) g.bufs.uv1.push(uv1In[i * 2]!, uv1In[i * 2 + 1]!); else g.bufs.uv1.push(0, 0);
        }
        if (tanIn) {
          g.hasTan = true;
          const tx = tanIn[i * 4]!, ty = tanIn[i * 4 + 1]!, tz = tanIn[i * 4 + 2]!, tw = tanIn[i * 4 + 3]!;
          const x = world[0]! * tx + world[4]! * ty + world[8]! * tz, y = world[1]! * tx + world[5]! * ty + world[9]! * tz, z = world[2]! * tx + world[6]! * ty + world[10]! * tz;
          const l = Math.hypot(x, y, z) || 1;
          g.bufs.tan.push(x / l, y / l, z / l, tw * handed);
        }
        if (colIn) {
          g.hasCol = true;
          g.bufs.col.push(colIn[i * colN]!, colIn[i * colN + 1]!, colIn[i * colN + 2]!, colN === 4 ? colIn[i * 4 + 3]! : 1);
        }
      }
    }
  };

  // Instancing: how many nodes use each mesh (only counted when kept), and the world matrices of the uses of the shared ones.
  const keepInstances = opts.instancing === 'keep';
  const meshUses = new Map<number, number>();
  const instancedUses = new Map<number, { world: number[]; nodeName: string }[]>();
  /**
   * `EXT_mesh_gpu_instancing` on a node: how many copies its accessors hold (null without the extension), and their world matrices
   * (node world x T R S of each copy; a missing attribute is the identity part, a quantised rotation is normalised).
   */
  const gpuInstanceAttributes = (node: (typeof nodes)[number]): { count: number; attributes: Record<string, number> } | null => {
    const ext = node.extensions?.['EXT_mesh_gpu_instancing'] as { attributes?: Record<string, number> } | undefined;
    if (!ext || node.mesh === undefined) return null;
    const attributes = ext.attributes ?? {};
    const counts = (['TRANSLATION', 'ROTATION', 'SCALE'] as const).filter((k) => attributes[k] !== undefined).map((k) => {
      const a = json.accessors?.[attributes[k]!];
      if (!a) throw new Error(`EXT_mesh_gpu_instancing: accessor ${attributes[k]} (${k}) missing`);
      return a.count;
    });
    if (!counts.length) return { count: 0, attributes };
    if (counts.some((c) => c !== counts[0])) throw new Error(`EXT_mesh_gpu_instancing: instance attributes have different counts (${counts.join(', ')})`);
    return { count: counts[0]!, attributes };
  };
  const gpuInstanceMatrices = (world: readonly number[], gpu: { count: number; attributes: Record<string, number> }): number[][] => {
    const t = gpu.attributes['TRANSLATION'] !== undefined ? read(gpu.attributes['TRANSLATION']) : undefined;
    const r = gpu.attributes['ROTATION'] !== undefined ? read(gpu.attributes['ROTATION']) : undefined;
    const s = gpu.attributes['SCALE'] !== undefined ? read(gpu.attributes['SCALE']) : undefined;
    const out: number[][] = [];
    for (let i = 0; i < gpu.count; i++) {
      let rotation: number[] | undefined;
      if (r) {
        const q = [r[i * 4]!, r[i * 4 + 1]!, r[i * 4 + 2]!, r[i * 4 + 3]!], l = Math.hypot(q[0]!, q[1]!, q[2]!, q[3]!);
        rotation = l > 0 ? q.map((v) => v / l) : [0, 0, 0, 1];
      }
      out.push(multiply(world, localMatrix({
        ...(t ? { translation: [t[i * 3]!, t[i * 3 + 1]!, t[i * 3 + 2]!] } : {}), ...(rotation ? { rotation } : {}), ...(s ? { scale: [s[i * 3]!, s[i * 3 + 1]!, s[i * 3 + 2]!] } : {}),
      })));
    }
    return out;
  };

  if (keepInstances) {
    const count = (ni: number, depth: number): void => {
      if (depth > 64) throw new Error('glTF node hierarchy too deep (cycle?)');
      const n = nodes[ni];
      if (!n) throw new Error(`node ${ni} missing`);
      if (n.mesh !== undefined) meshUses.set(n.mesh, (meshUses.get(n.mesh) ?? 0) + (gpuInstanceAttributes(n)?.count ?? 1));
      for (const c of n.children ?? []) count(c, depth + 1);
    };
    for (const r of rootNodes(json)) count(r, 0);
  }

  let gpuInstanceCopies = 0;
  const visit = (ni: number, parent: readonly number[], depth: number): void => {
    if (depth > 64) throw new Error('glTF node hierarchy too deep (cycle?)');
    const node = nodes[ni];
    if (!node) throw new Error(`node ${ni} missing`);
    const world = multiply(parent, localMatrix(node));
    const nodeName = node.name ?? `node${ni}`;
    if (node.camera !== undefined) {
      const c = json.cameras?.[node.camera];
      if (c?.type === 'perspective' && c.perspective) {
        const fwd = [-world[8]!, -world[9]!, -world[10]!], len = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!) || 1;
        const upv = [world[4]!, world[5]!, world[6]!], ul = Math.hypot(upv[0]!, upv[1]!, upv[2]!) || 1;
        const pos: Vec3 = [world[12]!, world[13]!, world[14]!];
        cameras.push({
          name: c.name ?? nodeName,
          camera: { type: 'perspective', position: pos, target: [pos[0] + fwd[0]! / len, pos[1] + fwd[1]! / len, pos[2] + fwd[2]! / len], up: [upv[0]! / ul, upv[1]! / ul, upv[2]! / ul], yFovDeg: (c.perspective.yfov * 180) / Math.PI },
          ...(c.perspective.aspectRatio !== undefined ? { aspectRatio: c.perspective.aspectRatio } : {}), znear: c.perspective.znear,
        });
      } else if (c) notes.push(`camera '${c.name ?? nodeName}' is ${c.type}: only perspective cameras are read`);
    }
    const lightRef = node.extensions?.KHR_lights_punctual;
    if (lightRef) {
      const l = lightDefs[lightRef.light];
      if (l?.type === 'directional') {
        const d = [-world[8]!, -world[9]!, -world[10]!], len = Math.hypot(d[0]!, d[1]!, d[2]!) || 1;
        const c = l.color ?? [1, 1, 1], lux = l.intensity ?? 1;
        lights.push({ type: 'directional', direction: [d[0]! / len, d[1]! / len, d[2]! / len], irradiance: [c[0]! * lux, c[1]! * lux, c[2]! * lux] });
      } else if (l?.type === 'point' || l?.type === 'spot') {
        const c = l.color ?? [1, 1, 1], cd = l.intensity ?? 1;
        const position: Vec3 = [world[12]!, world[13]!, world[14]!], intensity: Vec3 = [c[0]! * cd, c[1]! * cd, c[2]! * cd];
        if (l.type === 'point') punctual.push({ type: 'point', position, intensity });
        else {
          const d = [-world[8]!, -world[9]!, -world[10]!], len = Math.hypot(d[0]!, d[1]!, d[2]!) || 1;
          const inner = l.spot?.innerConeAngle ?? 0, outer = l.spot?.outerConeAngle ?? Math.PI / 4;
          if (!(outer > 0 && outer <= Math.PI / 2 && inner >= 0 && inner < outer)) unsupportedLights.push(`spot ${l.name ?? nodeName} (cone angles ${inner}, ${outer}: need 0 <= inner < outer <= pi/2)`);
          else punctual.push({ type: 'spot', position, direction: [d[0]! / len, d[1]! / len, d[2]! / len], intensity, innerConeAngle: inner, outerConeAngle: outer });
        }
        if (l.range !== undefined) notes.push(`${l.type} light '${l.name ?? nodeName}': range ${l.range} ignored (physical inverse-square falloff, no cutoff)`);
      } else unsupportedLights.push(`${l?.type ?? 'unknown'} ${l?.name ?? nodeName}`);
    }
    if (node.mesh !== undefined) {
      // One placement per node, or one per copy of an EXT_mesh_gpu_instancing node.
      const gpu = gpuInstanceAttributes(node);
      const placements = gpu ? gpuInstanceMatrices(world, gpu).map((m, i) => ({ world: m, nodeName: `${nodeName}[${i}]` })) : [{ world, nodeName }];
      if (gpu) gpuInstanceCopies += gpu.count;
      if (keepInstances && (meshUses.get(node.mesh) ?? 0) >= 2) {
        // Kept for instancing: the world matrices are recorded, the geometry is emitted once after the walk.
        const list = instancedUses.get(node.mesh) ?? [];
        instancedUses.set(node.mesh, list);
        list.push(...placements);
      } else {
        for (const p of placements) {
          for (const prim of meshes[node.mesh]!.primitives) {
            primitives++;
            emitPrimitive(prim, p.world, p.nodeName, group(prim.material ?? -1), false);
          }
        }
      }
    }
    for (const c of node.children ?? []) visit(c, world, depth + 1);
  };
  for (const r of rootNodes(json)) visit(r, compose(), 0);

  // Kept meshes: one local-space mesh per primitive (and per handedness of its instances), bounds from the transformed vertices.
  const instanced: GltfInstancedMesh[] = [];
  let instancedStored = 0, instancedExpanded = 0, droppedSingular = 0;
  const identityM = compose();
  for (const [mi, uses] of instancedUses) {
    const prims = meshes[mi]!.primitives;
    const usable = uses.filter((u) => { const ok = determinant3(u.world) !== 0; if (!ok) droppedSingular++; return ok; });
    prims.forEach((prim, pi) => {
      for (const mirrored of [false, true]) {
        const these = usable.filter((u) => (determinant3(u.world) < 0) === mirrored);
        if (!these.length) continue;
        const material = prim.material ?? -1;
        const g = emptyGroup();
        emitPrimitive(prim, identityM, these[0]!.nodeName, g, true, mirrored);
        const nv = g.bufs.pos.length / 3;
        const fileTris = Math.floor((prim.indices !== undefined ? read(prim.indices).length : read(prim.attributes['POSITION']!).length / 3) / 3);
        if (!nv) { primitives += these.length; fileTriangles += fileTris * these.length; degenerate += fileTris * these.length; continue; }
        const indices = new Uint32Array(nv);
        for (let i = 0; i < nv; i++) indices[i] = i;
        const geometry: GltfMesh = { positions: g.bufs.pos.done(), normals: g.bufs.nor.done(), indices };
        if (g.hasUv && g.bufs.uv.length === nv * 2) geometry.uvs = g.bufs.uv.done();
        if (g.hasUv1 && g.bufs.uv1.length === nv * 2) geometry.uvs1 = g.bufs.uv1.done();
        if (g.hasTan && g.bufs.tan.length === nv * 4) geometry.tangents = g.bufs.tan.done();
        if (g.hasCol && g.bufs.col.length === nv * 4) geometry.colors = g.bufs.col.done();
        const tris = nv / 3;
        primitives += these.length;
        fileTriangles += fileTris * these.length;
        degenerate += (fileTris - tris) * these.length;
        instancedStored += tris;
        instancedExpanded += tris * these.length;
        for (const u of these) {
          for (let v = 0; v < geometry.positions.length; v += 3) {
            const q = transformPoint(u.world, [geometry.positions[v]!, geometry.positions[v + 1]!, geometry.positions[v + 2]!]);
            for (let a = 0; a < 3; a++) { const f = Math.fround(q[a]!); min[a] = Math.min(min[a]!, f); max[a] = Math.max(max[a]!, f); }
          }
        }
        instanced.push({
          mesh: mi, primitive: pi, materialIndex: material, name: `${meshes[mi]!.name ?? `mesh${mi}`}${prims.length > 1 ? `#${pi}` : ''}${mirrored ? ' (mirrored)' : ''}`, geometry, mirrored, triangles: tris,
          instances: these.map((u) => ({ objectToWorld: u.world, node: u.nodeName })),
        });
        usedInstancedMaterial.add(material);
      }
    });
  }
  if (gpuInstanceCopies && !keepInstances) notes.push(`EXT_mesh_gpu_instancing: ${gpuInstanceCopies} copies baked into the material groups (instancing: 'keep' stores each mesh once)`);
  if (droppedSingular) notes.push(`${droppedSingular} instance${droppedSingular === 1 ? '' : 's'} with a singular matrix (determinant 0) dropped`);

  const out: GltfMaterialGroup[] = [...groups.entries()]
    .sort(([a], [b]) => (a < 0 ? Infinity : a) - (b < 0 ? Infinity : b))
    .map(([mi, g]) => {
      const nv = g.bufs.pos.length / 3;
      const indices = new Uint32Array(nv);
      for (let i = 0; i < nv; i++) indices[i] = i;
      const mesh: GltfMesh = { positions: g.bufs.pos.done(), normals: g.bufs.nor.done(), indices };
      if (g.hasUv && g.bufs.uv.length === nv * 2) mesh.uvs = g.bufs.uv.done();
      if (g.hasUv1 && g.bufs.uv1.length === nv * 2) mesh.uvs1 = g.bufs.uv1.done();
      if (g.hasTan && g.bufs.tan.length === nv * 4) mesh.tangents = g.bufs.tan.done();
      if (g.hasCol && g.bufs.col.length === nv * 4) mesh.colors = g.bufs.col.done();
      return { materialIndex: mi, name: mi >= 0 ? (materials[mi]?.name ?? `material${mi}`) : 'glTF default material', mesh, triangles: g.triangles, nodes: [...g.nodes] };
    });

  for (const m of materials) for (const n of m.notes) if (/not mapped|different uv/.test(n)) notes.push(`material ${m.index}${m.name ? ` '${m.name}'` : ''}: ${n}`);
  const usedDefault = groups.has(-1) || usedInstancedMaterial.has(-1);
  const unsupportedExt = (json.extensionsUsed ?? []).filter((e) => !/^KHR_(materials_(ior|specular|transmission|volume|clearcoat|sheen|iridescence|anisotropy|emissive_strength|dispersion|diffuse_transmission|unlit)|lights_punctual|texture_transform)$|^KHR_mesh_quantization$|^EXT_mesh_gpu_instancing$/.test(e));
  if (unsupportedExt.length) notes.push(`extensions not read: ${unsupportedExt.join(', ')}`);
  return {
    materials, ...(usedDefault ? { defaultMaterial } : {}), groups: out, instanced, textures, cameras, lights, punctual, unsupportedLights, extensionsUsed: json.extensionsUsed ?? [], notes,
    stats: { fileTriangles, degenerateDropped: degenerate, triangles: out.reduce((s, g) => s + g.triangles, 0) + instancedExpanded, instancedTriangles: instancedStored, primitives, bounds: { min, max } },
  };
}
