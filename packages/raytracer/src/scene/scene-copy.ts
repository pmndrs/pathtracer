/**
 * The scene copy (D4): what the GPU needs beyond bvh's trees to shade a hit. Built from the same inputs as bvh's
 * `buildTraceScene` (meshes with optional per-triangle materials, instances with a material and transform) plus a material
 * list, a sun and an environment. Two storage buffers (`SCENE_COPY_STORAGE_BUFFERS`): the table and the data (layout in
 * constants.ts).
 *
 * Contents:
 *  - the surface section `rtSurface` reads (instance transforms, mesh records, indices, vertex attributes): the layout of
 *    the slice-1 `SurfaceTable` (trace/surface-table.ts) moved into the scene copy, so the old stand-in and this share one
 *    CPU decode (`readSurfaceFromTable`) and one WGSL body;
 *  - the material table (material.ts);
 *  - the light table with its alias table (lights.ts), the sun and the environment, and the triangle -> light map.
 *
 * Provenance: the table-with-header + fixed-size records design, the "none" sentinel, and the content fingerprint follow
 * webgpu-ddgi's platform scene copy (`packages/ddgi-core/src/platform/scene/`, MIT, same author); `ContentHasher` is adapted
 * from its `scene-fingerprint.ts`. The records themselves are new (OpenPBR subset, emissive-triangle lights with alias
 * sampling); ddgi's GPU mesh packing and texture store are not taken; its change-log idea is `updateSceneCopy` (scene-update.ts, P1.4b).
 *
 * Everything is CPU code run in Node: the unit tests read the packed words back with the same twins the GPU check uses.
 */
import { buildSurfaceTable, type SurfaceHitInput, type SurfaceInstanceInput, type SurfaceLayout, type SurfaceMeshInput, type SurfaceTable, type SurfaceTableOptions } from '../trace/surface-table.ts';
import { SURFACE_TABLE } from '../trace/constants.ts';
import { BVH_MAX_MATERIAL } from '../contract/ray.ts';
import {
  EXT_TEXTURE_FIELDS,
  EXT_TEXTURE_SPACE,
  EXT_TEXTURE_VEC4S,
  OCCLUSION_TABLE_VEC4S,
  INSTANCE_LIGHT,
  LIGHT_MAP_MODE,
  LIGHT_RECORD_VEC4S,
  PACKED_HEADER,
  PACKED_HEADER_VEC4S,
  PACKED_TABLE_BASE_VEC4S,
  SCENE_COPY_STORAGE_BUFFERS,
  SCENE_COPY_VERSION,
  SCENE_FLAG,
  SCENE_HEADER,
  SCENE_HEADER_VEC4S,
  SCENE_NONE,
  TEXTURE_SLOT_NONE,
} from './constants.ts';
import {
  buildAliasTable,
  lightSelectionWeights,
  DEFAULT_LIGHT_SELECTION,
  type LightSelection,
  buildTriangleLights,
  type TriangleLightResult,
  makeEnvironment,
  makeSun,
  makePunctualLight,
  type PunctualLightInput,
  packLight,
  unpackLight,
  worldTriangle,
  type AliasTable,
  type EnvironmentInput,
  type RtEnvironmentLight,
  type RtLight,
  type SunInput,
  type UnpackedLight,
} from './lights.ts';
import { buildEnvMapTable, envMapMean, type EnvMapTable, type EnvSampler } from './env-map.ts';
import { TEXTURED_EMITTER_DEFAULT_GRID, type TexturedEmitters } from './textured-emitter.ts';
import { MATERIAL_RECORD_VEC4S, MATERIAL_RECORD_WORDS, createMaterial, defaultMaterial, f32Bits, packMaterialExt, packMaterialOcclusion, packMaterialTable, unpackMaterial, unpackMaterialExt, unpackMaterialOcclusion, usesExtTextures, usesOcclusion, type RtMaterial, type RtMaterialInput } from './material.ts';
import { buildSceneTextures, textureRecordVec4s, packTextureSlot, textureLayoutOf, type SceneTextures, type TextureSlot, type TextureColorSpace, type TextureInput, type TextureLayout, type TextureOptions } from './texture.ts';
import { LIGHT_GRID_HEADER_VEC4S, buildLightGrid, packLightGridHeader, type LightGrid, type LightGridOptions } from './light-grid.ts';
import { buildLightTree, lightTreeVec4s, packLightTree, type LightTree } from './light-tree.ts';
import { buildGuideTable, guideTableVec4s, packGuideTable, type GuideTable } from './light-guide.ts';

export interface SceneCopyMesh extends SurfaceMeshInput {
  /** bvh's per-triangle materials (by original triangle number; 0xffff = none, then the instance's applies). */
  triangleMaterials?: ArrayLike<number> | null;
}

/** The part of bvh's `TraceSceneInstance` the scene copy reads. */
export interface SceneCopyInstance extends SurfaceInstanceInput {
  /** bvh material (0-65534) of the instance; omit for none. */
  material?: number;
  /** Default true. */
  visible?: boolean;
  /** The bvh instance mask (0-255). Not used by the scene copy; carried so one instance list can feed both bvh and the copy. */
  mask?: number;
}

export interface SceneCopyOptions {
  /** Surface data options: `normals`, `uvs`, `positions` (see `SurfaceTableOptions`). */
  surface?: SurfaceTableOptions;
  /** Multiplies the sun's power in the light-selection weights. Default 1 (see lights.ts for the power formulas). */
  sunPowerScale?: number;
  /** Multiplies the environment's power in the light-selection weights. Default 1. */
  envPowerScale?: number;
  /**
   * How the environment map is sampled (P2.8a): `cdf` (default, the layout every kernel reads), `alias2d` or `aliasHier` append alias tables
   * to the map's data. The kernel must be compiled with the same `envSampler` (`rtLightSampleWgsl`). Changes noise and speed, never the pdf.
   */
  envSampler?: EnvSampler;
  /** Which weights the light alias table is built from (P1.4f): `pbrt` (default, D22), `power`, `kind`, `{ capped: share }`; `tree` (P2.35) adds a light tree for the area lights (needs `integrator.lightTree` in the kernel). Changes noise only. */
  lightSelection?: LightSelection;
  /** Settings of `lightSelection: 'grid'` (R5, light-grid.ts): cells, candidates per cell, `pGlobal`, and the global table's weights (default `pbrt`). Ignored for the other selections. */
  lightGrid?: LightGridOptions;
  /**
   * How `rtSampleLight` reads the selection probabilities (P2.35): `alias` (default, the power alias table in the light records) or `guide` (a CDF plus a guide table of
   * `guideBuckets` buckets after the light records, light-guide.ts). Same probabilities, same pmf, only the memory access pattern differs. A kernel reading a `guide`
   * scene copy must be built with `integrator.lightGuide` (`setScene` checks).
   */
  lightSampler?: 'alias' | 'guide';
  /** Bucket count of the guide table. Default: one per light. */
  guideBuckets?: number;
  /**
   * pbrt's compensated environment sampling (`allowIncompletePDF`, P2.8a item 2): the map's sampling weights are `max(luminance - mean, 0)`. Needs a kernel built with
   * `integrator.envSampling: 'compensated'` (`setScene` checks), BSDF sampling with MIS (not ReSTIR), and is NOT for `rtShade` (no BSDF sample: dim sky would never be sampled). Default false.
   */
  envCompensated?: boolean;
  /** Texture storage options (size cap, rounding, arrays, mips; texture.ts). */
  textures?: TextureOptions;
  /**
   * P1.10: emissive triangles that repeat an earlier one of the same instance (same three mesh vertices, same material and winding)
   * share its light (a two-sided emitter also shares it with its reversed-winding twin), so they count once in the power sums and in NEE, and a ray that hits the copy reads the shared light's pmf (MIS stays consistent).
   * Default false (the light list, and every hash that covers it, is unchanged). Duplicates across different instances are not detected.
   */
  dedupeEmitters?: boolean;
  /**
   * Textured emitters in next-event estimation (P1.4c6, textured-emitter.ts). `off` (default, V52): an emissive triangle with an emission texture is not in
   * the light table and is found by BSDF sampling only. `uniform`: it is a light, a point is chosen uniformly over its area and the radiance is read from the
   * texture there. `luminance`: the point is chosen proportional to the texture's luminance over the triangle (a table per triangle in `data`). A kernel
   * that renders a copy with textured emitters must be built with `integrator.texturedEmitters` (`SceneCopy.texturedEmitterCount > 0`).
   */
  texturedEmitters?: TexturedEmitters;
  /** `luminance`: the largest table side (cells) per triangle; default 8 (136 words per triangle). */
  texturedEmitterGrid?: number;
}

export interface SceneCopyInput {
  meshes: readonly SceneCopyMesh[];
  instances: readonly SceneCopyInstance[];
  /** Material table: bvh's material id is an index into this list. Partial materials take the OpenPBR defaults. */
  materials: readonly RtMaterialInput[];
  sun?: SunInput | null;
  environment?: EnvironmentInput | null;
  /**
   * Point and spot lights (`KHR_lights_punctual`, world space; delta lights: next-event estimation only, never hit by a ray). They are appended after
   * the environment, set `SCENE_FLAG.punctual` and need a kernel compiled with `integrator.punctual` (`ptSceneOptions` does it).
   */
  punctualLights?: readonly PunctualLightInput[];
  options?: SceneCopyOptions;
  /**
   * Material textures (P1.4c). Materials reference them by index (`baseColorTexture`, `roughnessMetalTexture`, `normalTexture`,
   * `emissionTexture`), uvs come from the meshes (`SceneCopyMesh.uvs`, glTF TEXCOORD_0: origin top-left, v down). Adding textures
   * forces vertex positions into the surface data (the texture frame and ray-cone level of detail need the triangle's edges).
   */
  textures?: readonly TextureInput[];
}

export interface SceneBounds {
  min: [number, number, number];
  max: [number, number, number];
  center: [number, number, number];
  /** Radius of the bounding sphere (half the box diagonal). */
  radius: number;
}

export interface SceneCopy {
  /** `array<vec4u>`: header, instances, meshes, materials, lights. */
  table: Uint32Array;
  /** `array<u32>`: indices, vertex attributes, light maps. */
  data: Uint32Array;
  layout: SurfaceLayout;
  /** The surface section as a `SurfaceTable` view over `table` and `data` (no copy): feed it to `readSurfaceFromTable` / `referenceSurface` checks. */
  surface: SurfaceTable;
  /** Decoded (quantised) materials as the GPU sees them; `defaultMaterial` is the record at index `materials.length`. */
  materials: RtMaterial[];
  defaultMaterial: RtMaterial;
  /** Emissive triangles first, then the sun, then the environment (when present). */
  lights: RtLight[];
  triangleLightCount: number;
  /** Triangle lights that are textured emitters (`options.texturedEmitters`); 0 unless that option is on. */
  texturedEmitterCount: number;
  sunLight: number;
  environmentLight: number;
  /** The light table has point or spot lights (they follow the environment). */
  punctual: boolean;
  alias: AliasTable;
  /** The light grid of `lightSelection: 'grid'` (R5), else null. Its header sits in the table after the light records; `alias` is its global fallback table. */
  lightGrid: LightGrid | null;
  /** The light tree of `lightSelection: 'tree'` (P2.35), null otherwise. Its section sits after the light records (constants.ts `LIGHT_TREE`); never present together with a grid (one `lightSelection`). */
  lightTree: LightTree | null;
  /** The guide table of `lightSampler: 'guide'` (P2.35), null otherwise. Its section sits right after the light records. */
  lightGuide: GuideTable | null;
  /** The environment map's sampling table is the compensated distribution (`SceneCopyOptions.envCompensated`). */
  envCompensated: boolean;
  totalPower: number;
  bounds: SceneBounds;
  /** vec4u offsets of the sections inside `table`. */
  sections: { meshes: number; materials: number; lights: number; vec4s: number };
  byteLength: number;
  /** Storage buffers this adds to a kernel. */
  storageBuffers: number;
  /** Content hash (hex) of everything the shaders read; equal scene copies give equal fingerprints. */
  fingerprint: string;
  /** The built texture arrays (CPU mips), null without textures. Upload with `uploadSceneCopy`. */
  textures: SceneTextures | null;
  /** Shader-side description of `textures` (module and bind group layout options), null without textures. */
  textureLayout: TextureLayout | null;
  /** `SceneCopyOptions.envSampler` (`cdf` when unset): which sampling tables the environment map's data carries. */
  envSampler: EnvSampler;
  /** What `updateSceneCopyInstances` needs to move instances without a rebuild (per-instance boxes and light ranges, the light options). Not GPU data. */
  instanceState: SceneCopyInstanceState;
}

/** Bookkeeping of a built scene copy for the in-place instance update (scene-update.ts). */
export interface SceneCopyInstanceState {
  /** By `instanceIndex`. */
  instances: Map<number, SceneCopyInstanceEntry>;
  sunPowerScale: number;
  envPowerScale: number;
  lightSelection: LightSelection;
  dedupeEmitters: boolean;
  /** The meshes the copy was built from (identity is what `updateSceneCopy` compares to know the surface data can be reused). */
  meshes: readonly SceneCopyMesh[];
  /** The texture inputs it was built from (compared by identity, like the meshes). */
  textureInputs: readonly TextureInput[];
  /** Pieces a rebuild after a light-set change takes over unchanged (views into `data` and the built textures; see `SceneCopyBuildReuse`). */
  reuse: SceneCopyBuildReuse;
  /** Whether any material reads an extension texture (the ext records exist in the table). */
  extUsed: boolean;
  /** Whether any material names an occlusion texture (issue #52: the occlusion table is the table's last section). Absent = false. */
  occlusionUsed?: boolean;
}
export interface SceneCopyInstanceEntry {
  meshIndex: number;
  visible: boolean;
  /** World box of the instance's vertices; null while hidden. */
  box: Float64Array | null;
  /** The instance's emissive triangle lights: first light index and the original triangle ids (in light order). */
  firstLight: number;
  triangles: number[];
  /** `dedupeEmitters`: [triangle, k] pairs of triangles that share the light of this instance's k-th emissive triangle. */
  duplicates: Array<[number, number]>;
  /** Whether any triangle's material is a constant emitter at all (computed on the first update that needs it). */
  emitterCandidate?: boolean;
}

/** Adapted from webgpu-ddgi `scene-fingerprint.ts` (MIT, same author): two 32-bit multiply-xorshift lanes over u32 words. */
export class ContentHasher {
  private lane1 = 0x9e3779b9;
  private lane2 = 0x85ebca6b;
  private count = 0;

  word(value: number): this {
    this.lane1 = Math.imul(((this.lane1 ^ value) << 13) | ((this.lane1 ^ value) >>> 19), 0xcc9e2d51) >>> 0;
    this.lane2 = Math.imul(((this.lane2 ^ value) << 17) | ((this.lane2 ^ value) >>> 15), 0x1b873593) >>> 0;
    this.lane1 = (this.lane1 + this.lane2) >>> 0;
    this.count++;
    return this;
  }

  words(words: Uint32Array): this {
    this.word(words.length);
    let lane1 = this.lane1;
    let lane2 = this.lane2;
    for (let index = 0; index < words.length; index++) {
      const value = words[index] as number;
      let mixed1 = lane1 ^ value;
      let mixed2 = lane2 ^ value;
      mixed1 = (mixed1 << 13) | (mixed1 >>> 19);
      mixed2 = (mixed2 << 17) | (mixed2 >>> 15);
      lane2 = Math.imul(mixed2, 0x1b873593) >>> 0;
      lane1 = (Math.imul(mixed1, 0xcc9e2d51) + lane2) >>> 0;
    }
    this.lane1 = lane1;
    this.lane2 = lane2;
    this.count += words.length;
    return this;
  }

  digest(): string {
    return hex32(finalise(this.lane1 ^ this.count)) + hex32(finalise(this.lane2 ^ Math.imul(this.count, 0x27d4eb2d)));
  }
}

function finalise(value: number): number {
  let x = value >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x85ebca6b) >>> 0;
  x ^= x >>> 13;
  x = Math.imul(x, 0xc2b2ae35) >>> 0;
  x ^= x >>> 16;
  return x >>> 0;
}
function hex32(value: number): string {
  return (value >>> 0).toString(16).padStart(8, '0');
}

/** World-space box of one instance's vertices as `[minx, miny, minz, maxx, maxy, maxz]` (doubles from the f32 mesh and matrix). */
export function instanceBox(mesh: SceneCopyMesh, instance: SceneCopyInstance): Float64Array {
  const box = new Float64Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
  const m = instance.objectToWorld;
  for (let v = 0; v < mesh.positions.length; v += 3) {
    const x = mesh.positions[v] as number;
    const y = mesh.positions[v + 1] as number;
    const z = mesh.positions[v + 2] as number;
    for (let k = 0; k < 3; k++) {
      const p = (m[k] as number) * x + (m[4 + k] as number) * y + (m[8 + k] as number) * z + (m[12 + k] as number);
      if (p < (box[k] as number)) box[k] = p;
      if (p > (box[3 + k] as number)) box[3 + k] = p;
    }
  }
  return box;
}

/** The union of boxes (null = hidden instance, skipped) as the scene's bounds. */
export function boundsOfBoxes(boxes: Iterable<Float64Array | null>): SceneBounds {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const box of boxes) {
    if (!box) continue;
    for (let k = 0; k < 3; k++) {
      if ((box[k] as number) < (min[k] as number)) min[k] = box[k] as number;
      if ((box[3 + k] as number) > (max[k] as number)) max[k] = box[3 + k] as number;
    }
  }
  if (!Number.isFinite(min[0])) return { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], radius: 0 };
  const center: [number, number, number] = [0, 1, 2].map((k) => 0.5 * ((min[k] as number) + (max[k] as number))) as [number, number, number];
  return { min, max, center, radius: 0.5 * Math.hypot((max[0] as number) - (min[0] as number), (max[1] as number) - (min[1] as number), (max[2] as number) - (min[2] as number)) };
}

/** Every texture slot a material names must exist, and its colour space must match what the field means (colour fields are sRGB, data fields linear). */
export function checkMaterialTextures(materials: readonly RtMaterial[], textures: readonly TextureInput[]): void {
  const fields: Array<[keyof RtMaterial, TextureColorSpace]> = [
    ['baseColorTexture', 'srgb'],
    ['emissionTexture', 'srgb'],
    ['roughnessMetalTexture', 'linear'],
    ['normalTexture', 'linear'],
  ];
  materials.forEach((material, index) => {
    for (const [field, space] of fields) {
      const slot = material[field] as number;
      if (slot === TEXTURE_SLOT_NONE) continue;
      const texture = textures[slot];
      if (!texture) throw new RangeError(`scene copy: material ${index} ${field} = ${slot}, but there are ${textures.length} textures`);
      if (texture.colorSpace !== space) throw new RangeError(`scene copy: material ${index} ${field} uses texture ${slot}${texture.label ? ` (${texture.label})` : ''}, which is ${texture.colorSpace}; this field needs ${space}`);
    }
    for (const field of EXT_TEXTURE_FIELDS) {
      const slot = material[field];
      if (slot === TEXTURE_SLOT_NONE) continue;
      const texture = textures[slot];
      if (!texture) throw new RangeError(`scene copy: material ${index} ${field} = ${slot}, but there are ${textures.length} textures`);
      if (texture.colorSpace !== EXT_TEXTURE_SPACE[field]) throw new RangeError(`scene copy: material ${index} ${field} uses texture ${slot}${texture.label ? ` (${texture.label})` : ''}, which is ${texture.colorSpace}; this field needs ${EXT_TEXTURE_SPACE[field]}`);
    }
    if (usesOcclusion(material)) {
      const slot = material.occlusionTexture as number;
      const texture = textures[slot];
      if (!texture) throw new RangeError(`scene copy: material ${index} occlusionTexture = ${slot}, but there are ${textures.length} textures`);
      if (texture.colorSpace !== 'linear') throw new RangeError(`scene copy: material ${index} occlusionTexture uses texture ${slot}${texture.label ? ` (${texture.label})` : ''}, which is ${texture.colorSpace}; this field needs linear`);
      if (!Number.isFinite(material.occlusionStrength ?? 1)) throw new RangeError(`scene copy: material ${index} occlusionStrength must be finite`);
    }
  });
}

/** The content hash of a scene copy (what `SceneCopy.fingerprint` holds). Without textures only the table and the data are hashed. */
export function sceneCopyFingerprint(table: Uint32Array, data: Uint32Array, textures: SceneTextures | null): string {
  const hasher = new ContentHasher().word(SCENE_COPY_VERSION).words(table).words(data);
  // Without textures nothing more is hashed, so untextured fingerprints are unchanged.
  if (textures) for (const bucket of textures.buckets) hasher.word(bucket.width).word(bucket.height).word(bucket.layers).words(new Uint32Array(bucket.mips[0]!.buffer, bucket.mips[0]!.byteOffset, bucket.mips[0]!.byteLength >> 2));
  return hasher.digest();
}

/**
 * P1.4c1: a texture with a uv transform (or read from the second uv set) that a material reads as its normal map gets the tangent frame turned in the
 * shader (`normalMapFrameMatrix`, `uvFrameMatrix`); the same texture read as anything else would be rotated too, so that mix is refused (give the second
 * use its own input).
 */
export function markNormalMaps(materials: readonly RtMaterial[], textures: SceneTextures): void {
  if (!textures.transforms && !textures.uvSets) return;
  const asNormal = new Set<number>();
  const asOther = new Set<number>();
  for (const m of materials) {
    if (m.normalTexture !== TEXTURE_SLOT_NONE) asNormal.add(m.normalTexture);
    for (const slot of [m.baseColorTexture, m.emissionTexture, m.roughnessMetalTexture, m.occlusionTexture ?? TEXTURE_SLOT_NONE]) if (slot !== TEXTURE_SLOT_NONE) asOther.add(slot);
  }
  for (const slot of asNormal) {
    const s = textures.slots[slot] as TextureSlot;
    if (!s.uvTransform && s.texCoord !== 1) continue;
    if (asOther.has(slot)) throw new RangeError(`scene copy: texture ${slot}${s.label ? ` (${s.label})` : ''} has a uv transform or reads the second uv set and is read both as a normal map and as another map; give each use its own texture input`);
    s.normalMap = true;
  }
}


/** Builds the scene copy. A full rebuild; moving instances need no rebuild: `updateSceneCopyInstances` (scene-update.ts) rewrites the instance records in place. */
/**
 * What `buildSceneCopy` may take from an earlier build over the SAME meshes, options, textures and environment map instead of recomputing it (P1.4b, `updateSceneCopy`):
 * the packed indices / vertices (O(vertices)), the built texture arrays and the environment map's sampling table. `buildSceneCopy` fills `instanceState.reuse` for the next call.
 */
export interface SceneCopyBuildReuse {
  surface?: { indices: Uint32Array; vertices: Float32Array };
  textures?: SceneTextures | null;
  envMap?: { map: object; table: EnvMapTable; mean: [number, number, number] };
}

export function buildSceneCopy(input: SceneCopyInput, reuse: SceneCopyBuildReuse = {}): SceneCopy {
  const { meshes, instances } = input;
  const options = input.options ?? {};
  if (input.materials.length > BVH_MAX_MATERIAL + 1) throw new RangeError(`scene copy: ${input.materials.length} materials; bvh's 16-bit id allows ${BVH_MAX_MATERIAL + 1}`);
  const seen = new Set<number>();
  for (const instance of instances) {
    if (seen.has(instance.instanceIndex)) throw new RangeError(`scene copy: instanceIndex ${instance.instanceIndex} is used twice`);
    seen.add(instance.instanceIndex);
  }

  // Materials: pack, then keep the decoded (quantised) values so light radiance equals what the GPU decodes.
  const requested = input.materials.map((m) => createMaterial(m));
  const fallback = defaultMaterial();
  const materialWords = packMaterialTable(requested, fallback);
  // P1.4c5: the extension texture slots are not in the record; they are carried over from the request and written to the extension table below.
  const materials = requested.map((r, i) => ({ ...unpackMaterial(materialWords, i * MATERIAL_RECORD_WORDS), ...Object.fromEntries(EXT_TEXTURE_FIELDS.map((f) => [f, r[f]])), ...occlusionFields(r) }) as RtMaterial);
  const extUsed = requested.some((m) => usesExtTextures(m));
  // Issue #52: the occlusion slot and strength are not in the record either; their table exists only when some material names a map.
  const occlusionUsed = requested.some((m) => usesOcclusion(m));
  const decodedDefault = unpackMaterial(materialWords, requested.length * MATERIAL_RECORD_WORDS);

  // Textures: built first because they change the surface layout (positions) and are checked against the materials.
  const textureInputs = input.textures ?? [];
  const textures = reuse.textures !== undefined ? reuse.textures : textureInputs.length > 0 ? buildSceneTextures(textureInputs, options.textures) : null;
  checkMaterialTextures(materials, textureInputs);
  if (textures) markNormalMaps(materials, textures);

  // Surface section: the slice-1 builder, re-laid under the bigger header.
  const surface = buildSurfaceTable(meshes, instances, { ...(textures ? { ...options.surface, positions: true } : options.surface), ...(reuse.surface ? { reuse: reuse.surface } : {}) });
  const boxes = instances.map((instance) => (instance.visible === false ? null : instanceBox(meshes[instance.meshIndex] as SceneCopyMesh, instance)));
  const bounds = boundsOfBoxes(boxes);

  // Lights.
  const texturedMode = options.texturedEmitters ?? 'off';
  if (texturedMode !== 'off' && textureInputs.length === 0) throw new Error('scene copy: texturedEmitters needs textures');
  const built = buildTriangleLights(meshes, instances, materials, { dedupe: options.dedupeEmitters ?? false, ...(texturedMode !== 'off' && textures ? { textured: { mode: texturedMode, textures, maxGrid: options.texturedEmitterGrid ?? TEXTURED_EMITTER_DEFAULT_GRID } } : {}) });
  const lights: RtLight[] = [...built.lights];
  const triangleLightCount = built.lights.length;
  let sunLight = SCENE_NONE;
  let environmentLight = SCENE_NONE;
  if (input.sun) {
    sunLight = lights.length;
    lights.push(makeSun(input.sun, bounds.radius, options.sunPowerScale ?? 1));
  }
  // Environment map: its words go after the light maps in `data`; the base is known once the light maps are laid out.
  if (options.envCompensated && (options.envSampler ?? 'cdf') !== 'cdf') throw new RangeError("SceneCopyOptions.envCompensated needs envSampler 'cdf' (the alias tables are built on the uncompensated weights)");
  const sameMap = !!input.environment?.map && reuse.envMap?.map === input.environment.map;
  const envMapTable = input.environment?.map ? (sameMap ? (reuse.envMap as NonNullable<SceneCopyBuildReuse['envMap']>).table : buildEnvMapTable(input.environment.map, options.envSampler ?? 'cdf', options.envCompensated ? { compensated: true } : {})) : null;
  const envMapMeanRadiance = input.environment?.map ? (sameMap ? (reuse.envMap as NonNullable<SceneCopyBuildReuse['envMap']>).mean : envMapMean(input.environment.map)) : null;
  const envLightAt = lights.length;
  if (input.environment) {
    environmentLight = lights.length;
    lights.push(makeEnvironment(input.environment, bounds.radius, options.envPowerScale ?? 1, envMapTable && envMapMeanRadiance ? { base: 0, width: envMapTable.width, height: envMapTable.height, pdfNorm: envMapTable.pdfNorm, mean: envMapMeanRadiance, compensation: envMapTable.compensation } : undefined));
  }
  for (const p of input.punctualLights ?? []) lights.push(makePunctualLight(p));
  const punctual = (input.punctualLights?.length ?? 0) > 0;
  const useGrid = options.lightSelection === 'grid';
  const alias = buildAliasTable(lightSelectionWeights(lights, useGrid ? (options.lightGrid?.global ?? DEFAULT_LIGHT_SELECTION) : (options.lightSelection ?? DEFAULT_LIGHT_SELECTION)));
  const lightGrid = useGrid ? buildLightGrid(lights, alias.pmf, bounds, options.lightGrid) : null;
  const lightTree = options.lightSelection === 'tree' ? buildLightTree(lights) : null;
  const lightGuide = options.lightSampler === 'guide' ? buildGuideTable(alias.pmf, options.guideBuckets) : null;
  if (lightGuide && (lightGrid || lightTree)) throw new RangeError("lightSampler: 'guide' does not combine with lightSelection 'grid' or 'tree' (each has its own section after the light records and its own pick)");
  // The real total power, whatever the selection weights are (the alias table's own total is 1 for a non-power selection).
  const totalPower = lights.reduce((sum, l) => sum + l.power, 0);

  // Layout.
  const surfaceBodyVec4s = surface.table.length / 4 - SURFACE_TABLE.HEADER_VEC4S;
  const meshBase = (surface.table[1] as number) - SURFACE_TABLE.HEADER_VEC4S + SCENE_HEADER_VEC4S;
  const materialBase = SCENE_HEADER_VEC4S + surfaceBodyVec4s;
  const lightBase = materialBase + (materials.length + 1) * MATERIAL_RECORD_VEC4S;
  const selBase = lightBase + lights.length * LIGHT_RECORD_VEC4S;
  const gridHeaderBase = selBase;
  const treeBase = selBase;
  const guideBase = selBase;
  const textureBase = selBase + (lightGrid ? LIGHT_GRID_HEADER_VEC4S : 0) + (lightTree ? lightTreeVec4s(lightTree) : 0) + (lightGuide ? guideTableVec4s(lightGuide) : 0);
  const textureStride = textureRecordVec4s(textures?.transforms);
  const extBase = textureBase + (textures ? textures.slots.length * textureStride : 0);
  const occlusionBase = extBase + (extUsed ? (materials.length + 1) * EXT_TEXTURE_VEC4S : 0);
  const totalVec4s = occlusionBase + (occlusionUsed ? (materials.length + 1) * OCCLUSION_TABLE_VEC4S : 0);
  const table = new Uint32Array(Math.max(totalVec4s, 1) * 4);
  table.set(surface.table.subarray(SURFACE_TABLE.HEADER_VEC4S * 4), SCENE_HEADER_VEC4S * 4);

  // Light maps (instance -> light index) and the data buffer.
  const mapWords: number[] = [];
  const indexWords = surface.indices.length;
  const vertexWords = surface.vertices.length;
  const mapBaseOfData = indexWords + vertexWords;
  const lightMode = new Map<number, { mode: number; base: number; map: number }>();
  for (const per of built.perInstance) {
    if (per.count === 0) continue;
    if (per.count === per.triangleCount) {
      lightMode.set(per.instanceIndex, { mode: LIGHT_MAP_MODE.dense, base: per.firstLight, map: 0 });
    } else {
      const base = mapBaseOfData + mapWords.length;
      for (let t = 0; t < per.triangleCount; t++) mapWords.push(SCENE_NONE);
      per.triangles.forEach((triangle, k) => {
        mapWords[base - mapBaseOfData + triangle] = per.firstLight + k;
      });
      for (const [triangle, k] of per.duplicates) mapWords[base - mapBaseOfData + triangle] = per.firstLight + k;
      lightMode.set(per.instanceIndex, { mode: LIGHT_MAP_MODE.map, base: per.firstLight, map: base });
    }
  }
  for (const instance of instances) {
    const record = SCENE_HEADER_VEC4S + instance.instanceIndex * SURFACE_TABLE.INSTANCE_VEC4S;
    const entry = lightMode.get(instance.instanceIndex);
    const meta = (record + SURFACE_TABLE.INSTANCE_META) * 4;
    table[meta + INSTANCE_LIGHT.metaLightMode] = entry ? entry.mode : LIGHT_MAP_MODE.none;
    table[meta + INSTANCE_LIGHT.metaLightBase] = entry ? entry.base : SCENE_NONE;
    table[(record + INSTANCE_LIGHT.spareVec4) * 4 + INSTANCE_LIGHT.mapBaseWord] = entry ? entry.map : 0;
  }
  const envMapBase = indexWords + vertexWords + mapWords.length;
  if (envMapTable) (lights[envLightAt] as RtEnvironmentLight).mapBase = envMapBase;
  // Textured emitters' luminance tables follow the environment map.
  let texturedWords = envMapBase + (envMapTable ? envMapTable.words.length : 0);
  const texturedTables: { at: number; words: Float32Array }[] = [];
  let texturedEmitterCount = 0;
  for (const light of built.lights) {
    if (!light.textured) continue;
    texturedEmitterCount++;
    const table = light.textured.table;
    if (!table) continue;
    light.textured.base = texturedWords;
    texturedTables.push({ at: texturedWords, words: table.words });
    texturedWords += table.words.length;
    delete light.textured.table;
  }
  const lightGridBase = texturedWords;
  const data = new Uint32Array(Math.max(lightGridBase + (lightGrid ? lightGrid.entries.length : 0), 1));
  data.set(surface.indices, 0);
  data.set(new Uint32Array(surface.vertices.buffer, surface.vertices.byteOffset, vertexWords), indexWords);
  data.set(mapWords, mapBaseOfData);
  if (envMapTable) data.set(envMapTable.words, envMapBase);
  for (const t of texturedTables) data.set(new Uint32Array(t.words.buffer, t.words.byteOffset, t.words.length), t.at);
  if (lightGrid) data.set(lightGrid.entries, lightGridBase);

  table.set(materialWords, materialBase * 4);
  if (lightGrid) table.set(packLightGridHeader(lightGrid, lightGridBase), gridHeaderBase * 4);
  lights.forEach((light, i) => packLight(light, alias.pmf[i] as number, alias.prob[i] as number, alias.alias[i] as number, table, (lightBase + i * LIGHT_RECORD_VEC4S) * 4));

  if (lightGuide) packGuideTable(lightGuide, table, guideBase);
  if (lightTree) packLightTree(lightTree, table, treeBase);
  textures?.slots.forEach((slot, i) => packTextureSlot(slot, table, (textureBase + i * textureStride) * 4, !!textures.transforms));
  if (extUsed) for (let i = 0; i <= materials.length; i++) packMaterialExt(i < materials.length ? (materials[i] as RtMaterial) : fallback, table, (extBase + i * EXT_TEXTURE_VEC4S) * 4);
  if (occlusionUsed) for (let i = 0; i <= materials.length; i++) packMaterialOcclusion(i < materials.length ? (materials[i] as RtMaterial) : fallback, table, (occlusionBase + i * OCCLUSION_TABLE_VEC4S) * 4);

  // Header.
  const h = (word: number, value: number) => {
    table[word] = value >>> 0;
  };
  h(SCENE_HEADER.instanceSlots, surface.instanceSlots);
  h(SCENE_HEADER.meshBase, meshBase);
  h(SCENE_HEADER.vertexStride, surface.vertexStride);
  h(SCENE_HEADER.vertexWordBase, indexWords);
  h(SCENE_HEADER.materialCount, materials.length);
  h(SCENE_HEADER.materialBase, materialBase);
  h(SCENE_HEADER.lightCount, lights.length);
  h(SCENE_HEADER.lightBase, lightBase);
  h(SCENE_HEADER.triangleLightCount, triangleLightCount);
  h(SCENE_HEADER.sunLight, sunLight);
  h(SCENE_HEADER.envLight, environmentLight);
  h(SCENE_HEADER.flags, (surface.layout.positions ? SCENE_FLAG.positions : 0) | (punctual ? SCENE_FLAG.punctual : 0) | (extUsed ? SCENE_FLAG.extTextures : 0) | (lightTree ? SCENE_FLAG.lightTree : 0) | (lightGuide ? SCENE_FLAG.lightGuide : 0) | (envMapTable && options.envCompensated ? SCENE_FLAG.envCompensated : 0));
  h(SCENE_HEADER.totalPower, f32Bits(totalPower));
  h(SCENE_HEADER.sceneRadius, f32Bits(bounds.radius));
  if (textures) {
    h(SCENE_HEADER.textureBase, textureBase);
    h(SCENE_HEADER.textureCount, textures.slots.length);
  }

  const surfaceView: SurfaceTable = {
    ...surface,
    table,
    indices: data.subarray(0, indexWords),
    vertices: new Float32Array(data.buffer, indexWords * 4, vertexWords),
    headerVec4s: SCENE_HEADER_VEC4S,
    byteLength: table.byteLength + data.byteLength,
  };

  const fingerprint = sceneCopyFingerprint(table, data, textures);
  return {
    table,
    data,
    layout: surface.layout,
    surface: surfaceView,
    materials,
    defaultMaterial: decodedDefault,
    lights,
    triangleLightCount,
    texturedEmitterCount,
    sunLight,
    environmentLight,
    punctual,
    alias,
    lightGrid,
    lightTree,
    lightGuide,
    envCompensated: !!(envMapTable && options.envCompensated),
    totalPower,
    bounds,
    sections: { meshes: meshBase, materials: materialBase, lights: lightBase, vec4s: totalVec4s },
    byteLength: table.byteLength + data.byteLength,
    storageBuffers: SCENE_COPY_STORAGE_BUFFERS,
    fingerprint,
    textures,
    textureLayout: textures ? { ...textureLayoutOf(textures), ...(extUsed ? { ext: true as const } : {}), ...(occlusionUsed ? { occlusion: true as const } : {}) } : null,
    instanceState: {
      instances: new Map(
        instances.map((instance, i) => {
          const per = built.perInstance[i] as TriangleLightResult['perInstance'][number];
          return [instance.instanceIndex, { meshIndex: instance.meshIndex, visible: instance.visible !== false, box: boxes[i] ?? null, firstLight: per.firstLight, triangles: per.triangles, duplicates: per.duplicates }];
        }),
      ),
      sunPowerScale: options.sunPowerScale ?? 1,
      envPowerScale: options.envPowerScale ?? 1,
      lightSelection: options.lightSelection ?? DEFAULT_LIGHT_SELECTION,
      dedupeEmitters: options.dedupeEmitters ?? false,
      meshes: [...meshes],
      textureInputs: [...textureInputs],
      reuse: { surface: { indices: data.subarray(0, indexWords), vertices: new Float32Array(data.buffer, indexWords * 4, vertexWords) }, textures, ...(envMapTable && envMapMeanRadiance && input.environment?.map ? { envMap: { map: input.environment.map, table: envMapTable, mean: envMapMeanRadiance } } : {}) },
      extUsed,
      ...(occlusionUsed ? { occlusionUsed: true } : {}),
    },
    envSampler: envMapTable ? (options.envSampler ?? 'cdf') : 'cdf',
  };
}

/**
 * The packed layout (P3.11, `SceneCopyPacking`): one `array<vec4u>` = [header vec4 | table | data zero-padded to whole vec4s].
 * `table` and `data` are copied unchanged, so every offset in the scene header, the surface records and the light maps stays valid.
 */
export interface PackedSceneCopy {
  words: Uint32Array;
  /** vec4 index of the table (`PACKED_TABLE_BASE_VEC4S`). */
  tableBase: number;
  /** vec4 index of the data region. */
  dataBase: number;
  /** Bytes the table region and the data region take (the data padded to a whole vec4). */
  tableBytes: number;
  dataBytes: number;
  byteLength: number;
}

/** Bytes of the packed buffer without building it (16-byte aligned regions). `dataInline: false` (chunked data, P1.4e): header + table only, the data lives in its chunks. */
export function packedSceneCopyBytes(copy: Pick<SceneCopy, 'table' | 'data'>, options: { dataInline?: boolean } = {}): number {
  return (PACKED_HEADER_VEC4S + copy.table.length / 4 + (options.dataInline === false ? 0 : Math.ceil(copy.data.length / 4))) * 16;
}

export function packSceneCopy(copy: Pick<SceneCopy, 'table' | 'data'>, options: { dataInline?: boolean } = {}): PackedSceneCopy {
  const inline = options.dataInline !== false;
  const tableVec4s = copy.table.length / 4;
  const dataVec4s = inline ? Math.ceil(copy.data.length / 4) : 0;
  const tableBase = PACKED_TABLE_BASE_VEC4S;
  const dataBase = tableBase + tableVec4s;
  const total = dataBase + dataVec4s;
  const words = new Uint32Array(total * 4);
  words[PACKED_HEADER.dataBase] = dataBase;
  words[PACKED_HEADER.tableBase] = tableBase;
  words[PACKED_HEADER.dataWords] = copy.data.length;
  words[PACKED_HEADER.totalVec4s] = total;
  words.set(copy.table, tableBase * 4);
  if (inline) words.set(copy.data, dataBase * 4);
  return { words, tableBase, dataBase, tableBytes: tableVec4s * 16, dataBytes: dataVec4s * 16, byteLength: words.byteLength };
}

/** Twin of WGSL `rtSceneWord(i)` (and of `rtScene[tableBase + i]`) over a packed buffer: data word `i`. */
export function readPackedDataWord(words: Uint32Array, i: number): number {
  const dataBase = words[PACKED_HEADER.dataBase] as number;
  return words[(dataBase + (i >>> 2)) * 4 + (i & 3)] as number;
}

/**
 * Chunked data (P1.4e): the data words split into `chunks` pieces of `2^chunkWordsLog2` words (views, no copy; the last holds the rest, a chunk past the end is empty).
 * Word `i` is in chunk `i >>> log2` at `i & (2^log2 - 1)`: no word is ever split, so a mesh's indices, a vertex's floats or an environment-map texel may straddle a chunk boundary
 * and every access is still one lookup (V515).
 */
export function chunkSceneData(data: Uint32Array, chunks: number, chunkWordsLog2: number): Uint32Array[] {
  const size = 2 ** chunkWordsLog2;
  if (data.length > chunks * size) throw new RangeError(`chunkSceneData: ${data.length} data words do not fit ${chunks} chunks of ${size} words`);
  return Array.from({ length: chunks }, (_, c) => data.subarray(Math.min(c * size, data.length), Math.min((c + 1) * size, data.length)));
}

/** Twin of WGSL `rtSceneWord(i)` over chunked data. */
export function readChunkedDataWord(chunks: readonly Uint32Array[], chunkWordsLog2: number, i: number): number {
  return (chunks[i >>> chunkWordsLog2] as Uint32Array)[i & (2 ** chunkWordsLog2 - 1)] as number;
}

/** Twin of WGSL `rtScene[PACKED_TABLE_BASE + i]`: table vec4 `i` as 4 words. */
export function readPackedTableVec4(words: Uint32Array, i: number): Uint32Array {
  const at = (((words[PACKED_HEADER.tableBase] as number) + i) * 4) >>> 0;
  return words.subarray(at, at + 4);
}

// ---------------------------------------------------------------------------------------------------------------
// CPU twins of the WGSL lookups: they read the packed words, not the objects the builder made.
// ---------------------------------------------------------------------------------------------------------------

/** Twin of WGSL `rtMaterial(id)`: ids at or past the table (including `RT_NO_MATERIAL`) read the default record. */
export function readMaterial(copy: SceneCopy, id: number): RtMaterial {
  const count = copy.table[SCENE_HEADER.materialCount] as number;
  const slot = id >>> 0 < count ? id : count;
  const record = unpackMaterial(copy.table, ((copy.table[SCENE_HEADER.materialBase] as number) + slot * MATERIAL_RECORD_VEC4S) * 4);
  if (((copy.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.extTextures) === 0) return record;
  const extBase = (copy.table[SCENE_HEADER.textureBase] as number) + (copy.table[SCENE_HEADER.textureCount] as number) * textureRecordVec4s(copy.textureLayout?.transforms);
  return { ...record, ...unpackMaterialExt(copy.table, (extBase + slot * EXT_TEXTURE_VEC4S) * 4) };
}

/** Twin of the WGSL occlusion fetch of `rtShade` (issue #52): the material's occlusion slot and strength; `null` when the copy has no occlusion table. */
export function readMaterialOcclusion(copy: SceneCopy, id: number): { slot: number; strength: number } | null {
  if (!copy.textureLayout?.occlusion) return null;
  const count = copy.table[SCENE_HEADER.materialCount] as number;
  const slot = id >>> 0 < count ? id : count;
  const ext = ((copy.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.extTextures) !== 0;
  const base = (copy.table[SCENE_HEADER.textureBase] as number) + (copy.table[SCENE_HEADER.textureCount] as number) * textureRecordVec4s(copy.textureLayout.transforms) + (ext ? (count + 1) * EXT_TEXTURE_VEC4S : 0);
  return unpackMaterialOcclusion(copy.table, (base + slot * OCCLUSION_TABLE_VEC4S) * 4);
}

/** The optional occlusion fields of a material, only when set (so materials without them keep their shape). */
export function occlusionFields(m: Pick<RtMaterial, 'occlusionTexture' | 'occlusionStrength'>): Pick<RtMaterial, 'occlusionTexture' | 'occlusionStrength'> {
  return { ...(m.occlusionTexture !== undefined ? { occlusionTexture: m.occlusionTexture } : {}), ...(m.occlusionStrength !== undefined ? { occlusionStrength: m.occlusionStrength } : {}) };
}

/** Twin of WGSL `rtLight(index)`; throws for an index past the table. */
export function readLight(copy: SceneCopy, index: number): UnpackedLight {
  const count = copy.table[SCENE_HEADER.lightCount] as number;
  if (!(index >= 0 && index < count)) throw new RangeError(`readLight: ${index} of ${count}`);
  return unpackLight(copy.table, ((copy.table[SCENE_HEADER.lightBase] as number) + index * LIGHT_RECORD_VEC4S) * 4);
}

/** Twin of WGSL `rtLightIndexOfHit(instance, triangle)`: the light index of an emissive triangle, `SCENE_NONE` otherwise. */
export function readLightIndexOfHit(copy: SceneCopy, instance: number, triangle: number): number {
  if (instance >= (copy.table[SCENE_HEADER.instanceSlots] as number)) return SCENE_NONE;
  const record = (SCENE_HEADER_VEC4S + instance * SURFACE_TABLE.INSTANCE_VEC4S) * 4;
  const meta = record + SURFACE_TABLE.INSTANCE_META * 4;
  const mode = copy.table[meta + INSTANCE_LIGHT.metaLightMode] as number;
  if (mode === LIGHT_MAP_MODE.dense) return ((copy.table[meta + INSTANCE_LIGHT.metaLightBase] as number) + triangle) >>> 0;
  if (mode === LIGHT_MAP_MODE.map) return copy.data[(copy.table[record + INSTANCE_LIGHT.spareVec4 * 4 + INSTANCE_LIGHT.mapBaseWord] as number) + triangle] as number;
  return SCENE_NONE;
}

/** Twin of WGSL `rtLightPmfOfHit`: the probability `rtSampleLight` picks the emissive triangle a hit landed on (0 for a plain triangle). */
export function readLightPmfOfHit(copy: SceneCopy, instance: number, triangle: number): number {
  const index = readLightIndexOfHit(copy, instance, triangle);
  return index === SCENE_NONE ? 0 : readLight(copy, index).pmf;
}

export type SceneSurfaceHit = SurfaceHitInput;

/** World-space area of one triangle of one instance, in doubles (an oracle for the light records). */
export function referenceTriangleArea(mesh: SceneCopyMesh, instance: SceneCopyInstance, triangle: number): number {
  const [a, b, c] = worldTriangle(mesh, instance.objectToWorld, triangle);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  return 0.5 * Math.hypot((e1[1] as number) * (e2[2] as number) - (e1[2] as number) * (e2[1] as number), (e1[2] as number) * (e2[0] as number) - (e1[0] as number) * (e2[2] as number), (e1[0] as number) * (e2[1] as number) - (e1[1] as number) * (e2[0] as number));
}

