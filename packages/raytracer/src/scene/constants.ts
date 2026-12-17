/**
 * Layout of the scene copy (D4): one `array<vec4u>` table and one `array<u32>` data buffer. Every offset the WGSL
 * generators and the TypeScript packers use lives here, so a shader cannot disagree with a packer.
 *
 * Table (`SceneCopy.table`, bound as `rtSceneTable`), in vec4u units:
 *
 *     header        SCENE_HEADER_VEC4S (4)           see SCENE_HEADER
 *     instances     instanceSlots x 8 vec4u (128 B)  the surface-table instance record (trace/constants.ts), plus the light map words
 *     meshes        meshCount x 1 vec4u              (indexOffset, vertexOffset, flags, triangleCount)
 *     materials     (materialCount + 1) x 8 vec4u    128 B each; the last record is the default material
 *     lights        lightCount x 6 vec4u             96 B each; emissive triangles, then the sun, then the environment
 *     textures      textureCount x 1 vec4u           (bucket, layer, width | height << 16, mip levels); absent without textures (texture.ts)
 *
 * Data (`SceneCopy.data`, bound as `rtSceneData`), in u32 words: triangle vertex indices (mesh-local, original triangle
 * order), then vertex attributes (f32 bit patterns, interleaved as `SurfaceTable.vertices`), then the light maps of
 * instances with mixed emissive and plain triangles.
 *
 * Floats inside the table and the data are stored as bit patterns and read with `bitcast`, so no integer passes
 * through a float register and nothing is canonicalised.
 */

/** "No such entry": a light index, a texture slot in a u32 field, a missing environment map. */
export const SCENE_NONE = 0xffffffff;
/** A texture slot in a material's u16 field (base colour, roughness/metal, normal, emission): no texture. */
export const TEXTURE_SLOT_NONE = 0xffff;

/** Bump when any layout below changes. Part of the fingerprint. */
export const SCENE_COPY_VERSION = 1;

/** Storage buffers a kernel spends on the whole scene copy with `packing: 'split'` (spec section 3 budget). */
export const SCENE_COPY_STORAGE_BUFFERS = 2;
/** With `packing: 'packed'` the table and the data share one storage buffer. */
export const SCENE_COPY_PACKED_STORAGE_BUFFERS = 1;

/**
 * How the scene copy is bound (P3.11, `sceneCopy.packing`):
 *  - `split`: two storage buffers, `rtSceneTable: array<vec4u>` and `rtSceneData: array<u32>`.
 *  - `packed`: one storage buffer `rtScene: array<vec4u>` = [ header vec4 | table | data ], frees one binding in every kernel. Header vec4 `(dataBase, tableBase, dataWords, totalVec4s)`
 *    in vec4 units from the start of the buffer (`PACKED_HEADER`). The table words are byte-identical to `SceneCopy.table` (so every table offset in the
 *    scene header stays valid, only shifted by `PACKED_TABLE_BASE_VEC4S`, a compile-time constant); the data region starts at vec4 `dataBase` (16-byte
 *    aligned: the table is whole vec4s, the data is zero-padded to whole vec4s) and a data word `i` is `rtScene[dataBase + (i >> 2)][i & 3]`.
 *    `dataBase` is the buffer's first vec4 (one uniform-address load, L1/constant-cache hot), not a uniform buffer or a pipeline constant: a uniform would
 *    cost a binding (the thing this setting frees) and an `override` would recompile the kernel per scene.
 */
export type SceneCopyPacking = 'split' | 'packed' | SceneCopyChunkedPacking;
/**
 * Chunked data (P1.4e, V515): the data region is split over K storage bindings of `2^chunkWordsLog2` words each (the last one holds the rest), for a scene copy whose data
 * does not fit `maxStorageBufferBindingSize`. The packing string carries the layout so every place that already passes a packing (kernel options, `uploadSceneCopy`, the
 * `setScene` check, the layout entries, the storage-buffer count) carries it too: `'split:3x25'` = `rtSceneTable` + `rtSceneData0..2` (2^25 words = 128 MiB each),
 * `'packed:3x25'` = `rtScene` (header + table only, no data region) + `rtSceneData0..2`. Build one with `sceneCopyChunkedPacking(base, chunks, log2)`, pick one with
 * `chooseSceneCopyPacking`. The plain `'split'` / `'packed'` kernel text and buffers are untouched.
 */
export type SceneCopyChunkedPacking = `${'split' | 'packed'}:${number}x${number}`;

/** A packing taken apart: `base` is where the table lives, `chunks` is 0 for an unchunked packing, else the data chunk count. */
export interface ParsedScenePacking {
  base: 'split' | 'packed';
  chunks: number;
  chunkWordsLog2: number;
}

/** Smallest / largest chunk size (log2 words): 4 words = 16 bytes (a whole vec4) up to 2^30 words (4 GiB). */
export const SCENE_CHUNK_LOG2_MIN = 2;
export const SCENE_CHUNK_LOG2_MAX = 30;

export function parseScenePacking(packing: SceneCopyBinding): ParsedScenePacking {
  if (packing === 'shared') return { base: 'packed', chunks: 0, chunkWordsLog2: 0 };
  if (packing === 'split' || packing === 'packed') return { base: packing, chunks: 0, chunkWordsLog2: 0 };
  const m = /^(split|packed):(\d+)x(\d+)$/.exec(packing);
  if (!m) throw new RangeError(`unknown scene copy packing '${packing}'`);
  const chunks = Number(m[2]);
  const log2 = Number(m[3]);
  if (!(chunks >= 1) || log2 < SCENE_CHUNK_LOG2_MIN || log2 > SCENE_CHUNK_LOG2_MAX || chunks * 2 ** log2 > 2 ** 32) {
    throw new RangeError(`scene copy packing '${packing}': ${chunks} chunks of 2^${log2} words (need 1+ chunks, log2 ${SCENE_CHUNK_LOG2_MIN}-${SCENE_CHUNK_LOG2_MAX}, at most 2^32 words in all: a data word index is a u32)`);
  }
  return { base: m[1] as 'split' | 'packed', chunks, chunkWordsLog2: log2 };
}

export function sceneCopyChunkedPacking(base: 'split' | 'packed', chunks: number, chunkWordsLog2: number): SceneCopyChunkedPacking {
  const packing = `${base}:${chunks}x${chunkWordsLog2}` as SceneCopyChunkedPacking;
  parseScenePacking(packing);
  return packing;
}

/** True when the table is the header + table buffer `rtScene` (packed, chunked or not). */
export function scenePackingIsPacked(packing: SceneCopyBinding): boolean {
  return packing === 'packed' || (packing !== 'split' && packing !== 'shared' && packing.startsWith('packed'));
}

/** Data chunk count of a packing (0 = the data is not chunked). */
export function scenePackingChunks(packing: SceneCopyPacking): number {
  return packing === 'split' || packing === 'packed' ? 0 : parseScenePacking(packing).chunks;
}

/**
 * The library default (D32, provisional): `packed`, one storage binding for the table + data, which frees a binding in every kernel (hooks / counters / the wavefront's 10-buffer Apple
 * budget). Images are per-pixel identical to `split` (<= 3.2e-7 relative on two scenes); provisional timing: a wash on Sponza, Cornell +2% on the megakernel. `split` is the setting that
 * gives the pre-P3.11 kernel text and is needed for a scene copy over the single-binding cap (`uploadSceneCopy` throws and says so). Revisit if the quiet pass disagrees (QUIET-PASS P3.11 row).
 */
export const DEFAULT_SCENE_PACKING: 'split' | 'packed' = 'packed';
export const PACKED_HEADER_VEC4S = 1;
/** vec4 index of the table inside a packed buffer (a compile-time constant in the generated WGSL). */
export const PACKED_TABLE_BASE_VEC4S = 1;
/** Words of the packed header vec4. */
export const PACKED_HEADER = { dataBase: 0, tableBase: 1, dataWords: 2, totalVec4s: 3 } as const;

/**
 * How a kernel's scene copy is bound: `SceneCopyPacking`, or `shared` (issue #36 option 2, `walkPacking: 'shared'`): no scene copy buffer of its
 * own, the table and the data live in the walk's one `rtShared` buffer (`rtPackShared`), and only the texture arrays are scene copy bindings.
 */
export type SceneCopyBinding = SceneCopyPacking | 'shared';
/**
 * The shared buffer (`rtShared: array<vec4u>`) = [ H0 | H1 | table | data | walk nodes | triangles | top level | positions ], all offsets in vec4s from the start:
 *  - H0 = (nodes, triangles, topLevel, positions) first vec4 of each walk part (positions 0 = none), read as `rtShared[0].x/y/z/w`;
 *  - H1 = (dataBase, tableBase, dataWords, totalVec4s), the words of `PACKED_HEADER` with absolute offsets; the generated text reaches the table as
 *    `rtShared[i + SHARED_TABLE_BASE_VEC4S]` (a compile-time base, as packed) and the data as `rtSceneWord(i)` through `rtShared[1].x`.
 */
export const SHARED_HEADER_VEC4S = 2;
export const SHARED_TABLE_BASE_VEC4S = 2;
export const SHARED_STORAGE_BUFFERS = 1;

/** Storage buffers the scene copy adds to a kernel for this packing: 2 split, 1 packed, `1 + chunks` when the data is chunked (the table, then one binding per chunk), 0 `shared` (the walk's buffer holds it). */
export function sceneCopyStorageBuffers(packing: SceneCopyBinding = DEFAULT_SCENE_PACKING): number {
  if (packing === 'shared') return 0;
  if (packing === 'split') return SCENE_COPY_STORAGE_BUFFERS;
  if (packing === 'packed') return SCENE_COPY_PACKED_STORAGE_BUFFERS;
  return 1 + parseScenePacking(packing).chunks;
}

export const SCENE_HEADER_VEC4S = 4;
/** Word positions inside the header (4 vec4u = 16 words). */
export const SCENE_HEADER = {
  /** Instance slots (largest instance index + 1). */
  instanceSlots: 0,
  /** First mesh record, in vec4u units from the start of the table. */
  meshBase: 1,
  /** Floats per vertex in the vertex attributes. */
  vertexStride: 2,
  /** Word index in `data` where the vertex attributes start (= the index count). */
  vertexWordBase: 3,
  /** Materials the caller gave; record `materialCount` is the default material. */
  materialCount: 4,
  /** First material record, in vec4u units. */
  materialBase: 5,
  lightCount: 6,
  /** First light record, in vec4u units. */
  lightBase: 7,
  triangleLightCount: 8,
  /** Light index of the sun, or SCENE_NONE. */
  sunLight: 9,
  /** Light index of the environment, or SCENE_NONE. */
  envLight: 10,
  /** SCENE_FLAG bits. */
  flags: 11,
  /** f32: sum of all light powers (the alias table's normaliser), watts of luminance-weighted power. */
  totalPower: 12,
  /** f32: radius of the scene's bounding sphere, used for the power of the sun and the environment. */
  sceneRadius: 13,
  /** First texture slot record, in vec4u units (0 and unused without textures; texture.ts). */
  textureBase: 14,
  /** Texture slots in the table. */
  textureCount: 15,
} as const;

export const SCENE_FLAG = {
  /** Vertex positions are in the vertex attributes (barycentric `rtSurface` positions). */
  positions: 1,
  /** The light table holds point or spot lights (the kernel must be compiled with `punctual`; they come after the environment). */
  punctual: 2,
  /** P1.4c5: the extension texture table follows the texture records (`EXT_TEXTURE_VEC4S` per material, default material last). */
  extTextures: 4,
  /** The scene copy carries a light tree (P2.35, `lightSelection: 'tree'`, light-tree.ts) right after the light records. Exclusive with the light grid (one `lightSelection`). */
  lightTree: 8,
  /** The scene copy carries a guide-table light CDF (P2.35, `lightSampler: 'guide'`, light-guide.ts) right after the light records. */
  lightGuide: 16,
  /** The environment map's sampling table is pbrt's compensated distribution (P2.8a item 2, `envCompensated`): a kernel must be built with `integrator.envSampling: 'compensated'`. */
  envCompensated: 32,
} as const;

/**
 * P1.4c5, extension texture slots. The 128-byte material record has no free word, so the maps of the glTF extensions live in a side table: one vec4u per
 * material (the default material last), placed right after the texture records (`textureBase + textureCount`), present only when some material
 * names one (`SCENE_FLAG.extTextures`; every other scene copy keeps its exact bytes). Eight u16 lanes, low half first, word `i >> 1`:
 * the `RtMaterial` field names below, each `TEXTURE_SLOT_NONE` (0xffff) when absent. Lane 7 is spare.
 */
export const EXT_TEXTURE_VEC4S = 1;
export const EXT_TEXTURE_FIELDS = [
  'transmissionTexture', // R, linear: transmissionWeight x
  'coatTexture', // R, linear: coatWeight x
  'coatRoughnessTexture', // G, linear: coatRoughness x
  'specularWeightTexture', // A, linear: specularWeight x
  'specularColorTexture', // RGB, sRGB: specularColor x
  'sheenColorTexture', // RGB, sRGB: sheenColor x
  'sheenRoughnessTexture', // A, linear: sheenRoughness x
] as const;
export type ExtTextureField = (typeof EXT_TEXTURE_FIELDS)[number];
/** Colour space each extension texture field needs (colour fields sRGB, data fields linear). */
export const EXT_TEXTURE_SPACE: Record<ExtTextureField, 'srgb' | 'linear'> = {
  transmissionTexture: 'linear',
  coatTexture: 'linear',
  coatRoughnessTexture: 'linear',
  specularWeightTexture: 'linear',
  specularColorTexture: 'srgb',
  sheenColorTexture: 'srgb',
  sheenRoughnessTexture: 'linear',
};

/**
 * Occlusion table (issue #52): glTF `occlusionTexture` + `strength` per material, read only by `rtShade` with `shade.occlusion` (the path tracer ignores it). One vec4u per
 * material (the default material last): (texture slot or `TEXTURE_SLOT_NONE`, strength as f32 bits, 0, 0). It is the LAST section of the table, right after the extension
 * texture table (or after the texture records when there is none), present only when some material names an occlusion texture (`TextureLayout.occlusion`): every other scene copy keeps its bytes.
 */
export const OCCLUSION_TABLE_VEC4S = 1;

/**
 * Light tree section (P2.35, light-tree.ts). Present only with `SCENE_FLAG.lightTree`; it sits directly after the light records
 * (vec4 `lightBase + lightCount * LIGHT_RECORD_VEC4S`, so a kernel finds it with no header word) and the texture slots follow it.
 *
 *     meta0   (nodeBase, trailBase, slots, nodeCount)     absolute vec4 indices into the table; slots = powered infinite lights + 1
 *     meta1   (infinite light 0, infinite light 1, 0, 0)  light indices (SCENE_NONE when absent)
 *     nodes   nodeCount x LIGHT_TREE.NODE_VEC4S vec4u, depth-first (child 0 = node + 1)
 *     trails  ceil(triangleLightCount / 4) vec4u: the bit trail of each light (bit d = child taken at depth d)
 *
 * Node, 4 vec4u:  0 (bounds min xyz, phi f32)   1 (bounds max xyz, cos theta_o)   2 (cone axis xyz, flags: bit 0 two-sided)
 *                 3 (child 0, child 1, light index, 0)  with child 0 = SCENE_NONE for a leaf.
 */
export const LIGHT_TREE = { META_VEC4S: 2, NODE_VEC4S: 4, MAX_DEPTH: 30 } as const;

/** Extra words the scene copy writes into the 8-vec4u surface instance record (vec4u units, see trace/constants.ts SURFACE_TABLE). */
export const INSTANCE_LIGHT = {
  /** vec4u index inside the record that holds (meshIndex, valid, lightMode, lightBase): `SURFACE_TABLE.INSTANCE_META`. */
  metaLightMode: 2,
  metaLightBase: 3,
  /** vec4u index of the spare vec4u: word 0 = light map base (word index in `data`). */
  spareVec4: 7,
  mapBaseWord: 0,
} as const;

/** How an instance's triangles map to lights. */
export const LIGHT_MAP_MODE = {
  /** No emissive triangle. */
  none: 0,
  /** Every triangle is a light: light index = lightBase + triangle. */
  dense: 1,
  /** Mixed: light index = data[mapBase + triangle], SCENE_NONE for a plain triangle. */
  map: 2,
} as const;

export const LIGHT_KIND = { triangle: 0, sun: 1, environment: 2, point: 3, spot: 4 } as const;
/**
 * `textured` (P1.4c6): a triangle whose material has an emission texture (`texturedEmitters` scene copy option). Its record words 16 and 17
 * (the radiance slot) hold, as raw u32, the word index in `data` of its sampling table and the table's grid size N (0 = uniform area sampling,
 * no table); the radiance is read from the texture at the sampled point (textured-emitter.ts).
 */
export const LIGHT_FLAG = { twoSided: 1, textured: 2 } as const;

export const LIGHT_RECORD_VEC4S = 6;
export const LIGHT_RECORD_BYTES = 96;
/**
 * Light record, 6 vec4u. Words (vec4 index . component):
 *
 *     0 xyz  triangle: world p0          sun: unit vector toward the sun        environment: 0
 *     0 w    kind (LIGHT_KIND)
 *     1 xyz  triangle: world edge1 = p1 - p0   sun: (angular radius, cos radius, solid angle)   environment: (scale, rotation about Y, 0)
 *     1 w    triangle: area (m^2)   sun, environment: 0
 *     2 xyz  triangle: world edge2 = p2 - p0   sun: 0   environment: (map base word in `data`, width | height << 16, pdf normaliser f32); 0 without a map
 *     2 w    selection probability (f32), power / totalPower
 *     3 xyz  triangle: unit normal of the emitting (authored front) side   sun, environment: 0
 *     3 w    triangle: material id   sun: SCENE_NONE   environment: environment map slot or SCENE_NONE
 *     4 xyz  triangle: emitted radiance (W/sr/m^2)   sun: irradiance on a surface facing it (W/m^2)   environment: radiance
 *     4 w    triangle: instance index   others: SCENE_NONE
 *     5 x    triangle: triangle index   others: SCENE_NONE
 *     5 y    flags (LIGHT_FLAG)
 *     5 z    alias table: acceptance probability (f32)
 *     5 w    alias table: alias light index
 *
 * Punctual lights (kinds `point` and `spot`, KHR_lights_punctual) reuse the triangle slots: 0 xyz = world position; 1 xyz = spot axis (unit, the way the
 * light points; 0 for a point light); 2 xyz = spot (angle scale, angle offset, cos outer); 4 xyz = intensity in W/sr (candela taken 1:1).
 */
export const LIGHT_WORD = {
  position: 0,
  kind: 3,
  edge1: 4,
  area: 7,
  sunAngularRadius: 4,
  sunCosRadius: 5,
  sunSolidAngle: 6,
  envScale: 4,
  envRotation: 5,
  /** Compensated environment sampling (env-map.ts): the f32 luminance subtracted from every texel before it becomes a sampling weight; 0 = plain importance sampling. */
  envCompensation: 6,
  edge2: 8,
  pmf: 11,
  normal: 12,
  material: 15,
  envMapSlot: 15,
  /** Environment map (see env-map.ts): word index in `data` of its first word, width | height << 16, and the f32 pdf normaliser. */
  envMapBase: 8,
  envMapSize: 9,
  envPdfNorm: 10,
  radiance: 16,
  instance: 19,
  triangle: 20,
  flags: 21,
  aliasProb: 22,
  alias: 23,
} as const;

/** Rec.709 luminance weights: light power, emission luminance and the sampling weights use them. */
export const LUMA = [0.2126, 0.7152, 0.0722] as const;
