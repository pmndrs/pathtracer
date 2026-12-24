/**
 * `loadGltf`: a .glb / .gltf file (URL or bytes) -> the input of `buildSceneCopy` / `buildGpuScene`, with the file's cameras, notes and bounds.
 *
 * One mesh and one instance per glTF material (the triangles of every node that uses it, baked to world space, `gltfSceneFromJson`; with `instancing: 'keep'` a mesh that several nodes use stays one local-space mesh with an instance per node), one
 * scene-copy material per glTF material (`gltfMaterialToOpenPbr` -> `openPbrToRtMaterial`), plus the glTF default material when a primitive
 * has none. Textures: base colour, metallic-roughness, normal and emissive images, decoded to RGBA8 (row 0 = top). The first
 * `KHR_lights_punctual` directional light becomes the sun; point and spot lights become `punctualLights` (delta lights in the scene copy: the kernel needs `integrator.punctual`, which `ptSceneOptions` sets from the scene). No environment: set
 * `input.environment` yourself.
 *
 * Images: PNG is decoded by the exact decoder of `png.ts` (every colour type, 16-bit, Adam7, `tRNS`; the bytes the file stores, the same in
 * Node, browsers and workers; `exactPng: false` opts out) and JPEG by the one of `jpeg.ts` (baseline and progressive, a port of jpeg-js: the same
 * texels in Node, browsers and workers, which browsers' own JPEG decoders do not promise; `exactJpeg: false` opts out). Other formats go to
 * `createImageBitmap` + `OffscreenCanvas` by default (browsers and workers): 8 bits per channel, no colour-space conversion, no premultiplication
 * on the bitmap, though a 2D canvas may still premultiply internally, so the colour of nearly transparent texels can lose precision. Pass
 * `decodeImage` for your own decoder (it sees every image the exact decoders do not take).
 */
import type { PunctualLightInput, SunInput } from '../scene/lights.ts';
import type { RtMaterialInput } from '../scene/material.ts';
import type { SceneCopyInput, SceneCopyInstance, SceneCopyMesh } from '../scene/scene-copy.ts';
import type { TextureInput } from '../scene/texture.ts';
import { gltfDecodersReady, gltfDecompress, gltfImageDecoder, isAvif } from './decompress.ts';
import type { GltfDecoders } from './decompress.ts';
import { isGlb, parseGlb } from './glb.ts';
import { openPbrToRtMaterial } from './material.ts';
import { decodeJpeg, isJpeg } from './jpeg.ts';
import type { JpegDecodeOptions } from './jpeg.ts';
import { decodePng, isPng } from './png.ts';
import type { GltfJson } from './read.ts';
import { gltfSceneFromJson } from './scene.ts';
import type { GltfCamera, GltfNormalMode, GltfScene } from './scene.ts';

/** RGBA8 pixels, row 0 = top. */
export interface GltfDecodedImage { width: number; height: number; data: Uint8Array }

/** Decodes one image (PNG, JPEG, WebP, ...): `bytes` as stored in the file, `mimeType` when the glTF names one. */
export type GltfImageDecoder = (bytes: Uint8Array, mimeType?: string) => Promise<GltfDecodedImage>;

export interface LoadGltfOptions {
  /** Vertex normals: the file's `NORMAL` (`'shading'`, default) or the flat geometric normal (`'geometric'`, what the reference scenes use). */
  normals?: GltfNormalMode;
  /** Read textures (default true). Without them materials keep their factors only. */
  textures?: boolean;
  /** Carry `TANGENT` for anisotropic materials. Default: when the file uses `KHR_materials_anisotropy`. */
  tangents?: boolean;
  /** Image decoder for what the exact decoders do not take (not a PNG / JPEG, or every PNG / JPEG with `exactPng` / `exactJpeg` false). Default: `createImageBitmap` + `OffscreenCanvas` (see the module comment); not available in Node. */
  decodeImage?: GltfImageDecoder;
  /** Decode PNG with the exact decoder (`decodePng`) instead of `decodeImage` / the canvas (default true; a custom `decodeImage` still sees every non-PNG image). */
  exactPng?: boolean;
  /** Decode JPEG (bytes `FF D8 FF` or mime type `image/jpeg`) with the exact decoder (`decodeJpeg`, a port of jpeg-js) instead of `decodeImage` / the canvas (default true). */
  exactJpeg?: boolean;
  /** Options of the exact JPEG decoder, e.g. its size caps `maxPixels` (default 2^28) and `maxMemoryBytes` (default 1 GiB); an image over them is skipped with a note. */
  jpeg?: JpegDecodeOptions;
  /**
   * Opt-in decoders for compressed files (none is a dependency of this package): `draco` (draco3d's decoder module, `KHR_draco_mesh_compression`),
   * `meshopt` (meshoptimizer's `MeshoptDecoder`, `EXT_meshopt_compression` / `KHR_meshopt_compression`), `ktx2` (`createBasisKtx2Decoder(basis)`,
   * `KHR_texture_basisu`), `webp` (`EXT_texture_webp`) and `avif` (`EXT_texture_avif`). A file that REQUIRES an extension without its decoder throws and names the option;
   * one that merely lists it falls back to its uncompressed data when it has any. AVIF needs no decoder in a browser (the default image decoder reads it);
   * a file that requires it where nothing can decode it (Node without `decoders.avif` or `decodeImage`) throws, as does an AVIF image that fails to decode.
   */
  decoders?: GltfDecoders;
  /** Base URL of relative `uri`s when `source` is bytes. Default: the source URL, else the page location. */
  baseUrl?: string | URL;
  /** Where `KHR_texture_transform` is applied: `bake` (default, into the mesh uvs, one transform per material) or `slot` (a matrix per texture, exact; P1.4c1). See `GltfSceneOptions.uvTransform`. */
  uvTransform?: 'bake' | 'slot';
  /** Which uv sets the texture slots read: `first` (default: the material's first slot's set) or `slot` (the first slot's and one more, `TextureInput.texCoord`; P1.4c1). See `GltfSceneOptions.uvSets`. */
  uvSets?: 'first' | 'slot';
  /**
   * Meshes that several nodes reference: `bake` (default, one world-space mesh per material) or `keep` (one local-space mesh and one scene-copy instance per node, with
   * its world matrix; mirrored nodes get a mirror twin of the mesh). See `GltfSceneOptions.instancing`. Memory and BVH size fall with the number of copies; the image is the
   * same up to float rounding of the transformed vertices (a ray that grazes an edge may pick the other of two triangles).
   */
  instancing?: 'bake' | 'keep';
  /** Map `occlusionTexture` + `strength` into `RtMaterial.occlusionTexture` / `occlusionStrength` (issue #52, opt-in; only `rtShade` with `shade.occlusion` reads them). See `GltfSceneOptions.occlusion`. Default false. */
  occlusion?: boolean;
  /** `fetch` to use (default the global one): add credentials, caching or progress reporting. */
  fetch?: (url: string) => Promise<Response>;
}

/** What `loadGltf` returns: a complete `SceneCopyInput` plus what the file says about cameras, and how the conversion went. */
export interface GltfSceneInput extends SceneCopyInput {
  meshes: SceneCopyMesh[];
  instances: SceneCopyInstance[];
  materials: RtMaterialInput[];
  textures?: TextureInput[];
  sun: SunInput | null;
  /** `KHR_lights_punctual` point and spot lights (absent when the file has none). */
  punctualLights?: PunctualLightInput[];
  /** Name of each entry of `materials` (the glTF material name, `material<i>`, or `glTF default material`). */
  materialNames: string[];
  /** Perspective cameras of the file, in node order (look-at form: hand one to the path tracer's `setCamera`). */
  cameras: GltfCamera[];
  /** World-space bounds of the triangles. */
  bounds: { min: [number, number, number]; max: [number, number, number] };
  /** Everything dropped or approximated: unsupported extensions, texture slots, lights, images that could not be decoded. */
  notes: string[];
  /** The intermediate scene (groups, converted materials, texture entries, statistics). */
  gltf: GltfScene;
}

/** The default image decoder (browsers and workers). */
export const decodeImageWithCanvas: GltfImageDecoder = async (bytes, mimeType) => {
  if (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas !== 'function') {
    throw new Error('loadGltf: no createImageBitmap / OffscreenCanvas here; pass options.decodeImage (or textures: false)');
  }
  const blob = new Blob([bytes as Uint8Array<ArrayBuffer>], mimeType ? { type: mimeType } : {});
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const { width, height } = bitmap;
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('loadGltf: no 2D context on OffscreenCanvas');
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const pixels = context.getImageData(0, 0, width, height);
  return { width, height, data: new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength) };
};

const SLOT_INFOS = (m: NonNullable<GltfJson['materials']>[number]) => [m.pbrMetallicRoughness?.baseColorTexture, m.pbrMetallicRoughness?.metallicRoughnessTexture, m.normalTexture, m.emissiveTexture,
  m.extensions?.KHR_materials_transmission?.transmissionTexture, m.extensions?.KHR_materials_clearcoat?.clearcoatTexture, m.extensions?.KHR_materials_clearcoat?.clearcoatRoughnessTexture,
  m.extensions?.KHR_materials_specular?.specularTexture, m.extensions?.KHR_materials_specular?.specularColorTexture, m.extensions?.KHR_materials_sheen?.sheenColorTexture, m.extensions?.KHR_materials_sheen?.sheenRoughnessTexture];

/** Images that a mapped texture slot uses (the ones worth decoding). */
function usedImages(json: GltfJson, occlusion = false): number[] {
  const out = new Set<number>();
  for (const m of json.materials ?? []) {
    for (const info of occlusion ? [...SLOT_INFOS(m), m.occlusionTexture] : SLOT_INFOS(m)) {
      const source = info ? json.textures?.[info.index]?.source : undefined;
      if (source !== undefined) out.add(source);
    }
  }
  return [...out].sort((a, b) => a - b);
}

async function imageBytes(json: GltfJson, buffers: readonly Uint8Array[], index: number, resolve: (uri: string) => Promise<Uint8Array>): Promise<{ bytes: Uint8Array; mimeType?: string }> {
  const image = json.images?.[index];
  if (!image) throw new Error(`image ${index} missing`);
  if (image.bufferView !== undefined) {
    const view = json.bufferViews?.[image.bufferView];
    const buffer = view && buffers[view.buffer];
    if (!view || !buffer) throw new Error(`image ${index}: bufferView ${image.bufferView} missing`);
    return { bytes: buffer.subarray(view.byteOffset ?? 0, (view.byteOffset ?? 0) + view.byteLength), ...(image.mimeType ? { mimeType: image.mimeType } : {}) };
  }
  if (image.uri === undefined) throw new Error(`image ${index} has neither bufferView nor uri`);
  return { bytes: await resolve(image.uri), ...(image.mimeType ? { mimeType: image.mimeType } : {}) };
}

/** Loads a glTF 2.0 file (.glb, or .gltf with external or embedded buffers and images) as a scene-copy input. */
export async function loadGltf(source: string | URL | ArrayBuffer | Uint8Array, options: LoadGltfOptions = {}): Promise<GltfSceneInput> {
  const doFetch = options.fetch ?? ((url: string) => fetch(url));
  const pageBase = typeof location !== 'undefined' ? location.href : undefined;
  let bytes: Uint8Array;
  let base: string | undefined;
  if (typeof source === 'string' || source instanceof URL) {
    const url = new URL(String(source), pageBase).href;
    const response = await doFetch(url);
    if (!response.ok) throw new Error(`loadGltf: ${url}: HTTP ${response.status}`);
    bytes = new Uint8Array(await response.arrayBuffer());
    base = options.baseUrl !== undefined ? String(options.baseUrl) : url;
  } else {
    bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
    base = options.baseUrl !== undefined ? String(options.baseUrl) : pageBase;
  }
  const resolve = async (uri: string): Promise<Uint8Array> => {
    const url = uri.startsWith('data:') ? uri : base ? new URL(uri, base).href : uri;
    const response = await doFetch(url);
    if (!response.ok) throw new Error(`loadGltf: ${uri.startsWith('data:') ? 'data: URI' : url}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  };

  let json: GltfJson;
  let bin: Uint8Array | undefined;
  if (isGlb(bytes)) ({ json, bin } = parseGlb(bytes));
  else json = JSON.parse(new TextDecoder().decode(bytes)) as GltfJson;
  const rawBuffers = await Promise.all((json.buffers ?? []).map(async (b, i) => {
    if (b.uri === undefined) {
      // A meshopt fallback buffer is declared without data: its views are all compressed ones (decoded below), or the file is broken.
      if (b.extensions?.EXT_meshopt_compression?.fallback || b.extensions?.KHR_meshopt_compression?.fallback) return new Uint8Array(0);
      if (i !== 0 || !bin) throw new Error(`loadGltf: buffer ${i} has no uri and no GLB BIN chunk`);
      return bin;
    }
    return resolve(b.uri);
  }));
  await gltfDecodersReady(options.decoders);
  const avifRequired = (json.extensionsRequired ?? []).includes('EXT_texture_avif');
  const AVIF_HELP = 'pass options.decoders.avif (an AVIF -> RGBA8 decoder), or textures: false';
  if (avifRequired && (options.textures ?? true) && !options.decoders?.avif && !options.decodeImage && (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas !== 'function')) {
    throw new Error(`loadGltf: the file requires EXT_texture_avif and nothing here decodes AVIF (no createImageBitmap / OffscreenCanvas); ${AVIF_HELP}`);
  }
  const decompressed = gltfDecompress(json, rawBuffers, options.decoders);
  json = decompressed.json;
  const buffers = decompressed.buffers;

  const notes: string[] = [...decompressed.notes];
  const images = new Map<number, GltfDecodedImage>();
  if (options.textures ?? true) {
    const other = options.decodeImage ?? decodeImageWithCanvas;
    const exactPng = options.exactPng ?? true, exactJpeg = options.exactJpeg ?? true;
    const decode = gltfImageDecoder(options.decoders, async (b, m) => {
      if (exactPng && isPng(b)) return decodePng(b);
      if (exactJpeg && !isPng(b) && (isJpeg(b) || m === 'image/jpeg')) return decodeJpeg(b, options.jpeg);
      return other(b, m);
    });
    await Promise.all(usedImages(json, options.occlusion ?? false).map(async (i) => {
      let avif = false;
      try {
        const { bytes: data, mimeType } = await imageBytes(json, buffers, i, resolve);
        avif = isAvif(data) || mimeType === 'image/avif';
        images.set(i, await decode(data, mimeType));
      } catch (error) {
        // A file that REQUIRES AVIF has no other image to fall back to: untextured would be a silently wrong scene.
        if (avif && avifRequired) throw new Error(`loadGltf: image ${i}: the file requires EXT_texture_avif and this AVIF image could not be decoded (${(error as Error).message}); ${AVIF_HELP}`);
        notes.push(`image ${i}: ${(error as Error).message}`);
      }
    }));
  }
  const tangents = options.tangents ?? (json.extensionsUsed ?? []).includes('KHR_materials_anisotropy');
  const scene = gltfSceneFromJson(json, buffers, {
    normals: options.normals ?? 'shading',
    uvs: options.textures ?? true,
    ...(options.uvTransform ? { uvTransform: options.uvTransform } : {}),
    ...(options.uvSets ? { uvSets: options.uvSets } : {}),
    ...(options.instancing ? { instancing: options.instancing } : {}),
    ...(options.occlusion ? { occlusion: true } : {}),
    tangents,
    imageSize: (i) => {
      const image = images.get(i);
      if (!image) throw new Error(options.textures === false ? 'textures are off' : 'not decoded');
      return { width: image.width, height: image.height };
    },
  });
  const input = gltfSceneToInput(scene, images);
  input.notes.unshift(...notes);
  return input;
}

/** `gltfSceneFromJson` output + decoded images (by glTF image index) -> a scene-copy input. `loadGltf` is this after reading the file. */
export function gltfSceneToInput(scene: GltfScene, images: ReadonlyMap<number, GltfDecodedImage>): GltfSceneInput {
  const textures: TextureInput[] = [];
  const textureIndex = new Map<string, number>();
  for (const t of scene.textures) {
    const image = images.get(t.image);
    if (!image) continue;
    textureIndex.set(t.key, textures.length);
    textures.push({ width: image.width, height: image.height, data: image.data, colorSpace: t.colorSpace, wrap: t.wrap, label: t.key, ...(t.uvTransform ? { uvTransform: t.uvTransform } : {}), ...(t.texCoord === 1 ? { texCoord: 1 as const } : {}) });
  }
  const texture = (key: string): number => {
    const i = textureIndex.get(key);
    if (i === undefined) throw new RangeError(`texture '${key}' was not decoded`);
    return i;
  };
  const entries = [...scene.materials, ...(scene.defaultMaterial ? [scene.defaultMaterial] : [])];
  // Issue #52: the occlusion slot (`occlusion: true` only) is not an OpenPBR parameter; it rides next to the converted material.
  const materials = entries.map((m) => {
    const material = openPbrToRtMaterial(m.params, texture);
    const occ = m.slots.occlusionTexture;
    return occ ? { ...material, occlusionTexture: texture(occ.key), occlusionStrength: m.occlusionStrength ?? 1 } : material;
  });
  const materialNames = entries.map((m) => m.name ?? (m.index < 0 ? 'glTF default material' : `material${m.index}`));
  const materialOf = (gltfIndex: number): number => (gltfIndex < 0 ? scene.materials.length : gltfIndex);

  const meshes: SceneCopyMesh[] = [];
  const instances: SceneCopyInstance[] = [];
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  for (const group of scene.groups) {
    const { positions, normals, indices, uvs, uvs1, tangents } = group.mesh;
    meshes.push({ positions, normals, indices, ...(uvs ? { uvs } : {}), ...(uvs1 ? { uvs1 } : {}), ...(tangents ? { tangents } : {}) });
    instances.push({ meshIndex: meshes.length - 1, instanceIndex: meshes.length - 1, objectToWorld: identity, material: materialOf(group.materialIndex), mask: 0x01 });
  }

  for (const inst of scene.instanced) {
    const { positions, normals, indices, uvs, uvs1, tangents } = inst.geometry;
    meshes.push({ positions, normals, indices, ...(uvs ? { uvs } : {}), ...(uvs1 ? { uvs1 } : {}), ...(tangents ? { tangents } : {}) });
    for (const node of inst.instances) instances.push({ meshIndex: meshes.length - 1, instanceIndex: instances.length, objectToWorld: node.objectToWorld, material: materialOf(inst.materialIndex), mask: 0x01 });
  }

  const light = scene.lights[0];
  const sun: SunInput | null = light ? { direction: light.direction, irradiance: light.irradiance } : null;
  const notes = [...scene.notes];
  if (scene.lights.length > 1) notes.push(`${scene.lights.length} directional lights: the scene copy holds one sun, the first is used`);
  if (scene.unsupportedLights.length) notes.push(`lights not mapped: ${scene.unsupportedLights.join(', ')}`);
  return {
    meshes, instances, materials, materialNames, ...(textures.length ? { textures } : {}), sun, ...(scene.punctual.length ? { punctualLights: scene.punctual.map((p): PunctualLightInput => (p.type === 'point' ? { type: 'point', position: p.position, intensity: p.intensity } : { type: 'spot', position: p.position, direction: p.direction, intensity: p.intensity, innerConeAngle: p.innerConeAngle, outerConeAngle: p.outerConeAngle })) } : {}), environment: null,
    cameras: scene.cameras, bounds: scene.stats.bounds, notes, gltf: scene,
  };
}
