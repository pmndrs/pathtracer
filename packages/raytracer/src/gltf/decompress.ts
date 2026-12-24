/**
 * Opt-in decoders for compressed glTF content: `KHR_draco_mesh_compression`, `EXT_meshopt_compression` / `KHR_meshopt_compression`
 * (geometry) and `KHR_texture_basisu` (KTX2) / `EXT_texture_webp` / `EXT_texture_avif` (images). Nothing here is a dependency of the package: the caller hands
 * in already initialised decoder modules (`LoadGltfOptions.decoders`, the way three's GLTFLoader takes a DRACOLoader / MeshoptDecoder /
 * KTX2Loader), and `gltfDecompress` is a SYNCHRONOUS pure function over them, so Node scripts that read glTF synchronously (the bench) can use it
 * after one `await` at start-up.
 *
 * Geometry is rewritten to plain glTF: every decoded accessor / buffer view points into one new buffer appended to `buffers`, the compression
 * extensions are removed from the primitives and views, and the handled names leave `extensionsUsed` / `extensionsRequired`. A file that uses none of
 * the extensions comes back as the SAME `json` and `buffers` objects (output of every existing scene stays byte-identical).
 *
 * Decoder interfaces are structural subsets of `draco3d`'s `DecoderModule` (`createDecoderModule()`) and `meshoptimizer`'s `MeshoptDecoder`.
 */
import type { GltfDecodedImage, GltfImageDecoder } from './load.ts';
import { GLTF_COMPONENT, GLTF_NCOMP } from './read.ts';
import type { GltfJson } from './read.ts';

/** `meshoptimizer`'s `MeshoptDecoder` (wait for `ready` before the first call). */
export interface GltfMeshoptDecoder {
  ready?: Promise<unknown>;
  decodeGltfBuffer(target: Uint8Array, count: number, size: number, source: Uint8Array, mode: string, filter?: string): void;
}

/** The part of `draco3d`'s decoder module that is used (`await draco3d.createDecoderModule()`). */
export interface GltfDracoModule {
  Decoder: new () => DracoDecoderLike;
  DecoderBuffer: new () => DracoBufferLike;
  Mesh: new () => DracoMeshLike;
  destroy(object: unknown): void;
  _malloc(bytes: number): number;
  _free(pointer: number): void;
  TRIANGULAR_MESH: unknown;
  DT_FLOAT32: unknown; DT_INT8: unknown; DT_INT16: unknown; DT_INT32: unknown; DT_UINT8: unknown; DT_UINT16: unknown; DT_UINT32: unknown;
  HEAPU8: Uint8Array;
}

interface DracoStatus { ok(): boolean; error_msg(): string }
interface DracoBufferLike { Init(data: Int8Array, size: number): void }
interface DracoMeshLike { ptr: number; num_faces(): number; num_points(): number }
interface DracoDecoderLike {
  GetEncodedGeometryType(buffer: DracoBufferLike): unknown;
  DecodeBufferToMesh(buffer: DracoBufferLike, mesh: DracoMeshLike): DracoStatus;
  GetTrianglesUInt32Array(mesh: DracoMeshLike, bytes: number, pointer: number): boolean;
  GetAttributeByUniqueId(mesh: DracoMeshLike, id: number): { num_components(): number };
  GetAttributeDataArrayForAllPoints(mesh: DracoMeshLike, attribute: unknown, type: unknown, bytes: number, pointer: number): boolean;
}

/** Decodes a KTX2 (Basis Universal) or WebP image to RGBA8, row 0 = top. May be synchronous. */
export type GltfImageDecoderSync = (bytes: Uint8Array, mimeType?: string) => GltfDecodedImage | Promise<GltfDecodedImage>;

export interface GltfDecoders {
  draco?: GltfDracoModule;
  meshopt?: GltfMeshoptDecoder;
  /** KTX2 -> RGBA8 (see `createBasisKtx2Decoder`). */
  ktx2?: GltfImageDecoderSync;
  /** WebP -> RGBA8. */
  webp?: GltfImageDecoderSync;
  /**
   * AVIF -> RGBA8 (`EXT_texture_avif`). Optional in a browser: without it AVIF bytes go to the default image decoder (`createImageBitmap`, which
   * Chrome, Firefox and Safari 16.4+ decode). Needed where that does not exist (Node), or to decode off the browser's colour management.
   */
  avif?: GltfImageDecoderSync;
}

const DRACO = 'KHR_draco_mesh_compression';
const MESHOPT_NAMES = ['EXT_meshopt_compression', 'KHR_meshopt_compression'] as const;
const BASISU = 'KHR_texture_basisu';
const WEBP = 'EXT_texture_webp';
const AVIF = 'EXT_texture_avif';

/** Waits for every decoder that has a `ready` promise (meshopt). Call once before `gltfDecompress`. */
export async function gltfDecodersReady(decoders: GltfDecoders | undefined): Promise<void> {
  if (decoders?.meshopt?.ready) await decoders.meshopt.ready;
}

/** The compression extensions a file lists in `extensionsUsed` / `extensionsRequired`. */
export function gltfCompression(json: GltfJson): { draco: boolean; meshopt: boolean; ktx2: boolean; webp: boolean; avif: boolean; required: string[] } {
  const used = new Set([...(json.extensionsUsed ?? []), ...(json.extensionsRequired ?? [])]);
  return {
    draco: used.has(DRACO), meshopt: MESHOPT_NAMES.some((n) => used.has(n)), ktx2: used.has(BASISU), webp: used.has(WEBP), avif: used.has(AVIF),
    required: (json.extensionsRequired ?? []).filter((e) => e === DRACO || (MESHOPT_NAMES as readonly string[]).includes(e) || e === BASISU || e === WEBP || e === AVIF),
  };
}

/** Does `gltfDecompress` have anything to do for this file? (Texture-only extensions count: they rewrite `texture.source`.) */
export function gltfNeedsDecompress(json: GltfJson): boolean {
  const c = gltfCompression(json);
  return c.draco || c.meshopt || c.ktx2 || c.webp || c.avif;
}

const KTX2_MAGIC = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
export const isKtx2 = (b: Uint8Array): boolean => b.length >= 12 && KTX2_MAGIC.every((v, i) => b[i] === v);
export const isWebp = (b: Uint8Array): boolean => b.length >= 12 && b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50;
/** An ISO BMFF file whose `ftyp` box names the `avif` (still) or `avis` (sequence) brand, as the major brand or among the compatible ones. */
export function isAvif(b: Uint8Array): boolean {
  if (b.length < 16 || b[4] !== 0x66 || b[5] !== 0x74 || b[6] !== 0x79 || b[7] !== 0x70) return false;
  const size = Math.min(((b[0]! << 24) | (b[1]! << 16) | (b[2]! << 8) | b[3]!) >>> 0, b.length);
  const brand = (o: number): boolean => b[o] === 0x61 && b[o + 1] === 0x76 && b[o + 2] === 0x69 && (b[o + 3] === 0x66 || b[o + 3] === 0x73);
  if (brand(8)) return true;
  for (let o = 16; o + 4 <= size; o += 4) if (brand(o)) return true;
  return false;
}

/**
 * An image decoder that sends KTX2, WebP and AVIF bytes (by magic, then by mime type) to `decoders.ktx2` / `decoders.webp` / `decoders.avif` and
 * everything else to `fallback`. Without the matching decoder the error names the option to pass; AVIF is the exception: without `decoders.avif`
 * it goes to `fallback` (a browser decodes it), and `loadGltf` refuses a file that requires AVIF where nothing can decode it.
 */
export function gltfImageDecoder(decoders: GltfDecoders | undefined, fallback: GltfImageDecoder): GltfImageDecoder {
  return async (bytes, mimeType) => {
    if (isKtx2(bytes) || mimeType === 'image/ktx2') {
      if (!decoders?.ktx2) throw new Error('KTX2 image: pass options.decoders.ktx2 (createBasisKtx2Decoder)');
      return decoders.ktx2(bytes, mimeType);
    }
    if (isWebp(bytes) || mimeType === 'image/webp') {
      if (!decoders?.webp) throw new Error('WebP image: pass options.decoders.webp');
      return decoders.webp(bytes, mimeType);
    }
    if (decoders?.avif && (isAvif(bytes) || mimeType === 'image/avif')) return decoders.avif(bytes, mimeType);
    return fallback(bytes, mimeType);
  };
}

const DRACO_TYPES: Record<number, { key: 'DT_FLOAT32' | 'DT_INT8' | 'DT_INT16' | 'DT_INT32' | 'DT_UINT8' | 'DT_UINT16' | 'DT_UINT32' }> = {
  5120: { key: 'DT_INT8' }, 5121: { key: 'DT_UINT8' }, 5122: { key: 'DT_INT16' }, 5123: { key: 'DT_UINT16' }, 5125: { key: 'DT_UINT32' }, 5126: { key: 'DT_FLOAT32' },
};

/** Typed output chunks appended as ONE new glTF buffer (4-byte aligned views). */
class Appender {
  readonly chunks: Uint8Array[] = [];
  length = 0;
  readonly json: GltfJson;
  readonly bufferIndex: number;
  constructor(json: GltfJson, bufferIndex: number) { this.json = json; this.bufferIndex = bufferIndex; }
  /** Appends `data` (4-byte aligned) and returns its byte offset in the new buffer. */
  place(data: Uint8Array): number {
    const pad = (4 - (this.length & 3)) & 3;
    if (pad) { this.chunks.push(new Uint8Array(pad)); this.length += pad; }
    const offset = this.length;
    this.chunks.push(data);
    this.length += data.byteLength;
    return offset;
  }
  /** Adds `data` as a new bufferView and returns its index. */
  view(data: Uint8Array): number {
    const views = (this.json.bufferViews ??= []);
    views.push({ buffer: this.bufferIndex, byteOffset: this.place(data), byteLength: data.byteLength });
    return views.length - 1;
  }
  finish(): Uint8Array {
    const out = new Uint8Array(this.length);
    let o = 0;
    for (const c of this.chunks) { out.set(c, o); o += c.byteLength; }
    return out;
  }
}

function dracoDecode(D: GltfDracoModule, source: Uint8Array, json: GltfJson, prim: NonNullable<GltfJson['meshes']>[number]['primitives'][number], attributes: Record<string, number>, out: Appender): void {
  const decoder = new D.Decoder();
  const buffer = new D.DecoderBuffer();
  const mesh = new D.Mesh();
  try {
    buffer.Init(new Int8Array(source.buffer, source.byteOffset, source.byteLength), source.byteLength);
    if (decoder.GetEncodedGeometryType(buffer) !== D.TRIANGULAR_MESH) throw new Error('Draco geometry is not a triangle mesh');
    const status = decoder.DecodeBufferToMesh(buffer, mesh);
    if (!status.ok() || mesh.ptr === 0) throw new Error(`Draco decode failed: ${status.error_msg()}`);
    const numPoints: number = mesh.num_points();
    const take = (bytes: number, fill: (pointer: number) => void): Uint8Array => {
      const pointer = D._malloc(bytes);
      try { fill(pointer); return D.HEAPU8.slice(pointer, pointer + bytes); } finally { D._free(pointer); }
    };
    // Indices: Draco always yields u32; the accessor keeps its own component type.
    if (prim.indices !== undefined) {
      const acc = json.accessors![prim.indices]!;
      const n = mesh.num_faces() * 3;
      if (n !== acc.count) throw new Error(`Draco mesh has ${n} indices, accessor ${prim.indices} says ${acc.count}`);
      const u32 = new Uint32Array(take(n * 4, (p) => { if (!decoder.GetTrianglesUInt32Array(mesh, n * 4, p)) throw new Error('Draco: no triangles'); }).buffer);
      let data: Uint8Array;
      if (acc.componentType === 5125) data = new Uint8Array(u32.buffer);
      else if (acc.componentType === 5123) { if (numPoints > 65536) throw new Error('Draco: u16 index accessor with more than 65536 points'); data = new Uint8Array(Uint16Array.from(u32).buffer); }
      else if (acc.componentType === 5121) data = Uint8Array.from(u32);
      else throw new Error(`Draco: index accessor componentType ${acc.componentType}`);
      acc.bufferView = out.view(data);
      delete acc.byteOffset;
    }
    for (const [semantic, uniqueId] of Object.entries(attributes)) {
      const accIndex = prim.attributes[semantic];
      const acc = accIndex === undefined ? undefined : json.accessors![accIndex];
      if (!acc) throw new Error(`Draco attribute ${semantic} has no accessor`);
      const attr = decoder.GetAttributeByUniqueId(mesh, uniqueId);
      const comps = GLTF_NCOMP[acc.type]!;
      const type = DRACO_TYPES[acc.componentType];
      if (!type) throw new Error(`Draco ${semantic}: accessor componentType ${acc.componentType}`);
      if (attr.num_components() !== comps) throw new Error(`Draco ${semantic}: ${attr.num_components()} components, accessor ${acc.type}`);
      if (numPoints !== acc.count) throw new Error(`Draco ${semantic}: ${numPoints} points, accessor count ${acc.count}`);
      const bytes = numPoints * comps * GLTF_COMPONENT[acc.componentType]!.bytes;
      const data = take(bytes, (p) => { if (!decoder.GetAttributeDataArrayForAllPoints(mesh, attr, D[type.key], bytes, p)) throw new Error(`Draco: cannot read ${semantic}`); });
      acc.bufferView = out.view(data);
      delete acc.byteOffset;
    }
  } finally {
    D.destroy(mesh);
    D.destroy(buffer);
    D.destroy(decoder);
  }
}

/** The extension object on a compressed bufferView. */
interface MeshoptViewExtension { buffer: number; byteOffset?: number; byteLength: number; byteStride: number; mode: string; count: number; filter?: string }

export interface GltfDecompressed { json: GltfJson; buffers: readonly Uint8Array[]; notes: string[] }

/**
 * Decodes the compressed content of a parsed glTF (`buffers[i]` = bytes of `json.buffers[i]`). Returns the input untouched when the file uses no
 * compression extension. A used extension without its decoder is ignored when the file does not REQUIRE it (the uncompressed fallback data is
 * then in the file), else it throws and names the decoder to pass. Texture extensions only fill `texture.source` (when the fallback source is
 * absent); the image bytes are decoded later by `gltfImageDecoder`.
 */
export function gltfDecompress(input: GltfJson, inputBuffers: readonly Uint8Array[], decoders: GltfDecoders = {}): GltfDecompressed {
  const c = gltfCompression(input);
  if (!(c.draco || c.meshopt || c.ktx2 || c.webp || c.avif)) return { json: input, buffers: inputBuffers, notes: [] };
  const json = structuredClone(input);
  const notes: string[] = [];
  const required = new Set(json.extensionsRequired ?? []);
  const handled = new Set<string>();
  const out = new Appender(json, (json.buffers ??= []).length);
  let wrote = false;

  // Geometry: meshopt buffer views.
  if (c.meshopt) {
    const name = MESHOPT_NAMES.find((n) => json.extensionsUsed?.includes(n) || json.extensionsRequired?.includes(n))!;
    const views = json.bufferViews ?? [];
    const compressed = views.map((v) => ({ v, e: MESHOPT_NAMES.map((n) => v.extensions?.[n]).find((x) => x) as MeshoptViewExtension | undefined })).filter((x): x is { v: typeof x.v; e: MeshoptViewExtension } => !!x.e);
    if (compressed.length && !decoders.meshopt) {
      if (MESHOPT_NAMES.some((n) => required.has(n))) throw new Error(`loadGltf: the file requires ${name}; pass options.decoders.meshopt (meshoptimizer's MeshoptDecoder)`);
      notes.push(`${name}: no decoder given, the uncompressed fallback buffers are read`);
    } else if (compressed.length) {
      for (const { v, e } of compressed) {
        const src = inputBuffers[e.buffer];
        if (!src) throw new Error(`${name}: compressed view reads buffer ${e.buffer}, which is missing`);
        const source = src.subarray(e.byteOffset ?? 0, (e.byteOffset ?? 0) + e.byteLength);
        const target = new Uint8Array(e.count * e.byteStride);
        decoders.meshopt!.decodeGltfBuffer(target, e.count, e.byteStride, source, e.mode, e.filter ?? 'NONE');
        // The view becomes the decoded one in place (accessors keep their bufferView index); `byteStride` stays.
        v.buffer = out.bufferIndex; v.byteOffset = out.place(target); v.byteLength = target.byteLength;
        for (const n of MESHOPT_NAMES) delete v.extensions?.[n];
        if (v.extensions && !Object.keys(v.extensions).length) delete v.extensions;
        wrote = true;
      }
      for (const n of MESHOPT_NAMES) handled.add(n);
    }
  }

  // Geometry: Draco primitives.
  if (c.draco) {
    const prims = (json.meshes ?? []).flatMap((m) => m.primitives).filter((p) => p.extensions?.[DRACO]);
    if (prims.length && !decoders.draco) {
      // Without a fallback (accessors that have a bufferView of their own) the geometry only exists in compressed form.
      const hasFallback = prims.every((p) => json.accessors?.[p.attributes['POSITION']!]?.bufferView !== undefined);
      if (required.has(DRACO) || !hasFallback) throw new Error(`loadGltf: the file requires ${DRACO}; pass options.decoders.draco (draco3d's createDecoderModule())`);
      notes.push(`${DRACO}: no decoder given, the uncompressed fallback accessors are read`);
    } else if (prims.length) {
      for (const prim of prims) {
        const ext = prim.extensions![DRACO] as { bufferView: number; attributes: Record<string, number> };
        const view = json.bufferViews?.[ext.bufferView];
        const buf = view && inputBuffers[view.buffer];
        if (!view || !buf) throw new Error(`${DRACO}: bufferView ${ext.bufferView} missing`);
        const start = view.byteOffset ?? 0;
        dracoDecode(decoders.draco!, buf.subarray(start, start + view.byteLength), json, prim, ext.attributes, out);
        delete prim.extensions![DRACO];
        if (!Object.keys(prim.extensions!).length) delete prim.extensions;
        wrote = true;
      }
      handled.add(DRACO);
    }
  }
  if (wrote) json.buffers!.push({ byteLength: out.length });

  // Textures: the extension's image becomes the source when the texture has no plain one.
  for (const [name, flag] of [[BASISU, c.ktx2], [WEBP, c.webp], [AVIF, c.avif]] as const) {
    if (!flag) continue;
    let any = false;
    for (const t of json.textures ?? []) {
      const ext = t.extensions?.[name] as { source?: number } | undefined;
      if (ext?.source !== undefined && t.source === undefined) { t.source = ext.source; any = true; }
    }
    if (any) handled.add(name);
  }

  const strip = (list: string[] | undefined): string[] | undefined => list?.filter((e) => !handled.has(e));
  if (json.extensionsUsed) json.extensionsUsed = strip(json.extensionsUsed)!;
  if (json.extensionsRequired) json.extensionsRequired = strip(json.extensionsRequired)!;
  return { json, buffers: wrote ? [...inputBuffers, out.finish()] : inputBuffers, notes };
}
