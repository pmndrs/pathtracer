/**
 * Draco / meshopt / KTX2 decoding in `loadGltf` (S8 / P1.4c3).
 *
 * Part 1 needs no download: a procedural sphere is compressed in the test with the same libraries' ENCODERS (draco3d, meshoptimizer) and loaded back,
 * so the decoders, the buffer / accessor rewriting and the option plumbing are covered offline. Part 2 compares Khronos sample models with their
 * uncompressed twins (`node bench/assets/fetch.ts --only gltf-decoders-<Model>`: Box, Duck, BrainStem, MeshoptCubeTest, CarConcept); each pair skips when its files are absent
 * (like the Tier 1 goldens). `node bench/gltf-decoders-check.ts` prints the same numbers.
 */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { describe, expect, it } from 'vitest';
import { gltfCompression, gltfDecompress, loadGltf } from '@pmndrs/raytracer';
import type { GltfJson, GltfSceneInput } from '@pmndrs/raytracer';
import { decoderPairPaths, DECODER_PAIRS } from '../gltf-decoders-check.ts';
import { compareGltfGeometry, compareGltfTextures, loadGltfFile } from './gltf-decoders-compare.ts';
import { benchGltfDecoders } from './gltf-decoders.ts';
import { decodeImage, imageSize } from './image-decode.ts';
import { WEBP_LOSSLESS_B64, WEBP_LOSSY_ALPHA_B64, WEBP_SIZE, webpExpectedPixel } from './image-decode.testdata.ts';
import { toGltf } from '../exporters/gltf.ts';
import { readGlbMeshes } from '../adapters/shared/glb.ts';
import { ASSETS_DIR } from './assets-dir.ts';
import { loadFileGeometry } from './file-geometry.ts';
import { gltfSceneDescFromFile } from './gltf-scene-desc.ts';
import { generateTexture } from './textures.ts';
import { sceneDescToCopyInput } from './to-scene-copy.ts';

const require = createRequire(import.meta.url);
const { MeshoptEncoder } = (await import('meshoptimizer')) as unknown as { MeshoptEncoder: { ready: Promise<void>; encodeGltfBuffer(source: Uint8Array, count: number, size: number, mode: string): Uint8Array; encodeFilterOct(source: Float32Array, count: number, stride: number, bits: number): Uint8Array } };
await MeshoptEncoder.ready;
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- draco3d's encoder module is only used through its documented calls below
const dracoEncoder = await (require('draco3d') as { createEncoderModule(): Promise<any> }).createEncoderModule();

// --- a procedural UV sphere --------------------------------------------------------------------------------------------------------------------
function sphere(segments = 24, rings = 16): { positions: Float32Array; normals: Float32Array; uvs: Float32Array; indices: Uint16Array } {
  const positions: number[] = [], normals: number[] = [], uvs: number[] = [], indices: number[] = [];
  for (let r = 0; r <= rings; r++) for (let s = 0; s <= segments; s++) {
    const theta = (r / rings) * Math.PI, phi = (s / segments) * 2 * Math.PI;
    const n = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
    positions.push(n[0]! * 1.5, n[1]! * 1.5 + 1, n[2]! * 1.5);
    normals.push(...n);
    uvs.push(s / segments, r / rings);
  }
  for (let r = 0; r < rings; r++) for (let s = 0; s < segments; s++) {
    const a = r * (segments + 1) + s, b = a + segments + 1;
    // No degenerate triangles at the poles (Draco drops them, which would change the accessor count).
    if (r > 0) indices.push(a, b, a + 1);
    if (r < rings - 1) indices.push(a + 1, b, b + 1);
  }
  // Drop the vertices no triangle uses (the poles' extra copies): Draco does, and the accessor counts must then agree.
  const used = [...new Set(indices)].sort((p, q) => p - q), remap = new Map(used.map((v, i) => [v, i]));
  const pick = (a: number[], k: number): Float32Array => Float32Array.from(used.flatMap((v) => a.slice(v * k, v * k + k)));
  return { positions: pick(positions, 3), normals: pick(normals, 3), uvs: pick(uvs, 2), indices: Uint16Array.from(indices, (v) => remap.get(v)!) };
}

const bytesOf = (a: ArrayBufferView): Uint8Array => new Uint8Array(a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength));

function glb(json: unknown, bin: Uint8Array): Uint8Array {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = (text.length + 3) & ~3, binLength = (bin.length + 3) & ~3;
  const out = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, out.length, true);
  dv.setUint32(12, jsonLength, true); dv.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jsonLength); out.set(text, 20);
  dv.setUint32(20 + jsonLength, binLength, true); dv.setUint32(24 + jsonLength, 0x004e4942, true);
  out.set(bin, 28 + jsonLength);
  return out;
}

class Bin {
  chunks: Uint8Array[] = [];
  length = 0;
  add(data: Uint8Array): { offset: number; length: number } {
    const pad = (4 - (this.length & 3)) & 3;
    if (pad) { this.chunks.push(new Uint8Array(pad)); this.length += pad; }
    const offset = this.length;
    this.chunks.push(data); this.length += data.length;
    return { offset, length: data.length };
  }
  bytes(): Uint8Array {
    const out = new Uint8Array(this.length);
    let o = 0;
    for (const c of this.chunks) { out.set(c, o); o += c.length; }
    return out;
  }
}

const NODE = { nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }], scene: 0, materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 0.5 } }] };

/** The sphere as plain glTF (float attributes, u16 indices). */
function plainGlb(): Uint8Array {
  const m = sphere(), bin = new Bin();
  const views = [m.positions, m.normals, m.uvs, m.indices].map((a) => { const p = bin.add(bytesOf(a)); return { buffer: 0, byteOffset: p.offset, byteLength: p.length }; });
  const n = m.positions.length / 3;
  return glb({
    asset: { version: '2.0' }, ...NODE, buffers: [{ byteLength: bin.length }], bufferViews: views,
    accessors: [
      { bufferView: 0, componentType: 5126, count: n, type: 'VEC3', min: [-1.5, -0.5, -1.5], max: [1.5, 2.5, 1.5] },
      { bufferView: 1, componentType: 5126, count: n, type: 'VEC3' }, { bufferView: 2, componentType: 5126, count: n, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: m.indices.length, type: 'SCALAR' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
  }, bin.bytes());
}

/** The sphere through Draco (14-bit positions, 10-bit normals, 12-bit uvs). */
function dracoGlb(required: boolean): Uint8Array {
  const E = dracoEncoder, m = sphere();
  const encoder = new E.Encoder(), builder = new E.MeshBuilder(), mesh = new E.Mesh();
  const n = m.positions.length / 3;
  builder.AddFacesToMesh(mesh, m.indices.length / 3, Uint32Array.from(m.indices));
  const ids = { POSITION: builder.AddFloatAttribute(mesh, E.POSITION, n, 3, m.positions), NORMAL: builder.AddFloatAttribute(mesh, E.NORMAL, n, 3, m.normals), TEXCOORD_0: builder.AddFloatAttribute(mesh, E.TEX_COORD, n, 2, m.uvs) };
  encoder.SetSpeedOptions(5, 5);
  encoder.SetAttributeQuantization(E.POSITION, 14); encoder.SetAttributeQuantization(E.NORMAL, 10); encoder.SetAttributeQuantization(E.TEX_COORD, 12);
  encoder.SetEncodingMethod(E.MESH_EDGEBREAKER_ENCODING);
  const out = new E.DracoInt8Array();
  const length = encoder.EncodeMeshToDracoBuffer(mesh, out);
  expect(length).toBeGreaterThan(0);
  const data = new Uint8Array(length);
  for (let i = 0; i < length; i++) data[i] = out.GetValue(i) & 0xff;
  E.destroy(out); E.destroy(mesh); E.destroy(builder); E.destroy(encoder);
  const bin = new Bin(), p = bin.add(data);
  return glb({
    asset: { version: '2.0' }, ...NODE, extensionsUsed: ['KHR_draco_mesh_compression'], ...(required ? { extensionsRequired: ['KHR_draco_mesh_compression'] } : {}),
    buffers: [{ byteLength: bin.length }], bufferViews: [{ buffer: 0, byteOffset: p.offset, byteLength: p.length }],
    accessors: [
      { componentType: 5126, count: n, type: 'VEC3', min: [-1.5, -0.5, -1.5], max: [1.5, 2.5, 1.5] },
      { componentType: 5126, count: n, type: 'VEC3' }, { componentType: 5126, count: n, type: 'VEC2' },
      { componentType: 5123, count: m.indices.length, type: 'SCALAR' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0, extensions: { KHR_draco_mesh_compression: { bufferView: 0, attributes: ids } } }] }],
  }, bin.bytes());
}

/**
 * The sphere through meshopt: positions and uvs as lossless float ATTRIBUTES, normals as 8-bit octahedral (filter OCTAHEDRAL, BYTE VEC3 stride 4), indices as TRIANGLES (u32).
 * The uncompressed data is ALSO in the file as a fallback buffer that the views point at (`fallback`), so a loader without a decoder reads that.
 */
function meshoptGlb(required: boolean, name = 'EXT_meshopt_compression'): Uint8Array {
  const m = sphere(), n = m.positions.length / 3, bin = new Bin();
  const indices32 = Uint32Array.from(m.indices);
  const normals4 = new Float32Array(n * 4); // encodeFilterOct reads xyzw
  for (let i = 0; i < n; i++) normals4.set(m.normals.subarray(i * 3, i * 3 + 3), i * 4);
  const octNormals = MeshoptEncoder.encodeFilterOct(normals4, n, 4, 8); // 4 bytes per vertex
  const sources: { raw: Uint8Array; stride: number; mode: string; filter?: string; count: number }[] = [
    { raw: bytesOf(m.positions), stride: 12, mode: 'ATTRIBUTES', count: n },
    { raw: octNormals, stride: 4, mode: 'ATTRIBUTES', filter: 'OCTAHEDRAL', count: n },
    { raw: bytesOf(m.uvs), stride: 8, mode: 'ATTRIBUTES', count: n },
    { raw: bytesOf(indices32), stride: 4, mode: 'TRIANGLES', count: indices32.length },
  ];
  const fallback = new Bin();
  const views = sources.map((s) => {
    const compressed = bin.add(MeshoptEncoder.encodeGltfBuffer(s.raw, s.count, s.stride, s.mode));
    const plain = fallback.add(s.filter === 'OCTAHEDRAL' ? decodeOct(s.raw, n) : s.raw);
    return {
      buffer: 1, byteOffset: plain.offset, byteLength: s.count * s.stride, ...(s.mode === 'ATTRIBUTES' ? { byteStride: s.stride } : {}),
      extensions: { [name]: { buffer: 0, byteOffset: compressed.offset, byteLength: compressed.length, byteStride: s.stride, mode: s.mode, count: s.count, ...(s.filter ? { filter: s.filter } : {}) } },
    };
  });
  const plainBytes = fallback.bytes();
  const uri = `data:application/octet-stream;base64,${Buffer.from(plainBytes).toString('base64')}`;
  return glb({
    asset: { version: '2.0' }, ...NODE, extensionsUsed: [name], ...(required ? { extensionsRequired: [name] } : {}),
    buffers: [{ byteLength: bin.length }, { byteLength: plainBytes.length, ...(required ? { extensions: { [name]: { fallback: true } } } : { uri }) }],
    bufferViews: views,
    accessors: [
      { bufferView: 0, componentType: 5126, count: n, type: 'VEC3', min: [-1.5, -0.5, -1.5], max: [1.5, 2.5, 1.5] },
      { bufferView: 1, componentType: 5120, normalized: true, count: n, type: 'VEC3' }, { bufferView: 2, componentType: 5126, count: n, type: 'VEC2' },
      { bufferView: 3, componentType: 5125, count: indices32.length, type: 'SCALAR' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
  }, bin.bytes());
}

/** What the OCTAHEDRAL filter decodes to, computed with the same library on the encoded bytes (the fallback copy of the normals). */
function decodeOct(encoded: Uint8Array, count: number): Uint8Array {
  const out = new Uint8Array(count * 4);
  (benchGltfDecoders.meshopt as { decodeGltfBuffer(t: Uint8Array, c: number, s: number, src: Uint8Array, mode: string, filter?: string): void }).decodeGltfBuffer(out, count, 4, MeshoptEncoder.encodeGltfBuffer(encoded, count, 4, 'ATTRIBUTES'), 'ATTRIBUTES', 'OCTAHEDRAL');
  return out;
}

const decoders = benchGltfDecoders;
const load = (file: Uint8Array, options: Parameters<typeof loadGltf>[1] = {}): Promise<GltfSceneInput> => loadGltf(file, { textures: false, ...options });

describe('synthetic compressed glTF (encoded in the test)', () => {
  it('Draco: geometry within 14-bit quantisation of the plain file, same triangles', async () => {
    const plain = await load(plainGlb());
    const draco = await load(dracoGlb(true), { decoders });
    const g = compareGltfGeometry(plain, draco, 1e-3);
    expect(g.triangles).toBe(24 * 16 * 2 - 2 * 24);
    expect(g.unmatchedTriangles).toBe(0);
    expect(g.extraTriangles).toBe(0);
    expect(g.attributeMismatch).toEqual([]);
    expect(g.maxPositionError).toBeLessThan(5e-4); // 14 bits over ~4 m: half a step is 1.2e-4 m per axis
    expect(g.maxNormalAngle).toBeLessThan(0.05);
    expect(draco.notes).toEqual([]);
  });

  it.each(['EXT_meshopt_compression', 'KHR_meshopt_compression'])('%s: lossless positions are exact (the index codec may rotate a triangle\'s corners), filtered normals within 8 bits', async (name) => {
    const plain = await load(plainGlb());
    const meshopt = await load(meshoptGlb(true, name), { decoders });
    const g = compareGltfGeometry(plain, meshopt, 1e-6);
    expect(g.triangles).toBe(24 * 16 * 2 - 2 * 24);
    expect(g.unmatchedTriangles).toBe(0);
    expect(g.maxPositionError).toBe(0);
    expect(g.maxNormalAngle).toBeLessThan(0.03); // 8-bit octahedral: about 0.9 degrees worst case
  });

  it('meshopt that is only listed (not required) reads the fallback data when no decoder is given, and the compressed data with one: same scene', async () => {
    const file = meshoptGlb(false);
    const withoutDecoder = await load(file);
    expect(withoutDecoder.notes.some((n) => /no decoder given/.test(n))).toBe(true);
    const withDecoder = await load(file, { decoders });
    const g = compareGltfGeometry(withoutDecoder, withDecoder, 1e-6);
    expect(g.unmatchedTriangles).toBe(0);
    expect(g.maxPositionError).toBe(0);
    expect(g.maxNormalAngle).toBeLessThan(1e-6); // the fallback holds the decoded normals of the same filter
  });

  it('refuses a REQUIRED extension without its decoder and names the option', async () => {
    await expect(load(dracoGlb(true))).rejects.toThrow(/KHR_draco_mesh_compression.*decoders\.draco/);
    await expect(load(meshoptGlb(true))).rejects.toThrow(/EXT_meshopt_compression.*decoders\.meshopt/);
    // ... but a Draco file that merely lists the extension has no fallback accessors here, and says so as a failure of the accessor read, not silently.
    await expect(load(dracoGlb(false))).rejects.toThrow();
  });

  it('a file with none of the extensions comes back as the same json and buffers (byte-stable for every existing scene)', () => {
    const json = { asset: { version: '2.0' }, extensionsUsed: ['KHR_materials_ior'] } as GltfJson;
    const buffers = [new Uint8Array(4)];
    const out = gltfDecompress(json, buffers, decoders);
    expect(out.json).toBe(json);
    expect(out.buffers).toBe(buffers);
    expect(gltfCompression(json)).toMatchObject({ draco: false, meshopt: false, ktx2: false, webp: false });
  });

  it('a KTX2-only texture (no PNG source) gets its image index as `source`; without a ktx2 decoder the load goes on and says why the texture is dropped', async () => {
    const m = sphere(), bin = new Bin();
    const views = [m.positions, m.normals, m.uvs, m.indices].map((a) => { const p = bin.add(bytesOf(a)); return { buffer: 0, byteOffset: p.offset, byteLength: p.length }; });
    const n = m.positions.length / 3;
    const ktx2Header = new Uint8Array(80);
    ktx2Header.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
    const image = bin.add(ktx2Header);
    const json = {
      asset: { version: '2.0' }, ...NODE, extensionsUsed: ['KHR_texture_basisu'], extensionsRequired: ['KHR_texture_basisu'],
      materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }], textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
      images: [{ bufferView: 4, mimeType: 'image/ktx2' }],
      buffers: [{ byteLength: bin.length }], bufferViews: [...views, { buffer: 0, byteOffset: image.offset, byteLength: image.length }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: n, type: 'VEC3' }, { bufferView: 1, componentType: 5126, count: n, type: 'VEC3' },
        { bufferView: 2, componentType: 5126, count: n, type: 'VEC2' }, { bufferView: 3, componentType: 5123, count: m.indices.length, type: 'SCALAR' },
      ],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    };
    const file = glb(json, bin.bytes());
    const without = await loadGltf(file, { decodeImage: async (bytes, mime) => decodeImage(bytes, mime) });
    expect(without.textures).toBeUndefined();
    expect(without.notes.some((x) => /image 0: KTX2 image: pass options\.decoders\.ktx2/.test(x))).toBe(true);
    // With a decoder (a stand-in: the real transcoder is exercised by the CarConcept pair below) the texture is created from the extension's image.
    const solid = { width: 2, height: 2, data: new Uint8Array(16).fill(200) };
    const calls: number[] = [];
    const withKtx2 = await loadGltf(file, { decoders: { ktx2: (bytes) => { calls.push(bytes.length); return solid; } } });
    expect(calls).toEqual([80]);
    expect(withKtx2.textures).toHaveLength(1);
    expect(withKtx2.textures![0]!.width).toBe(2);
  });
});

describe('WebP', () => {
  const b64 = (t: string): Uint8Array => new Uint8Array(Buffer.from(t, 'base64'));
  it('lossless WebP decodes bit-exactly (RGBA8, row 0 = top) and imageSize reads the canvas', () => {
    const bytes = b64(WEBP_LOSSLESS_B64);
    expect(imageSize(bytes)).toEqual(WEBP_SIZE);
    const img = decodeImage(bytes, 'image/webp');
    expect([img.width, img.height]).toEqual([WEBP_SIZE.width, WEBP_SIZE.height]);
    for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) expect(Array.from(img.data.subarray((y * img.width + x) * 4, (y * img.width + x) * 4 + 4))).toEqual(webpExpectedPixel(x, y));
  });
  it('lossy WebP with an ALPH chunk: alpha exact, colour within the codec error', () => {
    const bytes = b64(WEBP_LOSSY_ALPHA_B64);
    expect(imageSize(bytes)).toEqual(WEBP_SIZE);
    const img = decodeImage(bytes);
    let worst = 0;
    for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) {
      const got = img.data.subarray((y * img.width + x) * 4, (y * img.width + x) * 4 + 4), want = webpExpectedPixel(x, y);
      expect(got[3]).toBe(want[3]);
      for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(got[k]! - want[k]!));
    }
    expect(worst).toBeLessThan(40); // measured 17 on this 8 x 6 image with hard colour steps; quality 90
  });
  it('an EXT_texture_webp-only texture loads through decoders.webp (the extension\'s image becomes the source)', async () => {
    const m = sphere(), bin = new Bin();
    const views = [m.positions, m.normals, m.uvs, m.indices].map((a) => { const p = bin.add(bytesOf(a)); return { buffer: 0, byteOffset: p.offset, byteLength: p.length }; });
    const image = bin.add(b64(WEBP_LOSSLESS_B64));
    const n = m.positions.length / 3;
    const file = glb({
      asset: { version: '2.0' }, ...NODE, extensionsUsed: ['EXT_texture_webp'], extensionsRequired: ['EXT_texture_webp'],
      materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }], textures: [{ extensions: { EXT_texture_webp: { source: 0 } } }], images: [{ bufferView: 4, mimeType: 'image/webp' }],
      buffers: [{ byteLength: bin.length }], bufferViews: [...views, { buffer: 0, byteOffset: image.offset, byteLength: image.length }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: n, type: 'VEC3' }, { bufferView: 1, componentType: 5126, count: n, type: 'VEC3' },
        { bufferView: 2, componentType: 5126, count: n, type: 'VEC2' }, { bufferView: 3, componentType: 5123, count: m.indices.length, type: 'SCALAR' },
      ],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    }, bin.bytes());
    const loaded = await loadGltf(file, { decoders });
    expect(loaded.notes).toEqual([]);
    expect(loaded.textures).toHaveLength(1);
    expect([loaded.textures![0]!.width, loaded.textures![0]!.height]).toEqual([WEBP_SIZE.width, WEBP_SIZE.height]);
    expect(Array.from((loaded.textures![0]!.data as Uint8Array).subarray(0, 4))).toEqual(webpExpectedPixel(0, 0));
    const without = await loadGltf(file, {});
    expect(without.notes.some((x) => /WebP image: pass options\.decoders\.webp/.test(x))).toBe(true);
  });
});

describe('Khronos sample models: compressed against uncompressed', () => {
  for (const pair of DECODER_PAIRS) {
    const { reference, variant } = decoderPairPaths(pair);
    const present = existsSync(reference) && existsSync(variant);
    it.skipIf(!present)(`${pair.model} (${pair.extensions})`, async () => {
      const a = await loadGltfFile(reference);
      const b = await loadGltfFile(variant);
      const g = compareGltfGeometry(a, b, pair.tolerance, pair.smallEdge, pair.onlyEqualCounts);
      expect(g.attributeMismatch).toEqual([]);
      expect(g.unmatchedLarge).toBe(0);
      if (!pair.onlyEqualCounts) { expect(g.unmatchedTriangles).toBeLessThan(g.triangles / 100); }
      expect(g.triangles).toBeGreaterThan(0);
      expect(g.maxPositionError).toBeLessThanOrEqual(pair.tolerance * Math.sqrt(3) + 1e-12);
      expect(g.maxNormalAngle).toBeLessThan(0.03); // 1.7 degrees: Draco 10-bit / meshopt 8-bit octahedral normals
      expect(g.maxUvError).toBeLessThan(0.06); // Draco 12-bit uvs on a repeating uv range (CarConcept: 0.048)
      expect(b.notes.filter((n) => /cannot be read|image \d+:|no decoder/.test(n))).toEqual([]);
      if (a.textures?.length) {
        const t = compareGltfTextures(a, b);
        expect(t.length).toBe(a.textures.length);
        // PNG (or the same PNG) against itself is exact; Basis ETC1S / UASTC is lossy: 33-52 dB measured on CarConcept (see the TASKS row).
        const lossy = pair.extensions.includes('ktx2');
        for (const x of t) {
          if (lossy) expect(x.psnr).toBeGreaterThan(30);
          else expect(x.maxAbs).toBe(0);
        }
      }
    }, 120_000);
  }
});

describe('compressed models through the bench Node loaders and the web export', () => {
  const models = [
    { name: 'Duck (Draco)', path: 'downloads/gltf-decoders/Duck/glTF-Draco/Duck.gltf', textures: 1 },
    { name: 'CarConcept (Draco + KTX2)', path: 'downloads/gltf-decoders/CarConcept/glTF-KTX-BasisU-Draco/CarConcept.gltf', textures: 13 },
  ];
  for (const model of models) {
    it.skipIf(!existsSync(`${ASSETS_DIR}/${model.path}`))(`${model.name}: scene description -> scene copy input -> exported glb has the file's triangles and its textures decode`, () => {
      const sha256 = createHash('sha256').update(readFileSync(`${ASSETS_DIR}/${model.path}`)).digest('hex');
      const sidecar = {
        name: `decoders-${model.name.split(' ')[0]!.toLowerCase()}`, purpose: 'decoder plumbing check',
        camera: { type: 'perspective' as const, position: [0, 1, 5] as [number, number, number], target: [0, 1, 0] as [number, number, number], up: [0, 1, 0] as [number, number, number], yFovDeg: 40 },
        film: { width: 32, height: 32, filter: 'box' as const }, integrator: { maxDepth: 2 },
      };
      const first = gltfSceneDescFromFile({ path: model.path, format: 'gltf', sha256 }, sidecar);
      // Materials that only KHR_materials_variants uses have no triangles: leave them out (a pre-existing rule of `select.material` meshes, nothing to do with decoding).
      const unused = first.loaded.materials.filter((m) => !first.loaded.groups.some((g) => g.materialIndex === m.index)).map((m) => m.index);
      const { scene, loaded } = unused.length ? gltfSceneDescFromFile({ path: model.path, format: 'gltf', sha256 }, { ...sidecar, dropMaterials: unused }) : first;
      expect(loaded.stats.triangles).toBeGreaterThan(1000);
      expect(Object.keys(scene.textures ?? {}).length).toBeGreaterThanOrEqual(model.textures === 1 ? 1 : 10);
      for (const tex of Object.values(scene.textures ?? {})) {
        const g = generateTexture(tex); // the registered image loader: KTX2 through the Basis transcoder
        expect([g.width, g.height, g.data.length]).toEqual([tex.width, tex.height, tex.width * tex.height * 4]);
      }
      const input = sceneDescToCopyInput(scene, { resolveFile: (g) => loadFileGeometry(g).mesh });
      const copyTriangles = input.meshes.reduce((n, m) => n + (m.indices as ArrayLike<number>).length / 3, 0);
      expect(copyTriangles).toBe(loaded.stats.triangles);
      // The web export (bench/adapters/export-scenes.ts) writes its own uncompressed glb from the same scene: its triangle count is the file's.
      const out = toGltf(scene, { assetsDir: ASSETS_DIR, spp: 0 });
      const file = out.files[0]!;
      const glbBytes = file.data as Uint8Array;
      const meshes = readGlbMeshes(glbBytes.buffer.slice(glbBytes.byteOffset, glbBytes.byteOffset + glbBytes.byteLength) as ArrayBuffer);
      expect(meshes.reduce((n, m) => n + m.indices.length / 3, 0)).toBe(loaded.stats.triangles);
    }, 120_000);
  }
});
