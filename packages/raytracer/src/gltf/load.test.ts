import { describe, expect, it } from 'vitest';
import { buildSceneCopy } from '../scene/scene-copy.ts';
import { ALPHA_MODE } from '../scene/material.ts';
import { isGlb, parseGlb } from './glb.ts';
import { gltfCompression, gltfDecompress, isAvif } from './decompress.ts';
import { loadGltf } from './load.ts';
import type { GltfJson } from './read.ts';

/** One triangle (z = 0, facing +z) with uvs, a textured clearcoat material, a camera at z = 2 and a downward sun; buffers as a data: URI. */
function triangleGltf(): { json: GltfJson; bin: Uint8Array } {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const uvs = new Float32Array([0, 1, 1, 1, 0, 0]);
  const indices = new Uint32Array([0, 1, 2]);
  const image = new Uint8Array([0x89, 0x50, 0x4e, 0x47]); // never decoded: the test passes its own decoder
  const parts = [positions, uvs, indices, image].map((a) => new Uint8Array(a.buffer));
  const bin = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
  let offset = 0;
  for (const p of parts) {
    bin.set(p, offset);
    views.push({ buffer: 0, byteOffset: offset, byteLength: p.byteLength });
    offset += p.byteLength;
  }
  const json: GltfJson = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: views,
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 2, componentType: 5125, count: 3, type: 'SCALAR' },
    ],
    images: [{ bufferView: 3, mimeType: 'image/png' }],
    textures: [{ source: 0 }],
    materials: [{
      name: 'coated', pbrMetallicRoughness: { baseColorFactor: [0.5, 0.25, 1, 1], metallicFactor: 0, roughnessFactor: 0.4, baseColorTexture: { index: 0 } },
      alphaMode: 'MASK', extensions: { KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatRoughnessFactor: 0.1 } },
    }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] }],
    cameras: [{ type: 'perspective', perspective: { yfov: Math.PI / 4, znear: 0.1 } }],
    extensions: { KHR_lights_punctual: { lights: [{ type: 'directional', intensity: 3 }, { type: 'point', name: 'bulb', intensity: 5 }, { type: 'spot', name: 'beam', color: [1, 0.5, 0.25], intensity: 10, range: 5, spot: { innerConeAngle: 0.2, outerConeAngle: 0.5 } }] } },
    nodes: [
      { mesh: 0 },
      { camera: 0, translation: [0, 0, 2] },
      // Rotated -90 degrees about x: the light's -z points down.
      { rotation: [-Math.SQRT1_2, 0, 0, Math.SQRT1_2], extensions: { KHR_lights_punctual: { light: 0 } } },
      { translation: [0, 3, 0], extensions: { KHR_lights_punctual: { light: 1 } } },
      { translation: [1, 2, 3], rotation: [-Math.SQRT1_2, 0, 0, Math.SQRT1_2], extensions: { KHR_lights_punctual: { light: 2 } } },
    ],
    scenes: [{ nodes: [0, 1, 2, 3, 4] }],
  } as GltfJson;
  return { json, bin };
}

function glb(json: GltfJson, bin: Uint8Array): Uint8Array {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const pad = (n: number) => (n + 3) & ~3;
  const jsonLength = pad(text.byteLength), binLength = pad(bin.byteLength);
  const out = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, out.byteLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jsonLength);
  out.set(text, 20);
  view.setUint32(20 + jsonLength, binLength, true);
  view.setUint32(24 + jsonLength, 0x004e4942, true);
  out.set(bin, 28 + jsonLength);
  return out;
}

const decodeImage = async () => ({ width: 2, height: 2, data: new Uint8Array(16).fill(200) });

describe('loadGltf', () => {
  it('parses a GLB container', () => {
    const { json, bin } = triangleGltf();
    const bytes = glb(json, bin);
    expect(isGlb(bytes)).toBe(true);
    const parsed = parseGlb(bytes);
    expect(parsed.json.meshes?.length).toBe(1);
    expect(Array.from(parsed.bin!.subarray(0, bin.byteLength))).toEqual(Array.from(bin));
  });

  it('turns a GLB into a scene-copy input with materials, textures, camera and sun', async () => {
    const { json, bin } = triangleGltf();
    const input = await loadGltf(glb(json, bin), { decodeImage });
    expect(input.meshes).toHaveLength(1);
    expect(input.instances).toEqual([{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0, mask: 1 }]);
    expect(input.materialNames).toEqual(['coated']);
    const m = input.materials[0]!;
    expect(m.baseColor).toEqual([0.5, 0.25, 1]);
    expect(m.coatWeight).toBe(1);
    expect(m.coatIor).toBe(1.5);
    expect(m.alphaMode).toBe(ALPHA_MODE.mask);
    expect(m.baseColorTexture).toBe(0);
    expect(input.textures).toHaveLength(1);
    expect(input.textures![0]).toMatchObject({ width: 2, height: 2, colorSpace: 'srgb', wrap: 'repeat' });
    expect(Array.from(input.meshes[0]!.uvs!)).toEqual([0, 1, 1, 1, 0, 0]);
    expect(input.cameras[0]!.camera.position).toEqual([0, 0, 2]);
    expect(input.cameras[0]!.camera.target[2]).toBeCloseTo(1, 12);
    expect(input.cameras[0]!.camera.yFovDeg).toBeCloseTo(45, 12);
    expect(input.sun!.direction[1]).toBeCloseTo(-1, 6);
    expect(input.sun!.irradiance).toEqual([3, 3, 3]);
    expect(input.punctualLights).toHaveLength(2);
    expect(input.punctualLights![0]).toEqual({ type: 'point', position: [0, 3, 0], intensity: [5, 5, 5] });
    const spot = input.punctualLights![1]!;
    expect(spot).toMatchObject({ type: 'spot', position: [1, 2, 3], intensity: [10, 5, 2.5], innerConeAngle: 0.2, outerConeAngle: 0.5 });
    if (spot.type === 'spot') expect(spot.direction[1]).toBeCloseTo(-1, 6);
    expect(input.notes.some((n) => n.includes("range 5 ignored"))).toBe(true);
    expect(input.notes.some((n) => n.includes('lights not mapped'))).toBe(false);
    expect(input.bounds).toEqual({ min: [0, 0, 0], max: [1, 1, 0] });
    // The result is a valid scene-copy input.
    const copy = buildSceneCopy(input);
    expect(copy.textureLayout).not.toBeNull();
    expect(copy.punctual).toBe(true);
    expect(copy.lights.map((l) => l.kind)).toEqual(['sun', 'point', 'spot']);
  });

  it('maps occlusionTexture + strength only with occlusion: true (issue #52), sharing the linear image with metallic-roughness', async () => {
    const { json, bin } = triangleGltf();
    const material = json.materials![0]!;
    material.pbrMetallicRoughness!.metallicRoughnessTexture = { index: 0 };
    material.occlusionTexture = { index: 0, strength: 0.6 };
    const off = await loadGltf(glb(json, bin), { decodeImage });
    expect(off.materials[0]!.occlusionTexture).toBeUndefined();
    expect(off.notes.some((n) => n.includes('not mapped') && n.includes('occlusionTexture'))).toBe(true);
    const on = await loadGltf(glb(json, bin), { decodeImage, occlusion: true });
    const m = on.materials[0]!;
    expect(m.occlusionStrength).toBe(0.6);
    expect(m.occlusionTexture).toBe(m.roughnessMetalTexture); // the ORM image: one linear texture
    expect(on.textures![m.occlusionTexture!]!.colorSpace).toBe('linear');
    expect(on.notes.some((n) => n.includes('not mapped') && n.includes('occlusionTexture'))).toBe(false);
    const copy = buildSceneCopy(on);
    expect(copy.textureLayout?.occlusion).toBe(true);
    // Off: the scene copy is the one without the map.
    expect(buildSceneCopy(off).textureLayout?.occlusion).toBeUndefined();
  });

  it('reads a .gltf with an embedded buffer (data: URI) and keeps going without textures', async () => {
    const { json, bin } = triangleGltf();
    const base64 = Buffer.from(bin).toString('base64');
    const gltf = { ...json, buffers: [{ byteLength: bin.byteLength, uri: `data:application/octet-stream;base64,${base64}` }] };
    const input = await loadGltf(new TextEncoder().encode(JSON.stringify(gltf)), { textures: false });
    expect(input.textures).toBeUndefined();
    expect(input.materials[0]!.baseColorTexture).toBeUndefined();
    expect(input.meshes[0]!.uvs).toBeUndefined();
    expect(input.notes.some((n) => n.includes('cannot be read'))).toBe(true);
  });

  it('reports an image the decoder fails on instead of failing the load', async () => {
    const { json, bin } = triangleGltf();
    const input = await loadGltf(glb(json, bin), { decodeImage: async () => { throw new Error('bad png'); } });
    expect(input.textures).toBeUndefined();
    expect(input.notes[0]).toBe('image 0: bad png');
  });

  describe('EXT_texture_avif', () => {
    /** The first bytes of an AVIF file: an `ftyp` box with major brand `avif` (enough for the magic test; the stand-in decoders never parse it). */
    const AVIF_BYTES = new Uint8Array([0, 0, 0, 0x1c, 0x66, 0x74, 0x79, 0x70, 0x61, 0x76, 0x69, 0x66, 0, 0, 0, 0, 0x61, 0x76, 0x69, 0x66, 0x6d, 0x69, 0x66, 0x31, 0x6d, 0x69, 0x61, 0x66]);
    /** The triangle with its one image replaced by AVIF bytes and its texture carrying only the extension's source. */
    function avifGltf(required: boolean): Uint8Array {
      const { json, bin } = triangleGltf();
      const view = json.bufferViews![3]!;
      const grown = new Uint8Array(view.byteOffset! + AVIF_BYTES.byteLength);
      grown.set(bin.subarray(0, view.byteOffset!));
      grown.set(AVIF_BYTES, view.byteOffset!);
      view.byteLength = AVIF_BYTES.byteLength;
      json.buffers![0]!.byteLength = grown.byteLength;
      json.images = [{ bufferView: 3, mimeType: 'image/avif' }];
      json.textures = [{ extensions: { EXT_texture_avif: { source: 0 } } }];
      json.extensionsUsed = ['EXT_texture_avif'];
      if (required) json.extensionsRequired = ['EXT_texture_avif'];
      return glb(json, grown);
    }
    const solid = { width: 4, height: 2, data: new Uint8Array(32).fill(90) };

    it('recognises AVIF by its ftyp brand (major or compatible), not PNG / WebP / a short buffer', () => {
      expect(isAvif(AVIF_BYTES)).toBe(true);
      const heic = AVIF_BYTES.slice();
      heic.set([0x6d, 0x69, 0x66, 0x31], 8); // major brand mif1, `avif` still among the compatible brands
      expect(isAvif(heic)).toBe(true);
      heic.set([0x68, 0x65, 0x69, 0x63], 16); // ... and without it
      expect(isAvif(heic)).toBe(false);
      expect(isAvif(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0, 0, 0, 0, 0]))).toBe(false);
      expect(isAvif(AVIF_BYTES.subarray(0, 10))).toBe(false);
    });

    it('the extension\'s image becomes the texture source and the name leaves extensionsUsed / extensionsRequired', () => {
      const { json, bin } = parseGlb(avifGltf(true));
      expect(gltfCompression(json)).toMatchObject({ avif: true, required: ['EXT_texture_avif'] });
      const out = gltfDecompress(json, [bin!]);
      expect(out.json).not.toBe(json);
      expect(out.json.textures![0]!.source).toBe(0);
      expect(out.json.extensionsUsed).toEqual([]);
      expect(out.json.extensionsRequired).toEqual([]);
      expect(json.textures![0]!.source).toBeUndefined(); // the input is not modified
    });

    it('loads through decoders.avif, which sees the AVIF bytes; nothing is noted as unread', async () => {
      const seen: number[] = [];
      const input = await loadGltf(avifGltf(true), { decoders: { avif: (bytes, mime) => { seen.push(bytes.length); expect(mime).toBe('image/avif'); return solid; } } });
      expect(seen).toEqual([AVIF_BYTES.byteLength]);
      expect(input.textures).toHaveLength(1);
      expect([input.textures![0]!.width, input.textures![0]!.height]).toEqual([4, 2]);
      expect(input.materials[0]!.baseColorTexture).toBe(0);
      expect(input.notes.join('\n')).not.toMatch(/avif|no image source/i);
    });

    it('without decoders.avif the bytes go to the default image decoder (the browser path: here a custom decodeImage stands in for the canvas)', async () => {
      const seen: (string | undefined)[] = [];
      const input = await loadGltf(avifGltf(true), { decodeImage: async (bytes, mime) => { seen.push(mime); expect(isAvif(bytes)).toBe(true); return solid; } });
      expect(seen).toEqual(['image/avif']);
      expect(input.textures).toHaveLength(1);
    });

    it('a file that requires it with nothing to decode it throws and names the option (Node has no createImageBitmap), instead of loading untextured', async () => {
      expect(typeof createImageBitmap).toBe('undefined');
      await expect(loadGltf(avifGltf(true))).rejects.toThrow(/requires EXT_texture_avif.*options\.decoders\.avif/);
      // With textures off there is nothing to decode.
      const plain = await loadGltf(avifGltf(true), { textures: false });
      expect(plain.textures).toBeUndefined();
    });

    it('a required AVIF image that fails to decode fails the load; an optional one is only noted', async () => {
      const bad = { decoders: { avif: () => { throw new Error('truncated'); } } };
      await expect(loadGltf(avifGltf(true), bad)).rejects.toThrow(/image 0: the file requires EXT_texture_avif.*truncated.*options\.decoders\.avif/);
      const optional = await loadGltf(avifGltf(false), bad);
      expect(optional.textures).toBeUndefined();
      expect(optional.notes).toContain('image 0: truncated');
    });
  });

  it('refuses compressed geometry it cannot decode', async () => {
    const { json, bin } = triangleGltf();
    // A primitive that carries the Draco extension, the file requires it and no decoder is given: refused, and the message names the option.
    const draco = { ...json, extensionsUsed: ['KHR_draco_mesh_compression'], extensionsRequired: ['KHR_draco_mesh_compression'], meshes: json.meshes!.map((m) => ({ ...m, primitives: m.primitives.map((p) => ({ ...p, extensions: { KHR_draco_mesh_compression: { bufferView: 0, attributes: {} } } })) })) };
    await expect(loadGltf(glb(draco, bin), { decodeImage })).rejects.toThrow(/KHR_draco_mesh_compression.*options\.decoders\.draco/);
  });
});
