import { deflateSync, inflateSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { decodePng, isPng, pngDecodeInflated } from './png.ts';
import { loadGltf } from './load.ts';

const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
const crc32 = (b: Uint8Array): number => { let c = 0xffffffff; for (const v of b) c = CRC[(c ^ v) & 0xff]! ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (type: string, data: Uint8Array): Buffer => {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0); out.write(type, 4, 'latin1'); out.set(data, 8); out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
};
/** RGBA8 PNG, filter 0, IDAT split in two chunks. */
function rgbaPng(width: number, height: number, texels: number[]): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4); ihdr[8] = 8; ihdr[9] = 6;
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) for (let i = 0; i < width * 4; i++) raw[y * (width * 4 + 1) + 1 + i] = texels[y * width * 4 + i]!;
  const z = deflateSync(raw);
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr), chunk('IDAT', z.subarray(0, 5)), chunk('IDAT', z.subarray(5)), chunk('IEND', new Uint8Array(0))]);
}

describe('exact PNG decoder', () => {
  const texels = [200, 100, 50, 1, 10, 20, 30, 255, 0, 0, 0, 0, 255, 128, 64, 128];
  it('reads the stored bytes, nearly transparent texels included (no premultiplication)', async () => {
    const png = rgbaPng(2, 2, texels);
    expect(isPng(png)).toBe(true);
    const img = await decodePng(png);
    expect([img.width, img.height]).toEqual([2, 2]);
    expect(Array.from(img.data)).toEqual(texels);
    expect(Array.from(pngDecodeInflated(png, (z) => new Uint8Array(inflateSync(z))).data)).toEqual(texels);
  });
  it('loadGltf decodes a PNG texture with no decodeImage option (Node has no canvas)', async () => {
    const png = rgbaPng(2, 2, texels);
    const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const uvs = new Float32Array([0, 1, 1, 1, 0, 0]);
    const buf = new Uint8Array(positions.byteLength + uvs.byteLength);
    buf.set(new Uint8Array(positions.buffer), 0); buf.set(new Uint8Array(uvs.buffer), positions.byteLength);
    const json = {
      asset: { version: '2.0' },
      buffers: [{ byteLength: buf.byteLength, uri: `data:application/octet-stream;base64,${Buffer.from(buf).toString('base64')}` }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 24 }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }, { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' }],
      images: [{ uri: `data:image/png;base64,${png.toString('base64')}` }],
      textures: [{ source: 0 }],
      materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
      nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }],
    };
    const input = await loadGltf(new TextEncoder().encode(JSON.stringify(json)));
    expect(input.notes.filter((n) => /image/.test(n))).toEqual([]);
    expect(input.textures).toHaveLength(1);
    expect(Array.from(input.textures![0]!.data as Uint8Array)).toEqual(texels);
  });
});
