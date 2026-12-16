import { describe, expect, it } from 'vitest';
import { decodeJpeg, isJpeg } from './jpeg.ts';
import { JPEG_FIXTURES_B64, JPEG_FIXTURE_SIZE, jpegFixtureSource } from './jpeg.testutil.ts';
import { loadGltf } from './load.ts';
import type { GltfImageDecoder } from './load.ts';

// Bit-exactness against jpeg-js (the bench's decoder, which this one is a port of) is in bench/scenes/image-decode.test.ts: the package cannot import bench dependencies.

const bytesOf = (b64: string): Uint8Array => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
const fixture = (name: keyof typeof JPEG_FIXTURES_B64): Uint8Array => bytesOf(JPEG_FIXTURES_B64[name]);
const { width: W, height: H } = JPEG_FIXTURE_SIZE;

/** Largest |decoded - expected| over the RGB channels; alpha must be 255 everywhere. */
function maxError(data: Uint8Array, expected: (x: number, y: number) => number[]): number {
  let max = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const e = expected(x, y), i = (y * W + x) * 4;
      for (let c = 0; c < 3; c++) max = Math.max(max, Math.abs(data[i + c]! - e[c]!));
      expect(data[i + 3]).toBe(255);
    }
  }
  return max;
}

describe('exact JPEG decoder', () => {
  it('recognises JPEG bytes', () => {
    expect(isJpeg(fixture('s444'))).toBe(true);
    expect(isJpeg(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toBe(false);
  });

  // Tolerances: the lossy error of quality 90 on this gradient, with chroma subsampling where the file has it.
  const colour = [['s444', 6], ['s422', 8], ['s440', 10], ['s420', 11], ['p444', 6], ['p420', 11], ['scmyk', 6]] as const;
  for (const [name, tolerance] of colour) {
    it(`${name}: RGBA8, row 0 = top, within ${tolerance} codes of the source`, () => {
      const img = decodeJpeg(fixture(name));
      expect([img.width, img.height, img.data.length]).toEqual([W, H, W * H * 4]);
      expect(maxError(img.data, jpegFixtureSource)).toBeLessThanOrEqual(tolerance);
    });
  }

  it('greyscale: R = G = B = the source luma', () => {
    const luma = (x: number, y: number): number[] => { const [r, g, b] = jpegFixtureSource(x, y); const v = 0.2126 * r + 0.7152 * g + 0.0722 * b; return [v, v, v]; };
    for (const name of ['sgrey', 'pgrey'] as const) {
      const img = decodeJpeg(fixture(name));
      expect(maxError(img.data, luma)).toBeLessThanOrEqual(4);
      for (let i = 0; i < img.data.length; i += 4) expect([img.data[i + 1], img.data[i + 2]]).toEqual([img.data[i], img.data[i]]);
    }
  });

  it('progressive files decode to exactly their baseline twins (same quantized coefficients)', () => {
    for (const [p, s] of [['p420', 's420'], ['p444', 's444'], ['pgrey', 'sgrey']] as const) {
      expect(Array.from(decodeJpeg(fixture(p)).data)).toEqual(Array.from(decodeJpeg(fixture(s)).data));
    }
  });

  it('colorTransform: false reads the three planes as stored (YCbCr)', () => {
    const img = decodeJpeg(fixture('s444'), { colorTransform: false });
    // Cb and Cr of the source's top-left pixel (0, 0, 128): Y ~ 15, Cb ~ 192, Cr ~ 118.
    expect(Math.abs(img.data[0]! - 15)).toBeLessThanOrEqual(4);
    expect(Math.abs(img.data[1]! - 192)).toBeLessThanOrEqual(4);
    expect(Math.abs(img.data[2]! - 118)).toBeLessThanOrEqual(4);
  });

  /** A baseline header (SOI, SOF0 3 components 2x2/1x1/1x1, EOI) of the given size: no tables, no scan. */
  const header = (w: number, h: number): Uint8Array => new Uint8Array([0xff, 0xd8, 0xff, 0xc0, 0, 17, 8, h >> 8, h & 255, w >> 8, w & 255, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1, 0xff, 0xd9]);
  it('maxPixels: a 65535 x 65535 frame throws a RangeError at the header, before allocating', () => {
    expect(() => decodeJpeg(header(65535, 65535))).toThrow(RangeError);
    expect(() => decodeJpeg(header(65535, 65535))).toThrow(/65535 x 65535 = 4294836225 pixels is over the limit of 268435456 \(maxPixels\)/);
    expect(() => decodeJpeg(fixture('s444'), { maxPixels: W * H - 1 })).toThrow(/maxPixels/);
    expect(decodeJpeg(fixture('s444'), { maxPixels: W * H }).width).toBe(W);
  });
  it('maxMemoryBytes: the estimate (blocks + planes + output) is checked before allocating', () => {
    // 16000 x 16000 is under maxPixels but needs ~2 GiB (4:2:0 blocks at 256 B, planes, RGBA output).
    expect(() => decodeJpeg(header(16000, 16000))).toThrow(RangeError);
    expect(() => decodeJpeg(header(16000, 16000))).toThrow(/needs \d+ bytes, over the limit of 1073741824 \(maxMemoryBytes\)/);
    expect(() => decodeJpeg(fixture('s444'), { maxMemoryBytes: 1000 })).toThrow(/maxMemoryBytes/);
  });

  it('refuses what it does not decode, with a message', () => {
    expect(() => decodeJpeg(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toThrow(/SOI not found/);
    const lossless = fixture('s444').slice();
    const sof = lossless.findIndex((v, i) => v === 0xff && lossless[i + 1] === 0xc0);
    lossless[sof + 1] = 0xc3;
    expect(() => decodeJpeg(lossless)).toThrow(/lossless/);
  });
});

/** One textured triangle whose image is `image` (a data: URI with no mimeType, or a bufferView with `mimeType`). */
function texturedGltf(image: Uint8Array, mimeType?: string): Uint8Array {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const uvs = new Float32Array([0, 1, 1, 1, 0, 0]);
  const buf = new Uint8Array(60 + image.byteLength);
  buf.set(new Uint8Array(positions.buffer), 0); buf.set(new Uint8Array(uvs.buffer), 36); buf.set(image, 60);
  const b64 = (b: Uint8Array): string => btoa(String.fromCharCode(...b));
  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: buf.byteLength, uri: `data:application/octet-stream;base64,${b64(buf)}` }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 24 }, { buffer: 0, byteOffset: 60, byteLength: image.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }, { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' }],
    images: [mimeType ? { bufferView: 2, mimeType } : { uri: `data:application/octet-stream;base64,${b64(image)}` }],
    textures: [{ source: 0 }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
    nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }],
  };
  return new TextEncoder().encode(JSON.stringify(json));
}

describe('loadGltf JPEG routing', () => {
  const jpg = fixture('s420');
  const expected = Array.from(decodeJpeg(jpg).data);
  const calls: (string | undefined)[] = [];
  const custom: GltfImageDecoder = async (_bytes, mimeType) => { calls.push(mimeType); return { width: 1, height: 1, data: new Uint8Array([1, 2, 3, 255]) }; };

  it('decodes a JPEG by its magic bytes (no mimeType) with no decodeImage option (Node has no canvas)', async () => {
    const input = await loadGltf(texturedGltf(jpg));
    expect(input.notes.filter((n) => /image/.test(n))).toEqual([]);
    expect(input.textures![0]).toMatchObject({ width: W, height: H });
    expect(Array.from(input.textures![0]!.data as Uint8Array)).toEqual(expected);
  });

  it('takes image/jpeg images before a custom decodeImage, which sees them only with exactJpeg: false', async () => {
    calls.length = 0;
    const exact = await loadGltf(texturedGltf(jpg, 'image/jpeg'), { decodeImage: custom });
    expect(calls).toEqual([]);
    expect(Array.from(exact.textures![0]!.data as Uint8Array)).toEqual(expected);
    // The mime type alone routes to the exact decoder: bytes that are not a JPEG then fail in it, not in decodeImage.
    const wrong = await loadGltf(texturedGltf(new Uint8Array([1, 2, 3, 4]), 'image/jpeg'), { decodeImage: custom });
    expect(calls).toEqual([]);
    expect(wrong.notes).toContain('image 0: JPEG: SOI not found');
    const off = await loadGltf(texturedGltf(jpg, 'image/jpeg'), { decodeImage: custom, exactJpeg: false });
    expect(calls).toEqual(['image/jpeg']);
    expect(Array.from(off.textures![0]!.data as Uint8Array)).toEqual([1, 2, 3, 255]);
  });
});
