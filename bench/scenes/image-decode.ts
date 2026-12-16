/**
 * PNG and JPEG decoding for glTF images (Node only). Output is RGBA8, row 0 = top, exactly the bytes the file stores:
 * no colour management, no gamma chunk, no ICC (glTF says images are sRGB-encoded or linear data by use, and pbrt-v4 /
 * Mitsuba read an untagged 8-bit PNG the same way).
 *
 * PNG: the package's exact decoder (packages/raytracer/src/gltf/png.ts; the same code runs in the browser). JPEG: the package's exact decoder too
 * (packages/raytracer/src/gltf/jpeg.ts, a port of `jpeg-js` 0.4.4, BSD-3-Clause, THIRD_PARTY.md), baseline and progressive; a JPEG has no alpha.
 * It is bit-identical to `jpeg-js` (image-decode.test.ts, which keeps `jpeg-js` as its oracle), so texels did not move when the bench switched.
 */
import { inflateSync } from 'node:zlib';
import { decodeJpeg as decodeJpegExact, isJpeg, isKtx2, isPng, isWebp, pngDecodeInflated } from '@pmndrs/raytracer';

export interface DecodedImage { width: number; height: number; /** RGBA8, `width * height * 4`. */ data: Uint8Array }

export { isJpeg, isPng };

/** Synchronous decoders for the formats this file does not decode itself (KTX2 / WebP): `gltf-decoders.ts` registers them. */
const extraDecoders: { ktx2?: (bytes: Uint8Array) => DecodedImage; webp?: (bytes: Uint8Array) => DecodedImage } = {};
export function setExtraImageDecoders(decoders: typeof extraDecoders): void {
  Object.assign(extraDecoders, decoders);
}

/** Decode a PNG, JPEG, KTX2 or WebP image by its magic bytes (`mimeType` is only used in the error message); the last two need `gltf-decoders.ts` imported. */
export function decodeImage(bytes: Uint8Array, mimeType?: string): DecodedImage {
  if (isPng(bytes)) return decodePng(bytes);
  if (isJpeg(bytes)) return decodeJpeg(bytes);
  if (isKtx2(bytes)) {
    if (!extraDecoders.ktx2) throw new Error('KTX2 image: import bench/scenes/gltf-decoders.ts to register the Basis transcoder');
    return extraDecoders.ktx2(bytes);
  }
  if (isWebp(bytes)) {
    if (!extraDecoders.webp) throw new Error('WebP image: no WebP decoder registered (bench/scenes/gltf-decoders.ts)');
    return extraDecoders.webp(bytes);
  }
  throw new Error(`unsupported image format${mimeType ? ` (${mimeType})` : ''}: PNG, JPEG, KTX2 and WebP are decoded`);
}

/** The exact JPEG decoder of `@pmndrs/raytracer` (`jpeg.ts`): the same texels as `loadGltf` in a browser, and as `jpeg-js`. */
export function decodeJpeg(bytes: Uint8Array): DecodedImage {
  return decodeJpegExact(bytes);
}

/** The exact PNG decoder of `@pmndrs/raytracer` (`png.ts`), with node's zlib. */
export function decodePng(buf: Uint8Array): DecodedImage {
  return pngDecodeInflated(buf, (z) => new Uint8Array(inflateSync(z)));
}

/** Width and height of a PNG (IHDR) or JPEG (first SOF marker) without decoding it. */
export function imageSize(b: Uint8Array): { width: number; height: number } {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (isPng(b)) return { width: dv.getUint32(16), height: dv.getUint32(20) };
  if (isJpeg(b)) {
    for (let o = 2; o + 9 < b.length;) {
      if (b[o] !== 0xff) { o++; continue; }
      const m = b[o + 1]!;
      if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return { width: dv.getUint16(o + 7), height: dv.getUint16(o + 5) };
      if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { o += 2; continue; }
      o += 2 + dv.getUint16(o + 2);
    }
  }
  // KTX2: pixelWidth / pixelHeight at bytes 20 / 24 of the header (little endian).
  if (isKtx2(b)) return { width: dv.getUint32(20, true), height: dv.getUint32(24, true) };
  if (isWebp(b)) return webpSize(b, dv);
  throw new Error('imageSize: not a PNG, JPEG, KTX2 or WebP image');
}

/** Canvas size from a WebP's first chunk: lossy `VP8 `, lossless `VP8L` or extended `VP8X`. */
function webpSize(b: Uint8Array, dv: DataView): { width: number; height: number } {
  const fourcc = String.fromCharCode(b[12]!, b[13]!, b[14]!, b[15]!);
  if (fourcc === 'VP8X') return { width: 1 + (b[24]! | (b[25]! << 8) | (b[26]! << 16)), height: 1 + (b[27]! | (b[28]! << 8) | (b[29]! << 16)) };
  if (fourcc === 'VP8L') { const v = dv.getUint32(21, true); return { width: 1 + (v & 0x3fff), height: 1 + ((v >> 14) & 0x3fff) }; }
  if (fourcc === 'VP8 ') return { width: dv.getUint16(26, true) & 0x3fff, height: dv.getUint16(28, true) & 0x3fff };
  throw new Error(`imageSize: WebP chunk '${fourcc}'`);
}
