/**
 * P1.4c5 A/B preview: the extension-map render next to its factor-only twin and their difference (a side-by-side PNG, sRGB, exposure 1).
 *
 *   node bench/runner/run.ts --page ext-map-check --no-lock --args scenes=ClearCoatTest-coatmaps,SpecularTest-specmaps,TransmissionTest-transmap spp=64 upload=1
 *   node bench/adapters/ext-map-ab.ts <run dir>/1-run ClearCoatTest-coatmaps [megakernel|wavefront] [out.png]
 *
 * Reads `<dir>/<scene>__<scheduler>.pfm` and `<dir>/<scene>-nomap__<scheduler>.pfm`, writes [map | factor only | |difference| x 4] and prints relMSE, means and the
 * share of pixels that differ by more than 5%. The linear PFMs are the interchange (the bench viewer compares them); the PNG is a preview only.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { encodePng } from '../exporters/png.ts';

export interface Pfm { width: number; height: number; data: Float32Array }

/** Reads a 3-channel little-endian PFM (rows bottom-to-top) into row 0 = top. */
export function readPfm(path: string): Pfm {
  const buf = readFileSync(path);
  let pos = 0;
  const token = (): string => {
    while (buf[pos] === 0x0a || buf[pos] === 0x20) pos++;
    let t = '';
    while (pos < buf.length && buf[pos] !== 0x0a && buf[pos] !== 0x20) t += String.fromCharCode(buf[pos++] as number);
    return t;
  };
  const magic = token();
  if (magic !== 'PF') throw new Error(`${path}: expected a 3-channel PFM, got '${magic}'`);
  const width = Number(token());
  const height = Number(token());
  const scale = Number(token());
  pos++;
  const view = new DataView(buf.buffer, buf.byteOffset + pos);
  const data = new Float32Array(width * height * 3);
  for (let y = 0; y < height; y++) for (let i = 0; i < width * 3; i++) data[(height - 1 - y) * width * 3 + i] = view.getFloat32((y * width * 3 + i) * 4, scale < 0);
  return { width, height, data };
}

const srgb = (v: number): number => Math.round(255 * Math.min(1, Math.max(0, v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)));

export function sideBySide(a: Pfm, b: Pfm): { png: Buffer; relMse: number; share: number; meanA: number; meanB: number } {
  const { width: w, height: h } = a;
  const rgba = new Uint8Array(w * 3 * h * 4);
  let num = 0, den = 0, differ = 0, meanA = 0, meanB = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      let d = false;
      for (let c = 0; c < 3; c++) {
        const p = a.data[i + c] as number, q = b.data[i + c] as number;
        num += (p - q) ** 2; den += q * q; meanA += p; meanB += q;
        if (Math.abs(p - q) > 0.05 * Math.max(Math.abs(p), Math.abs(q), 0.02)) d = true;
        rgba[(y * w * 3 + x) * 4 + c] = srgb(p);
        rgba[(y * w * 3 + w + x) * 4 + c] = srgb(q);
        rgba[(y * w * 3 + 2 * w + x) * 4 + c] = srgb(4 * Math.abs(p - q));
      }
      for (let k = 0; k < 3; k++) rgba[(y * w * 3 + k * w + x) * 4 + 3] = 255;
      if (d) differ++;
    }
  }
  return { png: encodePng(w * 3, h, rgba), relMse: num / Math.max(den, 1e-30), share: differ / (w * h), meanA: meanA / (3 * w * h), meanB: meanB / (3 * w * h) };
}

if (process.argv[1] && process.argv[1].endsWith('ext-map-ab.ts')) {
  const [dir, scene, scheduler = 'megakernel', out] = process.argv.slice(2);
  if (!dir || !scene) throw new Error('usage: node bench/adapters/ext-map-ab.ts <dir with the PFMs> <scene> [megakernel|wavefront] [out.png]');
  const a = readPfm(join(dir, `${scene}__${scheduler}.pfm`));
  const b = readPfm(join(dir, `${scene}-nomap__${scheduler}.pfm`));
  const r = sideBySide(a, b);
  const path = out ?? `${scene}-${scheduler}-ab.png`;
  writeFileSync(path, r.png);
  console.log(`${scene} (${scheduler}): relMSE(map, factor only) ${r.relMse.toExponential(3)}, pixels differing > 5% ${(100 * r.share).toFixed(1)}%, mean ${r.meanA.toFixed(5)} vs ${r.meanB.toFixed(5)}  ->  ${path}`);
}
