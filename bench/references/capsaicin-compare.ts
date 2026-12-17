/**
 * Capsaicin vs our references (P0.31): one table per scene.
 *
 *   node bench/references/capsaicin-compare.ts [--scenes a,b] [--ids capsaicin,capsaicin-gi1] [--out bench/results/x.md]
 *
 * Reference per scene, first found: pbrt-v4-cpu, mitsuba3-llvm_ad_rgb, then our own high-spp render saved as
 * `bench/references/<scene>/pt-megakernel-<spp>spp.pfm` (the Windows laptop has no pbrt / Mitsuba PFMs). The furnace
 * and quad-light scenes also get their analytic checks (bench/metrics/analytic.ts), which need no reference at all.
 * A "floor" row gives relMSE(own 1024 spp snapshot, own 4096 spp) when `pt-megakernel-1024spp.pfm` is there: Capsaicin's
 * relMSE against our render is only meaningful relative to that.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { allScenes } from '../scenes/index.ts';
import { readPFM } from '../metrics/pfm.ts';
import { compareImages } from '../metrics/metrics.ts';
import { checkMaskedImage, checkUniform, quadLightAnalyticImage } from '../metrics/analytic.ts';
import { findReferences } from './compare.ts';
import type { Image } from '../src/adapter.ts';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const REF_ORDER = ['pbrt-v4-cpu', 'mitsuba3-llvm_ad_rgb', 'pt-megakernel'];
const f = (v: number, d = 4) => (Number.isFinite(v) ? v.toPrecision(d) : String(v));

function meanRGB(img: Image): number[] {
  const n = img.width * img.height;
  const m = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
    const v = img.data[i * img.channels + c]!;
    if (Number.isFinite(v)) m[c]! += v / n;
  }
  return m;
}

/**
 * Grow the NaN (no closed form: the camera sees the emitter) region of an expected image by `r` pixels: Capsaicin's
 * emitter is two-sided, and the box-filtered silhouette pixels mix plane and emitter.
 */
export function dilateNaN(e: Float32Array, w: number, h: number, r: number): Float32Array {
  const out = e.slice();
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!Number.isNaN(e[(y * w + x) * 3 + 1]!)) continue;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < w && yy < h) out.fill(NaN, (yy * w + xx) * 3, (yy * w + xx) * 3 + 3);
    }
  }
  return out;
}

export function main(argv: string[]): string {
  const arg = (k: string) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : undefined; };
  const scenes = (arg('--scenes') ?? 'quad-light,furnace-diffuse,furnace-conductor,cornell,sponza-white').split(',');
  const ids = (arg('--ids') ?? 'capsaicin').split(',');
  const out: string[] = [];
  out.push('| scene | test | spp | reference | mean RGB test | mean RGB ref | rel bias | relMSE | SMAPE | analytic |', '|---|---|---|---|---|---|---|---|---|---|');
  for (const name of scenes) {
    const scene = allScenes.find((s) => s.name === name)!;
    const found = findReferences(name);
    const ref = REF_ORDER.map((id) => found.find((x) => x.id === id)).find(Boolean);
    const refImg = ref ? readPFM(readFileSync(ref.pfm)) : null;
    const floor = found.find((x) => x.id === 'pt-megakernel' && x.spp === 1024) ?? null;
    if (refImg && ref?.id === 'pt-megakernel') {
      const p1024 = join(HERE, name, 'pt-megakernel-1024spp.pfm');
      if (existsSync(p1024) && ref.spp !== 1024) {
        const m = compareImages(readPFM(readFileSync(p1024)), refImg);
        out.push(`| ${name} | pt-megakernel (floor) | 1024 | pt-megakernel ${ref.spp} | ${meanRGB(readPFM(readFileSync(p1024))).map((v) => f(v)).join(' ')} | ${meanRGB(refImg).map((v) => f(v)).join(' ')} | ${f(m.relBias, 3)} | ${f(m.relMse, 3)} | ${f(m.smape, 3)} | |`);
      }
    }
    void floor;
    for (const id of ids) {
      const t = found.find((x) => x.id === id);
      if (!t) { out.push(`| ${name} | ${id} | - | - | missing | | | | | |`); continue; }
      const img = readPFM(readFileSync(t.pfm));
      let analytic = '';
      if (scene.expected?.type === 'uniform') {
        const u = checkUniform(img, scene.expected.value, scene.expected.tolerance, { relative: true });
        const e = scene.expected.value as readonly number[];
        analytic = `expect ${e[0]}: mean ${u.mean.map((v) => f(v, 5)).join(' ')} (${f(u.mean[1]! / e[1]! - 1, 3)}), max px dev ${f(u.maxDeviation, 3)}`;
      } else if (name === 'quad-light') {
        const raw = quadLightAnalyticImage(scene);
        const r = checkMaskedImage(img, dilateNaN(raw, img.width, img.height, 2), 0.005);
        analytic = `closed form (emitter mask +2 px): mean ${f(r.meanTest, 5)} vs ${f(r.meanExpected, 5)} (${f(r.meanTest / r.meanExpected - 1, 3)}), mean px dev ${f(r.meanRelDev, 3)}, max ${f(r.maxRelDev, 3)}`;
      }
      if (refImg && ref && ref.id !== id) {
        const m = compareImages(img, refImg);
        out.push(`| ${name} | ${id} | ${t.spp} | ${ref.id} ${ref.spp} | ${meanRGB(img).map((v) => f(v)).join(' ')} | ${meanRGB(refImg).map((v) => f(v)).join(' ')} | ${f(m.relBias, 3)} | ${f(m.relMse, 3)} | ${f(m.smape, 3)} | ${analytic} |`);
      } else {
        out.push(`| ${name} | ${id} | ${t.spp} | - | ${meanRGB(img).map((v) => f(v)).join(' ')} | | | | | ${analytic} |`);
      }
    }
  }
  const text = out.join('\n');
  console.log(text);
  const o = arg('--out');
  if (o) writeFileSync(o, text + '\n');
  return text;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) main(process.argv.slice(2));
