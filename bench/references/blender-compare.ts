/**
 * Our renderer against Blender Cycles (P5.v14, issue #23): means, region relBias and noise-limited relMSE.
 *
 *   node bench/references/blender-compare.ts --scenes a,b --ours <matrix report>[,<report 2>] [--spp 32768] [--seeds 1,2] [--grid 4] [--refs pbrt-v4-cpu-4096spp,mitsuba3-llvm_ad_rgb-4096spp] [--refs-dir <dir>] [--out file.md]
 *
 * Per scene: the closed form (`SceneDesc.expected`) when there is one; our mean (mean of the reports' images); the Cycles mean (mean of the seeds); relBias = ours / Cycles - 1
 * with its standard error from the pixel-to-pixel spread of the two means (flat single-scatter scenes: every pixel has the same expectation); the GRID x GRID region
 * relBias (block means of both, the structure with the noise averaged out; max |relBias| );
 * and relMSE (eps 1e-2) of ours against Cycles next to the two renderers' own noise floors (relMSE between their two seeds, halved: the floor of one image against an
 * independent one is (n_ours + n_cycles) where each n is half the relMSE between two of its own runs). With `--refs` the pbrt / Mitsuba PFMs found in `--refs-dir/<scene>/` are
 * compared the same way (Cycles against them: the check that the exporter's camera, sun, sky and bounce conventions are right).
 */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readPFM } from '../metrics/pfm.ts';
import { getScene } from '../scenes/index.ts';
import type { Image } from '../src/adapter.ts';
import type { RunLogEntry } from '../adapters/matrix.ts';
import { blenderPath } from './blender-render.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const EPS = 1e-2;
const sci = (v: number): string => (Number.isFinite(v) ? v.toExponential(2) : '-');
const pct = (v: number): string => `${(v * 100).toFixed(3)}%`;
const load = (p: string): Image => readPFM(readFileSync(p));

function oursPath(report: string, scene: string): string {
  const runs = JSON.parse(readFileSync(join(REPO, 'bench', 'results', 'reports', report, 'runs.json'), 'utf8')) as RunLogEntry[];
  const e = runs.find((r) => r.scene === scene && r.renderer === 'pt-megakernel');
  if (!e) throw new Error(`report ${report} has no pt-megakernel cell for ${scene}`);
  return join(REPO, e.runDir, '1-run', `${e.renderer}__${e.scene}.pfm`);
}

const pixels = (im: Image): Float64Array => {
  const n = im.width * im.height;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = (im.data[i * im.channels]! + im.data[i * im.channels + 1]! + im.data[i * im.channels + 2]!) / 3; // grey scenes: the channel mean
  return out;
};
const mean = (a: ArrayLike<number>): number => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]!; return s / a.length; };
const sd = (a: ArrayLike<number>): number => { const m = mean(a); let s = 0; for (let i = 0; i < a.length; i++) s += (a[i]! - m) ** 2; return Math.sqrt(s / Math.max(a.length - 1, 1)); };
const avg = (ims: Float64Array[]): Float64Array => { const o = new Float64Array(ims[0]!.length); for (const im of ims) for (let i = 0; i < o.length; i++) o[i]! += im[i]! / ims.length; return o; };
function relMse(t: ArrayLike<number>, r: ArrayLike<number>): number { let s = 0; for (let i = 0; i < t.length; i++) s += (t[i]! - r[i]!) ** 2 / (r[i]! * r[i]! + EPS); return s / t.length; }
function blocks(a: Float64Array, w: number, h: number, g: number): number[] {
  const out: number[] = [];
  const bw = Math.floor(w / g), bh = Math.floor(h / g);
  for (let gy = 0; gy < g; gy++) for (let gx = 0; gx < g; gx++) {
    let s = 0;
    for (let y = gy * bh; y < (gy + 1) * bh; y++) for (let x = gx * bw; x < (gx + 1) * bw; x++) s += a[y * w + x]!;
    out.push(s / (bw * bh));
  }
  return out;
}

interface Side { name: string; runs: Float64Array[]; w: number; h: number }
const side = (name: string, paths: string[]): Side => { const ims = paths.map(load); return { name, runs: ims.map(pixels), w: ims[0]!.width, h: ims[0]!.height }; };

/** relBias of A against B: block means, the SE of each block from the spread of the runs' own block means (or the pixel spread when there is one run). */
function compare(a: Side, b: Side, grid: number): { meanA: number; meanB: number; relBias: number; se: number; maxBlock: number; maxZ: number; relMse: number; floorA: number; floorB: number } {
  const ma = avg(a.runs), mb = avg(b.runs);
  const meanA = mean(ma), meanB = mean(mb);
  // SE of a side's image mean (and of a block mean) from its two runs: pixel i of the AVERAGE of 2 independent runs has variance (a_i - b_i)^2 / 4, pixels are independent
  // (each has its own random stream), so SE(mean over n pixels) = sqrt(sum v_i) / n. With one run there is no noise estimate (NaN).
  const seOf = (s: Side, idx?: number[]): number => {
    if (s.runs.length < 2) return NaN;
    const ids = idx ?? Array.from({ length: s.runs[0]!.length }, (_, i) => i);
    let v = 0;
    for (const i of ids) v += (s.runs[0]![i]! - s.runs[1]![i]!) ** 2 / 4;
    return Math.sqrt(v) / ids.length;
  };
  const seA = seOf(a), seB = seOf(b);
  const relBias = meanA / meanB - 1;
  const se = Math.sqrt((seA / meanB) ** 2 + (meanA * seB / (meanB * meanB)) ** 2);
  const bA = blocks(ma, a.w, a.h, grid), bB = blocks(mb, b.w, b.h, grid);
  const bw = Math.floor(a.w / grid), bh = Math.floor(a.h / grid);
  const blockIdx = (bi: number): number[] => {
    const gx = bi % grid, gy = Math.floor(bi / grid), out: number[] = [];
    for (let y = gy * bh; y < (gy + 1) * bh; y++) for (let x = gx * bw; x < (gx + 1) * bw; x++) out.push(y * a.w + x);
    return out;
  };
  const blockSe = (sd: Side, bi: number): number => seOf(sd, blockIdx(bi));
  let maxBlock = 0, maxZ = 0;
  for (let i = 0; i < bA.length; i++) {
    const rb = bA[i]! / bB[i]! - 1;
    maxBlock = Math.max(maxBlock, Math.abs(rb));
    const sE = Math.hypot(blockSe(a, i) / bB[i]!, (bA[i]! * blockSe(b, i)) / (bB[i]! * bB[i]!));
    if (sE > 0 && Number.isFinite(sE)) maxZ = Math.max(maxZ, Math.abs(rb) / sE);
  }
  const floor = (s: Side): number => (s.runs.length > 1 ? relMse(s.runs[0]!, s.runs[1]!) / 2 : NaN);
  return { meanA, meanB, relBias, se, maxBlock, maxZ, relMse: relMse(ma, mb), floorA: floor(a), floorB: floor(b) };
}

function main(): void {
  const o: Record<string, string> = {};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) if (argv[i]!.startsWith('--')) o[argv[i]!.slice(2)] = argv[i + 1]!;
  const scenes = (o['scenes'] ?? '').split(',').filter(Boolean);
  const reports = (o['ours'] ?? '').split(',').filter(Boolean);
  const spp = Number(o['spp'] ?? 32768);
  const seeds = (o['seeds'] ?? '1,2').split(',').map(Number);
  const grid = Number(o['grid'] ?? 4);
  const refs = (o['refs'] ?? '').split(',').filter(Boolean);
  const refsDir = o['refs-dir'] ?? join(REPO, 'bench', 'references');
  const lines: string[] = [];
  lines.push('| scene | closed form | ours | Cycles | ours / Cycles - 1 | +- SE | max block | max block z | relMSE | noise floor ours + Cycles |');
  lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
  const refLines: string[] = [];
  for (const scene of scenes) {
    const ours = side('ours', reports.map((r) => oursPath(r, scene)));
    const cy = side('cycles', seeds.map((s) => blenderPath(scene, spp, 'pfm', s)));
    const c = compare(ours, cy, grid);
    const e = getScene(scene).expected;
    lines.push(`| ${scene} | ${e && e.type === 'mean' ? e.value[0].toFixed(6) : '-'} | ${c.meanA.toFixed(6)} | ${c.meanB.toFixed(6)} | ${pct(c.relBias)} | ${pct(c.se)} | ${pct(c.maxBlock)} | ${c.maxZ.toFixed(1)} | ${sci(c.relMse)} | ${sci(c.floorA + c.floorB)} |`);
    for (const r of refs) {
      const p = join(refsDir, scene, `${r}.pfm`);
      if (!existsSync(p)) continue;
      const ref = side(r, [p]);
      const t = compare(cy, ref, grid), u = compare(ours, ref, grid);
      refLines.push(`| ${scene} | ${r} | ${t.meanB.toFixed(6)} | ${t.meanA.toFixed(6)} (${pct(t.relBias)}) | ${u.meanA.toFixed(6)} (${pct(u.relBias)}) | ${pct(t.maxBlock)} | ${pct(u.maxBlock)} | ${sci(t.relMse)} | ${sci(u.relMse)} |`);
    }
  }
  const text = [lines.join('\n')];
  if (refLines.length) text.push('', '| scene | reference | ref mean | Cycles (relBias) | ours (relBias) | Cycles max block | ours max block | relMSE Cycles | relMSE ours |', '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |', refLines.join('\n'));
  console.log(text.join('\n'));
  if (o['out']) writeFileSync(o['out'], text.join('\n') + '\n');
}

main();
