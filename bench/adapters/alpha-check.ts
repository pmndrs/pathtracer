/**
 * S12: closed-form check of the constant-opacity alpha cards (bench/scenes/ab/alpha-cards.ts) and a per-pixel scheduler comparison.
 *
 *   node bench/adapters/alpha-check.ts --report <name> [--spp 256]
 *
 * Reads `bench/results/reports/<report>/runs.json` (matrix.ts). For `alpha-furnace` and `alpha-shadow` it prints, per card, the region mean of every
 * renderer next to the closed form and the standard error of the mean; for a megakernel / wavefront pair of one scene it prints the per-pixel relative
 * difference (`relpx`: the pixel's largest |difference| over its largest component) at every percentile that matters, and the mean difference.
 */
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { readPFM } from '../metrics/pfm.ts';
import { ALPHA_CARD_X, alphaFurnaceExpected, alphaShadowExpected } from '../scenes/ab/alpha-cards.ts';
import type { RunLogEntry } from './matrix.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const { values } = parseArgs({ options: { report: { type: 'string' } } });
if (!values.report) throw new Error('--report <name>');
const runs = JSON.parse(readFileSync(join(REPO, 'bench/results/reports', values.report, 'runs.json'), 'utf8')) as RunLogEntry[];

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

interface Cam { pos: V3; target: V3; fov: number; w: number; h: number }
function project(cam: Cam, q: V3): [number, number] {
  const f = norm(sub(cam.target, cam.pos));
  const r = norm(cross(f, [0, 1, 0]));
  const u = cross(r, f);
  const v = sub(q, cam.pos);
  const z = dot(v, f);
  const t = Math.tan((cam.fov * Math.PI) / 360);
  const nx = dot(v, r) / (z * t * (cam.w / cam.h));
  const ny = dot(v, u) / (z * t);
  return [(nx * 0.5 + 0.5) * cam.w, (0.5 - ny * 0.5) * cam.h];
}

const CAMS: Record<string, Cam> = {
  'alpha-furnace': { pos: [0, 0, 12], target: [0, 0, 0], fov: 20, w: 320, h: 240 },
  'alpha-shadow': { pos: [0, 5.5, 8], target: [0, 0, 0], fov: 30, w: 320, h: 240 },
  'alpha-cards': { pos: [0, 5.5, 8], target: [0, 0, 0], fov: 30, w: 320, h: 240 },
};

function region(img: ReturnType<typeof readPFM>, cx: number, cy: number, hx: number, hy: number): { mean: number; se: number; n: number } {
  let s = 0;
  let s2 = 0;
  let n = 0;
  for (let y = Math.round(cy - hy); y <= Math.round(cy + hy); y++) {
    for (let x = Math.round(cx - hx); x <= Math.round(cx + hx); x++) {
      const i = (y * img.width + x) * img.channels;
      const v = (img.data[i]! + img.data[i + 1]! + img.data[i + 2]!) / 3;
      s += v; s2 += v * v; n++;
    }
  }
  const mean = s / n;
  return { mean, se: Math.sqrt(Math.max(0, s2 / n - mean * mean) / n), n };
}

const imagePath = (e: RunLogEntry): string => join(REPO, e.runDir, '1-run', `${e.renderer}__${e.scene}.pfm`);
const byScene = new Map<string, RunLogEntry[]>();
for (const e of runs) byScene.set(e.scene, [...(byScene.get(e.scene) ?? []), e]);

for (const [scene, entries] of byScene) {
  const cam = CAMS[scene];
  const imgs = entries.map((e) => ({ e, img: readPFM(readFileSync(imagePath(e))) }));
  if (cam && (scene === 'alpha-furnace' || scene === 'alpha-shadow')) {
    console.log(`\n${scene}: region means (grey; expected is the closed form; z = (mean - expected) / se)`);
    for (const { e, img } of imgs) {
      const rows: string[] = [];
      for (let row = 0; row < 2; row++) {
        for (let i = 0; i < 3; i++) {
          const x = ALPHA_CARD_X[i]!;
          const [px, py] = scene === 'alpha-furnace' ? project(cam, [x, row === 0 ? 0.9 : -0.9, 0]) : project(cam, [x, 0, row === 0 ? -0.8 : 0.8]);
          const [hx, hy] = scene === 'alpha-furnace' ? [12, 12] : [8, 2];
          const r = region(img, px, py, hx, hy);
          const exp = scene === 'alpha-furnace' ? alphaFurnaceExpected(row, i) : alphaShadowExpected(row, i);
          rows.push(`  @${px.toFixed(0)},${py.toFixed(0)} ${row === 0 ? 'blend' : 'mask '} ${[0.3, 0.5, 0.7][i]}: ${r.mean.toFixed(4)} +- ${r.se.toFixed(4)}  expected ${exp.toFixed(4)}  rel ${(((r.mean - exp) / (exp || 1)) * 100).toFixed(2)}%  z ${r.se < 1e-6 ? (Math.abs(r.mean - exp) < 1e-6 ? '0.0 (exact)' : 'inf') : ((r.mean - exp) / r.se).toFixed(1)}`);
        }
      }
      console.log(`${e.renderer} (${e.spp} spp)\n${rows.join('\n')}`);
    }
  }
  if (imgs.length >= 2) {
    const a = imgs[0]!;
    for (const b of imgs.slice(1)) {
      const n = a.img.width * a.img.height;
      const rel: number[] = [];
      let nonFinite = 0;
      let ma = 0;
      let mb = 0;
      for (let i = 0; i < n; i++) {
        let d = 0;
        let m = 0;
        for (let c = 0; c < 3; c++) {
          const va = a.img.data[i * a.img.channels + c]!;
          const vb = b.img.data[i * b.img.channels + c]!;
          if (!Number.isFinite(va) || !Number.isFinite(vb)) { nonFinite++; continue; }
          d = Math.max(d, Math.abs(va - vb));
          m = Math.max(m, Math.abs(va), Math.abs(vb));
          ma += va; mb += vb;
        }
        rel.push(m > 0 ? d / m : 0);
      }
      rel.sort((x, y) => x - y);
      const q = (p: number): number => rel[Math.min(rel.length - 1, Math.floor(p * rel.length))]!;
      console.log(`\n${scene}: ${a.e.renderer} vs ${b.e.renderer} per pixel relpx: median ${q(0.5).toExponential(2)}  p99 ${q(0.99).toExponential(2)}  max ${rel[rel.length - 1]!.toExponential(2)}  differing(>1e-4) ${rel.filter((v) => v > 1e-4).length}/${n}  mean ratio ${(mb / ma).toFixed(6)}  non-finite ${nonFinite}`);
    }
  }
}
