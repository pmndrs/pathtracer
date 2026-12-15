/**
 * R5 A/B: light selection variants (alias = the default global table, power, the light grid with several settings) on a many-light scene, quality only.
 *
 *   node bench/adapters/light-grid-ab.ts --scenes many-lights-64,many-lights-256,lights-mix-lamps,many-lamps-interior
 *       [--spp 256] [--seeds 8] [--ref-spp 16384] [--scheduler megakernel|wavefront] [--variants alias,power,grid,grid-k4,grid-k16,grid-pg5,grid-pg0] [--extra pt_maxdepth=3] [--out file.md]
 *
 * For each scene: one REFERENCE render of the default selection at --ref-spp (its own hashed seed), then --seeds renders of every variant at --spp, each with a
 * hashed seed (lowbias32: consecutive small seeds are correlated, see CLAUDE.md "Render seeds"). Per variant it prints
 *  - relBias: mean over seeds of (image mean / reference mean - 1) with its standard error over seeds, and z = bias / SE (a variant that is unbiased reads |z| <~ 2;
 *    the reference's own noise adds a common offset, so read the variants against `alias`, not against zero);
 *  - relMSE against the reference at equal spp (mean over seeds) and the ratio to `alias` (below 1 = less noise at equal spp; equal-time numbers go to QUIET-PASS);
 *  - non-finite pixels, ms per spp of the last cell (best effort, never a result) and relMSE x ms/spp relative to alias (the equal-time cost: only meaningful on a quiet
 *    machine, run it from the quiet pass, docs/internal/QUIET-PASS.md).
 * Every cell is one `matrix.ts` call (one page, one render). Correctness / quality only: nothing here decides a default.
 */
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { compareImages } from '../metrics/metrics.ts';
import { readPFM } from '../metrics/pfm.ts';
import type { Image } from '../src/adapter.ts';
import type { RunLogEntry } from './matrix.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

const VARIANTS: Record<string, string[]> = {
  alias: ['pt_light_selection=pbrt'],
  power: ['pt_light_selection=power'],
  tree: ['pt_light_selection=tree'],
  guide: ['pt_light_sampler=guide'],
  grid: ['pt_light_selection=grid'],
  'grid-k4': ['pt_light_selection=grid', 'pt_grid_k=4'],
  'grid-k16': ['pt_light_selection=grid', 'pt_grid_k=16'],
  'grid-pg5': ['pt_light_selection=grid', 'pt_grid_pg=0.5'],
  'grid-pg0': ['pt_light_selection=grid', 'pt_grid_pg=0'],
  'grid-c1024': ['pt_light_selection=grid', 'pt_grid_cells=1024'],
  'grid-c32768': ['pt_light_selection=grid', 'pt_grid_cells=32768'],
  // P2.12: the environment light sampling arms (`--base env-uniform --ref env-importance`): none = BSDF sampling only, uniform = sphere NEE + MIS, importance = luminance map NEE + MIS
  'env-none': ['pt_env=none'],
  'env-uniform': ['pt_env=uniform'],
  'env-importance': ['pt_env=importance'],
};

export function hashSeed(n: number): number {
  let x = (n + 0x9e3779b9) >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x21f0aaad) >>> 0;
  x ^= x >>> 15;
  x = Math.imul(x, 0x735a2d97) >>> 0;
  x ^= x >>> 15;
  return x >>> 0;
}

const { values } = parseArgs({
  options: {
    scenes: { type: 'string', default: 'many-lights-64' },
    spp: { type: 'string', default: '256' },
    seeds: { type: 'string', default: '8' },
    'ref-spp': { type: 'string', default: '16384' },
    scheduler: { type: 'string', default: 'megakernel' },
    variants: { type: 'string', default: 'alias,power,grid' },
    extra: { type: 'string', default: '' },
    out: { type: 'string' },
    name: { type: 'string', default: 'r5-ab' },
    base: { type: 'string', default: 'alias' },
    ref: { type: 'string', default: 'alias' },
    'no-lock': { type: 'boolean', default: false },
    gpu: { type: 'string' },
  },
});

function cell(scene: string, spp: number, extra: string[], seed: number): { image: Image; ms: number; nonFinite: number } {
  const renderer = values.scheduler === 'wavefront' ? 'pt-wavefront' : 'pt-megakernel';
  const args = ['bench/adapters/matrix.ts', '--renderers', renderer, '--scenes', scene, '--spp', String(spp), '--name', values.name!, '--load-wait', '0', '--extra', [...extra, `pt_seed=${seed}`, ...(values.extra ? values.extra.split(',') : [])].join(',')];
  if (values['no-lock']) args.push('--no-lock');
  if (values.gpu) args.push('--gpu', values.gpu); // Windows: pin the discrete GPU (the default adapter can be the iGPU)
  // matrix.ts exits 0 and writes an EMPTY runs.json when the runner failed to start or the page failed (lock timeout, a device loss): retry once, then throw with the log
  // (the quiet run crashed here with "Cannot read properties of undefined (reading 'runDir')").
  let r = spawnSync('node', args, { cwd: REPO, encoding: 'utf8', maxBuffer: 1 << 26 });
  let entry: RunLogEntry | undefined;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (attempt > 0) r = spawnSync('node', args, { cwd: REPO, encoding: 'utf8', maxBuffer: 1 << 26 });
    if (r.status !== 0) continue;
    const runsPath = join(REPO, 'bench/results/reports', values.name!, 'runs.json');
    const runs = existsSync(runsPath) ? (JSON.parse(readFileSync(runsPath, 'utf8')) as RunLogEntry[]) : [];
    entry = runs.find((e) => e.scene === scene) ?? runs[0];
    if (entry) break;
  }
  if (!entry) throw new Error(`matrix produced no cell for ${scene} ${extra.join(' ')} (status ${r.status}):\n${r.stdout.slice(-2000)}\n${r.stderr.slice(-2000)}`);
  const image = readPFM(readFileSync(join(REPO, entry.runDir, '1-run', `${entry.renderer}__${entry.scene}.pfm`)));
  const ms = /"ms_per_spp":([0-9.eE+-]+)/.exec(r.stdout)?.[1];
  const nf = /"non_finite_pixels":(\d+)/.exec(r.stdout)?.[1];
  return { image, ms: ms ? Number(ms) : NaN, nonFinite: nf ? Number(nf) : 0 };
}

function mean(image: Image): number {
  let s = 0;
  const n = image.width * image.height;
  for (let i = 0; i < n; i++) s += image.data[i * image.channels]! + image.data[i * image.channels + 1]! + image.data[i * image.channels + 2]!;
  return s / (3 * n);
}

const lines: string[] = [];
const say = (s: string) => {
  lines.push(s);
  console.log(s);
};
const spp = Number(values.spp);
const seeds = Number(values.seeds);
const variants = values.variants!.split(',');
for (const scene of values.scenes!.split(',')) {
  say(`\n### ${scene}  (${values.scheduler}, ${spp} spp, ${seeds} hashed seeds, reference ${values.ref} ${values['ref-spp']} spp, ratios to ${values.base}${values.extra ? `, extra ${values.extra}` : ''})`);
  const ref = cell(scene, Number(values['ref-spp']), VARIANTS[values.ref!] ?? values.ref!.split('+'), hashSeed(777)).image;
  const refMean = mean(ref);
  say(`| variant | relBias (mean +- SE) | z | relMSE vs ref | ratio to ${values.base} | non-finite | ms/spp (best effort) | relMSE x ms/spp vs ${values.base} (equal time, best effort) |`);
  say('|---|---|---|---|---|---|---|---|');
  let aliasMse = NaN;
  let aliasCost = NaN;
  for (const v of variants) {
    const extra = VARIANTS[v] ?? v.split('+');
    const biases: number[] = [];
    const mses: number[] = [];
    let nf = 0;
    let ms = NaN;
    for (let s = 0; s < seeds; s++) {
      const c = cell(scene, spp, extra, hashSeed(1000 + s));
      biases.push(mean(c.image) / refMean - 1);
      mses.push(compareImages(c.image, ref).relMse);
      nf += c.nonFinite;
      ms = c.ms;
    }
    const m = biases.reduce((a, b) => a + b, 0) / seeds;
    const se = Math.sqrt(biases.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, seeds - 1) / seeds);
    const mse = mses.reduce((a, b) => a + b, 0) / seeds;
    if (v === values.base) {
      aliasMse = mse;
      aliasCost = mse * ms;
    }
    say(`| ${v} | ${(m * 100).toFixed(3)}% +- ${(se * 100).toFixed(3)}% | ${(m / se).toFixed(1)} | ${mse.toExponential(3)} | ${(mse / aliasMse).toFixed(3)} | ${nf} | ${ms.toFixed(3)} | ${((mse * ms) / aliasCost).toFixed(3)} |`);
  }
}
if (values.out) writeFileSync(values.out, lines.join('\n') + '\n');
