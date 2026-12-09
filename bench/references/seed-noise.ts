/**
 * Reference noise from independent seeds of ONE renderer (P0.27).
 *
 *   node bench/references/seed-noise.ts --scenes sponza-white,cornell [--renderers pbrt,mitsuba] [--spp 4096] [--seeds 0,1] [--average]
 *
 * `node bench/references/render.ts --scenes S --renderers pbrt --seed 1` renders a second realisation of reference S (the default reference is seed 0). With
 * two (or more) seeds of the same renderer and spp, `R_b - R_a = n_b - n_a` holds exactly with NO systematic difference in it, so `estimateReferenceNoise` gives the clean
 * noise of the reference (bench/metrics/ref-noise.ts); the cross-renderer estimate (pbrt vs Mitsuba) is only an upper bound, because their bias is inside it.
 * Writes `bench/references/<scene>/<renderer-id>-<spp>spp.noise.json` (read by `bench/adapters/baseline.ts`, which then prefers it) and, with `--average`, the mean of
 * the seeds as `<renderer-id>-<spp>spp-mean<K>.pfm` (a K times longer reference: noise / K; the sidecar names the seeds).
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Image } from '../src/adapter.ts';
import { readPFM, writePFM } from '../metrics/pfm.ts';
import { estimateReferenceNoise } from '../metrics/ref-noise.ts';
import { REFERENCES_DIR, RENDERERS, referencePath } from './render.ts';

export interface SeedNoise {
  scene: string;
  renderer: string;
  spp: number;
  seeds: number[];
  /** Noise (relMSE) of ONE seed's reference: mean over the pairs (seed 0, seed k). */
  noise: number;
  /** Standard error of `noise` (pixels independent; the pairs share seed 0, so they are not averaged down). */
  se: number;
  /** relMSE of seed k against seed 0, per k. */
  pairRelMse: number[];
  /** Noise after averaging all K seeds (noise / K). */
  noiseOfMean: number;
  pixels: number;
  /** Spread of the per-pair estimates (max / min): a value far from 1 means the pairs disagree, which fireflies cause. */
  pairSpread: number;
  estimate: 'seeds';
}

/** Pure: images[0] is the seed whose noise is estimated, the others are independent seeds of the same renderer at the same spp. */
export function seedNoise(images: readonly Image[], spp: number): Pick<SeedNoise, 'noise' | 'se' | 'pairRelMse' | 'noiseOfMean' | 'pixels' | 'pairSpread'> {
  if (images.length < 2) throw new Error('need at least two seeds');
  const a = images[0]!;
  const estimates = images.slice(1).map((b) => estimateReferenceNoise(a, b, { sppA: spp, sppB: spp }));
  const noise = estimates.reduce((s, e) => s + e.noise, 0) / estimates.length;
  const se = estimates.reduce((s, e) => s + e.se, 0) / estimates.length;
  const lo = Math.min(...estimates.map((e) => e.noise));
  const hi = Math.max(...estimates.map((e) => e.noise));
  return { noise, se, pairRelMse: estimates.map((e) => e.pairRelMse), noiseOfMean: noise / images.length, pixels: estimates[0]!.pixels, pairSpread: lo > 0 ? hi / lo : 1 };
}

export function noiseSidecarPath(scene: string, rendererId: string, spp: number): string {
  return join(REFERENCES_DIR, scene, `${rendererId}-${spp}spp.noise.json`);
}

/** The seed-based noise of a reference when `seed-noise.ts` wrote one, else null. */
export function readSeedNoise(scene: string, rendererId: string, spp: number): SeedNoise | null {
  const path = noiseSidecarPath(scene, rendererId, spp);
  return existsSync(path) ? (JSON.parse(readFileSync(path, 'utf8')) as SeedNoise) : null;
}

function averageImages(images: readonly Image[]): Image {
  const first = images[0]!;
  const data = new Float32Array(first.data.length);
  for (const im of images) for (let i = 0; i < data.length; i++) data[i]! += im.data[i]! / images.length;
  return { width: first.width, height: first.height, channels: first.channels, data };
}

function main(): void {
  const args = new Map<string, string>();
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) if (argv[i]!.startsWith('--')) args.set(argv[i]!.slice(2), argv[i + 1] && !argv[i + 1]!.startsWith('--') ? argv[++i]! : 'true');
  const scenes = (args.get('scenes') ?? '').split(',').filter(Boolean);
  if (scenes.length === 0) throw new Error('usage: node bench/references/seed-noise.ts --scenes a,b [--renderers pbrt,mitsuba] [--spp 4096] [--seeds 0,1] [--average]');
  const renderers = (args.get('renderers') ?? 'pbrt,mitsuba').split(',');
  const spp = Number(args.get('spp') ?? 4096);
  const seeds = (args.get('seeds') ?? '0,1').split(',').map(Number);
  if (seeds.length < 2 || seeds[0] !== 0) throw new Error('--seeds needs at least two seeds and starts with 0 (the default reference)');
  for (const scene of scenes) {
    for (const key of renderers) {
      const spec = RENDERERS[key];
      if (!spec) throw new Error(`unknown renderer '${key}'`);
      const paths = seeds.map((s) => referencePath(scene, spec.id, spp, 'pfm', s));
      const missing = paths.filter((p) => !existsSync(p));
      if (missing.length > 0) {
        console.log(`skip ${scene} ${spec.id}: missing ${missing.map((p) => p.replace(`${REFERENCES_DIR}/`, '')).join(', ')} (render with: node bench/references/render.ts --scenes ${scene} --renderers ${key} --spp ${spp} --seed N)`);
        continue;
      }
      const images = paths.map((p) => readPFM(readFileSync(p)));
      const r = seedNoise(images, spp);
      const out: SeedNoise = { scene, renderer: spec.id, spp, seeds, ...r, estimate: 'seeds' };
      writeFileSync(noiseSidecarPath(scene, spec.id, spp), `${JSON.stringify(out, null, 2)}\n`);
      console.log(`${scene} ${spec.id} ${spp}spp seeds ${seeds.join(',')}: noise ${r.noise.toExponential(2)} +- ${r.se.toExponential(2)} (pairs ${r.pairRelMse.map((v) => v.toExponential(2)).join(', ')}, spread ${r.pairSpread.toFixed(2)}), mean of ${seeds.length}: ${r.noiseOfMean.toExponential(2)}`);
      if (args.has('average')) {
        const mean = averageImages(images);
        const base = join(dirname(paths[0]!), `${spec.id}-${spp}spp-mean${seeds.length}`);
        writeFileSync(`${base}.pfm`, writePFM(mean));
        writeFileSync(`${base}.json`, `${JSON.stringify({ scene, renderer: spec.id, spp: spp * seeds.length, seedsAveraged: seeds, sppPerSeed: spp, noiseOfMean: r.noiseOfMean, date: new Date().toISOString() }, null, 2)}\n`);
        console.log(`  wrote ${base.replace(`${REFERENCES_DIR}/`, '')}.pfm (${spp * seeds.length} spp equivalent)`);
      }
    }
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) main();
