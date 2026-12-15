/**
 * Render media scenes with Blender Cycles (CPU, headless) as a reference (P5.v14, issue #23). Cycles is RUN, never read (GPL).
 *
 *   node bench/references/blender-render.ts --scenes a,b [--spp N] [--seed N] [--threads 8] [--force]
 *
 * Per scene: export (`bench/exporters/blender.ts` -> blender.json), run `bench/references/blender_render.py` inside Blender, and write
 *   bench/references/<scene>/blender-cycles-<spp>spp[-seed<N>].pfm   (linear float32 RGB; git-ignored)
 *   bench/references/<scene>/blender-cycles-<spp>spp[-seed<N>].json  (sidecar, same shape as the pbrt / Mitsuba ones)
 * `BLENDER` overrides the binary (default /Applications/Blender.app/Contents/MacOS/Blender). Cycles' bounce counters map as `volume_bounces = maxDepth - 1`,
 * `max_bounces = maxDepth`, `min_light_bounces = maxDepth` (no Russian roulette): `vol-slab-single` at maxDepth 1 reads the closed form (V820).
 */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { cpus, hostname, platform, release, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { toBlender } from '../exporters/blender.ts';
import { writeExport } from '../exporters/index.ts';
import { getScene } from '../scenes/index.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..');
const BLENDER = process.env['BLENDER'] ?? '/Applications/Blender.app/Contents/MacOS/Blender';
const SCRIPT = join(HERE, 'blender_render.py');
export const BLENDER_ID = 'blender-cycles';

export const blenderPath = (scene: string, spp: number, ext: 'pfm' | 'json', seed = 0): string => join(HERE, scene, `${BLENDER_ID}-${spp}spp${seed > 0 ? `-seed${seed}` : ''}.${ext}`);

export function renderBlender(sceneName: string, spp: number, seed: number, threads: number, force: boolean, extra: string[] = []): void {
  const pfm = blenderPath(sceneName, spp, 'pfm', seed);
  const sidecar = blenderPath(sceneName, spp, 'json', seed);
  if (!force && existsSync(pfm) && existsSync(sidecar)) {
    console.log(`skip   ${sceneName} ${BLENDER_ID} ${spp}spp seed ${seed} (cached)`);
    return;
  }
  const scene = getScene(sceneName);
  const exported = toBlender(scene, { assetsDir: join(REPO, 'bench', 'assets'), spp });
  mkdirSync(dirname(pfm), { recursive: true });
  const work = mkdtempSync(join(tmpdir(), 'blender-ref-'));
  try {
    const sceneFile = writeExport(exported, work);
    const args = ['-b', '-noaudio', '-t', String(threads), '-P', SCRIPT, '--', sceneFile, pfm, String(spp), String(seed), ...extra];
    console.log(`render ${sceneName} ${BLENDER_ID} ${spp}spp seed ${seed} ...`);
    const t0 = process.hrtime.bigint();
    const r = spawnSync(BLENDER, args, { encoding: 'utf8', maxBuffer: 1 << 28 });
    const seconds = Number(process.hrtime.bigint() - t0) / 1e9;
    const line = (r.stdout ?? '').split('\n').find((l) => l.startsWith('BLENDER_RESULT '));
    if (r.status !== 0 || !line) throw new Error(`blender failed (${r.status}):\n${r.stderr}\n${r.stdout}`);
    const info = JSON.parse(line.slice('BLENDER_RESULT '.length)) as { blender: string; seconds: number; settings: Record<string, unknown>; mean: number[]; nonFinite: number };
    writeFileSync(sidecar, JSON.stringify({
      scene: sceneName, renderer: BLENDER_ID, version: `blender ${info.blender} (Cycles, CPU)`, spp, seed, seconds: Number(seconds.toFixed(2)),
      command: [BLENDER.replace(/^.*\//, ''), ...args.slice(0, 3), SCRIPT.replace(REPO + '/', ''), '--', 'blender.json', pfm.replace(REPO + '/', ''), String(spp), String(seed), ...extra].join(' '),
      settings: {
        maxDepth: scene.integrator.maxDepth, film: scene.film, integrator: 'cycles path (volume distance sampling)', rr: false, sampler: 'cycles default (tabulated sobol)', filter: 'box 1.0',
        renderSeconds: Number(info.seconds.toFixed(3)), spectral: false, nonFinitePixels: info.nonFinite, cycles: info.settings,
      },
      approximations: exported.approximations,
      host: { hostname: hostname(), platform: `${platform()} ${release()}`, cpus: cpus().length, cpuModel: cpus()[0]?.model },
      date: new Date().toISOString(),
    }, null, 2) + '\n');
    console.log(`done   ${sceneName} ${BLENDER_ID} ${spp}spp in ${seconds.toFixed(1)}s (mean ${info.mean[0]?.toFixed(5)})`);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

function main(): void {
  const o: Record<string, string> = {};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) if (argv[i]!.startsWith('--')) o[argv[i]!.slice(2)] = argv[i + 1] && !argv[i + 1]!.startsWith('--') ? argv[++i]! : 'true';
  if (!existsSync(BLENDER)) throw new Error(`Blender not found at ${BLENDER} (set BLENDER)`);
  if (!o['scenes']) throw new Error('--scenes a,b required');
  const spp = Number(o['spp'] ?? 4096);
  const seeds = (o['seed'] ?? '0').split(',').map(Number);
  const threads = Number(o['threads'] ?? 8);
  for (const s of o['scenes'].split(',')) for (const seed of seeds) renderBlender(s, spp, seed, threads, o['force'] === 'true');
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) main();
