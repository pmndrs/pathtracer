/**
 * VDB-P1.9: the gate of `vol-vdb-smoke` rendered from its NanoVDB asset (`pt_grid_source=nanovdb,pt_nvdb=file`) against the pbrt-v4 reference. Correctness only: no timing is read.
 *
 *   node bench/adapters/matrix.ts --renderers pt-megakernel --scenes vol-vdb-smoke --spp 4096 --name vdb-smoke-nvdb --load-wait 0 --extra pt_grid_source=nanovdb,pt_nvdb=file,pt_volume_outputs=1
 *   node bench/adapters/vdb-gate.ts --report vdb-smoke-nvdb [--scene vol-vdb-smoke] [--max 4.84e-5] [--sigmas 2]
 *
 * Gates (exit 1 when one fails):
 *  1. relMSE (eps 1e-2, bench/metrics `compareImages`) of our 4096 spp image against `bench/references/<scene>/pbrt-v4-cpu-4096spp.pfm` <= `--max` (4.84e-5: the pbrt-vs-Mitsuba
 *     relMSE of this scene, i.e. the references' own noise floor, not an allowance for a regression; the dense grid reads 3.8e-5).
 *  2. Image mean within `--sigmas` (2) standard errors of pbrt's, per channel. The standard error is OURS ALONE: sqrt(sum over pixels of stdError^2) / pixels, from the per-pixel
 *     standard-error plane of `volumes.outputs` (`vol_stderr`; the beauty image is bit-identical with and without the outputs). pbrt's own noise at 4096 spp is NOT added (its
 *     per-pixel variance is not in a PFM), so this test is stricter on us than a two-sample test: a failure by a small margin can be pbrt's noise. Printed next to it, not gated:
 *     the same difference against Mitsuba and pbrt against Mitsuba (what two correct renderers show).
 * Not here: "one storage binding for grid data" is kernel text (`packages/pathtracer/src/volume/nanovdb.test.ts`, `bench/scenes/volumes/vdb-nanovdb.test.ts`); megakernel vs
 * wavefront per pixel is `node bench/runner/run.ts --page wf-p5-check --args cases=vol-vdb-smoke-nanovdb-file,vol-vdb-smoke-nanovdb-brick variants=plain,inline spp=16 tol=7e-5`.
 */
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import type { Image } from '../src/adapter.ts';
import { compareImages } from '../metrics/metrics.ts';
import { readPFM } from '../metrics/pfm.ts';
import type { RunLogEntry } from './matrix.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const load = (path: string): Image => readPFM(readFileSync(path));

/** Mean per channel over the pixels that are finite in every listed image (so all means are over the same pixels). */
export function commonMeans(images: readonly Image[]): { means: number[][]; used: number } {
  const n = images[0]!.width * images[0]!.height;
  const means = images.map(() => [0, 0, 0]);
  let used = 0;
  for (let i = 0; i < n; i++) {
    if (!images.every((im) => Number.isFinite((im.data[i * im.channels] as number) + (im.data[i * im.channels + 1] as number) + (im.data[i * im.channels + 2] as number)))) continue;
    used++;
    images.forEach((im, k) => { for (let c = 0; c < 3; c++) means[k]![c]! += im.data[i * im.channels + c] as number; });
  }
  return { means: means.map((m) => m.map((v) => v / Math.max(1, used))), used };
}

/** Standard error of the image mean per channel from a per-pixel standard-error plane (independent pixels): sqrt(sum se^2) / pixels. */
export function meanStdError(se: Image): number[] {
  const n = se.width * se.height;
  const sum = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) sum[c]! += (se.data[i * se.channels + c] as number) ** 2;
  return sum.map((v) => Math.sqrt(v) / n);
}

function main(): number {
  const { values } = parseArgs({ options: { report: { type: 'string' }, scene: { type: 'string', default: 'vol-vdb-smoke' }, max: { type: 'string', default: '4.84e-5' }, sigmas: { type: 'string', default: '2' } } });
  if (!values.report) throw new Error('--report <name> is required (a matrix.ts report of pt-megakernel with pt_volume_outputs=1)');
  const log = JSON.parse(readFileSync(join(REPO, 'bench', 'results', 'reports', values.report, 'runs.json'), 'utf8')) as RunLogEntry[];
  const entry = log.find((e) => e.scene === values.scene && e.renderer === 'pt-megakernel');
  if (!entry) throw new Error(`report ${values.report} has no pt-megakernel cell of ${values.scene}`);
  const dir = join(REPO, entry.runDir, '1-run');
  const ours = load(join(dir, `pt-megakernel__${entry.scene}.pfm`));
  const sePath = join(dir, `pt-megakernel__${entry.scene}__vol_stderr.pfm`);
  if (!existsSync(sePath)) throw new Error(`${sePath} is missing: render with --extra pt_volume_outputs=1`);
  const refDir = join(REPO, 'bench', 'references', entry.scene);
  const pbrtPath = join(refDir, 'pbrt-v4-cpu-4096spp.pfm');
  if (!existsSync(pbrtPath)) throw new Error(`${pbrtPath} is missing (git-ignored): node bench/references/render.ts --scenes ${entry.scene} --renderers pbrt,mitsuba --spp 4096`);
  const pbrt = load(pbrtPath);
  const mitsubaPath = join(refDir, 'mitsuba3-llvm_ad_rgb-4096spp.pfm');
  const mitsuba = existsSync(mitsubaPath) ? load(mitsubaPath) : null;
  const max = Number(values.max), sigmas = Number(values.sigmas);

  const m = compareImages(ours, pbrt);
  const relOk = m.relMse <= max;
  console.log(`${entry.scene} ${entry.spp} spp (${values.report})`);
  console.log(`1. relMSE vs pbrt 4096 spp: ${m.relMse.toExponential(3)}  (gate <= ${max.toExponential(2)})  -> ${relOk ? 'PASS' : 'FAIL'}   relBias ${(m.relBias * 100).toFixed(3)}%`);
  if (mitsuba) console.log(`   context: ours vs Mitsuba ${compareImages(ours, mitsuba).relMse.toExponential(3)}, Mitsuba vs pbrt (the floor) ${compareImages(mitsuba, pbrt).relMse.toExponential(3)}`);

  const se = meanStdError(load(sePath));
  const { means, used } = commonMeans(mitsuba ? [ours, pbrt, mitsuba] : [ours, pbrt]);
  const [mo, mp, mm] = means as [number[], number[], number[] | undefined];
  const z = [0, 1, 2].map((c) => (mo[c]! - mp[c]!) / se[c]!);
  const meanOk = z.every((v) => Math.abs(v) <= sigmas);
  console.log(`2. image mean (over ${used} of ${ours.width * ours.height} pixels finite in every image):`);
  console.log(`   ours ${mo.map((v) => v.toFixed(6)).join(' ')}   pbrt ${mp.map((v) => v.toFixed(6)).join(' ')}   SE(ours) ${se.map((v) => v.toExponential(2)).join(' ')}`);
  console.log(`   (ours - pbrt) / SE: ${z.map((v) => v.toFixed(2)).join(' ')}  (gate |z| <= ${sigmas})  -> ${meanOk ? 'PASS' : 'FAIL'}`);
  if (mm) console.log(`   context: Mitsuba ${mm.map((v) => v.toFixed(6)).join(' ')}; (ours - Mitsuba) / SE ${[0, 1, 2].map((c) => ((mo[c]! - mm[c]!) / se[c]!).toFixed(2)).join(' ')}; (pbrt - Mitsuba) / SE(ours) ${[0, 1, 2].map((c) => ((mp[c]! - mm[c]!) / se[c]!).toFixed(2)).join(' ')}`);
  return relOk && meanOk ? 0 : 1;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) process.exit(main());
