/**
 * P1.7 acceptance of `volumes.gridSource: 'nanovdb'` (`pt_grid_source=nanovdb`) from matrix.ts reports. Correctness only: no timing is read.
 *
 *   node bench/adapters/nanovdb-check.ts --expect <report>[,<report>...]            the scenes' analytic expectation (as pt-agreement.ts; works for scenes without references)
 *   node bench/adapters/nanovdb-check.ts --pair <reportA>,<reportB> [--max 1e-5]    same scene, same seed, two grid sources: relMSE of A against B (eps 1e-2, bench/metrics)
 *
 * The pair is NOT expected to be bit-identical: the pool's brick walk never emits a zero-length segment at a cell corner (the dense DDA can, and its callers stop on one), and the
 * NanoVDB reader sums the eight taps in another order. Both are f32 rounding of single paths, so the gate is the image, `--max` (default 1e-5; exit 1 above it).
 * Also printed: the fraction of bit-identical pixels and the largest per-pixel relative difference (a path that flipped a tracking decision shows there).
 */
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import type { Image } from '../src/adapter.ts';
import { compareImages } from '../metrics/metrics.ts';
import { readPFM } from '../metrics/pfm.ts';
import type { RunLogEntry } from './matrix.ts';
import { expectationOf } from './pt-agreement.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

function cells(report: string): { entry: RunLogEntry; image: Image }[] {
  const log = JSON.parse(readFileSync(join(REPO, 'bench', 'results', 'reports', report, 'runs.json'), 'utf8')) as RunLogEntry[];
  return log.map((entry) => ({ entry, image: readPFM(readFileSync(join(REPO, entry.runDir, '1-run', `${entry.renderer}__${entry.scene}.pfm`))) }));
}

/** Image mean per channel, the fraction of pixels equal bit for bit, and the largest |a - b| / max(|b|, floor) over the pixels (floor: 1e-3 of the image mean). */
export function pixelDiff(a: Image, b: Image): { meanA: number[]; meanB: number[]; identical: number; maxRel: number } {
  const n = a.width * a.height;
  const meanA = [0, 0, 0], meanB = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
    meanA[c]! += (a.data[i * a.channels + c] as number) / n;
    meanB[c]! += (b.data[i * b.channels + c] as number) / n;
  }
  const floor = 1e-3 * Math.max(meanB[0]!, meanB[1]!, meanB[2]!);
  let same = 0, maxRel = 0;
  for (let i = 0; i < n; i++) {
    let eq = true, d = 0, m = floor;
    for (let c = 0; c < 3; c++) {
      const x = a.data[i * a.channels + c] as number, y = b.data[i * b.channels + c] as number;
      if (!Object.is(x, y)) eq = false;
      d = Math.max(d, Math.abs(x - y));
      m = Math.max(m, Math.abs(y));
    }
    if (eq) same++;
    maxRel = Math.max(maxRel, d / m);
  }
  return { meanA, meanB, identical: same / n, maxRel };
}

function main(): number {
  const { values } = parseArgs({ options: { expect: { type: 'string', default: '' }, pair: { type: 'string', default: '' }, max: { type: 'string', default: '1e-5' } } });
  let failed = 0;
  for (const report of values.expect.split(',').filter(Boolean)) {
    for (const { entry, image } of cells(report)) {
      const verdict = expectationOf(entry, image);
      console.log(`${report}  ${entry.scene}  ${entry.spp} spp  ${verdict}`);
      if (!verdict.includes('PASS')) failed++;
    }
  }
  if (values.pair) {
    const [ra, rb] = values.pair.split(',') as [string, string];
    const a = cells(ra), b = cells(rb);
    const max = Number(values.max);
    for (const ca of a) {
      const cb = b.find((c) => c.entry.scene === ca.entry.scene && c.entry.spp === ca.entry.spp);
      if (!cb) throw new Error(`${rb} has no ${ca.entry.scene} at ${ca.entry.spp} spp`);
      const m = compareImages(ca.image, cb.image);
      const d = pixelDiff(ca.image, cb.image);
      const ok = m.relMse <= max;
      console.log(`${ra} vs ${rb}  ${ca.entry.scene}  ${ca.entry.spp} spp  relMSE ${m.relMse.toExponential(3)} (gate ${max.toExponential(0)}) -> ${ok ? 'PASS' : 'FAIL'}   mean ${d.meanA.map((v) => v.toFixed(6)).join(' ')} vs ${d.meanB.map((v) => v.toFixed(6)).join(' ')}   bit-identical pixels ${(d.identical * 100).toFixed(2)}%   max pixel rel diff ${d.maxRel.toExponential(2)}`);
      if (!ok) failed++;
    }
  }
  return failed ? 1 : 0;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) process.exit(main());
