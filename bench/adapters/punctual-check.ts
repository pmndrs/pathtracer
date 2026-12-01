/**
 * S8: the closed-form check of the point / spot light scenes on rendered reports (and the wavefront against the megakernel, per pixel).
 *
 *   node bench/adapters/punctual-check.ts --report <name>[,<name>...] [--pair] [--refs]
 *
 * Reads the final PFM of every cell of `runs.json` (`node bench/adapters/matrix.ts --renderers pt-megakernel,pt-wavefront --scenes punctual-point,punctual-spot,punctual-spot-ramp
 * --spp 256 --name <name>`), prints the closed-form verdict of `punctualVerdict` for each, and with `--pair` the largest per-pixel relative difference between the
 * pt-wavefront and pt-megakernel image of each scene (identical sampler dimensions: they must agree to rounding).
 */
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { readPFM } from '../metrics/pfm.ts';
import type { Image } from '../src/adapter.ts';
import { punctualAnalyticImage } from '../metrics/analytic.ts';
import { PUNCTUAL_PLANE } from '../scenes/ab/punctual.ts';
import { getScene } from '../scenes/index.ts';
import { expectationOf } from './pt-agreement.ts';
import type { RunLogEntry } from './matrix.ts';

const PLANE_SCENES = new Set(['punctual-point', 'punctual-spot']);
const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const load = (e: RunLogEntry): Image => readPFM(readFileSync(join(REPO, e.runDir, '1-run', `${e.renderer}__${e.scene}.pfm`)));

function main(): number {
  const { values } = parseArgs({ options: { report: { type: 'string' }, pair: { type: 'boolean', default: false }, refs: { type: 'boolean', default: false } } });
  if (!values.report) throw new Error('--report <name> is required');
  let failed = 0;
  for (const report of values.report.split(',')) {
    const log = JSON.parse(readFileSync(join(REPO, 'bench', 'results', 'reports', report, 'runs.json'), 'utf8')) as RunLogEntry[];
    const images = new Map<string, Image>();
    for (const e of log) {
      const image = load(e);
      images.set(`${e.renderer}|${e.scene}`, image);
      const verdict = expectationOf(e, image);
      if (verdict.includes('FAIL')) failed++;
      console.log(`${e.renderer.padEnd(14)} ${e.scene.padEnd(20)} ${verdict}`);
    }
    if (values.refs) {
      // Our image against the native references (1024 spp files `bench/references/<scene>/{pbrt-v4-cpu,mitsuba3-llvm_ad_rgb}-1024spp.pfm`): over the plane pixels that are
      // lit by the closed form (the cone-edge ring and everything off the plane masked), mean relative deviation and the largest per-pixel one; the references' own pair is the floor.
      for (const e of log.filter((x) => x.renderer === 'pt-megakernel' && PLANE_SCENES.has(x.scene))) {
        const ours = images.get(`pt-megakernel|${e.scene}`)!;
        const scene = getScene(e.scene);
        const { expected } = punctualAnalyticImage(scene, PUNCTUAL_PLANE, { maskRamp: true });
        const read = (name: string) => readPFM(readFileSync(join(REPO, 'bench', 'references', e.scene, `${name}-1024spp.pfm`)));
        const pbrt = read('pbrt-v4-cpu');
        const mitsuba = read('mitsuba3-llvm_ad_rgb');
        const dev = (test: Image, ref: Image) => {
          let n = 0, sum = 0, max = 0;
          for (let p = 0; p < test.width * test.height; p++) {
            if (!(expected[p * 3 + 1]! > 0)) continue;
            const r = ref.data[p * ref.channels + 1]!;
            if (!(r > 0)) continue;
            const d = (test.data[p * test.channels + 1]! - r) / r;
            n++; sum += d; max = Math.max(max, Math.abs(d));
          }
          return `${(100 * sum / n).toFixed(3)}% mean (max ${(100 * max).toFixed(2)}%, ${n} px)`;
        };
        console.log(`refs ${e.scene.padEnd(14)} ours vs pbrt-v4: ${dev(ours, pbrt)}; ours vs Mitsuba: ${dev(ours, mitsuba)}; Mitsuba vs pbrt-v4: ${dev(mitsuba, pbrt)}`);
      }
    }
    if (values.pair) {
      for (const e of log.filter((x) => x.renderer === 'pt-wavefront')) {
        const a = images.get(`pt-megakernel|${e.scene}`);
        const b = images.get(`pt-wavefront|${e.scene}`);
        if (!a || !b) continue;
        let max = 0;
        let nonFinite = 0;
        for (let p = 0; p < a.width * a.height; p++) {
          let big = 1e-3;
          for (let c = 0; c < 3; c++) big = Math.max(big, Math.abs(a.data[p * a.channels + c]!));
          for (let c = 0; c < 3; c++) {
            const x = a.data[p * a.channels + c]!;
            const y = b.data[p * b.channels + c]!;
            if (!Number.isFinite(x) || !Number.isFinite(y)) { nonFinite++; continue; }
            max = Math.max(max, Math.abs(x - y) / big);
          }
        }
        console.log(`pair ${e.scene.padEnd(20)} wavefront vs megakernel: max per-pixel relative difference ${max.toExponential(2)}, non-finite ${nonFinite}`);
        if (!(max < 1e-4) || nonFinite) failed++;
      }
    }
  }
  return failed ? 1 : 0;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) process.exit(main());
