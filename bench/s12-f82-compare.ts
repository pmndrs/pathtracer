/**
 * S12 (V841): our `pt_f82=1` metal against the pbrt-v4 and Mitsuba 3 references of `s12-f82-*-sphere` (their exporters write the conductor fitted to F0 and the F82 value), next to the same renders with the
 * option off. Reads the PFMs a `matrix.ts` run wrote (reports `s12f82on`, `s12f82off`) and the 1024 spp references of `bench/references/<scene>/`.
 *
 *   node bench/s12-f82-compare.ts [onReport] [offReport]
 */
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { compareImages } from './metrics/metrics.ts';
import { readPFM } from './metrics/pfm.ts';

const REPO = resolve(import.meta.dirname, '..');
const [onReport = 's12f82on', offReport = 's12f82off'] = process.argv.slice(2);
const load = (p: string) => readPFM(readFileSync(p));
const mean = (img: ReturnType<typeof load>): number[] => {
  const n = img.width * img.height;
  const s = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) s[c]! += img.data[i * img.channels + c]!;
  return s.map((v) => v / n);
};
function ours(report: string, scene: string) {
  const runs = JSON.parse(readFileSync(join(REPO, 'bench/results/reports', report, 'runs.json'), 'utf8')) as { scene: string; runDir: string }[];
  const r = runs.find((x) => x.scene === scene)!;
  return load(join(REPO, r.runDir, '1-run', `pt-megakernel__${scene}.pfm`));
}
for (const scene of ['s12-f82-copper-sphere', 's12-f82-neutral-sphere']) {
  const refs = { pbrt: load(join(REPO, 'bench/references', scene, 'pbrt-v4-cpu-1024spp.pfm')), mitsuba: load(join(REPO, 'bench/references', scene, 'mitsuba3-llvm_ad_rgb-1024spp.pfm')) };
  console.log(`${scene}`);
  console.log(`  pbrt vs mitsuba relMSE ${compareImages(refs.pbrt, refs.mitsuba).relMse.toExponential(2)} (the references' own spread), means pbrt ${mean(refs.pbrt).map((v) => v.toFixed(4))} mitsuba ${mean(refs.mitsuba).map((v) => v.toFixed(4))}`);
  for (const [label, report] of [['f82 on ', onReport], ['f82 off', offReport]] as const) {
    const img = ours(report, scene);
    const m = mean(img);
    for (const [rn, ref] of Object.entries(refs)) {
      const c = compareImages(img, ref);
      const mr = mean(ref);
      console.log(`  ${label} vs ${rn.padEnd(7)} relMSE ${c.relMse.toExponential(2)}  mean ${m.map((v) => v.toFixed(4))}  relBias ${m.map((v, k) => ((v / mr[k]! - 1) * 100).toFixed(2) + '%').join(' ')}`);
    }
  }
}
