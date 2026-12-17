/**
 * Offline region error of the emission-plane A/B (issue #58, P4.5c / V925): tonemapped (x / (1 + x)) squared error over the lamps' pixels dilated by 2, the energy of that
 * region against the reference, and the energy in the 2 px ring (not lamp) over the lamps' own. Reads the PFMs the `realtime-pipeline` page uploads (`upload=1`, the default).
 *
 *   node bench/realtime/emission-region-error.ts <incoming-run-dir>... [--threshold 8] [--scene sponza-lamps-visible] [--ref <static reference.pfm>] [--pathrefs <dir>]
 *
 * Several run directories (one per seed) are averaged per case. Prints a markdown table (mean of the seeds); `--json` prints the raw numbers.
 */
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { readPFM } from '../metrics/pfm.ts';

const argv = process.argv.slice(2);
const dirs: string[] = [];
let threshold = 8;
let scene = 'sponza-lamps-visible';
let asJson = false;
let refPath = '';
let pathRefDir = '';
for (let i = 0; i < argv.length; i++) {
  const a = argv[i] as string;
  if (a === '--threshold') threshold = Number(argv[++i]);
  else if (a === '--scene') scene = argv[++i] as string;
  else if (a === '--json') asJson = true;
  else if (a === '--ref') refPath = argv[++i] as string; // the static reference when the run reused one (`refFile=`)
  else if (a === '--pathrefs') pathRefDir = argv[++i] as string; // path references a run reused (`pathRefFrom=`, P4.5e)
  else dirs.push(a);
}
if (!dirs.length) throw new Error('usage: emission-region-error.ts <incoming-run-dir>... [--threshold 8] [--scene name] [--json]');

type Img = { width: number; height: number; channels: number; data: Float32Array };
const luma = (im: Img, i: number): number => 0.2126 * (im.data[i * im.channels] as number) + 0.7152 * (im.data[i * im.channels + 1] as number) + 0.0722 * (im.data[i * im.channels + 2] as number);

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  let cur = mask;
  for (let pass = 0; pass < r; pass++) {
    const next = new Uint8Array(cur);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (cur[y * w + x]) continue;
      let hit = 0;
      for (let dy = -1; dy <= 1 && !hit; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < w && yy < h && cur[yy * w + xx]) { hit = 1; break; }
      }
      next[y * w + x] = hit;
    }
    cur = next;
  }
  return cur;
}

function region(test: Img, ref: Img): { tmse: number; energy: number; ring: number } {
  const { width: w, height: h } = ref;
  const lamp = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) lamp[i] = luma(ref, i) >= threshold ? 1 : 0;
  const reg = dilate(lamp, w, h, 2);
  let se = 0;
  let n = 0;
  let et = 0;
  let er = 0;
  let ringT = 0;
  let lampT = 0;
  for (let i = 0; i < w * h; i++) {
    if (!reg[i]) continue;
    for (let c = 0; c < 3; c++) {
      const t = test.data[i * test.channels + c] as number;
      const r = ref.data[i * ref.channels + c] as number;
      const d = Math.max(t, 0) / (1 + Math.max(t, 0)) - r / (1 + r);
      se += d * d;
      et += t;
      er += r;
      if (lamp[i]) lampT += t;
      else ringT += t;
    }
    n += 3;
  }
  return { tmse: se / n, energy: et / er, ring: lampT > 0 ? ringT / lampT : NaN };
}

const results = new Map<string, { tmse: number[]; energy: number[]; ring: number[] }>();
for (const dir of dirs) {
  const run = readdirSync(dir).includes('1-run') ? join(dir, '1-run') : dir;
  const files = readdirSync(run).filter((f) => f.endsWith('.pfm'));
  const load = (f: string): Img => readPFM(readFileSync(join(run, f))) as unknown as Img;
  const staticRef = files.find((f) => f.startsWith(`reference-${scene}-`));
  if (!staticRef && !refPath && !pathRefDir) throw new Error(`${run}: no reference-${scene}-*.pfm (pass --ref <file>)`);
  const sref = staticRef ? load(staticRef) : refPath ? (readPFM(readFileSync(refPath)) as unknown as Img) : null;
  const cache = new Map<string, Img>();
  for (const f of files) {
    let m = new RegExp(`^${scene}_nee_static_(.+)_f(\\d+)-final\\.pfm$`).exec(f);
    let ref: Img | undefined;
    let key = '';
    if (m) {
      ref = sref ?? undefined;
      key = `static f${m[2]} | ${m[1]}`;
    } else if ((m = new RegExp(`^${scene}_nee-path-(.+)-f(\\d+)-final\\.pfm$`).exec(f))) {
      const local = files.find((g) => g.startsWith(`pathref-${scene}-f${m![2]}-`));
      const ext = !local && pathRefDir ? readdirSync(pathRefDir).find((g) => g.startsWith(`pathref-${scene}-f${m![2]}-`)) : undefined;
      const prf = local ?? (ext ? join(pathRefDir, ext) : undefined);
      if (!prf) continue;
      if (!cache.has(prf)) cache.set(prf, local ? load(local) : (readPFM(readFileSync(prf)) as unknown as Img));
      ref = cache.get(prf);
      key = `path pose${m[2]} | ${m[1]}`;
    }
    if (!ref) continue;
    const r = region(load(f), ref);
    const e = results.get(key) ?? { tmse: [], energy: [], ring: [] };
    e.tmse.push(r.tmse);
    e.energy.push(r.energy);
    e.ring.push(r.ring);
    results.set(key, e);
  }
}
const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;
if (asJson) {
  console.log(JSON.stringify(Object.fromEntries([...results].map(([k, v]) => [k, { tmse: mean(v.tmse), energy: mean(v.energy), ring: mean(v.ring), seeds: v.tmse.length }])), null, 1));
} else {
  console.log('| case | arm | seeds | tonemapped MSE x 1e-3 | energy ratio to reference | ring energy / lamp energy |');
  console.log('|---|---|---|---|---|---|');
  for (const [k, v] of [...results].sort((a, b) => a[0].localeCompare(b[0]))) {
    const [c, arm] = k.split(' | ');
    console.log(`| ${c} | ${arm} | ${v.tmse.length} | ${(1e3 * mean(v.tmse)).toFixed(1)} | ${mean(v.energy).toFixed(2)} | ${mean(v.ring).toFixed(3)} |`);
  }
}
