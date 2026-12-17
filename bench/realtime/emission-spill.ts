/**
 * Where the whole-image relMSE of the emission-plane A/B comes from (issue #58, P4.5e): splits relMSE (the page's metric: per pixel mean over rgb of (t - r)^2 / (r^2 + 0.01), averaged over
 * the image) into the contributions of four regions, so the parts add up to the image's relMSE:
 *   lamp   reference luminance >= threshold;
 *   ring0  the 2 px ring around the lamps (display size; 1 px at the render size) where the reference is ~0 (luminance < `--dark`, default 0.1): the "spill" pixels;
 *   ring   the rest of that ring;
 *   rest   everything else.
 * Per case and arm, at three points of the chain: `render` = the denoised stage (render size, the composite of SVGF + the emission plane / history, against the reference
 * resampled to the render size, as the page does), `upsampled` = that stage resampled to the display size by the CPU's bilinear tent (the chain WITHOUT the upscaler's
 * temporal path), `final` = the upscaler's output. With `emission` uploads (the page writes them with `emitThreshold`) it also splits the emission history alone
 * (`hist`: the emission plane after the temporal pass, render size, rest-free) against the reference at the render size, in the lamp and ring regions only.
 *
 *   node bench/realtime/emission-spill.ts <incoming-run-dir>... [--ref <static reference.pfm>] [--pathrefs <dir>] [--threshold 8] [--dark 0.1] [--scene sponza-lamps-visible] [--json]
 *
 * Several run directories (one per seed) give one row per case and arm: the median over seeds (min..max with --json).
 */
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { readPFM } from '../metrics/pfm.ts';
import { resample } from './chain-math.ts';

type Img = { width: number; height: number; channels: number; data: Float32Array };
const argv = process.argv.slice(2);
const dirs: string[] = [];
let threshold = 8;
let dark = 0.1;
let scene = 'sponza-lamps-visible';
let refPath = '';
let asJson = false;
let pathRefDir = '';
for (let i = 0; i < argv.length; i++) {
  const a = argv[i] as string;
  if (a === '--threshold') threshold = Number(argv[++i]);
  else if (a === '--dark') dark = Number(argv[++i]);
  else if (a === '--scene') scene = argv[++i] as string;
  else if (a === '--ref') refPath = argv[++i] as string;
  else if (a === '--json') asJson = true;
  else if (a === '--pathrefs') pathRefDir = argv[++i] as string; // path references a run reused (`pathRefFrom=`)
  else dirs.push(a);
}
if (!dirs.length) throw new Error('usage: emission-spill.ts <incoming-run-dir>... [--ref <file>] [--threshold 8] [--dark 0.1] [--json]');

const EPS = 1e-2;
const luma = (im: Img, i: number): number => 0.2126 * (im.data[i * im.channels] as number) + 0.7152 * (im.data[i * im.channels + 1] as number) + 0.0722 * (im.data[i * im.channels + 2] as number);
function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  let cur = mask;
  for (let pass = 0; pass < r; pass++) {
    const next = new Uint8Array(cur);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (cur[y * w + x]) continue;
      for (let dy = -1; dy <= 1 && !next[y * w + x]; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < w && yy < h && cur[yy * w + xx]) { next[y * w + x] = 1; break; }
      }
    }
    cur = next;
  }
  return cur;
}
const REGIONS = ['lamp', 'ring0', 'ring', 'rest'] as const;
type Split = Record<(typeof REGIONS)[number] | 'total', number> & { ring0_px: number; ring0_mean: number };
/** Region index per pixel: 0 lamp, 1 dark ring, 2 ring, 3 rest. */
function regionsOf(ref: Img, ringPx: number): Uint8Array {
  const n = ref.width * ref.height;
  const lamp = new Uint8Array(n);
  for (let i = 0; i < n; i++) lamp[i] = luma(ref, i) >= threshold ? 1 : 0;
  const near = dilate(lamp, ref.width, ref.height, ringPx);
  const reg = new Uint8Array(n);
  for (let i = 0; i < n; i++) reg[i] = lamp[i] ? 0 : near[i] ? (luma(ref, i) < dark ? 1 : 2) : 3;
  return reg;
}
function split(test: Img, ref: Img, reg: Uint8Array, only?: Set<number>): Split {
  const n = ref.width * ref.height;
  const sums = [0, 0, 0, 0];
  let r0n = 0;
  let r0t = 0;
  for (let i = 0; i < n; i++) {
    const k = reg[i] as number;
    if (only && !only.has(k)) continue;
    let s = 0;
    for (let c = 0; c < 3; c++) {
      const t = test.data[i * test.channels + c] as number;
      const r = ref.data[i * ref.channels + c] as number;
      s += ((t - r) * (t - r)) / (r * r + EPS);
    }
    sums[k] = (sums[k] as number) + s / 3;
    if (k === 1) { r0n++; r0t += luma(test, i); }
  }
  const out = { total: (sums[0]! + sums[1]! + sums[2]! + sums[3]!) / n, ring0_px: r0n, ring0_mean: r0n ? r0t / r0n : 0 } as Split;
  REGIONS.forEach((name, k) => (out[name] = (sums[k] as number) / n));
  return out;
}

type Row = { final?: Split; upsampled?: Split; render?: Split; hist?: Split };
const rows = new Map<string, Row[]>();
for (const dir of dirs) {
  const run = readdirSync(dir).includes('1-run') ? join(dir, '1-run') : dir;
  const sub = readdirSync(run).find((f) => f === 'realtime-pipeline');
  const root = sub ? join(run, sub) : run;
  const files = readdirSync(root).filter((f) => f.endsWith('.pfm'));
  const load = (f: string): Img => readPFM(readFileSync(join(root, f))) as unknown as Img;
  const sref = files.find((f) => f.startsWith(`reference-${scene}-`));
  const staticRef = sref ? load(sref) : refPath ? (readPFM(readFileSync(refPath)) as unknown as Img) : null;
  const refCache = new Map<string, { display: Img; render: Img; regD: Uint8Array; regR: Uint8Array }>();
  const refsFor = (key: string, display: Img, rw: number, rh: number) => {
    let e = refCache.get(key);
    if (!e) {
      const render = resample(display, rw, rh) as Img;
      e = { display, render, regD: regionsOf(display, 2), regR: regionsOf(render, 1) };
      refCache.set(key, e);
    }
    return e;
  };
  for (const f of files) {
    let m = new RegExp(`^${scene}_nee_static_(.+)_f(\\d+)-final\\.pfm$`).exec(f);
    let prefix = '';
    let key = '';
    let display: Img | null = null;
    let refKey = '';
    if (m) {
      if (!staticRef) throw new Error(`${root}: no reference-${scene}-*.pfm (pass --ref)`);
      prefix = f.replace(/-final\.pfm$/, '');
      key = `static f${m[2]} | ${m[1]}`;
      display = staticRef;
      refKey = 'static';
    } else if ((m = new RegExp(`^${scene}_nee-path-(.+)-f(\\d+)-final\\.pfm$`).exec(f))) {
      const prf = files.find((g) => g.startsWith(`pathref-${scene}-f${m![2]}-`));
      const ext = !prf && pathRefDir ? readdirSync(pathRefDir).find((g) => g.startsWith(`pathref-${scene}-f${m![2]}-`)) : undefined;
      if (!prf && !ext) continue;
      prefix = f.replace(/-final\.pfm$/, '');
      key = `path pose${m[2]} | ${m[1]}`;
      display = prf ? load(prf) : (readPFM(readFileSync(join(pathRefDir, ext as string))) as unknown as Img);
      refKey = prf ?? `ext:${ext}`;
    }
    if (!display) continue;
    const fin = load(f);
    const den = files.includes(`${prefix}-denoised.pfm`) ? load(`${prefix}-denoised.pfm`) : null;
    const hist = files.includes(`${prefix}-emishist.pfm`) ? load(`${prefix}-emishist.pfm`) : null;
    const rw = den?.width ?? display.width / 2;
    const rh = den?.height ?? display.height / 2;
    const r = refsFor(refKey, display, rw, rh);
    const row: Row = { final: split(fin, r.display, r.regD) };
    if (den) {
      row.render = split(den, r.render, r.regR);
      row.upsampled = split(resample(den, display.width, display.height) as Img, r.display, r.regD);
    }
    if (hist) row.hist = split(hist, r.render, r.regR, new Set([0, 1, 2]));
    const list = rows.get(key) ?? [];
    list.push(row);
    rows.set(key, list);
  }
}

const median = (a: number[]): number => {
  const s = [...a].sort((x, y) => x - y);
  return s.length % 2 ? (s[(s.length - 1) >> 1] as number) : ((s[s.length / 2 - 1] as number) + (s[s.length / 2] as number)) / 2;
};
const stages = ['render', 'hist', 'upsampled', 'final'] as const;
const summary: Record<string, Record<string, Record<string, number>>> = {};
for (const [key, list] of rows) {
  summary[key] = {};
  for (const st of stages) {
    const xs = list.map((r) => r[st]).filter((x): x is Split => !!x);
    if (!xs.length) continue;
    const o: Record<string, number> = { seeds: xs.length };
    for (const k of ['total', ...REGIONS, 'ring0_px', 'ring0_mean'] as const) o[k] = median(xs.map((x) => x[k]));
    summary[key]![st] = o;
  }
}
if (asJson) console.log(JSON.stringify(summary, null, 1));
else {
  const g = (v: number | undefined): string => (v === undefined ? '-' : v === 0 ? '0' : Math.abs(v) >= 100 || Math.abs(v) < 0.01 ? v.toExponential(2) : v.toPrecision(3));
  console.log('| case | arm | stage | seeds | relMSE | lamp | ring ~0 | ring | rest | ring~0 px | ring~0 mean luma |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|');
  for (const key of Object.keys(summary).sort()) {
    const [c, arm] = key.split(' | ');
    for (const st of stages) {
      const o = summary[key]![st];
      if (!o) continue;
      console.log(`| ${c} | ${arm} | ${st} | ${o.seeds} | ${g(o.total)} | ${g(o.lamp)} | ${g(o.ring0)} | ${g(o.ring)} | ${g(o.rest)} | ${o.ring0_px} | ${g(o.ring0_mean)} |`);
    }
  }
}
