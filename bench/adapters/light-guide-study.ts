/**
 * P2.35 guide-table study, analysis half (driver: bench/light-guide-study.sh; also P2.8a item 2, bench/env-compensated-study.sh, with PREFIX=p282e ARMS=importance,compensated). Reads the reports `<PREFIX>-<scene>-{ref-r<k>,alias-mk-s<k>,guide-mk-s<k>,alias-wf-s1,guide-wf-s1}`
 * and prints, per scene: relMSE of the 1024 spp alias and guide-table images against the mean of the alias reference renders (REFSPP spp), the mean-luminance bias per seed
 * and its standard error over seeds, the guide / alias relMSE ratio, and the per-pixel megakernel vs wavefront difference at one seed.
 *   node bench/adapters/light-guide-study.ts [scene,scene,...]      env NREF (default 4), NSEED (default 6), PREFIX, ARMS, TAG
 * The reference's own noise (relMSE(ref1, ref2) / (2 NREF)) is a floor under both numbers; it is printed.
 */
import { readFileSync, existsSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const REPO = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const { compareImages } = await import(`${REPO}/bench/metrics/metrics.ts`);

function readPfm(path: string) {
  const buf = readFileSync(path);
  let pos = 0;
  const line = () => {
    const end = buf.indexOf(0x0a, pos);
    const t = buf.subarray(pos, end).toString('latin1');
    pos = end + 1;
    return t;
  };
  const magic = line();
  const [w, h] = line().trim().split(/\s+/).map(Number) as [number, number];
  const scale = Number(line());
  const channels = magic === 'PF' ? 3 : 1;
  const n = w * h * channels;
  const data = new Float32Array(n);
  const dv = new DataView(buf.buffer, buf.byteOffset + pos, n * 4);
  for (let i = 0; i < n; i++) data[i] = dv.getFloat32(i * 4, scale < 0);
  return { width: w, height: h, channels, data };
}

function load(name: string) {
  const runs = JSON.parse(readFileSync(join(REPO, 'bench/results/reports', name, 'runs.json'), 'utf8')) as { runDir: string }[];
  const dir = join(REPO, runs[0]!.runDir);
  const sub = existsSync(join(dir, '1-run')) ? join(dir, '1-run') : dir;
  const f = readdirSync(sub).find((x) => x.endsWith('.pfm'));
  if (!f) throw new Error(`no pfm in ${sub}`);
  return readPfm(join(sub, f));
}

const TAG = process.env.TAG ?? '';
const PREFIX = process.env.PREFIX ?? 'p235g';
/** The two arms compared: the first is the baseline (also the reference renders' arm), the second the variant. */
const ARMS = (process.env.ARMS ?? 'alias,guide').split(',') as [string, string];
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
const meanLum = (img: ReturnType<typeof readPfm>) => {
  let s = 0;
  const n = img.width * img.height;
  for (let i = 0; i < n; i++) s += 0.2126 * (img.data[i * 3] as number) + 0.7152 * (img.data[i * 3 + 1] as number) + 0.0722 * (img.data[i * 3 + 2] as number);
  return s / n;
};

const scenes = (process.argv[2] ?? 'many-lights-64,many-lights-256,lights-mix-lamps').split(',');
for (const sc of scenes) {
  const r1 = load(`${PREFIX}-${sc}-ref-r1`);
  const r2 = load(`${PREFIX}-${sc}-ref-r2`);
  const NREF = Number(process.env.NREF ?? 4);
  const NSEED = Number(process.env.NSEED ?? 6);
  const refs = Array.from({ length: NREF }, (_, i) => load(`${PREFIX}-${sc}-ref-r${i + 1}`));
  const ref = { ...r1, data: r1.data.map((_, i) => refs.reduce((a, r) => a + (r.data[i] as number), 0) / NREF) };
  const floor = compareImages(r1, r2).relMse;
  const refMean = meanLum(ref);
  console.log(`\n== ${sc}  ref mean lum ${refMean.toFixed(6)}  relMSE(ref1, ref2) = ${floor.toExponential(3)} (two of the ${NREF} reference renders (REFSPP spp); the reference is their mean, so its own relMSE floor is about that / (2 x ${NREF}))`);
  const row: Record<string, { rel: number[]; bias: number[]; mean: number[] }> = {};
  for (const sel of ARMS) {
    const r = { rel: [] as number[], bias: [] as number[], mean: [] as number[] };
    for (let k = 1; k <= NSEED; k++) {
      const img = load(`${PREFIX}-${sc}-${sel}${TAG}-mk-s${k}`);
      const m = compareImages(img, ref);
      r.rel.push(m.relMse);
      const ml = meanLum(img);
      r.mean.push(ml);
      r.bias.push((ml - refMean) / refMean);
    }
    row[sel] = r;
    const mu = mean(r.mean);
    const sd = Math.sqrt(mean(r.mean.map((x) => (x - mu) ** 2)) * (NSEED / (NSEED - 1)));
    console.log(`${sel.padEnd(5)} relMSE@1024 per seed: ${r.rel.map((x) => x.toExponential(2)).join(' ')}  mean ${mean(r.rel).toExponential(3)}`);
    console.log(`      relBias of mean lum per seed: ${r.bias.map((x) => (100 * x).toFixed(3)).join(' ')} %  seed-mean ${(100 * (mu - refMean) / refMean).toFixed(4)} % +- ${(100 * sd / Math.sqrt(NSEED) / refMean).toFixed(4)} % (SE)`);
  }
  console.log(`${ARMS[1]} / ${ARMS[0]} relMSE ratio (mean over seeds): ${(mean(row[ARMS[1]]!.rel) / mean(row[ARMS[0]]!.rel)).toFixed(3)}  (1 = same noise; < 1 = the second arm is better)`);
  const sameSeed = [] as number[];
  for (const sel of ARMS) {
    const mk = load(`${PREFIX}-${sc}-${sel}-mk-s1`);
    const wf = load(`${PREFIX}-${sc}-${sel}-wf-s1`);
    let worst = 0;
    let worstRel = 0;
    let bad = 0;
    const n = mk.width * mk.height;
    for (let i = 0; i < n; i++) {
      let dmax = 0;
      let vmax = 0;
      for (let c = 0; c < 3; c++) {
        const a = mk.data[i * 3 + c] as number;
        const b = wf.data[i * 3 + c] as number;
        dmax = Math.max(dmax, Math.abs(a - b));
        vmax = Math.max(vmax, Math.abs(a), Math.abs(b));
      }
      const rel = dmax / Math.max(vmax, 1e-6);
      worst = Math.max(worst, dmax);
      worstRel = Math.max(worstRel, rel);
      if (rel > 1e-4) bad++;
    }
    console.log(`megakernel vs wavefront, ${sel}, same seed: max abs diff ${worst.toExponential(2)}, max pixel-relative diff ${worstRel.toExponential(2)}, pixels > 1e-4: ${bad} of ${n}`);
    sameSeed.push(worstRel);
  }
}
