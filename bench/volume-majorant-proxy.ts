// #13 counters-based proxy for `volumes.majorant: 'auto'`: no GPU, no timing.
//   node bench/volume-majorant-proxy.ts [--rays 4000] [--json out.json]
// For a grid medium and random rays through its box it counts, with the TS twins `brickMajorants` + `ddaSegments`:
//   N_g  tentative collisions of delta tracking against the GLOBAL majorant  = densityMax * sigmaT * L          (expected, closed form)
//   N_b  the same against the BRICK majorants                                 = sum over DDA cells of cellMax * sigmaT * length
//   S    DDA steps (cells crossed) per ray.
// Brick walk wins when (N_g - N_b) lookups saved outweigh S cell steps: break-even step cost c* = (N_g - N_b) / S, in units of one density lookup. The measured quiet-pass ratios
// (brick / global time: cloud256 0.78, vdb-smoke 0.87, grid-cloud 1.17) fix what a step really costs: `c_fit` solves (N_b + c S) / N_g = ratio per scene, and the sweep rows
// then predict the time ratio at each size with the median fitted c (a model, not a measurement: the timing sweep is the QUIET-PASS row "majorant auto").
// c*_est is the closed form the `majorantAuto: { by: 'cost' }` criterion uses at setup (ptBrickSavingPerStep, no rays): (1 - rho) kappa 8 / 1.5.
import { readFileSync } from 'node:fs';
import { writeFileSync } from 'node:fs';
import { brickDims, brickMajorants, ddaSegments, ptBrickSavingPerStep, BRICK } from '@pmndrs/pathtracer';
import { getScene } from './scenes/index.ts';
import { cloudDensity } from './scenes/volumes/index.ts';

type V3 = [number, number, number];
interface GridCase { name: string; res: V3; density: Float32Array; size: V3 /* world extent of the box */; sigmaT: number /* peak extinction per world unit */ }

const args = process.argv.slice(2);
const argOf = (k: string, d: string): string => { const i = args.indexOf(k); return i >= 0 ? (args[i + 1] as string) : d; };
const RAYS = Number(argOf('--rays', '4000'));

function fromScene(name: string): GridCase | null {
  const scene = getScene(name);
  const med = Object.entries(scene.media ?? {}).find(([, m]) => m.type === 'grid');
  if (!med) return null;
  const [key, m] = med as [string, Extract<NonNullable<typeof scene.media>[string], { type: 'grid' }>];
  let density: Float32Array;
  if (m.densityFile) {
    let buf: Buffer;
    try { buf = readFileSync(new URL(`./assets/${m.densityFile}`, import.meta.url)); } catch { return null; }
    density = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  } else density = m.density as Float32Array;
  const mesh = scene.meshes.find((x) => x.medium?.interior === key);
  const k = mesh?.transform ? Math.hypot(mesh.transform[0]!, mesh.transform[1]!, mesh.transform[2]!) : 1;
  const sigmaT = Math.max(...[0, 1, 2].map((i) => (m.sigmaA[i] as number) + (m.sigmaS[i] as number))) * (m.scale ?? 1);
  // sigma is per world unit, the box is scaled by the mesh transform
  return { name, res: [...m.resolution] as V3, density, size: [0, 1, 2].map((a) => (m.bounds[1][a]! - m.bounds[0][a]!) * k) as V3, sigmaT };
}

/** xorshift32 in [0, 1) */
function rng(seed: number): () => number { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }

function measure(c: GridCase): { rays: number; Ng: number; Nb: number; S: number; collisionRatio: number; bricks: number; emptyFrac: number; breakEven: number; est: number; Lvox: number } {
  const dims = brickDims(c.res);
  const mj = brickMajorants(c.res, c.density);
  const dmax = c.density.reduce((a, b) => Math.max(a, b), 0);
  const w2i = [0, 1, 2].flatMap((a) => [0, 1, 2, 3].map((k) => (k === a ? c.res[a]! / c.size[a]! : k === 3 ? c.res[a]! / 2 - 0.5 : 0)));
  const est = ptBrickSavingPerStep({ resolution: c.res, worldToIndex: w2i, densityMax: dmax }, [c.sigmaT, c.sigmaT, c.sigmaT], mj.values);
  const vox = [0, 1, 2].map((a) => c.size[a]! / c.res[a]!) as V3;
  const rand = rng(12345);
  let Ng = 0, Nb = 0, S = 0, hit = 0, Lsum = 0, empty = 0;
  const half = c.size.map((s) => s / 2);
  for (let r = 0; r < RAYS; r++) {
    // a uniform direction, a point uniform in the box, the ray through it
    const z = 2 * rand() - 1, ph = 2 * Math.PI * rand(), s = Math.sqrt(1 - z * z);
    const d: V3 = [s * Math.cos(ph), s * Math.sin(ph), z];
    const p: V3 = [(rand() - 0.5) * c.size[0], (rand() - 0.5) * c.size[1], (rand() - 0.5) * c.size[2]];
    // box slab test in world space
    let t0 = -Infinity, t1 = Infinity;
    for (let a = 0; a < 3; a++) {
      if (Math.abs(d[a]!) < 1e-12) continue;
      const u = (-half[a]! - p[a]!) / d[a]!, v = (half[a]! - p[a]!) / d[a]!;
      t0 = Math.max(t0, Math.min(u, v)); t1 = Math.min(t1, Math.max(u, v));
    }
    if (!(t1 > t0)) continue;
    // index space: i = (x + half) / vox - 0.5, so the box is [-0.5, n - 0.5]; the ray enters at t0
    const a0 = [0, 1, 2].map((a) => (p[a]! + d[a]! * t0 + half[a]!) / vox[a]! - 0.5) as V3;
    const b0 = [0, 1, 2].map((a) => d[a]! / vox[a]!) as V3;
    const L = t1 - t0;
    const segs = ddaSegments(dims, a0, b0, L);
    if (!segs.length) continue;
    hit++; Lsum += L;
    let Lcov = 0, nb = 0;
    for (const sg of segs) {
      const len = sg.t1 - sg.t0;
      const cellMax = mj.values[sg.cell[0] + dims[0] * (sg.cell[1] + dims[1] * sg.cell[2])]!;
      nb += cellMax * c.sigmaT * len; Lcov += len;
      if (cellMax === 0) empty += len;
    }
    Ng += dmax * c.sigmaT * Lcov; Nb += nb; S += segs.length;
  }
  const n = Math.max(1, hit);
  return { rays: hit, Ng: Ng / n, Nb: Nb / n, S: S / n, collisionRatio: Nb / Ng, bricks: dims[0] * dims[1] * dims[2], emptyFrac: empty / Lsum, breakEven: (Ng - Nb) / Math.max(S, 1), est, Lvox: Lsum / n / ((vox[0] + vox[1] + vox[2]) / 3) };
}

const cases: GridCase[] = [];
// the same procedural cloud (1 m box, peak sigma_t 8.4 /m, the vol-grid-cloud medium) at five sizes
for (const n of [32, 48, 64, 96, 128, 192, 256]) cases.push({ name: `cloud-${n}^3`, res: [n, n, n], density: cloudDensity(n), size: [1, 1, 1], sigmaT: 8.4 });
for (const name of ['vol-cl-cloud256', 'vol-vdb-smoke', 'vol-vdb-bunny-cloud', 'vol-vdb-wdas-cloud']) {
  const c = fromScene(name);
  if (c) cases.push(c); else console.log(`(skipped ${name}: density file missing, run node bench/assets/fetch.ts / the scene generators)`);
}

// time ratios measured in the 2026-11-24 quiet pass (REPORT.md V1; brick / global, megakernel, paired ABBA)
const measured: Record<string, number> = { 'vol-cl-cloud256': 0.78, 'vol-vdb-smoke': 0.87, 'cloud-48^3': 1.17 };
const rows = cases.map((c) => ({ c, m: measure(c) }));
const fit: number[] = [];
for (const { c, m } of rows) {
  const r = measured[c.name];
  if (r !== undefined) fit.push((r * m.Ng - m.Nb) / m.S); // N_b + cS = r N_g
}
const cFit = [...fit].sort((a, b) => a - b)[Math.floor(fit.length / 2)] ?? NaN;

const pad = (s: string | number, w: number): string => String(s).padStart(w);
console.log(`rays per grid: ${RAYS} (hit counts below); brick = ${BRICK}^3 voxels`);
console.log(['grid', 'voxels', 'bricks', 'rays', 'N_g', 'N_b', 'Nb/Ng', 'S', 'empty%', 'c*=(Ng-Nb)/S', 'c*_est', 'c_fit', 'pred b/g'].map((h, i) => (i ? pad(h, 13) : h.padEnd(22))).join(''));
const out: unknown[] = [];
for (const { c, m } of rows) {
  const r = measured[c.name];
  const cf = r !== undefined ? (r * m.Ng - m.Nb) / m.S : NaN;
  const pred = (m.Nb + cFit * m.S) / m.Ng;
  console.log(c.name.padEnd(22) + [c.res.join('x'), m.bricks, m.rays, m.Ng.toFixed(2), m.Nb.toFixed(2), m.collisionRatio.toFixed(3), m.S.toFixed(1), (100 * m.emptyFrac).toFixed(1), m.breakEven.toFixed(2), m.est.toFixed(2), Number.isNaN(cf) ? '-' : cf.toFixed(2), pred.toFixed(2)].map((v) => pad(v, 13)).join(''));
  out.push({ grid: c.name, resolution: c.res, ...m, cFit: Number.isNaN(cf) ? null : cf, predictedBrickOverGlobal: pred });
}
console.log(`\nmedian fitted step cost c = ${cFit.toFixed(2)} lookups per DDA step (from ${fit.length} measured ratios); 'pred b/g' = (N_b + c S) / N_g with it. Brick wins where pred < 1.`);
const j = argOf('--json', '');
if (j) writeFileSync(j, JSON.stringify({ rays: RAYS, cFit, rows: out }, null, 1));
