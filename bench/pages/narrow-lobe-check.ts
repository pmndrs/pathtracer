/**
 * narrow-lobe-check (P2.6): an f32 check of the narrowest rough lobe (roughness 0.04 / 0.05 / 0.1) INSIDE the integrator, at grazing view angles, where
 * the `D G F / (4 cos_o cos_i)` terms of the single-scattering GGX lobe are largest. Correctness only, no timing.
 *
 * A conductor sphere (radius 1) under a uniform unit sky with ONE scattering vertex (maxDepth 1): each pixel is the directional albedo of the lobe at
 * its view angle, E(mu_o) = integral f cos dwi. The white conductor (eta 1, k 1000, F ~ 1) makes E purely geometric and bounded by 1, so any pixel above 1
 * (plus noise) is a firefly; the gold one checks that the colour channels are fine too. The expectation is the TS twin's brute-force albedo
 * (`bruteForceAlbedo`: polar coordinates around the mirror direction, resolves the narrow lobe), tabulated over mu_o and interpolated.
 *
 * Per case: non-finite pixels, fireflies (pixel > 1.02 for white, or > expected x 1.5 + 0.05), dark outliers, the worst per-bin relative bias, and the worst
 * pixel. Bins in mu_o: (0.02, 0.05], (0.05, 0.1], (0.1, 0.2], (0.2, 0.4], (0.4, 0.7], (0.7, 1]; the sphere is tessellated finely (256 x 128) and the bins
 * keep away from the silhouette (mu_o < 0.02), where pixel coverage mixes the sky in.
 *
 * Args: spp=256  size=256  tol=0.03 (bin relative bias, mu_o > 0.05)  gtol=0.08 (grazing bin 0.02..0.05)  cases=white-r0.04,white-r0.05,white-r0.1,gold-r0.05
 */
import { ptConductor } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { bruteForceAlbedo } from '../../packages/pathtracer/src/bsdf/bsdf.testutil.ts';

const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};
let adapterSummary: AdapterSummary | null = null;

interface Case { name: string; eta: [number, number, number]; k: [number, number, number]; roughness: number }
const WHITE_ETA: [number, number, number] = [1, 1, 1];
const WHITE_K: [number, number, number] = [1000, 1000, 1000];
const GOLD_ETA: [number, number, number] = [0.143, 0.375, 1.442];
const GOLD_K: [number, number, number] = [3.983, 2.386, 1.603];
const CASES: Case[] = [
  { name: 'white-r0.04', eta: WHITE_ETA, k: WHITE_K, roughness: 0.04 },
  { name: 'white-r0.05', eta: WHITE_ETA, k: WHITE_K, roughness: 0.05 },
  { name: 'white-r0.1', eta: WHITE_ETA, k: WHITE_K, roughness: 0.1 },
  { name: 'gold-r0.05', eta: GOLD_ETA, k: GOLD_K, roughness: 0.05 },
];

function sphereScene(c: Case, size: number): SceneDesc {
  return {
    version: 1,
    name: `narrow-lobe-${c.name}`,
    purpose: 'Narrow-lobe conductor sphere under a unit sky: pixel = directional albedo at the view angle (P2.6).',
    tier: 1,
    camera: { type: 'perspective', position: [0, 0, 4], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
    film: { width: size, height: size, filter: 'box' },
    integrator: { maxDepth: 1 },
    materials: { m: { type: 'conductor', eta: c.eta, k: c.k, roughness: c.roughness } },
    meshes: [{ name: 'ball', geometry: { type: 'sphere', radius: 1, segments: 256, rings: 128 }, material: 'm' }],
    environment: { type: 'uniform', radiance: [1, 1, 1] },
  };
}

/** mu_o = n . v of the analytic unit sphere seen from (0, 0, 4), yFov 30, at pixel centre (px, py); NaN for a miss. */
function pixelMu(px: number, py: number, size: number): number {
  const t = Math.tan((15 * Math.PI) / 180);
  const x = ((px + 0.5) / size) * 2 - 1;
  const y = 1 - ((py + 0.5) / size) * 2;
  let dx = x * t;
  let dy = y * t;
  let dz = -1;
  const l = Math.hypot(dx, dy, dz);
  dx /= l; dy /= l; dz /= l;
  const b = 4 * dz;
  const disc = b * b - 15;
  if (disc < 0) return NaN;
  const s = -b - Math.sqrt(disc);
  const nx = s * dx;
  const ny = s * dy;
  const nz = 4 + s * dz;
  return -(nx * dx + ny * dy + nz * dz);
}

/** E(mu) per channel on a grid uniform in sqrt(mu) (the albedo changes fastest at grazing), the TS twin's brute-force integral. */
function albedoTable(c: Case, n = 96): { mu: number[]; rgb: [number, number, number][] } {
  const p = ptConductor(c.eta, c.k, c.roughness);
  const mu: number[] = [];
  const rgb: [number, number, number][] = [];
  for (let i = 0; i < n; i++) {
    const m = Math.max(0.004, (0.004 ** 0.5 + ((1 - 0.004 ** 0.5) * i) / (n - 1)) ** 2);
    const s = Math.sqrt(1 - m * m);
    mu.push(m);
    rgb.push(bruteForceAlbedo(p, [s, 0, m], {}, 360, 240).refl);
  }
  return { mu, rgb };
}

function lookup(t: { mu: number[]; rgb: [number, number, number][] }, m: number): [number, number, number] {
  const n = t.mu.length;
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if ((t.mu[mid] as number) <= m) lo = mid;
    else hi = mid;
  }
  const f = Math.min(1, Math.max(0, (m - (t.mu[lo] as number)) / ((t.mu[hi] as number) - (t.mu[lo] as number))));
  const a = t.rgb[lo] as [number, number, number];
  const b = t.rgb[hi] as [number, number, number];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

const EDGES = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0001];

async function checkCase(c: Case, spp: number, size: number, tol: number, gtol: number): Promise<void> {
  const adapter = new PtMegakernelAdapter({});
  await adapter.load(sphereScene(c, size));
  const result = await adapter.render({ spp });
  const data = result.image.data;
  const table = albedoTable(c);
  const white = c.name.startsWith('white');
  const bins = EDGES.length - 1;
  const sum = Array.from({ length: bins }, () => [0, 0, 0, 0, 0, 0] as number[]); // got rgb, want rgb
  const cnt = new Array<number>(bins).fill(0);
  let nonFinite = 0;
  let fireflies = 0;
  let dark = 0;
  let worst = 0;
  let worstAt = '';
  let hits = 0;
  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      const mu = pixelMu(px, py, size);
      const i = (py * size + px) * 4;
      const v = [data[i] as number, data[i + 1] as number, data[i + 2] as number];
      if (v.some((x) => !Number.isFinite(x))) {
        if (Number.isFinite(mu)) nonFinite++;
        continue;
      }
      if (!(mu > 0.02)) continue;
      hits++;
      const want = lookup(table, mu);
      const mx = Math.max(v[0] as number, v[1] as number, v[2] as number);
      if (mx > worst) { worst = mx; worstAt = `px ${px},${py} mu ${mu.toFixed(4)}`; }
      for (let k = 0; k < 3; k++) {
        const g = v[k] as number;
        const w = want[k] as number;
        if (g > (white ? 1.02 : w * 1.5 + 0.05) && g > w * 1.5 + 0.05) fireflies++;
        else if (g < w * 0.5 - 0.05) dark++;
      }
      let b = 0;
      while (b < bins - 1 && mu > (EDGES[b + 1] as number)) b++;
      const s = sum[b] as number[];
      for (let k = 0; k < 3; k++) { s[k] = (s[k] as number) + (v[k] as number); s[3 + k] = (s[3 + k] as number) + (want[k] as number); }
      cnt[b] = (cnt[b] as number) + 1;
    }
  }
  metrics[`${c.name}_pixels`] = hits;
  metrics[`${c.name}_non_finite`] = nonFinite;
  metrics[`${c.name}_fireflies`] = fireflies;
  metrics[`${c.name}_dark_outliers`] = dark;
  metrics[`${c.name}_max_pixel`] = worst;
  let bad = 0;
  for (let b = 0; b < bins; b++) {
    if ((cnt[b] as number) < 8) continue;
    const s = sum[b] as number[];
    let rel = 0;
    for (let k = 0; k < 3; k++) rel = Math.max(rel, Math.abs((s[k] as number) - (s[3 + k] as number)) / Math.max(s[3 + k] as number, 1e-6));
    metrics[`${c.name}_bin${b}_mu${EDGES[b]}_rel_bias`] = rel;
    metrics[`${c.name}_bin${b}_mean_got`] = (s[0] as number) / (cnt[b] as number);
    metrics[`${c.name}_bin${b}_mean_want`] = (s[3] as number) / (cnt[b] as number);
    const limit = b === 0 ? gtol : tol;
    if (rel > limit) { bad++; note(`${c.name} mu_o bin ${EDGES[b]}..${EDGES[b + 1]}: relative bias ${rel.toFixed(4)} > ${limit} (${cnt[b]} px)`); }
  }
  if (nonFinite > 0) { bad++; note(`${c.name}: ${nonFinite} non-finite pixels`); }
  if (fireflies > 0) { bad++; note(`${c.name}: ${fireflies} firefly channels (worst pixel ${worst.toFixed(3)} at ${worstAt})`); }
  metrics[`${c.name}_mismatch`] = bad > 0 ? 1 : 0;
  adapter.dispose();
}

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 256);
  const size = numberArg(args, 'size', 256);
  const tol = numberArg(args, 'tol', 0.03);
  const gtol = numberArg(args, 'gtol', 0.08);
  const only = typeof args['cases'] === 'string' ? (args['cases'] as string).split(',') : null;
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  for (const c of CASES) if (!only || only.includes(c.name)) await checkCase(c, spp, size, tol, gtol);
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((s, [, v]) => s + v, 0);
  reportResult({ scene: 'narrow-lobe-check', renderer: 'ours', config: { spp, size }, valid: total === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } }, { adapter: adapterSummary, deviceErrors: [] });
  if (total > 0) throw new Error(`narrow-lobe-check: ${total} mismatching cases. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
