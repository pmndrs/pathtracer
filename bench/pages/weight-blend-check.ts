/**
 * weight-blend-check (V610): `PtMaterialOptions.weightBlend: 'stochastic'` against OpenPBR's LINEAR mix of layers. Correctness only, no timing.
 *
 * A fractional `coatWeight` / `transmissionWeight` used to be cut at 0.5 (the 'threshold' blend: 0.3 read as no coat, 0.7 as a full one). The stochastic blend takes
 * the layer with probability = weight at each shading point, so the expectation is `(1 - w) A(0) + w A(1)`.
 *
 *  1. coat: a sphere under a unit sky, one scattering vertex (as `lobe-oracle`): pixel = directional albedo at the view angle. For each coat case (a diffuse base
 *     and a metal), the image of weight w in {0.25, 0.5, 0.75} (stochastic) against `(1 - w) image(0) + w image(1)` per mu_o bin (the two end images are exact: weights 0 and 1
 *     pick deterministically). The threshold blend's own deviation is reported next to it (`*_threshold_max_abs`), it is the bug.
 *  2. transmission: the thin-walled sheet of `openpbr-thin-sheet` (unit-ish emitter behind, black sky). Weight 0 is an opaque Lambert base that reflects black sky (pixel 0),
 *     weight 1 the thin dielectric (T' = (1 - R) / (1 + R) of the emitter): pixel(w) = w T' L, closed form.
 *  3. schedulers: megakernel against wavefront per pixel, same seed, at w = 0.5 for the coat sphere and the sheet (the wavefront's shade kernel draws the same pair per vertex).
 *
 * Args: spp=256  bins=24  tol=0.006 (absolute, coat albedo per bin)  ttol=0.004 (absolute, sheet mean)  wf=1  wtol=5e-4 (megakernel vs wavefront, max |a - b| / (max + 0.02))
 */
import type { OpenPbrParams, SceneDesc } from '../scenes/schema.ts';
import { compose, rotationX, translation } from '../scenes/geometry.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};
let adapterSummary: AdapterSummary | null = null;

const WEIGHTS = [0.25, 0.5, 0.75] as const;
const R = ((1.5 - 1) / (1.5 + 1)) ** 2;
const T_THIN = (1 - R) / (1 + R);
const LB = [1, 0.5, 0.25] as const;

/** A sphere (radius 1) 4 m from the camera under a unit sky; yFov 30 degrees fills the frame with the sphere (`lobe-oracle`'s). */
function sphereScene(name: string, material: OpenPbrParams, size = 96): SceneDesc {
  return {
    version: 1,
    name,
    purpose: 'Weight blend sphere: pixel = directional albedo at the view angle.',
    tier: 1,
    camera: { type: 'perspective', position: [0, 0, 4], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
    film: { width: size, height: size, filter: 'box' },
    integrator: { maxDepth: 1 },
    materials: { m: { type: 'openpbr' as const, ...material } },
    meshes: [{ name: 'ball', geometry: { type: 'sphere', radius: 1, segments: 128, rings: 64 }, material: 'm' }],
    environment: { type: 'uniform', radiance: [1, 1, 1] },
  };
}

/** `openpbr-thin-sheet` with the sheet's transmission weight `w` (an opaque Lambert base underneath). */
function sheetScene(name: string, w: number): SceneDesc {
  const facing = (z: number) => compose(translation(0, 0, z), rotationX(Math.PI / 2));
  return {
    version: 1,
    name,
    purpose: 'Thin-walled sheet of fractional transmission weight over an emitter at normal incidence: pixel = w T\' L.',
    tier: 1,
    camera: { type: 'perspective', position: [0, 0, 5], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 1 },
    film: { width: 16, height: 16, filter: 'box' },
    integrator: { maxDepth: 8 },
    materials: { sheet: { type: 'openpbr', baseColor: [1, 1, 1], transmissionWeight: w, geometryThinWalled: true, specularRoughness: 0, specularIor: 1.5 }, back: { type: 'black' } },
    meshes: [
      { name: 'sheet', geometry: { type: 'quad', size: [4, 4] }, material: 'sheet', transform: facing(0) },
      { name: 'emitter', geometry: { type: 'quad', size: [8, 8] }, material: 'back', transform: facing(-1), emission: LB },
    ],
  };
}

/** Per pixel mu_o = n . v of the analytic unit sphere seen from (0, 0, 4) with yFov 30; NaN for a miss. */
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

/** Mean pixel per mu_o bin (uniform in mu from 0.05 to 1), skipping silhouette pixels. */
function binImage(data: Float32Array, size: number, bins: number): { mu: number[]; rgb: [number, number, number][]; count: number[] } {
  const sum: [number, number, number][] = Array.from({ length: bins }, () => [0, 0, 0]);
  const muSum = new Array<number>(bins).fill(0);
  const count = new Array<number>(bins).fill(0);
  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      const mu = pixelMu(px, py, size);
      if (!(mu > 0.05)) continue;
      const corners = [pixelMu(px - 0.5, py, size), pixelMu(px + 0.5, py, size), pixelMu(px, py - 0.5, size), pixelMu(px, py + 0.5, size)];
      if (corners.some((c) => !(c > 0.03))) continue;
      const b = Math.min(bins - 1, Math.floor(((mu - 0.05) / 0.95) * bins));
      const i = (py * size + px) * 4;
      sum[b]![0] += data[i] as number; sum[b]![1] += data[i + 1] as number; sum[b]![2] += data[i + 2] as number;
      muSum[b]! += mu;
      count[b]!++;
    }
  }
  return { mu: muSum.map((m, i) => m / Math.max(1, count[i] as number)), rgb: sum.map((s, i) => s.map((v) => v / Math.max(1, count[i] as number)) as [number, number, number]), count };
}

type Settings = ConstructorParameters<typeof PtMegakernelAdapter>[0];

async function renderScene(settings: Settings, scene: SceneDesc, spp: number): Promise<Float32Array> {
  const adapter = new PtMegakernelAdapter(settings);
  try {
    await adapter.load(scene);
    const result = await adapter.render({ spp });
    return new Float32Array(result.image.data);
  } finally {
    adapter.dispose();
  }
}

interface CoatCase { name: string; material: (w: number) => OpenPbrParams }

const COAT_CASES: CoatCase[] = [
  { name: 'diffuse', material: (w) => ({ baseColor: [0.6, 0.45, 0.3], specularWeight: 0, specularRoughness: 0.4, coatWeight: w, coatRoughness: 0.15, coatIor: 1.5 }) },
  { name: 'metal', material: (w) => ({ baseColor: [0.9, 0.6, 0.25], baseMetalness: 1, specularRoughness: 0.35, coatWeight: w, coatRoughness: 0.1, coatIor: 1.5 }) },
];

async function checkCoat(spp: number, bins: number, tol: number): Promise<void> {
  const size = 96;
  for (const c of COAT_CASES) {
    const stoch: Settings = { layering: 'albedo', weightBlend: 'stochastic' };
    const thr: Settings = { layering: 'albedo' };
    const img0 = binImage(await renderScene(stoch, sphereScene(`wb-coat-${c.name}-0`, c.material(0), size), spp), size, bins);
    const img1 = binImage(await renderScene(stoch, sphereScene(`wb-coat-${c.name}-1`, c.material(1), size), spp), size, bins);
    let gap = 0; // how far the two ends are apart: the blend is meaningless if they coincide
    for (let b = 0; b < bins; b++) if ((img0.count[b] as number) >= 15 && (img0.mu[b] as number) >= 0.2) for (let k = 0; k < 3; k++) gap = Math.max(gap, Math.abs(((img1.rgb[b] as number[])[k] as number) - ((img0.rgb[b] as number[])[k] as number)));
    metrics[`coat_${c.name}_end_gap`] = gap;
    if (!(gap > 0.05)) note(`coat ${c.name}: weight 0 and 1 images differ by only ${gap.toFixed(4)}: the blend test cannot tell anything`);
    for (const w of WEIGHTS) {
      const scene = sphereScene(`wb-coat-${c.name}-${w}`, c.material(w), size);
      const got = binImage(await renderScene(stoch, scene, spp), size, bins);
      const old = binImage(await renderScene(thr, scene, spp), size, bins);
      let worst = 0;
      let worstOld = 0;
      let sum = 0;
      let n = 0;
      for (let b = 0; b < bins; b++) {
        if ((got.count[b] as number) < 15 || (got.mu[b] as number) < 0.2) continue;
        for (let k = 0; k < 3; k++) {
          const a0 = (img0.rgb[b] as number[])[k] as number;
          const a1 = (img1.rgb[b] as number[])[k] as number;
          const want = (1 - w) * a0 + w * a1;
          const d = ((got.rgb[b] as number[])[k] as number) - want;
          worst = Math.max(worst, Math.abs(d));
          worstOld = Math.max(worstOld, Math.abs((((old.rgb[b] as number[])[k] as number) - want)));
          sum += d;
          n++;
        }
      }
      metrics[`coat_${c.name}_w${w}_max_abs`] = worst;
      metrics[`coat_${c.name}_w${w}_mean_signed`] = sum / Math.max(1, n);
      metrics[`coat_${c.name}_w${w}_threshold_max_abs`] = worstOld;
      const bad = worst > tol;
      metrics[`coat_${c.name}_w${w}_mismatch`] = bad ? 1 : 0;
      if (bad) note(`coat ${c.name} w=${w}: max abs deviation from the linear blend ${worst.toFixed(4)} > ${tol}`);
    }
  }
}

async function checkSheet(spp: number, tol: number): Promise<void> {
  const stoch: Settings = { layering: 'albedo', weightBlend: 'stochastic' };
  const thr: Settings = { layering: 'albedo' };
  const mean = (d: Float32Array): number[] => {
    const m = [0, 0, 0];
    const n = d.length / 4;
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) m[k]! += d[i * 4 + k] as number;
    return m.map((v) => v / n);
  };
  for (const w of [0, 0.25, 0.5, 0.75, 1]) {
    const scene = sheetScene(`wb-sheet-${w}`, w);
    const got = mean(await renderScene(stoch, scene, spp));
    const old = mean(await renderScene(thr, scene, spp));
    let worst = 0;
    let worstOld = 0;
    for (let k = 0; k < 3; k++) {
      const want = w * T_THIN * (LB[k] as number);
      worst = Math.max(worst, Math.abs((got[k] as number) - want));
      worstOld = Math.max(worstOld, Math.abs((old[k] as number) - want));
    }
    metrics[`sheet_w${w}_r`] = got[0] as number;
    metrics[`sheet_w${w}_want_r`] = w * T_THIN * LB[0];
    metrics[`sheet_w${w}_max_abs`] = worst;
    metrics[`sheet_w${w}_threshold_max_abs`] = worstOld;
    metrics[`sheet_w${w}_threshold_r`] = old[0] as number;
    const bad = worst > tol;
    metrics[`sheet_w${w}_mismatch`] = bad ? 1 : 0;
    if (bad) note(`sheet w=${w}: mean ${got.map((v) => v.toFixed(4)).join(', ')} vs w T' L = ${LB.map((l) => (w * T_THIN * l).toFixed(4)).join(', ')} (max abs ${worst.toFixed(4)} > ${tol})`);
  }
}

async function checkSchedulers(spp: number, wtol: number): Promise<void> {
  const cases: [string, SceneDesc][] = [
    ['coat-diffuse', sphereScene('wb-sched-coat', COAT_CASES[0]!.material(0.5), 64)],
    ['coat-metal', sphereScene('wb-sched-coat-metal', COAT_CASES[1]!.material(0.5), 64)],
    ['sheet', sheetScene('wb-sched-sheet', 0.5)],
  ];
  for (const [name, scene] of cases) {
    const a = await renderScene({ layering: 'albedo', weightBlend: 'stochastic' }, scene, spp);
    const b = await renderScene({ layering: 'albedo', weightBlend: 'stochastic', scheduler: 'wavefront' }, scene, spp);
    let worst = 0;
    let worstMean = 0;
    for (let i = 0; i < a.length; i++) {
      if (i % 4 === 3) continue;
      const x = a[i] as number;
      const y = b[i] as number;
      worst = Math.max(worst, Math.abs(x - y) / (Math.max(Math.abs(x), Math.abs(y)) + 0.02));
      worstMean += Math.abs(x - y);
    }
    metrics[`sched_${name}_max_rel`] = worst;
    metrics[`sched_${name}_mean_abs`] = worstMean / (a.length * 0.75);
    const bad = worst > wtol;
    metrics[`sched_${name}_mismatch`] = bad ? 1 : 0;
    if (bad) note(`schedulers ${name}: megakernel and wavefront differ per pixel by up to ${worst.toExponential(2)} > ${wtol}`);
  }
}

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 256);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  if (numberArg(args, 'coat', 1)) await checkCoat(spp, numberArg(args, 'bins', 24), numberArg(args, 'tol', 0.006));
  if (numberArg(args, 'sheet', 1)) await checkSheet(Math.max(spp, 512), numberArg(args, 'ttol', 0.004));
  if (numberArg(args, 'wf', 1)) await checkSchedulers(Math.min(spp, 64), numberArg(args, 'wtol', 5e-4));
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult({ scene: 'weight-blend-check', renderer: 'ours', config: { spp }, valid: total === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } }, { adapter: adapterSummary, deviceErrors: [] });
  if (total > 0) throw new Error(`weight-blend-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
