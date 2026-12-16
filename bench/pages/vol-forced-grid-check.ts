/**
 * vol-forced-grid-check (V4.4, `integrator.volumes.forcedGrid`): unbiasedness and noise of the forced / equiangular estimate on GRID media, megakernel, in ONE page.
 * Each case = scene + estimator; K seeds x spp each. Per case: image mean (mean of the K seed means) with its standard error over the seeds, and the per-pixel variance of a single
 * seed's image (mean over pixels, optionally outside a mask of pixels brighter than `maskX` x the median: the lamp and its silhouette). Pairs (A, B): mean difference in SEs, and
 * chi = mean over pixels of (mean_A - mean_B)^2 / (se_A^2 + se_B^2) (about 1 when the images agree; heavy tails read below 1).
 * Args: cases=<scene>:<est>,...  (est: plain | vspg | default | forced | equi | forced-g | equi-g | equi-gd | equi-gd16; `default` = no media setting at all (D38, D44, D45: homogeneous forced + equiangular, grid roulette + the cost-rule majorant); `plain` = no estimator setting and, for a grid, the pre-D44 explicit global majorant without roulette; `cap128|256|512|1024|4096|16000` = default estimators + that `maxVolumeDepth`, `cap0` = none)  seeds=8  spp=128  pairs=0-1,2-3  maskX=20  indep=1 (0: every case uses the same seeds)
 * V7.6 density filters (est: nvdb-brick | nvdb-nodemax | nvdb-global | atlas-brick | atlas-global | atlas16-brick (#70) | brick-nr | global-tr | auto | auto-cost | auto-tr (#13 / #14) | stoch | brick | brick-stoch | r16 | r16-stoch | r16-hw | brick16 | brick16-stoch | brick16-hw): the cases are rendered INTERLEAVED, one seed of
 * every case per round with the order reversed every round (A B, B A, ...), so a pair's time ratio (`_time_ratio` = B / A, median of the per-round ratios, with min / max) is
 * paired. The time is the GPU work of one seed's render (submit to `onSubmittedWorkDone`; the read-back is outside it). Best effort unless the machine is quiet.
 * Seeds are HASHED before `setSeed` (`hashseeds=0`: the raw 1000 + 1000 case + s of before V7.6): `ptPixelSeed` is hash(x ^ hash(y ^ seed)), so two seeds whose XOR is below the
 * image height give the SAME per-pixel streams on permuted rows, their images are correlated and the standard error over such seeds is too small (a case against itself read z -5.5).
 * `refs=<scene>:<url>,...` (D38): a reference PFM per scene (e.g. `vol-cornell-fog:/bench/references/vol-cornell-fog/pbrt-v4-cpu-4096spp.pfm`). Each case of that scene then reports `_ref_relbias` = (mean - ref mean) / ref mean over the image
 * (with `_ref_relbias_se` from the seeds; the reference's own noise is not in it), `_ref_relmse` = mean over seeds of the single-seed relMSE (eps 1e-2, as bench/metrics) and `_ref_relmse_mean` (the K-seed mean image's relMSE).
 * A case listed twice gets its own seeds and tags `..__<index>`: pair it with the first as a control (|z| ~ 1).
 */
import type { PtMegakernel } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { cloudDensity } from '../scenes/volumes/index.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { readPFM } from '../metrics/pfm.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
const metrics: Record<string, number> = {};
const problems: string[] = [];

async function render(device: GPUDevice, kernel: PtMegakernel, spp: number, seed: number): Promise<{ data: Float32Array; ms: number }> {
  kernel.setSeed(seed);
  const t0 = performance.now();
  const reset = device.createCommandEncoder();
  kernel.reset(reset);
  device.queue.submit([reset.finish()]);
  for (let done = 0; done < spp; done += 8) {
    const e = device.createCommandEncoder();
    kernel.encode(e, Math.min(8, spp - done));
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
  }
  const ms = performance.now() - t0;
  return { data: (await kernel.readImage()).data, ms };
}

/**
 * #13 size sweep: `vol-grid-cloud@N` is the `vol-grid-cloud` medium (1 m box, same blobs) sampled at N^3; `@NxK` also multiplies sigma_t by K (a medium K times as thick: where the
 * brick walk starts to pay depends on collisions per brick, not on the brick count alone: bench/volume-majorant-proxy.ts).
 */
function sceneFor(name: string): SceneDesc {
  const m = /^vol-grid-cloud@(\d+)(?:x(\d+(?:\.\d+)?))?$/.exec(name);
  if (!m) return getScene(name);
  const n = Number(m[1]);
  const base = getScene('vol-grid-cloud');
  const cloud = (base.media as NonNullable<SceneDesc['media']>)['cloud'] as Extract<NonNullable<SceneDesc['media']>[string], { type: 'grid' }>;
  return { ...base, name, media: { cloud: { ...cloud, resolution: [n, n, n], density: cloudDensity(n), ...(m[2] ? { scale: Number(m[2]) } : {}) } } };
}

const SETTINGS: Record<string, object> = {
  // `plain` is the pre-D44 / D45 grid kernel (explicit global majorant, no ratio-tracking roulette) so every older A/B keeps its meaning; `default` is what `create` does with no media setting.
  plain: { volumeMajorant: 'global', volumeTrRoulette: false },
  // V750 (V4.3c): volume scattering probability guiding on the plain estimator (a pair `plain` vs `vspg`, each listed twice for a control, at >= 32k spp in total).
  vspg: { volumeGuiding: 'vspg' },
  default: {},
  // D38 / issue #15: the scatter cap of `separateDepth` (V1.3) with the library-default estimators; `cap0` = no separate cap (reference mode: media count toward the scene's maxDepth).
  cap0: {},
  cap128: { maxVolumeDepth: 128 },
  cap256: { maxVolumeDepth: 256 },
  cap512: { maxVolumeDepth: 512 },
  cap1024: { maxVolumeDepth: 1024 },
  cap4096: { maxVolumeDepth: 4096 },
  cap16000: { maxVolumeDepth: 16000 },
  forced: { volumeForcedNee: true },
  equi: { volumeEquiangular: true },
  'forced-g': { volumeForcedNee: true, volumeForcedGrid: true },
  'equi-g': { volumeEquiangular: true, volumeForcedGrid: true },
  // V740: the density-aware proposal on grid segments (8 bins; `-d16` 16)
  'equi-gd': { volumeEquiangular: true, volumeForcedGrid: true, volumeGridProposal: 'density' },
  'equi-gd16': { volumeEquiangular: true, volumeForcedGrid: true, volumeGridProposal: 'density', volumeGridProposalBins: 16 },
  // V7.6: density filters. `r16*` share the r16float grid the hardware filter can use on every device; `brick*` add the brick majorant + ratio-tracking roulette.
  stoch: { volumeDensityFilter: 'stochastic' },
  brick: { volumeMajorant: 'brick', volumeTrRoulette: true },
  'brick-stoch': { volumeMajorant: 'brick', volumeTrRoulette: true, volumeDensityFilter: 'stochastic' },
  r16: { volumeGridFormat: 'r16float' },
  'r16-stoch': { volumeGridFormat: 'r16float', volumeDensityFilter: 'stochastic' },
  'r16-hw': { volumeGridFormat: 'r16float', volumeDensityFilter: 'hardware' },
  brick16: { volumeMajorant: 'brick', volumeTrRoulette: true, volumeGridFormat: 'r16float' },
  'brick16-stoch': { volumeMajorant: 'brick', volumeTrRoulette: true, volumeGridFormat: 'r16float', volumeDensityFilter: 'stochastic' },
  'brick16-hw': { volumeMajorant: 'brick', volumeTrRoulette: true, volumeGridFormat: 'r16float', volumeDensityFilter: 'hardware' },
  // #14 ratio-tracking roulette A/B (pbrt's rule): the same majorant with and without `trRoulette`. `brick` above is brick + roulette.
  'brick-nr': { volumeMajorant: 'brick', volumeTrRoulette: false },
  'global-tr': { volumeMajorant: 'global', volumeTrRoulette: true },
  // D44 / D45: `global-nr` is the pre-default grid kernel (explicit global majorant, no roulette); `default` (no setting) is the new one (roulette on, majorant by the cost rule); `auto-brick` / `auto-global` are explicit twins of what the rule picks, so a same-seed pair `default` vs the twin must read z = chi = 0 (same kernel).
  'global-nr': { volumeMajorant: 'global', volumeTrRoulette: false },
  'auto-brick': { volumeMajorant: 'brick', volumeTrRoulette: true },
  'auto-global': { volumeMajorant: 'global', volumeTrRoulette: true },
  // #70: the grid from a `@pmndrs/vdb` pool: the same brick bounds as the dense `brick-nr` (`nvdb-brick`), the tree's node maxima (`nvdb-nodemax`, no brick range), the global bound.
  'nvdb-brick': { volumeGridSource: 'nanovdb', volumeMajorant: 'brick' },
  'nvdb-nodemax': { volumeGridSource: 'nanovdb', volumeMajorant: 'brick', volumeNanovdbMajorant: 'nodeMax' },
  'nvdb-global': { volumeGridSource: 'nanovdb' },
  // #70: the V3.2 brick atlas (r32float; `-16` r16float) with the brick majorant / the global bound, against the pool above
  'atlas-brick': { volumeGridLayout: 'atlas', volumeMajorant: 'brick' },
  'atlas-global': { volumeGridLayout: 'atlas' },
  'atlas16-brick': { volumeGridLayout: 'atlas', volumeGridFormat: 'r16float', volumeMajorant: 'brick' },
  // #13 `majorant: 'auto'` (brick from 512 bricks) and the A/B pair of its two picks.
  auto: { volumeMajorant: 'auto' },
  'auto-cost': { volumeMajorant: 'auto', volumeMajorantAuto: { by: 'cost' } },
  'auto-tr': { volumeMajorant: 'auto', volumeTrRoulette: true },
};

interface CaseStats { tag: string; px: number; mean: Float64Array; se2: Float64Array; imgMean: number; imgSe: number; pixVar: number; pixVarMasked: number; ms: number; times: number[] }
/** lowbias32 (`rtHash32`): spreads consecutive seeds over all 32 bits. */
const hashSeed = (v: number): number => {
  let x = v >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
};
const median = (a: readonly number[]): number => { const b = [...a].sort((x, y) => x - y); return b.length % 2 ? b[(b.length - 1) / 2]! : (b[b.length / 2 - 1]! + b[b.length / 2]!) / 2; };

try {
  const args = getArgs();
  const gpu = await navigator.gpu?.requestAdapter();
  if (!gpu) throw new Error('no WebGPU adapter');
  adapterSummary = summarizeAdapter(gpu);
  const spp = numberArg(args, 'spp', 128);
  const seeds = numberArg(args, 'seeds', 8);
  const maskX = numberArg(args, 'maskX', 20);
  const cases = (args.cases ?? 'vol-cornell-smoke:equi,vol-cornell-smoke-grid:equi-g').split(',');
  const stats: CaseStats[] = [];
  const refMap = new Map((args.refs ?? '').split(',').filter(Boolean).map((r) => { const k = r.indexOf(':'); return [r.slice(0, k), r.slice(k + 1)] as [string, string]; }));
  const refCache = new Map<string, Float32Array>();
  const hashSeeds = args.hashseeds !== '0';
  const indep = args.indep !== '0'; // independent seeds per case (default): same seeds correlate the cases and the z / chi of a pair are no longer honest
  const live: Array<{ ci: number; name: string; est: string; adapter: PtMegakernelAdapter; imgs: Float32Array[]; times: number[] }> = [];
  for (const [ci, c] of cases.entries()) {
    const [name, est] = c.split(':') as [string, string];
    const base = SETTINGS[est];
    if (!base) throw new Error(`unknown estimator ${est}`);
    const settings = est === 'default' || est.startsWith('cap') ? base : { volumeForcedNee: false, volumeEquiangular: false, ...base }; // D38: `default` = the library default (forced + equiangular on a homogeneous medium); every other case pins the old plain estimator first
    const adapter = new PtMegakernelAdapter(settings as never);
    await adapter.load(sceneFor(name));
    live.push({ ci, name, est, adapter, imgs: [], times: [] });
  }
  for (let s = 0; s < seeds; s++) {
    for (const c of s % 2 === 0 ? live : [...live].reverse()) {
      const r = await render(c.adapter.gpuContext!.device, c.adapter.renderer as PtMegakernel, spp, hashSeeds ? hashSeed(1000 + (indep ? 1000 * c.ci : 0) + s) : 1000 + (indep ? 1000 * c.ci : 0) + s);
      c.imgs.push(r.data);
      c.times.push(r.ms);
    }
  }
  for (const { ci, name, est, adapter, imgs, times } of live) {
    const ms = times.reduce((a, b) => a + b, 0) / seeds;
    const px = imgs[0]!.length / 4;
    const lum = (img: Float32Array, i: number): number => ((img[i * 4] as number) + (img[i * 4 + 1] as number) + (img[i * 4 + 2] as number)) / 3;
    const mean = new Float64Array(px), se2 = new Float64Array(px), pv = new Float64Array(px);
    const imgMeans: number[] = [];
    for (const img of imgs) {
      let m = 0;
      for (let i = 0; i < px; i++) m += lum(img, i) / px;
      imgMeans.push(m);
    }
    for (let i = 0; i < px; i++) {
      let s1 = 0, s2 = 0;
      for (const img of imgs) { const v = lum(img, i); s1 += v; s2 += v * v; }
      const m = s1 / seeds;
      const v = Math.max(0, (s2 - seeds * m * m) / (seeds - 1));
      mean[i] = m; pv[i] = v; se2[i] = v / seeds;
    }
    const sorted = Array.from(mean).sort((a, b) => a - b);
    const medianLum = sorted[Math.floor(px / 2)]!;
    let pixVar = 0, pixVarMasked = 0, nMasked = 0;
    for (let i = 0; i < px; i++) {
      pixVar += pv[i]! / px;
      if (mean[i]! <= maskX * medianLum) { pixVarMasked += pv[i]!; nMasked++; }
    }
    pixVarMasked /= Math.max(1, nMasked);
    const imgMean = imgMeans.reduce((a, b) => a + b, 0) / seeds;
    const imgSe = Math.sqrt(imgMeans.reduce((a, b) => a + (b - imgMean) ** 2, 0) / (seeds - 1) / seeds);
    const tag = cases.indexOf(cases[ci]!) === ci ? `${name}__${est}` : `${name}__${est}__${ci}`; // a case listed twice (its own seeds): a control pair of one estimator against itself
    const refUrl = refMap.get(name);
    if (refUrl) {
      let ref = refCache.get(refUrl);
      if (!ref) {
        const r = await fetch(refUrl);
        if (!r.ok) throw new Error(`reference ${refUrl}: HTTP ${r.status}`);
        ref = readPFM(await r.arrayBuffer()).data as Float32Array;
        refCache.set(refUrl, ref);
      }
      if (ref.length !== px * 3 && ref.length !== px * 4) throw new Error(`reference ${refUrl}: ${ref.length} floats for ${px} pixels`);
      const rc = ref.length / px;
      let refMean = 0;
      for (let i = 0; i < px; i++) refMean += ((ref[i * rc]! + ref[i * rc + 1]! + ref[i * rc + 2]!) / 3) / px;
      const relMse = (get: (i: number, c: number) => number): number => {
        let acc = 0;
        for (let i = 0; i < px; i++) for (let c = 0; c < 3; c++) { const r0 = ref![i * rc + c]!; const d = get(i, c) - r0; acc += (d * d) / (r0 * r0 + 1e-2); }
        return acc / (px * 3);
      };
      const single = imgs.map((img) => relMse((i, c) => img[i * 4 + c]!));
      metrics[`${tag}_ref_mean`] = refMean;
      metrics[`${tag}_ref_relbias`] = (imgMean - refMean) / refMean;
      metrics[`${tag}_ref_relbias_se`] = imgSe / refMean;
      metrics[`${tag}_ref_relmse`] = single.reduce((x, y) => x + y, 0) / single.length;
      metrics[`${tag}_ref_relmse_mean`] = relMse((i, c) => { let a = 0; for (const img of imgs) a += img[i * 4 + c]!; return a / imgs.length; });
    }
    stats.push({ tag, px, mean, se2, imgMean, imgSe, pixVar, pixVarMasked, ms, times });
    metrics[`${tag}_mean`] = imgMean; metrics[`${tag}_se`] = imgSe; metrics[`${tag}_pixvar`] = pixVar; metrics[`${tag}_pixvar_masked`] = pixVarMasked;
    metrics[`${tag}_masked_frac`] = nMasked / px; metrics[`${tag}_ms_per_seed`] = ms;
    metrics[`${tag}_ms_median`] = median(times); metrics[`${tag}_ms_min`] = Math.min(...times); metrics[`${tag}_ms_max`] = Math.max(...times);
    let nonFinite = 0;
    for (const img of imgs) for (let i = 0; i < img.length; i++) if (!Number.isFinite(img[i]!)) nonFinite++;
    metrics[`${tag}_non_finite`] = nonFinite;
    if (nonFinite > 0) problems.push(`${tag}: ${nonFinite} non-finite values`);
    adapter.dispose();
  }
  const pairs = (args.pairs ?? '0-1').split(',').filter(Boolean).map((p) => p.split('-').map(Number) as [number, number]);
  for (const [a, b] of pairs) {
    const A = stats[a]!, B = stats[b]!;
    const z = (A.imgMean - B.imgMean) / Math.hypot(A.imgSe, B.imgSe);
    let chi = 0;
    for (let i = 0; i < A.px; i++) { const d = A.mean[i]! - B.mean[i]!; const s = A.se2[i]! + B.se2[i]!; if (s > 0) chi += (d * d) / s / A.px; }
    const key = `${A.tag}_vs_${B.tag}`;
    metrics[`${key}_z`] = z; metrics[`${key}_rel`] = (B.imgMean - A.imgMean) / A.imgMean; metrics[`${key}_chi`] = chi;
    metrics[`${key}_pixvar_ratio`] = A.pixVar / B.pixVar; metrics[`${key}_pixvar_masked_ratio`] = A.pixVarMasked / B.pixVarMasked;
    const ratios = A.times.map((t, i) => B.times[i]! / t);
    // equal-time noise of B against A (per-pixel variance ratio x paired time ratio; < 1 = B reaches A's noise sooner; A and B must be unbiased for the same mean)
    metrics[`${key}_eqtime_var`] = (B.pixVar / A.pixVar) * median(ratios);
    metrics[`${key}_time_ratio`] = median(ratios); metrics[`${key}_time_ratio_min`] = Math.min(...ratios); metrics[`${key}_time_ratio_max`] = Math.max(...ratios);
  }
  reportResult({ scene: 'vol-forced-grid-check', renderer: 'ours', config: { spp, seeds, cases: cases.join(','), maskX }, valid: problems.length === 0, metrics, notes: { problems: problems.join(' | ') } });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
