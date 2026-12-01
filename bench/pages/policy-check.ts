/**
 * policy-check (P2.16): the firefly / non-finite policy (`integrator.nonFinite`, `integrator.sampleClamp`) against closed forms, on both schedulers. Correctness only, no timing.
 *
 * Closed emissive diffuse room (sphere r = 1, camera at the centre, emission E = 1 two-sided, albedo rho = 0.5, NEE off, no RR): a path's emission at depth d contributes
 * exactly rho^d (a cosine-sampled Lambert bounce has weight rho), so a pixel reads sum_{d=0..M} rho^d.
 *  1. Non-finite: a hook that terminates at vertex K and returns NaN (or infinity). `keep`: every pixel is non-finite (today's behaviour); `zero`: the pixel is the depth-limited
 *     sum of the K + 1 finite emissions, and the counters see exactly one dropped contribution per path.
 *  2. Clamp: `all` with limit C limits every term to min(rho^d, C); `indirect` leaves d = 0 alone. Counted clamps per path: terms above C (all) / terms above C with d >= 1 (indirect).
 *  3. A clamp limit that never triggers (1e30) with `zero` gives the default image per pixel on Cornell (NEE, RR on): the policy text changes nothing it should not.
 *  4. Cornell with a limit that does trigger: megakernel and wavefront agree per pixel (relative to the larger of the two), and the clamped mean is below the default mean.
 *
 * Args: spp=16, tol=1e-4, check=nonfinite,clamp,noop,agree
 */
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { tessellateSphere } from '../scenes/geometry.ts';
import { cornell } from '../scenes/tier0/index.ts';
import { PtMegakernelAdapter, type PtAdapterSettings } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};

const RHO = 0.5;
const E = 1;
const M = 8;
const sphere = (() => {
  const m = tessellateSphere(1, 64, 32, { flat: true });
  return { type: 'triangles' as const, positions: Array.from(m.positions), indices: Array.from(m.indices), normals: Array.from(m.normals) };
})();

function room(maxDepth: number, width = 16): SceneDesc {
  return {
    version: 1,
    name: 'closed-room',
    purpose: 'Closed diffuse emissive sphere: L = E / (1 - rho), depth-limited sums in closed form.',
    tier: 0,
    camera: { type: 'perspective', position: [0, 0, 0], target: [0, 0, -1], up: [0, 1, 0], yFovDeg: 60 },
    film: { width, height: width, filter: 'box' },
    integrator: { maxDepth },
    materials: { wall: { type: 'diffuse', reflectance: [RHO, RHO, RHO] } },
    meshes: [{ name: 'room', geometry: sphere, material: 'wall', emission: [E, E, E], twoSided: true }],
  };
}

type Scheduler = 'megakernel' | 'wavefront';
const SCHEDULERS: Scheduler[] = ['megakernel', 'wavefront'];

interface Run {
  data: Float32Array;
  adapter: PtMegakernelAdapter;
  nonFinite: number;
  clamped: number;
}

async function render(scene: SceneDesc, settings: PtAdapterSettings, spp: number): Promise<Run> {
  const adapter = new PtMegakernelAdapter({ rrStartDepth: 0, passesPerSubmit: 4, ...settings });
  await adapter.load(scene);
  const result = await adapter.render({ spp });
  const s = adapter.lastCounters?.summary;
  return { data: result.image.data, adapter, nonFinite: s?.nonFinite ?? 0, clamped: s?.clamped ?? 0 };
}

const sumTo = (n: number, f: (d: number) => number): number => {
  let s = 0;
  for (let d = 0; d <= n; d++) s += f(d);
  return s;
};

/** Max over pixels and channels 0..2 of |v - expected| / expected; non-finite values count as infinite. */
function maxRelDev(data: Float32Array, expected: number): number {
  let worst = 0;
  for (let i = 0; i < data.length; i += 4) for (let c = 0; c < 3; c++) {
    const v = data[i + c] as number;
    worst = Math.max(worst, Number.isFinite(v) ? Math.abs(v - expected) / expected : Infinity);
  }
  return worst;
}

function nonFinitePixels(data: Float32Array): number {
  let n = 0;
  for (let i = 0; i < data.length; i += 4) if (![data[i], data[i + 1], data[i + 2]].every((v) => Number.isFinite(v as number))) n++;
  return n;
}

const hook = (k: number, bits: string) => `
fn ptOnVertex(v: PtPathVertex) -> u32 {
    return select(PT_HOOK_CONTINUE, PT_HOOK_TERMINATE, v.depth >= ${k}u);
}
fn ptTerminate(v: PtPathVertex) -> vec3f {
    return vec3f(bitcast<f32>(select(${bits}, 0u, v.depth > 1000u)));
}`;

function check(name: string, ok: boolean, detail: string): void {
  metrics[`${name}_mismatch`] = ok ? 0 : 1;
  if (!ok) note(`${name}: ${detail}`);
}

async function checkNonFinite(spp: number, tol: number): Promise<void> {
  const K = 3;
  const expected = sumTo(K, (d) => E * RHO ** d);
  for (const scheduler of SCHEDULERS) for (const [kind, bits] of [['nan', '0x7fc00000u'], ['inf', '0x7f800000u']] as const) {
    const base = { scheduler, nee: false, counters: true, hooks: { wgsl: hook(K, bits) } } as const;
    let run = await render(room(M), { ...base, nonFinite: 'keep' }, spp);
    const bad = nonFinitePixels(run.data);
    metrics[`nonfinite_${scheduler}_${kind}_keep_pixels`] = bad;
    check(`nonfinite_${scheduler}_${kind}_keep`, bad === run.data.length / 4, `keep: ${bad} of ${run.data.length / 4} pixels non-finite (expected all)`);
    run.adapter.dispose();
    run = await render(room(M), { ...base, nonFinite: 'zero' }, spp);
    const dev = maxRelDev(run.data, expected);
    metrics[`nonfinite_${scheduler}_${kind}_zero_max_rel_dev`] = dev;
    check(`nonfinite_${scheduler}_${kind}_zero`, dev <= tol, `zero: max rel dev ${dev} (expected ${expected}, got ${run.data[0]})`);
    metrics[`nonfinite_${scheduler}_${kind}_zero_dropped_per_path`] = run.nonFinite;
    check(`nonfinite_${scheduler}_${kind}_count`, Math.abs(run.nonFinite - 1) < 1e-9 && run.clamped === 0, `counters: nonFinite ${run.nonFinite} (expected 1), clamped ${run.clamped}`);
    run.adapter.dispose();
  }
}

async function checkClamp(spp: number, tol: number): Promise<void> {
  const C = 0.3;
  for (const scheduler of SCHEDULERS) for (const mode of ['all', 'indirect'] as const) {
    const from = mode === 'all' ? 0 : 1;
    const expected = sumTo(M, (d) => (d >= from ? Math.min(E * RHO ** d, C) : E * RHO ** d));
    const clampedTerms = sumTo(M, (d) => (d >= from && E * RHO ** d > C ? 1 : 0));
    const run = await render(room(M), { scheduler, nee: false, counters: true, sampleClamp: mode, sampleClampMax: C }, spp);
    const dev = maxRelDev(run.data, expected);
    metrics[`clamp_${scheduler}_${mode}_max_rel_dev`] = dev;
    check(`clamp_${scheduler}_${mode}`, dev <= tol, `max rel dev ${dev} (expected ${expected}, got ${run.data[0]})`);
    metrics[`clamp_${scheduler}_${mode}_clamped_per_path`] = run.clamped;
    check(`clamp_${scheduler}_${mode}_count`, Math.abs(run.clamped - clampedTerms) < 1e-9, `clamped per path ${run.clamped} (expected ${clampedTerms})`);
    run.adapter.dispose();
  }
}

function cornellScene(width: number): SceneDesc {
  return { ...cornell, film: { ...cornell.film, width, height: width } };
}

/** Max of |a - b| over pixels and channels, relative to the larger of the two pixel means (so a dark pixel does not dominate). */
function maxRelPixelDiff(a: Float32Array, b: Float32Array): number {
  let worst = 0;
  for (let i = 0; i < a.length; i += 4) {
    const scale = Math.max(Math.abs(a[i]!) + Math.abs(a[i + 1]!) + Math.abs(a[i + 2]!), Math.abs(b[i]!) + Math.abs(b[i + 1]!) + Math.abs(b[i + 2]!), 1e-6);
    for (let c = 0; c < 3; c++) worst = Math.max(worst, (3 * Math.abs((a[i + c] as number) - (b[i + c] as number))) / scale);
  }
  return worst;
}

const mean = (d: Float32Array): number => {
  let s = 0;
  for (let i = 0; i < d.length; i += 4) s += (d[i]! + d[i + 1]! + d[i + 2]!) / 3;
  return s / (d.length / 4);
};

async function checkNoop(spp: number): Promise<void> {
  for (const scheduler of SCHEDULERS) {
    const base = await render(cornellScene(64), { scheduler }, spp);
    const noop = await render(cornellScene(64), { scheduler, nonFinite: 'zero', sampleClamp: 'all', sampleClampMax: 1e30 }, spp);
    const diff = maxRelPixelDiff(base.data, noop.data);
    metrics[`noop_${scheduler}_max_rel_pixel_diff`] = diff;
    check(`noop_${scheduler}`, diff <= 1e-6, `max relative pixel difference ${diff}`);
    base.adapter.dispose();
    noop.adapter.dispose();
  }
}

async function checkAgree(spp: number): Promise<void> {
  const settings = { nonFinite: 'zero', sampleClamp: 'indirect', sampleClampMax: 0.4, counters: true, seed: 3 } as const;
  const mk = await render(cornellScene(64), { scheduler: 'megakernel', ...settings }, spp);
  const wf = await render(cornellScene(64), { scheduler: 'wavefront', ...settings }, spp);
  const plain = await render(cornellScene(64), { scheduler: 'megakernel', seed: 3 }, spp);
  const diff = maxRelPixelDiff(mk.data, wf.data);
  metrics.agree_max_rel_pixel_diff = diff;
  metrics.agree_mean_default = mean(plain.data);
  metrics.agree_mean_clamped = mean(mk.data);
  metrics.agree_clamped_per_path_mk = mk.clamped;
  metrics.agree_clamped_per_path_wf = wf.clamped;
  check('agree_pixels', diff <= 1e-4, `megakernel vs wavefront max relative pixel difference ${diff}`);
  check('agree_counts', mk.clamped > 0 && Math.abs(mk.clamped - wf.clamped) <= 1e-9 * Math.max(1, mk.clamped), `clamped per path ${mk.clamped} vs ${wf.clamped}`);
  check('agree_darker', mean(mk.data) < mean(plain.data), `clamped mean ${mean(mk.data)} not below default ${mean(plain.data)}`);
  mk.adapter.dispose();
  wf.adapter.dispose();
  plain.adapter.dispose();
}

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 16);
  const tol = numberArg(args, 'tol', 1e-4);
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const only = args.check ? args.check.split(',') : ['nonfinite', 'clamp', 'noop', 'agree'];
  if (only.includes('nonfinite')) await checkNonFinite(spp, tol);
  if (only.includes('clamp')) await checkClamp(spp, tol);
  if (only.includes('noop')) await checkNoop(spp);
  if (only.includes('agree')) await checkAgree(spp);
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'policy-check', renderer: 'ours', config: { spp, tol, checks: only.join(',') }, valid: total === 0, metrics: { ...metrics, mismatches: total }, notes: { problems: problems.join('\n') } } as never,
    { adapter: adapterSummary, deviceErrors: [] },
  );
  if (total > 0) throw new Error(`policy-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
