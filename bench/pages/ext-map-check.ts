/**
 * ext-map-check (P1.4c5): the glTF extension maps (transmission, clearcoat, clearcoat roughness, specular, specular colour, sheen colour,
 * sheen roughness) through the whole renderer, both schedulers. Correctness only, no timing.
 *
 * For every slot the same sphere is rendered twice at the same seed:
 *   - A: the map is a SOLID texture (one texel value `c` everywhere) and the factor is the neutral 1;
 *   - B: no map, the factor is the texel value the GPU decodes (`c / 255`, or the sRGB decode for the colour maps).
 * Multiplying a factor by a constant texel is the factor itself, so the two images must agree per pixel (hardware filtering of a constant texture is
 * exact; the unorm16 factor quantisation is 7.7e-6): the page reports relMSE(A, B) and the largest per-pixel relative difference, and fails above `tol`.
 * A third image per slot uses a checker texture: it must DIFFER from the mean-factor image (the map shows structure), by more than `minDiff` relMSE.
 * The pt BSDF adapter thresholds `transmissionWeight` and `coatWeight` at 0.5 (bsdf/adapter.ts, V69), so those two maps act as masks: the solid texel is 200 (on), the checker's second cell 50 (off).
 *
 * Args: spp=16  size=64  tol=1e-6 (relMSE of map vs factor)  minDiff=1e-4  slots=<comma list>  schedulers=megakernel,wavefront  packing=split|packed (default: the library's)
 *
 * Scene mode (`scenes=ClearCoatTest-coatmaps,SpecularTest-specmaps,...`, spp=64 default, upload=1 writes the PFMs): every named Tier 1 scene (`tier1/gltf-scenes-ext.ts`) is rendered
 * with the map and as its `<name>-nomap` twin, on both schedulers; reports relMSE(map, nomap) (the map's structure), the share of pixels that differ by more than 5%, the
 * means, and the per-pixel megakernel-vs-wavefront difference of each image (same seed: must be ~1e-6, not noise).
 */
import { srgbToLinear } from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, uploadImage, watchDevice } from '../runner/page-client.ts';
import type { OpenPbrParams, SceneDesc, TextureDesc } from '../scenes/schema.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { getScene } from '../scenes/index.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};

type Slot = 'transmissionTexture' | 'clearcoatTexture' | 'clearcoatRoughnessTexture' | 'specularTexture' | 'specularColorTexture' | 'sheenColorTexture' | 'sheenRoughnessTexture';

interface Case {
  slot: Slot;
  space: 'srgb' | 'linear';
  /** Texel (0-255, alpha last), constant in A. */
  texel: [number, number, number, number];
  /** The factor B uses in place of the map: from the decoded texel. */
  factor: (t: number[]) => OpenPbrParams;
  /** The material around the map (factors that make the lobe visible). */
  base: OpenPbrParams;
}

const dec = (c: number) => srgbToLinear(c);
const CASES: Case[] = [
  // transmission weight = factor x R: a rough-ish glass sphere under a uniform sky; the weight moves the glass / diffuse mix
  { slot: 'transmissionTexture', space: 'linear', texel: [200, 0, 0, 255], factor: (t) => ({ transmissionWeight: t[0]! / 255 }), base: { baseColor: [0.8, 0.3, 0.2], specularRoughness: 0.2, transmissionWeight: 1 } },
  { slot: 'clearcoatTexture', space: 'linear', texel: [200, 0, 0, 255], factor: (t) => ({ coatWeight: t[0]! / 255 }), base: { baseColor: [0.5, 0.05, 0.02], specularRoughness: 0.44, coatWeight: 1, coatRoughness: 0.03, coatIor: 1.5 } },
  { slot: 'clearcoatRoughnessTexture', space: 'linear', texel: [0, 160, 0, 255], factor: (t) => ({ coatRoughness: t[1]! / 255 }), base: { baseColor: [0.5, 0.05, 0.02], specularRoughness: 0.44, coatWeight: 1, coatRoughness: 1, coatIor: 1.5 } },
  { slot: 'specularTexture', space: 'linear', texel: [0, 0, 0, 100], factor: (t) => ({ specularWeight: t[3]! / 255 }), base: { baseColor: [0.2, 0.2, 0.6], specularRoughness: 0.15, specularWeight: 1 } },
  { slot: 'specularColorTexture', space: 'srgb', texel: [200, 120, 60, 255], factor: (t) => ({ specularColor: [dec(t[0]!), dec(t[1]!), dec(t[2]!)] }), base: { baseColor: [0.1, 0.1, 0.1], specularRoughness: 0.15, specularWeight: 1, specularColor: [1, 1, 1] } },
  { slot: 'sheenColorTexture', space: 'srgb', texel: [220, 140, 40, 255], factor: (t) => ({ fuzzColor: [dec(t[0]!), dec(t[1]!), dec(t[2]!)] }), base: { baseColor: [0.1, 0.1, 0.2], fuzzWeight: 1, fuzzColor: [1, 1, 1], fuzzRoughness: 0.5 } },
  { slot: 'sheenRoughnessTexture', space: 'linear', texel: [0, 0, 0, 170], factor: (t) => ({ fuzzRoughness: t[3]! / 255 }), base: { baseColor: [0.1, 0.1, 0.2], fuzzWeight: 1, fuzzColor: [1, 1, 1], fuzzRoughness: 1 } },
];

/** The OpenPbrParams key of each factor the factor-only twin replaces (the neutral value of the map's own factor is 1 / white, so the base already holds it). */
function sphere(name: string, size: number, material: OpenPbrParams, textures?: Record<string, TextureDesc>): SceneDesc {
  return {
    version: 1,
    name,
    purpose: 'Extension map check: a sphere with the map, or with the map replaced by the texel value as a factor.',
    tier: 1,
    camera: { type: 'perspective', position: [0, 0, 4], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
    film: { width: size, height: size, filter: 'box' },
    integrator: { maxDepth: 6 },
    ...(textures ? { textures } : {}),
    materials: { m: { type: 'openpbr' as const, ...material } },
    meshes: [{ name: 'ball', geometry: { type: 'sphere', radius: 1, segments: 96, rings: 48 }, material: 'm', ...(textures ? { uv: {} } : {}) }],
    lights: [{ type: 'directional' as const, direction: [-0.4, -0.5, -0.8], irradiance: [2, 2, 2] }],
    environment: { type: 'uniform', radiance: [0.6, 0.7, 0.9] },
  };
}

let packing: 'split' | 'packed' | undefined;

async function render(scene: SceneDesc, spp: number, scheduler: 'megakernel' | 'wavefront'): Promise<Float32Array> {
  const adapter = new PtMegakernelAdapter({ scheduler, seed: 7, layering: 'albedo', ...(packing ? { scenePacking: packing } : {}) });
  await adapter.load(scene);
  const result = await adapter.render({ spp });
  adapter.dispose();
  return Float32Array.from(result.image.data as ArrayLike<number>);
}

function compare(a: Float32Array, b: Float32Array): { relMse: number; maxRel: number; meanA: number; meanB: number; nan: number } {
  let num = 0;
  let den = 0;
  let maxRel = 0;
  let meanA = 0;
  let meanB = 0;
  let nan = 0;
  const n = a.length / 4;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const x = a[i * 4 + c] as number;
      const y = b[i * 4 + c] as number;
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        nan++;
        continue;
      }
      num += (x - y) ** 2;
      den += y * y;
      maxRel = Math.max(maxRel, Math.abs(x - y) / Math.max(Math.abs(y), 0.05));
      meanA += x / (3 * n);
      meanB += y / (3 * n);
    }
  }
  return { relMse: num / Math.max(den, 1e-30), maxRel, meanA, meanB, nan };
}

/** Share of pixels whose largest channel differs by more than 5% of the larger value (floor 0.02). */
function diffShare(a: Float32Array, b: Float32Array): number {
  let n = 0;
  const px = a.length / 4;
  for (let i = 0; i < px; i++) {
    let d = false;
    for (let c = 0; c < 3; c++) {
      const x = a[i * 4 + c] as number;
      const y = b[i * 4 + c] as number;
      if (Math.abs(x - y) > 0.05 * Math.max(Math.abs(x), Math.abs(y), 0.02)) d = true;
    }
    if (d) n++;
  }
  return n / px;
}

async function renderScene(name: string, spp: number, scheduler: 'megakernel' | 'wavefront', upload: boolean): Promise<Float32Array> {
  const scene = getScene(name);
  const adapter = new PtMegakernelAdapter({ scheduler, seed: 3, layering: 'albedo', ...(packing ? { scenePacking: packing } : {}) });
  await adapter.load(scene);
  const result = await adapter.render({ spp });
  adapter.dispose();
  if (upload) await uploadImage(`${name}__${scheduler}`, { width: result.image.width, height: result.image.height, channels: result.image.channels, data: result.image.data });
  return Float32Array.from(result.image.data as ArrayLike<number>);
}

async function checkScenes(list: string[], spp: number, schedulers: ('megakernel' | 'wavefront')[], upload: boolean, minDiff: number): Promise<void> {
  for (const name of list) {
    const images = new Map<string, Float32Array>();
    for (const scheduler of schedulers) {
      const maps = await renderScene(name, spp, scheduler, upload);
      const nomap = await renderScene(`${name}-nomap`, spp, scheduler, upload);
      images.set(`${scheduler}:maps`, maps);
      images.set(`${scheduler}:nomap`, nomap);
      const ab = compare(maps, nomap);
      const key = `${name}_${scheduler}`;
      metrics[`${key}_relmse_map_vs_nomap`] = ab.relMse;
      metrics[`${key}_diff_share`] = diffShare(maps, nomap);
      metrics[`${key}_mean_map`] = ab.meanA;
      metrics[`${key}_mean_nomap`] = ab.meanB;
      metrics[`${key}_nonfinite`] = ab.nan;
      const bad = !(ab.relMse >= minDiff) || ab.nan > 0;
      metrics[`${key}_mismatch`] = bad ? 1 : 0;
      if (bad) note(`${key}: map image vs factor-only twin relMSE ${ab.relMse} (need >= ${minDiff}), non-finite ${ab.nan}`);
    }
    if (schedulers.length === 2) {
      for (const kind of ['maps', 'nomap']) {
        const c = compare(images.get(`megakernel:${kind}`)!, images.get(`wavefront:${kind}`)!);
        metrics[`${name}_${kind}_mk_vs_wf_relmse`] = c.relMse;
        metrics[`${name}_${kind}_mk_vs_wf_max_rel`] = c.maxRel;
        const bad = !(c.relMse <= 1e-9);
        metrics[`${name}_${kind}_mk_vs_wf_mismatch`] = bad ? 1 : 0;
        if (bad) note(`${name} ${kind}: megakernel vs wavefront relMSE ${c.relMse} max rel ${c.maxRel}`);
      }
    }
  }
}

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 16);
  const size = numberArg(args, 'size', 64);
  const tol = numberArg(args, 'tol', 1e-6);
  const minDiff = numberArg(args, 'minDiff', 1e-4);
  if (args['packing'] === 'split' || args['packing'] === 'packed') packing = args['packing'];
  const only = (args['slots'] ?? '').split(',').filter(Boolean);
  const schedulers = (args['schedulers'] ?? 'megakernel,wavefront').split(',') as ('megakernel' | 'wavefront')[];
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const device = await adapter.requestDevice();
  deviceErrors = watchDevice(device);
  const sceneList = (args['scenes'] ?? '').split(',').filter(Boolean);
  if (sceneList.length > 0) await checkScenes(sceneList, numberArg(args, 'spp', 64), schedulers, args['upload'] === '1', minDiff);
  for (const scheduler of sceneList.length > 0 ? [] : schedulers) {
    for (const c of CASES) {
      if (only.length > 0 && !only.includes(c.slot)) continue;
      const key = `${scheduler}_${c.slot}`;
      const solid: TextureDesc = { generator: 'solid', color: c.texel, width: 8, height: 8, colorSpace: c.space };
      const checker: TextureDesc = { generator: 'checker', cells: 8, a: [c.texel[0], c.texel[1], c.texel[2]], b: [Math.round(c.texel[0] / 4), Math.round(c.texel[1] / 4), Math.round(c.texel[2] / 4)], alphaA: c.texel[3], alphaB: Math.round(c.texel[3] / 4), width: 64, height: 64, colorSpace: c.space } as TextureDesc;
      // A: the map as a solid texture; the map's own factor stays at its neutral value in `base`.
      const withMap = await render(sphere(`ext-${c.slot}-map`, size, { ...c.base, [c.slot]: 't' }, { t: solid }), spp, scheduler);
      // B: the texel value as the factor, no map.
      const factorOnly = await render(sphere(`ext-${c.slot}-factor`, size, { ...c.base, ...c.factor(c.texel) }), spp, scheduler);
      const ab = compare(withMap, factorOnly);
      metrics[`${key}_relmse`] = ab.relMse;
      metrics[`${key}_max_rel`] = ab.maxRel;
      metrics[`${key}_nonfinite`] = ab.nan;
      const bad = !(ab.relMse <= tol) || ab.nan > 0;
      metrics[`${key}_mismatch`] = bad ? 1 : 0;
      if (bad) note(`${key}: solid map vs factor relMSE ${ab.relMse} (tol ${tol}), max rel ${ab.maxRel}, non-finite ${ab.nan}`);
      // structure: a checker map must differ from the mean factor (the map is applied, not ignored)
      const checkerImg = await render(sphere(`ext-${c.slot}-checker`, size, { ...c.base, [c.slot]: 'c' }, { c: checker }), spp, scheduler);
      const diff = compare(checkerImg, factorOnly);
      metrics[`${key}_checker_vs_factor_relmse`] = diff.relMse;
      const flat = !(diff.relMse >= minDiff);
      metrics[`${key}_structure_mismatch`] = flat ? 1 : 0;
      metrics[`${key}_mismatch`] = (metrics[`${key}_mismatch`] as number) + (flat ? 1 : 0);
      if (flat) note(`${key}: checker map image equals the factor image (relMSE ${diff.relMse} < ${minDiff}): the map is not applied`);
    }
  }
  await drainDevice(device);
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult(
    { scene: 'ext-map-check', renderer: 'ours', config: { spp, size, tol, minDiff, schedulers: schedulers.join(','), packing: packing ?? 'default' }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (total > 0) throw new Error(`ext-map-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
