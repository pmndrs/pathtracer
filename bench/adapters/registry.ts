/**
 * Adapter registry for the competitor page. Each adapter is imported lazily so a page for one renderer never loads the
 * others' libraries (they each pull their own copy of three/WebGPU code).
 */
import type { FeatureSupport, RendererAdapter } from '../src/adapter.ts';
import type { SceneDesc } from '../scenes/schema.ts';

export const ADAPTER_IDS = ['tgpt-wavefront', 'tgpt-megakernel', 'mutracer'] as const;
export type AdapterId = (typeof ADAPTER_IDS)[number];
/** Our own renderers: valid for `--renderers`, but not in the default competitor set. */
export const OWN_ADAPTER_IDS = ['pt-megakernel', 'pt-wavefront', 'pt-wf-refill', 'pt-wf-batch', 'pt-wf-refill-l2', 'pt-wf-refill-l4', 'pt-wf-batch-l2', 'pt-mk-shadow', 'pt-mk-indirect', 'pt-mk-secondary', 'pt-wf-shadow', 'pt-wf-indirect', 'pt-wf-secondary', 'pt-mk-vbuffer', 'pt-wf-vbuffer', 'pt-mk-packed', 'pt-wf-packed', 'pt-mk-chunk', 'pt-wf-chunk', 'pt-mk-lay-stoch', 'pt-mk-lay-int', 'pt-mk-lay-lut', 'pt-mk-lay-tex', 'pt-wf-lay-int', 'pt-wf-lay-lut', 'pt-wf-lay-tex', 'pt-mk-lod', 'pt-wf-lod', 'pt-mk-lod-corr', 'pt-wf-lod-corr', 'pt-mk-transmit', 'pt-mk-transmit0', 'pt-mk-transmit1', 'pt-wf-transmit', 'pt-wf-transmit0', 'pt-wf-transmit1', 'pt-mk-roulette', 'pt-mk-roulette10', 'pt-mk-roulette50', 'pt-mk-coverage', 'pt-mk-stochastic', 'pt-mk-firstk', 'pt-mk-firstk2', 'pt-mk-classified', 'pt-wf-roulette', 'pt-wf-roulette10', 'pt-wf-roulette50', 'pt-wf-coverage', 'pt-wf-stochastic', 'pt-wf-firstk', 'pt-wf-firstk2', 'pt-wf-classified', 'pt-wf-sg', 'pt-wf-sort-mat', 'pt-wf-sort-oct', 'pt-wf-sort-both', 'pt-wf-refill-sg', 'pt-wf-ordered', 'pt-wf-ordered-sg', 'pt-wf-ordered-l2', 'pt-wf-ordered-l4', 'pt-wf-primary', 'pt-wf-primary-sg', 'pt-wf-primary-l2', 'pt-wf-refill-lod', 'pt-wf-ordered-lod', 'pt-mk-nf', 'pt-mk-clamp', 'pt-mk-clamp-ind', 'pt-mk-tame', 'pt-wf-nf', 'pt-wf-clamp', 'pt-wf-clamp-ind', 'pt-wf-tame', 'pt-auto', 'pt-mk-env-alias2d', 'pt-mk-env-aliashier', 'pt-wf-env-alias2d', 'pt-wf-env-aliashier'] as const;
/** Wavefront scheduling presets (P3.2): the same adapter with `refill` / `layers` set, so `matrix.ts --interleave` can A/B them in one run. `--extra pt_refill=...` still overrides. */
const WAVEFRONT_PRESETS = {
  'pt-wf-refill': { refill: 'inline' },
  'pt-wf-batch': { refill: 'batch' },
  'pt-wf-refill-l2': { refill: 'inline', layers: 2 },
  'pt-wf-refill-l4': { refill: 'inline', layers: 4 },
  'pt-wf-batch-l2': { refill: 'batch', layers: 2 },
  // P3.3 / P3.4 / P3.10 / R1b (D11 A/B switches): subgroup-aggregated appends, block sorts, ordered restart, material LOD with refill
  'pt-wf-sg': { appends: 'subgroup' },
  'pt-wf-sort-mat': { sort: 'material' },
  'pt-wf-sort-oct': { sort: 'octant' },
  'pt-wf-sort-both': { sort: 'both' },
  'pt-wf-refill-sg': { refill: 'inline', appends: 'subgroup' },
  'pt-wf-ordered': { refill: 'ordered' },
  'pt-wf-ordered-sg': { refill: 'ordered', appends: 'subgroup' },
  'pt-wf-ordered-l2': { refill: 'ordered', layers: 2 },
  'pt-wf-ordered-l4': { refill: 'ordered', layers: 4 },
  // V660: ordered restart into its own primary-ray queue, traced before the extension queue
  'pt-wf-primary': { refill: 'primary' },
  'pt-wf-primary-sg': { refill: 'primary', appends: 'subgroup' },
  'pt-wf-primary-l2': { refill: 'primary', layers: 2 },
  'pt-wf-refill-lod': { refill: 'inline', materialLod: 'secondary' },
  'pt-wf-ordered-lod': { refill: 'ordered', materialLod: 'secondary' },
  // P3.9: scheduler + settings from `ptwfAutoPolicy` (film, maxDepth, subgroups); may resolve to the megakernel
  'pt-auto': { auto: true },
} as const;
/** R1 presets (`integrator.materialLod: 'secondary'`, depth 1): the megakernel / wavefront with the reduced secondary material, so `--renderers pt-megakernel,pt-mk-lod --interleave` pairs them. */
const LOD_PRESETS = { 'pt-mk-lod': { materialLod: 'secondary' }, 'pt-wf-lod': { materialLod: 'secondary', scheduler: 'wavefront' },
  // R1.v (V555): the reduced base carries the full material's albedo correction
  'pt-mk-lod-corr': { materialLod: 'secondary', reducedCorrection: 'match' },
  'pt-wf-lod-corr': { materialLod: 'secondary', reducedCorrection: 'match', scheduler: 'wavefront' },
} as const;

/**
 * P2.16 firefly / non-finite presets (`integrator.nonFinite`, `integrator.sampleClamp`, limit 10): `nf` = drop non-finite contributions only (unbiased on finite values),
 * `clamp` = luminance clamp on every contribution, `clamp-ind` = on indirect light only, `tame` = `nf` + `clamp-ind`. The clamps are BIASED: never a reference.
 * `--renderers pt-megakernel,pt-mk-clamp-ind --interleave` pairs them against the default.
 */
const POLICY_PRESETS = {
  'pt-mk-nf': { nonFinite: 'zero' },
  'pt-mk-clamp': { sampleClamp: 'all' },
  'pt-mk-clamp-ind': { sampleClamp: 'indirect' },
  'pt-mk-tame': { nonFinite: 'zero', sampleClamp: 'indirect' },
  'pt-wf-nf': { nonFinite: 'zero', scheduler: 'wavefront' },
  'pt-wf-clamp': { sampleClamp: 'all', scheduler: 'wavefront' },
  'pt-wf-clamp-ind': { sampleClamp: 'indirect', scheduler: 'wavefront' },
  'pt-wf-tame': { nonFinite: 'zero', sampleClamp: 'indirect', scheduler: 'wavefront' },
} as const;

/** P2.8a presets (`envSampler`): the environment map sampled through an alias table (flat, or rows then columns), so `--renderers pt-megakernel,pt-mk-env-alias2d,pt-mk-env-aliashier --interleave` pairs them with the CDF default on a scene with a map. Same pdf, noise and speed differ. */
const ENV_SAMPLER_PRESETS = {
  'pt-mk-env-alias2d': { envSampler: 'alias2d' },
  'pt-mk-env-aliashier': { envSampler: 'aliasHier' },
  'pt-wf-env-alias2d': { envSampler: 'alias2d', scheduler: 'wavefront' },
  'pt-wf-env-aliashier': { envSampler: 'aliasHier', scheduler: 'wavefront' },
} as const;

/** Alpha-policy presets (R2): the same adapter with `alphaPolicy` set, so `matrix.ts --interleave` can A/B the policies in one run. BIASED: never a reference. */
const ALPHA_PRESETS = {
  'pt-mk-shadow': { alphaPolicy: 'opaqueShadow' },
  'pt-mk-indirect': { alphaPolicy: 'opaqueIndirect' },
  'pt-mk-secondary': { alphaPolicy: 'opaqueSecondary' },
  'pt-wf-shadow': { alphaPolicy: 'opaqueShadow', scheduler: 'wavefront' },
  'pt-wf-indirect': { alphaPolicy: 'opaqueIndirect', scheduler: 'wavefront' },
  'pt-wf-secondary': { alphaPolicy: 'opaqueSecondary', scheduler: 'wavefront' },
  // R2b: the shadow side replaced (indirect rays stay exact), on both schedulers. `roulette` is unbiased (q = 0.25), `classified` exact, the rest biased.
  'pt-mk-roulette': { alphaShadow: 'roulette' },
  'pt-mk-roulette10': { alphaShadow: 'roulette', alphaRoulette: 0.1 },
  'pt-mk-roulette50': { alphaShadow: 'roulette', alphaRoulette: 0.5 },
  'pt-mk-coverage': { alphaShadow: 'coverage' },
  'pt-mk-stochastic': { alphaShadow: 'stochastic' },
  'pt-mk-firstk': { alphaShadow: 'firstK', alphaFirstK: 1 },
  'pt-mk-firstk2': { alphaShadow: 'firstK', alphaFirstK: 2 },
  'pt-mk-classified': { alphaShadow: 'classified' },
  'pt-mk-transmit': { alphaShadow: 'transmit' },
  'pt-mk-transmit0': { alphaShadow: 'transmit', alphaTransmit: 0 },
  'pt-mk-transmit1': { alphaShadow: 'transmit', alphaTransmit: 1 },
  'pt-wf-roulette': { alphaShadow: 'roulette', scheduler: 'wavefront' },
  'pt-wf-roulette10': { alphaShadow: 'roulette', alphaRoulette: 0.1, scheduler: 'wavefront' },
  'pt-wf-roulette50': { alphaShadow: 'roulette', alphaRoulette: 0.5, scheduler: 'wavefront' },
  'pt-wf-coverage': { alphaShadow: 'coverage', scheduler: 'wavefront' },
  'pt-wf-stochastic': { alphaShadow: 'stochastic', scheduler: 'wavefront' },
  'pt-wf-firstk': { alphaShadow: 'firstK', alphaFirstK: 1, scheduler: 'wavefront' },
  'pt-wf-firstk2': { alphaShadow: 'firstK', alphaFirstK: 2, scheduler: 'wavefront' },
  'pt-wf-classified': { alphaShadow: 'classified', scheduler: 'wavefront' },
  'pt-wf-transmit': { alphaShadow: 'transmit', scheduler: 'wavefront' },
  'pt-wf-transmit0': { alphaShadow: 'transmit', alphaTransmit: 0, scheduler: 'wavefront' },
  'pt-wf-transmit1': { alphaShadow: 'transmit', alphaTransmit: 1, scheduler: 'wavefront' },
} as const;

/** V-buffer primaries (P3.6): the same adapter with `primary: 'vbuffer'` (a bench rasteriser writes the V-buffer each sample), so `matrix.ts --interleave` can A/B it against traced primaries. */
const VBUFFER_PRESETS = {
  'pt-mk-vbuffer': { primary: 'vbuffer' },
  'pt-wf-vbuffer': { primary: 'vbuffer', scheduler: 'wavefront' },
} as const;

/** Scene copy packing (P3.11): the same adapter with the scene copy bound as ONE storage buffer, so `matrix.ts --interleave` can A/B it against `pt-megakernel` / `pt-wavefront` (split). */
const PACKED_PRESETS = {
  'pt-mk-packed': { scenePacking: 'packed' },
  'pt-wf-packed': { scenePacking: 'packed', scheduler: 'wavefront' },
} as const;

/** Chunked scene copy data (P1.4e): the packed scene copy with the data in chunks of 2^21 words (8 MiB; Sponza K = 3, Cornell K = 1), to A/B against `pt-megakernel` / `pt-wavefront` (V515's per-word chunk pick costs a switch per data word). */
const CHUNK_PRESETS = {
  'pt-mk-chunk': { sceneChunkLog2: 21 },
  'pt-wf-chunk': { sceneChunkLog2: 21, scheduler: 'wavefront' },
} as const;

/** Layered-BSDF presets (P2.32b): the stochastic walk and the albedo layering (internal base) without (`none`) / with the fitted correction (the library default since D32 is `texture`), so `matrix.ts --interleave` can A/B them in one run. */
const LAYERING_PRESETS = {
  'pt-mk-lay-stoch': { layering: 'stochastic' },
  'pt-mk-lay-int': { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none' },
  'pt-mk-lay-lut': { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'lut' },
  'pt-mk-lay-tex': { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'texture' },
  'pt-wf-lay-int': { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none', scheduler: 'wavefront' },
  'pt-wf-lay-lut': { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'lut', scheduler: 'wavefront' },
  'pt-wf-lay-tex': { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'texture', scheduler: 'wavefront' },
} as const;

export interface AdapterOptions {
  /** three-gpu-pathtracer frame budget (path steps per renderSample call). */
  frameBudget?: number;
  /** three-gpu-pathtracer: how emissive quads are lit, `rect` (default) or `mesh`. */
  emitters?: 'rect' | 'mesh';
  /** maxBounces override for the renderer (calibration). */
  bounces?: number;
  /** three-gpu-pathtracer: event-loop yield interval of the timed loop, ms (default 50, 0 = off; V550). */
  yieldMs?: number;
  /** three-gpu-pathtracer: record GPU pass timestamps in the timed pass (V551). */
  gpuTimestamps?: boolean;
  /** mutracer experiment switches (page args `mt_candidates`, `mt_sampler`, `mt_bevel`, `mt_dispersion`, `mt_offset`). */
  mutracer?: import('./mutracer/index.ts').MutracerSettings;
  /** pt-megakernel settings (page args `pt_*`). */
  pt?: import('./pt-megakernel/index.ts').PtAdapterSettings;
}

export async function createAdapter(id: string, options: AdapterOptions = {}): Promise<RendererAdapter> {
  switch (id) {
    case 'tgpt-wavefront':
      return (await import('./tgpt-wavefront/index.ts')).createTgptWavefront(options);
    case 'tgpt-megakernel':
      return (await import('./tgpt-megakernel/index.ts')).createTgptMegakernel(options);
    case 'mutracer':
      return (await import('./mutracer/index.ts')).createMutracer(options.bounces, options.mutracer);
    case 'pt-megakernel':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel(options.pt);
    case 'pt-wavefront':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...options.pt, scheduler: 'wavefront' });
    case 'pt-wf-refill':
    case 'pt-wf-batch':
    case 'pt-wf-refill-l2':
    case 'pt-wf-refill-l4':
    case 'pt-wf-batch-l2':
    case 'pt-wf-sg':
    case 'pt-wf-sort-mat':
    case 'pt-wf-sort-oct':
    case 'pt-wf-sort-both':
    case 'pt-wf-refill-sg':
    case 'pt-wf-ordered':
    case 'pt-wf-ordered-sg':
    case 'pt-wf-ordered-l2':
    case 'pt-wf-ordered-l4':
    case 'pt-wf-primary':
    case 'pt-wf-primary-sg':
    case 'pt-wf-primary-l2':
    case 'pt-wf-refill-lod':
    case 'pt-wf-ordered-lod':
    case 'pt-auto':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...WAVEFRONT_PRESETS[id], ...options.pt, scheduler: 'wavefront' }, id);
    case 'pt-mk-shadow':
    case 'pt-mk-indirect':
    case 'pt-mk-secondary':
    case 'pt-wf-shadow':
    case 'pt-wf-indirect':
    case 'pt-wf-secondary':
    case 'pt-mk-transmit':
    case 'pt-mk-transmit0':
    case 'pt-mk-transmit1':
    case 'pt-wf-transmit':
    case 'pt-wf-transmit0':
    case 'pt-wf-transmit1':
    case 'pt-mk-roulette':
    case 'pt-mk-roulette10':
    case 'pt-mk-roulette50':
    case 'pt-mk-coverage':
    case 'pt-mk-stochastic':
    case 'pt-mk-firstk':
    case 'pt-mk-firstk2':
    case 'pt-mk-classified':
    case 'pt-wf-roulette':
    case 'pt-wf-roulette10':
    case 'pt-wf-roulette50':
    case 'pt-wf-coverage':
    case 'pt-wf-stochastic':
    case 'pt-wf-firstk':
    case 'pt-wf-firstk2':
    case 'pt-wf-classified':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...ALPHA_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-packed':
    case 'pt-wf-packed':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...PACKED_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-chunk':
    case 'pt-wf-chunk':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...CHUNK_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-lay-stoch':
    case 'pt-mk-lay-int':
    case 'pt-mk-lay-lut':
    case 'pt-mk-lay-tex':
    case 'pt-wf-lay-int':
    case 'pt-wf-lay-lut':
    case 'pt-wf-lay-tex':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...LAYERING_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-vbuffer':
    case 'pt-wf-vbuffer':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...VBUFFER_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-lod':
    case 'pt-wf-lod':
    case 'pt-mk-lod-corr':
    case 'pt-wf-lod-corr':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...LOD_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-nf':
    case 'pt-mk-clamp':
    case 'pt-mk-clamp-ind':
    case 'pt-mk-tame':
    case 'pt-wf-nf':
    case 'pt-wf-clamp':
    case 'pt-wf-clamp-ind':
    case 'pt-wf-tame':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...POLICY_PRESETS[id], ...options.pt }, id);
    case 'pt-mk-env-alias2d':
    case 'pt-mk-env-aliashier':
    case 'pt-wf-env-alias2d':
    case 'pt-wf-env-aliashier':
      return (await import('./pt-megakernel/index.ts')).createPtMegakernel({ ...ENV_SAMPLER_PRESETS[id], ...options.pt }, id);
    default:
      throw new Error(`unknown renderer "${id}" (have: ${[...ADAPTER_IDS, ...OWN_ADAPTER_IDS].join(', ')})`);
  }
}

/** Why this renderer cannot render the scene exactly, or null when it can. Unsupported scenes are skipped, not faked. */
export function unsupportedReason(features: FeatureSupport, scene: SceneDesc): string | null {
  const reasons: string[] = [];
  for (const [name, material] of Object.entries(scene.materials)) {
    if (!features.materials.includes(material.type)) reasons.push(`material "${name}" (${material.type}) is not exact in this renderer`);
    else {
      const why = features.materialUnsupported?.(material);
      if (why) reasons.push(`material "${name}": ${why}`);
    }
  }
  if ((scene.media && Object.keys(scene.media).length > 0 || scene.meshes.some((mesh) => mesh.medium)) && !features.media) reasons.push('participating media unsupported');
  if (Object.keys(scene.textures ?? {}).length > 0 && !features.textures) reasons.push('image textures unsupported');
  if (scene.meshes.some((mesh) => mesh.emission) && !features.emissiveMeshes) reasons.push('emissive meshes unsupported');
  if ((scene.lights ?? []).some((l) => l.type === 'directional') && !features.directionalLight) reasons.push('directional lights unsupported');
  if ((scene.lights ?? []).some((l) => l.type !== 'directional') && !features.punctualLight) reasons.push('point and spot lights unsupported');
  if (features.fileGeometry === false && scene.meshes.some((mesh) => mesh.geometry.type === 'file')) reasons.push('file geometry (external mesh) is not loaded by this renderer yet');
  const env = scene.environment;
  if (env && !features.environment.includes(env.type)) reasons.push(`${env.type} environment unsupported`);
  return reasons.length > 0 ? reasons.join('; ') : null;
}
