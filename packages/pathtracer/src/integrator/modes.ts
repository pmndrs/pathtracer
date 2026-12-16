/**
 * Mode presets (P4.1, spec section 7): `mode: 'reference' | 'preview' | 'realtime'` resolves to integrator settings. Explicit options win over a preset:
 * a key the caller set (not `undefined`) is never replaced, so `{ mode: 'realtime', integrator: { materialLod: 'full' } }` keeps full materials.
 *
 * Every preset entry carries its status in `PT_MODE_NOTES`: a measured cost or benefit (with the TASKS / DIVERGES row that holds the numbers) or "pending A/B". A speed setting
 * that is BIASED says so; the `reference` preset is today's defaults: exact everything, Owen-Sobol, accumulation, the scene's own depth.
 *
 *  - `reference`: nothing changes (documented explicitly so a page can print what a mode means).
 *  - `preview`: progressive but cheap: D31 cutouts (exact indirect, `transmit` shadows; `alphaPolicy: 'opaqueShadow'` is the max-speed opt-in), reduced secondary materials, cone texture LOD, AOVs for OIDN (P4.7 builds the pipeline), a shallow depth.
 *  - `realtime`: 1 spp frames for the temporal filter (P4.5): everything of `preview` plus per-frame outputs (`frame`), the blue-noise sampler when the texture is given, 2 bounces.
 *
 * The preset also names what the CALLER must do outside the kernel (`scenePacking` must be the same for `uploadSceneCopy` and the kernel, so `create` never changes it:
 * read `ptModePreset(mode).scenePacking` for both).
 */
import type { PtLayeredOptions } from '../bsdf/layered.ts';
import type { SceneCopyPacking } from '@pmndrs/raytracer';
import type { PtIntegratorOptions } from './integrator-wgsl.ts';
import { ptMediaGridCount, ptResolveMajorantAuto, type PtVolumeOptions } from '../volume/volume.ts';

export type PtMode = 'reference' | 'preview' | 'realtime';
export const PT_MODES: readonly PtMode[] = ['reference', 'preview', 'realtime'];

export interface PtModePreset {
  mode: PtMode;
  /** Integrator settings the mode sets (keys the caller left `undefined`). */
  integrator: PtIntegratorOptions;
  /** Layering of OpenPBR layered materials (merged into `integrator.materials.layered` where the caller left a field undefined). */
  layered: Pick<PtLayeredOptions, 'layering' | 'albedoBase' | 'albedoCorrection'> | null;
  /** D37: `materials.reducedCorrection` the mode sets on a layered table (the reduced secondary vertices follow the full material's albedo correction); null = the library default ('none'). */
  reducedCorrection: 'match' | null;
  /** The path limits the mode suggests (`pt.setLimits`; a scene's own depth stays for `reference`, hence null). */
  limits: { maxDepth: number; rrStartDepth: number; textureConeScale?: number; /** V5.3: cap of medium scatter events per path, for a scene with media (needs `volumes.separateDepth`, which the preset turns on); surfaces keep `maxDepth`. */ maxVolumeDepth?: number } | null;
  /** V5.3: media options the mode sets on a scene that has `integrator.volumes` (see `ptApplyMode` for the guards that keep refused combinations out). */
  volumes: Pick<PtVolumeOptions, 'trRoulette' | 'forcedNee' | 'equiangular' | 'forcedGrid' | 'separateDepth' | 'densityFilter'> | null;
  /** The scene copy binding the mode wants. Pass it to `uploadSceneCopy({ packing })` AND to the kernel's `scenePacking`; `create` does not apply it (a mismatch throws in `setScene`). */
  scenePacking: SceneCopyPacking | null;
}

/** Status of each preset entry: what is measured, what is pending. Key = `<mode>.<entry>`. */
export const PT_MODE_NOTES: Readonly<Record<string, string>> = {
  'reference.*': 'today\'s defaults: exact cutouts, full materials, Owen-Sobol, accumulation; the gates run here',
  'preview.alphaPolicy': 'exact + alphaShadow transmit (D31, refines D27; R2b): indirect hits keep the exact cutout loop, cutout shadows cost about the solid walk and read within 0.2% of exact (calibrated beta 0.45); the cutout cards must be in instances with mask `alphaMixedMask` (bench adapter: automatic; library callers set `instance.mask`, else the shadows are the solid walk\'s -12%); provisional: shadow-ray saving kept 70-90% (megakernel foliage-mask 0.81 of exact time vs solid 0.76, wavefront 0.92 vs 0.89), quiet pass to confirm',
  'preview.alphaShadow': 'transmit: see alphaPolicy above (D31); needs the cutout cards in `alphaMixedMask` instances and turns the walk\'s ray masks on (`ptNeedsRayMasks`)',
  'preview.alphaTransmit': '0.45: the calibrated beta of the three foliage scenes (0.446-0.459; foliage-mask-dense 0.323); the mean image is linear in beta',
  'preview.cutoutsMaxSpeed': 'opt in with `integrator: { alphaPolicy: \'opaqueShadow\' }` (the preset then keeps `alphaShadow` at \'policy\'): solid shadow rays, exact indirect; fastest (foliage-mask 0.76 megakernel / 0.89 wavefront of the exact time) but BIASED -5..-17% on card scenes (D27 / D31). `opaqueSecondary` buys nothing over it (V147)',
  'preview.materialLod': 'secondary from depth 1: R1; furnace within about 1%, kernel -6..-19% on the wavefront; timing in the QUIET-PASS queue; pending A/B against full (R9)',
  'preview.textureLod': 'cone, scale 1 (a full-pixel footprint at 1 spp, pbrt-v4 uses max(1/8, 1/sqrt(spp))): pending A/B (R9)',
  'preview.aovs': 'albedo + normal + viewZ for OIDN on the converged-ish frame (P2.34); the OIDN-small pipeline is P4.7',
  'preview.reducedCorrection': 'match (D37, V710; #118, R1.v): the reduced adapter multiplies its Lambert base by the full albedo layering\'s fitted correction, so reduced secondary vertices stop reading up to +40% bright on a layered material (furnaces within 0.1%); text changes only where a layered table meets `materialLod: \'secondary\'`; the library default outside the presets stays \'none\'',
  'preview.limits': 'maxDepth 4, Russian roulette from vertex 3 (`rrStartDepth` 3; D46, P2.13, V919: Cornell 3.6x faster at `rrStartDepth` 4 for 1.6x relMSE at 1024 spp, the equal-error time is the open QUIET-PASS row; provisional, best evidence). `reference` stays on no roulette (pbrt / Mitsuba agreement), `realtime` on a depth cap (R3: the cap wins at equal spp after the denoiser)',
  'preview.layered': 'D24 + D32: albedo layering, internal base, albedoCorrection texture (P2.32b: furnace <= 1.003, within 4% of the walk on the Tier 1 class B scenes); these are the library defaults since D32, the preset states them',
  'preview.volumes': 'V5.3 (media scenes only; every entry is an explicit caller value away from being off): trRoulette (grid media; unbiased, V1.1; a default in every mode since D44, so the preset only restates it), forcedNee + equiangular (megakernel, homogeneous media, no `outputs`, `nee` on; unbiased, V305 / V309), forcedGrid (D40, V744: grid media, only when the scene has point or spot lights (`integrator.punctual`), both schedulers; equal-time A/B in the QUIET-PASS queue; the density proposal stays opt-in), densityFilter hardware (grid media only when `volumeGrid.format` is r16float / r8unorm; 8-bit filter weights, not bit-equal to manual), separateDepth (the cap below). Timings are provisional (QUIET-PASS); bias table in volumes.md 5b',
  'preview.maxVolumeDepth': 'D38 / #15: 256 for every medium; `PT_PREVIEW_WHITE_MEDIUM_CAP` (media with albedo >= 0.999, `ptModeMaxVolumeDepth`) is also 256 until the quiet pass times it (converged-referenced: cap 256 -6.9%, 1024 -1.9% on the g0.8 albedo-1 tau-200 sphere, 1024 costs 3.7x the time per sample, best effort; a caller raises it with `setLimits`). 256 scatters per path with surfaces at their own `maxDepth` (V303, V5.3 A/B at 256 spp, provisional load 9-12): BIASED dark on thick high-albedo clouds: sphere g 0.85 albedo 0.99 t 50 -0.20% (same as 512), sphere g 0.8 albedo 1 t 200 -2.96% (64: -4.31% / -11.99%, 128: -0.61% / -6.84%); grid cloud and Cornell smoke (scene depth <= 40) unaffected. A caller\'s `setLimits` decides; the preset only names it (`ptModePreset(\'preview\').limits.maxVolumeDepth`; the bench adapter applies it unless `pt_maxvoldepth` is given)',
  'preview.scenePacking': 'packed: P3.11, one storage buffer less in every kernel, per-pixel identical images; the library default since D32 (provisional: Sponza a wash, Cornell megakernel +2%; the optional quiet pass confirms)',
  'realtime.alphaPolicy': 'as preview (D31: exact + transmit; max speed `alphaPolicy: \'opaqueShadow\'`)',
  'realtime.alphaShadow': 'as preview (D31)',
  'realtime.alphaTransmit': 'as preview (D31)',
  'realtime.materialLod': 'as preview (R1)',
  'realtime.textureLod': 'as preview',
  'realtime.layered': 'as preview (D24 + P2.32b)',
  'realtime.reducedCorrection': 'as preview (D37)',
  'realtime.scenePacking': 'as preview',
  'realtime.sampler': 'bluenoise (P4.1, V120): the passed texture, else the one shipped in the package (`loadBlueNoise`, S10). A/B in `realtime-check` (TASKS P4.1); both schedulers since P4.1b (V210)',
  'realtime.frame': 'per-frame outputs for the temporal filter (P4.1, V122); both schedulers since P4.1b (the wavefront: plain scheduler only, planes in the accumulator tail, V211); costs 7 planes of vec4 per pixel of write bandwidth (the 7th is the emission plane, P4.5a, V200); not timed yet (QUIET-PASS)',
  'realtime.restir': 'opt-in (`integrator.restir`), D32: when on, `unbiased` (no initial visibility), M 8, temporal, spatial 2 random are the library defaults, and the realtime preset adds `sharedHit` (megakernel, trace primaries, positions in the layout: -5.8% frame on Sponza 1280x720); pays on many-light scenes only (1.9-2.8x relMSE, -28% FLIP at +13..30% frame time), a sun + sky scene gains nothing',
  'realtime.scheduler': 'D32: `ptwfAutoPolicy({ ..., frame: true, triangles, kernelBytes })` is the recommended scheduler choice: wavefront for big scenes (>= 100k triangles, >= 2^17 pixels) or a megakernel over the ~50 KB DXC class, else megakernel',
  'realtime.volumes': 'none added (V5.3): frame + volumes compiles on the megakernel since V5.1c (first-vertex scatter = diffuse class), not on the wavefront; `volumes.outputs` + frame throws; the kernel is 51-53 KB (over the DXC class). Media speed options for realtime are not measured',
  'realtime.frameMedia': 'V7.5 (media scenes, megakernel, `frame` with the emission plane, no `volumes.outputs`): the camera ray\'s single scattering goes to plane 6 and the guide planes come from the first solid surface behind it (a medium-aware albedo of 1); the chain accumulates plane 6 itself (`emissionTemporal`, bench session default). A/B in TASKS V7.4 / V7.5: split relMSE 0.021 against 6.6 for SVGF on everything (fog, frame 4)',
  'realtime.limits': 'maxDepth 2, no Russian roulette (a depth cap is the real-time termination; R3 compares RR / throughput / cache termination after the denoiser): pending A/B',
};

const LAYERED = { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'texture' } as const;

const PRESETS: Record<PtMode, PtModePreset> = {
  reference: { mode: 'reference', integrator: {}, layered: null, reducedCorrection: null, limits: null, volumes: null, scenePacking: null },
  preview: {
    mode: 'preview',
    integrator: { alphaPolicy: 'exact', alphaShadow: 'transmit', alphaTransmit: 0.45, materialLod: 'secondary', textureLod: 'cone', aovs: true },
    layered: LAYERED,
    reducedCorrection: 'match',
    limits: { maxDepth: 4, rrStartDepth: 3, textureConeScale: 1, maxVolumeDepth: 256 },
    volumes: { trRoulette: true, forcedNee: true, equiangular: true, forcedGrid: true, separateDepth: true },
    scenePacking: 'packed',
  },
  realtime: {
    mode: 'realtime',
    integrator: { alphaPolicy: 'exact', alphaShadow: 'transmit', alphaTransmit: 0.45, materialLod: 'secondary', textureLod: 'cone', frame: true },
    layered: LAYERED,
    reducedCorrection: 'match',
    limits: { maxDepth: 2, rrStartDepth: 0, textureConeScale: 1 },
    volumes: null,
    scenePacking: 'packed',
  },
};

export function ptModePreset(mode: PtMode): PtModePreset {
  const p = PRESETS[mode];
  if (!p) throw new RangeError(`unknown mode '${String(mode)}' (reference | preview | realtime)`);
  return p;
}

/** The notes of one mode (`reference.*` for the reference mode), in table order. */
export function ptModeNotes(mode: PtMode): Array<[string, string]> {
  return Object.entries(PT_MODE_NOTES).filter(([k]) => k.startsWith(`${mode}.`));
}

/** D38 / issue #15: the `preview` scatter cap for media whose every channel has albedo >= 0.999 (white clouds, where the 256 cap darkens most: -6.9% against the converged value on a g 0.8 / albedo 1 / tau 200 sphere, -1.9% at 1024, at 3.7x the time per sample). Kept at 256 until the QUIET-PASS row decides; the rule stays so raising it is one constant. */
export const PT_PREVIEW_WHITE_MEDIUM_CAP = 256;
export const PT_WHITE_ALBEDO = 0.999;

/**
 * The medium scatter cap a mode starts with (`limits.maxVolumeDepth`) for a scene with these media, or undefined (no mode cap). `preview`: 256, or `PT_PREVIEW_WHITE_MEDIUM_CAP` (also 256 for now) when every medium is white (albedo >= 0.999 in all channels).
 * Only meaningful with `volumes.separateDepth` (the preview preset turns it on); a later `setLimits` replaces it.
 */
export function ptModeMaxVolumeDepth(mode: PtMode | undefined, volumes: PtVolumeOptions | null | undefined): number | undefined {
  const cap = mode ? ptModePreset(mode).limits?.maxVolumeDepth : undefined;
  if (cap === undefined || !volumes?.separateDepth) return cap;
  if (mode === 'preview' && volumes.media.length > 0 && volumes.media.every((m) => m.albedo.every((a) => a >= PT_WHITE_ALBEDO))) return Math.max(cap, PT_PREVIEW_WHITE_MEDIUM_CAP);
  return cap;
}

export interface PtModeOptions {
  mode?: PtMode;
  integrator?: PtIntegratorOptions;
  /** Blue-noise texture handed to the kernel (default: the package's `gf-vec2-64`, loaded by `create`). */
  blueNoise?: unknown;
}

/**
 * The options with the mode's integrator settings filled in under the caller's own (`undefined` keys only). Both schedulers take the same preset since P4.1b (the wavefront used to drop
 * `bluenoise` and `frame`; `scheduler` is kept for callers and for a future scheduler-specific entry). A scene without OpenPBR layered materials is untouched by `layered`. Returns the
 * same object when there is no mode.
 */
export function ptApplyMode<T extends PtModeOptions>(options: T, scheduler: 'megakernel' | 'wavefront' = 'megakernel'): T & { integrator?: PtIntegratorOptions } {
  // D45: a default `majorant: 'auto'` is resolved here too (idempotent with the call in `create`), so a caller that builds a kernel text from the applied options never meets 'auto'.
  return ptResolveMajorantAuto(ptApplyMediaDefaults(ptApplyModePreset(options, scheduler), scheduler) as never) as never;
}

/**
 * Media defaults that do not depend on a mode: D38 (homogeneous media, `ptApplyHomogeneousDefaults`) and D44 / D45 (grid media, `ptApplyGridDefaults`). Returns the same object when nothing changes.
 */
export function ptApplyMediaDefaults<T extends { integrator?: PtIntegratorOptions }>(options: T, scheduler: 'megakernel' | 'wavefront' = 'megakernel'): T {
  return ptApplyGridDefaults(ptApplyHomogeneousDefaults(options, scheduler));
}

/**
 * D44 (issue #14) and D45 (issue #13), provisional on the best evidence (the quiet pass confirms or reopens them): GRID media get ratio-tracking roulette (`trRoulette`) and the cost-rule grid majorant
 * (`majorant: 'auto'` + `majorantAuto: { by: 'cost' }`, resolved once by `ptResolveMajorantAuto` in `create`) in every mode. A caller's explicit value wins, `trRoulette: false` and `majorant: 'global'`
 * included; an explicit `majorantAuto` keeps its criterion. Homogeneous and height media are unchanged. The majorant default is skipped (stays 'global', never a throw) for the combinations that have no
 * brick walk: a NanoVDB grid source, VSPG guiding, an emitting grid medium and several grids through the atlas; with no grid data at `create` the resolver itself answers 'global'.
 */
export function ptApplyGridDefaults<T extends { integrator?: PtIntegratorOptions }>(options: T): T {
  const vol = options.integrator?.volumes;
  if (!vol || !vol.media.some((m) => m.grid)) return options;
  const patch: Record<string, unknown> = {};
  if (vol.trRoulette === undefined) patch.trRoulette = true;
  const brickable = vol.gridSource !== 'nanovdb' && vol.guiding !== 'vspg' && !vol.media.some((m) => m.grid && m.emission?.some((e) => e > 0)) && !(vol.gridLayout === 'atlas' && ptMediaGridCount(vol.media) > 1);
  if (vol.majorant === undefined && brickable) {
    patch.majorant = 'auto';
    if (vol.majorantAuto === undefined) patch.majorantAuto = { by: 'cost' };
  }
  if (Object.keys(patch).length === 0) return options;
  return { ...options, integrator: { ...options.integrator, volumes: { ...vol, ...patch } } } as T;
}

/**
 * D38 (V720, issue #26 option B): forced in-scatter NEE + equiangular distance sampling are ON by default for homogeneous media, in every mode (the `preview` preset already did this).
 * Only where the kernel accepts them and the pair has been checked: both schedulers (V802: the wavefront runs them in its intersect kernel, V741; it also refuses them with sampler 'bluenoise', which the defaults then skip there), `nee` not off, no height medium, no `volumes.outputs`,
 * not combined with `frame` (real-time frames), `spectral` or `mediumStack` (unmeasured). A caller's explicit value (even `false`) always wins; an explicit `forcedNee: false` also keeps
 * `equiangular` off (it implies forced). `marchSamples` stays 1. Returns the same object when nothing changes.
 */
function ptApplyHomogeneousDefaults<T extends { integrator?: PtIntegratorOptions }>(options: T, scheduler: 'megakernel' | 'wavefront'): T {
  const integrator = options.integrator;
  const vol = integrator?.volumes;
  if (!integrator || !vol) return options;
  if (scheduler === 'wavefront' && integrator.sampler === 'bluenoise') return options; // V741: the intersect kernel has no blue-noise binding
  const homogeneous = vol.media.some((m) => !m.grid && !m.height) && !vol.media.some((m) => m.height);
  if (!homogeneous || vol.outputs || integrator.nee === false || integrator.frame || integrator.spectral || vol.mediumStack) return options;
  const forced = vol.forcedNee === undefined;
  const equi = vol.equiangular === undefined && vol.forcedNee !== false;
  if (!forced && !equi) return options;
  const volumes = { ...vol, ...(forced ? { forcedNee: true } : {}), ...(equi ? { equiangular: true } : {}) };
  return { ...options, integrator: { ...integrator, volumes } };
}

function ptApplyModePreset<T extends PtModeOptions>(options: T, scheduler: 'megakernel' | 'wavefront'): T & { integrator?: PtIntegratorOptions } {
  if (!options.mode) return options;
  const preset = ptModePreset(options.mode);
  const merged: Record<string, unknown> = { ...(options.integrator ?? {}) };
  const set = (key: string, value: unknown): void => {
    if (merged[key] === undefined) merged[key] = value;
  };
  // D31 max-speed opt-in: a caller who asks for a solid-shadow policy gets that policy's shadows, not the preset's `transmit` override.
  const solidPolicy = merged.alphaPolicy !== undefined && merged.alphaPolicy !== 'exact';
  for (const [key, value] of Object.entries(preset.integrator)) {
    if (solidPolicy && (key === 'alphaShadow' || key === 'alphaTransmit')) continue;
    set(key, value);
  }
  // P4.2e: the ReSTIR passes bind the blue-noise texture too, so `restir` no longer falls back to Owen-Sobol (megakernel only, as before).
  // P4.1b: the wavefront runs the blue-noise sampler and the frame outputs too (plain scheduler: `integrator.frame` throws with refill), so the scheduler no longer changes the preset.
  // S10: the kernels load the blue-noise texture shipped in @pmndrs/raytracer when none is passed (`loadBlueNoise`), so the preset no longer falls back to Owen-Sobol.
  if (options.mode === 'realtime') set('sampler', 'bluenoise');
  // D32: with ReSTIR on, the realtime preset shares the primary hit (one camera-ray trace per frame instead of two: x0.942 on Sponza 1280x720, TASKS P4.2c). Megakernel, trace-mode primaries and a
  // surface layout with positions only (the wavefront and the V-buffer path throw or ignore it); a caller's explicit `sharedHit` (even false) wins. Not with media (V750): `ptRestirVolumeUnsupported` refuses `sharedHit` there, so the preset would produce a refused combination.
  const restir = merged.restir as { sharedHit?: boolean } | null | undefined;
  const layout = (options as { layout?: { positions?: boolean } }).layout;
  if (options.mode === 'realtime' && restir && typeof restir === 'object' && restir.sharedHit === undefined && scheduler === 'megakernel' && (merged.primary ?? 'trace') === 'trace' && layout?.positions && !merged.volumes) merged.restir = { ...restir, sharedHit: true };
  // V5.3: media. Only `preview` carries media options. `realtime` adds none (V5.1c: frame + volumes runs on the MEGAKERNEL only, the wavefront still refuses it; that kernel is 51-53 KB, over the ~50 KB DXC class), so a realtime scene's `volumes` pass through unchanged. Each option is added only where the kernel accepts it, so the preset never produces a refused combination.
  const vol = merged.volumes as PtVolumeOptions | null | undefined;
  if (vol && preset.volumes) {
    const v: Record<string, unknown> = { ...vol };
    const setv = (key: string, value: unknown): void => {
      if (v[key] === undefined) v[key] = value;
    };
    const hasGrid = vol.media.some((m) => m.grid);
    const homogeneous = vol.media.some((m) => !m.grid && !m.height) && !vol.media.some((m) => m.height);
    if (preset.volumes.trRoulette && hasGrid) setv('trRoulette', true);
    if (preset.volumes.separateDepth) setv('separateDepth', true);
    // forced / equiangular: megakernel only, homogeneous media, `nee` on, no outputs (their order split would miss the forced estimates).
    if (scheduler === 'megakernel' && homogeneous && !vol.outputs && merged.nee !== false) {
      if (preset.volumes.forcedNee) setv('forcedNee', true);
      if (preset.volumes.equiangular) setv('equiangular', true);
    }
    // D40 (V744): grid media take the forced in-scatter estimate (`forcedGrid`, V4.4, with equiangular distances) in `preview` only when the scene has point or spot lights (`integrator.punctual`): a delta light
    // is what a free-flight collision samples worst (a lamp over an empty stretch), and what the forced estimate fixes. Both schedulers since V741 (the wavefront runs it in the intersect kernel). Not with
    // height media, `outputs`, spectral, frame planes, the blue-noise sampler, VSPG or `nee` off (the combinations the kernels refuse); a caller's explicit value wins; `reference` never.
    const gridForced = hasGrid && !vol.media.some((m) => m.height) && !vol.outputs && !merged.spectral && !merged.frame && merged.sampler !== 'bluenoise' && merged.nee !== false && vol.guiding !== 'vspg' && merged.punctual === true;
    if (gridForced && preset.volumes.forcedGrid) {
      setv('forcedNee', true);
      setv('equiangular', true);
      setv('forcedGrid', true);
    }
    // Hardware density filtering only with a grid format the device always filters (r32float needs `float32-filterable`: the caller opts in).
    const gridFormat = (options as { volumeGrid?: { format?: string } }).volumeGrid?.format;
    if (hasGrid && (gridFormat === 'r16float' || gridFormat === 'r8unorm')) setv('densityFilter', 'hardware');
    merged.volumes = v as unknown as PtVolumeOptions;
    // AOVs and volume outputs share the accumulator tail (refused together); the reduced secondary material kernel has no scatter vertex on the wavefront.
    if (vol.outputs && merged.aovs === true && (options.integrator as PtIntegratorOptions | undefined)?.aovs === undefined) merged.aovs = false;
    if (scheduler === 'wavefront' && (options.integrator as PtIntegratorOptions | undefined)?.materialLod === undefined) merged.materialLod = 'full';
  }
  // V7.5: real-time frames of a scene with media split the camera ray's single scattering off the denoised planes (plane 6, `frameMedia`; the guides then come from the first solid surface, so SVGF keeps its
  // history). Megakernel only, and only where the kernel accepts it (frame + the emission plane, no `outputs`); an explicit caller value (even false) wins.
  if (options.mode === 'realtime' && scheduler === 'megakernel' && merged.volumes && merged.frame && merged.frameEmission !== 'none' && !(merged.volumes as PtVolumeOptions).outputs) set('frameMedia', true);
  // V830: the wavefront has no frameMedia (its frame planes use the first scatter point as guide, V5.1d); since V760 the resolved default is ON, so the preset says false there (a caller's value still wins and the wavefront then throws).
  if (options.mode === 'realtime' && scheduler === 'wavefront' && merged.volumes && merged.frame) set('frameMedia', false);
  const materials = merged.materials as { features: { layered?: boolean }; layered?: Record<string, unknown> } | null | undefined;
  if (preset.layered && materials?.features.layered) {
    const layered: Record<string, unknown> = { ...(materials.layered ?? {}) };
    for (const [k, v] of Object.entries(preset.layered)) if (layered[k] === undefined) layered[k] = v;
    merged.materials = { ...materials, layered };
    // D37 (V710): the reduced adapter's base follows the full albedo layering's fitted correction (a caller's `reducedCorrection`, even 'none', wins). It changes text only where a layered table meets the reduced adapter.
    if (preset.reducedCorrection && (materials as { reducedCorrection?: unknown }).reducedCorrection === undefined) (merged.materials as Record<string, unknown>).reducedCorrection = preset.reducedCorrection;
  }
  return { ...options, integrator: merged as PtIntegratorOptions } as T & { integrator?: PtIntegratorOptions };
}
