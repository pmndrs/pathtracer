/**
 * Host side of the megakernel path tracer (P2.4): kernel generation, pipeline, accumulation buffer, per-pass dispatch.
 *
 *     const pt = await PtMegakernel.create(device, caps, { format, layout: copy.layout, integrator: { sampler: 'owen-sobol' } });
 *     pt.setScene(traceBuffers, sceneCopyBuffers);                          // bvh walk buffers + the scene copy
 *     pt.setFilm(width, height); pt.setCamera(cameraDesc);
 *     pt.setLimits({ maxDepth: 8, rrStartDepth: 4 });                       // pbrt semantics; rrStartDepth omitted = no RR
 *     pt.encode(encoder, 16);                                               // 16 sample passes, one dispatch each
 *     const image = await pt.readImage();                                   // accum / samples, outside any timed region
 *
 * One dispatch per sample pass, so no single dispatch outlives a GPU watchdog and a pass is the unit of progress. Each pass
 * gets its own record in a ring of uniform slots (dynamic offsets): `queue.writeBuffer` is ordered with `submit`, so a slot
 * is never rewritten before the pass that read it ran, as long as no more than `PT_PARAM_SLOTS` passes are outstanding.
 * Accumulation is f32 `array<vec4f>` (sum of radiance, w = samples); `readImage` divides. Nothing here reads back unless you call it.
 *
 * Real-time frames (P4.1, `docs/internal/design/realtime.md`): `mode: 'realtime'` (or `integrator: { frame: true, sampler: 'bluenoise' }` + `blueNoise`) turns a pass into ONE 1 spp frame
 * that overwrites the accumulator and writes the denoiser guides:
 *     const pt = await PtMegakernel.create(device, caps, { format, layout, mode: 'realtime', blueNoise, integrator: { ... } });
 *     pt.setCamera(cam0);  encode(1);  ...  pt.nextFrame(cam1);  pt.encode(encoder, 1);     // the old camera is the previous one (motion)
 *     const { accum, planes } = pt.frameBuffers;                                              // or: const frame = await pt.readFrame();
 */
import { ptTileCompactWgsl, ptTileReduceWgsl, ptTileGrid, ptTileTable, ptTileTailVec4, ptRenderAllocatedTiled, type PtTiledOptions, type PtTiledResult } from './tiles.ts';
import { ptRenderAllocated, ptRenderUntil, type PtAllocatedOptions, type PtAllocatedResult, type PtRenderUntilResult, type PtStopOptions } from './render-until.ts';
import { loadBlueNoise, rtModuleWgsl, rtOwenSobolWgsl, rtApplyScenePacking, DEFAULT_SCENE_PACKING, scenePackingChunks, sceneCopyStorageBuffers, type SceneCopyPacking, rtSceneCopyBindGroupEntries, rtSceneCopyLayoutEntries, rtMinifyWgsl, rtCreateComputePipelineAsync, rtSceneBindGroupEntries, sceneFormatOf, rtTransformWgsl, rtWalkEntries, stripWgslComments, withBindings, rtSetResourceTable, rtUsesResourceTable, rtTextureStorage } from '@pmndrs/raytracer';
import type { RtTripLog, RtWgslBuild } from '@pmndrs/raytracer';
import type { BlueNoiseTexture, Caps, SceneCopyBuffers, SceneFormat, SurfaceLayout, TextureLayout, RtResourceTable } from '@pmndrs/raytracer';
import { ptBsdfAdapterWgsl, ptBsdfReducedWgsl, ptDiffRoughWgsl, ptDiffTransWgsl, ptLayeredDispatchWgsl, ptReducedKernelFeatures } from '../bsdf/adapter.ts';
import { ptBsdfWgsl } from '../bsdf/bsdf-wgsl.ts';
import { ptLayeredWgsl } from '../bsdf/layered-wgsl.ts';
import { PT_LAYER_CORR_BINDING, ptLayerCorrCreateTexture, ptLayerCorrLayoutEntry, ptLayerCorrNeedsTexture } from '../bsdf/layered-correction.ts';
import { ptFuzzTableF32 } from '../bsdf/fuzz.ts';
import { ptFuzzWgsl } from '../bsdf/fuzz-wgsl.ts';
import { ptThinFilmWgsl } from '../bsdf/thinfilm-wgsl.ts';
import { ptCameraBasis, type PtLookAtCamera } from './camera.ts';
import { PT_BLUENOISE_BINDING, ptSamplerWgsl } from './dimensions.ts';
import { ptApplyMode, ptModeMaxVolumeDepth, ptModePreset, type PtMode } from './modes.ts';
import { PT_VBUFFER_BINDING, ptVbufferWgsl } from './vbuffer.ts';
import { ptWarnVolumeCapRisk } from '../volume/cap-risk.ts';
import type { PtVolumeOptions } from '../volume/volume.ts';
import { PT_VOLUME_BINDING, PT_VOLUME_INDIRECTION_BINDING, PT_VOLUME_MAJORANT_BINDING, PT_VOLUME_MEDIA_BINDING, PT_VOLUME_SAMPLER_BINDING, ptVolumeHasGrid, ptVolumeMultiGrid, ptVolumeMediaCompatible, ptVolumeMediaData, ptVolumeNanovdb } from '../volume/volume-wgsl.ts';
import { PtNanovdbSync, type PtNanovdbPool } from '../volume/nanovdb.ts';
import { PT_VOLUME_OUTPUT_VEC4, brickAtlasMemory, buildBrickAtlas, buildBrickAtlasSet, ptMediaGridResolutions, ptVolumeGridWithMajorant, ptResolveMajorantAuto, ptDecodeVolumeOutputs, ptF16Bits, ptR8Bytes, ptTexelBound, type PtVolumeOutputs } from '../volume/volume.ts';
import { PT_SPEC_BINDING } from '../spectral/spectral-wgsl.ts';
import { defaultRgb2SpecTable, rgb2SpecTexture, type Rgb2SpecTable } from '../spectral/rgb2spec.ts';
import { PtRestirPasses, ptRestirUnsupported } from '../restir/restir.ts';
import { PT_RESTIR_HIT_BINDING, PT_RESTIR_SHADE_BINDING } from '../restir/restir-wgsl.ts';
import { PT_RESTIR_GI_SHADE_BINDING } from '../restir/restir-gi-wgsl.ts';
import { PT_TRIP_BINDING, PT_TRIP_LOG_BYTES, ptCheckStorageBuffers, ptDecodeTripLog, ptMergeTripLogs, ptTripFlushWgsl, ptTripLogDeclWgsl } from './trip-log.ts';
import { PT_PARAMS_BYTES, PT_WORKGROUP, ptIntegratorWgsl, resolveIntegratorOptions, type PtIntegratorOptions } from './integrator-wgsl.ts';
import { PT_AOV_VEC4, PT_COUNTER_WORDS, PT_FRAME_BINDING, PT_FRAME_PARAMS_BINDING, PT_FRAME_PARAMS_BYTES, PT_FRAME_PLANES, ptDecodeAovs, ptDecodeFrame, ptOutputsWgsl, ptSummarizeCounters, type PtAovs, type PtCounters, type PtFrame } from './outputs-wgsl.ts';

// GPUBufferUsage bits spelled out so this file loads in Node (tests).
const STORAGE = 0x80;
const COPY_DST = 0x8;
const INDIRECT = 0x100;
const COPY_SRC = 0x4;
const UNIFORM = 0x40;
const MAP_READ = 0x1;
const COMPUTE = 0x4;

/** Group 2 binding of the debug counters (0 params, 1 accumulator, 2 fuzz table). The hooks' own bind group is group 3. */
export const PT_MEGAKERNEL_COUNTERS_BINDING = 3;

/** Uniform slots in the ring (one per outstanding sample pass). */
export const PT_PARAM_SLOTS = 1024;

type TraceScene = Parameters<typeof rtSceneBindGroupEntries>[0];

export interface PtLimits {
  /** Scattering events per path, pbrt `maxdepth` semantics (1 = direct lighting only; the emission of a camera hit is free). */
  maxDepth: number;
  /** Russian roulette from this scattering vertex (1 = first surface hit); omitted or 0 = off. */
  rrStartDepth?: number;
  /** `textureLod: 'cone'` only: multiplies the pixel angle the ray cone starts with. Default 1; pbrt-v4's rule is `max(1/8, 1/sqrt(spp))`. */
  textureConeScale?: number;
  /** `integrator.volumes.separateDepth` only: the cap of medium scatter events per path (surface vertices keep `maxDepth`). Default = `maxDepth`. At most 16383. */
  maxVolumeDepth?: number;
}

export interface PtMegakernelOptions {
  /** bvh formats of the scene the kernel will run on (`sceneFormatOf(traceBuffers)`). */
  format: SceneFormat;
  /** Surface layout of the scene copy (`copy.layout`). */
  layout: SurfaceLayout;
  integrator?: PtIntegratorOptions;
  /**
   * Mode preset (P4.1, `modes.ts`): `'reference'` (today's defaults), `'preview'`, `'realtime'`. Fills the integrator settings the caller left undefined (explicit options win),
   * merges the D24 layering into layered materials, and `setLimits` starts from the mode's depth. `scenePacking` is NOT changed: pass `ptModePreset(mode).scenePacking` to both
   * `uploadSceneCopy` and this option if you want the mode's binding.
   */
  mode?: PtMode;
  /**
   * `integrator.sampler: 'bluenoise'` only (and the realtime mode, which uses the sampler when this is given): the blue-noise texture, a vec2 one (`gf-vec2-64` / `gf-vec2-128`,
   * `fetchBlueNoise` / `decodeBlueNoisePng`; D16, our own textures), power-of-two sides. Uploaded as an `rg32float` texture at group 2 binding `PT_BLUENOISE_BINDING`.
   */
  blueNoise?: BlueNoiseTexture;
  /** P1.7 (`integrator.volumes.gridSource: 'nanovdb'`): the host's `@pmndrs/vdb` pool of NanoVDB images, bound as one read-only storage buffer at group 2 binding `PT_VOLUME_BINDING` in place of `volumeGrid`'s textures. Not owned: the kernel never destroys it, and it must outlive the kernel. */
  volumeNanovdb?: PtNanovdbPool;
  /** `integrator.volumes` with a grid medium (P5): the density, x fastest then y then z, uploaded as an `r32float` 3D texture at group 2 binding `PT_VOLUME_BINDING`. */
  volumeGrid?: { resolution: readonly [number, number, number]; density: Float32Array; /** P5.v18: `'r16float'` halves the memory (a 504x352x616 cloud: 437 -> 218 MB); `density` must then hold f16-exact values (`ptRoundGridF16`) and `densityMax` / the brick majorants must come from those values. Default `'r32float'`. */ format?: 'r32float' | 'r16float' | 'r8unorm'; /** V3.1: `'r8unorm'` (a quarter of r32float): `scale` is the grid's scale (`ptQuantizeGridR8`), `density` must be its `dequantized` array, `PtMediumGrid.densityScale` the same number; the brick majorants (density units) are divided by it at upload. */ scale?: number; /** `integrator.volumes.majorant: 'brick'`: `brickMajorants(resolution, density)`, an `r32float` 3D texture at group 2 binding `PT_VOLUME_MAJORANT_BINDING`. */ majorant?: { resolution: readonly [number, number, number]; values: Float32Array; /** V2.1 (`volumes.shadowTracking: 'residual'`): the per-cell minorant of `brickMajorants(.., .., { minima: true })`; the majorant texture is then `rg32float` (r = max, g = min). */ minima?: Float32Array } };
  /**
   * P5.v11: several density grids (`integrator.volumes.gridLayout: 'atlas'`, media pick one with `grid.gridIndex`). Entry g is the grid of `gridIndex` g: same shape as `volumeGrid` (no `majorant`: the
   * global majorant only); every entry must have the same `format` (and `scale` for r8unorm), and its resolution must be the one the media of that index declare. Replaces `volumeGrid`
   * (entry 0 is also read as `volumeGrid` by code that only knows one grid). All grids share one atlas texture and one indirection texture, so the kernel has no extra binding.
   */
  volumeGrids?: readonly NonNullable<PtMegakernelOptions['volumeGrid']>[];
  /**
   * `integrator.spectral` only (P5): the RGB -> spectrum table (`buildRgb2SpecTable(res)`, `res` = `integrator.spectral.res`, default 64). Omitted: `defaultRgb2SpecTable(res)`
   * (fitted on first use and kept; res 64 takes ~4 s in Node, res 32 ~0.5 s), so a page builds it once and passes it here.
   */
  spectralTable?: Rgb2SpecTable;
  /** Texture arrays of the scene (`copy.textureLayout`, P1.4c): compiles the texture lookups and binds them next to the scene copy. Omit for an untextured scene. */
  textures?: TextureLayout | null;
  /**
   * How the scene copy is bound (P3.11): `split` (two storage buffers) or `packed` (one: frees a binding in the kernel; the default `DEFAULT_SCENE_PACKING`, D32).
   * Upload the scene copy with the same `uploadSceneCopy(..., { packing })`; `setScene` throws on a mismatch.
   */
  scenePacking?: SceneCopyPacking;
  /**
   * Drop the indentation of every line and the spaces around `{ } ( ) , ;` (every line break stays, so compiler line numbers
   * are kept). Default true: it is 17% of the text (63.3 KB -> 52.7 KB). Comments must already be gone (they are).
   */
  minify?: boolean;
  /**
   * Drop top-level declarations `ptMain` and the bindings cannot reach (`rtPruneWgsl`: bvh closest-point queries, unused light and
   * cone helpers, ...). Default true; the text shrinks by about 4.7 KB and every result is bit-identical. Dropped lines shift
   * compiler line numbers after them; `ptMegakernelBuild(...).map` translates them back (so does the error `create` throws).
   */
  prune?: boolean;
  /**
   * Rename top-level functions, structs and constants to 1-2 letter names (`rtShortenWgsl`; entry point, bindings and overrides
   * keep theirs). Default true; saves about 8 KB, results bit-identical. Compiler messages then show short names;
   * the source map (`ptMegakernelBuild(...).map`, applied by `create` on a compile error) gives the original names back.
   */
  shortenNames?: boolean;
  /** Also pass a Source Map v3 as `GPUShaderModuleDescriptor.sourceMap` (browsers may ignore it). Default false. */
  sourceMap?: boolean;
  label?: string;
}

export interface PtImage {
  width: number;
  height: number;
  /** RGBA float32, row 0 = top, radiance averaged over `samples`. alpha = 1. */
  data: Float32Array;
  samples: number;
}

/** Indentation and the spaces around `{ } ( ) , ;` removed; line breaks kept. Only safe on comment-free source. */
export const minifyWgsl = rtMinifyWgsl;

/** The scene-independent WGSL both schedulers append their integrator to (the light sampling now comes with the raytracer module, `ptRaytracerModuleOptions`): Owen-Sobol, BSDF, layered / film / fuzz lobes, material adapter, sampler (in this order). */
export function ptShadingModulesWgsl(options: Pick<PtMegakernelOptions, 'layout' | 'integrator' | 'textures'>): { integratorOptions: PtIntegratorOptions; parts: string[] } {
  const integratorOptions: PtIntegratorOptions = { ...options.integrator, ...(options.textures ? { textures: true } : {}) };
  const integrator = resolveIntegratorOptions(integratorOptions);
  if (integratorOptions.materialx && options.textures?.uvSets) throw new Error('integrator.materialx does not support textures that read a second uv set (texCoord 1, P1.4c1): the graph reads its own uvs');
  if (integratorOptions.materialx && !integrator.textures) throw new Error('integrator.materialx needs a scene copy with textures (uv, position and tangent come with them); add a texture or a 1x1 placeholder');
  const mats = integrator.materials;
  if (integrator.sampler === 'bluenoise' && integrator.primary === 'vbuffer') throw new Error("ptMegakernelBuild: sampler 'bluenoise' with primary 'vbuffer' is allowed (the jitter pair is not consumed) only through the engine's own jitter; remove one");
  if (integrator.primary === 'vbuffer' && !options.layout.positions) throw new Error("ptMegakernelBuild: integrator.primary 'vbuffer' needs a surface layout with positions (the hit position comes from the barycentrics)");
  if (integrator.restirShared && !options.layout.positions) throw new Error('ptMegakernelBuild: integrator.restir.sharedHit needs a surface layout with positions (the hit position comes from the barycentrics)');
  if (mats?.features.aniso && !options.layout.tangents) throw new Error('ptMegakernelBuild: anisotropic materials (features.aniso) need a surface layout with tangents');
  if (mats?.features.diffTransLayered) {
    if ((mats.layered?.layering ?? 'albedo') !== 'albedo') throw new Error("ptShadingModulesWgsl: materials.diffTransLayer (P2.29b) needs layered.layering 'albedo' (the stochastic walk has no transmitting base)");
    if (mats.features.fuzz) throw new Error('ptShadingModulesWgsl: materials.diffTransLayer (P2.29b) does not combine with fuzz');
    if (integrator.lod !== 'off') throw new Error("ptShadingModulesWgsl: materials.diffTransLayer (P2.29b) does not combine with materialLod 'secondary' (the reduced vertex has no layered transmitting base)");
  }
  if (mats?.features.diffRough || mats?.features.coatColor) {
    // S12 (V840 / V842): the rough diffuse base and the coat's absorption live in the albedo layering, and are read per vertex without the ReSTIR / reduced paths knowing about them
    if (mats.features.layered && (mats.layered?.layering ?? 'albedo') !== 'albedo') throw new Error("ptShadingModulesWgsl: materials.diffuseRoughness / coatColor (S12) need layered.layering 'albedo' (the stochastic walk has no EON base or coat absorption)");
    if (integrator.lod !== 'off') throw new Error("ptShadingModulesWgsl: materials.diffuseRoughness / coatColor (S12) do not combine with materialLod 'secondary' (the reduced vertex has neither)");
  }
  const bsdfOptions = { ...(options.integrator ?? {}), ...(mats?.features.thin ? { thin: true } : {}), ...(mats?.features.aniso ? { aniso: true } : {}), ...(mats?.features.thinFilm ? { thinFilm: true } : {}), ...(mats?.features.diffTrans ? { diffTrans: true } : {}), ...(mats?.features.diffRough ? { diffRough: true } : {}), ...(mats?.features.f82 ? { f82: true } : {}) };
  const layered = mats?.features.layered ? [stripWgslComments(ptLayeredWgsl({ ...mats.layered, vndf: bsdfOptions.vndf, transport: bsdfOptions.transport, ...(mats.features.coatedMetal ? { conductorBase: true } : {}), ...(mats.features.thinFilm ? { thinFilm: true } : {}), ...(mats.features.diffTransLayered ? { diffTransBase: true } : {}), ...(mats.features.coatColor ? { coatColor: true } : {}), ...(mats.features.diffRough ? { diffRough: true } : {}) })), ptLayeredDispatchWgsl(!!mats.features.coatedMetal, !!mats.features.diffTransLayered)] : [];
  const film = mats?.features.thinFilm ? [stripWgslComments(ptThinFilmWgsl(!!integrator.spectral))] : [];
  const fuzz = mats?.features.fuzz ? [stripWgslComments(ptFuzzWgsl({ layered: !!mats.features.layered }))] : [];
  const diffTrans = mats?.features.diffTrans ? [stripWgslComments(ptDiffTransWgsl())] : [];
  const diffRough = mats?.features.diffRough ? [stripWgslComments(ptDiffRoughWgsl())] : [];
  const parts = [rtOwenSobolWgsl(), stripWgslComments(ptBsdfWgsl(bsdfOptions)), ...layered, ptBsdfAdapterWgsl(mats ?? undefined), ...(integrator.lod !== 'off' && mats ? [ptBsdfReducedWgsl(mats)] : []), ...film, ...fuzz, ...diffTrans, ...diffRough, ...(integrator.mtlx && options.integrator?.materialx ? [options.integrator.materialx.wgsl] : []), ptSamplerWgsl(integrator.sampler, integrator.blueNoise)];
  return { integratorOptions, parts };
}

/**
 * R1: the integrator options of the wavefront's secondary shade kernel (`materialLod: 'secondary'`): every vertex it shades is reduced, so the layered /
 * fuzz / thin film / anisotropy / coated-metal code is not compiled (`ptReducedKernelFeatures`) while the reduced adapter still knows which of those the scene has (`reducedFrom`).
 */
export function ptSecondaryIntegratorOptions(integrator: PtIntegratorOptions = {}): PtIntegratorOptions {
  const mats = integrator.materials;
  return { ...integrator, lodKernel: 'secondary', materials: mats ? { ...mats, features: ptReducedKernelFeatures(mats.features), reducedFrom: mats.features } : mats };
}

/** Instance masks are compiled out of the walk (speed) except for `alphaShadow: 'classified'`, whose shadow rays walk the mixed cards and the solid geometry separately (R2b). */
export function ptNeedsRayMasks(options: { textures?: unknown; integrator?: PtIntegratorOptions }): boolean {
  return resolveIntegratorOptions({ ...options.integrator, ...(options.textures ? { textures: true } : {}) }).alphaShadow === 'classified' || resolveIntegratorOptions({ ...options.integrator, ...(options.textures ? { textures: true } : {}) }).alphaShadow === 'transmit';
}

/** The raytracer module options both schedulers use for the walk (group 0) and the scene copy (group 1). */
export function ptRaytracerModuleOptions(options: Pick<PtMegakernelOptions, 'format' | 'layout' | 'textures' | 'scenePacking'> & { integrator?: PtIntegratorOptions }): NonNullable<Parameters<typeof rtModuleWgsl>[1]> {
  const integrator = resolveIntegratorOptions({ ...options.integrator, ...(options.textures ? { textures: true } : {}) });
  return {
    ...options.format,
    rayMasks: ptNeedsRayMasks(options),
    ...(options.integrator?.walkTripBudget != null ? { walkTripBudget: options.integrator.walkTripBudget } : {}),
    ...(resolveIntegratorOptions({ ...options.integrator, ...(options.textures ? { textures: true } : {}) }).countWalk ? { walkCounts: true } : {}),
    traceSlot: { group: 0, firstBinding: 0 },
    scene: { slot: { group: 1, firstBinding: 0 }, layout: options.layout, ...(options.integrator?.lightGrid ? { lightGrid: true } : {}), ...(options.integrator?.lightTree ? { lightTree: true } : {}), ...(options.integrator?.lightGuide ? { lightGuide: true } : {}), sampling: { envMap: integrator.envMap, envImportance: integrator.envSampling !== 'uniform', ...(integrator.envSampling === 'compensated' ? { envCompensated: true } : {}), envSampler: integrator.envSampler, ...(integrator.texturedEmitters ? { texturedEmitters: true } : {}), ...(integrator.punctual ? { punctual: true } : {}) }, ...(options.textures ? { textures: options.textures } : {}), ...(integrator.texFilter ? { texFilter: { ...(integrator.texFilter.curvature ? { curvature: true } : {}), ...(integrator.texFilter.aniso ? { aniso: integrator.texFilter.aniso, anisoMax: integrator.texFilter.anisoMax } : {}) } } : {}), ...(options.scenePacking ? { packing: options.scenePacking } : {}) },
  };
}

/** The kernel's source and the map that reads its compiler messages (`rtMapCompilationInfo`). `create` compiles `code`. */
export function ptMegakernelBuild(caps: Caps, options: Pick<PtMegakernelOptions, 'format' | 'layout' | 'integrator' | 'textures' | 'scenePacking' | 'minify' | 'prune' | 'shortenNames'>): RtWgslBuild {
  const { integratorOptions, parts } = ptShadingModulesWgsl(options);
  const raytracer = rtModuleWgsl(caps, ptRaytracerModuleOptions(options));
  const resolved = resolveIntegratorOptions(integratorOptions);
  // Optional outputs (hooks, counters, AOVs; `outputs-wgsl.ts`) are appended only when asked, so a kernel without them keeps its text.
  const outputs = ptOutputsWgsl(resolved, PT_MEGAKERNEL_COUNTERS_BINDING);
  // P1.13a: the walk trip log (one 16-byte binding) and its flush, only with `walkTripBudget`.
  const trip = resolved.walkTripBudget !== null ? `${ptTripLogDeclWgsl()}\n${ptTripFlushWgsl('ptTripLog', 0)}` : '';
  const ours = [...parts, ...(outputs ? [outputs] : []), ...(trip ? [trip] : []), ...(resolved.primary === 'vbuffer' ? [ptVbufferWgsl()] : resolved.restirShared ? [ptVbufferWgsl('restir')] : []), ptIntegratorWgsl(integratorOptions)].join('\n');
  // `raytracer` already went through the caps preprocessor (its `enable` lines are first); ours has no `#if`.
  const { code, map } = rtTransformWgsl(`${raytracer}\n${rtApplyScenePacking(ours, options.scenePacking ?? DEFAULT_SCENE_PACKING)}`, { prune: options.prune, shorten: options.shortenNames, minify: options.minify, keep: ['ptMain'] });
  return { code, map };
}

/** The kernel's source for these options (what `create` compiles). Exported for size checks and the tests. */
export function ptMegakernelWgsl(caps: Caps, options: Pick<PtMegakernelOptions, 'format' | 'layout' | 'integrator' | 'textures' | 'scenePacking' | 'minify' | 'prune' | 'shortenNames'>): string {
  return ptMegakernelBuild(caps, options).code;
}

/** The blue-noise texture must be a vec2 one with power-of-two sides (the lookup wraps with a mask). */
export function validateBlueNoise(tex: BlueNoiseTexture | undefined): asserts tex is BlueNoiseTexture {
  if (!tex) throw new Error("PtMegakernel: integrator.sampler 'bluenoise' needs the `blueNoise` option (a vec2 texture such as gf-vec2-64: fetchBlueNoise / decodeBlueNoisePng)");
  const { width, height, channels, depth } = tex.meta;
  if (channels !== 2 || depth !== 1) throw new Error(`PtMegakernel: blue noise '${tex.meta.name}' must be a vec2 texture of one slice (channels ${channels}, depth ${depth})`);
  if ((width & (width - 1)) !== 0 || (height & (height - 1)) !== 0) throw new Error(`PtMegakernel: blue noise '${tex.meta.name}' must have power-of-two sides, got ${width} x ${height}`);
}

/** `rg32float` texture of the blue-noise data (textureLoad, `unfilterable-float`). */
export function createBlueNoiseTexture(device: GPUDevice, tex: BlueNoiseTexture, label: string): GPUTexture {
  const { width, height } = tex.meta;
  const texture = device.createTexture({ label: `${label} blue noise`, size: [width, height], format: 'rg32float', usage: 0x04 | 0x02 /* TEXTURE_BINDING | COPY_DST */ });
  device.queue.writeTexture({ texture }, tex.data as unknown as GPUAllowSharedBufferSource, { bytesPerRow: width * 8, rowsPerImage: height }, [width, height]);
  return texture;
}

/** `r32float` (or `r16float`, P5.v18) 3D texture of a density grid (textureLoad, `unfilterable-float`); x fastest. */
export function createVolumeTexture(device: GPUDevice, grid: NonNullable<PtMegakernelOptions['volumeGrid']>, label: string): GPUTexture {
  const [nx, ny, nz] = grid.resolution;
  if (grid.density.length !== nx * ny * nz) throw new RangeError(`volumeGrid: ${grid.density.length} values for a ${nx} x ${ny} x ${nz} grid`);
  const half = grid.format === 'r16float';
  const r8 = grid.format === 'r8unorm';
  const texture = device.createTexture({ label: `${label} volume density`, size: [nx, ny, nz], dimension: '3d', format: r8 ? 'r8unorm' : half ? 'r16float' : 'r32float', usage: 0x04 | 0x02 /* TEXTURE_BINDING | COPY_DST */ });
  // r16float: refuse values f16 cannot hold exactly, so the majorant the caller computed from `density` bounds what the GPU reads (round with ptRoundGridF16 first)
  // r8unorm: the same rule against the r8 grid of `scale` (bytesPerRow needs no 256 alignment for writeTexture)
  const data = r8 ? ptR8Bytes(grid.density, grid.scale ?? 0) : half ? ptF16Bits(grid.density, true) : grid.density;
  device.queue.writeTexture({ texture }, data as unknown as GPUAllowSharedBufferSource, { bytesPerRow: nx * (r8 ? 1 : half ? 2 : 4), rowsPerImage: ny }, [nx, ny, nz]);
  return texture;
}

/**
 * V3.2 (`volumes.gridLayout: 'atlas'`): the sparse brick atlas of the dense `volumeGrid` (binding `PT_VOLUME_BINDING`, same format rules as the dense texture) and its `r32uint`
 * indirection texture (binding `PT_VOLUME_INDIRECTION_BINDING`). `memory` is the atlas against the dense grid (`brickAtlasMemory`).
 */
export function createVolumeAtlasTextures(device: GPUDevice, gridOrGrids: NonNullable<PtMegakernelOptions['volumeGrid']> | readonly NonNullable<PtMegakernelOptions['volumeGrid']>[], label: string): { atlas: GPUTexture; indirection: GPUTexture; memory: ReturnType<typeof brickAtlasMemory> } {
  if (Array.isArray(gridOrGrids) && gridOrGrids.length > 1) return createVolumeAtlasSetTextures(device, gridOrGrids, label);
  const grid = (Array.isArray(gridOrGrids) ? gridOrGrids[0] : gridOrGrids) as NonNullable<PtMegakernelOptions['volumeGrid']>;
  const [nx, ny, nz] = grid.resolution;
  if (grid.density.length !== nx * ny * nz) throw new RangeError(`volumeGrid: ${grid.density.length} values for a ${nx} x ${ny} x ${nz} grid`);
  const a = buildBrickAtlas(grid.resolution, grid.density);
  const atlas = createVolumeTexture(device, { ...grid, resolution: a.dims, density: a.data }, `${label} atlas`);
  const [cx, cy, cz] = a.cells;
  const indirection = device.createTexture({ label: `${label} volume brick indirection`, size: [cx, cy, cz], dimension: '3d', format: 'r32uint', usage: 0x04 | 0x02 });
  device.queue.writeTexture({ texture: indirection }, a.indirection as unknown as GPUAllowSharedBufferSource, { bytesPerRow: cx * 4, rowsPerImage: cy }, [cx, cy, cz]);
  return { atlas, indirection, memory: brickAtlasMemory(a, grid.format === 'r16float' ? 2 : grid.format === 'r8unorm' ? 1 : 4) };
}

/**
 * P5.v11: the atlas and indirection textures of SEVERAL grids (`buildBrickAtlasSet`): the grids' atlases stacked along z in one texture, their indirection layers likewise.
 * `memory` sums the grids (`denseBytes` = every grid dense, `ratio` = atlas + indirection against that).
 */
export function createVolumeAtlasSetTextures(device: GPUDevice, grids: readonly NonNullable<PtMegakernelOptions['volumeGrid']>[], label: string): { atlas: GPUTexture; indirection: GPUTexture; memory: ReturnType<typeof brickAtlasMemory> } {
  const first = grids[0] as NonNullable<PtMegakernelOptions['volumeGrid']>;
  grids.forEach((g, i) => {
    const [nx, ny, nz] = g.resolution;
    if (g.density.length !== nx * ny * nz) throw new RangeError(`volumeGrids[${i}]: ${g.density.length} values for a ${nx} x ${ny} x ${nz} grid`);
    if (g.format !== first.format || (g.scale ?? 0) !== (first.scale ?? 0)) throw new RangeError(`volumeGrids[${i}]: every grid must have the format and scale of grid 0 (one atlas texture)`);
    if (g.majorant) throw new RangeError(`volumeGrids[${i}]: several grids take no majorant texture (the global majorant only)`);
  });
  const set = buildBrickAtlasSet(grids.map((g) => ({ resolution: g.resolution, data: g.density })));
  const atlas = createVolumeTexture(device, { ...first, resolution: set.dims, density: set.data }, `${label} atlas`);
  const [cx, cy, cz] = set.indDims;
  const indirection = device.createTexture({ label: `${label} volume brick indirection`, size: [cx, cy, cz], dimension: '3d', format: 'r32uint', usage: 0x04 | 0x02 });
  device.queue.writeTexture({ texture: indirection }, set.indirection as unknown as GPUAllowSharedBufferSource, { bytesPerRow: cx * 4, rowsPerImage: cy }, [cx, cy, cz]);
  const bpt = first.format === 'r16float' ? 2 : first.format === 'r8unorm' ? 1 : 4;
  const atlasBytes = set.data.length * bpt, indirectionBytes = set.indirection.length * 4;
  const denseBytes = grids.reduce((n, g) => n + g.resolution[0] * g.resolution[1] * g.resolution[2] * bpt, 0);
  return { atlas, indirection, memory: { atlasBytes, indirectionBytes, denseBytes, ratio: (atlasBytes + indirectionBytes) / denseBytes, occupied: set.occupied, bricks: set.grids.reduce((n, a) => n + a.indirection.length, 0) } };
}

/**
 * P5.v11: the `volumeGrids` option made consistent with the volumes: with several grids (`ptVolumeMultiGrid`) the list must hold one grid per `gridIndex` of the media, each of the declared
 * resolution; otherwise a one-entry list stands for `volumeGrid` (and entry 0 fills it in). Throws a message that starts with `who`.
 */
export function ptNormalizeVolumeGrids<O extends { volumeGrid?: NonNullable<PtMegakernelOptions['volumeGrid']>; volumeGrids?: readonly NonNullable<PtMegakernelOptions['volumeGrid']>[]; integrator?: { volumes?: PtVolumeOptions | null } }>(who: string, options: O): O {
  const list = options.volumeGrids;
  if (!list) return options;
  const v = options.integrator?.volumes;
  const res = v ? ptMediaGridResolutions(v.media) : [];
  if (v && ptVolumeMultiGrid(v)) {
    if (list.length !== res.length) throw new Error(`${who}: the grid media read ${res.length} grids (grid.gridIndex) but \`volumeGrids\` has ${list.length}`);
    list.forEach((g, i) => { if (g.resolution.join() !== (res[i] as number[]).join()) throw new Error(`${who}: volumeGrids[${i}] is ${g.resolution.join(' x ')} but the media of gridIndex ${i} declare ${(res[i] as number[]).join(' x ')}`); });
  } else if (list.length > 1) throw new Error(`${who}: \`volumeGrids\` has ${list.length} grids but the media read one (several grids need volumes.gridLayout 'atlas' and grid.gridIndex)`);
  return options.volumeGrid ? options : ({ ...options, volumeGrid: list[0] } as O);
}

/** The brick majorant texture (`volumeGrid.majorant`): `r32float` (max), or `rg32float` (max, min; V2.1) when `minima` is given. */
export function createMajorantTexture(device: GPUDevice, mj: { resolution: readonly [number, number, number]; values: Float32Array; minima?: Float32Array }, label: string, scale = 1): GPUTexture {
  if (scale !== 1) mj = { resolution: mj.resolution, values: mj.values.map((v) => ptTexelBound(v, scale)), ...(mj.minima ? { minima: mj.minima.map((v) => ptTexelBound(v, scale, false)) } : {}) }; // V3.1: density units -> r8 texel units
  if (!mj.minima) return createVolumeTexture(device, { resolution: mj.resolution, density: mj.values }, `${label} majorant`);
  const [nx, ny, nz] = mj.resolution;
  if (mj.values.length !== nx * ny * nz || mj.minima.length !== mj.values.length) throw new RangeError(`volumeGrid.majorant: ${mj.values.length} maxima / ${mj.minima.length} minima for a ${nx} x ${ny} x ${nz} grid`);
  const texture = device.createTexture({ label: `${label} majorant (max, min)`, size: [nx, ny, nz], dimension: '3d', format: 'rg32float', usage: 0x04 | 0x02 /* TEXTURE_BINDING | COPY_DST */ });
  const data = new Float32Array(mj.values.length * 2);
  for (let i = 0; i < mj.values.length; i++) { data[2 * i] = mj.values[i] as number; data[2 * i + 1] = mj.minima[i] as number; }
  device.queue.writeTexture({ texture }, data as unknown as GPUAllowSharedBufferSource, { bytesPerRow: nx * 8, rowsPerImage: ny }, [nx, ny, nz]);
  return texture;
}

/** V1.2 (`volumes.densityFilter: 'hardware'`): the linear clamp-to-edge sampler of the density grid. */
export function createVolumeSampler(device: GPUDevice, label: string): GPUSampler {
  return device.createSampler({ label: `${label} volume density sampler`, magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
}

/** The spectral mode's `rgba32float` table texture (`rgb2SpecTexture`; textureLoad, `unfilterable-float`). */
export function createSpectralTexture(device: GPUDevice, table: Rgb2SpecTable, label: string): GPUTexture {
  const { width, height, data } = rgb2SpecTexture(table);
  const texture = device.createTexture({ label: `${label} spectral table`, size: [width, height], format: 'rgba32float', usage: 0x04 | 0x02 /* TEXTURE_BINDING | COPY_DST */ });
  device.queue.writeTexture({ texture }, data as unknown as GPUAllowSharedBufferSource, { bytesPerRow: width * 16, rowsPerImage: height }, [width, height]);
  return texture;
}

export class PtMegakernel {
  readonly device: GPUDevice;
  readonly options: PtMegakernelOptions;
  readonly wgslBytes: number;
  private readonly pipeline: GPUComputePipeline;
  private readonly walkLayout: GPUBindGroupLayout;
  private readonly sceneLayout: GPUBindGroupLayout;
  private readonly ioLayout: GPUBindGroupLayout;
  private readonly paramsBuffer: GPUBuffer;
  /** The fuzz LTC table (`features.fuzz` only, group 2 binding 2). */
  private readonly fuzzTable: GPUBuffer | null;
  /** P2.32b: the `albedoCorrection: 'texture'` table (group 2 binding `PT_LAYER_CORR_BINDING`), only for such a kernel. */
  private corrTexture: GPUTexture | null = null;
  /** P5: the density grid of a grid medium (group 2 binding `PT_VOLUME_BINDING`). */
  private volumeTexture: GPUTexture | null = null;
  private volumeSampler: GPUSampler | null = null;
  /** P1.7 `volumes.gridSource: 'nanovdb'`: the host's grid pool at binding `PT_VOLUME_BINDING` (not owned). */
  private nanovdb: PtNanovdbSync | null = null;
  /** V6.6 `volumes.runtimeParams`: the medium table (uniform, group 2 binding `PT_VOLUME_MEDIA_BINDING`) and the media it was last written from. */
  private mediaBuffer: GPUBuffer | null = null;
  private mediaNow: PtVolumeOptions | null = null;
  private majorantTexture: GPUTexture | null = null;
  /** V3.2: the brick indirection texture of `volumes.gridLayout: 'atlas'` (`volumeTexture` is then the atlas) and its size against the dense grid. */
  private indirectionTexture: GPUTexture | null = null;
  atlasMemory: ReturnType<typeof brickAtlasMemory> | null = null;
  private readonly hookLayout: GPUBindGroupLayout | null;
  private hookGroup: GPUBindGroup | null = null;
  private vbufferView: GPUTextureView | null = null;
  /** P4.1: the blue-noise texture (`sampler: 'bluenoise'`), the previous-camera ring and the per-frame planes (`integrator.frame`). */
  private blueTexture: GPUTexture | null = null;
  private frameParamsBuffer: GPUBuffer | null = null;
  private frameBuffer: GPUBuffer | null = null;
  private prevCamera: PtLookAtCamera | null = null;
  /** The camera of the last encoded frame (ReSTIR's previous camera when none was set explicitly). `reset` forgets it. */
  private lastEncodedCamera: PtLookAtCamera | null = null;
  private blueTextureView: GPUTextureView | null = null;
  private corrTextureView: GPUTextureView | null = null;
  /** P5: the spectral mode's table texture (group 2 binding `PT_SPEC_BINDING`). */
  private specTexture: GPUTexture | null = null;
  private jitter: [number, number] = [0, 0];
  /** ReSTIR DI passes (`integrator.restir`, P4): run before every sample dispatch. */
  restir: PtRestirPasses | null = null;
  private counterBuffer: GPUBuffer | null = null;
  /** P1.13a (`integrator.walkTripBudget`): the 16-byte walk trip log (group 2 binding `PT_TRIP_BINDING`), zero = empty. Null without the option. */
  private tripLog: GPUBuffer | null = null;
  private readonly slotBytes: number;
  private slot = 0;
  private walkGroup: GPUBindGroup | null = null;
  private sceneGroup: GPUBindGroup | null = null;
  /** The scene copy's texture table (`binding: 'table'`, P1.4c2), set on every pass. */
  private textureTable: RtResourceTable | null = null;
  private ioGroup: GPUBindGroup | null = null;
  private accum: GPUBuffer | null = null;
  /** V810 (`volumes.tiles`): the indirect args the compaction kernel writes, its pipelines keyed on (film, step) and bind group. */
  private tileArgs: GPUBuffer | null = null;
  private tilePipelines = new Map<string, GPUComputePipeline>();
  private tileReducePipeline: GPUComputePipeline | null = null;
  private width = 0;
  private height = 0;
  private camera: PtLookAtCamera | null = null;
  private limits: PtLimits = { maxDepth: 5 };
  private seed = 0;
  /** Sample passes encoded since the last `reset`. */
  samples = 0;

  private constructor(device: GPUDevice, options: PtMegakernelOptions, pipeline: GPUComputePipeline, layouts: GPUBindGroupLayout[], wgslBytes: number, fuzzTable: GPUBuffer | null) {
    this.fuzzTable = fuzzTable;
    this.hookLayout = layouts[3] ?? null;
    this.device = device;
    this.options = options;
    if (options.mode) {
      const lim = ptModePreset(options.mode).limits;
      if (lim) this.limits = { maxDepth: lim.maxDepth, ...(lim.rrStartDepth ? { rrStartDepth: lim.rrStartDepth } : {}), ...(lim.textureConeScale !== undefined ? { textureConeScale: lim.textureConeScale } : {}) };
      const vcap = ptModeMaxVolumeDepth(options.mode, options.integrator?.volumes);
      if (vcap !== undefined) this.limits = { ...this.limits, maxVolumeDepth: vcap };
    }
    this.pipeline = pipeline;
    this.walkLayout = layouts[0] as GPUBindGroupLayout;
    this.sceneLayout = layouts[1] as GPUBindGroupLayout;
    this.ioLayout = layouts[2] as GPUBindGroupLayout;
    this.wgslBytes = wgslBytes;
    this.slotBytes = Math.max(PT_PARAMS_BYTES, device.limits.minUniformBufferOffsetAlignment);
    this.paramsBuffer = device.createBuffer({ label: 'pt params', size: this.slotBytes * PT_PARAM_SLOTS, usage: UNIFORM | COPY_DST });
    if (options.integrator?.frame) this.frameParamsBuffer = device.createBuffer({ label: 'pt frame params', size: this.slotBytes * PT_PARAM_SLOTS, usage: UNIFORM | COPY_DST });
    if (options.integrator?.walkTripBudget != null) this.tripLog = device.createBuffer({ label: 'pt walk trip log', size: PT_TRIP_LOG_BYTES, usage: STORAGE | COPY_SRC | COPY_DST });
  }

  static async create(device: GPUDevice, caps: Caps, requested: PtMegakernelOptions): Promise<PtMegakernel> {
    const moded = ptResolveMajorantAuto(ptApplyMode(requested));
    const bn = moded.integrator?.sampler === 'bluenoise';
    // The `bluenoise` sampler (real-time mode) defaults to the texture shipped in the package.
    const withNoise = bn && !moded.blueNoise ? { ...moded, blueNoise: await loadBlueNoise() } : moded;
    // V6.6: `majorant: 'brick'` without a caller's `volumeGrid.majorant` builds the brick majorants here.
    const grid = ptVolumeGridWithMajorant(withNoise.volumeGrid, withNoise.integrator?.volumes);
    const options = ptNormalizeVolumeGrids('PtMegakernel', (grid === withNoise.volumeGrid ? withNoise : { ...withNoise, volumeGrid: grid }) as typeof withNoise) as typeof withNoise;
    const label = options.label ?? 'pt megakernel';
    if (bn) validateBlueNoise(options.blueNoise);
    if (options.integrator?.restir) {
      const why = ptRestirUnsupported(options);
      if (why) throw new Error(`PtMegakernel: ${why}`);
    }
    const { code, map } = ptMegakernelBuild(caps, options);
    const nano = ptVolumeNanovdb(options.integrator?.volumes); // P1.7: the grid media read a @pmndrs/vdb pool, no texture
    const volumeGrid = ptVolumeHasGrid(options.integrator?.volumes) && !nano;
    ptWarnVolumeCapRisk('PtMegakernel', options.integrator?.volumes, undefined, options.integrator?.volumes?.majorant === 'brick' ? options.volumeGrid?.majorant?.values : undefined);
    if (nano && !options.volumeNanovdb) throw new Error("PtMegakernel: integrator.volumes.gridSource 'nanovdb' needs the `volumeNanovdb` option (a @pmndrs/vdb VDBGridPool)");
    if (volumeGrid && !options.volumeGrid) throw new Error('PtMegakernel: integrator.volumes has a grid medium: pass the `volumeGrid` option (resolution + density)');
    const volumeHw = volumeGrid && options.integrator?.volumes?.densityFilter === 'hardware';
    if (volumeHw && (options.volumeGrid?.format ?? 'r32float') === 'r32float' && !device.features.has('float32-filterable')) throw new Error("PtMegakernel: integrator.volumes.densityFilter 'hardware' with an r32float grid needs the 'float32-filterable' device feature (this device lacks it): use volumeGrid.format 'r16float' or densityFilter 'manual'");
    if (volumeGrid && options.volumeGrid?.format === 'r8unorm') for (const m of options.integrator?.volumes?.media ?? []) if (m.grid && Math.fround(m.grid.densityScale ?? 1) !== Math.fround(options.volumeGrid.scale ?? 0)) throw new Error("PtMegakernel: volumeGrid.format 'r8unorm' needs every grid medium's `densityScale` to equal `volumeGrid.scale`");
    if (volumeGrid && options.integrator?.volumes?.majorant === 'brick' && !options.volumeGrid?.majorant) throw new Error("PtMegakernel: integrator.volumes.majorant 'brick' needs `volumeGrid.majorant` (brickMajorants)");
    const corrTexture = !!options.integrator?.materials?.features.layered && ptLayerCorrNeedsTexture(options.integrator.materials.layered);
    const resolvedOptions = resolveIntegratorOptions(options.integrator ?? {});
    const sharedHit = resolvedOptions.restirShared;
    const spectral = resolvedOptions.spectral;
    const specTable = spectral ? (options.spectralTable ?? defaultRgb2SpecTable(spectral?.res)) : null;
    if (spectral && specTable && specTable.res !== spectral.res) throw new Error(`PtMegakernel: integrator.spectral.res is ${spectral.res} but the spectral table has res ${specTable.res} (pass \`spectral: { res: ${specTable.res} }\`)`);
    const walkEntries = withBindings(rtWalkEntries(options.format));
    const sceneEntries = rtSceneCopyLayoutEntries(0, options.textures, options.scenePacking);
    const ioEntries: GPUBindGroupLayoutEntry[] = [
          { binding: 0, visibility: COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: PT_PARAMS_BYTES } },
          { binding: 1, visibility: COMPUTE, buffer: { type: 'storage' } },
          ...(options.integrator?.materials?.features.fuzz ? [{ binding: 2, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }] : []),
          ...(options.integrator?.counters ? [{ binding: PT_MEGAKERNEL_COUNTERS_BINDING, visibility: COMPUTE, buffer: { type: 'storage' as const } }] : []),
          ...(options.integrator?.primary === 'vbuffer' ? [{ binding: PT_VBUFFER_BINDING, visibility: COMPUTE, texture: { sampleType: 'uint' as const, viewDimension: '2d' as const } }] : []),
          ...(corrTexture ? [ptLayerCorrLayoutEntry()] : []),
          ...(options.integrator?.restir ? [{ binding: PT_RESTIR_SHADE_BINDING, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }] : []),
          ...(options.integrator?.restir?.gi ? [{ binding: PT_RESTIR_GI_SHADE_BINDING, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }] : []),
          ...(sharedHit ? [{ binding: PT_RESTIR_HIT_BINDING, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }] : []),
          ...(bn ? [{ binding: PT_BLUENOISE_BINDING, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' as const, viewDimension: '2d' as const } }] : []),
          ...(volumeGrid && options.integrator?.volumes?.majorant === 'brick' ? [{ binding: PT_VOLUME_MAJORANT_BINDING, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' as const, viewDimension: '3d' as const } }] : []),
          ...(nano ? [{ binding: PT_VOLUME_BINDING, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }] : []),
          ...(volumeGrid ? [{ binding: PT_VOLUME_BINDING, visibility: COMPUTE, texture: { sampleType: (volumeHw ? 'float' : 'unfilterable-float') as 'float' | 'unfilterable-float', viewDimension: '3d' as const } }] : []),
          ...(volumeGrid && options.integrator?.volumes?.gridLayout === 'atlas' ? [{ binding: PT_VOLUME_INDIRECTION_BINDING, visibility: COMPUTE, texture: { sampleType: 'uint' as const, viewDimension: '3d' as const } }] : []),
          ...(volumeHw ? [{ binding: PT_VOLUME_SAMPLER_BINDING, visibility: COMPUTE, sampler: { type: 'filtering' as const } }] : []),
          ...(options.integrator?.volumes?.runtimeParams ? [{ binding: PT_VOLUME_MEDIA_BINDING, visibility: COMPUTE, buffer: { type: 'uniform' as const } }] : []),
          ...(spectral ? [{ binding: PT_SPEC_BINDING, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' as const, viewDimension: '2d' as const } }] : []),
          ...(options.integrator?.frame ? [{ binding: PT_FRAME_PARAMS_BINDING, visibility: COMPUTE, buffer: { type: 'uniform' as const, hasDynamicOffset: true, minBindingSize: PT_FRAME_PARAMS_BYTES } }, { binding: PT_FRAME_BINDING, visibility: COMPUTE, buffer: { type: 'storage' as const } }] : []),
          ...(resolvedOptions.walkTripBudget !== null ? [{ binding: PT_TRIP_BINDING, visibility: COMPUTE, buffer: { type: 'storage' as const } }] : []),
    ];
    // P1.13a: the log is one more storage buffer in the one kernel; refuse a configuration that would pass Apple's limit (the packed scene copy frees one).
    if (resolvedOptions.walkTripBudget !== null) ptCheckStorageBuffers(label, [walkEntries, sceneEntries, ioEntries, ...(options.integrator?.hooks ? [options.integrator.hooks.bindings ?? []] : [])], "use scenePacking 'packed' or drop a feature");
    device.pushErrorScope('validation');
    const layouts = [
      device.createBindGroupLayout({ label: `${label} walk`, entries: walkEntries }),
      device.createBindGroupLayout({ label: `${label} scene`, entries: sceneEntries }),
      device.createBindGroupLayout({ label: `${label} io`, entries: ioEntries }),
      ...(options.integrator?.hooks ? [device.createBindGroupLayout({ label: `${label} hooks`, entries: options.integrator.hooks.bindings ?? [] })] : []),
    ];
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: layouts, ...(rtUsesResourceTable(options.textures) ? { usesResourceTable: true } : {}) } as GPUPipelineLayoutDescriptor);
    const layoutError = await device.popErrorScope();
    if (layoutError) throw new Error(`PtMegakernel: invalid bind group / pipeline layout: ${layoutError.message}${scenePackingChunks(options.scenePacking ?? DEFAULT_SCENE_PACKING) > 0 ? ` (the scene copy is chunked, '${options.scenePacking}': ${sceneCopyStorageBuffers(options.scenePacking)} storage buffers; fewer, larger chunks, or ask chooseSceneCopyPacking with otherStorageBuffers / stageLimit)` : ''}`);
    // On a compile error this throws with original line numbers, names and source text (rtCreateComputePipelineAsync).
    const pipeline = await rtCreateComputePipelineAsync(device, { label, layout: pipelineLayout, code, map, entryPoint: 'ptMain', sourceMap: options.sourceMap });
    let fuzzTable: GPUBuffer | null = null;
    if (options.integrator?.materials?.features.fuzz) {
      const table = ptFuzzTableF32();
      fuzzTable = device.createBuffer({ label: `${label} fuzz ltc`, size: table.byteLength, usage: STORAGE | COPY_DST });
      device.queue.writeBuffer(fuzzTable, 0, table);
    }
    const kernel = new PtMegakernel(device, options, pipeline, layouts, code.length, fuzzTable);
    if (options.integrator?.restir) kernel.restir = await PtRestirPasses.create(device, caps, options, layouts[0] as GPUBindGroupLayout, layouts[1] as GPUBindGroupLayout);
    if (corrTexture) kernel.corrTexture = ptLayerCorrCreateTexture(device, label);
    if (nano) kernel.nanovdb = new PtNanovdbSync(options.volumeNanovdb as PtNanovdbPool);
    if (volumeGrid && options.integrator?.volumes?.gridLayout === 'atlas') {
      const at = createVolumeAtlasTextures(device, options.volumeGrids && ptVolumeMultiGrid(options.integrator?.volumes) ? options.volumeGrids : options.volumeGrid!, label);
      kernel.volumeTexture = at.atlas;
      kernel.indirectionTexture = at.indirection;
      kernel.atlasMemory = at.memory;
    } else if (volumeGrid) kernel.volumeTexture = createVolumeTexture(device, options.volumeGrid!, label);
    if (volumeHw) kernel.volumeSampler = createVolumeSampler(device, label);
    if (options.integrator?.volumes?.runtimeParams) {
      const data = ptVolumeMediaData(options.integrator.volumes);
      kernel.mediaBuffer = device.createBuffer({ label: `${label} media`, size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(kernel.mediaBuffer, 0, data);
      kernel.mediaNow = options.integrator.volumes;
    }
    if (volumeGrid && options.integrator?.volumes?.majorant === 'brick') {
      const mj = options.volumeGrid!.majorant!;
      if ((options.integrator?.volumes?.shadowTracking === 'residual' || options.integrator?.volumes?.shadowTracking === 'telescoping' || options.integrator?.volumes?.freeFlight === 'decomposition') && !mj.minima) throw new Error("PtMegakernel: integrator.volumes.shadowTracking 'residual' / 'telescoping' and freeFlight 'decomposition' need `volumeGrid.majorant.minima` (brickMajorants(.., .., { minima: true }))");
      kernel.majorantTexture = createMajorantTexture(device, mj, label, options.volumeGrid!.format === 'r8unorm' ? options.volumeGrid!.scale : 1);
    }
    if (bn) kernel.blueTexture = createBlueNoiseTexture(device, options.blueNoise as BlueNoiseTexture, label);
    if (specTable) kernel.specTexture = createSpectralTexture(device, specTable, label);
    return kernel;
  }

  /** Cached views of the blue-noise and layer-correction textures (the ReSTIR passes' bind group is keyed on view identity). */
  private blueView(): GPUTextureView | null {
    if (!this.blueTexture) return null;
    return (this.blueTextureView ??= this.blueTexture.createView());
  }

  private corrView(): GPUTextureView | null {
    if (!this.corrTexture) return null;
    return (this.corrTextureView ??= this.corrTexture.createView());
  }

  /** An alias-sampling kernel reads the alias tables after the map's CDFs: both sides must agree on `envSampler` (P2.8a). */
  private checkEnvSampler(scene: SceneCopyBuffers): void {
    const kernel = resolveIntegratorOptions({ ...this.options.integrator });
    if (kernel.envMap && kernel.envSampler !== scene.envSampler) throw new Error(`PtMegakernel.setScene: the kernel was built for envSampler '${kernel.envSampler}' but the scene copy is '${scene.envSampler}' (build both with the same envSampler)`);
  }

  setScene(trace: TraceScene, scene: SceneCopyBuffers): void {
    // A wide scene read by a binary walk (or the reverse) is garbage, not an error: the node formats must agree (X1.i).
    if (trace.nodeFormat !== sceneFormatOf(this.options.format).nodeFormat) throw new Error(`PtMegakernel.setScene: the kernel walks '${sceneFormatOf(this.options.format).nodeFormat}' nodes but the scene is '${trace.nodeFormat}'`);
    if ((this.options.scenePacking ?? DEFAULT_SCENE_PACKING) !== scene.packing) throw new Error(`PtMegakernel.setScene: the kernel was built for scene packing '${this.options.scenePacking ?? DEFAULT_SCENE_PACKING}' but the scene copy is '${scene.packing}' (build both with the same packing)`);
    this.checkEnvSampler(scene);
    if (!!this.options.integrator?.punctual !== !!scene.punctual) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.integrator?.punctual ? 'with' : 'without'} integrator.punctual but the scene copy has ${scene.punctual ? 'point or spot lights' : 'none'} (ptSceneOptions sets it from the scene)`);
    if (!!this.options.textures?.uvSets !== !!scene.textures?.layout.uvSets || !!this.options.textures?.transforms !== !!scene.textures?.layout.transforms) throw new Error('PtMegakernel.setScene: the kernel and the scene copy disagree on the texture slot layout (uv transforms / second uv set, P1.4c1): build the kernel from this scene copy\'s textureLayout');
    if (!!this.options.integrator?.lightTree !== !!scene.lightTree) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.integrator?.lightTree ? 'with' : 'without'} integrator.lightTree but the scene copy has ${scene.lightTree ? 'a' : 'no'} light tree (build it with lightSelection: 'tree' to match)`);
    if (!!this.options.integrator?.lightGuide !== !!scene.lightGuide) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.integrator?.lightGuide ? 'with' : 'without'} integrator.lightGuide but the scene copy has ${scene.lightGuide ? 'a' : 'no'} guide table (build it with lightSampler: 'guide' to match)`);
    if ((this.options.integrator?.envSampling === 'compensated') !== !!scene.envCompensated) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.integrator?.envSampling === 'compensated' ? 'with' : 'without'} envSampling 'compensated' but the scene copy's environment table is ${scene.envCompensated ? '' : 'not '}compensated (build it with envCompensated: true to match)`);
    if (!!this.options.textures !== !!scene.textures) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.textures ? 'with' : 'without'} textures but the scene copy has ${scene.textures ? 'some' : 'none'}`);
    if (scene.texturedEmitters && !resolveIntegratorOptions({ ...this.options.integrator, ...(this.options.textures ? { textures: true } : {}) }).texturedEmitters) throw new Error('PtMegakernel.setScene: the scene copy has textured emitters but the kernel was built without integrator.texturedEmitters (it would read their light radiance as a constant)');
    if (!!this.options.integrator?.lightGrid !== !!scene.lightGrid) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.integrator?.lightGrid ? 'with' : 'without'} integrator.lightGrid but the scene copy ${scene.lightGrid ? 'has' : 'has no'} light grid (lightSelection: 'grid')`);
    if (rtUsesResourceTable(this.options.textures) !== rtUsesResourceTable(scene.textures?.layout)) throw new Error(`PtMegakernel.setScene: the kernel reads textures through ${rtUsesResourceTable(this.options.textures) ? 'a resource table' : 'texture array bindings'} but the scene copy's textures were built with binding '${scene.textures?.layout.binding ?? 'arrays'}' (build both with the same TextureOptions.binding)`);
    if (rtTextureStorage(this.options.textures) !== rtTextureStorage(scene.textures?.layout)) throw new Error(`PtMegakernel.setScene: the kernel was built for '${rtTextureStorage(this.options.textures)}' textures but the scene copy's are '${rtTextureStorage(scene.textures?.layout)}' (build both with the same TextureOptions.tableSizes, P1.4c2c)`);
    this.walkGroup = this.device.createBindGroup({ label: 'pt walk', layout: this.walkLayout, entries: rtSceneBindGroupEntries(trace) });
    this.sceneGroup = this.device.createBindGroup({ label: 'pt scene', layout: this.sceneLayout, entries: rtSceneCopyBindGroupEntries(scene) });
    if (!!this.options.textures?.ext !== !!scene.textures?.layout.ext) throw new Error(`PtMegakernel.setScene: the kernel was built ${this.options.textures?.ext ? 'with' : 'without'} the extension texture maps (TextureLayout.ext) but the scene copy has ${scene.textures?.layout.ext ? 'some' : 'none'}`);
    this.textureTable = scene.textures?.table ?? null;
  }

  /**
   * The accumulation buffer (`array<vec4f>`: radiance sum, w = samples; AOVs after `width * height` when on), or null before `setFilm`.
   * For a cache that adds its contribution after the pass (track N: `throughput x prediction` per terminated path) and for live display
   * without a readback. Replaced by `setFilm` on a size change.
   */
  get accumulator(): GPUBuffer | null {
    return this.accum;
  }

  /** Layout of the hooks' bind group (`@group(3)`; `options.integrator.hooks.bindings`), or null without hooks. Build your bind group on it, then `setHookBindGroup`. */
  get hookBindGroupLayout(): GPUBindGroupLayout | null {
    return this.hookLayout;
  }

  /** The hooks' bind group (group 3). Not needed for a hook without bindings. */
  setHookBindGroup(group: GPUBindGroup): void {
    if (!this.hookLayout) throw new Error('PtMegakernel.setHookBindGroup: the kernel was built without hooks');
    this.hookGroup = group;
  }

  /** True when the kernel writes debug counters: its timings are not results (the adapter marks such rows invalid). */
  get instrumented(): boolean {
    return !!this.options.integrator?.counters;
  }

  /**
   * `primary: 'vbuffer'`: the V-buffer texture (`rgba32uint`, format in `vbuffer.ts`, `width x height`, row 0 = top) the next `encode` reads. The engine rasterises into it
   * before the encode (same command encoder is fine: passes run in order). Pass the texture or a view of it.
   */
  setVbuffer(texture: GPUTexture | GPUTextureView): void {
    if (this.options.integrator?.primary !== 'vbuffer') throw new Error("PtMegakernel.setVbuffer: the kernel was built without integrator.primary: 'vbuffer'");
    this.vbufferView = 'createView' in texture ? texture.createView() : texture;
    this.ioGroup = null;
  }

  /** `primary: 'vbuffer'`: the sub-pixel offset the rasteriser used for the frame the next `encode` shades, in pixels, x right / y down, 0 = pixel centre, [-0.5, 0.5]. */
  setVbufferJitter(x: number, y: number): void {
    this.jitter = [x, y];
  }

  /** `cameraJitter: 'engine'` (or a V-buffer): the camera ray's offset inside every pixel for the next `encode`, in pixels, x right / y down, 0 = pixel centre, [-0.5, 0.5]. */
  setCameraJitter(x: number, y: number): void {
    if (this.options.integrator?.primary !== 'vbuffer' && this.options.integrator?.cameraJitter !== 'engine') throw new Error("PtMegakernel.setCameraJitter: the kernel was built with the sampler's own jitter (integrator.cameraJitter: 'engine' needed)");
    this.jitter = [x, y];
  }

  setFilm(width: number, height: number): void {
    if (width === this.width && height === this.height && this.accum) return;
    this.width = width;
    this.height = height;
    this.accum?.destroy();
    this.counterBuffer?.destroy();
    this.counterBuffer = null;
    this.frameBuffer?.destroy();
    this.frameBuffer = null;
    // The AOVs (when on) live in the tail of the accumulator: width * height radiance sums, then PT_AOV_VEC4 vec4 per pixel.
    const vec4PerPixel = this.options.integrator?.aovs ? 1 + PT_AOV_VEC4 : this.options.integrator?.volumes?.outputs ? 1 + PT_VOLUME_OUTPUT_VEC4 : this.options.integrator?.volumes?.guiding === 'vspg' ? 2 : 1;
    const tileSplit = this.options.integrator?.volumes?.tiles ? this.options.integrator.volumes.tileSplit : undefined;
    const tileVec4 = this.options.integrator?.volumes?.tiles ? ptTileTailVec4(width, height, tileSplit) : 0;
    const accumBytes = (width * height * vec4PerPixel + tileVec4) * 16;
    if (tileSplit && accumBytes > this.device.limits.maxStorageBufferBindingSize) throw new RangeError(`PtMegakernel.setFilm: tileSplit '${tileSplit.mode}' max ${tileSplit.max} needs an accumulator of ${accumBytes} bytes, past maxStorageBufferBindingSize (${this.device.limits.maxStorageBufferBindingSize}); use a smaller film or max, or mode 'lanes' (no slices)`);
    this.accum = this.device.createBuffer({ label: 'pt accum', size: accumBytes, usage: STORAGE | COPY_SRC | COPY_DST });
    this.tilePipelines.clear();
    this.tileReducePipeline = null;
    if (this.options.integrator?.frame) {
      const bytes = width * height * 16 * PT_FRAME_PLANES;
      if (bytes > this.device.limits.maxStorageBufferBindingSize) throw new RangeError(`PtMegakernel.setFilm: the per-frame planes need ${bytes} bytes, past maxStorageBufferBindingSize (${this.device.limits.maxStorageBufferBindingSize}); render a smaller film`);
      this.frameBuffer = this.device.createBuffer({ label: 'pt frame planes', size: bytes, usage: STORAGE | COPY_SRC | COPY_DST });
    }
    if (this.options.integrator?.counters) this.counterBuffer = this.device.createBuffer({ label: 'pt counters', size: width * height * PT_COUNTER_WORDS * 4, usage: STORAGE | COPY_SRC | COPY_DST });
    this.restir?.setFilm(width, height);
    this.ioGroup = null;
    this.samples = 0;
  }

  /**
   * Two kernels of different text on ONE film (N11.13 / issue #40: a clamped variant that a page switches to while the camera moves). Makes this kernel use `primary`'s
   * accumulator and frame planes (and counters) instead of its own, so whatever one writes the other continues from, and the cache / chain reading `primary.accumulator`
   * sees both. Both must be built with the same film-shaped options (`frame`, `counters`, `aovs`, `volumes.outputs`: the buffer sizes depend on them) and no ReSTIR.
   * Afterwards do not call `setFilm` on either (it would replace one side's buffers: rebuild both), and destroy `primary` last or not at all
   * (destroying either destroys the shared buffers: WebGPU `destroy` twice is harmless, a later use is not).
   */
  adoptFilm(primary: PtMegakernel): void {
    const a = this.options.integrator;
    const b = primary.options.integrator;
    if (!primary.accum) throw new Error('PtMegakernel.adoptFilm: the primary kernel has no film yet (setFilm first)');
    if (a?.restir || b?.restir) throw new Error('PtMegakernel.adoptFilm: not with ReSTIR (its reservoirs are per kernel)');
    if (!!a?.frame !== !!b?.frame || !!a?.counters !== !!b?.counters || !!a?.aovs !== !!b?.aovs || !!a?.volumes?.outputs !== !!b?.volumes?.outputs) throw new Error('PtMegakernel.adoptFilm: both kernels must have the same frame / counters / aovs / volumes.outputs options (the buffer layouts depend on them)');
    this.accum?.destroy();
    this.frameBuffer?.destroy();
    this.counterBuffer?.destroy();
    this.width = primary.width;
    this.height = primary.height;
    this.accum = primary.accum;
    this.frameBuffer = primary.frameBuffer;
    this.counterBuffer = primary.counterBuffer;
    this.ioGroup = null;
    this.adoptFrameState(primary);
  }

  /** Copies what a frame depends on from another kernel (camera, previous camera, jitter, sample / frame index, seed, limits): the switch of a pair that shares a film (`adoptFilm`) so the next `encode` continues the same sequence. */
  adoptFrameState(from: PtMegakernel): void {
    this.camera = from.camera;
    this.prevCamera = from.prevCamera;
    this.lastEncodedCamera = from.lastEncodedCamera;
    this.jitter = [from.jitter[0], from.jitter[1]];
    this.samples = from.samples;
    this.seed = from.seed;
    this.limits = from.limits;
  }

  setCamera(camera: PtLookAtCamera): void {
    this.camera = camera;
  }

  /**
   * `integrator.frame`: the camera of the PREVIOUS frame, which the motion vectors reproject to (static scenes: both cameras describe the same world). Unset or null = the
   * current camera (zero motion). Both cameras are the unjittered ones.
   */
  setPrevCamera(camera: PtLookAtCamera | null): void {
    this.prevCamera = camera;
  }

  /** `integrator.frame`: one call per frame: the old camera becomes the previous one and `camera` the current. Not for the first frame: use `setCamera`. */
  nextFrame(camera: PtLookAtCamera): void {
    this.prevCamera = this.camera;
    this.camera = camera;
  }

  /** The frame index the sampler sees (`sampleIndex`). In `frame` mode it counts frames (it advances with every `encode`); set it to replay a frame. */
  setFrameIndex(index: number): void {
    this.samples = index >>> 0;
  }

  /**
   * V6.6 (`integrator.volumes.runtimeParams`): rewrites the medium table (sigma_t, albedo, g, lobe weights; the majorant and the r8 scale fold are recomputed) without a recompile.
   * `volumes` is the whole options object with new `media`; everything the kernel's code depends on must be unchanged (`ptVolumeMediaCompatible` throws). Reset the accumulation afterwards.
   */
  setMedia(volumes: PtVolumeOptions): void {
    if (!this.mediaBuffer || !this.mediaNow) throw new Error('PtMegakernel.setMedia: the kernel was not built with integrator.volumes.runtimeParams');
    ptVolumeMediaCompatible(this.mediaNow, volumes);
    this.device.queue.writeBuffer(this.mediaBuffer, 0, ptVolumeMediaData(volumes));
    this.mediaNow = volumes;
  }

  setLimits(limits: PtLimits): void {
    this.limits = limits;
  }

  /** Scrambling seed base (the per-pixel seeds derive from it). Changing it gives an independent realisation. */
  setSeed(seed: number): void {
    this.seed = seed >>> 0;
  }

  /** Zeroes the accumulation buffer and the sample counter. Encodes into `encoder`. */
  reset(encoder: GPUCommandEncoder): void {
    if (this.accum) encoder.clearBuffer(this.accum);
    if (this.counterBuffer) encoder.clearBuffer(this.counterBuffer);
    if (this.tripLog) encoder.clearBuffer(this.tripLog);
    this.restir?.reset(encoder);
    this.lastEncodedCamera = null;
    if (this.frameBuffer) encoder.clearBuffer(this.frameBuffer);
    this.samples = 0;
  }

  private paramsRecord(sampleIndex: number, finalRegion = 0): ArrayBuffer {
    if (!this.camera) throw new Error('PtMegakernel: setCamera() first');
    const basis = ptCameraBasis(this.camera, this.width, this.height);
    const buffer = new ArrayBuffer(PT_PARAMS_BYTES);
    const u = new Uint32Array(buffer);
    const f = new Float32Array(buffer);
    u.set([this.width, this.height, sampleIndex >>> 0, this.seed, this.limits.maxDepth >>> 0, (this.limits.rrStartDepth ?? 0) >>> 0, 0, finalRegion * this.width * this.height]);
    f[6] = this.limits.textureConeScale ?? 1;
    // With a V-buffer or `cameraJitter: 'engine'` the (otherwise unused) w lanes of origin and right carry the frame's sample position inside the pixel (0.5 + offset): `ptPath` reads them in place of pair 0.
    const vb = this.options.integrator?.primary === 'vbuffer' || this.options.integrator?.cameraJitter === 'engine';
    f.set([...basis.origin, vb ? 0.5 + this.jitter[0] : 0, ...basis.right, vb ? 0.5 + this.jitter[1] : 0, ...basis.up, 0, ...basis.forward, 0], 8);
    if (this.options.integrator?.volumes?.separateDepth) u[23] = Math.min(this.limits.maxVolumeDepth ?? this.limits.maxDepth, 16383) >>> 0; // forward.w: a u32 the kernel bitcasts (V1.3)
    return buffer;
  }

  private frameParamsRecord(): ArrayBuffer {
    const basis = ptCameraBasis(this.prevCamera ?? (this.camera as PtLookAtCamera), this.width, this.height);
    const buffer = new ArrayBuffer(PT_FRAME_PARAMS_BYTES);
    new Float32Array(buffer).set([...basis.origin, 0, ...basis.right, 0, ...basis.up, 0, ...basis.forward, 0]);
    return buffer;
  }

  /** Records `passes` sample passes (one dispatch each) into `encoder`. At most 256 per call; at most `PT_PARAM_SLOTS` outstanding. */
  encode(encoder: GPUCommandEncoder, passes: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    if (!this.walkGroup || !this.sceneGroup) throw new Error('PtMegakernel: setScene() first');
    if (!this.accum) throw new Error('PtMegakernel: setFilm() first');
    if (passes > 256) throw new RangeError('PtMegakernel.encode: at most 256 passes per call');
    const vbuffer = this.options.integrator?.primary === 'vbuffer';
    if (vbuffer && passes !== 1) throw new RangeError("PtMegakernel.encode: with primary 'vbuffer' one encode is one frame (one V-buffer, one jitter): passes must be 1");
    if (vbuffer && !this.vbufferView) throw new Error('PtMegakernel: setVbuffer() first');
    const frame = !!this.options.integrator?.frame;
    if (frame && passes !== 1) throw new RangeError('PtMegakernel.encode: with integrator.frame one encode is one frame (one sample, one previous camera): passes must be 1');
    if (this.nanovdb?.update(encoder)) this.ioGroup = null; // the pool's buffer was replaced
    this.ioGroup ??= this.device.createBindGroup({
      label: 'pt io',
      layout: this.ioLayout,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer, offset: 0, size: PT_PARAMS_BYTES } },
        { binding: 1, resource: { buffer: this.accum } },
        ...(this.fuzzTable ? [{ binding: 2, resource: { buffer: this.fuzzTable } }] : []),
        ...(this.counterBuffer ? [{ binding: PT_MEGAKERNEL_COUNTERS_BINDING, resource: { buffer: this.counterBuffer } }] : []),
        ...(this.tripLog ? [{ binding: PT_TRIP_BINDING, resource: { buffer: this.tripLog } }] : []),
        ...(this.vbufferView ? [{ binding: PT_VBUFFER_BINDING, resource: this.vbufferView }] : []),
        ...(this.corrTexture ? [{ binding: PT_LAYER_CORR_BINDING, resource: this.corrView() as GPUTextureView }] : []),
        ...(this.restir?.reservoirs ? [{ binding: PT_RESTIR_SHADE_BINDING, resource: { buffer: this.restir.reservoirs } }] : []),
        ...(this.restir?.giReservoirs ? [{ binding: PT_RESTIR_GI_SHADE_BINDING, resource: { buffer: this.restir.giReservoirs } }] : []),
        ...(this.restir?.hitBuffer ? [{ binding: PT_RESTIR_HIT_BINDING, resource: { buffer: this.restir.hitBuffer } }] : []),
        ...(this.blueTexture ? [{ binding: PT_BLUENOISE_BINDING, resource: this.blueView() as GPUTextureView }] : []),
        ...(this.nanovdb ? [this.nanovdb.entry()] : []),
        ...(this.volumeTexture ? [{ binding: PT_VOLUME_BINDING, resource: this.volumeTexture.createView({ dimension: '3d' }) }] : []),
        ...(this.indirectionTexture ? [{ binding: PT_VOLUME_INDIRECTION_BINDING, resource: this.indirectionTexture.createView({ dimension: '3d' }) }] : []),
        ...(this.volumeSampler ? [{ binding: PT_VOLUME_SAMPLER_BINDING, resource: this.volumeSampler }] : []),
        ...(this.mediaBuffer ? [{ binding: PT_VOLUME_MEDIA_BINDING, resource: { buffer: this.mediaBuffer } }] : []),
        ...(this.majorantTexture ? [{ binding: PT_VOLUME_MAJORANT_BINDING, resource: this.majorantTexture.createView({ dimension: '3d' }) }] : []),
        ...(this.specTexture ? [{ binding: PT_SPEC_BINDING, resource: this.specTexture.createView() }] : []),
        ...(this.frameBuffer && this.frameParamsBuffer ? [{ binding: PT_FRAME_PARAMS_BINDING, resource: { buffer: this.frameParamsBuffer, offset: 0, size: PT_FRAME_PARAMS_BYTES } }, { binding: PT_FRAME_BINDING, resource: { buffer: this.frameBuffer } }] : []),
      ],
    });
    if (this.hookLayout && !this.hookGroup) {
      if ((this.options.integrator?.hooks?.bindings ?? []).length > 0) throw new Error('PtMegakernel: setHookBindGroup() first (the hooks declare bindings)');
      this.hookGroup = this.device.createBindGroup({ label: 'pt hooks (empty)', layout: this.hookLayout, entries: [] });
    }
    const tiles = !!this.options.integrator?.volumes?.tiles;
    if (tiles) this.encodeTileCompaction(encoder, passes);
    const pass = encoder.beginComputePass({ label: 'pt samples', timestampWrites });
    if (this.textureTable) rtSetResourceTable(pass, this.textureTable);
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.walkGroup);
    pass.setBindGroup(1, this.sceneGroup);
    if (this.hookGroup) pass.setBindGroup(3, this.hookGroup);
    const gx = Math.ceil(this.width / PT_WORKGROUP[0]);
    const gy = Math.ceil(this.height / PT_WORKGROUP[1]);
    for (let i = 0; i < passes; i++) {
      let finalRegion = 0;
      if (this.restir) {
        if (!this.camera) throw new Error('PtMegakernel: setCamera() first');
        // One source of truth for the previous camera (P4.2e): the one `setPrevCamera` / `nextFrame` gave, else the camera of the last encoded frame.
        this.restir.setInputs({ blueNoise: this.blueView(), vbuffer: this.vbufferView, layerCorrection: this.corrTexture ? this.corrView() : null });
        finalRegion = this.restir.encodeFrame(pass, this.walkGroup, this.sceneGroup, { camera: this.camera, prev: this.prevCamera ?? this.lastEncodedCamera, seed: this.seed, frame: this.samples, coneScale: this.limits.textureConeScale ?? 1, jitter: this.jitter });
        // The ReSTIR passes switched pipeline and groups: set the shade pass's again.
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.walkGroup);
        pass.setBindGroup(1, this.sceneGroup);
        if (this.hookGroup) pass.setBindGroup(3, this.hookGroup);
      }
      const offset = (this.slot % PT_PARAM_SLOTS) * this.slotBytes;
      this.slot++;
      this.device.queue.writeBuffer(this.paramsBuffer, offset, this.paramsRecord(this.samples, finalRegion));
      if (frame && this.frameParamsBuffer) this.device.queue.writeBuffer(this.frameParamsBuffer, offset, this.frameParamsRecord());
      pass.setBindGroup(2, this.ioGroup, frame ? [offset, offset] : [offset]);
      if (tiles) pass.dispatchWorkgroupsIndirect(this.tileArgs as GPUBuffer, 0);
      else pass.dispatchWorkgroups(gx, gy);
      this.samples++;
      this.lastEncodedCamera = this.camera;
    }
    pass.end();
  }

  /**
   * V810: rebuilds the live-tile list and the indirect args (`ptTileCompactWgsl`): a tile whose count is below its budget is listed and its count advances by `step`.
   * Its own compute pass (the args buffer is a storage write here and INDIRECT in the sample pass).
   */
  private encodeTileCompaction(encoder: GPUCommandEncoder, step: number): void {
    if (!this.accum) throw new Error('PtMegakernel: setFilm() first');
    this.tileArgs ??= this.device.createBuffer({ label: 'pt tile args', size: 16, usage: STORAGE | INDIRECT | COPY_DST });
    const key = `${this.width}x${this.height}/${step}`;
    let pipeline = this.tilePipelines.get(key);
    if (!pipeline) {
      pipeline = this.device.createComputePipeline({ label: 'pt tile compact', layout: 'auto', compute: { module: this.device.createShaderModule({ label: 'pt tile compact', code: ptTileCompactWgsl(this.width, this.height, step, this.options.integrator?.volumes?.tileSplit) }), entryPoint: 'ptTileCompact' } });
      this.tilePipelines.set(key, pipeline);
    }
    const group = this.device.createBindGroup({ label: 'pt tile compact', layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.accum } }, { binding: 1, resource: { buffer: this.tileArgs } }] });
    const pass = encoder.beginComputePass({ label: 'pt tile compact' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
  }

  /**
   * V875 (`tileSplit: 'slices'`): adds every split tile's slice accumulators into the main one and clears them (`ptTileReduceWgsl`); `runTiles` calls it after each submit's passes.
   * Anything that encodes passes itself (`encode`) must call it before a read.
   */
  encodeTileReduce(encoder: GPUCommandEncoder): void {
    const split = this.options.integrator?.volumes?.tileSplit;
    if (!split || split.mode !== 'slices' || !this.accum) return;
    this.tileReducePipeline ??= this.device.createComputePipeline({ label: 'pt tile reduce', layout: 'auto', compute: { module: this.device.createShaderModule({ label: 'pt tile reduce', code: ptTileReduceWgsl(this.width, this.height, split) }), entryPoint: 'ptTileReduce' } });
    const group = this.device.createBindGroup({ label: 'pt tile reduce', layout: this.tileReducePipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.accum } }] });
    const pass = encoder.beginComputePass({ label: 'pt tile reduce' });
    pass.setPipeline(this.tileReducePipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil((this.width * this.height) / 256));
    pass.end();
  }

  /** V810: writes the tile table (budgets, counts 0). The accumulator must be fresh (`restartFresh`), which clears the table. `splits` (V875, `tileSplit`): K per tile. */
  writeTileBudgets(budgets: ArrayLike<number>, splits?: ArrayLike<number>): void {
    if (!this.accum) throw new Error('PtMegakernel: setFilm() first');
    if (!this.options.integrator?.volumes?.tiles) throw new Error('PtMegakernel.writeTileBudgets: the kernel was built without integrator.volumes.tiles');
    const t = ptTileGrid(this.width, this.height).count;
    if (budgets.length !== t) throw new RangeError(`PtMegakernel.writeTileBudgets: ${budgets.length} budgets for ${t} tiles`);
    const tileSplit = this.options.integrator.volumes.tileSplit;
    if (splits) {
      if (!tileSplit) throw new Error('PtMegakernel.writeTileBudgets: splits need a kernel built with integrator.volumes.tileSplit');
      if (splits.length !== t) throw new RangeError(`PtMegakernel.writeTileBudgets: ${splits.length} splits for ${t} tiles`);
      for (let i = 0; i < t; i++) if (!(splits[i] as number >= 1 && splits[i] as number <= tileSplit.max && Number.isInteger(Math.log2(splits[i] as number)))) throw new RangeError(`PtMegakernel.writeTileBudgets: split ${splits[i]} of tile ${i} is not a power of two in [1, ${tileSplit.max}]`);
    }
    this.device.queue.writeBuffer(this.accum, this.width * this.height * 16 * (1 + PT_VOLUME_OUTPUT_VEC4), ptTileTable(budgets, splits));
  }

  /**
   * V810: `passes` sample passes over the live tiles (`encode` = one compaction + indirect dispatches per `step` passes), up to 128 passes per submit; no readback. Resolves when the GPU is done.
   */
  async runTiles(passes: number, step: number): Promise<void> {
    const perSubmit = Math.max(step, Math.floor(128 / step) * step);
    for (let left = passes; left > 0; ) {
      const encoder = this.device.createCommandEncoder({ label: 'pt tiles' });
      let n = Math.min(left, perSubmit);
      left -= n;
      while (n > 0) { const c = Math.min(step, n); this.encode(encoder, c); n -= c; }
      this.encodeTileReduce(encoder);
      this.device.queue.submit([encoder.finish()]);
      await this.device.queue.onSubmittedWorkDone();
    }
  }

  /**
   * V810: `renderAllocated` with tile-level retirement (`volumes.tiles`): pilot, per-tile budgets, a fresh image on `options.seed` whose passes dispatch only live 8 x 8 tiles and read nothing back until the end.
   * Unbiased like `renderAllocated` (budgets from the pilot only). `firstBatch` (default 16) is the compaction step: budgets are multiples of it.
   */
  async renderAllocatedTiled(options: PtTiledOptions): Promise<PtTiledResult> {
    if (!this.options.integrator?.volumes?.tiles) throw new Error('PtMegakernel.renderAllocatedTiled: the kernel was built without integrator.volumes.tiles');
    return ptRenderAllocatedTiled({ restart: (seed) => this.restartFresh(seed), writeTileBudgets: (b, sp) => this.writeTileBudgets(b, sp), runTiles: (p, st) => this.runTiles(p, st), read: () => this.readVolumeOutputs() }, this.width, this.height, options);
  }

  /** Copies the accumulator, maps it and averages. The caller keeps this out of timed regions. */
  async readImage(): Promise<PtImage> {
    if (!this.accum) throw new Error('PtMegakernel: nothing rendered');
    const size = this.width * this.height * 16;
    const staging = this.device.createBuffer({ label: 'pt readback', size, usage: MAP_READ | COPY_DST });
    const encoder = this.device.createCommandEncoder({ label: 'pt readback' });
    encoder.copyBufferToBuffer(this.accum, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1 /* GPUMapMode.READ */);
    const sums = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    const resolved = resolveIntegratorOptions(this.options.integrator ?? {});
    const n0 = resolved.accumulate ? Math.max(1, this.samples) : 1;
    const adaptive = !!this.options.integrator?.volumes?.adaptive;
    const data = new Float32Array(sums.length);
    for (let i = 0; i < sums.length; i += 4) {
      const n = adaptive ? Math.max(1, sums[i + 3] as number) : n0; // volumes.adaptive: each pixel's own sample count
      data[i] = (sums[i] as number) / n;
      data[i + 1] = (sums[i + 1] as number) / n;
      data[i + 2] = (sums[i + 2] as number) / n;
      data[i + 3] = 1;
    }
    return { width: this.width, height: this.height, data, samples: this.samples };
  }

  private async readBuffer(buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer> {
    const staging = this.device.createBuffer({ label: 'pt readback', size, usage: MAP_READ | COPY_DST });
    const encoder = this.device.createCommandEncoder({ label: 'pt readback' });
    encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1 /* GPUMapMode.READ */);
    const data = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return data;
  }

  /** The AOVs (`integrator.aovs`), averaged over the samples so far. Outside any timed region. */
  async readAovs(): Promise<PtAovs> {
    if (!this.accum) throw new Error('PtMegakernel: nothing rendered');
    if (!this.options.integrator?.aovs) throw new Error('PtMegakernel.readAovs: the kernel was built without integrator.aovs');
    const sums = new Float32Array(await this.readBuffer(this.accum, 0, this.width * this.height * 16 * (1 + PT_AOV_VEC4)));
    return ptDecodeAovs(sums, this.width, this.height, this.samples);
  }

  /** `integrator.volumes.outputs` (P5.v15 / P5.v16): orders 0-1, primary transmittance, standard error and first-scatter distance, averaged over the samples so far. Outside any timed region. */
  async readVolumeOutputs(): Promise<PtVolumeOutputs> {
    if (!this.accum) throw new Error('PtMegakernel: nothing rendered');
    if (!this.options.integrator?.volumes?.outputs) throw new Error('PtMegakernel.readVolumeOutputs: the kernel was built without integrator.volumes.outputs');
    const sums = new Float32Array(await this.readBuffer(this.accum, 0, this.width * this.height * 16 * (1 + PT_VOLUME_OUTPUT_VEC4)));
    return ptDecodeVolumeOutputs(sums, this.width, this.height, this.samples, !!this.options.integrator?.volumes?.adaptive);
  }

  /**
   * V2.5a: renders sample passes in geometrically growing batches (`firstBatch`, then 2x, 4x, ...), reads the volume outputs after each batch (outside any timed region)
   * and stops when the target is met or `maxSamples` is reached. Continues from the current accumulator (call `reset` + `setSeed` first for a fresh image). Needs
   * `integrator.volumes.outputs`. Targets: `meanRelSe` (relative standard error of the image mean) and/or `pixelRelSe` (a quantile of the per-pixel relative error); see `PtStopOptions`.
   */
  /** Clears the image and starts the next one on `seed` (V2.5c: the fresh render of `renderAllocated` must not reuse the pilot's samples). */
  async restartFresh(seed: number): Promise<void> {
    const encoder = this.device.createCommandEncoder({ label: 'pt restart' });
    this.reset(encoder);
    this.device.queue.submit([encoder.finish()]);
    this.setSeed(seed);
    await this.device.queue.onSubmittedWorkDone();
  }

  /**
   * V2.5c: unbiased adaptive sampling ("allocate, then render fresh"): a uniform pilot sets per-pixel budgets, then a fresh image on `options.seed` spends them.
   * Needs `integrator.volumes.outputs` and `volumes.adaptive`. The stopping-rule `renderUntil({ adaptive: true })` is biased low (-0.65..-0.82% measured); this is not (+0.03% +- 0.09%).
   */
  async renderAllocated(options: PtAllocatedOptions): Promise<PtAllocatedResult> {
    if (!this.options.integrator?.volumes?.adaptive) throw new Error('PtMegakernel.renderAllocated: the kernel was built without integrator.volumes.adaptive');
    return ptRenderAllocated({ renderUntil: (o) => this.renderUntil(o), restart: (seed) => this.restartFresh(seed) }, options);
  }

  async renderUntil(options: PtStopOptions): Promise<PtRenderUntilResult> {
    if (!this.options.integrator?.volumes?.outputs) throw new Error('PtMegakernel.renderUntil: the kernel was built without integrator.volumes.outputs');
    const perSubmit = Math.max(1, options.passesPerSubmit ?? 8);
    return ptRenderUntil(
      {
        run: async (n) => {
          for (let left = n; left > 0; ) {
            const c = Math.min(perSubmit, left);
            const encoder = this.device.createCommandEncoder({ label: 'pt renderUntil' });
            this.encode(encoder, c);
            this.device.queue.submit([encoder.finish()]);
            left -= c;
            await this.device.queue.onSubmittedWorkDone();
          }
        },
        read: () => this.readVolumeOutputs(),
        ...(options.adaptive ? { markDone: (done: Uint8Array) => this.writeDoneFlags(done) } : {}),
      },
      options,
      this.samples,
    );
  }

  /**
   * V2.5b: writes the per-pixel DONE flags (`volumes.adaptive`): lane y of accumulator plane 3 (the first-scatter plane, lanes y / z / w are free). Reads the plane back and
   * writes it whole (the GPU is idle between batches), so lane x (the scatter counter) is kept. Outside any timed region.
   */
  async writeDoneFlags(done: Uint8Array): Promise<void> {
    if (!this.accum) throw new Error('PtMegakernel: nothing rendered');
    if (!this.options.integrator?.volumes?.adaptive) throw new Error('PtMegakernel.writeDoneFlags: the kernel was built without integrator.volumes.adaptive');
    const n = this.width * this.height;
    if (done.length !== n) throw new RangeError(`PtMegakernel.writeDoneFlags: ${done.length} flags for ${n} pixels`);
    const offset = 3 * n * 16;
    const plane = new Float32Array(await this.readBuffer(this.accum, offset, n * 16));
    for (let i = 0; i < n; i++) plane[i * 4 + 1] = done[i] ? 1 : 0;
    this.device.queue.writeBuffer(this.accum, offset, plane);
  }

  /** `integrator.frame`: the last frame's beauty and guide planes, read back (outside any timed region). The GPU buffers themselves: `frameBuffers`. */
  async readFrame(): Promise<PtFrame> {
    if (!this.accum || !this.frameBuffer) throw new Error('PtMegakernel.readFrame: the kernel was built without integrator.frame (or setFilm() was not called)');
    const n = this.width * this.height;
    const radiance = new Float32Array(await this.readBuffer(this.accum, 0, n * 16));
    const planes = new Float32Array(await this.readBuffer(this.frameBuffer, 0, n * 16 * PT_FRAME_PLANES));
    return ptDecodeFrame(radiance, planes, this.width, this.height);
  }

  /**
   * `integrator.frame`: the GPU buffers a temporal filter reads. `accum` is the beauty (vec4f per pixel, the last dispatch's sample, a = 1); `planes` holds `PT_FRAME_PLANES` planes of
   * `width * height` vec4f each, plane-major (plane p starts at byte `p * width * height * 16`; `PtFrame` names them). Valid until the next `encode` writes them.
   */
  get frameBuffers(): { accum: GPUBuffer; planes: GPUBuffer; width: number; height: number } {
    if (!this.accum || !this.frameBuffer) throw new Error('PtMegakernel.frameBuffers: the kernel was built without integrator.frame (or setFilm() was not called)');
    return { accum: this.accum, planes: this.frameBuffer, width: this.width, height: this.height };
  }

  /** The debug counters (`integrator.counters`) summed over the samples so far. Outside any timed region. */
  async readCounters(): Promise<PtCounters> {
    if (!this.counterBuffer) throw new Error('PtMegakernel.readCounters: the kernel was built without integrator.counters');
    const raw = new Uint32Array(await this.readBuffer(this.counterBuffer, 0, this.width * this.height * PT_COUNTER_WORDS * 4));
    return { width: this.width, height: this.height, samples: this.samples, raw, summary: ptSummarizeCounters(raw, this.width, this.height, this.samples) };
  }

  /**
   * P1.13a (`integrator.walkTripBudget`): the walks that ran to the step budget since the last `reset` / `resetTripLog` (a ray that does ends as a miss). A readback: call it
   * after the frame, never inside a timed region. `firstId` is the lowest pixel index with a trip.
   */
  async readTripLog(): Promise<RtTripLog> {
    if (!this.tripLog) throw new Error('PtMegakernel.readTripLog: the kernel was built without integrator.walkTripBudget');
    return ptMergeTripLogs(ptDecodeTripLog(new Uint32Array(await this.readBuffer(this.tripLog, 0, PT_TRIP_LOG_BYTES))), (await this.restir?.readTripLog()) ?? null);
  }

  /** Zeroes the trip log (a queue write: ordered before the next submit). `reset` does it too. */
  resetTripLog(): void {
    if (!this.tripLog) throw new Error('PtMegakernel.resetTripLog: the kernel was built without integrator.walkTripBudget');
    this.device.queue.writeBuffer(this.tripLog, 0, new Uint32Array(PT_TRIP_LOG_BYTES / 4));
    this.restir?.resetTripLog();
  }

  destroy(): void {
    this.mediaBuffer?.destroy();
    this.counterBuffer?.destroy();
    this.tripLog?.destroy();
    this.paramsBuffer.destroy();
    this.fuzzTable?.destroy();
    this.corrTexture?.destroy();
    this.volumeTexture?.destroy();
    this.indirectionTexture?.destroy();
    this.majorantTexture?.destroy();
    this.restir?.destroy();
    this.blueTexture?.destroy();
    this.specTexture?.destroy();
    this.frameParamsBuffer?.destroy();
    this.frameBuffer?.destroy();
    this.accum?.destroy();
    this.accum = null;
  }
}
