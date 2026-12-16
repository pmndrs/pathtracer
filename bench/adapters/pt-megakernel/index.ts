/**
 * Our reference path tracer (`@pmndrs/pathtracer` megakernel, P2.4) behind `RendererAdapter`, so `matrix.ts --renderers pt-megakernel`
 * and `baseline.ts` treat it like the competitors.
 *
 * Scene: `SceneDesc` -> `sceneDescToCopyInput` (bench/scenes/to-scene-copy.ts) -> bvh `buildTraceScene` + the scene copy
 * (`buildSceneCopy`, barycentric positions). One instance per mesh, all static. `file` geometry is loaded from the shared web
 * export (`fetchSceneGlb`, the same glb the web competitors read; baked world-space triangles, all primitives merged into one
 * mesh). An `hdri` environment is fetched as a PFM from `/bench/assets/<path>` and copied into the scene copy (P1.4d); it is
 * importance-sampled by luminance unless `envSampling` says otherwise (`pt_env=uniform` is the A/B baseline).
 *
 * Timing: wall clock around the dispatches, `onSubmittedWorkDone` at the end of the timed region, readback excluded (snapshot
 * readbacks are subtracted from later times). Best effort: this adapter is for correctness; precision timing is the quiet pass.
 */
import { benchAssets, blueNoiseAssets } from '../../site-paths.ts';
import { buildTraceScene, createMeshBvhBuilder, uploadTraceScene, type NodeFormat, type TraceSceneBuffers } from '@pmndrs/bvh';
import { ALPHA_MODE, rtAssertTraceScene, chooseSceneCopyPacking, fetchBlueNoise, createMaterial, detectCaps, requestDeviceForCaps, sceneFormatOf, RT_DEFAULT_NODE_FORMAT, uploadSceneCopy, buildSceneCopy, lightSelectionName, DEFAULT_LIGHT_SELECTION, type Caps, type EnvSampler, type LightSelection, type LightGridOptions, type SceneCopy, type SceneCopyBuffers, type SceneCopyInput } from '@pmndrs/raytracer';
import { sceneDensityFiles, sceneVolumes } from '../../scenes/volumes.ts';
import type { NanovdbBuild } from '../../scenes/volumes/vdb-nanovdb.ts';

/**
 * P1.7: `vdb-nanovdb.ts` (and with it `@pmndrs/vdb`) is loaded only by a `volumeGridSource: 'nanovdb'` run, by URL, so no bundle of a page that uses this adapter (the Classroom
 * showcase build, `bench/hero/build-pages.mjs`) depends on that package being installed. The bench runner's dev server serves and transforms the file like any other.
 */
const NANOVDB_MODULE = '../../scenes/volumes/vdb-nanovdb.ts'; // not a literal inside `new URL(..)`: a bundler would copy the file as an asset
const loadNanovdb = async (): Promise<typeof import('../../scenes/volumes/vdb-nanovdb.ts')> => import(/* @vite-ignore */ new URL(NANOVDB_MODULE, import.meta.url).href);
import type { Rgb2SpecTable } from '@pmndrs/pathtracer';
import { brickMajorants, ptRoundGridF16, ptQuantizeGridR8, PtMegakernel, PtWavefront, ptwfAutoPolicy, ptApplyMode, ptMegakernelWgsl, ptModeMaxVolumeDepth, ptModePreset, type PtMode, resolveRestirOptions, PT_PAIR, ptCameraBasis, ptMaterialFeatures, ptDefaultWeightBlend, ptDefaultS12Lobes, ptPixelSeed, ptSample2D, PT_COUNTER, PT_COUNTER_WORDS, ptCounterImageSum, type PtAovs, type PtCounters, type PtImage, type PtIntegratorOptions, type PtLayeredOptions, type PtMaterialOptions, type PtMegakernelOptions, type PtWavefrontOptions, type PtwfAutoMaterials } from '@pmndrs/pathtracer';
import type { FeatureSupport, Image, RenderBudget, RenderResult, RendererAdapter, RendererInfo } from '../../src/adapter.ts';
import type { TriangleMesh } from '../../scenes/geometry.ts';
import { resolveOpenPbr } from '../../scenes/openpbr.ts';
import type { MaterialDesc, MeshDesc, SceneDesc } from '../../scenes/schema.ts';
import { sceneDescToCopyInput } from '../../scenes/to-scene-copy.ts';
import { collectMaterialXPrograms } from '../../scenes/materialx.ts';
import { alphaCoverageOf, classifyAlphaCards, INSTANCE_MASK_MIXED, type AlphaClassStats } from '../../scenes/alpha-classify.ts';
import { uvTangents } from '../../scenes/tangents.ts';
import { setImageTextureLoader } from '../../scenes/textures.ts';
import { readPFM } from '../../metrics/pfm.ts';
import { fetchSceneGlb, glbInstancedMesh, readGlbNodes } from '../shared/glb.ts';
import type { GlbPrimitive } from '../shared/glb.ts';
import { VbufferRaster } from '../shared/vbuffer-raster.ts';
import type { GpuContext } from '../shared/gpu.ts';

/** Experiment switches (page args `pt_*`); defaults are the reference configuration. */
export interface PtAdapterSettings extends PtIntegratorOptions {
  /**
   * P1.13b (page arg `pt_validate=1`): run `rtAssertTraceScene` on the built bvh data before upload (child indices, cycles, reachability, leaf ranges, bounds; issue #50). A bad scene throws
   * with the first bad record named; the CPU cost is reported as `validate_ms`. The trip log is `walkTripBudget` (`pt_trip_budget=N`, an integrator option): its counts are reported as `trip_*`.
   */
  validate?: boolean;
  /** `barycentric` (default): hit positions from the triangle's vertices; `ray`: origin + t * direction. P1.8 A/B. */
  positions?: 'barycentric' | 'ray';
  /** P5 media: shadow-ray transmittance through a homogeneous medium, `analytic` (default) or `ratio` (pbrt's ratio tracking; V241 A/B). */
  volumeShadow?: 'analytic' | 'ratio' | 'residual' | 'telescoping';
  /** V2.4 free flight in a brick grid medium (`volumes.freeFlight`; 'decomposition' builds the brick minima). Page arg `pt_volume_flight`. */
  volumeFreeFlight?: 'delta' | 'decomposition';
  /** P5 grid media: `global` or `brick` majorant (V243 A/B). Unset = the library default (D45, #13: `auto` by the cost rule). */
  volumeMajorant?: 'global' | 'brick' | 'auto';
  /** #13: with `volumeMajorant: 'auto'`, the criterion (`volumes.majorantAuto`): `{ by: 'bricks', bricks: N }` (default, N = 512) or `{ by: 'cost', stepCost }`. Page args `pt_majorant_by`, `pt_majorant_bricks`, `pt_majorant_step`. */
  volumeMajorantAuto?: { by?: 'bricks' | 'cost'; bricks?: number; stepCost?: number };
  /** #14: `trRoulette` of grid media. Unset = the library default (D44: on); `false` (page arg `pt_tr_roulette=0`) is the pre-D44 behaviour. */
  volumeTrRoulette?: boolean;
  /** V4.2: forced in-scatter NEE in homogeneous media (`integrator.volumes.forcedNee`, megakernel). Unset = the library default (D38: on for homogeneous media on the megakernel); `false` = the old plain estimator (page arg `pt_forced_nee=0`). */
  volumeForcedNee?: boolean;
  /** V7.1: stratified march samples on the camera segment (`integrator.volumes.marchSamples`, implies forcedNee, megakernel). */
  volumeMarch?: number;
  /** V6.2: nested / overlapping media through the medium stack (`integrator.volumes.mediumStack`). */
  volumeStack?: boolean;
  /** V4.1: equiangular distance sampling for the forced NEE (`integrator.volumes.equiangular`, implies forcedNee, megakernel). Unset = the library default (D38); `false` = off (`pt_equiangular=0`). */
  volumeEquiangular?: boolean;
  /** V4.4: the forced estimate (forcedNee / equiangular / march) also on grid media (`integrator.volumes.forcedGrid`, megakernel). Page arg `pt_forced_grid=1`. */
  volumeForcedGrid?: boolean;
  /** V740: the distance proposal on grid segments (`integrator.volumes.gridProposal`, needs forcedGrid + equiangular) and its bin count. Page args `pt_grid_proposal=density`, `pt_grid_bins=16`. */
  volumeGridProposal?: 'equiangular' | 'density';
  volumeGridProposalBins?: number;
  /** V4.3: volume scattering probability guiding (`integrator.volumes.guiding: 'vspg'`, megakernel). */
  volumeGuiding?: 'vspg';
  /** V1.2: `'hardware'` reads grid density with one filtered `textureSampleLevel` (default `'manual'`). */
  volumeDensityFilter?: 'manual' | 'hardware' | 'stochastic';
  /** V3.2: `'atlas'` stores the grid as a sparse brick atlas + indirection (`volumes.gridLayout`); default dense. */
  volumeGridLayout?: 'dense' | 'atlas';
  /**
   * P5.v11 (check knob, page arg `pt_vol_disable=plume+cloud`): media (by scene name) whose boundary meshes carry no medium: the mesh stays (an interface the rays skip) and the medium stays in
   * the table with its grid, so a scene with several grids renders as the same scene with those grids absent. The multi-grid check compares that with the single-grid scene.
   */
  volumeDisable?: readonly string[];
  /**
   * P1.7: `'nanovdb'` reads the grid from a `@pmndrs/vdb` pool (`volumes.gridSource`: one storage buffer, no grid / majorant texture); default dense. Page arg `pt_grid_source=nanovdb`.
   * The image is built from the scene's dense array in the page; with `volumeNvdb: 'file'` (page arg `pt_nvdb=file`) it is the scene's `.nvdb` asset (the density file's name with
   * `.nvdb`; `node bench/scenes/volumes/vdb-nanovdb-bake.ts <name>`).
   */
  volumeGridSource?: 'dense' | 'nanovdb';
  volumeNvdb?: 'build' | 'file';
  /**
   * `volumeGridSource: 'nanovdb'` A/B switches (pmndrs/vdb P1.16), same values either way. `volumeNanovdbCache` (page arg `pt_nvdb_cache`): what the reader's accessor keeps,
   * default `'lower'` (`'lowerLeaf'` reads the fewest words but renders the brick megakernel with `volumeOutputs` wrong on Apple Metal: TASKS VDB-P1.14). `volumeNanovdbAccessor` (`pt_nvdb_accessor`): `'segment'` (default) one accessor per ray segment through a medium, `'lookup'` a new one per density
   * lookup. The first build of P1.7 is `pt_nvdb_cache=leaf,pt_nvdb_accessor=lookup`.
   */
  volumeNanovdbCache?: 'leaf' | 'lower' | 'lowerLeaf';
  volumeNanovdbAccessor?: 'segment' | 'lookup';
  /**
   * #70: with `volumeGridSource: 'nanovdb'` and `volumeMajorant: 'brick'` (the kernels' DDA-style walk), where the bounds come from. `'brick'` (default): the pool's brick range. `'nodeMax'` (page arg `pt_nvdb_majorant=nodeMax`): the NanoVDB tree's own node maxima, no brick range built;
   * the module takes the vendored reader (so `volumeNanovdbCache` does not apply). Opt-in, A/B only: timing in the quiet pass (QUIET-PASS "#70").
   */
  volumeNanovdbMajorant?: 'brick' | 'nodeMax';
  /** P5.v15 / P5.v16: `volumes.outputs` (megakernel): uploads `vol_order01`, `vol_orders2plus`, `vol_transmittance`, `vol_stderr`, `vol_first_scatter` next to the image. */
  volumeOutputs?: boolean;
  /** P5.v18: the grid texture format (`r16float` rounds the density to f16 first). */
  volumeGridFormat?: 'r32float' | 'r16float' | 'r8unorm';
  /** maxDepth override (the scene's own otherwise). */
  maxDepth?: number;
  /** V1.3: separate cap for medium scatter events (`integrator.volumes.separateDepth`); surface vertices keep `maxDepth`. Unset = media count toward `maxDepth` as before. */
  maxVolumeDepth?: number;
  /** rrStartDepth override: a number, or 0 for off; the scene's own otherwise. */
  rrStartDepth?: number;
  /** Sun angular radius override in radians (0 = delta light, as pbrt and Mitsuba); the scene's own otherwise. A/B for V35. */
  sunAngularRadius?: number;
  /** Light-selection weights for NEE (P1.4f): `power` (default), `kind`, `{ capped: share }`. Noise only. */
  lightSelection?: LightSelection;
  /** How an environment map is sampled (P2.8a, `pt_env_sampler`): `cdf` (default), `alias2d`, `aliasHier`. Same pdf; noise and speed differ. Needs `envSampling: 'importance'` (the default with a map). */
  envSampler?: EnvSampler;
  /**
   * P1.4c6 (V490-V494): textured emitters in NEE. `off` (default, V52: found by BSDF sampling only), `uniform` (a light, a point uniform over the area, radiance read from the
   * texture there), `luminance` (the point follows the texture's luminance over the triangle). Same estimator in the mean, different noise.
   */
  texEmitters?: 'off' | 'uniform' | 'luminance';
  /** `luminance`: largest table side per triangle (default 8). */
  texEmitterGrid?: number;
  /** `lightSelection: 'grid'` (R5): cells, candidates per cell, pGlobal and the global fallback's weights. Page args `pt_grid_cells`, `pt_grid_k`, `pt_grid_pg`, `pt_grid_global`. */
  lightGridOptions?: LightGridOptions;
  /** How `rtSampleLight` reads those probabilities (P2.35): `alias` (default) or `guide` (CDF + guide table, same pmf; images agree in distribution, only the memory access pattern differs). */
  lightSampler?: 'alias' | 'guide';
  /** Guide table bucket count (default: one per light). */
  guideBuckets?: number;
  /** `textureLod: 'cone'` only: scale of the ray cone's starting spread. `'auto'` (default) = pbrt-v4's `max(1/8, 1/sqrt(spp))` of the render's spp; or a number (1 = a full pixel). */
  textureConeScale?: number | 'auto';
  /** `textureLod: 'cone'` only (issue #52, V885-V889): `curvature` widens the cone after curved specular reflectors, `aniso` filters an ellipse (`'grad'` = hardware `textureSampleGrad` with a max-anisotropy sampler, `'taps'` = trilinear taps along the major axis, `anisoMax` taps / ratio). Page args `pt_tex_curvature=1`, `pt_tex_aniso=grad|taps`, `pt_tex_aniso_max=N`. Off by default (kernels stay byte-identical). */
  textureFilter?: { curvature?: boolean; aniso?: 'grad' | 'taps'; anisoMax?: number };
  /**
   * OpenPBR layering (P2.21; only scenes with an `openpbr` material read these). `layering` default `'stochastic'`, pbrt's `coateddiffuse` walk,
   * the reference mode (the class B scenes agree with the reference only this way: `albedo` OpenPBR scaling is ~0.2 brighter on a bright
   * base, bsdf.md); `'albedo'` is the cheap default of the library. `albedoBase` (albedo only) `'openpbr'` | `'internal'`; `exitMis`, `layerDepth`
   * (walk length, default 64 as the exporters' `maxdepth`) and `layerThickness` (default 1e-6, the exporters' transparent layer) are the stochastic walk's.
   */
  layering?: 'albedo' | 'stochastic';
  albedoBase?: 'openpbr' | 'internal';
  /** P2.32b (albedo layering, internal base): fitted correction of the base lobe, `'none'` (default) | `'lut'` | `'texture'`. */
  albedoCorrection?: 'none' | 'lut' | 'texture';
  /** R1.v (V555, with `materialLod: 'secondary'`): `'match'` applies the full material's `albedoCorrection` to the reduced base too (own table); default `'none'` = V214. */
  reducedCorrection?: 'none' | 'match';
  exitMis?: 'pbrt' | 'none';
  layerDepth?: number;
  layerThickness?: number;
  /** Tint thin-walled transmission by `transmission_color` (default true; pbrt and Mitsuba `thindielectric` cannot tint, so the reference differs on tinted thin walls). */
  transmissionTint?: boolean;
  /** V610: `'stochastic'` takes a fractional `coatWeight` / `transmissionWeight` layer with probability = weight (OpenPBR's linear mix); `'threshold'` (default) is the old 0.5 cut. Page arg `pt_weight_blend`. */
  weightBlend?: 'threshold' | 'stochastic';
  /** P2.29b (V640): keep the specular lobe / coat of a diffuse-transmitting material as a layer over its diffuse reflection + transmission (albedo layering; forces `layering: 'albedo'`). Default off (V495). Page arg `pt_dt_layer`. */
  diffTransLayer?: boolean;
  /** S12 (V840): render `base_diffuse_roughness` with the EON lobe (albedo layering under a coat / specular interface; forces `layering: 'albedo'` when a layered material has it). Default (D43): on for a table that carries the field, `pt_diffuse_roughness=0` = Lambert. Page arg `pt_diffuse_roughness`. */
  diffuseRoughness?: boolean;
  /** S12 (V842): render `coat_color` as the coat's absorption over the base (albedo layering; forces `layering: 'albedo'` for such materials). Default (D43): on for a table with a non-white coat colour, `pt_coat_color=0` = clear coat. Page arg `pt_coat_color`. */
  coatColor?: boolean;
  /** S12 (V841): metals use the F0 / F82-tint Fresnel (`specular_color` tints the edge). Default (D43): on for a metal with a non-white tint or a specular weight other than 1, `pt_f82=0` = the complex Fresnel of the k derived from the base colour. Page arg `pt_f82`. */
  f82?: boolean;
  /** Render `openpbr` materials that use lobes we do not implement (fuzz, thin film, dispersion, subsurface, anisotropy) with those lobes ignored, instead of skipping the scene. Default false. */
  coverage?: boolean;
  /**
   * Source of the anisotropy axis (P2.26): `'attribute'` (default) the glTF `TANGENT` the web export carries, interpolated and made orthogonal to the
   * shading normal; `'uv'` dp/du of each triangle's uvs (`uvTangents`), the tangent pbrt-v4 and Mitsuba 3 derive themselves.
   */
  tangent?: 'attribute' | 'uv';
  /** Scrambling seed base. */
  seed?: number;
  /** Scheduler (P3.1): `megakernel` (default) or `wavefront` (queues + indirect dispatch; same estimator, alpha MASK in intersect and shadow (P3.7)). The `pt-wavefront` renderer id sets it. */
  scheduler?: 'megakernel' | 'wavefront';
  /** Wavefront scheduling (P3.2): `refill` starts a slot's next sample inline when its path ends (A/B; `finish()` drains the tail inside the timed region), `layers` = slots per pixel (needs refill). */
  refill?: boolean | 'inline' | 'batch' | 'ordered' | 'primary';
  refillThreshold?: number;
  /** Wavefront queue appends (P3.3): `atomic` (default), `subgroup` (one `atomicAdd` per subgroup) or `auto` (subgroup when the device has the feature). */
  appends?: 'atomic' | 'subgroup' | 'auto';
  /** Wavefront block sorting (P3.4): `none` (default), `material` (shade queue by material), `octant` (next queue by ray octant) or `both`. */
  sort?: 'none' | 'material' | 'octant' | 'both';
  /** P3.9: pick scheduler, refill, layers, appends and sort with `ptwfAutoPolicy` from the film, maxDepth and the device (overrides those settings; the choice is recorded in the row's stats). */
  auto?: boolean;
  /** Wavefront slots per pixel (needs refill); `'auto'` (P3.5, page arg `pt_layers=auto`) sizes it from the film and the device limits (`ptwfAutoLayersForFilm`; the pick is the `wf_layers` stat). */
  layers?: number | 'auto';
  /** P3.8 (page arg `pt_wf_stage_timing=1`, wavefront only): per-kernel-kind GPU time split (`wf_stage_ms_per_spp_<kind>` stats); every dispatch is its own timed pass, so the row is `instrumented` (not a timing). */
  stageTiming?: boolean;
  /** P3.5 tile / slab mode of the wavefront (page arg `pt_tiles=1|ROWS|maxpaths:N`): the film in row slabs whose state fits the device's binding limit; per-pixel identical images. Plain scheduler only. */
  tiles?: boolean | { rows?: number; maxPaths?: number };
  /** Scene copy binding (P3.11): `split` (two storage buffers) or `packed` (one). Default: the library default (`DEFAULT_SCENE_PACKING`, `packed` since D32). Images are per-pixel identical; only the addressing differs. */
  scenePacking?: 'split' | 'packed';
  /** P1.4e (page arg `pt_scene_chunk=<log2>`): force the chunked scene copy with data chunks of `2^N` words (`chooseSceneCopyPacking`, table placement = `scenePacking`): a check of the chunked addressing on a scene that would fit one binding. */
  sceneChunkLog2?: number;
  /** bvh scene options (X1.i, D25; page args `pt_bvh`, `pt_bvh_decode`, `pt_bvh_walk`): `nodeFormat` `bvh4` (default since D42) | `quantized` (binary) | `f32` | the experimental `cwbvh8` (hits are the same, tie order aside); `decode` `exact` | `folded` (wide only, default folded); `walk` `nested` | `single` (bvh4 only). */
  /** Texture mip levels (X5, page arg `pt_mips`): `gpu` (default since D34: level 0 only on the CPU, levels 1+ by `@pmndrs/downsampler` in `uploadSceneCopy`; codes differ from the CPU chain by up to 2) or `cpu` (every level built in `buildSceneTextures`). */
  mips?: 'cpu' | 'gpu';
  /** Texture binding (P1.4c2, page arg `pt_tex_binding`): `arrays` (default, every device) or `table` (resource table, Tier 3; megakernel only; Chrome on Metal fails compute passes with a table, V296). Same texels: images equal `arrays` unless `arrays` had to merge buckets. */
  textureBinding?: 'arrays' | 'table';
  bvh?: { nodeFormat?: NodeFormat; decode?: 'exact' | 'folded'; walk?: 'nested' | 'single' };
  /** Sample passes per submit. Default 8 (the wavefront clamps it to what its params ring takes at the scene's maxDepth). */
  passesPerSubmit?: number;
  /**
   * Denoise the final frame with OIDN (`denoise: 'oidn'`, P2 exit item): needs the AOVs (turned on here). The raw image stays the result (metrics run on it);
   * the denoised one is an extra image (`extraImages`, uploaded as `<name>__denoised`). Page arg `pt_denoise=oidn`. Quality only, never in a timed region.
   */
  denoise?: 'oidn';
  /** OIDN weights base URL for the Denoiser package (`.tza` files); default `/@fs/<Denoiser checkout>/packages/denoiser/tzas` of the bench server. */
  denoiseTzaUrl?: string;
  /** P4.1: mode preset (`reference | preview | realtime`, `modes.ts`); explicit settings win. Not for the progressive matrix runs of `realtime` (its `frame` outputs need one encode per frame: `realtime-check` drives those). */
  mode?: PtMode;
  /** P4.1: name of the blue-noise texture the `bluenoise` sampler reads (default `gf-vec2-64`; our own textures, `packages/raytracer/assets/bluenoise`). */
  blueNoise?: string;
  /** Kernel text options (P2.10): drop unreachable declarations / shorten top-level names. Default true; false is the A/B baseline. */
  prune?: boolean;
  shortenNames?: boolean;
}

/**
 * P5: the RGB -> spectrum table of resolution `res`: the prebuilt `bench/assets/generated/rgb2spec-<res>.f32` (`node bench/spectral-table.ts`) when the server has it, else
 * undefined (the kernel then fits it in the page: ~4 s at res 64).
 */
async function fetchSpectralTable(res: number): Promise<Rgb2SpecTable | undefined> {
  try {
    const r = await fetch(`${benchAssets}/generated/rgb2spec-${res}.f32`);
    if (!r.ok) return undefined;
    const data = new Float32Array(await r.arrayBuffer());
    return data.length === 3 * res * res * res * 3 ? { res, data } : undefined;
  } catch {
    return undefined;
  }
}

/** Concatenates glb primitives (already world space) into one triangle mesh. */
function mergeMeshes(parts: readonly TriangleMesh[]): TriangleMesh {
  let vertices = 0;
  let indices = 0;
  for (const part of parts) {
    vertices += part.positions.length / 3;
    indices += part.indices.length;
  }
  const positions = new Float32Array(vertices * 3);
  const normals = new Float32Array(vertices * 3);
  const out = new Uint32Array(indices);
  let vOffset = 0;
  let iOffset = 0;
  for (const part of parts) {
    positions.set(part.positions, vOffset * 3);
    normals.set(part.normals, vOffset * 3);
    for (let i = 0; i < part.indices.length; i++) out[iOffset + i] = part.indices[i]! + vOffset;
    vOffset += part.positions.length / 3;
    iOffset += part.indices.length;
  }
  return { positions, normals, indices: out };
}

export const PT_ADAPTER_ID = 'pt-megakernel';
export const PT_WAVEFRONT_ADAPTER_ID = 'pt-wavefront';

/** Why an `openpbr` material is not rendered exactly: the OpenPBR lobes the megakernel does not have yet (P2.23+, class C), or null. */
export function openPbrUnsupported(desc: MaterialDesc, options: { spectral?: boolean } = {}): string | null {
  if (desc.type !== 'openpbr') return null;
  const m = resolveOpenPbr(desc);
  const missing: string[] = [];
  if (m.transmissionDispersionScale > 0 && !options.spectral) missing.push('dispersion (needs pt_spectral=1: P2.28 / P5)');
  // P2.26: anisotropic metals have the tangent frame and the split GGX alphas; a dielectric lobe (and a coat over the metal) is still isotropic
  if (m.specularRoughnessAnisotropy > 0 && (m.baseMetalness === 0 || m.coatWeight > 0)) missing.push('anisotropy on a dielectric or under a coat (P2.26 does metals only)');
  return missing.length > 0 ? `uses ${missing.join(', ')}, not implemented` : null;
}

const toImage = (image: PtImage): Image => ({ width: image.width, height: image.height, channels: 4, data: image.data });

export class PtMegakernelAdapter implements RendererAdapter {
  readonly info: RendererInfo;
  readonly features: FeatureSupport = {
    materials: ['diffuse', 'conductor', 'dielectric', 'black', 'pbr', 'openpbr', 'interface'],
    media: true,
    materialUnsupported: (m) => (this.settings.coverage ? null : openPbrUnsupported(m, { spectral: !!this.settings.spectral })),
    textures: true,
    emissiveMeshes: true,
    directionalLight: true,
    punctualLight: true,
    environment: ['uniform', 'hdri'],
    fileGeometry: true,
    rawOutput: true,
    notes:
      'Megakernel, NEE (one shadow ray) + power-heuristic MIS, Owen-Sobol, f32 accumulation. A sun with an angular radius is sampled as a cone (the references use a delta light). ' +
      '`openpbr`: metal (complex Fresnel from base colour), stochastic metalness mix, thick and thin-walled dielectric, absorbing interior medium (Beer), dielectric-over-diffuse and coat via the layered BSDF (stochastic in reference mode), emission; fuzz, thin film, dispersion, subsurface and anisotropy skip the scene (`pt_coverage=1` renders them ignored). ' +
      'File geometry (Sponza) comes from the shared web glb export. HDR environment maps (equirect PFM): bilinear lookup, luminance importance sampling with MIS.',
  };

  gpuContext: GpuContext | null = null;
  /** The adapter / device / caps `load` got (V7.4); set `sharedDevice` of another adapter to this before `load` to run both on one device (textures can then be shared). */
  deviceHandle: { adapter: GPUAdapter; device: GPUDevice; caps: ReturnType<typeof detectCaps> } | null = null;
  sharedDevice: { adapter: GPUAdapter; device: GPUDevice; caps: ReturnType<typeof detectCaps> } | null = null;
  approximations: string[] = [];
  /** Extra images of the last `render` (AOVs, counter heatmaps, the denoised frame): the competitor page uploads them next to the main image. */
  extraImages: { name: string; image: Image }[] = [];
  /** AOVs and counters of the last `render` (when `aovs` / `counters` are on). */
  lastAovs: PtAovs | null = null;
  lastCounters: PtCounters | null = null;
  /** R4: the scene has alpha MASK materials, so the kernel counts cutout steps (`counter_alpha_steps`). */
  private alphaMaskCounted = false;
  private settings: PtAdapterSettings;
  /** The scheduler instance (`PtMegakernel` or `PtWavefront`), for checks that bind hook buffers or read outputs themselves. */
  get renderer(): PtMegakernel | PtWavefront | null {
    return this.kernel;
  }
  private kernel: PtMegakernel | PtWavefront | null = null;
  private trace: TraceSceneBuffers | null = null;
  private sceneBuffers: SceneCopyBuffers | null = null;
  /** The packing the kernels are built with (`scenePacking`, or the chunked one `sceneChunkLog2` chose); undefined = the library default. */
  private packing: SceneCopyBuffers['packing'] | undefined;
  private scene: SceneDesc | null = null;
  private lastStats: Record<string, number> = {};
  /** P1.13b: CPU milliseconds of `rtAssertTraceScene` in the last `load` (`validate`), null when it did not run. */
  private validateMs: number | null = null;
  private limits: { maxDepth: number; rrStartDepth?: number; maxVolumeDepth?: number } = { maxDepth: 1 };
  /** `primary: 'vbuffer'`: the bench rasteriser that writes the V-buffer before each sample (not part of the library). */
  private raster: VbufferRaster | null = null;
  private lastLoad: { caps: Caps; copy: SceneCopy; input: SceneCopyInput } | null = null;
  private lastKernelOptions: PtMegakernelOptions | null = null;
  /** P1.7: the grid pool of `volumeGridSource: 'nanovdb'` (owned here; the kernels of `createKernel` / `createWavefrontKernel` read it too). */
  private nano: NanovdbBuild | null = null;
  /** P1.7: the pool's bytes against the dense texture (`volumeGridSource: 'nanovdb'`), else null. */
  get nanovdbMemory(): NanovdbBuild['memory'] | null {
    return this.nano?.memory ?? null;
  }

  /**
   * Check pages: another megakernel on the same device and scene copy, built from this adapter's own kernel options (materials, textures, alpha mask, environment, mode) with
   * `integrator` overrides merged over them (`restir: null` drops ReSTIR). Film, camera, limits and seed are set as in `load`; the caller destroys it.
   */
  async createKernel(override: { integrator?: PtIntegratorOptions; blueNoise?: string } = {}): Promise<PtMegakernel> {
    const base = this.lastKernelOptions;
    if (!base || !this.trace || !this.sceneBuffers || !this.gpuContext || !this.scene || !this.lastLoad) throw new Error('pt-megakernel: load() first');
    const integrator = { ...base.integrator, ...override.integrator } as PtIntegratorOptions;
    const blueNoise = integrator.sampler === 'bluenoise' && !base.blueNoise ? await fetchBlueNoise(blueNoiseAssets, override.blueNoise ?? 'gf-vec2-64') : base.blueNoise;
    const kernel = await PtMegakernel.create(this.gpuContext.device, this.lastLoad.caps, { ...base, ...(blueNoise ? { blueNoise } : {}), integrator });
    kernel.setScene(this.trace, this.sceneBuffers);
    kernel.setFilm(this.scene.film.width, this.scene.film.height);
    kernel.setCamera(this.scene.camera);
    kernel.setLimits(this.limits);
    kernel.setSeed(this.settings.seed ?? 0);
    return kernel;
  }
  /**
   * Check pages (P4.1b / P4.2a): a WAVEFRONT kernel on the same device and scene copy, from this adapter's kernel options (as `createKernel`, whatever scheduler the adapter itself runs), with
   * `integrator` overrides merged over them. The plain scheduler (no refill) unless `wavefront` says otherwise. Film, camera, limits and seed are set as in `load`; the caller destroys it.
   */
  async createWavefrontKernel(override: { integrator?: PtIntegratorOptions; blueNoise?: string; wavefront?: Partial<PtWavefrontOptions> } = {}): Promise<PtWavefront> {
    const base = this.lastKernelOptions;
    if (!base || !this.trace || !this.sceneBuffers || !this.gpuContext || !this.scene || !this.lastLoad) throw new Error('pt-megakernel: load() first');
    const integrator = { ...base.integrator, ...override.integrator } as PtIntegratorOptions;
    const blueNoise = integrator.sampler === 'bluenoise' && !base.blueNoise ? await fetchBlueNoise(blueNoiseAssets, override.blueNoise ?? 'gf-vec2-64') : base.blueNoise;
    const kernel = await PtWavefront.create(this.gpuContext.device, this.lastLoad.caps, { ...base, ...(blueNoise ? { blueNoise } : {}), integrator, ...(override.wavefront ?? {}) });
    kernel.setScene(this.trace, this.sceneBuffers);
    kernel.setFilm(this.scene.film.width, this.scene.film.height);
    kernel.setCamera(this.scene.camera);
    kernel.setLimits(this.limits);
    kernel.setSeed(this.settings.seed ?? 0);
    return kernel;
  }
  /** What the last `load` built, for checks that drive the primary-hit path themselves (`vbuffer-check`): the device's caps, the CPU scene copy and its input, the V-buffer rasteriser and the GPU buffers. */
  get debug(): { caps: Caps; copy: SceneCopy; input: SceneCopyInput; raster: VbufferRaster | null; trace: TraceSceneBuffers; sceneBuffers: SceneCopyBuffers } {
    if (!this.lastLoad || !this.trace || !this.sceneBuffers) throw new Error('pt-megakernel: load() first');
    return { ...this.lastLoad, raster: this.raster, trace: this.trace, sceneBuffers: this.sceneBuffers };
  }

  constructor(settings: PtAdapterSettings = {}, id?: string) {
    // OIDN needs albedo + normal.
    this.settings = settings.denoise ? { ...settings, aovs: true } : settings;
    this.info = {
      id: id ?? (settings.scheduler === 'wavefront' ? PT_WAVEFRONT_ADAPTER_ID : PT_ADAPTER_ID),
      name: settings.scheduler === 'wavefront' ? '@pmndrs/pathtracer wavefront' : '@pmndrs/pathtracer megakernel',
      version: '0.0.0',
      commit: 'workspace',
      backend: 'webgpu',
      config: {
        scheduler: settings.scheduler ?? 'megakernel',
        ...(settings.scheduler === 'wavefront' ? { refill: settings.refill === true ? 'inline' : settings.refill || 'off', refillThreshold: settings.refillThreshold ?? 0.25, layers: settings.layers ?? 1 } : {}),
        ...(settings.scheduler === 'wavefront' && settings.tiles ? { tiles: settings.tiles } : {}),
        ...(settings.scheduler === 'wavefront' && settings.appends && settings.appends !== 'atomic' ? { appends: settings.appends } : {}),
        ...(settings.scheduler === 'wavefront' && settings.sort && settings.sort !== 'none' ? { sort: settings.sort } : {}),
        ...(settings.alphaPolicy && settings.alphaPolicy !== 'exact' ? { alphaPolicy: settings.alphaPolicy } : {}),
        ...(settings.alphaBlend === false ? { alphaBlend: false } : {}),
        ...(settings.alphaShadow && settings.alphaShadow !== 'policy' ? { alphaShadow: settings.alphaShadow, ...(settings.alphaShadow === 'roulette' ? { alphaRoulette: settings.alphaRoulette ?? 0.25 } : {}), ...(settings.alphaShadow === 'firstK' ? { alphaFirstK: settings.alphaFirstK ?? 1 } : {}), ...(settings.alphaShadow === 'transmit' ? { alphaTransmit: settings.alphaTransmit ?? 0.5 } : {}) } : {}),
        ...(settings.volumeShadow ? { volumeShadow: settings.volumeShadow } : {}),
        ...(settings.volumeMajorant ? { volumeMajorant: settings.volumeMajorant } : {}),
        ...(settings.volumeFreeFlight && settings.volumeFreeFlight !== 'delta' ? { volumeFreeFlight: settings.volumeFreeFlight } : {}),
        ...(settings.volumeTrRoulette !== undefined ? { volumeTrRoulette: settings.volumeTrRoulette } : {}),
        ...(settings.volumeForcedNee !== undefined ? { volumeForcedNee: settings.volumeForcedNee } : {}),
        ...(settings.volumeMarch ? { volumeMarch: settings.volumeMarch } : {}),
        ...(settings.volumeStack ? { volumeStack: true } : {}),
        ...(settings.volumeEquiangular !== undefined ? { volumeEquiangular: settings.volumeEquiangular } : {}),
        ...(settings.volumeForcedGrid ? { volumeForcedGrid: true } : {}),
        ...(settings.volumeGridProposal === 'density' ? { volumeGridProposal: 'density' as const } : {}),
        ...(settings.volumeGridProposalBins ? { volumeGridProposalBins: settings.volumeGridProposalBins } : {}),
        ...(settings.volumeDensityFilter === 'hardware' || settings.volumeDensityFilter === 'stochastic' ? { volumeDensityFilter: settings.volumeDensityFilter } : {}),
        ...(settings.volumeGridLayout === 'atlas' ? { volumeGridLayout: 'atlas' } : {}),
        ...(settings.volumeDisable?.length ? { volumeDisable: settings.volumeDisable.join('+') } : {}),
        ...(settings.volumeGridSource === 'nanovdb' ? { volumeGridSource: 'nanovdb', volumeNvdb: settings.volumeNvdb ?? 'build', volumeNanovdbCache: settings.volumeNanovdbCache ?? 'lower', volumeNanovdbAccessor: settings.volumeNanovdbAccessor ?? 'segment', ...(settings.volumeNanovdbMajorant === 'nodeMax' ? { volumeNanovdbMajorant: 'nodeMax' } : {}) } : {}),
        ...(settings.volumeOutputs ? { volumeOutputs: 1 } : {}),
        ...(settings.volumeGridFormat ? { volumeGridFormat: settings.volumeGridFormat } : {}),
        ...(settings.primary === 'vbuffer' ? { primary: 'vbuffer' } : {}),
        ...(settings.scenePacking ? { scenePacking: settings.scenePacking } : {}),
        ...(settings.sceneChunkLog2 !== undefined ? { sceneChunkLog2: settings.sceneChunkLog2 } : {}),
        ...(settings.bvh && Object.keys(settings.bvh).length ? { bvh: settings.bvh } : {}),
        ...(settings.mips === 'cpu' ? { mips: 'cpu' } : {}),
        ...(settings.textureBinding === 'table' ? { textureBinding: 'table' } : {}),
        sampler: settings.sampler ?? 'owen-sobol',
        ...(settings.mode ? { mode: settings.mode } : {}),
        ...(settings.sampler === 'bluenoise' || settings.mode === 'realtime' ? { blueNoise: settings.blueNoise ?? 'gf-vec2-64', ...(settings.blueNoiseShift ? { blueNoiseShift: settings.blueNoiseShift } : {}), ...(settings.blueNoisePairs ? { blueNoisePairs: settings.blueNoisePairs } : {}) } : {}),
        ...(settings.frame ? { frame: true } : {}),
        nee: settings.nee ?? true,
        envSampling: settings.envSampling ?? 'auto',
        ...(settings.envSampler && settings.envSampler !== 'cdf' ? { envSampler: settings.envSampler } : {}),
        sunVisible: settings.sunVisible ?? false,
        positions: settings.positions ?? 'barycentric',
        ...(settings.sunAngularRadius !== undefined ? { sunAngularRadius: settings.sunAngularRadius } : {}),
        vndf: settings.vndf ?? 'standard',
        transport: settings.transport ?? 'radiance',
        ...(settings.msCompensation === 'turquin' ? { msCompensation: 'turquin' } : {}),
        ...(settings.maxDepth !== undefined ? { maxDepth: settings.maxDepth } : {}),
        ...(settings.maxVolumeDepth !== undefined ? { maxVolumeDepth: settings.maxVolumeDepth } : {}),
        ...(settings.rrStartDepth !== undefined ? { rrStartDepth: settings.rrStartDepth } : {}),
        seed: settings.seed ?? 0,
        ...(settings.counters ? { counters: true } : {}),
        ...(settings.walkTripBudget != null ? { walkTripBudget: settings.walkTripBudget } : {}),
        ...(settings.validate ? { validate: true } : {}),
        ...(settings.counters && settings.countWalk ? { countWalk: true } : {}),
        ...(settings.aovs || settings.denoise ? { aovs: true } : {}),
        ...(settings.denoise ? { denoise: settings.denoise } : {}),
        lightSelection: lightSelectionName(settings.lightSelection ?? DEFAULT_LIGHT_SELECTION),
        ...(settings.texEmitters && settings.texEmitters !== 'off' ? { texEmitters: settings.texEmitters, ...(settings.texEmitterGrid ? { texEmitterGrid: settings.texEmitterGrid } : {}) } : {}),
        ...(settings.lightSelection === 'grid' ? { lightGrid: JSON.stringify(settings.lightGridOptions ?? {}) } : {}),
        ...(settings.secondaryRis ? { secondaryRis: settings.secondaryRis } : {}),
        ...(settings.lightSampler === 'guide' ? { lightSampler: 'guide', ...(settings.guideBuckets ? { guideBuckets: settings.guideBuckets } : {}) } : {}),
        textureLod: settings.textureLod ?? 0,
        layering: settings.layering ?? 'stochastic',
        ...(settings.albedoBase ? { albedoBase: settings.albedoBase } : {}),
        ...(settings.albedoCorrection && settings.albedoCorrection !== 'none' ? { albedoCorrection: settings.albedoCorrection } : {}),
        ...(settings.reducedCorrection === 'match' ? { reducedCorrection: 'match' } : {}),
        ...(settings.exitMis ? { exitMis: settings.exitMis } : {}),
        layerDepth: settings.layerDepth ?? 64,
        layerThickness: settings.layerThickness ?? 1e-6,
        ...(settings.restir ? { restir: JSON.stringify(resolveRestirOptions(settings.restir)) } : {}),
        ...(settings.spectral ? { spectral: JSON.stringify(settings.spectral) } : {}),
        ...(settings.materialLod === 'secondary' ? { materialLod: 'secondary', materialLodDepth: settings.materialLodDepth ?? 1 } : settings.materialLod === 'full' ? { materialLod: 'full' } : {}),
        transmissionTint: settings.transmissionTint ?? true,
        ...(settings.weightBlend === 'stochastic' ? { weightBlend: 'stochastic' } : {}),
        ...(settings.diffTransLayer ? { diffTransLayer: true } : {}),
        ...(settings.diffuseRoughness !== undefined ? { diffuseRoughness: settings.diffuseRoughness } : {}),
        ...(settings.coatColor !== undefined ? { coatColor: settings.coatColor } : {}),
        ...(settings.f82 !== undefined ? { f82: settings.f82 } : {}),
        ...(settings.textureLod === 'cone' ? { textureConeScale: settings.textureConeScale ?? 'auto' } : {}),
        ...(settings.textureFilter ? { textureFilter: JSON.stringify(settings.textureFilter) } : {}),
      },
    };
  }

  /** The environment sampling in force: the setting, else importance for a map and uniform otherwise. */
  private envSampling(hasMap: boolean): NonNullable<PtAdapterSettings['envSampling']> {
    return this.settings.envSampling ?? (hasMap ? 'importance' : 'uniform');
  }

  async load(scene: SceneDesc): Promise<{ loadMs: number; compileMs?: number }> {
    const t0 = performance.now();
    this.scene = scene;
    if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
    const shared = this.sharedDevice;
    const adapter = shared ? shared.adapter : await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
    const { device, caps } = shared ? { device: shared.device, caps: shared.caps } : await requestDeviceForCaps(adapter, detectCaps(adapter), { label: this.info.id });
    this.deviceHandle = { adapter, device, caps };
    // Imported here: page-client reads `location` when loaded, so the module must not load in Node (unit tests import this file).
    const { summarizeAdapter } = await import('../../runner/page-client.ts');
    this.gpuContext = { adapter, device, summary: summarizeAdapter(adapter) };

    const files = scene.meshes.filter((mesh) => mesh.geometry.type === 'file');
    let resolveFile: ((geometry: unknown, mesh: MeshDesc) => TriangleMesh) | undefined;
    let fileMeshes: MeshDesc[] = [];
    const instanceMatrices = new Map<number, number[][]>(); // scene mesh index -> the instance matrices of the web export (S8)
    if (files.length > 0) {
      const { glb, approximations, images } = await fetchSceneGlb(scene);
      this.approximations = approximations;
      // glTF image textures: the Node exporter decoded them (export-scenes.ts); the scene copy reads them through the registered loader
      if (images.size > 0) {
        setImageTextureLoader((desc) => {
          const image = images.get(`${desc.path}#${desc.image}`);
          if (!image) throw new Error(`pt-megakernel: texture ${desc.path}#${desc.image} is not in the web export of '${scene.name}'`);
          return image;
        });
      }
      const nodes = readGlbNodes(glb);
      const prims = nodes.map((n) => n.prim);
      if (scene.meshes.some((mesh) => mesh.instances)) {
        // S8 (V915): an instanced mesh is ONE glTF mesh with a node (matrix) per instance, every other mesh one world-space node, all in scene order. The instances are read back from the glb.
        let cursor = 0;
        const byMesh = new Map<MeshDesc, GlbPrimitive>();
        scene.meshes.forEach((mesh, i) => {
          if (mesh.instances) {
            const found = glbInstancedMesh(nodes, i);
            if (found.matrices.length !== mesh.instances.length) throw new Error(`pt-megakernel: scene '${scene.name}' mesh '${mesh.name}' has ${mesh.instances.length} instances but the web export has ${found.matrices.length}`);
            byMesh.set(mesh, found.mesh);
            instanceMatrices.set(i, found.matrices);
            cursor += found.matrices.length;
          } else {
            const node = nodes[cursor++];
            if (!node || node.matrix) throw new Error(`pt-megakernel: scene '${scene.name}' mesh '${mesh.name}': the web export's node ${cursor - 1} is not a world-space mesh (stale export?)`);
            byMesh.set(mesh, node.prim);
          }
        });
        if (cursor !== nodes.length) throw new Error(`pt-megakernel: scene '${scene.name}': the web export has ${nodes.length} mesh nodes, the scene needs ${cursor}`);
        resolveFile = (_g, mesh) => byMesh.get(mesh) as TriangleMesh;
        fileMeshes = files;
      } else if (prims.length === scene.meshes.length) {
        // The export has one node per mesh, in scene order, already in world space (Tier 1 glTF scenes: one file mesh per glTF material).
        const byMesh = new Map(scene.meshes.map((mesh, i) => [mesh, prims[i] as TriangleMesh]));
        resolveFile = (_g, mesh) => byMesh.get(mesh) as TriangleMesh;
        fileMeshes = files;
      } else {
        if (files.length > 1) throw new Error(`pt-megakernel: scene '${scene.name}' has ${files.length} file meshes but the web export has ${prims.length} nodes for ${scene.meshes.length} meshes`);
        const merged = mergeMeshes(prims);
        resolveFile = () => merged;
        fileMeshes = files;
      }
    }
    let hdriMap: Image | undefined;
    if (scene.environment?.type === 'hdri') {
      const url = `${benchAssets}/${scene.environment.path}`;
      const response = await fetch(url);
      if (!response.ok) throw new Error(`environment ${scene.environment.path}: HTTP ${response.status}. Run: node bench/scenes/tier0/generate-assets.ts`);
      hdriMap = readPFM(await response.arrayBuffer());
    }
    let input = sceneDescToCopyInput(scene, { ...(resolveFile ? { resolveFile: resolveFile as never } : {}), ...(hdriMap ? { hdriMap } : {}) });
    // The glb is baked into world space (the exporter applied each mesh's transform): the instance transform must not apply it again.
    // An instanced mesh (S8) is the opposite: its local geometry stays local and the instance matrices are the glb's nodes.
    for (const mesh of fileMeshes) {
      const index = scene.meshes.indexOf(mesh);
      if (mesh.instances) {
        const matrices = instanceMatrices.get(index)!;
        input.instances.filter((inst) => inst.meshIndex === index).forEach((inst, k) => { inst.objectToWorld = [...matrices[k]!]; });
      } else input.instances.filter((inst) => inst.meshIndex === index).forEach((inst) => { inst.objectToWorld = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; });
    }
    if (this.settings.tangent === 'uv') for (const mesh of input.meshes) if (mesh.tangents && mesh.uvs) mesh.tangents = uvTangents({ positions: mesh.positions, indices: mesh.indices ? Uint32Array.from(mesh.indices) : Uint32Array.from({ length: mesh.positions.length / 3 }, (_, i) => i), uvs: mesh.uvs as Float32Array });
    if (input.sun && this.settings.sunAngularRadius !== undefined) input.sun = { ...input.sun, angularRadius: this.settings.sunAngularRadius };
    // R2b `alphaShadow: 'transmit'`: every cutout card goes into the mask-`alphaMixedMask` instance group (no triangle split), the walk tells cards from the rest
    // D31: a `preview` / `realtime` mode resolves to `transmit` too (unless the caller picked another shadow mode or a solid policy), so the cards need the mask the same way.
    const modeTransmit = this.settings.alphaShadow === undefined && !!this.settings.mode && ptModePreset(this.settings.mode).integrator.alphaShadow === 'transmit' && (!this.settings.alphaPolicy || this.settings.alphaPolicy === 'exact');
    if (this.settings.alphaShadow === 'transmit' || modeTransmit) {
      const mask = this.settings.alphaMixedMask ?? INSTANCE_MASK_MIXED;
      input.instances.forEach((inst) => {
        if (inst.material !== undefined && createMaterial(input.materials[inst.material] ?? {}).alphaMode === ALPHA_MODE.mask) inst.mask = mask;
      });
    }
    // R2b `alphaShadow: 'classified'`: split the cutout cards into mixed and solid instances (and drop the transparent triangles) before the trees are built
    let alphaClasses: AlphaClassStats[] = [];
    if (this.settings.alphaShadow === 'classified') {
      if (this.settings.textureLod === 'cone') this.approximations.push("alphaShadow 'classified': the classification is exact for level-0 texture lookups; textureLod 'cone' can differ at card edges");
      const classified = classifyAlphaCards(input, { ...(this.settings.alphaMixedMask !== undefined ? { mixedMask: this.settings.alphaMixedMask } : {}) });
      input = classified.input;
      alphaClasses = classified.stats;
    }
    const builder = createMeshBvhBuilder();
    const data = await buildTraceScene(
      input.meshes.map((mesh) => ({ positions: mesh.positions, indices: mesh.indices ? Uint32Array.from(mesh.indices) : null })),
      input.instances.map((instance) => ({ ...instance, static: true })),
      { build: (geometry) => builder.build(geometry), mergeStaticInstances: true, nodeFormat: this.settings.bvh?.nodeFormat ?? (this.settings.counters && this.settings.countWalk ? 'quantized' : RT_DEFAULT_NODE_FORMAT) }, // bvh's counted walk exists for the binary format only
    );
    builder.dispose();
    // P1.13b: check the tree before it reaches the GPU (a cyclic one hangs the dispatch); the cost goes to the stats.
    this.validateMs = null;
    if (this.settings.validate) this.validateMs = rtAssertTraceScene(data).milliseconds;
    this.trace = uploadTraceScene(device, data, scene.name);
    const textureOptions = { ...(this.settings.mips === 'cpu' ? { mips: 'cpu' as const } : {}), ...(this.settings.textureBinding === 'table' ? { binding: 'table' as const } : {}) };
    const copy = buildSceneCopy({ ...input, options: { ...input.options, ...(Object.keys(textureOptions).length ? { textures: { ...input.options?.textures, ...textureOptions } } : {}), ...(this.settings.lightSelection ? { lightSelection: this.settings.lightSelection } : {}), ...(this.settings.envSampling === 'compensated' ? { envCompensated: true } : {}), ...(this.settings.lightSampler === 'guide' ? { lightSampler: 'guide' as const, ...(this.settings.guideBuckets ? { guideBuckets: this.settings.guideBuckets } : {}) } : {}), ...(this.settings.lightSelection === 'grid' && this.settings.lightGridOptions ? { lightGrid: this.settings.lightGridOptions } : {}), ...(this.settings.texEmitters && this.settings.texEmitters !== 'off' ? { texturedEmitters: this.settings.texEmitters, ...(this.settings.texEmitterGrid ? { texturedEmitterGrid: this.settings.texEmitterGrid } : {}) } : {}), ...(this.settings.envSampler ? { envSampler: this.settings.envSampler } : {}), surface: { ...input.options?.surface, positions: (this.settings.positions ?? 'barycentric') === 'barycentric' } } });
    this.packing = this.settings.sceneChunkLog2 !== undefined ? chooseSceneCopyPacking(device, copy, { chunkWordsLog2: this.settings.sceneChunkLog2, ...(this.settings.scenePacking ? { base: this.settings.scenePacking } : {}) }) : this.settings.scenePacking;
    this.sceneBuffers = uploadSceneCopy(device, copy, { label: `${scene.name} scene`, ...(this.packing ? { packing: this.packing } : {}), ...(this.settings.textureFilter?.aniso === 'grad' ? { textureAnisotropy: 16 } : {}) });
    this.lastLoad = { caps, copy, input };
    const loadMs = performance.now() - t0;

    // OpenPBR mode only when the scene has an `openpbr` material (the legacy adapter keeps the other scenes' kernel and images unchanged).
    // A metallic-roughness texture decides metalness per texel (factor x B in [0, factor]): the kernel needs both lobes and the stochastic mix, whatever the factor says.
    // MaterialX codegen (P5, approach b): the generated WGSL of the scene's `materialx` materials goes to the kernel as `integrator.materialx`.
    const mtlx = collectMaterialXPrograms(scene, input.materialNames);
    if (mtlx) this.approximations.push(...mtlx.programs.notes.map((n) => `materialx: ${n}`));
    let materials: PtMaterialOptions | null = null;
    if (Object.values(scene.materials).some((m) => m.type === 'openpbr')) {
      const modeLayered = this.settings.mode ? ptModePreset(this.settings.mode).layered : null;
      const layered: PtLayeredOptions = { layering: this.settings.layering ?? modeLayered?.layering ?? 'stochastic', maxDepth: this.settings.layerDepth ?? 64, nSamples: 1, ...((this.settings.albedoBase ?? modeLayered?.albedoBase) ? { albedoBase: (this.settings.albedoBase ?? modeLayered?.albedoBase) as 'openpbr' | 'internal' } : {}), ...(this.settings.albedoCorrection ? { albedoCorrection: this.settings.albedoCorrection } : {}), ...(this.settings.exitMis ? { exitMis: this.settings.exitMis } : {}) };
      // D37 (V711): follows the library default (stochastic for a table with fractional coat / transmission weights where the kernel supports it) unless `pt_weight_blend` says otherwise.
      const modeIntegrator = ptApplyMode({ mode: this.settings.mode, integrator: { ...(this.settings.materialLod ? { materialLod: this.settings.materialLod } : {}), ...(this.settings.restir ? { restir: {} } : {}) } }).integrator ?? {};
      const weightBlend = this.settings.weightBlend === 'stochastic' ? ('stochastic' as const) : this.settings.weightBlend === 'threshold' ? undefined : ptDefaultWeightBlend([...input.materials.map((m) => createMaterial(m)), ...(mtlx?.featureProbes ?? []).map((p) => createMaterial(p))], { restir: modeIntegrator.restir, materialLod: modeIntegrator.materialLod });
      if (weightBlend === 'stochastic' && this.settings.weightBlend === undefined) this.approximations.push('weightBlend stochastic: the library default for a table with fractional coat / transmission weights (D37, V711); pt_weight_blend=threshold is the old 0.5 cut');
      const diffTransLayer = this.settings.diffTransLayer === true;
      // D43 (V900): the S12 lobes follow the library default (on for a table that carries the field, where the kernel supports it) unless `pt_diffuse_roughness` / `pt_coat_color` / `pt_f82` say 0 or 1.
      const s12Default = ptDefaultS12Lobes([...input.materials.map((m) => createMaterial(m)), ...(mtlx?.featureProbes ?? []).map((p) => createMaterial(p))], { restir: modeIntegrator.restir, materialLod: modeIntegrator.materialLod, ...(this.settings.layering === 'stochastic' ? { layering: 'stochastic' as const } : {}) });
      const s12On = { diffuseRoughness: this.settings.diffuseRoughness ?? s12Default.diffuseRoughness === true, coatColor: this.settings.coatColor ?? s12Default.coatColor === true, f82: this.settings.f82 ?? s12Default.f82 === true };
      const s12 = { ...(s12On.diffuseRoughness ? { diffuseRoughness: true } : {}), ...(s12On.coatColor ? { coatColor: true } : {}), ...(s12On.f82 ? { f82: true } : {}) };
      if (this.settings.diffuseRoughness === undefined && s12Default.diffuseRoughness || this.settings.coatColor === undefined && s12Default.coatColor || this.settings.f82 === undefined && s12Default.f82) this.approximations.push('S12 lobes on by the library default for a table that carries the field (D43, V900); pt_diffuse_roughness=0 / pt_coat_color=0 / pt_f82=0 switch one off');
      const features = ptMaterialFeatures([...input.materials.map((m) => createMaterial(m.roughnessMetalTexture !== undefined && (m.metalness ?? 0) > 0 ? { ...m, metalness: 0.5 } : m)), ...(mtlx?.featureProbes ?? []).map((p) => createMaterial(p))], { weightBlend, ...(diffTransLayer ? { diffTransLayer } : {}), ...s12 });
      // Diffuse transmission (P2.29) is pbrt's diffusetransmission alone: the dielectric specular lobe / coat of such a material is dropped (DIVERGES V495) unless diffTransLayer (P2.29b, V640) layers it.
      if (features.diffTransLayered) {
        layered.layering = 'albedo';
        this.approximations.push('diffuse transmission layered (V640): albedo layering of the interface / coat over a diffuse reflecting + transmitting base (no pbrt or Mitsuba reference)');
      } else if (features.diffTrans && input.materials.some((m) => (m.subsurfaceWeight ?? 0) > 0 && ((m.specularWeight ?? 1) > 0 || (m.coatWeight ?? 0) > 0.5))) this.approximations.push('diffuse transmission: the dielectric specular lobe and coat are dropped (V495)');
      // S12 (V840-V842): the rough diffuse base and the coat's colour live in the albedo layering (the stochastic walk has neither); the F82 Fresnel needs no layering.
      if ((features.diffRough || features.coatColor) && layered.layering === 'stochastic') {
        layered.layering = 'albedo';
        this.approximations.push('diffuse roughness / coat colour (S12): layering albedo (the stochastic walk has neither)');
      }
      if (features.diffRough) this.approximations.push('diffuse roughness: EON (OpenPBR 1.1.2, V840); no pbrt or Mitsuba reference');
      if (features.coatColor) this.approximations.push('coat colour: the coat absorbs the light that reaches the base (V842); no pbrt or Mitsuba reference');
      if (features.f82) this.approximations.push('F82 metal Fresnel (V841): the exporters write a conductor fitted to F0 and the F82 value');
      // The thin film (P2.27) lives in the albedo layering's Fresnel; the stochastic walk has no film (DIVERGES V82).
      if (features.thinFilm && layered.layering === 'stochastic') {
        layered.layering = 'albedo';
        this.approximations.push('thin film: layering albedo (the stochastic walk has no film)');
      }
      materials = { features, layered, layerThickness: this.settings.layerThickness ?? 1e-6, transmissionTint: this.settings.transmissionTint ?? true, ...(this.settings.reducedCorrection === 'match' ? { reducedCorrection: 'match' as const } : {}), ...(weightBlend ? { weightBlend } : {}), ...(diffTransLayer ? { diffTransLayer } : {}), ...s12 };
    }
    const t1 = performance.now();
    const alphaRecords = input.materials.map((m) => createMaterial(m));
    const alphaBlend = this.settings.alphaBlend !== false && alphaRecords.some((m) => m.alphaMode === ALPHA_MODE.blend && (m.opacity < 1 || !!copy.textureLayout));
    const alphaMask = alphaBlend || alphaRecords.some((m) => m.alphaMode === ALPHA_MODE.mask);
    this.alphaMaskCounted = alphaMask;
    if (alphaMask && this.settings.alphaShadow && this.settings.alphaShadow !== 'policy') this.approximations.push(`alpha shadow ${this.settings.alphaShadow}${this.settings.alphaShadow === 'classified' ? ' (exact for level-0 lookups)' : this.settings.alphaShadow === 'roulette' ? ' (unbiased, noisier)' : ' (biased, not a reference)'}`);
    if (alphaMask && this.settings.alphaPolicy && this.settings.alphaPolicy !== 'exact') this.approximations.push(`alpha policy ${this.settings.alphaPolicy}: cutouts ignored for some ray classes (biased, not a reference)`);
    if (this.settings.auto) {
      const choice = ptwfAutoPolicy({ width: scene.film.width, height: scene.film.height, maxDepth: this.settings.maxDepth ?? scene.integrator.maxDepth, subgroups: caps.subgroups, limits: device.limits });
      const { auto: _auto, ...rest } = this.settings;
      void _auto;
      this.settings = { ...rest, scheduler: choice.scheduler, refill: choice.refill, layers: choice.layers, appends: choice.appends, sort: choice.sort, ...(choice.tiles ? { tiles: true } : {}) }; // V650: `tiles` when the film's path state exceeds a storage binding
      this.autoReason = choice.reason;
    }
    const { validate: _validate, denoise: _denoise, denoiseTzaUrl: _tza, refill: _refill, refillThreshold: _thr, layers: _layers, stageTiming: _stageTiming, tiles: _tiles, appends: _appends, sort: _sort, mode: _mode, blueNoise: _bnName, ...integratorSettings } = this.settings;
    void _mode;
    void _bnName;
    const needsBlueNoise = integratorSettings.sampler === 'bluenoise' || this.settings.mode === 'realtime'; // P4.1b: the wavefront runs blue noise too
    const blueNoise = needsBlueNoise ? await fetchBlueNoise(blueNoiseAssets, this.settings.blueNoise ?? 'gf-vec2-64') : undefined;
    void _denoise;
    void _tza;
    void _refill;
    void _thr;
    void _layers;
    void _stageTiming;
    void _appends;
    void _sort;
    const densityFiles = new Map<string, Float32Array>();
    for (const file of sceneDensityFiles(scene)) {
      const response = await fetch(`${benchAssets}/${file}`);
      if (!response.ok) throw new Error(`density file ${file}: HTTP ${response.status}. Run: node bench/scenes/volumes/vdb-grid.ts`);
      densityFiles.set(file, new Float32Array(await response.arrayBuffer()));
    }
    const volumes1 = sceneVolumes(scene, input, densityFiles, { mediumStack: !!this.settings.volumeStack });
    // P5.v11 check knob: a disabled medium's boundary meshes become plain interfaces (no interior, no exterior)
    const off = new Set((this.settings.volumeDisable ?? []).map((n) => Object.keys(scene.media ?? {}).indexOf(n) + 1));
    if (off.has(0)) throw new Error(`pt-megakernel: volumeDisable names an unknown medium of '${scene.name}' (${(this.settings.volumeDisable ?? []).join(', ')})`);
    const volumes0 = volumes1 && off.size > 0 ? { ...volumes1, options: { ...volumes1.options, materials: volumes1.options.materials.map((m) => ({ ...m, interior: off.has(m.interior) ? 0 : m.interior, exterior: off.has(m.exterior) ? 0 : m.exterior })), ...(volumes1.options.cameraMedium && off.has(volumes1.options.cameraMedium) ? { cameraMedium: 0 } : {}) } } : volumes1;
    // P5.v18: r16float grid = the density rounded to f16 everywhere (texture, densityMax, brick majorants), so the majorant bounds what the GPU reads
    const volumes = volumes0?.grid && this.settings.volumeGridFormat === 'r16float' ? roundVolumesF16(volumes0) : volumes0?.grid && this.settings.volumeGridFormat === 'r8unorm' ? quantizeVolumesR8(volumes0) : volumes0; // r8unorm (V3.1): same rule, with the scale in the medium table
    // P1.7: the grid as a NanoVDB image in a @pmndrs/vdb pool (one storage buffer at binding 16) instead of the dense texture
    const nGrids = volumes?.grids?.length ?? 0;
    if (nGrids > 1) {
      // P5.v11: several grid media read several grids through the atlas (r32float, global majorant); the other formats / sources are one grid's
      if (this.settings.volumeGridLayout !== 'atlas') throw new Error(`pt-megakernel: scene '${scene.name}' has ${nGrids} grid media: they need volumeGridLayout 'atlas' (page arg pt_grid_layout=atlas)`);
      if (this.settings.volumeGridSource === 'nanovdb' || this.settings.volumeGridFormat === 'r16float' || this.settings.volumeGridFormat === 'r8unorm' || this.settings.volumeMajorant === 'brick') throw new Error("pt-megakernel: several grid media take volumeGridLayout 'atlas' with r32float and the global majorant only (not nanovdb, r16float / r8unorm or majorant 'brick' yet)");
    }
    const nanoOn = this.settings.volumeGridSource === 'nanovdb' && !!volumes?.grid;
    if (nanoOn && (this.settings.volumeGridFormat === 'r16float' || this.settings.volumeGridFormat === 'r8unorm' || this.settings.volumeGridLayout === 'atlas' || this.settings.volumeDensityFilter === 'hardware' || this.settings.volumeDensityFilter === 'stochastic')) throw new Error("pt-megakernel: volumeGridSource 'nanovdb' does not combine with volumeGridFormat r16float / r8unorm, volumeGridLayout atlas or volumeDensityFilter hardware / stochastic");
    let nvdbBytes: ArrayBuffer | undefined;
    if (nanoOn && this.settings.volumeNvdb === 'file') {
      const file = sceneDensityFiles(scene)[0]?.replace(/\.f32$/, '.nvdb');
      if (!file) throw new Error("pt-megakernel: volumeNvdb 'file' needs a scene whose grid medium has a densityFile");
      const response = await fetch(`${benchAssets}/${file}`);
      if (!response.ok) throw new Error(`nvdb file ${file}: HTTP ${response.status}. Run: node bench/scenes/volumes/vdb-nanovdb-bake.ts`);
      nvdbBytes = await response.arrayBuffer();
    }
    if (this.settings.volumeNanovdbMajorant === 'nodeMax' && !(nanoOn && this.settings.volumeMajorant === 'brick')) throw new Error("pt-megakernel: volumeNanovdbMajorant 'nodeMax' needs volumeGridSource 'nanovdb' and volumeMajorant 'brick' (the walk it replaces the bricks of)");
    const nanoMinima = this.settings.volumeShadow === 'residual' || this.settings.volumeShadow === 'telescoping' || this.settings.volumeFreeFlight === 'decomposition';
    const nano = nanoOn && volumes?.grid ? await (await loadNanovdb()).buildNanovdb(device, volumes.grid, { brick: this.settings.volumeMajorant === 'brick', minima: nanoMinima, ...(this.settings.volumeNanovdbMajorant === 'nodeMax' ? { walk: 'nodeMax' as const } : {}), ...(this.settings.volumeNanovdbCache ? { cache: this.settings.volumeNanovdbCache } : {}), ...(nvdbBytes ? { nvdb: nvdbBytes } : {}) }) : null;
    this.kernel?.destroy(); // a kernel of an earlier load reads the old pool: it goes first
    this.kernel = null;
    this.nano?.pool.dispose();
    this.nano = nano;
    const spectralTable = integratorSettings.spectral ? await fetchSpectralTable(typeof integratorSettings.spectral === 'object' ? integratorSettings.spectral.res ?? 64 : 64) : undefined;
    const kernelOptions = { ...(nano ? { volumeNanovdb: nano.pool } : {}), ...(nGrids > 1 ? { volumeGrids: volumes!.grids!.map((g) => ({ ...g })) } : {}), ...(volumes?.grid && !nano && nGrids <= 1 ? { volumeGrid: { ...volumes.grid, ...(this.settings.volumeGridFormat === 'r16float' ? { format: 'r16float' as const } : this.settings.volumeGridFormat === 'r8unorm' ? { format: 'r8unorm' as const, scale: volumes.options.media.find((m) => m.grid)?.grid?.densityScale } : {}), ...(this.settings.volumeMajorant === 'brick' ? { majorant: brickMajorants(volumes.grid.resolution, volumes.grid.density, (this.settings.volumeShadow === 'residual' || this.settings.volumeShadow === 'telescoping' || this.settings.volumeFreeFlight === 'decomposition') ? { minima: true } : {}) } : {}) } } : {}), ...(spectralTable ? { spectralTable } : {}), ...(this.settings.mode ? { mode: this.settings.mode } : {}), ...(blueNoise ? { blueNoise } : {}), format: sceneFormatOf({ nodeFormat: this.trace.nodeFormat, triangleLeaves: this.trace.triangleLeaves, positionLayout: this.trace.positionLayout, ...(this.settings.bvh?.decode ? { wideDecode: this.settings.bvh.decode } : {}), ...(this.settings.bvh?.walk ? { wideWalk: this.settings.bvh.walk } : {}) }), layout: copy.layout, textures: copy.textureLayout, ...(this.packing ? { scenePacking: this.packing } : {}), integrator: { ...integratorSettings, ...(this.settings.lightSampler === 'guide' ? { lightGuide: true } : {}), ...(copy.texturedEmitterCount > 0 ? { texturedEmitters: true } : {}), ...(alphaMask ? { alphaMask } : {}), ...(alphaBlend ? { alphaBlend } : {}), ...(alphaMask && (this.settings.alphaShadow === 'coverage' || this.settings.alphaShadow === 'stochastic') ? { alphaCoverage: this.settings.alphaCoverage ?? alphaCoverageOf(input) } : {}), envMap: !!hdriMap, ...(copy.punctual ? { punctual: true } : {}), envSampling: this.envSampling(!!hdriMap), ...(copy.lightGrid ? { lightGrid: true } : {}), ...(copy.lightTree ? { lightTree: true } : {}), ...(hdriMap && this.settings.envSampler ? { envSampler: this.settings.envSampler } : {}), materials, ...(mtlx ? { materialx: { wgsl: mtlx.programs.wgsl, normal: mtlx.programs.normal } } : {}), ...(volumes ? { volumes: { ...volumes.options, ...(this.settings.maxVolumeDepth !== undefined ? { separateDepth: true } : {}), ...(this.settings.volumeShadow ? { shadowTracking: this.settings.volumeShadow } : {}), ...(this.settings.volumeMajorant ? { majorant: this.settings.volumeMajorant } : {}), ...(this.settings.volumeMajorant === 'auto' && this.settings.volumeMajorantAuto ? { majorantAuto: this.settings.volumeMajorantAuto } : {}), ...(this.settings.volumeFreeFlight ? { freeFlight: this.settings.volumeFreeFlight } : {}), ...(this.settings.volumeTrRoulette !== undefined ? { trRoulette: this.settings.volumeTrRoulette } : {}), ...(this.settings.volumeForcedNee !== undefined ? { forcedNee: this.settings.volumeForcedNee } : {}), ...(this.settings.volumeMarch ? { marchSamples: this.settings.volumeMarch } : {}), ...(this.settings.volumeEquiangular !== undefined ? { equiangular: this.settings.volumeEquiangular } : {}), ...(this.settings.volumeForcedGrid ? { forcedGrid: true } : {}), ...(this.settings.volumeGridProposal === 'density' ? { gridProposal: 'density' as const } : {}), ...(this.settings.volumeGridProposalBins ? { gridProposalBins: this.settings.volumeGridProposalBins } : {}), ...(this.settings.volumeGuiding === 'vspg' ? { guiding: 'vspg' as const } : {}), ...(this.settings.volumeDensityFilter === 'hardware' ? { densityFilter: 'hardware' as const } : this.settings.volumeDensityFilter === 'stochastic' ? { densityFilter: 'stochastic' as const } : {}), ...(this.settings.volumeGridLayout === 'atlas' ? { gridLayout: 'atlas' as const } : {}), ...(nano ? { gridSource: 'nanovdb' as const, nanovdb: { wgsl: nano.wgsl, ...(this.settings.volumeNanovdbAccessor === 'lookup' ? { accessor: 'lookup' as const } : {}) }, media: volumes.options.media.map((m) => (m.grid ? { ...m, grid: { ...m.grid, gridId: nano.gridId } } : m)) } : {}), ...(this.settings.volumeOutputs ? { outputs: true } : {}) } } : {}) }, ...(this.settings.prune !== undefined ? { prune: this.settings.prune } : {}), ...(this.settings.shortenNames !== undefined ? { shortenNames: this.settings.shortenNames } : {}), label: this.info.id };
    // D32: `auto` also routes a megakernel over the ~50 KB DXC class to the wavefront (the kernel text is only known here, after the materials / textures are decided).
    // P5.v12 (V800): a media scene takes the media rule instead of the film rules (the first call above could not know about media): megakernel unless over the size class, then inline refill.
    if (this.autoReason !== '' && !integratorSettings.spectral && (volumes || this.settings.scheduler !== 'wavefront')) {
      const applied = ptApplyMode(kernelOptions as unknown as PtMegakernelOptions);
      const kernelBytes = ptMegakernelWgsl(caps, applied).length;
      const choice = ptwfAutoPolicy({ width: scene.film.width, height: scene.film.height, maxDepth: this.settings.maxDepth ?? scene.integrator.maxDepth, subgroups: caps.subgroups, kernelBytes, materials: (kernelOptions as { integrator?: { materials?: PtwfAutoMaterials | null } }).integrator?.materials ?? undefined, limits: device.limits, ...(volumes ? { media: true, frame: !!applied.integrator?.frame } : {}) });
      if (choice.scheduler === 'wavefront' || volumes) {
        const { tiles: _t, ...keep } = this.settings; // the first auto call's slab flag belongs to its own pick
        void _t;
        this.settings = { ...keep, scheduler: choice.scheduler, refill: choice.refill, layers: choice.layers, appends: choice.appends, sort: choice.sort, ...(choice.tiles ? { tiles: true } : {}) }; // V650: `tiles` when the film's path state exceeds a storage binding
        this.autoReason = choice.reason;
      }
    }
    this.lastKernelOptions = kernelOptions as unknown as PtMegakernelOptions;
    this.kernel = this.settings.scheduler === 'wavefront' ? await PtWavefront.create(device, caps, { ...kernelOptions, ...(this.settings.refill !== undefined ? { refill: this.settings.refill } : {}), ...(this.settings.refillThreshold !== undefined ? { refillThreshold: this.settings.refillThreshold } : {}), ...(this.settings.layers !== undefined ? { layers: this.settings.layers } : {}), ...(this.settings.layers === 'auto' ? { film: { width: scene.film.width, height: scene.film.height } } : {}), ...(this.settings.stageTiming ? { stageTiming: true } : {}), ...(this.settings.tiles ? { tiles: this.settings.tiles } : {}), ...(this.settings.appends !== undefined ? { appends: this.settings.appends } : {}), ...(this.settings.sort !== undefined ? { sort: this.settings.sort } : {}) }) : await PtMegakernel.create(device, caps, kernelOptions);
    this.kernel.setScene(this.trace, this.sceneBuffers);
    this.kernel.setFilm(scene.film.width, scene.film.height);
    this.kernel.setCamera(scene.camera);
    if (this.settings.primary === 'vbuffer') {
      if ((this.settings.positions ?? 'barycentric') !== 'barycentric') throw new Error("pt-megakernel: primary 'vbuffer' needs positions 'barycentric'");
      this.raster?.destroy();
      this.raster = VbufferRaster.create(device, input, scene.film.width, scene.film.height);
      this.kernel.setVbuffer(this.raster.texture);
    }
    this.limits = { maxDepth: this.settings.maxDepth ?? scene.integrator.maxDepth, rrStartDepth: this.settings.rrStartDepth ?? scene.integrator.rrStartDepth, ...(this.settings.maxVolumeDepth !== undefined ? { maxVolumeDepth: this.settings.maxVolumeDepth } : volumes && this.settings.mode && ptModePreset(this.settings.mode).limits?.maxVolumeDepth !== undefined ? { maxVolumeDepth: ptModeMaxVolumeDepth(this.settings.mode, { ...volumes.options, separateDepth: true })! } : {}) };
    this.kernel.setLimits(this.limits);
    this.kernel.setSeed(this.settings.seed ?? 0);
    this.lastStats = { kernel_bytes: this.kernel.wgslBytes, ...(this.validateMs !== null ? { validate_ms: this.validateMs } : {}), ...(alphaClasses.length > 0 ? { alpha_tri_total: alphaClasses.reduce((a, c) => a + c.triangles, 0), alpha_tri_mixed: alphaClasses.reduce((a, c) => a + c.mixed, 0), alpha_tri_solid: alphaClasses.reduce((a, c) => a + c.solid, 0), alpha_tri_transparent: alphaClasses.reduce((a, c) => a + c.transparent, 0) } : {}), ...(this.kernel instanceof PtWavefront ? { ...Object.fromEntries(Object.entries(this.kernel.kernelBytes).map(([k, v]) => [`kernel_bytes_${k}`, v])), path_state_bytes: this.kernel.memory().stateBytesPerPath, wavefront_bytes: this.kernel.memory().totalBytes, wf_layers: this.kernel.layers, ...Object.fromEntries(Object.entries(this.kernel.memoryBreakdown()).map(([k, v]) => [`wf_mem_${k}`, v])) } : {}), ...(materials ? { openpbr: 1, mat_mix: +materials.features.mix, mat_thin: +materials.features.thin, mat_layered: +materials.features.layered, mat_medium: +materials.features.medium, ...(materials.features.aniso ? { mat_aniso: 1 } : {}) } : {}), scene_copy_bytes: copy.byteLength, ...(copy.lightGrid ? { grid_cells: copy.lightGrid.stats.cells, grid_cells_lit: copy.lightGrid.stats.cellsWithLights, grid_mean_candidates: copy.lightGrid.stats.meanCandidates } : {}), env_map: hdriMap ? 1 : 0, env_importance: hdriMap && this.envSampling(true) === 'importance' ? 1 : 0, ...(copy.textures ? { texture_arrays: copy.textures.buckets.length, texture_bytes: copy.textures.byteLength, texture_count: copy.textures.slots.length } : {}) };
    return { loadMs, compileMs: performance.now() - t1 };
  }

  async render(budget: RenderBudget): Promise<RenderResult> {
    const kernel = this.kernel;
    const gpu = this.gpuContext;
    if (!kernel || !gpu) throw new Error('pt-megakernel: load() first');
    const spp = budget.spp ?? 64;
    const device = gpu.device;
    const perSubmit = Math.min(this.settings.passesPerSubmit ?? 8, kernel instanceof PtWavefront ? kernel.maxPassesPerEncode() : Infinity);
    if (budget.seed !== undefined) kernel.setSeed(budget.seed);
    const coneSetting = this.settings.textureConeScale ?? 'auto';
    kernel.setLimits({ ...this.limits, textureConeScale: coneSetting === 'auto' ? Math.max(0.125, 1 / Math.sqrt(spp)) : coneSetting });
    {
      const encoder = device.createCommandEncoder({ label: 'pt reset' });
      kernel.reset(encoder);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const stageTiming = kernel instanceof PtWavefront && !!this.settings.stageTiming;
    if (kernel instanceof PtWavefront) kernel.resetStageTimes();
    const targets = [...(budget.snapshotsAtSpp ?? []).filter((s) => s < spp), spp];
    const snapshots: NonNullable<RenderResult['snapshots']> = [];
    let readbackMs = 0;
    let done = 0;
    const start = performance.now();
    for (const target of targets) {
      while (done < target) {
        const n = Math.min(perSubmit, target - done);
        const encoder = device.createCommandEncoder({ label: 'pt passes' });
        if (this.raster && this.scene) {
          // V-buffer primaries: one raster frame + one pass per sample; the frame's sub-pixel offset is the Owen-Sobol jitter pair of a fixed pixel seed (the engine owns the jitter).
          const basis = ptCameraBasis(this.scene.camera, this.raster.width, this.raster.height);
          const seed = ptPixelSeed(0, 0, this.settings.seed ?? 0);
          for (let i = 0; i < n; i++) {
            const [u, v] = ptSample2D('owen-sobol', seed, done + i, PT_PAIR.jitter);
            const jitter = [u - 0.5, v - 0.5] as const;
            this.raster.encode(encoder, basis, jitter);
            kernel.setVbufferJitter(jitter[0], jitter[1]);
            kernel.encode(encoder, 1);
          }
        } else kernel.encode(encoder, n);
        device.queue.submit([encoder.finish()]);
        done += n;
        await device.queue.onSubmittedWorkDone();
        if (stageTiming && kernel instanceof PtWavefront) {
          // P3.8: the timestamps are read after the submit has finished, and the read is taken out of the wall time (the row is instrumented anyway)
          const r0 = performance.now();
          await kernel.collectStageTimes();
          readbackMs += performance.now() - r0;
        }
      }
      if (kernel instanceof PtWavefront) await kernel.finish(); // refill: drain the paths still in flight (no-op for the plain scheduler); part of the timed region
      const wallMs = performance.now() - start - readbackMs;
      if (target < spp) {
        const r0 = performance.now();
        snapshots.push({ spp: target, wallMs, image: toImage(await kernel.readImage()) });
        readbackMs += performance.now() - r0;
      }
    }
    const wallMs = performance.now() - start - readbackMs;
    const image = toImage(await kernel.readImage());
    await this.readOutputs(kernel, image);
    const stageStats: Record<string, number> = {};
    if (stageTiming && kernel instanceof PtWavefront) {
      const t = kernel.stageTimes();
      for (const [kind, v] of Object.entries(t.kinds)) {
        stageStats[`wf_stage_ms_per_spp_${kind}`] = v.ms / spp;
        stageStats[`wf_stage_passes_${kind}`] = v.passes;
      }
      stageStats.wf_stage_ms_per_spp_total = t.totalMs / spp;
      stageStats.wf_stage_untimed_passes = t.untimed;
    }
    const wfStats: Record<string, number> = kernel instanceof PtWavefront && this.settings.refill ? { wf_refill: this.settings.refill === 'batch' ? 2 : this.settings.refill === 'ordered' ? 3 : this.settings.refill === 'primary' ? 4 : 1, wf_layers: kernel.layers, wf_finish_chunks: kernel.lastFinish.chunks, wf_finish_iterations: kernel.lastFinish.iterations, wf_finish_ms: kernel.lastFinish.ms, wf_min_samples: kernel.sampleCount.min, wf_max_samples: kernel.sampleCount.max } : {};
    return { image, spp, timings: { wallMs }, snapshots, stats: { ...this.lastStats, ...(kernel.instrumented ? { instrumented: 1 } : {}), ...this.outputStats, ...wfStats, ...stageStats } };
  }

  private autoReason = '';
  private outputStats: Record<string, number> = {};

  /** AOVs, counters and the denoised frame after the timed region (readbacks and the denoiser are never inside it). */
  private async readOutputs(kernel: PtMegakernel | PtWavefront, image: Image): Promise<void> {
    this.extraImages = [];
    this.outputStats = {};
    this.lastAovs = null;
    this.lastCounters = null;
    const plane = (name: string, data: Float32Array, channels: 1 | 3, width: number, height: number): void => {
      const rgba = new Float32Array(width * height * 4);
      for (let i = 0; i < width * height; i++) for (let c = 0; c < 3; c++) rgba[i * 4 + c] = data[i * channels + (channels === 1 ? 0 : c)] as number;
      this.extraImages.push({ name, image: { width, height, channels: 4, data: rgba } });
    };
    if (this.settings.aovs) {
      const aovs = await kernel.readAovs();
      this.lastAovs = aovs;
      const viewDepth = new Float32Array(aovs.viewZ.length);
      for (let i = 0; i < viewDepth.length; i++) viewDepth[i] = -(aovs.viewZ[i] as number);
      plane('aov_albedo', aovs.albedo, 3, aovs.width, aovs.height);
      plane('aov_normal', aovs.normal, 3, aovs.width, aovs.height);
      plane('aov_depth', viewDepth, 1, aovs.width, aovs.height);
      this.outputStats.aov_coverage = aovs.coverage.reduce((a, b) => a + b, 0) / Math.max(1, aovs.coverage.length);
    }
    if (this.settings.volumeOutputs && kernel instanceof PtMegakernel) {
      const v = await kernel.readVolumeOutputs();
      const rest = v.radiance.map((x, i) => x - (v.order01[i] as number));
      plane('vol_order01', v.order01, 3, v.width, v.height);
      plane('vol_orders2plus', rest, 3, v.width, v.height);
      plane('vol_transmittance', v.transmittance, 1, v.width, v.height);
      plane('vol_stderr', v.stdError, 3, v.width, v.height);
      plane('vol_first_scatter', v.firstScatterDistance, 1, v.width, v.height);
      const mean = (a: Float32Array) => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length);
      this.outputStats.vol_order01_mean = mean(v.order01);
      this.outputStats.vol_orders2plus_mean = mean(rest);
      this.outputStats.vol_transmittance_mean = mean(v.transmittance);
      this.outputStats.vol_scatter_fraction = mean(v.scatterFraction);
      // standard error of the IMAGE mean from the per-pixel errors (pixels independent): sqrt(sum se^2) / n, per channel averaged
      let se2 = 0;
      for (const x of v.stdError) se2 += x * x;
      this.outputStats.vol_mean_stderr = Math.sqrt(se2 / 3) / (v.width * v.height);
    }
    if (this.settings.walkTripBudget != null) {
      // P1.13a: walks that ran to the budget (a runaway ray ends as a miss and is counted here); read after the timed region. The log counts every encode since the last reset.
      const log = await kernel.readTripLog();
      this.outputStats.trip_budget = this.settings.walkTripBudget;
      this.outputStats.trip_walks = log.trips;
      this.outputStats.trip_rays = log.invocations;
      this.outputStats.trip_first_id = log.firstId ?? -1;
    }
    if (this.settings.counters) {
      const counters = await kernel.readCounters();
      this.lastCounters = counters;
      const word = (w: number) => {
        const out = new Float32Array(counters.width * counters.height);
        for (let p = 0; p < out.length; p++) out[p] = (counters.raw[p * PT_COUNTER_WORDS + w] as number) / Math.max(1, counters.samples);
        return out;
      };
      const rays = word(PT_COUNTER.extensionRays).map((v, p) => v + (counters.raw[p * PT_COUNTER_WORDS + PT_COUNTER.shadowRays] as number) / Math.max(1, counters.samples));
      plane('counter_depth', word(PT_COUNTER.depth), 1, counters.width, counters.height);
      plane('counter_rays', rays, 1, counters.width, counters.height);
      plane('counter_shadow_rays', word(PT_COUNTER.shadowRays), 1, counters.width, counters.height);
      // R4: cutout pass-through steps (camera + bounce + shadow rays); only a kernel with alpha MASK counts them, so the plane is written only then
      if (this.alphaMaskCounted) plane('counter_alpha_steps', ptCounterImageSum(counters.raw, counters.width, counters.height, counters.samples, [PT_COUNTER.alphaCamera, PT_COUNTER.alphaBounce, PT_COUNTER.alphaShadow]), 1, counters.width, counters.height);
      // R4: BVH walk work per pixel (bvh's counted walk; `pt_count_walk=1`): the node-visit heatmap and the ray-triangle tests
      if (this.settings.countWalk) {
        plane('counter_node_visits', word(PT_COUNTER.nodeVisits), 1, counters.width, counters.height);
        plane('counter_triangle_tests', word(PT_COUNTER.triangleTests), 1, counters.width, counters.height);
      }
      const { summary } = counters;
      this.outputStats = { ...this.outputStats, counter_depth_mean: summary.depth, counter_extension_rays_mean: summary.extensionRays, counter_shadow_rays_mean: summary.shadowRays, counter_nonfinite_per_path: summary.nonFinite, counter_clamped_per_path: summary.clamped, ...(this.settings.countWalk ? { counter_node_visits_mean: summary.nodeVisits, counter_triangle_tests_mean: summary.triangleTests } : {}), ...(this.alphaMaskCounted ? { counter_alpha_steps_mean: summary.alphaSteps, counter_alpha_camera_mean: summary.alphaCamera, counter_alpha_bounce_mean: summary.alphaBounce, counter_alpha_shadow_mean: summary.alphaShadow } : {}), ...Object.fromEntries(Object.entries(summary.reasons).map(([k, v]) => [`counter_term_${k}`, v])) };
    }
    if (this.settings.denoise === 'oidn' && this.lastAovs && this.scene && this.gpuContext) {
      const { denoiseWithOidn } = await import('../shared/oidn.ts');
      const t0 = performance.now();
      const clean = await denoiseWithOidn(this.gpuContext.device, image, this.lastAovs, this.scene.camera, { ...(this.settings.denoiseTzaUrl ? { tzaUrl: this.settings.denoiseTzaUrl } : {}) });
      this.outputStats.denoise_ms = performance.now() - t0;
      this.extraImages.push({ name: 'denoised', image: clean });
    }
  }

  dispose(): void {
    this.kernel?.destroy();
    this.nano?.pool.dispose();
    this.nano = null;
    this.raster?.destroy();
    this.raster = null;
    this.trace?.destroy();
    this.sceneBuffers?.destroy();
    this.kernel = null;
    this.trace = null;
    this.sceneBuffers = null;
  }
}

export const createPtMegakernel = (settings?: PtAdapterSettings, id?: string): PtMegakernelAdapter => new PtMegakernelAdapter(settings, id);

/** The scene's volumes with the grid density rounded to f16 and every grid medium's densityMax recomputed from the rounded values (P5.v18). */
function roundVolumesF16(v: NonNullable<ReturnType<typeof sceneVolumes>>): NonNullable<ReturnType<typeof sceneVolumes>> {
  const density = ptRoundGridF16(v.grid!.density);
  let max = 0;
  for (const x of density) max = Math.max(max, x);
  return { ...v, grid: { ...v.grid!, density }, options: { ...v.options, media: v.options.media.map((m) => (m.grid ? { ...m, grid: { ...m.grid, densityMax: max } } : m)) } };
}

/** V3.1: the grid density quantised to r8unorm (per-grid scale = max); densityMax, the brick majorants and the medium's `densityScale` follow from the dequantised values. */
function quantizeVolumesR8(v: NonNullable<ReturnType<typeof sceneVolumes>>): NonNullable<ReturnType<typeof sceneVolumes>> {
  const q = ptQuantizeGridR8(v.grid!.density);
  let max = 0;
  for (const x of q.dequantized) max = Math.max(max, x);
  return { ...v, grid: { ...v.grid!, density: q.dequantized }, options: { ...v.options, media: v.options.media.map((m) => (m.grid ? { ...m, grid: { ...m.grid, densityMax: max, densityScale: q.scale } } : m)) } };
}
