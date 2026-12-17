/**
 * Competitor page: runs a web renderer from bench/adapters on a Tier 0 scene and uploads the linear HDR result.
 *
 *   node bench/runner/run.ts --page competitor --args renderer=mutracer scene=cornell spp=256 [snapshots=16,64]
 *
 * Args: renderer=<tgpt-wavefront|tgpt-megakernel|mutracer>  scene=<any bench scene name>  spp=N  snapshots=a,b,c
 *       yield_ms=N (tgpt: event-loop yield interval of the timed loop, default 50, 0 = off; V550)  gpu_ts=1 (tgpt: GPU pass timestamps, resolved after the clock; V551)  budget=N (tgpt frame budget, path steps per call)  bounces=N (maxBounces override, for calibration)  emitters=rect|mesh (tgpt: RectAreaLight, default, or emissive mesh)  mt_candidates/mt_sampler/mt_bevel/mt_dispersion/mt_offset (mutracer experiments, P0.26)  mt_conductor=f82 (mutracer: conductor F0 + F82 tint from eta/k, P0.20)  force=1 (render even if the scene is not exact for this renderer)
 *
 *       pt-megakernel (ours): pt_volume_shadow=analytic|ratio|residual|telescoping  pt_volume_flight=delta|decomposition (V2.4, brick)  pt_volume_majorant=global|brick|auto pt_majorant_by=bricks|cost pt_majorant_bricks=N pt_majorant_step=C pt_tr_roulette=1 pt_volume_outputs=1 pt_volume_grid=r32float|r16float|r8unorm (P5 media; outputs = order split, transmittance, standard error, P5.v15-16)
 *       pt-megakernel (ours): pt_sampler=owen-sobol|pcg|bluenoise  pt_nee=0|1  pt_env=uniform|importance|compensated|none  pt_env_sampler=cdf|alias2d|aliasHier (P2.8a, with a map and importance)  pt_sun_visible=0|1  pt_positions=barycentric|ray  pt_vndf=standard|cap  pt_ms_comp=none|turquin
 *       pt_transport=radiance|importance  pt_sun_radius=R (radians, 0 = delta sun)  pt_light_selection=pbrt|power|kind|grid|tree|cap:0.25  pt_secondary_ris=M (P4.2f: M RIS candidates at secondary vertices)  pt_light_sampler=alias|guide  pt_guide_buckets=K (P2.35)  pt_grid_cells=N pt_grid_k=K pt_grid_pg=P pt_grid_global=pbrt|power|kind|cap:S (light grid, R5: cells, candidates per cell, global-table probability, the fallback's weights)  pt_mode=reference|preview (D31 cutouts; realtime needs frame stepping)  pt_texture_lod=0|cone  pt_texture_cone_scale=auto|N  pt_tex_curvature=1 pt_tex_aniso=grad|taps pt_tex_aniso_max=N (textureLod cone: curvature spread / elliptical footprint, issue #52)  pt_layering=albedo|stochastic  pt_albedo_base=openpbr|internal  pt_albedo_correction=none|lut|texture  pt_exit_mis=pbrt|none  pt_layer_depth=N  pt_layer_thickness=T  pt_tint=0|1  pt_coverage=0|1  pt_maxdepth=N  pt_rr=N (0 = off)  pt_seed=N  pt_passes=N (sample passes per submit)  pt_refill=0|1|inline|batch|ordered|primary pt_refill_threshold=F pt_layers=N|auto (wavefront only: refill, slots per pixel; P3.2, ordered = P3.10; auto = from film and device limits, P3.5)  pt_tiles=1|ROWS|maxpaths:N (wavefront, plain: render the film in row slabs, P3.5)  pt_wf_stage_timing=1 (wavefront: GPU time per kernel kind in the stats, row INVALID for timing; P3.8)  pt_appends=atomic|subgroup|auto (P3.3)  pt_sort=none|material|octant|both (P3.4)  pt_alpha_policy=exact|opaqueShadow|opaqueIndirect|opaqueSecondary (alpha MASK scenes; BIASED unless exact, R2)  pt_alpha_blend=0|1 (0: alpha BLEND renders opaque, the pre-S12 behaviour; default 1 = stochastic pass-through)  pt_packing=split|packed (scene copy as two storage buffers or one; P3.11)  pt_mips=cpu|gpu (texture mips from @pmndrs/downsampler, X5)  pt_tex_binding=arrays|table (texture arrays or the resource table, P1.4c2; Tier 3, megakernel)  pt_tex_sizes=buckets|native (table only: native texture sizes, P1.4c2c)  pt_bvh=quantized|f32|bvh4|cwbvh8 pt_bvh_decode=exact|folded pt_bvh_walk=nested|single (bvh node format; the wide ones are experimental, X1.i)  pt_primary=trace|vbuffer (primary hits: traced camera rays, or a bench-rasterised visibility buffer; P3.6)  pt_aovs=0|1 (albedo/normal/depth extra images)  pt_counters=0|1 (counter heatmaps, row INVALID for timing)  pt_validate=1 (CPU tree validation before upload, `validate_ms`; P1.13b)  pt_trip_budget=N (0 = off; walk step budget: a runaway ray ends as a miss, counted in `trip_walks` / `trip_rays`; P1.13a, megakernel + wavefront; suggested 65536)  pt_denoise=oidn (extra `denoised` image; raw stays the result)  pt_spectral=1|nodisp|coat (coat: dispersive coat interface, V630) pt_spectral_res=N (P5 spectral transport: 3 hero wavelengths, sigmoid-polynomial uplift, dispersion; megakernel only) pt_lod=full|secondary (R1, biased) pt_lod_depth=N pt_lod_corr=none|match (R1.v: reduced base takes the albedo correction)  pt_nonfinite=keep|zero pt_clamp=none|all|indirect pt_clamp_max=L (P2.16 firefly / non-finite policy; clamp is BIASED, megakernel and wavefront)  pt_restir=1 (ReSTIR DI at the first vertex, P4, megakernel; one sample pass = one frame: static scene, accumulated mean) pt_restir_m=N pt_restir_temporal=0|1 pt_restir_spatial=K pt_restir_radius=PX pt_restir_bias=biased|unbiased pt_restir_vis=0|1 pt_restir_cap=N pt_restir_nb=random|fixed pt_restir_tpick=random|nearest
 *       pt_tex_emitters=off|uniform|luminance pt_tex_emitter_grid=N (textured emitters in NEE, P1.4c6, V490-V494)
 *
 * Uploads `<renderer>__<scene>` (final image) and `<renderer>__<scene>__spp<N>` per snapshot. Unsupported scenes report
 * `skipped=1` and upload nothing.
 */
import { drainDevice, getArgs, numberArg, reportError, reportResult, uploadImage, watchDevice } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { createAdapter, unsupportedReason } from '../adapters/registry.ts';
import { RT_WALK_TRIP_BUDGET, parseLightSelection, type LightSelection } from '@pmndrs/raytracer';
import type { NodeFormat } from '@pmndrs/bvh';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import { getScene } from '../scenes/index.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

function channelMeans(data: Float32Array, channels: number): { mean: number[]; nonFinite: number } {
  const sum = [0, 0, 0];
  let nonFinite = 0;
  let count = 0;
  for (let i = 0; i < data.length; i += channels) {
    let ok = true;
    for (let c = 0; c < 3; c++) if (!Number.isFinite(data[i + c]!)) ok = false;
    if (!ok) {
      nonFinite++;
      continue;
    }
    for (let c = 0; c < 3; c++) sum[c]! += data[i + c]!;
    count++;
  }
  return { mean: sum.map((s) => s / Math.max(1, count)), nonFinite };
}

try {
  const args = getArgs();
  const rendererId = args['renderer'];
  const sceneName = args['scene'];
  if (!rendererId || !sceneName) throw new Error('args renderer=<id> and scene=<name> are required');
  const spp = numberArg(args, 'spp', 64);
  const snapshots = (args['snapshots'] ?? '').split(',').filter(Boolean).map(Number);
  if (snapshots.some((s) => !Number.isInteger(s) || s <= 0)) throw new Error(`snapshots="${args['snapshots']}" must be positive integers`);
  snapshots.sort((a, b) => a - b);
  const frameBudget = args['budget'] ? numberArg(args, 'budget', 250000) : undefined;

  const scene = isInterior(sceneName) ? await loadInterior(sceneName) : getScene(sceneName);
  const emitters = args['emitters'] === 'mesh' ? 'mesh' : 'rect';
  const bounces = args['bounces'] ? numberArg(args, 'bounces', 0) : undefined;
  const mutracer = {
    ...(args['mt_candidates'] ? { candidates: numberArg(args, 'mt_candidates', 4) } : {}),
    ...(args['mt_sampler'] ? { sampler: args['mt_sampler'] as 'sobol' | 'zsobol' | 'random' } : {}),
    ...(args['mt_conductor'] === 'f0' || args['mt_conductor'] === 'f82' ? { conductor: args['mt_conductor'] as 'f0' | 'f82' } : {}),
    ...(args['mt_bevel'] ? { bevel: args['mt_bevel'] === '1' } : {}),
    ...(args['mt_dispersion'] ? { dispersion: (numberArg(args, 'mt_dispersion', 3) === 1 ? 1 : 3) as 1 | 3 } : {}),
    ...(args['mt_premul'] ? { premultiply: args['mt_premul'] === '1' } : {}),
    ...(args['mt_envwidth'] ? { envWidth: numberArg(args, 'mt_envwidth', 4) } : {}),
    ...(args['mt_offset'] ? { offset: numberArg(args, 'mt_offset', 0) } : {}),
  };
  const pt = {
    ...(args['pt_sampler'] ? { sampler: args['pt_sampler'] as 'owen-sobol' | 'pcg' | 'bluenoise' } : {}),
    ...(args['pt_nee'] ? { nee: args['pt_nee'] !== '0' } : {}),
    ...(args['pt_volume_shadow'] ? { volumeShadow: args['pt_volume_shadow'] as 'analytic' | 'ratio' | 'residual' | 'telescoping' } : {}),
    ...(args['pt_volume_flight'] ? { volumeFreeFlight: args['pt_volume_flight'] as 'delta' | 'decomposition' } : {}),
    ...(args['pt_volume_majorant'] ? { volumeMajorant: args['pt_volume_majorant'] as 'global' | 'brick' | 'auto' } : {}),
    ...(args['pt_majorant_by'] || args['pt_majorant_bricks'] || args['pt_majorant_step'] ? { volumeMajorantAuto: { ...(args['pt_majorant_by'] ? { by: args['pt_majorant_by'] as 'bricks' | 'cost' } : {}), ...(args['pt_majorant_bricks'] ? { bricks: Number(args['pt_majorant_bricks']) } : {}), ...(args['pt_majorant_step'] ? { stepCost: Number(args['pt_majorant_step']) } : {}) } } : {}),
    ...(args['pt_tr_roulette'] === '1' ? { volumeTrRoulette: true } : args['pt_tr_roulette'] === '0' ? { volumeTrRoulette: false } : {}),
    ...(args['pt_forced_nee'] === '1' || args['pt_forced_nee'] === '0' ? { volumeForcedNee: args['pt_forced_nee'] === '1' } : {}),
    ...(Number(args['pt_march']) > 1 ? { volumeMarch: Number(args['pt_march']) } : {}),
    ...(args['pt_vol_stack'] === '1' ? { volumeStack: true } : {}),
    ...(args['pt_equiangular'] === '1' || args['pt_equiangular'] === '0' ? { volumeEquiangular: args['pt_equiangular'] === '1' } : {}),
    ...(args['pt_forced_grid'] === '1' ? { volumeForcedGrid: true } : {}),
    ...(args['pt_grid_proposal'] === 'density' ? { volumeGridProposal: 'density' as const } : {}),
    ...(args['pt_grid_bins'] ? { volumeGridProposalBins: Number(args['pt_grid_bins']) } : {}),
    ...(args['pt_vspg'] === '1' ? { volumeGuiding: 'vspg' as const } : {}),
    ...(args['pt_density_filter'] === 'hardware' ? { volumeDensityFilter: 'hardware' as const } : args['pt_density_filter'] === 'stochastic' ? { volumeDensityFilter: 'stochastic' as const } : {}),
    ...(args['pt_grid_layout'] === 'atlas' ? { volumeGridLayout: 'atlas' as const } : {}),
    ...(args['pt_vol_disable'] ? { volumeDisable: args['pt_vol_disable'].split('+') } : {}),
    ...(args['pt_grid_source'] === 'nanovdb' ? { volumeGridSource: 'nanovdb' as const, ...(args['pt_nvdb'] === 'file' ? { volumeNvdb: 'file' as const } : {}), ...(args['pt_nvdb_cache'] === 'leaf' || args['pt_nvdb_cache'] === 'lower' || args['pt_nvdb_cache'] === 'lowerLeaf' ? { volumeNanovdbCache: args['pt_nvdb_cache'] as 'leaf' | 'lower' | 'lowerLeaf' } : {}), ...(args['pt_nvdb_accessor'] === 'lookup' ? { volumeNanovdbAccessor: 'lookup' as const } : {}), ...(args['pt_nvdb_majorant'] === 'nodeMax' ? { volumeNanovdbMajorant: 'nodeMax' as const } : {}) } : {}),
    ...(args['pt_volume_outputs'] === '1' ? { volumeOutputs: true } : {}),
    ...(args['pt_volume_grid'] ? { volumeGridFormat: args['pt_volume_grid'] as 'r32float' | 'r16float' | 'r8unorm' } : {}),
    ...(args['pt_env'] ? { envSampling: args['pt_env'] as 'uniform' | 'importance' | 'compensated' | 'none' } : {}),
    ...(args['pt_env_sampler'] ? { envSampler: args['pt_env_sampler'] as 'cdf' | 'alias2d' | 'aliasHier' } : {}),
    ...(args['pt_sun_visible'] ? { sunVisible: args['pt_sun_visible'] === '1' } : {}),
    ...(args['pt_sun_radius'] !== undefined ? { sunAngularRadius: numberArg(args, 'pt_sun_radius', 0) } : {}),
    ...(args['pt_positions'] ? { positions: args['pt_positions'] as 'barycentric' | 'ray' } : {}),
    ...(args['pt_vndf'] ? { vndf: args['pt_vndf'] as 'standard' | 'cap' } : {}),
    ...(args['pt_ms_comp'] === 'turquin' ? { msCompensation: 'turquin' as const } : {}),
    ...(args['pt_transport'] ? { transport: args['pt_transport'] as 'radiance' | 'importance' } : {}),
    ...(args['pt_maxdepth'] ? { maxDepth: numberArg(args, 'pt_maxdepth', 1) } : {}),
    ...(args['pt_maxvoldepth'] ? { maxVolumeDepth: numberArg(args, 'pt_maxvoldepth', 1) } : {}),
    ...(args['pt_rr'] ? { rrStartDepth: numberArg(args, 'pt_rr', 0) } : {}),
    ...(args['pt_light_selection'] ? { lightSelection: parseLightSelection(args['pt_light_selection']) } : {}),
    ...(args['pt_tex_emitters'] ? { texEmitters: args['pt_tex_emitters'] as 'off' | 'uniform' | 'luminance' } : {}),
    ...(args['pt_tex_emitter_grid'] ? { texEmitterGrid: numberArg(args, 'pt_tex_emitter_grid', 2) } : {}),
    ...(args['pt_grid_cells'] || args['pt_grid_k'] || args['pt_grid_pg'] || args['pt_grid_global']
      ? { lightGridOptions: { ...(args['pt_grid_cells'] ? { cells: numberArg(args, 'pt_grid_cells', 1) } : {}), ...(args['pt_grid_k'] ? { candidates: numberArg(args, 'pt_grid_k', 1) } : {}), ...(args['pt_grid_pg'] ? { pGlobal: numberArg(args, 'pt_grid_pg', 0) } : {}), ...(args['pt_grid_global'] ? { global: parseLightSelection(args['pt_grid_global']) as Exclude<LightSelection, 'grid'> } : {}) } }
      : {}),
    ...(args['pt_secondary_ris'] ? { secondaryRis: numberArg(args, 'pt_secondary_ris', 1) } : {}),
    ...(args['pt_light_sampler'] ? { lightSampler: args['pt_light_sampler'] as 'alias' | 'guide' } : {}),
    ...(args['pt_guide_buckets'] ? { guideBuckets: numberArg(args, 'pt_guide_buckets', 1) } : {}),
    ...(args['pt_texture_lod'] ? { textureLod: args['pt_texture_lod'] === 'cone' ? ('cone' as const) : (0 as const) } : {}),
    ...(args['pt_tex_curvature'] || args['pt_tex_aniso']
      ? { textureFilter: { ...(args['pt_tex_curvature'] === '1' ? { curvature: true } : {}), ...(args['pt_tex_aniso'] ? { aniso: args['pt_tex_aniso'] as 'grad' | 'taps' } : {}), ...(args['pt_tex_aniso_max'] ? { anisoMax: numberArg(args, 'pt_tex_aniso_max', 8) } : {}) } }
      : {}),
    ...(args['pt_texture_cone_scale'] ? { textureConeScale: args['pt_texture_cone_scale'] === 'auto' ? ('auto' as const) : numberArg(args, 'pt_texture_cone_scale', 1) } : {}),
    ...(args['pt_layering'] ? { layering: args['pt_layering'] as 'albedo' | 'stochastic' } : {}),
    ...(args['pt_albedo_base'] ? { albedoBase: args['pt_albedo_base'] as 'openpbr' | 'internal' } : {}),
    ...(args['pt_albedo_correction'] ? { albedoCorrection: args['pt_albedo_correction'] as 'none' | 'lut' | 'texture' } : {}),
    ...(args['pt_exit_mis'] ? { exitMis: args['pt_exit_mis'] as 'pbrt' | 'none' } : {}),
    ...(args['pt_layer_depth'] ? { layerDepth: numberArg(args, 'pt_layer_depth', 64) } : {}),
    ...(args['pt_layer_thickness'] ? { layerThickness: numberArg(args, 'pt_layer_thickness', 1e-6) } : {}),
    ...(args['pt_tint'] ? { transmissionTint: args['pt_tint'] !== '0' } : {}),
    ...(args['pt_dt_layer'] === '1' ? { diffTransLayer: true } : {}),
    ...(args['pt_diffuse_roughness'] === '1' ? { diffuseRoughness: true } : args['pt_diffuse_roughness'] === '0' ? { diffuseRoughness: false } : {}),
    ...(args['pt_coat_color'] === '1' ? { coatColor: true } : args['pt_coat_color'] === '0' ? { coatColor: false } : {}),
    ...(args['pt_f82'] === '1' ? { f82: true } : args['pt_f82'] === '0' ? { f82: false } : {}),
    ...(args['pt_weight_blend'] ? { weightBlend: args['pt_weight_blend'] === 'stochastic' ? ('stochastic' as const) : ('threshold' as const) } : {}),
    ...(args['pt_lod'] ? { materialLod: args['pt_lod'] === 'secondary' ? ('secondary' as const) : ('full' as const) } : {}),
    ...(args['pt_lod_corr'] === 'match' ? { reducedCorrection: 'match' as const } : {}),
    ...(args['pt_lod_depth'] ? { materialLodDepth: numberArg(args, 'pt_lod_depth', 1) } : {}),
    ...(args['pt_nonfinite'] ? { nonFinite: args['pt_nonfinite'] as 'keep' | 'zero' } : {}),
    ...(args['pt_clamp'] ? { sampleClamp: args['pt_clamp'] as 'none' | 'all' | 'indirect' } : {}),
    ...(args['pt_clamp_max'] ? { sampleClampMax: numberArg(args, 'pt_clamp_max', 10) } : {}),
    ...(args['pt_spectral'] && args['pt_spectral'] !== '0' ? { spectral: { ...(args['pt_spectral_res'] ? { res: numberArg(args, 'pt_spectral_res', 64) } : {}), ...(args['pt_spectral'] === 'nodisp' ? { dispersion: false } : {}), ...(args['pt_spectral'] === 'coat' ? { dispersiveCoat: true } : {}) } } : {}),
    ...(args['pt_restir'] === '1'
      ? {
          restir: {
            ...(args['pt_restir_m'] ? { candidates: numberArg(args, 'pt_restir_m', 8) } : {}),
            ...(args['pt_restir_temporal'] ? { temporal: args['pt_restir_temporal'] !== '0' } : {}),
            ...(args['pt_restir_spatial'] ? { spatial: numberArg(args, 'pt_restir_spatial', 1) } : {}),
            ...(args['pt_restir_radius'] ? { spatialRadius: numberArg(args, 'pt_restir_radius', 16) } : {}),
            ...(args['pt_restir_bias'] ? { bias: args['pt_restir_bias'] as 'biased' | 'unbiased' } : {}),
            ...(args['pt_restir_vis'] ? { initialVisibility: args['pt_restir_vis'] !== '0' } : {}),
            ...(args['pt_restir_cap'] ? { historyCap: numberArg(args, 'pt_restir_cap', 20) } : {}),
            ...(args['pt_restir_nb'] ? { neighbours: args['pt_restir_nb'] as 'random' | 'fixed' } : {}),
            ...(args['pt_restir_tpick'] ? { temporalPick: args['pt_restir_tpick'] as 'random' | 'nearest' } : {}),
          },
        }
      : {}),
    ...(args['pt_tangent'] ? { tangent: args['pt_tangent'] as 'attribute' | 'uv' } : {}),
    ...(args['pt_coverage'] ? { coverage: args['pt_coverage'] === '1' } : {}),
    ...(args['pt_seed'] ? { seed: numberArg(args, 'pt_seed', 0) } : {}),
    ...(args['pt_prune'] ? { prune: args['pt_prune'] !== '0' } : {}),
    ...(args['pt_shorten'] ? { shortenNames: args['pt_shorten'] !== '0' } : {}),
    ...(args['pt_alpha_shadow'] ? { alphaShadow: args['pt_alpha_shadow'] as 'policy' | 'roulette' | 'coverage' | 'stochastic' | 'firstK' | 'transmit' | 'classified' } : {}),
    ...(args['pt_alpha_transmit'] ? { alphaTransmit: numberArg(args, 'pt_alpha_transmit', 0.5) } : {}),
    ...(args['pt_alpha_roulette'] ? { alphaRoulette: numberArg(args, 'pt_alpha_roulette', 0.25) } : {}),
    ...(args['pt_alpha_k'] ? { alphaFirstK: numberArg(args, 'pt_alpha_k', 1) } : {}),
    ...(args['pt_alpha_blend'] ? { alphaBlend: args['pt_alpha_blend'] !== '0' } : {}),
    ...(args['pt_alpha_policy'] ? { alphaPolicy: args['pt_alpha_policy'] as 'exact' | 'opaqueShadow' | 'opaqueIndirect' | 'opaqueSecondary' } : {}),
    ...(args['pt_mode'] ? { mode: args['pt_mode'] as 'reference' | 'preview' | 'realtime' } : {}),
    ...(args['pt_packing'] ? { scenePacking: args['pt_packing'] as 'split' | 'packed' } : {}),
    ...(args['pt_scene_chunk'] ? { sceneChunkLog2: numberArg(args, 'pt_scene_chunk', 14) } : {}),
    ...(args['pt_bvh'] || args['pt_bvh_decode'] || args['pt_bvh_walk'] ? { bvh: { ...(args['pt_bvh'] ? { nodeFormat: args['pt_bvh'] as NodeFormat } : {}), ...(args['pt_bvh_decode'] ? { decode: args['pt_bvh_decode'] as 'exact' | 'folded' } : {}), ...(args['pt_bvh_walk'] ? { walk: args['pt_bvh_walk'] as 'nested' | 'single' } : {}) } } : {}),
    ...(args['pt_mips'] ? { mips: args['pt_mips'] as 'cpu' | 'gpu' } : {}),
    ...(args['pt_tex_binding'] ? { textureBinding: args['pt_tex_binding'] as 'arrays' | 'table' } : {}),
    ...(args['pt_tex_sizes'] ? { textureTableSizes: args['pt_tex_sizes'] as 'buckets' | 'native' } : {}),
    ...(args['pt_primary'] ? { primary: args['pt_primary'] as 'trace' | 'vbuffer' } : {}),
    ...(args['pt_counters'] ? { counters: args['pt_counters'] === '1' } : {}),
    ...(args['pt_validate'] === '1' ? { validate: true } : {}),
    ...(numberArg(args, 'pt_trip_budget', 0) > 0 ? { walkTripBudget: numberArg(args, 'pt_trip_budget', RT_WALK_TRIP_BUDGET) } : {}),
    ...(args['pt_count_walk'] ? { countWalk: args['pt_count_walk'] === '1' } : {}),
    ...(args['pt_aovs'] ? { aovs: args['pt_aovs'] === '1' } : {}),
    ...(args['pt_denoise'] ? { denoise: args['pt_denoise'] as 'oidn' } : {}),
    ...(args['pt_passes'] ? { passesPerSubmit: numberArg(args, 'pt_passes', 8) } : {}),
    ...(args['pt_refill'] ? { refill: args['pt_refill'] === '0' ? (false as const) : args['pt_refill'] === 'batch' ? ('batch' as const) : args['pt_refill'] === 'ordered' ? ('ordered' as const) : args['pt_refill'] === 'primary' ? ('primary' as const) : (true as const) } : {}),
    ...(args['pt_auto'] ? { auto: args['pt_auto'] === '1' } : {}),
    ...(args['pt_appends'] ? { appends: args['pt_appends'] as 'atomic' | 'subgroup' | 'auto' } : {}),
    ...(args['pt_sort'] ? { sort: args['pt_sort'] as 'none' | 'material' | 'octant' | 'both' } : {}),
    ...(args['pt_refill_threshold'] ? { refillThreshold: numberArg(args, 'pt_refill_threshold', 0.25) } : {}),
    ...(args['pt_layers'] ? { layers: args['pt_layers'] === 'auto' ? ('auto' as const) : numberArg(args, 'pt_layers', 1) } : {}),
    ...(args['pt_wf_stage_timing'] ? { stageTiming: args['pt_wf_stage_timing'] === '1' } : {}),
    ...(args['pt_tiles'] ? { tiles: args['pt_tiles'] === '1' ? true : args['pt_tiles'].startsWith('maxpaths:') ? { maxPaths: Number(args['pt_tiles'].slice(9)) } : { rows: Number(args['pt_tiles']) } } : {}),
  };
  const adapter = await createAdapter(rendererId, { frameBudget, bounces, emitters, mutracer, pt, ...(args['yield_ms'] !== undefined ? { yieldMs: numberArg(args, 'yield_ms', 50) } : {}), ...(args['gpu_ts'] === '1' ? { gpuTimestamps: true } : {}) });
  const reason = unsupportedReason(adapter.features, scene);
  const config = { ...adapter.info.config, spp, snapshots, scene: sceneName };

  if (reason && args['force'] !== '1') {
    reportResult({ scene: sceneName, renderer: adapter.info.id, config, metrics: { skipped: 1 }, notes: { skipped: reason } });
  } else {
    const loaded = await adapter.load(scene, { baseUrl: '/bench/assets' });
    const gpu = (adapter as unknown as { gpuContext?: { summary: AdapterSummary; device: GPUDevice } | null }).gpuContext;
    if (gpu) {
      adapterSummary = gpu.summary;
      deviceErrors = watchDevice(gpu.device);
    }
    const result = await adapter.render({ spp, snapshotsAtSpp: snapshots });
    if (gpu) await drainDevice(gpu.device);

    const name = `${adapter.info.id}__${sceneName}`;
    await uploadImage(name, result.image);
    for (const snap of result.snapshots ?? []) await uploadImage(`${name}__spp${snap.spp}`, snap.image);
    // Extra images of our own renderer (AOVs, counter heatmaps, the OIDN-denoised frame): next to the raw image, which stays the one the metrics read.
    for (const extra of (adapter as unknown as { extraImages?: { name: string; image: Parameters<typeof uploadImage>[1] }[] }).extraImages ?? []) await uploadImage(`${name}__${extra.name}`, extra.image);

    const { mean, nonFinite } = channelMeans(result.image.data, result.image.channels);
    const approximations = (adapter as unknown as { approximations?: string[] }).approximations ?? [];
    reportResult(
      {
        scene: sceneName,
        renderer: adapter.info.id,
        config,
        // Counters make a render instrumented: its time is not a result (R4), so the row is invalid for timing (notes.stats.instrumented = 1).
        valid: nonFinite === 0 && deviceErrors.length === 0 && !result.stats?.instrumented,
        metrics: {
          spp: result.spp,
          wall_ms: result.timings.wallMs,
          ms_per_spp: result.timings.wallMs / result.spp,
          load_ms: loaded.loadMs,
          compile_ms: loaded.compileMs ?? 0,
          mean_r: mean[0]!,
          mean_g: mean[1]!,
          mean_b: mean[2]!,
          non_finite_pixels: nonFinite,
          ...Object.fromEntries((result.snapshots ?? []).map((s) => [`wall_ms_at_${s.spp}`, s.wallMs])),
        },
        notes: {
          image: name,
          version: adapter.info.version,
          commit: adapter.info.commit,
          forced: reason ? reason : undefined,
          stats: result.stats,
          exporterApproximations: approximations.length,
        },
      },
      { adapter: adapterSummary, deviceErrors },
    );
    adapter.dispose();
  }
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
