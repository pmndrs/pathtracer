/**
 * Participating media (P5): the data model, the TypeScript twins of the WGSL estimators (`volume-wgsl.ts`) and the closed forms the checks compare with.
 * docs/internal/design/volumes.md has the derivations; DIVERGES V240+ the departures from pbrt-v4's `VolPathIntegrator`.
 *
 * A medium has `sigma_t(x) = density(x) * sigmaT` (RGB, per metre; density is 1 for a homogeneous medium), a single-scattering albedo
 * `albedo` (per channel, `sigma_s = albedo * sigma_t`) and a Henyey-Greenstein phase function with mean cosine `g` (pbrt's sign: g > 0 scatters forward).
 *
 * Estimators (all unbiased; the WGSL does the same arithmetic):
 *  - Free flight and collisions: delta tracking against the scalar majorant `mu = max density * max channel of sigmaT`. A tentative collision at x is
 *    one of {scatter, absorb, null} with per-channel shares (sigma_s / mu, sigma_a / mu, 1 - sigma_t / mu). Absorption contributes nothing, so it is never
 *    sampled: scatter is chosen with the scalar probability `ps = max(sigma_s) / mu` (weight sigma_s / max(sigma_s), at most 1 per channel), null otherwise
 *    (weight (1 - sigma_t / mu) / (1 - ps)). Reaching the end of the segment has weight 1. A grey medium gets weights 1 and 0 (classic delta tracking
 *    with absorption as a kill), a chromatic one gets the per-channel ratios, so one path serves all three channels.
 *  - Shadow transmittance: closed form `exp(-sigma_t d)` for a homogeneous medium, ratio tracking (a product of `1 - sigma_t / mu` over the tentative collisions) for a grid.
 *  - Phase: the HG density is sampled exactly, so the throughput weight of a phase-sampled bounce is 1.
 */

import { ptPhaseLobes, type PtPhase, type PtPhaseLobes } from './phase.ts';

export type VolRgb = readonly [number, number, number];

/** A dense density grid in the medium's own space: `worldToIndex` is the row-major 3x4 matrix taking a world point to index space (voxel centres at integer coordinates). */
export interface PtMediumGrid {
  resolution: readonly [number, number, number];
  worldToIndex: readonly number[];
  /** Largest density value in the grid (the majorant is this times the largest sigmaT channel). */
  densityMax: number;
  /** V3.1 (`volumeGrid.format: 'r8unorm'`): the grid's density is `texel * densityScale` (texel in 0..1). The table folds the scale into sigma_t (exact: `texel * (scale * sigmaT)`), so the kernel text is unchanged; `densityMax` and the majorants stay in density units. Default 1. */
  densityScale?: number;
  /** P1.7 (`volumes.gridSource: 'nanovdb'`): the grid's id in the host's `@pmndrs/vdb` `VDBGridPool`. The medium table then carries it in `info.y` (the resolution is not read by a nanovdb kernel). */
  gridId?: number;
  /**
   * P5.v11 (`volumes.gridLayout: 'atlas'` only): which of the kernel's several density grids (`volumeGrids[gridIndex]`) this medium reads; default 0. Media with the same index share one grid
   * (and must share its resolution); different indices may differ in resolution, density and format-compatible content. Every index below the largest must be used by some medium.
   */
  gridIndex?: number;
}

/** V4.5: parameters of an exponential height-fog medium. */
export interface PtMediumHeight {
  /** Height (world y) where the density is 1. */
  y0: number;
  /** Scale height H in metres: the density falls by e per H. */
  H: number;
}

export interface PtMedium {
  /** Per metre, already multiplied by the medium's `scale`. */
  sigmaT: VolRgb;
  /** sigma_s / sigma_t per channel (0 where sigma_t is 0). */
  albedo: VolRgb;
  /** Henyey-Greenstein mean cosine in (-1, 1) (lobe A when `lobes` is set: then `g` must equal `lobes.gA`). */
  g: number;
  grid?: PtMediumGrid;
  /**
   * V4.5 height fog (exponential atmosphere): `sigma_t(x) = sigmaT * exp(-(x.y - y0) / H)` in WORLD space (`sigmaT` is the extinction at height `y0`; H > 0 in metres). Free flight and shadow
   * transmittance use the closed-form optical depth (no majorant, no tracking); mutually exclusive with `grid`; refused with `forcedNee` / `equiangular`.
   */
  height?: PtMediumHeight;
  /**
   * V4.6 emission (opt-in): radiance `Le` (RGB) emitted per unit length in proportion to the absorption, `sigma_a(x) Le` with `sigma_a = (1 - albedo) sigma_t(x)` (pbrt-v4's source term; a grid medium
   * scales it with its density). Homogeneous media add the closed-form segment integral (`ptMediumEmissionSegment`), grid media one term per tentative collision of delta tracking. Needs the global
   * majorant (not `height`, not `majorant: 'brick'`). Absent / all zero = no emission and the kernel text is unchanged.
   */
  emission?: VolRgb;
  /** A two-lobe phase function (P5.v14, `phase.ts`): `(1 - w) HG(gA) + w Draine(gB, alpha)`. Absent or `w` 0 = one HG lobe of mean cosine `g` (the kernel text is then unchanged). */
  lobes?: PtPhaseLobes;
}

/** What one material id means to the integrator (0 = no medium, otherwise `medium index + 1`). */
export interface PtMaterialVolume {
  /** Medium on the side the geometric normal points away from (inside a closed mesh with outward winding). */
  interior: number;
  exterior: number;
  /** The surface is only a medium boundary: rays pass through it (pbrt `interface`, Mitsuba `null`). */
  boundary: boolean;
}

export interface PtVolumeOptions {
  media: readonly PtMedium[];
  /** Indexed by material id; ids past the end have no medium. */
  materials: readonly PtMaterialVolume[];
  /** Medium id (index + 1) the camera starts in; 0 / undefined = vacuum. */
  cameraMedium?: number;
  /**
   * V6.2: nested / overlapping media through a small medium STACK (default false: "last boundary wins", kernel text unchanged). A path (and each shadow ray) carries up to
   * `PT_MEDIUM_STACK_DEPTH` (4) medium ids packed 6 bits each into one u32 (so at most 63 media); the current medium is the TOP. Crossing a boundary mesh INTO its interior pushes
   * the boundary material's `interior` medium (0 pushes nothing), crossing OUT removes that id from wherever it sits (the most recent entry, so overlapping media pop in any
   * order); an id that is not on the stack is ignored. The material's `exterior` is not read (the stack remembers what was outside). Pushing onto a full stack drops the OUTERMOST
   * entry (the twin `ptMediumStackPush` reports it). Non-boundary surfaces with a medium pair (glass) push on a transmission inwards and pop on one outwards, reflections change nothing.
   * The camera starts with `cameraStack` (outermost first), else with `cameraMedium`. Wavefront: the interface-skip count of the path state shrinks to 8 bits (cap 255).
   */
  mediumStack?: boolean;
  /** V6.2: the media (1-based ids) containing the camera, OUTERMOST first (`ptDetectCameraMediumStack`); with `mediumStack` only. */
  cameraStack?: readonly number[];
  /**
   * Transmittance of a shadow ray through a HOMOGENEOUS medium: `'analytic'` (default, `exp(-sigma_t d)`, no noise) or `'ratio'` (ratio tracking against the majorant, what pbrt does:
   * same mean, more variance; the A/B of V241). A grid medium always uses ratio tracking. V2.2 `'residual'` (grid media with `majorant: 'brick'` and `volumeGrid.majorant`
   * built with `brickMajorants(.., .., { minima: true })`): residual ratio tracking (Novak et al. 2014), per DDA cell the analytic transmittance of the cell's minorant
   * times a ratio-tracking estimate of the residual (majorant - minorant); homogeneous media stay analytic. Same mean, fewer lookups in a smooth dense grid. V2.3 `'telescoping'` (same grid requirements as `'residual'`): Blender Cycles' estimator (Misso et al. 2022), per cell the analytic minorant times a
   * jittered-marching estimate of the residual optical depth with a randomly ordered debiasing term (see `telescopingTransmittance`); the estimate can be negative or above 1.
   */
  shadowTracking?: 'analytic' | 'ratio' | 'residual' | 'telescoping';
  /**
   * Majorant of a grid medium: `'global'` (densityMax x max sigma_t everywhere, V243) or `'brick'` (the largest density per 8^3 voxels, walked by a DDA; needs
   * `volumeGrid.majorant` = `brickMajorants(...)`, group 2 binding `PT_VOLUME_MAJORANT_BINDING`). Same estimator, fewer null collisions in a sparse grid; the A/B of V243.
   * D45 (#13, provisional): left unset, `create` (through `ptApplyMode` / `ptApplyMediaDefaults`) sets `'auto'` with `majorantAuto: { by: 'cost' }` for a grid medium, so the default is the cost rule, not a fixed 'global'; an explicit `'global'` keeps the global majorant,
   * and a kernel text built directly without `create` (`ptMegakernelBuild`) still reads an unset value as 'global'.
   */
  majorant?: 'global' | 'brick' | 'auto';
  /**
   * #13 `majorant: 'auto'`, decided once at kernel creation (`ptResolveMajorantAuto`, in `PtMegakernel.create` / `PtWavefront.create`): the kernel is then exactly the brick or the global kernel.
   * `by: 'bricks'` (default, the issue's option C): `'brick'` when the grid's majorant texture has at least `bricks` cells (`brickDims`; default `PT_MAJORANT_AUTO_BRICKS` = 512, i.e. 56^3 voxels and up).
   * `by: 'cost'`: `'brick'` when the walk's expected saving per DDA step, c* = (1 - rho) kappa 8 / 1.5 lookups, reaches `stepCost` (default `PT_MAJORANT_AUTO_STEP_COST` = 2), with
   * kappa = densityMax sigma_t (voxel size) the collisions per voxel crossing against the global majorant and rho the volume mean of the brick majorants over densityMax. It needs the
   * majorants, so they are built here (and kept for the kernel). Counts alone cannot see a thin medium (a 256^3 cloud with kappa 0.03 loses to global), `cost` can: `bench/volume-majorant-proxy.ts`.
   * Anything that needs the brick walk (`shadowTracking` residual / telescoping, `freeFlight` decomposition) resolves to `'brick'`; a NanoVDB source, an emitting grid medium or `guiding: 'vspg'` (no brick walk there) to `'global'`.
   */
  majorantAuto?: { by?: 'bricks' | 'cost'; bricks?: number; stepCost?: number };
  /**
   * V2.4: free flight in a grid medium with `majorant: 'brick'`. `'delta'` (default; kernel text unchanged): delta tracking against each DDA cell's majorant. `'decomposition'`:
   * decomposition tracking (Kutz, Habel, Li, Novak 2017) against the cell's minorant (needs `volumeGrid.majorant.minima`, `brickMajorants(.., .., { minima: true })`): the
   * control part sigmaT x min is sampled without density lookups (for a grey medium a control collision is always real), the residual sigmaT x (density - min) by delta tracking
   * against max - min. Same estimator expectation (unbiased), same path distribution for a grey medium; fewer lookups where min / max is high. Both schedulers (the wavefront's
   * intersect kernel runs the same free flight). Twin: `brickTrack`.
   */
  freeFlight?: 'delta' | 'decomposition';
  /**
   * V1.1: Russian roulette in ratio tracking (pbrt-v4's rule): when the largest channel of the running transmittance estimate is below 0.05, the ray ends with
   * probability 0.75 (estimate 0) and otherwise continues with the estimate times 4. Unbiased; the random number comes from the same stream. D44 (#14, provisional): `ptApplyMode` / `ptApplyMediaDefaults` (called by `create`) turn it ON for scenes with a grid medium in every mode; an explicit `false` turns it off. A kernel text built directly (`ptMegakernelBuild`, `ptVolumeWgsl`) without them still defaults to false (unchanged text).
   */
  trRoulette?: boolean;
  /**
   * V1.3: medium scatter events get their own cap `maxVolumeDepth` (`PtLimits`, read from `ptParams.forward.w`; unset = `maxDepth`). `depth` stays the TOTAL vertex
   * count (emission, MIS and sampler dimensions keep using it), a second counter counts the scatters; a surface vertex ends the path at `depth - scatters >= maxDepth`,
   * a medium scatter at `scatters >= maxVolumeDepth`, so scatters no longer eat the surface budget (Cycles / three-gpu-pathtracer style; pbrt and Mitsuba share one
   * depth: references use it off or with equal caps). Default off: the kernel text is unchanged.
   */
  separateDepth?: boolean;
  /**
   * V1.2: how a grid medium's density is read. `'manual'` (default): eight `textureLoad`s blended in the shader, exact, zero outside the grid. `'hardware'`: one
   * `textureSampleLevel` with a linear clamp-to-edge sampler (group 2 binding `PT_VOLUME_SAMPLER_BINDING`) times a per-axis boundary factor that restores the zero
   * outside (`gridBoundaryFactor`); the grid texture is then bound as filterable, so `r32float` needs the `float32-filterable` device feature (`r16float` does not).
   * Hardware filter weights are 8-bit, so the image differs slightly from `'manual'` (not bit-equal). Default `'manual'`: kernel text unchanged.
   * V7.6 `'stochastic'`: ONE `textureLoad` of a texel picked with probability equal to its trilinear weight (one-tap stochastic texture filtering, Pharr et al. 2024; three draws
   * from the stream the lookup runs on, twin `gridDensityStochastic`). Every tracking estimator here is linear in the density, so the mean is the manual lookup's (unbiased, exact f32
   * weights, no device feature, any grid format, dense or atlas); a grey medium's free flight even has the SAME distribution (the accept test is a Bernoulli of the mean). Ratio-tracked
   * shadows and chromatic media get a little more variance. Refused with `shadowTracking: 'telescoping'` (it exponentiates a marched optical depth: not linear).
   */
  densityFilter?: 'manual' | 'hardware' | 'stochastic';
  /**
   * V3.2: how the density grid is stored. `'dense'` (default, kernel text unchanged): one 3D texture of the whole grid (group 2 binding `PT_VOLUME_BINDING`).
   * `'atlas'`: only the OCCUPIED 8^3 bricks (the bricks of `brickMajorants`: a brick whose 9^3 trilinear support is all zero is dropped), each stored with its 9^3 support
   * (one voxel of apron on the +side: the lookups of a brick never leave it) in a 3D atlas texture at the same binding, plus an `r32uint` indirection texture at brick
   * resolution (`PT_VOLUME_INDIRECTION_BINDING`). Densities are identical to the dense lookup (same eight taps, same weights); build the textures with `buildBrickAtlas`
   * (`volumeGrid` of the kernel option is still the DENSE grid). With `densityFilter: 'hardware'` no boundary factor is needed (the zero voxels around the grid are stored).
   */
  gridLayout?: 'dense' | 'atlas';
  /**
   * P1.7: where the density lives. `'dense'` (default, kernel text unchanged): the 3D texture / atlas of the kernel option `volumeGrid`. `'nanovdb'`: NanoVDB images in a
   * `@pmndrs/vdb` `VDBGridPool`, bound as ONE read-only storage buffer at group 2 binding `PT_VOLUME_BINDING` (kernel option `volumeNanovdb`; no density, majorant or indirection
   * texture). `nanovdb.wgsl` is the text of `vdbModuleWgsl` for slot `PT_NANOVDB_SLOT` (profile `majorant` with `majorant: 'brick'`, `minima` when the estimator reads the cells'
   * minima, else `sample`; `outside: 'zero'`, which is this integrator's "zero outside the grid"). Every grid medium carries `grid.gridId`; several grids share the one binding.
   * The pool's own index-to-world map is not used: `grid.worldToIndex` still takes a world point to the image's index space. The brick majorants live in the pool
   * (`vdbBrickMajorant(image, { align: 'pathtracer', outside: 'zero', resolution })` or `pool.buildMajorant`). Not with `gridLayout: 'atlas'` or `densityFilter` `'hardware'` /
   * `'stochastic'`.
   */
  gridSource?: 'dense' | 'nanovdb';
  /**
   * P1.7: the `@pmndrs/vdb` WGSL module of `gridSource: 'nanovdb'` (see there). The library does not import `@pmndrs/vdb`: the host generates the text. The kernels call
   * `vdbAccessorInit`, `vdbSample` and, with `majorant: 'brick'`, `vdbMajorantInit`, `vdbMajorantNext` (+ `vdbMajorantMinimum` with minima): the module's `keep` list.
   * `accessor`: `'segment'` (default) keeps one accessor per ray segment through a medium (made at the segment's first density lookup) and passes it to every lookup of the
   * segment, so a module with a node cache (`cache: 'lower'` / `'lowerLeaf'`) reads far fewer words per lookup; `'lookup'` makes a new accessor in each lookup (the first build;
   * kept for the A/B). Same values either way.
   */
  nanovdb?: { wgsl: string; accessor?: 'segment' | 'lookup' };
  /**
   * P5.v15 / P5.v16 (megakernel only): extra per-pixel sums in the accumulator tail (`PT_VOLUME_OUTPUT_VEC4` vec4 per pixel after the radiance; layout in
   * `ptDecodeVolumeOutputs`): the radiance of scattering orders 0 and 1 (the light of paths with at most one scatter or bounce vertex, the expectation of a
   * `maxDepth` 1 render), the primary ray's transmittance through the media up to the first solid surface (ratio tracking on its own stream, so the beauty image
   * is bit-identical to the kernel without outputs), the per-sample second moment of the radiance (a standard error from one render) and the distance to the
   * camera ray's first scatter event. Default off (the kernel text is unchanged).
   * V7.3: combines with `forcedNee` / `equiangular` / `marchSamples`: the camera segment's forced estimate (depth 0) is order 1 and stays in the orders 0-1 plane; later
   * segments' estimates are order 2+ and are held in `ptVoLate` until the capture has read the sum (the plane still equals a `maxDepth` 1 render of the same seed per pixel).
   */
  outputs?: boolean;
  /**
   * V2.5b (megakernel, needs `outputs`): per-pixel adaptive sampling. `ptMain` returns at once for a pixel whose DONE flag (lane y of accumulator plane 3, written by
   * `PtMegakernel.renderUntil({ adaptive: true })` between batches) is set, so converged pixels stop costing samples. The decoders then divide each pixel by ITS OWN count
   * (accumulator .w). Default false: the kernel text is unchanged.
   */
  adaptive?: boolean;
  /**
   * V810 (megakernel, needs `adaptive`): tile-level retirement for `PtMegakernel.renderAllocatedTiled`. `ptMain` is dispatched INDIRECTLY over a compacted list of live 8 x 8 tiles
   * (the tile table and the list live in the accumulator tail after the volume outputs: 2 vec4 per tile), so no workgroup idles on a retired pixel and no per-pixel flag is read. A tile
   * is live while its sample count is below its budget (`ptTileBudgets`); a tiny compaction kernel (`ptTileCompactWgsl`, its own pipeline) rebuilds the list and the indirect args on the
   * GPU once per `tileBatch` passes, so a whole render needs no readback between the pilot and the end. The kernel is then tile-driven only: use `renderAllocatedTiled`
   * (a plain `encode` dispatches the live list too, and a tile with no budget is never live). Default false: the kernel text is unchanged.
   */
  tiles?: boolean;
  /**
   * V875 (megakernel, needs `tiles`): split a hot tile's remaining budget over `max` times more GPU threads, so a pass costs less latency (issue #22). A tile with K <= `max` (a power of two) gets
   * K x 64 paths per pass: every pixel takes K samples per pass (sample index `pass * K + j`), so the tile needs budget / K passes. `mode: 'slices'` (option a) runs K workgroups per tile that each take
   * one sample of all 64 pixels and write their own accumulator slice (WGSL has no f32 atomics); `PtMegakernel.runTiles` sums the slices in one reduction dispatch before a read. `mode: 'lanes'` (option b)
   * runs K workgroups per tile of 64 / K pixels x K samples each and reduces the K samples of a pixel in workgroup memory (no slices, no reduction dispatch). K per tile comes from the tile table
   * (`ptTileSplits`); K = 1 everywhere equals the plain tile kernel per pixel. Default off: the kernel text is unchanged. Refuses `walkTripBudget`.
   */
  tileSplit?: { mode: 'slices' | 'lanes'; max: number };
  /**
   * V4.2 (megakernel only): forced in-scatter next-event estimation in HOMOGENEOUS media (grid media are left alone). Every free-flight segment in a homogeneous medium adds one light
   * sample at a distance drawn from the truncated exponential on the segment, and a real collision of that segment no longer samples a light itself (the estimate is replaced, not
   * added): unbiased, and in thin media (most rays never scatter) it turns god rays from noise into a smooth estimate. Derivation and twin: `volume/forced-wgsl.ts`. Needs `nee`;
   * refused with `outputs`. Default false: the kernel text is unchanged.
   */
  forcedNee?: boolean;
  /**
   * V4.1 (megakernel only, implies `forcedNee`): equiangular distance sampling (Kulla and Fajardo 2012) for the forced in-scatter estimate. The light point is picked first; when it is on an emissive
   * triangle the distance along the segment is drawn from the equiangular density about that point or from the truncated exponential (one-sample MIS, balance heuristic, 1/2 each), which turns the
   * 1/r^2 noise of a lamp close to the ray into a smooth estimate. Sun / environment picks keep the exponential distance. Derivation and twin: `volume/equiangular-wgsl.ts`. Default false: the kernel text is unchanged.
   */
  equiangular?: boolean;
  /**
   * V7.1 (megakernel only, homogeneous media, implies `forcedNee`): the forced in-scatter estimate of the CAMERA ray's segment (depth 0) uses N = marchSamples stratified distances
   * u_i = (i + xi_i) / N (each through the same inverse CDF, its own light pick / point / shadow ray, averaged), like a raymarcher's light estimate per step but unbiased. With `equiangular`
   * each stratum stratifies its own CDF. Deeper segments keep one distance. Integer in [1, 64]; default undefined / 1: the kernel text is unchanged. Derivation: `volume/forced-wgsl.ts`.
   */
  marchSamples?: number;
  /**
   * V4.4 (megakernel only; needs `forcedNee`, `equiangular` or `marchSamples`): the forced in-scatter estimate also runs on GRID medium segments (otherwise only homogeneous ones). The distance is
   * drawn exactly as on a homogeneous segment (truncated exponential of the medium's scalar majorant, or its 50/50 mixture with equiangular), and the closed-form sigma_s exp(-sigma_t t)
   * becomes sigma_s(t) x T(0, t) with T ratio-tracked on its own forked stream (unbiased); a real collision on a grid segment then skips its own light sample, as on a homogeneous one.
   * Derivation and twin: `volume/forced-wgsl.ts` (`gridForcedEstimate`). Ignored without a grid medium. Default false: the kernel text is unchanged.
   */
  forcedGrid?: boolean;
  /**
   * V740 (megakernel and wavefront; needs `forcedGrid` and `equiangular`, refused with `marchSamples` > 1): the distance proposal of the forced estimate on GRID segments. `'equiangular'` (default)
   * is the V4.1 one: 50/50 of the majorant exponential and equiangular, both ignoring the density. `'density'` replaces the equiangular half by a K-bin table over the equiangular angle (equal widths
   * in t when the pick is the sun / environment) of density x transmittance, sampled at the bins' middles (K lookups per segment), so a lamp over an empty stretch of the ray stops losing:
   * `PT_DENSITY_EXP_WEIGHT` of the draws take the exponential, the rest the table; pdf closed form, unbiased for any table. Homogeneous segments are unchanged. Twin: `volume/equiangular-wgsl.ts` (`gridDensityEstimate`).
   */
  gridProposal?: 'equiangular' | 'density';
  /** V740: bins K of the `'density'` proposal's table, an integer in [2, 32] (default 8: `PT_DENSITY_BINS`). */
  gridProposalBins?: number;
  /**
   * V4.3 (megakernel only): volume scattering probability guiding (Cycles / Xu et al.) on the first free-flight segment of the primary ray in homogeneous and plain-loop grid media
   * (height and brick media keep delta tracking). `'vspg'` guides the probability that a majorant collision exists in the segment by the pixel's earlier scatter / pass-through
   * contributions (one vec4 per pixel in the accumulator tail), weighted (a / P, (1 - a) / (1 - P)): unbiased for any P, helps thin media where most camera rays never scatter.
   * Combinable with `forcedNee` / `equiangular`; refused with `outputs`, `aovs`, `accumulate: false`. Derivation and twin: `volume/vspg-wgsl.ts`. Default 'none': kernels are unchanged.
   */
  guiding?: 'none' | 'vspg';
  /**
   * V6.6: the medium table (sigma_t, albedo, g, lobe weights) is read from a UNIFORM buffer (group 2 binding `PT_VOLUME_MEDIA_BINDING`, no storage slot) instead of being compiled into the
   * kernel, so `PtMegakernel.setMedia` / `PtWavefront.setMedia` change the numbers without a recompile (then reset the accumulation). The structure stays compiled (see `ptVolumeMediaCompatible`).
   * Default false: the kernel text is unchanged.
   */
  runtimeParams?: boolean;
}

/** vec4 per pixel the volume outputs add to the accumulator (after the `width * height` radiance sums). */
export const PT_VOLUME_OUTPUT_VEC4 = 3;

/** The volume outputs averaged over `samples` (per pixel, row 0 = top, like `readImage`). */
export interface PtVolumeOutputs {
  width: number;
  height: number;
  samples: number;
  /** Mean radiance (rgb per pixel), the beauty image. */
  radiance: Float32Array;
  /** Orders 0 and 1 (rgb); `radiance - order01` is orders 2 and above. */
  order01: Float32Array;
  /** Transmittance of the primary ray through the media (1 - alpha), one value per pixel. */
  transmittance: Float32Array;
  /** Per-pixel standard error of the mean radiance (rgb): sqrt((E[L^2] - E[L]^2) / (N - 1)). */
  stdError: Float32Array;
  /** Mean distance from the camera to the camera ray's first scatter event, over the samples that had one (0 where none did). */
  firstScatterDistance: Float32Array;
  /** Fraction of samples whose camera ray scattered in a medium before reaching a surface or escaping. */
  scatterFraction: Float32Array;
  /** Samples each pixel received (all equal to `samples` unless the kernel is `adaptive`). */
  sampleCount: Float32Array;
}

/**
 * Decodes the accumulator of a kernel built with `volumes.outputs` (`sums` = the whole buffer: n radiance vec4, then plane p of n vec4 at offset (1 + p) n):
 * plane 0 = (orders 0-1 rgb, transmittance), plane 1 = (radiance^2 rgb, first-scatter distance), plane 2 = (first scatter happened 0/1, 0, 0, 0).
 */
export function ptDecodeVolumeOutputs(sums: Float32Array, width: number, height: number, samples: number, perPixel = false): PtVolumeOutputs {
  const n = width * height;
  if (sums.length < n * 4 * (1 + PT_VOLUME_OUTPUT_VEC4)) throw new RangeError(`ptDecodeVolumeOutputs: ${sums.length} floats for ${width} x ${height} pixels`);
  const N0 = Math.max(1, samples);
  const radiance = new Float32Array(n * 3), order01 = new Float32Array(n * 3), stdError = new Float32Array(n * 3);
  const sampleCount = new Float32Array(n);
  const transmittance = new Float32Array(n), firstScatterDistance = new Float32Array(n), scatterFraction = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = i * 4, p0 = (n + i) * 4, p1 = (2 * n + i) * 4, p2 = (3 * n + i) * 4;
    // `perPixel` (volumes.adaptive): each pixel's own count is the accumulator's w; otherwise the global one (the same number, so results are unchanged).
    const N = perPixel ? Math.max(1, sums[r + 3] as number) : N0;
    sampleCount[i] = perPixel ? (sums[r + 3] as number) : N0;
    for (let c = 0; c < 3; c++) {
      const mean = (sums[r + c] as number) / N;
      radiance[i * 3 + c] = mean;
      order01[i * 3 + c] = (sums[p0 + c] as number) / N;
      const m2 = (sums[p1 + c] as number) / N;
      stdError[i * 3 + c] = N > 1 ? Math.sqrt(Math.max(0, m2 - mean * mean) / (N - 1)) : 0;
    }
    transmittance[i] = (sums[p0 + 3] as number) / N;
    const hits = sums[p2] as number;
    scatterFraction[i] = hits / N;
    firstScatterDistance[i] = hits > 0 ? (sums[p1 + 3] as number) / hits : 0;
  }
  return { width, height, samples, radiance, order01, transmittance, stdError, firstScatterDistance, scatterFraction, sampleCount };
}

/**
 * Medium from the bench's coefficients. `phase` is a Henyey-Greenstein mean cosine, or a `PtPhase` (`{ type: 'hg' | 'hg2' | 'hgDraine' | 'mie', ... }`, V6.6):
 * a two-lobe phase sets `lobes` and `g` = lobe A's `gA`, so `ptMediumFrom(a, s, { type: 'mie', diameter: 20 })` is the whole call. `{ type: 'hg', g }` equals the number `g`.
 */
export function ptMediumFrom(sigmaA: VolRgb, sigmaS: VolRgb, phase: number | PtPhase = 0, scale = 1, grid?: PtMediumGrid, height?: PtMediumHeight): PtMedium {
  const sigmaT = [0, 1, 2].map((i) => ((sigmaA[i] as number) + (sigmaS[i] as number)) * scale) as unknown as [number, number, number];
  const albedo = [0, 1, 2].map((i) => ((sigmaT[i] as number) > 0 ? ((sigmaS[i] as number) * scale) / (sigmaT[i] as number) : 0)) as unknown as [number, number, number];
  const lobes = typeof phase === 'number' || phase.type === 'hg' ? undefined : ptPhaseLobes(phase);
  const g = typeof phase === 'number' ? phase : lobes ? lobes.gA : (phase as { g: number }).g;
  return { sigmaT, albedo, g, ...(lobes ? { lobes } : {}), ...(grid ? { grid } : {}), ...(height ? { height } : {}) };
}

/**
 * V6.6: a `volumeGrid` option with its brick majorants filled in when `volumes.majorant` is `'brick'` and the caller passed none (`brickMajorants(resolution, density)`;
 * with the minima when `shadowTracking` is `'residual'` / `'telescoping'`). A caller's own `majorant` is kept as is. Returns the argument itself when nothing is added.
 */
export function ptVolumeGridWithMajorant<G extends { resolution: readonly [number, number, number]; density: ArrayLike<number>; majorant?: unknown }>(
  grid: G | undefined,
  volumes: { majorant?: string; shadowTracking?: string; freeFlight?: string } | null | undefined,
): G | undefined {
  if (!grid || grid.majorant || volumes?.majorant !== 'brick') return grid;
  const minima = volumes.shadowTracking === 'residual' || volumes.shadowTracking === 'telescoping' || volumes.freeFlight === 'decomposition';
  return { ...grid, majorant: brickMajorants(grid.resolution, grid.density, { minima }) };
}

/** #13: default number of bricks from which `majorant: 'auto'` takes the brick walk (a starting point from two best-effort ratios; the quiet-pass sweep QUIET-PASS.md "majorant auto" settles it). */
export const PT_MAJORANT_AUTO_BRICKS = 512;
/** #13: default DDA step cost, in density lookups, for `majorantAuto.by: 'cost'` (fitted to the three 2026-11-24 ratios: 0.6 / 1.9 / 2.3; the quiet-pass sweep refits it). */
export const PT_MAJORANT_AUTO_STEP_COST = 2;

/** The number of cells of a grid's majorant texture (`brickDims`). */
export const ptBrickCount = (resolution: readonly [number, number, number]): number => { const d = brickDims(resolution); return d[0] * d[1] * d[2]; };

/**
 * #13 `majorantAuto.by: 'cost'`: the expected number of density lookups the brick walk saves per DDA step, c* = (1 - rho) kappa BRICK / 1.5 (a random ray crosses about 1.5 L / BRICK cells
 * for L voxels of path and meets kappa L collisions against the global majorant, rho of them left against the brick ones). `rho` = mean brick majorant / densityMax.
 */
export function ptBrickSavingPerStep(grid: PtMediumGrid, sigmaT: VolRgb, brickValues: ArrayLike<number>): number {
  const m = grid.worldToIndex;
  const vox = [0, 1, 2].map((a) => 1 / Math.hypot(m[4 * a] as number, m[4 * a + 1] as number, m[4 * a + 2] as number));
  const kappa = (grid.densityMax * Math.max(sigmaT[0], sigmaT[1], sigmaT[2]) / (grid.densityScale ?? 1)) * ((vox[0] as number + (vox[1] as number) + (vox[2] as number)) / 3);
  let sum = 0;
  for (let i = 0; i < brickValues.length; i++) sum += brickValues[i] as number;
  const rho = grid.densityMax > 0 && brickValues.length ? sum / brickValues.length / grid.densityMax : 1;
  return ((1 - rho) * kappa * BRICK) / 1.5;
}

/**
 * #13: resolves `integrator.volumes.majorant: 'auto'` to `'brick'` or `'global'` (see `majorantAuto`). Returns the argument itself when the option is not `'auto'`.
 * Everything below sees only `'global'` / `'brick'`, so an 'auto' kernel is byte-identical to the one it picks. `by: 'cost'` hands the majorants it built on to the kernel.
 */
export function ptResolveMajorantAuto<O extends { integrator?: { volumes?: { majorant?: string; majorantAuto?: { by?: 'bricks' | 'cost'; bricks?: number; stepCost?: number }; shadowTracking?: string; freeFlight?: string; guiding?: string; gridSource?: string; gridLayout?: string; media: readonly { grid?: PtMediumGrid; sigmaT?: VolRgb; emission?: readonly number[] }[] } | null | undefined }; volumeGrid?: { resolution: readonly [number, number, number]; density?: ArrayLike<number>; majorant?: { values: ArrayLike<number> } } | undefined }>(options: O): O {
  const v = options.integrator?.volumes;
  if (!v || v.majorant !== 'auto') return options;
  const gridMedium = v.media.find((m) => m.grid);
  const needsBrick = v.shadowTracking === 'residual' || v.shadowTracking === 'telescoping' || v.freeFlight === 'decomposition';
  const cannotBrick = v.gridSource === 'nanovdb' || v.guiding === 'vspg' || v.media.some((m) => m.grid && m.emission?.some((e) => e > 0)) || (v.gridLayout === 'atlas' && ptMediaGridCount(v.media) > 1);
  const g = options.volumeGrid;
  let pick: 'brick' | 'global' = 'global';
  let built: ReturnType<typeof brickMajorants> | undefined;
  if (gridMedium && g) {
    if (needsBrick) pick = 'brick';
    else if (!cannotBrick) {
      const a = v.majorantAuto ?? {};
      if (a.by === 'cost') {
        const mj = g.majorant ?? (g.density ? (built = brickMajorants(g.resolution, g.density)) : undefined);
        if (mj && ptBrickSavingPerStep(gridMedium.grid as PtMediumGrid, gridMedium.sigmaT ?? [1, 1, 1], mj.values) >= (a.stepCost ?? PT_MAJORANT_AUTO_STEP_COST)) pick = 'brick';
      } else if (ptBrickCount(g.resolution) >= (a.bricks ?? PT_MAJORANT_AUTO_BRICKS)) pick = 'brick';
    }
  }
  const { majorantAuto: _drop, ...rest } = v;
  const keep = pick === 'brick' && built && g && !g.majorant && !(v.shadowTracking === 'residual' || v.shadowTracking === 'telescoping' || v.freeFlight === 'decomposition');
  return { ...options, ...(keep ? { volumeGrid: { ...g, majorant: built } } : {}), integrator: { ...options.integrator, volumes: { ...rest, majorant: pick } } } as O;
}

/** V4.6: true when any medium of the table emits. */
export const ptMediumsEmit = (media: readonly PtMedium[]): boolean => media.some((m) => !!m.emission && (m.emission[0] > 0 || m.emission[1] > 0 || m.emission[2] > 0));

/** V4.6 closed form of a homogeneous medium's emission over a segment of length `len`: `Le (1 - albedo) (1 - exp(-sigma_t len))` per channel (= `Le sigma_a / sigma_t (1 - e^{-sigma_t len})`). */
export function ptMediumEmissionSegment(m: PtMedium, len: number): [number, number, number] {
  const le = m.emission ?? [0, 0, 0];
  return [0, 1, 2].map((c) => (le[c] as number) * (1 - (m.albedo[c] as number)) * (1 - Math.exp(-(m.sigmaT[c] as number) * len))) as [number, number, number];
}

/** The scalar majorant of delta tracking. */
export function ptMediumMajorant(m: PtMedium): number {
  return (m.grid ? m.grid.densityMax : 1) * Math.max(m.sigmaT[0], m.sigmaT[1], m.sigmaT[2]);
}

/** HG density of the angle between wo (towards the previous vertex) and wi: pbrt's convention (`+ 2 g cos`). Integrates to 1 over the sphere. */
export function hgPhase(cosTheta: number, g: number): number {
  const d = 1 + g * g + 2 * g * cosTheta;
  return ((1 - g * g) / (d * Math.sqrt(Math.max(d, 1e-12)))) / (4 * Math.PI);
}

/** cos(theta) between wo and the sampled wi, theta ~ HG (pbrt-v4 `SampleHenyeyGreenstein`). */
export function hgSampleCos(g: number, u: number): number {
  if (Math.abs(g) < 1e-3) return 1 - 2 * u;
  const s = (1 - g * g) / (1 + g - 2 * g * u);
  return -(1 + g * g - s * s) / (2 * g);
}

export type VolEventKind = 'pass' | 'scatter' | 'killed';
export interface VolEvent {
  kind: VolEventKind;
  /** Distance of the scatter (or `tmax` for a pass). */
  t: number;
  /** Throughput factor per channel. */
  weight: [number, number, number];
}

/** Density at a point; a homogeneous medium is 1 everywhere. `density` is the grid lookup (the TS twin of the texture fetch). */
export type DensityFn = (x: number, y: number, z: number) => number;

/** phi(x) = (1 - exp(-x)) / x (1 at 0), the shape factor of the optical depth; series below |x| 0.05, the exponent clamped so a long downward ray gives a large finite value. */
function heightPhi(x: number): number {
  if (Math.abs(x) < 0.05) return 1 - x / 2 + (x * x) / 6 - (x * x * x) / 24 + (x * x * x * x) / 120;
  return (1 - Math.exp(Math.min(-x, 80))) / x;
}

/** psi(c) = -ln(1 - c) / c (1 at 0), the inverse shape factor; series below |c| 0.05. */
function heightPsi(c: number): number {
  if (Math.abs(c) < 0.05) return 1 + c / 2 + (c * c) / 3 + (c * c * c) / 4 + (c * c * c * c) / 5;
  return -Math.log(1 - c) / c;
}

/**
 * V4.5: the unit optical depth of the height fog along o + t d over [0, L]: `G = integral of exp(-(y(t) - y0) / H) dt = e^{-a} L phi(L d.y / H)`, `a = (o.y - y0) / H`
 * (`d` unit; `tau_c = sigmaT_c * G`). Closed form `e^{-a} H / d.y (1 - exp(-L d.y / H))`; the `d.y -> 0` limit `e^{-a} L` is the series of `phi`.
 */
export function heightOpticalDepth(h: PtMediumHeight, o: VolRgb, d: VolRgb, L: number): number {
  const a = Math.min(Math.max((o[1] - h.y0) / h.H, -60), 60);
  return Math.exp(-a) * L * heightPhi((L * d[1]) / h.H);
}

/** V4.5: the distance t with `heightOpticalDepth(.., t) = xi` (exact inversion), for `xi` below the depth to infinity (`xi * d.y * e^a / H < 1`); the caller tests `xi < G(tmax)` first. */
export function heightDistance(h: PtMediumHeight, o: VolRgb, d: VolRgb, xi: number): number {
  const a = Math.min(Math.max((o[1] - h.y0) / h.H, -60), 60);
  const A = Math.exp(a);
  const c = Math.min((xi * d[1] * A) / h.H, 1 - 1e-7);
  return xi * A * heightPsi(c);
}

/**
 * V4.5 free flight in a height medium. One scalar rate `r = max_c(albedo_c sigmaT_c)` drives the sampling: `xi = -ln(1 - u) / r` in optical-depth-per-sigma units, a collision happens
 * at t with `G(t) = xi` if `xi < G(tmax)`. The collision is a scatter with weight `albedo_c sigmaT_c exp(-(sigmaT_c - r) xi) / r` (pdf `r e^{-r xi}` per unit G; the
 * absorbed share is not sampled, as in V240); reaching `tmax` has probability `exp(-r G)` and weight `exp(-(sigmaT_c - r) G)`. Pure absorption (`r = 0`) never collides and
 * the pass weight is the exact transmittance (zero variance). A chromatic medium whose smallest channel has `sigmaT_c < r / 2` has unbounded weight variance.
 */
export function heightTrack(m: PtMedium, o: VolRgb, d: VolRgb, tmax: number, rand: () => number): VolEvent {
  const h = m.height as PtMediumHeight;
  const ss = [0, 1, 2].map((c) => (m.sigmaT[c] as number) * (m.albedo[c] as number));
  const r = Math.max(ss[0] as number, ss[1] as number, ss[2] as number);
  const G = heightOpticalDepth(h, o, d, tmax);
  const xi = r > 0 ? -Math.log(1 - rand()) / r : Infinity;
  if (xi < G) {
    const w = [0, 1, 2].map((c) => ((ss[c] as number) * Math.exp(-((m.sigmaT[c] as number) - r) * xi)) / r) as [number, number, number];
    const t = heightDistance(h, o, d, xi);
    return Math.max(w[0], w[1], w[2]) > 0 ? { kind: 'scatter', t, weight: w } : { kind: 'killed', t, weight: w };
  }
  const Gc = Math.min(G, 1e30);
  return { kind: 'pass', t: tmax, weight: [0, 1, 2].map((c) => Math.exp(-((m.sigmaT[c] as number) - r) * Gc)) as [number, number, number] };
}

/** One free-flight segment of a path (`ptVolSample` in WGSL). `rand` returns uniform numbers in [0, 1). */
export function deltaTrack(m: PtMedium, o: VolRgb, d: VolRgb, tmax: number, rand: () => number, density: DensityFn = () => 1, emit?: [number, number, number]): VolEvent {
  if (m.height) return heightTrack(m, o, d, tmax, rand);
  const mu = ptMediumMajorant(m);
  const w: [number, number, number] = [1, 1, 1];
  if (!(mu > 0)) return { kind: 'pass', t: tmax, weight: w };
  // V4.6 `emit` (radiance added along the segment, in units of the path weight at the segment start): homogeneous = closed form once; grid = beta sigma_a Le / mu at every tentative collision.
  const le = emit && m.emission ? m.emission : undefined;
  if (emit && le && !m.grid) { const e = ptMediumEmissionSegment(m, tmax); for (let c = 0; c < 3; c++) emit[c] = (emit[c] as number) + e[c]!; }
  let t = 0;
  for (let i = 0; i < 4096; i++) {
    t += -Math.log(1 - rand()) / mu;
    if (t >= tmax) return { kind: 'pass', t: tmax, weight: w };
    const dens = m.grid ? density(o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t) : 1;
    const st = m.sigmaT.map((s) => s * dens);
    const ss = st.map((s, c) => s * (m.albedo[c] as number));
    if (emit && le && m.grid) for (let c = 0; c < 3; c++) emit[c] = (emit[c] as number) + (w[c] as number) * ((st[c] as number) - (ss[c] as number)) * (le[c] as number) / mu;
    const ssMax = Math.max(ss[0] as number, ss[1] as number, ss[2] as number);
    const ps = ssMax / mu;
    if (rand() < ps) return { kind: 'scatter', t, weight: [w[0] * (ss[0] as number) / ssMax, w[1] * (ss[1] as number) / ssMax, w[2] * (ss[2] as number) / ssMax] };
    for (let c = 0; c < 3; c++) w[c] = (w[c] as number) * ((1 - (st[c] as number) / mu) / (1 - ps));
    if (!(Math.max(w[0], w[1], w[2]) > 0)) return { kind: 'killed', t, weight: w };
  }
  return { kind: 'killed', t: tmax, weight: w };
}

/** Transmittance estimate over a segment (`ptVolTrSegment`): closed form for a homogeneous medium, ratio tracking for a grid. */
export function transmittance(m: PtMedium, o: VolRgb, d: VolRgb, len: number, rand: () => number, density: DensityFn = () => 1, roulette = false): [number, number, number] {
  if (m.height) {
    const G = Math.min(heightOpticalDepth(m.height, o, d, len), 1e30);
    return m.sigmaT.map((s) => Math.exp(-s * G)) as [number, number, number];
  }
  if (!m.grid) return m.sigmaT.map((s) => Math.exp(-s * len)) as [number, number, number];
  const mu = ptMediumMajorant(m);
  const tr: [number, number, number] = [1, 1, 1];
  if (!(mu > 0)) return tr;
  let t = 0;
  for (let i = 0; i < 4096; i++) {
    t += -Math.log(1 - rand()) / mu;
    if (t >= len) break;
    const dens = density(o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t);
    for (let c = 0; c < 3; c++) tr[c] = (tr[c] as number) * (1 - ((m.sigmaT[c] as number) * dens) / mu);
    if (!(Math.max(tr[0], tr[1], tr[2]) > 0)) break;
    if (roulette && Math.max(tr[0], tr[1], tr[2]) < 0.05) {
      if (rand() < 0.75) return [0, 0, 0];
      for (let c = 0; c < 3; c++) tr[c] = (tr[c] as number) * 4;
    }
  }
  return tr;
}

/** Trilinear density of a dense grid in index space (centres at integers, zero outside): the twin of `ptVolDensity`. */
export function gridDensity(grid: PtMediumGrid, data: ArrayLike<number>): DensityFn {
  const [nx, ny, nz] = grid.resolution;
  const m = grid.worldToIndex;
  const at = (i: number, j: number, k: number) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : (data[i + nx * (j + ny * k)] as number));
  return (x, y, z) => {
    const gx = (m[0] as number) * x + (m[1] as number) * y + (m[2] as number) * z + (m[3] as number);
    const gy = (m[4] as number) * x + (m[5] as number) * y + (m[6] as number) * z + (m[7] as number);
    const gz = (m[8] as number) * x + (m[9] as number) * y + (m[10] as number) * z + (m[11] as number);
    const i0 = Math.floor(gx), j0 = Math.floor(gy), k0 = Math.floor(gz);
    const fx = gx - i0, fy = gy - j0, fz = gz - k0;
    let acc = 0;
    for (let c = 0; c < 8; c++) {
      const di = c & 1, dj = (c >> 1) & 1, dk = (c >> 2) & 1;
      acc += at(i0 + di, j0 + dj, k0 + dk) * (di ? fx : 1 - fx) * (dj ? fy : 1 - fy) * (dk ? fz : 1 - fz);
    }
    return acc;
  };
}

/**
 * V7.6 (`densityFilter: 'stochastic'`): the twin of the one-tap `ptVolDensity`. Per axis one draw `u` (x, then y, then z) takes the upper texel when `u < fraction`, so a texel
 * is read with probability equal to its trilinear weight and the mean over `rand` is `gridDensity` (zero outside the grid, with no read). `taps` receives the texel index read.
 */
export function gridDensityStochastic(grid: PtMediumGrid, data: ArrayLike<number>, rand: () => number, taps?: number[]): DensityFn {
  const [nx, ny, nz] = grid.resolution;
  const m = grid.worldToIndex;
  return (x, y, z) => {
    const gx = (m[0] as number) * x + (m[1] as number) * y + (m[2] as number) * z + (m[3] as number);
    const gy = (m[4] as number) * x + (m[5] as number) * y + (m[6] as number) * z + (m[7] as number);
    const gz = (m[8] as number) * x + (m[9] as number) * y + (m[10] as number) * z + (m[11] as number);
    const i0 = Math.floor(gx), j0 = Math.floor(gy), k0 = Math.floor(gz);
    const ux = rand(), uy = rand(), uz = rand();
    const i = i0 + (ux < gx - i0 ? 1 : 0), j = j0 + (uy < gy - j0 ? 1 : 0), k = k0 + (uz < gz - k0 ? 1 : 0);
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 0;
    taps?.push(i + nx * (j + ny * k));
    return data[i + nx * (j + ny * k)] as number;
  };
}

/**
 * V1.2: the boundary factor of the hardware density lookup for ONE axis: a clamp-to-edge trilinear filter returns the edge texel outside the grid, the manual lookup
 * blends with zero there. The filter is separable, so `manual = clampedTrilinear * fx * fy * fz` with `f = clamp(g + 1, 0, 1) * clamp(n - g, 0, 1)` per axis
 * (g = index-space coordinate, n = resolution on that axis): 1 inside [0, n - 1], linear to 0 over [-1, 0] and [n - 1, n], 0 beyond.
 */
export const gridBoundaryFactor = (g: number, n: number): number => Math.min(Math.max(g + 1, 0), 1) * Math.min(Math.max(n - g, 0), 1);

/** World-to-index matrix (row-major 3x4) of a grid with `bounds` in medium space under the medium-to-world matrix `toWorld` (column-major 4x4; identity when omitted). */
export function gridWorldToIndex(resolution: readonly [number, number, number], bounds: readonly [VolRgb, VolRgb], toWorld?: readonly number[]): number[] {
  // medium space -> index space is diagonal: i = (p - p0) / (p1 - p0) * n - 0.5 = s p + o; then compose with the inverse of the medium-to-world matrix.
  const [p0, p1] = bounds;
  const sc = [0, 1, 2].map((a) => (resolution[a] as number) / ((p1[a] as number) - (p0[a] as number)));
  const off = [0, 1, 2].map((a) => -(p0[a] as number) * (sc[a] as number) - 0.5);
  const inv = toWorld ? invertAffine(toWorld) : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  const out: number[] = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) out.push((sc[r] as number) * (inv[r * 4 + c] as number) + (c === 3 ? (off[r] as number) : 0));
  return out;
}

/** Inverse of an affine column-major 4x4 as a row-major 3x4 (rows of [R | t]). */
export function invertAffine(m: readonly number[]): number[] {
  // column-major: m[col * 4 + row]
  const a = m[0] as number, b = m[4] as number, c = m[8] as number, tx = m[12] as number;
  const d = m[1] as number, e = m[5] as number, f = m[9] as number, ty = m[13] as number;
  const g = m[2] as number, h = m[6] as number, i = m[10] as number, tz = m[14] as number;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  const id = 1 / det;
  const r00 = (e * i - f * h) * id, r01 = (c * h - b * i) * id, r02 = (b * f - c * e) * id;
  const r10 = (f * g - d * i) * id, r11 = (a * i - c * g) * id, r12 = (c * d - a * f) * id;
  const r20 = (d * h - e * g) * id, r21 = (b * g - a * h) * id, r22 = (a * e - b * d) * id;
  return [r00, r01, r02, -(r00 * tx + r01 * ty + r02 * tz), r10, r11, r12, -(r10 * tx + r11 * ty + r12 * tz), r20, r21, r22, -(r20 * tx + r21 * ty + r22 * tz)];
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Brick majorants (`majorant: 'brick'`): a coarse grid of the largest density per 8^3 voxels, walked by a 3D DDA
// ---------------------------------------------------------------------------------------------------------------------------------

export const BRICK = 8;

/** Coarse grid dimensions of a density grid: coarse coordinate u = (index + 1) / 8, so cell c holds index space [8c - 1, 8c + 7) (the support of the trilinear lookup starts at -1). */
export function brickDims(resolution: readonly [number, number, number]): [number, number, number] {
  return [0, 1, 2].map((a) => Math.floor(((resolution[a] as number) + BRICK) / BRICK)) as [number, number, number];
}

/**
 * The majorant density of every coarse cell: the maximum over the (up to 9^3) voxels its trilinear lookups can read, x fastest.
 * V2.1 `minima: true` also returns the MINORANT (`minima`): the minimum over the same voxels, where a voxel outside the grid counts as 0 (the lookup is zero there), so every
 * trilinear density sample inside the cell lies in [minima, values].
 */
export function brickMajorants(resolution: readonly [number, number, number], data: ArrayLike<number>, options: { minima?: boolean } = {}): { resolution: [number, number, number]; values: Float32Array; minima?: Float32Array } {
  const [nx, ny, nz] = resolution;
  const dims = brickDims(resolution);
  const out = new Float32Array(dims[0] * dims[1] * dims[2]);
  const mins = options.minima ? new Float32Array(out.length) : null;
  for (let ck = 0; ck < dims[2]; ck++) for (let cj = 0; cj < dims[1]; cj++) for (let ci = 0; ci < dims[0]; ci++) {
    let m = 0;
    let lo = Infinity;
    if (mins && (ci * BRICK - 1 < 0 || ci * BRICK + BRICK > nx - 1 || cj * BRICK - 1 < 0 || cj * BRICK + BRICK > ny - 1 || ck * BRICK - 1 < 0 || ck * BRICK + BRICK > nz - 1)) lo = 0;
    for (let k = Math.max(0, ck * BRICK - 1); k <= Math.min(nz - 1, ck * BRICK + BRICK - 1); k++)
      for (let j = Math.max(0, cj * BRICK - 1); j <= Math.min(ny - 1, cj * BRICK + BRICK - 1); j++)
        for (let i = Math.max(0, ci * BRICK - 1); i <= Math.min(nx - 1, ci * BRICK + BRICK - 1); i++) {
          const v = data[i + nx * (j + ny * k)] as number;
          m = Math.max(m, v);
          if (v < lo) lo = v;
        }
    out[ci + dims[0] * (cj + dims[1] * ck)] = m;
    if (mins) mins[ci + dims[0] * (cj + dims[1] * ck)] = Math.min(lo, m);
  }
  return { resolution: dims, values: out, ...(mins ? { minima: mins } : {}) };
}

/**
 * V2.2 twin of the WGSL residual ratio tracker over the DDA cells of one ray: `density(t)` is the (trilinear) density along it, `cells` come from `ddaSegments` with
 * `max` / `min` the cell's majorant / minorant density, `sigmaT` the scalar extinction scale (max channel; the twin is grey), `rand()` uniform in [0, 1).
 * Per cell: exp(-sigmaT min d) (the control, analytic) x ratio tracking of the residual with majorant sigmaT (max - min) and weights 1 - sigmaT (density - min) / mu.
 * `lookups` counts the density evaluations. `trRoulette` is the V1.1 rule on the running estimate.
 */
export function residualTransmittance(
  cells: readonly { t0: number; t1: number; max: number; min: number }[], density: (t: number) => number, sigmaT: number, rand: () => number, trRoulette = false,
): { tr: number; lookups: number } {
  let tr = 1, lookups = 0;
  for (const c of cells) {
    tr *= Math.exp(-sigmaT * c.min * (c.t1 - c.t0));
    const mu = sigmaT * (c.max - c.min);
    if (!(mu > 0)) continue;
    let t = c.t0;
    for (let i = 0; i < 4096; i++) {
      t += -Math.log(1 - rand()) / mu;
      if (t >= c.t1) break;
      lookups++;
      tr *= 1 - (sigmaT * (density(t) - c.min)) / mu;
      if (!(tr > 0)) return { tr: 0, lookups };
      if (trRoulette && tr < 0.05) {
        if (rand() < 0.75) return { tr: 0, lookups };
        tr *= 4;
      }
    }
  }
  return { tr, lookups };
}

/**
 * Twin of the WGSL brick free flight (`ptVolSampleBrick`) over the DDA cells of one ray, with V2.4 decomposition tracking (Kutz, Habel, Li, Novak 2017) when `decomposition`
 * is set. `cells` as for `residualTransmittance`; `density(t)` the density along the ray; `m` gives sigmaT (RGB) and albedo (its grid's `densityScale` is ignored: pass
 * densities in sigmaT units). Plain (`decomposition` false): delta tracking against the cell majorant `mu = max(sigmaT) max`, one lookup per tentative collision.
 * Decomposition: sigma_t(x) = sigmaT min (the control, constant in the cell) + sigmaT (density(x) - min) (the residual). Control collisions (rate `max(sigmaT) min`) and
 * residual ones (rate `max(sigmaT) (max - min)`) are two independent Poisson processes, the earlier wins; that is sampled as their superposition: a tentative collision at
 * rate mu, a control one with probability min / max. A control collision needs no lookup (scatter probability max(sigmaT albedo) / max(sigmaT), the V240 per-channel weights;
 * for a grey medium it is always real: scatter or absorb), a residual one reads the density and is real with probability sigmaT (density - min) / mu_r. One uniform picks
 * the component and the event. The per-channel expected weights equal plain delta tracking's (docs/internal/design/volumes.md), so the estimator is unbiased; for a grey
 * medium the path distribution is identical and only the lookups change.
 */
export function brickTrack(
  m: Pick<PtMedium, 'sigmaT' | 'albedo'>, cells: readonly { t0: number; t1: number; max: number; min: number }[], density: (t: number) => number, rand: () => number, decomposition: boolean,
): VolEvent & { lookups: number } {
  const sMax = Math.max(...m.sigmaT);
  const w: [number, number, number] = [1, 1, 1];
  let lookups = 0;
  const ssC = m.sigmaT.map((s, c) => s * (m.albedo[c] as number));
  const ssCMax = Math.max(...ssC);
  const psc = ssCMax / sMax;
  for (const c of cells) {
    const mu = sMax * c.max;
    if (!(mu > 0)) continue;
    const pc = decomposition ? c.min / c.max : 0;
    const mr = sMax * (c.max - c.min);
    let t = c.t0;
    for (let i = 0; i < 4096; i++) {
      t += -Math.log(1 - rand()) / mu;
      if (t >= c.t1) break;
      const u = rand();
      if (u < pc) {
        if (u < pc * psc) return { kind: 'scatter', t, weight: [0, 1, 2].map((k) => w[k]! * ssC[k]! / ssCMax) as [number, number, number], lookups };
        for (let k = 0; k < 3; k++) w[k] = w[k]! * ((1 - (m.sigmaT[k] as number) / sMax) / (1 - psc));
        if (!(Math.max(...w) > 0)) return { kind: 'killed', t, weight: w, lookups };
        continue;
      }
      lookups++;
      const dens = density(t) - (decomposition ? c.min : 0);
      const mm = decomposition ? mr : mu;
      const st = m.sigmaT.map((s) => s * dens);
      const ss = st.map((s, k) => s * (m.albedo[k] as number));
      const ssMax = Math.max(...ss);
      const ps = ssMax / mm;
      if (u - pc < (1 - pc) * ps) return { kind: 'scatter', t, weight: [0, 1, 2].map((k) => w[k]! * ss[k]! / ssMax) as [number, number, number], lookups };
      for (let k = 0; k < 3; k++) w[k] = w[k]! * ((1 - st[k]! / mm) / (1 - ps));
      if (!(Math.max(...w) > 0)) return { kind: 'killed', t, weight: w, lookups };
    }
  }
  return { kind: 'pass', t: cells.length ? cells[cells.length - 1]!.t1 : 0, weight: w, lookups };
}

/**
 * V2.3 twin of the WGSL telescoping transmittance (Blender Cycles `volume_transmittance`, after Misso, Bitterli, Georgiev, Jarosz 2022 "Unbiased and consistent rendering
 * using biased estimators"; Cycles is Apache-2.0). Per DDA cell: the minorant is analytic, the residual optical depth (sigmaT (density - min)) is estimated by jittered
 * marching with k = clamp(round(sigma_c len), 1, 64) steps, sigma_c = sigmaT (max - min), plus a debiasing term of random order n (P(n) = 0.9 0.1^n, the tail lumped into
 * n = 4: N = 2^n independent k-step estimators averaged, plus (T_{Nk} - mean of the two interleaved halves T_{Nk/2}) / pmf). `shared(cell)` is the order's uniform: the
 * same for every pixel of a sample (GPU coherence), a function of the sample index and the cell number. The estimate is the exact expectation of T with Nk = 16 k steps (the cut-off
 * at order 4 drops the terms beyond it: bias = the jittered-marching error at 16 k steps), and may be negative or above 1.
 */
export function telescopingTransmittance(
  cells: readonly { t0: number; t1: number; max: number; min: number }[], density: (t: number) => number, sigmaT: number, rand: () => number, shared: (cell: number) => number, cutOff = 4,
): { tr: number; lookups: number } {
  let tr = 1, lookups = 0;
  cells.forEach((c, ci) => {
    const len = c.t1 - c.t0;
    tr *= Math.exp(-sigmaT * c.min * len);
    const sc = sigmaT * (c.max - c.min);
    if (!(sc > 0)) return;
    const k = Math.min(64, Math.max(1, Math.round(sc * len)));
    const nf = Math.floor(Math.log(Math.max(shared(ci), 1e-7)) / Math.log(0.1));
    const n = Math.min(nf, cutOff);
    const pmf = n === cutOff ? 0.1 ** n : 0.9 * 0.1 ** n;
    const N = 2 ** n, step = len / (N * k), off = rand();
    const tau = (s: number): number => { lookups++; return step * sigmaT * (density(c.t0 + (off + s) * step) - c.min); };
    if (N === 1) {
      let tk = 0;
      for (let i = 0; i < k; i++) tk += tau(i);
      tr *= Math.exp(-tk);
      return;
    }
    const tj: number[] = [0, 0];
    let tj1 = 0, Tk = 0;
    for (let m = 0; m < N; m++) {
      let tk = 0;
      for (let i = 0; i < k; i++) {
        const s = i * N + m, t = tau(s);
        tk += t * N; tj[s % 2]! += t * 2; tj1 += t;
      }
      Tk += Math.exp(-tk);
    }
    tr *= Tk / N + (Math.exp(-tj1) - 0.5 * (Math.exp(-tj[0]!) + Math.exp(-tj[1]!))) / pmf;
  });
  return { tr, lookups };
}

export interface DdaSegment { t0: number; t1: number; cell: [number, number, number] }

/** The coarse cells a ray crosses inside the grid's support box, in order, with the parametric range of each (twin of `ptDdaInit` / `ptDdaNext`). `a`, `b`: the ray in index space (point and direction per unit t). */
export function ddaSegments(dims: readonly [number, number, number], a: VolRgb, b: VolRgb, tmax: number): DdaSegment[] {
  const ua = a.map((v) => (v + 1) / BRICK), ub = b.map((v) => v / BRICK);
  let tEnter = 0, tExit = tmax;
  for (let k = 0; k < 3; k++) {
    if (Math.abs(ub[k] as number) < 1e-20) {
      if ((ua[k] as number) < 0 || (ua[k] as number) >= (dims[k] as number)) return [];
    } else {
      const t0 = (0 - (ua[k] as number)) / (ub[k] as number), t1 = ((dims[k] as number) - (ua[k] as number)) / (ub[k] as number);
      tEnter = Math.max(tEnter, Math.min(t0, t1));
      tExit = Math.min(tExit, Math.max(t0, t1));
    }
  }
  if (!(tEnter < tExit)) return [];
  const cell = [0, 1, 2].map((k) => Math.min(dims[k]! - 1, Math.max(0, Math.floor((ua[k] as number) + (ub[k] as number) * tEnter))));
  const step = ub.map((v) => (v > 0 ? 1 : -1));
  const tNext = [0, 1, 2].map((k) => (Math.abs(ub[k] as number) < 1e-20 ? 1e30 : ((cell[k] as number) + ((ub[k] as number) > 0 ? 1 : 0) - (ua[k] as number)) / (ub[k] as number)));
  const dt = ub.map((v) => (Math.abs(v) < 1e-20 ? 1e30 : Math.abs(1 / v)));
  const out: DdaSegment[] = [];
  let t = tEnter;
  for (let guard = 0; guard < 4096; guard++) {
    let axis = 0;
    if ((tNext[1] as number) < (tNext[axis] as number)) axis = 1;
    if ((tNext[2] as number) < (tNext[axis] as number)) axis = 2;
    const t1 = Math.min(tNext[axis] as number, tExit);
    out.push({ t0: t, t1, cell: [cell[0] as number, cell[1] as number, cell[2] as number] });
    t = t1;
    if (t1 >= tExit) break;
    cell[axis] = (cell[axis] as number) + (step[axis] as number);
    tNext[axis] = (tNext[axis] as number) + (dt[axis] as number);
    if ((cell[axis] as number) < 0 || (cell[axis] as number) >= (dims[axis] as number)) break;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Closed forms (the oracle of `bench/pages/volume-check.ts` and the unit tests)
// ---------------------------------------------------------------------------------------------------------------------------------

/** Unscattered transmittance of a slab of thickness `thickness` seen at cosine `mu` of the normal: exp(-sigma_t d / mu). */
export function slabTransmittance(sigmaT: number, thickness: number, mu = 1): number {
  return Math.exp((-sigmaT * thickness) / mu);
}

/**
 * Radiance leaving a plane-parallel slab of homogeneous medium (the camera ray enters at cosine `mu` with the normal) under a uniform sky of radiance `L`
 * (no other light), counting the unscattered light and at most ONE scattering event (pbrt `maxdepth` 1 + the free medium vertex; see volume-check's depth
 * note). Isotropic or HG phase; the slab is bounded by interface surfaces (no reflection). Quadrature over the scatter depth and the exit direction.
 */
export function slabSingleScatter(sigmaT: number, albedo: number, g: number, thickness: number, mu: number, L = 1, steps = 96, nmu = 120, nphi = 32): number {
  const unscattered = L * Math.exp((-sigmaT * thickness) / mu);
  // scatter at slab depth z (along the ray: s = z / mu); then the sky light arrives from direction w' (cos mu' with the normal, both hemispheres: light comes
  // from above through the thickness z (up) or from below through thickness - z (down)), phase p(wo, wi) with wo = -ray direction.
  const wo = [0, Math.sqrt(1 - mu * mu), mu] as const; // pointing back towards the camera (up = +z is the camera side)
  let acc = 0;
  const nz = steps;
  for (let iz = 0; iz < nz; iz++) {
    const z = ((iz + 0.5) / nz) * thickness; // depth below the top face
    const s = z / mu;
    const wDepth = sigmaT * albedo * Math.exp(-sigmaT * s) * (thickness / nz / mu);
    // integrate the phase over the sphere of incoming directions
    let inner = 0;
    for (let a = 0; a < nmu; a++) {
      const c = -1 + ((a + 0.5) / nmu) * 2; // cos of wi with +z
      for (let b = 0; b < nphi; b++) {
        const phi = ((b + 0.5) / nphi) * 2 * Math.PI;
        const sn = Math.sqrt(Math.max(0, 1 - c * c));
        const wi = [sn * Math.cos(phi), sn * Math.sin(phi), c] as const;
        const cosT = wo[0] * wi[0] + wo[1] * wi[1] + wo[2] * wi[2];
        // distance to the slab face that wi exits through
        const dist = c > 0 ? z / c : (thickness - z) / -c;
        inner += hgPhase(cosT, g) * Math.exp(-sigmaT * dist);
      }
    }
    inner *= (2 / nmu) * ((2 * Math.PI) / nphi);
    acc += wDepth * inner;
  }
  return unscattered + L * acc;
}

/**
 * The same single-scattering slab as `slabSingleScatter`, for any phase function and peaked ones in particular (P5.v13: HG g 0.85 and up, droplet lobes).
 * `phase(cosTheta)` is the density of the angle between wo (towards the camera) and wi (towards the light), pbrt's convention: forward scattering is cosTheta = -1.
 * The depth integral is analytic (the scatter depth z enters only through two exponentials), so only the sphere of incident directions is a quadrature, in polar
 * coordinates around the FORWARD direction -wo with a quadratic warp alpha = pi t^2 (dense at the peak: g 0.99 has a half width of about 0.6 degrees).
 */
export function slabSingleScatterPhase(sigmaT: number, albedo: number, phase: (cosTheta: number) => number, thickness: number, mu: number, L = 1, nAlpha = 4096, nPhi = 256): number {
  const unscattered = L * Math.exp((-sigmaT * thickness) / mu);
  const s = Math.sqrt(Math.max(0, 1 - mu * mu));
  const f = [0, -s, -mu] as const; // forward = -wo, wo = (0, s, mu) points back to the camera
  // an orthonormal frame around f
  const e1 = Math.abs(f[2]) < 0.9 ? normalize3(cross3(f, [0, 0, 1])) : normalize3(cross3(f, [1, 0, 0]));
  const e2 = cross3(f, e1);
  const T = thickness, st = sigmaT;
  // integral over the scatter depth z in [0, T] of (sigma_t albedo / mu) exp(-st z / mu) exp(-st dist(z, c)) dz
  const depthFactor = (c: number): number => {
    if (Math.abs(c) < 1e-12) return 0; // grazing incidence: the light travels an infinite distance inside an infinite slab
    if (c > 0) {
      const k = 1 / mu + 1 / c;
      return (-Math.expm1(-st * T * k)) / (st * k * mu);
    }
    const ac = -c;
    const k = 1 / mu - 1 / ac;
    // exp(-st T / ac) (1 - exp(-st T k)) / (st k) = (exp(-st T / ac) - exp(-st T / mu)) / (st k), written so that neither factor overflows near grazing
    const x = st * T * k;
    if (Math.abs(x) < 1e-6) return (Math.exp((-st * T) / ac) * T * (1 - x / 2)) / mu;
    return (Math.exp((-st * T) / ac) - Math.exp((-st * T) / mu)) / (st * k * mu);
  };
  let acc = 0;
  for (let a = 0; a < nAlpha; a++) {
    const t = (a + 0.5) / nAlpha;
    const alpha = Math.PI * t * t;
    const dAlpha = 2 * Math.PI * t / nAlpha;
    const ca = Math.cos(alpha), sa = Math.sin(alpha);
    // cosTheta between wo and wi = -cos(alpha) (wi at angle alpha from forward)
    const p = phase(-ca);
    let ring = 0;
    for (let b = 0; b < nPhi; b++) {
      const phi = ((b + 0.5) / nPhi) * 2 * Math.PI;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const wiz = ca * f[2] + sa * (cp * (e1[2] as number) + sp * (e2[2] as number));
      ring += depthFactor(wiz);
    }
    acc += p * ring * ((2 * Math.PI) / nPhi) * sa * dAlpha;
  }
  return unscattered + L * st * albedo * acc;
}

function cross3(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [(a[1] as number) * (b[2] as number) - (a[2] as number) * (b[1] as number), (a[2] as number) * (b[0] as number) - (a[0] as number) * (b[2] as number), (a[0] as number) * (b[1] as number) - (a[1] as number) * (b[0] as number)];
}
function normalize3(v: readonly number[]): [number, number, number] {
  const l = Math.hypot(v[0] as number, v[1] as number, v[2] as number);
  return [(v[0] as number) / l, (v[1] as number) / l, (v[2] as number) / l];
}

/** Fraction of a sphere of radius R (interface boundary, uniform sky, albedo 1, any phase) that reaches the camera: 1 (energy conservation); the radiance equals the sky. */
export const FURNACE_RADIANCE = 1;

// ---------------------------------------------------------------------------------------------------------------------------------
// r16float grids (P5.v18)
// ---------------------------------------------------------------------------------------------------------------------------------

const F16_VIEW = new DataView(new ArrayBuffer(4));
/** IEEE half bits of an f32 value, round to nearest even (subnormals and infinities included). */
export function f32ToF16Bits(v: number): number {
  F16_VIEW.setFloat32(0, v);
  const x = F16_VIEW.getUint32(0);
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    const half = 1 << (shift - 1);
    let m = mant >>> shift;
    const rest = mant & ((1 << shift) - 1);
    if (rest > half || (rest === half && (m & 1))) m++;
    return sign | m;
  }
  let m = mant >>> 13;
  const rest = mant & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && (m & 1))) {
    m++;
    if (m === 0x400) { m = 0; e++; if (e >= 0x1f) return sign | 0x7c00; }
  }
  return sign | (e << 10) | m;
}

export function f16BitsToF32(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 0x1f) return m ? NaN : sign * Infinity;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}

/** The grid with every value rounded to the nearest f16 (as f32): compute `densityMax` and `brickMajorants` from THIS array before uploading it as `r16float`. */
export function ptRoundGridF16(density: ArrayLike<number>): Float32Array {
  const out = new Float32Array(density.length);
  for (let i = 0; i < density.length; i++) out[i] = f16BitsToF32(f32ToF16Bits(density[i] as number));
  return out;
}

/** The half bits of a grid; with `exact`, throws on the first value f16 cannot hold exactly (round with `ptRoundGridF16` first). */
// r8unorm grids (V3.1)
const dequantR8 = (byte: number, scale: number): number => Math.fround((byte / 255) * scale);

/** Quantise a density grid to r8unorm with a per-grid scale (the maximum), round to nearest: `bytes` are the texels, `dequantized` the values the GPU reads (compute `densityMax` and `brickMajorants` from THAT array, and put `scale` in `PtMediumGrid.densityScale` and `volumeGrid.scale`). */
export function ptQuantizeGridR8(density: ArrayLike<number>): { bytes: Uint8Array; scale: number; dequantized: Float32Array } {
  let scale = 0;
  for (let i = 0; i < density.length; i++) { const v = density[i] as number; if (!(v >= 0) || !Number.isFinite(v)) throw new RangeError(`ptQuantizeGridR8: value ${v} at ${i} is not a finite non-negative density`); if (v > scale) scale = v; }
  scale = Math.fround(scale);
  const bytes = new Uint8Array(density.length);
  const dequantized = new Float32Array(density.length);
  if (scale > 0) for (let i = 0; i < density.length; i++) { const b = Math.min(255, Math.round(((density[i] as number) / scale) * 255)); bytes[i] = b; dequantized[i] = dequantR8(b, scale); }
  return { bytes, scale: scale > 0 ? scale : 1, dequantized };
}

/** The r8unorm bytes of a grid with the given scale; throws on the first value that is not on the r8 grid (`ptQuantizeGridR8` first). */
export function ptR8Bytes(density: ArrayLike<number>, scale: number): Uint8Array {
  if (!(scale > 0) || !Number.isFinite(scale)) throw new RangeError(`volumeGrid r8unorm: scale ${scale} must be positive`);
  const out = new Uint8Array(density.length);
  for (let i = 0; i < density.length; i++) {
    const v = density[i] as number;
    const b = Math.max(0, Math.min(255, Math.round((v / scale) * 255)));
    if (dequantR8(b, scale) !== Math.fround(v)) throw new RangeError(`volumeGrid r8unorm: value ${v} at ${i} is not on the r8 grid of scale ${scale}; use ptQuantizeGridR8 and compute densityMax / the brick majorants from its \`dequantized\` array`);
    out[i] = b;
  }
  return out;
}

const F32_BITS = new DataView(new ArrayBuffer(4));
const nextF32 = (v: number, up: boolean): number => { if (v === 0) return up ? 1.4e-45 : 0; F32_BITS.setFloat32(0, v); F32_BITS.setUint32(0, F32_BITS.getUint32(0) + (up === v > 0 ? 1 : -1)); return F32_BITS.getFloat32(0); };
/** A majorant (or, with `up = false`, a minorant) in density units to the texel units the GPU reads (divide by the scale; one f32 ulp outward so a rounded quotient still bounds). */
export function ptTexelBound(v: number, scale: number, up = true): number { return v > 0 ? nextF32(Math.fround(v / scale), up) : 0; }

export function ptF16Bits(density: ArrayLike<number>, exact = false): Uint16Array {
  const out = new Uint16Array(density.length);
  for (let i = 0; i < density.length; i++) {
    const v = density[i] as number;
    const h = f32ToF16Bits(v);
    if (exact && f16BitsToF32(h) !== Math.fround(v)) throw new RangeError(`volumeGrid r16float: value ${v} at ${i} is not an f16 value; round the grid with ptRoundGridF16 and compute densityMax / the brick majorants from the rounded grid`);
    out[i] = h;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Sparse brick atlas (V3.2, `volumes.gridLayout: 'atlas'`)
// ---------------------------------------------------------------------------------------------------------------------------------

/** Atlas cell edge in voxels: brick `c` holds the grid voxels [8c - 1, 8c + 7] (the support of every lookup whose floor(index) lies in [8c - 1, 8c + 6]). */
export const ATLAS_CELL = BRICK + 1;
/** Indirection value of an empty brick (the density there is exactly 0). A full value is `bx | by << 10 | bz << 20` (atlas brick coordinates). */
export const ATLAS_EMPTY = 0xffffffff;

export interface BrickAtlas {
  /** The grid resolution and the brick grid (`brickDims`). */
  resolution: [number, number, number];
  cells: [number, number, number];
  /** Atlas size in bricks and in texels (`ATLAS_CELL` per brick). */
  bricks: [number, number, number];
  dims: [number, number, number];
  /** Density texels of the atlas, x fastest; voxels outside the grid are 0. */
  data: Float32Array;
  /** The indirection texels (`ATLAS_EMPTY` or `bx | by << 10 | bz << 20`), x fastest over `cells`. */
  indirection: Uint32Array;
  occupied: number;
}

/** Atlas packing of a dense density grid: occupied bricks in x-fastest order, laid out in a near-cubic block of bricks. */
export function buildBrickAtlas(resolution: readonly [number, number, number], data: ArrayLike<number>): BrickAtlas {
  const [nx, ny, nz] = resolution;
  const cells = brickDims(resolution);
  const total = cells[0] * cells[1] * cells[2];
  const mj = brickMajorants(resolution, data).values;
  let occupied = 0;
  for (let i = 0; i < total; i++) if ((mj[i] as number) > 0) occupied++;
  const ax = Math.max(1, Math.ceil(Math.cbrt(occupied)));
  const ay = ax;
  const az = Math.max(1, Math.ceil(occupied / (ax * ay)));
  if (ax > 1023 || az > 1023) throw new RangeError(`buildBrickAtlas: ${occupied} bricks do not fit the 10-bit atlas coordinates`);
  const dims: [number, number, number] = [ax * ATLAS_CELL, ay * ATLAS_CELL, az * ATLAS_CELL];
  const atlas = new Float32Array(dims[0] * dims[1] * dims[2]);
  const indirection = new Uint32Array(total).fill(ATLAS_EMPTY);
  let n = 0;
  for (let ck = 0; ck < cells[2]; ck++) for (let cj = 0; cj < cells[1]; cj++) for (let ci = 0; ci < cells[0]; ci++) {
    const ci1 = ci + cells[0] * (cj + cells[1] * ck);
    if (!((mj[ci1] as number) > 0)) continue;
    const bx = n % ax, by = Math.floor(n / ax) % ay, bz = Math.floor(n / (ax * ay));
    n++;
    indirection[ci1] = (bx | (by << 10) | (bz << 20)) >>> 0;
    for (let k = 0; k < ATLAS_CELL; k++) for (let j = 0; j < ATLAS_CELL; j++) for (let i = 0; i < ATLAS_CELL; i++) {
      const gi = ci * BRICK - 1 + i, gj = cj * BRICK - 1 + j, gk = ck * BRICK - 1 + k;
      if (gi < 0 || gj < 0 || gk < 0 || gi >= nx || gj >= ny || gk >= nz) continue;
      atlas[bx * ATLAS_CELL + i + dims[0] * (by * ATLAS_CELL + j + dims[1] * (bz * ATLAS_CELL + k))] = data[gi + nx * (gj + ny * gk)] as number;
    }
  }
  return { resolution: [nx, ny, nz], cells, bricks: [ax, ay, az], dims, data: atlas, indirection, occupied };
}

/** Texel count and bytes of the atlas plus its indirection (`bytesPerTexel`: 4 r32float, 2 r16float, 1 r8unorm) against the dense grid. */
export function brickAtlasMemory(atlas: BrickAtlas, bytesPerTexel: number): { atlasBytes: number; indirectionBytes: number; denseBytes: number; ratio: number; occupied: number; bricks: number } {
  const atlasBytes = atlas.data.length * bytesPerTexel;
  const indirectionBytes = atlas.indirection.length * 4;
  const denseBytes = atlas.resolution[0] * atlas.resolution[1] * atlas.resolution[2] * bytesPerTexel;
  return { atlasBytes, indirectionBytes, denseBytes, ratio: (atlasBytes + indirectionBytes) / denseBytes, occupied: atlas.occupied, bricks: atlas.indirection.length };
}

/** The twin of the atlas `ptVolDensity` (manual filter) in index space: the dense trilinear lookup, read through the indirection (an empty brick is 0). `taps` receives every atlas texel read. */
export function atlasDensityAtIndex(atlas: BrickAtlas, gx: number, gy: number, gz: number): number {
  const fl = [Math.floor(gx), Math.floor(gy), Math.floor(gz)];
  const fr = [gx - (fl[0] as number), gy - (fl[1] as number), gz - (fl[2] as number)];
  const c = fl.map((f) => (f + 1) >> 3);
  if (c.some((v, a) => v < 0 || v >= (atlas.cells[a] as number))) return 0;
  const pk = atlas.indirection[(c[0] as number) + atlas.cells[0] * ((c[1] as number) + atlas.cells[1] * (c[2] as number))] as number;
  if (pk === ATLAS_EMPTY) return 0;
  const org = [(pk & 1023) * ATLAS_CELL, ((pk >> 10) & 1023) * ATLAS_CELL, ((pk >>> 20) & 1023) * ATLAS_CELL];
  const loc = fl.map((f, a) => f - ((c[a] as number) * BRICK - 1));
  let acc = 0;
  for (let k = 0; k < 8; k++) {
    const di = k & 1, dj = (k >> 1) & 1, dk = (k >> 2) & 1;
    const v = atlas.data[(org[0] as number) + (loc[0] as number) + di + atlas.dims[0] * ((org[1] as number) + (loc[1] as number) + dj + atlas.dims[1] * ((org[2] as number) + (loc[2] as number) + dk))] as number;
    acc += v * (di ? (fr[0] as number) : 1 - (fr[0] as number)) * (dj ? (fr[1] as number) : 1 - (fr[1] as number)) * (dk ? (fr[2] as number) : 1 - (fr[2] as number));
  }
  return acc;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Several grids in one atlas (P5.v11, `PtMediumGrid.gridIndex`)
// ---------------------------------------------------------------------------------------------------------------------------------

/** Number of distinct density grids the grid media of a medium list read (largest `grid.gridIndex` + 1; 0 without a grid medium). More than 1 = the multi-grid atlas kernel. */
export function ptMediaGridCount(media: readonly { grid?: { gridIndex?: number } }[]): number {
  let n = 0;
  for (const m of media) if (m.grid) n = Math.max(n, (m.grid.gridIndex ?? 0) + 1);
  return n;
}

/** The resolution of each grid index, from the media that read it (the first one; `ptVolumeValidate` checks that they agree). `undefined` for an unused index. */
export function ptMediaGridResolutions(media: readonly PtMedium[]): ([number, number, number] | undefined)[] {
  const out: ([number, number, number] | undefined)[] = Array.from({ length: ptMediaGridCount(media) }, () => undefined);
  for (const m of media) if (m.grid && !out[m.grid.gridIndex ?? 0]) out[m.grid.gridIndex ?? 0] = [...m.grid.resolution] as [number, number, number];
  return out;
}

/** First z layer (in brick cells) of every grid in the stacked indirection texture; the last entry is the total depth. Grid g occupies `[z[g], z[g + 1])`. */
export function brickAtlasSetOffsets(resolutions: readonly (readonly [number, number, number])[]): number[] {
  const z = [0];
  for (const r of resolutions) z.push((z[z.length - 1] as number) + brickDims(r)[2]);
  return z;
}

export interface BrickAtlasSet {
  /** The grids' own atlases (each as `buildBrickAtlas` made it; `data` / `indirection` of the set are their merge). */
  grids: BrickAtlas[];
  /** The merged atlas texture: x/y the largest of the grids', z the sum, in texels (`ATLAS_CELL` per brick). */
  dims: [number, number, number];
  data: Float32Array;
  /** The stacked indirection texture: x/y the largest cell grid, z the sum (`brickAtlasSetOffsets`). Entries hold GLOBAL atlas brick coordinates. */
  indDims: [number, number, number];
  indirection: Uint32Array;
  /** First indirection z layer of each grid (`brickAtlasSetOffsets`, without the total). */
  zOffsets: number[];
  occupied: number;
}

/**
 * Several dense grids in ONE atlas texture and ONE indirection texture. Each grid is packed by `buildBrickAtlas`; the atlases are stacked along z (a brick's coordinates become global), the
 * indirection layers likewise (`zOffsets[g]` = the first layer of grid g). Densities are exactly each grid's own atlas lookup (`atlasSetDensityAtIndex`).
 */
export function buildBrickAtlasSet(grids: readonly { resolution: readonly [number, number, number]; data: ArrayLike<number> }[]): BrickAtlasSet {
  const parts = grids.map((g) => buildBrickAtlas(g.resolution, g.data));
  const dims: [number, number, number] = [Math.max(...parts.map((a) => a.dims[0])), Math.max(...parts.map((a) => a.dims[1])), parts.reduce((s, a) => s + a.dims[2], 0)];
  const zOffsets = brickAtlasSetOffsets(grids.map((g) => g.resolution)).slice(0, -1);
  const indDims: [number, number, number] = [Math.max(...parts.map((a) => a.cells[0])), Math.max(...parts.map((a) => a.cells[1])), parts.reduce((s, a) => s + a.cells[2], 0)];
  if (dims[2] / ATLAS_CELL > 1023 || dims[0] / ATLAS_CELL > 1023 || dims[1] / ATLAS_CELL > 1023) throw new RangeError(`buildBrickAtlasSet: the stacked atlas (${dims.join(' x ')} texels) does not fit the 10-bit atlas coordinates`);
  const data = new Float32Array(dims[0] * dims[1] * dims[2]);
  const indirection = new Uint32Array(indDims[0] * indDims[1] * indDims[2]).fill(ATLAS_EMPTY);
  let bzBase = 0; // atlas bricks (z) before this grid
  let occupied = 0;
  parts.forEach((a, g) => {
    for (let k = 0; k < a.dims[2]; k++) for (let j = 0; j < a.dims[1]; j++) {
      const src = a.dims[0] * (j + a.dims[1] * k);
      data.set(a.data.subarray(src, src + a.dims[0]), dims[0] * (j + dims[1] * (k + bzBase * ATLAS_CELL)));
    }
    for (let ck = 0; ck < a.cells[2]; ck++) for (let cj = 0; cj < a.cells[1]; cj++) for (let ci = 0; ci < a.cells[0]; ci++) {
      const v = a.indirection[ci + a.cells[0] * (cj + a.cells[1] * ck)] as number;
      if (v === ATLAS_EMPTY) continue;
      const bz = ((v >>> 20) & 1023) + bzBase;
      indirection[ci + indDims[0] * (cj + indDims[1] * (ck + (zOffsets[g] as number)))] = ((v & 0xfffff) | (bz << 20)) >>> 0;
    }
    bzBase += a.bricks[2];
    occupied += a.occupied;
  });
  return { grids: parts, dims, data, indDims, indirection, zOffsets, occupied };
}

/** The twin of the multi-grid atlas `ptVolDensity` in the index space of grid `g`: `atlasDensityAtIndex` read through the stacked indirection and the merged atlas. */
export function atlasSetDensityAtIndex(set: BrickAtlasSet, g: number, gx: number, gy: number, gz: number): number {
  const a = set.grids[g] as BrickAtlas;
  const fl = [Math.floor(gx), Math.floor(gy), Math.floor(gz)];
  const fr = [gx - (fl[0] as number), gy - (fl[1] as number), gz - (fl[2] as number)];
  const c = fl.map((f) => (f + 1) >> 3);
  if (c.some((v, ax) => v < 0 || v >= (a.cells[ax] as number))) return 0;
  const pk = set.indirection[(c[0] as number) + set.indDims[0] * ((c[1] as number) + set.indDims[1] * ((c[2] as number) + (set.zOffsets[g] as number)))] as number;
  if (pk === ATLAS_EMPTY) return 0;
  const org = [(pk & 1023) * ATLAS_CELL, ((pk >> 10) & 1023) * ATLAS_CELL, ((pk >>> 20) & 1023) * ATLAS_CELL];
  const loc = fl.map((f, ax) => f - ((c[ax] as number) * BRICK - 1));
  let acc = 0;
  for (let k = 0; k < 8; k++) {
    const di = k & 1, dj = (k >> 1) & 1, dk = (k >> 2) & 1;
    const v = set.data[(org[0] as number) + (loc[0] as number) + di + set.dims[0] * ((org[1] as number) + (loc[1] as number) + dj + set.dims[1] * ((org[2] as number) + (loc[2] as number) + dk))] as number;
    acc += v * (di ? (fr[0] as number) : 1 - (fr[0] as number)) * (dj ? (fr[1] as number) : 1 - (fr[1] as number)) * (dk ? (fr[2] as number) : 1 - (fr[2] as number));
  }
  return acc;
}

/** V6.2: entries of the medium stack of `mediumStack` (6 bits each in one u32). */
export const PT_MEDIUM_STACK_DEPTH = 4;
/** V6.2: the largest medium id a stack entry can hold. */
export const PT_MEDIUM_STACK_MAX_ID = 63;

/** Packs ids (outermost first) into a stack word; entries beyond the depth drop the OUTERMOST, zeros are skipped. */
export function ptMediumStackPack(ids: readonly number[]): number {
  let s = 0;
  for (const id of ids) s = ptMediumStackPush(s, id).stack;
  return s;
}

/** The current medium (top of the stack, 0 = vacuum). */
export function ptMediumStackTop(stack: number): number {
  return stack & 63;
}

/** Entering a boundary of medium `id`: pushes it (0 = nothing); `overflow` is true when the outermost entry fell off. Twin of `ptVolPush`. */
export function ptMediumStackPush(stack: number, id: number): { stack: number; overflow: boolean } {
  if (id === 0) return { stack, overflow: false };
  const overflow = ((stack >>> 18) & 63) !== 0;
  return { stack: (((stack << 6) & 0xffffff) | id) >>> 0, overflow };
}

/** Leaving a boundary of medium `id`: removes its most recent entry; an id not on the stack changes nothing. Twin of `ptVolPop`. */
export function ptMediumStackPop(stack: number, id: number): number {
  if (id === 0) return stack;
  for (let k = 0; k < PT_MEDIUM_STACK_DEPTH; k++) {
    if (((stack >>> (6 * k)) & 63) === id) {
      const low = stack & ((1 << (6 * k)) - 1);
      return ((((stack >>> (6 * (k + 1))) << (6 * k)) | low) >>> 0) & 0xffffff;
    }
  }
  return stack;
}

/** The stack entries, top first (for tests and logs). */
export function ptMediumStackIds(stack: number): number[] {
  const out: number[] = [];
  for (let k = 0; k < PT_MEDIUM_STACK_DEPTH; k++) { const id = (stack >>> (6 * k)) & 63; if (id) out.push(id); }
  return out;
}
