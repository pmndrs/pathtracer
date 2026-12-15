/**
 * The megakernel path tracer's WGSL (prefix `pt`), one thread per pixel, one sample per dispatch. The integrator is pbrt-v4's
 * `PathIntegrator` (Apache-2.0, THIRD_PARTY 1.3) in structure: emission at the hit, depth check, next-event estimation with
 * the power heuristic against BSDF sampling, BSDF sampling, Russian roulette; Mitsuba's `max_depth` is ours + 1.
 * See docs/internal/design/integrator.md for the semantics line by line and DIVERGES.md for where we leave pbrt.
 *
 * Bindings: bvh walk at group 0, scene copy at group 1 (two buffers), group 2 = `ptParams` (uniform, dynamic offset) and
 * `ptAccum` (read-write `array<vec4f>`, one f32 sum per pixel). Radiance is `PtRadiance` = vec4f (rgb + a reserved lane,
 * spec section 6: spectral-ready); the accumulator adds `(L.rgb, 1)`, so `accum.w` is the sample count.
 *
 * Specialised per pipeline (module constants): sampler, NEE on/off, environment sampling, sun visibility, VNDF and transport
 * of the BSDF. Per dispatch (uniform): image size, sample index, seed, maxDepth, rrStartDepth, camera.
 */
import { rtCheckWalkTripBudget } from '@pmndrs/raytracer';
import type { EnvSampler } from '@pmndrs/raytracer';
import type { PtMaterialOptions } from '../bsdf/adapter.ts';
import type { PtBsdfOptions } from '../bsdf/bsdf.ts';
import type { PtBlueNoiseOptions, PtBlueNoiseShift, PtSamplerKind } from './dimensions.ts';
import { PT_COUNTER, ptHookVertexExpr, ptHookWantsRadiance, type PtHooksOptions } from './outputs-wgsl.ts';
import { ptForcedNeeWgsl, ptMarchCount } from '../volume/forced-wgsl.ts';
import { PT_DENSITY_BINS, ptEquiangularWgsl } from '../volume/equiangular-wgsl.ts';
import { ptVolPhaseSampleWgsl, ptVolumeHasGrid, ptVolumeWgsl } from '../volume/volume-wgsl.ts';
import { PT_VOLUME_OUTPUT_VEC4, ptMediumStackPack, ptMediumsEmit, type PtVolumeOptions } from '../volume/volume.ts';
import { ptSpectralWgsl, resolveSpectralOptions, type PtSpectralOptions, type ResolvedSpectralOptions } from '../spectral/spectral-wgsl.ts';
import { PT_RESTIR_HIT_BINDING, PT_RESTIR_OCT_WGSL, PT_RESTIR_SHADE_BINDING, PT_RESTIR_UNPACK_WGSL, type PtRestirOptions } from '../restir/restir-wgsl.ts';

import { PT_RESTIR_GI_SHADE_BINDING, ptRestirGiShadeWgsl } from '../restir/restir-gi-wgsl.ts';

/** V1.7 scene-wide position error scale = 4 gamma(7) (same value as `RT_SCENE_ERR_SCALE` of the trace module), times the scene's bounding radius. */
/** (V1.7) `ptOffsetOriginScene` offsets a point that carries no per-hit error bound (a stored G-buffer position, a light-sample end point) by this scene-wide bound times the bounding sphere's radius (scene header word 13). */
const PT_SCENE_ERR_SCALE = Math.fround(4 * ((7 * 2 ** -24) / (1 - 7 * 2 ** -24))).toString();

export interface PtIntegratorOptions extends PtBsdfOptions {
  /** `'owen-sobol'` (reference), `'pcg'` (debug) or `'bluenoise'` (P4.1, real-time frames: the `blueNoise` option, default the package's `gf-vec2-64` via `loadBlueNoise`; both schedulers, the wavefront without refill / layers; `dimensions.ts`). */
  sampler?: PtSamplerKind;
  /** `sampler: 'bluenoise'`: how many leading pairs read the texture (default 6, at most 15). */
  blueNoisePairs?: number;
  /** `sampler: 'bluenoise'`: the per-frame shift (`'owen'` default, `'kronecker'`; P4.1 A/B, `docs/internal/design/realtime.md`). */
  blueNoiseShift?: PtBlueNoiseShift;
  /**
   * Per-frame guide outputs for a temporal denoiser / upscaler (P4.1, real-time mode; both schedulers, the wavefront without refill / layers, where the planes live in the accumulator's tail; docs/internal/design/realtime.md): the kernel writes ONE sample per pixel per
   * dispatch (no accumulation: `accumulate` defaults to false with it) plus 7 planes in `ptFrame`: diffuse and specular radiance demodulated, world normal + viewZ, motion
   * + roughness, the demodulation factors, the emission that bypasses them (`frameEmission`). Default false: no frame code at all (the kernel text is unchanged).
   */
  frame?: boolean;
  /**
   * With `frame` (P4.5a, docs/internal/design/realtime.md section 3): which light bypasses the demodulated planes into plane 6 (`emission`, added back AFTER the filter): radiance the primary
   * BSDF does not modulate, noise-free at the primary hit, which dividing by the albedo factor (floored at 1e-3 for an emitter) turns into a huge value the filter would spread.
   *  - `'none'`: off, plane 6 is zero and emission is demodulated like everything else (the P4.1 behaviour; the A/B baseline).
   *  - `'primary'`: emission of an emitter hit by the primary ray, and the environment / sun seen by a primary ray that missed.
   *  - `'mirror'` (default): also what a chain of perfect-mirror bounces (smooth conductors) from the primary hit reaches (an emitter or the sky seen in a mirror, throughput included).
   */
  frameEmission?: 'none' | 'primary' | 'mirror';
  /**
   * With `frame`, `volumes` and a `frameEmission` other than 'none' (V7.4, docs/internal/design/volumes-plan.md): the camera ray's own single scattering (the forced / equiangular / march estimate of the camera segment and a
   * first-vertex collision's NEE, i.e. the orders 0-1 light of the medium) goes to the emission plane (plane 6, noise-free of the demodulation, added back AFTER the filter) instead of the demodulated diffuse plane. A chain can then
   * accumulate it over time without a spatial filter and run SVGF on the multiple scattering only.
   * Default (V760): ON when `frame` and `volumes` are on, and the emission plane exists; without `frame` / `volumes` the kernel text is unchanged. An explicit `false` keeps the old
   * scatter-point guides, which make SVGF unusable on fog (relMSE 6.6 against 0.007 split on vol-cornell-fog): only for A/B runs. Megakernel only: the wavefront ignores the flag (its frame + media path is the old one).
   */
  frameMedia?: boolean;
  /**
   * R3 (real-time termination policy, V455): end a path when the largest component of its throughput (times the refraction scale, the same quantity Russian roulette tests) falls below this value,
   * after the scattering sample and before the roulette test. A BIASED depth cap on top of `maxDepth` (the energy of the cut paths is lost: the image reads dark where many dim bounces matter);
   * default 0 = off, and the kernel text is then byte-identical. Not with `volumes` (the medium vertex has its own roulette). Both schedulers.
   */
  throughputCutoff?: number;
  /** `false`: the accumulator is overwritten with this dispatch's sample instead of summed (a frame, not a progressive pass). Default true, or false with `frame`. */
  accumulate?: boolean;
  /** Next-event estimation + MIS. Default true. False = BSDF sampling only (debug; delta suns contribute nothing). */
  nee?: boolean;
  /**
   * `'uniform'` (sphere; NEE with MIS), `'importance'` (an environment map sampled by its luminance; needs `envMap`, otherwise the
   * same as uniform) or `'none'` (pbrt's `allowIncompletePDF` for a uniform sky: BSDF sampling only for it). Default 'uniform'.
   */
  envSampling?: 'uniform' | 'importance' | 'compensated' | 'none';
  /**
   * The scene copy was built with `lightSelection: 'grid'` (R5, raytracer light-grid.ts): next-event estimation picks its light with `rtSampleLightAt(u, p)` (the cell of the shading point mixed with the global
   * table) and the MIS weight of a BSDF-sampled emitter uses `rtLightPmfAt(index, prevP)`, the pmf at the previous shading point. Needs the matching scene copy (`ptSceneOptions` sets it); not combined with `restir` or `volumes`
   * (their own passes pick lights from the global table). Default false: no grid code at all (the kernel text is unchanged).
   */
  lightGrid?: boolean;
  /** The scene has an equirect environment map: compile its lookup, pdf and sampling (kernel size +). Default false (constant radiance only). */
  envMap?: boolean;
  /**
   * With `envMap` and `envSampling: 'importance'`: how a direction is drawn from the map (P2.8a): `'cdf'` (default, binary searches over the CDFs),
   * `'alias2d'` (one alias table over the pixels) or `'aliasHier'` (alias over rows, then columns). The scene copy must be built with the same
   * `SceneCopyOptions.envSampler` (`setScene` throws on a mismatch; `ptSceneOptions` reads it from the scene). Same density and lookup, so MIS is unchanged.
   */
  envSampler?: EnvSampler;
  /**
   * The scene copy has textured emitters (`SceneCopyOptions.texturedEmitters`, P1.4c6, V490-V494): next-event estimation reads their radiance from the emission texture at the
   * sampled point, and a BSDF-sampled hit on one takes the same sampling density for its MIS weight. Needs `textures`, NEE and no ReSTIR. Default false: the kernel text is
   * unchanged (a copy with textured emitters then throws in `setScene`). The bench adapter sets it from the scene copy.
   */
  texturedEmitters?: boolean;
  /**
   * The scene copy has point or spot lights (`SceneCopy.punctual`, `SCENE_FLAG.punctual`): compile them into the light sampler (delta lights, NEE only, no MIS).
   * Default false (kernel text unchanged). `ptSceneOptions` sets it; `setScene` throws when the kernel and the scene copy disagree. Not combined with ReSTIR.
   */
  punctual?: boolean;
  /** A sun with an angular radius is visible to camera and specular paths (default false: the references' sun is a delta light and invisible). */
  sunVisible?: boolean;
  /**
   * The scene has material textures (P1.4c; set by `PtMegakernel.create` from `textures`): the kernel fetches them in the material
   * decode and tracks a ray cone. Default false: no texture code at all (the kernel text is unchanged).
   */
  textures?: boolean;
  /**
   * Level of detail of texture lookups: `0` (default) always the base level, the reference setting (pbrt `bilinear` and Mitsuba `bilinear`
   * do not use mips); `'cone'` ray cones (Akenine-Moller et al. 2021): the width starts at the pixel angle, grows with distance, a
   * specular bounce keeps its spread, a non-delta bounce adds `PT_CONE_DIFFUSE_SPREAD` radians. The starting spread is the pixel angle times
   * `PtLimits.textureConeScale` (default 1; pbrt-v4 uses max(1/8, 1/sqrt(spp)): with many samples per pixel the pixel box already
   * averages the texture, so a full-pixel filter on top blurs it twice).
   */
  textureLod?: 'cone' | 0;
  /**
   * Texture footprint refinements of the ray cone (tex-lod, issue #52, V885-V889; need `textures` and `textureLod: 'cone'`; default off: every default kernel keeps its text).
   * `curvature`: a SPECULAR REFLECTION widens the cone by the mean curvature of the surface it left (`2 H w` radians, `H` from the hit triangle's vertex normals,
   * positive when convex, signed: a concave mirror narrows the cone, the total spread stays >= 0), so a ball's reflection of a texture is filtered by the spread of its image.
   * `aniso`: an elliptical footprint instead of the isotropic one (minor axis `w` across the ray, major axis `w / |cos|` along it, through the triangle's uv map):
   * `'grad'` hands the two axes to `textureSampleGrad` (hardware anisotropy: build the scene copy with `uploadSceneCopy({ textureAnisotropy })` >= 2, else the hardware
   * filters isotropically on the longer axis), `'taps'` averages up to `anisoMax` (default 8) trilinear taps along the major axis at the level of the minor one
   * (no sampler setting needed). The megakernel and the wavefront; ReSTIR refuses both.
   */
  textureFilter?: { curvature?: boolean; aniso?: 'grad' | 'taps'; anisoMax?: number };
  /**
   * The scene has `alphaMode` MASK materials (P1.4c5; set by the adapter from the scene copy; needs `textures`): a hit whose base colour alpha
   * times `opacity` is below `alphaCutoff` is passed through without costing a bounce (a hard cutoff, as pbrt's `alpha` texture and Mitsuba's `mask`
   * BSDF), and shadow rays pass through such hits too (`ptVisibleMasked`). Default false: no mask code at all (the kernel text is unchanged).
   */
  alphaMask?: boolean;
  /**
   * The scene has `alphaMode` BLEND materials with opacity below 1 (S12; set by the adapter / `ptSceneOptions`; implies `alphaMask`): a hit is KEPT with probability
   * `opacity` (base colour alpha x opacity with textures) and passed through otherwise, without costing a bounce, exactly like a MASK cutout but stochastic (pbrt's `alpha`
   * and Mitsuba's `mask`). Unbiased for straight-through transparency (camera, bounce and shadow rays: L = a L_card + (1 - a) L_behind); the random numbers are hashed from
   * the pixel, sample, depth and skip ordinal (shadow rays: from the ray itself). Default false: no blend code, every other kernel's text is unchanged.
   */
  alphaBlend?: boolean;
  /**
   * Which rays honour the cutout of an alpha MASK hit (R2; only with `alphaMask`). `'exact'` (default): all of them, the reference behaviour.
   * The other three are BIASED speed settings, never for reference renders: a masked-out texel is treated as solid for the named ray class,
   * so those rays stop at the leaf card instead of passing through its holes.
   *  - `'opaqueShadow'`: shadow rays (next-event visibility) are plain any-hit walks (`rtVisible`, no closest-hit loop, no texture fetch). Foliage
   *    shadows become the shadows of the whole card (darker, too much shadow); camera and bounce rays are exact.
   *  - `'opaqueIndirect'`: extension rays after the first scattering vertex (depth >= 1: bounce, mirror and glass chains) stop at a cutout card.
   *    Camera rays (depth 0) and shadow rays stay exact (holes are still seen, shadows still pass through them).
   *  - `'opaqueSecondary'`: both.
   * Without `alphaMask` the setting has no effect and the kernel text is unchanged; `'exact'` keeps every kernel byte-identical.
   */
  alphaPolicy?: PtAlphaPolicy;
  /**
   * Which footprint decides a cutout (P5.4b; only with `alphaMask`, `textureLod: 'cone'` and a policy that tests cutouts on indirect rays). `'cone'`: every hit decides with its ray-cone
   * footprint (a blurred alpha, mostly more opaque at a coarse mip). `'primary'`: only the camera ray (and the cone it carries across skipped cutouts) does; a hit at depth >= 1 decides at
   * level 0 like every shadow ray (`ptVisibleMasked`), so the strategies of next-event estimation (light sampling's shadow ray, the BSDF ray's own cutout test) and ReSTIR's light
   * sampling see the SAME cutouts. With `'cone'` the two strategies disagree under a footprint and NEE + MIS is a blend of both: ReSTIR DI, which uses light sampling alone, then reads
   * +3.5% against it on `tex-mask` (the sky share: +6.9%, sun alone 0%). Base colour and other textures keep the cone footprint either way. Default: `'primary'` with `restir`,
   * `'cone'` otherwise (every non-ReSTIR kernel text is unchanged). The wavefront refuses `'primary'` with alpha MASK (its intersect kernel decides cutouts).
   */
  cutoutLod?: 'cone' | 'primary';
  /**
   * Shadow-ray handling of alpha MASK cutouts (R2b; only with `alphaMask`). `'policy'` (default): as `alphaPolicy` says (exact closest-hit loop, or solid any-hit),
   * the kernel text is unchanged. The others replace the shadow side of the policy (the indirect side still follows `alphaPolicy`) and are about recovering
   * the light the solid walk loses at (almost) its cost; see DIVERGES V144-V148 and TASKS R2b for the A/B.
   *  - `'roulette'`: UNBIASED. The solid any-hit walk runs first; when it says blocked, with probability `alphaRoulette` (q) the exact closest-hit loop runs and a
   *    visible result counts 1/q. Solid blockers are a superset of the exact ones, so the estimator is exact in the mean; the cost is noise.
   *  - `'coverage'`: BIASED, one closest-hit walk, no texture fetch, no loop: the first hit's material transmits `1 - alphaCoverage[material]` (a solid material
   *    has coverage 1). A ray through several cards sees only the first one's transmittance (too bright behind a second card).
   *  - `'stochastic'`: closest-hit loop without texture fetches: at every hit the ray is blocked with probability `alphaCoverage[material]`, else it steps over the card
   *    (stochastic opacity with the mean coverage in place of the texel). Unbiased for holes independent between cards.
   *  - `'firstK'`: BIASED dark: the first `alphaFirstK` cutout hits are tested exactly (closest hit + texture), the rest of the ray is a solid any-hit walk.
   *  - `'transmit'`: BIASED by a constant, at about the solid walk's cost: the adapter puts every cutout card in an instance with mask `alphaMixedMask`. A shadow ray is an
   *    any-hit walk over everything else (blocked: 0), then one over the cards only: blocked by cards alone counts `alphaTransmit` (beta, default 0.5 = 1 - the mean coverage)
   *    instead of 0. Right on average when beta is the share of card-blocked rays that the exact test would pass (calibrate it: the mean image is linear in beta),
   *    blind to which texel was hit, so the hole pattern of a card's shadow becomes a uniform partial shadow.
   *  - `'classified'`: EXACT (to the classification's conservatism): the scene was split by the adapter into `alphaMixedMask` instances (cards whose triangles
   *    straddle the cutoff) and everything else (solid, the fully opaque triangles of cards included). The shadow ray is a solid any-hit over the second set,
   *    then the exact loop over the first only.
   */
  alphaShadow?: PtAlphaShadow;
  /** `alphaShadow: 'roulette'`: probability q that a solid-blocked shadow ray is re-tested exactly (default 0.25). */
  alphaRoulette?: number;
  /** `alphaShadow: 'firstK'`: number of cutout hits tested exactly (default 1). */
  alphaFirstK?: number;
  /** `alphaShadow: 'coverage' | 'stochastic'`: per-material fraction of the card that is solid (1 for a non-cutout material), indexed by material id (bench: `alphaCoverageOf`). */
  alphaCoverage?: readonly number[];
  /** `alphaShadow: 'transmit'`: visibility of a shadow ray blocked only by cutout cards (default 0.5). */
  alphaTransmit?: number;
  /** `alphaShadow: 'classified'`: the bvh instance mask bit of the mixed cards (default 0x04); all other instances are solid. */
  alphaMixedMask?: number;
  /**
   * OpenPBR mode (P2.21, P2.22, P2.30): the scene has `openpbr` materials. Selects the OpenPBR material adapter (`ptBsdfFromOpenPbr`) and compiles
   * only the lobes `features` names: stochastic metal/dielectric mix, thin-walled dielectric, layered dielectric-over-diffuse
   * (`layered.layering` albedo | stochastic) and the absorbing interior medium (path state: Beer's law over the distance to the exit
   * hit; inside/outside from the hit side, no nesting). Default null: the legacy adapter and the unchanged kernel text.
   */
  materials?: PtMaterialOptions | null;
  /**
   * L3 path hooks (R10, spec section 8): user WGSL `ptOnVertex(v: PtPathVertex) -> u32` and `ptTerminate(v: PtPathVertex) -> vec3f`, called by both
   * schedulers at every scattering vertex after emission and next-event estimation (`outputs-wgsl.ts`; `docs/internal/design/integrator.md`). A hook that returns
   * `PT_HOOK_TERMINATE` ends the path and adds `throughput * ptTerminate(v)`. Default null: no hook code at all (the kernel text is unchanged).
   */
  hooks?: PtHooksOptions | null;
  /** Per-pixel debug counters (R4): depth, rays, termination reason, in one storage buffer (`readCounters`). Never in a timed run. Default false: the kernel text is unchanged. */
  counters?: boolean;
  /**
   * P1.13a (issue #50): the walk's step budget (`walkTripBudget` of the raytracer module). A ray whose walk runs to it ends as a miss (the path ends) instead of hanging the dispatch,
   * and the trip is counted in a 16-byte log the host reads after the frame (`readTripLog()`: megakernel binding `PT_TRIP_BINDING`, wavefront the tail of its counter buffer).
   * Suggested: `RT_WALK_TRIP_BUDGET` (65536). Default null: no guard, every kernel byte-identical.
   */
  walkTripBudget?: number | null;
  /**
   * R4, with `counters`: also count the BVH walk's work per pixel (`PT_COUNTER.nodeVisits` = steps, `triangleTests`; heatmaps `counter_node_visits`, `counter_triangle_tests`).
   * Compiles bvh's counted walk in (`RtModuleOptions.walkCounts`; the kernel grows by the counted copies of the walks and every ray is walked twice), so a counted run is never a timing.
   * Default false: `counters` alone leaves the walk untouched.
   */
  countWalk?: boolean;
  /** First non-specular albedo + normal and the primary viewZ, accumulated like radiance in the tail of the accumulation buffer (`readAovs`). Default false: the kernel text is unchanged. */
  aovs?: boolean;
  /**
   * Non-finite policy (P2.16, outside reference mode; docs/internal/design/firefly-policy.md). `'keep'` (default): a NaN or infinite sample contribution is added as it is,
   * today's behaviour and the reference setting; one such value poisons its pixel's whole sum. `'zero'`: every contribution added to the radiance (emission, sky, next-event light,
   * terminate hook, ReSTIR GI term) is tested by exponent bits (`rtIsFinite3`: Metal's fast-math may fold a float NaN test) and DROPPED as a whole when any lane is non-finite; the
   * path continues, so a non-finite throughput still zeroes every later contribution of that path. Counted in `ptCounters` (low 16 bits of word `PT_COUNTER.policy`) with `counters`.
   * Both schedulers; refused with `volumes` (the medium sites are not covered). Default `'keep'`: every kernel text is unchanged.
   */
  nonFinite?: 'keep' | 'zero';
  /**
   * Firefly clamp (P2.16, BIASED: it removes light, never for reference renders). `'none'` (default): the kernel text is unchanged. `'all'`: every contribution is limited to
   * `sampleClampMax` in luminance (Rec. 709) by scaling its RGB, so hue is kept. `'indirect'`: the same for contributions that went through at least one scattering vertex
   * (emission or sky seen at depth >= 1, next-event light at vertex >= 1); the first-vertex direct light and the emitters / sky seen directly are never clamped (the common
   * real-time choice). Per contribution (beta times the light sample), not per path. A clamp does not repair a NaN: pair it with `nonFinite: 'zero'`. Both schedulers; the
   * counted clamps are the high 16 bits of word `PT_COUNTER.policy`. Refused with `volumes`, `spectral` (the lanes are wavelengths), and with `frame` + `'all'` (the demodulated
   * planes would no longer sum to the beauty).
   */
  sampleClamp?: 'none' | 'all' | 'indirect';
  /** `sampleClamp`: the luminance limit of one contribution, scene-referred (default 10, the clamp three-gpu-pathtracer ships for indirect light). Must be positive and finite. */
  sampleClampMax?: number;
  /**
   * Where the primary hit comes from (P3.6). `'trace'` (default): a camera ray, traced; no V-buffer code at all (the kernel text is unchanged). `'vbuffer'`: the engine
   * rasterised a visibility buffer (`vbuffer.ts`: instance + triangle + material + barycentrics per pixel) and the kernel resolves the primary hit from it; the engine owns
   * the sub-pixel jitter (`setVbufferJitter`), the camera-ray sampler pair is not consumed, bounces trace as usual. Needs `layout.positions`; the wavefront scheduler needs
   * `refill: false`.
   */
  primary?: PtPrimary;
  /**
   * Who places the camera ray inside the pixel. `'sampler'` (default): the sampler's pair 0, a different point per pixel and sample (the kernel text is unchanged).
   * `'engine'`: one offset for the whole image per encode, set with `PtMegakernel.setCameraJitter(x, y)` (pixels, [-0.5, 0.5], 0 = centre; it rides in the w lanes of
   * `origin` / `right`, as the V-buffer's does), so the real-time chain can own the jitter (a fixed centre, or a per-frame sequence a temporal upscaler knows) and the
   * 1-spp guides do not flip between foreground and background at an edge every frame. Megakernel only; pair 0 is then not consumed. Implied by `primary: 'vbuffer'`.
   */
  cameraJitter?: 'sampler' | 'engine';
  /**
   * R1, ray-class material LOD (a real-time setting, BIASED: never for reference renders). `'full'` (default): every vertex evaluates the full
   * material and the kernel text is unchanged. `'secondary'`: vertices at depth >= `materialLodDepth` (the hits of indirect rays) evaluate a reduced
   * material (`ptBsdfReduced`, adapter.ts): the layered lobe / coat becomes a stochastic GGX-or-Lambert choice with the same directional albedo, a coated
   * metal a plain conductor with the stack's reflectance, anisotropy its mean alpha, and fuzz and thin film are skipped; texture footprints
   * are widened by `PT_LOD_TEX_BIAS` when `textureLod` is `'cone'`. Needs OpenPBR mode (`materials`) to change a BSDF (without it only the texture bias applies).
   * The megakernel branches at run time (all lobes stay compiled for depth < N); the wavefront compiles a second, smaller shade kernel for depth >= N.
   */
  materialLod?: 'full' | 'secondary';
  /** First scattering depth that uses the reduced material (`materialLod: 'secondary'`). Default 1 (the hits of indirect rays); 0 reduces every vertex (debug / furnace checks). */
  materialLodDepth?: number;
  /**
   * ReSTIR DI at the first scattering vertex (P4, real-time mode; both schedulers, the wavefront without refill / layers; restir/restir-wgsl.ts). Setting it compiles the shade side here (read the final
   * reservoir, regenerate the light sample, one shadow ray; no MIS weight on emission after that vertex) and makes `PtMegakernel` run the G-buffer / candidate /
   * temporal / spatial passes before every sample dispatch. Default null: no ReSTIR code at all (the kernel text is unchanged). Needs `nee`, no hooks; textures and OpenPBR materials work, except anisotropy, fuzz, thin film and
   * stochastic layering (`ptRestirUnsupported` says which).
   */
  restir?: PtRestirOptions | null;
  /**
   * Participating media (P5, both schedulers; docs/internal/design/volumes.md): homogeneous and dense-grid media bounded by closed meshes, delta tracking for free flight,
   * Henyey-Greenstein scattering with next-event estimation and MIS, transmittance on shadow rays, medium-boundary ("interface") surfaces that rays pass through.
   * Default null: no volume code at all (the kernel text is unchanged). Combines with `restir` only for homogeneous media on the megakernel (V5.4, `ptRestirVolumeUnsupported`); cannot be combined with `primary: 'vbuffer'`, `alphaMask`, hooks or the
   * `materials.features.medium` absorber (`materials` may be set for other lobes).
   */
  volumes?: PtVolumeOptions | null;
  /**
   * Spectral transport (P5, `docs/internal/design/spectral.md`): paths carry three wavelengths (hero sampling) in the lanes of the vec3 throughput; every RGB reflectance,
   * conductor eta / k, transmission / coat / sheen colour is uplifted to its sigmoid-polynomial spectrum (Jakob and Hanika 2019, as pbrt-v4), emission and the
   * environment / sun to the same times D65, and the sample is converted to linear Rec.709 by the CIE 1931 matching functions. Opt-in (default off: the kernel text is
   * unchanged). Needs the table texture (`PtMegakernelOptions.spectralTable`, group 2 binding `PT_SPEC_BINDING`); both schedulers; no hooks / frame / AOVs / ReSTIR.
   * `true` = `{ res: 64, dispersion: true }`; with dispersion a dielectric with `RtMaterial.dispersion > 0` follows a Cauchy law and keeps only the hero wavelength.
   */
  spectral?: boolean | PtSpectralOptions;
  /**
   * Light tree selection (P2.35): NEE picks the area light by walking the scene copy's light tree at the shading point (`rtSampleLightTree`) and the MIS weight of a BSDF-sampled
   * emitter hit re-walks it (`rtLightPmfTree`). The scene copy must be built with `lightSelection: 'tree'` (`setScene` checks), and a kernel with this option cannot read a scene copy without
   * the tree. Both schedulers; refused with `restir` and `volumes` (their own light picks use the alias table). Default false: the kernel text is unchanged.
   */
  lightTree?: boolean;
  /**
   * Secondary-vertex RIS (P4.2f): next-event estimation at every scattering vertex (not the camera hit when `restir` owns it) draws `candidates` (1..16) light samples from the scene's light
   * selection (alias, guide, grid or tree: whatever `rtSampleLight*` the kernel uses) and keeps ONE by resampled importance sampling with the unshadowed target `phat = luminance(Le f |cos|)`;
   * one shadow ray. The pick's contribution weight is `W = (1 / phat(y)) (1 / M) sum phat_i / p_i`, with `p_i` = light pmf x solid-angle pdf. MIS with BSDF sampling keeps its closed form
   * weights built from the SINGLE-candidate density `p(y)` (`ptMis(p(y), pdf_bsdf)` on the NEE side, `ptMis(prevPdf, pmf x solidAnglePdf)` on the emitter-hit side): the two weights sum to 1 for every
   * `y`, and the RIS estimate has expectation `int g(y) dy` for any bounded `g` supported where `phat > 0`, so the estimator is unbiased whatever the RIS density is; only the variance depends on how
   * close `p(y)` is to it. No reuse across pixels or frames (per-vertex RIS only). Candidate 0 uses the same sampler dimensions as plain NEE (`candidates: 1` is NEE up to rounding), the others
   * and the pick coin use virtual vertex indices (`PT_RIS_VERTEX_BASE`). Needs `nee`; refused with volumes, spectral, hooks of frame / ReSTIR GI and the weighted alpha shadows (they replace the visibility factor);
   * with `restir` it covers the vertices after the first. Default 0 (off): the kernel text is unchanged.
   */
  secondaryRis?: number;
  /**
   * Guide-table light pick (P2.35): `rtSampleLight` reads the scene copy's CDF + guide table instead of the alias table (light-guide.ts). The scene copy must be built with
   * `lightSampler: 'guide'` (`setScene` checks); same probabilities and pmf, so every consumer (NEE, MIS, ReSTIR, volumes) is unchanged. Not part of the resolved options (it only
   * changes the scene module). Both schedulers. Default false: kernel text unchanged.
   */
  lightGuide?: boolean;
  /**
   * P5, MaterialX approach (b): per-material WGSL generated from MaterialX graphs (`materialx/wgsl.ts`, `mtlxProgramsWgsl`). `wgsl` is the generated text (`ptMtlxApply`, and
   * `ptMtlxNormal` when `normal`); the kernel calls `ptMtlxApply` after the texture lookups of the hit and `ptMtlxNormal` for the shading normal. Needs `textures` (uv,
   * position, tangent, texture lookups). Default null: no MaterialX code, the kernel text is unchanged. Alpha cut-outs and shadow rays do not see a generated opacity.
   */
  materialx?: { wgsl: string; normal?: boolean } | null;
  /** @internal Set by the wavefront builder on its secondary shade kernel: every vertex it shades is reduced (no run-time branch). */
  lodKernel?: 'secondary';
}

export type PtPrimary = 'trace' | 'vbuffer';

/**
 * tex-lod: the spread a delta bounce adds to the ray cone with `textureFilter.curvature` (WGSL expression; `flags` = the sample's flags, `coneW`, `hit` in scope): a
 * reflection off a surface of mean curvature H (rtSurfaceCurvature, positive convex) widens the cone by 2 H w (twin: coneCurvatureSpread in scene/texture.ts);
 * a transmission keeps its spread (no refraction model).
 */
export function ptConeCurvatureAdd(flags: string): string {
  return `select(2.0 * rtSurfaceCurvature(hit) * coneW, 0.0, (${flags} & PT_FLAG_TRANSMISSION) != 0u)`;
}

/** R1: factor on the texture footprint (`fp`) of a reduced vertex with `textureLod: 'cone'`: 2 = one mip level coarser. */
export const PT_LOD_TEX_BIAS = '2.0';

/**
 * R1: the lines `ptPath` (megakernel) and `ptwfShadePath` (wavefront) share to reduce a vertex. `expr` is the run-time condition (`true` in the wavefront's
 * secondary kernel). Every field is '' when `o.lod` is 'off', so the default kernel text does not change.
 */
export function ptLodSnippets(o: ResolvedIntegratorOptions, indent: string): { decl: string; texBias: string; bsdf: (mixU: string, shadingNormal: string, hasMats: boolean) => string | null; and: string; fuzzW: string } {
  if (o.lod === 'off') return { decl: '', texBias: '', bsdf: () => null, and: '', fuzzW: 'mat.sheenWeight' };
  const always = o.lod === 'always';
  const mats = !!o.materials;
  return {
    decl: `${indent}let lod = ${always ? 'true' : 'depth >= PT_LOD_DEPTH'};\n`,
    texBias: o.textures ? ' * select(1.0, PT_LOD_TEX_BIAS, lod)' : '',
    bsdf: (mixU, shadingNormal, hasMats) => {
      if (!(mats && hasMats)) return null;
      const reduced = `ptBsdfReduced(mat, ${mixU}, abs(dot(${shadingNormal}, -ray.direction)))`;
      return always ? `${indent}let bp = ${reduced};\n` : `${indent}var bp: PtBsdfParams;\n${indent}if (lod) {\n${indent}    bp = ${reduced};\n${indent}} else {\n${indent}    bp = ptBsdfFromMaterial(mat, ${mixU});\n${indent}}\n`;
    },
    and: ' && !lod',
    fuzzW: 'select(mat.sheenWeight, 0.0, lod)',
  };
}

export type PtAlphaPolicy = 'exact' | 'opaqueShadow' | 'opaqueIndirect' | 'opaqueSecondary';
export type PtAlphaShadow = 'policy' | 'roulette' | 'coverage' | 'stochastic' | 'firstK' | 'transmit' | 'classified';
/** Resolved shadow mode of alpha cutouts: `exact` (closest-hit loop), `solid` (any-hit walk), or one of the R2b modes. */
export type PtAlphaShadowMode = 'exact' | 'solid' | Exclude<PtAlphaShadow, 'policy'>;

export interface ResolvedIntegratorOptions {
  sampler: PtSamplerKind;
  blueNoise: PtBlueNoiseOptions;
  frame: boolean;
  /** `frame`'s plane 6: `'none'` without `frame` (see `PtIntegratorOptions.frameEmission`). */
  frameEmission: 'none' | 'primary' | 'mirror';
  /** `PtIntegratorOptions.frameMedia` (false unless frame + volumes + a frameEmission plane). */
  frameMedia: boolean;
  /** `PtIntegratorOptions.throughputCutoff` (0 = off). */
  throughputCutoff: number;
  accumulate: boolean;
  nee: boolean;
  envSampling: 'uniform' | 'importance' | 'compensated' | 'none';
  envMap: boolean;
  envSampler: EnvSampler;
  texturedEmitters: boolean;
  punctual: boolean;
  lightGrid: boolean;
  sunVisible: boolean;
  textures: boolean;
  textureLod: 'cone' | 0;
  /** tex-lod (V885-V889): the curvature spread and / or the elliptical footprint of the cone, or null (only with `textures` and `textureLod: 'cone'`). */
  texFilter: { curvature: boolean; aniso: 'grad' | 'taps' | 0; anisoMax: number } | null;
  alphaMask: boolean;
  /** Stochastic pass-through of BLEND hits (S12); implies `alphaMask`. */
  alphaBlend: boolean;
  /** Always 'exact' without `alphaMask`. */
  alphaPolicy: PtAlphaPolicy;
  /** `'primary'` only when it changes the kernel (alpha MASK, `textureLod: 'cone'`, cutouts tested on indirect rays); 'cone' otherwise. */
  cutoutLod: 'cone' | 'primary';
  /** Shadow handling of cutouts (R2b). Always 'exact' without `alphaMask`. */
  alphaShadow: PtAlphaShadowMode;
  alphaRoulette: number;
  alphaFirstK: number;
  alphaCoverage: readonly number[];
  alphaMixedMask: number;
  alphaTransmit: number;
  materials: PtMaterialOptions | null;
  hooks: PtHooksOptions | null;
  counters: boolean;
  /** P1.13a: the walk's step budget, null = off. */
  walkTripBudget: number | null;
  countWalk: boolean;
  aovs: boolean;
  /** P2.16 non-finite policy. */
  nonFinite: 'keep' | 'zero';
  /** P2.16 firefly clamp ('none' = no clamp code). */
  sampleClamp: 'none' | 'all' | 'indirect';
  sampleClampMax: number;
  primary: PtPrimary;
  cameraJitter: 'sampler' | 'engine';
  /** R1: `'off'` (full material everywhere: no code changes), `'branch'` (megakernel and wavefront primary kernel: `depth >= lodDepth` at run time), `'always'` (wavefront secondary shade kernel). */
  lod: 'off' | 'branch' | 'always';
  lodDepth: number;
  /** ReSTIR DI at the first vertex (`PtIntegratorOptions.restir`). */
  restir: boolean;
  /** ReSTIR with `sharedHit` and trace-mode primaries: the shade kernel resolves its primary hit from the V-buffer texel the G-buffer pass wrote (P4.2c). */
  restirShared: boolean;
  /** P5 participating media (`PtIntegratorOptions.volumes`). */
  volumes: PtVolumeOptions | null;
  /** Spectral transport (P5), or null. */
  spectral: ResolvedSpectralOptions | null;
  /** ReSTIR GI on top of DI (`PtRestirOptions.gi`, P5): the shade ends the path at the first non-delta vertex and adds the final GI reservoir's contribution. */
  restirGi: boolean;
  /** Light tree selection (`PtIntegratorOptions.lightTree`, P2.35). */
  lightTree: boolean;
  /** Secondary-vertex RIS candidates (`PtIntegratorOptions.secondaryRis`, P4.2f); 0 = off. */
  secondaryRis: number;
  /** MaterialX codegen (`PtIntegratorOptions.materialx`) is compiled in. */
  mtlx: boolean;
  /** ... and some material has a generated normal map. */
  mtlxNormal: boolean;
}

/**
 * V5.4: ReSTIR DI runs on surfaces behind HOMOGENEOUS media (megakernel only). The passes stay medium-unaware except that the G-buffer pass skips medium-boundary
 * ("interface") surfaces as the shade's camera ray does; the target is unshadowed and ignores transmittance (positive wherever the integrand is), and the shade's
 * final shadow ray goes through `ptVolTr`. Why a combination is refused, or null.
 */
export function ptRestirVolumeUnsupported(r: PtRestirOptions, v: PtVolumeOptions): string | null {
  if (r.gi) return 'ReSTIR GI is not supported with volumes (its reconnection would need the transmittance of the shifted segment)';
  if (r.sharedHit) return 'restir.sharedHit is not supported with volumes (the shared primary hit skips the medium-boundary crossings the free flight needs)';
  if (r.initialVisibility ?? (r.bias ?? 'unbiased') === 'biased') return 'restir.initialVisibility is not supported with volumes (its binary shadow ray would treat medium boundaries as occluders); set initialVisibility: false';
  if (v.mediumStack) return 'volumes.mediumStack is not supported with ReSTIR yet';
  if (v.outputs) return 'volumes.outputs is not supported with ReSTIR yet';
  if (v.guiding === 'vspg') return "volumes.guiding 'vspg' is not supported with ReSTIR yet";
  const i = v.media.findIndex((m) => m.grid || m.height || ptMediumsEmit([m]));
  if (i >= 0) return `medium ${i} is not homogeneous (grid, height or emissive media are not supported with ReSTIR: V5.4 covers homogeneous media only)`;
  return null;
}

export function resolveIntegratorOptions(o: PtIntegratorOptions = {}): ResolvedIntegratorOptions {
  const alphaBlend = o.alphaBlend ?? false;
  const alphaMask = (o.alphaMask ?? false) || alphaBlend; // S12: no `textures` needed (a constant opacity is cut out too)
  const alphaPolicy: PtAlphaPolicy = alphaMask ? o.alphaPolicy ?? 'exact' : 'exact';
  const override = o.alphaShadow ?? 'policy';
  const alphaShadow: PtAlphaShadowMode = !alphaMask ? 'exact' : override !== 'policy' ? override : alphaPolicy === 'exact' || alphaPolicy === 'opaqueIndirect' ? 'exact' : 'solid';
  const alphaRoulette = o.alphaRoulette ?? 0.25;
  if (alphaShadow === 'roulette' && !(alphaRoulette > 0 && alphaRoulette <= 1)) throw new RangeError(`integrator.alphaRoulette must be in (0, 1], got ${alphaRoulette}`);
  const alphaFirstK = Math.floor(o.alphaFirstK ?? 1);
  if (alphaShadow === 'firstK' && !(alphaFirstK >= 1 && alphaFirstK <= 32)) throw new RangeError(`integrator.alphaFirstK must be in 1..32, got ${alphaFirstK}`);
  const alphaCoverage = o.alphaCoverage ?? [];
  if ((alphaShadow === 'coverage' || alphaShadow === 'stochastic') && alphaCoverage.length === 0) throw new RangeError(`integrator.alphaShadow '${alphaShadow}' needs alphaCoverage (one fraction per material)`);
  if (o.volumes) {
    const rsVol = o.restir ? ptRestirVolumeUnsupported(o.restir, o.volumes) : null;
    if (rsVol) throw new Error(`integrator.volumes with integrator.restir: ${rsVol}`);
    const clash = (o.primary ?? 'trace') === 'vbuffer' ? "primary 'vbuffer'" : alphaMask ? 'alphaMask' : o.hooks ? 'hooks' : o.materials?.features.medium ? 'the Beer-law absorber (materials.features.medium)' : o.counters ? 'counters' : '';
    if (clash) throw new Error(`integrator.volumes cannot be combined with ${clash} yet`);
    if (o.frame && o.volumes.outputs) throw new Error('integrator.frame cannot be combined with integrator.volumes.outputs (V5.1c: both write the accumulator tail; the megakernel frame planes and the guide / order outputs are separate products)');
    if (o.frameMedia && !o.frame) throw new Error('integrator.frameMedia needs integrator.frame');
    if (o.frameMedia && o.frameEmission === 'none') throw new Error("integrator.frameMedia needs the emission plane (integrator.frameEmission other than 'none')");
    if (o.aovs && o.volumes.outputs) throw new Error('integrator.aovs cannot be combined with integrator.volumes.outputs yet (both live in the accumulator tail)');
    const marchN = ptMarchCount(o.volumes ?? undefined);
    if ((o.volumes.forcedNee || o.volumes.equiangular || marchN > 1) && o.nee === false) throw new Error('integrator.volumes.forcedNee / equiangular needs integrator.nee');
    if (o.volumes.forcedGrid && !(o.volumes.forcedNee || o.volumes.equiangular || marchN > 1)) throw new Error('integrator.volumes.forcedGrid needs forcedNee, equiangular or marchSamples (it extends their forced estimate to grid media, V4.4)');
    if (o.volumes.gridProposal === 'density') {
      if (!o.volumes.forcedGrid || !o.volumes.equiangular) throw new Error("integrator.volumes.gridProposal 'density' needs forcedGrid and equiangular (it replaces the equiangular half of the forced estimate on grid segments, V740)");
      if (marchN > 1) throw new Error("integrator.volumes.gridProposal 'density' cannot be combined with marchSamples > 1");
      const bins = o.volumes.gridProposalBins ?? PT_DENSITY_BINS;
      if (!Number.isInteger(bins) || bins < 2 || bins > 32) throw new RangeError(`integrator.volumes.gridProposalBins must be an integer in [2, 32], got ${bins}`);
    }
    if (o.volumes.guiding === 'vspg') {
      if (o.volumes.outputs) throw new Error("integrator.volumes.guiding 'vspg' cannot be combined with integrator.volumes.outputs (both live in the accumulator tail)");
      if (o.aovs) throw new Error("integrator.volumes.guiding 'vspg' cannot be combined with integrator.aovs (both live in the accumulator tail)");
      if (o.accumulate === false) throw new Error("integrator.volumes.guiding 'vspg' needs accumulate (the guide is a sum over samples)");
      if (o.volumes.media.some((m) => m.height) || (o.volumes.majorant === 'brick' && o.volumes.media.some((m) => m.grid))) throw new Error("integrator.volumes.guiding 'vspg' covers homogeneous and plain-loop grid media only (a height medium or majorant 'brick' has no single-majorant free flight to guide; V4.3 refuses it instead of silently running unguided)");
    }
    if (o.volumes.adaptive && !o.volumes.outputs) throw new Error('integrator.volumes.adaptive needs integrator.volumes.outputs (the done flag lives in its accumulator tail)');
    if (o.volumes.tiles && !o.volumes.adaptive) throw new Error('integrator.volumes.tiles needs integrator.volumes.adaptive (the per-pixel sample counts decode the tile-retired image)');
    if (o.volumes.tileSplit) {
      const ts = o.volumes.tileSplit;
      if (!o.volumes.tiles) throw new Error('integrator.volumes.tileSplit needs integrator.volumes.tiles');
      if (ts.mode !== 'slices' && ts.mode !== 'lanes') throw new Error(`integrator.volumes.tileSplit.mode must be 'slices' or 'lanes', got ${String(ts.mode)}`);
      if (![2, 4, 8].includes(ts.max)) throw new RangeError(`integrator.volumes.tileSplit.max must be 2, 4 or 8, got ${ts.max}`);
      if (o.walkTripBudget != null) throw new Error('integrator.volumes.tileSplit cannot be combined with walkTripBudget');
    }
    if (o.volumes.outputs && o.accumulate === false) throw new Error('integrator.volumes.outputs needs accumulate (the outputs are sums over samples)');
  }
  const nonFinite = o.nonFinite ?? 'keep';
  const sampleClamp = o.sampleClamp ?? 'none';
  const sampleClampMax = o.sampleClampMax ?? 10;
  if (nonFinite !== 'keep' && nonFinite !== 'zero') throw new RangeError(`integrator.nonFinite must be 'keep' or 'zero', got ${String(nonFinite)}`);
  if (sampleClamp !== 'none' && sampleClamp !== 'all' && sampleClamp !== 'indirect') throw new RangeError(`integrator.sampleClamp must be 'none', 'all' or 'indirect', got ${String(sampleClamp)}`);
  if (sampleClamp !== 'none' && !(sampleClampMax > 0 && Number.isFinite(sampleClampMax))) throw new RangeError(`integrator.sampleClampMax must be positive and finite, got ${sampleClampMax}`);
  if ((nonFinite === 'zero' || sampleClamp !== 'none') && o.volumes) throw new Error('integrator.nonFinite / sampleClamp cannot be combined with integrator.volumes yet (the medium radiance sites are not covered)');
  if (sampleClamp !== 'none' && o.spectral) throw new Error('integrator.sampleClamp cannot be combined with integrator.spectral (the lanes are wavelengths, not RGB: a luminance clamp has no meaning there)');
  if (sampleClamp === 'all' && o.frame) throw new Error("integrator.sampleClamp 'all' cannot be combined with integrator.frame (the demodulated planes would no longer sum to the beauty); use 'indirect'");
  const tfIn = o.textureFilter;
  if (tfIn?.aniso !== undefined && tfIn.aniso !== 'grad' && tfIn.aniso !== 'taps') throw new RangeError(`integrator.textureFilter.aniso must be 'grad' or 'taps', got ${String(tfIn.aniso)}`);
  if (tfIn?.anisoMax !== undefined && !(tfIn.anisoMax >= 1 && tfIn.anisoMax <= 32)) throw new RangeError(`integrator.textureFilter.anisoMax must be in [1, 32], got ${tfIn.anisoMax}`);
  const texFilter = tfIn && (tfIn.curvature || tfIn.aniso) && o.textures ? { curvature: !!tfIn.curvature, aniso: tfIn.aniso ?? (0 as const), anisoMax: Math.floor(tfIn.anisoMax ?? 8) } : null;
  if (texFilter && o.textureLod !== 'cone') throw new Error("integrator.textureFilter needs textureLod: 'cone' (the footprint is the ray cone's)");
  const cutoutWanted = o.cutoutLod ?? (o.restir ? 'primary' : 'cone');
  const cutoutLod: 'cone' | 'primary' = cutoutWanted === 'primary' && alphaMask && o.textureLod === 'cone' && (alphaPolicy === 'exact' || alphaPolicy === 'opaqueShadow') ? 'primary' : 'cone';
  if (cutoutLod === 'primary' && o.materialx) throw new Error("integrator.cutoutLod 'primary' does not combine with materialx (a graph may change the opacity; the level-0 cutout test reads the plain material): set cutoutLod: 'cone'");
  const alphaMixedMask = o.alphaMixedMask ?? 0x04;
  const alphaTransmit = o.alphaTransmit ?? 0.5;
  if (o.throughputCutoff !== undefined && !(o.throughputCutoff >= 0 && o.throughputCutoff < 1)) throw new RangeError(`integrator.throughputCutoff must be in [0, 1), got ${o.throughputCutoff}`);
  if (o.throughputCutoff && o.volumes) throw new Error('integrator.throughputCutoff cannot be combined with volumes (R3: the medium vertex has its own roulette)');
  if (alphaShadow === 'transmit' && !(alphaTransmit >= 0 && alphaTransmit <= 1)) throw new RangeError(`integrator.alphaTransmit must be in [0, 1], got ${alphaTransmit}`);
  if (o.lightGrid && o.restir) throw new Error("integrator.lightGrid does not combine with restir (the ReSTIR passes pick and re-evaluate lights from the global table; lightSelection 'grid' is refused there)");
  if (o.lightGrid && o.volumes) throw new Error('integrator.lightGrid does not combine with volumes (medium scatter vertices sample lights from the global table, so the BSDF-hit MIS pmf would not match)');
  if (o.lightGrid && o.lightTree) throw new Error('integrator.lightGrid and integrator.lightTree are exclusive (each has its own scene copy section; one lightSelection)');
  if (o.lightTree && o.restir) throw new Error('integrator.lightTree does not combine with restir (the reservoir candidates are picked from the alias table; leave lightSelection on the alias strategies there)');
  if (o.lightTree && o.volumes) throw new Error('integrator.lightTree does not combine with volumes (the scattering vertices pick lights from the alias table, so the surface MIS weights would not match)');
  if (o.envSampling === 'compensated' && o.restir) throw new Error("integrator.envSampling 'compensated' does not combine with restir (the reservoir candidates have no BSDF-sampled partner to cover the sky the compensated pdf leaves at zero)");
  if (o.envSampling === 'compensated' && o.envSampler && o.envSampler !== 'cdf') throw new Error("integrator.envSampling 'compensated' needs envSampler 'cdf' (the compensated table is built on the CDF layout)");
  if (o.lightGuide && (o.lightGrid || o.lightTree)) throw new Error('integrator.lightGuide does not combine with lightGrid or lightTree (each has its own scene copy section and its own pick; one light selection)');
  const secondaryRis = o.secondaryRis ?? 0;
  if (!Number.isInteger(secondaryRis) || secondaryRis < 0 || secondaryRis > PT_RIS_MAX) throw new RangeError(`integrator.secondaryRis must be an integer in [0, ${PT_RIS_MAX}], got ${o.secondaryRis}`);
  if (secondaryRis > 0) {
    if (o.nee === false) throw new Error('integrator.secondaryRis needs integrator.nee');
    if (o.volumes) throw new Error('integrator.secondaryRis does not combine with volumes (the scattering vertices have their own light pick and transmittance)');
    if (o.spectral) throw new Error('integrator.secondaryRis does not combine with spectral (the target is an RGB luminance)');
    if (o.hooks || o.frame || o.aovs) throw new Error('integrator.secondaryRis does not combine with hooks, frame or aovs yet');
    if (o.restir?.gi) throw new Error('integrator.secondaryRis does not combine with ReSTIR GI (it ends the path at the first non-delta vertex)');
    if (alphaShadow !== 'exact' && alphaShadow !== 'solid') throw new Error(`integrator.secondaryRis does not combine with alphaShadow '${alphaShadow}' (a weighted shadow replaces the visibility factor); use 'exact' or 'solid'`);
  }
  const spectral = resolveSpectralOptions(o.spectral);
  if (o.materials?.weightBlend === 'stochastic') {
    // V610: the ReSTIR target / G-buffer would need the vertex's pick, and the reduced adapter (materialLod 'secondary') keeps the 0.5 thresholds
    if (o.restir) throw new Error("materials.weightBlend 'stochastic' does not combine with integrator.restir yet (the reservoir target would have to use the same coat / transmission pick as the shade)");
    if ((o.materialLod ?? 'full') === 'secondary') throw new Error("materials.weightBlend 'stochastic' does not combine with integrator.materialLod 'secondary' yet (the reduced adapter keeps the 0.5 thresholds)");
  }
  if (spectral && (o.hooks || o.frame || o.aovs || o.restir)) throw new Error('integrator.spectral does not combine with hooks, frame, aovs or restir (their RGB planes / callbacks are not wavelength aware)');
  if (spectral && o.volumes) throw new Error('integrator.spectral does not combine with volumes yet (media sigma_a / sigma_s are RGB and the delta-tracking lanes are not wavelength aware)');
  return { sampler: o.sampler ?? 'owen-sobol', blueNoise: { ...(o.blueNoisePairs !== undefined ? { pairs: o.blueNoisePairs } : {}), ...(o.blueNoiseShift ? { shift: o.blueNoiseShift } : {}) }, frame: o.frame ?? false, frameEmission: o.frame ? (o.frameEmission ?? 'mirror') : 'none', frameMedia: !!(o.frame && o.volumes && (o.frameMedia ?? (o.frameEmission ?? 'mirror') !== 'none')), throughputCutoff: o.throughputCutoff ?? 0, accumulate: o.accumulate ?? !(o.frame ?? false), nee: o.nee ?? true, envSampling: o.envSampling ?? 'uniform', envMap: o.envMap ?? false, envSampler: o.envSampler ?? 'cdf', texturedEmitters: !!o.texturedEmitters && (o.textures ?? false), punctual: o.punctual ?? false, lightGrid: o.lightGrid ?? false, lightTree: o.lightTree ?? false, secondaryRis, sunVisible: o.sunVisible ?? false, textures: o.textures ?? false, textureLod: o.textureLod ?? 0, texFilter, alphaMask, alphaBlend, alphaPolicy, cutoutLod, alphaShadow, alphaRoulette, alphaFirstK, alphaCoverage, alphaMixedMask, alphaTransmit, materials: o.materials ?? null, hooks: o.hooks ?? null, counters: o.counters ?? false, walkTripBudget: o.walkTripBudget == null ? null : rtCheckWalkTripBudget(o.walkTripBudget), countWalk: !!(o.counters && o.countWalk), aovs: o.aovs ?? false, nonFinite, sampleClamp, sampleClampMax, primary: o.primary ?? 'trace', cameraJitter: o.cameraJitter ?? 'sampler', lod: (o.materialLod ?? 'full') === 'secondary' ? (o.lodKernel === 'secondary' ? 'always' : 'branch') : 'off', lodDepth: Math.max(0, Math.floor(o.materialLodDepth ?? 1)), restir: !!o.restir, restirShared: !!(o.restir && o.restir.sharedHit && (o.primary ?? 'trace') === 'trace'), restirGi: !!(o.restir && o.restir.gi), volumes: o.volumes ?? null, spectral, mtlx: !!o.materialx && (o.textures ?? false), mtlxNormal: !!o.materialx?.normal && (o.textures ?? false) };
}

/** Shadow rays of this kernel honour cutouts (`ptVisibleMasked`); false: plain any-hit `rtVisible`. Only meaningful with `alphaMask`. */
export const ptMaskShadow = (o: ResolvedIntegratorOptions): boolean => o.alphaMask && o.alphaShadow === 'exact';
/** Shadow rays use the R2b weighted visibility `ptShadowWeight` (a weight in [0, 1/q], not a bool). */
export const ptShadowWeighted = (o: ResolvedIntegratorOptions): boolean => o.alphaMask && o.alphaShadow !== 'exact' && o.alphaShadow !== 'solid';
/** The shadow kernel / path needs the scene copy (material and texture fetches) for its alpha handling. */
export const ptShadowNeedsScene = (o: ResolvedIntegratorOptions): boolean => ptMaskShadow(o) || (ptShadowWeighted(o) && o.alphaShadow !== 'coverage' && o.alphaShadow !== 'stochastic' && o.alphaShadow !== 'transmit');
/** Extension rays after the first scattering vertex honour cutouts. Camera rays always do. */
/** @deprecated alias: `separateDepth` lives in `PtVolumeOptions` (V1.3). */
export type PtVolumesOptions = PtVolumeOptions;

export const ptMaskIndirect = (o: ResolvedIntegratorOptions): boolean => o.alphaMask && (o.alphaPolicy === 'exact' || o.alphaPolicy === 'opaqueShadow');

/** Bytes of one `ptParams` record (5 vec4 + 1 vec4u pair). */
/** Most candidates of `integrator.secondaryRis` (P4.2f). */
export const PT_RIS_MAX = 16;
/** Virtual vertex index of candidate `c` at vertex `v` of `integrator.secondaryRis`: `PT_RIS_VERTEX_BASE + v * PT_RIS_STRIDE + c` (above the forced-march range 2^24; `ptVertexPair` stays in u32). Candidate 0 uses the vertex's own pairs. */
export const PT_RIS_VERTEX_BASE = 67108864;
export const PT_RIS_STRIDE = 32;

/**
 * Secondary-vertex RIS (P4.2f): the candidate loop of `ptSampleLd` in place of its single pick. Leaves `li`, `e`, `f` (the chosen sample; f includes |cos|), `bPmf` (its light pmf)
 * and `risW` (`sum_i (phat_i / p_i) / (M phat_y)`, the contribution weight of the pick) in scope; returns 0 when no candidate has a positive target.
 * Candidate 0 draws the vertex's own dimensions (M = 1 reproduces plain NEE); candidate c >= 1 the pairs of the virtual vertex `PT_RIS_VERTEX_BASE + vertex * PT_RIS_STRIDE + c`.
 * The replacement coin of candidate c is the `.y` of that virtual vertex's SELECT pair (the `.y` of a real vertex's is its BSDF lobe pick and is never reused).
 */
export function ptRisSelectWgsl(o: ResolvedIntegratorOptions, evalFn: string, none = 'vec3f(0.0)'): string {
  const m = o.secondaryRis;
  const select = o.lightGrid ? 'rtSampleLightAt(selectU, p)' : o.lightTree ? 'rtSampleLightTree(selectU, p)' : 'rtSampleLight(selectU)';
  return `    var bIndex = RT_NONE;
    var bPmf = 0.0;
    var bU = vec2f(0.0);
    var bPhat = 0.0;
    var wsum = 0.0;
    for (var c = 0u; c < ${m}u; c++) {
        let cv = ${PT_RIS_VERTEX_BASE}u + vertex * ${PT_RIS_STRIDE}u + c;
        var selectU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)).x;
        var pointU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_LIGHT_POINT));
        if (c > 0u) {
            selectU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(cv, PT_SLOT_SELECT_COMPONENT)).x;
            pointU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(cv, PT_SLOT_LIGHT_POINT));
        }
        let pick = ${select};
        if (pick.index == RT_NONE || !(pick.pmf > 0.0)) {
            continue;
        }
        if (!PT_ENV_SAMPLING && pick.index == rtSceneTable[2].z) {
            continue;
        }
        let cli = rtSampleLightLi(pick.index, p, pointU);
        if (!cli.valid || !(cli.pdf > 0.0)) {
            continue;
        }
        let cwl = ptToLocal(frame, cli.wi);
        let cf = ${evalFn}(bp, wo, cwl).f * abs(cwl.z);
        let phat = dot(cli.radiance * cf, vec3f(0.2126, 0.7152, 0.0722));
        if (!(phat > 0.0)) {
            continue;
        }
        let cw = phat / (pick.pmf * cli.pdf);
        wsum += cw;
        if (ptSample2D(pixelSeed, sampleIndex, ptVertexPair(cv, PT_SLOT_SELECT_COMPONENT)).y * wsum < cw) {
            bIndex = pick.index;
            bPmf = pick.pmf;
            bU = pointU;
            bPhat = phat;
        }
    }
    if (bIndex == RT_NONE || !(wsum > 0.0)) {
        return ${none};
    }
    let li = rtSampleLightLi(bIndex, p, bU);
    let wiLocal = ptToLocal(frame, li.wi);
    let e = ${evalFn}(bp, wo, wiLocal);
    let f = e.f * abs(wiLocal.z);
    let risW = wsum / (${m}.0 * bPhat);
`;
}

export const PT_PARAMS_BYTES = 96;
export const PT_WORKGROUP = [8, 8] as const;

export const PT_PARAMS_WGSL = /* wgsl */ `
struct PtParams {
    dims: vec4u,
    limits: vec4u,
    origin: vec4f,
    right: vec4f,
    up: vec4f,
    forward: vec4f,
}
`;

/**
 * The pieces of the integrator the wavefront scheduler (`../wavefront/`) shares with the megakernel, so both compile the same text:
 * constants, ray-origin offset, MIS weight and the escaped-ray (environment / sun) term. Moving them here left the megakernel's text byte-identical.
 */

export function ptCommonHeadWgsl(o: ResolvedIntegratorOptions): string {
  const tex = o.textures;
  const mask = o.alphaMask;
  return /* wgsl */ `const PT_FAR: f32 = 1.0e30;
const PT_NEE: bool = ${o.nee};
const PT_ENV_SAMPLING: bool = ${o.envSampling !== 'none'};
const PT_SUN_VISIBLE: bool = ${o.sunVisible};
const PT_ORIGIN: f32 = 0.03125;
const PT_SCENE_ERR_SCALE: f32 = ${PT_SCENE_ERR_SCALE};
const PT_FLOAT_SCALE: f32 = 0.0000152587890625;
const PT_INT_SCALE: f32 = 256.0;
${mask ? `const PT_MASK_SKIPS: u32 = 64u;
` : ''}${o.alphaBlend ? `${PT_BLEND_RAND_WGSL}
` : ''}${tex ? `const PT_TEX_CONE: bool = ${o.textureLod === 'cone'};
const PT_CONE_DIFFUSE_SPREAD: f32 = 0.5;
` : ''}${o.lod !== 'off' ? `const PT_LOD_DEPTH: u32 = ${o.lodDepth}u;
${tex ? `const PT_LOD_TEX_BIAS: f32 = ${PT_LOD_TEX_BIAS};
` : ''}` : ''}
// \`err\` is the surface position's absolute error bound (RtSurface.positionError, pbrt-v4 OffsetRayOrigin: d = |n| . err along the side normal), applied before the ulp step.
fn ptOffsetOriginErr(p0: vec3f, n: vec3f, err: vec3f) -> vec3f {
    let p = p0 + dot(abs(n), err) * n;
    let ofs = vec3i(PT_INT_SCALE * n);
    let pi = bitcast<vec3f>(bitcast<vec3i>(p) + select(ofs, -ofs, p < vec3f(0.0)));
    return select(pi, p + PT_FLOAT_SCALE * n, abs(p) < vec3f(PT_ORIGIN));
}

fn ptOffsetOrigin(p: vec3f, n: vec3f) -> vec3f {
    return ptOffsetOriginErr(p, n, vec3f(0.0));
}

fn ptOffsetOriginScene(p: vec3f, n: vec3f) -> vec3f {
    return ptOffsetOriginErr(p, n, vec3f(PT_SCENE_ERR_SCALE * bitcast<f32>(rtSceneTable[3].y)));
}

fn ptSideNormal(n: vec3f, w: vec3f) -> vec3f {
    return select(-n, n, dot(n, w) > 0.0);
}`;
}

/** Hash for the stochastic pass-through of BLEND hits (pcg4d, Jarzynski and Olano 2020), uniform in [0, 1). `ptBlendRand` is the path form (pixel, sample, seed, key), `ptBlendRay` the shadow-ray form. */
export const PT_BLEND_RAND_WGSL = /* wgsl */ `fn ptBlendHash(a: u32, b: u32, c: u32, d: u32) -> f32 {
    var v = vec4u(a, b, c, d) * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> vec4u(16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return f32(v.x >> 8u) * 5.9604644775390625e-8;
}

fn ptBlendRand(px: vec2u, sampleIndex: u32, seed: u32, key: u32) -> f32 {
    return ptBlendHash(px.x, px.y, sampleIndex ^ (seed * 0x9e3779b9u), key);
}

fn ptBlendRay(ray: RtRay) -> f32 {
    let o = bitcast<vec3u>(ray.origin);
    let d = bitcast<vec3u>(ray.direction);
    return ptBlendHash(o.x ^ (o.y * 0x9e3779b1u), o.z ^ (d.x * 0x85ebca6bu), d.y ^ (d.z * 0xc2b2ae35u), 0x51ed270bu);
}`;

export const PT_MIS_WGSL = /* wgsl */ `fn ptMis(pThis: f32, pOther: f32) -> f32 {
    if (!(pThis > 0.0)) {
        return 0.0;
    }
    let r = min(pOther / pThis, 1.0e18);
    return 1.0 / (1.0 + r * r);
}

fn ptMax3(v: vec3f) -> f32 {
    return max(v.x, max(v.y, v.z));
}`;

export const PT_ESCAPED_WGSL = /* wgsl */ `fn ptEscaped(dir: vec3f, direct: bool, prevPdf: f32) -> vec3f {
    var le = vec3f(0.0);
    if (rtHasEnvironment()) {
        let e = rtEnvironment();
        var w = 1.0;
        if (!direct && PT_NEE && PT_ENV_SAMPLING) {
            w = ptMis(prevPdf, e.pmf * rtEnvironmentPdf(e, dir));
        }
        le += rtEnvironmentLe(e, dir) * w;
    }
    if (rtHasSun()) {
        let s = rtSun();
        if (rtSunContains(s, dir) && (PT_SUN_VISIBLE || !direct)) {
            var w = 1.0;
            if (!direct && PT_NEE) {
                w = ptMis(prevPdf, s.pmf / s.solidAngle);
            }
            le += rtSunRadiance(s) * w;
        }
    }
    return le;
}`;

/**
 * Shadow-ray visibility through cutouts (alpha MASK, and BLEND with `alphaBlend`): closest-hit loop that steps over masked-out texels. Shared by the megakernel and the wavefront shadow kernel.
 * With textures the base colour alpha is read (level 0); without, the material's constant opacity decides. A BLEND hit is passed with probability 1 - opacity (`ptBlendRay`).
 */
export function ptVisibleMaskedWgsl(o: { textures: boolean; alphaBlend: boolean; alphaCounters?: boolean }): string {
  const maskedOut = !o.alphaBlend
    ? o.textures
      ? `fn ptMaskedOut(hit: RtHit, ray: RtRay) -> bool {
    let m = rtMaterial(hit.material);
    if (m.alphaMode != RT_ALPHA_MASK) {
        return false;
    }
    let s = rtSurface(hit, ray, RT_SURF_UV);
    let a = rtApplyMaterialTextures(m, s.uv, 0.0);
    return a.opacity < a.alphaCutoff;
}

`
      : `fn ptMaskedOut(hit: RtHit, ray: RtRay) -> bool {
    let m = rtMaterial(hit.material);
    return m.alphaMode == RT_ALPHA_MASK && m.opacity < m.alphaCutoff;
}

`
    : `fn ptMaskedOut(hit: RtHit, ray: RtRay) -> bool {
    let m = rtMaterial(hit.material);
    if (m.alphaMode != RT_ALPHA_MASK && m.alphaMode != RT_ALPHA_BLEND) {
        return false;
    }
${o.textures ? `    let s = rtSurface(hit, ray, RT_SURF_UV);
    let a = rtApplyMaterialTextures(m, s.uv, 0.0);
` : `    let a = m;
`}    if (m.alphaMode == RT_ALPHA_BLEND) {
        return ptBlendRay(ray) >= a.opacity;
    }
    return a.opacity < a.alphaCutoff;
}

`;
  return maskedOut + (o.alphaCounters ? PT_VISIBLE_LOOP_WGSL.replace("        let p = ptOffsetOrigin(", "        ptAlphaShadowN += 1u;\n        let p = ptOffsetOrigin(") : PT_VISIBLE_LOOP_WGSL);
}

const PT_VISIBLE_LOOP_WGSL = /* wgsl */ `fn ptVisibleMasked(ray0: RtRay, mask: u32) -> bool {
    var ray = ray0;
    for (var i = 0u; i < PT_MASK_SKIPS; i++) {
        let hit = rtClosest(ray, mask);
        if (hit.t < 0.0) {
            return true;
        }
        if (!ptMaskedOut(hit, ray)) {
            return false;
        }
        let p = ptOffsetOrigin(ray.origin + ray.direction * hit.t, ptSideNormal(hit.normal, ray.direction));
        ray = RtRay(p, 0.0, ray.direction, ray.tMax - length(p - ray.origin));
        if (ray.tMax <= 0.0) {
            return true;
        }
    }
    return false;
}

`;

const f32Lit = (v: number): string => (Number.isInteger(v) ? `${v}.0` : String(Math.fround(v)));

/**
 * R3 `throughputCutoff` (V455): the biased throughput threshold termination, placed before the roulette test of a scattering vertex. Empty text when off, so every other kernel stays byte-identical.
 * `body` (already indented) ends the path: `break` in the megakernel loop, the output + `return` in the wavefront shade kernel.
 */
export function ptCutoffWgsl(cutoff: number, indent: string, body: string): string {
  if (!(cutoff > 0)) return '';
  return `${indent}if (ptMax3(beta * etaScale) < ${f32Lit(cutoff)}) {\n${body}\n${indent}}\n`;
}
const hex32 = (v: number): string => `0x${(v >>> 0).toString(16)}u`;

/**
 * R2b: weighted shadow-ray visibility for cutouts, `ptShadowWeight(ray, h) -> f32` (0 blocked, 1 visible, 1/q for a roulette survivor; the caller multiplies the
 * light contribution by it). `h` seeds the per-ray random number (`ptAlphaRand`). Shared by the megakernel's NEE and the wavefront shadow kernel; '' unless
 * `ptShadowWeighted(o)`, so every other kernel is unchanged. Needs `PT_VISIBLE_MASKED_WGSL` for the modes that test the texture (`ptShadowNeedsScene`).
 */
export function ptShadowWeightWgsl(o: ResolvedIntegratorOptions): string {
  if (!ptShadowWeighted(o)) return '';
  const rand = `// per-ray uniform number in [0, 1) (pcg3d, Jarzynski and Olano 2020)
fn ptAlphaRand(a: u32, b: u32, c: u32) -> f32 {
    var v = vec3u(a, b, c) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z;
    return f32(v.x >> 8u) * 5.9604644775390625e-8;
}

`;
  const advance = `${o.counters ? '        ptAlphaShadowN += 1u;\n' : ''}        let p = ptOffsetOrigin(ray.origin + ray.direction * hit.t, ptSideNormal(hit.normal, ray.direction));
        ray = RtRay(p, 0.0, ray.direction, ray.tMax - length(p - ray.origin));
        if (ray.tMax <= 0.0) {
            return 1.0;
        }
`;
  const n = o.alphaCoverage.length;
  const coverageTable = (): string => `var<private> PT_ALPHA_COVERAGE: array<f32, ${n}> = array<f32, ${n}>(${o.alphaCoverage.map((c) => f32Lit(Math.min(1, Math.max(0, c)))).join(', ')});
fn ptAlphaCoverage(material: u32) -> f32 {
    return select(1.0, PT_ALPHA_COVERAGE[min(material, ${n - 1}u)], material < ${n}u);
}

`;
  switch (o.alphaShadow) {
    case 'roulette':
      return `${rand}const PT_ALPHA_Q: f32 = ${f32Lit(o.alphaRoulette)};
fn ptShadowWeight(ray: RtRay, h: vec3u) -> f32 {
    if (rtVisible(ray, RT_MASK_ALL)) {
        return 1.0;
    }
    if (ptAlphaRand(h.x, h.y, h.z) >= PT_ALPHA_Q) {
        return 0.0;
    }
    return select(0.0, 1.0 / PT_ALPHA_Q, ptVisibleMasked(ray, RT_MASK_ALL));
}

`;
    case 'coverage':
      return `${coverageTable()}fn ptShadowWeight(ray: RtRay, h: vec3u) -> f32 {
    let hit = rtClosest(ray, RT_MASK_ALL);
    if (hit.t < 0.0) {
        return 1.0;
    }
    return 1.0 - ptAlphaCoverage(hit.material);
}

`;
    case 'stochastic':
      return `${rand}${coverageTable()}fn ptShadowWeight(ray0: RtRay, h: vec3u) -> f32 {
    var ray = ray0;
    for (var i = 0u; i < PT_MASK_SKIPS; i++) {
        let hit = rtClosest(ray, RT_MASK_ALL);
        if (hit.t < 0.0) {
            return 1.0;
        }
        let c = ptAlphaCoverage(hit.material);
        if (c >= 1.0 || ptAlphaRand(h.x, h.y, h.z + i) < c) {
            return 0.0;
        }
${advance}    }
    return 0.0;
}

`;
    case 'firstK':
      return `const PT_ALPHA_K: u32 = ${o.alphaFirstK}u;
fn ptShadowWeight(ray0: RtRay, h: vec3u) -> f32 {
    var ray = ray0;
    for (var i = 0u; i < PT_ALPHA_K; i++) {
        let hit = rtClosest(ray, RT_MASK_ALL);
        if (hit.t < 0.0) {
            return 1.0;
        }
        if (!ptMaskedOut(hit, ray)) {
            return 0.0;
        }
${advance}    }
    return select(0.0, 1.0, rtVisible(ray, RT_MASK_ALL));
}

`;
    case 'transmit':
      return `const PT_ALPHA_CARDS: u32 = ${hex32(o.alphaMixedMask)};
const PT_ALPHA_BETA: f32 = ${f32Lit(o.alphaTransmit)};
fn ptShadowWeight(ray: RtRay, h: vec3u) -> f32 {
    if (!rtVisible(ray, RT_MASK_ALL & ~PT_ALPHA_CARDS)) {
        return 0.0;
    }
    return select(1.0, PT_ALPHA_BETA, !rtVisible(ray, PT_ALPHA_CARDS));
}

`;
    case 'classified':
      return `const PT_ALPHA_MIXED: u32 = ${hex32(o.alphaMixedMask)};
fn ptShadowWeight(ray: RtRay, h: vec3u) -> f32 {
    if (!rtVisible(ray, RT_MASK_ALL & ~PT_ALPHA_MIXED)) {
        return 0.0;
    }
    return select(0.0, 1.0, ptVisibleMasked(ray, PT_ALPHA_MIXED));
}

`;
    default:
      return '';
  }
}

/** The integrator module text, to append after the raytracer module, the light sampling, the Owen-Sobol functions, the BSDF, its adapter and the sampler. */
export function ptIntegratorWgsl(options: PtIntegratorOptions = {}): string {
  const o = resolveIntegratorOptions(options);
  const spec = o.spectral;
  const tex = o.textures;
  const mask = o.alphaMask;
  const blend = o.alphaBlend;
  const maskShadow = ptMaskShadow(o);
  const maskIndirect = ptMaskIndirect(o);
  // P5.4b: a hit at depth >= 1 decides its cutout at level 0 (the shadow rays' test), the colour keeps the cone footprint
  const cutLvl0 = o.cutoutLod === 'primary';
  const shadowWeighted = ptShadowWeighted(o);
  const shadowWeightedScene = shadowWeighted && ptShadowNeedsScene(o);
  const shadingNormal = tex ? 'shadingN' : 'surf.shadingNormal';
  const mats = o.materials;
  const layered = !!mats?.features.layered;
  const stochastic = layered && (mats?.layered?.layering ?? 'albedo') === 'stochastic';
  const medium = !!mats?.features.medium;
  const vol = !!o.volumes;
  const volOut = vol && !!o.volumes!.outputs;
  const volAdaptive = volOut && !!o.volumes!.adaptive;
  const volTiles = volAdaptive && !!o.volumes!.tiles;
  const volSplit = volTiles ? o.volumes!.tileSplit : undefined;
  const sd = vol && !!o.volumes!.separateDepth;
  const equi = vol && !!o.volumes!.equiangular;
  const marchN = vol ? ptMarchCount(o.volumes ?? undefined) : 1;
  const forced = vol && (!!o.volumes!.forcedNee || equi || marchN > 1);
  const fgrid = forced && !!o.volumes!.forcedGrid && ptVolumeHasGrid(o.volumes); // V4.4: the forced estimate also on grid segments
  const vspg = vol && o.volumes!.guiding === 'vspg';
  const aniso = !!mats?.features.aniso;
  const fuzz = !!mats?.features.fuzz;
  const film = !!mats?.features.thinFilm;
  const dtr = !!mats?.features.diffTrans;
  const drr = !!mats?.features.diffRough;
  const evalFn = fuzz ? 'ptFuzzedEval' : layered ? 'ptEval' : 'ptBsdfEval';
  const sampleFn = fuzz ? 'ptFuzzedSample' : layered ? 'ptSample' : 'ptBsdfSample';
  const lodS = ptLodSnippets(o, '        ');
  const mixU = mats?.features.mix || (o.lod !== 'off' && mats) ? 'ptSample2D(pixelSeed, sampleIndex, ptVertexPair(depth, PT_SLOT_RR)).y' : '0.0';
  // V610: weightBlend 'stochastic' draws the vertex's coat / transmission picks from their own sampler pair (`ptWeightPair`) and hands them to the adapter and the film test.
  const wbOn = mats?.weightBlend === 'stochastic';
  const wbDecl = wbOn ? '        let wbU = ptSample2D(pixelSeed, sampleIndex, ptWeightPair(depth));\n' : '';
  const hooks = o.hooks;
  // The optional radiance callback (`ptOnRadiance`): call sites only when the hook text defines it, so every other kernel keeps its exact text.
  const onRadiance = ptHookWantsRadiance(o.hooks);
  // P2.16: with a non-finite policy or a clamp every contribution goes through `ptTame(value, vertex depth, pixel)` first (the kernel text is unchanged without one)
  const policy = o.nonFinite === 'zero' || o.sampleClamp !== 'none';
  const tame = (value: string, d: string): string => (policy ? `ptTame(${value}, ${d}, pxIndex)` : value);
  const addRadiance = (value0: string, index: string, indent: string, d = 'depth'): string => {
    const value = tame(value0, d);
    return onRadiance ? `${indent}{\n${indent}    let ptAdded = ${value};\n${indent}    radiance += ptAdded;\n${indent}    ptOnRadiance(pxIndex, sampleIndex, ${index}, ptHookFlags, ptAdded);\n${indent}}\n` : `${indent}radiance += ${value};\n`;
  };
  const counters = o.counters;
  const alphaCount = counters && (maskShadow || shadowWeighted); // R4: shadow-ray cutout steps are counted (the exact walk or a weighted mode runs)
  const aovs = o.aovs;
  const restir = o.restir;
  const gi = o.restirGi;
  const frame = o.frame;
  // P4.5a: light the primary BSDF does not modulate (an emitter or the sky seen directly, or through perfect mirrors) goes to `fEmit` instead of `radiance`; the beauty is their sum.
  const emit = o.frameEmission !== 'none';
  const emitMirror = o.frameEmission === 'mirror';
  const fm = o.frameMedia; // V7.4: the camera ray's single scattering goes to the emission plane
  const pureCond = emitMirror ? 'fPure' : 'depth == 0u';
  const addPure = (value0: string, index: string, indent: string): string => {
    const value = tame(value0, 'depth');
    return !emit
      ? addRadiance(value0, index, indent)
      : onRadiance
        ? `${indent}{\n${indent}    let ptAdded = ${value};\n${indent}    if (${pureCond}) {\n${indent}        fEmit += ptAdded;\n${indent}    } else {\n${indent}        radiance += ptAdded;\n${indent}    }\n${indent}    ptOnRadiance(pxIndex, sampleIndex, ${index}, ptHookFlags${o.hooks?.radianceEmissionFlag ? ` | select(0u, PT_HOOK_RADIANCE_EMISSION, ${pureCond})` : ''}, ptAdded);\n${indent}}\n`
        : `${indent}if (${pureCond}) {\n${indent}    fEmit += ${value};\n${indent}} else {\n${indent}    radiance += ${value};\n${indent}}\n`;
  };
  const bn = o.sampler === 'bluenoise';
  const vb = o.primary === 'vbuffer';
  // The hit comes from a V-buffer texel: the engine's texture (`vb`) or the one the ReSTIR G-buffer pass wrote (`restir.sharedHit`).
  const vbHit = vb || o.restirShared;
  const black = fuzz ? '(bp.kind == PT_BSDF_BLACK && !ptFuzzActive(1.0))' : 'bp.kind == PT_BSDF_BLACK';
  const rrMedium = `                if (rrStart > 0u && depth >= rrStart) {
                    let rrBeta = beta * etaScale;
                    let m = ptMax3(rrBeta);
                    if (m < 1.0) {
                        let q = max(0.0, 1.0 - m);
                        if (ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_RR)).x < q) {
                            break;
                        }
                        beta = beta / (1.0 - q);
                    }
                }
`;
  // P5: the free-flight segment of the ray in the current medium (before the hit it ends at is looked at), and the medium-boundary handling at that hit.
  const stack = !!o.volumes?.mediumStack; // V6.2: `curStack` is the medium state, `curMed` its top
  const volSegment = vol
    ? `        if (curMed != 0u) {
${stack ? `            ptVolCurSt = curStack;
` : ''}            let vo = ray.origin - ray.direction * volBack;
            let segMax = select(PT_FAR, hit.t, hit.t >= 0.0) + volBack;
${forced ? `            // V4.2: forced in-scatter NEE for this segment (homogeneous media; the scatter below then skips its own light sample).
${fgrid ? `            let fHomog = PT_NEE; // V4.4 forcedGrid: grid segments too
` : `            let fm = ptVolMedium(curMed);
            let fHomog = fm.info.x == 0.0 && PT_NEE;
`}            if (fHomog && ${sd ? 'mdepth < maxVolDepth' : 'depth < maxDepth'}) {
${volOut ? `                // V7.3: the camera segment's estimate (depth 0) is order 1; a later segment's is order >= 2 and is held out of the order-0-1 capture (ptVoLate, flushed after it).
                // One call site: two inlined copies of the estimator compiled to different float code and flipped edge samples (+8% on a few pixels).
                let fAdd = beta * ${equi ? 'ptVolEquiNee' : 'ptVolForcedNee'}(curMed, vo, ray.direction, segMax, pixelSeed, sampleIndex, depth);
                if (depth >= 1u && !ptVoCaptured) {
                    ptVoLate += fAdd;
                } else {
                    radiance += fAdd;
                }
` : `${fm ? `                let fAdd = beta * ${equi ? 'ptVolEquiNee' : 'ptVolForcedNee'}(curMed, vo, ray.direction, segMax, pixelSeed, sampleIndex, depth);
                if (depth == 0u) {
                    fEmit += fAdd;
                } else {
                    radiance += fAdd;
                }
` : `                radiance += beta * ${equi ? 'ptVolEquiNee' : 'ptVolForcedNee'}(curMed, vo, ray.direction, segMax, pixelSeed, sampleIndex, depth);
`}`}            }
` : ''}${vspg ? `            // V4.3 VSPG: the first medium segment of the primary ray takes a guided collision-exists decision (volume/vspg-wgsl.ts); the radiance added after it is the statistic.
            var vsSet = false;
            if (!vspgDone && depth == 0u) {
                vspgDone = true;
                vsSet = true;
                vspgRad = radiance;
                let vsT = ptAccum[dims.x * dims.y + pxIndex];
                ptVolGuide = select(2.0, vsT.x / (vsT.x + vsT.y), vsT.x + vsT.y > 0.0);
                ptVolGuideHit = false;
            }
` : ''}            let ev = ptVolSample(curMed, vo, ray.direction, segMax, &beta);
${vspg ? `            if (vsSet) {
                vspgOn = ptVolGuide < 0.0;
                vspgHit = ptVolGuideHit;
                ptVolGuide = -1.0;
            }
` : ''}${ptMediumsEmit(o.volumes!.media) ? addPure('ptVolEmitTake()', 'depth', '            ') : ''}            if (ev.kind == 2u) {
                break;
            }
            if (ev.kind == 1u) {
                if (${sd ? 'mdepth >= maxVolDepth' : 'depth >= maxDepth'}) {
                    break;
                }
                let vertex = depth;
${volOut ? `                ptVoCapture(depth, radiance);
${forced ? `                radiance += ptVoLate;
                ptVoLate = vec3f(0.0);
` : ''}` : ''}                depth += 1u;${sd ? '\n                mdepth += 1u;' : ''}
                let pm = vo + ray.direction * ev.t;
${volOut ? `                if (vertex == 0u && ptVoHas == 0.0) {
                    ptVoDist = length(pm - origin);
                    ptVoHas = 1.0;
                }
` : ''}${aovs ? `                if (vertex == 0u) {
                    // AOV guides at a first-vertex medium scatter: albedo = single-scattering albedo, normal -ray.direction (world, OIDN-converted; 0 also works but denoises worse), viewZ of the scatter point.
                    ptAovPrimary(pxIndex, dims.x * dims.y, -dot(pm - origin, normalize(ptParams.forward.xyz)));
                    ptAovGuide(pxIndex, dims.x * dims.y, ptVolMedium(curMed).albedo, -ray.direction);
                    aovDone = true;
                }
` : ''}${frame ? `${fm ? '' : `                // V5.1c: a medium scatter is the "diffuse" class (the phase function is the medium's BSDF): albedo = sigma_s / sigma_t, normal -ray.direction, viewZ and motion of the scatter point, roughness 1.
                // (With frameMedia the guides come from the guide ray before the loop instead: a random scatter point is no stable guide, V7.5.)
                if (vertex == 0u) {
                    fSeen = true;
                    fNormal = -ray.direction;
                    fViewZ = -dot(pm - origin, normalize(ptParams.forward.xyz));
                    fMotion = ptFrameMotion(pm);
                    fRough = 1.0;
                    fAlbedo = ptVolMedium(curMed).albedo;
                }
`}${emitMirror ? `                fPure = false;
` : ''}` : ''}                let woM = -ray.direction;
                if (PT_NEE${forced ? ' && !fHomog' : ''}) {
${fm ? `                    let mAdd = beta * ptSampleLdMedium(pm, woM, curMed, pixelSeed, sampleIndex, vertex);
                    if (vertex == 0u) {
                        fEmit += mAdd;
                    } else {
                        radiance += mAdd;
                    }
` : `                    radiance += beta * ptSampleLdMedium(pm, woM, curMed, pixelSeed, sampleIndex, vertex);
`}                }
${ptVolPhaseSampleWgsl(o.volumes!, '                ', 'curMed', 'woM', 'ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_BSDF_DIRECTION))', 'wiM', 'prevPdf')}                specularBounce = false;
                prevP = pm;
                ray = RtRay(pm, 0.0, wiM, PT_FAR);
                volBack = 0.0;
${rrMedium}                continue;
            }
        }
`
    : '';
  const volSurface = vol
    ? `        let mv = ptVolMat(hit.material);
${stack ? `        let enterV = dot(ray.direction, hit.normal) < 0.0;
        let medIn = ptVolSurfIn(curStack, mv, enterV);
        let medOut = ptVolSurfOut(curStack, mv, enterV);
` : `        let medIn = select(curMed, mv.x, mv.z != 0u);
        let medOut = select(curMed, mv.y, mv.z != 0u);
`}        if (mv.w != 0u) {
            ifaceSkips += 1u;
            if (ifaceSkips > 256u) {
                break;
            }
${stack ? `            curStack = ptVolCross(curStack, mv, enterV);
            curMed = ptVolTop(curStack);
` : `            curMed = select(medOut, medIn, dot(ray.direction, hit.normal) < 0.0);
`}            let ptI = ray.origin + ray.direction * hit.t;
            let nsI = ptSideNormal(hit.normal, ray.direction);
            let qI = ptOffsetOrigin(ptI, nsI);
            volBack = ptVolBack(qI, ptI, nsI, ray.direction);
            ray = RtRay(qI, 0.0, ray.direction, PT_FAR);
            continue;
        }
`
    : '';
  const term = (reason: number): string => (counters ? `            termReason = ${reason}u;\n` : '');
  return /* wgsl */ `
alias PtRadiance = vec4f;
${PT_PARAMS_WGSL}
@group(2) @binding(0) var<uniform> ptParams: PtParams;
@group(2) @binding(1) var<storage, read_write> ptAccum: array<vec4f>;
${restir ? `@group(2) @binding(${PT_RESTIR_SHADE_BINDING}) var<storage, read> ptRestirRes: array<vec4u>;
` : ''}${gi ? `@group(2) @binding(${PT_RESTIR_GI_SHADE_BINDING}) var<storage, read> ptRestirGiRes: array<vec4u>;
` : ''}${o.restirShared ? `@group(2) @binding(${PT_RESTIR_HIT_BINDING}) var<storage, read> ptRestirHit: array<vec4u>;
` : ''}
${spec ? `${ptSpectralWgsl(spec)}\n` : ''}${ptCommonHeadWgsl(o)}

${maskShadow || shadowWeightedScene || (o.restir && mask) ? ptVisibleMaskedWgsl(counters && mask ? { ...o, alphaCounters: true } : o) : ''}${shadowWeighted ? ptShadowWeightWgsl(o) : ''}${PT_MIS_WGSL}${vol ? ptVolumeWgsl(o.volumes!) : ''}${forced && !equi ? ptForcedNeeWgsl(marchN, fgrid) : ''}${equi ? ptEquiangularWgsl(marchN, fgrid, fgrid && o.volumes!.gridProposal === 'density' ? (o.volumes!.gridProposalBins ?? PT_DENSITY_BINS) : 0) : ''}${forced && volOut ? 'var<private> ptVoLate: vec3f;\n' : ''}
${restir ? `
${PT_RESTIR_UNPACK_WGSL}

fn ptRestirLd(p: vec3f, pe: vec3f, ng: vec3f, frame: PtFrame, wo: vec3f, bp: PtBsdfParams, pxIndex: u32${vol ? ', medIn: u32, medOut: u32' : ''}) -> vec3f {
    let r = ptRestirRes[ptParams.limits.w + pxIndex];
    let rw = bitcast<f32>(r.z);
    if (r.x == RT_NONE || !(rw > 0.0)) {
        return vec3f(0.0);
    }
    let li = rtSampleLightLi(r.x, p, ptRsUnpackU(r.y));
    if (!li.valid || !(li.pdf > 0.0)) {
        return vec3f(0.0);
    }
    let wiLocal = ptToLocal(frame, li.wi);
    let f = ${evalFn}(bp, wo, wiLocal).f * abs(wiLocal.z);
    if (!(ptMax3(f) > 0.0)) {
        return vec3f(0.0);
    }
    let origin = ptOffsetOriginErr(p, ptSideNormal(ng, li.wi), pe);
    var ray: RtRay;
    if (li.distance < 1.0e30) {
        let end = ptOffsetOriginScene(li.point, ptSideNormal(li.normal, -li.wi));
        ray = rtSegment(origin, end, 0.0, 0.0);
    } else {
        ray = RtRay(origin, 0.0, li.wi, PT_FAR);
    }
${counters ? `    ptCountRay(pxIndex, 0u, 1u);
` : ''}${vol ? `    // V5.4: the reservoir's shadow ray carries the transmittance of the (homogeneous) media and passes through medium boundaries.
    let tr = ptVolTr(ray, select(medOut, medIn, dot(li.wi, ng) < 0.0));
    if (!(${o.volumes?.shadowTracking === 'telescoping' ? 'ptMax3(abs(tr)) > 0.0' : 'ptMax3(tr) > 0.0'})) {
        return vec3f(0.0);
    }
    return li.radiance * f * tr * (rw / li.pdf);` : `    if (!${mask ? 'ptVisibleMasked' : 'rtVisible'}(ray, RT_MASK_ALL)) {
        return vec3f(0.0);
    }
    return li.radiance * f * (rw / li.pdf);`}
}
` : ''}${gi ? `
${PT_RESTIR_OCT_WGSL}
${ptRestirGiShadeWgsl(evalFn)}` : ''}
fn ptSampleLd(p: vec3f, pe: vec3f, ng: vec3f, frame: PtFrame, wo: vec3f, bp: PtBsdfParams, pixelSeed: u32, sampleIndex: u32, vertex: u32${counters || restir ? ', pxIndex: u32' : ''}${vol ? ', medIn: u32, medOut: u32' : ''}) -> vec3f {
${restir ? `    if (vertex == 0u) {
        return ptRestirLd(p, pe, ng, frame, wo, bp, pxIndex${vol ? ', medIn, medOut' : ''});
    }
` : ''}${o.secondaryRis > 0 ? ptRisSelectWgsl(o, evalFn) : `    let selectU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)).x;
    let pointU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_LIGHT_POINT));
    let pick = ${o.lightGrid ? 'rtSampleLightAt(selectU, p)' : o.lightTree ? 'rtSampleLightTree(selectU, p)' : 'rtSampleLight(selectU)'};
    if (pick.index == RT_NONE || !(pick.pmf > 0.0)) {
        return vec3f(0.0);
    }
    if (!PT_ENV_SAMPLING && pick.index == rtSceneTable[2].z) {
        return vec3f(0.0);
    }
    let li = rtSampleLightLi(pick.index, p, pointU);
    if (!li.valid || !(li.pdf > 0.0)) {
        return vec3f(0.0);
    }
    let wiLocal = ptToLocal(frame, li.wi);
    let e = ${evalFn}(bp, wo, wiLocal);
    let f = e.f * abs(wiLocal.z);
    if (!(ptMax3(f) > 0.0)) {
        return vec3f(0.0);
    }
`}    let origin = ptOffsetOriginErr(p, ptSideNormal(ng, li.wi), pe);
    var ray: RtRay;
    if (li.distance < 1.0e30) {
        let end = ptOffsetOriginScene(li.point, ptSideNormal(li.normal, -li.wi));
        ray = rtSegment(origin, end, 0.0, 0.0);
    } else {
        ray = RtRay(origin, 0.0, li.wi, PT_FAR);
    }
${counters ? `    ptCountRay(pxIndex, 0u, 1u);
` : ''}${vol ? `    let tr = ptVolTr(ray, select(medOut, medIn, dot(li.wi, ng) < 0.0));
    if (!(${o.volumes?.shadowTracking === 'telescoping' ? 'ptMax3(abs(tr)) > 0.0' : 'ptMax3(tr) > 0.0'})) {
        return vec3f(0.0);
    }
` : shadowWeighted ? `${alphaCount ? `    ptAlphaShadowN = 0u;
` : ''}    let vis = ptShadowWeight(ray, vec3u(pixelSeed, sampleIndex, vertex));
${alphaCount ? `    ptCountAlpha(pxIndex, ${PT_COUNTER.alphaShadow}u, ptAlphaShadowN);
` : ''}    if (!(vis > 0.0)) {
        return vec3f(0.0);
    }
` : alphaCount ? `    ptAlphaShadowN = 0u;
    let visible = ptVisibleMasked(ray, RT_MASK_ALL);
    ptCountAlpha(pxIndex, ${PT_COUNTER.alphaShadow}u, ptAlphaShadowN);
    if (!visible) {
        return vec3f(0.0);
    }
` : `    if (!${maskShadow ? 'ptVisibleMasked' : 'rtVisible'}(ray, RT_MASK_ALL)) {
        return vec3f(0.0);
    }
`}    let pl = ${o.secondaryRis > 0 ? 'bPmf' : 'pick.pmf'} * li.pdf;
    var w = 1.0;
    if (!li.delta) {
        w = ptMis(pl, e.pdf);
    }
    return ${vol ? `${spec ? 'ptSpecIllum(li.radiance)' : 'li.radiance'} * f * tr * (w / pl)` : `${spec ? 'ptSpecIllum(li.radiance)' : 'li.radiance'} * f * (w ${shadowWeighted ? '* vis ' : ''}${o.secondaryRis > 0 ? '* risW' : '/ pl'})`};
}

${spec ? PT_ESCAPED_WGSL.replace('le += rtEnvironmentLe(e, dir) * w;', 'le += ptSpecIllum(rtEnvironmentLe(e, dir)) * w;').replace('le += rtSunRadiance(s) * w;', 'le += ptSpecIllum(rtSunRadiance(s)) * w;') : PT_ESCAPED_WGSL}

fn ptPath(px: vec2u, sampleIndex: u32) -> PtRadiance {
${bn ? `    ptBnPixel = px;
` : ''}    let dims = ptParams.dims;
    let maxDepth = ptParams.limits.x;
${sd ? `    let maxVolDepth = bitcast<u32>(ptParams.forward.w);
` : ''}    let rrStart = ptParams.limits.y;
    let pixelSeed = ptPixelSeed(px.x, px.y, dims.w);
${spec ? `    ptSpecBegin(ptSample2D(pixelSeed, sampleIndex, 1u).x);
` : ''}    let jitter = ${vb || o.cameraJitter === 'engine' ? 'vec2f(ptParams.origin.w, ptParams.right.w)' : 'ptSample2D(pixelSeed, sampleIndex, PT_PAIR_JITTER)'};
    let ndc = vec2f(((f32(px.x) + jitter.x) / f32(dims.x)) * 2.0 - 1.0, 1.0 - ((f32(px.y) + jitter.y) / f32(dims.y)) * 2.0);
    let origin = ptParams.origin.xyz;
    var ray = RtRay(origin, 0.0, normalize(ptParams.forward.xyz + ptParams.right.xyz * ndc.x + ptParams.up.xyz * ndc.y), PT_FAR);

${counters || aovs || hooks || restir || frame || vspg || policy ? `    let pxIndex = px.y * dims.x + px.x;
` : ''}${counters ? `    var termReason = 0u;
` : ''}${aovs ? `    var aovDone = false;
` : ''}${frame ? `${emit ? `    var fEmit = vec3f(0.0);
${emitMirror ? `    var fPure = true;
` : ''}` : `    var fDirect = vec3f(0.0);
`}    var fBounce = 0.0;
    var fSeen = false;
    var fIsSpec = false;
    var fNormal = vec3f(0.0);
    var fViewZ = 0.0;
    var fMotion = vec3f(0.0);
    var fRough = 0.0;
    var fAlbedo = vec3f(1.0);
    var fSpec = vec3f(1.0);
` : ''}    var radiance = vec3f(0.0);
${onRadiance ? `    let ptHookFlags = ptHookUpdateFlag(px.x, px.y, sampleIndex);
` : ''}    var beta = vec3f(1.0);
    var specularBounce = false;
    var depth = 0u;
${sd ? `    var mdepth = 0u;
` : ''}    var etaScale = 1.0;
${mask ? `    var skips = 0u;
` : ''}${blend ? `    var skipDepth = 0u;
    var skipRun = 0u;
` : ''}    var prevP = origin;
    var prevPdf = 0.0;
${medium ? `    var sigma = vec3f(0.0);
` : ''}${vol ? `${stack ? `    var curStack = ${ptMediumStackPack(o.volumes!.cameraStack ?? (o.volumes!.cameraMedium ? [o.volumes!.cameraMedium] : []))}u;
    var curMed = ptVolTop(curStack);
` : `    var curMed = ${o.volumes!.cameraMedium ?? 0}u;
`}    var ifaceSkips = 0u;
    var volBack = 0.0;
    ptVolSeed(pixelSeed, sampleIndex);
${vspg ? `    var vspgDone = false;
    var vspgOn = false;
    var vspgHit = false;
    var vspgRad = vec3f(0.0);
` : ''}${volOut ? `    ptVoBegin(ray, ${stack ? 'curStack' : 'curMed'}, pixelSeed, sampleIndex);
` : ''}` : ''}${tex ? `    var cone = RtCone(0.0, bitcast<f32>(ptParams.limits.z) * 2.0 * length(ptParams.up.xyz) / (length(ptParams.forward.xyz) * f32(dims.y)));
` : ''}
${vbHit ? `    var primary = true;
` : ''}${fm ? `    // V7.5: the frame planes' guides (viewZ, normal, motion, albedo, roughness) come from the first SOLID surface along the camera ray (medium boundaries are skipped), whatever the medium does to the
    // path: a random scatter point would change them from frame to frame and SVGF would reject its history. A miss stays a miss. Through a medium the albedo guides are 1 (the planes then hold the
    // light as it arrives: surface radiance times transmittance plus the multiple scattering, which the surface's albedo does not modulate).
    {
        var gRay = ray;
        var gHas = false;
        var gEnter = vec3f(0.0);
        var gTrav = ${o.volumes!.cameraStack ? o.volumes!.cameraStack.length > 0 : !!o.volumes!.cameraMedium};
        for (var gk = 0u; gk < 16u; gk++) {
            let gh = rtClosest(gRay, RT_MASK_ALL);
            if (gh.t < 0.0) {
                break;
            }
            let gmv = ptVolMat(gh.material);
            if (gmv.w != 0u) {
                gTrav = true;
                let gp = gRay.origin + gRay.direction * gh.t;
                if (!gHas) {
                    gHas = true;
                    gEnter = gp;
                }
                gRay = RtRay(ptOffsetOrigin(gp, ptSideNormal(gh.normal, gRay.direction)), 0.0, gRay.direction, PT_FAR);
                continue;
            }
            let gs = rtSurface(gh, gRay, RT_SURF_POSITION | RT_SURF_SHADING_NORMAL${tex ? ' | RT_SURF_UV' : ''});
            let gm = ${tex ? 'rtApplyMaterialTextures(rtMaterial(gh.material), gs.uv, 0.0)' : 'rtMaterial(gh.material)'};
            let gb = ptBsdfFromMaterial(gm${mats ? `, ${mixU.replaceAll('depth', '0u')}${wbOn ? ', ptSample2D(pixelSeed, sampleIndex, ptWeightPair(0u))' : ''}` : ''});
            fSeen = true;
            fNormal = gs.shadingNormal;
            fViewZ = -dot(gs.position - origin, normalize(ptParams.forward.xyz));
            fMotion = ptFrameMotion(gs.position);
            fRough = gm.specularRoughness;
            fIsSpec = gb.kind == PT_BSDF_CONDUCTOR || gb.kind == PT_BSDF_DIELECTRIC;
            if (!(gTrav || gmv.z != 0u)) {
                fAlbedo = ptAovAlbedo(gm);
                fSpec = ptAovSpecular(gm);
            }
            break;
        }
        if (!fSeen && gHas) {
            // No solid surface behind the medium (a cloud against the sky): the point where the ray first enters a medium boundary is the guide (normal facing the camera, roughness 1, albedo 1).
            fSeen = true;
            fNormal = -ray.direction;
            fViewZ = -dot(gEnter - origin, normalize(ptParams.forward.xyz));
            fMotion = ptFrameMotion(gEnter);
            fRough = 1.0;
        }
    }
` : ''}    loop {
${vbHit ? `        var hit: RtHit;
        if (primary) {
            primary = false;
            hit = ptVbufferHit(px, ray);${o.restirShared ? `
            if (hit.t >= 0.0) {
                // The G-buffer pass traced this hit along ITS jittered ray: continue along the ray through the hit point (the two draw the same sampler pair, but nothing may depend on it).
                let hp = rtSurface(hit, ray, RT_SURF_POSITION).position;
                ray = RtRay(origin, 0.0, normalize(hp - origin), PT_FAR);
                hit.t = length(hp - origin);
                hit.frontFace = dot(hit.normal, ray.direction) < 0.0;
            }` : ''}
        } else {
            hit = rtClosest(ray, RT_MASK_ALL);
${counters ? `            ptCountRay(pxIndex, 1u, 0u);
` : ''}        }
` : `        let hit = rtClosest(ray, RT_MASK_ALL);
${counters ? `        ptCountRay(pxIndex, 1u, 0u);
` : ''}`}${volSegment}        if (hit.t < 0.0) {
${addPure('beta * ptEscaped(ray.direction, depth == 0u || specularBounce, prevPdf)', 'depth', '            ')}            break;
        }
${frame ? `        if (depth == 1u && fBounce == 0.0) {
            fBounce = hit.t;
        }
` : ''}${volSurface}${lodS.decl}${tex ? `        let surf = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_SHADING_NORMAL | RT_SURF_UV | RT_SURF_TEXFRAME${aniso ? ' | RT_SURF_TANGENT' : ''});
        let coneW = rtConeAt(cone, hit.t);
        let fp = select(0.0, coneW * surf.uvDensity / max(abs(dot(hit.normal, ray.direction)), 0.001)${lodS.texBias}, PT_TEX_CONE);
${o.texFilter?.aniso ? `        rtTexSetFootprint(coneW${lodS.texBias}, hit.normal, ray.direction, surf.dpdu, surf.dpdv);
` : ''}        let mat = ${spec ? 'ptSpecMaterial(' : ''}${o.mtlx ? 'ptMtlxApply(' : ''}rtApplyMaterialTextures(rtMaterial(hit.material), surf.uv, fp)${o.mtlx ? ', hit.material, surf.uv, surf.position, surf.shadingNormal, surf.tangent.xyz, fp)' : ''}${spec ? ', hit.material)' : ''};
        var shadingN = surf.shadingNormal;
        if (mat.normalTexture != RT_TEXTURE_NONE) {
            let nr = rtTexRecord(mat.normalTexture);
            shadingN = rtApplyNormalMap(surf.shadingNormal, surf.tangent, rtTexSampleRecord(nr, surf.uv, rtTexLodOf(nr, fp)).xyz);
        }${o.mtlxNormal ? `
        let mxN = ptMtlxNormal(hit.material, surf.uv, surf.position, surf.shadingNormal, surf.tangent.xyz, fp);
        if (mxN.w > 0.0) {
            shadingN = rtApplyNormalMap(surf.shadingNormal, surf.tangent, mxN.xyz);
        }` : ''}` : `        let surf = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_SHADING_NORMAL${aniso ? ' | RT_SURF_TANGENT' : ''});
        let mat = ${spec ? 'ptSpecMaterial(rtMaterial(hit.material), hit.material)' : 'rtMaterial(hit.material)'};`}
${medium ? `        beta = beta * exp(-sigma * hit.t);
` : ''}${mask ? `${blend ? `        let alphaOrd = select(0u, skipRun, skipDepth == depth);
` : ''}${cutLvl0 ? `        var cutOpacity = mat.opacity;
        if (depth > 0u && mat.alphaMode == RT_ALPHA_MASK) {
            cutOpacity = rtApplyMaterialTextures(rtMaterial(hit.material), surf.uv, 0.0).opacity;
        }
` : ''}        if (${maskIndirect ? '' : 'depth == 0u && '}${blend ? `(mat.alphaMode == RT_ALPHA_MASK && ${cutLvl0 ? 'cutOpacity' : 'mat.opacity'} < mat.alphaCutoff) || (mat.alphaMode == RT_ALPHA_BLEND && ptBlendRand(px, sampleIndex, dims.w, depth * 65u + alphaOrd) >= mat.opacity)` : `mat.alphaMode == RT_ALPHA_MASK && ${cutLvl0 ? 'cutOpacity' : 'mat.opacity'} < mat.alphaCutoff`}) {
            skips += 1u;
            if (skips > PT_MASK_SKIPS) {
${counters ? `                termReason = 6u;
` : ''}                break;
            }
${counters ? `            ptCountAlpha(pxIndex, select(${PT_COUNTER.alphaBounce}u, ${PT_COUNTER.alphaCamera}u, depth == 0u), 1u);
` : ''}${blend ? `            skipDepth = depth;
            skipRun = alphaOrd + 1u;
` : ''}${tex ? `            cone = RtCone(coneW, cone.spread);
` : ''}            ray = RtRay(ptOffsetOriginErr(surf.position, ptSideNormal(hit.normal, ray.direction), surf.positionError), 0.0, ray.direction, PT_FAR);
            continue;
        }
` : ''}
${spec?.dispersion ? `        if (ptSpecDisp) {
            ptSpecDisp = false;
            if (!ptSpecHero) {
                ptSpecHero = true;
                beta = beta * vec3f(3.0, 0.0, 0.0);
            }
        }
` : ''}${hooks ? `        var hookEmitted = vec3f(0.0);
` : ''}        if (mat.emissionLuminance > 0.0 && (hit.frontFace || mat.emissionTwoSided)) {
            var w = 1.0;
            if (!(depth == 0u || specularBounce) && PT_NEE) {
                let lightIndex = rtLightIndexOfHit(hit.instance, hit.triangle);
                if (lightIndex != RT_NONE) {
                    let light = rtLight(lightIndex);
                    let dist = length(surf.position - prevP);
                    let cosLight = abs(dot(hit.normal, ray.direction));
                    w = ptMis(prevPdf, ${o.lightGrid ? 'rtLightPmfAt(lightIndex, prevP)' : o.lightTree ? 'rtLightPmfTree(lightIndex, prevP)' : 'light.pmf'} * rtTriangleSolidAnglePdf(light.area, dist, cosLight)${o.texturedEmitters ? ' * rtTlHitFactor(lightIndex, hit.bary)' : ''});
                }
            }
${addPure('beta * mat.emissionColor * w', 'depth', '            ')}${frame && !emit ? `            if (depth == 0u) {
                fDirect = beta * mat.emissionColor * w;
            }
` : ''}${hooks ? `            hookEmitted = beta * mat.emissionColor * w;
` : ''}        }

${dtr ? `        ptDt = ptMaterialDiffTrans(hit.material);
` : ''}${drr ? `        ptDr = ptMaterialDiffRough(hit.material);
` : ''}${wbDecl}${lodS.bsdf(mixU, shadingNormal, true) ?? `        let bp = ptBsdfFromMaterial(mat${mats ? `, ${mixU}${wbOn ? ', wbU' : ''}` : ''});
`}${film ? `        ptFilm = select(vec3f(0.0), ptMaterialFilm(hit.material), ${wbOn ? '!ptWbCoat(mat, wbU) && !ptWbTrans(mat, wbU)' : 'mat.coatWeight <= 0.5 && mat.transmissionWeight <= 0.5'}${dtr ? ' && ptDt.x <= 0.0' : ''}${lodS.and});
` : ''}${fuzz ? `        ptFuzzW = ${lodS.fuzzW};
        ptFuzzC = vec4f(mat.sheenColor, mat.sheenRoughness);
` : ''}${aovs ? `        if (depth == 0u) {
            ptAovPrimary(pxIndex, dims.x * dims.y, -dot(surf.position - origin, normalize(ptParams.forward.xyz)));
        }
        if (!aovDone && !ptBsdfIsDelta(bp)) {
            aovDone = true;
            ptAovGuide(pxIndex, dims.x * dims.y, ptAovAlbedo(mat), ${shadingNormal});
        }
` : ''}${frame && !fm ? `        if (depth == 0u) {
            fSeen = true;
            fNormal = ${shadingNormal};
            fViewZ = -dot(surf.position - origin, normalize(ptParams.forward.xyz));
            fMotion = ptFrameMotion(surf.position);
            fRough = mat.specularRoughness;
            fAlbedo = ptAovAlbedo(mat);
            fSpec = ptAovSpecular(mat);
            fIsSpec = bp.kind == PT_BSDF_CONDUCTOR || bp.kind == PT_BSDF_DIELECTRIC;
        }
` : ''}        if (${black} || ${sd ? '(depth - mdepth)' : 'depth'} >= maxDepth) {
${counters ? `            termReason = select(2u, 1u, ${black});
` : ''}            break;
        }
        let vertex = depth;
${volOut ? `        ptVoCapture(depth, radiance);
${forced ? `        radiance += ptVoLate;
        ptVoLate = vec3f(0.0);
` : ''}` : ''}        depth += 1u;
${layered ? `        ptLayerSeed = pixelSeed ^ (sampleIndex * 2654435761u) ^ (vertex * 2246822519u);
` : ''}
${aniso ? `        var frame = ptFrameFromNormal(${shadingNormal});
        if (bp.kind == PT_BSDF_CONDUCTOR && mat.specularAnisotropy > 0.0${lodS.and}) {
            frame = ptFrameFromTangent(${shadingNormal}, surf.vertexTangent, mat.anisotropyRotation * 6.283185307179586);
        }
` : `        let frame = ptFrameFromNormal(${shadingNormal});
`}        let wo = ptToLocal(frame, -ray.direction);
        if (PT_NEE && ${fuzz ? '(!ptBsdfIsDelta(bp) || ptFuzzActive(wo.z))' : '!ptBsdfIsDelta(bp)'}) {
${addRadiance(`beta * ptSampleLd(surf.position, surf.positionError, hit.normal, frame, wo, bp, pixelSeed, sampleIndex, vertex${counters || restir ? ', pxIndex' : ''}${vol ? ', medIn, medOut' : ''})`, 'vertex', '            ', 'vertex')}        }

${gi ? `        if (vertex == 0u && !ptBsdfIsDelta(bp)) {
            // ReSTIR GI: the final reservoir stands for everything after this vertex (the 2-bounce estimate); the DI term above is the direct light.
            radiance += ${tame('beta * ptRestirGiLi(surf.position, frame, wo, bp, pxIndex)', '1u')};
${frame ? `            fBounce = ptGiDist;
` : ''}${term(7)}            break;
        }

` : ''}${hooks ? `        let hv = ${ptHookVertexExpr({ x: 'px.x', y: 'px.y', pixel: 'pxIndex', sampleIndex: 'sampleIndex' }, hooks)};
        if (ptOnVertex(hv) == PT_HOOK_TERMINATE) {
${addRadiance('beta * ptTerminate(hv)', 'vertex + 1u', '            ', 'vertex')}${term(4)}            break;
        }

` : ''}        let dirU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_BSDF_DIRECTION));
        let compU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)).y;
        let s = ${sampleFn}(bp, wo, vec3f(compU, dirU.x, dirU.y));
        if (s.flags == 0u || !(s.pdf > 0.0)) {
${term(5)}            break;
        }
        beta = beta * s.f * (abs(s.wi.z) / s.pdf);
        specularBounce = (s.flags & PT_FLAG_DELTA) != 0u;
${emitMirror ? `        fPure = ptFramePureNext(fPure, specularBounce, bp.kind);
` : ''}${tex ? (o.texFilter?.curvature ? `        var coneAdd = PT_CONE_DIFFUSE_SPREAD;
        if (specularBounce) {
            coneAdd = ${ptConeCurvatureAdd('s.flags')};
        }
        cone = RtCone(coneW, max(cone.spread + coneAdd, 0.0));
` : `        cone = RtCone(coneW, cone.spread + select(PT_CONE_DIFFUSE_SPREAD, 0.0, specularBounce));
`) : ''}        if ((s.flags & PT_FLAG_TRANSMISSION) != 0u) {
            etaScale = etaScale * s.etap * s.etap;
${medium ? `            sigma = select(vec3f(0.0), ptMediumSigma(mat), wo.z > 0.0);
` : ''}        }
        prevPdf = ${restir ? 'select(s.pdf, 0.0, vertex == 0u)' : 's.pdf'};${stochastic ? `
        if ((s.flags & PT_FLAG_PROPORTIONAL) != 0u) {
            prevPdf = ptLayeredPdf(ptLayeredOf(bp), wo, s.wi, ptLayerSeed);
        }` : ''}
        prevP = surf.position;
        let wiWorld = ptFromLocal(frame, s.wi);
        ray = RtRay(ptOffsetOriginErr(surf.position, ptSideNormal(hit.normal, wiWorld), surf.positionError), 0.0, wiWorld, PT_FAR);
${vol ? `        volBack = 0.0;
${stack ? `        curStack = select(medOut, medIn, dot(wiWorld, hit.normal) < 0.0);
        curMed = ptVolTop(curStack);
` : `        curMed = select(medOut, medIn, dot(wiWorld, hit.normal) < 0.0);
`}` : ''}
${ptCutoffWgsl(o.throughputCutoff, '        ', `${counters ? '            termReason = 3u;\n' : ''}            break;`)}        if (rrStart > 0u && depth >= rrStart) {
            let rrBeta = beta * etaScale;
            let m = ptMax3(rrBeta);
            if (m < 1.0) {
                let q = max(0.0, 1.0 - m);
                if (ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_RR)).x < q) {
${counters ? `                    termReason = 3u;
` : ''}                    break;
                }
                beta = beta / (1.0 - q);
            }
        }
    }
${counters ? `    ptCountEnd(pxIndex, depth, termReason);
` : ''}${frame ? `    ptFramePlanes(pxIndex, dims.x * dims.y, radiance, ${emit ? 'vec3f(0.0), fEmit' : 'fDirect, vec3f(0.0)'}, fBounce, fSeen, fIsSpec, fNormal, fViewZ, fMotion, fRough, fAlbedo, fSpec);
` : ''}${volOut ? `    ptVoEnd(radiance);
${forced ? `    radiance += ptVoLate;
` : ''}` : ''}${vspg ? `    if (vspgOn) {
        let vsC = max(dot(radiance - vspgRad, vec3f(0.2126, 0.7152, 0.0722)), 0.0);
        let vsI = dims.x * dims.y + pxIndex;
        ptAccum[vsI] = ptAccum[vsI] + select(vec4f(0.0, vsC, 0.0, 1.0), vec4f(vsC, 0.0, 0.0, 1.0), vspgHit);
    }
` : ''}    return PtRadiance(${spec ? 'ptSpecToRgb(radiance)' : emit ? 'radiance + fEmit' : 'radiance'}, 0.0);
}

${volSplit && volSplit.mode === 'lanes' ? `var<workgroup> ptSplitA: array<vec4f, ${PT_WORKGROUP[0] * PT_WORKGROUP[1]}>;
var<workgroup> ptSplitB: array<vec4f, ${PT_WORKGROUP[0] * PT_WORKGROUP[1]}>;
var<workgroup> ptSplitC: array<vec4f, ${PT_WORKGROUP[0] * PT_WORKGROUP[1]}>;

` : ''}@compute @workgroup_size(${PT_WORKGROUP[0]}, ${PT_WORKGROUP[1]})
fn ptMain(${volTiles ? '@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u' : '@builtin(global_invocation_id) id: vec3u'}) {
${volSplit ? `    let dims = ptParams.dims;
    let tilesX = (dims.x + ${PT_WORKGROUP[0] - 1}u) / ${PT_WORKGROUP[0]}u;
    let tileCount = tilesX * ((dims.y + ${PT_WORKGROUP[1] - 1}u) / ${PT_WORKGROUP[1]}u);
    let pxCount = dims.x * dims.y;
    let entry = ptAccum[${1 + PT_VOLUME_OUTPUT_VEC4}u * pxCount + tileCount + wid.x];
    let tile = u32(entry.x);
    let slice = u32(entry.y);
    let splitK = max(1u, u32(ptAccum[${1 + PT_VOLUME_OUTPUT_VEC4}u * pxCount + tile].z));
${volSplit && volSplit.mode === 'slices' ? `    let id = vec3u((tile % tilesX) * ${PT_WORKGROUP[0]}u + lid.x, (tile / tilesX) * ${PT_WORKGROUP[1]}u + lid.y, 0u);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let l = ptPath(id.xy, dims.z * splitK + slice);
    let index = id.y * dims.x + id.x + select(0u, (${1 + PT_VOLUME_OUTPUT_VEC4}u * pxCount + tileCount * ${(volSplit?.max ?? 1) + 1}u) + (slice - 1u) * ${1 + PT_VOLUME_OUTPUT_VEC4}u * pxCount, slice > 0u);
    ptAccum[index] = ptAccum[index] + vec4f(l.xyz, 1.0);
    ptVoAccumulate(index, pxCount, l.xyz);
` : `    let li = lid.y * ${PT_WORKGROUP[0]}u + lid.x;
    let lane = li % splitK;
    let pp = slice * (${PT_WORKGROUP[0] * PT_WORKGROUP[1]}u / splitK) + li / splitK;
    let id = vec3u((tile % tilesX) * ${PT_WORKGROUP[0]}u + pp % ${PT_WORKGROUP[0]}u, (tile / tilesX) * ${PT_WORKGROUP[1]}u + pp / ${PT_WORKGROUP[0]}u, 0u);
    let inside = id.x < dims.x && id.y < dims.y;
    var l = PtRadiance(vec3f(0.0), 0.0);
    if (inside) {
        l = ptPath(id.xy, dims.z * splitK + lane);
    }
    ptSplitA[li] = select(vec4f(0.0), vec4f(l.xyz, ptVoT), inside);
    ptSplitB[li] = select(vec4f(0.0), vec4f(ptVoRad01, ptVoDist), inside);
    ptSplitC[li] = select(vec4f(0.0), vec4f(l.xyz * l.xyz, ptVoHas), inside);
    workgroupBarrier();
    if (lane == 0u && inside) {
        var a = vec4f(0.0);
        var b = vec4f(0.0);
        var c = vec4f(0.0);
        for (var j = 0u; j < splitK; j++) {
            a += ptSplitA[li + j];
            b += ptSplitB[li + j];
            c += ptSplitC[li + j];
        }
        let index = id.y * dims.x + id.x;
        ptAccum[index] = ptAccum[index] + vec4f(a.xyz, f32(splitK));
        ptAccum[pxCount + index] = ptAccum[pxCount + index] + vec4f(b.xyz, a.w);
        ptAccum[2u * pxCount + index] = ptAccum[2u * pxCount + index] + vec4f(c.xyz, b.w);
        ptAccum[3u * pxCount + index] = ptAccum[3u * pxCount + index] + vec4f(c.w, 0.0, 0.0, 0.0);
    }
`}}
` : `    let dims = ptParams.dims;
${volTiles ? `    let tilesX = (dims.x + ${PT_WORKGROUP[0] - 1}u) / ${PT_WORKGROUP[0]}u;
    let tileCount = tilesX * ((dims.y + ${PT_WORKGROUP[1] - 1}u) / ${PT_WORKGROUP[1]}u);
    let tile = u32(ptAccum[${1 + PT_VOLUME_OUTPUT_VEC4}u * dims.x * dims.y + tileCount + wid.x].x);
    let id = vec3u((tile % tilesX) * ${PT_WORKGROUP[0]}u + lid.x, (tile / tilesX) * ${PT_WORKGROUP[1]}u + lid.y, 0u);
` : ''}    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
${volAdaptive && !volTiles ? `    if (ptAccum[3u * dims.x * dims.y + id.y * dims.x + id.x].y != 0.0) {
        return;
    }
` : ''}    let l = ptPath(id.xy, dims.z);
    let index = id.y * dims.x + id.x;
    ptAccum[index] = ${o.accumulate ? 'ptAccum[index] + ' : ''}vec4f(l.xyz, 1.0);${volOut ? `
    ptVoAccumulate(index, dims.x * dims.y, l.xyz);` : ''}${o.walkTripBudget !== null ? `
    ptTripFlush(index);` : ''}
}
`}`;
}
