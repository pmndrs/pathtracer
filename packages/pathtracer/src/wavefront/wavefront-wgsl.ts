/**
 * WGSL of the wavefront path tracer (P3.1): five kernels over SoA path state (layout in `layout.ts`). Same estimator as the
 * megakernel (`integrator-wgsl.ts`): same sampler dimensions, BSDF / light code, NEE + MIS, Russian roulette. What changes is the
 * control flow, which becomes the host's loop over depths:
 *
 *     camera                       one thread per pixel: jitter, primary ray, path state, accumulator sample count, Q0 = identity
 *     args (INIT)                  counters, dispatch args for N paths
 *     for d = 0 .. maxDepth:
 *         intersect  (indirect)    rtClosest for every queued ray, writes the hit record
 *         shade      (indirect)    escape / emission, BSDF, NEE sample -> shadow ray + shadow queue, BSDF sample, RR, next queue
 *         args       (1 thread)    queue counts -> indirect args, zeroes consumed counters
 *         shadow     (indirect)    rtVisible per shadow ray, adds beta * Ld into the accumulator
 *
 * Bindings: group 0 bvh walk and group 1 scene copy as the megakernel (a kernel that does not use a group declares none of it),
 * group 2 params + accumulator (+ fuzz table at 2) + the wavefront buffers, group 3 (args kernel only) the indirect args.
 *
 * Alpha MASK (P3.7): the intersect kernel loops over cutout hits like the megakernel's bounce loop does (a masked-out hit moves the ray origin past it, updates
 * the cone and the medium attenuation in the path state, costs no depth), so shade only ever sees a solid hit, a miss or a path that overran `PT_MASK_SKIPS`
 * (`hit.w` = 1: the path ends without radiance); the shadow kernel is `ptVisibleMasked`. Both then bind the scene copy (walk 3 + scene 2 + 4 buffers = 9 <= 10).
 *
 * Participating media (P5, V270): the intersect kernel is the megakernel's loop around the closest-hit query (delta-track the segment, pass interface surfaces, trace again) and leaves
 * a surface hit, a miss, a scatter event (`hit.w` 2) or a dead path (`hit.w` 3); the shade kernel handles the scatter vertex (NEE with the phase function, HG sampling), the shadow kernel the
 * transmittance. Path state: volume stream, medium id and skip count in section 4; shadow rays: a 4th record section. Spectral transport (V272): the shade kernel recomputes the three wavelengths
 * from (pixel, sample) and keeps one `hero` bit in the depth word; contributions reach the accumulator (and the shadow queue) already converted to RGB.
 *
 * Not yet (P3.3+): compaction, octant binning, material sorting, subgroup-aggregated appends. Refill and layers (P3.2) are the `PtwfConfig` variants of the
 * kernels: inline refill restarts a finished slot in the shade kernel, batch refill dispatches the camera kernel over the film from the args kernel's decision.
 */
import { PT_ESCAPED_WGSL, ptConeCurvatureAdd, ptCutoffWgsl, PT_LOD_TEX_BIAS, PT_MIS_WGSL, PT_PARAMS_WGSL, ptCommonHeadWgsl, ptLodSnippets, ptMaskIndirect, ptMaskShadow, ptRisSelectWgsl, ptShadowNeedsScene, ptShadowWeighted, ptShadowWeightWgsl, ptVisibleMaskedWgsl, resolveIntegratorOptions, type PtIntegratorOptions, type ResolvedIntegratorOptions } from '../integrator/integrator-wgsl.ts';
import { PT_COUNTER, ptCountersWgsl, ptFrameAddWgsl, ptHookVertexExpr, ptHooksWgsl, ptHookWantsRadiance } from '../integrator/outputs-wgsl.ts';
import { PT_RESTIR_OCT_WGSL, PT_RESTIR_SHADE_BINDING, PT_RESTIR_UNPACK_WGSL } from '../restir/restir-wgsl.ts';
import { PT_RESTIR_GI_SHADE_BINDING, ptRestirGiShadeWgsl } from '../restir/restir-gi-wgsl.ts';
import { ptSpectralWgsl } from '../spectral/spectral-wgsl.ts';
import { ptMediumStackPack, ptMediumsEmit } from '../volume/volume.ts';
import { PT_DENSITY_BINS, ptEquiangularWgsl } from '../volume/equiangular-wgsl.ts';
import { ptForcedNeeWgsl, ptMarchCount } from '../volume/forced-wgsl.ts';
import { ptVolPhaseEvalExpr, ptVolPhaseSampleWgsl, ptVolumeHasGrid, ptVolumeRatioShadows, ptVolumeWgsl } from '../volume/volume-wgsl.ts';
import { ptTripFlushWgsl } from '../integrator/trip-log.ts';
import { PTWF_ARGS_MAIN, PTWF_ARGS_PRIMARY, PTWF_ARGS_REFILL, PTWF_ARGS_SHADOW, PTWF_COUNT_IDLE, PTWF_COUNT_PRIMARY, PTWF_INIT, PTWF_QUEUE_REGION_PRIMARY, PTWF_START_ITER, PTWF_STRIDE, PTWF_TRIP_WORD, PTWF_WORKGROUP } from './layout.ts';

/** Why a scene or option cannot run on the wavefront scheduler yet (slice 1), or null. */
export function ptwfUnsupported(options: PtIntegratorOptions): string | null {
  const o = resolveIntegratorOptions(options);
  // P5 follow-up (V270): `integrator.volumes` (the intersect kernel runs free flight and the interface skips, shade handles the scatter vertex, the shadow kernel the transmittance) and
  // `integrator.spectral` (the wavelengths are recomputed from pixel and sample in shade; one hero bit in the path state) run on the wavefront.
  // P4.1b: `sampler: 'bluenoise'` and `integrator.frame` run on the wavefront (the frame planes live in the accumulation buffer's tail, like the AOVs: the two cannot be combined).
  if (o.cameraJitter === 'engine') return "integrator.cameraJitter 'engine' (the engine-owned camera jitter is megakernel only)";
  if (o.volumes?.guiding === 'vspg') return "integrator.volumes.guiding 'vspg' (volume scattering probability guiding is megakernel only: V4.3)";
  // V741: forced / equiangular / march NEE (V4.1, V4.2, V7.1, V4.4, V740) run in the INTERSECT kernel (inline shadow ray, the megakernel's own estimator text); what the megakernel routes elsewhere is refused.
  if (ptwfForcedNee(o)) {
    if (o.volumes!.outputs) return 'integrator.volumes.forcedNee / equiangular / marchSamples with integrator.volumes.outputs (V7.3: the order-0-1 capture of the forced estimate is megakernel only)';
    if (o.spectral) return 'integrator.volumes.forcedNee / equiangular / marchSamples with integrator.spectral (the forced estimate adds RGB light; megakernel only)';
    if (o.frame) return 'integrator.volumes.forcedNee / equiangular / marchSamples with integrator.frame (V7.4: the camera segment goes to the emission plane; megakernel only)';
    if (o.sampler === 'bluenoise') return "integrator.volumes.forcedNee / equiangular / marchSamples with sampler 'bluenoise' (the intersect kernel has no blue-noise binding)";
  }
  // V830: the megakernel's frameMedia (V7.4 / V7.5) needs a guide ray (walk + scene) and routes the camera segment's estimate to plane 6; no wavefront kernel has both the walk and the scene bound where the guides are written
  if (o.frameMedia) return "integrator.frameMedia (V7.5: the guide ray of a media scene's frame planes is megakernel only, V830). Set frameMedia: false for the wavefront's own frame planes (V5.1d: the first scatter point is the guide), or use the megakernel; mode 'realtime' does the former";
  if (o.frame && o.aovs) return 'integrator.frame with integrator.aovs (both live in the tail of the accumulation buffer; the real-time mode has no AOVs)';
  if (o.restir && o.alphaMask) return "integrator.restir with alpha MASK (the megakernel tests reservoir visibility with the exact cutout walk; the wavefront's shadow kernel follows the shadow policy)";
  if (o.restir && o.restirShared) return 'integrator.restir.sharedHit (the shared primary hit joins the wavefront camera kernel: TASKS P4.2a follow-up)';
  if (o.restir && o.hooks) return 'integrator.restir with hooks';
  if (o.restir && o.volumes) return 'integrator.restir with integrator.volumes (V5.4: megakernel only; the shadow kernel has no reservoir transmittance path)';
  if (o.cutoutLod === 'primary') return "integrator.cutoutLod 'primary' (P5.4b: the intersect kernel decides cutouts with the cone footprint at every depth; megakernel only)";
  return null;
}

/**
 * V741: the forced in-scatter estimate on the wavefront (null when the options have none). Its text is the megakernel's (`ptForcedNeeWgsl` / `ptEquiangularWgsl`), called from the intersect kernel's
 * free-flight loop for each medium segment, so a path draws exactly the same numbers in both schedulers; `fHomog` says which segments take it (grid ones only with `forcedGrid`), and the scatter
 * vertex of such a segment skips its own light sample in the shade kernel.
 */
export function ptwfForcedNee(o: ResolvedIntegratorOptions): { fn: string; wgsl: string; fgrid: boolean } | null {
  const v = o.volumes;
  if (!v) return null;
  const equi = !!v.equiangular;
  const marchN = ptMarchCount(v);
  if (!(v.forcedNee || equi || marchN > 1)) return null;
  const fgrid = !!v.forcedGrid && ptVolumeHasGrid(v);
  const density = fgrid && v.gridProposal === 'density' ? (v.gridProposalBins ?? PT_DENSITY_BINS) : 0;
  return equi ? { fn: 'ptVolEquiNee', wgsl: ptEquiangularWgsl(marchN, fgrid, density), fgrid } : { fn: 'ptVolForcedNee', wgsl: ptForcedNeeWgsl(marchN, fgrid), fgrid };
}

/** Scheduling variants of the kernels (P3.2). `refill`: a finished path starts the slot's next sample inline; `layers`: slots per pixel (needs `refill`). */
export interface PtwfConfig {
  refill: boolean;
  /** Batch refill (needs `refill`): finished slots wait in an idle queue until the live queue drops below `threshold` x slots, then one dispatch starts them all. */
  batch: boolean;
  threshold: number;
  layers: number;
  /** P3.3: queue appends of the shade kernel are aggregated per subgroup (one `atomicAdd` per subgroup, lane order kept); needs the `subgroups` feature. */
  subgroup?: boolean;
  /** P3.10: `refill: 'ordered'`: the shade kernel starts the next sample inline but only flags the slot; the `primary` kernel appends the flagged slots in slot (pixel) order. Needs `refill`. */
  ordered?: boolean;
  /**
   * V660 `refill: 'primary'` (implies `ordered`): the `primary` kernel appends the restarted slots to their own queue `P[(iter + 1) & 1]` (counter words 5 / 6, queue regions 3 / 4) and the
   * intersect / shade kernels read it in their own dispatches (record `iter` = 4 | parity) before the extension queue, so a dispatch holds only primary rays or only extension rays.
   */
  primaryQueue?: boolean;
  /** P3.4: the `sortHit` kernel (counting sort of each 64-entry block of the queue by material, between intersect and shade) is built and dispatched. */
  sortHit?: boolean;
  /** P3.4: the `sortRay` kernel (block sort of the next queue by ray-direction octant, before the next intersect) is built and dispatched. */
  sortRay?: boolean;
  /** R1b: with refill, a queue mixes depths, so the two shade kernels of `materialLod: 'secondary'` each skip the entries of the other class (`first`: depth < `depth`, `second`: depth >= `depth`). */
  lodGate?: { role: 'first' | 'second'; depth: number };
  /**
   * R1 x alpha MASK x cone LOD: the INTERSECT kernel decides the cutouts, and the megakernel decides them with the same widened footprint (`PT_LOD_TEX_BIAS`) it shades with at
   * depth >= `materialLodDepth` (its `mat` is one texture read per hit). The intersect kernel is built with `materialLod: 'full'`, so the depth is passed here (set only when
   * `materialLod: 'secondary'`, textures, cone LOD and alpha MASK are all on; absent = the intersect text is unchanged).
   */
  lodTexDepth?: number;
  /**
   * P3.5 tile mode (plain scheduler only): the kernels see a SLAB of `dims.y` rows of the film (`dims.x` = film width), so a path is a slab pixel and the accumulator the
   * slab's own sub-range. Film coordinates are `row + origin.w` (the slab's first row, an exact f32) and the film height is `right.w`: they feed the sampler's pixel seed,
   * the camera ray and the cone spread, so every pixel draws the same numbers as in an untiled render. Absent = every kernel's text is unchanged.
   */
  tile?: boolean;
}
export const PTWF_PLAIN: PtwfConfig = { refill: false, batch: false, threshold: 0.25, layers: 1 };

/** P3.5 tile mode: the film row of slab row `row` (the slab's first row rides in `origin.w`); `row` itself when untiled. */
const fyOf = (wf: PtwfConfig, row: string): string => (wf.tile ? `(${row} + u32(ptParams.origin.w))` : row);
/** P3.5 tile mode: the film height as an f32 expression (`right.w`), else `f32(dims.y)`. */
const filmH = (wf: PtwfConfig): string => (wf.tile ? 'ptParams.right.w' : 'f32(dims.y)');

/** V660: input queue of an intersect / shade dispatch: a record with bit 2 of `iter` set reads the primary queue (counter `qc`, region `qr`); else `q` for both (text unchanged). */
const qDecl = (wf: PtwfConfig): string => (wf.primaryQueue ? `let q = iter & 1u;\n    let pq = (iter >> 2u) & 1u;\n    let qc = q + ${PTWF_COUNT_PRIMARY}u * pq;\n    let qr = q + ${PTWF_QUEUE_REGION_PRIMARY}u * pq;` : 'let q = iter & 1u;');
const qc = (wf: PtwfConfig): string => (wf.primaryQueue ? 'qc' : 'q');
const qr = (wf: PtwfConfig): string => (wf.primaryQueue ? 'qr' : 'q');

const f32Literal = (v: number): string => (Number.isInteger(v) ? `${v}.0` : String(v));

/** Binding numbers in group 2. 2 is the fuzz table's (`ptFuzzWgsl`), so the wavefront buffers start at 3. */
export const PTWF_BINDING = { params: 0, accum: 1, fuzz: 2, state: 3, hit: 4, count: 5, queue: 6, shadow: 7, counters: 8 /* `integrator.counters`, shade kernel only */, args: 0 /* group 3 of the args kernel; group 3 of the shade kernel is the hooks' */ } as const;

const bindings = (names: readonly (keyof typeof PTWF_BINDING)[]): string => {
  const decl: Record<string, string> = {
    params: '@group(2) @binding(0) var<uniform> ptParams: PtParams;',
    accum: '@group(2) @binding(1) var<storage, read_write> ptAccum: array<vec4f>;',
    state: '@group(2) @binding(3) var<storage, read_write> ptwfState: array<vec4u>;',
    hit: '@group(2) @binding(4) var<storage, read_write> ptwfHit: array<vec4u>;',
    count: '@group(2) @binding(5) var<storage, read_write> ptwfCount: array<atomic<u32>>;',
    queue: '@group(2) @binding(6) var<storage, read_write> ptwfQueue: array<u32>;',
    shadow: '@group(2) @binding(7) var<storage, read_write> ptwfShadowRay: array<vec4u>;',
  };
  return names.map((n) => decl[n]).join('\n');
};

const commonWgsl = (wf: PtwfConfig): string => /* wgsl */ `
const PTWF_WG: u32 = ${PTWF_WORKGROUP}u;
const PTWF_STRIDE: u32 = ${PTWF_STRIDE}u;
const PTWF_INIT: u32 = ${PTWF_INIT}u;
${wf.refill ? `const PTWF_LAYERS: u32 = ${wf.layers}u;
` : ''}${wf.lodGate ? `const PTWF_CONSUMED: u32 = 0xffffffffu;
` : ''}
// path slots: the stride of every SoA section (one per pixel, or layers per pixel in refill mode)
fn ptwfSlots(dims: vec4u) -> u32 {
    return dims.x * dims.y${wf.refill ? ' * PTWF_LAYERS' : ''};
}

fn ptwfSlot(wid: vec3u, li: u32) -> u32 {
    return (wid.y * PTWF_STRIDE + wid.x) * PTWF_WG + li;
}

fn ptwfF3(v: vec4u) -> vec3f {
    return bitcast<vec3f>(v.xyz);
}
`;

/** State access: sections as in `layout.ts`. `extra` = medium or textures (section 4 exists). */
function stateWgsl(o: ResolvedIntegratorOptions): string {
  const medium = !!o.materials?.features.medium;
  const tex = o.textures;
  const vol = !!o.volumes;
  const spec = !!o.spectral;
  const extra = medium || tex || vol;
  const sd = vol && !!o.volumes!.separateDepth;
  const sk = vol && !!o.volumes!.mediumStack; // V6.2: the medium word is a stack (24 bits), the skip count takes the top byte
  const aovs = o.aovs;
  // P4.5a: `frameEmission: 'mirror'` carries one bit per path: has it left the chain of perfect-mirror bounces from the primary hit? Bit 28 of the depth word (set = impure, so a fresh path's word
  // is unchanged and `(word & 0x1fffffff) == 0` still means depth 0 at the primary), which takes the depth down to 28 bits in such kernels.
  const impure = o.frame && o.frameEmission === 'mirror';
  // V1.3 `separateDepth`: the total depth takes bits 0-13 and the medium-scatter count bits 14-27 (volumes refuse frame / aovs / spectral, so bits 28-30 are free), capping a path at 16383 vertices.
  const depthMask = sd ? '0x3fffu' : impure ? '0x0fffffffu' : '0x1fffffffu';
  return /* wgsl */ `
struct PtwfPath {
    origin: vec3f,
    prevPdf: f32,
    dir: vec3f,
    etaScale: f32,
    beta: vec3f,
    depth: u32,
${sd ? `    mdepth: u32,
` : ''}    specular: bool,
    prevP: vec3f,
    sigma: vec3f,
    coneWidth: f32,
    coneSpread: f32,
${aovs ? `    aovDone: bool,
` : ''}${impure ? `    impure: bool,
` : ''}${vol ? `    volState: u32,
    med: u32,
    skips: u32,
    volBack: f32,
` : ''}${spec ? `    hero: bool,
` : ''}}

fn ptwfLoadPath(path: u32, n: u32) -> PtwfPath {
    let s0 = ptwfState[path];
    let s1 = ptwfState[n + path];
    let s2 = ptwfState[2u * n + path];
    let s3 = ptwfState[3u * n + path];
${extra ? `    let s4 = ptwfState[4u * n + path];
` : ''}    var p: PtwfPath;
    p.origin = ptwfF3(s0);
    p.prevPdf = bitcast<f32>(s0.w);
    p.dir = ptwfF3(s1);
    p.etaScale = bitcast<f32>(s1.w);
    p.beta = ptwfF3(s2);
    p.depth = s2.w & ${depthMask};
${sd ? `    p.mdepth = (s2.w >> 14u) & 0x3fffu;
` : ''}    p.specular = (s2.w >> 31u) == 1u;${aovs ? `
    p.aovDone = ((s2.w >> 30u) & 1u) == 1u;` : ''}${impure ? `
    p.impure = ((s2.w >> 28u) & 1u) == 1u;` : ''}
    p.prevP = ptwfF3(s3);
    p.coneSpread = ${tex ? 'bitcast<f32>(s3.w)' : '0.0'};
    p.sigma = ${medium ? 'ptwfF3(s4)' : 'vec3f(0.0)'};
    p.coneWidth = ${tex ? 'bitcast<f32>(s4.w)' : '0.0'};
${vol ? `    p.volState = s4.x;
${sk ? `    p.med = s4.y & 0xffffffu;
    p.skips = s4.y >> 24u;` : `    p.med = s4.y & 0xffffu;
    p.skips = s4.y >> 16u;`}
    p.volBack = bitcast<f32>(s4.z);
` : ''}${spec ? `    p.hero = ((s2.w >> 30u) & 1u) == 1u;
` : ''}    return p;
}

fn ptwfStorePath(path: u32, n: u32, p: PtwfPath) {
    ptwfState[path] = vec4u(bitcast<vec3u>(p.origin), bitcast<u32>(p.prevPdf));
    ptwfState[n + path] = vec4u(bitcast<vec3u>(p.dir), bitcast<u32>(p.etaScale));
    ptwfState[2u * n + path] = vec4u(bitcast<vec3u>(p.beta), p.depth${sd ? ' | (p.mdepth << 14u)' : ''} | 0x20000000u | select(0u, 0x80000000u, p.specular)${aovs ? ' | select(0u, 0x40000000u, p.aovDone)' : ''}${impure ? ' | select(0u, 0x10000000u, p.impure)' : ''}${spec ? ' | select(0u, 0x40000000u, p.hero)' : ''});
    ptwfState[3u * n + path] = vec4u(bitcast<vec3u>(p.prevP), ${tex ? 'bitcast<u32>(p.coneSpread)' : '0u'});
${extra ? `    ptwfState[4u * n + path] = vec4u(${vol ? `p.volState, p.med | (p.skips << ${sk ? 24 : 16}u), bitcast<u32>(p.volBack)` : medium ? 'bitcast<vec3u>(p.sigma)' : 'vec3u(0u)'}, ${tex ? 'bitcast<u32>(p.coneWidth)' : '0u'});
` : ''}}
`;
}

/** Starts sample `sampleIndex` in slot `path`: jitter, primary ray, path state (the camera kernel's body, shared by the start pass and the shade kernel's inline refill). */
function ptwfStartPathWgsl(o: ResolvedIntegratorOptions): string {
  const tex = o.textures;
  return /* wgsl */ `
fn ptwfStartPath(path: u32, n: u32, sampleIndex: u32) {
    let dims = ptParams.dims;
    let pix = path % (dims.x * dims.y);
    let px = pix % dims.x;
    let py = pix / dims.x;
    let pixelSeed = ptPixelSeed(px, py, dims.w);
${o.sampler === 'bluenoise' ? `    ptBnPixel = vec2u(px, py);
` : ''}    let jitter = ptSample2D(pixelSeed, sampleIndex, PT_PAIR_JITTER);
    let ndc = vec2f(((f32(px) + jitter.x) / f32(dims.x)) * 2.0 - 1.0, 1.0 - ((f32(py) + jitter.y) / f32(dims.y)) * 2.0);
    var p: PtwfPath;
    p.origin = ptParams.origin.xyz;
    p.dir = normalize(ptParams.forward.xyz + ptParams.right.xyz * ndc.x + ptParams.up.xyz * ndc.y);
    p.prevPdf = 0.0;
    p.etaScale = 1.0;
    p.beta = vec3f(1.0);
    p.depth = 0u;
    p.specular = false;
    p.prevP = p.origin;
    p.sigma = vec3f(0.0);
    p.coneWidth = 0.0;
    p.coneSpread = ${tex ? 'bitcast<f32>(ptParams.limits.z) * 2.0 * length(ptParams.up.xyz) / (length(ptParams.forward.xyz) * f32(dims.y))' : '0.0'};
${ptwfStartExtraWgsl(o, 'sampleIndex')}    ptwfStorePath(path, n, p);
}
`;
}

/** P5 start-of-path state (V270): the path's volume random stream and camera medium, the spectral hero flag. Empty without them (the kernel text is unchanged). */
function ptwfStartExtraWgsl(o: ResolvedIntegratorOptions, sampleIndex: string): string {
  return `${o.volumes ? `    p.volState = ptVolSeedOf(pixelSeed, ${sampleIndex});
    p.med = ${o.volumes.mediumStack ? ptMediumStackPack(o.volumes.cameraStack ?? (o.volumes.cameraMedium ? [o.volumes.cameraMedium] : [])) : (o.volumes.cameraMedium ?? 0)}u;
    p.skips = 0u;
` : ''}${o.spectral ? `    p.hero = false;
` : ''}`;
}

/** Camera kernel: the start of `ptPath` of the megakernel, writing path state instead of tracing. Needs the sampler. */
export function ptwfCameraWgsl(options: PtIntegratorOptions = {}, wf: PtwfConfig = PTWF_PLAIN): string {
  const o = resolveIntegratorOptions(options);
  const tex = o.textures;
  if (wf.refill) {
    return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'accum', 'state', 'count', 'queue'])}
const PT_FAR: f32 = 1.0e30;
${commonWgsl(wf)}${stateWgsl(o)}${o.volumes ? ptVolumeWgsl(o.volumes, ['seedOf']) : ''}${ptwfStartPathWgsl(o)}
// start pass of an encode: every dormant slot that still has a sample to start (target dims.z) starts it and joins the queue of the first iteration
@compute @workgroup_size(8, 8)
fn ptwfCamera(@builtin(global_invocation_id) id: vec3u) {
    let dims = ptParams.dims;
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let n = ptwfSlots(dims);
    let path = id.z * dims.x * dims.y + id.y * dims.x + id.x;
    if ((ptwfState[2u * n + path].w & 0x20000000u) != 0u) {
        return;
    }
    let started = u32(ptAccum[path].w);
    let sampleIndex = started * PTWF_LAYERS + id.z;
    if (sampleIndex >= dims.z) {
        return;
    }
    ptwfStartPath(path, n, sampleIndex);
    ptAccum[path].w = f32(started + 1u);
    let cur = ptParams.limits.w & 1u;
    let slot = atomicAdd(&ptwfCount[cur], 1u);
    ptwfQueue[cur * n + slot] = path;
}
`;
  }
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'accum', 'state', 'queue'])}
const PT_FAR: f32 = 1.0e30;
${commonWgsl(wf)}${stateWgsl(o)}${o.volumes ? ptVolumeWgsl(o.volumes, ['seedOf']) : ''}
@compute @workgroup_size(8, 8)
fn ptwfCamera(@builtin(global_invocation_id) id: vec3u) {
    let dims = ptParams.dims;
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let path = id.y * dims.x + id.x;
    let n = ptwfSlots(dims);
${wf.tile ? `    let fy = id.y + u32(ptParams.origin.w);
` : ''}    let pixelSeed = ptPixelSeed(id.x, ${wf.tile ? 'fy' : 'id.y'}, dims.w);
${o.sampler === 'bluenoise' ? `    ptBnPixel = ${wf.tile ? 'vec2u(id.x, fy)' : 'id.xy'};
` : ''}    let jitter = ${o.primary === 'vbuffer' ? 'vec2f(ptParams.origin.w, ptParams.right.w)' : 'ptSample2D(pixelSeed, dims.z, PT_PAIR_JITTER)'};
    let ndc = vec2f(((f32(id.x) + jitter.x) / f32(dims.x)) * 2.0 - 1.0, 1.0 - ((f32(${wf.tile ? 'fy' : 'id.y'}) + jitter.y) / ${filmH(wf)}) * 2.0);
    var p: PtwfPath;
    p.origin = ptParams.origin.xyz;
    p.dir = normalize(ptParams.forward.xyz + ptParams.right.xyz * ndc.x + ptParams.up.xyz * ndc.y);
    p.prevPdf = 0.0;
    p.etaScale = 1.0;
    p.beta = vec3f(1.0);
    p.depth = 0u;
    p.specular = false;
    p.prevP = p.origin;
    p.sigma = vec3f(0.0);
    p.coneWidth = 0.0;
${o.aovs ? `    p.aovDone = false;
` : ''}    p.coneSpread = ${tex ? `bitcast<f32>(ptParams.limits.z) * 2.0 * length(ptParams.up.xyz) / (length(ptParams.forward.xyz) * ${filmH(wf)})` : '0.0'};
${ptwfStartExtraWgsl(o, 'dims.z')}    ptwfStorePath(path, n, p);
    ptAccum[path] = ${o.accumulate ? 'ptAccum[path] + ' : ''}vec4f(0.0, 0.0, 0.0, 1.0);
    ptwfQueue[path] = path;
}
`;
}

/**
 * Intersect kernel: closest hit of every ray in `Q[iter & 1]`. Needs the raytracer module (walk, no scene), or with alpha MASK the module with the scene copy
 * (cutouts are decided here, so shade never sees a masked-out hit).
 */
export function ptwfIntersectWgsl(options: PtIntegratorOptions = {}, wf: PtwfConfig = PTWF_PLAIN): string {
  const code = ptwfIntersectKernelWgsl(options, wf);
  return resolveIntegratorOptions(options).walkTripBudget === null ? code : ptwfTripWrapWgsl(code, 'ptwfIntersect');
}

/**
 * P1.13a: wraps a walk kernel's entry point so the invocation flushes its walk trips once, after its last walk: the entry (`name`) becomes `nameBody(wid, li)` and a new entry calls it,
 * then `ptTripFlush(slot)` (the queue slot of the path) adds to the log in the counter array's tail. The body keeps every early `return`.
 */
function ptwfTripWrapWgsl(code: string, name: string): string {
  const head = `@compute @workgroup_size(${PTWF_WORKGROUP})\nfn ${name}(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {`;
  if (code.split(head).length !== 2) throw new Error(`ptwfTripWrapWgsl: the entry point of ${name} changed shape (update the wrapper)`);
  return `${code.replace(head, `fn ${name}Body(wid: vec3u, li: u32) {`)}${ptTripFlushWgsl('ptwfCount', PTWF_TRIP_WORD)}
${head}
    ${name}Body(wid, li);
    ptTripFlush(ptwfSlot(wid, li));
}
`;
}

function ptwfIntersectKernelWgsl(options: PtIntegratorOptions, wf: PtwfConfig): string {
  const o = resolveIntegratorOptions(options);
  if (o.alphaMask) return ptwfIntersectMaskWgsl(o, wf);
  if (o.volumes) return ptwfIntersectVolWgsl(o, wf);
  // R4 `countWalk`: this kernel walks, so it binds the counters and adds the walk's counts to its path's pixel at the end
  const walkText = o.countWalk ? `\n${ptCountersWgsl(PTWF_BINDING.counters, false, 'kernel')}` : '';
  const walkFlush = o.countWalk ? '    ptCountWalk(path);\n' : '';
  if (o.primary === 'vbuffer') {
    return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'state', 'hit', 'count', 'queue'])}${walkText}
const PT_FAR: f32 = 1.0e30;
${commonWgsl(wf)}${stateWgsl(o)}
@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfIntersect(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    ${qDecl(wf)}
    let slot = ptwfSlot(wid, li);
    if (slot >= atomicLoad(&ptwfCount[${qc(wf)}])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
    let path = ptwfQueue[${qr(wf)} * n + slot];
    let o = ptwfState[path];
    let d = ptwfState[n + path];
    let ray = RtRay(ptwfF3(o), 0.0, ptwfF3(d), PT_FAR);
    var hit: RtHit;
    if ((ptwfState[2u * n + path].w & 0x1fffffffu) == 0u) {
        hit = ptVbufferHit(vec2u(path % ptParams.dims.x, path / ptParams.dims.x), ray); // the primary hit: from the V-buffer, not traced
    } else {
        hit = rtClosest(ray, RT_MASK_ALL);
    }
    ptwfHit[path] = vec4u(bitcast<u32>(hit.t), hit.instance, hit.triangle, hit.material);
    ptwfHit[n + path] = vec4u(bitcast<vec2u>(hit.bary), select(0u, 1u, hit.frontFace), 0u);
    ptwfHit[2u * n + path] = vec4u(bitcast<vec3u>(hit.normal), 0u);
${walkFlush}}
`;
  }
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'state', 'hit', 'count', 'queue'])}${walkText}
const PT_FAR: f32 = 1.0e30;
${commonWgsl(wf)}${stateWgsl(o)}
@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfIntersect(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    ${qDecl(wf)}
    let slot = ptwfSlot(wid, li);
    if (slot >= atomicLoad(&ptwfCount[${qc(wf)}])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
    let path = ptwfQueue[${qr(wf)} * n + slot];
    let o = ptwfState[path];
    let d = ptwfState[n + path];
    let hit = rtClosest(RtRay(ptwfF3(o), 0.0, ptwfF3(d), PT_FAR), RT_MASK_ALL);
    ptwfHit[path] = vec4u(bitcast<u32>(hit.t), hit.instance, hit.triangle, hit.material);
    ptwfHit[n + path] = vec4u(bitcast<vec2u>(hit.bary), select(0u, 1u, hit.frontFace), 0u);
    ptwfHit[2u * n + path] = vec4u(bitcast<vec3u>(hit.normal), 0u);
${walkFlush}}
`;
}

/**
 * Intersect with participating media (V270): the megakernel's loop around the closest-hit query, minus everything that needs the surface. Per ray: trace; if the path is
 * inside a medium, delta-track the segment to the hit (a real scatter ends the loop with the event distance as `hit.t`, `hit.w` = 2; a killed path is `hit.w` = 3, as is
 * running out of interface skips); a boundary ("interface") surface is passed through and switches the medium, costing no depth; anything else is the hit. The loop updates the
 * path state like the megakernel's locals: throughput `beta` (delta-tracking weights), medium id, interface skip count, the volume random stream, the ray origin after a skip.
 * Shade then sees a surface hit, a miss, or a scatter vertex.
 */
function ptwfIntersectVolWgsl(o: ResolvedIntegratorOptions, wf: PtwfConfig): string {
  const v = o.volumes as NonNullable<ResolvedIntegratorOptions['volumes']>;
  // V5.2 `volumes.outputs`: at iteration 0 the intersect kernel runs the megakernel's primary-transmittance march (`ptVoBegin`, its own stream: the same numbers) and adds T to the w lane of plane 1
  const vo = !!v.outputs;
  const sk = !!v.mediumStack; // V6.2: \`med\` is a stack word; skMed = its top (the current medium id)
  const skMed = (e: string): string => (sk ? `ptVolTop(${e})` : e);
  const emissive = ptMediumsEmit(v.media); // V4.6: the intersect kernel adds the segments' emission to the accumulator (the shade kernel never sees the flight)
  // V5.1d \`integrator.frame\`: the first bounce ray's hit distance (the megakernel's fBounce: the FIRST hit of the depth-1 ray, an interface included) rides in the hit record's free lane;
  // with an emissive medium the flight emission is routed like the megakernel's addPure: depth 0 = plane 6 (written, the shade's depth-0 plane write folds it in), later = plane 6 if the path is
  // still mirror-pure, else the primary class plane.
  const fr = !!o.frame;
  const frEmit = fr && emissive;
  const frPure = o.frameEmission === 'mirror' ? '!st.impure' : 'false';
  const fo = ptwfForcedNee(o); // V741: the forced estimate of each medium segment, inline
  const sd = !!v.separateDepth;
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(vo || emissive || fo ? ['params', 'accum', 'state', 'hit', 'count', 'queue'] : ['params', 'state', 'hit', 'count', 'queue'])}
${ptCommonHeadWgsl(o)}
${PT_MIS_WGSL}
${ptVolumeWgsl(v, fo ? ['seedOf', 'bind', 'tables', 'hg', 'density', 'flight', 'tr', 'nee'] : vo ? ['seedOf', 'bind', 'tables', 'density', 'flight', 'tr', 'outputsMarch'] : ['seedOf', 'bind', 'tables', 'density', 'flight'])}
${fo ? `${fo.wgsl}\n` : ''}${frEmit ? `${ptFrameAddWgsl()}\n` : ''}${commonWgsl(wf)}${stateWgsl(o)}${vo ? `
// the sampler's pixel seed (\`ptPixelSeed\`: rtHash32 of the pixel and the seed), which the walk-only intersect module does not carry
fn ptwfVoHash(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    return x ^ (x >> 16u);
}
` : ''}
@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfIntersect(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    ${qDecl(wf)}
    let slot = ptwfSlot(wid, li);
    if (slot >= atomicLoad(&ptwfCount[${qc(wf)}])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
    let path = ptwfQueue[${qr(wf)} * n + slot];
    var st = ptwfLoadPath(path, n);
    ptVolState = st.volState;
    var ray = RtRay(st.origin, 0.0, st.dir, PT_FAR);
    var med = st.med;
${fo ? `    let maxDepth = ptParams.limits.x;
${sd ? `    let maxVolDepth = bitcast<u32>(ptParams.forward.w);
` : ''}${wf.refill ? `    let sampleIndex = (u32(ptAccum[path].w) - 1u) * PTWF_LAYERS + path / (ptParams.dims.x * ptParams.dims.y);
    let pixel = path % (ptParams.dims.x * ptParams.dims.y);
    let pixelSeed = ptPixelSeed(pixel % ptParams.dims.x, ${fyOf(wf, 'pixel / ptParams.dims.x')}, ptParams.dims.w);
` : `    let sampleIndex = ptParams.dims.z;
    let pixelSeed = ptPixelSeed(path % ptParams.dims.x, ${fyOf(wf, 'path / ptParams.dims.x')}, ptParams.dims.w);
`}` : ''}${vo ? `    if (iter == 0u) {
        let px = path % ptParams.dims.x;
        let py = ${fyOf(wf, 'path / ptParams.dims.x')};
        ptVoBegin(ray, med, ptwfVoHash(px ^ ptwfVoHash(py ^ ptParams.dims.w)), ptParams.dims.z);
        ptAccum[n + path].w += ptVoT;
    }
` : ''}    var skips = st.skips;
    var back = st.volBack;
    var flag = 0u;
${fr ? `    var fbT = 0.0;
` : ''}${frEmit ? `    var fE = vec3f(0.0);
` : ''}    var hit: RtHit;
    loop {
        hit = rtClosest(ray, RT_MASK_ALL);
        if (${skMed('med')} != 0u) {
            let segMax = select(PT_FAR, hit.t, hit.t >= 0.0) + back;
${fo ? `            // V741: forced in-scatter NEE of this segment (the megakernel's, before the segment is tracked; the scatter below then skips its own light sample).
${sk ? `            ptVolCurSt = med;
` : ''}${fo.fgrid ? `            let fHomog = PT_NEE;
` : `            let fHomog = ptVolMedium(${skMed('med')}).info.x == 0.0 && PT_NEE;
`}            if (fHomog && ${sd ? 'st.mdepth < maxVolDepth' : 'st.depth < maxDepth'}) {
                ptAccum[path] = ptAccum[path] + vec4f(st.beta * ${fo.fn}(${skMed('med')}, ray.origin - ray.direction * back, ray.direction, segMax, pixelSeed, sampleIndex, st.depth), 0.0);
            }
` : ''}            let ev = ptVolSample(${skMed('med')}, ray.origin - ray.direction * back, ray.direction, segMax, &st.beta);
${frEmit ? `            let fe = ptVolEmitTake();
            ptAccum[path] = ptAccum[path] + vec4f(fe, 0.0);
            fE += fe;
` : emissive ? `            ptAccum[path] = ptAccum[path] + vec4f(ptVolEmitTake(), 0.0);
` : ''}            if (ev.kind == 2u) {
                flag = 3u;
                break;
            }
            if (ev.kind == 1u) {
                flag = 2u;
                hit.t = ev.t;
                break;
            }
        }
        if (hit.t < 0.0) {
            break;
        }
${fr ? `        if (skips == st.skips) {
            fbT = hit.t; // the first segment of this ray reached a surface (no scatter, no kill, no miss)
        }
` : ''}        let mv = ptVolMat(hit.material);
        if (mv.w != 0u) {
            skips += 1u;
            if (skips > ${sk ? 255 : 256}u) {
                flag = 3u;
                break;
            }
${sk ? `            med = ptVolCross(med, mv, dot(ray.direction, hit.normal) < 0.0);` : `            let medIn = select(med, mv.x, mv.z != 0u);
            let medOut = select(med, mv.y, mv.z != 0u);
            med = select(medOut, medIn, dot(ray.direction, hit.normal) < 0.0);`}
            let ptI = ray.origin + ray.direction * hit.t;
            let nsI = ptSideNormal(hit.normal, ray.direction);
            let qI = ptOffsetOrigin(ptI, nsI);
            back = ptVolBack(qI, ptI, nsI, ray.direction);
            ray = RtRay(qI, 0.0, ray.direction, PT_FAR);
            continue;
        }
        break;
    }
${frEmit ? `    let fb = ptFrameBase(n);
    if (st.depth == 0u) {
        ptAccum[fb + 6u * n + path] = vec4f(fE, 0.0); // the shade's depth-0 plane write adds it to plane 6 (emission) or to the class plane (frameEmission 'none')
    } else if (!(fE.x == 0.0 && fE.y == 0.0 && fE.z == 0.0)) {
        if (${frPure}) {
            ptAccum[fb + 6u * n + path] = ptAccum[fb + 6u * n + path] + vec4f(fE, 0.0);
        } else {
            ptFrameAdd(path, n, fE);
        }
    }
` : ''}    st.origin = ray.origin;
    st.med = med;
    st.skips = skips;
    st.volBack = back;
    st.volState = ptVolState;
    ptwfStorePath(path, n, st);
    ptwfHit[path] = vec4u(bitcast<u32>(hit.t), hit.instance, hit.triangle, hit.material);
    ptwfHit[n + path] = vec4u(bitcast<vec2u>(hit.bary), select(0u, 1u, hit.frontFace), flag);
    ptwfHit[2u * n + path] = vec4u(bitcast<vec3u>(hit.normal), ${fr ? 'bitcast<u32>(fbT)' : '0u'});
}
`;
}

/**
 * Intersect with alpha MASK: the megakernel's skip step (`ptPath`: a hit whose base-colour alpha times opacity is below the cutoff is passed through) as a loop
 * around the closest-hit query. The path state (origin, ray cone, medium attenuation of the skipped segment) is updated like the megakernel's locals; the
 * skip count is per ray here (per path there), the one visible difference, and only past 64 skips. Depth 0 always tests the cutout; deeper rays only when
 * the alpha policy says so (`ptMaskIndirect`). A path over the skip limit is marked in `hit.w` (1) and ends in shade.
 */
function ptwfIntersectMaskWgsl(o: ResolvedIntegratorOptions, wf: PtwfConfig): string {
  const medium = !!o.materials?.features.medium;
  const indirect = ptMaskIndirect(o);
  const tex = o.textures;
  const blend = o.alphaBlend;
  // BLEND random: pixel + sample + seed + (depth, ordinal of the skip on this ray) as in the megakernel. Refill modes do not know the sample here: the ray's own bits stand in.
  const blendRand = `ptBlendRand(vec2u(path % ptParams.dims.x, ${fyOf(wf, 'path / ptParams.dims.x')}), ${wf.refill ? 'bitcast<u32>(st.origin.x) ^ (bitcast<u32>(st.dir.y) * 0x85ebca6bu) ^ (bitcast<u32>(st.origin.z) * 0xc2b2ae35u)' : 'ptParams.dims.z'}, ptParams.dims.w, st.depth * 65u + skips)`;
  const walkFlush = o.countWalk ? '    ptCountWalk(path);\n' : '';
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'state', 'hit', 'count', 'queue'])}${o.counters ? `\n${ptCountersWgsl(PTWF_BINDING.counters, true, o.countWalk ? 'kernel' : 'none')}` : ''}
${ptCommonHeadWgsl(o)}
${commonWgsl(wf)}${stateWgsl(o)}
@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfIntersect(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    ${qDecl(wf)}
    let slot = ptwfSlot(wid, li);
    if (slot >= atomicLoad(&ptwfCount[${qc(wf)}])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
    let path = ptwfQueue[${qr(wf)} * n + slot];
    var st = ptwfLoadPath(path, n);
    var ray = RtRay(st.origin, 0.0, st.dir, PT_FAR);
${o.primary === 'vbuffer' ? `    var hit: RtHit;
    if (st.depth == 0u) {
        hit = ptVbufferHit(vec2u(path % ptParams.dims.x, path / ptParams.dims.x), ray); // the primary hit: from the V-buffer; a cutout texel continues by tracing below
    } else {
        hit = rtClosest(ray, RT_MASK_ALL);
    }
` : `    var hit = rtClosest(ray, RT_MASK_ALL);
`}    var skips = 0u;
    var over = 0u;
    var moved = false;
    loop {
        if (hit.t < 0.0${indirect ? '' : ' || st.depth > 0u'}) {
            break;
        }
        let m = rtMaterial(hit.material);
        if (m.alphaMode != RT_ALPHA_MASK${blend ? ' && m.alphaMode != RT_ALPHA_BLEND' : ''}) {
            break;
        }
${tex ? `        let surf = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_UV | RT_SURF_TEXFRAME);
        let coneW = rtConeAt(RtCone(st.coneWidth, st.coneSpread), hit.t);
        let fp = select(0.0, coneW * surf.uvDensity / max(abs(dot(hit.normal, ray.direction)), 0.001)${wf.lodTexDepth !== undefined ? ` * select(1.0, ${PT_LOD_TEX_BIAS}, st.depth >= ${wf.lodTexDepth}u)` : ''}, PT_TEX_CONE);
${o.texFilter?.aniso ? `        rtTexSetFootprint(coneW${wf.lodTexDepth !== undefined ? ` * select(1.0, ${PT_LOD_TEX_BIAS}, st.depth >= ${wf.lodTexDepth}u)` : ''}, hit.normal, ray.direction, surf.dpdu, surf.dpdv);
` : ''}        let a = rtApplyMaterialTextures(m, surf.uv, fp);
` : `        let surf = rtSurface(hit, ray, RT_SURF_POSITION);
        let a = m;
`}        if (!(${blend ? `(m.alphaMode == RT_ALPHA_MASK && a.opacity < a.alphaCutoff) || (m.alphaMode == RT_ALPHA_BLEND && ${blendRand} >= a.opacity)` : 'a.opacity < a.alphaCutoff'})) {
            break;
        }
${medium ? `        st.beta = st.beta * exp(-st.sigma * hit.t);
` : ''}        skips += 1u;
        if (skips > PT_MASK_SKIPS) {
            over = 1u;
            break;
        }
${o.counters ? `        ptCountAlpha(path, select(${PT_COUNTER.alphaBounce}u, ${PT_COUNTER.alphaCamera}u, st.depth == 0u), 1u);
        ptCountRay(path, 1u, 0u); // the megakernel's re-trace after a pass-through is one more extension ray
` : ''}${tex ? `        st.coneWidth = coneW;
` : ''}        st.origin = ptOffsetOriginErr(surf.position, ptSideNormal(hit.normal, ray.direction), surf.positionError);
        moved = true;
        ray = RtRay(st.origin, 0.0, ray.direction, PT_FAR);
        hit = rtClosest(ray, RT_MASK_ALL);
    }
    if (moved) {
        ptwfStorePath(path, n, st);
    }
    ptwfHit[path] = vec4u(bitcast<u32>(hit.t), hit.instance, hit.triangle, hit.material);
    ptwfHit[n + path] = vec4u(bitcast<vec2u>(hit.bary), select(0u, 1u, hit.frontFace), over);
    ptwfHit[2u * n + path] = vec4u(bitcast<vec3u>(hit.normal), 0u);
${walkFlush}}
`;
}

/** Shadow kernel: visibility of every shadow ray; a visible one adds its contribution to the pixel. Needs the raytracer module (walk; the scene copy with `ptVisibleMasked`, alpha MASK with an exact shadow policy). */
export function ptwfShadowWgsl(options: PtIntegratorOptions = {}, wf: PtwfConfig = PTWF_PLAIN): string {
  const code = ptwfShadowKernelWgsl(options, wf);
  return resolveIntegratorOptions(options).walkTripBudget === null ? code : ptwfTripWrapWgsl(code, 'ptwfShadow');
}

function ptwfShadowKernelWgsl(options: PtIntegratorOptions, wf: PtwfConfig): string {
  const o = resolveIntegratorOptions(options);
  if (o.volumes) return ptwfShadowVolWgsl(o, wf);
  const masked = ptMaskShadow(o);
  // The optional radiance callback: the shade kernel stored (vertex, flags, sample, pixel) in the 4th shadow-ray section.
  const onRadiance = ptHookWantsRadiance(options.hooks);
  const weighted = ptShadowWeighted(o);
  const alphaCount = o.counters && (masked || weighted); // R4: cutout steps of the shadow rays
  const walkFlush = o.countWalk ? '    ptCountWalk(path);\n' : ''; // R4 `countWalk`
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'accum', 'count', 'queue', 'shadow'])}${alphaCount || o.countWalk ? `\n${ptCountersWgsl(PTWF_BINDING.counters, alphaCount, o.countWalk ? 'kernel' : 'none')}` : ''}
${masked || weighted ? `${ptCommonHeadWgsl(o)}
${masked || ptShadowNeedsScene(o) ? ptVisibleMaskedWgsl(alphaCount ? { ...o, alphaCounters: true } : o) : ''}${ptShadowWeightWgsl(o)}` : ''}${onRadiance ? `${ptHooksWgsl(options.hooks ?? null)}\n` : ''}${o.frame ? `${ptFrameAddWgsl()}\n` : ''}${commonWgsl(wf)}
@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfShadow(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    let slot = ptwfSlot(wid, li);
    if (slot >= atomicLoad(&ptwfCount[2u + (iter & 1u)])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
    let path = ptwfQueue[2u * n + slot];
    let r0 = ptwfShadowRay[path];
    let r1 = ptwfShadowRay[n + path];
    let r2 = ptwfShadowRay[2u * n + path];
${weighted ? `${alphaCount ? `    ptAlphaShadowN = 0u;
` : ''}    let vis = ptShadowWeight(RtRay(ptwfF3(r0), bitcast<f32>(r0.w), ptwfF3(r1), bitcast<f32>(r1.w)), vec3u(path ^ r0.x, r1.x, r0.z ^ r1.y));
${alphaCount ? `    ptCountAlpha(path, ${PT_COUNTER.alphaShadow}u, ptAlphaShadowN);
` : ''}    if (vis > 0.0) {
        ptAccum[path] = ptAccum[path] + vec4f(ptwfF3(r2) * vis, 0.0);
${o.frame ? `        ptFrameAdd(path, n, ptwfF3(r2) * vis);
` : ''}${onRadiance ? `        let info = ptwfShadowRay[3u * n + path];
        ptOnRadiance(info.w, info.z, info.x, info.y, ptwfF3(r2) * vis);
` : ''}    }
` : `${alphaCount ? `    ptAlphaShadowN = 0u;
    let visible = ptVisibleMasked(RtRay(ptwfF3(r0), bitcast<f32>(r0.w), ptwfF3(r1), bitcast<f32>(r1.w)), RT_MASK_ALL);
    ptCountAlpha(path, ${PT_COUNTER.alphaShadow}u, ptAlphaShadowN);
    if (visible) {` : `    if (${masked ? 'ptVisibleMasked' : 'rtVisible'}(RtRay(ptwfF3(r0), bitcast<f32>(r0.w), ptwfF3(r1), bitcast<f32>(r1.w)), RT_MASK_ALL)) {`}
        ptAccum[path] = ptAccum[path] + vec4f(ptwfF3(r2), 0.0);
${o.frame ? `        ptFrameAdd(path, n, ptwfF3(r2));
` : ''}${onRadiance ? `        let info = ptwfShadowRay[3u * n + path];
        ptOnRadiance(info.w, info.z, info.x, info.y, ptwfF3(r2));
` : ''}    }
`}${walkFlush}}
`;
}

/**
 * Shadow kernel with participating media (V270): the transmittance of every shadow ray (`ptVolTr`: solid surfaces block, interface surfaces pass and switch the medium,
 * closed form or ratio tracking inside a medium) multiplies the contribution the shade kernel stored. The 4th shadow-ray section carries the medium the ray starts in and,
 * for ratio tracking, the seed of the ray's own random stream (`ptVolFork`, drawn by the shade kernel when it built the ray).
 */
function ptwfShadowVolWgsl(o: ResolvedIntegratorOptions, wf: PtwfConfig): string {
  const v = o.volumes as NonNullable<ResolvedIntegratorOptions['volumes']>;
  const ratio = ptVolumeRatioShadows(v);
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'accum', 'count', 'queue', 'shadow'])}
${ptCommonHeadWgsl(o)}
${PT_MIS_WGSL}
${ptVolumeWgsl(v, ['seedOf', 'bind', 'tables', 'density', 'tr'])}
${o.frame ? `${ptFrameAddWgsl()}\n` : ''}${commonWgsl(wf)}
@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfShadow(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    let slot = ptwfSlot(wid, li);
    if (slot >= atomicLoad(&ptwfCount[2u + (iter & 1u)])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
    let path = ptwfQueue[2u * n + slot];
    let r0 = ptwfShadowRay[path];
    let r1 = ptwfShadowRay[n + path];
    let r2 = ptwfShadowRay[2u * n + path];
    let info = ptwfShadowRay[3u * n + path];
${ratio ? `    ptVolState = info.y;
` : ''}${v.shadowTracking === 'telescoping' ? `    ptVolSampleIdx = info.z;
` : ''}    let tr = ${ratio ? 'ptVolTrCore' : 'ptVolTr'}(RtRay(ptwfF3(r0), bitcast<f32>(r0.w), ptwfF3(r1), bitcast<f32>(r1.w)), info.x);
    if (${v.shadowTracking === 'telescoping' ? 'ptMax3(abs(tr)) > 0.0' : 'ptMax3(tr) > 0.0'}) {
${v.outputs ? `        let c = vec4f(ptwfF3(r2) * tr, 0.0);
        ptAccum[4u * n + path] = ptAccum[4u * n + path] + c;
        if (info.w != 0u) {
            ptAccum[n + path] = ptAccum[n + path] + c;
        }
` : `        ptAccum[path] = ptAccum[path] + vec4f(ptwfF3(r2) * tr, 0.0);
${o.frame ? `        ptFrameAdd(path, n, ptwfF3(r2) * tr);
` : ''}`}    }
}
`;
}

/**
 * V5.2 finish kernel (`volumes.outputs`, plain scheduler): after the last iteration of a sample pass, adds the sample's radiance (plane 4, collected by the shade and shadow kernels) to the beauty,
 * its square to plane 2 (the second moment) and clears plane 4. One thread per pixel. Standalone module.
 */
export function ptwfVoFinishWgsl(): string {
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'accum'])}
@compute @workgroup_size(8, 8)
fn ptwfVoFinish(@builtin(global_invocation_id) id: vec3u) {
    let dims = ptParams.dims;
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }
    let n = dims.x * dims.y;
    let i = id.y * dims.x + id.x;
    let l = ptAccum[4u * n + i].xyz;
    ptAccum[i] = ptAccum[i] + vec4f(l, 0.0);
    ptAccum[2u * n + i] = ptAccum[2u * n + i] + vec4f(l * l, 0.0);
    ptAccum[4u * n + i] = vec4f(0.0);
}
`;
}

/** Args kernel (one thread): queue counts -> indirect dispatch args; zeroes the counters nobody reads any more (`ptwfArgsStep` is its twin). Standalone module. */
export function ptwfArgsWgsl(wf: PtwfConfig = PTWF_PLAIN): string {
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'count'])}
@group(3) @binding(0) var<storage, read_write> ptwfArgs: array<u32>;
${wf.batch ? `const PTWF_LAYERS: u32 = ${wf.layers}u;
` : ''}const PTWF_WG: u32 = ${PTWF_WORKGROUP}u;
const PTWF_STRIDE: u32 = ${PTWF_STRIDE}u;
const PTWF_INIT: u32 = ${PTWF_INIT}u;

fn ptwfGroups(count: u32) -> vec3u {
    let g = (count + PTWF_WG - 1u) / PTWF_WG;
    return vec3u(min(g, PTWF_STRIDE), (g + PTWF_STRIDE - 1u) / PTWF_STRIDE, 1u);
}

@compute @workgroup_size(1)
fn ptwfArgsMain() {
    let iter = ptParams.limits.w;
${wf.refill ? `    if (iter >= ${PTWF_START_ITER}u) {
${wf.batch ? `        atomicStore(&ptwfCount[${PTWF_COUNT_IDLE}u], 0u); // the start pass restarts every idle slot
` : ''}        let g = ptwfGroups(atomicLoad(&ptwfCount[iter & 1u]));
        ptwfArgs[${PTWF_ARGS_MAIN / 4}] = g.x;
        ptwfArgs[${PTWF_ARGS_MAIN / 4 + 1}] = g.y;
        ptwfArgs[${PTWF_ARGS_MAIN / 4 + 2}] = g.z;
${wf.primaryQueue ? `        let gp = ptwfGroups(atomicLoad(&ptwfCount[${PTWF_COUNT_PRIMARY}u + (iter & 1u)]));
        ptwfArgs[${PTWF_ARGS_PRIMARY / 4}] = gp.x;
        ptwfArgs[${PTWF_ARGS_PRIMARY / 4 + 1}] = gp.y;
        ptwfArgs[${PTWF_ARGS_PRIMARY / 4 + 2}] = gp.z;
` : ''}        return;
    }
` : `    if (iter == PTWF_INIT) {
        atomicStore(&ptwfCount[0], ptParams.dims.x * ptParams.dims.y);
        atomicStore(&ptwfCount[1], 0u);
        atomicStore(&ptwfCount[2], 0u);
        atomicStore(&ptwfCount[3], 0u);
        let g = ptwfGroups(ptParams.dims.x * ptParams.dims.y);
        ptwfArgs[${PTWF_ARGS_MAIN / 4}] = g.x;
        ptwfArgs[${PTWF_ARGS_MAIN / 4 + 1}] = g.y;
        ptwfArgs[${PTWF_ARGS_MAIN / 4 + 2}] = g.z;
        return;
    }
`}
    let cur = iter & 1u;
    let nxt = cur ^ 1u;
${wf.batch ? `    let live = atomicLoad(&ptwfCount[nxt]);
    let idle = atomicLoad(&ptwfCount[${PTWF_COUNT_IDLE}u]);
    var refill = 0u;
    if (idle > 0u && (live == 0u || live < u32(f32(ptParams.dims.x * ptParams.dims.y * PTWF_LAYERS) * ${f32Literal(wf.threshold)}))) {
        refill = idle;
        atomicStore(&ptwfCount[${PTWF_COUNT_IDLE}u], 0u);
    }
    // the refill dispatch is the camera kernel over the whole film (it scans the slots in pixel order, so the restarted primary rays stay coherent)
    ptwfArgs[${PTWF_ARGS_REFILL / 4}] = select(0u, (ptParams.dims.x + 7u) / 8u, refill > 0u);
    ptwfArgs[${PTWF_ARGS_REFILL / 4 + 1}] = select(0u, (ptParams.dims.y + 7u) / 8u, refill > 0u);
    ptwfArgs[${PTWF_ARGS_REFILL / 4 + 2}] = select(0u, PTWF_LAYERS, refill > 0u);
    let gm = ptwfGroups(live + refill);
` : `    let gm = ptwfGroups(atomicLoad(&ptwfCount[nxt]));
`}    let gs = ptwfGroups(atomicLoad(&ptwfCount[2u + cur]));
    ptwfArgs[${PTWF_ARGS_MAIN / 4}] = gm.x;
    ptwfArgs[${PTWF_ARGS_MAIN / 4 + 1}] = gm.y;
    ptwfArgs[${PTWF_ARGS_MAIN / 4 + 2}] = gm.z;
    ptwfArgs[${PTWF_ARGS_SHADOW / 4}] = gs.x;
    ptwfArgs[${PTWF_ARGS_SHADOW / 4 + 1}] = gs.y;
    ptwfArgs[${PTWF_ARGS_SHADOW / 4 + 2}] = gs.z;
${wf.primaryQueue ? `    let gp = ptwfGroups(atomicLoad(&ptwfCount[${PTWF_COUNT_PRIMARY}u + nxt]));
    ptwfArgs[${PTWF_ARGS_PRIMARY / 4}] = gp.x;
    ptwfArgs[${PTWF_ARGS_PRIMARY / 4 + 1}] = gp.y;
    ptwfArgs[${PTWF_ARGS_PRIMARY / 4 + 2}] = gp.z;
    atomicStore(&ptwfCount[${PTWF_COUNT_PRIMARY}u + cur], 0u);
` : ''}    atomicStore(&ptwfCount[cur], 0u);
    atomicStore(&ptwfCount[2u + nxt], 0u);
}
`;
}

/**
 * Shade kernel: the body of the megakernel's bounce loop for one queued path (`ptPath`, integrator-wgsl.ts), with the shadow ray queued
 * instead of traced. Needs the scene copy (surface, materials, lights), the BSDF modules, the sampler and the shared integrator head.
 */
export function ptwfShadeWgsl(options: PtIntegratorOptions = {}, wf: PtwfConfig = PTWF_PLAIN): string {
  const o = resolveIntegratorOptions(options);
  const tex = o.textures;
  const shadingNormal = tex ? 'shadingN' : 'surf.shadingNormal';
  const mats = o.materials;
  const layered = !!mats?.features.layered;
  const stochastic = layered && (mats?.layered?.layering ?? 'albedo') === 'stochastic';
  const medium = !!mats?.features.medium;
  const aniso = !!mats?.features.aniso;
  const fuzz = !!mats?.features.fuzz;
  const film = !!mats?.features.thinFilm;
  const dtr = !!mats?.features.diffTrans;
  const drr = !!mats?.features.diffRough;
  const evalFn = fuzz ? 'ptFuzzedEval' : layered ? 'ptEval' : 'ptBsdfEval';
  const sampleFn = fuzz ? 'ptFuzzedSample' : layered ? 'ptSample' : 'ptBsdfSample';
  const lodS = ptLodSnippets(o, '    ');
  const mixU = mats?.features.mix || (o.lod !== 'off' && mats) ? 'ptSample2D(pixelSeed, sampleIndex, ptVertexPair(depth, PT_SLOT_RR)).y' : '0.0';
  // V610: stochastic weight blend (see the megakernel): the vertex's coat / transmission picks come from their own sampler pair.
  const wbOn = mats?.weightBlend === 'stochastic';
  const wbDecl = wbOn ? '    let wbU = ptSample2D(pixelSeed, sampleIndex, ptWeightPair(depth));\n' : '';
  const hooks = o.hooks;
  // The optional radiance callback (`ptOnRadiance`): call sites only when the hook text defines it (every other kernel keeps its exact text).
  const onRadiance = ptHookWantsRadiance(o.hooks);
  // P3.5 (V650): the pixel a hook sees is the FILM pixel: with `layers > 1` a slot's pixel is `path % pixels` (several slots of one pixel run concurrently), with tile mode the slab's first row is added. Otherwise it is the path itself (text unchanged).
  const hookPixel = wf.layers > 1 ? 'pixel' : wf.tile ? '(path + u32(ptParams.origin.w) * dims.x)' : 'path';
  const hookX = wf.layers > 1 ? 'pixel % dims.x' : 'path % dims.x';
  const hookY = wf.layers > 1 ? 'pixel / dims.x' : fyOf(wf, 'path / dims.x');
  // P2.16: with a non-finite policy or a clamp every contribution goes through `ptTame(value, vertex depth, path)` (the megakernel's sites; the shadow queue tames before the visibility test, equal to its
  // after-test clamp whenever visibility is 0 / 1, i.e. every shadow mode but the weighted ones)
  const policy = o.nonFinite === 'zero' || o.sampleClamp !== 'none';
  const tame = (value: string, d: string): string => (policy ? `ptTame(${value}, ${d}, path)` : value);
  const addRadiance = (value0: string, index: string, indent: string, d = 'depth'): string => {
    const value = tame(value0, d);
    return onRadiance ? `${indent}{\n${indent}    let ptAdded = ${value};\n${indent}    radiance += ptAdded;\n${indent}    ptOnRadiance(${hookPixel}, sampleIndex, ${index}, ptHookFlags, ptAdded);\n${indent}}\n` : `${indent}radiance += ${value};\n`;
  };
  const counters = o.counters;
  const aovs = o.aovs;
  const black = fuzz ? '(bp.kind == PT_BSDF_BLACK && !ptFuzzActive(1.0))' : 'bp.kind == PT_BSDF_BLACK';
  // Counters: the path's end (reason) is recorded where it returns; each queued extension / shadow ray where the shade kernel sees it.
  const end = (reason: number): string => (counters ? `        ptCountEnd(path, depth, ${reason}u);\n` : '');
  // P4.1b / P4.2a: per-frame outputs (planes in the accumulator tail, shared text `ptFrameWgsl('tail')` in the outputs), blue noise (`ptBnPixel`), ReSTIR DI at vertex 0.
  const frameOut = o.frame;
  // P4.5a: with `frameEmission` (not 'none') the primary-visible emission / sky (and, 'mirror', what perfect-mirror chains reach) goes to plane 6 instead of the demodulated planes
  const emitMode = frameOut && o.frameEmission !== 'none';
  const pureCond = o.frameEmission === 'mirror' ? '!st.impure' : 'depth == 0u';
  const addPure = (value0: string, index: string, indent: string): string => {
    const value = tame(value0, 'depth');
    return !emitMode
      ? addRadiance(value0, index, indent)
      : onRadiance
        ? `${indent}{\n${indent}    let ptAdded = ${value};\n${indent}    if (${pureCond}) {\n${indent}        fEmit += ptAdded;\n${indent}    } else {\n${indent}        radiance += ptAdded;\n${indent}    }\n${indent}    ptOnRadiance(${hookPixel}, sampleIndex, ${index}, ptHookFlags, ptAdded);\n${indent}}\n`
        : `${indent}if (${pureCond}) {\n${indent}    fEmit += ${value};\n${indent}} else {\n${indent}    radiance += ${value};\n${indent}}\n`;
  };
  const bn = o.sampler === 'bluenoise';
  const restir = o.restir;
  const gi = o.restirGi;
  // P5 (V270): participating media (`vol`: a scatter vertex, the medium of a shadow ray) and spectral transport (`spec`: the three wavelengths are recomputed here from (pixel, sample)
  // each time a path is shaded; the lane radiance converts to RGB per add, which is linear, so the sum is the megakernel's).
  const vol = !!o.volumes;
  const sd = vol && !!o.volumes!.separateDepth;
  const volRatio = vol && ptVolumeRatioShadows(o.volumes as NonNullable<typeof o.volumes>);
  const spec = o.spectral;
  // V5.2 `volumes.outputs`: radiance goes to the per-sample scratch (plane 4, flushed by the finish kernel), contributions of order <= 1 also to plane 1
  const vo = vol && !!o.volumes!.outputs;
  const addOut = vo ? (spec ? 'ptwfAddRadianceVo(path, n, ptSpecToRgb(radiance), st.depth <= 1u)' : 'ptwfAddRadianceVo(path, n, radiance, st.depth <= 1u)') : emitMode ? 'ptwfAddRadianceE(path, n, radiance, fEmit, fEmitW)' : frameOut ? 'ptwfAddRadianceF(path, n, radiance, fDirect)' : spec ? 'ptwfAddRadiance(path, ptSpecToRgb(radiance))' : 'ptwfAddRadiance(path, radiance)';
  const escaped = spec ? PT_ESCAPED_WGSL.replace('le += rtEnvironmentLe(e, dir) * w;', 'le += ptSpecIllum(rtEnvironmentLe(e, dir)) * w;').replace('le += rtSunRadiance(s) * w;', 'le += ptSpecIllum(rtSunRadiance(s)) * w;') : PT_ESCAPED_WGSL;
  const radianceOf = spec ? 'ptSpecIllum(li.radiance)' : 'li.radiance';
  const pixelOf = wf.refill ? 'pixel' : 'path';
  // The shadow-ray record of the light sample `ld` (origin, direction, contribution; with media the 4th section holds the start medium and the ratio-tracking seed) and its queue append.
  const shadowQueue = (ind: string): string =>
    `${ind}ptwfShadowRay[path] = vec4u(bitcast<vec3u>(ld.ray.origin), bitcast<u32>(ld.ray.tMin));
${ind}ptwfShadowRay[n + path] = vec4u(bitcast<vec3u>(ld.ray.direction), bitcast<u32>(ld.ray.tMax));
${ind}ptwfShadowRay[2u * n + path] = vec4u(bitcast<vec3u>(${spec ? `ptSpecToRgb(${tame('beta * ld.contrib', 'vertex')})` : tame('beta * ld.contrib', 'vertex')}), 0u);
${vol ? `${ind}ptwfShadowRay[3u * n + path] = vec4u(ld.med, ${volRatio ? 'ptVolFork()' : '0u'}, ${o.volumes?.shadowTracking === 'telescoping' ? 'sampleIndex' : '0u'}, ${vo ? 'select(0u, 1u, vertex == 0u)' : '0u'});
` : ''}${onRadiance ? `${ind}ptwfShadowRay[3u * n + path] = vec4u(vertex, ptHookFlags, sampleIndex, ${hookPixel});
` : ''}${wf.subgroup ? `${ind}ptwfWantShadow = true;
` : `${ind}let ss = atomicAdd(&ptwfCount[2u + (iter & 1u)], 1u);
${ind}ptwfQueue[2u * n + ss] = path;
`}${counters ? `${ind}ptCountRay(path, 0u, 1u);
` : ''}`;
  // P5 (V270): the two non-surface outcomes of the intersect kernel's medium loop. `hit.w` = 3: the path is dead (the megakernel's `break`); `hit.w` = 2: a real scattering event at distance `hit.t`
  // along the (already updated) ray: a vertex without a BSDF: NEE with the phase function (the shadow kernel adds the transmittance), HG sampling, roulette, the next ray starts at the event.
  const appendNext = (ind: string): string => (wf.subgroup ? `${ind}ptwfWantNext = true;\n` : `${ind}let nq = (iter + 1u) & 1u;\n${ind}let slot = atomicAdd(&ptwfCount[nq], 1u);\n${ind}ptwfQueue[nq * n + slot] = path;\n`);
  // V5.1d frame planes with media (the megakernel's V5.1c semantics): a first-vertex scatter is the diffuse class (albedo sigma_s / sigma_t, normal -ray, viewZ / motion of the scatter point,
  // roughness 1); a depth-0 path that dies in the medium writes unseen planes. \`fPrior\` = the flight emission the intersect kernel stashed in plane 6 before the first vertex (emissive media only).
  const frVol = frameOut && vol;
  const frPrior = frVol && ptMediumsEmit((o.volumes as NonNullable<typeof o.volumes>).media);
  const priorOr0 = frPrior ? 'fPrior' : 'vec3f(0.0)';
  const frPlanes = (seen: boolean, ind: string): string => {
    const lit = emitMode ? `vec3f(0.0), vec3f(0.0), ${priorOr0}` : `${priorOr0}, vec3f(0.0), vec3f(0.0)`;
    const geo = seen ? 'true, false, -ray.direction, -dot(pm - ptParams.origin.xyz, normalize(ptParams.forward.xyz)), ptFrameMotion(pm), 1.0, ptVolMedium(curMed).albedo, vec3f(1.0)' : 'false, false, vec3f(0.0), 0.0, vec3f(0.0), 0.0, vec3f(1.0), vec3f(1.0)';
    return `${ind}if (${seen ? 'vertex' : 'depth'} == 0u) {\n${ind}    ptFramePlanes(path, n, ${lit}, 0.0, ${geo});\n${ind}}\n`;
  };
  const foShade = vol ? ptwfForcedNee(o) : null;
  const mediumVertex = vol
    ? `    if (h1.w == 3u) {
${frVol ? frPlanes(false, '        ') : ''}        return; // a path delta tracking killed, or one past the interface skip limit: the megakernel's break
    }
    if (h1.w == 2u) {
        if (${sd ? 'mdepth >= maxVolDepth' : 'depth >= maxDepth'}) {
${frVol ? frPlanes(false, '            ') : ''}            return;
        }
        let vertex = depth;
        depth += 1u;${sd ? '\n        mdepth += 1u;' : ''}
        let pm = st.origin - st.dir * st.volBack + st.dir * hit.t;
${frVol ? frPlanes(true, '        ') : ''}${aovs ? `        if (vertex == 0u) {
            // V5.1b: the megakernel's first-scatter guides: albedo = single-scattering albedo of the medium, normal = -ray direction, viewZ of the scatter point
            ptAovPrimary(path, n, -dot(pm - ptParams.origin.xyz, normalize(ptParams.forward.xyz)));
            ptAovGuide(path, n, ptVolMedium(curMed).albedo, -ray.direction);
        }
` : ''}${vo ? `        if (vertex == 0u) {
            ptAccum[2u * n + path].w += length(pm - ptParams.origin.xyz);
            ptAccum[3u * n + path].x += 1.0;
        }
` : ''}        let woM = -ray.direction;
${foShade ? `        let fHomog = ${foShade.fgrid ? 'PT_NEE' : 'ptVolMedium(curMed).info.x == 0.0 && PT_NEE'}; // V741: this segment's forced estimate (intersect kernel) replaced the scatter's light sample
` : ''}        if (PT_NEE${foShade ? ' && !fHomog' : ''}) {
            let ld = ptwfSampleLdMedium(pm, woM, curMed, pixelSeed, sampleIndex, vertex);
            if (ld.valid) {
${shadowQueue('                ')}            }
        }
${ptVolPhaseSampleWgsl(o.volumes as NonNullable<typeof o.volumes>, '        ', 'curMed', 'woM', 'ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_BSDF_DIRECTION))', 'wiM', 'prevPdf')}        if (rrStart > 0u && depth >= rrStart) {
            let rrBeta = beta * etaScale;
            let m = ptMax3(rrBeta);
            if (m < 1.0) {
                let q = max(0.0, 1.0 - m);
                if (ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_RR)).x < q) {
                    return;
                }
                beta = beta / (1.0 - q);
            }
        }
${wf.refill ? `        ptwfLive = true;
` : ''}        var next: PtwfPath;
        next.origin = pm;
        next.prevPdf = prevPdf;
        next.dir = wiM;
        next.etaScale = etaScale;
        next.beta = beta;
        next.depth = depth;
${sd ? `        next.mdepth = mdepth;
` : ''}        next.specular = false;
        next.prevP = pm;
        next.sigma = vec3f(0.0);
        next.coneWidth = ${tex ? 'st.coneWidth' : '0.0'};
        next.coneSpread = ${tex ? 'st.coneSpread' : '0.0'};
        next.volState = ptVolState;
        next.med = ${o.volumes?.mediumStack ? 'curStack' : 'curMed'};
        next.skips = st.skips;
${aovs ? `        next.aovDone = st.aovDone || vertex == 0u;
` : ''}${frVol && o.frameEmission === 'mirror' ? `        next.impure = true; // every scatter ends the mirror-pure chain
` : ''}        ptwfStorePath(path, n, next);
${appendNext('        ')}        return;
    }
`
    : '';
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'accum', 'state', 'hit', 'count', 'queue', 'shadow'])}
${restir ? `@group(2) @binding(${PT_RESTIR_SHADE_BINDING}) var<storage, read> ptRestirRes: array<vec4u>;
` : ''}${gi ? `@group(2) @binding(${PT_RESTIR_GI_SHADE_BINDING}) var<storage, read> ptRestirGiRes: array<vec4u>;
` : ''}${spec ? `${ptSpectralWgsl(spec)}
` : ''}${ptCommonHeadWgsl(o)}
${PT_MIS_WGSL}
${vol ? ptVolumeWgsl(o.volumes as NonNullable<typeof o.volumes>, ['seedOf', 'tables', 'hg']) : ''}
${escaped}
${commonWgsl(wf)}${stateWgsl(o)}${wf.refill ? ptwfStartPathWgsl(o) : ''}
struct PtwfLd {
    valid: bool,
    contrib: vec3f,
    ray: RtRay,
${vol ? `    med: u32,
` : ''}}

// ptSampleLd of the megakernel up to the visibility test: returns the unoccluded contribution and the shadow ray.
fn ptwfSampleLd(p: vec3f, pe: vec3f, ng: vec3f, frame: PtFrame, wo: vec3f, bp: PtBsdfParams, pixelSeed: u32, sampleIndex: u32, vertex: u32${vol ? ', medIn: u32, medOut: u32' : ''}) -> PtwfLd {
    let none = PtwfLd(false, vec3f(0.0), RtRay(vec3f(0.0), 0.0, vec3f(0.0, 0.0, 1.0), 0.0)${vol ? ', 0u' : ''});
${o.secondaryRis > 0 ? ptRisSelectWgsl(o, evalFn, 'none') : `    let selectU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)).x;
    let pointU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_LIGHT_POINT));
    let pick = ${o.lightGrid ? 'rtSampleLightAt(selectU, p)' : o.lightTree ? 'rtSampleLightTree(selectU, p)' : 'rtSampleLight(selectU)'};
    if (pick.index == RT_NONE || !(pick.pmf > 0.0)) {
        return none;
    }
    if (!PT_ENV_SAMPLING && pick.index == rtSceneTable[2].z) {
        return none;
    }
    let li = rtSampleLightLi(pick.index, p, pointU);
    if (!li.valid || !(li.pdf > 0.0)) {
        return none;
    }
    let wiLocal = ptToLocal(frame, li.wi);
    let e = ${evalFn}(bp, wo, wiLocal);
    let f = e.f * abs(wiLocal.z);
    if (!(ptMax3(f) > 0.0)) {
        return none;
    }
`}    let origin = ptOffsetOriginErr(p, ptSideNormal(ng, li.wi), pe);
    var ray: RtRay;
    if (li.distance < 1.0e30) {
        let end = ptOffsetOriginScene(li.point, ptSideNormal(li.normal, -li.wi));
        ray = rtSegment(origin, end, 0.0, 0.0);
    } else {
        ray = RtRay(origin, 0.0, li.wi, PT_FAR);
    }
    let pl = ${o.secondaryRis > 0 ? 'bPmf' : 'pick.pmf'} * li.pdf;
    var w = 1.0;
    if (!li.delta) {
        w = ptMis(pl, e.pdf);
    }
    return PtwfLd(true, ${radianceOf} * f * (w ${o.secondaryRis > 0 ? '* risW' : '/ pl'}), ray${vol ? ', select(medOut, medIn, dot(li.wi, ng) < 0.0)' : ''});
}
${vol ? `
// ptSampleLdMedium of the megakernel up to the transmittance: the unoccluded contribution of a light sample at a scattering vertex inside medium \`id\` (phase function times light), and its shadow ray.
fn ptwfSampleLdMedium(p: vec3f, wo: vec3f, id: u32, pixelSeed: u32, sampleIndex: u32, vertex: u32) -> PtwfLd {
    let none = PtwfLd(false, vec3f(0.0), RtRay(vec3f(0.0), 0.0, vec3f(0.0, 0.0, 1.0), 0.0), 0u);
    let selectU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)).x;
    let pointU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_LIGHT_POINT));
    let pick = rtSampleLight(selectU);
    if (pick.index == RT_NONE || !(pick.pmf > 0.0)) {
        return none;
    }
    if (!PT_ENV_SAMPLING && pick.index == rtSceneTable[2].z) {
        return none;
    }
    let li = rtSampleLightLi(pick.index, p, pointU);
    if (!li.valid || !(li.pdf > 0.0)) {
        return none;
    }
    let ph = ${ptVolPhaseEvalExpr(o.volumes as NonNullable<typeof o.volumes>, 'id', 'dot(wo, li.wi)')};
    if (!(ph > 0.0)) {
        return none;
    }
    var ray: RtRay;
    if (li.distance < 1.0e30) {
        let end = ptOffsetOriginScene(li.point, ptSideNormal(li.normal, -li.wi));
        ray = rtSegment(p, end, 0.0, 0.0);
    } else {
        ray = RtRay(p, 0.0, li.wi, PT_FAR);
    }
    let pl = pick.pmf * li.pdf;
    var w = 1.0;
    if (!li.delta) {
        w = ptMis(pl, ph);
    }
    return PtwfLd(true, li.radiance * ph * (w / pl), ray, ${o.volumes?.mediumStack ? 'ptVolCurSt' : 'id'});
}
` : ''}
fn ptwfAddRadiance(path: u32, l: vec3f) {
    if (!(l.x == 0.0 && l.y == 0.0 && l.z == 0.0)) {
        ptAccum[path] = ptAccum[path] + vec4f(l, 0.0);
    }
}
${vo ? `
// V5.2 volume outputs: the sample's radiance collects in plane 4 (the finish kernel adds it to the beauty and squares it); orders 0-1 (emission / sky at depth <= 1, next-event light of vertex 0) also go to plane 1.
fn ptwfAddRadianceVo(path: u32, n: u32, l: vec3f, early: bool) {
    if (!(l.x == 0.0 && l.y == 0.0 && l.z == 0.0)) {
        ptAccum[4u * n + path] = ptAccum[4u * n + path] + vec4f(l, 0.0);
        if (early) {
            ptAccum[n + path] = ptAccum[n + path] + vec4f(l, 0.0);
        }
    }
}
` : ''}${emitMode ? `
// Frame mode with an emission plane (P4.5a): \`l\` = light the primary BSDF modulates (class plane, divided by its factor), \`e\` = emission that bypasses it (plane 6); \`ew\` is the part of \`e\`
// the depth-0 write already put in plane 6. The beauty gets both.
fn ptwfAddRadianceE(path: u32, n: u32, l: vec3f, e: vec3f, ew: vec3f) {
    let t = l + e;
    if (!(t.x == 0.0 && t.y == 0.0 && t.z == 0.0)) {
        ptAccum[path] = ptAccum[path] + vec4f(t, 0.0);
    }
    if (!(l.x == 0.0 && l.y == 0.0 && l.z == 0.0)) {
        ptFrameAdd(path, n, l);
    }
    let pe = e - ew;
    if (!(pe.x == 0.0 && pe.y == 0.0 && pe.z == 0.0)) {
        ptFrameAddEmit(path, n, pe);
    }
}
` : frameOut ? `
// Frame mode: \`l\` is everything this invocation gathered (it goes to the beauty); \`direct\` is the part already in the diffuse plane (the primary hit's emission, a primary
// miss's sky). The rest lands in the plane of the primary lobe's class, divided by its demodulation factor.
fn ptwfAddRadianceF(path: u32, n: u32, l: vec3f, direct: vec3f) {
    if (!(l.x == 0.0 && l.y == 0.0 && l.z == 0.0)) {
        ptAccum[path] = ptAccum[path] + vec4f(l, 0.0);
        let c = l - direct;
        if (!(c.x == 0.0 && c.y == 0.0 && c.z == 0.0)) {
            ptFrameAdd(path, n, c);
        }
    }
}
` : ''}${restir ? `
${PT_RESTIR_UNPACK_WGSL}

// ReSTIR DI (P4.2a): the first vertex's light is the final reservoir of its pixel (ptRestirLd of the megakernel up to the visibility test); the shadow kernel tests it. The region of
// the final reservoirs is in the (otherwise unused) \`up.w\` lane of the params record.
fn ptwfRestirLd(p: vec3f, pe: vec3f, ng: vec3f, frame: PtFrame, wo: vec3f, bp: PtBsdfParams, pxIndex: u32) -> PtwfLd {
    let none = PtwfLd(false, vec3f(0.0), RtRay(vec3f(0.0), 0.0, vec3f(0.0, 0.0, 1.0), 0.0));
    let r = ptRestirRes[bitcast<u32>(ptParams.up.w) + pxIndex];
    let rw = bitcast<f32>(r.z);
    if (r.x == RT_NONE || !(rw > 0.0)) {
        return none;
    }
    let li = rtSampleLightLi(r.x, p, ptRsUnpackU(r.y));
    if (!li.valid || !(li.pdf > 0.0)) {
        return none;
    }
    let wiLocal = ptToLocal(frame, li.wi);
    let f = ${evalFn}(bp, wo, wiLocal).f * abs(wiLocal.z);
    if (!(ptMax3(f) > 0.0)) {
        return none;
    }
    let origin = ptOffsetOriginErr(p, ptSideNormal(ng, li.wi), pe);
    var ray: RtRay;
    if (li.distance < 1.0e30) {
        let end = ptOffsetOriginScene(li.point, ptSideNormal(li.normal, -li.wi));
        ray = rtSegment(origin, end, 0.0, 0.0);
    } else {
        ray = RtRay(origin, 0.0, li.wi, PT_FAR);
    }
    return PtwfLd(true, li.radiance * f * (rw / li.pdf), ray);
}
` : ''}${gi ? `
${PT_RESTIR_OCT_WGSL}
// ReSTIR GI (P5 wavefront): the megakernel's shade-side read (ptRestirGiLi), its region in up.w like the DI reservoirs'.
${ptRestirGiShadeWgsl(evalFn, 'bitcast<u32>(ptParams.up.w)')}` : ''}
${wf.subgroup ? `// P3.3: the shade body only says whether the path queued a shadow ray / continues; the kernel appends once per subgroup in uniform control flow
var<private> ptwfWantShadow: bool;
var<private> ptwfWantNext: bool;

// one atomicAdd per subgroup; the lanes keep their order inside the reserved range. Returns the queue slot (valid when \`want\`).
fn ptwfAppend(want: bool, counter: u32) -> u32 {
    let one = select(0u, 1u, want);
    let rank = subgroupExclusiveAdd(one);
    let total = subgroupAdd(one);
    var base = 0u;
    if (subgroupElect()) {
        if (total > 0u) {
            base = atomicAdd(&ptwfCount[counter], total);
        }
    }
    return subgroupBroadcastFirst(base) + rank;
}

` : ''}${wf.refill ? `// the path of this thread did not continue (escaped, absorbed, depth limit, roulette): the slot starts its next sample or goes dormant
var<private> ptwfLive: bool;

fn ptwfSampleIndex(path: u32) -> u32 {
    return (u32(ptAccum[path].w) - 1u) * PTWF_LAYERS + path / (ptParams.dims.x * ptParams.dims.y);
}

fn ptwfRestart(path: u32) {
    let dims = ptParams.dims;
    let n = ptwfSlots(dims);
    let started = u32(ptAccum[path].w);
    let sampleIndex = started * PTWF_LAYERS + path / (dims.x * dims.y);
    if (sampleIndex >= dims.z) {
        ptwfState[2u * n + path].w = 0u;
        return;
    }
${wf.batch ? `    ptwfState[2u * n + path].w = 0u;
    atomicAdd(&ptwfCount[${PTWF_COUNT_IDLE}u], 1u);
` : wf.ordered ? `    ptwfStartPath(path, n, sampleIndex);
    ptAccum[path].w = f32(started + 1u);
    ptwfState[path].w = 0xffffffffu; // pending: the primary kernel appends it to the next queue in slot order
` : wf.subgroup ? `    ptwfStartPath(path, n, sampleIndex);
    ptAccum[path].w = f32(started + 1u);
    ptwfWantNext = true;
` : `    ptwfStartPath(path, n, sampleIndex);
    ptAccum[path].w = f32(started + 1u);
    let nq = (ptParams.limits.w + 1u) & 1u;
    let slot = atomicAdd(&ptwfCount[nq], 1u);
    ptwfQueue[nq * n + slot] = path;
`}}

` : ''}fn ptwfShadePath(path: u32) {
    let dims = ptParams.dims;
    let n = ptwfSlots(dims);
    let maxDepth = ptParams.limits.x;
${sd ? `    let maxVolDepth = bitcast<u32>(ptParams.forward.w);
` : ''}    let rrStart = ptParams.limits.y;
    let iter = ptParams.limits.w;
${wf.refill ? `    let sampleIndex = ptwfSampleIndex(path);
    let pixel = path % (dims.x * dims.y);
    let pixelSeed = ptPixelSeed(pixel % dims.x, pixel / dims.x, dims.w);
` : `    let sampleIndex = dims.z;
    let pixelSeed = ptPixelSeed(path % dims.x, ${fyOf(wf, 'path / dims.x')}, dims.w);
`}${bn ? `    ptBnPixel = vec2u(${pixelOf} % dims.x, ${fyOf(wf, `${pixelOf} / dims.x`)});
` : ''}
    let st = ptwfLoadPath(path, n);
${vol ? `    ptVolState = st.volState;
${o.volumes?.mediumStack ? `    let curStack = st.med;
    let curMed = ptVolTop(curStack);
    ptVolCurSt = curStack;
` : `    let curMed = st.med;
`}` : ''}${spec ? `    ptSpecBegin(ptSample2D(pixelSeed, sampleIndex, 1u).x);
    ptSpecHero = st.hero;
` : ''}    let ray = RtRay(st.origin, 0.0, st.dir, PT_FAR);
    var beta = st.beta;
    var specularBounce = st.specular;
    var depth = st.depth;
${sd ? `    var mdepth = st.mdepth;
` : ''}    var etaScale = st.etaScale;
    var prevP = st.prevP;
    var prevPdf = st.prevPdf;
${medium ? `    var sigma = st.sigma;
` : ''}${tex ? `    var cone = RtCone(st.coneWidth, st.coneSpread);
` : ''}    var radiance = vec3f(0.0);
${emitMode ? `    var fEmit = vec3f(0.0);
    var fEmitW = vec3f(0.0);
` : frameOut ? `    var fDirect = vec3f(0.0);
` : ''}${frPrior ? `    var fPrior = vec3f(0.0);
    if (depth == 0u) {
        fPrior = ptAccum[ptFrameBase(n) + 6u * n + path].xyz; // flight emission before the first vertex (intersect kernel)
    }
` : ''}${onRadiance ? `    let ptHookFlags = ptHookUpdateFlag(${hookX}, ${hookY}, sampleIndex);
` : ''}
    let h0 = ptwfHit[path];
    let h1 = ptwfHit[n + path];
    let h2 = ptwfHit[2u * n + path];
    let hit = RtHit(bitcast<f32>(h0.x), h0.y, h0.z, h1.z != 0u, bitcast<vec2f>(h1.xy), h0.w, ptwfF3(h2), 0.0);
${o.alphaMask ? `    if (h1.w != 0u) {
        return; // the intersect kernel ran out of cutout skips (PT_MASK_SKIPS): the path ends, as in the megakernel
    }
` : ''}${frVol ? `    if (depth == 1u && h2.w != 0u) {
        ptFrameBounce(path, n, bitcast<f32>(h2.w)); // the first bounce ray's first hit (intersect kernel), whatever the path does after it
    }
` : ''}${vol ? mediumVertex : ''}    if (hit.t < 0.0) {
${emitMode ? addPure('beta * ptEscaped(ray.direction, depth == 0u || specularBounce, prevPdf)', 'depth', '        ') : addRadiance('beta * ptEscaped(ray.direction, depth == 0u || specularBounce, prevPdf)', 'depth', '        ')}${emitMode ? `        if (depth == 0u) {
            ptFramePlanes(path, n, vec3f(0.0), vec3f(0.0), fEmit${frPrior ? ' + fPrior' : ''}, 0.0, false, false, vec3f(0.0), 0.0, vec3f(0.0), 0.0, vec3f(1.0), vec3f(1.0));
            fEmitW = fEmit;
        }
` : frameOut ? `        if (depth == 0u) {
            ptFramePlanes(path, n, radiance${frPrior ? ' + fPrior' : ''}, vec3f(0.0), vec3f(0.0), 0.0, false, false, vec3f(0.0), 0.0, vec3f(0.0), 0.0, vec3f(1.0), vec3f(1.0));
            fDirect = radiance;
        }
` : ''}        ${addOut};
${counters ? `        ptCountRay(path, 1u, 0u);
        ptCountEnd(path, depth, 0u);
` : ''}        return;
    }${counters ? `
    ptCountRay(path, 1u, 0u);` : ''}${aovs ? `
    var aovDone = st.aovDone;` : ''}${frameOut && !vol ? `
    if (depth == 1u) {
        ptFrameBounce(path, n, hit.t);
    }` : ''}
${vol ? `    let mv = ptVolMat(hit.material);
${o.volumes?.mediumStack ? `    let enterV = dot(ray.direction, hit.normal) < 0.0;
    let medIn = ptVolSurfIn(curStack, mv, enterV);
    let medOut = ptVolSurfOut(curStack, mv, enterV);
` : `    let medIn = select(curMed, mv.x, mv.z != 0u);
    let medOut = select(curMed, mv.y, mv.z != 0u);
`}` : ''}${lodS.decl}${tex ? `    let surf = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_SHADING_NORMAL | RT_SURF_UV | RT_SURF_TEXFRAME${aniso ? ' | RT_SURF_TANGENT' : ''});
    let coneW = rtConeAt(cone, hit.t);
    let fp = select(0.0, coneW * surf.uvDensity / max(abs(dot(hit.normal, ray.direction)), 0.001)${lodS.texBias}, PT_TEX_CONE);
${o.texFilter?.aniso ? `    rtTexSetFootprint(coneW${lodS.texBias}, hit.normal, ray.direction, surf.dpdu, surf.dpdv);
` : ''}    let mat = ${spec ? 'ptSpecMaterial(' : ''}${o.mtlx ? 'ptMtlxApply(' : ''}rtApplyMaterialTextures(rtMaterial(hit.material), surf.uv, fp)${o.mtlx ? ', hit.material, surf.uv, surf.position, surf.shadingNormal, surf.tangent.xyz, fp)' : ''}${spec ? ', hit.material)' : ''};
    var shadingN = surf.shadingNormal;
    if (mat.normalTexture != RT_TEXTURE_NONE) {
        let nr = rtTexRecord(mat.normalTexture);
        shadingN = rtApplyNormalMap(surf.shadingNormal, surf.tangent, rtTexSampleRecord(nr, surf.uv, rtTexLodOf(nr, fp)).xyz);
    }${o.mtlxNormal ? `
    let mxN = ptMtlxNormal(hit.material, surf.uv, surf.position, surf.shadingNormal, surf.tangent.xyz, fp);
    if (mxN.w > 0.0) {
        shadingN = rtApplyNormalMap(surf.shadingNormal, surf.tangent, mxN.xyz);
    }` : ''}` : `    let surf = rtSurface(hit, ray, RT_SURF_POSITION | RT_SURF_SHADING_NORMAL${aniso ? ' | RT_SURF_TANGENT' : ''});
    let mat = ${spec ? 'ptSpecMaterial(rtMaterial(hit.material), hit.material)' : 'rtMaterial(hit.material)'};`}
${medium ? `    beta = beta * exp(-sigma * hit.t);
` : ''}${spec?.dispersion ? `    if (ptSpecDisp) {
        ptSpecDisp = false;
        if (!ptSpecHero) {
            ptSpecHero = true;
            beta = beta * vec3f(3.0, 0.0, 0.0);
        }
    }
` : ''}
${hooks ? `    var hookEmitted = vec3f(0.0);
` : ''}    if (mat.emissionLuminance > 0.0 && (hit.frontFace || mat.emissionTwoSided)) {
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
${emitMode ? addPure('beta * mat.emissionColor * w', 'depth', '        ') : addRadiance('beta * mat.emissionColor * w', 'depth', '        ')}${frameOut && !emitMode ? `        if (depth == 0u) {
            fDirect = beta * mat.emissionColor * w;
        }
` : ''}${hooks ? `        hookEmitted = beta * mat.emissionColor * w;
` : ''}    }

${dtr ? `    ptDt = ptMaterialDiffTrans(hit.material);
` : ''}${drr ? `    ptDr = ptMaterialDiffRough(hit.material);
` : ''}${wbDecl}${lodS.bsdf(mixU, shadingNormal, true) ?? `    let bp = ptBsdfFromMaterial(mat${mats ? `, ${mixU}${wbOn ? ', wbU' : ''}` : ''});
`}${film ? `    ptFilm = select(vec3f(0.0), ptMaterialFilm(hit.material), ${wbOn ? '!ptWbCoat(mat, wbU) && !ptWbTrans(mat, wbU)' : 'mat.coatWeight <= 0.5 && mat.transmissionWeight <= 0.5'}${dtr ? ' && ptDt.x <= 0.0' : ''}${lodS.and});
` : ''}${fuzz ? `    ptFuzzW = ${lodS.fuzzW};
    ptFuzzC = vec4f(mat.sheenColor, mat.sheenRoughness);
` : ''}${aovs ? `    if (depth == 0u) {
        ptAovPrimary(path, n, -dot(surf.position - ptParams.origin.xyz, normalize(ptParams.forward.xyz)));
    }
    if (!aovDone && !ptBsdfIsDelta(bp)) {
        aovDone = true;
        ptAovGuide(path, n, ptAovAlbedo(mat), ${shadingNormal});
    }
` : ''}${emitMode ? `    if (depth == 0u) {
        ptFramePlanes(path, n, vec3f(0.0), vec3f(0.0), fEmit${frPrior ? ' + fPrior' : ''}, 0.0, true, bp.kind == PT_BSDF_CONDUCTOR || bp.kind == PT_BSDF_DIELECTRIC, ${shadingNormal}, -dot(surf.position - ptParams.origin.xyz, normalize(ptParams.forward.xyz)), ptFrameMotion(surf.position), mat.specularRoughness, ptAovAlbedo(mat), ptAovSpecular(mat));
        fEmitW = fEmit;
    }
` : frameOut ? `    if (depth == 0u) {
        ptFramePlanes(path, n, fDirect${frPrior ? ' + fPrior' : ''}, fDirect, vec3f(0.0), 0.0, true, bp.kind == PT_BSDF_CONDUCTOR || bp.kind == PT_BSDF_DIELECTRIC, ${shadingNormal}, -dot(surf.position - ptParams.origin.xyz, normalize(ptParams.forward.xyz)), ptFrameMotion(surf.position), mat.specularRoughness, ptAovAlbedo(mat), ptAovSpecular(mat));
    }
` : ''}    if (${black} || ${sd ? '(depth - mdepth)' : 'depth'} >= maxDepth) {
        ${addOut};
${counters ? `        ptCountEnd(path, depth, select(2u, 1u, ${black}));
` : ''}        return;
    }
    let vertex = depth;
    depth += 1u;
${layered ? `    ptLayerSeed = pixelSeed ^ (sampleIndex * 2654435761u) ^ (vertex * 2246822519u);
` : ''}
${aniso ? `    var frame = ptFrameFromNormal(${shadingNormal});
    if (bp.kind == PT_BSDF_CONDUCTOR && mat.specularAnisotropy > 0.0${lodS.and}) {
        frame = ptFrameFromTangent(${shadingNormal}, surf.vertexTangent, mat.anisotropyRotation * 6.283185307179586);
    }
` : `    let frame = ptFrameFromNormal(${shadingNormal});
`}    let wo = ptToLocal(frame, -ray.direction);
    if (PT_NEE && ${fuzz ? '(!ptBsdfIsDelta(bp) || ptFuzzActive(wo.z))' : '!ptBsdfIsDelta(bp)'}) {
${restir ? `        var ld: PtwfLd;
        if (vertex == 0u) {
            ld = ptwfRestirLd(surf.position, surf.positionError, hit.normal, frame, wo, bp, ${pixelOf});
        } else {
            ld = ptwfSampleLd(surf.position, surf.positionError, hit.normal, frame, wo, bp, pixelSeed, sampleIndex, vertex);
        }
` : `        let ld = ptwfSampleLd(surf.position, surf.positionError, hit.normal, frame, wo, bp, pixelSeed, sampleIndex, vertex${vol ? ', medIn, medOut' : ''});
`}        if (ld.valid) {
${shadowQueue('            ')}        }
    }
${gi ? `    if (vertex == 0u && !ptBsdfIsDelta(bp)) {
        // ReSTIR GI: the final reservoir stands for everything after this vertex (the megakernel's 2-bounce estimate); the DI term queued above is the direct light.
        radiance += ${tame('beta * ptRestirGiLi(surf.position, frame, wo, bp, ' + pixelOf + ')', '1u')};
${frameOut ? `        ptFrameBounce(path, n, ptGiDist);
` : ''}        ${addOut};
${end(7)}        return;
    }
` : ''}${hooks ? `    let hv = ${ptHookVertexExpr({ x: hookX, y: hookY, pixel: hookPixel, sampleIndex: 'sampleIndex' }, hooks)};
    if (ptOnVertex(hv) == PT_HOOK_TERMINATE) {
${addRadiance('beta * ptTerminate(hv)', 'vertex + 1u', '        ', 'vertex')}        ${addOut};
${counters ? `        ptCountEnd(path, depth, 4u);
` : ''}        return;
    }
` : ''}
    let dirU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_BSDF_DIRECTION));
    let compU = ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)).y;
    let s = ${sampleFn}(bp, wo, vec3f(compU, dirU.x, dirU.y));
    if (s.flags == 0u || !(s.pdf > 0.0)) {
        ${addOut};
${end(5)}        return;
    }
    beta = beta * s.f * (abs(s.wi.z) / s.pdf);
    specularBounce = (s.flags & PT_FLAG_DELTA) != 0u;
${emitMode && o.frameEmission === 'mirror' ? `    let nextImpure = !ptFramePureNext(!st.impure, specularBounce, bp.kind);
` : ''}${tex ? (o.texFilter?.curvature ? `    var coneAdd = PT_CONE_DIFFUSE_SPREAD;
    if (specularBounce) {
        coneAdd = ${ptConeCurvatureAdd('s.flags')};
    }
    cone = RtCone(coneW, max(cone.spread + coneAdd, 0.0));
` : `    cone = RtCone(coneW, cone.spread + select(PT_CONE_DIFFUSE_SPREAD, 0.0, specularBounce));
`) : ''}    if ((s.flags & PT_FLAG_TRANSMISSION) != 0u) {
        etaScale = etaScale * s.etap * s.etap;
${medium ? `        sigma = select(vec3f(0.0), ptMediumSigma(mat), wo.z > 0.0);
` : ''}    }
    prevPdf = ${restir ? 'select(s.pdf, 0.0, vertex == 0u)' : 's.pdf'};${stochastic ? `
    if ((s.flags & PT_FLAG_PROPORTIONAL) != 0u) {
        prevPdf = ptLayeredPdf(ptLayeredOf(bp), wo, s.wi, ptLayerSeed);
    }` : ''}
    prevP = surf.position;
    let wiWorld = ptFromLocal(frame, s.wi);
    let nextOrigin = ptOffsetOriginErr(surf.position, ptSideNormal(hit.normal, wiWorld), surf.positionError);

${ptCutoffWgsl(o.throughputCutoff, '    ', `        ${addOut};\n${counters ? '        ptCountEnd(path, depth, 3u);\n' : ''}        return;`)}    if (rrStart > 0u && depth >= rrStart) {
        let rrBeta = beta * etaScale;
        let m = ptMax3(rrBeta);
        if (m < 1.0) {
            let q = max(0.0, 1.0 - m);
            if (ptSample2D(pixelSeed, sampleIndex, ptVertexPair(vertex, PT_SLOT_RR)).x < q) {
                ${addOut};
${counters ? `                ptCountEnd(path, depth, 3u);
` : ''}                return;
            }
            beta = beta / (1.0 - q);
        }
    }

    ${addOut};
${wf.refill ? `    ptwfLive = true;
` : ''}    var next: PtwfPath;
    next.origin = nextOrigin;
    next.prevPdf = prevPdf;
    next.dir = wiWorld;
    next.etaScale = etaScale;
    next.beta = beta;
    next.depth = depth;
${sd ? `    next.mdepth = mdepth;
` : ''}    next.specular = specularBounce;
    next.prevP = prevP;
    next.sigma = ${medium ? 'sigma' : 'vec3f(0.0)'};
    next.coneWidth = ${tex ? 'cone.width' : '0.0'};
    next.coneSpread = ${tex ? 'cone.spread' : '0.0'};
${vol ? `    next.volState = ptVolState;
    next.med = select(medOut, medIn, dot(wiWorld, hit.normal) < 0.0);
    next.skips = st.skips;
` : ''}${spec ? `    next.hero = ptSpecHero;
` : ''}${aovs ? `    next.aovDone = aovDone;
` : ''}${emitMode && o.frameEmission === 'mirror' ? `    next.impure = nextImpure;
` : ''}    ptwfStorePath(path, n, next);
${wf.subgroup ? `    ptwfWantNext = true;
` : `    let nq = (iter + 1u) & 1u;
    let slot = atomicAdd(&ptwfCount[nq], 1u);
    ptwfQueue[nq * n + slot] = path;
`}}

@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfShade(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    ${qDecl(wf)}
    let slot = ptwfSlot(wid, li);
${wf.subgroup ? ptwfShadeEntrySubgroup(wf) : `    if (slot >= atomicLoad(&ptwfCount[${qc(wf)}])) {
        return;
    }
    let n = ptwfSlots(ptParams.dims);
${wf.refill ? `    ptwfLive = false;
    let path = ptwfQueue[${qr(wf)} * n + slot];
${wf.lodGate ? `    if (${ptwfGateTest(wf, `(ptwfState[2u * n + path].w & 0x1fffffffu)`, true)}) {
        return;
    }
` : ''}    ptwfShadePath(path);
    if (!ptwfLive) {
        ptwfRestart(path);
    }
${wf.lodGate?.role === 'first' ? `    ptwfQueue[q * n + slot] = PTWF_CONSUMED;
` : ''}` : `    ptwfShadePath(ptwfQueue[${qr(wf)} * n + slot]);
`}`}}
`;
}

/**
 * R1b gate: the test that is true for a queue entry this shade kernel must skip (\`skip\`), or must process. The class is the path's depth when the
 * kernel starts: the FIRST kernel (depth < N) runs before the SECOND (depth >= N) over the same queue and may raise a depth past N (or restart a slot at 0),
 * so it overwrites each entry it consumed with \`PTWF_CONSUMED\` and the second kernel skips those, instead of reading a changed state.
 */
function ptwfGateTest(wf: PtwfConfig, depthExpr: string, skip: boolean): string {
  const g = wf.lodGate as { role: 'first' | 'second'; depth: number };
  const first = g.role === 'first';
  // keep: first -> depth < D, second -> depth >= D (and not consumed)
  if (skip) return `path == PTWF_CONSUMED || ${depthExpr} ${first ? '>=' : '<'} ${g.depth}u`;
  return `path != PTWF_CONSUMED && ${depthExpr} ${first ? '<' : '>='} ${g.depth}u`;
}

/** The shade entry point of the subgroup-append variant (P3.3): no early return before the ballots (they need uniform control flow), the appends sit after the shade body. */
function ptwfShadeEntrySubgroup(wf: PtwfConfig): string {
  return `    let n = ptwfSlots(ptParams.dims);
    var path = 0u;
    var go = false;
    ptwfWantShadow = false;
    ptwfWantNext = false;
${wf.refill ? `    ptwfLive = false;
` : ''}    if (slot < atomicLoad(&ptwfCount[${qc(wf)}])) {
        path = ptwfQueue[${qr(wf)} * n + slot];
        go = ${wf.lodGate ? ptwfGateTest(wf, '(ptwfState[2u * n + path].w & 0x1fffffffu)', false) : 'true'};
    }
    if (go) {
        ptwfShadePath(path);
${wf.refill ? `        if (!ptwfLive) {
            ptwfRestart(path);
        }
${wf.lodGate?.role === 'first' ? `        ptwfQueue[q * n + slot] = PTWF_CONSUMED;
` : ''}` : ''}    }
    let ss = ptwfAppend(ptwfWantShadow, 2u + (iter & 1u));
    if (ptwfWantShadow) {
        ptwfQueue[2u * n + ss] = path;
    }
    let nq = (iter + 1u) & 1u;
    let ns = ptwfAppend(ptwfWantNext, nq);
    if (ptwfWantNext) {
        ptwfQueue[nq * n + ns] = path;
    }
`;
}

/** Buckets of the block sort keys (the key is `< PTWF_SORT_KEYS`; the sentinel of an empty lane is `PTWF_SORT_KEYS`). */
export const PTWF_SORT_KEYS = 16;

/**
 * Block-wise counting sort of the queue (P3.4, no global payload sort: spec section 5). One workgroup takes one 64-entry block of a queue, computes a small key per
 * entry, and writes the entries back into the SAME block ordered by key (stable inside a key: an entry's new position = the entries with a smaller key + the earlier
 * entries of its own key, found by one pass over the 64 keys in shared memory). Coherence it buys: the 32 lanes of a subgroup mostly hold one key, so shade runs
 * one material per subgroup (`kind: 'hit'`, key = miss / material id mod 15, from the hit record) and the next intersect traces one direction octant per
 * subgroup (`kind: 'ray'`, key = sign bits of the ray direction, from the path state). Each queue entry is read once before the barrier and written once after it,
 * so the in-place rewrite is safe, and no counter changes: only the order inside a block.
 *
 * 'hit' sorts `Q[iter & 1]` (dispatched between intersect and shade of an iteration with that iteration's args); 'ray' sorts `Q[(iter + 1) & 1]`, the queue shade just filled
 * (dispatched after the args kernel, whose main args are that queue's count).
 */
export function ptwfSortWgsl(kind: 'hit' | 'ray', wf: PtwfConfig = PTWF_PLAIN): string {
  const hit = kind === 'hit';
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(hit ? ['params', 'hit', 'count', 'queue'] : ['params', 'state', 'count', 'queue'])}
${commonWgsl(wf)}
var<workgroup> ptwfKeys: array<u32, ${PTWF_WORKGROUP}>;

@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfSort(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let iter = ptParams.limits.w;
    let q = ${hit ? 'iter & 1u' : '(iter + 1u) & 1u'};
    let count = atomicLoad(&ptwfCount[q]);
    let first = (wid.y * PTWF_STRIDE + wid.x) * PTWF_WG;
    let n = ptwfSlots(ptParams.dims);
    let slot = first + li;
    let valid = slot < count;
    var path = 0u;
    var key = ${PTWF_SORT_KEYS}u;
    if (valid) {
        path = ptwfQueue[q * n + slot];
${hit ? `        let h = ptwfHit[path];
        key = select(1u + h.w % 15u, 0u, bitcast<f32>(h.x) < 0.0);
` : `        let d = ptwfF3(ptwfState[n + path]);
        key = select(0u, 1u, d.x < 0.0) | select(0u, 2u, d.y < 0.0) | select(0u, 4u, d.z < 0.0);
`}    }
    ptwfKeys[li] = key;
    workgroupBarrier();
    if (valid) {
        var pos = 0u;
        for (var j = 0u; j < PTWF_WG; j++) {
            let k = ptwfKeys[j];
            pos += select(0u, 1u, k < key || (k == key && j < li));
        }
        ptwfQueue[q * n + first + pos] = path;
    }
}
`;
}

/**
 * Primary kernel of 'ordered' refill (P3.10): appends the slots the shade kernel restarted this iteration (state word 0.w == 0xffffffff, a NaN pattern a real pdf never
 * has) to the next queue IN SLOT ORDER: one workgroup per 64 slots, a serial exclusive scan of the 64 flags in shared memory, one `atomicAdd` per workgroup for the range,
 * so a block of restarted primary rays stays contiguous and in pixel order (inline refill's per-thread `atomicAdd` scatters them: V87). Direct dispatch over all slots.
 */
export function ptwfPrimaryWgsl(wf: PtwfConfig = PTWF_PLAIN): string {
  return /* wgsl */ `
${PT_PARAMS_WGSL}
${bindings(['params', 'state', 'count', 'queue'])}
${commonWgsl(wf)}
var<workgroup> ptwfFlag: array<u32, ${PTWF_WORKGROUP}>;
var<workgroup> ptwfRank: array<u32, ${PTWF_WORKGROUP}>;
var<workgroup> ptwfBase: u32;

@compute @workgroup_size(${PTWF_WORKGROUP})
fn ptwfPrimary(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let n = ptwfSlots(ptParams.dims);
    let slot = ptwfSlot(wid, li);
    var flag = 0u;
    if (slot < n && ptwfState[slot].w == 0xffffffffu) {
        flag = 1u;
        ptwfState[slot].w = 0u; // prevPdf of a primary ray
    }
    ptwfFlag[li] = flag;
    workgroupBarrier();
    if (li == 0u) {
        var total = 0u;
        for (var i = 0u; i < PTWF_WG; i++) {
            ptwfRank[i] = total;
            total += ptwfFlag[i];
        }
        ptwfBase = 0u;
        if (total > 0u) {
            ptwfBase = atomicAdd(&ptwfCount[${wf.primaryQueue ? `${PTWF_COUNT_PRIMARY}u + ((ptParams.limits.w + 1u) & 1u)` : '(ptParams.limits.w + 1u) & 1u'}], total);
        }
    }
    workgroupBarrier();
    if (flag == 1u) {
        let nq = ${wf.primaryQueue ? `${PTWF_QUEUE_REGION_PRIMARY}u + ((ptParams.limits.w + 1u) & 1u)` : '(ptParams.limits.w + 1u) & 1u'};
        ptwfQueue[nq * n + ptwfBase + ptwfRank[li]] = slot;
    }
}
`;
}
