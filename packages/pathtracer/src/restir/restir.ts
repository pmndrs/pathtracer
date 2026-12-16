/**
 * Host side of ReSTIR DI (P4): the four pre-passes (G-buffer, initial candidates, temporal, spatial) that `PtMegakernel` runs before each
 * shade dispatch when `integrator.restir` is set. One `encodeFrame` = one frame = one sample of the progressive accumulation.
 *
 * Previous-frame reprojection (P4.2e) uses the previous camera the MEGAKERNEL owns: the one `setPrevCamera` / `nextFrame` set (the real-time mode's, the one the frame
 * planes' motion vectors project through), else the camera of the last encoded frame (a static scene, a moving camera). There is no copy of it in here
 * (DIVERGES V130 -> V170): `encodeFrame` takes it as an argument.
 *
 * Inputs the passes share with the shade kernel (P4.2c, P4.2e): the V-buffer texture (`primary: 'vbuffer'`: the G-buffer pass resolves it instead of tracing the camera
 * ray), the blue-noise texture (`sampler: 'bluenoise'`: the G-buffer pass draws the same jitter pair as the shade pass) and the layered-albedo correction texture.
 * `setInputs` hands the views over; the megakernel does it before every encode.
 */
import { DEFAULT_SCENE_PACKING, rtCreateComputePipelineAsync, rtModuleWgsl, rtApplyScenePacking, rtSceneCopyLayoutEntries, rtTransformWgsl, rtUsesResourceTable, rtWalkEntries, withBindings, type Caps, type RtTripLog, type RtWgslBuild } from '@pmndrs/raytracer';
import { PT_TRIP_LOG_BYTES, ptCheckStorageBuffers, ptDecodeTripLog, ptTripFlushWgsl, ptTripLogDeclWgsl } from '../integrator/trip-log.ts';
import { ptCameraBasis, type PtCameraBasis, type PtLookAtCamera } from '../integrator/camera.ts';
import { PT_BLUENOISE_BINDING } from '../integrator/dimensions.ts';
import { PT_WORKGROUP, resolveIntegratorOptions } from '../integrator/integrator-wgsl.ts';
import { ptRaytracerModuleOptions, ptShadingModulesWgsl, type PtMegakernelOptions } from '../integrator/megakernel.ts';
import { PT_VBUFFER_BINDING, ptVbufferWgsl } from '../integrator/vbuffer.ts';
import { PT_LAYER_CORR_BINDING, ptLayerCorrLayoutEntry, ptLayerCorrNeedsTexture } from '../bsdf/layered-correction.ts';
import { PT_RESTIR_GI_BINDING, PT_RESTIR_GI_ENTRIES, PT_RESTIR_GI_VEC4, ptRestirGiUnsupported, type ResolvedRestirGiOptions } from './restir-gi-wgsl.ts';
import { PT_RESTIR_BINDING, PT_RESTIR_TRIP_BINDING, PT_RESTIR_ENTRIES, PT_RESTIR_FLAG, PT_RESTIR_PARAMS_BYTES, PT_RESTIR_REGION, PT_RESTIR_REGIONS, ptRestirGbufBytes, ptRestirWgsl, resolveRestirOptions, type ResolvedRestirOptions } from './restir-wgsl.ts';

const STORAGE = 0x80;
const COPY_DST = 0x8;
const MAP_READ = 0x1;
const COPY_SRC = 0x4;
const UNIFORM = 0x40;
const COMPUTE = 0x4;

/** Records in the params ring (4 passes per frame): enough for 256 frames outstanding. */
export const PT_RESTIR_PARAM_SLOTS = 1024;

type BuildOptions = Pick<PtMegakernelOptions, 'format' | 'layout' | 'integrator' | 'textures' | 'scenePacking' | 'minify' | 'prune' | 'shortenNames'>;

/**
 * Why this kernel cannot run ReSTIR DI (null = it can). Supported since P4.2b: textured scenes (material lookups at the stored footprint, normal maps, alpha MASK primaries),
 * OpenPBR mode with the deterministic lobes (legacy and OpenPBR `thin`, `mix`, `layered` with `layering: 'albedo'`), `primary: 'vbuffer'` and `sampler: 'bluenoise'`.
 */
export function ptRestirUnsupported(options: Pick<PtMegakernelOptions, 'integrator' | 'textures'> & Partial<Pick<PtMegakernelOptions, 'layout'>>): string | null {
  const o = resolveIntegratorOptions({ ...options.integrator, ...(options.textures ? { textures: true } : {}) });
  if (!o.restir) return 'integrator.restir is not set';
  if (o.cameraJitter === 'engine') return "integrator.cameraJitter 'engine' is not supported with ReSTIR (the G-buffer pass draws its own camera jitter)";
  if (!o.nee) return 'ReSTIR DI replaces next-event estimation at the first vertex: integrator.nee must be on';
  if (o.hooks) return 'path hooks are not supported with ReSTIR yet';
  if (o.texturedEmitters) return 'textured emitters (integrator.texturedEmitters) are not supported with ReSTIR (the target reads a constant light radiance)';
  if (o.punctual) return 'point and spot lights (integrator.punctual) are not supported with ReSTIR: a reservoir sample is (light, u) and a delta light has no u to reuse (use next-event estimation, or drop the lights)';
  if (o.texFilter) return 'integrator.textureFilter (curvature spread, anisotropic footprints; tex-lod) is not supported with ReSTIR yet (the passes carry the isotropic cone only)';
  if (options.textures?.uvSets) return 'textures that read a second uv set (texCoord 1, P1.4c1) are not supported with ReSTIR yet (the G-buffer stores one uv per pixel)';
  const m = o.materials;
  if (m) {
    if (m.features.aniso) return 'anisotropic materials are not supported with ReSTIR yet (the target would need the tangent frame of the first vertex)';
    if (m.features.fuzz) return 'fuzz materials are not supported with ReSTIR yet (the target would need the fuzz lobe state)';
    if (m.features.thinFilm) return 'thin-film materials are not supported with ReSTIR yet';
    if (m.features.diffRough || m.features.coatColor || m.features.f82) return 'rough diffuse bases, coat colour and the F82 metal Fresnel (S12) are not supported with ReSTIR yet (the G-buffer pass does not read their per-vertex state)';
    if (m.features.diffTrans) return 'diffuse-transmission materials (subsurface weight) are not supported with ReSTIR yet (the G-buffer pass does not carry the transmittance)';
    if (m.features.layered && (m.layered?.layering ?? 'albedo') === 'stochastic') return "stochastic layering is not supported with ReSTIR (its f is a random walk: the target must be deterministic); use layering: 'albedo'";
    if (o.lod !== 'off' && o.lodDepth === 0) return 'materialLodDepth 0 reduces the first vertex: not supported with ReSTIR';
  }
  if (o.restirGi) {
    const gi = ptRestirGiUnsupported(o);
    if (gi) return gi;
  }
  if (o.restirShared && options.layout && !options.layout.positions) return 'restir.sharedHit resolves the primary hit from barycentrics: the scene copy needs surface positions (layout.positions)';
  return null;
}

/**
 * The module of the four DI passes (what `PtRestirPasses.create` compiles); with `part: 'gi'` the module of the three GI passes (P5): the same text with the DI entry points
 * left out, so pruning keeps only what the GI passes reach and each module stays under the ~50 KB class (one module with all seven entries was 53 KB).
 */
export function ptRestirBuild(caps: Caps, options: BuildOptions, part: 'di' | 'gi' = 'di'): RtWgslBuild {
  const why = ptRestirUnsupported(options);
  if (why) throw new Error(`ptRestirBuild: ${why}`);
  const { integratorOptions, parts } = ptShadingModulesWgsl(options);
  const resolved = resolveIntegratorOptions(integratorOptions);
  const raytracer = rtModuleWgsl(caps, ptRaytracerModuleOptions(options));
  const entries: readonly string[] = part === 'gi' ? PT_RESTIR_GI_ENTRIES : PT_RESTIR_ENTRIES;
  const passes = ptRestirWgsl(integratorOptions, part);
  // P1.13a: with `walkTripBudget` every entry flushes its invocation's walk trips once, after the body (the log is one more storage binding of the passes' group 2).
  const trip = resolved.walkTripBudget !== null;
  const ours = [...parts, ...(resolved.primary === 'vbuffer' ? [ptVbufferWgsl()] : []), trip ? ptRestirTripWgsl(passes, entries) : passes].join('\n');
  const { code, map } = rtTransformWgsl(`${raytracer}\n${rtApplyScenePacking(ours, options.scenePacking ?? DEFAULT_SCENE_PACKING)}`, { prune: options.prune, shorten: options.shortenNames, minify: options.minify, keep: part === 'gi' ? [...PT_RESTIR_GI_ENTRIES] : [...PT_RESTIR_ENTRIES] });
  return { code, map };
}

/**
 * P1.13a: the passes' source with the trip log and a wrapper per entry: `fn name(id)` becomes `nameBody(id)` and a new entry runs it, then `ptTripFlush(pixel)`.
 * Entries the text lacks (the DI entries in a GI-only module) are skipped; one that is there with another header throws.
 */
function ptRestirTripWgsl(passes: string, entries: readonly string[]): string {
  let code = passes;
  let wrappers = '';
  for (const name of entries) {
    const head = `@compute @workgroup_size(8, 8)\nfn ${name}(@builtin(global_invocation_id) id: vec3u) {`;
    const parts = code.split(head);
    if (parts.length === 1) continue;
    if (parts.length !== 2) throw new Error(`ptRestirTripWgsl: ${name} appears more than once`);
    code = parts.join(`fn ${name}Body(id: vec3u) {`);
    wrappers += `${head}\n    ${name}Body(id);\n    ptTripFlush(id.y * ptRsParams.dims.x + id.x);\n}\n`;
  }
  if (!wrappers) throw new Error('ptRestirTripWgsl: no pass entry point found (the passes text changed shape)');
  return `${code}\n${ptTripLogDeclWgsl(2, PT_RESTIR_TRIP_BINDING)}\n${ptTripFlushWgsl('ptTripLog', 0)}\n${wrappers}`;
}

export interface PtRestirStats {
  /** Bytes of G-buffer + reservoirs (+ the shared hit buffer) at the current film size. */
  bytes: number;
  /** Of which the two G-buffer frames. */
  gbufBytes: number;
}

/** What the megakernel hands the passes for one frame. */
export interface PtRestirFrame {
  /** Current camera. */
  camera: PtLookAtCamera;
  /** Previous camera, null = no history for this frame. */
  prev: PtLookAtCamera | null;
  seed: number;
  /** Frame (sample) index, the sampler's. */
  frame: number;
  /** `PtLimits.textureConeScale` (textured scenes). */
  coneScale: number;
  /** `primary: 'vbuffer'`: the frame's sub-pixel offset in pixels, 0 = centre. */
  jitter: readonly [number, number];
}

/** Textures the passes bind next to their own buffers. */
export interface PtRestirInputs {
  blueNoise?: GPUTextureView | null;
  vbuffer?: GPUTextureView | null;
  layerCorrection?: GPUTextureView | null;
}

export class PtRestirPasses {
  readonly settings: ResolvedRestirOptions;
  readonly wgslBytes: number;
  /** Bytes of the GI module (0 without `restir.gi`). */
  readonly giWgslBytes: number;
  private readonly device: GPUDevice;
  private readonly pipelines: Record<string, GPUComputePipeline>;
  /** GI settings (null: DI only). */
  readonly gi: ResolvedRestirGiOptions | null;
  private readonly ioLayout: GPUBindGroupLayout;
  private readonly paramsBuffer: GPUBuffer;
  private readonly slotBytes: number;
  private readonly integrator: NonNullable<PtMegakernelOptions['integrator']>;
  private readonly shared: boolean;
  private readonly wantBlue: boolean;
  private readonly wantVbuffer: boolean;
  private readonly wantCorr: boolean;
  /** P1.13a (`integrator.walkTripBudget`): the passes' own walk trip log (group 2 binding `PT_RESTIR_TRIP_BINDING`), zero = empty; the owning kernel's `readTripLog` adds it in. */
  private readonly tripLog: GPUBuffer | null;
  private slot = 0;
  private ioGroup: GPUBindGroup | null = null;
  private inputs: PtRestirInputs = {};
  private gbuf: GPUBuffer | null = null;
  /** The reservoirs (4 regions, `PT_RESTIR_REGION`). The shade pass binds the whole buffer and picks its region through `ptParams.limits.w`. */
  reservoirs: GPUBuffer | null = null;
  /** ReSTIR GI reservoirs (4 regions, `PT_RESTIR_GI_VEC4` vec4u per pixel each); null without `restir.gi`. The shade pass binds the whole buffer. */
  giReservoirs: GPUBuffer | null = null;
  /** `sharedHit`: one V-buffer texel (`rgba32uint` words, `vbuffer.ts`) per pixel, the primary hit of the frame the G-buffer pass traced; the shade pass resolves it. */
  hitBuffer: GPUBuffer | null = null;
  private width = 0;
  private height = 0;
  /** Frames encoded since `reset` (parity picks the ping-pong halves). */
  frame = 0;
  /** Per-pass switches the check pages flip without rebuilding (all runtime). */
  overrides: Partial<Pick<ResolvedRestirOptions, 'temporal' | 'spatial' | 'candidates'>> = {};
  /** The same for the GI passes (`giSpatial` 0 = off). */
  giOverrides: { temporal?: boolean; spatial?: number } = {};

  private constructor(device: GPUDevice, settings: ResolvedRestirOptions, pipelines: PtRestirPasses['pipelines'], gi: ResolvedRestirGiOptions | null, ioLayout: GPUBindGroupLayout, wgslBytes: number, giWgslBytes: number, integrator: NonNullable<PtMegakernelOptions['integrator']>, flags: { shared: boolean; blue: boolean; vbuffer: boolean; corr: boolean }) {
    this.device = device;
    this.settings = settings;
    this.pipelines = pipelines;
    this.gi = gi;
    this.ioLayout = ioLayout;
    this.wgslBytes = wgslBytes;
    this.giWgslBytes = giWgslBytes;
    this.integrator = integrator;
    this.shared = flags.shared;
    this.wantBlue = flags.blue;
    this.wantVbuffer = flags.vbuffer;
    this.wantCorr = flags.corr;
    this.slotBytes = Math.max(PT_RESTIR_PARAMS_BYTES, device.limits.minUniformBufferOffsetAlignment);
    this.paramsBuffer = device.createBuffer({ label: 'pt restir params', size: this.slotBytes * PT_RESTIR_PARAM_SLOTS, usage: UNIFORM | COPY_DST });
    this.tripLog = integrator.walkTripBudget != null ? device.createBuffer({ label: 'pt restir walk trip log', size: PT_TRIP_LOG_BYTES, usage: STORAGE | COPY_SRC | COPY_DST }) : null;
  }

  static async create(device: GPUDevice, caps: Caps, options: BuildOptions & { label?: string }, walkLayout: GPUBindGroupLayout, sceneLayout: GPUBindGroupLayout): Promise<PtRestirPasses> {
    const label = `${options.label ?? 'pt'} restir`;
    const { code, map } = ptRestirBuild(caps, options);
    const resolved = resolveIntegratorOptions({ ...options.integrator, ...(options.textures ? { textures: true } : {}) });
    const flags = {
      shared: resolved.restirShared,
      blue: resolved.sampler === 'bluenoise',
      vbuffer: resolved.primary === 'vbuffer',
      corr: !!resolved.materials?.features.layered && ptLayerCorrNeedsTexture(resolved.materials.layered),
    };
    const ioEntries: GPUBindGroupLayoutEntry[] = [
        { binding: PT_RESTIR_BINDING.params, visibility: COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: PT_RESTIR_PARAMS_BYTES } },
        { binding: PT_RESTIR_BINDING.gbuf, visibility: COMPUTE, buffer: { type: 'storage' } },
        { binding: PT_RESTIR_BINDING.reservoirs, visibility: COMPUTE, buffer: { type: 'storage' } },
        ...(resolved.restirGi ? [{ binding: PT_RESTIR_GI_BINDING, visibility: COMPUTE, buffer: { type: 'storage' as const } }] : []),
        ...(flags.shared ? [{ binding: PT_RESTIR_BINDING.hit, visibility: COMPUTE, buffer: { type: 'storage' as const } }] : []),
        ...(flags.vbuffer ? [{ binding: PT_VBUFFER_BINDING, visibility: COMPUTE, texture: { sampleType: 'uint' as const, viewDimension: '2d' as const } }] : []),
        ...(flags.corr ? [ptLayerCorrLayoutEntry()] : []),
        ...(flags.blue ? [{ binding: PT_BLUENOISE_BINDING, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' as const, viewDimension: '2d' as const } }] : []),
        ...(resolved.walkTripBudget !== null ? [{ binding: PT_RESTIR_TRIP_BINDING, visibility: COMPUTE, buffer: { type: 'storage' as const } }] : []),
    ];
    if (resolved.walkTripBudget !== null) ptCheckStorageBuffers(`${label} passes`, [withBindings(rtWalkEntries(options.format)), rtSceneCopyLayoutEntries(0, options.textures, options.scenePacking), ioEntries], "use scenePacking 'packed'");
    const ioLayout = device.createBindGroupLayout({ label: `${label} io`, entries: ioEntries });
    // P1.4c2b: the passes read the scene copy's textures (G-buffer uv, cutouts) through the table the scheduler sets on the pass, like the shade kernel.
    const layout = device.createPipelineLayout({ bindGroupLayouts: [walkLayout, sceneLayout, ioLayout], ...(rtUsesResourceTable(options.textures) ? { usesResourceTable: true } : {}) } as GPUPipelineLayoutDescriptor);
    const giBuild = resolved.restirGi ? ptRestirBuild(caps, options, 'gi') : null;
    const make = (entryPoint: string, build: RtWgslBuild) => rtCreateComputePipelineAsync(device, { label: `${label} ${entryPoint}`, layout, code: build.code, map: build.map, entryPoint });
    const entries: { entry: string; build: RtWgslBuild }[] = [...PT_RESTIR_ENTRIES.map((entry) => ({ entry, build: { code, map } })), ...(giBuild ? PT_RESTIR_GI_ENTRIES.map((entry) => ({ entry, build: giBuild })) : [])];
    const made = await Promise.all(entries.map((e) => make(e.entry, e.build)));
    const pipelines: Record<string, GPUComputePipeline> = {};
    entries.forEach((e, i) => (pipelines[e.entry] = made[i] as GPUComputePipeline));
    const settings = resolveRestirOptions(options.integrator?.restir ?? {});
    return new PtRestirPasses(device, settings, pipelines, settings.gi ?? null, ioLayout, code.length, giBuild?.code.length ?? 0, { ...options.integrator, ...(options.textures ? { textures: true } : {}) }, flags);
  }

  /** The textures the passes read next to the shade kernel (call before `encodeFrame` whenever they change; the megakernel does). */
  setInputs(inputs: PtRestirInputs): void {
    if (inputs.blueNoise !== this.inputs.blueNoise || inputs.vbuffer !== this.inputs.vbuffer || inputs.layerCorrection !== this.inputs.layerCorrection) this.ioGroup = null;
    this.inputs = inputs;
  }

  /** (Re)allocates the G-buffer and reservoirs for a film. */
  setFilm(width: number, height: number): void {
    if (width === this.width && height === this.height && this.gbuf) return;
    this.width = width;
    this.height = height;
    this.gbuf?.destroy();
    this.reservoirs?.destroy();
    this.giReservoirs?.destroy();
    this.giReservoirs = null;
    this.hitBuffer?.destroy();
    this.hitBuffer = null;
    const npx = width * height;
    this.gbuf = this.device.createBuffer({ label: 'pt restir gbuf', size: ptRestirGbufBytes(this.integrator, npx), usage: STORAGE | COPY_DST });
    this.reservoirs = this.device.createBuffer({ label: 'pt restir reservoirs', size: PT_RESTIR_REGIONS * npx * 16, usage: STORAGE | COPY_SRC | COPY_DST });
    if (this.gi) this.giReservoirs = this.device.createBuffer({ label: 'pt restir gi reservoirs', size: PT_RESTIR_REGIONS * npx * PT_RESTIR_GI_VEC4 * 16, usage: STORAGE | COPY_SRC | COPY_DST });
    if (this.shared) this.hitBuffer = this.device.createBuffer({ label: 'pt restir hit', size: npx * 16, usage: STORAGE | COPY_SRC | COPY_DST });
    this.ioGroup = null;
    this.frame = 0;
  }

  get stats(): PtRestirStats {
    const npx = this.width * this.height;
    const gbufBytes = ptRestirGbufBytes(this.integrator, npx);
    return { bytes: gbufBytes + PT_RESTIR_REGIONS * npx * 16 + (this.gi ? PT_RESTIR_REGIONS * npx * PT_RESTIR_GI_VEC4 * 16 : 0) + (this.shared ? npx * 16 : 0), gbufBytes };
  }

  /** Forget the history (the next frame has no temporal neighbour) and empty the reservoirs. */
  reset(encoder: GPUCommandEncoder): void {
    if (this.tripLog) encoder.clearBuffer(this.tripLog);
    if (this.reservoirs) encoder.clearBuffer(this.reservoirs);
    if (this.giReservoirs) encoder.clearBuffer(this.giReservoirs);
    this.frame = 0;
  }

  /** A camera cut: the next frame has no temporal neighbour (the reservoirs stay; spatial reuse and fresh candidates continue). Replaces the old `setPreviousCamera(null)`. */
  dropHistory(): void {
    this.frame = 0;
  }

  /** Region index of the final reservoirs of the frame encoded last (what the shade pass reads); the next `encodeFrame` flips it. */
  finalRegion(frame: number): number {
    return (frame & 1) === 0 ? PT_RESTIR_REGION.final0 : PT_RESTIR_REGION.final1;
  }

  private record(passParams: { frame: number; seed: number; camera: PtCameraBasis; prev: PtCameraBasis | null; history: boolean; gbufCur: number; gbufPrev: number; regIn: number; regOut: number; regPrev: number; coneScale: number; jitter: readonly [number, number]; gi?: { spatial: number } }): ArrayBuffer {
    const s = this.settings;
    const o = this.overrides;
    const cand = Math.max(1, o.candidates ?? s.candidates);
    const buffer = new ArrayBuffer(PT_RESTIR_PARAMS_BYTES);
    const u = new Uint32Array(buffer);
    const f = new Float32Array(buffer);
    const g = this.gi;
    if (passParams.gi && g) {
      // GI step: the GI settings in the same record layout (cfg.x = 1 candidate, cfg.w = minDistance bits).
      const gflags = (passParams.history ? PT_RESTIR_FLAG.history : 0) | (g.bias === 'unbiased' ? PT_RESTIR_FLAG.unbiased : 0) | (g.neighbours === 'random' ? PT_RESTIR_FLAG.randomNeighbours : 0) | (g.temporalPick === 'random' ? PT_RESTIR_FLAG.randomTemporal : 0);
      const gb = new ArrayBuffer(PT_RESTIR_PARAMS_BYTES);
      const gu = new Uint32Array(gb);
      const gf = new Float32Array(gb);
      gu.set([this.width, this.height, passParams.frame >>> 0, passParams.seed >>> 0], 0);
      gu.set([1, passParams.gi.spatial, gflags, 0], 4);
      gf.set([g.minDistance], 7);
      gf.set([g.spatialRadius, g.normalCos, g.depthRel, g.historyCap], 8);
      gu.set([passParams.gbufCur, passParams.gbufPrev, passParams.regIn, passParams.regOut], 12);
      gu.set([passParams.regPrev, 0, 0, 0], 16);
      new Float32Array(gb, 68, 1).set([passParams.coneScale]);
      const c = passParams.camera;
      const p = passParams.prev ?? c;
      gf.set([...c.origin, 0.5 + passParams.jitter[0], ...c.forward, 0, ...c.right, 0.5 + passParams.jitter[1], ...c.up, 0, ...p.origin, 0, ...p.forward, 0, ...p.right, 0, ...p.up, 0], 20);
      return gb;
    }
    const flags = (passParams.history ? PT_RESTIR_FLAG.history : 0) | (s.bias === 'unbiased' ? PT_RESTIR_FLAG.unbiased : 0) | (s.initialVisibility ? PT_RESTIR_FLAG.initialVisibility : 0) | (s.neighbours === 'random' ? PT_RESTIR_FLAG.randomNeighbours : 0) | (s.temporalPick === 'random' ? PT_RESTIR_FLAG.randomTemporal : 0);
    u.set([this.width, this.height, passParams.frame >>> 0, passParams.seed >>> 0], 0);
    u.set([cand, o.spatial ?? s.spatial, flags, 0], 4);
    f.set([s.spatialRadius, s.normalCos, s.depthRel, s.historyCap * cand], 8);
    u.set([passParams.gbufCur, passParams.gbufPrev, passParams.regIn, passParams.regOut], 12);
    u.set([passParams.regPrev, 0, 0, 0], 16);
    new Float32Array(buffer, 68, 1).set([passParams.coneScale]); // reg2.y: textureConeScale (bit pattern read with bitcast)
    const c = passParams.camera;
    const p = passParams.prev ?? c;
    // The w lanes of curOrigin / curRight carry the V-buffer frame's sub-pixel position (0.5 + offset), as in the megakernel's params.
    f.set([...c.origin, 0.5 + passParams.jitter[0], ...c.forward, 0, ...c.right, 0.5 + passParams.jitter[1], ...c.up, 0, ...p.origin, 0, ...p.forward, 0, ...p.right, 0, ...p.up, 0], 20);
    return buffer;
  }

  /**
   * Records one frame's passes into `pass` (a compute pass; the caller sets its own pipeline and bind groups again afterwards). Returns the
   * region of the final reservoirs for the shade pass. `walk` / `scene` are the megakernel's bind groups.
   */
  encodeFrame(pass: GPUComputePassEncoder, walk: GPUBindGroup, scene: GPUBindGroup, frameInfo: PtRestirFrame): number {
    if (!this.gbuf || !this.reservoirs) throw new Error('PtRestirPasses: setFilm() first');
    if (this.wantBlue && !this.inputs.blueNoise) throw new Error('PtRestirPasses: sampler bluenoise needs the blue-noise texture view (setInputs)');
    if (this.wantVbuffer && !this.inputs.vbuffer) throw new Error("PtRestirPasses: primary 'vbuffer' needs the V-buffer view (setInputs)");
    if (this.wantCorr && !this.inputs.layerCorrection) throw new Error('PtRestirPasses: the layered correction texture view is missing (setInputs)');
    this.ioGroup ??= this.device.createBindGroup({
      label: 'pt restir io',
      layout: this.ioLayout,
      entries: [
        { binding: PT_RESTIR_BINDING.params, resource: { buffer: this.paramsBuffer, offset: 0, size: PT_RESTIR_PARAMS_BYTES } },
        { binding: PT_RESTIR_BINDING.gbuf, resource: { buffer: this.gbuf } },
        { binding: PT_RESTIR_BINDING.reservoirs, resource: { buffer: this.reservoirs } },
        ...(this.giReservoirs ? [{ binding: PT_RESTIR_GI_BINDING, resource: { buffer: this.giReservoirs } }] : []),
        ...(this.hitBuffer ? [{ binding: PT_RESTIR_BINDING.hit, resource: { buffer: this.hitBuffer } }] : []),
        ...(this.wantVbuffer && this.inputs.vbuffer ? [{ binding: PT_VBUFFER_BINDING, resource: this.inputs.vbuffer }] : []),
        ...(this.wantCorr && this.inputs.layerCorrection ? [{ binding: PT_LAYER_CORR_BINDING, resource: this.inputs.layerCorrection }] : []),
        ...(this.wantBlue && this.inputs.blueNoise ? [{ binding: PT_BLUENOISE_BINDING, resource: this.inputs.blueNoise }] : []),
        ...(this.tripLog ? [{ binding: PT_RESTIR_TRIP_BINDING, resource: { buffer: this.tripLog } }] : []),
      ],
    });
    const s = this.settings;
    const temporal = this.overrides.temporal ?? s.temporal;
    const spatial = this.overrides.spatial ?? s.spatial;
    const basis = ptCameraBasis(frameInfo.camera, this.width, this.height);
    const prevBasis = frameInfo.prev ? ptCameraBasis(frameInfo.prev, this.width, this.height) : null;
    const parity = this.frame & 1;
    const prevOk = prevBasis !== null && this.frame > 0;
    const history = temporal && prevOk;
    const finalCur = parity === 0 ? PT_RESTIR_REGION.final0 : PT_RESTIR_REGION.final1;
    const finalPrev = parity === 0 ? PT_RESTIR_REGION.final1 : PT_RESTIR_REGION.final0;
    const common = { frame: frameInfo.frame, seed: frameInfo.seed, camera: basis, prev: prevBasis, history, gbufCur: parity, gbufPrev: parity ^ 1, regPrev: finalPrev, coneScale: frameInfo.coneScale, jitter: frameInfo.jitter };
    // Wiring: init -> A; temporal A (+ previous final) -> B or final; spatial (A or B) -> final.
    const afterInit: number = temporal || spatial > 0 ? PT_RESTIR_REGION.init : finalCur;
    const afterTemporal: number = spatial > 0 ? PT_RESTIR_REGION.temporal : finalCur;
    const steps: { entry: string; regIn: number; regOut: number; gi?: { spatial: number } }[] = [
      { entry: 'ptRestirGbuf', regIn: 0, regOut: 0 },
      { entry: 'ptRestirInit', regIn: 0, regOut: afterInit },
    ];
    let cur = afterInit;
    if (temporal) {
      steps.push({ entry: 'ptRestirTemporal', regIn: cur, regOut: afterTemporal });
      cur = afterTemporal;
    }
    if (spatial > 0) steps.push({ entry: 'ptRestirSpatial', regIn: cur, regOut: finalCur });
    if (this.gi) {
      // GI: the same wiring with its own settings, after the DI steps (they share the G-buffer pass above); its regions live in `giReservoirs`.
      const gTemporal = this.giOverrides.temporal ?? this.gi.temporal;
      const gSpatial = this.giOverrides.spatial ?? this.gi.spatial;
      const gInit: number = gTemporal || gSpatial > 0 ? PT_RESTIR_REGION.init : finalCur;
      const gAfterT: number = gSpatial > 0 ? PT_RESTIR_REGION.temporal : finalCur;
      const gi = { spatial: gSpatial };
      steps.push({ entry: 'ptRestirGiInit', regIn: 0, regOut: gInit, gi });
      let gc = gInit;
      if (gTemporal) {
        steps.push({ entry: 'ptRestirGiTemporal', regIn: gc, regOut: gAfterT, gi });
        gc = gAfterT;
      }
      if (gSpatial > 0) steps.push({ entry: 'ptRestirGiSpatial', regIn: gc, regOut: finalCur, gi });
    }
    const gx = Math.ceil(this.width / PT_WORKGROUP[0]);
    const gy = Math.ceil(this.height / PT_WORKGROUP[1]);
    for (const step of steps) {
      const offset = (this.slot % PT_RESTIR_PARAM_SLOTS) * this.slotBytes;
      this.slot++;
      this.device.queue.writeBuffer(this.paramsBuffer, offset, this.record({ ...common, regIn: step.regIn, regOut: step.regOut, ...(step.gi ? { gi: step.gi, history: prevOk && (this.giOverrides.temporal ?? this.gi?.temporal ?? false) } : {}) }));
      pass.setPipeline(this.pipelines[step.entry] as GPUComputePipeline);
      pass.setBindGroup(0, walk);
      pass.setBindGroup(1, scene);
      pass.setBindGroup(2, this.ioGroup, [offset]);
      pass.dispatchWorkgroups(gx, gy);
    }
    this.frame++;
    return finalCur;
  }

  /** `sharedHit`: the frame's primary hits as V-buffer texels (4 words per pixel), read back. Debug / check pages only, never in a timed region. */
  async readHits(): Promise<Uint32Array> {
    if (!this.hitBuffer) throw new Error('PtRestirPasses.readHits: the kernel was built without restir.sharedHit');
    const size = this.width * this.height * 16;
    const staging = this.device.createBuffer({ label: 'pt restir hit readback', size, usage: 0x1 | COPY_DST });
    const encoder = this.device.createCommandEncoder({ label: 'pt restir hit readback' });
    encoder.copyBufferToBuffer(this.hitBuffer, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1);
    const words = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return words;
  }

  /** P1.13a (`integrator.walkTripBudget`): the passes' walk trips since the last `reset` / `resetTripLog`, or null without the option. A readback: after the frame only. `firstId` is a pixel index. */
  async readTripLog(): Promise<RtTripLog | null> {
    if (!this.tripLog) return null;
    const staging = this.device.createBuffer({ label: 'pt restir trip log read', size: PT_TRIP_LOG_BYTES, usage: MAP_READ | COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.tripLog, 0, staging, 0, PT_TRIP_LOG_BYTES);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1 /* GPUMapMode.READ */);
    const words = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return ptDecodeTripLog(words);
  }

  /** Zeroes the passes' trip log (a queue write). */
  resetTripLog(): void {
    if (this.tripLog) this.device.queue.writeBuffer(this.tripLog, 0, new Uint32Array(PT_TRIP_LOG_BYTES / 4));
  }

  destroy(): void {
    this.tripLog?.destroy();
    this.gbuf?.destroy();
    this.reservoirs?.destroy();
    this.giReservoirs?.destroy();
    this.hitBuffer?.destroy();
    this.paramsBuffer.destroy();
    this.gbuf = null;
    this.reservoirs = null;
    this.giReservoirs = null;
    this.hitBuffer = null;
  }
}

export { PT_RESTIR_REGION };
