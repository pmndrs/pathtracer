import { PTWF_HIT_VEC4, PTWF_SHADOW_VEC4, ptwfStateBytes, type PtwfStateOptions } from './layout.ts';

/**
 * P3.9: the auto policy of the scheduling settings, as code. One pure function from facts that are known before the first frame (film size, depth limit,
 * device features) to the scheduler and its settings: `scheduler`, `refill`, `layers`, `appends`, `sort`. The adapter / engine passes the result to
 * `PtMegakernel.create` or `PtWavefront.create`; every field stays an explicit setting (D11: nothing here removes a switch), `auto` is only a way to pick them.
 *
 * The rules come from paired ratios (wavefront / megakernel, same page, ABBA, 5 rounds, M5 Pro, load 4-20 from other agents: PROVISIONAL, TASKS P3.3 / P3.10, DIVERGES V110-V112;
 * `node bench/runner/run.ts --page wf-sched-ab`), the quiet-pass queue re-measures them:
 *  - paths of at most 2 vertices (primary + one NEE, the real-time regime): the megakernel (quad-light, maxDepth 1: every wavefront flavour 1.6-2.4x slower);
 *  - a big film (>= 2^19 pixels, Sponza 1280x720): one path per pixel fills the GPU; the plain scheduler is as good as `batch` (0.73-0.80 of the megakernel) and has no `finish()` drain;
 *    inline refill loses coherence there (0.93-1.07);
 *  - a mid film (>= 2^18, Cornell 512x512, deep paths): inline refill, one layer (0.53-0.55 against 0.59-0.61 plain); more layers did not help;
 *  - a small film leaves the GPU empty (env-sphere 384x256: wavefront 1.4-1.6x slower at one layer): inline refill with `layers` until ~2 M slots (0.68-0.73 at L4, ~0.3-0.5 at L16);
 *  - subgroup-aggregated appends whenever the device has the feature (never measurably slower; 4-8% faster under inline refill on Sponza / foliage);
 *  - block sorts and `ordered` restart are NOT picked: the sorts cost 3-15% on every scene measured (single-material or low divergence), `ordered` beat inline only on Sponza
 *    (0.85-0.98 vs 0.93-1.07) and lost to plain / batch there and to inline elsewhere.
 * Anything the policy cannot know (a scene with many divergent materials, say) is the caller's to override: spread the result, then your own fields.
 */
export interface PtwfAutoInput {
  width: number;
  height: number;
  /** The path vertex limit (`maxDepth`). */
  maxDepth: number;
  /** Device has the `subgroups` feature (`caps.subgroups`). */
  subgroups: boolean;
  /** P4.1b: the caller renders real-time frames (`integrator.frame`, one sample per pixel per encode): refill cannot be used, the choice is megakernel vs the PLAIN wavefront. */
  frame?: boolean;
  /** V830: the frame's kernel has `integrator.frameMedia` (media scene, `resolveIntegratorOptions(..).frameMedia`): the wavefront has none, so a frame with it stays a megakernel. */
  frameMedia?: boolean;
  /** Triangles in the scene (used by the `frame` rule only; unknown = treated as small). */
  triangles?: number;
  /**
   * D32: the megakernel's shipped WGSL size in bytes for this scene's features (`ptMegakernelWgsl(caps, options).length`). Past `PTWF_AUTO_KERNEL_LIMIT` a rule that picked the megakernel picks the
   * plain wavefront instead (its kernels stay under 50 KB even with every material feature: D26, Windows DXC compile time grows with shader size). Unknown = no such rule.
   */
  kernelBytes?: number;
  /**
   * D26 (2026-12-11): the scene's material options (`integrator.materials`, as given to the kernel). A megakernel with a compile-heavy feature (fuzz, thin film, coated metals, the stochastic
   * layered walk: `ptwfCompileHeavy`) goes to the plain wavefront whatever its size: on D3D12 / DXC (RTX 3060, Chrome 158) those features, not the byte count, set the cold compile time
   * (megakernel 4.6-18 s against 2.1 s for the plain layered kernel), and the wavefront compiles them 1.2-1.9x faster because the shade kernel is the only one that carries them. Unknown = no such rule.
   */
  materials?: PtwfAutoMaterials;
  /**
   * V650 (opt-in, closes the V451 gap): the device's buffer limits (`device.limits`). With them the policy never answers with a setting the device rejects: `layers` is capped to what every per-path buffer fits
   * (`ptwfAutoLayersForFilm`'s rule), a film whose path state does not fit even one path per pixel gets the plain wavefront in slab mode (`tiles: true`; a frame cannot be tiled: megakernel), and a wavefront
   * whose widest kernel binds more storage buffers than `maxStorageBuffersPerShaderStage` (`storage`) gets the packed scene copy, or the megakernel when even that is too many. Without `limits` nothing here runs and the answer is the old one.
   */
  limits?: PtwfAutoLimits;
  /** What a path carries (`ptwfStateBytes`): medium / textures / volumes. Default: nothing extra. Only read with `limits`. */
  state?: PtwfStateOptions;
  /** vec4s per shadow ray (3, or 4 with a radiance hook / volumes) and per path in the accumulator (1; 3 with aovs; counters 4: pass the larger). Only read with `limits`. */
  shadowVec4?: number;
  accumVec4PerPath?: number;
  /** What the wavefront's kernels bind besides the film buffers (for the storage-buffer count rule). Only read with `limits`. */
  storage?: PtwfStorageInput;
  /**
   * P5.v12 (V800): the kernel has `integrator.volumes` (participating media). The film / path-length rules do not apply: plain wavefront was 1.17-2.3x the megakernel's time on every media scene
   * measured and inline refill 0.73-1.07x (quiet pass 2026-11-24), so a media scene stays on the megakernel unless it is over the size class (`kernelBytes`, or a compile-heavy material), where it gets
   * INLINE refill (plain for a frame or a path of at most 2 vertices). Never picked for speed alone. Without `kernelBytes` the answer is the megakernel.
   */
  media?: boolean;
}

/** `device.limits` fields the policy reads. */
export interface PtwfAutoLimits {
  maxStorageBufferBindingSize: number;
  maxBufferSize?: number;
  /** Storage buffers one compute stage may bind (WebGPU default 8; Chrome on Apple offers 10). Omitted = no count rule. */
  maxStorageBuffersPerShaderStage?: number;
}

/** What decides the number of storage buffers of the widest wavefront kernel (shade / intersect / shadow). */
export interface PtwfStorageInput {
  /** The scene copy's packing the caller would use (`'packed'` = one buffer, `'split'` = table + data = two). Default `'packed'` (D32). */
  scenePacking?: 'split' | 'packed';
  /** Alpha MASK / BLEND: the intersect (and, for exact shadows, shadow) kernel binds the scene copy too. */
  alphaMask?: boolean;
  /** `integrator.counters` (the shade kernel; intersect / shadow with `alphaMask` or `countWalk`). */
  counters?: boolean;
  countWalk?: boolean;
  /** Storage buffers the caller's hooks add (`PtHooksOptions.bindings`). */
  hookBuffers?: number;
}

/**
 * Storage buffers the widest wavefront kernel binds (the number to compare with `maxStorageBuffersPerShaderStage`): shade = accumulator, state, hit, counters, queue, shadow rays + the scene copy + counters + hooks;
 * intersect = the bvh walk's 3 + state, hit, counters, queue (+ the scene copy with alpha cutouts, + counters with cutouts or `countWalk`). Matches the Apple notes: shade 8 of 10 split / 7 packed, intersect with MASK 9 / 8.
 */
export function ptwfStorageBuffers(i: PtwfStorageInput = {}): number {
  const scene = (i.scenePacking ?? 'packed') === 'packed' ? 1 : 2;
  const shade = 6 + scene + (i.counters ? 1 : 0) + (i.hookBuffers ?? 0);
  const intersect = 3 + 4 + (i.alphaMask ? scene : 0) + (i.counters && (i.alphaMask || i.countWalk) ? 1 : 0);
  return Math.max(shade, intersect);
}

export interface PtwfAutoChoice {
  scheduler: 'megakernel' | 'wavefront';
  refill: false | 'inline' | 'batch' | 'ordered';
  layers: number;
  appends: 'atomic' | 'subgroup';
  sort: 'none' | 'material' | 'octant' | 'both';
  /** One line: which rule fired (shown by the bench adapter in its config). */
  reason: string;
  /** V650 (only with `limits`): the film's path state exceeds a storage binding, so render in slabs (`PtWavefront` option `tiles: true`). */
  tiles?: true;
  /** V650 (only with `limits`): the scene copy packing the storage-buffer count needs (`'packed'`); absent = the caller's own. */
  scenePacking?: 'packed';
}

/** Slots (paths in flight) the policy aims for on a small film. */
export const PTWF_AUTO_TARGET_SLOTS = 1 << 21;
/** Films of at least this many pixels fill the GPU with one path per pixel (no refill). */
export const PTWF_AUTO_BIG_FILM = 1 << 19;
/** Films of at least this many pixels keep one layer (inline refill, no extra slots). */
export const PTWF_AUTO_MID_FILM = 1 << 18;
/** Paths this short (`maxDepth <=`) are not worth the wavefront's dispatches. */
export const PTWF_AUTO_SHORT_PATH = 2;

/** `layers` for a small film: the largest power of two with `pixels * layers <= PTWF_AUTO_TARGET_SLOTS / 2` (so the slots land in (1 M, 2 M]), in 1..32 (above 32 never helped: TASKS P3.2 sweep). */
export function ptwfAutoLayers(pixels: number): number {
  let layers = 1;
  while (layers < 32 && pixels * layers * 2 <= PTWF_AUTO_TARGET_SLOTS) layers *= 2;
  return layers;
}

/** Input of `ptwfAutoLayersForFilm`: the film, the state the kernel carries and the device's buffer limits. */
export interface PtwfAutoLayersInput {
  width: number;
  height: number;
  /** The kernel runs a refill scheduler (layers > 1 needs it); without it the answer is 1. */
  refill: boolean;
  /** What a path carries (`ptwfStateBytes`). */
  state: PtwfStateOptions;
  /** vec4s per shadow ray (3, or 4 with a radiance hook / volumes). Default 3. */
  shadowVec4?: number;
  /** vec4s per path in the accumulation buffer (1; more with aovs / volume outputs). Default 1. */
  accumVec4PerPath?: number;
  /** `device.limits.maxStorageBufferBindingSize` / `maxBufferSize`: each per-path buffer must fit both. */
  maxStorageBufferBindingSize: number;
  maxBufferSize?: number;
}

export interface PtwfAutoLayersChoice {
  layers: number;
  /** What stopped it from going higher (or why it is 1). */
  limitedBy: 'no-refill' | 'useful' | 'memory' | 'film';
  /** Bytes per slot of the biggest per-path buffer, and the layers that fit the device (0 when even one does not). */
  bytesPerPath: number;
  fitLayers: number;
}

/**
 * P3.5 (small part): `layers` from the film and the device, the opt-in `layers: 'auto'` of `PtWavefront`. The largest power of two such that
 *  - it is useful: `ptwfAutoLayers(pixels)` (at most 32, `pixels * layers` of 0.5-1 M slots: more never helped, P3.2 sweep), and 1 from `PTWF_AUTO_MID_FILM` pixels up (the policy's rule, P3.9), and
 *  - it fits: every per-path buffer (state, hit, shadow rays, queue, accumulator) with `pixels * layers` paths stays inside `maxStorageBufferBindingSize` (and `maxBufferSize`).
 * Without `refill` it is 1 (a slot cannot start its next sample). A film that does not fit even at one layer answers 1 too (`limitedBy: 'film'`): `setFilm` then throws its RangeError as
 * before; the tile / slab mode that would render such a film in pieces is still open (TASKS P3.5).
 */
export function ptwfAutoLayersForFilm(i: PtwfAutoLayersInput): PtwfAutoLayersChoice {
  const pixels = i.width * i.height;
  if (!(pixels > 0) || !Number.isFinite(pixels)) throw new RangeError(`ptwfAutoLayersForFilm: bad film ${i.width}x${i.height}`);
  const shadow = (i.shadowVec4 ?? PTWF_SHADOW_VEC4) * 16;
  const bytesPerPath = Math.max(ptwfStateBytes(i.state), PTWF_HIT_VEC4 * 16, shadow, 12, (i.accumVec4PerPath ?? 1) * 16);
  const limit = Math.min(i.maxStorageBufferBindingSize, i.maxBufferSize ?? Infinity);
  const fitLayers = Math.floor(limit / (pixels * bytesPerPath));
  if (!i.refill) return { layers: 1, limitedBy: 'no-refill', bytesPerPath, fitLayers };
  if (fitLayers < 1) return { layers: 1, limitedBy: 'film', bytesPerPath, fitLayers };
  // a film of PTWF_AUTO_MID_FILM pixels or more keeps one layer, as the policy does (P3.9: more layers did not help on Cornell 512x512)
  const useful = pixels >= PTWF_AUTO_MID_FILM ? 1 : ptwfAutoLayers(pixels);
  let layers = 1;
  while (layers * 2 <= Math.min(useful, fitLayers)) layers *= 2;
  return { layers, limitedBy: layers >= useful ? 'useful' : 'memory', bytesPerPath, fitLayers };
}

/** `frame` rule (P4.1b, provisional, TASKS P4.1b): the plain wavefront beats the megakernel on a frame only when the scene is big (Sponza, 262k triangles: 0.87-0.91 at 640x360..1280x720, ReSTIR 0.90-0.95) and loses on small scenes (Cornell 1.05-1.12, many-lights 1.15). */
export const PTWF_AUTO_FRAME_TRIANGLES = 100_000;
export const PTWF_AUTO_FRAME_FILM = 1 << 17;

/** D26: the part of `PtMaterialOptions` the compile rule reads (structural, so this module needs nothing from bsdf/). */
export interface PtwfAutoMaterials {
  features: { layered?: boolean; fuzz?: boolean; thinFilm?: boolean; coatedMetal?: boolean };
  layered?: { layering?: string };
}

/**
 * D26 (2026-12-11): the material features whose megakernel takes more than ~4 s to compile cold on DXC (RTX 3060, Chrome 158, `--page kernel-compile`, median of 3, ms):
 * plain layered (albedo) 2100, + fuzz 5400, + thin film 4700, + both 11900, + coated metals 4700-5000, stochastic walk 4600, stochastic + fuzz 18400. Anisotropy (2100) and the albedo
 * correction (2000) are not heavy. Returns the heavy features by name (empty: none).
 */
export function ptwfCompileHeavy(m: PtwfAutoMaterials | undefined): string[] {
  if (!m) return [];
  const f = m.features;
  const out: string[] = [];
  if (f.fuzz) out.push('fuzz');
  if (f.thinFilm) out.push('thin film');
  if (f.coatedMetal) out.push('coated metals');
  if (f.layered && m.layered?.layering === 'stochastic') out.push('stochastic layering');
  return out;
}

/** D26 / D32: a megakernel above this many bytes of WGSL is routed to the wavefront (the ~50 KB DXC class; layered + fuzz + film + coated-metal kernels are 51-55 KB). */
export const PTWF_AUTO_KERNEL_LIMIT = 50_000;

/**
 * The recommended entry point for the scheduler choice (D32): call it with what is known before the first frame and pass `scheduler`, `refill`, `layers`, `appends`, `sort` on to
 * `PtMegakernel.create` or `PtWavefront.create` (spread it, then your own overrides). Real-time callers pass `frame: true` and `triangles`; OpenPBR scenes pass `kernelBytes` so a megakernel over
 * the ~50 KB class goes to the wavefront whatever the other rules say.
 */
export function ptwfAutoPolicy(input: PtwfAutoInput): PtwfAutoChoice {
  // V830 before the media rule (V800): a frame with frameMedia has no wavefront form, whatever its size.
  if (input.frame && input.frameMedia) return { scheduler: 'megakernel', refill: false, layers: 1, appends: 'atomic', sort: 'none', reason: 'frame with frameMedia (V830: the wavefront has no media guide ray): megakernel' };
  if (input.media) return ptwfAutoLimits(input, ptwfAutoMedia(input));
  const choice = ptwfAutoRules(input);
  if (choice.scheduler === 'megakernel' && input.kernelBytes !== undefined && input.kernelBytes > PTWF_AUTO_KERNEL_LIMIT) {
    return ptwfAutoLimits(input, { scheduler: 'wavefront', refill: false, layers: 1, appends: input.subgroups ? 'subgroup' : 'atomic', sort: 'none', reason: `megakernel is ${input.kernelBytes} bytes of WGSL (> ${PTWF_AUTO_KERNEL_LIMIT}, the DXC class, D26): plain wavefront (${choice.reason})` });
  }
  const heavy = ptwfCompileHeavy(input.materials);
  if (choice.scheduler === 'megakernel' && heavy.length > 0) {
    return ptwfAutoLimits(input, { scheduler: 'wavefront', refill: false, layers: 1, appends: input.subgroups ? 'subgroup' : 'atomic', sort: 'none', reason: `compile-heavy materials (${heavy.join(', ')}; D26: slow cold compile on DXC): plain wavefront (${choice.reason})` });
  }
  return ptwfAutoLimits(input, choice);
}

/**
 * P5.v12 (V800): the media rule. A megakernel with media is kept (the wavefront never pays for speed alone there) unless it is over `PTWF_AUTO_KERNEL_LIMIT` bytes or has a compile-heavy
 * material (D26): then the wavefront with inline refill (`layers` as the non-media rule for the film: 1 from 2^18 pixels, more on a small film), or the plain one for a frame (refill cannot run
 * there) and for paths of at most 2 vertices (nothing to refill). D38's forced NEE + equiangular defaults apply on the wavefront too (V802).
 */
function ptwfAutoMedia(input: PtwfAutoInput): PtwfAutoChoice {
  const pixels = input.width * input.height;
  if (!(pixels > 0) || !Number.isFinite(pixels)) throw new RangeError(`ptwfAutoPolicy: bad film ${input.width}x${input.height}`);
  const appends = input.subgroups ? ('subgroup' as const) : ('atomic' as const);
  const heavy = ptwfCompileHeavy(input.materials);
  const big = input.kernelBytes !== undefined && input.kernelBytes > PTWF_AUTO_KERNEL_LIMIT;
  if (!big && heavy.length === 0) {
    const why = input.kernelBytes === undefined ? 'kernel size unknown' : `megakernel is ${input.kernelBytes} bytes of WGSL (<= ${PTWF_AUTO_KERNEL_LIMIT})`;
    return { scheduler: 'megakernel', refill: false, layers: 1, appends: 'atomic', sort: 'none', reason: `media: ${why}; the wavefront is not faster for media (plain 1.2-2.3x, inline refill 0.73-1.07x): megakernel` };
  }
  const why = big ? `megakernel is ${input.kernelBytes} bytes of WGSL (> ${PTWF_AUTO_KERNEL_LIMIT}, the DXC class, D26)` : `compile-heavy materials (${heavy.join(', ')}; D26)`;
  if (input.frame || input.maxDepth <= PTWF_AUTO_SHORT_PATH) return { scheduler: 'wavefront', refill: false, layers: 1, appends, sort: 'none', reason: `media: ${why}: plain wavefront (${input.frame ? 'no refill in a frame' : `maxDepth ${input.maxDepth}: nothing to refill`})` };
  const layers = pixels >= PTWF_AUTO_MID_FILM ? 1 : ptwfAutoLayers(pixels);
  return { scheduler: 'wavefront', refill: 'inline', layers, appends, sort: 'none', reason: `media: ${why}: wavefront with inline refill, ${layers} layer${layers > 1 ? 's' : ''} (${pixels * layers} slots)` };
}

/** V650: the device-limit rules (see `PtwfAutoInput.limits`), applied to a rule's answer. A megakernel answer is untouched (it has no per-path buffers). */
function ptwfAutoLimits(input: PtwfAutoInput, choice: PtwfAutoChoice): PtwfAutoChoice {
  const limits = input.limits;
  if (!limits || choice.scheduler !== 'wavefront') return choice;
  const toMega = (why: string): PtwfAutoChoice => ({ scheduler: 'megakernel', refill: false, layers: 1, appends: 'atomic', sort: 'none', reason: `${why} (was: ${choice.reason})` });
  let out = choice;
  // storage buffers per stage: the packed scene copy saves one; a kernel that still does not fit stays a megakernel
  const cap = limits.maxStorageBuffersPerShaderStage;
  if (cap !== undefined && input.storage) {
    const need = ptwfStorageBuffers(input.storage);
    if (need > cap) {
      const packed = ptwfStorageBuffers({ ...input.storage, scenePacking: 'packed' });
      if ((input.storage.scenePacking ?? 'packed') === 'split' && packed <= cap) out = { ...out, scenePacking: 'packed', reason: `${out.reason}; split scene copy needs ${need} storage buffers (> ${cap}): packed` };
      else return toMega(`wavefront kernels bind ${packed}-${need} storage buffers (device limit ${cap})`);
    }
  }
  // per-path buffers: every one is `pixels * layers * bytes`; the biggest must fit one binding (and `maxBufferSize`)
  const fit = ptwfAutoLayersForFilm({ width: input.width, height: input.height, refill: out.refill !== false, state: input.state ?? { medium: false, textures: false, ...(input.media ? { volumes: true } : {}) }, ...(input.shadowVec4 !== undefined ? { shadowVec4: input.shadowVec4 } : input.media ? { shadowVec4: 4 } : {}), ...(input.accumVec4PerPath !== undefined ? { accumVec4PerPath: input.accumVec4PerPath } : {}), maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, ...(limits.maxBufferSize !== undefined ? { maxBufferSize: limits.maxBufferSize } : {}) });
  if (fit.fitLayers < 1) {
    // not even one path per pixel fits a binding: slabs (plain scheduler only; a frame's planes / reservoirs are indexed by the film pixel and cannot be slabbed)
    if (input.frame) return toMega(`${input.width * input.height} paths x ${fit.bytesPerPath} B exceed a storage binding (${limits.maxStorageBufferBindingSize}) and a frame cannot be slabbed`);
    return { ...out, refill: false, layers: 1, tiles: true, reason: `${out.reason}; ${input.width * input.height} paths x ${fit.bytesPerPath} B exceed a storage binding (${limits.maxStorageBufferBindingSize}): slab mode` };
  }
  if (out.refill !== false && out.layers > fit.fitLayers) {
    let layers = 1;
    while (layers * 2 <= fit.fitLayers) layers *= 2;
    out = { ...out, layers, reason: `${out.reason}; layers capped to ${layers} by the device (${fit.fitLayers} fit)` };
  }
  return out;
}

function ptwfAutoRules(input: PtwfAutoInput): PtwfAutoChoice {
  const pixels = input.width * input.height;
  if (!(pixels > 0) || !Number.isFinite(pixels)) throw new RangeError(`ptwfAutoPolicy: bad film ${input.width}x${input.height}`);
  const appends = input.subgroups ? ('subgroup' as const) : ('atomic' as const);
  if (input.frame) {
    if (input.frameMedia) return { scheduler: 'megakernel', refill: false, layers: 1, appends: 'atomic', sort: 'none', reason: 'frame with frameMedia (V830: the wavefront has no media guide ray): megakernel' };
    if ((input.triangles ?? 0) >= PTWF_AUTO_FRAME_TRIANGLES && pixels >= PTWF_AUTO_FRAME_FILM) return { scheduler: 'wavefront', refill: false, layers: 1, appends, sort: 'none', reason: `frame, ${input.triangles} triangles, ${pixels} pixels: plain wavefront (no refill in a frame)` };
    return { scheduler: 'megakernel', refill: false, layers: 1, appends: 'atomic', sort: 'none', reason: 'frame on a small scene or film: megakernel' };
  }
  if (input.maxDepth <= PTWF_AUTO_SHORT_PATH) return { scheduler: 'megakernel', refill: false, layers: 1, appends: 'atomic', sort: 'none', reason: `maxDepth ${input.maxDepth} <= ${PTWF_AUTO_SHORT_PATH}: too little work per dispatch` };
  if (pixels >= PTWF_AUTO_BIG_FILM) return { scheduler: 'wavefront', refill: false, layers: 1, appends, sort: 'none', reason: `${pixels} pixels fill the GPU: plain wavefront` };
  if (pixels >= PTWF_AUTO_MID_FILM) return { scheduler: 'wavefront', refill: 'inline', layers: 1, appends, sort: 'none', reason: `${pixels} pixels: inline refill, one slot per pixel` };
  const layers = ptwfAutoLayers(pixels);
  return { scheduler: 'wavefront', refill: 'inline', layers, appends, sort: 'none', reason: `${pixels} pixels leave the GPU empty: inline refill with ${layers} layers (${pixels * layers} slots)` };
}
