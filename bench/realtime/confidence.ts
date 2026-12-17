/**
 * Renderer-driven history confidence (R7; docs/internal/design/realtime.md section 7). The chain's filters keep two histories (SVGF's temporal accumulation, the
 * upscaler's): both learn about a CHANGE only from the image (anti-lag, neighbourhood clamp). The renderer knows more: it edited a light, it moved an object. This
 * module turns that knowledge into a per-pixel confidence c in [0, 1] (1 = trust the history, 0 = restart it), applied two ways:
 *
 *  - `motion`: the history is dropped where it should not be used by pushing the motion vector of the pixel off screen (NDC delta 4) in a COPY of the motion
 *    plane that both the denoiser and the upscaler read (the kernel's own plane stays untouched: boil and every check read it). A fraction `1 - c` of the pixels is
 *    dropped, chosen per pixel per frame by a hash, so a confidence of 0.5 halves the history length instead of cutting it (a soft reset).
 *  - `reactive`: `1 - c` is also written to a mask the reactive-mask pass combines (max) with the SVGF history-length mask for the upscaler.
 *
 * Sources of (1 - c), combined as 1 - (1 - light)(1 - object):
 *  - light change, event-driven: the host tells the arm a light changed by relative power `magnitude` (`signalLightChange`; `lightChangeMagnitude` computes it from the
 *    emitter scales). The level starts at `min(1, gain * magnitude)` and falls linearly to 0 over `hold` frames; a new event raises it, never lowers it.
 *    `light: 'global'` applies the level to every pixel; `light: 'local'` multiplies it by a per-pixel "did this region's light change" term: the mean raw luminance
 *    of the pixel's `window` x `window` neighbourhood against the previous frame's mean at the reprojected position, `c = |a - b| / (a + b)`, smoothstep(lo, hi). One
 *    sample per pixel is far too noisy per pixel; a 16 x 16 window of 1 spp (64 taps) has a relative noise of ~0.1 and an unchanged region reads c < 0.15.
 *  - moved objects: the host gives world-space boxes (the old and new bounds of every instance that moved this frame, grown by a margin for contact shadows and
 *    bounce light); a pixel whose primary hit lies inside a box (position rebuilt from viewZ and the camera) gets (1 - c) = 1. Motion vectors are camera-only (V124),
 *    so without this the history of a moving object's pixels is accepted wherever depth and normal still agree (a box sliding sideways).
 */
import { viewMatrix } from './chain-math.ts';
import type { PtLookAtCamera } from '@pmndrs/pathtracer';

export interface ConfidenceSettings {
  /** Light-change source: off, one level for the whole image, or the level times a per-pixel change detector. Default 'off'. */
  light?: 'off' | 'global' | 'local';
  /** Moved-object boxes (set per frame with `setBoxes`). Default off. */
  objects?: boolean;
  /** Apply (1 - c) to the motion copy (soft reset of both histories). Default true. */
  motion?: boolean;
  /** Also write (1 - c) to the reactive mask (the upscaler). Default true. */
  reactive?: boolean;
  /** Level = min(1, gain x magnitude). Default 2. */
  gain?: number;
  /** Frames over which the level falls to zero. Default 4. */
  hold?: number;
  /** The local detector's smoothstep edges on c = |a - b| / (a + b). Defaults 0.15 and 0.45. */
  lo?: number;
  hi?: number;
  /** Detector window side in pixels (taps = (window / 2)^2 per image). Default 16. */
  window?: number;
}

export interface WorldBox {
  min: [number, number, number];
  max: [number, number, number];
}

export const CONFIDENCE_MAX_BOXES = 8;
const WINDOW_TAPS_PER_SIDE = 8;

/** Relative change of the emitted power between two emitter scale sets of EQUAL-power emitters: sum |after - before| / max(sum before, sum after). 0 when nothing changed. */
export function lightChangeMagnitude(before: readonly number[], after: readonly number[]): number {
  let d = 0;
  let a = 0;
  let b = 0;
  for (let i = 0; i < Math.max(before.length, after.length); i++) {
    const x = before[i] ?? 1;
    const y = after[i] ?? 1;
    d += Math.abs(y - x);
    a += x;
    b += y;
  }
  const m = Math.max(a, b);
  return m > 0 ? Math.min(1, d / m) : 0;
}

/** Level schedule of the light source: the level `age` frames after an event of initial level `level0` (age 0 = the event's own frame). */
export function lightLevelAt(level0: number, age: number, hold: number): number {
  return Math.max(0, level0 * (1 - age / Math.max(1, hold)));
}

/** World position of render pixel (x, y) with view depth `viewZ` (negative in front) from the pinhole camera `camera` (TS twin of the kernel pass). */
export function worldPositionOf(camera: PtLookAtCamera, aspect: number, width: number, height: number, x: number, y: number, viewZ: number): [number, number, number] {
  const v = viewMatrix(camera); // column-major world -> view; rows 0-2 of the 3x3 are right, up, back
  const right: [number, number, number] = [v[0] as number, v[4] as number, v[8] as number];
  const up: [number, number, number] = [v[1] as number, v[5] as number, v[9] as number];
  const back: [number, number, number] = [v[2] as number, v[6] as number, v[10] as number];
  const t = Math.tan((camera.yFovDeg * Math.PI) / 360);
  const d = -viewZ;
  const nx = ((x + 0.5) / width) * 2 - 1;
  const ny = 1 - ((y + 0.5) / height) * 2;
  const vx = nx * t * aspect * d;
  const vy = ny * t * d;
  const p = camera.position;
  return [p[0] + right[0] * vx + up[0] * vy - back[0] * d, p[1] + right[1] * vx + up[1] * vy - back[1] * d, p[2] + right[2] * vx + up[2] * vy - back[2] * d];
}

/** Whether `p` is inside any of the boxes. */
export function insideBoxes(p: readonly number[], boxes: readonly WorldBox[]): boolean {
  return boxes.some((b) => p[0]! >= b.min[0] && p[0]! <= b.max[0] && p[1]! >= b.min[1] && p[1]! <= b.max[1] && p[2]! >= b.min[2] && p[2]! <= b.max[2]);
}

/** Grows `box` by `margin` metres on every side. */
export const growBox = (box: WorldBox, margin: number): WorldBox => ({ min: [box.min[0] - margin, box.min[1] - margin, box.min[2] - margin], max: [box.max[0] + margin, box.max[1] + margin, box.max[2] + margin] });
/** The box that holds both (an object's old and new bounds). */
export const unionBox = (a: WorldBox, b: WorldBox): WorldBox => ({ min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])], max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])] });

const LUMA_WGSL = /* wgsl */ `
@group(0) @binding(0) var raw: texture_2d<f32>;
@group(0) @binding(1) var lumOut: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8)
fn pipeConfLum(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(lumOut);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let c = max(textureLoad(raw, gid.xy, 0).xyz, vec3f(0.0));
  // clamp: a 480 radiance lamp pixel must not decide the window mean
  textureStore(lumOut, gid.xy, vec4f(min(dot(c, vec3f(0.2126, 0.7152, 0.0722)), 64.0), 0.0, 0.0, 0.0));
}
`;

const CONF_WGSL = /* wgsl */ `
struct P {
  dims: vec2u, flags: u32, frame: u32,
  level: f32, lo: f32, hi: f32, window: f32,
  carry: f32, _d: f32, _e: f32, _f: f32,
  pos: vec4f, right: vec4f, up: vec4f, back: vec4f,   // pos.w = aspect, up.w = tan(fov / 2)
  nBoxes: u32, _a: u32, _b: u32, _c: u32,
  boxMin: array<vec4f, ${CONFIDENCE_MAX_BOXES}>, boxMax: array<vec4f, ${CONFIDENCE_MAX_BOXES}>,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var motionIn: texture_2d<f32>;
@group(0) @binding(2) var viewZ: texture_2d<f32>;
@group(0) @binding(3) var lumCur: texture_2d<f32>;
@group(0) @binding(4) var lumPrev: texture_2d<f32>;
@group(0) @binding(5) var motionOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var maskOut: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var latchPrev: texture_2d<f32>;
@group(0) @binding(8) var latchOut: texture_storage_2d<rgba8unorm, write>;
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn windowMean(tex: texture_2d<f32>, c: vec2i) -> f32 {
  let hw = i32(p.window) / 2;
  let stp = max(1, i32(p.window) / ${WINDOW_TAPS_PER_SIDE});
  var s = 0.0;
  var n = 0.0;
  for (var j = 0; j < ${WINDOW_TAPS_PER_SIDE}; j++) {
    for (var i = 0; i < ${WINDOW_TAPS_PER_SIDE}; i++) {
      let q = c + vec2i(-hw + i * stp, -hw + j * stp);
      if (q.x >= 0 && q.y >= 0 && q.x < i32(p.dims.x) && q.y < i32(p.dims.y)) { s += textureLoad(tex, q, 0).x; n += 1.0; }
    }
  }
  return select(0.0, s / n, n > 0.0);
}
@compute @workgroup_size(8, 8)
fn pipeConf(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.dims.x || gid.y >= p.dims.y) { return; }
  let m = textureLoad(motionIn, gid.xy, 0);
  var lightInv = 0.0;
  if ((p.flags & 1u) != 0u) { lightInv = p.level; }
  if ((p.flags & 2u) != 0u && p.level > 0.0) {
    // where did this pixel come from, and did the mean luminance of its neighbourhood change?
    let uv = (vec2f(gid.xy) + 0.5) / vec2f(p.dims) - vec2f(m.x, -m.y) * 0.5;
    let prevPx = vec2i(uv * vec2f(p.dims));
    let a = windowMean(lumCur, vec2i(gid.xy));
    let b = windowMean(lumPrev, prevPx);
    let c = abs(a - b) / (a + b + 1.0e-4);
    // the detector sees a change only in the frame it happens (afterwards both frames show the new light, but the filters' histories still hold the old one): latch it,
    // reprojected, and let it decay by carry per frame
    lightInv = max(p.level * smoothstep(p.lo, p.hi, c), p.carry * textureLoad(latchPrev, prevPx, 0).x);
  }
  textureStore(latchOut, gid.xy, vec4f(lightInv, 0.0, 0.0, 1.0));
  var objInv = 0.0;
  if ((p.flags & 4u) != 0u && p.nBoxes > 0u) {
    let z = textureLoad(viewZ, gid.xy, 0).x;
    if (z < 0.0) {
      let d = -z;
      let n = (vec2f(gid.xy) + 0.5) / vec2f(p.dims);
      let vx = (n.x * 2.0 - 1.0) * up_tan() * p.pos.w * d;
      let vy = (1.0 - n.y * 2.0) * up_tan() * d;
      let w = p.pos.xyz + p.right.xyz * vx + p.up.xyz * vy - p.back.xyz * d;
      for (var k = 0u; k < p.nBoxes; k++) {
        if (all(w >= p.boxMin[k].xyz) && all(w <= p.boxMax[k].xyz)) { objInv = 1.0; }
      }
    }
  }
  let inv = 1.0 - (1.0 - lightInv) * (1.0 - objInv);
  var res = m;
  if ((p.flags & 8u) != 0u) {
    let u = f32(pcg(gid.x + pcg(gid.y + pcg(p.frame))) & 0xffffffu) / 16777216.0;
    if (u < inv) { res = vec4f(4.0, 4.0, m.z, m.w); }
  }
  textureStore(motionOut, gid.xy, res);
  textureStore(maskOut, gid.xy, vec4f(inv, 0.0, 0.0, 1.0));
}
fn up_tan() -> f32 { return p.up.w; }
`;

const UNIFORM_BYTES = 16 * (1 + 1 + 1 + 4) + 16 + 2 * CONFIDENCE_MAX_BOXES * 16;
const TEX = 0x04; // GPUTextureUsage.TEXTURE_BINDING (a literal: the pure helpers above are unit-tested without WebGPU)

/** The confidence pass of the chain: build once per arm, call `encode` before the denoiser each frame. */
export class HistoryConfidence {
  readonly settings: Required<ConfidenceSettings>;
  /** The motion plane the filters read (a copy of the kernel's with the dropped pixels pushed off screen); same size and format as the kernel's. */
  motion!: GPUTexture;
  /** 1 - c per pixel in `.r` (rgba8unorm), render size. */
  mask!: GPUTexture;
  private lum!: [GPUTexture, GPUTexture];
  private latch!: [GPUTexture, GPUTexture];
  private lumIndex = 0;
  private readonly lumPipe: GPUComputePipeline;
  private readonly pipe: GPUComputePipeline;
  private readonly uniform: GPUBuffer;
  private level0 = 0;
  private age = 0;
  private boxes: WorldBox[] = [];
  private frame = 0;
  private havePrev = false;

  private readonly device: GPUDevice;
  private size: { width: number; height: number };

  private constructor(device: GPUDevice, size: { width: number; height: number }, settings: ConfidenceSettings, lumPipe: GPUComputePipeline, pipe: GPUComputePipeline) {
    this.device = device;
    this.size = size;
    this.settings = { light: 'off', objects: false, motion: true, reactive: true, gain: 2, hold: 4, lo: 0.15, hi: 0.45, window: 16, ...settings };
    this.lumPipe = lumPipe;
    this.pipe = pipe;
    this.allocate();
    this.uniform = device.createBuffer({ label: 'confidence params', size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  private allocate(): void {
    const { device, size } = this;
    const mk = (name: string, format: GPUTextureFormat, usage: number) => device.createTexture({ label: `confidence ${name}`, size, format, usage });
    this.motion = mk('motion', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
    this.mask = mk('mask', 'rgba8unorm', TEX | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
    this.lum = [mk('lum a', 'r32float', TEX | GPUTextureUsage.STORAGE_BINDING), mk('lum b', 'r32float', TEX | GPUTextureUsage.STORAGE_BINDING)];
    this.latch = [mk('latch a', 'rgba8unorm', TEX | GPUTextureUsage.STORAGE_BINDING), mk('latch b', 'rgba8unorm', TEX | GPUTextureUsage.STORAGE_BINDING)];
  }

  /** Issue #40 item 4: the render size changed (`PipelineArm.setRenderSize`): textures reallocated, the detector's history dropped. */
  resize(width: number, height: number): void {
    for (const t of [this.motion, this.mask, ...this.lum, ...this.latch]) t.destroy();
    this.size = { width, height };
    this.allocate();
    this.reset();
  }

  static async create(device: GPUDevice, width: number, height: number, settings: ConfidenceSettings): Promise<HistoryConfidence> {
    const module = (code: string, label: string) => device.createShaderModule({ label: `confidence ${label}`, code });
    const [lumPipe, pipe] = await Promise.all([
      device.createComputePipelineAsync({ label: 'confidence lum', layout: 'auto', compute: { module: module(LUMA_WGSL, 'lum'), entryPoint: 'pipeConfLum' } }),
      device.createComputePipelineAsync({ label: 'confidence', layout: 'auto', compute: { module: module(CONF_WGSL, 'pass'), entryPoint: 'pipeConf' } }),
    ]);
    return new HistoryConfidence(device, { width, height }, settings, lumPipe, pipe);
  }

  /** A light changed by relative power `magnitude` (`lightChangeMagnitude`): the level jumps to gain x magnitude if that is higher than what is left of the last event. */
  signalLightChange(magnitude: number): void {
    const now = lightLevelAt(this.level0, this.age, this.settings.hold);
    const next = Math.min(1, this.settings.gain * magnitude);
    if (next >= now) {
      this.level0 = next;
      this.age = 0;
    }
  }

  /** The world boxes of the objects that moved this frame (old and new bounds, grown by the host); at most 8. */
  setBoxes(boxes: readonly WorldBox[]): void {
    if (boxes.length > CONFIDENCE_MAX_BOXES) throw new Error(`HistoryConfidence: at most ${CONFIDENCE_MAX_BOXES} boxes`);
    this.boxes = [...boxes];
  }

  /** Current light level (what the next `encode` applies). */
  get level(): number {
    return lightLevelAt(this.level0, this.age, this.settings.hold);
  }

  /** A cut: the histories restart anyway, forget the pending event and the previous luminance. */
  reset(): void {
    this.level0 = 0;
    this.age = 0;
    this.havePrev = false;
  }

  /**
   * Records the luminance and confidence passes. `raw` = the frame's beauty (rgba16float), `motion` / `viewZ` = the kernel's planes as textures. Afterwards `this.motion`
   * and `this.mask` hold this frame's results. `camera` is this frame's camera (for the box test).
   */
  encode(encoder: GPUCommandEncoder, inputs: { raw: GPUTexture; motion: GPUTexture; viewZ: GPUTexture }, camera: PtLookAtCamera): void {
    const { width: w, height: h } = this.size;
    const s = this.settings;
    const cur = this.lum[this.lumIndex] as GPUTexture;
    const prev = this.lum[1 - this.lumIndex] as GPUTexture;
    const lp = encoder.beginComputePass({ label: 'confidence lum' });
    lp.setPipeline(this.lumPipe);
    lp.setBindGroup(0, this.device.createBindGroup({ layout: this.lumPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: inputs.raw.createView() }, { binding: 1, resource: cur.createView() }] }));
    lp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    lp.end();

    const level = this.level;
    // the detector needs last frame's luminance: with none (first frame after a cut) it stays silent
    const local = s.light === 'local' && this.havePrev;
    const flags = (s.light === 'global' ? 1 : 0) | (local ? 2 : 0) | (s.objects && this.boxes.length ? 4 : 0) | (s.motion ? 8 : 0);
    const v = viewMatrix(camera);
    const buf = new ArrayBuffer(UNIFORM_BYTES);
    const u = new Uint32Array(buf);
    const f = new Float32Array(buf);
    u[0] = w;
    u[1] = h;
    u[2] = flags;
    u[3] = this.frame;
    f[4] = level;
    f[5] = s.lo;
    f[6] = s.hi;
    f[7] = s.window;
    f[8] = 1 - 1 / Math.max(1, s.hold); // carry of the latched local detection
    const p = camera.position;
    f.set([p[0], p[1], p[2], w / h], 12);
    f.set([v[0] as number, v[4] as number, v[8] as number, 0], 16);
    f.set([v[1] as number, v[5] as number, v[9] as number, Math.tan((camera.yFovDeg * Math.PI) / 360)], 20);
    f.set([v[2] as number, v[6] as number, v[10] as number, 0], 24);
    u[28] = this.boxes.length;
    this.boxes.forEach((b, i) => {
      f.set([...b.min, 0], 32 + 4 * i);
      f.set([...b.max, 0], 32 + 4 * (CONFIDENCE_MAX_BOXES + i));
    });
    this.device.queue.writeBuffer(this.uniform, 0, buf);
    const cp = encoder.beginComputePass({ label: 'confidence' });
    cp.setPipeline(this.pipe);
    cp.setBindGroup(0, this.device.createBindGroup({ layout: this.pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.uniform } },
      { binding: 1, resource: inputs.motion.createView() },
      { binding: 2, resource: inputs.viewZ.createView() },
      { binding: 3, resource: cur.createView() },
      { binding: 4, resource: prev.createView() },
      { binding: 5, resource: this.motion.createView() },
      { binding: 6, resource: this.mask.createView() },
      { binding: 7, resource: (this.latch[1 - this.lumIndex] as GPUTexture).createView() },
      { binding: 8, resource: (this.latch[this.lumIndex] as GPUTexture).createView() },
    ] }));
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    cp.end();
    this.lumIndex = 1 - this.lumIndex;
    this.havePrev = true;
    this.age++;
    this.frame++;
  }

  destroy(): void {
    for (const t of [this.motion, this.mask, ...this.lum, ...this.latch]) t.destroy();
    this.uniform.destroy();
  }
}
