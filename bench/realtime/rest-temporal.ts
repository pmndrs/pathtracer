/**
 * Rest-plane temporal accumulator (V890, issue #27 "a temporal denoiser for the multiple-scattering plane"): a `DenoiserArm` (`denoiser-arm.ts`) that replaces SVGF on the
 * demodulated diffuse + specular planes of a `frameMedia` kernel. The rest plane (surfaces + multiple scattering in the medium) is low-frequency, and SVGF's luminance
 * edge-stopping weight is what makes it read 2-3% dark (V760 / V77), so this arm filters with geometry guides only:
 *
 *   1. temporal: a reprojected exponential history (jitter-free motion, 4 bilinear taps tested against the expected previous depth and the previous normal, renormalised
 *      over the taps that pass; fewer than `minWeight` of the weight left = disoccluded, history restarts), blend 1 / min(n, ceil(1 / alpha));
 *   2. spatial: `blurIterations` a-trous passes (3 x 3, step 1, 2, 4 ..; `extraIterations` more, wider ones only where the history count is below `extraBelow`) on a COPY (the history keeps the unblurred mean), weights = spline x normal^p x plane distance;
 *      NO luminance weight, no variance.
 *
 * The chain composites the output exactly as it does for its own SVGF (`remodulated: false`: x albedo / specF, + the emission plane, which keeps its own temporal history).
 * Math twin and unit test: `rest-temporal-math.ts`; GPU vs twin: `--page rest-temporal-check`. Default off: nothing runs unless a session sets `restTemporal`.
 */
import type { ArmInputs, ArmOutput, DenoiserArm } from './denoiser-arm.ts';
import { F16_ROUND_WGSL } from './f16-round.ts';
import { REST_TEMPORAL_DEFAULTS, restCap, type RestTemporalOptions } from './rest-temporal-math.ts';

export type { RestTemporalOptions } from './rest-temporal-math.ts';
export { REST_TEMPORAL_DEFAULTS } from './rest-temporal-math.ts';

const MAX_ITERATIONS = 7;

/**
 * Round to the nearest binary16 value in the shader: a storage-texture store of an f32 truncates toward zero on Apple / Metal (V905) and D3D12, and so does pack2x16float on
 * D3D12, so the rounding is done on the f32 bits (`f16Round4`, `f16-round.ts`).
 */
const ROUND_WGSL = /* wgsl */ `${F16_ROUND_WGSL}
fn r16(v: vec4f) -> vec4f { return f16Round4(v); }
`;
const noRound = /* wgsl */ `
fn r16(v: vec4f) -> vec4f { return v; }
`;

const temporalWgsl = (histFormat: string, round: boolean) => /* wgsl */ `${round ? ROUND_WGSL : noRound}
struct P { w: u32, h: u32, cap: f32, reset: u32, depthTol: f32, normalTol: f32, minWeight: f32, _a: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var curD: texture_2d<f32>;
@group(0) @binding(2) var curS: texture_2d<f32>;
@group(0) @binding(3) var motion: texture_2d<f32>;
@group(0) @binding(4) var viewZ: texture_2d<f32>;
@group(0) @binding(5) var normal: texture_2d<f32>;
@group(0) @binding(6) var prevZ: texture_2d<f32>;
@group(0) @binding(7) var prevN: texture_2d<f32>;
@group(0) @binding(8) var histD: texture_2d<f32>;
@group(0) @binding(9) var histS: texture_2d<f32>;
@group(0) @binding(10) var outD: texture_storage_2d<${histFormat}, write>;
@group(0) @binding(11) var outS: texture_storage_2d<${histFormat}, write>;

fn tapOk(t: vec2i, expectedDepth: f32, n: vec3f) -> bool {
  let z = textureLoad(prevZ, t, 0).r;
  if (z >= 0.0) { return false; }
  if (abs(-z - expectedDepth) / max(expectedDepth, 1e-6) > p.depthTol) { return false; }
  return dot(textureLoad(prevN, t, 0).xyz, n) >= p.normalTol;
}

@compute @workgroup_size(8, 8)
fn restTemporal(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.w || gid.y >= p.h) { return; }
  let q = vec2i(gid.xy);
  let size = vec2i(i32(p.w), i32(p.h));
  let cD = textureLoad(curD, q, 0).xyz;
  let cS = textureLoad(curS, q, 0).xyz;
  var rD = vec4f(cD, 1.0);
  var rS = vec4f(cS, 1.0);
  let mo = textureLoad(motion, q, 0);
  let z = textureLoad(viewZ, q, 0).r;
  if (p.reset == 0u && mo.z == 2.0 && z < 0.0) {
    let ndc = vec2f((f32(q.x) + 0.5) / f32(p.w) * 2.0 - 1.0, 1.0 - (f32(q.y) + 0.5) / f32(p.h) * 2.0);
    let pn = ndc - mo.xy;
    let pp = vec2f((pn.x * 0.5 + 0.5) * f32(p.w) - 0.5, (0.5 - pn.y * 0.5) * f32(p.h) - 0.5);
    let f = floor(pp);
    let t = pp - f;
    let i0 = vec2i(f);
    let n = textureLoad(normal, q, 0).xyz;
    var ws = 0.0;
    var hn = 0.0;
    var aD = vec3f(0.0);
    var aS = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
      let d = vec2i(k & 1, k >> 1);
      let s = i0 + d;
      if (s.x < 0 || s.y < 0 || s.x >= size.x || s.y >= size.y) { continue; }
      if (!tapOk(s, mo.w, n)) { continue; }
      let wt = select(1.0 - t.x, t.x, d.x == 1) * select(1.0 - t.y, t.y, d.y == 1);
      let hD = textureLoad(histD, s, 0);
      ws += wt;
      hn += wt * hD.w;
      aD += wt * hD.xyz;
      aS += wt * textureLoad(histS, s, 0).xyz;
    }
    if (ws >= p.minWeight) {
      let cnt = min(hn / ws + 1.0, p.cap);
      let b = 1.0 / cnt;
      rD = vec4f(mix(aD / ws, cD, b), cnt);
      rS = vec4f(mix(aS / ws, cS, b), cnt);
    }
  }
  textureStore(outD, q, r16(rD));
  textureStore(outS, q, r16(rS));
}
`;

/** One a-trous iteration of one signal; the frame uniform carries the camera (projection entries + the view matrix's 3 x 3 rows), the step its own small uniform. */
const spatialWgsl = (round: boolean) => /* wgsl */ `${round ? ROUND_WGSL : noRound}
struct F { w: u32, h: u32, planeSigma: f32, normalPower: f32, proj: vec4f, r0: vec4f, r1: vec4f, r2: vec4f }
struct S { step: i32, maxN: f32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> f: F;
@group(0) @binding(1) var<uniform> s: S;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var viewZ: texture_2d<f32>;
@group(0) @binding(4) var normal: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;

fn viewPos(q: vec2i, d: f32) -> vec3f {
  let ndc = vec2f((f32(q.x) + 0.5) / f32(f.w) * 2.0 - 1.0, 1.0 - (f32(q.y) + 0.5) / f32(f.h) * 2.0);
  return vec3f(ndc.x * d / f.proj.x, ndc.y * d / f.proj.y, -d);
}

@compute @workgroup_size(8, 8)
fn restAtrous(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= f.w || gid.y >= f.h) { return; }
  let q = vec2i(gid.xy);
  let size = vec2i(i32(f.w), i32(f.h));
  let c = textureLoad(src, q, 0);
  let zp = textureLoad(viewZ, q, 0).r;
  if (zp >= 0.0 || !(c.w < s.maxN)) { textureStore(dst, q, c); return; }
  let dp = -zp;
  let n = textureLoad(normal, q, 0).xyz;
  let nv = vec3f(dot(f.r0.xyz, n), dot(f.r1.xyz, n), dot(f.r2.xyz, n));
  let pp = viewPos(q, dp);
  var ws = 0.0;
  var acc = vec3f(0.0);
  for (var k = 0; k < 9; k++) {
    let o = vec2i(k % 3 - 1, k / 3 - 1);
    let t = q + o * s.step;
    if (t.x < 0 || t.y < 0 || t.x >= size.x || t.y >= size.y) { continue; }
    let zq = textureLoad(viewZ, t, 0).r;
    if (zq >= 0.0) { continue; }
    var wt = select(1.0, 2.0, o.x == 0) * select(1.0, 2.0, o.y == 0) / 16.0;
    if (k != 4) {
      let nd = max(dot(textureLoad(normal, t, 0).xyz, n), 0.0);
      let plane = abs(dot(nv, viewPos(t, -zq) - pp));
      wt *= pow(nd, f.normalPower) * exp(-plane / (f.planeSigma * dp + 1e-6));
    }
    ws += wt;
    acc += wt * textureLoad(src, t, 0).xyz;
  }
  textureStore(dst, q, r16(vec4f(acc / ws, c.w)));
}
`;

export class RestTemporalArm implements DenoiserArm {
  readonly id = 'rest-temporal';
  readonly label = 'rest temporal (history + geometry blur, no luminance weight)';
  readonly options: RestTemporalOptions;
  private w = 0;
  private h = 0;
  private hist: { d: [GPUTexture, GPUTexture]; s: [GPUTexture, GPUTexture] } | null = null;
  private tmp: { d: [GPUTexture, GPUTexture]; s: [GPUTexture, GPUTexture] } | null = null;
  private prevZ: GPUTexture | null = null;
  private prevN: GPUTexture | null = null;
  private index = 0;
  private haveHistory = false;
  private temporalParams!: GPUBuffer;
  private frameParams!: GPUBuffer;
  private stepParams: GPUBuffer[] = [];
  private gatedParams: GPUBuffer[] = [];

  private readonly device: GPUDevice;
  private readonly temporalPipe: GPUComputePipeline;
  private readonly atrousPipe: GPUComputePipeline;

  private constructor(device: GPUDevice, temporalPipe: GPUComputePipeline, atrousPipe: GPUComputePipeline, options: RestTemporalOptions) {
    this.device = device;
    this.temporalPipe = temporalPipe;
    this.atrousPipe = atrousPipe;
    this.options = options;
  }

  static async create(device: GPUDevice, options: Partial<RestTemporalOptions> = {}): Promise<RestTemporalArm> {
    const o = { ...REST_TEMPORAL_DEFAULTS, ...options };
    if (o.blurIterations + o.extraIterations > MAX_ITERATIONS || o.specularIterations > MAX_ITERATIONS) throw new Error(`RestTemporalArm: at most ${MAX_ITERATIONS} a-trous iterations`);
    const mod = (code: string, label: string) => device.createShaderModule({ label: `rest temporal ${label}`, code });
    const [temporalPipe, atrousPipe] = await Promise.all([
      device.createComputePipelineAsync({ label: 'rest temporal', layout: 'auto', compute: { module: mod(temporalWgsl(o.historyStore === 2 ? 'rgba32float' : 'rgba16float', o.historyStore === 1), 'temporal'), entryPoint: 'restTemporal' } }),
      device.createComputePipelineAsync({ label: 'rest atrous', layout: 'auto', compute: { module: mod(spatialWgsl(o.historyStore !== 0), 'atrous'), entryPoint: 'restAtrous' } }),
    ]);
    return new RestTemporalArm(device, temporalPipe, atrousPipe, o);
  }

  configure(width: number, height: number): void {
    this.release();
    this.w = width;
    this.h = height;
    const d = this.device;
    const mk = (name: string, format: GPUTextureFormat, usage: number) => d.createTexture({ label: `rest temporal ${name}`, size: { width, height }, format, usage });
    const rw = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC;
    const pair = (name: string): [GPUTexture, GPUTexture] => [mk(`${name} a`, 'rgba16float', rw), mk(`${name} b`, 'rgba16float', rw)];
    const histFormat: GPUTextureFormat = this.options.historyStore === 2 ? 'rgba32float' : 'rgba16float';
    const histPair = (name: string): [GPUTexture, GPUTexture] => [mk(`${name} a`, histFormat, rw), mk(`${name} b`, histFormat, rw)];
    this.hist = { d: histPair('history diffuse'), s: histPair('history specular') };
    this.tmp = { d: pair('blur diffuse'), s: pair('blur specular') };
    this.prevZ = mk('previous viewZ', 'r32float', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
    this.prevN = mk('previous normal', 'rgba16float', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
    this.temporalParams = d.createBuffer({ label: 'rest temporal params', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.frameParams = d.createBuffer({ label: 'rest atrous frame params', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // step buffers: an ungated set (every pixel) and the diffuse set, whose iterations past the base ones run only below `extraBelow` frames of history
    const stepBuffer = (k: number, maxN: number) => {
      const b = d.createBuffer({ label: `rest atrous step ${k}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const ab = new ArrayBuffer(16);
      new Int32Array(ab, 0, 1).set([1 << k]);
      new Float32Array(ab, 4, 1).set([maxN]);
      d.queue.writeBuffer(b, 0, ab);
      return b;
    };
    this.stepParams = Array.from({ length: MAX_ITERATIONS }, (_, k) => stepBuffer(k, 3.4e38));
    this.gatedParams = Array.from({ length: MAX_ITERATIONS }, (_, k) => (k < this.options.blurIterations ? this.stepParams[k] as GPUBuffer : stepBuffer(k, this.options.extraBelow)));
    this.index = 0;
    this.haveHistory = false;
  }

  dispatch(i: ArmInputs): ArmOutput {
    const { device: d, options: o } = this;
    const t = i.tex;
    const hist = this.hist as NonNullable<typeof this.hist>;
    const tmp = this.tmp as NonNullable<typeof this.tmp>;
    const reset = i.reset || !this.haveHistory;
    const read = this.index;
    const write = 1 - read;
    const tp = new ArrayBuffer(32);
    new Uint32Array(tp, 0, 2).set([this.w, this.h]);
    new Float32Array(tp, 8, 1).set([restCap(o.alpha)]);
    new Uint32Array(tp, 12, 1).set([reset ? 1 : 0]);
    new Float32Array(tp, 16, 3).set([o.depthTol, o.normalTol, o.minWeight]);
    d.queue.writeBuffer(this.temporalParams, 0, tp);
    const v = i.camera.view;
    const proj = i.camera.projection;
    const fp = new ArrayBuffer(96);
    new Uint32Array(fp, 0, 2).set([this.w, this.h]);
    new Float32Array(fp, 8, 2).set([o.planeSigma, o.normalPower]);
    // rows of the view matrix's 3 x 3 (column-major: row r = v[r], v[4 + r], v[8 + r]); projection (0,0) and (1,1)
    new Float32Array(fp, 16, 4).set([proj[0] as number, proj[5] as number, 0, 0]);
    for (let r = 0; r < 3; r++) new Float32Array(fp, 32 + 16 * r, 4).set([v[r] as number, v[4 + r] as number, v[8 + r] as number, 0]);
    d.queue.writeBuffer(this.frameParams, 0, fp);

    const enc = d.createCommandEncoder({ label: 'rest temporal' });
    const view = (x: GPUTexture) => x.createView();
    const group = (pipe: GPUComputePipeline, entries: GPUBindingResource[]) => d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map((resource, binding) => ({ binding, resource })) });
    const gx = Math.ceil(this.w / 8);
    const gy = Math.ceil(this.h / 8);
    {
      const g = group(this.temporalPipe, [
        { buffer: this.temporalParams },
        view(t.diffuse), view(t.specular), view(t.motion), view(t.viewZ), view(t.normal),
        view(this.prevZ as GPUTexture), view(this.prevN as GPUTexture),
        view(hist.d[read] as GPUTexture), view(hist.s[read] as GPUTexture),
        view(hist.d[write] as GPUTexture), view(hist.s[write] as GPUTexture),
      ]);
      const pass = enc.beginComputePass({ label: 'rest temporal' });
      pass.setPipeline(this.temporalPipe);
      pass.setBindGroup(0, g);
      pass.dispatchWorkgroups(gx, gy);
      pass.end();
    }
    const blur = (first: GPUTexture, scratch: [GPUTexture, GPUTexture], iterations: number, steps: GPUBuffer[]): GPUTexture => {
      let src = first;
      for (let k = 0; k < iterations; k++) {
        const dst = scratch[k & 1] as GPUTexture;
        const g = group(this.atrousPipe, [{ buffer: this.frameParams }, { buffer: steps[k] as GPUBuffer }, view(src), view(t.viewZ), view(t.normal), view(dst)]);
        const pass = enc.beginComputePass({ label: `rest atrous ${k}` });
        pass.setPipeline(this.atrousPipe);
        pass.setBindGroup(0, g);
        pass.dispatchWorkgroups(gx, gy);
        pass.end();
        src = dst;
      }
      return src;
    };
    const diffuse = blur(hist.d[write] as GPUTexture, tmp.d, o.blurIterations + o.extraIterations, this.gatedParams);
    const specular = blur(hist.s[write] as GPUTexture, tmp.s, o.specularIterations, this.stepParams);
    // this frame's guides become the next frame's "previous" (after every pass above read the old ones)
    enc.copyTextureToTexture({ texture: t.viewZ }, { texture: this.prevZ as GPUTexture }, { width: this.w, height: this.h });
    enc.copyTextureToTexture({ texture: t.normal }, { texture: this.prevN as GPUTexture }, { width: this.w, height: this.h });
    d.queue.submit([enc.finish()]);
    this.index = write;
    this.haveHistory = true;
    return { kind: 'split', diffuse, specular, remodulated: false };
  }

  resetHistory(): void {
    this.haveHistory = false;
  }

  gpuMs(): number | null {
    return null;
  }

  private release(): void {
    for (const x of [...(this.hist ? [...this.hist.d, ...this.hist.s] : []), ...(this.tmp ? [...this.tmp.d, ...this.tmp.s] : []), this.prevZ, this.prevN]) x?.destroy();
    this.temporalParams?.destroy();
    this.frameParams?.destroy();
    for (const b of new Set([...this.stepParams, ...this.gatedParams])) b.destroy();
    this.hist = null;
    this.tmp = null;
    this.prevZ = null;
    this.prevN = null;
    this.stepParams = [];
    this.gatedParams = [];
  }

  dispose(): void {
    this.release();
  }
}
