/**
 * Still-camera test of the temporal denoisers' rgba16float histories (V910-V914, issue #27): a flat grey plane facing the camera, no motion, a noisy radiance
 * of known mean every frame. A history that is re-stored every frame through a store that truncates toward zero (Apple / Metal, V905) settles about
 * 0.5 ulp / alpha below the mean; with rounding to nearest it stays on it. Each denoiser runs once per rounding mode of its own `f16Rounding` option
 * ('store' = the platform's store, 'nearest' = rounded in the shader first) and the page prints the mean of its last frames against the mean of the
 * input it was fed (f16 values as uploaded), so the number is a bias of the filter and not of the noise. The arms differ in what else the filter does
 * to the mean (FFX clamps fireflies), so read the `store` / `nearest` ratio first and the bias against the input second.
 *
 *   node bench/runner/run.ts --page f16-history-check --no-lock --args denoisers=svgf,recurrent,ffx-reflections,ffx-shadows,gi1 frames=192 tail=32 amp=0.5
 * Args: denoisers=...  frames=192  tail=32 (frames averaged at the end)  size=96  base=1.0 (input mean)  amp=0.5 (uniform noise half width, relative)  seed=1
 */
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { DiffuseDenoiser } from 'denoiser/realtime';
import { UpscalerCore } from '@pmndrs/upscaler/core';
import { FfxReflectionDenoiser, FfxShadowDenoiser, Gi1Denoiser } from 'denoiser/ffx';
import { projectionMatrix, viewMatrix, PIPE_FAR, PIPE_NEAR } from '../realtime/chain-math.ts';
import { readTextureRgba16f } from '../realtime/chain.ts';

/** f32 -> binary16 bits, round to nearest even (the upload must not depend on the platform). */
function toHalf(v: number): number {
  const f = new Float32Array([v]);
  const x = new Uint32Array(f.buffer)[0] as number;
  const sign = (x >>> 16) & 0x8000;
  const e = (x >>> 23) & 0xff;
  const m = x & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  let he = e - 127 + 15;
  if (he >= 31) return sign | 0x7c00;
  if (he <= 0) {
    if (he < -10) return sign;
    const mm = (m | 0x800000) >> (1 - he);
    const rem = (m | 0x800000) & ((1 << (1 - he)) - 1);
    const half = 1 << (1 - he - 1);
    let out = mm;
    if (rem > half || (rem === half && (mm & 1))) out++;
    return sign | out;
  }
  let hm = m >> 13;
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (hm & 1))) { hm++; if (hm === 0x400) { hm = 0; he++; if (he >= 31) return sign | 0x7c00; } }
  return sign | (he << 10) | hm;
}
function fromHalf(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}
const roundHalf = (v: number) => fromHalf(toHalf(v));

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const metrics: Record<string, number> = {};
const notes: Record<string, unknown> = {};

try {
  const args = getArgs();
  const W = numberArg(args, 'size', 96);
  const H = W;
  const frames = numberArg(args, 'frames', 192);
  const tail = numberArg(args, 'tail', 32);
  const base = numberArg(args, 'base', 1.0);
  const amp = numberArg(args, 'amp', 0.5);
  const seed0 = numberArg(args, 'seed', 1);
  const names = (args.denoisers ?? 'svgf,recurrent,ffx-reflections,ffx-shadows,gi1').split(',');
  if (!navigator.gpu) throw new Error('no WebGPU');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no adapter');
  adapterSummary = summarizeAdapter(adapter);
  const requiredLimits: Record<string, number> = {};
  for (const n of ['maxStorageTexturesPerShaderStage', 'maxStorageBuffersPerShaderStage', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupStorageSize', 'maxBindGroups', 'maxTextureDimension2D', 'maxSampledTexturesPerShaderStage']) {
    const v = (adapter.limits as unknown as Record<string, number>)[n];
    if (typeof v === 'number') requiredLimits[n] = v;
  }
  const device = await adapter.requestDevice({ requiredFeatures: (args.features === 'all' ? [...adapter.features] : ['shader-f16', 'subgroups', 'timestamp-query'].filter((f) => adapter.features.has(f))) as GPUFeatureName[], requiredLimits });
  deviceErrors = watchDevice(device);

  const TEX = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;
  const mk = (format: GPUTextureFormat) => device.createTexture({ size: { width: W, height: H }, format, usage: TEX });
  const fill = (tex: GPUTextureFormat, f: (x: number, y: number) => number[]): GPUTexture => {
    const t = mk(tex);
    upload(t, f);
    return t;
  };
  function upload(t: GPUTexture, f: (x: number, y: number) => number[]): void {
    const r32 = t.format === 'r32float';
    const bpp = r32 ? 4 : 8;
    const buf = new ArrayBuffer(W * H * bpp);
    const u16 = new Uint16Array(buf);
    const f32 = new Float32Array(buf);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const v = f(x, y);
      if (r32) f32[y * W + x] = v[0] as number;
      else for (let c = 0; c < 4; c++) u16[(y * W + x) * 4 + c] = toHalf(v[c] as number);
    }
    device.queue.writeTexture({ texture: t }, buf, { bytesPerRow: W * bpp }, { width: W, height: H });
  }
  // Plane at view z = -5 facing the camera; the same depth value as the chain's projection writes.
  const proj = projectionMatrix(60, W / H, PIPE_NEAR, PIPE_FAR);
  const zv = -5;
  const depthValue = ((proj[10] as number) * zv + (proj[14] as number)) / -zv;
  const guides = {
    depth: fill('r32float', () => [depthValue]),
    normal: fill('rgba16float', () => [0, 0, 1, 0]),
    motion: fill('rgba16float', () => [0, 0, 0, 0]),
    roughness: fill('r32float', () => [0.3]),
    albedo: fill('rgba16float', () => [0.5, 0.5, 0.5, 1]),
    viewZ: fill('r32float', () => [zv]),
    motionZ: fill('r32float', () => [0]),
  };
  const hitD = fill('r32float', () => [1.0]);
  const view = viewMatrix({ position: [0, 0, 0], target: [0, 0, -1], up: [0, 1, 0], yFovDeg: 60 } as never);
  const camera = { view, projection: proj, prevView: view, prevProjection: proj, near: PIPE_NEAR, far: PIPE_FAR, jitter: [0, 0] as [number, number], position: [0, 0, 0] as [number, number, number] };

  // lowbias32, spreads the (frame, pixel) key
  const hash = (x: number) => { x = Math.imul(x ^ (x >>> 16), 0x7feb352d); x = Math.imul(x ^ (x >>> 15), 0x846ca68b); return (x ^ (x >>> 16)) >>> 0; };
  const rnd = (frame: number, i: number, salt: number) => (hash((hash(frame * 7919 + seed0 * 104729 + salt) ^ i) >>> 0) + 0.5) / 4294967296;

  /** The upscaler's history is not switchable (its shader always rounds since 2026-12): run the page once against 0.6.0 (npm) and once against a build with the fix. */
  async function runUpscaler(): Promise<{ out: number; inp: number }> {
    const up = new UpscalerCore({ device });
    up.configure({ displayWidth: W, displayHeight: H, renderWidth: W, renderHeight: H, path: 'temporal', jitter: false, depthMode: 'linear' } as never);
    await up.prepare();
    Object.assign(up.settings, { autoExposure: false, exposure: 1, detectShadingChanges: false, sharpness: 0 }, args.maxAccumulation ? { maxAccumulation: numberArg(args, 'maxAccumulation', 32) } : {});
    const linDepth = fill('r32float', () => [-zv]);
    const input = mk('rgba16float');
    let sumOut = 0, sumIn = 0, n = 0;
    for (let f = 0; f < frames; f++) {
      let inMean = 0;
      let cnt = 0;
      upload(input, (x, y) => {
        const value = roundHalf(base * (1 + amp * (2 * rnd(f, y * W + x, 1) - 1)));
        if (x >= lo && x < hi && y >= lo && y < hi) { inMean += value; cnt++; }
        return [value, value, value, 1];
      });
      up.dispatch({ color: input, depth: linDepth, velocity: guides.motion, reset: f === 0, deltaTime: 1 / 60 } as never, { near: PIPE_NEAR, far: PIPE_FAR, perspective: true } as never);
      if (f >= frames - tail) {
        const img = await readTextureRgba16f(device, up.output as GPUTexture);
        let s = 0, c = 0;
        for (let y = lo; y < hi; y++) for (let x = lo; x < hi; x++) { s += img.data[(y * W + x) * 4] as number; c++; }
        sumOut += s / c; sumIn += inMean / cnt; n++;
      } else await device.queue.onSubmittedWorkDone();
    }
    up.dispose?.();
    input.destroy();
    return { out: sumOut / n, inp: sumIn / n };
  }

  type Variant = { name: string; make: (rounding: 'store' | 'nearest') => { configure(c: { width: number; height: number }): void; dispatch(i: never, g: never, c: never): GPUTexture; dispose(): void }; kind: 'radiance' | 'visibility'; extra?: Record<string, unknown> };
  const variants: Record<string, Variant> = {
    svgf: { name: 'svgf diffuse', kind: 'radiance', make: (r) => new DiffuseDenoiser(device, { f16Rounding: r, timestamps: false } as never) as never },
    'svgf-auto': { name: 'a-svgf diffuse', kind: 'radiance', make: (r) => new DiffuseDenoiser(device, { f16Rounding: r, antiLag: 'auto', timestamps: false } as never) as never },
    recurrent: { name: 'recurrent diffuse', kind: 'radiance', make: (r) => new DiffuseDenoiser(device, { filter: 'recurrent', f16Rounding: r, timestamps: false } as never) as never },
    'ffx-reflections': { name: 'ffx reflections', kind: 'radiance', extra: { hitDistance: hitD }, make: (r) => new FfxReflectionDenoiser(device, { f16Rounding: r, preserveEnergy: true, timestamps: false } as never) as never },
    'ffx-shadows': { name: 'ffx shadows', kind: 'visibility', make: (r) => new FfxShadowDenoiser(device, { f16Rounding: r, timestamps: false } as never) as never },
    gi1: { name: 'gi1', kind: 'radiance', make: (r) => new Gi1Denoiser(device, { f16Rounding: r, timestamps: false } as never) as never },
  };

  const lo = Math.floor(W * 0.2);
  const hi = Math.ceil(W * 0.8);
  async function run(v: Variant, rounding: 'store' | 'nearest'): Promise<{ out: number; inp: number }> {
    const den = v.make(rounding);
    den.configure({ width: W, height: H });
    const input = mk('rgba16float');
    let sumOut = 0, sumIn = 0, n = 0;
    for (let f = 0; f < frames; f++) {
      let inMean = 0;
      let cnt = 0;
      upload(input, (x, y) => {
        const i = y * W + x;
        let value: number;
        if (v.kind === 'visibility') value = rnd(f, i, 1) < base * 0.5 ? 1 : 0; // lit with p = 0.5 base
        else value = roundHalf(base * (1 + amp * (2 * rnd(f, i, 1) - 1)));
        if (x >= lo && x < hi && y >= lo && y < hi) { inMean += value; cnt++; }
        return [value, value, value, 1];
      });
      const inputs = v.kind === 'visibility' ? { visibility: input } : { radiance: input, hitDistance: hitD, ...(v.extra ?? {}) };
      const out = den.dispatch(inputs as never, guides as never, camera as never);
      if (f >= frames - tail) {
        const img = await readTextureRgba16f(device, out);
        let s = 0, c = 0;
        for (let y = lo; y < hi; y++) for (let x = lo; x < hi; x++) { s += img.data[(y * W + x) * 4] as number; c++; }
        sumOut += s / c; sumIn += inMean / cnt; n++;
      } else await device.queue.onSubmittedWorkDone();
    }
    den.dispose();
    input.destroy();
    return { out: sumOut / n, inp: sumIn / n };
  }

  for (const name of names) {
    if (name === 'upscaler') {
      try {
        const a = await runUpscaler();
        metrics.upscaler_mean = a.out;
        metrics.upscaler_input_mean = a.inp;
        metrics.upscaler_vs_input = a.out / a.inp - 1;
      } catch (e) {
        notes.upscaler_error = String((e as Error).message ?? e);
      }
      continue;
    }
    const v = variants[name];
    if (!v) throw new Error(`unknown denoiser ${name}`);
    try {
      const a = await run(v, 'store');
      const b = await run(v, 'nearest');
      metrics[`${name}_store_mean`] = a.out;
      metrics[`${name}_nearest_mean`] = b.out;
      metrics[`${name}_input_mean`] = a.inp;
      metrics[`${name}_store_vs_input`] = a.out / a.inp - 1;
      metrics[`${name}_nearest_vs_input`] = b.out / b.inp - 1;
      metrics[`${name}_store_vs_nearest`] = a.out / b.out - 1;
    } catch (e) {
      notes[`${name}_error`] = String((e as Error).message ?? e);
    }
  }
  notes.config = { W, frames, tail, base, amp, seed: seed0, denoisers: names };
  reportResult({ scene: 'f16-history-check', renderer: 'denoiser', config: { frames, size: W }, valid: true, metrics, notes }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
