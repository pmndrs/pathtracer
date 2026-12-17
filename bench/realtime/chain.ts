/**
 * NRC pipeline (track N, M9; docs/internal/design/nrc-pipeline.md): the real-time chain both demo arms go through, identically.
 *
 *   path tracer (integrator.frame, N samples)  ->  pack (planes -> denoiser / upscaler textures)  ->  Denoiser `DiffuseSpecularDenoiser`
 *   (SVGF, demodulated diffuse + specular, remodulated)  ->  composite (+ sky)  ->  pmndrs/upscaler temporal path (render res -> display res)
 *
 * One `PipelineArm` per arm. Jitter has exactly one owner (`PipelineSettings.jitter`): `'sampler'` (the path tracer's pair 0, a different
 * point per pixel; the upscaler then runs with `jitter: false`), `'upscaler'` (the upscaler core's per-frame sequence: `nextJitter()` hands it to
 * the path tracer's `setCameraJitter` and to the denoiser's camera, and the upscaler reconstructs with it) or `'centre'` (no jitter). Motion is
 * jitter-free by construction (the planes project world points through the two unjittered cameras) and follows the `@pmndrs/motion-vectors`
 * contract: `.xy` NDC current - previous, `.z` the flag (2 camera-only, 0 no surface, 4 no previous position), `.w` the previous linear depth.
 *
 * Shared by `bench/nrc/pipeline-session.ts` (the cache arms) and `bench/realtime/session.ts` (the plain real-time kernel, P4.5 / P4.6, no cache):
 * the chain does not care what filled the frame planes.
 *
 * Per frame:  arm.beginFrame(encoder); { pt.encode(encoder, 1); arm.accumulate(encoder, pt.frameBuffers) } x N; arm.pack(encoder, N);
 *             submit; arm.post(camera, reset)  (the denoiser and the upscaler record and submit their own command buffers; no readback)
 */
import { DiffuseSpecularDenoiser } from 'denoiser/realtime';
import { ScalarReduction } from '@pmndrs/downsampler/webgpu';
import { UpscalerCore, type JitterOffset } from '@pmndrs/upscaler/core';
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import type { ArmOutput, DenoiserArm } from './denoiser-arm.ts';
import { HistoryConfidence, type ConfidenceSettings, type WorldBox } from './confidence.ts';
import { F16_ROUND_WGSL } from './f16-round.ts';
import { AUTO_EXPOSURE, cameraKey, cross, norm, PIPE_FAR, PIPE_NEAR, projectionMatrix, sub, viewMatrix } from './chain-math.ts';

export { PIPE_FAR, PIPE_NEAR, projectionMatrix, resample, viewMatrix, worldMatrix } from './chain-math.ts';


const TEX = GPUTextureUsage.TEXTURE_BINDING;
const COPY_DST_T = GPUTextureUsage.COPY_DST;
const COPY_SRC_T = GPUTextureUsage.COPY_SRC;

// ---------------------------------------------------------------- WGSL

/** Per-pixel sums over the N samples of a frame (6 vec4 per pixel): beauty, diffuse-class radiance, specular-class radiance, albedo factor, specular factor, emission (P4.5a). */
const SUM_VEC4 = 6;

const ACCUM_WGSL = /* wgsl */ `
struct P { n: u32, clampY: f32, historyLimit: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> planes: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sums: array<vec4f>;

@compute @workgroup_size(64)
fn pipeAccumulate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let n = p.n;
  if (i >= n) { return; }
  let aF = planes[4u * n + i];
  let sF = planes[5u * n + i];
  let beauty = accum[i].xyz;
  let y = dot(beauty, vec3f(0.2126, 0.7152, 0.0722));
  let weight = select(1.0, p.clampY / max(y, 1e-8), p.clampY > 0.0 && y > p.clampY);
  sums[i] += vec4f(beauty * weight, 1.0);
  // SVGF estimates temporal variance from changes in its input. A cumulative
  // mean eventually changes very little, even where the image is still grainy.
  // Bound the signal history while keeping the raw beauty sum above exact.
  let count = sums[n + i].w;
  var keep = 1.0;
  var nextCount = count + 1.0;
  if (p.historyLimit > 0u && count >= f32(p.historyLimit)) {
    nextCount = f32(p.historyLimit);
    keep = (nextCount - 1.0) / count;
  }
  sums[n + i] = vec4f(sums[n + i].xyz * keep + planes[i].xyz * aF.xyz * weight, nextCount);
  sums[2u * n + i] = sums[2u * n + i] * keep + vec4f(planes[n + i].xyz * sF.xyz * weight, 0.0);
  sums[3u * n + i] = sums[3u * n + i] * keep + aF;
  sums[4u * n + i] = sums[4u * n + i] * keep + sF;
  sums[5u * n + i] = sums[5u * n + i] * keep + vec4f(planes[6u * n + i].xyz * weight, 0.0);
}
`;

/**
 * Pack: sums / N and the last sample's guides -> one buffer of texture rows (copied to the textures after). Sections, each `rows` rows of a
 * 256-byte aligned stride: 0..7 rgba16float (raw beauty, diffuse demod, specular demod, albedo factor, specular factor, normal, motion, emission), then
 * 8..12 r32float (viewZ, motionZ, roughness, diffuse hit distance, specular hit distance).
 */
const PACK_WGSL = /* wgsl */ `
struct P { w: u32, h: u32, spp: f32, stride8: u32, stride4: u32, base4: u32, reset: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> sums: array<vec4f>;
@group(0) @binding(2) var<storage, read> planes: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> outWords: array<u32>;

fn put16(section: u32, x: u32, y: u32, v: vec4f) {
  let i = (section * p.h * p.stride8 + y * p.stride8 + x) * 2u;
  outWords[i] = pack2x16float(v.xy);
  outWords[i + 1u] = pack2x16float(v.zw);
}
fn put32(section: u32, x: u32, y: u32, v: f32) {
  outWords[p.base4 + section * p.h * p.stride4 + y * p.stride4 + x] = bitcast<u32>(v);
}
fn clampHalf(v: vec4f) -> vec4f { return clamp(v, vec4f(-65000.0), vec4f(65000.0)); }

@compute @workgroup_size(8, 8)
fn pipePack(@builtin(global_invocation_id) gid: vec3u) {
  let x = gid.x;
  let y = gid.y;
  if (x >= p.w || y >= p.h) { return; }
  let n = p.w * p.h;
  let i = y * p.w + x;
  let inv = 1.0 / p.spp;
  let beauty = sums[i].xyz * inv;
  let signalInv = 1.0 / max(1.0, sums[n + i].w);
  let aF = max(sums[3u * n + i].xyz, vec3f(1e-6));
  let sF = max(sums[4u * n + i].xyz, vec3f(1e-6));
  let diffuse = sums[n + i].xyz / aF;   // sum of re-modulated radiance / sum of factors = radiance / mean factor
  let specular = sums[2u * n + i].xyz / sF;
  let nz = planes[2u * n + i];
  let mo = planes[3u * n + i];
  put16(0u, x, y, clampHalf(vec4f(beauty, 1.0)));
  put16(1u, x, y, clampHalf(vec4f(diffuse, 1.0)));
  put16(2u, x, y, clampHalf(vec4f(specular, 1.0)));
  put16(3u, x, y, vec4f(aF * signalInv, sums[3u * n + i].w * signalInv));   // w: share of specular-class samples
  put16(4u, x, y, vec4f(sF * signalInv, sums[4u * n + i].w * signalInv));   // w: share of samples whose primary ray hit
  put16(5u, x, y, vec4f(nz.xyz, 0.0));
  // Motion in the @pmndrs/motion-vectors contract: .z flag (0 no surface, 2 camera-only: the planes' motion is the camera's, V124;
  // 4 no previous position: a cut, or the point was behind the previous camera), .w the previous linear depth (-(viewZ + motionZ)).
  var motion = vec4f(0.0);
  if (nz.w < 0.0) {
    let prevDepth = -(nz.w + mo.w);
    if (p.reset == 1u || !(prevDepth > 0.0)) { motion = vec4f(0.0, 0.0, 4.0, 0.0); }
    else { motion = vec4f(mo.xy, 2.0, prevDepth); }
  }
  put16(6u, x, y, motion);
  put16(7u, x, y, clampHalf(vec4f(sums[5u * n + i].xyz * signalInv, 1.0)));   // emission: mean over the samples, added back after the filter
  put32(0u, x, y, nz.w);
  put32(1u, x, y, mo.w);
  put32(2u, x, y, mo.z);
  put32(3u, x, y, planes[i].w);
  put32(4u, x, y, planes[n + i].w);
}
`;

/** Device depth from viewZ (three's WebGPU projection; a miss, viewZ 0, is the far plane). */
const DEPTH_WGSL = /* wgsl */ `
struct P { near: f32, far: f32, _a: f32, _b: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var viewZ: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(q * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
  let z = textureLoad(viewZ, vec2u(pos.xy), 0).r;
  if (z >= 0.0) { return 1.0; }
  let d = -z;
  return clamp(p.far * (d - p.near) / (d * (p.far - p.near)), 0.0, 1.0);
}
`;

/**
 * Denoised diffuse + specular (remodulated) + the emission plane (primary-visible emitters, the sky behind a primary miss, mirror-seen emitters: noise-free, never filtered, P4.5a);
 * the raw beauty where the primary ray missed (the denoiser outputs 0 there; it holds the sky already).
 */
const COMPOSITE_WGSL = /* wgsl */ `
@group(0) @binding(0) var diffuse: texture_2d<f32>;
@group(0) @binding(1) var specular: texture_2d<f32>;
@group(0) @binding(2) var raw: texture_2d<f32>;
@group(0) @binding(3) var specF: texture_2d<f32>;
@group(0) @binding(4) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var emission: texture_2d<f32>;
@compute @workgroup_size(8, 8)
fn pipeComposite(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(outColor);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let q = gid.xy;
  let seen = textureLoad(specF, q, 0).w > 0.5;
  // Pack wrote the mean of "seen" flags into specF.w: a pixel whose samples all missed keeps its raw (sky) value.
  var c = textureLoad(raw, q, 0).xyz;
  if (seen) { c = textureLoad(diffuse, q, 0).xyz + textureLoad(specular, q, 0).xyz + textureLoad(emission, q, 0).xyz; }
  textureStore(outColor, q, vec4f(max(c, vec3f(0.0)), 1.0));
}
`;

/**
 * The same composite for an external arm that returns demodulated signals (`ArmOutput` `split` with `remodulated: false`): diffuse x albedo factor + specular x specular factor
 * + emission, where the primary ray hit; the raw beauty elsewhere.
 */
const COMPOSITE_REMOD_WGSL = /* wgsl */ `
@group(0) @binding(0) var diffuse: texture_2d<f32>;
@group(0) @binding(1) var specular: texture_2d<f32>;
@group(0) @binding(2) var raw: texture_2d<f32>;
@group(0) @binding(3) var specF: texture_2d<f32>;
@group(0) @binding(4) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var emission: texture_2d<f32>;
@group(0) @binding(6) var albedo: texture_2d<f32>;
@compute @workgroup_size(8, 8)
fn pipeCompositeRemod(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(outColor);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let q = gid.xy;
  let sf = textureLoad(specF, q, 0);
  var c = textureLoad(raw, q, 0).xyz;
  if (sf.w > 0.5) {
    c = textureLoad(diffuse, q, 0).xyz * textureLoad(albedo, q, 0).xyz + textureLoad(specular, q, 0).xyz * sf.xyz + textureLoad(emission, q, 0).xyz;
  }
  textureStore(outColor, q, vec4f(max(c, vec3f(0.0)), 1.0));
}
`;

/**
 * Temporal accumulation of the emission plane (V7.4, `PipelineSettings.emissionTemporal`): with `integrator.frameMedia` the plane holds the camera ray's single scattering in a medium, which is noisy
 * (a stochastic distance / light) and bypasses SVGF. History reprojected with the (jitter-free) motion vector at this pixel's first vertex, bilinear, exponential blend 1 / min(n, ceil(1 / alpha)); no spatial filter.
 * History is dropped off screen, on a cut, and (clip > 0) clipped to mean +- clip x sigma of the current 3x3 (a variance clip, the usual TAA ghost control).
 */
const EMIS_TEMPORAL_WGSL = /* wgsl */ `
struct P { w: u32, h: u32, alpha: f32, clip: f32, reset: u32, validate: u32, depthTol: f32, normalMin: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var motion: texture_2d<f32>;
@group(0) @binding(3) var prev: texture_2d<f32>;
@group(0) @binding(4) var outH: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var curZ: texture_2d<f32>;
@group(0) @binding(6) var prevZ: texture_2d<f32>;
@group(0) @binding(7) var curN: texture_2d<f32>;
@group(0) @binding(8) var prevN: texture_2d<f32>;
@compute @workgroup_size(8, 8)
fn pipeEmisTemporal(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.w || gid.y >= p.h) { return; }
  let q = vec2i(gid.xy);
  let size = vec2i(i32(p.w), i32(p.h));
  // P4.5e: p.validate = validity mode (low byte, V925) | spill flags << 8 (0 = the V7.4 / V925 pass unchanged): 1 = blend and clip in a tonemapped space
  // (x / (1 + max(x)), Karis' resolve), 2 = no history where this frame's 3x3 emission is all zero (write the current sample), 4 = nearest history tap across a large emission gradient.
  let vmode = p.validate & 0xffu;
  let spill = p.validate >> 8u;
  let tmS = (spill & 1u) != 0u;
  let c = textureLoad(cur, q, 0).xyz;
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var nbMax = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      var v = textureLoad(cur, clamp(q + vec2i(dx, dy), vec2i(0), size - 1), 0).xyz;
      nbMax = max(nbMax, max(v.x, max(v.y, v.z)));
      if (tmS) { v = pipeEmTm(v); }
      m1 += v;
      m2 += v * v;
    }
  }
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));
  let mv = textureLoad(motion, q, 0);
  let mo = mv.xy;
  let ndc = vec2f((f32(q.x) + 0.5) / f32(p.w) * 2.0 - 1.0, 1.0 - (f32(q.y) + 0.5) / f32(p.h) * 2.0);
  let pn = ndc - mo;
  let pp = vec2f((pn.x * 0.5 + 0.5) * f32(p.w) - 0.5, (0.5 - pn.y * 0.5) * f32(p.h) - 0.5);
  let f = floor(pp);
  let t = pp - f;
  let i0 = vec2i(f);
  var h = vec4f(0.0);
  var ok = p.reset == 0u && i0.x >= 0 && i0.y >= 0 && i0.x + 1 < size.x && i0.y + 1 < size.y;
  if (ok) {
    var a = textureLoad(prev, i0, 0);
    var b = textureLoad(prev, i0 + vec2i(1, 0), 0);
    var cc = textureLoad(prev, i0 + vec2i(0, 1), 0);
    var d = textureLoad(prev, i0 + vec2i(1, 1), 0);
    // P4.5e spill flag 4: across a large emission gradient (a lamp edge) take the nearest tap, not a bilinear mix of 480 and 0
    let gA = max(a.x, max(a.y, a.z));
    let gB = max(b.x, max(b.y, b.z));
    let gC = max(cc.x, max(cc.y, cc.z));
    let gD = max(d.x, max(d.y, d.z));
    let nearest = (spill & 4u) != 0u && max(max(gA, gB), max(gC, gD)) > 4.0 * min(min(gA, gB), min(gC, gD)) + 0.5;
    let kN = i32(round(t.x)) + 2 * i32(round(t.y));
    if (tmS) {
      a = vec4f(pipeEmTm(a.xyz), a.w);
      b = vec4f(pipeEmTm(b.xyz), b.w);
      cc = vec4f(pipeEmTm(cc.xyz), cc.w);
      d = vec4f(pipeEmTm(d.xyz), d.w);
    }
    // validate == 3: exact test, bypassed where the motion is zero (a still camera in a static scene cannot disocclude: the sub-pixel jitter alone flips a silhouette pixel's surface, which is what the plane's AA averages)
    if (vmode == 0u || (vmode == 3u && length(mo * vec2f(size) * 0.5) < 0.02)) {
      h = mix(mix(a, b, t.x), mix(cc, d, t.x), t.y);
      if (nearest) { h = array<vec4f, 4>(a, b, cc, d)[kN]; }
      ok = h.w >= 1.0;
    } else {
      // V925: per-tap validity (SVGF's test): the previous frame's depth and normal at the tap must match what THIS pixel's surface had there (motion.w = its previous depth,
      // the surface's own normal is static). A tap on the lamp the surface was hidden behind (a disocclusion) fails the depth test; the weights are renormalised over the valid taps, none valid = restart.
      let zc = textureLoad(curZ, q, 0).x;
      let nc = textureLoad(curN, q, 0).xyz;
      let pd = mv.w;
      // validate == 2 (range): a tap is valid when its previous depth lies in the range of the PREVIOUS depths of this pixel's 3x3 neighbourhood (the surfaces this pixel could have shown
      // under sub-pixel jitter: a silhouette pixel flips between a lamp and the wall every frame), not only at this pixel's own surface; the normal test is dropped.
      var lo = 1e30;
      var hi = 0.0;
      var nbMiss = false;
      if (vmode == 2u) {
        for (var dy = -1; dy <= 1; dy++) {
          for (var dx = -1; dx <= 1; dx++) {
            let nq = clamp(q + vec2i(dx, dy), vec2i(0), size - 1);
            let nz = textureLoad(motion, nq, 0).w;
            if (nz > 0.0) { lo = min(lo, nz); hi = max(hi, nz); } else { nbMiss = true; }
          }
        }
      }
      var bw = array<f32, 4>((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
      if (nearest) { bw = array<f32, 4>(0.0, 0.0, 0.0, 0.0); bw[kN] = 1.0; }
      let hs = array<vec4f, 4>(a, b, cc, d);
      var wsum = 0.0;
      var acc = vec4f(0.0);
      for (var k = 0; k < 4; k++) {
        let tq = i0 + vec2i(k & 1, k >> 1);
        let zp = textureLoad(prevZ, tq, 0).x;
        var good = hs[k].w >= 1.0;
        if (vmode == 2u) {
          if (zp < 0.0) { good = good && hi > 0.0 && -zp >= lo * (1.0 - p.depthTol) && -zp <= hi * (1.0 + p.depthTol); }
          else { good = good && (nbMiss || zc >= 0.0); }
        } else if (zc < 0.0) {
          good = good && zp < 0.0 && abs(-zp - pd) <= p.depthTol * max(pd, 1e-3) && dot(textureLoad(prevN, tq, 0).xyz, nc) >= p.normalMin;
        } else {
          good = good && zp >= 0.0;
        }
        if (good) {
          wsum += bw[k];
          acc += bw[k] * hs[k];
        }
      }
      ok = wsum > 1e-3;
      if (ok) { h = acc / wsum; }
    }
  }
  // P4.5e spill flag 2: no lamp anywhere in this frame's 3x3: no history (the current sample, 0, is written and the count restarts)
  if ((spill & 2u) != 0u && nbMax <= 0.0) { ok = false; }
  let cap = ceil(1.0 / max(p.alpha, 1e-4));
  var n = 1.0;
  var out = c;
  if (ok) {
    var hist = h.xyz;
    if (p.clip > 0.0) { hist = clamp(hist, mean - p.clip * sigma, mean + p.clip * sigma); }
    n = min(h.w + 1.0, cap);
    if (tmS) { out = pipeEmTmInv(mix(hist, pipeEmTm(c), 1.0 / n)); } else { out = mix(hist, c, 1.0 / n); }
  }
  // V910: the history is rgba16float and a storage-texture store of an f32 TRUNCATES on Apple / Metal (V905) and D3D12 (where pack2x16float truncates too): round to nearest even
  // on the f32 bits here (f16-round.ts; the count n is an integer <= 2048, exact either way).
  textureStore(outH, q, f16Round4(vec4f(out, n)));
}
// P4.5e: Reinhard on the max channel (hue-preserving) and its inverse, for the tonemapped blend (spill flag 1)
fn pipeEmTm(x: vec3f) -> vec3f { return x / (1.0 + max(x.x, max(x.y, x.z))); }
fn pipeEmTmInv(y: vec3f) -> vec3f { return y / max(1.0 - max(y.x, max(y.y, y.z)), 1e-6); }
${F16_ROUND_WGSL}`;

/** Per-pixel sum over frames of |L_t - L_(t-1)| (luminance), for the stability measure; read once at the end. */
const FLICKER_WGSL = /* wgsl */ `
struct P { w: u32, h: u32, measure: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var img: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<vec2f>; // (previous luminance, sum of |change|)
@compute @workgroup_size(8, 8)
fn pipeFlicker(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.w || gid.y >= p.h) { return; }
  let i = gid.y * p.w + gid.x;
  let l = dot(textureLoad(img, gid.xy, 0).xyz, vec3f(0.2126, 0.7152, 0.0722));
  var s = state[i];
  if (p.measure == 1u) { s.y += abs(l - s.x); }
  state[i] = vec2f(l, s.y);
}
`;

/**
 * Reactive mask for the upscaler (P4.6, R7): `r = strength * clamp(1 - (n - 1) / cap, 0, 1)` from the SVGF history length n (alpha of its
 * accumulation texture, 1 = fresh or disoccluded). Fresh pixels favour the current frame in the upscaler's accumulation, long histories do not.
 */
const reactiveWgsl = (withConfidence: boolean): string => /* wgsl */ `
struct P { cap: f32, strength: f32, confWeight: f32, _b: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var accum: texture_2d<f32>;
@group(0) @binding(2) var outMask: texture_storage_2d<rgba8unorm, write>;${withConfidence ? `
@group(0) @binding(3) var conf: texture_2d<f32>; // R7: 1 - confidence in .r` : ''}
@compute @workgroup_size(8, 8)
fn pipeReactive(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(outMask);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let n = textureLoad(accum, gid.xy, 0).w;
  ${withConfidence ? 'var' : 'let'} r = p.strength * clamp(1.0 - (n - 1.0) / p.cap, 0.0, 1.0);${withConfidence ? `
  r = max(r, p.confWeight * textureLoad(conf, gid.xy, 0).x);` : ''}
  textureStore(outMask, gid.xy, vec4f(r, 0.0, 0.0, 1.0));
}
`;
const REACTIVE_WGSL = reactiveWgsl(false);
const REACTIVE_CONF_WGSL = reactiveWgsl(true);

/** Display transform (the last stage of the chain): exposure, ACES fit (Narkowicz), sRGB encode, rgba8unorm. */
const TONEMAP_WGSL = /* wgsl */ `
struct P { exposure: f32, _a: f32, _b: f32, _c: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba8unorm, write>;
fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
fn encode(c: vec3f) -> vec3f { return select(12.92 * c, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c > vec3f(0.0031308)); }
@compute @workgroup_size(8, 8)
fn pipeTonemap(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(dst);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let c = max(textureLoad(src, gid.xy, 0).xyz, vec3f(0.0)) * p.exposure;
  textureStore(dst, gid.xy, vec4f(encode(aces(c)), 1.0));
}
`;

/**
 * OIDN input (the `oidn` denoiser): progressive mean of the raw beauty, albedo factor and normal while the camera stays still (reset on
 * motion or a cut), normal rotated to view space (OIDN's aux convention: x right, y up, z toward the camera; 0 where nothing was hit).
 */
const OIDN_PREP_WGSL = /* wgsl */ `
struct P { reset: u32, w: u32, h: u32, count: f32, right: vec4f, up: vec4f, back: vec4f }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var raw: texture_2d<f32>;
@group(0) @binding(2) var albedoIn: texture_2d<f32>;
@group(0) @binding(3) var normalIn: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> prog: array<vec4f>;
@group(0) @binding(5) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var outAlbedo: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var outNormal: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn pipeOidnPrep(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.w || gid.y >= p.h) { return; }
  let q = gid.xy;
  let i = (gid.y * p.w + gid.x) * 3u;
  var sc = vec4f(textureLoad(raw, q, 0).xyz, 0.0);
  var sa = vec4f(textureLoad(albedoIn, q, 0).xyz, 0.0);
  var sn = vec4f(textureLoad(normalIn, q, 0).xyz, 0.0);
  if (p.reset == 0u) {
    sc += prog[i];
    sa += prog[i + 1u];
    sn += prog[i + 2u];
  }
  prog[i] = sc;
  prog[i + 1u] = sa;
  prog[i + 2u] = sn;
  let inv = 1.0 / p.count;
  let l = length(sn.xyz);
  var nv = vec3f(0.0);
  if (l > 1e-6) {
    let u = sn.xyz / l;
    nv = vec3f(dot(u, p.right.xyz), dot(u, p.up.xyz), dot(u, p.back.xyz));
  }
  textureStore(outColor, q, vec4f(max(sc.xyz * inv, vec3f(0.0)), 1.0));
  textureStore(outAlbedo, q, vec4f(clamp(sa.xyz * inv, vec3f(0.0), vec3f(1.0)), 1.0));
  textureStore(outNormal, q, vec4f(nv, 1.0));
}
`;

/** OIDN network size (the Denoiser package's quality): fast = `*_small`, balanced = the base network, high = `*_large` (clean aux only). */
export type OidnQuality = 'fast' | 'balanced' | 'high';

export interface OidnArmSettings {
  /** Guides: albedo + normal (`rt_hdr_calb_cnrm*`; our 1-spp guides are nearly noise-free) or albedo only (`rt_hdr_alb*`). */
  aux: 'albedo+normal' | 'albedo';
  /** Network while the camera moves and until `stillSamples` still frames have accumulated. Default fast (the small network, every frame). */
  moving: OidnQuality;
  /** Network once `stillSamples` frames of a still camera have accumulated. Default balanced (the standard network). */
  still: OidnQuality;
  /** Still frames accumulated before the `still` network runs (mutracer-style: a few samples are enough for the standard net). Default 8. */
  stillSamples: number;
  /** After the `still` network ran, hold the frame: the arm stops tracing and denoising until the camera moves. Default true. */
  hold: boolean;
  precision: 'fp16' | 'fp32';
}

export const DEFAULT_OIDN_ARM: OidnArmSettings = { aux: 'albedo+normal', moving: 'fast', still: 'balanced', stillSamples: 8, hold: true, precision: 'fp16' };

type OidnDenoiser = { denoiseTextures(o: unknown): Promise<GPUTexture | undefined> };
declare const __BENCH_DENOISER_TZAS__: string | null | undefined;
/** One Denoiser per (device, quality, aux, precision), shared by both arms: a network switch reloads weights; calls are awaited in turn. */
const oidnInstances = new Map<string, { device: GPUDevice; denoiser: Promise<OidnDenoiser> }>();
function oidnFor(device: GPUDevice, quality: OidnQuality, aux: OidnArmSettings['aux'], precision: OidnArmSettings['precision']): Promise<OidnDenoiser> {
  const prec = precision === 'fp16' && device.features.has('shader-f16') ? 'fp16' : 'fp32';
  const key = `${quality}|${aux}|${prec}`;
  const hit = oidnInstances.get(key);
  if (hit && hit.device === device) return hit.denoiser;
  const tzaUrl = typeof __BENCH_DENOISER_TZAS__ === 'string' ? __BENCH_DENOISER_TZAS__ : undefined;
  if (!tzaUrl) throw new Error('OIDN: no weights (link the Denoiser checkout as the bench dev dependency `denoiser`)');
  const denoiser = import('denoiser').then(({ Denoiser }) => (Denoiser as unknown as { create(o: unknown): Promise<OidnDenoiser> }).create({ device, precision: prec, quality, tzaUrl }));
  oidnInstances.set(key, { device, denoiser });
  return denoiser;
}

// ---------------------------------------------------------------- arm

export interface PipelineSettings {
  /** Render (input) film. */
  width: number;
  height: number;
  /** Display (output) size; 2x the render film by default (960x540 -> 1920x1080). */
  displayWidth: number;
  displayHeight: number;
  /** SVGF options (`DiffuseSpecularDenoiser`); `remodulate` is always on. Default: the Denoiser's defaults (SVGF, anti-lag auto). */
  denoiser?: Record<string, unknown>;
  /** `DiffuseSpecularDenoiser` options of the 'recurrent' kind (the Denoiser's `RecurrentOptions`; `filter` and `remodulate` are set here). `denoiser` is used by 'svgf' only. */
  recurrent?: Record<string, unknown>;
  /** Which denoiser the arm runs (switchable with `setDenoiser`): 'svgf' (default), 'recurrent' (the Denoiser's recurrent filter), 'oidn', or 'none' (raw to the upscaler). */
  denoise?: DenoiserKind;
  oidn?: Partial<OidnArmSettings>;
  /** Upscaler runtime settings overrides (`Upscaler.settings`). */
  upscaler?: Record<string, unknown>;
  /**
   * Reactive mask from the SVGF history length (P4.6; `svgf` only; default off: the track N chain is unchanged). `cap`: frames of history after which a
   * pixel is no longer reactive (default 8); `strength`: mask value of a fresh pixel (default 1). Reads the denoiser's `accum` debug texture (internal API).
   */
  reactive?: { cap?: number; strength?: number } | false;
  /**
   * R7: renderer-driven history confidence (bench/realtime/confidence.ts): a light edit or a moved object lowers the confidence of the filters' histories, in the motion
   * copy both read and in the reactive mask (max with the history-length one; `reactive` absent = the length term is off, strength 0). Built here, switched at run time
   * with `setConfidence`. Default off: the chain is unchanged.
   */
  confidence?: ConfidenceSettings | false;
  /**
   * V7.4: temporal accumulation of the emission plane (plane 6) before it is added back after the filter (no spatial filter): `alpha` = the history's weight floor (default 0.1, SVGF's), `clip` = variance clip
   * in sigmas of the current 3x3 (0 = off, default). For `integrator.frameMedia` (the plane then holds the camera ray's single scattering). Default off: the track N chain is unchanged.
   */
  emissionTemporal?: { alpha?: number; clip?: number } | false;
  /**
   * Clip planes of the chain's camera (metres; default PIPE_NEAR / PIPE_FAR = 0.05 / 200). The denoiser treats viewZ beyond `far` as sky and outputs 0 there, so a scene
   * larger than 200 m from the camera (the WDAS cloud at ~1250) must raise it: `RealtimePipelineSession` derives it from the scene bounds.
   */
  near?: number;
  far?: number;
  /**
   * Who owns the camera jitter (one owner per pipeline). `'sampler'` (default): the path tracer's own per-pixel point, the upscaler runs with
   * `jitter: false`. `'upscaler'`: the upscaler core's per-frame sequence (`nextJitter()`; the kernels need `integrator.cameraJitter: 'engine'`).
   * `'centre'`: no jitter (pixel centres; aliased, for diagnosis).
   */
  jitter?: 'sampler' | 'upscaler' | 'centre';
}

const align = (n: number, a: number) => Math.ceil(n / a) * a;

/** Options of the arm's `DiffuseSpecularDenoiser` for a filter: `settings.denoiser` (svgf) or `settings.recurrent` (recurrent), then `overrides`; `remodulate` is always on. */
function denoiserConfig(s: PipelineSettings, filter: 'svgf' | 'recurrent', overrides: Record<string, unknown>): Record<string, unknown> {
  return filter === 'recurrent'
    ? { ...(s.recurrent ?? {}), ...overrides, filter: 'recurrent', remodulate: true }
    : { ...(s.denoiser ?? {}), ...overrides, remodulate: true };
}

export type PipelineStage = 'raw' | 'denoised' | 'final';
/** 'svgf' / 'recurrent': the Denoiser's `DiffuseSpecularDenoiser` with `filter: 'svgf'` (default) or `'recurrent'` (N11.3). */
export type DenoiserKind = 'svgf' | 'recurrent' | 'oidn' | 'none';

export interface PipelineFrameBuffers {
  accum: GPUBuffer;
  planes: GPUBuffer;
  /** Byte offset of plane 0 in `planes` (the wavefront keeps the planes in the accumulator's tail, P4.1b; the megakernel's own buffer starts at 0). Must be a valid storage binding offset (256-byte aligned). */
  planesOffset?: number;
}

/** The render-resolution resources of a `PipelineArm` (everything whose size follows `width x height`); `create` and `setRenderSize` both allocate through it. */
function allocRenderSize(device: GPUDevice, label: string, w: number, h: number, reactive: boolean, emission: boolean) {
  const n = w * h;
  const sums = device.createBuffer({ label: `${label} sums`, size: n * SUM_VEC4 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const stride8 = align(w * 8, 256) / 8;
  const stride4 = align(w * 4, 256) / 4;
  const base4 = 8 * h * stride8 * 2;
  const packWords = base4 + 5 * h * stride4;
  const packBuf = device.createBuffer({ label: `${label} pack`, size: packWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const mk = (name: string, format: GPUTextureFormat, usage = TEX | COPY_DST_T | COPY_SRC_T) => device.createTexture({ label: `${label} ${name}`, size: { width: w, height: h }, format, usage });
  const tex = {
    raw: mk('raw', 'rgba16float'),
    diffuse: mk('diffuse', 'rgba16float'),
    specular: mk('specular', 'rgba16float'),
    albedo: mk('albedo', 'rgba16float'),
    specF: mk('specF', 'rgba16float'),
    normal: mk('normal', 'rgba16float'),
    motion: mk('motion', 'rgba16float'),
    emission: mk('emission', 'rgba16float'),
    viewZ: mk('viewZ', 'r32float'),
    motionZ: mk('motionZ', 'r32float'),
    roughness: mk('roughness', 'r32float'),
    hitD: mk('hitD', 'r32float'),
    hitS: mk('hitS', 'r32float'),
  };
  const depth = mk('depth', 'depth32float', TEX | GPUTextureUsage.RENDER_ATTACHMENT);
  const color = mk('color', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING | COPY_SRC_T | COPY_DST_T);
  const oidnTex = { color: mk('oidn color', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING), albedo: mk('oidn albedo', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING), normal: mk('oidn normal', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING) };
  const oidnProg = device.createBuffer({ label: `${label} oidn progressive`, size: n * 3 * 16, usage: GPUBufferUsage.STORAGE });
  const reactiveMask = reactive ? mk('reactive', 'rgba8unorm', TEX | GPUTextureUsage.STORAGE_BINDING) : undefined;
  const emisHist = emission ? ([mk('emission history a', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING | COPY_SRC_T), mk('emission history b', 'rgba16float', TEX | GPUTextureUsage.STORAGE_BINDING | COPY_SRC_T)] as [GPUTexture, GPUTexture]) : undefined;
  const emisPrev = emission ? { viewZ: mk('emission prev viewZ', 'r32float'), normal: mk('emission prev normal', 'rgba16float') } : undefined;
  return { sums, stride8, stride4, base4, packBuf, tex, depth, color, oidnTex, oidnProg, reactiveMask, emisHist, emisPrev };
}

function depthBindGroup(device: GPUDevice, pipe: GPURenderPipeline, params: GPUBuffer, viewZ: GPUTexture): GPUBindGroup {
  return device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: viewZ.createView() }] });
}

export class PipelineArm {
  readonly device!: GPUDevice;
  readonly s!: PipelineSettings;
  denoiser!: DiffuseSpecularDenoiser;
  upscalePath: 'temporal' | 'spatial' | 'bilinear' = 'temporal';
  private activePath = this.upscalePath;
  /** The upscaler's engine-free core (`@pmndrs/upscaler/core`): our textures go in as they are. */
  readonly upscaler!: UpscalerCore;
  /** This frame's camera jitter (pixels, x right, y down; [0, 0] unless the upscaler owns it). Set by `nextJitter()`. */
  jitter: JitterOffset = { x: 0, y: 0 };
  /** N11.18: A-SVGF gradient samples of this frame for SVGF's `antiLag: 'gradient'` (one texel per 3 x 3 stratum); null = none (the option then sees no valid sample). */
  gradient: { diffuse: GPUTexture; specular: GPUTexture } | null = null;
  private sums!: GPUBuffer;
  private packBuf!: GPUBuffer;
  private readonly packParams!: GPUBuffer;
  private readonly accumParams!: GPUBuffer;
  private readonly accumPipe!: GPUComputePipeline;
  private readonly packPipe!: GPUComputePipeline;
  private readonly compositePipe!: GPUComputePipeline;
  private readonly depthPipe!: GPURenderPipeline;
  private depthParams!: GPUBuffer;
  private depthGroup!: GPUBindGroup;
  private readonly flickerPipe!: GPUComputePipeline;
  private packGroup: GPUBindGroup | null = null;
  private accumGroup: GPUBindGroup | null = null;
  private accumKey: GPUBuffer | null = null;
  private accumOffsetKey = '';
  private stride8!: number;
  private stride4!: number;
  private base4!: number;
  /** Render-res input textures (rgba16float sections 0..7, r32float 8..12). */
  tex!: Record<'raw' | 'diffuse' | 'specular' | 'albedo' | 'specF' | 'normal' | 'motion' | 'emission' | 'viewZ' | 'motionZ' | 'roughness' | 'hitD' | 'hitS', GPUTexture>;
  depth!: GPUTexture;
  /** Denoised + composited colour (render res): the upscaler's input. */
  color!: GPUTexture;
  /** Reactive mask (rgba8unorm, `.r`, render res; only with `settings.reactive`) and the display-referred output (rgba8unorm sRGB, display res). */
  reactiveMask?: GPUTexture;
  display!: GPUTexture;
  private readonly reactivePipe?: GPUComputePipeline;
  private readonly reactiveParams?: GPUBuffer;
  private readonly tonemapPipe!: GPUComputePipeline;
  private readonly tonemapParams!: GPUBuffer;
  /** V7.4 emission history (ping-pong rgba16float, count in alpha) and its pass; only with `settings.emissionTemporal`. */
  private emisHist?: [GPUTexture, GPUTexture];
  /** V925: last frame's viewZ and normal (copied at the end of every emission pass), for the history validity test. */
  private emisPrev?: { viewZ: GPUTexture; normal: GPUTexture };
  private readonly emisPipe?: GPUComputePipeline;
  private readonly emisParams?: GPUBuffer;
  private emisIndex = 0;
  /** Runtime switches of the emission plane's temporal pass (when it exists): `alpha`, `clip`; `enabled` false adds the plane's current frame unfiltered. */
  emissionTemporal: { enabled: boolean; alpha: number; clip: number; /** V925: history validity test (0 = off): max relative depth error of a tap */ validateDepth?: number; /** min cos of the normals (default 0.9) */ validateNormal?: number; /** V925: test against the depth range of the 3x3 neighbourhood instead of the pixel's own depth (keeps jittered silhouettes) */ validateRange?: boolean; /** V925: exact test, but no test where the motion vector is (nearly) zero */ validateStill?: boolean; /** P4.5e spill flags (0 / absent = off): 1 tonemapped blend + clip, 2 no history where this frame's 3x3 emission is zero, 4 nearest tap across a lamp edge */ spill?: number } = { enabled: true, alpha: 0.1, clip: 0 };
  /** The stage the display transform reads (`tonemap`); default 'final' (the upscaler's output). */
  private tonemapStageName: PipelineStage = 'final';
  setTonemapStage(stage: PipelineStage): void {
    if (stage === this.tonemapStageName) return;
    this.tonemapStageName = stage;
    this.tonemapGroup = null;
  }
  private tonemapGroup: GPUBindGroup | null = null;
  private prevView: Float32Array | null = null;
  private prevProj: Float32Array | null = null;
  private resetNext = true;
  private flicker: { state: GPUBuffer; params: GPUBuffer; group: GPUBindGroup; w: number; h: number; frames: number }[] = [];
  /** The denoiser this arm runs, and the OIDN settings (`setDenoiser`). */
  kind: DenoiserKind = 'svgf';
  oidn: OidnArmSettings = { ...DEFAULT_OIDN_ARM };
  private readonly oidnPrepPipe!: GPUComputePipeline;
  private readonly oidnParams!: GPUBuffer;
  private oidnProg!: GPUBuffer;
  private oidnTex!: { color: GPUTexture; albedo: GPUTexture; normal: GPUTexture };
  private oidnGroup: GPUBindGroup | null = null;
  /** OIDN: frames in the progressive mean, the camera they share, and whether the still frame is held. */
  private oidnCount = 0;
  private oidnCamera = '';
  private oidnHeld = false;
  /** R7: the renderer-driven confidence pass (with `settings.confidence`) and whether it runs: `setConfidence` switches it per variant. */
  confidence?: HistoryConfidence;
  confidenceOn = false;
  /** The motion texture the upscaler reads this frame (the confidence copy, or the kernel's plane). */
  private upscaleMotion: GPUTexture | null = null;
  /** With `settings.reactive`: whether the mask is passed to the upscaler (runtime A/B switch; the mask pass itself always runs). */
  reactiveEnabled = true;
  /** What the last `post` ran (the OIDN network and spp, or the denoiser kind). */
  lastDenoiser = '';
  /** The external arm (`setArm`), or null for the built-in `kind` branches. */
  private external: DenoiserArm | null = null;
  /** Wall ms around the external arm's `dispatch` in the last `post` (null with no arm). The number to read for async arms; sync ones also have `arm.gpuMs()`. */
  lastArmMs: number | null = null;
  private compositeRemodPipe: GPUComputePipeline | null = null;

  private constructor(init: Record<string, unknown>) {
    Object.assign(this, init);
  }

  static async create(device: GPUDevice, s: PipelineSettings, label: string): Promise<PipelineArm> {
    const { width: w, height: h } = s;
    const n = w * h;
    const packParams = device.createBuffer({ label: `${label} pack params`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const accumParams = device.createBuffer({ label: `${label} accum params`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(accumParams, 0, new Uint32Array([n, 0, 0, 0]));
    // R7: the confidence mask rides the reactive pass; without the length term configured it runs with strength 0 (only the renderer-driven part).
    const reactiveCfg = s.reactive || (s.confidence ? { cap: 8, strength: 0 } : false);
    const et = s.emissionTemporal || undefined;
    const { sums, stride8, stride4, base4, packBuf, tex, depth, color, oidnTex, oidnProg, reactiveMask, emisHist, emisPrev } = allocRenderSize(device, label, w, h, !!reactiveCfg, !!et);
    const oidnParams = device.createBuffer({ label: `${label} oidn params`, size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const module = (code: string, name: string) => device.createShaderModule({ label: `${label} ${name}`, code });
    const [tonemapPipe, reactivePipe, accumPipe, packPipe, compositePipe, flickerPipe, oidnPrepPipe, depthPipe] = await Promise.all([
      device.createComputePipelineAsync({ label: `${label} tonemap`, layout: 'auto', compute: { module: module(TONEMAP_WGSL, 'tonemap'), entryPoint: 'pipeTonemap' } }),
      reactiveCfg ? device.createComputePipelineAsync({ label: `${label} reactive`, layout: 'auto', compute: { module: module(s.confidence ? REACTIVE_CONF_WGSL : REACTIVE_WGSL, 'reactive'), entryPoint: 'pipeReactive' } }) : Promise.resolve(undefined),
      device.createComputePipelineAsync({ label: `${label} accumulate`, layout: 'auto', compute: { module: module(ACCUM_WGSL, 'accumulate'), entryPoint: 'pipeAccumulate' } }),
      device.createComputePipelineAsync({ label: `${label} pack`, layout: 'auto', compute: { module: module(PACK_WGSL, 'pack'), entryPoint: 'pipePack' } }),
      device.createComputePipelineAsync({ label: `${label} composite`, layout: 'auto', compute: { module: module(COMPOSITE_WGSL, 'composite'), entryPoint: 'pipeComposite' } }),
      device.createComputePipelineAsync({ label: `${label} flicker`, layout: 'auto', compute: { module: module(FLICKER_WGSL, 'flicker'), entryPoint: 'pipeFlicker' } }),
      device.createComputePipelineAsync({ label: `${label} oidn prep`, layout: 'auto', compute: { module: module(OIDN_PREP_WGSL, 'oidn prep'), entryPoint: 'pipeOidnPrep' } }),
      device.createRenderPipelineAsync({
        label: `${label} depth`,
        layout: 'auto',
        vertex: { module: module(DEPTH_WGSL, 'depth'), entryPoint: 'vs' },
        fragment: { module: module(DEPTH_WGSL, 'depth'), entryPoint: 'fs', targets: [] },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
        primitive: { topology: 'triangle-list' },
      }),
    ]);
    const depthParams = device.createBuffer({ label: `${label} depth params`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(depthParams, 0, new Float32Array([s.near ?? PIPE_NEAR, s.far ?? PIPE_FAR, 0, 0]));
    const depthGroup = depthBindGroup(device, depthPipe, depthParams, tex.viewZ);

    const denoiser = new DiffuseSpecularDenoiser(device, denoiserConfig(s, s.denoise === 'recurrent' ? 'recurrent' : 'svgf', {}) as never);
    denoiser.configure({ width: w, height: h });
    const tonemapParams = device.createBuffer({ label: `${label} tonemap params`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(tonemapParams, 0, new Float32Array([1, 0, 0, 0]));
    const display = device.createTexture({ label: `${label} display`, size: { width: s.displayWidth, height: s.displayHeight }, format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING | TEX | COPY_SRC_T });
    const reactiveParams = reactiveCfg ? device.createBuffer({ label: `${label} reactive params`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) : undefined;
    if (reactiveParams && reactiveCfg) device.queue.writeBuffer(reactiveParams, 0, new Float32Array([reactiveCfg.cap ?? 8, reactiveCfg.strength ?? 1, 0, 0]));
    const emisPipe = et ? await device.createComputePipelineAsync({ label: `${label} emission temporal`, layout: 'auto', compute: { module: module(EMIS_TEMPORAL_WGSL, 'emission temporal'), entryPoint: 'pipeEmisTemporal' } }) : undefined;
    const emisParams = et ? device.createBuffer({ label: `${label} emission params`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) : undefined;
    const upscaler = new UpscalerCore({ device });
    upscaler.configure({ displayWidth: s.displayWidth, displayHeight: s.displayHeight, renderWidth: w, renderHeight: h, path: 'temporal', jitter: s.jitter === 'upscaler' });
    await upscaler.prepare();
    Object.assign(upscaler.settings, s.upscaler ?? {});
    // The accumulate and pack groups need the kernel's planes buffer: built on the first `accumulate`.
    const arm = new PipelineArm({ device, s, denoiser, filter: s.denoise === 'recurrent' ? 'recurrent' : 'svgf', upscaler, sums, packBuf, packParams, accumParams, accumPipe, packPipe, compositePipe, depthPipe, depthParams, depthGroup, flickerPipe, stride8, stride4, base4, tex, depth, color, oidnPrepPipe, oidnParams, oidnProg, oidnTex, display, reactiveMask, reactivePipe, reactiveParams, tonemapPipe, tonemapParams, emisHist, emisPrev, emisPipe, emisParams });
    if (et) arm.emissionTemporal = { enabled: true, alpha: et.alpha ?? 0.1, clip: et.clip ?? 0 };
    if (s.confidence) arm.confidence = await HistoryConfidence.create(device, w, h, s.confidence);
    arm.setDenoiser(s.denoise ?? 'svgf', s.oidn ?? {});
    return arm;
  }

  /**
   * Issue #40 item 4: changes the render (input) size, and with `display` the display size, WITHOUT recompiling anything: every pipeline (accumulate, pack, composite, tonemap,
   * the denoiser's, the upscaler's) is kept; the render-resolution textures and buffers are destroyed and allocated again at the new size (`allocRenderSize`), the denoiser
   * is `configure`d (it destroys and allocates its own targets) and so is the upscaler core. REALLOCATES rather than keeping the largest size seen: the denoiser's and the
   * upscaler's textures are sized by `configure` and a texture view cannot be a sub-rectangle of them, so a "largest allocation" would need the filters to take a viewport, which neither does.
   * The cost is a handful of texture / buffer creations (no shader work); a controller should still switch rarely (hysteresis).
   *
   * HISTORY IS CUT: every denoiser, upscaler, OIDN and emission history is on the old grid (a texel has a different footprint), so the next `post` resets them all, as after
   * a camera cut. The upscaler could keep its history across a scale change in principle (it reprojects by motion vectors), but its history texture is reallocated by
   * `configure` and the temporal weights assume a fixed render / display ratio per sequence, so this cuts it rather than guess. A call with the current size does nothing at all
   * (the frames that follow are bit-identical to no call). The caller must also give the path tracer the same film (`kernel.setFilm`) before the next frame: `RealtimePipelineSession.setRenderSize` does both.
   */
  async setRenderSize(width: number, height: number, display?: { width: number; height: number }): Promise<void> {
    width = Math.round(width);
    height = Math.round(height);
    const dw = display ? Math.round(display.width) : this.s.displayWidth;
    const dh = display ? Math.round(display.height) : this.s.displayHeight;
    if (!(width >= 1 && height >= 1 && dw >= 1 && dh >= 1)) throw new Error(`PipelineArm.setRenderSize: sizes must be at least 1 (got ${width}x${height} -> ${dw}x${dh})`);
    // The arms of one session may share one settings object (the session's), so what an arm holds is read from its own textures, never from `s`.
    const sameRender = width === this.tex.raw.width && height === this.tex.raw.height;
    const sameDisplay = dw === this.display.width && dh === this.display.height;
    if (sameRender && sameDisplay) return;
    const s = this.s;
    s.width = width;
    s.height = height;
    s.displayWidth = dw;
    s.displayHeight = dh;
    const label = this.tex.raw.label.replace(/ raw$/, '');
    if (!sameRender) {
      for (const b of [this.sums, this.packBuf, this.oidnProg]) b.destroy();
      for (const t of [...Object.values(this.tex), ...Object.values(this.oidnTex), this.depth, this.color, ...(this.reactiveMask ? [this.reactiveMask] : []), ...(this.emisHist ?? []), ...(this.emisPrev ? Object.values(this.emisPrev) : [])]) t.destroy();
      for (const f of this.flicker) {
        f.state.destroy();
        f.params.destroy();
      }
      this.flicker = [];
      s.width = width;
      s.height = height;
      Object.assign(this, allocRenderSize(this.device, label, width, height, !!this.reactiveMask, !!this.emisHist));
      this.depthGroup = depthBindGroup(this.device, this.depthPipe, this.depthParams, this.tex.viewZ);
      this.device.queue.writeBuffer(this.accumParams, 0, new Uint32Array([width * height]));
      this.accumGroup = null;
      this.packGroup = null;
      this.accumKey = null;
      this.accumOffsetKey = '';
      this.oidnGroup = null;
      this.emisIndex = 0;
      this.lastSvgf = null;
      this.gradient = null;
      this.upscaleMotion = null;
      if (this.filter === 'recurrent') {
        // The recurrent filter's `configure` does not restart like a new one (a resized frame read up to 0.8 off a session created at that size: some per-signal state survives it);
        // it is rebuilt, which compiles its passes again. SVGF's `configure` is exact (render-size-check).
        this.denoiser.dispose();
        this.denoiser = new DiffuseSpecularDenoiser(this.device, denoiserConfig(s, 'recurrent', {}) as never);
      }
      this.denoiser.configure({ width, height });
      this.external?.configure(width, height);
      this.confidence?.resize(width, height);
    }
    if (!sameDisplay) {
      s.displayWidth = dw;
      s.displayHeight = dh;
      this.display.destroy();
      this.display = this.device.createTexture({ label: `${label} display`, size: { width: dw, height: dh }, format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING | TEX | COPY_SRC_T });
    }
    const settings = { ...this.upscaler.settings };
    this.upscaler.configure({ displayWidth: dw, displayHeight: dh, renderWidth: width, renderHeight: height, path: this.activePath, jitter: s.jitter === 'upscaler' });
    await this.upscaler.prepare();
    Object.assign(this.upscaler.settings, settings);
    this.tonemapGroup = null;
    if (this.autoExposureState) {
      const layout = this.autoExposureState.reduction.bindGroupLayouts[1] as GPUBindGroupLayout;
      this.autoExposureState.group = this.device.createBindGroup({ layout, entries: [{ binding: 0, resource: this.stage('final').createView() }, { binding: 1, resource: { buffer: this.tonemapParams, size: 4 } }] });
    }
    // every history is on the old grid
    this.oidnCount = 0;
    this.oidnCamera = '';
    this.oidnHeld = false;
    this.prevView = null;
    this.prevProj = null;
    this.resetNext = true;
  }

  /** Switches the denoiser (compare arms with the same one). Drops the progressive OIDN mean, the held frame and the histories. */
  setDenoiser(kind: DenoiserKind, oidn: Partial<OidnArmSettings> = {}): void {
    this.kind = kind;
    // 'svgf' and 'recurrent' are two filters of the same Denoiser class: switching rebuilds it (history dropped with it).
    const filter = kind === 'recurrent' ? 'recurrent' : 'svgf';
    if ((kind === 'svgf' || kind === 'recurrent') && filter !== this.filter) {
      this.filter = filter;
      this.denoiser.dispose();
      this.denoiser = new DiffuseSpecularDenoiser(this.device, denoiserConfig(this.s, filter, filter === 'svgf' ? this.denoiserOverrides : {}) as never);
      this.denoiser.configure({ width: this.s.width, height: this.s.height });
      this.lastSvgf = null;
    }
    this.oidn = { ...DEFAULT_OIDN_ARM, ...oidn };
    this.oidnCount = 0;
    this.oidnCamera = '';
    this.oidnHeld = false;
    this.resetNext = true;
    if (kind === 'oidn') {
      // Load the networks now, so the first frames do not wait for weights.
      void oidnFor(this.device, this.oidn.moving, this.oidn.aux, this.oidn.precision);
      void oidnFor(this.device, this.oidn.still, this.oidn.aux, this.oidn.precision);
    }
  }

  /**
   * Runs `arm` in place of the built-in denoiser (null goes back to the built-in `kind` branches). The previous arm is disposed, the new one is
   * configured for this arm's render size, and every history restarts on the next `post`.
   */
  setArm(arm: DenoiserArm | null): void {
    this.external?.dispose();
    this.external = arm;
    this.lastArmMs = null;
    arm?.configure(this.s.width, this.s.height);
    this.resetNext = true;
  }

  /** The external arm, if any. */
  get arm(): DenoiserArm | null {
    return this.external;
  }

  /** The filter of the `DiffuseSpecularDenoiser` currently built (`setDenoiser`). */
  private filter: 'svgf' | 'recurrent' = 'svgf';
  private signalHistoryLimit = 0;
  setSignalHistoryLimit(limit: number): void {
    if (limit === this.signalHistoryLimit) return;
    this.signalHistoryLimit = limit;
    this.device.queue.writeBuffer(this.accumParams, 8, new Uint32Array([limit]));
  }

  setFireflyClamp(limit: number): void {
    this.device.queue.writeBuffer(this.accumParams, 4, new Float32Array([limit]));
  }

  setSvgfAlpha(alpha: number): void {
    this.setDenoiserOptions({ ...this.denoiserOverrides, temporalAlpha: alpha });
  }

  /** SVGF options on top of `settings.denoiser` (the last `setDenoiserOptions`). */
  private denoiserOverrides: Record<string, unknown> = {};
  private denoiserKey = '{}';

  /**
   * Rebuilds the SVGF denoiser with `options` on top of `settings.denoiser` (`remodulate` stays on) and drops its history; a call with the
   * options already in use does nothing. The bench's chain-debug page drives every SVGF option through it.
   */
  setDenoiserOptions(options: Record<string, unknown>): void {
    const key = JSON.stringify(options);
    if (key === this.denoiserKey) return;
    this.denoiserKey = key;
    this.denoiserOverrides = { ...options };
    this.denoiser.dispose();
    this.denoiser = new DiffuseSpecularDenoiser(this.device, denoiserConfig(this.s, this.filter, options) as never);
    this.denoiser.configure({ width: this.s.width, height: this.s.height });
    this.lastSvgf = null;
    this.resetHistory();
  }

  /**
   * The composite of a split denoiser output into `color`: the emission plane (optionally temporally accumulated, V7.4) added back after the filter;
   * `remodulated` false multiplies by the albedo and specular factors first (an external arm that returns demodulated signals).
   */
  private encodeComposite(encoder: GPUCommandEncoder, diffuse: GPUTexture, specular: GPUTexture, reset: boolean, remodulated: boolean): void {
    const { width: w, height: h } = this.s;
    const t = this.tex;
    let emission = t.emission;
    if (this.emisHist && this.emisPipe && this.emisParams) {
      // V7.4: temporal accumulation of the emission plane (a disabled pass restarts the history every frame: the plain plane)
      const w2 = this.emisIndex;
      const pp = new ArrayBuffer(32);
      new Uint32Array(pp, 0, 2).set([w, h]);
      new Float32Array(pp, 8, 2).set([this.emissionTemporal.alpha, this.emissionTemporal.clip]);
      new Uint32Array(pp, 16, 2).set([reset || !this.emissionTemporal.enabled ? 1 : 0, (this.emissionTemporal.validateDepth ? (this.emissionTemporal.validateRange ? 2 : this.emissionTemporal.validateStill ? 3 : 1) : 0) | ((this.emissionTemporal.spill ?? 0) << 8)]);
      new Float32Array(pp, 24, 2).set([this.emissionTemporal.validateDepth ?? 0, this.emissionTemporal.validateNormal ?? 0.9]);
      this.device.queue.writeBuffer(this.emisParams, 0, pp);
      const eg = this.device.createBindGroup({ layout: this.emisPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.emisParams } }, { binding: 1, resource: t.emission.createView() }, { binding: 2, resource: t.motion.createView() }, { binding: 3, resource: (this.emisHist[w2] as GPUTexture).createView() }, { binding: 4, resource: (this.emisHist[1 - w2] as GPUTexture).createView() }, { binding: 5, resource: t.viewZ.createView() }, { binding: 6, resource: (this.emisPrev as { viewZ: GPUTexture }).viewZ.createView() }, { binding: 7, resource: t.normal.createView() }, { binding: 8, resource: (this.emisPrev as { normal: GPUTexture }).normal.createView() }] });
      const ep = encoder.beginComputePass({ label: 'pipe emission temporal' });
      ep.setPipeline(this.emisPipe);
      ep.setBindGroup(0, eg);
      ep.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      ep.end();
      // V925: this frame's guides become the next frame's "previous" (exact copies: r32float / rgba16float)
      const prevPlanes = this.emisPrev as { viewZ: GPUTexture; normal: GPUTexture };
      encoder.copyTextureToTexture({ texture: t.viewZ }, { texture: prevPlanes.viewZ }, { width: w, height: h });
      encoder.copyTextureToTexture({ texture: t.normal }, { texture: prevPlanes.normal }, { width: w, height: h });
      this.emisIndex = 1 - w2;
      emission = this.emisHist[this.emisIndex] as GPUTexture;
    }
    let pipe = this.compositePipe;
    const views = [diffuse.createView(), specular.createView(), t.raw.createView(), t.specF.createView(), this.color.createView(), emission.createView()];
    if (!remodulated) {
      this.compositeRemodPipe ??= this.device.createComputePipeline({ label: 'arm composite remodulate', layout: 'auto', compute: { module: this.device.createShaderModule({ label: 'arm composite remodulate', code: COMPOSITE_REMOD_WGSL }), entryPoint: 'pipeCompositeRemod' } });
      pipe = this.compositeRemodPipe;
      views.push(t.albedo.createView());
    }
    const group = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: views.map((resource, binding) => ({ binding, resource })) });
    const pass = encoder.beginComputePass({ label: 'pipe composite' });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
  }

  /** An external arm's output into `color` (a split one is composited, a beauty one is copied: it must be rgba16float at the render size). */
  private applyArmOutput(out: ArmOutput, reset: boolean): void {
    const encoder = this.device.createCommandEncoder({ label: 'pipe arm output' });
    if (out.kind === 'split') this.encodeComposite(encoder, out.diffuse, out.specular, reset, out.remodulated);
    else {
      const { width: w, height: h } = this.s;
      if (out.color.format !== 'rgba16float' || out.color.width !== w || out.color.height !== h) throw new Error(`arm beauty output must be rgba16float at ${w}x${h}, got ${out.color.format} ${out.color.width}x${out.color.height}`);
      encoder.copyTextureToTexture({ texture: out.color }, { texture: this.color }, { width: w, height: h });
    }
    this.device.queue.submit([encoder.finish()]);
  }

  /** R7: turns the renderer-driven confidence on with `settings` over its current ones (`null` = off, the baseline chain). Needs `settings.confidence` at creation. */
  setConfidence(settings: ConfidenceSettings | null): void {
    if (!settings) {
      this.confidenceOn = false;
      return;
    }
    if (!this.confidence) throw new Error('setConfidence: build the arm with settings.confidence');
    Object.assign(this.confidence.settings, { light: 'off', objects: false, motion: true, reactive: true, gain: 2, hold: 4, lo: 0.15, hi: 0.45, window: 16 }, settings);
    this.confidence.reset();
    this.confidenceOn = true;
  }

  /** R7: a light changed by relative power `magnitude` (bench/realtime/confidence.ts `lightChangeMagnitude`). No-op while the confidence is off. */
  signalLightChange(magnitude: number): void {
    if (this.confidenceOn) this.confidence?.signalLightChange(magnitude);
  }

  /** R7: world boxes of the objects that moved this frame (old and new bounds, grown by the host). */
  setMovedBoxes(boxes: readonly WorldBox[]): void {
    this.confidence?.setBoxes(boxes);
  }

  /** The SVGF outputs of the last `post` (diffuse and specular, remodulated, render res); null before the first SVGF frame. */
  lastSvgf: { diffuse: GPUTexture; specular: GPUTexture } | null = null;

  /**
   * Internal textures of the denoiser (the Denoiser package's `@internal` debug access, may move): 'accum' = the diffuse signal's temporal
   * accumulation (rgb, alpha = history length in frames), 'gradient' = the anti-lag lambda (with `antiLag` on).
   */
  denoiserDebug(name: 'accum' | 'gradient' | 'acc' | 'history' | 'data'): GPUTexture | undefined {
    return (this.denoiser as unknown as { pipes: { debugTexture(n: string): GPUTexture | undefined }[] }).pipes[0]?.debugTexture(name);
  }

  /** What OIDN is fed (the progressive mean of the raw beauty, the albedo factor, the view-space normal; render res, rgba16float). */
  get oidnInputs(): { color: GPUTexture; albedo: GPUTexture; normal: GPUTexture } {
    return this.oidnTex;
  }

  /** Loads the OIDN networks of the current settings (await before timing). */
  async ready(): Promise<void> {
    if (this.kind !== 'oidn') return;
    await Promise.all([oidnFor(this.device, this.oidn.moving, this.oidn.aux, this.oidn.precision), oidnFor(this.device, this.oidn.still, this.oidn.aux, this.oidn.precision)]);
  }

  /** Timing helper: the next `denoiseOidn(camera, false)` runs the `still` network (as if `stillSamples` - 1 frames had accumulated). */
  primeStill(camera: PtLookAtCamera): void {
    this.oidnCamera = cameraKey(camera);
    this.oidnCount = Math.max(0, this.oidn.stillSamples - 1);
  }

  /** OIDN with `hold`: true while this camera's still frame is held (the session then skips tracing and post for the arm). */
  heldFor(camera: PtLookAtCamera): boolean {
    return this.kind === 'oidn' && this.oidnHeld && !this.resetNext && cameraKey(camera) === this.oidnCamera;
  }

  /** Start of a frame: clears the sample sums. */
  beginFrame(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.sums);
  }

  /** After each path-tracing encode of the frame (`pt.frameBuffers`): adds the sample to the sums. */
  accumulate(encoder: GPUCommandEncoder, fb: PipelineFrameBuffers): void {
    const key = `${fb.planesOffset ?? 0}`;
    if (this.accumKey !== fb.planes || this.accumOffsetKey !== key) {
      this.accumKey = fb.planes;
      this.accumOffsetKey = key;
      const planes: GPUBufferBinding = { buffer: fb.planes, offset: fb.planesOffset ?? 0 };
      const whole = (buffer: GPUBuffer): GPUBufferBinding => ({ buffer });
      this.accumGroup = this.device.createBindGroup({ layout: this.accumPipe.getBindGroupLayout(0), entries: [whole(this.accumParams), whole(fb.accum), planes, whole(this.sums)].map((resource, binding) => ({ binding, resource })) });
      this.packGroup = this.device.createBindGroup({ layout: this.packPipe.getBindGroupLayout(0), entries: [whole(this.packParams), whole(this.sums), planes, whole(this.packBuf)].map((resource, binding) => ({ binding, resource })) });
    }
    const pass = encoder.beginComputePass({ label: 'pipe accumulate' });
    pass.setPipeline(this.accumPipe);
    pass.setBindGroup(0, this.accumGroup as GPUBindGroup);
    pass.dispatchWorkgroups(Math.ceil((this.s.width * this.s.height) / 64));
    pass.end();
  }

  /** End of the path-tracing part: sums / spp -> the input textures, and the depth guide. */
  pack(encoder: GPUCommandEncoder, spp: number): void {
    const { width: w, height: h } = this.s;
    const p = new ArrayBuffer(32);
    new Uint32Array(p, 0, 2).set([w, h]);
    new Float32Array(p, 8, 1).set([spp]);
    new Uint32Array(p, 12, 4).set([this.stride8, this.stride4, this.base4, this.resetNext ? 1 : 0]);
    this.device.queue.writeBuffer(this.packParams, 0, p);
    const pass = encoder.beginComputePass({ label: 'pipe pack' });
    pass.setPipeline(this.packPipe);
    if (!this.packGroup) throw new Error('PipelineArm.pack: call accumulate() first');
    pass.setBindGroup(0, this.packGroup);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    const t = this.tex;
    const half = [t.raw, t.diffuse, t.specular, t.albedo, t.specF, t.normal, t.motion, t.emission];
    half.forEach((texture, k) => encoder.copyBufferToTexture({ buffer: this.packBuf, offset: k * h * this.stride8 * 8, bytesPerRow: this.stride8 * 8, rowsPerImage: h }, { texture }, { width: w, height: h }));
    [t.viewZ, t.motionZ, t.roughness, t.hitD, t.hitS].forEach((texture, k) => encoder.copyBufferToTexture({ buffer: this.packBuf, offset: (this.base4 + k * h * this.stride4) * 4, bytesPerRow: this.stride4 * 4, rowsPerImage: h }, { texture }, { width: w, height: h }));
    const dp = encoder.beginRenderPass({ label: 'pipe depth', colorAttachments: [], depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    dp.setPipeline(this.depthPipe);
    dp.setBindGroup(0, this.depthGroup);
    dp.draw(3);
    dp.end();
  }

  /** Drop the denoiser's and the upscaler's history on the next `post` (camera cut, new image). */
  resetHistory(): void {
    this.resetNext = true;
  }

  /**
   * Denoise, composite, upscale. Call after the frame's path tracing + `pack` were submitted. `camera` = this frame's (unjittered) camera;
   * the previous one is remembered. Records and submits its own work (the denoiser and the upscaler submit theirs).
   */
  async post(camera: PtLookAtCamera, options: { denoise?: boolean; progressiveInput?: boolean; deltaTime?: number; tonemap?: boolean; upscale?: boolean } = {}): Promise<void> {
    const { width: w, height: h } = this.s;
    const aspect = w / h;
    const view = viewMatrix(camera);
    const near = this.s.near ?? PIPE_NEAR;
    const far = this.s.far ?? PIPE_FAR;
    const proj = projectionMatrix(camera.yFovDeg, aspect, near, far);
    const reset = this.resetNext;
    this.resetNext = false;
    if (reset) {
      this.denoiser.resetHistory();
      this.prevView = view;
      this.prevProj = proj;
    }
    const t = this.tex;
    const kind: DenoiserKind = options.denoise === false ? 'none' : this.kind;
    let motion = t.motion;
    if (kind === 'svgf' && this.confidence && this.confidenceOn) {
      if (reset) this.confidence.reset();
      const ce = this.device.createCommandEncoder({ label: 'pipe confidence' });
      this.confidence.encode(ce, { raw: t.raw, motion: t.motion, viewZ: t.viewZ }, camera);
      this.device.queue.submit([ce.finish()]);
      if (this.confidence.settings.motion) motion = this.confidence.motion;
    } else this.confidence?.reset(); // the detector's previous frame is stale after any frame it did not see
    this.upscaleMotion = motion;
    const external = options.denoise === false ? null : this.external;
    if (external) {
      if (reset) external.resetHistory();
      const t0 = performance.now();
      const out = await external.dispatch({
        tex: t,
        depth: this.depth,
        camera: { view, projection: proj, prevView: this.prevView as Float32Array, prevProjection: this.prevProj as Float32Array, near, far, jitter: [this.jitter.x, this.jitter.y], position: [...camera.position] as [number, number, number] },
        ptCamera: camera,
        reset,
      });
      this.lastArmMs = performance.now() - t0;
      this.applyArmOutput(out, reset);
      this.lastDenoiser = external.label;
    } else if (kind === 'svgf' || kind === 'recurrent') {
      const dOut = this.denoiser.dispatchBoth(
        { diffuse: { radiance: t.diffuse, hitDistance: t.hitD, ...(this.gradient ? { gradient: this.gradient.diffuse } : {}) }, specular: { radiance: t.specular, hitDistance: t.hitS, demodulation: t.specF, ...(this.gradient ? { gradient: this.gradient.specular } : {}) } } as never,
        { depth: this.depth, normal: t.normal, motion, roughness: t.roughness, albedo: t.albedo, viewZ: t.viewZ, motionZ: t.motionZ },
        { view, projection: proj, prevView: this.prevView as Float32Array, prevProjection: this.prevProj as Float32Array, near, far, jitter: [this.jitter.x, this.jitter.y], position: [...camera.position] as [number, number, number] },
      ) as unknown as { diffuse: GPUTexture; specular: GPUTexture };
      this.lastSvgf = dOut;
      const encoder = this.device.createCommandEncoder({ label: 'pipe composite' });
      this.encodeComposite(encoder, dOut.diffuse, dOut.specular, reset, true);
      // The reactive mask reads SVGF's history-length alpha; the recurrent filter keeps its own layout (not mapped: no mask with it).
      if (kind === 'svgf' && this.reactivePipe && this.reactiveMask && this.reactiveParams) {
        // History length (alpha of the diffuse signal's accumulation texture) -> the upscaler's reactive mask.
        const accum = (this.denoiser as unknown as { pipes: { debugTexture(n: string): GPUTexture | undefined }[] }).pipes[0]?.debugTexture('accum');
        if (!accum) throw new Error('reactive mask: the denoiser has no accum debug texture');
        const useConf = !!this.confidence && this.confidenceOn && this.confidence.settings.reactive;
        if (this.confidence) this.device.queue.writeBuffer(this.reactiveParams, 8, new Float32Array([useConf ? 1 : 0]));
        const rg = this.device.createBindGroup({ layout: this.reactivePipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.reactiveParams } }, { binding: 1, resource: accum.createView() }, { binding: 2, resource: this.reactiveMask.createView() }, ...(this.confidence ? [{ binding: 3, resource: this.confidence.mask.createView() }] : [])] });
        const rp = encoder.beginComputePass({ label: 'pipe reactive' });
        rp.setPipeline(this.reactivePipe);
        rp.setBindGroup(0, rg);
        rp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
        rp.end();
      }
      this.device.queue.submit([encoder.finish()]);
      this.lastDenoiser = kind;
    } else if (kind === 'oidn') {
      await this.denoiseOidn(camera, reset, options.progressiveInput);
    } else {
      const encoder = this.device.createCommandEncoder({ label: 'pipe raw' });
      encoder.copyTextureToTexture({ texture: t.raw }, { texture: this.color }, { width: w, height: h });
      this.device.queue.submit([encoder.finish()]);
      this.lastDenoiser = 'none';
    }
    if (this.activePath !== this.upscalePath) {
      this.activePath = this.upscalePath;
      this.upscaler.configure({ displayWidth: this.s.displayWidth, displayHeight: this.s.displayHeight, renderWidth: w, renderHeight: h, path: this.activePath, jitter: this.s.jitter === 'upscaler' });
      await this.upscaler.prepare();
      this.tonemapGroup = null;
    }
    if (options.upscale !== false) this.upscale(camera, reset, options.deltaTime ?? 1 / 60, !external && kind === 'svgf' && this.reactiveEnabled);
    if (options.tonemap) this.tonemap();
    this.prevView = view;
    this.prevProj = proj;
  }

  /**
   * Starts a frame's jitter: with `jitter: 'upscaler'` the upscaler core's next sequence offset (render it with `setCameraJitter`), else [0, 0].
   * Call once per rendered frame, before the path tracing of that frame.
   */
  nextJitter(): JitterOffset {
    const j = this.s.jitter === 'upscaler' ? this.upscaler.beginFrame() : null;
    this.jitter = { x: j?.x ?? 0, y: j?.y ?? 0 };
    return this.jitter;
  }

  /** The upscaler on `color` (render res -> display res). `reactive`: pass the reactive mask (only when `settings.reactive` and the SVGF branch wrote it this frame). */
  upscale(_camera: PtLookAtCamera, reset: boolean, deltaTime = 1 / 60, reactive = false): void {
    this.upscaler.dispatch(
      { color: this.color, depth: this.depth, velocity: this.upscaleMotion ?? this.tex.motion, ...(reactive && this.reactiveMask ? { reactive: this.reactiveMask } : {}), reset, deltaTime },
      { near: this.s.near ?? PIPE_NEAR, far: this.s.far ?? PIPE_FAR, perspective: true },
    );
  }

  /**
   * The display stage: exposure, ACES, sRGB -> `display` (rgba8unorm, display res) from the upscaler's output. `exposure` is a number, or `'auto'`:
   * the geometric-mean luminance of the `final` stage is reduced on the GPU (`@pmndrs/downsampler` `ScalarReduction`, two dispatches, no readback)
   * straight into the tonemap parameters, exposure = `AUTO_EXPOSURE.key` / mean, clamped (chain-math.ts has the CPU twin). The result is not
   * smoothed over time: a caller that wants adaptation blends it itself.
   */
  tonemap(exposure: number | 'auto' = 1): void {
    if (exposure !== 'auto') this.device.queue.writeBuffer(this.tonemapParams, 0, new Float32Array([exposure, 0, 0, 0]));
    this.tonemapGroup ??= this.device.createBindGroup({ layout: this.tonemapPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.tonemapParams } }, { binding: 1, resource: this.stage(this.tonemapStageName).createView() }, { binding: 2, resource: this.display.createView() }] });
    const encoder = this.device.createCommandEncoder({ label: 'pipe tonemap' });
    if (exposure === 'auto') {
      const auto = this.autoExposure();
      auto.reduction.encode(encoder, { width: this.s.displayWidth, height: this.s.displayHeight, bindGroup: auto.group });
    }
    const pass = encoder.beginComputePass({ label: 'pipe tonemap' });
    pass.setPipeline(this.tonemapPipe);
    pass.setBindGroup(0, this.tonemapGroup);
    pass.dispatchWorkgroups(Math.ceil(this.s.displayWidth / 8), Math.ceil(this.s.displayHeight / 8));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private autoExposureState: { reduction: ScalarReduction; group: GPUBindGroup } | null = null;

  /** The auto-exposure reduction (made on first use; reads the `final` stage, writes `tonemapParams[0]`). */
  private autoExposure(): { reduction: ScalarReduction; group: GPUBindGroup } {
    if (this.autoExposureState) return this.autoExposureState;
    const { key, min, max, lumaFloor } = AUTO_EXPOSURE;
    const reduction = new ScalarReduction(this.device, {
      bindings: {
        wgsl: '@group(1) @binding(0) var colour: texture_2d<f32>;\n@group(1) @binding(1) var<storage, read_write> exposureOut: array<f32>;',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      },
      load: `fn load(texel: vec2i, layer: u32) -> vec4f {
  let c = max(textureLoad(colour, texel, 0).rgb, vec3f(0.0));
  return vec4f(log(max(dot(c, vec3f(0.2126, 0.7152, 0.0722)), ${lumaFloor.toExponential()})), 0.0, 0.0, 0.0);
}`,
      finish: `fn finish(value: vec4f, weight: f32) {
  exposureOut[0] = clamp(${key} / exp(value.x), ${min}, ${max});
}`,
    });
    const layout = reduction.bindGroupLayouts[1] as GPUBindGroupLayout;
    const group = this.device.createBindGroup({ layout, entries: [{ binding: 0, resource: this.stage('final').createView() }, { binding: 1, resource: { buffer: this.tonemapParams, size: 4 } }] });
    return (this.autoExposureState = { reduction, group });
  }

  /** The exposure the last `tonemap('auto')` (or `tonemap(x)`) used (a readback: not for a frame loop). */
  async readExposure(): Promise<number> {
    return new Float32Array(await readBuffer(this.device, this.tonemapParams, 16))[0] as number;
  }

  /**
   * OIDN on this frame: the progressive mean (restarted when the camera changed or after a cut), the `moving` network until `stillSamples`
   * frames have accumulated, then the `still` network (and the frame is held with `hold`). Awaits the Denoiser package (it waits for its GPU
   * work; no readback). Writes `color`.
   */
  async denoiseOidn(camera: PtLookAtCamera, cut: boolean, progressiveInput = false): Promise<void> {
    const { width: w, height: h } = this.s;
    const key = cameraKey(camera);
    const moved = cut || key !== this.oidnCamera;
    this.oidnCamera = key;
    this.oidnCount = moved ? 1 : this.oidnCount + 1;
    this.oidnHeld = false;
    const o = this.oidn;
    const f = norm(sub(camera.target, camera.position));
    const r = norm(cross(f, camera.up));
    const u = cross(r, f);
    const p = new ArrayBuffer(64);
    new Uint32Array(p, 0, 3).set([moved || progressiveInput ? 1 : 0, w, h]);
    new Float32Array(p, 12, 1).set([progressiveInput ? 1 : this.oidnCount]);
    new Float32Array(p, 16, 12).set([r[0], r[1], r[2], 0, u[0], u[1], u[2], 0, -f[0], -f[1], -f[2], 0]);
    this.device.queue.writeBuffer(this.oidnParams, 0, p);
    this.oidnGroup ??= this.device.createBindGroup({
      layout: this.oidnPrepPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.oidnParams } },
        { binding: 1, resource: this.tex.raw.createView() },
        { binding: 2, resource: this.tex.albedo.createView() },
        { binding: 3, resource: this.tex.normal.createView() },
        { binding: 4, resource: { buffer: this.oidnProg } },
        { binding: 5, resource: this.oidnTex.color.createView() },
        { binding: 6, resource: this.oidnTex.albedo.createView() },
        { binding: 7, resource: this.oidnTex.normal.createView() },
      ],
    });
    const encoder = this.device.createCommandEncoder({ label: 'pipe oidn prep' });
    const pass = encoder.beginComputePass({ label: 'pipe oidn prep' });
    pass.setPipeline(this.oidnPrepPipe);
    pass.setBindGroup(0, this.oidnGroup);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    const still = this.oidnCount >= o.stillSamples;
    const quality = still ? o.still : o.moving;
    const net = await oidnFor(this.device, quality, o.aux, o.precision);
    const out = await net.denoiseTextures({ color: this.oidnTex.color, albedo: this.oidnTex.albedo, ...(o.aux === 'albedo+normal' ? { normal: this.oidnTex.normal } : {}), hdr: true, output: this.color, transfer: 'linear' });
    if (!out) throw new Error('OIDN: the run was aborted');
    this.lastDenoiser = `oidn ${quality} ${o.aux} (${this.oidnCount} spp)`;
    if (still && o.hold) this.oidnHeld = true;
  }

  /** The texture of a stage: raw beauty and denoised colour at render resolution, the upscaled output at display resolution. */
  stage(s: PipelineStage): GPUTexture {
    if (s === 'raw') return this.tex.raw;
    if (s === 'denoised') return this.color;
    return this.upscaler.output;
  }

  // ---- stability meter (headless twin): per-pixel sum of |L_t - L_(t-1)| per stage, read once at the end.

  /** Starts measuring frame-to-frame change of the three stages (clears the meters). */
  startFlicker(): void {
    for (const f of this.flicker) {
      f.state.destroy();
      f.params.destroy();
    }
    this.flicker = (['raw', 'denoised', 'final'] as const).map((st) => {
      const tex = this.stage(st);
      const fw = tex.width;
      const fh = tex.height;
      const state = this.device.createBuffer({ label: `flicker ${st}`, size: fw * fh * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const params = this.device.createBuffer({ label: `flicker ${st} params`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const group = this.device.createBindGroup({ layout: this.flickerPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: tex.createView() }, { binding: 2, resource: { buffer: state } }] });
      return { state, params, group, w: fw, h: fh, frames: 0 };
    });
  }

  /** One meter step per stage (after `post`); the first call only records the frame. */
  stepFlicker(): void {
    const encoder = this.device.createCommandEncoder({ label: 'pipe flicker' });
    for (const f of this.flicker) {
      this.device.queue.writeBuffer(f.params, 0, new Uint32Array([f.w, f.h, f.frames > 0 ? 1 : 0, 0]));
      const pass = encoder.beginComputePass({ label: 'pipe flicker' });
      pass.setPipeline(this.flickerPipe);
      pass.setBindGroup(0, f.group);
      pass.dispatchWorkgroups(Math.ceil(f.w / 8), Math.ceil(f.h / 8));
      pass.end();
      f.frames++;
    }
    this.device.queue.submit([encoder.finish()]);
  }

  /** Per stage: mean |change| per frame per pixel (luminance), as a w x h map (read back; not for a frame loop). */
  async readFlicker(): Promise<Record<PipelineStage, { width: number; height: number; changes: number; map: Float32Array }>> {
    const out: Record<string, { width: number; height: number; changes: number; map: Float32Array }> = {};
    const names: PipelineStage[] = ['raw', 'denoised', 'final'];
    for (let k = 0; k < this.flicker.length; k++) {
      const f = this.flicker[k]!;
      const data = new Float32Array(await readBuffer(this.device, f.state, f.w * f.h * 8));
      const changes = Math.max(1, f.frames - 1);
      const map = new Float32Array(f.w * f.h);
      for (let i = 0; i < map.length; i++) map[i] = (data[i * 2 + 1] as number) / changes;
      out[names[k]!] = { width: f.w, height: f.h, changes: f.frames - 1, map };
    }
    return out as Record<PipelineStage, { width: number; height: number; changes: number; map: Float32Array }>;
  }

  destroy(): void {
    this.external?.dispose();
    this.denoiser.dispose();
    this.upscaler.dispose();
    this.confidence?.destroy();
    for (const b of [...(this.emisParams ? [this.emisParams] : []), this.sums, this.packBuf, this.packParams, this.accumParams, this.oidnParams, this.oidnProg, this.tonemapParams, ...(this.reactiveParams ? [this.reactiveParams] : [])]) b.destroy();
    for (const t of [...Object.values(this.tex), ...Object.values(this.oidnTex), this.depth, this.color, this.display, ...(this.reactiveMask ? [this.reactiveMask] : []), ...(this.emisHist ?? []), ...(this.emisPrev ? Object.values(this.emisPrev) : [])]) t.destroy();
    for (const f of this.flicker) {
      f.state.destroy();
      f.params.destroy();
    }
  }
}

// ---------------------------------------------------------------- readback helpers (never in a frame loop)

export async function readBuffer(device: GPUDevice, buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return out;
}

function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/** Reads an r32float texture (viewZ, motionZ) back into a row-major Float32Array (row 0 = top). Outside any timed region. */
export async function readTextureR32f(device: GPUDevice, texture: GPUTexture): Promise<Float32Array> {
  const { width: w, height: h } = texture;
  const stride = Math.ceil((w * 4) / 256) * 256;
  const staging = device.createBuffer({ size: stride * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: stride, rowsPerImage: h }, { width: w, height: h });
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const raw = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = raw[(y * stride) / 4 + x] as number;
  return out;
}

/** An rgba16float texture as linear RGBA f32 (row 0 = top). */
export async function readTextureRgba16f(device: GPUDevice, texture: GPUTexture): Promise<{ width: number; height: number; channels: 4; data: Float32Array }> {
  const { width: w, height: h } = texture;
  const stride = align(w * 8, 256);
  const staging = device.createBuffer({ size: stride * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: stride, rowsPerImage: h }, { width: w, height: h });
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const raw = new Uint16Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  const data = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w * 4; x++) data[y * w * 4 + x] = halfToFloat(raw[(y * stride) / 2 + x] as number);
  return { width: w, height: h, channels: 4, data };
}
