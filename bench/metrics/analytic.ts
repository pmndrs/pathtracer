/** Analytic checks for furnace-style scenes whose exact answer is known. Tolerances are absolute unless `relative`. */
import type { Image } from '../src/adapter.ts';
import { lookAtCameraToWorld, transformDirection } from '../scenes/geometry.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { spotAngleTerms, spotAttenuation } from '@pmndrs/raytracer';
import { QUAD_LIGHT } from '../scenes/tier0/quad-light.ts';

export interface AnalyticResult {
  ok: boolean;
  /** Mean of the image per RGB channel. */
  mean: [number, number, number];
  expected: [number, number, number];
  /** Largest |pixel - expected| (checkUniform) or |mean - expected| (checkMean), after normalising if relative. */
  maxDeviation: number;
  /** Pixel of the largest deviation (checkUniform only). */
  worst?: { x: number; y: number; channel: number; value: number };
  nonFinite: number;
  tol: number;
}

type Value = number | readonly [number, number, number];
const vec3 = (v: Value): [number, number, number] => (typeof v === 'number' ? [v, v, v] : [v[0], v[1], v[2]]);

/** Every pixel and channel within `tol` of `value` (number or RGB). Non-finite pixels fail. */
export function checkUniform(image: Image, value: Value, tol: number, opts: { relative?: boolean } = {}): AnalyticResult {
  const expected = vec3(value);
  const n = image.width * image.height, ch = image.channels;
  const sum = [0, 0, 0];
  let worst = -1, worstAt = { x: 0, y: 0, channel: 0, value: 0 }, nonFinite = 0;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = image.data[i * ch + c]!;
      if (!Number.isFinite(v)) {
        nonFinite++;
        if (worst < Infinity) { worst = Infinity; worstAt = { x: i % image.width, y: Math.floor(i / image.width), channel: c, value: v }; }
        continue;
      }
      sum[c]! += v;
      const e = expected[c]!;
      const dev = Math.abs(v - e) / (opts.relative ? Math.max(Math.abs(e), 1e-12) : 1);
      if (dev > worst) { worst = dev; worstAt = { x: i % image.width, y: Math.floor(i / image.width), channel: c, value: v }; }
    }
  }
  const mean: [number, number, number] = [sum[0]! / n, sum[1]! / n, sum[2]! / n];
  return { ok: nonFinite === 0 && worst <= tol, mean, expected, maxDeviation: worst, worst: worstAt, nonFinite, tol };
}

/** Image mean (per channel) within `tol` of `expected` (number or RGB). */
export function checkMean(image: Image, expected: Value, tol: number, opts: { relative?: boolean } = {}): AnalyticResult {
  const exp = vec3(expected);
  const n = image.width * image.height, ch = image.channels;
  const sum = [0, 0, 0];
  let nonFinite = 0;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = image.data[i * ch + c]!;
      if (Number.isFinite(v)) sum[c]! += v; else nonFinite++;
    }
  }
  const mean: [number, number, number] = [sum[0]! / n, sum[1]! / n, sum[2]! / n];
  let dev = 0;
  for (let c = 0; c < 3; c++) {
    const d = Math.abs(mean[c]! - exp[c]!) / (opts.relative ? Math.max(Math.abs(exp[c]!), 1e-12) : 1);
    if (d > dev) dev = d;
  }
  return { ok: nonFinite === 0 && dev <= tol, mean, expected: exp, maxDeviation: dev, nonFinite, tol };
}

export interface MaskedImageResult {
  /** Pixels compared (expected value finite). */
  n: number;
  meanTest: number;
  meanExpected: number;
  /** Mean of (test - expected) / expected over the compared pixels. */
  meanRelDev: number;
  maxRelDev: number;
  /** Test pixels that were non-finite (counted as failures). */
  nonFinite: number;
  /** |meanRelDev| < tol and no non-finite test pixel. */
  ok: boolean;
  tol: number;
}

/**
 * Compare one channel of `image` against a per-pixel expectation (`expected` = RGB float triples, NaN = masked out,
 * e.g. pixels that are not plain lit surface). `tol` bounds the |mean relative deviation|; the max per-pixel deviation
 * is reported but not gated (a noisy render has outlier pixels). Used for the quad-light closed form.
 */
export function checkMaskedImage(image: Image, expected: Float32Array, tol: number, opts: { channel?: number } = {}): MaskedImageResult {
  const c = opts.channel ?? 1;
  const n = image.width * image.height;
  let count = 0, sumT = 0, sumE = 0, sumRel = 0, maxRel = 0, nonFinite = 0;
  for (let i = 0; i < n; i++) {
    const e = expected[i * 3 + c]!;
    if (Number.isNaN(e)) continue;
    const v = image.data[i * image.channels + c]!;
    if (!Number.isFinite(v)) { nonFinite++; continue; }
    count++; sumT += v; sumE += e;
    const rel = (v - e) / e;
    sumRel += rel; maxRel = Math.max(maxRel, Math.abs(rel));
  }
  const meanRelDev = count ? sumRel / count : NaN;
  return {
    n: count, meanTest: sumT / count, meanExpected: sumE / count, meanRelDev, maxRelDev: maxRel, nonFinite, tol,
    ok: count > 0 && nonFinite === 0 && Math.abs(meanRelDev) < tol,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// quad-light scene: closed-form direct lighting (moved here from scenes/tier0 and references/compare.ts)
// ---------------------------------------------------------------------------------------------------------------

/**
 * Irradiance E (W/m²) on the plane point (x, 0, z) from the one-sided quad light facing down: both cosines equal h/r,
 * so E = L·h²·∫ dA / r⁴ over the light. Midpoint rule on an n×n grid (error ~1e-6 for n = 200).
 */
export function quadLightIrradiance(x: number, z: number, n = 200): number {
  const { size, height, radiance } = QUAD_LIGHT;
  const dA = (size / n) ** 2;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const lx = -size / 2 + ((i + 0.5) * size) / n;
    for (let j = 0; j < n; j++) {
      const lz = -size / 2 + ((j + 0.5) * size) / n;
      const r2 = (lx - x) ** 2 + (lz - z) ** 2 + height * height;
      sum += dA / (r2 * r2);
    }
  }
  return radiance * height * height * sum;
}

/** Closed form for the point directly under the centre of the light (4 corner rectangles of a/2 × b/2). */
export function quadLightCentreIrradianceClosedForm(): number {
  const { size, height, radiance } = QUAD_LIGHT;
  const A = size / 2 / height, B = size / 2 / height;
  const f = (1 / (2 * Math.PI)) * ((A / Math.sqrt(1 + A * A)) * Math.atan(B / Math.sqrt(1 + A * A)) + (B / Math.sqrt(1 + B * B)) * Math.atan(A / Math.sqrt(1 + B * B)));
  return radiance * Math.PI * 4 * f;
}

/**
 * Expected radiance image (albedo/π · E) for the quad-light scene, direct lighting only. Pixels that are not plain
 * lit plane (miss, light quad, plane edge) in ANY of 4×4 sub-samples are NaN (masked out of the comparison).
 */
export function quadLightAnalyticImage(scene: SceneDesc): Float32Array {
  const { width: W, height: H } = scene.film;
  const cam = scene.camera;
  const m = lookAtCameraToWorld(cam.position, cam.target, cam.up);
  const t = Math.tan((cam.yFovDeg * Math.PI) / 360);
  const aspect = W / H;
  const out = new Float32Array(W * H * 3);
  const sub = 4;
  const half = QUAD_LIGHT.planeSize / 2;
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      let acc = 0;
      let ok = true;
      for (let sj = 0; sj < sub && ok; sj++) {
        for (let si = 0; si < sub; si++) {
          const px = (i + (si + 0.5) / sub) / W, py = (j + (sj + 0.5) / sub) / H;
          const d = transformDirection(m, [(2 * px - 1) * t * aspect, (1 - 2 * py) * t, -1]);
          if (d[1] >= 0) { ok = false; break; }
          const s = -cam.position[1] / d[1];
          const x = cam.position[0] + s * d[0], z = cam.position[2] + s * d[2];
          // light quad at y = height: does the ray cross it?
          const sl = (QUAD_LIGHT.height - cam.position[1]) / d[1];
          const lx = cam.position[0] + sl * d[0], lz = cam.position[2] + sl * d[2];
          if (sl > 0 && Math.abs(lx) <= QUAD_LIGHT.size / 2 && Math.abs(lz) <= QUAD_LIGHT.size / 2) { ok = false; break; }
          if (Math.abs(x) > half || Math.abs(z) > half) { ok = false; break; }
          acc += (QUAD_LIGHT.albedo / Math.PI) * quadLightIrradiance(x, z, 40);
        }
      }
      const v = ok ? acc / (sub * sub) : NaN;
      out.set([v, v, v], (j * W + i) * 3);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// punctual lights (point, spot): closed-form direct lighting of a diffuse plane
// ---------------------------------------------------------------------------------------------------------------

/**
 * Expected radiance image of a scene whose only surface is the horizontal plane y = 0 (`planeSize` square, albedo `albedo`) lit by its `lights` (point and spot, direct
 * lighting only: maxDepth 1): `L = albedo / pi * sum_k I_k * atten_k * cos(theta_k) / r_k^2`, the spot attenuation being glTF's `saturate(cos * scale + offset)^2`
 * (the spec's formula, the same twin the unit tests use). Pixels with any sub-sample off the plane, or on a spot's ramp when `maskRamp` (the references use a smoothstep
 * there), are NaN in `expected`; `zero[i] = 1` marks pixels whose 4 x 4 sub-samples all lie outside every spot cone by a margin (exactly 0 expected).
 */
export function punctualAnalyticImage(scene: SceneDesc, plane: { albedo: number; size: number }, opts: { maskRamp?: boolean } = {}): { expected: Float32Array; zero: Uint8Array } {
  const { width: W, height: H } = scene.film;
  const cam = scene.camera;
  const m = lookAtCameraToWorld(cam.position, cam.target, cam.up);
  const t = Math.tan((cam.yFovDeg * Math.PI) / 360);
  const lights = (scene.lights ?? []).filter((l): l is Extract<typeof l, { type: 'point' | 'spot' }> => l.type === 'point' || l.type === 'spot');
  const terms = lights.map((l) => (l.type === 'spot' ? spotAngleTerms(l.innerConeAngle ?? 0, l.outerConeAngle ?? Math.PI / 4) : ([1, 0] as [number, number])));
  const expected = new Float32Array(W * H * 3);
  const zero = new Uint8Array(W * H);
  const sub = 4, half = plane.size / 2;
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      let acc = 0, ok = true, allOutside = true;
      for (let sj = 0; sj < sub && ok; sj++) {
        for (let si = 0; si < sub; si++) {
          const px = (i + (si + 0.5) / sub) / W, py = (j + (sj + 0.5) / sub) / H;
          const d = transformDirection(m, [(2 * px - 1) * t * (W / H), (1 - 2 * py) * t, -1]);
          if (d[1] >= 0) { ok = false; break; }
          const s = -cam.position[1] / d[1];
          const x = cam.position[0] + s * d[0], z = cam.position[2] + s * d[2];
          if (Math.abs(x) > half || Math.abs(z) > half) { ok = false; break; }
          let e = 0;
          lights.forEach((l, k) => {
            const to: [number, number, number] = [l.position[0] - x, l.position[1], l.position[2] - z];
            const r2 = to[0] * to[0] + to[1] * to[1] + to[2] * to[2], r = Math.sqrt(r2);
            let atten = 1;
            if (l.type === 'spot') {
              const dl = Math.hypot(l.direction[0], l.direction[1], l.direction[2]);
              const cd = -(l.direction[0] * to[0] + l.direction[1] * to[1] + l.direction[2] * to[2]) / (dl * r);
              const [scale, offset] = terms[k]!;
              const ramp = cd * scale + offset;
              if (opts.maskRamp && ramp > -0.15 && ramp < 1.15) ok = false;
              if (ramp > -2) allOutside = false;
              atten = spotAttenuation(cd, scale, offset);
            } else allOutside = false;
            e += (l.intensity[1] * atten * (to[1] / r)) / r2;
          });
          acc += (plane.albedo / Math.PI) * e;
        }
      }
      if (ok && acc === 0 && !allOutside) ok = false;
      if (ok) expected[(j * W + i) * 3 + 1] = acc / (sub * sub);
      else expected.fill(NaN, (j * W + i) * 3, (j * W + i) * 3 + 3);
      if (ok && allOutside && acc === 0) zero[j * W + i] = 1;
    }
  }
  for (let p = 0; p < W * H; p++) if (!Number.isNaN(expected[p * 3 + 1]!)) { expected[p * 3] = expected[p * 3 + 1]!; expected[p * 3 + 2] = expected[p * 3 + 1]!; }
  return { expected, zero };
}

/** Verdict string for a render of a punctual-light plane scene (see `punctualAnalyticImage`): mean relative deviation over the lit pixels, and the largest value over the pixels that must be black. */
export function punctualVerdict(image: Image, scene: SceneDesc, plane: { albedo: number; size: number }, opts: { maskRamp?: boolean; tol?: number } = {}): string {
  const { expected, zero } = punctualAnalyticImage(scene, plane, opts);
  const lit = new Float32Array(expected);
  let leak = 0, zeros = 0;
  for (let p = 0; p < zero.length; p++) {
    if (!zero[p]) continue;
    zeros++;
    lit.fill(NaN, p * 3, p * 3 + 3);
    leak = Math.max(leak, Math.abs(image.data[p * image.channels + 1]!));
  }
  const r = checkMaskedImage(image, lit, opts.tol ?? 0.005);
  return `closed form over ${r.n} lit plane pixels: mean ${r.meanTest.toFixed(5)} vs ${r.meanExpected.toFixed(5)}, mean rel dev ${r.meanRelDev.toExponential(2)}, max pixel rel dev ${r.maxRelDev.toExponential(2)}; ${zeros} pixels outside every cone: max ${leak.toExponential(2)} -> ${r.ok && leak === 0 ? 'PASS' : 'FAIL'}`;
}
