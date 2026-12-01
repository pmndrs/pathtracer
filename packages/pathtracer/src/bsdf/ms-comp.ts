/**
 * Multiple-scattering energy compensation of the rough GGX conductor (P2.5, `PtBsdfOptions.msCompensation: 'turquin'`; DIVERGES V405).
 *
 * The single-scattering microfacet BRDF loses the light that bounces between facets: a white (F = 1) rough conductor reads 0.95 at roughness
 * 1 and less at grazing angles. Turquin 2019 ("Practical multiple scattering compensation for microfacet models", Industrial Light & Magic
 * technical report) scales the lobe by
 *     k(mu_o) = 1 + F0 (1 / E(mu_o, alpha) - 1),
 * E the directional albedo of the single-scattering lobe with F = 1 (`E = integral D G / (4 mu_o) dwi`) and F0 the Fresnel reflectance at
 * normal incidence, per channel. For F = 1 the compensated albedo is exactly 1 (a white furnace passes); for a coloured metal it restores the
 * energy the facets would add back, weighted by the metal's own reflectance (the multiple-bounce colour saturation of Kulla and Conty).
 *
 * E comes from the table of the albedo layering (`layered-lut.ts`: E = A + B, the same sqrt(mu) x sqrt(roughness) axes, 16 x 16 cells, bilinear):
 * no new fit. The WGSL embeds the summed 256 numbers. The factor depends on wo only, so the compensated lobe is not reciprocal (as the
 * original); pdfs are untouched (the sampler is unchanged), `f` carries the factor in both `ptBsdfEval` and `ptBsdfSample`.
 *
 * Anisotropic alphas use their geometric mean (the table is isotropic), the thin film's F0 is the plain conductor's. Dielectrics are not compensated.
 */

import { ptLayeredLut, PT_LAYERED_LUT_N } from './layered-lut.ts';
import { ptFrComplex, type PtVec3 } from './bsdf.ts';

export const PT_MS_N = PT_LAYERED_LUT_N;

/** `PtBsdfOptions.msCompensation`. */
export type PtMsCompensation = 'none' | 'turquin';

let cached: Float32Array | null = null;

/** E(mu, r) of the F = 1 single-scattering GGX lobe, index `iy * N + ix` (row = sqrt(roughness) node, column = sqrt(mu) node), rounded to the 4 decimals the WGSL carries. */
export function ptMsAlbedoTable(): Float32Array {
  if (cached) return cached;
  const n = PT_MS_N;
  const lut = ptLayeredLut();
  const t = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) t[i] = Math.fround(Math.round(((lut[i * 2] as number) + (lut[i * 2 + 1] as number)) * 1e4) / 1e4);
  cached = t;
  return t;
}

/** Bilinear E(mu, alpha) with isotropic alpha (perceptual roughness = sqrt(alpha)): the CPU twin of `ptMsAlbedoE`. */
export function ptMsAlbedo(mu: number, alpha: number): number {
  const n = PT_MS_N;
  const t = ptMsAlbedoTable();
  const x = Math.sqrt(Math.min(Math.max(mu, 0), 1)) * (n - 1);
  const y = Math.sqrt(Math.sqrt(Math.min(Math.max(alpha, 0), 1))) * (n - 1);
  const x0 = Math.min(Math.floor(x), n - 2);
  const y0 = Math.min(Math.floor(y), n - 2);
  const fx = x - x0;
  const fy = y - y0;
  const at = (iy: number, ix: number): number => t[iy * n + ix] as number;
  const e = (at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx) * (1 - fy) + (at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx) * fy;
  return Math.min(1, Math.max(0.05, e));
}

/** Fresnel reflectance at normal incidence of a conductor, per channel. */
export function ptMsF0(eta: PtVec3, k: PtVec3): PtVec3 {
  return [ptFrComplex(1, eta[0], k[0]), ptFrComplex(1, eta[1], k[1]), ptFrComplex(1, eta[2], k[2])];
}

/** The Turquin factor per channel at outside cosine `mu` (= |wo.z|) for the (already clamped) alphas and the conductor's F0. */
export function ptTurquinFactor(f0: PtVec3, mu: number, alpha: readonly [number, number]): PtVec3 {
  const inv = 1 / ptMsAlbedo(mu, Math.sqrt(alpha[0] * alpha[1])) - 1;
  return [1 + f0[0] * inv, 1 + f0[1] * inv, 1 + f0[2] * inv];
}

function f32List(a: Float32Array): string {
  return Array.from(a)
    .map((v) => {
      const s = String(Number(v.toFixed(4)));
      if (/e/.test(s)) return s;
      return s.includes('.') ? s.replace(/^(-?)0\./, '$1.') : `${s}.0`;
    })
    .join(',');
}

/** The WGSL twin: the table and `ptMsFactor(f0, mu, alpha)`. F0 is passed in. Emitted only by `ptBsdfWgsl({ msCompensation: 'turquin' })`. */
export function ptMsCompWgsl(): string {
  const n = PT_MS_N;
  const t = ptMsAlbedoTable();
  return /* wgsl */ `// P2.5 Turquin multiple-scattering compensation: E(mu, r) of the F = 1 lobe (ms-comp.ts), rows = sqrt(roughness), columns = sqrt(mu).
var<private> PT_MS_E: array<f32, ${t.length}> = array<f32, ${t.length}>(${f32List(t)});
fn ptMsAlbedoE(mu: f32, alpha: f32) -> f32 {
  let x = sqrt(clamp(mu, 0.0, 1.0)) * ${n - 1}.0;
  let y = sqrt(sqrt(clamp(alpha, 0.0, 1.0))) * ${n - 1}.0;
  let x0 = u32(min(floor(x), ${n - 2}.0));
  let y0 = u32(min(floor(y), ${n - 2}.0));
  let fx = x - f32(x0);
  let fy = y - f32(y0);
  let i0 = y0 * ${n}u + x0;
  let i1 = i0 + ${n}u;
  let e = (PT_MS_E[i0] * (1.0 - fx) + PT_MS_E[i0 + 1u] * fx) * (1.0 - fy) + (PT_MS_E[i1] * (1.0 - fx) + PT_MS_E[i1 + 1u] * fx) * fy;
  return clamp(e, 0.05, 1.0);
}
fn ptMsFactor(f0: vec3f, mu: f32, alpha: vec2f) -> vec3f {
  return vec3f(1.0) + f0 * (1.0 / ptMsAlbedoE(mu, sqrt(alpha.x * alpha.y)) - 1.0);
}`;
}
