/**
 * S12: the rough diffuse lobe of OpenPBR 1.1.2, `base_diffuse_roughness` (DIVERGES V840): the energy-preserving Oren-Nayar model (EON; Portsmouth, Kutz and Hill 2024)
 * as the specification writes it: Fujii's improved Oren-Nayar term plus an analytic multiple-scattering compensation. TS twin of `eon-wgsl.ts`.
 *
 *   f_ON(wi, wo)   = rho / pi (A + B s / t),  A = 1 / (1 + (1/2 - 2/(3 pi)) sigma),  B = sigma A,
 *                    s = wi . wo - mu_i mu_o,  1/t = 1 if s <= 0 else 1 / max(mu_i, mu_o)
 *   f_comp(wi, wo) = rho_ms / (pi (1 - <E>)) (1 - E(mu_i)) (1 - E(mu_o)),  rho_ms = rho^2 <E> / (1 - rho (1 - <E>))
 *
 * `E(mu)` is the directional albedo of the Fujii term for rho = 1 and `<E>` its cosine-weighted average; both are closed forms derived here (not looked up):
 *   E(mu) = A + (2 B sin(theta) / pi) J(mu),  J(mu) = theta / 2 - sin(theta) mu / 2 - sin^3(theta) / 3 + (1/mu - 1)(1 - sin^3(theta)) / 3,  theta = acos(mu)
 *   (the phi integral of s / t is 2 sin(theta_i) sin(theta_o) (1 / max(mu_i, mu_o) - 1); the rest is elementary), and `<E> = A + B EON_G_AVG` with
 *   EON_G_AVG = 2 int_0^1 mu (2 sin(theta) J(mu) / pi) dmu = 2/3 - 28/(15 pi) (found by fitting a + b/pi to a 2e6-point quadrature, residual 4e-15; `eon.test.ts` checks it again).
 * The specification prints `rho_ms` with an extra `1 / pi` and `f_comp` without the `1 / (1 - <E>)`; the form above is the one whose white furnace is exactly 1 (`eon.test.ts`): V840.
 *
 * Local shading frame as `bsdf.ts`: +Z is the normal; `wo.z < 0` means the ray is on the back side (both directions are mirrored; the lobe is two-sided like the Lambert base).
 */

import type { PtVec3 } from './bsdf.ts';

const PI = Math.PI;
/** Fujii's constant, 1/2 - 2/(3 pi). */
export const EON_C1 = 0.5 - 2 / (3 * PI);
/** `<G>`: the cosine-weighted average of G(mu) = 2 sin(theta) J(mu) / pi, so that `<E_FON> = A + B EON_G_AVG`. Verified against a quadrature in `eon.test.ts`. */
export const EON_G_AVG = 2 / 3 - 28 / (15 * PI);

/** The A and B coefficients for a roughness sigma in [0, 1]. */
export function eonAB(sigma: number): { A: number; B: number } {
  const A = 1 / (1 + EON_C1 * sigma);
  return { A, B: sigma * A };
}

/** `G(mu)`: the angular part of the Fujii term's directional albedo, E_FON(mu) = A + B G(mu). `mu` in (0, 1]. */
export function eonG(mu0: number): number {
  const mu = Math.min(1, Math.max(1e-6, mu0));
  const s = Math.sqrt(Math.max(0, 1 - mu * mu));
  const s3 = s * s * s;
  const J = Math.acos(mu) / 2 - (s * mu) / 2 - s3 / 3 + ((1 / mu - 1) * (1 - s3)) / 3;
  return (2 * s * J) / PI;
}

/** Directional albedo of the Fujii term (rho = 1) at cosine `mu`. */
export function eonAlbedo(mu: number, sigma: number): number {
  const { A, B } = eonAB(sigma);
  return A + B * eonG(mu);
}

/** Cosine-weighted average albedo `<E>` of the Fujii term (rho = 1). */
export function eonAverageAlbedo(sigma: number): number {
  const { A, B } = eonAB(sigma);
  return A + B * EON_G_AVG;
}

/**
 * The EON BRDF value f(wi, wo) per channel for reflectance `rho` (= base_weight * base_color) and roughness `sigma`; both directions in the same hemisphere of the local frame (the caller checks).
 * `sigma` 0 gives rho / pi exactly (A = 1, B = 0, no compensation).
 */
export function eonEval(rho: PtVec3, sigma: number, wo: PtVec3, wi: PtVec3): PtVec3 {
  const { A, B } = eonAB(sigma);
  const mi = Math.abs(wi[2]);
  const mo = Math.abs(wo[2]);
  const sNum = wi[0] * wo[0] + wi[1] * wo[1]; // = wi . wo - z_i z_o (the z terms cancel exactly)
  const st = sNum > 0 ? sNum / Math.max(mi, mo, 1e-6) : sNum;
  const on = A + B * st;
  const eAvg = eonAverageAlbedo(sigma);
  const comp = ((1 - eonAlbedo(mi, sigma)) * (1 - eonAlbedo(mo, sigma))) / (PI * Math.max(1 - eAvg, 1e-6));
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const r = rho[c] as number;
    const rms = (r * r * eAvg) / (1 - r * (1 - eAvg));
    out[c] = (r / PI) * on + rms * comp;
  }
  return out;
}
