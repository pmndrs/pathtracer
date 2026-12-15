/**
 * Conductor eta/k -> the OpenPBR "F0 + F82 tint" metal (P0.20). glTF carries F0 only (V7: baseColor = normal-incidence
 * reflectance, metallic 1), so a web renderer's metal curve is Schlick between F0 and 1. OpenPBR (and mutracer, which
 * implements it) adds a second anchor: the reflectance at 82 degrees, as a tint on the Schlick value there. This file
 * derives that tint from the exact complex-IOR Fresnel, so the curve is exact at normal incidence and at ~82 degrees and
 * stays smooth in between (a fit of the model, not eta/k itself).
 *
 * Model (Kutz, Hoffmann, Hanika: "Adobe Standard Material" / OpenPBR spec, F82-tint):
 *   F(mu) = Schlick(F0, mu) - mu (1 - mu)^6 * a,    a chosen so F(mubar) = tint * Schlick(F0, mubar),  mubar = 1/7.
 * With specular_color = tint the renderer reproduces F(mubar) = F_exact(mubar) when tint = F_exact(mubar) / Schlick(F0, mubar).
 *
 * Pure and browser-safe (the adapter imports it in the page; the unit test checks it against the closed forms).
 */

/** OpenPBR's fixed anchor, cos(angle) = 1/7 (81.79 degrees). */
export const F82_MU = 1 / 7;

/** Unpolarised Fresnel reflectance of a conductor with complex index (eta + i k) against vacuum, at cosine `cosI` (pbrt's FrComplex, written out with plain numbers). */
export function conductorFresnel(eta: number, k: number, cosI: number): number {
  const c = Math.min(Math.max(cosI, 0), 1);
  const sin2 = 1 - c * c;
  // eta^2 = (eta^2 - k^2) + i 2 eta k
  const e2r = eta * eta - k * k;
  const e2i = 2 * eta * k;
  const d = e2r * e2r + e2i * e2i;
  // sin2 / eta^2 = sin2 * conj(eta^2) / |eta^2|^2
  const s2r = (sin2 * e2r) / d;
  const s2i = (-sin2 * e2i) / d;
  // cosT = sqrt(1 - sin2T), principal root of a complex number
  const ar = 1 - s2r;
  const ai = -s2i;
  const mag = Math.hypot(ar, ai);
  const tr = Math.sqrt(Math.max((mag + ar) / 2, 0));
  const ti = Math.sign(ai || 1) * Math.sqrt(Math.max((mag - ar) / 2, 0));
  const div = (nr: number, ni: number, dr: number, di: number): [number, number] => {
    const q = dr * dr + di * di;
    return [(nr * dr + ni * di) / q, (ni * dr - nr * di) / q];
  };
  // r_parl = (eta c - cosT) / (eta c + cosT); r_perp = (c - eta cosT) / (c + eta cosT)
  const ecr = eta * c;
  const eci = k * c;
  const [pr, pi] = div(ecr - tr, eci - ti, ecr + tr, eci + ti);
  const etr = eta * tr - k * ti;
  const eti = eta * ti + k * tr;
  const [qr, qi] = div(c - etr, -eti, c + etr, eti);
  return (pr * pr + pi * pi + qr * qr + qi * qi) / 2;
}

/** Schlick with F90 = 1. */
export function schlick(f0: number, mu: number): number {
  return f0 + (1 - f0) * (1 - mu) ** 5;
}

export interface F82Channel {
  f0: number;
  /** F_exact(1/7) / Schlick(F0, 1/7), clamped to [0, 1] (OpenPBR's specular_color range). */
  tint: number;
  /** True when the unclamped tint left [0, 1]. */
  clamped: boolean;
}

export function conductorF82(eta: number, k: number): F82Channel {
  const f0 = conductorFresnel(eta, k, 1);
  const raw = conductorFresnel(eta, k, F82_MU) / schlick(f0, F82_MU);
  const tint = Math.min(Math.max(raw, 0), 1);
  return { f0, tint, clamped: tint !== raw };
}

/** The F82-tint metal model's reflectance at `mu` (what a renderer implementing it evaluates; Kutz et al.). */
export function f82Model(f0: number, tint: number, mu: number): number {
  const fb = schlick(f0, F82_MU);
  const a = (fb - tint * fb) / (F82_MU * (1 - F82_MU) ** 6);
  return schlick(f0, mu) - a * mu * (1 - mu) ** 6;
}

/**
 * S12 (V841): the inverse direction. A conductor (eta, k) whose exact Fresnel reproduces an F82-tint metal at its two anchors, F(1) = `f0` and F(1/7) = `tint * Schlick(f0, 1/7)`, so pbrt and
 * Mitsuba (which have no F82 metal) can be given the metal our `f82` option renders. Per channel: damped Newton on (eta, k) from the reflectance conductor (eta 1, k = 2 sqrt(f0) / sqrt(1 - f0)),
 * numerical Jacobian. Between the anchors the exact curve and the F82 model differ by a few thousandths (`conductor-f82.test.ts`); the model reaches `specular_weight` at grazing, the conductor 1,
 * so `specular_weight` != 1 has no such form. Returns null for a channel whose target the Newton iteration cannot reach (the caller falls back to the reflectance conductor and says so).
 */
export function f82ToEtaK(f0: number, tint: number): { eta: number; k: number } | null {
  const f0c = Math.min(Math.max(f0, 1e-4), 0.9999);
  const target1 = f0c;
  const target2 = Math.min(Math.max(tint * schlick(f0c, F82_MU), 0), 1);
  let eta = 1;
  let k = (2 * Math.sqrt(f0c)) / Math.sqrt(1 - f0c);
  const res = (e: number, kk: number): [number, number] => [conductorFresnel(e, kk, 1) - target1, conductorFresnel(e, kk, F82_MU) - target2];
  let r = res(eta, k);
  for (let it = 0; it < 80; it++) {
    if (Math.hypot(r[0], r[1]) < 1e-10) return eta > 0 && k >= 0 ? { eta, k } : null;
    const h = 1e-6 * Math.max(1, eta, k);
    const re = res(eta + h, k);
    const rk = res(eta, k + h);
    const a = (re[0] - r[0]) / h;
    const b = (rk[0] - r[0]) / h;
    const c = (re[1] - r[1]) / h;
    const d = (rk[1] - r[1]) / h;
    const det = a * d - b * c;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return null;
    const de = (d * r[0] - b * r[1]) / det;
    const dk = (-c * r[0] + a * r[1]) / det;
    let t = 1;
    for (let ls = 0; ls < 30; ls++) {
      const ne = eta - t * de;
      const nk = k - t * dk;
      if (ne > 1e-4 && nk >= 0) {
        const nr = res(ne, nk);
        if (Math.hypot(nr[0], nr[1]) < Math.hypot(r[0], r[1])) {
          eta = ne;
          k = nk;
          r = nr;
          break;
        }
      }
      t *= 0.5;
      if (ls === 29) return null;
    }
  }
  return Math.hypot(r[0], r[1]) < 1e-6 ? { eta, k } : null;
}

/** Per-channel `f82ToEtaK` for an RGB F0 and tint (null when any channel fails). */
export function f82RgbToEtaK(f0: readonly number[], tint: readonly number[]): { eta: [number, number, number]; k: [number, number, number] } | null {
  const eta: number[] = [];
  const k: number[] = [];
  for (let c = 0; c < 3; c++) {
    const s = f82ToEtaK(f0[c] as number, tint[c] as number);
    if (!s) return null;
    eta.push(s.eta);
    k.push(s.k);
  }
  return { eta: eta as [number, number, number], k: k as [number, number, number] };
}
