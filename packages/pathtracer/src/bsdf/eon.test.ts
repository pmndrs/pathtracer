import { describe, expect, it } from 'vitest';
import { PT_BSDF_CONDUCTOR, PT_CONDUCTOR_F82, PT_F82_MU, ptBsdfEval, ptBsdfSample, ptFrComplex, ptFrF82, type PtBsdfParams, type PtVec3 } from './bsdf.ts';
import { EON_G_AVG, eonAB, eonAlbedo, eonAverageAlbedo, eonEval, eonG } from './eon.ts';
import { ptDiffuse } from './materials.ts';
import { bruteForceAlbedo, chiSquareTest, dirFromAngles, mcAlbedo } from './bsdf.testutil.ts';

const rough = (rho: PtVec3, sigma: number): PtBsdfParams => ({ ...ptDiffuse(rho), alpha: [sigma, sigma] });

/** Midpoint quadrature of the Fujii term (rho = 1) over the hemisphere, from its definition (no use of the analytic E). */
function fujiiAlbedo(mu: number, sigma: number, n = 900): number {
  const { A, B } = eonAB(sigma);
  const si = Math.sqrt(1 - mu * mu);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const th = ((i + 0.5) / n) * (Math.PI / 2);
    const mo = Math.cos(th);
    const so = Math.sin(th);
    for (let j = 0; j < n; j++) {
      const ph = ((j + 0.5) / n) * 2 * Math.PI;
      const s = si * so * Math.cos(ph);
      const t = s > 0 ? Math.max(mu, mo) : 1;
      sum += ((A + (B * s) / t) / Math.PI) * mo * so;
    }
  }
  return (sum * (Math.PI / 2 / n) * (2 * Math.PI)) / n;
}

describe('EON rough diffuse (S12, V840)', () => {
  it('the analytic directional albedo of the Fujii term equals its quadrature', () => {
    for (const sigma of [0.4, 1]) for (const mu of [0.04, 0.3, 0.7, 0.98]) expect(Math.abs(eonAlbedo(mu, sigma) - fujiiAlbedo(mu, sigma))).toBeLessThan(2e-6);
  });

  it('the cosine-weighted average albedo constant is 2/3 - 28/(15 pi)', () => {
    let acc = 0;
    const n = 200_000;
    for (let i = 0; i < n; i++) {
      const m = (i + 0.5) / n;
      acc += (2 * m * eonG(m)) / n;
    }
    expect(acc).toBeCloseTo(EON_G_AVG, 9);
    expect(eonAverageAlbedo(1)).toBeCloseTo(eonAB(1).A + eonAB(1).B * EON_G_AVG, 14);
  });

  it('sigma 0 is Lambert exactly', () => {
    const wo = dirFromAngles(50, 10);
    const wi = dirFromAngles(20, 200);
    const f = eonEval([0.8, 0.4, 0.1], 0, wo, wi);
    expect(f[0]).toBeCloseTo(0.8 / Math.PI, 14);
    expect(f[2]).toBeCloseTo(0.1 / Math.PI, 14);
  });

  it('white furnace: rho = 1 reflects everything at every sigma and view angle (the compensation term)', () => {
    for (const sigma of [0.25, 0.6, 1]) {
      for (const th of [0, 40, 75, 88]) {
        const bf = bruteForceAlbedo(rough([1, 1, 1], sigma), dirFromAngles(th, 30));
        for (let c = 0; c < 3; c++) expect(Math.abs((bf.refl[c] as number) - 1)).toBeLessThan(3e-3);
      }
    }
  });

  it('a darker rho never reflects more than rho gives it; albedo grows with rho', () => {
    const wo = dirFromAngles(35, 0);
    const a = bruteForceAlbedo(rough([0.2, 0.5, 0.8], 1), wo).refl;
    expect(a[0]).toBeLessThan(0.2 + 0.03);
    expect(a[1]).toBeLessThan(0.5 + 0.03);
    expect(a[2]).toBeLessThan(0.8 + 0.03);
    expect(a[0] < a[1] && a[1] < a[2]).toBe(true);
  });

  it('is reciprocal and non-negative', () => {
    for (let i = 0; i < 400; i++) {
      const wo = dirFromAngles(((i * 37) % 89) + 0.5, (i * 53) % 360);
      const wi = dirFromAngles(((i * 61) % 89) + 0.5, (i * 97) % 360);
      const a = eonEval([0.7, 0.7, 0.7], 0.8, wo, wi);
      const b = eonEval([0.7, 0.7, 0.7], 0.8, wi, wo);
      expect(Math.abs((a[0] as number) - (b[0] as number))).toBeLessThan(1e-12);
      expect(a[0]).toBeGreaterThan(0);
    }
  });

  it('flattens the lobe: a rough sphere keeps its brightness at grazing view while Lambert would fade the same way (retro-reflection at wi = wo exceeds the Lambert value)', () => {
    const wo = dirFromAngles(60, 0);
    const back = (eonEval([0.8, 0.8, 0.8], 1, wo, wo)[0] as number) * Math.PI;
    expect(back).toBeGreaterThan(0.8 * 1.08);
    const side = (eonEval([0.8, 0.8, 0.8], 1, wo, dirFromAngles(60, 180))[0] as number) * Math.PI;
    expect(side).toBeLessThan(0.8);
  });

  it('sampling is cosine-weighted and unbiased: the Monte Carlo albedo equals the quadrature', () => {
    const p = rough([0.6, 0.6, 0.6], 0.9);
    for (const th of [10, 60]) {
      const wo = dirFromAngles(th, 20);
      const mc = mcAlbedo(p, wo, 60_000, 3);
      const bf = bruteForceAlbedo(p, wo);
      expect(Math.abs((mc.refl[0] as number) - (bf.refl[0] as number))).toBeLessThan(6 * mc.se[0]! + 1e-4);
    }
    const chi = chiSquareTest(p, dirFromAngles(30, 0), 200_000, 5);
    expect(chi.p).toBeGreaterThan(1e-3);
  });

  it('works from the back side like Lambert (both directions mirrored)', () => {
    const f = ptBsdfEval(rough([0.5, 0.5, 0.5], 0.7), dirFromAngles(130, 0), dirFromAngles(150, 80));
    const g = ptBsdfEval(rough([0.5, 0.5, 0.5], 0.7), dirFromAngles(50, 0), dirFromAngles(30, 80));
    expect(f.f[0]).toBeCloseTo(g.f[0] as number, 12);
    const s = ptBsdfSample(rough([0.5, 0.5, 0.5], 0.7), dirFromAngles(130, 0), [0, 0.3, 0.6]);
    expect(s.wi[2]).toBeLessThan(0);
  });
});

describe('F82-tint metal Fresnel (S12, V841)', () => {
  const f0: PtVec3 = [0.95, 0.64, 0.54]; // copper-ish
  it('tint 1 is Schlick, tint scales Schlick at mu = 1/7, F(1) = F0, weight scales the lot', () => {
    for (const mu of [0.05, 0.3, 0.9, 1]) {
      const f = ptFrF82(mu, f0, [1, 1, 1], 1);
      for (let c = 0; c < 3; c++) expect(f[c]).toBeCloseTo((f0[c] as number) + (1 - (f0[c] as number)) * (1 - mu) ** 5, 12);
    }
    const tint: PtVec3 = [0.9, 0.8, 0.6];
    const at = ptFrF82(PT_F82_MU, f0, tint, 1);
    for (let c = 0; c < 3; c++) {
      const schlick = (f0[c] as number) + (1 - (f0[c] as number)) * (1 - PT_F82_MU) ** 5;
      expect(at[c]).toBeCloseTo((tint[c] as number) * schlick, 12);
    }
    expect(ptFrF82(1, f0, tint, 1)[1]).toBeCloseTo(f0[1] as number, 12);
    expect(ptFrF82(0.4, f0, tint, 0.5)[2]).toBeCloseTo(0.5 * (ptFrF82(0.4, f0, tint, 1)[2] as number), 12);
    expect(ptFrF82(0, f0, tint, 1)[0]).toBe(1); // grazing -> 1
  });

  it('a conductor with ior 0 uses it in eval and sampling; ior 1 keeps the complex Fresnel', () => {
    const tint: PtVec3 = [0.8, 0.7, 0.5];
    const base: PtBsdfParams = { kind: PT_BSDF_CONDUCTOR, reflectance: f0, eta: tint, k: [1, 0, 0], alpha: [0.2, 0.2], ior: PT_CONDUCTOR_F82 };
    const wo = dirFromAngles(50, 0);
    const wi = dirFromAngles(40, 180);
    const e = ptBsdfEval(base, wo, wi);
    const complexP: PtBsdfParams = { ...base, reflectance: [0, 0, 0], eta: [1, 1, 1], k: [2, 2, 2], ior: 1 };
    const c = ptBsdfEval(complexP, wo, wi);
    // same lobe shape: the ratio of f is the ratio of the two Fresnel terms at the half-vector angle
    const wm: PtVec3 = [wo[0] + wi[0], wo[1] + wi[1], wo[2] + wi[2]];
    const l = Math.hypot(...wm);
    const d = Math.abs((wo[0] * wm[0] + wo[1] * wm[1] + wo[2] * wm[2]) / l);
    expect((e.f[0] as number) / (c.f[0] as number)).toBeCloseTo((ptFrF82(d, f0, tint, 1)[0] as number) / ptFrComplex(d, 1, 2), 9);
    expect(e.pdf).toBe(c.pdf);
    const s = ptBsdfSample(base, wo, [0, 0.4, 0.7]);
    const se = ptBsdfEval(base, wo, s.wi);
    expect((s.f[1] as number) / (se.f[1] as number)).toBeCloseTo(1, 9);
  });
});
