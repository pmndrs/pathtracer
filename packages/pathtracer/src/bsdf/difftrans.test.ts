import { describe, expect, it } from 'vitest';
import { PT_FLAG_REFLECTION, PT_FLAG_TRANSMISSION, ptBsdfEval, ptBsdfIsDelta, ptBsdfSample, type PtVec3 } from './bsdf.ts';
import { ptBsdfWgsl } from './bsdf-wgsl.ts';
import { ptDiffTrans } from './materials.ts';
import { bruteForceAlbedo, chiSquareTest, dirFromAngles, mcAlbedo, rng } from './bsdf.testutil.ts';

const WO_THETA = [0, 30, 60, 85, 95, 120, 150, 180];

describe('diffuse transmission lobe (P2.29)', () => {
  it('white furnace: R + T = 1 reads 1 from both sides (brute force and sampler), split into the two lobes', () => {
    const p = ptDiffTrans([0.6, 0.6, 0.6], [0.4, 0.4, 0.4]);
    for (const th of WO_THETA) {
      const wo = dirFromAngles(th, 33);
      const bf = bruteForceAlbedo(p, wo);
      for (let c = 0; c < 3; c++) {
        expect(bf.refl[c]).toBeCloseTo(0.6, 3);
        expect(bf.trans[c]).toBeCloseTo(0.4, 3);
      }
      expect(bf.pdfRefl + bf.pdfTrans).toBeCloseTo(1, 3);
      const mc = mcAlbedo(p, wo, 60_000, 7);
      for (let c = 0; c < 3; c++) {
        expect(Math.abs(mc.refl[c]! + mc.trans[c]! - 1)).toBeLessThan(1e-9 + 5 * mc.se[c]!);
        expect(Math.abs(mc.refl[c]! - 0.6)).toBeLessThan(0.02);
      }
      expect(mc.success).toBe(1);
    }
  });

  it('coloured R and T with different max components: unbiased per channel (the lobe choice follows max(R), max(T))', () => {
    const R: PtVec3 = [0.8, 0.1, 0.05];
    const T: PtVec3 = [0.1, 0.5, 0.2];
    const p = ptDiffTrans(R, T);
    for (const th of [20, 100]) {
      const wo = dirFromAngles(th, 10);
      const mc = mcAlbedo(p, wo, 200_000, 11);
      const bf = bruteForceAlbedo(p, wo);
      for (let c = 0; c < 3; c++) {
        expect(Math.abs(mc.refl[c]! - R[c]!)).toBeLessThan(5 * mc.se[c]! + 1e-9);
        expect(Math.abs(mc.trans[c]! - T[c]!)).toBeLessThan(5 * mc.se[c]! + 1e-9);
        expect(bf.refl[c]).toBeCloseTo(R[c]!, 3);
        expect(bf.trans[c]).toBeCloseTo(T[c]!, 3);
      }
      expect(bf.pdfRefl + bf.pdfTrans).toBeCloseTo(1, 3);
    }
  });

  it('is symmetric (f(wo, wi) = f(wi, wo)) and its sample agrees with eval', () => {
    const p = ptDiffTrans([0.5, 0.3, 0.2], [0.3, 0.4, 0.6]);
    const rand = rng(3);
    for (let i = 0; i < 300; i++) {
      const wo = dirFromAngles(rand() * 180, rand() * 360);
      const s = ptBsdfSample(p, wo, [rand(), rand(), rand()]);
      expect(s.flags).not.toBe(0);
      expect(s.etap).toBe(1);
      const same = s.wi[2] * wo[2] > 0;
      expect(s.flags).toBe(same ? PT_FLAG_REFLECTION : PT_FLAG_TRANSMISSION);
      const e = ptBsdfEval(p, wo, s.wi);
      for (let c = 0; c < 3; c++) expect(e.f[c]).toBeCloseTo(s.f[c]!, 12);
      expect(e.pdf).toBeCloseTo(s.pdf, 12);
      const back = ptBsdfEval(p, s.wi, wo);
      for (let c = 0; c < 3; c++) expect(back.f[c]).toBeCloseTo(e.f[c]!, 12);
    }
    expect(ptBsdfIsDelta(p)).toBe(false);
  });

  it('sampler matches its pdf (chi-square) from both sides, and rejects a wrong one', () => {
    const p = ptDiffTrans([0.7, 0.2, 0.1], [0.2, 0.6, 0.3]);
    for (const th of [30, 150]) {
      const wo = dirFromAngles(th, 40);
      const r = chiSquareTest(p, wo, 400_000, 5);
      expect(r.p).toBeGreaterThan(0.01);
    }
    // wrong expectation: the lobes' shares swapped
    const wrong = ptDiffTrans([0.2, 0.6, 0.3], [0.7, 0.2, 0.1]);
    expect(chiSquareTest(p, dirFromAngles(30, 40), 400_000, 5, {}, wrong).p).toBeLessThan(1e-6);
  });

  it('a black lobe pair fails the sample instead of dividing by zero', () => {
    const p = ptDiffTrans([0, 0, 0], [0, 0, 0]);
    expect(ptBsdfSample(p, [0, 0, 1], [0.3, 0.3, 0.3]).flags).toBe(0);
    expect(ptBsdfEval(p, [0, 0, 1], [0, 0.6, 0.8]).pdf).toBe(0);
  });

  it('the WGSL lobe is gated: no text without the option, the kind constant with it', () => {
    expect(ptBsdfWgsl()).not.toContain('PT_BSDF_DIFFTRANS');
    const on = ptBsdfWgsl({ diffTrans: true });
    expect(on).toContain('const PT_BSDF_DIFFTRANS: u32 = 6u;');
    expect(on).toContain('ptDiffTransShareR');
  });
});
