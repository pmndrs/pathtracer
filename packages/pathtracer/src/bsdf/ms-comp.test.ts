import { describe, expect, it } from 'vitest';
import { ptBsdfEval, ptBsdfSample, type PtBsdfOptions, type PtVec3 } from './bsdf.ts';
import { ptBsdfWgsl } from './bsdf-wgsl.ts';
import { ptDielectricAlbedoExact } from './layered-lut.ts';
import { ptMsAlbedo, ptMsCompWgsl, ptTurquinFactor } from './ms-comp.ts';
import { ptConductor, ptDiffuse } from './materials.ts';
import { bruteForceAlbedo, dirFromAngles, mcAlbedo } from './bsdf.testutil.ts';

const MIRROR_ETA: PtVec3 = [1e-4, 1e-4, 1e-4];
const MIRROR_K: PtVec3 = [1e4, 1e4, 1e4];
const GOLD_ETA: PtVec3 = [0.143, 0.375, 1.442];
const GOLD_K: PtVec3 = [3.983, 2.386, 1.603];
const TURQUIN: PtBsdfOptions = { msCompensation: 'turquin' };

describe('Turquin multiple-scattering compensation (P2.5)', () => {
  it('the table matches the direct integral of the F = 1 lobe (A + B of the albedo table at F0 = 1)', () => {
    let worst = 0;
    for (const r of [0.2, 0.35, 0.5, 0.7, 0.85, 1]) {
      for (const mu of [0.1, 0.25, 0.5, 0.75, 0.95]) {
        const direct = ptDielectricAlbedoExact(1e6, mu, r); // ior -> inf: F = 1
        worst = Math.max(worst, Math.abs(ptMsAlbedo(mu, r * r) - direct));
      }
    }
    expect(worst).toBeLessThan(0.02);
  });

  it('white furnace: a rough conductor with F0 = 1 reads 1 with the option on, below 1 without', () => {
    for (const rough of [0.3, 0.6, 1]) {
      const p = ptConductor(MIRROR_ETA, MIRROR_K, rough);
      for (const th of [0, 40, 70]) {
        const wo = dirFromAngles(th, 25);
        const off = bruteForceAlbedo(p, wo).refl[0];
        const on = bruteForceAlbedo(p, wo, TURQUIN).refl[0];
        if (process.env.PT_VERBOSE) console.log(`furnace rough ${rough} th ${th}: off ${off.toFixed(4)} on ${on.toFixed(4)}`);
        // The table error (bilinear, 16 x 16) bounds the residual; a rough lobe at grazing angles loses the most.
        expect(Math.abs(on - 1), `rough ${rough} th ${th}: off ${off} on ${on}`).toBeLessThan(0.015);
        expect(on).toBeGreaterThan(off - 1e-9);
      }
    }
  });

  it('pdf is unchanged and eval agrees with the sampler (Monte Carlo)', () => {
    const p = ptConductor(GOLD_ETA, GOLD_K, 0.6);
    for (const th of [10, 60]) {
      const wo = dirFromAngles(th, 25);
      const wi = dirFromAngles(35, 200);
      expect(ptBsdfEval(p, wo, wi, TURQUIN).pdf).toBe(ptBsdfEval(p, wo, wi).pdf);
      const bf = bruteForceAlbedo(p, wo, TURQUIN);
      const mc = mcAlbedo(p, wo, 60_000, 11 + th, TURQUIN);
      for (let c = 0; c < 3; c++) expect(Math.abs((mc.refl[c] as number) - (bf.refl[c] as number))).toBeLessThan(5 * (mc.se[c] as number) + 4e-3);
    }
  });

  it('coloured metal: compensation scales by 1 + F0 (1/E - 1) per channel; smooth and diffuse lobes are untouched', () => {
    const p = ptConductor(GOLD_ETA, GOLD_K, 0.5);
    const wo = dirFromAngles(50, 10);
    const wi = dirFromAngles(30, 190);
    const a = ptBsdfEval(p, wo, wi);
    const b = ptBsdfEval(p, wo, wi, TURQUIN);
    const k = ptTurquinFactor([0.9, 0.8, 0.4], Math.cos((50 * Math.PI) / 180), p.alpha);
    for (let c = 0; c < 3; c++) expect(b.f[c]).toBeGreaterThan(a.f[c] as number);
    expect(k[0] as number).toBeGreaterThan(k[2] as number); // brighter F0 gains more
    const smooth = ptConductor(GOLD_ETA, GOLD_K, 0);
    expect(ptBsdfSample(smooth, wo, [0.3, 0.3, 0.3], TURQUIN).f).toEqual(ptBsdfSample(smooth, wo, [0.3, 0.3, 0.3]).f);
    const d = ptDiffuse([0.5, 0.5, 0.5]);
    expect(ptBsdfEval(d, wo, wi, TURQUIN)).toEqual(ptBsdfEval(d, wo, wi));
  });

  it('off by default: the kernel text of the default and of msCompensation none is identical, the option adds the table', () => {
    const base = ptBsdfWgsl();
    expect(ptBsdfWgsl({ msCompensation: 'none' })).toBe(base);
    const on = ptBsdfWgsl(TURQUIN);
    expect(on).toContain('ptMsFactor');
    expect(base).not.toContain('PT_MS_E');
    expect(on.length - base.length).toBeLessThan(2600);
    expect(ptMsCompWgsl()).toContain('PT_MS_E');
  });
});
