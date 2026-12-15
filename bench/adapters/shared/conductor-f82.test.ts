import { describe, expect, it } from 'vitest';
import { conductorF0 } from '../../exporters/common.ts';
import { F82_MU, conductorF82, conductorFresnel, f82Model, f82RgbToEtaK, f82ToEtaK, schlick } from './conductor-f82.ts';

const COPPER = { eta: [0.2, 0.924, 1.102], k: [3.912, 2.452, 2.142] };

describe('conductor F0 / F82 tint (P0.20)', () => {
  it('complex Fresnel at normal incidence is the closed form F0', () => {
    for (let c = 0; c < 3; c++) expect(conductorFresnel(COPPER.eta[c]!, COPPER.k[c]!, 1)).toBeCloseTo(conductorF0(COPPER.eta[c]!, COPPER.k[c]!), 12);
  });
  it('k = 0 reduces to the dielectric Fresnel (eta 1.5: 4% at normal, 1 at grazing)', () => {
    expect(conductorFresnel(1.5, 0, 1)).toBeCloseTo(0.04, 12);
    expect(conductorFresnel(1.5, 0, 0)).toBeCloseTo(1, 12);
    // Brewster-free average of Rs and Rp at 60 degrees, closed form
    const ci = 0.5;
    const ct = Math.sqrt(1 - (1 - ci * ci) / 2.25);
    const rs = ((ci - 1.5 * ct) / (ci + 1.5 * ct)) ** 2;
    const rp = ((1.5 * ci - ct) / (1.5 * ci + ct)) ** 2;
    expect(conductorFresnel(1.5, 0, ci)).toBeCloseTo((rs + rp) / 2, 12);
  });
  it('stays in [0, 1] and reaches 1 at grazing incidence (low-eta metals dip first: the pseudo-Brewster dip F82 exists to capture)', () => {
    let min = 1;
    for (const c of [1, 0.8, 0.5, 0.3, 0.14, 0.05, 0]) {
      const f = conductorFresnel(0.2, 3.912, c);
      expect(f).toBeGreaterThanOrEqual(0);
      expect(f).toBeLessThanOrEqual(1);
      min = Math.min(min, f);
    }
    expect(conductorFresnel(0.2, 3.912, 0)).toBeCloseTo(1, 9);
    const fs = [1, 0.8, 0.5, 0.3, 0.14, 0.05, 0].map((c) => conductorFresnel(0.2, 3.912, c));
    expect(fs.some((f, i) => i > 0 && f < fs[i - 1]! - 1e-6)).toBe(true); // a dip before the final rise
  });
  it('the F82 model reproduces F0 at mu 1 and the exact Fresnel at mu = 1/7', () => {
    for (let c = 0; c < 3; c++) {
      const { f0, tint } = conductorF82(COPPER.eta[c]!, COPPER.k[c]!);
      expect(f82Model(f0, tint, 1)).toBeCloseTo(f0, 12);
      expect(f82Model(f0, tint, F82_MU)).toBeCloseTo(conductorFresnel(COPPER.eta[c]!, COPPER.k[c]!, F82_MU), 9);
      expect(f82Model(f0, 1, 0.5)).toBeCloseTo(schlick(f0, 0.5), 12); // tint 1 is plain Schlick
    }
  });
  it('the F82 curve follows the exact one better than F0-only Schlick between 30 and 85 degrees (copper)', () => {
    for (let c = 0; c < 3; c++) {
      const { f0, tint } = conductorF82(COPPER.eta[c]!, COPPER.k[c]!);
      let errSchlick = 0;
      let errF82 = 0;
      for (const deg of [30, 45, 60, 70, 78, 82, 85]) {
        const mu = Math.cos((deg * Math.PI) / 180);
        const exact = conductorFresnel(COPPER.eta[c]!, COPPER.k[c]!, mu);
        errSchlick += Math.abs(schlick(f0, mu) - exact);
        errF82 += Math.abs(f82Model(f0, tint, mu) - exact);
      }
      expect(errF82).toBeLessThan(errSchlick);
    }
  });
});

describe('F82 -> conductor eta / k (S12, V841)', () => {
  it('reproduces both anchors for a range of F0 and tint', () => {
    // a conductor reaches only some tints at a given F0 (F0 0.6: 0.59 to 1.27; F0 0.97: 0.91 to 1.01): the pairs below are inside, the last one is not
    for (const [f0, tint] of [[0.05, 1], [0.3, 1], [0.3, 0.85], [0.6, 1], [0.6, 0.7], [0.9, 0.9], [0.97, 1]] as const) {
      {
        const s = f82ToEtaK(f0, tint);
        expect(s, `f0 ${f0} tint ${tint}`).not.toBeNull();
        expect(conductorFresnel(s!.eta, s!.k, 1)).toBeCloseTo(f0, 7);
        expect(conductorFresnel(s!.eta, s!.k, F82_MU)).toBeCloseTo(tint * schlick(f0, F82_MU), 7);
      }
    }
    expect(f82ToEtaK(0.97, 0.5)).toBeNull();
  });
  it('the conductor follows the F82 model between the anchors to ~0.02 (copper-like tint; 0.04 at the grazing 0.05)', () => {
    const f0 = [0.95, 0.64, 0.54];
    const tint = [0.95, 0.75, 0.7];
    const fit = f82RgbToEtaK(f0, tint)!;
    expect(fit).not.toBeNull();
    let worst = 0;
    for (let c = 0; c < 3; c++) for (const mu of [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]) worst = Math.max(worst, Math.abs(conductorFresnel(fit.eta[c]!, fit.k[c]!, mu) - f82Model(f0[c]!, tint[c]!, mu)));
    expect(worst).toBeLessThan(0.045);
  });
});
