import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { PT_RIS_MAX, resolveIntegratorOptions } from './integrator-wgsl.ts';
import { ptMegakernelWgsl } from './megakernel.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const build = (integrator: object) => ptMegakernelWgsl(caps, { format: {}, layout, integrator, shortenNames: false });

describe('integrator.secondaryRis (P4.2f)', () => {
  it('is off by default and then leaves the kernel text alone', () => {
    expect(resolveIntegratorOptions().secondaryRis).toBe(0);
    const off = build({});
    expect(build({ secondaryRis: 0 })).toBe(off);
    expect(off).not.toContain('risW');
  });

  it('compiles a candidate loop with the requested count, on every light selection', () => {
    for (const sel of [{}, { lightGrid: true }, { lightTree: true }]) {
      const on = build({ secondaryRis: 5, ...sel });
      expect(on).toContain('c < 5u');
      expect(on).toContain('risW');
    }
    expect(build({ secondaryRis: 4, lightGrid: true })).toMatch(/rtSampleLightAt\(selectU,\s*p\)/);
  });

  it('refuses what it cannot be combined with', () => {
    expect(() => resolveIntegratorOptions({ secondaryRis: PT_RIS_MAX + 1 })).toThrow(RangeError);
    expect(() => resolveIntegratorOptions({ secondaryRis: 1.5 })).toThrow(RangeError);
    expect(() => resolveIntegratorOptions({ secondaryRis: 2, nee: false })).toThrow(/nee/);
    expect(() => resolveIntegratorOptions({ secondaryRis: 2, spectral: true })).toThrow(/spectral/);
    expect(() => resolveIntegratorOptions({ secondaryRis: 2, frame: true })).toThrow(/frame/);
  });
});

/**
 * The estimator on a toy problem (the CPU twin of `ptRisSelectWgsl` + the MIS tail). Domain y in [0, 1) with the integrand F(y) = Le(y) f(y) (we integrate F over y);
 * the light selection draws y from `pn` (a piecewise density over 4 cells, as an alias pick plus a point would), the BSDF from `pb` (another one). RIS with M candidates from `pn`
 * and the target phat = F; the NEE side weighs by pn / (pn + pb) with the SINGLE-candidate pn, the BSDF side by pb / (pn + pb). Whatever M is, the sum is an unbiased estimate of
 * the integral: E[F W w_nee] + E[F w_bsdf / pb] = int F (pn + pb) / (pn + pb) = int F.
 */
function toy(m: number, seed: number, n: number): { mean: number; se: number; exact: number } {
  let s = seed >>> 0;
  const rand = (): number => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const cell = [0.55, 0.05, 0.3, 0.1]; // pn per cell (a pmf; density = cell * 4)
  const bcell = [0.1, 0.4, 0.2, 0.3];
  const pn = (y: number): number => cell[Math.min(3, Math.floor(y * 4))]! * 4;
  const pb = (y: number): number => bcell[Math.min(3, Math.floor(y * 4))]! * 4;
  const F = (y: number): number => 1 + 3 * Math.sin(6 * y) ** 2 + (y > 0.5 ? 2 : 0);
  const drawN = (): number => {
    let u = rand();
    let c = 0;
    while (c < 3 && u >= cell[c]!) {
      u -= cell[c]!;
      c++;
    }
    return (c + u / cell[c]!) / 4;
  };
  const drawB = (): number => {
    let u = rand();
    let c = 0;
    while (c < 3 && u >= bcell[c]!) {
      u -= bcell[c]!;
      c++;
    }
    return (c + u / bcell[c]!) / 4;
  };
  let sum = 0;
  let sum2 = 0;
  for (let i = 0; i < n; i++) {
    // NEE with RIS
    let wsum = 0;
    let by = -1;
    let bphat = 0;
    for (let c = 0; c < m; c++) {
      const y = drawN();
      const phat = F(y);
      const w = phat / pn(y);
      wsum += w;
      if (rand() * wsum < w) {
        by = y;
        bphat = phat;
      }
    }
    let x = 0;
    if (by >= 0) x += F(by) * (wsum / (m * bphat)) * (pn(by) / (pn(by) + pb(by)));
    // BSDF sample, MIS weight against the single-candidate pn
    const yb = drawB();
    x += (F(yb) / pb(yb)) * (pb(yb) / (pn(yb) + pb(yb)));
    sum += x;
    sum2 += x * x;
  }
  let exact = 0;
  for (let i = 0; i < 4000; i++) exact += F((i + 0.5) / 4000) / 4000;
  const mean = sum / n;
  return { mean, se: Math.sqrt(Math.max(0, sum2 / n - mean * mean) / n), exact };
}

describe('secondary RIS estimator (CPU twin, toy problem)', () => {
  it.each([1, 2, 4, 8, 16])('is unbiased for M = %i (MIS from the single-candidate density)', (m) => {
    const r = toy(m, 12345 + m, 400_000);
    expect(Math.abs(r.mean - r.exact)).toBeLessThan(4 * r.se);
  });
});
