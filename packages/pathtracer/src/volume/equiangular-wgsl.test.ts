import { describe, expect, it } from 'vitest';
import { densityMixSample, densityPdf, densityProposal, densitySample, equiangularDistance, equiangularMixSample, equiangularPdf, equiangularSegment, expPdf, gridDensityEstimate, gridForcedEstimate, ptEquiangularWgsl } from './equiangular-wgsl.ts';

// One homogeneous grey segment [0, L) along +x, a point lamp q at distance h from the ray (isotropic phase): the single-scatter integrand toward q is
//   f(t) = exp(-s t) s a * (1/4pi) * E * exp(-s r(t)) / r(t)^2,  r(t)^2 = h^2 + (t - t0)^2   (E = lamp intensity; unoccluded, the MIS weight is 1).
// E[F] over the sampling density must equal integral_0^L f(t) dt (a 1D quadrature).
function run(h: number, t0: number, L: number, s: number, a: number, mode: 'exp' | 'eq' | 'mix') {
  const f = (t: number): number => {
    const r2 = h * h + (t - t0) * (t - t0);
    return (Math.exp(-s * t) * s * a * Math.exp(-s * Math.sqrt(r2))) / (4 * Math.PI * r2);
  };
  // reference: composite Gauss-Legendre-free brute force, midpoint on a graded grid (h can be 0.02 so 2e6 points)
  let exact = 0;
  const M = 2_000_000;
  for (let i = 0; i < M; i++) exact += f(((i + 0.5) / M) * L);
  exact *= L / M;
  const seg = equiangularSegment([t0, h, 0], [1, 0, 0], L)!;
  const N = 400_000;
  let sum = 0;
  let sum2 = 0;
  let state = 12345;
  const rnd = (): number => {
    state = (state + 0x6d2b79f5) | 0;
    let z = Math.imul(state ^ (state >>> 15), 1 | state);
    z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z;
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < N; i++) {
    const u = rnd();
    let est: number;
    if (mode === 'exp') {
      const m = equiangularMixSample(u, s, L, null);
      est = f(m.t) / m.pdf;
    } else if (mode === 'eq') {
      const t = equiangularDistance(u, seg, L);
      est = f(t) / equiangularPdf(t, seg);
    } else {
      const m = equiangularMixSample(u, s, L, seg);
      est = f(m.t) / m.pdf;
    }
    sum += est;
    sum2 += est * est;
  }
  const mean = sum / N;
  const variance = sum2 / N - mean * mean;
  return { mean, exact, se: Math.sqrt(variance / N), variance };
}

describe('equiangular distance sampling (V4.1)', () => {
  const cases = [
    { h: 0.05, t0: 1.2, L: 3, s: 0.1, a: 0.9 },
    { h: 0.3, t0: -0.5, L: 3, s: 0.5, a: 0.9 }, // foot of the perpendicular outside the segment
    { h: 0.02, t0: 2.9, L: 3, s: 0.05, a: 0.99 },
  ];
  for (const c of cases) {
    it(`mixture and equiangular means equal the quadrature within 4 SE (h ${c.h}, t0 ${c.t0})`, () => {
      for (const mode of ['eq', 'mix'] as const) {
        const r = run(c.h, c.t0, c.L, c.s, c.a, mode);
        expect(Math.abs(r.mean - r.exact)).toBeLessThan(4 * r.se + 1e-4 * r.exact);
      }
    });
  }
  it('has lower variance than the exponential distance alone when the light is close to the ray', () => {
    const c = cases[0]!;
    const e = run(c.h, c.t0, c.L, c.s, c.a, 'exp');
    const m = run(c.h, c.t0, c.L, c.s, c.a, 'mix');
    expect(m.variance).toBeLessThan(e.variance / 3);
  });
  it('densities integrate to one and the degenerate segment is null', () => {
    const seg = equiangularSegment([1, 0.1, 0], [1, 0, 0], 3)!;
    let ie = 0;
    let iq = 0;
    const M = 400000;
    for (let i = 0; i < M; i++) {
      const t = ((i + 0.5) / M) * 3;
      ie += expPdf(t, 0.2, 3);
      iq += equiangularPdf(t, seg);
    }
    expect((ie * 3) / M).toBeCloseTo(1, 4);
    expect((iq * 3) / M).toBeCloseTo(1, 4);
    expect(equiangularSegment([1, 0, 0], [1, 0, 0], 3)).toBeNull();
  });
  it('emits a function that calls the forced vertex NEE and uses atan2 / tan', () => {
    const w = ptEquiangularWgsl();
    expect(w).toContain('ptSampleLdMedium');
    expect(w).toContain('atan2');
    expect(w).toContain('RT_LIGHT_TRIANGLE');
  });
});

// V4.4 (`forcedGrid`): a heterogeneous grey segment [0, L) along +x (extinction sigma(t) <= mu, a smooth 1D profile with an empty stretch), a point lamp at height h over t0, the shadow
// transmittance toward the lamp a closed form (the twin tests the distance + ratio-tracked T(0, t), not the shadow ray). Reference: a midpoint quadrature of T(0, t) sigma_s(t) Ld(t)
// with T accumulated on the same grid. Also the plain estimator the forced one replaces: delta tracking's first real collision with its own light sample.
describe('forced / equiangular estimate on a grid segment (V4.4)', () => {
  const L = 3;
  const mu = 1.2;
  const albedo = 0.9;
  const sigma = (t: number): number => (t > 1.6 && t < 2.0 ? 0 : mu * (0.05 + 0.9 * Math.sin(1.3 * t + 0.4) ** 2));
  const mk = (seed: number) => {
    let state = seed;
    return (): number => {
      state = (state + 0x6d2b79f5) | 0;
      let z = Math.imul(state ^ (state >>> 15), 1 | state);
      z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z;
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
  };
  const setup = (h: number, t0: number) => {
    const ld = (t: number): number => {
      const r2 = h * h + (t - t0) * (t - t0);
      return (5 * Math.exp(-0.3 * Math.sqrt(r2))) / (4 * Math.PI * r2);
    };
    const M = 2_000_000;
    const dt = L / M;
    let tau = 0;
    let exact = 0;
    for (let i = 0; i < M; i++) {
      const t = (i + 0.5) * dt;
      const s = sigma(t);
      exact += Math.exp(-(tau + 0.5 * s * dt)) * albedo * s * ld(t) * dt;
      tau += s * dt;
    }
    return { ld, exact, seg: equiangularSegment([t0, h, 0], [1, 0, 0], L)! };
  };
  const stats = (f: () => number, n: number) => {
    let sum = 0;
    let sum2 = 0;
    for (let i = 0; i < n; i++) {
      const e = f();
      sum += e;
      sum2 += e * e;
    }
    const mean = sum / n;
    const variance = sum2 / n - mean * mean;
    return { mean, variance, se: Math.sqrt(variance / n) };
  };
  const N = 100_000;
  for (const c of [{ h: 0.05, t0: 1.2 }, { h: 0.3, t0: -0.4 }, { h: 0.1, t0: 1.8 }]) {
    it(`forced, mixture and delta tracking agree with the quadrature within 4 SE (h ${c.h}, t0 ${c.t0})`, () => {
      const { ld, exact, seg } = setup(c.h, c.t0);
      const rnd = mk(777);
      const forced = stats(() => gridForcedEstimate(rnd(), sigma, albedo, mu, L, null, ld, rnd), N);
      const mix = stats(() => gridForcedEstimate(rnd(), sigma, albedo, mu, L, seg, ld, rnd), N);
      // the estimator they replace: delta tracking to the first real collision (prob sigma / mu at each majorant event), its light sample at the collision
      const plain = stats(() => {
        let t = 0;
        for (;;) {
          t += -Math.log(1 - rnd()) / mu;
          if (t >= L) return 0;
          if (rnd() < sigma(t) / mu) return albedo * ld(t);
        }
      }, N);
      for (const r of [forced, mix, plain]) expect(Math.abs(r.mean - exact)).toBeLessThan(4 * r.se + 1e-4 * exact);
      // equiangular ignores the density: over the empty stretch (t0 1.8) its samples land where sigma_s = 0 and the gain over the majorant exponential is small (variance forced / mix 9.3, 1.0, 1.2 for the three cases; plain delta tracking / mix 3.2, 3.0, 0.47 at 1e5 trials).
      if (c.t0 === 1.2) expect(mix.variance).toBeLessThan(forced.variance / 3);
      console.log(`V4.4 twin h ${c.h} t0 ${c.t0}: exact ${exact.toExponential(4)} forced ${forced.mean.toExponential(4)} +- ${forced.se.toExponential(1)} mix ${mix.mean.toExponential(4)} +- ${mix.se.toExponential(1)} plain ${plain.mean.toExponential(4)} +- ${plain.se.toExponential(1)}; var forced/mix ${(forced.variance / mix.variance).toFixed(2)} plain/mix ${(plain.variance / mix.variance).toFixed(2)}`);
    });
  }
  // V740 density proposal: the same segment, K bins of ext T / r^2 mixed with the majorant exponential. `sun` = no light point (a constant Ld, equal bins in t).
  for (const c of [{ h: 0.05, t0: 1.2 }, { h: 0.3, t0: -0.4 }, { h: 0.1, t0: 1.8 }, { h: 0.1, t0: 1.8, sun: true }]) {
    it(`density proposal agrees with the quadrature within 4 SE and beats the equiangular mixture (h ${c.h}, t0 ${c.t0}${c.sun ? ', sun' : ''})`, () => {
      const base = setup(c.h, c.t0);
      const ld = c.sun ? (): number => 0.4 : base.ld;
      let exact = base.exact;
      if (c.sun) {
        // quadrature of T(0, t) sigma_s(t) for the constant Ld
        const M = 2_000_000;
        const dt = L / M;
        let tau = 0;
        exact = 0;
        for (let i = 0; i < M; i++) {
          const s = sigma((i + 0.5) * dt);
          exact += Math.exp(-(tau + 0.5 * s * dt)) * albedo * s * 0.4 * dt;
          tau += s * dt;
        }
      }
      const rnd = mk(4242);
      const useSeg = c.sun ? null : base.seg;
      const dens = stats(() => gridDensityEstimate(rnd(), sigma, albedo, mu, L, useSeg, 8, ld, rnd), N);
      const mix = stats(() => gridForcedEstimate(rnd(), sigma, albedo, mu, L, useSeg, ld, rnd), N);
      expect(Math.abs(dens.mean - exact)).toBeLessThan(4 * dens.se + 1e-4 * exact);
      console.log(`V740 twin h ${c.h} t0 ${c.t0}${c.sun ? ' (sun)' : ''}: exact ${exact.toExponential(4)} density ${dens.mean.toExponential(4)} +- ${dens.se.toExponential(1)}; variance equi-mix (exponential only for the sun) / density ${(mix.variance / dens.variance).toFixed(2)}`);
      expect(dens.variance).toBeLessThan(mix.variance);
    });
  }
  it('the density proposal integrates to one, its sampler follows its pdf and a flat table is the equiangular density', () => {
    const seg = equiangularSegment([1.2, 0.1, 0], [1, 0, 0], L)!;
    for (const s of [seg, null]) {
      const d = densityProposal(sigma, 8, s, L);
      let integral = 0;
      const M = 400000;
      for (let i = 0; i < M; i++) integral += densityPdf(((i + 0.5) / M) * L, d);
      expect((integral * L) / M).toBeCloseTo(1, 3);
      // the histogram of samples over the bins matches p
      const counts = new Array<number>(8).fill(0);
      const rnd = mk(5);
      const S = 200000;
      for (let i = 0; i < S; i++) {
        const t = densitySample(rnd(), d);
        const sv = s ? (Math.atan2(t - s.t0, s.h) - s.thetaA) / (s.thetaB - s.thetaA) : t / L;
        counts[Math.min(7, Math.floor(sv * 8))]!++;
      }
      for (let j = 0; j < 8; j++) expect(Math.abs(counts[j]! / S - d.p[j]!)).toBeLessThan(0.004);
    }
    const flat = densityProposal(() => 0, 8, seg, L); // zero extinction everywhere: equal masses = equiangular
    for (const t of [0.1, 1.0, 2.5]) expect(densityPdf(t, flat)).toBeCloseTo(equiangularPdf(t, seg), 6);
    expect(densityMixSample(0.3, mu, L, flat).pdf).toBeGreaterThan(0);
  });
  it('emits the grid helper only with grid = true', () => {
    for (const march of [1, 4]) {
      expect(ptEquiangularWgsl(march)).not.toContain('ptVolGridSsTr');
      expect(ptEquiangularWgsl(march, true)).toContain('fn ptVolGridSsTr');
    }
  });
});
