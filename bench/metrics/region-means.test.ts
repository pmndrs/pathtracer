import { describe, expect, it } from 'vitest';
import type { Image } from '../src/adapter.ts';
import { compareRegionMeans, normalQuantileUpper, regionMeans } from './region-means.ts';

// Deterministic gaussian noise (mulberry32 + Box-Muller).
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number): number => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

type Shift = { x0: number; y0: number; x1: number; y1: number; k: number };

/** A render stand-in: signal + independent noise per pixel; `shift` multiplies the signal inside one rectangle. */
function fakeRender(seed: number, shift?: Shift): Image {
  const w = 64;
  const h = 64;
  const r = rng(seed);
  const data = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 1 + 0.5 * Math.sin(x / 9) * Math.cos(y / 7);
      if (shift && x >= shift.x0 && x < shift.x1 && y >= shift.y0 && y < shift.y1) v *= shift.k;
      v += 0.2 * gauss(r);
      const o = (y * w + x) * 4;
      data[o] = data[o + 1] = data[o + 2] = v;
      data[o + 3] = 1;
    }
  }
  return { width: w, height: h, channels: 4, data };
}
const side = (seeds: number[], shift?: Shift) => seeds.map((s) => regionMeans(fakeRender(s, shift), 8, 8).means);

describe('regionMeans', () => {
  it('averages luminance per cell and counts non-finite pixels', () => {
    const img: Image = { width: 4, height: 2, channels: 4, data: new Float32Array(32) };
    for (let i = 0; i < 8; i++) {
      const v = i < 4 ? 1 : 3;
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
    }
    img.data[0] = NaN;
    const r = regionMeans(img, 2, 2);
    expect(r.nonFinite).toBe(1);
    expect(r.means[3]).toBeCloseTo(3, 5);
    expect(r.means[2]).toBeCloseTo(3, 5);
    expect(r.means[1]).toBeCloseTo(1, 5);
  });
});

describe('normalQuantileUpper', () => {
  it('matches known quantiles', () => {
    expect(normalQuantileUpper(0.025)).toBeCloseTo(1.96, 2);
    expect(normalQuantileUpper(1e-4)).toBeCloseTo(3.719, 2);
  });
});

describe('compareRegionMeans', () => {
  const seedsA = [1, 2, 3, 4, 5, 6, 7, 8].map((s) => s * 7919);
  const seedsB = [1, 2, 3, 4, 5, 6, 7, 8].map((s) => s * 104729 + 3);
  it('passes two samples of the same distribution, with mean z^2 near its expectation', () => {
    const c = compareRegionMeans(side(seedsA), side(seedsB), 8, 8);
    expect(c.ok).toBe(true);
    expect(c.failing).toBe(0);
    expect(c.chi2PerDof).toBeGreaterThan(0.6);
    expect(c.chi2PerDof).toBeLessThan(1.8);
    expect(c.expectedChi2PerDof).toBeCloseTo(14 / 12, 6);
  });
  it('flags a shifted region that the whole-image mean would hide', () => {
    const rect = { x0: 16, y0: 16, x1: 24, y1: 24 };
    const small = compareRegionMeans(side(seedsA), side(seedsB, { ...rect, k: 1.08 }), 8, 8);
    // Region noise is ~0.009 per side over 8 seeds: 8% of a ~1.0 region is a few standard errors in its own cell, invisible globally.
    expect(small.rows[2 * 8 + 2]!.z).toBeGreaterThan(2);
    expect(Math.abs(small.global.z)).toBeLessThan(4);
    const big = compareRegionMeans(side(seedsA), side(seedsB, { ...rect, k: 1.2 }), 8, 8);
    expect(big.worst!.gx).toBe(2);
    expect(big.worst!.gy).toBe(2);
    expect(big.ok).toBe(false);
    expect(big.failing).toBeGreaterThanOrEqual(1);
  });
  it('treats identical deterministic sides as a pass and an offset with no spread as infinite z', () => {
    const same = [new Float64Array([1, 2]), new Float64Array([1, 2])];
    expect(compareRegionMeans(same, same, 2, 1).ok).toBe(true);
    const off = [new Float64Array([1.1, 2]), new Float64Array([1.1, 2])];
    const c = compareRegionMeans(same, off, 2, 1);
    expect(c.rows[0]!.z).toBe(Infinity);
    expect(c.ok).toBe(false);
  });
  it('needs two seeds per side', () => {
    expect(() => compareRegionMeans([new Float64Array(4)], [new Float64Array(4), new Float64Array(4)], 2, 2)).toThrow(/2 seeds/);
  });
});
