import { describe, expect, it } from 'vitest';
import type { Image } from '../src/adapter.ts';
import { compareImages, REL_MSE_EPS } from './metrics.ts';
import { estimateReferenceNoise, floorCorrected, referenceNoiseRow } from './ref-noise.ts';

const W = 128;
const H = 128;

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(r: () => number): number {
  return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
}

/** Smooth positive truth, values in [0.3, 2.3]. */
function truthImage(): Image {
  const data = new Float32Array(W * H * 3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      for (let c = 0; c < 3; c++) data[(y * W + x) * 3 + c] = 0.3 + 2 * ((x / W + y / H + c / 3) % 1);
    }
  }
  return { width: W, height: H, channels: 3, data };
}

/** truth * (1 + sigma N(0, 1)): relative noise, so the reference's own value in the denominator biases the metric only at second order. */
function noisy(truth: Image, sigma: number, seed: number): Image {
  const r = rng(seed);
  const data = new Float32Array(truth.data.length);
  for (let i = 0; i < data.length; i++) data[i] = truth.data[i]! * (1 + sigma * gauss(r));
  return { ...truth, data };
}

/** The expectation of relMSE for relative noise sigma on a truth image (denominator ~ truth^2 + eps). */
function expectedRelMse(truth: Image, sigma: number): number {
  let s = 0;
  for (let i = 0; i < truth.data.length; i++) s += (sigma * sigma * truth.data[i]! ** 2) / (truth.data[i]! ** 2 + REL_MSE_EPS);
  return s / truth.data.length;
}

describe('estimateReferenceNoise (synthetic images, known noise)', () => {
  const truth = truthImage();

  it('equal sample counts: noise is half the pair relMSE and matches the known noise of the reference', () => {
    const sigma = 0.05;
    const a = noisy(truth, sigma, 1);
    const b = noisy(truth, sigma, 2);
    const e = estimateReferenceNoise(a, b);
    expect(e.share).toBe(0.5);
    expect(e.noise).toBeCloseTo(e.pairRelMse / 2, 12);
    // exact per-realisation target: relMSE(truth -> reference a) is a's noise with a's own denominator
    const exact = compareImages(truth, a).relMse;
    expect(Math.abs(e.noise - exact)).toBeLessThan(4 * e.se + 0.03 * exact);
    expect(e.noise).toBeGreaterThan(0.93 * expectedRelMse(truth, sigma));
    expect(e.noise).toBeLessThan(1.07 * expectedRelMse(truth, sigma));
    expect(e.se).toBeGreaterThan(0);
    expect(e.se).toBeLessThan(0.05 * e.noise);
  });

  it('unequal sample counts: the noisier reference takes the larger share', () => {
    // a has 1 spp-equivalent (variance 4 s), b has 4 spp-equivalents (variance s)
    const s2 = 0.03 ** 2;
    const a = noisy(truth, Math.sqrt(4 * s2), 3);
    const b = noisy(truth, Math.sqrt(s2), 4);
    const eA = estimateReferenceNoise(a, b, { sppA: 1, sppB: 4 });
    const eB = estimateReferenceNoise(b, a, { sppA: 4, sppB: 1 });
    expect(eA.share).toBeCloseTo(0.8, 12);
    expect(eB.share).toBeCloseTo(0.2, 12);
    expect(eA.noise).toBeGreaterThan(0.9 * expectedRelMse(truth, Math.sqrt(4 * s2)));
    expect(eA.noise).toBeLessThan(1.1 * expectedRelMse(truth, Math.sqrt(4 * s2)));
    expect(eB.noise).toBeGreaterThan(0.9 * expectedRelMse(truth, Math.sqrt(s2)));
    expect(eB.noise).toBeLessThan(1.1 * expectedRelMse(truth, Math.sqrt(s2)));
    // the two shares add up to the pair value (the denominators differ, so only roughly)
    expect(eA.noise + eB.noise).toBeGreaterThan(0.5 * eA.pairRelMse);
  });

  it('floor-corrected relMSE recovers the test image own error; the raw one overstates it', () => {
    const sigmaRef = 0.06;
    const sigmaTest = 0.04;
    const a = noisy(truth, sigmaRef, 5);
    const b = noisy(truth, sigmaRef, 6);
    const test = noisy(truth, sigmaTest, 7);
    const raw = compareImages(test, a).relMse;
    const est = estimateReferenceNoise(a, b);
    const c = floorCorrected(raw, est);
    const own = expectedRelMse(truth, sigmaTest);
    expect(c.raw).toBe(raw);
    expect(raw).toBeGreaterThan(1.8 * own); // reference noise (2.25x the test's) inflates the raw number
    expect(Math.abs(c.corrected - own) / own).toBeLessThan(0.1);
    expect(c.belowFloor).toBe(false);
  });

  it('a test image as noisy as the reference is below the floor, and the corrected value is never negative', () => {
    const sigma = 0.05;
    const a = noisy(truth, sigma, 8);
    const b = noisy(truth, sigma, 9);
    const perfect = truth; // no error at all: raw = noise of a
    const c = floorCorrected(compareImages(perfect, a).relMse, estimateReferenceNoise(a, b));
    expect(c.corrected).toBeLessThan(0.05 * c.raw);
    expect(c.belowFloor).toBe(true);
    expect(floorCorrected(0.5 * c.noise, { noise: c.noise, se: 0 }).corrected).toBe(0);
  });

  it('two references with different noise levels: each estimate follows its own reference', () => {
    const a = noisy(truth, 0.1, 10);
    const b = noisy(truth, 0.03, 11);
    // equal sample counts assumed although the variances differ: the estimate is the pair half, between the two true noises
    const e = estimateReferenceNoise(a, b);
    expect(e.noise).toBeGreaterThan(expectedRelMse(truth, 0.03));
    expect(e.noise).toBeLessThan(expectedRelMse(truth, 0.1));
  });

  it('skips non-finite pixels and rejects mismatched sizes', () => {
    const a = noisy(truth, 0.05, 12);
    const b = noisy(truth, 0.05, 13);
    const clean = estimateReferenceNoise(a, b);
    const bad = { ...b, data: Float32Array.from(b.data) };
    bad.data[5] = NaN;
    bad.data[3 * 77] = Infinity;
    const e = estimateReferenceNoise(a, bad);
    expect(e.pixels).toBe(W * H - 2);
    expect(Number.isFinite(e.noise)).toBe(true);
    expect(Math.abs(e.noise - clean.noise) / clean.noise).toBeLessThan(0.01);
    expect(() => estimateReferenceNoise(a, { ...b, width: W - 1 })).toThrow(/size mismatch/);
    expect(() => estimateReferenceNoise(a, b, { sppA: 0 })).toThrow(/spp/);
  });

  it('the noise row of a metric table: linear metrics get pair x share and a corrected value, non-linear ones the pair value', () => {
    const truth = truthImage();
    const sigmaRef = 0.06;
    const a = noisy(truth, sigmaRef, 20); // reference R
    const b = noisy(truth, sigmaRef, 21); // second reference R2
    const test = noisy(truth, 0.04, 22);
    const t = compareImages(test, a);
    const pair = compareImages(b, a);
    const row = referenceNoiseRow(t, { ...pair, flip: 0.07 });
    const est = estimateReferenceNoise(a, b);
    expect(row.relMse.kind).toBe('share');
    expect(row.relMse.value).toBeCloseTo(est.noise, 12); // same estimator as the baseline report
    expect(row.relMse.corrected).toBeCloseTo(Math.max(t.relMse - est.noise, 0), 12);
    expect(row.mse.value).toBeCloseTo(pair.mse / 2, 12);
    // the corrected relMSE is the test image's own error: sigma 0.04 -> about expectedRelMse(truth, 0.04)
    expect(row.relMse.corrected! / expectedRelMse(truth, 0.04)).toBeGreaterThan(0.9);
    expect(row.relMse.corrected! / expectedRelMse(truth, 0.04)).toBeLessThan(1.1);
    expect(row.smape).toEqual({ value: pair.smape, kind: 'pair' });
    expect(row.flip).toEqual({ value: 0.07, kind: 'pair' });
    expect(row.flipHdr.kind).toBe('none');
    expect(row.psnr.kind).toBe('none');
    // unequal sample counts: R has 4x the samples of R2 -> R's share of the pair is 1/5
    expect(referenceNoiseRow(t, pair, 1 / 5).relMse.value).toBeCloseTo(pair.relMse / 5, 12);
  });
});
