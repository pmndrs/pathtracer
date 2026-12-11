import { describe, expect, it } from 'vitest';
import type { Image } from '../src/adapter.ts';
import { compareImages } from '../metrics/metrics.ts';
import { referencePath } from './render.ts';
import { seedNoise } from './seed-noise.ts';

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

const W = 96;
const H = 96;
const truth: Image = { width: W, height: H, channels: 3, data: Float32Array.from({ length: W * H * 3 }, (_, i) => 0.5 + ((i * 7919) % 100) / 100) };

function seeded(sigma: number, seed: number): Image {
  const r = rng(seed);
  const g = (): number => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  return { ...truth, data: truth.data.map((v) => v + sigma * g()) };
}

describe('reference noise from seeds (P0.27)', () => {
  it('seed 0 keeps the old file name, seed N adds a suffix', () => {
    expect(referencePath('cornell', 'pbrt-v4-cpu', 4096, 'pfm')).toMatch(/cornell\/pbrt-v4-cpu-4096spp\.pfm$/);
    expect(referencePath('cornell', 'pbrt-v4-cpu', 4096, 'pfm', 0)).toMatch(/pbrt-v4-cpu-4096spp\.pfm$/);
    expect(referencePath('cornell', 'mitsuba3-llvm_ad_rgb', 4096, 'json', 3)).toMatch(/mitsuba3-llvm_ad_rgb-4096spp-seed3\.json$/);
  });

  it('two seeds recover the reference noise with no bias in it, and a 3-seed mean has a third of it', () => {
    const sigma = 0.05;
    const images = [1, 2, 3].map((s) => seeded(sigma, s));
    const r = seedNoise(images, 1024);
    // the true noise of one seed: relMSE of an independent noisy copy of truth against a noise-free reference is half the pair value
    const known = compareImages(seeded(sigma, 99), truth).relMse;
    expect(r.noise / known).toBeGreaterThan(0.9);
    expect(r.noise / known).toBeLessThan(1.1);
    expect(r.noiseOfMean).toBeCloseTo(r.noise / 3, 12);
    expect(r.pairRelMse).toHaveLength(2);
    expect(r.pairSpread).toBeLessThan(1.1);
  });

  it('a systematic difference between two renderers is NOT in the seed estimate (it is in the cross-renderer pair)', () => {
    const a = seeded(0.03, 11);
    const b = seeded(0.03, 12);
    const biased = { ...seeded(0.03, 13), data: seeded(0.03, 13).data.map((v) => v * 1.05) };
    const seeds = seedNoise([a, b], 1);
    const cross = seedNoise([a, biased], 1);
    expect(cross.noise).toBeGreaterThan(1.5 * seeds.noise); // the 5% bias inflates the cross estimate, not the seed one
  });

  it('needs two seeds', () => {
    expect(() => seedNoise([truth], 1)).toThrow(/two seeds/);
  });
});
