import { describe, expect, it } from 'vitest';
import { PTWF_AUTO_KERNEL_LIMIT, ptwfAutoLayers, ptwfAutoLayersForFilm, ptwfAutoPolicy } from './auto-policy.ts';

describe('wavefront auto policy (P3.9)', () => {
  it('short paths: megakernel whatever the film', () => {
    expect(ptwfAutoPolicy({ width: 256, height: 256, maxDepth: 1, subgroups: true })).toMatchObject({ scheduler: 'megakernel', refill: false });
    expect(ptwfAutoPolicy({ width: 1920, height: 1080, maxDepth: 2, subgroups: true }).scheduler).toBe('megakernel');
  });

  it('big film: plain wavefront; mid film: inline refill, one layer; small film: layers up to 1-2 M slots', () => {
    expect(ptwfAutoPolicy({ width: 1280, height: 720, maxDepth: 8, subgroups: true })).toMatchObject({ scheduler: 'wavefront', refill: false, layers: 1, appends: 'subgroup', sort: 'none' });
    expect(ptwfAutoPolicy({ width: 512, height: 512, maxDepth: 32, subgroups: false })).toMatchObject({ scheduler: 'wavefront', refill: 'inline', layers: 1, appends: 'atomic' });
    const small = ptwfAutoPolicy({ width: 384, height: 256, maxDepth: 16, subgroups: true });
    expect(small).toMatchObject({ refill: 'inline', layers: 16 });
    expect(384 * 256 * small.layers).toBeGreaterThan(1 << 20);
    expect(384 * 256 * small.layers).toBeLessThanOrEqual(1 << 21);
  });

  it('frames (P4.1b): no refill ever; the plain wavefront only for a big scene on a big enough film', () => {
    expect(ptwfAutoPolicy({ width: 960, height: 540, maxDepth: 2, subgroups: true, frame: true, triangles: 262_000 })).toMatchObject({ scheduler: 'wavefront', refill: false, layers: 1 });
    expect(ptwfAutoPolicy({ width: 960, height: 540, maxDepth: 2, subgroups: true, frame: true, triangles: 40 }).scheduler).toBe('megakernel');
    expect(ptwfAutoPolicy({ width: 128, height: 128, maxDepth: 2, subgroups: true, frame: true, triangles: 262_000 }).scheduler).toBe('megakernel');
    expect(ptwfAutoPolicy({ width: 960, height: 540, maxDepth: 2, subgroups: true }).scheduler).toBe('megakernel'); // not a frame: unchanged
  });

  it('kernel size (D32): a megakernel over the ~50 KB DXC class goes to the plain wavefront, a smaller one keeps the rules', () => {
    const small = { width: 960, height: 540, maxDepth: 2, subgroups: true, frame: true, triangles: 40 };
    expect(ptwfAutoPolicy({ ...small, kernelBytes: PTWF_AUTO_KERNEL_LIMIT }).scheduler).toBe('megakernel');
    expect(ptwfAutoPolicy({ ...small, kernelBytes: 52_000 })).toMatchObject({ scheduler: 'wavefront', refill: false, layers: 1, appends: 'subgroup', sort: 'none' });
    expect(ptwfAutoPolicy({ ...small, kernelBytes: 52_000 }).reason).toMatch(/DXC/);
    expect(ptwfAutoPolicy({ width: 256, height: 256, maxDepth: 1, subgroups: false, kernelBytes: 53_000 })).toMatchObject({ scheduler: 'wavefront', appends: 'atomic' });
    // a rule that already picked the wavefront (and its refill) is untouched
    expect(ptwfAutoPolicy({ width: 512, height: 512, maxDepth: 32, subgroups: true, kernelBytes: 53_000 })).toMatchObject({ scheduler: 'wavefront', refill: 'inline' });
  });

  it('layers: monotone in the film, 1..32', () => {
    let last = 33;
    for (const pixels of [1000, 10_000, 50_000, 98_304, 150_000, 262_144, 1_000_000]) {
      const l = ptwfAutoLayers(pixels);
      expect(l).toBeGreaterThanOrEqual(1);
      expect(l).toBeLessThanOrEqual(32);
      expect(l).toBeLessThanOrEqual(last);
      last = l;
    }
    expect(() => ptwfAutoPolicy({ width: 0, height: 4, maxDepth: 4, subgroups: true })).toThrow(RangeError);
  });

  describe("layers 'auto' from the film and the device (P3.5)", () => {
    const state = { medium: false, textures: false };
    const GiB = 2 ** 30;
    const MiB = 2 ** 20;
    const base = { refill: true, state, maxStorageBufferBindingSize: 2 * GiB, maxBufferSize: 4 * GiB };

    it('is the policy rule while memory is plentiful (same as ptwfAutoLayers)', () => {
      const c = ptwfAutoLayersForFilm({ ...base, width: 384, height: 256 });
      expect(c.layers).toBe(ptwfAutoLayers(384 * 256));
      expect(c).toMatchObject({ limitedBy: 'useful', bytesPerPath: 64 });
    });

    it('is 1 without refill, whatever the film', () => {
      expect(ptwfAutoLayersForFilm({ ...base, refill: false, width: 64, height: 64 })).toMatchObject({ layers: 1, limitedBy: 'no-refill' });
    });

    it('is memory-limited on a tight device: the largest power of two whose biggest buffer fits', () => {
      // 64 B per path, 256 x 256 pixels: 4 MiB per layer. A 16 MiB binding holds 4 layers, 20 MiB still 4 (powers of two), 3 MiB none.
      const px = 256 * 256;
      expect(ptwfAutoLayersForFilm({ refill: true, state, width: 256, height: 256, maxStorageBufferBindingSize: 16 * MiB })).toMatchObject({ layers: 4, limitedBy: 'memory', fitLayers: 4 });
      expect(ptwfAutoLayersForFilm({ refill: true, state, width: 256, height: 256, maxStorageBufferBindingSize: 20 * MiB }).layers).toBe(4);
      expect(ptwfAutoLayersForFilm({ refill: true, state, width: 256, height: 256, maxStorageBufferBindingSize: 3 * MiB })).toMatchObject({ layers: 1, limitedBy: 'film' });
      // never over the buffer limit, never over what is useful
      for (const limit of [MiB, 16 * MiB, 128 * MiB, 2 * GiB]) {
        const c = ptwfAutoLayersForFilm({ refill: true, state, width: 256, height: 256, maxStorageBufferBindingSize: limit });
        if (c.limitedBy !== 'film') expect(px * c.layers * c.bytesPerPath).toBeLessThanOrEqual(limit);
        expect(c.layers).toBeLessThanOrEqual(ptwfAutoLayers(px));
      }
    });

    it('maxBufferSize bounds it too', () => {
      expect(ptwfAutoLayersForFilm({ refill: true, state, width: 256, height: 256, maxStorageBufferBindingSize: GiB, maxBufferSize: 8 * MiB }).layers).toBe(2);
    });

    it('counts the biggest per-path buffer: medium / cone state (80 B), volumes shadow rays (64 B), AOV accumulators', () => {
      expect(ptwfAutoLayersForFilm({ ...base, state: { medium: true, textures: false }, width: 100, height: 100 }).bytesPerPath).toBe(80);
      expect(ptwfAutoLayersForFilm({ ...base, shadowVec4: 4, width: 100, height: 100 }).bytesPerPath).toBe(64);
      expect(ptwfAutoLayersForFilm({ ...base, accumVec4PerPath: 7, width: 100, height: 100 }).bytesPerPath).toBe(112);
    });

    it('a 4K film does not fit one layer in a 128 MiB binding: answers 1 (limitedBy film; setFilm reports the RangeError)', () => {
      expect(ptwfAutoLayersForFilm({ refill: true, state, width: 3840, height: 2160, maxStorageBufferBindingSize: 128 * MiB })).toMatchObject({ layers: 1, limitedBy: 'film', fitLayers: 0 });
    });

    it('a mid or big film that fits keeps one layer, as the policy does (Cornell 512x512: P3.9), and a bad film throws', () => {
      expect(ptwfAutoLayersForFilm({ ...base, width: 512, height: 512 })).toMatchObject({ layers: 1, limitedBy: 'useful' });
      expect(ptwfAutoLayersForFilm({ ...base, width: 511, height: 512 }).layers).toBe(ptwfAutoLayers(511 * 512)); // just under the mid-film threshold: the small-film rule (8)
      expect(ptwfAutoLayersForFilm({ ...base, width: 1920, height: 1080 })).toMatchObject({ layers: 1, limitedBy: 'useful' });
      expect(() => ptwfAutoLayersForFilm({ ...base, width: 0, height: 4 })).toThrow(RangeError);
    });
  });
});
