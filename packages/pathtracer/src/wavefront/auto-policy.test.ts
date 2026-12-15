import { describe, expect, it } from 'vitest';
import { PTWF_AUTO_KERNEL_LIMIT, ptwfAutoLayers, ptwfCompileHeavy, ptwfAutoLayersForFilm, ptwfAutoPolicy, ptwfStorageBuffers } from './auto-policy.ts';
import type { PtMaterialFeatures } from '../bsdf/adapter.ts';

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
    expect(ptwfAutoPolicy({ width: 960, height: 540, maxDepth: 2, subgroups: true, frame: true, frameMedia: true, triangles: 262_000 }).scheduler).toBe('megakernel'); // V830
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

  it('compile-heavy materials (D26): fuzz / thin film / coated metals / stochastic layering go to the plain wavefront whatever the size', () => {
    const small = { width: 960, height: 540, maxDepth: 2, subgroups: true, frame: true, triangles: 40 };
    const base: PtMaterialFeatures = { mix: true, thin: true, layered: true, medium: true };
    const fuzzOnly: PtMaterialFeatures = { mix: false, thin: false, layered: false, medium: false, fuzz: true };
    expect(ptwfCompileHeavy(undefined)).toEqual([]);
    expect(ptwfCompileHeavy({ features: base, layered: { layering: 'albedo' } })).toEqual([]);
    const aniso: PtMaterialFeatures = { ...base, aniso: true };
    expect(ptwfCompileHeavy({ features: aniso, layered: { layering: 'albedo' } })).toEqual([]);
    expect(ptwfCompileHeavy({ features: { ...base, fuzz: true, thinFilm: true, coatedMetal: true }, layered: { layering: 'stochastic' } })).toEqual(['fuzz', 'thin film', 'coated metals', 'stochastic layering']);
    expect(ptwfCompileHeavy({ features: { ...base, layered: false }, layered: { layering: 'stochastic' } })).toEqual([]); // no layered material: no walk compiled
    expect(ptwfAutoPolicy({ ...small, materials: { features: base, layered: { layering: 'albedo' } } }).scheduler).toBe('megakernel');
    const fuzz = ptwfAutoPolicy({ ...small, kernelBytes: 44_000, materials: { features: fuzzOnly } });
    expect(fuzz).toMatchObject({ scheduler: 'wavefront', refill: false, layers: 1, appends: 'subgroup', sort: 'none' });
    expect(fuzz.reason).toMatch(/fuzz.*D26/);
    // a rule that already picked the wavefront is untouched
    expect(ptwfAutoPolicy({ width: 512, height: 512, maxDepth: 32, subgroups: true, materials: { features: { ...base, fuzz: true } } })).toMatchObject({ scheduler: 'wavefront', refill: 'inline' });
  });

  it('media (P5.v12): megakernel unless the kernel is over the size class; then inline refill, plain for a frame or 2 vertices', () => {
    const m = { maxDepth: 16, subgroups: true, media: true };
    // never for speed alone: every film size stays on the megakernel when the size is under the limit or unknown
    for (const [width, height] of [[256, 256], [512, 512], [1280, 720]] as const) {
      expect(ptwfAutoPolicy({ width, height, ...m }).scheduler).toBe('megakernel');
      expect(ptwfAutoPolicy({ width, height, ...m, kernelBytes: PTWF_AUTO_KERNEL_LIMIT }).scheduler).toBe('megakernel');
    }
    expect(ptwfAutoPolicy({ width: 512, height: 512, ...m, kernelBytes: PTWF_AUTO_KERNEL_LIMIT + 1 })).toMatchObject({ scheduler: 'wavefront', refill: 'inline', layers: 1, appends: 'subgroup', sort: 'none' });
    expect(ptwfAutoPolicy({ width: 1280, height: 720, ...m, kernelBytes: 52_000 })).toMatchObject({ scheduler: 'wavefront', refill: 'inline', layers: 1 }); // a big film too: media paths are long
    const small = ptwfAutoPolicy({ width: 384, height: 256, ...m, kernelBytes: 52_000 });
    expect(small).toMatchObject({ scheduler: 'wavefront', refill: 'inline', layers: 16 });
    expect(small.reason).toMatch(/media.*DXC/);
    expect(ptwfAutoPolicy({ width: 512, height: 512, ...m, frame: true, kernelBytes: 52_000 })).toMatchObject({ scheduler: 'wavefront', refill: false, layers: 1 });
    // V830 wins over the size rule: a frame with frameMedia has no wavefront form, so it stays a megakernel even over the class
    expect(ptwfAutoPolicy({ width: 512, height: 512, ...m, frame: true, frameMedia: true, kernelBytes: 52_000 })).toMatchObject({ scheduler: 'megakernel' });
    expect(ptwfAutoPolicy({ width: 512, height: 512, ...m, maxDepth: 2, kernelBytes: 52_000 })).toMatchObject({ scheduler: 'wavefront', refill: false });
    expect(ptwfAutoPolicy({ width: 512, height: 512, ...m, subgroups: false, kernelBytes: 52_000 }).appends).toBe('atomic');
    // compile-heavy materials (D26) count as over the class
    const heavy = { features: { mix: false, thin: false, layered: false, medium: false, fuzz: true } as PtMaterialFeatures };
    expect(ptwfAutoPolicy({ width: 512, height: 512, ...m, kernelBytes: 44_000, materials: heavy })).toMatchObject({ scheduler: 'wavefront', refill: 'inline' });
    // without media the old rules are untouched (a media flag false is the same as absent)
    expect(ptwfAutoPolicy({ width: 1280, height: 720, maxDepth: 16, subgroups: true, media: false })).toMatchObject({ scheduler: 'wavefront', refill: false });
  });

  it('media (P5.v12): the device-limit rules still apply (four shadow vec4s, volume state)', () => {
    const base = { width: 4096, height: 4096, maxDepth: 16, subgroups: true, media: true, kernelBytes: 52_000 };
    const pick = ptwfAutoPolicy({ ...base, limits: { maxStorageBufferBindingSize: 128 << 20 } });
    expect(pick).toMatchObject({ scheduler: 'wavefront', refill: false, tiles: true }); // 16.7 M paths do not fit one binding: slabs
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

  describe('device limits (V650, closes the V451 gap)', () => {
    const MiB = 2 ** 20;
    const lim = { maxStorageBufferBindingSize: 128 * MiB, maxBufferSize: 256 * MiB, maxStorageBuffersPerShaderStage: 10 };

    it('without `limits` the answer is the old one (every input field is optional)', () => {
      const a = ptwfAutoPolicy({ width: 384, height: 256, maxDepth: 16, subgroups: true });
      const b = ptwfAutoPolicy({ width: 384, height: 256, maxDepth: 16, subgroups: true, state: { medium: true, textures: true }, storage: { counters: true } });
      expect(b).toEqual(a);
      expect(a).not.toHaveProperty('tiles');
    });

    it('a device that fits the choice leaves it alone', () => {
      const base = { width: 384, height: 256, maxDepth: 16, subgroups: true };
      expect(ptwfAutoPolicy({ ...base, limits: lim })).toEqual(ptwfAutoPolicy(base));
    });

    it('layers are capped to what the biggest per-path buffer fits (64 B x pixels x layers in a small binding)', () => {
      const base = { width: 384, height: 256, maxDepth: 16, subgroups: true };
      expect(ptwfAutoPolicy(base).layers).toBe(16);
      // 98304 px x 64 B = 6 MiB per layer: a 24 MiB binding fits 4 layers
      const capped = ptwfAutoPolicy({ ...base, limits: { maxStorageBufferBindingSize: 24 * MiB } });
      expect(capped).toMatchObject({ scheduler: 'wavefront', refill: 'inline', layers: 4 });
      expect(capped.reason).toMatch(/capped to 4/);
      // a medium / texture state (80 B) and aovs in the accumulator (48 B) change the bytes per path
      expect(ptwfAutoPolicy({ ...base, limits: { maxStorageBufferBindingSize: 24 * MiB }, state: { medium: true, textures: false } }).layers).toBe(2);
      expect(ptwfAutoPolicy({ ...base, limits: { maxStorageBufferBindingSize: 24 * MiB }, accumVec4PerPath: 5 }).layers).toBe(2);
    });

    it('a film whose path state does not fit one binding goes to slab mode (4K: 8.3 M x 64 B in 128 MiB)', () => {
      const c = ptwfAutoPolicy({ width: 3840, height: 2160, maxDepth: 8, subgroups: true, limits: lim });
      expect(c).toMatchObject({ scheduler: 'wavefront', refill: false, layers: 1, tiles: true });
      expect(c.reason).toMatch(/slab/);
      // inline refill is not slab-capable: a mid film that does not fit gets the plain scheduler too
      expect(ptwfAutoPolicy({ width: 1024, height: 512, maxDepth: 8, subgroups: true, limits: { maxStorageBufferBindingSize: 16 * MiB } })).toMatchObject({ refill: false, tiles: true });
      // the same film on a big binding: no tiles
      expect(ptwfAutoPolicy({ width: 3840, height: 2160, maxDepth: 8, subgroups: true, limits: { maxStorageBufferBindingSize: 1024 * MiB, maxBufferSize: 2048 * MiB } })).not.toHaveProperty('tiles');
    });

    it('maxBufferSize counts as well, and a frame cannot be slabbed (megakernel)', () => {
      expect(ptwfAutoPolicy({ width: 3840, height: 2160, maxDepth: 8, subgroups: true, limits: { maxStorageBufferBindingSize: 1024 * MiB, maxBufferSize: 256 * MiB } })).toMatchObject({ tiles: true });
      const f = ptwfAutoPolicy({ width: 3840, height: 2160, maxDepth: 2, subgroups: true, frame: true, triangles: 262_000, limits: lim });
      expect(f.scheduler).toBe('megakernel');
      expect(f.reason).toMatch(/cannot be slabbed/);
    });

    it('the storage-buffer count: the packed scene copy saves one, and a kernel that still does not fit stays a megakernel', () => {
      // shade binds 6 + scene + counters + hook buffers; intersect 7 (+ scene with cutouts, + counters)
      expect(ptwfStorageBuffers({ scenePacking: 'split' })).toBe(8);
      expect(ptwfStorageBuffers({ scenePacking: 'packed' })).toBe(7);
      expect(ptwfStorageBuffers({ scenePacking: 'split', alphaMask: true })).toBe(9);
      expect(ptwfStorageBuffers({ scenePacking: 'packed', alphaMask: true })).toBe(8);
      expect(ptwfStorageBuffers({ scenePacking: 'split', counters: true, alphaMask: true })).toBe(10);
      expect(ptwfStorageBuffers({ scenePacking: 'packed', hookBuffers: 2 })).toBe(9);
      const base = { width: 1280, height: 720, maxDepth: 8, subgroups: true };
      // 8 per stage (the WebGPU default): the split kernel (8) fits exactly, split + cutouts (9) is packed
      const l8 = { ...lim, maxStorageBuffersPerShaderStage: 8 };
      expect(ptwfAutoPolicy({ ...base, limits: l8, storage: { scenePacking: 'split' } })).not.toHaveProperty('scenePacking');
      const p = ptwfAutoPolicy({ ...base, limits: l8, storage: { scenePacking: 'split', alphaMask: true } });
      expect(p).toMatchObject({ scheduler: 'wavefront', scenePacking: 'packed' });
      // packed + cutouts + counters + a hook buffer = 9 > 8: megakernel
      const m = ptwfAutoPolicy({ ...base, limits: l8, storage: { scenePacking: 'packed', alphaMask: true, counters: true, hookBuffers: 1 } });
      expect(m.scheduler).toBe('megakernel');
      expect(m.reason).toMatch(/storage buffers/);
    });

    it('limits never touch a megakernel answer', () => {
      expect(ptwfAutoPolicy({ width: 256, height: 256, maxDepth: 1, subgroups: true, limits: { maxStorageBufferBindingSize: 1 * MiB } }).scheduler).toBe('megakernel');
    });
  });
});
