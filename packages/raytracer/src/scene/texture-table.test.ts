/**
 * P1.4c2: the resource-table texture binding (`TextureOptions.binding: 'table'`). Text and layout checks only; the GPU check is
 * `node bench/runner/run.ts --page bindless-check` (SwiftShader on a Mac, Chrome on Windows / Linux).
 */
import { describe, expect, it } from 'vitest';
import { buildCaps } from '../caps/index.ts';
import { rtModuleWgsl } from '../trace/index.ts';
import { rtSceneCopyLayoutEntries, rtTextureStorage, rtUsesResourceTable } from './gpu.ts';
import { rtTextureTableEnable, rtTexturesWgsl } from './scene-wgsl.ts';
import { buildSceneTextures, downsampleBytes, downsampleBytesArea, mipChainHasOddStep, nativeTextureSize, packTextureSlot, sampleSceneTexture, textureLayoutOf, textureTableSize, unpackTextureSlot, type TextureInput } from './texture.ts';

const tex = (w: number, h: number, wrap: TextureInput['wrap'] = 'repeat', colorSpace: TextureInput['colorSpace'] = 'linear'): TextureInput => ({ width: w, height: h, data: new Uint8Array(w * h * 4).fill(128), colorSpace, wrap });

/** Ten distinct (size, colour space, wrap) groups: more than the 8 arrays the `arrays` binding allows. */
const tenGroups = (): TextureInput[] => [
  tex(4, 4), tex(8, 8), tex(16, 16), tex(32, 32), tex(64, 64),
  tex(4, 4, 'clamp'), tex(8, 8, 'clamp'), tex(16, 16, 'mirror'), tex(4, 4, 'repeat', 'srgb'), tex(8, 8, 'repeat', 'srgb'),
];

const noTable = buildCaps({ features: new Set(['subgroups']), limits: {} }, new Set());
const prefixed = buildCaps({ features: new Set(['subgroups', 'chromium-experimental-sampling-resource-table']), limits: {} }, new Set());
const unprefixed = buildCaps({ features: new Set(['sampling-resource-table']), limits: {} }, new Set());
const surface = { normals: true, uvs: true, positions: true } as const;

describe('texture binding: table', () => {
  it('never merges buckets (arrays merges ten groups down to eight)', () => {
    const arrays = buildSceneTextures(tenGroups(), { mips: 'cpu' });
    const table = buildSceneTextures(tenGroups(), { mips: 'cpu', binding: 'table' });
    expect(arrays.buckets.length).toBe(8);
    expect(table.buckets.length).toBe(10);
    // Merging pads textures up: the table stores fewer bytes.
    expect(table.byteLength).toBeLessThan(arrays.byteLength);
    expect(table.binding).toBe('table');
    expect('binding' in arrays).toBe(false);
  });

  it('gives the same buckets and slots as arrays when arrays did not merge', () => {
    const inputs = tenGroups().slice(0, 6);
    const a = buildSceneTextures(inputs, { mips: 'cpu' });
    const t = buildSceneTextures(inputs, { mips: 'cpu', binding: 'table' });
    expect(t.slots).toEqual(a.slots);
    expect(t.buckets.map((b) => [b.width, b.height, b.colorSpace, b.wrap, b.layers])).toEqual(a.buckets.map((b) => [b.width, b.height, b.colorSpace, b.wrap, b.layers]));
    t.buckets.forEach((b, i) => b.mips.forEach((m, l) => expect(Buffer.from(m).equals(Buffer.from(a.buckets[i]!.mips[l]!))).toBe(true)));
  });

  it('carries the binding in the layout only when it is a table (arrays layouts keep their shape)', () => {
    const t = textureLayoutOf(buildSceneTextures(tenGroups(), { binding: 'table' }));
    const a = textureLayoutOf(buildSceneTextures(tenGroups()));
    expect(t.binding).toBe('table');
    expect(Object.keys(a)).toEqual(['buckets']);
    expect(textureTableSize(t)).toBe(20);
    expect(rtUsesResourceTable(t)).toBe(true);
    expect(rtUsesResourceTable(a)).toBe(false);
    expect(rtUsesResourceTable(null)).toBe(false);
  });

  it('declares no texture bindings and looks up by bucket through getResource', () => {
    const layout = textureLayoutOf(buildSceneTextures(tenGroups(), { binding: 'table' }));
    const code = rtTexturesWgsl({ group: 1, firstBinding: 0, layout, packing: 'split' });
    expect(code).not.toMatch(/@binding/);
    expect(code).not.toMatch(/switch/);
    expect(code).toContain('getResource<texture_2d_array<f32>>(r.x)');
    expect(code).toContain('getResource<sampler>(10u + r.x)');
    const arrays = rtTexturesWgsl({ group: 1, firstBinding: 0, layout: textureLayoutOf(buildSceneTextures(tenGroups())), packing: 'split' });
    expect(arrays.match(/@binding/g)?.length).toBe(16);
  });

  it('adds no texture or sampler entries to the scene copy layout', () => {
    const t = textureLayoutOf(buildSceneTextures(tenGroups(), { binding: 'table' }));
    expect(rtSceneCopyLayoutEntries(0, t, 'split').length).toBe(2);
    expect(rtSceneCopyLayoutEntries(0, t, 'packed').length).toBe(1);
    expect(rtSceneCopyLayoutEntries(0, textureLayoutOf(buildSceneTextures(tenGroups())), 'split').length).toBe(2 + 16);
  });

  it('puts the enable line first, with the spelling of the feature the device has', () => {
    const layout = textureLayoutOf(buildSceneTextures([tex(4, 4)], { binding: 'table' }));
    const scene = { slot: { group: 1, firstBinding: 0 }, packing: 'split' as const, layout: surface, textures: layout };
    const code = rtModuleWgsl(prefixed, { scene });
    expect(code.split('\n')[0]).toBe('enable chromium_experimental_resource_table;');
    expect(code.split('\n')[1]).toBe('enable subgroups;');
    expect(rtModuleWgsl(unprefixed, { scene }).split('\n')[0]).toBe('enable resource_table;');
    expect(rtTextureTableEnable(undefined)).toBe('enable resource_table;');
    expect(() => rtModuleWgsl(noTable, { scene })).toThrow(/resource table/);
    // The same scene with arrays has no such line.
    expect(rtModuleWgsl(prefixed, { scene: { ...scene, textures: textureLayoutOf(buildSceneTextures([tex(4, 4)])) } })).not.toMatch(/resource_table/);
  });
});

/** P1.4c2c: native table sizes (`tableSizes: 'native'`): one table entry per texture at its own size. */
describe('texture binding: table, native sizes', () => {
  /** Deterministic RGBA8 noise of a given size. */
  const noise = (w: number, h: number, seed: number, wrap: TextureInput['wrap'] = 'repeat', colorSpace: TextureInput['colorSpace'] = 'linear'): TextureInput => {
    const data = new Uint8Array(w * h * 4);
    let x = seed >>> 0 || 1;
    for (let i = 0; i < data.length; i++) {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      data[i] = (x >>> 0) & 255;
    }
    return { width: w, height: h, data, colorSpace, wrap };
  };

  it('needs the table binding', () => {
    expect(() => buildSceneTextures([tex(4, 4)], { tableSizes: 'native' })).toThrow(/binding 'table'/);
  });

  it('keeps each texture at its own size, one bucket per texture, with WebGPU mip counts and sampler indices after the views', () => {
    const inputs = [noise(37, 23, 1, 'repeat'), noise(37, 23, 2, 'clamp', 'srgb'), noise(64, 64, 3, 'mirror')];
    const t = buildSceneTextures(inputs, { mips: 'cpu', binding: 'table', tableSizes: 'native' });
    expect(t.buckets.map((b) => [b.width, b.height, b.layers, b.mipLevels, b.wrap, b.colorSpace])).toEqual([
      [37, 23, 1, 6, 'repeat', 'linear'],
      [37, 23, 1, 6, 'clamp', 'srgb'],
      [64, 64, 1, 7, 'mirror', 'linear'],
    ]);
    // Level sizes follow WebGPU: max(1, floor(size >> level)).
    expect(t.buckets[0]!.mips.map((m) => m.length / 4)).toEqual([37 * 23, 18 * 11, 9 * 5, 4 * 2, 2 * 1, 1]);
    expect(t.byteLength).toBe(t.buckets.reduce((n, b) => n + b.mips.reduce((k, m) => k + m.length, 0), 0));
    // Level 0 is the file, untouched.
    expect(Buffer.from(t.buckets[0]!.mips[0]!).equals(Buffer.from(inputs[0]!.data as Uint8Array))).toBe(true);
    expect(t.slots.map((s) => [s.bucket, s.layer, s.sampler])).toEqual([[0, 0, 3], [1, 0, 4], [2, 0, 5]]);
    const layout = textureLayoutOf(t);
    expect(layout.tableSizes).toBe('native');
    expect(textureTableSize(layout)).toBe(6);
    expect(rtTextureStorage(layout)).toBe('table-native');
    expect(rtTextureStorage(textureLayoutOf(buildSceneTextures(inputs, { binding: 'table' })))).toBe('table');
    expect(rtTextureStorage(textureLayoutOf(buildSceneTextures(inputs)))).toBe('arrays');
    // Bucket layouts keep their shape (no tableSizes key).
    expect('tableSizes' in textureLayoutOf(buildSceneTextures(inputs, { binding: 'table' }))).toBe(false);
  });

  it('writes (texture index, sampler index, size, mips) in the slot record', () => {
    const t = buildSceneTextures([noise(37, 23, 1), noise(5, 3, 2)], { binding: 'table', tableSizes: 'native' });
    const words = new Uint32Array(8);
    t.slots.forEach((s, i) => packTextureSlot(s, words, i * 4));
    expect(Array.from(words)).toEqual([0, 2, 37 | (23 << 16), 6, 1, 3, 5 | (3 << 16), 3]);
    expect(unpackTextureSlot(words, 4)).toEqual({ bucket: 1, layer: 3, width: 5, height: 3, mipLevels: 3 });
  });

  it('scales a texture over maxSize down to fit, aspect kept', () => {
    expect(nativeTextureSize(37, 23, 4096)).toEqual([37, 23]);
    expect(nativeTextureSize(300, 100, 128)).toEqual([128, 43]);
    const t = buildSceneTextures([noise(300, 100, 1)], { binding: 'table', tableSizes: 'native', maxSize: 128 });
    expect([t.slots[0]!.width, t.slots[0]!.height, t.slots[0]!.sourceWidth]).toEqual([128, 43, 300]);
  });

  it('power-of-two textures store the same texels as the buckets (CPU and GPU mip chains alike)', () => {
    const inputs = [noise(64, 32, 1), noise(16, 16, 2, 'clamp', 'srgb')];
    for (const mips of ['cpu', 'gpu'] as const) {
      const n = buildSceneTextures(inputs, { mips, binding: 'table', tableSizes: 'native' });
      const b = buildSceneTextures(inputs, { mips, binding: 'table' });
      inputs.forEach((_, i) => {
        const sn = n.slots[i]!;
        const sb = b.slots[i]!;
        expect([sn.width, sn.height, sn.mipLevels]).toEqual([sb.width, sb.height, sb.mipLevels]);
        const bb = b.buckets[sb.bucket]!;
        n.buckets[sn.bucket]!.mips.forEach((m, l) => {
          const size = m.length;
          expect(Buffer.from(m).equals(Buffer.from(bb.mips[l]!.subarray(sb.layer * size, (sb.layer + 1) * size)))).toBe(true);
        });
        // And the CPU twin reads the same.
        for (const [u, v, lod] of [[0.13, 0.77, 0], [0.99, 0.01, 0], [0.5, 0.5, mips === 'cpu' ? 2.3 : 0]] as const) expect(sampleSceneTexture(n, i, u, v, lod)).toEqual(sampleSceneTexture(b, i, u, v, lod));
      });
    }
  });

  it('samples a 37x23 texture bilinearly at its own size under repeat and clamp (CPU twin)', () => {
    const rep = noise(37, 23, 7, 'repeat');
    const clamp = { ...rep, wrap: 'clamp' as const };
    const t = buildSceneTextures([rep, clamp], { mips: 'cpu', binding: 'table', tableSizes: 'native' });
    const texel = (x: number, y: number, c: number) => (rep.data[(y * 37 + x) * 4 + c] as number) / 255;
    // Texel centres read the texel exactly.
    for (const [x, y] of [[0, 0], [36, 22], [17, 11], [3, 20]] as const) {
      const u = (x + 0.5) / 37;
      const v = (y + 0.5) / 23;
      for (const slot of [0, 1]) {
        const s = sampleSceneTexture(t, slot, u, v, 0);
        for (let c = 0; c < 4; c++) expect(s[c]).toBeCloseTo(texel(x, y, c), 6);
      }
    }
    // Half-way between two texels: their mean; at the left edge repeat blends with the last column, clamp keeps the first.
    const mid = sampleSceneTexture(t, 0, 5 / 37, 3.5 / 23, 0);
    for (let c = 0; c < 4; c++) expect(mid[c]).toBeCloseTo(0.5 * (texel(4, 3, c) + texel(5, 3, c)), 6);
    const edgeR = sampleSceneTexture(t, 0, 0, 3.5 / 23, 0);
    const edgeC = sampleSceneTexture(t, 1, 0, 3.5 / 23, 0);
    for (let c = 0; c < 4; c++) {
      expect(edgeR[c]).toBeCloseTo(0.5 * (texel(36, 3, c) + texel(0, 3, c)), 6);
      expect(edgeC[c]).toBeCloseTo(texel(0, 3, c), 6);
    }
    // Repeat wraps by the texture's own period (37 texels), not a bucket's.
    const far = sampleSceneTexture(t, 0, 0.3 + 2, 0.6 - 1, 0);
    sampleSceneTexture(t, 0, 0.3, 0.6, 0).forEach((x, c) => expect(far[c]).toBeCloseTo(x, 9));
  });

  it('reduces odd sizes with area weights (the mean is kept), even sizes as before', () => {
    // A 3x1 ramp -> 1x1: weights (1, 1, 1) / 3.
    expect(Array.from(downsampleBytes(new Uint8Array([0, 0, 0, 0, 30, 30, 30, 30, 90, 90, 90, 90]), 3, 1, false))).toEqual([40, 40, 40, 40]);
    // 5 -> 2: taps (0, 1, 2) weights (2, 2, 1) / 5 and (2, 3, 4) weights (1, 2, 2) / 5.
    const row = new Uint8Array([10, 20, 30, 40, 50].flatMap((v) => [v, v, v, v]));
    expect(Array.from(downsampleBytes(row, 5, 1, false))).toEqual([18, 18, 18, 18, 42, 42, 42, 42]);
    // The mean of a 37x23 data texture survives the whole chain to 1x1 (to rounding of each level).
    const n = noise(37, 23, 3);
    const t = buildSceneTextures([n], { mips: 'cpu', binding: 'table', tableSizes: 'native' });
    const last = t.buckets[0]!.mips.at(-1)!;
    for (let c = 0; c < 4; c++) {
      let sum = 0;
      for (let i = c; i < n.data.length; i += 4) sum += n.data[i] as number;
      expect(Math.abs((last[c] as number) - sum / (37 * 23))).toBeLessThan(2);
    }
    expect(Array.from(downsampleBytesArea(new Uint8Array([0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255]), 2, 2, false))).toEqual(Array.from(downsampleBytes(new Uint8Array([0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255]), 2, 2, false)).map((v) => v));
    expect(mipChainHasOddStep(64, 32)).toBe(false);
    expect(mipChainHasOddStep(37, 23)).toBe(true);
    expect(mipChainHasOddStep(12, 8)).toBe(true); // 12 -> 6 -> 3
  });

  it('looks up getResource<texture_2d> with the record\'s sampler index; the text does not depend on the texture count', () => {
    const a = textureLayoutOf(buildSceneTextures([noise(37, 23, 1)], { binding: 'table', tableSizes: 'native' }));
    const b = textureLayoutOf(buildSceneTextures([noise(37, 23, 1), noise(5, 9, 2, 'clamp', 'srgb'), noise(8, 8, 3)], { binding: 'table', tableSizes: 'native' }));
    const code = rtTexturesWgsl({ group: 1, firstBinding: 0, layout: a, packing: 'split' });
    expect(code).not.toMatch(/@binding/);
    expect(code).toContain('textureSampleLevel(getResource<texture_2d<f32>>(r.x), getResource<sampler>(r.y), uv, lod)');
    expect(code).not.toContain('texture_2d_array');
    expect(rtTexturesWgsl({ group: 1, firstBinding: 0, layout: b, packing: 'split' })).toBe(code);
    expect(rtTexturesWgsl({ group: 1, firstBinding: 0, layout: a, packing: 'split', aniso: 'grad' })).toContain('textureSampleGrad(getResource<texture_2d<f32>>(r.x), getResource<sampler>(r.y), uv, g.xy, g.zw)');
    expect(rtSceneCopyLayoutEntries(0, a, 'split').length).toBe(2);
    expect(rtUsesResourceTable(a)).toBe(true);
  });
});
