import { describe, expect, it } from 'vitest';
import { LIGHT_FLAG, LIGHT_WORD, SCENE_HEADER } from './constants.ts';
import { unpackLight, type RtTriangleLight } from './lights.ts';
import { luminance } from './material.ts';
import { buildSceneCopy, readLight, type SceneCopyInput } from './scene-copy.ts';
import { srgbToLinear } from './texture.ts';
import {
  TEXTURED_EMITTER_FLOOR,
  buildTexturedEmitterTable,
  sampleTexturedEmitter,
  texturedEmitterDensity,
  texturedEmitterGrid,
  uniformTriangleInverse,
  uniformTriangleWeights,
  rtTexturedEmitterWgsl,
} from './textured-emitter.ts';
import { rtLightSampleWgsl } from './light-sample.ts';

/** A tiny deterministic generator (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('uniform triangle warp', () => {
  it('the inverse undoes it, on both sides of the diagonal', () => {
    const r = rng(1);
    for (let k = 0; k < 2000; k++) {
      const u0 = r();
      const u1 = r();
      const [w1, w2] = uniformTriangleWeights(u0, u1);
      const [a, b] = uniformTriangleInverse(w1, w2);
      expect(a).toBeCloseTo(u0, 9);
      expect(b).toBeCloseTo(u1, 9);
      expect(w1).toBeGreaterThanOrEqual(0);
      expect(w2).toBeGreaterThanOrEqual(0);
      expect(w1 + w2).toBeLessThanOrEqual(1 + 1e-12);
    }
  });
});

describe('luminance table', () => {
  // Bright left strip of the triangle: a ramp in w1 with a dead zone.
  const value = (w1: number, w2: number) => (w1 > 0.5 ? 0 : 1 + 8 * w2);
  const table = buildTexturedEmitterTable(value, 6);
  const n = table.grid;

  it('densities have mean 1, a positive floor, and the CDFs end exactly at 1', () => {
    const d = table.words.subarray(n + n * n);
    expect(d.length).toBe(n * n);
    expect(d.reduce((a, b) => a + b, 0) / (n * n)).toBeCloseTo(1, 6);
    expect(Math.min(...d)).toBeGreaterThanOrEqual(TEXTURED_EMITTER_FLOOR - 1e-9);
    expect(table.words[n - 1]).toBe(1);
    for (let j = 0; j < n; j++) expect(table.words[n + j * n + n - 1]).toBe(1);
  });

  it('a sampled point carries the density the hit side reads there, and cells are picked in proportion to it', () => {
    const r = rng(7);
    const count = new Float64Array(n * n);
    const total = 200000;
    let mismatch = 0;
    for (let k = 0; k < total; k++) {
      const s = sampleTexturedEmitter(table, r(), r());
      if (Math.abs(texturedEmitterDensity(table, s.w1, s.w2) - s.density) > 1e-6) mismatch++;
      const [u0, u1] = uniformTriangleInverse(s.w1, s.w2);
      count[Math.min(Math.floor(u1 * n), n - 1) * n + Math.min(Math.floor(u0 * n), n - 1)]! += 1;
    }
    expect(mismatch / total).toBeLessThan(2e-4); // cell borders only (f32 rounding of the inverse)
    for (let k = 0; k < n * n; k++) expect(Math.abs(count[k]! / total - table.words[n + n * n + k]! / (n * n))).toBeLessThan(0.004);
  });

  it('the area integral of the density is 1: E_uniform[d] = 1, and E_sampled[1 / d] = 1 (the estimator of a constant is exact in the mean)', () => {
    const r = rng(11);
    let a = 0;
    let b = 0;
    const total = 100000;
    for (let k = 0; k < total; k++) {
      const [w1, w2] = uniformTriangleWeights(r(), r());
      a += texturedEmitterDensity(table, w1, w2);
      b += 1 / sampleTexturedEmitter(table, r(), r()).density;
    }
    expect(a / total).toBeCloseTo(1, 1);
    expect(b / total).toBeCloseTo(1, 1);
  });

  it('a black emitter gives the uniform table and mean 0', () => {
    const t = buildTexturedEmitterTable(() => 0, 4);
    expect(t.meanLuminance).toBe(0);
    expect(Math.min(...t.words.subarray(4 + 16))).toBe(1);
    expect(Math.max(...t.words.subarray(4 + 16))).toBe(1);
  });

  it('the grid follows the texel count within [2, max]', () => {
    expect(texturedEmitterGrid(0, 8)).toBe(2);
    expect(texturedEmitterGrid(10, 8)).toBe(4);
    expect(texturedEmitterGrid(1e6, 8)).toBe(8);
    expect(texturedEmitterGrid(1e6, 16)).toBe(16);
  });
});

describe('scene copy with textured emitters', () => {
  /** A 2 x 2 quad lamp facing down at y = 1, uv (0,0) at its first corner; texture: left half (u < 0.5) code 255, right half code 64. */
  const scene = (extra: Partial<SceneCopyInput['options']> = {}): SceneCopyInput => {
    const w = 16;
    const data = new Uint8Array(w * w * 4);
    for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) data.set(x < w / 2 ? [255, 255, 255, 255] : [64, 64, 64, 255], (y * w + x) * 4);
    return {
      meshes: [
        { positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]), indices: [0, 2, 1, 0, 3, 2], uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]) },
      ],
      instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1], material: 0 }],
      materials: [{ emissionColor: [3, 3, 3], emissionTexture: 0 }],
      textures: [{ width: w, height: w, colorSpace: 'srgb', data, label: 'lamp' }],
      options: { ...extra },
    };
  };
  const left = srgbToLinear(255);
  const right = srgbToLinear(64);
  const meanLum = (3 * (left + right)) / 2;

  it("'off' (the default) keeps V52: the textured emitter is not a light", () => {
    const copy = buildSceneCopy(scene());
    expect(copy.triangleLightCount).toBe(0);
    expect(copy.texturedEmitterCount).toBe(0);
  });

  it("'uniform': both triangles are lights with no table; power is pi * area * mean luminance", () => {
    const copy = buildSceneCopy(scene({ texturedEmitters: 'uniform' }));
    expect(copy.triangleLightCount).toBe(2);
    expect(copy.texturedEmitterCount).toBe(2);
    for (const light of copy.lights as RtTriangleLight[]) expect(light.textured).toEqual({ base: 0, grid: 0 });
    // Each triangle sees a different share of the bright half (25% and 75%); together they are the quad's mean (tap error: a few percent).
    expect(copy.totalPower / (Math.PI * 4 * meanLum)).toBeGreaterThan(0.97);
    expect(copy.totalPower / (Math.PI * 4 * meanLum)).toBeLessThan(1.03);
    const rec = readLight(copy, 0);
    expect((rec.light as RtTriangleLight).textured).toEqual({ base: 0, grid: 0 });
    expect(copy.table[(copy.sections.lights * 4) + LIGHT_WORD.flags]! & LIGHT_FLAG.textured).toBe(LIGHT_FLAG.textured);
    expect(copy.data.length).toBeGreaterThan(0);
  });

  it("'luminance': each triangle has a table in data whose density is higher on the bright half", () => {
    const copy = buildSceneCopy(scene({ texturedEmitters: 'luminance' }));
    expect(copy.texturedEmitterCount).toBe(2);
    for (let i = 0; i < 2; i++) {
      const light = readLight(copy, i).light as RtTriangleLight;
      const { base, grid } = light.textured!;
      expect(grid).toBeGreaterThanOrEqual(2);
      expect(base).toBeGreaterThan(0);
      const words = new Float32Array(copy.data.buffer, copy.data.byteOffset + base * 4, grid + 2 * grid * grid);
      expect(words[grid - 1]).toBe(1);
      const dens = words.subarray(grid + grid * grid);
      expect(dens.reduce((a, b) => a + b, 0) / (grid * grid)).toBeCloseTo(1, 5);
      expect(Math.max(...dens) / Math.min(...dens)).toBeGreaterThan(2);
    }
    expect(copy.totalPower / (Math.PI * 4 * meanLum)).toBeGreaterThan(0.97);
    expect(copy.totalPower / (Math.PI * 4 * meanLum)).toBeLessThan(1.03);
    expect(copy.table[SCENE_HEADER.triangleLightCount]).toBe(2);
  });

  it('the copy fingerprint changes with the mode and the unpacked record keeps the table address', () => {
    const a = buildSceneCopy(scene());
    const b = buildSceneCopy(scene({ texturedEmitters: 'uniform' }));
    const c = buildSceneCopy(scene({ texturedEmitters: 'luminance' }));
    expect(new Set([a.fingerprint, b.fingerprint, c.fingerprint]).size).toBe(3);
    const u = unpackLight(c.table, (c.sections.lights * 4));
    expect((u.light as RtTriangleLight).textured!.base).toBe((c.lights[0] as RtTriangleLight).textured!.base);
  });

  it('refuses the option without textures', () => {
    const s = scene({ texturedEmitters: 'uniform' });
    delete s.textures;
    s.materials = [{ emissionColor: [1, 1, 1] }];
    expect(() => buildSceneCopy(s)).toThrow(/needs textures/);
  });

  it('a black texture emits nothing: no light', () => {
    const s = scene({ texturedEmitters: 'luminance' });
    s.textures = [{ width: 4, height: 4, colorSpace: 'srgb', data: new Uint8Array(64), label: 'black' }];
    expect(buildSceneCopy(s).triangleLightCount).toBe(0);
  });
});

describe('textured emitter WGSL text', () => {
  it('the default light sampling text is unchanged and the option adds the textured entry points', () => {
    const plain = rtLightSampleWgsl();
    expect(plain).not.toContain('rtTl');
    const on = rtLightSampleWgsl({ texturedEmitters: true });
    expect(on).toContain('return rtSampleTriangleLiT(index, l, p, u);');
    expect(on).toContain('fn rtTlHitFactor');
    expect(on.startsWith(plain.replace('return rtSampleTriangleLi(l, p, u);', 'return rtSampleTriangleLiT(index, l, p, u);'))).toBe(true);
    expect(rtTexturedEmitterWgsl()).not.toMatch(/\/\//);
  });
  it('luminance of the colour factor and texel combine per channel', () => {
    expect(luminance([1, 0, 0])).toBeCloseTo(0.2126, 6);
  });
});
