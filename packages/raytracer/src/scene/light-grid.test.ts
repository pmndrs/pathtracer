import { describe, expect, it } from 'vitest';
import { SCENE_NONE } from './constants.ts';
import { LIGHT_GRID_HEADER_VEC4S, buildLightGrid, gridCellBase, lightPmfAt, sampleLightAt } from './light-grid.ts';
import { lightSelectionWeights, parseLightSelection } from './lights.ts';
import { buildSceneCopy, type SceneCopyInput, type SceneCopyInstance } from './scene-copy.ts';

/** Small quad lamp facing down (-Y), 0.3 m wide. */
const lamp = () => ({
  positions: new Float32Array([0, 0, 0, 0.3, 0, 0, 0.3, 0, 0.3, 0, 0, 0.3]),
  indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
});
/** A floor so the scene has extent below the lamps. */
const floor = () => ({
  positions: new Float32Array([0, 0, 0, 0, 0, 20, 20, 0, 20, 20, 0, 0]),
  indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
});
const at = (x: number, y: number, z: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];

/** 8 x 8 lamps of different power over a 20 x 20 room, a sun and a constant environment. */
function lampRoom(extra: Partial<SceneCopyInput> = {}): SceneCopyInput {
  const instances: SceneCopyInstance[] = [{ meshIndex: 1, instanceIndex: 0, objectToWorld: at(0, 0, 0), material: 0 }];
  for (let i = 0; i < 64; i++) {
    const x = 1.2 + (i % 8) * 2.4;
    const z = 1.2 + Math.floor(i / 8) * 2.4;
    instances.push({ meshIndex: 0, instanceIndex: 1 + i, objectToWorld: at(x, 3 + 0.01 * (i % 3), z), material: 1 + (i % 4) });
  }
  return {
    meshes: [lamp(), floor()],
    instances,
    materials: [{ baseColor: [0.6, 0.6, 0.6] }, { emissionColor: [20, 20, 20] }, { emissionColor: [60, 40, 20] }, { emissionColor: [5, 5, 5] }, { emissionColor: [200, 200, 200] }],
    sun: { direction: [0.3, -0.8, 0.4], irradiance: [50, 46, 40], angularRadius: 0.00465 },
    environment: { radiance: [0.5, 0.6, 0.8] },
    ...extra,
  };
}

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

describe('light grid (R5)', () => {
  const grid = buildSceneCopy({ ...lampRoom(), options: { lightSelection: 'grid', lightGrid: { cells: 512, candidates: 6, pGlobal: 0.25 } } });
  const plain = buildSceneCopy(lampRoom());
  const lights = grid.lights.length;

  it('parses and keeps the other selections exactly: a scene copy without the grid is byte-identical to before', () => {
    expect(parseLightSelection('grid')).toBe('grid');
    expect(plain.lightGrid).toBeNull();
    expect(grid.lightGrid).not.toBeNull();
    // the grid header sits after the light records and shifts nothing else: same light records, plus 3 vec4s.
    expect(grid.table.length - plain.table.length).toBe(LIGHT_GRID_HEADER_VEC4S * 4);
    expect(Array.from(grid.alias.pmf)).toEqual(Array.from(plain.alias.pmf)); // the global fallback is the default `pbrt` table
    expect(lightSelectionWeights(grid.lights, 'grid')).toEqual(lightSelectionWeights(grid.lights, 'pbrt'));
  });

  it('the pmf sums to 1 at random points (inside, on the border, far outside the scene)', () => {
    const r = rng(7);
    for (let n = 0; n < 400; n++) {
      const p = n < 300 ? [r() * 20, r() * 4, r() * 20] : [(r() - 0.5) * 200, (r() - 0.5) * 200, (r() - 0.5) * 200];
      let sum = 0;
      for (let i = 0; i < lights; i++) sum += lightPmfAt(grid, i, p);
      expect(Math.abs(sum - 1), `point ${p}`).toBeLessThan(2e-6);
    }
  });

  it('every light with global power keeps pmf >= pGlobal * G everywhere (the fallback that keeps NEE unbiased)', () => {
    const r = rng(11);
    for (let n = 0; n < 200; n++) {
      const p = [r() * 22 - 1, r() * 5, r() * 22 - 1];
      for (let i = 0; i < lights; i++) {
        const g = grid.alias.pmf[i] as number;
        if (g > 0) expect(lightPmfAt(grid, i, p)).toBeGreaterThanOrEqual(0.25 * g * 0.999999);
      }
    }
  });

  it('the cell tables concentrate on near lamps: a point under one lamp prefers it over the same global share', () => {
    const p = [1.2 + 0.15, 1.0, 1.2 + 0.15]; // under lamp 0
    const first = grid.alias.pmf[0] as number;
    expect(lightPmfAt(grid, 0, p)).toBeGreaterThan(2 * first);
    // a lamp in the far corner is less likely than its global share from here (it is not a candidate of this cell: only pg * G)
    const far = lights - 2 - 1; // last triangle of the last lamp (sun and env follow)
    expect(lightPmfAt(grid, far, p)).toBeCloseTo(0.25 * (grid.alias.pmf[far] as number), 9);
  });

  it('sampling realises the pmf: empirical frequencies match lightPmfAt, and the returned pmf is the function', () => {
    const r = rng(3);
    for (const p of [[3.6, 1, 3.6], [10, 0.5, 15], [19, 2, 1], [-30, 5, 40]]) {
      const counts = new Float64Array(lights);
      const N = 20000;
      for (let n = 0; n < N; n++) {
        const s = sampleLightAt(grid, (n + r()) / N, p); // stratified in u
        expect(s.index).not.toBe(SCENE_NONE);
        expect(s.pmf).toBe(lightPmfAt(grid, s.index, p));
        counts[s.index] = (counts[s.index] as number) + 1;
      }
      for (let i = 0; i < lights; i++) {
        const want = lightPmfAt(grid, i, p);
        // stratified u: frequencies sit within a few counts of N * pmf
        expect(Math.abs((counts[i] as number) / N - want), `light ${i} at ${p}`).toBeLessThan(2e-4 + 0.002 * want);
      }
    }
  });

  it('a cell no emitter can reach (behind every one-sided lamp) falls back to the global table', () => {
    // lamps face down; far below the floor plane every cell is "behind" them... the grid covers only the scene box, so test a lamp-free scene
    const dark = buildSceneCopy({ ...lampRoom({ sun: null, environment: { radiance: [1, 1, 1] }, instances: [{ meshIndex: 1, instanceIndex: 0, objectToWorld: at(0, 0, 0), material: 0 }] }), options: { lightSelection: 'grid' } });
    expect(dark.triangleLightCount).toBe(0);
    for (const p of [[1, 1, 1], [100, 0, 5]]) {
      expect(gridCellBase(dark, p)).toBeGreaterThan(0);
      expect(lightPmfAt(dark, 0, p)).toBe(dark.alias.pmf[0]);
      expect(sampleLightAt(dark, 0.5, p).index).toBe(0);
    }
  });

  it('options: candidates and pGlobal are validated, the build is deterministic', () => {
    const lightsOnly = grid.lights;
    const b = { min: [0, 0, 0], max: [20, 4, 20] };
    expect(() => buildLightGrid(lightsOnly, grid.alias.pmf, b, { candidates: 0 })).toThrow(RangeError);
    expect(() => buildLightGrid(lightsOnly, grid.alias.pmf, b, { candidates: 65 })).toThrow(RangeError);
    expect(() => buildLightGrid(lightsOnly, grid.alias.pmf, b, { pGlobal: 1 })).toThrow(RangeError);
    const a1 = buildLightGrid(lightsOnly, grid.alias.pmf, b, { cells: 300 });
    const a2 = buildLightGrid(lightsOnly, grid.alias.pmf, b, { cells: 300 });
    expect(Array.from(a1.entries)).toEqual(Array.from(a2.entries));
    expect(a1.dims[0] * a1.dims[1] * a1.dims[2]).toBeGreaterThan(100);
    expect(a1.dims[0] * a1.dims[1] * a1.dims[2]).toBeLessThan(900);
  });

  it('a grid with one candidate still mixes: pmf sums to 1 and every candidate entry is a triangle light', () => {
    const g1 = buildSceneCopy({ ...lampRoom(), options: { lightSelection: 'grid', lightGrid: { cells: 64, candidates: 1, pGlobal: 0.5, global: 'power' } } });
    const r = rng(5);
    for (let n = 0; n < 100; n++) {
      const p = [r() * 20, r() * 4, r() * 20];
      let sum = 0;
      for (let i = 0; i < g1.lights.length; i++) sum += lightPmfAt(g1, i, p);
      expect(Math.abs(sum - 1)).toBeLessThan(2e-6);
    }
    expect(g1.lightGrid!.entries.some((w, k) => k % 2 === 0 && w !== SCENE_NONE && w >= g1.triangleLightCount)).toBe(false);
  });
});
