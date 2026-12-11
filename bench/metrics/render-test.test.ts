import { describe, expect, it } from 'vitest';
import type { FeatureSupport, Image } from '../src/adapter.ts';
import { getScene } from '../scenes/index.ts';
import { quadLightAnalyticImage } from './analytic.ts';
import { evaluateRenderTest, missingFeatures, type RenderTest } from './render-test.ts';
import { RENDER_TESTS, renderTestFor } from './render-tests.ts';

const FULL: FeatureSupport = { materials: ['diffuse', 'dielectric', 'conductor'], emissiveMeshes: true, directionalLight: true, environment: ['uniform', 'hdri'], rawOutput: true };

function flat(w: number, h: number, v: number): Image {
  return { width: w, height: h, channels: 4, data: Float32Array.from({ length: w * h * 4 }, (_, i) => (i % 4 === 3 ? 1 : v)) };
}

describe('render tests as data (P0.33)', () => {
  it('uniform: pass within tolerance, fail with the reason when a pixel is off, mean-only when no pixel tolerance', () => {
    const test = renderTestFor('furnace-diffuse')!;
    const scene = getScene('furnace-diffuse');
    expect(evaluateRenderTest(test, { scene, features: FULL, image: flat(8, 8, 0.5) }).status).toBe('pass');
    const spike = flat(8, 8, 0.5);
    spike.data[4 * 10] = 0.52; // one pixel 4% off, the mean is fine at 1e-3? 0.02 / 64 = 3e-4 relative -> within
    const r = evaluateRenderTest(test, { scene, features: FULL, image: spike });
    expect(r.status).toBe('fail');
    expect(r.detail).toMatch(/pixels out of tolerance, mean ok/);
    const meanOnly: RenderTest = { ...test, tolerance: { mean: 0.001 } };
    expect(evaluateRenderTest(meanOnly, { scene, features: FULL, image: spike }).status).toBe('pass');
    expect(evaluateRenderTest(meanOnly, { scene, features: FULL, image: flat(8, 8, 0.51) }).detail).toMatch(/mean out of tolerance/);
  });

  it('a region box restricts a uniform expectation to part of the frame', () => {
    const test = { ...renderTestFor('furnace-diffuse')!, region: { name: 'left half', box: { x0: 0, y0: 0, x1: 4, y1: 8 } } };
    const image = flat(8, 8, 0.5);
    for (let y = 0; y < 8; y++) for (let x = 4; x < 8; x++) image.data[(y * 8 + x) * 4] = 9; // the right half is wrong, outside the region
    expect(evaluateRenderTest(test, { scene: getScene('furnace-diffuse'), features: FULL, image }).status).toBe('pass');
    expect(() => evaluateRenderTest({ ...test, region: { name: 'bad', box: { x0: 0, y0: 0, x1: 9, y1: 8 } } }, { scene: getScene('furnace-diffuse'), features: FULL, image })).toThrow(/outside/);
  });

  it('unsupported (not fail) when the renderer lacks a feature the test needs', () => {
    const noDielectric = { ...FULL, materials: ['diffuse'] } as FeatureSupport;
    const r = evaluateRenderTest(renderTestFor('furnace-dielectric')!, { scene: getScene('furnace-dielectric'), features: noDielectric, image: flat(8, 8, 0) });
    expect(r.status).toBe('unsupported');
    expect(r.missing).toEqual(['material dielectric']);
    expect(missingFeatures({ emissiveMeshes: true, environment: ['hdri'], rawOutput: true }, { ...FULL, emissiveMeshes: false, environment: ['uniform'], rawOutput: false })).toEqual(['emissive meshes', 'hdri environment', 'raw output']);
  });

  it('image expectation (quad light): the closed form passes, 2% too bright fails, a box masks pixels', () => {
    const scene = getScene('quad-light');
    const expected = quadLightAnalyticImage(scene); // 4 s: computed once, the test below reuses it
    const test: RenderTest = { ...renderTestFor('quad-light')!, analytic: { kind: 'image', expected: () => expected } };
    const image: Image = { width: scene.film.width, height: scene.film.height, channels: 3, data: Float32Array.from(expected, (v) => (Number.isNaN(v) ? 0 : v)) };
    expect(evaluateRenderTest(test, { scene, features: FULL, image }).status).toBe('pass');
    const bright: Image = { ...image, data: image.data.map((v) => v * 1.02) };
    expect(evaluateRenderTest(test, { scene, features: FULL, image: bright }).status).toBe('fail');
    const half = { ...test, region: { name: 'top half', box: { x0: 0, y0: 0, x1: image.width, y1: image.height / 2 } } };
    const wrongBottom: Image = { ...image, data: image.data.slice() };
    for (let i = (image.height / 2) * image.width * 3; i < wrongBottom.data.length; i++) wrongBottom.data[i] = 5;
    expect(evaluateRenderTest(half, { scene, features: FULL, image: wrongBottom }).status).toBe('pass');
    expect(evaluateRenderTest(test, { scene, features: { ...FULL, emissiveMeshes: false }, image }).status).toBe('unsupported');
  });

  it('tolerances in the tests equal the ones the scenes ship (pixel = scene tolerance, mean = a tenth of it)', () => {
    for (const id of ['furnace-diffuse', 'furnace-dielectric']) {
      const t = RENDER_TESTS.find((x) => x.id === id)!;
      const e = getScene(t.scene).expected!;
      expect(t.tolerance.pixel).toBe(e.tolerance);
      expect(t.tolerance.mean).toBeCloseTo(e.tolerance / 10, 12);
      expect(t.analytic).toEqual({ kind: 'uniform', value: e.value });
    }
    for (const t of RENDER_TESTS) expect(getScene(t.scene)).toBeDefined();
  });
});
