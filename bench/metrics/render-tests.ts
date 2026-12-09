/**
 * The render tests written in the `{features, analytic, region, tolerance}` format (P0.33, `render-test.ts`): the white-furnace pair and the quad-light
 * closed form. Same numbers as before (furnace pixel tolerance 1% / 2% and mean tolerance a tenth of it; quad light mean within 0.5%), now as data with a
 * feature list, so a renderer that cannot express the scene reports `unsupported` instead of failing.
 */
import { quadLightAnalyticImage } from './analytic.ts';
import type { RenderTest } from './render-test.ts';

export const RENDER_TESTS: readonly RenderTest[] = [
  {
    id: 'furnace-diffuse',
    scene: 'furnace-diffuse',
    description: 'Convex Lambertian sphere (albedo 0.5) under uniform L = 1 reads the albedo in every pixel.',
    features: { materials: ['diffuse'], environment: ['uniform'] },
    analytic: { kind: 'uniform', value: [0.5, 0.5, 0.5] },
    region: { name: 'frame' },
    tolerance: { pixel: 0.01, mean: 0.001 },
  },
  {
    id: 'furnace-dielectric',
    scene: 'furnace-dielectric',
    description: 'Smooth absorption-free dielectric sphere (ior 1.5) under uniform L = 1 conserves energy: 1 everywhere, background included.',
    features: { materials: ['dielectric'], environment: ['uniform'] },
    analytic: { kind: 'uniform', value: [1, 1, 1] },
    region: { name: 'frame' },
    tolerance: { pixel: 0.02, mean: 0.002 },
  },
  {
    id: 'quad-light-plane',
    scene: 'quad-light',
    description: 'Direct light of a one-sided quad on a diffuse plane: albedo / pi times the closed-form irradiance, plain lit plane pixels only (`quadLightAnalyticImage`).',
    features: { materials: ['diffuse'], emissiveMeshes: true },
    analytic: { kind: 'image', expected: quadLightAnalyticImage },
    region: { name: 'lit plane' },
    tolerance: { mean: 0.005 },
  },
];

export function renderTestFor(sceneName: string): RenderTest | undefined {
  return RENDER_TESTS.find((t) => t.scene === sceneName);
}
