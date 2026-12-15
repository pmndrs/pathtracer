import { describe, expect, it } from 'vitest';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { blenderPhase, toBlender } from './blender.ts';
import { getScene } from '../scenes/index.ts';

const assetsDir = join(fileURLToPath(import.meta.url), '..', '..', 'assets');
const out = (name: string) => JSON.parse(String(toBlender(getScene(name), { assetsDir, spp: 8 }).files[0]!.data));

describe('Blender exporter (P5.v14)', () => {
  it('writes coefficients, phase lobes, camera and a closed slab mesh in our frame', () => {
    const j = out('vol-cl-single-mie20');
    expect(j.maxDepth).toBe(1);
    expect(j.media.haze.sigmaS[0]).toBeCloseTo(0.32, 12);
    expect(j.media.haze.sigmaA[0]).toBeCloseTo(0.08, 12);
    expect(j.media.haze.phase.lobes).toEqual([{ phase: 'MIE', diameter: 20, weight: 1 }]);
    expect(j.meshes[0].indices.length / 3).toBe(12);
    expect(j.camera.position).toEqual([0, 0, 5]);
    expect(j.environment).toEqual({ type: 'uniform', radiance: [1, 1, 1] });
  });
  it('maps hg2 and hgDraine to weighted lobes (weights sum to 1)', () => {
    expect(blenderPhase({ type: 'homogeneous', sigmaA: [0, 0, 0], sigmaS: [1, 1, 1], phase: { type: 'hg2', g1: 0.2, g2: 0.85, w2: 0.4 } }).lobes).toEqual([
      { phase: 'HENYEY_GREENSTEIN', g: 0.2, weight: 0.6 }, { phase: 'HENYEY_GREENSTEIN', g: 0.85, weight: 0.4 }]);
    const l = out('vol-cl-probe-hgd-a060').media.haze.phase.lobes;
    expect(l[1]).toEqual({ phase: 'DRAINE', g: 0.9, alpha: 2, weight: 0.5 });
    expect(l[0].weight + l[1].weight).toBe(1);
  });
  it('carries a sun as travel direction and irradiance; plain HG uses g', () => {
    const j = out('vol-cl-probe-g85-a060');
    expect(j.lights[0].irradiance[0]).toBeCloseTo(Math.PI, 12);
    expect(j.lights[0].direction[0]).toBeCloseTo(Math.sin(Math.PI / 3), 12);
    expect(j.environment).toEqual({ type: 'none' });
    expect(j.media.haze.phase.lobes[0]).toEqual({ phase: 'HENYEY_GREENSTEIN', g: 0.85, weight: 1 });
  });
  it('refuses scenes without media and chromatic media', () => {
    expect(() => toBlender(getScene('cornell'), { assetsDir, spp: 8 })).toThrow(/media/);
    expect(() => toBlender(getScene('vol-absorb-slab'), { assetsDir, spp: 8 })).toThrow(/chromatic/);
  });
});
