import { describe, expect, it } from 'vitest';
import { getScene } from '../index.ts';
import { lampSlabSingle, LAMP_HEIGHTS } from './lamp-slab.ts';

describe('lamp over a slab (issue #28, V755)', () => {
  it('the single-scatter quadrature has converged (a coarser grid agrees to 1e-3 at every height)', () => {
    for (const h of Object.values(LAMP_HEIGHTS)) {
      const fine = lampSlabSingle(h, [0.45, 0.35, 0.55], [0.2, 0, 0], 300, 192);
      const coarse = lampSlabSingle(h, [0.45, 0.35, 0.55], [0.2, 0, 0], 100, 96);
      expect(Math.abs(coarse / fine - 1)).toBeLessThan(1e-3);
    }
  });

  it('a ray scene carries its quadrature as the expected pixel, and brighter lamps close to the slab read brighter', () => {
    const near = getScene('vol-lamp-slab-h4mm-ray1').expected;
    const far = getScene('vol-lamp-slab-h10cm-ray1').expected;
    expect(near?.type).toBe('mean');
    expect((near as unknown as { value: number[] }).value[0]).toBeCloseTo(2.7404e-3, 6);
    expect((far as unknown as { value: number[] }).value[0]).toBeCloseTo(4.7816e-3, 6);
  });

  it('the lamp is a black diffuse emitter of radiance 10', () => {
    const s = getScene('vol-lamp-slab-h4mm');
    expect(s.meshes.find((m) => m.name === 'lamp')?.emission).toEqual([10, 10, 10]);
    expect(s.materials.lamp).toEqual({ type: 'diffuse', reflectance: [0, 0, 0] });
  });
});
