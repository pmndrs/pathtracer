import { describe, expect, it } from 'vitest';
import { resolveIntegratorOptions, ptIntegratorWgsl } from './integrator-wgsl.ts';
import { ptwfShadeWgsl } from '../wavefront/wavefront-wgsl.ts';

describe('integrator.lightGrid (R5)', () => {
  it('default kernels carry no grid code (byte-identical text is also checked by bench/size-snapshot.ts)', () => {
    expect(resolveIntegratorOptions().lightGrid).toBe(false);
    for (const text of [ptIntegratorWgsl(), ptwfShadeWgsl()]) {
      expect(text).not.toContain('rtSampleLightAt');
      expect(text).not.toContain('rtLightPmfAt');
      expect(text).toContain('rtSampleLight(selectU)');
    }
  });

  it('the megakernel picks with rtSampleLightAt at the shading point and takes the BSDF-hit MIS pmf at the previous shading point', () => {
    const text = ptIntegratorWgsl({ lightGrid: true });
    expect(text).toContain('rtSampleLightAt(selectU, p)');
    expect(text).toContain('rtLightPmfAt(lightIndex, prevP)');
    expect(text).not.toContain('rtSampleLight(selectU)');
    expect(text).not.toContain('light.pmf *');
  });

  it('the wavefront shade kernel does the same', () => {
    const text = ptwfShadeWgsl({ lightGrid: true });
    expect(text).toContain('rtSampleLightAt(selectU, p)');
    expect(text).toContain('rtLightPmfAt(lightIndex, prevP)');
    expect(text).not.toContain('light.pmf *');
  });

  it('refuses the estimators that pick lights from the global table', () => {
    expect(() => resolveIntegratorOptions({ lightGrid: true, restir: {} })).toThrow(/restir/);
    expect(() => resolveIntegratorOptions({ lightGrid: true, volumes: { media: [] } as never })).toThrow(/volumes/);
  });
});
