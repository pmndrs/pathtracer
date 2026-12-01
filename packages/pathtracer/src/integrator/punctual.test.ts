import { buildCaps, buildSceneCopy } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptRestirUnsupported } from '../restir/restir.ts';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';
import { ptMegakernelWgsl } from './megakernel.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };

describe('integrator.punctual (point and spot lights)', () => {
  it('defaults to off, and the kernel text then has no punctual code', () => {
    expect(resolveIntegratorOptions().punctual).toBe(false);
    const off = ptMegakernelWgsl(caps, { format: {}, layout, shortenNames: false });
    expect(off).not.toMatch(/Punctual|RT_LIGHT_POINT/);
    expect(ptMegakernelWgsl(caps, { format: {}, layout, shortenNames: false, integrator: { punctual: false } })).toBe(off);
  });

  it('compiles the delta sampler into the megakernel when on: a few hundred bytes more, nothing else', () => {
    const off = ptMegakernelWgsl(caps, { format: {}, layout });
    const on = ptMegakernelWgsl(caps, { format: {}, layout, integrator: { punctual: true } });
    expect(on.length).toBeGreaterThan(off.length);
    expect(on.length - off.length).toBeLessThan(900);
    expect(ptMegakernelWgsl(caps, { format: {}, layout, shortenNames: false, integrator: { punctual: true } })).toContain('fn rtSamplePunctualLi');
  });

  it('is refused with ReSTIR, with a message that says why', () => {
    expect(ptRestirUnsupported({ integrator: { restir: {}, punctual: true } })).toMatch(/point and spot lights/);
    expect(ptRestirUnsupported({ integrator: { restir: {} } })).toBeNull();
  });

  it('the scene copy says when a kernel needs it', () => {
    const quad = {
      meshes: [{ positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1]), indices: new Uint32Array([0, 2, 1]) }],
      instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
      materials: [{}],
    };
    expect(buildSceneCopy(quad).punctual).toBe(false);
    expect(buildSceneCopy({ ...quad, punctualLights: [{ type: 'point', position: [0, 1, 0], intensity: [1, 1, 1] }] }).punctual).toBe(true);
  });
});
