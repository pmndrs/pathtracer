import { describe, expect, it } from 'vitest';
import { buildCaps, buildSceneCopy, sceneFormatOf, type EnvSampler, type GpuScene, type SceneCopyInput } from '@pmndrs/raytracer';
import { ptMegakernelWgsl } from './megakernel.ts';
import { ptSceneOptions } from './scene-options.ts';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };

const quad: SceneCopyInput['meshes'][number] = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), indices: [0, 1, 2, 0, 2, 3] };

describe('environment sampler (P2.8a)', () => {
  const build = (integrator: object) => ptMegakernelWgsl(caps, { format: {}, layout, integrator, shortenNames: false });

  it('the default is cdf and the kernel text with `envSampler: cdf` is the default text', () => {
    expect(resolveIntegratorOptions().envSampler).toBe('cdf');
    const base = build({ envMap: true, envSampling: 'importance' });
    expect(build({ envMap: true, envSampling: 'importance', envSampler: 'cdf' })).toBe(base);
    expect(base).toContain('fn rtEnvSearch(');
  });

  it('an alias sampler swaps only the sampling function and keeps the kernel under the 44.5 KB env budget', () => {
    for (const envSampler of ['alias2d', 'aliasHier'] as const) {
      const code = build({ envMap: true, envSampling: 'importance', envSampler });
      expect(code).not.toContain('fn rtEnvSearch(');
      expect(code).toContain('fn rtEnvAliasDecide(');
      expect(code).toContain('fn rtEnvMapPdf(');
      expect(ptMegakernelWgsl(caps, { format: {}, layout, integrator: { envMap: true, envSampling: 'importance', envSampler } }).length).toBeLessThan(50_100); // bvh4 default (D42): measured 48,970 (44.4 KB binary); 49,594 with bvh 0.1.4
    }
  });

  it('ptSceneOptions follows the scene copy: only a non-default sampler is passed on', () => {
    const fake = (envSampler: EnvSampler): GpuScene => {
      const input: SceneCopyInput = {
        meshes: [quad], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }], materials: [{ baseColor: [0.8, 0.8, 0.8] }],
        environment: { map: { width: 4, height: 2, channels: 3, data: new Float32Array(24).fill(1) } }, options: { envSampler },
      };
      return { input, copy: buildSceneCopy(input), trace: {} as GpuScene['trace'], buffers: {} as GpuScene['buffers'], format: sceneFormatOf({}), packing: 'split', walkPacking: 'split', walk: null, shared: null, storageBuffers: { walk: 0, copy: 0, total: 0 }, destroy() {} };
    };
    expect(ptSceneOptions(fake('cdf')).integrator?.envSampler).toBeUndefined();
    expect(ptSceneOptions(fake('aliasHier')).integrator?.envSampler).toBe('aliasHier');
    expect(fake('alias2d').copy.envSampler).toBe('alias2d');
    expect(ptSceneOptions(fake('alias2d'), { integrator: { envSampler: 'cdf' } }).integrator?.envSampler).toBe('cdf');
  });
});
