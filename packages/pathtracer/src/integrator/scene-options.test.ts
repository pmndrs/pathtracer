import { describe, expect, it } from 'vitest';
import { ALPHA_MODE, buildSceneCopy, createMaterial, sceneFormatOf } from '@pmndrs/raytracer';
import type { GpuScene, SceneCopyInput } from '@pmndrs/raytracer';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';
import { ptSceneOptions } from './scene-options.ts';
import { ptMaterialFeatures } from '../bsdf/adapter.ts';

const quad: SceneCopyInput['meshes'][number] = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), indices: [0, 1, 2, 0, 2, 3], uvs: [0, 1, 1, 1, 1, 0, 0, 0] };

/** A `GpuScene` without a device: only the CPU halves are read by `ptSceneOptions`. */
function fakeScene(input: SceneCopyInput): GpuScene {
  return { input, copy: buildSceneCopy(input), trace: {} as GpuScene['trace'], buffers: {} as GpuScene['buffers'], format: sceneFormatOf({}), packing: 'packed', walkPacking: 'split', walk: null, shared: null, storageBuffers: { walk: 3, copy: 1, total: 4 }, destroy() {} };
}

describe('ptSceneOptions', () => {
  it('takes formats, layout and packing from the scene and turns on OpenPBR materials', () => {
    const scene = fakeScene({ meshes: [quad], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }], materials: [{ baseColor: [0.8, 0.8, 0.8], coatWeight: 1 }] });
    const o = ptSceneOptions(scene, { integrator: { nee: false } });
    expect(o.format).toEqual(scene.format);
    expect(o.layout).toEqual(scene.copy.layout);
    expect(o.scenePacking).toBe('packed');
    expect(o.textures).toBeNull();
    expect(o.integrator?.nee).toBe(false);
    expect(o.integrator?.envMap).toBe(false);
    expect(o.integrator?.alphaMask).toBeUndefined();
    expect(o.integrator?.materials?.features.layered).toBe(true);
  });

  it('turns on the alpha mask for a textured cutout and the importance-sampled environment for a map', () => {
    const texture = { width: 2, height: 2, data: new Uint8Array(16).fill(255), colorSpace: 'srgb' as const };
    const scene = fakeScene({
      meshes: [quad], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
      materials: [{ baseColorTexture: 0, alphaMode: ALPHA_MODE.mask, metalness: 1 }], textures: [texture],
      environment: { map: { width: 4, height: 2, channels: 3, data: new Float32Array(24).fill(1) } },
    });
    const o = ptSceneOptions(scene);
    expect(o.textures).not.toBeNull();
    expect(o.integrator?.alphaMask).toBe(true);
    expect(o.integrator?.envMap).toBe(true);
    expect(o.integrator?.envSampling).toBe('importance');
    expect(ptSceneOptions(scene, { integrator: { materials: null } }).integrator?.materials).toBeNull();
  });

  // S12 (V840-V842) + D43 (V900): the three lobes default ON for a table that carries the field, an explicit false switches one off, and the features follow.
  it('the S12 material options default on for a table with the field, and an explicit false wins', () => {
    const material = { baseColor: [0.8, 0.5, 0.3] as [number, number, number], baseDiffuseRoughness: 0.5, coatWeight: 1, coatColor: [0.5, 0.4, 0.3] as [number, number, number], metalness: 0.5 };
    const scene = fakeScene({ meshes: [quad], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }], materials: [material] });
    const dflt = ptSceneOptions(scene).integrator?.materials;
    expect(dflt?.diffuseRoughness).toBe(true);
    expect(dflt?.coatColor).toBe(true);
    expect(dflt?.features.diffRough).toBe(true);
    expect(dflt?.features.coatColor).toBe(true);
    expect(dflt?.f82).toBeUndefined(); // an untinted metal keeps the complex Fresnel
    const off = ptSceneOptions(scene, { integrator: { materials: { diffuseRoughness: false, coatColor: false, f82: false } as never } }).integrator?.materials?.features;
    expect(off && 'diffRough' in off).toBe(false);
    expect(off && 'coatColor' in off).toBe(false);
    expect(off && 'f82' in off).toBe(false);
    const given = ptSceneOptions(scene, { integrator: { materials: { features: off!, diffuseRoughness: true, coatColor: true, f82: true } } }).integrator?.materials;
    // an explicit `materials` replaces the computed features (as for diffTransLayer): the caller computes them with the same options
    expect(given?.diffuseRoughness).toBe(true);
    const via = ptMaterialFeatures([createMaterial(material)], { diffuseRoughness: true, coatColor: true, f82: true });
    expect(via.diffRough).toBe(true);
    expect(via.coatColor).toBe(true);
    expect(via.f82).toBe(true);
  });

  // D37 (V711): weightBlend defaults to 'stochastic' for a table with a fractional coat / transmission weight, where the kernel supports it.
  describe('weightBlend default', () => {
    const mk = (m: object) => fakeScene({ meshes: [quad], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }], materials: [m as never] });
    const frac = mk({ baseColor: [0.8, 0.2, 0.2], coatWeight: 0.3 });
    it('is stochastic with a fractional weight (features computed with it), threshold (unset) without one', () => {
      const o = ptSceneOptions(frac).integrator?.materials;
      expect(o?.weightBlend).toBe('stochastic');
      expect(o?.features.layered).toBe(true);
      expect(ptSceneOptions(mk({ coatWeight: 1 })).integrator?.materials?.weightBlend).toBeUndefined();
      expect(ptSceneOptions(mk({ coatWeight: 0, transmissionWeight: 0 })).integrator?.materials?.weightBlend).toBeUndefined();
      expect(ptSceneOptions(mk({ transmissionWeight: 0.5 })).integrator?.materials?.weightBlend).toBe('stochastic');
    });
    it('stays threshold where stochastic is refused (ReSTIR, materialLod secondary, also through the mode preset), and an explicit value wins', () => {
      expect(ptSceneOptions(frac, { integrator: { restir: {} } }).integrator?.materials?.weightBlend).toBeUndefined();
      expect(ptSceneOptions(frac, { integrator: { materialLod: 'secondary' } }).integrator?.materials?.weightBlend).toBeUndefined();
      expect(ptSceneOptions(frac, { mode: 'preview' }).integrator?.materials?.weightBlend).toBeUndefined();
      expect(ptSceneOptions(frac, { mode: 'realtime' }).integrator?.materials?.weightBlend).toBeUndefined();
      expect(ptSceneOptions(frac, { mode: 'preview', integrator: { materialLod: 'full' } }).integrator?.materials?.weightBlend).toBe('stochastic');
      expect(ptSceneOptions(frac, { integrator: { materials: { weightBlend: 'threshold' } as never } }).integrator?.materials?.weightBlend).toBe('threshold');
      expect(ptSceneOptions(frac, { mode: 'reference' }).integrator?.materials?.weightBlend).toBe('stochastic');
    });
    it('an explicit stochastic with an incompatible option still throws in the kernel options resolver', () => {
      const o = ptSceneOptions(frac, { integrator: { materials: { weightBlend: 'stochastic' } as never, restir: {} } }).integrator;
      expect(() => resolveIntegratorOptions(o as never)).toThrow(/weightBlend 'stochastic' does not combine/);
    });
  });
});
