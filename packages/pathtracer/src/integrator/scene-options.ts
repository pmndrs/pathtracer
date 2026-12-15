/**
 * `ptSceneOptions`: the kernel options a scene decides (bvh formats, surface layout, textures, scene packing, OpenPBR material features,
 * alpha mask, environment map), so a kernel is compiled for exactly the scene it will run on:
 *
 *     const scene = await buildGpuScene(device, await loadGltf(url));
 *     const pt = await PtMegakernel.create(device, caps, ptSceneOptions(scene, { integrator: { nee: true } }));
 *     pt.setScene(scene.trace, scene.buffers);
 *
 * Materials run in OpenPBR mode (`integrator.materials`) with the library's layering default; a metallic-roughness texture decides
 * metalness per texel, so a textured metal compiles both lobes and the stochastic mix whatever its factor says.
 */
import { ALPHA_MODE, createMaterial } from '@pmndrs/raytracer';
import type { GpuScene, RtMaterialInput, SceneCopyPacking } from '@pmndrs/raytracer';
import { ptDefaultS12Lobes, ptDefaultWeightBlend, ptMaterialFeatures } from '../bsdf/adapter.ts';
import type { PtLayeredOptions } from '../bsdf/layered.ts';
import type { PtIntegratorOptions } from './integrator-wgsl.ts';
import type { PtMegakernelOptions } from './megakernel.ts';
import { ptApplyMode } from './modes.ts';

export interface PtSceneOptionsOverrides extends Partial<Omit<PtMegakernelOptions, 'format' | 'layout' | 'textures' | 'scenePacking'>> {
  /** Merged over the scene's integrator settings (yours win; `materials` is merged one level deep). */
  integrator?: PtIntegratorOptions;
  /** Layered BSDF settings of OpenPBR mode (default: the library default, `layering: 'albedo'`). */
  layered?: PtLayeredOptions;
  /** Extra material records that count for the compiled lobes only (e.g. `mtlxKernelOptions`' probes: a generated MaterialX program can switch a lobe on). */
  materialProbes?: readonly RtMaterialInput[];
}

function ptScenePacking(packing: GpuScene['packing']): SceneCopyPacking {
  if (packing === 'shared') throw new Error("ptSceneOptions: the path tracers read a scene copy of their own; a scene built with walkPacking 'shared' keeps it in the shared buffer (issue #36, inline modules only)");
  return packing;
}

/** Kernel options for `PtMegakernel.create` / `PtWavefront.create` that match `scene`, with `overrides` merged in. */
export function ptSceneOptions(scene: GpuScene, overrides: PtSceneOptionsOverrides = {}): PtMegakernelOptions {
  const { integrator: extra = {}, layered, materialProbes = [], ...rest } = overrides;
  const inputs = scene.input.materials;
  const records = inputs.map((m) => createMaterial(m.roughnessMetalTexture !== undefined && (m.metalness ?? 0) > 0 ? { ...m, metalness: 0.5 } : m));
  const probeRecords = materialProbes.map((m) => createMaterial(m));
  // D37 (V711): weightBlend defaults to 'stochastic' for a table with fractional coat / transmission weights, where the kernel supports it (the mode preset's materialLod counts); an explicit value wins.
  const effective = ptApplyMode({ mode: rest.mode, integrator: extra }).integrator ?? extra;
  const weightBlend = extra.materials?.weightBlend ?? ptDefaultWeightBlend([...records, ...probeRecords], effective);
  // D43 (V900): the S12 lobes (diffuse roughness, coat colour, F82 tint) default ON for a table that carries the field, where the kernel supports them; an explicit value (even `false`) wins.
  const s12Default = ptDefaultS12Lobes([...records, ...probeRecords], { restir: effective.restir, materialLod: effective.materialLod, ...(layered?.layering === 'stochastic' || extra.materials?.layered?.layering === 'stochastic' ? { layering: 'stochastic' as const } : {}) });
  const s12 = {
    ...((extra.materials?.diffuseRoughness ?? s12Default.diffuseRoughness) ? { diffuseRoughness: true } : {}),
    ...((extra.materials?.coatColor ?? s12Default.coatColor) ? { coatColor: true } : {}),
    ...((extra.materials?.f82 ?? s12Default.f82) ? { f82: true } : {}),
  };
  // S12: the options that switch a stored parameter on (V840-V842) change the features too
  const featureOptions = { ...(weightBlend ? { weightBlend } : {}), ...(extra.materials?.diffTransLayer ? { diffTransLayer: true } : {}), ...s12 };
  const features = ptMaterialFeatures([...records, ...probeRecords], Object.keys(featureOptions).length > 0 ? featureOptions : undefined);
  // S12: a MASK material is cut out with or without textures (a constant opacity decides then); a BLEND one with opacity below 1 (or any texture, whose alpha may dip) passes stochastically.
  const alphaMask = records.some((m) => m.alphaMode === ALPHA_MODE.mask);
  const alphaBlend = records.some((m) => m.alphaMode === ALPHA_MODE.blend && (m.opacity < 1 || !!scene.copy.textureLayout));
  const envMap = !!scene.input.environment?.map;
  const integrator: PtIntegratorOptions = {
    envMap,
    ...(scene.copy.punctual ? { punctual: true } : {}),
    envSampling: envMap ? (scene.copy.envCompensated ? 'compensated' : 'importance') : 'uniform',
    ...(envMap && scene.copy.envSampler !== 'cdf' ? { envSampler: scene.copy.envSampler } : {}),
    ...(scene.copy.lightGrid ? { lightGrid: true } : {}),
    ...(alphaMask ? { alphaMask } : {}),
    ...(alphaBlend ? { alphaBlend } : {}),
    ...(scene.copy.lightTree ? { lightTree: true } : {}),
    ...(scene.copy.lightGuide ? { lightGuide: true } : {}),
    ...extra,
    materials: extra.materials === null ? null : { features, ...(layered ? { layered } : {}), ...(extra.materials ?? {}), ...(weightBlend ? { weightBlend } : {}), ...s12 },
  };
  return { ...rest, format: scene.format, layout: scene.copy.layout, textures: scene.copy.textureLayout ?? null, scenePacking: ptScenePacking(scene.packing), integrator };
}
