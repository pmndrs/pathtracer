/**
 * Blender Cycles export (P5.v14, issue #23): a SceneDesc becomes `blender.json`, which `bench/references/blender_render.py` turns into a Blender scene
 * (headless: `Blender -b -P blender_render.py -- ...`). Cycles is run as a reference renderer only (GPL: no source of Blender is read, V820-V829).
 *
 * Scope is the participating-media subset the droplet-phase cross-check needs: homogeneous media (any phase of `MediumDesc.phase`: HG, `hg2`, `hgDraine`, `mie`) inside
 * `interface` boundary meshes, a uniform environment, directional lights and a perspective camera. Everything else throws (a reference is never rendered for something
 * it did not draw). Coordinates stay in OUR frame (right-handed, +Y up, metres); the Python side applies the fixed rotation (x, y, z) -> (x, -z, y) into Blender's
 * Z-up world, which is a proper rotation (no mirroring).
 *
 * Phase mapping (Volume Scatter node, `phase` property):
 *  - hg: HENYEY_GREENSTEIN `Anisotropy` = g (the same sign: g > 0 scatters forward).
 *  - hg2: Mix Shader (Fac = w2) of two HG Volume Scatter nodes. Cycles' volume closure set then holds two phase closures weighted (1 - w2) and w2.
 *  - hgDraine: Mix Shader (Fac = wD) of an HG and a DRAINE node (`Anisotropy` = gD, `Alpha` = alpha).
 *  - mie: MIE `Diameter` in micrometres, taken as it is (the node evaluates Jendersie and d'Eon 2023 itself; its parameters are what `ptMieFit` computes for us).
 */
import type { MediumDesc, SceneDesc } from '../scenes/schema.ts';
import { worldMeshes } from './common.ts';
import type { ExportOptions, ExportResult } from './types.ts';

export interface BlenderPhase {
  /** Closure list: each entry is one Volume Scatter node; `weight` entries sum to 1. */
  lobes: Array<{ phase: 'HENYEY_GREENSTEIN'; g: number; weight: number } | { phase: 'DRAINE'; g: number; alpha: number; weight: number } | { phase: 'MIE'; diameter: number; weight: number }>;
}

export function blenderPhase(m: MediumDesc): BlenderPhase {
  const p = m.phase;
  if (!p) return { lobes: [{ phase: 'HENYEY_GREENSTEIN', g: m.g ?? 0, weight: 1 }] };
  if (p.type === 'hg2') return { lobes: [{ phase: 'HENYEY_GREENSTEIN', g: p.g1, weight: 1 - p.w2 }, { phase: 'HENYEY_GREENSTEIN', g: p.g2, weight: p.w2 }] };
  if (p.type === 'hgDraine') return { lobes: [{ phase: 'HENYEY_GREENSTEIN', g: p.gHG, weight: 1 - p.wD }, { phase: 'DRAINE', g: p.gD, alpha: p.alpha, weight: p.wD }] };
  return { lobes: [{ phase: 'MIE', diameter: p.diameter, weight: 1 }] };
}

export function toBlender(scene: SceneDesc, opts: ExportOptions): ExportResult {
  const approximations: string[] = [];
  const media = scene.media ?? {};
  if (Object.keys(media).length === 0) throw new Error('blender: the exporter only writes media scenes (P5.v14 cross-check)');
  const env = scene.environment;
  if (env && env.type !== 'uniform') throw new Error(`blender: environment '${env.type}' is not exported (uniform only)`);
  if (scene.cameraMedium) throw new Error('blender: cameraMedium is not exported');

  const mediaOut: Record<string, unknown> = {};
  for (const [name, m] of Object.entries(media)) {
    if (m.type !== 'homogeneous') throw new Error(`blender: medium '${name}' is ${m.type}; only homogeneous media are exported`);
    if (m.Le) throw new Error(`blender: medium '${name}' has Le (no emission export)`);
    const s = m.scale ?? 1;
    const grey = (v: readonly number[]): boolean => v[0] === v[1] && v[1] === v[2];
    if (!grey(m.sigmaA) || !grey(m.sigmaS)) throw new Error(`blender: medium '${name}' is chromatic; the cross-check uses grey media (spectral uplift would differ)`);
    mediaOut[name] = { sigmaA: m.sigmaA.map((v) => v * s), sigmaS: m.sigmaS.map((v) => v * s), phase: blenderPhase(m) };
  }
  const meshes = worldMeshes(scene, opts.assetsDir).map((w) => {
    const mat = scene.materials[w.desc.material];
    if (!mat || mat.type !== 'interface') throw new Error(`blender: mesh '${w.desc.name}' has material '${w.desc.material}'; only 'interface' (medium boundary) meshes are exported`);
    if (!w.desc.medium?.interior || w.desc.medium.exterior) throw new Error(`blender: mesh '${w.desc.name}' needs an interior medium and no exterior one`);
    return { name: w.desc.name, medium: w.desc.medium.interior, positions: Array.from(w.mesh.positions), indices: Array.from(w.mesh.indices) };
  });
  const lights = (scene.lights ?? []).map((l) => {
    if (l.type !== 'directional') throw new Error(`blender: light '${l.type}' is not exported (directional only)`);
    return { type: 'directional', direction: l.direction, irradiance: l.irradiance };
  });
  if (lights.length > 0) approximations.push('blender: a directional light is a Cycles Sun lamp with angle 0 (delta direction); its strength equals our irradiance (W/m^2): `blender_render.py calibrate=1` measures a white Diffuse BSDF plane under strength 1 at radiance 0.31831 = 1/pi, as ours.');
  approximations.push('blender: Cycles, CPU, unbiased distance sampling of homogeneous media (no ray marching; Material volume_sampling DISTANCE), film filter BOX of width 1 px, no denoise, no clamp, no light-threshold, no adaptive sampling, Color Management Standard / no look, scene-linear Rec.709 EXR out.');
  approximations.push('blender: Cycles Mie / Draine / HG nodes are used as Cycles implements them; our media are written as Volume Absorption (sigma_a) + Volume Scatter (sigma_s) added in one volume shader.');

  const out = {
    version: 1,
    scene: scene.name,
    camera: scene.camera,
    film: scene.film,
    maxDepth: scene.integrator?.maxDepth ?? 8,
    rr: false,
    environment: env ? { type: 'uniform', radiance: env.radiance } : { type: 'none' },
    lights,
    media: mediaOut,
    meshes,
    spp: opts.spp,
  };
  return { sceneFile: 'blender.json', files: [{ path: 'blender.json', data: JSON.stringify(out) }], approximations };
}
