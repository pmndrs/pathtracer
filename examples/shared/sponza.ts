/**
 * Intel's 2022 Sponza in pmndrs' web build (`@pmndrs/sponza`, https://github.com/pmndrs/rendering/tree/main/sponza), streamed from jsDelivr at a
 * pinned version: the `ultra-light` building (13.2 MB, 0.70 M triangles) and its add-ons (`curtains`, `ivy`, `tree`), which all line up.
 *
 * The files need three things of `loadGltf`: a meshopt decoder (three's copy, already a dependency of the examples), AVIF textures (the browser
 * decodes them: no decoder passed) and, for ivy and tree, `EXT_mesh_gpu_instancing` (read as instances with `instancing: 'keep'`).
 *
 * Licence: CC BY 4.0. Credit Intel, link the licence and say it was changed: `SPONZA_CREDIT` is that line; show it wherever the model is shown.
 */
import { loadGltf, type GltfSceneInput, type RtMaterialInput } from '@pmndrs/raytracer';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { ASSETS, ASSETS_MIRRORED } from './assets.ts';

/** The pinned package version (`scripts/mirror-assets.mjs` reads this line). */
export const SPONZA_VERSION = '0.2.0';
/** Folder of the package: jsDelivr, or the local mirror's copy when `?assets=` names one (`node scripts/mirror-assets.mjs sponza:ultra-light sponza:curtains`). */
export const SPONZA_BASE = ASSETS_MIRRORED ? `${ASSETS}@pmndrs/sponza@${SPONZA_VERSION}/` : `https://cdn.jsdelivr.net/npm/@pmndrs/sponza@${SPONZA_VERSION}/`;
export const SPONZA_CREDIT = 'Intel Sponza (2022), Intel Corporation, CC BY 4.0. Optimised for the web by pmndrs.';
export const SPONZA_LICENCE_URL = 'https://creativecommons.org/licenses/by/4.0/';

export type SponzaPart = 'ultra-light' | 'curtains' | 'ivy' | 'tree';
const FILES: Record<SponzaPart, string> = { 'ultra-light': 'ultra-light/sponza.gltf', curtains: 'curtains/curtains.gltf', ivy: 'ivy/ivy.gltf', tree: 'tree/tree.gltf' };

export interface LoadSponzaOptions {
  /** Keep the alpha-blended dirt decals of the building (5,002 triangles lying on the walls). Default false: see `loadSponza`. */
  decals?: boolean;
  /**
   * `'keep'` stores a mesh used by several nodes once and places it with instances; `'bake'` (default) writes every copy out, one mesh per material.
   * Ivy and tree are tens of thousands of copies: load those with `'keep'`.
   */
  instancing?: 'keep' | 'bake';
  /** Called as each part arrives (`done` of `total`). */
  onProgress?: (done: number, total: number) => void;
}

const TEXTURE_SLOT_NONE = 0xffff;
const ALPHA_BLEND = 2;

/** `b` appended to `a`: mesh, material and texture indices of `b` move behind `a`'s; instances are renumbered. Cameras and lights are `a`'s. */
export function mergeGltfInputs(a: GltfSceneInput, b: GltfSceneInput): GltfSceneInput {
  const meshBase = a.meshes.length, materialBase = a.materials.length, textureBase = a.textures?.length ?? 0;
  const materials: RtMaterialInput[] = b.materials.map((m) => {
    const out: Record<string, unknown> = { ...m };
    for (const [key, value] of Object.entries(m)) if (key.endsWith('Texture') && typeof value === 'number' && value !== TEXTURE_SLOT_NONE) out[key] = value + textureBase;
    return out as RtMaterialInput;
  });
  const instances = [...a.instances, ...b.instances.map((i) => ({ ...i, meshIndex: i.meshIndex + meshBase, material: (i.material as number) + materialBase }))].map((i, k) => ({ ...i, instanceIndex: k }));
  const textures = [...(a.textures ?? []), ...(b.textures ?? [])];
  const { textures: _dropped, ...rest } = a;
  return {
    ...rest,
    meshes: [...a.meshes, ...b.meshes],
    instances,
    materials: [...a.materials, ...materials],
    materialNames: [...a.materialNames, ...b.materialNames],
    ...(textures.length ? { textures } : {}),
    bounds: { min: a.bounds.min.map((v, k) => Math.min(v, b.bounds.min[k]!)) as [number, number, number], max: a.bounds.max.map((v, k) => Math.max(v, b.bounds.max[k]!)) as [number, number, number] },
    notes: [...a.notes, ...b.notes],
  };
}

/**
 * `input` without the instances whose material `drop` names, and without meshes nobody uses any more. The dropped materials stay in the table
 * (the other instances index it) but become opaque: a scene copy says `alphaMask` if ANY material in the table is one, used or not, and a volume
 * kernel then refuses it.
 */
export function dropMaterials(input: GltfSceneInput, drop: (material: RtMaterialInput) => boolean): GltfSceneInput {
  const gone = input.materials.map(drop);
  const kept = input.instances.filter((i) => !gone[i.material as number]);
  const used = [...new Set(kept.map((i) => i.meshIndex))].sort((x, y) => x - y);
  const remap = new Map(used.map((old, k) => [old, k]));
  return {
    ...input,
    meshes: used.map((i) => input.meshes[i]!),
    instances: kept.map((i, k) => ({ ...i, meshIndex: remap.get(i.meshIndex)!, instanceIndex: k })),
    materials: input.materials.map((m, k) => (gone[k] && m.alphaMode ? { ...m, alphaMode: 0 } : m)),
  };
}
/** `input` without its alpha MASK and BLEND geometry (what a volume kernel needs). */
export const dropAlphaMeshes = (input: GltfSceneInput): GltfSceneInput => dropMaterials(input, (m) => !!m.alphaMode);

/**
 * Loads the building (`parts[0]`, normally `ultra-light`) and any add-ons as ONE scene-copy input, baked to one mesh per material by default.
 * Baked traces faster: with `instancing: 'keep'` the building and curtains are 290 overlapping instances over 0.79 M stored triangles (1.22 M drawn),
 * and the god rays example measured 58-107 ms per sample that way against 42-48 ms baked (M5 Pro, best effort, three interleaved rounds).
 *
 * Intel's sun and 23 lamps are in the file with their brightness at 0, as Intel ships them: they are dropped (a zero-power light is still a light
 * the sampler would pick), so the result has `sun: null` and no punctual lights. Add your own.
 *
 * The dirt decals (one alpha BLEND material) are dropped unless `decals`: blended cards a few millimetres off the walls cost a pass-through per
 * path vertex that touches them, and a volume kernel refuses alpha altogether. The tree's cut-out sprigs (alpha MASK) are kept.
 */
export async function loadSponza(parts: readonly SponzaPart[] = ['ultra-light'], options: LoadSponzaOptions = {}): Promise<GltfSceneInput> {
  let done = 0;
  const loaded = await Promise.all(parts.map(async (part) => {
    const input = await loadGltf(SPONZA_BASE + FILES[part], { decoders: { meshopt: MeshoptDecoder }, instancing: options.instancing ?? 'bake' });
    options.onProgress?.(++done, parts.length);
    return input;
  }));
  let scene = loaded[0]!;
  // Only the BLEND material (glTF alphaMode BLEND = 2): the decals. MASK (the tree's sprigs) is kept.
  if (!options.decals) scene = dropMaterials(scene, (m) => m.alphaMode === ALPHA_BLEND);
  for (const addOn of loaded.slice(1)) scene = mergeGltfInputs(scene, addOn);
  const lit = (c: readonly number[] | undefined): boolean => !!c && c.some((v) => v > 0);
  const punctual = scene.punctualLights?.filter((l) => lit(l.intensity)) ?? [];
  const { punctualLights: _lamps, ...rest } = scene;
  return { ...rest, sun: scene.sun && lit(scene.sun.irradiance) ? scene.sun : null, ...(punctual.length ? { punctualLights: punctual } : {}) };
}
