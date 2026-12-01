/**
 * Tier 1 wave 3 scenes (P1.4c5, issue #52): the glTF extension maps. Three Khronos models carry them: `ClearCoatTest` (`clearcoatTexture` on the Partial row,
 * `clearcoatRoughnessTexture` on the RoughVariations row), `SpecularTest` (`specularTexture` on M2, `specularColorTexture` on M4 and M6) and `TransmissionTest`
 * (`transmissionTexture` on the red spheres). Each scene is the real model with only the materials that show the map kept (`-maps` here, `dropMaterials` for the
 * rest), and a twin `<name>-nomap` with the same meshes and the same materials minus the map (the glTF factor alone, the A/B of the issue): the map's structure
 * is the difference of the two images (`bench/scenes/ab/ext-map-ab.ts`).
 *
 * Not carried (no renderer here reads them, a loader note says so): the clearcoat normal map (`CoatNorm_*`), the volume thickness map (AttenuationTest's
 * `R3_ThicknessTex_Mat`), occlusion. pbrt-v4 and Mitsuba cannot multiply a lobe weight or a Fresnel tint by an image, so the `-maps` scenes have no native reference
 * (the exporters refuse them unless `coverage`, V575); the `-nomap` twins are the factor-only scenes the references can render.
 *
 * Materials come from the committed goldens (they list texture slots by name only); `gltf-scenes-ext.test.ts` checks each `-maps` scene equals one built from the
 * downloaded model by `gltfSceneDescFromFile`.
 */
import { buildGltfSceneDesc } from '../gltf-desc.ts';
import type { GltfDescMaterial, GltfSceneBuild } from '../gltf-desc.ts';
import type { GltfSidecar } from '../gltf-scene-desc.ts';
import type { MaterialDesc, SceneDesc, TextureDesc } from '../schema.ts';
import clearcoat from './golden/ClearCoatTest.json' with { type: 'json' };
import specular from './golden/SpecularTest.json' with { type: 'json' };
import transmission from './golden/TransmissionTest.json' with { type: 'json' };
import { SKY, goldenMaterials, goldenModelRef } from './gltf-scenes.ts';
import type { Tier1GltfScene } from './gltf-scenes.ts';

type Golden = Parameters<typeof goldenModelRef>[0];
type ExtSlot = 'transmissionTexture' | 'clearcoatTexture' | 'clearcoatRoughnessTexture' | 'specularTexture' | 'specularColorTexture' | 'sheenColorTexture' | 'sheenRoughnessTexture';
type Slot = 'baseColorTexture' | 'metallicRoughnessTexture' | 'normalTexture' | 'emissiveTexture' | ExtSlot;

/** One image of the model's glb as a scene texture (what `gltfTextureDescs` writes). */
function image(golden: Golden, imageIndex: number, size: number, colorSpace: 'srgb' | 'linear', wrap: 'repeat' | 'clamp' = 'repeat'): TextureDesc {
  const model = goldenModelRef(golden);
  return { generator: 'image', path: model.path, image: imageIndex, sha256: model.sha256, width: size, height: size, colorSpace, wrap, filter: 'linear' };
}

interface Spec {
  golden: Golden;
  name: string;
  purpose: string;
  sidecar: Omit<GltfSidecar, 'name' | 'purpose'>;
  textures: Record<string, TextureDesc>;
  /** Texture keys per material name (or index). */
  slots: Record<string, Partial<Record<Slot, string>>>;
}

/** The `-maps` scene (every slot set) and its `-nomap` twin (only the extension slots removed: the base colour and metallic-roughness maps the model also uses stay). */
function make(spec: Spec): { maps: Tier1GltfScene; nomap: Tier1GltfScene } {
  const model = goldenModelRef(spec.golden);
  const build = (name: string, purpose: string, withExt: boolean): Tier1GltfScene => {
    const materials: GltfDescMaterial[] = goldenMaterials(spec.golden).map((m) => {
      const slots = spec.slots[m.name ?? String(m.index)];
      if (!slots) return m;
      const kept = Object.fromEntries(Object.entries(slots).filter(([k]) => withExt || !EXT_SLOTS.has(k)));
      return { ...m, material: { ...(m.material as Extract<MaterialDesc, { type: 'openpbr' }>), ...kept } };
    });
    for (const k of Object.keys(spec.slots)) if (!materials.some((m) => (m.name ?? String(m.index)) === k)) throw new Error(`gltf-scenes-ext '${name}': no material '${k}'`);
    const sidecar = { ...spec.sidecar, name, purpose } as GltfSidecar;
    const b: GltfSceneBuild = { ...sidecar, model, materials, textures: spec.textures };
    return { golden: spec.golden as Tier1GltfScene['golden'], model, sidecar, scene: buildGltfSceneDesc(b) };
  };
  return {
    maps: build(spec.name, spec.purpose, true),
    nomap: build(`${spec.name}-nomap`, `${spec.purpose} Twin without the extension maps: the glTF factor alone (the A/B of P1.4c5).`, false),
  };
}
const EXT_SLOTS: ReadonlySet<string> = new Set<ExtSlot>(['transmissionTexture', 'clearcoatTexture', 'clearcoatRoughnessTexture', 'specularTexture', 'specularColorTexture', 'sheenColorTexture', 'sheenRoughnessTexture']);

const ccGolden = clearcoat as Golden, spGolden = specular as Golden, trGolden = transmission as Golden;
const names = (g: Golden): string[] => (g as unknown as { materials: { name: string }[] }).materials.map((m) => m.name);
const keepOnly = (g: Golden, keep: string[]): string[] => names(g).filter((n) => !keep.includes(n));

const coat = make({
  golden: ccGolden,
  name: 'ClearCoatTest-coatmaps',
  purpose: 'Khronos ClearCoatTest, the Partial row (base, coated with a clearcoat texture: the coat only where the map says) and the RoughVariations row (base, coated with a clearcoat roughness texture: stripes of coat roughness 0 to 1), under the sky; the Coating overlays, the normal-map rows and the labels dropped. Tier 1 clearcoat maps (P1.4c5).',
  sidecar: {
    camera: { type: 'perspective', position: [-1.05, 2.1, 15], target: [-1.05, 2.1, 0], up: [0, 1, 0], yFovDeg: 20 },
    film: { width: 384, height: 384, filter: 'box' },
    integrator: { maxDepth: 8 },
    environment: SKY,
    dropMaterials: keepOnly(ccGolden, ['Partial_Base', 'Partial_Coated', 'RoughVariations_Base', 'RoughVariations_Coated']),
  },
  textures: { t5_lin: image(ccGolden, 0, 256, 'linear'), t1_lin: image(ccGolden, 2, 512, 'linear') },
  slots: { Partial_Coated: { clearcoatTexture: 't5_lin' }, RoughVariations_Coated: { clearcoatRoughnessTexture: 't1_lin' } },
});

const spec = make({
  golden: spGolden,
  name: 'SpecularTest-specmaps',
  purpose: 'Khronos SpecularTest, rows 1-6: specularFactor ramps (M1), the specular texture (M2), specularColorFactor ramps (M3 white, M5 yellow) and the specular colour textures (M4 white grid, M6 yellow grid), black bases, smooth, under the sky; the labels and the HDR row dropped. Tier 1 specular maps (P1.4c5); the specular < 1 rows are reference class C (V54).',
  sidecar: {
    camera: { type: 'perspective', position: [0.105, 0.055, 2.3], target: [0.105, 0.055, 0], up: [0, 1, 0], yFovDeg: 20 },
    film: { width: 448, height: 576, filter: 'box' },
    integrator: { maxDepth: 8 },
    environment: SKY,
    dropMaterials: names(spGolden).filter((n) => n === 'LabelMat' || n.startsWith('M7.')),
  },
  textures: { t1_lin: image(spGolden, 1, 64, 'linear'), t2: image(spGolden, 2, 64, 'srgb'), t3: image(spGolden, 3, 64, 'srgb') },
  slots: { M2_SpecTex: { specularTexture: 't1_lin' }, M4_whiteTex: { specularColorTexture: 't2' }, M6_yellowTex: { specularColorTexture: 't3' } },
});

const trans = make({
  golden: trGolden,
  name: 'TransmissionTest-transmap',
  purpose: 'Khronos TransmissionTest, the red thin-walled spheres whose transmission is a texture (smooth, rough via a metallic-roughness texture, and the rough metal one) in front of the textured cloth backdrop, under the sky, from the file\'s render camera; the other spheres and the labels dropped. Tier 1 transmission map (P1.4c5).',
  sidecar: {
    camera: { type: 'perspective', position: [-0.07675539702177048, 0.3394200801849365, 1.802846074104309], target: [-0.11526571024494882, 0.1990319608131441, 0.8134987479772791], up: [-0.005460559613672877, 0.9900965487968122, -0.14028188175722053], yFovDeg: 34.515876027228366 },
    film: { width: 512, height: 384, filter: 'box' },
    integrator: { maxDepth: 12 },
    environment: SKY,
    dropMaterials: [2, 3, 4, 6, 7, 8, 10, 11, 12, 13],
  },
  textures: { t0: image(trGolden, 0, 2048, 'srgb'), t1_lin: image(trGolden, 1, 256, 'linear'), t4_lin: image(trGolden, 4, 256, 'linear'), t6_lin: image(trGolden, 6, 256, 'linear') },
  slots: { 'Cloth Backdrop': { baseColorTexture: 't0' }, RedTransTexture: { transmissionTexture: 't1_lin' }, RedTransTextureRough: { transmissionTexture: 't1_lin', metallicRoughnessTexture: 't4_lin' }, RedTransTextureMetal: { transmissionTexture: 't1_lin', metallicRoughnessTexture: 't6_lin' } },
});

/** The three map scenes with their goldens, model references and sidecars (tests rebuild them from the download); the `-nomap` twins follow. */
export const tier1ExtGltfScenes: readonly Tier1GltfScene[] = [coat.maps, spec.maps, trans.maps];
export const tier1ExtNomapGltfScenes: readonly Tier1GltfScene[] = [coat.nomap, spec.nomap, trans.nomap];

/** The `SceneDesc`s, registered in `scenes/index.ts`. */
export const tier1ExtGltfSceneDescs: readonly SceneDesc[] = [...tier1ExtGltfScenes, ...tier1ExtNomapGltfScenes].map((s) => s.scene);
