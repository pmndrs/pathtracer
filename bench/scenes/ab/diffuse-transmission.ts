import { compose, rotationX, translation } from '../geometry.ts';
import type { SceneDesc } from '../schema.ts';

/**
 * Diffuse transmission (P2.29, issue #55): OpenPBR thin-walled `subsurface` = glTF `KHR_materials_diffuse_transmission` = pbrt `diffusetransmission`
 * (reflectance base (1 - w), transmittance colour w). `specularWeight` is 0 everywhere: the lobe has no specular layer (V495). Needs `pt-megakernel`
 * (`openpbr`); pbrt is the only reference (class B', Mitsuba has no matching plugin for both lobes in one BSDF, V496). Registered with the experiment scenes.
 *
 *  - `difftrans-furnace-sheet`: an infinite-ish sheet under a unit sky, seen from the front. The sheet sees the sky on both sides and nothing else, so the image mean is
 *    base (1 - w) + colour w per channel, whatever the angle: (0.7, 0.44, 0.28) for the values below (per-pixel noise: the lobe pick follows max R / max T).
 *  - `difftrans-furnace-sphere`: a closed white sphere with R + T = 1 under a unit sky: light that enters leaves again, the lobe is hit from the inside as well,
 *    and every pixel is 1 (maxDepth 200 covers the walk inside; reads 1 within 5e-3).
 *  - `difftrans-lamp-sheet`: the pbrt comparison. A white-ish translucent sheet (screen) stands over a floor between the camera and a lamp; the lamp is seen
 *    through the sheet and lights the floor in front of it, the sheet is lit from behind, from the floor and by its own transmission. Small film, low spp.
 */
const NARROW = { type: 'perspective' as const, position: [0, 0, 5] as const, target: [0, 0, 0] as const, up: [0, 1, 0] as const, yFovDeg: 1 };
const facingCamera = (z: number) => compose(translation(0, 0, z), rotationX(Math.PI / 2));

const BASE = [0.5, 0.4, 0.3] as const;
const COLOUR = [1, 0.5, 0.25] as const;
const W = 0.4;
const sheetMaterial = { type: 'openpbr' as const, baseColor: BASE, subsurfaceWeight: W, subsurfaceColor: COLOUR, geometryThinWalled: true, specularWeight: 0 };

export const diffTransFurnaceSheet: SceneDesc = {
  version: 1,
  name: 'difftrans-furnace-sheet',
  purpose: 'Diffuse-transmitting sheet under a unit sky: pixel = base (1 - w) + colour w per channel (P2.29).',
  tier: 1,
  camera: NARROW,
  film: { width: 64, height: 64, filter: 'box' },
  integrator: { maxDepth: 8 },
  materials: { sheet: sheetMaterial },
  meshes: [{ name: 'sheet', geometry: { type: 'quad', size: [4, 4] }, material: 'sheet', transform: facingCamera(0) }],
  environment: { type: 'uniform', radiance: [1, 1, 1] },
  // the lobe is picked by max(R) vs max(T), so a coloured sheet has per-channel noise (f cos / pdf is not 1 per sample): the mean is exact, the pixels are not
  expected: { type: 'mean', value: [BASE[0] * (1 - W) + COLOUR[0] * W, BASE[1] * (1 - W) + COLOUR[1] * W, BASE[2] * (1 - W) + COLOUR[2] * W], tolerance: 2e-3, pixelwise: false },
};

export const diffTransFurnaceSphere: SceneDesc = {
  version: 1,
  name: 'difftrans-furnace-sphere',
  purpose: 'Closed white sphere with reflectance 0.65 + transmittance 0.35 under a unit sky: R + T = 1 from both sides, every pixel is 1 (P2.29).',
  tier: 1,
  camera: { type: 'perspective', position: [0, 0, 4], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
  film: { width: 64, height: 64, filter: 'box' },
  integrator: { maxDepth: 200 },
  materials: { ball: { type: 'openpbr', baseColor: [1, 1, 1], subsurfaceWeight: 0.35, subsurfaceColor: [1, 1, 1], geometryThinWalled: true, specularWeight: 0 } },
  meshes: [{ name: 'ball', geometry: { type: 'sphere', radius: 1, segments: 64, rings: 32 }, material: 'ball' }],
  environment: { type: 'uniform', radiance: [1, 1, 1] },
  expected: { type: 'mean', value: [1, 1, 1], tolerance: 5e-3, pixelwise: false },
};

export const diffTransLampSheet: SceneDesc = {
  version: 1,
  name: 'difftrans-lamp-sheet',
  purpose: 'A translucent sheet between the camera and a lamp, over a floor: transmitted lamp light, floor bounce on both sides of the sheet; pbrt diffusetransmission is the reference (P2.29).',
  tier: 1,
  camera: { type: 'perspective', position: [0, 1.25, 4], target: [0, 0.8, 0], up: [0, 1, 0], yFovDeg: 40 },
  film: { width: 128, height: 96, filter: 'box' },
  integrator: { maxDepth: 6 },
  materials: {
    sheet: { type: 'openpbr', baseColor: [0.6, 0.55, 0.5], subsurfaceWeight: 0.5, subsurfaceColor: [0.95, 0.8, 0.6], geometryThinWalled: true, specularWeight: 0 },
    floor: { type: 'diffuse', reflectance: [0.6, 0.6, 0.6] },
    lamp: { type: 'black' },
  },
  meshes: [
    { name: 'floor', geometry: { type: 'quad', size: [10, 10] }, material: 'floor' },
    { name: 'sheet', geometry: { type: 'quad', size: [2, 1.5] }, material: 'sheet', transform: compose(translation(0, 0.95, 0), rotationX(Math.PI / 2)) },
    { name: 'lamp', geometry: { type: 'quad', size: [1.2, 0.8] }, material: 'lamp', transform: compose(translation(0, 0.95, -1.2), rotationX(Math.PI / 2)), emission: [10, 10, 10] },
  ],
};

/**
 * P2.29b (V640): the specular layer kept over the diffuse reflection + transmission. These scenes only mean something with `pt_dt_layer=1` (matrix `--extra pt_dt_layer=1`):
 * without it the layer is dropped (V495). No renderer has this BSDF, so the references are limits:
 *  - furnaces: R + T = 1 under a unit sky reads exactly 1 from both sides (closed form; the sphere compounds the energy over hundreds of bounces, so its interface is smooth);
 *  - `difftrans-layered-lamp-sheet-ior1`: interface IOR 1.0001 (F ~ 1e-9, no refraction gain), so the lobe is pbrt's `diffusetransmission` and the pbrt render of this scene is a
 *    reference for the integrator wiring (NEE, MIS and the sampler through a layered kind with a transmission lobe);
 *  - `difftrans-layered-lamp-sheet`: IOR 1.5, no reference (compare to `difftrans-lamp-sheet`, which drops the layer).
 */
const layeredSheet = (ior: number, roughness: number) => ({ ...sheetMaterial, specularWeight: 1, specularIor: ior, specularRoughness: roughness });

export const diffTransLayeredFurnaceSheet: SceneDesc = {
  ...diffTransFurnaceSheet,
  name: 'difftrans-layered-furnace-sheet',
  purpose: 'Diffuse-transmitting sheet under a dielectric interface (IOR 1.5, roughness 0.3) in a unit sky, R + T = 1: pixel = 1 (P2.29b, needs pt_dt_layer=1).',
  materials: { sheet: { type: 'openpbr', baseColor: [1, 1, 1], subsurfaceWeight: 0.35, subsurfaceColor: [1, 1, 1], geometryThinWalled: true, specularWeight: 1, specularIor: 1.5, specularRoughness: 0.3 } },
  // the interface table E(mu, r) and the lobe's own albedo differ by ~1% on the rough lobe at some angles (twin check: 1.0117 at mu 0.7)
  expected: { type: 'mean', value: [1, 1, 1], tolerance: 1.5e-2, pixelwise: false },
};

export const diffTransLayeredFurnaceSphere: SceneDesc = {
  ...diffTransFurnaceSphere,
  name: 'difftrans-layered-furnace-sphere',
  purpose: 'Closed sphere with a smooth dielectric interface (IOR 1.5) over reflectance 0.65 + transmittance 0.35 in a unit sky: every pixel is 1 (P2.29b, needs pt_dt_layer=1).',
  materials: { ball: { type: 'openpbr', baseColor: [1, 1, 1], subsurfaceWeight: 0.35, subsurfaceColor: [1, 1, 1], geometryThinWalled: true, specularWeight: 1, specularIor: 1.5, specularRoughness: 0 } },
  expected: { type: 'mean', value: [1, 1, 1], tolerance: 1e-2, pixelwise: false },
};

export const diffTransLayeredLampSheetIor1: SceneDesc = {
  ...diffTransLampSheet,
  name: 'difftrans-layered-lamp-sheet-ior1',
  purpose: 'difftrans-lamp-sheet with a specular layer of IOR 1.0001 over the sheet: the layer vanishes, so pbrt diffusetransmission is the reference for the layered code path (P2.29b, needs pt_dt_layer=1).',
  materials: { ...diffTransLampSheet.materials, sheet: layeredSheet(1.0001, 0.5) },
};

export const diffTransLayeredLampSheet: SceneDesc = {
  ...diffTransLampSheet,
  name: 'difftrans-layered-lamp-sheet',
  purpose: 'difftrans-lamp-sheet with a dielectric interface (IOR 1.5, roughness 0.3) over the diffuse reflection + transmission (P2.29b, needs pt_dt_layer=1; no reference).',
  materials: { ...diffTransLampSheet.materials, sheet: layeredSheet(1.5, 0.3) },
};

export const diffTransScenes: readonly SceneDesc[] = [diffTransFurnaceSheet, diffTransFurnaceSphere, diffTransLampSheet, diffTransLayeredFurnaceSheet, diffTransLayeredFurnaceSphere, diffTransLayeredLampSheetIor1, diffTransLayeredLampSheet];
