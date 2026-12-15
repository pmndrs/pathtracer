import type { OpenPbrParams, SceneDesc } from '../schema.ts';

/**
 * S12 (issue #52, V840-V842): materials the scene copy stores and the kernel now renders behind options (all off by default): `base_diffuse_roughness` (EON, `pt_diffuse_roughness=1`), `coat_color`
 * (`pt_coat_color=1`) and the metal's F82 tint `specular_color` (`pt_f82=1`). Every scene is a unit sphere under a unit sky with one scattering vertex (maxDepth 1), so the image is the
 * directional albedo of the lobe against the view angle (the same set-up as `--page lobe-oracle`, which checks the GPU kernel against the TypeScript twin).
 *
 *  - `s12-f82-copper-sphere` / `s12-f82-neutral-sphere`: a rough copper-coloured metal with and without an F82 tint. pbrt and Mitsuba have no F82 metal: their exporters write the conductor whose exact Fresnel
 *    hits F0 and the tinted F82 value (`f82MetalEtaK`), so the references carry the curve to ~0.02 (the model and the exact curve differ between the anchors). The neutral one (tint 1) is the
 *    Schlick-vs-exact baseline of the same comparison. Needs `pt_f82=1`; without it our metal is the reflectance conductor and ignores the tint.
 *  - `s12-eon-sphere`, `s12-eon-furnace`: EON diffuse roughness. No pbrt / Mitsuba model (their only rough diffuse is Mitsuba's Oren-Nayar without the energy compensation: not this lobe); the furnace is 1 by
 *    construction (`expected`), Blender Cycles' EON is the independent reference (`bench/references/blender-s12.py`, `bench/s12-blender-compare.ts`). Needs `pt_diffuse_roughness=1`.
 *  - `s12-coat-colour-sphere`: a tinted coat over a diffuse base. No pbrt / Mitsuba equivalent (their coats are clear); Cycles' coat tint is the reference. Needs `pt_coat_color=1` and `pt_albedo_base=openpbr`
 *    to compare with Cycles (its coat follows the specification's albedo scaling, not pbrt's walk).
 */
function sphere(name: string, purpose: string, material: OpenPbrParams, extra: Partial<SceneDesc> = {}): SceneDesc {
  return {
    version: 1,
    name,
    purpose,
    tier: 1,
    camera: { type: 'perspective', position: [0, 0, 4], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
    film: { width: 96, height: 96, filter: 'box' },
    integrator: { maxDepth: 1 },
    materials: { m: { type: 'openpbr', ...material } },
    meshes: [{ name: 'ball', geometry: { type: 'sphere', radius: 1, segments: 128, rings: 64 }, material: 'm' }],
    environment: { type: 'uniform', radiance: [1, 1, 1] },
    ...extra,
  };
}

const COPPER: OpenPbrParams = { baseColor: [0.95, 0.64, 0.54], baseMetalness: 1, specularRoughness: 0.55 };

export const materialLobeScenes: readonly SceneDesc[] = [
  sphere('s12-f82-copper-sphere', 'Rough copper-coloured metal with an F82 tint (0.95, 0.75, 0.7) under a unit sky: pixel = the metal\'s directional albedo (S12, needs pt_f82=1; pbrt / Mitsuba get the fitted conductor).', { ...COPPER, specularColor: [0.95, 0.75, 0.7] }),
  sphere('s12-f82-neutral-sphere', 'The same metal with tint 1 (Schlick between F0 and 1): the baseline of the F82 comparison (S12, needs pt_f82=1).', COPPER),
  sphere('s12-eon-sphere', 'Diffuse sphere (0.8, 0.5, 0.2) with base_diffuse_roughness 1 under a unit sky (S12, needs pt_diffuse_roughness=1; Blender Cycles is the reference).', { baseColor: [0.8, 0.5, 0.2], specularWeight: 0, baseDiffuseRoughness: 1 }),
  sphere('s12-eon-furnace', 'White diffuse sphere with base_diffuse_roughness 1 under a unit sky: EON is energy preserving, every pixel is 1 (S12, needs pt_diffuse_roughness=1).', { baseColor: [1, 1, 1], specularWeight: 0, baseDiffuseRoughness: 1 }, { expected: { type: 'mean', value: [1, 1, 1], tolerance: 5e-3, pixelwise: false } }),
  sphere('s12-coat-colour-sphere', 'Grey diffuse base under a rough coat tinted (0.9, 0.3, 0.1) in a unit sky (S12, needs pt_coat_color=1 pt_albedo_base=openpbr to compare with Cycles).', { baseColor: [0.8, 0.8, 0.8], specularWeight: 0, coatWeight: 1, coatRoughness: 0.4, coatColor: [0.9, 0.3, 0.1] }),
];
