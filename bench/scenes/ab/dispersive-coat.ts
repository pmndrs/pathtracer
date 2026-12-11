import { translation } from '../geometry.ts';
import type { MaterialDesc, SceneDesc } from '../schema.ts';

/**
 * Dispersive coat (V630, DIVERGES V256): three spheres whose clear coat has a strong Cauchy dispersion (coat IOR 2.4, Abbe number 5: n runs 2.2..2.7 over the
 * visible range, F0 0.14..0.21), under a uniform white sky. Only the spectral mode with `spectral.dispersiveCoat` (`pt_spectral=coat`) tints the coat reflection
 * blue at grazing angles and yellow at normal incidence; plain spectral and RGB give a flat grey reflection at n_d. The pbrt export writes `spectrum eta` for the coat interface
 * (`coateddiffuse` / `coatedconductor` terminate the secondary wavelengths like pbrt's dielectric), so pbrt-v4 is the reference. Mitsuba has a scalar IOR: no reference there.
 *
 *  - left: smooth coat over a mid-grey diffuse base (`coateddiffuse`, interface eta spectrum),
 *  - middle: rough coat (0.3) over the same base,
 *  - right: smooth coat over a grey metal (`coatedconductor`, `interface.eta` spectrum).
 *
 * `dispersive-coat-off`: the same scene with the dispersion scale 0 (plain n = 2.4 coat): the spectral mode must reproduce the RGB render in the mean.
 */
const coated = (dispersion: number, extra: Partial<Extract<MaterialDesc, { type: 'openpbr' }>>): MaterialDesc => ({
  type: 'openpbr',
  baseColor: [0.5, 0.5, 0.5],
  specularRoughness: 0.5,
  coatWeight: 1,
  coatIor: 2.4,
  coatRoughness: 0,
  transmissionDispersionScale: dispersion,
  transmissionDispersionAbbeNumber: 5,
  ...extra,
});

const scene = (name: string, dispersion: number, purpose: string): SceneDesc => ({
  version: 1,
  name,
  purpose,
  tier: 1,
  camera: { type: 'perspective', position: [0, 0, 7], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
  film: { width: 384, height: 128, filter: 'box' },
  integrator: { maxDepth: 4 },
  materials: {
    smooth: coated(dispersion, {}),
    rough: coated(dispersion, { coatRoughness: 0.3 }),
    metal: coated(dispersion, { baseColor: [0.9, 0.9, 0.9], baseMetalness: 1, specularRoughness: 0.2 }),
  },
  meshes: [
    { name: 'left', geometry: { type: 'sphere', radius: 1, segments: 96, rings: 48 }, material: 'smooth', transform: translation(-2.4, 0, 0) },
    { name: 'middle', geometry: { type: 'sphere', radius: 1, segments: 96, rings: 48 }, material: 'rough' },
    { name: 'right', geometry: { type: 'sphere', radius: 1, segments: 96, rings: 48 }, material: 'metal', transform: translation(2.4, 0, 0) },
  ],
  environment: { type: 'uniform', radiance: [1, 1, 1] },
});

export const dispersiveCoat = scene('dispersive-coat', 1, 'Three spheres with a strongly dispersive clear coat (n_d 2.4, Abbe 5) under a uniform sky: the coat reflection is tinted per wavelength (V630). pbrt-v4 (spectral interface eta) is the reference.');
export const dispersiveCoatOff = scene('dispersive-coat-off', 0, 'The same spheres with a plain n = 2.4 coat: the spectral mode must match the RGB render in the mean (V630).');
export const dispersiveCoatScenes: readonly SceneDesc[] = [dispersiveCoat, dispersiveCoatOff];
