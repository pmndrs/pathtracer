import type { SceneDesc } from '../schema.ts';
import { envSphere } from '../tier0/env-sphere.ts';
import { ENV_FILE } from '../tier0/env-sky.ts';

/** A constant grey map (P2.8a): equirect 128 x 64, every texel `ENV_GREY_VALUE`; written by `generate-assets.ts`. */
export const ENV_GREY_FILE = 'generated/env-grey-128x64.pfm';
export const ENV_GREY_VALUE = 0.8;
export const ENV_GREY_WIDTH = 128;
export const ENV_GREY_HEIGHT = 64;

/** The sky map with every texel replaced by its Rec.709 luminance (grey): the same lookup / sampling problem as `env-sky` with no chromatic content (P2.8a). */
export const ENV_SKY_GREY_FILE = 'generated/env-sky-grey-512x256.pfm';

/** The rotation of `env-sphere-rot` (degrees about +Y, counter-clockwise seen from above): not a multiple of 90, so a swapped axis or a flipped sign shows. */
export const ENV_ROT_DEG = 137;

function plane(name: string, purpose: string, path: string): SceneDesc {
  return {
    version: 1,
    name,
    purpose,
    tier: 0,
    camera: { type: 'perspective', position: [0, 3, 5], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
    film: { width: 160, height: 120, filter: 'box' },
    integrator: { maxDepth: 2 },
    materials: { ground: { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] } },
    meshes: [{ name: 'ground', geometry: { type: 'quad', size: [400, 400] }, material: 'ground' }],
    environment: { type: 'hdri', path, scale: 1, rotationYDeg: 0 },
  };
}

/**
 * P2.8a leftovers (issue #54): attribution and convention checks for the environment map, correctness only.
 *  - `env-sphere-rot`: `env-sphere` with the map rotated by `ENV_ROT_DEG`; the first reference render with `rotationYDeg != 0` (Mitsuba `rotate y`, pbrt: the exporter bakes the rotation into the octahedral map).
 *  - `env-plane`: a large diffuse plane under the sky map (no occluder, one bounce is all there is): radiance = rho / pi times the cosine integral of the map.
 *  - `env-plane-skygrey`: the plane under the GREY version of the sky map (same structure, the sun included, no colour): an offset that stays here is the renderer's lookup / resample of a non-constant map, one that vanishes is its colour handling.
 *  - `env-plane-grey`: the same plane under a constant grey map: radiance = rho * `ENV_GREY_VALUE` = 0.4 exactly in every renderer, so any offset is the renderer's own (map lookup, octahedral resample, sampling), not the spectral uplift of a saturated sky.
 */
export const envCheckScenes: readonly SceneDesc[] = [
  {
    ...envSphere,
    name: 'env-sphere-rot',
    purpose: `env-sphere with the environment rotated ${ENV_ROT_DEG} degrees about +Y: a reference render with rotationYDeg != 0 (Mitsuba rotate y, pbrt baked octahedral), checking our rotation convention end to end (P2.8a).`,
    environment: { type: 'hdri', path: ENV_FILE, scale: 1, rotationYDeg: ENV_ROT_DEG },
  },
  plane('env-plane', 'A large diffuse plane (0.5) under the procedural sky map, nothing else: radiance is rho / pi times the cosine integral of the map (a CPU quadrature), so it separates the map lookup and its sampling from shading (P2.8a).', ENV_FILE),
  plane('env-plane-skygrey', 'A large diffuse plane (0.5) under the luminance-only (grey) version of the sky map: separates a renderer\'s lookup / resample of a non-constant map from its colour handling (P2.8a).', ENV_SKY_GREY_FILE),
  plane('env-plane-grey', 'A large diffuse plane (0.5) under a constant grey map (0.8): radiance is exactly 0.4 in every renderer; attributes the pbrt offset on env-plane to the saturated sky vs the renderer itself (P2.8a).', ENV_GREY_FILE),
];
