import type { SceneDesc } from '../schema.ts';

/**
 * Sponza (Khronos glTF-Sample-Assets, Crytek/Cryengine licence, git-ignored download: see bench/assets/MANIFEST.json)
 * with EVERY material replaced by one grey Lambertian (reflectance 0.5). No textures and no alpha cutouts: the three
 * MASK-mode foliage materials of the original (plants, chains) therefore render as SOLID quads in every renderer, which
 * is what makes pbrt-v4, Mitsuba and the web renderers see exactly the same thing. The loader (scenes/gltf-loader.ts)
 * bakes node transforms, un-welds and uses flat geometric normals, so there is no shading-normal ambiguity either.
 *
 * Lighting: a sun (directional, travel direction `SUN_DIRECTION`, angular radius = the real sun's 0.265 deg; pbrt and
 * Mitsuba treat it as a delta direction) plus a uniform sky of constant radiance so the interior gets real indirect light.
 * Values were chosen so the image mean is ~0.25 (target 0.2-0.5): sun irradiance 50 W/m² (a sunlit floor patch reads
 * 0.5/pi*50*cos ~ 7), sky radiance ~2.4 (open-roof-lit surfaces ~ 1-2), so sun, sky and interior bounce all matter.
 * Camera: the classic view down the atrium from inside its west end (x = -8; the end wall is at x = -11.4), eye
 * height 1.7 m, looking toward +X, 60 deg vertical FOV.
 */
export const SPONZA_GLTF = { path: 'downloads/sponza/Sponza.gltf', sha256: '646c10cbc8fab990ca29f363e90e2d65155f3a3569506852eb1434a9465b9501' } as const;

const sunDir = ((): [number, number, number] => {
  const v = [0.3, -0.8, 0.4];
  const l = Math.hypot(v[0]!, v[1]!, v[2]!);
  return [v[0]! / l, v[1]! / l, v[2]! / l];
})();
/** Direction the sunlight TRAVELS (toward the scene), unit length. */
export const SPONZA_SUN_DIRECTION = sunDir;

export const sponzaWhite: SceneDesc = {
  version: 1,
  name: 'sponza-white',
  purpose: 'Sponza atrium, one grey Lambertian (0.5) for every surface, sun + uniform sky: real indirect lighting on 262k triangles, identical in pbrt-v4, Mitsuba and the web renderers (quality + speed tier).',
  tier: 2,
  camera: { type: 'perspective', position: [-8, 1.7, 0], target: [10, 2.6, 0], up: [0, 1, 0], yFovDeg: 60 },
  film: { width: 1280, height: 720, filter: 'box' },
  integrator: { maxDepth: 8, rrStartDepth: 4 },
  materials: { grey: { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] } },
  meshes: [{ name: 'sponza', geometry: { type: 'file', path: SPONZA_GLTF.path, format: 'gltf', sha256: SPONZA_GLTF.sha256 }, material: 'grey' }],
  lights: [{ type: 'directional', direction: sunDir, irradiance: [50, 46, 40], angularRadius: 0.00465 }],
  environment: { type: 'uniform', radiance: [2.0, 2.3, 3.0] },
};

/**
 * sponza-white under VkNRC's fixed lighting (track N, N6.2 / WN6): the same geometry, material and camera, lit only by a constant white
 * sky of radiance 10 (no sun), at most 7 scattering vertices (VkNRC traces 8 hits and the 8th only adds emission) and no Russian
 * roulette, so our NRC pages and the native VkNRC baseline (bench/exporters/obj.ts writes its OBJ) render the same image. VkNRC has no
 * NEE; ours samples the sky with MIS, which changes the noise, not the expectation. Its own references are git-ignored like the others
 * (`node bench/references/render.ts --scenes sponza-white-vknrc`).
 */
export const sponzaWhiteVknrc: SceneDesc = {
  ...sponzaWhite,
  name: 'sponza-white-vknrc',
  purpose: 'sponza-white lit like VkNRC (constant sky 10, no sun, 7 scattering vertices, no RR): the like-for-like scene for the native NRC baseline (N6.2).',
  integrator: { maxDepth: 7 },
  lights: [],
  environment: { type: 'uniform', radiance: [10, 10, 10] },
};

/**
 * Ambient-occlusion-like Sponza (P0.24): white diffuse (reflectance 0.8 so the paths stay short), no sun, no lamps, a uniform white
 * sky of radiance 1, at most 2 scattering vertices and no Russian roulette. A pixel is the sky seen through the occlusion of the
 * first bounce plus one bounce of interreflection, so a short sample budget already resolves it: the scene where "time to 1e-2"
 * is not dominated by the sun/indirect noise of `sponza-white`. Identical geometry and camera, so every renderer sees the
 * same thing; references are git-ignored like the others (`node bench/references/render.ts --scenes sponza-white-ao`).
 */
export const sponzaWhiteAo: SceneDesc = {
  ...sponzaWhite,
  name: 'sponza-white-ao',
  purpose: 'sponza-white as an ambient-occlusion-like probe: white diffuse (0.8), uniform white sky only, 2 scattering vertices, no RR (P0.24).',
  integrator: { maxDepth: 2 },
  materials: { white: { type: 'diffuse', reflectance: [0.8, 0.8, 0.8] } },
  meshes: [{ name: 'sponza', geometry: { type: 'file', path: SPONZA_GLTF.path, format: 'gltf', sha256: SPONZA_GLTF.sha256 }, material: 'white' }],
  lights: [],
  environment: { type: 'uniform', radiance: [1, 1, 1] },
};
