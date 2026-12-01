import type { SceneDesc } from '../schema.ts';
import { compose, rotationX, rotationZ, translation } from '../geometry.ts';

/**
 * `tex-emitter` (P1.4c6): a textured emissive quad over a diffuse floor, for NEE of textured emitters (`pt_tex_emitters=off|uniform|luminance`, V490-V494).
 * The lamp is a 1.2 m quad at y = 1 facing down, its emission a 4 x 4 checker of near-white and near-black cells (linear ratio ~110) with a coloured marker
 * cell, so most of its power sits in half of the cells and a uniform pick wastes half its samples. The floor is a Lambertian plane (reflectance 0.5);
 * the camera looks straight down at a patch beside the lamp, so the lamp's black back is out of view and `maxDepth` 1 (direct lighting only) has a
 * closed form per pixel: radiance = rho / pi * integral of L(uv) cos cos / r^2 dA (`bench/pages/tex-emitter-check.ts`, a CPU quadrature of the lamp's own
 * triangles and texels). `tex-emitter-d3` (maxDepth 3) adds a white wall beside the patch (x = 2.6, out of view) that the lamp lights, so the floor also gets a
 * bounce: textured-emitter NEE and MIS at a second vertex, for the mode agreement and the pbrt / Mitsuba comparison (a bare floor has no inter-reflection).
 */
function texEmitter(name: string, purpose: string, maxDepth: number, wall = false): SceneDesc {
  return {
    version: 1,
    name,
    purpose,
    tier: 1,
    camera: { type: 'perspective', position: [1.2, 3, 0], target: [1.2, 0, 0], up: [0, 0, -1], yFovDeg: 28 },
    film: { width: 128, height: 128, filter: 'box' },
    integrator: { maxDepth },
    textures: {
      lamp: { generator: 'checker', cells: 4, a: [255, 255, 255], b: [24, 24, 24], marker: [255, 96, 16], width: 64, height: 64, colorSpace: 'srgb' },
    },
    materials: {
      floor: { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] },
      ...(wall ? { wall: { type: 'diffuse' as const, reflectance: [0.8, 0.8, 0.8] as [number, number, number] } } : {}),
      lamp: { type: 'openpbr', baseColor: [0, 0, 0], baseWeight: 0, specularWeight: 0, emissionColor: [1, 1, 1], emissionLuminance: 12, emissiveTexture: 'lamp' },
    },
    meshes: [
      { name: 'floor', geometry: { type: 'quad', size: [8, 8] }, material: 'floor' },
      { name: 'lamp', geometry: { type: 'quad', size: [1.2, 1.2] }, material: 'lamp', uv: {}, transform: compose(translation(0, 1, 0), rotationX(Math.PI)) },
      ...(wall ? [{ name: 'wall', geometry: { type: 'quad' as const, size: [3, 8] as [number, number] }, material: 'wall', transform: compose(translation(2.6, 1.5, 0), rotationZ(Math.PI / 2)) }] : []),
    ],
  };
}

export const texEmitterScenes: readonly SceneDesc[] = [
  texEmitter('tex-emitter', 'Textured emissive quad (checker, ~110:1 luminance) over a diffuse floor, direct lighting only: closed-form quadrature per pixel. NEE of textured emitters (P1.4c6, V490-V494).', 1),
  texEmitter('tex-emitter-d3', 'tex-emitter with maxDepth 3 and a white wall beside the patch: the floor gets a bounce off the wall, so the textured lamp is also met at a second vertex (mode agreement, pbrt / Mitsuba comparison).', 3, true),
];
