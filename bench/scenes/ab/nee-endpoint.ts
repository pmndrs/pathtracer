import type { SceneDesc } from '../schema.ts';
import { compose, rotationX, translation } from '../geometry.ts';

/**
 * `nee-far-emitter` (V355, issue #12): the light-sample END POINT probe. A 2 km emissive ground (two triangles, vertices 1 km from the origin,
 * L = 1, one-sided, facing up) lights a 20 m plate hanging 2 m over it, facing down; a 4 m black plate floats 1 m over the ground and shadows
 * part of it. The camera sits between the two (y = 1.5, beside the occluder) and looks up at the lit plate. Direct light only (maxDepth 1), NEE:
 * every shadow ray ends on a point of the ground far from its triangle's vertices, so an end point offset that is smaller than the walk's triangle
 * test error stops the ray short of the emitter (the occluder-free pixel reads shadowed) or lets it pass through. Unoccluded pixel = rho L = 0.5
 * (the ground fills the hemisphere but for the horizon 1 km away at 2 m height).
 */
const down = (x: number, h: number) => compose(translation(x, h, 0), rotationX(Math.PI));

export const neeFarEmitter: SceneDesc = {
  version: 1,
  name: 'nee-far-emitter',
  purpose: 'Emissive 2 km ground (L = 1) under a 20 m diffuse plate (rho 0.5) at 2 m, a 4 m black plate at 1 m shadows part of it: NEE shadow rays end on far points of a big triangle (V355, issue #12).',
  tier: 1,
  camera: { type: 'perspective', position: [0, 1.5, 3.5], target: [0, 2, 0], up: [0, 1, 0], yFovDeg: 50 },
  film: { width: 128, height: 128, filter: 'box' },
  integrator: { maxDepth: 1 },
  materials: {
    plate: { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] },
    black: { type: 'diffuse', reflectance: [0, 0, 0] },
    emitterBack: { type: 'black' },
  },
  meshes: [
    { name: 'ground', geometry: { type: 'quad', size: [2000, 2000] }, material: 'emitterBack', emission: [1, 1, 1] },
    { name: 'plate', geometry: { type: 'quad', size: [20, 20] }, material: 'plate', transform: down(0, 2) },
    { name: 'occluder', geometry: { type: 'quad', size: [4, 4] }, material: 'black', transform: translation(0, 1, 0) },
  ],
  lights: [],
};

export const neeEndpointScenes: readonly SceneDesc[] = [neeFarEmitter];
