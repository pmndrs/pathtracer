import { compose, rotationX, translation } from '../geometry.ts';
import type { SceneDesc } from '../schema.ts';

/**
 * Fractional OpenPBR layer weights (V610): scenes whose materials have `coat_weight` / `transmission_weight` strictly between 0 and 1, which the 0.5 threshold
 * cannot render (0.3 read as no coat, 0.7 as a full one). The exporters write them as `mix` (pbrt, picks material[1] with probability `amount`, hash-based per
 * shading point) and `blendbsdf` (Mitsuba, linear), so both references are the linear blend; ours needs `pt_weight_blend=stochastic`. Small films, so the native
 * references take seconds.
 *
 *  - `wblend-coat`: a sphere with a diffuse base (0.6, 0.3, 0.2) and a coat of weight 0.3 (clear, ior 1.5, roughness 0.1) under a uniform unit sky.
 *  - `wblend-glass`: a rough glass sphere (ior 1.5, roughness 0.1) of transmission weight 0.6 over a grey (0.4) opaque base, same sky.
 *  - `wblend-sheet`: the thin-walled sheet of `openpbr-thin-sheet` with transmission weight 0.4: pixel = 0.4 T' L, where an opaque sheet reflects the black sky.
 */
const SKY = { type: 'uniform' as const, radiance: [1, 1, 1] as const };
const BALL_CAMERA = { type: 'perspective' as const, position: [0, 0, 4] as const, target: [0, 0, 0] as const, up: [0, 1, 0] as const, yFovDeg: 30 };
const facingCamera = (z: number) => compose(translation(0, 0, z), rotationX(Math.PI / 2));
const LB = [1, 0.5, 0.25] as const;
const R = ((1.5 - 1) / (1.5 + 1)) ** 2;
const T_THIN = (1 - R) / (1 + R);
const ball = (name: string, purpose: string, material: object): SceneDesc => ({
  version: 1,
  name,
  purpose,
  tier: 1,
  camera: BALL_CAMERA,
  film: { width: 64, height: 64, filter: 'box' },
  integrator: { maxDepth: 8 },
  materials: { m: { type: 'openpbr', ...material } as never },
  meshes: [{ name: 'ball', geometry: { type: 'sphere', radius: 1, segments: 96, rings: 48 }, material: 'm' }],
  environment: SKY,
});

export const wblendCoat = ball('wblend-coat', 'Diffuse sphere with a coat of weight 0.3 under a unit sky: the linear blend of the plain and the coated sphere (V610).', {
  baseColor: [0.6, 0.3, 0.2], specularRoughness: 0.4, specularWeight: 0, coatWeight: 0.3, coatRoughness: 0.1, coatIor: 1.5,
});

export const wblendGlass = ball('wblend-glass', 'Rough glass sphere of transmission weight 0.6 over a grey opaque base under a unit sky: the linear blend of the opaque and the glass sphere (V610).', {
  baseColor: [0.4, 0.4, 0.4], specularRoughness: 0.1, specularIor: 1.5, transmissionWeight: 0.6,
});

export const wblendSheet: SceneDesc = {
  version: 1,
  name: 'wblend-sheet',
  purpose: "Thin-walled sheet of transmission weight 0.4 over an emitter at normal incidence: pixel = 0.4 T' L (V610).",
  tier: 1,
  camera: { type: 'perspective', position: [0, 0, 5], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 1 },
  film: { width: 16, height: 16, filter: 'box' },
  integrator: { maxDepth: 8 },
  materials: { sheet: { type: 'openpbr', baseColor: [1, 1, 1], transmissionWeight: 0.4, geometryThinWalled: true, specularRoughness: 0, specularIor: 1.5 }, back: { type: 'black' } },
  meshes: [
    { name: 'sheet', geometry: { type: 'quad', size: [4, 4] }, material: 'sheet', transform: facingCamera(0) },
    { name: 'emitter', geometry: { type: 'quad', size: [8, 8] }, material: 'back', transform: facingCamera(-1), emission: LB },
  ],
  expected: { type: 'mean', value: [LB[0] * 0.4 * T_THIN, LB[1] * 0.4 * T_THIN, LB[2] * 0.4 * T_THIN], tolerance: 0.004 },
};

export const weightBlendScenes: readonly SceneDesc[] = [wblendCoat, wblendGlass, wblendSheet];
