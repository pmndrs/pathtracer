import { compose, rotationX, translation } from '../geometry.ts';
import type { SceneDesc } from '../schema.ts';

/**
 * Alpha cards with a CONSTANT opacity (S12 / P1.4c5, no textures): `alphaMode` blend (stochastic pass-through: a hit is kept with probability `opacity`) and
 * `alphaMode` mask (a hard cutoff at 0.5: 0.3 is cut out, 0.5 and 0.7 are solid). Three scenes:
 *
 *  - `alpha-furnace`: six vertical cards (Lambert, albedo 0.5, both sides) under a uniform unit sky, nothing else. Camera and bounce rays. A card pixel is
 *    `a x 0.5 + (1 - a) x 1` for blend (0.85, 0.75, 0.65 for a = 0.3, 0.5, 0.7) and 1 / 0.5 / 0.5 for mask; background 1. (`alphaCardsExpected`).
 *  - `alpha-shadow`: six horizontal cards 0.6 m over a Lambert floor (albedo 0.8) under a sun straight down (irradiance pi: an unshadowed floor pixel is 0.8), black sky,
 *    `maxDepth` 1: shadow rays only. The floor below a card reads `0.8 (1 - a)` for blend and 0.8 / 0 / 0 for mask. The camera looks from the side at 34.5 degrees
 *    so its rays reach the floor under every card without crossing one.
 *  - `alpha-cards`: the same cards and floor under a slanted sun and a sky, `maxDepth` 4: camera, bounce and shadow rays together, for pbrt-v4 (`alpha`) and Mitsuba
 *    (`mask` BSDF on `volpath`) references. Cards are diffuse only so both renderers can draw them.
 *
 * Row 1 is blend (opacity 0.3, 0.5, 0.7 left to right), row 2 is mask with the same opacities (cutoff 0.5).
 */
const OPACITIES = [0.3, 0.5, 0.7] as const;
const CARD_ALBEDO = 0.5;
const FLOOR_ALBEDO = 0.8;

const card = (alphaMode: 'blend' | 'mask', geometryOpacity: number) => ({ type: 'openpbr' as const, baseColor: [CARD_ALBEDO, CARD_ALBEDO, CARD_ALBEDO] as [number, number, number], baseMetalness: 0, specularWeight: 0, alphaMode, alphaCutoff: 0.5, geometryOpacity, doubleSided: true });

const materials = (): NonNullable<SceneDesc['materials']> => {
  const m: Record<string, ReturnType<typeof card> | { type: 'diffuse'; reflectance: [number, number, number] }> = { floor: { type: 'diffuse', reflectance: [FLOOR_ALBEDO, FLOOR_ALBEDO, FLOOR_ALBEDO] } };
  for (const a of OPACITIES) {
    m[`blend${a}`] = card('blend', a);
    m[`mask${a}`] = card('mask', a);
  }
  return m;
};

/** Card centres (x, row) used by the three scenes; row 0 = blend, row 1 = mask. */
export const ALPHA_CARD_X = [-1.6, 0, 1.6] as const;
const cardName = (row: number, i: number): string => `${row === 0 ? 'blend' : 'mask'}${OPACITIES[i]}`;

/** Closed-form radiance of a card pixel in `alpha-furnace` (unit sky, card albedo 0.5). */
export function alphaFurnaceExpected(row: number, i: number): number {
  const a = OPACITIES[i]!;
  if (row === 0) return a * CARD_ALBEDO + (1 - a);
  return a < 0.5 ? 1 : CARD_ALBEDO;
}
/** Closed-form radiance of the floor under a card in `alpha-shadow` (sun irradiance pi, floor albedo 0.8, direct light only). */
export function alphaShadowExpected(row: number, i: number): number {
  const a = OPACITIES[i]!;
  if (row === 0) return FLOOR_ALBEDO * (1 - a);
  return a < 0.5 ? FLOOR_ALBEDO : 0;
}

function furnace(): SceneDesc {
  const meshes: SceneDesc['meshes'] = [];
  for (let row = 0; row < 2; row++) {
    for (let i = 0; i < 3; i++) meshes.push({ name: `card-${row}-${i}`, geometry: { type: 'quad', size: [1.2, 1.2] }, material: cardName(row, i), transform: compose(translation(ALPHA_CARD_X[i]!, row === 0 ? 0.9 : -0.9, 0), rotationX(Math.PI / 2)) });
  }
  return {
    version: 1,
    name: 'alpha-furnace',
    purpose: 'S12: six constant-opacity cards (blend and mask rows, opacity 0.3 / 0.5 / 0.7) under a uniform unit sky. Closed form per card: blend a x 0.5 + (1 - a), mask 1 or 0.5. Camera and bounce rays.',
    tier: 1,
    camera: { type: 'perspective', position: [0, 0, 12], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 20 },
    film: { width: 320, height: 240, filter: 'box' },
    integrator: { maxDepth: 4 },
    materials: materials(),
    meshes,
    lights: [],
    environment: { type: 'uniform', radiance: [1, 1, 1] },
  };
}

function floorScene(name: string, purpose: string, maxDepth: number, light: SceneDesc['lights'], environment: SceneDesc['environment']): SceneDesc {
  const meshes: SceneDesc['meshes'] = [{ name: 'floor', geometry: { type: 'quad', size: [20, 20] }, material: 'floor' }];
  for (let row = 0; row < 2; row++) {
    for (let i = 0; i < 3; i++) meshes.push({ name: `card-${row}-${i}`, geometry: { type: 'quad', size: [1, 1] }, material: cardName(row, i), transform: translation(ALPHA_CARD_X[i]!, 0.6, row === 0 ? -0.8 : 0.8) });
  }
  return {
    version: 1,
    name,
    purpose,
    tier: 1,
    camera: { type: 'perspective', position: [0, 5.5, 8], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 30 },
    film: { width: 320, height: 240, filter: 'box' },
    integrator: { maxDepth },
    materials: materials(),
    meshes,
    lights: light,
    environment,
  };
}

export const alphaFurnace: SceneDesc = furnace();
export const alphaShadow: SceneDesc = floorScene('alpha-shadow', 'S12: six constant-opacity cards 0.6 m over a floor under a sun straight down (irradiance pi), black sky, maxDepth 1: shadow rays only. Floor under a card: 0.8 (1 - a) for blend, 0.8 / 0 / 0 for mask.', 1, [{ type: 'directional', direction: [0, -1, 0], irradiance: [Math.PI, Math.PI, Math.PI] }], { type: 'uniform', radiance: [0, 0, 0] });
export const alphaCards: SceneDesc = floorScene('alpha-cards', 'S12: the alpha-shadow cards under a slanted sun and a uniform sky, maxDepth 4: camera, bounce and shadow rays through constant-opacity blend and mask cards. pbrt alpha and Mitsuba mask references.', 4, [{ type: 'directional', direction: [-0.45, -0.8, -0.35], irradiance: [3.2, 3.0, 2.7] }], { type: 'uniform', radiance: [0.45, 0.5, 0.6] });
export const alphaCardScenes: readonly SceneDesc[] = [alphaFurnace, alphaShadow, alphaCards];
