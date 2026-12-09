import type { MeshDesc, SceneDesc } from '../schema.ts';
import { compose, rotationX, rotationZ, translation } from '../geometry.ts';
import { foliageMask } from './foliage-mask.ts';

/**
 * Real-time gate scenes (R8, docs/internal/design/realtime.md section 6). Procedural, 16:9 films so `realtime-pipeline res=WxH` applies; no pbrt / Mitsuba
 * references (the real-time pages render their own at the chain's path length). Together with `sponza-white` / `sponza-glossy` they cover the gate list:
 *  - `rt-gate-foliage`   alpha-heavy: foliage-mask's 36 cutout cards, 16:9.
 *  - `rt-gate-lamp`      dynamic light: a closed room lit ONLY by two quad lamps (no sky), so the image is linear in the two lamp scales and the
 *                        truth of any lamp state is `kA * image(A alone) + kB * image(B alone)` (two references serve every frame of a switch / fade).
 *                        Also holds a movable box (`mover`, the object-motion cases) and a sphere.
 *  - `rt-gate-open`      open world: 4 km ground, sun + sky, 60 trees and 8 towers at 15-900 m (far plane past the chain's 200 m default).
 *  - `rt-gate-thin`      thin geometry: a fence of ~1 px bars and a wire in front of a lit wall, sun + sky.
 */

const grey = (v: number) => ({ type: 'diffuse', reflectance: [v, v, v] }) as const;

/** The lamp room's meshes: walls grey 0.6, lamp A at x = -1.5 and lamp B at x = +1.5 on the ceiling, pointing down. */
function lampRoomMeshes(): MeshDesc[] {
  const wall = (name: string, transform: number[], size: [number, number]): MeshDesc => ({ name, geometry: { type: 'quad', size }, material: 'wall', transform });
  const lamp = (name: string, x: number): MeshDesc => ({ name, geometry: { type: 'quad', size: [0.8, 0.8] }, material: name === 'lampA' ? 'lampA' : 'lampB', transform: compose(translation(x, 2.98, 0), rotationX(Math.PI)), emission: [40, 40, 40] });
  return [
    { name: 'floor', geometry: { type: 'quad', size: [6, 6] }, material: 'floor' },
    wall('ceiling', compose(translation(0, 3, 0), rotationX(Math.PI)), [6, 6]),
    wall('back', compose(translation(0, 1.5, -3), rotationX(Math.PI / 2)), [6, 3]),
    wall('front', compose(translation(0, 1.5, 3), rotationX(-Math.PI / 2)), [6, 3]),
    wall('left', compose(translation(-3, 1.5, 0), rotationZ(-Math.PI / 2)), [3, 6]),
    wall('right', compose(translation(3, 1.5, 0), rotationZ(Math.PI / 2)), [3, 6]),
    { name: 'sphere', geometry: { type: 'sphere', radius: 0.5, segments: 48, rings: 24 }, material: 'ball', transform: translation(1.1, 0.5, -1.2) },
    { name: 'mover', geometry: { type: 'box', size: [0.7, 0.9, 0.7] }, material: 'box', transform: translation(-1.2, 0.45, -0.8) },
    lamp('lampA', -1.5),
    lamp('lampB', 1.5),
  ];
}

export const rtGateLamp: SceneDesc = {
  version: 1,
  name: 'rt-gate-lamp',
  purpose: 'Real-time gate (R8): a closed room lit only by two ceiling lamps (no sky), image linear in the lamp scales; a movable box and a sphere. Dynamic-light / animated-emissive / object-motion cases.',
  tier: 2,
  camera: { type: 'perspective', position: [0, 1.5, 2.7], target: [0, 1.1, -3], up: [0, 1, 0], yFovDeg: 62 },
  film: { width: 960, height: 540, filter: 'box' },
  integrator: { maxDepth: 2 },
  materials: { wall: grey(0.6), floor: { type: 'diffuse', reflectance: [0.55, 0.5, 0.42] }, ball: { type: 'diffuse', reflectance: [0.7, 0.3, 0.25] }, box: { type: 'diffuse', reflectance: [0.3, 0.45, 0.7] }, lampA: { type: 'black' }, lampB: { type: 'black' } },
  meshes: lampRoomMeshes(),
  lights: [],
};

export const rtGateFoliage: SceneDesc = {
  ...foliageMask,
  name: 'rt-gate-foliage',
  purpose: 'Real-time gate (R8): foliage-mask (36 overlapping alpha-MASK cutout cards over a ground, sun + sky) on a 16:9 film.',
  film: { width: 960, height: 540, filter: 'box' },
};

/** Deterministic hash in [0, 1). */
const h01 = (i: number, k: number): number => ((((i * 2654435761 + k * 40503 + 12345) >>> 0) % 10007) / 10007);

function openMeshes(): MeshDesc[] {
  const meshes: MeshDesc[] = [{ name: 'ground', geometry: { type: 'quad', size: [4000, 4000] }, material: 'ground' }];
  for (let i = 0; i < 60; i++) {
    // distance 15..400 m (log-uniform), angle within +-50 degrees of the -Z view direction
    const d = 15 * Math.pow(400 / 15, h01(i, 1));
    const a = (h01(i, 2) - 0.5) * 2 * ((50 * Math.PI) / 180);
    const x = d * Math.sin(a);
    const z = -d * Math.cos(a);
    const crown = 1.6 + 2.4 * h01(i, 3);
    meshes.push({ name: `trunk${i}`, geometry: { type: 'box', size: [0.5, 3 + crown, 0.5] }, material: 'bark', transform: translation(x, (3 + crown) / 2, z) });
    meshes.push({ name: `crown${i}`, geometry: { type: 'sphere', radius: crown, segments: 20, rings: 10 }, material: 'leaf', transform: translation(x, 3 + crown * 1.1, z) });
  }
  for (let i = 0; i < 8; i++) {
    const d = 200 + 700 * h01(i, 7);
    const a = (h01(i, 8) - 0.5) * 2 * ((60 * Math.PI) / 180);
    const w = 20 + 40 * h01(i, 9);
    const hgt = 30 + 90 * h01(i, 10);
    meshes.push({ name: `tower${i}`, geometry: { type: 'box', size: [w, hgt, w] }, material: 'tower', transform: translation(d * Math.sin(a), hgt / 2, -d * Math.cos(a)) });
  }
  return meshes;
}

export const rtGateOpen: SceneDesc = {
  version: 1,
  name: 'rt-gate-open',
  purpose: 'Real-time gate (R8): open world, a 4 km ground with 60 trees (15-400 m) and 8 towers (to 900 m) under a sun and a sky; the scene reaches past the chain default far plane (200 m).',
  tier: 2,
  camera: { type: 'perspective', position: [0, 1.7, 0], target: [0, 2.4, -100], up: [0, 1, 0], yFovDeg: 60 },
  film: { width: 960, height: 540, filter: 'box' },
  integrator: { maxDepth: 2 },
  materials: { ground: { type: 'diffuse', reflectance: [0.25, 0.32, 0.18] }, bark: { type: 'diffuse', reflectance: [0.3, 0.2, 0.12] }, leaf: { type: 'diffuse', reflectance: [0.12, 0.3, 0.1] }, tower: grey(0.5) },
  meshes: openMeshes(),
  lights: [{ type: 'directional', direction: [-0.35, -0.7, -0.45], irradiance: [60, 56, 48], angularRadius: 0.00465 }],
  environment: { type: 'uniform', radiance: [1.6, 2.0, 2.8] },
};

function thinMeshes(): MeshDesc[] {
  const meshes: MeshDesc[] = [
    { name: 'floor', geometry: { type: 'quad', size: [40, 40] }, material: 'floor' },
    { name: 'wall', geometry: { type: 'quad', size: [14, 8] }, material: 'wall', transform: compose(translation(0, 3, -7), rotationX(Math.PI / 2)) },
  ];
  // 40 vertical bars 12 mm wide every 0.1 m at z = -3, and two thin wires across them (8 mm): about one pixel at 480 x 270.
  for (let i = 0; i < 40; i++) meshes.push({ name: `bar${i}`, geometry: { type: 'box', size: [0.012, 2.4, 0.012] }, material: 'bar', transform: translation(-2 + 0.1 * i + 0.05, 1.2, -3) });
  meshes.push({ name: 'wire1', geometry: { type: 'box', size: [4.2, 0.008, 0.008] }, material: 'bar', transform: translation(0, 0.8, -2.9) });
  meshes.push({ name: 'wire2', geometry: { type: 'box', size: [4.2, 0.008, 0.008] }, material: 'bar', transform: translation(0, 1.6, -2.9) });
  return meshes;
}

export const rtGateThin: SceneDesc = {
  version: 1,
  name: 'rt-gate-thin',
  purpose: 'Real-time gate (R8): a fence of 12 mm bars and two 8 mm wires 5 m from the camera (about one pixel at 480 x 270) in front of a lit wall, sun + sky: thin geometry and shadows.',
  tier: 2,
  camera: { type: 'perspective', position: [0, 1.2, 2], target: [0, 1.2, -6], up: [0, 1, 0], yFovDeg: 40 },
  film: { width: 960, height: 540, filter: 'box' },
  integrator: { maxDepth: 2 },
  materials: { floor: grey(0.45), wall: { type: 'diffuse', reflectance: [0.75, 0.7, 0.6] }, bar: { type: 'diffuse', reflectance: [0.15, 0.15, 0.17] } },
  meshes: thinMeshes(),
  lights: [{ type: 'directional', direction: [0.5, -0.55, -0.67], irradiance: [45, 42, 36], angularRadius: 0.00465 }],
  environment: { type: 'uniform', radiance: [1.2, 1.4, 1.8] },
};

export const realtimeGateScenes: readonly SceneDesc[] = [rtGateLamp, rtGateFoliage, rtGateOpen, rtGateThin];
