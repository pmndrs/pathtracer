import type { MeshDesc, SceneDesc } from '../schema.ts';
import { sponzaWhite } from './sponza-white.ts';

/**
 * many-lamps-interior (R5, light grid A/B): sponza-white lit by 64 small one-sided quad lamps (0.14 m, facing down) in two rows along the arcades
 * (z = -3.6 and +3.6, 32 per row from x = -9 to 9, y = 2.4 m), four emission levels interleaved. Unlike `sponza-lamps` (a 16 x 4 block over the nave) the lamps
 * hug the walls and columns, so which lamps matter for a shading point changes quickly with position and with occlusion by the columns: a per-cell light
 * table has something to win over a global power pick. No sun, a weak uniform sky, direct + indirect light (the scene's own depth). No native reference:
 * compare with our own high-spp alias render.
 */
const LEVELS = [60, 120, 240, 480];
const PER_ROW = 32;
export const MANY_LAMPS_INTERIOR = PER_ROW * 2;

function lamps(): MeshDesc[] {
  const groups: { x: number; z: number }[][] = LEVELS.map(() => []);
  for (let i = 0; i < PER_ROW; i++)
    for (const [row, z] of [-3.6, 3.6].entries()) groups[(i * 3 + row * 5 + ((i * (row + 1)) % 3)) % LEVELS.length]!.push({ x: -9 + ((i + 0.5) * 18) / PER_ROW, z });
  const h = 0.07;
  const y = 2.4;
  return groups.map((group, level) => {
    const positions: number[] = [];
    const indices: number[] = [];
    const normals: number[] = [];
    for (const lamp of group) {
      const base = positions.length / 3;
      positions.push(lamp.x - h, y, lamp.z - h, lamp.x + h, y, lamp.z - h, lamp.x + h, y, lamp.z + h, lamp.x - h, y, lamp.z + h);
      for (let k = 0; k < 4; k++) normals.push(0, -1, 0);
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    const e = LEVELS[level] as number;
    return { name: `lamps-${e}`, geometry: { type: 'triangles', positions, indices, normals }, material: 'lightBack', emission: [e, e, e] } as MeshDesc;
  });
}

export const manyLampsInterior: SceneDesc = {
  ...sponzaWhite,
  name: 'many-lamps-interior',
  purpose: `sponza-white lit by ${MANY_LAMPS_INTERIOR} small ceiling lamps along the arcades in four power levels (no sun, weak sky): many-light NEE with a light grid / alias / tree selection (R5). No native reference.`,
  materials: { ...sponzaWhite.materials, lightBack: { type: 'black' } },
  meshes: [...sponzaWhite.meshes, ...lamps()],
  lights: [],
  environment: { type: 'uniform', radiance: [0.1, 0.11, 0.14] },
};
