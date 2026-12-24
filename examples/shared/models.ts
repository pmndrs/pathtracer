/**
 * Scenes the examples offer: the Cornell box built in code, or a Khronos sample model streamed from glTF-Sample-Assets at a pinned
 * commit (each model has its own licence; see the model's README in that repository). `loadScene` returns a scene-copy input with a
 * sky and a sun, and the camera to start from.
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import { loadGltf, type SceneCopyInput, type SunInput } from '@pmndrs/raytracer';
import { ASSETS } from './assets.ts';
import { cornellBox, CORNELL_CAMERA } from './cornell.ts';
import { loadSponza, SPONZA_CREDIT } from './sponza.ts';

export { ASSETS };

/** Label -> source: `cornell`, a model URL, or `sponza:<parts>` (Intel's Sponza from `@pmndrs/sponza`, see sponza.ts). */
export const SCENES: Record<string, string> = {
  'Cornell box': 'cornell',
  'Damaged Helmet': `${ASSETS}DamagedHelmet/glTF-Binary/DamagedHelmet.glb`,
  'Sheen Chair': `${ASSETS}SheenChair/glTF-Binary/SheenChair.glb`,
  'Toy Car': `${ASSETS}ToyCar/glTF-Binary/ToyCar.glb`,
  'Clear Coat Test': `${ASSETS}ClearCoatTest/glTF-Binary/ClearCoatTest.glb`,
  'Metal Rough Spheres': `${ASSETS}MetalRoughSpheres/glTF-Binary/MetalRoughSpheres.glb`,
  'Dragon Attenuation': `${ASSETS}DragonAttenuation/glTF-Binary/DragonAttenuation.glb`,
  'Sponza (Intel, ultra-light)': 'sponza:ultra-light',
};

export interface LoadedScene {
  input: SceneCopyInput;
  camera: PtLookAtCamera;
  /** World bounds, for framing. */
  bounds: { min: number[]; max: number[] };
  name: string;
  /** The attribution the model's licence asks for (shown by the scene picker). */
  credit?: string;
}

/** A sun from elevation / azimuth in degrees. `direction` is the way the light travels (down). */
export function sunFrom(elevationDeg: number, azimuthDeg: number, irradiance: number): SunInput {
  const el = (elevationDeg * Math.PI) / 180, az = (azimuthDeg * Math.PI) / 180;
  return { direction: [-Math.cos(el) * Math.sin(az), -Math.sin(el), -Math.cos(el) * Math.cos(az)], irradiance: [irradiance, irradiance * 0.95, irradiance * 0.88], angularRadius: 0.00465 };
}

/** Frames `bounds` from the front, slightly above. */
export function frameBounds(bounds: { min: readonly number[]; max: readonly number[] }, yFovDeg = 40): PtLookAtCamera {
  const c = [0, 1, 2].map((i) => (bounds.min[i]! + bounds.max[i]!) / 2) as [number, number, number];
  const r = Math.hypot(bounds.max[0]! - bounds.min[0]!, bounds.max[1]! - bounds.min[1]!, bounds.max[2]! - bounds.min[2]!) / 2 || 1;
  const d = (r / Math.sin((yFovDeg * Math.PI) / 360)) * 1.05;
  return { position: [c[0] + d * 0.34, c[1] + d * 0.26, c[2] + d * 0.9], target: c, up: [0, 1, 0], yFovDeg };
}

/** Loads a scene from `SCENES`. Models get a uniform sky and a sun; the Cornell box keeps its own ceiling light. */
export async function loadScene(source: string | ArrayBuffer, name: string, lightOverride?: { sky: number; sun: SunInput | null }): Promise<LoadedScene> {
  const light = lightOverride ?? { sky: 1, sun: sunFrom(50, 30, 3) };
  if (source === 'cornell') {
    const input = cornellBox();
    return { input, camera: CORNELL_CAMERA, bounds: { min: [-1, 0, -1], max: [1, 2, 1] }, name };
  }
  if (typeof source === 'string' && source.startsWith('sponza:')) {
    const input = await loadSponza(source.slice(7).split('+') as Parameters<typeof loadSponza>[0]);
    // The courtyard is a 17 m long, 5 m wide slot under an open roof 16 m up: only a sun along it reaches the floor (Intel's own sun direction), and it needs more of it. The arcades see the sky only through
    // that slot, so the sky is brighter than the other scenes' too.
    const lit = lightOverride ?? { sky: 4, sun: sunFrom(56, -101, 16) };
    input.environment = { radiance: [0.8 * lit.sky, 0.9 * lit.sky, lit.sky] };
    input.sun = lit.sun;
    if (input.notes.length) console.info(`glTF notes for ${name}:\n${input.notes.join('\n')}`);
    // Intel's first camera stands in the courtyard at eye height.
    return { input, camera: input.cameras[0]?.camera ?? frameBounds(input.bounds), bounds: input.bounds, name, credit: SPONZA_CREDIT };
  }
  const input = await loadGltf(source);
  input.environment = { radiance: [0.8 * light.sky, 0.9 * light.sky, light.sky] };
  input.sun = light.sun;
  if (input.notes.length) console.info(`glTF notes for ${name}:\n${input.notes.join('\n')}`);
  return { input, camera: input.cameras[0]?.camera ?? frameBounds(input.bounds), bounds: input.bounds, name };
}
