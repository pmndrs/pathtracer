import type { LightDesc, SceneDesc } from '../schema.ts';

/** Geometry shared with the closed-form check (`punctualAnalyticImage`). */
export const PUNCTUAL_PLANE = { albedo: 0.5, size: 8 } as const;

/**
 * Point and spot lights (KHR_lights_punctual, S8) over a diffuse plane, direct lighting only (maxDepth 1), no environment: the plane's radiance is
 * `albedo / pi * I * atten * cos / r^2` (`punctualAnalyticImage`), and pbrt / Mitsuba have the same lights.
 *
 * glTF's spot falloff (`saturate(cos * scale + offset)^2`) is not pbrt's or Mitsuba's smoothstep, so the scenes with a reference keep the
 * transition to about one pixel (inner and outer cones 0.01 rad apart): only the ring of pixels on the cone edge can differ (DIVERGES V525).
 * `punctual-spot-ramp` has a wide ramp and no reference: closed form only.
 */
function plane(name: string, purpose: string, lights: LightDesc[]): SceneDesc {
  return {
    version: 1,
    name,
    purpose,
    tier: 1,
    camera: { type: 'perspective', position: [0, 2.5, 3.5], target: [0, 0, 0.3], up: [0, 1, 0], yFovDeg: 45 },
    film: { width: 256, height: 256, filter: 'box' },
    integrator: { maxDepth: 1 },
    materials: { floor: { type: 'diffuse', reflectance: [PUNCTUAL_PLANE.albedo, PUNCTUAL_PLANE.albedo, PUNCTUAL_PLANE.albedo] } },
    meshes: [{ name: 'plane', geometry: { type: 'quad', size: [PUNCTUAL_PLANE.size, PUNCTUAL_PLANE.size] }, material: 'floor' }],
    lights,
  };
}

export const punctualPoint = plane(
  'punctual-point',
  'A point light (intensity 10 W/sr) 1.5 m above a diffuse plane, direct lighting only: radiance = albedo/pi * I * cos / r^2, a closed form for the delta light (NEE, no MIS) and the pbrt / Mitsuba point lights.',
  [{ type: 'point', position: [0.3, 1.5, -0.2], intensity: [10, 10, 10] }],
);

export const punctualSpot = plane(
  'punctual-spot',
  'A tilted spot light with an almost hard cone edge (inner 0.55, outer 0.56 rad) over a diffuse plane, direct lighting only: the lit disc against the closed form and the pbrt / Mitsuba spot lights (their smoothstep differs from glTF only on the ring about one pixel wide).',
  [{ type: 'spot', position: [0.4, 2, -0.3], direction: [-0.2, -1, 0.1], intensity: [20, 20, 20], innerConeAngle: 0.55, outerConeAngle: 0.56 }],
);

export const punctualSpotRamp = plane(
  'punctual-spot-ramp',
  'A spot light with a wide glTF falloff ramp (inner 0.2, outer 0.6 rad) plus a point light, direct lighting only: the squared linear cone ramp against the closed form (no pbrt / Mitsuba reference: their falloff is a smoothstep).',
  [
    { type: 'spot', position: [0.4, 2, -0.3], direction: [-0.2, -1, 0.1], intensity: [20, 20, 20], innerConeAngle: 0.2, outerConeAngle: 0.6 },
    { type: 'point', position: [-1.5, 1, 0.8], intensity: [4, 4, 4] },
  ],
);

export const punctualScenes: readonly SceneDesc[] = [punctualPoint, punctualSpot, punctualSpotRamp];
