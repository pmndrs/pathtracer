import { hgPhase } from '@pmndrs/pathtracer';
import { compose, rotationX, translation } from '../geometry.ts';
import type { SceneDesc } from '../schema.ts';

/**
 * Issue #28 / V755: a minimal "lamp just above a medium" scene, to tell whose export is wrong when pbrt and Mitsuba disagree on `vol-cornell-fog`.
 *
 * A 4 x 0.5 x 4 m homogeneous slab (top face at y = 0, sigma_t 2.2/m, albedo 0.9, g 0.3, grey so pbrt's spectral uplift is exact) in vacuum, black sky.
 * A 5 cm one-sided lamp (radiance 10, facing down, black back) hangs `h` above the top face: 0 (coplanar with it), 4 mm (the Cornell fog), 10 cm.
 * The camera looks down at the slab from the side, so it never sees the lamp's emitting face.
 *
 *  - `vol-lamp-slab-<h>`: 48 x 48 image, `maxDepth` 32 (as vol-cornell-fog).
 *  - `vol-lamp-slab-<h>-d1`: the same at `maxDepth` 1 (unscattered light is 0 on a black sky, so the pixel is exactly one scattering event, NEE to the lamp).
 *  - `vol-lamp-slab-<h>-ray<k>`: one view direction (0.1 degree field of view) at `maxDepth` 1 with the closed form `lampSlabSingle` (a quadrature of the single-scatter integral).
 */
export const LAMP = { halfSize: 0.025, radiance: 10, sigmaT: 2.2, albedo: 0.9, g: 0.3, thickness: 0.5 } as const;
export const LAMP_HEIGHTS = { h0: 0, h4mm: 0.004, h10cm: 0.1 } as const;
const CAM = [0.45, 0.35, 0.55] as const;
/** Where the narrow cameras look on the slab top (lateral offset from the lamp centre). */
const RAY_TARGETS = [[0.03, 0, 0.0], [0.2, 0, 0.0]] as const;

type V3 = readonly [number, number, number];

/**
 * Single-scatter radiance along the ray through `from` -> `to` (entering the slab top at `to`, y = 0): integral over the scatter depth s of
 * sigma_s exp(-sigma_t s) times the lamp's contribution at the scatter point (HG phase x Le cos(theta_lamp) / r^2 x exp(-sigma_t * path inside the slab up to the top face)).
 * Midpoint grid on the lamp area (nLamp^2), Gauss-Legendre on the depth (nDepth, substitution s = S u^2 so the shallow points near a coplanar lamp are resolved).
 */
export function lampSlabSingle(h: number, from: V3, to: V3, nLamp = 400, nDepth = 192): number {
  const { halfSize: a, radiance: Le, sigmaT, albedo, g, thickness } = LAMP;
  const sigmaS = sigmaT * albedo;
  const d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
  const dl = Math.hypot(d[0]!, d[1]!, d[2]!);
  const dir = d.map((v) => v / dl) as unknown as V3; // camera ray direction (travel)
  const sMax = thickness / -dir[1]; // the ray leaves through the bottom face (the slab is wide enough that the sides are never reached)
  const wo = [-dir[0], -dir[1], -dir[2]] as const; // towards the camera
  // Gauss-Legendre nodes on [0, 1]
  const gl = glNodes(nDepth);
  let total = 0;
  for (let i = 0; i < nDepth; i++) {
    const u = gl.x[i]!;
    const s = sMax * u * u;
    const ds = sMax * 2 * u * gl.w[i]!;
    const p = [to[0] + dir[0] * s, to[1] + dir[1] * s, to[2] + dir[2] * s] as const;
    const depth = -p[1];
    let lamp = 0;
    const cell = (2 * a) / nLamp;
    for (let j = 0; j < nLamp; j++) {
      const lx = -a + (j + 0.5) * cell;
      for (let k = 0; k < nLamp; k++) {
        const lz = -a + (k + 0.5) * cell;
        const w = [lx - p[0], h - p[1], lz - p[2]] as const;
        const r2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        const r = Math.sqrt(r2);
        const wi = [w[0] / r, w[1] / r, w[2] / r] as const;
        const cosLamp = wi[1]; // the lamp faces down: its normal is -y, the direction from the lamp to the point is -wi
        const cosTheta = wo[0] * wi[0] + wo[1] * wi[1] + wo[2] * wi[2];
        // the light path inside the slab: from the point up to the top face (y = 0)
        const inside = depth / wi[1];
        lamp += (hgPhase(cosTheta, g) * Le * cosLamp * Math.exp(-sigmaT * inside)) / r2;
      }
    }
    lamp *= cell * cell;
    total += sigmaS * Math.exp(-sigmaT * s) * lamp * ds;
  }
  return total;
}

function glNodes(n: number): { x: Float64Array; w: Float64Array } {
  const x = new Float64Array(n), w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let pp = 1;
    for (let it = 0; it < 100; it++) {
      let p1 = 1, p2 = 0;
      for (let j = 0; j < n; j++) { const p3 = p2; p2 = p1; p1 = ((2 * j + 1) * z * p2 - j * p3) / (j + 1); }
      pp = (n * (z * p1 - p2)) / (z * z - 1);
      const dz = p1 / pp;
      z -= dz;
      if (Math.abs(dz) < 1e-15) break;
    }
    x[i] = 0.5 * (1 - z);
    w[i] = 1 / ((1 - z * z) * pp * pp);
  }
  return { x, w };
}

const grey = (v: number) => [v, v, v] as [number, number, number];
function lampSlab(name: string, h: number, kind: 'image' | 'd1' | { ray: number }, width = 4, sigma: number = LAMP.sigmaT, solid = false): SceneDesc {
  const ray = typeof kind === 'object';
  const target = ray ? RAY_TARGETS[kind.ray]! : ([0.04, -0.02, 0.0] as V3);
  const sigmaT = sigma;
  const expected = ray ? lampSlabSingle(h, CAM, target) : undefined;
  return {
    version: 1,
    name,
    purpose: `Issue #28: homogeneous slab (tau ${sigmaT * LAMP.thickness}, albedo ${LAMP.albedo}, g ${LAMP.g}) under a 5 cm lamp ${h * 1000} mm above its top face, black sky, ${ray ? `one ray, maxDepth 1: single scattering = ${expected!.toExponential(5)} (quadrature)` : kind === 'd1' ? 'maxDepth 1' : 'maxDepth 32'} (V755).`,
    tier: 2,
    camera: { type: 'perspective', position: [...CAM], target: [...target], up: [0, 1, 0], yFovDeg: ray ? 0.1 : 30 },
    film: { width: ray ? 16 : 48, height: ray ? 16 : 48, filter: 'box' },
    integrator: { maxDepth: kind === 'image' ? 32 : 1 },
    materials: { boundary: solid ? { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] } : { type: 'interface' }, lamp: { type: 'diffuse', reflectance: [0, 0, 0] } },
    media: { slab: { type: 'homogeneous', sigmaA: grey(sigmaT * (1 - LAMP.albedo)), sigmaS: grey(sigmaT * LAMP.albedo), g: LAMP.g } },
    meshes: [
      { name: 'slab', geometry: { type: 'box', size: [width, LAMP.thickness, width] }, material: 'boundary', transform: translation(0, -LAMP.thickness / 2, 0), ...(solid ? {} : { medium: { interior: 'slab' } }) },
      { name: 'lamp', geometry: { type: 'quad', size: [2 * LAMP.halfSize, 2 * LAMP.halfSize] }, material: 'lamp', transform: compose(translation(0, h, 0), rotationX(Math.PI)), emission: grey(LAMP.radiance) },
    ],
    environment: { type: 'uniform', radiance: [0, 0, 0] },
    ...(expected !== undefined ? { expected: { type: 'mean' as const, value: grey(expected), tolerance: 0.01, pixelwise: false } } : {}),
  };
}

/** Extra heights, thin medium only (a sweep of the lamp height). */
export const LAMP_SWEEP = { h1cm: 0.01, h2cm: 0.02, h5cm: 0.05 } as const;
const lampSweep = Object.entries(LAMP_SWEEP).map(([key, h]) => lampSlab(`vol-lamp-slab-${key}-thin-d1`, h, 'd1', 4, 0.02));
export const lampSlabScenes: readonly SceneDesc[] = [...lampSweep, ...Object.entries(LAMP_HEIGHTS).flatMap(([key, h]) => [
  lampSlab(`vol-lamp-slab-${key}`, h, 'image'),
  lampSlab(`vol-lamp-slab-${key}-d1`, h, 'd1'),
  lampSlab(`vol-lamp-slab-${key}-ray0`, h, { ray: 0 }),
  lampSlab(`vol-lamp-slab-${key}-ray1`, h, { ray: 1 }),
  // the same image on a narrower slab (a smaller top face: smaller triangles)
  lampSlab(`vol-lamp-slab-${key}-w1-d1`, h, 'd1', 1),
  lampSlab(`vol-lamp-slab-${key}-w05-d1`, h, 'd1', 0.5),
  lampSlab(`vol-lamp-slab-${key}-thin-d1`, h, 'd1', 4, 0.02),
  // control: the same box as a solid grey diffuse block (no medium)
  lampSlab(`vol-lamp-slab-${key}-solid-d1`, h, 'd1', 4, LAMP.sigmaT, true),
])];
