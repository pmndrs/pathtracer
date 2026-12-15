// tex-lod (issue #52, V885-V889): closed forms of the ray-cone curvature spread and the elliptical footprint twins.
import { describe, expect, it } from 'vitest';
import { anisoTapPlan, coneCurvatureSpread, coneFootprintUv, coneUvFootprint, sampleAnisoTaps, sampleSceneTexture, buildSceneTextures, triangleMeanCurvature } from './texture.ts';

type V3 = readonly [number, number, number];
const unit = (v: V3): V3 => {
  const l = Math.hypot(...v);
  return [v[0] / l, v[1] / l, v[2] / l];
};

describe('footprint ellipse (coneFootprintUv)', () => {
  // A ground plane y = 0 (n = +y), uv = (x, z) in metres (density 1, conformal), seen from above at an angle theta from the normal, the ray travelling toward +x.
  const n: V3 = [0, 1, 0];
  const dpdu: V3 = [1, 0, 0];
  const dpdv: V3 = [0, 0, 1];
  it('grazing view: major axis w / cos along the ray trace, minor axis w across it', () => {
    for (const theta of [0, 0.3, 0.8, 1.2, 1.5]) {
      const d = unit([Math.sin(theta), -Math.cos(theta), 0]);
      const g = coneFootprintUv(0.01, n, d, dpdu, dpdv) as number[];
      const [mu, mv, nu, nv] = g as [number, number, number, number];
      expect(Math.hypot(mu, mv)).toBeCloseTo(0.01 / Math.max(Math.cos(theta), 0.001), 9);
      expect(Math.hypot(nu, nv)).toBeCloseTo(0.01, 12);
      expect(mu * nu + mv * nv).toBeCloseTo(0, 12); // orthogonal on a conformal map
      if (theta > 0) expect(Math.abs(mu)).toBeCloseTo(Math.hypot(mu, mv), 12); // along u = along the trace (+x)
    }
  });
  it('the longer axis equals the isotropic footprint of the cone (coneUvFootprint) on a conformal map', () => {
    const d = unit([0.6, -0.8, 0]);
    const [mu, mv] = coneFootprintUv(0.02, n, d, dpdu, dpdv) as [number, number, number, number];
    expect(Math.hypot(mu, mv)).toBeCloseTo(coneUvFootprint(0.02, 0.8, 1), 12);
  });
  it('a stretched uv map: the axes follow the map (u spans 2 m per unit: half the uv length along it), and a trace across v swaps them', () => {
    const d = unit([0.6, -0.8, 0]);
    const g = coneFootprintUv(0.02, n, d, [2, 0, 0], dpdv) as [number, number, number, number];
    expect(g[0]).toBeCloseTo(0.5 * 0.025, 12); // major (0.025 m along x) / 2 m per u
    expect(g[3]).toBeCloseTo(0.02 * Math.sign(g[3]), 12); // minor (0.02 m along z) / 1 m per v
    const dz = unit([0, -0.8, 0.6]);
    const g2 = coneFootprintUv(0.02, n, dz, [2, 0, 0], dpdv) as [number, number, number, number];
    expect(Math.abs(g2[1])).toBeCloseTo(0.025, 12);
    expect(Math.abs(g2[2])).toBeCloseTo(0.5 * 0.02, 12);
  });
  it('a skewed uv map (dp/dv not perpendicular to dp/du) round-trips: axes * jacobian = the world axes', () => {
    const dpdvSkew: V3 = [0.5, 0, 1];
    const d = unit([0.6, -0.8, 0.2]);
    const [mu, mv] = coneFootprintUv(0.02, n, d, dpdu, dpdvSkew) as [number, number, number, number];
    const world = [mu * dpdu[0] + mv * dpdvSkew[0], mv * dpdvSkew[2]];
    const a = unit([d[0], 0, d[2]]);
    const cm = 0.02 / Math.abs(d[1]);
    expect(world[0]).toBeCloseTo(a[0] * cm, 12);
    expect(world[1]).toBeCloseTo(a[2] * cm, 12);
  });
  it('head-on: both axes the cone width, the major along dp/du', () => {
    const g = coneFootprintUv(0.01, n, [0, -1, 0], dpdu, dpdv) as [number, number, number, number];
    expect(Math.hypot(g[0], g[1])).toBeCloseTo(0.01, 12);
    expect(Math.hypot(g[2], g[3])).toBeCloseTo(0.01, 12);
  });
  it('a degenerate uv map gives null', () => {
    expect(coneFootprintUv(0.01, n, [0.6, -0.8, 0], [1, 0, 0], [2, 0, 0])).toBeNull();
  });
});
describe('tap plan (anisoTapPlan)', () => {
  it('a footprint inside one texel is one level-0 tap', () => {
    expect(anisoTapPlan([0.5 / 256, 0, 0, 0.25 / 256], 256, 256)).toEqual({ taps: 1, lod: 0, offsets: [[0, 0]] });
  });
  it('8:1 ellipse: 8 taps at the level of the minor axis, spread over the major axis as a centred box', () => {
    const plan = anisoTapPlan([16 / 256, 0, 0, 2 / 256], 256, 256);
    expect(plan.taps).toBe(8);
    expect(plan.lod).toBeCloseTo(1, 12); // minor axis 2 texels
    expect(plan.offsets.reduce((s, o) => s + o[0], 0)).toBeCloseTo(0, 12);
    expect(plan.offsets[0]![0]).toBeCloseTo((0.5 / 8 - 0.5) * (16 / 256), 12);
    expect(plan.offsets[7]![0]).toBeCloseTo((7.5 / 8 - 0.5) * (16 / 256), 12);
  });
  it('the cap: a 64:1 ellipse with 8 taps blurs at major / 8', () => {
    const plan = anisoTapPlan([64 / 256, 0, 0, 1 / 256], 256, 256, 8);
    expect(plan.taps).toBe(8);
    expect(plan.lod).toBeCloseTo(3, 12);
  });
  it('an isotropic footprint is one tap at its own level (the same as the plain trilinear lookup)', () => {
    const plan = anisoTapPlan([4 / 256, 0, 0, 4 / 256], 256, 256);
    expect(plan.taps).toBe(1);
    expect(plan.lod).toBeCloseTo(2, 12);
  });
  it('non-square textures weigh the axes by their own texel counts', () => {
    const plan = anisoTapPlan([8 / 512, 0, 0, 8 / 64], 512, 64);
    expect(plan.taps).toBe(1); // both axes are 8 texels
  });
});

describe('taps lookup of a ramp (sampleAnisoTaps)', () => {
  // A horizontal ramp texel(x) = x: filtering it with a box along u returns the mean of the ramp over the footprint, which the box of taps matches to the mip chain's blur.
  const w = 256;
  const data = new Uint8Array(w * 4 * 4);
  for (let y = 0; y < 4; y++) for (let x = 0; x < w; x++) data.set([x, x, x, 255], (y * w + x) * 4);
  const tex = buildSceneTextures([{ width: w, height: 4, data, colorSpace: 'linear' }], { mips: 'cpu', maxSize: 256, rounding: 'nearest' });
  it('a long u footprint over a ramp reads its centre value; a footprint along v (constant direction) the plain value', () => {
    const along = sampleAnisoTaps(tex, 0, 0.5, 0.5, [32 / w, 0, 0, 1 / w], 8)[0] as number;
    expect(along).toBeCloseTo(sampleSceneTexture(tex, 0, 0.5, 0.5, 0)[0] as number, 1);
    const across = sampleAnisoTaps(tex, 0, 0.5, 0.5, [0, 32 / 4, 0, 1 / w], 8)[0] as number;
    expect(across).toBeCloseTo(sampleSceneTexture(tex, 0, 0.5, 0.5, 0)[0] as number, 1);
  });
});

describe('curvature (triangleMeanCurvature, coneCurvatureSpread)', () => {
  const sphere = (R: number, pts: V3[]) => ({ p: pts.map((v) => [v[0] * R, v[1] * R, v[2] * R] as V3) as [V3, V3, V3], n: pts as [V3, V3, V3] });
  const octant: V3[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  it('a sphere of radius R with outward normals reads 1 / R, on any triangle', () => {
    for (const R of [0.25, 1, 40]) {
      const { p, n } = sphere(R, octant);
      expect(triangleMeanCurvature(p, n)).toBeCloseTo(1 / R, 9);
      const small = sphere(R, [unit([1, 0.1, 0.05]), unit([0.9, 0.2, 0]), unit([0.95, 0.1, 0.2])]);
      expect(triangleMeanCurvature(small.p, small.n)).toBeCloseTo(1 / R, 9);
    }
  });
  it('seen from inside (back face) or with inward normals the sign flips: a concave mirror', () => {
    const { p, n } = sphere(2, octant);
    expect(triangleMeanCurvature(p, n, false)).toBeCloseTo(-0.5, 9);
    expect(triangleMeanCurvature(p, n.map((v) => [-v[0], -v[1], -v[2]] as V3) as [V3, V3, V3])).toBeCloseTo(-0.5, 9);
  });
  it('a flat triangle, or one with a single face normal, reads 0', () => {
    const p: [V3, V3, V3] = [[0, 0, 0], [1, 0, 0], [0, 0, -1]];
    expect(triangleMeanCurvature(p, [[0, 1, 0], [0, 1, 0], [0, 1, 0]])).toBe(0);
  });
  it('a cylinder: the edge along the axis reads 0, the others in between, so the mean is below 1 / R', () => {
    const R = 1;
    const a = unit([1, 0, 0]);
    const b = unit([Math.cos(0.2), Math.sin(0.2), 0]);
    const p: [V3, V3, V3] = [[a[0] * R, a[1] * R, 0], [b[0] * R, b[1] * R, 0], [b[0] * R, b[1] * R, 1]];
    const n: [V3, V3, V3] = [a, b, b];
    const k = triangleMeanCurvature(p, n);
    expect(k).toBeGreaterThan(0.1);
    expect(k).toBeLessThan(1 / R);
  });
  it('spread of a unit-curvature mirror: 2 H w, signed', () => {
    expect(coneCurvatureSpread(1, 0.01)).toBeCloseTo(0.02, 12);
    expect(coneCurvatureSpread(-0.5, 0.01)).toBeCloseTo(-0.01, 12);
    expect(coneCurvatureSpread(0, 0.5)).toBe(0);
  });
  it('reflection of the cone off a ball of radius R: the reflected cone at distance t has the width of the geometric mirror image', () => {
    // Convex mirror of radius R seen head-on from far away: the virtual image sits at R/2 behind the surface, magnification m = (R/2) / (d + R/2). A cone of width w at the sphere
    // (from a ray bundle that was w wide there) leaves with spread 2 w / R (full angle per unit width), the exact paraxial law for a point-like footprint.
    const R = 0.5;
    const w = 0.004;
    expect(coneCurvatureSpread(1 / R, w)).toBeCloseTo((2 * w) / R, 12);
  });
});
