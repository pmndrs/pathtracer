import { describe, expect, it } from 'vitest';
import { buildCaps } from '../caps/index.ts';
import { rtModuleWgsl } from '../trace/index.ts';
import { declaredIdentifiers, RESERVED } from '../wgsl-names.testutil.ts';
import { LIGHT_KIND, SCENE_FLAG, SCENE_HEADER } from './constants.ts';
import { lightPdfLi, rtLightSampleWgsl, samplePunctualLi, sampleLightLi } from './light-sample.ts';
import { lightSelectionWeights, makePunctualLight, packLight, spotAngleTerms, spotAttenuation, spotSolidAngle, unpackLight, type RtLight, type RtPointLight, type RtSpotLight } from './lights.ts';
import { buildSceneCopy } from './scene-copy.ts';
import { luminance } from './material.ts';

const point = (position: [number, number, number], intensity: [number, number, number] = [1, 1, 1]) => makePunctualLight({ type: 'point', position, intensity }) as RtPointLight;
const spot = (inner: number, outer: number, direction: [number, number, number] = [0, -1, 0]) =>
  makePunctualLight({ type: 'spot', position: [0, 2, 0], direction, intensity: [3, 3, 3], innerConeAngle: inner, outerConeAngle: outer }) as RtSpotLight;

describe('point light (TypeScript twin)', () => {
  it('has power 4 pi Y(I) and gives I / r^2 toward the point: a diffuse plane reads E = I cos / r^2', () => {
    const l = point([0, 2, 0], [10, 20, 30]);
    expect(l.power).toBeCloseTo(4 * Math.PI * luminance([10, 20, 30]), 9);
    // E = I cos(theta) / r^2 at (1, 0, 0): r^2 = 5, cos = 2 / sqrt(5); radiance of the sample times cos is the irradiance.
    const li = samplePunctualLi(l, [1, 0, 0]);
    expect(li.valid && li.delta && li.pdf === 1).toBe(true);
    const cos = li.wi[1];
    expect(cos).toBeCloseTo(2 / Math.sqrt(5), 12);
    expect(li.radiance[1] * cos).toBeCloseTo((20 * 2) / 5 ** 1.5, 12);
    expect(li.distance).toBeCloseTo(Math.sqrt(5), 12);
    expect(li.normal.map((v, k) => v + li.wi[k]!)).toEqual([0, 0, 0]);
    // The light is a delta: no density to be hit with.
    expect(lightPdfLi(l, li.wi)).toBe(0);
    expect(sampleLightLi(l, [1, 0, 0], 0.3, 0.7)).toEqual(li);
  });

  it('is invalid at its own position', () => {
    expect(samplePunctualLi(point([1, 2, 3]), [1, 2, 3]).valid).toBe(false);
  });

  it('rejects negative or non-finite input', () => {
    expect(() => makePunctualLight({ type: 'point', position: [0, 0, 0], intensity: [-1, 0, 0] })).toThrow(/intensity/);
    expect(() => makePunctualLight({ type: 'point', position: [0, NaN, 0], intensity: [1, 1, 1] })).toThrow(/position/);
  });
});

describe('spot light (glTF cone falloff)', () => {
  it('follows saturate(cos * scale + offset)^2 with the spec scale and offset', () => {
    const inner = 0.3;
    const outer = 0.7;
    const [scale, offset] = spotAngleTerms(inner, outer);
    expect(scale).toBeCloseTo(1 / (Math.cos(inner) - Math.cos(outer)), 12);
    expect(spotAttenuation(Math.cos(inner), scale, offset)).toBeCloseTo(1, 12);
    expect(spotAttenuation(Math.cos(outer), scale, offset)).toBeCloseTo(0, 12);
    const mid = (Math.cos(inner) + Math.cos(outer)) / 2;
    expect(spotAttenuation(mid, scale, offset)).toBeCloseTo(0.25, 12);
    expect(spotAttenuation(1, scale, offset)).toBe(1);
    expect(spotAttenuation(-1, scale, offset)).toBe(0);
  });

  it('is full strength inside the inner cone, zero outside the outer one, and a squared ramp between (cone edge)', () => {
    const s = spot(0.3, 0.7);
    const at = (angle: number) => samplePunctualLi(s, [2 * Math.tan(angle), 0, 0]);
    // Light at (0, 2, 0) pointing down: a point at (x, 0, 0) is at angle atan(x / 2) from the axis.
    const full = at(0.2);
    expect(full.radiance[0]).toBeCloseTo(3 / (4 + 4 * Math.tan(0.2) ** 2), 6);
    expect(at(0.8).valid).toBe(false);
    expect(at(0.7 + 1e-6).valid).toBe(false);
    const half = at(0.5);
    const [scale, offset] = spotAngleTerms(0.3, 0.7);
    const att = spotAttenuation(Math.cos(0.5), scale, offset);
    expect(att).toBeGreaterThan(0);
    expect(att).toBeLessThan(1);
    expect(half.radiance[0]).toBeCloseTo((3 * att) / (4 + 4 * Math.tan(0.5) ** 2), 5);
  });

  it('defaults to inner 0, outer pi/4 and rejects impossible cones', () => {
    const d = makePunctualLight({ type: 'spot', position: [0, 0, 0], direction: [0, 0, -1], intensity: [1, 1, 1] }) as RtSpotLight;
    expect(d.cosOuter).toBeCloseTo(Math.SQRT1_2, 6);
    expect(d.cosInner).toBe(1);
    expect(() => makePunctualLight({ type: 'spot', position: [0, 0, 0], direction: [0, 0, 0], intensity: [1, 1, 1] })).toThrow(/direction/);
    expect(() => makePunctualLight({ type: 'spot', position: [0, 0, 0], direction: [0, 1, 0], intensity: [1, 1, 1], innerConeAngle: 0.5, outerConeAngle: 0.5 })).toThrow(/inner/);
    expect(() => makePunctualLight({ type: 'spot', position: [0, 0, 0], direction: [0, 1, 0], intensity: [1, 1, 1], outerConeAngle: 2 })).toThrow(/outer/);
  });

  it('power is Y(I) times the integral of the attenuation over the sphere (quadrature in cos theta)', () => {
    for (const [inner, outer] of [[0, Math.PI / 4], [0.3, 0.7], [0, Math.PI / 2], [0.5, 0.5005], [1.0, 1.4]] as const) {
      const s = spot(inner, outer);
      const n = 400000;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const c = -1 + (2 * (i + 0.5)) / n;
        sum += spotAttenuation(c, s.angleScale, s.angleOffset);
      }
      const solidAngle = 2 * Math.PI * sum * (2 / n);
      expect(s.power / 3).toBeCloseTo(solidAngle, 4);
      expect(spotSolidAngle(s.cosOuter, s.angleScale)).toBeCloseTo(solidAngle, 4);
    }
  });
});

describe('light record and scene copy', () => {
  const words = (l: RtLight) => {
    const w = new Uint32Array(24);
    packLight(l, 0.25, 0.5, 3, w, 0);
    return w;
  };

  it('round-trips a point and a spot light through the 96-byte record', () => {
    const p = point([1, 2, 3], [4, 5, 6]);
    const up = unpackLight(words(p));
    expect(up.light).toEqual(p);
    expect([up.pmf, up.aliasProb, up.alias]).toEqual([0.25, 0.5, 3]);
    const s = spot(0.2, 0.9, [1, 1, 0]);
    const us = unpackLight(words(s));
    expect(us.light.kind).toBe('spot');
    const back = us.light as RtSpotLight;
    expect(back.position).toEqual(s.position);
    expect(back.axis).toEqual(s.axis);
    expect(back.intensity).toEqual(s.intensity);
    expect(back.angleScale).toBe(s.angleScale);
    expect(back.angleOffset).toBe(s.angleOffset);
    expect(back.cosOuter).toBe(s.cosOuter);
    expect(back.power).toBeCloseTo(s.power, 4);
    expect(words(p)[3]).toBe(LIGHT_KIND.point);
    expect(words(s)[3]).toBe(LIGHT_KIND.spot);
  });

  const quad = {
    meshes: [{ positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]), indices: new Uint32Array([0, 2, 1, 0, 3, 2]) }],
    instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
    materials: [{ baseColor: [0.5, 0.5, 0.5] as [number, number, number] }],
  };

  it('appends punctual lights after the environment, sets the header flag, and leaves a scene without them unchanged', () => {
    const plain = buildSceneCopy({ ...quad, sun: { direction: [0, -1, 0], irradiance: [1, 1, 1] } });
    expect(plain.punctual).toBe(false);
    expect((plain.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.punctual).toBe(0);
    const withLights = buildSceneCopy({
      ...quad,
      sun: { direction: [0, -1, 0], irradiance: [1, 1, 1] },
      environment: { radiance: [0.1, 0.1, 0.1] },
      punctualLights: [
        { type: 'point', position: [0, 1, 0], intensity: [2, 2, 2] },
        { type: 'spot', position: [0, 2, 0], direction: [0, -1, 0], intensity: [5, 5, 5], outerConeAngle: 0.5 },
      ],
    });
    expect(withLights.punctual).toBe(true);
    expect(withLights.lights.map((l) => l.kind)).toEqual(['sun', 'environment', 'point', 'spot']);
    expect(withLights.sunLight).toBe(0);
    expect(withLights.environmentLight).toBe(1);
    expect((withLights.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.punctual).toBe(SCENE_FLAG.punctual);
    expect(withLights.table[SCENE_HEADER.lightCount]).toBe(4);
    // The `pbrt` selection: the infinite lights get an equal share each, the bounded ones (here the two punctual lights) share the rest by power.
    const weights = lightSelectionWeights(withLights.lights);
    expect(weights[0]).toBeCloseTo(1 / 3, 12);
    expect(weights[1]).toBeCloseTo(1 / 3, 12);
    const pp = withLights.lights[2]!.power;
    const sp = withLights.lights[3]!.power;
    expect(weights[2]).toBeCloseTo((pp / (pp + sp)) / 3, 12);
    expect(weights.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(withLights.totalPower).toBeGreaterThan(plain.totalPower);
  });

  it('a scene with only punctual lights samples each by power', () => {
    const copy = buildSceneCopy({
      ...quad,
      punctualLights: [
        { type: 'point', position: [0, 1, 0], intensity: [1, 1, 1] },
        { type: 'point', position: [0, 2, 0], intensity: [3, 3, 3] },
      ],
    });
    expect(Array.from(copy.alias.pmf)).toEqual([0.25, 0.75]);
  });
});

describe('WGSL', () => {
  const caps = buildCaps({ features: new Set(), limits: {} }, new Set());
  const slot = { group: 0, firstBinding: 1 };
  const layout = { normals: true, uvs: false, positions: false };
  const module = (punctual: boolean) => rtModuleWgsl(caps, { scene: { slot, packing: 'split', layout, sampling: true, ...(punctual ? { punctual: true } : {}) } });

  it('compiles the punctual sampler only when asked: the default text has no trace of it', () => {
    expect(rtLightSampleWgsl()).toBe(rtLightSampleWgsl({ punctual: false }));
    expect(rtLightSampleWgsl()).not.toMatch(/Punctual|RT_LIGHT_POINT/);
    expect(module(false)).not.toMatch(/Punctual|RT_LIGHT_POINT/);
    const on = module(true);
    expect(on).toContain('fn rtSamplePunctualLi');
    expect(on).toContain(`RT_LIGHT_POINT: u32 = ${LIGHT_KIND.point}u`);
    // The only change to the dispatch is the extra branch.
    expect(on.length).toBeGreaterThan(module(false).length);
  });

  it('declares no reserved word', () => {
    expect([...declaredIdentifiers(module(true))].filter((n) => RESERVED.has(n))).toEqual([]);
  });
});
