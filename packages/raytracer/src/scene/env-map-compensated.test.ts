import { describe, expect, it } from 'vitest';
import { buildEnvMapTable, envMapLookup, envMapPdf, envMapViewOfTable, sampleEnvMap, type EnvMapInput } from './env-map.ts';
import { buildSceneCopy, readLight } from './scene-copy.ts';
import { SCENE_FLAG, SCENE_HEADER } from './constants.ts';
import { createMaterial } from './material.ts';
import type { RtEnvironmentLight } from './lights.ts';

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const W = 64;
const H = 32;
/** A sky: a dim gradient (most of the sphere) plus a small hot patch (a "sun"), so most texels sit below the mean. */
function sky(hot = 400): EnvMapInput {
  const data = new Float32Array(W * H * 3);
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const up = Math.cos((Math.PI * (j + 0.5)) / H);
      const sun = i >= 28 && i < 32 && j >= 6 && j < 9 ? hot : 0;
      for (let c = 0; c < 3; c++) data[(j * W + i) * 3 + c] = 0.2 + 0.4 * Math.max(up, 0) + sun;
    }
  }
  return { width: W, height: H, channels: 3, data };
}

/** Integral of the pdf over the sphere (midpoint rule on pixels' solid angles: exact for the piecewise-constant pixel pdf). */
function pdfIntegral(view: ReturnType<typeof envMapViewOfTable>): number {
  let sum = 0;
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const theta = (Math.PI * (j + 0.5)) / H;
      const phi = (2 * Math.PI * (i + 0.5)) / W;
      const m: [number, number, number] = [Math.sin(theta) * Math.sin(phi), Math.cos(theta), -Math.sin(theta) * Math.cos(phi)];
      // rotationY 0: map space = world space.
      const solid = ((2 * Math.PI) / W) * (Math.PI / H) * Math.sin(theta);
      sum += envMapPdf(view, m) * solid;
    }
  }
  return sum;
}

describe('compensated environment sampling (P2.8a item 2)', () => {
  const img = sky();
  const plain = buildEnvMapTable(img);
  const comp = buildEnvMapTable(img, 'cdf', { compensated: true });
  const vPlain = envMapViewOfTable(plain);
  const vComp = envMapViewOfTable(comp);

  it('subtracts the solid-angle weighted mean luminance; plain tables carry none', () => {
    expect(plain.compensation).toBe(0);
    expect(comp.compensation).toBeGreaterThan(0.2);
    expect(comp.compensation).toBeLessThan(10); // the hot patch lifts the mean above the dim sky (about 2.8)
    expect(comp.weightSum).toBeLessThan(plain.weightSum);
  });

  it('the pdf integrates to 1 over the sphere, and is 0 on texels at or below the mean', () => {
    expect(pdfIntegral(vPlain)).toBeCloseTo(1, 4);
    expect(pdfIntegral(vComp)).toBeCloseTo(1, 4);
    // A dim direction (far from the patch, near the horizon) has no compensated density; the plain one does.
    const dim: [number, number, number] = [0, -0.9, 0.44];
    expect(envMapPdf(vPlain, dim)).toBeGreaterThan(0);
    expect(envMapPdf(vComp, dim)).toBe(0);
    // The patch gets more density than before (the same mass over fewer texels).
    const hot: [number, number, number] = [Math.sin((Math.PI * 7.5) / H) * Math.sin((2 * Math.PI * 30.5) / W), Math.cos((Math.PI * 7.5) / H), -Math.sin((Math.PI * 7.5) / H) * Math.cos((2 * Math.PI * 30.5) / W)];
    expect(envMapPdf(vComp, hot)).toBeGreaterThan(envMapPdf(vPlain, hot));
  });

  it('samples land on texels with density, report the pdf envMapPdf gives, and never on a zero-weight texel', () => {
    const r = rng(5);
    let zero = 0;
    let wrong = 0;
    for (let k = 0; k < 20000; k++) {
      const s = sampleEnvMap(vComp, r(), r());
      if (!(s.pdf > 0)) zero++;
      if (Math.abs(s.pdf / envMapPdf(vComp, s.wi) - 1) > 1e-6) wrong++;
    }
    expect(zero).toBe(0);
    expect(wrong).toBe(0);
  });

  it('a flat map has nothing above its mean: it falls back to plain importance weights', () => {
    const flat: EnvMapInput = { width: 8, height: 4, channels: 1, data: new Float32Array(32).fill(2) };
    const t = buildEnvMapTable(flat, 'cdf', { compensated: true });
    expect(t.compensation).toBe(0);
    expect(t.pdfNorm).toBe(buildEnvMapTable(flat).pdfNorm);
  });

  // The point of the variant: NEE with the compensated pdf plus BSDF sampling, power heuristic, still estimates the same integral.
  for (const [name, view] of [['plain', vPlain], ['compensated', vComp]] as const) {
    it(`${name}: NEE + BSDF sampling with MIS estimates the cosine integral of the map (Lambert, normal up)`, () => {
      const up: [number, number, number] = [0, 1, 0];
      // Reference: midpoint quadrature of L cos over the upper hemisphere.
      let expected = 0;
      const n = 300;
      for (let a = 0; a < n; a++) {
        const theta = ((a + 0.5) / n) * (Math.PI / 2);
        for (let b = 0; b < 2 * n; b++) {
          const phi = ((b + 0.5) / (2 * n)) * 2 * Math.PI;
          const l = envMapLookup(view, [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)]);
          expected += l[1] * Math.cos(theta) * Math.sin(theta) * (Math.PI / 2 / n) * ((2 * Math.PI) / (2 * n));
        }
      }
      expected /= Math.PI; // the Lambert BSDF is 1 / pi
      const r = rng(9);
      const N = 200000;
      let sum = 0;
      let sumSq = 0;
      for (let k = 0; k < N; k++) {
        let est = 0;
        // NEE: sample the map.
        const s = sampleEnvMap(view, r(), r());
        const cosN = s.wi[1] * up[1];
        if (s.pdf > 0 && cosN > 0) {
          const pb = cosN / Math.PI;
          est += ((s.radiance[1] * cosN) / Math.PI / s.pdf) * ((s.pdf * s.pdf) / (s.pdf * s.pdf + pb * pb));
        }
        // BSDF: cosine-weighted direction.
        const phi = 2 * Math.PI * r();
        const cosT = Math.sqrt(r());
        const sinT = Math.sqrt(1 - cosT * cosT);
        const wb: [number, number, number] = [sinT * Math.cos(phi), cosT, sinT * Math.sin(phi)];
        const pb = cosT / Math.PI;
        if (pb > 0) {
          const pe = envMapPdf(view, wb);
          est += (envMapLookup(view, wb)[1] * cosT) / Math.PI / pb * ((pb * pb) / (pb * pb + pe * pe));
        }
        sum += est;
        sumSq += est * est;
      }
      const mean = sum / N;
      const se = Math.sqrt(Math.max(0, sumSq / N - mean * mean) / N);
      expect(Math.abs(mean - expected), `${name}: mean ${mean} expected ${expected} se ${se}`).toBeLessThan(Math.max(5 * se, 1e-3 * expected));
    });
  }

  it('the scene copy carries the compensation in the light record and the header flag; a plain copy carries none', () => {
    const input = (envCompensated: boolean) => ({
      meshes: [{ positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1]), indices: new Uint32Array([0, 1, 2]) }],
      instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
      materials: [createMaterial({})],
      environment: { map: img },
      options: { envCompensated },
    });
    const on = buildSceneCopy(input(true));
    const off = buildSceneCopy(input(false));
    expect(on.envCompensated).toBe(true);
    expect(off.envCompensated).toBe(false);
    expect((on.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.envCompensated).toBe(SCENE_FLAG.envCompensated);
    expect((off.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.envCompensated).toBe(0);
    const envOn = readLight(on, on.environmentLight).light as RtEnvironmentLight;
    const envOff = readLight(off, off.environmentLight).light as RtEnvironmentLight;
    expect(envOn.compensation).toBe(Math.fround(comp.compensation));
    expect(envOff.compensation).toBeUndefined();
    expect(envOn.pdfNorm).toBe(Math.fround(comp.pdfNorm));
    expect(envOn.pdfNorm).not.toBe(envOff.pdfNorm);
  });
});
