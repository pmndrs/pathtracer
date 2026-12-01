import { describe, expect, it } from 'vitest';
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import { growBox, insideBoxes, lightChangeMagnitude, lightLevelAt, unionBox, worldPositionOf } from './confidence.ts';
import { projectionMatrix, viewMatrix } from './chain-math.ts';

const mulVec = (m: Float32Array, v: readonly number[]): number[] => [0, 1, 2, 3].map((r) => (m[r] as number) * v[0]! + (m[4 + r] as number) * v[1]! + (m[8 + r] as number) * v[2]! + (m[12 + r] as number) * v[3]!);

describe('light change magnitude and level schedule', () => {
  it('is 0 for no change, 1 for a lamp switching off of one', () => {
    expect(lightChangeMagnitude([1, 1], [1, 1])).toBe(0);
    expect(lightChangeMagnitude([1], [0])).toBe(1);
    expect(lightChangeMagnitude([1, 1], [0, 1])).toBeCloseTo(0.5, 12);
    expect(lightChangeMagnitude([0, 1], [1, 0])).toBe(1);
  });
  it('falls linearly to zero over the hold', () => {
    expect(lightLevelAt(0.8, 0, 4)).toBeCloseTo(0.8, 12);
    expect(lightLevelAt(0.8, 2, 4)).toBeCloseTo(0.4, 12);
    expect(lightLevelAt(0.8, 4, 4)).toBe(0);
    expect(lightLevelAt(0.8, 9, 4)).toBe(0);
  });
});

describe('world position from viewZ', () => {
  it('projects back to the pixel it came from (the chain-math cameras)', () => {
    const cam: PtLookAtCamera = { type: 'perspective', position: [1.5, 1.6, 2.7], target: [-0.3, 1.1, -3], up: [0, 1, 0], yFovDeg: 62 };
    const W = 480;
    const H = 270;
    const view = viewMatrix(cam);
    const proj = projectionMatrix(cam.yFovDeg, W / H);
    for (const [x, y, d] of [[0, 0, 3], [239, 134, 7.5], [479, 269, 1.2], [100, 200, 40]] as const) {
      const wp = worldPositionOf(cam, W / H, W, H, x, y, -d);
      const vp = mulVec(view, [...wp, 1]);
      expect(vp[2]).toBeCloseTo(-d, 4); // view depth is what we put in
      const c = mulVec(proj, vp);
      const nx = (c[0] as number) / (c[3] as number);
      const ny = (c[1] as number) / (c[3] as number);
      expect(((nx + 1) / 2) * W - 0.5).toBeCloseTo(x, 3);
      expect(((1 - ny) / 2) * H - 0.5).toBeCloseTo(y, 3);
    }
  });
});

describe('boxes', () => {
  it('grow and union', () => {
    const a = { min: [0, 0, 0] as [number, number, number], max: [1, 1, 1] as [number, number, number] };
    const b = { min: [2, 0, 0] as [number, number, number], max: [3, 1, 1] as [number, number, number] };
    const u = unionBox(a, b);
    expect(u.min).toEqual([0, 0, 0]);
    expect(u.max).toEqual([3, 1, 1]);
    expect(insideBoxes([1.5, 0.5, 0.5], [u])).toBe(true);
    expect(insideBoxes([1.5, 0.5, 0.5], [a, b])).toBe(false);
    expect(insideBoxes([1.5, 0.5, 0.5], [growBox(a, 0.6)])).toBe(true);
  });
});
