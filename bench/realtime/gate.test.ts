import { describe, expect, it } from 'vitest';
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import { GATE_ENTRIES, combineRefs, gateEntry, orbitCamera, poseFrames, shiftCamera, summariseScores, yawCamera } from './gate.ts';
import { getScene } from '../scenes/index.ts';

const cam: PtLookAtCamera = { type: 'perspective', position: [1, 2, 3], target: [1, 2, -7], up: [0, 1, 0], yFovDeg: 60 };
const dist = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);

describe('gate camera math', () => {
  it('yaw keeps the position and the view distance, and turns by the angle', () => {
    const c = yawCamera(cam, Math.PI / 2);
    expect(c.position).toEqual(cam.position);
    expect(dist(c.target, c.position)).toBeCloseTo(10, 9);
    // -Z rotated by +90 degrees about +Y is -X
    expect(c.target[0]! - c.position[0]).toBeCloseTo(-10, 9);
    expect(c.target[2]! - c.position[2]).toBeCloseTo(0, 9);
  });
  it('shift moves both ends', () => {
    const c = shiftCamera(cam, [0, 0, -2]);
    expect(c.position[2]).toBe(1);
    expect(c.target[2]).toBe(-9);
  });
  it('orbit ends 12% closer to the target', () => {
    expect(dist(orbitCamera(cam, 1).position, cam.target)).toBeCloseTo(0.88 * 10, 6);
    expect(dist(orbitCamera(cam, 0).position, cam.target)).toBeCloseTo(10, 6);
  });
});

describe('gate table', () => {
  it('every entry names a registered scene and its truth weights match its references', () => {
    for (const e of GATE_ENTRIES) {
      expect(() => getScene(e.scene)).not.toThrow();
      let scored = 0;
      for (let f = 0; f < e.frames; f++) {
        const w = e.truth(f);
        if (w) {
          expect(w.length).toBe(e.refs.length);
          scored++;
        }
      }
      expect(scored).toBeGreaterThan(0);
    }
  });
  it('lamp fade weights stay in [0, 1] and sum to 1; the switch turns A off at the event', () => {
    const fade = gateEntry('lamp-fade');
    for (let f = 0; f < fade.frames; f++) {
      const [a, b] = fade.lamps!(f);
      expect(a).toBeGreaterThanOrEqual(0);
      expect(a + b).toBeCloseTo(1, 12);
    }
    const sw = gateEntry('lamp-switch');
    expect(sw.lamps!(sw.eventAt! - 1)).toEqual([1, 1]);
    expect(sw.lamps!(sw.eventAt!)).toEqual([0, 1]);
  });
  it('path references sit at the poses of the path', () => {
    expect(poseFrames(48)).toEqual([16, 31, 47]);
  });
  it('the thin scene bars are about one render pixel at 480 x 270', () => {
    const s = getScene('rt-gate-thin');
    const pixel = (2 * 5 * Math.tan((s.camera.yFovDeg * Math.PI) / 360)) / 270; // camera z = 2, fence z = -3
    expect(0.012 / pixel).toBeGreaterThan(0.6);
    expect(0.012 / pixel).toBeLessThan(1.5);
  });
});

describe('combineRefs / summariseScores', () => {
  it('is a linear combination', () => {
    const a = { width: 1, height: 1, channels: 4, data: new Float32Array([1, 2, 3, 1]) };
    const b = { width: 1, height: 1, channels: 4, data: new Float32Array([10, 20, 30, 1]) };
    expect(Array.from(combineRefs([a, b], [2, 0.5]).data)).toEqual([7, 14, 21, 1]);
  });
  it('lag is the first frame after which the error stays within tolerance of the settled value', () => {
    const e = [0.1, 0.1, 0.1, 5, 3, 1, 0.12, 0.1, 0.1, 0.1];
    const s = summariseScores(e, 3, 1.25, 3);
    expect(s.lag).toBe(3); // frame 6 is the first that stays within 1.25 x 0.1: 6 - 3
    expect(s.max).toBe(5);
  });
});
