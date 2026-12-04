import { describe, expect, it } from 'vitest';
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import { captureName, pathCamera, poseCount, shootoutFrames } from './shootout-paths.ts';

const base: PtLookAtCamera = { position: [-8, 1.7, 0], target: [10, 2.6, 0], up: [0, 1, 0], yFovDeg: 60 };

describe('shoot-out paths', () => {
  it('orbit starts and ends on the smoothstep ends and moves every frame', () => {
    const list = shootoutFrames('orbit', base, 48);
    expect(list).toHaveLength(48);
    expect(poseCount(list)).toBe(48);
    expect(list[47]!.camera.position[0]).toBeGreaterThan(list[0]!.camera.position[0]);
    expect(list[10]!.camera.position).not.toEqual(list[11]!.camera.position);
  });
  it('still has one pose, switch has two and turns the lamps off at the switch frame', () => {
    expect(poseCount(shootoutFrames('still', base, 48))).toBe(1);
    const sw = shootoutFrames('switch', base, 48, 24);
    expect(poseCount(sw)).toBe(2);
    expect(sw[23]!.lamps).toBe(1);
    expect(sw[24]!.lamps).toBe(0);
    expect(sw[24]!.camera).toEqual(base);
  });
  it('keeps the target and the height of the orbit camera', () => {
    const c = pathCamera(base, 0.5);
    expect(c.target).toEqual(base.target);
    expect(c.position[1]).toBeCloseTo(base.target[1] + (1 - 0.06) * (base.position[1] - base.target[1]), 9);
  });
  it('names captures like den does', () => {
    expect(captureName('sponza-lamps', 'orbit')).toBe('pt-sponza-lamps-orbit');
    expect(captureName('Cornell box', 'still')).toBe('pt-cornell-box-still');
  });
});
