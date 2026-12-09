/** P1.10: `options.dedupeEmitters` makes exact duplicate emissive triangles share one light (Sponza has such pairs). */
import { describe, expect, it } from 'vitest';
import { INSTANCE_LIGHT, LIGHT_MAP_MODE, SCENE_HEADER_VEC4S } from './constants.ts';
import { SURFACE_TABLE } from '../trace/constants.ts';
import { buildSceneCopy, readLightIndexOfHit, readLightPmfOfHit, type SceneCopyInput } from './scene-copy.ts';
import { updateSceneCopyInstances } from './scene-update.ts';
import type { RtTriangleLight } from './lights.ts';

const identity = () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const translate = (x: number, y: number, z: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];

// Triangle 1 is a rotation of triangle 0 (the same oriented triangle), 2 is the reversed one (a different face), 3 is another triangle. Each has area 0.5.
const mesh = () => ({
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 0, 1]),
  indices: new Uint32Array([0, 1, 2, 1, 2, 0, 0, 2, 1, 0, 1, 3]),
});
const input = (dedupe?: boolean): SceneCopyInput => ({
  meshes: [mesh()],
  instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: identity(), material: 0 }],
  materials: [{ emissionColor: [1, 1, 1] }],
  ...(dedupe === undefined ? {} : { options: { dedupeEmitters: dedupe } }),
});

describe('duplicate emissive triangles (options.dedupeEmitters)', () => {
  it('off by default: every emissive triangle is a light and the duplicate counts twice in the power', () => {
    const copy = buildSceneCopy(input());
    expect(copy.triangleLightCount).toBe(4);
    expect(copy.totalPower).toBeCloseTo(4 * Math.PI * 0.5, 5);
    expect(copy.fingerprint).toBe(buildSceneCopy(input(false)).fingerprint);
  });

  it('on: the duplicate shares its light, the power counts it once, a ray hitting either copy reads the same light and pmf', () => {
    const on = buildSceneCopy(input(true));
    expect(on.triangleLightCount).toBe(3);
    expect(on.totalPower).toBeCloseTo(3 * Math.PI * 0.5, 5);
    expect(on.lights.filter((l) => l.kind === 'triangle').map((l) => (l as RtTriangleLight).triangle)).toEqual([0, 2, 3]);
    expect([0, 1, 2, 3].map((t) => readLightIndexOfHit(on, 0, t))).toEqual([0, 0, 1, 2]);
    expect(readLightPmfOfHit(on, 0, 1)).toBe(readLightPmfOfHit(on, 0, 0));
    expect(readLightPmfOfHit(on, 0, 0)).toBeGreaterThan(0);
    expect(Array.from(on.alias.pmf).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    const meta = (SCENE_HEADER_VEC4S + SURFACE_TABLE.INSTANCE_META) * 4;
    expect(on.table[meta + INSTANCE_LIGHT.metaLightMode]).toBe(LIGHT_MAP_MODE.map);
  });

  it('off: the same hits are one light each', () => {
    const off = buildSceneCopy(input(false));
    expect([0, 1, 2, 3].map((t) => readLightIndexOfHit(off, 0, t))).toEqual([0, 1, 2, 3]);
  });

  it('only emissive triangles are considered: duplicates of plain triangles stay plain', () => {
    const copy = buildSceneCopy({ ...input(true), materials: [{ baseColor: [0.5, 0.5, 0.5] }] });
    expect(copy.triangleLightCount).toBe(0);
  });

  it('a two-sided emitter also shares its light with the reversed-winding twin (one-sided twins emit to different sides and stay)', () => {
    const copy = buildSceneCopy({ ...input(true), materials: [{ emissionColor: [1, 1, 1], emissionTwoSided: true }] });
    expect(copy.triangleLightCount).toBe(2); // {0, 1, 2} share one light, 3 is another
    expect([0, 1, 2, 3].map((t) => readLightIndexOfHit(copy, 0, t))).toEqual([0, 0, 0, 1]);
    expect(copy.totalPower).toBeCloseTo(2 * 2 * Math.PI * 0.5, 5); // two lights of area 0.5, two-sided
  });

  it('a duplicate in another instance of the same mesh is not merged (each instance has its own light list)', () => {
    const one = input(true);
    const two = { ...one, instances: [...one.instances, { meshIndex: 0, instanceIndex: 1, objectToWorld: translate(0, 5, 0), material: 0 }] };
    expect(buildSceneCopy(two).triangleLightCount).toBe(6);
  });

  it('the instance update keeps working with it (moving the emitter equals a rebuild)', () => {
    const before = input(true);
    const after = { ...before, instances: [{ ...(before.instances[0] as SceneCopyInput['instances'][number]), objectToWorld: translate(3, 1, 0) }] };
    const copy = buildSceneCopy(before);
    updateSceneCopyInstances(copy, { meshes: after.meshes, instances: after.instances, changed: [0] });
    const fresh = buildSceneCopy(after);
    expect(Array.from(copy.table)).toEqual(Array.from(fresh.table));
    expect(Array.from(copy.data)).toEqual(Array.from(fresh.data));
    expect(copy.fingerprint).toBe(fresh.fingerprint);
  });
});
