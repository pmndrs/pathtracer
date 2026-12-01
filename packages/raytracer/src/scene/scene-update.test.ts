/** P1.5a: the in-place instance update equals a full rebuild of the moved scene, word for word, on both packings (CPU copy and uploaded buffers). */
import { describe, expect, it } from 'vitest';
import { rtSceneCopyBindGroupEntries, uploadSceneCopy, writeSceneCopyUpdate } from './gpu.ts';
import { buildSceneCopy, packSceneCopy, type SceneCopy, type SceneCopyInput } from './scene-copy.ts';
import { updateSceneCopyInstances } from './scene-update.ts';

type M16 = number[];
const translate = (x: number, y: number, z: number, s = 1): M16 => [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1];

const quad = () => ({
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]),
  indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  normals: new Float32Array([0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0]),
});
/** Four triangles, 0 and 2 emissive (material 1), the others the instance's. */
const strip = () => ({
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 2, 0, 0, 2, 0, 1, 3, 0, 0, 3, 0, 1]),
  indices: new Uint32Array([0, 1, 2, 2, 1, 3, 1, 4, 3, 3, 4, 5]),
  triangleMaterials: [1, 0xffff, 1, 0xffff],
});

function fixture(extra: Partial<SceneCopyInput> = {}): SceneCopyInput {
  return {
    meshes: [quad(), strip()],
    instances: [
      { meshIndex: 0, instanceIndex: 0, objectToWorld: translate(0, 3, 0, 2), material: 1 }, // dense emitter
      { meshIndex: 1, instanceIndex: 2, objectToWorld: translate(0, 0, 5), material: 0 }, // mixed (map)
      { meshIndex: 0, instanceIndex: 3, objectToWorld: translate(1, 0, 1), material: 0 }, // plain
      { meshIndex: 0, instanceIndex: 5, objectToWorld: translate(0, 0, 0), material: 1, visible: false }, // hidden emitter
      { meshIndex: 0, instanceIndex: 6, objectToWorld: translate(-2, 0, 0), material: 0 }, // plain, the mover
    ],
    materials: [{ baseColor: [0.5, 0.5, 0.5] }, { emissionColor: [2, 4, 6] }],
    sun: { direction: [0.3, -0.8, 0.4], irradiance: [50, 46, 40], angularRadius: 0.00465 },
    environment: { radiance: [2, 2.3, 3] },
    ...extra,
  };
}

function moved(input: SceneCopyInput, moves: Record<number, M16>, hide: number[] = []): SceneCopyInput {
  return {
    ...input,
    instances: input.instances.map((i) => ({
      ...i,
      ...(moves[i.instanceIndex] ? { objectToWorld: moves[i.instanceIndex] as M16 } : {}),
      ...(hide.includes(i.instanceIndex) ? { visible: false } : {}),
    })),
  };
}

function expectSameCopy(a: SceneCopy, b: SceneCopy): void {
  expect(Array.from(a.table)).toEqual(Array.from(b.table));
  expect(Array.from(a.data)).toEqual(Array.from(b.data));
  expect(a.fingerprint).toBe(b.fingerprint);
  expect(a.bounds).toEqual(b.bounds);
  expect(a.totalPower).toBe(b.totalPower);
  expect(a.lights).toEqual(b.lights);
  expect(Array.from(a.alias.pmf)).toEqual(Array.from(b.alias.pmf));
  expect(Array.from(a.alias.prob)).toEqual(Array.from(b.alias.prob));
  expect(Array.from(a.alias.alias)).toEqual(Array.from(b.alias.alias));
  expect(a.alias.total).toBe(b.alias.total);
}

const cases: Array<[string, (i: SceneCopyInput) => SceneCopyInput, Record<number, M16>, number[]]> = [
  ['a plain instance moves inside the bounds', (i) => i, { 6: translate(-1, 1, 1) }, []],
  ['a plain instance moves far away (the radius grows: sun and environment power move)', (i) => i, { 6: translate(300, 0, -40) }, []],
  ['the dense emitter moves (and the mixed one)', (i) => i, { 0: translate(1, 4, 0, 3), 2: translate(0, 1, 5) }, []],
  ['a plain instance is hidden (bounds shrink)', (i) => i, {}, [3]],
  ['the same on a scene with the power selection', (i) => ({ ...i, options: { lightSelection: 'power' } }), { 6: translate(80, 0, 0), 0: translate(0, 5, 0) }, []],
  ['capped selection and power scales', (i) => ({ ...i, options: { lightSelection: { capped: 0.3 }, sunPowerScale: 2, envPowerScale: 0.5 } }), { 6: translate(80, 0, 0) }, []],
  ['no lights at all', (i) => ({ ...i, materials: [{ baseColor: [0.5, 0.5, 0.5] }, { baseColor: [1, 0, 0] }], sun: null, environment: null }), { 6: translate(9, 0, 0), 0: translate(0, 2, 0) }, []],
  ['an environment map', (i) => ({ ...i, environment: { map: { width: 4, height: 2, channels: 3, data: new Float32Array(24).map((_, k) => 0.2 + (k % 5)) } } }), { 6: translate(50, 0, 0) }, []],
  ['nothing moves', (i) => i, {}, []],
];

describe('updateSceneCopyInstances equals a full rebuild', () => {
  for (const [name, prepare, moves, hide] of cases) {
    it(name, () => {
      const before = prepare(fixture());
      const after = moved(before, moves, hide);
      const copy = buildSceneCopy(before);
      const old = Uint32Array.from(copy.table);
      const stale = copy.fingerprint;
      const changed = [...Object.keys(moves).map(Number), ...hide];
      const update = updateSceneCopyInstances(copy, { meshes: after.meshes, instances: after.instances, changed });
      expectSameCopy(copy, buildSceneCopy(after));
      if (Object.keys(moves).length > 0) expect(copy.fingerprint).not.toBe(stale);
      // Only the reported table words differ from the old table.
      const inRange = (w: number) => update.tableRanges.some(([s, e]) => w >= s && w < e);
      for (let w = 0; w < copy.table.length; w++) if (copy.table[w] !== old[w]) expect(inRange(w), `word ${w} changed outside the reported ranges`).toBe(true);
    });
  }

  it('a plain mover with no infinite lights touches only its record and the header', () => {
    const before = fixture({ sun: null, environment: null });
    const after = moved(before, { 6: translate(-1.5, 0.5, 0) });
    const copy = buildSceneCopy(before);
    const update = updateSceneCopyInstances(copy, { meshes: after.meshes, instances: after.instances, changed: [6] });
    expect(update.stats.lightsRewritten).toBe(0);
    expect(update.tableRanges.length).toBeLessThanOrEqual(2);
    expectSameCopy(copy, buildSceneCopy(after));
  });

  it('repeated updates stay equal to rebuilds (state carries over)', () => {
    let input = fixture();
    const copy = buildSceneCopy(input);
    const steps: Array<Record<number, M16>> = [{ 6: translate(40, 0, 0) }, { 3: translate(0, 90, 0), 6: translate(2, 2, 2) }, { 6: translate(-1, 0, 0) }, { 0: translate(0, 7, 0) }];
    for (const move of steps) {
      input = moved(input, move);
      updateSceneCopyInstances(copy, { meshes: input.meshes, instances: input.instances, changed: Object.keys(move).map(Number) });
      expectSameCopy(copy, buildSceneCopy(input));
    }
  });

  it('fingerprint: false leaves the old one', () => {
    const before = fixture();
    const after = moved(before, { 6: translate(30, 0, 0) });
    const copy = buildSceneCopy(before);
    const old = copy.fingerprint;
    updateSceneCopyInstances(copy, { meshes: after.meshes, instances: after.instances, changed: [6] }, { fingerprint: false });
    expect(copy.fingerprint).toBe(old);
  });

  it('refuses what is not an instance-only change, leaving the copy untouched', () => {
    const before = fixture();
    const copy = buildSceneCopy(before);
    const snapshot = Array.from(copy.table);
    const run = (instances: SceneCopyInput['instances'], changed: number[]) => () => updateSceneCopyInstances(copy, { meshes: before.meshes, instances, changed });
    expect(run(before.instances, [99])).toThrow(/not in the scene copy/);
    expect(run(before.instances.filter((i) => i.instanceIndex !== 6), [6])).toThrow(/missing/);
    expect(run(before.instances.map((i) => (i.instanceIndex === 6 ? { ...i, meshIndex: 1 } : i)), [6])).toThrow(/changed mesh/);
    expect(run(before.instances.map((i) => (i.instanceIndex === 5 ? { ...i, visible: true } : i)), [5])).toThrow(/emissive triangles/);
    expect(run(before.instances.map((i) => (i.instanceIndex === 0 ? { ...i, visible: false } : i)), [0])).toThrow(/emissive triangles/);
    expect(run(before.instances.map((i) => (i.instanceIndex === 0 ? { ...i, objectToWorld: translate(0, 0, 0, 0) } : i)), [0])).toThrow(/emissive triangles/);
    expect(Array.from(copy.table)).toEqual(snapshot);
  });

  it('a copy not made by buildSceneCopy is refused', () => {
    const copy = { ...buildSceneCopy(fixture()), instanceState: undefined } as unknown as SceneCopy;
    expect(() => updateSceneCopyInstances(copy, { meshes: [], instances: [], changed: [] })).toThrow(/instance state/);
  });
});

type FakeBuffer = { size: number; bytes: Uint8Array; destroy(): void };
/** A recording device: buffers are plain bytes and `writeBuffer` copies like the real queue. */
function fakeDevice() {
  const writes: Array<{ offset: number; size: number }> = [];
  const device = {
    limits: { maxStorageBufferBindingSize: 2 ** 30, maxBufferSize: 2 ** 30 },
    createBuffer(d: { size: number }): FakeBuffer {
      return { size: d.size, bytes: new Uint8Array(d.size), destroy() {} };
    },
    queue: {
      writeBuffer(buffer: FakeBuffer, offset: number, src: ArrayBuffer, srcOffset: number, size: number) {
        buffer.bytes.set(new Uint8Array(src, srcOffset, size), offset);
        writes.push({ offset, size });
      },
    },
  };
  return { device: device as unknown as GPUDevice, writes };
}

describe('writeSceneCopyUpdate: the uploaded bytes equal an upload of the rebuilt copy', () => {
  for (const packing of ['split', 'packed'] as const) {
    for (const withLights of [true, false]) {
      it(`${packing}, ${withLights ? 'with' : 'without'} lights`, () => {
        const before = withLights ? fixture() : fixture({ sun: null, environment: null, materials: [{ baseColor: [0.5, 0.5, 0.5] }, { baseColor: [1, 0, 0] }] });
        const moves = { 6: translate(60, 0, 0), 0: translate(0, 6, 0) };
        const after = moved(before, moves);
        const copy = buildSceneCopy(before);
        const mine = fakeDevice();
        const buffers = uploadSceneCopy(mine.device, copy, { packing });
        mine.writes.length = 0;
        const update = updateSceneCopyInstances(copy, { meshes: after.meshes, instances: after.instances, changed: [0, 6] });
        writeSceneCopyUpdate(mine.device, buffers, copy, update);
        const fresh = uploadSceneCopy(fakeDevice().device, buildSceneCopy(after), { packing });
        const bytesOf = (b: typeof buffers) => rtSceneCopyBindGroupEntries(b).map((e) => Array.from(((e.resource as unknown as { buffer: FakeBuffer }).buffer).bytes));
        expect(bytesOf(buffers)).toEqual(bytesOf(fresh));
        // The data region is never written: every write lies in the table.
        const tableStart = packing === 'packed' ? 16 : 0;
        for (const w of mine.writes) expect(w.offset >= tableStart && w.offset + w.size <= tableStart + copy.table.byteLength).toBe(true);
        expect(mine.writes.length).toBeGreaterThan(0);
        if (packing === 'packed') expect(Array.from(new Uint8Array(packSceneCopy(copy).words.buffer))).toEqual(bytesOf(buffers)[0]);
      });
    }
  }
});
