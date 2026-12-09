/**
 * P1.4b: the change list (`updateSceneCopy`): every kind of update leaves the copy word-for-word equal to `buildSceneCopy` of the edited scene, on the
 * CPU copy and in uploaded buffers of every packing (split, packed, chunked). The GPU twin of the buffer check is `--page scene-update`.
 */
import { describe, expect, it } from 'vitest';
import { SCENE_HEADER } from './constants.ts';
import { rtSceneCopyBindGroupEntries, uploadSceneCopy, writeSceneCopyUpdate } from './gpu.ts';
import { buildSceneCopy, type SceneCopy, type SceneCopyInput } from './scene-copy.ts';
import { diffWordRanges, updateSceneCopy, updateSceneCopyInstances, type SceneCopyChanges, type SceneCopyUpdate } from './scene-update.ts';

type M16 = number[];
const translate = (x: number, y: number, z: number, s = 1): M16 => [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1];
const quad = () => ({
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]),
  indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  normals: new Float32Array([0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0]),
});
/** Four triangles, 0 and 2 use material 1 (an emitter), the others the instance's. */
const strip = () => ({
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 2, 0, 0, 2, 0, 1, 3, 0, 0, 3, 0, 1]),
  indices: new Uint32Array([0, 1, 2, 2, 1, 3, 1, 4, 3, 3, 4, 5]),
  triangleMaterials: [1, 0xffff, 1, 0xffff],
});
const meshes = [quad(), strip()];
const tex = (w: number, h: number, colorSpace: 'srgb' | 'linear') => ({ width: w, height: h, colorSpace, data: Uint8Array.from({ length: w * h * 4 }, (_, i) => (i * 37) & 255), label: `${colorSpace}${w}` });

function fixture(extra: Partial<SceneCopyInput> = {}): SceneCopyInput {
  return {
    meshes,
    instances: [
      { meshIndex: 0, instanceIndex: 0, objectToWorld: translate(0, 3, 0, 2), material: 1 }, // dense emitter
      { meshIndex: 1, instanceIndex: 2, objectToWorld: translate(0, 0, 5), material: 0 }, // mixed (map)
      { meshIndex: 0, instanceIndex: 3, objectToWorld: translate(1, 0, 1), material: 0 }, // plain
      { meshIndex: 0, instanceIndex: 5, objectToWorld: translate(0, 0, 0), material: 1, visible: false }, // hidden emitter
      { meshIndex: 0, instanceIndex: 6, objectToWorld: translate(-2, 0, 0), material: 2 }, // plain, material 2
    ],
    materials: [{ baseColor: [0.5, 0.5, 0.5] }, { emissionColor: [2, 4, 6] }, { baseColor: [0.2, 0.3, 0.4], specularRoughness: 0.6 }],
    sun: { direction: [0.3, -0.8, 0.4], irradiance: [50, 46, 40], angularRadius: 0.00465 },
    environment: { radiance: [2, 2.3, 3] },
    ...extra,
  };
}
const withMaterial = (input: SceneCopyInput, id: number, material: SceneCopyInput['materials'][number]): SceneCopyInput => ({ ...input, materials: input.materials.map((m, i) => (i === id ? material : m)) });
const withInstance = (input: SceneCopyInput, index: number, patch: Record<string, unknown>): SceneCopyInput => ({ ...input, instances: input.instances.map((i) => (i.instanceIndex === index ? { ...i, ...patch } : i)) });

function expectSameCopy(a: SceneCopy, b: SceneCopy): void {
  expect(Array.from(a.table)).toEqual(Array.from(b.table));
  expect(Array.from(a.data)).toEqual(Array.from(b.data));
  expect(a.fingerprint).toBe(b.fingerprint);
  expect(a.bounds).toEqual(b.bounds);
  expect(a.totalPower).toBe(b.totalPower);
  expect(a.lights).toEqual(b.lights);
  expect(a.materials).toEqual(b.materials);
  expect(a.sections).toEqual(b.sections);
  expect(Array.from(a.alias.pmf)).toEqual(Array.from(b.alias.pmf));
  expect(Array.from(a.alias.prob)).toEqual(Array.from(b.alias.prob));
  expect(Array.from(a.alias.alias)).toEqual(Array.from(b.alias.alias));
  expect(a.alias.total).toBe(b.alias.total);
}

/** Every word that changed lies in a reported range (table and data). */
function expectRangesCover(oldTable: Uint32Array, oldData: Uint32Array, copy: SceneCopy, update: SceneCopyUpdate): void {
  const inside = (ranges: Array<[number, number]>, w: number) => ranges.some(([s, e]) => w >= s && w < e);
  for (let w = 0; w < copy.table.length; w++) if (w >= oldTable.length || copy.table[w] !== oldTable[w]) expect(inside(update.tableRanges, w), `table word ${w} changed outside the ranges`).toBe(true);
  for (let w = 0; w < copy.data.length; w++) if (w >= oldData.length || copy.data[w] !== oldData[w]) expect(inside(update.dataRanges, w), `data word ${w} changed outside the ranges`).toBe(true);
}

function run(before: SceneCopyInput, after: SceneCopyInput, changes: SceneCopyChanges, expected: { path: 'in-place' | 'rebuilt'; reason?: RegExp }): { copy: SceneCopy; update: SceneCopyUpdate } {
  const copy = buildSceneCopy(before);
  const oldTable = Uint32Array.from(copy.table);
  const oldData = Uint32Array.from(copy.data);
  const update = updateSceneCopy(copy, after, changes);
  expect(update.path, update.reason).toBe(expected.path);
  if (expected.reason) expect(update.reason).toMatch(expected.reason);
  expectSameCopy(copy, buildSceneCopy(after));
  expectRangesCover(oldTable, oldData, copy, update);
  return { copy, update };
}

describe('diffWordRanges', () => {
  it('lists runs, merges close ones and counts a longer tail', () => {
    const a = Uint32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const b = Uint32Array.from([1, 9, 3, 4, 5, 6, 7, 9]);
    expect(diffWordRanges(a, b, 0, 2)).toEqual([[1, 2], [7, 8]]);
    expect(diffWordRanges(a, b, 0, 16)).toEqual([[1, 8]]);
    expect(diffWordRanges(a, Uint32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 0, 0]), 0)).toEqual([[8, 10]]);
    expect(diffWordRanges(a, Uint32Array.from([1, 2, 3, 4, 5, 6, 7, 0, 0, 0]), 0, 1)).toEqual([[7, 10]]);
    expect(diffWordRanges(a, a.slice(0, 5))).toEqual([]);
    expect(diffWordRanges(a, b, 2)).toEqual([[7, 8]]);
  });
});

describe('updateSceneCopy: materials', () => {
  it('a plain material edit rewrites only its record (and the fingerprint)', () => {
    const before = fixture();
    const after = withMaterial(before, 2, { baseColor: [0.9, 0.1, 0.2], metalness: 1, specularRoughness: 0.1 });
    const { update } = run(before, after, { materials: [2] }, { path: 'in-place' });
    expect(update.tableRanges).toHaveLength(1);
    expect(update.stats.lightsRewritten).toBe(0);
  });

  it('an emitter that stays an emitter: its lights are re-derived (radiance, power, alias, total power)', () => {
    const before = fixture();
    const after = withMaterial(before, 1, { emissionColor: [8, 1, 1], emissionLuminance: 3 });
    const { update } = run(before, after, { materials: [1] }, { path: 'in-place' });
    expect(update.stats.lightsRewritten).toBeGreaterThan(0);
  });

  it('a two-sided toggle on an emitter, with a power selection', () => {
    const before = fixture({ options: { lightSelection: 'power' } });
    const after = withMaterial(before, 1, { emissionColor: [2, 4, 6], emissionTwoSided: true });
    run(before, after, { materials: [1] }, { path: 'in-place' });
  });

  it('a material that starts or stops emitting takes the rebuild path (the emissive set changes)', () => {
    const before = fixture();
    run(before, withMaterial(before, 2, { emissionColor: [3, 3, 3] }), { materials: [2] }, { path: 'rebuilt', reason: /starts emitting/ });
    run(before, withMaterial(before, 1, { baseColor: [1, 0, 0] }), { materials: [1] }, { path: 'rebuilt', reason: /stops emitting/ });
  });

  it('a material edit together with a move', () => {
    const before = fixture();
    const after = withInstance(withMaterial(before, 0, { baseColor: [0.1, 0.1, 0.9] }), 6, { objectToWorld: translate(70, 0, 0) });
    run(before, after, { materials: [0], instances: [6] }, { path: 'in-place' });
  });

  it('an emitter edit and a shown emissive instance in one list: the rebuild path covers both', () => {
    const before = fixture();
    const after = withInstance(withMaterial(before, 1, { emissionColor: [1, 1, 1] }), 5, { visible: true });
    run(before, after, { materials: [1], instances: [5] }, { path: 'rebuilt', reason: /emissive triangles/ });
  });

  it('a bad value or an unknown id throws and leaves the copy as it was', () => {
    const before = fixture();
    const copy = buildSceneCopy(before);
    const table = Array.from(copy.table);
    const materials = [...copy.materials];
    expect(() => updateSceneCopy(copy, withMaterial(before, 2, { baseColor: [Number.NaN, 0, 0] }), { materials: [2] })).toThrow();
    expect(() => updateSceneCopy(copy, before, { materials: [9] })).toThrow(/not in the scene copy/);
    expect(Array.from(copy.table)).toEqual(table);
    expect(copy.materials).toEqual(materials);
  });

  it('a different material count rebuilds', () => {
    const before = fixture();
    run(before, { ...before, materials: [...before.materials, { baseColor: [0, 1, 0] }] }, {}, { path: 'rebuilt', reason: /material count/ });
  });
});

describe('updateSceneCopy: visibility and instances', () => {
  it('a plain instance hidden and shown stays in place; an emissive one rebuilds the light table', () => {
    const before = fixture();
    run(before, withInstance(before, 3, { visible: false }), { instances: [3] }, { path: 'in-place' });
    const shown = run(before, withInstance(before, 5, { visible: true }), { instances: [5] }, { path: 'rebuilt', reason: /emissive triangles/ });
    expect(shown.update.tableResized).toBe(true); // two lights more
    run(before, withInstance(before, 0, { visible: false }), { instances: [0] }, { path: 'rebuilt', reason: /emissive triangles/ });
    run(before, withInstance(before, 2, { visible: false }), { instances: [2] }, { path: 'rebuilt', reason: /emissive triangles/ });
  });

  it('an instance added or removed rebuilds (the surface data is reused)', () => {
    const before = fixture();
    const more = { ...before, instances: [...before.instances, { meshIndex: 1, instanceIndex: 9, objectToWorld: translate(5, 5, 5), material: 1 }] };
    run(before, more, { instances: [9] }, { path: 'rebuilt', reason: /added, removed/ });
    run(before, { ...before, instances: before.instances.filter((i) => i.instanceIndex !== 2) }, {}, { path: 'rebuilt', reason: /added, removed/ });
  });

  it('changed meshes rebuild without reuse', () => {
    const before = fixture();
    const other = [quad(), { ...strip(), indices: new Uint32Array([0, 1, 2, 2, 1, 3, 1, 4, 3, 4, 5, 3]) }];
    const { update } = run(before, { ...before, meshes: other }, {}, { path: 'rebuilt', reason: /meshes changed/ });
    expect(update.dataRanges.length).toBeGreaterThan(0);
  });

  it('moving an emitter under a light grid, tree or guide takes the rebuild path (their sections are built from the powers)', () => {
    for (const options of [{ lightSelection: 'grid' as const }, { lightSelection: 'tree' as const }, { lightSampler: 'guide' as const }]) {
      const before = fixture({ options });
      run(before, withInstance(before, 0, { objectToWorld: translate(3, 4, 0) }), { instances: [0] }, { path: 'rebuilt', reason: /grid \/ tree \/ guide/ });
      // A plain mover whose radius feeds the sun power: same.
      run(before, withInstance(before, 6, { objectToWorld: translate(300, 0, 0) }), { instances: [6] }, { path: 'rebuilt' });
      // A plain mover inside the bounds touches no power: in place.
      run(before, withInstance(before, 6, { objectToWorld: translate(-2, 1, 0) }), { instances: [6] }, { path: 'in-place' });
    }
  });

  it('dedupeEmitters: a two-sided toggle that merges duplicate triangles rebuilds', () => {
    const dup = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0]), indices: new Uint32Array([0, 1, 2, 3, 4, 5]) };
    const before: SceneCopyInput = { meshes: [dup], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: translate(0, 0, 0), material: 0 }], materials: [{ emissionColor: [1, 1, 1] }], options: { dedupeEmitters: true } };
    run(before, withMaterial(before, 0, { emissionColor: [1, 1, 1], emissionTwoSided: true }), { materials: [0] }, { path: 'rebuilt' });
  });
});

describe('updateSceneCopy: lights', () => {
  it('a sun edit and an environment edit rebuild the light table (sun first, then with a map)', () => {
    const before = fixture();
    const sunned = { ...before, sun: { direction: [0, -1, 0] as [number, number, number], irradiance: [10, 10, 10] as [number, number, number] } };
    run(before, sunned, { lights: true }, { path: 'rebuilt', reason: /lights/ });
    const mapA = { width: 4, height: 2, channels: 3 as const, data: new Float32Array(24).map((_, k) => 0.2 + (k % 5)) };
    const withMapA = { ...before, environment: { map: mapA } };
    const mapB = { ...mapA, data: mapA.data.map((v) => v * 2) };
    const first = buildSceneCopy(withMapA);
    const old = Uint32Array.from(first.table);
    const update = updateSceneCopy(first, { ...withMapA, environment: { map: mapB } }, { lights: true });
    expectSameCopy(first, buildSceneCopy({ ...withMapA, environment: { map: mapB } }));
    expect(update.dataRanges.length).toBeGreaterThan(0);
    expect(old.length).toBe(first.table.length);
    // The same map object is reused (its sampling table is not rebuilt) and an edit of its scale still equals a rebuild.
    const scaled = { ...withMapA, environment: { map: mapA, scale: 3 } };
    run(withMapA, scaled, { lights: true }, { path: 'rebuilt' });
  });

  it('punctual lights added', () => {
    const before = fixture();
    run(before, { ...before, punctualLights: [{ type: 'point', position: [0, 2, 0], intensity: [20, 20, 20] }] }, { lights: true }, { path: 'rebuilt' });
  });
});

describe('updateSceneCopy: textures', () => {
  const textured = (): SceneCopyInput => ({
    ...fixture(),
    materials: [{ baseColor: [0.5, 0.5, 0.5], baseColorTexture: 0 }, { emissionColor: [2, 4, 6] }, { baseColor: [0.2, 0.3, 0.4], coatTexture: 1, specularColorTexture: 0 }],
    textures: [tex(16, 16, 'srgb'), tex(16, 16, 'linear')],
  });
  it('a material record and its extension record are rewritten in place; the textures are not rebuilt', () => {
    const before = textured();
    const after = withMaterial(before, 2, { baseColor: [0.9, 0.9, 0.1], coatTexture: 0xffff, sheenRoughnessTexture: 1, specularColorTexture: 0 });
    const { update } = run(before, after, { materials: [2] }, { path: 'in-place' });
    expect(update.texturesChanged).toBe(false);
    run(before, withMaterial(before, 0, { baseColor: [0.1, 0.5, 0.5], baseColorTexture: 0 }), { materials: [0] }, { path: 'in-place' });
  });
  it('the extension table appearing or disappearing rebuilds (reusing the texture arrays)', () => {
    const before = textured();
    const noExt = withMaterial(before, 2, { baseColor: [0.2, 0.3, 0.4] });
    const { update } = run(before, noExt, { materials: [2] }, { path: 'rebuilt', reason: /extension-texture table/ });
    expect(update.texturesChanged).toBe(false);
    const copy = buildSceneCopy(before);
    expect(copy.instanceState.reuse.textures).toBe(copy.textures);
  });
  it('a texture slot that names a missing or wrong-space texture throws', () => {
    const before = textured();
    const copy = buildSceneCopy(before);
    expect(() => updateSceneCopy(copy, withMaterial(before, 0, { baseColorTexture: 1 }), { materials: [0] })).toThrow(/needs srgb/);
    expect(() => updateSceneCopy(copy, withMaterial(before, 0, { baseColorTexture: 7 }), { materials: [0] })).toThrow(/there are 2 textures/);
  });
  it('new texture inputs rebuild the arrays and say so', () => {
    const before = textured();
    const after = { ...before, textures: [tex(16, 16, 'srgb'), tex(16, 16, 'linear')] };
    const { update } = run(before, after, {}, { path: 'rebuilt', reason: /texture inputs/ });
    expect(update.texturesChanged).toBe(true);
  });
});

describe('updateSceneCopy: repeated updates', () => {
  it('a long mixed sequence stays equal to rebuilds (state carries over, including across rebuild paths)', () => {
    let input = fixture();
    const copy = buildSceneCopy(input);
    const steps: Array<[(i: SceneCopyInput) => SceneCopyInput, SceneCopyChanges]> = [
      [(i) => withInstance(i, 6, { objectToWorld: translate(40, 0, 0) }), { instances: [6] }],
      [(i) => withMaterial(i, 1, { emissionColor: [1, 5, 2], emissionLuminance: 2 }), { materials: [1] }],
      [(i) => withInstance(i, 5, { visible: true }), { instances: [5] }],
      [(i) => withInstance(i, 5, { objectToWorld: translate(3, 3, 3) }), { instances: [5] }],
      [(i) => withMaterial(i, 2, { baseColor: [0.7, 0.2, 0.2] }), { materials: [2] }],
      [(i) => withInstance(i, 0, { visible: false }), { instances: [0] }],
      [(i) => withMaterial(i, 1, { emissionColor: [4, 4, 4] }), { materials: [1] }],
      [(i) => ({ ...i, sun: null }), { lights: true }],
      [(i) => withInstance(i, 0, { visible: true }), { instances: [0] }],
    ];
    for (const [edit, changes] of steps) {
      input = edit(input);
      updateSceneCopy(copy, input, changes);
      expectSameCopy(copy, buildSceneCopy(input));
    }
  });

  it('updateSceneCopyInstances itself still refuses a shape change and leaves the copy untouched', () => {
    const before = fixture();
    const copy = buildSceneCopy(before);
    const snapshot = Array.from(copy.table);
    expect(() => updateSceneCopyInstances(copy, { meshes, instances: withInstance(before, 5, { visible: true }).instances, changed: [5] })).toThrow(/emissive triangles/);
    expect(Array.from(copy.table)).toEqual(snapshot);
  });
});

// ---- uploaded buffers ----
type FakeBuffer = { size: number; bytes: Uint8Array; destroy(): void };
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
const wordsOf = (b: FakeBuffer) => new Uint32Array(b.bytes.buffer, b.bytes.byteOffset, b.size >> 2);
/** The table and data words a kernel would read from the buffers, whatever the packing. */
function logical(buffers: ReturnType<typeof uploadSceneCopy>, copy: SceneCopy): { table: number[]; data: number[]; header: number[] } {
  const entries = rtSceneCopyBindGroupEntries(buffers).map((e) => wordsOf((e.resource as unknown as { buffer: FakeBuffer }).buffer));
  const packed = buffers.packing.startsWith('packed');
  const chunked = !!buffers.dataChunks;
  const head = entries[0] as Uint32Array;
  const table = Array.from(head.subarray(packed ? 4 : 0, (packed ? 4 : 0) + copy.table.length));
  let data: number[];
  if (chunked) {
    const size = 2 ** Number(buffers.packing.split('x')[1]);
    data = Array.from({ length: copy.data.length }, (_, i) => (entries[1 + Math.floor(i / size)] as Uint32Array)[i % size] as number);
  } else if (packed) {
    const at = (1 + copy.table.length / 4) * 4;
    data = Array.from(head.subarray(at, at + copy.data.length));
  } else data = Array.from((entries[1] as Uint32Array).subarray(0, copy.data.length));
  return { table, data, header: packed ? Array.from(head.subarray(0, 4)) : [] };
}

describe('writeSceneCopyUpdate: uploaded buffers equal an upload of the rebuilt copy', () => {
  const packings = ['split', 'packed', 'split:4x5', 'packed:4x5'] as const;
  type Case = [string, (i: SceneCopyInput) => SceneCopyInput, SceneCopyChanges, 'in-place' | 'rebuilt', boolean];
  const cases: Case[] = [
    ['a move', (i) => withInstance(i, 6, { objectToWorld: translate(60, 0, 0) }), { instances: [6] }, 'in-place', true],
    ['a plain material edit', (i) => withMaterial(i, 2, { baseColor: [0.3, 0.3, 0.9] }), { materials: [2] }, 'in-place', true],
    ['an emitter edit', (i) => withMaterial(i, 1, { emissionColor: [9, 2, 2] }), { materials: [1] }, 'in-place', true],
    ['an emissive instance hidden (the light table shrinks)', (i) => withInstance(i, 0, { visible: false }), { instances: [0] }, 'rebuilt', true],
    ['a sun edit', (i) => ({ ...i, sun: { direction: [0, -1, 0], irradiance: [3, 3, 3] } }), { lights: true }, 'rebuilt', true],
    ['an emissive instance shown (the light table grows past the upload)', (i) => withInstance(i, 5, { visible: true }), { instances: [5] }, 'rebuilt', false],
  ];
  for (const packing of packings) {
    for (const [name, edit, changes, path, fits] of cases) {
      it(`${packing}: ${name}`, () => {
        const before = fixture();
        const after = edit(before);
        const copy = buildSceneCopy(before);
        const mine = fakeDevice();
        const buffers = uploadSceneCopy(mine.device, copy, { packing });
        mine.writes.length = 0;
        const update = updateSceneCopy(copy, after, changes);
        expect(update.path).toBe(path);
        const ok = writeSceneCopyUpdate(mine.device, buffers, copy, update);
        const fresh = buildSceneCopy(after);
        expectSameCopy(copy, fresh);
        if (!fits) {
          expect(ok).toBe(false);
          expect(mine.writes).toHaveLength(0);
          // The caller uploads again.
          const again = uploadSceneCopy(fakeDevice().device, copy, { packing });
          expect(logical(again, fresh).table).toEqual(Array.from(fresh.table));
          return;
        }
        expect(ok).toBe(true);
        const got = logical(buffers, fresh);
        expect(got.table).toEqual(Array.from(fresh.table));
        expect(got.data).toEqual(Array.from(fresh.data));
        if (packing.startsWith('packed')) {
          const reference = logical(uploadSceneCopy(fakeDevice().device, fresh, { packing }), fresh);
          expect(got.header).toEqual(reference.header);
        }
        // The surface data (indices and vertices) is never written: split in place only touches the table buffer.
        if (path === 'in-place' && packing === 'split') for (const w of mine.writes) expect(w.offset + w.size <= fresh.table.byteLength).toBe(true);
      });
    }
  }

  it('shown then hidden again: the second update fits the buffers the first one grew past (an upload of the larger copy keeps its size)', () => {
    const shown = withInstance(fixture(), 5, { visible: true });
    const copy = buildSceneCopy(shown);
    const mine = fakeDevice();
    const buffers = uploadSceneCopy(mine.device, copy, { packing: 'split' });
    const hidden = withInstance(shown, 5, { visible: false });
    const down = updateSceneCopy(copy, hidden, { instances: [5] });
    expect(writeSceneCopyUpdate(mine.device, buffers, copy, down)).toBe(true);
    const up = updateSceneCopy(copy, shown, { instances: [5] });
    expect(writeSceneCopyUpdate(mine.device, buffers, copy, up)).toBe(true);
    const fresh = buildSceneCopy(shown);
    expect(logical(buffers, fresh).table).toEqual(Array.from(fresh.table));
    expect(logical(buffers, fresh).data).toEqual(Array.from(fresh.data));
    expect(copy.table[SCENE_HEADER.lightCount]).toBe(fresh.table[SCENE_HEADER.lightCount]);
  });

  it('rebuilt textures ask for a new upload', () => {
    const before = fixture();
    const copy = buildSceneCopy(before);
    const mine = fakeDevice();
    const buffers = uploadSceneCopy(mine.device, copy, { packing: 'split' });
    mine.writes.length = 0;
    const update = updateSceneCopy(copy, withInstance(before, 6, { objectToWorld: translate(2, 0, 0) }), { instances: [6] });
    expect(writeSceneCopyUpdate(mine.device, buffers, copy, { ...update, texturesChanged: true })).toBe(false);
    expect(mine.writes).toHaveLength(0);
  });
});
