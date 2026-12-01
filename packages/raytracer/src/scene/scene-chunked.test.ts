/**
 * Chunked scene copy data (P1.4e, V515): the packing strings, the chunk twin, the generated WGSL and the choice of K.
 * The GPU side (every accessor bit-exact on a forced small chunk size, both table placements) is `--page scene-copy chunk=14`.
 */
import { describe, expect, it } from 'vitest';
import { buildCaps } from '../caps/index.ts';
import { rtModuleStorageBuffers, rtModuleWgsl, rtSceneEntries } from '../trace/index.ts';
import { DEFAULT_SCENE_PACKING, parseScenePacking, sceneCopyChunkedPacking, sceneCopyStorageBuffers, scenePackingChunks, scenePackingIsPacked, type SceneCopyPacking } from './constants.ts';
import { chooseSceneCopyPacking, rtSceneCopyLayoutEntries } from './gpu.ts';
import { buildSceneCopy, chunkSceneData, packSceneCopy, packedSceneCopyBytes, readChunkedDataWord, type SceneCopy } from './scene-copy.ts';
import { rtApplyScenePacking, rtChunkSceneData, rtPackSceneAccess, rtSceneBufferBindings, rtSceneWgsl } from './scene-wgsl.ts';
import { balanced } from '../wgsl-names.testutil.ts';

const caps = buildCaps({ features: new Set(['subgroups']), limits: {} }, new Set());
const slot = { group: 1, firstBinding: 0 };
const layout = { normals: true, uvs: true, positions: true };
const textures = { buckets: [{ width: 8, height: 8, colorSpace: 'srgb' as const, wrap: 'repeat' as const, layers: 1, mipLevels: 4 }] };
const ID = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** A grid of n x n quads (2 n^2 triangles), one in sixteen emissive (a light map), a sun and a 16 x 8 environment map: indices, vertices, a light map and an env map all in `data`. */
function gridScene(n: number): SceneCopy {
  const side = n + 1;
  const positions = new Float32Array(side * side * 3);
  const normals = new Float32Array(side * side * 3);
  const uvs = new Float32Array(side * side * 2);
  for (let j = 0; j < side; j++) {
    for (let i = 0; i < side; i++) {
      const v = j * side + i;
      positions.set([i, 0.1 * Math.sin(i + 2 * j), j], v * 3);
      normals.set([0, 1, 0], v * 3);
      uvs.set([i / n, j / n], v * 2);
    }
  }
  const indices: number[] = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * side + i;
      indices.push(a, a + side, a + 1, a + 1, a + side, a + side + 1);
    }
  }
  const triangles = indices.length / 3;
  const triangleMaterials = Uint16Array.from({ length: triangles }, (_, t) => (t % 16 === 0 ? 1 : 0xffff));
  const env = new Float32Array(16 * 8 * 3).map((_, k) => 0.5 + ((k * 7) % 13) / 13);
  return buildSceneCopy({
    meshes: [{ positions, indices: Uint32Array.from(indices), normals, uvs, triangleMaterials }],
    instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: ID, material: 0 }],
    materials: [{}, { emissionColor: [1, 2, 3] }],
    sun: { direction: [0, -1, 0], irradiance: [1, 1, 1] },
    environment: { map: { width: 16, height: 8, channels: 3, data: env } },
  });
}

describe('chunked packing strings', () => {
  it('parse, build and count', () => {
    expect(sceneCopyChunkedPacking('split', 3, 14)).toBe('split:3x14');
    expect(parseScenePacking('packed:4x25')).toEqual({ base: 'packed', chunks: 4, chunkWordsLog2: 25 });
    expect(parseScenePacking('split')).toEqual({ base: 'split', chunks: 0, chunkWordsLog2: 0 });
    expect(scenePackingChunks('packed')).toBe(0);
    expect(scenePackingChunks('split:2x20')).toBe(2);
    expect(scenePackingIsPacked('packed:2x20')).toBe(true);
    expect(scenePackingIsPacked('split:2x20')).toBe(false);
    expect(scenePackingIsPacked('split')).toBe(false);
    expect(() => parseScenePacking('packed:0x14' as SceneCopyPacking)).toThrow(RangeError);
    expect(() => parseScenePacking('split:2x1' as SceneCopyPacking)).toThrow(RangeError);
    expect(() => parseScenePacking('split:2x31' as SceneCopyPacking)).toThrow(RangeError);
    expect(() => parseScenePacking('split:300x30' as SceneCopyPacking)).toThrow(/u32/); // more than 2^32 words: an index would wrap
    expect(() => parseScenePacking('chunked' as SceneCopyPacking)).toThrow(/unknown/);
  });

  it('costs one storage binding per chunk, in every budget helper', () => {
    expect(sceneCopyStorageBuffers('split')).toBe(2);
    expect(sceneCopyStorageBuffers('packed')).toBe(1);
    expect(sceneCopyStorageBuffers('split:3x20')).toBe(4);
    expect(sceneCopyStorageBuffers('packed:3x20')).toBe(4);
    expect(rtSceneBufferBindings('packed:5x20')).toBe(6);
    expect(rtSceneEntries('packed:2x20')).toHaveLength(3);
    expect(rtSceneEntries('split:2x20')).toHaveLength(3);
    const base = rtModuleStorageBuffers({ scene: { slot, layout, packing: 'packed' } });
    expect(rtModuleStorageBuffers({ scene: { slot, layout, packing: 'packed:4x20' } })).toBe(base + 4);
    expect(rtModuleStorageBuffers({ scene: { slot, layout, packing: 'split:4x20' } })).toBe(base + 4);
    expect(rtSceneCopyLayoutEntries(0, null, 'packed:3x20').map((e) => e.binding)).toEqual([0, 1, 2, 3]);
    expect(rtSceneCopyLayoutEntries(0, textures, 'split:2x20').map((e) => e.binding)).toEqual([0, 1, 2, 3, 4]); // the texture + sampler follow the chunks
    expect(DEFAULT_SCENE_PACKING).toBe('packed'); // chunking is opt-in
  });
});

describe('chunk twin', () => {
  const copy = gridScene(40);
  it('every data word reads back through its chunk, for sizes that straddle triangles, vertices and the env map', () => {
    expect(copy.data.length).toBeGreaterThan(10_000);
    for (const log2 of [2, 3, 7, 10, 12, 14]) {
      const chunks = Math.ceil(copy.data.length / 2 ** log2);
      const pieces = chunkSceneData(copy.data, chunks, log2);
      expect(pieces).toHaveLength(chunks);
      expect(pieces.reduce((n, p) => n + p.length, 0)).toBe(copy.data.length);
      for (let i = 0; i < copy.data.length; i++) if (readChunkedDataWord(pieces, log2, i) !== copy.data[i]) throw new Error(`log2 ${log2} word ${i}`);
    }
  });

  it('extra chunks past the end are empty, too few chunks throw', () => {
    expect(chunkSceneData(copy.data, Math.ceil(copy.data.length / 4096) + 2, 12).slice(-2).map((p) => p.length)).toEqual([0, 0]);
    expect(() => chunkSceneData(copy.data, 2, 10)).toThrow(RangeError);
  });

  it('the packed table buffer of a chunked copy is header + table only', () => {
    const p = packSceneCopy(copy, { dataInline: false });
    expect(p.byteLength).toBe(packedSceneCopyBytes(copy, { dataInline: false }));
    expect(p.byteLength).toBe(16 + copy.table.byteLength);
    expect(p.byteLength).toBeLessThan(packedSceneCopyBytes(copy));
    expect(Array.from(p.words.subarray(p.tableBase * 4))).toEqual(Array.from(copy.table));
  });
});

describe('chunked WGSL', () => {
  const chunked = (packing: SceneCopyPacking, extra = {}) => rtModuleWgsl(caps, { triangleLeaves: 'indexed', scene: { slot, layout, packing, ...extra }, shade: true });

  it('split:KxN keeps rtSceneTable and binds one rtSceneData<c> per chunk, with the chunk pick as rtSceneWord', () => {
    const code = chunked('split:3x14');
    expect(balanced(code)).toBe(true);
    expect(code).toContain('var<storage, read> rtSceneTable: array<vec4u>;');
    for (let c = 0; c < 3; c++) expect(code).toContain(`@group(1) @binding(${1 + c}) var<storage, read> rtSceneData${c}: array<u32>;`);
    expect(code).toMatch(/fn rtSceneWord\(i: u32\) -> u32 \{\s*let o = i & 0x3fffu;\s*switch \(i >> 14u\)/);
    expect(code).not.toMatch(/rtSceneData\[/);
    expect(code).toContain('rtSceneTable[1]');
    expect(code).not.toMatch(/rtScene\[/);
    expect(code).toMatch(/rtSceneWord\(/);
  });

  it('packed:KxN reads the table from rtScene (header + table) and the data from the chunks; textures follow the chunks', () => {
    const code = chunked('packed:2x12', { textures });
    expect(balanced(code)).toBe(true);
    expect(code).toContain('@group(1) @binding(0) var<storage, read> rtScene: array<vec4u>;');
    expect(code).toContain('@group(1) @binding(1) var<storage, read> rtSceneData0: array<u32>;');
    expect(code).toContain('@group(1) @binding(2) var<storage, read> rtSceneData1: array<u32>;');
    expect(code).toContain('@group(1) @binding(3) var rtTex0: texture_2d_array<f32>;');
    expect(code).toContain('@group(1) @binding(4) var rtSmp0: sampler;');
    expect(code).not.toMatch(/rtSceneTable|rtSceneData\[/);
    expect(code).not.toMatch(/rtScene\[rtScene\[0\]/); // no data region in the buffer
    const bindings = [...code.matchAll(/@group\(1\)\s*@binding\((\d+)\)/g)].map((m) => Number(m[1]));
    expect(bindings).toEqual([0, 1, 2, 3, 4]);
  });

  it('one chunk is a plain lookup (no mask, no switch)', () => {
    const code = rtSceneWgsl({ group: 0, firstBinding: 0, packing: 'split:1x20' });
    expect(code).toMatch(/fn rtSceneWord\(i: u32\) -> u32 \{\s*return rtSceneData0\[i\];\s*\}/);
    expect(code).not.toContain('switch');
  });

  it('the generated pick is the twin: mask, shift and case order read the chunk the TypeScript twin reads', () => {
    const copy = gridScene(12);
    for (const [packing, log2, chunks] of [['split:6x10', 10, 6], ['packed:9x9', 9, 9], ['split:3x13', 13, 3]] as const) {
      const real = Math.ceil(copy.data.length / 2 ** log2);
      expect(real).toBeLessThanOrEqual(chunks);
      const text = rtSceneWgsl({ group: 0, firstBinding: 0, packing });
      const mask = Number(/let o = i & (0x[0-9a-f]+)u;/.exec(text)![1]);
      const shift = Number(/switch \(i >> (\d+)u\)/.exec(text)![1]);
      const cases = [...text.matchAll(/case (\d+)u: \{\s*return rtSceneData(\d+)\[o\];/g)].map((m) => [Number(m[1]), Number(m[2])]);
      expect(cases.map(([a, b]) => a === b)).toEqual(Array(chunks - 1).fill(true));
      expect(text).toContain(`default: {\n            return rtSceneData${chunks - 1}[o];`);
      const pieces = chunkSceneData(copy.data, chunks, log2);
      // The generated function, evaluated: chunk = case of (i >> shift) else the last one, word = i & mask.
      const evaluate = (i: number) => (pieces[Math.min(i >>> shift, chunks - 1)] as Uint32Array)[i & mask] as number;
      for (let i = 0; i < copy.data.length; i++) if (evaluate(i) !== copy.data[i]) throw new Error(`${packing} word ${i}`);
      expect(mask).toBe(2 ** log2 - 1);
      expect(shift).toBe(log2);
    }
  });

  it('the rewrites: chunk-only keeps the table accessors, packing rewrites both, split is untouched, and all are idempotent', () => {
    const src = 'let a = rtSceneTable[rtSceneTable[3].z + slot]; let b = bitcast<f32>(rtSceneData[base + (k - 1u) * stride]);';
    expect(rtChunkSceneData(src)).toBe('let a = rtSceneTable[rtSceneTable[3].z + slot]; let b = bitcast<f32>(rtSceneWord(base + (k - 1u) * stride));');
    expect(rtApplyScenePacking(src, 'split')).toBe(src);
    expect(rtApplyScenePacking(src, 'packed')).toBe(rtPackSceneAccess(src));
    expect(rtApplyScenePacking(src, 'packed:3x12')).toBe(rtPackSceneAccess(src));
    expect(rtApplyScenePacking(src, 'split:3x12')).toBe(rtChunkSceneData(src));
    const once = rtChunkSceneData('rtSceneData[rtSceneTable[record + 7u].x + triangle]');
    expect(once).toBe('rtSceneWord(rtSceneTable[record + 7u].x + triangle)');
    expect(rtChunkSceneData(once)).toBe(once);
    expect(() => rtChunkSceneData('rtSceneData[i')).toThrow(/unbalanced/);
  });

  it('the default text does not change: split and packed modules are what they were', () => {
    const plain = rtModuleWgsl(caps, { triangleLeaves: 'indexed', scene: { slot, layout }, shade: true });
    expect(plain).toBe(rtModuleWgsl(caps, { triangleLeaves: 'indexed', scene: { slot, layout, packing: 'packed' }, shade: true }));
    expect(plain).not.toMatch(/rtSceneData\d/);
    expect(chunked('split')).toContain('rtSceneData: array<u32>');
  });
});

describe('chooseSceneCopyPacking', () => {
  const copy = gridScene(40);
  const MiB = 2 ** 20;
  const device = (binding: number, stage = 16) => ({ limits: { maxStorageBufferBindingSize: binding, maxBufferSize: 4 * binding, maxStorageBuffersPerShaderStage: stage } });

  it('returns the plain packing while the copy fits one binding', () => {
    expect(chooseSceneCopyPacking(device(128 * MiB), copy)).toBe('packed');
    expect(chooseSceneCopyPacking(device(128 * MiB), copy, { base: 'split' })).toBe('split');
  });

  it('chunks past the limit: the largest power-of-two chunk under it, as many as the data needs', () => {
    const tiny = 32 * 1024;
    const packing = chooseSceneCopyPacking(device(tiny), copy, { base: 'split', bindingLimit: tiny });
    const { base, chunks, chunkWordsLog2 } = parseScenePacking(packing);
    expect(base).toBe('split');
    expect(chunkWordsLog2).toBe(13); // 2^13 words = 32 KiB
    expect(chunks).toBe(Math.ceil(copy.data.length / 2 ** 13));
    expect(chunks).toBeGreaterThan(1);
    // Packed: the table + header must fit, then the same chunking.
    expect(chooseSceneCopyPacking(device(tiny), copy, { bindingLimit: tiny })).toBe(`packed:${chunks}x13`);
  });

  it('forces chunks of a chosen size even when the copy fits (tests, spreading a scene over smaller buffers)', () => {
    expect(chooseSceneCopyPacking(device(128 * MiB), copy, { chunkWordsLog2: 12 })).toBe(`packed:${Math.ceil(copy.data.length / 4096)}x12`);
  });

  it('counts the storage-buffer budget: scene buffers + the kernel\'s others against the stage limit', () => {
    const chunks = Math.ceil(copy.data.length / 4096);
    expect(() => chooseSceneCopyPacking(device(128 * MiB, chunks + 3), copy, { chunkWordsLog2: 12, otherStorageBuffers: 3 })).toThrow(new RegExp(`${1 + chunks} scene copy storage buffers \\+ 3 other = ${4 + chunks}, over the ${chunks + 3}`));
    expect(() => chooseSceneCopyPacking(device(128 * MiB, 8), copy, { chunkWordsLog2: 12, otherStorageBuffers: 3, stageLimit: 64 })).not.toThrow();
    expect(() => chooseSceneCopyPacking(device(128 * MiB, 64), copy, { chunkWordsLog2: 12, otherStorageBuffers: 3, stageLimit: chunks + 3 })).toThrow(new RegExp(`over the ${chunks + 3} storage buffers`));
  });

  it('refuses a table over the limit (only the data is chunked) and a chunk over the limit', () => {
    expect(() => chooseSceneCopyPacking(device(1024), copy, { bindingLimit: 1024 })).toThrow(/table is .* over the storage binding limit/);
    expect(() => chooseSceneCopyPacking(device(128 * MiB), copy, { chunkWordsLog2: 28, bindingLimit: 64 * MiB })).toThrow(/over the storage binding limit/);
    expect(() => chooseSceneCopyPacking(device(128 * MiB), copy, { chunkWordsLog2: 1 })).toThrow(/outside/);
  });
});
