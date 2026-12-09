import { describe, expect, it } from 'vitest';
import { buildSceneCopy } from './scene-copy.ts';
import type { SceneCopyInput } from './scene-copy.ts';
import { rtSceneWgsl } from './scene-wgsl.ts';
import {
  TEXTURE_WORD_SET1,
  TEXTURE_WORD_SET1_NORMAL,
  buildSceneTextures,
  packTextureSlot,
  sampleSceneTexture,
  textureLayoutOf,
  triangleTextureFrame,
  unpackTextureSlot,
  uvFrameMatrix,
  uvTransformMatrix,
  type TextureInput,
} from './texture.ts';
import { rtSurfaceWgsl } from '../trace/wgsl-source.ts';
import { buildSurfaceTable, readSurfaceFromTable, referenceSurface, surfaceVertexOffsets } from '../trace/surface-table.ts';
import { MESH_FLAG, SURFACE } from '../trace/constants.ts';

/** 16 x 16 asymmetric marker texture: R = x, G = y, B = (x + y) % 2, so every orientation error shows. */
function marker(extra: Partial<TextureInput> = {}): TextureInput {
  const w = 16;
  const data = new Uint8Array(w * w * 4);
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) data.set([x * 16, y * 16, ((x + y) & 1) * 255, 255], (y * w + x) * 4);
  return { width: w, height: w, data, colorSpace: 'srgb', ...extra };
}

const quad = () => ({
  positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]),
  normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
  indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
  uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
});
const identity = (): number[] => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const copyInput = (textures: TextureInput[], material: Record<string, unknown>, uvs1?: Float32Array): SceneCopyInput => ({
  meshes: [{ ...quad(), ...(uvs1 ? { uvs1 } : {}) }],
  instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: identity(), material: 0 }],
  materials: [material as never],
  textures,
});

describe('texCoord 1: the second uv set per texture slot (P1.4c1)', () => {
  it('a scene whose slots all read set 0 is byte-identical: no layout flag, same table and fingerprint', () => {
    const plain = buildSceneCopy(copyInput([marker()], { baseColorTexture: 0 }));
    const zero = buildSceneCopy(copyInput([marker({ texCoord: 0 })], { baseColorTexture: 0 }));
    expect(zero.textureLayout).not.toHaveProperty('uvSets');
    expect(zero.table).toEqual(plain.table);
    expect(zero.fingerprint).toBe(plain.fingerprint);
  });

  it('texCoord 1 sets bit 31 of the slot record (bit 30 for a normal map) and the layout flag; unpack masks the mip count', () => {
    const copy = buildSceneCopy(copyInput([marker(), marker({ texCoord: 1 }), marker({ texCoord: 1, colorSpace: 'linear' })], { baseColorTexture: 0, emissionTexture: 1, normalTexture: 2 }, new Float32Array([0, 0, 0, 1, 1, 1, 1, 0])));
    expect(copy.textureLayout?.uvSets).toBe(true);
    const slots = copy.textures!.slots;
    const words = new Uint32Array(12);
    packTextureSlot(slots[0]!, words, 0);
    packTextureSlot(slots[1]!, words, 4);
    packTextureSlot(slots[2]!, words, 8);
    const mips = slots[0]!.mipLevels;
    expect(words[3]).toBe(mips);
    expect(words[7]).toBe((mips | TEXTURE_WORD_SET1) >>> 0);
    expect(words[11]).toBe((mips | TEXTURE_WORD_SET1 | TEXTURE_WORD_SET1_NORMAL) >>> 0);
    expect(unpackTextureSlot(words, 4).mipLevels).toBe(mips);
    expect(unpackTextureSlot(words, 8).mipLevels).toBe(mips);
  });

  it('a texture that reads set 1 as a normal map and as another map is refused', () => {
    expect(() => buildSceneCopy(copyInput([marker({ colorSpace: 'linear', texCoord: 1 })], { roughnessMetalTexture: 0, normalTexture: 0 }))).toThrow(/both as a normal map/);
  });

  it('the CPU twin reads set 1 slots at the second uv, and falls back to the first set without one', () => {
    const s = buildSceneTextures([marker(), marker({ texCoord: 1 })], { mips: 'cpu' });
    expect(s.uvSets).toBe(true);
    const a = sampleSceneTexture(s, 1, 0.3, 0.2, 0, { uv: [0.8, 0.6] });
    expect(a).toEqual(sampleSceneTexture(s, 0, 0.8, 0.6));
    expect(a).not.toEqual(sampleSceneTexture(s, 0, 0.3, 0.2));
    expect(sampleSceneTexture(s, 1, 0.3, 0.2)).toEqual(sampleSceneTexture(s, 0, 0.3, 0.2));
    // Set 0 slots ignore the second uv.
    expect(sampleSceneTexture(s, 0, 0.3, 0.2, 0, { uv: [0.8, 0.6] })).toEqual(sampleSceneTexture(s, 0, 0.3, 0.2));
  });

  it('the uv transform of a slot applies to the chosen set', () => {
    const m = uvTransformMatrix([0.25, 0], 0, [1, 1]);
    const s = buildSceneTextures([marker({ texCoord: 1, uvTransform: m })], { mips: 'cpu' });
    const plain = buildSceneTextures([marker()], { mips: 'cpu' });
    expect(sampleSceneTexture(s, 0, 0.1, 0.1, 0, { uv: [0.4, 0.7] })).toEqual(sampleSceneTexture(plain, 0, 0.65, 0.7));
  });

  it('uvFrameMatrix: identity for equal sets, a rotation for swapped axes, a flip for a mirrored set', () => {
    const p = [[0, 0, 0], [1, 0, 0], [0, 0, 1]];
    const n = [0, 1, 0];
    const f = (uv: number[][]) => triangleTextureFrame(p[0]!, p[1]!, p[2]!, uv[0]!, uv[1]!, uv[2]!);
    const base = f([[0, 0], [1, 0], [0, 1]]);
    const same = uvFrameMatrix(n, base, base);
    expect(same.map((v) => Math.round(v * 1e9) / 1e9)).toEqual([1, 0, 0, 1]);
    const swapped = uvFrameMatrix(n, base, f([[0, 0], [0, 1], [1, 0]]));
    // Set 1's u runs along world z: T1 = (0,0,1) while T0 = (1,0,0), so the frames are a quarter turn (or a mirror) apart.
    expect(Math.abs(swapped[0])).toBeLessThan(1e-9);
    expect(Math.abs(swapped[3])).toBeLessThan(1e-9);
    expect(Math.abs(swapped[1] * swapped[2])).toBeCloseTo(1, 9);
    const mirrored = uvFrameMatrix(n, base, f([[1, 0], [0, 0], [1, 1]]));
    expect(mirrored[0] * mirrored[3] - mirrored[1] * mirrored[2]).toBeCloseTo(-1, 9);
  });

  it('surface table: a second uv set adds 2 floats per vertex after the tangent, and the decode matches the oracle', () => {
    const uvs1 = new Float32Array([0.5, 0.25, 0.1, 0.9, 0.7, 0.3, 0.2, 0.8]);
    const meshes = [{ ...quad(), uvs1 }, { ...quad() }];
    const instances = [{ instanceIndex: 0, meshIndex: 0, objectToWorld: identity() }, { instanceIndex: 1, meshIndex: 1, objectToWorld: identity() }];
    const withSet = buildSurfaceTable(meshes, instances);
    const without = buildSurfaceTable([quad()], [instances[0]!]);
    expect(withSet.layout.uvs1).toBe(true);
    expect(without.layout).not.toHaveProperty('uvs1');
    expect(withSet.vertexStride - without.vertexStride).toBe(2);
    expect(surfaceVertexOffsets(without.layout).stride).toBe(without.vertexStride);
    expect(withSet.table[(withSet.table[1] as number) * 4 + 2]).toBe(MESH_FLAG.HAS_NORMALS | MESH_FLAG.HAS_UVS | MESH_FLAG.HAS_UVS1);
    const hit = { t: 1, instance: 0, triangle: 1, barycentrics: [0.3, 0.2] as const, frontFace: true, material: 0, normal: [0, 1, 0] as const };
    const ray = { origin: [0, 1, 0] as const, direction: [0, -1, 0] as const };
    const got = readSurfaceFromTable(withSet, hit, ray, SURFACE.ALL);
    const want = referenceSurface(meshes, instances, hit, ray);
    expect(got.uv1).toBeDefined();
    got.uv1!.forEach((v, k) => expect(v).toBeCloseTo(want.uv1![k] as number, 6));
    // A mesh without the set reads its first (the shader's fallback).
    const other = readSurfaceFromTable(withSet, { ...hit, instance: 1 }, ray, SURFACE.ALL);
    expect(other.uv1).toEqual(other.uv);
  });

  it('the WGSL text: set 1 slots read rtUv1; a layout without uvSets has none of it, and neither does its surface decode', () => {
    const s = buildSceneTextures([marker(), marker({ texCoord: 1 })]);
    const text = rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(s) });
    expect(text).toContain('var<private> rtUv1: vec4f;');
    expect(text).toContain('0x80000000u');
    const plain = rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(buildSceneTextures([marker()])) });
    expect(plain).not.toMatch(/rtUv1|0x80000000u/);
    const both = buildSceneTextures([marker({ texCoord: 1, uvTransform: uvTransformMatrix([0.1, 0], 0.3, [1, 1]) })]);
    const xf = rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(both) });
    expect(xf).toContain('0xc0000000u');
    expect(xf).toContain('0x3fffffffu');
    expect(rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(both), packing: 'packed' })).not.toContain('rtSceneTable');
    const surfaceOpts = { vertexStride: 13, normalOffset: 0, uvOffset: 3, positionOffset: 5, headerVec4s: 4 };
    expect(rtSurfaceWgsl(surfaceOpts)).not.toMatch(/rtUv1|HAS_UVS1/);
    const sets = rtSurfaceWgsl({ ...surfaceOpts, uvSets: true, uvs1: true, uv1Offset: 11 });
    expect(sets).toContain('RT_MESH_HAS_UVS1');
    expect(sets).toContain('fn rtUvFrame(');
    const noMeshSet = rtSurfaceWgsl({ ...surfaceOpts, uvSets: true });
    expect(noMeshSet).toContain('rtUv1 = vec4f(s.uv, 1.0, 0.0);');
    expect(noMeshSet).not.toContain('RT_MESH_HAS_UVS1');
  });
});
