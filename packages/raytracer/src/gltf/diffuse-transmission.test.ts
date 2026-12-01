import { describe, expect, it } from 'vitest';
import { gltfMaterialToOpenPbr } from './material.ts';
import { openPbrToRtMaterial } from './material.ts';
import { MATERIAL_FLAG, MATERIAL_RECORD_WORDS, createMaterial, packMaterial, unpackMaterial } from '../scene/material.ts';

describe('KHR_materials_diffuse_transmission reaches the material record (P2.29)', () => {
  it('factor and colour travel glTF -> OpenPBR subsurface -> record -> record decode', () => {
    const { params } = gltfMaterialToOpenPbr({
      pbrMetallicRoughness: { baseColorFactor: [0.5, 0.4, 0.3, 1], metallicFactor: 0 },
      extensions: { KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: 0.4, diffuseTransmissionColorFactor: [1, 0.5, 0.25] } },
    });
    const m = createMaterial(openPbrToRtMaterial(params));
    expect(m.subsurfaceWeight).toBe(0.4);
    expect(m.subsurfaceColor).toEqual([1, 0.5, 0.25]);
    expect(m.thinWalled).toBe(true);
    const words = new Uint32Array(MATERIAL_RECORD_WORDS);
    packMaterial(m, words);
    expect(words[10]! & MATERIAL_FLAG.subsurface).toBe(MATERIAL_FLAG.subsurface);
    const back = unpackMaterial(words);
    expect(back.subsurfaceWeight).toBeCloseTo(0.4, 6);
    expect(back.subsurfaceColor[1]).toBeCloseTo(0.5, 4);
    expect(back.subsurfaceColor[2]).toBeCloseTo(0.25, 4);
  });

  it('a material without the extension keeps the default record words 29-31 (all zero)', () => {
    const words = new Uint32Array(MATERIAL_RECORD_WORDS);
    packMaterial(createMaterial(openPbrToRtMaterial({})), words);
    expect([words[29], words[30], words[31]]).toEqual([0, 0, 0]);
    expect(words[10]! & MATERIAL_FLAG.subsurface).toBe(0);
  });
});
