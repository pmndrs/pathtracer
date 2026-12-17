// Issue #52: opt-in glTF occlusion map in `rtShade` (`shade.occlusion`), the scene copy's occlusion table and the TS twin.
import { describe, expect, it } from 'vitest';
import { buildCaps } from '../caps/index.ts';
import { TEXTURE_SLOT_NONE } from '../scene/constants.ts';
import { createMaterial, occlusionFactor, packMaterialOcclusion, unpackMaterialOcclusion } from '../scene/material.ts';
import { buildSceneCopy, readMaterial, readMaterialOcclusion, type SceneCopyInput } from '../scene/scene-copy.ts';
import { updateSceneCopy } from '../scene/scene-update.ts';
import type { TextureInput } from '../scene/texture.ts';
import { rtModuleWgsl } from '../trace/index.ts';
import { makeShadePoint, shade, type ShadeVisible } from './shade.ts';
import { rtShadeWgsl } from './shade-wgsl.ts';

const caps = buildCaps({ features: new Set(), limits: {} }, new Set());
const slot = { group: 1, firstBinding: 0 };

const solid = (value: number, colorSpace: 'linear' | 'srgb' = 'linear'): TextureInput => ({ width: 4, height: 4, data: new Uint8Array(64).fill(value), colorSpace });
/** A ground quad (y = 0, normal +y, uvs) and `materials`; textures as given. */
function plane(materials: SceneCopyInput['materials'], textures: TextureInput[], instanceMaterial = 0): SceneCopyInput {
  return {
    meshes: [{ positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]), normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]), uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), indices: new Uint32Array([0, 2, 1, 0, 3, 2]) }],
    instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: instanceMaterial }],
    materials,
    textures,
    sun: { direction: [-0.3, -0.8, -0.2], irradiance: [2, 2, 2] },
    environment: { radiance: [0.3, 0.4, 0.5], scale: 1 },
  };
}

describe('glTF occlusion factor (twin)', () => {
  it('is 1 + strength * (texel - 1): 1 at texel 1 or strength 0, the texel at strength 1', () => {
    expect(occlusionFactor(1, 0.7)).toBe(1);
    expect(occlusionFactor(0.25, 0)).toBe(1);
    expect(occlusionFactor(0.25, 1)).toBe(0.25);
    expect(occlusionFactor(0, 0.5)).toBe(0.5);
    expect(occlusionFactor(128 / 255, 0.5)).toBeCloseTo(1 + 0.5 * (128 / 255 - 1), 7);
  });

  it('packs slot and strength and unpacks them (the WGSL fetch twin)', () => {
    const words = new Uint32Array(4);
    packMaterialOcclusion({ occlusionTexture: 3, occlusionStrength: 0.375 }, words);
    expect(unpackMaterialOcclusion(words)).toEqual({ slot: 3, strength: 0.375 });
    packMaterialOcclusion({}, words);
    expect(unpackMaterialOcclusion(words)).toEqual({ slot: TEXTURE_SLOT_NONE, strength: 1 });
  });
});

describe('scene copy occlusion table', () => {
  it('is absent (no layout flag, same table) when no material names an occlusion map', () => {
    const plain = buildSceneCopy(plane([{}], [solid(255)]));
    expect(plain.textureLayout?.occlusion).toBeUndefined();
    expect(readMaterialOcclusion(plain, 0)).toBeNull();
    // A strength without a map changes nothing either.
    const strengthOnly = buildSceneCopy(plane([{ occlusionStrength: 0.5 }], [solid(255)]));
    expect([...strengthOnly.table]).toEqual([...plain.table]);
    expect(strengthOnly.fingerprint).toBe(plain.fingerprint);
  });

  it('is the last section, one vec4 per material + the default, read back through the header', () => {
    const copy = buildSceneCopy(plane([{ occlusionTexture: 0, occlusionStrength: 0.25 }, {}], [solid(128)]));
    expect(copy.textureLayout?.occlusion).toBe(true);
    expect(readMaterialOcclusion(copy, 0)).toEqual({ slot: 0, strength: 0.25 });
    expect(readMaterialOcclusion(copy, 1)).toEqual({ slot: TEXTURE_SLOT_NONE, strength: 1 });
    expect(readMaterialOcclusion(copy, 99)).toEqual({ slot: TEXTURE_SLOT_NONE, strength: 1 }); // default record
    expect(copy.sections.vec4s * 4).toBe(copy.table.length);
    expect(readMaterialOcclusion(copy, 0)).not.toBeNull();
    // With the extension table in front of it (P1.4c5) both read back.
    const ext = buildSceneCopy(plane([{ occlusionTexture: 0, occlusionStrength: 0.5, coatTexture: 0 }, {}], [solid(128)]));
    expect(ext.textureLayout?.ext).toBe(true);
    expect(readMaterialOcclusion(ext, 0)).toEqual({ slot: 0, strength: 0.5 });
    expect(readMaterial(ext, 0).coatTexture).toBe(0);
  });

  it('refuses an sRGB occlusion texture and a missing slot', () => {
    expect(() => buildSceneCopy(plane([{ occlusionTexture: 0 }], [solid(128, 'srgb')]))).toThrow(/needs linear/);
    expect(() => buildSceneCopy(plane([{ occlusionTexture: 2 }], [solid(128)]))).toThrow(/occlusionTexture = 2/);
  });

  it('updateSceneCopy: an in-place strength edit equals a rebuild; the table appearing rebuilds', () => {
    const textures = [solid(128)];
    const input = plane([{ occlusionTexture: 0, occlusionStrength: 0.25 }, {}], textures);
    const copy = buildSceneCopy(input);
    const next = { ...input, materials: [{ occlusionTexture: 0, occlusionStrength: 0.75 }, {}] };
    const update = updateSceneCopy(copy, next, { materials: [0] });
    expect(update.path).toBe('in-place');
    expect([...copy.table]).toEqual([...buildSceneCopy(next).table]);
    expect(readMaterialOcclusion(copy, 0)).toEqual({ slot: 0, strength: 0.75 });
    const plainInput = plane([{}, {}], textures);
    const plain = buildSceneCopy(plainInput);
    const grow = updateSceneCopy(plain, { ...plainInput, materials: [{ occlusionTexture: 0 }, {}] }, { materials: [0] });
    expect(grow.path).toBe('rebuilt');
    expect(plain.textureLayout?.occlusion).toBe(true);
  });
});

describe('rtShade WGSL: occlusion is opt-in', () => {
  const copy = buildSceneCopy(plane([{ occlusionTexture: 0, occlusionStrength: 0.5 }], [solid(128)]));
  const scene = { slot, layout: copy.layout, textures: copy.textureLayout };
  const mod = (shade: object, s: object = scene) => rtModuleWgsl(caps, { scene: s as never, shade });

  it('off: the text does not depend on the occlusion table (byte-identical)', () => {
    const { occlusion: _drop, ...withoutTable } = copy.textureLayout as NonNullable<typeof copy.textureLayout>;
    expect(mod({})).toBe(mod({}, { ...scene, textures: withoutTable }));
    expect(mod({ occlusion: false })).toBe(mod({}));
    expect(rtShadeWgsl({})).not.toMatch(/occlusion/i);
  });

  it('on: reads the table at the hit uv and scales the environment sample and the indirect term only', () => {
    const code = mod({ occlusion: true });
    expect(code).toContain('fn rtShadeOcclusion(id: u32, uv: vec2f) -> f32');
    expect(code).toContain('rtTexSample(e.x, uv, 0.0)');
    expect(code).toContain('RT_SURF_UV');
    expect(code).toContain('out.indirect = rtShadeIndirect(p) * p.occlusion;');
    expect(code).toMatch(/if \(pick\.index == rtScene\w*\[\d+u?\]\.z\) \{\s*out\.direct \*= p\.occlusion;/);
    expect(code).not.toMatch(/emission[^\n]*occlusion/);
  });

  it('on without the table (or without textures): occlusion reads 1 and needs no texture code', () => {
    const { occlusion: _drop, ...withoutTable } = copy.textureLayout as NonNullable<typeof copy.textureLayout>;
    for (const s of [{ ...scene, textures: withoutTable }, { slot, layout: { normals: true, uvs: false, positions: true } }]) {
      const code = mod({ occlusion: true }, s);
      expect(code).toMatch(/fn rtShadeOcclusion\(id: u32, uv: vec2f\) -> f32 \{\s*return 1\.0;\s*\}/);
    }
  });
});

describe('rtShade twin: occlusion', () => {
  const copy = buildSceneCopy(plane([{ baseColor: [0.5, 0.5, 0.5], specularWeight: 0 }], []));
  const env = copy.environmentLight;
  const point = (occlusion?: number) => ({ ...makeShadePoint({ material: createMaterial({ baseColor: [0.5, 0.5, 0.5], specularWeight: 0 }), position: [0, 0, 0], shadingNormal: [0, 1, 0], geometricNormal: [0, 1, 0], frontFace: true, rayDirection: [0, -1, 0] }), ...(occlusion !== undefined ? { occlusion } : {}) });
  const visible: ShadeVisible = () => true;
  const indirect = { indirect: () => [0.2, 0.3, 0.4] as [number, number, number] };

  it('scales the environment sample and the indirect hook, never the sun', () => {
    const ao = occlusionFactor(0.25, 0.8);
    let envSeen = 0;
    let sunSeen = 0;
    for (let i = 0; i < 64; i++) {
      const u: [number, number, number] = [(i + 0.5) / 64, ((i * 7) % 64 + 0.5) / 64, ((i * 13) % 64 + 0.5) / 64];
      const plain = shade(copy, point(ao), 'lambert', u, visible, indirect, { cache: 'external' });
      const on = shade(copy, point(ao), 'lambert', u, visible, indirect, { cache: 'external', occlusion: true });
      expect(on.light).toBe(plain.light);
      for (let c = 0; c < 3; c++) expect(on.indirect[c]).toBeCloseTo((plain.indirect[c] as number) * ao, 12);
      const k = on.light === env ? ao : 1;
      if (on.light === env) envSeen++;
      else if (on.light !== 0xffffffff) sunSeen++;
      for (let c = 0; c < 3; c++) expect(on.direct[c]).toBeCloseTo((plain.direct[c] as number) * k, 12);
      expect(on.emission).toEqual(plain.emission);
    }
    expect(envSeen).toBeGreaterThan(0);
    expect(sunSeen).toBeGreaterThan(0);
  });

  it('a point without the factor (or the option off) is the plain result', () => {
    const u: [number, number, number] = [0.9, 0.2, 0.3];
    expect(shade(copy, point(), 'lambert', u, visible, indirect, { cache: 'external', occlusion: true })).toEqual(shade(copy, point(), 'lambert', u, visible, indirect, { cache: 'external' }));
    expect(shade(copy, point(0.1), 'lambert', u, visible, indirect, { cache: 'external' })).toEqual(shade(copy, point(), 'lambert', u, visible, indirect, { cache: 'external' }));
  });
});
