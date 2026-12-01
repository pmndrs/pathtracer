import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { getScene } from '../index.ts';
import { gltfSceneDescFromFile } from '../gltf-scene-desc.ts';
import { sceneDescToCopyInput } from '../to-scene-copy.ts';
import { loadFileGeometry } from '../file-geometry.ts';
import { generateTexture } from '../textures.ts';
import { ASSETS_DIR } from '../assets-dir.ts';
import { buildSceneCopy } from '@pmndrs/raytracer';
import { tier1ExtGltfScenes, tier1ExtNomapGltfScenes } from './gltf-scenes-ext.ts';

const round = (v: unknown): unknown => {
  if (typeof v === 'number') return Number.isInteger(v) ? v : Number(v.toPrecision(7));
  if (Array.isArray(v)) return v.map(round);
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v).filter(([, x]) => x !== undefined).map(([k, x]) => [k, round(x)]));
  return v;
};
const plain = (v: unknown): unknown => JSON.parse(JSON.stringify(v));

describe('Tier 1 wave 3 (extension map) scenes, P1.4c5', () => {
  const names = ['ClearCoatTest-coatmaps', 'SpecularTest-specmaps', 'TransmissionTest-transmap'];
  it('are registered by name, with a -nomap twin each', () => {
    expect(tier1ExtGltfScenes.map((t) => t.scene.name)).toEqual(names);
    expect(tier1ExtNomapGltfScenes.map((t) => t.scene.name)).toEqual(names.map((n) => `${n}-nomap`));
    for (const n of names) {
      expect(getScene(n).tier).toBe(1);
      expect(getScene(`${n}-nomap`).tier).toBe(1);
    }
  });

  it('the maps are on the materials they belong to, and the twin has the same meshes and no extension map', () => {
    const slotsOf = (name: string): Record<string, string[]> => {
      const out: Record<string, string[]> = {};
      for (const [k, m] of Object.entries(getScene(name).materials)) {
        if (m.type !== 'openpbr') continue;
        const ext = ['transmissionTexture', 'clearcoatTexture', 'clearcoatRoughnessTexture', 'specularTexture', 'specularColorTexture', 'sheenColorTexture', 'sheenRoughnessTexture'] as const;
        const have = ext.filter((f) => m[f]);
        if (have.length) out[k] = have.map((f) => `${f}=${m[f]}`);
      }
      return out;
    };
    expect(slotsOf('ClearCoatTest-coatmaps')).toEqual({ m4_Partial_Coated: ['clearcoatTexture=t5_lin'], m7_RoughVariations_Coated: ['clearcoatRoughnessTexture=t1_lin'] });
    expect(slotsOf('SpecularTest-specmaps')).toEqual({ m6_M2_SpecTex: ['specularTexture=t1_lin'], m12_M4_whiteTex: ['specularColorTexture=t2'], m18_M6_yellowTex: ['specularColorTexture=t3'] });
    expect(Object.keys(slotsOf('TransmissionTest-transmap')).sort()).toEqual(['m1_RedTransTexture', 'm5_RedTransTextureRough', 'm9_RedTransTextureMetal']);
    for (const n of names) {
      expect(slotsOf(`${n}-nomap`)).toEqual({});
      expect(getScene(`${n}-nomap`).meshes.map((m) => m.name)).toEqual(getScene(n).meshes.map((m) => m.name));
      // the twin carries every other texture the model has (cloth backdrop, metallic-roughness maps), only the extension ones are gone
      for (const k of Object.keys(getScene(`${n}-nomap`).textures ?? {})) expect(Object.keys(getScene(n).textures!)).toContain(k);
    }
  });

  for (const t of tier1ExtGltfScenes) {
    describe(t.scene.name, () => {
      it('colour maps are sRGB textures, data maps linear (buildSceneCopy would throw otherwise)', () => {
        for (const [k, tex] of Object.entries(t.scene.textures ?? {})) {
          const wantLinear = k.endsWith('_lin');
          expect(tex.colorSpace, k).toBe(wantLinear ? 'linear' : 'srgb');
        }
      });
      it.skipIf(!existsSync(join(ASSETS_DIR, t.model.path)))('equals the scene built from the downloaded model; textures decode; the scene copy takes the slots', () => {
        const { scene, loaded } = gltfSceneDescFromFile(t.model, { ...t.sidecar });
        expect(round(plain(scene))).toEqual(round(plain(t.scene)));
        // the loader maps every extension map of the kept materials (the unmapped ones it notes: clearcoat normal / thickness / occlusion only)
        const kept = loaded.materials.filter((m) => (t.scene.meshes.some((mesh) => mesh.name.startsWith(`m${m.index}_`))));
        for (const m of kept) expect(m.notes.join(' ')).not.toMatch(/not mapped.*(transmissionTexture|clearcoatTexture|clearcoatRoughnessTexture|specularTexture|specularColorTexture)/);
        for (const tex of Object.values(t.scene.textures ?? {})) {
          const g = generateTexture(tex);
          expect([g.width, g.height, g.data.length]).toEqual([tex.width, tex.height, tex.width * tex.height * 4]);
        }
        const input = sceneDescToCopyInput(t.scene, { resolveFile: (g) => loadFileGeometry(g).mesh });
        const copy = buildSceneCopy(input);
        expect(copy.textureLayout?.ext).toBe(true);
        t.scene.meshes.forEach((mesh, i) => expect(!!input.meshes[i]!.uvs).toBe(!!mesh.uv));
      });
    });
  }
});
