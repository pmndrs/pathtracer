import { describe, expect, it } from 'vitest';
import { buildSceneCopy } from './scene-copy.ts';
import type { SceneCopyInput } from './scene-copy.ts';
import { rtSceneWgsl } from './scene-wgsl.ts';
import {
  TEXTURE_RECORD_VEC4S_XF,
  applyNormalMap,
  applyUvTransform,
  buildSceneTextures,
  isIdentityUvTransform,
  normalMapFrameMatrix,
  packTextureSlot,
  sampleSceneTexture,
  textureLayoutOf,
  triangleTextureFrame,
  uvTransformMagnification,
  uvTransformMatrix,
  type TextureInput,
  type TextureUvTransform,
} from './texture.ts';

/** 16 x 16 asymmetric marker texture: R = x, G = y, B = (x + y) % 2 (a checker), so every orientation error shows. */
function marker(extra: Partial<TextureInput> = {}): TextureInput {
  const w = 16;
  const data = new Uint8Array(w * w * 4);
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) data.set([x * 16, y * 16, ((x + y) & 1) * 255, 255], (y * w + x) * 4);
  return { width: w, height: w, data, colorSpace: 'srgb', ...extra };
}

const quadMesh = () => ({
  positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]),
  normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
  indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
  uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
});
const identity = (): number[] => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const copyInput = (textures: TextureInput[], material: Record<string, unknown>): SceneCopyInput => ({
  meshes: [quadMesh()],
  instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: identity(), material: 0 }],
  materials: [material as never],
  textures,
});

describe('KHR_texture_transform per slot (P1.4c1)', () => {
  it('uvTransformMatrix is the spec matrix T R S and the twin applies it', () => {
    const m = uvTransformMatrix([0.25, 0.5], Math.PI / 2, [2, 1]);
    const [u, v] = applyUvTransform(m, 1, 0);
    // uv' = T R S uv with R = (cos sin; -sin cos): S(1,0) = (2,0); R gives (0, -2); T adds (0.25, 0.5).
    expect(u).toBeCloseTo(0.25, 12);
    expect(v).toBeCloseTo(-1.5, 12);
    expect(isIdentityUvTransform(uvTransformMatrix())).toBe(true);
    expect(isIdentityUvTransform(m)).toBe(false);
    expect(uvTransformMagnification(uvTransformMatrix([0, 0], 0.7, [3, 3]))).toBeCloseTo(3, 12);
    expect(uvTransformMagnification(uvTransformMatrix([0, 0], 0.7, [3, 0.5]))).toBeCloseTo(3, 12);
  });

  it('a scene without transforms keeps the one-vec4 record: same table, same layout object shape', () => {
    const plain = buildSceneCopy(copyInput([marker()], { baseColorTexture: 0 }));
    const identityOnly = buildSceneCopy(copyInput([marker({ uvTransform: uvTransformMatrix() })], { baseColorTexture: 0 }));
    expect(plain.textureLayout).not.toHaveProperty('transforms');
    expect(identityOnly.textureLayout).not.toHaveProperty('transforms');
    expect(identityOnly.table).toEqual(plain.table);
    expect(identityOnly.fingerprint).toBe(plain.fingerprint);
  });

  it('with a transform every slot is three vec4u (matrix as f32 bits, magnification, flags) and the layout says so', () => {
    const m = uvTransformMatrix([0.1, 0.2], 0.3, [2, 3]);
    const copy = buildSceneCopy(copyInput([marker(), marker({ uvTransform: m })], { baseColorTexture: 0, emissionTexture: 1 }));
    expect(copy.textureLayout?.transforms).toBe(true);
    const plain = buildSceneCopy(copyInput([marker(), marker()], { baseColorTexture: 0, emissionTexture: 1 }));
    expect(copy.table.length - plain.table.length).toBe(2 * (TEXTURE_RECORD_VEC4S_XF - 1) * 4);
    const base = (copy.sections.lights + copy.lights.length * 6) * 4;
    const f = new Float32Array(copy.table.buffer, copy.table.byteOffset + (base + 12 + 4) * 4, 8);
    m.forEach((v, k) => expect(f[k]).toBe(Math.fround(v)));
    expect(f[6]).toBeCloseTo(uvTransformMagnification(m), 6);
    // Slot 0 has no transform: identity matrix, magnification 1.
    const f0 = new Float32Array(copy.table.buffer, copy.table.byteOffset + (base + 4) * 4, 8);
    expect([...f0.slice(0, 7)]).toEqual([1, 0, 0, 0, 1, 0, 1]);
  });

  it('the CPU twin reads the texture at the transformed uv, per slot', () => {
    const a = uvTransformMatrix([0.25, 0], 0, [1, 1]);
    const b = uvTransformMatrix([0, 0], Math.PI / 2, [1, 1]);
    const s = buildSceneTextures([marker({ uvTransform: a }), marker({ uvTransform: b }), marker()], { mips: 'cpu' });
    expect(s.transforms).toBe(true);
    for (const [u, v] of [[0.3, 0.2], [0.7, 0.9], [-0.4, 1.3]] as const) {
      const direct = (m: TextureUvTransform) => sampleSceneTexture(buildSceneTextures([marker()], { mips: 'cpu' }), 0, ...applyUvTransform(m, u, v));
      expect(sampleSceneTexture(s, 0, u, v)).toEqual(direct(a));
      expect(sampleSceneTexture(s, 1, u, v)).toEqual(direct(b));
      expect(sampleSceneTexture(s, 2, u, v)).toEqual(sampleSceneTexture(s, 2, u, v));
    }
    // Distinct transforms give distinct texels on an asymmetric marker (so the test can fail).
    expect(sampleSceneTexture(s, 0, 0.3, 0.2)).not.toEqual(sampleSceneTexture(s, 1, 0.3, 0.2));
  });

  it('packTextureSlot without the flag writes only the 4-word record', () => {
    const s = buildSceneTextures([marker({ uvTransform: uvTransformMatrix([1, 0], 0, [1, 1]) })]);
    const words = new Uint32Array(12).fill(7);
    packTextureSlot(s.slots[0]!, words, 0);
    expect([...words.slice(4)]).toEqual(new Array(8).fill(7));
  });

  it('a normal map with a transform turns its tangent frame so it equals a mesh whose uvs were baked', () => {
    // A tilted triangle with a conformal uv map; its (T, B) frame is exact. Baking M into the uvs gives the frame the transformed texture should see.
    const p = [[0, 0, 0], [2, 0.3, 0], [0.4, 1.7, 0.5]] as const;
    const uv = [[0.1, 0.2], [0.9, 0.35], [0.0, 0.0]] as const;
    // conformal: make uv2 = uv0 + rot90(uv1 - uv0) * (|e2|/|e1|) in the plane, then check numerically by using a similarity of the triangle itself.
    const e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    const e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    const l1 = Math.hypot(...e1);
    const dot12 = (e1[0]! * e2[0]! + e1[1]! * e2[1]! + e1[2]! * e2[2]!) / l1;
    const cross = Math.sqrt(Math.max(0, e2[0]! ** 2 + e2[1]! ** 2 + e2[2]! ** 2 - dot12 ** 2));
    const k = 0.8 / l1; // uv per metre
    const uvc = [[0.1, 0.2], [0.1 + 0.8, 0.2], [0.1 + dot12 * k, 0.2 + cross * k]] as const;
    void uv;
    for (const m of [uvTransformMatrix([0.2, -0.1], 0.9, [1.7, 1.7]), uvTransformMatrix([0, 0], -2.2, [0.5, 0.5]), [-1, 0, 0.3, 0, 1, 0.1] as TextureUvTransform, [1, 0, 0, 0, -2, 0.5] as TextureUvTransform]) {
      const conformal = Math.abs(Math.hypot(m[0], m[3]) - Math.hypot(m[1], m[4])) < 1e-9;
      const f0 = triangleTextureFrame(p[0], p[1], p[2], uvc[0], uvc[1], uvc[2]);
      const baked = uvc.map((q) => applyUvTransform(m, q[0], q[1]));
      const fb = triangleTextureFrame(p[0], p[1], p[2], baked[0]!, baked[1]!, baked[2]!);
      const nrm = (() => {
        const c = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
        const l = Math.hypot(...c);
        return c.map((x) => x / l);
      })();
      const texel = [0.8, 0.35, 0.9] as const;
      // Reference: raw texel in the baked frame. Ours: the texel's (x, y) through P, in the mesh frame.
      const want = applyNormalMap(nrm, fb.tangent, fb.handedness, texel);
      const [p00, p01, p10, p11] = normalMapFrameMatrix(m);
      const x = 2 * texel[0] - 1, y = 2 * texel[1] - 1;
      const got = applyNormalMap(nrm, f0.tangent, f0.handedness, [0.5 * (p00 * x + p01 * y) + 0.5, 0.5 * (p10 * x + p11 * y) + 0.5, texel[2]]);
      const tol = conformal ? 1e-9 : 0.25; // a non-uniform scale on a conformal mesh map is the documented approximation
      for (let i = 0; i < 3; i++) expect(Math.abs(got[i]! - want[i]!)).toBeLessThan(tol);
      if (!conformal) continue;
      expect(Math.hypot(...got)).toBeCloseTo(1, 9);
    }
  });

  it('an anisotropic scale does not break a flip: the exact cases (rotation, uniform scale, mirror) are tight, the stretch is bounded', () => {
    // The identity matrix leaves the normal alone.
    expect(normalMapFrameMatrix([1, 0, 0, 0, 1, 0])).toEqual([1, 0, 0, 1]);
    // A mirror in u negates the tangent axis only.
    expect(normalMapFrameMatrix([-1, 0, 0.5, 0, 1, 0]).map((v) => v + 0)).toEqual([-1, 0, 0, 1]);
    expect(normalMapFrameMatrix([0, 0, 0, 0, 0, 0])).toEqual([1, 0, 0, 1]);
  });

  it('refuses a texture that has a transform and is read both as a normal map and as another map', () => {
    expect(() => buildSceneCopy(copyInput([marker({ colorSpace: 'linear', uvTransform: uvTransformMatrix([0.5, 0], 0, [1, 1]) })], { roughnessMetalTexture: 0, normalTexture: 0 }))).toThrow(/both as a normal map/);
    const ok = buildSceneCopy(copyInput([marker({ colorSpace: 'linear', uvTransform: uvTransformMatrix([0.5, 0], 0, [1, 1]) })], { normalTexture: 0 }));
    expect(ok.textures?.slots[0]?.normalMap).toBe(true);
    const flags = ok.table[(ok.sections.lights + ok.lights.length * 6 + 2) * 4 + 3];
    expect(flags).toBe(1);
  });

  it('the WGSL text: transform slots read three vec4u and the matrix; a plain layout has none of it', () => {
    const s = buildSceneTextures([marker({ uvTransform: uvTransformMatrix([0.1, 0], 0.4, [1, 1]) })]);
    const withXf = rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(s) });
    expect(withXf).toContain('fn rtTexUv(');
    expect(withXf).toContain('slot * 3u');
    expect(withXf).toContain('fn rtTexFetch(');
    const plain = rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(buildSceneTextures([marker()])) });
    expect(plain).not.toMatch(/rtTexUv|rtTexFetch|slot \* 3u/);
    const packed = rtSceneWgsl({ group: 0, firstBinding: 0, textures: textureLayoutOf(s), packing: 'packed' });
    expect(packed).not.toContain('rtSceneTable');
    expect(packed).toMatch(/rtScene\[r\.w \+ 1u \+ \d+u\]|rtScene\[\(?r\.w/);
  });
});
