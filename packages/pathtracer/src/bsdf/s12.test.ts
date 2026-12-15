import { describe, expect, it } from 'vitest';
import { MATERIAL_RECORD_WORDS, createMaterial, packMaterial, unpackMaterial, type RtMaterialInput } from '@pmndrs/raytracer';
import { PT_BSDF_CONDUCTOR, PT_BSDF_DIFFUSE, PT_BSDF_LAYERED, PT_CONDUCTOR_F82, type PtVec3 } from './bsdf.ts';
import { ptBsdfWgsl } from './bsdf-wgsl.ts';
import { ptBsdfFromOpenPbr, ptLayeredExtras, ptLayeredFromBsdf, ptMaterialFeatures, type PtMaterialOptions } from './adapter.ts';
import { ptCoatAbsorption, ptLayeredEval, type PtLayeredParams } from './layered.ts';
import { ptLayeredWgsl } from './layered-wgsl.ts';
import { dirFromAngles } from './bsdf.testutil.ts';

const opts = (features: PtMaterialOptions['features']): PtMaterialOptions => ({ features, layered: { layering: 'albedo' }, layerThickness: 1e-6 });

describe('S12 adapter and gating', () => {
  it('features exist only with their option and only when a material needs them', () => {
    const rough = createMaterial({ baseColor: [0.5, 0.5, 0.5], baseDiffuseRoughness: 0.5, specularWeight: 0 });
    const tinted = createMaterial({ baseColor: [0.5, 0.5, 0.5], coatWeight: 1, coatColor: [0.5, 0.2, 0.1] });
    const metal = createMaterial({ baseColor: [0.9, 0.6, 0.3], metalness: 1 });
    const all = [rough, tinted, metal];
    expect(ptMaterialFeatures(all)).toEqual(ptMaterialFeatures(all, {}));
    expect('diffRough' in ptMaterialFeatures(all)).toBe(false);
    expect('coatColor' in ptMaterialFeatures(all)).toBe(false);
    expect('f82' in ptMaterialFeatures(all)).toBe(false);
    const on = ptMaterialFeatures(all, { diffuseRoughness: true, coatColor: true, f82: true });
    expect(on.diffRough).toBe(true);
    expect(on.coatColor).toBe(true);
    expect(on.f82).toBe(true);
    expect(ptMaterialFeatures([createMaterial({ baseColor: [0.5, 0.5, 0.5] })], { diffuseRoughness: true, coatColor: true, f82: true })).toEqual(ptMaterialFeatures([createMaterial({ baseColor: [0.5, 0.5, 0.5] })]));
  });

  it('diffuse roughness survives the material record (unorm16 in the flags word) and does not disturb the flags', () => {
    const pack = (input: RtMaterialInput): Uint32Array => {
      const words = new Uint32Array(MATERIAL_RECORD_WORDS);
      packMaterial(createMaterial(input), words);
      return words;
    };
    const back = unpackMaterial(pack({ baseColor: [0.4, 0.5, 0.6], baseDiffuseRoughness: 0.37, thinWalled: true, doubleSided: true }));
    expect(back.baseDiffuseRoughness).toBeCloseTo(0.37, 4);
    expect(back.thinWalled).toBe(true);
    expect(back.doubleSided).toBe(true);
    const plain = pack({ baseColor: [0.4, 0.5, 0.6], thinWalled: true, doubleSided: true });
    const zero = pack({ baseColor: [0.4, 0.5, 0.6], baseDiffuseRoughness: 0, thinWalled: true, doubleSided: true });
    expect(Array.from(zero)).toEqual(Array.from(plain));
  });

  it('a rough opaque dielectric becomes a diffuse lobe with sigma in alpha.x; off or sigma 0 is the old Lambert', () => {
    const m = createMaterial({ baseColor: [0.5, 0.4, 0.3], specularWeight: 0, baseDiffuseRoughness: 0.6 });
    const off = ptBsdfFromOpenPbr(m, opts(ptMaterialFeatures([m])), 0);
    expect(off.kind).toBe(PT_BSDF_DIFFUSE);
    expect(off.alpha).toEqual([0, 0]);
    const on = ptBsdfFromOpenPbr(m, opts(ptMaterialFeatures([m], { diffuseRoughness: true })), 0);
    expect(on.alpha).toEqual([0.6, 0.6]);
  });

  it('a metal takes the F82 carrier (ior 0: F0, tint, weight) only with the option, not when it has eta / k or a coat', () => {
    const m = createMaterial({ baseColor: [0.9, 0.6, 0.3], metalness: 1, specularColor: [0.8, 0.7, 0.6], specularWeight: 0.9 });
    const off = ptBsdfFromOpenPbr(m, opts(ptMaterialFeatures([m])), 0);
    expect(off.kind).toBe(PT_BSDF_CONDUCTOR);
    expect(off.ior).toBe(1);
    const p = ptBsdfFromOpenPbr(m, opts(ptMaterialFeatures([m], { f82: true })), 0);
    expect(p.ior).toBe(PT_CONDUCTOR_F82);
    expect(p.reflectance).toEqual([0.9, 0.6, 0.3]);
    expect(p.eta).toEqual([0.8, 0.7, 0.6]);
    expect(p.k[0]).toBe(0.9);
    const ek = createMaterial({ metalness: 1, conductorEtaK: true, conductorEta: [0.2, 0.9, 1.1], conductorK: [3.9, 2.4, 2.2] });
    expect(ptBsdfFromOpenPbr(ek, opts(ptMaterialFeatures([ek], { f82: true })), 0).ior).toBe(1);
    const coated = createMaterial({ baseColor: [0.9, 0.6, 0.3], metalness: 1, coatWeight: 1, specularColor: [0.5, 0.5, 0.5] });
    const cp = ptBsdfFromOpenPbr(coated, opts(ptMaterialFeatures([coated], { f82: true })), 0);
    expect(cp.kind).toBe(PT_BSDF_LAYERED);
  });

  it('WGSL text: the new code is emitted only for the new options, and uses no ternary', () => {
    const base = ptBsdfWgsl();
    expect(base).not.toMatch(/ptFrF82|ptEonF|ptDr\b/);
    expect(ptBsdfWgsl({})).toBe(base);
    const f82 = ptBsdfWgsl({ f82: true });
    expect(f82).toMatch(/ptFrF82/);
    expect(f82).not.toMatch(/\?/);
    expect(ptBsdfWgsl({ f82: true, thinFilm: true })).toMatch(/select\(ptFrConductor/);
    const dr = ptBsdfWgsl({ diffRough: true });
    expect(dr).toMatch(/ptEonF/);
    expect(dr).toMatch(/var<private> ptDr/);
    const lay = ptLayeredWgsl({ layering: 'albedo' });
    expect(lay).not.toMatch(/ptCoatAbs|ptDiffBase/);
    expect(ptLayeredWgsl({ layering: 'albedo', coatColor: true })).toMatch(/ptCoatAbs\(p\.ior, wo\.z, wi\.z\)/);
    expect(ptLayeredWgsl({ layering: 'albedo', diffRough: true })).toMatch(/ptDiffBase\(p\.baseColor, wo, wi\)/);
    expect(() => ptLayeredWgsl({ layering: 'stochastic', coatColor: true })).toThrow();
  });
});

describe('coat colour (V842)', () => {
  it('absorption is coat_color at normal incidence, white is 1, and it deepens toward grazing', () => {
    const c: PtVec3 = [0.5, 0.25, 0.8];
    const n = ptCoatAbsorption(c, 1.5, 1, 1);
    for (let k = 0; k < 3; k++) expect(n[k]).toBeCloseTo(c[k] as number, 12);
    expect(ptCoatAbsorption([1, 1, 1], 1.5, 0.3, 0.7)).toEqual([1, 1, 1]);
    expect(ptCoatAbsorption(c, 1.5, 0.2, 0.2)[0]).toBeLessThan(ptCoatAbsorption(c, 1.5, 0.8, 0.8)[0] as number);
    // closed form: c^((1/mu_t(o) + 1/mu_t(i)) / 2)
    const mt = (m: number) => Math.sqrt(1 - (1 - m * m) / 2.25);
    expect(ptCoatAbsorption(c, 1.5, 0.4, 0.9)[1]).toBeCloseTo((0.25) ** (0.5 * (1 / mt(0.4) + 1 / mt(0.9))), 12);
  });

  it('tints only the base: the coat reflection is unchanged and base light is scaled by the absorption', () => {
    const lp: PtLayeredParams = { baseColor: [0.8, 0.8, 0.8], ior: 1.5, alpha: [0.16, 0.16], specularWeight: 1, specularColor: [1, 1, 1], thickness: 1e-6, internalReflectance: 0 };
    const blackBase: PtLayeredParams = { ...lp, baseColor: [0, 0, 0] };
    const coatColor: PtVec3 = [0.9, 0.3, 0.1];
    const wo = dirFromAngles(40, 0);
    const wi = dirFromAngles(25, 120);
    const clear = ptLayeredEval(lp, wo, wi, { layering: 'albedo', albedoBase: 'openpbr' });
    const spec = ptLayeredEval(blackBase, wo, wi, { layering: 'albedo', albedoBase: 'openpbr' });
    const tinted = ptLayeredEval({ ...lp, coatColor }, wo, wi, { layering: 'albedo', albedoBase: 'openpbr' });
    const a = ptCoatAbsorption(coatColor, 1.5, wo[2], wi[2]);
    for (let k = 0; k < 3; k++) {
      expect(tinted.f[k]).toBeCloseTo((spec.f[k] as number) + ((clear.f[k] as number) - (spec.f[k] as number)) * (a[k] as number), 12);
    }
    expect(tinted.pdf).toBe(clear.pdf);
  });

  it('ptLayeredExtras carries the tint and sigma only for layered lobes that take them', () => {
    const m = createMaterial({ baseColor: [0.7, 0.4, 0.3], coatWeight: 1, coatColor: [0.5, 0.5, 0.2], baseDiffuseRoughness: 0.5 });
    const o = opts(ptMaterialFeatures([m], { coatColor: true, diffuseRoughness: true }));
    const p = ptBsdfFromOpenPbr(m, o, 0);
    expect(p.kind).toBe(PT_BSDF_LAYERED);
    expect(ptLayeredExtras(m, o, p)).toEqual({ coatColor: [0.5, 0.5, 0.2], baseRoughness: 0.5 });
    expect(ptLayeredFromBsdf(p, undefined, undefined, ptLayeredExtras(m, o, p)).coatColor).toEqual([0.5, 0.5, 0.2]);
    expect(ptLayeredExtras(m, opts(ptMaterialFeatures([m])), ptBsdfFromOpenPbr(m, opts(ptMaterialFeatures([m])), 0))).toEqual({});
    const white = createMaterial({ baseColor: [0.7, 0.4, 0.3], coatWeight: 1 });
    const ow = opts(ptMaterialFeatures([white], { coatColor: true }));
    expect(ptLayeredExtras(white, ow, ptBsdfFromOpenPbr(white, ow, 0))).toEqual({});
  });
});
