/**
 * P2.29b (DIVERGES V640): the dielectric interface over a diffuse reflecting AND transmitting base (glTF `KHR_materials_diffuse_transmission` with a specular layer).
 * Checks of the TS twin: furnace (R + T = 1 gives albedo 1 from both sides), the sampler against the quadrature, reciprocity, the T = 0 limit (the plain layered lobe),
 * and an independent physical oracle (a random walk between a smooth interface and a Lambert sheet that reflects and transmits) for the 'internal' base.
 */
import { buildCaps, createMaterial } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { PT_NO_FEATURES, ptBsdfFromMaterial, ptDiffTransOf, ptLayeredFromBsdf, ptMaterialFeatures, type PtMaterialOptions } from './adapter.ts';
import { ptMegakernelWgsl } from '../integrator/megakernel.ts';
import { PT_BSDF_DIFFTRANS, PT_BSDF_LAYERED, PT_FLAG_DELTA, PT_FLAG_REFLECTION, PT_FLAG_TRANSMISSION, ptFrDielectric, type PtVec3 } from './bsdf.ts';
import { rng } from './bsdf.testutil.ts';
import { ptInternalReflectance, ptLayered, ptLayeredEval, ptLayeredPdf, ptLayeredSample, type PtLayeredOptions, type PtLayeredParams } from './layered.ts';

const wiAt = (mu: number, phi = 0.3): PtVec3 => [Math.sqrt(1 - mu * mu) * Math.cos(phi), Math.sqrt(1 - mu * mu) * Math.sin(phi), mu];

function dtParams(R: PtVec3, T: PtVec3, ior: number, roughness: number, extra: Partial<PtLayeredParams> = {}): PtLayeredParams {
  return { ...ptLayered(R, ior, roughness, { thickness: 0 }), baseTransmit: T, internalReflectance: ptInternalReflectance(ior), ...extra };
}

/** Quadrature of f |cos| and pdf over the whole sphere (uniform in cos theta and phi: the lobes are not narrow for the rough cases used here). Smooth interface: the delta part is added by the caller. */
function sphere(p: PtLayeredParams, wo: PtVec3, o: PtLayeredOptions, n = 240): { front: PtVec3; back: PtVec3; pdf: number } {
  const front: [number, number, number] = [0, 0, 0];
  const back: [number, number, number] = [0, 0, 0];
  let pdf = 0;
  const dphi = (2 * Math.PI) / (2 * n);
  for (let i = 0; i < n * 2; i++) {
    const mu = -1 + ((i + 0.5) / (2 * n)) * 2;
    const dmu = 2 / (2 * n);
    for (let j = 0; j < 2 * n; j++) {
      const wi = wiAt(mu, (j + 0.5) * dphi);
      const e = ptLayeredEval(p, wo, wi, o);
      const w = Math.abs(mu) * dmu * dphi;
      const t = mu > 0 ? front : back;
      for (let c = 0; c < 3; c++) t[c] = (t[c] as number) + (e.f[c] as number) * w;
      pdf += e.pdf * dmu * dphi;
    }
  }
  return { front, back, pdf };
}

describe('diffuse transmission under a dielectric interface (P2.29b)', () => {
  for (const base of ['openpbr', 'internal'] as const) {
    it(`furnace, ${base} base: R + T = 1 gives total albedo 1 (smooth interface, both sides of the sheet, three angles)`, () => {
      const o: PtLayeredOptions = { layering: 'albedo', albedoBase: base, albedoCorrection: 'none' };
      for (const R of [[0.5, 0.3, 0.7], [0.9, 0.2, 0.5]] as PtVec3[]) {
        const T: PtVec3 = [1 - R[0], 1 - R[1], 1 - R[2]];
        const p = dtParams(R, T, 1.5, 0);
        for (const mu of [0.9, 0.5, 0.15]) {
          for (const side of [1, -1]) {
            const wo = wiAt(mu).map((v) => v * side) as unknown as PtVec3;
            const s = sphere(p, wo, o, 160);
            const F = ptFrDielectric(mu, 1.5);
            for (let c = 0; c < 3; c++) expect((s.front[c] as number) + (s.back[c] as number) + F).toBeCloseTo(1, 2);
          }
        }
      }
    });
  }

  it('furnace with a rough interface (alpha 0.09): the lobe table and the lobe\'s own albedo agree within 2%', () => {
    for (const base of ['openpbr', 'internal'] as const) {
      const o: PtLayeredOptions = { layering: 'albedo', albedoBase: base, albedoCorrection: 'none' };
      const p = dtParams([0.6, 0.6, 0.6], [0.4, 0.4, 0.4], 1.5, 0.3);
      const s = sphere(p, wiAt(0.7), o, 200);
      expect(s.front[0]! + s.back[0]!).toBeGreaterThan(0.97);
      expect(s.front[0]! + s.back[0]!).toBeLessThan(1.02);
    }
  });

  it('a lossy sheet loses energy (R + T < 1, albedo < 1) and never creates it', () => {
    const o: PtLayeredOptions = { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none' };
    const p = dtParams([0.4, 0.3, 0.2], [0.2, 0.1, 0.05], 1.5, 0.2);
    const s = sphere(p, wiAt(0.6), o, 160);
    for (let c = 0; c < 3; c++) {
      const tot = (s.front[c] as number) + (s.back[c] as number);
      expect(tot).toBeLessThan(1);
      expect(tot).toBeGreaterThan(0.1);
    }
  });

  it('T = 0 is the plain layered lobe (albedo layering, no correction): same f and pdf on the front side, nothing behind', () => {
    for (const base of ['openpbr', 'internal'] as const) {
      const o: PtLayeredOptions = { layering: 'albedo', albedoBase: base, albedoCorrection: 'none' };
      const a = dtParams([0.5, 0.4, 0.3], [0, 0, 0], 1.5, 0.4);
      const b: PtLayeredParams = { ...a };
      delete b.baseTransmit;
      for (const [mo, mi] of [[0.8, 0.3], [0.3, 0.8], [0.6, 0.6]] as const) {
        const ea = ptLayeredEval(a, wiAt(mo), wiAt(mi, 2), o);
        const eb = ptLayeredEval(b, wiAt(mo), wiAt(mi, 2), o);
        for (let c = 0; c < 3; c++) expect(ea.f[c]).toBeCloseTo(eb.f[c] as number, 10);
        expect(ea.pdf).toBeCloseTo(eb.pdf, 10);
        expect(ptLayeredEval(a, wiAt(mo), wiAt(-mi, 2), o).f).toEqual([0, 0, 0]);
      }
    }
  });

  it('internal base is reciprocal on both sides: f(wo, wi) = f(wi, wo)', () => {
    const o: PtLayeredOptions = { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none' };
    const p = dtParams([0.5, 0.35, 0.2], [0.3, 0.4, 0.5], 1.5, 0.35);
    for (const [a, b] of [[wiAt(0.8, 0.1), wiAt(0.3, 2)], [wiAt(0.8, 0.1), wiAt(-0.3, 2)], [wiAt(-0.5, 0.4), wiAt(0.6, 1)]] as [PtVec3, PtVec3][]) {
      const x = ptLayeredEval(p, a, b, o).f;
      const y = ptLayeredEval(p, b, a, o).f;
      for (let c = 0; c < 3; c++) expect(x[c]).toBeCloseTo(y[c] as number, 9);
    }
  });

  it('wi on the other side of the sheet is a transmission sample with flag TRANSMISSION and etap 1; a back-side wo mirrors the front', () => {
    const o: PtLayeredOptions = { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none' };
    const p = dtParams([0.3, 0.3, 0.3], [0.6, 0.6, 0.6], 1.5, 0.3);
    const r = rng(7);
    let nT = 0;
    for (let i = 0; i < 400; i++) {
      const wo = wiAt(0.7);
      const s = ptLayeredSample(p, wo, [r(), r(), r()], o);
      if (s.flags === 0) continue;
      if (s.flags & PT_FLAG_TRANSMISSION) {
        expect(s.wi[2]).toBeLessThan(0);
        expect(s.etap).toBe(1);
        nT++;
      } else expect(s.wi[2]).toBeGreaterThan(0);
      const m = ptLayeredSample(p, [-wo[0], -wo[1], -wo[2]], [r(), r(), r()], o);
      if (m.flags & PT_FLAG_TRANSMISSION) expect(m.wi[2]).toBeGreaterThan(0);
    }
    expect(nT).toBeGreaterThan(100);
  });

  it('the sampler\'s weight f |cos| / pdf averages to the quadrature albedo, per side, and pdf integrates to 1 minus the delta share', () => {
    const o: PtLayeredOptions = { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none' };
    const p = dtParams([0.55, 0.4, 0.2], [0.3, 0.45, 0.6], 1.5, 0.5);
    const wo = wiAt(0.65);
    const q = sphere(p, wo, o, 200);
    const r = rng(11);
    const n = 300000;
    const front = [0, 0, 0];
    const back = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const s = ptLayeredSample(p, wo, [r(), r(), r()], o);
      if (s.flags === 0) continue;
      expect(s.flags & PT_FLAG_DELTA).toBe(0);
      const t = s.wi[2] > 0 ? front : back;
      for (let c = 0; c < 3; c++) t[c] = (t[c] as number) + ((s.f[c] as number) * Math.abs(s.wi[2])) / s.pdf / n;
      expect(s.flags & (PT_FLAG_REFLECTION | PT_FLAG_TRANSMISSION)).not.toBe(0);
    }
    for (let c = 0; c < 3; c++) {
      expect(front[c]).toBeCloseTo(q.front[c] as number, 2);
      expect(back[c]).toBeCloseTo(q.back[c] as number, 2);
    }
    expect(q.pdf).toBeGreaterThan(0.95);
    expect(q.pdf).toBeLessThan(1.005);
    // the stored pdf of a sampled direction is the eval's pdf
    const s = ptLayeredSample(p, wo, [0.9, 0.3, 0.6], o);
    expect(ptLayeredPdf(p, wo, s.wi, o)).toBeCloseTo(s.pdf, 10);
  });

  it('stochastic layering refuses a transmitting base', () => {
    const p = dtParams([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], 1.5, 0.3);
    expect(() => ptLayeredEval(p, wiAt(0.5), wiAt(0.4), { layering: 'stochastic' })).toThrow(/albedo/);
  });
});

/**
 * Independent oracle: a particle walk through the physical slab the 'internal' base idealises. An interface of relative IOR n over a Lambert sheet that reflects with probability R and
 * transmits with probability T (scattering is cosine-distributed on the chosen side), a second identical interface behind it. A photon entering at cosine mu is reflected by the smooth
 * interface with Fresnel F(mu), else enters; inside, the sheet scatters it (absorbs with 1 - R - T); at an interface it leaves with 1 - F_inside(cos) (total internal reflection included)
 * or goes back to the sheet. Counts where the photon leaves. No closed form or table of the twin is used.
 */
function slabWalk(mu: number, ior: number, R: number, T: number, n: number, seed: number): { r: number; t: number } {
  const rand = rng(seed);
  let r = 0;
  let t = 0;
  const F = ptFrDielectric(mu, ior);
  for (let i = 0; i < n; i++) {
    if (rand() < F) {
      r++;
      continue;
    }
    let side = 0; // the side of the sheet the photon arrived from (0 = entry side)
    for (let k = 0; k < 200; k++) {
      const u = rand();
      if (u < R) side = side;
      else if (u < R + T) side = 1 - side;
      else break;
      // leaves the sheet towards `side`'s interface with a cosine-distributed direction
      const c = Math.sqrt(rand());
      if (rand() >= ptFrDielectric(-c, ior)) {
        if (side === 0) r++;
        else t++;
        break;
      }
      // reflected back: arrives at the sheet from the same side
    }
  }
  return { r: r / n, t: t / n };
}

describe('diffuse transmission under a smooth interface: physical oracle (slab random walk)', () => {
  it('directional R and T of the internal base (exact internal reflectance) match the walk within its noise', () => {
    const o: PtLayeredOptions = { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'none' };
    for (const [R, T, ior] of [[0.6, 0.3, 1.5], [0.2, 0.7, 1.5], [0.5, 0.5, 1.33]] as const) {
      for (const mu of [0.85, 0.4]) {
        const p = dtParams([R, R, R], [T, T, T], ior, 0);
        const s = sphere(p, wiAt(mu), o, 200);
        const F = ptFrDielectric(mu, ior);
        const w = slabWalk(mu, ior, R, T, 400000, 5 + Math.round(mu * 100));
        expect(F + (s.front[0] as number)).toBeCloseTo(w.r, 2);
        expect(s.back[0] as number).toBeCloseTo(w.t, 2);
      }
    }
  });

  it('the openpbr base is the glTF fresnel_mix: R keep + F and T keep with keep = 1 - E(mu)', () => {
    const o: PtLayeredOptions = { layering: 'albedo', albedoBase: 'openpbr', albedoCorrection: 'none' };
    const p = dtParams([0.5, 0.5, 0.5], [0.3, 0.3, 0.3], 1.5, 0);
    for (const mu of [0.9, 0.5, 0.2]) {
      const s = sphere(p, wiAt(mu), o, 160);
      const F = ptFrDielectric(mu, 1.5);
      expect(s.front[0] as number).toBeCloseTo(0.5 * (1 - F), 2);
      expect(s.back[0] as number).toBeCloseTo(0.3 * (1 - F), 2);
    }
  });
});

describe('diffuse transmission layering in the OpenPBR adapter (P2.29b)', () => {
  const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
  const layout = { normals: true, uvs: false, positions: true };
  const sheet = (extra: object = {}) => createMaterial({ baseColor: [0.5, 0.4, 0.3], baseWeight: 1, subsurfaceWeight: 0.4, subsurfaceColor: [1, 0.5, 0.25], specularWeight: 1, ...extra });
  const build = (features: object, layered: object = { layering: 'albedo' }) => ptMegakernelWgsl(caps, { format: {}, layout, integrator: { materials: { features: { ...PT_NO_FEATURES, ...features }, layered } } as never, minify: false, shortenNames: false });

  it('features: off by default (key absent), on with the option and a specular layer; a sheet without a layer stays plain', () => {
    expect(ptMaterialFeatures([sheet()])).toEqual({ ...PT_NO_FEATURES, diffTrans: true });
    expect(ptMaterialFeatures([sheet()], { diffTransLayer: true })).toEqual({ ...PT_NO_FEATURES, layered: true, diffTrans: true, diffTransLayered: true });
    expect(ptMaterialFeatures([sheet({ specularWeight: 0 })], { diffTransLayer: true })).toEqual({ ...PT_NO_FEATURES, diffTrans: true });
    expect(ptMaterialFeatures([sheet({ specularWeight: 0, coatWeight: 1 })], { diffTransLayer: true }).diffTransLayered).toBe(true);
  });

  it('the adapter packs the interface over the transmitting base; the twin round trip needs the transmittance', () => {
    const m = sheet({ specularRoughness: 0.4 });
    const o: PtMaterialOptions = { features: ptMaterialFeatures([m], { diffTransLayer: true }), layered: { layering: 'albedo' } };
    const p = ptBsdfFromMaterial(m, o, 0);
    expect(p.kind).toBe(PT_BSDF_LAYERED);
    expect(p.k[2]).toBe(2);
    expect(p.reflectance[0]).toBeCloseTo(0.3, 12);
    expect(p.ior).toBe(1.5);
    expect(() => ptLayeredFromBsdf(p)).toThrow(/transmittance/);
    const lp = ptLayeredFromBsdf(p, undefined, ptDiffTransOf(m));
    expect(lp.baseTransmit?.[0]).toBeCloseTo(0.4, 12);
    expect(lp.baseTransmit?.[1]).toBeCloseTo(0.2, 12);
    // without the option the layer is dropped (V495)
    expect(ptBsdfFromMaterial(m, { features: ptMaterialFeatures([m]), layered: { layering: 'albedo' } }, 0).kind).toBe(PT_BSDF_DIFFTRANS);
    // a coat replaces the interface, as in the plain layered lobe
    const c = sheet({ coatWeight: 1, coatIor: 1.6, coatRoughness: 0.1 });
    const pc = ptBsdfFromMaterial(c, { features: ptMaterialFeatures([c], { diffTransLayer: true }), layered: { layering: 'albedo' } }, 0);
    expect(pc.ior).toBe(1.6);
    expect(pc.eta).toEqual([1, 1, 1]);
  });

  it('the kernel text carries the transmitting base only with the feature, and refuses the unsupported combinations', () => {
    const base = { layered: true, diffTrans: true };
    const off = build(base);
    expect(off).not.toMatch(/ptDtEval|isDt|baseT/);
    const on = build({ ...base, diffTransLayered: true });
    expect(on).toMatch(/fn ptDtEval\(/);
    expect(on).toContain('ptDt.yzw * ptDt.x, true)');
    expect(on).toMatch(/PT_FLAG_TRANSMISSION, trans\)/);
    expect(() => build({ ...base, diffTransLayered: true }, { layering: 'stochastic' })).toThrow(/albedo/);
    expect(() => build({ ...base, diffTransLayered: true, fuzz: true })).toThrow(/fuzz/);
    expect(build({ ...base, diffTransLayered: true, coatedMetal: true })).toMatch(/p\.k\.z > 0\.5 && p\.k\.z < 1\.5/);
  });
});
