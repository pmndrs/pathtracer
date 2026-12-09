import { createMaterial } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { PT_BSDF_CONDUCTOR, PT_BSDF_DIELECTRIC, PT_BSDF_DIFFUSE, PT_BSDF_LAYERED, PT_BSDF_THIN } from './bsdf.ts';
import {
  PT_NO_FEATURES, PT_PAIR_WEIGHT_BASE, ptBsdfFromMaterial, ptBsdfOpenPbrWgsl, ptFilmOfMaterial, ptMaterialFeatures, ptWeightLayers, ptWeightPairIndex,
  type PtMaterialOptions,
} from './adapter.ts';
import { PT_FORCED_VERTEX_BASE } from '../volume/forced-wgsl.ts';
import { ptMaxPair, ptPairIndex } from '../integrator/dimensions.ts';
import { resolveIntegratorOptions } from '../integrator/integrator-wgsl.ts';

/** V610: `weightBlend: 'stochastic'` takes a fractional coat / transmission layer with probability = weight. */
const FULL = { mix: true, thin: true, layered: true, medium: true, coatedMetal: true };
const stoch = (extra: Partial<PtMaterialOptions> = {}): PtMaterialOptions => ({ features: FULL, layered: { layering: 'albedo' }, weightBlend: 'stochastic', ...extra });
const thr = (): PtMaterialOptions => ({ features: FULL, layered: { layering: 'albedo' } });

describe('weight blend: the layer picks', () => {
  it('threshold keeps the 0.5 cut and ignores the pair', () => {
    const m = createMaterial({ coatWeight: 0.3, transmissionWeight: 0.7 });
    expect(ptWeightLayers(m, undefined, [0, 0])).toEqual({ trans: true, coat: false });
    expect(ptWeightLayers(m, { weightBlend: 'threshold' }, [0.99, 0.99])).toEqual({ trans: true, coat: false });
  });

  it('stochastic: the layer is on with probability = weight (uniform grid of picks), exact at 0 and 1', () => {
    const n = 4096;
    for (const w of [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) {
      const m = createMaterial({ coatWeight: w, transmissionWeight: w });
      let trans = 0;
      let coat = 0;
      for (let i = 0; i < n; i++) {
        const u = (i + 0.5) / n;
        const l = ptWeightLayers(m, { weightBlend: 'stochastic' }, [u, 1 - u]);
        trans += l.trans ? 1 : 0;
        coat += l.coat ? 1 : 0;
      }
      // unorm16 storage moves the weight by at most 1/65535
      expect(trans / n).toBeCloseTo(w, 3);
      expect(coat / n).toBeCloseTo(w, 3);
    }
  });

  it('weights 0 and 1 give the threshold answers for every pick (so the stochastic kernel is exact there)', () => {
    for (const w of [0, 1]) {
      const m = createMaterial({ coatWeight: w, transmissionWeight: w, thinWalled: true, ior: 1.5, baseColor: [0.5, 0.4, 0.3] });
      for (const pick of [[0, 0], [0.5, 0.5], [0.999, 0.001], [0.3, 0.9]] as const) {
        const a = ptBsdfFromMaterial(m, stoch(), 0.2, pick);
        const b = ptBsdfFromMaterial(m, thr(), 0.2);
        expect(a).toEqual(b);
      }
    }
  });
});

describe('weight blend: the adapter', () => {
  it('a fractional coat is a layered coat for picks below the weight and the base specular lobe above it', () => {
    const m = createMaterial({ baseColor: [0.6, 0.3, 0.2], specularRoughness: 0.4, coatWeight: 0.3, coatRoughness: 0.05, coatIor: 1.7, ior: 1.5 });
    const coated = ptBsdfFromMaterial(m, stoch(), 0, [0.5, 0.29]);
    const plain = ptBsdfFromMaterial(m, stoch(), 0, [0.5, 0.31]);
    expect(coated.kind).toBe(PT_BSDF_LAYERED);
    expect(coated.ior).toBe(1.7);
    expect(plain.kind).toBe(PT_BSDF_LAYERED);
    expect(plain.ior).toBe(1.5);
    // the old behaviour: 0.3 is no coat at all, whatever the pick
    expect(ptBsdfFromMaterial(m, thr(), 0, [0.5, 0.01]).ior).toBe(1.5);
  });

  it('a fractional transmission is the thin / thick transmissive lobe below the weight and the opaque base above it', () => {
    const glass = createMaterial({ transmissionWeight: 0.7, ior: 1.5, specularRoughness: 0.2, baseColor: [0.4, 0.4, 0.4], specularWeight: 0 });
    expect(ptBsdfFromMaterial(glass, stoch(), 0, [0.69, 0]).kind).toBe(PT_BSDF_DIELECTRIC);
    expect(ptBsdfFromMaterial(glass, stoch(), 0, [0.71, 0]).kind).toBe(PT_BSDF_DIFFUSE);
    const sheet = createMaterial({ transmissionWeight: 0.3, thinWalled: true, ior: 1.5, specularRoughness: 0, baseColor: [0.4, 0.4, 0.4], specularWeight: 0 });
    expect(ptBsdfFromMaterial(sheet, stoch(), 0, [0.29, 0]).kind).toBe(PT_BSDF_THIN);
    expect(ptBsdfFromMaterial(sheet, stoch(), 0, [0.31, 0]).kind).toBe(PT_BSDF_DIFFUSE);
    expect(ptBsdfFromMaterial(sheet, thr(), 0, [0.01, 0]).kind).toBe(PT_BSDF_DIFFUSE);
  });

  it('a fractional coat over a metal is a coated metal below the weight and the bare metal above it; the metalness pick (u) is independent', () => {
    const m = createMaterial({ metalness: 1, baseColor: [0.9, 0.6, 0.25], specularRoughness: 0.35, coatWeight: 0.4, coatRoughness: 0.1, coatIor: 1.5 });
    expect(ptBsdfFromMaterial(m, stoch(), 0, [0, 0.39]).kind).toBe(PT_BSDF_LAYERED);
    expect(ptBsdfFromMaterial(m, stoch(), 0, [0, 0.41]).kind).toBe(PT_BSDF_CONDUCTOR);
    const half = createMaterial({ metalness: 0.5, baseColor: [0.9, 0.6, 0.25], coatWeight: 0.4, transmissionWeight: 0, coatIor: 1.5 });
    expect(ptBsdfFromMaterial(half, stoch(), 0.49, [0, 0.41]).kind).toBe(PT_BSDF_CONDUCTOR); // metal end, coat pick says no
    expect(ptBsdfFromMaterial(half, stoch(), 0.51, [0, 0.41]).kind).toBe(PT_BSDF_LAYERED); // dielectric end, base specular layered lobe
  });

  it('thin film follows the picks: dropped under a coat or transmission pick, kept otherwise', () => {
    const m = createMaterial({ thinFilmWeight: 1, thinFilmThickness: 0.3, coatWeight: 0.5, transmissionWeight: 0.5 });
    expect(ptFilmOfMaterial(m, { weightBlend: 'stochastic' }, [0.9, 0.9])).toBeDefined();
    expect(ptFilmOfMaterial(m, { weightBlend: 'stochastic' }, [0.1, 0.9])).toBeUndefined();
    expect(ptFilmOfMaterial(m, { weightBlend: 'stochastic' }, [0.9, 0.1])).toBeUndefined();
  });
});

describe('weight blend: features', () => {
  it('default features are unchanged: a fractional coat below 0.5 compiles nothing', () => {
    expect(ptMaterialFeatures([createMaterial({ baseColor: [0, 0, 0], specularWeight: 0, coatWeight: 0.3 })])).toEqual(PT_NO_FEATURES);
    expect(ptMaterialFeatures([createMaterial({ transmissionWeight: 0.3, thinWalled: true, specularWeight: 0 })])).toEqual(PT_NO_FEATURES);
  });

  it('stochastic features turn on at any weight above 0 (and thin film needs a layer-free pick: weight below 1)', () => {
    const s = { weightBlend: 'stochastic' } as const;
    expect(ptMaterialFeatures([createMaterial({ baseColor: [0, 0, 0], specularWeight: 0, coatWeight: 0.3 })], s).layered).toBe(true);
    expect(ptMaterialFeatures([createMaterial({ transmissionWeight: 0.3, thinWalled: true })], s).thin).toBe(true);
    expect(ptMaterialFeatures([createMaterial({ transmissionWeight: 0.3, transmissionDepth: 0.5 })], s).medium).toBe(true);
    expect(ptMaterialFeatures([createMaterial({ metalness: 1, coatWeight: 0.2, coatIor: 1.5 })], s).coatedMetal).toBe(true);
    expect(ptMaterialFeatures([createMaterial({ thinFilmWeight: 1, thinFilmThickness: 0.3, coatWeight: 0.6 })], s).thinFilm).toBe(true);
    expect(ptMaterialFeatures([createMaterial({ thinFilmWeight: 1, thinFilmThickness: 0.3, coatWeight: 1 })], s).thinFilm).toBeUndefined();
  });

  it('stochastic features equal the default ones for weights 0 and 1', () => {
    const s = { weightBlend: 'stochastic' } as const;
    const tables = [
      [createMaterial({ metalness: 0.4 }), createMaterial({ transmissionWeight: 1, thinWalled: true }), createMaterial({ coatWeight: 1 })],
      [createMaterial({ transmissionWeight: 1, transmissionDepth: 0.5 }), createMaterial({ metalness: 1, coatWeight: 1, coatIor: 1.5 })],
      [createMaterial({ baseColor: [0.5, 0.5, 0.5] }), createMaterial({ specularWeight: 0 })],
    ];
    for (const t of tables) expect(ptMaterialFeatures(t, s)).toEqual(ptMaterialFeatures(t));
  });
});

describe('weight blend: sampler dimension and WGSL', () => {
  it('its pair index never meets a vertex pair, including the forced (volume) vertices', () => {
    expect(ptWeightPairIndex(0)).toBe(PT_PAIR_WEIGHT_BASE);
    expect(ptWeightPairIndex(4000)).toBe(PT_PAIR_WEIGHT_BASE + 4000);
    expect(PT_PAIR_WEIGHT_BASE).toBeGreaterThan(ptMaxPair(100000));
    expect(PT_PAIR_WEIGHT_BASE).toBeGreaterThan(ptPairIndex(PT_FORCED_VERTEX_BASE + (1 << 20), 3));
  });

  it('the default adapter text has none of it; the stochastic text takes the pair and picks with the same comparisons', () => {
    const off = ptBsdfOpenPbrWgsl(thr());
    expect(off).not.toContain('ptWb');
    expect(off).not.toContain('ptWeightPair');
    expect(off).toContain('m.transmissionWeight > 0.5');
    expect(off).toContain('fn ptBsdfFromMaterial(m: RtMaterial, u: f32) ->');
    const on = ptBsdfOpenPbrWgsl(stoch());
    expect(on).toContain('fn ptBsdfFromMaterial(m: RtMaterial, u: f32, wb: vec2f) ->');
    expect(on).toContain('wb.x < m.transmissionWeight');
    expect(on).toContain('wb.y < m.coatWeight');
    expect(on).toContain(`${PT_PAIR_WEIGHT_BASE}u`);
    expect(on).not.toContain('m.coatWeight > 0.5');
    expect(on).not.toContain('m.transmissionWeight > 0.5');
  });

  it('is refused with ReSTIR and with the reduced material LOD (both keep the thresholds)', () => {
    expect(() => resolveIntegratorOptions({ materials: stoch(), restir: {} })).toThrow(/restir/);
    expect(() => resolveIntegratorOptions({ materials: stoch(), materialLod: 'secondary' })).toThrow(/materialLod/);
    expect(() => resolveIntegratorOptions({ materials: stoch() })).not.toThrow();
    expect(() => resolveIntegratorOptions({ materials: thr(), materialLod: 'secondary' })).not.toThrow();
  });
});
