import { buildCaps, createMaterial } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { PT_BSDF_DIFFTRANS, PT_BSDF_DIFFUSE, PT_BSDF_LAYERED, PT_BSDF_THIN } from './bsdf.ts';
import { PT_NO_FEATURES, ptBsdfFromMaterial, ptBsdfOpenPbrWgsl, ptBsdfReduced, ptMaterialFeatures, ptReducedKernelFeatures, type PtMaterialOptions } from './adapter.ts';
import { ptMegakernelWgsl } from '../integrator/megakernel.ts';
import { ptRestirUnsupported } from '../restir/restir.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };

const sheet = (extra: object = {}) => createMaterial({ baseColor: [0.5, 0.4, 0.3], baseWeight: 1, subsurfaceWeight: 0.4, subsurfaceColor: [1, 0.5, 0.25], specularWeight: 0, ...extra });
const opts = (f: Partial<typeof PT_NO_FEATURES> & { diffTrans?: boolean }): PtMaterialOptions => ({ features: { ...PT_NO_FEATURES, ...f }, layered: { layering: 'albedo' } });

describe('diffuse transmission in the OpenPBR adapter (P2.29)', () => {
  it('features: only a dielectric-end material with a subsurface weight turns diffTrans on, and the key is absent otherwise', () => {
    expect(ptMaterialFeatures([createMaterial({ specularWeight: 0 })])).toEqual(PT_NO_FEATURES);
    expect('diffTrans' in ptMaterialFeatures([createMaterial({}), createMaterial({ subsurfaceWeight: 0 })])).toBe(false);
    expect(ptMaterialFeatures([sheet()]).diffTrans).toBe(true);
    expect(ptMaterialFeatures([sheet({ metalness: 1 })]).diffTrans).toBeUndefined();
    expect(ptMaterialFeatures([sheet({ transmissionWeight: 1 })]).diffTrans).toBeUndefined();
    // the subsurface lobe replaces the layered one, so a specular > 0 sheet does not ask for the layered code
    expect(ptMaterialFeatures([sheet({ specularWeight: 1 })]).layered).toBe(false);
  });

  it('a sheet is reflectance base (1 - w) and transmittance colour * w (what the pbrt exporter writes)', () => {
    const f = ptMaterialFeatures([sheet()]);
    const p = ptBsdfFromMaterial(sheet(), { features: f }, 0);
    expect(p.kind).toBe(PT_BSDF_DIFFTRANS);
    expect(p.reflectance[0]).toBeCloseTo(0.5 * 0.6, 12);
    expect(p.reflectance[1]).toBeCloseTo(0.4 * 0.6, 12);
    expect(p.eta[0]).toBeCloseTo(0.4, 12);
    expect(p.eta[1]).toBeCloseTo(0.2, 12);
    expect(p.eta[2]).toBeCloseTo(0.1, 12);
  });

  it('wins over the layered lobe, loses to metal and to specular transmission, and is ignored without the feature', () => {
    const withLayered = { ...ptMaterialFeatures([sheet(), createMaterial({ specularWeight: 1 })]) };
    expect(withLayered.layered).toBe(true);
    expect(ptBsdfFromMaterial(sheet({ specularWeight: 1 }), { features: withLayered }, 0).kind).toBe(PT_BSDF_DIFFTRANS);
    expect(ptBsdfFromMaterial(sheet({ specularWeight: 1 }), { features: { ...withLayered, diffTrans: false } }, 0).kind).toBe(PT_BSDF_LAYERED);
    expect(ptBsdfFromMaterial(sheet({ metalness: 1 }), { features: ptMaterialFeatures([sheet(), sheet({ metalness: 1 })]) }, 0).kind).not.toBe(PT_BSDF_DIFFTRANS);
    expect(ptBsdfFromMaterial(sheet({ transmissionWeight: 1, thinWalled: true }), { features: ptMaterialFeatures([sheet({ transmissionWeight: 1, thinWalled: true })]) }, 0).kind).toBe(PT_BSDF_THIN);
    expect(ptBsdfFromMaterial(sheet(), { features: PT_NO_FEATURES }, 0).kind).toBe(PT_BSDF_DIFFUSE);
  });

  it('the reduced adapter (R1) passes the lobe through unchanged, and the reduced kernel keeps the feature', () => {
    const o = opts({ diffTrans: true });
    expect(ptBsdfReduced(sheet(), o, 0.3, 0.8)).toEqual(ptBsdfFromMaterial(sheet(), o, 0.3));
    expect(ptReducedKernelFeatures({ ...PT_NO_FEATURES, diffTrans: true }).diffTrans).toBe(true);
    expect('diffTrans' in ptReducedKernelFeatures(PT_NO_FEATURES)).toBe(false);
  });

  it('the WGSL adapter has the branch only with the feature', () => {
    expect(ptBsdfOpenPbrWgsl(opts({}))).not.toMatch(/ptDt|DIFFTRANS/);
    const on = ptBsdfOpenPbrWgsl(opts({ diffTrans: true }));
    expect(on).toContain('p.kind = PT_BSDF_DIFFTRANS;');
    expect(on).toContain('p.reflectance = r * (1.0 - ptDt.x);');
    expect(on).toContain('p.eta = ptDt.yzw * ptDt.x;');
  });

  it('both integrators write ptDt before the adapter runs; kernels without the feature have no trace of it', () => {
    const build = (f: object) => ptMegakernelWgsl(caps, { format: {}, layout, integrator: { materials: opts(f) }, minify: false, shortenNames: false });
    const off = build({});
    expect(off).not.toMatch(/ptDt|ptMaterialDiffTrans|DIFFTRANS/);
    const on = build({ diffTrans: true });
    expect(on).toMatch(/ptDt = ptMaterialDiffTrans\(hit\.material\);\n\s+let bp = ptBsdfFromMaterial\(mat/);
    expect(on).toContain('const PT_BSDF_DIFFTRANS: u32 = 6u;');
    expect(on).toMatch(/fn ptMaterialDiffTrans\(id: u32\) -> vec4f/);
    // thin film next to it: the film is switched off for a sheet (its words hold the weight and colour)
    expect(build({ diffTrans: true, thinFilm: true, layered: true })).toMatch(/&& ptDt\.x <= 0\.0\)/);
  });

  it('ReSTIR refuses the lobe (its G-buffer has no transmittance)', () => {
    expect(ptRestirUnsupported({ integrator: { materials: opts({ diffTrans: true }), restir: { bias: 'unbiased' } } as never })).toMatch(/diffuse-transmission/);
  });
});
