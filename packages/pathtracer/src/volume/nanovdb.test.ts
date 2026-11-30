// P1.7 `volumes.gridSource: 'nanovdb'` at the kernel-text level. The module here is a STAND-IN with the names and signatures of `@pmndrs/vdb`'s `vdbModuleWgsl`
// (this package does not depend on it); the real module is compiled into the kernels by `bench/scenes/volumes/vdb-nanovdb.test.ts`.
import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { RESERVED, balanced, declaredIdentifiers } from '../../../raytracer/src/wgsl-names.testutil.ts';
import { ptMegakernelBuild } from '../integrator/megakernel.ts';
import { ptWavefrontBuild } from '../wavefront/wavefront.ts';
import { PT_NANOVDB_SLOT, PtNanovdbSync, type PtNanovdbPool } from './nanovdb.ts';
import { PT_VOLUME_BINDING, ptVolumeMediaCompatible, ptVolumeMediaData, ptVolumeNanovdb, ptVolumeValidate, ptVolumeWgsl } from './volume-wgsl.ts';
import type { PtVolumeOptions } from './volume.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };

/** The declarations a kernel uses of the vdb module (profile `majorant`, `minima`), with trivial bodies. */
export const NANOVDB_STAND_IN = /* wgsl */ `@group(2) @binding(16) var<storage, read> vdbPool: array<u32>;
struct VdbAccessor {
    grid: u32,
    leaf: u32,
}
fn vdbAccessorInit(g: u32) -> VdbAccessor {
    return VdbAccessor(g, 0u);
}
fn vdbSample(acc: ptr<function, VdbAccessor>, xyz: vec3f) -> f32 {
    return bitcast<f32>(vdbPool[(*acc).grid]) + xyz.x * 0.0;
}
struct VdbMajorantIter {
    grid: u32,
    t: f32,
    tMax: f32,
}
fn vdbMajorantInit(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {
    return VdbMajorantIter(g, tMin + (o.x + d.x) * 0.0, tMax);
}
fn vdbMajorantNext(it: ptr<function, VdbMajorantIter>) -> vec3f {
    let t0 = (*it).t;
    (*it).t = (*it).tMax;
    return vec3f(t0, (*it).tMax, bitcast<f32>(vdbPool[(*it).grid]));
}
fn vdbMajorantMinimum(it: ptr<function, VdbMajorantIter>) -> f32 {
    return 0.0 * (*it).t;
}`;

const grid = { resolution: [8, 8, 8] as const, worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 };
const homog: PtVolumeOptions = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
const gridded: PtVolumeOptions = { ...homog, media: [{ ...homog.media[0]!, grid }] };
const bricked: PtVolumeOptions = { ...gridded, majorant: 'brick' };
const nano = (base: PtVolumeOptions, gridId = 0): PtVolumeOptions => ({ ...base, gridSource: 'nanovdb', nanovdb: { wgsl: NANOVDB_STAND_IN }, media: base.media.map((m) => (m.grid ? { ...m, grid: { ...m.grid, gridId } } : m)) });
const build = (volumes: PtVolumeOptions) => ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes }, shortenNames: false, minify: false }).code;
const storage = (text: string): string[] => text.match(/var<storage[^;]*;/g) ?? [];

describe("volumes.gridSource 'nanovdb' (P1.7)", () => {
  it("'dense' (the default) is the text of before: naming it changes nothing, and no dense kernel mentions the pool", () => {
    for (const base of [gridded, bricked, { ...bricked, shadowTracking: 'residual' as const }, homog]) {
      const text = build(base);
      expect(build({ ...base, gridSource: 'dense' })).toBe(text);
      expect(text).not.toMatch(/vdb|Vdb/);
    }
    // a homogeneous table has no grid: the option changes nothing
    expect(build({ ...homog, gridSource: 'nanovdb' })).toBe(build(homog));
    expect(ptVolumeNanovdb({ ...homog, gridSource: 'nanovdb' })).toBe(false);
    expect(ptVolumeNanovdb(nano(gridded))).toBe(true);
    expect(ptVolumeNanovdb(gridded)).toBe(false);
  });

  it('the pool is ONE storage buffer at group 2 binding 16; no grid texture, no majorant texture, no sampler', () => {
    expect(PT_NANOVDB_SLOT).toEqual({ group: 2, firstBinding: PT_VOLUME_BINDING });
    for (const base of [gridded, bricked, { ...bricked, shadowTracking: 'residual' as const }, { ...bricked, freeFlight: 'decomposition' as const }, { ...bricked, shadowTracking: 'telescoping' as const }]) {
      const text = build(nano(base));
      expect(text).toContain('@group(2) @binding(16) var<storage, read> vdbPool: array<u32>;');
      expect(storage(text).filter((d) => d.includes('vdb'))).toHaveLength(1);
      expect(text.match(/@group\(2\) @binding\(16\)/g)).toHaveLength(1);
      for (const gone of ['texture_3d', 'ptVolGrid', 'ptVolMaj', 'ptVolInd', 'ptVolSampler', 'struct PtDda', '@binding(17)', '@binding(20)', '@binding(21)']) expect(text, gone).not.toContain(gone);
      expect(text).toContain('var acc = vdbAccessorInit(u32(m.info.y));');
      expect(text).toContain('return vdbSample(&acc, gx);');
      expect(balanced(text)).toBe(true);
      for (const name of declaredIdentifiers(text)) expect(RESERVED.has(name), name).toBe(false);
    }
  });

  it("majorant 'brick' walks the pool's bricks; the minima come from vdbMajorantMinimum only when the estimator reads them", () => {
    const plain = build(nano(bricked));
    expect(plain).toContain('fn ptDdaInit(m: PtVolMedium, o: vec3f, d: vec3f, tmax: f32) -> VdbMajorantIter {');
    expect(plain).toContain('return vdbMajorantInit(u32(m.info.y), a, b, 0.0, tmax);');
    expect(plain).toContain('fn ptDdaNext(s: ptr<function, VdbMajorantIter>) -> vec3f {');
    expect(plain).not.toContain('vdbMajorantMinimum(s)');
    for (const opt of [{ shadowTracking: 'residual' as const }, { shadowTracking: 'telescoping' as const }, { freeFlight: 'decomposition' as const }]) {
      const text = build(nano({ ...bricked, ...opt }));
      expect(text).toContain('fn ptDdaNext(s: ptr<function, VdbMajorantIter>) -> vec4f {');
      expect(text).toContain('return vec4f(sg, vdbMajorantMinimum(s));');
    }
    // the callers are the dense ones, character for character (the walk's type is inferred)
    const callers = (text: string): string => text.slice(text.indexOf('fn ptVolSampleBrick('), text.indexOf('fn ptVolSample('));
    expect(callers(plain)).toBe(callers(build(bricked)));
    expect(callers(plain).length).toBeGreaterThan(500);
    // the global majorant has no walk
    expect(build(nano(gridded))).not.toContain('vdbMajorantInit');
  });

  it('the medium table carries the grid id in info.y (the stride and every other row are the dense ones)', () => {
    const dense = ptVolumeMediaData(gridded);
    const data = ptVolumeMediaData(nano(gridded, 3));
    expect(data.length).toBe(dense.length);
    expect([...data.slice(8, 12)]).toEqual([1, 3, 0, 0]);
    expect([...dense.slice(8, 12)]).toEqual([1, 8, 8, 8]);
    expect([...data.slice(0, 8)]).toEqual([...dense.slice(0, 8)]);
    expect([...data.slice(12)]).toEqual([...dense.slice(12)]);
    // two grids at the one binding: different ids, different resolutions allowed
    const two: PtVolumeOptions = { ...homog, gridSource: 'nanovdb', nanovdb: { wgsl: NANOVDB_STAND_IN }, media: [{ ...homog.media[0]!, grid: { ...grid, gridId: 0 } }, { ...homog.media[0]!, grid: { ...grid, resolution: [16, 8, 4], gridId: 1 } }] };
    expect(() => ptVolumeValidate(two)).not.toThrow();
    expect(() => ptVolumeValidate({ ...two, gridSource: 'dense', media: two.media.map((m) => ({ ...m, grid: { ...m.grid!, gridId: undefined } })) })).toThrow(/share one resolution/);
    const text = ptVolumeWgsl(two);
    expect(text.match(/var<storage/g)).toHaveLength(1);
    expect(() => ptVolumeMediaCompatible(nano(gridded, 0), nano(gridded, 1))).toThrow(/grid id/);
    expect(() => ptVolumeMediaCompatible(nano(gridded, 2), nano(gridded, 2))).not.toThrow();
  });

  it('refuses what has no meaning with a pool, and a grid id without it', () => {
    expect(() => ptVolumeValidate({ ...gridded, gridSource: 'nanovdb' })).toThrow(/nanovdb\.wgsl/);
    expect(() => ptVolumeValidate({ ...gridded, gridSource: 'nanovdb', nanovdb: { wgsl: NANOVDB_STAND_IN } })).toThrow(/gridId/);
    expect(() => ptVolumeValidate(nano(gridded, -1))).toThrow(/gridId/);
    expect(() => ptVolumeValidate(nano(gridded, 0.5))).toThrow(/gridId/);
    expect(() => ptVolumeValidate(nano({ ...gridded, gridLayout: 'atlas' }))).toThrow(/atlas/);
    expect(() => ptVolumeValidate(nano({ ...gridded, densityFilter: 'hardware' }))).toThrow(/hardware/);
    expect(() => ptVolumeValidate(nano({ ...gridded, densityFilter: 'stochastic' }))).toThrow(/stochastic/);
    expect(() => ptVolumeValidate(nano({ ...gridded, media: [{ ...gridded.media[0]!, grid: { ...grid, densityScale: 2 } }] }))).toThrow(/densityScale/);
    expect(() => ptVolumeValidate({ ...nano(gridded), gridSource: 'dense' })).toThrow(/gridId is only for/);
  });

  it('wavefront: the pool is bound by the intersect and shadow kernels only, and every kernel stays within 10 storage buffers', () => {
    for (const scenePacking of ['split', 'packed'] as const) {
      for (const base of [gridded, bricked, { ...bricked, shadowTracking: 'residual' as const, trRoulette: true }, { ...bricked, freeFlight: 'decomposition' as const }, { ...gridded, outputs: true }]) {
        const wf = ptWavefrontBuild(caps, { format: {}, layout, scenePacking, integrator: { volumes: nano(base) }, shortenNames: false, minify: false });
        const dense = ptWavefrontBuild(caps, { format: {}, layout, scenePacking, integrator: { volumes: base }, shortenNames: false, minify: false });
        let checked = 0;
        for (const [name, kernel] of Object.entries(wf) as [string, { code: string } | null | undefined][]) {
          if (!kernel || typeof kernel.code !== 'string') continue;
          checked++;
          const n = storage(kernel.code).length;
          expect(n, `${scenePacking} ${name}`).toBeLessThanOrEqual(10);
          const pool = kernel.code.includes('var<storage, read> vdbPool');
          expect(pool, `${scenePacking} ${name}`).toBe(name === 'intersect' || name === 'shadow');
          expect(kernel.code).not.toContain('texture_3d');
          // one buffer more than the dense kernel (which binds textures, not buffers, for the grid)
          const d = (dense as unknown as Record<string, { code: string }>)[name]!.code;
          expect(n - storage(d).length, `${scenePacking} ${name}`).toBe(pool ? 1 : 0);
          expect(balanced(kernel.code)).toBe(true);
        }
        expect(checked).toBeGreaterThanOrEqual(4); // camera, intersect, shade, shadow
      }
    }
  });
});

describe('PtNanovdbSync', () => {
  it('updates the pool before the bind group and asks for a rebuild only when the buffer moved', () => {
    const calls: string[] = [];
    const pool = { version: 4, update: () => void calls.push('update'), bindGroupEntry: (slot: { group: number; firstBinding: number }) => ({ binding: slot.firstBinding, resource: { buffer: {} as GPUBuffer } }) } satisfies PtNanovdbPool & { version: number };
    const sync = new PtNanovdbSync(pool);
    const encoder = {} as GPUCommandEncoder;
    expect(sync.update(encoder)).toBe(false); // first frame: no group exists yet
    expect(sync.update(encoder)).toBe(false);
    pool.version = 5; // a growth replaced the buffer
    expect(sync.update(encoder)).toBe(true);
    expect(sync.update(encoder)).toBe(false);
    expect(calls).toHaveLength(4);
    expect(sync.entry().binding).toBe(16);
  });
});
