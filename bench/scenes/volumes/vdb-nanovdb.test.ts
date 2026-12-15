// P1.7: the @pmndrs/vdb side of `volumes.gridSource: 'nanovdb'` against this repo's own twins (CPU only), and the REAL module text inside the kernels.
import { buildCaps } from '@pmndrs/raytracer';
import { brickMajorants, gridDensity, ptMegakernelBuild, ptWavefrontBuild, type PtVolumeOptions } from '@pmndrs/pathtracer';
import { vdbBrickMajorant, vdbBuildFromDense, vdbReadValueF32Cpu, vdbSampleTrilinearCpu } from '@pmndrs/vdb/tools';
import { describe, expect, it } from 'vitest';
import { nanovdbImageFromDense, nanovdbKeep, nanovdbModuleOptions, nanovdbModuleWgsl } from './vdb-nanovdb.ts';

/** x fastest (`i + nx (j + ny k)`: this repo's arrays) -> x-major (`(i ny + j) nz + k`: `vdbBuildFromDense`'s default layout). The first build transposed every grid this way. */
function toXMajor(density: Float32Array, [nx, ny, nz]: readonly [number, number, number]): Float32Array {
  const out = new Float32Array(density.length);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out[(i * ny + j) * nz + k] = density[i + nx * (j + ny * k)] as number;
  return out;
}

/** A deterministic block with empty regions (whole 8^3 leaves of zeros), values on every face and one exact-zero plane. */
function block(res: readonly [number, number, number]): Float32Array {
  const [nx, ny, nz] = res;
  const d = new Float32Array(nx * ny * nz);
  let s = 0x9e3779b9;
  const rnd = (): number => ((s = Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x297a2d39) >>> 0) / 4294967296;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const r = rnd();
    const hole = i >= 8 && i < 24 && j >= 8 && j < 16; // two empty leaves along x, through z
    d[i + nx * (j + ny * k)] = hole || k === 5 ? 0 : Math.fround(r * r * 3);
  }
  return d;
}

const RES = [37, 21, 26] as const;
const DENSE = block(RES);
const IMAGE = nanovdbImageFromDense(DENSE, RES);
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

describe('NanoVDB image of a dense grid (P1.7)', () => {
  it("layout 'x-fastest' builds the image of the transposed copy, bit for bit (no copy of the grid is made any more)", () => {
    const transposed = vdbBuildFromDense(toXMajor(DENSE, RES), [...RES], { gridName: 'density' });
    expect(IMAGE.length).toBe(transposed.length);
    let diff = 0;
    for (let w = 0; w < IMAGE.length; w++) if (IMAGE[w] !== transposed[w]) diff++;
    expect(diff).toBe(0);
    expect(() => nanovdbImageFromDense(DENSE, [37, 21, 25])).toThrow();
  });

  it('every voxel centre reads the dense value bit for bit; outside the grid reads 0', () => {
    const [nx, ny, nz] = RES;
    let diff = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (!Object.is(vdbReadValueF32Cpu(IMAGE, [i, j, k]), DENSE[i + nx * (j + ny * k)])) diff++;
    expect(diff).toBe(0);
    for (const p of [[-1, 0, 0], [nx, 3, 3], [3, ny, 3], [3, 3, nz], [3, -1, 3]] as [number, number, number][]) expect(vdbReadValueF32Cpu(IMAGE, p)).toBe(0);
    // an untransposed array is a different grid (the layout trap): the check above must be able to fail
    const wrong = nanovdbImageFromDense(toXMajor(DENSE, RES), [nx, ny, nz]);
    let wrongDiff = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (!Object.is(vdbReadValueF32Cpu(wrong, [i, j, k]), DENSE[i + nx * (j + ny * k)])) wrongDiff++;
    expect(wrongDiff).toBeGreaterThan(1000);
  });

  it("the trilinear sample with outside 'zero' equals gridDensity (the twin of ptVolDensity), inside, across the faces and outside", () => {
    const dens = gridDensity({ resolution: RES, worldToIndex: IDENTITY, densityMax: 3 }, DENSE);
    let s = 12345;
    const rnd = (): number => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
    let worst = 0;
    for (let n = 0; n < 20000; n++) {
      const p: [number, number, number] = [Math.fround(-2 + rnd() * (RES[0] + 3)), Math.fround(-2 + rnd() * (RES[1] + 3)), Math.fround(-2 + rnd() * (RES[2] + 3))];
      worst = Math.max(worst, Math.abs(vdbSampleTrilinearCpu(IMAGE, p, { outside: 'zero' }) - dens(p[0], p[1], p[2])));
    }
    expect(worst).toBeLessThanOrEqual(1e-6);
  });

  it("align 'pathtracer' bricks equal brickMajorants (maxima and minima, same cell count)", () => {
    const ours = brickMajorants(RES, DENSE, { minima: true });
    const theirs = vdbBrickMajorant(IMAGE, { align: 'pathtracer', resolution: [...RES], minima: true, outside: 'zero' });
    expect([...theirs.dims]).toEqual(ours.resolution);
    expect(theirs.brickLog2).toBe(3);
    expect([...(theirs.origin ?? [])]).toEqual([-1, -1, -1]);
    expect(theirs.data).toEqual(ours.values);
    expect(theirs.minima).toEqual(ours.minima);
    expect(Math.max(...ours.values)).toBeGreaterThan(0);
  });
});

describe('the module options (pmndrs/vdb P1.16: cache, keep)', () => {
  it("the default module caches the lower node and carries only what the kernels call", () => {
    expect(nanovdbModuleOptions({ brick: true, minima: true })).toMatchObject({ reader: 'lean', outside: 'zero', profile: 'majorant', majorant: 'brick', minima: true, cache: 'lower' });
    expect(nanovdbModuleOptions({ brick: false, minima: false })).toMatchObject({ reader: 'lean', outside: 'zero', profile: 'sample', cache: 'lower' });
    expect(nanovdbModuleOptions({ brick: true, minima: false, cache: 'lowerLeaf' }).cache).toBe('lowerLeaf');
    expect(nanovdbKeep({ brick: false, minima: false })).toEqual(['vdbAccessorInit', 'vdbSample']);
    expect(nanovdbKeep({ brick: true, minima: false })).toEqual(['vdbAccessorInit', 'vdbSample', 'vdbMajorantInit', 'vdbMajorantNext']);
    expect(nanovdbKeep({ brick: true, minima: true })).toEqual(['vdbAccessorInit', 'vdbSample', 'vdbMajorantInit', 'vdbMajorantNext', 'vdbMajorantMinimum']);
    for (const o of [{ brick: false, minima: false }, { brick: true, minima: false }, { brick: true, minima: true }]) {
      const text = nanovdbModuleWgsl(o);
      const functions = [...text.matchAll(/\nfn (vdb[A-Z]\w*)\(/g)].map((m) => m[1]);
      // the public functions left are the kept ones and the readers they call
      for (const name of nanovdbKeep(o)) expect(functions, name).toContain(name);
      for (const gone of ['vdbIsActive', 'vdbRayClip', 'vdbWorldToIndex', 'vdbIndexToWorld', 'vdbWorldToIndexDir', 'vdbMajorantGlobal']) expect(text, gone).not.toContain(`fn ${gone}(`);
      if (!o.minima) expect(text).not.toContain('fn vdbMajorantMinimum(');
      if (!o.brick) expect(text).not.toContain('fn vdbMajorantInit(');
      // the module without `keep` is the larger text, with the same kept functions character for character
      const all = nanovdbModuleWgsl({ ...o, keep: false });
      expect(all.length - text.length, JSON.stringify(o)).toBeGreaterThan(1500);
      const body = (from: string, name: string): string => from.slice(from.indexOf(`fn ${name}(`), from.indexOf('\nfn ', from.indexOf(`fn ${name}(`) + 4));
      for (const name of nanovdbKeep(o)) expect(body(text, name)).toBe(body(all, name));
      expect(all).toContain('fn vdbIsActive(');
    }
    // the cache changes the reader, never the walk
    const walk = (text: string): string => text.slice(text.indexOf('fn vdb_maj_clip('));
    expect(walk(nanovdbModuleWgsl({ brick: true, minima: true, cache: 'leaf' }))).toBe(walk(nanovdbModuleWgsl({ brick: true, minima: true })));
    expect(nanovdbModuleWgsl({ brick: true, minima: true, cache: 'leaf' })).not.toBe(nanovdbModuleWgsl({ brick: true, minima: true }));
  });

  it("walk 'nodeMax' (#70): the tree's own node maxima, the vendored reader, the same four entry points; brick stays the default", () => {
    expect(nanovdbModuleOptions({ brick: true, minima: false, walk: 'nodeMax' })).toMatchObject({ profile: 'majorant', majorant: 'nodeMax', reader: 'vendored', outside: 'zero' });
    expect(nanovdbModuleOptions({ brick: true, minima: false, walk: 'nodeMax' })).not.toHaveProperty('cache'); // the vendored accessor has its own cache; the module refuses the option
    expect(nanovdbModuleOptions({ brick: true, minima: false })).toMatchObject({ majorant: 'brick', reader: 'lean' });
    expect(nanovdbModuleOptions({ brick: false, minima: false, walk: 'nodeMax' })).toMatchObject({ profile: 'sample', reader: 'lean' }); // no walk, no nodeMax
    expect(nanovdbModuleWgsl({ brick: true, minima: false, walk: 'brick' })).toBe(nanovdbModuleWgsl({ brick: true, minima: false }));
    const text = nanovdbModuleWgsl({ brick: true, minima: false, walk: 'nodeMax' });
    for (const name of nanovdbKeep({ brick: true, minima: false })) expect(text, name).toContain(`fn ${name}(`);
    expect(text).toContain('struct VdbAccessor');
    expect(text).not.toContain('fn vdbMajorantMinimum(');
    expect(nanovdbModuleWgsl({ brick: true, minima: true, walk: 'nodeMax' })).toContain('fn vdbMajorantMinimum(');
  });
});

describe('the real @pmndrs/vdb module in the kernels (P1.7)', () => {
  const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
  const layout = { normals: true, uvs: false, positions: true };
  const grid = { resolution: [8, 8, 8] as const, worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 };
  const base: PtVolumeOptions = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3, grid }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
  const nano = (v: PtVolumeOptions, brick: boolean, minima: boolean): PtVolumeOptions => ({ ...v, gridSource: 'nanovdb', nanovdb: { wgsl: nanovdbModuleWgsl({ brick, minima }) }, media: v.media.map((m) => ({ ...m, grid: { ...m.grid!, gridId: 0 } })) });
  const storage = (text: string): string[] => text.match(/var<storage/g) ?? [];
  const POOL = /@group\(2\)\s*@binding\(16\)\s*var<storage,\s*read>/g; // also in minified text
  const variants: [string, PtVolumeOptions, PtVolumeOptions][] = [
    ['global', base, nano(base, false, false)],
    ['brick', { ...base, majorant: 'brick' }, nano({ ...base, majorant: 'brick' }, true, false)],
    ['brick + residual', { ...base, majorant: 'brick', shadowTracking: 'residual', trRoulette: true }, nano({ ...base, majorant: 'brick', shadowTracking: 'residual', trRoulette: true }, true, true)],
    ['brick + decomposition', { ...base, majorant: 'brick', freeFlight: 'decomposition' }, nano({ ...base, majorant: 'brick', freeFlight: 'decomposition' }, true, true)],
  ];

  it('megakernel: one storage buffer for the grid data (binding 16), no 3D texture, and the default pipeline (prune, shorten, minify) keeps the text valid', () => {
    for (const [name, dense, volumes] of variants) {
      const plain = ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes }, shortenNames: false, minify: false }).code;
      expect(plain, name).toContain('@group(2) @binding(16) var<storage, read> vdbPool: array<u32>;');
      expect(plain.match(POOL), name).toHaveLength(1);
      expect(plain, name).not.toContain('texture_3d');
      const shipped = ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes } }).code;
      const denseShipped = ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes: dense } }).code;
      expect(storage(shipped).length - storage(denseShipped).length, name).toBe(1);
      expect(shipped.match(/texture_3d/g), name).toBeNull();
      expect(shipped.match(POOL), name).toHaveLength(1);
      expect(shipped.length, name).toBeLessThan(denseShipped.length + 12_000);
    }
  });

  it("walk 'nodeMax' (#70): megakernel and wavefront build, one pool binding, no texture, a bigger text than the brick walk's (the vendored reader + march layer)", () => {
    const vol: PtVolumeOptions = { ...base, majorant: 'brick' };
    const mk = (walk: 'brick' | 'nodeMax'): PtVolumeOptions => ({ ...vol, gridSource: 'nanovdb', nanovdb: { wgsl: nanovdbModuleWgsl({ brick: true, minima: false, walk }) }, media: vol.media.map((m) => ({ ...m, grid: { ...m.grid!, gridId: 0 } })) });
    const brick = ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes: mk('brick') } }).code;
    const node = ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes: mk('nodeMax') } }).code;
    expect(node.match(POOL)).toHaveLength(1);
    expect(node.match(/texture_3d/g)).toBeNull();
    expect(storage(node)).toHaveLength(storage(brick).length);
    expect(node.length).toBeGreaterThan(brick.length);
    for (const scenePacking of ['split', 'packed'] as const) {
      const wf = ptWavefrontBuild(caps, { format: {}, layout, scenePacking, integrator: { volumes: mk('nodeMax') } }) as unknown as Record<string, { code?: string } | null>;
      for (const [kernel, built] of Object.entries(wf)) if (built && typeof built.code === 'string') expect(storage(built.code).length, `${scenePacking} ${kernel}`).toBeLessThanOrEqual(10);
    }
  });

  it('wavefront: every kernel stays within the 10 storage buffers per stage of Apple GPUs, split and packed scene copies', () => {
    for (const scenePacking of ['split', 'packed'] as const) {
      for (const [name, , volumes] of variants) {
        const wf = ptWavefrontBuild(caps, { format: {}, layout, scenePacking, integrator: { volumes } }) as unknown as Record<string, { code?: string } | null>;
        let pools = 0;
        for (const [kernel, built] of Object.entries(wf)) {
          if (!built || typeof built.code !== 'string') continue;
          expect(storage(built.code).length, `${name} ${scenePacking} ${kernel}`).toBeLessThanOrEqual(10);
          if ((built.code.match(POOL) ?? []).length === 1) pools++;
        }
        expect(pools, `${name} ${scenePacking}`).toBe(2); // intersect and shadow
      }
    }
  });
});
