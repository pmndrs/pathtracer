import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { PT_VOLUME_OUTPUT_VEC4, type PtVolumeOptions, type PtVolumeOutputs } from '../volume/volume.ts';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';
import { ptMegakernelBuild } from './megakernel.ts';
import { PT_TILE, ptCapBudgets, ptRenderAllocatedTiled, ptTileBudgets, ptTileCompactSim, ptTileCompactSplitSim, ptTileCompactWgsl, ptTileGrid, ptTileReduceWgsl, ptTileSplits, ptTileTable, ptTileTailVec4, type PtTileKernel } from './tiles.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const med = { sigmaT: [1, 1, 1] as [number, number, number], albedo: [0.9, 0.9, 0.9] as [number, number, number], g: 0.3 };
const volumes = (extra: object): PtVolumeOptions => ({ media: [med], materials: [{ interior: 0, exterior: 0, boundary: false }], outputs: true, ...extra });
const build = (extra: object) => ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes: volumes(extra) } as never, shortenNames: false }).code;

describe('V810 tile retirement', () => {
  it('tile grid and tail size', () => {
    expect(ptTileGrid(64, 64)).toEqual({ tilesX: 8, tilesY: 8, count: 64 });
    expect(ptTileGrid(65, 9)).toEqual({ tilesX: 9, tilesY: 2, count: 18 });
    expect(ptTileTailVec4(64, 64)).toBe(128);
  });

  it('tile budgets: max (default), quantile, grid rounding, edge tiles use real pixels only', () => {
    const w = 10, h = 9; // 2 x 2 tiles; right column 2 px wide, bottom row 1 px tall
    const px = new Float32Array(w * h).fill(16);
    px[0] = 100; // tile 0 max
    px[9 * 0 + 9] = 48; // pixel (9, 0): tile 1
    px[8 * w + 9] = 33; // pixel (9, 8): tile 3 (1 x 2 real pixels... only one row)
    const b = ptTileBudgets(px, w, h, { grid: 16 });
    expect(Array.from(b)).toEqual([112, 48, 16, 48]);
    // 0.5 quantile of tile 0 (64 pixels, one outlier) is the plain 16
    expect(ptTileBudgets(px, w, h, { quantile: 0.5 })[0]).toBe(16);
    expect(() => ptTileBudgets(new Float32Array(3), w, h)).toThrow(/budgets for/);
  });

  it('cap: budgets clamp at the quantile, rounded up to the grid', () => {
    const b = Float32Array.from({ length: 100 }, (_, i) => i + 1); // 1..100
    const c = ptCapBudgets(b, 0.9, 16);
    expect(Math.max(...c)).toBe(96); // the 90th value is 90, rounded up to 96
    expect(c[0]).toBe(1);
    expect(Array.from(ptCapBudgets(b, 1))).toEqual(Array.from(b));
  });

  it('compaction twin: live tiles advance by step, retire exactly when the budget is a multiple of it', () => {
    let table: Float32Array = ptTileTable([32, 16, 0, 48]);
    const seen: number[][] = [];
    for (let k = 0; k < 4; k++) { const r = ptTileCompactSim(table, 16); seen.push(r.live); table = r.table; }
    expect(seen).toEqual([[0, 1, 3], [0, 3], [3], []]);
    expect(Array.from(table).filter((_, i) => i % 4 === 1)).toEqual([32, 16, 0, 48]);
  });

  it('compaction kernel text: constants follow the film and the volume-output layout', () => {
    expect(PT_VOLUME_OUTPUT_VEC4).toBe(3); // ptTileCompactWgsl hard-codes the tail base (1 + 3) * pixels
    const code = ptTileCompactWgsl(64, 32, 16);
    expect(code).toContain(`const TILES = ${ptTileGrid(64, 32).count}u;`);
    expect(code).toContain(`const BASE = ${4 * 64 * 32}u;`);
    expect(code).toContain('const STEP = 16.0;');
  });

  it('the kernel: off by default (text unchanged), needs adaptive, tile ptMain reads the list from the tail', () => {
    const plain = build({ adaptive: true });
    expect(plain).toMatch(/@builtin\(global_invocation_id\)\s*id\s*:\s*vec3u/);
    expect(plain).toMatch(/\.y\s*!=\s*0\.0/);
    expect(build({ adaptive: true, tiles: false })).toBe(plain);
    expect(() => resolveIntegratorOptions({ volumes: volumes({ tiles: true }) } as never)).toThrow(/tiles needs/);
    const tiled = build({ adaptive: true, tiles: true });
    expect(tiled).toMatch(/@builtin\(workgroup_id\)\s*wid\s*:\s*vec3u\s*,\s*@builtin\(local_invocation_id\)\s*lid/);
    expect(tiled.replace(/\s+/g, '')).toContain(`ptAccum[${1 + PT_VOLUME_OUTPUT_VEC4}u*dims.x*dims.y+tileCount+wid.x].x`);
    expect(tiled).not.toMatch(/\.y\s*!=\s*0\.0/);
    // without adaptive the plain outputs kernel is also unchanged by the new option's existence
    expect(build({})).not.toContain('workgroup_id');
  });
});

/** A fake kernel: pixel i has relative SE rse_i / sqrt(n) after n samples; the fake counts dispatched pixel-passes per tile like the GPU would. */
function fakeKernel(w: number, h: number, rse: (x: number, y: number) => number): PtTileKernel & { log: string[]; table: Float32Array; passes: number } {
  const g = ptTileGrid(w, h);
  const state = { counts: new Float32Array(w * h), table: new Float32Array(g.count * 4) as Float32Array, passes: 0, log: [] as string[] };
  const outputs = (): PtVolumeOutputs => {
    const n = w * h;
    const se = new Float32Array(n * 3), rad = new Float32Array(n * 3).fill(1);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) se[(y * w + x) * 3 + c] = state.counts[y * w + x]! > 0 ? rse(x, y) / Math.sqrt(state.counts[y * w + x]!) : 0;
    return { width: w, height: h, samples: state.passes, radiance: rad, order01: new Float32Array(n * 3), transmittance: new Float32Array(n), stdError: se, firstScatterDistance: new Float32Array(n), scatterFraction: new Float32Array(n), sampleCount: state.counts.slice() };
  };
  const k: PtTileKernel & { log: string[]; table: Float32Array; passes: number } = {
    log: state.log, get table() { return state.table; }, get passes() { return state.passes; },
    async restart(seed) { state.counts.fill(0); state.table.fill(0); state.passes = 0; state.log.push(`restart ${seed}`); },
    writeTileBudgets(b) { state.table.set(ptTileTable(b)); state.log.push('write'); },
    async runTiles(passes, step) {
      state.log.push(`run ${passes}/${step}`);
      for (let done = 0; done < passes; done += step) {
        const r = ptTileCompactSim(state.table, step);
        state.table = r.table;
        for (const t of r.live) {
          const tx = t % g.tilesX, ty = Math.floor(t / g.tilesX);
          for (let y = ty * PT_TILE; y < Math.min(h, ty * PT_TILE + PT_TILE); y++) for (let x = tx * PT_TILE; x < Math.min(w, tx * PT_TILE + PT_TILE); x++) state.counts[y * w + x]! += step;
        }
      }
      state.passes += passes;
    },
    async read() { state.log.push('read'); return outputs(); },
  };
  return k;
}

describe('ptRenderAllocatedTiled (driver with a fake kernel)', () => {
  it('one readback after the pilot, none until the end; hot tiles get more samples; every pixel reaches its target', async () => {
    const w = 32, h = 32;
    const k = fakeKernel(w, h, (x, y) => (x < 8 && y < 8 ? 4 : 1)); // one hot tile
    const r = await ptRenderAllocatedTiled(k, w, h, { pixelRelSe: { below: 0.1, quantile: 0.99 }, pilotSamples: 32, minSamples: 16, maxSamples: 4096, firstBatch: 16, seed: 7 });
    expect(k.log.filter((l) => l === 'read')).toHaveLength(2); // pilot + final
    expect(k.log.indexOf('restart 7')).toBeGreaterThan(k.log.indexOf('read')); // the fresh render starts after the pilot's readback
    expect(k.log.slice(k.log.indexOf('restart 7') + 1)).toEqual(['write', `run ${r.samples}/16`, 'read']); // no readback inside the fresh render
    const c = r.outputs.sampleCount;
    expect(c[0]).toBe(1600); // hot tile: (4 / 0.1)^2
    expect(c[31 * w + 31]).toBe(112); // cold tile: (1 / 0.1)^2 = 100, rounded up to a multiple of 16
    expect(r.achieved.pixelRelSe).toBeLessThan(0.1 + 1e-6);
    expect(r.tiles.count).toBe(16);
    // all pixels of a tile have the same count
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) expect(c[y * w + x]).toBe(c[(y - (y % 8)) * w + (x - (x % 8))]);
    expect(r.tiles.pixelSamples).toBe(c.reduce((a, b) => a + b, 0));
    expect(r.totalWithPilot).toBe(r.tiles.pixelSamples + 32 * w * h);
  });

  it('capQuantile bounds the pass count by the budget quantile, not by the hottest pixel', async () => {
    const w = 32, h = 32;
    const mk = () => fakeKernel(w, h, (x, y) => (x < 2 && y < 2 ? 40 : 1)); // 4 hot pixels (0.4%) in one tile
    const open = await ptRenderAllocatedTiled(mk(), w, h, { pixelRelSe: { below: 0.1 }, pilotSamples: 32, maxSamples: 100000, firstBatch: 16, seed: 1, dilate: false });
    const capped = await ptRenderAllocatedTiled(mk(), w, h, { pixelRelSe: { below: 0.1 }, pilotSamples: 32, maxSamples: 100000, firstBatch: 16, seed: 1, dilate: false, capQuantile: 0.99 });
    expect(open.samples).toBeGreaterThan(100000 - 1); // (40 / 0.1)^2 = 160000 clipped
    expect(capped.samples).toBe(112);
    expect(capped.achieved.pixelRelSe).toBeLessThan(0.1 + 1e-6); // the 99th percentile pixel still meets the target
  });

  it('the pilot and the fresh render use different seeds', async () => {
    const k = fakeKernel(16, 16, () => 1);
    await ptRenderAllocatedTiled(k, 16, 16, { pixelRelSe: { below: 0.5 }, seed: 123 });
    const seeds = k.log.filter((l) => l.startsWith('restart ')).map((l) => l.slice(8));
    expect(new Set(seeds).size).toBe(2);
    expect(seeds[1]).toBe('123');
  });
});

describe('V875 tile split', () => {
  const plain = build({ adaptive: true, tiles: true });

  it('off by default: the tile kernel text is unchanged; the option needs tiles and a power-of-two max', () => {
    expect(build({ adaptive: true, tiles: true, tileSplit: undefined })).toBe(plain);
    expect(() => resolveIntegratorOptions({ volumes: volumes({ adaptive: true, tileSplit: { mode: 'slices', max: 4 } }) } as never)).toThrow(/tileSplit needs/);
    expect(() => resolveIntegratorOptions({ volumes: volumes({ adaptive: true, tiles: true, tileSplit: { mode: 'slices', max: 3 } }) } as never)).toThrow(/2, 4 or 8/);
    expect(() => resolveIntegratorOptions({ volumes: volumes({ adaptive: true, tiles: true, tileSplit: { mode: 'x', max: 4 } }) } as never)).toThrow(/slices. or .lanes/);
    expect(plain).not.toContain('ptSplitA');
  });

  it('kernel text: slices writes its own slice, lanes reduces in workgroup memory', () => {
    const sl = build({ adaptive: true, tiles: true, tileSplit: { mode: 'slices', max: 4 } }).replace(/\s+/g, '');
    expect(sl).toContain('ptPath(id.xy,dims.z*splitK+slice)');
    expect(sl).toContain(`select(0u,(${1 + PT_VOLUME_OUTPUT_VEC4}u*pxCount+tileCount*5u)+(slice-1u)*${1 + PT_VOLUME_OUTPUT_VEC4}u*pxCount,slice>0u)`);
    expect(sl).not.toContain('workgroupBarrier');
    const ln = build({ adaptive: true, tiles: true, tileSplit: { mode: 'lanes', max: 4 } }).replace(/\s+/g, '');
    expect(ln).toContain('var<workgroup>ptSplitA:array<vec4f,64>');
    expect(ln).toContain('ptPath(id.xy,dims.z*splitK+lane)');
    expect(ln).toContain('workgroupBarrier()');
  });

  it('tail size and tile splits (power of two, passes multiple of step, never fewer samples than asked)', () => {
    expect(ptTileTailVec4(64, 64)).toBe(128);
    expect(ptTileTailVec4(64, 64, { mode: 'lanes', max: 4 })).toBe(64 * 5);
    expect(ptTileTailVec4(64, 64, { mode: 'slices', max: 4 })).toBe(64 * 5 + 3 * 4 * 4096);
    const b = Float32Array.from([0, 16, 64, 160, 512]);
    const { splits, passes } = ptTileSplits(b, 16, { max: 4 }); // target = 512 / 4 = 128
    expect(Array.from(splits)).toEqual([1, 1, 1, 2, 4]);
    expect(Array.from(passes)).toEqual([0, 16, 64, 80, 128]);
    for (let i = 0; i < b.length; i++) expect((passes[i] as number) * (splits[i] as number)).toBeGreaterThanOrEqual(b[i] as number);
    expect(Array.from(ptTileSplits(b, 16, { max: 4, targetPasses: 32 }).splits)).toEqual([1, 1, 2, 4, 4]);
    expect(Array.from(ptTileSplits(b, 16, { max: 1 }).passes)).toEqual([0, 16, 64, 160, 512]);
  });

  it('split compaction twin: K entries per live tile, K = 1 equals the plain list', () => {
    const t = ptTileTable([32, 0, 16], [4, 0, 1]);
    const r = ptTileCompactSplitSim(t, 16);
    expect(r.entries).toEqual([[0, 0], [0, 1], [0, 2], [0, 3], [2, 0]]);
    expect(r.table[1]).toBe(16);
    expect(r.table[2]).toBe(4); // K is kept
    const ones = ptTileCompactSplitSim(ptTileTable([16, 32]), 16);
    expect(ones.entries.map((e) => e[0])).toEqual(ptTileCompactSim(ptTileTable([16, 32]), 16).live);
  });

  it('compaction and reduction kernel text', () => {
    expect(ptTileCompactWgsl(64, 64, 16)).not.toContain('kk');
    const c = ptTileCompactWgsl(64, 64, 16, { mode: 'lanes', max: 4 });
    expect(c).toContain('atomicAdd(&live, kk)');
    expect(c).toContain('e.z');
    const r = ptTileReduceWgsl(64, 64, { mode: 'slices', max: 4 });
    expect(r).toContain(`const SLICES = ${4 * 4096 + 64 * 5}u;`);
    expect(r).toContain(`const BASE = ${4 * 4096}u;`);
  });

  it('the driver writes passes and splits, and runs the largest pass count', async () => {
    const w = 32, h = 32;
    const writes: Array<[number[], number[] | undefined]> = [];
    const k = fakeKernel(w, h, (x, y) => (x < 8 && y < 8 ? 4 : 1));
    const wrap: PtTileKernel = { ...k, restart: k.restart, read: k.read, runTiles: k.runTiles, writeTileBudgets(b, sp) { writes.push([Array.from(b), sp ? Array.from(sp) : undefined]); k.writeTileBudgets(b); } };
    const r = await ptRenderAllocatedTiled(wrap, w, h, { pixelRelSe: { below: 0.1, quantile: 0.99 }, pilotSamples: 32, minSamples: 16, maxSamples: 4096, firstBatch: 16, seed: 7, split: { max: 4 } });
    const last = writes[writes.length - 1] as [number[], number[]];
    expect(last[1][0]).toBe(4); // the hot tile (1600 samples) is split 4 ways: 400 passes -> 400 (multiple of 16 is 400)
    expect(last[0][0]).toBe(400);
    expect(last[1].slice(1).every((v) => v === 1 || v === 2 || v === 4)).toBe(true);
    expect(r.tiles.maxPasses).toBe(400);
    expect(r.tiles.pixelSamples).toBeGreaterThanOrEqual(1600 * 64);
  });
});
