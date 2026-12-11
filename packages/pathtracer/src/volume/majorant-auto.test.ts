import { describe, expect, it } from 'vitest';
import { PT_MAJORANT_AUTO_BRICKS, PT_MAJORANT_AUTO_STEP_COST, ptBrickCount, ptBrickSavingPerStep, ptResolveMajorantAuto, brickMajorants } from './volume.ts';

// #13: `majorant: 'auto'` is decided once from the grid's brick count; the resolved options are exactly the explicit ones.
const medium = (extra: object = {}) => ({ sigmaT: [1, 1, 1], albedo: [1, 1, 1], g: 0, grid: { densityMax: 1 }, ...extra });
const opts = (res: [number, number, number], volumes: object = {}, media = [medium()]) =>
  ({ integrator: { nee: true, volumes: { media, majorant: 'auto' as string, ...volumes } }, volumeGrid: { resolution: res } }) as never as Parameters<typeof ptResolveMajorantAuto>[0];
const pick = (o: Parameters<typeof ptResolveMajorantAuto>[0]) => ptResolveMajorantAuto(o).integrator?.volumes?.majorant;

describe('ptResolveMajorantAuto', () => {
  it('brick counts follow brickDims (apron cell included)', () => {
    expect(ptBrickCount([48, 48, 48])).toBe(343);
    expect(ptBrickCount([56, 56, 56])).toBe(512);
    expect(ptBrickCount([60, 115, 60])).toBe(8 * 15 * 8);
    expect(ptBrickCount([256, 256, 256])).toBe(33 ** 3);
  });
  it('picks global below the threshold and brick at or above it', () => {
    expect(pick(opts([48, 48, 48]))).toBe('global');
    expect(pick(opts([55, 55, 55]))).toBe('global');
    expect(pick(opts([56, 56, 56]))).toBe('brick');
    expect(pick(opts([60, 115, 60]))).toBe('brick');
    expect(pick(opts([256, 256, 256]))).toBe('brick');
    expect(PT_MAJORANT_AUTO_BRICKS).toBe(512);
  });
  it('majorantAuto.bricks moves the cut and is dropped from the result', () => {
    const r = ptResolveMajorantAuto(opts([48, 48, 48], { majorantAuto: { bricks: 343 } }));
    expect(r.integrator?.volumes).toEqual({ media: [medium()], majorant: 'brick' });
    expect(pick(opts([48, 48, 48], { majorantAuto: { bricks: 344 } }))).toBe('global');
  });
  it('the resolved options equal the explicit ones (same kernel text)', () => {
    const small = ptResolveMajorantAuto(opts([32, 32, 32]));
    expect(small).toEqual({ ...opts([32, 32, 32]), integrator: { nee: true, volumes: { media: [medium()], majorant: 'global' } } });
    const big = ptResolveMajorantAuto(opts([128, 128, 128]));
    expect(big.integrator?.volumes).toEqual({ media: [medium()], majorant: 'brick' });
  });
  it('estimators that need the brick walk force brick; unsupported combinations force global', () => {
    expect(pick(opts([32, 32, 32], { shadowTracking: 'residual' }))).toBe('brick');
    expect(pick(opts([32, 32, 32], { freeFlight: 'decomposition' }))).toBe('brick');
    expect(pick(opts([256, 256, 256], { guiding: 'vspg' }))).toBe('global');
    expect(pick(opts([256, 256, 256], { gridSource: 'nanovdb' }))).toBe('global');
    expect(pick(opts([256, 256, 256], {}, [medium({ emission: [1, 0, 0] })]))).toBe('global');
  });
  it('is the identity for explicit settings and for scenes without a grid medium', () => {
    const g = opts([256, 256, 256], { majorant: 'global' });
    expect(ptResolveMajorantAuto(g)).toBe(g);
    expect(pick(opts([256, 256, 256], {}, [{ sigmaT: [1, 1, 1], albedo: [1, 1, 1], g: 0 } as never]))).toBe('global');
  });
});

describe("majorantAuto.by 'cost'", () => {
  // a n^3 grid spanning a 1 m box (voxel 1/n), density 1 in a centred blob of the given radius (fraction of the box), sigma_t per metre
  const grid = (n: number, radius: number, sigma: number) => {
    const density = new Float32Array(n * n * n);
    for (let k = 0; k < n; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) density[i + n * (j + n * k)] = Math.hypot(i / n - 0.5, j / n - 0.5, k / n - 0.5) < radius ? 1 : 0;
    const worldToIndex = [n, 0, 0, n / 2 - 0.5, 0, n, 0, n / 2 - 0.5, 0, 0, n, n / 2 - 0.5];
    const m = { sigmaT: [sigma, sigma, sigma], albedo: [1, 1, 1], g: 0, grid: { resolution: [n, n, n], worldToIndex, densityMax: 1 } };
    return { density, m, resolution: [n, n, n] as [number, number, number] };
  };
  const run = (g: ReturnType<typeof grid>, auto: object = { by: 'cost' }) =>
    ptResolveMajorantAuto({ integrator: { volumes: { media: [g.m], majorant: 'auto', majorantAuto: auto } }, volumeGrid: { resolution: g.resolution, density: g.density } } as never as Parameters<typeof ptResolveMajorantAuto>[0]);

  it('saving per step follows (1 - rho) kappa 8 / 1.5', () => {
    const g = grid(64, 0.2, 10);
    const mj = brickMajorants(g.resolution, g.density);
    const rho = Array.from(mj.values).reduce((a, b) => a + b, 0) / mj.values.length;
    expect(ptBrickSavingPerStep(g.m.grid as never, [10, 10, 10], mj.values)).toBeCloseTo(((1 - rho) * (10 / 64) * 8) / 1.5, 9);
  });
  it('thin medium keeps global at any size, thick sparse medium takes brick', () => {
    expect(run(grid(96, 0.2, 1)).integrator?.volumes?.majorant).toBe('global'); // kappa 0.010
    expect(run(grid(96, 0.2, 100)).integrator?.volumes?.majorant).toBe('brick'); // kappa 1.04
    expect(run(grid(24, 0.2, 100)).integrator?.volumes?.majorant).toBe('brick'); // cost ignores the brick count
    expect(PT_MAJORANT_AUTO_STEP_COST).toBe(2);
  });
  it('stepCost moves the cut; the majorants it built are handed to the kernel', () => {
    const g = grid(64, 0.2, 40);
    const lo = run(g, { by: 'cost', stepCost: 0.01 }), hi = run(g, { by: 'cost', stepCost: 1e6 });
    expect(lo.integrator?.volumes?.majorant).toBe('brick');
    expect((lo.volumeGrid as { majorant?: { values: Float32Array } }).majorant?.values).toEqual(brickMajorants(g.resolution, g.density).values);
    expect(hi.integrator?.volumes?.majorant).toBe('global');
    expect((hi.volumeGrid as { majorant?: unknown }).majorant).toBeUndefined();
  });
  it('a caller majorant is used for rho and kept', () => {
    const g = grid(64, 0.2, 40);
    const own = brickMajorants(g.resolution, g.density);
    const r = ptResolveMajorantAuto({ integrator: { volumes: { media: [g.m], majorant: 'auto', majorantAuto: { by: 'cost', stepCost: 0.01 } } }, volumeGrid: { resolution: g.resolution, density: g.density, majorant: own } } as never as Parameters<typeof ptResolveMajorantAuto>[0]);
    expect((r.volumeGrid as { majorant?: unknown }).majorant).toBe(own);
  });
});
