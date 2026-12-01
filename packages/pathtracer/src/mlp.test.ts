import { describe, expect, it } from 'vitest';
import * as mlp from './mlp.ts';

// The `@pmndrs/pathtracer/mlp` entry (gi's needs, issues #65 / #75). Built output is checked from a packed tarball by hand (CLAUDE.md, Publishing).
describe('@pmndrs/pathtracer/mlp', () => {
  it('exports the engine, the shapes and the WGSL generators gi uses', () => {
    expect(typeof mlp.MlpEngine.create).toBe('function');
    expect(mlp.weightCount(mlp.DEFAULT_SHAPE)).toBeGreaterThan(0);
    expect(Object.keys(mlp.MLP_SHAPES)).toEqual(['default', 'compact']);
    expect(mlp.nrcEncodingWgsl()).toContain('fn nnEncodeNrc');
  });

  it('refuses f16 on a device without shader-f16', async () => {
    const device = { features: new Set<string>() } as unknown as GPUDevice;
    await expect(mlp.MlpEngine.create(device, { precision: 'f16', capacity: 64, trainHooks: '', inferHooks: '' })).rejects.toThrow('shader-f16');
  });
});
