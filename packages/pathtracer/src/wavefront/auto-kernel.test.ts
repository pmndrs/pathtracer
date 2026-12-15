import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptMegakernelWgsl } from '../integrator/megakernel.ts';
import { ptApplyMode } from '../integrator/modes.ts';
import type { PtVolumeOptions } from '../volume/volume.ts';
import { PTWF_AUTO_KERNEL_LIMIT } from './auto-policy.ts';
import { ptwfAutoPolicyForKernel } from './auto-kernel.ts';

// P5.v12: the media rule reads the SIZE of the kernel the caller would build; `ptwfAutoPolicyForKernel` computes it from the options.
const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const med = { sigmaT: [1, 1, 1] as [number, number, number], albedo: [0.9, 0.9, 0.9] as [number, number, number], g: 0.3 };
const homog: PtVolumeOptions = { media: [med], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
const film = { width: 512, height: 512, maxDepth: 8, subgroups: true };

describe('ptwfAutoPolicyForKernel (P5.v12)', () => {
  it('reports the megakernel size of the options with the mode and media defaults applied', () => {
    const options = { format: {}, layout, integrator: { volumes: homog } };
    const pick = ptwfAutoPolicyForKernel(caps, options as never, film);
    expect(pick.kernelBytes).toBe(ptMegakernelWgsl(caps, ptApplyMode(options as never)).length);
  });

  it('a media kernel under the limit stays on the megakernel; the same film without media does not', () => {
    // D38's forced NEE + equiangular are in the default homogeneous kernel (50,052 B with the bvh4 walk): switch them off for a kernel under the limit
    const options = { format: {}, layout, integrator: { volumes: { ...homog, forcedNee: false } } };
    const pick = ptwfAutoPolicyForKernel(caps, options as never, film);
    expect(pick.kernelBytes).toBeLessThanOrEqual(PTWF_AUTO_KERNEL_LIMIT);
    expect(pick.scheduler).toBe('megakernel');
    expect(ptwfAutoPolicyForKernel(caps, { format: {}, layout, integrator: {} } as never, film).scheduler).toBe('wavefront'); // 2^18 pixels, deep paths: the film rule
  });

  it('a media kernel over the limit goes to the wavefront with inline refill (plain for a frame)', () => {
    // the default homogeneous kernel (forced NEE + equiangular, D38) is 50,052 B with the bvh4 walk, just over; a grid kernel with outputs is far over. Either way the answer follows the size.
    const grid = { resolution: [32, 32, 32] as const, worldToIndex: [32, 0, 0, 0, 0, 32, 0, 0, 0, 0, 32, 0], densityMax: 1 };
    for (const volumes of [homog, { ...homog, media: [{ ...med, grid }], majorant: 'brick', outputs: true }]) {
      const pick = ptwfAutoPolicyForKernel(caps, { format: {}, layout, integrator: { volumes } } as never, film);
      if (pick.kernelBytes > PTWF_AUTO_KERNEL_LIMIT) expect(pick).toMatchObject({ scheduler: 'wavefront', refill: 'inline', layers: 1 });
      else expect(pick.scheduler).toBe('megakernel');
    }
    const over = ptwfAutoPolicyForKernel(caps, { format: {}, layout, integrator: { volumes: homog } } as never, film);
    expect(over.kernelBytes).toBeGreaterThan(PTWF_AUTO_KERNEL_LIMIT); // pins the D42 / D38 fact the PR reports: the plain homogeneous kernel is over the class
    expect(over).toMatchObject({ scheduler: 'wavefront', refill: 'inline' });
  });
});
