// P1.13a: the walk trip budget at the kernel-text level. Off (the default) leaves every kernel alone (the size-snapshot check covers all variants); on, each kernel with a walk gets the
// budgeted step loop, the flush of its invocation's trips and the log binding, and the pieces that decode and merge the log are exact.
import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptMegakernelBuild } from './megakernel.ts';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';
import { PT_TRIP_BINDING, ptDecodeTripLog, ptMergeTripLogs, ptStorageBufferCount, ptCheckStorageBuffers } from './trip-log.ts';
import { ptRestirBuild } from '../restir/restir.ts';
import { PT_RESTIR_TRIP_BINDING } from '../restir/restir-wgsl.ts';
import { PTWF_TRIP_WORD } from '../wavefront/layout.ts';
import { ptWavefrontBuild } from '../wavefront/wavefront.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true, tangents: false };
const BUDGET = 777;
const opts = (integrator: object = {}) => ({ format: {}, layout, integrator, shortenNames: false });
const trip = { walkTripBudget: BUDGET };

describe('walkTripBudget (P1.13a)', () => {
  it('resolves to null by default, checks the number, keeps the others', () => {
    expect(resolveIntegratorOptions().walkTripBudget).toBeNull();
    expect(resolveIntegratorOptions({ walkTripBudget: BUDGET }).walkTripBudget).toBe(BUDGET);
    expect(() => resolveIntegratorOptions({ walkTripBudget: 1 })).toThrow(RangeError);
  });

  it('megakernel: off is the old text; on adds the budgeted loop, the log at binding 23 and one flush at the end of ptMain', () => {
    const off = ptMegakernelBuild(caps, opts()).code;
    expect(off).not.toContain('rtWalkTrips');
    expect(off).not.toContain('ptTripLog');
    const on = ptMegakernelBuild(caps, opts(trip)).code;
    expect(on).toContain(`bvhStep < ${BUDGET}u`);
    expect(on).not.toContain('bvhStep < 0xffffffffu');
    expect(on).toContain(`@binding(${PT_TRIP_BINDING})`);
    expect(on).toContain('ptTripFlush(index)');
    expect(on.match(/atomicMax\(&ptTripLog\[2\]/g)).toHaveLength(1);
  });

  it('wavefront: intersect and shadow flush into the counter array tail; the other kernels are untouched', () => {
    const off = ptWavefrontBuild(caps, opts());
    const on = ptWavefrontBuild(caps, opts(trip));
    for (const k of ['intersect', 'shadow'] as const) {
      expect(off[k].code).not.toContain('rtWalkTrips');
      expect(on[k].code).toContain(`bvhStep < ${BUDGET}u`);
      expect(on[k].code).toContain(`atomicAdd(&ptwfCount[${PTWF_TRIP_WORD}],`);
      expect(on[k].code).toContain('ptTripFlush(ptwfSlot(wid,li))');
    }
    for (const k of ['camera', 'shade', 'args'] as const) expect(on[k].code).toBe(off[k].code);
  });

  it('wavefront with a V-buffer primary: the wrapper finds that intersect variant too', () => {
    const on = ptWavefrontBuild(caps, opts({ primary: 'vbuffer', ...trip }));
    expect(on.intersect.code).toContain('ptTripFlush(ptwfSlot(wid,li))');
  });

  it('restir passes: every entry runs its body and flushes the pixel; the log is binding 5', () => {
    const base = { format: {}, layout, integrator: { restir: {}, ...trip }, shortenNames: false };
    const on = ptRestirBuild(caps, base).code;
    for (const name of ['ptRestirGbuf', 'ptRestirInit', 'ptRestirTemporal', 'ptRestirSpatial']) expect(on).toContain(`${name}Body(id)`);
    expect(on).toContain(`@binding(${PT_RESTIR_TRIP_BINDING})`);
    expect(on).toContain(`bvhStep < ${BUDGET}u`);
    const off = ptRestirBuild(caps, { ...base, integrator: { restir: {} } }).code;
    expect(off).not.toContain('Body(id)');
  });

  it('decodes the zero-initialised log (id kept inverted) and merges two logs', () => {
    expect(ptDecodeTripLog([0, 0, 0, 0])).toEqual({ trips: 0, invocations: 0, firstId: null });
    expect(ptDecodeTripLog([5, 3, 0xffffffff - 12, 0])).toEqual({ trips: 5, invocations: 3, firstId: 12 });
    expect(ptDecodeTripLog([0, 0, 0, 0, 7, 2, 0xffffffff, 0], 4)).toEqual({ trips: 7, invocations: 2, firstId: 0 });
    expect(ptMergeTripLogs({ trips: 1, invocations: 1, firstId: 9 }, { trips: 2, invocations: 1, firstId: 4 })).toEqual({ trips: 3, invocations: 2, firstId: 4 });
    expect(ptMergeTripLogs({ trips: 1, invocations: 1, firstId: null }, null)).toEqual({ trips: 1, invocations: 1, firstId: null });
  });

  it('refuses a kernel past 10 storage buffers', () => {
    const e = (type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding: 0, visibility: 4, buffer: { type } });
    expect(ptStorageBufferCount([[e('uniform'), e('storage')], [e('read-only-storage')]])).toBe(2);
    const eleven = [Array.from({ length: 11 }, () => e('storage'))];
    expect(() => ptCheckStorageBuffers('k', eleven, 'cut one')).toThrow(/11 storage buffers.*cut one/);
    expect(ptCheckStorageBuffers('k', [eleven[0]!.slice(0, 10)], 'x')).toBe(10);
  });
});
