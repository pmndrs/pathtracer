import { traceModuleWgsl } from '@pmndrs/bvh';
import { describe, expect, it } from 'vitest';
import { buildCaps } from '../caps/index.ts';
import { rtBatchEntries, rtBatchKernelWgsl, resolveBatchOptions, rtModuleWgsl, stripWgslComments } from './modules.ts';
import { RT_TRIP_LOG_BYTES, RT_TRIP_LOG_WORD, rtDecodeTripLog, rtTripLogInitial, rtWalkTripLogWgsl, rtWalkTripWgsl } from './walk-trip.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const LITERAL_FOR = /^for \(var (\w+) = \d+u?; \1 < (?:0x[0-9a-f]+|\d+)u?; \1\+\+\)$/;

describe('walk trip counter (P1.13)', () => {
  for (const nodeFormat of ['f32', 'quantized', 'bvh4', 'cwbvh8'] as const) {
    it(`${nodeFormat}: only the step loop changes, and it keeps the literal-bound shape`, () => {
      const walk = traceModuleWgsl({ traceSlot: { group: 0, firstBinding: 0 }, nodeFormat });
      const tripped = rtWalkTripWgsl(walk, 4096);
      const before = stripWgslComments(walk).match(/\bfor \([^)]*\)/g)!;
      const after = stripWgslComments(tripped).match(/\bfor \([^)]*\)/g)!;
      expect(after.length).toBe(before.length);
      const changed = after.filter((f, i) => f !== before[i]);
      expect(changed.length).toBeGreaterThan(0);
      for (const f of changed) expect(f).toBe('for (var bvhStep = 0u; bvhStep < 4096u; bvhStep++)');
      for (const f of after) expect(LITERAL_FOR.test(f) || f === 'for (var i = 0u; i < count; i += 1u)', f).toBe(true);
      expect(tripped).not.toMatch(/bvhStep < 0xffffffffu/);
      expect(tripped).toContain('var<private> rtWalkTrips: u32 = 0u;');
      // The trip is counted on the last permitted step, once per loop head.
      expect(tripped.split('if (bvhStep == 4095u) { rtWalkTrips += 1u; }').length - 1).toBe(changed.length);
    });
  }

  it('throws when the walk has no step loop (a bvh change must not drop the guard silently)', () => {
    expect(() => rtWalkTripWgsl('fn f() { loop { break; } }', 100)).toThrow(/no `bvhStep` loop/);
  });

  it('rejects budgets that are not integers in range', () => {
    const walk = traceModuleWgsl({ traceSlot: { group: 0, firstBinding: 0 } });
    for (const bad of [0, 1, 1.5, -3, 2 ** 32]) expect(() => rtWalkTripWgsl(walk, bad)).toThrow(RangeError);
  });

  it('the module without the option is the module as before; with it, the walk is guarded', () => {
    const plain = rtModuleWgsl(caps, {});
    expect(rtModuleWgsl(caps, { walkTripBudget: null })).toBe(plain);
    expect(plain).not.toContain('rtWalkTrips');
    const guarded = rtModuleWgsl(caps, { walkTripBudget: 1000 });
    expect(guarded).toContain('rtWalkTrips');
    expect(guarded).toContain('bvhStep < 1000u');
  });

  it('the batch kernel binds the log at group 1 binding 7 and flushes once per ray, only with the option', () => {
    const plain = rtBatchKernelWgsl(caps, { mode: 'closest' });
    expect(plain).not.toContain('rtTripLog');
    for (const mode of ['closest', 'visible'] as const) {
      const code = rtBatchKernelWgsl(caps, { mode, walkTripBudget: 2048 });
      expect(code).toMatch(/@group\(1\) @binding\(7\) var<storage, read_write> rtTripLog: array<atomic<u32>, 4>;/);
      expect(code.match(/rtWalkTripFlush\(rayIndex\);/g)?.length).toBe(1);
      const entries = rtBatchEntries(resolveBatchOptions({ mode, walkTripBudget: 2048 }));
      expect(entries.map((e) => e.binding)).toEqual([0, 2, 3, 7]);
      expect(rtBatchEntries(resolveBatchOptions({ mode })).map((e) => e.binding)).toEqual([0, 2, 3]);
    }
  });

  it('the log helper declares the binding and the log decodes', () => {
    expect(rtWalkTripLogWgsl({ group: 2, binding: 5 })).toContain('@group(2) @binding(5) var<storage, read_write> rtTripLog');
    expect(rtTripLogInitial().byteLength).toBe(RT_TRIP_LOG_BYTES);
    expect(rtDecodeTripLog(rtTripLogInitial())).toEqual({ trips: 0, invocations: 0, firstId: null });
    const words = rtTripLogInitial();
    words[RT_TRIP_LOG_WORD.trips] = 7;
    words[RT_TRIP_LOG_WORD.invocations] = 3;
    words[RT_TRIP_LOG_WORD.firstId] = 12;
    expect(rtDecodeTripLog(words)).toEqual({ trips: 7, invocations: 3, firstId: 12 });
  });
});
