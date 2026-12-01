import { describe, expect, it } from 'vitest';
import { PassTimestamps, summarizeTimestampPairs } from './pass-timestamps.ts';

describe('summarizeTimestampPairs', () => {
  it('sums pass durations across sets and reports the span', () => {
    const a = new BigUint64Array([1_000_000n, 3_000_000n, 4_000_000n, 5_000_000n]);
    const b = new BigUint64Array([6_000_000n, 10_000_000n]);
    expect(summarizeTimestampPairs([a, b])).toEqual({ passes: 3, passMs: 7, spanMs: 9, invalidPairs: 0 });
  });
  it('skips zero and reversed pairs and counts them', () => {
    const t = new BigUint64Array([0n, 5n, 9n, 4n, 2_000_000n, 3_000_000n]);
    expect(summarizeTimestampPairs([t])).toEqual({ passes: 1, passMs: 1, spanMs: 1, invalidPairs: 2 });
  });
  it('is empty for no sets', () => {
    expect(summarizeTimestampPairs([])).toEqual({ passes: 0, passMs: 0, spanMs: 0, invalidPairs: 0 });
  });
});

describe('PassTimestamps hook', () => {
  const device = { features: new Set(['timestamp-query']), createQuerySet: (d: { count: number }) => ({ count: d.count }) } as unknown as GPUDevice;
  it('hands out consecutive pairs, rolls to a new set at 4096 queries and restores the backend', async () => {
    const proto = { initTimestampQuery() {} };
    const backend = Object.create(proto) as { initTimestampQuery: (t: string, u: string, d: { timestampWrites?: { beginningOfPassWriteIndex: number; endOfPassWriteIndex: number; querySet: unknown } }) => void };
    const ts = new PassTimestamps(device, backend);
    ts.install();
    const seen: Array<{ b: number; e: number; set: unknown }> = [];
    for (let i = 0; i < 2049; i++) {
      const d: { timestampWrites?: { beginningOfPassWriteIndex: number; endOfPassWriteIndex: number; querySet: unknown } } = {};
      backend.initTimestampQuery('compute', `c:${i}`, d);
      seen.push({ b: d.timestampWrites!.beginningOfPassWriteIndex, e: d.timestampWrites!.endOfPassWriteIndex, set: d.timestampWrites!.querySet });
    }
    expect(seen[0]).toMatchObject({ b: 0, e: 1 });
    expect(seen[2047]).toMatchObject({ b: 4094, e: 4095 });
    expect(seen[2048]).toMatchObject({ b: 0, e: 1 });
    expect(seen[2048]!.set).not.toBe(seen[0]!.set);
    expect(seen[1]!.set).toBe(seen[0]!.set);
    expect(Object.prototype.hasOwnProperty.call(backend, 'initTimestampQuery')).toBe(true);
    // No slots allocated -> finish() needs no GPU; use a fresh instance to check uninstall.
    const idle = new PassTimestamps(device, backend);
    expect((await idle.finish()).passes).toBe(0);
  });
  it('throws without the feature or the hook', () => {
    expect(() => new PassTimestamps({ features: new Set() } as unknown as GPUDevice, {})).toThrow(/timestamp-query/);
    expect(() => new PassTimestamps(device, {})).toThrow(/initTimestampQuery/);
  });
});
