import { describe, expect, it } from 'vitest';
import { PTWF_STAGE_MAX_QUERIES, accumulateStageTimes } from './stage-timing.ts';

describe('wavefront stage timing (P3.8)', () => {
  it('sums end - begin per kind, in milliseconds, and counts the passes', () => {
    // pass 0 intersect 1.5 ms, pass 1 shade 0.25 ms, pass 2 intersect 0.5 ms
    const stamps = [1000n, 1_501_000n, 2_000_000n, 2_250_000n, 3_000_000n, 3_500_000n];
    const kinds = accumulateStageTimes(stamps, ['intersect', 'shade', 'intersect']);
    expect(kinds.intersect).toEqual({ ms: 2, passes: 2 });
    expect(kinds.shade).toEqual({ ms: 0.25, passes: 1 });
  });

  it('a pair that did not tick (or wrapped) adds nothing but still counts as a pass; totals accumulate across calls', () => {
    const into = accumulateStageTimes([5n, 5n, 9n, 3n], ['args', 'args']);
    expect(into.args).toEqual({ ms: 0, passes: 2 });
    accumulateStageTimes([0n, 1_000_000n], ['args'], into);
    expect(into.args).toEqual({ ms: 1, passes: 3 });
  });

  it('the query set holds 2048 passes (4096 queries, the WebGPU limit)', () => {
    expect(PTWF_STAGE_MAX_QUERIES).toBe(4096);
  });
});
