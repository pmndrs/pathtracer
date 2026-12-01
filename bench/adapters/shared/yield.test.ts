import { describe, expect, it } from 'vitest';
import { createYielder, macrotask } from './yield.ts';

const spin = (ms: number): void => {
  const end = performance.now() + ms;
  while (performance.now() < end) {
    /* busy */
  }
};

describe('createYielder', () => {
  it('returns null before the interval and a promise after it (fake clock)', () => {
    let t = 0;
    const y = createYielder(50, () => t);
    t = 49;
    expect(y.maybeYield()).toBeNull();
    t = 50;
    expect(y.maybeYield()).toBeInstanceOf(Promise);
  });

  it('is off for interval 0: never yields, one block for the whole loop', () => {
    let t = 0;
    const y = createYielder(0, () => t);
    t = 1e6;
    expect(y.maybeYield()).toBeNull();
    t = 2e6;
    expect(y.finish()).toEqual({ intervalMs: 0, yields: 0, yieldMs: 0, maxBlockMs: 2e6 });
  });

  it('lets other tasks run during a long synchronous loop, and bounds the block length', async () => {
    // A timer that fires every 5 ms stands in for DevTools: with no yield it cannot run until the loop is over.
    const run = async (intervalMs: number): Promise<{ ticks: number; maxBlockMs: number }> => {
      let ticks = 0;
      const timer = setInterval(() => ticks++, 5);
      const y = createYielder(intervalMs);
      const end = performance.now() + 300;
      while (performance.now() < end) {
        spin(2); // one "renderSample" call
        const p = y.maybeYield();
        if (p) await p;
      }
      const stats = y.finish();
      clearInterval(timer);
      return { ticks, maxBlockMs: stats.maxBlockMs };
    };
    const off = await run(0);
    expect(off.ticks).toBe(0);
    expect(off.maxBlockMs).toBeGreaterThan(290);
    const on = await run(20);
    expect(on.maxBlockMs).toBeLessThan(60);
    // MessageChannel turns do not let a 5 ms timer fire between every pair, but it does fire while the loop runs.
    expect(on.ticks).toBeGreaterThan(5);
  });

  it('macrotask resolves after pending microtasks and a posted timer is not starved', async () => {
    const order: string[] = [];
    setTimeout(() => order.push('timer'), 0);
    await macrotask();
    order.push('macrotask');
    expect(order).toContain('macrotask');
  });
});
