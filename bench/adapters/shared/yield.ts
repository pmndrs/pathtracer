/**
 * Event-loop yield for a long synchronous timed loop (P0.28, DIVERGES V550).
 *
 * A competitor adapter whose timed region is "call renderSample() N times back to back" (tgpt: minutes on Sponza) never
 * returns to the browser's event loop, so DevTools cannot answer `Runtime.evaluate` (the runner then waits blind, V17).
 * `maybeYield()` returns a promise that resolves on a MACROTASK (a MessageChannel message) once `intervalMs` of wall time
 * has passed since the last yield, and `null` before that, so a loop pays one timer read per call and one macrotask
 * round trip per interval:
 *
 *     const y = createYielder(50);
 *     for (...) { render(); const p = y.maybeYield(); if (p) await p; }
 *
 * It adds no GPU synchronisation and no readback: the queue keeps executing while the page is idle, and a submit already
 * issued is not waited for. Cost is the macrotask turnaround (tens of microseconds, plus whatever DevTools or other tasks
 * run in that turn), measured by `stats()`: `yieldMs` is the time spent awaiting, `maxBlockMs` the longest stretch the
 * page ran without returning to the event loop (what DevTools sees as unresponsive).
 *
 * MessageChannel, not `setTimeout(0)`: a nested timer is clamped to 4 ms and a hidden tab throttles it to 1 s; a message
 * is neither. `intervalMs <= 0` disables yielding (the old behaviour: one block for the whole loop).
 */
export interface YielderStats {
  /** Yield interval, ms (0 = off). */
  intervalMs: number;
  /** Number of yields taken. */
  yields: number;
  /** Total time spent awaiting the macrotask, ms. */
  yieldMs: number;
  /** Longest stretch without returning to the event loop, ms (the whole loop when the yielder is off). */
  maxBlockMs: number;
}

export interface Yielder {
  /** `null` while the interval has not elapsed (or the yielder is off); else a promise to await. */
  maybeYield(): Promise<void> | null;
  /** The caller awaited something else (a GPU wait): the page was responsive, so a new block starts now. */
  touch(): void;
  /** Closes the current block (call when the loop ends) and returns the statistics. */
  finish(): YielderStats;
}

/** Resolves on the next macrotask. */
export function macrotask(): Promise<void> {
  if (typeof MessageChannel === 'undefined') return new Promise((resolve) => setTimeout(resolve, 0));
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      channel.port1.close();
      resolve();
    };
    channel.port2.postMessage(0);
  });
}

export function createYielder(intervalMs: number, now: () => number = () => performance.now()): Yielder {
  let blockStart = now();
  let maxBlockMs = 0;
  let yields = 0;
  let yieldMs = 0;
  return {
    maybeYield() {
      if (!(intervalMs > 0)) return null;
      const t = now();
      if (t - blockStart < intervalMs) return null;
      maxBlockMs = Math.max(maxBlockMs, t - blockStart);
      return macrotask().then(() => {
        const back = now();
        yields++;
        yieldMs += back - t;
        blockStart = back;
      });
    },
    touch() {
      const t = now();
      maxBlockMs = Math.max(maxBlockMs, t - blockStart);
      blockStart = t;
    },
    finish() {
      maxBlockMs = Math.max(maxBlockMs, now() - blockStart);
      return { intervalMs: Math.max(0, intervalMs), yields, yieldMs, maxBlockMs };
    },
  };
}
