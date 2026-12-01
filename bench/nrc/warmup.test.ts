import { describe, expect, it } from 'vitest';
import { NRC_NO_STOP, nrcWarmFrame, type NrcWarmupSettings } from './warmup.ts';

const base: NrcWarmupSettings = { warmupMode: 'gate', warmupFrames: 8, rampStartFrames: 0, rampDepthStart: 3, queryDepth: 1, trainDepth: 4, localFrames: 40 };

describe('NRC warm-up schedule', () => {
  it("'gate' shows no cache until the window is over, then queries at queryDepth", () => {
    expect(nrcWarmFrame(base, 0).stopDepth).toBe(NRC_NO_STOP);
    expect(nrcWarmFrame(base, 7).stopDepth).toBe(NRC_NO_STOP);
    expect(nrcWarmFrame(base, 8).stopDepth).toBe(1);
    expect(nrcWarmFrame(base, 8).warming).toBe(false);
  });
  it("'gate' with no window (warmupFrames 0) is the plain cache from frame 0", () => {
    const f = nrcWarmFrame({ ...base, warmupFrames: 0 }, 0);
    expect(f.warming).toBe(false);
    expect(f.stopDepth).toBe(1);
  });
  it("'share' rises from 0 to full (1 << 24) over the window, delayed by rampStartFrames", () => {
    const s: NrcWarmupSettings = { ...base, warmupMode: 'share' };
    expect(nrcWarmFrame(s, 0).rampShare).toBe(0);
    expect(nrcWarmFrame(s, 4).rampShare).toBe(1 << 23);
    expect(nrcWarmFrame(s, 8).rampShare).toBe(1 << 24);
    expect(nrcWarmFrame(s, 0).stopDepth).toBe(1); // never the gate's "no query"
    const late = { ...s, rampStartFrames: 4 };
    expect(nrcWarmFrame(late, 4).rampShare).toBe(0);
    expect(nrcWarmFrame(late, 6).rampShare).toBe(1 << 23);
    expect(nrcWarmFrame(late, 100).rampShare).toBe(1 << 24);
  });
  it("'depth' moves the query vertex from rampDepthStart to queryDepth, clamped to the training depth", () => {
    const s: NrcWarmupSettings = { ...base, warmupMode: 'depth' };
    expect(nrcWarmFrame(s, 0).stopDepth).toBe(3);
    expect(nrcWarmFrame(s, 4).stopDepth).toBe(2);
    expect(nrcWarmFrame(s, 8).stopDepth).toBe(1);
    expect(nrcWarmFrame({ ...s, rampDepthStart: 9 }, 0).stopDepth).toBe(4);
    expect(nrcWarmFrame({ ...s, rampDepthStart: 0 }, 0).stopDepth).toBe(1); // never shallower than queryDepth
  });
  it('only the active mode sets its word: the others stay neutral', () => {
    for (const mode of ['gate', 'depth', 'local'] as const) expect(nrcWarmFrame({ ...base, warmupMode: mode }, 2).rampShare).toBe(1 << 24);
    for (const mode of ['gate', 'share', 'depth'] as const) expect(nrcWarmFrame({ ...base, warmupMode: mode }, 2).localFrames).toBe(0);
    expect(nrcWarmFrame({ ...base, warmupMode: 'local' }, 2).localFrames).toBe(40);
    expect(nrcWarmFrame({ ...base, warmupMode: 'local' }, 2).stopDepth).toBe(1);
  });
});
