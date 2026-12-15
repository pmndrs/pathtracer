import { describe, expect, it } from 'vitest';
import { DynamicResolutionController } from './dynamic-resolution.ts';

const base = { maxWidth: 960, maxHeight: 540, targetMs: 16, window: 4, settle: 2 };
/** Feeds `n` frames of a cost model `ms(pixels)`, applies every size the controller returns, and returns the sizes visited. */
function run(c: DynamicResolutionController, ms: (pixels: number) => number, n: number): number[] {
  let size = c.sizeOf(c.scale);
  const widths = [size.width];
  for (let i = 0; i < n; i++) {
    const choice = c.update(ms(size.width * size.height));
    if (choice) {
      size = choice;
      widths.push(size.width);
    }
  }
  return widths;
}

describe('DynamicResolutionController', () => {
  it('stays put inside the dead band', () => {
    const c = new DynamicResolutionController(base);
    expect(run(c, () => 16.5, 200)).toEqual([960]);
  });
  it('drops until the time fits, then holds (no oscillation)', () => {
    const c = new DynamicResolutionController(base);
    // 40 ms at full size, linear in pixels
    const widths = run(c, (p) => (40 * p) / (960 * 540), 400);
    const last = widths[widths.length - 1] as number;
    expect(widths.length).toBeGreaterThan(1);
    expect((40 * last * last * (540 / 960)) / (960 * 540)).toBeLessThanOrEqual(16 * 1.15 + 1e-9);
    // monotone down: no size is visited twice
    expect(new Set(widths).size).toBe(widths.length);
    expect(widths).toEqual([...widths].sort((a, b) => b - a));
  });
  it('rises again when the load falls, and never past the maximum', () => {
    const c = new DynamicResolutionController(base);
    run(c, (p) => (40 * p) / (960 * 540), 300);
    expect(c.scale).toBeLessThan(1);
    const widths = run(c, (p) => (6 * p) / (960 * 540), 400);
    expect(widths[widths.length - 1]).toBe(960);
    expect(Math.max(...widths)).toBeLessThanOrEqual(960);
  });
  it('does not go below minScale and keeps multiples of the quantum', () => {
    const c = new DynamicResolutionController({ ...base, minScale: 0.5 });
    const widths = run(c, () => 100, 600);
    expect(widths[widths.length - 1]).toBe(480);
    for (const w of widths) expect(w % 8).toBe(0);
    expect(c.sizeOf(0.5).height).toBe(272);
  });
  it('one slow frame does not move it (median)', () => {
    const c = new DynamicResolutionController({ ...base, window: 5 });
    let i = 0;
    const widths = run(c, () => (i++ % 5 === 0 ? 200 : 15), 100);
    expect(widths).toEqual([960]);
  });
  it('predicts before rising: a rise that would overshoot is not taken', () => {
    const c = new DynamicResolutionController({ ...base, startScale: 0.5 });
    // 13 ms at half size would be 13 * (0.625/0.5)^2 = 20 ms at the next step: stay
    expect(run(c, (p) => (13 * p) / (480 * 272), 200)).toEqual([480]);
  });
  it('rejects bad options', () => {
    expect(() => new DynamicResolutionController({ ...base, targetMs: 0 })).toThrow();
  });
});
