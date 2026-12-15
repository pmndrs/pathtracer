import { describe, expect, it } from 'vitest';
import { newRestState, REST_TEMPORAL_DEFAULTS, restAtrous, restCap, restFrame, restTemporal, roundF16, type RestFrame } from './rest-temporal-math.ts';

const W = 16;
const H = 12;
/** historyStore 2: the twin's f64 arithmetic is exact (the cases below check the arithmetic, not the 16-bit storage; that is the last describe). */
const O = { ...REST_TEMPORAL_DEFAULTS, historyStore: 2 };

/** A flat wall facing the camera at depth 4 (viewZ -4), zero motion, camera-only flag. */
function wall(fill: (i: number, c: number) => number, depth = 4): RestFrame {
  const n = W * H;
  const cur = new Float32Array(n * 4);
  const motion = new Float32Array(n * 4);
  const normal = new Float32Array(n * 4);
  const viewZ = new Float32Array(n).fill(-depth);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) cur[i * 4 + c] = fill(i, c);
    cur[i * 4 + 3] = 1;
    motion.set([0, 0, 2, depth], i * 4);
    normal.set([0, 0, 1, 0], i * 4);
  }
  return { w: W, h: H, cur, motion, viewZ, normal, p00: 1.2, p11: 1.7, viewRows: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], reset: false };
}

describe('restTemporal', () => {
  it('a static pixel converges to the mean of its inputs with the history cap as the floor', () => {
    const st = newRestState(W, H);
    let sum = 0;
    let last = 0;
    const cap = restCap(O.alpha);
    for (let f = 1; f <= 60; f++) {
      const v = f % 2 ? 1 : 3;
      const fr = wall(() => v);
      fr.reset = f === 1;
      const out = restFrame(st, fr, O, 0);
      sum += v;
      last = out[0] as number;
      if (f <= cap) expect(last).toBeCloseTo(sum / f, 5); // 1 / n blend = the running mean until the cap
    }
    expect(last).toBeGreaterThan(1.5);
    expect(last).toBeLessThan(2.5);
    expect(st.hist[3]).toBe(cap);
  });

  it('a depth step in the history is a disocclusion: the history restarts', () => {
    const st = newRestState(W, H);
    restFrame(st, { ...wall(() => 5), reset: true }, O, 0);
    restFrame(st, wall(() => 5), O, 0);
    // the surface jumps from depth 4 to depth 8 at x >= 8 (its previous depth, motion.w, stays 4: the history there belongs to another surface)
    const fr = wall(() => 1);
    for (let y = 0; y < H; y++) for (let x = 8; x < W; x++) fr.viewZ[y * W + x] = -8;
    const h = restTemporal(st, fr, O);
    expect(h[(3 * W + 2) * 4 + 3]).toBe(3); // kept: n = 2 + 1
    expect(h[(3 * W + 12) * 4 + 3]).toBe(3); // the same depth in this frame's motion.w: the test is previous depth vs expected, so it is kept
    const moved = wall(() => 1);
    for (let y = 0; y < H; y++) for (let x = 8; x < W; x++) moved.motion[(y * W + x) * 4 + 3] = 8; // expected previous depth 8, history says 4
    const h2 = restTemporal(st, moved, O);
    expect(h2[(3 * W + 12) * 4 + 3]).toBe(1);
    expect(h2[(3 * W + 12) * 4]).toBe(1); // current value
    expect(h2[(3 * W + 2) * 4 + 3]).toBe(3);
  });

  it('a normal flip rejects the history', () => {
    const st = newRestState(W, H);
    restFrame(st, { ...wall(() => 5), reset: true }, O, 0);
    const fr = wall(() => 1);
    for (let i = 0; i < W * H; i++) fr.normal.set([1, 0, 0, 0], i * 4);
    expect(restTemporal(st, fr, O)[3]).toBe(1);
  });

  it('a half-pixel shift blends two taps (bilinear), renormalised over the kept ones', () => {
    const st = newRestState(W, H);
    restFrame(st, { ...wall((i) => (i % W) * 2), reset: true }, O, 0);
    const fr = wall(() => 0);
    // current pixel (x, y) looks at previous x + 0.5: motion.x = -(0.5 / W * 2) in NDC (pn = ndc - mo)
    for (let i = 0; i < W * H; i++) fr.motion[i * 4] = -(0.5 / W) * 2;
    const h = restTemporal(st, fr, { ...O, alpha: 0.5 }, );
    // history there = mean of x and x + 1 = 2x + 1; n = 2, blend 1/2 with a current 0
    const x = 5;
    expect(h[(4 * W + x) * 4]).toBeCloseTo((2 * x + 1) / 2, 5);
  });
});

describe('restAtrous', () => {
  it('leaves a constant image alone and has no luminance term', () => {
    const fr = wall(() => 0.7);
    const out = restAtrous(fr.cur, fr, O, 2);
    for (let i = 0; i < W * H; i++) expect(out[i * 4]).toBeCloseTo(0.7, 3);
    // a bright and a dark half on one flat wall: the blur crosses the edge (no luminance stopping), unlike a geometry edge
    const edge = wall((i) => ((i % W) < 8 ? 0.1 : 10));
    const o2 = restAtrous(edge.cur, edge, O, 1);
    expect(o2[(5 * W + 7) * 4]).toBeGreaterThan(1);
    expect(o2[(5 * W + 8) * 4]).toBeLessThan(9);
  });

  it('stops at a depth step', () => {
    const fr = wall((i) => ((i % W) < 8 ? 0.1 : 10));
    for (let y = 0; y < H; y++) for (let x = 8; x < W; x++) fr.viewZ[y * W + x] = -8;
    const out = restAtrous(fr.cur, fr, O, 1);
    expect(out[(5 * W + 7) * 4]).toBeCloseTo(0.1, 3);
    expect(out[(5 * W + 8) * 4]).toBeCloseTo(10, 3);
  });

  it('preserves the mean on a flat wall up to the border (weights are normalised)', () => {
    const fr = wall((i) => ((i * 2654435761) >>> 0) / 4294967296);
    const out = restAtrous(fr.cur, fr, O, 1);
    let a = 0;
    let b = 0;
    for (let i = 0; i < W * H; i++) { a += fr.cur[i * 4] as number; b += out[i * 4] as number; }
    expect(Math.abs(a - b) / a).toBeLessThan(0.03);
  });
});

describe('16-bit history storage (V905)', () => {
  it('roundF16 matches the binary16 grid: nearest-even, toward zero, exact values untouched', () => {
    expect(roundF16(1 + 2 ** -11, 'rtne')).toBe(1); // a tie goes to the even mantissa
    expect(roundF16(1 + 3 * 2 ** -11, 'rtne')).toBe(1 + 2 ** -9);
    expect(roundF16(1 + 2 ** -10 - 2 ** -20, 'rtz')).toBe(1);
    expect(roundF16(-(1 + 2 ** -10 - 2 ** -20), 'rtz')).toBe(-1);
    expect(roundF16(0.3333, 'none')).toBe(0.3333);
    for (const v of [0.5, 1, 1.5, 1024, 2 ** -14, 65504]) expect(roundF16(v, 'rtz')).toBe(v);
  });

  /** A static pixel fed noisy input for 500 frames, mean over many pixels / seeds of the value after the history saturated, relative to the input mean. */
  function drift(historyStore: number): number {
    const o = { ...REST_TEMPORAL_DEFAULTS, historyStore };
    const st = newRestState(W, H);
    let s = 1;
    const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
    let inSum = 0;
    let histSum = 0;
    let count = 0;
    for (let f = 1; f <= 500; f++) {
      const fr = wall(() => roundF16(0.3 * (1 + 0.5 * (rnd() + rnd() + rnd() - 1.5) * 2), 'rtne'));
      fr.reset = f === 1;
      st.hist = restTemporal(st, fr, o);
      st.prevZ = new Float32Array(fr.viewZ);
      st.prevN = new Float32Array(fr.normal);
      st.valid = true;
      if (f > 100) {
        for (let i = 0; i < W * H; i++) { inSum += fr.cur[i * 4] as number; histSum += st.hist[i * 4] as number; count++; }
      }
    }
    return histSum / inSum - 1;
  }

  it('a history written by truncation (the Apple / Metal textureStore) sits about 1.5% below the mean; rounding to nearest does not', () => {
    expect(drift(0)).toBeLessThan(-0.008);
    expect(drift(0)).toBeGreaterThan(-0.025);
    expect(Math.abs(drift(1))).toBeLessThan(0.004);
    expect(Math.abs(drift(2))).toBeLessThan(0.004);
  });
});
