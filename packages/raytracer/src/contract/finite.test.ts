import { describe, expect, it } from 'vitest';
import { rtFiniteOrZeroF32, rtFiniteWgsl, rtIsFiniteBits, rtIsFiniteF32 } from './finite.ts';

describe('rtIsFinite twins', () => {
  it('classifies the special values by exponent bits', () => {
    for (const bits of [0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7fffffff, 0x7f800000, 0xff800000]) expect(rtIsFiniteBits(bits)).toBe(false);
    for (const bits of [0, 0x80000000, 1, 0x007fffff, 0x80000001, 0x00800000, 0x3f800000, 0x7f7fffff, 0xff7fffff]) expect(rtIsFiniteBits(bits)).toBe(true);
  });
  it('matches JS number classification after rounding to f32', () => {
    for (const x of [0, -0, 1, -2.5, 1e-45, 3.4e38, NaN, Infinity, -Infinity, 1e39, -1e39]) expect(rtIsFiniteF32(x)).toBe(Number.isFinite(Math.fround(x)));
    expect(rtFiniteOrZeroF32(NaN)).toBe(0);
    expect(rtFiniteOrZeroF32(-Infinity)).toBe(0);
    expect(rtFiniteOrZeroF32(1.5)).toBe(1.5);
  });
  it('emits the helper set without comments or float NaN tests', () => {
    const text = rtFiniteWgsl();
    for (const name of ['rtIsFinite', 'rtIsFinite3', 'rtFiniteOrZero', 'rtFiniteOrZero3']) expect(text).toContain(`fn ${name}(`);
    expect(text).not.toContain('//');
    expect(text).not.toContain('x != x');
  });
});
