import { describe, expect, it } from 'vitest';
import { F16_ROUND_WGSL, roundF16Rne } from './f16-round.ts';

const f = new Float32Array(1);
const u = new Uint32Array(f.buffer);
const bitsToF32 = (b: number): number => { u[0] = b >>> 0; return f[0] as number; };
const f32ToBits = (x: number): number => { f[0] = x; return u[0] as number; };

/** f16 bits -> value (exact). */
function halfValue(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0x1f) return m ? NaN : s * Infinity;
  if (e === 0) return s * m * 2 ** -24;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** Reference: round-to-nearest-even of an f32 to binary16 by search in the table of all positive finite f16 values (overflow -> inf, IEEE). */
const HALVES = Array.from({ length: 0x7c00 }, (_, h) => halfValue(h));
function ref(x: number): number {
  if (Number.isNaN(x) || !Number.isFinite(x)) return x;
  const a = Math.abs(x);
  if (a >= 65520) return x < 0 ? -Infinity : Infinity;
  let lo = 0;
  let hi = HALVES.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if ((HALVES[mid] as number) <= a) lo = mid; else hi = mid; }
  const vlo = HALVES[lo] as number;
  const vhi = HALVES[hi] as number;
  const r = a === vlo ? vlo : a - vlo < vhi - a ? vlo : a - vlo > vhi - a ? vhi : (lo & 1) === 0 ? vlo : vhi;
  return x < 0 || Object.is(x, -0) ? -r : r;
}

const same = (a: number, b: number) => (Number.isNaN(a) && Number.isNaN(b)) || Object.is(a, b);

describe('f16Round twin (integer rounding of the f32 bits, ties to even)', () => {
  it('agrees with the slow reference on a few hand-picked values', () => {
    for (const x of [1, 1.0004, 0.1, 3.14159, 1e-5, 6e-8, 65504, 65519]) expect(roundF16Rne(x)).toBe(ref(Math.fround(x)));
  });

  it('ties go to the even mantissa, in normals and subnormals', () => {
    expect(roundF16Rne(1 + 2 ** -11)).toBe(1);
    expect(roundF16Rne(1 + 3 * 2 ** -11)).toBe(1 + 2 ** -9);
    expect(roundF16Rne(-(1 + 3 * 2 ** -11))).toBe(-(1 + 2 ** -9));
    expect(roundF16Rne(0.5 * 2 ** -24)).toBe(0); // tie between 0 and the smallest subnormal
    expect(roundF16Rne(1.5 * 2 ** -24)).toBe(2 * 2 ** -24);
    expect(roundF16Rne(2.5 * 2 ** -24)).toBe(2 * 2 ** -24);
    expect(roundF16Rne(1023.5 * 2 ** -24)).toBe(1024 * 2 ** -24); // last subnormal tie rounds up into the first normal 2^-14
    expect(Object.is(roundF16Rne(-0.25 * 2 ** -24), -0)).toBe(true);
  });

  it('overflow, inf and NaN', () => {
    expect(roundF16Rne(65504)).toBe(65504);
    expect(roundF16Rne(Math.fround(65519.99))).toBe(65504);
    expect(roundF16Rne(65520)).toBe(Infinity); // the tie between 65504 and 65536 goes to the even one, past the range
    expect(roundF16Rne(-1e9)).toBe(-Infinity);
    expect(roundF16Rne(Infinity)).toBe(Infinity);
    expect(roundF16Rne(-Infinity)).toBe(-Infinity);
    expect(Number.isNaN(roundF16Rne(NaN))).toBe(true);
    expect(roundF16Rne(bitsToF32(0x00000001))).toBe(0); // f32 subnormal
    expect(Object.is(roundF16Rne(-0), -0)).toBe(true);
  });

  it('exhaustive at every f16 grid point and its neighbours (each f16 value, the midpoints, and +-1 f32 ulp around them)', () => {
    let checked = 0;
    for (let h = 0; h < 0x7c00; h++) {
      const v = HALVES[h] as number;
      const next = h + 1 < 0x7c00 ? (HALVES[h + 1] as number) : 65536;
      const mid = Math.fround((v + next) / 2); // exact in f32 (11 significant bits + 1)
      const mb = f32ToBits(mid);
      const vb = f32ToBits(v);
      for (const b of [vb, vb + 1, mb - 1, mb, mb + 1]) {
        for (const sgn of [0, 0x80000000]) {
          const x = bitsToF32((b | sgn) >>> 0);
          const got = roundF16Rne(x);
          if (!same(got, ref(x))) throw new Error(`x=${x} (bits ${((b | sgn) >>> 0).toString(16)}): got ${got}, want ${ref(x)}`);
          checked++;
        }
      }
    }
    expect(checked).toBe(0x7c00 * 10);
  });

  it('agrees on a strided sweep of all f32 bit patterns', () => {
    for (let b = 0; b < 0x100000000; b += 4093) {
      const x = bitsToF32(b);
      const got = roundF16Rne(x);
      if (!same(got, ref(x))) throw new Error(`bits ${b.toString(16)}: got ${got}, want ${ref(x)}`);
    }
  });

  it('the WGSL text declares both functions and uses no pack builtin', () => {
    expect(F16_ROUND_WGSL).toMatch(/fn f16Round\(x: f32\) -> f32/);
    expect(F16_ROUND_WGSL).toMatch(/fn f16Round4\(v: vec4f\) -> vec4f/);
    expect(F16_ROUND_WGSL).not.toMatch(/pack2x16float/);
  });
});
