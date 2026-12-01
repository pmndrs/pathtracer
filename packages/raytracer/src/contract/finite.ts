/**
 * Non-finite (NaN / infinity) tests by exponent bits (P2.36). WGSL says nothing about NaN and infinity arithmetic, and Metal's default
 * fast-math compile mode is allowed to assume neither occurs, so a float test (`x != x`, `abs(x) > big`, `x - x != 0.0`) may be folded
 * away. An f32 is NaN or infinite exactly when its eight exponent bits are all ones; the test below reads those bits with `bitcast`,
 * which no float-arithmetic rule can remove. This is the one place the repository keeps such a test: new kernels that zero or count
 * non-finite values (the P2.16 policy) append `rtFiniteWgsl()` and call these functions.
 *
 *     fn rtIsFinite(x: f32) -> bool
 *     fn rtIsFinite3(v: vec3f) -> bool          all three lanes finite
 *     fn rtFiniteOrZero(x: f32) -> f32          x, or 0 when NaN / infinite
 *     fn rtFiniteOrZero3(v: vec3f) -> vec3f     per lane
 *
 * No comments in the generated text (kernel size cap). Opt-in: no default kernel contains it, so every kernel stays byte-identical.
 */

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** The f32 bit pattern of `x` (rounded to f32 first). */
function f32Bits(x: number): number {
  f32[0] = x;
  return u32[0] as number;
}

/** TS twin of WGSL `rtIsFinite`: false for NaN and +-infinity of the f32 `x` (a JS number is rounded to f32 first; a value past the f32 range is infinite there). */
export function rtIsFiniteF32(x: number): boolean {
  return (f32Bits(x) & 0x7f800000) !== 0x7f800000;
}

/** TS twin of WGSL `rtIsFinite` on a raw f32 bit pattern (u32), so NaN payloads and signs can be tested exactly. */
export function rtIsFiniteBits(bits: number): boolean {
  return (bits & 0x7f800000) !== 0x7f800000;
}

/** TS twin of WGSL `rtFiniteOrZero`. */
export function rtFiniteOrZeroF32(x: number): number {
  return rtIsFiniteF32(x) ? Math.fround(x) : 0;
}

/** WGSL text of the finite helpers (prefix `rt`). Append it once to a module that does not already carry it. */
export function rtFiniteWgsl(): string {
  return /* wgsl */ `
fn rtIsFinite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn rtIsFinite3(v: vec3f) -> bool {
    let e = (bitcast<vec3u>(v) & vec3u(0x7f800000u)) ^ vec3u(0x7f800000u);
    return all(e != vec3u(0u));
}

fn rtFiniteOrZero(x: f32) -> f32 {
    return select(0.0, x, rtIsFinite(x));
}

fn rtFiniteOrZero3(v: vec3f) -> vec3f {
    let ok = (bitcast<vec3u>(v) & vec3u(0x7f800000u)) != vec3u(0x7f800000u);
    return select(vec3f(0.0), v, ok);
}
`;
}
