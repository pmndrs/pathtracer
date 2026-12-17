/**
 * Round an f32 to the nearest binary16 value (ties to even) in integer arithmetic on the f32 bits, for histories kept in rgba16float.
 *
 * Why not `unpack2x16float(pack2x16float(v))`: a `textureStore` of an f32 into rgba16float TRUNCATES toward zero on Apple / Metal (V905) and on
 * D3D12 (RTX 3060, Intel UHD), and on D3D12 `pack2x16float` truncates as well (HLSL `f32tof16`), so the pack round trip rounds only where the
 * pack itself rounds (Metal, SwiftShader). The value this helper returns is exactly representable in f16 (or +-inf), so ANY store keeps it.
 *
 * Semantics (= IEEE round-to-nearest-even f32 -> f16, as Metal's pack2x16float):
 *   - normals (2^-14 <= |x| < 65520): mantissa rounded to 10 bits, ties to even;
 *   - f16 subnormals (|x| < 2^-14): rounded to a multiple of 2^-24, ties to even (`round` is ties-to-even in WGSL); f32 subnormal inputs give +-0;
 *   - |x| >= 65520 (rounds past 65504): +-inf, as round-to-nearest overflows;
 *   - NaN and +-inf pass through unchanged (the store keeps a NaN a NaN).
 * TS twin: `roundF16Rne` below, bit for bit (unit test `f16-round.test.ts`, GPU vs twin `--page f16-store-check`, lane `texBits` and the edge list).
 */

/** WGSL: `f16Round(x: f32) -> f32` and `f16Round4(v: vec4f) -> vec4f`. No bindings, no enables: paste anywhere. */
export const F16_ROUND_WGSL = /* wgsl */ `
fn f16Round(x: f32) -> f32 {
  let u = bitcast<u32>(x);
  let a = u & 0x7fffffffu;
  let s = u & 0x80000000u;
  if (a >= 0x7f800000u) { return x; }
  if (a >= 0x477ff000u) { return bitcast<f32>(s | 0x7f800000u); }
  if (a < 0x38800000u) { return bitcast<f32>(s | bitcast<u32>(round(bitcast<f32>(a) * 16777216.0) * (1.0 / 16777216.0))); }
  return bitcast<f32>(s | ((a + 0x0fffu + ((a >> 13u) & 1u)) & 0xffffe000u));
}
fn f16Round4(v: vec4f) -> vec4f {
  return vec4f(f16Round(v.x), f16Round(v.y), f16Round(v.z), f16Round(v.w));
}
`;

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Ties-to-even rounding of a double to an integer (JS `Math.round` rounds ties up). */
function roundHalfEven(y: number): number {
  const n = Math.floor(y);
  const fr = y - n;
  return fr > 0.5 || (fr === 0.5 && n % 2 !== 0) ? n + 1 : n;
}

/** TS twin of WGSL `f16Round`: the input is taken as an f32 (`Math.fround`), the result is the same f32 the shader returns. */
export function roundF16Rne(x: number): number {
  f32[0] = x;
  const u = u32[0] as number;
  const a = (u & 0x7fffffff) >>> 0;
  const s = (u & 0x80000000) >>> 0;
  if (a >= 0x7f800000) return f32[0] as number;
  if (a >= 0x477ff000) { u32[0] = (s | 0x7f800000) >>> 0; return f32[0] as number; }
  if (a < 0x38800000) {
    u32[0] = a;
    const m = roundHalfEven((f32[0] as number) * 16777216) / 16777216; // exact: |x| 2^24 < 1024, the result is a multiple of 2^-24
    f32[0] = m;
    u32[0] = (s | (u32[0] as number)) >>> 0;
    return f32[0] as number;
  }
  u32[0] = (s | ((a + 0x0fff + ((a >>> 13) & 1)) & 0xffffe000)) >>> 0;
  return f32[0] as number;
}
