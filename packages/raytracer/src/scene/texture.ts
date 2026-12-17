/**
 * Material textures for the scene copy (P1.4c, first slice): the layout that works on every WebGPU device, its CPU build, and the
 * TypeScript twins of the shader lookup. Bindless (`chromium-experimental-sampling-resource-table`, textures only; P1.4c2) is the
 * Tier 3 option behind the same slot API: a material references a texture by slot, the slot says where it lives. With
 * `binding: 'table'` the arrays go into one `GPUResourceTable` instead of `buckets.length` bindings (see `TextureBinding`).
 *
 * Layout ("size buckets"): every texture is resampled to a power-of-two size (nearest in log space, capped at `maxSize`),
 * gets a full mip chain built here on the CPU, and is stored as one layer of a `texture_2d_array` shared by all textures of the
 * same (width, height, colour space, wrap mode). One array = one texture binding + one sampler, so a scene costs
 * `buckets.length` of the 16 sampled textures a shader stage may bind (`maxSampledTexturesPerShaderStage`), whatever the number
 * of textures. Arrays avoid atlas bleeding: a tile never filters into its neighbour, and `repeat` wraps inside the texture.
 *
 *  - colour space: `srgb` textures (base colour, emission) use `rgba8unorm-srgb`, so the hardware decodes to linear BEFORE
 *    filtering (what pbrt-v4 and Mitsuba do); `linear` ones (metallic-roughness, normal) use `rgba8unorm`. Alpha is always linear.
 *  - wrap: part of the bucket (one sampler per bucket; WGSL has no sampler arrays), so `repeat`, `clamp` and `mirror` textures
 *    never share an array. glTF default is `repeat`.
 *  - mips: 2x2 box in linear light (colour) or on the raw values (data), written level by level; the sampler is trilinear.
 *  - slot record (1 vec4u in the scene table): (bucket, layer, width | height << 16, mip levels); with native table sizes (P1.4c2c)
 *    (texture table index, sampler table index, width | height << 16, mip levels).
 *  - uv transform (P1.4c1, `KHR_texture_transform` per slot): a scene where any texture carries a `uvTransform` stores 3 vec4u per slot instead
 *    of 1 (the layout says so: `TextureLayout.transforms`); the two extra hold the 2x3 matrix (6 f32 bit patterns, so a second vec4u alone
 *    cannot) and what the footprint and the normal map need. A scene without transforms is byte-identical to before.
 *  - uv set (P1.4c1, glTF `texCoord`): `TextureInput.texCoord` 1 reads the mesh's SECOND uv set (`SceneCopyMesh.uvs1`). Bit 31 of the record's last word
 *    (the mip count, which no shader code reads) says so, bit 30 marks a normal map read from it; a scene with such a slot has `TextureLayout.uvSets`
 *    and its kernels carry the second-set code (a scene without is byte-identical to before).
 *
 * If a scene needs more arrays than `maxBuckets` (default 8; layers cap at `maxLayers`, default 256), the buckets with the
 * cheapest merge are merged (their textures resampled up to the larger size) until it fits; a scene that still does not fit throws.
 *
 * Provenance: the size-bucket + array idea is common (three.js texture arrays, glTF viewers); nothing here is copied. sRGB transfer
 * function: IEC 61966-2-1.
 */

export type TextureWrap = 'repeat' | 'clamp' | 'mirror';
/**
 * How the kernel reaches the arrays (P1.4c2). `arrays` (default, every device): one `texture_2d_array` + sampler binding per bucket and a
 * `switch` on the slot's bucket in `rtTexSample`. `table` (Tier 3, `sampling-resource-table`): the arrays (views at table index = bucket) and
 * their samplers (index = bucket count + bucket) go into one `GPUResourceTable`; the lookup is `getResource` on the slot's bucket, no switch and
 * no binding limit, so buckets are never merged (`maxBuckets` defaults to unlimited). Same texels and samplers, so the same image as `arrays`
 * whenever `arrays` did not have to merge. Chrome 160 Canary on Metal exposes the feature but fails a COMPUTE pass with a table (V296).
 */
export type TextureBinding = 'arrays' | 'table';
/**
 * How a `table` binding stores the textures (P1.4c2c, issue #53). `buckets` (default): the bucket arrays above, inserted into the table (power-of-two
 * sizes, V51). `native`: one table entry per texture at its OWN size (no resample; a texture larger than `maxSize` is scaled down to fit, aspect kept), its own
 * format (sRGB or linear) and its own sampler (its wrap mode), with a full mip chain down to 1x1 (WebGPU's floor(size / 2) levels; an odd, non-unit size is
 * reduced with area weights, the downsampler's `oddSizes: 'box'`). The slot record then holds (texture table index, sampler table index, size, mips), the
 * kernel looks up `getResource<texture_2d<f32>>`. Power-of-two textures read the same texels and samplers as `buckets` (bit-identical images); others
 * read what the file holds (what pbrt-v4 and Mitsuba read, DIVERGES V51 / V960).
 */
export type TextureTableSizes = 'buckets' | 'native';
export type TextureColorSpace = 'srgb' | 'linear';

/**
 * A 2x3 uv matrix, row-major: `u' = m[0] u + m[1] v + m[2]`, `v' = m[3] u + m[4] v + m[5]`. `KHR_texture_transform` is `uv' = T R S uv`
 * (`uvTransformMatrix`). The texture is read at `u', v'`; the mesh uvs are the glTF ones (v down), exactly as without a transform.
 */
export type TextureUvTransform = readonly [number, number, number, number, number, number];

/** `KHR_texture_transform` (offset, rotation in radians, scale; the spec's `T R S` order) as a 2x3 matrix. */
export function uvTransformMatrix(offset: readonly [number, number] = [0, 0], rotation = 0, scale: readonly [number, number] = [1, 1]): TextureUvTransform {
  const c = Math.cos(rotation);
  const s = Math.sin(rotation);
  return [c * scale[0], s * scale[1], offset[0], -s * scale[0], c * scale[1], offset[1]];
}

export const UV_IDENTITY: TextureUvTransform = [1, 0, 0, 0, 1, 0];
export const isIdentityUvTransform = (m: TextureUvTransform): boolean => m.every((v, i) => v === UV_IDENTITY[i]);

/** Applies a 2x3 uv matrix (the CPU twin of the shader's per-slot transform, in f64). */
export function applyUvTransform(m: TextureUvTransform, u: number, v: number): [number, number] {
  return [m[0] * u + m[1] * v + m[2], m[3] * u + m[4] * v + m[5]];
}

/**
 * The 2x2 matrix that turns a tangent-space normal's (x, y) into the frame of the UNtransformed uvs, so a normal map read through `uvTransform`
 * perturbs the same way a mesh whose uvs were baked would (CPU twin of the shader's `rtTexNormalXf`). The mesh frame is (T = dp/du, B = -dp/dv);
 * the transformed frame is T' ~ dp/du' = (d T + c B) / det and B' ~ -dp/dv' = (b T + a B) / det with (a b; c d) the matrix, assuming the mesh's uv
 * map is conformal (|dp/du| = |dp/dv|; exact for rotation, uniform scale and flips, an approximation for non-uniform scale on a stretched map).
 * Returns (p00, p01, p10, p11): `[x', y'] = P [x, y]`. Identity for a degenerate matrix.
 */
export function normalMapFrameMatrix(m: TextureUvTransform): [number, number, number, number] {
  const det = m[0] * m[4] - m[1] * m[3];
  const s = det < 0 ? -1 : 1;
  const lt = Math.hypot(m[4], m[3]);
  const lb = Math.hypot(m[1], m[0]);
  if (!(Math.abs(det) > 1e-30) || !(lt > 0) || !(lb > 0)) return [1, 0, 0, 1];
  // T' = s (d, c)/lt in (T, B); B' = s (b, a)/lb. [x'; y'] = [[T'_T, B'_T], [T'_B, B'_B]] [x; y].
  return [(s * m[4]) / lt, (s * m[1]) / lb, (s * m[3]) / lt, (s * m[0]) / lb];
}

/** Largest singular value of the 2x2 part: how much the transform magnifies a uv footprint (the ray-cone footprint is scaled by it). */
export function uvTransformMagnification(m: TextureUvTransform): number {
  const sum = m[0] * m[0] + m[1] * m[1] + m[3] * m[3] + m[4] * m[4];
  const det = m[0] * m[4] - m[1] * m[3];
  return Math.sqrt(0.5 * (sum + Math.sqrt(Math.max(0, sum * sum - 4 * det * det))));
}

export interface TextureInput {
  width: number;
  height: number;
  /** RGBA8, row 0 = top (glTF: uv (0, 0) is the first texel of the first row), `width * height * 4` values 0-255. */
  data: ArrayLike<number>;
  /** `srgb` for base colour and emission, `linear` for metallic-roughness and normal maps. The material fields that use a texture check it. */
  colorSpace: TextureColorSpace;
  /** Both axes. Default `repeat`. */
  wrap?: TextureWrap;
  label?: string;
  /**
   * `KHR_texture_transform` of this use of the image (P1.4c1): the shader reads the texture at `uvTransform(uv)`. Omit (or the identity) for
   * none. The same image used with two transforms is two inputs (two layers; the per-slot record cannot share a layer). A texture that a
   * material uses as its normal map also gets the tangent frame turned (`normalMapFrameMatrix`).
   */
  uvTransform?: TextureUvTransform;
  /**
   * Which uv set of the mesh this use of the image reads (P1.4c1): 0 = `SceneCopyMesh.uvs` (default), 1 = `SceneCopyMesh.uvs1`. A mesh without the
   * second set reads its first (the shader falls back); the uv transform applies to the chosen set. The same image read from both sets is two inputs.
   * A normal map read from set 1 gets its tangent frame turned from set 1's into set 0's (`uvFrameMatrix`, per triangle), as the transform does.
   */
  texCoord?: 0 | 1;
}

export interface TextureOptions {
  /** Largest stored width or height (power of two). Default 4096 (WebGPU guarantees 8192). Larger textures are downsampled. */
  maxSize?: number;
  /** Rounding of a non-power-of-two size: `nearest` in log space (default), `up` (sharper, more memory) or `down`. */
  rounding?: 'nearest' | 'up' | 'down';
  /** Most arrays (texture + sampler bindings) the scene may use. Default 8 (the shader stage limit is 16 of each). */
  maxBuckets?: number;
  /** Layers per array. Default 256 (the WebGPU default `maxTextureArrayLayers`). */
  maxLayers?: number;
  /**
   * Mip chain. Default `'gpu'` (D34): this build keeps level 0 only and `uploadSceneCopy` fills levels 1+ on the GPU with a
   * `@pmndrs/downsampler` `Downsampler` (one per device, cached; `uploadSceneCopy({ mipGenerator })` overrides it). The CPU twin
   * (`sampleSceneTexture`) then has level 0 only (it throws above it), and levels 1+ differ from the CPU chain by at most 2 codes
   * (V295). `'cpu'` (or `true`) builds every level here (2x2 box in linear light, about 50 ms per megapixel, so 24 textures of
   * 2048x2048 take ~1 s): needed by a consumer that has no device (the CPU twin at level > 0, oracle tests) or that wants the
   * exact old bytes. `false` stores one level (every lookup is the base level).
   */
  mips?: boolean | 'cpu' | 'gpu';
  /** Default `arrays`. `table` needs a device with a resource table (`caps.resourceTable !== 'none'`); see {@link TextureBinding}. */
  binding?: TextureBinding;
  /** With `binding: 'table'` only: `buckets` (default) or `native` sizes, see {@link TextureTableSizes}. `rounding`, `maxBuckets` and `maxLayers` do not apply to `native`. */
  tableSizes?: TextureTableSizes;
}

export interface TextureBucket {
  width: number;
  height: number;
  colorSpace: TextureColorSpace;
  wrap: TextureWrap;
  layers: number;
  mipLevels: number;
  /** One array per mip level: `layers * w * h * 4` bytes, layer-major, row 0 = top. Level 0 only when `SceneTextures.gpuMips`. */
  mips: Uint8Array[];
}

export interface TextureSlot {
  bucket: number;
  layer: number;
  /** Stored size (the bucket's). */
  width: number;
  height: number;
  mipLevels: number;
  /** The size the caller gave. */
  sourceWidth: number;
  sourceHeight: number;
  label?: string;
  /** Present only for a non-identity `TextureInput.uvTransform`. */
  uvTransform?: TextureUvTransform;
  /** Set by `buildSceneCopy` for a texture a material reads as its normal map (only matters with a `uvTransform` or `texCoord` 1). */
  normalMap?: boolean;
  /** Present (as 1) only for `TextureInput.texCoord` 1. */
  texCoord?: 1;
  /** `tableSizes: 'native'` only: the resource-table index of the texture's sampler (written in place of the layer, which is always 0 there). */
  sampler?: number;
}

export interface SceneTextures {
  buckets: TextureBucket[];
  slots: TextureSlot[];
  /** Bytes of texel data including mips (the GPU's, also when `gpuMips` leaves them out of `buckets[].mips`). */
  byteLength: number;
  /** `TextureOptions.mips: 'gpu'` (the default): `buckets[].mips` hold level 0 only and the upload builds levels 1+ on the GPU. */
  gpuMips?: boolean;
  /** Present (and `table`) only for `TextureOptions.binding: 'table'`; absent means `arrays`. */
  binding?: 'table';
  /** Present only for `TextureOptions.tableSizes: 'native'` (P1.4c2c): bucket i is texture i alone (one layer, its own size). */
  tableSizes?: 'native';
  /** True when any slot has a `uvTransform` (P1.4c1): slot records are `TEXTURE_RECORD_VEC4S_XF` vec4u. Absent otherwise. */
  transforms?: true;
  /** True when any slot reads the second uv set (P1.4c1): the record's last word carries the flag bits and the kernels the second-set lookup. */
  uvSets?: true;
}

/** What the WGSL generator and the bind group layout need to know: no texel data. */
export interface TextureLayout {
  buckets: ReadonlyArray<Pick<TextureBucket, 'width' | 'height' | 'colorSpace' | 'wrap' | 'layers' | 'mipLevels'>>;
  /** `table`: the arrays live in a resource table (P1.4c2). Absent = `arrays` (the key is left out so `arrays` layouts keep their shape). */
  binding?: 'table';
  /** `native` (P1.4c2c): one 2D texture per slot, record = (texture index, sampler index, size, mips). Absent = buckets (the key is left out so other layouts keep their shape). */
  tableSizes?: 'native';
  /** Slot records carry a uv transform (P1.4c1; absent = the one-vec4 record, so existing layouts keep their shape and their kernels their text). */
  transforms?: true;
  /** P1.4c5: the scene copy has the extension texture table (`SCENE_FLAG.extTextures`); `rtMaterial` fills the extension slots and `rtApplyMaterialTextures` applies them. Absent = no such maps (the key is left out so every other layout and kernel keeps its text). */
  ext?: true;
  /** Some slot reads the second uv set (P1.4c1; absent = no kernel code for it). */
  uvSets?: true;
  /** Issue #52: the scene copy has the occlusion table (`OCCLUSION_TABLE_VEC4S`); only `rtShade` with `shade.occlusion` reads it. Absent = no material has an occlusion map (the key is left out so other layouts keep their shape). */
  occlusion?: true;
}

export const TEXTURE_RECORD_VEC4S = 1;
export const TEXTURE_RECORD_WORDS = 4;
/** Slot record size when the scene has uv transforms: the base record, then (m0 m1 m2 m3) and (m4 m5 magnification flags). */
export const TEXTURE_RECORD_VEC4S_XF = 3;
export const TEXTURE_XF_FLAG_NORMAL = 1;
/** Bits of a slot record's last word (P1.4c1): the slot reads the second uv set / is a normal map read from it. The rest is the mip count. */
export const TEXTURE_WORD_SET1 = 0x80000000;
export const TEXTURE_WORD_SET1_NORMAL = 0x40000000;

export const textureRecordVec4s = (transforms: boolean | undefined): number => (transforms ? TEXTURE_RECORD_VEC4S_XF : TEXTURE_RECORD_VEC4S);
export const DEFAULT_MAX_TEXTURE_BUCKETS = 8;

export function textureLayoutOf(textures: SceneTextures): TextureLayout {
  return { buckets: textures.buckets.map(({ width, height, colorSpace, wrap, layers, mipLevels }) => ({ width, height, colorSpace, wrap, layers, mipLevels })), ...(textures.binding === 'table' ? { binding: 'table' as const } : {}), ...(textures.tableSizes === 'native' ? { tableSizes: 'native' as const } : {}), ...(textures.transforms ? { transforms: true as const } : {}), ...(textures.uvSets ? { uvSets: true as const } : {}) };
}

/** Resource-table size of a `table` layout: one view per bucket (index = bucket) then one sampler per bucket (index = buckets + bucket). With `native` sizes a bucket is one texture. */
export function textureTableSize(layout: TextureLayout): number {
  return 2 * layout.buckets.length;
}

// ---------------------------------------------------------------------------------------------------------------
// sRGB
// ---------------------------------------------------------------------------------------------------------------

/** 8-bit sRGB code -> linear, as f32 (what `rgba8unorm-srgb` hardware returns, to within its own rounding). */
export const SRGB_TO_LINEAR: Float32Array = (() => {
  const table = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    table[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return table;
})();

export function srgbToLinear(code: number): number {
  return SRGB_TO_LINEAR[code & 255] as number;
}

/** Linear [0, 1] -> nearest 8-bit sRGB code. */
export function linearToSrgb8(linear: number): number {
  const x = Math.min(1, Math.max(0, linear));
  const c = x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
  return Math.min(255, Math.max(0, Math.round(c * 255)));
}

// ---------------------------------------------------------------------------------------------------------------
// Sizes
// ---------------------------------------------------------------------------------------------------------------

export function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/** The stored size of one axis: a power of two near `n`, at most `maxSize`. */
export function bucketSize(n: number, rounding: 'nearest' | 'up' | 'down', maxSize: number): number {
  if (!(n >= 1)) throw new RangeError(`texture size must be >= 1, got ${n}`);
  let p: number;
  if (isPowerOfTwo(n)) p = n;
  else {
    const down = 2 ** Math.floor(Math.log2(n));
    const up = down * 2;
    // Nearest in log space: the geometric mean of the two candidates is the tie point.
    p = rounding === 'up' ? up : rounding === 'down' ? down : n * n >= down * up ? up : down;
  }
  return Math.min(p, maxSize);
}

/** Mip levels of a width x height texture: down to 1x1. */
export function mipLevelCount(width: number, height: number): number {
  return Math.floor(Math.log2(Math.max(width, height))) + 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Resampling (only when the source size is not the stored size)
// ---------------------------------------------------------------------------------------------------------------

/** Separable tent resample of one axis. `src` has `channels` interleaved values per texel along `axis`. */
function resampleAxis(src: Float32Array, sw: number, sh: number, dw: number, dh: number, horizontal: boolean): Float32Array {
  const out = new Float32Array(dw * dh * 4);
  const n = horizontal ? sw : sh;
  const m = horizontal ? dw : dh;
  const scale = Math.max(1, n / m);
  for (let d = 0; d < m; d++) {
    const centre = ((d + 0.5) * n) / m;
    const lo = Math.max(0, Math.floor(centre - scale));
    const hi = Math.min(n - 1, Math.ceil(centre + scale));
    const weights: number[] = [];
    let sum = 0;
    for (let j = lo; j <= hi; j++) {
      const w = Math.max(0, 1 - Math.abs(j + 0.5 - centre) / scale);
      weights.push(w);
      sum += w;
    }
    for (let k = 0; k < weights.length; k++) weights[k] = (weights[k] as number) / sum;
    const other = horizontal ? sh : dw;
    for (let o = 0; o < other; o++) {
      for (let c = 0; c < 4; c++) {
        let acc = 0;
        for (let k = 0; k < weights.length; k++) {
          const j = lo + k;
          const index = horizontal ? (o * sw + j) * 4 + c : (j * sw + o) * 4 + c;
          acc += (weights[k] as number) * (src[index] as number);
        }
        out[horizontal ? (o * dw + d) * 4 + c : (d * dw + o) * 4 + c] = acc;
      }
    }
  }
  return out;
}

/** Decodes RGBA8 to linear floats (colour textures: sRGB -> linear on rgb; alpha and data textures are plain unorm). */
function toFloat(input: TextureInput): Float32Array {
  const out = new Float32Array(input.width * input.height * 4);
  const srgb = input.colorSpace === 'srgb';
  for (let i = 0; i < out.length; i++) {
    const code = (input.data[i] as number) & 255;
    out[i] = srgb && (i & 3) !== 3 ? (SRGB_TO_LINEAR[code] as number) : code / 255;
  }
  return out;
}

function toBytes(values: Float32Array, srgb: boolean): Uint8Array {
  const out = new Uint8Array(values.length);
  for (let i = 0; i < out.length; i++) {
    const v = values[i] as number;
    out[i] = srgb && (i & 3) !== 3 ? linearToSrgb8(v) : Math.min(255, Math.max(0, Math.round(v * 255)));
  }
  return out;
}

/** Resamples to `dw x dh` (tent filter: bilinear up, area-weighted down). Returns the RGBA8 bytes, colour space preserved. Exported for tests. */
export function resampleTexture(input: TextureInput, dw: number, dh: number): Uint8Array {
  // A byte array is copied with the typed-array constructor (memcpy); `Uint8Array.from(.., fn)` costs ~60 ns per byte (6 s for 24 textures of 1024x1024).
  if (input.width === dw && input.height === dh) return input.data instanceof Uint8Array || input.data instanceof Uint8ClampedArray ? new Uint8Array(input.data) : Uint8Array.from(input.data, (v) => v & 255);
  let values = toFloat(input);
  if (input.width !== dw) values = resampleAxis(values, input.width, input.height, dw, input.height, true);
  if (input.height !== dh) values = resampleAxis(values, dw, input.height, dw, dh, false);
  return toBytes(values, input.colorSpace === 'srgb');
}

/**
 * One 2x2 box reduction in linear light (colour) or on the raw values (data). `w` and `h` are the source size; each is halved (minimum 1, WebGPU's
 * floor). An odd, non-unit size (only native table sizes have one, P1.4c2c) is reduced with area weights: along 2n + 1 -> n the taps 2x, 2x + 1, 2x + 2
 * weigh (n - x, n, x + 1) / (2n + 1), nvpro_pyramid's weights and the downsampler's `oddSizes: 'box'` (`downsampleBytesArea`).
 */
export function downsampleBytes(src: Uint8Array, w: number, h: number, srgb: boolean): Uint8Array {
  if ((w > 1 && (w & 1) === 1) || (h > 1 && (h & 1) === 1)) return downsampleBytesArea(src, w, h, srgb);
  const dw = Math.max(1, w >> 1);
  const dh = Math.max(1, h >> 1);
  const out = new Uint8Array(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const x0 = Math.min(w - 1, x * 2);
      const x1 = Math.min(w - 1, x * 2 + 1);
      const y0 = Math.min(h - 1, y * 2);
      const y1 = Math.min(h - 1, y * 2 + 1);
      for (let c = 0; c < 4; c++) {
        const a = src[(y0 * w + x0) * 4 + c] as number;
        const b = src[(y0 * w + x1) * 4 + c] as number;
        const d = src[(y1 * w + x0) * 4 + c] as number;
        const e = src[(y1 * w + x1) * 4 + c] as number;
        if (srgb && c < 3) out[(y * dw + x) * 4 + c] = linearToSrgb8(((SRGB_TO_LINEAR[a] as number) + (SRGB_TO_LINEAR[b] as number) + (SRGB_TO_LINEAR[d] as number) + (SRGB_TO_LINEAR[e] as number)) * 0.25);
        else out[(y * dw + x) * 4 + c] = (a + b + d + e + 2) >> 2;
      }
    }
  }
  return out;
}

/** Taps and weights of one axis of an area-weighted 2:1 step (`n` source texels -> max(1, floor(n / 2))). */
function areaTaps(n: number): { taps: number[]; weights: number[] }[] {
  const m = Math.max(1, n >> 1);
  const out: { taps: number[]; weights: number[] }[] = [];
  for (let x = 0; x < m; x++) {
    if (n === 1) out.push({ taps: [0], weights: [1] });
    else if ((n & 1) === 0) out.push({ taps: [2 * x, 2 * x + 1], weights: [0.5, 0.5] });
    else out.push({ taps: [2 * x, 2 * x + 1, 2 * x + 2], weights: [(m - x) / n, m / n, (x + 1) / n] });
  }
  return out;
}

/** Area-weighted 2:1 reduction at any size (odd sizes: three taps, see `downsampleBytes`), in linear light for colour; rounded to the nearest code. */
export function downsampleBytesArea(src: Uint8Array, w: number, h: number, srgb: boolean): Uint8Array {
  const xs = areaTaps(w);
  const ys = areaTaps(h);
  const dw = xs.length;
  const dh = ys.length;
  const out = new Uint8Array(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const yt = ys[y] as { taps: number[]; weights: number[] };
    for (let x = 0; x < dw; x++) {
      const xt = xs[x] as { taps: number[]; weights: number[] };
      for (let c = 0; c < 4; c++) {
        const lin = srgb && c < 3;
        let acc = 0;
        for (let j = 0; j < yt.taps.length; j++) {
          for (let i = 0; i < xt.taps.length; i++) {
            const code = src[((yt.taps[j] as number) * w + (xt.taps[i] as number)) * 4 + c] as number;
            acc += (yt.weights[j] as number) * (xt.weights[i] as number) * (lin ? (SRGB_TO_LINEAR[code] as number) : code);
          }
        }
        out[(y * dw + x) * 4 + c] = lin ? linearToSrgb8(acc) : Math.min(255, Math.max(0, Math.round(acc)));
      }
    }
  }
  return out;
}

/** The stored size of a native-size texture (P1.4c2c): its own, or scaled down (aspect kept, at least 1) so the longer side is `maxSize`. */
export function nativeTextureSize(width: number, height: number, maxSize: number): [number, number] {
  const m = Math.max(width, height);
  if (m <= maxSize) return [width, height];
  const s = maxSize / m;
  return [Math.min(maxSize, Math.max(1, Math.round(width * s))), Math.min(maxSize, Math.max(1, Math.round(height * s)))];
}

/** True when the WebGPU mip chain of a `width` x `height` texture has a step from an odd, non-unit size (its GPU mips then need `oddSizes: 'box'`). */
export function mipChainHasOddStep(width: number, height: number): boolean {
  for (let w = width, h = height; w > 1 || h > 1; w = Math.max(1, w >> 1), h = Math.max(1, h >> 1)) if ((w > 1 && (w & 1) === 1) || (h > 1 && (h & 1) === 1)) return true;
  return false;
}

/** `tableSizes: 'native'`: texture i is bucket i (one layer, its own size and format, sampler index `inputs.length + i`). */
function buildNativeTextures(inputs: readonly TextureInput[], maxSize: number, wantMips: boolean, gpuMips: boolean): SceneTextures {
  const buckets: TextureBucket[] = [];
  const slots: TextureSlot[] = [];
  let byteLength = 0;
  inputs.forEach((input, i) => {
    const [width, height] = nativeTextureSize(input.width, input.height, maxSize);
    const levels = wantMips ? mipLevelCount(width, height) : 1;
    const srgb = input.colorSpace === 'srgb';
    const mips: Uint8Array[] = [];
    let level = resampleTexture(input, width, height);
    let w = width;
    let h = height;
    for (let l = 0; l < (gpuMips ? 1 : levels); l++) {
      mips.push(level);
      if (l + 1 < levels && !gpuMips) {
        level = downsampleBytes(level, w, h, srgb);
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
      }
    }
    for (let l = 0; l < levels; l++) byteLength += Math.max(1, width >> l) * Math.max(1, height >> l) * 4;
    const wrap = input.wrap ?? 'repeat';
    const uvTransform = input.uvTransform && !isIdentityUvTransform(input.uvTransform) ? input.uvTransform : undefined;
    slots.push({ bucket: i, layer: 0, sampler: inputs.length + i, width, height, mipLevels: levels, sourceWidth: input.width, sourceHeight: input.height, ...(input.label ? { label: input.label } : {}), ...(uvTransform ? { uvTransform } : {}), ...(input.texCoord === 1 ? { texCoord: 1 as const } : {}) });
    buckets.push({ width, height, colorSpace: input.colorSpace, wrap, layers: 1, mipLevels: levels, mips });
  });
  return { buckets, slots, byteLength, ...(gpuMips ? { gpuMips: true } : {}), binding: 'table', tableSizes: 'native', ...(slots.some((s) => s.uvTransform) ? { transforms: true as const } : {}), ...(slots.some((s) => s.texCoord === 1) ? { uvSets: true as const } : {}) };
}

// ---------------------------------------------------------------------------------------------------------------
// Planning and building
// ---------------------------------------------------------------------------------------------------------------

interface Group {
  width: number;
  height: number;
  colorSpace: TextureColorSpace;
  wrap: TextureWrap;
  members: number[];
}

const keyOf = (g: Pick<Group, 'width' | 'height' | 'colorSpace' | 'wrap'>) => `${g.width}x${g.height}/${g.colorSpace}/${g.wrap}`;
const arraysOf = (groups: readonly Group[], maxLayers: number) => groups.reduce((n, g) => n + Math.ceil(g.members.length / maxLayers), 0);

/** Merges the cheapest same-colour-space, same-wrap pair of groups (extra texels stored) until at most `maxBuckets` arrays remain. */
function mergeGroups(groups: Group[], maxBuckets: number, maxLayers: number): Group[] {
  while (arraysOf(groups, maxLayers) > maxBuckets) {
    let best: { a: number; b: number; cost: number } | null = null;
    for (let a = 0; a < groups.length; a++) {
      for (let b = a + 1; b < groups.length; b++) {
        const ga = groups[a] as Group;
        const gb = groups[b] as Group;
        if (ga.colorSpace !== gb.colorSpace || ga.wrap !== gb.wrap) continue;
        const w = Math.max(ga.width, gb.width);
        const h = Math.max(ga.height, gb.height);
        const cost = ga.members.length * (w * h - ga.width * ga.height) + gb.members.length * (w * h - gb.width * gb.height);
        if (!best || cost < best.cost) best = { a, b, cost };
      }
    }
    if (!best) throw new RangeError(`textures: ${arraysOf(groups, maxLayers)} arrays needed (colour space x wrap x size, ${maxLayers} layers each) but at most ${maxBuckets} are allowed; use fewer wrap modes or raise maxBuckets`);
    const ga = groups[best.a] as Group;
    const gb = groups[best.b] as Group;
    const merged: Group = { width: Math.max(ga.width, gb.width), height: Math.max(ga.height, gb.height), colorSpace: ga.colorSpace, wrap: ga.wrap, members: [...ga.members, ...gb.members].sort((x, y) => x - y) };
    // A merge may land on an existing group's key: fold that one in too.
    groups = groups.filter((_, i) => i !== best!.a && i !== best!.b);
    const same = groups.findIndex((g) => keyOf(g) === keyOf(merged));
    if (same >= 0) {
      merged.members = [...merged.members, ...(groups[same] as Group).members].sort((x, y) => x - y);
      groups.splice(same, 1);
    }
    groups.push(merged);
  }
  return groups;
}

/** Plans the buckets for `inputs` and builds every mip level. Slot `i` is `inputs[i]`. */
export function buildSceneTextures(inputs: readonly TextureInput[], options: TextureOptions = {}): SceneTextures {
  const maxSize = options.maxSize ?? 4096;
  if (!isPowerOfTwo(maxSize)) throw new RangeError(`textures: maxSize must be a power of two, got ${maxSize}`);
  const table = options.binding === 'table';
  const maxBuckets = options.maxBuckets ?? (table ? Number.POSITIVE_INFINITY : DEFAULT_MAX_TEXTURE_BUCKETS);
  const maxLayers = options.maxLayers ?? 256;
  const rounding = options.rounding ?? 'nearest';
  const mode = options.mips ?? 'gpu';
  const wantMips = mode !== false;
  const gpuMips = mode === 'gpu';

  const native = (options.tableSizes ?? 'buckets') === 'native';
  if (native && !table) throw new Error("textures: tableSizes 'native' needs binding 'table' (the arrays binding stacks textures of one size)");

  inputs.forEach((t, i) => {
    if (!Number.isInteger(t.width) || !Number.isInteger(t.height) || t.width < 1 || t.height < 1) throw new RangeError(`texture ${i}${t.label ? ` (${t.label})` : ''}: bad size ${t.width}x${t.height}`);
    if (t.data.length !== t.width * t.height * 4) throw new RangeError(`texture ${i}${t.label ? ` (${t.label})` : ''}: ${t.data.length} values for ${t.width}x${t.height} RGBA8 (expected ${t.width * t.height * 4})`);
  });

  if (native) return buildNativeTextures(inputs, maxSize, wantMips, gpuMips);

  let groups: Group[] = [];
  inputs.forEach((t, i) => {
    const probe = { width: bucketSize(t.width, rounding, maxSize), height: bucketSize(t.height, rounding, maxSize), colorSpace: t.colorSpace, wrap: t.wrap ?? ('repeat' as TextureWrap) };
    const existing = groups.find((g) => keyOf(g) === keyOf(probe));
    if (existing) existing.members.push(i);
    else groups.push({ ...probe, members: [i] });
  });
  groups = mergeGroups(groups, maxBuckets, maxLayers).sort((a, b) => a.width * a.height - b.width * b.height || (a.colorSpace < b.colorSpace ? -1 : 1) || (a.wrap < b.wrap ? -1 : 1));

  const buckets: TextureBucket[] = [];
  const slots: TextureSlot[] = new Array(inputs.length);
  let byteLength = 0;
  for (const g of groups) {
    for (let first = 0; first < g.members.length; first += maxLayers) {
      const members = g.members.slice(first, first + maxLayers);
      const levels = wantMips ? mipLevelCount(g.width, g.height) : 1;
      const srgb = g.colorSpace === 'srgb';
      const mips: Uint8Array[] = [];
      for (let l = 0; l < (gpuMips ? 1 : levels); l++) mips.push(new Uint8Array(members.length * Math.max(1, g.width >> l) * Math.max(1, g.height >> l) * 4));
      members.forEach((inputIndex, layer) => {
        const input = inputs[inputIndex] as TextureInput;
        let level = resampleTexture(input, g.width, g.height);
        let w = g.width;
        let h = g.height;
        for (let l = 0; l < mips.length; l++) {
          (mips[l] as Uint8Array).set(level, layer * w * h * 4);
          if (l + 1 < mips.length) {
            level = downsampleBytes(level, w, h, srgb);
            w = Math.max(1, w >> 1);
            h = Math.max(1, h >> 1);
          }
        }
        const uvTransform = input.uvTransform && !isIdentityUvTransform(input.uvTransform) ? input.uvTransform : undefined;
        slots[inputIndex] = { bucket: buckets.length, layer, width: g.width, height: g.height, mipLevels: levels, sourceWidth: input.width, sourceHeight: input.height, ...(input.label ? { label: input.label } : {}), ...(uvTransform ? { uvTransform } : {}), ...(input.texCoord === 1 ? { texCoord: 1 as const } : {}) };
      });
      buckets.push({ width: g.width, height: g.height, colorSpace: g.colorSpace, wrap: g.wrap, layers: members.length, mipLevels: levels, mips });
      byteLength += gpuMips ? members.length * 4 * Array.from({ length: levels }, (_, l) => Math.max(1, g.width >> l) * Math.max(1, g.height >> l)).reduce((n, texels) => n + texels, 0) : mips.reduce((n, m) => n + m.byteLength, 0);
    }
  }
  if (buckets.length > maxBuckets) throw new RangeError(`textures: ${buckets.length} arrays needed but at most ${maxBuckets} are allowed`);
  return { buckets, slots, byteLength, ...(gpuMips ? { gpuMips: true } : {}), ...(table ? { binding: 'table' as const } : {}), ...(slots.some((s) => s.uvTransform) ? { transforms: true as const } : {}), ...(slots.some((s) => s.texCoord === 1) ? { uvSets: true as const } : {}) };
}

/** Writes one slot record (4 words) at `words[wordOffset]`; with `transforms`, 8 more words follow (the 2x3 matrix as f32 bits, its magnification, flags). */
export function packTextureSlot(slot: TextureSlot, words: Uint32Array, wordOffset: number, transforms = false): void {
  words[wordOffset] = slot.bucket;
  words[wordOffset + 1] = slot.sampler ?? slot.layer;
  words[wordOffset + 2] = (slot.width | (slot.height << 16)) >>> 0;
  words[wordOffset + 3] = (slot.mipLevels | (slot.texCoord === 1 ? TEXTURE_WORD_SET1 : 0) | (slot.texCoord === 1 && slot.normalMap ? TEXTURE_WORD_SET1_NORMAL : 0)) >>> 0;
  if (!transforms) return;
  const m = slot.uvTransform ?? UV_IDENTITY;
  const f = new Float32Array(words.buffer, words.byteOffset + (wordOffset + 4) * 4, 8);
  for (let k = 0; k < 6; k++) f[k] = m[k] as number;
  f[6] = uvTransformMagnification(m);
  words[wordOffset + 11] = slot.normalMap && slot.uvTransform ? TEXTURE_XF_FLAG_NORMAL : 0;
}

export interface UnpackedTextureSlot {
  /** The texture table index with `tableSizes: 'native'`. */
  bucket: number;
  /** The sampler table index with `tableSizes: 'native'`. */
  layer: number;
  width: number;
  height: number;
  mipLevels: number;
}

export function unpackTextureSlot(words: ArrayLike<number>, wordOffset: number): UnpackedTextureSlot {
  const z = (words[wordOffset + 2] as number) >>> 0;
  return { bucket: (words[wordOffset] as number) >>> 0, layer: (words[wordOffset + 1] as number) >>> 0, width: z & 0xffff, height: z >>> 16, mipLevels: ((words[wordOffset + 3] as number) & 0x3fffffff) >>> 0 };
}

// ---------------------------------------------------------------------------------------------------------------
// Twins of the shader lookup
// ---------------------------------------------------------------------------------------------------------------

/** Texel index of coordinate `i` along an axis of `n` texels under a wrap mode (the GPU's address modes). */
export function wrapIndex(i: number, n: number, wrap: TextureWrap): number {
  if (wrap === 'clamp') return Math.min(n - 1, Math.max(0, i));
  if (wrap === 'repeat') return ((i % n) + n) % n;
  const period = ((i % (2 * n)) + 2 * n) % (2 * n);
  return period < n ? period : 2 * n - 1 - period;
}

/** Bilinear lookup of one level and layer: linear-light rgb (sRGB textures decoded before filtering) and alpha. */
export function sampleBucketLevel(bucket: TextureBucket, layer: number, level: number, u: number, v: number): [number, number, number, number] {
  const w = Math.max(1, bucket.width >> level);
  const h = Math.max(1, bucket.height >> level);
  const data = bucket.mips[level];
  if (!data) throw new RangeError(`texture level ${level}: this scene's mips are built on the GPU (TextureOptions.mips 'gpu', the default); build with mips: 'cpu' for the CPU twin above level 0`);
  const x = u * w - 0.5;
  const y = v * h - 0.5;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const out: [number, number, number, number] = [0, 0, 0, 0];
  const srgb = bucket.colorSpace === 'srgb';
  for (let k = 0; k < 4; k++) {
    const xi = [wrapIndex(x0, w, bucket.wrap), wrapIndex(x0 + 1, w, bucket.wrap)] as const;
    const yi = [wrapIndex(y0, h, bucket.wrap), wrapIndex(y0 + 1, h, bucket.wrap)] as const;
    const texel = (xx: number, yy: number) => {
      const code = data[((layer * h + yy) * w + xx) * 4 + k] as number;
      return srgb && k < 3 ? (SRGB_TO_LINEAR[code] as number) : code / 255;
    };
    out[k] = (1 - fy) * ((1 - fx) * texel(xi[0], yi[0]) + fx * texel(xi[1], yi[0])) + fy * ((1 - fx) * texel(xi[0], yi[1]) + fx * texel(xi[1], yi[1]));
  }
  return out;
}

/**
 * CPU twin of WGSL `rtTexSample(slot, uv, lod)`: trilinear, `lod` clamped to the stored levels. `u, v` are the MESH uvs: the slot's `uvTransform`
 * (P1.4c1) is applied first, and a normal map's (x, y) is turned into the mesh frame (`normalMapFrameMatrix`), as the shader does.
 */
export function sampleSceneTexture(textures: SceneTextures, slot: number, u: number, v: number, lod = 0, set1?: UvSet1): [number, number, number, number] {
  const s = textures.slots[slot];
  if (!s) throw new RangeError(`texture slot ${slot} of ${textures.slots.length}`);
  if (s.texCoord === 1) {
    // The second uv set (P1.4c1): `set1.uv` is the mesh's second uv at the point (the first set's `u, v` when omitted: a mesh without one).
    const [su, sv] = set1 ? set1.uv : [u, v];
    const t = sampleSceneTextureSet(textures, slot, su, sv, lod);
    if (!(s.normalMap && set1?.frame)) return t;
    const x = 2 * t[0] - 1;
    const y = 2 * t[1] - 1;
    const f = set1.frame;
    return [0.5 * (f[0] * x + f[1] * y) + 0.5, 0.5 * (f[2] * x + f[3] * y) + 0.5, t[2], t[3]];
  }
  return sampleSceneTextureSet(textures, slot, u, v, lod);
}

/** The second uv set at a surface point (P1.4c1): its value, and the 2x2 matrix `uvFrameMatrix` that turns a normal map's (x, y) from its tangent frame into the first set's. */
export interface UvSet1 {
  uv: readonly [number, number];
  frame?: readonly [number, number, number, number];
}

/**
 * CPU twin of the shader's `rtUvFrame`: the matrix `P` with `[x0, y0] = P [x1, y1]` that re-expresses a tangent-space vector given in the frame of uv set 1
 * (T1 = dp/du1 projected on the plane of `n`, B1 = handedness x n x T1) in the frame of set 0. `a` / `b` are `triangleTextureFrame` of the two sets.
 * Exact for conformal uv maps, as the transform's `normalMapFrameMatrix`; identity for a degenerate set.
 */
export function uvFrameMatrix(n: readonly number[], a: { tangent: readonly number[]; handedness: number }, b: { tangent: readonly number[]; handedness: number }): [number, number, number, number] {
  const dot = (p: readonly number[], q: readonly number[]) => (p[0] as number) * (q[0] as number) + (p[1] as number) * (q[1] as number) + (p[2] as number) * (q[2] as number);
  const cross = (p: readonly number[], q: readonly number[]) => [(p[1] as number) * (q[2] as number) - (p[2] as number) * (q[1] as number), (p[2] as number) * (q[0] as number) - (p[0] as number) * (q[2] as number), (p[0] as number) * (q[1] as number) - (p[1] as number) * (q[0] as number)];
  const frame = (f: { tangent: readonly number[]; handedness: number }) => {
    const d = dot(n, f.tangent);
    const t = [0, 1, 2].map((k) => (f.tangent[k] as number) - (n[k] as number) * d);
    const l = Math.hypot(t[0] as number, t[1] as number, t[2] as number);
    if (!(l * l > 1e-20)) return null;
    const tu = t.map((c) => c / l);
    return { t: tu, b: cross(n, tu).map((c) => c * f.handedness) };
  };
  const f0 = frame(a);
  const f1 = frame(b);
  if (!f0 || !f1) return [1, 0, 0, 1];
  return [dot(f1.t, f0.t), dot(f1.b, f0.t), dot(f1.t, f0.b), dot(f1.b, f0.b)];
}

function sampleSceneTextureSet(textures: SceneTextures, slot: number, u: number, v: number, lod: number): [number, number, number, number] {
  const s = textures.slots[slot] as TextureSlot;
  if (s.uvTransform) {
    const [tu, tv] = applyUvTransform(s.uvTransform, u, v);
    const t = sampleSceneTextureRaw(textures, s, tu, tv, lod);
    if (!s.normalMap) return t;
    const [p00, p01, p10, p11] = normalMapFrameMatrix(s.uvTransform);
    const x = 2 * t[0] - 1;
    const y = 2 * t[1] - 1;
    return [0.5 * (p00 * x + p01 * y) + 0.5, 0.5 * (p10 * x + p11 * y) + 0.5, t[2], t[3]];
  }
  return sampleSceneTextureRaw(textures, s, u, v, lod);
}

function sampleSceneTextureRaw(textures: SceneTextures, s: TextureSlot, u: number, v: number, lod: number): [number, number, number, number] {
  const bucket = textures.buckets[s.bucket] as TextureBucket;
  const l = Math.min(Math.max(lod, 0), s.mipLevels - 1);
  const l0 = Math.floor(l);
  const l1 = Math.min(l0 + 1, s.mipLevels - 1);
  const t = l - l0;
  const a = sampleBucketLevel(bucket, s.layer, l0, u, v);
  if (t === 0 || l1 === l0) return a;
  const b = sampleBucketLevel(bucket, s.layer, l1, u, v);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t];
}

/** CPU twin of WGSL `rtTexLod(slot, footprint)`: `footprint` is the filter width in uv units; the level is log2 of it in texels of the stored size, at least 0. */
export function textureLod(width: number, height: number, uvFootprint: number, magnification = 1): number {
  const texels = uvFootprint * magnification * Math.sqrt(width * height);
  return Math.max(Math.log2(Math.max(texels, 1e-8)), 0);
}

/**
 * Ray-cone level of detail (Akenine-Moller et al., "Improved Shader and Texture Level of Detail Using Ray Cones", JCGT 2021),
 * in uv units: `coneWidth` metres across at the hit, seen at `cosTheta` (|n . d|) to the surface, `uvDensity` = sqrt(uv area /
 * world area) of the triangle (uv units per metre). Isotropic: the longer footprint axis, `width / |cos|`, so nothing aliases
 * at the cost of blur at grazing angles. The cosine is floored at 1e-3.
 */
export function coneUvFootprint(coneWidth: number, cosTheta: number, uvDensity: number): number {
  return (coneWidth * uvDensity) / Math.max(Math.abs(cosTheta), 1e-3);
}

/** Triangle uv density and the tangent frame the shader builds (CPU twin of the `rtSurface` texture frame), in the space of the given positions. */
export function triangleTextureFrame(p0: readonly number[], p1: readonly number[], p2: readonly number[], uv0: readonly number[], uv1: readonly number[], uv2: readonly number[]): { uvDensity: number; tangent: [number, number, number]; handedness: number } {
  const e1 = [(p1[0] as number) - (p0[0] as number), (p1[1] as number) - (p0[1] as number), (p1[2] as number) - (p0[2] as number)];
  const e2 = [(p2[0] as number) - (p0[0] as number), (p2[1] as number) - (p0[1] as number), (p2[2] as number) - (p0[2] as number)];
  const d1 = [(uv1[0] as number) - (uv0[0] as number), (uv1[1] as number) - (uv0[1] as number)];
  const d2 = [(uv2[0] as number) - (uv0[0] as number), (uv2[1] as number) - (uv0[1] as number)];
  const det = (d1[0] as number) * (d2[1] as number) - (d1[1] as number) * (d2[0] as number);
  const cross = [(e1[1] as number) * (e2[2] as number) - (e1[2] as number) * (e2[1] as number), (e1[2] as number) * (e2[0] as number) - (e1[0] as number) * (e2[2] as number), (e1[0] as number) * (e2[1] as number) - (e1[1] as number) * (e2[0] as number)];
  const worldArea = 0.5 * Math.hypot(cross[0] as number, cross[1] as number, cross[2] as number);
  const uvArea = 0.5 * Math.abs(det);
  if (!(Math.abs(det) > 1e-30) || !(worldArea > 0)) return { uvDensity: 0, tangent: [1, 0, 0], handedness: 1 };
  const inv = 1 / det;
  // dp/du, and the bitangent that points toward increasing glTF "up" (decreasing v): -dp/dv.
  const t = [0, 1, 2].map((k) => ((e1[k] as number) * (d2[1] as number) - (e2[k] as number) * (d1[1] as number)) * inv);
  const b = [0, 1, 2].map((k) => -((e2[k] as number) * (d1[0] as number) - (e1[k] as number) * (d2[0] as number)) * inv);
  const tl = Math.hypot(t[0] as number, t[1] as number, t[2] as number) || 1;
  const n = [(cross[0] as number) / (2 * worldArea), (cross[1] as number) / (2 * worldArea), (cross[2] as number) / (2 * worldArea)];
  const nxt = [(n[1] as number) * (t[2] as number) - (n[2] as number) * (t[1] as number), (n[2] as number) * (t[0] as number) - (n[0] as number) * (t[2] as number), (n[0] as number) * (t[1] as number) - (n[1] as number) * (t[0] as number)];
  const handedness = (nxt[0] as number) * (b[0] as number) + (nxt[1] as number) * (b[1] as number) + (nxt[2] as number) * (b[2] as number) < 0 ? -1 : 1;
  return { uvDensity: Math.sqrt(uvArea / worldArea), tangent: [(t[0] as number) / tl, (t[1] as number) / tl, (t[2] as number) / tl], handedness };
}

/** CPU twin of WGSL `rtApplyNormalMap`: perturbs shading normal `n` (unit) with a tangent-space texel (rgb 0-1, glTF convention: +Y up, +Z out). */
export function applyNormalMap(n: readonly number[], tangent: readonly number[], handedness: number, texel: readonly number[]): [number, number, number] {
  const x = 2 * (texel[0] as number) - 1;
  const y = 2 * (texel[1] as number) - 1;
  const z = 2 * (texel[2] as number) - 1;
  const il = 1 / (Math.hypot(x, y, z) || 1);
  const d = (n[0] as number) * (tangent[0] as number) + (n[1] as number) * (tangent[1] as number) + (n[2] as number) * (tangent[2] as number);
  let t = [(tangent[0] as number) - (n[0] as number) * d, (tangent[1] as number) - (n[1] as number) * d, (tangent[2] as number) - (n[2] as number) * d];
  const tl = Math.hypot(t[0] as number, t[1] as number, t[2] as number) || 1;
  t = t.map((c) => c / tl);
  const b = [((n[1] as number) * (t[2] as number) - (n[2] as number) * (t[1] as number)) * handedness, ((n[2] as number) * (t[0] as number) - (n[0] as number) * (t[2] as number)) * handedness, ((n[0] as number) * (t[1] as number) - (n[1] as number) * (t[0] as number)) * handedness];
  const out = [0, 1, 2].map((k) => (t[k] as number) * x * il + (b[k] as number) * y * il + (n[k] as number) * z * il);
  const ol = Math.hypot(out[0] as number, out[1] as number, out[2] as number) || 1;
  return [(out[0] as number) / ol, (out[1] as number) / ol, (out[2] as number) / ol];
}

// ---- tex-lod (issue #52, V885-V889): ray-cone curvature spread and elliptical footprints --------------------------------------------------------------------

type V3 = readonly [number, number, number];

/**
 * CPU twin of `rtTexSetFootprint`: the footprint of a ray cone of width `w` (metres across the ray) at a hit with unit geometric normal `n` and ray direction `d`, as two uv-space
 * axes `[majorU, majorV, minorU, minorV]`. In the surface plane the footprint is an ellipse (Akenine-Moller et al. 2021): minor axis `w` perpendicular to the ray's trace on
 * the surface, major axis `w / |n . d|` along it (the cosine floored at 1e-3), `a` = the trace; head-on (no trace) `a` falls back to dp/du. `dpdu` / `dpdv` are the world derivatives of the
 * triangle's uv map (in its plane); the axes go through their inverse: exact for any affine uv map, not only conformal ones. Null for a degenerate uv map.
 */
export function coneFootprintUv(w: number, n: V3, d: V3, dpdu: V3, dpdv: V3): [number, number, number, number] | null {
  const dot = (p: V3, q: V3) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const nd = dot(n, d);
  let a: V3 = [d[0] - n[0] * nd, d[1] - n[1] * nd, d[2] - n[2] * nd];
  const al = dot(a, a);
  if (al > 1e-12) {
    const s = 1 / Math.sqrt(al);
    a = [a[0] * s, a[1] * s, a[2] * s];
  } else {
    const s = 1 / Math.hypot(dpdu[0], dpdu[1], dpdu[2]);
    a = [dpdu[0] * s, dpdu[1] * s, dpdu[2] * s];
  }
  const cm = w / Math.max(Math.abs(nd), 0.001);
  const major: V3 = [a[0] * cm, a[1] * cm, a[2] * cm];
  const b: V3 = [(n[1] * a[2] - n[2] * a[1]) * w, (n[2] * a[0] - n[0] * a[2]) * w, (n[0] * a[1] - n[1] * a[0]) * w];
  const g11 = dot(dpdu, dpdu);
  const g12 = dot(dpdu, dpdv);
  const g22 = dot(dpdv, dpdv);
  const det = g11 * g22 - g12 * g12;
  if (!(Math.abs(det) > 1e-30)) return null;
  const inv = 1 / det;
  const solve = (x: V3): [number, number] => {
    const m1 = dot(x, dpdu);
    const m2 = dot(x, dpdv);
    return [(g22 * m1 - g12 * m2) * inv, (g11 * m2 - g12 * m1) * inv];
  };
  const [mu, mv] = solve(major);
  const [nu, nv] = solve(b);
  return [mu, mv, nu, nv];
}

/**
 * CPU twin of the `'taps'` lookup plan of `rtTexFetchA`: for uv axes `g` (`coneFootprintUv`) on a `width` x `height` texture, the number of trilinear taps along the longer axis
 * (`ceil(major / minor)`, at most `maxTaps`), the mip level each taps at (the level of the minor axis, or of `major / taps` when capped; at least 0) and the uv offsets of the taps
 * (`(i + 0.5) / n - 0.5` of the major axis: a box of the footprint's length). `taps` 1 with `lod` 0 when the longer axis is within one texel (a single level-0 lookup).
 */
export function anisoTapPlan(g: readonly [number, number, number, number], width: number, height: number, maxTaps = 8): { taps: number; lod: number; offsets: [number, number][] } {
  const lx = Math.hypot(g[0] * width, g[1] * height);
  const ly = Math.hypot(g[2] * width, g[3] * height);
  const pmax = Math.max(lx, ly);
  if (!(pmax > 1)) return { taps: 1, lod: 0, offsets: [[0, 0]] };
  const pmin = Math.max(Math.min(lx, ly), 1e-6);
  const n = Math.min(Math.max(Math.ceil(pmax / pmin), 1), Math.max(1, Math.floor(maxTaps)));
  const lod = Math.log2(Math.max(Math.max(pmax / n, pmin), 1));
  const major: readonly [number, number] = lx >= ly ? [g[0], g[1]] : [g[2], g[3]];
  const offsets: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const s = (i + 0.5) / n - 0.5;
    offsets.push([major[0] * s, major[1] * s]);
  }
  return { taps: n, lod, offsets };
}

/** CPU twin of `rtTexFetchA` with `'taps'` (the WGSL multiplies the same offsets, so mesh-uv axes in, mesh-uv point in; `sampleSceneTexture` applies the slot's transform to the point only: pass axes already in slot uv). */
export function sampleAnisoTaps(textures: SceneTextures, slot: number, u: number, v: number, g: readonly [number, number, number, number], maxTaps = 8): [number, number, number, number] {
  const s = textures.slots[slot] as TextureSlot;
  const bucket = textures.buckets[s.bucket] as TextureBucket;
  const plan = anisoTapPlan(g, bucket.width, bucket.height, maxTaps);
  const acc: [number, number, number, number] = [0, 0, 0, 0];
  for (const [ou, ov] of plan.offsets) {
    const t = sampleSceneTexture(textures, slot, u + ou, v + ov, plan.lod);
    for (let k = 0; k < 4; k++) acc[k] = (acc[k] as number) + (t[k] as number);
  }
  return [(acc[0] as number) / plan.taps, (acc[1] as number) / plan.taps, (acc[2] as number) / plan.taps, (acc[3] as number) / plan.taps];
}

/**
 * CPU twin of the WGSL `rtSurfaceCurvature`: the mean normal curvature of a triangle from its vertex normals, `(n_i - n_j) . (p_i - p_j) / |p_i - p_j|^2` averaged over the three
 * edges (positions and normals in the same, world, space). Exact `1 / R` on a sphere whose normals point out; half of it on a cylinder's average edge; 0 on a flat-shaded or planar
 * triangle. `frontFace` false (the ray hit the inside of the authored normals) flips the sign, so the result is positive when the VISIBLE side is convex.
 */
export function triangleMeanCurvature(p: readonly [V3, V3, V3], n: readonly [V3, V3, V3], frontFace = true): number {
  let k = 0;
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    const [pi, pj, ni, nj] = [p[i] as V3, p[j] as V3, n[i] as V3, n[j] as V3];
    const e: V3 = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
    const dn: V3 = [nj[0] - ni[0], nj[1] - ni[1], nj[2] - ni[2]];
    const l = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    if (l > 1e-30) k += (dn[0] * e[0] + dn[1] * e[1] + dn[2] * e[2]) / l;
  }
  return (frontFace ? k : -k) / 3;
}

/**
 * The spread (radians, `dwidth / dt`) a specular REFLECTION adds to a ray cone of width `w` at a surface of mean curvature `H` (positive convex): `2 H w`. Derivation (V885): across the footprint the
 * normal turns by `H s`; a mirror turns the reflected ray by twice that, by `2 H w / cos` along the plane of incidence (footprint `w / cos`) and `2 H w cos` across it, whose geometric mean is `2 H w`.
 */
export function coneCurvatureSpread(meanCurvature: number, width: number): number {
  return 2 * meanCurvature * width;
}
