/**
 * WGSL for the scene copy (prefix `rt`): the two bindings, `rtMaterial`, the light functions and the data accessors
 * `rtSurface` uses. Generated text carries no comments (the module is near the ~50 KB kernel cap; see modules.ts
 * `stripComments`): the documentation is here and in constants.ts / material.ts / lights.ts.
 *
 * Bindings (group/binding from the caller, two consecutive): `rtSceneTable: array<vec4u>`, `rtSceneData: array<u32>`.
 * With `packing: 'packed'` (P3.11) one binding instead: `rtScene: array<vec4u>` = [header | table | data] (constants.ts `SceneCopyPacking`), and the
 * generated text reaches the table as `rtScene[i + 1u]` and the data as `rtSceneWord(i)`: `rtPackSceneAccess` rewrites every `rtSceneTable[..]` /
 * `rtSceneData[..]` of a finished source, so the split text of every generator stays byte-identical to what it was before packing existed.
 *
 * Public WGSL (decoded structs have the TypeScript twins `RtMaterial`, `RtLight`, ...):
 *
 *     fn rtMaterial(id: u32) -> RtMaterial          decoded material; id >= materialCount (incl. RT_NO_MATERIAL) = default record
 *     fn rtMaterialAlpha(m: RtMaterial) -> f32       GGX alpha = specularRoughness^2
 *     fn rtLightCount() -> u32
 *     fn rtLight(index: u32) -> RtLight               emissive triangle record (kind RT_LIGHT_TRIANGLE); sun/env fields are zero
 *     fn rtSun() -> RtSun, rtHasSun() -> bool         the directional light (rtSun().index == RT_NONE when absent)
 *     fn rtEnvironment() -> RtEnvironment, rtHasEnvironment()   (mapW / mapH / mapBase / pdfNorm: the equirect map, mapW 0 = none; env-map.ts)
 *     fn rtSampleLight(u: f32) -> RtLightSample       alias-table pick over power: { index, pmf, u (the leftover, rescaled) }
 *     fn rtLightPmf(index: u32) -> f32                probability rtSampleLight picks `index`
 *     (with `lightGuide: true`, P2.35) rtSampleLight reads the guide-table CDF instead (light-guide.ts); same signature and pmf
 *     fn rtLightIndexOfHit(instance, triangle) -> u32 light index of an emissive triangle hit, RT_NONE otherwise
 *     fn rtLightPmfOfHit(instance, triangle) -> f32   the pmf of that light (0 for a plain triangle): the MIS term for a BSDF-sampled hit
 *     (with `lightTree: true`, P2.35) rtSampleLightTree(u, p) -> RtLightSample, rtLightPmfTree(index, p) -> f32: the same two with a per-point pmf (light-tree.ts)
 *     fn rtSceneInfo() -> RtSceneInfo                 counts, total power, scene radius
 *     (with `lightGrid: true`, light-grid.ts) rtSampleLightAt(u, p) and rtLightPmfAt(index, p): the point-dependent twins of rtSampleLight / rtLightPmf
 *     (with `sampling: true`) rtSampleLightLi(index, p, u) and the sun / environment helpers: see light-sample.ts
 *     (with `textures`, texture.ts)
 *       fn rtTexSample(slot, uv, lod) -> vec4f                  trilinear lookup, linear-light rgb (sRGB decoded before filtering) + alpha
 *       fn rtTexLodOf(record, uvFootprint) -> f32               level for a filter width in uv units (twin: textureLod)
 *       fn rtApplyMaterialTextures(m, uv, uvFootprint) -> RtMaterial   glTF semantics: baseColor * rgb, opacity * a, roughness * g, metalness * b, emission * rgb
 *       fn rtApplyNormalMap(n, tangent, texel) -> vec3f         tangent-space normal map (glTF: +Y up) around the shading normal
 */
import { EXT_TEXTURE_FIELDS, EXT_TEXTURE_VEC4S, INSTANCE_LIGHT, LIGHT_FLAG, LIGHT_KIND, LIGHT_MAP_MODE, LIGHT_RECORD_VEC4S, PACKED_HEADER, PACKED_TABLE_BASE_VEC4S, SCENE_HEADER_VEC4S, SCENE_NONE, DEFAULT_SCENE_PACKING, parseScenePacking, sceneCopyStorageBuffers, scenePackingIsPacked, SHARED_TABLE_BASE_VEC4S, type SceneCopyBinding, type SceneCopyPacking } from './constants.ts';
import { MATERIAL_FLAG, MATERIAL_RECORD_VEC4S } from './material.ts';
import { rtLightSampleWgsl, type LightSampleWgslOptions } from './light-sample.ts';
import { rtLightGridWgsl } from './light-grid.ts';
import { rtLightTreeWgsl } from './light-tree.ts';
import { SURFACE_TABLE } from '../trace/constants.ts';
import { TEXTURE_RECORD_VEC4S, TEXTURE_RECORD_VEC4S_XF, type TextureLayout } from './texture.ts';

export interface SceneWgslOptions {
  group: number;
  firstBinding: number;
  /** Emit `rtMaterial`. Default true. */
  materials?: boolean;
  /** Emit the light functions. Default true. */
  lights?: boolean;
  /** Also emit the light point sampling (`light-sample.ts`: `rtSampleLightLi` and friends). Needs `lights`. Default false (kernel size). */
  sampling?: boolean | LightSampleWgslOptions;
  /** With `sampling`: compile point and spot lights (a scene copy with `SCENE_FLAG.punctual`, `SceneCopy.punctual`). Default false: the kernel text is unchanged. */
  punctual?: boolean;
  /** Emit the light grid functions (R5, light-grid.ts: `rtSampleLightAt`, `rtLightPmfAt`). Needs `lights` and a scene copy built with `lightSelection: 'grid'`. Default false: every other kernel keeps its text. */
  lightGrid?: boolean;
  /** `rtSampleLight` reads the scene copy's guide table (`lightSampler: 'guide'`, light-guide.ts, P2.35) instead of the alias table. Same pmf, same signature. Exclusive with `lightGrid` / `lightTree`. Default false. */
  lightGuide?: boolean;
  /** Emit the texture arrays and lookups (needs `materials`). Bindings follow the buffers (two, or one packed): textures, then samplers (`rtSceneCopyLayoutEntries`). */
  textures?: TextureLayout | null;
  /** Anisotropic texture lookups (tex-lod, V885-V889; needs `textures`, and `uvJacobian` surfaces): `'grad'` = `textureSampleGrad` (hardware anisotropy when the sampler has `maxAnisotropy`), `'taps'` = trilinear taps along the footprint's major axis (at most `texAnisoMax`, default 8). Default off. */
  texAniso?: 'grad' | 'taps';
  texAnisoMax?: number;
  /** Also emit the light tree walk (`light-tree.ts`: `rtSampleLightTree(u, p)`, `rtLightPmfTree(index, p)`; P2.35). Needs `lights`; the scene copy must be built with `lightSelection: 'tree'`. Default false. */
  lightTree?: boolean;
  /** `split`: `rtSceneTable` + `rtSceneData`; `packed` (default `DEFAULT_SCENE_PACKING`, D32): one `rtScene` binding; `shared` (issue #36): no binding of its own, the text reads the walk's `rtShared` buffer (declared with the walk, `walkPacking: 'shared'`). */
  packing?: SceneCopyBinding;
}

/** Bindings the scene copy's buffers take (2 split, 1 packed, `1 + chunks` with chunked data): textures start after them. */
export function rtSceneBufferBindings(packing: SceneCopyBinding = DEFAULT_SCENE_PACKING): number {
  return sceneCopyStorageBuffers(packing);
}

/**
 * Rewrites a WGSL source written against the split bindings so it reads the packed buffer: `rtSceneTable[e]` -> `rtScene[e + 1u]` (the table starts
 * after the header vec4), `rtSceneData[e]` -> `rtSceneWord(e)`. Nested brackets are handled; an index with an operator that binds weaker than `+` is
 * parenthesised. Idempotent (the output has neither name). Does not touch the binding declarations: `rtSceneBindingsWgsl` emits those per packing.
 * With `target: 'shared'` (issue #36) the table is read from `rtShared[e + 2u]` instead (the walk's buffer holds the scene copy after a 2-vec4 header; the
 * module declares `rtShared`): use it for your own text pasted next to a `walkPacking: 'shared'` module. The data stays `rtSceneWord(e)` either way.
 */
export function rtPackSceneAccess(source: string, target: 'packed' | 'shared' = 'packed'): string {
  return rewriteSceneAccess(source, true, target);
}

/**
 * Chunked data with the table still in `rtSceneTable` (`split:KxN`): only `rtSceneData[e]` -> `rtSceneWord(e)` (the chunk pick, declared by `rtSceneBindingsWgsl`).
 * Idempotent; the table accesses stay.
 */
export function rtChunkSceneData(source: string): string {
  return rewriteSceneAccess(source, false);
}

/**
 * Points a source written against the split bindings at `packing`: unchanged for `split`, `rtPackSceneAccess` for a packed table (chunked or not),
 * `rtChunkSceneData` for `split:KxN`. Every place that appends generated text to a finished scene module goes through this.
 */
export function rtApplyScenePacking(source: string, packing: SceneCopyBinding = DEFAULT_SCENE_PACKING): string {
  if (packing === 'shared') return rtPackSceneAccess(source, 'shared');
  if (scenePackingIsPacked(packing)) return rtPackSceneAccess(source);
  return packing === 'split' ? source : rtChunkSceneData(source);
}

function rewriteSceneAccess(source: string, tables: boolean, target: 'packed' | 'shared' = 'packed'): string {
  const name = target === 'shared' ? 'rtShared' : 'rtScene';
  const base = target === 'shared' ? SHARED_TABLE_BASE_VEC4S : PACKED_TABLE_BASE_VEC4S;
  const re = /rtScene(Table|Data)\[/g;
  const convert = (text: string): string => {
    let out = '';
    let last = 0;
    re.lastIndex = 0;
    for (let m = re.exec(text); m; m = re.exec(text)) {
      const open = m.index + m[0].length;
      let depth = 1;
      let close = open;
      for (; close < text.length && depth > 0; close++) {
        const c = text[close];
        if (c === '[') depth++;
        else if (c === ']') depth--;
      }
      if (depth !== 0) throw new Error('rtPackSceneAccess: unbalanced bracket after ' + m[0]);
      const inner = convert(text.slice(open, close - 1));
      out += text.slice(last, m.index);
      if (m[1] === 'Data') out += `rtSceneWord(${inner})`;
      else if (!tables) out += `rtSceneTable[${inner}]`;
      else if (/^\d+u?$/.test(inner.trim())) out += `${name}[${parseInt(inner, 10) + base}u]`;
      else out += `${name}[${weakerThanAdd(inner) ? `(${inner})` : inner} + ${base}u]`;
      last = close;
      re.lastIndex = close;
    }
    return out + text.slice(last);
  };
  return convert(source);
}

/** `weakerThanAdd` for other generators that rewrite index expressions (the packed walk, trace/walk-packing.ts). */
export function rtIndexWeakerThanAdd(expr: string): boolean {
  return weakerThanAdd(expr);
}

/** True when the expression has a top-level (outside parentheses and brackets) operator that binds weaker than `+`. */
function weakerThanAdd(expr: string): boolean {
  let depth = 0;
  for (let i = 0; i < expr.length; i++) {
    const c = expr[i] as string;
    if (c === '(' || c === '[') depth++;
    else if (c === ')' || c === ']') depth--;
    else if (depth === 0 && (c === '&' || c === '|' || c === '^' || c === '<' || c === '>' || c === '=' || c === '!' || c === '?')) return true;
  }
  return false;
}

const hex = (value: number): string => `0x${value.toString(16)}u`;

/** The bindings and the generic accessors (always emitted). */
export function rtSceneBindingsWgsl(o: SceneWgslOptions): string {
  const packing = o.packing ?? DEFAULT_SCENE_PACKING;
  const sharedBuf = packing === 'shared';
  const packed = !sharedBuf && scenePackingIsPacked(packing);
  const { chunks, chunkWordsLog2 } = sharedBuf ? { chunks: 0, chunkWordsLog2: 0 } : parseScenePacking(packing);
  let declarations: string;
  if (sharedBuf) {
    declarations = `fn rtSceneWord(i: u32) -> u32 {
    return rtShared[rtShared[1][${PACKED_HEADER.dataBase}] + (i >> 2u)][i & 3u];
}`;
  } else if (chunks > 0) {
    // Chunked data (P1.4e): word `i` lives in chunk `i >> log2` at `i & mask`, one binding per chunk (WGSL has no binding arrays). The packed table buffer holds header + table only.
    const decls = Array.from({ length: chunks }, (_, c) => `@group(${o.group}) @binding(${o.firstBinding + 1 + c}) var<storage, read> rtSceneData${c}: array<u32>;`).join('\n');
    const cases = Array.from({ length: chunks - 1 }, (_, c) => `        case ${c}u: {\n            return rtSceneData${c}[o];\n        }`).join('\n');
    const word = chunks === 1
      ? `fn rtSceneWord(i: u32) -> u32 {\n    return rtSceneData0[i];\n}`
      : `fn rtSceneWord(i: u32) -> u32 {\n    let o = i & ${hex(2 ** chunkWordsLog2 - 1)};\n    switch (i >> ${chunkWordsLog2}u) {\n${cases}\n        default: {\n            return rtSceneData${chunks - 1}[o];\n        }\n    }\n}`;
    declarations = `${packed ? `@group(${o.group}) @binding(${o.firstBinding}) var<storage, read> rtScene: array<vec4u>;` : `@group(${o.group}) @binding(${o.firstBinding}) var<storage, read> rtSceneTable: array<vec4u>;`}
${decls}
${word}`;
  } else {
    declarations = packed
      ? `@group(${o.group}) @binding(${o.firstBinding}) var<storage, read> rtScene: array<vec4u>;
fn rtSceneWord(i: u32) -> u32 {
    return rtScene[rtScene[0][${PACKED_HEADER.dataBase}] + (i >> 2u)][i & 3u];
}`
      : `@group(${o.group}) @binding(${o.firstBinding}) var<storage, read> rtSceneTable: array<vec4u>;
@group(${o.group}) @binding(${o.firstBinding + 1}) var<storage, read> rtSceneData: array<u32>;`;
  }
  return /* wgsl */ `
const RT_NONE: u32 = ${hex(SCENE_NONE)};
${declarations}
struct RtSceneInfo {
    instanceSlots: u32,
    materialCount: u32,
    lightCount: u32,
    triangleLightCount: u32,
    totalPower: f32,
    sceneRadius: f32,
}
fn rtSceneInfo() -> RtSceneInfo {
    let h1 = rtSceneTable[1];
    let h2 = rtSceneTable[2];
    let h3 = rtSceneTable[3];
    return RtSceneInfo(rtSceneTable[0].x, h1.x, h1.z, h2.x, bitcast<f32>(h3.x), bitcast<f32>(h3.y));
}
`;
}

/**
 * `ext` (P1.4c5, `TextureLayout.ext`): the struct also carries the extension texture slots (`EXT_TEXTURE_FIELDS`) and `rtMaterial` reads them from the
 * extension table behind the texture records. Off, the text is byte-identical to before.
 */
/** `ext`: the extension texture table (P1.4c5); `transforms`: texture slot records carry a uv transform (three vec4u each, P1.4c1), which moves the extension table. */
export function rtMaterialWgsl(o: { ext?: boolean; transforms?: boolean } = {}): string {
  const ext = o.ext === true;
  const texStride = o.transforms ? TEXTURE_RECORD_VEC4S_XF : TEXTURE_RECORD_VEC4S;
  const f = (v: string) => `bitcast<f32>(${v})`;
  return /* wgsl */ `
const RT_UNORM16_SCALE: f32 = ${Math.fround(1 / 65535)};
const RT_MATERIAL_THIN_WALLED: u32 = ${hex(MATERIAL_FLAG.thinWalled)};
const RT_MATERIAL_CONDUCTOR_ETA_K: u32 = ${hex(MATERIAL_FLAG.conductorEtaK)};
const RT_MATERIAL_EMISSION_TWO_SIDED: u32 = ${hex(MATERIAL_FLAG.emissionTwoSided)};
const RT_MATERIAL_DOUBLE_SIDED: u32 = ${hex(MATERIAL_FLAG.doubleSided)};
const RT_ALPHA_OPAQUE: u32 = 0u;
const RT_ALPHA_MASK: u32 = 1u;
const RT_ALPHA_BLEND: u32 = 2u;
const RT_TEXTURE_NONE: u32 = 0xffffu;

struct RtMaterial {
    baseColor: vec3f,
    baseWeight: f32,
    metalness: f32,
    specularRoughness: f32,
    specularWeight: f32,
    specularColor: vec3f,
    ior: f32,
    specularAnisotropy: f32,
    anisotropyRotation: f32,
    conductorEta: vec3f,
    conductorK: vec3f,
    transmissionWeight: f32,
    transmissionColor: vec3f,
    transmissionDepth: f32,
    coatWeight: f32,
    coatColor: vec3f,
    coatRoughness: f32,
    coatIor: f32,
    sheenWeight: f32,
    sheenColor: vec3f,
    sheenRoughness: f32,
    emissionColor: vec3f,
    emissionLuminance: f32,
    opacity: f32,
    alphaCutoff: f32,
    alphaMode: u32,
    thinWalled: bool,
    conductorEtaK: bool,
    emissionTwoSided: bool,
    doubleSided: bool,
    baseColorTexture: u32,
    roughnessMetalTexture: u32,
    normalTexture: u32,
    emissionTexture: u32,${ext ? '\n' + EXT_TEXTURE_FIELDS.map((n) => `    ${n}: u32,`).join('\n') : ''}
}

fn rtLo(w: u32) -> f32 {
    return f32(w & 0xffffu) * RT_UNORM16_SCALE;
}
fn rtHi(w: u32) -> f32 {
    return f32(w >> 16u) * RT_UNORM16_SCALE;
}

fn rtMaterialAt(base: u32) -> RtMaterial {
    let r0 = rtSceneTable[base];
    let r1 = rtSceneTable[base + 1u];
    let r2 = rtSceneTable[base + 2u];
    let r3 = rtSceneTable[base + 3u];
    let r4 = rtSceneTable[base + 4u];
    let r5 = rtSceneTable[base + 5u];
    let r6 = rtSceneTable[base + 6u];
    let r7 = rtSceneTable[base + 7u];
    var m: RtMaterial;
    m.baseColor = bitcast<vec3f>(r0.xyz);
    m.ior = ${f('r0.w')};
    m.emissionColor = bitcast<vec3f>(r1.xyz);
    m.emissionLuminance = ${f('r1.w')};
    m.transmissionDepth = ${f('r2.x')};
    m.coatIor = ${f('r2.y')};
    let flags = r2.z;
    m.alphaMode = flags & 3u;
    m.thinWalled = (flags & RT_MATERIAL_THIN_WALLED) != 0u;
    m.conductorEtaK = (flags & RT_MATERIAL_CONDUCTOR_ETA_K) != 0u;
    m.emissionTwoSided = (flags & RT_MATERIAL_EMISSION_TWO_SIDED) != 0u;
    m.doubleSided = (flags & RT_MATERIAL_DOUBLE_SIDED) != 0u;
    m.baseColorTexture = r2.w & 0xffffu;
    m.roughnessMetalTexture = r2.w >> 16u;
    m.normalTexture = r3.x & 0xffffu;
    m.emissionTexture = r3.x >> 16u;
    let eta01 = unpack2x16float(r3.y);
    let ek = unpack2x16float(r3.z);
    let k12 = unpack2x16float(r3.w);
    m.conductorEta = vec3f(eta01.x, eta01.y, ek.x);
    m.conductorK = vec3f(ek.y, k12.x, k12.y);
    m.baseWeight = rtLo(r4.x);
    m.metalness = rtHi(r4.x);
    m.specularRoughness = rtLo(r4.y);
    m.specularWeight = rtHi(r4.y);
    m.specularColor = vec3f(rtLo(r4.z), rtHi(r4.z), rtLo(r4.w));
    m.specularAnisotropy = rtHi(r4.w);
    m.anisotropyRotation = rtLo(r5.x);
    m.transmissionWeight = rtHi(r5.x);
    m.transmissionColor = vec3f(rtLo(r5.y), rtHi(r5.y), rtLo(r5.z));
    m.coatWeight = rtHi(r5.z);
    m.coatRoughness = rtLo(r5.w);
    m.coatColor = vec3f(rtHi(r5.w), rtLo(r6.x), rtHi(r6.x));
    m.sheenWeight = rtLo(r6.y);
    m.sheenRoughness = rtHi(r6.y);
    m.sheenColor = vec3f(rtLo(r6.z), rtHi(r6.z), rtLo(r6.w));
    m.opacity = rtHi(r6.w);
    m.alphaCutoff = rtLo(r7.x);
    return m;
}

fn rtMaterial(id: u32) -> RtMaterial {
    let h1 = rtSceneTable[1];
    let slot = select(h1.x, id, id < h1.x);
${ext ? `    var m = rtMaterialAt(h1.y + slot * ${MATERIAL_RECORD_VEC4S}u);
    let e = rtSceneTable[rtSceneTable[3].z + rtSceneTable[3].w${texStride === 1 ? '' : ` * ${texStride}u`} + slot * ${EXT_TEXTURE_VEC4S}u];
${EXT_TEXTURE_FIELDS.map((n, i) => `    m.${n} = ${i & 1 ? `e.${'xyzw'[i >> 1]} >> 16u` : `e.${'xyzw'[i >> 1]} & 0xffffu`};`).join('\n')}
    return m;` : `    return rtMaterialAt(h1.y + slot * ${MATERIAL_RECORD_VEC4S}u);`}
}

fn rtMaterialAlpha(m: RtMaterial) -> f32 {
    return m.specularRoughness * m.specularRoughness;
}
`;
}

export function rtLightsWgsl(guide = false): string {
  return /* wgsl */ `
const RT_LIGHT_TRIANGLE: u32 = ${LIGHT_KIND.triangle}u;
const RT_LIGHT_SUN: u32 = ${LIGHT_KIND.sun}u;
const RT_LIGHT_ENVIRONMENT: u32 = ${LIGHT_KIND.environment}u;
const RT_LIGHT_TWO_SIDED: u32 = ${LIGHT_FLAG.twoSided}u;
const RT_LIGHT_MAP_DENSE: u32 = ${LIGHT_MAP_MODE.dense}u;
const RT_LIGHT_MAP_TABLE: u32 = ${LIGHT_MAP_MODE.map}u;

struct RtLight {
    kind: u32,
    position: vec3f,
    edge1: vec3f,
    edge2: vec3f,
    normal: vec3f,
    area: f32,
    pmf: f32,
    radiance: vec3f,
    material: u32,
    instance: u32,
    triangle: u32,
    twoSided: bool,
}

struct RtSun {
    index: u32,
    direction: vec3f,
    angularRadius: f32,
    cosAngularRadius: f32,
    solidAngle: f32,
    irradiance: vec3f,
    pmf: f32,
}

struct RtEnvironment {
    index: u32,
    radiance: vec3f,
    scale: f32,
    rotationY: f32,
    mapSlot: u32,
    mapBase: u32,
    mapW: u32,
    mapH: u32,
    pdfNorm: f32,
    pmf: f32,
}

struct RtLightSample {
    index: u32,
    pmf: f32,
    u: f32,
}

fn rtLightCount() -> u32 {
    return rtSceneTable[1].z;
}

fn rtLightBase(index: u32) -> u32 {
    return rtSceneTable[1].w + index * ${LIGHT_RECORD_VEC4S}u;
}

fn rtLightPmf(index: u32) -> f32 {
    return bitcast<f32>(rtSceneTable[rtLightBase(index) + 2u].w);
}

fn rtLight(index: u32) -> RtLight {
    let b = rtLightBase(index);
    let r0 = rtSceneTable[b];
    let r1 = rtSceneTable[b + 1u];
    let r2 = rtSceneTable[b + 2u];
    let r3 = rtSceneTable[b + 3u];
    let r4 = rtSceneTable[b + 4u];
    let r5 = rtSceneTable[b + 5u];
    var l: RtLight;
    l.kind = r0.w;
    l.position = bitcast<vec3f>(r0.xyz);
    l.edge1 = bitcast<vec3f>(r1.xyz);
    l.area = bitcast<f32>(r1.w);
    l.edge2 = bitcast<vec3f>(r2.xyz);
    l.pmf = bitcast<f32>(r2.w);
    l.normal = bitcast<vec3f>(r3.xyz);
    l.material = r3.w;
    l.radiance = bitcast<vec3f>(r4.xyz);
    l.instance = r4.w;
    l.triangle = r5.x;
    l.twoSided = (r5.y & RT_LIGHT_TWO_SIDED) != 0u;
    return l;
}

fn rtHasSun() -> bool {
    return rtSceneTable[2].y != RT_NONE;
}

fn rtSun() -> RtSun {
    var s: RtSun;
    s.index = rtSceneTable[2].y;
    if (s.index == RT_NONE) {
        s.direction = vec3f(0.0, 1.0, 0.0);
        return s;
    }
    let b = rtLightBase(s.index);
    let r0 = rtSceneTable[b];
    let r1 = rtSceneTable[b + 1u];
    let r2 = rtSceneTable[b + 2u];
    let r4 = rtSceneTable[b + 4u];
    s.direction = bitcast<vec3f>(r0.xyz);
    s.angularRadius = bitcast<f32>(r1.x);
    s.cosAngularRadius = bitcast<f32>(r1.y);
    s.solidAngle = bitcast<f32>(r1.z);
    s.irradiance = bitcast<vec3f>(r4.xyz);
    s.pmf = bitcast<f32>(r2.w);
    return s;
}

fn rtHasEnvironment() -> bool {
    return rtSceneTable[2].z != RT_NONE;
}

fn rtEnvironment() -> RtEnvironment {
    var e: RtEnvironment;
    e.index = rtSceneTable[2].z;
    if (e.index == RT_NONE) {
        e.mapSlot = RT_NONE;
        return e;
    }
    let b = rtLightBase(e.index);
    let r1 = rtSceneTable[b + 1u];
    let r2 = rtSceneTable[b + 2u];
    let r3 = rtSceneTable[b + 3u];
    let r4 = rtSceneTable[b + 4u];
    e.radiance = bitcast<vec3f>(r4.xyz);
    e.scale = bitcast<f32>(r1.x);
    e.rotationY = bitcast<f32>(r1.y);
    e.mapSlot = r3.w;
    e.mapBase = r2.x;
    e.mapW = r2.y & 0xffffu;
    e.mapH = r2.y >> 16u;
    e.pdfNorm = bitcast<f32>(r2.z);
    e.pmf = bitcast<f32>(r2.w);
    return e;
}

${guide ? `fn rtGuideCdf(base: u32, i: u32) -> f32 {
    return bitcast<f32>(rtSceneTable[base + (i >> 2u)][i & 3u]);
}

fn rtSampleLight(u: f32) -> RtLightSample {
    let n = rtSceneTable[1].z;
    if (n == 0u) {
        return RtLightSample(RT_NONE, 0.0, u);
    }
    let gm = rtSceneTable[rtSceneTable[1].w + n * ${LIGHT_RECORD_VEC4S}u];
    let k = gm.z;
    let bucket = min(u32(u * f32(k)), k - 1u);
    var i = rtSceneTable[gm.y + (bucket >> 2u)][bucket & 3u];
    for (var s = 0u; s < 0xffffffffu; s++) {
        if (i + 1u >= n || rtGuideCdf(gm.x, i) > u) {
            break;
        }
        i++;
    }
    let lo = select(0.0, rtGuideCdf(gm.x, i - 1u), i > 0u);
    let hi = rtGuideCdf(gm.x, i);
    let remap = clamp((u - lo) / max(hi - lo, 1.0e-30), 0.0, 0.99999994);
    return RtLightSample(i, rtLightPmf(i), remap);
}

` : `fn rtSampleLight(u: f32) -> RtLightSample {
    let n = rtSceneTable[1].z;
    if (n == 0u) {
        return RtLightSample(RT_NONE, 0.0, u);
    }
    let x = u * f32(n);
    let i = min(u32(x), n - 1u);
    let frac = clamp(x - f32(i), 0.0, 0.99999994);
    let entry = rtSceneTable[rtLightBase(i) + 5u];
    let prob = bitcast<f32>(entry.z);
    let keep = frac < prob;
    let pick = select(entry.w, i, keep);
    let remap = select((frac - prob) / (1.0 - prob), frac / prob, keep);
    return RtLightSample(pick, rtLightPmf(pick), min(remap, 0.99999994));
}

`}fn rtLightIndexOfHit(instance: u32, triangle: u32) -> u32 {
    if (instance >= rtSceneTable[0].x) {
        return RT_NONE;
    }
    let record = ${SCENE_HEADER_VEC4S}u + instance * ${SURFACE_TABLE.INSTANCE_VEC4S}u;
    let mrow = rtSceneTable[record + ${SURFACE_TABLE.INSTANCE_META}u];
    if (mrow.z == RT_LIGHT_MAP_DENSE) {
        return mrow.w + triangle;
    }
    if (mrow.z == RT_LIGHT_MAP_TABLE) {
        return rtSceneData[rtSceneTable[record + ${INSTANCE_LIGHT.spareVec4}u].x + triangle];
    }
    return RT_NONE;
}

fn rtLightPmfOfHit(instance: u32, triangle: u32) -> f32 {
    let index = rtLightIndexOfHit(instance, triangle);
    if (index == RT_NONE) {
        return 0.0;
    }
    return rtLightPmf(index);
}
`;
}

/** WGSL `enable` line of a `table` texture layout (`enable chromium_experimental_resource_table;` for Chrome's prefixed feature). Callers put it first. */
export function rtTextureTableEnable(featureName: string | undefined): string {
  return featureName?.startsWith('chromium-experimental') ? 'enable chromium_experimental_resource_table;' : 'enable resource_table;';
}

/** P1.4c5: the extension maps, glTF channels (see `EXT_TEXTURE_FIELDS`). */
const EXT_APPLY = [
  ['transmissionTexture', 'transmissionWeight', 'm.transmissionWeight * t.r'],
  ['coatTexture', 'coatWeight', 'm.coatWeight * t.r'],
  ['coatRoughnessTexture', 'coatRoughness', 'm.coatRoughness * t.g'],
  ['specularWeightTexture', 'specularWeight', 'm.specularWeight * t.a'],
  ['specularColorTexture', 'specularColor', 'm.specularColor * t.rgb'],
  ['sheenColorTexture', 'sheenColor', 'm.sheenColor * t.rgb'],
  ['sheenRoughnessTexture', 'sheenRoughness', 'm.sheenRoughness * t.a'],
]
  .map(
    ([slot, field, value]) => `
    if (m.${slot} != RT_TEXTURE_NONE) {
        let r = rtTexRecord(m.${slot});
        let t = rtTexSampleRecord(r, uv, rtTexLodOf(r, footprint));
        o.${field} = ${value};
    }`,
  )
  .join('');

/**
 * The texture arrays, their samplers and the lookups. `arrays`: one `texture_2d_array` + sampler pair per bucket; `rtTexSample` switches on
 * the slot's bucket. `table` (P1.4c2): no bindings; the bucket indexes a resource table (`getResource`), its sampler sits `buckets` entries later.
 * `table` with native sizes (P1.4c2c): the record's x / y are the texture's and its sampler's table indices, the texture a `texture_2d`.
 * The `table` text needs the resource-table `enable` line first (`rtModuleWgsl` adds it).
 */
export function rtTexturesWgsl(o: { group: number; firstBinding: number; layout: TextureLayout; packing?: SceneCopyBinding; aniso?: 'grad' | 'taps'; anisoMax?: number }): string {
  const n = o.layout.buckets.length;
  const first = o.firstBinding + rtSceneBufferBindings(o.packing);
  const decls: string[] = [];
  // `mk('textureSampleLevel', 'lod')` is the single-tap lookup; `mk('textureSampleGrad', 'g.xy, g.zw')` the hardware-anisotropic one (tex-lod).
  const mk = (fn: string, extra: string): string => {
    if (o.layout.binding === 'table' && o.layout.tableSizes === 'native') {
      // P1.4c2c: one 2D texture per slot at its own size; the record holds the texture's and its sampler's table indices (the kernel text does not depend on the count).
      return `    return ${fn}(getResource<texture_2d<f32>>(r.x), getResource<sampler>(r.y), uv, ${extra});`;
    }
    if (o.layout.binding === 'table') {
      // A `getResource` of the wrong type returns a default resource (no error): every bucket is inserted as a '2d-array' view, even with one layer.
      return `    return ${fn}(getResource<texture_2d_array<f32>>(r.x), getResource<sampler>(${n}u + r.x), uv, i32(r.y), ${extra});`;
    }
    const cases = Array.from({ length: n }, (_, i) => `        case ${i}u: {\n            return ${fn}(rtTex${i}, rtSmp${i}, uv, layer, ${extra});\n        }`).join('\n');
    return `    let layer = i32(r.y);
    switch (r.x) {
${cases}
        default: {
            return vec4f(1.0);
        }
    }`;
  };
  if (o.layout.binding !== 'table') {
    for (let i = 0; i < n; i++) decls.push(`@group(${o.group}) @binding(${first + i}) var rtTex${i}: texture_2d_array<f32>;`);
    for (let i = 0; i < n; i++) decls.push(`@group(${o.group}) @binding(${first + n + i}) var rtSmp${i}: sampler;`);
  }
  const lookup = mk('textureSampleLevel', 'lod');
  // P1.4c1: with uv transforms a slot is three vec4u (base record, then the 2x3 matrix, then (m4 m5, magnification, flags)); `rtTexRecord` returns the base record
  // with the table index of the matrix in `.w` (the mip count, which no shader code reads), so every caller keeps passing the record it got.
  const xf = !!o.layout.transforms;
  // P1.4c1 second uv set: the record's last word carries bit 31 (read uv set 1) and bit 30 (a normal map read from it); with transforms `rtTexRecord` keeps them next
  // to the table index (`widx` masks them off). The set-1 uv and the footprint ratio come from `rtSurface` (the `rtUv1` / `rtUv1Frame` privates it writes at every
  // decoded hit: the callers already pass that hit's surface, so no call site changes), declared here because the lookups read them.
  const sets = !!o.layout.uvSets;
  const widx = sets ? '(r.w & 0x3fffffffu)' : 'r.w';
  const widx1 = sets ? '(r.w & 0x3fffffffu) + 1u' : 'r.w + 1u';
  const recordFn = xf
    ? `fn rtTexRecord(slot: u32) -> vec4u {
    let i = rtSceneTable[3].z + slot * 3u;
    var r = rtSceneTable[i];
    r.w = ${sets ? '(i + 1u) | (r.w & 0xc0000000u)' : 'i + 1u'};
    return r;
}

fn rtTexUv(r: vec4u, uv: vec2f) -> vec2f {
    let a = bitcast<vec4f>(rtSceneTable[${widx}]);
    let b = bitcast<vec4f>(rtSceneTable[${widx1}]);
    return vec2f(a.x * uv.x + a.y * uv.y + a.z, a.w * uv.x + b.x * uv.y + b.y);
}`
    : `fn rtTexRecord(slot: u32) -> vec4u {
    return rtSceneTable[rtSceneTable[3].z + slot];
}`;
  const xfNormal = `    let b = rtSceneTable[${widx1}];
    let a = bitcast<vec4f>(rtSceneTable[${widx}]);
    if ((b.w & 1u) != 0u) {
        // A normal map read through a uv transform: turn (x, y) into the mesh's tangent frame (rtTexNormalXf in texture.ts, normalMapFrameMatrix).
        let bf = bitcast<vec4f>(b);
        let det = a.x * bf.x - a.y * a.w;
        let sg = select(1.0, -1.0, det < 0.0);
        let lt = length(vec2f(bf.x, a.w));
        let lb = length(vec2f(a.y, a.x));
        if (abs(det) > 1.0e-20 && lt > 0.0 && lb > 0.0) {
            let x = t.x * 2.0 - 1.0;
            let y = t.y * 2.0 - 1.0;
            t.x = 0.5 * (sg * (bf.x * x / lt + a.y * y / lb)) + 0.5;
            t.y = 0.5 * (sg * (a.w * x / lt + a.x * y / lb)) + 0.5;
        }
    }
`;
  const set1Normal = `    if ((r.w & 0x40000000u) != 0u) {
        // A normal map read from the second uv set: turn (x, y) from set 1's tangent frame into set 0's (uvFrameMatrix in texture.ts, rtUvFrame in rtSurface).
        let x = t.x * 2.0 - 1.0;
        let y = t.y * 2.0 - 1.0;
        t.x = 0.5 * (rtUv1Frame.x * x + rtUv1Frame.y * y) + 0.5;
        t.y = 0.5 * (rtUv1Frame.z * x + rtUv1Frame.w * y) + 0.5;
    }
`;
  let sampleFn: string;
  const aniso = o.aniso;
  if (aniso) {
    // tex-lod (V885-V889): an elliptical footprint. `rtTexGrad` = (major, minor) uv-space axes of the current hit's footprint (`rtTexSetFootprint`, called where the
    // cone width is known; zero = none). `lod` (the isotropic level of the same footprint) <= 0 marks a level-0 lookup (a footprint within a texel, or the cutout test at fp 0):
    // plain single tap, as without the option.
    const gradFn = `fn rtTexFetchGrad(r: vec4u, uv: vec2f, g: vec4f) -> vec4f {
${mk('textureSampleGrad', 'g.xy, g.zw')}
}

fn rtTexFetchA(r: vec4u, uv: vec2f, lod: f32, g: vec4f) -> vec4f {
    if (lod <= 0.0 || dot(g, g) == 0.0) {
        return rtTexFetch(r, uv, lod);
    }
    return rtTexFetchGrad(r, uv, g);
}`;
    const tapMax = Math.max(1, Math.min(32, Math.floor(o.anisoMax ?? 8)));
    const tapsFn = `fn rtTexFetchA(r: vec4u, uv: vec2f, lod: f32, g: vec4f) -> vec4f {
    let wh = vec2f(f32(r.z & 0xffffu), f32(r.z >> 16u));
    let lx = length(g.xy * wh);
    let ly = length(g.zw * wh);
    let pmax = max(lx, ly);
    if (lod <= 0.0) {
        return rtTexFetch(r, uv, lod);
    }
    if (!(pmax > 1.0)) {
        return rtTexFetch(r, uv, 0.0);
    }
    let pmin = max(min(lx, ly), 1.0e-6);
    let n = clamp(ceil(pmax / pmin), 1.0, ${tapMax}.0);
    let l = log2(max(max(pmax / n, pmin), 1.0));
    let major = select(g.zw, g.xy, lx >= ly);
    let count = u32(n);
    var acc = vec4f(0.0);
    for (var i = 0u; i < ${tapMax}u; i++) {
        if (i >= count) {
            break;
        }
        acc += rtTexFetch(r, uv + major * ((f32(i) + 0.5) / n - 0.5), l);
    }
    return acc / n;
}`;
    const setUv = sets ? `    var uv = select(uvMesh, rtUv1.xy, (r.w & 0x80000000u) != 0u);\n    var g = select(rtTexGrad, rtTexGrad * rtUv1.z, (r.w & 0x80000000u) != 0u);\n` : `    var uv = uvMesh;\n    var g = rtTexGrad;\n`;
    const gradXf = xf ? `fn rtTexGradXf(r: vec4u, g: vec4f) -> vec4f {
    let a = bitcast<vec4f>(rtSceneTable[${widx}]);
    let b = bitcast<vec4f>(rtSceneTable[${widx1}]);
    return vec4f(a.x * g.x + a.y * g.y, a.w * g.x + b.x * g.y, a.x * g.z + a.y * g.w, a.w * g.z + b.x * g.w);
}

` : '';
    sampleFn = `${sets ? 'var<private> rtUv1: vec4f;\nvar<private> rtUv1Frame: vec4f;\n' : ''}var<private> rtTexGrad: vec4f;

fn rtTexFetch(r: vec4u, uv: vec2f, lod: f32) -> vec4f {
${lookup}
}

${aniso === 'grad' ? gradFn : tapsFn}

${gradXf}fn rtTexSampleRecord(r: vec4u, uvMesh: vec2f, lod: f32) -> vec4f {
${setUv}${xf ? '    uv = rtTexUv(r, uv);\n    g = rtTexGradXf(r, g);\n' : ''}    var t = rtTexFetchA(r, uv, lod, g);
${xf ? xfNormal : ''}${sets ? set1Normal : ''}    return t;
}

// The footprint of a ray cone of width w (metres, across the ray) at a hit with geometric normal n and ray direction d: an ellipse with the minor axis w across the
// ray's trace on the surface and the major one w / |cos| along it (Akenine-Moller et al. 2021). The two axes go through the inverse of the triangle's uv map
// (dpdu, dpdv: world, in the triangle's plane); twin: coneFootprintUv in scene/texture.ts. A degenerate uv map leaves the footprint empty (isotropic lookup).
fn rtTexSetFootprint(w: f32, n: vec3f, d: vec3f, dpdu: vec3f, dpdv: vec3f) {
    let nd = dot(n, d);
    var a = d - n * nd;
    let al = dot(a, a);
    if (al > 1.0e-12) {
        a = a * inverseSqrt(al);
    } else {
        a = normalize(dpdu);
    }
    let axisMajor = a * (w / max(abs(nd), 0.001));
    let axisMinor = cross(n, a) * w;
    let g11 = dot(dpdu, dpdu);
    let g12 = dot(dpdu, dpdv);
    let g22 = dot(dpdv, dpdv);
    let det = g11 * g22 - g12 * g12;
    if (!(abs(det) > 1.0e-30)) {
        rtTexGrad = vec4f(0.0);
        return;
    }
    let inv = 1.0 / det;
    let m1 = vec2f(dot(axisMajor, dpdu), dot(axisMajor, dpdv));
    let m2 = vec2f(dot(axisMinor, dpdu), dot(axisMinor, dpdv));
    rtTexGrad = vec4f((g22 * m1.x - g12 * m1.y) * inv, (g11 * m1.y - g12 * m1.x) * inv, (g22 * m2.x - g12 * m2.y) * inv, (g11 * m2.y - g12 * m2.x) * inv);
}`;
  } else if (sets) {
    sampleFn = `var<private> rtUv1: vec4f;
var<private> rtUv1Frame: vec4f;

fn rtTexFetch(r: vec4u, uv: vec2f, lod: f32) -> vec4f {
${lookup}
}

fn rtTexSampleRecord(r: vec4u, uvMesh: vec2f, lod: f32) -> vec4f {
    var uv = select(uvMesh, rtUv1.xy, (r.w & 0x80000000u) != 0u);
${xf ? '    uv = rtTexUv(r, uv);\n' : ''}    var t = rtTexFetch(r, uv, lod);
${xf ? xfNormal : ''}${set1Normal}    return t;
}`;
  } else if (xf) {
    sampleFn = `fn rtTexFetch(r: vec4u, uv: vec2f, lod: f32) -> vec4f {
${lookup}
}

fn rtTexSampleRecord(r: vec4u, uvMesh: vec2f, lod: f32) -> vec4f {
    var t = rtTexFetch(r, rtTexUv(r, uvMesh), lod);
${xfNormal}    return t;
}`;
  } else {
    sampleFn = `fn rtTexSampleRecord(r: vec4u, uv: vec2f, lod: f32) -> vec4f {
${lookup}
}`;
  }
  const lodScale = `${xf ? `bitcast<f32>(rtSceneTable[${widx1}].z) * ` : ''}${sets ? 'select(1.0, rtUv1.z, (r.w & 0x80000000u) != 0u) * ' : ''}`;
  const lodFn = `fn rtTexLodOf(r: vec4u, footprint: f32) -> f32 {
    let texels = footprint * ${lodScale}sqrt(f32((r.z & 0xffffu) * (r.z >> 16u)));
    return max(log2(max(texels, 1.0e-8)), 0.0);
}`;
  return /* wgsl */ `
${decls.join('\n')}

${recordFn}

${sampleFn}

fn rtTexSample(slot: u32, uv: vec2f, lod: f32) -> vec4f {
    return rtTexSampleRecord(rtTexRecord(slot), uv, lod);
}

${lodFn}

fn rtApplyMaterialTextures(m: RtMaterial, uv: vec2f, footprint: f32) -> RtMaterial {
    var o = m;
    if (m.baseColorTexture != RT_TEXTURE_NONE) {
        let r = rtTexRecord(m.baseColorTexture);
        let t = rtTexSampleRecord(r, uv, rtTexLodOf(r, footprint));
        o.baseColor = m.baseColor * t.rgb;
        o.opacity = m.opacity * t.a;
    }
    if (m.roughnessMetalTexture != RT_TEXTURE_NONE) {
        let r = rtTexRecord(m.roughnessMetalTexture);
        let t = rtTexSampleRecord(r, uv, rtTexLodOf(r, footprint));
        o.specularRoughness = m.specularRoughness * t.g;
        o.metalness = m.metalness * t.b;
    }
    if (m.emissionTexture != RT_TEXTURE_NONE) {
        let r = rtTexRecord(m.emissionTexture);
        let t = rtTexSampleRecord(r, uv, rtTexLodOf(r, footprint));
        o.emissionColor = m.emissionColor * t.rgb;
    }${o.layout.ext ? EXT_APPLY : ''}
    return o;
}

fn rtApplyNormalMap(n: vec3f, tangent: vec4f, texel: vec3f) -> vec3f {
    let m = texel * 2.0 - 1.0;
    let ml = dot(m, m);
    let d = tangent.xyz - n * dot(n, tangent.xyz);
    let dl = dot(d, d);
    if (ml < 1.0e-12 || dl < 1.0e-12) {
        return n;
    }
    let t = d * inverseSqrt(dl);
    let b = cross(n, t) * tangent.w;
    return normalize(t * m.x + b * m.y + n * m.z);
}
`;
}

/** The scene module's WGSL, without `rtSurface` (modules.ts adds it with `rtSurfaceWgsl`). */
export function rtSceneWgsl(o: SceneWgslOptions): string {
  let source = rtSceneBindingsWgsl(o);
  if (o.materials ?? true) source += rtMaterialWgsl({ ext: o.textures?.ext === true, transforms: o.textures?.transforms === true });
  if (o.lights ?? true) source += rtLightsWgsl(!!o.lightGuide);
  if ((o.lights ?? true) && o.sampling) source += rtLightSampleWgsl({ ...(typeof o.sampling === 'object' ? o.sampling : {}), ...(o.punctual ? { punctual: true } : {}) });
  if (o.lightGrid && o.lightTree) throw new Error('rtSceneWgsl: lightGrid and lightTree are exclusive (one lightSelection)');
  if (o.lightGrid) {
    if (!(o.lights ?? true)) throw new Error('rtSceneWgsl: lightGrid needs lights');
    source += rtLightGridWgsl();
  }
  if ((o.lights ?? true) && o.lightTree) source += rtLightTreeWgsl();
  if (o.textures) {
    if (!(o.materials ?? true)) throw new Error('rtSceneWgsl: textures need materials');
    source += rtTexturesWgsl({ group: o.group, firstBinding: o.firstBinding, layout: o.textures, ...(o.texAniso ? { aniso: o.texAniso, ...(o.texAnisoMax ? { anisoMax: o.texAnisoMax } : {}) } : {}), ...(o.packing ? { packing: o.packing } : {}) });
  }
  return rtApplyScenePacking(source, o.packing ?? DEFAULT_SCENE_PACKING);
}
