/**
 * Neutral scene description for the bench. Every renderer (ours, web competitors, pbrt-v4, Mitsuba 3, Cycles)
 * renders from this one description via an exporter or adapter, so differences come from the renderers, not the
 * scenes.
 *
 * Rules that keep comparisons exact:
 * - **Everything is triangles.** Spheres/boxes/quads are tessellated by `bench/scenes/geometry.ts` and every
 *   renderer receives the same triangles (no analytic spheres in pbrt/Mitsuba), so BVH-vs-analytic differences can't
 *   leak into error numbers.
 * - **Bench material subset only** in quantitative scenes: each type below has an exact equivalent in pbrt-v4 and
 *   Mitsuba 3. Anything richer (OpenPBR/Principled) is compared separately and marked as such.
 * - Units: metres, right-handed, +Y up (see packages/raytracer/src/contract/conventions.ts). Exporters to
 *   left-handed pbrt handle the flip.
 * - Pixel filter is a box of radius 0.5 (one sample = one pixel footprint) for every renderer.
 * - Radiometric units: emission/env values are radiance in W·sr⁻¹·m⁻² (linear RGB, Rec.709 primaries).
 */

import type { OpenPbrParams as RtOpenPbrParams } from '@pmndrs/raytracer';

export type Vec3 = readonly [number, number, number];
export type Rgb = readonly [number, number, number];
/** Column-major 4×4 object-to-world transform. */
export type Mat4 = readonly number[];

export interface SceneDesc {
  version: 1;
  name: string;
  /** One line: what this scene tests (e.g. "white furnace: energy conservation of rough dielectric"). */
  purpose: string;
  /** Tier: 0 analytic/correctness, 1 material coverage, 2 quality+speed, 3 speed under load. */
  tier: 0 | 1 | 2 | 3;
  camera: CameraDesc;
  film: FilmDesc;
  integrator: IntegratorDesc;
  materials: Record<string, MaterialDesc>;
  /** Procedural textures by name (generated in code by `bench/scenes/textures.ts`; nothing is downloaded). Materials reference them by name. */
  textures?: Record<string, TextureDesc>;
  meshes: MeshDesc[];
  /** Participating media by name (P5). A mesh refers to them through `MeshDesc.medium`; `cameraMedium` fills the space around the camera. */
  media?: Record<string, MediumDesc>;
  /** Medium the camera (and every ray that starts outside a medium-bounded mesh) travels in. Default none (vacuum). Homogeneous media only. */
  cameraMedium?: string;
  lights?: LightDesc[];
  environment?: EnvironmentDesc;
  /** Analytic expectation, when one exists (furnace tests): checked by `bench/metrics`. */
  expected?: ExpectedDesc;
}

export interface CameraDesc {
  type: 'perspective';
  position: Vec3;
  target: Vec3;
  up: Vec3;
  /** Vertical field of view in degrees (exporters convert for pbrt's shorter-axis rule and Mitsuba's fov_axis). */
  yFovDeg: number;
}

export interface FilmDesc {
  width: number;
  height: number;
  /** Always 'box' radius 0.5 for quantitative comparisons. */
  filter: 'box';
}

export interface IntegratorDesc {
  /** Maximum path length counted in scattering events (pbrt `maxdepth` semantics: 1 = direct lighting only). */
  maxDepth: number;
  /**
   * Russian roulette starts at this path vertex (1 = first surface hit; RR may terminate the path after scattering at
   * vertex `rrStartDepth` and later ones). Omit to disable RR (reference default: disabled for Tier 0). pbrt-v4:
   * `rrdepth = rrStartDepth - 1` (patched); Mitsuba: `rr_depth = rrStartDepth`.
   */
  rrStartDepth?: number;
}

/**
 * A procedural RGBA8 texture, row 0 = top, uv (0, 0) = its top-left texel (glTF convention). `srgb` textures hold colours (base colour,
 * emission); `linear` ones hold data (metallic-roughness, normal). All sizes are powers of two in the reference scenes so every renderer
 * reads the same texels (ours would resample others, see raytracer `scene/texture.ts`).
 */
export type TextureDesc = (
  /** `cells` x `cells` checker of colours `a` and `b` (0-255 sRGB codes); `marker` paints the top-left cell of each tile `markerColor` so the orientation is visible. */
  | { generator: 'checker'; cells: number; a: readonly [number, number, number]; b: readonly [number, number, number]; marker?: readonly [number, number, number]; /** Alpha (0-255) of the `a` and `b` cells (default 255; the marker cell is always 255). For alpha-mask scenes. */ alphaA?: number; alphaB?: number }
  /** One colour everywhere (0-255 codes; a `linear` texture holds raw bytes). */
  | { generator: 'solid'; color: readonly [number, number, number, number?] }
  /** Tangent-space normal map: a sine bump pattern `periods` times across, slope `amplitude` (tan of the maximum tilt). */
  | { generator: 'bumps'; periods: number; amplitude: number }
  /** Metallic-roughness (glTF: G = roughness, B = metalness): vertical stripes, `periods` of them, alternating (roughness, metalness) `a` and `b` (0-1). */
  | { generator: 'stripes-mr'; periods: number; a: readonly [number, number]; b: readonly [number, number] }
  /**
   * An image of a glTF file (`path` relative to bench/assets, `image` = index in the file's `images`; PNG or JPEG), decoded by the Node
   * loader (`gltf-images.ts`, which registers itself with `textures.ts` when imported). `width`/`height` are the decoded size. The loader
   * has already applied `KHR_texture_transform` to the uvs (`uvTransform: 'bake'`, default) or leaves it to `uvTransform` below
   * (`'slot'`); it never changes the texels.
   */
  | { generator: 'image'; path: string; image: number; sha256?: string }
  /** Texels computed on first use by a function registered under `key` (`registerLazyTexture`; MaterialX bakes and images, P5): the description stays small and the work happens only for scenes that are rendered. */
  | { generator: 'lazy'; key: string }
) & {
  width: number;
  height: number;
  colorSpace: 'srgb' | 'linear';
  /** Default `repeat`. glTF has separate S and T wraps: the loader uses S and records a note when T differs. */
  wrap?: 'repeat' | 'clamp' | 'mirror';
  /** Magnification filter the source asked for (glTF sampler). Default `linear`. Informational: the scene copy always samples bilinearly with mips. */
  filter?: 'linear' | 'nearest';
  /**
   * P1.4c1: `KHR_texture_transform` of this use of the image, a 2x3 uv matrix (`TextureUvTransform`: `u' = m0 u + m1 v + m2`, `v' = m3 u + m4 v + m5`).
   * Our renderer reads the texture at the transformed mesh uv (the scene copy's per-slot record); the native exporters (pbrt, Mitsuba) throw on it
   * (they get the baked-uv form instead). A material that reads the texture as its normal map also turns its tangent frame.
   */
  uvTransform?: readonly [number, number, number, number, number, number];
  /**
   * P1.4c1: which uv set of the mesh this use of the image reads: 0 (default) = `MeshDesc.uv`, 1 = `MeshDesc.uv1` (glTF `texCoord` 1). Our renderer only: the native
   * exporters (pbrt, Mitsuba) have one uv set per texture and throw on 1. The same image read from both sets is two entries.
   */
  texCoord?: 1;
};

/** The package's OpenPBR parameter set (`@pmndrs/raytracer` gltf/openpbr.ts) plus the bench-only MaterialX key. */
export interface OpenPbrParams extends RtOpenPbrParams {
  /**
   * MaterialX (P5): key of a registered MaterialX material (`bench/scenes/materialx.ts`) whose graph the codegen path (`integrator.materialx`)
   * evaluates at the hit; the fields above are the record's fallback values. Needs a mesh `uv` and, in the scene, the textures the graph reads.
   */
  materialx?: string;
}

export type MaterialDesc =
  /** Lambertian. `reflectanceTexture` (a `textures` key, sRGB) multiplies `reflectance`. */
  | { type: 'diffuse'; reflectance: Rgb; reflectanceTexture?: string }
  /**
   * OpenPBR 1.1.2 subset (docs/internal/design/tier1.md section 2): the Tier 1 material. Fields and defaults are in `OpenPbrParams`
   * (`bench/scenes/openpbr.ts` resolves the defaults). Ours renders what the scene copy and BSDF implement today and ignores the
   * rest; the exporters (pbrt, Mitsuba) do not read it yet (P2.20). `gltfMaterialToOpenPbr` (`gltf-openpbr.ts`) produces it from glTF.
   */
  | ({ type: 'openpbr' } & OpenPbrParams)
  /**
   * glTF-style metallic-roughness (ours only: pbrt-v4 and Mitsuba cannot express it exactly; exporters throw). Textures multiply the factors
   * (base colour rgb, roughness from G and metalness from B of `metallicRoughnessTexture`, `emissive` rgb); `normalTexture` is tangent space.
   *
   * Kept for the procedural-texture scenes (`tier1/textured.ts`, `texture-check`). It is the `openpbr` type restricted to
   * base colour / metalness / roughness / emission plus the same four texture slots, so new scenes should use `openpbr`; `pbr`
   * can be removed once those two scene files move over (TASKS P2.17 follow-up).
   */
  | {
      type: 'pbr';
      baseColor: Rgb;
      roughness: number;
      metalness: number;
      emissive?: Rgb;
      baseColorTexture?: string;
      metallicRoughnessTexture?: string;
      normalTexture?: string;
      emissiveTexture?: string;
    }
  /** GGX conductor. `roughness` is perceptual; alpha = roughness² (conventions.roughnessToAlpha). */
  | { type: 'conductor'; eta: Rgb; k: Rgb; roughness: number }
  /** GGX dielectric (smooth when roughness = 0). Interior is vacuum-free: no absorption. */
  | { type: 'dielectric'; ior: number; roughness: number }
  /** Perfectly black, non-scattering (light sources' backing, absorbers). */
  | { type: 'black' }
  /**
   * Medium boundary with no surface scattering (pbrt `interface`, Mitsuba `null` BSDF): rays and shadow rays pass straight through and only
   * switch the medium (`MeshDesc.medium`). P5. Needs a closed mesh with outward-wound triangles.
   */
  | { type: 'interface' };

/**
 * A participating medium (P5). Coefficients are per metre and linear RGB; `scale` multiplies them (pbrt's `scale`). The phase function is
 * Henyey-Greenstein with mean cosine `g` (> 0 scatters forward; the same sign in pbrt and Mitsuba). Absorption-only is `sigmaS` = 0.
 */
export type MediumDesc = ({ type: 'homogeneous' } | {
  /**
   * V4.5 height fog (exponential atmosphere): `sigma_t(x) = (sigmaA + sigmaS) * scale * exp(-(x.y - y0) / H)` in WORLD y (`sigmaA` / `sigmaS` are the coefficients at height `y0`). Closed-form
   * free flight and transmittance in our kernels; pbrt-v4 and Mitsuba 3 have no exponential medium (the exporters throw). Bound it by a closed interface mesh, or use it as `cameraMedium`.
   */
  type: 'height'; y0: number; H: number;
} | {
  /**
   * Density on a dense grid over a box: the coefficients are multiplied by the trilinearly interpolated value (voxel centres at (i + 0.5) / n
   * across `bounds`, zero outside; pbrt `uniformgrid` / Mitsuba `gridvolume` convention). `density` is x fastest, then y, then z (nx * ny * nz values).
   * The box is in the coordinate frame of the mesh that bounds the medium (its object space, so the mesh transform moves the grid with it).
   */
  type: 'grid'; resolution: readonly [number, number, number]; /** The values, or `densityFile` instead (a raw little-endian float32 file under bench/assets, same order; large grids such as a converted `.vdb`). Exactly one of the two. */ density?: readonly number[] | Float32Array; densityFile?: string; bounds: readonly [Vec3, Vec3];
}) & {
  sigmaA: Rgb;
  sigmaS: Rgb;
  /** Default 0 (isotropic). */ g?: number;
  /** Default 1. */ scale?: number;
  /**
   * V4.6 emission (opt-in): radiance `Le` (linear RGB) emitted per unit length in proportion to the absorption, `sigma_a(x) Le` (pbrt-v4's source term; `scale` multiplies sigma_a, not `Le`;
   * a grid medium scales it with its density). Homogeneous: pbrt-v4 `"rgb Le"`; grid and Mitsuba 3 (no emissive medium in `volpath`) have no export (the exporters throw). Not with `height`.
   */
  Le?: Rgb;
  /**
   * P5.v14: a phase function other than one HG lobe (then `g` is ignored): two HG lobes `(1 - w2) HG(g1) + w2 HG(g2)`, HG + Draine, or the water-droplet fit
   * of Jendersie and d'Eon 2023 by mean diameter in micrometres (5 to 50). pbrt has none of them (the exporter throws); Mitsuba takes `hg2` as `blendphase`.
   */
  phase?: { type: 'hg2'; g1: number; g2: number; w2: number } | { type: 'hgDraine'; gHG: number; gD: number; alpha: number; wD: number } | { type: 'mie'; diameter: number };
};

/** A mesh that is the boundary of media (P5): `interior` on the side its normals point away from, `exterior` on the other (default none). */
export interface MeshMediumDesc { interior?: string; exterior?: string }

export type GeometryDesc =
  | { type: 'quad'; /** Size in local X and Z; normal is local +Y. */ size: readonly [number, number]; /** Grid cells in X and Z (default 1 x 1: two triangles). A cutout card with finer geometry, R2b. */ segments?: readonly [number, number] }
  | { type: 'box'; size: Vec3 }
  | { type: 'sphere'; radius: number; /** UV-sphere tessellation; same triangles go to every renderer. */ segments: number; rings: number }
  | { type: 'triangles'; positions: readonly number[]; indices: readonly number[]; normals?: readonly number[] }
  /** External file, path relative to bench/assets (downloaded, not in git). Formats: glb/gltf, ply, obj. */
  | {
      type: 'file'; path: string; format: 'glb' | 'gltf' | 'ply' | 'obj'; sha256?: string;
      /** glTF only: only the triangles of this glTF material index (-1 = primitives without a material), merged over all nodes. Default: everything. */
      select?: { material: number; /** `instancing: 'keep'` only: the kept instanced mesh `GltfScene.instanced[n]` (local-space triangles; its placements are the `MeshDesc.instances` of the mesh), instead of the baked triangles of `material`. */ instance?: number };
      /** glTF only (S8, V915): read the file with `instancing: 'keep'`, so a mesh used by 2+ nodes is not part of the baked `select.material` triangles (they are the kept `select.instance` meshes). Default: every node baked. */
      instancing?: 'keep';
      /** glTF flat mesh only (no `select`): drop exact duplicate triangles (same three vertices; the first stays): `same-winding` only same-winding copies, `any` also the reversed twin (Sponza: 70 reversed pairs, 0 same-winding; see `GltfLoadOptions`). Off by default so the hashes and goldens of existing scenes do not move (P1.10). */
      dedupe?: 'same-winding' | 'any';
      /** glTF only (`gltf-scene.ts` options): `normals` default `geometric`; `uvs` = the material's texture coordinates (with `KHR_texture_transform` applied); `tangents`, `colors` (COLOR_0 as rgba) are carried on the `TriangleMesh` for consumers that read them. */
      attributes?: { normals?: 'geometric' | 'shading'; uvs?: boolean; /** The second uv set the material's slots read (glTF `TEXCOORD_<n>` of `uvSets: 'slot'`; P1.4c1). */ uvs1?: boolean; tangents?: boolean; colors?: boolean };
    };

export interface MeshDesc {
  name: string;
  geometry: GeometryDesc;
  material: string;
  transform?: Mat4;
  /**
   * Instancing (S8, V915): the geometry is stored ONCE (in its local space) and placed by each of these object-to-world matrices (the renderer's instance transform; a
   * web glb gets one node with a matrix per entry; the native exporters bake them). `transform` must be absent (fold it into the matrices). A matrix with a negative
   * determinant must be paired with geometry that already has the mirrored winding (the glTF loader's "mirror twin"): no consumer flips it, as the path tracer's kernel never reads the sign.
   */
  instances?: readonly Mat4[];
  /** Media on the two sides of this mesh (P5). Usually with an `interface` material (or a dielectric: a scattering glass). */
  medium?: MeshMediumDesc;
  /** Makes this mesh a diffuse area emitter with this radiance on its front face. */
  emission?: Rgb;
  /** Emit from both faces (default false: front face only, as pbrt `diffuse` area light with twosided false). */
  twoSided?: boolean;
  /**
   * Give the tessellation uvs (`quad`: u along local +X, v along +Z, both 0..1 across the quad; `sphere`: u around +Y from +X toward +Z, v from the
   * north pole down; seams are un-welded so no texel smears), times `scale`. Needed by any material that uses a texture.
   */
  uv?: {
    scale?: readonly [number, number];
    /** A 2x3 matrix (`u' = m0 u + m1 v + m2`, `v' = m3 u + m4 v + m5`) applied to the uvs after `scale`: the baked form of `TextureDesc.uvTransform` (P1.4c1 A/B). */
    matrix?: readonly [number, number, number, number, number, number];
  };
  /** A second uv set (P1.4c1): the same tessellation mapping as `uv` with its own `scale` / `matrix`, for the texture slots with `TextureDesc.texCoord` 1. Needs `uv`. */
  uv1?: {
    scale?: readonly [number, number];
    matrix?: readonly [number, number, number, number, number, number];
  };
}

export type LightDesc =
  /** Directional light with optional angular radius (radians); radiance-equivalent irradiance in W·m⁻². */
  | { type: 'directional'; direction: Vec3; irradiance: Rgb; angularRadius?: number }
  /** Point light (`KHR_lights_punctual`): a delta light, `intensity` in W·sr⁻¹ (candela taken 1:1), radiance at distance r is intensity / r². */
  | { type: 'point'; position: Vec3; intensity: Rgb }
  /**
   * Spot light (`KHR_lights_punctual`): a point light inside a cone around `direction` (the way it points). Angles in radians, defaults inner 0, outer π/4.
   * glTF's falloff is `saturate(cos * scale + offset)²` between the cones (pbrt and Mitsuba use a smoothstep: they agree with it inside the inner cone and
   * outside the outer one only, DIVERGES V525).
   */
  | { type: 'spot'; position: Vec3; direction: Vec3; intensity: Rgb; innerConeAngle?: number; outerConeAngle?: number };

export type DirectionalLightDesc = Extract<LightDesc, { type: 'directional' }>;
export type PunctualLightDesc = Extract<LightDesc, { type: 'point' | 'spot' }>;

export type EnvironmentDesc =
  | { type: 'uniform'; radiance: Rgb }
  /** Equirectangular HDR (PFM or EXR), +Y up, u=0 at −Z then rotating toward +X (documented per exporter). */
  | { type: 'hdri'; path: string; scale: number; rotationYDeg: number; sha256?: string };

export type ExpectedDesc =
  /** Every pixel should equal this value (white furnace with an energy-conserving material). */
  | { type: 'uniform'; value: Rgb; tolerance: number }
  /** Mean over the image should equal this value. */
  | { type: 'mean'; value: Rgb; tolerance: number; /** `false`: judge the image mean only (a stochastic estimator, e.g. media, has noisy pixels: P5). Default: the pixels are checked against `tolerance` too. */ pixelwise?: boolean };
