// The megakernel variants (Tier 0 / env / OpenPBR / textured) shared by `size-snapshot.ts` (Node, fixed caps) and the `kernel-compile` page
// (browser, the device's caps). Browser-safe: no node:fs.
import type { Caps, SceneCopyPacking } from '@pmndrs/raytracer';
import { buildCaps, createMaterial, rtModuleWgsl } from '@pmndrs/raytracer';
import { loadMtlxMaterial, mtlxProgramsWgsl, ptApplyMode, ptDefaultS12Lobes, ptMaterialFeatures, ptMegakernelWgsl, ptRestirBuild, ptWavefrontBuild } from '@pmndrs/pathtracer';
import { DOC_PROC, DOC_UV } from './scenes/ab/materialx-scenes.ts';

/** R2b cutout shadow modes (`integrator.alphaShadow`), shared by the megakernel and wavefront variant lists. */
const ALPHA_SHADOW_VARIANTS = {
  roulette: { alphaShadow: 'roulette' },
  coverage: { alphaShadow: 'coverage', alphaCoverage: [1, 0.5] },
  stochastic: { alphaShadow: 'stochastic', alphaCoverage: [1, 0.5] },
  firstK: { alphaShadow: 'firstK', alphaFirstK: 1 },
  transmit: { alphaShadow: 'transmit' },
  classified: { alphaShadow: 'classified' },
} as const;

/** tex-lod (V885-V889) filter settings, one kernel variant each (`tex-cone-<name>`). */
const TEX_FILTER_VARIANTS = {
  plain: {},
  curv: { curvature: true },
  'aniso-grad': { aniso: 'grad' },
  'aniso-taps': { aniso: 'taps' },
  'curv-aniso-taps': { curvature: true, aniso: 'taps' },
} as const;

export type KernelVariants = Record<string, () => string>;

/** Name -> builder of the shipped WGSL text for `caps`. Order is the print order. */
export function kernelVariants(caps: Caps, scenePacking?: SceneCopyPacking): KernelVariants {
  const mk = (c: Caps, o: Parameters<typeof ptMegakernelWgsl>[1]): string => ptMegakernelWgsl(c, scenePacking ? { ...o, scenePacking } : o);
  const layout = { normals: true, uvs: false, positions: true };
  const texLayout = { normals: true, uvs: true, positions: true };
  const bucket = (srgb: boolean, wrap: 'repeat' | 'clamp' | 'mirror' = 'repeat') => ({ width: 256, height: 256, colorSpace: srgb ? ('srgb' as const) : ('linear' as const), wrap, layers: 2, mipLevels: 9 });
  const textures = { buckets: [bucket(false), bucket(true), bucket(true, 'clamp')] };
  const variants: Record<string, () => string> = {
    plain: () => mk(caps, { format: {}, layout }),
    // P1.4e chunked scene copy data (3 chunks of 2^25 words = 128 MiB; the table in rtScene or rtSceneTable): new files, every other variant stays byte-identical. Not affected by the packing argument.
    'chunked-packed': () => ptMegakernelWgsl(caps, { format: {}, layout, scenePacking: 'packed:3x25' }),
    'chunked-split': () => ptMegakernelWgsl(caps, { format: {}, layout, scenePacking: 'split:3x25' }),
    env: () => mk(caps, { format: {}, layout, integrator: { envMap: true, envSampling: 'importance' } }),
    // P2.8a: the environment map drawn through an alias table (the `env` text above is the CDF default and must not move).
    'env-alias2d': () => mk(caps, { format: {}, layout, integrator: { envMap: true, envSampling: 'importance', envSampler: 'alias2d' } }),
    'env-aliashier': () => mk(caps, { format: {}, layout, integrator: { envMap: true, envSampling: 'importance', envSampler: 'aliasHier' } }),
    pcg: () => mk(caps, { format: {}, layout, integrator: { sampler: 'pcg', nee: false } }),
    // P2.35: light tree selection (`lightSelection: 'tree'` scene copy); every other variant stays byte-identical.
    'light-tree': () => mk(caps, { format: {}, layout, integrator: { lightTree: true } }),
    'light-guide': () => mk(caps, { format: {}, layout, integrator: { lightGuide: true } }),
    'env-compensated': () => mk(caps, { format: {}, layout, integrator: { envMap: true, envSampling: 'compensated' } }),
    readable: () => mk(caps, { format: {}, layout, minify: false, shortenNames: false }),
    // Wide BVH walks (X1.i): bvh4 (nested, single-loop L7) and cwbvh8, folded plane decode (the default of a wide format), and the exact decode.
    'bvh4': () => mk(caps, { format: { nodeFormat: 'bvh4' }, layout }),
    'bvh4-single': () => mk(caps, { format: { nodeFormat: 'bvh4', wideWalk: 'single' }, layout }),
    'bvh4-exact': () => mk(caps, { format: { nodeFormat: 'bvh4', wideDecode: 'exact' }, layout }),
    'cwbvh8': () => mk(caps, { format: { nodeFormat: 'cwbvh8' }, layout }),
    'cwbvh8-exact': () => mk(caps, { format: { nodeFormat: 'cwbvh8', wideDecode: 'exact' }, layout }),
  };
  // OpenPBR-mode variants (layered lobe, P2.21; coated metal, P2.23): the byte-identity check also covers scenes with layered materials.
  const feat = { mix: true, thin: true, layered: true, medium: true };
  const mat = (layered: object, extra: object = {}) => ({ integrator: { materials: { features: { ...feat, ...extra }, layered } } });
  for (const [name, layered] of Object.entries({ albedo: { layering: 'albedo' }, albedoInternal: { layering: 'albedo', albedoBase: 'internal' }, stochastic: { layering: 'stochastic', maxDepth: 64 } })) {
    variants[`pbr-${name}`] = () => mk(caps, { format: {}, layout, ...mat(layered) } as never);
    variants[`pbr-${name}-coatedMetal`] = () => mk(caps, { format: {}, layout, ...mat(layered, { coatedMetal: true }) } as never);
  }
  // V610: stochastic coat / transmission weight blend (new files only; the variants above are the byte-identity check).
  variants['pbr-albedo-wblend'] = () => mk(caps, { format: {}, layout, integrator: { materials: { features: { ...feat, coatedMetal: true }, layered: { layering: 'albedo' }, weightBlend: 'stochastic' } } } as never);
  // D37 (V710): the preview / realtime presets set `reducedCorrection: 'match'` on a layered table (the reduced adapter's base follows the albedo correction). `-nocorr` is the text before the flip.
  for (const mode of ['preview', 'realtime'] as const) {
    const modeMat = (extra: object = {}) => ({ format: {}, layout, mode, integrator: { materials: { features: feat, layered: { layering: 'albedo' }, ...extra } } });
    variants[`mode-${mode}-pbr-albedo`] = () => mk(caps, ptApplyMode(modeMat() as never));
    variants[`mode-${mode}-pbr-albedo-nocorr`] = () => mk(caps, ptApplyMode(modeMat({ reducedCorrection: 'none' }) as never));
  }
  // P2.32b: the fitted internal-base correction (lut: const array, texture: group 2 binding 10); the variants above stay byte-identical.
  for (const albedoCorrection of ['lut', 'texture'] as const) variants[`pbr-albedoInternal-corr-${albedoCorrection}`] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo', albedoBase: 'internal', albedoCorrection }) } as never);
  // Anisotropic metals (P2.26): the layout carries tangents and the material table has an anisotropic metal.
  variants['pbr-aniso'] = () => mk(caps, { format: {}, layout: { ...layout, tangents: true }, ...mat({ layering: 'albedo' }, { aniso: true }) } as never);
  // Fuzz (P2.25) and thin film (P2.27): only compiled for scenes that use them (the variants above stay byte-identical).
  variants['pbr-albedo-fuzz'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { fuzz: true }) } as never);
  variants['pbr-stochastic-fuzz'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'stochastic', maxDepth: 64 }, { fuzz: true }) } as never);
  variants['pbr-fuzz-only'] = () => mk(caps, { format: {}, layout, integrator: { materials: { features: { mix: false, thin: false, layered: false, medium: false, fuzz: true }, layered: { layering: 'albedo' } } } } as never);
  variants['pbr-albedo-thinFilm'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { thinFilm: true }) } as never);
  // Diffuse transmission (P2.29): only compiled for scenes with a subsurface weight (the variants above stay byte-identical).
  variants['pbr-albedo-diffTrans'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { diffTrans: true }) } as never);
  variants['pbr-diffTrans-only'] = () => mk(caps, { format: {}, layout, integrator: { materials: { features: { mix: false, thin: false, layered: false, medium: false, diffTrans: true }, layered: { layering: 'albedo' } } } } as never);
  // P2.29b (V640): the specular layer kept over the diffuse reflecting + transmitting base (new files only), plain and with coated metals.
  variants['pbr-albedo-diffTransLayered'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { diffTrans: true, diffTransLayered: true }) } as never);
  variants['pbr-albedo-diffTransLayered-coatedMetal'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { diffTrans: true, diffTransLayered: true, coatedMetal: true }) } as never);
  variants['pbr-albedo-diffTrans-thinFilm'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { diffTrans: true, thinFilm: true }) } as never);
  // S12 (V840-V842): rough diffuse base (EON), coat colour, F82 metal Fresnel (new files only).
  variants['pbr-albedo-diffRough'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { diffRough: true }) } as never);
  variants['pbr-albedo-coatColor'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { coatColor: true, coatedMetal: true }) } as never);
  variants['pbr-albedo-f82'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { f82: true }) } as never);
  variants['pbr-albedo-s12-all'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { diffRough: true, coatColor: true, f82: true, coatedMetal: true }) } as never);
  // D43 (V900): what `ptSceneOptions` compiles for a material table that carries the S12 fields (the library default switches the lobes on by `ptDefaultS12Lobes`; the variants above only show the flags). New files only:
  // `s12-default-<field>` is a one-material table, `-all` the three together, `mode-preview-s12-default` the same table under the preview preset (materialLod secondary refuses the lobes: its text is the table without them).
  const s12Tables = {
    diffRough: [createMaterial({ baseColor: [0.8, 0.5, 0.2], specularWeight: 0, baseDiffuseRoughness: 0.6 })],
    coatColor: [createMaterial({ baseColor: [0.8, 0.8, 0.8], coatWeight: 1, coatRoughness: 0.2, coatColor: [0.9, 0.3, 0.1] })],
    f82: [createMaterial({ baseColor: [0.95, 0.64, 0.54], metalness: 1, specularRoughness: 0.5, specularColor: [0.95, 0.75, 0.7] })],
  };
  const s12All = Object.values(s12Tables).flat();
  const s12Kernel = (table: ReturnType<typeof createMaterial>[], mode?: 'preview' | 'realtime', lobesOff = false) => () => {
    const effective: { restir?: unknown; materialLod?: 'full' | 'secondary' } = mode ? (ptApplyMode({ mode, integrator: {} } as never) as { integrator?: { restir?: unknown; materialLod?: 'full' | 'secondary' } }).integrator ?? {} : {};
    const lobes = lobesOff ? {} : ptDefaultS12Lobes(table, { restir: effective.restir, materialLod: effective.materialLod });
    const features = ptMaterialFeatures(table, lobes);
    const base = { format: {}, layout, ...(mode ? { mode } : {}), integrator: { materials: { features, layered: { layering: 'albedo' }, ...lobes } } };
    return mk(caps, (mode ? ptApplyMode(base as never) : base) as never);
  };
  for (const [name, table] of Object.entries(s12Tables)) variants[`s12-default-${name}`] = s12Kernel(table);
  variants['s12-default-all'] = s12Kernel(s12All);
  variants['mode-preview-s12-default'] = s12Kernel(s12All, 'preview');
  // The same tables with the S12 lobes off (the pre-D43 text): the compile-cost A/B of each lobe on the table that carries it. New files only.
  for (const [name, table] of Object.entries(s12Tables)) variants[`s12-off-${name}`] = s12Kernel(table, undefined, true);
  variants['s12-off-all'] = s12Kernel(s12All, undefined, true);
  // Coat colour without coated metals (`pbr-albedo-coatColor` also sets coatedMetal, which alone doubles the DXC compile).
  variants['pbr-albedo-coatColor-only'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { coatColor: true }) } as never);
  variants['pbr-albedo-fuzz-thinFilm'] = () => mk(caps, { format: {}, layout, ...mat({ layering: 'albedo' }, { fuzz: true, thinFilm: true }) } as never);
  // Participating media (P5): only compiled when `integrator.volumes` is set (the variants above stay byte-identical). One homogeneous medium bounded by an interface material, and the same plus a grid medium.
  const volHomog = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
  const volGrid = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3, grid: { resolution: [8, 8, 8], worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 } }], materials: volHomog.materials };
  variants['vol-homogeneous'] = () => mk(caps, { format: {}, layout, integrator: { volumes: volHomog } } as never);
  variants['vol-grid'] = () => mk(caps, { format: {}, layout, integrator: { volumes: volGrid } } as never);
  variants['vol-grid-brick'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick' } } } as never);
  // P5.v11: the atlas layout (the single-grid text must not move) and two grids through it (new text: one more table row per medium and the stacked indirection read)
  variants['vol-grid-atlas'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, gridLayout: 'atlas' } } } as never);
  const volGrid2 = { ...volGrid, media: [volGrid.media[0]!, { ...volGrid.media[0]!, grid: { ...volGrid.media[0]!.grid, resolution: [16, 8, 24], gridIndex: 1 } }], materials: [...volGrid.materials, { interior: 2, exterior: 0, boundary: true }] };
  variants['vol-grid-atlas-two'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid2, gridLayout: 'atlas' } } } as never);
  variants['vol-grid-stoch'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, densityFilter: 'stochastic' } } } as never); // V7.6
  variants['vol-grid-brick-stoch'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick', densityFilter: 'stochastic' } } } as never);
  variants['vol-grid-brick-decomp'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick', freeFlight: 'decomposition' } } } as never);
  // V4.1 / V4.2 forced in-scatter NEE (homogeneous segments only) and V4.4 `forcedGrid` (the same estimators on grid segments: the -fgrid rows).
  // D38 (V720): the library default for a homogeneous medium (through `ptApplyMode`, as `PtMegakernel.create` does); the raw variants above stay the byte-identity check.
  variants['vol-homogeneous-default'] = () => mk(caps, ptApplyMode({ format: {}, layout, integrator: { volumes: volHomog } } as never));
  // D44 / D45 (#14, #13): the library default for a grid medium (trRoulette on, majorant by the cost rule), through `ptApplyMode` as `create` does. Without grid data the cost rule answers global; `-brick` carries a thick sparse 32^3 grid, which it sends to the brick walk.
  const defN = 32, defDensity = new Float32Array(defN ** 3);
  for (let k = 0; k < defN; k++) for (let j = 0; j < defN; j++) for (let i = 0; i < defN; i++) defDensity[i + defN * (j + defN * k)] = Math.hypot(i / defN - 0.5, j / defN - 0.5, k / defN - 0.5) < 0.15 ? 1 : 0;
  const volGridDef = { ...volGrid, media: [{ ...volGrid.media[0]!, sigmaT: [200, 200, 200], grid: { resolution: [defN, defN, defN], worldToIndex: [defN, 0, 0, defN / 2 - 0.5, 0, defN, 0, defN / 2 - 0.5, 0, 0, defN, defN / 2 - 0.5], densityMax: 1 } }] };
  variants['vol-grid-default'] = () => mk(caps, ptApplyMode({ format: {}, layout, integrator: { volumes: volGrid } } as never));
  variants['vol-grid-default-brick'] = () => mk(caps, ptApplyMode({ format: {}, layout, integrator: { volumes: volGridDef }, volumeGrid: { resolution: [defN, defN, defN], density: defDensity } } as never));
  variants['vol-homogeneous-forced'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volHomog, forcedNee: true } } } as never);
  variants['vol-homogeneous-equi'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volHomog, equiangular: true } } } as never);
  variants['vol-grid-forced'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, forcedNee: true } } } as never);
  variants['vol-grid-equi'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true } } } as never);
  variants['vol-grid-equi-march4'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true, marchSamples: 4 } } } as never);
  variants['vol-grid-forced-fgrid'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, forcedNee: true, forcedGrid: true } } } as never);
  variants['vol-grid-equi-fgrid'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true, forcedGrid: true } } } as never);
  variants['vol-grid-equi-fgrid-density'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true, forcedGrid: true, gridProposal: 'density' } } } as never); // V740
  variants['vol-grid-equi-march4-fgrid'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true, marchSamples: 4, forcedGrid: true } } } as never);
  variants['vol-homogeneous-equi-fgrid'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volHomog, equiangular: true, forcedGrid: true } } } as never); // no grid: ignored, = vol-homogeneous-equi
  // Optional integrator outputs (R10 hooks, R4 counters, AOVs): only compiled when asked; the variants above stay byte-identical.
  const hookDemo = { wgsl: 'fn ptOnVertex(v: PtPathVertex) -> u32 { return select(PT_HOOK_CONTINUE, PT_HOOK_TERMINATE, v.depth >= 3u); }\nfn ptTerminate(v: PtPathVertex) -> vec3f { return vec3f(0.5); }' };
  for (const [name, integrator] of Object.entries(outputVariantOptions(hookDemo))) variants[`out-${name}`] = () => mk(caps, { format: {}, layout, integrator } as never);
  variants['out-pbr-albedo-all'] = () => mk(caps, { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo' } }, hooks: hookDemo, counters: true, aovs: true } } as never);
  // P2.16 firefly / non-finite policy (opt-in): the variants above stay byte-identical.
  for (const [name, integrator] of Object.entries(POLICY_VARIANTS)) variants[`policy-${name}`] = () => mk(caps, { format: {}, layout, integrator } as never);
  // R4 (V590-V594): the alpha-step counters need alpha MASK; `countWalk` compiles bvh's counted walk in.
  variants['out-counters-mask'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, counters: true } } as never);
  variants['out-counters-walk'] = () => mk(caps, { format: { nodeFormat: 'quantized' }, layout, integrator: { counters: true, countWalk: true } } as never);
  variants.tex = () => mk(caps, { format: {}, layout: texLayout, textures });
  // Textured emitters in NEE (P1.4c6, V490-V494): the textured kernel + the light's texture read and the MIS factor at an emitter hit. `tex` above stays byte-identical.
  variants['tex-emitters'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { texturedEmitters: true } });
  // Second uv set per texture slot (P1.4c1): `tex` plus the uv1 decode and the set-1 lookups, alone and with per-slot uv transforms; `tex` above stays byte-identical.
  variants['tex-uvset1'] = () => mk(caps, { format: {}, layout: { ...texLayout, uvs1: true }, textures: { ...textures, uvSets: true } });
  variants['tex-xf-uvset1'] = () => mk(caps, { format: {}, layout: { ...texLayout, uvs1: true }, textures: { ...textures, transforms: true, uvSets: true } });
  // Alpha MASK (P1.4c5): the textured kernel + the cutout pass-through and the masked shadow-ray loop (only compiled for scenes with a MASK material).
  variants['tex-mask'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true } });
  // tex-lod (V885-V889): ray-cone curvature spread and elliptical footprints (new files only; every variant above stays byte-identical).
  for (const [name, textureFilter] of Object.entries(TEX_FILTER_VARIANTS)) variants[`tex-cone-${name}`] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { textureLod: 'cone', textureFilter } });
  variants['tex-xf-uvset1-cone-aniso-taps'] = () => mk(caps, { format: {}, layout: { ...texLayout, uvs1: true }, textures: { ...textures, transforms: true, uvSets: true }, integrator: { textureLod: 'cone', textureFilter: { aniso: 'taps' } } });
  variants['tex-mask-cone-aniso-grad'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, textureLod: 'cone', textureFilter: { aniso: 'grad' } } });
  // P1.4c2c: resource table with native texture sizes (one `texture_2d` per slot, texture and sampler table indices in the record). New files only (table caps).
  {
    const tableCaps = buildCaps({ features: new Set([...caps.features, 'chromium-experimental-sampling-resource-table']), limits: {} }, new Set(caps.wgslLanguageFeatures));
    const nativeTextures = { buckets: [{ ...bucket(false), width: 37, height: 23, layers: 1, mipLevels: 6 }, { ...bucket(true), layers: 1 }], binding: 'table' as const, tableSizes: 'native' as const };
    variants['tex-native-table'] = () => mk(tableCaps, { format: {}, layout: texLayout, textures: nativeTextures });
    variants['tex-native-table-cone-aniso-grad'] = () => mk(tableCaps, { format: {}, layout: texLayout, textures: nativeTextures, integrator: { textureLod: 'cone', textureFilter: { aniso: 'grad' } } });
    variants['tex-native-table-cone-aniso-taps'] = () => mk(tableCaps, { format: {}, layout: texLayout, textures: nativeTextures, integrator: { textureLod: 'cone', textureFilter: { aniso: 'taps' } } });
  }
  // S12: MASK without textures (a constant opacity decides) and BLEND (stochastic pass-through, with and without textures).
  variants['mask'] = () => mk(caps, { format: {}, layout, integrator: { alphaMask: true } });
  variants['blend'] = () => mk(caps, { format: {}, layout, integrator: { alphaBlend: true } });
  variants['tex-blend'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaBlend: true } });
  // Alpha policy (R2): the exact kernel above is the default; these drop the cutout test for shadow rays and / or indirect extension rays.
  for (const alphaPolicy of ['opaqueShadow', 'opaqueIndirect', 'opaqueSecondary'] as const) variants[`tex-mask-${alphaPolicy}`] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, alphaPolicy } });
  // Cutout shadow modes (R2b): only the shadow visibility differs from `tex-mask`.
  for (const [name, integrator] of Object.entries(ALPHA_SHADOW_VARIANTS)) variants[`tex-mask-${name}`] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, ...integrator } });
  // V-buffer primaries (P3.6): the first hit comes from a texture; the traced variants above are unchanged.
  variants.vbuffer = () => mk(caps, { format: {}, layout, integrator: { primary: 'vbuffer' } });
  variants['tex-mask-vbuffer'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, primary: 'vbuffer' } });
  // Real-time mode (P4.1, megakernel only): per-frame outputs, the blue-noise sampler, both, and the whole realtime preset on a textured layered scene.
  variants['rt-frame'] = () => mk(caps, { format: {}, layout, integrator: { frame: true } } as never);
  variants['rt-bluenoise'] = () => mk(caps, { format: {}, layout, integrator: { sampler: 'bluenoise' } } as never);
  variants['rt-bluenoise-kronecker'] = () => mk(caps, { format: {}, layout, integrator: { sampler: 'bluenoise', blueNoiseShift: 'kronecker' } } as never);
  // P4.5a: the emission plane's three settings (`rt-frame` is the default 'mirror'; 'none' is the pre-P4.5a text apart from the extra plane write).
  variants['rt-frame-emission-primary'] = () => mk(caps, { format: {}, layout, integrator: { frame: true, frameEmission: 'primary' } } as never);
  variants['rt-frame-emission-none'] = () => mk(caps, { format: {}, layout, integrator: { frame: true, frameEmission: 'none' } } as never);
  variants['rt-frame-bluenoise'] = () => mk(caps, { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise' } } as never);
  variants['rt-pbr-albedo-frame-bluenoise'] = () => mk(caps, { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise', materials: { features: feat, layered: { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'texture' } } } } as never);
  // Spectral transport (P5, megakernel only): only compiled with `integrator.spectral`; every variant above stays byte-identical.
  variants['spectral'] = () => mk(caps, { format: {}, layout, integrator: { spectral: true } } as never);
  variants['spectral-nodisp'] = () => mk(caps, { format: {}, layout, integrator: { spectral: { dispersion: false } } } as never);
  variants['spectral-dispcoat'] = () => mk(caps, { format: {}, layout, integrator: { spectral: { dispersiveCoat: true } } } as never); // V630: the coat IOR at the hero wavelength
  variants['spectral-pbr-albedo-dispcoat'] = () => mk(caps, { format: {}, layout, integrator: { spectral: { dispersiveCoat: true }, ...mat({ layering: 'albedo' }).integrator } } as never);
  variants['spectral-env'] = () => mk(caps, { format: {}, layout, integrator: { spectral: true, envMap: true, envSampling: 'importance' } } as never);
  variants['spectral-pbr-albedo'] = () => mk(caps, { format: {}, layout, integrator: { spectral: true, ...mat({ layering: 'albedo' }).integrator } } as never);
  variants['spectral-pbr-albedo-thinFilm'] = () => mk(caps, { format: {}, layout, integrator: { spectral: true, ...mat({ layering: 'albedo' }, { thinFilm: true }).integrator } } as never); // P5.s6: the exact Airy film per wavelength
  variants['spectral-pbr-stochastic'] = () => mk(caps, { format: {}, layout, integrator: { spectral: true, ...mat({ layering: 'stochastic', maxDepth: 64 }).integrator } } as never);
  variants['spectral-tex'] = () => mk(caps, { format: {}, layout: texLayout, textures, integrator: { spectral: true } } as never);
  // R5: the light grid selection (`lightSelection: 'grid'` scene copy): `rtSampleLightAt` / `rtLightPmfAt` in the NEE and the MIS term.
  variants['light-grid'] = () => mk(caps, { format: {}, layout, integrator: { lightGrid: true } });
  variants['light-grid-env'] = () => mk(caps, { format: {}, layout, integrator: { lightGrid: true, envMap: true, envSampling: 'importance' } });
  // P4.2f: RIS at secondary vertices (`integrator.secondaryRis` M candidates; default 0 = every other kernel byte-identical).
  variants['secondary-ris-4'] = () => mk(caps, { format: {}, layout, integrator: { secondaryRis: 4 } });
  variants['secondary-ris-grid-4'] = () => mk(caps, { format: {}, layout, integrator: { secondaryRis: 4, lightGrid: true } });
  // L2 `rtShade` modules (P1.3; reflections pastes these). Issue #52: the `-occ` ones are the opt-in glTF occlusion map (`shade.occlusion`); the plain ones must not move.
  // Without the occlusion table (`TextureLayout.occlusion`) the option still declares `RtShadePoint.occlusion` and reads 1.
  const rtMod = (scene: object, shade: object): string => rtModuleWgsl(caps, { rayMasks: false, traceSlot: { group: 0, firstBinding: 0 }, scene: { slot: { group: 1, firstBinding: 0 }, ...(scenePacking ? { packing: scenePacking } : {}), ...scene } as never, shade, minify: true });
  const occTex = { ...textures, ext: true as const, occlusion: true as const };
  variants['rtshade'] = () => rtMod({ layout }, {});
  variants['rtshade-tex'] = () => rtMod({ layout: texLayout, textures }, {});
  variants['rtshade-tex-ext'] = () => rtMod({ layout: texLayout, textures: { ...textures, ext: true } }, { cache: 'external' });
  variants['rtshade-occ'] = () => rtMod({ layout }, { occlusion: true });
  variants['rtshade-tex-occ'] = () => rtMod({ layout: texLayout, textures: { ...textures, occlusion: true } }, { occlusion: true });
  variants['rtshade-tex-ext-occ'] = () => rtMod({ layout: texLayout, textures: occTex }, { occlusion: true, cache: 'external' });
  variants['rtshade-tex-xf-occ'] = () => rtMod({ layout: texLayout, textures: { ...occTex, transforms: true } }, { occlusion: true });
  return variants;
}

/** P2.16: the non-finite policy and the firefly clamp, alone and together (with counters: the policy words of `ptCounters`). */
const POLICY_VARIANTS: Record<string, object> = {
  zero: { nonFinite: 'zero' },
  'clamp-all': { sampleClamp: 'all' },
  'clamp-indirect': { sampleClamp: 'indirect', sampleClampMax: 4 },
  'zero-clamp-indirect': { nonFinite: 'zero', sampleClamp: 'indirect' },
  'zero-clamp-indirect-counters': { nonFinite: 'zero', sampleClamp: 'indirect', counters: true },
};

/** Integrator option sets for the optional outputs (plain Tier 0 kernel): hooks, counters, AOVs, all three. */
function outputVariantOptions(hookDemo: { wgsl: string }): Record<string, object> {
  return { hooks: { hooks: hookDemo }, counters: { counters: true }, aovs: { aovs: true }, all: { hooks: hookDemo, counters: true, aovs: true } };
}

/**
 * The wavefront kernels (P3.1) of a few variants, as `wf-<variant>-<kernel>` -> text, for the byte-identity check (`size-snapshot.ts`). Kept apart from
 * `kernelVariants`: the kernel-compile page compiles each entry of that one as a self-contained module, and a wavefront kernel is one of five.
 */
export function wavefrontKernelVariants(caps: Caps, scenePacking?: SceneCopyPacking): KernelVariants {
  const layout = { normals: true, uvs: false, positions: true };
  const texLayout = { normals: true, uvs: true, positions: true };
  const bucket = (srgb: boolean, wrap: 'repeat' | 'clamp' | 'mirror' = 'repeat') => ({ width: 256, height: 256, colorSpace: srgb ? ('srgb' as const) : ('linear' as const), wrap, layers: 2, mipLevels: 9 });
  const textures = { buckets: [bucket(false), bucket(true), bucket(true, 'clamp')] };
  const feat = { mix: true, thin: true, layered: true, medium: true };
  const volHomog = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
  const volGrid = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3, grid: { resolution: [8, 8, 8], worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 } }], materials: volHomog.materials };
  const volGrid2 = { ...volGrid, media: [volGrid.media[0]!, { ...volGrid.media[0]!, grid: { ...volGrid.media[0]!.grid, resolution: [16, 8, 24], gridIndex: 1 } }], materials: [...volGrid.materials, { interior: 2, exterior: 0, boundary: true }] };
  const base: Record<string, object> = {
    plain: { format: {}, layout },
    env: { format: {}, layout, integrator: { envMap: true, envSampling: 'importance' } },
    pcg: { format: {}, layout, integrator: { sampler: 'pcg', nee: false } },
    'light-tree': { format: {}, layout, integrator: { lightTree: true } },
    tex: { format: {}, layout: texLayout, textures },
    'tex-emitters': { format: {}, layout: texLayout, textures, integrator: { texturedEmitters: true } },
    'tex-uvset1': { format: {}, layout: { ...texLayout, uvs1: true }, textures: { ...textures, uvSets: true } },
    'tex-xf-uvset1': { format: {}, layout: { ...texLayout, uvs1: true }, textures: { ...textures, transforms: true, uvSets: true } },
    // Alpha MASK (P3.7, R2): cutout pass-through in intersect, masked shadow loop; the policy variants drop one or both.
    'tex-mask': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true } },
    // S12: MASK without textures, BLEND with and without
    'mask': { format: {}, layout, integrator: { alphaMask: true } },
    'blend': { format: {}, layout, integrator: { alphaBlend: true } },
    'tex-blend': { format: {}, layout: texLayout, textures, integrator: { alphaBlend: true } },
    'tex-mask-opaqueShadow': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, alphaPolicy: 'opaqueShadow' } },
    'tex-mask-opaqueIndirect': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, alphaPolicy: 'opaqueIndirect' } },
    'tex-mask-opaqueSecondary': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, alphaPolicy: 'opaqueSecondary' } },
    ...Object.fromEntries(Object.entries(ALPHA_SHADOW_VARIANTS).map(([name, integrator]) => [`tex-mask-${name}`, { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, ...integrator } }])),
    // V-buffer primaries (P3.6): the camera kernel reads the jitter from the params, the intersect kernel resolves depth-0 paths from the V-buffer.
    vbuffer: { format: {}, layout, integrator: { primary: 'vbuffer' } },
    'tex-mask-vbuffer': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, primary: 'vbuffer' } },
    // P2.16 firefly / non-finite policy: the shade and shadow kernels carry `ptTame`; the camera, intersect and args kernels are the plain text.
    ...Object.fromEntries(Object.entries(POLICY_VARIANTS).map(([name, integrator]) => [`policy-${name}`, { format: {}, layout, integrator }])),
    // R4: counters with alpha MASK (intersect and shadow kernels bind the counters) and with the counted BVH walk.
    'out-counters-mask': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, counters: true } },
    'out-counters-walk': { format: { nodeFormat: 'quantized' }, layout, integrator: { counters: true, countWalk: true } },
    'pbr-albedo': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo' } } } },
    'pbr-albedo-wblend': { format: {}, layout, integrator: { materials: { features: { ...feat, coatedMetal: true }, layered: { layering: 'albedo' }, weightBlend: 'stochastic' } } },
    'pbr-stochastic-fuzz': { format: {}, layout, integrator: { materials: { features: { ...feat, fuzz: true }, layered: { layering: 'stochastic', maxDepth: 64 } } } },
    // D26 (2026-12-11): the compile-heavy material features on the wavefront, to compare with their megakernels on DXC (new files only).
    'pbr-albedo-fuzz': { format: {}, layout, integrator: { materials: { features: { ...feat, fuzz: true }, layered: { layering: 'albedo' } } } },
    'pbr-albedo-thinFilm': { format: {}, layout, integrator: { materials: { features: { ...feat, thinFilm: true }, layered: { layering: 'albedo' } } } },
    'pbr-albedo-fuzz-thinFilm': { format: {}, layout, integrator: { materials: { features: { ...feat, fuzz: true, thinFilm: true }, layered: { layering: 'albedo' } } } },
    'pbr-albedo-coatedMetal': { format: {}, layout, integrator: { materials: { features: { ...feat, coatedMetal: true }, layered: { layering: 'albedo' } } } },
    'pbr-stochastic': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'stochastic', maxDepth: 64 } } } },
    'pbr-albedo-diffTrans': { format: {}, layout, integrator: { materials: { features: { ...feat, diffTrans: true }, layered: { layering: 'albedo' } } } },
    'pbr-albedo-s12-all': { format: {}, layout, integrator: { materials: { features: { ...feat, diffRough: true, coatColor: true, f82: true, coatedMetal: true }, layered: { layering: 'albedo' } } } },
    // P2.32b: the fitted internal-base correction in the shade kernel.
    'pbr-albedoInternal-corr-lut': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'lut' } } } },
    'pbr-albedoInternal-corr-texture': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo', albedoBase: 'internal', albedoCorrection: 'texture' } } } },
    // P4.1b / P4.2a: the real-time options on the plain scheduler (frame planes in the accumulator tail, blue noise, ReSTIR DI at the first vertex).
    // P4.1c: R1 (`materialLod: 'secondary'`) x cone texture LOD x alpha MASK: the intersect kernel's cutout test takes the widened footprint of depth >= N (`PtwfConfig.lodTexDepth`); the other kernels are the plain `tex-mask` text.
    'tex-mask-cone-lod': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, textureLod: 'cone', materialLod: 'secondary' } },
    // tex-lod (V885-V889): the same filter variants on the wavefront (shade + intersect kernels; the masked ones carry the cutout footprint).
    ...Object.fromEntries(Object.entries(TEX_FILTER_VARIANTS).map(([name, textureFilter]) => [`tex-cone-${name}`, { format: {}, layout: texLayout, textures, integrator: { textureLod: 'cone', textureFilter } }])),
    'tex-mask-cone-aniso-grad': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, textureLod: 'cone', textureFilter: { aniso: 'grad' } } },
    'tex-mask-cone-aniso-taps-lod': { format: {}, layout: texLayout, textures, integrator: { alphaMask: true, textureLod: 'cone', materialLod: 'secondary', textureFilter: { aniso: 'taps', curvature: true } } },
    'rt-light-grid': { format: {}, layout, integrator: { lightGrid: true } },
    'rt-secondary-ris-4': { format: {}, layout, integrator: { secondaryRis: 4 } },
    'rt-frame': { format: {}, layout, integrator: { frame: true } },
    'rt-frame-bluenoise': { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise' } },
    'rt-restir': { format: {}, layout, integrator: { restir: { bias: 'unbiased' } } },
    'rt-realtime-restir': { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise', restir: { bias: 'unbiased' } } },
    'rt-realtime-tex-restir': { format: {}, layout: texLayout, textures, integrator: { frame: true, sampler: 'bluenoise', restir: { bias: 'unbiased' } } },
    'rt-realtime-pbr-albedo': { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise', materials: { features: feat, layered: { layering: 'albedo' } } } },
    // P5: ReSTIR GI on the wavefront (the shade kernel reads the final GI reservoir at the first non-delta vertex and ends the path).
    'rt-restir-gi': { format: {}, layout, integrator: { restir: { gi: {} } } },
    'rt-restir-gi-env': { format: {}, layout, integrator: { restir: { gi: {} }, envMap: true, envSampling: 'importance' } },
    'rt-realtime-restir-gi': { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise', restir: { gi: {} } } },
    'rt-realtime-restir-gi-pbr': { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise', restir: { gi: {} }, materials: { features: feat, layered: { layering: 'albedo' } } } },
    // P5 on the wavefront (V270): media (free flight + interface skips in intersect, the scatter vertex in shade, transmittance in shadow) and spectral transport (hero flag in the path state, table in shade).
    'vol-homogeneous': { format: {}, layout, integrator: { volumes: volHomog } },
    'vol-ratio': { format: {}, layout, integrator: { volumes: { ...volHomog, shadowTracking: 'ratio' } } },
    'vol-grid': { format: {}, layout, integrator: { volumes: volGrid } },
    'vol-grid-brick': { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick' } } },
    'vol-grid-atlas': { format: {}, layout, integrator: { volumes: { ...volGrid, gridLayout: 'atlas' } } },
    'vol-grid-atlas-two': { format: {}, layout, integrator: { volumes: { ...volGrid2, gridLayout: 'atlas' } } },
    'vol-grid-stoch': { format: {}, layout, integrator: { volumes: { ...volGrid, densityFilter: 'stochastic' } } },
    // V741: the forced / equiangular in-scatter estimate in the intersect kernel
    'vol-forced': { format: {}, layout, integrator: { volumes: { ...volHomog, forcedNee: true } } },
    'vol-equi-march4': { format: {}, layout, integrator: { volumes: { ...volHomog, equiangular: true, marchSamples: 4 } } },
    'vol-grid-forced-fgrid': { format: {}, layout, integrator: { volumes: { ...volGrid, forcedNee: true, forcedGrid: true } } },
    'vol-grid-equi-fgrid-density': { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true, forcedGrid: true, gridProposal: 'density' } } },
    'vol-grid-brick-decomp': { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick', freeFlight: 'decomposition' } } },
    'vol-tex': { format: {}, layout: texLayout, textures, integrator: { volumes: volHomog } },
    // P3.10 / V660: ordered restart and the separate primary-ray queue (the `primary` kernel is written below; the other kernels carry the iteration's queue selection)
    'refill-ordered': { format: {}, layout, refill: 'ordered' },
    'refill-primary': { format: {}, layout, refill: 'primary' },
    'refill-primary-sg': { format: {}, layout, refill: 'primary', appends: 'subgroup', layers: 2 },
    spectral: { format: {}, layout, integrator: { spectral: true } },
    'spectral-dispcoat': { format: {}, layout, integrator: { spectral: { dispersiveCoat: true } } },
    'spectral-nodisp': { format: {}, layout, integrator: { spectral: { dispersion: false } } },
    'spectral-env': { format: {}, layout, integrator: { spectral: true, envMap: true, envSampling: 'importance' } },
    'spectral-tex': { format: {}, layout: texLayout, textures, integrator: { spectral: true } },
    'spectral-pbr-albedo': { format: {}, layout, integrator: { spectral: true, materials: { features: feat, layered: { layering: 'albedo' } } } },
  };
  const hookDemo = { wgsl: 'fn ptOnVertex(v: PtPathVertex) -> u32 { return select(PT_HOOK_CONTINUE, PT_HOOK_TERMINATE, v.depth >= 3u); }\nfn ptTerminate(v: PtPathVertex) -> vec3f { return vec3f(0.5); }' };
  for (const [name, integrator] of Object.entries(outputVariantOptions(hookDemo))) base[`out-${name}`] = { format: {}, layout, integrator };
  base['out-pbr-albedo-all'] = { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo' } }, hooks: hookDemo, counters: true, aovs: true } };
  const variants: Record<string, () => string> = {};
  for (const [name, options] of Object.entries(base)) {
    for (const kernel of ['camera', 'intersect', 'shade', 'shadow', 'args'] as const) {
      variants[`wf-${name}-${kernel}`] = () => ptWavefrontBuild(caps, (scenePacking ? { ...options, scenePacking } : options) as never)[kernel].code;
    }
    if (name.startsWith('refill-')) variants[`wf-${name}-primary`] = () => (ptWavefrontBuild(caps, (scenePacking ? { ...options, scenePacking } : options) as never).primary as { code: string }).code;
  }
  // P1.4c2b: the resource-table texture binding (`binding: 'table'`) on the wavefront: the kernels that bind the scene copy (shade; intersect and shadow with alpha MASK)
  // read their textures through `getResource`, the others are the `tex*` text. New files only (the caps need the table feature, which the snapshot's caps lack).
  const tableCaps = buildCaps({ features: new Set([...caps.features, 'chromium-experimental-sampling-resource-table']), limits: {} }, new Set(caps.wgslLanguageFeatures));
  const tableTextures = { ...textures, binding: 'table' as const };
  // P1.4c2c: native sizes (one `texture_2d` per slot).
  const nativeTextures = { buckets: textures.buckets.map((b) => ({ ...b, layers: 1 })), binding: 'table' as const, tableSizes: 'native' as const };
  const tableBase: Record<string, object> = {
    'tex-native-table': { format: {}, layout: texLayout, textures: nativeTextures },
    'tex-mask-native-table': { format: {}, layout: texLayout, textures: nativeTextures, integrator: { alphaMask: true } },
    'tex-table': { format: {}, layout: texLayout, textures: tableTextures },
    'tex-mask-table': { format: {}, layout: texLayout, textures: tableTextures, integrator: { alphaMask: true } },
    'tex-mask-lod-table': { format: {}, layout: texLayout, textures: tableTextures, integrator: { alphaMask: true, materialLod: 'secondary' } },
  };
  for (const [name, options] of Object.entries(tableBase)) {
    for (const kernel of ['camera', 'intersect', 'shade', 'shadow', 'args'] as const) {
      variants[`wf-${name}-${kernel}`] = () => ptWavefrontBuild(tableCaps, (scenePacking ? { ...options, scenePacking } : options) as never)[kernel].code;
    }
    if (name.includes('-lod')) variants[`wf-${name}-shadeSecondary`] = () => (ptWavefrontBuild(tableCaps, (scenePacking ? { ...options, scenePacking } : options) as never).shadeSecondary as { code: string }).code;
  }
  return variants;
}

/**
 * ReSTIR DI (P4): the shade kernel (megakernel with `integrator.restir`) and the module of the four reservoir passes, for the size cap (50 KB) and the byte-identity check
 * (`size-snapshot.ts`). Apart from `kernelVariants` because the kernel-compile page compiles every entry there as a stand-alone `ptMain` module.
 */
export function restirKernelVariants(caps: Caps, scenePacking?: SceneCopyPacking): KernelVariants {
  const layout = { normals: true, uvs: false, positions: true };
  const base = scenePacking ? { format: {}, layout, scenePacking } : { format: {}, layout };
  const variants: KernelVariants = {
    'restir-shade': () => ptMegakernelWgsl(caps, { ...base, integrator: { restir: {} } }),
    'restir-passes': () => ptRestirBuild(caps, { ...base, integrator: { restir: {} } }).code,
    'restir-passes-env': () => ptRestirBuild(caps, { ...base, integrator: { restir: {}, envMap: true, envSampling: 'importance' } }).code,
  };
  // P4.2: the blue-noise sampler, V-buffer primaries, the shared primary hit, textures (+ alpha MASK), OpenPBR mode (layered albedo + mix + thin): shade kernel and passes module of each.
  const bucket = (srgb: boolean) => ({ width: 256, height: 256, colorSpace: srgb ? ('srgb' as const) : ('linear' as const), wrap: 'repeat' as const, layers: 2, mipLevels: 9 });
  const tex = { ...base, layout: { normals: true, uvs: true, positions: true }, textures: { buckets: [bucket(false), bucket(true)] } };
  const pbr = { features: { mix: true, thin: true, layered: true, medium: false }, layered: { layering: 'albedo' as const, albedoBase: 'internal' as const } };
  const sets: Record<string, Record<string, unknown>> = {
    bluenoise: { ...base, integrator: { restir: {}, sampler: 'bluenoise' } },
    vbuffer: { ...base, integrator: { restir: {}, primary: 'vbuffer' } },
    shared: { ...base, integrator: { restir: { sharedHit: true } } },
    tex: { ...tex, integrator: { restir: {} } },
    'tex-mask': { ...tex, integrator: { restir: {}, alphaMask: true } },
    'tex-mask-shared': { ...tex, integrator: { restir: { sharedHit: true }, alphaMask: true } },
    // P5.4b: cone texture LOD + MASK: the default `cutoutLod` of a ReSTIR kernel is 'primary' (level-0 cutouts on indirect rays), 'cone' is the NEE text
    'tex-mask-cone': { ...tex, integrator: { restir: {}, alphaMask: true, textureLod: 'cone' } },
    'tex-mask-cone-cutcone': { ...tex, integrator: { restir: {}, alphaMask: true, textureLod: 'cone', cutoutLod: 'cone' } },
    pbr: { ...base, integrator: { restir: {}, materials: pbr } },
    'tex-pbr-mask': { ...tex, integrator: { restir: {}, alphaMask: true, materials: pbr } },
    realtime: { ...tex, integrator: { restir: { sharedHit: true }, sampler: 'bluenoise', frame: true, alphaMask: true, materials: pbr } },
    // V5.4: ReSTIR DI behind a homogeneous medium (one interface boundary): plain, PBR, and the real-time frame without sharedHit (refused with volumes).
    vol: { ...base, integrator: { restir: {}, volumes: { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] } } },
    'vol-pbr': { ...base, integrator: { restir: {}, materials: pbr, volumes: { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] } } },
    'vol-realtime': { ...base, integrator: { restir: {}, sampler: 'bluenoise', frame: true, volumes: { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] } } },
    // P5: ReSTIR GI on top of DI (no textures / alpha MASK: refused).
    gi: { ...base, integrator: { restir: { gi: {} } } },
    'gi-unbiased': { ...base, integrator: { restir: { bias: 'unbiased', initialVisibility: false, gi: { bias: 'unbiased' } } } },
    'gi-env': { ...base, integrator: { restir: { gi: {} }, envMap: true, envSampling: 'importance' } },
    'gi-pbr': { ...base, integrator: { restir: { gi: {} }, materials: pbr } },
    'gi-tex': { ...tex, integrator: { restir: { gi: {} } } },
    'gi-tex-mask': { ...tex, integrator: { restir: { gi: {} }, alphaMask: true } },
    'gi-tex-pbr-mask': { ...tex, integrator: { restir: { gi: {} }, alphaMask: true, materials: pbr } },
    'gi-realtime': { ...base, integrator: { restir: { sharedHit: true, gi: {} }, sampler: 'bluenoise', frame: true } },
  };
  for (const [name, o] of Object.entries(sets)) {
    variants[`restir-shade-${name}`] = () => ptMegakernelWgsl(caps, o as never);
    variants[`restir-passes-${name}`] = () => ptRestirBuild(caps, o as never).code;
    if (name.startsWith('gi')) variants[`restir-gipasses-${name}`] = () => ptRestirBuild(caps, o as never, 'gi').code;
  }
  return variants;
}

/**
 * MaterialX codegen (P5, `integrator.materialx`): the megakernel and the wavefront shade kernel of the two codegen scenes' graphs (`mtlx-proc`: position-driven, no image; `mtlx-uv`: three
 * images and a normal map), OpenPBR mode with the layered albedo lobes. A kernel without `materialx` is byte-identical to before, so these are new files only.
 */
export function materialxKernelVariants(caps: Caps, scenePacking?: SceneCopyPacking): KernelVariants {
  const layout = { normals: true, uvs: true, positions: true };
  const bucket = (srgb: boolean) => ({ width: 128, height: 128, colorSpace: srgb ? ('srgb' as const) : ('linear' as const), wrap: 'repeat' as const, layers: 1, mipLevels: 8 });
  const textures = { buckets: [bucket(false), bucket(true)] };
  const base = scenePacking ? { format: {}, layout, textures, scenePacking } : { format: {}, layout, textures };
  const pbr = { features: { mix: true, thin: true, layered: true, medium: false }, layered: { layering: 'albedo' as const, albedoBase: 'internal' as const } };
  const program = (doc: string) => mtlxProgramsWgsl([{ material: 1, mtl: loadMtlxMaterial(doc) }], { textureSlot: (r) => (r.file.includes('checker') ? 1 : 0) });
  const variants: KernelVariants = {};
  for (const [name, doc] of Object.entries({ 'mtlx-proc': DOC_PROC, 'mtlx-uv': DOC_UV })) {
    const p = program(doc);
    const o = { ...base, integrator: { materials: pbr, materialx: { wgsl: p.wgsl, normal: p.normal } } };
    variants[name] = () => ptMegakernelWgsl(caps, o as never);
    variants[`wf-${name}-shade`] = () => ptWavefrontBuild(caps, o as never).shade.code;
  }
  return variants;
}

/**
 * VDB-P1.13: grid media read from a `@pmndrs/vdb` pool (`volumes.gridSource: 'nanovdb'`): the megakernel (`vol-grid-nanovdb*`) and the wavefront kernels
 * (`wf-vol-grid-nanovdb*-<kernel>`) of the global majorant, the brick walk, the brick walk with minima (decomposition) and (#70) the `nodeMax` walk. `moduleWgsl` is `nanovdbModuleWgsl` of
 * `bench/scenes/volumes/vdb-nanovdb.ts`, passed in so this file does not import `@pmndrs/vdb` (the kernel-compile page loads it by URL, as the adapter does). New files only.
 */
export function nanovdbKernelVariants(caps: Caps, moduleWgsl: (o: { brick: boolean; minima: boolean; walk?: 'brick' | 'nodeMax' }) => string, scenePacking?: SceneCopyPacking): KernelVariants {
  const layout = { normals: true, uvs: false, positions: true };
  const materials = [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }];
  const media = [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3, grid: { resolution: [8, 8, 8], worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1, gridId: 0 } }];
  const sets: Record<string, { brick: boolean; minima: boolean; walk?: 'nodeMax'; extra: object }> = {
    'vol-grid-nanovdb': { brick: false, minima: false, extra: {} },
    'vol-grid-nanovdb-brick': { brick: true, minima: false, extra: { majorant: 'brick' } },
    'vol-grid-nanovdb-brick-decomp': { brick: true, minima: true, extra: { majorant: 'brick', freeFlight: 'decomposition' } },
    // #70: the walk over the tree's node maxima (vendored reader, no brick range)
    'vol-grid-nanovdb-nodemax': { brick: true, minima: false, walk: 'nodeMax', extra: { majorant: 'brick' } },
  };
  const variants: KernelVariants = {};
  for (const [name, s] of Object.entries(sets)) {
    const options = (): object => {
      const o = { format: {}, layout, integrator: { volumes: { media, materials, gridSource: 'nanovdb', nanovdb: { wgsl: moduleWgsl({ brick: s.brick, minima: s.minima, ...(s.walk ? { walk: s.walk } : {}) }) }, ...s.extra } } };
      return scenePacking ? { ...o, scenePacking } : o;
    };
    variants[name] = () => ptMegakernelWgsl(caps, options() as never);
    for (const kernel of ['camera', 'intersect', 'shade', 'shadow', 'args'] as const) variants[`wf-${name}-${kernel}`] = () => ptWavefrontBuild(caps, options() as never)[kernel].code;
  }
  return variants;
}
