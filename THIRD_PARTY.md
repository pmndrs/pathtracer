# Third-party code and assets

Everything in this repo that was ported, adapted or downloaded from somewhere else, and everything we only run.
Rules are in [CLAUDE.md](CLAUDE.md) (Licences and clean room). Keep this file current when you port something; record
the technical departure in [DIVERGES.md](DIVERGES.md) as well.

Last checked: 2026-11-13, by reading file headers (`grep -rniE "ported|adapted|licen|BSD|MIT|Apache"`).

## 1. Ported or adapted code

### 1.1 From our own sibling repos (MIT, same author, Dennis Smolek)

No licence obligation beyond keeping this record; listed so the lineage is not lost. Sibling commits are the HEAD at
the time of this check, not necessarily the commit each file was ported from.

| Our file | Source | Licence | Source commit (at check) | Notes |
|---|---|---|---|---|
| `bench/runner/run.ts` | `~/Developer/bvh/tests/gpu/run.ts` | MIT | bvh `498a6c1` | One result per run instead of pass/fail pages |
| `bench/runner/chrome.ts` | `~/Developer/bvh/tests/gpu/chrome.ts` | MIT | bvh `498a6c1` | macOS first, Apple/AMD choices |
| `bench/runner/cdp.ts` | `~/Developer/bvh/tests/gpu/cdp.ts` | MIT | bvh `498a6c1` | |
| `bench/runner/cleanup.ts` | `~/Developer/bvh/tests/gpu/cleanup.ts` | MIT | bvh `498a6c1` | |
| `bench/runner/evaluate.ts` | `~/Developer/bvh/tests/gpu/evaluate.ts` | MIT | bvh `498a6c1` | |
| `bench/runner/session.ts` | `~/Developer/bvh/tests/gpu/session.ts` | MIT | bvh `498a6c1` | page URL + args, `BenchReport` |
| `bench/runner/server.ts` | `~/Developer/bvh/tests/gpu/server.ts` | MIT | bvh `498a6c1` | adds the PFM image upload endpoint |
| `bench/runner/measured-commit.ts` | `~/Developer/bvh/tests/gpu/measured-commit.ts` | MIT | bvh `498a6c1` | |
| `bench/runner/clock-note.ts` (+ test) | `~/Developer/webgpu-ddgi/tools/gpu/clock-note.ts`, via `~/Developer/bvh/tests/gpu/clock-note.ts` | MIT | ddgi `9dddefe`, bvh `498a6c1` | `PT_` env names, live sampler, our CSV row builder |
| `bench/runner/contract.ts` | shape follows `~/Developer/bvh/tests/gpu/contract.ts` | MIT | bvh `498a6c1` | reduced to what the bench needs |
| `bench/runner/page-client.ts` | shape follows `~/Developer/bvh/tests/gpu/client.ts` | MIT | bvh `498a6c1` | |
| `packages/raytracer/src/scene/scene-copy.ts`, `constants.ts`, `gpu.ts` | layout ideas from `~/Developer/webgpu-ddgi/packages/ddgi-core/src/platform/scene/` (table + header + fixed records, none sentinel); `ContentHasher` adapted from its `scene-fingerprint.ts` | MIT | ddgi working tree 2026-11-14 | V29, V30; records and light table are new |
| `bench/runner/gpu-lock.ts` (+ test) | same protocol as `~/Developer/Denoiser/tools/gpu-lock.sh` (a shell script, reimplemented in TypeScript) | MIT | Denoiser `7014384` | takes over locks of dead owners (V5) |
| `bench/metrics/flip.ts` | `~/Developer/Denoiser/examples/realtime-denoiser/src/flip.ts` (our own implementation), written after NVIDIA's FLIP reference | MIT (ours), reference BSD-3, see 1.2 | Denoiser `7014384` | LDR-FLIP only; reference is `github.com/NVlabs/flip` |

Ideas, not code (no licence issue, kept for lineage): `bench/runner/csv.ts` columns follow `~/Developer/webgpu-ddgi/bench/results`;
`bench/runner/stats.ts` (ABBA, median of blocks) and `bench/pages/timer-calibration.ts` follow
`~/Developer/upscaler` (`scripts/measure-timer-overhead.mjs`, `bench/timer-overhead.html`); `packages/raytracer/src/contract/ray.ts`
mirrors the `@pmndrs/bvh` GPU layout v2 (`~/Developer/bvh/src/trace/layout.ts`). All of those siblings are MIT, same author.

### 1.2 FLIP (NVIDIA), BSD-3-Clause

- Algorithm and constants: Andersson, Nilsson, Akenine-Moller, Oskarsson, Astrom, Fairchild, "FLIP: A Difference Evaluator
  for Alternating Images", HPG 2020.
- Reference implementation: <https://github.com/NVlabs/flip>, BSD-3-Clause, Copyright (c) 2020-2024 NVIDIA CORPORATION &
  AFFILIATES (the upstream LICENSE at HEAD says 2020-2025). Pinned: commit `d3ab02a4425eb167d8a4021b382a2bafc6e6c838`
  (flip 1.7); validated against its images and its pip package `flip-evaluator` 1.7 (TASKS P0.14, DIVERGES V6).
- What we have: `bench/metrics/flip.ts`, an LDR-FLIP port through our Denoiser implementation (see 1.1), plus HDR-FLIP
  (P0.14: exposure range, tonemap coefficients and per-pixel max over exposures follow `FLIP.h` of the pinned commit;
  `flip-parallel.ts`/`flip-worker.ts` are ours). No NVIDIA source file is copied verbatim; the pipeline and the
  constants follow the reference, so we carry the BSD-3 notice.
- Licence text: [licenses/NVlabs-FLIP-BSD-3-Clause.txt](licenses/NVlabs-FLIP-BSD-3-Clause.txt), verbatim from the pinned commit.
- Not used: the reference's PyTorch/C++/CUDA code. The clone and the pip venv live in `.cache/flip-validation/` (git-ignored) and are only used to produce validation outputs.

### 1.3 pbrt-v4, Apache-2.0

| Our file | Source | Licence | Notes |
|---|---|---|---|
| `packages/pathtracer/src/bsdf/bsdf.ts`, `bsdf-wgsl.ts` | pbrt-v4 <https://github.com/mmp/pbrt-v4>, commit `b0bdf461`: `src/pbrt/bxdfs.h`, `bxdfs.cpp`, `util/scattering.h` | Apache-2.0, Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob, Greg Humphreys | Diffuse, conductor and dielectric BxDFs, Trowbridge-Reitz, FrDielectric, FrComplex, Refract, ported to TS and WGSL and restructured (DIVERGES V28). Licence text: [licenses/pbrt-v4-Apache-2.0.txt](licenses/pbrt-v4-Apache-2.0.txt) |
| `packages/pathtracer/src/bsdf/layered.ts`, `layered-wgsl.ts` (P2.21) | pbrt-v4, same commit: `src/pbrt/bxdfs.h` (`LayeredBxDF::f`, `Sample_f`, `PDF`, `CoatedDiffuseBxDF`), `bxdfs.cpp` (`DielectricBxDF` with `BxDFReflTransFlags`) | Apache-2.0, same copyright | `layering: 'stochastic'`: the random walk specialised to dielectric-over-diffuse, twoSided, no medium; per-channel Fresnel scale for OpenPBR `specular_weight/color`; PCG hash RNG instead of pbrt's `RNG` (DIVERGES V58). `CoatedConductorBxDF` (P2.23): the same walk with a `ConductorBxDF` bottom (delta-bottom rules, eta and k divided by the interface eta, DIVERGES V73). Read from `.cache/native/pbrt-v4`. The albedo layering is ours, from the OpenPBR specification (Apache-2.0, text only, no code) and Karis 2013 / Weidlich-Wilkie 2007 (formulas), DIVERGES V57 |
| `packages/raytracer/src/scene/light-tree.ts` (P2.35) | pbrt-v4, same commit: `lightsamplers.h` / `lightsamplers.cpp` (`BVHLightSampler`: `LightBounds`, `Importance`, bucketed `buildBVH`, `PMF` by bit trail), `util/vecmath.h` (`DirectionCone` union, `BoundSubtendedDirections`); Conty Estevez and Kulla, "Importance Sampling of Many Lights with Adaptive Tree Splitting", HPG 2018 | Apache-2.0, same copyright | Re-implemented in TS and WGSL (not copied), departures in DIVERGES V510-V514. ThreeRT's `ltree.rs` was not opened (fenced clone, D35) |
| `packages/pathtracer/src/spectral/` (P5) | pbrt-v4, same commit: `util/spectrum.h` (`SampleVisibleWavelengths`, `VisibleWavelengthsPDF`, `RGBUnboundedSpectrum`, `RGBIlluminantSpectrum`, `TerminateSecondary`), `util/colorspace.h` (`RGBToSpectrumTable::operator()`), `materials.h` (dispersive `DielectricMaterial`) | Apache-2.0, same copyright | The wavelength density and its inverse CDF constants, the table lookup (layout, z nodes, trilinear) and the unbounded / illuminant conventions are pbrt's, re-implemented in TS / WGSL. The table itself is fitted by our own Gauss-Newton code written from Jakob and Hanika, "A Low-Dimensional Function Space for Efficient Spectral Upsampling" (EGSR 2019); the reference `rgb2spec_opt` code was not opened. CIE 1931 CMFs: CVRL; D65: CIE 15 as in colour-science (BSD-3, see `cie1931.ts`). Dispersion: KHR_materials_dispersion + a Cauchy law (same as `bench/exporters/openpbr.ts`). |

Also from pbrt-v4, re-implemented in WGSL (not copied): the integrator structure (`PathIntegrator::Li` / `SampleLd`:
emission before the depth check, `etaScale`, the RR formula), `SampleUniformTriangle`, the power heuristic
(`packages/pathtracer/src/integrator/`, `packages/raytracer/src/scene/light-sample.ts`).

Papers (formulas only, our code): Wächter and Binder, "A Fast and Robust Method for Avoiding Self-Intersection" (Ray
Tracing Gems ch. 6; written from the paper's description, no book text or code, D16); Burley, "Practical Hash-based
Owen Scrambling", JCGT 2020; Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020 (PCG debug sampler); Heitz, "Sampling the GGX Distribution of Visible Normals", JCGT 2018 (standard VNDF,
as pbrt-v4 implements it); Dupuy and Benyoub, "Sampling Visible GGX Normals with Spherical Caps", HPG 2023
(`vndf: 'cap'`); Duff et al., "Building an Orthonormal Basis, Revisited", JCGT 2017 (`ptFrameFromNormal`).
Mitsuba 3 code was not read for the BSDFs.

### 1.5 ltc-sheen (Zeltner, Burley, Chiang) and glTF-Sample-Renderer, Apache-2.0

| Our file | Source | Licence | Notes |
|---|---|---|---|
| `packages/pathtracer/src/bsdf/fuzz-table.ts`, `fuzz.ts`, `fuzz-wgsl.ts` (P2.25) | <https://github.com/tizian/ltc-sheen>: `fitting/python/data/ltc_table_sheen_volume.cpp` (the 32 x 32 LTC table, copied as numbers) and `pbrt-v3/src/materials/sheenltc.cpp` (table lookup, LTC evaluation and sampling, re-written in TypeScript/WGSL) | Apache-2.0, Copyright Tizian Zeltner, Brent Burley, Matt Jen-Yuan Chiang | The fuzz BRDF OpenPBR 1.1.2 recommends (spec, Fuzz section). |
| `packages/pathtracer/src/bsdf/thinfilm.ts`, `thinfilm-wgsl.ts` (P2.27) | <https://github.com/KhronosGroup/glTF-Sample-Renderer> `source/Renderer/shaders/iridescence.glsl` (`evalIridescence`, `evalSensitivity`, the Gaussian fit constants of the CIE 1931 curves in Fourier space), after Belcour and Barla, "A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence", SIGGRAPH 2017 | Apache-2.0, Copyright the Khronos Group | Re-written in TypeScript/WGSL; DIVERGES V82 lists the changes (white balance, thickness units). |

### 1.6 ACES filmic curve fit (Krzysztof Narkowicz, 2016)

`examples/shared/present.ts` tone maps with the five-constant fit from Narkowicz's blog post "ACES Filmic Tone Mapping Curve"
(<https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/>), a published formula used across engines. Cited in the
shader; examples only, not part of the packages.

### 1.7 Blender Cycles (Blender Foundation), Apache-2.0

| Our file | Source | Licence | Notes |
|---|---|---|---|
| `packages/pathtracer/src/volume/volume-wgsl.ts` (`ptVolTele`), `volume.ts` (`telescopingTransmittance`) | Blender Cycles `intern/cycles/kernel/integrator/shade_volume.h` (`volume_transmittance`) and `kernel/sample/mapping.h` (`sample_geometric_distribution`), after Misso, Bitterli, Georgiev, Jarosz 2022 (local clone `research/sources/native/cycles` (2026-11-11)) | Apache-2.0 (Blender Foundation; SPDX header) | Re-implementation of the structure (order distribution r = 0.9, cut-off at order 4, interleaved-half debiasing term) per brick DDA cell with the analytic minorant; k capped at 64; the shared order uniform is a hash of (sample index, cell). Opt-in `shadowTracking: 'telescoping'` (V2.3) |
| `packages/pathtracer/src/volume/vspg-wgsl.ts` (`volumes.guiding: 'vspg'`) | Blender Cycles `kernel/integrator/shade_volume.h` (Volume Scattering Probability Guiding) after Xu et al. 2025 | Apache-2.0 (Blender Foundation) | The contribution-ratio guide L_scatter / (L_scatter + L_transmit) of earlier samples, the 75 / 25 defensive mix with the natural probability and the natural / guided branch weights; reformulated as a guided existence decision of the first majorant collision with a per-pixel accumulator guide; no Cycles code copied |

### 1.8 jpeg-js (Eugene Ware), BSD-3-Clause; its decoder derives from pdf.js (notmasteryet), Apache-2.0

| Our file | Source | Licence | Notes |
|---|---|---|---|
| `packages/raytracer/src/gltf/jpeg.ts` (issue #52) | `jpeg-js` 0.4.4 (npm), `lib/decoder.js` | BSD-3-Clause, Copyright (c) 2014 Eugene Ware; the decoder file carries pdf.js's Apache-2.0 notice, Copyright 2011 notmasteryet | Ported to TypeScript (types, no memory caps, no XHR loader, named errors for unsupported frames); the Huffman decoding, IDCT, upsampling and colour transforms are unchanged, so the output is bit-identical to jpeg-js (`bench/scenes/image-decode.test.ts`). Both notices are in the file header. `loadGltf` uses it by default for JPEG (`exactJpeg`). |

### 1.4 Clean-room status

- NVIDIA RTX SDK repos (RTXPT, RTXDI, RTXGI, SHaRC, NRD): nothing ported. NRD code never opened.
- ThreeRT: nothing ported; its history before `5cb95f6` is fenced (authors' provenance rewrite, meshy-dev/ThreeRT#78). Rules and fences: [docs/internal/CLEAN-ROOM.md](docs/internal/CLEAN-ROOM.md).
- mutracer: nothing ported (see section 2).
- Third-party clones under `research/sources/` are read-only and git-ignored; the only code derived from them is the Apache-2.0 Cycles re-implementation in section 1.7 (attributed above), written as our own WGSL / TypeScript, not copied files.

## 2. Run, not copied (competitor and dependency packages)

Installed from npm as `bench/` devDependencies and called through their public APIs by the adapters. None of their code is
in our packages. Versions, hashes and adapter ids are kept in [bench/adapters/COMPETITORS.md](bench/adapters/COMPETITORS.md).

| Package | Version | Licence | Used by |
|---|---|---|---|
| `three-gpu-pathtracer` (Garrett Johnson) | 0.0.28 (gitHead `9f5b910d`) | MIT | `bench/adapters/tgpt-*` (`tgpt-wavefront`, `tgpt-megakernel`) |
| `three-mesh-bvh` | 0.9.18 | MIT | dependency of the above |
| `three` / `@types/three` | 0.187.0 | MIT | dependency of the above |
| `@meimu/mutracer` (github.com/pissang/mutracer, Yi Shen) | 0.3.1 | MIT | `bench/adapters/mutracer` (we never copy its code, CLAUDE.md) |
| `oidn-webgpu` | pulled by mutracer | Apache-2.0 | not loaded: we never attach a denoiser |
| `draco3d` (Google) | 1.5.9 | Apache-2.0 | `bench/scenes/gltf-decoders.ts`: `KHR_draco_mesh_compression` (decoder; the test also uses its encoder). `@types/draco3d` 1.4.10 (MIT) |
| `meshoptimizer` (Arseny Kapoulkine) | 1.3.0 | MIT | `bench/scenes/gltf-decoders.ts`: `EXT_meshopt_compression` / `KHR_meshopt_compression` (decoder; the test also uses its encoder) |
| Basis Universal transcoder `basis_transcoder.{js,wasm}` (Binomial LLC), the copy shipped in `three/examples/jsm/libs/basis/` | with `three` 0.187.0 | Apache-2.0 | `bench/scenes/gltf-decoders.ts`: `KHR_texture_basisu` (KTX2 -> RGBA8 through `createBasisKtx2Decoder`) |
| `@cwasm/webp` (libwebp compiled to WebAssembly; libwebp is BSD-3-Clause) | 0.1.5 | MIT | `bench/scenes/gltf-decoders.ts`: `EXT_texture_webp` (synchronous decode, no native build) |
| `jpeg-js` (Eugene Ware; baseline/progressive decoder derived from pdf.js, Apache-2.0) | 0.4.4 | BSD-3-Clause | `bench/scenes/image-decode.test.ts`: the oracle the package's port (1.8) is checked against. The bench decodes with the port since issue #52 |

Tooling (dev only, not shipped): vite, vitest, typescript, eslint, `@webgpu/types` (all MIT/Apache-2.0/BSD under their own
packages; see `pnpm-lock.yaml` for versions). Native reference renderers pbrt-v4 (BSD-2-Clause) and Mitsuba 3 (BSD-3-Clause)
are built under `.cache/native/` (git-ignored) and only their rendered images are used; no code or scene data is copied.

## 3. Third-party assets

| Asset | Used by | Licence | Source | Committed? |
|---|---|---|---|---|
| Sponza (glTF + `.bin`; geometry only, every material replaced by a grey Lambertian) | scene `sponza-white` (`bench/scenes/tier2/sponza-white.ts`) | Cryengine Limited License Agreement (Crytek, 2016) for the model, CC-BY-4.0 for the glTF metadata | Khronos glTF-Sample-Assets, commit `8f492390ddc7a2ae221a1369ef560589cf8c70fb`, `Models/Sponza` <https://github.com/KhronosGroup/glTF-Sample-Assets/tree/8f492390ddc7a2ae221a1369ef560589cf8c70fb/Models/Sponza> | **No.** Downloaded by `bench/assets/fetch.ts`, git-ignored under `bench/assets/downloads/`, sha256 pinned in [bench/assets/MANIFEST.json](bench/assets/MANIFEST.json). Do not commit or redistribute the model files. |
| Cornell box dimensions and colours | scene `cornell` (`bench/scenes/tier0/cornell.ts`) | measurement data, no licence file; rebuilt as our own geometry code | Goral et al., as distributed by the Cornell PCG lab | Numbers only, in our own scene code |

| pmndrs logo (`examples/shared/pmndrs-logo.svg`, `docs/logo.svg`) | examples gallery nav and favicon, docs logo | MIT (Poimandres, 2020) | pmndrs/branding, `logo.svg` on `master` <https://github.com/pmndrs/branding> | Yes (the SVG, unchanged) |
| Khronos sample models (Damaged Helmet, Sheen Chair, Toy Car, Clear Coat Test, Metal Rough Spheres, Dragon Attenuation) | example `start/gltf` | per model (CC-BY 4.0 for most; see each model's README) | Khronos glTF-Sample-Assets, commit `8f492390ddc7a2ae221a1369ef560589cf8c70fb` | **No.** Streamed by the page from raw.githubusercontent.com at that commit; never copied into the repo or the site |

Attribution line for Sponza (required by the manifest): "Sponza by Crytek (2016), via Khronos glTF-Sample-Assets".
The Cryengine licence text is fetched with the asset (`downloads/sponza/LicenseRef-CRYENGINE-Agreement.txt`); read it before
any redistribution of rendered images that show the model (reference renders are git-ignored today).

### 3.1 Tier 1 models (glTF-Sample-Assets, P2.18)

Eighteen purpose-built test models from Khronos glTF-Sample-Assets, commit `8f492390ddc7a2ae221a1369ef560589cf8c70fb`
(docs/internal/design/tier1.md section 1.1), used by the Tier 1 coverage matrix and the golden material tables
(`bench/scenes/tier1/golden/`, which hold only OpenPBR parameters derived from the models' material lists, no geometry or textures).
Downloaded by `bench/assets/fetch.ts` into `bench/assets/downloads/tier1/<Name>/` (git-ignored, **not committed**), sha256 pinned in
[bench/assets/MANIFEST.json](bench/assets/MANIFEST.json) (ids `tier1-<Name>`), each with its `LICENSE.md` and `metadata.json`. Total download
24.05 MB. CC-BY-4.0 (<https://creativecommons.org/licenses/by/4.0/>) requires attribution, given here and in each manifest entry
(`licence.attribution`); CC0-1.0 models need none but are credited anyway. Licences exclude logos and trademarks (the Khronos marks in
`DiffuseTransmissionTest` are not reproduced). The models are used unmodified; renders of them are derived works, so keep this attribution with any
published image.

| Model | Licence | Attribution | Download |
|---|---|---|---|
| `MetalRoughSpheresNoTextures` | CC0-1.0 | Metal-Rough Spheres (textureless) by Krill Gavrilov (2019, Public); CAD Model generated by Draw Harness script using Open CASCADE Technology (2019, Public) | 0.29 MB |
| `MetalRoughSpheres` | CC-BY-4.0 | Metal-Rough Spheres by Ed Mackey (2017, Analytical Graphics, Inc.) | 11.22 MB |
| `TransmissionThinwallTestGrid` | CC0-1.0 | TransmissionThinwallTestGrid by Eric Chadwick (2023, Public) | 1.19 MB |
| `TransmissionRoughnessTest` | CC-BY-4.0 | Transmission Roughness Test by Ed Mackey (2021, Analytical Graphics, Inc.) | 0.40 MB |
| `TransmissionTest` | CC0-1.0 | Transmission Test by Adobe (2020, Public) | 1.48 MB |
| `AttenuationTest` | CC-BY-4.0 | Attenuation Test by Ed Mackey (2021, Analytical Graphics, Inc.) | 0.06 MB |
| `IORTestGrid` | CC0-1.0 | IORTestGrid by Eric Chadwick (2023, Public) | 2.63 MB |
| `SpecularTest` | CC-BY-4.0 | Specular Test by Ed Mackey (2021, Analytical Graphics, Inc.) | 0.22 MB |
| `ClearCoatTest` | CC-BY-4.0 | KHR_materials_clearcoat Test by Ed Mackey (2020, Analytical Graphics, Inc.) | 0.26 MB |
| `SheenTestGrid` | CC0-1.0 | SheenTestGrid by Eric Chadwick (2023, Public) | 1.84 MB |
| `IridescenceDielectricSpheres` | CC0-1.0 | Iridescence Dielectric Spheres by Khronos (2019, Public) | 0.37 MB |
| `IridescenceMetallicSpheres` | CC0-1.0 | Iridescence Metallic Spheres by UX3D (2022, UX3D) | 0.35 MB |
| `AnisotropyStrengthTest` | CC0-1.0 | Anisotropy Strength Test by Ed Mackey (2023, Public) | 0.10 MB |
| `AnisotropyRotationTest` | CC-BY-4.0 | Anisotropy Rotation Test by Ed Mackey (2023, Analytical Graphics, Inc.) | 0.83 MB |
| `AnisotropyDiscTest` | CC0-1.0 | Anisotropy Disc Test by Eric Chadwick (2023, Public) | 0.24 MB |
| `EmissiveStrengthTest` | CC-BY-4.0 | Emissive Strength Test by Ed Mackey (2022, AGI) | 0.01 MB |
| `DispersionTest` | CC-BY-4.0 | Dispersion Test by Ed Mackey (2023, AGI) | 2.31 MB |
| `DiffuseTransmissionTest` | CC-BY-4.0 | DiffuseTransmissionTest by Eric Chadwick (2025, Darmstadt Graphics Group GmbH); Non-copyrightable logo (2015, Khronos Group); Non-copyrightable logo (2017, Khronos Group) | 0.24 MB |

Not downloaded: textures other than `guides.png` of the two iridescence models (see the manifest names: "other textures not downloaded"),
READMEs, screenshots. `DragonAttenuation`/`DragonDispersion` (Stanford licence) are not fetched.

Generated assets (`bench/assets/generated/`, env maps and noise made by our own scripts) are ours.

### 3.2 Compressed-model test pairs (glTF-Sample-Assets, S8 / P1.4c3)

Box, Duck, BrainStem, MeshoptCubeTest and CarConcept from Khronos glTF-Sample-Assets (same commit as 3.1), each with its uncompressed variant and the
Draco / meshopt / quantized / KTX2 one, for `bench/scenes/gltf-decoders.test.ts` and `node bench/gltf-decoders-check.ts`. Downloaded by
`node bench/assets/fetch.ts --only gltf-decoders-<Model>` into `bench/assets/downloads/gltf-decoders/` (git-ignored, **not committed**, 19 MB), sha256
pinned in the manifest (ids `gltf-decoders-<Model>`) with each model's `LICENSE.md`. Licences: Box and CarConcept CC-BY-4.0, MeshoptCubeTest CC0-1.0,
Duck SCEA Shared Source License 1.0, BrainStem Poser EULA (read each `LICENSE.md` before redistributing a render of them). Used unmodified.

## 4. Not yet in the tree, with a licence plan

- Blue noise landed (TASKS P0.17) as **our own code**, written from the papers: Ulichney 1993 (void-and-cluster),
  Georgiev & Fajardo 2016 (vec2 swap energy), Wolfe et al. 2022 / Donnelly et al. 2024 (separate spatial + temporal
  filters), Burley 2020 (hash-based Owen scrambling, `src/sampling/owen-sobol.ts`; only the published construction
  and its four hash constants). The textures in `packages/raytracer/assets/bluenoise/` are generated by
  `packages/raytracer/tools/bluenoise/` and are ours. No EA FAST (BSD-3) code was read or ported and no NVIDIA STBN
  code or texture is used (D16), so no notice is owed. If FAST code is ever ported, add its BSD-3 text under
  `licenses/` and a section 1 entry.
- ReSTIR DI (TASKS P4) is **our own code written from the papers**: Bitterli, Wyman, Pharr, Shirley, Lefohn, Jarosz 2020 (reservoir resampling, the biased 1/M combine, temporal and spatial reuse), Lin, Wyman, Yuksel 2022 (generalised RIS and the balance-heuristic combine), Talbot 2005 (RIS). No RTXDI / NVIDIA RTX SDK
  code was opened or ported (CLAUDE.md licence rules), and no code from Bevy Solari or Capsaicin was used either, so no notice is owed.
- Participating media (TASKS P5) is **our own code written from the papers and pbrt-v4's published design** (pbrt-v4 `VolPathIntegrator` structure and its `SampleHenyeyGreenstein`, Apache-2.0, as for THIRD_PARTY 1.3: structure and formulas, with attribution in
  `packages/pathtracer/src/volume/volume.ts`): Woodcock et al. 1965 and Novak et al. 2018 (delta / ratio tracking), Henyey and Greenstein 1941, Kutz et al. 2017 (null-collision scheme background). No Mitsuba code was read for the estimators (Mitsuba is run, not copied).
- Real VDB test asset (TASKS P5.v7): `smoke.vdb`, one of the OpenVDB sample models (`https://www.openvdb.org/download/`, **CC BY-SA 4.0**; mirrored at commit `2173458e3b6d646deee5401ec6493079b09c091c` of
  `github.com/mjurczyk/openvdb`, MIT for the repository, see pmndrs/vdb `fixtures/ATTRIBUTION.md`). It is NOT in this repository: `node bench/assets/fetch.ts --only vdb-smoke-sample` downloads it from that mirror into the git-ignored `bench/assets/downloads/vdb-samples/` (sha256 pinned in `bench/assets/MANIFEST.json`), and `node bench/scenes/volumes/vdb-grid.ts` writes a downsampled derivative to the git-ignored
  `bench/assets/generated/volumes/vdb-smoke.f32` (and `vdb-nanovdb-bake.ts` a `.nvdb` of the same voxels; ShareAlike applies to those derivatives, which are never committed or published).
  `@pmndrs/vdb` (pmndrs/vdb, MIT; its vendored `pnanovdb.wgsl` and `PNanoVDB.h` parts are Apache-2.0 with their own notices in that package) is a bench dependency: the `.vdb` parser, the NanoVDB builder and writer, and the WGSL module of `volumes.gridSource: 'nanovdb'`, whose text is generated at run time and compiled into the kernels (nothing of it is copied into this repository). Only that one model is used: the Stanford bunny volumes (research-only terms) are excluded, as WebVDB excludes them.

## MaterialX (P5)

| What | Source | Licence | Use |
|---|---|---|---|
| Node semantics (`packages/pathtracer/src/materialx/nodes.ts`): `place2d`, `tiledimage`, `normalmap`, `ramp*`, `split*`, `smoothstep`, `mix`, `remap`, `rotate2d`, `luminance` coefficients | MaterialX 1.38 standard library (`libraries/stdlib/genglsl`, `stdlib_ng.mtlx`), https://github.com/AcademySoftwareFoundation/MaterialX, read from the maintainer's checkout `~/Developer/MaterialX` | Apache-2.0 | Formulas re-implemented from the definitions (TypeScript and WGSL); no file copied. The `open_pbr_surface` / `standard_surface` / `gltf_pbr` input names come from the MaterialX libraries and the sample documents |
| Sample documents used by `bench/materialx-coverage.ts` | `~/Developer/materialx-fidelity/third_party/materialx-samples` (MIT) and `~/Developer/MaterialX/resources/Materials/Examples` (Apache-2.0) | MIT / Apache-2.0 | Read at run time from the sibling checkouts for the coverage count; not copied into this repo. Our own test documents are inline in `bench/scenes/ab/materialx-scenes.ts` and use synthetic images (`bench/scenes/materialx-images.ts`) |

## Split RC tracing support (P5.rc1)

- `rtOctEqualAreaDecode` (`packages/raytracer/src/trace/interval.ts`, WGSL and TypeScript twin) is pbrt-v4's `EqualAreaSquareToSphere` (Apache-2.0, https://github.com/mmp/pbrt-v4) after Clarberg,
  "Fast Equal-Area Mapping of the (Hemi)Sphere using SIMD", JGT 2008: the published construction, re-typed (no file copied); attribution here.
- The interval convention, the cascade arithmetic (`t_n = t0 growth^n`) and the probe / direction layout follow Freeman, Sannikov, Pitt-Francis, "Split Radiance Cascades" (arXiv 2607.20384, CC BY-SA 4.0), sections
  3.2 and 5: ideas and conventions only, no text or code; `research/papers/` holds the PDF locally (git-ignored). No code of Radiance Cascades implementations (three-rc, TypeGPU, ...) was read or used.
