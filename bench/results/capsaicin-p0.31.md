# Capsaicin as a native peer (P0.31, issue #49), 2026-12-18

AMD Capsaicin v1.3 (`914b915`, MIT, D3D12 + DXR), built and run on the Windows laptop's RTX 3060 Laptop GPU (driver 592.00). Capsaicin is a PEER, not a reference (D36):
these numbers cross-check our images and give a native hardware-RT speed baseline; they gate nothing. How to build and run: `bench/references/README.md`
("AMD Capsaicin"). Conventions and approximations: DIVERGES V970-V974.

## Quality: matched images

Two Capsaicin builds of the same shaders:

- `capsaicin`: stock reference path tracer. Every non-metal has an F0 0.04 GGX lobe, and the diffuse carries Hammon's compensation factor (V970).
- `capsaicin-lambert`: `reference_pt_disable_specular_materials=true` plus `capsaicin-lambert.patch`, which takes the Hammon factor out of the disabled-specular branches. This is a plain Lambert integrator, the model of our Tier 0 scenes.

Both use 16 samples per frame (4096 spp = 256 frames, Sponza 1024 spp = 64 frames), our scene's `maxDepth` as `reference_pt_bounce_count`, and Russian roulette at our `rrStartDepth` (off where we have none). Images are the f16 `Color` AOV.

Means are image means (R G B). The pbrt and Mitsuba means come from the committed `bench/references/agreement.md`: their PFMs are on the Mac, not here. "ours" is our own `pt-megakernel` render on this laptop.

| scene | spp | capsaicin (stock) | capsaicin-lambert | pbrt-v4 | Mitsuba 3 | ours | analytic |
|---|---|---|---|---|---|---|---|
| furnace-diffuse | 4096 | 0.51673 (+3.35%) | 0.49988 (-0.023%) | 0.50000 | 0.50000 | | 0.5 |
| quad-light, plane vs closed form (emitter mask +2 px) | 4096 | +3.54% (mean px +3.85%) | -0.04% (mean px -0.03%, max 3.2%) | -0.009% | -0.008% | | closed form |
| furnace-conductor | 4096 | 0.6902 | (metal, stock only) | 0.69285 | 0.69040 | | |
| cornell | 4096 | 0.2200 0.1536 0.06330 | 0.2132 0.1492 0.06162 | 0.21194 0.14797 0.060254 | 0.21277 0.14881 0.061487 | 0.21275 0.14880 0.061483 | |
| sponza-white | 1024 | 0.2643 0.2579 0.2567 | 0.2459 0.2401 0.2394 | 0.24590 0.24024 0.23939 | 0.24646 0.24077 0.23987 | 0.2461 0.2405 0.2396 | |

Cornell, per pixel against our 4096 spp render (`capsaicin-compare.ts`):

| test | relMSE | SMAPE | rel bias |
|---|---|---|---|
| ours at 1024 spp (noise floor of the comparison) | 4.37e-5 | 0.0050 | +1.7e-5 |
| capsaicin-lambert 4096 | 4.09e-5 | 0.0040 | +2.3e-3 |
| capsaicin stock 4096 | 1.36e-3 | 0.0385 | +3.3e-2 |

Sponza-white, per pixel against our own 1024 spp render (both images are 1024 spp, so the relMSE is about twice a single image's noise; a 1024 spp Sponza reads ~8e-3 against a 4096 spp reference, CLAUDE.md Traps):

| test | relMSE | SMAPE | rel bias |
|---|---|---|---|
| capsaicin-lambert 1024 | 1.04e-2 | 0.065 | -1.0e-3 |
| capsaicin stock 1024 | 1.76e-2 | 0.078 | +7.3e-2 |

Reading:

- **Stock Capsaicin is not a Lambert renderer.** It reads 3.3-3.5% bright on every diffuse test and 7.5% on Sponza-white (many bounces compound it). Do not read that as a sampling bias: the NEE-only and BSDF-only runs (`reference_pt_disable_nee` / `_nee_only`) agree with each other.
- **The patched Lambert run agrees with everything.** It hits both closed forms within f16 output precision. Its Cornell relMSE against ours sits at our own 1024 spp noise floor. Its Sponza-white mean is within 0.01-0.02% of pbrt's.
- **The remaining +0.1-0.3% on Cornell sits on the ceiling and at the lamp's silhouette.** In 64 px blocks it is +0.1% everywhere, +0.2-0.3% along the ceiling, and +6% in the two blocks around the lamp, where the edge pixels read 10.56 vs 10.28 and 9.57 vs 8.65. Capsaicin's lamp emits from both faces (V971), and its back sits 0.1 mm below the ceiling. Capsaicin and our render are both 0.4% above pbrt and match Mitsuba, so this is not a difference from the references.
- **The conductor furnace** (stock, F0 from the glTF base colour) reads -0.38% against pbrt's exact Fresnel and -0.03% against Mitsuba.

## GI-1.2 on Sponza-white (one frame, 720p)

`--start-renderer-index 0`, benchmark of 400 frames after 100 warm-up frames, on Capsaicin's own camera path and TAA. The image is `bench/references/sponza-white/capsaicin-gi1-1spp.pfm` (git-ignored). It is an inexact peer of our real-time chain (V974, D20), so there is no relMSE row.

## Timing: invalid this session (throttled)

Every run on 2026-12-18 had the RTX 3060 at 89-97 °C with the SM clock pinned at 307 MHz (software thermal slowdown; a cool card runs at 1.5-2.0 GHz). The card was already at 100% utilisation before our runs: another project's Blender bake and several headless Chromes. Only the sidecars' `host.gpuBefore` / `gpuAfter` are recorded. The table is kept to show the shape (per-frame GPU time from Capsaicin's own timestamp CSV), NOT as a speed result:

| scene | renderer | film | samples / frame | GPU ms / frame (throttled) | ms / spp (throttled) |
|---|---|---|---|---|---|
| cornell | ref PT stock | 512² | 16 | 245.7 | 15.4 |
| cornell | ref PT lambert | 512² | 16 | 163.0 | 10.2 |
| sponza-white | ref PT stock | 1280×720 | 16 | 672.7 | 42.0 |
| sponza-white | ref PT lambert | 1280×720 | 16 | 1164.2 | 72.8 |
| sponza-white | GI-1.2 total pass | 1280×720 | 1 | 24.1 (min 12.3, max 35.1) | |
| sponza-white | visibility buffer | 1280×720 | 1 | 6.6 | |

These are single captured frames, except the GI-1.2 rows, which average 400 frames. Two of them run against the expected direction (Sponza Lambert slower than stock, Cornell stock slower than Lambert), and those rows were taken minutes apart at different temperatures. This is the clock wandering, not the integrator. Equal-time numbers against ours wait for the quiet pass (TASKS P0.31a): a cool card, no foreign GPU processes, paired runs on one boot, `bench-lock.ts` around both.

## Not done

- **env-sphere**: Capsaicin reads `.hdr` files only, and our export has no equirect HDR writer yet (P0.31c).
- **furnace-dielectric**: not exported (glass in Capsaicin is out of scope for a Lambert peer).
- **pbrt / Mitsuba per-pixel scores**: their PFMs are not on this machine. Means only, from `agreement.md`.
