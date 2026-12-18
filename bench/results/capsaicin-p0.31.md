# Capsaicin as a native peer (P0.31, issue #49), 2026-12-18

AMD Capsaicin v1.3 (`914b915`, MIT, D3D12 + DXR), built and run on the Windows laptop's RTX 3060 Laptop GPU (driver 592.00). Capsaicin is a PEER, not a reference (D36):
these numbers cross-check our images and give a native hardware-RT speed baseline; they gate nothing. How to build and run: `bench/references/README.md`
("AMD Capsaicin"). Conventions and approximations: DIVERGES V970-V974.

## Quality: matched images

Two Capsaicin builds of the same shaders:

- `capsaicin`: stock reference path tracer. Every non-metal has an F0 0.04 GGX lobe, and the diffuse carries Hammon's compensation factor (V970).
- `capsaicin-lambert`: `reference_pt_disable_specular_materials=true` plus `capsaicin-lambert.patch`, which takes the Hammon factor out of the disabled-specular branches. This is a plain Lambert integrator, the model of our Tier 0 scenes.

Both use 16 samples per frame (4096 spp = 256 frames, Sponza 1024 spp = 64 frames), our scene's `maxDepth` as `reference_pt_bounce_count`, and Russian roulette at our `rrStartDepth` (off where we have none). Images are the f16 `Color` AOV. One-sided emitters get a black twin 5e-5 m behind them, because Capsaicin emits from both faces (V971). The quad-light and Cornell rows were re-rendered with the twin on 2026-12-18.

Means are image means (R G B). The pbrt and Mitsuba means come from the committed `bench/references/agreement.md`: their PFMs are on the Mac, not here. "ours" is our own `pt-megakernel` render on this laptop.

| scene | spp | capsaicin (stock) | capsaicin-lambert | pbrt-v4 | Mitsuba 3 | ours | analytic |
|---|---|---|---|---|---|---|---|
| furnace-diffuse | 4096 | 0.51673 (+3.35%) | 0.49988 (-0.023%) | 0.50000 | 0.50000 | | 0.5 |
| quad-light, plane vs closed form | 4096 | +3.54% (mean px +3.86%) | -0.04% (mean px -0.05%) | -0.009% | -0.008% | | closed form |
| quad-light, image mean | 4096 | 0.2132 | 0.20590 | 0.20588 | 0.20588 | | |
| furnace-conductor | 4096 | 0.6902 | (metal, stock only) | 0.69285 | 0.69040 | | |
| cornell | 4096 | 0.2195 0.1533 0.06316 | 0.2128 0.1488 0.06148 | 0.21194 0.14797 0.060254 | 0.21277 0.14881 0.061487 | 0.21275 0.14880 0.061483 | |
| sponza-white | 1024 | 0.2643 0.2579 0.2567 | 0.2459 0.2401 0.2394 | 0.24590 0.24024 0.23939 | 0.24646 0.24077 0.23987 | 0.2461 0.2405 0.2396 | |

Cornell, per pixel against our 4096 spp render (`capsaicin-compare.ts`):

| test | relMSE | SMAPE | rel bias |
|---|---|---|---|
| ours at 1024 spp (noise floor of the comparison) | 4.37e-5 | 0.0050 | +1.7e-5 |
| capsaicin-lambert 4096 | 2.90e-5 | 0.0038 | +1.5e-4 |
| capsaicin stock 4096 | 1.30e-3 | 0.0380 | +3.1e-2 |

Sponza-white, per pixel against our own 1024 spp render (both images are 1024 spp, so the relMSE is about twice a single image's noise; a 1024 spp Sponza reads ~8e-3 against a 4096 spp reference, CLAUDE.md Traps):

| test | relMSE | SMAPE | rel bias |
|---|---|---|---|
| capsaicin-lambert 1024 | 1.04e-2 | 0.065 | -1.0e-3 |
| capsaicin stock 1024 | 1.76e-2 | 0.078 | +7.3e-2 |

Reading:

- **Stock Capsaicin is not a Lambert renderer.** It reads 3.3-3.5% bright on every diffuse test and 7.5% on Sponza-white (many bounces compound it). Do not read that as a sampling bias: the NEE-only and BSDF-only runs (`reference_pt_disable_nee` / `_nee_only`) agree with each other.
- **The patched Lambert run agrees with everything.** It hits both closed forms within f16 output precision. Its Cornell relMSE against ours sits at our own 1024 spp noise floor. Its Sponza-white mean is within 0.01-0.02% of pbrt's.
- **Cornell matches ours to the noise once the lamp's back is black.** In 64 px blocks it is within ±0.04% everywhere except the two lamp blocks (+0.4%, silhouette pixels). Without the twin, the back face lit the 0.1 mm lamp-ceiling gap: +0.1% overall, +0.2-0.3% along the ceiling and +6% in the lamp blocks. Capsaicin, Mitsuba and ours agree to 4 digits; pbrt is 0.4% lower on this scene for all three.
- **The conductor furnace** (stock, F0 from the glTF base colour) reads -0.38% against pbrt's exact Fresnel and -0.03% against Mitsuba.

## GI-1.2 on Sponza-white (one frame, 720p)

`--start-renderer-index 0`, benchmark of 400 frames after 100 warm-up frames, on Capsaicin's own camera path and TAA. The image is `bench/references/sponza-white/capsaicin-gi1-1spp.pfm` (git-ignored). It is an inexact peer of our real-time chain (V974, D20), so there is no relMSE row.

## Timing (best effort, 2026-12-18 08:49-09:00)

RTX 3060 Laptop, driver 592.00. The card started at 51 °C and 0% load, with only the maintainer's own browser on it; it was cooled below 65 °C before every run. Two interleaved rounds (`capsaicin-timing/run.sh`), each round Capsaicin stock, Capsaicin Lambert, then ours per scene. Capsaicin's numbers are the mean of its own per-frame GPU timestamps after the first 32 frames (16 on Sponza). Ours is `pt-megakernel` `ms_per_spp` from `matrix.ts` (wall time of the timed render, in Chrome / D3D12). Both renderers run the scene's `maxDepth` without Russian roulette (Cornell 32; Sponza 8 with roulette from about depth 4 in both (Capsaicin rolls when bounce > `reference_pt_min_rr_bounces`, so the start may differ by one vertex)).

Caveat: this run did NOT hold the shared bench lock (`gi/tools/reference/bench-lock.ts`), and the gi session reported the card at 89 °C and 600-900 MHz during our Sponza runs. The after-run clocks agree: 247-1612 MHz on Sponza, 1942-2040 MHz on Cornell. So Cornell is a usable best-effort row; the Sponza rows are thermally limited and not a ratio to quote.

| scene | renderer | film | ms / spp, round 1 | ms / spp, round 2 | ours ÷ Capsaicin (Lambert) |
|---|---|---|---|---|---|
| cornell | Capsaicin ref PT, Lambert | 512² | 2.26 (frames 1.95-2.46) | 2.40 (1.99-2.73) | |
| cornell | Capsaicin ref PT, stock | 512² | 3.23 | 3.19 | |
| cornell | ours, pt-megakernel | 512² | 16.4 | 22.2 | **7.3x / 9.3x** |
| sponza-white | Capsaicin ref PT, Lambert | 1280×720 | 6.0 (fastest frame 3.3) | 7.5 (3.3) | thermally limited |
| sponza-white | Capsaicin ref PT, stock | 1280×720 | 6.5 (3.5) | 8.7 (3.9) | thermally limited |
| sponza-white | ours, pt-megakernel | 1280×720 | 109 | 144 | ~18-19x, thermally limited |

| GI-1.2, sponza-white 1280×720, 500 frames after 100 warm-up | round 1 | round 2 |
|---|---|---|
| GI-1.2 passes (ms / frame, min-max) | 3.94 (3.40-4.75) | 3.99 (3.37-4.76) |
| visibility buffer | 1.05 | 1.07 |

Reading: on Cornell, Capsaicin's hardware ray tracing (DXR) runs the same Lambert integrator 7-9x faster per sample than our WebGPU software-BVH megakernel on the same GPU. The two rounds of ours differ by 35%: the card heats within a run, so quote the range, not a single value.

### Sponza second pass (2026-12-18 12:42-12:49, under the bench lock)

Three rounds with rotating order, each run in its own `bench-lock.ts` hold. Every run started at 67-69 °C (the lock's < 70 °C gate). Renders were short: Capsaicin 256 spp = 16 frames, mean of frames 4-16, about 1 s of GPU; ours 128 spp, about 20 s. The lock marked all nine runs INVALID: 67-97% of loaded samples were thermally throttled, with a median SM clock under load of 440-860 MHz for Capsaicin and 360-490 MHz for ours (a cool card runs about 2 GHz). This laptop does not hold its clock on Sponza at the temperatures it idles at here; waiting for a colder start was tried and dropped (it takes hours and would change little).

| round | Capsaicin Lambert ms / spp | Capsaicin stock ms / spp | ours ms / spp | ours ÷ Capsaicin Lambert |
|---|---|---|---|---|
| 1 | 3.09 | 3.15 | 146 | 47x |
| 2 | 3.02 | 3.25 | 172 | 57x |
| 3 | 3.02 | 3.63 | 180 | 60x |

**Best-effort reading for Sponza-white:** ours is about 18-60x slower per sample than Capsaicin's DXR path tracer on this GPU. Capsaicin's short renders ran at higher clocks than our 20 s ones (it heats less in 1 s), so the 47-60x of the second pass overstates the gap. The ~18x of the first pass compares longer, equally hot renders. Neither is a quiet number. Cornell (7-9x, clocks near 2 GHz) is the trustworthy ratio. Sponza's larger gap is plausible: a scene of 262k triangles needs a deeper software BVH walk, where Capsaicin's hardware traversal gains most.

The first attempt (2026-12-17, 307 MHz at 89-97 °C, other projects' jobs on the card) read 5-20x slower than these; its numbers are dropped.

## Not done

- **env-sphere**: Capsaicin reads `.hdr` files only, and our export has no equirect HDR writer yet (P0.31c).
- **furnace-dielectric**: not exported (glass in Capsaicin is out of scope for a Lambert peer).
- **pbrt / Mitsuba per-pixel scores**: their PFMs are not on this machine. Means only, from `agreement.md`.
