# Participating media (P5): results

Run 2026-11-18 on the M5 Pro (Chrome / Metal, headless), `pt-megakernel` megakernel, 4096 spp, references pbrt-v4 `volpath` and Mitsuba 3 `llvm_ad_rgb` `volpath` at 4096 spp (their sidecars are
`bench/references/vol-*/`). Design and the estimators: [docs/internal/design/volumes.md](../../docs/internal/design/volumes.md); divergences V240-V247; tasks P5.v1-P5.v11.
**No timing here is a result**: the machine ran at load 3-60 with the GPU lock shared by six agents; wall times are provisional and unpaired.

## Scenes against pbrt and Mitsuba (relMSE eps 1e-2; floor = pbrt-vs-Mitsuba relMSE; non-finite pixels 0 everywhere)

| scene | pbrt vs Mitsuba (floor) | ours vs pbrt | ours vs Mitsuba | ours mean RGB |
|---|---|---|---|---|
| `vol-cornell-smoke` (homogeneous smoke cube, Cornell box) | 6.87e-4, relBias -0.97% | 7.16e-4, +1.01% | 1.01e-4, +0.03% | 0.21701 0.15246 0.06319 |
| `vol-milk-sphere` (scattering inside smooth glass, sun + sky) | 6.16e-5, -0.01% | 6.57e-5, -0.00% | 5.18e-5, -0.01% | 0.52371 |
| `vol-grid-cloud` (48^3 procedural grid) | 6.60e-5, 0.00% | 5.90e-5, +0.01% | 5.20e-5, +0.01% | 0.56450 |
| `vol-vdb-smoke` (WebVDB `smoke.vdb`, a real VDB, 60x115x60) | 4.84e-5, 0.00% | 3.82e-5, 0.00% | 3.71e-5, -0.00% | 0.50258 |
| `vol-vdb-smoke` from `vdb-smoke.nvdb` (`pt_grid_source=nanovdb,pt_nvdb=file`: the NanoVDB image in a `@pmndrs/vdb` pool, VDB-P1.9, 2026-11-30; references re-rendered that day, same floor) | 4.84e-5, 0.00% | 3.74e-5, 0.00% (brick majorants: 3.83e-5, 0.00%) | 3.66e-5 (brick 3.75e-5) | 0.50257 (brick 0.50258) |

The NanoVDB row (`node bench/adapters/vdb-gate.ts --report vdb-smoke-nvdb`): image mean within 2 standard errors of pbrt's ((ours - pbrt) / SE = -0.36, +0.42, +0.05 per channel; SE 3.3e-5, ours alone); the dense grid rendered in the same session reads the same 3.74e-5 (the image from the `.nvdb` equals the dense one to relMSE 6e-16, 93.7% of pixels bit-identical, and equals the image of the pool built in the page from the `.f32` bit for bit); megakernel vs wavefront per pixel <= 5.5e-7 (`wf-p5-check`, gate 7e-5). Rerun 2026-11-30 after the reader change of VDB-P1.7 (one accessor per ray segment, lower-node cache): the same numbers to the last digit, global and brick (the images of the pool kernels are bit-identical to the first build's at equal seeds).

Every cell is at or below the pbrt-vs-Mitsuba floor, i.e. the difference is the references' own noise. The 1% of the Cornell scene against pbrt is the colour of the walls (the plain `cornell` references
already differ by pbrt -0.69%: pbrt uplifts the chromatic reflectances spectrally), not the medium; against Mitsuba (RGB, like us) the mean agrees to 0.03%.

## Settings A/B (same images, two settings; V241, V243)

| A / B | scene | relMSE vs Mitsuba A | relMSE vs Mitsuba B | mean A / B |
|---|---|---|---|---|
| `volumeShadow` analytic / ratio (homogeneous shadow transmittance) | `vol-cornell-smoke` | 1.01e-4 | 1.06e-4 | 0.21701 / 0.21700 |
| same | `vol-milk-sphere` | 5.18e-5 | 5.25e-5 | 0.52371 / 0.52373 |
| `volumeMajorant` global / brick (grid) | `vol-grid-cloud` | 5.20e-5 (pbrt 5.90e-5) | 5.30e-5 (pbrt 6.15e-5) | 0.56450 / 0.56448 |
| same | `vol-grid-slab` (closed form 0.49703) | 0.49684 | 0.49666 | |

Ratio tracking through a homogeneous medium costs about 5% noise on the smoke cube (tau 2.2) and nothing measurable on the milk sphere (the shadow rays are blocked by the glass); the closed form stays the default.
The brick majorant gives the same mean and noise as the global one (the same estimator with a different majorant) and, on this dense 48^3 cloud (peak sigma_t 8.4 per metre, path length about 1 m),
was NOT faster in a provisional, unpaired wall-clock look (2.87 s vs 2.45 s for 4096 spp, load 5-55): the DDA pays off for sparse grids with a dense core, not here. Defaults stay `analytic` and `global`
until the quiet pass (QUIET-PASS row P5 media).

### Closed-form scenes: ours against pbrt / Mitsuba and the analytic value (`pt-agreement.ts --report vol-check`)

| scene | spp | relMSE vs Mitsuba (RGB) | relMSE vs pbrt-v4 | pbrt-vs-Mitsuba floor | relBias vs Mitsuba / pbrt | block-mean max / rms vs Mitsuba | image mean RGB | non-finite |
|---|---|---|---|---|---|---|---|---|
| vol-absorb-slab | 4096 | 4.99e-4 | 1.39e-3 | 1.26e-3 | 0.01% / 2.62% | 0.00% / 0.00% | 0.74076 0.44926 0.20182 | 0 |
| vol-furnace-sphere | 4096 | 4.67e-5 | 2.05e-5 | 2.75e-5 | 0.00% / 0.00% | 0.01% / 0.01% | 1.00004 1.00004 1.00004 | 0 |
| vol-furnace-sphere-back | 4096 | 4.98e-5 | 2.06e-5 | 2.88e-5 | 0.03% / 0.01% | 0.03% / 0.03% | 1.00015 1.00015 1.00015 | 0 |
| vol-slab-single | 4096 | 4.94e-5 | 6.82e-5 | 4.70e-5 | 0.02% / -0.01% | 0.00% / 0.00% | 0.84908 0.84908 0.84908 | 0 |
| vol-slab-single-oblique | 4096 | 8.31e-5 | 1.23e-4 | 7.66e-5 | 0.00% / 0.02% | 0.00% / 0.00% | 0.74924 0.74924 0.74924 | 0 |
| vol-grid-slab | 4096 | 3.11e-4 | 4.19e-4 | 3.67e-4 | 0.93% / 0.00% | 0.00% / 0.00% | 0.49684 0.49684 0.49684 | 0 |
| vol-camera-medium | 4096 | 2.33e-4 | 8.01e-3 | 8.09e-3 | -0.04% / 9.61% | 0.00% / 0.00% | 0.74074 0.20323 0.05575 | 0 |

#### Convergence (relMSE vs Mitsuba / vs pbrt) and wall time (best effort, load 3-60, shared GPU: not a timing result)

**vol-absorb-slab**: 64 spp 1.97e-2 / 2.19e-2 (10 ms); 256 spp 5.15e-3 / 6.31e-3 (28 ms); 1024 spp 1.45e-3 / 2.43e-3 (96 ms); 4096 spp 4.99e-4 / 1.39e-3 (396 ms)

- expected 0.7408182206817179 (mean only, tol 0.001): mean 0.74076, mean rel dev 3.62e-4 -> PASS
- block means (40 px) vs pbrt: max 0.00%, rms 0.00%; the references against each other: max 0.00%, rms 0.00%
- plateau (bias or reference floor): vs Mitsuba false, vs pbrt true

**vol-furnace-sphere**: 64 spp 1.39e-3 / 1.37e-3 (43 ms); 256 spp 3.58e-4 / 3.36e-4 (139 ms); 1024 spp 1.09e-4 / 8.08e-5 (543 ms); 4096 spp 4.67e-5 / 2.05e-5 (2095 ms)

- expected 1 (mean only, tol 0.001): mean 1.00004, mean rel dev 3.84e-5 -> PASS
- block means (40 px) vs pbrt: max 0.00%, rms 0.00%; the references against each other: max 0.01%, rms 0.01%

**vol-furnace-sphere-back**: 64 spp 1.44e-3 / 1.40e-3 (53 ms); 256 spp 3.68e-4 / 3.42e-4 (177 ms); 1024 spp 1.13e-4 / 8.56e-5 (673 ms); 4096 spp 4.98e-5 / 2.06e-5 (2660 ms)

- expected 1 (mean only, tol 0.001): mean 1.00015, mean rel dev 1.47e-4 -> PASS
- block means (40 px) vs pbrt: max 0.01%, rms 0.01%; the references against each other: max 0.02%, rms 0.02%

**vol-slab-single**: 64 spp 2.76e-3 / 2.77e-3 (13 ms); 256 spp 6.30e-4 / 6.47e-4 (39 ms); 1024 spp 1.53e-4 / 1.72e-4 (114 ms); 4096 spp 4.94e-5 / 6.82e-5 (361 ms)

- expected 0.8491004504449329 (mean only, tol 0.0002): mean 0.84908, mean rel dev 2.62e-5 -> PASS
- block means (40 px) vs pbrt: max 0.00%, rms 0.00%; the references against each other: max 0.00%, rms 0.00%

**vol-slab-single-oblique**: 64 spp 4.60e-3 / 4.67e-3 (14 ms); 256 spp 1.09e-3 / 1.12e-3 (43 ms); 1024 spp 2.67e-4 / 3.23e-4 (129 ms); 4096 spp 8.31e-5 / 1.23e-4 (406 ms)

- expected 0.7491837681111222 (mean only, tol 0.0002): mean 0.74924, mean rel dev 7.32e-5 -> PASS
- block means (40 px) vs pbrt: max 0.00%, rms 0.00%; the references against each other: max 0.00%, rms 0.00%

**vol-grid-slab**: 64 spp 1.21e-2 / 1.22e-2 (8 ms); 256 spp 3.13e-3 / 3.22e-3 (20 ms); 1024 spp 8.77e-4 / 9.46e-4 (53 ms); 4096 spp 3.11e-4 / 4.19e-4 (171 ms)

- expected 0.4970286437828962 (mean only, tol 0.001): mean 0.49684, mean rel dev 3.84e-4 -> PASS
- block means (40 px) vs pbrt: max 0.00%, rms 0.00%; the references against each other: max 0.00%, rms 0.00%

**vol-camera-medium**: 64 spp 7.99e-3 / 1.63e-2 (9 ms); 256 spp 2.14e-3 / 1.00e-2 (23 ms); 1024 spp 6.03e-4 / 8.46e-3 (49 ms); 4096 spp 2.33e-4 / 8.01e-3 (149 ms)

- expected 0.7408182206817178 (mean only, tol 0.001): mean 0.74074, mean rel dev 6.12e-4 -> PASS
- block means (40 px) vs pbrt: max 0.00%, rms 0.00%; the references against each other: max 0.00%, rms 0.00%
- plateau (bias or reference floor): vs Mitsuba false, vs pbrt true



## What did not match, and why

- A chromatic absorber or smoke in pbrt (`vol-absorb-slab`, `vol-camera-medium`): pbrt reads 0.718 / 9.6% off the closed form (spectral uplift of an RGB sigma, V62). The references of the scenes above use grey sigma.
- `vol-grid-slab` in Mitsuba: 0.49222 against the closed form 0.49703 (-1.0%): `gridvolume` clamps outside the cell centres where pbrt and we read zero, and this analytic grid has no zero border (V246). pbrt `uniformgrid` 0.49702.
- Mitsuba's `heterogeneous` medium emits a rare NaN sample (about 1 pixel per 3000 per 512 spp on the cloud): `mitsuba_render.py` drops that pixel's chunk and reports `nan_pixel_chunks`; the 4096 spp references of the cloud have no non-finite pixel.


## Cloud regime (P5.v13-v18, 2026-11-21, docs/internal/CLOUDS-HANDOFF.md)

Same machine and references (pbrt-v4 `volpath`, Mitsuba 3 `llvm_ad_rgb` `volpath`, 4096 spp each, ours 4096 spp `pt-megakernel`), grey sigma, maxDepth 512, no Russian roulette, sun + sky of 0.4.
relMSE here is on the channel-mean image (eps 1e-2); "at floor" = ours vs Mitsuba at most 1.25x the pbrt-vs-Mitsuba relMSE. Load 27-120 all day: no timing is a result.

### Spheres (diameter 1 m, optical diameter t, sun partly behind) and slabs (1 m, seen from above `top` or below `base`)

| scene | pbrt vs Mitsuba (floor) | ours vs pbrt | ours vs Mitsuba | relBias vs Mitsuba / pbrt | ours mean | verdict |
|---|---|---|---|---|---|---|
| `vol-cl-sph-g80-a99-t10` | 1.00e-03 | 8.39e-04 | 8.10e-04 | +0.07% / -0.07% | 0.55102 | at floor |
| `vol-cl-sph-g80-a99-t50` | 5.48e-04 | 5.36e-04 | 4.27e-04 | +0.07% / -0.02% | 0.40604 | at floor |
| `vol-cl-sph-g80-a99-t200` | 2.77e-04 | 2.14e-04 | 2.47e-04 | +0.27% / -0.04% | 0.35444 | at floor |
| `vol-cl-sph-g80-a100-t10` | 1.00e-03 | 7.77e-04 | 7.92e-04 | +0.07% / -0.09% | 0.57409 | at floor |
| `vol-cl-sph-g80-a100-t50` | 6.17e-04 | 4.98e-04 | 4.83e-04 | +0.06% / +0.02% | 0.46904 | at floor |
| `vol-cl-sph-g80-a100-t200` | 2.03e-04 | 1.23e-04 | 1.78e-04 | +0.18% / -0.01% | 0.41570 | at floor |
| `vol-cl-sph-g85-a99-t10` | 1.80e-03 | 1.51e-03 | 1.41e-03 | +0.15% / +0.06% | 0.56591 | at floor |
| `vol-cl-sph-g85-a99-t50` | 1.10e-03 | 1.07e-03 | 8.52e-04 | +0.08% / +0.04% | 0.41591 | at floor |
| `vol-cl-sph-g85-a99-t200` | 4.85e-04 | 4.14e-04 | 3.95e-04 | +0.17% / -0.08% | 0.34945 | at floor |
| `vol-cl-sph-g85-a100-t10` | 1.74e-03 | 1.41e-03 | 1.38e-03 | +0.17% / +0.08% | 0.59050 | at floor |
| `vol-cl-sph-g85-a100-t50` | 1.13e-03 | 9.39e-04 | 9.03e-04 | +0.09% / +0.04% | 0.48434 | at floor |
| `vol-cl-sph-g85-a100-t200` | 3.98e-04 | 2.70e-04 | 3.16e-04 | +0.08% / -0.03% | 0.41920 | at floor |
| `vol-cl-sph-g90-a99-t10` | 3.98e-03 | 3.24e-03 | 2.93e-03 | +0.04% / -0.03% | 0.56959 | at floor |
| `vol-cl-sph-g90-a99-t50` | 3.03e-03 | 2.90e-03 | 2.26e-03 | +0.06% / -0.10% | 0.43478 | at floor |
| `vol-cl-sph-g90-a99-t200` | 9.72e-04 | 8.78e-04 | 7.63e-04 | +0.08% / -0.05% | 0.34279 | at floor |
| `vol-cl-sph-g90-a100-t10` | 3.88e-03 | 3.11e-03 | 2.94e-03 | +0.03% / -0.02% | 0.59528 | at floor |
| `vol-cl-sph-g90-a100-t50` | 2.96e-03 | 2.35e-03 | 2.45e-03 | +0.08% / +0.02% | 0.51220 | at floor |
| `vol-cl-sph-g90-a100-t200` | 1.07e-03 | 7.70e-04 | 8.14e-04 | -0.02% / -0.09% | 0.42748 | at floor |
| `vol-cl-slab-top-g85-a99-t10` | 3.88e-03 | 3.39e-03 | 3.01e-03 | -0.00% / -0.12% | 0.63667 | at floor |
| `vol-cl-slab-top-g85-a99-t50` | 5.30e-03 | 4.94e-03 | 3.97e-03 | -0.07% / -0.18% | 0.64357 | at floor |
| `vol-cl-slab-top-g85-a99-t200` | 5.32e-03 | 4.94e-03 | 4.02e-03 | -0.11% / -0.13% | 0.63477 | at floor |
| `vol-cl-slab-base-g85-a99-t10` | 4.51e-03 | 3.94e-03 | 3.16e-03 | -0.10% / -0.18% | 0.70668 | at floor |
| `vol-cl-slab-base-g85-a99-t50` | 1.69e-03 | 2.14e-03 | 1.23e-03 | +0.06% / +0.14% | 0.25115 | at floor |
| `vol-cl-slab-base-g85-a99-t200` | 2.74e-04 | 3.94e-04 | 2.93e-04 | +0.30% / +0.68% | 0.21647 | at floor |
| `vol-cl-slab-base-g80-a99-t50` | 6.82e-04 | 9.08e-04 | 5.15e-04 | +0.12% / +0.17% | 0.25412 | at floor |
| `vol-cl-slab-base-g90-a99-t50` | 6.93e-03 | 7.95e-03 | 4.46e-03 | +0.06% / +0.20% | 0.25844 | at floor |
| `vol-cl-slab-top-g85-a100-t200` | 3.91e-03 | 3.06e-03 | 3.04e-03 | -0.27% / -0.47% | 1.05888 | at floor |

Every cell is at or below the floor. relBias against Mitsuba stays within +-0.3% (the albedo-1 tau-200 slab seen from above: -0.27%, pbrt itself -0.2% from Mitsuba there).

Re-check 2026-11-23 (fresh 1024 spp render of all 35 reference cells at d2d7ccc, default settings, run name `vol-visual-cmp`; mean differences with a standard error from 8 x 8
blocks of the difference image): every cell within +-0.4% of Mitsuba. The two tau-200 slabs repeat their offsets at a new seed, so they are systematic, not noise, even
though relMSE calls them at floor: `slab-base-g85-a99-t200` +0.37% vs Mitsuba (7.5 SE) and +0.74% vs pbrt (pbrt -0.37% from Mitsuba, 13 SE); `slab-top-g85-a100-t200`
-0.39% vs Mitsuba, -0.59% vs pbrt. The references disagree by a similar amount there, so the truth is open; the cheap test is a depth sweep of those two cells (the
512 cap is where they differ most: albedo 1, tau 200). Visual page: our render beside both references with difference maps (artifact `Volume Reference Comparison`).

### Cornell box at equal spp (2026-11-23)

relMSE at 16 / 64 / 256 spp against converged 4096 spp references, as a multiple of pbrt's at the same spp (correctness runs, `--load-wait 0`; ours = `pt-megakernel` defaults,
"+ eq" = `pt_equiangular=1`). No fireflies (> 10x the reference) in any image at 64 spp or more.

| scene | Mitsuba | ours | ours + eq | reference |
|---|---|---|---|---|
| `vol-cornell-smoke` (cube on the floor, far from the lamp) | 0.76-0.77x | 0.85-0.91x | 0.75-0.81x | mean of pbrt + Mitsuba |
| `vol-cornell-fog` (new: the examples' `volumes` page, fog up to 4 mm under the lamp, blocks inside) | Mitsuba reference fixed (below), not redone | 1.10-1.19x | 0.64-0.68x | pbrt only |

`vol-cornell-fog` (issue [#28](https://github.com/pmndrs/pathtracer/issues/28), settled 2026-12-11, V755 / V756): the Mitsuba reference read -34% against pbrt (darkest near the lamp: -37% top third,
-23% bottom; `vol-cornell-fog-empty` the same, -33%) and ours +0.7%. Cause: Mitsuba 3.9.1 `volpath` lets an emitter shape with a real BSDF block its own shadow rays once they have crossed a
medium boundary (below). The exporter now writes such a lamp as a null-BSDF emitter plus a copy of the mesh 1 mm behind it carrying the BSDF (V755), and the re-rendered Mitsuba reference reads
**+0.3 / +0.5 / +1.6% (R / G / B) against pbrt** on `vol-cornell-fog` (top third +0.2 / +0.3 / +0.8, bottom +0.9 / +1.5 / +4.3; the blue excess is pbrt's spectral uplift of the coloured lamp,
as on `vol-cornell-smoke`: new Mitsuba +0.1 / +0.3 / +1.7%, before +0.7 / +0.9 / +2.2%), `vol-cornell-fog-empty` +0.5 / +0.5 / +1.7% (1024 spp). Mitsuba is a second reference for the fog scenes again; the relMSE
multiples in the table above were taken against pbrt only and are not redone.

#### Lamp over a homogeneous slab (issue #28, `bench/scenes/volumes/lamp-slab.ts`)

A 4 x 0.5 x 4 m slab (sigma_t 2.2/m, albedo 0.9, g 0.3, grey) in vacuum, a 5 cm one-sided lamp (radiance 10, facing down, black back) `h` above its top face, black sky, camera outside looking down
from the side. `-d1` = `maxDepth` 1 (one scattering event, NEE to the lamp), no suffix = `maxDepth` 32, `-ray0/1` = one view direction (0.1 degree field of view) with the closed form
`lampSlabSingle` (HG phase x lamp radiance x cos / r^2 x transmittance, midpoint grid on the lamp x Gauss-Legendre on the depth; 400^2 x 192 and 800^2 x 384 agree to 2e-6). 4096 spp in pbrt-v4 and
Mitsuba 3.9.1 (`llvm_ad_rgb`, with the V755 export), ours = `pt-megakernel` defaults at 4096 spp with the V756 re-aim (the wavefront gives the same numbers to every digit shown), mean of the green channel (all scenes are grey). Seen from the ray0 /
ray1 targets at 3 and 20 cm lateral distance from the lamp.

| scene (h = lamp height) | closed form | pbrt | Mitsuba | ours | Mitsuba / pbrt | ours / pbrt |
|---|---|---|---|---|---|---|
| h 4 mm, image, maxDepth 32 | | 1.0569e-2 | 1.0584e-2 | 1.0535e-2 | +0.1% | -0.3% |
| h 4 mm, `-d1` | | 6.5495e-3 | 6.5659e-3 | 6.5200e-3 | +0.3% | -0.4% |
| h 4 mm, `-ray0` | 1.0926e-1 | 1.0879e-1 | 1.0919e-1 | 1.0967e-1 | +0.4% | +0.8% |
| h 4 mm, `-ray1` | 2.7404e-3 | 2.7413e-3 | 2.7417e-3 | 2.7430e-3 | 0.0% | +0.1% |
| h 10 cm, image | | 7.4886e-3 | 7.4731e-3 | 7.4783e-3 | -0.2% | -0.1% |
| h 10 cm, `-d1` | | 4.6005e-3 | 4.5876e-3 | 4.5942e-3 | -0.3% | -0.1% |
| h 10 cm, `-ray0` | 1.4208e-2 | 1.4182e-2 | 1.4193e-2 | 1.4227e-2 | +0.1% | +0.3% |
| h 10 cm, `-ray1` | 4.7816e-3 | 4.7762e-3 | 4.7795e-3 | 4.7876e-3 | +0.1% | +0.2% |
| h 10 cm, slab 1 m / 0.5 m wide, `-d1` | | 4.5707e-3 / 4.2718e-3 | 4.5563e-3 / 4.2599e-3 | 4.5628e-3 / 4.2658e-3 | -0.3% / -0.3% | -0.2% / -0.1% |
| h 10 cm, solid grey block instead of the medium, `-d1` | | 2.8660e-2 | 2.8657e-2 | (control, 1024 spp: 2.8668e-2) | 0.0% | 0.0% |
| h 0 (coplanar with the top face), `-ray1` | 2.5178e-3 | 2.5174e-3 | 2.5225e-3 | 2.5204e-3 | +0.2% | +0.1% |
| h 0, `-ray0` (the lamp edge is 5 mm from the entry point) | 1.1993e-1 | 1.0435e-1 | 8.1110e-2 | 1.1097e-1 | -22% | +6.3% |
| h 0, image / `-d1` | | 1.0434e-2 / 6.4932e-3 | 9.9681e-3 / 6.1549e-3 | 1.0636e-2 / 6.6109e-3 | -4.5% / -5.2% | +1.9% / +1.8% |

What the A/B found, in order:
- **Before the fixes** (1024 spp): Mitsuba read 0.33x the closed form at h 0.5 .. 16 mm (ray1, constant), 0.38 / 0.53 / 0.80 / 1.00 at 3.2 / 6.4 / 10 / 20 cm, i.e. exact only far from the slab;
  ours read 0.99 / 0.99 / 1.00 up to 2 cm and **0.38 at 5 cm, 0.55 at 10 cm** (thin medium, tau 0.01: the same, so it was not transmittance; ray1 at 10 cm read 0.005x), pbrt matched the closed form
  everywhere. So the Cornell fog's +0.7% for ours was luck of the 4 mm gap: the bug is in OUR renderer too.
- **Mitsuba** (V755): a point light at the lamp position agrees with its own closed form (0.4227 vs 0.4245, h 4 mm) and the area lamp with a `null` BSDF reads 2.7367e-3 against 2.7404e-3, so the
  medium handling and the emitter sampling are right; with a real BSDF (`diffuse` 0, `twosided`, or none) 67% of the shadow rays are lost. A second, absorbing copy of the lamp behind a null emitter
  brings it back unless it sits at 1e-4 m (0.0010614, 39% of the light back; 2e-5 / 5e-5 and 2e-4 .. 1e-2 m all fine): the shadow rays overshoot the emitter point by about that much after the
  boundary crossing. `volpath` and `volpathmis` read alike (8.94e-4 / 8.98e-4). It is Mitsuba's behaviour, not our export: the fix is a workaround in the exporter (1 mm).
- **Ours** (V756): `pt_nee=0` (phase sampling only) read right, the solid-block control read right, and a 100x larger light end-point offset fixed it. Mechanism: after a boundary skip `ptVolTr` offset the
  origin along the surface normal (~1.5e-5 m for a point near the origin) but kept the old direction and subtracted the old distance, so the segment's end sat up to ~1e-5 m past the lamp's plane while the end
  point's own offset is only ~2e-6 m at 10 cm: the shadow ray hit the lamp itself (half of them at 10 cm, 8% at 5 cm; at <= 2 cm the same error is below the lamp's own tolerance). The shadow ray is now
  re-aimed at the light end point after each skip (`ptVolTr`, both schedulers: the wavefront shadow kernel calls the same function; per-pixel identical to the megakernel). The earlier stop-short trim (1e-3 of the length) was an empirical stand-in.
- **Coplanar lamp (h 0)** is not a well-posed test: the lamp's quad and the slab's top face are the same surface, so which of them a ray end point "hits" is a tie-break of each renderer's epsilon (all
  three differ near the lamp edge: ray0 -13% pbrt, -32% Mitsuba, -7.5% ours against the closed form, which has the lamp end on the face). Away from the lamp (ray1) all agree to 0.2%.

Re-run: `node bench/references/render.ts --scenes vol-lamp-slab-h4mm-ray1,... --renderers pbrt,mitsuba --spp 4096` and
`node bench/adapters/matrix.ts --renderers pt-megakernel --scenes <same> --spp 4096 --name lampslab --load-wait 0 --no-lock` (correctness only, no timing).

### Ground and phase cells

| scene | pbrt vs Mitsuba (floor) | ours vs pbrt | ours vs Mitsuba | relBias vs Mitsuba / pbrt | ours mean | verdict |
|---|---|---|---|---|---|---|
| `vol-cl-ground-sph-g85-a99-t50` (the tau 50 sphere 1 m above a grey ground) | 5.64e-04 | 5.60e-04 | 4.31e-04 | -0.01% / +0.03% | 0.29977 | at floor |
| `vol-cl-sph-hg2-a99-t50` (two HG lobes 0.2 / 0.85, 40 %; Mitsuba `blendphase`, pbrt has no such phase) | - | - | 1.10e-04 | +0.05% / - | 0.38336 | below the neighbouring cells' floors (~1e-3) |

The Mie spheres (`vol-cl-sph-mie10-a99-t50`, `-mie20-`) have no pbrt or Mitsuba reference (V300): they are cross-checked against Blender Cycles instead (P5.v14, issue #23, V820 / V821).

### Droplet phases against Cycles (correctness only, no timings)

Cycles 5.1.1 CPU, DISTANCE volume sampling, box filter 1 px, `volume_bounces` = maxDepth - 1, no RR (`bench/references/blender-render.ts`; sidecars `bench/references/<scene>/blender-cycles-*.json`, PFMs git-ignored).
Ours = `pt-megakernel`, two hashed seeds against Cycles' seeds 1 and 2. relBias = ours / Cycles - 1 on the image mean; max block = worst 4 x 4 block mean.

Single scatter, 32 x 32 slab (tau 0.4, albedo 0.8), uniform sky, 32768 spp, normal / oblique view:

| scene | closed form | ours | Cycles | relBias | max block |
| --- | ---: | ---: | ---: | ---: | ---: |
| vol-slab-single (HG 0.5) | 0.849100 | 0.849117 | 0.849243 | -0.015% | 0.059% |
| g85 | 0.874538 | 0.874484 | 0.874533 | -0.006% | 0.037% |
| g85 oblique | 0.769085 | 0.768998 | 0.769043 | -0.006% | 0.052% |
| hg2 | 0.849691 | 0.849668 | 0.849692 | -0.003% | 0.055% |
| hg2 oblique | 0.756589 | 0.756532 | 0.756584 | -0.007% | 0.061% |
| hgd (HG + Draine) | 0.859135 | 0.859108 | 0.859192 | -0.010% | 0.047% |
| hgd oblique | 0.762382 | 0.762338 | 0.762380 | -0.006% | 0.053% |
| mie10 | 0.879167 | 0.879120 | 0.879143 | -0.003% | 0.047% |
| mie10 oblique | 0.770928 | 0.770874 | 0.770906 | -0.004% | 0.066% |
| mie20 | 0.879843 | 0.879797 | 0.879758 | +0.005% | 0.045% |
| mie20 oblique | 0.771719 | 0.771671 | 0.771702 | -0.004% | 0.064% |
| mie40 | 0.880256 | 0.880211 | 0.880169 | +0.005% | 0.045% |
| mie40 oblique | 0.772315 | 0.772265 | 0.772297 | -0.004% | 0.065% |

A uniform sky integrates the phase over the sphere, so these barely see the phase SHAPE (V820 Trap). The sun-only probes (`vol-cl-probe-<phase>-a<deg>`: one directional sun, no sky, one pixel value = K x phase(angle)) do:
36 scenes (6 phases x 0, 5, 20, 60, 120, 170 degrees) agree to |relBias| <= 0.003% (max block <= 0.003%) at every angle except 0 degrees of Mie: d 10 +0.026%, d 20 -0.24%, d 40 -0.63% (max block 0.81%).
Against an f64 integral of the TypeScript twin (the true value of the 32 x 32 image): ours +0.065 / -0.11 / -0.14%, Cycles +0.04 / +0.13 / +0.50%. Both are f32 round-off of `1 + g^2 - 2 g u` in the 260-810x forward peak (V821), not a model difference.

Thick spheres (`vol-cl-sph-*-a99-t50`, tau 50, albedo 0.99, uniform sky, 16384 spp, 2 seeds each side):

| scene | ours | Cycles | relBias | +- SE | max block | relMSE | noise floor (ours + Cycles) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g85 | 0.415977 | 0.415878 | +0.024% | 0.015% | 0.166% | 5.8e-5 | 1.2e-4 |
| hg2 | 0.383322 | 0.383320 | +0.001% | 0.005% | 0.043% | 8.7e-6 | 1.9e-5 |
| hgd | 0.386389 | 0.386450 | -0.016% | 0.009% | 0.100% | 2.0e-5 | 4.2e-5 |
| mie10 | 0.425557 | 0.425749 | -0.045% | 0.090% | 0.638% | 2.1e-3 | 3.7e-3 |
| mie20 | 0.431220 | 0.431972 | -0.174% | 0.196% | 1.249% | 7.6e-3 | 1.4e-2 |
| mie40 | 0.434106 | 0.436905 | -0.641% | 0.389% | 2.900% | 2.7e-2 | 4.9e-2 |

The Mie spheres are noisy (heavy forward peak, a few bright pixels): their SE comes from two seeds per side, every relMSE is below half of the two renderers' own noise, and no block is more than 1.8 SE off.
g85 against the committed pbrt / Mitsuba 4096 spp references: Cycles +0.033% / +0.074%, ours +0.057% / +0.098% (relMSE 7.0e-4 / 4.6e-4 for Cycles, 7.3e-4 / 4.7e-4 for ours, at their floor); hg2 against Mitsuba +0.034% for both.
Furnace (tau 10, g 0.85, albedo 1): Cycles 1.00035 at 1023 volume bounces. The Mitsuba / pbrt PFMs of the Mie and hgd spheres do not exist, so those rows have Cycles as the only external reference.

### 256^3 cloud (`vol-cl-cloud256`: 2 m voxels, 512 m box, peak sigma_t 0.3/m, albedo 0.99, g 0.85, 20% of the box occupied)

| variant | ours vs pbrt | ours vs Mitsuba | floor | relBias vs Mitsuba / pbrt | provisional wall, 4096 spp |
|---|---|---|---|---|---|
| global majorant, r32float | 4.95e-4 | 3.94e-4 | 5.20e-4 | +0.015% / +0.012% | 56.1 s |
| brick majorant, r32float | 5.29e-4 | 4.49e-4 | 5.20e-4 | +0.002% / -0.001% | 42.6 s |
| brick majorant, r16float | 5.26e-4 | 4.49e-4 | 5.20e-4 | -0.000% / -0.003% | 51.2 s |

Mitsuba's `heterogeneous` medium left 3 NaN pixels of 16,384 (excluded, as every metric does) and took 8125 s; pbrt 69 s. r16float vs r32float with the same seed: relMSE 5.5e-6.

### Closed forms (ours, mean pixel)

| scene | closed form | ours |
|---|---|---|
| `vol-cl-furnace-g{80,85,90,95,99}-t{10,50,200}` (albedo 1, unit sky, depth 4096, 1024 spp) | 1 | 0.99984 .. 1.00072 (all 15) |
| `vol-cl-single-g85` / `-oblique` | 0.874538 / 0.769085 | 0.874527 / 0.769183 |
| `vol-cl-single-g95-oblique` / `g99-oblique` | 0.780641 / 0.785884 | 0.780757 / 0.785934 |
| `vol-cl-single-hg2` / `-oblique` (NEE on; `pt_nee=0` sampler only) | 0.849691 / 0.756589 | 0.849655 (0.849787) / 0.756758 (0.756866) |
| `vol-cl-single-mie10` / `-oblique` | 0.879167 / 0.770928 | 0.879198 (0.879202) / 0.771101 (0.771063) |
| `vol-cl-single-mie20` / `-oblique` | 0.879843 / 0.771719 | 0.879873 (0.879879) / 0.771873 (0.771834) |
| `vol-cl-ground-furnace` (non-absorbing slab over a white ground) | 1 | 0.99974 |
| `vol-cl-ground-absorb` (E_3 closed form; f32 BVH nodes, see V302) | 0.194558 | 0.194576 (pbrt 0.19465, Mitsuba 0.19451) |

The oblique single-scatter cells read +1-2e-4 high at three seeds (a small consistent bias, open; far below every gate).

### Depth caps (mean pixel; how many orders a cloud needs)

| maxDepth | furnace g 0.8 t 200 | furnace g 0.9 t 200 | sphere g 0.85 albedo 0.99 t 200 | sphere g 0.8 albedo 1 t 200 |
|---|---|---|---|---|
| 64 | 0.694 | 0.593 | 0.33552 | 0.36601 |
| 128 | 0.798 | 0.738 | 0.34567 | 0.38751 |
| 256 | 0.875 | 0.852 | 0.34894 | 0.40371 |
| 512 | 0.931 | 0.935 | 0.34942 | 0.41597 |
| 1024 | 0.971 | 0.986 | 0.34944 | 0.42557 |
| 2048 | 0.994 | 1.000 | 0.34944 | 0.43202 |
| 8192 | | | 0.34944 | 0.43387 |

### Volume outputs (`volumes.outputs`)

Primary transmittance: absorber slab 0.493432 vs 0.493435, grid slab 0.496876 vs 0.497029 (ratio tracking, 1024 spp). Orders 0-1 = a maxDepth 1 render per pixel (bit for bit), orders 0-1 + 2+ = beauty;
beauty bit-identical with outputs on or off. Standard error vs the seed-to-seed difference: mean diff^2 / mean (se_a^2 + se_b^2) = 1.005 (PCG), 0.93 / 1.006 (Owen-Sobol, tau 10 / 50).

### Split denoising (V7.3, 2026-11-24; full tables in `SPLIT-DENOISE.md`)

`volumes.outputs` with `forcedNee` / `equiangular` / `marchSamples`: order-0-1 plane = the `maxDepth` 1 render bit for bit (cornell-fog forced + equi + march 4, equi + march 2, `vol-lamp-fog` equi + march 8, `vol-thin-fog-sun` forced + march 4, 16 spp, seed 3);
order01 mean forced + equi + march 4 vs default, 4 seeds x 512 spp each: -0.055% (SE 0.10%, z -0.54). OIDN (colour only) on the beauty vs on `radiance - order01` (+ order01 back) and Gaussian baselines, vs our 8192 spp render (relMSE floor ~1.7e-4 at 1024 spp rows):

| scene | spp | arm | relMSE | relBias | edge relMSE | LDR-FLIP |
|---|---|---|---|---|---|---|
| cornell | 1 | raw | 1.01e+0 | 2.97% | 8.52e-1 | 0.2807 |
| cornell | 1 | oidn_all | 9.47e-3 | 0.60% | 4.28e-2 | 0.1161 |
| cornell | 1 | split_oidn | 7.28e-2 | 2.26% | 3.34e-1 | 0.1353 |
| cornell | 1 | blur_all_s1 | 1.18e-1 | 2.97% | 3.00e-1 | 0.2446 |
| cornell | 1 | split_gauss_s4 | 7.78e-2 | 2.52% | 3.45e-1 | 0.1702 |
| cornell | 4 | raw | 3.13e-1 | -0.07% | 1.89e-1 | 0.1906 |
| cornell | 4 | oidn_all | 3.23e-3 | -1.66% | 1.19e-2 | 0.0871 |
| cornell | 4 | split_oidn | 1.20e-2 | -0.63% | 5.36e-2 | 0.0863 |
| cornell | 4 | blur_all_s1 | 5.29e-2 | -0.08% | 1.81e-1 | 0.1676 |
| cornell | 4 | split_gauss_s4 | 1.52e-2 | -0.48% | 6.40e-2 | 0.1234 |
| cornell | 16 | raw | 8.67e-2 | 0.71% | 5.57e-2 | 0.1272 |
| cornell | 16 | oidn_all | 2.18e-3 | -0.52% | 8.26e-3 | 0.0706 |
| cornell | 16 | split_oidn | 3.33e-3 | 0.20% | 1.33e-2 | 0.0667 |
| cornell | 16 | blur_all_s0.75 | 2.15e-2 | 0.71% | 6.21e-2 | 0.1208 |
| cornell | 16 | split_gauss_s3 | 5.43e-3 | 0.50% | 2.04e-2 | 0.0979 |
| cornell | 64 | raw | 1.92e-2 | 0.52% | 1.58e-2 | 0.0863 |
| cornell | 64 | oidn_all | 9.43e-4 | 0.11% | 2.96e-3 | 0.0519 |
| cornell | 64 | split_oidn | 1.01e-3 | -0.05% | 3.23e-3 | 0.0476 |
| cornell | 64 | blur_all_s0.75 | 1.19e-2 | 0.52% | 5.64e-2 | 0.0823 |
| cornell | 64 | split_gauss_s1.5 | 2.04e-3 | 0.50% | 5.99e-3 | 0.0695 |
| cornell | 256 | raw | 4.88e-3 | 0.06% | 4.07e-3 | 0.0557 |
| cornell | 256 | oidn_all | 5.18e-4 | -0.17% | 1.24e-3 | 0.0399 |
| cornell | 256 | split_oidn | 4.60e-4 | -0.14% | 1.09e-3 | 0.0362 |
| cornell | 256 | blur_all_s0.75 | 9.71e-3 | 0.06% | 5.35e-2 | 0.0561 |
| cornell | 256 | split_gauss_s1 | 9.91e-4 | 0.06% | 2.45e-3 | 0.0494 |
| cornell | 1024 | raw | 1.35e-3 | 0.17% | 1.13e-3 | 0.0356 |
| cornell | 1024 | oidn_all | 3.28e-4 | -0.07% | 6.06e-4 | 0.0309 |
| cornell | 1024 | split_oidn | 2.81e-4 | 0.13% | 4.68e-4 | 0.0282 |
| cornell | 1024 | blur_all_s0.75 | 9.44e-3 | 0.17% | 5.45e-2 | 0.0412 |
| cornell | 1024 | split_gauss_s0.75 | 5.34e-4 | 0.17% | 1.15e-3 | 0.0344 |
| wdas | 1 | raw | 1.81e+0 | 0.23% | 3.43e+0 | 0.0811 |
| wdas | 1 | oidn_all | 5.92e-3 | -2.09% | 2.94e-2 | 0.0438 |
| wdas | 1 | split_oidn | 1.15e-2 | -2.14% | 4.69e-2 | 0.0379 |
| wdas | 1 | blur_all_s4 | 1.51e-2 | 0.23% | 6.87e-2 | 0.0478 |
| wdas | 1 | split_gauss_s4 | 3.27e-2 | 0.23% | 1.75e-1 | 0.0713 |
| wdas | 4 | raw | 3.18e-1 | -0.74% | 5.59e-1 | 0.0555 |
| wdas | 4 | oidn_all | 5.07e-3 | -2.63% | 2.44e-2 | 0.0379 |
| wdas | 4 | split_oidn | 5.12e-3 | -0.97% | 1.97e-2 | 0.0278 |
| wdas | 4 | blur_all_s3 | 7.34e-3 | -0.74% | 4.40e-2 | 0.0377 |
| wdas | 4 | split_gauss_s2 | 1.35e-2 | -0.74% | 6.41e-2 | 0.0453 |
| wdas | 16 | raw | 8.05e-2 | -0.33% | 1.27e-1 | 0.0344 |
| wdas | 16 | oidn_all | 2.85e-3 | -2.20% | 1.39e-2 | 0.0291 |
| wdas | 16 | split_oidn | 2.54e-3 | -1.09% | 1.09e-2 | 0.0213 |
| wdas | 16 | blur_all_s2 | 3.97e-3 | -0.33% | 2.38e-2 | 0.0257 |
| wdas | 16 | split_gauss_s1.5 | 6.46e-3 | -0.33% | 3.39e-2 | 0.0305 |
| wdas | 64 | raw | 2.05e-2 | -0.22% | 3.39e-2 | 0.0203 |
| wdas | 64 | oidn_all | 4.03e-3 | -1.21% | 1.10e-2 | 0.0237 |
| wdas | 64 | split_oidn | 1.48e-3 | -0.65% | 5.89e-3 | 0.0159 |
| wdas | 64 | blur_all_s1.5 | 2.28e-3 | -0.22% | 1.39e-2 | 0.0185 |
| wdas | 64 | split_gauss_s1 | 3.17e-3 | -0.22% | 1.46e-2 | 0.0201 |
| wdas | 256 | raw | 5.25e-3 | -0.02% | 8.94e-3 | 0.0116 |
| wdas | 256 | oidn_all | 2.30e-3 | -0.31% | 4.47e-3 | 0.0169 |
| wdas | 256 | split_oidn | 8.59e-4 | -0.12% | 3.06e-3 | 0.0118 |
| wdas | 256 | blur_all_s1 | 1.17e-3 | -0.02% | 6.32e-3 | 0.0121 |
| wdas | 256 | split_gauss_s0.75 | 1.56e-3 | -0.02% | 7.22e-3 | 0.0130 |
| wdas | 1024 | raw | 1.40e-3 | 0.02% | 2.51e-3 | 0.0069 |
| wdas | 1024 | oidn_all | 5.49e-4 | -0.12% | 1.50e-3 | 0.0124 |
| wdas | 1024 | split_oidn | 5.04e-4 | -0.03% | 1.81e-3 | 0.0084 |
| wdas | 1024 | blur_all_s0.75 | 6.16e-4 | 0.02% | 3.16e-3 | 0.0081 |
| wdas | 1024 | split_gauss_s0.75 | 9.78e-4 | 0.02% | 6.21e-3 | 0.0100 |

### Real OpenVDB clouds, equal-spp noise (V3.4b)

Scenes `vol-vdb-wdas-cloud` (WDAS cloud quarter, 3^3 average -> 170x117x209, sigma_t peak 0.22/unit, max column tau 58, mean over covered columns 14),
`vol-vdb-bunny-cloud` (OpenVDB bunny_cloud, 2^3 average -> 293x290x223, sigma_t peak 6/unit, max column tau 49, mean 5.5) and `vol-vdb-smoke` (sigma_t 40/unit). 128x128, g 0.85 (smoke 0.2),
albedo 0.99, maxDepth 512, sun behind + sky 0.4, brick majorant. Converter: `node bench/scenes/volumes/vdb-grid.ts <vdb> <name> <downsample>` (derivatives git-ignored, CC BY-SA).
Metric: `bench/adapters/vdb-eqspp.ts`, relMSE of each image against the MEAN of the pbrt and Mitsuba 1024 spp references (non-finite pixels excluded; Mitsuba has 17 / 62 / 3 at 1024 spp).
Correctness only (`--load-wait 0`, machine not quiet). The 1024 spp rows are not an equal-noise comparison (the reference contains those very renders); the reference's own noise adds ~8e-4 (WDAS) / 1e-3 (bunny) to every row.

| scene | spp | relMSE ours | pbrt | Mitsuba | ours / pbrt | ours / Mitsuba |
|---|---|---|---|---|---|---|
| wdas | 16 | 9.1e-2 | 1.09e-1 | 8.7e-2 | 0.84 | 1.05 |
| wdas | 64 | 2.17e-2 | 2.64e-2 | 2.18e-2 | 0.82 | 0.99 |
| wdas | 256 | 6.2e-3 | 7.4e-3 | 6.2e-3 | 0.84 | 1.01 |
| bunny | 16 | 1.34e-1 | 1.48e-1 | 1.16e-1 | 0.91 | 1.15 |
| bunny | 64 | 3.3e-2 | 3.6e-2 | 2.8e-2 | 0.91 | 1.16 |
| bunny | 256 | 9.2e-3 | 1.02e-2 | 8.3e-3 | 0.90 | 1.12 |
| smoke | 16 | 3.6e-3 | 7.5e-3 | 6.3e-3 | 0.48 | 0.57 |
| smoke | 64 | 9.0e-4 | 1.6e-3 | 1.5e-3 | 0.55 | 0.60 |
| smoke | 256 | 2.6e-4 | 4.4e-4 | 4.1e-4 | 0.59 | 0.63 |

Mean / reference mean is within 0.4% for every row, no firefly (>10x) pixels in any image. Result: at equal spp our noise is 0.82-0.91x pbrt's and 0.99-1.16x Mitsuba's on the real clouds (no extra samples needed), and lower on the smoke.

### Density filters (V7.6, 2026-11-26): manual 8-tap, one-tap stochastic, hardware

`node bench/runner/run.ts --page vol-forced-grid-check --args cases=<scene>:plain,<scene>:stoch,<scene>:brick,<scene>:brick-stoch,<scene>:brick16,<scene>:brick16-stoch,<scene>:brick16-hw seeds=12 spp=<n> pairs=0-1,2-3,4-5,4-6`.
Megakernel, 128^2, M5 Pro, Chrome 158, load average 4.1-5.4 (BEST EFFORT, not a quiet pass). Time = median of 12 paired per-round ratios against the manual filter of the same majorant and grid format (min..max within
+-3% of the median); variance = mean per-pixel variance of one seed's image against manual. `brick*` = brick majorant + ratio-tracking roulette, `16` = r16float grid.

| scene (grid, spp per seed) | stochastic, global majorant: time / variance | stochastic, brick: time / variance | stochastic, brick r16: time / variance | hardware, brick r16: time / variance |
|---|---|---|---|---|
| vol-grid-cloud (48^3, 2048) | x0.953 / x0.99 | x0.971 / x1.01 | x0.974 / x1.05 | x0.937 / x1.03 |
| vol-vdb-smoke (60x115x60, 1536) | x0.952 / x0.95 | x0.970 / x1.02 | x0.979 / x1.03 | x0.930 / x1.01 |
| vol-vdb-wdas-cloud (170x117x209, 512) | x0.937 / x1.07 | x0.953 / x1.09 | x0.959 / x1.06 | x0.895 / x0.98 |
| vol-cl-cloud256 (256^3, 192) | x0.878 / x0.99 | x0.945 / x1.00 | x0.975 / x1.01 | x0.940 / x1.02 |

Mean check (48 HASHED seeds, every estimator listed twice with its own seeds; the 12-seed runs above used raw consecutive seeds, whose image-mean standard errors are too small, TASKS X-seed):

| scene (estimators, spp per seed) | control manual vs manual z | control stochastic vs stochastic z | stochastic - manual, pooled (relative) | z | variance | time |
|---|---|---|---|---|---|---|
| vol-vdb-smoke (plain, stoch; 1536) | -1.55 | -0.28 | +1.3e-6 | +0.17 | x1.00 | x0.95 |
| vol-cl-cloud256 (brick, brick-stoch; 384) | -1.63 | -1.36 | +1.4e-5 | +0.19 | x1.00 | x0.95 |
| vol-grid-cloud (plain, stoch; 2048) | -1.18 | +1.01 | -7.8e-6 | -0.95 | x1.00 | x0.95 |

Result: the one-tap filter is unbiased within 4e-6..3e-5 relative, costs no measurable variance on the grey clouds (6-9% on the WDAS cloud at 12 seeds) and is 3-12% faster than the manual lookup; the hardware filter is faster
still (6-10%) where the grid format allows it. The 1.6x of Pharr et al. 2024 for the same estimator is on NanoVDB, where each of the eight lookups walks the sparse tree; our grid is a dense 3D texture.

## Grid media defaults: majorant `auto`, ratio-tracking roulette, stochastic density (#13, #14, #24; 2026-12-11)

**Majorant counters proxy** (`node bench/volume-majorant-proxy.ts`, no GPU, 4000 random rays through each box; `ddaSegments` + `brickMajorants` twins). N_g = expected tentative collisions against the global
majorant, N_b against the brick majorants, S = DDA steps per ray; c* = (N_g - N_b) / S is the number of density lookups the walk saves per step; `c*_est` is the setup-time closed form the `by: 'cost'` rule uses.
A step costs about 2 lookups (fit to the three 2026-11-24 ratios: 0.6 / 1.9 / 2.3), so brick pays where c* is above that.

| grid | bricks | N_g | N_b | S | empty % | c* | c*_est |
|---|---|---|---|---|---|---|---|
| cloud 32^3 / 48^3 / 64^3 (sigma_t 8.4 /m, 1 m) | 125 / 343 / 729 | 7.51 | 4.34 / 3.32 / 2.80 | 6.3 / 9.0 / 11.7 | 3.4 / 2.3 / 1.7 | 0.50 / 0.47 / 0.40 | 1.01 / 0.70 / 0.54 |
| cloud 96^3 / 128^3 / 192^3 / 256^3 (same cloud) | 2197 / 4913 / 15625 / 35937 | 7.51 | 2.32 / 2.09 / 1.86 / 1.75 | 17 / 22 / 33 / 44 | 1.1 / 0.8 / 0.6 / 0.4 | 0.30 / 0.24 / 0.17 / 0.13 | 0.37 / 0.28 / 0.19 / 0.14 |
| `vol-cl-cloud256` (256^3, sigma_t 0.3 /m, 2 m voxels) | 35937 | 137.4 | 25.0 | 43.8 | 68.9 | 2.57 | 2.79 |
| `vol-vdb-smoke` (60x115x60) | 960 | 35.9 | 2.67 | 12.5 | 30.3 | 2.65 | 2.80 |
| `vol-vdb-bunny-cloud` (293x290x223) | 38332 | 227 | 14.0 | 44.5 | 65.4 | 4.78 | 4.86 |
| `vol-vdb-wdas-cloud` (170x117x209) | 8910 | 77.4 | 20.0 | 26.8 | 62.1 | 2.14 | 2.34 |

Reading: the brick count is not the variable. The same cloud at 256^3 (35937 bricks) saves 0.13 lookups per step and loses; `vol-grid-cloud` (343 bricks) loses; the three assets that won (cloud256, smoke) or
should (bunny, WDAS) have c* of 2.1-4.8. `by: 'bricks'` (512) classifies all seven real / measured points right and the thin 64^3-256^3 clouds wrong; `by: 'cost'` classifies every row right with a step cost of 2.
The timing sweep that confirms it is the QUIET-PASS row "#13 majorant auto".

**Roulette** (`vol-forced-grid-check`, 32 hashed seeds x 64 spp, brick majorant, roulette off vs on, plus a second roulette-on copy as the control pair; M5 Pro, Chrome 159, load1 3-47 from other agents: TIMES PROVISIONAL, variance and bias are not load sensitive):

| scene | z (off vs on) | control z | variance on / off | time on / off (provisional) | equal-time variance on / off |
|---|---|---|---|---|---|
| `vol-cl-cloud256` | -1.25 | +0.90 | 1.011 | 0.636 | 0.64 |
| `vol-vdb-bunny-cloud` | +0.07 | -1.05 | 1.008 | 0.687 | 0.69 |
| `vol-vdb-smoke` (load 46, no lock) | -0.16 | -0.91 | 1.003 | 0.961 | 0.96 |

**Auto equals its pick** (`indep=0`, same seeds): `vol-vdb-smoke` auto vs brick and `vol-grid-cloud` (343 bricks) auto vs global read z = chi = 0 exactly (identical images); `vol-grid-cloud@64` (729 bricks) auto
vs brick 0; `@64x16` `auto-cost` vs brick 0, and `@64` `auto-cost` takes global. Kernel snapshot: 536 files, `diff -rq` against origin/main empty.

## NanoVDB pool vs dense / atlas, brick vs nodeMax majorant (#70, VDB-P1.10b; 2026-12-15)

Counters (CPU, deterministic; `node bench/adapters/nanovdb-counters.ts && node bench/adapters/nanovdb-variants.ts`): per-variant lookups, steps, nulls, tree queries and reads per ray for wdas, bunny, cloud256 and smoke are in
[nanovdb-counters/VARIANTS.md](nanovdb-counters/VARIANTS.md) (numbers also in TASKS VDB-P1.10b). nodeMax makes 1.1-7.1 more density lookups per transmittance walk than the brick walk and 62-268 tree queries to save only its brick range;
the pool's brick walk reads 2.6-3.2x the loads of the dense brick walk. Correctness (hashed seeds, control pairs, 12-16 seeds): pool + nodeMax = pool + brick = dense brick within seed noise on all four scenes. Paired timings (best effort, load 3, not results):
pool + brick / dense brick 2.97-4.67, pool + nodeMax / pool + brick 1.85-2.67, atlas + brick / dense brick 1.07 (smoke). Timing and the #13 default: QUIET-PASS "#70 / #13".
