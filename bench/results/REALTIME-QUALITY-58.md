# Real-time chain quality A/Bs (issue #58: P4.5c, R3, R9)

Quality only. Page `realtime-pipeline` (`node bench/runner/run.ts --page realtime-pipeline ...`), Apple M5 Pro, Chrome 159, 2026-12-14/15, `--load-wait 0`, load average 2-9 (best effort; quality does not depend on it). **No timing here decides anything**; equal-time rows are in `docs/internal/QUIET-PASS.md`. References are our own plain tracer at the chain's path length, as in [REALTIME-PIPELINE.md](REALTIME-PIPELINE.md). Seeds are hashed (lowbias32 of 1, 2, 3, 4: 2261973619, 229111015, 3983417082), set with `ad=seed:<n>`. The per-run metric dumps (flat key -> value) are in `bench/results/realtime-quality/`.

## P4.5c: emission-plane antialiasing (sponza-lamps-visible, 960x540 -> 1080p, SVGF, `emitThreshold=8`, 3 seeds)

Arms: `emisOff` = the plane is not filtered, the upscaler's own accumulation is the only AA; `emisOn` = `emissionTemporal` (reprojected history, alpha 0.1); `emisOn_a0.1_c1` = same with a mean +- 1 sigma clip of the current 3x3.
Command: `--args scenes=sponza-lamps-visible scenarios=static,path emitThreshold=8 emisT=off,on,on:0.1:1 variants=svgf pathVariants=svgf ad=seed:<s>` (seeds 2261973619 / 229111015 / 3983417082; reference 2048 spp, 3 path poses at 512 spp). Mean over 3 seeds, min..max in brackets; the seed spread is below 5% of every difference quoted.

| metric | emisOff (mean of 3 seeds; min..max) | emisOn (mean of 3 seeds; min..max) | emisOn_a0.1_c1 (mean of 3 seeds; min..max) |
|---|---|---|---|
| static f64 final relMSE | 0.057 (0.0554..0.0587) | 0.32 (0.316..0.324) | 0.268 (0.265..0.272) |
| static f64 final relBias | -0.25 (-0.254..-0.248) | -0.181 (-0.188..-0.176) | -0.185 (-0.193..-0.181) |
| static f64 final FLIP | 0.125 (0.125..0.125) | 0.127 (0.126..0.127) | 0.126 (0.126..0.126) |
| static final relMSE emit | 2.09 (1.8..2.23) | 41.7 (41.1..42.3) | 33.5 (32.9..34.2) |
| static final relBias emit | -0.362 (-0.368..-0.357) | -0.252 (-0.264..-0.245) | -0.261 (-0.273..-0.254) |
| static final relMSE rest | 0.0438 (0.0427..0.0446) | 0.0505 (0.0503..0.0507) | 0.0515 (0.0513..0.052) |
| static final flicker emit (ref-norm) | 0.0406 (0.0393..0.0415) | 0.0506 (0.05..0.0514) | 0.0522 (0.0518..0.0527) |
| static final absflicker emit | 0.55 (0.479..0.62) | 0.0827 (0.0789..0.0861) | 0.0857 (0.0782..0.09) |
| static final flicker rest | 0.007 (0.00688..0.00709) | 0.007 (0.00698..0.00704) | 0.00705 (0.00703..0.00707) |
| static denoised absflicker emit | 12.5 (12.5..12.5) | 1.28 (1.28..1.28) | 1.46 (1.46..1.47) |
| static denoised relMSE emit f64 | 2.64 (2.58..2.68) | 2.39 (1.75..2.93) | 1.54 (1.46..1.62) |
| path boil k1 final | 0.00628 (0.00626..0.00632) | 0.00635 (0.00633..0.00636) | 0.00844 (0.00844..0.00845) |
| path boil k4 final | 0.0106 (0.0105..0.0106) | 0.0133 (0.0133..0.0134) | 0.0144 (0.0143..0.0144) |
| path pose21 final relmse | 0.0881 (0.0863..0.0896) | 1.48e+3 (1.48e+3..1.48e+3) | 15.8 (15.1..16.5) |
| path pose21 final relbias | -0.334 (-0.337..-0.33) | 0.263 (0.262..0.263) | -0.218 (-0.22..-0.216) |
| path pose21 final flip | 0.151 (0.151..0.152) | 0.166 (0.164..0.167) | 0.152 (0.151..0.153) |
| path pose21 final firefly_pct | 0.103 (0.101..0.104) | 1.44 (1.44..1.44) | 0.204 (0.203..0.207) |
| path pose42 final relmse | 0.115 (0.111..0.118) | 3.02e+3 (3.01e+3..3.03e+3) | 10.1 (8.74..11.2) |
| path pose42 final relbias | -0.356 (-0.358..-0.355) | 1.01 (1..1.01) | -0.257 (-0.259..-0.255) |
| path pose42 final flip | 0.147 (0.146..0.148) | 0.196 (0.196..0.197) | 0.149 (0.148..0.149) |
| path pose42 final firefly_pct | 0.163 (0.159..0.167) | 4.99 (4.99..5) | 0.256 (0.255..0.257) |
| path pose63 final relmse | 0.207 (0.205..0.21) | 1.83e+3 (1.82e+3..1.83e+3) | 19.8 (19..20.3) |
| path pose63 final relbias | -0.335 (-0.336..-0.335) | 0.472 (0.471..0.473) | -0.221 (-0.225..-0.218) |
| path pose63 final flip | 0.123 (0.123..0.123) | 0.181 (0.181..0.181) | 0.126 (0.125..0.127) |
| path pose63 final firefly_pct | 0.136 (0.136..0.136) | 5.67 (5.67..5.67) | 0.241 (0.24..0.241) |

Offline check (`tonemapped region error`, from the saved final PFMs): the page's `relmse_emit` has a 0.01 floor in the denominator, so the black pixels beside a lamp (reference 0) that receive a little glow dominate it (worst 1% of the pixels hold 40-77% of the sum; relMSE_emit 41 against 2.1 on the static camera comes from pixels with reference 0 and test 10-12). Tonemapped (x / (1 + x)) squared error over the lamps' pixels dilated by 2, and the energy of that region against the reference (mean of 3 seeds):

| case | tonemapped MSE x 1e-3: Off / On / On clip 1 | energy ratio to reference: Off / On / On clip 1 | energy in the 2 px ring (not lamp) / lamp energy |
|---|---|---|---|
| static, frame 64 | 47.1 / **40.0** / 40.4 | 0.64 / **0.75** / 0.74 | 0.002 / 0.006 / 0.006 |
| path pose 21 | **73.0** / 160.8 / 98.0 | 0.43 / 0.68 / 0.64 | 0.004 / 0.106 / 0.024 |
| path pose 42 | **79.0** / 161.0 / 100.5 | 0.42 / 0.63 / 0.59 | 0.003 / 0.094 / 0.018 |
| path pose 63 | **62.2** / 151.0 / 91.0 | 0.51 / 0.73 / 0.68 | 0.003 / 0.089 / 0.018 |

Findings:
1. **Static camera: a real but small win for `emisOn`.** The denoised stage is 10x steadier on the emitter pixels (absolute flicker 12.5 -> 1.3), the lamp keeps more energy (relBias_emit -36% -> -25%, whole image -25% -> -18%), tonemapped lamp error -15%. But the final stage's whole-image relMSE is 5.6x worse (0.057 -> 0.32; the spill onto reference-black pixels, above), final FLIP is equal (0.125 / 0.127), and the reference-normalised final flicker on emitter pixels is 25% higher (0.041 -> 0.051; the absolute one is 6.6x lower, 0.55 -> 0.083).
2. **Moving camera: `emisOn` is wrong.** The history has no disocclusion test: a wall pixel the lamp just uncovered reprojects onto the lamp's old pixel and takes its 480. Ghost trails: whole-image relMSE 1500-3000 (0.09-0.2 off), 1.4-5.7% fireflies (0.1-0.2% off), relBias +26..+100% (-33..-36% off), FLIP 0.166-0.197 (0.123-0.151), the ring energy is 9-11% of the lamp's. The clip (`on:0.1:1`) removes most of it (relMSE 10-20, fireflies 0.2-0.26%) but stays 1.3-1.5x worse than off on tonemapped region error and its boil is higher (k=1 0.0084 against 0.0063; k=4 0.0144 against 0.0106). Plain `on`: boil k=4 0.0133.
3. **Recommendation: keep the plane unfiltered by default (`emisOff`); do not enable `emissionTemporal` for surface lamps.** It also costs an extra pass per frame, so it fails the "no more work by construction" rule regardless. If the static flicker of a sub-pixel lamp matters, the follow-up is a history VALIDITY test (previous viewZ / object id at the reprojected pixel, as SVGF does) before the blend; the clip alone is not enough. Opt-in stays as built.


### P4.5d: history validity test for `emissionTemporal` (V925; same scene, SVGF, `emitThreshold=8`, 3 hashed seeds)

Built in `bench/realtime/chain.ts` (opt-in per session via `arm.emissionTemporal.validateDepth`, off by default: the pass, its shader text for `validate` 0 and every default session are unchanged). The emission pass keeps copies of last frame's `viewZ` and `normal` and, before the blend, tests each of the 4 bilinear history taps (SVGF's per-tap test, weights renormalised over the valid taps, none valid = restart from the current sample): previous depth at the tap against this pixel's own previous depth (`motion.w`) within `validateDepth` (2%), and normals cos >= 0.9. The history is rounded to f16 in the shader as before (V910). Arms (page arg `emisT=on:alpha:clip:validateDepth[:r|s]`):
- `_v0.02`: the exact test above. `_v0.02_range`: a tap is valid when its depth lies in the range of the previous depths of the pixel's 3x3 (no normal test). `_v0.02_still`: the exact test, skipped where the motion vector is ~0 (still camera).
- Run: `node bench/runner/run.ts --page realtime-pipeline --load-wait 0 --no-lock --timeout 1500000 --args scenes=sponza-lamps-visible scenarios=static,path emitThreshold=8 refFile=<static reference of the first run> emisT=<arms> variants=svgf pathVariants=svgf ad=seed:<s>` (seeds 2261973619 / 229111015 / 3983417082; `range`: seed 1 only, it ghosted at once). Load average 3-30 (other agents' jobs), best effort, quality only. Metric dumps: `bench/results/realtime-quality/v915_*.json`; region error: `node bench/realtime/emission-region-error.ts <run dirs> --ref <reference.pfm>`.

| metric (mean of seeds) | emisOff | emisOn (V7.4) | on clip 1 | exact test | exact + clip 1 | range test (1 seed) | **still-bypass test** | still-bypass + clip 1 |
|---|---|---|---|---|---|---|---|---|
| static f64 final relMSE | 0.0597 | 0.319 | 0.268 | 0.0531 | 0.0558 | 0.287 | 0.319 | 0.268 |
| static f64 final relBias | -0.251 | -0.184 | -0.186 | -0.255 | -0.263 | -0.178 | -0.184 | -0.186 |
| static f64 final FLIP | 0.125 | 0.127 | 0.126 | 0.125 | 0.124 | 0.127 | 0.127 | 0.126 |
| static final relBias emit | -0.362 | -0.258 | -0.261 | -0.368 | -0.382 | -0.249 | -0.258 | -0.261 |
| static final absflicker emit | 0.549 | 0.0814 | 0.0859 | 0.467 | 0.517 | 0.0865 | 0.0814 | 0.0859 |
| static denoised absflicker emit | 12.5 | 1.28 | 1.47 | 12.7 | 13 | 1.55 | 1.28 | 1.47 |
| path boil k4 final | 0.0106 | 0.0134 | 0.0143 | 0.0105 | 0.0107 | 0.013 | 0.0106 | 0.0109 |
| path pose21 final relmse | 0.085 | 1.48e+03 | 12.5 | 0.139 | 0.131 | 516 | 0.418 | 0.147 |
| path pose42 final relmse | 0.112 | 3.02e+03 | 7.6 | 0.108 | 0.139 | 789 | 0.321 | 0.153 |
| path pose63 final relmse | 0.194 | 1.83e+03 | 19.8 | 0.367 | 0.295 | 1.2e+03 | 0.42 | 0.576 |
| path pose21 / 42 / 63 final FLIP | 0.150 / 0.147 / 0.124 | 0.165 / 0.194 / 0.183 | 0.153 / 0.149 / 0.126 | 0.151 / 0.148 / 0.125 | 0.152 / 0.148 / 0.124 | 0.164 / 0.191 / 0.176 | 0.151 / 0.148 / 0.124 | 0.151 / 0.147 / 0.125 |
| path final firefly % (3 poses) | 0.10 / 0.16 / 0.13 | 1.4 / 5.0 / 5.7 | 0.21 / 0.25 / 0.25 | 0.11 / 0.16 / 0.14 | 0.12 / 0.17 / 0.15 | 1.3 / 4.1 / 4.8 | 0.12 / 0.17 / 0.15 | 0.11 / 0.17 / 0.15 |

Tonemapped region error (lamps dilated by 2; MSE x 1e-3 / energy ratio to reference; mean of 3 seeds; same method as above):

| case | Off | On | On clip 1 | exact | exact + clip 1 | **still** | still + clip 1 |
|---|---|---|---|---|---|---|---|
| static, frame 64 | 47.1 / 0.64 | 40.0 / 0.74 | 40.4 / 0.74 | 46.6 / 0.63 | 45.2 / 0.62 | **40.0 / 0.74** | 40.4 / 0.74 |
| path pose 21 | 71.1 / 0.44 | 159.2 / 0.69 | 98.4 / 0.63 | 72.6 / 0.43 | 68.9 / 0.45 | **72.9 / 0.43** | 67.8 / 0.46 |
| path pose 42 | 78.9 / 0.42 | 160.6 / 0.63 | 100.2 / 0.58 | 78.6 / 0.43 | 75.5 / 0.43 | **78.6 / 0.42** | 74.7 / 0.44 |
| path pose 63 | 61.9 / 0.51 | 150.8 / 0.73 | 91.6 / 0.68 | 63.1 / 0.51 | 60.3 / 0.53 | **62.1 / 0.52** | 59.8 / 0.54 |

(Reproduces the P4.5c table above: Off 47.1 / 73.0, On 40.0 / 160.8.)

Findings:
1. **The exact per-tap test removes the ghost trails but also the AA benefit.** On a path it equals `off` (tonemapped region error 72.6 vs 71.1 at pose 21; whole-image relMSE 0.1-0.4 vs 0.09-0.2, fireflies 0.11-0.17% vs 0.10-0.16%, FLIP equal, ring energy 0.011 vs 0.009 against 0.18 for plain `on`). On the static camera it is ALSO `off`: the sub-pixel lamp's silhouette pixels change surface (lamp or wall) every frame under the sampler's jitter, so the test rejects exactly the pixels the plane's AA needs (energy 0.63, denoised absolute flicker 12.7, i.e. nothing gained).
2. **A looser, neighbourhood test brings the ghosts back** (`range`, 1 seed: relMSE 516-1200, 1.3-4.8% fireflies). The history carries the lamp's colour, but the stored depth is the pixel's own surface, so a ghost that lodges in a 1 px band is "valid" next frame and the trail walks outward one pixel per frame. A depth-only validity test cannot hold this; the history texture would need its own depth (the depth it was shaded on).
3. **Bypassing the test where the camera is still is the working arm** (`still`): with zero motion nothing can be disoccluded, so the static frames are exactly plain `on` (denoised absolute flicker 12.5 -> 1.28, lamp energy 0.64 -> 0.74, tonemapped lamp error -15%), and the moving frames equal `off` on tonemapped region error (+-1% without clip, -4..-9% with clip 1) and on FLIP, with boil k4 equal to off (0.0106 / 0.0109 against 0.0106; plain `on` 0.0134). Whole-image relMSE on a path is 2-5x off's (0.32-0.58 against 0.09-0.2) from the same reference-black spill pixels as in finding 1 of P4.5c, with no extra fireflies (0.12-0.17%).
4. **Does the validated arm beat `off` on moving and static?** On lamp-region tonemapped error: static yes (-15%), moving a tie (without clip) or a small win (clip 1, -4..-9%, one-seed-spread 2%). On whole-image relMSE it loses on both (static 5x, moving 2-5x: reference-black pixels beside the lamp that receive a little glow; the metric's 0.01 floor), final FLIP is equal, and on static the reference-normalised emitter flicker is 20% higher (0.0415 -> 0.050) although the absolute one is 7x lower. So it removes the objection of finding 2 (the ghosts) but does not turn `emissionTemporal` into a clear win.
5. **Recommendation: keep `emissionTemporal` off by default** (no default changed). The one case where it pays is a still camera with a sub-pixel emitter, and there `still` is the safe setting: it needs the extra pass and two guide copies per frame (a `viewZ` and a `normal` copy; QUIET-PASS cost row), and the upscaler's own accumulation already settles a still frame. If a lamp-heavy real-time scene wants it, enable `validateDepth: 0.02, validateStill: true, clip: 1`. Not tried: a history that stores its own depth (finding 2), motion-gated alpha for slow motion.


### P4.5e: where the whole-image error comes from (same scene, SVGF, `emitThreshold=8`, 3 hashed seeds, Windows)

Question: with the validated arm (`still` = `on:0.1:0:0.02:s`), whole-image final relMSE is 2-5x `off`'s while the tonemapped lamp error is better. P4.5c / P4.5d blamed "spill" onto reference-black pixels next to the lamps. Where does the spill come from, and can it be removed without losing the static flicker gain or the ghost removal?

Setup: RTX 3060 Laptop, Chrome 159 / D3D12, 2026-12-17, `--gpu nvidia --no-lock --load-wait 0`. The GPU was shared with another agent's quality pages at 88-96 °C and 210-350 MHz SM (thermal slowdown): quality only, no timing. Denoiser: the `den-f16-int` build (f16 integer rounding fix). The static reference is ours at 2048 spp (as before); the path references are 256 spp (512 on the Mac), so the path numbers are not comparable with P4.5d's except as ratios. Static `off` reproduces the Mac's: final relMSE 0.0599 against 0.0597, tonemapped region error 49.1 against 47.1.
Runs: `node bench/runner/run.ts --page realtime-pipeline --gpu nvidia --no-lock --load-wait 0 --args scenes=sponza-lamps-visible scenarios=static emitThreshold=8 emisT=off,on:0.1:0:0.02:s,on:0.1:0:0.02:s:t,on:0.1:0:0.02:s:g,on:0.1:0:0.02:s:n,on:0.1:0:0.02:s:tgn variants=svgf refFile=<reference> ad=seed:<s>`. The path runs use the same arms with `scenarios=path pathRefSpp=256 pathRefFrom=<dir>` (`pathRefFrom` / `pathRefHave` are new page args that reuse path references from an earlier run). With `emitThreshold`, the page now also uploads the emission plane (`-emission`) and the emission history (`-emishist`) at the render size, and the denoised stage at every path pose. Metric dumps: `bench/results/realtime-quality/p45e_*.json`. The split: `node bench/realtime/emission-spill.ts <run dirs> --ref <reference> [--pathrefs <dir>]`. Region error: `emission-region-error.ts` (now also takes `--pathrefs`). Every number is the median over the 3 seeds; the static seed spread is below 2%.

**The split.** relMSE (the page's metric: mean over pixels of the rgb mean of (t - r)^2 / (r^2 + 0.01)) is cut into region terms that add up to the image's value. Regions: `lamp` = reference luminance >= 8. `ring ~0` = the 2 px ring around the lamps (1 px at the render size) where the reference luminance is below 0.1, i.e. the spill pixels: 3434 display pixels static, 2864-3224 on the path poses. `ring` = the rest of that ring. `rest` = everything else. Stages:
- `hist`: the emission history at the render size against the reference resampled to the render size. Only the lamp and ring regions are scored, because the plane has no surfaces.
- `render`: the denoised stage, i.e. composite = SVGF + emission, at the render size.
- `upsampled`: `render` bilinearly resampled to the display, i.e. the chain without the upscaler's temporal path.
- `final`: the upscaler's output.

| static f64 | relMSE | lamp | ring ~0 | ring | rest | mean luma of the ring ~0 pixels |
|---|---|---|---|---|---|---|
| off: hist / render / final | 6.2e-3 / 0.083 / **0.0599** | 4.4e-3 / 4.1e-3 / 1.6e-3 | 3.0e-4 / 8.5e-3 / **0.0156** | 1.6e-3 / 1.9e-3 / 2.6e-3 | 0 / 0.069 / 0.040 | 0 / 0.084 / 0.147 |
| still: hist / render / final | 2.4e-3 / 0.078 / **0.299** | 8.1e-4 / 5.5e-4 / 8.6e-4 | 2.9e-4 / 0.0104 / **0.212** | 1.3e-3 / 3.1e-3 / 0.042 | 0 / 0.063 / 0.043 | 3.7e-4 / 0.086 / **0.744** |
| (both: upsampled, i.e. bilinear instead of the upscaler) | off 226, still 72 | | off 177, still 57 | | | 13.1, 11.3 |

| path, still (pose 21 / 42 / 63) | relMSE | ring ~0 | mean luma ring ~0 |
|---|---|---|---|
| off: hist | 5e-3 / 6e-3 / 5e-3 | 2e-4 / 2e-4 / 3e-4 | 0 / 0 / 0 |
| still: hist | **1.52** / 0.013 / **0.388** | **0.847** / 7.8e-3 / **0.318** | 0.353 / 0.024 / 0.234 |
| off: final | 0.0996 / 0.135 / 0.254 | 0.0104 / 0.0232 / 0.103 | 0.19 / 0.26 / 0.29 |
| still: final | 0.600 / 0.296 / 0.403 | 0.378 / 0.047 / 0.211 | 0.43 / 0.30 / 0.39 |

Findings (mechanism):
1. **Static camera: the history is right, and the upscaler makes the spill.** At the render size the emission history puts nothing on the spill pixels (`hist` ring ~0 term 2.9e-4 with mean luma 4e-4, the same as `off`'s raw plane). The denoised stage is as good as `off`'s (0.078 vs 0.083). The ring ~0 term only appears after the upscaler (0.0104 -> 0.212; mean luma 0.15 for `off`, 0.74 for `still`), and it is 71% of `still`'s final relMSE.
   - The cause is the space each side averages in. pmndrs/upscaler stores and accumulates its history as x / (1 + max(r, g, b)) (its `tonemapI`; checked in the 0.6.1 bundle).
   - With `off` it receives a binary 0 / 480 coverage sample per frame and averages it in that space. A render pixel the lamp covers a fraction c of then settles near T^-1(0.998 c), e.g. 0.33 for c = 0.25. That value is dim, which is also why `off` loses 37% of the lamp energy.
   - The emission history averages the same samples LINEARLY and hands the upscaler a steady c x 480. The upscaler passes that through and its reconstruction spreads it over the 2x2+ display pixels of the render pixel, most of which are black in the reference. A pixel at 1 against a reference of 0 costs 100 under the 0.01 floor.
   - So it is neither the bilinear taps (no motion, t = 0) nor the clip (off). A plain bilinear 2x upsample would be far worse (ring ~0 term 57-177 for both arms): the upscaler's tonemapped accumulation is what keeps `off`'s spill small.
2. **Moving camera: a second source, in the history itself.** On the path the `still` arm's render-size history carries glow on the spill pixels (ring ~0 term 0.85 at pose 21, 0.32 at pose 63; `off` 2e-4). The exact per-tap test passes these taps: they lie on the same wall surface, whose history was mixed with lamp coverage while the lamp's silhouette passed over it. The upscaler then halves that term (0.85 -> 0.38) but cannot remove it.

**Fixes** (P4.5e, `emissionTemporal.spill` bit flags, page `emisT=on:alpha:clip:validateDepth:s:<t|g|n>`; all on top of `still`, no clip):
- `t`: blend, clip and bilinear taps in the upscaler's own space x / (1 + max(rgb)) (Karis' resolve). The history then stores T^-1(the mean of T(x)).
- `g`: no history where this frame's 3x3 emission is all zero. The current sample (0) is written and the count restarts, so no glow persists where no lamp is.
- `n`: nearest history tap where the 4 taps span a lamp edge (max > 4 min + 0.5).
- `tgn`: all three.

| metric (median of 3 seeds) | off | still (P4.5d) | still + t | still + g | still + n | **still + tgn** |
|---|---|---|---|---|---|---|
| static f64 final relMSE | 0.0599 | 0.299 | 0.0568 | 0.236 | 0.273 | **0.0557** |
| static f64 final relMSE ring ~0 term | 0.0156 | 0.212 | 0.0099 | 0.173 | 0.196 | 0.0101 |
| static f64 final FLIP | 0.126 | 0.127 | 0.126 | 0.127 | 0.127 | 0.126 |
| static f64 final relBias (whole / lamps) | -24% / -37% | -16% / -25% | -24% / -37% | -16% / -25% | -16% / -25% | -24% / -37% |
| static tonemapped region error x 1e-3 / energy ratio | 49.1 / 0.63 | **38.4 / 0.75** | 43.3 / 0.63 | 39.5 / 0.75 | 37.9 / 0.75 | 45.5 / 0.63 |
| static final flicker emit (ref-norm) | 0.0395 | 0.059 | **0.0137** | 0.060 | 0.059 | 0.0158 |
| static final absflicker emit | 0.868 | 0.475 | **0.378** | 0.477 | 0.414 | 0.379 |
| static denoised absflicker emit | 12.5 | 1.26 | **0.31** | 2.06 | 1.26 | 0.32 |
| path final relMSE pose 21 / 42 / 63 | 0.0996 / 0.135 / 0.254 | 0.600 / 0.296 / 0.403 | 0.099 / 0.128 / 0.238 | 0.103 / 0.138 / 0.218 | 0.132 / 0.166 / 0.271 | **0.100 / 0.122 / 0.185** |
| path tonemapped region error x 1e-3, pose 21 / 42 / 63 | 82.2 / 85.6 / 64.8 | 83.3 / 87.7 / 65.8 | 80.7 / 87.1 / 64.3 | 81.7 / 84.6 / 65.2 | 81.8 / 85.1 / 64.4 | 81.0 / 84.8 / 64.9 |
| path final FLIP pose 21 / 42 / 63 | 0.176 / 0.160 / 0.140 | 0.177 / 0.161 / 0.140 | 0.176 / 0.158 / 0.139 | 0.177 / 0.158 / 0.139 | 0.176 / 0.160 / 0.139 | 0.175 / 0.159 / 0.140 |
| path final firefly % pose 21 / 42 / 63 | 0.097 / 0.197 / 0.159 | 0.135 / 0.204 / 0.174 | 0.099 / 0.196 / 0.166 | 0.103 / 0.209 / 0.164 | 0.109 / 0.199 / 0.165 | 0.100 / 0.189 / 0.160 |
| path boil k1 / k4 final | 0.00529 / 0.00837 | 0.00530 / 0.00840 | 0.00523 / 0.00829 | 0.00528 / 0.00838 | 0.00530 / 0.00841 | 0.00525 / 0.00831 |

Findings (fixes):
3. **`t` removes the static spill at its source**, by averaging where the upscaler averages:
   - Final relMSE 0.299 -> 0.0568, below `off`'s 0.0599; the ring ~0 term 0.212 -> 0.0099, below `off`'s 0.0156.
   - It keeps, and improves, the flicker gain: the reference-normalised emitter flicker is 2.9x below `off`'s (0.0137 against 0.0395; `still` was 1.5x ABOVE `off` on this metric), the absolute flicker is 2.3x lower, and the denoised stage is 40x steadier.
   - The tonemapped lamp error is 12% below `off`'s (43.3 vs 49.1), though not as low as `still`'s 38.4.
   - The price is the lamp energy that linear averaging had won: the energy ratio is back at `off`'s 0.63 (relBias_emit -37%), because a mean in tonemapped space of a binary coverage underestimates the linear mean. That loss comes from the upscaler / tonemapped-resolve convention, not from the plane.
   - On the path it also removes the history glow (pose 21 `hist` ring ~0 term 0.85 -> 2e-4), because a partly covered history in that space is dim.
4. **`g` kills the moving-camera history glow but not the static spill.** On a still camera almost every spill pixel has the lamp in its 3x3 (render size), so it only trims the spill (0.299 -> 0.236, still 4x `off`). On the path the render-size history is clean (pose 21 ring ~0 term 0.85 -> 3e-4), and the final relMSE is at or below `off` on 2 of 3 poses.
5. **`n` barely matters.** Static t = 0, and on the path the history's own taps are not the glow source.
6. **`tgn` is the best arm.**
   - Static: relMSE 0.0557 (-7% vs `off`), flicker as `t`, tonemapped region error -7%.
   - Path: relMSE -10% / -27% at poses 42 / 63, +0.5% at pose 21 (inside its 0.092..0.103 seed range). Tonemapped region error, FLIP, fireflies and boil are equal to `off` within 1-2%, so the V925 ghost removal holds.

**Verdict.**
- The whole-image rise has two parts. The bigger one, on a still camera, is a mismatch of averaging spaces: a linear history fed to an upscaler that accumulates in x / (1 + max). The second, while moving, is coverage glow kept in the validated history.
- Blending the emission history in the upscaler's space (`t`, plus `g` for motion) removes both. With them, **`emissionTemporal` beats `off` on whole-image relMSE AND on the tonemapped lamp error on the still camera** (0.0557 vs 0.0599; 45.5 vs 49.1), **ties or wins on the path** (relMSE -10..-27% on 2 poses, equal on 1; region error +-1%), and has a 2.5-2.9x lower lamp flicker.
- What it gives up against `still` is the +12 points of lamp energy (0.75 -> 0.63) and 15% of tonemapped lamp error (38.4 -> 45.5). That is a real trade between energy and spill, decided by the metric.
- **No default changed**: `emissionTemporal` stays off. If it is enabled for a lamp-heavy scene, use `validateDepth: 0.02, validateStill: true, spill: 7` (`tgn`); `spill: 0` runs the P4.5d arithmetic unchanged. The shader text did change, so a compiler could contract differently; that was not checked bit for bit, and only sessions with `emissionTemporal` build this pass (media sessions with `frameMedia` do by default, V7.5).
- It still costs the extra pass and the two guide copies (QUIET-PASS row).
- Open: a "linear energy, tonemapped footprint" variant (e.g. keep the linear mean, but hand the upscaler the tonemapped one only on partly covered pixels) might keep the 0.75 energy without the spill; and an equal check on a second lamp scene.


## R3: termination at equal spp after the denoiser

Kernel `mode: 'realtime'`, maxDepth 4 (the reference is our tracer at depth 4, no RR), SVGF -> upscaler, `spp` samples per frame averaged. Policies: `cap` = depth cap only (the real-time default); `rr1` / `rr2` = Russian roulette from depth 1 / 2; `thr0.05` / `thr0.2` = `integrator.throughputCutoff` (biased). Columns: `den` = denoised stage against the render-size reference, `final` = after the upscaler; relMSE / relBias / LDR-FLIP (mean and max) at the last static frame; fire% = pixels above 10x the reference's own 99.9th-percentile luminance as the page defines it; flicker = the page's final-stage flicker; path = 2 poses of a camera orbit (relMSE mean, relBias mean) and boil k=1. Last column: the policy's ratio to `cap` of the denoised / final relMSE. Means over the seeds named.

Command (per scene, per seed): `node bench/runner/run.ts --page realtime-pipeline --timeout 1500000 --load-wait 0 --args scenes=<scene> scenarios=static,path maxDepth=4 spp=1,2,4 policy=cap,rr1,rr2,thr0.05,thr0.2 variants=svgf pathVariants=svgf frames=<32 | 24> checkpoints=... pathFrames=... pathRefs=2 pathRefSpp=<512 | 256> refSpp=<2048 | 1024> ad=seed:<s>`.

### Cornell (512 -> 1024, 32 static frames, 3 seeds)

| policy | spp | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final FLIP max | raw fire% | final fire% | final flicker | path boil k1 | path final relMSE (poses mean) | path relBias | rel. to cap: den relMSE / final relMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cap | 1 | 0.00229 | -3.34e-4 | 0.00136 | -0.0668 | 0.0476 | 0.702 | 0.163 | 0 | 8.26e-4 | 0.00111 | 0.00179 | -0.0575 | 1 / 1 |
| rr1 | 1 | 0.0024 | -8.85e-4 | 0.00147 | -0.069 | 0.054 | 0.706 | 0.453 | 0 | 9.48e-4 | 0.00112 | 0.0019 | -0.0585 | 1.05 / 1.08 |
| rr2 | 1 | 0.00235 | -6.41e-4 | 0.00142 | -0.0683 | 0.0518 | 0.702 | 0.262 | 0 | 8.95e-4 | 0.00112 | 0.00184 | -0.0574 | 1.03 / 1.04 |
| thr0.05 | 1 | 0.00229 | -3.41e-4 | 0.00136 | -0.0668 | 0.0476 | 0.702 | 0.163 | 0 | 8.26e-4 | 0.00111 | 0.00179 | -0.0575 | 1 / 1 |
| thr0.2 | 1 | 0.0023 | -0.00186 | 0.00139 | -0.071 | 0.0522 | 0.703 | 0.163 | 0 | 8.26e-4 | 0.00112 | 0.00175 | -0.0617 | 1 / 1.02 |
| cap | 2 | 0.00136 | 0.00117 | 0.00304 | -0.0574 | 0.0416 | 0.564 | 0.0281 | 0 | 6.91e-4 | 9.36e-4 | 0.00188 | -0.0387 | 1 / 1 |
| rr1 | 2 | 0.00157 | 9.26e-4 | 0.00306 | -0.0579 | 0.0469 | 0.556 | 0.105 | 0 | 7.88e-4 | 9.42e-4 | 0.00194 | -0.0383 | 1.15 / 1.01 |
| rr2 | 2 | 0.00145 | 0.00111 | 0.00307 | -0.0574 | 0.0452 | 0.562 | 0.0645 | 0 | 7.47e-4 | 9.38e-4 | 0.00192 | -0.0384 | 1.06 / 1.01 |
| thr0.05 | 2 | 0.00136 | 0.00117 | 0.00304 | -0.0575 | 0.0416 | 0.563 | 0.0281 | 0 | 6.91e-4 | 9.36e-4 | 0.00188 | -0.0387 | 1 / 1 |
| thr0.2 | 2 | 0.00137 | -3.56e-4 | 0.00304 | -0.0615 | 0.0468 | 0.563 | 0.0281 | 0 | 6.88e-4 | 9.37e-4 | 0.00184 | -0.0425 | 1 / 1 |
| cap | 4 | 0.00102 | 0.00141 | 0.00697 | -0.0171 | 0.0371 | 0.607 | 0.00267 | 1.91e-4 | 5.78e-4 | 8.16e-4 | 0.00259 | -0.0295 | 1 / 1 |
| rr1 | 4 | 0.00115 | 0.00145 | 0.00691 | -0.0314 | 0.042 | 0.602 | 0.0225 | 1.91e-4 | 6.53e-4 | 8.21e-4 | 0.00263 | -0.0292 | 1.13 / 0.991 |
| rr2 | 4 | 0.00108 | 0.00129 | 0.00699 | -0.0313 | 0.0403 | 0.606 | 0.0201 | 1.91e-4 | 6.23e-4 | 8.19e-4 | 0.00262 | -0.0294 | 1.06 / 1 |
| thr0.05 | 4 | 0.00102 | 0.0014 | 0.00697 | -0.0171 | 0.0371 | 0.607 | 0.00267 | 1.91e-4 | 5.78e-4 | 8.16e-4 | 0.00259 | -0.0295 | 1 / 1 |
| thr0.2 | 4 | 0.00102 | -1.30e-4 | 0.00695 | -0.0197 | 0.0428 | 0.606 | 0.00267 | 1.91e-4 | 5.76e-4 | 8.17e-4 | 0.00255 | -0.0336 | 1 / 0.997 |

### sponza-white (960x540 -> 1080p, 24 static frames, 2 seeds)

| policy | spp | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final FLIP max | raw fire% | final fire% | final flicker | path boil k1 | path final relMSE (poses mean) | path relBias | rel. to cap: den relMSE / final relMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cap | 1 | 0.0465 | -0.0117 | 0.037 | -0.0492 | 0.121 | 0.976 | 2.68 | 0.174 | 0.00506 | 0.00527 | 0.0502 | -0.0386 | 1 / 1 |
| rr1 | 1 | 0.124 | -0.031 | 0.0498 | -0.0794 | 0.174 | 0.976 | 2.3 | 0.219 | 0.00922 | 0.0068 | 0.0628 | -0.0626 | 2.67 / 1.35 |
| rr2 | 1 | 0.0948 | -0.0279 | 0.0462 | -0.0755 | 0.169 | 0.977 | 2.24 | 0.202 | 0.00858 | 0.00633 | 0.0599 | -0.0585 | 2.04 / 1.25 |
| thr0.05 | 1 | 0.0465 | -0.0117 | 0.037 | -0.0492 | 0.121 | 0.976 | 2.68 | 0.174 | 0.00506 | 0.00527 | 0.0502 | -0.0386 | 1 / 1 |
| thr0.2 | 1 | 0.0641 | -0.125 | 0.0583 | -0.166 | 0.264 | 0.975 | 2.13 | 0.134 | 0.00451 | 0.00537 | 0.0648 | -0.178 | 1.38 / 1.58 |
| cap | 2 | 0.0285 | -0.00567 | 0.0299 | -0.0342 | 0.103 | 0.974 | 1.82 | 0.14 | 0.00402 | 0.00459 | 0.0455 | -0.0279 | 1 / 1 |
| rr1 | 2 | 0.0606 | -0.0179 | 0.0398 | -0.0588 | 0.144 | 0.975 | 2.82 | 0.194 | 0.00672 | 0.00559 | 0.0546 | -0.0466 | 2.13 / 1.33 |
| rr2 | 2 | 0.0527 | -0.0154 | 0.0369 | -0.051 | 0.137 | 0.975 | 2.39 | 0.177 | 0.00647 | 0.00525 | 0.052 | -0.0423 | 1.85 / 1.23 |
| thr0.05 | 2 | 0.0285 | -0.00567 | 0.0299 | -0.0342 | 0.103 | 0.974 | 1.82 | 0.14 | 0.00402 | 0.00459 | 0.0455 | -0.0279 | 1 / 1 |
| thr0.2 | 2 | 0.046 | -0.119 | 0.0485 | -0.15 | 0.249 | 0.974 | 1.39 | 0.11 | 0.00356 | 0.00464 | 0.0581 | -0.166 | 1.61 / 1.62 |
| cap | 4 | 0.0192 | -0.00451 | 0.025 | -0.027 | 0.0925 | 0.974 | 0.761 | 0.102 | 0.00326 | 0.00421 | 0.043 | -0.0229 | 1 / 1 |
| rr1 | 4 | 0.036 | -0.0125 | 0.033 | -0.041 | 0.121 | 0.975 | 2.4 | 0.161 | 0.00525 | 0.00482 | 0.0498 | -0.0323 | 1.87 / 1.32 |
| rr2 | 4 | 0.0314 | -0.00931 | 0.0304 | -0.0377 | 0.117 | 0.975 | 2.06 | 0.141 | 0.00495 | 0.00461 | 0.0476 | -0.031 | 1.63 / 1.22 |
| thr0.05 | 4 | 0.0192 | -0.00451 | 0.025 | -0.027 | 0.0925 | 0.974 | 0.761 | 0.102 | 0.00326 | 0.00421 | 0.043 | -0.0229 | 1 / 1 |
| thr0.2 | 4 | 0.037 | -0.117 | 0.0424 | -0.142 | 0.239 | 0.97 | 0.54 | 0.0754 | 0.00286 | 0.00426 | 0.0547 | -0.161 | 1.93 / 1.7 |

### Tier 1: MetalRoughSpheres (textured glossy, 16 static frames, 2 seeds, reference 1024 spp)

| policy | spp | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final FLIP max | raw fire% | final fire% | final flicker | path boil k1 | path final relMSE (poses mean) | path relBias | rel. to cap: den relMSE / final relMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cap | 1 | 0.0195 | -0.00451 | 0.00576 | -0.0112 | 0.0494 | 0.811 | 0.0186 | 0 | 0.00239 | 0.00536 | 0.0239 | -0.0183 | 1 / 1 |
| rr1 | 1 | 0.0463 | -0.00434 | 0.00739 | -0.0152 | 0.0586 | 0.97 | 0.0317 | 0 | 0.00335 | 0.00577 | 0.0259 | -0.0231 | 2.38 / 1.28 |
| rr2 | 1 | 0.0271 | -0.00459 | 0.00625 | -0.0119 | 0.0523 | 0.974 | 0.0189 | 0 | 0.00263 | 0.00548 | 0.0245 | -0.0191 | 1.39 / 1.09 |
| thr0.2 | 1 | 0.0199 | -0.00913 | 0.00623 | -0.0158 | 0.0572 | 0.816 | 0.0169 | 0 | 0.00238 | 0.00543 | 0.0241 | -0.0241 | 1.02 / 1.08 |
| cap | 2 | 0.0115 | -0.00528 | 0.0056 | -0.00945 | 0.0473 | 0.745 | 0.0129 | 0 | 0.00174 | 0.00493 | 0.0245 | -0.0161 | 1 / 1 |
| rr1 | 2 | 0.0223 | -0.00569 | 0.00639 | -0.0125 | 0.0534 | 0.92 | 0.018 | 0 | 0.00245 | 0.00527 | 0.0253 | -0.0191 | 1.94 / 1.14 |
| rr2 | 2 | 0.0163 | -0.00541 | 0.00582 | -0.00987 | 0.0492 | 0.886 | 0.0131 | 0 | 0.00191 | 0.00499 | 0.0247 | -0.0165 | 1.42 / 1.04 |
| thr0.2 | 2 | 0.012 | -0.00954 | 0.00606 | -0.0137 | 0.0551 | 0.75 | 0.0116 | 0 | 0.00174 | 0.00498 | 0.0246 | -0.0215 | 1.04 / 1.08 |
| cap | 4 | 0.0161 | -0.004 | 0.00658 | -0.00691 | 0.0456 | 0.733 | 0.00551 | 0 | 0.00123 | 0.00474 | 0.0249 | -0.014 | 1 / 1 |
| rr1 | 4 | 0.0211 | -0.00433 | 0.007 | -0.00814 | 0.0496 | 0.797 | 0.0118 | 0 | 0.00171 | 0.00488 | 0.0252 | -0.0153 | 1.31 / 1.06 |
| rr2 | 4 | 0.0187 | -0.00406 | 0.0067 | -0.00717 | 0.0469 | 0.767 | 0.0114 | 0 | 0.00137 | 0.00477 | 0.025 | -0.0142 | 1.16 / 1.02 |
| thr0.2 | 4 | 0.0166 | -0.00807 | 0.00692 | -0.011 | 0.0538 | 0.727 | 0.00509 | 0 | 0.00123 | 0.00479 | 0.0249 | -0.0192 | 1.03 / 1.05 |

### R3 findings

1. **The depth cap wins on every scene at equal spp.** Against `cap`, RR from depth 1 / 2 raises the denoised relMSE 1.05 / 1.03x (Cornell, simple), 1.9-2.7x / 1.6-2.0x (sponza-white) and 1.3-2.4x / 1.16-1.4x (MetalRoughSpheres); after the upscaler the penalty shrinks to 1.0-1.35x (the upscaler's resolution floor). RR also raises final FLIP (Sponza 0.121 -> 0.174 at 1 spp), the final-stage flicker (1.7x on Sponza) and boil (0.0053 -> 0.0068), and darkens (Sponza spp 1 relBias -3.9% -> -6.3%). Firefly percentage after the upscaler: Sponza 0.17 -> 0.21 (RR); Cornell / MetalRoughSpheres have none either way. Max FLIP is 0.97 for every policy on Sponza (an edge pixel somewhere is always wrong; not a discriminator).
2. **`throughputCutoff` 0.05 is inert at maxDepth 4**: bit-identical to `cap` on all three scenes (the product of four albedos stays above it). 0.2 (a real cutoff) is **biased**: Sponza -12..-18% (relBias -3.9% -> -17.8% at 1 spp, FLIP 0.121 -> 0.264), MetalRoughSpheres -0.6% more, Cornell -0.3% more; its relMSE is 1.6-1.9x worse on Sponza. Neither cutoff buys anything at a shallow cap; a cutoff can only matter with a deep maxDepth (offline / preview 8+), which the real-time presets do not use.
3. **More spp helps the denoised stage but not the final one** (Cornell final relMSE 0.0014 -> 0.0070 from 1 to 4 spp while denoised falls 0.0023 -> 0.0010; Sponza and Tier 1 flat): the sampler owns the jitter, so spp > 1 averages N sub-pixel positions inside each frame (a pixel-box prefilter) and the upscaler no longer gets the sub-pixel information it accumulates from 1-spp frames. Consistent with the numbers, not separately isolated here. For real-time defaults this argues for 1 spp frames with the upscaler, not 2-4 spp frames.
4. **Defaults stay**: depth cap, no RR, no cutoff (D32 / realtime preset). No variant wins on quality on all scenes, and RR would only cost less work per frame; whether the saved rays buy the noise back is the equal-time row (QUIET-PASS "R3 (#58), equal-time half": `scenarios=timing`).
5. Reference floor: Tier 1 1024 spp reference, denoised relMSE is not monotone in spp on MetalRoughSpheres (0.0115 at 2 spp, 0.0161 at 4; the final is flat): not investigated, compare within a spp column.

## R9: biased preset entries against their exact fallback (static f32 / f16 frames, SVGF -> upscaler, maxDepth 2, 2 seeds, 1024 spp references, 24-frame orbit with 2 poses at 128 spp)

Each entry of the `realtime` preset that is approximate, with the preset on one row and the unbiased / full fallback on the other. Command pattern: `--args scenes=<scene> scenarios=static,path variants=svgf pathVariants=svgf frames=32 checkpoints=1,4,32 stableFrom=16 pathFrames=24 pathRefs=2 pathRefSpp=128 refSpp=1024 ad=seed:<s>[,materialLod:full | ,textureLod:0 | ,alphaShadow:policy] [restir=off,on bias=unbiased | restir=on bias=biased]`. Seeds change the metrics in the 3rd digit or not at all (blue-noise sampler): the 2-seed means are almost the per-seed values.

#### ClearCoatTest-notex, materialLod

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| secondary (preset) (2) | 0.00348 | -0.00151 | 0.00235 | -0.00666 | 0.0358 | 7.43e-4 | 0.00704 | -0.0245 | 0.0639 | 0.00315 |
| full (2) | 0.00335 | -0.00152 | 0.00221 | -0.00665 | 0.0342 | 6.92e-4 | 0.00695 | -0.0244 | 0.0629 | 0.00315 |

#### MetalRoughSpheres, materialLod

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| secondary (preset) (2) | 0.0236 | -0.00503 | 0.00519 | -0.0119 | 0.0473 | 0.00174 | 0.0223 | -0.0191 | 0.0798 | 0.00474 |
| full (2) | 0.0171 | -0.00497 | 0.00513 | -0.0118 | 0.0468 | 0.00174 | 0.0223 | -0.019 | 0.0795 | 0.00474 |

#### MetalRoughSpheres, textureLod

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| cone (preset) (2) | 0.0236 | -0.00503 | 0.00519 | -0.0119 | 0.0473 | 0.00174 | 0.0223 | -0.0191 | 0.0798 | 0.00474 |
| level 0 (2) | 0.0235 | -0.00521 | 0.00507 | -0.0121 | 0.0469 | 0.00174 | 0.0222 | -0.0193 | 0.0796 | 0.00475 |

#### tex-checker-hf, textureLod

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| cone (preset) (2) | 0.00866 | 5.52e-5 | 0.297 | -0.00493 | 0.106 | 0.00177 | 0.386 | -0.0033 | 0.118 | 0.0018 |
| level 0 (2) | 0.194 | 8.35e-4 | 0.193 | -0.0195 | 0.0928 | 0.0134 | 0.308 | -0.019 | 0.127 | 0.00857 |

#### foliage-mask, cutout shadows

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| transmit beta 0.45 (preset) (2) | 0.122 | -0.0208 | 0.162 | -0.0271 | 0.266 | 0.00224 | 0.191 | -0.0258 | 0.294 | 0.00237 |
| exact loop (2) | 0.085 | -0.0191 | 0.118 | -0.0261 | 0.233 | 0.00276 | 0.156 | -0.0291 | 0.269 | 0.00339 |

#### lights-mix-lamps, ReSTIR DI

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| NEE (2) | 0.0028 | -0.0172 | 0.00342 | -0.0283 | 0.0133 | 0.00162 | 0.00768 | -0.0128 | 0.0153 | 0.00151 |
| ReSTIR unbiased (2) | 0.00211 | -0.00102 | 0.00273 | -0.0138 | 0.0131 | 0.00118 | 0.00692 | 0.00597 | 0.0151 | 0.00132 |
| ReSTIR biased (2) | 0.00223 | -9.33e-4 | 0.00264 | -0.0133 | 0.0139 | 0.00123 | 0.00706 | 0.00535 | 0.015 | 0.00131 |

#### lights-mix, ReSTIR DI

| arm (seeds) | den relMSE | den relBias | final relMSE | final relBias | final FLIP | final flicker | path relMSE (poses) | path relBias | path FLIP | boil k1 |
|---|---|---|---|---|---|---|---|---|---|---|
| NEE (2) | 0.00721 | -8.28e-5 | 0.016 | -0.00762 | 0.00959 | 0.00172 | 0.0199 | 0.00245 | 0.00928 | 0.00245 |
| ReSTIR unbiased (2) | 0.00403 | 0.00127 | 0.0127 | -0.00236 | 0.00918 | 0.00178 | 0.018 | 0.00186 | 0.0103 | 0.00244 |
| ReSTIR biased (2) | 0.00423 | -0.00874 | 0.0124 | -0.0111 | 0.0109 | 0.00183 | 0.0178 | -0.00651 | 0.0111 | 0.00243 |


### R9 findings

| preset entry | fallback | verdict on quality | keep the preset value? |
|---|---|---|---|
| `materialLod: 'secondary'` | `'full'` | Final stage and path identical to 3 digits on ClearCoatTest-notex and MetalRoughSpheres (relBias identical: -0.67% / -1.19%, unbiased on average as designed); the DENOISED stage is noisier: MetalRoughSpheres 0.0236 against 0.0171 (+38%), ClearCoat +4%; final FLIP +5% on ClearCoat. The noise is hidden by the upscaler's resolution floor (maxDepth 2: one reduced vertex) | yes (cost half: QUIET-PASS R1) |
| `textureLod: 'cone'` | level 0 | Wins where texture detail exceeds the pixel: tex-checker-hf denoised relMSE 0.0087 against 0.194 (22x), final-stage flicker 0.0018 against 0.0134 (7.6x), boil 0.0018 against 0.0086; but it blurs the sharp reference (final relMSE 0.297 against 0.193, final FLIP 0.106 against 0.093, path FLIP 0.118 against 0.127: mixed). A textured scene whose texels are already about a pixel (MetalRoughSpheres) is unchanged to 3 digits | yes (stability over sharpness for real time) |
| `alphaShadow: 'transmit'`, beta 0.45 (D31) | exact cutout loop | Mean agrees (relBias -2.7% against -2.6%) but the transmit shadow is NOISIER: foliage-mask final relMSE 0.162 against 0.118 (+37%), FLIP 0.266 against 0.233, path relMSE 0.191 against 0.156; boil is lower (0.0024 against 0.0034) and final flicker 20% lower. It is a speed entry (shadow cost = the solid walk), so the quality price is real here | keep, but it is a noise-for-speed trade: the equal-time row (QUIET-PASS) decides; do not call it free |
| ReSTIR DI `bias: 'biased'` (+ initial visibility) | `'unbiased'` (D32 default) | lights-mix-lamps: denoised relBias -0.09% against -0.10% (a wash), final FLIP 0.0139 against 0.0131, path FLIP equal; lights-mix: biased denoised -0.87% against +0.13%, final -1.1% against -0.24%, FLIP +19% worse (0.0109 against 0.00918), path relBias -0.65% against +0.19%; relMSE equal within 5% on both | unbiased stays the default (D32): biased gains nothing on relMSE and loses FLIP and bias |
| ReSTIR (unbiased) against NEE | no ReSTIR | lights-mix-lamps: denoised relMSE 1.33x lower, final 1.25x, flicker 27% lower, boil 14% lower, bias -1.7% -> -0.1%; lights-mix: 1.8x denoised, 1.26x final, FLIP -4%, boil equal | good where lights >= ~8 (as P4.2g) |

Fine print: the seed has almost no effect on these runs (the chain's noise is the blue-noise texture and the frame index), so the "2 seeds" are a check of repeatability, not of noise. Sampler caveat from CLAUDE.md applies to the ReSTIR rows: ReSTIR binds the same blue-noise texture since P4.2e, so on / off no longer also changes the sampler.
