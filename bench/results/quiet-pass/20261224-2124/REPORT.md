# Mac quiet pass, 2026-12-24 21:24 to 2026-12-25 (M5 Pro)

MacBook with Apple M5 Pro, 18 cores, AC power, Chrome 159.0.8154.113, `main` at 17d696c (bvh 0.1.5, denoiser 2.3.0, upscaler 0.6.2). No thermal
warning at any point (`pmset -g therm`; a coarse signal). Load1 1.3-5.1 during the steps quoted here, on 18 cores. The maintainer's desktop apps stayed open.
Covers class A of [QUIET-PASS.md](../../../../docs/internal/QUIET-PASS.md) for the Mac and the Mac rows of B and C, except those under [Not run](#not-run). **No default and no DECISIONS row was
changed.** Ratios are medians of interleaved pairs unless noted; below 1 means faster than the arm it is compared with.

## Summary

- **We are the fastest web path tracer measured here.** The auto scheduler takes 3.13 ms per sample on Cornell and 27.7 ms on Sponza: 2.0x and 2.2x less than
  mutracer, 3.3x and 3.2x less than three-gpu-pathtracer's wavefront. It is also first to equal noise on both scenes.
- **The reflections gate (P1.5) is met:** our core is as fast as the bvh wrapper it replaced and is faster than three-mesh-bvh in every scene (0.51-0.94x the time).
- **The provisional defaults hold:** D42 (BVH4), D45 (auto fog majorant), D44 (transmittance roulette), D38 (fog estimators), R3 (depth cap).
  Two are worth a second look: **CWBVH8 beats the BVH4 default on this Mac** by 10-24% per sample, and **D32's packed scene copy costs 1-5%** on the megakernel.
- **The neural-cache chain does not fit 60 fps at 960x540** (21.9 ms per frame against 16.7), but is 28% faster than the plain chain and fits at 640x360 (11.4 ms).
- **One default looks wrong: roulette in `preview` (D46)** costs 0-46% more time to equal noise at that mode's own depth, on six scenes.
- **The other settings can stay** (wavefront scheduling, exact cutouts, moving-camera caps, probes in reflections). For ReSTIR, 16 candidates and a history cap of 8 look slightly better than today's 8 and 20.
- **Fog in the real-time chain:** the new accumulator removes most of the bias and is cheaper, but leaves visible blotches, so it is not ready to be the default.
- **The denoiser's new firefly limit of 64 holds on the Mac** (D11), and Mac and Windows agree on the fog bias to 0.05 points.
- **Timing on this Mac needs two locks.** Another project's GPU jobs overlapped our first runs without the runner noticing and moved results by up to 2x.

## How far to trust these numbers

The first pass (batches 1-5) was disturbed. Jobs from the `gi` project take their own locks (`$TMPDIR/ddgi-gpu-bench.lock`, `ddgi-cpu-heavy.lock`), not our
`/tmp/rt-gpu.lock`, so headless Chromes of both projects ran together at load 1-2. The runner's `loaded` flag looks at load and foreign GPU processes only
before a run, so those rows still read `valid`. Midway through, this session wrongly assumed that the two projects shared one lock.

Batches 6-21 hold both locks (ours first, then gi's), and a watcher saw no foreign headless Chrome in any step. Repeats that had swung up to 2x now agree to
about 1-2%. Tables marked † come from the earlier batches: they had a tight spread there and were not repeated.

## A. Class A

### A1. Against the other web path tracers (P0.25, P2.15)

`pt_rr=3` for ours, so roulette matches. Cornell 1024 spp, 3 rounds †; Sponza (`sponza-white`, 1280x720) 256 spp, 5 rounds. Time to relMSE is against the Mitsuba 4096 spp reference.

| renderer | Cornell ms/spp | to 1e-2 | to 1e-3 | Sponza ms/spp | to 1e-2 (extrapolated) |
|---|---|---|---|---|---|
| **pt-auto** (our entry point) | **3.13** | **70 ms** | **474 ms** | **27.7** | **30.2 s** |
| pt-megakernel | 3.74 | 79 ms | 564 ms | 38.5 | 42.8 s |
| mutracer | 6.22 | 115 ms | 867 ms | 60.3 | 49.0 s |
| three-gpu-pathtracer, wavefront | 10.3 | 199 ms | 1.6 s | 89.8 | 45.1 s |
| three-gpu-pathtracer, megakernel | 58.4 | 1.0 s | 8.3 s | 343 † | 2.5 min † |

Sponza to equal noise is a much smaller lead than per sample (1.5-1.6x): the others have less noise per sample there (relMSE at 256 spp: tgpt 1.99e-2, mutracer 3.27e-2,
ours 4.61e-2). 1e-3 cannot be measured on Sponza. Raw tables: [baseline.md](baseline.md).

### A2. Reflections trace pass (P1.5)

ms per pass, default mode / all rays, reflections 36e206a (the last commit with both providers), run with a scratch copy of the harness that asks for the split scene packing.

| scene | three-mesh-bvh | bvh wrapper | @pmndrs/raytracer |
|---|---|---|---|
| offscreen † | .324 / .490 | .291 / .455 | .296 / .462 |
| mirror wall † | .166 / .482 | .112 / .441 | .106 / .457 |
| contact † | .505 / .743 | .384 / .626 | .384 / .626 |
| moving † | .760 / 1.221 | .478 / .899 | .482 / .908 |
| box room † | .272 / .441 | .222 / .374 | .224 / .377 |
| Sponza | 1.481 / 1.769 | .758-.778 / .929-.956 | .761 / .933 |

No regression: within 6% of the wrapper everywhere, and faster than three-mesh-bvh everywhere. Flicker is in D5.

### A3. The real-time neural-cache chain (N11, N11.4, N11.7, N11.13, N6e)

`sponza-white`, 960x540 to 1080p, windowed Chrome, 3 runs, ms.

| | tiled kernels | subgroup matrices |
|---|---|---|
| one plain sample | 25.8 | 25.9 |
| cache frame, 4 training steps | 19.0 | 17.5 |
| pack + denoise + upscale | 1.8 + 1.8 + 0.9 | same |
| **plain chain** | 30.3 | 30.4 |
| **neural-cache chain** | **23.5** | **22.0** |

- A cache frame costs less than one plain sample, so N = 1 is right for the Mac. Final relMSE at frame 4: 0.036 against 0.052 for plain, bias -3.1% against -5.5% †.
- **640x360:** 11.4 ms with the cache, 14.3 ms without. Both fit 16.7 ms.
- **Training steps** (cache frame / chain ms): 1: 17.4 / 21.9, 2: 17.9 / 22.4, 4: 18.9 / 23.4, 16: 25.2 / 29.7. Going from 2 steps to 1 while moving saves 0.5 ms.
- **Warm-up modes** (chain ms at 25 / 50 / 75% of the window; plain is 30.4): gate 40.4 / 40.4 / 40.3, share 39.7 / 38.9 / 36.9, depth 36.3 / 36.0 / 30.8, local 30.7 / 30.6 / 30.4.
- **Denoisers in this chain** (N11.3; plain / cache chain ms, final relMSE at frame 4): SVGF 30.5 / 22.0, .052 / .036; recurrent 31.5 / 22.9, .055 / .053; OIDN 37.8 / 29.3, .016 / .013.
  The cache with OIDN costs less than the plain chain with SVGF, at a quarter of its error. OIDN's flicker under motion is a separate question (N11.3).
- **Headless against windowed Chrome (N6e):** plain 27.1 / 25.8, cache 19.7 / 19.0, chain 24.3 / 23.5. The old 2-4x gap is gone.

### A4. The cache in the VkNRC configuration (N6) †

Subgroup matrices, headless, warm network. relMSE plain / cache at equal frames.

| film | plain sample | cache frame | frame 1 | frame 4 | frame 16 | frame 64 |
|---|---|---|---|---|---|---|
| 1280x720 | 78.7 ms | 43.6 ms | 5.83 / 2.72 | 1.38 / 0.605 | 0.305 / 0.119 | 0.0703 / 0.0268 |
| 640x360 | 21.2 ms | 11.3 ms | | | | 0.0716 / 0.0286 |

Half the error in about half the time once warm. From a cold start it is still behind at frame 64 (0.0782 against 0.0703).

### A5. Second Sponza reference seed (P0.27)

Rendered after the timed steps: Mitsuba 18 min, pbrt 37 min at 4096 spp.

| reference | noise of one 4096 spp image (relMSE) | mean of two seeds |
|---|---|---|
| Mitsuba | 1.93e-3 | 9.7e-4 |
| pbrt | 2.08e-3 | 1.0e-3 |

The two noises add up to 4.01e-3 of the 4.09e-3 pbrt-against-Mitsuba difference: **98% of it is noise, and the renderers agree on Sponza to within about 1e-4.** The old
estimate (half the pair difference each) was right to 6%, so A1 does not move. 1e-2 is measurable on Sponza; 1e-3 would need about 4 seeds (a target must be at least twice the reference noise).

## B. Defaults decided earlier: do they hold?

| item | result | verdict |
|---|---|---|
| **D42 BVH4** (rays, Sponza, 3 rounds) | time against binary, primary / bounce / shadow / AO: bvh4 .83 / .99 / .85 / .73; cwbvh8 .86 / .90 / .67 / .64; f32 .93 / .96 / .93 / .93 | holds; no ray class is under D42's 0.95x revert line |
| **D42** (megakernel, 5 rounds) | Cornell bvh4 .954, cwbvh8 .727; Sponza bvh4 .832, cwbvh8 .747 | **cwbvh8 is 24% (Cornell) and 10% (Sponza) faster than the default on the Mac**; see Decisions |
| **D32 packed scene copy** (P3.11) | packed / split, megakernel: Cornell 1.028, tex-mask 1.053, MetalRough 1.017, Sponza 1.010; wavefront 1.00-1.04 | over the row's 1.02 reopen line on two scenes; see Decisions |
| **D32 albedo correction** (P2.32b) | `texture` against uncorrected `internal`: MetalRough about 1.00, Attenuation 1.02, Sheen 1.04; `lut` 1.02-1.19 | holds; `lut` is never worth it. Uncorrected is 3.7-12.6% too bright, corrected +0.5% / -4.2% |
| **D45 auto majorant** (M13) | time against global. Thin cloud, 32^3 to 256^3: auto .971 / .965 / .984 / .975 (always brick: 1.19-1.47). Thick (x16): .571 / .468 / .400 / .333. Assets: cloud256 .488, smoke .812 | **holds: never slower than global**; the count rule loses up to 1.35 |
| **D44 transmittance roulette** (M14) | time .628 cloud256, .961 smoke, .962 grid-cloud; variance x1.01 / 1.01 / 1.00; no bias (z under 1.6) | holds; equal-time variance .63-.97 |
| **D38 forced + equiangular** | equal-time variance against plain: thin-fog-sun .0007, lamp-fog .49, cornell-fog .99, smoke 1.03, milk 1.14; time 1.05-1.16 | holds; it costs 3-14% where fog is thick, and wins by a lot where it is thin |
| **D38 scatter cap** | cap 1024 takes 2.82x the time of 256 on a white tau-200 sphere; 256 is darker, as designed | holds |
| **D46 roulette in `preview`** (P2.13) | time to equal noise with `rrStartDepth` 3, megakernel at reference depth. Cornell: 1e-2 .98 to .26 s, 1e-3 1.2 to .59 s. Sponza 1e-2: 42.9 to 50.3 s (extrapolated) | holds on Cornell; **loses 17% on Sponza** (.85x per sample, 1.4x the noise). At `preview`'s own depth it never wins: see D9 |
| **R3 depth cap** (real time, 4 vertices) | chain frame, cap / rr1 / rr2: Cornell 5.10 / 4.60 / 4.68, Sponza 31.5 / 20.3 / 20.9 ms. At 2 spp: 8.63 / 7.65 / 7.69 and 58.5 / 36.4 / 38.2 | roulette is 35% cheaper on Sponza, but its denoised error is 1.05-2.7x (REALTIME-QUALITY-58), so the cap stays |
| **P3.1 scheduler** † | wavefront / megakernel: Cornell .55, Sponza .80, quad-light 1.14-1.27, env-sphere 1.38-1.47; `auto` .47 / .80 / about 1 / .48-.50 | `ptwfAutoPolicy` holds: best or tied on all four |
| **P5.v12 media scheduler** | wavefront / megakernel: cornell-fog .566, smoke .811, milk 1.204 | holds for homogeneous fog; smoke would gain too |
| **P2.12 environment sampling** | env-sphere, equal-noise time against `importance`: uniform 4.2, none 2.9, **compensated .72**. Sponza (constant sky): uniform 1.00, none .91 | holds; `compensated` is worth a wider check |
| **P2.8a sampler** | aliases take .96x the time, but equal-noise time is 1.12 (2D) and 1.71 (hierarchical) | the CDF stays |
| **P2.3 VNDF** | cap / standard .994 (.984-1.005), same noise | no difference; `standard` stays |
| **R1 / D37 material LOD** | time lod-cornell .88-.91, Sheen .95-.96, ClearCoat .97-.98, MetalRough 1.00; equal-noise time ClearCoat 1.70, MetalRough 1.24, Sheen .97 | cheap frames, not a win at equal noise |
| **P4.2c ReSTIR primary hit** † | 720p Sponza frame: with `sharedHit` 50.9 ms, without 53.1 (.96) | holds |
| **V4.4 / D40 forced on grid media** | point-light fog: equal-time variance .146 (forced), .191 (equiangular). Spot-light fog: control pairs differ as much as the arms | holds for point lights, no verdict for spots |
| **N7b hash grid against network** (`sponza-glossy`, 720p) | cache frame 19.0 against 27.5 ms (.69); warm relMSE at frame 1 1.82 against 1.74, bias -0.1% against +1.1-2.4% | the grid is 31% cheaper for 5% more noise |

## C. What the opt-in features cost

| item | cost on the M5 Pro |
|---|---|
| Non-finite / clamp policy (P2.16, N11.13c) | free: all arms within 3% on Cornell, 1% on Sponza and glossy Sponza. The indirect clamp biases Sponza by -0.3% |
| Spectral mode (P5.s8) | x1.24 Cornell †, x1.08 Sponza †, x1.10 MetalRoughSpheres |
| Fog in the scene (P5.v10) | Cornell with fog 7.04 ms/spp, the same boundary with empty fog 5.41 |
| Real-time chain (P5.5), Sponza 960x540 | plain 18.1 ms, + ReSTIR DI 19.2, + GI biased 23.8, + GI unbiased 29.0. Cornell 3.5 / 4.1 / 4.6 / 5.4 |
| ReSTIR GI, quality † | final relMSE on Cornell at frame 16: DI .00134, GI .00158, GI unbiased .00129. After the chain GI buys nothing visible there |
| ReSTIR GI spatial samples k = 1 / 2 / 4 (P5.5), chain frame, 3 rounds | biased: Sponza 23.5 / 26.1 / 31.0 ms, Cornell 4.6 / 4.9 / 5.5. Unbiased: Sponza 28.7 / 40.1 / 75.4, Cornell 5.3 / 6.5 / 10.4. Final relMSE at frame 16 moves by 1-5% (Sponza biased .0618 / .0613 / .0612, unbiased .0624 / .0611 / .0595), and k = 4 darkens biased Sponza from -10.5% to -13.3%. **k = 1 stays.** Biased against unbiased at k = 1 on Sponza: equal relMSE, bias -10.5% against -7.0%, FLIP .193 against .178, for 5 ms |
| Texture filter (#52, P1.4c8) † | cone x1.017, + curvature 1.013, anisotropic taps 1.050, hardware `grad` 1.038 |
| History confidence (R7, #58) | +0.03 ms (local), +0.06 ms (global) per frame |
| Emission history (P4.5c, #58) | +0.07 ms per frame on `sponza-lamps-visible` (post 2.17 to 2.25 of a 20.0 ms frame) |
| Rest-plane accumulator (V890, #27) | **saves** time: post .21 to .13 ms, frame .85 to .72 ms |
| Hot-tile splitting (V2.5f, #22) | time at equal p99 error against uniform, none / slices / lanes: sphere 128^2 .60 / .38 / .42; cloud 128^2 1.20 / .56 / .57; cloud 256^2 .99 / .76 / .80. **Splitting beats uniform in all three** (the uniform time is computed from its measured noise and ms per sample) |

### Network kernels on Apple (N2r-e, #62)

Medians of 5 ABBA pairs, 32 records per workgroup unless noted.

| kernel | f16 | f32 |
|---|---|---|
| inference, 1 subgroup, `row` / `blocked`, ms per batch | 7.8 / **6.9** | 15.0 / 18.2 |
| inference, 4 subgroups, `row` / `blocked` | 10.6 / 8.9 | 10.4 / **9.8** |
| inference, tiled / subgroup matrices (page defaults) | 11.3 / 8.1 | not run |
| training step, tiled / matrices `row` / matrices `blocked`, ms | .595 / **.578** / 1.01 | .899 / **.675** / 1.32 |
| gradient stage, tiled / matrices (needs `blocked`) | not possible: Apple has no f16 to f32 configuration | .249 / .227 |
| ReLU mask, global / bits, training step | 1.016 / 1.026 | not run |

On Apple: `blocked` with one subgroup for f16 inference (12% faster), `row` for training. `blocked` nearly doubles a training step, the opposite of NVIDIA.
Matrix gradients save 0.02 ms but force the `blocked` layout, so they lose overall. The bit mask gains nothing.

## D. The remaining Mac rows (batches 13-21)

Both locks held, no foreign headless Chrome in any step, spread mostly under 1% (Cornell in the scheduler table: up to 13%). None of these decides a default by itself.

### D1. Wavefront scheduling (P3.2, P3.3, P3.4, P3.8, P3.9, P3.10)

ms per sample against the megakernel; images agree to 1.4e-5.

| scene | plain wavefront | `auto` | refill | batch | ordered | refill, 4 layers | primary queue |
|---|---|---|---|---|---|---|---|
| Cornell | .547 | .522 | **.498** | .603 | .615 | .621 | .666 |
| Sponza | **.797** | **.797** | 1.033 | .817 | .931 | .865 | .941 |

- `auto` is best or tied on Sponza, env-sphere (.454), foliage (.686) and quad-light (1.00), and within the spread of the best on Cornell. **`ptwfAutoPolicy` stays as it is.**
- Subgroup appends change time by 0-3%; the material and octant sorts cost 2-14%. **All stay off.**
- Time per stage on Cornell, ms per sample: intersect 2.41, shade 2.90, shadow 1.72, camera and args 0.16. Shading is the largest part there, intersection on env-sphere (.84 of 2.0).

### D2. Cutouts (R2, R2b, P3.7)

Time per sample against the exact policy, then the error at the same sample count (relMSE; exact is 0.8-1.0e-4 on the foliage scenes) against our own 16384 spp render with another seed.

| `alphaShadow` | time, megakernel foliage / dense / grid12 / grid16 | brightness | relMSE on the foliage scenes | verdict |
|---|---|---|---|---|
| `shadow` (solid cards) | .84 / .77 / .86 / .86 | -9 to -13% | 4-6e-2 | biased |
| `transmit` (the `preview` / `realtime` preset) | .93 / .84 / .93 / .93 | +1.3 to +4.9% | 1.1-1.8e-1 | right on average, wrong per pixel |
| `coverage` | .82 / .76 / .83 / .84 | +1.3 to +4.9% | 1.1-1.8e-1 | same image as `transmit`, 9-12% faster on the megakernel |
| `stochastic` | .94 / .94 / .95 / .96 | -0.1 to -0.4% | 6-9e-2 | wrong per pixel |
| `firstk` | 1.03 / .98 / 1.07 / 1.07 | -1.7 to -2.6% | 0.8-1.2e-2 | no time saved |
| `roulette` | 1.05 / 1.00 / 1.11 / 1.11 | unbiased | 5-6e-4 | **5-8x the time to equal noise** |
| `classified` | 1.07 / 1.03 / 1.18 / **.58** | unbiased | same as exact | **42% faster when the cards line up with the texture (grid16), otherwise 3-18% slower** |

- **`exact` stays the default.** `classified` is worth switching on for grid-aligned cards; no other unbiased mode pays.
- `coverage` would do the presets' job for less time on the megakernel (.82 against .93 on foliage). On the wavefront the two are level (.90 / .92).
- The older ray-class policies (R2) take .70-.98x the time on foliage; on `tex-mask` the `opaque` ones are 3-8% too dark. They stay opt-in.

### D3. ReSTIR settings for the real-time chain (P4.2d, P4.2g, #58)

Final image at frame 16 after denoising and upscaling, mean of 4 hashed seeds; times from the timed runs. `cN` = candidates, `kN` = spatial samples, unbiased unless noted.

| scene | | no ReSTIR | c4 k2 | c8 k1 | **c8 k2 (default sizes)** | **c16 k2** | c8 k4 | c8 k2 biased |
|---|---|---|---|---|---|---|---|---|
| many-lights-64 | relMSE | .0067 | .0041 | .0037 | .0034 | **.0032** | .0033 | .0035 |
| | bias | -2.7% | -1.2% | -0.7% | -0.6% | -0.6% | -0.5% | -1.9% |
| many-lights-256 | relMSE | .0216 | .0201 | .0198 | .0193 | **.0184** | .0188 | .0184 |
| | bias | -2.4% | -0.6% | -0.9% | -0.7% | -0.7% | -0.5% | -1.9% |
| lights-mix-lamps | relMSE | .0036 | .0030 | .0030 | .0029 | .0029 | .0029 | .0029 |
| | bias | -2.2% | -1.2% | -0.8% | -0.8% | -0.5% | -0.7% | -0.8% |
| sponza-lamps | relMSE | .132 | .135 ± .021 | .113 | .113 ± .007 | .109 ± .004 | .102 | .103 |
| | bias | -12.6% | -10.7% | -10.6% | -10.3% | **-9.8%** | -10.0% | -13.4% |

- **ReSTIR halves the error with 64 lights** and takes 11-20% off elsewhere, for 0.15-0.2 ms on the small scenes and 2.1 ms on Sponza.
- **16 candidates are the best value:** the lowest FLIP on every scene (.0495 against .0527, .0392 / .0416, .0125 / .0135, .2323 / .2337) for 0.01-0.15 ms.
- **The unbiased form is the better one:** `biased` has the same relMSE, is darker by 1.2-3.1 points on three of four scenes, and saves no time (frame 1.19 / 0.83 / 1.08 / 22.05 ms against 1.14 / 0.85 / 1.07 / 20.63).
- 4 spatial samples gain about as much as 16 candidates, for more time.

**History cap** (`historyCap`, mean of 3 seeds, 8 candidates, 2 spatial samples, unbiased). Still = frame 64, moving = mean of three poses on a camera path.

| scene | still FLIP, cap 8 / 20 / 40 | moving FLIP | still relMSE | moving relMSE |
|---|---|---|---|---|
| many-lights-64 | **.0387** / .0411 / .0442 | **.0508** / .0531 / .0549 | .0026 / .0028 / .0030 | .0044 / .0046 / .0047 |
| many-lights-256 | **.0327** / .0348 / .0379 | **.0427** / .0443 / .0464 | .0171 / .0172 / .0176 | .0244 / .0246 / .0247 |
| lights-mix-lamps | **.0092** / .0107 / .0128 | **.0151** / .0152 / .0168 | .0025 / .0025 / .0026 | .0054 / .0054 / .0058 |
| sponza-lamps | .1591 / .1598 / .1610 | .2031 / .2037 / .2043 | .0964 / .0790 / **.0737** | **.198** / .264 / .318 |

**A cap of 8 is better than the default 20** on every scene by FLIP. Flicker does not depend on the cap. Sponza's relMSE is too noisy to rank the caps: the quarter less error in motion above did
not repeat with four other seeds (.162 against .163, next table), and the still-camera loss is within the seed spread there.

**Both changes together** (mean of 4 hashed seeds, same cameras; candidates / cap):

| scene | still FLIP, 8/20 (now) / 8/8 / **16/8** | moving FLIP | still relMSE | moving relMSE |
|---|---|---|---|---|
| many-lights-64 | .0415 / .0385 / **.0381** | .0522 / .0506 / **.0494** | .0028 / .0026 / .0026 | .0045 / .0044 / .0042 |
| many-lights-256 | .0343 / .0323 / **.0317** | .0440 / .0423 / **.0414** | .0178 / .0173 / .0171 | .0246 / .0243 / .0242 |
| lights-mix-lamps | .0113 / .0094 / **.0094** | .0165 / .0151 / **.0149** | .0025 / .0026 / .0025 | .0055 / .0054 / .0056 |
| sponza-lamps | .1582 / .1575 / **.1571** | .2040 / .2035 / **.2030** | .0971 / .1049 / .0961 | .1633 / .1621 / .1576 |

16 candidates with a cap of 8 has a lower FLIP than today's 8 / 20 for every scene and every seed; the means are 1-17% lower still and 0.5-10% moving. relMSE is equal or slightly lower on average. Most of the gain comes from the cap.

### D4. Other opt-in features

| item | result |
|---|---|
| **Textured emitters in NEE** (P1.4c6), `tex-emitter` | uniform 1.43x, luminance 1.49x the time per sample; relMSE 5.3e-4 / 1.8e-4 / 1.2e-4, so **time to equal noise .49 and .32**. A candidate default, but this is one scene |
| V-buffer primaries (P3.6) | Cornell 1.01, tex-mask 1.00, Sponza .964 (megakernel) and .952 (wavefront); .92 at depth 2 |
| Corrected reduced material (R1.v), `lod-corr` against `lod` | megakernel +5-10% Sheen, +24-27% ClearCoat, +13-19% MetalRough; wavefront about 0%. **D37 expected "within noise": true on the wavefront only** |
| Chunked scene copy (P1.4e) | megakernel Cornell .963, Sponza **1.064**; wavefront 1.00. Over the row's 1.03 line on the megakernel |
| Walk trip guard (P1.13a) | megakernel +1.4 to +2%, wavefront up to +0.4% |
| Packed walk (P1.14) | within 0.6% |
| Second grid (P5.v11) | about 2% |
| Interval batches (P5.rc6) | 98-99% of the plain clamped rate. `morton` order gains nothing on cascades 0-2, and 14-16% on cascade 3 |
| Grid storage (#70), time against the dense brick grid: cloud256 / bunny / smoke / WDAS | atlas .66 / .84 / 1.02 / .64; r16 atlas **.64 / .77 / 1.01 / .61**; NanoVDB pool 1.5 / 2.4 / 2.7 / 2.2. `nodeMax` is 1.9-2.9x slower than the pool's own brick majorant. **The r16 atlas is the fastest storage on the Mac; `nodeMax` never pays** |
| Hash grid, path continued on a miss (N7a) | cut frame 1.8 to 2.3 ms; first frame bias -31.5% to +0.5%, relMSE 5.4 to 14.7. Stays off |
| Spread termination (N12.4) | +0.2 ms; relMSE +6% at frame 1, -2% (hash) and -8% (network) at frame 256 |
| Hash encoding (N4) | training step .65 against .50 ms; relMSE after 1024 steps .149-.164 against .152 |
| tgpt event-loop yield (P0.28) | same 86.9 ms per sample; longest block 4690 to 55 ms |

### D5. Reflections flicker (P1.5b, #59)

Reflections b190d5f, camera orbit, standard deviation over time; two repeats agree.

| region | probes (default) | `rtShade` |
|---|---|---|
| reflection of the plate | .125 | .270 |
| under the plate | .21 | .35 |
| car paint | .742 | .938 (pixels drifting by more than 8 levels: .18% to 15.6%) |
| CarConcept reflection | .342 | .374 |
| Sponza | .514 | .532 |

`rtShade` flickers more wherever the two differ. **Suggestion: keep probes as the default.** The third option, `combined`, is in the unmerged [reflections#3](https://github.com/pmndrs/reflections/pull/3) and this bench has no switch for it.

### D6. Settings while the camera moves (#40)

960x540 to 1080p, final image, camera path of the hero page.

- **Firefly clamp 3 while moving: keep it off.** It darkens (plain -6.7 to -7.8%, cache -5.8 to -6.9%), FLIP gets slightly worse (.0804 to .0842) and relMSE does not improve.
- **Upscaler history cap 8: keep it.** FLIP at a moving frame: 4 .1087, 8 .1089, 24 .1095 (plain); 24 is also worse with the cache.
- **Training steps while moving, 1 or 2:** equal within noise (FLIP .1095 / .1084); 1 saves 0.5 ms.
- **In a live Chrome window** the frame takes 20.4-22.2 ms (39-42 fps), moving or still, for every one of these settings. (The last two of eight runs drifted to 25 ms, a repeat of the default included.)
- **Dynamic resolution works.** With a 16.7 ms target the film settles at 840x472 and 16.3-16.4 ms, moving or still, with no size change while measured.
- **The one-time switch for slow GPUs works.** With an extra 60 ms per frame it went from 960x540 to 640x360 once, after 8.5 s, and stayed there.
- Trailing against grain was judged by numbers (FLIP and relMSE on moving frames), not by a person.

### D7. Fog in the real-time chain (#27)

Bias of the finished image, `rest-temporal` against the current split chain, 3 hashed seeds, still camera at frames 1 / 4 / 16 / 64:

| scene | `rest-temporal` | current |
|---|---|---|
| cloud | +.2 / -.05 / -.08 / -.02% | -1.7 / -3.6 / -1.9 / -1.6% |
| fog | -.7 / -.25 / +.6 / -.2% | -1.4 / -3.2 / -.4 / -1.1% |
| lamp in fog | -1.3 / -.24 / -.59 / -.15% | -2.1 / -3.0 / -1.5 / -1.0% |

- **Moving camera:** at most .7% off, against up to 2.8%.
- **Noise is mixed:** the first frame is noisier (fog .034 against .028, cloud .0265 / .0173). At frame 64 the cloud is better (.0034 / .0061), fog level and the lamp slightly worse (2.2e-4 / 1.85e-4). Flicker is equal.
- **It is also cheaper** (post .21 to .13 ms).
- **But it looks worse in fog.** Side by side (tonemapped, frames 4 and 64 still, frame 32 moving), `rest-temporal` leaves soft blotches over the walls and the box, still visible at frame 64; the
  current chain is smooth. On the cloud it keeps more of the shape than the current chain, which smears it, but it is blotchy at frame 4. The error averages do not show this.

**Suggestion: do not make it the default.** The low bias is real; the blotches need fixing first (a wider or longer blur on young history is the obvious thing to try).

### D8. Network kernels against ONNX Runtime and WebNN (N5)

16,384 queries per dispatch, windowed Chrome, medians of 3 runs. The page compared our old per-record kernel until now; it uses our default (`tiled`) from this report on.

| | f32 | f16 |
|---|---|---|
| ours, tiled (default), ms per million queries | 22.9 | 12.7 |
| ours, subgroup matrices, 1 subgroup | 38.0 | 14.2 |
| ONNX Runtime Web (WebGPU) | **20.5** | **11.9** |
| WebNN (Core ML) | 27.8 | 21.3 |
| training step, ours / WebNN, ms | **.79** / 1.06 | **.52** / 1.07 |

ONNX Runtime is about 10% (f32) and 6% (f16) faster than our kernel, but it runs on its own GPU device, so our buffers cannot be handed to it. Our training step is 25% (f32) and 52% (f16) faster than WebNN's.
The matrix kernels do not pay at this small batch; the kernel table above uses a larger one.

### D9. Roulette in `preview` at its own depth (P2.13, D46)

`mode: 'preview'`, `maxDepth` 4, megakernel, 5 rounds; error against our own preview render without roulette.

| scene | time per sample, roulette / none | time to equal noise |
|---|---|---|
| Cornell | .89 | 1.27 |
| Sponza | .73 | 1.46 |
| env-sphere | .91 | 1.20 |
| MetalRoughSpheres | .93 | 1.16 |
| foliage | .87 | 1.02 |
| quad-light | 1.00 | 1.00 |

**Roulette never wins at preview's depth:** 3-27% cheaper samples, but 0-46% more time to the same noise. The gain in table B was measured at reference depth (32 bounces). This argues for reopening D46.

### D10. God rays example (V6.4b)

Seconds from start to the denoised image (32 samples, warm runs): 960x540 2.0 (Khronos Sponza) and 2.35 (Intel Sponza); 1280x720 3.4-3.6 and 3.8-4.1. The provisional 4.4-5 and 17-25 s came from a loaded machine and 64 samples.

### D11. Firefly clamp of the denoiser: the Mac repeat of V7.10, V7.12 and V7.13 (#27)

Windows suggested raising SVGF's `fireflyClamp` from 16 to 64, and Denoiser 2.3.0 ships that default. The Mac agrees. Finished image at frame 64, still camera,
480x270 -> 960x540, median of 4 hashed seeds (bias / FLIP):

| scene | 16 | 32 | **64 (default)** | off |
|---|---|---|---|---|
| sponza-lamps | -8.4% / .228 | -6.2% / .201 | **-5.6% / .193** | -5.6% / .189 |
| sponza-white | -5.6% / .111 | -5.5% / .110 | **-5.6% / .111** | -5.8% / .111 |
| sponza-lamps-visible, outside the lamps | -3.4% / .139 | -2.8% / .135 | **-2.6% / .134** | -2.4% / .134 |
| cornell | never fires | | | |
| Classroom | -14.3% / .169 | -14.1% / .168 | **-14.0% / .168** | -13.8% / .167 |

FLIP is over the whole image in every row.

- **64 is a good default.** On sponza-lamps it removes a third of the darkening at equal relMSE (.249 / .248) for 3% more flicker while the camera moves. Elsewhere it changes almost nothing.
- **With the neural cache the picture is the same:** sponza-lamps -9.0% (16) to -6.0% (64), FLIP .185 to .164, relMSE .141 / .143, still flicker +13%. Classroom moves by half a point.
- **No flashes appear:** single-frame spikes stay at 0.005-0.006% on sponza-lamps and 0.015% with visible lamps, at 16 and at 64.
- **Off is not worse than 64 here.** On Windows it was darker at the final stage. The Mac run has newer packages (Denoiser 2.3.0, upscaler 0.6.2), so the platforms are not the only difference.
- **The finished image is darker than the denoised one** whatever the clamp: Classroom -4.0% after the denoiser and -14.0% at the end, sponza-white -0.2% and -5.6%. Filed as #213.
  Fed the noise-free reference, the upscaler does not darken (+1.4% Classroom, +0.8% sponza-white, +0.2% sponza-lamps), so the loss comes with the noise that is left after the denoiser.

**Fog bias (V7.10): the two platforms agree.** Light lost by the denoiser on the multiple-scattering plane, 16 hashed seeds, frames 1 / 4 / 16 / 64:

| scene, clamp | Mac | Windows |
|---|---|---|
| fog, off | -1.65 / -5.77 / -1.43 / -1.22% | -1.66 / -5.77 / -1.43 / -1.22% |
| fog, 16, without the second look | -5.95 / -9.03 / -4.42 / -3.62% | -5.95 / -9.03 / -4.42 / -3.62% |
| fog, 16, with it (Denoiser 2.3.0) | -3.44 / -7.16 / -3.27 / -3.11% | not run |
| lamp in fog, off | -2.0 / -31.3 / -12.3 / -12.7% | -2 / -31 / -12.3 / -12.8% |
| lamp in fog, 16, without the second look | -46.9 / -55.8 / -37.3 / -29.1% | -46.9 / -55.8 / -37.3 / -29.1% |

The earlier gap between the machines was the Denoiser version, as V7.10 said. The wide second look (`fireflyClampWide` 8, on by default since) recovers part of the loss; the chain
turns the clamp off for fog anyway, which is still the least biased choice.

## Checked along the way

- **Possible fog bias: ruled out.** Brick majorant on the 128^3 thick cloud read z 3.7 with 8 seeds. With 48 seeds and control pairs, z is 0.08 and 0.85 and the means agree to 4e-5.
- **One outlier with both locks held:** unbiased GI on Sponza read 39.9 ms per frame in one run and 28.5-29.4 in five others. No other headless job was running, but a normal Chrome tab was busy at 100% of a core. Repeats are still needed.
- **Stale reference:** the local `vol-cornell-fog` Mitsuba PFM predates the lamp fix V755 (its sidecar does not), so we read +52% against it. Against pbrt we are at +0.75%.
  Re-render it with `--force` before comparing.

## Not run

- P5.5's `historyCap` and `minDistance` sweep for ReSTIR **GI**: the page has no argument for either.
- `combined` hit shading in reflections (P1.5b): it is in an unmerged pull request and the flicker bench has no switch for it.
- Compensated environment sampling on Sponza: it needs an environment map, which Sponza does not have.
- The training-step comparisons of N11.1 on the RTX 3060 are in the Windows list.

## Decisions for the maintainer

1. **CWBVH8 as the default on Apple?** Suggestion: yes, chosen per platform, once it has been checked on Bistro-sized scenes. For: 10-24% faster per sample here, 21% on shadow rays.
   Against: two formats to support, and on the 3060 it is only level with binary. The setting exists.
2. **Roulette in `preview` (D46).** Suggestion: turn it off. For: it loses 0-46% of time to equal noise on six scenes at preview's depth (D9). Against: single frames get 3-27% cheaper, if frame rate matters more than noise.
3. **ReSTIR in the real-time chain (P4.2d, P4.2g).** Suggestion: `historyCap` 8 instead of 20 and 16 candidates instead of 8; keep 2 spatial samples and unbiased; switch ReSTIR on for scenes with many lights. For: each change gives the lowest FLIP on all four scenes; the cap is free, the candidates cost at most 0.15 ms. Run together they beat today's 8 / 20 for every scene and seed (D3). Against: the gains are small (0.5% on Sponza, up to 17% elsewhere). Tracked in #214.
4. **Packed scene copy.** Suggestion: keep `packed`. For: one storage buffer less, which Apple's limit of 10 needs for hooks and GI. Against: 1-5% on the megakernel, which `split` gives back.
5. **Hit shading in reflections (P1.5b).** Suggestion: keep probes. For: `rtShade` flickers 1.0-2.2x as much. Against: `rtShade` is the more accurate one.
6. **`compensated` environment sampling, and luminance sampling of textured emitters.** Suggestion: run both on more scenes. 28% and 68% less time to equal noise, but on one scene each.
7. **Apple's layouts for the network kernels.** Suggestion: `blocked` with one subgroup for f16 inference, `row` for training, as a per-platform choice.

## Next steps

1. Make the runner take both locks, or refuse a timed run while a foreign headless Chrome is alive, checked during the run and not only before it.
2. Remove the blotches of `rest-temporal` in fog (#212), then look again side by side.
3. Re-render the Mitsuba fog references that predate V755.
4. Try `coverage` in place of `transmit` in the presets on the megakernel: same image, 9-12% faster on the foliage scenes (D2).
5. Put `emisT=off,on` and an `spp` list into the page's `timing` scenario, which silently used only the first.
6. Find where the real-time chain loses light after the denoiser (#213).
7. Windows: the 3060 rows of QUIET-PASS (P4.5b, #211, and the training steps).
8. Development that was tracked in #58: ReSTIR GI (#209); partial light changes, moving objects and lamp edges (#210).

## Files

`baseline.md` has the raw competitor tables. The per-step logs, load samples and images stay on the Mac that ran them (git-ignored).
