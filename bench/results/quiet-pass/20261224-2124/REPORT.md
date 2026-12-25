# Mac quiet pass, 2026-12-24 21:24 to 2026-12-25 (M5 Pro)

MacBook with Apple M5 Pro, 18 cores, AC power, Chrome 159.0.8154.113, `main` at 17d696c (bvh 0.1.5, denoiser 2.3.0, upscaler 0.6.2). No thermal
warning at any point (`pmset -g therm`; a coarse signal). Load1 1.3-5.1 during the steps quoted here, on 18 cores. The maintainer's desktop apps stayed open.
Covers class A of [QUIET-PASS.md](../../../../docs/internal/QUIET-PASS.md) for the Mac and most Mac rows of B and C. **No default and no DECISIONS row was
changed.** Ratios are medians of interleaved pairs unless noted; below 1 means faster than the arm it is compared with.

## Summary

- **We are the fastest web path tracer measured here.** The auto scheduler takes 3.13 ms per sample on Cornell and 27.7 ms on Sponza: 2.0x and 2.2x less than
  mutracer, 3.3x and 3.2x less than three-gpu-pathtracer's wavefront. It is also first to equal noise on both scenes.
- **The reflections gate (P1.5) is met:** our core is as fast as the bvh wrapper it replaced and is faster than three-mesh-bvh in every scene (0.51-0.94x the time).
- **The provisional defaults hold:** D42 (BVH4), D45 (auto fog majorant), D44 (transmittance roulette), D38 (fog estimators), R3 (depth cap).
  Two are worth a second look: **CWBVH8 beats the BVH4 default on this Mac** by 10-24% per sample, and **D32's packed scene copy costs 1-5%** on the megakernel.
- **The neural-cache chain does not fit 60 fps at 960x540** (21.9 ms per frame against 16.7), but is 28% faster than the plain chain and fits at 640x360 (11.4 ms).
- **Timing on this Mac needs two locks.** Another project's GPU jobs overlapped our first runs without the runner noticing and moved results by up to 2x.

## How far to trust these numbers

The first pass (batches 1-5) was disturbed. Jobs from the `gi` project take their own locks (`$TMPDIR/ddgi-gpu-bench.lock`, `ddgi-cpu-heavy.lock`), not our
`/tmp/rt-gpu.lock`, so headless Chromes of both projects ran together at load 1-2. The runner's `loaded` flag looks at load and foreign GPU processes only
before a run, so those rows still read `valid`. Midway through, this session wrongly assumed that the two projects shared one lock.

Batches 6-12 hold both locks (ours first, then gi's), and a watcher saw no foreign headless Chrome in any step. Repeats that had swung up to 2x now agree to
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

No regression: within 6% of the wrapper everywhere, and faster than three-mesh-bvh everywhere. The page has no flicker row; that part of P1.5b was not measured.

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
| **D46 roulette in `preview`** (P2.13) | time to equal noise with `rrStartDepth` 3, megakernel at reference depth. Cornell: 1e-2 .98 to .26 s, 1e-3 1.2 to .59 s. Sponza 1e-2: 42.9 to 50.3 s (extrapolated) | holds on Cornell; **loses 17% on Sponza** (.85x per sample, 1.4x the noise). `preview` itself (`maxDepth` 4) was not timed |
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

## Checked along the way

- **Possible fog bias: ruled out.** Brick majorant on the 128^3 thick cloud read z 3.7 with 8 seeds. With 48 seeds and control pairs, z is 0.08 and 0.85 and the means agree to 4e-5.
- **One outlier with both locks held:** unbiased GI on Sponza read 39.9 ms per frame in one run and 28.5-29.4 in five others. No other headless job was running, but a normal Chrome tab was busy at 100% of a core. Repeats are still needed.
- **Stale reference:** the local `vol-cornell-fog` Mitsuba PFM predates the lamp fix V755 (its sidecar does not), so we read +52% against it. Against pbrt we are at +0.75%.
  Re-render it with `--force` before comparing.

## Not run

- R2 / R2b cutout policies, P3.2-P3.10 refill and sort settings, the N7a Mac cut, V6.4b, #70 NanoVDB `nodeMax`, tgpt-megakernel at 1024 spp on Sponza, and the class C rows not listed above. None decides a default.
- P5.5's `historyCap` and `minDistance` sweep: the page has no argument for either. The training-step comparisons of N11.1 on the RTX 3060 (now in the Windows list).
- Dynamic resolution and the caps while the camera moves (#40): a person has to judge them in a live window.
- `pt-mk-lod-corr` (R1.v) is not a registered renderer, and compensated sampling needs an environment map, which Sponza does not have.

## Decisions for the maintainer

1. **CWBVH8 as the default on Apple?** Suggestion: yes, chosen per platform, once it has been checked on Bistro-sized scenes. For: 10-24% faster per sample here, 21% on shadow rays.
   Against: two formats to support, and on the 3060 it is only level with binary. The setting exists.
2. **Packed scene copy.** Suggestion: keep `packed`. For: one storage buffer less, which Apple's limit of 10 needs for hooks and GI. Against: 1-5% on the megakernel, which `split` gives back.
3. **Roulette in `preview`.** Suggestion: keep it, and time `preview` itself on an open scene before calling it final.
4. **`compensated` environment sampling.** Suggestion: run it on more maps; 28% less time to equal noise on one scene is promising but not enough to flip.
5. **Apple's layouts for the network kernels.** Suggestion: `blocked` with one subgroup for f16 inference, `row` for training, as a per-platform choice.

## Next steps

1. Make the runner take both locks, or refuse a timed run while a foreign headless Chrome is alive, checked during the run and not only before it.
2. A person looks at the moving-camera settings (#40) and the live media page (#27).
3. Re-render the Mitsuba fog references that predate V755.
4. Put `emisT=off,on` and an `spp` list into the page's `timing` scenario, which silently used only the first.

## Files

`baseline.md` has the raw competitor tables. The per-step logs, load samples and images stay on the Mac that ran them (git-ignored).
