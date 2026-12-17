# #27: SVGF `fireflyClamp` 16 / 32 / 64 on Classroom and with the NRC arm, plus moving-path flashes (2026-12-18)

Follow-up of `surface-clamp-ab-1217.md` (V7.12). That report suggested moving the Denoiser's surface `diffuse.fireflyClamp` default from 16 to 64, or to 32,
and asked for three checks first: the Classroom showcase scene, the NRC cache arm through the chain, and a count of flashes on the moving path.

**Answer: 64 is safe on Classroom and with the NRC arm. Nothing gets worse beyond the flicker cost already known from V7.12, and single-frame flashes
at the final stage do not increase.**
- **Classroom:** the clamp barely fires. Moving from 16 to 64 adds +0.5 points of final bias (the scene reads -16% at every k, from the chain itself) and
  lowers FLIP by 0.003. relMSE rises 1.2% and flicker 2.4%, and flashes do not change. With the NRC arm the pattern is the same: bias +0.9 points, FLIP -0.006.
- **sponza-lamps with the NRC arm at full path length:** 64 repeats the V7.12 win. Final f64 bias goes from -11.7% to -6.6%, FLIP from 0.210 to 0.165,
  and relMSE stays equal (0.140 vs 0.139). The cost is +18% still flicker and +23% reprojected brightness rises on the moving path.
- **Flashes:** single-frame spikes at the final stage stay at about 0.001% of pixels for every arm, scene and kernel. The upscaler already removes them.
  The `up` counter (a reprojected rise above 2x) does move with k on sponza-lamps (+22% at 64). It tracks the still-camera flicker, not isolated flashes.

No Denoiser default was changed.

## Method

- Denoiser: `den-f16-int` build of pmndrs/denoiser#91 (b68e33c, includes 95cef08's defaults), linked as `bench/node_modules/denoiser` for the runs, then
  restored to `.claude/worktrees/Denoiser/packages/denoiser`.
- Machine: RTX 3060 Laptop, Chrome 159.0.8154.107 headless, D3D12, runner `--gpu nvidia --no-lock --load-wait 0`. These are quality numbers only.
  - GPU at 52-97 °C, and the SM clock was stuck at 307 MHz (thermal reason 0x20) for long stretches. Other agents' runners shared the GPU part of the time.
  - Timings from these runs are invalid. The images do not depend on clock speed.
- Seeds: lowbias32 of 1..4 = 1753845952, 3507691905, 1408362973, 3648937681. Each cell is the MEDIAN over the 4 seeds, with [min..max]. Paired differences
  are per seed against 16.
- Arms: `dn=diffuse.fireflyClamp:16 | 32 | 64`. A no-`dn` control (realtime-pipeline, Classroom, seeds 1-2) equals 16 bit for bit (every paired difference is 0).
- **realtime-pipeline** (same as V7.12): `scenarios=static,path variants=svgf pathVariants=svgf pathRefs=0 res=480x270 frames=64 checkpoints=1,4,16,64
  stableFrom=32 emitThreshold=8 upload=0`, maxDepth 2, display 960x540.
  - References: our plain tracer, 2048 spp at display size, maxDepth 2. Classroom: `20261217T185003Z-realtime-pipeline/1-run/reference-hero-classroom-2048spp.pfm`.
    sponza-lamps: V7.12's `20261217T052340Z`.
  - The sponza-lamps static numbers reproduce V7.12 digit for digit. These runs add the flash counters.
- **nrc-pipeline-study** (both arms, plain at 1 spp and the cache, through the identical chain): `res=480x270 warm=300 frames=64 checkpoints=1,4,16,64 stableFrom=32 path=48
  pathCheckpoints=1,4,16 plainSpp=1 upload=0`, plus the new `seed=` and `dn=`, at the scene's own path length.
  - References: our plain tracer, 1024 spp at 1280x720, scene maxDepth. Classroom: `20261217T195821Z-nrc-pipeline-study/1-run/reference-ours-1024spp.pfm`.
    sponza-lamps: `20261217T205003Z`.
  - 4096 spp did not finish within 30 min on the throttled GPU. A 1024 spp reference adds a noise floor to relMSE that is common to all arms, so the paired
    differences are unaffected.
- Run ids: `20261217T185146Z` .. `20261217T214046Z` (`*-realtime-pipeline`, `*-nrc-pipeline-study`).
- New metrics (bench code, this PR):
  - Flash counters in `BoilMeter` (`bench/realtime/boil.ts`), on the moving path, at final (display) and denoised (render) stage, as % of valid reprojected samples.
  - Luma: L = t / (1 - t) is the linear luma of the Reinhard-tonemapped value t.
  - `up k`: L_t > k L_(t-1) (reprojected) and a tonemapped step > 0.05.
  - `spike k`: L_(t-1) > k max(L_t, L_(t-2)) and a step > 0.05. This is a single-frame flash: up and down again.
  - realtime-pipeline: path frames 0-63, a cut at the start (orbit + dolly). nrc-pipeline-study: the 48 moving path frames.
- Other metrics are as in V7.12: relMSE, relBias, LDR FLIP, firefly % (luma > 10x ref), still flicker f32-64. nrc-pipeline-study has no rest / emitter split
  and no firefly %. `path f16` = frame 16 after arriving at the reference view.

## 1. Headline (final stage, f64, median over 4 seeds)

| scene / kernel | k | relBias % | relMSE | FLIP | flicker | boil | flash up k2 % | spike k2 % |
|---|---|---|---|---|---|---|---|---|
| Classroom, plain 1 spp (realtime-pipeline, depth 2) | 16 | -15.96 | 0.0516 | 0.1744 | 0.0055 | 0.0021 | 0.0101 | 0.0003 |
| | 32 | -15.67 | 0.0519 | 0.1724 | 0.0055 | 0.0021 | 0.0100 | 0.0003 |
| | 64 | -15.47 | 0.0522 | 0.1713 | 0.0056 | 0.0021 | 0.0099 | 0.0003 |
| Classroom, NRC arm (nrc-pipeline-study, full depth) | 16 | -14.54 | 0.0470 | 0.1782 | 0.0054 | 0.0021 | 0.0130 | 0.0001 |
| | 32 | -13.98 | 0.0474 | 0.1740 | 0.0055 | 0.0021 | 0.0131 | 0.0001 |
| | 64 | -13.68 | 0.0477 | 0.1727 | 0.0056 | 0.0021 | 0.0132 | 0.0002 |
| sponza-lamps, plain 1 spp (realtime-pipeline, depth 2) | 16 | -9.29 | 0.271 | 0.297 | 0.0097 | 0.0068 | 0.0977 | 0.0040 |
| | 32 | -2.77 | 0.273 | 0.231 | 0.0114 | 0.0069 | 0.1098 | 0.0041 |
| | 64 | -0.89 | 0.271 | 0.205 | 0.0119 | 0.0070 | 0.1191 | 0.0041 |
| sponza-lamps, NRC arm (nrc-pipeline-study, full depth) | 16 | -11.67 | 0.140 | 0.210 | 0.0055 | 0.0059 | 0.0424 | 0.0010 |
| | 32 | -8.30 | 0.139 | 0.178 | 0.0062 | 0.0062 | 0.0480 | 0.0011 |
| | 64 | -6.64 | 0.139 | 0.165 | 0.0065 | 0.0063 | 0.0519 | 0.0012 |
| sponza-lamps, plain arm of the NRC study (full depth) | 16 | -7.53 | 0.174 | 0.236 | 0.0087 | 0.0077 | 0.1482 | 0.0047 |
| | 32 | -3.48 | 0.173 | 0.194 | 0.0093 | 0.0079 | 0.1679 | 0.0050 |
| | 64 | -2.84 | 0.168 | 0.182 | 0.0094 | 0.0081 | 0.1793 | 0.0051 |

Flicker on the realtime-pipeline rows is outside the emitter mask (`rest`). On Classroom the mask is empty: its lamps read below `emitThreshold=8`.

Paired per-seed differences against 16 (median [min..max], 4 seeds):

| scene / kernel | k | final bias f64 (points) | final bias f1 | final relMSE f64 | FLIP f64 | flicker | flash up k2 (% points) |
|---|---|---|---|---|---|---|---|
| Classroom plain | 32 | +0.29 [+0.27..+0.30] | +0.99 | +0.0004 (+0.8%) | -0.0019 | +1.1% | -0.0002 |
| Classroom plain | 64 | +0.49 [+0.48..+0.50] | +1.57 | +0.0006 (+1.2%) | -0.0031 | +2.4% | -0.0003 |
| Classroom NRC | 32 | +0.75 [+0.45..+1.07] | +1.53 | +0.0004 (+0.9%) | -0.0042 | +2.2% | -0.0000 |
| Classroom NRC | 64 | +0.88 [+0.60..+1.28] | +2.35 | +0.0007 (+1.5%) | -0.0056 | +3.9% | +0.0001 |
| sponza-lamps plain | 32 | +6.47 [+6.18..+6.59] | +7.38 | +0.0035 | -0.066 | +18% | +0.013 |
| sponza-lamps plain | 64 | +8.38 [+7.91..+8.40] | +13.6 | -0.0010 | -0.092 | +23% | +0.021 |
| sponza-lamps NRC | 32 | +3.66 [+1.34..+4.77] | +6.55 | -0.0015 | -0.034 | +13% | +0.006 |
| sponza-lamps NRC | 64 | +4.69 [+3.97..+6.10] | +12.7 | +0.0006 | -0.044 | +20% | +0.010 |

## 2. Classroom

- The clamp hardly fires: 64 vs 16 is within 0.5 points of bias and 1-2% of relMSE / flicker at every stage.
- The chain's own darkening is the same at every k: the final stage reads -15.5..-16% (realtime) and -13.7..-14.5% (NRC). The denoised stage reads -4.2..-4.6% and
  -2.4..-3.1%. The NRC arm's final path frame 16 reads -27% at every k.
  - This loss sits in the upscaler / composite on this scene. It is a separate issue (OPEN, TASKS V7.13), not the clamp.
- At frame 1 a larger k helps a little: final bias -12.9% (16), -11.9% (32), -11.4% (64) on the plain chain; -11.7 / -9.9 / -9.0% with NRC.
- Denoised stage (realtime, f64): relMSE 0.0751 / 0.0755 / 0.0759, bias -4.56 / -4.33 / -4.16%, flicker 0.160 / 0.162 / 0.164.

## 3. NRC arm

- **Classroom:** the cache arm behaves like the plain arm. 64 improves bias and FLIP slightly, relMSE +1.5%, flicker +3.9%, flashes unchanged.
- **sponza-lamps (full depth):**
  - At 16 the cache arm's final bias (-11.7%) is worse than the plain arm's (-7.5%). The clamp probably cuts some of the cache's light as spikes as well; this was not isolated.
  - 64 removes about half of that (-6.6%) at equal final relMSE.
  - The denoised stage pays as in V7.12: relMSE +26% (0.240 -> 0.304), flicker 0.102 -> 0.131. The upscaler absorbs it (final relMSE equal).
  - Path frame 16 after arrival: final bias -9.6 / -6.6 / -5.1%, relMSE 0.122 / 0.124 / 0.126.

## 4. Flashes on the moving path

- **Single-frame spikes at the final stage** (`spike k2`): 0.0001-0.005% of pixels for every scene, kernel and k. The paired change from 16 to 64 is within ±0.0003 points.
  At k4 it is 0.0000-0.0005%. 64 does not let visible single-frame flashes through to the display.
- **Rises at the final stage** (`up k2`):
  - Classroom: flat (0.010%, NRC 0.013%).
  - sponza-lamps: +22% at 64 (0.098 -> 0.119% plain, 0.042 -> 0.052% NRC). This is the same size as the still-flicker increase, i.e. more temporal
    variation in the bright lamp pools, not isolated flashes.
- At the denoised stage both counters are 10-100x higher (0.13-1.9% up). Dark noisy pixels pass the 0.05 step there. The upscaler removes nearly all of it.
- By eye: final path frames 16 / 32 / 48 (realtime) and 12 / 24 / 36 (NRC, both arms) for seed 1 show no isolated bright pixels at any k. 64 reads slightly
  brighter in the sponza-lamps upper arcade, which is the bias recovery. The files are git-ignored, tonemapped ACES PNGs next to the PFMs:
  - realtime-pipeline, `bench/results/incoming/<run>/1-run/<scene>_nee-path-svgf-f{16,32,48}-final.png`:
    - Classroom 16 / 32 / 64: `20261217T185146Z`, `20261217T185246Z`, `20261217T185358Z`
    - sponza-lamps 16 / 32 / 64: `20261217T191210Z`, `20261217T191317Z`, `20261217T191425Z`
  - nrc-pipeline-study, `.../path-f{12,24,36}-{plain,nrc}-final.png`:
    - Classroom 16 / 32 / 64: `20261217T201940Z`, `20261217T204543Z`, `20261217T202840Z`
    - sponza-lamps 16 / 32 / 64: `20261217T205749Z`, `20261217T212824Z`, `20261217T205930Z`

## 5. Verdict (suggestion for the maintainer; Denoiser default NOT changed)

64 passes all three checks:
- On Classroom it is neutral to slightly better: bias, FLIP, frame 1 better; relMSE / flicker +1-4%.
- With the NRC arm it gives the same gain as the plain chain on sponza-lamps, at equal final relMSE.
- It lets through no extra single-frame flashes at the display.

The only cost is the known one: about +20% still-camera flicker and reprojected rises where the clamp fires (sponza-lamps). 32 is about halfway on every
number. A Mac re-run is still worth doing, because the Mac's tables predate 95cef08.

Separate finding: the Classroom chain loses 14-16% at the final stage whatever the clamp (the denoised stage loses 3-5%). That is worth its own look (V7.13).

## Files

- Bench code changes in this PR:
  - `BoilResult.flash` (`bench/realtime/boil.ts`, test).
  - realtime-pipeline `pathUpload=` and the flash metrics.
  - nrc-pipeline-study `dn=`, `seed=`, any registered scene (`scene=sponza-lamps` with `refFile=`), `pathBoil=`, `pathUpload=`.
  - `readTextureR32f` moved to `bench/realtime/chain.ts`.
- Logs and scripts: `scratchpad/sccn/` (`rp.sh`, `nrc.sh`, `refs.sh`, `summ.py`, `paired.py`, `topng.ts`, `rp-tables.md`, `nrc-tables.md`, `paired.txt`).
