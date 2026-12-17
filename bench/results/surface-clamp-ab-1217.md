# #27: SVGF `fireflyClamp` on SURFACE scenes, multi-seed A/B (2026-12-17)

Question (follow-up of `media-firefly-ab-1217.md` section 3): media sessions now run the SVGF diffuse despike off (#192). Surface sessions still use the
Denoiser default `fireflyClamp` 16 (denoiser 95cef08). One sponza-lamps seed read a final bias of -9.3% at 16 and -1.0% at 64 at the same relMSE.
Is 16 the right surface default, or is 32 / 64 / 0 better?

**Answer: 16 is too tight where the clamp fires. 64 (or 32 as the cautious step) is the better surface default. Off (0) is not: the upscaler then
darkens the final image (-7% to -9%) and the 1-spp firefly share triples.** On sponza-lamps, the only scene here where the clamp fires a lot, 64 keeps
16's final relMSE (0.271 vs 0.271, median of 4 seeds) and cuts the final bias from -9.3% to -0.9% and FLIP from 0.297 to 0.205. The costs are +23% still-camera
flicker (final, rest of image), +33% firefly share at frame 1, +40% denoised relMSE at f64 (median; one seed spikes) and +3% boil. On sponza-white and
sponza-lamps-visible the arms differ by less than 1 point of bias. On Cornell the clamp almost never fires. No Denoiser default was changed here: this is
a suggestion for the maintainer.

## Method

- Page `realtime-pipeline`, `scenarios=static,path variants=svgf pathVariants=svgf pathRefs=0 res=480x270 frames=64 checkpoints=1,4,16,64 stableFrom=32
  emitThreshold=8 upload=0`, maxDepth 2 (the page default), megakernel, sampler jitter. Render 480x270 -> display 960x540 for the Sponza scenes; Cornell
  renders at its own film (not 16:9) and displays at 2x.
- Arms (diffuse signal only; the specular plane keeps its default, off): `dn=diffuse.fireflyClamp:16 | 32 | 64 | 0`, plus a control with no `dn` (seeds 1-2).
- Seeds: lowbias32 of 1..4 = 1753845952, 3507691905, 1408362973, 3648937681 (`ad=seed:<n>`). Four seeds per arm and scene, 72 page runs.
- References: our own plain tracer, 2048 spp at the display size, maxDepth 2 (`refFile=`): sponza-lamps `20261217T052340Z`, cornell `20261217T135949Z`,
  sponza-white `20261217T140028Z`, sponza-lamps-visible `20261217T140147Z` (all `-realtime-pipeline/1-run/reference-<scene>-2048spp.pfm`).
- Denoiser: the integer-rounding build of pmndrs/denoiser#91 (`den-f16-int`, b68e33c, which has 95cef08's defaults), linked for the runs and then restored to the
  sibling link.
- Machine: RTX 3060 Laptop, Chrome 158.0.8127.109 headless, D3D12, runner `--gpu nvidia --no-lock --load-wait 0`. Quality numbers only. GPU at 59-89 °C.
  Run ids `20261217T140336Z` .. `20261217T150201Z`.
- Metrics, per stage (`denoised` = SVGF output at the render size, `final` = after the upscaler): relMSE, relBias (whole image, and `rest` = outside the
  emitter mask of `emitThreshold=8`), LDR FLIP, firefly % (luma > 10x the reference), still-camera flicker over frames 32-64 (per-pixel mean |dL| / reference
  luma, outside the emitter mask), and boil on the moving path (`boil_final1` / `boil_den1`). Early = f1 / f4, late = f64.
- Each cell is the MEDIAN over the 4 seeds with [min..max]. The control rows equal the 16 rows bit for bit at the same seeds (every paired difference is 0):
  the bench default for surface scenes is 16.

## 1. Headline: final stage, f64 (median [min..max] over 4 seeds)

| scene | arm | relBias % | rest relBias % | relMSE | FLIP | flicker (rest) | boil |
|---|---|---|---|---|---|---|---|
| sponza-lamps | 16 | -9.29 [-10.05..-9.12] | -7.19 | 0.271 [0.266..0.274] | 0.297 | 0.0097 | 0.0068 |
| sponza-lamps | 32 | -2.77 [-3.87..-2.64] | -0.46 | 0.273 [0.272..0.276] | 0.231 | 0.0114 | 0.0069 |
| sponza-lamps | 64 | **-0.89** [-2.14..-0.76] | +1.50 | 0.271 [0.265..0.276] | **0.205** | 0.0119 | 0.0070 |
| sponza-lamps | 0 | -7.17 [-8.54..-6.57] | -4.92 | **0.233** [0.227..0.239] | 0.191 | 0.0120 | 0.0072 |
| sponza-white | 16 | -2.99 [-3.31..-2.82] | = | 0.0799 [0.0777..0.0806] | 0.1221 | 0.0073 | 0.0040 |
| sponza-white | 32 | -2.64 [-2.99..-2.08] | = | 0.0806 [0.0782..0.0821] | 0.1209 | 0.0073 | 0.0040 |
| sponza-white | 64 | -2.40 [-2.82..-2.04] | = | 0.0813 [0.0785..0.0824] | 0.1209 | 0.0073 | 0.0040 |
| sponza-white | 0 | -9.07 [-9.33..-8.56] | = | 0.0662 [0.0654..0.0678] | 0.1139 | 0.0058 | 0.0039 |
| sponza-lamps-visible | 16 | -35.05 [-35.22..-34.88] | -1.26 | 0.0657 [0.0648..0.0668] | 0.1480 | 0.0074 | 0.0060 |
| sponza-lamps-visible | 32 | -34.53 | -0.36 | 0.0673 | 0.1380 | 0.0076 | 0.0062 |
| sponza-lamps-visible | 64 | -34.18 | -0.60 | 0.0678 | 0.1345 | 0.0076 | 0.0063 |
| sponza-lamps-visible | 0 | -34.59 | -3.28 | 0.0656 | 0.1360 | 0.0075 | 0.0065 |
| cornell | 16 | -7.56 [-7.70..-7.42] | -1.39 | 0.001283 | 0.0445 | 0.0007 | 0.0010 |
| cornell | 32 | -7.33 [-10.06..-7.19] | -1.37 | 0.001285 | 0.0445 | 0.0007 | 0.0010 |
| cornell | 64 | -7.28 [-9.98..-7.15] | -1.36 | 0.001286 | 0.0445 | 0.0007 | 0.0010 |
| cornell | 0 | -9.73 [-9.84..-9.63] | -1.36 | 0.001294 | 0.0445 | 0.0007 | 0.0009 |

sponza-white has no emitter in view (rest = whole image). On sponza-lamps-visible and Cornell the whole-image final bias is the visible lamps, which the
upscaler darkens (known, P4.5a / #58); read the `rest` column there.

Paired per-seed differences against 16 (same seed), f64, median [min..max], in bias points:

| scene | stage | 32 | 64 | 0 |
|---|---|---|---|---|
| sponza-lamps | denoised | +5.28 [+5.24..+5.51] | +7.49 [+7.39..+7.84] | +9.09 [+8.89..+9.51] |
| sponza-lamps | final | +6.47 [+6.18..+6.59] | +8.38 [+7.91..+8.40] | +2.13 [+1.51..+2.55] |
| sponza-white | denoised | +0.18 | +0.20 | +0.27 |
| sponza-white | final | +0.36 [+0.29..+0.74] | +0.59 [+0.49..+0.78] | -6.00 [-6.27..-5.64] |
| sponza-lamps-visible | denoised | +0.56 | +0.76 | +0.89 |
| sponza-lamps-visible | final | +0.52 | +0.86 | +0.46 [-0.58..+0.83] |
| cornell | final (rest +0.03 for every arm) | +0.31 [-2.64..+0.36] | +0.36 [-2.56..+0.38] | -2.17 |

The per-seed spread of the paired differences is well under 1 point everywhere, so the sponza-lamps effect (5-9 points) is far outside the noise.

## 2. sponza-lamps in full (the scene where the clamp fires)

| arm | stage | relMSE f1 | f4 | f64 | relBias f1 % | f64 % | FLIP f1 | f64 | firefly % f1 | flicker (rest) | boil |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | denoised | 0.654 [0.607..0.686] | 0.501 | 0.441 [0.413..0.629] | -39.9 | -13.45 | 0.528 | 0.301 | 0.121 | 0.152 | 0.0204 |
| 32 | denoised | 0.699 [0.650..0.740] | 0.531 | 0.527 [0.463..0.667] | -32.3 | -8.07 | 0.492 | 0.241 | 0.136 | 0.185 | 0.0219 |
| 64 | denoised | 0.759 [0.748..0.783] | 0.566 | 0.620 [0.488..1.132] | -25.8 | -5.88 | 0.457 | 0.222 | 0.157 | 0.205 | 0.0229 |
| 0 | denoised | 1.364 [1.195..1.733] | 0.898 | 0.676 [0.525..1.396] | -3.7 | -4.30 | 0.335 | 0.211 | 0.388 | 0.237 | 0.0248 |
| 16 | final | 0.599 [0.581..0.641] | 0.366 | 0.271 | -40.6 | -9.29 | 0.529 | 0.297 | 0.184 | 0.0097 | 0.0068 |
| 32 | final | 0.614 [0.598..0.660] | 0.344 | 0.273 | -33.3 | -2.77 | 0.495 | 0.231 | 0.214 | 0.0114 | 0.0069 |
| 64 | final | 0.649 [0.623..0.692] | 0.343 | 0.271 | -26.8 | -0.89 | 0.462 | 0.205 | 0.244 | 0.0119 | 0.0070 |
| 0 | final | 1.004 [0.978..1.029] | 0.385 | 0.233 | -4.7 | -7.17 | 0.348 | 0.191 | 0.585 | 0.0120 | 0.0072 |

- Early frames: the clamp is what keeps frame 1 bearable (f1 final relMSE 0.60 at 16 vs 1.00 off; firefly share 0.18% vs 0.59%), but it darkens frame 1 by 40%
  (its limit comes from the 5x5 neighbourhood alone when there is no history). 64 halves neither cost: f1 relMSE +8%, f1 bias -27%.
- Late frames: at f64 the final relMSE is flat in k (0.271 / 0.273 / 0.271), and the bias and FLIP improve monotonically from 16 to 64.
- The denoised stage pays for it in relMSE (+40% median at 64, one seed at 1.13); the upscaler absorbs that (final relMSE equal).

## 3. Other scenes (detail tables in the scratch summary)

- **sponza-white** (sun + sky, no lamps): the clamp barely fires. Denoised f64 bias -0.47 (16) / -0.32 / -0.28 / -0.22 (off); relMSE 0.0915 / 0.0922 / 0.0923 / 0.0923;
  FLIP equal. Frame 1 is where it shows: denoised f1 bias -6.9 / -5.7 / -5.5 / -0.6, FLIP f1 0.231 / 0.223 / 0.221 / 0.188.
- **sponza-lamps-visible** (lamps in view): rest-of-image final bias -1.26 / -0.36 / -0.60 / -3.28, FLIP f64 0.148 / 0.138 / 0.135 / 0.136; final relMSE +2-3% at 32 / 64;
  flicker +3%.
- **cornell**: denoised images agree to 4 digits for every arm (relMSE 0.00216, bias +0.01%); the 1-spp Cornell frame has no isolated spikes above 16 sigma.

## 4. Why "off" is not the answer on surfaces

With the clamp off the DENOISED image is the least biased (sponza-lamps -4.3%, sponza-white -0.2%), but the FINAL image is darker than at 32 / 64
(sponza-lamps -7.2%, sponza-white -9.1%), with the best final relMSE and the lowest sponza-white flicker. The unclamped spikes reach the upscaler, which
clips its noisy input (the CLAUDE.md upscaler trap: "fed the raw 1-spp frame -90%"). So "off" trades a visible bias at the denoiser for a larger one
at the display, and triples the 1-spp firefly share. A larger k keeps the despike for the outliers the upscaler cannot handle.

## 5. Recommendation (for the maintainer; the Denoiser default was NOT changed)

Suggestion: **raise the Denoiser's diffuse `fireflyClamp` default from 16 to 64** (or 32 as a smaller step), and keep the bench's media override at 0.

- Pros (64 vs 16): sponza-lamps final bias -9.3% -> -0.9%, FLIP 0.297 -> 0.205 at equal final relMSE; frame-1 bias -41% -> -27%; on the other three scenes
  equal or slightly better (bias +0.4..+0.9 points, FLIP equal or lower). It also moves the surface default toward the media choice (0), so one less
  per-scene special case matters.
- Cons (64 vs 16): on sponza-lamps +23% still-camera final flicker (0.0097 -> 0.0119), +33% firefly share at frame 1, +40% denoised relMSE (median), +3% boil;
  sponza-lamps-visible +3% final relMSE. The despike was added for 1-spp surface flashes (Denoiser `results/JITTER-NATIVE-BENCH.md`, "Flashes"); these
  numbers say 64 still removes most of what the upscaler cannot handle, but flashes are judged by eye too.
- 32 is the middle: bias -2.8%, FLIP 0.231, flicker +18%, denoised relMSE +19%.
- A/B that would settle it: the same page on the Classroom (the showcase scene) and with the NRC arm, 4 hashed seeds, arms 16 / 32 / 64, plus a by-eye check of
  flashes on the moving path (`chain-debug` or `nrc-pipeline`). Run it on the Mac too: the Mac's v76 tables predate 95cef08.

## Files

Logs, queue and summary scripts: `scratchpad/scab/` (`q.sh`, `refs.sh`, `summ.py`, `tables2.md`, one log per run). No bench code changed.
