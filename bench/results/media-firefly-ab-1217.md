# #27: SVGF `fireflyClamp` for media scenes (2026-12-17)

Question (follow-up of `svgf-d3d12-bisect-1217.md`): which SVGF despike limit should the bench's real-time chain use on media scenes?
Denoiser 95cef08 made `fireflyClamp` 16 the diffuse default. On `vol-cornell-fog` it cuts rare multiple-scattering samples.

**Answer: turn it off (0) for media. Surface scenes keep 16 for now.** No Denoiser change is warranted for media. The A/B shows that
the clamp gives no quality gain on media, and that the existing second look (`fireflyClampWide`) does not remove the steady-state loss.
The bench now does this: `RealtimePipelineSession` passes `diffuse.fireflyClamp: 0` when the kernel has volumes and the caller sets no
clamp (`MEDIA_FIREFLY_CLAMP`, `denoiserFor` in `bench/realtime/session.ts`).

Machine: RTX 3060 Laptop, Chrome 158 headless, D3D12. Runner flags: `--gpu nvidia --no-lock --load-wait 0`. These are quality numbers
only. The GPU was at 57-89 °C and shared with Claude / Cursor / Chrome; the load was best effort. Denoiser: the integer-rounding build of
pmndrs/denoiser#91 (`den-f16-int`, b68e33c), linked for the runs and then restored to the sibling link.

Arms are per signal (`dn=diffuse.fireflyClamp:<k>`, the new `bench/realtime/denoiser-arg.ts` syntax), so the specular plane keeps its own
default (off):
- 0
- 16 (the Denoiser default)
- 32
- 64
- `16 + Wide 8`: `diffuse.fireflyClampWide:8`, the Denoiser's existing second look. A sample over the limit is compared with pixels up to
  8 px away, and only while the history is shorter than 16 frames. That makes it a ready-made form of option (c), "do not trust a
  spatial-only cut on a young history".

## 1. Bias (media-realtime `scenarios=bias auto=1`, 16 hashed seeds x 256 frames, 256x256, maxDepth 12, forced + equiangular)

Each stage is measured against its own unfiltered mean over all frames and seeds, as in v76. Numbers are percent ± the standard error over
seeds; the rows are paired (same seeds).

### vol-cornell-fog (rest plane = 50% of the image)

| arm | restDen/restRaw f1 | f4 | f16 | f64 | f256 | denoised/raw f1 | f16 | f256 | run |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -1.66 ±0.39 | -5.77 | -1.43 ±0.08 | -1.22 | **-1.11 ±0.08** | -0.81 | -0.80 | **-0.61 ±0.06** | 045720Z (bisect run) |
| 16 (default) | -5.95 ±0.30 | -9.03 | -4.42 ±0.08 | -3.62 | -3.51 ±0.07 | -2.94 | -2.29 | -1.80 ±0.05 | 045226Z (bisect run) |
| 32 | -3.99 ±0.32 | -7.56 | -2.93 ±0.08 | -2.34 | -2.23 ±0.08 | -1.97 | -1.55 | -1.16 ±0.05 | 052647Z |
| 64 | -2.62 ±0.34 | -6.53 | -1.96 ±0.08 | -1.56 | -1.43 ±0.08 | -1.29 | -1.07 | -0.77 ±0.05 | 053140Z |
| 16 + Wide 8 | -3.44 ±0.33 | -7.16 | -3.27 ±0.08 | -3.60 | -3.51 ±0.07 | -1.70 | -1.72 | -1.80 ±0.05 | 053621Z |
| bench default after this change (no `dn`) | -1.66 | -5.77 | -1.43 | -1.22 | -1.11 | -0.81 | -0.80 | -0.61 | 060002Z |

The last row is bit-identical to the 0 row in all 79 metrics, which shows the new default is clamp off.

### vol-lamp-fog (camera-ray single scattering = emission plane is 90% of the image; the rest plane is the multiple scattering)

| arm | restDen/restRaw f1 | f4 | f16 | f64 | f256 | denoised/raw f1 | f16 | f256 | run |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -2.0 ±11 | -31.3 | -12.3 ±2.2 | -12.8 | **-13.2 ±0.3** | -0.04 | -1.20 | **-1.30 ±0.04** | 054233Z |
| 16 (default) | -46.9 ±0.5 | -55.8 | -37.3 ±0.1 | -29.1 | -29.0 ±0.1 | -4.69 | -3.79 | -2.93 ±0.04 | 054104Z |
| 32 | -38.9 | -50.1 | -29.8 | -22.0 | -21.9 ±0.2 | -3.85 | -3.02 | -2.19 ±0.04 | 054359Z |
| 64 | -32.2 | -45.6 | -24.6 | -17.8 | -17.8 ±0.2 | -3.17 | -2.48 | -1.77 ±0.04 | 054525Z |
| 16 + Wide 8 | -27.0 | -41.0 | -26.6 | -28.7 | -29.0 ±0.1 | -2.63 | -2.68 | -2.93 ±0.04 | 054656Z |

- In lamp fog the rest plane is almost all rare bright paths (a lamp at radiance 500 seen after 2+ scatters). There the clamp is not a
  small trim: 16 takes 16% more of the plane than off at f256, and 64 still takes 4.6%.
- With the clamp off, -13% is left. That is SVGF's luminance edge-stopping weight (v76), not the despike pass.

### vol-cornell-smoke (thick cube, tau 2.2; control)

All arms agree within one standard error (f256: restDen/restRaw +0.40 ±0.01, denoised/raw +0.18). Runs: 0 = 060645Z, 16 = 060416Z,
64 = 060913Z. A dense medium has no isolated bright samples, so the clamp never fires. A media default of 0 changes nothing there.

## 2. Image quality, static camera (media-realtime `scenarios=static`, seeds 1 and 2, 64 frames, svgf-split = the media chain)

| scene | arm | relMSE f1 | f4 | f16 | f64 | relBias f64 | FLIP f1 | f16 | f64 | flicker f32-64 | run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fog | 0 | 0.0290 | 0.00729 | 0.00370 | 0.00343 | **-0.14%** | 0.126 | 0.0825 | 0.0813 | 0.0344 | 054910Z |
| fog | 16 | 0.0281 | 0.00741 | 0.00354 | 0.00328 | -1.27% | 0.122 | 0.0832 | 0.0822 | 0.0320 | 054824Z |
| fog | 32 | 0.0282 | 0.00721 | 0.00354 | 0.00330 | -0.67% | 0.121 | 0.0811 | 0.0801 | 0.0329 | 054956Z |
| fog | 64 | 0.0284 | 0.00716 | 0.00362 | 0.00337 | -0.29% | 0.123 | 0.0814 | 0.0802 | 0.0337 | 055041Z |
| fog | 16 + Wide 8 | 0.0283 | 0.00718 | 0.00350 | 0.00328 | -1.26% | 0.122 | 0.0812 | 0.0822 | 0.0321 | 055126Z |
| lamp fog | 0 | 0.01423 | 0.00135 | 1.95e-4 | **1.82e-4** | **-1.36%** | 0.0321 | 0.0070 | **0.0067** | 0.0160 | 055246Z |
| lamp fog | 16 | 0.01423 | 0.00136 | 2.03e-4 | 1.87e-4 | -3.05% | 0.0324 | 0.0121 | 0.0103 | 0.0152 | 055212Z |
| lamp fog | 32 | 0.01423 | 0.00136 | 1.99e-4 | 1.84e-4 | -2.32% | 0.0324 | 0.0102 | 0.0085 | 0.0152 | 055320Z |
| lamp fog | 64 | 0.01423 | 0.00135 | 1.97e-4 | 1.83e-4 | -1.91% | 0.0325 | 0.0089 | 0.0075 | 0.0153 | 055355Z |
| lamp fog | 16 + Wide 8 | 0.01423 | 0.00135 | 1.98e-4 | 1.87e-4 | -3.01% | 0.0318 | 0.0094 | 0.0102 | 0.0152 | 055846Z |
| smoke | 0 / 16 / 64 | 0.00938 / 0.00936 / 0.00938 | | | 0.00380 (all) | +0.05% (all) | | | 0.0783 (all) | 0.0427 (all) | 061220Z / 061141Z / 061259Z |

The firefly share (`fireflyPct`: luma > 10 x the reference) is 0.000% in every media row and every arm, so it is left out of the table.
Flicker is the per-pixel mean |dL| over frames 32-64 divided by the reference luma.

- **Fog**: with the clamp off, relMSE is +4% at f64 against 16 (0.00343 vs 0.00328), FLIP is equal (0.0813 vs 0.0822), flicker is +7.5%,
  and the bias is 9x smaller (-0.14% vs -1.27%). 32 and 64 sit in between on every column; none of them beats both 0 and 16.
- **Lamp fog**: off is best on every column except flicker, where it is +5%. FLIP at f64 is 35% lower (0.0067 vs 0.0103).
- The svgf-all arm (kernel A, no split; not the media chain) is listed in the scratch tables only. It reads +108% bias on fog in every arm,
  because the lamp goes through SVGF there; this was known since V7.4.

## 3. Surface control: sponza-lamps (realtime-pipeline `scenarios=static,path`, 480x270 -> 960x540, maxDepth 2, emitThreshold 8, one seed)

The despike pass was added for this case: 1-spp surface flashes (`results/JITTER-NATIVE-BENCH.md` "Flashes" in the Denoiser repo).
Reference: our 2048 spp render, run 20261217T052340Z.

| arm | stage | relMSE f1 | f4 | f16 | f64 | relBias f64 (rest) | FLIP f1 | f64 | firefly % f1 | f64 | flicker (rest) | boil final1 / den1 | run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | denoised | 1.24 | 0.96 | 0.48 | 0.54 | -3.8% (-1.5%) | 0.332 | 0.213 | 0.46 | 0.19 | 0.237 | 0.0072 / 0.0247 | 055546Z |
| 0 | final | 1.02 | 0.40 | 0.27 | 0.22 | -7.8% (-5.6%) | 0.345 | 0.191 | 0.68 | 0.16 | 0.0119 | | |
| 16 | denoised | 0.72 | 0.47 | 0.39 | 0.38 | -13.1% (-11.2%) | 0.526 | 0.299 | 0.15 | 0.10 | 0.151 | 0.0068 / 0.0205 | 055505Z |
| 16 | final | 0.64 | 0.37 | 0.31 | 0.27 | -9.3% (-7.2%) | 0.526 | 0.298 | 0.20 | 0.14 | 0.0096 | | |
| 32 | denoised | 0.74 | 0.52 | 0.40 | 0.42 | -7.7% (-5.6%) | 0.486 | 0.241 | 0.16 | 0.13 | 0.184 | 0.0069 / 0.0220 | 055628Z |
| 32 | final | 0.65 | 0.35 | 0.28 | 0.27 | -2.9% (-0.6%) | 0.489 | 0.232 | 0.22 | 0.17 | 0.0112 | | |
| 64 | denoised | 0.77 | 0.57 | 0.41 | 0.48 | -5.5% (-3.3%) | 0.449 | 0.221 | 0.17 | 0.15 | 0.204 | 0.0070 / 0.0228 | 055709Z |
| 64 | final | 0.68 | 0.33 | 0.26 | 0.27 | -1.0% (+1.4%) | 0.455 | 0.205 | 0.25 | 0.17 | 0.0117 | | |
| 16 + Wide 8 | denoised | 1.02 | 0.62 | 0.41 | 0.39 | -11.6% (-9.6%) | 0.347 | 0.280 | 0.30 | 0.11 | 0.170 | 0.0069 / 0.0225 | 055751Z |
| 16 + Wide 8 | final | 0.86 | 0.37 | 0.26 | 0.22 | -17.0% (-15.1%) | 0.358 | 0.285 | 0.44 | 0.14 | 0.0084 | | |

The bench default after this change (no `dn`, 055920Z) is bit-identical to the 16 row in all 128 metrics: surface sessions are unchanged.

- Here the clamp does what it was made for. Turned off, the denoised relMSE rises 1.7x at f1 and 1.4x at f64, the f1 firefly share 3x,
  and the still-camera flicker 1.6x (denoised) / 1.2x (final).
- It also costs bias: 16 darkens the denoised image by 13% (rest of the image -11%) against off's -4%.
- FLIP prefers less clamping at every k (f64 final: 0 0.191, 64 0.205, 32 0.232, 16 0.298).
- Single seed. One firefly moves these relMSE numbers (the 0 arm's denoised f16 -> f64 rises from 0.48 to 0.54), so read the relMSE ranks
  as provisional.
- **k = 64 looks like the better surface trade on this scene**: the same final relMSE as 16 (0.266 vs 0.266), final bias -1.0% instead of
  -9.3%, FLIP 0.205 instead of 0.298. The cost is +22% final flicker and +29% f1 firefly share.
- This is one scene and one seed. It is a Denoiser-default question for the maintainer, not something to flip in the bench from this run.

## 4. Recommendation

1. **Media scenes: `fireflyClamp` 0** on the diffuse signal of the split chain. Implemented in the bench (section 5).
   - It removes the clamp's bias (fog rest plane -3.51% -> -1.11% at f256, lamp fog -29.0% -> -13.2%).
   - It costs no more than 4% relMSE and 5-8% flicker, and it improves FLIP on lamp fog.
   - A larger k is a weaker version of the same thing. Even 64 keeps 0.3% (fog) and 4.6% (lamp fog) of the rest-plane loss, and it buys
     nothing measurable over 0 on any media row.
   - On thick media (the smoke cube) the clamp never fires, so 0 costs nothing there.
2. **Surface scenes: keep 16 in the bench.** The clamp is effective against 1-spp flashes on sponza-lamps: f1 relMSE 0.72 vs 1.24, firefly
   share 0.15% vs 0.46%.
   - It also costs about 9-13% bias there, and 64 reads better on FLIP and bias at equal final relMSE.
   - Suggested follow-up for the Denoiser default: a multi-seed A/B of 16 / 32 / 64 on 2-3 surface scenes (sponza-lamps, sponza-white,
     Classroom), with hashed seeds as in `realtime-pipeline`.
3. **No Denoiser change (c) for media.** The prototype already exists as `fireflyClampWide` (the second look for young histories).
   - It only helps while the history is under 16 frames (fog f1 -5.95 -> -3.44, lamp fog f1 -46.9 -> -27.0).
   - From frame 64 on it is identical to 16 (fog -3.60 / -3.51, lamp fog -29.0), because the steady-state cut uses the history's own
     moments.
   - Skipping the spatial-only cut at history length 1 would act on frame 1 alone. It cannot fix the steady-state loss, which is the
     clamp working as designed on heavy-tailed but real light.
   - On sponza-lamps the second look made the final stage darker (-17%) for less flicker. Not recommended as a media fix.

## 5. Bench changes

- `bench/realtime/session.ts`: `MEDIA_FIREFLY_CLAMP = 0` and `denoiserFor(denoiser, volumes)`.
  - A session whose kernel resolves `volumes` gets `denoiser.diffuse.fireflyClamp = 0`, unless the caller set `fireflyClamp` (shared or
    `diffuse.`).
  - Every media page (`media-realtime`, `media-live`, `realtime-pipeline` on a media scene) gets it. Non-media sessions are byte-identical
    (sponza-lamps check above).
  - To reproduce a pre-change media run, pass `dn=diffuse.fireflyClamp:16`.
- `bench/realtime/denoiser-arg.ts` (+ test): the `dn=` parser shared by `media-realtime` and `realtime-pipeline`.
  - `k:v;k:v`; a `diffuse.` / `specular.` prefix sets one signal.
  - `realtime-pipeline` takes `dn=` now (static / path chains). Before, it had no way to pass SVGF options.
- `bench/pages/media-realtime.ts`: new scene keys `lampfog` (`vol-lamp-fog`) and `smoke` (`vol-cornell-smoke`), both forced + equiangular,
  and a `_firefly_pct` metric per static score.

References used (`refFile=`):
- `20261217T022531Z-media-realtime/1-run/reference-fog-2048spp.pfm`
- `20261217T052203Z-media-realtime/1-run/reference-{lampfog,smoke}-2048spp.pfm`
- `20261217T052340Z-realtime-pipeline/1-run/reference-sponza-lamps-2048spp.pfm`

Logs and scripts: `scratchpad/ffab/` (`q.sh`, `q2.sh`, `summ.py`, `tables.md`, one `.log` per arm).
