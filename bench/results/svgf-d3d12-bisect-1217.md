# #27: why SVGF's rest plane reads darker on Windows than on the Mac (2026-12-17)

Question: on `vol-cornell-fog` (`media-realtime scenarios=bias auto=1`, 16 hashed seeds x 256 frames, 256x256) the SVGF rest plane against
its unfiltered mean read -6.15% at frame 1 and -4.00% at frame 256 on D3D12, against -1.64% / -1.91% on the Mac (`v76-media/bias-stages.txt`).
After integer rounding (-0.5%) and with the luminance weight off (-2.0%), about 1.5% was unexplained (`f16-release-1217.md` section 2).

**Answer: there is no D3D12 bug. The gap is the Denoiser VERSION.** The Denoiser commit 95cef08 (2026-12-01, "Diffuse defaults:
fireflyClamp 16 and antiLagNoiseFloor 8") changed two diffuse defaults. The Windows bench links a Denoiser with that commit (2.1.0, c3e40b9),
and so do the 2.2.x releases. The Mac v76 run (2026-12-11) behaves exactly like a Denoiser WITHOUT it. Its output on Windows matches the Mac
table at every frame when the old defaults are set (`dn=fireflyClamp:0;antiLagNoiseFloor:2`) and the f16 values are rounded with integers
(den-f16-int, pmndrs/denoiser#91). The rest of the gap is the f16 truncation that #91 fixes.

Machine: RTX 3060 Laptop + Intel UHD, Chrome 158 headless (D3D12), dawn.node `webgpu` (Vulkan, NVIDIA 592.00). Quality numbers only, run
with `--no-lock --load-wait 0`. GPU at 63-86 °C, shared with Chrome / Cursor / Camera Hub.
Reference: `20261217T022531Z-media-realtime/1-run/reference-fog-2048spp.pfm`. Columns are percent of the stage's own unfiltered mean, as in
v76 (restDen/restRaw).

## 1. Frame-1 bisect (8 hashed seeds x 4 frames, zero lines over those frames; restDen/restRaw, ± se)

| arm (`dn=`) | D3D12 NVIDIA | D3D12 Intel | Vulkan NVIDIA (dawn.node) | Mac v76 |
|---|---|---|---|---|
| default | f1 -5.91 ±0.39, f4 -9.18 | -5.91, -9.21 | -5.91, -9.18 | f1 -1.64, f4 -4.49 (16 x 256) |
| `atrousIterations:0` | -5.22, -7.81 | -5.22, -7.85 | | -0.28, -2.86 (8 x 64) |
| `fireflyClamp:0` | **-1.55**, -5.94 | -1.55, -5.97 | -1.55, -5.94 | |
| `atrousIterations:0;fireflyClamp:0` | **-0.24**, -3.66 | -0.24, -3.69 | -0.24, -3.66 | |
| `sigmaLuminance:100000` | -4.56, -4.36 | | | +0.58, +0.79 |
| `f16Rounding:store` | -5.91, -9.18 (= default) | | | |
| `antiLag:off` | -5.91, -9.19 (= default) | | | -1.46, -5.82 |

- The extra frame-1 loss is the despike pre-pass (`fireflyClamp`, default 16 for diffuse since 95cef08). At frame 1 there is no history, so
  its limit comes only from the 5x5 neighbourhood. On the 1-spp multiple scattering of the fog, it cuts 4.4% of the rest plane.
- Turning it off gives the Mac's frame-1 numbers: -1.55 against -1.64, and with no a-trous -0.24 against -0.28.
- The three backends (two vendors, two APIs) agree to 0.03. So the clamp gives the same result everywhere, and the change is not specific to
  D3D12 or NVIDIA.
- On the Mac, `antiLag:off` moved frames 1-4. Here it changes nothing, because the default noise floor of 8 (also from 95cef08) keeps the
  anti-lag quiet on noise. This is a second sign that the Mac ran a Denoiser from before 95cef08.
- SwiftShader (Chrome `--use-webgpu-adapter=swiftshader`) did reach the adapter. However, one seed and one frame had not finished after
  15 minutes, so it was stopped. Vulkan already separates the API from the vendor.

## 2. Full table (16 hashed seeds x 256 frames, D3D12 NVIDIA; restDen/restRaw %, se 0.05-0.4)

| frame | Mac v76 | 2.1.0 link, default (`f16-release` §2) | 2.1.0 link + old defaults | #91 int rounding + old defaults | #91, default | #91, `fireflyClamp:0` |
|---|---|---|---|---|---|---|
| 1 | -1.64 | -6.15 | -1.86 | **-1.66** | -5.95 | -1.66 |
| 2 | -1.49 | | -1.75 | **-1.51** | -6.15 | -1.92 |
| 4 | -4.49 | -9.25 | -4.89 | **-4.62** | -9.03 | -5.77 |
| 8 | -3.27 | | -3.58 | **-3.29** | -6.08 | -2.94 |
| 16 | -1.98 | -4.82 | -2.40 | **-2.03** | -4.42 | -1.43 |
| 32 | -1.87 | | -2.29 | **-1.89** | -3.69 | -1.16 |
| 64 | -2.00 | -4.11 | -2.42 | **-2.02** | -3.62 | -1.22 |
| 128 | -1.91 | | -2.35 | **-1.95** | -3.55 | -1.14 |
| 256 | -1.91 | -4.00 | -2.34 | **-1.94** | -3.51 | -1.11 |
| denoised/raw f256 | -1.17 | -2.21 | -1.22 | -1.02 | -1.80 | -0.61 |

Old defaults = `dn=fireflyClamp:0;antiLagNoiseFloor:2`. The flat `dn` sets the specular noise floor to 2 as well (its default is 1); the fog's
specular plane is nearly empty. Runs: `20261217T044228Z` (2.1.0 + old), `044721Z` (#91 + old), `045226Z` (#91 default), `045720Z` (#91
`fireflyClamp:0`), all `-media-realtime`. The emission history reads -0.11 ±0.11 at f256, down from -0.45: the bench's own integer rounding
(#190) is in this branch.

How the -4.00% (2.1.0 link, default) at frame 256 breaks down on D3D12:
- f16 truncation, fixed by #91: 0.4-0.5%.
- `fireflyClamp` 16: **2.4%** (#91 default -3.51 against #91 no clamp -1.11).
- `antiLagNoiseFloor` 8 against 2: the new default is 0.8% BETTER (-1.11 against -1.94). It drops less history on noise.
- What is left (-1.1% of the rest plane, -0.6% of the image) is SVGF's luminance edge-stopping, which v76 already measured on the Mac.

## 3. Conclusion

- **Culprit**: the despike pre-pass `fireflyClamp` (svgf `despikePass`, written to rgba16float `despiked input`), on by default for diffuse
  since denoiser 95cef08.
  - Its limit is mean + 16 standard deviations of the 5x5 neighbourhood. Where there is history (length 4 or more), it also uses the 3x3
    reprojected moments.
  - The rare bright samples of multiple scattering in fog are real light, not spikes. Cutting them removes 4.4% of the rest plane at frame 1
    and 2.4% at frame 256.
  - It behaves the same on D3D12, Vulkan, NVIDIA and Intel. Confidence: high (identical numbers on three backends, and a full 9-row match to
    the Mac table once it and the noise floor are reverted).
- The inference that the Mac v76 run used a Denoiser from before 95cef08 rests on that match and on the `antiLag:off` behaviour. Nobody has
  read the Mac checkout's commit. A Mac rerun with the current Denoiser should read about -6% at frame 1. That one run would confirm it.
- **No D3D12 fix is needed beyond #91.** No Denoiser PR was opened. Changing the clamp would change Denoiser behaviour on every platform, and
  the maintainer set that default for 1-spp surface flashes (JITTER-NATIVE-BENCH "Flashes").
- Options for the media chain (a decision for the maintainer):
  - (a) Have the bench chain pass `fireflyClamp: 0` for media scenes. The cost is the flashes the clamp was added for. On fog, judge it by
    `media-realtime` relMSE / FLIP.
  - (b) Raise k for media scenes, for example 64.
  - (c) Have the Denoiser use the temporal estimate only (no spatial-only cut at history length 1).

  A/B to settle it: `media-realtime scenarios=bias,static dn=fireflyClamp:<0|16|64>` with #91, comparing bias at f1 / f16 / f256 against
  relMSE and FLIP.

## Side change

`--dawn vulkan` could not load the media pages, because Node's type stripping rejects TS parameter properties. These were converted to plain
fields in `bench/realtime/arms.ts` (3), `boil.ts` and `confidence.ts`, and in `rest-temporal.ts`. `pnpm typecheck` passes.
