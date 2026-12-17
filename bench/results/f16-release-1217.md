# #27 media chain bias with the released f16 fixes, Windows / D3D12 (2026-12-17)

Machine: RTX 3060 Laptop (and Intel UHD for the store check), Chrome 158 headless, Dawn D3D12, runner `--gpu nvidia --no-lock --load-wait 0`.
The card was hot (69-93 °C, another process at 100% at the start): these are quality numbers only, which do not depend on clocks.

Packages: `denoiser` 2.2.1 from npm (tarball integrity = the lockfile's), put in `node_modules/.pnpm/denoiser@2.2.1_.../` and
`bench/node_modules/denoiser` pointed at it for the runs (locally, not committed; restored to the 2.1.0 sibling link afterwards). `@pmndrs/upscaler` is
0.6.1 from npm already (the bias scenario never runs the upscaler: `media-rig.ts` posts with `upscale: false`).

## 1. D3D12 truncates in BOTH paths (`--page f16-store-check`)

| lane | NVIDIA RTX 3060 | Intel UHD | (Mac / Metal, V905) |
|---|---|---|---|
| `textureStore` f32 -> rgba16float | truncates (only_rtz 0.499, mean -3.42e-4) | truncates (same) | truncates |
| `pack2x16float` | **truncates** (only_rtz 0.499, mean -3.42e-4) | **truncates** | rounds to nearest |
| store of `unpack2x16float(pack2x16float(v))` (the V910-V914 fix, `rn16_4` in the Denoiser, chain emission history, rest accumulator) | truncates (= no-op) | truncates | rounds |
| store of `rn16bits(v)` (integer rounding: `(a + 0xfff + lsb) & ~0x1fff`, new lane of the page) | **rounds** (only_rtne 0.499, mean -1.4e-7) | **rounds** | (not run) |

So every f16 fix released so far (PR #174, denoiser#78 / 2.2.x, upscaler#131 / 0.6.1) is a no-op on Windows / D3D12: they all round through
`pack2x16float`, which itself truncates there (HLSL `f32tof16`). The page now has the `texBits` / `texPack` lanes; logs:
`scratchpad/b27/f16store2-{nvidia,intel}.log`.

## 2. Bias stages, vol-cornell-fog, `media-realtime scenarios=bias auto=1`, 16 hashed seeds x 256 frames, 256x256

Columns as in `v76-media/bias-stages.txt` (percent, +- standard error over seeds; same seeds in every row, so rows are paired: differences between
rows are far tighter than the per-row se). Zero lines: raw -0.06% +-0.03 vs our 2048 spp reference.

| frame | emissionT/emission | restDen/restRaw: 2.1.0 link | 2.2.1 (released) | 2.2.1 + integer rounding (local patch) | 2.2.1, sigmaLuminance 1e5 | patch + sigmaLuminance 1e5 | Mac 2.1-era (v76) |
|---|---|---|---|---|---|---|---|
| 1 | +0.02 +-0.95 | -6.15 | -6.15 +-0.30 | -5.95 | -4.81 | -4.61 | -1.64 |
| 4 | -0.10 +-0.42 | -9.25 | -9.25 +-0.12 | -9.03 | -4.36 | -4.13 | -4.49 |
| 16 | -0.44 +-0.19 | -4.82 | -4.82 +-0.08 | -4.42 | -2.68 | -2.27 | -1.98 |
| 64 | -0.52 +-0.19 | -4.11 | -4.11 +-0.07 | -3.62 | -2.11 | -1.62 | -2.00 |
| 256 | -0.45 +-0.11 | -4.00 | -4.00 +-0.07 | -3.51 | -2.01 | -1.51 | -1.91 |
| denoised/raw f256 | | -2.21 | -2.21 +-0.05 | -1.97 | -1.22 | -0.97 | -1.17 |

- 2.1.0 and 2.2.1 are identical to every printed digit: SVGF already defaulted to `f16Rounding: 'nearest'` in 2.1.0, and the rounding is a no-op here.
- The emission history (bench `chain.ts`, `unpack(pack())`) still truncates on D3D12: -0.45% +-0.11 at frame 256, the Mac's pre-V910 value.
- Integer rounding inside SVGF (a local patch of the 2.2.1 dist: `rn16_4` rounds by bits) recovers 0.5% of the rest plane (-4.00 -> -3.51).
- SVGF's luminance weight off (`dn=sigmaLuminance:100000`) recovers 2.0% (-4.00 -> -2.01). Both together leave **-1.5% of the rest plane
  (-1.0% of the image)** that the Mac did not show (there the same switch gave +0.5%). Its cause is open: not the history rounding, not the luminance
  weight. Frame 1 already reads -6.2% here against -1.6% on the Mac, before any history exists, so the extra loss is in the first frame's spatial
  / variance path, not only in a history; next suspects are other D3D12-only f16 paths or the reprojection filter (bisect SVGF options on D3D12 as in `v76-media/svgf-bisect.txt`).

## 3. Rest-plane accumulator (`rest=1 bk=rest`, 8 seeds x 128 frames, released 2.2.1)

restDen/restRaw: f1 -0.19, f4 +0.06, f16 +0.09, f64 -0.97 +-0.09, f128 -1.29 +-0.03 (denoised/raw f128 -0.61): the V890 drift is back on D3D12,
because `historyStore: 1` rounds with `pack2x16float`. `ro=historyStore:2` gave bit-identical numbers: with 2 the history is rgba32float but
`temporalWgsl(format, round)` still rounds the value to f16 first (`historyStore !== 0`), through the same truncating pack. A real f32 arm needs
`round = historyStore === 1`.

## Suggested fix

Replace `unpack2x16float(pack2x16float(v))` with integer rounding (`rn16bits` in `bench/pages/f16-store-check.ts`) in the Denoiser's `rn16_4`,
the upscaler's history store, `bench/realtime/chain.ts` (emission history) and `bench/realtime/rest-temporal.ts`. It is exact on all four platforms
measured (Metal and SwiftShader would round the already-representable value as before). Values in the f16 subnormal range are rounded by
`round(x * 2^24) / 2^24`; values past 65504 are left to the store.

Logs: `C:\Users\denni\AppData\Local\Temp\claude\7afc14f00a7bc816\4f4191c5-a339-47a4-bfa1-c4a271b18c69\scratchpad\b27\bias-*.log`
(runner runs `bench/results/incoming/20261217T0225..T0258*-media-realtime`, in table order: 022531 2.2.1, 023856 patch, 024542 2.1.0,
025015 rest, 025202 rest historyStore 2, 025353 2.2.1 sigmaLuminance, 025834 patch sigmaLuminance; reference
`20261217T022531Z-media-realtime/1-run/reference-fog-2048spp.pfm`); summary script `bias_table.py` there.
The WDAS cloud scene was not run: its grid (`vdb-wdas-cloud.f32`) is not on this machine.

## 4. After the fix: integer rounding in the bench histories (branch `claude/f16-int-round`, 2026-12-17, RTX 3060, Chrome 157 D3D12, quality only, no lock)

One helper replaces every `unpack2x16float(pack2x16float(v))` rounding in the bench: `f16Round` / `f16Round4` in `bench/realtime/f16-round.ts`
(`F16_ROUND_WGSL`), round to nearest even on the f32 bits: `(a + 0xfff + ((a >> 13) & 1)) & 0xffffe000` for normals, `round(x * 2^24) / 2^24`
below 2^-14, +-inf from 65520 up (exact RNE), NaN / inf passed through. Its TS twin `roundF16Rne` is tested exhaustively in vitest (every f16 grid
point, midpoint and +-1 f32 ulp, both signs; a strided sweep over all f32 bit patterns). Users: chain emission history (`chain.ts`), rest accumulator
(`rest-temporal.ts`; `historyStore: 2` now really stores unrounded f32: `round = historyStore === 1`), and the twin's `roundF16(x, 'rtne')`.
Library kernels: `node bench/size-snapshot.ts` before / after identical (693 files).

`--page f16-store-check` (shipped helper in lane `texBits`), same on `--gpu nvidia` (run 20261217T035619Z) and `--gpu intel` (20261217T035627Z):

| lane | only_rtz | only_rtne | mean_rel_error |
|---|---|---|---|
| tex (plain store) | 0.49887 | 0 | -3.42e-4 |
| pack | 0.49887 | 0 | -3.42e-4 |
| texPack | 0.49887 | 0 | -3.42e-4 |
| texBits (`f16Round`) | 0 | 0.49887 | -1.43e-7 |

New edge rows (64 values: ties, subnormal ties, 65504 / 65519 / 65520 / 65536 / 1e5 / f32 max / inf, zeros, f32 subnormals, NaNs, both signs):
`edge_mismatch` 0 (WGSL vs twin, bit for bit) and `edge_zero_sign` 0 on both GPUs. D3D12's own store and pack SATURATE overflow to 65504 (0x7bff),
the helper gives inf (0x7c00), as Metal's pack does; pack turns NaN into 0x7fff, the store keeps a NaN.

Bias scans (vol-cornell-fog, hashed seeds, as section 2/3; percent +- se). Denoiser for every column: the bench's 2.1.0 link
(`.claude/worktrees/Denoiser/packages/denoiser`, checked before and after each run). The first `rest` run (040333Z) overlapped another agent's
temporary re-point of that link to a patched build; its rerun (040816Z, link verified) gave identical numbers to every digit (the rest arm
does not go through SVGF's rest path), so either may be quoted.

| frame | emissionT/emission before (2.1.0, 024542Z) | after (035801Z) | rest accumulator restDen/restRaw before (historyStore 1, 025015Z) | after, historyStore 1 (040816Z) | after, historyStore 2 (040522Z) |
|---|---|---|---|---|---|
| 1 | +0.02 +-0.95 | +0.02 +-0.95 | -0.19 | -0.09 +-0.50 | -0.09 +-0.50 |
| 4 | -0.10 +-0.42 | -0.04 +-0.42 | +0.06 | +0.23 +-0.16 | +0.23 +-0.16 |
| 8 | -0.33 | -0.19 +-0.28 | | | |
| 16 | -0.44 +-0.19 | -0.19 +-0.19 | +0.09 | +0.47 +-0.08 | +0.47 +-0.08 |
| 32 | -0.42 | -0.11 +-0.18 | | | |
| 64 | -0.52 +-0.19 | -0.19 +-0.19 | -0.97 +-0.09 | +0.16 +-0.09 | +0.16 +-0.09 |
| 128 | -0.31 | +0.02 +-0.14 | -1.29 +-0.03 | +0.30 +-0.03 | +0.30 +-0.03 |
| 256 | -0.45 +-0.11 | -0.11 +-0.11 | | | |

- Emission history: -0.45% -> -0.11% +-0.11 at frame 256 (zero within one se), as V910 did on the Mac.
- Rest accumulator: the D3D12 drift is gone (f128 -1.29% -> +0.30% +-0.03). The remaining +0.3% is the geometry blur on top of the history
  (the Mac read +0.26% for it, V905). historyStore 2 now differs from 1 (f128 0.30006% vs 0.30024%: a real f32 history), and both agree, so 16-bit
  integer-rounded storage costs nothing measurable.
- Unchanged, not part of this fix: SVGF's rest plane (restDen/restRaw f256 -4.00%, denoised/raw -2.21% -> -2.04% +-0.05 with the emission fix);
  the -1.5% D3D12 SVGF first-frame bias of section 2 stays open (Denoiser side).

Logs: `C:\Users\denni\AppData\Local\Temp\claude\7afc14f00a7bc816\4f4191c5-a339-47a4-bfa1-c4a271b18c69\scratchpad\f16pt\bias-{split,rest,rest2,rest-f32}.log`.
