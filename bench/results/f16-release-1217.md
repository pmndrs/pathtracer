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
