# Windows quiet session, 2026-12-19 (RTX 3060 Laptop, Chrome stable, D3D12)

Best effort. Every run is `Timing INVALID: thermal throttling` by the runner's own check (throttle reason 0x20 in 30-76% of loaded samples,
SM clock median under load 900-1500 MHz instead of ~1.9-2.0 GHz). Start conditions were good: card 51-56 °C idle before every run, no foreign
headless Chrome, no other 3D-engine load, each run under the shared gi lock (`bench-lock.ts`, cools before it starts) with 90-120 s pauses.
The laptop was not propped up / fan on turbo; within ~30 s of load it reaches 75-82 °C and the driver slows the SM. These numbers cannot pass
or fail a gate; read them as lower bounds (a cool card would be at most ~1.3-1.7x faster at these clocks).

Branch `origin/main` at 251117f (bvh 0.1.5, denoiser 2.3.0 linked, @pmndrs/upscaler 0.6.2).

## AW1: W13b Mrays/s gate (trace-timing, sponza-white, binary quantized, 1M rays)

| ray class | Mrays/s (median pass) | batch Mrays/s | last valid (2026-12-02) |
|---|---|---|---|
| primary | 237 | 216 | 228 |
| bounce (incoherent) | **108** | 97 | 101 |
| shadow | 160 | 139 | 141-145 |
| AO | 224 | 196 | 206-217 |

SM clock median 1500 MHz, batch spread 1.17-1.28 (thermal drift inside each batch). Bounce reads 108 against the gate of 150: throttling cannot
close a 1.4x gap that the valid 2026-12-02 run (101) already showed. **The P3 incoherent-ray gate is not met on the 3060; it needs a decision
(lower the gate for laptop-class GPUs, or count it as met through the wavefront / hardware RT later), not another run.**

## CW: CWBVH8 vs binary with bvh 0.1.5 (X1.i, #30)

trace-timing sponza-white, `nodeFormat=quantized` vs `cwbvh8`, ABBA (four runs), each pair taken at matched clocks.

| ray class | pair 1 (1140-1160 MHz) cwbvh8 / binary | pair 2 (900 MHz) cwbvh8 / binary | before the fix (2026-12-02 / 12-15) |
|---|---|---|---|
| primary | 0.96 | 0.91 | 0.86-0.91 |
| bounce | 0.98 | 0.91 | 0.87-0.90 |
| shadow | **1.05** | **0.95** | 0.36-0.53 |
| AO | **1.11** | **1.01** | 0.28-0.41 |

Raw Mrays/s (primary / bounce / shadow / AO): binary 203 / 93 / 138 / 192 and 168 / 78 / 117 / 161; cwbvh8 196 / 91 / 144 / 213 and 152 / 71 / 111 / 163.
**The D3D12 any-hit collapse is gone**: bvh 0.1.5's fix (pmndrs/bvh#34) takes CWBVH8 shadow / AO from 0.3-0.5x to 0.95-1.11x of binary on the
3060, matching bvh's own ~0.9x measurement. Primary and bounce stay 0.91-0.98x. So on this GPU CWBVH8 is about level with binary, not faster:
no reason here to make it the D3D12 default, but no reason to keep it out either (the M5 Pro favours it, D33). Ratios from throttled pairs; the
order effect (pair 2 ran hotter) is common to both arms of a pair.

## AW2: W14 30 fps (realtime-pipeline timing, 960x540 -> 1080p chain, megakernel, realtime preset)

| scene | NEE fps | ReSTIR fps | last valid (2026-12-02) |
|---|---|---|---|
| sponza-white | **36.5** (27.4 ms) | 29.7 (33.7 ms) | 31.7 / 27.3 |
| sponza-lamps | 24.9 (40.2 ms) | 18.3 (54.7 ms) | 29.6 / 25.5 |

Trace is most of the frame (sponza-white 21 / 28 ms, sponza-lamps 23 / 41 ms); pack 1.6, denoise + composite 2.6-4.9, upscale 1.2-1.8 ms.
SM clock median 1125 MHz, power limit in 69% of samples. sponza-white NEE clears 30 fps even throttled; the lamp scene's frame (40 ms NEE)
is well above its trace (23 ms), so the extra time sits outside the trace stage (min-max frame 37-40 ms): to check on a cool card before reading
it as a regression against 12-02.

## AW3: N11 the NRC chain on the 3060 (nrc-pipeline-study static, headed, sponza-white 960x540)

| stage | ms |
|---|---|
| plain 1 spp | 43.8 |
| cache frame (render + NRC) | 55.1 |
| pack | 5.0 |
| denoise + composite | 2.1 |
| upscale | 5.4 |
| **plain arm / NRC arm per frame** | **56.3 / 67.6** |

SM clock median 1430 MHz. The chain is 3.4-4x over 16.7 ms; throttling explains at most ~1.4x of it. **The chain does not fit 16.7 ms on the
3060** (the 12-16 best effort read 66 ms). Quality at frame 8 (own 4096 spp reference): final relMSE plain 0.041 / NRC 0.031 (1.32x), bias -5.5% / -2.8%.

## Not run

- AW4 (competitors): needs the Mac's `bench/references/**` PFMs.
- Capsaicin timing (P0.31a): optional since #203.

## AW4: W13a competitors, scored against Capsaicin (afternoon)

Reference: Capsaicin v1.3 reference path tracer with the Lambert patch (`capsaicin-lambert`, #197 / #202: matches pbrt and Mitsuba),
4096 spp on both scenes (Cornell from the Capsaicin worktree, Sponza rendered here in 84 s). The Mac's pbrt / Mitsuba PFMs are not on this
machine. With one reference renderer there is no reference-noise floor (`floor 0`, "floor-corrected" columns empty); the Capsaicin images carry
their own 4096 spp noise. Command as in QUIET-PASS AW4 (`--name p3-gate-3060-caps`, `--load-wait 30`), each scene under the gi lock;
`node bench/adapters/baseline.ts --report p3-gate-3060-caps --ref capsaicin-lambert` (full table: `aw4-baseline.md`; its column header says
"Mitsuba" for whatever `--ref` is).

The card throttled much harder than in the morning: SM median under load 472 MHz on Cornell and 390 MHz on Sponza (D48: these are the results,
but they are 3-5x slower than this morning's clocks, so compare renderers with each other, not with earlier tables).

| scene | renderer | ms/spp | time to relMSE 1e-2 | time to relMSE 1e-3 | mean vs Capsaicin |
|---|---|---|---|---|---|
| cornell | tgpt-wavefront | 46.9 | 304 ms | 5.5 s | 1.0000 |
| cornell | tgpt-megakernel | 34.8 | 583 ms | 4.8 s | 0.9999 |
| cornell | mutracer | 13.1 | 216 ms | **1.1 s** | 0.9994 |
| cornell | pt-auto | 34.3 | 561 ms | 1.8 s | 0.9999 |
| cornell | pt-megakernel | 56.0 | 464 ms | 1.9 s | 0.9999 |
| sponza-white | tgpt-wavefront (1 of 3 runs) | 602 | 5.0 min | ~47.5 min (extrap.) | 1.0003 |
| sponza-white | tgpt-megakernel | - | all 3 runs hit the 600 s page timeout | - | - |
| sponza-white | mutracer | 337 | ~5.9 min | ~106 min (extrap.) | 1.0001 |
| sponza-white | pt-auto | 215 | **~2.8 min** | **~41 min** (extrap.) | 1.0008 |
| sponza-white | pt-megakernel | 246 | ~3.4 min | ~53 min (extrap.) | 1.0008 |

- **Sponza: ours is first.** `pt-auto` reaches relMSE 1e-2 2.1x sooner than mutracer and 1.8x sooner than tgpt-wavefront, and 1e-3 (extrapolated)
  2.6x / 1.15x sooner. tgpt-megakernel did not finish a single run inside the runner's 10 min page limit at 390 MHz.
- **Cornell: mutracer is first** at 1e-3 (1.1 s vs ours 1.8 s), as on 2026-12-15. Ours runs WITHOUT Russian roulette on Tier 0 (32 bounces, mean
  path 5.7 vertices) while mutracer always uses it (CLAUDE.md trap, P0.31 timing); that per-sample cost difference is most of the gap. Ours has
  the lowest error per sample (relMSE 7.1e-5 at 1024 spp vs 1.4e-4 for mutracer and tgpt). The P3 gate ("faster time-to-equal-quality than every
  web competitor on every Tier 2 scene") is about Sponza, where it holds on the 3060.
- Every renderer's mean agrees with Capsaicin to 0.1% (Sponza block means within 2.6-4.8%: reference noise), so the reference is fit to score.
