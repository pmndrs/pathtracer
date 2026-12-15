# Windows best-effort pass, 2026-12-15 (RTX 3060 Laptop + Intel UHD)

**Conditions.** Not a quiet pass. The maintainer is traveling, and the laptop ran wherever it was. Chrome 158.0.8127.109 stable, D3D12.
The card idled at 64-72 °C between chunks and reached **94-99 °C within a minute of every heavy chunk**. The runner marked trace-timing,
realtime-pipeline and wf-sched-ab **INVALID** ("hot start" or "thermal throttling in 99% of samples"). Open in the background: the Claude app,
ChatGPT, Codex, Discord, Loom, Spotify. A webgpu-ddgi agent ran its own job on the Intel GPU during the first chunk.

**What that means.** Every time below is thermal-throttled and decides nothing. Correctness and quality numbers (relMSE at equal spp,
bias, pass / fail) do not depend on clocks and stand. Queue script: `be-queue.sh` (scratch; one chunk after another, at most 2 min cool-down).

## Timing chunks (all thermal-invalid)

| Chunk | Result | Compare (loaded smoke, 2026-11-19) |
|---|---|---|
| W13b Mrays/s (`trace-timing scene=sponza-white`) | primary 11, bounce 5, shadow 7, AO 11 Mrays/s; GPU at 97 °C at start | bounce 76 (binary) |
| W14 30 fps (`realtime-pipeline` sponza-white / -lamps, ReSTIR off / on) | 5.9 / 5.8 / 5.5 / 5.4 fps (170-187 ms per frame) | 26.6 / 23.1 fps |
| W15a wide BVH rays (`--ab nodeFormat=quantized,cwbvh8` / `bvh4`) | Rounds of ONE arm moved 2-3x between rounds (quantized primary 7-26 Mrays/s); no ratio is readable. cwbvh8 shadow / AO stayed ~1/3 of quantized in both of its rounds, the known D3D12 any-hit gap (X1.i) | — |
| W15b wide BVH megakernel (`matrix.ts`, reports `wide-3060-bin` / `-cw8` / `-bvh4`) | Rows in `competitor.csv`, throttled | — |
| W13c auto policy (`wf-sched-ab`, cornell `pt_rr=3` and sponza-white) | Cornell ms/spp min 7.8 (auto) .. 11.8, med 12.5-19.0, max up to 23.9: 2-3x spread inside one arm. **Correctness held:** `pt-auto` equals its pick per pixel (`max_rel_pixel` 0, no non-finite) | — |

## Quality chunks (valid; their ms/spp columns ran at 63-69 °C and are best effort)

### R5 light grid, equal time (`light-grid-ab.ts`, megakernel, 256 spp, 8 hashed seeds, reference alias 16384 spp) → `r5-grid-3060.md`

| scene | variant | relMSE / alias (equal spp) | relMSE x ms/spp vs alias (best effort) | relBias z |
|---|---|---|---|---|
| many-lights-256 | tree | **0.088** | 0.095 | 1.4 |
| | guide | 0.671 | 0.647 | 0.5 |
| | grid (= grid-k16) | 0.467 | 0.33-0.35 | 0.6 |
| | grid-k4 | 1.150 | 0.900 | -0.7 |
| lights-mix-lamps | tree | 0.683 | 1.096 | 1.5 |
| | guide | 0.963 | 0.961 | 0.5 |
| | grid (k8 / k4 / k16 identical) | 0.798 | 0.80-1.05 | 0.3 |

Every variant is unbiased (|z| <= 1.5). The equal-spp ratios repeat the Mac's (tree 0.12 / guide 0.56 on many-lights-256 at 4096 spp).
`many-lamps-interior` was left out: ~60 ms/spp, it does not fit a best-effort window.

### P4.2f secondary RIS (`light-grid-ab.ts`, 64 spp, 8 hashed seeds) → `p42f-ris-3060.md`

| scene | variant | relMSE / alias | relMSE x ms/spp vs alias (best effort) | relBias z |
|---|---|---|---|---|
| many-lights-256 | M 4 | 0.407 | 0.577 | 0.6 |
| | M 8 | 0.309 | 0.427 | 0.1 |
| | grid + M 4 | **0.227** | **0.312** | -2.4 |
| lights-mix-lamps | M 4 | 0.554 | 0.656 | 0.0 |
| | M 8 | 0.479 | 0.594 | -0.1 |
| | grid + M 4 | **0.386** | **0.307** | -0.6 |

The P4.2f gate (last column below 1 for M 4 or 8 on the many-light scenes) passes on both scenes, best effort. grid + M 4 on many-lights-256
reads z -2.4 (-0.019% +- 0.008%) at 8 seeds: below the 0.1% scale that matters; recheck with 32 seeds before calling it a bias.

## #31 Intel UHD findings 2 and 4 (correctness, `--gpu intel`)

- **bsdf-check:** the same 5 of 18,664 values as on 2026-12-02 (narrow lobes only). Case 2979 (conductor, alpha 0.01): GPU `f` +1.20%, `pdf` +1.21%,
  so `f / pdf` (the throughput weight) agrees with the CPU to 2e-4. The GPU sampled a slightly different direction inside a 0.01-wide lobe and evaluated
  `f` and `pdf` consistently at it: the distribution is the same, only the single values differ (the same class as the VNDF threshold trap on Apple).
  Case 2676 (dielectric, alpha 0.0625): `pdf` -0.75%, `f` within 0.5%. No code change.
- **openpbr-check:** `aniso_frame_mismatch` 27 / 2000, every one 2-3e-5 absolute against a 2e-5 tolerance (GPU `sin` / `cos` of the rotation: Apple
  reads 3.3e-5 for the same functions). `layered_sample_mismatch` 1 (max rel 0.38%). Precision, not a bias. No tolerance was changed.

## #19 volume examples on both GPUs (`scripts/examples-smoke.mjs --gpu`, real Chrome, adapter pinned by LUID)

| example | RTX 3060 | Intel UHD |
|---|---|---|
| cloud | PASS | PASS (6 s) |
| fog | PASS | PASS (14 s) |
| godrays | not judged: Sponza is streamed from the web and the travel network dropped it (`ERR_HTTP2_PROTOCOL_ERROR`) | rendered (canvas not flat, mean 0.092) but the same network errors fail it |

`godrays` needs a rerun on a normal network. Script fixes in this PR: `--use-angle` is `d3d11` on Windows (was always `metal` with `CHROME_PATH`),
`SMOKE_CHROME_ARGS` passes `--use-adapter-luid=<high>,<low>` (the default window gets the iGPU), and the dev server is killed with `taskkill /T`
(the old process-group kill threw on Windows and left vite holding the port, so the next run failed with `--strictPort`).

## #33 WebNN hand-off on the RTX 3060 (`nrc-study webnnReplay=1`, `--repeat 2` ABBA, card at 85-87 °C: best effort)

`webnn_p50_ms`, two runs per arm:

| arm (A vs B) | A | B | Mac (M5 Pro) |
|---|---|---|---|
| `route` export vs cpu | 34.9, 29.5 | **14.0, 14.2** | 44-50 vs 2.8-3.0 |
| `tensors` shared vs chunk | 32.7, 29.0 | **9.5, 10.0** | chunk faster |
| `ctx` type vs device | 29.3, 28.3 | 26.8, 28.0 | same |
| `sync` drain vs none | 29.3, 27.3 | 9.1, 9.0 | none returns garbage on the Mac: not usable |
| `tensors=chunk fold=8`, route export vs cpu | **8.4, 8.0** | 13.0, 14.1 | export 6.1-6.9 |

Same shape as the Mac: export pays per tensor pair, the folded single dispatch is the fastest WebNN route (8 ms), and WGSL inference on the same frame
is ~3 ms (`ms_cache_inference_stage`). **WebNN stays slower than portable WGSL on the 3060; the recommendation does not change.**

## #9 / #72 (DXC compile of media / NanoVDB kernels)

Already measured on 2026-12-02 ([report](../20261202-win/REPORT.md), TASKS V1.8 / VDB-P1.13): media megakernels <= 2.4 s cold, no D3D12 loop-counter
penalty, megakernel stays the media default; NanoVDB megakernels 3.3-4.3 s (W18's 3-10 s band: wavefront on D3D12). Nothing new needed.

## W13a against our own reference

The Mac's pbrt / Mitsuba PFMs are not on this machine, so the gate runs from earlier sessions (reports `p3-gate-3060` and `p3-gate-3060-rr3`) are scored
against OUR OWN 4096 spp render of each scene, a different seed (`pt_seed=91573`, reports `w13a-ownref`, `w13a-ownref-sponza`; copied to
`bench/references/<scene>/pt-megakernel-4096spp.pfm`, git-ignored). Command: `node bench/adapters/baseline.ts --report <r> --ref pt-megakernel` (the
columns still say "Mitsuba"; with `--ref` they mean that reference). What this can and cannot show: time to equal error and noise per spp are measured
properly. Our own rows cannot show a bias by construction (same estimator as the reference). The reference's own noise (about a quarter of a 1024 spp
image's) has no floor correction here. The times are those of the earlier runs (loaded, best effort), not today's throttled ones.

| scene | renderer | time to relMSE 1e-2 | time to relMSE 1e-3 | relMSE at final spp | relBias vs our reference |
|---|---|---|---|---|---|
| cornell (all with roulette, `-rr3`) | pt-megakernel | 269 ms | **0.95 s** | 1.41e-4 @1024 | (0 by construction) |
| | mutracer | 319 ms | 1.4 s | 1.36e-4 @1024 | -0.03% |
| | pt-auto | 664 ms | 2.1 s | 1.41e-4 @1024 | (0) |
| sponza-white (512 spp) | pt-auto | ~2.3 min (extrapolated) | ~29 min | 1.67e-2 | (0) |
| | pt-megakernel | ~2.7 min | ~35 min | 1.67e-2 | (0) |
| | tgpt-megakernel | 4.4 min | ~45 min | 8.61e-3 | -0.04% |
| | mutracer | ~4.3 min | ~66 min | 1.70e-2 | -0.05% |
| | tgpt-wavefront | ~5.1 min | ~56 min | 1.07e-2 | -0.04% |

**Verdict (best effort):** on the 3060 we reach equal error first on both scenes: Cornell 1.5x before mutracer (with matched roulette), Sponza
~1.6-1.9x before tgpt and mutracer. tgpt has half our noise per spp on Sponza (Sobol, deterministic) but costs 3.3x the time per spp. The competitors read
-0.03..-0.05% against our reference, the size of the pbrt / Mitsuba spread. The pbrt / Mitsuba check of our own bias stays open until the Mac PFMs are
copied (nice to have: our renderer already agrees with both on the Mac, P0 / pt-agreement).
