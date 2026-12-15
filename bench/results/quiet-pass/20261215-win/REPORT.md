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

## Second pass after a clean reboot (12:47-14:05 JST)

Conditions: on AC, card idle at 59-62 °C before every run (the queue waits for <= 60 °C), at 81-89 °C within one to two minutes of load in every run, SW thermal slowdown active (power cap not),
SM median 490-900 MHz under load. Background apps ChatGPT / Codex / Discord / Loom were open until 12:58 (ChatGPT, Codex and Discord closed from W15b on; Loom stayed); turbo fan mode and a propped-up
chassis from ~13:35 (W13c Sponza on). Every timing row is still marked thermal INVALID by the runner: **best effort**, paired ratios inside one page or one round only.

| Chunk | Result (best effort) |
|---|---|
| W13b `trace-timing scene=sponza-white` | primary / bounce / shadow / AO 219 / 99 / 140 / 208 Mrays/s (passes method) |
| W14 `realtime-pipeline scenarios=timing` | sponza-white NEE 25.2 fps, ReSTIR 15.8; sponza-lamps 15.5 / 12.5 (cool-machine reference 26.6) |
| W15a `trace-timing --ab nodeFormat=quantized,X --repeat 3` (batch, B/A Mrays/s) | cwbvh8: primary 0.82, bounce 0.86, **shadow 0.53, AO 0.41**; bvh4: 0.96 / 0.91 / 1.07 / 1.07 |
| W15b megakernel 256 spp, `--repeat 3 --interleave`, ms/spp vs binary (per round) | Cornell cwbvh8 0.67-0.73, bvh4 0.89-0.91; Sponza cwbvh8 1.01-1.03, bvh4 0.96-1.02 |
| W13c `wf-sched-ab` 5 renderers, 5 rounds | Sponza: megakernel / auto 1.22-1.29, wavefront / auto 0.99-1.15; Cornell (pt_rr=3): all arms within the round spread. `max_rel_pixel` 0 for every arm |

W15a and W15b repeat the 2026-12-02 numbers: binary stays the D3D12 default; bvh4 is about level here.

### #30: is the CWBVH8 any-hit slowdown DXC's handling of an early return? No.

`trace-timing` gained a page-only `tweak=anyflag` (rewrites the `return true` inside `bvhTrianglesAny` / `bvhMeshAny` as a flag + `break`, through the new internal `RtBatchTracer` option
`wgslTransform`) and `anyHitOrder=`; results carry an FNV checksum (`resultsChecksum`). sponza-white, cwbvh8, batch timing, 3 ABBA pairs, B/A Mrays/s:

| A/B | primary | bounce | shadow | AO |
|---|---|---|---|---|
| `tweak=none,anyflag` | 1.13 | 1.00 | 1.05 | 1.03 |
| `anyHitOrder=far,near` | 0.98 | 1.00 | 1.26 | 1.00 |
| control: binary quantized absolute | 147-173 | 62-70 | 78-90 | 117-127 |

cwbvh8 shadow / AO stay at 38-40 / 45-47 Mrays/s against 78-90 / 117-127 for binary, whatever the variant. Checksums are bit-identical across all arms (and cwbvh8's shadow / AO answers equal binary's), so the
rewrite is a faithful one. The early return is not the cause; next suspects for the bvh side: the module-scope stack array (`bvhMeshStackAny`) and register pressure of the 5-vec4 node decode inside the
any-hit kernel (compare the DXIL of the two kernels' loop bodies, `dump_shaders`).

### #31 finding 3: a vertex tie rule for `rc-interval-check`

`sameOrTie` now also accepts a tie when the two hits' f32 t differ by up to `vertexUlp` ulps (default 1, page arg; `vertexUlp=0` is the old rule) AND one of them is on an edge or vertex.
Interior hits still need bit-equal t. Intel UHD: `vertexUlp=0` 4 exact failures, `vertexUlp=1` 3 (edges#231, the 1-ulp corner, is a tie now); RTX 3060 passes with 1. The three left are ONE ray
(cornell `edges#608`, three interval forms): floor interior at t 0.27108198 expected, the box corner standing on the floor (bary 2.3e-8, 1.0) at 0.27108204 returned, 2 ulps. That is finding 1's
Intel edge-function precision showing at a shared point; see below for `vertexUlp=2`.

`vertexUlp=2`: Intel UHD **PASS** (0 exact failures), RTX 3060 PASS. Suggestion for the maintainer (the interval contract's call, so the default stays 1): accept 2 ulps on a shared edge or vertex.
Pro: both are mathematically the same point, the t differ only by two plane solves' rounding, and interior hits keep the bit-exact rule. Con: it would also hide a real boundary slip of 1-2 ulps on an edge,
which `rtClosestInterval`'s `(t0, t1]` exactness promises not to have. The A/B that settles it is the one above (`vertexUlp=0|1|2` on both GPUs).

### #62 N7a on Windows: hash grid continuation on a miss (`nrc-study model=hash infer=tiled ref=ours scenario=unseen res=320x180 warm=64 --ab hgContinue=0,1 --repeat 3`)

Median of 3 ABBA runs (image numbers are clock-independent; the frame time is best effort, card at 85-89 °C). `infer=tiled` is needed on Windows (the page defaults to `sgm`), `ref=ours` because the Mitsuba PFMs are not here.

| | hgContinue 0 | 1 | 1 / 0 |
|---|---|---|---|
| cold start relBias t1 / t2 / t4 / t8 | -31.5% / -14.1% / -11.7% / -3.4% | +0.6% / -2.9% / -5.9% / -1.6% | bias 2-50x smaller |
| cold start relMSE t1 / t2 / t4 / t16 | 5.41 / 5.26 / 5.70 / 5.86 | 14.7 / 8.43 / 6.96 / 5.95 | 2.7 / 1.6 / 1.2 / 1.0 |
| steady relMSE / relBias | 5.78 / +0.98% | 5.81 / +1.27% | 1.005 |
| after a cut (t1 .. t64) relMSE | | | 1.06 .. 1.00 |
| cache frame ms (best effort) | 5.9 | 5.2 | 0.88 |

Continuing a path past an empty cell removes most of the cold-start darkening, at the cost of the first frames' noise (the continued paths are plain path tracing); from ~16 frames on the two arms are
level. Same shape as the Mac (nrc-experiments.md phase 1); the Windows arm of N7a is done. Spread termination (N-H6) was not run here.

## Overnight (14:05-14:25 JST): #19, #62 N-H6, #30 shader dumps

### #19 god rays from a local mirror

`node scripts/mirror-assets.mjs Sponza/glTF` copies the pinned Khronos files (71 files) to `.cache/assets-mirror/Models/`; `examples-smoke.mjs --assets .cache/assets-mirror/Models` serves them on a
localhost port and adds `?assets=` (the examples accept only a localhost base). godrays: **PASS** on the RTX 3060 (11 s) and the Intel UHD (10 s), where the streamed runs took 190 s and failed on
`ERR_HTTP2_PROTOCOL_ERROR`. With cloud and fog from the first pass, all three V6 examples run on both GPUs: #19 closed.

### #62 N-H6 spread termination on the RTX 3060 (the Mac's commands from NRC-ADAPTIVE.md, `--gpu nvidia`)

`nrc-check --ab check=spread,mirror`: PASS (spread: 1024 rough display queries, 0 on delta; mirror: `max_error` 0). `nrc-study scene=sponza-glossy res=320x180 ref=ours refSpp=1024 scenario=static
--ab termination=fixed,spread --repeat 2` (image numbers are clock-independent; the frame times are best effort, card 82-84 °C):

| spread / fixed | hash grid (hgContinue=1) | MLP (tiled f16) |
|---|---|---|
| relMSE f256 whole / glossy (warm) | 0.98 / 0.94 | 0.89 / 0.82 |
| relMSE f1 glossy (warm) | 1.26 | 1.29 |
| relBias f256 (warm) | -0.48% -> -0.54% | -0.62% -> -1.11% |
| cache frame ms | 3.55 -> 4.85 | 7.45 -> 7.95 |

Same picture as the Mac on error (MLP glossy -18% at 256 frames there -9%), not on time: spread costs frame time here (+7% MLP, +37% hash, best effort) where it saved some on the Mac. The bias doubling on the
MLP arm at f256 is new and worth a seed check before spread becomes a default.

### #30 cause found: a three-level loop exit in the CWBVH8 any-hit walk

A DXIL loop analysis of the dumped kernels (`dump_shaders`) found one shape only the cwbvh8 any-hit kernel has: a hit jumps from the triangle loop (depth 3) straight to the function's exit, across
the mesh and top-level loops. `trace-timing tweak=anymask` removes every early exit (a hit zeroes the loop state; each loop ends through its own exit; flags returned after). sponza-white, ABBA x 3,
batch, B/A Mrays/s, result checksums bit-identical in every pair:

| A/B | primary | bounce | shadow | AO |
|---|---|---|---|---|
| cwbvh8 `tweak=none,anymask` | 1.03 | 1.12 | **2.54** | **3.01** |
| binary `tweak=none,anymask` | 1.17 | 1.05 | 0.99 | 0.99 |
| both rewritten, `nodeFormat=quantized,cwbvh8` | 0.91 | 0.90 | 1.05 | 1.07 |

The earlier flag + `break` rewrite kept the shape: DXC threaded the flags back into the direct edge (the DXIL still exits the depth-3 loop to depth 0), hence its 1.03-1.05x. Evidence, the
suggested bvh patch and the tables: `docs/internal/issue-30-anyhit-exit-d3d12.md`. The fix is bvh's to ship; with it, CWBVH8 is about level with binary on D3D12 (as on Vulkan) and the default question
becomes the M5 / Bistro one again.

### #62 N-H6 seed check (6 hashed seeds, MLP tiled arm, same command plus `seed=<s>`, `--ab termination=fixed,spread --repeat 1`)

spread / fixed per seed, cold start at frame 256: relMSE 0.87-0.91 (mean 0.89), glossy 0.78-0.83 (0.80), glossy at frame 1 1.22 in every seed. relBias at f256: fixed -0.50..-1.01%
(mean -0.79%), spread -1.24..-1.47% (mean -1.38%). Spread is more negative in all 6 seeds (paired difference -0.30..-0.86 points, mean -0.59, about 6 standard errors), so the deeper bias is
real, not noise. Warm start: relMSE 0.80-1.01 (0.92), glossy 0.72-1.03 (0.86), biases +-3% with no consistent sign. Caveat: the plain arm reads exactly -0.23% in every seed, so `seed` moves the
cache (network init, training) but not the path sampler's stream: these are 6 cache realisations on one noise realisation of the frames.

### bvh fix for #30 (pmndrs/bvh#34)

The text rewrite (`tweak=anymask`) as a bvh change. bvh main's #31 (flag + `break`) is the form DXC folds back. With the branch linked in place of 0.1.1, `trace-timing scene=sponza-white --ab
nodeFormat=quantized,cwbvh8 --repeat 3`: cwbvh8 / binary primary 0.80, bounce 0.77, shadow 0.90, AO 0.93 (0.1.1 in the same session: about 0.63 / 0.60 / 0.33 / 0.26; card 80-90 °C, best effort).
cwbvh8 checksums are bit-identical to 0.1.1, and bvh's `trace-oracle` GPU page passes on the 3060.
