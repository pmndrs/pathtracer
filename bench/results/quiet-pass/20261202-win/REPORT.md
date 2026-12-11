# Windows / RTX 3060 queue, 2026-12-02

RTX 3060 Laptop (driver 592.00), Chrome 157.0.8103.79 headless, D3D12 / DXC. All runs `--gpu nvidia`, one at a time, after the D3D12 correctness sweep.

**Conditions: best effort, not a quiet pass.** ChatGPT, Discord, Loom, Edge and the Claude app were open. There was no other headless Chrome: the queue waited for one from another session. CPU load1 was 1-6, and the card was 48-54 C at each start.

**Thermal:** the runner's `nvidia-smi` note marks w15a, w13c and the Sponza half of w15b `thermal INVALID`. The software thermal slowdown (reason 0x20, CLAUDE.md Windows trap) appears within minutes. Treat those ratios as provisional.

Script: `quiet-queue.sh` (session scratch). Commands are the QUIET-PASS "Windows / RTX 3060 queue" rows plus WINDOWS-HANDOFF W18 and VDB-P1.13. Run directories are under `bench/results/incoming/` (git-ignored).

## Verdicts (the maintainer decides; suggestions only)

| Item | Result | Suggestion |
|---|---|---|
| W10 / D26 (kernel size) | Cold DXC compile is driven by features, not bytes (r = 0.52 over 70 variants). `readable` (58.4 KB unminified) takes 0.94 s, the same as `plain` (40.6 KB, 0.95 s). `pbr-stochastic-fuzz` (52.9 KB) takes **13.6 s**, `pbr-albedo-fuzz-thinFilm` 7.7 s, `spectral-pbr-stochastic` 4.3 s, coated metal 3.5-4.1 s, `pbr-stochastic` 3.4 s and `pbr-albedo` 1.5 s. The worst / `plain` ratio is 14x, against 2.3x on the M5. Repeats are flat (repeat 1 / rest 0.98-1.2), warm is 2-11 ms, and the comment-only nonce gives no cache answer. | The 50 KB byte rule does not describe D3D12. Fuzz with the stochastic walk, and fuzz with thin film, are over 5 s and should be specialised kernels or go to the wavefront on D3D12. `ptwfAutoPolicy` could key on features (fuzz, stochastic layering, coated metal) instead of `kernelBytes`. **2026-12-11: done (D38),** next row. |
| D38 (wavefront vs megakernel compile, 2026-12-11, best effort) | Megakernel / wavefront shade kernel, cold DXC compile, median of 3, RTX 3060, Chrome 158: plain layered (albedo) 2.1 / 1.2-1.3 s, + fuzz 5.4 / 3.7, + thin film 4.7 / 2.5, + fuzz + thin film 11.9 / 8.7, + coated metals 4.7 / 3.8, stochastic walk 4.6 / 3.9, stochastic + fuzz 18.4 / 12.9-15.1 (walk depth 8-64 does not matter). The other wavefront kernels add ~0.3 s. | The wavefront cuts compile 1.2-1.9x; it does not remove the stall. `ptwfAutoPolicy` now takes `materials` and routes these features to the plain wavefront (D38); the cost itself is TASKS W10b. |
| V1.8 (media on DXC) | Megakernel: `vol-grid-brick-decomp` (49.6 KB) 2.05 s, worst media `vol-grid-equi-march4` 2.39 s, `plain` 0.95 s. The ratios to `plain` match the Mac (decomp 2.2x). Wavefront: the heaviest full set (`wf-vol-grid-brick-decomp`) is ~1.3 s in all. Runtime (`wf-p5-check`, 64 spp, 5 rounds, relpx <= 1.1e-6): wf / mk is 1.79 / 1.16 (plain / inline) on vol-cornell-smoke, 3.86 / 1.62 on vol-grid-cloud and 2.91 / 1.32 on vol-milk-sphere. The megakernel is faster, so there is no D3D12 loop-counter penalty. | Under 3 s, and faster per sample: the megakernel stays the media default on D3D12 (W18 rule 1). |
| VDB-P1.13 (NanoVDB on DXC) | Megakernel: `vol-grid-nanovdb` (48.9 KB) 3.3 s, `-brick` (52.8 KB) 4.3 s, `-brick-decomp` (53.7 KB) 4.3 s, about 2x the dense-grid kernels. Wavefront: each kernel is at most 0.76 s, and a full set is ~2.2 s. | 3-10 s band: the W18 rule sends nanovdb scenes to the wavefront on D3D12, provided a runtime ratio (not measured here) does not forbid it. |
| W13b (Mrays/s gate) | Bounce (incoherent) 101 Mrays/s, primary 228, shadow 141-145, AO 206-217 (binary quantized, batch method, thermal valid). | Gate (>= 150) not met on the 3060 (it was 76 under load). |
| W14 / P4.5b (30 fps) | sponza-white 31.5 ms (31.7 fps) NEE, 36.7 ms (27.3 fps) ReSTIR; sponza-lamps 33.8 ms (29.6 fps) and 39.3 ms (25.5 fps). Trace is 84-87% of the frame, SVGF + upscale ~2.7 ms (thermal valid). | Only sponza-white without ReSTIR meets 30 fps. The trace kernel is the whole gap. |
| W15 / X1.i (wide BVH) | Rays (thermal INVALID), cwbvh8 / quantized: primary 0.86-0.91, bounce 0.87-0.90, shadow any-hit 0.36-0.38, AO 0.28-0.29. bvh4 / quantized: 0.92-1.20 (about level with binary). Megakernel ms/spp vs binary: Cornell cwbvh8 0.77 / bvh4 0.92 (valid); Sponza cwbvh8 1.11 / bvh4 1.01 (INVALID). | cwbvh8 cannot be the D3D12 default (any-hit 2.6-3.5x slower, closest-hit 10-14% slower). Keep binary quantized on Windows; bvh4 is a wash. |
| W13c (auto policy) | `pt-auto` is the fastest of ours on Cornell and Sponza. On Sponza it ties the plain wavefront (0.997-1.01). The megakernel is 1.44-1.54x slower on Cornell and 1.18x on Sponza. max_rel_pixel <= 3.1e-6 (thermal INVALID). | No per-device note needed. |
| W13a (competitors, run 2026-12-04, `bench/results/reports/p3-gate-3060`) | Median wall time to the final spp, 3 interleaved rounds. Cornell, 1024 spp: mutracer 13.8 s, pt-auto 32.9, tgpt-megakernel 34.3, tgpt-wavefront 42.1, pt-megakernel 48.7. sponza-white, 512 spp: pt-auto 82.2, pt-megakernel 94.6 (2 rounds only), mutracer 125.8, tgpt-wavefront 294, tgpt-megakernel 311. | These are wall times per spp, not time to equal quality: `baseline.ts --report p3-gate-3060` needs the Mac reference PFMs. On Sponza, pt-auto is the fastest per sample, 1.5x mutracer and 3.6x tgpt. On Cornell, mutracer is 2.4x faster than pt-auto per sample. |
| Cornell backend A/B (2026-12-06, 256 spp, 2 rounds, best effort) | pt-megakernel ms/spp, round 2 (warm card): Chrome D3D12 22.8, dawn.node D3D12 23.0, dawn.node Vulkan 22.6, D3D12 `disable_robustness` 23.1, D3D12 SM 6.5 23.0 (round 1, cool card: 18.7 / 19.8 / 23.2 / 23.3 / 23.0). mutracer Chrome 8.3 (it needs a canvas, so it does not run on dawn.node). | The Cornell gap to mutracer (2.75x per spp here, 2.2x on the M5) is NOT a D3D12 / Tint loop-counter or robustness cost: all backends and toggles are within the round-to-round spread. Look at per-sample work (path length, RR, sampler) instead. |
| Cornell gap explained (2026-12-06, 256 spp, 2 rounds, ABBA, best effort) | pt-megakernel ms/spp: roulette off (the scene's reference setting, maxDepth 32) 18.9; `pt_rr=3` 5.6-5.8; `pt_rr=2` 5.9; pt-auto `pt_rr=3` 6.4-6.7; mutracer 7.9-8.7. Mean path length (counters, 16 spp): 5.74 vertices without roulette, 2.42 with `pt_rr=3` (50% of paths end by roulette). Image means agree to 5e-4 (r 0.21275 ours, 0.21265 mutracer). | The Cornell gap is a settings difference, not speed: mutracer always applies Russian roulette from depth 2 (survival = max throughput channel, the same rule as ours), while the Cornell scene turns ours off. With roulette on, our megakernel is about 1.4x FASTER per sample than mutracer. Wall time per spp across renderers is only comparable with matched roulette; for quality use time to equal error. |
| W13a Cornell with roulette (2026-12-06, `bench/results/reports/p3-gate-3060-rr3`, `--extra pt_rr=3`, 1024 spp, 3 interleaved rounds, best effort, start 58 C) | ms/spp per round: pt-megakernel 6.13 / 5.62 / 5.45; mutracer 9.22 / 9.10 / 8.57 (ignores `pt_rr`, always uses roulette); pt-auto 17.55 / 9.90 / 9.59. Means agree to 5e-4. | With matched roulette our megakernel is 1.6x faster per sample than mutracer on Cornell (was 2.4x slower without roulette). pt-auto is now the SLOWEST of the three: its scheduler choice was made for long reference paths, and with short paths the megakernel wins by 1.7x. Suggestion: let the pt-auto policy take roulette (mean path length) into account. Time to equal error still needs the Mac references. |
| pt-auto with roulette (2026-12-06/07, best effort) | In-page ABBA (`wf-sched-ab`, 256 spp, 5 rounds, new `pt_rr` arg), median ms/spp megakernel / pt-auto (inline refill) / plain wavefront: Cornell `pt_rr=2` 6.2 / 5.4 / 7.1; env-sphere `pt_rr=3` 1.67 / 1.63 / 4.5; sponza-white `pt_rr=4` (scene default) 187 / 128 / 147, `pt_rr=2` 93 / 63 / 63 (Cornell `pt_rr=3` ran hot, 71 C: 10.1 / 10.2 / 14.2). Competitor page, Cornell `pt_rr=3` 1024 spp, cool card, 2 rounds: megakernel 5.18-5.35, pt-auto 5.73-5.97 without snapshots, 6.34-6.41 with snapshots 4,16,64,256. | The 1.7x pt-auto loss in `p3-gate-3060-rr3` does NOT reproduce: it was run order / heat (pt-auto ran right after mutracer, 9.6-17.6 ms/spp). With roulette, pt-auto is within 0.87-1.12x of the megakernel on Cornell and env-sphere and 0.68x on Sponza. Snapshots cost the refill scheduler ~10% (each one drains the queue). **Verdict: `ptwfAutoPolicy` needs no roulette rule; unchanged.** |
| P1.4c2a timing (bindless) | table / arrays: `fit` (6 buckets) 1.02 coherent, 1.05 divergent; `many` (20 groups vs arrays merged to 8) 0.63 / 0.76 (thermal valid). | A wash at a few buckets; the table wins when arrays would need merging. |

The subagent's per-chunk tables follow. Its w10 section is the comment-nonce run only; the full W10 table is in TASKS W10.


Machine: RTX 3060 Laptop (driver 592.00), Chrome 157 headless D3D12, `--gpu nvidia`. Every run: load1 ~1-6 (cpu-delta), 0 GPU procs, background apps listed
(ChatGPT, Discord, Loom, Edge, claude), so every row is "best effort", never `loaded`. Start temps 48-54 C. Per-run thermal verdict is given per chunk;
"INVALID thermal" rows are provisional (CLAUDE.md rule). Run dirs: bench/results/incoming/<id>.

### w10-comment (20261201T175618Z-kernel-compile, nonce=comment, repeat 3; verdict no-verdict, 0 loaded samples)
| variant | bytes | cold per repeat ms | warm ms |
|---|---|---|---|
| plain | 41,625 | 958.8 / 678.7 / 622.8 | 2.4 / 4.6 / 2.1 |
| pbr-albedo-fuzz-thinFilm | 55.5 KiB | 8028.7 / 5112.6 / 5108.1 | ~7 |

Cache check: no DXIL/driver cache answers a comment-only change. Repeats 2-3 are not 10-20x faster (that would be ~10 ms); fuzz-thinFilm stays at 5.1 s.
Repeat 1 is 1.4-1.6x slower than repeats 2-3 (first-use warm-up, not a cache). plain at repeats 2-3 (623-679) is 26-32% below the code-nonce plain of v18-mk (915-920): a small partial effect only.
warm (identical text) is 2-7 ms (in-process cache), so cold vs warm is the real cache signal and it is huge.
Side finding: the heaviest PBR variant (fuzz + thinFilm, 55.5 KiB) is 5.1-8.0 s cold on DXC, over the 3 s line of the W18 rule: a candidate for D26 (specialised kernel / wavefront). The full w10-compile table is being rerun.

### v18-mk megakernel compile (20261201T175645Z-kernel-compile, nonce=code, repeat 5; no-verdict)
cold_ms_per_repeat is flat in every row (spread under 5%, one first-repeat outlier +18% on vol-grid-brick-stoch: 2324 vs ~1970): no cache answered. warm 2.2-7.8 ms. Mac = W18 table (plain 207 ms).
| variant | KB (bytes/1000) | cold min / med / max ms | warm | x plain (ours) | x plain (Mac) |
|---|---|---|---|---|---|
| plain | 41.6 | 915 / 920 / 986 | 2.2 | 1.00 | 1.00 |
| vol-homogeneous | 45.3 | 1477 / 1511 / 1526 | 6.3 | 1.64 | 1.36 |
| vol-grid | 46.9 | 1732 / 1745 / 1792 | 4.3 | 1.90 | 1.76 |
| vol-grid-brick | 50.1 | 1985 / 2031 / 2072 | 3.2 | 2.21 | 2.14 |
| vol-grid-stoch | 46.7 | 1652 / 1709 / 1739 | 6.2 | 1.86 | - |
| vol-grid-brick-stoch | 49.9 | 1967 / 1972 / 2324 | 3.1 | 2.14 | - |
| vol-grid-brick-decomp | 50.8 | 2022 / 2061 / 2149 | 3.3 | 2.24 | 2.18 |
| vol-homogeneous-forced | 46.4 | 1948 / 1993 / 2068 | 6.8 | 2.17 | - |
| vol-homogeneous-equi | 47.2 | 1976 / 2036 / 2070 | 3.1 | 2.21 | - |
| vol-grid-forced | 47.9 | 2281 / 2327 / 2416 | 3.4 | 2.53 | - |
| vol-grid-equi | 48.7 | 2311 / 2333 / 2405 | 7.8 | 2.54 | - |
| vol-grid-equi-march4 | 48.9 | 2335 / 2401 / 2451 | 5.0 | 2.61 (slowest media) | - |
| vol-grid-forced-fgrid / equi-fgrid / equi-march4-fgrid | 48.4-49.3 | 1967-2075 / 2003-2122 / 2030-2226 | 3-6 | 2.2-2.3 | - |
| vol-homogeneous-equi-fgrid | 47.2 | 1961 / 1995 / 2071 | 3.2 | 2.17 | - |
| spectral | 46.7 | 1368 / 1441 / 1474 | 7.6 | 1.57 | - |
| spectral-nodisp | 46.2 | 1412 / 1415 / 1444 | 2.7 | 1.54 | - |
| spectral-env | 49.5 | 1607 / 1631 / 1650 | 3.0 | 1.77 | - |
| spectral-tex | 50.3 | 1554 / 1584 / 1646 | 3.2 | 1.72 | - |
| spectral-pbr-albedo | 56.3 | 2243 / 2245 / 2293 | 3.8 | 2.44 | 2.51 |
| spectral-pbr-stochastic | 56.6 | 4252 / 4360 / 4522 | 9.9 | 4.74 | - |

(The page's KB column is bytes/1024, about 2.4% below the figures above.) No vol-grid-nanovdb* variants appear in this run (the prefix list was plain,vol-,spectral); not in the table.

Ratios to plain track the Mac's within ~0.1x for the anchors (decomp 2.24 vs 2.18, brick 2.21 vs 2.14, spectral-pbr-albedo 2.44 vs 2.51): DXC is not superlinear. Absolute cost is ~4.4x the Mac (plain 920 vs 207 ms) and roughly flat in size.
**W18 verdict rule:** heaviest media megakernel (vol-grid-brick-decomp) 2.06 s median (max 2.15 s); even the slowest media variant (equi-march4) is 2.40 s (max 2.45 s): UNDER 3 s, so the megakernel stays the media default on D3D12 as far as compile cost goes. Only non-media spectral-pbr-stochastic (4.4 s) sits in the 3-10 s band. `failed: {}`, no TDR or device loss.
Step 4 (runtime megakernel/wavefront ratio, v18-runtime) is being rerun; the verdict is conditional on it.

### v18-wf wavefront compile (20261201T180033Z-kernel-compile, nonce=literal, repeat 5; no-verdict)
All flat across repeats; warm 0.4-2.1 ms. The `*-args` kernels use the comment nonce (7.6-8.5 ms, a cache answer, 1.1 KB: ignore). Cold median ms (Mac in brackets where W18 has it):
| variant | camera | intersect | shade | shadow | sum of 4 (args ~8 ms extra) |
|---|---|---|---|---|---|
| wf-plain | 35 | 165 | 501 [141] | 122 | ~820 |
| wf-vol-homogeneous | 36 | 213 | 651 [175] | 190 | ~1090 |
| wf-vol-ratio | 36 | 212 | 627 | 198 | ~1073 |
| wf-vol-grid | 36 | 236 [140] | 632 | 220 | ~1124 |
| wf-vol-grid-brick | 37 | 308 [165] | 647 | 283 | ~1275 |
| wf-vol-grid-stoch | 37 | 236 | 636 | 210 | ~1119 |
| wf-vol-grid-brick-decomp | 36 | 310 | 649 | 271 | ~1266 (+args ~1275; Mac 512) |
| wf-vol-tex | 37 | 216 | 744 [274] | 199 | ~1232 |

Sizes 3.2-37.8 KiB (shade 29.6-37.8). Largest single kernel 744 ms (wf-vol-tex-shade); the heaviest full set (decomp) is ~1.28 s vs 2.06 s for its megakernel (-38% compile). Ours/Mac 2.4-3.7x per kernel (smaller multiple than the megakernel's 4.4x).

### w13b trace-timing, Sponza-white, default (binary quantized) tree (20261201T180126Z-trace-timing; VALID: started 51 C, 0% throttled of 79)
| ray set | Mrays/s (batch method) | single-pass median-based | note |
|---|---|---|---|
| primary (l1_primary) | 228.4 | 228.4 | |
| incoherent bounce (l1_bounce) | 101.1 | 103.6 | gate >= 150: FAIL; previous loaded 76 -> +33% |
| shadow any-hit (l0_shadow) | 141.3 | 145.4 | |
| AO any-hit (l0_ao) | 205.7 | 216.9 | |

Batch spread 1.02-1.03 (quiet); results_identical=1 for all four; 262,266 triangles, hit rate 99.5%.
Answer: gate NOT met on the 3060 with the binary tree: bounce 101 Mrays/s = 0.67x of the 150 target (consistent with the earlier 102 / 229 P-W1 read; 76 was the loaded value).

### w14 realtime-pipeline (20261201T180202Z-realtime-pipeline; VALID: started 54 C, 0% of 94 samples throttled; load1 4.8, best effort)
Wall clock of batched submissions (the run labels it PROVISIONAL: no GPU timestamps), median of 5 rounds, megakernel, maxDepth 2, blue-noise realtime preset.
| scene / mode | frame ms (min-max) | fps | trace | pack | denoise+composite | upscale | tonemap |
|---|---|---|---|---|---|---|---|
| sponza-white NEE | 31.5 (31.1-31.8) | 31.7 | 26.4 | 1.56 | 1.68 | 0.99 | 0.11 |
| sponza-white ReSTIR | 36.7 (36.5-37.0) | 27.3 | 31.4 | 1.54 | 1.68 | 0.99 | 0.11 |
| sponza-lamps NEE | 33.8 (33.5-34.3) | 29.6 | 28.9 | 1.56 | 1.71 | 1.01 | 0.13 |
| sponza-lamps ReSTIR | 39.3 (39.2-39.6) | 25.5 | 34.3 | 1.55 | 1.75 | 1.02 | 0.12 |

The path-tracing kernel is 84-87% of the frame; SVGF + upscale ~2.7 ms combined. ReSTIR adds +5.1 / +4.5 ms of trace. Previous loaded read for sponza-white: 37.6 / 43.4 ms, now 31.5 / 36.7 (-16%).
Answer: the 30 fps gate is met only by sponza-white without ReSTIR (31.7 fps). sponza-lamps NEE is 29.6 (0.4 fps short). All ReSTIR arms miss (25.5-27.3). Inside the M5 estimate (23-32 off, 19-29 on), at its top end.

### w15a wide BVH, Sponza-white, B/A Mrays/s ratio, quantized = A, 3 repeats ABBA, min..max
Both runs verdict INVALID thermal (61% and 67% of loaded samples throttled; started 53 / 52 C; the A arm itself drifted 226 -> 205 primary). Provisional. Pairs = adjacent A/B in run order (A1B2, B3A4, A5B6).
| ray set | cwbvh8 / quantized | bvh4 / quantized |
|---|---|---|
| primary | 0.86..0.91 | 0.97..1.02 |
| bounce (incoherent) | 0.87..0.90 | 0.92..0.97 |
| shadow any-hit | 0.36..0.38 | 1.00..1.08 |
| AO any-hit | 0.28..0.29 | 1.12..1.20 |

Absolute batch Mrays/s: quantized primary 205-226, bounce 92-100, shadow 126-139; cwbvh8 primary 176-196, bounce 79-88, shadow 47-49, ao 53-56; bvh4 primary 206-217, bounce 86-92, shadow 130-136, ao 213-225. results_identical=1 throughout.
Answer: CWBVH8 loses everywhere on D3D12: any-hit 2.6-3.5x slower (reproduces the trap) and closest-hit also 10-14% slower (the trap says closest-hit is fine: this differs). bvh4 is level with binary on closest-hit (3% faster to 8% slower), neutral to +8% on shadow, +12..20% on AO: no clear win, and the A-arm drift is the same size as most of it.

### w15b matrix, pt-megakernel ms/spp (wall_ms / spp, 256 spp, 3 repeats, median (min-max))
| scene | binary | cwbvh8 | bvh4 | cw8/bin | bvh4/bin | thermal verdict |
|---|---|---|---|---|---|---|
| cornell | 16.62 (16.44-16.67) | 12.77 (12.64-12.86) | 15.30 (15.07-15.30) | 0.77 (-23%) | 0.92 (-8%) | all three VALID (0% throttled, start 52-54 C) |
| sponza-white | 63.93 (61.63-65.16) | 70.73 (68.20-72.53) | 64.29 (61.93-65.58) | 1.11 (+11%) | 1.01 | all three INVALID thermal 58%; repeats rise ~6% within each cell |

non_finite 0; mean_r identical across formats per scene (0.21275, 0.24614). Not a compile-excluded number: ms/spp is wall/spp (compile ~1.0 s binary / 1.05-1.1 s cw8 / 1.3 s bvh4 is reported separately as compile_ms; whether wall includes it is not stated by the adapter).
M5: cwbvh8 -26% Cornell, -16% Sponza. 3060: Cornell matches (-23%); Sponza has the opposite sign (+11%, provisional), consistent with w15a's slow wide any-hit (NEE shadow rays). cwbvh8 cannot be the default on D3D12.

### w13c wf-sched-ab, ms/spp median over 5 rounds, ratio vs pt-auto min..max (both runs INVALID thermal: 79% cornell, 97.7% sponza)
| renderer | cornell ms/spp | ratio | max_rel_pixel | sponza-white ms/spp | ratio | max_rel_pixel |
|---|---|---|---|---|---|---|
| pt-auto | 12.78 | 1 | 0 | 59.31 | 1 | 0 |
| pt-megakernel | 18.84 | 1.44..1.54 | 3.1e-6 | 70.02 | 1.18..1.19 | 1.1e-6 |
| pt-wavefront | 13.89 | 1.01..1.13 | 0 | 59.14 | 1.00..1.01 (0.997 min) | 0 |
| pt-wf-refill | 14.02 | 1.01..1.11 | 0 | 67.42 | 1.13..1.15 | 0 |
| pt-wf-ordered | 14.38 | 1.08..1.13 | 0 | 63.40 | 1.06..1.08 | 0 |

max_rel_pixel all <= 3.1e-6 (gate 1e-5 OK), non_finite 0.
Answer: pt-auto is the fastest of ours on both scenes (ties plain wavefront on Sponza). What it picked is not recorded in run.json or the log; the Sponza numbers say plain wavefront. On Cornell auto is 8% faster than plain wavefront with bit-identical pixels (unexplained; probably order/thermal, auto runs first each round of a 79%-throttled run). The megakernel is 1.2-1.5x slower than auto on this GPU.

### bindless timing (20261201T182546Z-bindless-check, check=lookup timing=1 rounds=8; VALID: started 53 C, 0% of 14 samples throttled; load1 3.2, best effort)
Resource table over arrays, median ms per dispatch (65,536 lanes, 16 lookups, ABBA rounds):
| scene | coherent | divergent |
|---|---|---|
| fit (6 buckets) | 1.020 (0.0837 vs 0.0821 ms) | 1.053 (0.0794 vs 0.0754) |
| many (20 table buckets vs 8 array buckets) | 0.631 (0.0601 vs 0.0954) | 0.758 (0.1164 vs 0.1536) |

Other forms (not the plain `table`): fit table1 coh 1.09 / div 3.68, tablewf coh 1.11 / div 1.70, table1wf div 6.09, tablewfmin div 5.91; many tablewf div 2.24, tablewfmin div 6.45 (the wave-fixed and single-bucket forms blow up on divergent lookups).
Answer: bindless table is a wash at 6 buckets (+2..5%) and 24-37% faster at 20 buckets on the real driver; plain `table` is the form to use, the table1 / wf forms are not.

### Anomalies
- w15a (both), w13c (both) and w15b Sponza are INVALID thermal: the card throttles within minutes of back-to-back runs. The A-arm drift in w15a (-9%) is as large as the bvh4 effects, so only cwbvh8's any-hit result (0.28-0.38) is robust.
- w13c Cornell: pt-auto 8% faster than plain wavefront with bit-identical output; its pick is not logged.
- w15b Sponza cwbvh8 +11% against the M5's -16% (opposite sign, provisional). w15a cwbvh8 closest-hit 10-14% slower contradicts the CLAUDE.md trap line "closest-hit is fine".
- bindless `many`: table and arrays differ in 38k lanes (max abs 0.76) while both are within 0.005 of the CPU twin (bad_frac 0): the two arms use different bucket assignments (20 vs 8), so probably expected, but not explained in the run. `fit_*_tablefixsmp` also differs in 5-6k lanes (max 0.117) while matching the twin.
- v18-mk has no vol-grid-nanovdb* variants (prefix filter plain,vol-,spectral did not select them), so that part of the request has no rows.
- w10-comment repeat 1 is 1.4-1.6x slower than repeats 2-3: the cold-flat rule is met only by v18-mk (code nonce).
- Compile runs carry verdict no-verdict (0 loaded samples): not GPU-thermal sensitive, still best effort.
