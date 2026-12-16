# Windows best-effort pass, 2026-12-16 (RTX 3060 Laptop)

**Conditions.** Not a quiet pass. Chrome 158 stable, D3D12, main at d83da2b (bvh 0.1.4). The machine was in use: Claude, Cursor, the user's Chrome
and the ASUS framework were open, and no foreign GPU job or lock was present. Each job started at or below 65 °C (the queue waited for that), but
heavy pages reached 74-88 °C. The runner marked most timing rows **invalid** (thermal throttling or a hot start). Quote them as best effort.
Only paired ratios inside one round count, and the compile times are less clock-sensitive than ray throughput. Queue: `queue.sh` (scratch).

## D42 BVH4 default, 3060 confirmation (QUIET-PASS class B)

- `trace-timing scene=sponza-white --ab nodeFormat=quantized,bvh4 --repeat 3`: **not readable**. The runner says "thermal throttling in
  91.4% of samples". The quantized arm fell from 174 to 66 Mrays/s (primary) between its first and second run, so adjacent pairs disagree
  (shadow 0.60 / 1.03 / 0.78). Shadow / AO checksums are equal between the formats; primary / bounce differ, as expected (another tree, ties).
- Megakernel ms/spp at 256 spp, bvh4 / quantized, alternated per round:

  | round | Cornell | sponza-white |
  |---|---|---|
  | 1 (bvh4 started at 78 °C right after the ray page) | 1.97 | 2.35 |
  | 2 | 0.93 | 0.97 |
  | 3 | 0.90 | 0.92 |

  Rounds 2-3 agree with 2026-12-02 / 12-15 (Cornell 0.89-0.92, Sponza 0.96-1.02): BVH4 is not slower on the 3060. Round 1 is thermal.
  No ray class below 0.95x can be read from this pass either way: the revert criterion stays unanswered until a cool rays run.

## S12 lobes, cold compile on D3D12 (QUIET-PASS class B, D43)

`kernel-compile set=megakernel prefix=pbr-albedo,s12-default repeat=5` and `set=wavefront`, median cold ms:

| variant | bytes | cold ms |
|---|---|---|
| pbr-albedo (no S12) | 56,415 | 2,383 |
| + diffRough | 57,707 | 2,452 (+3%) |
| + f82 | 57,100 | 2,253 (-5%) |
| **+ coatColor** | 59,371 | **4,846 (+103%)** |
| + all three (`pbr-albedo-s12-all`) | 61,393 | 4,845 (+103%) |
| `s12-default-diffRough` / `-f82` / `-coatColor` / `-all` (what `ptSceneOptions` compiles, one-material tables) | 48-58 K | 1,595 / 1,548 / 2,208 / 2,252 |
| wavefront shade, pbr-albedo / + s12-all | 40,050 / 45,030 | 1,115 / 3,215 |

- **Correction after the same-table A/B below:** the `pbr-albedo-coatColor` and `pbr-albedo-s12-all` variants also set `coatedMetal`, and
  coated metals alone double the compile (D41). The +103% above is coated metals, not coat colour.

**Same-table A/B** (`kernel-compile variants=...`, new variants `s12-off-*` = the same one-material tables with the lobes off, and
`pbr-albedo-coatColor-only`; repeat 5, interleaved, started at 85 °C so absolute times are higher than above):

| table | lobes off | lobes on (D43 default) | delta |
|---|---|---|---|
| diffRough | 1,886 ms (46,874 B) | 1,924 ms (48,051 B) | +2% |
| coatColor | 2,629 ms (55,617 B) | 2,649 ms (55,949 B) | +1% |
| f82 | 1,933 ms (46,874 B) | 1,973 ms (47,559 B) | +2% |
| all three | 2,862 ms (55,617 B) | 2,717 ms (57,926 B) | -5% (noise) |
| `pbr-albedo` / + coatColor only / + coatedMetal | 2,751 | 2,858 / 5,807 | +4% / +111% |

**Verdict:** every S12 lobe is under the 10% line on D3D12, so the D43 default stands with no routing change. Coat colour is not compile-heavy;
`ptwfCompileHeavy` already lists coated metals, which is the real cost.
## R4 instrumentation overhead (QUIET-PASS class C)

megakernel, 256 spp, 3 rounds, ratio to `pt_counters=0` in the same round:

| | Cornell (20.4 ms/spp) | tex-mask (1.5-1.8 ms/spp) |
|---|---|---|
| `pt_counters=1` | 1.00 / 0.98 / 1.00 | 1.16 / 1.13 / 0.86 |
| `pt_counters=1,pt_count_walk=1` | 1.91 / 1.78 / 1.84 | 1.39 / 1.38 / 1.30 |

Counters are free on Cornell. tex-mask renders in ~0.4 s, under the 1 s a timed render needs, so its counter rows are noise. The walk
counter costs 1.3-1.9x (a second walk per ray, V592), as expected. Counters stay out of every benchmark config.

## P3.5v outputs with layers (QUIET-PASS class C)

Wavefront, inline refill, 4 layers, env-sphere 256 spp (4.4-5.0 ms/spp, all rows valid). Ratios to off per round: `pt_counters=1` 1.05 / 0.86 /
1.15, `pt_aovs=1` 1.04 / 0.94 / 1.09. Both are within the ±15% round-to-round spread, so there's no measurable overhead at this size.

## AW3: the NRC chain on the 3060 (QUIET-PASS class A)

`nrc-pipeline-study --headed scenarios=static frames=8 checkpoints=8 flip=0 upload=0`, our 4096 spp reference from 2026-11-17
(runner: thermal throttling in 18.8% of samples; started at 51 °C):

| stage | ms |
|---|---|
| plain 1 spp (960x540) | 56.6 |
| cache frame | 57.6 |
| pack | 3.5 |
| denoise + composite | 3.0 |
| upscale | 3.1 |
| whole frame, plain arm / cache arm | 66.2 / 67.2 |

Same picture as the provisional headless numbers (plain 55, cache 50, denoise 2.5, upscale 4.8). The chain does not fit 16.7 ms on the 3060
at 960x540, and the trace is 85% of the frame. The cache frame costs one plain sample (equal-spp N = 1).
