# NanoVDB counters (VDB-P1.10)

`node bench/adapters/nanovdb-counters.ts --grid 24 --repeats 4`. CPU, seeded, no timings. Per ray means; the loops are run as the kernels write them (see the script's header).

NanoVDB reads are words of the pool's storage buffer, for the lean reader of `@pmndrs/vdb` with `outside: 'zero'`. **First build** (the PR as opened): a new accessor in every density lookup, cache `'leaf'`. **Now**: one accessor per ray segment through the medium, cache `'lower'` (bench `pt_nvdb_cache`, `pt_nvdb_accessor` switch). Cache `'lowerLeaf'` reads about half the words of `'lower'` but is not the default: on Apple Metal the brick megakernel with `volumes.outputs` renders a wrong image with it (TASKS VDB-P1.14; right on SwiftShader, and every other combination is right on Metal). The accessor's own set-up is 15 words, read at a segment's first lookup (a segment without a lookup reads none); "incl. the accessor" spreads it over the segment's lookups.

## vol-vdb-wdas-cloud (170 x 117 x 209, sigma_t 0.22 per unit density, 2713 of 8910 bricks occupied)

### camera rays (408 of 576 through the grid; mean optical depth 5.30)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 83.1 | 77.9 | 83.3 | 93.6% | 1.00 | 54.9 | 54.5 |
| brick | 21.9 | 16.8 | 11.5 | 16.8 | 68.4% | 14.7 | 3.77 | 3.40 |
| nodeMax (+ 171 tree queries per ray for the walk) | 18.8 | 23.9 | 18.5 | 23.9 | 77.8% | 11.7 | 6.12 | 5.74 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 27373 lookups on 1632 segments, 16.8 per segment; free flight: 6156 lookups on 1632 segments, 3.77 per segment, 820 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **42.6** | **42.2** |
| NanoVDB, new accessor per lookup, `'lower'` | 44.7 | 44.0 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 33.8 | 33.4 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 24.0 (12.8) / 24.4 | 23.8 (12.6) / 25.7 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **24.1** (10.8) / **24.5** | **24.1** (10.9) / **26.1** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 12.3 (9.85) / 12.7 | 12.7 (10.0) / 14.6 |

Walk reads per ray: dense / atlas 21.9 majorant texels; NanoVDB 13 + 21.9 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

### sun rays (308 of 576 through the grid; mean optical depth 3.45)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 54.5 | 51.0 | 54.4 | 93.7% | 1.00 | 34.9 | 34.7 |
| brick | 21.2 | 10.9 | 7.58 | 11.0 | 68.8% | 13.5 | 2.92 | 2.65 |
| nodeMax (+ 169 tree queries per ray for the walk) | 18.7 | 16.4 | 12.9 | 16.5 | 79.1% | 11.4 | 6.19 | 5.92 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 13458 lookups on 1232 segments, 10.9 per segment; free flight: 3595 lookups on 1232 segments, 2.92 per segment, 785 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **41.9** | **42.4** |
| NanoVDB, new accessor per lookup, `'lower'` | 44.9 | 44.2 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 33.7 | 33.5 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 22.4 (12.5) / 22.9 | 23.4 (12.5) / 25.3 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **24.2** (10.7) / **24.7** | **24.2** (10.9) / **26.0** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 12.0 (9.73) / 12.5 | 12.5 (9.98) / 14.3 |

Walk reads per ray: dense / atlas 21.2 majorant texels; NanoVDB 13 + 21.2 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

Memory: dense r32float 15.86 MB (r16float 7.93 MB) + brick majorants 0.03 MB; atlas + indirection r32float 7.66 MB (0.48x dense), r16float 3.85 MB; NanoVDB image (f32 values) 5.56 MB (0.35x dense) + brick range 0.03 MB. The pool's bricks equal ours value for value: yes.

## vol-vdb-bunny-cloud (293 x 290 x 223, sigma_t 5.999999999999999 per unit density, 11175 of 38332 bricks occupied)

### camera rays (576 of 576 through the grid; mean optical depth 2.82)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 187 | 184 | 187 | 98.5% | 1.00 | 121 | 121 |
| brick | 28.8 | 9.84 | 7.01 | 9.76 | 71.1% | 18.9 | 2.27 | 1.83 |
| nodeMax (+ 236 tree queries per ray for the walk) | 26.1 | 16.2 | 13.3 | 16.2 | 82.6% | 16.5 | 3.76 | 3.33 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 22682 lookups on 2304 segments, 9.84 per segment; free flight: 5228 lookups on 2304 segments, 2.27 per segment, 1054 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **41.8** | **42.4** |
| NanoVDB, new accessor per lookup, `'lower'` | 46.1 | 46.6 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 34.8 | 35.5 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 23.9 (13.7) / 24.7 | 25.3 (14.5) / 28.9 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **25.9** (11.5) / **26.8** | **27.4** (12.5) / **31.0** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 13.9 (10.7) / 14.8 | 15.8 (11.9) / 19.4 |

Walk reads per ray: dense / atlas 28.8 majorant texels; NanoVDB 13 + 28.8 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

### sun rays (335 of 576 through the grid; mean optical depth 2.12)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 147 | 145 | 147 | 98.6% | 1.00 | 94.3 | 94.0 |
| brick | 32.7 | 7.44 | 5.30 | 7.45 | 71.6% | 20.9 | 1.64 | 1.34 |
| nodeMax (+ 268 tree queries per ray for the walk) | 29.6 | 12.6 | 10.4 | 12.6 | 83.2% | 18.1 | 3.59 | 3.29 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 9967 lookups on 1340 segments, 7.44 per segment; free flight: 2197 lookups on 1340 segments, 1.64 per segment, 853 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **41.4** | **41.1** |
| NanoVDB, new accessor per lookup, `'lower'` | 45.4 | 45.2 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 34.0 | 33.7 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 22.7 (13.4) / 23.4 | 23.3 (14.2) / 26.6 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **25.0** (11.3) / **25.8** | **25.8** (12.2) / **29.1** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 12.7 (10.5) / 13.4 | 13.7 (11.6) / 17.0 |

Walk reads per ray: dense / atlas 32.7 majorant texels; NanoVDB 13 + 32.7 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

Memory: dense r32float 72.28 MB (r16float 36.14 MB) + brick majorants 0.15 MB; atlas + indirection r32float 32.51 MB (0.45x dense), r16float 16.33 MB; NanoVDB image (f32 values) 22.62 MB (0.31x dense) + brick range 0.15 MB. The pool's bricks equal ours value for value: yes.

## vol-cl-cloud256 (256 x 256 x 256, sigma_t 0.3 per unit density, 8265 of 35937 bricks occupied)

### camera rays (576 of 576 through the grid; mean optical depth 12.3)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 128 | 116 | 128 | 90.4% | 1.00 | 92.5 | 92.1 |
| brick | 32.0 | 16.1 | 3.77 | 16.1 | 23.3% | 23.5 | 1.06 | 0.74 |
| nodeMax (+ 130 tree queries per ray for the walk) | 14.4 | 19.6 | 7.22 | 19.6 | 37.1% | 7.34 | 1.77 | 1.45 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 37075 lookups on 2304 segments, 16.1 per segment; free flight: 2436 lookups on 2304 segments, 1.06 per segment, 1438 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **46.9** | **41.3** |
| NanoVDB, new accessor per lookup, `'lower'` | 43.7 | 45.0 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 34.1 | 33.7 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 28.8 (12.0) / 29.1 | 24.7 (14.9) / 30.0 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **23.1** (9.40) / **23.4** | **26.3** (12.8) / **31.7** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 12.7 (8.63) / 13.0 | 14.6 (12.4) / 19.9 |

Walk reads per ray: dense / atlas 32.0 majorant texels; NanoVDB 13 + 32.0 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

### sun rays (348 of 576 through the grid; mean optical depth 9.16)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 92.9 | 83.8 | 93.0 | 90.1% | 1.00 | 65.0 | 64.8 |
| brick | 33.0 | 12.0 | 2.82 | 12.0 | 23.8% | 23.1 | 0.91 | 0.67 |
| nodeMax (+ 136 tree queries per ray for the walk) | 15.0 | 14.7 | 5.54 | 14.7 | 37.6% | 7.77 | 1.94 | 1.70 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 16680 lookups on 1392 segments, 12.0 per segment; free flight: 1263 lookups on 1392 segments, 0.91 per segment, 1002 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **49.0** | **42.5** |
| NanoVDB, new accessor per lookup, `'lower'` | 43.9 | 45.3 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 34.8 | 34.3 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 30.4 (12.0) / 30.8 | 25.3 (14.7) / 29.9 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **23.2** (9.42) / **23.6** | **26.4** (12.6) / **31.0** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 13.2 (8.65) / 13.6 | 14.8 (12.2) / 19.4 |

Walk reads per ray: dense / atlas 33.0 majorant texels; NanoVDB 13 + 33.0 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

Memory: dense r32float 64.00 MB (r16float 32.00 MB) + brick majorants 0.14 MB; atlas + indirection r32float 23.44 MB (0.37x dense), r16float 11.79 MB; NanoVDB image (f32 values) 15.06 MB (0.24x dense) + brick range 0.14 MB. The pool's bricks equal ours value for value: yes.

## vol-vdb-smoke (60 x 115 x 60, sigma_t 40 per unit density, 557 of 960 bricks occupied)

### camera rays (380 of 576 through the grid; mean optical depth 0.24)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 29.7 | 29.4 | 29.6 | 99.2% | 1.00 | 27.5 | 27.4 |
| brick | 8.17 | 1.70 | 1.45 | 1.64 | 85.1% | 7.60 | 1.21 | 1.07 |
| nodeMax (+ 62.2 tree queries per ray for the walk) | 6.81 | 2.84 | 2.55 | 2.81 | 91.3% | 6.29 | 2.02 | 1.90 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 2578 lookups on 1520 segments, 1.70 per segment; free flight: 1835 lookups on 1520 segments, 1.21 per segment, 898 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **40.8** | **40.8** |
| NanoVDB, new accessor per lookup, `'lower'` | 44.0 | 43.8 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 33.1 | 33.0 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 23.4 (13.7) / 26.8 | 23.9 (14.0) / 29.0 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **24.5** (11.6) / **27.9** | **25.0** (12.1) / **30.0** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 13.0 (11.0) / 16.4 | 13.7 (11.6) / 18.8 |

Walk reads per ray: dense / atlas 8.17 majorant texels; NanoVDB 13 + 8.17 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

### sun rays (271 of 576 through the grid; mean optical depth 0.23)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 28.4 | 28.2 | 28.4 | 99.2% | 1.00 | 24.2 | 24.1 |
| brick | 10.1 | 1.57 | 1.34 | 1.59 | 85.4% | 8.68 | 1.13 | 1.02 |
| nodeMax (+ 75.9 tree queries per ray for the walk) | 8.34 | 2.82 | 2.58 | 2.76 | 91.6% | 6.98 | 2.18 | 2.06 |

Reads per density lookup at the brick walk's collisions (transmittance walk: 1698 lookups on 1084 segments, 1.57 per segment; free flight: 1221 lookups on 1084 segments, 1.13 per segment, 732 segments without a lookup):

| storage | transmittance walk | free flight |
|---|---:|---:|
| dense texture, texels | 8.00 | 8.00 |
| atlas, texels | 9.00 | 9.00 |
| NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words | **41.1** | **40.6** |
| NanoVDB, new accessor per lookup, `'lower'` | 43.9 | 43.4 |
| NanoVDB, new accessor per lookup, `'lowerLeaf'` | 33.1 | 32.8 |
| NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor | 22.5 (13.3) / 25.7 | 22.5 (13.3) / 26.8 |
| NanoVDB, one accessor per segment, `'lower'` (**now**) | **24.3** (11.4) / **27.5** | **24.4** (11.7) / **28.7** |
| NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14) | 12.6 (10.7) / 15.8 | 12.9 (11.1) / 17.3 |

Walk reads per ray: dense / atlas 10.1 majorant texels; NanoVDB 13 + 10.1 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345). Our read counter and `@pmndrs/vdb`'s own (`LeanReadCounter`) agree on every lookup (words, distinct words, value) and on the accessor's 15 words.

Memory: dense r32float 1.58 MB (r16float 0.79 MB) + brick majorants 0.00 MB; atlas + indirection r32float 1.58 MB (1.00x dense), r16float 0.79 MB; NanoVDB image (f32 values) 1.36 MB (0.86x dense) + brick range 0.00 MB. The pool's bricks equal ours value for value: yes.

## Kernel text

Bytes of the shipped WGSL (pruned, names shortened, minified: what `node bench/size-snapshot.ts` writes as `vol-grid*` and `vol-grid-nanovdb*`), one grid medium, KB = 1000 bytes. "first build": a new accessor per lookup, cache `'leaf'`, the whole module API. "now": one accessor per segment, cache `'lower'`, `keep`.

| kernel | majorant | dense | pool, first build | pool, now | now - first | now - dense | module text first / now |
|---|---|---:|---:|---:|---:|---:|---:|
| megakernel | global | 49.8 | 52.7 | **53.0** | +296 B | +3.2 | 7.3 / 5.3 |
| wavefront intersect | global | 21.0 | 23.7 | 24.0 | +237 B | +3.0 |  |
| wavefront shadow | global | 19.8 | 22.6 | 22.8 | +237 B | +3.0 |  |
| megakernel | brick | 53.0 | 56.7 | **57.0** | +260 B | +4.0 | 11.2 / 9.1 |
| wavefront intersect | brick | 23.5 | 27.1 | 27.3 | +223 B | +3.8 |  |
| wavefront shadow | brick | 22.3 | 25.9 | 26.1 | +224 B | +3.8 |  |
| megakernel | brick + minima (decomposition) | 53.7 | 57.6 | **57.9** | +258 B | +4.2 | 11.7 / 9.6 |
| wavefront intersect | brick + minima (decomposition) | 24.2 | 28.0 | 28.2 | +223 B | +4.0 |  |
| wavefront shadow | brick + minima (decomposition) | 22.4 | 26.2 | 26.4 | +224 B | +4.0 |  |

**nodeMax walk** (#70, `vol-grid-nanovdb-nodemax*`, bench `pt_nvdb_majorant=nodeMax`; vendored reader + march layer, module text 30.7 KB before pruning): megakernel 69.8 KB (brick walk 57.0, +12.8), wavefront intersect 40.1 KB (+12.8), shadow 38.9 KB (+12.8).

Megakernel bytes of each change alone, against the first build: global: accessor per segment +187 B, cache `'lower'` +107 B, cache `'lowerLeaf'` +308 B, `keep` +2 B (-1417 B with `prune: false`); `'lowerLeaf'` with one accessor per segment and `keep`: 53.2 KB. brick: accessor per segment +153 B, cache `'lower'` +107 B, cache `'lowerLeaf'` +308 B, `keep` +0 B (-1502 B with `prune: false`); `'lowerLeaf'` with one accessor per segment and `keep`: 57.2 KB. brick + minima (decomposition): accessor per segment +151 B, cache `'lower'` +107 B, cache `'lowerLeaf'` +308 B, `keep` +0 B (-1494 B with `prune: false`); `'lowerLeaf'` with one accessor per segment and `keep`: 58.1 KB.

`keep` cuts the module TEXT by 2.1-2.4 KB, but the kernel builders already drop every function the entry point does not reach (`prune`, on by default), so the shipped kernel had none of that text in the first build either: `keep` moves the shipped bytes by 0-2 (it does shorten an unpruned build, and what a host has to parse before pruning). The lower-node cache and the accessor argument are new text the kernels do call. The pool kernels are therefore 0.2-0.3 KB LARGER than in the first build, not smaller, and every megakernel with the pool stays at or over the ~50 KB DXC class (VDB-P1.13).

