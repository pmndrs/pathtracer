# NanoVDB counters (VDB-P1.10)

`node bench/adapters/nanovdb-counters.ts --grid 24 --repeats 4`. CPU, seeded, no timings. Per ray means; the loops are run as the kernels write them (see the script's header).

## vol-vdb-wdas-cloud (170 x 117 x 209, sigma_t 0.22 per unit density, 2713 of 8910 bricks occupied)

### camera rays (408 of 576 through the grid; mean optical depth 5.30)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 83.1 | 77.9 | 83.3 | 93.6% | 1.00 | 54.9 | 54.5 |
| brick | 21.9 | 16.8 | 11.5 | 16.8 | 68.4% | 14.7 | 3.77 | 3.40 |
| nodeMax (+ 171 tree queries per ray for the walk) | 18.8 | 23.9 | 18.5 | 23.9 | 77.8% | 11.7 | 6.12 | 5.74 |

Reads per density lookup at the brick walk's collisions (27373 lookups): dense 8.00 texels; atlas 9.00 texels; NanoVDB 42.6 words with a new accessor per lookup (as built), 24.0 words with one accessor per ray (+ 15 once). Walk reads per ray: dense / atlas 21.9 majorant texels; NanoVDB 13 + 21.9 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345).

### sun rays (308 of 576 through the grid; mean optical depth 3.45)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 54.5 | 51.0 | 54.4 | 93.7% | 1.00 | 34.9 | 34.7 |
| brick | 21.2 | 10.9 | 7.58 | 11.0 | 68.8% | 13.5 | 2.92 | 2.65 |
| nodeMax (+ 169 tree queries per ray for the walk) | 18.7 | 16.4 | 12.9 | 16.5 | 79.1% | 11.4 | 6.19 | 5.92 |

Reads per density lookup at the brick walk's collisions (13458 lookups): dense 8.00 texels; atlas 9.00 texels; NanoVDB 41.9 words with a new accessor per lookup (as built), 22.4 words with one accessor per ray (+ 15 once). Walk reads per ray: dense / atlas 21.2 majorant texels; NanoVDB 13 + 21.2 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345).

Memory: dense r32float 15.86 MB (r16float 7.93 MB) + brick majorants 0.03 MB; atlas + indirection r32float 7.66 MB (0.48x dense), r16float 3.85 MB; NanoVDB image (f32 values) 5.56 MB (0.35x dense) + brick range 0.03 MB. The pool's bricks equal ours value for value: yes.

## vol-vdb-bunny-cloud (293 x 290 x 223, sigma_t 5.999999999999999 per unit density, 11175 of 38332 bricks occupied)

### camera rays (576 of 576 through the grid; mean optical depth 2.82)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 187 | 184 | 187 | 98.5% | 1.00 | 121 | 121 |
| brick | 28.8 | 9.84 | 7.01 | 9.76 | 71.1% | 18.9 | 2.27 | 1.83 |
| nodeMax (+ 236 tree queries per ray for the walk) | 26.1 | 16.2 | 13.3 | 16.2 | 82.6% | 16.5 | 3.76 | 3.33 |

Reads per density lookup at the brick walk's collisions (22682 lookups): dense 8.00 texels; atlas 9.00 texels; NanoVDB 41.8 words with a new accessor per lookup (as built), 23.9 words with one accessor per ray (+ 15 once). Walk reads per ray: dense / atlas 28.8 majorant texels; NanoVDB 13 + 28.8 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345).

### sun rays (335 of 576 through the grid; mean optical depth 2.12)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 147 | 145 | 147 | 98.6% | 1.00 | 94.3 | 94.0 |
| brick | 32.7 | 7.44 | 5.30 | 7.45 | 71.6% | 20.9 | 1.64 | 1.34 |
| nodeMax (+ 268 tree queries per ray for the walk) | 29.6 | 12.6 | 10.4 | 12.6 | 83.2% | 18.1 | 3.59 | 3.29 |

Reads per density lookup at the brick walk's collisions (9967 lookups): dense 8.00 texels; atlas 9.00 texels; NanoVDB 41.4 words with a new accessor per lookup (as built), 22.7 words with one accessor per ray (+ 15 once). Walk reads per ray: dense / atlas 32.7 majorant texels; NanoVDB 13 + 32.7 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345).

Memory: dense r32float 72.28 MB (r16float 36.14 MB) + brick majorants 0.15 MB; atlas + indirection r32float 32.51 MB (0.45x dense), r16float 16.33 MB; NanoVDB image (f32 values) 22.62 MB (0.31x dense) + brick range 0.15 MB. The pool's bricks equal ours value for value: yes.

## vol-cl-cloud256 (256 x 256 x 256, sigma_t 0.3 per unit density, 8265 of 35937 bricks occupied)

### camera rays (576 of 576 through the grid; mean optical depth 12.3)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 128 | 116 | 128 | 90.4% | 1.00 | 92.5 | 92.1 |
| brick | 32.0 | 16.1 | 3.77 | 16.1 | 23.3% | 23.5 | 1.06 | 0.74 |
| nodeMax (+ 130 tree queries per ray for the walk) | 14.4 | 19.6 | 7.22 | 19.6 | 37.1% | 7.34 | 1.77 | 1.45 |

Reads per density lookup at the brick walk's collisions (37075 lookups): dense 8.00 texels; atlas 9.00 texels; NanoVDB 46.9 words with a new accessor per lookup (as built), 28.8 words with one accessor per ray (+ 15 once). Walk reads per ray: dense / atlas 32.0 majorant texels; NanoVDB 13 + 32.0 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345).

### sun rays (348 of 576 through the grid; mean optical depth 9.16)

| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global | 1.00 | 92.9 | 83.8 | 93.0 | 90.1% | 1.00 | 65.0 | 64.8 |
| brick | 33.0 | 12.0 | 2.82 | 12.0 | 23.8% | 23.1 | 0.91 | 0.67 |
| nodeMax (+ 136 tree queries per ray for the walk) | 15.0 | 14.7 | 5.54 | 14.7 | 37.6% | 7.77 | 1.94 | 1.70 |

Reads per density lookup at the brick walk's collisions (16680 lookups): dense 8.00 texels; atlas 9.00 texels; NanoVDB 49.0 words with a new accessor per lookup (as built), 30.4 words with one accessor per ray (+ 15 once). Walk reads per ray: dense / atlas 33.0 majorant texels; NanoVDB 13 + 33.0 words. The dense DDA also emits 0.00 zero-length segments per ray (the pool's walk skips them; V345).

Memory: dense r32float 64.00 MB (r16float 32.00 MB) + brick majorants 0.14 MB; atlas + indirection r32float 23.44 MB (0.37x dense), r16float 11.79 MB; NanoVDB image (f32 values) 15.06 MB (0.24x dense) + brick range 0.14 MB. The pool's bricks equal ours value for value: yes.

