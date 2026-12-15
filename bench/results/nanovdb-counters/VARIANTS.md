# Variant counters (#70)

`node bench/adapters/nanovdb-variants.ts` from `counters.json` (`nanovdb-counters.ts`: CPU, seeded, no timing). Means per ray through the grid. Cost model: `lookups + c steps` with c = 2 (units of one density lookup), and `reads` (texel / word loads; the pool: cache `'lower'`, one accessor per segment, words per lookup measured at the brick walk's collisions and applied to every variant's lookups; a nodeMax walk's own reads are not counted by any twin). Predictions, not timings.

## vol-vdb-wdas-cloud, camera rays (408 through the grid; real collisions per ray 5.30; pool: 24.5 / 26.1 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 83.1 | 77.9 | 1.0 | 54.91 | 54.54 | - | 666 | 440 | 1.00 / 1.00 | 4.27x |
| atlas, global | 1.0 | 83.1 | 77.9 | 1.0 | 54.91 | 54.54 | - | 749 | 495 | 1.00 / 1.00 | 4.80x |
| dense, brick | 21.9 | 16.8 | 11.5 | 14.7 | 3.77 | 3.40 | - | 156 | 45 | 0.73 / 0.60 | 1.00x |
| nanovdb, global | 1.0 | 83.1 | 77.9 | 1.0 | 54.91 | 54.54 | - | 2039 | 1432 | 1.00 / 1.00 | 13.06x |
| nanovdb, brick | 21.9 | 16.8 | 11.5 | 14.7 | 3.77 | 3.40 | - | 446 | 126 | 0.73 / 0.60 | 2.86x |
| nanovdb, nodeMax | 18.8 | 23.9 | 18.5 | 11.7 | 6.12 | 5.74 | 171 | n/a | n/a | 0.74 / 0.54 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 7.1 more lookups (+174 words), 3.1 fewer steps (-3 words), so it reads 171 words MORE even if its 171 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 446 words per ray.

## vol-vdb-wdas-cloud, sun rays (308 through the grid; real collisions per ray 3.45; pool: 24.7 / 26.0 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 54.5 | 51.0 | 1.0 | 34.93 | 34.66 | - | 437 | 280 | 1.00 / 1.00 | 4.03x |
| atlas, global | 1.0 | 54.5 | 51.0 | 1.0 | 34.93 | 34.66 | - | 492 | 315 | 1.00 / 1.00 | 4.53x |
| dense, brick | 21.2 | 10.9 | 7.6 | 13.5 | 2.92 | 2.65 | - | 109 | 37 | 0.98 / 0.86 | 1.00x |
| nanovdb, global | 1.0 | 54.5 | 51.0 | 1.0 | 34.93 | 34.66 | - | 1349 | 911 | 1.00 / 1.00 | 12.43x |
| nanovdb, brick | 21.2 | 10.9 | 7.6 | 13.5 | 2.92 | 2.65 | - | 304 | 103 | 0.98 / 0.86 | 2.80x |
| nanovdb, nodeMax | 18.7 | 16.4 | 12.9 | 11.4 | 6.19 | 5.92 | 169 | n/a | n/a | 0.99 / 0.83 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 5.5 more lookups (+135 words), 2.5 fewer steps (-2 words), so it reads 132 words MORE even if its 169 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 304 words per ray.

## vol-vdb-bunny-cloud, camera rays (576 through the grid; real collisions per ray 2.82; pool: 26.8 / 31.0 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 187 | 184 | 1.0 | 121 | 121 | - | 1498 | 970 | 1.00 / 1.00 | 13.93x |
| atlas, global | 1.0 | 187 | 184 | 1.0 | 121 | 121 | - | 1686 | 1092 | 1.00 / 1.00 | 15.67x |
| dense, brick | 28.8 | 9.8 | 7.0 | 18.9 | 2.27 | 1.83 | - | 108 | 37 | 0.36 / 0.33 | 1.00x |
| nanovdb, global | 1.0 | 187 | 184 | 1.0 | 121 | 121 | - | 5012 | 3761 | 1.00 / 1.00 | 46.61x |
| nanovdb, brick | 28.8 | 9.8 | 7.0 | 18.9 | 2.27 | 1.83 | - | 305 | 102 | 0.36 / 0.33 | 2.84x |
| nanovdb, nodeMax | 26.1 | 16.2 | 13.3 | 16.5 | 3.76 | 3.33 | 236 | n/a | n/a | 0.37 / 0.30 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 6.3 more lookups (+169 words), 2.7 fewer steps (-3 words), so it reads 166 words MORE even if its 236 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 305 words per ray.

## vol-vdb-bunny-cloud, sun rays (335 through the grid; real collisions per ray 2.12; pool: 25.8 / 29.1 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 147 | 145 | 1.0 | 94.29 | 93.99 | - | 1178 | 755 | 1.00 / 1.00 | 12.78x |
| atlas, global | 1.0 | 147 | 145 | 1.0 | 94.29 | 93.99 | - | 1325 | 850 | 1.00 / 1.00 | 14.37x |
| dense, brick | 32.7 | 7.4 | 5.3 | 20.9 | 1.64 | 1.34 | - | 92 | 34 | 0.49 / 0.46 | 1.00x |
| nanovdb, global | 1.0 | 147 | 145 | 1.0 | 94.29 | 93.99 | - | 3790 | 2748 | 1.00 / 1.00 | 41.12x |
| nanovdb, brick | 32.7 | 7.4 | 5.3 | 20.9 | 1.64 | 1.34 | - | 237 | 82 | 0.49 / 0.46 | 2.57x |
| nanovdb, nodeMax | 29.6 | 12.6 | 10.4 | 18.1 | 3.59 | 3.29 | 268 | n/a | n/a | 0.49 / 0.42 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 5.1 more lookups (+132 words), 3.1 fewer steps (-3 words), so it reads 129 words MORE even if its 268 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 237 words per ray.

## vol-cl-cloud256, camera rays (576 through the grid; real collisions per ray 12.32; pool: 23.4 / 31.7 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 128 | 116 | 1.0 | 92.47 | 92.15 | - | 1027 | 741 | 1.00 / 1.00 | 6.39x |
| atlas, global | 1.0 | 128 | 116 | 1.0 | 92.47 | 92.15 | - | 1155 | 833 | 1.00 / 1.00 | 7.19x |
| dense, brick | 32.0 | 16.1 | 3.8 | 23.5 | 1.06 | 0.74 | - | 161 | 32 | 0.62 / 0.52 | 1.00x |
| nanovdb, global | 1.0 | 128 | 116 | 1.0 | 92.47 | 92.15 | - | 3004 | 2929 | 1.00 / 1.00 | 18.69x |
| nanovdb, brick | 32.0 | 16.1 | 3.8 | 23.5 | 1.06 | 0.74 | - | 422 | 70 | 0.62 / 0.52 | 2.62x |
| nanovdb, nodeMax | 14.4 | 19.6 | 7.2 | 7.3 | 1.77 | 1.45 | 130 | n/a | n/a | 0.38 / 0.18 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 3.5 more lookups (+81 words), 17.6 fewer steps (-18 words), so it reads 64 words MORE even if its 130 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 422 words per ray.

## vol-cl-cloud256, sun rays (348 through the grid; real collisions per ray 9.16; pool: 23.6 / 31.0 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 92.9 | 83.8 | 1.0 | 65.02 | 64.78 | - | 744 | 521 | 1.00 / 1.00 | 5.78x |
| atlas, global | 1.0 | 92.9 | 83.8 | 1.0 | 65.02 | 64.78 | - | 837 | 586 | 1.00 / 1.00 | 6.50x |
| dense, brick | 33.0 | 12.0 | 2.8 | 23.1 | 0.91 | 0.67 | - | 129 | 30 | 0.84 / 0.72 | 1.00x |
| nanovdb, global | 1.0 | 92.9 | 83.8 | 1.0 | 65.02 | 64.78 | - | 2191 | 2018 | 1.00 / 1.00 | 17.01x |
| nanovdb, brick | 33.0 | 12.0 | 2.8 | 23.1 | 0.91 | 0.67 | - | 329 | 64 | 0.84 / 0.72 | 2.55x |
| nanovdb, nodeMax | 15.0 | 14.7 | 5.5 | 7.8 | 1.94 | 1.70 | 136 | n/a | n/a | 0.48 / 0.27 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 2.7 more lookups (+65 words), 17.9 fewer steps (-18 words), so it reads 47 words MORE even if its 136 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 329 words per ray.

## vol-vdb-smoke, camera rays (380 through the grid; real collisions per ray 0.24; pool: 27.9 / 30.0 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 29.7 | 29.4 | 1.0 | 27.55 | 27.42 | - | 238 | 221 | 1.00 / 1.00 | 10.96x |
| atlas, global | 1.0 | 29.7 | 29.4 | 1.0 | 27.55 | 27.42 | - | 268 | 249 | 1.00 / 1.00 | 12.33x |
| dense, brick | 8.2 | 1.7 | 1.4 | 7.6 | 1.21 | 1.07 | - | 22 | 17 | 0.61 / 0.60 | 1.00x |
| nanovdb, global | 1.0 | 29.7 | 29.4 | 1.0 | 27.55 | 27.42 | - | 830 | 829 | 1.00 / 1.00 | 38.16x |
| nanovdb, brick | 8.2 | 1.7 | 1.4 | 7.6 | 1.21 | 1.07 | - | 69 | 57 | 0.61 / 0.60 | 3.15x |
| nanovdb, nodeMax | 6.8 | 2.8 | 2.6 | 6.3 | 2.02 | 1.90 | 62 | n/a | n/a | 0.55 / 0.53 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 1.1 more lookups (+32 words), 1.4 fewer steps (-1 words), so it reads 31 words MORE even if its 62 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 69 words per ray.

## vol-vdb-smoke, sun rays (271 through the grid; real collisions per ray 0.23; pool: 27.5 / 28.7 words per lookup, transmittance / flight)

| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, global | 1.0 | 28.4 | 28.2 | 1.0 | 24.21 | 24.10 | - | 228 | 195 | 1.00 / 1.00 | 10.09x |
| atlas, global | 1.0 | 28.4 | 28.2 | 1.0 | 24.21 | 24.10 | - | 257 | 219 | 1.00 / 1.00 | 11.34x |
| dense, brick | 10.1 | 1.6 | 1.3 | 8.7 | 1.13 | 1.02 | - | 23 | 18 | 0.77 / 0.76 | 1.00x |
| nanovdb, global | 1.0 | 28.4 | 28.2 | 1.0 | 24.21 | 24.10 | - | 781 | 696 | 1.00 / 1.00 | 34.54x |
| nanovdb, brick | 10.1 | 1.6 | 1.3 | 8.7 | 1.13 | 1.02 | - | 66 | 54 | 0.77 / 0.76 | 2.92x |
| nanovdb, nodeMax | 8.3 | 2.8 | 2.6 | 7.0 | 2.18 | 2.06 | 76 | n/a | n/a | 0.69 / 0.67 | n/a |

nodeMax vs the pool's brick walk on this set (transmittance walk): 1.3 more lookups (+34 words), 1.8 fewer steps (-2 words), so it reads 33 words MORE even if its 76 tree queries per ray were free. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads 66 words per ray.

