# Competitor baseline (A1)

## Cornell, 1024 spp, 3 rounds

| scene | renderer | ms/spp (min..max) | fit k | time to relMSE 1.00e-2 | time to relMSE 1.00e-3 | floor-corrected 1.00e-2 | floor-corrected 1.00e-3 | relMSE@final (Mitsuba / pbrt) | corrected@final (Mitsuba / pbrt) |
|---|---|---|---|---|---|---|---|---|---|
| cornell | tgpt-wavefront | 10.3 (10.3..10.7) | 1.13 | 199 ms (197 ms..205 ms) | 1.6 s (1.6 s..1.7 s) | 195 ms | 1.3 s | 1.53e-4 / 5.64e-4 @1024 spp | 0.00e+0 / 3.44e-4 |
| cornell | tgpt-megakernel | 58.4 (58.4..61.3) | 1.12 | 1.0 s (1.0 s..1.1 s) | 8.3 s (8.3 s..8.8 s) | 1.0 s | 6.5 s | 1.38e-4 / 5.48e-4 @1024 spp | 0.00e+0 / 3.29e-4 |
| cornell | mutracer | 6.22 (6.2..6.2) | 1.28 | 115 ms (106 ms..115 ms) | 867 ms (866 ms..870 ms) | 113 ms | 674 ms | 1.38e-4 / 5.44e-4 @1024 spp | 0.00e+0 / 3.24e-4 |
| cornell | pt-megakernel | 3.74 (3.7..3.8) | 1.35 | 79 ms (77 ms..79 ms) | 564 ms (562 ms..568 ms) | 77 ms | 443 ms | 1.43e-4 / 5.53e-4 @1024 spp | 0.00e+0 / 3.34e-4 |
| cornell | pt-auto | 3.13 (3.1..3.2) | 1.45 | 70 ms (68 ms..77 ms) | 474 ms (470 ms..485 ms) | 69 ms | 373 ms | 1.43e-4 / 5.53e-4 @1024 spp | 0.00e+0 / 3.34e-4 |

cornell / tgpt-wavefront: floor 4.39e-4, mean ratio vs Mitsuba 0.9999/0.9999/0.9999, relBias -0.01%, block-mean max/rms 0.5%/0.1%, fit r2 0.999 (3 pts), repeats 3, valid true, PLATEAU vs pbrt
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.19e-4 +- 6.32e-7, pbrt 2.20e-4 +- 6.18e-7 (pair relMSE 4.38e-4 / 4.39e-4)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 108 ms (106 ms..110 ms) | 2.08e-2 | 2.14e-2 | 2.06e-2 | 2.12e-2
     16 | 273 ms (271 ms..282 ms) | 6.87e-3 | 7.36e-3 | 6.65e-3 | 7.14e-3
     64 | 942 ms (939 ms..987 ms) | 1.79e-3 | 2.22e-3 | 1.57e-3 | 2.00e-3
    256 | 3.5 s (3.5 s..3.7 s) | 4.48e-4 | 8.62e-4 | 2.29e-4 | 6.42e-4
   1024 | 10.5 s (10.5 s..10.9 s) | 1.53e-4 | 5.64e-4 | 0.00e+0 | 3.44e-4
  targets vs pbrt: 209 ms | 2.9 s
cornell / tgpt-megakernel: floor 4.39e-4, mean ratio vs Mitsuba 0.9999/0.9999/0.9999, relBias -0.01%, block-mean max/rms 0.4%/0.1%, fit r2 1.000 (3 pts), repeats 3, valid true, PLATEAU vs pbrt
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.19e-4 +- 6.32e-7, pbrt 2.20e-4 +- 6.18e-7 (pair relMSE 4.38e-4 / 4.39e-4)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 236 ms (235 ms..246 ms) | 5.25e-2 | 5.35e-2 | 5.23e-2 | 5.33e-2
     16 | 944 ms (937 ms..1.0 s) | 1.10e-2 | 1.15e-2 | 1.08e-2 | 1.13e-2
     64 | 3.8 s (3.7 s..4.0 s) | 2.34e-3 | 2.78e-3 | 2.12e-3 | 2.56e-3
    256 | 15.0 s (15.0 s..15.9 s) | 5.33e-4 | 9.48e-4 | 3.14e-4 | 7.29e-4
   1024 | 59.8 s (59.8 s..1.0 min) | 1.38e-4 | 5.48e-4 | 0.00e+0 | 3.29e-4
  targets vs pbrt: 1.1 s | 14.0 s
cornell / mutracer: floor 4.39e-4, mean ratio vs Mitsuba 0.9994/0.9997/0.9998, relBias -0.04%, block-mean max/rms 1.1%/0.2%, fit r2 0.998 (3 pts), repeats 3, valid true, PLATEAU vs pbrt
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.19e-4 +- 6.32e-7, pbrt 2.20e-4 +- 6.18e-7 (pair relMSE 4.38e-4 / 4.39e-4)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 36 ms (36 ms..37 ms) | 4.94e-2 | 5.04e-2 | 4.92e-2 | 5.02e-2
     16 | 110 ms (101 ms..110 ms) | 1.05e-2 | 1.11e-2 | 1.03e-2 | 1.08e-2
     64 | 399 ms (398 ms..401 ms) | 2.29e-3 | 2.72e-3 | 2.07e-3 | 2.50e-3
    256 | 1.6 s (1.6 s..1.6 s) | 5.22e-4 | 9.34e-4 | 3.03e-4 | 7.14e-4
   1024 | 6.4 s (6.4 s..6.4 s) | 1.38e-4 | 5.44e-4 | 0.00e+0 | 3.24e-4
  targets vs pbrt: 121 ms | 1.5 s
cornell / pt-megakernel: floor 4.39e-4, mean ratio vs Mitsuba 1.0000/0.9999/0.9999, relBias -0.01%, block-mean max/rms 0.3%/0.1%, fit r2 0.996 (3 pts), repeats 3, valid true, PLATEAU vs pbrt
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.19e-4 +- 6.32e-7, pbrt 2.20e-4 +- 6.18e-7 (pair relMSE 4.38e-4 / 4.39e-4)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 26 ms (25 ms..26 ms) | 5.17e-2 | 5.28e-2 | 5.15e-2 | 5.25e-2
     16 | 72 ms (71 ms..72 ms) | 1.12e-2 | 1.17e-2 | 1.09e-2 | 1.15e-2
     64 | 251 ms (251 ms..252 ms) | 2.44e-3 | 2.88e-3 | 2.22e-3 | 2.66e-3
    256 | 968 ms (964 ms..978 ms) | 5.51e-4 | 9.66e-4 | 3.32e-4 | 7.47e-4
   1024 | 3.8 s (3.8 s..3.9 s) | 1.43e-4 | 5.53e-4 | 0.00e+0 | 3.34e-4
  targets vs pbrt: 83 ms | 928 ms
cornell / pt-auto: floor 4.39e-4, mean ratio vs Mitsuba 1.0000/0.9999/0.9999, relBias -0.01%, block-mean max/rms 0.3%/0.1%, fit r2 0.993 (3 pts), repeats 3, valid true, PLATEAU vs pbrt
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.19e-4 +- 6.32e-7, pbrt 2.20e-4 +- 6.18e-7 (pair relMSE 4.38e-4 / 4.39e-4)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 26 ms (24 ms..32 ms) | 5.17e-2 | 5.28e-2 | 5.15e-2 | 5.25e-2
     16 | 64 ms (62 ms..71 ms) | 1.12e-2 | 1.17e-2 | 1.09e-2 | 1.15e-2
     64 | 213 ms (211 ms..221 ms) | 2.44e-3 | 2.88e-3 | 2.22e-3 | 2.66e-3
    256 | 809 ms (803 ms..818 ms) | 5.51e-4 | 9.66e-4 | 3.32e-4 | 7.47e-4
   1024 | 3.2 s (3.2 s..3.2 s) | 1.43e-4 | 5.53e-4 | 0.00e+0 | 3.34e-4
  targets vs pbrt: 74 ms | 776 ms

## Sponza, 256 spp, 5 rounds, both GPU locks held (reference noise from two seeds, A5)

| scene | renderer | ms/spp (min..max) | fit k | time to relMSE 1.00e-2 | time to relMSE 1.00e-3 | floor-corrected 1.00e-2 | floor-corrected 1.00e-3 | relMSE@final (Mitsuba / pbrt) | corrected@final (Mitsuba / pbrt) |
|---|---|---|---|---|---|---|---|---|---|
| sponza-white | tgpt-wavefront | 89.8 (89.7..91.2) | 1.00 | ~45.1 s (extrapolated) (44.8 s..46.0 s) | not measurable (below 2x ref floor) | ~40.9 s (extrapolated) | ~6.5 min (extrapolated) | 1.99e-2 / 2.01e-2 @256 spp | 1.79e-2 / 1.80e-2 |
| sponza-white | mutracer | 60.3 (60.0..60.5) | 1.01 | ~49.0 s (extrapolated) (48.2 s..49.3 s) | not measurable (below 2x ref floor) | ~46.0 s (extrapolated) | ~7.3 min (extrapolated) | 3.27e-2 / 3.29e-2 @256 spp | 3.07e-2 / 3.08e-2 |
| sponza-white | pt-megakernel | 38.5 (38.4..38.9) | 1.02 | ~42.8 s (extrapolated) (42.4 s..43.1 s) | not measurable (below 2x ref floor) | ~40.8 s (extrapolated) | ~6.3 min (extrapolated) | 4.61e-2 / 4.64e-2 @256 spp | 4.42e-2 / 4.43e-2 |
| sponza-white | pt-auto | 27.7 (27.6..27.9) | 1.03 | ~30.2 s (extrapolated) (30.1 s..30.5 s) | not measurable (below 2x ref floor) | ~28.8 s (extrapolated) | ~4.4 min (extrapolated) | 4.61e-2 / 4.64e-2 @256 spp | 4.42e-2 / 4.43e-2 |

sponza-white / tgpt-wavefront: floor 4.09e-3, mean ratio vs Mitsuba 0.9982/0.9981/0.9984, relBias -0.18%, block-mean max/rms 4.5%/0.7%, fit r2 1.000 (4 pts), repeats 5, valid true
  reference noise (Mitsuba: two seeds of the same renderer; pbrt: two seeds of the same renderer): Mitsuba 1.93e-3 +- 3.20e-6, pbrt 2.08e-3 +- 3.19e-6 (pair relMSE 3.86e-3 / 4.16e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 403 ms (396 ms..413 ms) | 1.11e+0 | 1.11e+0 | 1.11e+0 | 1.11e+0
     16 | 1.5 s (1.5 s..1.5 s) | 2.98e-1 | 2.99e-1 | 2.96e-1 | 2.97e-1
     64 | 5.9 s (5.9 s..5.9 s) | 7.45e-2 | 7.48e-2 | 7.26e-2 | 7.28e-2
    256 | 23.0 s (23.0 s..23.4 s) | 1.99e-2 | 2.01e-2 | 1.79e-2 | 1.80e-2
  targets vs pbrt: ~45.5 s (extrapolated) | not measurable (below 2x ref floor)
sponza-white / mutracer: floor 4.09e-3, mean ratio vs Mitsuba 0.9979/0.9980/0.9983, relBias -0.20%, block-mean max/rms 4.9%/0.9%, fit r2 1.000 (4 pts), repeats 5, valid true
  reference noise (Mitsuba: two seeds of the same renderer; pbrt: two seeds of the same renderer): Mitsuba 1.93e-3 +- 3.20e-6, pbrt 2.08e-3 +- 3.19e-6 (pair relMSE 3.86e-3 / 4.16e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 238 ms (237 ms..247 ms) | 2.18e+0 | 2.18e+0 | 2.18e+0 | 2.18e+0
     16 | 979 ms (950 ms..981 ms) | 5.15e-1 | 5.16e-1 | 5.13e-1 | 5.14e-1
     64 | 3.8 s (3.8 s..3.9 s) | 1.27e-1 | 1.28e-1 | 1.25e-1 | 1.26e-1
    256 | 15.4 s (15.4 s..15.5 s) | 3.27e-2 | 3.29e-2 | 3.07e-2 | 3.08e-2
  targets vs pbrt: ~49.4 s (extrapolated) | not measurable (below 2x ref floor)
sponza-white / pt-megakernel: floor 4.09e-3, mean ratio vs Mitsuba 0.9986/0.9987/0.9988, relBias -0.13%, block-mean max/rms 5.4%/1.0%, fit r2 1.000 (4 pts), repeats 5, valid true
  reference noise (Mitsuba: two seeds of the same renderer; pbrt: two seeds of the same renderer): Mitsuba 1.93e-3 +- 3.20e-6, pbrt 2.08e-3 +- 3.19e-6 (pair relMSE 3.86e-3 / 4.16e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 165 ms (163 ms..170 ms) | 3.05e+0 | 3.06e+0 | 3.05e+0 | 3.06e+0
     16 | 625 ms (620 ms..628 ms) | 7.33e-1 | 7.35e-1 | 7.31e-1 | 7.33e-1
     64 | 2.5 s (2.4 s..2.5 s) | 1.81e-1 | 1.82e-1 | 1.79e-1 | 1.80e-1
    256 | 9.8 s (9.8 s..9.9 s) | 4.61e-2 | 4.64e-2 | 4.42e-2 | 4.43e-2
  targets vs pbrt: ~43.0 s (extrapolated) | not measurable (below 2x ref floor)
sponza-white / pt-auto: floor 4.09e-3, mean ratio vs Mitsuba 0.9986/0.9987/0.9988, relBias -0.13%, block-mean max/rms 5.4%/1.0%, fit r2 0.999 (4 pts), repeats 5, valid true
  reference noise (Mitsuba: two seeds of the same renderer; pbrt: two seeds of the same renderer): Mitsuba 1.93e-3 +- 3.20e-6, pbrt 2.08e-3 +- 3.19e-6 (pair relMSE 3.86e-3 / 4.16e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 124 ms (123 ms..125 ms) | 3.05e+0 | 3.06e+0 | 3.05e+0 | 3.06e+0
     16 | 453 ms (453 ms..457 ms) | 7.33e-1 | 7.35e-1 | 7.31e-1 | 7.33e-1
     64 | 1.8 s (1.8 s..1.8 s) | 1.81e-1 | 1.82e-1 | 1.79e-1 | 1.80e-1
    256 | 7.1 s (7.1 s..7.1 s) | 4.61e-2 | 4.64e-2 | 4.42e-2 | 4.43e-2
  targets vs pbrt: ~30.4 s (extrapolated) | not measurable (below 2x ref floor)

## Sponza, tgpt-megakernel, 512 spp (earlier run, one lock only)

| scene | renderer | ms/spp (min..max) | fit k | time to relMSE 1.00e-2 | time to relMSE 1.00e-3 | floor-corrected 1.00e-2 | floor-corrected 1.00e-3 | relMSE@final (Mitsuba / pbrt) | corrected@final (Mitsuba / pbrt) |
|---|---|---|---|---|---|---|---|---|---|
| sponza-white | tgpt-megakernel | 343.1 (332.1..408.8) | 0.99 | 2.5 min (2.4 min..3.0 min) | not measurable (below 2x ref floor) | 2.0 min | ~17.9 min (extrapolated) | 8.72e-3 / 8.88e-3 @512 spp | 6.70e-3 / 6.84e-3 |
