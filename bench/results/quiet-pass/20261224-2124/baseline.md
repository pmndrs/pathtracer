| scene | renderer | ms/spp (min..max) | fit k | time to relMSE 1.00e-2 | time to relMSE 1.00e-3 | floor-corrected 1.00e-2 | floor-corrected 1.00e-3 | relMSE@final (Mitsuba / pbrt) | corrected@final (Mitsuba / pbrt) |
|---|---|---|---|---|---|---|---|---|---|
| cornell | tgpt-wavefront | 10.3 (10.3..10.7) | 1.13 | 199 ms (197 ms..205 ms) | 1.6 s (1.6 s..1.7 s) | 195 ms | 1.3 s | 1.53e-4 / 5.64e-4 @1024 spp | 0.00e+0 / 3.44e-4 |
| cornell | tgpt-megakernel | 58.4 (58.4..61.3) | 1.12 | 1.0 s (1.0 s..1.1 s) | 8.3 s (8.3 s..8.8 s) | 1.0 s | 6.5 s | 1.38e-4 / 5.48e-4 @1024 spp | 0.00e+0 / 3.29e-4 |
| cornell | mutracer | 6.22 (6.2..6.2) | 1.28 | 115 ms (106 ms..115 ms) | 867 ms (866 ms..870 ms) | 113 ms | 674 ms | 1.38e-4 / 5.44e-4 @1024 spp | 0.00e+0 / 3.24e-4 |
| cornell | pt-megakernel | 3.74 (3.7..3.8) | 1.35 | 79 ms (77 ms..79 ms) | 564 ms (562 ms..568 ms) | 77 ms | 443 ms | 1.43e-4 / 5.53e-4 @1024 spp | 0.00e+0 / 3.34e-4 |
| cornell | pt-auto | 3.13 (3.1..3.2) | 1.45 | 70 ms (68 ms..77 ms) | 474 ms (470 ms..485 ms) | 69 ms | 373 ms | 1.43e-4 / 5.53e-4 @1024 spp | 0.00e+0 / 3.34e-4 |
| sponza-white | tgpt-wavefront | 91.4 (88.9..94.5) | 0.98 | ~48.5 s (extrapolated) (47.2 s..49.5 s) | not measurable (below 2x ref floor) | 41.3 s | ~6.7 min (extrapolated) | 1.08e-2 / 1.10e-2 @512 spp | 8.81e-3 / 8.94e-3 |
| sponza-white | tgpt-megakernel | 343.1 (332.1..408.8) | 0.99 | 2.5 min (2.4 min..3.0 min) | not measurable (below 2x ref floor) | 2.0 min | ~17.9 min (extrapolated) | 8.72e-3 / 8.88e-3 @512 spp | 6.70e-3 / 6.84e-3 |
| sponza-white | mutracer | 57.8 (57.6..70.2) | 1.00 | ~48.8 s (extrapolated) (48.7 s..1.0 min) | not measurable (below 2x ref floor) | ~44.0 s (extrapolated) | ~6.9 min (extrapolated) | 1.72e-2 / 1.74e-2 @512 spp | 1.51e-2 / 1.53e-2 |
| sponza-white | pt-megakernel | 36.7 (36.7..42.5) | 1.02 | ~42.6 s (extrapolated) (42.6 s..50.9 s) | not measurable (below 2x ref floor) | ~39.4 s (extrapolated) | ~6.1 min (extrapolated) | 2.39e-2 / 2.41e-2 @512 spp | 2.19e-2 / 2.21e-2 |
| sponza-white | pt-auto | 27.1 (27.1..43.8) | 1.02 | ~31.1 s (extrapolated) (31.1 s..51.9 s) | not measurable (below 2x ref floor) | ~28.8 s (extrapolated) | ~4.4 min (extrapolated) | 2.39e-2 / 2.41e-2 @512 spp | 2.19e-2 / 2.21e-2 |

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
sponza-white / tgpt-wavefront: floor 4.09e-3, mean ratio vs Mitsuba 0.9982/0.9981/0.9984, relBias -0.18%, block-mean max/rms 2.7%/0.6%, fit r2 1.000 (5 pts), repeats 3, valid true
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.02e-3 +- 3.25e-6, pbrt 2.04e-3 +- 3.60e-6 (pair relMSE 4.04e-3 / 4.09e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 397 ms (391 ms..405 ms) | 1.11e+0 | 1.11e+0 | 1.11e+0 | 1.11e+0
     16 | 1.5 s (1.4 s..1.5 s) | 2.98e-1 | 2.99e-1 | 2.96e-1 | 2.97e-1
     64 | 5.9 s (5.8 s..6.0 s) | 7.45e-2 | 7.48e-2 | 7.25e-2 | 7.28e-2
    256 | 23.8 s (23.2 s..23.9 s) | 1.96e-2 | 1.98e-2 | 1.76e-2 | 1.77e-2
    512 | 46.8 s (45.5 s..48.4 s) | 1.08e-2 | 1.10e-2 | 8.81e-3 | 8.94e-3
  targets vs pbrt: ~49.1 s (extrapolated) | not measurable (below 2x ref floor)
sponza-white / tgpt-megakernel: floor 4.09e-3, mean ratio vs Mitsuba 0.9982/0.9981/0.9984, relBias -0.18%, block-mean max/rms 2.6%/0.5%, fit r2 0.999 (5 pts), repeats 3, valid true
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.02e-3 +- 3.25e-6, pbrt 2.04e-3 +- 3.60e-6 (pair relMSE 4.04e-3 / 4.09e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 1.3 s (1.3 s..1.7 s) | 1.06e+0 | 1.06e+0 | 1.06e+0 | 1.06e+0
     16 | 5.3 s (5.3 s..6.8 s) | 2.51e-1 | 2.52e-1 | 2.49e-1 | 2.50e-1
     64 | 21.5 s (21.3 s..27.0 s) | 5.98e-2 | 6.00e-2 | 5.77e-2 | 5.80e-2
    256 | 1.4 min (1.4 min..1.8 min) | 1.57e-2 | 1.59e-2 | 1.37e-2 | 1.38e-2
    512 | 2.9 min (2.8 min..3.5 min) | 8.72e-3 | 8.88e-3 | 6.70e-3 | 6.84e-3
  targets vs pbrt: 2.5 min | not measurable (below 2x ref floor)
sponza-white / mutracer: floor 4.09e-3, mean ratio vs Mitsuba 0.9980/0.9981/0.9983, relBias -0.19%, block-mean max/rms 6.5%/0.7%, fit r2 1.000 (5 pts), repeats 3, valid true
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.02e-3 +- 3.25e-6, pbrt 2.04e-3 +- 3.60e-6 (pair relMSE 4.04e-3 / 4.09e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 233 ms (232 ms..278 ms) | 2.18e+0 | 2.18e+0 | 2.18e+0 | 2.18e+0
     16 | 935 ms (933 ms..1.1 s) | 5.15e-1 | 5.16e-1 | 5.13e-1 | 5.14e-1
     64 | 3.7 s (3.7 s..4.7 s) | 1.27e-1 | 1.28e-1 | 1.25e-1 | 1.26e-1
    256 | 14.8 s (14.7 s..18.7 s) | 3.27e-2 | 3.29e-2 | 3.06e-2 | 3.09e-2
    512 | 29.6 s (29.5 s..35.9 s) | 1.72e-2 | 1.74e-2 | 1.51e-2 | 1.53e-2
  targets vs pbrt: ~49.3 s (extrapolated) | not measurable (below 2x ref floor)
sponza-white / pt-megakernel: floor 4.09e-3, mean ratio vs Mitsuba 0.9984/0.9985/0.9986, relBias -0.15%, block-mean max/rms 3.8%/0.8%, fit r2 1.000 (5 pts), repeats 3, valid true
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.02e-3 +- 3.25e-6, pbrt 2.04e-3 +- 3.60e-6 (pair relMSE 4.04e-3 / 4.09e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 161 ms (159 ms..177 ms) | 3.05e+0 | 3.06e+0 | 3.05e+0 | 3.06e+0
     16 | 601 ms (600 ms..701 ms) | 7.33e-1 | 7.35e-1 | 7.31e-1 | 7.33e-1
     64 | 2.4 s (2.4 s..2.9 s) | 1.81e-1 | 1.82e-1 | 1.79e-1 | 1.80e-1
    256 | 9.4 s (9.4 s..11.1 s) | 4.61e-2 | 4.64e-2 | 4.41e-2 | 4.44e-2
    512 | 18.8 s (18.8 s..21.8 s) | 2.39e-2 | 2.41e-2 | 2.19e-2 | 2.21e-2
  targets vs pbrt: ~42.9 s (extrapolated) | not measurable (below 2x ref floor)
sponza-white / pt-auto: floor 4.09e-3, mean ratio vs Mitsuba 0.9984/0.9985/0.9986, relBias -0.15%, block-mean max/rms 3.8%/0.8%, fit r2 0.999 (5 pts), repeats 3, valid true
  reference noise (Mitsuba: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias; pbrt: pbrt-vs-Mitsuba pair, an upper bound if the renderers also differ in bias): Mitsuba 2.02e-3 +- 3.25e-6, pbrt 2.04e-3 +- 3.60e-6 (pair relMSE 4.04e-3 / 4.09e-3)
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 123 ms (123 ms..187 ms) | 3.05e+0 | 3.06e+0 | 3.05e+0 | 3.06e+0
     16 | 448 ms (447 ms..753 ms) | 7.33e-1 | 7.35e-1 | 7.31e-1 | 7.33e-1
     64 | 1.8 s (1.8 s..2.9 s) | 1.81e-1 | 1.82e-1 | 1.79e-1 | 1.80e-1
    256 | 7.0 s (7.0 s..11.4 s) | 4.61e-2 | 4.64e-2 | 4.41e-2 | 4.44e-2
    512 | 13.9 s (13.9 s..22.4 s) | 2.39e-2 | 2.41e-2 | 2.19e-2 | 2.21e-2
  targets vs pbrt: ~31.4 s (extrapolated) | not measurable (below 2x ref floor)
appended 265 summary rows to /Users/dex/Developer/pathtracer/.claude/worktrees/pathtracer-sample-reuse-a9f2a5/bench/results/competitor.csv (12 columns)
