| scene | renderer | ms/spp (min..max) | fit k | time to relMSE 1.00e-2 | time to relMSE 1.00e-3 | floor-corrected 1.00e-2 | floor-corrected 1.00e-3 | relMSE@final (Mitsuba / pbrt) | corrected@final (Mitsuba / pbrt) |
|---|---|---|---|---|---|---|---|---|---|
| cornell | tgpt-wavefront | 46.9 (45.5..47.0) | 0.84 | 304 ms (298 ms..312 ms) | 5.5 s (5.0 s..5.7 s) | not reached | not reached | 1.52e-4 / - @1024 spp | - / - |
| cornell | tgpt-megakernel | 34.8 (34.6..36.7) | 1.07 | 583 ms (582 ms..601 ms) | 4.8 s (4.8 s..4.9 s) | not reached | not reached | 1.37e-4 / - @1024 spp | - / - |
| cornell | mutracer | 13.1 (12.7..13.9) | 1.22 | 216 ms (145 ms..319 ms) | 1.1 s (1.1 s..1.2 s) | not reached | not reached | 1.37e-4 / - @1024 spp | - / - |
| cornell | pt-auto | 34.3 (31.4..38.0) | 1.29 | 561 ms (464 ms..739 ms) | 1.8 s (1.8 s..2.4 s) | not reached | not reached | 7.13e-5 / - @1024 spp | - / - |
| cornell | pt-megakernel | 56.0 (54.3..57.3) | 1.11 | 464 ms (216 ms..542 ms) | 1.9 s (1.8 s..2.0 s) | not reached | not reached | 7.13e-5 / - @1024 spp | - / - |
| sponza-white | tgpt-wavefront | 601.8 (601.8..601.8) | 1.01 | 5.0 min | ~47.5 min (extrapolated) | not reached | not reached | 9.65e-3 / - @512 spp | - / - |
| sponza-white | tgpt-megakernel | no snapshots (every run of the cell failed) |
| sponza-white | mutracer | 336.6 (308.2..359.6) | 0.79 | ~5.9 min (extrapolated) (5.5 min..5.9 min) | ~106.3 min (extrapolated) (96.7 min..107.2 min) | not reached | not reached | 1.60e-2 / - @512 spp | - / - |
| sponza-white | pt-auto | 215.3 (213.9..216.7) | 0.86 | ~2.8 min (extrapolated) (2.8 min..2.9 min) | ~41.2 min (extrapolated) (40.6 min..43.7 min) | not reached | not reached | 1.57e-2 / - @512 spp | - / - |
| sponza-white | pt-megakernel | 245.7 (237.0..257.3) | 0.83 | ~3.4 min (extrapolated) (3.2 min..3.6 min) | ~53.3 min (extrapolated) (47.1 min..59.2 min) | not reached | not reached | 1.57e-2 / - @512 spp | - / - |

cornell / tgpt-wavefront: floor 0.00e+0, mean ratio vs Mitsuba 1.0000/0.9997/1.0000, relBias -0.01%, block-mean max/rms 0.4%/0.1%, fit r2 0.993 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 182 ms (173 ms..185 ms) | 2.05e-2 | - | - | -
     16 | 398 ms (395 ms..414 ms) | 6.84e-3 | - | - | -
     64 | 2.8 s (2.5 s..2.9 s) | 1.78e-3 | - | - | -
    256 | 14.5 s (13.2 s..14.7 s) | 4.45e-4 | - | - | -
   1024 | 48.0 s (46.6 s..48.1 s) | 1.52e-4 | - | - | -
  targets vs pbrt: not reached | not reached
cornell / tgpt-megakernel: floor 0.00e+0, mean ratio vs Mitsuba 0.9999/0.9997/1.0000, relBias -0.01%, block-mean max/rms 0.3%/0.1%, fit r2 0.999 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 135 ms (134 ms..142 ms) | 5.17e-2 | - | - | -
     16 | 538 ms (537 ms..554 ms) | 1.09e-2 | - | - | -
     64 | 2.1 s (2.1 s..2.2 s) | 2.33e-3 | - | - | -
    256 | 8.9 s (8.8 s..9.0 s) | 5.30e-4 | - | - | -
   1024 | 35.6 s (35.4 s..37.5 s) | 1.37e-4 | - | - | -
  targets vs pbrt: not reached | not reached
cornell / mutracer: floor 0.00e+0, mean ratio vs Mitsuba 0.9994/0.9995/0.9999, relBias -0.05%, block-mean max/rms 1.0%/0.2%, fit r2 0.879 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 206 ms (204 ms..231 ms) | 4.94e-2 | - | - | -
     16 | 211 ms (140 ms..314 ms) | 1.05e-2 | - | - | -
     64 | 467 ms (455 ms..485 ms) | 2.29e-3 | - | - | -
    256 | 2.3 s (2.2 s..2.4 s) | 5.21e-4 | - | - | -
   1024 | 13.5 s (13.0 s..14.2 s) | 1.37e-4 | - | - | -
  targets vs pbrt: not reached | not reached
cornell / pt-auto: floor 0.00e+0, mean ratio vs Mitsuba 0.9999/0.9997/1.0000, relBias -0.01%, block-mean max/rms 0.2%/0.1%, fit r2 0.925 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 417 ms (327 ms..532 ms) | 3.37e-2 | - | - | -
     16 | 620 ms (521 ms..824 ms) | 6.67e-3 | - | - | -
     64 | 1.4 s (1.4 s..1.9 s) | 1.32e-3 | - | - | -
    256 | 6.4 s (5.0 s..6.7 s) | 2.71e-4 | - | - | -
   1024 | 35.1 s (32.2 s..38.9 s) | 7.13e-5 | - | - | -
  targets vs pbrt: not reached | not reached
cornell / pt-megakernel: floor 0.00e+0, mean ratio vs Mitsuba 0.9999/0.9997/1.0000, relBias -0.01%, block-mean max/rms 0.2%/0.1%, fit r2 0.929 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 322 ms (74 ms..395 ms) | 3.37e-2 | - | - | -
     16 | 524 ms (308 ms..602 ms) | 6.67e-3 | - | - | -
     64 | 1.4 s (1.3 s..1.5 s) | 1.32e-3 | - | - | -
    256 | 8.1 s (8.0 s..8.2 s) | 2.71e-4 | - | - | -
   1024 | 57.3 s (55.6 s..58.7 s) | 7.13e-5 | - | - | -
  targets vs pbrt: not reached | not reached
sponza-white / tgpt-wavefront: floor 0.00e+0, mean ratio vs Mitsuba 1.0003/1.0009/1.0004, relBias 0.05%, block-mean max/rms 2.6%/0.5%, fit r2 1.000 (5 pts), repeats 1, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 2.8 s (2.8 s..2.8 s) | 1.11e+0 | - | - | -
     16 | 9.9 s (9.9 s..9.9 s) | 2.98e-1 | - | - | -
     64 | 38.2 s (38.2 s..38.2 s) | 7.34e-2 | - | - | -
    256 | 2.6 min (2.6 min..2.6 min) | 1.84e-2 | - | - | -
    512 | 5.1 min (5.1 min..5.1 min) | 9.65e-3 | - | - | -
  targets vs pbrt: not reached | not reached
sponza-white / tgpt-megakernel: floor 0.00e+0, mean ratio vs Mitsuba 0.0000/0.0000/0.0000, relBias 0.00%, block-mean max/rms 0.0%/0.0%, fit r2 - (0 pts), repeats 0, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
  targets vs pbrt: not reached | not reached
sponza-white / mutracer: floor 0.00e+0, mean ratio vs Mitsuba 1.0001/1.0008/1.0003, relBias 0.04%, block-mean max/rms 4.6%/0.7%, fit r2 0.998 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 392 ms (391 ms..427 ms) | 2.18e+0 | - | - | -
     16 | 2.3 s (2.3 s..2.4 s) | 5.16e-1 | - | - | -
     64 | 17.2 s (15.6 s..17.7 s) | 1.26e-1 | - | - | -
    256 | 1.4 min (1.3 min..1.4 min) | 3.15e-2 | - | - | -
    512 | 2.9 min (2.6 min..3.1 min) | 1.60e-2 | - | - | -
  targets vs pbrt: not reached | not reached
sponza-white / pt-auto: floor 0.00e+0, mean ratio vs Mitsuba 1.0008/1.0014/1.0008, relBias 0.10%, block-mean max/rms 4.8%/0.6%, fit r2 0.984 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 502 ms (453 ms..544 ms) | 2.14e+0 | - | - | -
     16 | 1.3 s (1.1 s..1.3 s) | 5.05e-1 | - | - | -
     64 | 7.4 s (7.3 s..7.9 s) | 1.24e-1 | - | - | -
    256 | 51.2 s (50.5 s..51.9 s) | 3.09e-2 | - | - | -
    512 | 1.8 min (1.8 min..1.8 min) | 1.57e-2 | - | - | -
  targets vs pbrt: not reached | not reached
sponza-white / pt-megakernel: floor 0.00e+0, mean ratio vs Mitsuba 1.0008/1.0014/1.0008, relBias 0.10%, block-mean max/rms 4.8%/0.6%, fit r2 0.989 (5 pts), repeats 3, valid false
  spp | wall median (min..max) | relMSE Mitsuba | relMSE pbrt | corrected Mitsuba | corrected pbrt
      4 | 452 ms (442 ms..514 ms) | 2.14e+0 | - | - | -
     16 | 1.3 s (1.3 s..1.3 s) | 5.05e-1 | - | - | -
     64 | 8.5 s (8.5 s..9.3 s) | 1.24e-1 | - | - | -
    256 | 57.5 s (55.0 s..1.0 min) | 3.09e-2 | - | - | -
    512 | 2.1 min (2.0 min..2.2 min) | 1.57e-2 | - | - | -
  targets vs pbrt: not reached | not reached
