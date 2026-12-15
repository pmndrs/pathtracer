# tex-lod (issue #52): ray-cone curvature spread and anisotropic footprints

Page `tex-lod-check` (`node bench/runner/run.ts --page tex-lod-check --no-lock --load-wait 0 --args upload=1`), Apple M5 Pro, Chrome 159, 2026-12-15. Quality numbers only (the machine was
shared, load 4-90: no timing here, see the QUIET-PASS row). 192 x 144 films, emission-only scenes (the pixel is the filtered texel, no shading noise), maxDepth 1 (plane) / 4 (mirror).
Reference: level-0 lookups at 4096 spp (box filtered by the pixel jitter); its own noise floor (two seeds) is 2.4e-7 / 6.3e-6 / 2.9e-7 relMSE, far under every row.
Each cell: 32 frames of ONE sample per pixel on hashed seeds (`hashSeed(1000 + s)`), masked to the floor (plane) or the mirror ball (mirror).
`frame relMSE` = mean over frames of the per-pixel `(t - r)^2 / (r^2 + 0.01)`; `frame FLIP` = LDR-FLIP of 8 frames; `bias` = relMSE of the 32-frame mean minus its noise (per-pixel variance / 32).
Control pair (`cone@1` on a second seed set, frame relMSE ratio): plane 0.990, mirror 0.993, plane-xf 1.009.

A prefilter AND the pixel jitter both blur, so the right cone scale (`textureConeScale`) is below 1 and depends on the filter: compare each variant at ITS best scale.

## Best scale per variant (ratio against the isotropic `cone` at its own best scale; below 1 is better)


### plane

| variant | best scale (relMSE) | frame relMSE | x cone | best scale (FLIP) | frame FLIP | x cone |
|---|---|---|---|---|---|---|
| lod0 | 1 | 0.3849 | 1.748 | 1 | 0.1756 | 1.677 |
| cone | 0.5 | 0.2201 | 1.000 | 0.5 | 0.1047 | 1.000 |
| cone-curv | 0.5 | 0.2201 | 1.000 | 0.5 | 0.1047 | 1.000 |
| cone-grad | 0.5 | 0.2046 | 0.929 | 1 | 0.0965 | 0.921 |
| cone-taps | 0.5 | 0.2025 | 0.920 | 1 | 0.0967 | 0.923 |
| cone-curv-grad | 0.5 | 0.2046 | 0.929 | 1 | 0.0965 | 0.921 |
| cone-curv-taps | 0.5 | 0.2025 | 0.920 | 1 | 0.0967 | 0.923 |

### plane-xf

| variant | best scale (relMSE) | frame relMSE | x cone | best scale (FLIP) | frame FLIP | x cone |
|---|---|---|---|---|---|---|
| lod0 | 1 | 0.3797 | 1.856 | 1 | 0.1705 | 1.626 |
| cone | 0.5 | 0.2046 | 1.000 | 0.5 | 0.1049 | 1.000 |
| cone-curv | 0.5 | 0.2046 | 1.000 | 0.5 | 0.1049 | 1.000 |
| cone-grad | 1 | 0.1738 | 0.849 | 1 | 0.0899 | 0.857 |
| cone-taps | 1 | 0.1754 | 0.857 | 1 | 0.0902 | 0.861 |
| cone-curv-grad | 1 | 0.1738 | 0.849 | 1 | 0.0899 | 0.857 |
| cone-curv-taps | 1 | 0.1754 | 0.857 | 1 | 0.0902 | 0.861 |

### mirror

| variant | best scale (relMSE) | frame relMSE | x cone | best scale (FLIP) | frame FLIP | x cone |
|---|---|---|---|---|---|---|
| lod0 | 1 | 0.2145 | 1.820 | 1 | 0.1022 | 1.470 |
| cone | 1 | 0.1179 | 1.000 | 1 | 0.0695 | 1.000 |
| cone-curv | 0.5 | 0.09779 | 0.830 | 1 | 0.0552 | 0.794 |
| cone-grad | 1 | 0.1378 | 1.169 | 1 | 0.0787 | 1.131 |
| cone-taps | 1 | 0.1353 | 1.148 | 1 | 0.0775 | 1.115 |
| cone-curv-grad | 1 | 0.09618 | 0.816 | 1 | 0.0521 | 0.750 |
| cone-curv-taps | 1 | 0.09777 | 0.829 | 1 | 0.0518 | 0.745 |

## Every cell

`noise` and `bias` are parts of the 32-frame mean's relMSE.


### plane

| variant@scale | frame relMSE | mean relMSE | noise | bias | frame FLIP | mean FLIP |
|---|---|---|---|---|---|---|
| lod0 | 0.3849 | 0.01177 | 0.012 | 0 | 0.1756 | 0.0366 |
| cone@1 | 0.3663 | 0.2525 | 0.00367 | 0.249 | 0.1280 | 0.1175 |
| cone@0.5 | 0.2201 | 0.06369 | 0.00505 | 0.0586 | 0.1047 | 0.0603 |
| cone@0.25 | 0.2246 | 0.01791 | 0.00667 | 0.0112 | 0.1222 | 0.0379 |
| cone@0.125 | 0.2661 | 0.01007 | 0.00826 | 0.00181 | 0.1429 | 0.0331 |
| cone-curv@1 | 0.3663 | 0.2525 | 0.00367 | 0.249 | 0.1280 | 0.1175 |
| cone-curv@0.5 | 0.2201 | 0.06369 | 0.00505 | 0.0586 | 0.1047 | 0.0603 |
| cone-curv@0.25 | 0.2246 | 0.01791 | 0.00667 | 0.0112 | 0.1222 | 0.0379 |
| cone-curv@0.125 | 0.2661 | 0.01007 | 0.00826 | 0.00181 | 0.1429 | 0.0331 |
| cone-grad@1 | 0.2152 | 0.0638 | 0.00488 | 0.0589 | 0.0965 | 0.0683 |
| cone-grad@0.5 | 0.2046 | 0.01544 | 0.0061 | 0.00934 | 0.1139 | 0.0364 |
| cone-grad@0.25 | 0.2485 | 0.009274 | 0.00772 | 0.00156 | 0.1378 | 0.0326 |
| cone-grad@0.125 | 0.2956 | 0.009553 | 0.00923 | 0.000327 | 0.1540 | 0.0336 |
| cone-taps@1 | 0.2178 | 0.06706 | 0.00486 | 0.0622 | 0.0967 | 0.0703 |
| cone-taps@0.5 | 0.2025 | 0.01611 | 0.00601 | 0.0101 | 0.1122 | 0.0382 |
| cone-taps@0.25 | 0.2439 | 0.009205 | 0.00757 | 0.00163 | 0.1358 | 0.0324 |
| cone-taps@0.125 | 0.2898 | 0.009369 | 0.00905 | 0.000324 | 0.1529 | 0.0334 |
| cone-curv-grad@1 | 0.2152 | 0.0638 | 0.00488 | 0.0589 | 0.0965 | 0.0683 |
| cone-curv-grad@0.5 | 0.2046 | 0.01544 | 0.0061 | 0.00934 | 0.1139 | 0.0364 |
| cone-curv-grad@0.25 | 0.2485 | 0.009274 | 0.00772 | 0.00156 | 0.1378 | 0.0326 |
| cone-curv-grad@0.125 | 0.2956 | 0.009553 | 0.00923 | 0.000327 | 0.1540 | 0.0336 |
| cone-curv-taps@1 | 0.2178 | 0.06706 | 0.00486 | 0.0622 | 0.0967 | 0.0703 |
| cone-curv-taps@0.5 | 0.2025 | 0.01611 | 0.00601 | 0.0101 | 0.1122 | 0.0382 |
| cone-curv-taps@0.25 | 0.2439 | 0.009205 | 0.00757 | 0.00163 | 0.1358 | 0.0324 |
| cone-curv-taps@0.125 | 0.2898 | 0.009369 | 0.00905 | 0.000324 | 0.1529 | 0.0334 |

### plane-xf

| variant@scale | frame relMSE | mean relMSE | noise | bias | frame FLIP | mean FLIP |
|---|---|---|---|---|---|---|
| lod0 | 0.3797 | 0.01136 | 0.0119 | 0 | 0.1705 | 0.0345 |
| cone@1 | 0.316 | 0.2094 | 0.00344 | 0.206 | 0.1239 | 0.1145 |
| cone@0.5 | 0.2046 | 0.0577 | 0.00474 | 0.053 | 0.1049 | 0.0577 |
| cone@0.25 | 0.2167 | 0.01768 | 0.00642 | 0.0113 | 0.1209 | 0.0364 |
| cone@0.125 | 0.2606 | 0.009935 | 0.00809 | 0.00185 | 0.1393 | 0.0322 |
| cone-curv@1 | 0.316 | 0.2094 | 0.00344 | 0.206 | 0.1239 | 0.1145 |
| cone-curv@0.5 | 0.2046 | 0.0577 | 0.00474 | 0.053 | 0.1049 | 0.0577 |
| cone-curv@0.25 | 0.2167 | 0.01768 | 0.00642 | 0.0113 | 0.1209 | 0.0364 |
| cone-curv@0.125 | 0.2606 | 0.009935 | 0.00809 | 0.00185 | 0.1393 | 0.0322 |
| cone-grad@1 | 0.1738 | 0.04082 | 0.00429 | 0.0365 | 0.0899 | 0.0569 |
| cone-grad@0.5 | 0.1851 | 0.01019 | 0.00564 | 0.00455 | 0.1122 | 0.0324 |
| cone-grad@0.25 | 0.2382 | 0.007673 | 0.00744 | 0.000238 | 0.1349 | 0.0306 |
| cone-grad@0.125 | 0.2887 | 0.008756 | 0.00903 | 0 | 0.1501 | 0.0319 |
| cone-taps@1 | 0.1754 | 0.04404 | 0.00424 | 0.0398 | 0.0902 | 0.0597 |
| cone-taps@0.5 | 0.1825 | 0.01083 | 0.00554 | 0.0053 | 0.1100 | 0.0336 |
| cone-taps@0.25 | 0.2341 | 0.007711 | 0.0073 | 0.000409 | 0.1331 | 0.0306 |
| cone-taps@0.125 | 0.2847 | 0.008679 | 0.0089 | 0 | 0.1490 | 0.0318 |
| cone-curv-grad@1 | 0.1738 | 0.04082 | 0.00429 | 0.0365 | 0.0899 | 0.0569 |
| cone-curv-grad@0.5 | 0.1851 | 0.01019 | 0.00564 | 0.00455 | 0.1122 | 0.0324 |
| cone-curv-grad@0.25 | 0.2382 | 0.007673 | 0.00744 | 0.000238 | 0.1349 | 0.0306 |
| cone-curv-grad@0.125 | 0.2887 | 0.008756 | 0.00903 | 0 | 0.1501 | 0.0319 |
| cone-curv-taps@1 | 0.1754 | 0.04404 | 0.00424 | 0.0398 | 0.0902 | 0.0597 |
| cone-curv-taps@0.5 | 0.1825 | 0.01083 | 0.00554 | 0.0053 | 0.1100 | 0.0336 |
| cone-curv-taps@0.25 | 0.2341 | 0.007711 | 0.0073 | 0.000409 | 0.1331 | 0.0306 |
| cone-curv-taps@0.125 | 0.2847 | 0.008679 | 0.0089 | 0 | 0.1490 | 0.0318 |

### mirror

| variant@scale | frame relMSE | mean relMSE | noise | bias | frame FLIP | mean FLIP |
|---|---|---|---|---|---|---|
| lod0 | 0.2145 | 0.006876 | 0.0067 | 0.000177 | 0.1022 | 0.0229 |
| cone@1 | 0.1179 | 0.005063 | 0.00364 | 0.00142 | 0.0695 | 0.0184 |
| cone@0.5 | 0.1486 | 0.004746 | 0.00464 | 0.000106 | 0.0814 | 0.0189 |
| cone@0.25 | 0.1713 | 0.005436 | 0.00535 | 8.45e-05 | 0.0889 | 0.0202 |
| cone@0.125 | 0.1854 | 0.005913 | 0.00579 | 0.000123 | 0.0936 | 0.0211 |
| cone-curv@1 | 0.1241 | 0.06291 | 0.00197 | 0.0609 | 0.0552 | 0.0438 |
| cone-curv@0.5 | 0.09779 | 0.01372 | 0.00271 | 0.011 | 0.0572 | 0.0243 |
| cone-curv@0.25 | 0.1172 | 0.005274 | 0.00361 | 0.00166 | 0.0692 | 0.0186 |
| cone-curv@0.125 | 0.1438 | 0.004678 | 0.00449 | 0.00019 | 0.0790 | 0.0188 |
| cone-grad@1 | 0.1378 | 0.004449 | 0.0043 | 0.000148 | 0.0787 | 0.0184 |
| cone-grad@0.5 | 0.1656 | 0.005207 | 0.00518 | 3.14e-05 | 0.0876 | 0.0199 |
| cone-grad@0.25 | 0.1831 | 0.005798 | 0.00572 | 7.8e-05 | 0.0931 | 0.0208 |
| cone-grad@0.125 | 0.1941 | 0.006199 | 0.00606 | 0.000139 | 0.0967 | 0.0216 |
| cone-taps@1 | 0.1353 | 0.004455 | 0.00422 | 0.000233 | 0.0775 | 0.0185 |
| cone-taps@0.5 | 0.1638 | 0.005155 | 0.00512 | 3.72e-05 | 0.0870 | 0.0198 |
| cone-taps@0.25 | 0.1813 | 0.005734 | 0.00566 | 6.98e-05 | 0.0927 | 0.0208 |
| cone-taps@0.125 | 0.193 | 0.006161 | 0.00603 | 0.000135 | 0.0965 | 0.0216 |
| cone-curv-grad@1 | 0.09618 | 0.02373 | 0.00234 | 0.0214 | 0.0521 | 0.0302 |
| cone-curv-grad@0.5 | 0.1049 | 0.005462 | 0.00321 | 0.00225 | 0.0652 | 0.0182 |
| cone-curv-grad@0.25 | 0.1344 | 0.004341 | 0.0042 | 0.000144 | 0.0771 | 0.0184 |
| cone-curv-grad@0.125 | 0.1599 | 0.005026 | 0.005 | 2.98e-05 | 0.0853 | 0.0195 |
| cone-curv-taps@1 | 0.09777 | 0.0267 | 0.00229 | 0.0244 | 0.0518 | 0.0327 |
| cone-curv-taps@0.5 | 0.1033 | 0.005623 | 0.00315 | 0.00247 | 0.0641 | 0.0186 |
| cone-curv-taps@0.25 | 0.1332 | 0.004313 | 0.00416 | 0.000156 | 0.0765 | 0.0183 |
| cone-curv-taps@0.125 | 0.1585 | 0.004971 | 0.00495 | 1.96e-05 | 0.0848 | 0.0194 |

## Reading

- `plane` / `plane-xf` (grazing floor, the second with a rotated / scaled `uvTransform` on the slot): an elliptical footprint (`grad` and `taps` agree within 1%) cuts the frame error to 0.92x / 0.85x of the best isotropic cone in relMSE and FLIP; at the SAME scale (1) the isotropic cone is 1.7x / 1.8x worse (it blurs the whole major axis). Curvature changes nothing on a plane (bit-identical rows), as it must.
- `mirror` (a smooth ball reflecting the floor): curvature spread alone 0.83x relMSE / 0.79x FLIP; curvature + aniso 0.82x / 0.75x (taps 0.83x / 0.745x). Aniso WITHOUT curvature reads 1.15-1.17x WORSE there: the footprint after a convex mirror is too narrow, and the isotropic cone's blur happened to make up for it; the two belong together.
- Level 0 at 1 spp (`lod0`) is 1.75-1.86x the best isotropic cone's frame error (relMSE; FLIP 1.5-1.7x) and 1.9x the best elliptical one's on the floor: unbiased, so its 32-frame mean converges (bias 0), but each frame is noisier.
- The mirror's best scale with curvature is 0.5 (relMSE) / 1 (FLIP): the curvature term widens the cone, so FLIP (which sees edges) prefers the full pixel, relMSE a narrower one.
- Footprint check (same page, `check=footprint`, 1500 cases per backend on stretched / skewed planes and spheres): dp/du dp/dv 3.5e-7 relative, the footprint axes against `coneFootprintUv` 1.3e-6, major axis length `w / cos` and minor `w` to 3e-13 / 4e-8, curvature against the twin 1.1e-5 and exactly `1/R` on spheres (2.4e-7), `taps` lookup against `sampleAnisoTaps` 4.3e-3 (8-bit weights), a SOLID texture through the hardware-anisotropic `grad` sampler reads the constant to 2.5e-8 (so arrays + `textureSampleGrad` + `maxAnisotropy` 16 work on Apple/Metal in Chrome).
- Schedulers (`check=sched`): megakernel and wavefront are bit-identical per pixel (relpx 0) with curvature + aniso on `mirror` and on `plane-xf`, for both backends.
