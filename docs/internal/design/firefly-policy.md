# Firefly and non-finite policy (P2.16)

Status: built, both schedulers, opt-in. The defaults are the maintainer's call after the A/B at the bottom (issue #56).

## What exists

Two integrator options (`PtIntegratorOptions`, resolved in `resolveIntegratorOptions`):

| option | values | default | effect |
|---|---|---|---|
| `nonFinite` | `'keep'`, `'zero'` | `'keep'` | `'zero'`: a contribution with a NaN or infinite lane is dropped as a whole (`rtIsFinite3`, exponent-bit test, V360) |
| `sampleClamp` | `'none'`, `'all'`, `'indirect'` | `'none'` | luminance (Rec. 709) of one contribution limited to `sampleClampMax` (default 10) by scaling RGB, so hue is kept |
| `sampleClampMax` | number > 0 | 10 | scene-referred luminance limit |

"Contribution" is what is added to the radiance: `beta * Le` (emission, sky, sun seen by a path), `beta * Ld` (one next-event sample, visibility
included), the `ptTerminate` hook value, and the ReSTIR GI term. Everything goes through one WGSL function, `ptTame(c, depth, pixel)`
(`outputs-wgsl.ts`, `ptPolicyWgsl`), called at those sites in the megakernel (`integrator-wgsl.ts`) and in the wavefront shade kernel
(`wavefront-wgsl.ts`). `depth` is the number of scattering vertices before the light's own connection: emission / sky at path depth d, next-event
light at shading vertex v. `indirect` means `depth >= 1`: the first-vertex direct light and emitters seen by the camera are never clamped.

Order inside `ptTame`: non-finite test first (a NaN would make every comparison false), then the clamp. A clamp alone does not repair a NaN, and an
infinite lane scaled by `limit / inf` becomes NaN: pair the clamp with `nonFinite: 'zero'`.

Why a per-contribution clamp and not a per-sample one: it needs no extra state, it works on the wavefront where a sample is spread over kernels, and
the common real-time form (clamp indirect light) is exactly a clamp of the contributions that carry depth >= 1.

## Equivalence of the two schedulers

The megakernel clamps `beta * ptSampleLd(...)`, which already contains the shadow test. The wavefront clamps `beta * ld.contrib` when it queues the
shadow ray, before the shadow kernel multiplies visibility. For a 0 / 1 visibility the two are the same number; with the weighted cutout shadow modes
(`alphaShadow` `transmit`, `coverage`, ...) they differ (clamp before or after a fractional weight). Per-pixel agreement on Cornell with
`nonFinite zero` + `indirect` limit 0.4: max relative pixel difference 1.4e-6, identical clamp counts (`--page policy-check`).

## Counters

With `integrator.counters`, word `PT_COUNTER.policy` (11, the last of the 12 words) holds two 16-bit counts per pixel, summed over samples: low half
dropped non-finite contributions, high half clamped contributions (each wraps at 65535; fine below ~4000 spp of a firefly-heavy pixel).
`PtCounterSummary.nonFinite` / `.clamped` are per-path means. A packed word keeps `PT_COUNTER_WORDS` and every existing counters kernel unchanged.

## Use in the real-time chain (issue #40)

`bench/nrc/pipeline-session.ts` can build a second, `sampleClamp: 'indirect'` kernel per arm and switch to it while the camera moves (`movingClamp`, page arg `?clampMoving=<limit>`, default off; DIVERGES V505-V507). Result on the Classroom pan (TASKS N11.13): limit 10 touches about 6 values per 480 x 270 frame and changes no denoised / final number; limit 3 cuts the raw relMSE 22-48% but the denoised one 0.7-4% for -1.1..-1.7% raw bias; limit 1 worsens the denoised FLIP. Recommendation: leave it off; the chain's SVGF + upscaler already absorb the rare fireflies the clamp removes.

## Refused combinations

`volumes` (the medium radiance sites are not wrapped), `spectral` with a clamp (the lanes are wavelengths; `nonFinite` alone is allowed), `frame` with
`sampleClamp: 'all'` (it clamps the depth-0 emission the demodulated planes do not see, so they would not sum to the beauty; `'indirect'` is fine).

## Hazards the A/B showed

- `'all'` clamps a directly seen emitter. On Cornell (lamp luminance far above 10) it reads -17% (relBias) at limit 10 and -43% at limit 3. Use it only
  where no emitter is on screen, or prefer `'indirect'`.
- `'indirect'` leaves Cornell untouched at limits 3 and 10 (0 clamps per path): no cost where there are no fireflies.


### cornell 128x128 (control), reference 2048 spp

`zero`, `ind10`, `ind3` give the same image as `none` at 16 / 64 / 256 spp (relMSE 0.0071 / 0.0014 / 3.0e-4, relBias +0.001%, 0 clamps per path): no quality cost where there are no fireflies. `all10` reads relBias -16.7% and `all3` -43% (the lamp seen by the camera is clamped).

## Quality A/B results (2026-12-02, best effort)

### sponza-glossy (polished metal floor, satin columns), own film, megakernel

reference = default integrator, 1024 spp, seed A; variants seed B, counters on. Run on a loaded Mac (load 25-35, other agents on the GPU): quality numbers only, no timing. Variants: `none` = default, `zero` = nonFinite zero, `ind<C>` / `all<C>` = sampleClamp indirect / all with limit C, `zind3` = zero + ind3.

| scene | spp | variant | relMSE | relBias % | firefly % | FLIP mean | FLIP max | non-finite px | dropped/path | clamped/path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sponza-glossy | 16 | all10 | 0.5602 | -1.696 | 1.073 | 0.2405 | 0.864 | 0 | 0.00000 | 4.57e-4 |
| sponza-glossy | 16 | ind10 | 0.5602 | -1.521 | 1.073 | 0.2404 | 0.864 | 0 | 0.00000 | 2.54e-4 |
| sponza-glossy | 16 | ind3 | 0.3077 | -7.919 | 0.490 | 0.2295 | 0.869 | 0 | 0.00000 | 0.01331 |
| sponza-glossy | 16 | none | 5.3091 | -0.020 | 1.112 | 0.2409 | 0.870 | 0 | 0.00000 | 0.00000 |
| sponza-glossy | 16 | zero | 5.3091 | -0.020 | 1.112 | 0.2409 | 0.870 | 0 | 0.00000 | 0.00000 |
| sponza-glossy | 16 | zind3 | 0.3077 | -7.919 | 0.490 | 0.2295 | 0.869 | 0 | 0.00000 | 0.01331 |
| sponza-glossy | 64 | all10 | 0.1452 | -1.713 | 0.221 | 0.1687 | 0.820 | 0 | 0.00000 | 4.57e-4 |
| sponza-glossy | 64 | ind10 | 0.1452 | -1.535 | 0.221 | 0.1687 | 0.820 | 0 | 0.00000 | 2.54e-4 |
| sponza-glossy | 64 | ind3 | 0.0851 | -7.911 | 0.017 | 0.1574 | 0.827 | 0 | 0.00000 | 0.01331 |
| sponza-glossy | 64 | none | 1.8817 | 0.012 | 0.289 | 0.1715 | 0.847 | 0 | 0.00000 | 0.00000 |
| sponza-glossy | 64 | zero | 1.8817 | 0.012 | 0.289 | 0.1715 | 0.847 | 0 | 0.00000 | 0.00000 |
| sponza-glossy | 64 | zind3 | 0.0851 | -7.911 | 0.017 | 0.1574 | 0.827 | 0 | 0.00000 | 0.01331 |
| sponza-glossy | 256 | all10 | 0.0435 | -1.734 | 0.004 | 0.1091 | 0.789 | 0 | 0.00000 | 4.57e-4 |
| sponza-glossy | 256 | ind10 | 0.0435 | -1.557 | 0.004 | 0.1091 | 0.789 | 0 | 0.00000 | 2.54e-4 |
| sponza-glossy | 256 | ind3 | 0.0310 | -7.925 | 0.000 | 0.1364 | 0.818 | 0 | 0.00000 | 0.01331 |
| sponza-glossy | 256 | none | 0.6740 | 0.007 | 0.057 | 0.1135 | 0.801 | 0 | 0.00000 | 0.00000 |
| sponza-glossy | 256 | zero | 0.6740 | 0.007 | 0.057 | 0.1135 | 0.801 | 0 | 0.00000 | 0.00000 |
| sponza-glossy | 256 | zind3 | 0.0310 | -7.925 | 0.000 | 0.1364 | 0.818 | 0 | 0.00000 | 0.01331 |

### IORTestGrid-notex-A (glass spheres under the sky, caustic paths), own film

reference = default integrator, 2048 spp, seed A; variants seed B. Run on a loaded Mac (load 25-35, other agents on the GPU): quality numbers only, no timing. Variants: `none` = default, `zero` = nonFinite zero, `ind<C>` / `all<C>` = sampleClamp indirect / all with limit C, `zind3` = zero + ind3.

| scene | spp | variant | relMSE | relBias % | firefly % | FLIP mean | FLIP max | non-finite px | dropped/path | clamped/path |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IORTestGrid-notex-A | 16 | all10 | 0.0359 | -0.648 | 0.003 | 0.0599 | 0.970 | 0 | 0.00000 | 5.13e-4 |
| IORTestGrid-notex-A | 16 | ind10 | 0.0359 | -0.648 | 0.003 | 0.0599 | 0.970 | 0 | 0.00000 | 5.13e-4 |
| IORTestGrid-notex-A | 16 | ind3 | 0.0164 | -2.371 | 0.001 | 0.0641 | 0.978 | 0 | 0.00000 | 0.00150 |
| IORTestGrid-notex-A | 16 | none | 0.0540 | 0.040 | 0.003 | 0.0596 | 0.970 | 0 | 0.00000 | 0.00000 |
| IORTestGrid-notex-A | 16 | zero | 0.0540 | 0.040 | 0.003 | 0.0596 | 0.970 | 0 | 0.00000 | 0.00000 |
| IORTestGrid-notex-A | 16 | zind3 | 0.0164 | -2.371 | 0.001 | 0.0641 | 0.978 | 0 | 0.00000 | 0.00150 |
| IORTestGrid-notex-A | 64 | all10 | 0.0070 | -0.657 | 6.10e-4 | 0.0329 | 0.748 | 0 | 0.00000 | 5.13e-4 |
| IORTestGrid-notex-A | 64 | ind10 | 0.0070 | -0.657 | 6.10e-4 | 0.0329 | 0.748 | 0 | 0.00000 | 5.13e-4 |
| IORTestGrid-notex-A | 64 | ind3 | 0.0062 | -2.360 | 0.000 | 0.0438 | 0.971 | 0 | 0.00000 | 0.00150 |
| IORTestGrid-notex-A | 64 | none | 0.0102 | 0.007 | 0.001 | 0.0316 | 0.767 | 0 | 0.00000 | 0.00000 |
| IORTestGrid-notex-A | 64 | zero | 0.0102 | 0.007 | 0.001 | 0.0316 | 0.767 | 0 | 0.00000 | 0.00000 |
| IORTestGrid-notex-A | 64 | zind3 | 0.0062 | -2.360 | 0.000 | 0.0438 | 0.971 | 0 | 0.00000 | 0.00150 |
| IORTestGrid-notex-A | 256 | all10 | 0.0018 | -0.657 | 0.000 | 0.0208 | 0.713 | 0 | 0.00000 | 5.13e-4 |
| IORTestGrid-notex-A | 256 | ind10 | 0.0018 | -0.657 | 0.000 | 0.0208 | 0.713 | 0 | 0.00000 | 5.13e-4 |
| IORTestGrid-notex-A | 256 | ind3 | 0.0046 | -2.358 | 0.000 | 0.0371 | 0.965 | 0 | 0.00000 | 0.00150 |
| IORTestGrid-notex-A | 256 | none | 0.0021 | 0.006 | 6.10e-4 | 0.0178 | 0.538 | 0 | 0.00000 | 0.00000 |
| IORTestGrid-notex-A | 256 | zero | 0.0021 | 0.006 | 6.10e-4 | 0.0178 | 0.538 | 0 | 0.00000 | 0.00000 |
| IORTestGrid-notex-A | 256 | zind3 | 0.0046 | -2.358 | 0.000 | 0.0371 | 0.965 | 0 | 0.00000 | 0.00150 |

Reading: on `sponza-glossy` the indirect clamp at 10 cuts relMSE 9.5x at 16 spp, 13x at 64 and 15x at 256 (5.31 -> 0.56, 1.88 -> 0.145, 0.674 -> 0.0435) for a relBias of -1.5%; limit 3 cuts it another 1.5-2x but costs -7.9% and at 256 spp its mean FLIP is worse than `none` (0.136 vs 0.114): too aggressive here. On the glass grid limit 10 changes little (relMSE 0.054 -> 0.036 at 16 spp, -0.65% bias, 5e-4 clamps per path) and limit 3 over-clamps (-2.4%, worse than `none` at 256 spp). `nonFinite: 'zero'` equals `none` on every scene here (none produces a non-finite value; the closed-form `policy-check` is its test). Max FLIP barely moves (it is edge error, not fireflies). If presets are flipped, a starting point is `indirect` at 10 for real time only; `zero` is free in quality.

## A/B for the maintainer

Quality (this machine, best effort; numbers in TASKS P2.16 and the PR):

```
node bench/runner/run.ts --page policy-ab --timeout 1500000 --args scene=sponza-glossy film=0 refSpp=2048 spp=256 snapshots=16,64 variants=none,zero,ind10,all10,ind3,zind3
node bench/adapters/policy-ab.ts --run bench/results/incoming/<run-id>
```

Read per spp: relMSE, relBias, firefly %, mean and max FLIP against our own converged default image (different seed). A clamp wins if relMSE, firefly %
and max FLIP fall at 16 / 64 spp by more than its relBias costs at 256 spp. `none` is the noise floor of the unclamped integrator at that spp.

Time: QUIET-PASS.md row P2.16 (`pt-mk-nf`, `pt-mk-clamp-ind`, `pt-mk-tame` and the `pt-wf-*` twins against their scheduler's default).

Preset suggestion, not applied: `mode: 'preview'` and `'realtime'` would take `nonFinite: 'zero'` (unbiased on finite values, one bit test per contribution) and,
for real time only, `sampleClamp: 'indirect'`. `reference` stays `keep` / `none` by construction. Flipping them is the maintainer's decision after the A/B.
