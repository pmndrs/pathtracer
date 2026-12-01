# NRC in the VkNRC configuration (TASKS N6, issue #46)

Page `nrc-study` with `config=vknrc` (and the demo `nrc-live` with `?config=vknrc` or its **VkNRC configuration** button) on
`sponza-white-vknrc`. The configuration lives in `bench/nrc/vknrc.ts` and every departure from VkNRC is DIVERGES V530-V535
(design only, D29: VkNRC's source was not opened). Quality only: plain-PT timings below the tables are not quoted, the Mac
was at load 27-47 (shared, ~8 other agents), and the equal-time judgement is in QUIET-PASS.md.

## What the configuration is

| Piece | `config=vknrc` | Source of the choice |
|---|---|---|
| Scene | `sponza-white-vknrc`: diffuse, constant sky 10, no sun, `maxDepth` 7, no Russian roulette | VkNRC lighting (N-I7, N-I11) |
| Display paths | end where the area spread exceeds c = 0.01 (`termination=spread`), answered by the cache | VkNRC / paper Sec. 3.4 |
| Training paths | one 8 x 4 unit (the 32 lanes of one subgroup) in 32 per frame, p = 3.1% (`trainSelect=subgroup`, V530) | VkNRC: per subgroup, p = 0.03 |
| Training suffix | 4 recorded vertices, tail = the cache's own prediction (self-training, V531, V532) | VkNRC |
| Steps | 4 x 16,384 records per frame (`steps=4`, `batch=16384`), Adam lr 0.002 | VkNRC / paper |
| Network | 64 -> 5 x 64 -> 3 ReLU, triangle-wave encoding x 12 octaves, He-normal weights, EMA off | VkNRC |
| Scheduler | our megakernel with the training paths in the render pass (V533; not the wavefront) | scope |
| Resolution | 1280 x 720, and "ratio 2" = 640 x 360 internal (V535; judged at the internal size) | issue #46 |

## Method

Static camera (the scene's own view), sgm f16 network (Chrome flagged, M5 Pro). Reference: our own plain path tracer at 128 spp
at the same film and path length (`ref=ours`; no Mitsuba PFM exists for `sponza-white-vknrc`, TASKS N6.4). Plain PT gets **1 spp
per frame** (`plainSpp=1`): equal samples per pixel, no timing in the verdict. Each arm is run cold (fresh network, accumulating from
frame 0) and warm (100 frames of training, then a restart of both images). relMSE is the repo's metric (`compareImages`), bias is
the signed relative mean. Command (one arm):

```
node bench/runner/run.ts --page nrc-study --no-lock --args config=vknrc res=640x360 frames=1,4,16,64 warm=100 refSpp=128 upload=0 flip=0 ref=ours plainSpp=1 [one departure, e.g. termination=fixed]
```

**The reference's own noise is a floor.** Plain 1 spp reads relMSE 6.14, so a 128 spp reference adds about 6.14 / 128 = 0.048 to
every number on both sides. Floor-adjusted ratios (nrc - 0.048) / (plain - 0.048) are given in the headline table; the f64 column
is mostly floor for the cache.

## Headline: the VkNRC configuration against plain PT at equal spp (warm cache, seed 1)

| frames accumulated | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| 640 x 360 NRC / plain relMSE | 2.98 / 6.14 | 0.680 / 1.49 | 0.163 / 0.354 | 0.0623 / 0.106 |
| 1280 x 720 NRC / plain relMSE | 2.89 / 6.14 | 0.666 / 1.48 | 0.157 / 0.351 | 0.0594 / 0.104 |
| ratio, raw (640 / 1280) | 2.06x / 2.12x | 2.19x / 2.22x | 2.17x / 2.24x | 1.70x / 1.75x |
| ratio, floor-adjusted (640) | 2.06x | 2.3x | 2.7x | 4.0x |
| warm bias (640) | +2.1% | -0.55% | +0.8% | +0.61% |
| warm bias (1280) | +0.69% | -0.48% | +0.35% | +0.44% |

- **The cache gives about 2.1x lower error per sample at 1 spp, 2.7x at 16 frames and 4x at 64 frames once the reference floor is
  removed**, at both resolutions. Per-pixel error is the same at ratio 2 (the cache is a per-pixel estimator; ratio 2 has 4x fewer
  queries and so costs ~4x less per frame).
- **Bias of the warm cache is under 1% (a single run reads up to 2%)**; plain PT is unbiased by construction. The Mitsuba-checked
  mean of this scene is 0.3044 (N6.2), ours 0.3041 at 1024 spp and 0.3114 for the cold demo after 89 frames (+2.4%, the cold
  start's bias carried in the running mean).
- **Still-camera stability** (median relative change of a luminance between consecutive single frames, new seed each frame):
  NRC 1.19-1.23, plain at 1 spp 1.74-1.75 at both resolutions, i.e. **-30% flicker** (N6c measured -38% with the other settings).

## One departure at a time (640 x 360, seed 1; 1280 x 720 rows agree)

Warm relMSE (nrc; plain is 6.14 / 1.49 / 0.354 / 0.106 for every row) and warm bias at f1 / f4 / f16 / f64:

| arm (departure from the preset) | f1 | f4 | f16 | f64 | warm bias f64 |
|---|---|---|---|---|---|
| **base (VkNRC)** | 2.98 | 0.680 | 0.163 | 0.0623 | +0.61% |
| `termination=fixed` (no spread: queryDepth 1) | 2.91 | 0.674 | 0.163 | 0.0638 | +0.74% |
| `trainSelect=tile` (8 x 8, 1 in 16, 6.25%) | 2.89 | 0.682 | 0.162 | 0.0617 | +0.20% |
| `ema=warmup` | 2.93 | 0.684 | 0.162 | 0.0628 | +0.60% |
| `outputInit=zero` | 2.95 | 0.677 | 0.162 | 0.0614 | +0.69% |
| `ema=warmup outputInit=zero` (N6f, our default) | 2.94 | 0.684 | 0.161 | 0.0615 | +0.76% |
| `steps=2` | 2.91 | 0.683 | 0.167 | 0.0663 | +0.51% |
| `trainDepth=2` | 2.97 | 0.684 | 0.171 | 0.0696 | +1.2% |
| `trainDepth=6` | 2.95 | 0.680 | 0.160 | 0.0610 | +0.26% |
| our default cache on this scene (`steps=4`) | 2.90 | 0.677 | 0.160 | 0.0619 | +0.65% |

Three seeds (network initialisation; 1, 2, 3) of base / fixed / tile at 640 x 360, f1 and f64:
base 2.98 / 2.94 / 2.96 and 0.0623 / 0.0614 / 0.0618; fixed 2.91 / 2.90 / 2.91 and 0.0638 / 0.0631 / 0.0633; tile 2.89 / 2.91 / 2.88
and 0.0617 / 0.0614 / 0.0624. Run-to-run spread is about 1%, so:

1. **Spread termination vs fixed depth 1:** spread is 1.7% worse at 1 frame and 2.5% better at 64 frames (10% after the floor), the
   same sign in all three seeds. It shortens display paths (fewer bounces traced, more light read from the cache) at the price
   of that cache's bias. A quality tie at this scene; its worth is cost, which is for QUIET-PASS.
2. **Subgroup (8 x 4, 1 in 32) vs tile (8 x 8, 1 in 16):** no measurable difference in any metric (all within the seed spread), cold or
   warm, although the subgroup unit trains half as many paths (V530). The room gate agrees (`nrc-check trainSelect=subgroup`: mean
   error 1.4e-5, max 2.5e-3).
3. **Steps:** 2 steps instead of 4 costs 6-10% at 64 frames and 14% at 16 frames cold. **Training depth:** 2 vertices is 12%
   worse at 64 frames and biased (+1.2%), 6 is 2% better with the best cold start. The suffix length matters more than the
   selection rule (V531).
4. **Warm-state quality does not depend on the initial weights or the EMA** (all within 1-2%).

## Cold start (fresh network, accumulating from frame 0)

| arm | f1 relMSE (seeds 1 / 2 / 3) | f1 bias | f4 | f16 | f64 | bias f64 |
|---|---|---|---|---|---|---|
| base (He weights, EMA off) | 6.02 / 3.38 / 3.25 | +41% / +4.9% / -7.6% | 1.36 / 0.87 / 1.35 | 0.358 / 0.253 / 0.370 | 0.122 / 0.098 / 0.125 | +2.6% / +0.4% / +2.2% |
| `ema=warmup outputInit=zero` (N6f) | 2.99 / 2.99 / 2.99 | -40% (all) | 0.758 / 0.781 / 0.799 | 0.235 / 0.244 / 0.266 | 0.084 / 0.090 / 0.095 | 0% / -0.1% / +0.2% |
| plain PT at 1 spp / frame | 6.14 | 0 | 1.49 | 0.354 | 0.106 | 0% |

- **A fresh VkNRC-initialised network is a lottery for the first frame** (He-normal output: +41%, +5%, -8% bias by seed; relMSE up to
  the plain level) and then converges to the warm level by frame 16-64. N6f's zero output layer is deterministic (-40%: it
  predicts 0, the image is the display path's own light) and has 1.1-1.8x lower error at frame 4 and up to 1.5x at frame 16 (by seed). Neither is
  better than plain PT at frame 1; both are by frame 4 (N6f) / 16 (VkNRC).

## Training records at ratio 2

At 640 x 360 the demo shows 27.4k training records per frame after 89 frames (8,640 subgroup-unit paths x up to 4 vertices, minus
ones that escape early), so the four 16,384-record batches draw with repetition from fewer than 4 x 16k records; at 1280 x 720
there are about 4x as many. The errors above do not change with it (rows agree), so the step budget, not the record count, is the
limit at both sizes.

## What is not measured here

- **Equal time.** `ms_cache_frame` / `ms_plain_spp` are in the CSV rows but unusable (load 27-47, repeated 2-3x apart). Queued:
  QUIET-PASS.md row N6.
- **Mitsuba.** `bench/references/sponza-white-vknrc/` has no PFM (it would take hours at 720p on this Mac). The scene mean matches
  Mitsuba's 320 x 180 render (N6.2). Queued as TASKS N6.4.
- **A wavefront cache** (the issue's "wavefront path tracer"): `NrcCache` runs on the megakernel; the radiance hook exists on both
  schedulers (N6d) but the cache's per-pass storage buffers do not fit the wavefront shade kernel on Apple (TASKS N6.3).
- **FLIP** (`flip=1`): off for these runs (JS FLIP at 720p is ~10 s per image and there are 16 per run); the relMSE / bias numbers
  above are the verdict, FLIP is one flag away.
- **A moving camera**, glossy scenes and the real-time chain are N6c / N6x / M9 (`nrc-study scenario=adapt`, `nrc-pipeline`).
