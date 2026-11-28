# Shoot-out captures

Captures of our real-time frames for scoring denoisers offline: the noisy 1-spp signals and guides, plus a
many-sample reference of the same signal. They use den's capture format (`docs/research/rt-denoiser/CAPTURE-FORMAT.md`
in the denoiser repo), so den's replay, scorecard and the native harness read them as they are.

Design notes: `docs/internal/design/denoiser-shootout.md`, section 2.

## Make one

One capture per command, from the denoiser checkout, inside its GPU lock (10 minutes at most):

```
cd <denoiser> && tools/gpu-lock.sh "me export" timeout 600 env PT_CAPTURE_ROOT=C:/dev/pt-shootout \
  node <pathtracer>/bench/runner/run.ts --page shootout-export --gpu nvidia --no-lock --no-csv --load-wait 0 \
  --timeout 590000 --args scene=sponza-lamps path=still frames=48
```

Then check it:

```
node tools/rt-capture/validate.mjs C:/dev/pt-shootout/captures/pt-sponza-lamps-still
```

| capture | args |
|---|---|
| `pt-sponza-lamps-still` | `scene=sponza-lamps path=still` |
| `pt-sponza-lamps-orbit` | `scene=sponza-lamps path=orbit` |
| `pt-sponza-lamps-switch` | `scene=sponza-lamps path=switch` (lamps go off at frame 24) |
| `pt-sponza-glossy-still` | `scene=sponza-glossy path=still` |
| `pt-sponza-glossy-orbit` | `scene=sponza-glossy path=orbit` |
| `pt-cornell-still` | `scene=cornell path=still` |
| `pt-cornell-orbit` | `scene=cornell path=orbit` |

Scenes need their web export first: `node bench/adapters/export-scenes.ts sponza-lamps` (and `sponza-glossy`, `cornell`).
A fresh checkout also needs `bench/assets/generated` and `bench/assets/downloads` copied from a prepared one.

## Things to know

- The page only writes new folders. It never overwrites or deletes a capture, so if a run dies half way, remove the
  half-written folder yourself before running again.
- Each frame is one 1-spp sample at the pixel centre (no camera jitter). The reference is the mean of `referenceSpp`
  samples of the same pixel, so it is the expectation of the very same signal.
- The reference size is picked from a timing run at the start so the capture fits the page's `budget` (470 s).
  It is lowered, never exceeded. The value used is `referenceSpp` in `capture.json`.
- A pixel's whole path is either diffuse or specular, so one of the two planes is 0 there. Only metals and glass have
  a specular signal. A hit distance of 0 means a miss or "other class".
- `f0` is the specular factor (F0), not Karis's E term, and the manifest says so (`demodulation.specular: 'f0'`).
  Sky pixels have depth 1, view z of minus far and a zero normal.
- Shadows have no buffers (the frame planes hold no shadow ray result): use den's golden G2 for those.
- `emission` is an extra buffer: light the demodulation skips (lamps seen directly, sky). `diffuse * albedo +
  specular * f0 + emission` is the beauty, checked on every frame to 1e-4.

## Page arguments

`scene`, `path` (`still`, `orbit`, `switch`), `frames` (48), `refSpp` (most you want: 2048, or 256 for `orbit`),
`minSpp` (64), `budget` (470 s), `switchFrame` (24), `name`, `res` (960x540).
