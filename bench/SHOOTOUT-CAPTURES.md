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
| `pt-classroom-still` | `scene=hero-classroom path=still name=pt-classroom-still` (prepare it first: `python bench/hero/prepare.py classroom --blender <blender>`) |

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

`scene`, `path` (`still`, `orbit`, `switch`, `strafe`), `frames` (48), `refSpp` (most you want: 2048, or 256 for `orbit` and `strafe`),
`jitter` (`centre`, or `upscaler` for the jitter bench below), `ratio` (2: picks the length of the jitter sequence),
`minSpp` (64), `budget` (470 s), `switchFrame` (24), `name`, `res` (960x540).

## Made so far (RTX 3060 laptop, 2026-11-29)

All eight validate. Reference size depends on how fast the GPU was when the run started (a hot card runs the kernel
3 to 4 times slower), so the orbits that came out at 64 spp could do more on a cool card.

| capture | size | frames | reference spp | page time |
|---|---|---|---|---|
| `pt-sponza-lamps-still` | 960x540 | 48 | 2048 | 254 s |
| `pt-sponza-lamps-orbit` | 960x540 | 48 | 64 | 354 s |
| `pt-sponza-lamps-switch` | 960x540 | 48 | 2048 | 287 s |
| `pt-sponza-glossy-still` | 960x540 | 48 | 2048 | 247 s |
| `pt-sponza-glossy-orbit` | 960x540 | 48 | 64 | 245 s |
| `pt-cornell-still` | 512x512 | 48 | 2048 | 24 s |
| `pt-cornell-orbit` | 512x512 | 48 | 256 | 69 s |
| `pt-classroom-still` | 960x540 | 48 | 2048 | 106 s |

One reference sample of Sponza at 960x540 took 35 to 160 ms depending on the card's temperature.

## Jittered captures (jitter bench, den issue 51)

`jitter=upscaler` traces frame f at offset f of the upscaler's own jitter sequence and writes the offset to the frame's
`camera.jitter`. The guides are the jittered sample's. The reference is the average over the pixel area (the samples are
spread over the pixel), which is what a history over the jitter settles to. `path=strafe` moves the camera sideways by
0.15 m (sine, 120 frames per cycle), one reference per frame. The name gets `-jitter` appended.

| capture | args |
|---|---|
| `pt-sponza-white-still-jitter` | `scene=sponza-white path=still frames=64 jitter=upscaler res=640x360` |
| `pt-sponza-white-strafe-jitter` | `scene=sponza-white path=strafe frames=64 jitter=upscaler res=640x360` |
| `pt-classroom-still-jitter` | `scene=hero-classroom path=still frames=64 jitter=upscaler res=640x360 name=pt-classroom-still-jitter` |
| `pt-classroom-strafe-jitter` | `scene=hero-classroom path=strafe frames=64 jitter=upscaler res=640x360 name=pt-classroom-strafe-jitter` |

Two more options for the jitter bench:

- `guides=centre` (with `jitter=upscaler`): the guide buffers come from a second trace at the pixel centre; the radiance
  stays jittered and demodulated by its own hit. The name gets `-cguides`. Captures: the four above with `guides=centre`
  (Classroom strafe at `refSpp=128` to fit the cap).
- `phaseRef=<spp>` (with `jitter=upscaler path=still`): also writes `diffuse_phase_ref`, the reference traced at the
  frame's own jitter offset, one per phase. Captures: `pt-sponza-white-still-jitter-ph`, `pt-classroom-still-jitter-ph`
  (`phaseRef=256`; their noisy frames are byte-identical to the captures without it).

Display-resolution references, for scoring after the upscaler (page `shootout-dref`, same scene / path / frames / res args, `ratio=2`):
one capture at 1280x720 with one frame per pose and two buffers, `beauty_ref_a` and `beauty_ref_b`: independent halves of the mean of
diffuse x albedo, sampled over the display pixel. Captures: `pt-sponza-white-still-jitter-dref`, `pt-classroom-still-jitter-dref`
(`spp=1024`), and for the strafes `...-strafe-jitter-dref-p16` (`poses=16,22,28,34`) and `-p40` (`poses=40,46,52,58`), 512 samples
(256 for the Classroom `-p40`). den scores with `tools/rt-capture/jitter-edges-display.mjs`.
