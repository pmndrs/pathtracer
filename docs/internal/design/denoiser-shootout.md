# Denoiser shoot-out: design (sprint track B)

_B1, 2026-11-28. Plan only: nothing here is built or measured yet. Two builders work from it tonight: Builder X (exporter and
references), Builder Y (live arms and page, plus the small den package). Repos: **pt** = this checkout (`sprint/shootout`), **den** =
`pmndrs/denoiser/denoiser` (`sprint/realtime`). Clean room: no NRD code, ever. Native NRD runs only through the existing harness,
and we keep only its output images._

Two layers:

- **Offline (scores).** pt writes captures in den's format (`docs/research/rt-denoiser/CAPTURE-FORMAT.md` in den). den's replay
  registry, scorecard and the native harness then score the same bytes.
- **Live (looking).** A side-by-side page in pt with an open list of denoiser arms in place of `'svgf' | 'oidn' | 'none'`.

## 1. B0: what pt's frame planes carry

Source: `packages/pathtracer/src/integrator/outputs-wgsl.ts` (`ow`), `integrator-wgsl.ts` (`iw`), `modes.ts`, `megakernel.ts` (`mk`),
`bench/realtime/chain.ts` (`ch`).

`integrator.frame` writes 7 planes of `width x height` vec4f, plane-major (`ow:82-83`, `ow:339-354`; buffer in `mk:517-521`,
handed out by `frameBuffers`, `mk:801-804`). The beauty is the accumulator itself.

| plane | rgb | a |
|---|---|---|
| 0 | diffuse-class radiance / albedo factor (`ow:347`) | **hit distance** of the first bounce ray, diffuse-class pixels; 0 otherwise |
| 1 | specular-class radiance / specular factor (`ow:348`) | **hit distance**, specular-class pixels; 0 otherwise |
| 2 | world shading normal, 0 on a miss (`ow:349`) | viewZ, negative in front, 0 on a miss |
| 3 | motion xy = NDC current - previous, +y up, jitter-free; b = perceptual roughness (`ow:350`, `ow:323-328`) | motionZ = viewZ(prev) - viewZ(cur) |
| 4 | albedo factor = base colour, floored at 1e-3, 1 on a miss (`ow:341`, `ow:231-236`) | 1 when the primary lobe is specular-class |
| 5 | specular factor = F0: 0.04 dielectric, base colour metal, 1 glass (`ow:243-248`), floored | 1 when the primary ray hit |
| 6 | emission that skips demodulation: emitters seen by the primary ray, sky behind a miss, mirror chains (default `frameEmission: 'mirror'`) | 0 |

Identity per sample: `diffuse * albedo + specular * specF + emission = radiance` (measured to 1.1e-7, `bench/results/REALTIME-PIPELINE.md`).

The class split matters. A pixel's whole path goes to plane 0 or plane 1, chosen by the primary BSDF kind: conductor or dielectric
gives specular, anything else gives diffuse (`iw:1092`). With the legacy adapter a non-metal is pure Lambert. So **specular only
exists on metals and glass**. On every pixel one of the two planes is exactly 0, with hit distance 0 ("lobe not sampled" in den's
terms).

Real-time preset (`modes.ts:80-87`, `:129`): frame planes, blue-noise sampler, maxDepth 2, no Russian roulette, packed scene copy.
The jitter comes from the sampler (pair 0, a different point per pixel) unless `integrator.cameraJitter: 'engine'`. Engine jitter
gives one offset per encode, set with `setCameraJitter` (`iw:905`, `mk:500-503`).

Pack step (`ch:37-70` accumulate, `ch:78-132` pack): 8 rgba16float sections (raw, diffuse, specular, albedo, specF, normal, motion,
emission) and 5 r32float sections (viewZ, motionZ, roughness, hitD, hitS). hitD and hitS come from planes 0 and 1 `.w` of the last
sample (`ch:130-131`) and go to SVGF as `hitDistance` (`ch:735`). The pack rewrites motion into the motion-vectors contract
(z = flag, w = previous depth, `ch:117-125`). Depth is rendered from viewZ (`ch:136-150`).

### Hit distance: verdict

**It is written, and pt needs no change.** In the megakernel the first bounce ray's `hit.t` is kept at depth 1 (`iw:1019-1021`;
with ReSTIR GI the reconnection distance, `iw:1117`). It is stored in the alpha of the primary class's plane (`ow:346-348`). The
wavefront writes the same through `ptFrameBounce` (`ow:362-367`, `wavefront-wgsl.ts:1165,1184`). Units are world metres,
measured from the primary hit, and 0 means a miss. That is exactly den's `diffuse_hitt` / `specular_hitt` (CAPTURE-FORMAT
"Buffers"). Every arm that wants it gets it: the recurrent filter (virtual motion), FFX reflections, native REBLUR and RELAX.
Nothing degrades.

Caveat: it is the first bounce only, from one sample. A miss and "other class" both read 0, as in den's convention.

### Buffer table

| den capture buffer | needed by | pt source | status |
|---|---|---|---|
| `depth` | all arms (guides) | from viewZ through the manifest's projection; the chain already does this (`ch:136-150`) | derivable (exporter) |
| `viewz` | all, harness | plane 2 `.w` | available. Sky: pt writes 0, den wants `-far`, so the exporter maps it |
| `normal` | all | plane 2 `.xyz` (shading normal, world) | available. den's validator wants it to face the camera, so the exporter flips it when `dot(n, toCamera) < 0` and counts the flips |
| `roughness` | specular arms, harness | plane 3 `.z` | available |
| `motion` | all | plane 3 `.xy` | available, **same convention**: NDC current - previous, +y up. den's `ndc_sample` is the unjittered projection of the jittered hit, which is what pt computes. 0 on a reset frame |
| `motion_z` | recurrent, accumulate-32, harness | plane 3 `.w` | available, same sign (prev - cur, both negative in front) |
| `albedo` | diffuse demod, OIDN aux | plane 4 `.xyz` | available (already floored at 1e-3, like den's `max(rho, 1e-3)`) |
| `f0` | specular demod | plane 5 `.xyz` | available, **but it is F0, not Karis's E(f0, r, NdotV)**. Write it as `f0` and set manifest `demodulation.specular: 'f0'` (specular = L / max(f0, 1e-3)). Exact against the plane identity. See V345 below |
| `diffuse`, `specular` | every arm | planes 0 and 1 `.xyz` | available (1 spp, demodulated, no primary emission) |
| `diffuse_hitt`, `specular_hitt` | recurrent, FFX refl., harness, derived AO | planes 0 and 1 `.w` | available |
| `diffuse_ref`, `specular_ref` | scoring | none | **the exporter renders it** (section 2) |
| `emission` (extra, 3 ch) | beauty row | plane 6 | available, written as an extra buffer (den readers ignore unknown names) |
| `visibility`, `occluder_dist`, `visibility_ref` | ours shadows, FFX shadows, SIGMA | none: the planes hold no shadow-ray result | **missing.** Shadows stay on den's golden G2 |
| `ao_ref` | AO / SO rows | `ao` itself derives from `diffuse_hitt`; the reference does not | missing. Not tonight. It would need the mean of the normalized hit distance per reference sample |
| camera `jitter` | all | only with `cameraJitter: 'engine'`; the sampler's per-pixel jitter cannot be written as one value per frame | the exporter uses engine jitter `[0, 0]`, like every golden capture |
| per-frame `lights` | lag events | scene / switch path | the exporter writes them |

viewZ sign: both repos use negative in front. Only the sky value differs. The harness handles NRD's sign itself
(CAPTURE-FORMAT "2.5D motion").

## 2. Exporter (Builder X)

**Where.** A runner page, `bench/pages/shootout-export.{html,ts}`, driven by `bench/runner/run.ts`. It writes with **den's
`CaptureWriter`** (`tools/rt-capture/src/writer.ts`), imported through `/@fs/`. A small **create-only** endpoint in pt's runner
server receives the files.

Why this and not the alternatives:
- The runner's `uploadImage` writes PFM to `bench/results/incoming`. It flips rows and drops channels, so it is the wrong format.
- den's `vite-plugin.ts` cannot load in pt's Node server: Node's type stripping rejects its constructor parameter property
  (`HttpError`, pt CLAUDE trap).
- `CaptureWriter` gives the exact manifest and folder layout for free. Its `begin()` calls `rm`, so pt's endpoint must make `rm`
  safe (below).

**Server changes (`bench/runner/server.ts`).**
- When `PT_CAPTURE_ROOT` is set, serve `/__rt-capture` (the writer's default prefix):
  - `POST /put?path=captures/<name>/...` creates a file with flag `'wx'` and answers 409 if it exists.
  - `POST /rm?path=` answers 200 only when the path does not exist, else 409. It never deletes anything.
  - `GET /list` and `GET /info` as in den's plugin.
  - Paths must match `^captures/pt-[a-z0-9-]+(/|$)` with no `..`.
- Add `resolve(linkedDenoiserRoot(), '../../tools/rt-capture')` to `fs.allow`.
- Define `__BENCH_RT_CAPTURE__ = fsUrl(<den>/tools/rt-capture/src)`.
- The page loads the writer with `await import(/* @vite-ignore */ __BENCH_RT_CAPTURE__ + '/writer.ts')`.

**Output.** Staging root `PT_CAPTURE_ROOT=C:\dev\pt-shootout` (Builder X may delete its own staging folders). After
`validate.mjs` passes, promote each capture with
`robocopy C:\dev\pt-shootout\captures\pt-<scene>-<path> C:\dev\nrd-reference\captures\pt-<scene>-<path> /E /XC /XN /XO`. Do this
only when the target folder does not exist. Existing captures are never opened for writing. Writing new folders under
`nrd-reference` departs from AGENT-RULES ("write nothing there"); the coordinator approved it in the brief. Record it in
`sprint/DIVERGES.md` (coordinator).

**Kernel.** `PtMegakernelAdapter({ nee: true, mode: 'realtime', scenePacking: 'packed', maxDepth: 2, rrStartDepth: 0,
cameraJitter: 'engine' })`. Use the megakernel only: `frame` with engine jitter throws on the wavefront. Use `setFilm(w, h)` and
`setLimits({ maxDepth: 2, rrStartDepth: 0 })`. Size: 960x540 for 16:9 scenes, otherwise the scene's own film (cornell). The
default `frameEmission: 'mirror'` keeps primary emission out of the demodulated planes, which is what den wants.

**Deterministic stepping, per frame f** (no hidden camera state, `mk:536-549`, `mk:567`):
1. `setCamera(c_f)`, then `setPrevCamera(f == 0 ? c_0 : c_{f-1})`. Use explicit calls, never `nextFrame`, because the reference
   passes in between would leave the wrong "last camera".
2. `setCameraJitter(0, 0)`, `setSeed(1)`, `setFrameIndex(f)`, `encode(e, 1)`, submit, then `readFrame()`. This is the noisy sample.
   Readback per frame is fine: nothing here is timed.
3. Reference, when this frame's pose has none yet:
   - `setSeed(1000003 + poseIndex)`, `setFrameIndex(0)`, clear a `refSum` buffer.
   - Repeat R times: `encode(e, 1)`, then a 20-line `sumPlanes` compute pass that adds planes 0 and 1 to `refSum`.
   - Use 8 samples per submit with `await onSubmittedWorkDone()` between submits (one batch in flight, pt trap).
   - Read `refSum` back and divide by R.

   The engine jitter fixes the primary ray, so every reference sample hits the same point with the same demodulation factors. The
   mean of the planes is therefore the reference **of the same estimator**, in the same demodulated space, as CAPTURE-FORMAT asks.
4. Convert on the CPU into `Float32Array`s and call
   `writer.writeFrame({ reset: f == 0, camera, extra }, buffers)`, with `emission: { data, channels: 3 }`.
   - `camera` is `{ view, projection, prevView, prevProjection }` from `viewMatrix` / `projectionMatrix` (`bench/realtime/chain-math.ts`),
     plus `jitter: [0, 0]`, `near: 0.05`, `far: 200` (`PIPE_NEAR` / `PIPE_FAR`), and `position`.
   - Compute `depth` from the same projection matrix: `(P[10] z + P[14]) / -z`, and 1 for sky.
5. Per frame, check the plane identity on the noisy sample: max relative error < 1e-4, else fail. Put the max error, the number of
   flipped normals, the R used and the wall time in `reportResult` notes.

Manifest (`writer.begin`):
- `scene: 'pt-<scene>'`, `generator: 'pathtracer bench/pages/shootout-export.ts <commit>'`, `static: true`, `referenceSpp: R`
- `demodulation: { diffuse: 'albedo', specular: 'f0' }`
- `extra.pt = { maxDepth: 2, sampler: 'bluenoise', jitter: 'centre', frameEmission: 'mirror', path, refSeedBase: 1000003, note: 'one class plane per pixel, the other is 0' }`

**Numbers and the 10-minute cap.** The only timing on record is 15.2 ms per 1-spp frame at 960x540, maxDepth 2 (sponza-white,
M5 Pro, provisional; `REALTIME-PIPELINE.md`, Timing). The RTX 3060 is not measured for this setting, so plan for 15-30 ms.

| path | frames | reference | kernel passes | estimate (passes + about 1.5 min load, readback, upload) |
|---|---|---|---|---|
| still | 48 | 1 pose x 2048 spp, reused by every frame | 2,096 | 2-2.5 min |
| orbit | 48 | 48 poses x 256 spp | 12,336 | 4.5-8 min |
| switch (still, lamps off at frame 24) | 48 | 2 poses x 2048 spp | 4,144 | 2.5-3.5 min |

Budget guard: after the first pose's reference the page projects the total. If the projection is over 480 s it lowers R for all
frames to the largest power of two that fits (at least 64) and writes the R it used to `referenceSpp`. This narrows the scope before
the cap rather than after.

Noise floor: about raw relMSE / R. That is 0.018 at R = 256 on Sponza (raw 4.5), against roughly 0.065 for denoised SVGF. That is
enough to rank arms; close calls on orbit paths are not resolvable.

Size: about 32 floats per pixel, so 66 MB per frame and 3.2 GB per 48-frame capture. All 7 captures come to about 22 GB (C: has
254 GB free).

**Scenes and paths.** Use the existing `bench/scenes`. Paths: `still` = the scene camera. `orbit` = `pathCamera(base, f / 47)` from
`bench/pages/realtime-pipeline.ts:127` (±5° yaw and a 12% dolly; it is known not to hit Sponza's walls), copied into the new
`bench/realtime/shootout-paths.ts`.

| capture | scene | why |
|---|---|---|
| `pt-sponza-lamps-still`, `pt-sponza-lamps-orbit` | sponza-lamps | lamps, diffuse GI (all Lambert, so diffuse only) |
| `pt-sponza-lamps-switch` | sponza-lamps | lamps off at frame 24, camera still. Scale the triangle lights and emissive materials by 0, as `updateDaylight` does (`bench/nrc/daylight-controls.ts:65-90`); copy the lamp part without the DOM. Per-frame manifest `lights: [{ id: 'lamps', type: 'sphere', position, radius, intensity: 1 or 0 }]` so den's lag metric sees the event |
| `pt-sponza-glossy-still`, `pt-sponza-glossy-orbit` | sponza-glossy | metal floor (roughness 0.15) and columns (0.3): the only scene with a specular signal |
| `pt-cornell-still`, `pt-cornell-orbit` | cornell | visible light (emission plane), small. Use `pt-classroom-*` instead if `hero-classroom` is prepared. That needs Blender plus a download from download.blender.org (`bench/hero/prepare.py`), so ask Dennis first; it is not prepared on this machine |

None of these names exist under `C:\dev\nrd-reference\captures` today (checked).

Setup: pt-sprint has no `bench/assets/generated` or `downloads`. Copy both from `C:\Users\denni\Documents\GitHub\pmndrs\pathtracer`.
Then run `node bench/adapters/export-scenes.ts sponza-lamps`, then `sponza-glossy`, then `cornell`; that is CPU only, and the main
checkout's exports may be stale.

**Native NRD** (Builder X, after promotion, one run per capture, each 10 minutes or less):
`C:\dev\nrd-reference\harness\_build\Release\nrd-harness.exe --capture C:\dev\nrd-reference\captures\pt-<...> --out C:\dev\nrd-reference\outputs`.
Use the same denoiser selection the golden runs used (harness README usage section). It writes new `outputs\pt-*` folders only. The
scorecard picks them up through `RT_NATIVE_OUTPUTS` (the default on Windows).

## 3. Scoring in den

**Matrix, as registry ids** (`tools/rt-capture/src/denoisers.ts`):

| signal | rows | scenes |
|---|---|---|
| diffuse | raw, `accumulate-32`, `svgf` (pinned paper SVGF), `svgf-auto` (A-SVGF), `recurrent`, **`gi1`** (new), `oidn-default` (OIDN 2 per signal), `nrd-reblur`, `nrd-relax` | all |
| specular | raw, `accumulate-32`, `svgf`, `svgf-auto`, `recurrent`, `ffx-reflections`, `oidn-default`, `nrd-reblur`, `nrd-relax` | sponza-glossy only (elsewhere the plane is all 0) |
| shadows | stays on golden G2 (ours, `ffx-shadows`, `nrd-sigma`) | none of these |
| beauty | composed, see below | all |

**Register `Gi1Denoiser`** (den `packages/denoiser-ffx/src/gi1.ts`). It is a `TemporalDenoiser<Gi1Inputs>`. Inputs:
`DiffuseInputs.radiance` plus optional `changedRegions`. Guides: `depth` (float or depth format), signed `normal`, `motion`. It keeps
its own previous depth and normal. Add it to the import at `denoisers.ts:56` and append:

```ts
registerDenoiser({
  id: 'gi1', description: "@pmndrs/denoiser-ffx Gi1Denoiser (AMD GI-1.0 port), diffuse; port defaults (historyClamp 'neighbourhood')", signals: ['diffuse'],
  create: perSignal((device, _s, st) => new Gi1Denoiser(device, {
    ...(st['gi1.historyClamp'] ? { historyClamp: st['gi1.historyClamp'] as 'neighbourhood' | 'none' } : {}),
    ...(st['gi1.probeSize'] ? { probeSize: Number(st['gi1.probeSize']) } : {}),
  }) as never),
});
registerDenoiser({ id: 'gi1-capsaicin', description: "Gi1Denoiser with Capsaicin's own history (historyClamp 'none')", signals: ['diffuse'],
  create: perSignal((device) => new Gi1Denoiser(device, { historyClamp: 'none' }) as never) });
```

Also accept `'f0'` as a specular demodulation in `tools/rt-capture/validate.mjs:68`. Today it is only a warning.

**Scenes go in a separate file, `tools/scorecard/shootout-scenes.json`, not `scenes.json`.** Run it with `--scenes-file`. Reasons:
- the committed scorecard is rebuilt from `scenes.json`;
- track T edits that file tonight;
- `run.mjs` takes `--scenes-file` and `--rows-file`.

The file copies the `rows` / `native` / `cost` / `nativeCost` blocks of `scenes.json` (rows replaced by those below). Each scene:

```json
{ "id": "pt-sponza-glossy-orbit", "title": "pt Sponza glossy orbit (path traced, 1 spp, maxDepth 2)", "capture": "pt-sponza-glossy-orbit",
  "capturesDir": "C:/dev/nrd-reference/captures", "tonemap": "aces", "native": null, "signals": ["diffuse", "specular"], "gates": [] }
```

`tools/scorecard/shootout-rows.json`:
```json
{ "accumulate": {"kind":"baseline","label":"accumulate-32","denoiser":{"diffuse":"accumulate-32","specular":"accumulate-32"}},
  "svgf":       {"kind":"ours","label":"SVGF (paper, pinned)","denoiser":{"diffuse":"svgf","specular":"svgf"}},
  "asvgf":      {"kind":"ours","label":"A-SVGF (antiLag auto)","denoiser":{"diffuse":"svgf-auto","specular":"svgf-auto"}},
  "recurrent":  {"kind":"ours","label":"recurrent","denoiser":{"diffuse":"recurrent","specular":"recurrent"}},
  "gi1":        {"kind":"ffx","label":"AMD GI-1.0 (port)","denoiser":{"diffuse":"gi1"}},
  "ffx":        {"kind":"ffx","label":"FFX reflections","denoiser":{"specular":"ffx-reflections"}},
  "oidn2":      {"kind":"baseline","label":"OIDN 2 (per signal, fast)","denoiser":{"diffuse":"oidn-default","specular":"oidn-default"}} }
```

Run one scene per call (10-minute cap). **Always pass `--out` and `--captures`.** With a scenes-file but no rows-file, `run.mjs`
writes the committed `docs/research/rt-denoiser/scorecard/`. The Windows default captures path was a broken string earlier tonight.

```
tools/gpu-lock.sh "BY score pt-sponza-glossy-orbit" timeout 600 node tools/scorecard/run.mjs --scenes-file tools/scorecard/shootout-scenes.json \
  --rows-file tools/scorecard/shootout-rows.json --scenes pt-sponza-glossy-orbit --captures C:/dev/nrd-reference/captures \
  --tag shootout --keep --out ../scorecard-work-shootout/report
```

If it goes over the cap, add `--frames 32`.

**Beauty row.** `tools/scorecard/shootout-beauty.mjs` (new, CPU only):
1. Read a capture and the kept outputs.
2. For each pair `name=diffuseId/specularId` (for example `gi1+asvgf=gi1/svgf-auto`, `asvgf+ffx=svgf-auto/ffx-reflections`,
   `svgf=svgf/svgf`, `nrd-reblur=nrd-reblur/nrd-reblur`), write a derived capture `<work>/captures/<capture>-beauty`:
   - `diffuse` := noisy `d * albedo + s * f0 + emission`
   - `diffuse_ref` := `dref * albedo + sref * f0 + emission`
   - `demodulation.diffuse: 'none'`
   - geometry buffers and `albedo` copied
3. Also write `<work>/outputs/<capture>-beauty/<name>/frame_N/diffuse.f32` with the same composition.
4. A missing specular output on an all-zero specular scene counts as 0.

The emission is exact in both terms: with fixed jitter the plane is deterministic per pixel.

OIDN 2 on beauty: replay `oidn-default&oidn.aux=albedo` on the derived capture's `diffuse` signal (`RT_CAPTURE_DIR=<work>`, under
the lock). OIDN 3 goes in the same place when it ships. Score with a second rows file, `shootout-beauty-rows.json` (each name as a
`diffuse` row), using `--skip-replay` on the derived scene.

**After the upscaler: live only tonight.** An offline stage needs:
- a denoise, remodulate, composite and `UpscalerCore` runner in den, where the upscaler is not a dependency;
- display-resolution references at 4x the cost per pose. Moving paths cannot fit the cap at a useful R.

The cheap substitute is in pt. `bench/pages/realtime-pipeline.ts` already scores the final stage against display-resolution
references of its own (static and path scenarios). Once `setDenoiser` takes arm ids (section 4), `variants=svgf,svgf-auto,...` gives
"after the upscaler" numbers there (Y stretch).

## 4. Live chain (Builder Y)

**Interface** (`bench/realtime/denoiser-arm.ts`, new):

```ts
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import type { PipelineArm } from './chain.ts';
export interface ArmCamera { view: Float32Array; projection: Float32Array; prevView: Float32Array; prevProjection: Float32Array; near: number; far: number; jitter: [number, number]; position: [number, number, number] }
export interface ArmInputs {
  tex: PipelineArm['tex'];   // render res: diffuse/specular demodulated (rgba16f), albedo, specF, normal (world), motion (xy NDC cur-prev, z flag, w prev depth), emission, raw; viewZ, motionZ, roughness, hitD, hitS (r32f)
  depth: GPUTexture;         // depth32float from viewZ
  camera: ArmCamera;         // exactly what the SVGF branch builds today (ch:737)
  ptCamera: PtLookAtCamera;  // unjittered, for still-camera logic
  reset: boolean;            // cut / first frame / arm switch
}
export type ArmOutput =
  | { kind: 'split'; diffuse: GPUTexture; specular: GPUTexture; remodulated: boolean } // chain composites (+ emission; x albedo / specF when !remodulated)
  | { kind: 'beauty'; color: GPUTexture };                                            // final linear radiance incl. emission and sky, render res
export interface DenoiserArm {
  readonly id: string;
  readonly label: string;
  configure(width: number, height: number): void;        // allocate; called once after create and on every resize
  dispatch(i: ArmInputs): ArmOutput | Promise<ArmOutput>; // after pack was submitted; may submit its own command buffers
  resetHistory(): void;
  gpuMs(): number | null;   // sum of the last resolved per-pass timestamps (den gpuTimings), null if none
  dispose(): void;
}
export interface ArmEntry { label: string; create(device: GPUDevice): Promise<DenoiserArm> }
```

Lifecycle: `create` (async: pipelines, weights), then `configure`, then `dispatch` per frame, `resetHistory` on a cut, `dispose`
on switch or destroy. Async arms (OIDN) return a promise and the chain awaits it before the upscaler, as `denoiseOidn` does today
(`ch:875-918`). The page shows wall ms for those.

**Changes in `chain.ts`** (default output must stay byte-identical):
- Keep `DenoiserKind` and its three inline branches for the existing callers (nrc pages, session).
- Add `setArm(arm: DenoiserArm | null)`. It disposes the previous arm and calls `resetHistory`.
- In `post`, an external arm runs before the `kind` branches:
  - `split`: a new composite entry `pipeCompositeRemod`, `d*albedo + s*specF + emission` when `remodulated` is false. The
    existing `pipeComposite` is used unchanged when it is true.
  - `beauty`: `copyTextureToTexture` into `color` when the format is rgba16float, else a blit.
- Reactive mask only for the built-in SVGF branch.
- Add `lastArmMs` (wall ms around `dispatch`) and set `lastDenoiser = arm.label`.

`examples/shared/realtime-chain.ts` stays as it is tonight. It is public example code on the npm `denoiser`. Port it once the
bench version has settled.

**Arms** (`bench/realtime/arms.ts`, new; imports from `denoiser/realtime` and `denoiser/ffx`; the linked dist already has
`Gi1Denoiser`, so do not rebuild den):

| id | den class | preset | output |
|---|---|---|---|
| `chain` | built-in SVGF branch | the chain as today (package defaults = A-SVGF) | built-in |
| `svgf` | `DiffuseSpecularDenoiser` | `antiLag: 'off', youngNormalPower: 0, normalTest: 'center', f16Rounding: 'store', stabilize: false, antiLagRobust: false` (den `SVGF_PINNED`; the last two pinned off since den's 2026-11-29 defaults), `remodulate: true, timestamps: true` | split, remodulated |
| `svgf-auto` | `DiffuseSpecularDenoiser` | `antiLag: 'auto', remodulate: true, timestamps: true` (= den `svgf-auto` = the chain's SVGF = package defaults; `stabilize` is off through `remodulate`, `antiLagRobust` is on) | split, remodulated |
| `recurrent` | `DiffuseSpecularDenoiser` | `filter: 'recurrent'`, per-signal `diffuse` / `specular` as den's `recurrentJoint` with empty settings, `remodulate: true` | split, remodulated |
| `gi1+svgf-auto` | `Gi1Denoiser` (diffuse) + `SpecularDenoiser` (`antiLag: 'auto'`) | port defaults | split, demodulated |
| `svgf-auto+ffx` | `DiffuseDenoiser` (`antiLag: 'auto'`) + `FfxReflectionDenoiser` (specular, needs `roughness`) | defaults (no `remodulate`, so the diffuse `stabilize` is on) | split, demodulated |
| `oidn2` | built-in OIDN branch | `moving: 'fast', stillSamples: Infinity, hold: false` (preview config) | built-in |
| `oidn2-progressive` | built-in OIDN branch | `DEFAULT_OIDN_ARM` (fast while moving, balanced after 8 still frames, held) | built-in |
| `accumulate` | built-in: the OIDN prep's progressive mean of raw beauty, without the network | resets on motion (still camera only) | beauty |
| `raw` | built-in `none` | none | built-in |
| `oidn3` | none yet | listed, disabled ("not released") | none |

Guides for every den arm: `{ depth, normal, motion, roughness, albedo, viewZ, motionZ }`, as `ch:736`. Inputs:
`{ radiance: tex.diffuse, hitDistance: tex.hitD }` and `{ radiance: tex.specular, hitDistance: tex.hitS, demodulation: tex.specF }`.
Native NRD and FFX shadows are not live: images only, and there is no visibility plane.

**Page** (`bench/pages/denoiser-shootout.{html,ts}`, new, built from chain-debug's patterns; `chain-debug.ts` itself is not edited):
- **One path tracer, two arms.**
  - Create `RealtimePipelineSession` with `adapter: { cameraJitter: 'engine' }` unless the jitter owner is `sampler`. It holds the
    kernel and arm A. Arm B is `PipelineArm.create(session.device, sameSettings, 'B')`.
  - Per frame: `beginFrame` for A and B, `kernel.encode(e, 1)`, `accumulate` for A and B from the same `frameBuffers`, `pack` for A
    and B, one submit.
  - Then `await A.post`, `await B.post` (one at a time: OIDN awaits).
  - Both arms denoise the same sample.
- **Split view.** One canvas. A 15-line fragment pass samples `A.display` left of `split`, `B.display` right of it, and draws a
  1-px line at the divider. Pointer drag moves the divider; `←` and `→` nudge it.
- **Controls:**
  - scene (sponza-lamps, sponza-glossy, cornell; hero-classroom when present)
  - res (960x540, 640x360)
  - left arm, right arm (from the registry)
  - jitter owner `sampler | upscaler | centre`. A change rebuilds. With `upscaler`, both arms call `nextJitter()` and the page
    asserts the two offsets are equal before `setCameraJitter`.
  - upscaler on / off. Off means `setTonemapStage('denoised')` and `post({ upscale: false, tonemap: true })`.
  - motion still / orbit (`pathCamera`) / fly (`FlyCamera`)
  - cut, pause
- **Readout per side:** arm label, den GPU ms (`gpuMs()`; "wall" with `lastArmMs` for async arms), frame ms, non-finite count
  (sampled every 60 frames).
- **URL state** `?scene=&res=&left=&right=&jitter=&upscale=&split=`. `globalThis.__shootout = { step(n), setArms(l, r), setSplit(x) }`
  for headless checks.
- **Check mode** `check=1` (runner):
  - Run `chain` against `svgf-auto` for 16 frames and require a max abs difference of 0 between the two `color` textures. This
    proves the adapter path.
  - Run every arm for 16 frames and require 0 non-finite pixels.
  - Report per-arm ms.

pt traps that apply (CLAUDE.md):
- Keep generated WGSL under ~50 KB (Windows DXC). Add nothing to the megakernel; the new passes are tiny modules of their own.
- `frame` + engine jitter is megakernel only.
- Avoid reserved WGSL words in new shaders (`filter`, `target`, `active`, `set`, ...).
- A new page needs its `.html`.
- Headless rAF does not wait for the GPU: await `post` before the next frame.
- Never read numbers off the raw 1-spp frame through the upscaler (-90% darkening); the `raw` arm is for looking only.
- Chrome quantizes timestamps to about 100 µs without `--enable-webgpu-developer-features`.
- The app's browser pane and a default Chrome window get the Intel UHD: open the page in Chrome stable set to High performance, or
  use the runner with `--gpu nvidia`.
- One OIDN instance per network: `oidnFor` caches them.
- Git Bash rewrites args that start with `/`: use `MSYS_NO_PATHCONV=1`.
- Use one `--args` followed by separate `k=v` words, never one quoted string.
- A console 404 fails a runner run.
- Use your own scratchpad subfolder.

## 5. Build order

Every GPU run goes through den's lock (`tools/gpu-lock.sh "<id> <task>" timeout 600 <cmd>`). Pass `--no-lock` to pt's runner:
Git Bash's `/tmp` and Node's `/tmp` are different folders on Windows, so pt's own lock would not exclude den jobs anyway.

**Builder X: pt exporter and references.**
Files:
- `bench/pages/shootout-export.html`, `bench/pages/shootout-export.ts`, `bench/realtime/shootout-paths.ts` (new)
- `bench/runner/server.ts` (endpoint, `fs.allow`, define), `bench/runner/server.test.ts` (test that the endpoint is create-only)
- `DIVERGES.md`: one row, V345. Specular demodulated by F0 (pt's factor), not Karis 2014. Reason: exact against the plane identity,
  no per-pixel NdotV term. Revisit if a den arm needs Karis-demodulated specular.

Steps: assets, endpoint, page, the `pt-sponza-lamps-still` capture, validate, then the other 6 captures, promote, harness.

Done when (10 minutes or less):
```
cd den && tools/gpu-lock.sh "BX export lamps-still" timeout 600 env PT_CAPTURE_ROOT=C:/dev/pt-shootout node ../pt-sprint/bench/runner/run.ts \
  --page shootout-export --gpu nvidia --no-lock --load-wait 0 --timeout 590000 --args scene=sponza-lamps path=still frames=48
node tools/rt-capture/validate.mjs C:/dev/pt-shootout/captures/pt-sponza-lamps-still     # exit 0
```
The page passes with a plane-identity error under 1e-4 and prints R and wall time. `pnpm typecheck` and `pnpm test` are green.

**Builder Y: pt adapter, arms, live page.**
Files:
- `bench/realtime/chain.ts`
- `bench/realtime/denoiser-arm.ts`, `bench/realtime/arms.ts` (new)
- `bench/pages/denoiser-shootout.html`, `bench/pages/denoiser-shootout.ts` (new)
- Stretch: `bench/pages/realtime-pipeline.ts`, so that `variants` accepts arm ids.

Done when:
```
cd den && tools/gpu-lock.sh "BY live check" timeout 600 node ../pt-sprint/bench/runner/run.ts --page denoiser-shootout --gpu nvidia --no-lock \
  --load-wait 0 --timeout 400000 --args check=1 scene=sponza-lamps frames=16
```
It passes with an identity difference of 0, 0 non-finite pixels on every arm, and ms per arm. `pnpm typecheck` is green. Dennis
looks at the page in Chrome later; that is not a gate.

**Package D: den registry and scoring (Builder Y, after Y's own check).**
Files:
- `tools/rt-capture/src/denoisers.ts` (append `gi1`, `gi1-capsaicin`)
- `tools/rt-capture/validate.mjs` (accept `f0`)
- `tools/scorecard/shootout-scenes.json`, `shootout-rows.json`, `shootout-beauty-rows.json` (new)
- `tools/scorecard/shootout-beauty.mjs` (new, should-have)

Done when:
```
node tools/rt-capture/gen-synthetic.mjs        # writes tools/rt-capture/captures (gitignored), not nrd-reference
tools/gpu-lock.sh "BY gi1 smoke" timeout 600 node tools/rt-capture/run-headless.mjs --serve "capture=synthetic-plane&denoiser=gi1"
```
It runs 8 frames with finite output. Then the first shoot-out table: the scorecard command in section 3 on
`pt-sponza-lamps-orbit`, once X has promoted it.

Order across the night: X and Y start together. D starts when Y's check passes. Scoring starts when X has the first orbit capture
(the lamps orbit). Beauty and harness runs come last.

## 6. Risks and what I could not verify

1. **Reference cost on the 3060 is unmeasured** (the only number is the M5's 15 ms). The orbit captures may need R below 256; the
   budget guard handles it, and the R used is in the manifest. At R = 256 the floor (about 0.018 relMSE on Sponza) is close to the
   denoised error, so only clear gaps rank.
2. **Class split and F0 demodulation differ from the goldens.**
   - Specular exists only on metal and glass pixels, and the other plane is exactly 0 per pixel.
   - Specular keeps its grazing Fresnel, because it is divided by F0, not by Karis's E.
   - Scores are fair between arms, since every arm and the reference share the estimator. They are not comparable with
     golden-capture numbers.
   - NRD may read hit distance 0 on "other class" pixels differently than our arms do. Look at the harness outputs on
     sponza-glossy before trusting its specular row.
3. **Plumbing I could not run:**
   - importing den's `writer.ts` into a pt page through `/@fs/` (it needs the `fs.allow` entry);
   - the harness's default denoiser set and arguments for new captures;
   - whether pt's view and projection matrices pass den's validator reprojection check. The chain already feeds den the same
     matrices, so it probably passes; the validator is the test.
   - whether pt's shading normal faces the camera (the exporter flips it and counts);
   - whether the PtMegakernelAdapter device has `timestamp-query` (fall back to wall ms);
   - that two `UpscalerCore`s give identical jitter sequences (the page asserts it).

   Assets: Classroom is not prepared here, and preparing it needs a download, so ask first. pt-sprint has no generated assets.
   `scenes.json` and `run.mjs` in den are being edited by track T tonight.
