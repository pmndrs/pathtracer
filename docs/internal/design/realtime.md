# Real-time mode foundation (P4.1)

What the library gives a real-time pipeline (spec section 7: demod -> SVGF-class temporal + spatial filter -> upscaler) and
what it leaves to the engine. Checked by `node bench/runner/run.ts --page realtime-check`. Sections 1-4 are the contract (P4.1);
section 5 is the chain that consumes it: the filter (P4.5), the upscaler (P4.6) and the preview pipeline (P4.7), measured in
[bench/results/REALTIME-PIPELINE.md](../../../bench/results/REALTIME-PIPELINE.md).

## 1. Mode presets (`integrator/modes.ts`)

`mode: 'reference' | 'preview' | 'realtime'` on `PtMegakernelOptions` / `PtWavefrontOptions`. A key the caller sets wins; a key
left `undefined` takes the preset's value. `ptModePreset(mode)` returns the preset, `PT_MODE_NOTES` carries one status line per
entry (a measured number and its TASKS / DIVERGES row, or "pending A/B").

| entry | reference | preview | realtime | status |
|---|---|---|---|---|
| `alphaPolicy` + `alphaShadow` | exact | exact + transmit 0.45 | exact + transmit 0.45 | D31 (refines D27, R2b): shadows at about the solid walk's cost within 0.2% of exact on foliage; `alphaPolicy: 'opaqueShadow'` is the max-speed opt-in (-5..-17% on cards, 0.76 / 0.89 of exact time on foliage-mask) |
| `materialLod` | full | secondary (depth >= 1) | secondary | R1, furnace within ~1%; timing in QUIET-PASS; pending A/B (R9) |
| `textureLod` | 0 | cone, scale 1 | cone, scale 1 | pending A/B |
| layered materials | stochastic walk (adapter) | albedo + internal base + `texture` correction | same | D24 + P2.32b, measured |
| `maxDepth`, RR | the scene's | 4, off | 2, off | pending A/B (R3) |
| `scenePacking` | split | packed | packed | P3.11, per-pixel identical; timing in QUIET-PASS. NOT applied by `create` (see below) |
| `aovs` | off | on (OIDN, P4.7) | off (frame planes instead) | |
| `sampler` | owen-sobol | owen-sobol | bluenoise when `blueNoise` is passed | this task, V120 |
| `frame` | off | off | on | this task, V122 |

`scenePacking` has to be the same for `uploadSceneCopy({ packing })` and the kernel, so `create` never changes it: use
`ptModePreset(mode).scenePacking` for both. The limits (`PtLimits`) start from the mode's depth (`setLimits` overrides).
The wavefront takes the whole preset since P4.1b (`frame`, `bluenoise`; it used to drop them); `frame` needs its plain scheduler (no `refill` / `layers`: a frame is one sample per pixel), and `create` says so when you ask for both.

## 2. Blue-noise sampler (`sampler: 'bluenoise'`, V120, V121)

* Texture: our own jointly optimised `gf-vec2-64` / `-128` (D16, never STBN), passed as `PtMegakernelOptions.blueNoise`
  (`fetchBlueNoise` / `decodeBlueNoisePng`; 16-bit PNG, never through a canvas). Uploaded as `rg32float` (group 2 binding 12,
  `textureLoad`, no filtering). Power-of-two sides.
* Pair `k < blueNoisePairs` (default 6 = jitter, lens, and ALL of vertex 0: light point, BSDF direction, selection + component,
  RR) reads texel `(pixel + hash(k)) mod size`: each pair is blue on its own and pairs read different texels (no correlation
  between them). Pairs `>= blueNoisePairs` are the Owen-Sobol pair of the pixel seed (the frame index is the sample index).
* Per-frame animation, the same for every pixel (so the spatial structure survives): `value = fract(texel + shift(k, frame))`.
  `shift: 'owen'` (default, section 4) = the Owen-Sobol pair of the frame index with a seed shared by all pixels (a (0,m,2)-net per pair over 2^m frames);
  `shift: 'kronecker'` = frame times an irrational step (R2 for pair 0, `fract(sqrt(prime))` for the others: a shared step would
  move every pair along a diagonal and the time average would converge to the wrong 4D integral).
* Both schedulers (P4.1b, V210). `ptBnPixel` is a `var<private>` set at the start of `ptPath` (megakernel) / of the camera kernel and of `ptwfShadePath` (wavefront), so `ptSample2D`'s signature is unchanged.
  The wavefront binds the texture in its camera and shade kernels (group 2 binding 12; a sampled texture, not a storage buffer).
* TS twin: `ptSampleBlueNoise`, `ptBlueNoiseShift`; `realtime-check` uses it for the exact jitter.

## 3. Per-frame outputs (`integrator.frame`, V122)

One sample per pixel per dispatch (`accumulate` defaults to false with it: the accumulator is overwritten), one `encode(encoder, 1)`
per frame. Per frame the host calls `setCamera` (first) or `nextFrame(camera)` (the old camera becomes the previous one; or
`setPrevCamera`). The camera is the UNJITTERED pinhole of the integrator; with the traced primary the sampler's pair 0 is the
only jitter owner (spec: one jitter owner per pipeline); with `primary: 'vbuffer'` the engine owns it and motion is still
jitter-free because it is the projection of a world point through two unjittered cameras.

Buffers (`kernel.frameBuffers`, or `readFrame()` for a CPU copy): `accum` = beauty (vec4f per pixel: total radiance of the
sample, a = 1), `planes` = 7 planes (`PT_FRAME_PLANES`) of `width * height` vec4f, plane-major (plane p at byte `p * w * h * 16`), row 0 = top.
One buffer must fit `maxStorageBufferBindingSize` (half-res 1080p = 960 x 540 x 112 B = 58 MB).

| plane | rgb | a |
|---|---|---|
| beauty (`accum`) | total radiance | 1 |
| 0 diffuse | diffuse-class radiance / albedo factor | hit distance of the first bounce ray (0 = miss, or a specular-class path) |
| 1 specular | specular-class radiance / specular factor | the same distance (0 = miss, or a diffuse-class path) |
| 2 normal, viewZ | world-space unit shading normal of the primary hit (0 on a miss) | viewZ, negative in front (0 on a miss) |
| 3 motion | x, y = NDC delta current - previous (+y up, jitter-free); z = perceptual roughness | motionZ = viewZ(previous) - viewZ(current) |
| 4 albedo factor | the diffuse demodulation factor (albedo of the primary hit, floored at `PT_DEMOD_EPS` = 1e-3; 1 on a miss) | 1 when the primary lobe is specular-class |
| 5 specular factor | the specular demodulation factor (approximate pre-integrated specular term: F0 = mix(0.04, base, metalness), 1 for glass; floored; 1 on a miss) | 1 when the primary ray hit a surface |
| 6 emission (P4.5a, V200) | radiance that is NOT demodulated: emission of an emitter hit by the primary ray, the environment / sun behind a primary miss and (`frameEmission: 'mirror'`) the emission / environment reached through a chain of perfect-mirror bounces, throughput included. Noise-free at its source. Added back AFTER the filter | 0 (reserved) |

Class split: the primary hit's BSDF kind decides. A conductor or dielectric lobe is specular-class, Lambert and layered
(coated) are diffuse-class. Everything after the primary vertex (all its bounces, NEE) goes to that class, EXCEPT the emission plane
(below). So `diffuse * albedoFactor + specular * specularFactor + emission = radiance` per pixel (checked to 1.1e-7 relative);
the stored factor is the floored one, so the identity is exact whatever the albedo.

**The emission plane (P4.5a, V200-V203).** Before it, emission seen at the primary hit and the sky behind a primary miss were diffuse-class: demodulated by the
albedo factor, which for an emitter is its (black) base colour floored at 1e-3, so a lamp of radiance 480 became 4.8e5 in the diffuse plane, hit the f16 clamp of the pack
(65000) and was spread by the filter (sponza-lamps with the lamps in view: denoised relMSE 228, Cornell with its light in view: 1e4). The light the primary BSDF does not
modulate is now accumulated in `fEmit` and written to plane 6 instead (`frameEmission`, an integrator option, default `'mirror'` with `frame`):

| `frameEmission` | plane 6 holds | the other planes |
|---|---|---|
| `'none'` | 0 (the P4.1 behaviour, the A/B baseline) | emission demodulated by the albedo factor; a specular-class primary puts its own emission in the diffuse plane |
| `'primary'` | emitter at depth 0 (`beta` = 1: its radiance), environment / sun on a depth-0 miss | diffuse = (radiance - emission) / albedo factor for a diffuse-class primary; specular = (radiance - emission) / specular factor for a specular-class one; the other is 0 |
| `'mirror'` (default) | the above, plus every emission / environment hit while ALL bounces so far were perfect-mirror (smooth CONDUCTOR, `PT_FLAG_DELTA`) samples: `ptFramePureNext(pure, specularBounce, bp.kind)` | as `'primary'`; the mirror's own reflection of a lit surface stays in the specular plane |

Glass is deliberately NOT a pure chain: a smooth dielectric picks reflect or refract at random per sample, so what is seen through it is noisy and must reach the filter
(its specular factor is 1, so nothing is divided). A rough conductor's emission goes to the specular plane too (it is MIS-sampled and noisy). The beauty (`accum`) is the
total (`radiance + emission`). Per-pixel plane write, the same in every scheduler: `ptFramePlanes(pixel, n, radiance, direct, emit, ...)` in `outputs-wgsl.ts` (`radiance` = everything
but `emit`; the legacy `none` passes `direct` = primary emission and `emit` = 0). **A scheduler that writes the planes (the wavefront's shade kernel) needs: one extra vec3
per path (`emit`, summed where the path adds emission / escape radiance while the path is pure) and, for `'mirror'`, one `pure` bit (set at the camera kernel, cleared
by `ptFramePureNext` after each BSDF sample; the wavefront's depth word keeps depth in bits 0-28 with specular / `aovDone` / live in 31 / 30 / 29, so the bit must come from the top depth bit (a 2^28 path limit is no limit) or from a spare lane of the state vec4s); pure sites add to `emit` instead of `radiance`
and the final write is `ptFramePlanes(..., radiance, vec3f(0.0), emit, ...)` with the beauty `radiance + emit`.** The accumulating `ptAccum` of a frame kernel is `radiance + emit`.

What the Denoiser's `denoiser-realtime` wants (`DiffuseSpecularInputs`, `FrameGuides`, `FrameCamera`; read-only, its CAPTURE-FORMAT):
the caller demodulates; diffuse input = radiance / albedo (`guides.albedo` = plane 4 rgb), specular input = radiance /
pre-integrated specular term (`inputs.specular.demodulation` = plane 5 rgb), `hitDistance` = the `a` of planes 0 / 1, `guides.normal` =
plane 2 rgb (world space), `guides.viewZ` = plane 2 a (negative in front, the Denoiser's three.js view space), `guides.motion` =
plane 3 rg (NDC delta current - previous), `guides.motionZ` = plane 3 a, `guides.roughness` = plane 3 b, `FrameCamera.view` / `projection` (UNJITTERED) /
`prevView` / `prevProjection` from the host's cameras, `jitter` = the sampler's pair 0 (or the engine's). The Denoiser's
`depth` guide is required: derive device depth from viewZ with the projection (or pass the engine's raster depth).
Textures: the planes are buffers; a `copyBufferToTexture` (rgba32float rows are 256-aligned for `width >= 16`) or a small compute pass
makes the `rg16float` / `rgba16float` / `r32float` textures it wants (P4.5).

The edge case the plane does NOT solve: a sub-pixel emitter (Sponza's lamps are 1.5 px across at 960 x 540) is a binary 1-spp coverage sample at its silhouette (the per-pixel jitter makes a
pixel on the lamp's edge 480 or 0 from frame to frame). The emission plane is not filtered, so that aliasing reaches the upscaler as it is (raw-sample level on the lamp's pixels, no worse); the
upscaler's temporal accumulation is its only filter. Temporal accumulation of the emission plane in the chain (reprojected, neighbourhood-clamped) is the fix if it matters (TASKS P4.5c).

Not in the frame outputs, by design: instance motion (static scenes first; the scene copy keeps only the current instance
transforms, so a moving object needs last frame's `objectToWorld` or a per-instance delta: P4.5), motion of a mirror's reflection
(the virtual-motion variants of the Denoiser's `recurrent` filter need the reflected hit; the first bounce's `hitDistance` is there),
and `primary: 'vbuffer'` with frame outputs is untested (the frame planes read the same `surf` and `hit`, so it should work).

### 3b. The same frame on the wavefront (P4.1b, V211)

`PtWavefront.create(device, caps, { mode: 'realtime', blueNoise, ... })` (plain scheduler) has the megakernel's frame surface: `setCamera` / `nextFrame` / `setPrevCamera` / `setFrameIndex`, `encode(encoder, 1)`,
`readFrame()`, `frameBuffers`, `accumulator`. Same plane layout, same text for the planes' contents (`ptFramePlanes` in `integrator/outputs-wgsl.ts`; the wavefront instance is `ptFrameWgsl('tail')`).
Where they differ:

* **The planes live in the accumulation buffer's tail**, not their own binding (the AOV trick): beauty `n` vec4, then `ptFrameBase(n)` = the next 256-byte boundary, then the 6 planes plane-major. No kernel gains a storage binding
  (the shade kernel stays at 8 of the 10 Apple buffers, 7 packed; the previous camera is a uniform with a dynamic offset in step with the params record, the blue-noise texture a sampled texture).
  `frameBuffers` therefore returns the same buffer twice plus `planesOffset` (bytes); `PipelineFrameBuffers.planesOffset` (bench chain) binds the planes at that offset. A film's buffer is
  `(ptFrameBase(n) + 6 n) x 16` bytes, which must fit `maxStorageBufferBindingSize` (960 x 540: 58 MB, 1280 x 720: 103 MB of 134 MB).
* **Where the planes are written.** The depth-0 shade kernel writes planes 2-5 (normal + viewZ, motion + roughness, the two factors, the class flag) and the emission part of planes 0 / 1 (`ptFramePlanes`, the megakernel's
  own function: the primary miss writes its sky through the same call). Everything gathered after that lands in the plane of the primary lobe's class **divided by that class's factor, at the moment it is added**
  (`ptFrameAdd`: shade for emission / escape / `ptTerminate` at depth >= 1, the shadow kernel for next-event light; the class and factors are read back from planes 4 / 5). The depth-1 shade writes the first bounce ray's hit distance
  into the alpha of the class plane (`ptFrameBounce`). The beauty is accumulated as before; the camera kernel overwrites it (`accumulate: false`).
* **Emission plane (P4.5a, plane 6).** `frameEmission` works as in the megakernel (default `mirror`): the pure part of a path's emission / sky goes to plane 6 and the beauty is `radiance + emission`. The depth-0 write puts a primary
  emitter / sky in plane 6 (`ptFramePlanes` with `emit`), later pure contributions are added by `ptFrameAddEmit` (shade, depth >= 1: a mirror chain reaching a lamp or the sky). A path's purity is ONE bit of the path state: bit 28 of the
  depth word is set when the path left the perfect-mirror chain (`impure`, set = impure so a fresh word is unchanged and the V-buffer test `(word & 0x1fffffff) == 0` stays valid), `ptFramePureNext` is the megakernel's own function;
  only kernels built with `frameEmission: 'mirror'` have it and read the depth with 28 bits. `primary` needs no state, `none` is the P4.1 split (`fDirect`).
* **Equivalence.** A sum of quotients instead of the megakernel's quotient of a sum: per pixel <= 5e-7 relative to the megakernel's frame (checks below), geometry planes bit-identical. `diffuse x albedo factor + specular x specular factor = radiance` holds to 2e-7.
* Not combinable: `frame` + `aovs` (both use the tail; the real-time preset has no AOVs), `frame` + `refill` / `layers` (throws). A first cutout hit on the BOUNCE ray of an alpha-MASK scene records its own hit distance in the megakernel and the
  distance of the solid hit past the cutouts on the wavefront (its intersect kernel loops the cutouts).

Checks: `node bench/runner/run.ts --page wf-frame-check --args cases=cornell,sponza-white,tex-checker,pbr [restir=unbiased]` (per-pixel agreement of every plane with the megakernel's, plane identity) and
`--page realtime-check --args scheduler=wavefront` (the closed-form motion / reprojection / demodulation checks of section 3 on the wavefront). Numbers: TASKS P4.1b.

## 4. Open choices (build both, then decide)

* Blue-noise shift: `owen` (default) vs `kronecker`. A/B on Cornell 96 x 96, maxDepth 2, 128 one-spp frames per sampler against a 2048 spp
  reference (`realtime-check check=bluenoise`; relMSE; blur = Gaussian sigma on test and reference):

  | sampler | frame relMSE raw | after blur sigma 2 | after blur sigma 4 | 128-frame mean relMSE | mean bias |
  |---|---|---|---|---|---|
  | owen-sobol | 0.162 | 3.38e-3 | 9.9e-4 | 3.1e-4 | +0.04% |
  | pcg | 0.161 | 2.94e-3 | 7.5e-4 | 12.6e-4 | +0.21% |
  | bluenoise, kronecker shift | 0.163 | 2.30e-3 (1.47x better than owen-sobol) | 6.8e-4 (1.45x) | 5.4e-4 (1.75x WORSE) | -0.01% |
  | bluenoise, owen shift | 0.156 | 2.29e-3 (1.47x) | 7.5e-4 (1.32x) | 3.3e-4 (same) | +0.02% |

  The raw per-frame error is the same (blue noise moves it to high frequencies, it does not remove it); after a low-pass, which is
  what a spatial filter does, it is 1.3-1.5x lower than Owen-Sobol. Both are unbiased
  (|mean bias| <= 0.2% over 128 frames). The kronecker shift converges 1.75x worse under accumulation (a per-pair irrational step
  is not a good 12-dimensional low-discrepancy sequence), the owen shift matches Owen-Sobol, so `owen` is the default. One scene, one depth:
  suggestion, not a D-row; the A/B that would settle it for good is P4.5's after the temporal filter (steadier in motion, R9).
* Blue noise for deeper pairs: 6 pairs = vertex 0 only. More pairs (vertex 1) need a third texture read per pair; A/B `blueNoisePairs` 6 vs 10.
* Frame planes as a storage buffer (here) vs `rgba16float` storage textures (half the bandwidth, no copy for the filter): needs
  `texture-formats-tier1` / `bgra8unorm-storage` style caps on some devices; P4.5 decides when it knows what the filter reads.
* D32 (2026-11-18): the recommended scheduler choice is `ptwfAutoPolicy({ width, height, maxDepth, subgroups, frame: true, triangles, kernelBytes })`: wavefront for a big scene on a big film, and for any megakernel over ~50 KB (OpenPBR scenes with every feature: 50.2 KB since the default albedo correction); spread its result into `PtMegakernel.create` / `PtWavefront.create`. Scene copy packing is `packed` and layered materials carry the albedo correction by default; ReSTIR defaults (unbiased, M 8, spatial 2, `sharedHit` in this preset) are in restir-di.md. All provisional until the optional quiet pass.
* Megakernel vs wavefront for a frame: both exist since P4.1b (TASKS P4.1b has the paired ratios; the P3.9 auto policy's `frame` rule is provisional until the quiet pass).

## 5. The chain: kernel -> filter -> upscaler (P4.5, P4.6, P4.7)

The library stays dependency-free: the Denoiser and the upscaler are siblings, so the chain lives in the bench (`bench/realtime/chain.ts`, the code track N's `bench/nrc/pipeline.ts`
had; `nrc-pipeline` and `realtime-pipeline` import the same file) and this section is how an engine wires it. `bench/realtime/session.ts` (`RealtimePipelineSession`) is the whole
thing for a plain kernel with no cache; page `realtime-pipeline` checks it.

```
PtMegakernel { mode: 'realtime', maxDepth 2, [restir] }   960 x 540       one encode = one frame = one sample per pixel
   frameBuffers { accum, planes }  (storage buffers, plane-major)
        |  PipelineArm.accumulate + pack (compute, ~1.4 ms at 960 x 540):  planes -> rgba16float / r32float textures through ONE buffer and
        |  copyBufferToTexture (rows 256-aligned), device depth from viewZ (one render pass, frag_depth, near 0.05 / far 200)
        v
   Denoiser DiffuseSpecularDenoiser.dispatchBoth (SVGF, anti-lag auto, remodulate: true)    diffuse = plane 0 / albedo factor, specular = plane 1 / specular factor
        |  composite (diffuse + specular; the raw sky where every sample missed the scene)         + reactive mask pass (optional)
        v
   pmndrs/upscaler temporal (jitter: false), render -> display (2x)  [color, depth, velocity = the motion plane, reactive]
        v
   tonemap (exposure, ACES fit, sRGB) -> rgba8unorm
```

An engine's calls per frame, in order: `kernel.nextFrame(camera)` (first frame and after a cut: `setCamera`, `setPrevCamera(camera)`, `restir.setPreviousCamera(null)`, `arm.resetHistory()`);
`arm.beginFrame(e); kernel.encode(e, 1); arm.accumulate(e, kernel.frameBuffers); arm.pack(e, 1)`; submit; `await arm.post(camera, { tonemap: true })` (the Denoiser and the upscaler submit
their own command buffers; nothing is read back). The camera is the UNJITTERED pinhole of the kernel; the host's cameras give `FrameCamera.view / projection / prevView / prevProjection`
(`chain-math.ts`: the same conventions as the kernel's `ptCameraBasis`, three's WebGPU projection for the upscaler). History resets on a cut; instance motion is not in the planes (static scenes).

**Jitter owner (P4.6 decision): the kernel's sampler, as in track N.** Pair 0 jitters every pixel's primary ray inside the pixel (blue noise without ReSTIR, Owen-Sobol with it); the upscaler
runs `jitter: false`, the denoiser gets `jitter [0, 0]`, motion is jitter-free by construction. The alternatives, both built in the library but not wired here: the upscaler as owner (one Halton offset per frame
through a uniform camera shift in the kernel: N11.2, not built) and `primary: 'vbuffer'` + `setVbufferJitter` (needs a raster pass and `encode(1)`; the planes are untested with it). Reasons to keep the sampler:
no kernel change, no second owner by construction, and per-pixel blue-noise jitter already gives the upscaler distinct sub-pixel samples; what it cannot do is reconstruct above the render
resolution from known offsets (the 2x reconstruction floor of the control row, relMSE 0.015 on sponza-white, is the price; A/B in N11.2).

**Reactive mask (R7, `settings.reactive`, off by default).** `r = strength * clamp(1 - (n - 1) / cap, 0, 1)` per render pixel from the SVGF history length n (alpha of its accumulation texture), written as rgba8unorm and
passed as the upscaler's `reactive` input: fresh and disoccluded pixels favour the current frame. On the orbit it lowers the upscaler's darkening (-4.8% against -7.0%) and the error at the last pose slightly (FLIP 0.107 against 0.110) but
costs 2.3x the boil (0.0082 against 0.0036): off by default, a quality-vs-steadiness setting. It reads the Denoiser's internal `accum` debug texture.

**P4.7, the preview pipeline,** is the same chain with `denoise: 'oidn'` (`moving: 'fast'` every frame, `stillSamples: Infinity`, `hold: false`) at a lower render size and maxDepth 4 (`RealtimePipelineSession { preview: true }`, page args `res=640x360 maxDepth=4 variants=svgf,oidn-fast`).
It runs the real-time frame kernel (OIDN's albedo and normal guides come from the frame planes), not `mode: 'preview'` (whose AOV path serves `pt_denoise=oidn`, the converged-frame variant). Numbers: REALTIME-PIPELINE.md. OIDN small costs 4.6 ms at 640 x 360 and 11.8 ms at 960 x 540 on the M5 Pro (wall clock, awaited, provisional) against 1.2 ms for SVGF at 960 x 540; the preview frame (640 x 360 -> 1280 x 720, maxDepth 4) is 20.1 ms (13.3 trace + 0.6 pack + 5.0 OIDN + 0.4 upscale), SVGF in the same configuration 14.9 ms.

**What the chain does not do yet.** Instance motion (moving objects: the scene copy has only the current transforms; section 7 has a box mask for them that is verified but not yet measured on a moving instance), motion of reflections (the virtual-motion variants). The gate (scenes and failure list) is section 6. (Both schedulers run the chain's kernel since P4.1b / P4.2a: `scheduler=wavefront` in `realtime-pipeline`; ReSTIR GI too since P5.6: `restir=gi,giu`, docs/internal/design/restir-gi.md.)
Emitters seen directly by the primary ray are handled (P4.5a): plane 6 is summed over the frame's samples by `pipeAccumulate`, packed as an `rgba16float` texture (clamped at 65000: a visible sun disc, 7e5, saturates) and added by the composite AFTER the
filter (`diffuse + specular + emission` where the primary ray hit, the raw beauty, which holds the sky, where it missed); the upscaler sees the full image. Only the sub-pixel emitter's silhouette aliasing remains (above).

### Results (M5 Pro, provisional timing; own depth-2 references at 1920 x 1080)

Detail and every table: [REALTIME-PIPELINE.md](../../../bench/results/REALTIME-PIPELINE.md). sponza-white, 960 x 540 -> 1920 x 1080, maxDepth 2:

| stage | ms (load 3-10; batched wall clock, PROVISIONAL) |
|---|---|
| path trace (NEE) | 15.2 |
| path trace + ReSTIR DI (biased + visibility / unbiased) | 20.6 / 17.5 |
| accumulate + pack (frame planes -> textures, depth) | 1.35 |
| denoise + composite (SVGF) | 1.2 |
| upscale | 0.75 |
| tonemap | 0.04 |
| **whole frame, NEE / ReSTIR biased / ReSTIR unbiased** | **19.6 (51 fps) / 31.0 (32 fps) / 21.0 (48 fps)** |

Quality (static, frame 64, against our own 1024 spp depth-2 reference): raw 4.5, denoised 0.065, final 0.056 relMSE (resolution floor 0.015), final FLIP 0.103; moving camera: boil 0.0036 (k = 1)
against 0.0090 for OIDN small, the preview pipeline's denoiser. P4 exit gate (about 30 fps on a 3060L-class GPU, half-res -> 1080p, 2 bounces + ReSTIR DI; steadier in motion than preview mode):
the second half holds (2.5x / 1.9x lower boil, 20% lower FLIP than OIDN small at the same size); the first half is an ESTIMATE: this Mac's trace is 15.2 ms, the only 3060L-over-M5 ratio we have is 74.1 ms (3060L, 8 vertices with RR from 4, throttled, N11) against
55.5 ms (M5 Pro, 8 vertices, no RR, load 14), i.e. 1.3x (more once RR is accounted for: about 2.1x), so the 3060L trace is about 20-32 ms; with the track N chain's 11 ms of pack, denoise and upscale on that GPU the frame is 31-43 ms without ReSTIR (23-32 fps) and
34-54 ms with it (19-29 fps): borderline without ReSTIR, short with it on a full Sponza. The M5 Pro is comfortably inside the gate (32-51 fps). Settle on the 3060 (`realtime-pipeline` with `--gpu nvidia`; TASKS P4.5b) before calling the gate.

## 6. The gate: scenes and failure scenarios (R8)

`node bench/runner/run.ts --page realtime-pipeline --timeout 3000000 --args scenarios=gate` runs the whole table below through the chain (`gate=cut,spin` picks entries, `gateVariants=svgf,svgf-reactive`
the chain variants, `res=480x270` the render size (display 2x), `gateRefSpp=256`, `gateStaticFrames=32`, `ad=seed:N` another noise seed). The table is `bench/realtime/gate.ts` (pure data, unit-tested),
the scenes are `bench/scenes/ab/realtime-gate.ts` plus the existing `sponza-white` / `sponza-glossy`. Every entry is scored per frame against OUR OWN plain tracer at the chain's path length (maxDepth 2, NEE,
no RR) at the display size (V565), as everywhere on this page: **final** relMSE and relBias (frames 0-3 after the start cut are not scored: the upscaler's first frame reads 0.016-0.33 between runs of the same code),
LDR-FLIP on the pose frames, boil (k = 1) on camera paths, and for an event (a cut, a lamp switch) the **lag** = frames after the event until the error stays within 1.25x of its settled value. The **static
control** is the same chain, no motion, 32 frames, at the same poses (a view's own error floor differs by 10x between scenes and poses, so `mean / static` is the number that says what motion or change costs).

| entry | scene | what it breaks |
|---|---|---|
| `alpha` | `rt-gate-foliage` (foliage-mask: 36 cutout cards, 16:9) | alpha-heavy: orbit + dolly, cutout silhouettes disocclude, thin leaf edges |
| `glossy` | `sponza-glossy` | glossy interior: polished floor (0.15) and satin columns (0.3); motion vectors follow the surface, not the reflection |
| `open` | `rt-gate-open` (4 km ground, 60 trees at 15-400 m, 8 towers to 900 m, sun + sky) | open world: fly 1.2 m / frame; far plane past the chain's 200 m default (the session derives it), big depth range |
| `thin` | `rt-gate-thin` (12 mm bars, 8 mm wires, about 1 px at 480 x 270) | thin geometry: slow sub-pixel strafe |
| `cut` | `sponza-white` | a camera cut the chain is NOT told about: 110 degrees at frame 24 (history rejected by depth / normal only) |
| `spin` | `sponza-white` | fast rotation: 8 degrees per frame for 24 frames |
| `disocclusion` | `sponza-white` | a 0.125 m / frame strafe past the colonnade (parallax uncovers what the columns hid) |
| `lamp-switch` | `rt-gate-lamp` | dynamic light: lamp A off at frame 24, camera still |
| `lamp-fade` | `rt-gate-lamp` | animated emissive: the two lamps cross-fade sinusoidally (24-frame period): a moving light as a continuous light change |

`rt-gate-lamp` is a closed room lit only by two quad lamps (no sky), so its image is exactly `kA R_A + kB R_B`: two references (one lamp each) give the truth of every frame of a switch or a fade (V565).
Lamp edits go through `bench/realtime/gate-lights.ts` (the light records and the lamp materials' emission rewritten in the packed scene copy, like the daylight controls, but WITHOUT the daylight controls' history cut).
The object-motion entry (a sliding box) is not built: the adapter builds every instance static and merged (a moved instance needs `SceneTrees.setTransform` and rewritten scene-copy instance records), see TASKS R7.

### Baseline: the failure list on the current defaults (SVGF + upscaler, `reactive` off), 2026-12-02

M5 Pro, Chrome 158 headless, 480 x 270 -> 960 x 540, 256 spp references (the references' own noise is a floor on every relMSE here, about `raw relMSE / 256`, below 0.02), 24-48 frames per entry.
**Machine load average 40-90 with 3-4 foreign GPU processes (`--no-lock --load-wait 0`): quality numbers do not depend on load, no timing is quoted.** One seed (`ad=seed:0`); a rerun with another seed moves
the lamp entries' means by 10-30% (see section 7), the camera paths' by a few percent.

| entry | variant | mean relMSE | max relMSE | static relMSE (same poses) | mean / static | max abs bias | FLIP | lag (frames) | boil k=1 |
|---|---|---|---|---|---|---|---|---|---|
| alpha | svgf | 1.38e-1 | 1.43e-1 | 1.27e-1 | 1.09 | 3.2% | 0.2332 | - | 0.0014 |
| alpha | svgf-reactive | 1.36e-1 | 1.42e-1 | 1.27e-1 | 1.07 | 3.1% | 0.2314 | - | 0.0024 |
| glossy | svgf | 9.84e-2 | 1.83e-1 | 6.48e-2 | 1.52 | 13.2% | 0.1331 | - | 0.0063 |
| glossy | svgf-reactive | 1.17e-1 | 2.23e-1 | 6.48e-2 | 1.81 | 6.7% | 0.1319 | - | 0.0138 |
| open | svgf | 1.46e-1 | 1.56e-1 | 5.93e-2 | 2.47 | 0.4% | 0.0229 | - | 0.0041 |
| open | svgf-reactive | 1.17e-1 | 1.28e-1 | 5.93e-2 | 1.98 | 0.5% | 0.0208 | - | 0.0045 |
| thin | svgf | 1.08e-1 | 1.20e-1 | 7.37e-2 | 1.46 | 0.2% | 0.0169 | - | 0.0013 |
| thin | svgf-reactive | 6.82e-2 | 6.95e-2 | 7.37e-2 | 0.92 | 1.6% | 0.0145 | - | 0.0083 |
| cut | svgf | 1.83e-2 | 8.21e-2 | 1.09e-2 | 1.68 | 17.9% | 0.1044 | 2 | 0.0023 |
| cut | svgf-reactive | 2.12e-2 | 1.22e-1 | 1.09e-2 | 1.95 | 13.4% | 0.0976 | 2 | 0.0135 |
| spin | svgf | 1.80e-2 | 3.64e-2 | 1.39e-2 | 1.30 | 15.4% | 0.1002 | - | 0.0040 |
| spin | svgf-reactive | 1.94e-2 | 3.99e-2 | 1.39e-2 | 1.40 | 11.6% | 0.0988 | - | 0.0105 |
| disocclusion | svgf | 9.18e-2 | 1.78e-1 | 6.38e-2 | 1.44 | 21.1% | 0.1194 | - | 0.0070 |
| disocclusion | svgf-reactive | 1.92e-1 | 4.70e-1 | 6.38e-2 | 3.01 | 6.5% | 0.1192 | - | 0.0150 |
| lamp-switch | svgf | 1.46e-2 | 1.58e-1 | 1.96e-3 | 7.45 | 15.1% | 0.1393 | 9 | - |
| lamp-switch | svgf-reactive | 1.10e-2 | 1.21e-1 | 1.96e-3 | 5.61 | 13.4% | 0.1017 | 10 | - |
| lamp-fade | svgf | 2.22e-2 | 4.29e-2 | 3.13e-3 | 7.09 | 10.2% | 0.1603 | - | - |
| lamp-fade | svgf-reactive | 1.37e-2 | 2.61e-2 | 3.13e-3 | 4.36 | 7.5% | 0.1455 | - | - |

**The failure list, worst first (SVGF, mean / static):**

1. **Dynamic light (`lamp-switch`, `lamp-fade`): 7.5x / 7.1x its static error, 9 frames of lag.** The frame after lamp A switches off reads +15% bright (relMSE 0.158 against a settled 0.002), the history holds the old light for about 9 frames, then
   the upscaler's darkening takes over (-8..-10%). The SVGF history length is no light-change signal: the mask built from it does not help (`svgf-reactive` 5.6x, lag 10). R7 below.
2. **Open world: 2.5x.** The static floor is already 0.059 (FLIP 0.014: the error is far geometry sampled below a pixel, trees at 100-400 m), and under the fly path it grows to 0.15 at every pose. Sponza-class
   parallax is not what hurts: the minified far field shimmers under 1 spp and the history cannot fix what is below a pixel. Open: whether the upscaler or SVGF is the stage (per-stage numbers: `static` scenario on `rt-gate-open`).
3. **Glossy interior: 1.5x, bias -13%, the first pose 0.18.** The chain darkens a polished floor (specular plane reprojected by SURFACE motion: the reflection does not move with the floor) more than the diffuse scenes
   (-11% static, -13% on the path); `svgf-reactive` halves the bias (-6.7%) at 2.2x the boil.
4. **Thin geometry: 1.5x.** The 12 mm bars and wires are not lost (static 0.074, path 0.108, bias 0.2%), but the sub-pixel strafe costs 46%; `svgf-reactive` removes the penalty (0.92x) at 6x the boil (0.0083 against 0.0013).
5. **Disocclusion: 1.44x, bias -21%.** Parallax behind columns costs the first pose most (0.178 at frame 13, 0.007 at frame 39). `svgf-reactive` is WORSE here (3.0x, max 0.47): fresh pixels favour the 1-spp current frame
   over a denoised history, which is exactly wrong when the disoccluded area is wide.
6. **Fast rotation: 1.3x** (8 degrees per frame, 15% darker at the end: the upscaler's darkening), no failure.
7. **Cut without telling the chain: no failure.** 110 degrees at frame 24: the error is 0.026 at the cut frame, 0.017 at +1, within 1.25x of its settled 0.0126 at +2 (depth and normal tests reject the old history).
8. **Alpha-heavy: 1.09x, static floor 0.127 (FLIP 0.23)** the worst floor of the set: cutout leaves at 1 spp with the blue-noise shift; motion adds almost nothing. Not a motion failure but a floor to
   look at (R2 / D31 alpha shadows).

The upscaler's darkening (N11.5: -7% at 960 x 540, -11..-18% on sponza at this size) shows in every `max abs bias`; judge relBias next to it. **Not built:** an animated geometry entry (a moved instance, see R7) and a
sun-moves entry (the daylight controls' sun edit is not wired into the gate).

## 7. Renderer-driven history confidence (R7)

The chain's two histories (SVGF's temporal accumulation, the upscaler's) learn about a CHANGE only from the image (anti-lag, neighbourhood clamp, the history-length reactive mask of section 5). The renderer knows
more: it edited a light, it moved an object. `bench/realtime/confidence.ts` (`HistoryConfidence`, built by `PipelineArm` with `settings.confidence`, switched at run time with `arm.setConfidence(settings | null)`) turns that into a
per-pixel confidence `c` in [0, 1] and applies `1 - c` two ways: a random `1 - c` share of the pixels gets its motion vector pushed off screen in a COPY of the motion plane that SVGF and the upscaler both read (a soft reset of
both histories; the kernel's own plane is untouched, so boil and every check still read it), and `1 - c` is `max`ed into the upscaler's reactive mask. Off by default; the chain without it is byte-for-byte what it was (no kernel
changed, no WGSL of the library touched). V566, V567.

| source | setting | how the host drives it | what it knows |
|---|---|---|---|
| light edit, global | `light: 'global'` | `arm.signalLightChange(lightChangeMagnitude(before, after))` after each edit | level = min(1, gain x relative change of the emitted power), falling linearly to 0 over `hold` frames (defaults gain 2, hold 4); the same level for every pixel |
| light edit, local | `light: 'local'` | the same call | level x a per-pixel detector: the mean raw luminance of the pixel's 16 x 16 window (64 taps) against the previous frame's mean at the reprojected position, `c = abs(a - b) / (a + b)`, smoothstep(0.15, 0.45); a detection is latched, reprojected and decays by `1 - 1/hold` per frame (the change shows in ONE frame; the histories keep the old light for several) |
| moved object | `objects: true` | `arm.setMovedBoxes([...])` each frame (old + new bounds of every moved instance, grown by a margin; at most 8) | pixels whose primary hit (position rebuilt from viewZ and the camera) lies in a box |
| apply | `motion` (default true), `reactive` (default true) | | the two ways above, separately switchable |

**Checks (`--page realtime-pipeline --args scenarios=confcheck`, `rt-gate-lamp`, 480 x 270, load 40-90).** Moved-object boxes against the CPU twin (`worldPositionOf`, position from the kernel's viewZ): 4,028 pixels inside the box,
**0 mismatches**. The local detector, level forced to 1 with nothing changing (the noise floor): mean mask 0.4-1.0% of the pixels (0.2-0.3% where the true light share is unchanged). After lamp A switches off (88,121 pixels lose > 30%
of their light, 1,137 lose < 5%): the frame of the change flags **79%** of the changed pixels and **0.9%** of the unchanged ones; the latch then reads 59% / 44% / 33% on the next three frames (changed) and under 0.7% (unchanged),
then 0. `bench/realtime/confidence.test.ts`: magnitude, level schedule, world position round trip through `chain-math`'s cameras, boxes.

**A/B on the failure list (`lamp-switch`, `lamp-fade`; 480 x 270 -> 960 x 540, 256 spp references, linear-combination truth, load 60-90, seeds 0 and 7 agree to 3%, so only code or state moves a number).** Variants:
`svgf` (no signal, the baseline), `svgf-cut` (the daylight controls' behaviour: every history cut on an edit), `svgf-reactive` (the section 5 mask), `svgf-conf-global` (global level, motion + mask), `svgf-conf-motion` (global, motion only),
`-g1` / `-h8` (gain 1 / hold 8 of it), `svgf-conf-local` (detector, motion + mask), `svgf-conf-local-motion`. `median / static`: the median over the scored frames of the final relMSE, over the same view's static error (1.96e-3 / 3.13e-3);
the **window** column is the median over the 9 frames from the switch (frame 24) on. A mean over 36-44 frames is NOT used to rank: one firefly frame (a fresh 1 spp frame that the upscaler lets through, relMSE 0.3-0.4 in one frame) moves it by 0.01, more than the effect.

| variant | switch: window median / static | switch: lag (frames) | switch: bias at the first frame | switch: FLIP | fade: median / static | fade: worst frame |
|---|---|---|---|---|---|---|
| svgf (no signal) | 9.6 | 9 | +15.1% | 0.139 | 7.1 | 0.043 |
| svgf-cut | **1.4** | 4 | -4.9% | **0.047** | **2.6** | 0.271 |
| svgf-reactive | 3.5 | 10 | +13.4% | 0.103 | 4.5 | 0.027 |
| svgf-conf-global | 2.9 | 9 | -3.3% | 0.057 | 3.0 | 0.346 |
| svgf-conf-motion | 2.1 | 4 | -3.5% | 0.066 | 3.2 | 0.296 |
| svgf-conf-motion-g1 | 4.1 | 5 | +8.6% | 0.096 | 4.7 | 0.022 |
| svgf-conf-motion-h8 | 3.0 | 7 | -3.6% | 0.063 | 3.1 | 0.107 |
| svgf-conf-local | 3.3 | 13 | +4.3% | 0.075 | 4.5 | 0.029 |
| svgf-conf-local-motion | 4.2 | 5 | +4.1% | 0.097 | 6.5 | 0.034 |

What it says (suggestion, not a D-row; default stays off):

1. **Any renderer signal beats none.** The no-signal chain keeps the old light for 9 frames (+15% at the first frame, 9.6x its static error over the window); a signal brings the window to 1.4-4.2x and a fade from 7.1x to 2.6-4.7x.
   The section 5 history-length mask barely helps a switch (3.5x but lag 10, +13% at the first frame: SVGF's own history is what holds the light, the mask only reaches the upscaler); the mask alone (`motion: false`) never fixes the SVGF ghost.
2. **The motion copy is what works; the mask adds nothing measurable:** `svgf-conf-motion` (motion only) is 2.1x on the switch window against 2.9x with the mask and 3.2x against 3.0x on the fade; the mask alone (`motion: false`, first run, pre-latch code) left the first frame at 0.123 relMSE, the baseline's value.
3. **In this room the hard cut is as good as the soft signal** (switch window 1.4x, FLIP 0.047; fade median 2.6x), so R7's soft variant has NOT earned a default here. The room is the best case for a cut: two lamps light everything, flat walls, so a fresh
   frame is cheap to denoise. The soft variants differ from the cut in how much is thrown away: a light that affects part of the image, and the detector (`local`: 79% of the changed pixels against 0.9% of the others in `confcheck`), are the case a
   cut loses, and this gate has no such entry yet (a TASKS R7 follow-up: a room where a small lamp switches while a bright one stays).
4. **Gain 2 has outlier frames** (relMSE 0.3-0.4 in one frame for `-motion` and `-global`, 0.11 with hold 8; gain 1: 0.022 on the fade, 0.076 on the switch): level 1 throws every pixel's history away, which is a cut that does not reset the upscaler, and
   a fresh 1 spp frame can pass a firefly. Gain 1 (level 0.5 for one of two lamps switching off) has fewer and keeps part of the gain (4.1x, +8.6% at the first frame: half the history survives). Not decided: the defaults stay gain 2 / hold 4; the A/B for the maintainer is the command below.
5. **The local detector costs nothing in the room it was not needed in** (3.3x on the switch window, 4.5x on the fade, lag 13 because the latch decays slowly) and needs no knowledge of WHICH light changed, only that the host reports a change; it is
   the variant that can win where a cut and a global level lose, and that is not measured.
6. **Object motion: the mask is verified, the ghosting is not measured.** The moved-box mask matches its CPU twin exactly, but no moving-instance scene can be built with the adapter today (it builds every instance static and merged; a moved
   instance needs `SceneTrees.setTransform` and rewritten scene-copy instance records), so "ghosting with vs without" on an object slide is open (TASKS R7).

Reproduce: `node bench/runner/run.ts --page realtime-pipeline --timeout 3000000 --no-lock --load-wait 0 --args scenarios=gate gate=lamp-switch,lamp-fade gateVariants=svgf,svgf-cut,svgf-reactive,svgf-conf-global,svgf-conf-motion,svgf-conf-motion-g1,svgf-conf-motion-h8,svgf-conf-local,svgf-conf-local-motion ad=seed:0`
and `--args scenarios=confcheck`; read `gate_<entry>_<variant>_relmse_series` in the notes for the per-frame series and take medians (the table's own mean / max columns are outlier-driven).
