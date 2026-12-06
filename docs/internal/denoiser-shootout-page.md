# Denoiser shoot-out page

A split view for looking at real-time denoisers on the same noisy frames. One path tracer runs once per frame; two copies of the
real-time chain (path tracer planes, denoiser, upscaler) take the same samples, and the picture shows the left one left of the divider and
the right one right of it. Design and the offline scoring plan: [design/denoiser-shootout.md](design/denoiser-shootout.md).

## Open it

```
node bench/live.ts denoiser-shootout
```

Open the printed URL in Chrome set to High performance. The desktop app's browser pane and a default Chrome window get the Intel GPU on
this laptop and run at about one frame a second. The page starts on the Cornell box, which needs no downloaded assets. The two Sponza
scenes need `node bench/assets/fetch.ts` and `node bench/adapters/export-scenes.ts sponza-lamps` (and `sponza-glossy`) first.

URL state: `?scene=&res=&left=&right=&jitter=&upscale=&split=&motion=`.

## What is on it

- Drag on the picture (or use the left and right arrow keys) to move the divider.
- Left and right pickers: each entry has two sentences under it saying what it is and what to look for.
- Who jitters the camera: the path tracer (default), the upscaler, or nobody. Changing it rebuilds the scene.
- Upscaler on or off. Off shows the denoised frame at render size.
- Camera: still, orbit, or fly (WASD, Q and E, right-drag to look).
- Under each side: the denoiser's GPU time (needs `timestamp-query`), the wall time of its post step, and the number of non-finite
  pixels, counted every 60 frames.

## Arms

`bench/realtime/arms.ts` is the list. Arms that run through `PipelineArm.setArm` implement `DenoiserArm` (`bench/realtime/denoiser-arm.ts`);
the chain's own SVGF, OIDN and "none" branches are listed too. OIDN 3 is listed but disabled.

## Headless check

```
cd <denoiser repo> && tools/gpu-lock.sh "<id> shootout check" timeout 600 node ../pt-sprint/bench/runner/run.ts \
  --page denoiser-shootout --gpu nvidia --no-lock --load-wait 0 --timeout 400000 --args check=1 scene=cornell frames=16
```

It first runs the chain's own SVGF against the same filter through `setArm` and requires a difference of exactly 0, then runs each
enabled arm for `frames` frames on a short orbit and requires 0 non-finite pixels and a picture that is not black. It prints the time per arm.
`check=live` instead runs the interactive path (canvas, divider, pickers) for a few frames and fails on any GPU error.
`arms=a,b` limits the arms. `globalThis.__shootout` has `step(n)`, `setArms(left, right)` and `setSplit(x)` for scripted checks.
