# Issue #29: `trace-core` flake on `bvh4-single-instanced` (Metal)

Status: cause found, it is not in our code. Workaround and suggested patch are for `@pmndrs/bvh` (read-only for us).

## Symptom

`node bench/runner/run.ts --page trace-core --args scenes=cornell,quad-light sceneTrees=0` failed in about 15% of runs
(3 of 20 on 2026-12-02, M5 Pro, Chrome 158, bvh 0.1.1). Only format `bvh4-single-instanced`. The page's INLINE kernel
returned `t = 0, instance 0, triangle 0, flags 3` (a miss record with `t` 0 instead of -1) for whole runs of 32 lanes
while the batch tracer said miss; sometimes `rtSurface`'s geometric normal differed instead.

## Bisection (all on the M5 Pro, `bvh4-single-instanced`, `inlineRepeat=8` = eight more dispatches of the same kernel, same buffers)

Page args added for this (`bench/pages/trace-core.ts`): `inline=full|late|nosurface|closest|visible|nov|cc|vv` (which walks the
page's inline kernel contains), `inlineRepeat=N`, `tweak=loops|loops:<name>|bound:<literal>|stackinit` (WGSL text experiments
on the page's own module; never used by the library).

| kernel contains | failing runs |
| --- | --- |
| closest + visible (`nosurface`), `full` | 3-4 of 4 |
| closest twice (`cc`) | 4 of 4 |
| closest only, visible only, visible twice (`vv`), closest + surface | 0 of 4 each |
| any other format (binary, `bvh4` nested walk, `cwbvh8`) with `full` | 0 of 1 each |
| SwiftShader (Vulkan), `nosurface` | 0 of 3 |

Repeated dispatches of one kernel on identical input disagree with each other, so it is not a data race in our page
(the output buffers are separate, read-only inputs shared) and not a wrong answer of the walk's algorithm.

Which text matters: the `single` walk (`bvh4SingleWalkWgsl`) is the only walk with a `for (...; < 0xffffffffu; ...)` loop
(`bvhStep`) that contains a second one (`bvhPop`), inside one function, and with `continue` in the outer one. Two inlined
copies of it in one kernel trigger the failure; one copy does not.

| change to the WGSL text of the page's module | failing runs (`nosurface`, `inlineRepeat=8`) |
| --- | --- |
| none | 4 of 4 |
| both loops `loop {` (`tweak=loops`) | 0 of 4, 0 of 16 (`full` and `cc`, 8 each) |
| only `bvhStep` as `loop {` | 0 of 6 |
| only `bvhPop` as `loop {` | 0 of 6 |
| bound changed to `0x7fffffffu`, `0xfffffffeu`, `1000000u`, `4096u` | 5, 6, 3, 6 of 6 |
| the 136-entry `stack` filled with zeros after its declaration (`tweak=stackinit`) | 3 of 4 |

So it is not the bound, not the stack contents, and not a semantic problem in the WGSL (SwiftShader and the other walks
agree): it is the Tint to Metal compilation of two nested bounded `for` loops, twice in one kernel. Not reduced to a Metal
compiler bug report yet (the MSL was not dumped).

## Before and after (default args, 20 runs each; the page's own kernel, only the module text differs)

| | failing runs |
| --- | --- |
| default, no tweak | 3 of 20 (twice: 2026-12-02, same count) |
| default + `tweak=loops` | 0 of 20, 0 of 20, 0 of 20 |
| `inline=late` (same kernel, `rtSurface` after the first two record writes) | 10 of 10 |
| `inline=late tweak=loops` | 0 of 10 |

The statement order of the page's kernel moves the failure rate between 15% and 100%, another sign of a code generation
problem. Machine load at the time was 3-8 (best effort, not a timing result). The rate of `nosurface inlineRepeat=8` varied
between 2 of 10 and 4 of 4 over the session.

## Impact

Only `wideWalk: 'single'` (experimental, opt-in; the defaults and every shipped kernel use other walks) on Apple, and only
in a kernel with two inlined copies of the closest walk, or one closest plus one any-hit walk (the shape of an integrator
with NEE). A wrong answer there is silent. See Renderer impact below: the megakernel renders wrong pixels.

## Renderer impact

Where `single` can be compiled: bvh's own default is `wideWalk: 'nested'`; our library never picks `single`
(`packages/raytracer/src/trace/modules.ts` only forwards `buffers.wideWalk` / `format.wideWalk`, which a caller sets in
`buildTraceScene({ nodeFormat: 'bvh4', wideWalk: 'single' })`). The only shipped caller is the bench adapter
(`pt_bvh=bvh4 pt_bvh_walk=single`, `SceneTrees` `nodeFormat`). No default path uses it: the default node format is the binary
quantized one, `bvh4` defaults to the nested walk, `cwbvh8` has no `single`. Kernels with two walk copies: the megakernel (closest in the
bounce loop, any-hit for NEE shadows). One copy per kernel: `RtBatchTracer` (closest or visible per kernel; its variants passed in
every trace-core run), the wavefront intersect (closest) and shadow (any-hit) kernels. Not checked: `RtIntervalTracer` and the ReSTIR passes module
(one module, several entry points, each probably one or two copies).

Measured on the M5 Pro (Chrome 158, load 3-5, correctness only), 32 spp, same seed, per pixel (a pixel differs when the largest channel
difference is above 1e-3 of max(pixel, 1e-3 x image mean)):

```
node bench/adapters/matrix.ts --renderers pt-megakernel,pt-wavefront --scenes cornell,sponza-white --spp 32 --load-wait 0 --name <n> --extra pt_bvh=bvh4,pt_bvh_walk=single   # or nested / pt_bvh=quantized
```

| comparison (same seed) | cornell megakernel | cornell wavefront | sponza-white megakernel | sponza-white wavefront |
| --- | --- | --- | --- | --- |
| bvh4 nested vs nested, repeat | 0 pixels | 0 | 0 | 0 |
| binary vs bvh4 nested | 0 | 0 | 2 (duplicate-triangle ties, same in the wavefront) | 2 |
| bvh4 nested vs single | 19,712 of 262,144 (7.5%), max rel 1.4 | 0 | 208 of 921,600 (0.02%), max rel 1.0 | 0 |
| single vs single, repeat 1 vs 2 | 31,190 (11.9%), max rel 138 | 0 | 590 (0.06%), max rel 8 | 0 |
| single vs single, repeat 2 vs 3 | 30,239 (11.5%), max rel 100 | 0 | 684 (0.07%), max rel 435 | 0 |

So the megakernel at bvh4 + single on Metal is wrong: thousands of pixels, in scattered 32-lane groups (Cornell: 2,600-4,400 of the
32-lane groups touched), and repeats of one config disagree with each other (nondeterministic). Max relative error above 1 means pixels
that are wrong by more than their own value (zeroed or doubled hits). The wavefront (one copy per kernel) is bit-identical to nested in
all four cells, and nested is bit-identical between repeats. Not looked at as an image (numbers only).

Guard proposal (not implemented, defaults untouched): `Caps` has no vendor today, so a guard needs the adapter info (`CapsSource.info`)
kept in `Caps`; then `rtModuleWgsl` / `PtMegakernel.create` would redirect `wideWalk: 'single'` to `'nested'` (or throw) on Apple when the
kernel holds two walk copies, and say so in a note. Until then: do not use `pt_bvh_walk=single` with the megakernel on a Mac.

## Suggested patch for `@pmndrs/bvh` (not applied)

In `bvh4SingleWalkWgsl` emit `loop {` for the pop loop (or for both), instead of `boundedLoopWgsl`. Either alone fixed it
above. The cost is the 64-bit iteration counter Tint adds to a loop it cannot prove finite, which was bvh#3's reason for the
bounded form on D3D12 (3.7x there); that cost is untimed for one loop of the single walk, and a Metal-only variant is not
possible in WGSL text, so a walk option (`boundedLoops: false`) the host sets for Apple adapters is the alternative. A
restructure that pops inside the outer loop (no nested loop) would avoid both, untested.

## Repro

```
node bench/runner/run.ts --no-lock --page trace-core --args scenes=cornell,quad-light sceneTrees=0 formats=bvh4-single-instanced inline=nosurface inlineRepeat=8
node bench/runner/run.ts --no-lock --page trace-core --args scenes=cornell,quad-light sceneTrees=0 formats=bvh4-single-instanced inline=nosurface inlineRepeat=8 tweak=loops
```

The first fails in 2 to 4 of 4 runs on an M5 Pro (rate varies), the second never in the runs above. `inline=late` (no repeats) fails every run.
