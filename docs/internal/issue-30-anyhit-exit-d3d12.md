# Issue #30: the CWBVH8 any-hit walk on D3D12 is slow because of a multi-level loop exit

Found 2026-12-15 on the RTX 3060 Laptop (Chrome 158, Dawn D3D12, DXC; driver 592.00). Report: `bench/results/quiet-pass/20261215-win/REPORT.md` ("Overnight").

## Symptom

bvh 0.1.1's CWBVH8 walk was 2-2.7x slower than the binary walk for any-hit rays (shadow, AO) on D3D12 only. Its closest-hit walk was level, and on Dawn Vulkan the same any-hit walk was 1.25x faster
than binary. Loop counters, robustness, SM 6.6, the child order and register-free changes were ruled out earlier (TASKS X1.i).

## Cause

The any-hit kernel leaves its innermost loop through a jump that crosses three loop levels: a triangle hit in `bvhTrianglesAny` returns `true`, `bvhMeshAny` returns `true` from its node loop, and
`bvhWalkAny` returns `true` from the top-level loop. After inlining, DXC turns that chain into one edge from the depth-3 loop to the function's "found" block. No other kernel has such an exit
(closest-hit: every loop exits one level; binary any-hit: at most two levels).

DXIL loop analysis of the any-hit kernel (`dump_shaders`, natural loops, exit targets with their loop depth):

| kernel | triangle loop exits | mesh loop exits | top loop exits |
|---|---|---|---|
| cwbvh8 any-hit, bvh 0.1.1 | depth 2 and **depth 0** | depth 1 and **depth 0** | depth 0 (two) |
| same, flag + `break` rewrite (`tweak=anyflag`) | depth 2 and **depth 0** (DXC folded the flags back) | depth 1 and **depth 0** | depth 0 (two) |
| same, no early exit (`tweak=anymask`) | depth 2 only | depth 1 only | depth 0 only |

## Fix (tested as a text rewrite of the kernel, `trace-timing tweak=anymask`)

Remove every early exit; a hit zeroes the loop state so each loop leaves through its own normal exit, and the found flag is returned after the loop:

- `bvhTrianglesAny`: `return true` -> `found = true; bits = 0u;` (the loop's own `bits == 0u` exit ends it); `return found` after the loop.
- `bvhMeshAny`: `return true` -> `found = true; ngroup.y = 0u; stackSize = 0u;` (the walk ends through its empty-stack exit); `return found`.
- `bvhWalkAny`: `return true` -> `found = true; stackSize = 0u;`; the empty-stack exit returns `found`.

A flag followed by `break` is NOT enough: DXC threads the flag tests back into the direct edge (second row above).

Result, sponza-white, `trace-timing --ab tweak=none,anymask --repeat 3` (batch timing, ABBA, best effort: card 81-86 °C), cwbvh8: shadow 38.5 -> 97.8 Mrays/s (2.54x), AO 45.4 -> 136.4 (3.01x),
primary 1.03x, bounce 1.12x; result checksums bit-identical. Paired in one page with both walks rewritten (`--ab nodeFormat=quantized,cwbvh8 tweak=anymask`), cwbvh8 / binary reads shadow 1.05,
AO 1.07, primary 0.91, bounce 0.90: the D3D12-only penalty is gone and CWBVH8 is about level with binary, as on Vulkan. The same rewrite on the BINARY walk (two-level exit) changes nothing
(shadow / AO 0.99): only the three-level exit is expensive.

## Suggested bvh change

Generate the any-hit walks (`cwbvhMeshWalkWgsl`, `triangleGroupWgsl`, `bvh4NodeStepWgsl`, `topLevelWalkWgsl`, and the binary `walkWgsl` any side) without `return` inside loops, as above. It is
WGSL-only, produces the same results, and should not cost anything on Metal / Vulkan (to be checked there). Until bvh ships it, the rewrite lives only in the bench page (`tweak=anymask`); nothing in the
library changed.
