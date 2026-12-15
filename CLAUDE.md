# pathtracer: rules for every agent

Repo: github.com/pmndrs/pathtracer. Publishes **@pmndrs/raytracer** (trace core, WGSL prefix `rt`) and
**@pmndrs/pathtracer** (PBR integrator, WGSL prefix `pt`). Rules: speed above all, then quality, then DX.

## Read first, write last

Read these before starting:
- [STATUS.md](STATUS.md) — where we are, in plain words.
- [TASKS.md](TASKS.md) — what's open, who owns it.
- [DECISIONS.md](DECISIONS.md) — what's settled; don't re-litigate.
- [PHASES.md](PHASES.md) — phases and exit gates.
- [DIVERGES.md](DIVERGES.md) — where we split from a source, and why.
- Background: [spec/SPEC-draft.md](spec/SPEC-draft.md), [research/INDEX.md](research/INDEX.md), research/notes/.

When you finish, update TASKS.md (mark done, add follow-ups) and add anything that would have saved you time to
**Traps** below. Update STATUS.md only if the phase picture changed. Record every departure from a source
(paper, sibling, competitor, native renderer) in DIVERGES.md with the reason: platform bug, performance, licence or
simplification.

## Working rules

- **Build both, then decide.** When two approaches compete, implement both behind a setting and measure. Early on, more
  options is better. Decisions go to DECISIONS.md only after an A/B.
- **A/B by default.** Every experiment must produce two outputs the bench viewer can compare side by side (linear HDR
  images + timings), not a prose claim.
- **Questions for the maintainer:** give a suggestion plus pros and cons, and the A/B that would settle it.
- **No timings from a loaded machine.** Check load (`sysctl vm.loadavg`, GPU Chrome processes) before any timed
  run; numbers taken under high load are not reported as results, only as provisional with the load recorded.
- **Don't get trapped on timing.** Build first. Timing that decides a default or passes a gate goes in the
  [quiet pass](docs/internal/QUIET-PASS.md) queue, which the maintainer runs from a CLI session with every app closed; until
  then defaults stay on the current suggestion and best-effort numbers are labelled as such.
- **Correctness before timing.** CPU oracle or analytic expectation first; timing numbers name the device, browser and
  run conditions, and are compared as paired ratios on one machine, never across machines.
- **No readback inside timed regions.** No `mapAsync` in a frame loop.
- **Sibling repos** (`~/Developer/bvh`, `downsampler`, `Denoiser`, `upscaler`, `reflections`, `webgpu-ddgi`): follow
  their own CLAUDE.md/HANDOFF. Read-only unless the task says otherwise; when you do work there, keep their
  TASKS/DECISIONS/DIVERGES docs current the same way.

## Licences and clean room

Full rules, the source register, fences in force and the scan-before-reading procedure: [docs/internal/CLEAN-ROOM.md](docs/internal/CLEAN-ROOM.md).

- MIT/BSD/Apache/zlib code may be ported with attribution (add to THIRD_PARTY.md when it exists).
- **mutracer**: read, cite, compare; never copy code.
- **NVIDIA RTX SDK repos** (RTXPT, RTXDI, RTXGI, SHaRC, NRD): no code. NVIDIA papers, books (Ray Tracing Gems),
  talks and blog posts are fine.
- **NRD**: never open its code or any port of it (Denoiser clean-room rules,
  `~/Developer/Denoiser/docs/research/rt-denoiser/RULES.md`). Native NRD runs only via the Denoiser Windows harness;
  we consume its output images.
- GPL / non-commercial (rindr): ideas only. No licence file: read only. Exception: VkNRC may be built natively and its
  design followed closely for research track N (D28, D29); its source text still never enters this repo.
- Third-party clones in `research/sources/` are read-only. Never build or run them. Native tools we build (pbrt-v4,
  Mitsuba) get their own checkout under `.cache/native/` (git-ignored).

## Conventions (from spec §3; the single source is packages/raytracer/src/contract/)

- Right-handed, +Y up, metres. View space looks down −Z. Column-major matrices.
- Linear scene-referred HDR inside; f32 accumulation; f16 only for storage/AOVs.
- `viewZ` negative in front. Motion = NDC delta **current − previous**, +y up, jitter-free.
- Normals world-space; adapters convert (OIDN aux wants view-space).
- Jitter in pixels, x right / y down, [−0.5, 0.5]; exactly one jitter owner per pipeline.
- Image row 0 = top. Interchange images are **PFM** (float32, linear); PNG only for previews.
- WGSL prefixes: `bvh*` belongs to @pmndrs/bvh, `gi*` to @pmndrs/gi, `rt*` raytracer, `pt*` pathtracer. `nn*` is the private research MLP
  (`packages/mlp`, track N).

## Tooling

pnpm workspace, TypeScript (strict, ESM), Node 22 (runs `.ts` directly via type stripping), Vitest, Vite.
`pnpm test` (unit, no GPU), `pnpm typecheck`. GPU pages run in headless Chrome via `bench/runner` (port of bvh's
`tests/gpu` runner).

## Developing against local siblings

`@pmndrs/bvh` and `@pmndrs/downsampler` (packages/raytracer, bench) are installed from npm. To work against a checkout, add an
override to `pnpm-workspace.yaml`, run `pnpm install --offline`, and do not commit it:

```
overrides:
  "@pmndrs/bvh": link:../bvh
  "@pmndrs/downsampler": link:../downsampler
```

(paths are relative to the workspace root; `pnpm build` in the sibling after each change, consumers read its `dist/`). `bench/runner/server.ts`
allows the linked realpath in `server.fs.allow` and always sets `optimizeDeps.exclude: ['@pmndrs/bvh']`, so build workers load either way.
To go back: restore `pnpm-workspace.yaml` and `pnpm install --offline` (or online). Verified 2026-11-19: with the override the links point at
`../../../../bvh` and typecheck / pages see the checkout; without it they point into `node_modules/.pnpm/@pmndrs+bvh@0.1.0_...`.

## Traps (add to this list)

- For single-frame NRC texture comparisons, set the same seed and sample index on the plain and cache kernels. The plain bench adapter defaults to seed 0 and the cache defaults to 1. Misaligned primary jitter can look like light leaking into a black texel. Compare the primary albedo planes before scoring. [Checker regression](bench/nrc/factor-check.ts)

- The Chrome/Metal NRC frame kernel can reach a ten-storage-buffer device limit before adding hash queries. Bind the grid checksums and resolved RGB/count as one snapshot. Bind training vertices and per-path sums as one allocation in the hook, with aligned subranges in the later passes. Check both beauty-only and frame-plane kernels. [Phase 1](docs/internal/design/nrc-experiments.md#phase-1-results-on-the-mac)

- Chrome quantizes `timestamp-query` to ~100 µs unless developer features are enabled
  (`--enable-webgpu-developer-features`; the runner sets it). On Chrome 157 / Apple it measured 1 ns steps even
  without the flag. Run `--page timer-calibration` once per session anyway. In-page `performance.now()` is 100 µs.
- Without developer features Chrome hides `adapter.info.description`; on Mac `description`/`device` are empty anyway.
- Node 22 type stripping: `.ts` imports need explicit extensions, and constructor parameter properties
  (`constructor(private x)`) are rejected. `enum` and `namespace` too.
- WGSL uniformity: `subgroupBallot` etc. inside non-uniform control flow fails to compile. Keep subgroup ops in
  uniform flow.
- Prepending `enable` lines shifts WGSL error line numbers; `wgslEnableLines` reports the count.
- pbrt-v4: `path` integrator can't disable RR (we patch it, V4); fov applies to the shorter image axis; only square
  equal-area octahedral env maps; `remaproughness false` + alpha. White L=1 reads exactly 1.0 with default film
  settings: don't set sensor, iso or white balance.
- Mitsuba 3: `max_depth` = our `maxDepth + 1`; BSDFs are one-sided (wrap in `twosided`); spectral variants break
  `rgb` k=1000, export grey eta/k as constant `spectrum`; stdout ends with an ANSI escape.
- Smooth dielectric furnace needs maxDepth ≈1000 (100 loses 0.1%).
- Reference renders are git-ignored (22 MB); re-render with `pnpm --filter @pathtracer/bench references`
  (Cornell 512² takes ~18 min pbrt / ~9 min Mitsuba at 4096 spp on M5 Pro).
- JS FLIP at 4K takes ~10 s (metrics ~2.6 s); the viewer runs them in a worker.
- Non-finite pixels are excluded from every metric and counted; the viewer shows them magenta.
- Metal fma contraction broke watertight triangle tests in bvh (fixed there as `bvhEdgeFunction`). Any new
  triangle/box test must pass the bvh watertight oracle on Apple.
- Never test NaN / infinity with a float comparison in WGSL: on Apple/Metal `x != x` caught 0 of 6 NaN patterns and `x - x != 0.0` missed both infinities (`--page finite-check`). Use
  `rtIsFinite` (`packages/raytracer/src/contract/finite.ts`, exponent bits through `bitcast<u32>`); append `rtFiniteWgsl()` to a module that needs it.
- WGSL has no single-dispatch "last workgroup" handoff guarantee (downsampler learned this). Use separate dispatches.
- Windows DXC compile time blows up with shader size; keep generated kernels under ~50 KB WGSL.
- Bindless (`chromium-experimental-sampling-resource-table`) is textures-only and not on macOS yet.
- bvh's per-triangle material id is 16 bits (max 65534). Treat it as an index into our own table.
- bvh comes from npm (`^0.1.0`, D33). Only against a LINKED checkout ("Developing against local siblings") are bvh changes visible after `pnpm build` in ~/Developer/bvh (consumers read `dist/`); the npm install is the published build.
- Mitsuba `rr_depth` = pbrt `rrdepth` + 1 (verified by a one-bounce furnace variance test); Mitsuba rejects `rr_depth` 0.
- Pick spp as 1024/4096: Mitsuba multijitter rounds to a square, pbrt zsobol to a power of two.
- Khronos Sponza ships glTF + `.bin` only (no glb). End walls at x = −11.4 / +10.4: a camera at x = −12.5 is outside
  and renders black. Fetch with `node bench/assets/fetch.ts` (pinned commit + sha256 in `bench/assets/MANIFEST.json`).
- Competitors: the glTF exporter is Node-only, so pre-export with `node bench/adapters/export-scenes.ts`
  (→ `bench/assets/generated/web/`). An edited exporter IS detected now (P0.22): bump `EXPORTER_VERSION` in `bench/exporters/export-version.ts` (the
  `export-version.test.ts` hash test tells you when), then re-run it; a sidecar without the version throws "is stale".
- three-gpu-pathtracer: `useMegakernel(true)` resets settings (set them after); rect lights are invisible to camera rays
  unless `visibleToCameraRays`; `clampIndirect` defaults to 10; alpha blending drops escaped samples unless the clear
  alpha is 1.
- This Mac is shared: other agents' headless Chrome and vitest jobs do not take the GPU lock. During P0.9 the load average
  was 97-779 with 20-39 GPU processes and repeats of one cell moved by up to 1.75x. Check `sysctl vm.loadavg` and
  `ps -eo command | grep -c type=gpu-process` before timing, quote min..max, never a single run.
- Reference noise (P0.29): `baseline.ts` prints a floor-corrected relMSE and target next to the raw ones (`bench/metrics/ref-noise.ts`); with pbrt + Mitsuba as the pair
  the correction is optimistic (their bias counts as noise), so quote both and never replace the raw number.
- relMSE against a 4096 spp reference has a floor (Sponza: Mitsuba noise alone about 2e-3, pbrt-vs-Mitsuba 4.1e-3, Cornell
  4.4e-4). Targets under 2x the floor are not measurable; `bench/adapters/baseline.ts` marks them. A curve that stops
  following 1/spp (mutracer on Cornell) is a bias floor: do not extrapolate it.
- A page that runs one long synchronous loop (tgpt's timed replay, minutes on Sponza) cannot answer DevTools: `Runtime.evaluate`
  timed out after 30 s and failed the run. The runner now treats that as busy (V17); a new adapter should still await
  something between chunks.
- tgpt and mutracer use a deterministic Sobol sequence: repeats share one noise realisation, so error has no run-to-run spread,
  only time does. tgpt time to the first snapshot is about 2x per-spp price (fixed per-call cost), so fitted k is slightly above 1.
- `nohup sh -c "a; b" &` chains: killing the `sh` leaves the running child; wait for its pid (`kill -0`) and queue a new chain.
  macOS has no `timeout`; bound loops with a counter.
- The Mac is shared and other agents' Chrome jobs don't take the GPU lock. The runner samples load average and foreign
  Chrome GPU processes before every run (`bench/runner/load-check.ts`), waits `--load-wait` (120 s), then marks rows
  `valid=0` with note `loaded` (`--strict-load` fails). Quote timings only from rows without `loaded`. Windows has no
  `loadavg`, so it uses the CPU busy fraction over 1 s and PowerShell/CIM for process command lines (`tasklist` shows none).
  Count only browser GPU processes (`isBrowserGpuProcess`): Electron/CEF apps (Spotify, Discord, Notion, Creative Cloud,
  the Claude app) each run a `--type=gpu-process` helper too, and counting them marked every run on a quiet Mac `loaded`.
- FLIP (P0.14): HDR-FLIP derives its exposure range from the REFERENCE only (start = log2(xMax/Ymax), stop = log2(xMax/median)).
  A flat or dark reference gives 2 identical exposures and a firefly merely saturates (error ~0.07); a reference with a
  lamp spans the low exposures that expose it. Its tonemap is its own (ACES with 0.6 cancelled), there is no EV, and its mean
  is always higher than LDR-FLIP's (about 1.5-2x on Cornell): quote the two as separate metrics, never mixed. Mean FLIP of
  either kind barely moves for 13-52 fireflies in 262k pixels (0.0236 -> 0.0253); check relMSE, firefly % and max FLIP too.
- FLIP on PNG input needs the sRGB decode; our metric takes tonemapped radiance (display-linear). Feeding encoded values
  without the decode inflates the mean (0.1737 vs 0.1597). `validate-flip.ts` needs `.cache/flip-validation/` (clone of
  NVlabs/flip + a venv with pip `flip-evaluator`; `work/prep.py` writes the PFMs). Run Python with `-I`.
- HDR-FLIP costs one LDR-FLIP per exposure (Cornell: 8, NVlabs pair: 14): ~1.1 s per exposure at 1280x720 single thread, 38 s
  for the 1080p NVlabs pair serial, 8 s on worker_threads. Use `flipHdrParallel` (Node) and never in a frame loop; the viewer computes it on demand (H).
- `pnpm typecheck` can fail on another agent's half-written files (seen: `packages/raytracer/src/trace/index.ts` importing a
  missing `./batch.ts`); check `git status` before chasing it.
- Blue noise (P0.17): a vec2 made of two independent scalar void-and-cluster channels is only weakly blue for a 2D
  integrand (a threshold of a combination keeps ~34% of white's low-frequency error); use the jointly optimised `gf`
  textures. A 2D texture animated by the golden-ratio shift is a strong baseline that our `st` did not beat.
- Never decode the 16-bit blue-noise PNGs through a canvas or `createImageBitmap` (8-bit); use `decodeBlueNoisePng`.
  Their `.f32` twins are git-ignored; `pnpm bluenoise:generate` rebuilds them (~30 s).
- Subagents cannot `Write` report-style `.md` files (harness hook): hand the text to the lead to place.
- bvh's CPU walk (`createCpuTracer`, `CpuSceneBvh.raycast`) does f64 arithmetic on the f32 scene; the GPU walk is f32.
  Never expect bit equality near edges: `bench/pages/trace-core.ts` classifies ties, grazing contacts and t position
  error (V27). Two CPU walks over different trees also disagree on rays that merely touch a convex edge. No CPU walk
  can be bit-exact: GPU `1/x`, division and `sqrt` are up to 2 ulp off and `dot()` is fused (bvh measured on D3D12).
- A ray aimed at a convex edge or corner of a solid from outside only *touches* it: hit and miss are both right. Only a
  miss where the ray *crosses* a shared edge (all triangles around it face the ray the same way) is a watertight slip.
- A new `link:` dependency in `bench/package.json` needs `pnpm install --offline` before typecheck or Vite see it.
- `trace-core` (all four scenes, 590k rays, CPU oracle in the page) takes ~4 s; `scenes=edges,cornell,quad-light
  sceneTrees=0` for a quicker loop. A page that hangs until the runner timeout is usually an un-pumped `SceneTrees`.
- `SceneTrees.whenBuilt()` never resolves on its own: builds start in `update(encoder)`. One update first is enough:
  `frame(); await trees.whenBuilt(); frame();` (bvh, X2 item 4).
- bvh build workers under Vite: with bvh linked, its realpath must be in `server.fs.allow` (done in
  `bench/runner/server.ts`), or Vite answers the worker file with 403 and builds fall back inline; npm installs also
  need `optimizeDeps.exclude: ['@pmndrs/bvh']`. Check `notes.workers.*.inlineReason` in trace-core's result to catch a
  silent inline fallback.
- Sponza has duplicate triangles (same 3 vertices). Rays through them hit both; GPU and CPU (or two trees) legitimately
  name different ones (`primary_tie` in trace-core). They also double-count in area/power sums (P1.10).
- Denoiser's `tools/gpu-lock.sh` (used by bvh sessions) never clears a lock directory whose owner died; our node
  runner (`bench/runner/gpu-lock.ts`) does. After killing a runner, check `/tmp/rt-gpu.lock/owner` and, if that pid is
  gone, remove the whole directory (`rmdir`/`rm -r`), never only the `owner` file: an empty lock directory reads as
  "unknown owner" and blocks shell callers forever (our runner clears one after 30 s).
- Short GPU passes (~5 ms) on a Mac in use read up to ~2.4x slow in bursts (other apps' GPU work lands inside the pass,
  correlated across kernels). Time with many interleaved repeats and take a low percentile (trace-timing uses p10 of 30).
- pbrt-v4's VNDF sampler picks its tangent by `wh.z < 0.99999`; GPU `normalize()` rounding flips that basis near the
  threshold, so GPU and CPU `u -> wi` differ for narrow lobes while the distribution is identical. Compare distributions,
  or skip the threshold neighbourhood (`bench/pages/bsdf-check.ts` does).
- A rough dielectric's `f` in radiance transport includes 1/eta'², so its albedo is R + T/eta'² (below 1 from outside,
  above 1 from inside). Check energy conservation with `transport: 'importance'` (R + T ≈ 1).
- ∫pdf of a rough conductor/dielectric lobe is 1 minus the chance the sample fails (below the horizon, TIR), not 1.
  Brute-force integrating a GGX lobe on a uniform (θ, φ) grid fails at roughness 0.05: use polar coordinates around the
  mirror/refracted direction with a radial warp (`bruteForceAlbedo`).
- WGSL reserves identifiers you wouldn't expect (`meta`, `filter`, `target`, `set`, `ref`, `from`, `layout`, `self`,
  `type`, `final`, `partition`, `pass`, `patch`, `module`, ...). Using one only fails on the GPU; run
  `packages/raytracer/src/scene/scene-wgsl.test.ts` (it carries the list) after adding names to generated WGSL.
- bvh's walk WGSL is ~40 KB, mostly comments: a module with it plus the scene copy passes the 50 KB cap unless comments
  are stripped (`rtModuleWgsl({ scene })` strips by default and keeps line breaks, so error line numbers still match).
- WGSL `unpack2x16unorm` isn't guaranteed bit-exact and GPU division isn't correctly rounded: decode unorm16 as
  `f32(q) * fround(1/65535)` (a multiply), which stays bit-identical to the TS twin.
- `rtModuleWgsl` already runs the caps preprocessor and puts the `enable` lines first. Appended WGSL must not go through
  `buildWgsl` again: a second `enable` block mid-file fails to compile.
- One uniform value per dispatch inside one command encoder needs a ring of dynamic-offset slots: repeated
  `queue.writeBuffer` to the same range before one `submit` leaves only the last value.
- Sun cone sampling in f32: `1 - cos(0.00465)` keeps about 3 digits. Use the stored solid angle and test containment
  with `|d - s|² <= 2(1 - cos)`.
- Bench adapters imported from Node tests must lazy-import `runner/page-client.ts` (it reads `location` at load).
- `matrix.ts` appends its CSV rows to the shared `competitor.csv`, also for our own renderer (`pt-megakernel`).
- Conductor furnace: pbrt (0.69285) is the target; Mitsuba reads 0.69040 (its separable Smith G, D15). A Mitsuba plateau
  there is its bias, not ours.
- Own renderer runs: `node bench/adapters/matrix.ts --renderers pt-megakernel --scenes ... --spp 1024 --snapshots
  16,64,256 --name <n> [--extra pt_sampler=pcg]`, then `node bench/adapters/pt-agreement.ts --report <n>`.
- ThreeRT (research/sources/web/ThreeRT) is MIT, but its history before `5cb95f6` is fenced (D35): the authors found code written from Unreal Engine
  source and denoiser passes whose NRD provenance they could not establish, and replaced both in `5cb95f6` (meshy-dev/ThreeRT#78, their `docs/PROVENANCE.md`).
  Our clone (`8964dc4`) predates it: never open its code. Re-clone at `5cb95f6` or later and run the provenance scan before reading (docs/internal/CLEAN-ROOM.md §4).
  Its "unbiased reference" is its own renderer and its defaults clamp indirect light: override them before comparing (notes/16-threert.md).
- Rayzee's NRD port is wider than the 3 deleted files: never open `rayzee/src/viewer/denoise/` or its NRD settings
  (docs/internal/CLEAN-ROOM.md §4).
- Run `node research/tools/provenance-scan.ts <clone> --git` on every new third-party clone before an agent reads it.
  Report evidence classes ("cites NRD source for X"), never conclusions you haven't seen ("written from NRD").
- `pt-megakernel` loads file geometry (Sponza) from the web glb export, not the Node glTF loader: run
  `node bench/assets/fetch.ts` and `node bench/adapters/export-scenes.ts` first (a stale export throws on the SceneDesc
  sha256). `readGlbMeshes` (`bench/adapters/shared/glb.ts`) reads only our own export: float POSITION/NORMAL, u32
  indices, no node matrices, no strides.
- Sponza at 1024 spp reads relMSE ~8e-3 against the 4096 spp references; that is noise, not error. Judge agreement by
  mean/relBias, block means against the references' own spread, and the 1/spp slope.
- `SunInput.direction` is the direction light travels (down for an overhead sun); `RtSunLight.direction` points toward
  the sun. The wrong sign gives a plane lit only by the sky, not an error.
- Moving text between `rtModuleWgsl` and the integrator's appended parts changes the kernels even though the declarations are the same: pruning keeps declaration ORDER and a blank line survives
  where a pruned block stood. The module's light sampling (`scene.sampling`, P2.11) is therefore appended after the surface / shade text, with the one `\n` the old append had, and the
  wavefront's intersect / shadow kernels get a scene module without it (`sampling: false`). Check any such move with `node bench/size-snapshot.ts <dir>` (and `split`) before and after, `diff -rq`.
- `rtModuleWgsl` with `shade` is ~50 KB unminified: pass `minify: true` (`rtMinifyWgsl`, keeps line numbers).
  `shade: true` already appends `rtLightSampleWgsl`; appending it again declares it twice.
- pt's material adapter thresholds metalness at 0.5 and makes non-metals pure Lambert (no dielectric lobe): compare
  `rtShade` FULL with pt only on diffuse or eta/k conductor materials.
- OpenPBR mode cuts a fractional `coatWeight` / `transmissionWeight` at 0.5 unless the kernel has `materials.weightBlend: 'stochastic'` (V610; `pt_weight_blend=stochastic`; give `ptMaterialFeatures(table, { weightBlend })` the same
  setting or the lobes a weight in (0, 0.5) needs are not compiled). A scene whose layers are fractional (a weight map, a 0.3 coat) reads 4-100% off pbrt / Mitsuba without it (`wblend-*` scenes, `--page weight-blend-check`).
  A weight of exactly 0.5 is a knife edge in the default mode (f64 features vs the unorm16 record, V614). The pick has its own sampler pair (`ptWeightPair`); ReSTIR and `materialLod: 'secondary'` refuse it.
- Mitsuba 3's `envmap` looks rows up at `v * (H - 1)` (not `v * H - 0.5`): a `0.5 - v` texel vertical shift, +0.4% on a
  sun-lit plane. The exporter pre-warps the rows (`equirectForMitsuba`, V50); any new `hdri` Mitsuba reference needs it.
  To separate lookup from shading bias, render a diffuse plane under the map (no occluders): radiance = rho/pi * the
  cosine integral of the bilinear map, a CPU quadrature to 1e-5 (single bounce, so `direct` with emitter-only / BSDF-only
  sampling in Mitsuba tells lookup from sampling). A per-pixel background comparison cannot see a sun outside the view.
- Binding one buffer as read-only and read-write storage in the same compute pass fails validation: give dummy
  bindings their own buffers.
- Timing short GPU passes (P1.6a): time N back-to-back dispatches in one command buffer (>= 0.5 s, timestamps around the
  whole batch) instead of single ~4 ms passes; the old p10-of-30 read ~2x slow and p90/p10 1.2-3 on a quiet M5 Pro (clock
  ramp), the batch reads max/min ~1.001. `trace-timing pageAb=<key>=<A>,<B>` interleaves two variants ABBA in one page.
- Wavefront per-stage timing (P3.8, `stageTiming` / `pt_wf_stage_timing=1`): timestamps exist only at compute-pass boundaries, so a stage-timed encode is one pass PER DISPATCH (2048 per query set,
  the 4096-query limit; later passes run untimed and are counted in `wf_stage_untimed_passes`). Read it with `await kernel.collectStageTimes()` after the submit, never before (`encode` and `finish` stay
  free of `mapAsync`; `finish` collects once after the drain). The sum of the kinds is not the unsplit wall time (V450): quote the SHARES and pair the sum against an unsplit cell. Images with it on are
  per-pixel identical to off (no WGSL changes). `layers: 'auto'` needs `film` (the layer count is a WGSL constant, so it is decided at `create`).
- Queue at most one ~0.5 s timing sample at a time (`await queue.onSubmittedWorkDone()` between): many queued batches
  ended in Metal "GPU Timeout Error" and a lost device. A runner run also waits on the shared GPU lock behind another
  agent's page, which can stretch a loop of runs by minutes.
- Environment map (P1.4d): an alias table over all pixels of a 512x256 map fails in f32 (a 17-bit index leaves ~7 bits for the
  alias coin, so the sampled probabilities deviate from the table); use row-marginal + conditional CDFs (u.y rows, u.x columns).
  A stratified-grid test of a sin θ-weighted sampler needs many strata in the row dimension (4096) or its quadrature error is 1%.
- Environment map samplers (P2.8a, `envSampler: 'cdf' | 'alias2d' | 'aliasHier'`, `pt_env_sampler=`): the scene copy and the kernel must agree (`setScene` throws; the alias tables sit right after the map's CDF words). The P1.4d trap is about taking the alias COIN from the
  same `u` as a 17-bit index: `alias2d` takes the bin from `u.x` and the full-precision coin from `u.y`, `aliasHier` keeps both indices at 8-9 bits. A bin count that is not a power of two is wrong in f32 (bins differ by one 2^-24 grid point, 2% at 2^18 bins): the flat table is padded to a
  power of two. An alias sample whose leftover is exactly 0 sits on a pixel edge or, in the top row, on the pole (pdf 0, sample lost): the alias paths clamp the in-pixel coordinates (V447). A stratified (u0, u1) grid cannot test an alias sampler (fewer strata than bins = most bins never hit; a 64-column map with 64
  strata reads chi-square 27 per dof even for the CDF sampler): `env-map-check` histograms 4.2M random pairs. Alias maps are not monotone in `u`, so they lose the CDF sampler's Owen-Sobol stratification (env-sphere 1.25x / 2.1x relMSE at equal spp, same bias).
- The bench adapters run in the page: they fetch assets as `/bench/assets/<path>` (the Vite server serves the repo root); never
  `readFileSync` an environment PFM there. `pt-megakernel` records `envSampling: 'auto'` in its config (importance with a map).
- `matrix.ts` queues on the shared GPU lock: another agent's long `trace-timing` run made a 2.6 s render take 4 minutes of wall
  time. Check `/tmp/rt-gpu.lock/owner` first; the wait is not a hang.
- A Python-style multi-replace of WGSL template text in `light-sample.ts` can hit the same function name twice (the constant and
  the map variant of `rtSampleEnvironmentLi`): anchor replacements on unique text and run `pnpm typecheck` after each.
- Light selection (P1.4f): `lightSelection` only changes the alias-table weights (`lightSelectionWeights`, lights.ts); the real total power
  stays in `copy.totalPower` (the table's own `total` is 1 for a non-power strategy). Cornell, quad-light, env-sphere and Sponza have
  one light kind or no area light, so strategies tie or `cap` equals `power` there: use the `lights-mix` / `lights-mix-lamps` scenes
  (`bench/scenes/ab/`, no pbrt/Mitsuba reference: compare to our own 2 x 32768 spp renders; the 1024 spp cells take 0.1-0.3 s).
- Light grid (R5, `lightSelection: 'grid'`, `light-grid.ts`): the light pmf is a function of the SHADING POINT, so NEE picks with `rtSampleLightAt(u, p)` and the BSDF-hit MIS term of an emitter must use `rtLightPmfAt(index, prevP)` (the previous vertex), never the record's `light.pmf`;
  any other estimator that picks lights from the global table (ReSTIR, medium scatter vertices) would mismatch it, so `integrator.lightGrid` refuses them. The grid header is 3 vec4s after the light records (texture records move down by 3 only when a grid exists) and the cell tables are at the end of `data`;
  the kernel and the scene copy must agree (`setScene` throws; `ptSceneOptions` sets it). Judge it with `node bench/adapters/light-grid-ab.ts` (hashed seeds, reference = default alias at high spp, relBias z against the variants' own SE) and `--page light-grid-check` (GPU vs twin).
  A cell holds only `candidates` lights: with more lamps than that in reach the truncated lights get only `pGlobal x G`: 8 candidates + `pGlobal` 0.25 read 1.7x the noise of alias on `many-lights-256`, so the defaults are 16 and 0.5 (32 is better still on noise, its time is a quiet-pass question); `pGlobal 0` (no fallback) is unbiased but 17-44x noisier (firefly tails).
- Light tree (P2.35, `lightSelection: 'tree'` + `integrator.lightTree`): the scene copy and the kernel must both say tree (`setScene` throws on a mismatch; `ptSceneOptions` sets the kernel side from the copy). The pmf a tree pick reports depends on the shading
  point, so NEE and the MIS weight of a BSDF-sampled emitter hit must be evaluated at the SAME point (`surf.position` / `prevP`): a different point (an offset origin) silently biases the MIS weights. The tree's section sits after the light records (`LIGHT_TREE`), so
  the texture slots move by its size (`textureBase` is read from the header: never assume `lightBase + lightCount * 6`). Tree pmf of a one-sided light behind a point is 0 and the pick can fail ("none", 13% of random points on `many-lights-64`): that is mass lost,
  not bias. `matrix.ts` cells wait on the shared GPU lock behind other agents' multi-minute `nrc-study` pages (a 32768 spp cell sat 11 min with nothing wrong); `--no-lock --load-wait 0` is for correctness-only studies (`bench/light-tree-study.sh`), a killed `matrix.ts` leaves its `run.ts` child running (kill that pid too).
- Guide-table light pick (P2.35, `lightSampler: 'guide'`): only `rtSampleLight` changes (the light records keep their alias fields and pmf, so MIS, ReSTIR and volumes read the same pmf). Its relMSE gain over the alias pick (0.56-0.66x on `many-lights-64/256`, Owen-Sobol) is the CDF's STRATIFICATION: the pick is monotone in the sampler's number, the alias pick scrambles it; with `sampler: 'pcg'` the ratio is 1.000. Judge "same distribution" with `pcg`, "better" with the real sampler. A guide copy needs `integrator.lightGuide` (`setScene` throws on a mismatch) and WGSL calls its meta vec4 `gm`: `meta` is reserved.
- `rtShade` environment map (P2.8a item 5): without `scene.envMap` the module reads the constant MEAN of an `hdri` map (reflections' default; bytes unchanged), with it `rtShadeMiss` and the environment samples read the map (a miss of env-sphere was -30.6% on a Lambert plane at maxDepth 1). It adds about 4 KB of WGSL: a module with indexed leaves then needs `minify`. `envSampling: 'importance'` throws without the map. A scene copy built with `envCompensated` is for kernels with BSDF sampling only: `rtShade` (one light sample, no BSDF sample, no MIS) on such a copy never samples the dim sky and reads dark.
- Never `pkill -f` another job's name from an agent shell (auto-mode blocks it, and it could hit other agents' runs). A background
  sweep started with `nohup sh script &` can only be waited for; plan sweeps short (3 seeds x 4 strategies x 4 scenes took ~50 min
  with Sponza at 51 s per 1024 spp cell).
- Point and spot lights (S8a, `punctualLights` in the scene copy input, `integrator.punctual`): the sampler text is gated, so a kernel built without `punctual` falls through to the environment branch for a punctual light and reads
  garbage, not an error: `ptSceneOptions(scene)` sets it from `scene.copy.punctual`, and `setScene` throws when kernel and scene copy disagree (a page building its own options must pass it). The lights sit AFTER the environment in the light table.
  pbrt `"rgb I"` and Mitsuba `intensity` read W/sr 1:1 (unlike a guess at lm / candela scaling): check a new light type against the closed form first (`node bench/adapters/punctual-check.ts --report <r> --pair --refs`).
  glTF's spot ramp differs from both tools' smoothstep (V525): a reference scene keeps the inner and outer cones 0.01 rad apart.
- Megakernel text (P2.10): `ptMegakernelWgsl` prunes unreachable top-level declarations and renames top-level names to 1-2
  letters by default (40.4 KB, 43.2 KB with a map). Compiler messages would name `C5` at shifted lines, so there is a source map
  (P2.10b): `PtMegakernel.create`/`RtBatchTracer.create` already throw translated errors (original names, source line + context);
  by hand use `ptMegakernelBuild(...).map` with `rtMapCompilationInfo(await module.getCompilationInfo(), map)`, and compile
  through `rtCreateComputePipelineAsync({ code, map })`. Lines and names only (no columns); the source is the comment-free readable
  text. A new transform stage must return a line map and compose it (`rtComposeSourceMaps`). Tests that look for a name or constant in the kernel text must pass
  `shortenNames: false`. `rtShortenWgsl` skips any name also used as a member, parameter or local; keep new WGSL names unique
  per top-level scope. `node bench/size-breakdown.ts [--env]` prints where the bytes go.
- Textures (P1.4c): an sRGB texture must be `rgba8unorm-srgb` (hardware decode before filtering); decoding in the shader after a linear
  filter reads dark at edges. Alpha is never decoded. Colour fields (base colour, emission) need `srgb` textures, data fields (metallic-
  roughness, normal) `linear`: `buildSceneCopy` throws on a mismatch. Textures force `surface.positions` on (texture frame, cone LOD).
- Texture uv convention is glTF's: (0, 0) = first texel of row 0 (top-left), v down. pbrt-v4 flips t (the exporter writes v' = 1 - v to
  the PLY); Mitsuba `bitmap` reads v as glTF does (verified with an asymmetric marker texture; `MITSUBA_FLIP_V` in the exporter).
- pbrt `imagemap filter "bilinear"` still picks a mip level from ray differentials scaled by max(1/8, 1/sqrt(spp)); Mitsuba bilinear is
  level 0 only. Keep reference textures at most ~8 texels per pixel (or compare with Mitsuba) so pbrt stays on level 0.
- Per-slot uv transform (P1.4c1): a scene whose textures carry `uvTransform` has `TextureLayout.transforms` and 3 vec4u per texture slot; every kernel and scene copy must agree (a layout without it reads the one-vec4 records at the wrong stride). `rtTexRecord` returns the base record with the table index of the matrix in `.w`
  (the mip count, read by no shader), so any new WGSL that reads a record must pass it back to `rtTexSampleRecord` / `rtTexLodOf` untouched and never read `.w` itself. Keep `bake` for reference scenes: pbrt / Mitsuba exports throw on a `uvTransform`. A normal map's tangent turn assumes a conformal mesh uv map (V501). `node bench/runner/run.ts --page texture-transform-check` is the check.
- Second uv set per slot (P1.4c1, `TextureInput.texCoord` 1, `uvSets: 'slot'` in the loader): slots read it through the module-scope privates `rtUv1` / `rtUv1Frame` that `rtSurface` writes (V600), so a lookup must follow the `rtSurface` of its own hit; ReSTIR and MaterialX refuse such a scene. `TextureLayout.uvSets` must match between the kernel and the scene copy (`PtMegakernel.setScene` throws), the set bits live in the slot record's last word (mip count: mask it with `0x3fffffff`, `unpackTextureSlot` does). A second uv set on a mesh is opt-in (`SurfaceLayout.uvs1`): a scene without it keeps its vertex stride. Mind the order of the GLTF texture entry keys: every further use of an image (another transform OR another set) gets `~n`, also when the first use had neither.
- Normal map frames: glTF green = image up = decreasing v; the bitangent is cross(n, t) x handedness. Verify any change with
  `--page texture-check` (closed-form normal-map planes to 1e-7), not by eye.
- A texture bucket is one binding + one sampler (wrap mode is part of the bucket); 8 buckets by default, merged when more. WGSL has no
  sampler arrays. `rtSceneCopyLayoutEntries(0, copy.textureLayout)` must be used for the layout, or the bind group will not match the kernel.
- Extension maps (P1.4c5, V575-V579): the material record is full, so transmission / clearcoat / clearcoat roughness / specular / specular colour / sheen colour / sheen roughness slots live in a per-material side table behind the texture records
  (`EXT_TEXTURE_FIELDS`; `TextureLayout.ext` turns on the struct fields, the `rtMaterial` fetch and the `rtApplyMaterialTextures` lines, all JS-gated, so other kernels keep their bytes). A new map is one more entry in `EXT_TEXTURE_FIELDS` / `EXT_TEXTURE_SPACE`
  (lane 7 is spare), `GLTF_EXT_TEXTURE_SLOTS`, `OPENPBR_EXT_TEXTURE_KEYS`, `openPbrToRtMaterial` and the `EXT_APPLY` table in scene-wgsl.ts. Check one with `--page ext-map-check`: a SOLID texel map must equal the factor-only render per pixel (same seed), a checker must not.
  The pathtracer thresholds `coatWeight` and `transmissionWeight` at 0.5 (bsdf/adapter.ts), so a texel of 96 in a coat map renders no coat at all; use 200 (on) / 50 (off) in tests. `bench/pages/scene-copy.ts` lists RtMaterial fields from `defaultMaterial()`: it filters the ext slots.
- `rtTexSample` hardware filtering has 8-bit weights: compare against the f32 twin with 1e-2 absolute, never exact.
- A textured emitter (`emissionTexture`) is left out of the light table on purpose (V52); a kernel built with `textures` and a scene copy
  without (or the reverse) throws in `PtMegakernel.setScene`.
  `texturedEmitters: 'uniform' | 'luminance'` (scene copy option, P1.4c6, V490-V494) puts it in the table: the kernel then needs `integrator.texturedEmitters` (the bench adapter sets it from the
  copy; `setScene` throws for a copy that has them and a kernel that does not), a light record's words 16-17 hold the table address and grid as raw u32, and the BSDF-hit MIS weight multiplies in `rtTlHitFactor`.
  Judge it with `--page tex-emitter-check` (closed form at maxDepth 1): take the standard error from one value per block (luminance), not from the three channels (they are not independent), and read the noise
  ratio vs BSDF-only at low spp or with `sampler=pcg`: Owen-Sobol stratifies the BSDF-only estimate of this smooth integrand so well that at 4096 spp uniform NEE is no quieter than it.
- Adding a member to `MaterialDesc` (bench/scenes/schema.ts) breaks `pnpm typecheck` in every exhaustive `switch (m.type)`:
  `bench/exporters/pbrt.ts`, `mitsuba.ts`, `gltf.ts` (add a `case` that throws) and `bench/src/adapter.ts` (`FeatureSupport.materials`).
  `materialFromDesc` in `to-scene-copy.ts` must map it too.
- glTF material defaults are not OpenPBR's: no `pbrMetallicRoughness` means white, metallic 1, roughness 1 (OpenPBR: 0.8 grey,
  metalness 0, roughness 0.3), so `gltfMaterialToOpenPbr` always writes baseColor/metalness/roughness explicitly. `KHR_materials_transmission`
  without `KHR_materials_volume` (or `thicknessFactor` 0, the default) is a thin surface: `geometryThinWalled`. `attenuationDistance` absent = infinite
  = no medium. `IORTestGrid` carries a volume on transmission-0 materials: read the factor, not the extension's presence.
- glTF anisotropy to OpenPBR (`gltfAnisotropyToOpenPbr`) is not invertible at roughness 1 (alpha_t = alpha_b = 1 whatever the strength).
- Tier 1 models: `node bench/assets/fetch.ts` (24 MB, `downloads/tier1/<Name>/`), then `node bench/scenes/tier1/goldens.ts --check`. The goldens
  carry the sha256 of the model; a glb is read through `parseGlbContainer` (JSON chunk only). A new Tier 1 model: pin it with a throwaway
  script that downloads, hashes and writes the manifest entry (the committed manifest is the only record of the hashes).
- GitHub's contents API (`api.github.com/repos/.../contents/<path>?ref=<commit>`) lists a model directory at the pinned commit without cloning;
  `raw.githubusercontent.com/<repo>/<commit>/...` serves the files. Only `IridescenceDielectricSpheres`/`IridescenceMetallicSpheres` lack a `glTF-Binary/`.
- Layered BSDF (P2.21): pbrt's `LayeredBxDF::f` and `Sample_f` do not agree (the exit-MIS weights mix an inside-direction and an
  outside-direction density, +3.5% at roughness 0.3, +7% at 0.5 for a white base), and its `PDF` integrates to 1.5-2.7, not 1: test `f`
  against the sampler with `exitMis: 'none'` and never assert pdf <= 1 for the stochastic one. OpenPBR-style albedo scaling is ~33%
  brighter than the walk for a base of 0.8 (no internal reflection): a white-furnace test cannot see it, compare a base < 1.
- A white-furnace test of a stochastic layered BSDF needs `thickness: 0` (pbrt's default 0.01 attenuates by exp(-0.01/cos) per crossing),
  a deep walk (maxDepth 200) and a smooth or roughness <= 0.1 interface (a rough interface loses single-scatter energy at every crossing:
  0.94 at 0.3). Eval of a smooth coat is only the walk: add the delta reflection `F(mu)`.
- `thickness` 0 in a layered walk breaks the interface alternation (`z == thickness` always): clamp to a tiny positive value (pbrt does).
- WGSL const-array LUTs cost text: print `Number(v.toFixed(4))` and drop the leading `0` (`String(Float32)` prints 17 digits and tripled
  the table). `var<private>` for a table indexed at run time.
- macOS `sed -i` needs `-i ''`; a failed `sed -i` in a chain is easy to miss. Use python or the Edit tool for source edits.
- pbrt `coateddiffuse`/`coatedconductor` lose energy at their defaults: `thickness` 0.01 is an absorber even with `albedo` 0 (8% of a white
  furnace) and `maxdepth` 10 truncates the walk (7% more). The exporters write thickness 1e-6, maxdepth 64 (V60).
- Mitsuba `rgb` values on a medium parameter are reflectances and must be in [0, 1] (`sigma_t` 2.4 fails to load): write `scale` times a
  normalised rgb. pbrt uplifts RGB `sigma_a` spectrally, so saturated absorbers are off by up to 8% per channel; grey is exact (V62).
- pbrt `volpath` is patched like `path` (`rr`, `rrdepth`, V59). The patch file is the `git diff` of `.cache/native/pbrt-v4`: after editing the
  working tree regenerate it with `git diff > bench/references/pbrt-no-rr.patch`, then `ninja -C .cache/native/pbrt-v4/build`.
- pbrt `mix` picks material[1] with probability `amount` (hash-based per shading point), Mitsuba `blendbsdf` `weight` is the weight of the second
  child. Do not wrap a transmissive child (dielectric) in `twosided` in Mitsuba; wrap the one-sided leaves individually.
- `openpbr` export: class C throws unless `coverage` is passed (`ExportOptions.coverage`, `render.ts --coverage`); coverage output is flagged
  `coverage:` in the sidecar and is not a reference. Both mesh and material emission on one mesh throws.
- glTF scene loader (P2.19, `bench/scenes/gltf-scene.ts`): `loadGltfScene` groups triangles by material; the flat `loadGltfTriangles` (Sponza,
  `file` geometry without `select`) is unchanged and pinned by sha256 in `tier1/gltf-scenes.test.ts`: keep `gltf-loader.ts` output byte-stable.
  A `file` mesh with `select.material` (and `attributes`) resolves through `loadFileGeometry`, which keeps the last loaded scene, so resolve a
  scene's meshes together. Material index -1 = primitives with no material (the glTF default material, white metal roughness 1): sidecars drop it
  unless `includeDefaultMaterial` (MetalRoughSpheresNoTextures: unlabelled text plane at z = 0).
- Tier 1 static scenes (`tier1/gltf-scenes.ts`) build their material table from the committed goldens, so they exist without the download, and a
  test rebuilds them from the model. A golden regenerated by `goldens.ts` changes the scene; keep `scene.json` hash users in mind.
- Texture decoding is Node only: `generator: 'image'` textures need `gltf-images.ts` imported (`file-geometry.ts` does it) or `generateTexture` throws.
  `scenes/index.ts` must stay browser-safe (the competitor page bundles it): static scenes read goldens by JSON import, never by `node:fs`.
- Khronos test models are not metres-sized: `MetalRoughSpheresNoTextures` is 7 mm wide (spheres 0.7 mm), so its scene scales x1000 (`GltfSceneBuild.scale`);
  `IORTestGrid`/`SheenTestGrid` are ~0.5 m, `AttenuationTest` 20 m. Check the bounds before choosing a camera or an epsilon.
- `jpeg-js` (BSD-3-Clause, `bench` dependency) decodes ClearCoatTest's one JPEG: mean 1.7 / 255 (max 22) away from libjpeg (PIL) because it upsamples 4:2:0
  chroma differently. Exporters write the decoded texels as PNG, so every renderer still reads the same bytes. PNG decoding is bit-exact vs PIL.
- Models' "instanced triangles" in tier1.md are per unique mesh: baked, `AnisotropyRotationTest` is 13,876 (a mesh used twice) and the iridescence
  spheres 617,406 file triangles of which 16,212 are zero-area sphere-pole triangles dropped by the loader (601,194 kept).
- OpenPBR mode (P2.21/22/30): `ptBsdfFromMaterial(m)` is the legacy adapter (a non-metal is pure Lambert); `ptBsdfFromMaterial(m, options, u)` is OpenPBR mode, used only by a scene
  with an `openpbr` material (`pt-megakernel` decides; the `pbr` textured scenes stay legacy, so their images and the Tier 0 kernel text do not move: re-check with
  `node bench/size-snapshot.ts <dir>` before and after a change and `cmp` the files, and `cmp` the 64 spp PFMs). Template strings in the WGSL generators: a gated block must emit
  exactly the old text when off, including blank lines (`${on ? `..\n` : ''}` placed so that no extra `\n` appears), or the kernel is not byte-identical.
- `PT_BSDF_LAYERED` reuses `PtBsdfParams` (`reflectance` base, `eta` Fresnel scale, `k` = thickness / internal reflectance): do not read `eta` as an IOR for that kind. A stochastic layered sample's `pdf` is
  only proportional (`PT_FLAG_PROPORTIONAL`): MIS needs `ptLayeredPdf` as the previous pdf, the throughput uses the sample's own `f |cos| / pdf`.
- A layered kernel is 48-53 KB (the Tier 1 scenes have an env map): over the 50 KB DXC class, see integrator.md open choice 11. `ptMaterialFeatures` keeps thin / medium / layered / mix code out of scenes that do not need it.
- The web glb of an `openpbr` scene (`export-scenes.ts`) is geometry only (black placeholder materials; the glTF exporter has no `openpbr`); it is one node per mesh in scene order, already in world space,
  and `pt-megakernel` reads the i-th primitive for the i-th mesh and applies an identity instance transform to file meshes (the old single-file path applied the scene transform on top of the baked one: harmless only because Sponza's is identity).
- Medium / thin tests: `bench/scenes/ab/openpbr-check.ts` has closed forms (thin sheet T' = (1-R)/(1+R), thin furnace 1, Beer slab T^2 x / (1 - R^2 x^2), layered furnace) at a 1 degree field of view; a wider angle changes Fresnel.
  `node bench/runner/run.ts --page openpbr-check` compares the OpenPBR WGSL with its TS twins.
- On a loaded Mac `matrix.ts` waits `--load-wait` (120 s) per cell; correctness-only runs pass `--load-wait 0` (rows are then marked `loaded`, so no timing from them).
- A stochastic layered `Sample_f` overflows f32 at near-smooth roughness (alpha ~0.002: each bounce multiplies f and pdf by ~1e4): inf / inf = NaN pixels, 1 in 1300. Rescaled in the sample (V72). pbrt's own `coateddiffuse` prints
  "Not-a-number radiance value" at roughness 0.06 and blacks those samples. Check `non_finite_pixels` on any new layered scene and run `openpbr-check` (`stochastic_non_finite_mismatch`).
- pbrt is spectral: a saturated base colour under multiple scattering (a layered base, 0.5 / 0.02 / 0.01) reads -6% red, +3% green against our RGB walk at ANY roughness, while a grey base matches to 0.02%. Judge layered code on grey
  bases and against Mitsuba (RGB) for coloured ones.
- Tier 1 wave-1 references (P2.32a): 4096 spp costs 2.5-9 min per render here, all 14 fit. pbrt `volpath` with a saturated absorber (tint 0.1/0.5/0.9
  at 1-2 m) writes negative red and 8-12% low blue (V62): AttenuationTest is not a pbrt reference for thick rows, use Mitsuba. A saturated gold
  (blue base 0.012) differs in blue by 12-25% between pbrt and Mitsuba (spectral uplift); the dielectric-over-diffuse class B rows read 3-4% lower in
  Mitsuba (roughplastic vs coateddiffuse). Agreement between the renderers on class C spheres (specular 0.25) is not evidence: both use the same F0 hack.
  pbrt writes negative channels, count them (`negChannels`).
- Region verdicts on a grid scene are contaminated by neighbours: spheres reflect and refract each other, so a class C (coverage) sphere skews the class A regions next to it (IORTestGrid: whole-image relMSE 1.6e-2, class A spheres off by up to 3%). Gate on a variant with the approximated materials dropped (`IORTestGrid-notex-A`: 2.7e-4, within the 3.1e-4 floor).
- Competitor glb (P2.31): `export-scenes.ts` now writes `openpbr` materials as core + `KHR_materials_*` (`bench/exporters/gltf-openpbr.ts`, the inverse of
  `gltfMaterialToOpenPbr`), no longer black placeholders; re-run it, a stale `.json` hash only covers the SceneDesc, not the exporter. tgpt and mutracer
  skip `openpbr` scenes unless `--force` (`force=1`): the coverage runs need it. `<scene>--no-<tag>` names (`tier1/ablations.ts`) resolve through `getScene`
  and `export-scenes.ts`, so ablation variants run through every adapter without being registered.
- Coverage matrix (P2.31) noise: tgpt and mutracer are deterministic (Sobol), so full and stripped renders share one noise realisation; unchanged regions
  cancel exactly in relMSE(full, stripped). The matrix therefore estimates each renderer's noise as relMSE(full N spp, own N/2 snapshot) (equals the
  variance of the N spp image for independent halves) and needs ablation >= 10x that. Small features in a big image are diluted (whole-image relMSE has
  no material mask): pick scenes where the feature covers much of the image. `bench/adapters/tier1-matrix.ts` imports no page code (tests import it).
- Coat over a metal (P2.23): `coatedconductor` divides the conductor's eta and k by the interface eta, so the base is evaluated INSIDE the coat.
  Layered albedo scaling must therefore take the metal Fresnel at the refracted angle (`mu_c`), not the outside one (the outside angle read +13..28%
  bright). The albedo path overestimates the walk by 7-11% on a rough coated metal; the walk matches pbrt within ~4% (R) / 1% (G, B).
- The conductor-base WGSL (`conductorBase`) is emitted only when the material table has a coated metal (`features.coatedMetal`, key present only
  when true so `ptMaterialFeatures` of other tables keeps its shape). `bench/size-snapshot.ts` now includes openpbr layered variants (plain, internal,
  stochastic, each with and without coated metals): run it before and after touching `layered*.ts` / `adapter.ts` and cmp.
- OpenPBR 1.1.2 layering (checked against the spec text): `f_coat + (1 - E_coat(w_o)) f_sub`; the plastic +33% over pbrt is the spec's behaviour (it adds
  `coat_darkening` to compensate). `specular_weight` is an IOR modulation there (F90 stays 1); we scale F at both ends (V74).
- A glTF-name `replace` on a Tier 1 sidecar (`dropMaterials` / `replace`) is how a metal-base variant of a Khronos scene is made
  (`ClearCoatTest-notex-metal`); `node bench/references/render.ts --scenes <n> --renderers pbrt --spp 4096` renders its pbrt reference in ~8 min on a loaded Mac
  (`--renderers mitsuba --coverage` for the Disney clearcoat stand-in).
- Textured Tier 1 (P2.24): a metallic-roughness texture decides metalness per texel, so the adapter must give `ptMaterialFeatures` a material with `0 < metalness < 1`
  (done in `pt-megakernel/index.ts`); with the factor 1 it compiled a pure-metal kernel and every dielectric texel rendered as plain Lambert (MetalRoughSpheres
  non-metal rows +10..40% bright, flat across roughness). Look at a roughness-by-column strip before trusting any textured scene.
- Native texture exports (`exporters/textures.ts`): pbrt reads a float imagemap from channel 0 (one grey PNG per data channel, `encoding linear`); `Texture "float"
  "scale"` multiplies two textures (roughness alpha = G*G; pbrt's own remap is sqrt). Mitsuba has NO texture arithmetic: alpha, conductor k and mask opacity are baked
  into raw PFM/PNG, `roughplastic` takes only a float `alpha` (blendbsdf chain over <= 8 roughness levels), and a `mask` BSDF needs `volpath` or `path` treats the
  holes as shadow occluders. pbrt's alpha is stochastic (a < 1): gain 1000 makes the transition narrower than an 8-bit step. Colour PNGs are written without alpha.
- Alpha BLEND / constant-opacity MASK (S12): `alphaBlend` implies `alphaMask` and neither needs textures; closed-form check regions on `alpha-shadow` must stay well inside the shadow (a +-4 row region reached the next card row and read +12% on blend 0.7: 'bias' that was the check's own box); `node bench/adapters/alpha-check.ts` projects the card centres. BLEND random numbers are hashes (`ptBlendRand` / `ptBlendRay`), not sampler pairs: a new sampler dimension would move every kernel.
- Alpha MASK in our kernel (`alphaMask`, set by the adapter from the scene copy): shadow rays become closest-hit loops, so the `bvhTraceAny` walk is pruned and the
  masked kernel is about 1.7 KB SMALLER than the plain textured one (42.4 vs 44.0 KB). No Tier 1 model that is in waves 1-2 uses MASK: `tex-mask` is the test.
- The web glb export now carries TEXCOORD_0; glTF image textures travel as decoded RGBA8 `<scene>.tex<N>.rgba` next to it (`export-scenes.ts`), never through a browser decoder.

- Anisotropy (P2.26): glTF `TANGENT` is dp/du of the uvs (AnisotropyStrengthTest: per smooth vertex max 1.9 deg, per flat triangle 3.7 deg at the centroid, 5.6 deg at its corners), and pbrt and Mitsuba derive their GGX axis from the
  mesh uvs and take no tangent input (pbrt `plymesh` none, `trianglemesh` `S` only). So an anisotropic scene mesh must carry TEXCOORD_0 or each renderer falls back to its own default uv frame and they disagree silently:
  the loader emits uvs for anisotropic materials when `tangents` is on (`gltf-desc.ts` sets both), the exporters add an `approximations` note when a mesh has none. Ours reads the web glb's `TANGENT` (default) or per-triangle dp/du
  (`pt_tangent=uv`, `uvTangents`); on a faceted sphere the `uv` one matches the references per pixel, the smooth one only on means (README).
- WGSL `#if` blocks left blank lines in the output (the preprocessor keeps line numbers), so adding one to `rtSurfaceWgsl` changed every kernel's minified bytes by +46. Gate new decode code with a JS template condition
  (`${o.tangents ? `...\n` : ''}`), then `node bench/size-snapshot.ts` before/after and `cmp`.
- `anisotropyRotation` in the material record is unorm16 TURNS in [0, 1) (`rotationTurns(radians)` in `to-scene-copy.ts`); the field used to take raw radians and clamp at 1. The exporters ignore the rotation.
- macOS `sed -i` needs an empty suffix argument (`sed -i '' ...`); `sed -i 's/..//' file` treats the script as the suffix and the file as a command.
- A second `node bench/references/render.ts` started while another agent's native render runs doubles the load: check `ps -eo command | grep -E "[p]brt|[m]itsuba_render"` first: wait with an `until ! pgrep -f '[b]ench/references/render.ts'` loop first.
- OpenPBR spec text: `curl -sL https://raw.githubusercontent.com/AcademySoftwareFoundation/OpenPBR/main/index.html` (v1.1.2, Markdeep source, grep for
  `Fuzz` / `Thin-film`); the Zeltner LTC tables and code are `tizian/ltc-sheen` (Apache-2.0), the Belcour-Barla RGB film is Khronos
  `glTF-Sample-Renderer/source/Renderer/shaders/iridescence.glsl` (Apache-2.0); CIE 1931 CMFs come from `http://www.cvrl.org/database/data/cmfs/ciexyz31_1.csv`
  (the `cvrl.cvrl.org` and `cvrl.ioo.ucl.ac.uk` hosts fail), D65 stops at 780 nm in the colour-science table (a loop to 830 gives NaN).
- Fuzz and thin film are gated like the other lobes (`features.fuzz`, `features.thinFilm`): the kernel text without them must stay byte-identical, so
  conditional template text may not leave parentheses behind (`(a)` vs `a` is a different byte count) and WGSL refuses `a && b || c` without
  parentheses, so the fuzz variant writes `(a && b) || c` only when on. Check with `node bench/size-snapshot.ts <dir>` before and after and `cmp` every file.
- Diffuse transmission (P2.29, `features.diffTrans`, OpenPBR `subsurface_weight` > 0 on an opaque dielectric): weight (f32) and colour (unorm16) share the thin film's record words 29-31 behind flag `MATERIAL_FLAG.subsurface`; a kernel reads them with
  `ptMaterialDiffTrans(hit.material)` into the private `ptDt` BEFORE `ptBsdfFromMaterial`, and the WGSL adapter builds `PT_BSDF_DIFFTRANS` (reflectance `base (1 - w)`, `eta` = transmittance `colour w`) from it. Any new site that calls the OpenPBR adapter (a
  G-buffer pass, a new scheduler kernel) must set `ptDt` first or a sheet silently renders as plain Lambert; a material with both a film and a subsurface weight throws in `packMaterial`. It drops the dielectric specular lobe (pbrt `diffusetransmission` has none, V495),
  so judge it on `specularWeight` 0 scenes (`difftrans-*`, `bench/scenes/ab/diffuse-transmission.ts`); Mitsuba 3 has no `difftrans` plugin (V496), pbrt is the only reference.
- A kernel with `features.fuzz` binds the LTC table at `@group(2) @binding(2)` (`PtMegakernel` creates it); a page that builds its own pipeline layout
  must add that binding. Thin film needs `layering: 'albedo'` (`ptLayeredWgsl` throws on stochastic; the adapter falls back and notes it) and reads the
  record words 29-31 through `ptMaterialFilm`, not through `RtMaterial` (adding fields to the WGSL struct changes every kernel).
- `node bench/runner/run.ts --page lobe-oracle [--args fuzz=0|film=0 spp=256]`: sphere under a uniform unit sky, one scattering vertex, pixel = the BSDF's
  directional albedo at the view angle, compared per mu_o bin with a brute-force CPU integral of the TS twin (fuzz) or the exact spectral Airy sum
  `bench/metrics/thinfilm-airy.ts` (film; D65, linear Rec.709, constant spectrum c gives (c, c, c)). Film errors are small near normal and grow toward
  grazing (unpolarised Fresnel inside the Airy sum, a metal's phase from k ignored): gate the mean and mu_o > 0.55, report the worst.
- Khronos' `evalIridescence` clamps `R12 R23` to at least 1e-5, which leaves a 0.006 bias for a vanishing film, uses Schlick at the interfaces (0.008 error
  at cos 0.7 against the exact spectral sum) and adds the harmonics through the Rec.709 image of XYZ without a white balance; ours fixes the first two and balances.
- `IridescenceDielectricSpheres` is a 7 x 7 x 7 grid, material index = 49 ix + 7 iy + iz with x = base ior, y = film thickness (0.1-0.7 um), z = film ior (both
  ship only as `.gltf` + `.bin`, pass `'gltf'` to `make`); one z slice (`i % 7 === 2`) is 49 spheres, 88k triangles.
- A fresh pathtracer worktree has no package links: `pnpm install --offline` needs `.claude/worktrees/bvh` -> `~/Developer/bvh`
  (only with the sibling override above; bvh is on npm since D33), as reflections' worktrees have. Reflections links
  `link:../pathtracer/packages/raytracer` (TS source; a reflections worktree needs `.claude/worktrees/pathtracer` too).
- `reflections-ab` (P1.5) loads reflections' trace seam by path: `REFLECTIONS_REPO=<checkout> node bench/runner/run.ts --page
  reflections-ab --args reflections=<checkout>`. The checkout needs the deleted @pmndrs/bvh wrapper for A: use reflections commit
  36e206a (worktree `p1.5-ab-baseline`).
- Our module pasted into someone else's shader: build its caps with no optional features (`buildCaps({ features: new Set(), limits })`)
  or the `enable` lines land mid-file and the shader fails. Reflections' own WGSL also uses `rt`/`RT_` names (`RT_SOURCE`,
  `rtLobeVisibility`); no collision today, check its names when adding ours.
- WGSL refuses `a * b ^ c` (mixing `*` and `^` needs parentheses); it only fails on the GPU.
- Reflections' timing pages show 2-20x bursts on every variant at once on this Mac: compare per-variant floors or medians over
  5+ interleaved rounds, never one run.
- Shader-compile timing (`--page kernel-compile`): a unique comment in the WGSL does NOT defeat the cache. Tint drops it, the generated MSL/HLSL(DXIL) is identical and a backend or driver cache answers (Mac: repeat 1 = 130-475 ms, repeats 2-3 = 9-12 ms). The page puts a unique f32 literal in a live line of `ptMain` (`1 + n/2^23` in the accumulate); if `ptMain`'s accumulate line changes, update `LIVE` in the page (it throws). Check cold/warm and the per-repeat list.
- Tier 1 gate floor (P2.32): relMSE is not symmetric (the reference is the denominator). The floor for reference X is relMSE(other, X): AttenuationTest is 2.4e-2 with pbrt as reference
  and 5.0e-3 with Mitsuba. `compareImages(test, ref)`; use the floor of the reference you judge against. Slope of 1/spp from `relMSE(snapshot s, own final)` reads k 1.1-1.3 (shared samples), not 1.
- D24 default (`layering: 'albedo'`, base `'internal'`, `ptAlbedoBaseInternal`) is the library default only; the `pt-megakernel` adapter still defaults to `stochastic` (reference mode, the gate class B numbers).
  The internal base is +11-15% bright on a white rough base (AttenuationTest backdrop, SheenTestGrid), +2-3% on MetalRoughSpheres: do not take albedo/internal numbers as a Tier 1 result.
- ReSTIR random streams (P4.2b bias hunt): every random number a pixel draws in one frame needs its OWN `ptRsRand2` key (`PT_RESTIR_KEY`, restir-wgsl.ts). The temporal and spatial merges shared the key base 40 (and the temporal sub-pixel shift, key 7,
  collided with candidate 3's u), so the spatial "replace the kept sample" decision was correlated with the temporal one: the kept sample was no longer chosen with probability proportional to its weight. That is invisible when the domains' weights are alike
  (legacy scenes: +1e-3 over NEE, now within the seed spread) and reads -15% on a face when they differ a lot (a stochastic material pick that changes every frame: `restir-pbr-lamps` box, whole image -0.36%). The OpenPBR adapter, `ptEval` and the G-buffer pick were
  innocent (the pick written and the pick shaded agree: same `sampleIndex` / `P.dims.z`). A new random draw in the passes gets a new key constant, never a literal.
- Measuring ReSTIR bias (`restir-check check=biasscan seeds=24+`): ONE accumulated static-camera run has a relBias noise of ~1e-3 on a 256^2 film (reuse correlates the frames), so the old single-seed "-0.13% Lambert" was noise; only the mean over 24-32 seeds with its standard
  error says anything (SE ~2-3e-4 at 256-512 frames), and the NEE reference's own offset (~1e-4..4e-4) is the zero line. A fixed material (or one fixed per pixel) hides a stochastic-pick bug: bisect with one stochastic material on an otherwise Lambert scene
  (`restir-pbr-lamps-mixonly`), and read the per-block map (`notes.biasscan__*__blocks`, seed-averaged blocks off by > 0.4%) to see WHERE (the -15% blocks sat on the box top).
- `restir-check biasscan` seeds (P4.2x, #21): the scan hashes its seeds now (`1000 + s` / `2000 + s` consecutive gave images with one shared noise realisation: se ~5x too small, a "stable" -0.06..-0.23% offset at 128^2 that shrank with film size, and NEE itself read +-0.02% at se 0.003%). Quote the paired `_vs_nee_mean` +- `_se`, not the raw relBias (NEE's offset against the finite reference is common to every mode); `seeds_raw=1` reproduces the old scan.
- Wavefront (P3.1, `packages/pathtracer/src/wavefront/`): Chrome on Apple GPUs allows 10 storage buffers per stage whatever the device requests (the
  caps ask for 16), and a declared binding counts even if the kernel never reads it. Walk 3 + scene 2 + the 7 wavefront buffers did not fit one
  pipeline layout, so each kernel has its own layout with only the buffers it declares (empty group where it has no walk or scene), and the shade
  module drops the walk's `@group(0)` lines (`stripWalkBindings`). The error text comes from a validation error scope around layout creation.
  Switching pipelines in one pass invalidates groups with a different layout: set all of them again before each dispatch.
- Wavefront state is `array<vec4u>` with floats as bit patterns: a small u32 (instance, triangle index) read back through an f32 array is a denormal
  and a load may flush it. The indirect args buffer lives in its own group 3, bound only for the args kernel, so no dispatch uses it as storage and
  as INDIRECT at once. The counter protocol (ping-pong of the extension queue and of the shadow counter, zeroing in the args kernel) is simulated in
  `layout.test.ts`: change both together. `maxDepth` 1000 (furnace-dielectric) is 4000 dispatches per sample: 95 s per 1024 spp, not a speed test.
- Wavefront vs megakernel agreement is per pixel (max relative difference <= 7e-5, mostly 1e-6): `node bench/adapters/pt-wavefront-agreement.ts --a <mk report> --b <wf report>`.
  A difference above that is a bug in the wavefront port, not noise: both use the same sampler dimensions per pixel and vertex. The `pt-megakernel`
  adapter config now carries `scheduler`, so its config hash differs from rows written before 2026-11-15.
- Scene copy packing (P3.11, `sceneCopy.packing` = `uploadSceneCopy({ packing })` + `scenePacking` on `PtMegakernel` / `PtWavefront` / `RtModuleOptions.scene.packing`): `packed` binds
  the table and the data as ONE `rtScene: array<vec4u>` = [header vec4 | table | data], one storage buffer less in every kernel (hooks get one more: megakernel 5, wavefront shade 3; Apple's 10-buffer wavefront shade
  kernel goes 8 -> 7, intersect with MASK 9 -> 8). Generators still WRITE `rtSceneTable[..]` / `rtSceneData[..]`; `rtPackSceneAccess(source)` rewrites a finished source to `rtScene[i + 1u]` / `rtSceneWord(i)`, so
  `split` text is byte-identical to before packing (check: `node bench/size-snapshot.ts <dir> split` before / after, `diff -r`; `... packed` is the other set). Any WGSL you append to a packed kernel must go through
  `rtPackSceneAccess` too (a stray `rtSceneTable` is an undeclared identifier; builders do it for their own text, a bench page's extra kernel does not). Textures / samplers move down one binding when packed
  (`rtSceneCopyLayoutEntries(first, textures, packing)`, `rtSceneBufferBindings`); a kernel, its layout and the uploaded buffers must agree on the packing (`setScene` throws). The packed buffer is
  header + table + data (16 B aligned, data zero-padded to a whole vec4), so the 128 MiB-class binding cap applies to the SUM (`uploadSceneCopy` throws a RangeError that names both sizes and suggests `split`);
  Sponza is 21.0 MiB (84 B per unwelded triangle with normals + positions), so the cap is ~1.5M such triangles, and the table is small unless there are many lights (96 B each) or instances (128 B each). Packed images
  equal split per pixel on 6 of 8 scenes and differ by <= 3.2e-7 relative (1-3 ulp, relMSE 3e-17) on IORTestGrid (both schedulers) and env-sphere (wavefront): not addressing (every accessor is bit-exact
  in `--page scene-copy packing=both`), a different compiled kernel contracts some float ops differently. `DEFAULT_SCENE_PACKING` is still `split`; `writeSceneCopy(device, buffers, copy)` rewrites a rebuilt copy
  in place for either packing (the packed one rewrites the whole buffer: the data region moves when the table length changes).
- Host-kernel buffer budget (issue #36): `rtModuleStorageBuffers(options)` (or `GpuScene.storageBuffers`, `rtSceneStorageBuffers({ format, scenePacking, walkPacking })` before any kernel exists) is the number to add to a pasted module's own bindings; pass `walkPacking: 'packed'` to `rtModuleWgsl` AND `rtWalkEntries` AND bind `rtWalkBindGroupEntries(scene)`, or the layout and the kernel disagree (`PtMegakernel` / `PtWavefront` / the batch tracers ignore it). bvh's trace buffers are STORAGE | COPY_DST only (no COPY_SRC), so `rtPackWalk` copies with a compute pass; a `walk.update(encoder)` is needed after every `SceneTrees` update.
- Chunked scene copy data (P1.4e, V515-V518; `packing: 'packed:3x25'` / `'split:3x25'`, `chooseSceneCopyPacking`, bench `pt_scene_chunk=<log2>`): the packing STRING carries K and N, so a kernel, `uploadSceneCopy` and `setScene` agree through the one value; a copy rebuilt with a different data length may need another K (= another kernel): `writeSceneCopy` returns false. Data word `i` is in chunk `i >> N`; appended WGSL goes through `rtApplyScenePacking(source, packing)` (not `rtPackSceneAccess` alone: `split:KxN` keeps `rtSceneTable` and only rewrites `rtSceneData[..]`). Every chunk is a storage binding: on Apple (10 per stage) Sponza's 21 MiB needs chunks of 2^21 words (K = 3: megakernel and wavefront fit; 2^20 gave "11 > 10"), and Cornell (324 data words) shows the straddle at 2^7. Forced small chunks on small scenes are the test (`--page scene-copy chunk=7`, 0 mismatches; renders per-pixel bit-identical); no real > 128 MiB scene was built.
- Host-kernel buffer budget (issue #36): `rtModuleStorageBuffers(options)` (or `GpuScene.storageBuffers`, `rtSceneStorageBuffers({ format, scenePacking, walkPacking })` before any kernel exists) is the number to add to a pasted module's own bindings; pass `walkPacking: 'packed'` to `rtModuleWgsl` AND `rtWalkEntries` AND bind `rtWalkBindGroupEntries(scene)`, or the layout and the kernel disagree (`PtMegakernel` / `PtWavefront` / the batch tracers ignore it). bvh's trace buffers are STORAGE | COPY_DST only (no COPY_SRC), so `rtPackWalk` copies with a compute pass; a `walk.update(encoder)` is needed after every `SceneTrees` update. `walkPacking: 'shared'` (option 2, `rtPackShared`, V595) puts the scene copy in the same buffer: the module needs the `scene` option, `scene.packing` is `'shared'` (what `GpuScene.packing` says; the scene copy then has no buffer bindings, its texture bindings start at the scene slot's `firstBinding`, `rtSceneCopyLayoutEntries(first, textures, 'shared')`), your own `rtSceneTable` / `rtSceneData` text goes through `rtPackSceneAccess(source, 'shared')`, and `PtMegakernel` / `PtWavefront` throw for such a scene. Check page: `--page shared-buffer-check`.
- Optional integrator outputs (R10 hooks, R4 counters, AOVs; `integrator/outputs-wgsl.ts`): their template text must emit nothing (no blank line, no `\n`) when off. Two traps hit while adding them: a gated block ending in a
  newline placed before the original newline adds a blank line (the megakernel stayed identical but the wavefront shade kernel grew by one `\n`), so put the leading `\n` inside the gate for end-of-line additions
  (`x;${on ? `\n    y;` : ''}`). `node bench/size-snapshot.ts` now writes the `wf-*` wavefront kernels too (`bench/kernel-variants.ts` `wavefrontKernelVariants`): `diff -r` two snapshot directories, ignore `Only in`.
- Firefly / non-finite policy (P2.16, `integrator.nonFinite` / `sampleClamp`, `ptTame` in `outputs-wgsl.ts`, docs/internal/design/firefly-policy.md): every radiance add goes through `ptTame(value, depth, pixel)`; a NEW add site
  in either scheduler must be wrapped too (`addRadiance` / `addPure` / `shadowQueue` do it) or it silently escapes the policy. To inject a NaN in a check (`--page policy-check`) the bit pattern must be a RUNTIME value
  (`bitcast<f32>(select(0x7fc00000u, 0u, v.depth > 1000u))`): a constant `bitcast<f32>(0x7fc00000u)` fails to compile ("value nan cannot be represented as 'f32'"). `'all'` clamps visible emitters (Cornell lamp: -17% at limit 10): use `'indirect'`.
  The counters pack both policy counts into word 11 (low 16 / high 16 bits), so it takes one word; R4's alpha-step words (camera 12, bounce 13, shadow 14) and triangle tests (15) follow it, `PT_COUNTER_WORDS` = 16 (a test that builds a raw counter array strides by `PT_COUNTER_WORDS`, never a literal).
- AOVs live in the TAIL of the accumulation buffer (`width * height` radiance vec4s, then 2 vec4 per pixel), not in their own binding: the wavefront shade kernel is at 8 of the 10 storage buffers per stage on Apple
  (scene 2 + 6 io), so hooks can add 2 buffers there (1 with counters), 4 in the megakernel (`--page pt-outputs-check --args check=budget`); with the scene copy packed (P3.11) 3 (2) and 5 (4): the page prints both, `_packed` keys. `readImage` copies only the first `width * height * 16` bytes.
- The Cornell red wall's four corners are not coplanar and its mesh has smooth vertex normals: test its AOV normal against the wall within ~0.02, never exactly. Minified kernel text has no spaces around `,` `)` `(` (`@group(2)@binding(3)var<storage,read_write> x`): regex tests need `\s*`.
- OIDN on our frames (`bench/adapters/shared/oidn.ts`): the Denoiser wants view-space normals ([-1,1], miss = 0), albedo [0,1], rgba32float color with `hdr: true` and `device` = our device (texture uploads need the same device; the
  weights come from `/@fs/<Denoiser>/packages/denoiser/tzas`, served because `server.ts` adds the linked checkout to `fs.allow` and defines `__BENCH_DENOISER_TZAS__`). A `link:` dev dependency needs `pnpm install --offline`.
  Buffer usage bits are not texture usage bits (`MAP_READ` is 1 on a buffer, `COPY_SRC` is 1 on a texture): a wrong constant fails device-side with a validation error, not at the call.
- A counted or AOV render's wall time is not a timing result: `pt_counters=1` rows are invalid for timing (`stats.instrumented`); `pt_aovs` / `pt_denoise` readbacks run after the timed region but the AOV writes are in the kernel.
- Wavefront refill (P3.2): the primary rays of a refilled sample must be restarted in PIXEL order. `inline` refill appends a restarted path in atomic order (random), which broke
  primary-ray coherence (+25% on Sponza); `batch` scans the slots in pixel order (the camera kernel over the film) and is as fast as slice 1 there. Any refill or sort that scrambles
  the queue order shows up first on a big-film scene with short paths, not on Cornell. Per-path SoA sections are indexed by `n` = SLOTS (K x pixels), the pixel is `path % (width*height)`.
- Depth word of the wavefront state: bit 31 specular, bit 30 AOV `aovDone` (R4), bit 29 live (refill), depth 29 bits. Zero word = dormant slot (a `clearBuffer` of the state resets a film).
- A refill `encode` does not finish its paths: call `await pt.finish()` before `readImage` (it is part of the timed region; the adapter does it). `reset()` zeroes state + counters in refill mode.
- Only the PARITY of the iteration is read by the wavefront kernels (`iter & 1`), so refill needs 4 uniform records per encode and has no params-ring limit; the start records are `iter` 2 | parity.
- `git worktree` agents: a fresh worktree has no `node_modules`/`bench/assets/{generated,downloads}`: `pnpm install --offline`, copy the two asset dirs from the main checkout; `link:` paths like
  `../../Denoiser/...` resolve relative to the worktree (deeper), so re-point `bench/node_modules/denoiser` (and others) to the absolute path or typecheck says "Cannot find module".
- `git checkout --merge <file>` during a rebase labels the sides `ours`/`theirs` (the normal markers say `HEAD`/the commit): a regex written for one silently matches nothing.
- A small WebGPU `mapAsync` of 20 B per chunk, issued while the next chunk is already submitted, costs nothing measurable (finish() of furnace-dielectric: 3 ms for 96 empty iterations); the cost to
  avoid is the dispatch overhead of empty iterations (~22 us each, 4 per iteration), not the readback.
- Alpha MASK on the wavefront (P3.7): the cutout loop lives in the INTERSECT kernel (it binds the scene copy then: walk 3 + scene 2 + 4 buffers = 9 of the 10 Apple storage buffers; one more wavefront buffer in intersect or shadow would not fit), shade only sees solid hits (`hit.w` = 1 marks a path over the skip limit). Intersect writes the path state back (origin, cone width, medium `beta`) after a skip, so shade's `st.origin` is the post-skip origin and `hit.t` is relative to it. `integrator.counters` with MASK now binds the counters (8) in intersect and shadow too (R4, V590): 10 of 10 with a split scene copy, so a NEW binding there needs `packed`. Counters words: 15 per pixel, alpha steps 11-13; BVH node visits are `integrator.countWalk` (bvh's own counted walk, V592: a second walk per ray, never a timing). Do not ask bvh for a counter hook, and do not run vitest or edit Vite-served sources while a matrix cell waits on the GPU lock. `alphaPolicy` is ignored without `alphaMask`; `exact` and every non-MASK kernel stay byte-identical (check with `node bench/size-snapshot.ts`, the policy variants `tex-mask-opaque*` differ on purpose). The exact masked megakernel is SMALLER than `opaqueShadow` (42.4 vs 44.3 KB): the masked shadow loop replaces the any-hit walk, which `opaqueShadow` brings back. `ptVisibleMasked` text lives in `PT_VISIBLE_MASKED_WGSL` (integrator-wgsl.ts), shared by both schedulers.
- Alpha policy A/B (R2): the policies are biased (-3..-17% on card scenes) and `opaqueIndirect` is no faster; the wavefront ratios are paired against the same scheduler's exact policy (`alpha-policy-ab.ts` reads the last `repeat` interleaved CSV rows of each cell: the CSV is append-only, other runs of the same cell would mix in otherwise). Renderer ids `pt-mk-*` / `pt-wf-*` are policy presets; `pt-wf-secondary` etc. are the wavefront (plain) with the policy.
- V-buffer primaries (P3.6, `integrator.primary: 'vbuffer'`, `integrator/vbuffer.ts`): `rgba32uint` texel = (instance + 1, triangle, material, unorm16 b1 | b2 << 16); a cleared target (0) is a miss. The ENGINE writes the
  material: bvh keeps per-triangle materials inside its tree and the scene copy does not store them, so (instance, triangle) alone cannot name the material. The engine owns the sub-pixel jitter and passes the same numbers with
  `setVbufferJitter(x, y)` (pixels, [-0.5, 0.5], 0 = centre; the params record carries `0.5 + offset` in the otherwise unused `origin.w` / `right.w` lanes, so `PtParams` and every default kernel stay byte-identical). The kernel still
  needs the jitter: a miss pixel's view ray (sky) and `wo` come from the jittered camera ray, hits do not use it. A raster jitter that disagrees with the one passed is a sub-pixel shift, not an error: test it with the
  edge classification of `--page vbuffer-check`. `encode(encoder, 1)` per frame (one V-buffer = one jitter; wavefront `refill`/`layers` throw); needs `layout.positions`; texture binding is group 2 binding 9, sample type `uint`
  (not filterable). The raster side: clip.x -= 2 jx z / W, clip.y += 2 jy z / H (y down), `@interpolate(flat)` u32 ids, bary as a perspective-interpolated vec2; no primitive_index needed (draw non-indexed, corner id per vertex).
- A same-seed V-buffer vs traced comparison is NOT independent: the dimension map hashes the pair index, so every bounce / light / RR number of a pixel is identical in both and only the camera jitter differs (relMSE far BELOW
  the noise floor: cornell 0.07x). The distribution test is vbuffer(seed 2) vs traced(seed 0) against traced(seed 1) vs traced(seed 0): ratio 1.00.
- A V-buffer hit on an alpha MASK cutout texel needs no alpha-tested raster: the kernel's own cutout step passes through and continues by TRACING (`primary` goes false after the first iteration), so images are exact; an engine
  that alpha-tests only saves those re-traces.
- The runner's `loaded` gate is load1 > core count, so a 4-6 load (post-reboot Spotlight + fileproviderd at ~100% CPU each) is NOT marked: rows read `valid=1`
  with `best effort (background apps: ...)`. After a reboot wait until `mds_stores`/`fileproviderd` settle (can take > 30 min) before a quiet pass; quote the
  per-round load1 next to any number. `alpha-policy-ab.ts` reads the last N CSV rows of a cell, so later runs of the same cell corrupt its timing columns; use
  `bench/adapters/paired-ratios.ts --report <name>` (per-round `run.json`) for paired ratios.
- Albedo correction (P2.32b, `albedoCorrection: 'none' | 'lut' | 'texture'`, `layered-correction.ts`): the internal base is multiplied by a fitted `c(r, mu_o, base Ri)`; refit with
  `node bench/layered-correction-fit.ts gen --ior X --out f.json` (3 iors, ~4 min each, 3 in parallel) then `fit f1.json f2.json f3.json` (writes `layered-correction-data.ts`). Two traps in the fit:
  below r ~0.03 the lobe is smooth (`ptIsSmooth`), the sampler returns a delta and a quadrature of the "specular" part is meaningless (the table rows 0-1 are the identity); the cosine-sampled
  `evalAlbedo` of a narrow lobe is far too noisy below r 0.33 (use the sampler there). `texture` declares `@group(2) @binding(10)` inside the layered WGSL, so a page that builds its own
  pipeline layout for a kernel with that option must add `ptLayerCorrLayoutEntry()`; `PtMegakernel` / `PtWavefront` (shade kernel) do it. With `none` every kernel stays byte-identical
  (`node bench/size-snapshot.ts`, cmp all incl. `wf-*`). The megakernel with all features + `lut` is 51.0 KB (texture 50.0 KB; plain `albedoInternal` 49.2 KB): over the ~50 KB DXC class.
  Render-level numbers sit between the walk's sampler albedo and its pbrt-exit-MIS `f` (they differ by up to 13% at r 1, V58): fit and judge against both, and against the references.

- Ray-class material LOD (R1, `integrator.materialLod: 'secondary'`, `materialLodDepth` N, page args `pt_lod`, `pt_lod_depth`, renderer ids `pt-mk-lod` / `pt-wf-lod`): `ptBsdfReduced` (`bsdf/adapter.ts`, TS twin + WGSL, tests `bsdf/lod.test.ts`) picks ONE lobe
  per vertex at random (the expectation is the full material's albedo), so its images are noisier (relMSE vs the full 4096 spp image 1.07-3.4x that of the full material's own 1024 spp image on Tier 1) but not biased on average. 'full' is byte-identical (`node bench/size-snapshot.ts`).
  The wavefront builds `shadeSecondary` (a second shade kernel from `ptSecondaryIntegratorOptions`) and the plain scheduler switches kernel by depth iteration; refill modes throw. `PtWavefront.kernelBytes.shadeSecondary` / `node bench/lod-sizes.ts` give the bytes.
  `node bench/runner/run.ts --page lod-check --args spp=512` is the furnace check (depth 0 = every vertex reduced); `node bench/adapters/lod-agreement.ts --full <report> --lod <report>` the scene A/B.
- A reduced adapter must not use `smooth`, `target` ... as WGSL identifiers (reserved): the unit test `wavefront/lod-wgsl.test.ts` checks the declared names of the secondary kernel. A feature-stripped kernel that still has to recognise the full table's materials gets them through
  `PtMaterialOptions.reducedFrom` (the full `features`), while its own `features` decide which code is compiled.
- A stochastic lobe pick that mixes a rough-GGX lobe with a Fresnel-1 conductor must use the lobe's OWN albedo (the layered LUT at f0 = 1, `A + B`), not 1: the smooth Fresnel `F(mu)` as the pick probability read 25-70% too bright
  at rough 0.3-0.6 and grazing angles. A coat over a metal needs the conductor refitted AT the view angle (`ptRedFitK`, bisection): a conductor with the stack's NORMAL reflectance rises too fast toward grazing (+13% on a low-reflectance channel).
- Dropping the fuzz of a reduced vertex reads 10-20% dark on a sheen material; the fuzz albedo has to come back as a Lambert lobe plus a base weight of `1 - w E_f` (a 9 x 9 copy of the LTC table's R is enough; `bsdf/reduced-fuzz.ts`).
- ReSTIR DI (P4, `packages/pathtracer/src/restir/`, docs/internal/design/restir-di.md): a reservoir sample is `(light index, u quantised to unorm16)`, re-evaluated at any pixel through `rtSampleLightLi`; target and source density are both per unit of `u`
  (no area-measure Jacobian). The passes are ONE module with four entry points (`ptRestirGbuf/Init/Temporal/Spatial`, groups 0/1 shared with the megakernel, group 2 = params ring + G-buffer + reservoirs); the shade side is the megakernel
  (`integrator.restir`, binding 11, final region base in `ptParams.limits.w`). One `encode` pass = one frame; `readImage` is the mean of frames. Not on `PtWavefront` (throws).
- Judging ReSTIR by the accumulated mean of a static camera hides the point of it: temporal reuse correlates the frames, so 1024 accumulated frames are worth far fewer independent samples. Look at the PER-FRAME image (`restir-check noise`: frame t =
  t x mean_t - (t-1) x mean_(t-1)) and the moving-camera rows; the accumulated rows are for bias (unbiased mode must read 0 within the seed spread).
- NEE's Owen-Sobol numbers are stratified over frames, ReSTIR's candidates are PCG: against NEE with Sobol, `ris1` (M = 1, no reuse) reads up to 9x the relMSE on small-light scenes although it is the same estimator. Compare against `sampler: 'pcg'` NEE (`nee_pcg_*` rows) and
  remember M = 1 has no MIS weight (V134), so it is also worse than NEE + MIS on big lights (quad-light 1.97x, Cornell 1.06x).
- ReSTIR biased mode darkens: no support test on reused samples; with `initialVisibility` also zeroing occluded samples. Quote `restir-check converge` relBias next to any biased image; `unbiased` + `initialVisibility: false` is the reference-grade setting.
- A "bias" of ReSTIR DI against plain NEE can be NEE's own strategy mismatch (P5.4b, V605): under `textureLod: 'cone'` + alpha MASK, NEE + MIS blends light sampling (shadow ray, cutouts at level 0) with BSDF sampling (cutouts with the ray cone), while ReSTIR is light sampling alone. Split it before touching the passes: `restir-check check=bisect noenv=1` (sun only) / `nosun=1`, `maxdepth=1`, `variants=nee,ris1,bsdf` (light-only and BSDF-only NEE); if the strategies disagree with each other, the reference is the problem. `cutoutLod: 'primary'` (ReSTIR default) makes them agree.
- `bench/runner/run.ts` kills a page after 60 s: a long check (`restir-check` with 4096-frame references takes minutes) needs `--timeout <ms>`.
- A kernel with `integrator.restir` needs `nee`, no textures, legacy materials, no alpha mask, no V-buffer, no hooks (`ptRestirUnsupported` says which); restir's own bytes: 39.6 KB passes module, 41.4 KB shade kernel (limit 50 KB), `node bench/size-snapshot.ts` writes `restir-*`.
- ReSTIR unify (P4.2b/c/e): the passes' G-buffer is one `array<u32>` of `PT_RS_WORDS` per pixel (20 B: position f32 x 3, octahedral normal, material; +uv/footprint with textures, +mix pick with a stochastic material; the view depth is derived from the position and THAT frame's camera, so
  the previous G-buffer is read with the previous camera). A miss is `material == PT_RESTIR_GBUF_MISS` (0xfffffffe). The target must run the shade's own decode (`ptRsBsdf`) and `ptEval` for layered materials; anything stochastic in `f` (stochastic layering, fuzz) cannot be a target (`ptRestirUnsupported`).
  The previous camera lives in `PtMegakernel` (`setPrevCamera` / `nextFrame`, else the last encoded camera, `reset` forgets it): never keep another copy. The passes need the same textures the shade binds (blue noise 12, V-buffer 9, layer correction 10: `setInputs`, keyed on view identity, so cache the views).
  `restir.sharedHit`: with `sampler: 'bluenoise'` (Owen shift) the shade's own jittered ray did NOT reproduce the G-buffer pass's hit (15% of Cornell read black, kronecker shift and the other samplers were fine; root cause not found), so the shade continues along the ray through the shared hit point: never assume two kernels' sampler rays agree, test shared-vs-traced images with `restir-check shareddiff` (same seed: a few hundred edge pixels differ, not thousands). It needs `layout.positions` and binding 15 in the shade io group (3 in the passes). `ptRestirUnsupported` runs in `PtMegakernel.create`. Check pages: `adapter.createKernel({ integrator })` builds a kernel with the adapter's own materials / textures / env and the override merged; use `layering: 'albedo'` for any ReSTIR check on OpenPBR
  (the adapter default is the stochastic walk). OPEN: OpenPBR scenes read -0.1..-0.8% dark in `unbiased` mode with reuse (legacy scenes < 4e-4), TASKS P4.2b.
- ReSTIR + layered / OpenPBR kernels exceed the 50 KB class (`restir-shade-pbr` 50.2 KB, textured + mask 51.8 KB, with frame planes and blue noise 57 KB, see `node bench/size-snapshot.ts`); the passes module stays under (49.4 KB textured + OpenPBR + mask).
- Real-time mode (P4.1, `docs/internal/design/realtime.md`): `integrator.frame` and `sampler: 'bluenoise'` are MEGAKERNEL only (the wavefront throws `ptwfUnsupported`; `mode: 'realtime'` on the wavefront
  silently drops them). A frame is ONE `encode(encoder, 1)`: `setCamera` for frame 0, then `nextFrame(camera)` (the old camera becomes the previous one, which motion reprojects through);
  the sampler's sample index is the FRAME index (`setFrameIndex`; `reset` zeroes it). The kernel needs bindings 12 (blue-noise texture, `rg32float` `unfilterable-float`), 13 (previous camera, dynamic
  offset in step with binding 0) and 14 (planes) in group 2 (11 is ReSTIR's); a page that builds its own layout must add them. `readImage` does NOT divide by the sample count in frame mode.
- Blue noise in the sampler: a per-frame shift shared by all pixels keeps the spatial structure; ONE shift step for every pair (a plain golden-ratio frame offset) puts pairs on a diagonal and the time
  average converges to the wrong integral, so each pair has its own irrational step. A same-seed comparison of two samplers is not independent: compare each against a reference at a different seed.
- `PtFrame` planes: the diffuse / specular split is by the PRIMARY vertex's BSDF kind (V122), the stored demodulation factors are floored at `PT_DEMOD_EPS` (V126); `diffuse * albedo + specular * specularFactor` is the
  radiance exactly (1e-7). Motion is camera-only (V124), jitter-free by construction: closed-form check = project the hit (rebuilt from viewZ and the sampler's exact jitter, `ptSampleBlueNoise` twin) through both cameras.
- Blue-noise shift default is `owen` (P4.1 A/B on Cornell: blur-sigma-2 error 1.47x below Owen-Sobol for both shifts, but `kronecker` accumulates 1.75x worse over 128 frames, `owen` equals Owen-Sobol). A camera path that orbits INSIDE Sponza hits a wall within a few degrees (viewZ ~7e-5 m, f32 noise of 5-10 px in a closed-form check): pan in place.
- A file scene (Sponza) cannot be resized in a page: its web export is keyed on the whole SceneDesc including `film` ("exported glTF is stale"). `realtime-check` therefore runs it at its own film on a pixel grid.
- Bench helper scripts: the scratchpad directory is SHARED between agents (`edit1.py`, `snap-before` were other agents' files): use your own subdirectory.
- Subgroup appends (P3.3, `appends: 'subgroup'`): Tint treats the RESULT of `subgroupAdd` / `subgroupBallot` as non-uniform, so `if (total > 0u && subgroupElect())` fails ("subgroupElect must only be called from subgroup uniform control flow"):
  write `if (subgroupElect()) { if (total > 0u) { atomicAdd } }` and broadcast with `subgroupBroadcastFirst(base)` AFTER the ifs. Every subgroup op needs uniform flow up to the entry point, so the
  shade body (`ptwfShadePath`, many early returns) only sets private `ptwfWantShadow` / `ptwfWantNext` flags and the kernel appends once after `if (go) { ... }`; no `return` before the ballots, and the
  `slot < count` test is a flag (`go`), not an early return. A `workgroupBarrier` after a `return` that depends on an `atomicLoad` is rejected the same way (`ptwfSort` has no early return).
- `rtModuleWgsl` puts `enable subgroups;` in the shade module only: the camera / args / sort kernels do not use subgroup ops (the start pass appends once per encode, not worth it).
- Block sorts (P3.4): a workgroup sorts ITS 64 queue entries in place (read before the barrier, write after), so only the order inside a block changes and the per-pixel image is unchanged (relMSE 1e-15 vs the
  megakernel). A global sort would need a histogram + scan + scatter; not built (V110). 'hit' sorts `Q[iter & 1]` after intersect, 'ray' sorts `Q[(iter + 1) & 1]` AFTER the args kernel (the main args then hold that queue's count).
- Ordered restart (P3.10, `refill: 'ordered'`): the restart marks the slot with `state[slot].w = 0xffffffff` (prevPdf word; a NaN pattern a real pdf never has) and the `primary` kernel (direct dispatch over all
  slots, between shade and args) clears it and appends the flagged slots per 64-slot block in slot order. The mark must be cleared before the next intersect / shade reads the path.
- R1b (`materialLod: 'secondary'` + refill): a queue mixes depths, so both shade kernels run over the SAME queue (first, then second) and gate on the path's depth. The first kernel can push a path past
  the lod depth (or restart a slot at depth 0), so it overwrites each entry it consumed with `PTWF_CONSUMED` (0xffffffff); a gate that re-read the changed state double-shaded those paths (images 20% dark, 93% of pixels differ).
- WGSL refuses `a & b >= c` ("mixing '&' and '>=' requires parenthesis"): parenthesise a masked word before comparing it.
- The scratchpad directory is SHARED by the agents of all worktrees: a helper named `edit1.py` was overwritten by another agent between my Write and my run, and ran their edit script (with its own `os.chdir`) in their worktree.
  Put scripts in a private subdirectory (`scratchpad/<task>/`), never in the scratchpad root; and `snap-before` style output directories are shared too.
- Worktree agents: the harness refuses a Bash command that mixes a heredoc, `cd` elsewhere or several git invocations ("too complex to verify"); write the file with the Write tool, then run it in a plain command.
- Windows (track N): a cloud session that starts the Windows handoff is Linux with no GPU and no route to the laptop (Desktop Commander runs in the same VM): only code tasks
  (WN6) and SwiftShader correctness run there. SwiftShader in the runner: `CHROME_PATH=/opt/pw-browsers/chromium-*/chrome-linux64/chrome PT_ALLOW_SOFTWARE_ADAPTER=1
  PT_CHROME_FLAGS="--no-sandbox --enable-unsafe-webgpu --use-webgpu-adapter=swiftshader --use-angle=swiftshader --enable-unsafe-swiftshader"`; never timings from it.
  bvh and downsampler come from npm (no sibling needed); the Denoiser sibling does not, so `pnpm typecheck` keeps one error in `oidn.ts`.
- Windows (VkNRC, WN7): its OBJ loader refuses a file without a material (every face needs `usemtl`), reads no normals (flat geometric, two-sided) and rescales the model to [-1, 1];
  its sky (10), path length (8 hits) and BRDF (Cook-Torrance, `Ks 0` = Lambert) are compiled in. Use `node bench/exporters/export-obj.ts` (not a hand-made OBJ) and take the camera pose from
  its `vknrc.json` (normalised position, yaw, pitch); our matching scene is `sponza-white-vknrc` (maxDepth 7, no RR).
- Cloud sessions reach GitHub (raw.githubusercontent.com included) but not arXiv, research.nvidia.com or author pages
  (proxy 403). Paper numbers have to be checked against `research/papers/` on the Mac.
- `subgroup-matrix` (gpuweb proposal) has no element-wise ops besides scalar add/sub/mul: activations such as ReLU need a
  store to workgroup memory and a reload. Operands and control flow must be subgroup-uniform, and workgroup x size must
  be a multiple of the max subgroup size. WGSL has no float atomics, so batched gradient sums need partials plus a
  reduction dispatch (docs/internal/design/nrc.md §2).
- tiny-cuda-nn is BSD-3 (portable with attribution); the NRC SDK and RTXGI are RTX SDK licence (no code); instant-ngp is
  non-commercial (ideas only). VkNRC (the NRC reference we follow) has no licence: follow its design, never paste its code (D29).
- VkNRC's MLP leans on three things WGSL lacks: per-element access to matrix tiles (ReLU), NaN as a mask (ReLU
  derivative) and f32 `atomicAdd` (weight gradients). Each needs a workgroup-memory pass or a reduction dispatch here.
- VkNRC builds on Linux (Ubuntu 24.04, GCC 13, CMake 3.28, glslc 2023.8) after `apt-get install libvulkan-dev glslc
  libgl-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev`; the build in a fresh clone under
  `.cache/native/vknrc` takes ~50 s. It runs only on NVIDIA (requires `VK_NV_cooperative_matrix`, float atomics, ray
  query), loads one OBJ (normalised to [-1, 1]) and shows only FPS: timing it needs a local timestamp patch.
- WebGPU works in a GPU-less cloud container: the runner with `PT_CHROME_FLAGS="--no-sandbox --use-webgpu-adapter=swiftshader
  --use-angle=swiftshader --enable-unsafe-swiftshader --enable-unsafe-webgpu"`, `--allow-software` and `--chrome
  /opt/pw-browsers/chromium-*/chrome-linux*/chrome`. SwiftShader gives subgroups, 32 KiB workgroup memory and timestamps,
  but no `shader-f16` and no subgroup-matrix: f32 correctness only, never timings. `navigator.gpu` is undefined on
  `about:blank` (not a secure context); pages must be served from localhost.
- `layout: 'auto'` drops bindings a kernel never reads (e.g. a uniform only another entry point uses); a bind group that
  still lists them fails validation. Bind exactly what each entry point uses.
- `pnpm install --offline` fails in a fresh cloud container (empty pnpm metadata cache for `xatlas-web`); run a plain
  `pnpm install` after adding a workspace dependency.
- Since Chrome 145 (`subgroup_uniformity` + `@builtin(subgroup_id)` from 144), control flow on `subgroup_id` is
  subgroup-uniform; `local_invocation_index / 32` is not (verified Chrome 153). Derive per-subgroup offsets from
  `subgroup_id`. Subgroup-matrix load/store accept such offsets without any diagnostic override (Chrome 157, Metal,
  verified 2026-11-15); `local_invocation_index / 32` offsets need `diagnostic(off, chromium.subgroup_matrix_uniformity)`
  (the unprefixed `subgroup_matrix_uniformity` is not the rule's name).
- Apple (M5 Pro, Chrome 157) offers subgroup matrices only as f32→f32 and f16→f16, 8×8×8, subgroup size fixed at 32.
- Never run an "every lane computes the whole tile" emulation on a real GPU: the first emulated sgm form (each of 32 lanes
  doing the full 8×8 or 16×16 tile in a by-value `array<f32, 64|256>`) compiled in 65 ms but one dispatch did not finish
  in 30-70 s on the M5 Pro, and the Mac rebooted during the 16³ run. The emulation now splits each tile across the lanes
  (`sgmEmuElementsPerLane`). Try a new kernel shape on SwiftShader first (`PT_CHROME_FLAGS="--use-webgpu-adapter=swiftshader
  --enable-unsafe-swiftshader"`, `--allow-software --no-lock`, works on the Mac), then one tiny dispatch on the GPU.
- zsh does not word-split `$var`: `node bench/runner/run.ts --args $a` with `a="infer=sgm subgroups=4"` passes ONE argument
  (the page then reads `infer` as `sgm subgroups=4`). Loop in `bash -c '…'` or write `${=a}`.
- The desktop app's browser pane runs WebGPU on the real GPU (canvas works) but exposes no subgroup matrices, and a hidden
  pane throttles `requestAnimationFrame` to ~1 fps. For the sgm backends drive the runner's Chrome flags over CDP
  (`--remote-debugging-port=0`, `DevToolsActivePort` in the profile; `Runtime.evaluate`).
- Branches cut before main's P1.4 load-check change count Electron GPU helpers (Claude, Spotify, Notion, Creative Cloud)
  as Chrome and mark every run `loaded`: take `bench/runner/load-check.ts` (+ test) from main.
- gpuweb issue bodies (not comments) are readable through `gh api -X GET search/issues -f q='repo:gpuweb/gpuweb <n>
  in:number'`; proposal files through raw.githubusercontent.com. developer.chrome.com and googlesource are not
  reachable from cloud sessions; use WebSearch summaries for those.
- WebGPU **canvas presentation** kills the GPU instance on headless SwiftShader in cloud containers ("A valid external
  Instance reference no longer exists"), with every flag combination tried; compute-only pages are fine. Render to a
  texture instead (`mlp-live.html?offscreen=1`).
- Headless `requestAnimationFrame` does not wait for the GPU: a page that encodes work per frame must cap frames in
  flight (`onSubmittedWorkDone`), or the queue grows without bound and later waits never return.
- SwiftShader reports subgroup size 4. A kernel laid out for 32-wide subgroups still runs there only in the emulated
  sgm form (`infer=sgm-emu`), which assumes nothing about subgroup size.
- Vite's dependency scan at the repo root (`mlp:live`) logs an error for `@pmndrs/bvh` when the sibling is missing;
  pages that do not import it still load.
- Worktrees under `.claude/worktrees/<name>` resolve the `link:../../Denoiser/...` dependency (and `link:../../bvh` with the sibling override) to
  `.claude/worktrees/Denoiser` (and `bvh`): those are symlinks to `~/Developer/*` (re-create them if
  typecheck says `Cannot find module 'denoiser'`).
- A WGSL loop that contains `workgroupBarrier()` needs a workgroup-uniform bound: a count read from a storage buffer is
  not. Have one lane copy it into a `var<workgroup>` and loop on `workgroupUniformLoad(&v)` (`wgsl-gradient.ts`).
- `mlp-check`'s `gradient_rel_error` is normalised by the largest gradient: a wrong small-magnitude layer can hide in it.
  The per-weight check is the `mlp-fit --args oracleSteps=N batch=B` replay (use B = the real batch to cover chunking).
- The runner's Vite server (`startBenchServer`, also `bench/live.ts`) has no file watching and no HMR: after editing a page or
  module, restart it, or the browser keeps getting the first version.
- `set` is a reserved word in WGSL (so are many short names); a binding called `set` fails to parse.
- A worktree has no `bench/assets/generated/web/`: run `node bench/adapters/export-scenes.ts <scene>` in it. The main
  checkout's export can be stale against the current scene definition (Sponza was, 2026-11-15).
- A Metal "Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)" device loss in the app's browser pane went away
  on reload (shared GPU, many earlier reloads); retry once before debugging.
- Generated WGSL that repeats a block per layer must wrap each block in `{}`: `var acc0` declared twice in one function scope
  fails. Unrolled tiled kernels pass the ~50 KB guideline quickly (tiled forward with 128 records: 50.4 KB); keep R ≤ 64.
- `mlp-check`'s `update_rel_error` is the max over weights and is dominated by near-zero gradients where Adam's sign decides
  a full step; compare `updateP99` and the `mlp-fit oracleSteps=` replay instead.
- A hook that marks scattered pixels for long work (training paths, update paths) makes every 8×8 megakernel workgroup wait
  on its longest path: NRC per-pixel training cost 2 ms more per 640×360 frame than whole-tile training. Select whole tiles.
- `bench/live.ts` picks the first free port from 5291 (the runner may hold 5291): read the URL it prints. A hidden or
  minimised Chrome window pauses `requestAnimationFrame`; drive headless measurements through `__nrcLive.step(n)`.
- BSD `grep -E` rejects `{0,300}` ("maximum repetition exceeds 255") and the broken pipe can leave the runner hanging; keep
  repetition counts under 256 when filtering runner output.
- Clearing a megakernel's image (`reset`) restarts its sample index: anything keyed on `sampleIndex` (training-tile rotation,
  `updateBlock` update pixels) then repeats while the camera moves or accumulation is off. NRC rotates on its own GPU frame
  counter, and every clear gets a new seed (else each restarted image repeats the same noise).
- NRC wall-clock frame times from the runner's headless Chrome were 2-4x the windowed flagged Chrome's (640×360 cache frame
  37.9 vs 9.0 ms) and not in the same ratio to plain path tracing: do not mix the two; the cause is open.
- Subgroup-matrix training on Apple (N3b): f32 needs R ≤ 32 records per workgroup (R×S×8 B + 16 B per record of targets in
  32 KiB); one subgroup per workgroup is 2-3× slower than four; Apple's only f16 config is f16→f16, so f16 sums are noisier than
  the tiled kernel's (f32 row sums). Short MLP kernels time bimodally on this Mac (0.3-1.0 ms medians on a quiet machine):
  quote min and p25.
- Hash-grid encoding (N4, `packages/mlp/src/hashgrid.ts`, `mlp-fit enc=hash`): the table gradient needs dL/dx = W0^T dz0 from the layer-0 deltas (`MlpEngine.encodeTrainStep(..., updateInputs)` runs the scatter + table Adam before the MLP's own Adam; the sgm forward is refused). The oracle's loss holds the luminance denominator constant, so a finite difference of `batchGradient`'s loss disagrees with its gradient by 1e-3 relative: freeze the denominators in the test, and keep the encoded input in f64 (an f32 input adds 1e-3 FD noise at h = 1e-4). `mlp-fit` allocates 2 x (steps + snapshots) timestamp queries and Chrome caps a query set at 4096: 2048 steps fail with "Query count exceeds the maximum" and every metric then reads relMSE 0.8364 (a constant image); keep steps <= 2040.
- `infer=portable` on the MLP pages is the naive per-record kernel (kept so older CSV rows keep their meaning); the engine's
  default portable inference is the tiled kernel (`infer: 'tiled'`, 8.6× faster in f16). A one-off 73 ms/M reading for tiled f16
  was a load spike (loadavg 5.2): rerun before believing a single bad A/B.
- Windows: the siblings live in `pmndrs/denoiser/` (`bvh`, `denoiser`, `downsampler`), not next to this repo; a worktree needs junctions
  `.claude/worktrees/bvh` -> `pmndrs/denoiser/bvh` and `.claude/worktrees/Denoiser` -> `pmndrs/denoiser/denoiser`
  (`New-Item -ItemType Junction`), then `pnpm install`. That bvh is ahead of the Mac's.
- Windows: Chrome (157 stable, 160 Canary) runs WebGPU on Dawn D3D12 only, and Dawn D3D12 has no subgroup matrices: no flag exposes
  `chromium-experimental-subgroup-matrix` on Windows, and no switch gives Dawn a hardware Vulkan adapter (`--use-webgpu-adapter=vulkan`,
  `--force-webgpu-adapter`, `--enable-features=Vulkan`, `--use-vulkan=native` all leave chrome://gpu at D3D12/D3D11). Matrix arms run in
  dawn.node on Vulkan instead: `node bench/runner/run.ts --page <p> --dawn vulkan --dawn-toggles allow_unsafe_apis,vulkan_enable_f16_on_nvidia`
  (same load checks, ABBA, CSV; `browser` column `dawn.node/<ver> vulkan +toggles`). It is not what a Windows Chrome user gets.
- Windows: dawn.node (`.cache/dawn-node`, `npm install webgpu` there; or `DAWN_NODE=<index.js>`) fails to load Vulkan ("vulkan-1.dll Windows
  Error: 87") until `C:\Windows\System32\vulkan-1.dll` is copied next to `dist/win32-x64/dawn.node`. Without `vulkan_enable_f16_on_nvidia`
  Dawn hides `shader-f16` on NVIDIA Vulkan (driver `storageInputOutput16 = false`) and with it every f16 matrix config (only int8 remain).
  dawn.node does not keep Node's event loop alive while GPU promises are pending (the host keeps a timer), and prints Tint compile logs to
  stdout without a final newline (the host starts each record on a new line). Dawn quantizes timestamps to 65 536 ns by default (a 0.6 ms
  training step read 0.655 or 0.721): the host disables `timestamp_quantization` (the twin of Chrome's developer-features flag; NVIDIA then
  steps at 1024 ns). dawn.node is not pinned by LUID: a page asking for the default adapter got the Intel iGPU, so the host forces the
  power preference from `--gpu`. Stopping a background `sh` chain (TaskStop) leaves its `sh` and runner children running: kill the tree.
- Windows: Dawn/Vulkan subgroup matrices reach the RTX 3060's tensor cores (42 TFLOP/s f16 sums, 21 f32 in `--page sgm-roofline mode=peak`); an MLP-shaped kernel lost 4x of
  that to layout, not to Dawn: f32 sums need a result buffer + convert pass and more workgroup memory (4.4x), 4 subgroups per workgroup vs 1 (2.4-2.7x), an unpadded
  64-half row stride (1.3x, bank conflicts). Measure a kernel shape there (`mode=chain`) before blaming the API. The MLP kernel in that layout
  (`layout=blocked`, N2r-b) went 14.0 -> 5.7 ms per M queries, then 3.85 with constant-trip lane loops (N2r-c): `for (var i = lid; i < N; i += wg)` has a
  runtime START, so Tint adds its loop counter there too; write `for (var j = 0u; j < N / wg; j++) { let i = lid + j * wg; }` (`laneLoop` in wgsl-sgm.ts). f16->f16 configs exist only with `vulkan_enable_f16_on_nvidia`.
- Windows: on NVIDIA the per-record MLP kernel (`infer=portable`) beats the tiled one in Chrome/D3D12 (17 vs 24 ms per M queries, f16), the
  reverse of Apple, and the same per-record kernel is 3.5x slower on Dawn/Vulkan (60 ms): compare kernels within one backend.
- Windows: Canary 160 ignores `--use-adapter-luid` and hands out the Intel UHD; `--gpu nvidia` then fails the run. Use Chrome stable.
- Windows: the user environment sets `CMAKE_TOOLCHAIN_FILE` to a vcpkg checkout that does not exist; CMake then fails at `project()`. Build native tools
  with `env -u CMAKE_TOOLCHAIN_FILE cmake ...` (VkNRC: `-A x64 -G "Visual Studio 17 2022"`, then `cmake --build build --target VkNRC --config Release -- -m`).
- Windows: the RTX 3060 Laptop heats to 80-87 °C within minutes of back-to-back full-load runs (VkNRC, a 1024 spp megakernel cell) and the runner then marks
  rows `thermal throttling` although clocks stay at 1.5-2.0 GHz (reason 0x20, software thermal slowdown). Pause between long runs; quote the start temperature.
- Windows: away from a desk (traveling, no airflow) the RTX 3060 Laptop reached 97-99 °C within a minute of every heavy page and ran 4-10x slow (Sponza bounce 5 vs 76 Mrays/s, realtime 5.9 vs 26.6 fps; rounds of ONE arm moved 2-3x): not even a paired ratio survives. Run quality / correctness pages then (they do not depend on clocks) and leave timing for a cool machine; check `nvidia-smi` temperature after the first minute, not only at the start.
- Windows: `scripts/examples-smoke.mjs --gpu` needs `CHROME_PATH` (real Chrome), `PLAYWRIGHT_MODULE` (no playwright in this repo; any checkout's `node_modules/playwright`) and `SMOKE_CHROME_ARGS=--use-adapter-luid=<high>,<low>` (else the iGPU); the LUIDs come from `discoverGpuLuid` in `bench/runner/chrome.ts`. `godrays` streams the textured Sponza from the web: a flaky network fails it with `ERR_HTTP2_PROTOCOL_ERROR`, not a render error; mirror it once (`node scripts/mirror-assets.mjs Sponza/glTF`) and pass `--assets .cache/assets-mirror/Models`.
- Windows: DXC makes a WGSL loop slow when a `return` inside it, after inlining, leaves SEVERAL loop levels at once (bvh's cwbvh8 any-hit: triangle loop -> top-level return, 2.5-3x on shadow / AO rays, #30). A flag + `break` does not help (DXC threads it back into the same edge); clear the loop state so each loop ends through its own exit, and check the DXIL loop exits (`dump_shaders`, docs/internal/issue-30-anyhit-exit-d3d12.md).
- Windows: DXC compile time follows material FEATURES, not kernel bytes (D41): fuzz, thin film, coated metals and the stochastic layered walk each put a megakernel at 4.6-5.4 s cold (plain layered 2.1 s), stochastic + fuzz at 18 s. The wavefront only cuts that 1.2-1.9x (the shade kernel carries the lobes). `ptwfAutoPolicy({ materials })` routes them; time a new lobe with `--page kernel-compile --gpu nvidia` (and `set=wavefront`) before calling it cheap.
- Windows: Tint (all backends, part of robustness) puts a 64-bit iteration counter into every loop it cannot prove finite; on D3D12 with DXC SM 6.6+ such
  counters on loops nested inside a big kernel can cost 3-4x (P-W1: the BVH walks inside the megakernel; standalone kernels did not pay). Only
  `for (var i = <int>; i <op> <literal constant>; i++)` with the bound test first escapes it (a runtime bound, `while`, or `loop {}` does not). For a new
  unbounded loop in a hot kernel use `for (var s = 0u; s < 0xffffffffu; s++)` (WGSL then wants a return after it). To bisect a D3D12-only slowdown,
  dawn.node `--dawn d3d12 --dawn-toggles allow_unsafe_apis,disable_robustness` (or `d3d12_dont_use_shader_model_66_or_higher`, `-use_dxc`; `-x` disables
  a toggle) and `dump_shaders` (HLSL + DXIL in the console with `--verbose`).
- Windows: the `caps` page used to set only `window.__benchResult`, so the runner always timed out on it; it now calls `reportResult`.
  Its subgroup-matrix probe compiles a result type the adapter lists (NVIDIA has no f32 or 8×8 config).
- Windows: a shell gate that counts processes by command line (`Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'bvh-gpu-chrome' }`) run from
  Git Bash matches its own `powershell` and `bash -c` wrappers and never reads 0: filter on `$_.Name -eq 'chrome.exe'` too. It stalled the N2r-d sweep for hours.
- Windows: the Claude app's browser pane runs WebGPU on the Intel iGPU even with `powerPreference: 'high-performance'` (nrc-live 724 ms/frame): open demos in
  Chrome (`Start-Process chrome <url>`). A headless Chrome from another session (profile `bvh-gpu-chrome`) shares the RTX 3060: check before timing.
- Windows: in the blocked sgm training kernel a ReLU mask kept as bits in workgroup atomics (`atomicOr`/`atomicLoad`) was ~10% slower than re-reading a_l
  from global memory (N2r-d); the sgm gradient sums whole K-record steps, so deltas up to `capacity` must be zero (the blocked forward-backward writes them).
- Windows: `nrc-live`'s own requestAnimationFrame loop keeps the RTX 3060 at full load (80-88 °C within seconds); pause it (`__nrcLive.pause(true)`) and cool the card
  before timing. `node bench/live-bench.ts` does that and presses Benchmark over CDP; the page's idle status is the fps line, not empty. A 404 in a page's console fails a runner
  run even when the page handles it: `nrc-study ref=ours` does not ask for the (git-ignored, absent on Windows) Mitsuba PFMs.
- NRC pipeline (M9, docs/internal/design/nrc-pipeline.md): `active` is a reserved WGSL word too (a uniform field named `active` fails only on the GPU). In frame mode the cache's
  resolve must also write the demodulated planes (`resolveWgsl(frame)` in `bench/nrc/cache.ts`), or `diffuse x albedo + specular x specFactor` falls short of the beauty by
  exactly the cache's light; `nrc-pipeline-study` checks the identity (`plane_identity_*`). rg16float / r16float are not storage formats in core WebGPU: the pipeline packs
  into one buffer and `copyBufferToTexture`s (rows 256-byte aligned) instead of writing 12 storage textures (also past the 4-8 storage-texture limit).
- pmndrs/upscaler: the bench chain and the examples' chain drive the engine-free core (`@pmndrs/upscaler/core`, `UpscalerCore({ device })`, since npm 0.6.0): our GPUTextures go in
  as they are and the camera is `{ near, far, perspective }`; the old three-shaped `Upscaler({ renderer })` with an `UpscalerHost` stand-in is gone from both. Bench and examples install
  `@pmndrs/upscaler ^0.6.0` from npm (since 2026-11-28; the bench used to link `../../upscaler`); to try an unreleased upscaler, link a built checkout with a local override like the
  bvh one ("Developing against local siblings"); `bench/runner/server.ts` adds wherever it resolves to `fs.allow`.
- Windows laptop (Intel UHD + RTX 3060): the desktop app's browser pane and a default Chrome window get the Intel GPU (`powerPreference` is ignored on Windows, crbug
  369219127): `nrc-pipeline` ran at ~1 fps there. Use the runner (`--gpu nvidia`, pins the LUID) or set Chrome to "High performance" in Windows graphics settings.
- The Mitsuba / pbrt reference PFMs are not on the Windows machine (only their JSON sidecars; references are git-ignored and were rendered on the Mac). `nrc-pipeline-study`
  falls back to our own 4096 spp render (uploaded as `reference-ours-4096spp`; reuse it with `refFile=/bench/results/incoming/<run>/nrc-pipeline-study/reference-ours-4096spp.pfm`).
- Git Bash (Windows) rewrites a page arg that starts with `/` into a Windows path (`refFile=/bench/...` became `C:/Program Files/Git/bench/...`): prefix the command with
  `MSYS_NO_PATHCONV=1`. A page's `fetch` of a missing file logs a console 404 and the runner then FAILS the run even when the page reported its numbers: probe optional files
  only when an arg asks for them (`nrc-pipeline-study ref=`).
- OIDN in the bench on Windows: `__BENCH_DENOISER_TZAS__` was `/@fs` + a backslash realpath (`/@fsC:\...\tzas`), so every `.tza` 404'd (the error then names
  `rt_ldr_small.tza`, because `Denoiser.create` first loads the default LDR model); `server.ts` builds it with `fsUrl()` now. One Denoiser instance loads ONE network:
  `quality` (fast = `_small`, balanced = base, high = `_large`) and the guides passed (albedo -> `_alb`, albedo + normal -> `_calb_cnrm`) pick it, and a change reloads
  the weights on the next call, so `bench/nrc/pipeline.ts` keeps one instance per (quality, guides, precision). `denoiseTextures` awaits its GPU work
  (`onSubmittedWorkDone`) but never maps a buffer; the pipeline's `post` / `session.frame` are async because of it.
- Judge a young cache through the denoiser, not on the raw frame: after 3 training frames its raw relMSE and bias already look trained, but
  its remaining error is low-frequency and survives SVGF / OIDN (OIDN needs ~150 training frames before the cache arm beats plain, N11.6).
  `nrc-pipeline-study scenarios=coldstart warmups=...` measures it; `NrcSettings.warmupFrames` is the gate.
- The NRC warm-up gate (N11.7, D30) is a budget of training STEPS (120 SVGF, 600 OIDN), not frames: `warmupFrames` counts trained frames, so
  with `warmupStepsPerFrame` set divide the budget by it (`autoGateFrames` in `nrc-pipeline.ts`). `cache.warming` is read before the frame;
  the gated frame is plain path tracing at 1 spp. The demo's headless `step()` must apply the controls too (`applyCacheSettings`), or it
  silently runs with the settings of the last rAF frame (a hidden pane runs none).
- NRC warm-up modes (N11.8 / N11.10, `NrcSettings.warmupMode`): `share` / `depth` / `local` exist only in a cache created with `warmupKernel: true` (the study does it when `gates=` names a mode); the kernel text differs, so a mode that is switched at run time still needs
  the code compiled in (`NrcCache.warmKernel`). Study arms: `gates=G:steps:mode:x[:rewarm]` (`rewarm` calls `cache.rewarm()` at the cut into the corridor). A plain arm at equal time has N = 5 spp at 320 x 180: pass `plainSpp=1` for the ratios of N11.7. OIDN's still
  mode HOLDS its frame after 8 still frames, so corridor frames 8, 16, 32 read the same number (use `denoiser=oidn-std` to see later frames). The `local` familiarity grid is stamped by every training vertex (depth < trainDepth), so after 300 ground-floor frames
  100% of the Sponza corridor's cells were "familiar" and it never re-closed: a region-novelty signal needs a per-cell count, a direction or a normal, not first-visit age.
- A reference's own noise is a relMSE floor of about (raw 1-spp relMSE) / spp: the dim upper corridor at 2048 spp sits near 7e-3, the size of
  a 4-frame OIDN mean's error there, so ratios against it are pulled toward 1. Estimate the floor before quoting a small-error ratio.
- `NrcCache.readLoss()` is the last step's loss on ONE frame's noisy targets (relative L2: 30-190 on sponza-white, frame to frame): check it
  for drift or NaN (training stability), never read it as a convergence curve; convergence is the image error through the chain.
- `node bench/runner/run.ts --args` takes each `k=v` as its own token: `--args "a=1 b=2"` (one quoted string) sets `a` to `1 b=2` and the page silently runs
  its defaults (an `nrc-check model=hash` run tested the network). Check the echoed args JSON on the PASS line.
- Hash-grid cache (M7, `bench/nrc/hash-grid.ts`): a cell with one or two samples shows its noise as a blotch the size of the cell, and young cells appear after every
  cut, cold start or LOD change while the camera moves (single-frame relMSE spiked to 10.6, above plain path tracing). A sample threshold fixes it only together with
  the pyramid update (coarser cells always populated); a threshold alone turns into dark misses (−4% bias). Jitter makes it worse.
- Cutout shadows (R2b, `integrator.alphaShadow`): the kernels compile bvh instance masks OUT for speed (`rayMasks: false`, so `rtVisible(ray, mask)` ignores `mask`);
  only `'classified'` turns them on (`ptNeedsRayMasks`), and a mask bit then costs a test per instance. Anything new that needs a ray mask must go through `ptRaytracerModuleOptions`, or the
  mask is silently all-ones (the first `classified` run read exactly the solid-walk image). The `rt` walk of a WGSL module is built once per kernel: a mask-using kernel and a plain one differ in text.
- Scratchpad files shared between agents: two agents writing `edit2.py` to the same scratchpad directory ran each other's script (one edited the other's worktree). Put scratch files in your own
  subdirectory (`scratchpad/<task>/`).
- `classifyAlphaCards` (bench/scenes/alpha-classify.ts) must read the STORED level-0 texels (`buildSceneTextures` resamples a 96 px texture to 128), not the input texels: against the input data
  a checker edge is off by a texel and half the triangles of an aligned grid read mixed. Use power-of-two textures for cutout A/B scenes; the contour of a bilinear alpha of a hard edge sits ON the texel
  boundary, so a triangle bounded by it is pure (zero-measure contact, `TOUCH`); the GPU's 8-bit filter weights move the contour by ~1/256 texel (`classified` reads -0.01% of exact on grid16).
- A cutout `roulette` shadow (q) is unbiased only because solid blockers are a superset of exact ones; it needs the solid walk to run FIRST for every shadow ray, so at q = 0.25 on a scene where
  most shadow rays are blocked it costs MORE than the exact loop (the extra any-hit plus q of the loop). Judge it by time to equal noise (`eqTime` of `alpha-shadow-ab.ts`), never by ms/spp alone.
- Merging a long-lived branch after another track took numbers (R2b after track N): DIVERGES V / DECISIONS D numbers collide silently (both sides added "V140"). Check `git show main:DIVERGES.md | grep -oE '^\| V[0-9]+' | tail` first and renumber the branch's rows (and every reference in TASKS, code comments, reports) BEFORE cherry-picking: a throwaway branch from the old commit plus `perl -pi -e 's/\bV14([0-4])\b/"V14".($1+4)/ge'` on the files that name them. `OWN_ADAPTER_IDS` (`bench/adapters/registry.ts`) is one long line: a conflict there joins two lists as `'a''b'`; typecheck says "',' expected".
- Before/after kernel check across a merge: `git worktree add --detach .claude/worktrees/main-snap <main sha>` inside your own worktree, `pnpm install --offline`, copy `bench/assets/{generated,downloads}`, and `node bench/size-snapshot.ts <dir>` in each; `diff -rq` must show only `Only in` new files. `link:` deps resolve from `.claude/worktrees/`: symlink `bvh`, `Denoiser`, `upscaler` there (to `~/Developer/...`). The nested worktree is not committed (`git worktree remove` it when done).
- Real-time cutouts (D31): `mode: 'preview' | 'realtime'` sets `alphaShadow: 'transmit'`, which only works if the cutout cards are in instances carrying `alphaMixedMask`; without that the kernel compiles and the shadows silently equal the solid walk's (-12% on foliage). The bench adapter does the tagging; a library caller must set `instance.mask`. `ptApplyMode` skips the preset's `alphaShadow` / `alphaTransmit` when the caller sets a non-`exact` `alphaPolicy` (the max-speed opt-in), because an explicit `alphaShadow` overrides the policy's shadow side.
- Do not run `pnpm test` / vitest while a timing page is running (a 10 s vitest run during an `alpha-shadow-ab` page shows up as a burst in that page's rounds); queue them after, and record the load next to every number.
- Real-time chain without a cache (P4.5 / P4.6, `bench/realtime/`, page `realtime-pipeline`): the chain (`chain.ts`, was `bench/nrc/pipeline.ts`) and its session (`session.ts`) do not care what fills the frame planes;
  `nrc/pipeline-session.ts` and the nrc pages import `../realtime/chain.ts`. A worktree needs the Denoiser link (`.claude/worktrees/Denoiser`); the upscaler comes from npm.
  References for it are OUR OWN plain tracer at the chain's path length (maxDepth 2, no RR) rendered at the DISPLAY size; the pbrt / Mitsuba references are 8 vertices, a different expectation (sponza-white at maxDepth 2 has mean luma 0.173 against 0.241 at the scene's 8 vertices: 28% darker).
- The upscaler's darkening (N11.5) depends on input noise: fed the noise-free reference it reads +0.2%; behind SVGF (residual noise) -7%; fed the raw 1-spp frame -90% (it clips the noisy highlights). Never feed it a raw 1-spp frame, and judge a chain
  bias only at the stage that has the input noise of the real chain. The `control` scenario of `realtime-pipeline` is the noise-free test.
- Two kernels on one film (issue #40, `PtMegakernel.adoptFilm(primary)` + `adoptFrameState(from)`, `NrcCache.createRenderVariant` / `useRenderVariant`, `NrcPipelineSession.setMovingClamp`): the second kernel uses the first's accumulator / planes, so never `setFilm` either side
  afterwards, and a switch must copy camera, previous camera, jitter, frame index, seed and limits (`adoptFrameState`) or the next frame restarts the sampler sequence. A clamp that no contribution reaches (`sampleClampMax` 1e30) still differs from the single kernel by a few ulp-level values per
  clamped frame (different compiled text), so a bit-equality check of the switch needs `noop` against `off` on the RAW stage and a repeat of `off` as the floor (`--page moving-clamp-check`). Inline NRC training gathers through the same tamed value as the pixel: a clamped kernel trains on clamped light (V506).
- The upscaler's `deltaTime` (pmndrs/upscaler 0.6.0, `PipelineArm.post({ deltaTime })`) only drives its pre-exposure adaptation; with that off or inside its dead band the output is bit-identical for any frame time (`moving-clamp-check scenarios=delta`, with the auto pre-exposure on-vs-off control).
- An emitter seen directly by the primary ray breaks the demodulated chain: the albedo factor of an emissive black material is the floor (1e-3), so the diffuse plane holds emission / 1e-3 (4.8e5 for L = 480, f16 clamp 65000 in `pipePack`) and SVGF spreads it.
  `sponza-lamps` keeps its lamps at 1 m facing down (below eye level, only their black backs are visible) for that reason; a scene with visible lamps needs emission outside the demodulated planes (open, realtime.md section 5).
- ReSTIR keeps the Owen-Sobol sampler in `mode: 'realtime'` (modes.ts, the passes do not bind the blue-noise texture yet), so with ReSTIR the frames are not blue-noise: the on/off comparison in `realtime-pipeline` also changes the sampler.
  Biased ReSTIR (`bias: 'biased'`, the default) darkens more every frame under temporal reuse (maxDepth 1 on sponza-lamps: -0.1% at frame 1, -12% at frame 64): judge it by relBias next to relMSE and FLIP, not by relMSE alone.
- Timing a chain stage (P4.5): record N frames into ONE command buffer (`session.timeEncoded`, >= 250 ms per round) for what is one encoder, and queue N calls then await once (`session.timeCalls`) for what submits its own command buffers (`arm.post`: the denoiser and the
  upscaler). Rounds agree to 0.3-5% on a Mac at load 3-10 (min..max are in the metrics). `runner` commands over 120 s are moved to the background by the agent shell: start them with `run_in_background`, never poll with `sleep`.
- Real-time gate (R8 / R7, `realtime-pipeline scenarios=gate`, design section 6-7): the per-frame final relMSE of a 1-spp chain has fireflies (one frame at 0.3-0.4 when the history is dropped and a fresh frame passes the upscaler), and ONE such frame moves a 36-frame mean by 0.01,
  more than the effect under test: rank variants by the MEDIAN (or the window after the event) of `gate_<entry>_<variant>_relmse_series`, not by the table's mean / max columns, and divide by the static control at the same poses (a view's floor differs 10x between poses). Frames 0-3 after the start cut
  are not scored (the upscaler's first frame reads 0.016-0.33 between runs of the same code). `ad=seed:N` barely moves the numbers (3%); a code change or a different frame count of the session does. The lamp room (`rt-gate-lamp`) has no other light, so its image is linear in the two
  lamp scales: truth = `kA R_A + kB R_B` from two references; `lampEditor` (bench/realtime/gate-lights.ts) edits the light and material records WITHOUT the daylight controls' `cutNext`. The chain has no per-pixel history-confidence input (the Denoiser sibling has none): the one lever that reaches
  both SVGF and the upscaler is the motion texture, so `HistoryConfidence` drops a pixel's history by writing an off-screen motion vector (NDC delta 4) into a COPY of the plane. A WGSL comment inside a JS template literal must not contain backticks (the shader text ends there; the error names the next word).
- The reactive mask reads the denoiser's `accum` debug texture (`DiffuseSpecularDenoiser` has a private `pipes`; `debugTexture('accum')` alpha = history length): an internal API of the sibling, it may move. `PipelineArm.reactiveEnabled` switches it at run time.
- `sponza-lamps` (tier 2) needs `node bench/adapters/export-scenes.ts sponza-lamps` before a page loads it (the web glb is keyed on the whole SceneDesc, lamps included).
- Emission plane (P4.5a, `integrator.frameEmission`, plane 6 of `PT_FRAME_PLANES` = 7): light the primary BSDF does not modulate (an emitter seen by the primary ray, the sky behind a miss, and with the default `'mirror'` what perfect-mirror
  bounces reach) is written to plane 6 and added back AFTER the filter (`bench/realtime/chain.ts` composite); everything else is demodulated as before, so `diffuse * albedo + specular * specularFactor + emission = radiance`
  (check `realtime-check check=emission`, which also has the closed forms for a lamp, the sky and a mirror). Without it a lamp's emission / albedo floor (1e-3) hit the f16 clamp and SVGF spread it (denoised relMSE 228 on
  `sponza-lamps-visible`, 1e4 on Cornell). Traps: (1) the frame kernels grew 1.1 KB and the plane buffer 1/6; every non-frame kernel is byte-identical (`node bench/size-snapshot.ts`, only `rt-frame*` / `rt-pbr-albedo-frame*` /
  `restir-shade-realtime` change); (2) the pipeline page's `realtime-pipeline` plane identity must include `emission`; (3) `PipelineArm`'s pack has 8 rgba16float sections (emission is section 7) and `sums` 6 vec4: a bench page that
  builds its own pack must follow; (4) a sub-pixel emitter still flickers at its silhouette (binary 1-spp coverage, plane not filtered): judge lamp regions with `emitThreshold=8` (`_emit` / `_rest` metrics, `_clamp_hits`),
  and note that the whole-image relBias of a lamp scene is mostly the lamps' energy (the upscaler darkens them).
- Wavefront real-time (P4.1b / P4.2a, V210-V212): `integrator.frame`, `sampler: 'bluenoise'` and `integrator.restir` run on the PLAIN wavefront only (refill / layers throw). The frame planes live in the accumulator TAIL at `ptFrameBase(n)`
  (256 B aligned; `frameBuffers` returns `{ accum, planes: accum, planesOffset }`, the bench chain binds `planes` at that offset), so no kernel gets a storage binding. Planes 0 / 1 accumulate PRE-DIVIDED contributions (`ptFrameAdd`: shade and shadow kernels read the class
  and factors back from planes 4 / 5), which agrees with the megakernel to <= 5e-7 per pixel (`--page wf-frame-check`, geometry planes bit-identical): a difference above 1e-5 is a bug. The previous camera is a second dynamic-offset uniform
  (binding 13, shade kernel only, written at the iteration-0 record, bind with `[offset, offset]`); ReSTIR's final-reservoir region rides in `ptParams.up.w` (`limits.w` is the wavefront's iteration). `frame` + `aovs` both want the tail: refused.
  `ptApplyMode` no longer drops `frame` / `bluenoise` for the wavefront. A scene resized after load (`setFilm`) works for file scenes; the SceneDesc's own film does not (export is keyed on it).
- `wf-frame-check timing=1` is the paired ABBA timing of both schedulers in ONE page (same device, same scene copy): prefer it to two runner runs, which interleave with other agents' lock holders for minutes each.
- Scheduler timing with ReSTIR (issue #20): the realtime preset gives the MEGAKERNEL `restir.sharedHit` (one camera-ray trace), the wavefront cannot, and `wf-frame-check` forces `sharedHit: false` on both: its wf / mk 0.93 is against a megakernel the pipeline does not run (wf / preset mk reads 1.02-1.04, `sharedhit=natural agree=0` times that). Two separate `realtime-pipeline scheduler=` pages drift by more than the effect on this shared Mac (the megakernel page ran at a heavier load: wf / mk 0.86 where interleaved reads 1.03, and the earlier 1.44 was the same artefact): use `scenarios=schedtiming` (arms `mk,mkns,wf` interleaved per round in one page, per-pixel agreement first, CPU ms next to wall ms).
- Alpha MASK x R1 x cone LOD on the wavefront (P4.1c): the cutout test runs in the INTERSECT kernel, which is built with `materialLod: 'full'`, so anything the megakernel's per-hit `mat` read does with `lod` (the widened footprint
  `PT_LOD_TEX_BIAS` at depth >= `materialLodDepth`) must be handed to intersect explicitly (`PtwfConfig.lodTexDepth`); without it the two schedulers skip different cutout texels at depth >= N (up to 32% per pixel in `mode: 'realtime'`,
  +1..3% mean on foliage-mask). Needs all of MASK + cone + secondary to show, so test the combination: `wf-frame-check cases=foliage,foliage-lod2,tex-mask` (radiance plane; the diffuse plane's alpha is the first bounce distance and differs by design on MASK scenes: `rgbOnly`).
  Any new texture read the megakernel does under `lod` before the hit is accepted has the same problem in intersect.
- D32 default flips (2026-11-18): scene copy `packed` and `albedoCorrection: 'texture'` are the library defaults, so a test or page that wants the old text passes `packing: 'split'` / `albedoCorrection: 'none'` explicitly
  (the size-snapshot `split` set is byte-identical to before except the layered-albedo kernels, which carry the correction texture: `node bench/size-snapshot.ts <dir> split`). The full-feature albedo megakernel is 50.2 KB: `ptwfAutoPolicy({ kernelBytes })` sends it to the wavefront.
  The bench `pt-megakernel` adapter still defaults to `layering: 'stochastic'`; the `pt-mk-lay-int` / `pt-wf-lay-int` presets now say `albedoCorrection: 'none'` to stay the uncorrected baseline. zsh does not split an unquoted `$VAR` of options: write the `matrix.ts` flags out.
- Media (P5, `docs/internal/design/volumes.md`): `integrator.volumes` runs on both schedulers (the wavefront since V270) and refuses restir / frame / vbuffer / alpha MASK / hooks / counters / AOVs / the P2.22 Beer absorber; the default kernels stay byte-identical (`node bench/size-snapshot.ts`, 224 variants).
  A medium boundary is a CLOSED, OUTWARD-wound mesh with `MaterialDesc { type: 'interface' }` (or any material for a glass boundary): `MeshDesc.medium.interior` is the side the normals point away from. A scene with media gets one scene-copy material per
  (material, medium pair); `DescSceneCopyInput.materialVolumes` is indexed like `materials`. Boundary surfaces are skipped by camera, bounce and shadow rays (`ptVolTr` is a closest-hit loop); any other surface blocks a shadow ray, so glass shadows its inside.
- Media references: use GREY `sigma_a` / `sigma_s` (pbrt uplifts RGB spectrally: a chromatic absorber reads 0.718 vs the closed form 0.7408 on `vol-absorb-slab`, Mitsuba is exact; V62). pbrt keeps `MediumInterface` set before `Camera` as the default of every later
  shape (the exporter resets it with `MediumInterface "" ""` after `WorldBegin`). Mitsuba `heterogeneous` returns a rare NaN sample (about 1 pixel per 3000 at 512 spp): `mitsuba_render.py` drops that pixel's chunk and reports `nan_pixel_chunks`.
  Grid media keep a zero border of at least one cell (pbrt reads zero outside the grid, Mitsuba `gridvolume` clamps); Mitsuba's grid medium takes a grey sigma_t. `max_depth` = ours + 1 holds with media (the single-scatter slab at max depth 1 reads the quadrature to 1e-4 in Mitsuba).
- Media estimator (V240): a path vertex inside a medium is a vertex like a surface one (`depth >= maxDepth` ends the path BEFORE the scatter, as pbrt `volpath`); MIS weights use directions only. A tracking loop draws from the per-path PCG stream (`ptVolSeed`), the NEE / phase directions from the
  sampler pairs of the vertex. `ptSampleLd` gains `medIn` / `medOut` when volumes are on (the medium on each side of the surface, equal for a surface without a boundary). The grid is a `texture_3d<f32>` (`r32float`, binding 16; brick majorants binding 17).
- OpenVDB leaves (WebVDB `parseVdb`): value index = `x * 64 + y * 8 + z` (x slowest) within the 8^3 leaf, `valueMask` word `i >> 5` bit `i & 31`; checked against `readValue` on 39,936 voxels of `smoke.vdb`. `bench/scenes/volumes/vdb-grid.ts` is Node only; `vol-vdb-smoke` needs its output (git-ignored).
- A matrix cell of `pt-megakernel` waits on `/tmp/rt-gpu.lock` behind every other agent's page (a 1.3 s render took 4-30 minutes of wall time on a day with 6 agents): queue the cells in one background `matrix.ts` call, wait with an `until` loop on its log, and keep working on CPU-side code meanwhile.
- Spectral mode (P5, `integrator.spectral`, docs/internal/design/spectral.md): a path carries THREE wavelengths in the vec3 lanes; the uplift happens in `ptSpecMaterial` (a copy of the decoded `RtMaterial`), `ptSpecIllum` (emission, NEE `li.radiance`,
  sky, sun) and `ptSpecToRgb` (return). A new place that reads an RGB colour or radiance in the integrator must go through one of them, or it is added in RGB to wavelength lanes (silently wrong colour, grey scenes still pass). The table
  texture is group 2 binding 18 (`PT_SPEC_BINDING`; see the P5 group-2 binding table below); a page that builds its own layout needs it. `defaultRgb2SpecTable(64)` fits in ~4 s: `node bench/spectral-table.ts` writes `bench/assets/generated/rgb2spec-64.f32` (git-ignored; copy it into a
  worktree with the other generated assets). `RtMaterial.dispersion` is in the high half of record word 28 and NOT in the WGSL struct (`ptMaterialDispersion` reads it). Dispersive scenes are skipped by the adapter unless `pt_spectral=1`.
  Greys must stay exact (furnaces 0.5000 / 1.0000); a saturated colour differs from the RGB render by up to ~2% (that is the point: pbrt's spectral uplift), so judge it against pbrt, never against RGB mode.
- `bench/references/render.ts` skips a scene whose PFM exists, even if you changed the SceneDesc (`(cached)`): pass `--force` after editing a scene. Worktree: `ln -s <main>/.cache .cache` gives it the native pbrt / Mitsuba builds (do not commit the link).
- Several agents queue on the one GPU lock: a `matrix.ts` cell took 2-3 minutes of wall time for 1-20 s of render, so a 20-cell batch is an hour. Put every cell of a study in ONE queued script and do not poll.
- ReSTIR GI (P5, `integrator.restir.gi`, docs/internal/design/restir-gi.md): a sample is a SURFACE point x2 (+ n2, the radiance Lo it reflects toward x1), so its contribution weight is in the AREA measure and the reconnection Jacobian is just the ratio of
  `G = cos(phi2) / r^2` between two pixels (no separate factor: do not multiply it in twice). Its target is SHADOWED (a reused sample must be visible from its new pixel; there is no shade-time shadow ray, unlike DI's unshadowed target); `Lo` is
  fixed, so only a Lambert x2 can be shifted (the `diffuse` flag), every other sample has `phat = 0` away from its own pixel. GI + DI is a depth-2 estimator: compare against OUR plain path tracer with `setLimits({ maxDepth: 2 })`, never against the scene's
  own depth (Cornell +11.8%, Sponza-white +39%), and against `sampler: 'pcg'` for noise (the DI trap again). `lights-mix-lamps` is a flat plane under lamps: GI is a no-op there; use Cornell, Sponza-white, env-sphere.
- The GI passes are a second pruned module (`ptRestirBuild(.., 'gi')`; the DI entry points are left out of its text, `ptRestirWgsl(.., part)`), because DI + GI in one module was 53 KB. A new GI-only helper that DI already has by name (`ptRsLum`, `ptRsBsdf`) is
- GI with textures / alpha MASK (P5.4, `restir-check check=gi hashseeds=1 [lod=cone]`): a sample's x2 must be Lambert (`diffuse`) to be reused, and an OpenPBR material is never that unless its lobes are off, so the cutout scenes with OpenPBR cards (`tex-mask`, `foliage-mask`) read `gi_off` = `gi_ts_unb` = `gi_ts_bia` to 4 digits: that is no reuse, not a passing test. `restir-gi-mask` (Lambert wall + ground, OpenPBR cutout screen between them) is the scene where shifted samples cross holes. The cone is not stored in the G-buffer: `ptGiClosest` rebuilds the width at x1 as `spread * |x1 - eye|`. `lod=cone` of the page puts `textureLod: 'cone'` on every kernel including the references; DI alone (`check=converge`) reads +3.5% on `tex-mask` and +0.74% on `restir-gi-mask` there (TASKS P5.4b), so judge GI + cone against DI's own number, and the wavefront refuses alpha MASK with any ReSTIR (DI's refusal, V582).
  reachable only if a GI entry calls it; the `restir-gipasses-*` rows of `size-snapshot.ts` are the sizes. The G-buffer word of the geometric normal (`gl.ng`) exists only with GI (the other layouts and kernels are unchanged: `diff -r` the snapshots).
- A GI sample's `Lo` is stored as f16 / max(Lo) plus an f32 scale (2 words); W stays f32. Do not widen the reservoir past 2 vec4u per pixel per region without checking the 128 MiB binding limit (1280 x 720 x 4 regions x 32 B = 118 MB).
- `restir-check check=gi` args: `modes=gi_off,gi_ts_unb,...` (one mode per run is much faster), `diag=1` (bias by octave of the reference luminance: it is noisy at the dark end, binning on a noisy reference is biased), `seeds`, `k`.
- MaterialX (P5, `packages/pathtracer/src/materialx/`, `docs/internal/design/materialx.md`): `integrator.materialx` (generated `ptMtlxApply` / `ptMtlxNormal`, approach b) needs `textures` (the kernel only decodes uv, position and tangent
  with them): a graph that reads no image still gets a 1x1 placeholder texture from `buildMaterialX`. The text goes into `ptShadingModulesWgsl`'s parts BEFORE the sampler (the wavefront takes `parts.slice(-1)` as the sampler). Every kernel without it is
  byte-identical (`node bench/size-snapshot.ts`; the `mtlx-*` / `wf-mtlx-*` files are new). A generated helper that is called but not declared (a missing `ctx.need`) only fails on the GPU: `bench/scenes/materialx.test.ts` checks it.
- MaterialX values are four lanes everywhere (TS `MtlxValue`, WGSL `vec4f`): a one-number nodedef default fills all lanes (`clamp.high` = 1 must be (1, 1, 1) for a colour), a scalar feeding a vector input is splatted, and only the lanes the type has are meaningful. Compare `dim(type)` lanes, never all four.
- A baked MaterialX material (approach a): a constant `base_weight` stays a record factor, so only a VARYING weight is folded into the colour texture (folding both applied it twice). Bake over the uv square [0, 1]^2 only: mesh uv must stay in that range. `bakeMtlxMaterial(m, { texels: false })` is the cheap plan (parameters, notes, texture sizes) the scene description is built from; the texels are lazy (`generator: 'lazy'`, `registerLazyTexture`).
- `standard_surface` defaults are not OpenPBR's (base 0.8, base colour 1, specular roughness 0.2, coat roughness 0.1, sheen roughness 0.3, thin-film IOR 1.5): a constant standard_surface scene equals its native `openpbr` twin only when the twin carries them (`mtlx-const-std-ref`). MaterialX 1.39 documents write multi-output names `x`/`y` (1.38: `outx`/`outy`); both are read. `copper` of the 1.38 examples writes a colour with spaces instead of commas: the number reader splits on both.
- MaterialX `position` / `normal` / `tangent` are the WORLD hit values in the kernel (V260): a procedural pattern on a translated instance is offset against MaterialX's object-space result. The TypeScript twin and the check page use the same convention, so they agree with each other.
- Group 2 binding table of the megakernel / passes (P5 merge; every constant lives next to its feature, grep `_BINDING`): 0-3 params / accumulation / counters etc. (the scene copy and its textures are group 1, not 2), 9 V-buffer, 10 layered albedo correction (`PT_LAYER_CORR_BINDING`), 11 ReSTIR final DI region (`PT_RESTIR_SHADE_BINDING`), 12 blue noise, 13 / 14 frame params / planes, 15 ReSTIR sharedHit (`PT_RESTIR_HIT_BINDING`),
  16 volume density texture, 17 volume brick majorant (`PT_VOLUME_BINDING` / `PT_VOLUME_MAJORANT_BINDING`), 18 spectral table (`PT_SPEC_BINDING`, was 15 on its branch), 19 ReSTIR GI final region (`PT_RESTIR_GI_SHADE_BINDING`, was 16 on its branch).
  MaterialX uses no binding of its own. ReSTIR passes module (separate group 2): 0 params, 1 G-buffer, 2 reservoirs, 3 hit, 4 GI reservoirs. Volumes, spectral and ReSTIR (DI or GI) refuse each other (`resolveIntegratorOptions`, test
  `integrator/p5-combinations.test.ts`) and volumes + spectral also run on the wavefront (V270-V272, last Traps; 16 / 17 bound in its intersect and shadow kernels, 18 in its shade kernel); ReSTIR GI runs on the wavefront too (V280); the numbers are unique anyway so a later lift of a refusal cannot collide. A new group-2 binding takes the next free number (20+).
- MaterialX x spectral works (the shade does `ptSpecMaterial(ptMtlxApply(...))`: the graph in RGB, then the uplift; `mtlx-uv-codegen` means agree to 0.3% with and without spectral, the constants stay per-pixel equal); MaterialX x volumes is untested.
- The P5 branches each added `volumes` / `spectral` / `restirGi` / `mtlx` to `ResolvedIntegratorOptions`: the default-options `toEqual` in `integrator-wgsl.test.ts` lists them all; a new option goes there and in `resolveIntegratorOptions`.
- ReSTIR GI on the wavefront (P5.6, V280): per-pixel comparison of a wavefront frame with the megakernel's needs `sharedHit: false` on BOTH (the megakernel's real-time preset adds `sharedHit`: V-buffer unorm16 barycentrics shift viewZ by 7e-5 and reservoir picks flip, so DI alone read 1e-1 on a diffuse plane); `wf-frame-check restir=unbiased|gi|giu` does it. The realtime preset's `materialLod: 'secondary'` is refused with GI (case `pbr-full` keeps the full material: adapter setting `materialLod: 'full'`). The GI shade binding is 19 (DI 11); a split scene copy then has 10 of 10 Apple storage buffers in the wavefront shade kernel, so counters / AOVs with GI need `packed`. The same region index serves DI and GI (`up.w` on the wavefront, `limits.w` on the megakernel): `ptRestirGiShadeWgsl(evalFn, base)`.
- zsh does not word-split an unquoted `$a` (`--args $a` arrives as ONE argument and the page silently ignores the second key): use `${=a}` or write the args out.

- Hash cache insert (pmndrs/pathtracer#1): a slot that reads non-zero is final during an update pass (eviction is its own dispatch), so a thread must take it if it holds its own key and never move past a slot that still reads empty after a failed `atomicCompareExchangeWeak`: refuse instead (`hashGridInsertWgsl`). SwiftShader does not expose this race (the pre-fix control in `--page hash-insert-check` reads 0 duplicates there); judge a change with the interleaving model in `bench/nrc/hash-grid.test.ts` and a run on a real GPU.
- WebNN in a cloud container (Chrome 157, Linux, `--enable-features=WebMachineLearningNeuralNetwork`): `navigator.ml` and plain `createTensor` / `writeTensor` / `dispatch` / `readTensor` work, but `createExportableTensor` fails with "Context is lost" for every context kind (device type gpu / cpu, or a GPUDevice), so no WebNN ↔ WebGPU interop runs there. The NRC WebNN replay also needs `shader-f16`, which SwiftShader lacks: run it on the Mac or Windows (`bench/results/NRC-WEBNN-SYNC.md`).
- Interval queries (P5.rc1, `interval.ts`, `interval-batch.ts`, docs/internal/design/split-rc-tracing.md): `rtClosestInterval` is `(t0, t1]` (the Split RC convention; `rtClosestIntervalLo` is `[t0, t1)`), exact on the f32 `t` the walk computes.
  **Update 2026-12-15:** bvh pads both sides already (tMax 0.1.1, tMin 0.1.2; npm 0.1.3), so "still culls 0.4% at tMin" is stale. Widening off, `rc-interval-check`: 0.1.1 = 31 tMin misses / 99 exact fails; bvh main = 0 / 10 (all `edges#92`, a nearer neighbour across a shared edge); pmndrs/bvh#32 = 0 / 0. Drop V290's widening after a bvh release with #32 (bump, rerun `rc-interval-check` + `size-snapshot`); any-hit intervals are boundary exact on bvh >= 0.1.2 (`visible_near_end` 0).
  bvh 0.1.0's slab test culled a hit at exactly `tMax` (12.9% of rays whose tMax is their own hit t; 0 since bvh 0.1.1) and still culls 0.4% at tMin, so the closest forms walk a widened range and cut back (V290: still needed on 0.1.1, 389 boundary failures without it); the any-hit forms
  (`rtVisibleInterval*`, output `visible`) are NOT boundary exact: use `distance` where a boundary hit matters. A bit-equality test between an interval's answer and the unbounded walk's needs the tie rule (two triangles at one
  `t` swap with the range): `sameOrTie` in `rc-interval-check`. The edge classification of V27 now lives in `bench/pages/trace-compare.ts` (trace-core imports it).
- `RtIntervalTracer`: the uniform is a dynamic-offset ring of 256 slots per `beginFrame()` (a repeat of the previous job takes `reuseParams: true`, no slot), results are probe-major and cell-minor, `probes[i].w` is the interval scale
  (0 skips the probe in place), a shaded kernel with the scene copy is 46.9 KB only because its module is minified (`minify` defaults true there). GPU `sin` / `cos` are 3.3e-5 off on Apple: `rtOctEqualAreaDecode` normalises, and a
  probe bundle's directions differ from the TypeScript twin's by that (0.1% of rays hit another triangle).
- A Python `s.replace(old, new)` where `old` came from `s[s.index(a):s.index(b)]` is the empty string when `b` occurs before `a`: it inserted `new` between every character and made a 19 MB file. `assert old and s.count(old) == 1` in every
  edit script (and keep the scripts in your own scratchpad subdirectory).
- Media and spectral on the wavefront (V270-V272, `node bench/runner/run.ts --page wf-p5-check [--args cases=... variants=plain,inline,batch,ordered,layers2,subgroup,sorted,refillsg spp=16 timing=1]`: megakernel vs wavefront per pixel in ONE page, one hold of the GPU lock; `matrix.ts` with many cells re-queues for the lock per cell behind other agents' multi-minute holds, so use the page for agreement). Media: free flight and interface skips live in the INTERSECT kernel (a loop around `rtClosest`, like the alpha-MASK loop), `hit.w` = 2 scatter event (distance in `hit.t`, `beta` already scaled), 3 dead path; the scatter vertex is a branch at the top of shade; the path state's section 4 holds `(stream, medium | skips << 16, 0, cone width)`; the shadow-ray record has a 4th vec4 `(start medium, ratio seed)`. The volume random stream protocol is shared by both schedulers and must change in both: a free flight draws from the path stream, an ESTIMATED shadow (grid or `shadowTracking: 'ratio'`) draws from its own stream forked by `ptVolFork()` when the ray is built (the path stream moves one step); the analytic shadow draws nothing. Never trace a shadow ray on the path's stream in either scheduler. `ptVolumeWgsl(v, parts)` hands out pieces: a kernel that includes `tables` must include `seedOf` too (`ptVolSeed` calls it); `ptVolTr` is the wrapper (fork + `ptVolTrCore`) only for estimated shadows, else it is the body, so a kernel names it with `ptVolumeRatioShadows`.
- Spectral on the wavefront: the shade kernel calls `ptSpecBegin(ptSample2D(pixelSeed, sampleIndex, 1u).x)` per shaded path (wavelengths are not state) and restores `ptSpecHero` from bit 30 of the depth word (the AOV bit; spectral refuses AOVs); shadow rays carry RGB (`ptSpecToRgb(beta * ld.contrib)`, linear, so per-add conversion equals the megakernel's one conversion); the shadow kernel has no spectral code. `materialLod: 'secondary'` with media or spectral throws on the wavefront (the reduced shade kernel has no scatter vertex / wavelengths).
- A per-pixel disagreement between two compiled kernels that grows with the path length (here `DispersionTest-notex`, #25) can be ONE value that differs by an ulp (a hero IOR) and is then amplified by discrete decisions: look for an expression two compilers may contract differently (`a + b / c`, `a - b * c`) before suspecting a special function. Fix it with an explicit `fma(...)` (fused everywhere); rounding the value to a grid does not help (the ulp still crosses a cell boundary now and then). `--page spectral-lambda-check` shows `atanh` itself is within 4 ulp.
- Checking a lock-step RNG protocol: the first run of media on the wavefront agreed with the megakernel to 7e-7 (grid and absorbing scenes bit-identical) in all refill modes. Judge a per-pixel check by the pixel's largest |difference| over its largest component (`relpx`), not per channel: the spectral XYZ -> RGB matrix cancels in a channel near zero (per channel 1.2e-4 where `relpx` is 6e-7). A scene whose paths amplify tiny differences (long dispersive glass: `DispersionTest-notex`, TASKS P5.s9) flips a few hundred pixels while the means agree to 2e-6: sweep the path limit (`dispersion-test-d2..d16`) and add controls (the megakernel built for the other scene packing against itself, `control=1`) before calling it a bug or noise; here the hero IOR differs between the two compiled kernels by more than an ulp (rounding it to 2^-16, 2^-12, 2^-9 or the hero wavelength to 1/16 nm did not absorb it), cause open.
- BVH4 is the default (D42, 2026-12-14): `RT_DEFAULT_NODE_FORMAT` (`packages/raytracer/src/trace/modules.ts`) feeds `buildGpuScene` and `sceneFormatOf`. A scene built straight with bvh's `buildTraceScene` WITHOUT `nodeFormat` is still `quantized` (bvh's own default), so give the kernel `sceneFormatOf(trace)` (reads the buffers) rather than `format: {}`, or `setScene` throws a mismatch. bvh's counted walk (`countWalk`) has no bvh4 walk: pin `nodeFormat: 'quantized'` for it (kernel-variants and the adapter do). Tests that compare a module's declared names with `traceModuleWgsl({})` must pass `{ nodeFormat: 'bvh4', wideDecode: 'folded' }`. 36 of 595 size-snapshot kernels cross 50,000 bytes with it; the before snapshot is the same tree with the constant set to `'quantized'` (no second checkout needed).
- Wide BVH (X1.i, bvh 0.1.0 experimental): a scene is assembled with `buildTraceScene({ nodeFormat: 'bvh4' | 'cwbvh8' })` (`SceneTrees.create({ nodeFormat })`) and the kernel must be compiled for the
  same format (`sceneFormatOf(trace)` / `format` of `PtMegakernel` / `PtWavefront` / `RtBatchTracer`; `setScene` throws on a mismatch). Wide formats default to `wideDecode: 'folded'` here (bvh's own default is `exact`).
  The wide walk is ~4-5 KB more WGSL than the binary one (plain megakernel 40.7 -> 44.9-46.1 KB) and has six loops, literal-bound by bvh itself since 0.1.1 (was our `rtBoundWalkLoops`), but only the binary one was ever
  timed on D3D12. Page args: `pt_bvh`, `pt_bvh_decode`, `pt_bvh_walk` (competitor), `nodeFormat` / `wideDecode` / `wideWalk` (trace-timing), `formats=` / `treesFormat=` (trace-core). A hit on a CWBVH scene may name another
  one of two duplicate triangles (it reorders triangles), so Sponza images differ in ~0.15% of values from the binary scene's: judge it with trace-core's classification, not `cmp`.
- Validating wide trees (P1.13, `trace/validate.ts`): compare DECODED planes, not bytes. A zero-extent parent (a flat wall in a merged Sponza group) gets plane scale 2^-126 and a child min byte 255 over a max byte 0 (bvh4 and cwbvh8), which decode to the same plane; a byte test flagged every Sponza wide scene. bvh does not export the BVH4 / CWBVH word layouts (only `.d.ts` comments), so `validate.ts` repeats them: re-check it against `wide-nodes.d.ts` on a bvh bump (`bench/scenes/trace-validate.test.ts` runs Sponza in all four formats).
- Walk trip counter (`walkTripBudget`, P1.13): it rewrites bvh's `bvhStep` loop head by text and throws if the head changes (bvh bump): a guard that vanished silently would be worse than none. A corrupt-tree check page must keep the budget small (`trip-check budget=512`): at the default 2^32 bound a cyclic tree is the hung dispatch the guard exists to prevent.
- Trip log in the integrators (P1.13a, `integrator.walkTripBudget`, `integrator/trip-log.ts`): the log words start at ZERO with the id kept inverted (`0xffffffff - id`, `atomicMax`), the wavefront keeps them in the counter buffer's tail (words 8-11) so no kernel gets a binding, and a kernel with early `return`s gets its flush through a `nameBody` wrapper (a flush before a `return` would skip the other exits). A check page that makes a cyclic tree must use a mesh with 3+ nodes (`trip-corrupt.ts` looks in `meshes` and `mergedGroups`: `mergeStaticInstances` moves the nodes into a merged group) and a tiny film: `trip-kernel-check` runs 16x16 at budget 512.
- bvh 0.1.0's closest-hit walk takes the right child first when two boxes tie unless the ray starts inside both (+24 bytes per walk kernel; 4-12 pixel values change on cornell / sponza-white): a before / after image `cmp` across the
  bvh bump is not byte-identical, and the kernel texts differ by that one line. `node bench/size-snapshot.ts` writes the `bvh4*` / `cwbvh8*` wide kernels too.
- A/B of two bvh versions without touching the lockfile: point `packages/raytracer/node_modules/@pmndrs/bvh` and `bench/node_modules/@pmndrs/bvh` at the other version's `node_modules/.pnpm/@pmndrs+bvh@<v>_three@<v>/node_modules/@pmndrs/bvh` (still in the store after `pnpm update`), run the pages, link back. A bvh bump changes every walk kernel's text: `node bench/size-snapshot.ts` before / after, and the size caps in `integrator-wgsl.test.ts` may need a few dozen bytes.
- `bench/pages/*.html` is needed for every new page (a copy of scene-copy.html with the name changed), or the runner says "No such page".
- GPU mips (X5, D34): GPU mips are the DEFAULT: `TextureOptions.mips` is `'gpu'` unless set, so `buildSceneTextures` / `buildSceneCopy` keep level 0 only (`sampleSceneTexture` throws above it; the scene hash covers level 0 only) and `uploadSceneCopy`
  creates (once per device, `rtMipGenerator(device)`) a `Downsampler` from `@pmndrs/downsampler/webgpu` (now a dependency of `packages/raytracer`) and adds RENDER_ATTACHMENT (+ STORAGE_BINDING for unorm) to the texture arrays. Anything that
  samples the CPU twin above level 0 (oracle pages / tests) must build with `mips: 'cpu'` (texture-check builds a second, CPU copy as its twin); the adapter setting `pt_mips=cpu` is the old path. Images only differ where a real texture is read at level > 0
  (`textureLod: 'cone'`): the default `textureLod` 0 never samples a mip, so most A/Bs of the two are bit-identical (tex-checker's 0/255 checker boxes are exact in both chains too): use MetalRoughSpheres to see a difference. The Downsampler's own device wants
  `requiredFeatures(adapter)` / `requiredLimits(adapter)` for six levels per dispatch; with the default limits it does fewer per dispatch, same result. sRGB chains take its render or buffer path (same bits).
- Bindless (P1.4c2, `TextureOptions.binding: 'table'`): Chrome 160 Canary on the M5 lists `chromium-experimental-sampling-resource-table` (caps tier 3; `--chrome "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary"`),
  but Metal fails any COMPUTE pass that sets a table (internal error, device lost). RENDER passes work on Metal: there the table goes in the pass DESCRIPTOR (`beginRenderPass({ resourceTable })`; a render pass
  encoder has no `setResourceTable`, by the proposal's design). `bindless-check check=fragment` uses that to test divergent indices on the real M5 GPU: correct, bit-identical to arrays. SwiftShader
  (`PT_CHROME_FLAGS="--use-webgpu-adapter=swiftshader --enable-unsafe-swiftshader"`, `--allow-software`) runs the compute path but takes the table index
  from lane 0 of each 4-wide subgroup even when that lane has exited: only coherent lookups are right there (a SwiftShader / Dawn-Vulkan bug: the proposal puts no uniformity rule on the index, the implementation must emit `NonUniform`), a textured megakernel reads 25-72% dark, and an out-of-range index from a dead lane sometimes kills the instance ("A valid external
  Instance reference no longer exists"; two table megakernels in one page always did: render each binding in its own run with `upload=1` and `cmp` the PFMs). API facts: `device.createResourceTable({ size })`, `table.insert(view | sampler)` returns
  the index, `pass.setResourceTable(table)`, WGSL `enable chromium_experimental_resource_table;` + `getResource<T>(i)` / `hasResource<T>(i)`; an explicit pipeline layout needs `usesResourceTable: true` (validation error otherwise); a 1-layer texture's default view is
  `2d`, and `getResource<texture_2d_array<f32>>` of it silently returns a default (black) texture: insert `createView({ dimension: '2d-array' })`. A wrong type never errors, so test every new `getResource` against a CPU twin.
- Windows WebNN (Chrome 157, ONNX Runtime + DirectML): a `gemm` without the bias `c` followed by `relu` fails `MLGraphBuilder.build` with only "Failed to create session"; Chrome's log
  (`--enable-logging --v=1`, `chrome_debug.log` in the profile) says `DmlFusedGemm ... has input size 2 not in range [min=3, max=3]`. Pass a zero `c` (`webnn-replay.ts` `gemmC=zero`, the Windows default).
  `createContext({ deviceType: 'npu' })` succeeds on a laptop with no NPU and runs the graph: a working NPU context proves nothing about placement.
- Another project's agents (webgpu-ddgi) time on the same RTX laptop behind `$TEMP\ddgi-gpu-bench.lock`, which our `/tmp/rt-gpu.lock` does not see. Wrap timed runs in
  `node <webgpu-ddgi>/tools/reference/bench-lock.ts run --what "<job>" -- <command>` (it waits for the lock, cools below 70 °C, logs SM clocks and prints a VALID/INVALID verdict). Check `Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage'`
  for a foreign process before trusting a run: an open render-loop page in the maintainer's Chrome held 80–96% of the GPU through the first Phase 15 runs (hot, INVALID).
  The ddgi agents hand the lock to each other back to back, so a queued job can wait 30+ minutes.
- `ScalarReduction` (downsampler) with `load` / `finish` hooks: group 1 is the tool's (`reduction.bindGroupLayouts[1]`), `encode(encoder, { width, height, bindGroup })` records both dispatches in their own passes; the
  `finish` output buffer may be the tonemap uniform when it has STORAGE | UNIFORM usage (separate passes). The texel count (`weight`) is exact at odd sizes.
- Docs and examples site (S, 2026-11-20): `docs/*.mdx` is the public pmndrs/docs site; internal notes live in `docs/internal/`. The docs CLI builds plain
  `.md` too (as pages and `/md/` exports; `nrc-diverges.md` even fails to compile as MDX), so `scripts/build-site.mjs --docs` builds a copy of `docs/` without
  `internal/` (`dist/.docs-src`): never point the CLI or pmndrs' reusable workflow at `docs/` itself. `examples/catalog.ts` is the one list the gallery, the injected nav, the Vite inputs and `docs/getting-started/examples.mdx` read: after
  editing it run `node scripts/build-site.mjs` (CI runs `--check` and fails on a stale page). Example pages never import the nav: `examples/vite.config.ts`
  injects it (and `bench/hero/build-pages.mjs` for the Classroom, `HERO_OUT`). `?offscreen=1` draws to a texture: use it for headless checks
  (`globalThis.__progressive.readImage()` reads the image). SwiftShader needs minutes for 256 spp at 640x360; check images at 320x200.
- The glTF reader, OpenPBR mapping and scene grouping live in `packages/raytracer/src/gltf/` (public `loadGltf`); `bench/scenes/gltf-*.ts` and `openpbr.ts`
  wrap them (file I/O, reference class, `SceneDesc` shapes). A mapping change goes in the package, and the Tier 1 goldens test it (download the models with
  `node bench/assets/fetch.ts` or 18 golden tests skip). Never pass a texture field as `undefined` to `createMaterial` (`roughnessMetalTexture: undefined`
  throws): spread it in conditionally. `bench/scenes/tangents.test.ts` fails without `bench/assets/generated/env-sky-512x256.pfm` (`node bench/scenes/tier0/generate-assets.ts`).
- Compressed glTF (S8, `packages/raytracer/src/gltf/decompress.ts`, `bench/scenes/gltf-decoders.ts`): decoders are options (`decoders: { draco, meshopt, ktx2, webp }`), never package dependencies, and `gltfDecompress` is
  synchronous once they are initialised (the bench's `readGltfFile` is sync, so `gltf-decoders.ts` awaits their start-up at import). Traps: three's `basis_transcoder.js` is a plain script that exports nothing under ESM:
  evaluate it with `new Function('require', '__dirname', code + 'return BASIS')`; a missing `__dirname` surfaces as Node's misleading `ERR_AMBIGUOUS_MODULE_SYNTAX`. Compressors do not preserve vertex or triangle order (Draco
  drops degenerate faces and unused vertices, meshopt's index codec rotates triangles), so compare against the plain twin as an unordered triangle set (`gltf-decoders-compare.ts`: best partner, not first fit, or
  neighbouring small triangles pair wrongly); some Khronos variants were also welded or simplified by their exporter (CarConcept's Draco file has 13,165 fewer triangles, BrainStem's meshopt file merges materials), so
  compare equal-count groups or one flattened set. `MeshoptEncoder.encodeFilterOct` reads xyzw (4 floats per vector) whatever the stride. A fixture-free test encodes with the same libraries' encoders.

- pmndrs/docs sorts every page by its frontmatter `nav` across the whole site and groups the sidebar in that order (ties: folder order, alphabetical): each section keeps its own range
  (getting-started 0-9, concepts 10-19, raytracer 20-29, pathtracer 30-39). The sidebar label is the folder name.
- Tweakpane 4 needs `@tweakpane/core` installed next to it for its types (`Pane` has no `addFolder` otherwise).
- Examples that call `scenePicker` must not read the returned `picker` inside the callbacks they pass to it: it calls `onScene` and `onCamera` before it returns
  (`Cannot access 'v' before initialization` in the built bundle). Headless checks of an example: serve `examples/dist`, open `<page>/?offscreen=1&scene=Cornell%20box`
  (the Cornell box needs no network), wait for `globalThis.__progressive.samples`, then `readImage()`; the Ray tracer examples expose the same through `exposeForChecks`.
  The `rtOffsetOrigin` / `rtSideNormal` helpers exist only in a module built with `shade`: a kernel without it declares its own.
- WGSL `select(a, b, cond)` evaluates BOTH arms: `select(0.0, rtCascadeEnd(n - 1u, ..), n > 0u)` called the loop with `n - 1u` = 2^32 - 1 at n = 0 and hung the GPU (found by the
  intervals example, 2026-11-20; `interval.test.ts` now forbids a looping helper inside `select`). Guard any call that loops, divides or indexes with an `if`, never with `select`.
- Example smoke / thumbnails (S7): `node scripts/examples-smoke.mjs [--only a,b] [--thumbs] [--gpu] [--url <server>]` opens every catalog example with `?offscreen=1` and the entry's
  `check.query` on its DEFAULT scene (AO once passed on the Cornell box and failed on every textured model: `materials: false` with a texture layout throws), waits for `__progressive.samples` / `__realtime.frames` (`check.samples`), and reads the
  canvas back through `__exampleTarget` (the offscreen texture the template exposes). A new example passes only if it publishes one of those globals (`ProgressiveRenderer` and `exposeForChecks` do;
  a page that draws nothing sets `check: { image: false }`). The gallery finds `examples/<path>/thumb.webp` through `import.meta.glob` (a plain `src` path would not be copied by Vite). The script's
  stdout is per example: do not pipe it through `tail` in a background run (nothing shows until the end).
- Built-in blue noise (S10): `loadBlueNoise()` reads `packages/raytracer/src/noise/builtin/<name>.ts` (base64 of the committed PNG, `png: string` so the .d.ts stays 200 B, not 105 KB). After regenerating the PNGs run `node scripts/embed-bluenoise.mjs`; `bluenoise-builtin.test.ts` fails on drift. `mode: 'realtime'` now always selects the `bluenoise` sampler and `create` loads the default texture, so a test that wants Owen-Sobol in real-time mode sets `integrator.sampler` explicitly.
- Building pmndrs/denoiser (yarn 4 via corepack) in a cloud session: repo.yarnpkg.com is blocked, so set `COREPACK_NPM_REGISTRY=https://registry.npmjs.org COREPACK_ENABLE_DOWNLOAD_PROMPT=0`
  (corepack then fetches yarn from npm), `yarn install --immutable`, `yarn workspaces foreach -R --topological-dev --from denoiser run build`, `npm pack` in `packages/denoiser`. To try an unpublished build
  in the examples, add `overrides: { "@pathtracer/examples>denoiser": "file:<tgz>" }` to `pnpm-workspace.yaml`, `pnpm install`, and restore both `pnpm-workspace.yaml` and `pnpm-lock.yaml` before committing.
  npm `denoiser` 2.0.0 (published 2026-11-25) has `denoiser/realtime`; anything older (0.0.x) is the 2024 TFJS line without it.
- Publishing (`@pmndrs/raytracer`, `@pmndrs/pathtracer`): in the workspace `exports` point at `src/*.ts`; `publishConfig.exports` swaps them to `dist/` (built by each package's
  `tsconfig.build.json`, `rewriteRelativeImportExtensions`) only in the packed tarball. Always publish with `pnpm` (`pnpm release`, or `pnpm -r publish`): `npm publish` ignores the
  swap and ships `workspace:^` literally. `pnpm -r publish` skips versions already on npm, so CI (`.github/workflows/publish.yml`, trusted publishing) releases on a version bump.
  CI installs only the two packages (`--filter`): bench's `link:` siblings do not exist there. Check a release with `pnpm pack` + a clean consumer install before bumping.
- `@pmndrs/pathtracer/mlp` (issues #65 / #75): `packages/mlp` stays private; the pathtracer build runs a second `tsc -p tsconfig.mlp.build.json` (rootDir `../mlp/src`, outDir `dist/mlp`) and the workspace subpath is `src/mlp.ts` re-exporting `../../mlp/src/index.ts`. `src/mlp.ts` must stay in `tsconfig.build.json`'s `exclude` (else tsc emits `.js` and `.d.ts` into `packages/mlp/src`). The mlp tsconfig lives in `packages/pathtracer` so `@webgpu/types` resolves in CI's two-package install. `nnEncodeNrc` is a WGSL function (emitted by `nrcEncodingWgsl`), not a TS export. A consumer needs TypeScript 5 with `@webgpu/types`: TS 7's `lib.dom` already declares WebGPU and clashes with it unless `lib` omits DOM.
- Cloud regime (P5.v13-v18, `bench/scenes/volumes/clouds.ts`, docs/internal/CLOUDS-HANDOFF.md): the uniform-cosine single-scatter quadrature `slabSingleScatter` is
  1% off at HG g 0.85 and 28% at 0.99 (its 0.017-wide cosine bins miss the forward peak; even `vol-slab-single`'s expected 0.849100 is 5e-5 low, 0.849144): use
  `slabSingleScatterPhase` (analytic depth integral, angles warped around the forward peak) for any g above ~0.5 or any droplet phase.
- Approximate Mie (Jendersie and d'Eon 2023): the constants 0.428934 (gD) and 0.665888 (wD) are INSIDE the exponent (supplemental Eqs. 8, 10; Cycles agrees). The clouds
  repo's notes and runtime had them outside (reported back in the handoff). The PDFs at research.nvidia.com/labs/rtr/approximate-mie/ fetch fine; read them with
  `pdftotext -layout` (WebFetch returns compressed bytes). The large-particle fit is valid for 5-50 um only (`ptMieFit` throws outside).
- A large ground quad near the world origin self-intersects (V302, FIXED by the per-hit position error bound): a ray leaving a point near the origin of a 2 km triangle starts ~1.5e-5 m above it, below
  that triangle's own test precision (~1e-4 m); the default quantized BVH nodes (boxes rounded out by a grid step) expose it (f32 nodes hide it for an axis-aligned plane): the ground under an opaque box read
  100x pbrt's sky light, with no media in the scene. `rtSurface` now returns `positionError` (pbrt-v4 bound, collapsed to its LARGEST AXIS: a flat plane's per-axis error along its normal is 0 yet the next
  ray's test errs by the triangle's extent, so a per-axis pbrt offset `|n| . err` changed nothing: 0.0129 stayed 0.0129 even at x1000) and `ptOffsetOriginErr` offsets by it before the ulp step. Only when positions are
  decoded from vertices (`positions: 'barycentric'`, the default); `positions: 'ray'`, the G-buffer positions of ReSTIR's init / temporal / spatial passes (`g.p`) and light sample end points keep the ulp offset alone.
  An interface skip (medium boundary) does not use the bound, and the free flight after it starts at the true crossing (`volBack`), so no offset skips medium. Check any new big-plane scene against pbrt / Mitsuba.
- `volumes.outputs` (orders 0-1, primary transmittance, second moment, first-scatter distance) live in the accumulator tail; z = seed difference / standard error has a
  spread of ~0.7, not 1, because of heavy tails (a firefly inflates both): judge the standard error by mean(diff^2) / mean(se_a^2 + se_b^2) (1.005 PCG, 0.93-1.006 Owen-Sobol).
  The order-0-1 plane equals a `maxDepth` 1 render of the same seed per pixel, bit for bit. Grid + brick + outputs is 50.5 KB, + two-lobe phase 51.5 KB.
- Matrix runs under one `--name` with different `--extra` args can return bit-identical numbers when the extra changes nothing the image depends on (here: f32 BVH
  nodes made every order >= 2 contribution exactly zero, so the image equalled the maxDepth 1 one): that is a result, not a cached cell. Check `run.json` args.
- Volumes plan V1-V6 (docs/internal/design/volumes-plan.md): most new media options are opt-in and keep every default kernel byte-identical; check with `node bench/size-snapshot.ts <dir>` and `diff -rq` against a snapshot taken at the round's start. Several agents edit `volume-wgsl.ts` / `volume.ts` / the bench adapter at once: commit their work together when hunks interleave (git add -p is not available). `PtMegakernel.renderUntil` continues the accumulator (reset + setSeed first); its `meanRelSe` is a statistical error (independent pixels), not a bias bound. Telescoping transmittance estimates are SIGNED (alive tests use abs()). Residual and telescoping shadow tracking lost at equal time on our clouds: the shadow transmittance is not their dominant noise.
- The walk-only wavefront intersect module has no `rtHash32` (it lives in the Owen-Sobol sampler text): a kernel that needs `ptPixelSeed` there carries its own copy (`ptwfVoHash`, V5.2). `vol-lamp-fog` has a camera-jitter singularity at the lamp's silhouette (one pixel can hold most of the error): measure noise outside a mask around the lamp. The `vol-cornell-smoke` Mitsuba / pbrt PFMs are not in this checkout (sidecars only).
- `bench/runner/run.ts` queues for the shared GPU lock behind other agents' runs (one held it over an hour on 2026-11-22): small correctness-only pages may pass `--no-lock`; never quote timings from such a run. Brief agents with a per-run GPU time cap (e.g. 5 minutes) so one A/B cannot block the rest.
- A camera inside a medium boundary must start in that medium: set `volumes.cameraMedium` (or compute it with `ptDetectCameraMedium`). Without it camera rays start in vacuum and the medium in front of the camera is missing (the first fog example rendered black single-scatter fog that way). The bench fills it in when a SceneDesc leaves it unset; library callers do not get that.
- A `pgrep -f <pattern>` wait loop whose own command line contains the pattern never exits (it matches itself): use the `[x]yz` bracket trick or wait on a pid. A background command piped through `tail` shows nothing in its task output until it ends: redirect to a log and read that.
- Media radiance produced during free flight (emission, V4.6) is computed in the wavefront INTERSECT kernel (shade never sees the flight), so that kernel then binds the accumulator: 10 of the 10 Apple storage buffers with a split scene copy (packed is fine). A coloured medium `Le` goes through pbrt's illuminant uplift (grey is exact).
- Wavefront tiles (P3.5, `tiles`): a slab is a full-width row range, its accumulator a sub-range BINDING of the film accumulator, so its first row must put the byte offset on `minStorageBufferOffsetAlignment` (`ptwfTileRowStep`: 16 rows at width 253, 1 at 3840; the planner rounds, so the reported `rows` can differ from the request). One sample pass writes `tiles x (maxDepth + 2)` params records (`recordsPerPass`). The slab's film row rides in `origin.w` and the film height in `right.w` as exact f32s (a u32 bit pattern in a vec4f lane is a denormal); a new kernel site that turns `path` into a pixel (seed, ndc, blue noise, cone) must go through `fyOf` / `filmH` in `wavefront-wgsl.ts`. This Mac's Chrome reports a binding limit above 506 MiB, so a 4K film is ONE slab by default there: test slabs with `tiles: { rows }` or `{ maxPaths }` (`wf-tile-check film=3840x2160 tiles=272`).
- Wavefront params ring (plain scheduler): one record per depth iteration, all written with `queue.writeBuffer` BEFORE the caller submits the encoder, so a ring that wraps inside one sample pass keeps only the last records (it rendered black at maxDepth >= 4095). `PtWavefront.ensureRing` grows the ring (256 B per slot, recreated once, bind groups rebuilt) to `ptwfRecordsPerSample(iterDepth)` past `PTWF_PARAM_SLOTS` (4096); deep samples take 1 pass per `encode`. Do not "fix" a wrap by chunking submits. `iterDepth` = `maxDepth` + `maxVolumeDepth` with `volumes.separateDepth`. Refill mode reuses 4 records.
- Medium stack (V6.2): with `volumes.mediumStack` the integrators' `medIn` / `medOut` are STACK words, not medium ids: feeding them to `ptVolMedium` is wrong (use `ptVolTop`). An albedo-1 furnace cannot tell nesting rules apart (1.0 either way): test nesting with absorbers. Delta tracking through an absorber is Bernoulli-noisy: judge its closed forms at 1024 spp, not 64.
- Browser `.vdb` loading (V3.4): `bench/scenes/volumes/vdb-worker.ts` imports `parseVdb` from `@pmndrs/vdb/tools` (a bench dependency since VDB-P1.11; the `/@fs/` sibling plumbing, `webVdbRoot()` and `__BENCH_WEBVDB__` are gone); the conversion is `vdb-convert.ts`, shared with Node. The page fetches the sample from `bench/assets/downloads/vdb-samples/smoke.vdb` (`node bench/assets/fetch.ts --only vdb-smoke-sample`). Check: `node bench/runner/run.ts --page vdb-browser --no-lock --args expect=<sha256 of the Node .f32>`.
- `vdb-grid.ts` imports `parseVdb` from `@pmndrs/vdb/tools` (VDB-P1.11; no `WEBVDB_DIR`, no sibling path; its default input is the downloaded `smoke.vdb`, `VDB_SMOKE` overrides; the WDAS and bunny `.vdb` are passed as arguments). `convertVdbFile` reads all three voxel sizes (`source.voxelSizeXYZ`); the scenes' hard-coded boxes assume the cubic voxels their samples have. Pick sigma_t from the column optical depth of the dense file (the bunny cloud needed sigma_t 6 for tau ~50, the WDAS cloud 0.22); a background `until grep -q real` wait never fires under zsh `time` (prints `total`).
- March strata (V7.1, `volumes.marchSamples`): the forced / equiangular generators take the stratum count as a parameter and emit the OLD text for N = 1, so no default kernel moves (`node bench/size-snapshot.ts`, 327 files, `diff -rq` empty); the snapshot has no march variant. Judge N on a scene where one segment sample is the noise (`vol-lamp-fog`), not on `vol-cornell-fog` (multiple scattering dominates, N 4-16 is flat). The relMSE floor of a lamp-fog image (~4e-4) is the directly seen lamp, so a reference made of the default estimator at 8192 spp is NOT the limit there; `vol-thin-fog-sun` references made of the default estimator have their own noise as the floor (1e-3 at 8192 spp). `matrix.ts` writes `pt-megakernel__<scene>[__spp<N>].pfm` under `bench/results/incoming/<run>/1-run/` and `reports/<name>/runs.json` names the run directory; it also appends to the tracked `bench/results/competitor.csv` (do not commit that).
- `render-until-check match=1` (V2.5): `max=` also caps the allocator's per-pixel budget (a tight `max=64` makes the allocation degenerate and worse than uniform), and the page's initial uniform `renderUntil` runs to the target too (~30 s on the g85 sphere). Pick a pixel target the scene can reach: `vol-cl-cloud256` p99 0.05 is unreachable, 0.15 works.
- `scripts/examples-smoke.mjs` under Playwright's bundled Chromium fails every volume example (`enable subgroups`: expected extension). Use real Chrome: `CHROME_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" PLAYWRIGHT_MODULE=<a checkout's node_modules/playwright> node scripts/examples-smoke.mjs --gpu --port <free> --only cloud,fog,volumes` (this repo has no playwright in node_modules; port 5320 is often taken).
- Brick minima are 0 for every 8^3 brick whose 9^3 trilinear support touches the grid border (needs index 8c + 8 <= n - 1): a grid under ~18 voxels per axis has no interior brick, so the minorant options (residual, telescoping, decomposition) equal the plain walk there. `vol-grid-slab` is such a grid; test them on `vol-grid-slab-inner`. On these small grids `pt_seed` barely moves the volume-stream noise: judge with the outputs' standard error, not seed spread.
- Position offsets (V1.7, V341): ReSTIR G-buffer positions, ReSTIR light end points and `positions: 'ray'` surfaces use the scene-wide bound `ptOffsetOriginScene`; megakernel / wavefront NEE light end points still use the bare ulp offset. Never name a pruned helper's type (e.g. `RtSceneInfo`) in a comment inside minified-kernel template text: it keeps the declaration alive and renames every kernel.
- `vol-cornell-smoke`'s cube bottom is coplanar with the floor: a ray from a scatter point hits both at the same t within an ulp and the winner follows the last bit of the point (compiler contraction), so ANY two differently compiled kernels (AOV or not, wavefront frame or not) flip ~0.1% of pixels by up to 0.8. Use `vol-cornell-smoke-lift` (cube 1 mm up) for per-pixel agreement and check `wf-p5-check` `vs:` (megakernel vs megakernel) before blaming a port.
- Wavefront frame + media (V5.1d): flight emission before the first vertex is computed in the INTERSECT kernel, but the depth-0 shade OVERWRITES planes 0-6, so intersect stashes it in plane 6 and shade folds it in (`fPrior`); the first-bounce distance rides in hit-record lane `ptwfHit[2n].w` (interface skips happen before shade sees the hit). In `realtime-pipeline` a lamp scene's whole-image final relBias is the lamp: pass `emitThreshold=8` and read `_rest`.
- `trace-core` flake (X-trace-core, issue #29): ~15% of runs fail with `inlineMismatch` = `coneMismatch` / `surfaceMismatch` on `bvh4-single-instanced` only. Cause: Tint -> Metal compiles the bvh4 `wideWalk: 'single'` walk (a `for` loop with a nested `for`, two copies in one kernel: closest + any-hit, or closest twice) wrongly on the M5 Pro; SwiftShader and every other walk are clean. Not our code, not fixed in the page (the bvh walk is npm): `--args ... formats=bvh4-single-instanced inline=nosurface inlineRepeat=8` reproduces, `tweak=loops` (page-only WGSL text change, `loop {`) clears it (0 of 60 default runs vs 3 of 20). Treat a failure on that format as the known bug (the page prints a hint); anything else is real. Suggested bvh patch and the evidence: docs/internal/issue-29-single-walk-metal.md.
- Pairwise estimator A/B pages: give each case its OWN seeds. Shared seeds across estimator cases correlate them (chi 0.04-0.3) and produced z 2.2 between two unbiased estimators (`vol-forced-grid-check`, `indep=1` default). A heavy-tailed plain estimator (a lamp in thin fog) reads 5% low at 256 spp (z -4.5) against an unbiased one: judge it against plain at >= 32k spp.
- VSPG (`volumes.guiding: 'vspg'`) helps only thin or direct-light-dominated media (fog under a lamp or sun: 2.3-4.2x at equal spp); on thick or grid media it is 0.83-1.07x and costs 1-17% time. It throws for height media and brick-majorant grids. Mean checks need seeds: 8 seeds on `vol-grid-cloud` gave a false z 3.8 (40 seeds: 1.8).
- A ReSTIR bias scan must be compared against the SAME scene and film WITHOUT the feature under test: `many-lights-64` at 128^2 already reads -0.09% (M = 8) / -0.23% (M = 1) in unbiased mode (P4.2x); `biasscan m=1` exposes it.
- ReSTIR + media (V5.4): a medium boundary in front of the camera means the G-buffer pass must skip interface surfaces, or the target is built on the fog box and the shade can never use the reservoir.
- `kernel-compile set=wavefront` (V1.8) varies every standalone `1.0` per compile to defeat the shader cache; the integer-only `*-args` kernels have none and fall back to a comment nonce
  (cache answer, ~0.7 ms, listed in `notes.commentNonce`). Competitor-page renders under ~0.1 s (thin media at 256 spp) time as noise (ratios 0.87-1.48): give each timed render >= 1 s.
- Estimator call sites (V7.3): calling the same WGSL estimator function from TWO places in the kernel (an `if (late) acc += f(...) else radiance += f(...)`) compiled two inlined copies whose float code differed, which flipped a few edge samples (+8% on 4-44 values of a 128x128 order-0-1 plane; only with the equiangular march loop: the loop with `continue` is the suspected cause, not bisected). Call it ONCE into a `let` and route the value. Test an order plane against its `maxDepth` 1 render per pixel (`cmp`): a mean-level check would not have seen it.
- Split-denoise bench (V7.3): a relMSE against a finite-spp own reference has the reference's noise as a floor (about raw relMSE x spp / reference spp): at 1024 spp against 8192 it is 1.7e-4 here, the size of a good denoiser's error, so a crossover to raw cannot be read there; subtract the floor or render a bigger reference. OIDN on a difference image (orders 2+) needs it clamped at 0 (`max(beauty - order01, 0)`: ~half the values are negative noise at low spp) and still loses to OIDN on the beauty at <= 16 spp on Cornell fog. In zsh `set -- $c` does not split a string: run loops in `bash -c`/a script file. Do not start two copies of a batch script that share `*.dir` scratch files (the runs overwrite each other's pointers).
- The real-time chain's camera has fixed clip planes (`PIPE_NEAR` / `PIPE_FAR` = 0.05 / 200, `bench/realtime/chain-math.ts`) and the Denoiser's SVGF outputs 0 for viewZ beyond `far` (it reads as sky), while the composite only falls back to raw where the primary ray MISSED: a scene larger than 200 m from the camera (the WDAS cloud, camera at ~1250) silently loses everything but the emission plane (-29%) and no SVGF option changes a digit. `RealtimePipelineSession` now sets `far` from the scene bounds; a page that builds a `PipelineArm` itself must pass `near` / `far`. When every denoiser setting gives bit-identical output, check the guides (sky mask) before the filter.
- Windows: the main checkout (not only worktrees) gets a `bench/node_modules/denoiser` junction from the Mac `link:` path
  (`pmndrs/Denoiser/...`), which does not exist here: typecheck fails in `oidn.ts`. Re-point it (local only, never commit):
  `New-Item -ItemType Junction bench/node_modules/denoiser -Target <pmndrs/denoiser/denoiser/packages/denoiser>`; `pnpm install` recreates the broken one. (The upscaler is on npm since 0.6.0.)
- Windows: the CWBVH8 ANY-HIT walk is 2.4-3x slower than the binary one in Chrome / D3D12 on the RTX 3060 (closest-hit is fine; bvh4 is fine), and 1.25x FASTER on dawn.node Vulkan on the same GPU;
  `disable_robustness` and `d3d12_dont_use_shader_model_66_or_higher` do not change it (TASKS X1.i). Judge any wide-BVH default on D3D12 by shadow / AO rays, not primary rays.
- Windows: `downsampler-check` needs `--timeout 900000` here (part B builds 24 textures of 2048^2 on the CPU: > 60 s on a busy i9-11900H); `big=0` takes ~25 s.
- Windows: dawn.node ships `dist/<platform>/dawn.node` for every platform: copy `vulkan-1.dll` into `dist/win32-x64/` (a `Get-ChildItem -Filter dawn.node | Select -First 1` finds `darwin-universal`).
- Windows: no Mitsuba or pbrt reference PFMs on this machine (only their `.json`), and no LLVM, so Mitsuba's `llvm_ad_rgb` (the reference variant) does not run without installing LLVM;
  `baseline.ts` needs `mitsuba3-llvm_ad_rgb-4096spp.pfm` and takes its noise floor from the pbrt one. Copy `bench/references/**` from the Mac before W13's analysis.
- A check page that compiles layered WGSL with `layout: 'auto'` and binds only its own group 0 breaks under D32's `albedoCorrection: 'texture'` default (the table is
  `@group(2) @binding(10)`): the dispatch fails ("No bind group set at group index 2") and the read-back is garbage that looks like flag mismatches. Use
  `layerCorrectionGroup(device, pipeline, code)` from `bench/pages/layer-corr-bind.ts` (resolve it before encoding, it waits on an error scope).
- A same-t hit on ANOTHER INSTANCE with both hits interior is a legitimate tie when the two faces coincide (Cornell: box bottom on the floor); a walk's child order
  (range, platform) decides which is named. Interval / walk checks classify it with `EdgeIndex.coplanarWorld` (`bench/pages/trace-compare.ts`).
- Windows: `vol-vdb-smoke` needs no files from the Mac: `pnpm install`, `node bench/assets/fetch.ts --only vdb-smoke-sample`, `node bench/scenes/volumes/vdb-grid.ts`, `node bench/scenes/volumes/vdb-nanovdb-bake.ts`. `node bench/spectral-table.ts` (rgb2spec-64.f32) takes ~60 s here.
- Windows: `vol-vdb-smoke` no longer needs files from the Mac once `@pmndrs/vdb` comes from npm (VDB-P1.11's last step; until then `bench/node_modules/@pmndrs/vdb` is a `link:` to a WebVDB checkout that the laptop
  does not have, so copy `bench/assets/generated/volumes/vdb-smoke.{f32,json}` as before): `node bench/assets/fetch.ts --only vdb-smoke-sample`, `node bench/scenes/volumes/vdb-grid.ts`, `node bench/scenes/volumes/vdb-nanovdb-bake.ts`. `node bench/spectral-table.ts` (rgb2spec-64.f32) takes ~60 s here.
- ORT-Web / WebNN arms (N5, page `mlp-arms`): onnxruntime-web 1.31's WebGPU EP is native (Dawn in wasm) and makes its OWN `GPUDevice`: `env.webgpu.device` is an output, so our buffers cannot be fed to it
  (a bind group made from our device's buffer fails "associated with Device ..."): upload the input to `await ort.env.webgpu.device` and wait on that queue. It has no training build (no `onnxruntime-web/training`). A hand-written
  ONNX model (`bench/mlp-arms/onnx-model.ts`, protobuf in 130 lines) is validated by ORT's wasm EP in Node (`pnpm exec vitest run bench/mlp-arms`), no browser needed. WebNN runs headless on the M5 with
  `PT_CHROME_FLAGS="--enable-features=WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU"`, f32 included (a Core ML gemm of 3 outputs and no bias also worked); f32 WebNN agrees with ours to 3e-7, ORT f32 is bit-identical to our tiled kernel.
  The page clock steps by 0.1 ms: queue dispatches until a sample takes >= 100 ms (`sampleMs`) before dividing.
- WebNN next to WebGPU (N12.14, Chrome 158 / M5 Pro, `bench/results/NRC-WEBNN-SYNC.md`): `exportToGPU` is the SLOW hand-off on macOS. One at a time, 6 chunks cost 47 ms; batched (`tensors=chunk`) the time sits in two stalls of ~20 ms
  (the queue wait before `dispatch`) and ~16 ms (the last wait) that are the same for 3 chunks as for 6 but drop to ~2 + 3 ms (6.1-6.9 ms per frame) with ONE tensor pair. An exportable tensor is capped at 8,192 rows (IOSurface height; 16,384 loses the device), so one dispatch needs the frame folded into a wider tensor and reshaped in the graph (`fold=8`: [4096, 512] -> [32768, 64]); copying through script (`mapAsync` read-back, `writeTensor`, `readTensor`, `queue.writeBuffer`) runs the same replay in 3 ms. Never assume the interop path is the fast
  one: A/B it with `route=export,cpu`. Skipping the `onSubmittedWorkDone` before `dispatch` (`sync=none`) is faster but returns garbage (relative RMS ~1, not even the previous frame's answers): keep the wait and keep a parity
  check in any WebNN timing. `device=npu` and `ctx=device` gave the same times as the default and nothing reports which processor Core ML used. An ABBA pair of this page takes ~16 s: queue all pairs of a study in one background script.
- Render seeds (X-seed, found 2026-11-26): `ptPixelSeed` is hash(x ^ hash(y ^ seed)), so two seeds whose XOR is below the image height give the SAME per-pixel random streams on permuted rows. Images from consecutive small seeds
  (`pt_seed=0,1,2`, `1000 + s`) are therefore correlated and the standard error of an image MEAN over them is too small: `vol-vdb-smoke`, the manual estimator against itself on two seed blocks read z -5.5 (hashed seeds: -1.6), and a new
  estimator looked 3-5 sigma "biased" on 3 of 4 scenes until the seeds were hashed. Pass hashed seeds (`hashSeed` in `bench/pages/vol-forced-grid-check.ts`, lowbias32) to `setSeed` in any mean test, and list a case twice in that page
  (it gets its own seeds and a `__<index>` tag) as a control pair: trust a pair's z only when the control reads about 1.
- Stochastic density (V7.6, `volumes.densityFilter: 'stochastic'`): the lookup draws three numbers from whatever stream is active (`ptVolRand`), so any kernel that takes the `density` part needs `tables` too, and a new caller of
  `ptVolDensity` must be on the stream it means to advance (the megakernel and the wavefront stay in lock step only because both call it from the same routines). It is unbiased only where the density enters LINEARLY (delta / ratio / residual /
  decomposition tracking, forced grid, grid emission); `telescoping` exponentiates a sum of lookups and is refused. It is slower than `hardware` on every scene measured: do not make it a preset default where hardware filtering is available.
- `vol-forced-grid-check` keeps every case's adapter alive and renders one seed of each per round (order reversed every round), so `_time_ratio` is paired; seven cases of a 256^3 grid are several hundred MB of textures. Give each timed render >= 1 s (`spp`).
- zsh: `$sc:plain` in a loop is a history-style MODIFIER (`:p`), not `$sc` followed by `:plain` (the page then reported "unknown estimator undefined"): write `${sc}:plain`, or put the loop in a bash script file.
- Classroom hero / `nrc-pipeline` (N11.11): bright specks that appear only while the camera moves and only in the FINAL stage come from the upscaler's auto pre-exposure (V344, off in these pages), not from the cache or the path tracer: check per stage (`raw`, `denoised`, `final`) and on the plain arm before blaming NRC. To measure motion in a page, pause it and drive `session.frame(camera)` yourself with `readTextureRgba16f` between frames: the desktop app's browser pane fires `requestAnimationFrame` about once a second, so nothing rAF-driven (the fly camera, fps) can be judged there.
- Live light edits (`bench/nrc/daylight-controls.ts`): a triangle light's emission is read from TWO places, the light record (next-event estimation) and the material record (a ray that hits the emitter); switch both or the lamp still glows when looked at. Rebuild the alias table from the new powers and rewrite every light record (the pmf is in the records; MIS reads it there too).
- The runner's Vite server caches modules (no HMR): after editing a page restart `bench/live.ts`. Agents cannot `pkill` it; stop your own background task instead (a second start takes the next port, 5292).
- The Classroom showcase preset (`phase10Settings('mlp')`) trains 2 steps per frame with a 4,192-weight network, not the bench page's 4 steps: read the controls (`#steps`) before quoting a number for the hero. The page's rAF-only paths (network save every 20 s, automatic resolution) do not run in the desktop app's throttled browser pane: drive them through `__nrcPipeline.step(n)` / `__nrcPipeline.saveNetwork()`.
- A saved network (N11.9, IndexedDB `pathtracer-nrc`) makes the showcase start warm on a machine that has opened it before: a cold-start measurement or a bug that only shows in the first seconds needs `?saved=0` (the bench page is off unless `?saved=1`). Bump `NETWORK_STORE_VERSION` when the encoding, the network inputs or the training target change meaning.
- Saved network follow-up (V475-V477): `uploadWeights` zeroes the moments and sets the EMA and the T copies from ONE array, so restoring the Adam state (`bench/nrc/optimizer-state.ts`) runs it twice (EMA first, keep `useWeights` in a scratch copy; then the master weights) and writes ema / moments / trainState after; test it bit for bit with `--page nrc-network-check`. Without `useEma` the engine's EMA buffer is not saved (nothing reads it). The key now carries the scene copy fingerprint and `NrcCache.networkIdentity()`: a new setting that changes the training target goes in `networkIdentity`. The study's `network=` is the shape (`default` / `compact`): the file arg is `netFile=<url>`, saved by `saveNet=<name>` through `/__bench/blob`. `usableNetwork` is a type guard: after `if (!usableNetwork(e, ...))` the variable is `never`.
- A glTF camera has no target: `loadGltf` puts `target` one unit ahead of the camera, so an orbit that pivots on it swings around empty space on any model that is not about a metre across (Toy Car: radius 5.4 cm, pivot 17.7 radii away). Pass the model's bounds to `OrbitCamera` / `orbit.set(camera, notify, bounds)` (`examples/shared/orbit-math.ts` `pivotOnSubject`); zoom and pan limits scale with the bounds too.
- Chain debug (`bench/pages/chain-debug.html`): a flicker number that does not reproject counts camera motion as flicker (the page's map reprojects through the motion plane; nearest texel, so textured guides still read a few % under motion). The Denoiser's internal textures (SVGF `accum`, `gradient`, the reactive mask) are not COPY_SRC: read texels with a compute load (the page's `readTexel`). A per-frame sub-pixel jitter that SVGF is not told about breaks its history exactly like the per-pixel sampler jitter (still-camera flicker 0.21 either way, 0.05 with no jitter). The live server keeps the old `chain.ts` after an edit: restart it.
- SVGF history at a still camera: the Denoiser's default anti-lag (A-SVGF 'auto') resets the history count to 1/α on any λ boost, so a still view sits at ~6 frames although λ is ~0.02; read the history-length view or `passStats('history')` in chain-debug before blaming the input. Chrome restores form values on reload: a bench page with many controls needs `autocomplete="off"` on them or a reload silently keeps the last run's settings.
- The daylight controls (`updateDaylight`) cut the chain's history on every lighting change, so a light switch in the showcase never shows lag: a lag test must bypass the cut (chain-debug `measureLag` does). Anti-lag off in SVGF keeps ~20% of a lamp switch for 8 frames and needs ~25 frames to reach 10% (N11.16); the upscaler's history length barely moves it.
- The chain (`bench/realtime/chain.ts`) imports `@pmndrs/upscaler/core` (`UpscalerCore`, engine-free). It needs `@pmndrs/upscaler` 0.6.0 or later (0.5.0 has no `./core` export); a locally linked checkout must be built (`pnpm build`) or its `dist/core.js` may be stale. Judge a jittered chain on the FINAL stage: the denoised stage then carries the jitter's phase variation by design (~0.2 relative per frame).
- Edge history under jitter (N11.17): a "restore SVGF's history at silhouettes" fix is not automatically a win. One-sample guides under a sub-pixel jitter change SURFACE on 25 % of the Classroom's pixels; the history a pixel then finds was shaded on the other surface, so keeping it trades flicker for bias (the Denoiser's `historyFootprint`: -11 % flicker, +12 % error on those pixels). Before working on the filter, run the page at 16 spp per frame (`spp` control): if the flicker barely falls (it fell 14 %), it is the jitter's own coverage change, which only the upscaler can integrate. And check the guides first with `__chainDebug.guideChange()` at `jitter=centre` (must be bit-identical) and with / without `textureLod=cone1`. chain-debug's rebuild controls (`jitter`, `textureLod`, `res`) rebuild on EACH change event: set the values first and dispatch one event, then wait for `__chainDebug.live` to be a new object, or measurements land on the previous session (labels shifted by one config).
- A Denoiser temporal pass with two signals already writes 4 storage textures (the default `maxStorageTexturesPerShaderStage`): one more output makes the bind group layout invalid, and the only symptom in the page is "Invalid CommandBuffer ... svgf-diffuse-specular" on submit; wrap a `step(1)` in `pushErrorScope('validation')` to see the layout error. To build the sibling in a worktree: `corepack yarn install --immutable` then `corepack yarn build:lib` (~20 s), re-point `bench/node_modules/denoiser`, restart `bench/live.ts`.
- Anti-lag, three things learned in N11.18: (1) A-SVGF `'auto'` takes the max of lambda over 3 x 3 strata (9 x 9 px): a max of nine noisy values; `antiLagRadius: 0` alone took the still SVGF history from p50 36 to 62 frames. Try it before anything structural. (2) `'auto'` compares the frame with the REPROJECTED history, so it also shortens histories that are merely wrong; a true gradient (`antiLag: 'gradient'`, `session.gradientSamples`) is zero under camera motion in a static scene and ghosting rose 30-60 %. With real gradient samples turn `antiLagHistoryScale` OFF (a one-frame step gives lambda once; the scaled history then decays at alpha: lamp lag 6 frames instead of 2). (3) A megakernel frame is replayable bit for bit: `setFrameIndex(samples - 1)` + the same camera and jitter, in its OWN submit (uniforms are per submit); the NRC arm also needs the cache's GPU frame counter (word 1 of its query-count buffer, bumped by the resolve) put back, and `encodeStage('renderPass')` + `encodeStage('inference')` with the original `train` flag, not `encodeFrame` (which would train again). Check a replay with training off: lambda must be exactly 0.
- A per-surface history length only grows on the frames the pixel SHOWS that surface: "share below the history cap" does not move when a second history per pixel starts working (a minority surface needs 64 visits). Trace single pixels (`edgeHistory({ trace: [[x, y]] })`) and judge by the error on the lost pixels (`edgeQuality`). The Denoiser's `gpuTimings` in the app's browser pane are quantised to 66 us (no developer features): not usable for a pass cost.
- NanoVDB grid source (VDB-P1.7, `volumes.gridSource: 'nanovdb'`, bench `pt_grid_source=nanovdb`): the library never imports `@pmndrs/vdb`; the host builds the pool and the module text
  (`bench/scenes/volumes/vdb-nanovdb.ts`). The pool is NOT owned by a kernel: destroy the kernels first, then `pool.dispose()` (the adapter does). `vdbBuildFromDense` reads its array
  x-MAJOR (`(i ny + j) nz + k`) unless told otherwise, our grids are x fastest: pass `layout: 'x-fastest'` (`nanovdbImageFromDense` does) or the grid comes out transposed (a test builds the wrong one on purpose). The grid id is `info.y` of the
  medium table, where a dense kernel has the resolution: `grid.gridId` without `gridSource: 'nanovdb'` throws. `pool.update(encoder)` runs before the io bind group is built or reused
  (`PtNanovdbSync`); a growth replaces the pool's buffer and bumps `version`. Images are not bit-equal to the dense kernel (V345): gate on relMSE (`bench/adapters/nanovdb-check.ts --pair`).
  `pt-agreement.ts` throws on a scene without a Mitsuba reference (`vol-grid-slab`): `nanovdb-check.ts --expect <report>` applies the scene's own expectation. The brick megakernel with
  the pool is 54.1 KB (dense 50.1): over the ~50 KB DXC class.
- NanoVDB reader in the kernels (pmndrs/vdb P1.16): every tracking loop owns ONE `VdbAccessor` per ray segment (`var vacc` / `vaccOn`, made inside `ptVolDensityAt` at the first lookup).
  A new density call site in a nanovdb kernel takes the segment's accessor (`dens(..)` in `volume-wgsl.ts`); a new accessor per lookup costs 15 pool words plus a walk from the root each
  time. The module is cut with `keep` (`nanovdbKeep` in `bench/scenes/volumes/vdb-nanovdb.ts`): a `vdb*` function the kernels start to call must be added there or the module does not
  have it. `keep` does NOT shrink a shipped kernel (our `prune` already drops what the entry point does not reach); do not expect bytes from it.
- Apple Metal miscompiles one nanovdb kernel (VDB-P1.14): brick megakernel + `volumes.outputs` + one accessor per segment + module `cache: 'lowerLeaf'` gives a wrong, coloured image
  (the same WGSL is right on SwiftShader; `'lower'`, the default, is right). The same-seed pair checks and `wf-p5-check` run without `outputs` and pass on the broken kernel: after any
  change to the reader, the module options or the volume tracking text, rerun `vdb-gate.ts` on the BRICK report (`pt_volume_majorant=brick,pt_volume_outputs=1`) too.
- `vdbBuildFromDense` stores a constant 8^3 block as a tile of its lower node, not as a leaf: a read-count test on a constant grid sees 2 words per tap (mask bit, tile value), not a
  leaf lookup. Use varying values (`nanovdb-reads.test.ts`).
- A matrix / runner page is served live by Vite: do not edit `packages/*/src`, `bench/pages`, `bench/adapters` or `bench/scenes` while a GPU run is in progress (a reload restarts or
  mixes it). Node-only scripts (`nanovdb-counters.ts`) and `.md` files are safe. In zsh a command kept in a variable is not split into words (`$M --name x` runs nothing): put a run
  list in a bash script.
- `@pmndrs/vdb` (`^0.2.0`) is a bench dependency from npm (VDB-P1.11); `pnpm install` is all it needs. To try another build, re-point the symlink without touching the lockfile
  (`ln -sfn <vdb checkout>/packages/vdb bench/node_modules/@pmndrs/vdb`, that checkout built with `pnpm build`: its exports are `dist/` only); `pnpm install` puts the npm copy back.
  `linkedVdbRoot()` in `bench/runner/server.ts` then adds the linked folder to Vite's `fs.allow`.
- The 4096 spp reference PFMs are git-ignored and can be missing while their sidecars are there (`vol-vdb-smoke` 2026-11-30): `pt-agreement.ts` then says "no Mitsuba reference". Re-render with
  `node bench/references/render.ts --scenes <scene> --renderers pbrt,mitsuba --spp 4096` (pbrt 30 s, Mitsuba 220 s for the smoke at load 60) and `git checkout` the sidecars it rewrites (dates only).
  A worktree has no `.cache/native`: make the directory and symlink `pbrt-v4` and `mitsuba-venv` from the main checkout (the work directories are then created in the worktree).

- Resource table (P1.4c2a, V346): Dawn (Chrome 157, D3D12 and Vulkan) refuses in `table.insert()` a view whose texture usages are not EXACTLY TEXTURE_BINDING, as an UNCAPTURED validation error: insert still
  returns the index, the slot stays empty and `getResource` reads the default black texture (GPU mips add RENDER_ATTACHMENT / STORAGE_BINDING: every textured surface rendered black). Insert views made with
  `createView({ ..., usage: TEXTURE_BINDING })`, and wrap any new table code in an error scope while developing. A lookup test built with CPU mips cannot see it (`bindless-check check=render mips=cpu` vs default).
- Competitor wall time per spp is not comparable across roulette settings: the Tier 0 scenes run ours WITHOUT Russian roulette (Cornell: maxDepth 32, mean path 5.7 vertices), while mutracer always uses it from depth 2 (2.4 vertices with our `pt_rr=3`). That alone made us read 2.3-2.75x slower than mutracer on Cornell; with `pt_rr=3` we are 1.4x faster (RTX 3060, 2026-12-06). Pass `--extra pt_rr=3` for speed rows, or compare time to equal error.
- Windows sweep: `vbuffer-check` and `wf-p5-check` 404 on a fresh worktree until `node bench/assets/fetch.ts` + `node bench/adapters/export-scenes.ts MetalRoughSpheres DispersionTest-notex`; on the 3060 `vbuffer-check`
  takes ~21 min and `restir-check` ~13 min (`--timeout 1800000`). wf-p5-check's per-channel `pixels_over_tol` is nonzero by design (cornell 34, swatches-refl 307): judge `relpx_over_tol` / `relpx_max`.

- Scene copy change list (P1.4b, `updateSceneCopy`): the NEW `SceneCopyInput` is the argument and `changes` only says where to look, so a change you forgot to list is silently missed on the in-place path (the rebuild path reads everything). Reuse across a rebuild is by IDENTITY: the same `meshes[i]` and `textures[i]` objects (a structural clone rebuilds the surface or the texture arrays and sets `texturesChanged`). A material edit that flips `emissionLuminance > 0` (or touches textured emitters) is a SHAPE change: the lights of instances that never appeared in the update would be missed, so it always takes the rebuild path. The rebuild path may shrink or grow the table: `writeSceneCopyUpdate` returns false past the uploaded size, and a packed unchunked buffer rewrites whole when the table length changes (the data region moves); a chunked packed header (dataBase, total) also moves with the table. `bench/scene-changes-timing.ts` times it on Sponza: fingerprinting (a hash of the whole data) is most of an in-place update (0.02 ms without it).
- Web glTF export on demand (P0.22): the bench server answers `POST /__bench/export-scene` and `fetchSceneGlb` POSTs BEFORE it reads the sidecar. Do not go back to "fetch the sidecar, export if stale": a fetch of a missing file is a console 404 and the runner fails the run even when the page recovers. An edit to `export-scenes.ts` / `gltf.ts` still needs `EXPORTER_VERSION` bumped and the hash pasted into `export-version.test.ts`.
- mutracer conductors (P0.20): the glTF export carries F0 only, so a metal rim reads ~2% off against the exact Fresnel; `mt_conductor=f82` fits our own F82 tint (`conductor-f82.ts`, anchor mu = 1/7) and hands it over as `specularColor`. A copper red channel DIPS before it rises toward grazing, so do not assert a monotone Fresnel in a test. What is left of the edge excess against pbrt is its spectral model (blue about +2-3% for every RGB renderer), not a mutracer or tgpt bug (P0.23): judge blue against Mitsuba.
- Reference seeds (P0.27): `render.ts --seed N` (N > 0 writes `-seed<N>` names; seed 0 keeps the old ones, so every reader is untouched; `--force` is per name). The seed-based noise (`seed-noise.ts`) is clean (no renderer bias), the pbrt-vs-Mitsuba one is an upper bound; at 4096 spp on Cornell the pair floor 4.4e-4 is mostly bias, not noise. `estimateReferenceNoise` is exact for linear metrics only (relMSE, MSE); for SMAPE / FLIP the noise row shows the pair value as an upper bound.
- Render tests as data (P0.33, `bench/metrics/render-test.ts`): a test whose renderer lacks a feature must come back `unsupported`, never `fail`; keep the verdict wording of `expectationOf` stable (reports and scripts grep it). `quadLightAnalyticImage` takes ~4 s: compute it once per test file.
- `light-grid-ab.ts` (and any tool that spawns `matrix.ts` per cell): matrix exits 0 and writes an EMPTY `runs.json` when the runner or the page failed (lock wait, a device loss, a 600 s page timeout on a 16384 spp reference of a 60 ms/spp scene), so a caller that reads `runs[0]` crashes far from the cause; check the cell exists and retry. `many-lamps-interior` costs ~60 ms/spp: a 16384 spp reference never finishes inside the runner's timeout (use 2048).
- Plane / map attribution: a CONSTANT map hides lookup and resample differences, and a coloured map mixes them with colour handling. Use the triple constant grey / luminance-only copy of the map / the map (`env-plane-grey`, `env-plane-skygrey`, `env-plane`; `node bench/adapters/env-plane-check.ts`): pbrt's -0.05% appears only with colour (spectral uplift).
- `rtShade` has one light sample and no BSDF sample: a smooth (delta-lobe) metal reads ~0 in it whatever the sampler (`shade-check tier1=1`); judge shade-L2 BSDFs on rough materials, and note OpenPBR plastic is 1.4-2.2x darker than the legacy Lambert / builtin at maxDepth 1.
- Dispersive coat (V630, `spectral.dispersiveCoat`, `pt_spectral=coat`): the coat takes the material's ONE `dispersion` (no coat Abbe slot in the record), so a coated material with `transmissionDispersionScale` > 0 is dispersive in pbrt's export too (`spectrum interface.eta` / `eta`). The test of a Fresnel tint needs a strongly dispersive HIGH-index coat (n 2.4, Abbe 5: blue - red 0.056 of reflectance; n 1.5 / Abbe 20 is 0.007, inside the noise of a 256 spp sphere). `bench/references/<scene>/*.pfm` stay git-ignored, the `.json` sidecars are committed.
- Layered diffuse-transmitting base (P2.29b, `diffTransLayer`, V640-V642): `PT_BSDF_LAYERED` with `k.z = 2` marks the base; the transmittance is NOT in `PtBsdfParams`: WGSL `ptLayeredOf` reads the private `ptDt` (both schedulers set it before the adapter), TS passes it as the third argument of `ptLayeredFromBsdf(p, film, ptDiffTransOf(m))` (it throws without). Albedo layering only (stochastic, fuzz, `materialLod`, ReSTIR throw). Kernel is ~55 KB, over the DXC class. A check page that loads `PtLayeredParams` by hand needs `baseT` + `isDt` (`DT_PARAMS` in layered-check). The furnace of a ROUGH interface reads +1.0-1.4% (table E vs the lobe's own albedo): use a smooth one for tight closed forms. Scenes `difftrans-layered-*` need `--extra pt_dt_layer=1`; no renderer has this BSDF, the pbrt-comparable one is `-ior1` (layer vanishes).
- Primary-ray queue (V660, `refill: 'primary'`): the intersect / shade kernels pick their INPUT queue from bit 2 of `iter` in the uniform record (`iter` = 4 | parity: counter word 5 + parity, queue region 3 + parity), everything else still uses `iter & 1`, so a new input queue needs a new record, not a new kernel; the args kernel must also write the primary args in its START branch (the start record's queue can hold unconsumed primaries from the previous encode) and `finish()` must count the primary counters or it stops with restarted slots still queued. Gate template text so the off case emits the original bytes exactly (`ptwfCount[(a) & 1u]` vs `ptwfCount[a & 1u]`: extra parentheses are a different kernel); `node bench/size-snapshot.ts` before / after and `diff -rq`.
- Wavefront outputs with layers / slabs (V650): with `layers > 1` a hook sees the same film pixel from several slots at once, so a per-pixel hook buffer must use atomics (a plain `+=` loses counts); the vertex hook's `pixel` is the film pixel, not the slot. Slab mode (`tiles`) keeps the accumulator slab-major (`[radiance | AOV tail]` per slab, `ptwfSlabAccumOffset`): never read the tail at `width * height` of a slab accumulator, use `readAovs` / `ptwfGatherSlabs`. The counters and accumulator buffers must fit `maxBufferSize` as a whole film (4K + aovs = 398 MB). Any per-pixel random derived from `path / dims.x` in a kernel that can run in a slab needs `fyOf(wf, ...)` (the BLEND pass-through random did not: counters differed by slab, V651); a check that compares a slab render with the untiled one word for word finds this at once.
- Secondary RIS (P4.2f, `integrator.secondaryRis`): any candidate beyond 0 and the replacement coins need their OWN sampler pairs: they use virtual vertex indices (`PT_RIS_VERTEX_BASE + vertex * 32 + c`), never the real vertex's `.y` of the SELECT pair (that is the BSDF lobe pick). MIS may use the single-candidate pmf x pdf whatever M is (unbiased: the two weights sum to 1 per y); `secondaryRis: 1` must equal plain NEE (relMSE identical to 4 digits in `light-grid-ab.ts --variants alias,pt_secondary_ris=1`). `light-grid-ab.ts` variants take raw `pt_*` lists joined with `+`; its ms/spp column on a loaded Mac is not a result.
- Defaults that need a table scan (D37): `weightBlend` cannot default to `'stochastic'` unconditionally, because the blend code is emitted whenever the option is on (kernel text +0.2 KB, one more sampler pair per vertex), so `ptSceneOptions` / the bench adapter switch it on only for a table with a fractional coat / transmission weight (`ptDefaultWeightBlend`) and never with ReSTIR or `materialLod: 'secondary'` (also through `mode`: `ptSceneOptions` resolves the preset first). A caller who builds `integrator.materials` by hand gets `threshold` unless they call it: `features` must be computed with the same `weightBlend`. `node bench/size-snapshot.ts` builds its variants without `ptSceneOptions` or `ptApplyMode`, so a preset or scene-options default never shows in it: the `mode-*-pbr-albedo[-nocorr]` variants exist for that, and `bench/scenes` + `ptDefaultWeightBlend` list the scenes that change.
- Frame mode + ReSTIR + fog (V5.4b, `realtime-check restir=unbiased scenes=many-lights-64-fog`; `restir-check check=biasscan frame=1`): the plane identity and the bias both pass (V750). In frame mode `readImage` is the LAST frame only, so a frame-mode bias scan averages per-frame read-backs (`accumulateFrames`). With media the realtime preset must not add `sharedHit` (refused); a media scene's guide albedo is 1 (medium-aware, V7.5), not the scene's diffuse albedos.
- VSPG bias question (V4.3c): a short plain run on `vol-thin-fog-sun` reads low on its own (heavy tail: a -0.27% / z -2.45 at 40 seeds x 64 spp was noise). Judge it with `vol-forced-grid-check cases=<scene>:plain,<scene>:vspg,<scene>:plain,<scene>:vspg seeds=32 spp=1024`: control pairs |z| < 1, vspg vs plain |z| < 1 at 32k spp each.
- Sponza god rays (`examples/pathtracer/godrays`, V780): a volume kernel refuses alpha MASK, and the scene copy says `alphaMask` if ANY material in the table is MASK, used or not: dropping the cards' instances is not enough, set the unused materials' `alphaMode` to 0 as well. The textured Khronos Sponza (`Models/Sponza/glTF/Sponza.gltf`, 28 MB) loads through `loadGltf(url)` (relative `.bin` and images resolve against the URL). Volumes refuse `aovs`, so OIDN there is colour only (`rt_hdr`); `Denoiser.create({ device })` loads weights from jsDelivr (a first run in a headless Chrome once failed inside `_TiledEngine.attach` and worked on retry: the example shows the error overlay, not a hang). A shot script that pipes a page run through `tail` shows nothing until the page finishes, so log to a file. A camera standing in a Sponza end bay looks at a curtain or an arch; the nave view down +x from x = -6.5 works. Sun azimuth near the nave axis (+x) with the camera looking at it whites out the whole frame (forward scattering through the 15 m long roof opening): use azimuth ~60 / elevation 40 for visible shafts.
- Several grids per scene (P5.v11, V770, `gridLayout: 'atlas'` + `grid.gridIndex` + kernel option `volumeGrids`): a kernel whose media all read grid 0 keeps the old text; with more than one index the medium table gets one LAST row `ind` (first indirection layer) and the stacked atlas / indirection textures are still bindings 16 / 21. `volumeGrids[g]` must match the media's resolution for index g and the list length the number of indices (`ptNormalizeVolumeGrids` throws). Global majorant only (`majorant: 'brick'`, nanovdb, r16/r8 refuse). Test "each grid alone" with the bench setting `pt_vol_disable=<medium>` (its box becomes a plain interface) against the single-grid scene (`vol-two-grids-cloud` / `-plume`): the single-grid and multi-grid kernels are different compiled text, so a few edge pixels differ at ~1e-3 (cloud, 2 of 16k at 64 spp) while the means agree; judge with `wf-p5-check cases=vol-two-grids-only-cloud,vol-two-grids-only-plume`. A single-grid scene variant must REMOVE the other grid's mesh: an interface box with no `medium` fails scene validation.
- Mitsuba 3.9.1 `volpath` + an emitter whose shape has a real BSDF next to a medium (issue #28): after a medium-boundary crossing its NEE shadow rays overshoot the emitter point by ~1e-4 m and the emitter blocks itself (a lamp 4 mm over fog read 0.33x of the closed form, `vol-cornell-fog` -34% vs pbrt; point lights and a `null` BSDF were right). The exporter writes a null emitter plus a BSDF copy 1 mm behind it (V755); a new scene whose emitter touches or sits near a medium must be checked against pbrt and a closed form, not only against one renderer. Also found in OUR `ptVolTr` (V756): a lamp >= 5 cm off a slab read 0.38-0.55x because after a boundary skip the shadow ray kept its old direction and distance although the origin had moved ~1.5e-5 m along the normal, so it ended past the lamp's plane and hit it (fixed by re-aiming at the end point; a solid-block control and `pt_nee=0` isolate such a bug). A shadow-ray restart must re-aim, never subtract a distance. The lamp-over-slab series is `bench/scenes/volumes/lamp-slab.ts` (`vol-lamp-slab-*`, closed form `lampSlabSingle`; `slabSingleScatterPhase` is the uniform-SKY single scatter only and cannot check a lamp).
- zsh: `for sc in ${W//,/ }` does not split (one concatenated word reached node and read as a single path): loop in a bash script or use `${(s:,:)W}`. A coplanar emitter / surface test (lamp at h = 0 on a slab top) is a tie-break test, not a reference: the three renderers differ by 5-20% near the lamp edge and agree away from it.
- Forced estimate on the wavefront (V741, #16): it runs in the INTERSECT kernel (`ptwfForcedNee`), so that kernel binds the scene sampling and the accumulator (plus the sampler text); `fHomog` must be computed the same way in intersect and in the shade scatter vertex. A new per-segment decision in the megakernel's forced call site needs the same line in `ptwfIntersectVolWgsl`.
  Per-pixel megakernel / wavefront checks of a Cornell-smoke-style scene need the `-lift` variant (`vol-cornell-smoke-grid-lift`): the coplanar cube bottom flipped 10% of the pixels of the forced grid cases (relpx up to 0.76) and looked like a stream-protocol bug; `cg-d1 / d2 / d3` (maxDepth sweep) and the lift scene told them apart. A real protocol break shows at many pixels at 1e-1; a handful of pixels at 1e-2..1e-1 with equal image means is the V743 flip class.
- Density proposal (V740): its table needs `sigma_t T` at bin midpoints, so a thick medium whose majorant is far above its mean density makes the floor (1/16) matter; tuned on the lamp-fog bands (K 8, exponential weight 0.25), not on clouds: it ties the plain equiangular mixture on `vol-cornell-smoke-grid` (pixvar ratio 0.91, no empty stretch). Judge it on a scene with a lamp past empty space, never on a uniform fog.
- Grid majorant `auto` (#13, `volumes.majorant: 'auto'`, `ptResolveMajorantAuto`): resolved ONCE at the top of `PtMegakernel.create` / `PtWavefront.create` (right after `ptApplyMode`), so everything below only ever sees `'global'` or `'brick'` and an `auto` kernel is the brick or global kernel byte for byte; a
  kernel builder called directly (`ptMegakernelBuild`) with `'auto'` throws. The brick count is `brickDims`, which includes the apron cell: 48^3 is 343 bricks, 56^3 is 512, 60x115x60 is 960, 256^3 is 33^3 = 35937. A count alone cannot see a THIN medium: the same cloud at 256^3 with sigma_t 8.4 /m has 35937 bricks and
  c* = (1 - rho) kappa 8 / 1.5 = 0.14 lookups saved per DDA step (a step costs ~2), so brick loses there while `vol-cl-cloud256` (sigma_t 0.3 /m on 2 m voxels, kappa 0.6) wins at 0.78x. Judge a brick-vs-global cut by `node bench/volume-majorant-proxy.ts` (counters, no GPU) before a timing sweep.
  `vol-forced-grid-check` builds `vol-grid-cloud@N` / `@NxK` (N^3 samples of the same cloud, sigma_t x K) and reports `_eqtime_var` (variance ratio x paired time ratio); a same-seed pair (`indep=0`) of two cases that must be the SAME kernel reads z = chi = 0 exactly: use it for byte-level "auto equals the pick" checks.
- Real-time media (#27, V760): `frameMedia` is now the library default for `frame` + `volumes` (`resolveIntegratorOptions`), so any test or page that wants the old scatter-point-guide text passes `frameMedia: false`
  (`outputs-wgsl.test.ts` V5.1c does). The wavefront ignores the flag. `media-realtime scenarios=bias auto=1 biasSeeds=16 biasFrames=256` reads every stage of the split chain (raw, emission plane, temporal history, denoised) and compares
  each with its own unfiltered mean over all frames and seeds, with hashed seeds: that isolates a stage without a reference of the plane. The chain's -2..-3% on media is SVGF's luminance edge-stopping weight on the rest plane
  (`dn=sigmaLuminance:100000` removes it, costs x1.6-3.8 relMSE), not the raw frames, the emission history or the composite. `media-realtime` repeats of one cell differ by +-3-5% in relMSE (the same kernel text, same seeds): never read a
  smaller difference between two runs as an effect. Quality-only pages queue for hours behind other agents' timing holds: `--no-lock` is fine for them (never for a timing).
- Media defaults (D38, V720): `ptApplyMode` (which both `create`s call, with or without a `mode`) turns `forcedNee` + `equiangular` on for homogeneous media on the megakernel, so a page or example that means the PLAIN estimator must say `forcedNee: false, equiangular: false`
  (adapter `volumeForcedNee: false`, page arg `pt_forced_nee=0 pt_equiangular=0`); megakernel-vs-wavefront per-pixel pages (`wf-p5-check`, `wf-tile-check`, `trip-kernel-check`) pin them off because the wavefront has neither. `size-snapshot` builds kernels WITHOUT `ptApplyMode`, so it cannot show this flip: `vol-homogeneous-default` is the kernel `create` actually compiles. A zsh `$sc:cap0` in a case list is a `:c` modifier (the scene name lost its `:c`): write `${sc}:cap0` in a bash script.
- Scatter cap measurements (#15): pbrt / Mitsuba references of the cloud spheres stop at 512 vertices, so a thick albedo-1 sphere reads 4% below the converged value in them; judge a cap against `cap4096` / `cap16000` of our own renderer (they agree to 3e-5), not only against pbrt. A white tau-200 sphere takes 3.7x the time at cap 1024 vs 256 and 7x at 4096.
- Wavefront media rule (P5.v12, V800 / V801): `ptwfAutoPolicy` needs `media: true` AND `kernelBytes` for a media scene (`ptwfAutoPolicyForKernel(caps, options, input)` computes both from the kernel options; the bench `auto` first picks by film, then re-picks once the volumes are known). With D42's bvh4 walk the DEFAULT homogeneous-fog megakernel (forced NEE + equiangular, D38) is 50,052 B, so the rule sends it to the wavefront on every platform (open in TASKS P5.v12); the wavefront runs those estimators too (V741) and `ptApplyMediaDefaults` applies D38 there since V802 (not with sampler 'bluenoise'); `wf-p5-check` pins the megakernel to the plain estimator unless a case sets `defaults: true`. `materialLod: 'secondary'` + media / spectral on the wavefront was only a `throw`: the secondary shade kernel is built from the same generator. A lod parity check needs a scene whose reduced vertex differs from the full one (OpenPBR coat / fuzz walls: `coatWalls` in `wf-p5-check`): on Lambert / delta-glass scenes the lod image equals the full image exactly and the check proves nothing (check `<case>_vs_mk_relpx_max` is not 0). Media + spectral together are refused by the megakernel itself.

- `frameMedia` is megakernel only (V830): the wavefront refuses it (`ptwfUnsupported`), and since V760 it is ON by default with `frame` + `volumes`, so a wavefront frame of a media scene needs `frameMedia: false` (the realtime preset sets it; page cases of `wf-frame-check` / `wf-p5-check` pin it). `ptwfAutoPolicy({ frame: true, frameMedia: true })` answers megakernel.
- `media-realtime` runs take 20-45 s with `refFile=<scene>@/bench/results/incoming/<run>/1-run/reference-<scene>-2048spp.pfm` (a first run with `upload=1` writes the reference); pass hashed `seeds=` numbers, and `git checkout bench/results/media-realtime.csv` afterwards. Its log line `metrics: {...}` is the only place the numbers are (report.json cells are empty); `bench/results/v77-media/summ.py` reads it.
- Tile retirement (V810, `volumes.tiles`): a render dispatched pass by pass costs (passes) x (the slowest LIVE tile's latency), not the live tile count: sphere 128x128 a pass is 10.3 ms with all 256 tiles live, 5.4 ms with only the centre tile, 0.03 ms with a cold corner tile (`render-until-check tilelat=1`),
  and a film under ~256x256 does not saturate an M5 Pro at all (64x64: 8.8 ms/pass, 256x256: 26, 512x512: 91, 1024x1024: 379), so skipping retired tiles saves little there and adaptive loses to uniform on wall time however few samples it takes. Time it on >= 512x512. The tile table is in the accumulator tail
  (`reset` clears it: `writeTileBudgets` after every `restartFresh`); `PtMegakernel.encode` with `tiles` does the compaction itself (budgets are multiples of the passes per call). `$a` unsplit in zsh bit again: `--args scene=x w=64 h=64` written out, never from a variable.
- Blender Cycles as a reference (#23, `bench/references/blender-render.ts`, README "Blender Cycles", DIVERGES V820): run headless `Blender -b -noaudio -t 8 -P script.py -- args` (`-t` BEFORE `-P`; Blender 5.1.1 at `/Applications/Blender.app`).
  Pitfalls: Volume Absorption's coefficient is `(1 - Color) x Density` (white Color = no absorption: write black); Sun strength = irradiance (white diffuse plane reads E/pi, `blender_render.py calibrate=1`); `volume_bounces` = our `maxDepth - 1`
  (`max_bounces` and `min_light_bounces` = `maxDepth` for no RR; Cycles' own cap is 1024); `material.cycles.volume_sampling = 'DISTANCE'` (not a Material attribute); a Mix Shader of Volume Scatter nodes is an exact phase mixture;
  Blender's pixel buffer is bottom-row first (= PFM order, no flip) and `Render Result` is read back through a 32-bit EXR; `World.use_nodes` / `Material.use_nodes` warn (removed in 6.0). A UNIFORM sky integrates the phase over the sphere, so a
  sky-lit single-scatter slab barely sees the phase SHAPE (HG, Draine, Mie all within 0.5%): probe it with one sun at fixed scattering angles (`vol-cl-probe-<phase>-a<deg>`). Both renderers read the exact forward peak of a droplet lobe
  (g 0.995+) to 0.1-0.5% only (f32 `1 + g^2 - 2 g u`): judge it against an f64 integral of the TS twin, not against each other. `matrix.ts` queues every cell on the GPU lock separately behind other agents: for correctness-only batches pass `--no-lock`.
- Real-time quality A/Bs (#58, bench/results/REALTIME-QUALITY-58.md): `emissionTemporal` has NO disocclusion test, so with a moving camera the lamp's emission smears into a ghost trail (relBias +26..+100%, 1.4-5.7% fireflies; the clip cuts it to 10-20 relMSE, not to off's 0.1). Keep it off for surface lamps; a depth / id check on the history is the fix. The page's `_emit` relMSE has a 0.01 floor in its denominator: black pixels beside a lamp that get a little glow dominate it, so read the energy ratio and a tonemapped region error with it.
- `realtime-pipeline` policy A/Bs: `throughputCutoff` 0.05 is bit-identical to the depth cap at maxDepth 4 (four albedos of 0.7 stay above it): use 0.2 to see an effect (and its bias); `spp > 1` per frame raises the FINAL relMSE (Cornell 0.0014 -> 0.0070 at 4 spp) while the denoised one falls, because the sampler owns the jitter and the frame is box-prefiltered; judge spp on the denoised stage and on a 1-spp chain.
- Page-run cost: R3 on Sponza (5 policies x 3 spp) is ~14 min per seed in ONE run (over the 5-minute guideline): split by policy or spp (`policy=`, `spp=`) for a queue; `pathVariants=svgf` (default adds svgf-reactive / oidn-fast / none and tripled a run to 11 min); `refFile=/bench/results/incoming/<run>/1-run/reference-<scene>-<spp>spp.pfm` reuses a reference across runs; hashed seeds via `ad=seed:<n>` (the blue-noise chain's seed moves the numbers in the 3rd digit, so 2-3 seeds is a repeatability check). `ad=materialLod:full` / `textureLod:0` / `alphaShadow:policy` override the realtime preset for the exact-fallback arms.

- Split hot tiles (V875-V877, `volumes.tileSplit`, issue #22): the table lane `z` of a tile is K (0 reads as 1) and the table budget is in PASSES (budget / K, a multiple of the compaction step), so `writeTileBudgets(passes, splits)` is not `writeTileBudgets(samples)`: use `renderAllocatedTiled({ split })` or `ptTileSplits`. The sample index of a split pixel is `pass * K + j`, so a K-split render equals a plain one of `passes * K` samples per pixel up to f32 summation order (max rel 5e-7), not bit for bit; K = 1 is bit-identical. `slices` keeps `max - 1` extra accumulators in the tail (`ptTileTailVec4`; 512 x 512 at max 8 is 134 MB, past the 128 MiB binding limit: `setFilm` throws, use `lanes`); anything that `encode`s itself must call `encodeTileReduce` before a read (`runTiles` does). A `render-until-check` page with a long `splitlat` / `tiles` loop needs `--timeout`. A zero-variance pixel's `stdError` is f32 cancellation noise (`m2 - mean^2`) and differs between two summation orders by 1.0 relative: compare it against the pixel mean, not itself.
- Dynamic render resolution (issue #40 item 4, V870-V874; `--page render-size-check`, add `nrc=1` for `NrcPipelineSession`): `PipelineArm.setRenderSize` must compare against its OWN textures, not `this.s`: the two arms of a session share one settings object, so the first arm's call updated the size and the second saw "unchanged" and kept the old textures (the page's NRC check read size mismatches). `UpscalerCore.configure` reallocates its output: anything bound to `upscaler.output` / the display texture (tonemap group, auto-exposure group) must be rebuilt after it, and `settings` are restored around it. A render-size change cuts history and `setFilm` restarts the frame index, so a resized session equals a fresh one bit for bit; the `recurrent` Denoiser filter does NOT restart on `configure` (0.8 off) and is rebuilt. In `NrcCache.resize` take a SNAPSHOT of the old buffers before overwriting the shared state object (`const old = filmState` aliased the new buffers and destroyed them: "used in submit while destroyed" on every frame, queries 0, a black raw frame). A page that creates several sessions has several devices: `watchDevice` every one of them (the first-session-only watcher hid the errors).
