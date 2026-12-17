/**
 * nrc-pipeline-study (track N, M9; docs/internal/design/nrc-pipeline.md §6): the headless twin of `nrc-pipeline`.
 *
 *   node bench/runner/run.ts --page nrc-pipeline-study --gpu nvidia --timeout 1800000 [--headed] --args res=960x540 ...
 *
 * Both arms (plain path tracing at N spp per frame, path tracing + cache at 1 spp per frame) through the identical chain (frame planes ->
 * Denoiser SVGF -> composite -> pmndrs/upscaler temporal, 2x). Per checkpoint, every stage (raw and denoised at the render size, final at the
 * display size) of both arms is compared with the reference resampled to that size (relMSE, relBias, LDR-FLIP), and written as linear PFM.
 *
 *  0. Reference: `ref=mitsuba` (default) the Mitsuba 3 render (bench/references/sponza-white/mitsuba3-llvm_ad_rgb-4096spp.pfm, 1280x720, git-ignored:
 *     Mac only); `refFile=<url>` a saved PFM; `ref=ours` our own plain path tracer at refSpp (4096), uploaded as `reference-ours-<spp>spp`.
 *  1. Warm-up: the cache trains `warm` frames at the reference view (a user who has been looking around; nrc-study: steady from frame 1).
 *  2. Equal time: `plainSpp=auto` (default) times one plain sample and one cache frame, each submitted alone (best effort, wall clock), and
 *     sets N = round(cache / plain sample) >= 1; or `plainSpp=<n>`.
 *  3. static: a cut to the reference view, then `frames` frames; checkpoints `checkpoints` (frame numbers after the cut). Stability: per-pixel
 *     mean |L_t - L_(t-1)| over frames `stableFrom`..`frames`, divided by (reference luminance + 0.01), averaged (nrc-study's measure, on the GPU,
 *     read once at the end).
 *  4. path: a cut to a start pose, a `path`-frame dolly + pan to the reference view (histories reproject along it), then a hold; checkpoints
 *     are frames after arrival (`pathCheckpoints`). The mid-path frame is uploaded too (no reference).
 *
 * Args: scene=sponza-white|hero-classroom|hero-sponza|<any registered scene: pass refFile= or ref=ours>  dn=k:v;diffuse.k:v (SVGF options, bench/realtime/denoiser-arg.ts)
 *       seed=<u32> (plain kernel + cache seed; default 0 / 1)  pathBoil=1 (path: boil + flashes per arm, `path_<arm>_boil|flash_*`)  pathUpload=<path frames whose final image is uploaded>
 *       res=960x540 (display = 2x)  warm=300  frames=64  checkpoints=1,4,16,64  stableFrom=16  path=48  pathCheckpoints=1,4,16  plainSpp=auto|n
 *       network=default|compact  infer=tiled|portable|sgm  precision=f16  steps=4  ref=mitsuba|ours  refFile=<url>  refSpp=4096  flip=1  upload=1  scenarios=static,path
 *       jitter=sampler|upscaler|centre (N11.2: who owns the camera jitter; `upscaler` = the upscaler core's per-frame offset through `integrator.cameraJitter: 'engine'`, tags nothing: run it twice and compare)
 *       sharpness=<0..1>  autoExposure=0|1  maxAccumulation=<n>  (upscaler A/B)
 *       denoiser=svgf|recurrent|oidn|oidn-fast|oidn-std|none  oidnAux=albedo+normal|albedo  stillSamples=8  hold=1  oidnStill=balanced|high
 *       model=hash (M7 / N7c: the hash grid in the network's place, `hg*` args as in nrc-study; the "nrc" arm is then the grid)
 *  5. coldstart (N11.6): per warm-up W in `warmups` (0,10,30,100,300): fresh network, W training frames at the view, a cut, then frames `coldFrames` (1,4).
 *     `loadArms=fresh,loaded,loaded+opt` (N11.9 follow-up, V475-V477) adds a saved-network arm: the network the warm-up trained is read back (weights, and the
 *     Adam state for `loaded+opt`) or taken from `netFile=<url>` (a `.ptnn` saved by `saveNet=<name>`; it must be this scene's and network's), then per arm:
 *     reset to a fresh network (`fresh`), or load it (`loaded` starts a new optimiser, `loaded+opt` continues the saved one), a cut, and `loadFrames` (1,2,4,8,16,32)
 *     frames of training and measuring (scenarios `cold-<arm>`; `loaded+opt` is `cold-loaded-opt`). `warmups=` (empty) skips the fresh-network W loop.
 *     Run it per denoiser (`denoiser=svgf|oidn`); the arms share the session and the reference.
 *  6. gate (N11.7, the warm-up gate): per arm in `gates` (`G` or `G:s`; default 0,150): a fresh network gated for G training frames (s steps per frame
 *     during the gate, default `steps`), then a start-up timeline of `gateFrames` (300) frames: the camera looks around near the reference view
 *     (a slow pan, so the moving-camera denoiser path runs and the network trains on nearby views); at each frame in `gateCheckpoints` a cut to the
 *     reference view and a measured single frame (both arms; the cache arm shows plain path tracing while its gate is closed). The training loss of
 *     the last step is read every `lossEvery` (10) frames. `gateUnseen=1` (default): after the timeline, a cut into the upper gallery's corridor
 *     (nrc-study's view C, never seen by the timeline) and frames 1 and 4 against our own `refCSpp` (2048) reference there (`refCFile=<url>` loads
 *     a saved one): is the gate per network, or does an unseen view need another one?
 *     Warm-up modes (N11.8 / N11.10): `gates=G:steps:mode:x[:rewarm]`, mode = gate | share | depth | local (see `parseGateArms`), `gateStages=denoised`,
 *     `unseenFrames=1,2,4,8,...` (frames measured after the cut into the corridor), `plainSpp=1` for the N11.7 ratios, `refCFile=<url>` to reuse a saved 16k corridor
 *     reference; per-frame `<tag>_f<N>_query_share` = queries / pixels (the cost proxy: 1 - share of the paths ran past the cache vertex).
 *  7. warmcost (N11.8 QUIET-PASS "warm-up ramps cost"): per mode in `warmModes` (gate,share,depth,local) and point in `warmPoints` (0.25,0.5,0.75: fractions
 *     of a `warmG` (300) frame window, `warmSteps` 16 steps per frame in it), a fresh network trained to the point (trainOnly, no image chain), then
 *     `session.timeStages(warmTimeFrames)` (10): `warmcost_<mode>_p<pct>_<stage>_ms` (+ `_progress_start` / `_progress_end`, `_query_share`). `warmRounds=n`
 *     repeats with the mode order reversed every round (median). `warmRampStart=0`, `warmLocal=40`. Needs no reference when it runs alone.
 * Timing rows are wall clock per submit (best effort); the quality numbers do not depend on timing once N is fixed.
 */
import type { PtLookAtCamera, PtMegakernel } from '@pmndrs/pathtracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { compareImages } from '../metrics/metrics.ts';
import { flipLdr } from '../metrics/flip.ts';
import { readPFM } from '../metrics/pfm.ts';
import type { Image } from '../src/adapter.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, uploadBlob, uploadImage, watchDevice } from '../runner/page-client.ts';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { sponzaWhite } from '../scenes/tier2/sponza-white.ts';
import { NrcPipelineSession, type ArmName } from '../nrc/pipeline-session.ts';
import { materialArgs } from '../nrc/cache.ts';
import { decodeNetworkFile, encodeNetworkFile, networkKey, sceneHash, usableNetwork, type SavedNetwork } from '../nrc/network-store.ts';
import { usableOptimizer } from '../nrc/optimizer-state.ts';
import { terminationArgs } from '../nrc/termination.ts';
import { hashGridArgs } from '../nrc/hash-grid.ts';
import { networkArg } from './mlp-common.ts';
import { readTextureR32f, readTextureRgba16f, resample, type DenoiserKind, type OidnArmSettings, type OidnQuality, type PipelineStage } from '../realtime/chain.ts';
import { parseDenoiserArg } from '../realtime/denoiser-arg.ts';
import { BoilMeter, tonemappedLuma } from '../realtime/boil.ts';
import { getScene } from '../scenes/index.ts';

let adapterSummary: AdapterSummary | null = null;

/** `jitter=sampler|upscaler|centre` (N11.2): who owns the camera jitter of both arms (one owner per pipeline). */
function jitterArg(v: string): 'sampler' | 'upscaler' | 'centre' {
  if (v !== 'sampler' && v !== 'upscaler' && v !== 'centre') throw new Error(`jitter=${v}: expected sampler, upscaler or centre`);
  return v;
}

/**
 * `denoiser=svgf` (default) | `recurrent` (the Denoiser's recurrent filter, N11.3) | `oidn` (small net until `stillSamples` still frames, then the standard net once, then held) | `oidn-fast` / `oidn-std`
 * (that net every frame, no hold) | `none`. Every OIDN mode denoises the progressive mean of the frames since the camera last moved (1 frame while
 * it moves), so a still camera's frame 16 is a 16-frame mean; `oidnAux=albedo+normal|albedo`, `stillSamples=8`, `hold=1`, `oidnStill=balanced|high`.
 */
function denoiserOptions(args: Record<string, string>): { denoise: DenoiserKind; oidn?: Partial<OidnArmSettings> } {
  const d = args.denoiser ?? 'svgf';
  const aux = args.oidnAux === 'albedo' ? 'albedo' : 'albedo+normal';
  if (d === 'oidn') return { denoise: 'oidn', oidn: { aux, stillSamples: numberArg(args, 'stillSamples', 8), hold: (args.hold ?? '1') === '1', ...(args.oidnStill ? { still: args.oidnStill as OidnQuality } : {}) } };
  if (d === 'oidn-fast') return { denoise: 'oidn', oidn: { aux, moving: 'fast', stillSamples: Infinity, hold: false } };
  if (d === 'oidn-std') return { denoise: 'oidn', oidn: { aux, moving: 'balanced', stillSamples: Infinity, hold: false } };
  if (d === 'none' || d === 'svgf' || d === 'recurrent') return { denoise: d };
  throw new Error(`denoiser must be svgf, recurrent, oidn, oidn-fast, oidn-std or none, got ${d}`);
}
let deviceErrors: string[] = [];

type WarmMode = 'gate' | 'share' | 'depth' | 'local';
interface GateArm { G: number; steps: number | undefined; mode: WarmMode; x: number | undefined; rewarm: boolean; tag: string }

/**
 * `gates=` entries: `G[:steps[:mode[:x[:rewarm]]]]`. G = warm-up frames (the gate / ramp window / boosted-step window), steps = training steps per
 * frame in the window, mode = gate | share | depth | local (N11.8 / N11.10), x = `rampStartFrames` (share, depth) or `localFrames` (local),
 * `rewarm` = restart the window at the cut into the unseen corridor (re-gate / re-ramp on a cut). Example:
 * `gates=0,38:16,38:16:share:8,38:16:depth:8,38:16:local:38,38:16:gate:0:rewarm`.
 */
function parseGateArms(spec: string): GateArm[] {
  return spec.split(',').map((a) => {
    const [g, st, mode = 'gate', x, rw] = a.split(':');
    if (!['gate', 'share', 'depth', 'local'].includes(mode)) throw new Error(`gates: unknown mode ${mode} in ${a}`);
    const G = Number(g);
    const steps = st ? Number(st) : undefined;
    const tag = `gate-g${G}${steps ? `s${steps}` : ''}${mode === 'gate' ? '' : `-${mode}${x ?? ''}`}${rw === 'rewarm' ? '-rewarm' : ''}`;
    return { G, steps, mode: mode as WarmMode, x: x ? Number(x) : undefined, rewarm: rw === 'rewarm', tag };
  });
}

/** `warmModes=` of the warmcost scenario (default all four). */
function warmModesArg(args: Record<string, string>): WarmMode[] {
  return (args.warmModes ?? 'gate,share,depth,local').split(',').filter(Boolean).map((m) => {
    if (!['gate', 'share', 'depth', 'local'].includes(m)) throw new Error(`warmModes: unknown mode ${m}`);
    return m as WarmMode;
  });
}

type Img = { width: number; height: number; channels: number; data: Float32Array };

async function fetchPfmOrNull(path: string): Promise<Img | null> {
  const r = await fetch(path);
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  const buf = new Uint8Array(await r.arrayBuffer());
  // Vite answers unknown paths with index.html (200): a PFM starts with "PF" or "Pf".
  if (buf[0] !== 0x50 || (buf[1] !== 0x46 && buf[1] !== 0x66)) return null;
  return readPFM(buf) as unknown as Img;
}

const lum = (d: Float32Array, i: number, c: number) => 0.2126 * (d[i * c] as number) + 0.7152 * (d[i * c + 1] as number) + 0.0722 * (d[i * c + 2] as number);

/** Our own reference: the plain path tracer (accumulating kernel, same scene settings) at `spp`, 1280x720, the reference camera. */
async function renderOwnReference(scene: SceneDesc, spp: number, camera = scene.camera as PtLookAtCamera): Promise<Img> {
  const adapter = new PtMegakernelAdapter({ nee: true });
  await adapter.load(scene);
  const kernel = adapter.renderer as PtMegakernel;
  const device = adapter.gpuContext!.device;
  kernel.setFilm(1280, 720);
  kernel.setCamera(camera);
  kernel.setLimits({ maxDepth: scene.integrator.maxDepth, ...(scene.integrator.rrStartDepth ? { rrStartDepth: scene.integrator.rrStartDepth } : {}) });
  kernel.setSeed(4242);
  {
    const e = device.createCommandEncoder();
    kernel.reset(e);
    device.queue.submit([e.finish()]);
  }
  // One ~0.5 s chunk in flight at a time (many queued batches can time the device out).
  for (let n = 0; n < spp; n += 8) {
    const e = device.createCommandEncoder();
    kernel.encode(e, Math.min(8, spp - n));
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
  }
  const img = await kernel.readImage();
  adapter.dispose();
  return { width: img.width, height: img.height, channels: 4, data: img.data };
}

try {
  const args = getArgs();
  const sceneId = args.scene ?? sponzaWhite.name;
  // Any registered scene (#27: sponza-lamps) works with `refFile=` / `ref=ours`; only sponza-white has a Mitsuba reference here.
  const scene = isInterior(sceneId) ? await loadInterior(sceneId) : sceneId === sponzaWhite.name ? sponzaWhite : getScene(sceneId);
  const [width, height] = (args.res ?? '960x540').split('x').map(Number) as [number, number];
  const displayWidth = 2 * width;
  const displayHeight = 2 * height;
  const warm = numberArg(args, 'warm', 300);
  const frames = numberArg(args, 'frames', 64);
  const checkpoints = (args.checkpoints ?? '1,4,16,64').split(',').map(Number).filter((f) => f <= frames);
  const stableFrom = numberArg(args, 'stableFrom', 16);
  const pathFrames = numberArg(args, 'path', 48);
  const pathCheckpoints = (args.pathCheckpoints ?? '1,4,16').split(',').map(Number);
  const steps = numberArg(args, 'steps', 4);
  const doFlip = numberArg(args, 'flip', 1) === 1;
  const doUpload = numberArg(args, 'upload', 1) === 1;
  const scenarios = (args.scenarios ?? 'static,path').split(',');
  const notes: Record<string, unknown> = {};
  const metrics: Record<string, number> = {};
  const rows: { scenario: string; frame: number; arm: ArmName; stage: PipelineStage; relMse: number; relBias: number; flip: number | null }[] = [];

  // 0. Reference. `ref=mitsuba` (default) needs the git-ignored Mitsuba PFM in this checkout (a 404 fails the run: the runner fails on
  // console errors); `refFile=<url>` loads a saved one; `ref=ours` renders our own.
  let ref: Img | null = null;
  let refSource = '';
  const mitsuba = `/bench/references/${scene.name}/mitsuba3-llvm_ad_rgb-4096spp.pfm`;
  // warmcost is timing only: alone it needs no reference (no fetch, no 404).
  const needRef = scenarios.some((s) => s !== 'warmcost');
  const refMode = !needRef ? 'none' : args.refFile ? 'file' : (args.ref ?? (isInterior(sceneId) ? 'ours' : 'mitsuba'));
  if (refMode === 'none') {
    refSource = 'none (warmcost only)';
  } else if (refMode === 'file') {
    ref = await fetchPfmOrNull(args.refFile as string);
    if (!ref) throw new Error(`refFile ${args.refFile}: not found`);
    refSource = `refFile ${args.refFile}`;
  } else if (refMode === 'mitsuba') {
    ref = await fetchPfmOrNull(mitsuba);
    if (!ref) throw new Error(`${mitsuba} is not in this checkout (references are git-ignored): pass ref=ours or refFile=<url>`);
    refSource = `Mitsuba 3 llvm_ad_rgb 4096 spp (${mitsuba})`;
  } else {
    const spp = numberArg(args, 'refSpp', 4096);
    const t0 = performance.now();
    ref = await renderOwnReference(scene, spp);
    refSource = `ours: plain megakernel, ${spp} spp, 1280x720`;
    notes.reference_render_s = (performance.now() - t0) / 1000;
    if (doUpload) await uploadImage(`reference-ours-${spp}spp`, ref as never);
  }
  notes.reference = refSource;
  const refRender = ref ? resample(ref, width, height) : null;
  const refDisplay = ref ? resample(ref, displayWidth, displayHeight) : null;
  const refFor = (stage: PipelineStage) => {
    const r = stage === 'final' ? refDisplay : refRender;
    if (!r) throw new Error('no reference loaded');
    return r;
  };

  // Session.
  const session = await NrcPipelineSession.create({
    scene,
    width,
    height,
    displayWidth,
    displayHeight,
    infer: args.infer ?? 'tiled',
    precision: args.precision === 'f32' ? 'f32' : 'f16',
    cache: { stepsPerFrame: steps, ...(args.seed !== undefined ? { seed: Number(args.seed) } : {}), ...((scenarios.includes('gate') && parseGateArms(args.gates ?? '0,150').some((a) => a.mode !== 'gate')) || (scenarios.includes('warmcost') && warmModesArg(args).some((m) => m !== 'gate')) ? { warmupKernel: true } : {}), network: networkArg(args.network), ...materialArgs(args.factorization, args.materialInputs, args.directionInput), ...terminationArgs(args), ...(args.model === 'hash' ? { model: 'hash' as const, hash: hashGridArgs(args) } : {}) },
    ...denoiserOptions(args),
    // `dn=k:v;diffuse.k:v`: SVGF options of both arms (bench/realtime/denoiser-arg.ts), as in realtime-pipeline.
    ...(args.dn ? { denoiser: parseDenoiserArg(args.dn) } : {}),
    ...(args.jitter ? { jitter: jitterArg(args.jitter) } : {}),
    // Upscaler A/B knobs (defaults: the upscaler's own: sharpness 0.8, auto exposure, 24 frames).
    upscaler: {
      ...(args.sharpness !== undefined ? { sharpness: Number(args.sharpness) } : {}),
      ...(args.autoExposure !== undefined ? { autoExposure: args.autoExposure === '1' } : {}),
      ...(args.maxAccumulation !== undefined ? { maxAccumulation: Number(args.maxAccumulation) } : {}),
    },
  });
  const device = session.device;
  // `seed=<u32>` (#27 multi-seed A/Bs; pass hashed seeds): the plain kernel's seed and the cache's (network init, trainer, cache render). Default: 0 / 1.
  if (args.seed !== undefined) session.plain.setSeed(Number(args.seed));
  adapterSummary = session.adapter.gpuContext!.summary;
  deviceErrors = watchDevice(device);
  const refCam = scene.camera as PtLookAtCamera;
  notes.infer = session.inferDescription;
  notes.denoiser = session.arms.plain.kind === 'oidn' ? `oidn ${JSON.stringify(session.arms.plain.oidn)}` : session.arms.plain.kind === 'svgf' || session.arms.plain.kind === 'recurrent' ? session.arms.plain.denoiser.name : 'none';
  await session.arms.plain.ready();

  // 1. Warm-up at the reference view.
  session.cutNext();
  for (let f = 0; f < warm; f += 25) {
    session.trainOnly(refCam, Math.min(25, warm - f));
    await device.queue.onSubmittedWorkDone();
  }

  // The saved network (N11.9 follow-up): what the warm-up trained, read back before any scenario resets it, or a file from an earlier run.
  const loadArms = (args.loadArms ?? '').split(',').filter(Boolean);
  let savedNetwork: SavedNetwork | undefined;
  if (loadArms.some((a) => a !== 'fresh') || args.saveNet) {
    if (!session.cache.canExportNetwork) throw new Error('loadArms / saveNet need an MLP cache without spatial features');
    const key = networkKey({ sceneHash: await sceneHash(scene), network: JSON.stringify([networkArg(args.network), materialArgs(args.factorization, args.materialInputs, args.directionInput)]), maxDepth: NrcPipelineSession.limits(session.options).maxDepth, fingerprint: session.adapter.debug.copy.fingerprint, target: session.cache.networkIdentity() });
    if (args.netFile) {
      const response = await fetch(args.netFile);
      if (!response.ok) throw new Error(`netFile ${args.netFile}: HTTP ${response.status}`);
      const file = decodeNetworkFile(new Uint8Array(await response.arrayBuffer()));
      if (!usableNetwork(file, key, file.lighting, session.cache.weightCount)) throw new Error(`netFile ${args.netFile} is not this scene's / network's (key ${(file as SavedNetwork).key} vs ${key}) or is empty`);
      savedNetwork = file;
      notes.savedNetwork = `file ${args.netFile}, ${savedNetwork.trained.steps} steps${savedNetwork.optimizer ? ', with the optimiser' : ''}`;
    } else {
      savedNetwork = { key, lighting: 'study', savedAt: Date.now(), ...(await session.cache.exportNetwork({ optimizer: true })) };
      notes.savedNetwork = `read back after the ${warm}-frame warm-up (${savedNetwork.trained.steps} steps)`;
    }
    if (args.saveNet) notes.savedNetworkFile = await uploadBlob(args.saveNet, 'ptnn', encodeNetworkFile(savedNetwork));
  }

  // 2. Equal time.
  const t = await session.timeStages(20);
  for (const [k, v] of Object.entries(t)) metrics[`time_${k}${k === 'equalSpp' ? '' : '_ms'}`] = v;
  session.plainSpp = args.plainSpp && args.plainSpp !== 'auto' ? Math.max(1, Math.round(Number(args.plainSpp))) : (t.equalSpp as number);
  metrics.plain_spp = session.plainSpp;
  notes.timing = 'wall clock per submit + onSubmittedWorkDone, median of 20 after 3 warm-up: BEST EFFORT (queue for the quiet pass)';

  const gateStages = (args.gateStages ?? 'raw,denoised,final').split(',') as PipelineStage[];
  const measure = async (scenario: string, frame: number, upload: boolean, only?: readonly PipelineStage[]): Promise<void> => {
    await device.queue.onSubmittedWorkDone();
    for (const arm of ['plain', 'nrc'] as const)
      for (const stage of (only ?? ['raw', 'denoised', 'final']) as readonly PipelineStage[]) {
        const img = await readTextureRgba16f(device, session.arms[arm].stage(stage));
        const r = refFor(stage);
        const m = compareImages(img as unknown as Image, r as unknown as Image);
        const flip = doFlip ? flipLdr(img as unknown as Image, r as unknown as Image).mean : null;
        rows.push({ scenario, frame, arm, stage, relMse: m.relMse, relBias: m.relBias, flip });
        const key = `${scenario}_f${frame}_${arm}_${stage}`;
        metrics[`${key}_relmse`] = m.relMse;
        metrics[`${key}_relbias`] = m.relBias;
        if (flip !== null) metrics[`${key}_flip`] = flip;
        if (upload && doUpload) await uploadImage(`${scenario}-f${frame}-${arm}-${stage}`, img);
      }
  };

  const stability = async (scenario: string): Promise<void> => {
    for (const arm of ['plain', 'nrc'] as const) {
      const f = await session.arms[arm].readFlicker();
      for (const stage of ['raw', 'denoised', 'final'] as const) {
        const { map, width: fw, height: fh, changes } = f[stage];
        const r = refFor(stage);
        if (r.width !== fw || r.height !== fh) throw new Error('stability: size mismatch');
        let s = 0;
        for (let i = 0; i < map.length; i++) s += (map[i] as number) / (lum(r.data, i, r.channels) + 0.01);
        metrics[`${scenario}_${arm}_${stage}_flicker`] = s / map.length;
        metrics[`${scenario}_flicker_frames`] = changes;
      }
    }
  };

  // 3. Static view.
  if (scenarios.includes('static')) {
    session.cutNext();
    for (let f = 1; f <= frames; f++) {
      await session.frame(refCam, { train: true });
      if (f === stableFrom) {
        session.arms.plain.startFlicker();
        session.arms.nrc.startFlicker();
      }
      if (f >= stableFrom) {
        session.arms.plain.stepFlicker();
        session.arms.nrc.stepFlicker();
      }
      if (checkpoints.includes(f)) await measure('static', f, f === 1 || f === checkpoints[checkpoints.length - 1]);
      else await device.queue.onSubmittedWorkDone(); // one frame in flight
    }
    if (frames > stableFrom) await stability('static');
    // The cache's light lands in the right plane (nrc-pipeline.md §2): diffuse × albedo + specular × specFactor + emission = beauty, per pixel.
    for (const [name, k] of [['plain', session.plain], ['nrc', session.cache.render]] as const) {
      const fr = await k.readFrame();
      let worst = 0;
      let sum = 0;
      let beauty = 0;
      const n = fr.width * fr.height;
      for (let i = 0; i < n; i++)
        for (let c = 0; c < 3; c++) {
          const j = i * 4 + c;
          const recomposed = (fr.diffuse[j] as number) * (fr.albedo[j] as number) + (fr.specular[j] as number) * (fr.specularFactor[j] as number) + (fr.emission[j] as number);
          const b = fr.radiance[j] as number;
          beauty += b;
          const e = Math.abs(recomposed - b) / (Math.abs(b) + 1e-3);
          worst = Math.max(worst, e);
          sum += e;
        }
      metrics[`plane_identity_${name}_max_rel`] = worst;
      metrics[`plane_identity_${name}_mean_rel`] = sum / (3 * n);
      // Non-zero, so an exact 0 above is not an empty read (sponza-white's albedo 0.5 makes divide-then-multiply bit-exact).
      metrics[`plane_identity_${name}_beauty_mean`] = beauty / (3 * n);
    }
  }

  // 4. Camera path: dolly + pan into the reference view, then hold.
  if (scenarios.includes('path')) {
    const startPos: [number, number, number] = [refCam.position[0] + 2.0, refCam.position[1] + 0.4, refCam.position[2] + 1.2];
    const startTarget: [number, number, number] = [refCam.target[0], refCam.target[1] - 0.4, refCam.target[2] + 2.0];
    const lerp = (a: readonly number[], b: readonly number[], s: number) => a.map((v, i) => v + (b[i]! - v) * s) as [number, number, number];
    const camAt = (s: number): PtLookAtCamera => {
      const k = s * s * (3 - 2 * s);
      return { ...refCam, position: lerp(startPos, refCam.position, k), target: lerp(startTarget, refCam.target, k) };
    };
    const hold = Math.max(...pathCheckpoints);
    // #27: boil and single-frame flashes (bench/realtime/boil.ts) of the moving frames, per arm, final (display) and denoised (render) stage; `pathUpload=f,..`
    // uploads those path frames' final images. `pathBoil=0` skips the readbacks.
    const doBoil = numberArg(args, 'pathBoil', 1) === 1;
    const pathUpload = (args.pathUpload ?? '').split(',').filter(Boolean).map(Number);
    const meters = { plain: { final1: new BoilMeter(1, 2), den1: new BoilMeter(1, 1) }, nrc: { final1: new BoilMeter(1, 2), den1: new BoilMeter(1, 1) } };
    session.cutNext();
    for (let f = 0; f < pathFrames; f++) {
      await session.frame(camAt(f / (pathFrames - 1)), { train: true });
      if (f === Math.floor(pathFrames / 2) && doUpload) {
        await device.queue.onSubmittedWorkDone();
        for (const arm of ['plain', 'nrc'] as const) for (const stage of ['raw', 'denoised', 'final'] as const) await uploadImage(`path-mid-${arm}-${stage}`, await readTextureRgba16f(device, session.arms[arm].stage(stage)));
      } else await device.queue.onSubmittedWorkDone();
      if (doBoil || pathUpload.includes(f))
        for (const arm of ['plain', 'nrc'] as const) {
          const a = session.arms[arm];
          const fin = await readTextureRgba16f(device, a.stage('final'));
          if (pathUpload.includes(f)) await uploadImage(`path-f${f}-${arm}-final`, fin);
          if (!doBoil) continue;
          const den = await readTextureRgba16f(device, a.stage('denoised'));
          const mo = await readTextureRgba16f(device, a.tex.motion);
          const motion = new Float32Array(width * height * 2);
          for (let i = 0; i < width * height; i++) {
            motion[i * 2] = mo.data[i * 4] as number;
            motion[i * 2 + 1] = mo.data[i * 4 + 1] as number;
          }
          const guides = { motion, viewZ: await readTextureR32f(device, a.tex.viewZ), motionZ: await readTextureR32f(device, a.tex.motionZ), mw: width, mh: height };
          if (f === 0) for (const m of Object.values(meters[arm])) m.restart();
          meters[arm].final1.push({ luma: tonemappedLuma(fin.data, displayWidth, displayHeight), width: displayWidth, height: displayHeight, ...guides });
          meters[arm].den1.push({ luma: tonemappedLuma(den.data, width, height), width, height, ...guides });
        }
      if (f === pathFrames - 1) {
        session.arms.plain.startFlicker();
        session.arms.nrc.startFlicker();
      }
    }
    // The last path frame is the reference pose: arrival frame 1 is the first frame AFTER the path (the hold).
    for (let h = 1; h <= hold; h++) {
      await session.frame(refCam, { train: true });
      session.arms.plain.stepFlicker();
      session.arms.nrc.stepFlicker();
      if (pathCheckpoints.includes(h)) await measure('path', h, h === pathCheckpoints[0]);
      else await device.queue.onSubmittedWorkDone();
    }
    await stability('path');
    if (doBoil)
      for (const arm of ['plain', 'nrc'] as const)
        for (const [name, m] of Object.entries(meters[arm])) {
          const r = m.result();
          metrics[`path_${arm}_boil_${name}`] = r.boil;
          metrics[`path_${arm}_boil_${name}_valid`] = r.validFrac;
          for (const [k, fl] of Object.entries(r.flash)) {
            metrics[`path_${arm}_flash_up_${name}_k${k}`] = fl.up;
            metrics[`path_${arm}_flash_spike_${name}_k${k}`] = fl.spike;
          }
        }
  }

  // 5. Cold start (N11.6): a fresh network trained W frames at the view, then a cut and single frames (the cache keeps training). Plain does not
  // depend on W; it is measured each time as the noise control. The global `warm` and the timing pass are irrelevant here (fresh network).
  if (scenarios.includes('coldstart')) {
    const warmups = (args.warmups ?? '0,10,30,100,300').split(',').filter((w) => w !== '').map(Number);
    const coldFrames = (args.coldFrames ?? '1,4').split(',').map(Number);
    for (const W of warmups) {
      session.cache.resetNetwork();
      session.cutNext();
      for (let f = 0; f < W; f += 25) {
        session.trainOnly(refCam, Math.min(25, W - f));
        await device.queue.onSubmittedWorkDone();
      }
      session.cutNext();
      for (let f = 1; f <= Math.max(...coldFrames); f++) {
        await session.frame(refCam, { train: true });
        if (coldFrames.includes(f)) await measure(`cold-w${W}`, f, false);
        else await device.queue.onSubmittedWorkDone();
      }
    }
  }

  // 5b. Saved-network arms (N11.9 follow-up): the same cut-and-measure curve for a fresh network, a loaded one with a new optimiser and a loaded one that
  // continues the saved Adam state. Both loaded arms start from the same weights, so a difference between them is the optimiser's.
  if (scenarios.includes('coldstart') && loadArms.length) {
    const loadFrames = (args.loadFrames ?? '1,2,4,8,16,32').split(',').map(Number);
    for (const arm of loadArms) {
      if (arm !== 'fresh' && arm !== 'loaded' && arm !== 'loaded+opt') throw new Error(`loadArms: ${arm} is not fresh, loaded or loaded+opt`);
      session.cache.resetNetwork();
      if (arm !== 'fresh') {
        const saved = savedNetwork!;
        if (arm === 'loaded+opt' && !usableOptimizer(saved.optimizer, session.cache.weightCount)) throw new Error('loadArms=loaded+opt: the saved network has no optimiser state');
        session.cache.loadWeights(saved.weights, saved.trained, arm === 'loaded+opt' ? saved.optimizer : undefined);
      }
      session.cutNext();
      const name = `cold-${arm.replace('+', '-')}`;
      for (let f = 1; f <= Math.max(...loadFrames); f++) {
        await session.frame(refCam, { train: true });
        if (loadFrames.includes(f)) await measure(name, f, f === 1);
        else await device.queue.onSubmittedWorkDone();
      }
    }
  }

  // 6. Warm-up gate (N11.7): start-up timelines from a fresh network, gated or not.
  if (scenarios.includes('gate')) {
    const gateArms = parseGateArms(args.gates ?? '0,150');
    const unseenFrames = (args.unseenFrames ?? '1,4').split(',').map(Number);
    const T = numberArg(args, 'gateFrames', 300);
    const cps = (args.gateCheckpoints ?? '1,10,30,60,100,150,151,155,200,300').split(',').map(Number).filter((f) => f <= T);
    const lossEvery = numberArg(args, 'lossEvery', 10);
    // Looking around near the reference view: yaw +-10 degrees and a 0.5 m sway, one cycle per 120 frames.
    const look = (t: number): PtLookAtCamera => {
      const a = (2 * Math.PI * t) / 120;
      const yaw = ((10 * Math.PI) / 180) * Math.sin(a);
      const d = [refCam.target[0] - refCam.position[0], refCam.target[1] - refCam.position[1], refCam.target[2] - refCam.position[2]] as [number, number, number];
      const pos: [number, number, number] = [refCam.position[0], refCam.position[1], refCam.position[2] + 0.5 * Math.sin(0.5 * a)];
      const tgt: [number, number, number] = [pos[0] + d[0] * Math.cos(yaw) - d[2] * Math.sin(yaw), pos[1] + d[1], pos[2] + d[0] * Math.sin(yaw) + d[2] * Math.cos(yaw)];
      return { ...refCam, position: pos, target: tgt };
    };
    // Unseen view: our own reference there (the Mitsuba references only cover the scene camera).
    const viewC: PtLookAtCamera = sceneId === 'hero-classroom'
      ? { ...refCam, position: [refCam.position[0] - 1, refCam.position[1], refCam.position[2]], target: refCam.target }
      : { ...refCam, position: [-8, 4.95, -4.5], target: [10, 4.95, -4.5] };
    let refC: Img | null = null;
    if ((args.gateUnseen ?? '1') === '1') {
      if (args.refCFile) {
        refC = await fetchPfmOrNull(args.refCFile);
        if (!refC) throw new Error(`refCFile ${args.refCFile}: not found`);
        notes.reference_unseen = `refCFile ${args.refCFile}`;
      } else {
        const spp = numberArg(args, 'refCSpp', 2048);
        const t0 = performance.now();
        refC = await renderOwnReference(scene, spp, viewC);
        notes.reference_unseen = `ours: plain megakernel, ${spp} spp, 1280x720, view C ${JSON.stringify(viewC.position)} -> ${JSON.stringify(viewC.target)}`;
        notes.reference_unseen_render_s = (performance.now() - t0) / 1000;
        if (doUpload) await uploadImage(`reference-ours-corridor-${spp}spp`, refC as never);
      }
    }
    const refCRender = refC ? resample(refC, width, height) : null;
    const refCDisplay = refC ? resample(refC, displayWidth, displayHeight) : null;
    const lossCurves: Record<string, [number, number, number][]> = {};
    for (const arm of gateArms) {
      const { G, tag } = arm;
      session.setGate(G, arm.steps ?? 0);
      session.setWarmup({ mode: arm.mode, ...(arm.mode === 'local' ? { localFrames: arm.x ?? 40 } : { rampStart: arm.x ?? 0 }) });
      session.cache.resetNetwork();
      session.cutNext();
      const curve: [number, number, number][] = [];
      for (let t = 1; t <= T; t++) {
        const warming = session.cache.warming;
        if (cps.includes(t)) {
          session.cutNext();
          await session.frame(refCam, { train: true });
          metrics[`${tag}_f${t}_warming`] = warming ? 1 : 0;
          metrics[`${tag}_f${t}_trained_steps`] = session.cache.trained.steps;
          await measure(tag, t, false, gateStages);
          metrics[`${tag}_f${t}_query_share`] = (await session.cache.readQueryCount()) / (width * height);
          session.cutNext();
        } else {
          await session.frame(look(t), { train: true });
          await device.queue.onSubmittedWorkDone(); // one frame in flight
        }
        if (t % lossEvery === 0 || t <= 3) {
          const { loss } = await session.cache.readLoss();
          curve.push([t, session.cache.trained.steps, loss]);
        }
      }
      lossCurves[tag] = curve;
      for (const [t, , loss] of curve) metrics[`${tag}_loss_f${t}`] = loss;
      // The cut into the unseen corridor (the gate has long opened: per network, not per view?).
      if (refCRender && refCDisplay) {
        const scenario = `${tag}-unseen`;
        session.cutNext();
        if (arm.rewarm) session.cache.rewarm();
        for (let f = 1; f <= Math.max(...unseenFrames); f++) {
          await session.frame(viewC, { train: true });
          await device.queue.onSubmittedWorkDone();
          if (!unseenFrames.includes(f)) continue;
          metrics[`${scenario}_f${f}_query_share`] = (await session.cache.readQueryCount()) / (width * height);
          for (const armName of ['plain', 'nrc'] as const)
            for (const stage of gateStages) {
              const img = await readTextureRgba16f(device, session.arms[armName].stage(stage));
              const r = stage === 'final' ? refCDisplay : refCRender;
              const m = compareImages(img as unknown as Image, r as unknown as Image);
              const flip = doFlip ? flipLdr(img as unknown as Image, r as unknown as Image).mean : null;
              rows.push({ scenario, frame: f, arm: armName, stage, relMse: m.relMse, relBias: m.relBias, flip });
              const key = `${scenario}_f${f}_${armName}_${stage}`;
              metrics[`${key}_relmse`] = m.relMse;
              metrics[`${key}_relbias`] = m.relBias;
              if (flip !== null) metrics[`${key}_flip`] = flip;
              if (f === 1 && doUpload && stage !== 'raw') await uploadImage(`${scenario}-f${f}-${armName}-${stage}`, img);
            }
        }
      }
    }
    session.setGate(0);
    session.setWarmup({ mode: 'gate' });
    notes.lossCurves = lossCurves;
  }

  // 7. Warm-up ramp cost (N11.8, QUIET-PASS): per mode and window progress point, the per-stage wall times of `session.timeStages` at the reference
  // view. A fresh network is trained (no image chain) to just before the point, so the timing window (`warmTimeFrames` + 3, it trains too) is centred
  // on it; the progress before / after the window and the last frame's query share (queries / pixels, the cost proxy) are reported with it.
  if (scenarios.includes('warmcost')) {
    const modes = warmModesArg(args);
    const points = (args.warmPoints ?? '0.25,0.5,0.75').split(',').filter(Boolean).map(Number);
    const G = numberArg(args, 'warmG', 300);
    const wSteps = numberArg(args, 'warmSteps', 16);
    const timeFrames = numberArg(args, 'warmTimeFrames', 10);
    const rounds = numberArg(args, 'warmRounds', 1);
    const rampStart = numberArg(args, 'warmRampStart', 0);
    const localFrames = numberArg(args, 'warmLocal', 40);
    const drift = timeFrames + 3;
    const values: Record<string, number[]> = {};
    const push = (k: string, v: number) => (values[k] ??= []).push(v);
    for (let round = 0; round < rounds; round++) {
      // Interleaved: the mode order reverses every round (ABBA), points stay in order within a mode.
      const order = round % 2 === 0 ? modes : [...modes].reverse();
      for (const mode of order)
        for (const p of points) {
          const tag = `warmcost_${mode}_p${Math.round(p * 100)}`;
          session.setGate(G, wSteps);
          session.setWarmup({ mode, ...(mode === 'local' ? { localFrames } : { rampStart }) });
          session.cache.resetNetwork();
          session.cutNext();
          const target = Math.max(0, Math.round(p * G) - Math.floor(drift / 2));
          for (let f = 0; f < target; f += 25) {
            session.trainOnly(refCam, Math.min(25, target - f));
            await device.queue.onSubmittedWorkDone();
          }
          push(`${tag}_progress_start`, session.cache.rampProgress);
          push(`${tag}_trained_frames_start`, session.cache.trained.frames);
          const t = await session.timeStages(timeFrames);
          push(`${tag}_progress_end`, session.cache.rampProgress);
          push(`${tag}_query_share`, (await session.cache.readQueryCount()) / (width * height));
          for (const [k, v] of Object.entries(t)) push(`${tag}_${k}${k === 'equalSpp' ? '' : '_ms'}`, v);
        }
    }
    const med = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] as number;
    for (const [k, v] of Object.entries(values)) metrics[k] = med(v);
    if (rounds > 1) notes.warmcostRounds = Object.fromEntries(Object.entries(values).filter(([k]) => k.endsWith('_ms')).map(([k, v]) => [k, `${Math.min(...v).toFixed(3)}..${Math.max(...v).toFixed(3)}`]));
    notes.warmcost = `modes ${modes.join(',')}, points ${points.join(',')} of a ${G}-frame window (${wSteps} steps/frame in it, rampStart ${rampStart}, localFrames ${localFrames}), timeStages(${timeFrames}) per cell, median over ${rounds} round(s): wall clock per submit, BEST EFFORT`;
    session.setGate(0);
    session.setWarmup({ mode: 'gate' });
  }

  // Equal-time table (markdown) for the write-up.
  const fmt = (v: number | null, d = 3) => (v === null ? '—' : v < 0.01 && v !== 0 ? v.toExponential(2) : v.toFixed(d));
  const lines = ['| scenario | frame | stage | plain relMSE | NRC relMSE | ratio | plain FLIP | NRC FLIP | plain bias | NRC bias |', '|---|---|---|---|---|---|---|---|---|---|'];
  for (const r of rows.filter((x) => x.arm === 'plain')) {
    const n = rows.find((x) => x.arm === 'nrc' && x.scenario === r.scenario && x.frame === r.frame && x.stage === r.stage)!;
    lines.push(`| ${r.scenario} | ${r.frame} | ${r.stage} | ${fmt(r.relMse)} | ${fmt(n.relMse)} | ${(r.relMse / n.relMse).toFixed(2)}× | ${fmt(r.flip)} | ${fmt(n.flip)} | ${(100 * r.relBias).toFixed(1)}% | ${(100 * n.relBias).toFixed(1)}% |`);
  }
  notes.table = lines.join('\n');
  const flick = ['| scenario | stage | plain flicker | NRC flicker | ratio |', '|---|---|---|---|---|'];
  for (const sc of ['static', 'path'])
    for (const st of ['raw', 'denoised', 'final']) {
      const a = metrics[`${sc}_plain_${st}_flicker`];
      const b = metrics[`${sc}_nrc_${st}_flicker`];
      if (a !== undefined && b !== undefined) flick.push(`| ${sc} | ${st} | ${fmt(a, 4)} | ${fmt(b, 4)} | ${(a / b).toFixed(2)}× |`);
    }
  notes.stabilityTable = flick.join('\n');
  console.log(notes.table);
  console.log(notes.stabilityTable);

  reportResult(
    { scene: scene.name, renderer: 'nrc-pipeline-study', config: { jitter: args.jitter ?? 'sampler', model: session.cache.settings.model, materialInputs: session.cache.settings.materialInputs, factorization: session.cache.settings.factorization, directionInput: session.cache.settings.directionInput, ...(session.cache.hash ? { hash: session.cache.hash.settings } : { network: session.cache.settings.network, shape: session.cache.mlp!.shape }), denoiser: notes.denoiser, width, height, displayWidth, displayHeight, warm, frames, checkpoints, stableFrom, pathFrames, pathCheckpoints, steps, plainSpp: session.plainSpp, infer: session.inferDescription, reference: refSource }, valid: deviceErrors.length === 0, metrics, notes },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
