/**
 * Sponza god rays (experimental): sun shafts through the atrium's roof opening and arcades, in thin homogeneous fog, denoised with OIDN.
 *
 * Intel's 2022 Sponza in pmndrs' web build (`@pmndrs/sponza`: the ultra-light building and its curtains, 16.3 MB from jsDelivr at a pinned version, textured) with one
 * closed box of fog filling the building (a medium-boundary material, the same construction as the Fog example). The sun comes in over the open courtyard: the fog it
 * crosses scatters light towards the camera, so the shafts show. `?sponza=khronos` loads the scene this example had before (Crytek's Sponza from Khronos'
 * glTF-Sample-Assets, 52.7 MB) with its own fog box, camera, sun and lamp, for comparison.
 * The camera starts INSIDE the fog box, so `volumes.cameraMedium` names the medium its rays start in (nothing else tells the kernel).
 *
 * The view is split like the Fog example: each half has its own estimator at the same sample count. In thin fog most rays never collide, so the plain
 * estimator leaves the shafts as noise; `forcedNee` adds one light sample per free-flight segment and `equiangular` draws that distance around the lamp.
 * "OIDN" runs Intel's denoiser (`denoiser` package, colour only: the volume kernels write no albedo / normal AOVs, `volumes` refuses `aovs`) on each half's
 * accumulated mean once it reaches the chosen sample count, and shows the result in place of the noisy mean; a camera or setting change drops it again.
 *
 * Alpha geometry is left out (Intel's blended dirt decals; Crytek's masked plants and chains): a volume kernel does not support alpha MASK yet (CLAUDE.md, Traps).
 *
 * Intel Sponza (2022), Intel Corporation, CC BY 4.0. Optimised for the web by pmndrs.
 */
import { buildGpuScene, loadGltf, type GltfSceneInput, type GpuScene, type RtMaterialInput } from '@pmndrs/raytracer';
import { ptMediumFrom, type PtIntegratorOptions } from '@pmndrs/pathtracer';
import { box, mesh } from '../../shared/cornell.ts';
import { canvasLabels } from '../../shared/canvas-labels.ts';
import { defineExample, type ExampleContext } from '../../shared/example.ts';
import { ASSETS, sunFrom } from '../../shared/models.ts';
import { dropAlphaMeshes, loadSponza, SPONZA_CREDIT } from '../../shared/sponza.ts';
import { OrbitCamera } from '../../shared/orbit.ts';
import { ProgressiveRenderer } from '../../shared/progressive.ts';
import { Oidn } from './oidn.ts';

type V3 = [number, number, number];
type Estimator = 'plain' | 'forced' | 'equiangular';
const isEstimator = (e: string | null): e is Estimator => e === 'plain' || e === 'forced' || e === 'equiangular';
const NAMES: Record<Estimator, string> = { plain: 'Plain (collisions only)', forced: 'Forced in-scatter NEE', equiangular: 'Forced + equiangular lamp' };
const NOTE = 'Both halves have the same sample count. The plain half samples the sun only at real collisions in the fog; the forced half samples it along every free-flight segment. With OIDN on, each half is denoised once it has reached the chosen sample count.';

const query = new URLSearchParams(location.search);
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Everything that depends on which building is loaded. Both models are in metres, +y up, with the long axis along x. */
interface Setup {
  name: string;
  /** The attribution the model's licence asks for (shown in the stats box). */
  credit: string;
  /** The model without alpha geometry (a volume kernel has no alpha MASK), as one scene-copy input. */
  load(): Promise<GltfSceneInput>;
  /** The closed box of fog. */
  fogMin: V3;
  fogMax: V3;
  camera: { position: V3; target: V3; yFovDeg: number };
  sunElevation: number;
  sunAzimuth: number;
  sun: number;
  sky: number;
  density: number;
  exposure: number;
  /** Centre of the hanging lamp (a square facing down, `lampSize` on a side). */
  lamp: V3;
  lampSize: number;
  lampPower: number;
  /** Length of the fog along the building's long axis, for the optical-depth readout. */
  length: number;
}

const SETUPS: Record<'intel' | 'khronos', Setup> = {
  /**
   * Intel's Sponza: the roofed building is x -17..11, z -8.5..8 and 16 to 18 m high; the open courtyard in its middle is a slot x -8..8.5, z -2.6..2.1
   * with a two-storey arcade around it. The fog box is the building's whole inside up to 13 m (its faces sit in the outer walls, never seen).
   * The courtyard is a well 4.7 m wide and 16 m deep, so no sun reaches its floor from the side; this one comes in diagonally (towards +x and -z) and lights the
   * far wall down to the upper gallery, and the camera stands on the courtyard floor in the shade looking up through the sheet of lit fog, 50 degrees off the sun
   * (straight into it the forward-scattering fog whites out the frame).
   */
  intel: {
    name: query.get('curtains') === '0' ? 'Intel Sponza (ultra-light)' : 'Intel Sponza (ultra-light) + curtains',
    credit: SPONZA_CREDIT,
    // `?curtains=0` leaves the add-on out (the building alone: 0.70 M triangles instead of 1.22 M).
    load: async () => dropAlphaMeshes(await loadSponza(query.get('curtains') === '0' ? ['ultra-light'] : ['ultra-light', 'curtains'], { instancing: query.get('instancing') === 'keep' ? 'keep' : 'bake' })),
    fogMin: [-16.0, 0.02, -8.2],
    fogMax: [10.3, 13.0, 7.8],
    camera: { position: [6, 1.7, 0], target: [-6, 6, -1.5], yFovDeg: 62 },
    sunElevation: 62, sunAzimuth: -40, sun: 45, sky: 0.3, density: 0.04, exposure: 2.5,
    lamp: [-0.5, 3.0, 0.9], lampSize: 0.3, lampPower: 60,
    length: 26.3,
  },
  /** Crytek's Sponza (Khronos glTF-Sample-Assets): the atrium's inside is x -11.4..10.4, z -5.2..4.6, floor at y 0, the roof edge at about 10.2 m. The fog box is inset by 5 cm. */
  khronos: {
    name: 'Crytek Sponza (Khronos glTF-Sample-Assets)',
    credit: 'Sponza by Crytek (2016), via Khronos glTF-Sample-Assets.',
    load: async () => dropAlphaMeshes(await loadGltf(`${ASSETS}Sponza/glTF/Sponza.gltf`)),
    fogMin: [-11.35, 0.02, -5.1],
    fogMax: [10.35, 10.15, 4.5],
    camera: { position: [-6.5, 1.7, 0.3], target: [8, 3.2, 0], yFovDeg: 62 },
    sunElevation: 40, sunAzimuth: 60, sun: 60, sky: 0.25, density: 0.04, exposure: 2.5,
    lamp: [-1.0, 3.0, 1.2], lampSize: 0.3, lampPower: 60,
    length: 21.7,
  },
};
/** `?sponza=khronos` keeps the old scene selectable; anything else is Intel's. */
const SETUP = SETUPS[query.get('sponza') === 'khronos' ? 'khronos' : 'intel'];
const num = (key: string, fallback: number): number => (query.get(key) === null ? fallback : Number(query.get(key)));

defineExample(async (ctx) => {
  const { device, pane, canvas } = ctx;
  const scale = Number(query.get('scale') ?? 0);
  if (scale > 0) ctx.setRenderScale(scale);
  const est = query.get('estimator');
  const params = {
    density: num('density', SETUP.density), g: 0.7, albedo: 0.9, sunElevation: num('el', SETUP.sunElevation), sunAzimuth: num('az', SETUP.sunAzimuth), sun: num('sun', SETUP.sun), sky: num('sky', SETUP.sky), exposure: num('exposure', SETUP.exposure),
    lamp: query.get('lamp') !== '0', lampPower: SETUP.lampPower, left: (isEstimator(est) ? est : 'plain') as Estimator, right: (isEstimator(est) ? est : 'equiangular') as Estimator,
    /** Where the split is, as a fraction of the width (1 = only the left estimator). */
    split: isEstimator(est) ? 1 : 0.5,
    maxDepth: 5,
    oidn: query.get('oidn') !== '0', oidnSamples: Number(query.get('oidnSpp') ?? 32),
  };

  ctx.progress(`Loading ${SETUP.name}…`);
  const loadStart = performance.now();
  const atrium = await SETUP.load();
  const loadMs = performance.now() - loadStart;
  ctx.stats.set('model', SETUP.credit);
  const cam = SETUP.camera, FOG_MIN = SETUP.fogMin, FOG_MAX = SETUP.fogMax;
  const orbit = new OrbitCamera(canvas, {
    position: [num('cx', cam.position[0]), num('cy', cam.position[1]), num('cz', cam.position[2])], target: [num('tx', cam.target[0]), num('ty', cam.target[1]), num('tz', cam.target[2])], up: [0, 1, 0], yFovDeg: num('fov', cam.yFovDeg),
  });
  const fogMesh = mesh(box([(FOG_MIN[0] + FOG_MAX[0]) / 2, (FOG_MIN[1] + FOG_MAX[1]) / 2, (FOG_MIN[2] + FOG_MAX[2]) / 2], [(FOG_MAX[0] - FOG_MIN[0]) / 2, (FOG_MAX[1] - FOG_MIN[1]) / 2, (FOG_MAX[2] - FOG_MIN[2]) / 2], 0));
  // A small lamp hanging in the building, facing down (it emits from its front face).
  const [lx, ly, lz] = [num('lx', SETUP.lamp[0]), num('ly', SETUP.lamp[1]), num('lz', SETUP.lamp[2])], lh = SETUP.lampSize / 2;
  const lampMesh = mesh([[[lx - lh, ly, lz - lh], [lx + lh, ly, lz - lh], [lx + lh, ly, lz + lh], [lx - lh, ly, lz + lh]]]);
  const fogMaterial = atrium.materials.length;
  const lampMaterial = fogMaterial + 1;
  const input = (): GltfSceneInput => {
    const lamp: V3 = [params.lampPower, params.lampPower * 0.85, params.lampPower * 0.55];
    const materials: RtMaterialInput[] = [
      ...atrium.materials,
      { baseColor: [0, 0, 0], baseWeight: 0, specularWeight: 0 }, // the fog boundary scatters nothing itself
      { baseColor: [0, 0, 0], baseWeight: 0, specularWeight: 0, emissionColor: lamp },
    ];
    const extra = [{ mesh: fogMesh, material: fogMaterial }, ...(params.lamp ? [{ mesh: lampMesh, material: lampMaterial }] : [])];
    const first = atrium.meshes.length;
    return {
      ...atrium,
      meshes: [...atrium.meshes, ...extra.map((e) => e.mesh)],
      instances: [...atrium.instances, ...extra.map((e, i) => ({ meshIndex: first + i, instanceIndex: atrium.instances.length + i, objectToWorld: IDENTITY, material: e.material }))],
      materials,
      sun: sunFrom(params.sunElevation, params.sunAzimuth, params.sun),
      environment: { radiance: [0.8 * params.sky, 0.9 * params.sky, params.sky] },
    };
  };

  let gpuScene: GpuScene | null = null;
  /** Two renderers over the same scene copy, one per half of the view; B is idle while the split is at 1. */
  let A: ProgressiveRenderer | null = null;
  let B: ProgressiveRenderer | null = null;

  // Each renderer draws its own accumulator into a 1x1 scratch target (its present pass is not wanted); the split view below reads both accumulators.
  const scratch = device.createTexture({ label: 'godrays scratch', size: [1, 1], format: ctx.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const hidden: ExampleContext = Object.create(ctx, { target: { value: () => scratch.createView() } });
  const splitView = new SplitView(device, ctx.format);
  const oidn = new Oidn(device);

  /** Denoised copies of the two accumulators (w = 1), valid while `denoisedEpoch` equals `epoch`. */
  const result: { a: GPUBuffer | null; b: GPUBuffer | null; w: number; h: number } = { a: null, b: null, w: 0, h: 0 };
  let epoch = 0;
  let denoisedEpoch = -1;
  let denoising = false;
  let restartedAt = performance.now();
  /** `loadMs`: fetch + decode of the model; `treesMs`: the first `buildGpuScene` (BVH build + uploads); `compileMs`: both kernels. Wall clock, for before / after tables. */
  const timing = { restartedAt: 0, samplesAtDenoise: 0, secondsToOidn: 0, oidnMs: 0, loadMs, treesMs: 0, compileMs: 0, triangles: atrium.instances.reduce((n, i) => n + (atrium.meshes[i.meshIndex]!.indices?.length ?? atrium.meshes[i.meshIndex]!.positions.length / 3) / 3, 0), instances: atrium.instances.length, textures: atrium.textures?.length ?? 0 };
  /** Any change of image (camera, light, medium, estimator, size): the denoised copies are stale and the clock restarts. */
  const invalidate = () => {
    epoch++;
    restartedAt = performance.now();
    presentDirty = true;
  };

  const volumes = (estimator: Estimator): PtIntegratorOptions['volumes'] => {
    const sigmaS = params.density * params.albedo, sigmaA = params.density * (1 - params.albedo);
    return {
      media: [ptMediumFrom([sigmaA, sigmaA, sigmaA], [sigmaS, sigmaS, sigmaS], params.g)],
      // Scene materials: the model's (no medium), then the fog boundary (medium 1 inside) and the lamp.
      materials: [
        ...atrium.materials.map(() => ({ interior: 0, exterior: 0, boundary: false })),
        { interior: 1, exterior: 0, boundary: true },
        { interior: 0, exterior: 0, boundary: false },
      ],
      // The camera sits inside the fog box, so its rays start in medium 1 (nothing else tells the kernel: boundaries are only crossed, never tested against the camera).
      cameraMedium: 1,
      // Density, albedo and g are uniforms (`setMedia`): the fog sliders do not recompile.
      runtimeParams: true,
      ...(estimator !== 'plain' ? { forcedNee: true } : {}),
      ...(estimator === 'equiangular' ? { equiangular: true } : {}),
    };
  };
  const note = document.createElement('div');
  note.style.cssText = 'position:fixed;left:50%;top:112px;transform:translateX(-50%);max-width:min(760px,92vw);padding:8px 14px;border-radius:8px;background:rgba(0,0,0,.6);color:#eee;font:13px/1.4 system-ui,sans-serif;text-align:center;pointer-events:none';
  note.textContent = NOTE;
  document.body.append(note);
  const labels = canvasLabels(ctx.pane);
  const showing = () => params.oidn && denoisedEpoch === epoch && result.a !== null;
  const updateLabels = () => {
    const tag = (e: Estimator) => NAMES[e] + (showing() ? ' + OIDN' : '');
    labels.set(params.split < 0.95 ? [{ text: tag(params.left), side: 'left' }, { text: tag(params.right), side: 'right' }] : [{ text: tag(params.left) }], { split: params.split });
    ctx.stats.set('optical depth along the building', (params.density * SETUP.length).toFixed(2));
  };
  let presentDirty = true;

  /** Rebuilds both kernels (the medium and the estimators are compiled in) and restarts both images together. */
  const rebuild = async () => {
    ctx.progress('Building the trees…');
    try {
      if (!gpuScene) {
        const t = performance.now();
        gpuScene = await buildGpuScene(device, input(), { label: 'godrays' });
        await device.queue.onSubmittedWorkDone();
        timing.treesMs = performance.now() - t;
      }
      ctx.progress('Compiling…');
      const compileStart = performance.now();
      const make = async (e: Estimator) => {
        const r = await ProgressiveRenderer.create(hidden, gpuScene!, orbit.camera, { integrator: { volumes: volumes(e), sunVisible: false } });
        r.settings.maxDepth = params.maxDepth;
        return r;
      };
      const [a, b] = [await make(params.left), await make(params.right)];
      timing.compileMs = performance.now() - compileStart;
      const old = [A, B];
      A = a;
      B = b;
      (globalThis as { __progressive?: ProgressiveRenderer }).__progressive = a;
      Object.assign(globalThis, {
        __godrays: {
          get left() { return A; }, get right() { return B; }, params, timing, rebuild: () => rebuild(), redraw: () => (presentDirty = true), denoiseNow: () => denoise(true),
          get oidnReady() { return denoisedEpoch === epoch && result.a !== null; },
        },
      });
      invalidate();
      updateLabels();
      ctx.progress(null);
      await device.queue.onSubmittedWorkDone();
      for (const r of old) r?.destroy();
      void oidn.warm();
    } catch (error) {
      ctx.error('Could not build the scene', error);
    }
  };
  /** The sun and the lamp only change the scene copy: rebuild it (cheap) and rebind. */
  const rebuildScene = async () => {
    const old = gpuScene;
    gpuScene = await buildGpuScene(device, input(), { label: 'godrays' });
    A?.setScene(gpuScene);
    B?.setScene(gpuScene);
    invalidate();
    if (old) void device.queue.onSubmittedWorkDone().then(() => old.destroy());
  };
  orbit.onChange = () => {
    A?.setCamera(orbit.camera);
    B?.setCamera(orbit.camera);
    invalidate();
  };
  const scene = (e: { last: boolean }) => e.last && void rebuildScene();
  /** Density, albedo and g: rewrite the medium table of both kernels in place and restart both images (no recompile). */
  const updateMedia = () => {
    for (const [r, e] of [[A, params.left], [B, params.right]] as const) (r?.kernel as { setMedia(v: NonNullable<PtIntegratorOptions['volumes']>): void } | undefined)?.setMedia(volumes(e)!);
    A?.restart();
    B?.restart();
    invalidate();
    updateLabels();
  };

  /** Runs OIDN on the mean of each half (the split's second half only while it is shown); `force` ignores the sample target. */
  const denoise = async (force = false) => {
    if (denoising || !A || !B || (!params.oidn && !force)) return;
    const [w, h] = ctx.filmSize();
    const mine = epoch;
    denoising = true;
    try {
      if (result.w !== w || result.h !== h) {
        result.a?.destroy();
        result.b?.destroy();
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
        result.a = device.createBuffer({ label: 'oidn A', size: w * h * 16, usage });
        result.b = device.createBuffer({ label: 'oidn B', size: w * h * 16, usage });
        result.w = w;
        result.h = h;
      }
      const spp = A.samples;
      await oidn.run(A.kernel.accumulator!, result.a!, w, h);
      if (params.split < 1) await oidn.run(B.kernel.accumulator!, result.b!, w, h);
      if (epoch !== mine) return;
      denoisedEpoch = mine;
      timing.samplesAtDenoise = spp;
      timing.secondsToOidn = (performance.now() - restartedAt) / 1000;
      timing.oidnMs = oidn.lastMs;
      ctx.stats.set('OIDN image', `${spp} spp in ${timing.secondsToOidn.toFixed(1)} s (network ${oidn.lastMs.toFixed(0)} ms)`);
      presentDirty = true;
      updateLabels();
    } catch (error) {
      ctx.error('OIDN failed', error);
      params.oidn = false;
    } finally {
      denoising = false;
    }
  };

  const estimator = pane.addFolder({ title: 'Estimators (rebuild the kernels)' });
  const options = { [NAMES.plain]: 'plain', [NAMES.forced]: 'forced', [NAMES.equiangular]: 'equiangular' };
  estimator.addBinding(params, 'left', { label: 'left half', options }).on('change', () => void rebuild());
  estimator.addBinding(params, 'right', { label: 'right half', options }).on('change', () => void rebuild());
  estimator.addBinding(params, 'split', { label: 'split (1 = left only)', min: 0.05, max: 1, step: 0.01 }).on('change', () => {
    // Both images must have the same sample count again after B was idle.
    A?.restart();
    B?.restart();
    invalidate();
    updateLabels();
  });

  const denoiseFolder = pane.addFolder({ title: 'OIDN' });
  denoiseFolder.addBinding(params, 'oidn', { label: 'denoise' }).on('change', () => {
    invalidate();
    updateLabels();
  });
  denoiseFolder.addBinding(params, 'oidnSamples', { label: 'denoise at (spp)', min: 4, max: 512, step: 4 }).on('change', invalidate);

  const fog = pane.addFolder({ title: 'Fog' });
  fog.addBinding(params, 'density', { label: 'extinction (1/m)', min: 0.005, max: 0.15, step: 0.0025 }).on('change', updateMedia);
  fog.addBinding(params, 'g', { label: 'anisotropy g', min: 0, max: 0.95, step: 0.01 }).on('change', updateMedia);
  fog.addBinding(params, 'albedo', { label: 'albedo', min: 0.5, max: 1, step: 0.01 }).on('change', updateMedia);

  const sun = pane.addFolder({ title: 'Sun' });
  sun.addBinding(params, 'sunElevation', { label: 'elevation (°)', min: 3, max: 80, step: 1 }).on('change', scene);
  sun.addBinding(params, 'sunAzimuth', { label: 'azimuth (°)', min: -180, max: 180, step: 1 }).on('change', scene);
  sun.addBinding(params, 'sun', { label: 'irradiance', min: 0, max: 200, step: 1 }).on('change', scene);
  sun.addBinding(params, 'sky', { label: 'sky', min: 0, max: 2, step: 0.01 }).on('change', scene);

  const lamp = pane.addFolder({ title: 'Lamp' });
  lamp.addBinding(params, 'lamp', { label: 'on' }).on('change', () => void rebuildScene());
  lamp.addBinding(params, 'lampPower', { label: 'radiance', min: 1, max: 400, step: 1 }).on('change', scene);

  const path = pane.addFolder({ title: 'Path' });
  path.addBinding(params, 'exposure', { label: 'exposure', min: 0.1, max: 8, step: 0.05 }).on('change', () => (presentDirty = true));
  path.addBinding(params, 'maxDepth', { label: 'max scatters', min: 1, max: 16, step: 1 }).on('change', (e) => {
    if (!A || !B) return;
    A.settings.maxDepth = B.settings.maxDepth = params.maxDepth;
    if (e.last) {
      A.restart();
      B.restart();
      invalidate();
    }
  });

  let lastSize = '';
  await rebuild();
  ctx.loop((encoder) => {
    if (!A || !B) return false;
    const [w, h] = ctx.filmSize();
    const a = A.frame(encoder);
    const b = params.split < 1 ? B.frame(encoder) : false;
    const size = `${w}x${h}`;
    if (size !== lastSize) {
      if (lastSize) invalidate();
      lastSize = size;
    }
    if (params.oidn && !denoising && denoisedEpoch !== epoch && A.samples >= params.oidnSamples && (params.split >= 1 || B.samples >= params.oidnSamples)) void denoise();
    if (!a && !b && !presentDirty) return false;
    presentDirty = false;
    const use = showing() && result.w === w && result.h === h;
    const left = use ? result.a! : A.kernel.accumulator!;
    const right = use ? result.b! : (params.split < 1 ? B : A).kernel.accumulator!;
    splitView.encode(encoder, left, params.split < 1 ? right : left, w, h, params.split * w, params.exposure, ctx.target());
    return true;
  });
});

/** Draws two accumulation buffers side by side (A left of `splitX`, B right of it) with a thin divider: divide by the sample count, expose, ACES, sRGB. */
class SplitView {
  private readonly pipeline: GPURenderPipeline;
  private readonly uniform: GPUBuffer;
  constructor(private readonly device: GPUDevice, format: GPUTextureFormat) {
    const module = device.createShaderModule({
      label: 'godrays split',
      code: /* wgsl */ `
struct View { width: u32, height: u32, split: f32, exposure: f32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> accumA: array<vec4f>;
@group(0) @binding(2) var<storage, read> accumB: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
fn srgb(c: vec3f) -> vec3f { return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308)); }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = vec2u(pos.xy);
  let i = p.y * view.width + p.x;
  let left = pos.x < view.split;
  let s = select(accumB[i], accumA[i], left);
  var c = select(vec3f(0.0), s.rgb / s.w, s.w > 0.0) * view.exposure;
  c = srgb(aces(max(c, vec3f(0.0))));
  if (view.split < f32(view.width) - 1.0 && abs(pos.x - view.split) < 1.0) { c = vec3f(1.0); }
  return vec4f(c, 1.0);
}`,
    });
    this.pipeline = device.createRenderPipeline({ label: 'godrays split', layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] } });
    this.uniform = device.createBuffer({ label: 'godrays split view', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }
  encode(encoder: GPUCommandEncoder, a: GPUBuffer, b: GPUBuffer, width: number, height: number, splitX: number, exposure: number, target: GPUTextureView): void {
    const data = new ArrayBuffer(16);
    new Uint32Array(data, 0, 2).set([width, height]);
    new Float32Array(data, 8, 2).set([splitX, exposure]);
    this.device.queue.writeBuffer(this.uniform, 0, data);
    const size = width * height * 16;
    const group = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.uniform } }, { binding: 1, resource: { buffer: a, size } }, { binding: 2, resource: { buffer: b, size } }],
    });
    const pass = encoder.beginRenderPass({ label: 'godrays split', colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  }
}
