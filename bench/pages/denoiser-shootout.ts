/**
 * denoiser-shoot-out: one path tracer, two denoisers, side by side (docs/internal/design/denoiser-shootout.md section 4).
 *
 *   node bench/live.ts denoiser-shootout        (open the URL in Chrome set to High performance; the app's browser pane gets the Intel GPU)
 *   node bench/runner/run.ts --page denoiser-shootout --gpu nvidia --no-lock --load-wait 0 --timeout 400000 --args check=1 scene=cornell frames=16
 *
 * Both sides denoise the SAME noisy frames: the kernel runs once per frame and both `PipelineArm`s accumulate, pack and denoise from its planes.
 * One canvas shows the left side left of the divider and the right side right of it. Arms are the entries of `bench/realtime/arms.ts`.
 *
 * Args (interactive and check): scene=cornell|sponza-lamps|sponza-glossy  res=960x540|640x360 (16:9 scenes; others use their film)  left= right= (arm ids)
 *   jitter=sampler|upscaler|centre  upscale=0|1  split=0.5  motion=still|orbit|fly  ev=0
 * Check mode (`check=1`, the runner): `chain` against `svgf-auto` for `frames` frames (max abs difference of the two denoised frames must be 0: the adapter
 *   path equals the built-in SVGF), then every enabled arm for `frames` frames on an orbit (0 non-finite pixels, not black), with ms per arm. `arms=a,b` limits it.
 * `globalThis.__shootout` = { step(n), setArms(left, right), setSplit(x) } for headless checks.
 */
import type { PtLookAtCamera, PtMegakernel } from '@pmndrs/pathtracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, watchDevice } from '../runner/page-client.ts';
import { PIPE_FAR } from '../realtime/chain-math.ts';
import { PipelineArm, readTextureRgba16f, type PipelineSettings } from '../realtime/chain.ts';
import { ARMS, armById, sumTimings } from '../realtime/arms.ts';
import { FlyCamera, flyInputFromCodes } from '../realtime/fly-camera.ts';
import { getScene } from '../scenes/index.ts';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import type { SceneDesc } from '../scenes/schema.ts';

const SCENES = ['cornell', 'sponza-lamps', 'sponza-glossy'];
type Jitter = 'sampler' | 'upscaler' | 'centre';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const args = getArgs();
const checkMode = args.check === '1';

// ---------------------------------------------------------------- split view pass

/** Draws two textures side by side: A left of `split`, B right of it, a 1-pixel line between. `mode` 0 = already display-encoded (rgba8unorm), 1 = linear HDR (tonemapped here). */
const SPLIT_WGSL = /* wgsl */ `
struct V { split: f32, mode: f32, exposure: f32, _a: f32, size: vec2f, _b: vec2f }
@group(0) @binding(0) var<uniform> v: V;
@group(0) @binding(1) var left: texture_2d<f32>;
@group(0) @binding(2) var right: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
fn enc(c: vec3f) -> vec3f { return select(12.92 * c, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c > vec3f(0.0031308)); }
fn bad(c: vec3f) -> bool { return any(c != c) || any(abs(c) > vec3f(3.0e38)); }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / v.size;
  let useLeft = uv.x < v.split;
  var c = vec3f(0.0);
  if (useLeft) { c = textureLoad(left, vec2u(uv * vec2f(textureDimensions(left))), 0).xyz; }
  else { c = textureLoad(right, vec2u(uv * vec2f(textureDimensions(right))), 0).xyz; }
  if (bad(c)) { return vec4f(1.0, 0.0, 1.0, 1.0); }
  if (v.mode > 0.5) { c = enc(aces(max(c, vec3f(0.0)) * v.exposure)); }
  if (abs(pos.x - v.split * v.size.x) < 1.0) { c = vec3f(1.0); }
  return vec4f(c, 1.0);
}
`;

// ---------------------------------------------------------------- rig

interface Side {
  pa: PipelineArm;
  /** Id of the arm in use. */
  armId: string;
  /** Wall ms of the last `post`. */
  postMs: number;
  nonFinite: number | null;
}

interface Rig {
  adapter: PtMegakernelAdapter;
  device: GPUDevice;
  kernel: PtMegakernel;
  scene: SceneDesc;
  base: PtLookAtCamera;
  width: number;
  height: number;
  displayWidth: number;
  displayHeight: number;
  jitter: Jitter;
  sides: [Side, Side];
  summary: AdapterSummary;
  /** Next frame is a cut. */
  cut: boolean;
  prevCamera: PtLookAtCamera | null;
  frames: number;
}

/** `{ far }` when the scene's bounding sphere reaches past PIPE_FAR from the camera (as `RealtimePipelineSession`). */
function sceneFar(adapter: PtMegakernelAdapter, camera: PtLookAtCamera): { far?: number } {
  const b = adapter.debug.copy.bounds;
  const p = camera.position;
  const reach = Math.hypot(p[0] - b.center[0], p[1] - b.center[1], p[2] - b.center[2]) + b.radius;
  return Number.isFinite(reach) && reach > PIPE_FAR ? { far: 2 * reach } : {};
}

async function buildRig(sceneName: string, res: string, jitter: Jitter, previous: Rig | null): Promise<Rig> {
  if (previous) {
    for (const s of previous.sides) s.pa.destroy();
    previous.adapter.dispose();
  }
  const scene = isInterior(sceneName) ? await loadInterior(sceneName) : getScene(sceneName);
  const wide = Math.abs(scene.film.width / scene.film.height - 16 / 9) < 0.01;
  const [width, height] = wide ? (res.split('x').map(Number) as [number, number]) : [scene.film.width, scene.film.height];
  const adapter = new PtMegakernelAdapter({ nee: true, mode: 'realtime', scenePacking: 'packed', maxDepth: 2, rrStartDepth: 0, ...(jitter !== 'sampler' ? { cameraJitter: 'engine' as const } : {}) });
  await adapter.load(scene);
  const device = adapter.gpuContext!.device;
  const kernel = adapter.renderer as PtMegakernel;
  kernel.setFilm(width, height);
  kernel.setLimits({ maxDepth: 2, rrStartDepth: 0 });
  kernel.setCamera(scene.camera as PtLookAtCamera);
  const ps: PipelineSettings = { width, height, displayWidth: 2 * width, displayHeight: 2 * height, denoise: 'svgf', denoiser: { timestamps: true }, jitter, ...sceneFar(adapter, scene.camera as PtLookAtCamera) };
  const make = async (label: string): Promise<Side> => ({ pa: await PipelineArm.create(device, ps, label), armId: 'chain', postMs: 0, nonFinite: null });
  const sides: [Side, Side] = [await make('A'), await make('B')];
  return { adapter, device, kernel, scene, base: scene.camera as PtLookAtCamera, width, height, displayWidth: ps.displayWidth, displayHeight: ps.displayHeight, jitter, sides, summary: adapter.gpuContext!.summary, cut: true, prevCamera: null, frames: 0 };
}

/** Puts an arm on a side: a built-in chain branch, or a `DenoiserArm` made for the rig's device. */
async function applyArm(rig: Rig, k: 0 | 1, id: string): Promise<void> {
  const entry = armById(id);
  if (!entry) throw new Error(`unknown arm '${id}'`);
  if (entry.disabled) throw new Error(`arm '${id}' is disabled: ${entry.disabled}`);
  const side = rig.sides[k];
  if (entry.builtin) {
    side.pa.setArm(null);
    side.pa.setDenoiser(entry.builtin.kind, entry.builtin.oidn ?? {});
    await side.pa.ready();
  } else if (entry.create) {
    side.pa.setArm(await entry.create(rig.device));
  }
  side.armId = id;
  side.nonFinite = null;
  rig.cut = true; // both sides restart together, so the split stays a fair look at the same frames
}

interface FrameOptions {
  upscale: boolean;
  ev: number;
  /** Which sides to denoise this frame (the check runs one at a time). */
  only?: 0 | 1;
  /** Draw display textures (tonemap) after the post. */
  tonemap?: boolean;
}

/** One frame: the kernel once, then each side's accumulate / pack from the same planes, one submit, then each side's post in turn (OIDN-like arms await). */
async function renderFrame(rig: Rig, camera: PtLookAtCamera, o: FrameOptions): Promise<void> {
  const active = rig.sides.filter((_, k) => o.only === undefined || k === o.only);
  const { kernel, device } = rig;
  if (rig.cut || !rig.prevCamera) {
    kernel.setCamera(camera);
    kernel.setPrevCamera(camera);
    kernel.restir?.dropHistory();
    for (const s of rig.sides) s.pa.resetHistory();
    rig.cut = false;
    rig.frames = 0;
  } else {
    kernel.nextFrame(camera);
  }
  rig.prevCamera = camera;
  rig.frames++;
  // Jitter: with the upscaler as owner each side draws the next offset of its own (identical) sequence; the kernel gets the one shared offset.
  if (rig.jitter === 'upscaler') {
    const js = active.map((s) => s.pa.nextJitter());
    const j0 = js[0] as { x: number; y: number };
    for (const j of js) if (j.x !== j0.x || j.y !== j0.y) throw new Error(`the two upscalers disagree on the jitter: (${j0.x}, ${j0.y}) vs (${j.x}, ${j.y})`);
    kernel.setCameraJitter(j0.x, j0.y);
  }
  const encoder = device.createCommandEncoder({ label: 'shootout frame' });
  for (const s of active) s.pa.beginFrame(encoder);
  kernel.encode(encoder, 1);
  for (const s of active) {
    s.pa.accumulate(encoder, kernel.frameBuffers);
    s.pa.pack(encoder, 1);
  }
  device.queue.submit([encoder.finish()]);
  for (const s of active) {
    s.pa.setTonemapStage(o.upscale ? 'final' : 'denoised');
    const t0 = performance.now();
    await s.pa.post(camera, { upscale: o.upscale });
    s.postMs = performance.now() - t0;
    if (o.tonemap && o.upscale) s.pa.tonemap(2 ** o.ev);
  }
}

/** Orbit + dolly around the camera target (the realtime-pipeline page's path): yaw +-5 degrees, 12% dolly, smoothstep. */
function pathCamera(base: PtLookAtCamera, s: number): PtLookAtCamera {
  const k = s * s * (3 - 2 * s);
  const yaw = ((10 * Math.PI) / 180) * (k - 0.5);
  const d = [base.position[0] - base.target[0], base.position[1] - base.target[1], base.position[2] - base.target[2]] as const;
  const scale = 1 - 0.12 * k;
  const c = Math.cos(yaw);
  const sn = Math.sin(yaw);
  const pos: [number, number, number] = [base.target[0] + scale * (d[0] * c + d[2] * sn), base.target[1] + scale * d[1], base.target[2] + scale * (-d[0] * sn + d[2] * c)];
  return { ...base, position: pos };
}

/** Per-side readout numbers: den GPU ms where the arm has timestamps, else the wall ms around the arm's dispatch. */
function sideMs(s: Side): { gpu: number | null; wall: number | null } {
  const arm = s.pa.arm;
  if (arm) return { gpu: arm.gpuMs(), wall: s.pa.lastArmMs };
  if (s.pa.kind === 'svgf') return { gpu: sumTimings(s.pa.denoiser.gpuTimings), wall: null };
  return { gpu: null, wall: null };
}

async function countNonFinite(device: GPUDevice, texture: GPUTexture): Promise<{ nonFinite: number; meanLuma: number }> {
  const img = await readTextureRgba16f(device, texture);
  let bad = 0;
  let luma = 0;
  const n = img.width * img.height;
  for (let i = 0; i < n; i++) {
    const r = img.data[i * 4] as number;
    const g = img.data[i * 4 + 1] as number;
    const b = img.data[i * 4 + 2] as number;
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) bad++;
    else luma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  return { nonFinite: bad, meanLuma: luma / n };
}

// ---------------------------------------------------------------- check mode

async function runCheck(): Promise<void> {
  const frames = numberArg(args, 'frames', 16);
  const sceneName = args.scene ?? 'cornell';
  const res = args.res ?? '960x540';
  const only = args.arms ? args.arms.split(',') : null;
  const metrics: Record<string, number> = {};
  const notes: Record<string, unknown> = {};
  const failures: string[] = [];
  let rig: Rig | null = null;
  let errors: string[] = [];
  try {
    rig = await buildRig(sceneName, res, (args.jitter as Jitter) ?? 'sampler', null);
    errors = watchDevice(rig.device);
    const { device } = rig;
    const orbit = (f: number) => pathCamera(rig!.base, frames > 1 ? f / (frames - 1) : 0);

    // 1. The adapter path against the chain's own SVGF: same frames, same history, one with the built-in branch, one through `setArm`.
    await applyArm(rig, 0, 'chain');
    await applyArm(rig, 1, 'svgf-auto');
    let maxDiff = 0;
    for (let f = 0; f < frames; f++) {
      await renderFrame(rig, orbit(f), { upscale: true, ev: 0 });
      const a = await readTextureRgba16f(device, rig.sides[0].pa.color);
      const b = await readTextureRgba16f(device, rig.sides[1].pa.color);
      for (let i = 0; i < a.data.length; i++) {
        const d = Math.abs((a.data[i] as number) - (b.data[i] as number));
        if (d > maxDiff || Number.isNaN(d)) maxDiff = Number.isNaN(d) ? Infinity : d;
      }
    }
    metrics.identity_max_abs_diff = maxDiff;
    const fa = await readTextureRgba16f(device, rig.sides[0].pa.stage('final'));
    const fb = await readTextureRgba16f(device, rig.sides[1].pa.stage('final'));
    let finalDiff = 0;
    for (let i = 0; i < fa.data.length; i++) finalDiff = Math.max(finalDiff, Math.abs((fa.data[i] as number) - (fb.data[i] as number)));
    metrics.identity_final_max_abs_diff = finalDiff;
    if (maxDiff !== 0 || finalDiff !== 0) failures.push(`chain vs svgf-auto differ: denoised ${maxDiff}, final ${finalDiff}`);

    // 2. Every enabled arm on side A, an orbit of `frames` frames.
    await applyArm(rig, 1, 'raw');
    for (const entry of ARMS) {
      if (only && !only.includes(entry.id)) continue;
      if (entry.disabled) {
        notes[`${entry.id}_disabled`] = entry.disabled;
        continue;
      }
      try {
        await applyArm(rig, 0, entry.id);
        const side = rig.sides[0];
        const gpu: number[] = [];
        const wall: number[] = [];
        for (let f = 0; f < frames; f++) {
          await renderFrame(rig, orbit(f), { upscale: true, ev: 0, only: 0 });
          await device.queue.onSubmittedWorkDone();
          if (f >= Math.floor(frames / 2)) {
            const ms = sideMs(side);
            if (ms.gpu !== null) gpu.push(ms.gpu);
            wall.push(side.pa.lastArmMs ?? side.postMs);
          }
        }
        const { nonFinite, meanLuma } = await countNonFinite(device, side.pa.color);
        const avg = (v: number[]) => (v.length ? v.reduce((x, y) => x + y, 0) / v.length : NaN);
        metrics[`${entry.id}_nonfinite`] = nonFinite;
        metrics[`${entry.id}_mean_luma`] = meanLuma;
        metrics[`${entry.id}_gpu_ms`] = avg(gpu);
        metrics[`${entry.id}_wall_ms`] = avg(wall);
        if (nonFinite !== 0) failures.push(`${entry.id}: ${nonFinite} non-finite pixels`);
        if (!(meanLuma > 1e-4)) failures.push(`${entry.id}: black image (mean luma ${meanLuma})`);
      } catch (e) {
        failures.push(`${entry.id}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    await rig.device.queue.onSubmittedWorkDone();
    notes.render = `${rig.width}x${rig.height}`;
    notes.display = `${rig.displayWidth}x${rig.displayHeight}`;
    notes.frames = frames;
    notes.failures = failures;
    notes.timestamps = rig.device.features.has('timestamp-query');
    if (failures.length) throw new Error(`check failed:\n${failures.join('\n')}`);
    reportResult({ scene: sceneName, renderer: 'denoiser-shootout', config: { frames, res: `${rig.width}x${rig.height}` }, metrics, notes }, { adapter: rig.summary, deviceErrors: errors });
  } catch (e) {
    notes.failures = failures;
    console.error(e);
    reportError(e, { adapter: rig?.summary ?? null, deviceErrors: errors });
  }
}

// ---------------------------------------------------------------- interactive page

const statusEl = $<HTMLDivElement>('status');
function setStatus(text: string, error = false): void {
  statusEl.textContent = text;
  statusEl.classList.toggle('err', error);
}

async function runLive(): Promise<void> {
  const canvas = $<HTMLCanvasElement>('canvas');
  const sceneSel = $<HTMLSelectElement>('scene');
  const resSel = $<HTMLSelectElement>('res');
  const leftSel = $<HTMLSelectElement>('left');
  const rightSel = $<HTMLSelectElement>('right');
  const jitterSel = $<HTMLSelectElement>('jitter');
  const upscaleBox = $<HTMLInputElement>('upscale');
  const motionSel = $<HTMLSelectElement>('motion');
  const evRange = $<HTMLInputElement>('ev');
  for (const s of SCENES) sceneSel.add(new Option(s, s));
  for (const sel of [leftSel, rightSel]) {
    for (const a of ARMS) {
      const o = new Option(a.disabled ? `${a.label} (${a.disabled})` : a.label, a.id);
      o.disabled = !!a.disabled;
      sel.add(o);
    }
  }
  const pick = (el: HTMLSelectElement, v: string | undefined, fallback: string) => {
    el.value = v && [...el.options].some((o) => o.value === v && !o.disabled) ? v : fallback;
  };
  pick(sceneSel, args.scene, 'cornell');
  pick(resSel, args.res, '960x540');
  pick(leftSel, args.left, 'chain');
  pick(rightSel, args.right, ARMS.find((a) => !a.disabled && a.id !== 'chain')?.id ?? 'chain');
  pick(jitterSel, args.jitter, 'sampler');
  pick(motionSel, args.motion, 'still');
  upscaleBox.checked = args.upscale !== '0';
  evRange.value = args.ev ?? '0';
  let split = Math.min(0.98, Math.max(0.02, Number(args.split ?? 0.5) || 0.5));

  const blurb = (id: string) => {
    const a = armById(id);
    return a?.disabled ? `${a.label}: ${a.disabled}.` : (a?.blurb ?? '');
  };
  const syncText = () => {
    $('blurbL').textContent = blurb(leftSel.value);
    $('blurbR').textContent = blurb(rightSel.value);
    $('tagL').textContent = armById(leftSel.value)?.label ?? '';
    $('tagR').textContent = armById(rightSel.value)?.label ?? '';
    const p = new URLSearchParams({ scene: sceneSel.value, res: resSel.value, left: leftSel.value, right: rightSel.value, jitter: jitterSel.value, upscale: upscaleBox.checked ? '1' : '0', split: split.toFixed(3), motion: motionSel.value });
    history.replaceState(null, '', `?${p}`);
  };

  let rig: Rig | null = null;
  let liveErrors: string[] = [];
  let building = false;
  let busy = false;
  let paused = false;
  let frameNo = 0;
  let fps = 0;
  let lastEnd = 0;
  let lastTick = 0;
  const fly = new FlyCamera();
  const keys = new Set<string>();

  setStatus('Loading the scene and compiling the kernels…');
  const context = canvas.getContext('webgpu') as GPUCanvasContext;
  let pipeline: GPURenderPipeline | null = null;
  let params: GPUBuffer | null = null;
  let layout: GPUBindGroupLayout | null = null;

  async function build(): Promise<void> {
    if (building) return;
    building = true;
    for (const el of [sceneSel, resSel, jitterSel]) el.disabled = true;
    try {
      while (busy) await new Promise((r) => setTimeout(r, 5));
      setStatus(`Loading ${sceneSel.value}…`);
      rig = await buildRig(sceneSel.value, resSel.value, jitterSel.value as Jitter, rig);
      liveErrors = watchDevice(rig.device);
      rig.device.addEventListener('uncapturederror', (e) => setStatus(`GPU error: ${(e as GPUUncapturedErrorEvent).error.message}`, true));
      canvas.width = rig.displayWidth;
      canvas.height = rig.displayHeight;
      const format = navigator.gpu.getPreferredCanvasFormat();
      context.configure({ device: rig.device, format, alphaMode: 'opaque' });
      layout = rig.device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        ],
      });
      const module = rig.device.createShaderModule({ label: 'shootout split', code: SPLIT_WGSL });
      pipeline = await rig.device.createRenderPipelineAsync({ label: 'shootout split', layout: rig.device.createPipelineLayout({ bindGroupLayouts: [layout] }), vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
      params = rig.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      fly.setPose(rig.base);
      const b = rig.adapter.debug.copy.bounds;
      fly.speed = 0.15 * 2 * b.radius;
      await applyArm(rig, 0, leftSel.value);
      await applyArm(rig, 1, rightSel.value);
      syncText();
      setStatus('');
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e), true);
      console.error(e);
    } finally {
      for (const el of [sceneSel, resSel, jitterSel]) el.disabled = false;
      building = false;
    }
  }

  function cameraFor(r: Rig): PtLookAtCamera {
    if (motionSel.value === 'orbit') return pathCamera(r.base, 0.5 - 0.5 * Math.cos((2 * Math.PI * frameNo) / 240));
    if (motionSel.value === 'fly') return fly.camera;
    return r.base;
  }

  function draw(r: Rig): void {
    if (!pipeline || !params || !layout) return;
    const upscale = upscaleBox.checked;
    const [a, b] = r.sides;
    const texA = upscale ? a.pa.display : a.pa.color;
    const texB = upscale ? b.pa.display : b.pa.color;
    r.device.queue.writeBuffer(params, 0, new Float32Array([split, upscale ? 0 : 1, 2 ** Number(evRange.value), 0, canvas.width, canvas.height, 0, 0]));
    const group = r.device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: texA.createView() }, { binding: 2, resource: texB.createView() }] });
    const encoder = r.device.createCommandEncoder({ label: 'shootout draw' });
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    r.device.queue.submit([encoder.finish()]);
  }

  const fmt = (v: number | null, unit: string) => (v === null || !Number.isFinite(v) ? '—' : `${v.toFixed(2)} ${unit}`);
  function readouts(r: Rig): void {
    r.sides.forEach((s, k) => {
      const ms = sideMs(s);
      const el = $(k === 0 ? 'readL' : 'readR');
      const nf = s.nonFinite === null ? 'not checked yet' : `${s.nonFinite} bad pixels`;
      el.innerHTML = '';
      const title = document.createElement('b');
      title.textContent = armById(s.armId)?.label ?? s.armId;
      const body = document.createElement('span');
      body.textContent = `denoiser GPU ${fmt(ms.gpu, 'ms')} · wall ${fmt(ms.wall ?? s.postMs, 'ms')} · ${nf}`;
      el.append(title, body);
    });
  }

  async function oneFrame(r: Rig): Promise<void> {
    await renderFrame(r, cameraFor(r), { upscale: upscaleBox.checked, ev: Number(evRange.value), tonemap: true });
    draw(r);
    frameNo++;
    if (frameNo % 60 === 1) {
      for (const s of r.sides) s.nonFinite = (await countNonFinite(r.device, s.pa.color)).nonFinite;
    }
    readouts(r);
  }

  function loop(now: number): void {
    requestAnimationFrame(loop);
    const dt = lastTick ? (now - lastTick) / 1000 : 0;
    lastTick = now;
    const r = rig;
    if (!r || building || busy || paused) return;
    if (motionSel.value === 'fly') fly.advance(dt, flyInputFromCodes(keys));
    busy = true;
    const t0 = performance.now();
    void oneFrame(r)
      .then(() => r.device.queue.onSubmittedWorkDone())
      .then(() => {
        busy = false;
        const end = performance.now();
        if (lastEnd) fps = fps ? 0.9 * fps + 0.1 * (1000 / (end - lastEnd)) : 1000 / (end - lastEnd);
        lastEnd = end;
        if (!statusEl.classList.contains('err')) setStatus(`${r.scene.name} · ${r.width} × ${r.height}${upscaleBox.checked ? ` → ${r.displayWidth} × ${r.displayHeight}` : ''} · jitter ${r.jitter} · frame ${frameNo} · ${fps.toFixed(0)} fps (${(end - t0).toFixed(1)} ms)`);
      })
      .catch((e: unknown) => {
        busy = false;
        setStatus(e instanceof Error ? e.message : String(e), true);
        console.error(e);
      });
  }

  // controls
  for (const el of [sceneSel, resSel, jitterSel]) el.addEventListener('change', () => void build());
  for (const [sel, k] of [[leftSel, 0], [rightSel, 1]] as const) {
    sel.addEventListener('change', () => {
      syncText();
      if (rig) void applyArm(rig, k, sel.value).catch((e: unknown) => setStatus(e instanceof Error ? e.message : String(e), true));
    });
  }
  upscaleBox.addEventListener('change', () => {
    if (rig) rig.cut = true;
    syncText();
  });
  motionSel.addEventListener('change', () => {
    if (rig) rig.cut = true;
    frameNo = 0;
    if (rig) fly.setPose(rig.base);
    syncText();
  });
  $('cut').addEventListener('click', () => {
    if (rig) rig.cut = true;
  });
  $('pause').addEventListener('click', () => {
    paused = !paused;
    $('pause').textContent = paused ? 'Resume' : 'Pause';
  });
  const moveSplit = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    split = Math.min(0.98, Math.max(0.02, (e.clientX - rect.left) / rect.width));
    syncText();
    if (rig && paused) draw(rig);
  };
  let dragging: 'split' | 'look' | null = null;
  let lookFrom: [number, number] = [0, 0];
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    if (e.button === 2 && motionSel.value === 'fly') {
      dragging = 'look';
      lookFrom = [e.clientX, e.clientY];
    } else {
      dragging = 'split';
      moveSplit(e);
    }
  });
  canvas.addEventListener('pointermove', (e) => {
    if (dragging === 'split') moveSplit(e);
    else if (dragging === 'look') {
      fly.look((e.clientX - lookFrom[0]) * 0.004, -(e.clientY - lookFrom[1]) * 0.004);
      lookFrom = [e.clientX, e.clientY];
    }
  });
  canvas.addEventListener('pointerup', () => {
    dragging = null;
  });
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement) {
      if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') e.preventDefault();
    }
    if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
      split = Math.min(0.98, Math.max(0.02, split + (e.code === 'ArrowLeft' ? -0.01 : 0.01)));
      syncText();
      if (rig && paused) draw(rig);
    } else if (!e.code.startsWith('Arrow')) keys.add(e.code);
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));

  (globalThis as unknown as Record<string, unknown>).__shootout = {
    async step(n = 1) {
      while (building || busy) await new Promise((r) => setTimeout(r, 5));
      busy = true;
      try {
        for (let i = 0; i < n; i++) if (rig) await oneFrame(rig);
        await rig?.device.queue.onSubmittedWorkDone();
      } finally {
        busy = false;
      }
    },
    async setArms(l: string, r: string) {
      leftSel.value = l;
      rightSel.value = r;
      syncText();
      if (rig) {
        await applyArm(rig, 0, l);
        await applyArm(rig, 1, r);
      }
    },
    setSplit(x: number) {
      split = x;
      syncText();
    },
    get rig() {
      return rig;
    },
  };

  await build();
  requestAnimationFrame(loop);

  if (args.check === 'live') {
    // Runner smoke of the interactive path (canvas, split pass, pickers): a few frames with two arm pairs, then the readouts.
    const shoot = (globalThis as unknown as { __shootout: { step(n: number): Promise<void>; setArms(l: string, r: string): Promise<void> } }).__shootout;
    try {
      await shoot.step(4);
      await shoot.setArms('svgf-auto', 'recurrent');
      await shoot.step(4);
      const cur = rig as Rig | null;
      if (!cur) throw new Error('no rig');
      if (statusEl.classList.contains('err')) throw new Error(statusEl.textContent ?? 'page error');
      await cur.device.queue.onSubmittedWorkDone();
      reportResult({ scene: cur.scene.name, renderer: 'denoiser-shootout-live', metrics: { frames: frameNo }, notes: { readL: $('readL').textContent, readR: $('readR').textContent, status: statusEl.textContent } }, { adapter: cur.summary, deviceErrors: liveErrors });
    } catch (e) {
      console.error(e);
      reportError(e, { adapter: (rig as Rig | null)?.summary ?? null, deviceErrors: liveErrors });
    }
  }
}

if (checkMode) void runCheck();
else void runLive().catch((e: unknown) => setStatus(e instanceof Error ? e.message : String(e), true));
