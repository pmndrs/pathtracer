/**
 * Live media chain (V890, issue #27 item "the live page"): the real-time chain on a medium scene, three kernels fed the same camera and seed so every view is the SAME frame
 * through a different filter, with a stage selector and a split view:
 *
 *   node bench/live.ts media-live            (opens http://127.0.0.1:<port>/bench/pages/media-live.html; open it in Chrome, not the app's throttled browser pane)
 *   ?scene=fog|cloud  ?res=256|384|512  ?left=<view>  ?right=<view>  ?pan=1  ?frozen=1
 *
 * Views: raw (the frame's own 1 spp beauty), emission (the camera ray's single scattering, plane 6, raw), emission-history (its temporal history),
 * svgf-all (the chain as it was: SVGF on everything, scatter-point guides), svgf-split (frameMedia: emission history + SVGF on the rest), rest-temporal (V890: emission history +
 * the rest-plane temporal accumulator). The stats table is the stage's mean RGB over the frames since the last cut as a percentage of the raw stage's mean: a stage that filters
 * without bias reads 0, SVGF's luminance weight on the rest plane reads about -2 % on fog.
 */
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import { readTextureRgba16f } from '../realtime/chain.ts';
import { MediaRig } from '../realtime/media-rig.ts';
import { getScene } from '../scenes/index.ts';

const SCENES: Record<string, { scene: string; media: Record<string, unknown>; maxDepth: number }> = {
  fog: { scene: 'vol-cornell-fog', media: { volumeForcedNee: true, volumeEquiangular: true }, maxDepth: 12 },
  cloud: { scene: 'vol-vdb-wdas-cloud', media: {}, maxDepth: 12 },
};

type View = 'raw' | 'emission' | 'emission-history' | 'svgf-all' | 'svgf-split' | 'rest-temporal';
const VIEWS: { id: View; label: string; blurb: string }[] = [
  { id: 'raw', label: 'raw (1 spp)', blurb: 'The frame as the path tracer wrote it: one sample per pixel, no filter.' },
  { id: 'emission', label: 'emission plane (raw)', blurb: 'The camera ray\'s own single scattering (frameMedia plane 6), unfiltered: the fog\'s glow near the lamp and the first scatter.' },
  { id: 'emission-history', label: 'emission plane (temporal)', blurb: 'The same plane with its reprojected exponential history (no spatial filter); it is added back after the filter in both split views.' },
  { id: 'svgf-all', label: 'SVGF on everything', blurb: 'The chain before frameMedia: scatter-point guides. Expect grain or smear in the fog on Cornell.' },
  { id: 'svgf-split', label: 'SVGF on the rest (frameMedia)', blurb: 'Emission history + SVGF on surfaces and multiple scattering. Reads about 2 % dark on the rest plane (SVGF luminance weight).' },
  { id: 'rest-temporal', label: 'rest-plane temporal accumulator', blurb: 'Emission history + the V890 accumulator on the rest plane: reprojected history, geometry-only blur, no luminance weight.' },
];

const VIEW_WGSL = /* wgsl */ `
struct V { split: f32, exposure: f32, w: f32, h: f32, scale: f32, _a: f32, _b: f32, _c: f32 }
@group(0) @binding(0) var<uniform> v: V;
@group(0) @binding(1) var left: texture_2d<f32>;
@group(0) @binding(2) var right: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn tone(c: vec3f) -> vec3f {
  let x = max(c * v.exposure, vec3f(0.0));
  let t = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return pow(t, vec3f(1.0 / 2.2));
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let t = vec2i(clamp(floor(pos.xy / v.scale), vec2f(0.0), vec2f(v.w - 1.0, v.h - 1.0)));
  var c = textureLoad(left, t, 0).xyz;
  if (pos.x >= v.split) { c = textureLoad(right, t, 0).xyz; }
  var out = tone(c);
  if (abs(pos.x - v.split) < 1.0) { out = vec3f(1.0, 0.9, 0.0); }
  return vec4f(out, 1.0);
}
`;

const q = new URLSearchParams(location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $('status');
const setStatus = (text: string, err = false) => { status.textContent = text; status.className = err ? 'status err' : 'status'; };

let rig: MediaRig | null = null;
let basePose!: PtLookAtCamera;
let orbit = { yaw: 0, pitch: 0, radius: 1, target: [0, 0, 0] as [number, number, number] };
let frames = 0;
let paused = q.get('frozen') === '1';
let busy = false;
let building = false;
let pipeline: GPURenderPipeline;
let viewParams: GPUBuffer;
let context: GPUCanvasContext;
let film = 256;
const sums = new Map<string, number[]>();

const view = (id: string) => VIEWS.find((x) => x.id === id) as (typeof VIEWS)[number];

function texture(r: MediaRig, id: View): GPUTexture {
  const a = r.a!.arm;
  const b = r.b!.arm as unknown as { tex: Record<string, GPUTexture>; emisHist?: [GPUTexture, GPUTexture]; emisIndex: number };
  if (id === 'raw') return a.stage('raw');
  if (id === 'svgf-all') return a.stage('denoised');
  if (id === 'svgf-split') return r.b!.arm.stage('denoised');
  if (id === 'rest-temporal') return r.c!.arm.stage('denoised');
  if (id === 'emission') return b.tex.emission as GPUTexture;
  return (b.emisHist ? b.emisHist[b.emisIndex] : b.tex.emission) as GPUTexture;
}

function camera(): PtLookAtCamera {
  const o = orbit;
  const cp = Math.cos(o.pitch);
  const pos: [number, number, number] = [o.target[0] + o.radius * cp * Math.sin(o.yaw), o.target[1] + o.radius * Math.sin(o.pitch), o.target[2] + o.radius * cp * Math.cos(o.yaw)];
  return { ...basePose, position: pos, target: o.target };
}

function resetOrbit(): void {
  const p = basePose;
  const d = [p.position[0] - p.target[0], p.position[1] - p.target[1], p.position[2] - p.target[2]] as const;
  const r = Math.hypot(...d);
  orbit = { yaw: Math.atan2(d[0], d[2]), pitch: Math.asin(d[1] / r), radius: r, target: [...p.target] as [number, number, number] };
}

async function build(): Promise<void> {
  if (building) return;
  building = true;
  try {
    const key = $<HTMLSelectElement>('scene').value;
    film = Number($<HTMLSelectElement>('res').value);
    const def = SCENES[key] as (typeof SCENES)[string];
    setStatus(`Loading ${def.scene} at ${film} x ${film}, compiling three kernels...`);
    rig?.destroy();
    rig = null;
    const scene = getScene(def.scene);
    basePose = scene.camera as PtLookAtCamera;
    resetOrbit();
    rig = await MediaRig.create({ scene, width: film, height: film, maxDepth: def.maxDepth, media: def.media, seed: 1, autoSplit: true, kernels: ['all', 'split', 'rest'] });
    const device = rig.a!.device;
    device.addEventListener('uncapturederror', (e) => setStatus(`GPU error: ${(e as GPUUncapturedErrorEvent).error.message}`, true));
    const canvas = $<HTMLCanvasElement>('canvas');
    canvas.width = 2 * film;
    canvas.height = 2 * film;
    context = canvas.getContext('webgpu') as GPUCanvasContext;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });
    const module = device.createShaderModule({ label: 'media live view', code: VIEW_WGSL });
    pipeline = await device.createRenderPipelineAsync({ label: 'media live view', layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
    viewParams = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    rig.cut();
    frames = 0;
    sums.clear();
    setStatus('');
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), true);
    console.error(error);
  } finally {
    building = false;
  }
}

function draw(): void {
  if (!rig) return;
  const device = rig.a!.device;
  const l = texture(rig, $<HTMLSelectElement>('left').value as View);
  const r = texture(rig, $<HTMLSelectElement>('right').value as View);
  const canvas = $<HTMLCanvasElement>('canvas');
  const split = $<HTMLInputElement>('compare').checked ? Number($<HTMLInputElement>('split').value) * canvas.width : canvas.width + 1;
  device.queue.writeBuffer(viewParams, 0, new Float32Array([split, Number($<HTMLInputElement>('exposure').value), film, film, canvas.width / film, 0, 0, 0]));
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: viewParams } }, { binding: 1, resource: l.createView() }, { binding: 2, resource: r.createView() }] });
  const enc = device.createCommandEncoder({ label: 'media live view' });
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
}

/** Mean RGB of every view's stage since the last cut, as a percentage of the raw stage's mean (one readback per view every `statsEvery` frames: not a timed region). */
async function stats(): Promise<void> {
  if (!rig) return;
  const device = rig.a!.device;
  for (const v of VIEWS) {
    const img = await readTextureRgba16f(device, texture(rig, v.id));
    let s = 0;
    const n = img.width * img.height;
    for (let i = 0; i < n; i++) s += (img.data[i * 4] as number) + (img.data[i * 4 + 1] as number) + (img.data[i * 4 + 2] as number);
    const list = sums.get(v.id) ?? [];
    list.push(s / (3 * n));
    sums.set(v.id, list);
  }
  const rawMean = mean(sums.get('raw') as number[]);
  const rows = VIEWS.filter((v) => v.id !== 'emission' && v.id !== 'emission-history').map((v) => {
    const m = mean(sums.get(v.id) as number[]);
    return `<tr><td>${v.label}</td><td class="v">${(m / rawMean * 100 - 100).toFixed(2)} %</td></tr>`;
  });
  $('stats').innerHTML = rows.join('');
  $('statsN').textContent = `${sums.get('raw')!.length} samples`;
}
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;

async function loop(): Promise<void> {
  requestAnimationFrame(loop);
  if (busy || building || !rig) return;
  if (paused && !stepOnce) { draw(); return; }
  busy = true;
  try {
    stepOnce = false;
    if ($<HTMLInputElement>('pan').checked) {
      orbit.yaw += 0.0035 * Math.sin(frames / 40);
    }
    const cam = camera();
    if (dirty) { rig.cut(); frames = 0; sums.clear(); dirty = false; }
    await rig.frame(cam);
    frames++;
    $('frameNo').textContent = String(frames);
    draw();
    if (frames % 8 === 0 || frames === 1) await stats();
  } catch (error) {
    setStatus(error instanceof Error ? error.message : String(error), true);
    paused = true;
  } finally {
    busy = false;
  }
}
let stepOnce = false;
let dirty = false;

// ---- UI
function fillSelect(id: string, value: string): void {
  const el = $<HTMLSelectElement>(id);
  el.innerHTML = VIEWS.map((v) => `<option value="${v.id}">${v.label}</option>`).join('');
  el.value = value;
  el.addEventListener('change', () => { $('blurbL').textContent = view($<HTMLSelectElement>('left').value).blurb; $('blurbR').textContent = view($<HTMLSelectElement>('right').value).blurb; });
}
fillSelect('left', q.get('left') ?? 'svgf-split');
fillSelect('right', q.get('right') ?? 'rest-temporal');
$('blurbL').textContent = view($<HTMLSelectElement>('left').value).blurb;
$('blurbR').textContent = view($<HTMLSelectElement>('right').value).blurb;
$<HTMLSelectElement>('scene').value = q.get('scene') ?? 'fog';
$<HTMLSelectElement>('res').value = q.get('res') ?? '256';
$<HTMLInputElement>('pan').checked = q.get('pan') === '1';
for (const id of ['scene', 'res']) $(id).addEventListener('change', () => void build());
$('pause').addEventListener('click', () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; });
$('step').addEventListener('click', () => { stepOnce = true; });
$('restart').addEventListener('click', () => { dirty = true; });
$('resetView').addEventListener('click', () => { resetOrbit(); dirty = true; });
$('pause').textContent = paused ? 'Resume' : 'Pause';

const canvasEl = $<HTMLCanvasElement>('canvas');
let drag: { x: number; y: number } | null = null;
canvasEl.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; canvasEl.setPointerCapture(e.pointerId); });
canvasEl.addEventListener('pointerup', () => { drag = null; });
canvasEl.addEventListener('pointermove', (e) => {
  if (!drag) return;
  orbit.yaw -= (e.clientX - drag.x) * 0.005;
  orbit.pitch = Math.max(-1.4, Math.min(1.4, orbit.pitch + (e.clientY - drag.y) * 0.005));
  drag = { x: e.clientX, y: e.clientY };
  // a moving camera is the point: histories reproject (no cut), the stats restart so they describe the stretch you are looking at
  sums.clear();
});
canvasEl.addEventListener('wheel', (e) => { e.preventDefault(); orbit.radius *= Math.exp(e.deltaY * 0.001); sums.clear(); }, { passive: false });

(window as unknown as { __mediaLive: unknown }).__mediaLive = {
  get frames() { return frames; },
  step: async (n: number) => { for (let i = 0; i < n; i++) { while (busy) await new Promise((r) => setTimeout(r, 2)); busy = true; try { await rig!.frame(camera()); frames++; } finally { busy = false; } } $('frameNo').textContent = String(frames); draw(); await stats(); return frames; },
  stats: () => Object.fromEntries([...sums].map(([k, v]) => [k, mean(v)])),
  pause: (p: boolean) => { paused = p; },
  orbit: () => orbit,
};

await build();
requestAnimationFrame(loop);
