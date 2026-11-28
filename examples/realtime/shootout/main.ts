/**
 * Denoiser shoot-out: two denoisers on the same path-traced frames, side by side with a draggable divider.
 *
 *   PtMegakernel { mode: 'realtime' }   one sample per pixel per frame, traced ONCE per frame
 *   two RealtimeChains (examples/shared) each packs the same planes and runs the denoiser picked for its side, then the upscaler
 *   StageView                           the left chain's picture left of the divider, the right chain's right of it
 *
 * The arms (`./arms.ts`) are the denoisers of `denoiser/realtime`, `denoiser/ffx` and OIDN, plus the plain average of a still camera and the
 * raw frame. An arm the installed `denoiser` package lacks is shown disabled with the reason. The internal page that scores the same arms
 * is bench/pages/denoiser-shootout.ts.
 *
 * URL: `?left=&right=` arm ids, `split=0.5`, `upscale=0|1`, `orbit=1`, `scene=` (as every example), `tza=<url>` OIDN weights from another base URL.
 * Headless checks: `globalThis.__shootout` and `__realtime` (frames, `read(stage)` of the left side).
 */
import { PtMegakernel, ptSceneOptions, type PtLookAtCamera } from '@pmndrs/pathtracer';
import type { GpuScene } from '@pmndrs/raytracer';
import { defineExample } from '../../shared/example.ts';
import { chainFeatures, DEFAULT_OIDN, RealtimeChain, StageView, type ChainStage } from '../../shared/realtime-chain.ts';
import { scenePicker, type ScenePicker } from '../../shared/scene-picker.ts';
import { ARMS, armById, HOW_TO_READ, type ShootoutArm } from './arms.ts';

const CSS = `
.sh-ui { position: fixed; z-index: 90; top: 64px; left: 12px; right: 336px; display: grid; gap: 8px; pointer-events: none; font: 13px/1.45 var(--font); color: var(--text); }
.sh-ui > * { pointer-events: auto; }
.sh-card { padding: 10px 12px; border-radius: 10px; background: rgba(14, 14, 12, 0.8); border: 1px solid var(--border); backdrop-filter: blur(6px); min-width: 0; }
.sh-how summary { cursor: pointer; font-weight: 600; }
.sh-how p { margin: 6px 0 0; color: var(--muted); max-width: 90ch; }
.sh-sides { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.sh-side b { display: block; font-size: 11px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
.sh-side select { width: 100%; padding: 5px 6px; border-radius: 6px; background: var(--surface-2); color: var(--text); border: 1px solid var(--border-strong); font: inherit; }
.sh-side p { margin: 6px 0 4px; color: var(--muted); }
.sh-side .sh-ms { font: 12px var(--mono); color: var(--text); }
.sh-side .sh-err { color: var(--danger); }
.sh-divider { position: fixed; z-index: 80; top: 0; bottom: 0; width: 28px; margin-left: -14px; cursor: ew-resize; touch-action: none; outline: none; }
.sh-divider::after { content: ''; position: absolute; top: 50%; left: 50%; width: 22px; height: 40px; margin: -20px 0 0 -11px; border-radius: 11px; background: rgba(14, 14, 12, 0.85); border: 2px solid var(--text); box-sizing: border-box; }
.sh-divider:focus-visible::after { border-color: var(--accent); }
@media (max-width: 720px) { .sh-ui { right: 12px; } .sh-sides { grid-template-columns: 1fr; } }
`;

/** A DOM element with properties and children. */
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> = {}, ...children: (Node | string)[]): HTMLElementTagNameMap[K] {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

defineExample(async (ctx) => {
  const { device, caps, pane, stats } = ctx;
  const search = new URLSearchParams(location.search);
  const params = {
    orbit: search.get('orbit') === '1',
    upscale: search.get('upscale') !== '0',
    exposure: 1,
    ratio: 2,
    maxDepth: 2,
  };
  let split = Math.min(0.98, Math.max(0.02, Number(search.get('split') ?? 0.5) || 0.5));
  const features = await chainFeatures();
  // Arms the installed `denoiser` cannot run stay in the pickers, disabled, with the reason.
  const arms: ShootoutArm[] = ARMS.map((a) => (a.needs === 'gi1' && !features.gi1 ? { ...a, disabled: 'needs a newer denoiser package than this page installs (no GI-1.0 yet)' } : a));
  const usable = (id: string | null, fallback: string) => (id && arms.some((a) => a.id === id && !a.disabled) ? id : fallback);
  const sideArm: [string, string] = [usable(search.get('left'), 'svgf'), usable(search.get('right'), 'svgf-auto')];
  const tzaUrl = search.get('tza') ?? undefined;

  // ---------------------------------------------------------------- page furniture: how to read, two pickers, the divider
  document.head.append(el('style', { textContent: CSS }));
  const ui = el('div', { className: 'sh-ui' });
  const how = el('details', { className: 'sh-card sh-how', open: true }, el('summary', { textContent: 'How to read this' }), el('p', { textContent: HOW_TO_READ }));
  const sides = el('div', { className: 'sh-sides' });
  const selects: HTMLSelectElement[] = [];
  const blurbs: HTMLElement[] = [];
  const readouts: HTMLElement[] = [];
  for (const k of [0, 1] as const) {
    const select = el('select', { id: k === 0 ? 'left' : 'right', ariaLabel: k === 0 ? 'Left denoiser' : 'Right denoiser' });
    for (const a of arms) {
      const option = new Option(a.disabled ? `${a.label} (${a.disabled})` : a.label, a.id);
      option.disabled = !!a.disabled;
      select.add(option);
    }
    select.value = sideArm[k];
    const blurb = el('p');
    const readout = el('div', { className: 'sh-ms' });
    sides.append(el('div', { className: 'sh-card sh-side' }, el('b', { textContent: k === 0 ? 'Left of the divider' : 'Right of the divider' }), select, blurb, readout));
    selects.push(select);
    blurbs.push(blurb);
    readouts.push(readout);
  }
  ui.append(how, sides);
  const divider = el('div', { className: 'sh-divider', tabIndex: 0, role: 'slider', ariaLabel: 'Divider between the two denoisers' });
  document.body.append(ui, divider);
  const placeDivider = () => {
    divider.style.left = `${split * 100}%`;
    divider.setAttribute('aria-valuenow', String(Math.round(split * 100)));
  };
  const syncUrl = () => {
    const p = new URLSearchParams(location.search);
    p.set('left', sideArm[0]);
    p.set('right', sideArm[1]);
    p.set('split', split.toFixed(3));
    p.set('upscale', params.upscale ? '1' : '0');
    p.set('orbit', params.orbit ? '1' : '0');
    history.replaceState(null, '', `?${p}`);
  };
  const setSplit = (x: number) => {
    split = Math.min(0.98, Math.max(0.02, x));
    placeDivider();
    syncUrl();
  };
  placeDivider();
  divider.addEventListener('pointerdown', (e) => divider.setPointerCapture(e.pointerId));
  divider.addEventListener('pointermove', (e) => {
    if (divider.hasPointerCapture(e.pointerId)) setSplit(e.clientX / innerWidth);
  });
  divider.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      setSplit(split + (e.key === 'ArrowLeft' ? -0.02 : 0.02));
    }
  });

  // ---------------------------------------------------------------- the path tracer and the two chains
  const show = new StageView(device, ctx.format);
  let pt: PtMegakernel | null = null;
  let chains: [RealtimeChain, RealtimeChain] | null = null;
  let scene: GpuScene | null = null;
  let camera: PtLookAtCamera | null = null;
  let chainKey = '';
  let building = false;
  let applying = 0;
  let moved = true;
  let frames = 0;
  // An OIDN side waits for its network: no new frame starts while one is in flight, and its result is drawn on the next tick.
  let pending: Promise<void> | null = null;
  let showResult = false;
  const side = (k: 0 | 1) => (chains as [RealtimeChain, RealtimeChain])[k];

  const setNote = (k: 0 | 1, text: string | null) => {
    blurbs[k]!.textContent = armById(sideArm[k])?.blurb ?? '';
    if (text) blurbs[k]!.append(el('br'), el('span', { className: 'sh-err', textContent: text }));
  };
  for (const k of [0, 1] as const) setNote(k, null);

  /** Puts an arm on one side. A failure (a missing weight file, an option the installed package does not take) puts the raw frame there and says so. */
  const applyArm = async (k: 0 | 1, id: string): Promise<void> => {
    const chain = side(k);
    const arm = armById(id);
    if (!arm || arm.disabled) return;
    applying++;
    try {
      chain.oidn = { ...DEFAULT_OIDN, hold: false, ...arm.oidn };
      if (arm.kind === 'svgf') await chain.setSvgfVariant(arm.variant ?? 'default');
      chain.setDenoiser(arm.kind);
      if (arm.kind === 'oidn') {
        ctx.progress('Loading the neural network weights (a few MB, first use only)…');
        await chain.ready();
        ctx.progress(null);
      }
      sideArm[k] = id;
      setNote(k, null);
    } catch (error) {
      ctx.progress(null);
      console.error(error);
      chain.setDenoiser('none');
      sideArm[k] = 'raw';
      selects[k]!.value = 'raw';
      setNote(k, `${arm.label} did not start: ${error instanceof Error ? error.message : String(error)}. Showing the raw frame instead.`);
    } finally {
      applying--;
      chain.upscaleOn = params.upscale;
      chain.resetHistory();
      moved = true;
      syncUrl();
    }
  };

  const rebuildKernel = async () => {
    if (!scene || !camera) return;
    ctx.progress('Compiling…');
    try {
      const next = await PtMegakernel.create(device, caps, ptSceneOptions(scene, { mode: 'realtime' }));
      next.setScene(scene.trace, scene.buffers);
      next.setLimits({ maxDepth: params.maxDepth, rrStartDepth: 0, textureConeScale: 1 });
      const old = pt;
      pt = next;
      chainKey = '';
      ctx.progress(null);
      await device.queue.onSubmittedWorkDone();
      old?.destroy();
    } catch (error) {
      ctx.error('The path tracer does not compile', error);
    }
  };

  /** The chains are sized for one render and display size: rebuilt when the canvas or the ratio changes. */
  const ensureChains = async (display: [number, number]) => {
    if (!scene || !pt || !camera) return;
    const w = Math.max(8, Math.round(display[0] / params.ratio));
    const h = Math.max(8, Math.round(display[1] / params.ratio));
    // The denoiser reads view depth beyond `far` as sky: reach past the whole scene from the camera, with room to orbit out.
    const b = scene.copy.bounds;
    const reach = Math.hypot(camera.position[0] - b.center[0], camera.position[1] - b.center[1], camera.position[2] - b.center[2]) + b.radius;
    const far = Math.max(200, 4 * reach);
    const key = [w, h, ...display, far].join(',');
    if (key === chainKey || building) return;
    building = true;
    try {
      await pending;
      const settings = { width: w, height: h, displayWidth: display[0], displayHeight: display[1], near: 0.01, far, ...(tzaUrl ? { tzaUrl } : {}) };
      const next: [RealtimeChain, RealtimeChain] = [await RealtimeChain.create(device, settings), await RealtimeChain.create(device, settings)];
      const old = chains;
      chains = next;
      await Promise.all([applyArm(0, sideArm[0]), applyArm(1, sideArm[1])]);
      pt.setFilm(w, h);
      chainKey = key;
      moved = true;
      await device.queue.onSubmittedWorkDone();
      old?.forEach((c) => c.destroy());
    } catch (error) {
      ctx.error('The chain failed to start', error);
    } finally {
      building = false;
    }
  };

  for (const k of [0, 1] as const) {
    selects[k]!.addEventListener('change', () => {
      setNote(k, null);
      if (chains) void (pending ?? Promise.resolve()).then(() => applyArm(k, selects[k]!.value));
      else sideArm[k] = selects[k]!.value;
      blurbs[k]!.textContent = armById(selects[k]!.value)?.blurb ?? '';
    });
  }

  // ---------------------------------------------------------------- controls
  const sceneFolder = pane.addFolder({ title: 'Scene' });
  // scenePicker calls back before it returns: read the orbit camera only once it has.
  let picker: ScenePicker | null = null;
  picker = await scenePicker(ctx, sceneFolder, 'Cornell box', async (next, loaded) => {
    scene = next;
    camera = loaded.camera;
    await rebuildKernel();
  }, () => {
    if (!picker) return;
    camera = picker.orbit.camera;
  });
  sceneFolder.addBinding(params, 'orbit', { label: 'orbit by itself' }).on('change', () => syncUrl());

  const viewFolder = pane.addFolder({ title: 'View' });
  viewFolder.addBinding(params, 'upscale', { label: 'upscaler' }).on('change', () => {
    for (const c of chains ?? []) c.upscaleOn = params.upscale;
    syncUrl();
  });
  viewFolder.addBinding(params, 'exposure', { min: 0.1, max: 8 }).on('change', () => {
    show.exposure = params.exposure;
  });
  viewFolder.addBinding(params, 'ratio', { label: 'render scale', options: { 'Half of display (2x)': 2, 'Third (3x)': 3, 'Full (1x)': 1 } }).on('change', () => (chainKey = ''));
  stats.set('image', 'path traced, 1 sample per pixel per frame · no raster');

  // ---------------------------------------------------------------- headless checks
  const stageOf = (): ChainStage => (params.upscale ? 'final' : 'denoised');
  const checks = {
    get frames() { return frames; },
    size: () => (chains ? [chains[0].s.displayWidth, chains[0].s.displayHeight] : [0, 0]),
    /** One side's stage as linear values (default: the left side's displayed stage). */
    read: (stage?: ChainStage, k: 0 | 1 = 0) => (chains ? chains[k].read(stage ?? stageOf()) : Promise.resolve(new Float32Array(0))),
    arms: () => arms.map((a) => ({ id: a.id, disabled: a.disabled ?? null })),
    sideArms: () => [...sideArm],
    notes: () => blurbs.map((b) => b.textContent),
    readouts: () => readouts.map((r) => r.textContent),
    /** Puts arms on both sides (the pickers follow) and resolves once both are applied. */
    async setArms(left: string, right: string) {
      selects[0]!.value = left;
      selects[1]!.value = right;
      await pending;
      await Promise.all([applyArm(0, left), applyArm(1, right)]);
    },
    setSplit,
    get split() { return split; },
  };
  (globalThis as { __realtime?: unknown }).__realtime = checks;
  (globalThis as { __shootout?: unknown }).__shootout = checks;

  // ---------------------------------------------------------------- frame loop
  const draw = (encoder: GPUCommandEncoder, c: [RealtimeChain, RealtimeChain], display: [number, number]) => {
    const target = ctx.target();
    const x = Math.round(display[0] * split);
    show.encode(encoder, c[0].stage(stageOf()), target, display, { slot: 0, columns: [0, x] });
    show.encode(encoder, c[1].stage(stageOf()), target, display, { slot: 1, columns: [x, display[0]], load: true, divider: true });
    frames++;
    stats.set('render', `${c[0].s.width} × ${c[0].s.height}${params.upscale ? ` → ${display[0]} × ${display[1]}` : ' (upscaler off)'}`);
  };

  let lastReadout = 0;
  const showReadouts = (c: [RealtimeChain, RealtimeChain], now: number) => {
    if (now - lastReadout < 400) return;
    lastReadout = now;
    for (const k of [0, 1] as const) {
      const gpu = c[k].gpuMs();
      const wall = c[k].lastPostMs;
      readouts[k]!.textContent = gpu !== null ? `denoiser: ${gpu.toFixed(2)} ms on the GPU` : `about ${wall.toFixed(1)} ms on the CPU side (no GPU timer for this one) · ${c[k].lastDenoiser}`;
    }
  };

  let last: PtLookAtCamera | null = null;
  let swingClock = 0;
  let swingApplied = 0;
  ctx.loop((encoder, dt) => {
    if (!camera || pending || applying) return false;
    if (picker) {
      // A swing of about 20 degrees either way: a full turn would leave a closed box such as the Cornell box and show its outside. A drag by hand still works on top.
      swingClock += params.orbit ? Math.min(dt, 50) : 0;
      const swing = params.orbit ? 0.35 * Math.sin(swingClock * 0.0008) : 0;
      if (swing !== swingApplied) {
        picker.orbit.yaw += swing - swingApplied;
        swingApplied = swing;
        camera = picker.orbit.camera;
      }
    }
    const display = ctx.filmSize();
    void ensureChains(display);
    const c = chains;
    if (!pt || !c || chainKey === '' || c[0].s.displayWidth !== display[0] || c[0].s.displayHeight !== display[1]) return false;
    if (showResult) {
      showResult = false;
      draw(encoder, c, display);
      showReadouts(c, performance.now());
      return true;
    }

    // One sample per pixel, traced once and packed for each chain in one submit: the denoisers and the upscalers submit theirs after it.
    const trace = device.createCommandEncoder({ label: 'shootout trace' });
    if (moved || !last) {
      pt.setCamera(camera);
      pt.setPrevCamera(camera);
      for (const chain of c) chain.resetHistory();
      moved = false;
    } else pt.nextFrame(camera);
    last = camera;
    for (const chain of c) chain.beginFrame(trace);
    pt.encode(trace, 1);
    for (const chain of c) {
      chain.accumulate(trace, pt.frameBuffers);
      chain.pack(trace);
    }
    device.queue.submit([trace.finish()]);
    const posts = c.map((chain) => chain.post(camera as PtLookAtCamera, Math.min(dt, 100) / 1000)).filter((p): p is Promise<void> => p instanceof Promise);
    if (posts.length) {
      pending = Promise.all(posts).then(
        () => { pending = null; showResult = true; },
        (error) => { pending = null; ctx.error('A denoiser failed', error); },
      );
      return false;
    }
    draw(encoder, c, display);
    showReadouts(c, performance.now());
    return true;
  });
});
