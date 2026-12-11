/**
 * wf-tile-check (P3.5, tile / slab mode of `PtWavefront`): the film rendered as row slabs against the same wavefront untiled and against the megakernel, PER PIXEL, in ONE page.
 *
 * Per case: the adapter's megakernel (`mk`), an untiled plain wavefront (`wf`) and one tiled wavefront per variant (`tiles=<rows>,..` asks for that slab height, `paths=<n>,..` caps the paths
 * of a slab; the planner rounds heights to what the accumulator's binding offset allows, so the reported `rows` can differ from the request). All render `spp` passes of the same seed. The sampler's
 * numbers per pixel, the jitter and the path are the same in every one (a slab only moves the pixel's film row into the params record), so the tiled image must equal the untiled image up to the
 * compiler's float contraction (the kernels' text differs by the slab offset): gate `tol` (default 1e-5) on a pixel's largest |difference| over its largest |component| (floor 1e-3 of the mean),
 * the metric of wf-p5-check; bit-identical fraction reported. The megakernel comparison is the same metric (`cmp_mk`), skipped for a case with an `integrator` override the megakernel does not share.
 *
 * `film=WxH` resizes every kernel (a non-multiple of the slab and of the 8 x 8 camera workgroup, odd width and height exercise the remainder slab and the binding-offset alignment).
 *
 * `tiles=0` = as many rows as the device's binding limit allows (the 4K case: `film=3840x2160 tiles=0 spp=1`; the untiled kernel is then refused and the megakernel is the reference).
 *
 * Args: cases=cornell,cornell-spectral,...  tiles=64,100  paths=  spp=4  tol=1e-5  film=253x131
 */
import type { PtIntegratorOptions, PtMegakernel, PtWavefront } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter, type PtAdapterSettings } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
const deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string): void => {
  if (problems.length < 60) problems.push(m);
};

interface Case {
  scene: string;
  settings?: PtAdapterSettings;
  /** Integrator override applied to the wavefronts only (the megakernel is then not comparable: `cmp_mk` is skipped). */
  integrator?: PtIntegratorOptions;
}

const CASES: Record<string, Case> = {
  cornell: { scene: 'cornell' },
  'cornell-spectral': { scene: 'cornell', settings: { spectral: {} } },
  'cornell-bluenoise': { scene: 'cornell', integrator: { sampler: 'bluenoise' } },
  'vol-cornell-smoke': { scene: 'vol-cornell-smoke' },
  'tex-checker-cone': { scene: 'tex-checker', settings: { textureLod: 'cone' } },
};

interface Agreement {
  maxRelPx: number;
  overPx: number;
  same: number;
  total: number;
  nonFinite: number;
  worst: Array<[number, number]>;
}

function compare(a: Float32Array, b: Float32Array, tol: number): Agreement {
  const px = a.length / 4;
  let mean = 0;
  for (let i = 0; i < px; i++) for (let c = 0; c < 3; c++) if (Number.isFinite(a[i * 4 + c] as number)) mean += (a[i * 4 + c] as number) / (3 * px);
  const floor = 1e-3 * Math.max(1e-6, mean);
  const r: Agreement = { maxRelPx: 0, overPx: 0, same: 0, total: 0, nonFinite: 0, worst: [] };
  for (let i = 0; i < px; i++) {
    let diff = 0;
    let size = 0;
    let identical = true;
    for (let c = 0; c < 3; c++) {
      const va = a[i * 4 + c] as number;
      const vb = b[i * 4 + c] as number;
      if (!Number.isFinite(va) || !Number.isFinite(vb)) {
        r.nonFinite++;
        identical = false;
        continue;
      }
      if (!Object.is(va, vb)) identical = false;
      diff = Math.max(diff, Math.abs(vb - va));
      size = Math.max(size, Math.abs(va), Math.abs(vb));
    }
    const rel = diff / Math.max(size, floor);
    r.maxRelPx = Math.max(r.maxRelPx, rel);
    if (rel > tol) {
      r.overPx++;
      r.worst.push([i, rel]);
    }
    if (identical) r.same++;
    r.total++;
  }
  r.worst.sort((x, y) => y[1] - x[1]);
  r.worst.length = Math.min(r.worst.length, 8);
  return r;
}

async function render(device: GPUDevice, kernel: PtMegakernel | PtWavefront, spp: number): Promise<void> {
  const perSubmit = Math.min(4, 'maxPassesPerEncode' in kernel ? kernel.maxPassesPerEncode() : Infinity);
  const reset = device.createCommandEncoder({ label: 'tile reset' });
  kernel.reset(reset);
  device.queue.submit([reset.finish()]);
  for (let done = 0; done < spp; ) {
    const n = Math.min(perSubmit, spp - done);
    const e = device.createCommandEncoder({ label: 'tile samples' });
    kernel.encode(e, n);
    device.queue.submit([e.finish()]);
    done += n;
    await device.queue.onSubmittedWorkDone();
  }
}

async function runCase(name: string, c: Case, o: { spp: number; tol: number; film: [number, number] | null; rows: number[]; paths: number[] }): Promise<void> {
  const scene = getScene(c.scene);
  const adapter = new PtMegakernelAdapter({ volumeForcedNee: false, volumeEquiangular: false, ...(c.settings ?? {}) }) /* D38: megakernel vs wavefront tiles: no forced / equiangular on either */;
  await adapter.load(scene);
  const mk = adapter.renderer as PtMegakernel;
  const device = adapter.gpuContext!.device;
  const [w, h] = o.film ?? [scene.film.width, scene.film.height];
  if (o.film) mk.setFilm(w, h);
  metrics[`${name}_pixels`] = w * h;
    const make = async (tiles?: { rows?: number; maxPaths?: number }): Promise<PtWavefront> => {
    const wf = await adapter.createWavefrontKernel({ ...(c.integrator ? { integrator: c.integrator } : {}), wavefront: tiles ? { tiles } : {} });
    if (o.film) wf.setFilm(w, h);
    return wf;
  };
  let mkImage: Float32Array | null = null;
  if (!c.integrator) {
    await render(device, mk, o.spp);
    mkImage = (await mk.readImage()).data;
  }
  // the untiled wavefront is the reference; a film past the device's binding limit cannot build it (that is what tiles are for): then the megakernel is the reference
  let ref: Float32Array;
  try {
    const plain = await make();
    await render(device, plain, o.spp);
    ref = (await plain.readImage()).data;
    metrics[`${name}_plain_vs_mk_relpx_max`] = mkImage ? compare(mkImage, ref, o.tol).maxRelPx : -1;
    plain.destroy();
  } catch (error) {
    metrics[`${name}_untiled_fits`] = 0;
    note(`${name}: untiled wavefront refused: ${(error as Error).message}`);
    if (!mkImage) throw new Error(`${name}: no reference (untiled wavefront refused and the case has no megakernel image)`);
    ref = mkImage;
  }
  const variants: Array<[string, { rows?: number; maxPaths?: number }]> = [...o.rows.map((r): [string, { rows?: number }] => [r > 0 ? `rows${r}` : 'limit', r > 0 ? { rows: r } : {}]), ...o.paths.map((p): [string, { maxPaths?: number }] => [`paths${p}`, { maxPaths: p }])];
  for (const [vname, tiles] of variants) {
    const tag = `${name}_${vname}`;
    const wf = await make(tiles);
    const plan = wf.tilePlan;
    if (!plan) throw new Error(`${tag}: no tile plan`);
    metrics[`${tag}_tiles`] = plan.tiles.length;
    metrics[`${tag}_rows`] = plan.rows;
    metrics[`${tag}_last_rows`] = (plan.tiles[plan.tiles.length - 1] as { rows: number }).rows;
    metrics[`${tag}_slab_paths`] = plan.maxPaths;
    metrics[`${tag}_state_mib`] = (plan.maxPaths * wf.memory().stateBytesPerPath) / 2 ** 20;
    await render(device, wf, o.spp);
    const img = (await wf.readImage()).data;
    const a = compare(ref, img, o.tol);
    metrics[`${tag}_relpx_max`] = a.maxRelPx;
    metrics[`${tag}_relpx_over_tol`] = a.overPx;
    metrics[`${tag}_bit_identical_frac`] = a.same / Math.max(1, a.total);
    metrics[`${tag}_non_finite`] = a.nonFinite;
    if (mkImage) {
      const m = compare(mkImage, img, o.tol);
      metrics[`${tag}_cmp_mk_relpx_max`] = m.maxRelPx;
      metrics[`${tag}_cmp_mk_relpx_over_tol`] = m.overPx;
    }
    const bad = a.overPx > 0 || a.nonFinite > 0 || (mkImage !== null && (metrics[`${tag}_cmp_mk_relpx_over_tol`] as number) > 0);
    metrics[`${tag}_mismatch`] = bad ? 1 : 0;
    if (bad) note(`${tag}: ${a.overPx} of ${a.total} pixels differ from the untiled render by more than ${o.tol} (max ${a.maxRelPx}), non-finite ${a.nonFinite}; worst (x, y, rel) ${a.worst.map(([i, r]) => `(${i % w}, ${Math.floor(i / w)}, ${r.toExponential(1)})`).join(' ')}`);
    wf.destroy();
  }
  adapter.dispose();
}

try {
  const args = getArgs();
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  const names = (args.cases ?? 'cornell').split(',');
  const film = args.film ? (args.film.split('x').map(Number) as [number, number]) : null;
  const list = (s: string | undefined, fallback: string): number[] => (s ?? fallback).split(',').filter(Boolean).map(Number);
  const o = { spp: numberArg(args, 'spp', 4), tol: numberArg(args, 'tol', 1e-5), film, rows: list(args.tiles, '64'), paths: list(args.paths, '') };
  for (const n of names) {
    const c = CASES[n];
    if (!c) throw new Error(`unknown case '${n}' (have ${Object.keys(CASES).join(', ')})`);
    try {
      await runCase(n, c, o);
    } catch (error) {
      metrics[`${n}_mismatch`] = 1;
      note(`${n}: ${(error as Error).message}`);
    }
  }
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult({ scene: 'wf-tile-check', renderer: 'ours', config: { cases: names.join(','), tiles: o.rows.join(','), paths: o.paths.join(','), spp: o.spp, tol: o.tol, film: args.film ?? 'scene' }, valid: total === 0 && deviceErrors.length === 0, metrics: { ...metrics, mismatches: total }, notes: { problems } }, { adapter: adapterSummary, deviceErrors });
  if (total > 0) throw new Error(`wf-tile-check: ${total} mismatches. First:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
