/**
 * render-until-check (V2.5a): `PtMegakernel.renderUntil` on a cloud scene with `integrator.volumes.outputs`.
 * Renders until the relative standard error of the image mean is below `se` (default 1e-3) or `max` samples, and reports the samples used, the achieved SE, the image mean and the
 * history (the SE after each batch times sqrt(samples) should be flat: 1/sqrt(N) scaling).
 * V2.5b: `adaptive=1` renders the same target twice, uniform then with per-pixel adaptive sampling (`volumes.adaptive`, minSamples `min`=64), and reports samples traced,
 * wall time, the luminance mean of both and the relMSE between the two images; `upload=1` uploads the samples-per-pixel map and both radiance images as PFMs.
 * V2.5c: `bias=1` measures the stopping bias of the adaptive variants: one uniform reference (`refspp`, default 8192, seed 1000), then every variant of `variants=` (default
 * uniform,min64,min256,min512,alloc,robust) over `seeds` (default 6) independent seeds on ONE adaptive kernel; per variant: total samples (pilot included), wall ms, the image mean luminance
 * over the seeds and relBias = (mean - reference) / reference with its standard error (sd over seeds / sqrt(seeds); the reference's own SE is reported once). `pixel=<target>` is required,
 * `uni` (default 256) = spp of the `uniform` control, `abatch` (default 64) = batch of the min* / robust variants, `pilot` (64), `budgetscale` (1).
 * Args: scene=vol-cl-sph-g85-a99-t50  se=0.001  pixel=0 (per-pixel quantile target, 0 = off)  pixelq=0.99  max=16384  first=64  w= h= (film override)
 */
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter, uploadImage, watchDevice } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { ptRenderAllocated, ptStopMeasure, type PtStopOptions } from '../../packages/pathtracer/src/integrator/render-until.ts';

let adapterSummary: AdapterSummary | undefined;
try {
  const args = getArgs();
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  const name = args.scene ?? 'vol-cl-sph-g85-a99-t50';
  let scene = getScene(name);
  if (args.w && args.h) scene = { ...scene, film: { ...scene.film, width: numberArg(args, 'w', 0), height: numberArg(args, 'h', 0) } };
  const se = numberArg(args, 'se', 1e-3);
  const pixel = numberArg(args, 'pixel', 0);
  const adapter = new PtMegakernelAdapter({ passesPerSubmit: 8, volumeOutputs: true });
  await adapter.load(scene);
  const deviceErrors = watchDevice(adapter.gpuContext!.device);
  const target = {
    ...(se > 0 ? { meanRelSe: se } : {}),
    ...(pixel > 0 ? { pixelRelSe: { below: pixel, quantile: numberArg(args, 'pixelq', 0.99) } } : {}),
    maxSamples: args.bias === '1' || args.skipbase === '1' ? 64 : numberArg(args, 'max', 16384),
    firstBatch: numberArg(args, 'first', 64),
  };
  // V875 (issue #22): `split=slices|lanes` builds the tile kernels with `volumes.tileSplit` (`splitmax` 2 | 4 | 8, default 4) and the tiled renders split hot tiles (`splittarget` = passes a split tile should need at most).
  const splitArg = args.split === 'slices' || args.split === 'lanes' ? { mode: args.split, max: numberArg(args, 'splitmax', 4) } : undefined;
  const splitRun = splitArg ? { split: { max: splitArg.max, ...(args.splittarget ? { targetPasses: numberArg(args, 'splittarget', 0) } : {}) } } : {};
  const kernel = await adapter.createKernel();
  const t0 = performance.now();
  const r = await kernel.renderUntil(target);
  const wallMs = performance.now() - t0;
  const o = r.outputs;
  let mean = 0;
  for (let i = 0; i < o.width * o.height; i++) mean += (0.2126 * (o.radiance[i * 3] as number) + 0.7152 * (o.radiance[i * 3 + 1] as number) + 0.0722 * (o.radiance[i * 3 + 2] as number)) / (o.width * o.height);
  const metrics: Record<string, number> = {
    samples: r.samples,
    met: r.met ? 1 : 0,
    achieved_mean_rel_se: r.achieved.meanRelSe,
    achieved_pixel_rel_se: r.achieved.pixelRelSe,
    image_mean_luminance: mean,
    wall_ms: wallMs,
  };
  const lum = (o: { radiance: Float32Array }, i: number) => 0.2126 * (o.radiance[i * 3] as number) + 0.7152 * (o.radiance[i * 3 + 1] as number) + 0.0722 * (o.radiance[i * 3 + 2] as number);
  if (args.adaptive === '1') {
    if (pixel <= 0) throw new Error('adaptive=1 needs pixel=<target>');
    const minSamples = numberArg(args, 'min', 64);
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const ak = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true } } as never });
    const t1 = performance.now();
    const ar = await ak.renderUntil({ ...target, adaptive: true, minSamples, firstBatch: numberArg(args, 'abatch', minSamples) });
    const adaptiveMs = performance.now() - t1;
    const ao = ar.outputs, pp = ar.perPixel!;
    const px = o.width * o.height;
    let sumU = 0, sumA = 0, mse = 0, ref2 = 0;
    for (let i = 0; i < px; i++) { const u = lum(o, i), a = lum(ao, i); sumU += u; sumA += a; mse += (a - u) * (a - u); ref2 += u * u; }
    // expected relMSE of two independent renders at the same SE: sum of both per-pixel variances / sum of mean^2
    let var2 = 0;
    for (let i = 0; i < px; i++) { const su = (0.2126 * (o.stdError[i * 3] as number) + 0.7152 * (o.stdError[i * 3 + 1] as number) + 0.0722 * (o.stdError[i * 3 + 2] as number)); const sa = (0.2126 * (ao.stdError[i * 3] as number) + 0.7152 * (ao.stdError[i * 3 + 1] as number) + 0.0722 * (ao.stdError[i * 3 + 2] as number)); var2 += su * su + sa * sa; }
    const uniformTotal = r.samples * px;
    Object.assign(metrics, {
      uniform_total_samples: uniformTotal, adaptive_total_samples: pp.total, adaptive_saving: 1 - pp.total / uniformTotal,
      adaptive_spp_min: pp.min, adaptive_spp_mean: pp.mean, adaptive_spp_max: pp.max, adaptive_passes: ar.samples, adaptive_met: ar.met ? 1 : 0,
      adaptive_done_fraction: pp.doneFraction, adaptive_wall_ms: adaptiveMs,
      adaptive_image_mean_luminance: sumA / px, uniform_image_mean_luminance: sumU / px, mean_rel_diff: (sumA - sumU) / sumU,
      rel_mse_adaptive_vs_uniform: mse / ref2, rel_mse_expected_from_se: var2 / ref2,
      adaptive_achieved_pixel_rel_se: ar.achieved.pixelRelSe,
    });
    if (args.upload === '1') {
      await uploadImage('spp-map', { width: ao.width, height: ao.height, channels: 3, data: Float32Array.from({ length: px * 3 }, (_, k) => (ao.sampleCount[Math.floor(k / 3)] as number)) });
      await uploadImage('uniform', { width: o.width, height: o.height, channels: 3, data: o.radiance });
      await uploadImage('adaptive', { width: ao.width, height: ao.height, channels: 3, data: ao.radiance });
    }
  }
  if (args.bias === '1') {
    if (pixel <= 0) throw new Error('bias=1 needs pixel=<target>');
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const ak = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true } } as never });
    const device = adapter.gpuContext!.device;
    const restart = async (seed: number) => { const e = device.createCommandEncoder(); ak.reset(e); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); ak.setSeed(seed); };
    const kernelLike = { renderUntil: (o: PtStopOptions) => ak.renderUntil(o), restart };
    const px = o.width * o.height;
    const imageMean = (x: { radiance: Float32Array }) => { let t = 0; for (let i = 0; i < px; i++) t += lum(x, i); return t / px; };
    const refSpp = numberArg(args, 'refspp', 8192);
    await restart(1000);
    const rr = await ak.renderUntil({ pixelRelSe: { below: 0 }, firstBatch: refSpp, maxSamples: refSpp });
    const refMean = imageMean(rr.outputs);
    let se2 = 0;
    for (let i = 0; i < px; i++) { const s1 = 0.2126 * (rr.outputs.stdError[i * 3] as number) + 0.7152 * (rr.outputs.stdError[i * 3 + 1] as number) + 0.0722 * (rr.outputs.stdError[i * 3 + 2] as number); se2 += s1 * s1; }
    const refSe = Math.sqrt(se2) / px;
    metrics.ref_mean_luminance = refMean; metrics.ref_rel_se = refSe / refMean; metrics.ref_spp = refSpp;
    const seeds = numberArg(args, 'seeds', 6), uni = numberArg(args, 'uni', 256), abatch = numberArg(args, 'abatch', 64), pilot = numberArg(args, 'pilot', 64);
    const q = { below: pixel, quantile: numberArg(args, 'pixelq', 0.99) };
    const maxS = numberArg(args, 'max', 16384);  // per-pixel cap of the variants (the initial uniform run is capped at 64 in bias mode)
    const variants = (args.variants ?? 'uniform,min64,min256,min512,alloc,robust').split(',');
    const table: string[] = [];
    for (const v of variants) {
      const means: number[] = [], totals: number[] = [], walls: number[] = [];
      for (let k = 0; k < seeds; k++) {
        await restart(1 + k);
        const t = performance.now();
        let img: { radiance: Float32Array }, total: number;
        if (v === 'uniform') { const r1 = await ak.renderUntil({ pixelRelSe: { below: 0 }, firstBatch: uni, maxSamples: uni }); img = r1.outputs; total = uni * px; }
        else if (v === 'alloc') {
          const r1 = await ptRenderAllocated(kernelLike, { pixelRelSe: q, pilotSamples: pilot, minSamples: numberArg(args, 'amin', 16), maxSamples: maxS, firstBatch: numberArg(args, 'agrid', 16), seed: 5000 + k, budgetScale: numberArg(args, 'budgetscale', 1), dilate: args.dilate !== '0' });
          img = r1.outputs; total = r1.totalWithPilot;
        } else {
          const min = v.startsWith('min') ? Number(v.slice(3)) : numberArg(args, 'rmin', 64);
          const extra: Partial<PtStopOptions> = v === 'robust' ? { consecutive: numberArg(args, 'consec', 2), maxBatchRatio: numberArg(args, 'ratio', 3) } : {};
          const r1 = await ak.renderUntil({ pixelRelSe: q, adaptive: true, minSamples: min, firstBatch: abatch, maxSamples: maxS, ...extra });
          img = r1.outputs; total = r1.perPixel!.total;
        }
        walls.push(performance.now() - t); totals.push(total); means.push(imageMean(img));
      }
      const mu = means.reduce((a, b) => a + b, 0) / seeds;
      const sd = Math.sqrt(means.reduce((a, b) => a + (b - mu) * (b - mu), 0) / Math.max(1, seeds - 1));
      const relBias = (mu - refMean) / refMean, relBiasSe = sd / Math.sqrt(seeds) / refMean;
      const tot = totals.reduce((a, b) => a + b, 0) / seeds, wall = walls.reduce((a, b) => a + b, 0) / seeds;
      Object.assign(metrics, { [`${v}_total_samples`]: tot, [`${v}_spp_mean`]: tot / px, [`${v}_wall_ms`]: wall, [`${v}_rel_bias`]: relBias, [`${v}_rel_bias_se`]: relBiasSe, [`${v}_seed_sd_rel`]: sd / refMean });
      table.push(`${v}: spp=${(tot / px).toFixed(1)} wall=${wall.toFixed(0)}ms relBias=${(relBias * 100).toFixed(3)}% +- ${(relBiasSe * 100).toFixed(3)}% (z=${(relBias / Math.max(1e-12, Math.hypot(relBiasSe, refSe / refMean))).toFixed(1)})`);
    }
    (globalThis as Record<string, unknown>).__biasTable = table;
    console.log(table.join('\n'));
  }
  if (args.match === '1') {
    // V2.5 close: NOISE-MATCHED allocated vs uniform. Per seed: allocate (PtMegakernel.renderAllocated) -> its achieved image-mean relSE and p99 pixel relSE;
    // a uniform render of `uni` spp gives the same two numbers, and 1/sqrt(N) scaling (verified by V2.5a) gives the uniform spp that matches: spp = uni (m_uni / m_alloc)^2.
    if (pixel <= 0) throw new Error('match=1 needs pixel=<target>');
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const ak = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true } } as never });
    const px = o.width * o.height, seeds = numberArg(args, 'seeds', 3), uni = numberArg(args, 'uni', 256), q = { below: pixel, quantile: numberArg(args, 'pixelq', 0.99) };
    const rows: string[] = [];
    const acc = { alloc: 0, uniMean: 0, uniP99: 0, aMs: 0, uMs: 0 };
    for (let k = 0; k < seeds; k++) {
      await ak.restartFresh(1 + k);
      let t = performance.now();
      const a = await ak.renderAllocated({ pixelRelSe: q, pilotSamples: numberArg(args, 'pilot', 64), minSamples: numberArg(args, 'amin', 16), maxSamples: numberArg(args, 'max', 4096), firstBatch: numberArg(args, 'agrid', 16), seed: 5000 + k, budgetScale: numberArg(args, 'budgetscale', 1) });
      const aMs = performance.now() - t;
      const am = ptStopMeasure(a.outputs, { pixelRelSe: q });
      await ak.restartFresh(100 + k);
      t = performance.now();
      const u = await ak.renderUntil({ pixelRelSe: { below: 0 }, firstBatch: uni, maxSamples: uni });
      const uMs = performance.now() - t;
      const um = ptStopMeasure(u.outputs, { pixelRelSe: q });
      const needMean = uni * (um.meanRelSe / am.meanRelSe) ** 2, needP99 = uni * (um.pixelRelSe / am.pixelRelSe) ** 2;
      acc.alloc += a.totalWithPilot / px; acc.uniMean += needMean; acc.uniP99 += needP99; acc.aMs += aMs; acc.uMs += uMs * Math.max(needMean, needP99) / uni;
      rows.push(`seed ${k}: alloc spp=${(a.totalWithPilot / px).toFixed(1)} (pilot incl.) meanSE=${am.meanRelSe.toExponential(2)} p99=${am.pixelRelSe.toFixed(4)} wall=${aMs.toFixed(0)}ms | uniform@${uni}: meanSE=${um.meanRelSe.toExponential(2)} p99=${um.pixelRelSe.toFixed(4)} -> equal-mean spp=${needMean.toFixed(1)} equal-p99 spp=${needP99.toFixed(1)}`);
    }
    Object.assign(metrics, { match_alloc_spp: acc.alloc / seeds, match_uniform_spp_equal_mean_se: acc.uniMean / seeds, match_uniform_spp_equal_p99: acc.uniP99 / seeds, match_saving_mean_se: 1 - (acc.alloc / seeds) / (acc.uniMean / seeds), match_saving_p99: 1 - (acc.alloc / seeds) / (acc.uniP99 / seeds), match_alloc_wall_ms: acc.aMs / seeds, match_uniform_wall_ms_estimated: acc.uMs / seeds });
    (globalThis as Record<string, unknown>).__biasTable = rows;
    console.log(rows.join('\n'));
  }
  if (args.tiles === '1') {
    // V810 (issue #22): tile-level retirement. Per seed (HASHED seeds, CLAUDE.md "Render seeds"): per-pixel allocated (`renderAllocated`), tile-retired (`renderAllocatedTiled`) and a uniform render of `uni` spp,
    // the two noise-matching numbers of match=1 (equal-p99 uniform spp from 1/sqrt(N)) and wall times; the order of the three rotates per seed. Wall times are best effort (load recorded by the runner).
    if (pixel <= 0) throw new Error('tiles=1 needs pixel=<target>');
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const ak = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true } } as never });
    const tk = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true, tiles: true, ...(splitArg ? { tileSplit: splitArg } : {}) } } as never });
    const px = o.width * o.height, seeds = numberArg(args, 'seeds', 3), uni = numberArg(args, 'uni', 256), q = { below: pixel, quantile: numberArg(args, 'pixelq', 0.99) };
    const hs = (v: number) => { let x = v >>> 0; x = Math.imul(x ^ (x >>> 16), 0x7feb352d); x = Math.imul(x ^ (x >>> 15), 0x846ca68b); return (x ^ (x >>> 16)) >>> 0; };
    const opts = { pixelRelSe: q, pilotSamples: numberArg(args, 'pilot', 64), minSamples: numberArg(args, 'amin', 16), maxSamples: numberArg(args, 'max', 4096), firstBatch: numberArg(args, 'agrid', 16), budgetScale: numberArg(args, 'budgetscale', 1) };
    const rows: string[] = [];
    const acc = { alloc: 0, tiled: 0, tilePix: 0, uniP99: 0, uniP99A: 0, aMs: 0, tMs: 0, uMs: 0, uMsA: 0, pilotMs: 0, renderMs: 0, readMs: 0, aP99: 0, tP99: 0 };
    for (let k = 0; k < seeds; k++) {
      const order = [['a', 'u', 't'], ['t', 'a', 'u'], ['u', 't', 'a']][k % 3]!;
      const m: Record<string, { ms: number; spp: number; p99: number; mean: number }> = {};
      for (const kind of order) {
        const t = performance.now();
        if (kind === 'a') {
          await ak.restartFresh(hs(1 + k));
          const a = await ak.renderAllocated({ ...opts, seed: hs(5000 + k) });
          m.a = { ms: performance.now() - t, spp: a.totalWithPilot / px, p99: ptStopMeasure(a.outputs, { pixelRelSe: q }).pixelRelSe, mean: ptStopMeasure(a.outputs, { pixelRelSe: q }).meanRelSe };
        } else if (kind === 't') {
          await tk.restartFresh(hs(1 + k));
          const a = await tk.renderAllocatedTiled({ ...opts, seed: hs(5000 + k), tileQuantile: numberArg(args, 'tileq', 1), ...splitRun, ...(args.capq ? { capQuantile: numberArg(args, 'capq', 0.99) } : {}) });
          m.t = { ms: performance.now() - t, spp: a.totalWithPilot / px, p99: ptStopMeasure(a.outputs, { pixelRelSe: q }).pixelRelSe, mean: ptStopMeasure(a.outputs, { pixelRelSe: q }).meanRelSe };
          acc.tilePix += a.tiles.pixelSamples / px + opts.pilotSamples; acc.pilotMs += a.phases.pilotMs; acc.renderMs += a.phases.renderMs; acc.readMs += a.phases.readMs;
        } else {
          await ak.restartFresh(hs(100 + k));
          const u = await ak.renderUntil({ pixelRelSe: { below: 0 }, firstBatch: uni, maxSamples: uni });
          m.u = { ms: performance.now() - t, spp: uni, p99: ptStopMeasure(u.outputs, { pixelRelSe: q }).pixelRelSe, mean: 0 };
        }
      }
      const needA = uni * (m.u!.p99 / m.a!.p99) ** 2, needT = uni * (m.u!.p99 / m.t!.p99) ** 2;
      acc.alloc += m.a!.spp; acc.tiled += m.t!.spp; acc.uniP99 += needT; acc.aMs += m.a!.ms; acc.tMs += m.t!.ms; acc.aP99 += m.a!.p99; acc.tP99 += m.t!.p99;
      acc.uMs += m.u!.ms * needT / uni; acc.uMsA += m.u!.ms * needA / uni; acc.uniP99A += needA;
      rows.push(`seed ${k} (${order.join('')}): alloc spp=${m.a!.spp.toFixed(1)} p99=${m.a!.p99.toFixed(4)} ${m.a!.ms.toFixed(0)}ms | tiled spp=${m.t!.spp.toFixed(1)} p99=${m.t!.p99.toFixed(4)} ${m.t!.ms.toFixed(0)}ms | uniform@${uni} p99=${m.u!.p99.toFixed(4)} ${m.u!.ms.toFixed(0)}ms -> equal-p99 spp: alloc ${needA.toFixed(1)} tiled ${needT.toFixed(1)}`);
    }
    const n = seeds;
    Object.assign(metrics, { tiles_alloc_spp: acc.alloc / n, tiles_tiled_spp: acc.tiled / n, tiles_tiled_pixel_spp_no_pilot: acc.tilePix / n, tiles_uniform_spp_equal_p99: acc.uniP99 / n, tiles_alloc_wall_ms: acc.aMs / n, tiles_tiled_wall_ms: acc.tMs / n, tiles_uniform_spp_equal_p99_alloc: acc.uniP99A / n, tiles_uniform_wall_ms_equal_p99_tiled: acc.uMs / n, tiles_uniform_wall_ms_equal_p99_alloc: acc.uMsA / n, tiles_tiled_over_alloc_wall: acc.tMs / acc.aMs, tiles_tiled_over_uniform_wall: acc.tMs / acc.uMs, tiles_alloc_over_uniform_wall: acc.aMs / acc.uMsA, tiles_tiled_pilot_ms: acc.pilotMs / n, tiles_tiled_render_ms: acc.renderMs / n, tiles_tiled_read_ms: acc.readMs / n, tiles_alloc_p99: acc.aP99 / n, tiles_tiled_p99: acc.tP99 / n });
    (globalThis as Record<string, unknown>).__biasTable = rows;
    console.log(rows.join('\n'));
  }
  if (args.tilecheck === '1') {
    // V810 per-pixel check: a uniform render through the tile list (every tile `n` samples, same seed) must equal the plain adaptive kernel's uniform render per pixel (same sample indices, same pixels).
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const ak = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true } } as never });
    const tk = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true, tiles: true, ...(splitArg ? { tileSplit: splitArg } : {}) } } as never });
    const n = numberArg(args, 'n', 32), px = o.width * o.height;
    await ak.restartFresh(77);
    const ur = await ak.renderUntil({ pixelRelSe: { below: 0 }, firstBatch: n, maxSamples: n });
    await tk.restartFresh(77);
    tk.writeTileBudgets(new Float32Array(Math.ceil(o.width / 8) * Math.ceil(o.height / 8)).fill(n));
    await tk.runTiles(n, numberArg(args, 'step', 16));
    const tr = await tk.readVolumeOutputs();
    let maxRel = 0, differing = 0, countBad = 0;
    for (let i = 0; i < px * 3; i++) { const a = ur.outputs.radiance[i] as number, b = tr.radiance[i] as number; const d = Math.abs(a - b) / Math.max(1e-6, Math.abs(a)); if (d > 0) differing++; if (d > maxRel) maxRel = d; }
    for (let i = 0; i < px; i++) if (tr.sampleCount[i] !== n) countBad++;
    Object.assign(metrics, { tilecheck_max_rel: maxRel, tilecheck_values_differing: differing, tilecheck_values: px * 3, tilecheck_bad_counts: countBad });
    console.log(`tilecheck n=${n}: max rel diff ${maxRel}, ${differing}/${px * 3} values differ, ${countBad} pixels with a wrong sample count`);
  }
  if (args.splitcheck === '1') {
    // V875 per-pixel check: for every K up to `splitmax`, a uniform render of n samples through the split kernel (n / K passes, K slices or lanes per tile) against the plain adaptive kernel's n samples (same seed, same
    // sample indices per pixel). Only the f32 summation order may differ; K = 1 must equal the plain tile kernel bit for bit.
    if (!splitArg) throw new Error('splitcheck=1 needs split=slices|lanes');
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const ak = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true } } as never });
    const tk = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true, tiles: true, tileSplit: splitArg } } as never });
    const n = numberArg(args, 'n', 32), step = numberArg(args, 'step', 4), px = o.width * o.height, tn = Math.ceil(o.width / 8) * Math.ceil(o.height / 8);
    await ak.restartFresh(77);
    const ur = await ak.renderUntil({ pixelRelSe: { below: 0 }, firstBatch: n, maxSamples: n });
    for (let K = 1; K <= splitArg.max; K *= 2) {
      await tk.restartFresh(77);
      tk.writeTileBudgets(new Float32Array(tn).fill(n / K), new Float32Array(tn).fill(K));
      await tk.runTiles(n / K, Math.min(step, n / K));
      const tr = await tk.readVolumeOutputs();
      let maxRel = 0, differing = 0, countBad = 0, maxRelStd = 0, maxRelO = 0;
      for (let i = 0; i < px * 3; i++) {
        const a = ur.outputs.radiance[i] as number, b = tr.radiance[i] as number; const d = Math.abs(a - b) / Math.max(1e-6, Math.abs(a)); if (d > 0) differing++; if (d > maxRel) maxRel = d;
        const sa = ur.outputs.stdError[i] as number, sb = tr.stdError[i] as number; maxRelStd = Math.max(maxRelStd, Math.abs(sa - sb) / Math.max(1e-3, Math.abs(a))); // stderr relative to the pixel's mean (a zero-variance pixel's m2 - mean^2 is f32 cancellation noise in either order)
        const oa = ur.outputs.order01[i] as number, ob = tr.order01[i] as number; maxRelO = Math.max(maxRelO, Math.abs(oa - ob) / Math.max(1e-6, Math.abs(oa)));
      }
      for (let i = 0; i < px; i++) if (tr.sampleCount[i] !== n) countBad++;
      let tMax = 0; for (let i = 0; i < px; i++) tMax = Math.max(tMax, Math.abs((ur.outputs.transmittance[i] as number) - (tr.transmittance[i] as number)), Math.abs((ur.outputs.scatterFraction[i] as number) - (tr.scatterFraction[i] as number)));
      Object.assign(metrics, { [`splitcheck_k${K}_max_rel`]: maxRel, [`splitcheck_k${K}_values_differing`]: differing, [`splitcheck_k${K}_bad_counts`]: countBad, [`splitcheck_k${K}_max_rel_stderr`]: maxRelStd, [`splitcheck_k${K}_max_rel_order01`]: maxRelO, [`splitcheck_k${K}_max_abs_transmittance_scatter`]: tMax });
      console.log(`splitcheck ${splitArg.mode} K=${K} n=${n}: max rel diff ${maxRel} (${differing}/${px * 3} values), stderr ${maxRelStd}, order01 ${maxRelO}, T/scatter abs ${tMax}, wrong counts ${countBad}`);
    }
    Object.assign(metrics, { splitcheck_values: px * 3 });
  }
  if (args.splitlat === '1') {
    // V875 pass latency: ONE hot tile (the film's centre) with a budget of n samples per pixel, run as n passes (K = 1) or n / K passes of K slices / lanes. Wall time of the whole run (no readback), best of `reps`;
    // `all` = every tile hot (the film saturated: splitting should gain nothing there). Also the corner tile (cold). The same samples are traced in every K.
    if (!splitArg) throw new Error('splitlat=1 needs split=slices|lanes');
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const tk = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true, tiles: true, tileSplit: splitArg } } as never });
    const tx = Math.ceil(o.width / 8), ty = Math.ceil(o.height / 8), n = numberArg(args, 'n', 64), reps = numberArg(args, 'reps', 5), step = numberArg(args, 'step', 4);
    const centre = Math.floor(ty / 2) * tx + Math.floor(tx / 2);
    const res: Record<string, number[]> = {};
    for (let r = 0; r < reps; r++) for (const which of ['centre', 'all'] as const) for (let K = 1; K <= splitArg.max; K *= 2) {
      await tk.restartFresh(9 + r);
      tk.writeTileBudgets(Float32Array.from({ length: tx * ty }, (_, i) => (which === 'all' || i === centre ? n / K : 0)), Float32Array.from({ length: tx * ty }, () => K));
      const t = performance.now();
      await tk.runTiles(n / K, Math.min(step, n / K));
      await tk.readVolumeOutputs();
      (res[`${which}_k${K}`] ??= []).push(performance.now() - t);
    }
    for (const [name, v] of Object.entries(res)) { v.sort((a, b) => a - b); metrics[`splitlat_${name}_ms_min`] = v[0]!; metrics[`splitlat_${name}_ms_med`] = v[Math.floor(v.length / 2)]!; }
    console.log(`splitlat ${splitArg.mode} n=${n} (ms for n samples per pixel of the hot tile(s), incl. one readback): ` + Object.entries(res).map(([k, v]) => `${k}: min ${v[0]!.toFixed(1)} med ${v[Math.floor(v.length / 2)]!.toFixed(1)}`).join(' | '));
  }
  if (args.tilelat === '1') {
    // V810 why tile retirement does not buy wall time on a small film: ms per pass with all tiles live, with only the film's centre tile live (a hot one on the sphere / cloud) and only a corner tile live (cold).
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const tk = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true, tiles: true, ...(splitArg ? { tileSplit: splitArg } : {}) } } as never });
    const tx = Math.ceil(o.width / 8), ty = Math.ceil(o.height / 8), n = numberArg(args, 'n', 64), reps = numberArg(args, 'reps', 5);
    const cases: Record<string, (i: number) => number> = { all: () => n, centre: (i) => (i === Math.floor(ty / 2) * tx + Math.floor(tx / 2) ? n : 0), corner: (i) => (i === 0 ? n : 0), half: (i) => (i % 2 === 0 ? n : 0) };
    const res: Record<string, number[]> = {};
    for (let r = 0; r < reps; r++) for (const [name, f] of Object.entries(cases)) {
      await tk.restartFresh(9 + r);
      tk.writeTileBudgets(Float32Array.from({ length: tx * ty }, (_, i) => f(i)));
      const t = performance.now();
      await tk.runTiles(n, 16);
      (res[name] ??= []).push((performance.now() - t) / n);
    }
    for (const [name, v] of Object.entries(res)) { v.sort((a, b) => a - b); metrics[`tilelat_${name}_ms_per_pass_min`] = v[0]!; metrics[`tilelat_${name}_ms_per_pass_med`] = v[Math.floor(v.length / 2)]!; }
    console.log(Object.entries(res).map(([k, v]) => `${k}: min ${v[0]!.toFixed(2)} med ${v[Math.floor(v.length / 2)]!.toFixed(2)} ms/pass`).join(' | '));
  }
  if (args.tilebias === '1') {
    // V810 mean test: the tile-retired render's image mean against uniform (control pair: two uniform seed blocks). HASHED seeds. z = (mean difference) / sqrt(sd1^2/N + sd2^2/N).
    if (pixel <= 0) throw new Error('tilebias=1 needs pixel=<target>');
    const base = (adapter as unknown as { lastKernelOptions: { integrator: { volumes: object } } }).lastKernelOptions.integrator.volumes;
    const tk = await adapter.createKernel({ integrator: { volumes: { ...base, adaptive: true, tiles: true, ...(splitArg ? { tileSplit: splitArg } : {}) } } as never });
    const px = o.width * o.height, seeds = numberArg(args, 'seeds', 24), uni = numberArg(args, 'uni', 256), q = { below: pixel, quantile: numberArg(args, 'pixelq', 0.99) };
    const hs = (v: number) => { let x = v >>> 0; x = Math.imul(x ^ (x >>> 16), 0x7feb352d); x = Math.imul(x ^ (x >>> 15), 0x846ca68b); return (x ^ (x >>> 16)) >>> 0; };
    const imageMean = (x: { radiance: Float32Array }) => { let t = 0; for (let i = 0; i < px; i++) t += lum(x, i); return t / px; };
    const opts = { pixelRelSe: q, pilotSamples: numberArg(args, 'pilot', 64), minSamples: numberArg(args, 'amin', 16), maxSamples: numberArg(args, 'max', 4096), firstBatch: numberArg(args, 'agrid', 16), tileQuantile: numberArg(args, 'tileq', 1), ...splitRun, ...(args.capq ? { capQuantile: numberArg(args, 'capq', 0.99) } : {}) };
    const sets: Record<string, number[]> = { uniform: [], control: [], tiled: [] };
    let tiledSpp = 0;
    for (let k = 0; k < seeds; k++) {
      for (const [name, off] of [['uniform', 0], ['control', 100000], ['tiled', 200000]] as const) {
        if (name === 'tiled') {
          const a = await tk.renderAllocatedTiled({ ...opts, seed: hs(off + k) });
          sets.tiled!.push(imageMean(a.outputs)); tiledSpp += a.totalWithPilot / px;
        } else {
          await tk.restartFresh(hs(off + k));
          // a uniform render on the tile kernel: every tile gets `uni` samples (the same machinery, equal budgets)
          tk.writeTileBudgets(new Float32Array(Math.ceil(o.width / 8) * Math.ceil(o.height / 8)).fill(uni));
          await tk.runTiles(uni, 16);
          sets[name]!.push(imageMean(await tk.readVolumeOutputs()));
        }
      }
    }
    const stat = (v: number[]) => { const mu = v.reduce((a, b) => a + b, 0) / v.length; return { mu, sd: Math.sqrt(v.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(1, v.length - 1)) }; };
    const U = stat(sets.uniform!), C = stat(sets.control!), T = stat(sets.tiled!);
    const z = (a: { mu: number; sd: number }, b: { mu: number; sd: number }) => (a.mu - b.mu) / Math.sqrt((a.sd ** 2 + b.sd ** 2) / seeds);
    Object.assign(metrics, { tilebias_uniform_mean: U.mu, tilebias_control_mean: C.mu, tilebias_tiled_mean: T.mu, tilebias_rel_tiled_vs_uniform: (T.mu - U.mu) / U.mu, tilebias_rel_control_vs_uniform: (C.mu - U.mu) / U.mu, tilebias_z_tiled: z(T, U), tilebias_z_control: z(C, U), tilebias_seeds: seeds, tilebias_tiled_spp: tiledSpp / seeds, tilebias_sd_rel_uniform: U.sd / U.mu, tilebias_sd_rel_tiled: T.sd / T.mu });
    const line = `tilebias seeds=${seeds}: uniform ${U.mu.toExponential(5)} (sd ${(U.sd / U.mu * 100).toFixed(3)}%) control ${(100 * (C.mu - U.mu) / U.mu).toFixed(3)}% z=${z(C, U).toFixed(2)} | tiled ${(100 * (T.mu - U.mu) / U.mu).toFixed(3)}% z=${z(T, U).toFixed(2)} (sd ${(T.sd / T.mu * 100).toFixed(3)}%, spp ${(tiledSpp / seeds).toFixed(1)})`;
    (globalThis as Record<string, unknown>).__biasTable = [line];
    console.log(line);
  }
  const scale = r.history.map((h) => h.meanRelSe * Math.sqrt(h.samples));
  reportResult({
    scene: name, renderer: 'ours', config: { se, pixel, max: numberArg(args, 'max', 16384), first: numberArg(args, 'first', 64), width: o.width, height: o.height },
    valid: deviceErrors.length === 0, metrics,
    notes: { history: r.history.map((h) => `${h.samples}: se=${h.meanRelSe.toExponential(3)} px=${h.pixelRelSe.toExponential(2)} batch=${h.batchMs.toFixed(0)}ms`).join(' | '), se_times_sqrt_n: scale.map((x) => x.toExponential(3)).join(' '), reason: r.reason, ...((globalThis as Record<string, unknown>).__biasTable ? { bias_table: ((globalThis as Record<string, unknown>).__biasTable as string[]).join(' || ') } : {}) },
  }, { adapter: adapterSummary, deviceErrors });
  adapter.dispose();
} catch (e) {
  reportError(e);
}
