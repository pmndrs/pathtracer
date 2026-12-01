/**
 * policy-ab (P2.16): renders the firefly / non-finite policy variants and our own converged reference-mode image of one scene in ONE page (one hold of the GPU lock),
 * uploads every image as PFM, and records the policy counters. The numbers (relMSE, relBias, firefly %, mean / max FLIP) come from `bench/adapters/policy-ab.ts --run <dir>`.
 *
 * Reference = the default integrator (nonFinite keep, no clamp) at `refSpp` with its own hashed seed; every variant uses ONE other seed, so a variant that changes nothing
 * on a pixel has the identical noise there (a paired comparison) and `none` is the noise floor of the unclamped integrator at that spp.
 *
 * Args: scene=cornell  film=128 (0 = the scene's own)  refSpp=4096  spp=256 (final)  snapshots=16,64  variants=none,zero,ind10,all10,ind3,all3
 *       variant names: none | zero | ind<C> | all<C> | zind<C> (zero + ind) | zall<C>; C = the luminance limit; scheduler=megakernel|wavefront
 */
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter, uploadImage } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter, type PtAdapterSettings } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
const metrics: Record<string, number> = {};

/** `none`, `zero`, `ind10`, `all3`, `zind10` (zero + indirect), `zall10`. */
function variantSettings(name: string): PtAdapterSettings {
  if (name === 'none') return {};
  if (name === 'zero') return { nonFinite: 'zero' };
  const m = /^(z?)(ind|all)([0-9.]+)$/.exec(name);
  if (!m) throw new Error(`unknown variant "${name}" (none | zero | ind<C> | all<C> | zind<C> | zall<C>)`);
  return { ...(m[1] ? { nonFinite: 'zero' as const } : {}), sampleClamp: m[2] === 'ind' ? ('indirect' as const) : ('all' as const), sampleClampMax: Number(m[3]) };
}

try {
  const args = getArgs();
  const sceneName = args.scene ?? 'cornell';
  const film = numberArg(args, 'film', 128);
  const refSpp = numberArg(args, 'refSpp', 4096);
  const spp = numberArg(args, 'spp', 256);
  const snapshots = (args.snapshots ?? '16,64').split(',').map(Number).filter((s) => s > 0 && s < spp);
  const variants = (args.variants ?? 'none,zero,ind10,all10,ind3,all3').split(',');
  const scheduler = (args.scheduler ?? 'megakernel') as 'megakernel' | 'wavefront';
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);
  const base = getScene(sceneName);
  const scene = film > 0 && base.meshes.every((m) => m.geometry.type !== 'file') ? { ...base, film: { ...base.film, width: film, height: Math.max(1, Math.round((film * base.film.height) / base.film.width)) } } : base;
  metrics.film_width = scene.film.width;
  metrics.film_height = scene.film.height;
  const t0 = performance.now();
  {
    const adapter = new PtMegakernelAdapter({ scheduler, seed: 0x2545f491 });
    await adapter.load(scene);
    const r = await adapter.render({ spp: refSpp });
    await uploadImage(`${sceneName}__ref`, r.image);
    metrics.ref_wall_ms = performance.now() - t0;
    adapter.dispose();
  }
  for (const v of variants) {
    const adapter = new PtMegakernelAdapter({ scheduler, seed: 0x6a09e667, counters: true, ...variantSettings(v) });
    await adapter.load(scene);
    const t1 = performance.now();
    const r = await adapter.render({ spp, snapshotsAtSpp: snapshots });
    metrics[`${v}_wall_ms_not_a_timing`] = performance.now() - t1;
    for (const s of r.snapshots ?? []) await uploadImage(`${sceneName}__${v}__${s.spp}`, s.image);
    await uploadImage(`${sceneName}__${v}__${spp}`, r.image);
    const c = adapter.lastCounters?.summary;
    metrics[`${v}_nonfinite_per_path`] = c?.nonFinite ?? 0;
    metrics[`${v}_clamped_per_path`] = c?.clamped ?? 0;
    adapter.dispose();
  }
  reportResult(
    { scene: sceneName, renderer: 'ours', config: { refSpp, spp, snapshots: snapshots.join(','), variants: variants.join(','), scheduler, film }, valid: true, metrics, notes: { reference: `${sceneName}__ref`, wallTimesAreNotResults: 'counters on, shared machine' } } as never,
    { adapter: adapterSummary, deviceErrors: [] },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
