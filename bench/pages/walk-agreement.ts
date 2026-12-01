/**
 * walk-agreement (P0.33, DIVERGES V552): traversal agreement at high spp by REGION MEANS, no references needed.
 *
 * The same scene is rendered by our megakernel with different BVH walks (`variants`: bvh node formats, `quantized` = the default
 * binary walk, `f32`, the wide `bvh4`, `cwbvh8`), K independent hashed seeds each. Every image is reduced to the mean luminance of an
 * N x N grid of regions; the first variant is the baseline A and every other variant B is compared to it region by region with
 * standard errors from the spread over seeds (`bench/metrics/region-means.ts`). Different tie order or fused arithmetic changes a
 * few edge samples (noise-sized), a watertight slip or a culled boundary hit shifts a REGION's mean: that is what this finds, and it
 * finds it at spp where a per-pixel or whole-image check cannot.
 *
 *   node bench/runner/run.ts --page walk-agreement --args scenes=cornell,quad-light spp=256 seeds=6 grid=8 variants=quantized,f32,bvh4,cwbvh8,quantized#2
 *
 * `name#2` repeats a variant with its own seeds: a CONTROL (the same walk against itself must pass with mean z^2 about its expectation).
 * The CPU oracle side of the traversal check stays at ray level (`--page trace-core`: exact CPU walk vs GPU walk, with tie / grazing
 * classification); there is no CPU path integrator to give a CPU image, so region means compare GPU walks with each other.
 * Metrics per scene and variant B: `<scene>__<B>_vs_<A>_{ok, max_abs_z, chi2, chi2_expected, z_limit, failing, rel, rel_se, global_z, worst_gx, worst_gy, worst_rel}`.
 * A failing pair makes the run invalid (`problems`), so the runner reports it as a failure.
 */
import type { PtMegakernel } from '@pmndrs/pathtracer';
import type { NodeFormat } from '@pmndrs/bvh';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { compareRegionMeans, describeComparison, regionMeans } from '../metrics/region-means.ts';

let adapterSummary: AdapterSummary | null = null;
const metrics: Record<string, number> = {};
const notes: Record<string, string> = {};
const problems: string[] = [];

/** lowbias32 (`rtHash32`): consecutive seeds share per-pixel streams on permuted rows (X-seed), so hash them. */
const hashSeed = (v: number): number => {
  let x = v >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
};

async function render(device: GPUDevice, kernel: PtMegakernel, spp: number, seed: number): Promise<Float32Array> {
  kernel.setSeed(seed);
  const reset = device.createCommandEncoder();
  kernel.reset(reset);
  device.queue.submit([reset.finish()]);
  for (let done = 0; done < spp; done += 8) {
    const e = device.createCommandEncoder();
    kernel.encode(e, Math.min(8, spp - done));
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
  }
  return (await kernel.readImage()).data;
}

try {
  const args = getArgs();
  const gpu = await navigator.gpu?.requestAdapter();
  if (!gpu) throw new Error('no WebGPU adapter');
  adapterSummary = summarizeAdapter(gpu);
  const spp = numberArg(args, 'spp', 256);
  const seeds = numberArg(args, 'seeds', 6);
  const grid = numberArg(args, 'grid', 8);
  if (seeds < 2) throw new Error('seeds must be at least 2: the standard error comes from the spread over seeds');
  const scenes = (args.scenes ?? 'cornell,quad-light').split(',').filter(Boolean);
  const variants = (args.variants ?? 'quantized,f32,bvh4,cwbvh8,quantized#2').split(',').filter(Boolean);
  if (variants.length < 2) throw new Error('need at least 2 variants (the first is the baseline)');

  for (const sceneName of scenes) {
    const scene = getScene(sceneName);
    const { width, height } = scene.film;
    const sets = new Map<string, { means: Float64Array[]; nonFinite: number }>();
    for (const [vi, variant] of variants.entries()) {
      const format = variant.split('#')[0] as NodeFormat;
      const adapter = new PtMegakernelAdapter({ bvh: { nodeFormat: format } });
      const set = { means: [] as Float64Array[], nonFinite: 0 };
      try {
        await adapter.load(scene);
        const device = adapter.gpuContext!.device;
        for (let s = 0; s < seeds; s++) {
          const data = await render(device, adapter.renderer as PtMegakernel, spp, hashSeed(0x5eed + 1000 * vi + s));
          const r = regionMeans({ width, height, channels: 4, data }, grid, grid);
          set.means.push(r.means);
          set.nonFinite += r.nonFinite;
        }
        sets.set(variant, set);
      } catch (error) {
        // A format the build cannot make (an experimental wide walk) is reported, not fatal for the others.
        notes[`${sceneName}__${variant}_unavailable`] = error instanceof Error ? error.message.slice(0, 300) : String(error);
        metrics[`${sceneName}__${variant}_available`] = 0;
      } finally {
        adapter.dispose();
      }
    }
    const baseName = variants[0]!;
    const base = sets.get(baseName);
    if (!base) {
      problems.push(`${sceneName}: baseline variant ${baseName} did not render`);
      continue;
    }
    for (const variant of variants.slice(1)) {
      const set = sets.get(variant);
      if (!set) continue;
      const c = compareRegionMeans(base.means, set.means, grid, grid, base.nonFinite + set.nonFinite);
      const key = `${sceneName}__${variant}_vs_${baseName}`;
      metrics[`${key}_ok`] = c.ok ? 1 : 0;
      metrics[`${key}_max_abs_z`] = c.maxAbsZ;
      metrics[`${key}_chi2`] = c.chi2PerDof;
      metrics[`${key}_chi2_expected`] = c.expectedChi2PerDof;
      metrics[`${key}_z_limit`] = c.zLimit;
      metrics[`${key}_failing`] = c.failing;
      metrics[`${key}_rel`] = c.global.rel;
      metrics[`${key}_rel_se`] = c.global.relSe;
      metrics[`${key}_global_z`] = c.global.z;
      if (c.worst) {
        metrics[`${key}_worst_gx`] = c.worst.gx;
        metrics[`${key}_worst_gy`] = c.worst.gy;
        metrics[`${key}_worst_rel`] = c.worst.rel;
      }
      notes[key] = describeComparison(c, baseName, variant);
      if (c.nonFinite > 0) problems.push(`${key}: ${c.nonFinite} non-finite pixels`);
      if (!c.ok) problems.push(`${key}: ${describeComparison(c, baseName, variant)}`);
    }
  }
  reportResult({
    scene: 'walk-agreement',
    renderer: 'ours',
    config: { spp, seeds, grid, scenes: scenes.join(','), variants: variants.join(',') },
    valid: problems.length === 0,
    metrics,
    notes: { ...notes, problems: problems.join(' | ') },
  });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
