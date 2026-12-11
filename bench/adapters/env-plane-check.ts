/**
 * P2.8a leftovers: per-channel mean of an `env-plane` / `env-plane-grey` render against the analytic value.
 *
 *   node bench/adapters/env-plane-check.ts --scene env-plane|env-plane-skygrey|env-plane-grey [--pfm label=path ...] [--report <matrix report name>]
 *
 * The plane is a large diffuse quad (reflectance rho) under a map with nothing else in the scene, so every pixel of a correct render equals
 * rho / pi * the cosine integral of the map over the upper hemisphere: the grey map gives rho * value exactly (0.4), the sky map a CPU quadrature of the
 * schema's bilinear equirect lookup (`sampleEquirect`, the convention every exporter and our kernel implement). Prints each image's channel means,
 * the relative offset to the analytic value and the pixel standard error (a noise bound for the mean), so a renderer's offset can be attributed:
 * the same offset on the grey map is the renderer itself (octahedral resample, lookup, sampling); an offset only on the sky map is its colour handling
 * (pbrt's spectral round trip of a saturated sun / sky). Images: `--report` takes the pt-megakernel cell of a `matrix.ts` report (final PFM); `--pfm` any
 * PFM (the references live in bench/references/<scene>/).
 */
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { sampleEquirect } from '../exporters/envmap.ts';
import { readPFM } from '../metrics/pfm.ts';
import type { Image } from '../src/adapter.ts';
import { ENV_FILE } from '../scenes/tier0/env-sky.ts';
import { ENV_GREY_VALUE, ENV_SKY_GREY_FILE } from '../scenes/ab/env-checks.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const RHO = 0.5;

/** rho / pi * integral over the upper hemisphere of L(d) d.y, polar quadrature (midpoint rule in cos theta and phi). */
export function planeRadiance(map: Image, rotationYDeg: number, n = 2048): [number, number, number] {
  const sum = [0, 0, 0];
  const nPhi = 2 * n;
  for (let i = 0; i < n; i++) {
    // equal steps in theta (the sun is a small feature near the sky: a fine theta grid), weight sin theta cos theta
    const theta = ((i + 0.5) / n) * (Math.PI / 2);
    const w = Math.sin(theta) * Math.cos(theta) * (Math.PI / 2 / n) * ((2 * Math.PI) / nPhi);
    for (let j = 0; j < nPhi; j++) {
      const phi = ((j + 0.5) / nPhi) * 2 * Math.PI;
      const d: [number, number, number] = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
      const v = sampleEquirect(map, d, rotationYDeg, 1);
      sum[0]! += v[0] * w;
      sum[1]! += v[1] * w;
      sum[2]! += v[2] * w;
    }
  }
  return [(RHO / Math.PI) * sum[0]!, (RHO / Math.PI) * sum[1]!, (RHO / Math.PI) * sum[2]!];
}

function stats(image: Image): { mean: number[]; se: number[]; nonFinite: number } {
  const n = image.width * image.height;
  const mean = [0, 0, 0];
  const sq = [0, 0, 0];
  let nonFinite = 0;
  let used = 0;
  for (let i = 0; i < n; i++) {
    const px = [0, 1, 2].map((c) => image.data[i * image.channels + c]!);
    if (px.some((v) => !Number.isFinite(v))) {
      nonFinite++;
      continue;
    }
    used++;
    for (let c = 0; c < 3; c++) {
      mean[c]! += px[c]!;
      sq[c]! += px[c]! * px[c]!;
    }
  }
  const m = mean.map((v) => v / used);
  const se = m.map((mu, c) => Math.sqrt(Math.max(0, sq[c]! / used - mu * mu) / used));
  return { mean: m, se, nonFinite };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const { values, positionals } = parseArgs({ options: { scene: { type: 'string', default: 'env-plane' }, pfm: { type: 'string', multiple: true, default: [] }, report: { type: 'string' }, quad: { type: 'string', default: '2048' } }, allowPositionals: true });
  void positionals;
  const grey = values.scene === 'env-plane-grey';
  const expected: [number, number, number] = grey
    ? [RHO * ENV_GREY_VALUE, RHO * ENV_GREY_VALUE, RHO * ENV_GREY_VALUE]
    : planeRadiance(readPFM(readFileSync(join(REPO, 'bench/assets', values.scene === 'env-plane-skygrey' ? ENV_SKY_GREY_FILE : ENV_FILE))), 0, Number(values.quad));
  console.log(`${values.scene}: analytic rgb = ${expected.map((v) => v.toFixed(6)).join(' ')}`);
  const images: [string, Image][] = [];
  if (values.report) {
    const runs = JSON.parse(readFileSync(join(REPO, 'bench/results/reports', values.report, 'runs.json'), 'utf8')) as { scene: string; renderer: string; runDir: string }[];
    const e = runs.find((r) => r.scene === values.scene);
    if (!e) throw new Error(`report ${values.report} has no cell for ${values.scene}`);
    images.push([`ours (${values.report})`, readPFM(readFileSync(join(REPO, e.runDir, '1-run', `${e.renderer}__${e.scene}.pfm`)))]);
  }
  for (const entry of values.pfm!) {
    const eq = entry.indexOf('=');
    images.push([entry.slice(0, eq), readPFM(readFileSync(resolve(entry.slice(eq + 1))))]);
  }
  console.log('| image | R | G | B | rel. offset R / G / B (%) | se of the mean (%) | non-finite |');
  console.log('|---|---|---|---|---|---|---|');
  for (const [label, image] of images) {
    const s = stats(image);
    const off = s.mean.map((m, c) => (100 * (m / expected[c]! - 1)).toFixed(3)).join(' / ');
    const se = s.se.map((e, c) => ((100 * e) / expected[c]!).toFixed(3)).join(' / ');
    console.log(`| ${label} | ${s.mean.map((m) => m.toFixed(5)).join(' | ')} | ${off} | ${se} | ${s.nonFinite} |`);
  }
}
