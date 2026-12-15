/**
 * S12 (V840-V842): Blender Cycles as the independent reference for the three lobes pbrt and Mitsuba cannot express (EON diffuse roughness, coat tint, F82 tint). `bench/references/blender-s12.py`
 * renders a unit sphere under a uniform white world (one scattering vertex, 512 spp, Standard view transform): the pixel is the directional albedo at the view angle. This script bins that image by
 * mu_o and compares it with the TypeScript twin of our lobes (which `--page lobe-oracle` ties to the GPU kernels) by the same integral.
 *
 *   node bench/s12-blender-compare.ts <dir with the PFMs> [<report of our renders, defaults> <report of our renders, lobes off>]
 *
 * With the two reports (`matrix.ts --name <r>` runs of the `s12-*` scenes; the first with the library defaults, D43, the second with `pt_f82=0,pt_coat_color=0,pt_diffuse_roughness=0`) it also bins OUR
 * rendered images the same way and prints their mean |cycles - ours| next to the twin's (D43 evidence: the default render against the independent reference, before and after the flip).
 */
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createMaterial, openPbrToRtMaterial } from '@pmndrs/raytracer';
import { PT_BSDF_LAYERED, ptBsdfEval, ptBsdfFromOpenPbr, ptLayeredEval, ptLayeredExtras, ptLayeredFromBsdf, ptMaterialFeatures, type PtBsdfEval, type PtMaterialOptions, type PtVec3 } from '@pmndrs/pathtracer';
import { readPFM } from './metrics/pfm.ts';
import type { OpenPbrParams } from './scenes/schema.ts';

const dir = process.argv[2] ?? '.';
const [onReport, offReport] = process.argv.slice(3);
const REPO = resolve(import.meta.dirname, '..');
/** Our render of `scene` from a `matrix.ts` report (96x96 PFM). */
function oursImage(report: string, scene: string) {
  const runs = JSON.parse(readFileSync(join(REPO, 'bench/results/reports', report, 'runs.json'), 'utf8')) as { scene: string; runDir: string }[];
  const r = runs.find((x) => x.scene === scene);
  if (!r) throw new Error(`${report} has no ${scene}`);
  return readPFM(readFileSync(join(REPO, r.runDir, '1-run', `pt-megakernel__${scene}.pfm`)));
}
const SIZE = 96;
const BINS = 24;

function pixelMu(px: number, py: number): number {
  const t = Math.tan((15 * Math.PI) / 180);
  const x = ((px + 0.5) / SIZE) * 2 - 1;
  const y = 1 - ((py + 0.5) / SIZE) * 2;
  let dx = x * t, dy = y * t, dz = -1;
  const l = Math.hypot(dx, dy, dz);
  dx /= l; dy /= l; dz /= l;
  const b = 4 * dz;
  const disc = b * b - 15;
  if (disc < 0) return NaN;
  const s = -b - Math.sqrt(disc);
  return -(s * dx * dx + s * dy * dy + (4 + s * dz) * dz);
}

function albedo(evalF: (wi: PtVec3) => PtBsdfEval, nt = 300, np = 300): [number, number, number] {
  const out: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < nt; i++) {
    const th = ((i + 0.5) / nt) * (Math.PI / 2);
    const st = Math.sin(th), ct = Math.cos(th);
    for (let j = 0; j < np; j++) {
      const ph = ((j + 0.5) / np) * 2 * Math.PI;
      const e = evalF([st * Math.cos(ph), st * Math.sin(ph), ct]);
      for (let k = 0; k < 3; k++) out[k] += (e.f[k] as number) * ct * st;
    }
  }
  const k = ((Math.PI / 2) * 2 * Math.PI) / (nt * np);
  return [out[0] * k, out[1] * k, out[2] * k];
}

function bin(file: string, image?: ReturnType<typeof readPFM>): { mu: number[]; rgb: number[][]; n: number[] } {
  const img = image ?? readPFM(readFileSync(`${dir}/${file}.pfm`));
  const sum = Array.from({ length: BINS }, () => [0, 0, 0]);
  const muSum = new Array<number>(BINS).fill(0);
  const n = new Array<number>(BINS).fill(0);
  for (let py = 0; py < SIZE; py++) for (let px = 0; px < SIZE; px++) {
    const mu = pixelMu(px, py);
    if (!(mu > 0.05)) continue;
    if ([pixelMu(px - 0.5, py), pixelMu(px + 0.5, py), pixelMu(px, py - 0.5), pixelMu(px, py + 0.5)].some((c) => !(c > 0.03))) continue;
    const b = Math.min(BINS - 1, Math.floor(((mu - 0.05) / 0.95) * BINS));
    for (let k = 0; k < 3; k++) sum[b]![k]! += img.data[(py * SIZE + px) * 3 + k] as number;
    muSum[b]! += mu;
    n[b]!++;
  }
  return { mu: muSum.map((m, i) => m / Math.max(1, n[i]!)), rgb: sum.map((s, i) => s.map((v) => v / Math.max(1, n[i]!))), n };
}

/** Cycles layers a coat as the OpenPBR specification does (the base scaled by 1 - E_coat, no internal reflection); our library default is the pbrt-matched internal base (D24 / D32), so the coat cases compare with `albedoBase: 'openpbr'` and no correction. */
const OPENPBR_BASE = { layering: 'albedo' as const, albedoBase: 'openpbr' as const, albedoCorrection: 'none' as const };

function twin(params: OpenPbrParams, flags: { diffuseRoughness?: boolean; coatColor?: boolean; f82?: boolean }, lo: object = {}): (wo: PtVec3) => [number, number, number] {
  const m = createMaterial(openPbrToRtMaterial(params as never));
  const options: PtMaterialOptions = { features: ptMaterialFeatures([m], flags), layered: { layering: 'albedo', ...lo }, layerThickness: 1e-6 };
  const p = ptBsdfFromOpenPbr(m, options, 0);
  const lp = p.kind === PT_BSDF_LAYERED ? ptLayeredFromBsdf(p, undefined, undefined, ptLayeredExtras(m, options, p)) : null;
  return (wo) => albedo((wi) => (lp ? ptLayeredEval(lp, wo, wi, { layering: 'albedo', ...lo }) : ptBsdfEval(p, wo, wi)));
}

interface Case { name: string; blender: string; scene?: string; onReport?: string; offReport?: string; params: OpenPbrParams; flags: { diffuseRoughness?: boolean; coatColor?: boolean; f82?: boolean }; layered?: object; gate: number }
const CASES: Case[] = [
  { name: 'lambert (sanity: Cycles exposure and camera)', blender: 'lambert-ref', params: { baseColor: [0.8, 0.5, 0.2], specularWeight: 0 }, flags: {}, gate: 0.004 },
  { name: 'eon sigma 1, base (0.8, 0.5, 0.2)', blender: 'eon-s1', params: { baseColor: [0.8, 0.5, 0.2], specularWeight: 0, baseDiffuseRoughness: 1 }, flags: { diffuseRoughness: true }, gate: 0.03 },
  { name: 'eon sigma 0.4, base 0.9', blender: 'eon-s0.4', params: { baseColor: [0.9, 0.9, 0.9], specularWeight: 0, baseDiffuseRoughness: 0.4 }, flags: { diffuseRoughness: true }, gate: 0.01 },
  { name: 'eon white furnace sigma 1', blender: 'eon-white', params: { baseColor: [1, 1, 1], specularWeight: 0, baseDiffuseRoughness: 1 }, flags: { diffuseRoughness: true }, gate: 0.01 },
  { name: 'coat tint (0.9, 0.3, 0.1) over grey 0.8', blender: 'coat-colour', params: { baseColor: [0.8, 0.8, 0.8], specularWeight: 0, coatWeight: 1, coatRoughness: 0.4, coatColor: [0.9, 0.3, 0.1] }, flags: { coatColor: true }, layered: OPENPBR_BASE, gate: 0.03 },
  { name: 'clear coat over grey 0.8 (no tint)', blender: 'coat-clear', params: { baseColor: [0.8, 0.8, 0.8], specularWeight: 0, coatWeight: 1, coatRoughness: 0.4 }, flags: { coatColor: true }, layered: OPENPBR_BASE, gate: 0.03 },
  { name: 'F82 copper, tint (0.95, 0.75, 0.7), roughness 0.55', blender: 'f82-copper', params: { baseColor: [0.95, 0.64, 0.54], baseMetalness: 1, specularRoughness: 0.55, specularColor: [0.95, 0.75, 0.7] }, flags: { f82: true }, gate: 0.02 },
  { name: 'F82 copper, tint 1 (Schlick), roughness 0.55', blender: 'f82-neutral', params: { baseColor: [0.95, 0.64, 0.54], baseMetalness: 1, specularRoughness: 0.55 }, flags: { f82: true }, gate: 0.02 },
];

/** The `s12-*` scene that renders each Cycles case, and the reports to read when the case needs other settings than the two given (coat: `pt_albedo_base=openpbr`; neutral F82: the option ON, off is the default). */
const SCENE_OF: Record<string, { scene: string; on?: string; off?: string }> = {
  'eon-s1': { scene: 's12-eon-sphere' },
  'eon-white': { scene: 's12-eon-furnace' },
  'coat-colour': { scene: 's12-coat-colour-sphere', on: 's12coaton', off: 's12coatoff' },
  'f82-copper': { scene: 's12-f82-copper-sphere' },
  'f82-neutral': { scene: 's12-f82-neutral-sphere', on: 's12neutralon' },
};
function binError(b: ReturnType<typeof bin>, img: ReturnType<typeof readPFM>): number {
  const o = bin('', img);
  let sum = 0, n = 0;
  for (let i = 0; i < BINS; i++) {
    if (b.n[i]! < 15 || b.mu[i]! < 0.2) continue;
    for (let k = 0; k < 3; k++) { sum += Math.abs(b.rgb[i]![k]! - o.rgb[i]![k]!); n++; }
  }
  return sum / n;
}

let failed = 0;
for (const c of CASES) {
  const b = bin(c.blender);
  const f = twin(c.params, c.flags, c.layered);
  const fOff = twin(c.params, {}, c.layered);
  let worst = 0, worstOff = 0, sum = 0, sumOff = 0, n = 0;
  const lines: string[] = [];
  for (let i = 0; i < BINS; i++) {
    if (b.n[i]! < 15 || b.mu[i]! < 0.2) continue;
    const mu = b.mu[i]!;
    const wo: PtVec3 = [Math.sqrt(1 - mu * mu), 0, mu];
    const want = f(wo);
    const off = fOff(wo);
    for (let k = 0; k < 3; k++) {
      const e = Math.abs(b.rgb[i]![k]! - want[k]!);
      const eo = Math.abs(b.rgb[i]![k]! - off[k]!);
      worst = Math.max(worst, e); worstOff = Math.max(worstOff, eo); sum += e; sumOff += eo; n++;
    }
    if (i % 4 === 0) lines.push(`    mu ${mu.toFixed(2)}  cycles ${b.rgb[i]!.map((v) => v.toFixed(4)).join(' ')}  ours ${want.map((v) => v.toFixed(4)).join(' ')}  option off ${off.map((v) => v.toFixed(4)).join(' ')}`);
  }
  const ok = sum / n <= c.gate;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${c.name}: mean |cycles - ours| ${(sum / n).toFixed(4)} (max ${worst.toFixed(4)}); option off: mean ${(sumOff / n).toFixed(4)} (max ${worstOff.toFixed(4)}); gate ${c.gate}`);
  for (const l of lines) console.log(l);
  const so = SCENE_OF[c.blender];
  if (so && onReport && offReport) {
    // our rendered image (GPU kernels, 1024 spp) against Cycles: the library default and the lobes forced off
    const withLobe = binError(b, oursImage(so.on ?? onReport, so.scene));
    const without = binError(b, oursImage(so.off ?? offReport, so.scene));
    console.log(`    rendered ${so.scene}: mean |cycles - ours| ${so.on ? 'option on' : 'default'} ${withLobe.toFixed(4)}; ${so.off || !so.on ? 'lobe off' : 'default (off)'} ${without.toFixed(4)}`);
  }
}
process.exit(failed ? 1 : 0);
