/**
 * P2.16 firefly / non-finite policy A/B: image metrics of the variants the `policy-ab` page rendered against our own converged reference-mode image.
 *
 *   node bench/runner/run.ts --page policy-ab --args scene=cornell film=128 refSpp=4096 spp=256 snapshots=16,64 variants=none,zero,ind10,all10,ind3,all3
 *   node bench/adapters/policy-ab.ts --run bench/results/incoming/<run-id> [--md] [--json out.json]
 *
 * Per variant and spp: relMSE, relBias, firefly % (test luminance > 10x the reference's), mean LDR-FLIP (ACES) and MAX FLIP, non-finite pixel count (excluded from the means,
 * counted), plus the counters of the page (dropped / clamped contributions per path). Read it as: `none` is the unclamped integrator's own noise floor at that spp; a clamp variant
 * wins on relMSE / firefly % / max FLIP and pays in relBias (it removes light). The reference is `<scene>__ref.pfm` of the same run (a different seed from every variant).
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { flipLdr } from '../metrics/flip.ts';
import { compareImages } from '../metrics/metrics.ts';
import { readPFM } from '../metrics/pfm.ts';

export interface PolicyRow { scene: string; variant: string; spp: number; relMse: number; relBias: number; fireflyPct: number; flipMean: number; flipMax: number; nonFinite: number; dropped: number; clamped: number }

function findFiles(dir: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const slot of readdirSync(dir, { withFileTypes: true })) {
    if (!slot.isDirectory()) continue;
    for (const f of readdirSync(join(dir, slot.name))) if (f.endsWith('.pfm')) out.set(f.slice(0, -4), join(dir, slot.name, f));
  }
  return out;
}

export function analyse(runDir: string): PolicyRow[] {
  const files = findFiles(runDir);
  const run = JSON.parse(readFileSync(join(runDir, 'run.json'), 'utf8')) as { runs: Array<{ result?: { metrics?: Record<string, number> } }> };
  const counters = run.runs[0]?.result?.metrics ?? {};
  const refs = [...files.keys()].filter((k) => k.endsWith('__ref'));
  if (refs.length !== 1) throw new Error(`expected one <scene>__ref.pfm in ${runDir}, found ${refs.length}`);
  const scene = refs[0]!.slice(0, -'__ref'.length);
  const ref = readPFM(readFileSync(files.get(refs[0]!)!));
  const rows: PolicyRow[] = [];
  for (const [name, path] of files) {
    const m = /^(.*)__(.*)__(\d+)$/.exec(name);
    if (!m || m[1] !== scene) continue;
    const img = readPFM(readFileSync(path));
    const pm = compareImages(img, ref);
    const fl = flipLdr(img, ref);
    let flipMax = 0;
    for (const v of fl.map) if (v > flipMax) flipMax = v;
    const variant = m[2]!;
    rows.push({ scene, variant, spp: Number(m[3]), relMse: pm.relMse, relBias: pm.relBias, fireflyPct: pm.fireflyPct, flipMean: fl.mean, flipMax, nonFinite: pm.nonFiniteTest, dropped: counters[`${variant}_nonfinite_per_path`] ?? 0, clamped: counters[`${variant}_clamped_per_path`] ?? 0 });
  }
  return rows.sort((a, b) => a.spp - b.spp || a.variant.localeCompare(b.variant));
}

export function table(rows: PolicyRow[], md = false): string {
  const head = ['scene', 'spp', 'variant', 'relMSE', 'relBias %', 'firefly %', 'FLIP mean', 'FLIP max', 'non-finite px', 'dropped/path', 'clamped/path'];
  const f = (v: number, d = 4) => (Number.isFinite(v) ? (v !== 0 && Math.abs(v) < 1e-3 ? v.toExponential(2) : v.toFixed(d)) : String(v));
  const body = rows.map((r) => [r.scene, String(r.spp), r.variant, f(r.relMse), f(100 * r.relBias, 3), f(r.fireflyPct, 3), f(r.flipMean), f(r.flipMax, 3), String(r.nonFinite), f(r.dropped, 5), f(r.clamped, 5)]);
  if (md) return [`| ${head.join(' | ')} |`, `| ${head.map(() => '---').join(' | ')} |`, ...body.map((r) => `| ${r.join(' | ')} |`)].join('\n');
  const w = head.map((h, i) => Math.max(h.length, ...body.map((r) => r[i]!.length)));
  const line = (r: string[]) => r.map((c, i) => (i < 3 ? c.padEnd(w[i]!) : c.padStart(w[i]!))).join('  ');
  return [line(head), line(w.map((n) => '-'.repeat(n))), ...body.map(line)].join('\n');
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(import.meta.filename)) {
  const { values } = parseArgs({ options: { run: { type: 'string' }, md: { type: 'boolean', default: false }, json: { type: 'string' } } });
  if (!values.run) throw new Error('usage: node bench/adapters/policy-ab.ts --run <bench/results/incoming/run-dir> [--md] [--json out.json]');
  const rows = analyse(resolve(values.run));
  console.log(table(rows, values.md));
  if (values.json) writeFileSync(values.json, JSON.stringify(rows, null, 1));
}
