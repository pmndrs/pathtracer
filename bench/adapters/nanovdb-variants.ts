/**
 * #70 (pmndrs/vdb#42): the per-variant counter table, from the output of `nanovdb-counters.ts` (CPU, no timing).
 *
 *   node bench/adapters/nanovdb-variants.ts [--in bench/results/nanovdb-counters/counters.json] [--out bench/results/nanovdb-counters/VARIANTS.md] [--step-cost 2]
 *
 * One row per (scene, ray set, variant). Variants (same rays, same seeds, so the rows are comparable):
 *  - `dense, global` / `dense, brick`: the r32float texture; `atlas, global`: the V3.2 brick atlas (no brick majorant exists for it: P5.v11b), same walk as dense global, 9 texels per lookup;
 *  - `nanovdb, global` / `nanovdb, brick` / `nanovdb, nodeMax`: the `@pmndrs/vdb` pool (`gridSource: 'nanovdb'`, cache `'lower'`, one accessor per segment: 24-26 words per lookup).
 * Counted per ray (means over the rays through the grid): the transmittance walk of a shadow ray (ratio tracking over the whole chord: majorant steps, density lookups = tentative collisions,
 * null collisions) and the free flight of a camera / bounce ray (delta tracking to the first real collision or the exit), the real collisions per ray (= the mean optical depth: the expected
 * number of free flights a path takes through the chord), and the READS those lookups and steps make: texels (dense / atlas) or storage words (pool).
 * Two cost models, both predictions and not measurements (the timing is the quiet pass's, QUIET-PASS "#70"):
 *  - `lookups + c steps` in units of one density lookup, c = `--step-cost` (default 2, the fit of `volume-majorant-proxy.ts`; a nodeMax step is not one brick step: it also does `tree queries`);
 *  - `reads`: texel or word loads, a lookup of the pool = its measured words per lookup incl. the accessor's set-up, one word per brick step + the walk's set-up (13 words); a dense / atlas step = one majorant texel.
 *    nodeMax's walk reads (vendored reader: HDDA + node stats) are NOT counted by any twin, so its row has `tree queries` and the break-even instead of a prediction.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const { values } = parseArgs({ options: { in: { type: 'string' }, out: { type: 'string' }, 'step-cost': { type: 'string' } } });
const input = values.in ?? join(REPO, 'bench/results/nanovdb-counters/counters.json');
const output = values.out ?? join(REPO, 'bench/results/nanovdb-counters/VARIANTS.md');
const C = Number(values['step-cost'] ?? 2);

interface Loop { steps: number; lookups: number; nulls: number }
interface Mode { transmittance: Loop; flight: Loop; expectedReal: number; walkQueriesPerRay?: number }
interface PerCache { oneAccessorPerSegmentInclAccessor: number }
interface Storage { transmittance: { nanovdb: Record<string, PerCache> }; flight: { nanovdb: Record<string, PerCache> } }
interface Set { raysThroughGrid: number; modes: Record<string, Mode>; storage: Storage }
interface SceneCounters { scene: string; sets: Record<string, Set> }

const data = JSON.parse(readFileSync(input, 'utf8')) as SceneCounters[];
const f = (x: number, d = 1): string => (x >= 100 ? x.toFixed(0) : x.toFixed(d));

interface Row { name: string; mode: string; texels: number | 'pool'; walkSetup: number; nodeMax?: boolean }
const VARIANTS: Row[] = [
  { name: 'dense, global', mode: 'global', texels: 8, walkSetup: 0 },
  { name: 'atlas, global', mode: 'global', texels: 9, walkSetup: 0 },
  { name: 'dense, brick', mode: 'brick', texels: 8, walkSetup: 0 },
  { name: 'nanovdb, global', mode: 'global', texels: 'pool', walkSetup: 0 },
  { name: 'nanovdb, brick', mode: 'brick', texels: 'pool', walkSetup: 13 },
  { name: 'nanovdb, nodeMax', mode: 'nodeMax', texels: 'pool', walkSetup: 0, nodeMax: true },
];

const lines: string[] = [
  '# Variant counters (#70)',
  '',
  `\`node bench/adapters/nanovdb-variants.ts\` from \`counters.json\` (\`nanovdb-counters.ts\`: CPU, seeded, no timing). Means per ray through the grid. Cost model: \`lookups + c steps\` with c = ${C} (units of one density lookup), and \`reads\` (texel / word loads; the pool: cache \`'lower'\`, one accessor per segment, words per lookup measured at the brick walk's collisions and applied to every variant's lookups; a nodeMax walk's own reads are not counted by any twin). Predictions, not timings.`,
  '',
];

for (const sc of data) {
  for (const setName of ['camera', 'sun']) {
    const s = sc.sets[setName];
    if (!s) continue;
    const poolT = s.storage.transmittance.nanovdb['lower']!.oneAccessorPerSegmentInclAccessor;
    const poolF = s.storage.flight.nanovdb['lower']!.oneAccessorPerSegmentInclAccessor;
    lines.push(`## ${sc.scene}, ${setName} rays (${s.raysThroughGrid} through the grid; real collisions per ray ${f(s.modes['global']!.expectedReal, 2)}; pool: ${f(poolT)} / ${f(poolF)} words per lookup, transmittance / flight)`, '');
    lines.push('| variant | T steps | T lookups | T nulls | F steps | F lookups | F nulls | tree queries | reads T (per ray) | reads F | model `lookups + c steps` T / F vs dense global | model reads T vs dense brick |');
    lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
    const g = s.modes['global']!;
    const b = s.modes['brick']!;
    const readsOf = (m: Mode, v: Row, loop: 'transmittance' | 'flight'): number | null => {
      if (v.nodeMax) return null;
      const L = m[loop].lookups;
      const per = v.texels === 'pool' ? (loop === 'transmittance' ? poolT : poolF) : v.texels;
      return L * per + m[loop].steps * 1 + (v.texels === 'pool' ? v.walkSetup : 0);
    };
    const denseBrickReads = readsOf(b, VARIANTS[2]!, 'transmittance')!;
    for (const v of VARIANTS) {
      const m = s.modes[v.mode]!;
      const T = m.transmittance;
      const F = m.flight;
      const cost = (l: Loop): number => l.lookups + (v.mode === 'global' ? 0 : C * l.steps);
      const rT = readsOf(m, v, 'transmittance');
      const rF = readsOf(m, v, 'flight');
      // the cost model counts a lookup of the pool like a dense one (the reads model is the one that separates the storage)
      const modelT = cost(T) / g.transmittance.lookups;
      const modelF = cost(F) / g.flight.lookups;
      lines.push(`| ${v.name} | ${f(T.steps, 1)} | ${f(T.lookups)} | ${f(T.nulls)} | ${f(F.steps, 1)} | ${f(F.lookups, 2)} | ${f(F.nulls, 2)} | ${m.walkQueriesPerRay ? f(m.walkQueriesPerRay, 0) : '-'} | ${rT === null ? 'n/a' : f(rT, 0)} | ${rF === null ? 'n/a' : f(rF, 0)} | ${f(modelT, 2)} / ${f(modelF, 2)} | ${rT === null ? 'n/a' : f(rT / denseBrickReads, 2) + 'x'} |`);
    }
    // nodeMax against brick: the extra lookups it makes against the steps it saves, and the tree-query cost that would cancel the difference
    const n = s.modes['nodeMax']!;
    const poolBrick = readsOf(b, VARIANTS[4]!, 'transmittance')!;
    const extraWords = (n.transmittance.lookups - b.transmittance.lookups) * poolT;
    const savedSteps = b.transmittance.steps - n.transmittance.steps;
    const net = extraWords - savedSteps; // words nodeMax reads MORE than the brick walk before counting its tree queries
    const verdict = net >= 0 ? `it reads ${f(net, 0)} words MORE even if its ${f(n.walkQueriesPerRay ?? 0, 0)} tree queries per ray were free` : `it would win only if a tree query cost under ${f(-net / Math.max(n.walkQueriesPerRay ?? 1, 1), 2)} words (it makes ${f(n.walkQueriesPerRay ?? 0, 0)} per ray)`;
    lines.push('', `nodeMax vs the pool's brick walk on this set (transmittance walk): ${f(n.transmittance.lookups - b.transmittance.lookups)} more lookups (+${f(extraWords, 0)} words), ${f(savedSteps)} fewer steps (-${f(savedSteps, 0)} words), so ${verdict}. It needs no brick range (its only advantage: no extra data, no build). The pool's brick walk reads ${f(poolBrick, 0)} words per ray.`, '');
  }
}
writeFileSync(output, lines.join('\n') + '\n');
console.log(`wrote ${output}`);
