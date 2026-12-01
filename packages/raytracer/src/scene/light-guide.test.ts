import { describe, expect, it } from 'vitest';
import { SCENE_FLAG, SCENE_HEADER, SCENE_NONE, LIGHT_RECORD_VEC4S } from './constants.ts';
import { aliasProbabilityOf, buildAliasTable, lightSelectionWeights } from './lights.ts';
import { buildGuideTable, defaultGuideBuckets, guideProbabilityOf, guideTableVec4s, sampleGuide } from './light-guide.ts';
import { buildSceneCopy, readLight, type SceneCopyInput } from './scene-copy.ts';
import { createMaterial } from './material.ts';

const BELOW_ONE = 1 - 2 ** -24;

/** The pick a plain CDF scan makes (no guide): the oracle for the guide walk. */
function scanPick(cdf: Float32Array, u: number): number {
  for (let i = 0; i < cdf.length - 1; i++) if ((cdf[i] as number) > u) return i;
  return cdf.length - 1;
}

const cases: Record<string, number[]> = {
  'two equal': [1, 1],
  skewed: [1, 2, 3, 4],
  'one dominant': [1000, 1, 1, 1, 1],
  'with zeros': [0, 5, 0, 5, 1, 0],
  'zero first and last': [0, 0, 3, 1, 0, 0],
  single: [3],
  'powers of two': [1, 2, 4, 8, 16, 32],
  'wide range': [1e-6, 1, 1e6],
  'many equal': Array.from({ length: 1000 }, () => 1),
  'many random': Array.from({ length: 777 }, (_, i) => 1 + ((i * 7919) % 101) ** 2),
};

describe('guide table', () => {
  for (const [name, weights] of Object.entries(cases)) {
    for (const buckets of [1, 3, defaultGuideBuckets(weights.length), 4 * weights.length]) {
      it(`${name} (K = ${buckets}): same probabilities as the alias table, and the walk is the CDF scan`, () => {
        const alias = buildAliasTable(weights);
        const g = buildGuideTable(alias.pmf, buckets);
        // PMF parity: the CDF interval of each light is the alias pmf (f32 rounding of the running sum only), and so is the alias table's own draw probability.
        let worst = 0;
        weights.forEach((w, i) => {
          const p = guideProbabilityOf(g, i);
          worst = Math.max(worst, Math.abs(p - (alias.pmf[i] as number)));
          expect(Math.abs(p - aliasProbabilityOf(alias, i)), `${name}[${i}]`).toBeLessThan(2.5e-7);
          if (w === 0) expect(p).toBe(0);
        });
        expect(worst).toBeLessThan(2.5e-7);
        expect(g.cdf[g.cdf.length - 1]).toBe(1);
        // The guide walk equals a plain scan for stratified u, bucket edges and the extremes; a zero-weight light is never picked; the leftover u stays in [0, 1).
        const us: number[] = [0, BELOW_ONE, 0.5];
        for (let k = 0; k < 3000; k++) us.push((k + 0.5) / 3000);
        for (let b = 0; b <= buckets; b++) {
          const e = Math.fround(b / buckets);
          us.push(e, Math.fround(e * (1 - 2 ** -23)), Math.fround(e * (1 + 2 ** -23)));
        }
        for (let i = 0; i < g.cdf.length; i++) us.push(g.cdf[i] as number, Math.fround((g.cdf[i] as number) * (1 - 2 ** -23)));
        let bad = 0;
        for (const raw of us) {
          const u = Math.min(Math.max(Math.fround(raw), 0), BELOW_ONE);
          const s = sampleGuide(g, alias.pmf, u);
          if (s.index !== scanPick(g.cdf, u)) bad++;
          expect(weights[s.index], `${name}: picked a zero-weight light at u = ${u}`).toBeGreaterThan(0);
          expect(s.u >= 0 && s.u < 1, `${name}: leftover u ${s.u}`).toBe(true);
          expect(s.pmf).toBe(alias.pmf[s.index]);
        }
        expect(bad).toBe(0);
      });
    }
  }

  it('stratified counts match the weights', () => {
    const weights = cases['many random'] as number[];
    const alias = buildAliasTable(weights);
    const g = buildGuideTable(alias.pmf);
    const n = 200_000;
    const counts = new Float64Array(weights.length);
    for (let k = 0; k < n; k++) counts[sampleGuide(g, alias.pmf, (k + 0.5) / n).index]!++;
    const total = weights.reduce((a, b) => a + b, 0);
    weights.forEach((w, i) => expect(Math.abs((counts[i] as number) - (n * w) / total)).toBeLessThanOrEqual(3));
  });

  it('the leftover u is uniform inside a light: it reproduces the position inside the CDF interval', () => {
    const alias = buildAliasTable([1, 3, 2]);
    const g = buildGuideTable(alias.pmf);
    for (const u of [0.01, 0.2, 0.26, 0.5, 0.6, 0.9, 0.99]) {
      const s = sampleGuide(g, alias.pmf, u);
      const lo = s.index > 0 ? (g.cdf[s.index - 1] as number) : 0;
      expect(s.u).toBeCloseTo((u - lo) / ((g.cdf[s.index] as number) - lo), 5);
    }
  });

  it('no power anywhere: the selection is uniform (the alias table\'s own fallback) and never picks out of range', () => {
    const alias = buildAliasTable([0, 0, 0, 0]);
    const g = buildGuideTable(alias.pmf);
    const counts = [0, 0, 0, 0];
    for (let k = 0; k < 4000; k++) counts[sampleGuide(g, alias.pmf, (k + 0.5) / 4000).index]!++;
    expect(counts).toEqual([1000, 1000, 1000, 1000]);
  });

  it('empty and bad inputs', () => {
    const empty = buildGuideTable([]);
    expect(sampleGuide(empty, [], 0.3)).toEqual({ index: SCENE_NONE, pmf: 0, u: 0.3 });
    expect(() => buildGuideTable([1], 0)).toThrow(RangeError);
    expect(() => buildGuideTable([-1, 2])).toThrow(RangeError);
    expect(() => buildGuideTable([Number.NaN])).toThrow(RangeError);
  });
});

function manyLights(count: number): SceneCopyInput {
  const positions = new Float32Array(count * 9);
  const indices = new Uint32Array(count * 3);
  for (let t = 0; t < count; t++) {
    const x = t % 16;
    const z = Math.floor(t / 16);
    positions.set([x, 3, z, x + 0.2, 3, z, x, 3, z + 0.2], t * 9);
    indices.set([t * 3, t * 3 + 1, t * 3 + 2], t * 3);
  }
  const mats = [createMaterial({}), ...[0.1, 1, 10, 100].map((v) => createMaterial({ emissionColor: [v, v, v] }))];
  const triangleMaterials = new Uint16Array(count).map((_, t) => 1 + (t % 4));
  return { meshes: [{ positions, indices, triangleMaterials }], instances: [{ meshIndex: 0, instanceIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }], materials: mats, sun: { direction: [0, -1, 0], irradiance: [5, 5, 5] } };
}

describe('scene copy with lightSampler: guide', () => {
  const input = manyLights(100);
  for (const selection of ['pbrt', 'power', 'kind', { capped: 0.25 }] as const) {
    it(`${JSON.stringify(selection)}: the section round trips, the header flag is set, the pmf equals the alias copy's`, () => {
      const alias = buildSceneCopy({ ...input, options: { lightSelection: selection } });
      const guide = buildSceneCopy({ ...input, options: { lightSelection: selection, lightSampler: 'guide' } });
      expect(alias.lightGuide).toBeNull();
      expect((alias.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.lightGuide).toBe(0);
      expect((guide.table[SCENE_HEADER.flags] as number) & SCENE_FLAG.lightGuide).toBe(SCENE_FLAG.lightGuide);
      // Light records are untouched (alias prob / alias / pmf stay: both readers share them).
      guide.lights.forEach((_, i) => expect(readLight(guide, i)).toEqual(readLight(alias, i)));
      // The section sits right after the lights: meta, then the CDF, then the guide, and what is in the table is what `lightGuide` says.
      const base = guide.sections.lights + guide.lights.length * LIGHT_RECORD_VEC4S;
      const meta = Array.from(guide.table.subarray(base * 4, base * 4 + 4));
      const n = guide.lights.length;
      const g = guide.lightGuide!;
      expect(meta).toEqual([base + 1, base + 1 + Math.ceil(n / 4), g.buckets, n]);
      const f = new Float32Array(1);
      const u = new Uint32Array(f.buffer);
      for (let i = 0; i < n; i++) {
        u[0] = guide.table[meta[0]! * 4 + i] as number;
        expect(f[0]).toBe(g.cdf[i]);
      }
      expect(Array.from(guide.table.subarray(meta[1]! * 4, meta[1]! * 4 + g.buckets))).toEqual(Array.from(g.guide));
      expect(guide.sections.vec4s - alias.sections.vec4s).toBe(guideTableVec4s(g));
      // The picks have the alias table's distribution.
      guide.lights.forEach((_, i) => expect(Math.abs(guideProbabilityOf(g, i) - readLight(alias, i).pmf)).toBeLessThan(2.5e-7));
    });
  }

  it('guideBuckets sets K; an empty light set still builds (the flag and the kernel option stay consistent)', () => {
    const copy = buildSceneCopy({ ...input, options: { lightSampler: 'guide', guideBuckets: 7 } });
    expect(copy.lightGuide!.buckets).toBe(7);
    const none = buildSceneCopy({ meshes: [], instances: [], materials: [createMaterial({})], options: { lightSampler: 'guide' } });
    expect(none.lightGuide).not.toBeNull();
    expect(none.lights.length).toBe(0);
  });

  it('light selection weights are the same call for both samplers', () => {
    const copy = buildSceneCopy({ ...input, options: { lightSampler: 'guide' } });
    const w = lightSelectionWeights(copy.lights, 'pbrt');
    const alias = buildAliasTable(w);
    copy.lights.forEach((_, i) => expect(readLight(copy, i).pmf).toBe(alias.pmf[i]));
  });
});
