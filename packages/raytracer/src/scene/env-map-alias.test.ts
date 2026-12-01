import { describe, expect, it } from 'vitest';
import { ENV_SAMPLERS, ENV_TEXEL_WORDS, buildEnvMapTable, envAliasBase, envAliasWords, envFlatEntries, envMapPdf, envMapViewOfTable, envMapToWorld, envUvToDir, envWorldToMap, sampleEnvMap, type EnvMapInput, type EnvSampler } from './env-map.ts';
import { rtLightSampleWgsl } from './light-sample.ts';
import { bitsF32 } from './material.ts';

const Y = (c: readonly number[]) => 0.2126 * (c[0] as number) + 0.7152 * (c[1] as number) + 0.0722 * (c[2] as number);
const ALIASES = ['alias2d', 'aliasHier'] as const;

/** A smooth sky with a hot spot and a few exactly black pixels. */
function sky(w = 32, h = 16): EnvMapInput {
  const data = new Float32Array(w * h * 3);
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const d = envUvToDir((i + 0.5) / w, (j + 0.5) / h);
      const sun = 30 * Math.exp(-0.5 * ((Math.acos(Math.min(1, Math.max(-1, 0.5 * d[0] + 0.7 * d[1] - 0.5 * d[2]))) / 0.2) ** 2));
      const base = d[1] >= 0 ? 0.3 + 0.7 * (1 - d[1]) : 0.2;
      const black = (i + 3 * j) % 11 === 0;
      data.set(black ? [0, 0, 0] : [base + sun, base * 0.9 + sun * 0.8, base + sun * 0.5], (j * w + i) * 3);
    }
  }
  return { width: w, height: h, channels: 3, data };
}

/** The probability of each pixel an alias table (2 words per entry at `at`) gives, from its prob / alias columns. */
function aliasMass(words: Uint32Array, at: number, n: number): Float64Array {
  const mass = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const prob = bitsF32(words[at + k * 2] as number);
    mass[k] = (mass[k] as number) + prob / n;
    const a = words[at + k * 2 + 1] as number;
    mass[a] = (mass[a] as number) + (1 - prob) / n;
  }
  return mass;
}

/** What the CDF sampler (and `rtEnvMapPdf`) says: weight of pixel (i, j) = Y(texel) sin(theta_j) / S. */
function pixelProbabilities(img: EnvMapInput): Float64Array {
  const { width: w, height: h } = img;
  const p = new Float64Array(w * h);
  let total = 0;
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const o = (j * w + i) * 3;
      const v = Y([img.data[o] as number, img.data[o + 1] as number, img.data[o + 2] as number]) * Math.sin((Math.PI * (j + 0.5)) / h);
      p[j * w + i] = v;
      total += v;
    }
  }
  return p.map((v) => v / total);
}

describe('environment map alias tables (P2.8a)', () => {
  const img = sky();
  const { width: w, height: h } = img;
  const truth = pixelProbabilities(img);

  it('keeps the CDF layout untouched and appends only for an alias sampler', () => {
    const cdf = buildEnvMapTable(img);
    expect(cdf.words.length).toBe(h + w * h * ENV_TEXEL_WORDS);
    expect(envAliasWords('cdf', w, h)).toBe(0);
    for (const sampler of ALIASES) {
      const t = buildEnvMapTable(img, sampler);
      expect(t.words.length).toBe(cdf.words.length + envAliasWords(sampler, w, h));
      expect(Array.from(t.words.subarray(0, cdf.words.length))).toEqual(Array.from(cdf.words));
      expect(t.pdfNorm).toBe(cdf.pdfNorm);
    }
    expect(envAliasWords('alias2d', w, h)).toBe(w * h * 2);
    expect(envAliasWords('aliasHier', w, h)).toBe((h + w * h) * 2);
  });

  it('the flat table is padded to a power of two (an exact bin boundary of u * N in f32)', () => {
    expect(envFlatEntries(512, 256)).toBe(131072);
    expect(envFlatEntries(30, 15)).toBe(512);
    expect(envFlatEntries(1, 1)).toBe(1);
    const t = buildEnvMapTable({ width: 30, height: 15, channels: 3, data: new Float32Array(30 * 15 * 3).fill(1) }, 'alias2d');
    expect(t.words.length).toBe(15 + 30 * 15 * ENV_TEXEL_WORDS + 512 * 2);
  });

  it('flat table: the mass of every pixel equals its CDF probability (f32 prob rounding only), padding and black pixels get none', () => {
    const t = buildEnvMapTable(img, 'alias2d');
    const mass = aliasMass(t.words, envAliasBase(w, h), envFlatEntries(w, h));
    let worst = 0;
    for (let k = 0; k < mass.length; k++) {
      const want = k < w * h ? (truth[k] as number) : 0;
      worst = Math.max(worst, Math.abs((mass[k] as number) - want));
      if (want === 0) expect(mass[k]).toBeLessThan(1e-9);
    }
    expect(worst).toBeLessThan(1e-7 / (w * h) * 40);
  });

  it('hierarchical table: row mass x column mass equals the CDF probability', () => {
    const t = buildEnvMapTable(img, 'aliasHier');
    const at = envAliasBase(w, h);
    const rows = aliasMass(t.words, at, h);
    let worst = 0;
    for (let j = 0; j < h; j++) {
      const cols = aliasMass(t.words, at + (h + j * w) * 2, w);
      for (let i = 0; i < w; i++) {
        const got = (rows[j] as number) * (cols[i] as number);
        const want = truth[j * w + i] as number;
        worst = Math.max(worst, Math.abs(got - want));
        if (want === 0) expect(got).toBeLessThan(1e-9);
      }
    }
    expect(worst).toBeLessThan(1e-6 / (w * h) * 40);
  });

  for (const sampler of ALIASES) {
    const view = envMapViewOfTable(buildEnvMapTable(img, sampler), 0.4, sampler);

    it(`${sampler}: a stratified (u0, u1) grid lands in each pixel with the pdf's probability`, () => {
      const n = 512;
      const counts = new Float64Array(w * h);
      for (let a = 0; a < n; a++) {
        for (let b = 0; b < n; b++) {
          const s = sampleEnvMap(view, (a + 0.5) / n, (b + 0.5) / n);
          expect(s.pdf).toBeGreaterThan(0);
          const m = envWorldToMap(0.4, s.wi);
          const u = Math.atan2(m[0], -m[2]) / (2 * Math.PI);
          const v = Math.acos(Math.min(1, Math.max(-1, m[1]))) / Math.PI;
          const i = Math.min(w - 1, Math.floor((u - Math.floor(u)) * w));
          const j = Math.min(h - 1, Math.floor(v * h));
          expect(Math.abs(envMapPdf(view, s.wi) / s.pdf - 1)).toBeLessThan(1e-6);
          counts[j * w + i] = (counts[j * w + i] as number) + 1;
        }
      }
      const N = n * n;
      let chi = 0;
      let dof = 0;
      for (let k = 0; k < w * h; k++) {
        const expected = N * (truth[k] as number);
        if (expected === 0) {
          expect(counts[k]).toBe(0);
          continue;
        }
        chi += ((counts[k] as number) - expected) ** 2 / expected;
        dof++;
      }
      // A stratified grid is far more even than random, so chi-square / dof sits well under 1; a wrong table is orders above.
      expect(chi / dof).toBeLessThan(1.5);
    });

    it(`${sampler}: the sample's radiance / pdf estimates the integral of the luminance as the CDF sampler does`, () => {
      const cdf = envMapViewOfTable(buildEnvMapTable(img), 0.4);
      // 1024^2 samples: an alias map is not stratified like the CDF one, so a 256^2 grid reads 1-2% apart on this hot-spot sky (0.1% at 1024^2).
      const n = 1024;
      const mean = (v: typeof view) => {
        let sum = 0;
        for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
          const s = sampleEnvMap(v, (a + 0.5) / n, (b + 0.5) / n);
          sum += Y(s.radiance) / s.pdf;
        }
        return sum / (n * n);
      };
      expect(Math.abs(mean(view) / mean(cdf) - 1)).toBeLessThan(5e-3);
    });

    it(`${sampler}: u near 0 and 1 stay in range and never reach a zero-weight pixel`, () => {
      for (const u0 of [0, 1e-9, 0.5, 1 - 2 ** -24]) {
        for (const u1 of [0, 1e-9, 0.25, 1 - 2 ** -24]) {
          const s = sampleEnvMap(view, u0, u1);
          expect(s.pdf).toBeGreaterThan(0);
          expect(Number.isFinite(s.wi[0] + s.wi[1] + s.wi[2])).toBe(true);
          expect(envMapToWorld(0.4, envWorldToMap(0.4, s.wi))[1]).toBeCloseTo(s.wi[1], 12);
        }
      }
    });
  }

  it('an all-black map has pdf 0 under every sampler', () => {
    for (const sampler of ENV_SAMPLERS) {
      const t = buildEnvMapTable({ width: 8, height: 4, channels: 3, data: new Float32Array(96) }, sampler);
      expect(t.pdfNorm).toBe(0);
      expect(sampleEnvMap(envMapViewOfTable(t, 0, sampler), 0.3, 0.7).pdf).toBe(0);
    }
  });

  it('a one-pixel-wide and one-pixel-tall map is sampled', () => {
    for (const sampler of ALIASES) {
      for (const [mw, mh] of [[1, 1], [1, 7], [9, 1]] as const) {
        const view = envMapViewOfTable(buildEnvMapTable({ width: mw, height: mh, channels: 3, data: new Float32Array(mw * mh * 3).fill(2) }, sampler), 0, sampler);
        const s = sampleEnvMap(view, 0.37, 0.61);
        expect(s.pdf).toBeGreaterThan(0);
      }
    }
  });
});

describe('environment map sampler WGSL (P2.8a)', () => {
  const cdf = rtLightSampleWgsl({ envMap: true });

  it('the default text is the CDF one, and `cdf` spelled out is the same text', () => {
    expect(rtLightSampleWgsl({ envMap: true, envSampler: 'cdf' })).toBe(cdf);
    expect(cdf).toContain('fn rtEnvSearch(');
    expect(cdf).not.toContain('RtEnvPick');
  });

  it('the alias variants drop the binary searches, keep the pdf and lookup, and stay small', () => {
    for (const sampler of ALIASES) {
      const code = rtLightSampleWgsl({ envMap: true, envSampler: sampler });
      expect(code).not.toContain('fn rtEnvSearch(');
      for (const name of ['rtEnvMapLookup', 'rtEnvMapPdf', 'rtSampleEnvMap', 'rtEnvironmentLe', 'rtEnvironmentPdf', 'rtSampleEnvironmentLi', 'rtEnvAliasDecide']) expect(code, `${sampler} ${name}`).toContain(`fn ${name}(`);
      expect(Math.abs(code.length - cdf.length)).toBeLessThan(1500);
    }
    expect(rtLightSampleWgsl({ envMap: true, envSampler: 'alias2d' })).toContain('countLeadingZeros');
  });
});

describe('sampler type', () => {
  it('lists the three samplers', () => {
    expect([...ENV_SAMPLERS]).toEqual(['cdf', 'alias2d', 'aliasHier']);
    expect(() => buildEnvMapTable({ width: 2, height: 2, channels: 1, data: new Float32Array(4) }, 'nope' as EnvSampler)).toThrow(/unknown sampler/);
  });
});
