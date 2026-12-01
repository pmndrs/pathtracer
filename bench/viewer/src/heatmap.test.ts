import { describe, expect, it } from 'vitest';
import { colormap } from '../../metrics/colormap.ts';
import { HEAT_LOG_K, heatColor, heatFormat, heatNormalize, heatRange, heatTickValue, heatTicks, isHeatmapName, mergeHeatRanges } from './heatmap.ts';

describe('viewer heatmap mapping (R4)', () => {
  it('recognises counter images by file name', () => {
    expect(isHeatmapName('counter_alpha_steps.pfm')).toBe(true);
    expect(isHeatmapName('pt-megakernel__tex-mask__counter_depth.pfm')).toBe(true);
    expect(isHeatmapName('/results/x/pt-megakernel__tex-mask__spp16__counter_shadow_rays.pfm')).toBe(true);
    expect(isHeatmapName('pt-megakernel__tex-mask.pfm')).toBe(false);
    expect(isHeatmapName('aov_depth.pfm')).toBe(false);
    expect(isHeatmapName('my_counter_depth.pfm')).toBe(false);
  });

  it('range: red channel, finite non-negative values only', () => {
    // RGB triples (grey image): values 2, NaN, 7, -1, Infinity, 0.5
    const data = new Float32Array([2, 2, 2, NaN, NaN, NaN, 7, 7, 7, -1, -1, -1, Infinity, Infinity, Infinity, 0.5, 0.5, 0.5]);
    expect(heatRange(data, 3)).toEqual({ lo: 0.5, hi: 7, count: 3 });
    expect(heatRange(new Float32Array([NaN, 1, 1]), 3)).toEqual({ lo: 0, hi: 0, count: 0 });
    // RGBA reads every 4th float
    expect(heatRange(new Float32Array([3, 0, 0, 1, 5, 0, 0, 1]), 4)).toEqual({ lo: 3, hi: 5, count: 2 });
    expect(mergeHeatRanges([{ lo: 1, hi: 2, count: 4 }, { lo: 0, hi: 0, count: 0 }, { lo: 0.5, hi: 9, count: 1 }])).toEqual({ lo: 0.5, hi: 9, count: 5 });
  });

  it('linear normalisation: endpoints, midpoint, clamping, flat range', () => {
    expect(heatNormalize(2, 2, 10, false)).toBe(0);
    expect(heatNormalize(10, 2, 10, false)).toBe(1);
    expect(heatNormalize(6, 2, 10, false)).toBeCloseTo(0.5, 12);
    expect(heatNormalize(-5, 2, 10, false)).toBe(0);
    expect(heatNormalize(99, 2, 10, false)).toBe(1);
    expect(heatNormalize(3, 3, 3, false)).toBe(0);
    expect(heatNormalize(NaN, 0, 1, true)).toBe(0);
  });

  it('log normalisation: same endpoints, compresses the top, closed form', () => {
    expect(heatNormalize(0, 0, 100, true)).toBe(0);
    expect(heatNormalize(100, 0, 100, true)).toBeCloseTo(1, 12);
    // 1 % of the range already reads about a third of the way up (3 decades)
    expect(heatNormalize(1, 0, 100, true)).toBeCloseTo(Math.log(1 + 10) / Math.log(1 + HEAT_LOG_K), 12);
    expect(heatNormalize(1, 0, 100, true)).toBeGreaterThan(heatNormalize(1, 0, 100, false));
    let prev = -1;
    for (let v = 0; v <= 100; v += 5) {
      const t = heatNormalize(v, 0, 100, true);
      expect(t).toBeGreaterThan(prev);
      prev = t;
    }
  });

  it('tick values invert the normalisation', () => {
    for (const log of [false, true]) {
      for (const t of [0, 0.1, 0.25, 0.5, 0.75, 1]) {
        const v = heatTickValue(t, 3, 40, log);
        expect(heatNormalize(v, 3, 40, log)).toBeCloseTo(t, 9);
      }
      expect(heatTickValue(0, 3, 40, log)).toBeCloseTo(3, 12);
      expect(heatTickValue(1, 3, 40, log)).toBeCloseTo(40, 9);
    }
    expect(heatTicks(0, 8, false)).toEqual(['0', '2.00', '4.00', '6.00', '8.00']);
    expect(heatTicks(0, 8, true)[0]).toBe('0');
    expect(heatTicks(0, 8, true)[4]).toBe('8.00');
  });

  it('colour is the turbo ramp at the normalised position', () => {
    expect(heatColor(0, 0, 4, false)).toEqual(colormap('turbo', 0));
    expect(heatColor(4, 0, 4, false)).toEqual(colormap('turbo', 1));
    expect(heatColor(1, 0, 4, false)).toEqual(colormap('turbo', 0.25));
    expect(heatColor(1, 0, 4, true)).toEqual(colormap('turbo', heatNormalize(1, 0, 4, true)));
    // the ramp goes dark blue (cold) to dark red (hot)
    const cold = heatColor(0, 0, 1, false);
    const hot = heatColor(1, 0, 1, false);
    expect(cold[2]).toBeGreaterThan(cold[0]);
    expect(hot[0]).toBeGreaterThan(hot[2]);
  });

  it('number format', () => {
    expect(heatFormat(0)).toBe('0');
    expect(heatFormat(123.4)).toBe('123');
    expect(heatFormat(12.34)).toBe('12.3');
    expect(heatFormat(1.234)).toBe('1.23');
    expect(heatFormat(0.1234)).toBe('0.123');
    expect(heatFormat(0.0004)).toBe('4.0e-4');
  });
});
