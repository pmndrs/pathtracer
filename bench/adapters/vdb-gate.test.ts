// VDB-P1.9: the two statistics of the gate script, on images whose answers are known.
import { describe, expect, it } from 'vitest';
import type { Image } from '../src/adapter.ts';
import { commonMeans, meanStdError } from './vdb-gate.ts';

const image = (width: number, height: number, data: number[]): Image => ({ width, height, channels: 3, data: new Float32Array(data) }) as Image;

describe('vdb-gate statistics (VDB-P1.9)', () => {
  it('meanStdError: independent pixels add in quadrature, per channel', () => {
    // 4 pixels, per-pixel SE (0.1, 0.2, 0) each: SE of the mean = sqrt(4 * se^2) / 4 = se / 2
    const se = meanStdError(image(2, 2, [0.1, 0.2, 0, 0.1, 0.2, 0, 0.1, 0.2, 0, 0.1, 0.2, 0]));
    expect(se[0]).toBeCloseTo(0.05, 7);
    expect(se[1]).toBeCloseTo(0.1, 7);
    expect(se[2]).toBe(0);
    // one noisy pixel among quiet ones dominates
    expect(meanStdError(image(2, 1, [3, 0, 0, 4, 0, 0]))[0]).toBeCloseTo(2.5, 6);
  });

  it('commonMeans: every image is averaged over the same pixels (a non-finite pixel in one drops it from all)', () => {
    const a = image(3, 1, [1, 1, 1, 2, 2, 2, 9, 9, 9]);
    const b = image(3, 1, [3, 3, 3, 4, 4, 4, NaN, 0, 0]);
    const { means, used } = commonMeans([a, b]);
    expect(used).toBe(2);
    expect(means[0]).toEqual([1.5, 1.5, 1.5]);
    expect(means[1]).toEqual([3.5, 3.5, 3.5]);
    expect(commonMeans([a]).means[0]).toEqual([4, 4, 4]);
  });
});
