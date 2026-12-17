import { describe, expect, it } from 'vitest';
import { parseDenoiserArg } from './denoiser-arg.ts';

describe('parseDenoiserArg', () => {
  it('reads shared and per-signal keys', () => {
    expect(parseDenoiserArg(undefined)).toBeUndefined();
    expect(parseDenoiserArg('fireflyClamp:0;antiLag:off')).toEqual({ fireflyClamp: 0, antiLag: 'off' });
    expect(parseDenoiserArg('diffuse.fireflyClamp:32;diffuse.fireflyClampWide:8;specular.antiLag:auto;jitterHistory:true')).toEqual({ diffuse: { fireflyClamp: 32, fireflyClampWide: 8 }, specular: { antiLag: 'auto' }, jitterHistory: true });
  });
  it('refuses malformed input', () => {
    expect(() => parseDenoiserArg('fireflyClamp')).toThrow();
    expect(() => parseDenoiserArg('other.fireflyClamp:1')).toThrow();
  });
});
