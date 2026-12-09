import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { PT_COUNTER, PT_COUNTER_WORDS, ptPolicyWgsl, ptSummarizeCounters, ptTameF32 } from './outputs-wgsl.ts';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';
import { ptMegakernelWgsl } from './megakernel.ts';
import { ptWavefrontBuild } from '../wavefront/wavefront.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const mk = (integrator?: object) => ptMegakernelWgsl(caps, { format: {}, layout, integrator, minify: true, shortenNames: false } as never);
const volumes = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };

describe('firefly / non-finite policy (P2.16)', () => {
  it('defaults keep today: no policy text in either scheduler', () => {
    const plain = mk();
    expect(mk({ nonFinite: 'keep', sampleClamp: 'none' })).toBe(plain);
    for (const name of ['ptTame', 'rtIsFinite3', 'PT_CLAMP_MAX']) expect(plain).not.toContain(name);
    const wf = ptWavefrontBuild(caps, { format: {}, layout, minify: true, shortenNames: false } as never);
    for (const k of ['shade', 'shadow', 'intersect', 'camera'] as const) expect(wf[k].code).not.toContain('ptTame');
  });

  it('resolves and validates', () => {
    expect(resolveIntegratorOptions({ nonFinite: 'zero', sampleClamp: 'indirect', sampleClampMax: 4 })).toMatchObject({ nonFinite: 'zero', sampleClamp: 'indirect', sampleClampMax: 4 });
    expect(() => resolveIntegratorOptions({ sampleClamp: 'all', sampleClampMax: 0 })).toThrow(/sampleClampMax/);
    expect(() => resolveIntegratorOptions({ sampleClamp: 'all', sampleClampMax: Infinity })).toThrow(/sampleClampMax/);
    expect(() => resolveIntegratorOptions({ nonFinite: 'bad' as never })).toThrow(/nonFinite/);
    expect(() => resolveIntegratorOptions({ nonFinite: 'zero', volumes } as never)).toThrow(/volumes/);
    expect(() => resolveIntegratorOptions({ sampleClamp: 'all', spectral: true } as never)).toThrow(/spectral/);
    expect(() => resolveIntegratorOptions({ sampleClamp: 'all', frame: true })).toThrow(/frame/);
    expect(() => resolveIntegratorOptions({ sampleClamp: 'indirect', frame: true })).not.toThrow();
  });

  it('every contribution of the megakernel goes through ptTame with its vertex depth', () => {
    const k = mk({ nonFinite: 'zero', sampleClamp: 'indirect' });
    expect(k).toContain('fn ptTame(');
    expect(k).toMatch(/radiance \+= ptTame\(beta \* ptEscaped\(ray\.direction,\s*depth == 0u \|\| specularBounce,\s*prevPdf\),\s*depth,\s*pxIndex\)/);
    expect(k).toMatch(/radiance \+= ptTame\(beta \* mat\.emissionColor \* w,\s*depth,\s*pxIndex\)/);
    expect(k).toMatch(/radiance \+= ptTame\(beta \* ptSampleLd\([^;]*\),\s*vertex,\s*pxIndex\)/);
    expect(k).toContain('const PT_CLAMP_FROM: u32 = 1u');
    expect(mk({ sampleClamp: 'all' })).toContain('const PT_CLAMP_FROM: u32 = 0u');
    expect(mk({ sampleClamp: 'all' })).not.toContain('rtIsFinite3');
    expect(mk({ nonFinite: 'zero' })).not.toContain('PT_CLAMP_MAX');
  });

  it('the wavefront tames the same sites: shade (emission, sky, the queued light sample); shadow and the other kernels are untouched', () => {
    const wf = ptWavefrontBuild(caps, { format: {}, layout, integrator: { nonFinite: 'zero', sampleClamp: 'indirect' }, minify: true, shortenNames: false } as never);
    expect(wf.shade.code).toMatch(/radiance \+= ptTame\(beta \* ptEscaped\(/);
    expect(wf.shade.code).toMatch(/radiance \+= ptTame\(beta \* mat\.emissionColor \* w,\s*depth,\s*path\)/);
    expect(wf.shade.code).toMatch(/ptwfShadowRay\[2u \* n \+ path\] = vec4u\(bitcast<vec3u>\(ptTame\(beta \* ld\.contrib,\s*vertex,\s*path\)\),\s*0u\)/);
    for (const k of ['shadow', 'intersect', 'camera'] as const) expect(wf[k].code).not.toContain('ptTame');
  });

  it('counters: the policy words are updated only with counters on', () => {
    const on = ptPolicyWgsl({ nonFinite: 'zero', sampleClamp: 'all', counters: true });
    expect(on).toContain(`ptCounters[pixel * PT_COUNTER_WORDS + ${PT_COUNTER.policy}u] += 1u`);
    expect(on).toContain(`+ ${PT_COUNTER.policy}u] += 65536u`);
    expect(ptPolicyWgsl({ nonFinite: 'zero', sampleClamp: 'all' })).not.toContain('ptCounters');
    expect(ptPolicyWgsl({})).toBe('');
    expect(mk({ nonFinite: 'zero', counters: true })).toContain('ptCounters');
    const raw = new Uint32Array(PT_COUNTER_WORDS * 2);
    raw[PT_COUNTER.policy] = 3 | (5 << 16);
    raw[PT_COUNTER_WORDS + PT_COUNTER.policy] = 1;
    const s = ptSummarizeCounters(raw, 2, 1, 4);
    expect(s.nonFinite).toBeCloseTo(4 / 8);
    expect(s.clamped).toBeCloseTo(5 / 8);
  });

  it('TS twin: drops non-finite as a whole, clamps luminance keeping hue, direct light is exempt from indirect', () => {
    const f = { nonFinite: 'zero' as const, sampleClamp: 'indirect' as const, sampleClampMax: 2 };
    expect(ptTameF32([1, NaN, 1], 0, f)).toEqual({ value: [0, 0, 0], zeroed: true, clamped: false });
    expect(ptTameF32([Infinity, 0, 0], 3, f).zeroed).toBe(true);
    expect(ptTameF32([1, NaN, 1], 0, { sampleClamp: 'indirect' }).zeroed).toBe(false);
    expect(ptTameF32([100, 100, 100], 0, f).clamped).toBe(false); // vertex 0: direct light, not clamped
    const c = ptTameF32([30, 10, 5], 1, f);
    expect(c.clamped).toBe(true);
    const lum = (v: number[]) => 0.2126 * (v[0] as number) + 0.7152 * (v[1] as number) + 0.0722 * (v[2] as number);
    expect(lum(c.value)).toBeCloseTo(2, 5);
    expect((c.value[0] as number) / (c.value[1] as number)).toBeCloseTo(3, 5); // hue kept
    expect(ptTameF32([100, 100, 100], 0, { sampleClamp: 'all', sampleClampMax: 2 }).clamped).toBe(true);
    expect(ptTameF32([0.5, 0.5, 0.5], 5, f)).toEqual({ value: [0.5, 0.5, 0.5], zeroed: false, clamped: false });
  });
});
