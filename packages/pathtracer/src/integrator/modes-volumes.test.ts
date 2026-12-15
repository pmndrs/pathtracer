import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptWavefrontBuild } from '../wavefront/wavefront.ts';
import { ptwfUnsupported } from '../wavefront/wavefront-wgsl.ts';
import type { PtVolumeOptions } from '../volume/volume.ts';
import { resolveIntegratorOptions } from './integrator-wgsl.ts';
import { ptMegakernelBuild } from './megakernel.ts';
import { PT_PREVIEW_WHITE_MEDIUM_CAP, ptApplyMediaDefaults, ptApplyMode, ptModeMaxVolumeDepth, ptModePreset } from './modes.ts';

// V5.3: what `mode: 'preview'` switches on for a scene with media, and that it never yields a refused combination.
const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const grid = { resolution: [8, 8, 8] as const, worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 };
const mats = [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }];
const med = { sigmaT: [1, 1, 1] as [number, number, number], albedo: [0.9, 0.9, 0.9] as [number, number, number], g: 0.3 };
const homog: PtVolumeOptions = { media: [med], materials: mats };
const gridded: PtVolumeOptions = { media: [{ ...med, grid }], materials: mats };
const height: PtVolumeOptions = { media: [{ ...med, height: { y0: 0, H: 1.5 } }], materials: mats };
const preview = (volumes: PtVolumeOptions, extra: object = {}, scheduler: 'megakernel' | 'wavefront' = 'megakernel') =>
  ptApplyMode({ mode: 'preview' as const, integrator: { volumes }, ...extra }, scheduler).integrator as { volumes: PtVolumeOptions; [k: string]: unknown };

describe('preview preset for media (V5.3)', () => {
  it('names the volume options and the scatter cap', () => {
    const p = ptModePreset('preview');
    expect(p.volumes).toMatchObject({ trRoulette: true, forcedNee: true, equiangular: true, separateDepth: true });
    expect(p.limits?.maxVolumeDepth).toBe(256);
    expect(ptModePreset('reference').volumes).toBeNull();
    expect(ptModePreset('reference').limits).toBeNull();
  });
  it('homogeneous medium: forced + equiangular + separate depth, no grid-only options', () => {
    const v = preview(homog).volumes;
    expect(v).toMatchObject({ forcedNee: true, equiangular: true, separateDepth: true });
    expect(v.trRoulette).toBeUndefined();
    expect(v.densityFilter).toBeUndefined();
    expect(() => resolveIntegratorOptions(preview(homog) as never)).not.toThrow();
    expect(ptMegakernelBuild(caps, { format: {}, layout, integrator: preview(homog) as never }).code.length).toBeGreaterThan(0);
  });
  it('grid medium: trRoulette, hardware filter only for r16 / r8 grids', () => {
    expect(preview(gridded).volumes).toMatchObject({ trRoulette: true, separateDepth: true });
    expect(preview(gridded).volumes.densityFilter).toBeUndefined();
    expect(preview(gridded, { volumeGrid: { format: 'r16float' } }).volumes.densityFilter).toBe('hardware');
    expect(preview(gridded, { volumeGrid: { format: 'r8unorm' } }).volumes.densityFilter).toBe('hardware');
    expect(preview(gridded, { volumeGrid: { format: 'r32float' } }).volumes.densityFilter).toBeUndefined();
    expect(preview(gridded).volumes.forcedNee).toBeUndefined();
  });
  it('never makes a refused combination', () => {
    // height fog refuses forced / equiangular
    expect(preview(height).volumes.forcedNee).toBeUndefined();
    expect(() => ptMegakernelBuild(caps, { format: {}, layout, integrator: preview(height) as never })).not.toThrow();
    // outputs refuse forced / equiangular and AOVs
    const out = preview({ ...homog, outputs: true });
    expect(out.volumes.forcedNee).toBeUndefined();
    expect(out.aovs).toBe(false);
    expect(() => ptMegakernelBuild(caps, { format: {}, layout, integrator: out as never })).not.toThrow();
    // nee off refuses forced
    const noNee = ptApplyMode({ mode: 'preview' as const, integrator: { volumes: homog, nee: false } }).integrator as { volumes: PtVolumeOptions };
    expect(noNee.volumes.forcedNee).toBeUndefined();
    // wavefront: forced / equiangular run there too (V741, defaults V802); the preset keeps the full material kernel
    const wf = preview(homog, {}, 'wavefront');
    expect(wf.volumes).toMatchObject({ forcedNee: true, equiangular: true });
    expect(wf.materialLod).toBe('full');
    expect(ptwfUnsupported(wf as never)).toBeNull();
    expect(() => ptWavefrontBuild(caps, { format: {}, layout, integrator: wf as never } as never)).not.toThrow();
  });
  // D40 / V744: grid media take forcedGrid (with forcedNee + equiangular) in preview only when the scene has point or spot lights.
  it('grid medium + point / spot lights: forcedGrid, forcedNee, equiangular on both schedulers; otherwise not', () => {
    const lit = (volumes: PtVolumeOptions, extra: object = {}, scheduler: 'megakernel' | 'wavefront' = 'megakernel') => preview(volumes, { integrator: { volumes, punctual: true }, ...extra }, scheduler);
    for (const sched of ['megakernel', 'wavefront'] as const) {
      const v = lit(gridded, {}, sched).volumes;
      expect(v, sched).toMatchObject({ forcedNee: true, equiangular: true, forcedGrid: true, trRoulette: true });
      expect(v.gridProposal).toBeUndefined();
      expect(ptwfUnsupported(lit(gridded, {}, sched) as never)).toBeNull();
    }
    expect(() => ptMegakernelBuild(caps, { format: {}, layout, integrator: lit(gridded) as never })).not.toThrow();
    expect(() => ptWavefrontBuild(caps, { format: {}, layout, integrator: lit(gridded, {}, 'wavefront') as never } as never)).not.toThrow();
    // no point / spot light: unchanged
    expect(preview(gridded).volumes.forcedGrid).toBeUndefined();
    expect(preview(gridded, { integrator: { volumes: gridded, punctual: false } }).volumes.forcedGrid).toBeUndefined();
    // reference mode never; height media, outputs, nee off, a caller's explicit value
    const ref = ptApplyMode({ mode: 'reference' as const, integrator: { volumes: gridded, punctual: true } }).integrator as { volumes: PtVolumeOptions };
    expect(ref.volumes.forcedGrid).toBeUndefined();
    expect(lit(height).volumes.forcedGrid).toBeUndefined();
    expect(lit({ ...gridded, outputs: true }).volumes.forcedGrid).toBeUndefined();
    expect(ptApplyMode({ mode: 'preview' as const, integrator: { volumes: gridded, punctual: true, nee: false } }).integrator).not.toMatchObject({ volumes: { forcedGrid: true } });
    expect(lit({ ...gridded, forcedGrid: false }).volumes.forcedGrid).toBe(false);
  });
  it('explicit caller values win, a scene without media and other modes are untouched', () => {
    expect(preview({ ...homog, forcedNee: false }).volumes.forcedNee).toBe(false);
    expect(preview({ ...homog, equiangular: false }).volumes.equiangular).toBe(false);
    expect(preview({ ...gridded, trRoulette: false }).volumes.trRoulette).toBe(false);
    const ref = ptApplyMode({ mode: 'reference' as const, integrator: { volumes: homog } }).integrator as { volumes: PtVolumeOptions };
    expect(ref.volumes).toEqual({ ...homog, forcedNee: true, equiangular: true }); // D38: the media default is mode independent
    const rt = ptApplyMode({ mode: 'realtime' as const, integrator: { volumes: homog } }).integrator as { volumes: PtVolumeOptions };
    expect(rt.volumes).toEqual(homog);
    expect(ptApplyMode({ mode: 'preview' as const, integrator: {} }).integrator).not.toHaveProperty('volumes');
  });
});

// V7.5: real-time frames of a media scene split the camera ray's single scattering off the denoised planes; the guides come from a guide ray.
describe('realtime preset frameMedia (V7.5)', () => {
  const rt = (integrator: object, scheduler: 'megakernel' | 'wavefront' = 'megakernel') => ptApplyMode({ mode: 'realtime' as const, integrator }, scheduler).integrator as Record<string, unknown>;
  it('is on for a media scene with frame outputs, and only then', () => {
    expect(rt({ volumes: homog }).frameMedia).toBe(true);
    expect(rt({}).frameMedia).toBeUndefined();
    expect(rt({ volumes: homog }, 'wavefront').frameMedia).toBe(false); // V830: the wavefront has none; the preset says so because the resolved default is on since V760
    expect(rt({}, 'wavefront').frameMedia).toBeUndefined();
    expect(rt({ volumes: { ...homog, outputs: true } }).frameMedia).toBeUndefined();
    expect(rt({ volumes: homog, frameEmission: 'none' }).frameMedia).toBeUndefined();
    expect(ptApplyMode({ mode: 'preview' as const, integrator: { volumes: homog } }).integrator).not.toHaveProperty('frameMedia');
  });
  it('an explicit caller value wins', () => {
    expect(rt({ volumes: homog, frameMedia: false }).frameMedia).toBe(false);
  });
  it('V760: frame + volumes turn frameMedia on in the resolved options unless the caller says otherwise', () => {
    const r = (o: object) => resolveIntegratorOptions(o as never).frameMedia;
    expect(r({ frame: true, volumes: homog })).toBe(true);
    expect(r({ frame: true, volumes: homog, frameMedia: false })).toBe(false);
    expect(r({ frame: true, volumes: homog, frameEmission: 'none' })).toBe(false);
    expect(r({ frame: true })).toBe(false);
    expect(r({ volumes: homog })).toBe(false);
  });
  it('V760: the default kernel of frame + volumes is the explicit frameMedia kernel, byte for byte; an explicit false is the old one', () => {
    const text = (integrator: object) => ptMegakernelBuild(caps, { format: {}, layout, integrator: { frame: true, volumes: homog, ...integrator, shortenNames: false } as never, shortenNames: false, minify: false } as never).code;
    expect(text({})).toBe(text({ frameMedia: true }));
    expect(text({ frameMedia: false })).not.toBe(text({}));
    expect(text({})).toContain('gRay');
  });
  it('the kernel compiles; the guide ray exists only with frameMedia, and the scatter point no longer sets the guides', () => {
    const build = (frameMedia: boolean) => ptMegakernelBuild(caps, { format: {}, layout, integrator: { ...(rt({ volumes: homog, frameMedia }) as object), shortenNames: false } as never, shortenNames: false, minify: false } as never).code;
    const on = build(true);
    const off = build(false);
    expect(on).toContain('gRay');
    expect(off).not.toContain('gRay');
    expect(on).toContain('gTrav');
    expect(off).toContain('fAlbedo = ptVolMedium(curMed).albedo');
    expect(on).not.toContain('fAlbedo = ptVolMedium(curMed).albedo');
    expect(on.match(/fSeen = true/g)?.length).toBe(2);
  });
});

// D38 (V720, issue #26): forced NEE + equiangular are the default for homogeneous media wherever the kernel takes them.
describe('homogeneous media default (D38)', () => {
  const dflt = (integrator: object, scheduler: 'megakernel' | 'wavefront' = 'megakernel') => ptApplyMode({ integrator }, scheduler).integrator as { volumes: PtVolumeOptions; [k: string]: unknown };
  it('turns forced + equiangular on for a homogeneous medium without any mode, marchSamples untouched', () => {
    const v = dflt({ volumes: homog }).volumes;
    expect(v).toMatchObject({ forcedNee: true, equiangular: true });
    expect(v.marchSamples).toBeUndefined();
    expect(() => resolveIntegratorOptions(dflt({ volumes: homog }) as never)).not.toThrow();
    expect(ptMegakernelBuild(caps, { format: {}, layout, integrator: dflt({ volumes: homog }) as never }).code.length).toBeGreaterThan(0);
  });
  it('the same text as asking for both explicitly', () => {
    const a = ptMegakernelBuild(caps, { format: {}, layout, integrator: dflt({ volumes: homog }) as never }).code;
    const b = ptMegakernelBuild(caps, { format: {}, layout, integrator: { volumes: { ...homog, forcedNee: true, equiangular: true } } }).code;
    expect(a).toBe(b);
  });
  it('a caller value always wins, and forcedNee false keeps equiangular off', () => {
    expect(dflt({ volumes: { ...homog, forcedNee: false, equiangular: false } }).volumes).toMatchObject({ forcedNee: false, equiangular: false });
    expect(dflt({ volumes: { ...homog, equiangular: false } }).volumes).toMatchObject({ forcedNee: true, equiangular: false });
    expect(dflt({ volumes: { ...homog, forcedNee: false } }).volumes).toMatchObject({ forcedNee: false });
    expect(dflt({ volumes: { ...homog, forcedNee: false } }).volumes.equiangular).toBeUndefined();
    const old = dflt({ volumes: { ...homog, forcedNee: false, equiangular: false } });
    expect(() => ptMegakernelBuild(caps, { format: {}, layout, integrator: old as never })).not.toThrow();
  });
  it('stays off where the kernel refuses or the pair is unchecked', () => {
    const none = (integrator: object, scheduler: 'megakernel' | 'wavefront' = 'megakernel') => {
      const v = dflt(integrator, scheduler).volumes;
      expect(v.forcedNee).toBeUndefined();
      expect(v.equiangular).toBeUndefined();
    };
    // V802: the wavefront gets the defaults wherever it runs them (V741); what it refuses stays off, so nothing that runs today starts to throw
    expect(dflt({ volumes: homog }, 'wavefront').volumes).toMatchObject({ forcedNee: true, equiangular: true });
    expect(ptwfUnsupported(dflt({ volumes: homog }, 'wavefront') as never)).toBeNull();
    expect(dflt({ volumes: { ...homog, forcedNee: false } }, 'wavefront').volumes.equiangular).toBeUndefined(); // an explicit false wins
    none({ volumes: homog, sampler: 'bluenoise' }, 'wavefront'); // the intersect kernel has no blue-noise binding
    for (const extra of [{ frame: true }, { spectral: true }, { volumes: { ...homog, outputs: true } }]) none({ volumes: homog, ...extra }, 'wavefront');
    none({ volumes: gridded }); // grid-only scene (forcedGrid is its own decision, #16)
    none({ volumes: height });
    none({ volumes: { ...homog, outputs: true } });
    none({ volumes: homog, nee: false });
    none({ volumes: homog, frame: true });
    none({ volumes: homog, spectral: true });
    none({ volumes: { ...homog, mediumStack: true } });
  });
  it('a homogeneous medium next to a grid medium gets it (the forced estimate runs on the homogeneous segments)', () => {
    const mixed: PtVolumeOptions = { media: [med, { ...med, grid }], materials: mats };
    expect(dflt({ volumes: mixed }).volumes).toMatchObject({ forcedNee: true, equiangular: true });
    expect(() => ptMegakernelBuild(caps, { format: {}, layout, integrator: dflt({ volumes: mixed }) as never })).not.toThrow();
  });
  it('returns the same object when nothing changes, and a scene without media is untouched', () => {
    const o = { integrator: { volumes: { ...homog, forcedNee: false, equiangular: false } } };
    expect(ptApplyMediaDefaults(o)).toBe(o);
    const plain = { integrator: { nee: true } };
    expect(ptApplyMode(plain)).toBe(plain);
  });
});

// D38 / #15: white media (every channel albedo >= 0.999) take PT_PREVIEW_WHITE_MEDIUM_CAP (256 until the quiet pass times 1024).
describe('preview scatter cap by albedo (D38)', () => {
  const sep = (albedo: [number, number, number]): PtVolumeOptions => ({ media: [{ ...med, albedo }], materials: mats, separateDepth: true });
  it('256 by default, PT_PREVIEW_WHITE_MEDIUM_CAP when every medium is white', () => {
    expect(ptModeMaxVolumeDepth('preview', sep([0.9, 0.9, 0.9]))).toBe(256);
    expect(ptModeMaxVolumeDepth('preview', sep([0.99, 0.99, 0.99]))).toBe(256);
    expect(ptModeMaxVolumeDepth('preview', sep([1, 1, 1]))).toBe(PT_PREVIEW_WHITE_MEDIUM_CAP);
    expect(ptModeMaxVolumeDepth('preview', sep([0.999, 1, 1]))).toBe(PT_PREVIEW_WHITE_MEDIUM_CAP);
    expect(ptModeMaxVolumeDepth('preview', sep([1, 1, 0.99]))).toBe(256);
    expect(ptModeMaxVolumeDepth('preview', { ...sep([1, 1, 1]), media: [{ ...med, albedo: [1, 1, 1] }, { ...med, albedo: [0.5, 1, 1] }] })).toBe(256);
  });
  it('no cap outside preview or without separateDepth', () => {
    expect(ptModeMaxVolumeDepth('reference', sep([1, 1, 1]))).toBeUndefined();
    expect(ptModeMaxVolumeDepth('realtime', sep([1, 1, 1]))).toBeUndefined();
    expect(ptModeMaxVolumeDepth(undefined, sep([1, 1, 1]))).toBeUndefined();
    expect(ptModeMaxVolumeDepth('preview', { ...sep([1, 1, 1]), separateDepth: false })).toBe(256);
  });
});
