import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptMegakernelBuild } from '../integrator/megakernel.ts';
import type { PtVolumeOptions } from '../volume/volume.ts';
import { PTWF_EXTRA_KERNELS, PTWF_KERNELS, ptWavefrontBuild, ptWavefrontKernelBytes } from './wavefront.ts';
import { ptwfUnsupported } from './wavefront-wgsl.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const texLayout = { normals: true, uvs: true, positions: true };
const bucket = { width: 256, height: 256, colorSpace: 'srgb' as const, wrap: 'repeat' as const, layers: 2, mipLevels: 9 };
const feat = { mix: true, thin: true, layered: true, medium: true };
const volHomog = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] } as PtVolumeOptions;
const volGrid = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3, grid: { resolution: [8, 8, 8], worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 } }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] } as PtVolumeOptions;

const variants: Record<string, Parameters<typeof ptWavefrontBuild>[1]> = {
  plain: { format: {}, layout },
  env: { format: {}, layout, integrator: { envMap: true, envSampling: 'importance' } },
  pcg: { format: {}, layout, integrator: { sampler: 'pcg', nee: false } },
  tex: { format: {}, layout: texLayout, textures: { buckets: [bucket] } },
  'pbr-albedo': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo' } } } } as never,
  'pbr-stochastic': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'stochastic', maxDepth: 64 } } } } as never,
  refill: { format: {}, layout, refill: true },
  'refill-batch-layers': { format: {}, layout, refill: 'batch', layers: 2 },
  'refill-layers-env': { format: {}, layout, integrator: { envMap: true, envSampling: 'importance' }, refill: true, layers: 4 },
  'refill-tex': { format: {}, layout: texLayout, textures: { buckets: [bucket] }, refill: true, layers: 2 },
  'refill-pbr-stochastic': { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'stochastic', maxDepth: 64 } } }, refill: true } as never,
  'subgroup-appends': { format: {}, layout, appends: 'subgroup' },
  'subgroup-refill-tex': { format: {}, layout: texLayout, textures: { buckets: [bucket] }, refill: true, layers: 2, appends: 'subgroup' },
  'sort-both': { format: {}, layout, sort: 'both' },
  'ordered-sort-sg': { format: {}, layout, refill: 'ordered', layers: 2, sort: 'both', appends: 'subgroup' },
  // P4.1b / P4.2a: real-time frames, blue noise, ReSTIR DI on the plain scheduler
  'frame-bluenoise': { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise' } },
  'frame-tex': { format: {}, layout: texLayout, textures: { buckets: [bucket] }, integrator: { frame: true } },
  'restir': { format: {}, layout, integrator: { restir: { bias: 'unbiased' } } },
  'restir-frame-pbr': { format: {}, layout, integrator: { frame: true, restir: {}, materials: { features: { mix: true, thin: true, layered: true, medium: true }, layered: { layering: 'albedo' } } } } as never,
  'pbr-fuzz': { format: {}, layout, integrator: { materials: { features: { ...feat, fuzz: true }, layered: { layering: 'albedo' } } } } as never,
  // P5 follow-up (V270): media and spectral transport on the wavefront
  'vol-homogeneous': { format: {}, layout, integrator: { volumes: volHomog } },
  'vol-ratio': { format: {}, layout, integrator: { volumes: { ...volHomog, shadowTracking: 'ratio' } } },
  'vol-grid-brick': { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick' } } },
  'vol-tex-refill': { format: {}, layout: texLayout, textures: { buckets: [bucket] }, integrator: { volumes: volHomog }, refill: 'ordered', layers: 2, appends: 'subgroup' },
  spectral: { format: {}, layout, integrator: { spectral: true } },
  // V741: the forced / equiangular in-scatter estimate (V4.2 / V4.1 / V7.1) and its grid forms (V4.4 / V740) inside the intersect kernel
  'vol-forced': { format: {}, layout, integrator: { volumes: { ...volHomog, forcedNee: true } } },
  'vol-equi-march-refill': { format: {}, layout, integrator: { volumes: { ...volHomog, equiangular: true, marchSamples: 4 } }, refill: 'ordered', layers: 2 },
  'vol-forced-grid': { format: {}, layout, integrator: { volumes: { ...volGrid, forcedNee: true, forcedGrid: true } } },
  'vol-equi-grid-density': { format: {}, layout, integrator: { volumes: { ...volGrid, equiangular: true, forcedGrid: true, gridProposal: 'density' } }, refill: true, appends: 'subgroup' },
  'vol-equi-grid-brick': { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick', equiangular: true, forcedGrid: true } } },
  // P3.5: tile / slab mode
  tiles: { format: {}, layout, tiles: true },
  'tiles-tex-vol-bn': { format: {}, layout: texLayout, textures: { buckets: [bucket] }, integrator: { volumes: volHomog, sampler: 'bluenoise' }, tiles: { rows: 64 } },
  'spectral-tex-env-refill': { format: {}, layout: texLayout, textures: { buckets: [bucket] }, integrator: { spectral: true, envMap: true, envSampling: 'importance' }, refill: 'batch' },
  'spectral-pbr-albedo': { format: {}, layout, integrator: { spectral: true, materials: { features: feat, layered: { layering: 'albedo' } } } } as never,
};

describe('wavefront WGSL (P3.1)', () => {
  for (const [name, options] of Object.entries(variants)) {
    it(`${name}: every kernel is under the 50 KB budget (D26), names its entry point and has no leftover directives`, () => {
      const build = ptWavefrontBuild(caps, options);
      const bytes = ptWavefrontKernelBytes(build);
      const entries = { camera: 'ptwfCamera', intersect: 'ptwfIntersect', shade: 'ptwfShade', shadow: 'ptwfShadow', args: 'ptwfArgsMain' } as const;
      for (const k of PTWF_KERNELS) {
        expect(bytes[k], `${name} ${k}`).toBeLessThan(50_000);
        expect(build[k].code).toContain(entries[k]);
        expect(build[k].code).not.toMatch(/^#/m);
      }
    });
  }

  it('tile mode (P3.5) reads the slab row and the film height from the params record; without it the text has neither', () => {
    const raw = { prune: false, shortenNames: false, minify: false };
    const off = ptWavefrontBuild(caps, { ...variants.plain!, ...raw });
    const on = ptWavefrontBuild(caps, { ...variants.plain!, tiles: true, ...raw });
    for (const k of ['camera', 'shade'] as const) {
      expect(off[k].code).not.toContain('ptParams.origin.w');
      expect(on[k].code, k).toContain('u32(ptParams.origin.w)');
    }
    expect(on.camera.code).toContain('ptParams.right.w');
    expect(off.camera.code).not.toContain('ptParams.right.w');
    // the untiled kernels are the same text whether or not the option exists in the config object
    expect(ptWavefrontBuild(caps, { ...variants.plain!, tiles: false, ...raw }).camera.code).toBe(off.camera.code);
  });

  it('tile mode refuses what is indexed by the film pixel or lives in the accumulator tail, and refill / layers', () => {
    const tiled = { ...variants.plain!, tiles: true };
    expect(() => ptWavefrontBuild(caps, { ...tiled, refill: true })).toThrow(/tiles needs the plain scheduler/);
    // V650: aovs / counters / hooks are slab-aware now (the accumulator is slab-major, the counters bind their rows, a hook gets the film pixel)
    expect(() => ptWavefrontBuild(caps, { ...tiled, integrator: { aovs: true, counters: true } })).not.toThrow();
    expect(() => ptWavefrontBuild(caps, { ...tiled, integrator: { frame: true } })).toThrow(/integrator.frame/);
    expect(() => ptWavefrontBuild(caps, { ...tiled, integrator: { primary: 'vbuffer' } })).toThrow(/vbuffer/);
  });

  it('hooks see the FILM pixel with layers > 1 and in slab mode (V650); without either the text is the old one', () => {
    const hooks = { wgsl: 'fn ptOnVertex(v: PtPathVertex) -> u32 { return PT_HOOK_CONTINUE; }' };
    const raw = { prune: false, shortenNames: false, minify: false };
    const base = { ...variants.plain!, integrator: { ...variants.plain!.integrator, hooks }, ...raw };
    const plain = ptWavefrontBuild(caps, base).shade.code;
    const layered = ptWavefrontBuild(caps, { ...base, refill: 'inline', layers: 4 }).shade.code;
    const slab = ptWavefrontBuild(caps, { ...base, tiles: true }).shade.code;
    const refill1 = ptWavefrontBuild(caps, { ...base, refill: 'inline' }).shade.code;
    expect(layered).toContain('ptHookUpdateFlag(pixel % dims.x, pixel / dims.x, sampleIndex)');
    expect(slab).toContain('(path + u32(ptParams.origin.w) * dims.x)');
    expect(slab).toContain('(path / dims.x + u32(ptParams.origin.w))');
    expect(plain).toContain('ptHookUpdateFlag(path % dims.x, path / dims.x, sampleIndex)');
    expect(refill1).toContain('ptHookUpdateFlag(path % dims.x, path / dims.x, sampleIndex)'); // one layer: slot = pixel, text unchanged
  });

  it('the shade kernel is smaller than the megakernel (no walk code), intersect and shadow are walk only', () => {
    const wf = ptWavefrontKernelBytes(ptWavefrontBuild(caps, variants.plain!));
    const mk = ptMegakernelBuild(caps, variants.plain!).code.length;
    expect(wf.shade).toBeLessThan(mk);
    expect(wf.intersect).toBeLessThan(wf.shade);
    expect(wf.args).toBeLessThan(2000);
  });

  it('only the kernels that use a binding declare it (args: params + counters + args)', () => {
    const b = ptWavefrontBuild(caps, { ...variants.plain!, prune: false, shortenNames: false, minify: false });
    expect(b.args.code).toContain('@group(3) @binding(0)');
    expect(b.args.code).not.toContain('@group(0)');
    expect(b.args.code).not.toContain('ptwfHit');
    expect(b.camera.code).not.toContain('@group(0)');
    expect(b.shade.code).toContain('@group(1)');
    expect(b.shade.code).not.toContain('@group(0)'); // no walk bindings: a declared binding must be in the kernel's layout
    expect(b.intersect.code).toContain('@group(0)');
    expect(b.shadow.code).toContain('@group(0)');
    expect(b.intersect.code).not.toContain('@group(1)');
  });

  it('refill kernels: the shade kernel restarts a slot inline, the plain kernels do not; layers need refill', () => {
    const plain = ptWavefrontBuild(caps, { ...variants.plain!, prune: false, shortenNames: false, minify: false });
    const refill = ptWavefrontBuild(caps, { ...variants.refill!, layers: 3, prune: false, shortenNames: false, minify: false });
    expect(plain.shade.code).not.toContain('ptwfRestart');
    expect(refill.shade.code).toContain('ptwfRestart');
    expect(refill.shade.code).toContain('const PTWF_LAYERS: u32 = 3u;');
    expect(refill.camera.code).toContain('@group(2) @binding(5)'); // the start pass appends to the queue
    expect(plain.camera.code).not.toContain('@group(2) @binding(5)');
    expect(refill.args.code).toContain('iter >= 2u');
    expect(plain.args.code).toContain('iter == PTWF_INIT');
    const batch = ptWavefrontBuild(caps, { ...variants.plain!, refill: 'batch', refillThreshold: 0.5, prune: false, shortenNames: false, minify: false });
    expect(batch.args.code).toContain('* 0.5)'); // threshold of the refill decision
    expect(batch.args.code).toContain('ptwfArgs[8]'); // refill grid
    expect(refill.args.code).not.toContain('ptwfArgs[8]');
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, layers: 2 })).toThrow(/layers > 1 needs refill/);
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, refill: true, layers: 0 })).toThrow(RangeError);
  });

  it('alpha MASK: cutout loop in intersect, masked shadow loop, policies drop them', () => {
    const tex = { format: {}, layout: texLayout, textures: { buckets: [bucket] }, prune: false, shortenNames: false, minify: false };
    const exact = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true } });
    expect(exact.intersect.code).toContain('PT_MASK_SKIPS');
    expect(exact.intersect.code).toContain('@group(1) @binding(0)'); // scene copy bound for the cutout test
    expect(exact.intersect.code).not.toContain('st.depth > 0u');
    expect(exact.shadow.code).toContain('ptVisibleMasked(RtRay(');
    expect(exact.shade.code).toContain('h1.w != 0u');
    const shadow = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, alphaPolicy: 'opaqueShadow' } });
    expect(shadow.shadow.code).not.toContain('ptVisibleMasked');
    expect(shadow.shadow.code).not.toContain('@group(1)');
    expect(shadow.intersect.code).toContain('PT_MASK_SKIPS');
    const indirect = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, alphaPolicy: 'opaqueIndirect' } });
    expect(indirect.intersect.code).toContain('st.depth > 0u');
    expect(indirect.shadow.code).toContain('ptVisibleMasked(RtRay(');
    // the policy means nothing without alphaMask: kernels are the plain textured ones
    expect(ptWavefrontBuild(caps, { ...tex, integrator: { alphaPolicy: 'opaqueSecondary' } }).intersect.code).toBe(ptWavefrontBuild(caps, tex).intersect.code);
    // R2b alpha shadow modes: the shadow kernel weights the contribution; the scene copy is bound only where the mode fetches textures
    const roulette = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, alphaShadow: 'roulette' } });
    expect(roulette.shadow.code).toContain('fn ptShadowWeight(');
    expect(roulette.shadow.code).toContain('@group(1) @binding(0)');
    expect(roulette.shadow.code).toContain('ptVisibleMasked(');
    expect(roulette.shadow.code).toContain('ptwfF3(r2) * vis');
    expect(roulette.intersect.code).toBe(exact.intersect.code); // the indirect side is the policy's (exact)
    const coverage = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, alphaShadow: 'coverage', alphaCoverage: [1, 0.5] } });
    expect(coverage.shadow.code).toContain('PT_ALPHA_COVERAGE');
    expect(coverage.shadow.code).not.toContain('@group(1)'); // walk only
    const classified = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, alphaShadow: 'classified' } });
    expect(classified.shadow.code).toContain('@group(1) @binding(0)');
    expect(ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, alphaShadow: 'policy' } }).shadow.code).toBe(exact.shadow.code);
    expect(ptwfUnsupported({ alphaMask: true, textures: true })).toBeNull();
    // P5.4b: an explicit cutoutLod 'primary' with cone MASK is megakernel only (the intersect kernel decides cutouts)
    expect(ptwfUnsupported({ alphaMask: true, textures: true, textureLod: 'cone' })).toBeNull();
    expect(ptwfUnsupported({ alphaMask: true, textures: true, textureLod: 'cone', cutoutLod: 'primary' })).toMatch(/cutoutLod/);
    expect(ptwfUnsupported({ alphaMask: true, textures: true, cutoutLod: 'primary' })).toBeNull();
    // R4: counters with alpha MASK are supported: the intersect kernel counts camera / bounce pass-throughs, the shadow kernel the shadow rays' (both bind the counters, 8); shade is unchanged
    expect(ptwfUnsupported({ alphaMask: true, textures: true, counters: true })).toBeNull();
    const counted = ptWavefrontBuild(caps, { ...tex, integrator: { alphaMask: true, counters: true } });
    expect(counted.intersect.code).toMatch(/@group\(2\)\s*@binding\(8\)/);
    expect(counted.intersect.code).toMatch(/ptCountAlpha\(/);
    expect(counted.shadow.code).toMatch(/@group\(2\)\s*@binding\(8\)/);
    expect(counted.shadow.code).toMatch(/ptCountAlpha\(/);
    expect(exact.intersect.code).not.toMatch(/ptCountAlpha|ptCounters/);
    expect(exact.shadow.code).not.toMatch(/ptCountAlpha|ptCounters/);
  });

  it('R4 countWalk: intersect and shadow bind the counters and flush the walk counts; shade (no walk) does not; off = no trace of it', () => {
    const readable = { shortenNames: false, minify: false, format: { nodeFormat: 'quantized' as const } }; // bvh's counted walk is binary only (D42). pruned: shade never calls the counted walk, so its text equals the counters-only one
    const plain = ptWavefrontBuild(caps, { ...variants.plain!, ...readable });
    const walk = ptWavefrontBuild(caps, { ...variants.plain!, ...readable, integrator: { counters: true, countWalk: true } });
    const countersOnly = ptWavefrontBuild(caps, { ...variants.plain!, ...readable, integrator: { counters: true } });
    for (const k of ['intersect', 'shadow'] as const) {
      expect(walk[k].code).toMatch(/bvhTraceClosestCounted|bvhTraceAnyCounted/);
      expect(walk[k].code).toMatch(/@group\(2\)\s*@binding\(8\)/);
      expect(walk[k].code).toMatch(/ptCountWalk\(/);
      expect(plain[k].code).not.toMatch(/Counted|rtWalk|ptCountWalk/);
      expect(countersOnly[k].code).not.toMatch(/Counted|rtWalk|ptCountWalk/); // counters alone leave the walk kernels untouched
    }
    expect(walk.shade.code).not.toMatch(/ptCountWalk/);
    expect(walk.shade.code).toBe(countersOnly.shade.code);
  });

  it('alpha MASK without textures and alpha BLEND (S12): the cutout loop reads no texture; blend adds the stochastic pass-through', () => {
    const plain = { format: {}, layout: texLayout, prune: false, shortenNames: false, minify: false };
    const mask = ptWavefrontBuild(caps, { ...plain, integrator: { alphaMask: true } });
    expect(mask.intersect.code).toContain('PT_MASK_SKIPS');
    expect(mask.intersect.code).not.toMatch(/rtApplyMaterialTextures|\bconeW\b|ptBlend/);
    expect(mask.shadow.code).toContain('return m.alphaMode == RT_ALPHA_MASK && m.opacity < m.alphaCutoff;');
    const blend = ptWavefrontBuild(caps, { ...plain, integrator: { alphaBlend: true } });
    expect(blend.intersect.code).toContain('m.alphaMode == RT_ALPHA_BLEND && ptBlendRand(vec2u(path % ptParams.dims.x, path / ptParams.dims.x), ptParams.dims.z, ptParams.dims.w, st.depth * 65u + skips) >= a.opacity');
    expect(blend.shadow.code).toContain('ptBlendRay(ray) >= a.opacity');
    const refill = ptWavefrontBuild(caps, { ...plain, refill: 'batch', integrator: { alphaBlend: true } });
    expect(refill.intersect.code).toContain('bitcast<u32>(st.origin.x)');
    expect(ptwfUnsupported({ alphaBlend: true })).toBeNull();
  });

  it('the shade kernel carries the same estimator constants and sampler pairs as the megakernel', () => {
    const wf = ptWavefrontBuild(caps, { ...variants.plain!, prune: false, shortenNames: false, minify: false }).shade.code;
    const mk = ptMegakernelBuild(caps, { ...variants.plain!, prune: false, shortenNames: false, minify: false }).code;
    for (const line of ['const PT_FLOAT_SCALE: f32 = 0.0000152587890625;', 'const PT_NEE: bool = true;', 'fn ptMis(pThis: f32, pOther: f32) -> f32 {', 'fn ptEscaped(dir: vec3f, direct: bool, prevPdf: f32) -> vec3f {']) {
      expect(mk).toContain(line);
      expect(wf).toContain(line);
    }
    for (const call of ['ptVertexPair(vertex, PT_SLOT_BSDF_DIRECTION)', 'ptVertexPair(vertex, PT_SLOT_SELECT_COMPONENT)', 'ptVertexPair(vertex, PT_SLOT_RR)', 'ptVertexPair(vertex, PT_SLOT_LIGHT_POINT)']) {
      expect(mk).toContain(call);
      expect(wf).toContain(call);
    }
    // the NEE sampler's light-sampling body up to the visibility test is the megakernel's text, line for line
    const body = (code: string, start: string, end: string) => code.slice(code.indexOf(start), code.indexOf(end)).split('\n').slice(1).join('\n');
    const a = body(mk, 'fn ptSampleLd(', 'let pl = pick.pmf');
    const b = body(wf, 'fn ptwfSampleLd(', 'let pl = pick.pmf');
    const norm = (t: string) => t.replace(/if \(!(ptVisibleMasked|rtVisible)\(ray, RT_MASK_ALL\)\) \{\s*return vec3f\(0\.0\);\s*\}\s*/, '').replace(/return vec3f\(0\.0\);/g, 'return none;').replace(/let none = [^\n]*\n/, '').split('\n').map((l) => l.trim()).filter(Boolean).join('\n');
    expect(norm(b)).toBe(norm(a));
  });

  it('P3.3 subgroup appends: one ballot-free atomic per subgroup, appends in uniform flow after the shade body; off = the old text', () => {
    const raw = { prune: false, shortenNames: false, minify: false };
    const atomic = ptWavefrontBuild(caps, { ...variants.plain!, ...raw });
    const sg = ptWavefrontBuild(caps, { ...variants.plain!, appends: 'subgroup', ...raw });
    expect(atomic.shade.code).not.toContain('subgroupAdd');
    expect(atomic.shade.code).not.toContain('ptwfAppend');
    expect(sg.shade.code).toContain('subgroupExclusiveAdd');
    expect(sg.shade.code).toContain('subgroupBroadcastFirst');
    // the entry point has no early return (a ballot after a non-uniform return is rejected): the shade body is guarded by `go`
    const entry = sg.shade.code.slice(sg.shade.code.indexOf('fn ptwfShade('));
    expect(entry).not.toMatch(/\breturn;/);
    expect(entry.indexOf('ptwfShadePath(path)')).toBeLessThan(entry.indexOf('ptwfAppend('));
    // an explicit 'atomic' and the default are the same kernels; the other kernels never change
    for (const k of PTWF_KERNELS) expect(ptWavefrontBuild(caps, { ...variants.plain!, appends: 'atomic', ...raw })[k].code).toBe(atomic[k].code);
    for (const k of ['camera', 'intersect', 'shadow', 'args'] as const) expect(sg[k].code).toBe(atomic[k].code);
    // the feature is required for 'subgroup'; 'auto' falls back
    const noSg = buildCaps({ features: new Set(['timestamp-query']), limits: {} }, new Set());
    expect(() => ptWavefrontBuild(noSg, { ...variants.plain!, appends: 'subgroup' })).toThrow(/subgroups/);
    expect(ptWavefrontBuild(noSg, { ...variants.plain!, appends: 'auto', ...raw }).shade.code).toBe(ptWavefrontBuild(noSg, { ...variants.plain!, ...raw }).shade.code);
    expect(ptWavefrontBuild(caps, { ...variants.plain!, appends: 'auto', ...raw }).shade.code).toBe(sg.shade.code);
    // a restart (inline refill) sets the flag instead of appending
    const refill = ptWavefrontBuild(caps, { ...variants.plain!, refill: true, appends: 'subgroup', ...raw });
    expect(refill.shade.code).toContain('ptwfWantNext = true;');
    const restart = (code: string): string => code.slice(code.indexOf('fn ptwfRestart('), code.indexOf('fn ptwfShadePath('));
    expect(restart(refill.shade.code)).not.toContain('atomicAdd');
  });

  it('P3.4 block sorts and P3.10 ordered restart build their own kernels only when asked, from the same params and queue bindings', () => {
    const raw = { prune: false, shortenNames: false, minify: false };
    const off = ptWavefrontBuild(caps, { ...variants.plain!, ...raw });
    for (const k of PTWF_EXTRA_KERNELS) expect(off[k]).toBeUndefined();
    const sorted = ptWavefrontBuild(caps, { ...variants.plain!, sort: 'material', ...raw });
    expect(sorted.sortHit?.code).toContain('ptwfHit[path]');
    expect(sorted.sortRay).toBeUndefined();
    expect(sorted.sortHit?.code).toContain('workgroupBarrier()');
    expect(sorted.shade.code).toBe(off.shade.code); // sorting only reorders the queue: no other kernel changes
    const oct = ptWavefrontBuild(caps, { ...variants.plain!, sort: 'octant', ...raw });
    expect(oct.sortRay?.code).toContain('ptwfState[n + path]');
    expect(oct.sortHit).toBeUndefined();
    const ordered = ptWavefrontBuild(caps, { ...variants.plain!, refill: 'ordered', ...raw });
    expect(ordered.primary?.code).toContain('0xffffffffu');
    expect(ordered.shade.code).toContain('ptwfState[path].w = 0xffffffffu;');
    expect(ordered.shade.code.slice(ordered.shade.code.indexOf('fn ptwfRestart('), ordered.shade.code.indexOf('fn ptwfShadePath('))).not.toContain('atomicAdd'); // the restart only flags the slot; the primary kernel appends
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, sort: 'bogus' as never })).toThrow(RangeError);
    const bytes = ptWavefrontKernelBytes(ptWavefrontBuild(caps, { ...variants.plain!, refill: 'ordered', sort: 'both' }));
    expect(bytes.sortHit).toBeLessThan(3000);
    expect(bytes.primary).toBeLessThan(3000);
  });

  it("V660 refill 'primary': a separate primary-ray queue; every other kernel text keeps its queue selection", () => {
    const raw = { prune: false, shortenNames: false, minify: false };
    const ordered = ptWavefrontBuild(caps, { ...variants.plain!, refill: 'ordered', ...raw });
    const primary = ptWavefrontBuild(caps, { ...variants.plain!, refill: 'primary', ...raw });
    // off: the intersect / shade text reads Q[iter & 1] only
    for (const k of ['intersect', 'shade'] as const) expect(ordered[k].code).not.toContain('qc');
    for (const k of ['intersect', 'shade'] as const) expect(primary[k].code).toContain('let pq = (iter >> 2u) & 1u;');
    expect(primary.shade.code).toContain('ptwfQueue[qr * n + slot]');
    expect(primary.shade.code).toContain('atomicLoad(&ptwfCount[qc])');
    expect(primary.primary?.code).toContain('ptwfCount[5u + ((ptParams.limits.w + 1u) & 1u)]');
    expect(primary.primary?.code).toContain('let nq = 3u + ((ptParams.limits.w + 1u) & 1u);');
    expect(primary.args.code).toContain('atomicStore(&ptwfCount[5u + cur], 0u);');
    expect(ordered.args.code).not.toContain('5u + cur');
    // the restart is the ordered one (flag, no atomicAdd)
    expect(primary.shade.code).toContain('ptwfState[path].w = 0xffffffffu;');
    // the camera and shadow kernels are untouched
    expect(primary.camera.code).toBe(ordered.camera.code);
    expect(primary.shadow.code).toBe(ordered.shadow.code);
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, refill: 'primary', sort: 'both' })).toThrow(/sort/);
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, refill: 'primary', integrator: { materialLod: 'secondary' } as never })).toThrow(/materialLod/);
    // subgroup appends read the same queue selection
    const sg = ptWavefrontBuild(caps, { ...variants.plain!, refill: 'primary', appends: 'subgroup', ...raw });
    expect(sg.shade.code).toContain('ptwfQueue[qr * n + slot]');
  });

  it('R1b: materialLod secondary with refill gates each shade kernel on the path depth class', () => {
    const lodOptions = { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo' } }, materialLod: 'secondary', materialLodDepth: 2 }, prune: false, shortenNames: false, minify: false } as never;
    const plain = ptWavefrontBuild(caps, lodOptions);
    expect(plain.shade.code).not.toContain('>= 2u) {\n        return;');
    const refill = ptWavefrontBuild(caps, { ...(lodOptions as object), refill: true } as never);
    expect(refill.shadeSecondary).toBeDefined();
    expect(refill.shade.code).toMatch(/\(ptwfState\[2u \* n \+ path\]\.w & 0x1fffffffu\) >= 2u\) \{\s*return;/);
    expect((refill.shadeSecondary as { code: string }).code).toMatch(/\(ptwfState\[2u \* n \+ path\]\.w & 0x1fffffffu\) < 2u\) \{\s*return;/);
  });

  it('ReSTIR DI on the wavefront (P4.2a): the shade kernel reads the final reservoir at vertex 0 and queues its shadow ray; refill and what it cannot do throw', () => {
    const wf = ptWavefrontBuild(caps, { ...variants.restir!, prune: false, shortenNames: false, minify: false });
    expect(wf.shade.code).toContain('@group(2) @binding(11) var<storage, read> ptRestirRes: array<vec4u>;');
    expect(wf.shade.code).toContain('fn ptwfRestirLd(');
    expect(wf.shade.code).toContain('ptRestirRes[bitcast<u32>(ptParams.up.w) + pxIndex]'); // the final region rides in an unused params lane (limits.w is the iteration)
    expect(wf.shade.code).toContain('if (vertex == 0u) {\n            ld = ptwfRestirLd(');
    expect(wf.shade.code).toContain('prevPdf = select(s.pdf, 0.0, vertex == 0u);'); // the BSDF ray after the first vertex gets no MIS weight, as in the megakernel
    for (const k of ['camera', 'intersect', 'shadow', 'args'] as const) expect(wf[k].code).not.toContain('ptRestirRes');
    // the megakernel's reservoir shade reads the same words the same way
    const mk = ptMegakernelBuild(caps, { ...variants.restir!, prune: false, shortenNames: false, minify: false }).code;
    expect(mk).toContain('let rw = bitcast<f32>(r.z);');
    expect(wf.shade.code).toContain('let rw = bitcast<f32>(r.z);');
    expect(ptWavefrontBuild(caps, variants.plain!).shade.code).not.toContain('ptRestirRes');
    expect(() => ptWavefrontBuild(caps, { ...variants.restir!, refill: true })).toThrow(/plain scheduler/);
    expect(() => ptWavefrontBuild(caps, { ...variants.restir!, integrator: { restir: { sharedHit: true } } })).toThrow(/sharedHit/);
    expect(() => ptWavefrontBuild(caps, { ...variants['frame-tex']!, integrator: { restir: {}, alphaMask: true } })).toThrow(/alpha MASK/);
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, integrator: { restir: {}, nee: false } })).toThrow(/nee/);
  });

  it('ReSTIR GI on the wavefront (P5): the shade kernel adds the final GI reservoir at the first non-delta vertex and ends the path; only shade binds it', () => {
    const gi = { format: {}, layout, integrator: { restir: { gi: {} } } } as never;
    const wf = ptWavefrontBuild(caps, { ...(gi as object), prune: false, shortenNames: false, minify: false } as never);
    expect(wf.shade.code).toContain('@group(2) @binding(19) var<storage, read> ptRestirGiRes: array<vec4u>;');
    expect(wf.shade.code).toContain('let i = (bitcast<u32>(ptParams.up.w) + pxIndex)');
    expect(wf.shade.code).toMatch(/if \(vertex == 0u && !ptBsdfIsDelta\(bp\)\) \{[^}]*ptRestirGiLi\(surf\.position, frame, wo, bp, path\)/);
    for (const k of ['camera', 'intersect', 'shadow', 'args'] as const) expect(wf[k].code).not.toContain('ptRestirGiRes');
    expect(ptWavefrontBuild(caps, variants.restir!).shade.code).not.toContain('ptRestirGiRes');
    const frame = ptWavefrontBuild(caps, { format: {}, layout, integrator: { frame: true, sampler: 'bluenoise', restir: { gi: {} } }, prune: false, shortenNames: false, minify: false } as never);
    expect(frame.shade.code.replace(/\s+/g, '')).toContain('ptFrameBounce(path,n,ptGiDist)'.replace(/\s+/g, ''));
    expect(() => ptWavefrontBuild(caps, { ...(gi as object), refill: true } as never)).toThrow(/plain scheduler/);
    // textures are supported (P5.4: the passes decode x2 with a ray cone); alpha MASK stays refused on the wavefront, as for DI
    expect(() => ptWavefrontBuild(caps, { ...variants['frame-tex']!, integrator: { restir: { gi: {} } } })).not.toThrow();
    expect(() => ptWavefrontBuild(caps, { ...variants['frame-tex']!, integrator: { restir: { gi: {} }, alphaMask: true } })).toThrow(/alpha MASK/);
  });
});

describe('wavefront forced in-scatter estimate (V741)', () => {
  const raw = { prune: false, shortenNames: false, minify: false };
  const forced = { ...volGrid, forcedNee: true, forcedGrid: true } as PtVolumeOptions;
  it('is supported; what the intersect kernel cannot carry is refused', () => {
    expect(ptwfUnsupported({ volumes: forced })).toBeNull();
    expect(ptwfUnsupported({ volumes: { ...volHomog, equiangular: true } })).toBeNull();
    expect(ptwfUnsupported({ volumes: { ...volHomog, marchSamples: 4 } })).toBeNull();
    expect(ptwfUnsupported({ volumes: { ...forced, guiding: 'vspg' } })).toMatch(/vspg/);
    expect(ptwfUnsupported({ volumes: { ...forced, outputs: true } })).toMatch(/outputs/);
    expect(ptwfUnsupported({ volumes: forced, sampler: 'bluenoise' })).toMatch(/bluenoise/);
    // without the forced options the same refusals do not apply
    expect(ptwfUnsupported({ volumes: { ...volHomog, outputs: true } })).toBeNull();
  });
  it('the estimate lives in the intersect kernel; the scatter vertex of a forced segment skips its own light sample', () => {
    const on = ptWavefrontBuild(caps, { ...variants['vol-forced-grid']!, ...raw });
    expect(on.intersect.code).toContain('ptVolForcedNee(');
    expect(on.intersect.code).toContain('ptVolGridSsTr');
    expect(on.intersect.code).toContain('fHomog');
    expect(on.shade.code).toContain('!fHomog');
    expect(on.shade.code).not.toContain('ptVolForcedNee');
    const equi = ptWavefrontBuild(caps, { ...variants['vol-equi-grid-density']!, ...raw });
    expect(equi.intersect.code).toContain('ptVolEquiNee(');
    expect(equi.intersect.code).toContain('ptVolDensWarp');
    const off = ptWavefrontBuild(caps, { ...variants['vol-ratio']!, ...raw });
    expect(off.intersect.code).not.toContain('ptVolForcedNee');
    expect(off.shade.code).not.toContain('fHomog');
  });
});

describe('wavefront media and spectral transport (P5 follow-up, V270)', () => {
  const raw = { prune: false, shortenNames: false, minify: false };
  const defaults = ptWavefrontBuild(caps, { ...variants.plain!, ...raw });

  it('are supported; without them every kernel is the default text', () => {
    expect(ptwfUnsupported({ volumes: volHomog })).toBeNull();
    expect(ptwfUnsupported({ spectral: true })).toBeNull();
    for (const k of PTWF_KERNELS) {
      expect(defaults[k].code).not.toContain('ptVol');
      expect(defaults[k].code).not.toContain('ptSpec');
      expect(defaults[k].code).not.toContain('hero');
    }
  });

  it('V5.2 volume outputs: plain scheduler only; the march in intersect, the order split in shade / shadow, the flush in its own kernel; off = no trace of them', () => {
    const on = ptWavefrontBuild(caps, { ...variants.plain!, integrator: { volumes: { ...volHomog, outputs: true } }, ...raw });
    expect(ptwfUnsupported({ volumes: { ...volHomog, outputs: true } })).toBeNull();
    expect(on.intersect.code).toContain('ptVoBegin(');
    expect(on.intersect.code).toMatch(/ptAccum\[n \+ path\]\.w \+= ptVoT/);
    expect(on.shade.code).toContain('ptwfAddRadianceVo');
    expect(on.shade.code).toMatch(/select\(0u, 1u, vertex == 0u\)/);
    expect(on.shadow.code).toContain('info.w != 0u');
    expect(on.voFinish?.code).toContain('ptwfVoFinish');
    const off = ptWavefrontBuild(caps, { ...variants.plain!, integrator: { volumes: volHomog }, ...raw });
    expect(off.voFinish).toBeUndefined();
    for (const k of PTWF_KERNELS) {
      expect(off[k].code).not.toMatch(/ptVo[A-Z]|ptwfAddRadianceVo/);
    }
    expect(() => ptWavefrontBuild(caps, { ...variants.plain!, refill: true, integrator: { volumes: { ...volHomog, outputs: true } }, ...raw })).toThrow(/plain scheduler/);
  });

  it('media: free flight and the interface skips are in the intersect kernel, the scatter vertex in shade, the transmittance in shadow', () => {
    const b = ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, ...raw });
    expect(b.intersect.code).toContain('ptVolSample(med,');
    expect(b.intersect.code).toContain('skips > 256u');
    expect(b.intersect.code).not.toContain('@group(1)');
    expect(b.intersect.code).not.toContain('ptHgSample');
    expect(b.shade.code).toContain('ptwfSampleLdMedium');
    expect(b.shade.code).toContain('ptHgSample');
    expect(b.shade.code).not.toContain('ptVolSample');
    expect(b.shadow.code).toContain('ptVolTr(');
    expect(b.shadow.code).not.toContain('ptVolSample');
    expect(b.shadow.code).not.toContain('@group(1)');
    expect(b.camera.code).toContain('ptVolSeedOf');
    expect(b.camera.code).not.toContain('ptVolMedia');
    // path state: the stream, the medium and the skips go into section 4; the shadow-ray record has a 4th section
    expect(b.shade.code).toContain('p.med | (p.skips << 16u)');
    expect(b.shade.code).toContain('ptwfShadowRay[3u * n + path] = vec4u(ld.med, 0u, 0u, 0u);');
  });

  it("ratio tracking: the shade kernel forks the shadow ray's own stream, the shadow kernel runs on it; the analytic shadow draws nothing", () => {
    const ratio = ptWavefrontBuild(caps, { ...variants['vol-ratio']!, ...raw });
    expect(ratio.shade.code).toContain('ptVolFork()');
    expect(ratio.shadow.code).toContain('ptVolState = info.y;');
    expect(ratio.shadow.code).toContain('ptVolTrCore(');
    expect(ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, ...raw }).shade.code).not.toContain('ptVolFork');
    // the megakernel makes the same fork, so the two schedulers draw the same numbers (and only the estimated shadows pay for it)
    expect(ptMegakernelBuild(caps, { ...variants['vol-ratio']!, ...raw }).code).toContain('ptVolFork()');
    expect(ptMegakernelBuild(caps, { ...variants['vol-homogeneous']!, ...raw }).code).not.toContain('ptVolFork');
  });

  it('a grid medium binds its 3D textures in the intersect and shadow kernels only', () => {
    const b = ptWavefrontBuild(caps, { ...variants['vol-grid-brick']!, ...raw });
    for (const k of ['intersect', 'shadow'] as const) {
      expect(b[k].code).toContain('@group(2) @binding(16) var ptVolGrid');
      expect(b[k].code).toContain('@group(2) @binding(17) var ptVolMaj');
    }
    for (const k of ['camera', 'shade', 'args'] as const) expect(b[k].code).not.toContain('texture_3d');
  });

  it('spectral: the shade kernel recomputes the wavelengths and keeps one hero bit; the shadow kernel is RGB', () => {
    const b = ptWavefrontBuild(caps, { ...variants.spectral!, ...raw });
    expect(b.shade.code).toContain('ptSpecBegin(ptSample2D(pixelSeed, sampleIndex, 1u).x);');
    expect(b.shade.code).toContain('ptSpecHero = st.hero;');
    expect(b.shade.code).toContain('select(0u, 0x40000000u, p.hero)');
    expect(b.shade.code).toContain('@group(2) @binding(18) var ptSpecTex');
    expect(b.shade.code).toContain('ptSpecToRgb(beta * ld.contrib)');
    for (const k of ['camera', 'intersect', 'shadow', 'args'] as const) expect(b[k].code).not.toContain('ptSpec');
    expect(b.shade.code).toContain('beta * vec3f(3.0, 0.0, 0.0)');
    expect(ptWavefrontBuild(caps, { ...variants.spectral!, integrator: { spectral: { dispersion: false } }, ...raw }).shade.code).not.toContain('beta * vec3f(3.0, 0.0, 0.0)');
  });

  it('refill starts a slot with its stream, its camera medium and a clear hero bit', () => {
    const vol = ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, refill: true, ...raw });
    expect(vol.shade.code).toContain('p.volState = ptVolSeedOf(pixelSeed, sampleIndex);');
    expect(vol.camera.code).toContain('p.volState = ptVolSeedOf(pixelSeed, sampleIndex);');
    const cam = ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, integrator: { volumes: { ...(volHomog as object), cameraMedium: 1 } as never }, ...raw });
    expect(cam.camera.code).toContain('p.med = 1u;');
    expect(ptWavefrontBuild(caps, { ...variants.spectral!, refill: 'batch', ...raw }).camera.code).toContain('p.hero = false;');
  });

  it('volumes.separateDepth (V1.3) adds the medium-scatter counter to the shade kernel only when on', () => {
    const off = ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, ...raw });
    const on = ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, integrator: { volumes: { ...(volHomog as object), separateDepth: true } as never }, ...raw });
    expect(off.shade.code).not.toContain('mdepth');
    expect(off.shade.code).not.toContain('maxVolDepth');
    expect(on.shade.code).toContain('mdepth >= maxVolDepth');
    expect(on.shade.code).toContain('(depth - mdepth) >= maxDepth');
    expect(on.shade.code).toContain('next.mdepth = mdepth;');
    expect(on.shade.code).toContain('p.mdepth << 14u');
  });

  it('materialLod secondary with media / spectral (P5.v12, V801): the reduced shade kernel carries the scatter vertex / the wavelengths; the combinations the megakernel refuses stay refused', () => {
    const mats = { features: { ...feat, medium: false }, layered: { layering: 'albedo' } };
    const vol = ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, integrator: { volumes: volHomog, materials: mats, materialLod: 'secondary' } as never });
    expect(vol.shadeSecondary).toBeDefined();
    expect(vol.shadeSecondary!.code.length).toBeGreaterThan(vol.shade.code.length * 0.8); // a shade kernel with the medium vertex, not the volume-free reduced one
    // per-pixel parity with the megakernel is gated on the GPU: wf-p5-check vol-cornell-smoke-coat-lod1
    const spec = ptWavefrontBuild(caps, { ...variants.spectral!, integrator: { spectral: true, materials: { features: feat, layered: { layering: 'albedo' } }, materialLod: 'secondary' } as never });
    expect(spec.shadeSecondary).toBeDefined();
    expect(spec.shadeSecondary!.code.length).toBeGreaterThan(spec.shade.code.length * 0.8); // per-pixel parity with the megakernel is gated on the GPU: wf-p5-check cornell-coat-spectral-lod1
    expect(() => ptWavefrontBuild(caps, { ...variants.spectral!, integrator: { spectral: true, volumes: volHomog } })).toThrow(/spectral.*volumes/);
    expect(() => ptWavefrontBuild(caps, { ...variants['vol-homogeneous']!, integrator: { volumes: volHomog, alphaMask: true }, textures: { buckets: [bucket] }, layout: texLayout })).toThrow(/cannot be combined/);
  });
});
