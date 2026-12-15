import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptWavefrontBuild } from '../wavefront/wavefront.ts';
import { ptwfUnsupported } from '../wavefront/wavefront-wgsl.ts';
import { PT_AOV_VEC4, PT_COUNTER, PT_COUNTER_WORDS, PT_TERM_NAMES, ptCounterImage, ptCounterImageSum, ptDecodeAovs, ptHookIsUpdate, ptHooksWgsl, ptOutputsWgsl, ptSummarizeCounters } from './outputs-wgsl.ts';
import { ptMegakernelWgsl } from './megakernel.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const hook = { wgsl: 'fn ptOnVertex(v: PtPathVertex) -> u32 { return select(PT_HOOK_CONTINUE, PT_HOOK_TERMINATE, v.depth >= 3u); }\nfn ptTerminate(v: PtPathVertex) -> vec3f { return vec3f(0.5); }' };
const mk = (integrator?: object, minify = true) => ptMegakernelWgsl(caps, { format: {}, layout, integrator, minify, shortenNames: false } as never);

describe('optional integrator outputs (R10 hooks, R4 counters, AOVs)', () => {
  it('all off: the megakernel text equals the default one (and nothing of them is in it)', () => {
    const plain = mk();
    expect(mk({ hooks: null, counters: false, aovs: false })).toBe(plain);
    for (const name of ['PtPathVertex', 'ptOnVertex', 'ptCounters', 'ptCountRay', 'ptAovGuide', 'ptAovAlbedo']) expect(plain).not.toContain(name);
  });

  it('volumes + aovs (V5.1a): the first-vertex scatter writes the guides; with volumes.outputs it is refused; the wavefront writes them too (V5.1b)', () => {
    const volumes = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
    const k = mk({ volumes, aovs: true }, false);
    expect(k).toContain('ptVolMedium(curMed).albedo, -ray.direction');
    expect(k).toContain('ptAovGuide');
    expect(mk({ volumes }, false)).not.toContain('ptAovGuide');
    expect(() => mk({ volumes: { ...volumes, outputs: true }, aovs: true })).toThrow(/aovs.*volumes.outputs/);
    expect(ptwfUnsupported({ volumes, aovs: true } as never)).toBeNull(); // V5.1b: the wavefront writes the same guides
  });

  it('volumes.outputs + forcedNee / equiangular / marchSamples (V7.3): later segments go through ptVoLate, order 0-1 capture excludes them; off = no trace of it', () => {
    const volumes = { media: [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }], materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
    for (const extra of [{ forcedNee: true }, { forcedNee: true, equiangular: true }, { marchSamples: 4 }, { equiangular: true, marchSamples: 4 }]) {
      const k = mk({ volumes: { ...volumes, ...extra, outputs: true } }, false);
      expect(k).toContain('var<private> ptVoLate: vec3f;');
      expect(k).toMatch(/if \(depth >= 1u && !ptVoCaptured\) \{\s*ptVoLate \+= fAdd;/);
      // flushed after every capture and at the end, after ptVoEnd has read the order 0-1 sum
      expect([...k.matchAll(/ptVoCapture\(depth, radiance\);\s*radiance \+= ptVoLate;/g)].length).toBe(2);
      expect(k).toMatch(/ptVoEnd\(radiance\);\s*radiance \+= ptVoLate;/);
    }
    expect(mk({ volumes: { ...volumes, outputs: true } }, false)).not.toContain('ptVoLate');
    expect(mk({ volumes: { ...volumes, forcedNee: true } }, false)).not.toContain('ptVoLate');
  });

  it('volumes + frame (V5.1c): a first-vertex scatter writes the frame planes; wavefront and volumes.outputs refuse', () => {
    const media = [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }];
    const volumes = { media, materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
    const k = mk({ volumes, frame: true, frameMedia: false }, false); // V760: frameMedia defaults on, the scatter-point guides are the explicit false path
    expect(k).toContain('fAlbedo = ptVolMedium(curMed).albedo');
    expect(k).toContain('fMotion = ptFrameMotion(pm)');
    expect(k).toContain('fPure = false;');
    expect(mk({ volumes }, false)).not.toContain('fAlbedo = ptVolMedium');
    // an emissive medium's segment light goes to the emission plane through the same pure-path rule as an emitter
    const emissive = { ...volumes, media: [{ ...media[0], emission: [1, 1, 1] }] };
    expect(mk({ volumes: emissive, frame: true }, false)).toMatch(/if \(fPure\) \{\s*fEmit \+= ptVolEmitTake\(\);/);
    expect(() => mk({ volumes: { ...volumes, outputs: true }, frame: true })).toThrow(/frame.*volumes.outputs/);
    expect(ptwfUnsupported({ volumes, frame: true, frameMedia: false } as never)).toBeNull(); // V5.1d: the plain wavefront writes the same planes (V830: with frameMedia off)
    expect(ptwfUnsupported({ volumes, frame: true } as never)).toMatch(/frameMedia/); // V830: frameMedia defaults on and has no wavefront form
  });

  it('volumes + frame on the wavefront (V5.1d): scatter planes in shade, first-bounce distance and flight emission from intersect, transmittance-weighted NEE in the planes', () => {
    const media = [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }];
    const materials = [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }];
    const wf = (volumes: object, frameEmission?: string) => ptWavefrontBuild(caps, { format: {}, layout, integrator: { volumes, frame: true, frameMedia: false, ...(frameEmission ? { frameEmission } : {}) }, minify: false, shortenNames: false } as never);
    const plain = wf({ media, materials }, 'mirror');
    expect(plain.shade.code).toContain('ptVolMedium(curMed).albedo, vec3f(1.0)');
    expect(plain.shade.code).toContain('ptFrameBounce(path, n, bitcast<f32>(h2.w))');
    expect(plain.shade.code).toContain('next.impure = true;');
    expect(plain.shade.code).not.toContain('fPrior');
    expect(plain.intersect.code).toContain('bitcast<u32>(fbT)');
    expect(plain.shadow.code).toContain('ptFrameAdd(path, n, ptwfF3(r2) * tr)');
    const emissive = wf({ media: [{ ...media[0], emission: [1, 1, 1] }], materials }, 'none');
    expect(emissive.shade.code).toContain('ptFramePlanes(path, n, fDirect + fPrior, fDirect');
    expect(emissive.intersect.code).toContain('ptFrameAdd(path, n, fE)');
  });

  it('volumes + frame + frameMedia (V7.4): the camera ray\'s single scattering goes to the emission plane; off = no trace of it', () => {
    const media = [{ sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 }];
    const volumes = { media, materials: [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }] };
    const on = mk({ volumes: { ...volumes, forcedNee: true, equiangular: true }, frame: true, frameMedia: true }, false);
    expect(on).toMatch(/if \(depth == 0u\) \{\s*fEmit \+= fAdd;/);
    const col = mk({ volumes, frame: true, frameMedia: true }, false);
    expect(col).toMatch(/if \(vertex == 0u\) \{\s*fEmit \+= mAdd;/);
    const off = mk({ volumes: { ...volumes, forcedNee: true }, frame: true, frameMedia: false }, false);
    expect(off).not.toContain('mAdd');
    expect(off).not.toContain('fAdd');
    expect(() => mk({ volumes, frame: true, frameMedia: true, frameEmission: 'none' })).toThrow(/frameMedia/);
    expect(() => mk({ volumes, frameMedia: true })).toThrow(/frameMedia/);
  });

  it('hooks: both functions are called after NEE and before the BSDF sample, in both schedulers', () => {
    const mega = mk({ hooks: hook }, false);
    expect(mega).toContain('ptOnVertex(hv)');
    expect(mega.indexOf('ptSampleLd(surf.position')).toBeLessThan(mega.indexOf('ptOnVertex(hv)'));
    expect(mega.indexOf('ptOnVertex(hv)')).toBeLessThan(mega.indexOf('let dirU'));
    const wf = ptWavefrontBuild(caps, { format: {}, layout, integrator: { hooks: hook }, minify: false, shortenNames: false } as never).shade.code;
    expect(wf).toContain('ptOnVertex(hv)');
    expect(wf.indexOf('ptwfSampleLd(surf.position')).toBeLessThan(wf.indexOf('ptOnVertex(hv)'));
    expect(wf.indexOf('ptOnVertex(hv)')).toBeLessThan(wf.indexOf('let dirU'));
    // the other four wavefront kernels do not carry the hook
    const build = ptWavefrontBuild(caps, { format: {}, layout, integrator: { hooks: hook } } as never);
    for (const k of ['camera', 'intersect', 'shadow', 'args'] as const) expect(build[k].code).not.toContain('PtPathVertex');
  });

  it('a missing hook function gets a default (continue / black); a user one is not duplicated', () => {
    const onlyTerminate = ptHooksWgsl({ wgsl: 'fn ptTerminate(v: PtPathVertex) -> vec3f { return vec3f(1.0); }' });
    expect(onlyTerminate.match(/fn ptOnVertex/g)).toHaveLength(1);
    expect(onlyTerminate.match(/fn ptTerminate/g)).toHaveLength(1);
    const both = ptHooksWgsl(hook);
    expect(both.match(/fn ptOnVertex/g)).toHaveLength(1);
    expect(both.match(/fn ptTerminate/g)).toHaveLength(1);
    expect(ptHooksWgsl(null)).toBe('');
  });

  it('provides evaluated material and path-segment inputs to both shade schedulers', () => {
    const hooks = {
      ...hook,
      evaluatedMaterial: true,
      pathSegment: true,
      wgsl: hook.wgsl + '\nfn ptOnRadiance(pixel: u32, sampleIndex: u32, index: u32, flags: u32, value: vec3f) {}',
    };
    const wave = ptWavefrontBuild(caps, { format: {}, layout, integrator: { hooks }, minify: false, shortenNames: false } as never);
    for (const shader of [mk({ hooks }, false), wave.shade.code]) {
      expect(shader).toContain('frame.n, ptHookRoughness(bp), ptHookDiffuseReflectance(bp), ptHookSpecularReflectance(bp)');
      expect(shader).toContain('distance(surf.position, prevP), prevPdf, specularBounce, ptBsdfIsDelta(bp)');
    }
    expect(wave.shadow.code).toContain('fn ptOnRadiance');
    expect(wave.shadow.code).not.toContain('fn ptHookRoughness');
    expect(mk({ hooks: hook }, false)).not.toContain('fn ptHookRoughness');
  });

  it('counters and AOVs add their bindings only when on; counters live at group 2 binding 3 (fuzz is 2), AOVs use no binding', () => {
    expect(mk({ counters: true })).toMatch(/@group\(2\)\s*@binding\(3\)\s*var<storage,\s*read_write>\s*ptCounters/);
    expect(mk({ aovs: true })).not.toContain('ptCounters');
    expect(mk({ aovs: true })).toContain('ptAovGuide');
    const wf = ptWavefrontBuild(caps, { format: {}, layout, integrator: { counters: true } } as never);
    expect(wf.shade.code).toMatch(/@group\(2\)\s*@binding\(8\)\s*var<storage,\s*read_write>\s*ptCounters/);
    expect(wf.intersect.code).not.toContain('ptCounters');
  });

  it('the AOV tail: radiance sums first, then PT_AOV_VEC4 vec4 per pixel; decoding averages and renormalises', () => {
    expect(PT_AOV_VEC4).toBe(2);
    const w = 2;
    const h = 1;
    const n = w * h;
    const sums = new Float32Array(n * 4 * (1 + PT_AOV_VEC4));
    // pixel 0: 4 samples, 3 hit: albedo (0.3 x 4 summed over 3 hits = 0.9 -> /4), normal (0, 2, 0) summed (+y twice), viewZ sum -6 over 3 hits
    sums.set([0.9, 0.9, 0.9, -6, 0, 2, 0, 3], n * 4);
    const a = ptDecodeAovs(sums, w, h, 4);
    expect(a.albedo[0]).toBeCloseTo(0.225, 6);
    expect([...a.normal.slice(0, 3)]).toEqual([0, 1, 0]);
    expect(a.viewZ[0]).toBeCloseTo(-2, 6);
    expect(a.coverage[0]).toBeCloseTo(0.75, 6);
    expect(a.viewZ[1]).toBe(0);
    expect([...a.normal.slice(3, 6)]).toEqual([0, 0, 0]);
  });

  it('counter summary: means over pixels and samples; reasons sum to 1', () => {
    const raw = new Uint32Array(2 * PT_COUNTER_WORDS);
    // 2 pixels, 2 samples: pixel 0 escaped twice at depth 1; pixel 1 hit maxDepth (3) and RR (1)
    raw.set([2, 4, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
    raw.set([4, 7, 3, 0, 0, 0, 1, 1, 0, 0, 0, 0], PT_COUNTER_WORDS);
    const s = ptSummarizeCounters(raw, 2, 1, 2);
    expect(s.depth).toBeCloseTo(6 / 4, 9);
    expect(s.extensionRays).toBeCloseTo(11 / 4, 9);
    expect(s.shadowRays).toBeCloseTo(3 / 4, 9);
    expect(s.reasons.escaped).toBeCloseTo(0.5, 9);
    expect(s.reasons.maxDepth).toBeCloseTo(0.25, 9);
    expect(s.reasons.rr).toBeCloseTo(0.25, 9);
    expect(Object.values(s.reasons).reduce((x, y) => x + y, 0)).toBeCloseTo(1, 9);
    expect(PT_TERM_NAMES).toHaveLength(7);
    expect([...ptCounterImage(raw, 2, 1, 2, PT_COUNTER.extensionRays)]).toEqual([2, 3.5]);
  });

  it('R4 alpha-step counters: only with alpha MASK; camera / bounce at the pass-through, shadow through the visibility loop; counters alone are as before', () => {
    const texLayout = { normals: true, uvs: true, positions: true };
    const bucket = { width: 256, height: 256, colorSpace: 'srgb' as const, wrap: 'repeat' as const, layers: 2, mipLevels: 9 };
    const mkMask = (integrator: object) => ptMegakernelWgsl(caps, { format: {}, layout: texLayout, textures: { buckets: [bucket] }, integrator: { alphaMask: true, ...integrator }, minify: false, shortenNames: false } as never);
    const masked = mkMask({ counters: true });
    expect(masked).toContain('fn ptCountAlpha(');
    expect(masked).toContain('var<private> ptAlphaShadowN');
    expect(masked).toContain(`ptCountAlpha(pxIndex, select(${PT_COUNTER.alphaBounce}u, ${PT_COUNTER.alphaCamera}u, depth == 0u), 1u);`);
    expect(masked).toContain(`ptCountAlpha(pxIndex, ${PT_COUNTER.alphaShadow}u, ptAlphaShadowN);`);
    expect(masked).toContain('ptAlphaShadowN += 1u;'); // inside ptVisibleMasked
    // no counters / no mask: nothing of it
    expect(mkMask({})).not.toMatch(/ptCountAlpha|ptAlphaShadowN/);
    expect(mk({ counters: true })).not.toMatch(/ptCountAlpha|ptAlphaShadowN/);
    // the three words are distinct and sit after the reasons, inside the record
    const words: number[] = [PT_COUNTER.alphaCamera, PT_COUNTER.alphaBounce, PT_COUNTER.alphaShadow, PT_COUNTER.triangleTests, PT_COUNTER.nodeVisits];
    expect(new Set(words).size).toBe(words.length);
    for (const w of words) expect(w).toBeLessThan(PT_COUNTER_WORDS);
    expect(PT_COUNTER.alphaCamera).toBeGreaterThanOrEqual(PT_COUNTER.reasons + PT_TERM_NAMES.length);
  });

  it('R4 alpha-step and walk summaries: per-sample means over pixels', () => {
    const raw = new Uint32Array(2 * PT_COUNTER_WORDS);
    // 2 pixels, 2 samples: pixel 0: 2 camera, 2 bounce, 4 shadow steps and 40 walk steps, 8 triangle tests; pixel 1: 0 / 0 / 2 steps
    raw[PT_COUNTER.alphaCamera] = 2;
    raw[PT_COUNTER.alphaBounce] = 2;
    raw[PT_COUNTER.alphaShadow] = 4;
    raw[PT_COUNTER.nodeVisits] = 40;
    raw[PT_COUNTER.triangleTests] = 8;
    raw[PT_COUNTER_WORDS + PT_COUNTER.alphaShadow] = 2;
    const s = ptSummarizeCounters(raw, 2, 1, 2);
    expect(s.alphaCamera).toBeCloseTo(2 / 4, 12);
    expect(s.alphaBounce).toBeCloseTo(2 / 4, 12);
    expect(s.alphaShadow).toBeCloseTo(6 / 4, 12);
    expect(s.alphaSteps).toBeCloseTo(10 / 4, 12);
    expect(s.nodeVisits).toBeCloseTo(10, 12);
    expect(s.triangleTests).toBeCloseTo(2, 12);
    expect([...ptCounterImageSum(raw, 2, 1, 2, [PT_COUNTER.alphaCamera, PT_COUNTER.alphaBounce, PT_COUNTER.alphaShadow])]).toEqual([4, 1]);
  });

  // bvh's counted walk is binary only (D42): this test pins quantized nodes
  const mq = (integrator?: object, minify = true) => ptMegakernelWgsl(caps, { format: { nodeFormat: 'quantized' }, layout, integrator, minify, shortenNames: false } as never);
  it('R4 countWalk: bvh counted walk and the flush only with counters + countWalk; counters alone keep the walk', () => {
    const walk = mq({ counters: true, countWalk: true }, false);
    expect(walk).toContain('bvhTraceClosestCounted');
    expect(walk).toContain('fn ptCountWalk(');
    expect(walk).toContain('ptCountWalk(pixel);'); // flushed at the end of every path
    expect(mq({ counters: true }, false)).not.toMatch(/Counted|rtWalkSteps|ptCountWalk/);
    expect(mq({ countWalk: true }, false)).toBe(mq({}, false)); // countWalk alone (no counters) is ignored
    expect(mq({ hooks: null, counters: false, aovs: false, countWalk: false })).toBe(mq());
  });

  it('update paths: one pixel per BxB block per sample, rotating over B^2 samples (TS twin of the WGSL flag)', () => {
    const B = 4;
    for (let sample = 0; sample < 32; sample++) {
      let updates = 0;
      for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) if (ptHookIsUpdate(x, y, sample, B)) updates++;
      expect(updates).toBe(16);
    }
    // each pixel is an update path exactly once in B^2 consecutive samples
    for (const [x, y] of [[0, 0], [5, 7], [15, 15]] as const) {
      let count = 0;
      for (let sample = 0; sample < B * B; sample++) if (ptHookIsUpdate(x, y, sample, B)) count++;
      expect(count).toBe(1);
    }
    expect(ptHookIsUpdate(3, 3, 0, 0)).toBe(false);
    expect(ptOutputsWgsl({ hooks: null, counters: false, aovs: false }, 3)).toBe('');
  });
});
