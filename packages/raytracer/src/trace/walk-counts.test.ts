// R4: `RtModuleOptions.walkCounts` compiles bvh's own counted walk in (no change in bvh) and makes rtClosest / rtVisible account for its counts.
import { traceModuleWgsl } from '@pmndrs/bvh';
import { describe, expect, it } from 'vitest';
import { buildCaps } from '../caps/index.ts';
import { rtModuleWgsl, rtWalkCountsCoreWgsl } from './modules.ts';
import { RT_CORE_WGSL } from './wgsl-source.ts';

const caps = buildCaps({ features: new Set(), limits: {} }, new Set());

describe('walkCounts (R4)', () => {
  it('off by default: the module text has no counted walk and equals the explicit false', () => {
    const plain = rtModuleWgsl(caps, { rayMasks: false, nodeFormat: 'quantized' });
    expect(plain).not.toMatch(/Counted|rtWalkSteps|rtWalkAccount/);
    expect(rtModuleWgsl(caps, { rayMasks: false, walkCounts: false, nodeFormat: 'quantized' })).toBe(plain);
  });

  it('on: bvh counted entry points are declared and both queries account for them; the production calls stay', () => {
    for (const rayMasks of [false, true]) {
      const code = rtModuleWgsl(caps, { rayMasks, walkCounts: true, nodeFormat: 'quantized' });
      expect(code).toContain('struct BvhWalkCounts');
      expect(code).toContain('var<private> rtWalkSteps: u32');
      expect(code).toContain('var<private> rtWalkTriTests: u32');
      expect(code).toMatch(rayMasks ? /rtWalkAccount\(bvhTraceClosestCountedMasked\(/ : /rtWalkAccount\(bvhTraceClosestCounted\(/);
      expect(code).toMatch(rayMasks ? /rtWalkAccount\(bvhTraceAnyCountedMasked\(/ : /rtWalkAccount\(bvhTraceAnyCounted\(/);
      expect(code).toMatch(rayMasks ? /let hit = bvhTraceClosestMasked\(/ : /let hit = bvhTraceClosest\(/); // the hit is still the production walk's
    }
  });

  it('every other declaration of the walk is bvh\'s own text (the counted module only adds)', () => {
    const plain = traceModuleWgsl({});
    const counted = traceModuleWgsl({ counters: true });
    expect(counted.startsWith(plain.slice(0, 2000))).toBe(true);
    expect(counted.length).toBeGreaterThan(plain.length);
  });

  it('the rewrite throws when an anchor is not exactly once (a changed core text cannot be counted silently)', () => {
    expect(() => rtWalkCountsCoreWgsl('fn rtClosest() {}')).toThrow(/anchor not found/);
    expect(() => rtWalkCountsCoreWgsl(`${RT_CORE_WGSL}\n${RT_CORE_WGSL}`)).toThrow(/anchor not found/);
    expect(rtWalkCountsCoreWgsl(RT_CORE_WGSL)).toContain('rtWalkAccount(');
  });
});
