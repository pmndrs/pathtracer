import { describe, expect, it } from 'vitest';
import { ptBsdfAdapterWgsl } from './adapter.ts';
import { ptBsdfWgsl } from './bsdf-wgsl.ts';
import { ptShadeBsdfHook } from './shade-hook.ts';

describe('ptShadeBsdfHook', () => {
  it('declares rtShadeBsdf with the signature rtShade expects', () => {
    expect(ptShadeBsdfHook()).toContain('fn rtShadeBsdf(p: RtShadePoint, wi: vec3f) -> vec3f');
  });

  it('only calls functions the pt BSDF and the legacy adapter declare', () => {
    const defined = `${ptBsdfWgsl({})}${ptBsdfAdapterWgsl()}`;
    for (const name of ['ptFrameFromNormal', 'ptToLocal', 'ptBsdfEval', 'ptBsdfFromMaterial']) {
      expect(ptShadeBsdfHook()).toContain(`${name}(`);
      expect(defined).toMatch(new RegExp(`fn ${name}\\(`));
    }
  });
});
