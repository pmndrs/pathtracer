/**
 * Chunked scene copy data (P1.4e) in the integrator kernels: every kernel binds the table plus one `rtSceneData<c>` per chunk, no unchunked data name is left
 * (the appended integrator text goes through `rtApplyScenePacking`), textures follow the chunks, and the plain default is untouched.
 * The images on a GPU are compared by `pt_scene_chunk=<log2>` (bench adapter), bit-identical to the unchunked ones on Cornell and Sponza.
 */
import { buildCaps } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ptMegakernelBuild } from './megakernel.ts';
import { ptWavefrontBuild, PTWF_KERNELS } from '../wavefront/wavefront.ts';

const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
const layout = { normals: true, uvs: false, positions: true };
const texLayout = { normals: true, uvs: true, positions: true };
const bucket = (srgb: boolean) => ({ width: 8, height: 8, colorSpace: srgb ? ('srgb' as const) : ('linear' as const), wrap: 'repeat' as const, layers: 1, mipLevels: 4 });
const textures = { buckets: [bucket(true), bucket(false)] };
const feat = { mix: true, thin: true, layered: true, medium: true, thinFilm: true, fuzz: true };

const variants: Array<[string, object]> = [
  ['plain', { format: {}, layout }],
  ['env', { format: {}, layout, integrator: { envMap: true, envSampling: 'importance' } }],
  ['tex-mask', { format: {}, layout: texLayout, textures, integrator: { alphaMask: true } }],
  ['pbr', { format: {}, layout, integrator: { materials: { features: feat, layered: { layering: 'albedo' } } } }],
];

const groupBindings = (code: string, group: number): number[] => [...code.matchAll(new RegExp(`@group\\(${group}\\)\\s*@binding\\((\\d+)\\)`, 'g'))].map((m) => Number(m[1]));

describe('chunked scene copy in the kernels (P1.4e)', () => {
  for (const [name, options] of variants) {
    for (const base of ['packed', 'split'] as const) {
      const packing = `${base}:3x20` as const;
      it(`${name} / ${packing}: the megakernel binds the table + 3 chunks, nothing unchunked is left`, () => {
        const plain = ptMegakernelBuild(caps, { ...options, scenePacking: base } as never).code;
        const chunked = ptMegakernelBuild(caps, { ...options, scenePacking: packing } as never).code;
        for (let c = 0; c < 3; c++) expect(chunked, `chunk ${c}`).toMatch(new RegExp(`@group\\(1\\)\\s*@binding\\(${1 + c}\\)var<storage,\\s*read>\\s*rtSceneData${c}:\\s*array<u32>`));
        expect(chunked).not.toMatch(/rtSceneData\[/);
        expect(chunked).toContain(base === 'packed' ? 'rtScene:' : 'rtSceneTable:');
        expect(chunked).not.toMatch(base === 'packed' ? /rtSceneTable/ : /rtScene\[/);
        // The chunks replace the data binding (split: 2 -> 4 buffers; packed: 1 -> 4); textures and samplers shift behind them.
        const extra = (base === 'packed' ? 3 : 2);
        expect(groupBindings(chunked, 1).length).toBe(groupBindings(plain, 1).length + extra);
        expect(groupBindings(chunked, 1)).toEqual([...groupBindings(chunked, 1)].sort((a, b) => a - b));
        expect(chunked.length - plain.length).toBeLessThan(900);
      });

      it(`${name} / ${packing}: every wavefront kernel is rewritten the same way`, () => {
        const plain = ptWavefrontBuild(caps, { ...options, scenePacking: base } as never);
        const chunked = ptWavefrontBuild(caps, { ...options, scenePacking: packing } as never);
        for (const kernel of PTWF_KERNELS) {
          expect(chunked[kernel].code, kernel).not.toMatch(/rtSceneData\[/);
          // A kernel that reads the scene copy at all declares every chunk binding (the pipeline layout names them all); one that does not still has none.
          const had = /rtSceneWord|rtScene\b|rtSceneTable/.test(plain[kernel].code);
          expect(/rtSceneData0/.test(chunked[kernel].code), kernel).toBe(had);
        }
      });
    }
  }

  it('the default stays the unchunked packed text', () => {
    const a = ptMegakernelBuild(caps, { format: {}, layout } as never).code;
    expect(a).toBe(ptMegakernelBuild(caps, { format: {}, layout, scenePacking: 'packed' } as never).code);
    expect(a).not.toMatch(/rtSceneData/);
  });
});
