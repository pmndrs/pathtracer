/**
 * Packed walk (issue #36): the WGSL rewrite and the storage-buffer budget. The GPU side (packed walk against the split walk, every node format,
 * through a host-style inline kernel) is `node bench/runner/run.ts --page trace-core --args walkPacking=packed ...`.
 */
import { describe, expect, it } from 'vitest';
import { traceModuleWgsl } from '@pmndrs/bvh';
import { buildCaps } from '../caps/index.ts';
import { rtModuleStorageBuffers, rtModuleWgsl, rtSceneEntries, rtSceneStorageBuffers, rtWalkEntries, rtWalkStorageBuffers, sceneFormatOf, stripWgslComments } from './modules.ts';
import { rtPackWalkAccess, rtSharedLayout } from './walk-packing.ts';
import { SHARED_TABLE_BASE_VEC4S } from '../scene/constants.ts';
import { rtPackSceneAccess, rtSceneBufferBindings } from '../scene/scene-wgsl.ts';
import { rtSceneCopyLayoutEntries } from '../scene/gpu.ts';

const caps = buildCaps({ features: new Set(['subgroups']), limits: {} }, new Set());
const NAMES = /bvhTrace(?:Nodes|Triangles|TopLevel|Positions)\b/g;
const FORMATS = ['quantized', 'f32', 'bvh4', 'cwbvh8'] as const;
const LEAVES = ['records', 'indexed'] as const;

describe('rtPackWalkAccess', () => {
  for (const nodeFormat of FORMATS) {
    for (const triangleLeaves of LEAVES) {
      if (triangleLeaves === 'indexed' && (nodeFormat === 'bvh4' || nodeFormat === 'cwbvh8')) continue; // wide walks are not built over indexed leaves (trace-core's formats)
      it(`${nodeFormat} / ${triangleLeaves}: one binding, no bvhTrace name left, every access through the header`, () => {
        const walk = stripWgslComments(traceModuleWgsl({ nodeFormat, triangleLeaves } as never));
        const packed = rtPackWalkAccess(walk);
        expect(packed.match(NAMES)).toBeNull();
        expect(packed.match(/var<storage[^>]*> rtWalk\b/g)?.length).toBe(1);
        expect(packed.match(/@group\(\d+\)\s*@binding\(\d+\)/g)?.length).toBe(1);
        expect(packed.split('\n').length).toBe(walk.split('\n').length); // error line numbers stay
        const accesses = (walk.match(/bvhTrace(?:Nodes|Triangles|TopLevel|Positions)\[/g) ?? []).length;
        expect(packed.match(/rtWalk\[rtWalk\[0\]\.[xyzw] \+ /g)?.length).toBe(accesses);
        expect(accesses).toBeGreaterThan(10);
        // Floats are read through a bitcast of the vec4u words; the u32 parts are not cast.
        const floatParts = [...walk.matchAll(/(bvhTrace\w+): array<vec4f>/g)].map((m) => m[1]);
        expect(packed.match(/bitcast<vec4f>\(rtWalk\[/g)?.length ?? 0).toBe(floatParts.reduce((n, name) => n + (walk.match(new RegExp(`${name}\\[`, 'g')) ?? []).length, 0));
      });
    }
  }

  it('keeps the first binding of bvh (group and number) and honours traceSlot', () => {
    const walk = stripWgslComments(traceModuleWgsl({ traceSlot: { group: 2, firstBinding: 5 } } as never));
    expect(rtPackWalkAccess(walk)).toContain('@group(2) @binding(5) var<storage, read> rtWalk: array<vec4u>;');
  });

  it('parenthesises an index with an operator weaker than +, and nests', () => {
    const text = '@group(0) @binding(0) var<storage, read> bvhTraceNodes: array<vec4u>;\n@group(0) @binding(1) var<storage, read> bvhTraceTriangles: array<vec4f>;\n@group(0) @binding(2) var<storage, read> bvhTraceTopLevel: array<vec4u>;\n'
      + 'fn f(a: u32) -> u32 { let x = bvhTraceNodes[a << 1u].x; let y = bvhTraceTriangles[bvhTraceTopLevel[a].y].z; return x; }';
    const out = rtPackWalkAccess(text);
    expect(out).toContain('rtWalk[rtWalk[0].x + (a << 1u)].x');
    expect(out).toContain('bitcast<vec4f>(rtWalk[rtWalk[0].y + rtWalk[rtWalk[0].z + a].y]).z');
  });

  it('throws on a walk that uses a buffer outside an index (arrayLength, passing the array on) or has no known declarations', () => {
    const decls = '@group(0) @binding(0) var<storage, read> bvhTraceNodes: array<vec4u>;\n@group(0) @binding(1) var<storage, read> bvhTraceTriangles: array<vec4f>;\n@group(0) @binding(2) var<storage, read> bvhTraceTopLevel: array<vec4u>;\n';
    expect(() => rtPackWalkAccess(`${decls}fn f() -> u32 { return arrayLength(&bvhTraceNodes); }`)).toThrow(/still names bvhTraceNodes/);
    expect(() => rtPackWalkAccess('fn f() {}')).toThrow(/does not declare/);
  });
});

describe('packed walk module and the storage-buffer budget', () => {
  it('the module declares one walk binding, and the scene copy follows at its own slot', () => {
    const code = rtModuleWgsl(caps, { walkPacking: 'packed' });
    expect(code.match(NAMES)).toBeNull();
    expect(code.match(/var<storage[^;]*;/g)?.length).toBe(1);
    expect(rtModuleWgsl(caps, {}).match(/var<storage[^;]*;/g)?.length).toBe(3);
    expect(rtModuleWgsl(caps, { triangleLeaves: 'indexed' }).match(/var<storage[^;]*;/g)?.length).toBe(4);
    expect(rtModuleWgsl(caps, { triangleLeaves: 'indexed', walkPacking: 'packed' }).match(/var<storage[^;]*;/g)?.length).toBe(1);
  });

  it('is off by default: the text of a module without walkPacking is the split text', () => {
    expect(rtModuleWgsl(caps, { walkPacking: 'split' })).toBe(rtModuleWgsl(caps, {}));
  });

  it('rtModuleStorageBuffers counts every configuration and equals the layout entries (reflections: walk + scene copy)', () => {
    const scene = (packing: 'split' | 'packed') => ({ slot: { group: 1, firstBinding: 0 }, packing, layout: { normals: true, uvs: false, positions: false } });
    const table: [NonNullable<Parameters<typeof rtModuleStorageBuffers>[0]>, number][] = [
      [{}, 3],
      [{ triangleLeaves: 'indexed' }, 4],
      [{ walkPacking: 'packed' }, 1],
      [{ walkPacking: 'packed', triangleLeaves: 'indexed' }, 1],
      [{ scene: scene('split') }, 5],
      [{ scene: scene('packed') }, 4],
      [{ triangleLeaves: 'indexed', scene: scene('split') }, 6],
      [{ triangleLeaves: 'indexed', scene: scene('packed') }, 5],
      [{ walkPacking: 'packed', scene: scene('split') }, 3],
      [{ walkPacking: 'packed', scene: scene('packed') }, 2],
      [{ walkPacking: 'packed', triangleLeaves: 'indexed', scene: scene('packed') }, 2],
    ];
    for (const [options, expected] of table) {
      expect(rtModuleStorageBuffers(options)).toBe(expected);
      expect(rtWalkEntries(options).length + (options.scene ? rtSceneEntries(options.scene.packing).length : 0)).toBe(expected);
      expect(rtWalkStorageBuffers(options)).toBe(rtWalkEntries(options).length);
    }
  });

  it('rtSceneStorageBuffers reports an indexed scene from its format alone, before any kernel exists', () => {
    const records = sceneFormatOf({});
    const indexed = sceneFormatOf({ triangleLeaves: 'indexed' });
    expect(rtSceneStorageBuffers({ format: records, scenePacking: 'packed' })).toBe(4);
    expect(rtSceneStorageBuffers({ format: indexed, scenePacking: 'packed' })).toBe(5);
    expect(rtSceneStorageBuffers({ format: indexed, scenePacking: 'split' })).toBe(6);
    expect(rtSceneStorageBuffers({ format: indexed, scenePacking: 'packed', walkPacking: 'packed' })).toBe(2);
    expect(rtSceneStorageBuffers({ format: indexed, copy: false })).toBe(4);
    expect(rtSceneStorageBuffers({ format: records, scenePacking: 'packed', walkPacking: 'packed', copy: false })).toBe(1);
  });
});

describe('shared walk + scene copy buffer (issue #36 option 2)', () => {
  const layout = { normals: true, uvs: true, positions: true };
  const scene = { slot: { group: 1, firstBinding: 0 }, layout };

  it('the module declares ONE storage buffer, walk and scene copy included, and names none of the old buffers', () => {
    for (const nodeFormat of FORMATS) {
      for (const shade of [false, true]) {
        const code = rtModuleWgsl(caps, { nodeFormat, walkPacking: 'shared', scene, ...(shade ? { shade: true } : {}) });
        expect(code.match(/var<storage[^;]*;/g), `${nodeFormat} shade=${shade}`).toEqual(['var<storage, read> rtShared: array<vec4u>;']);
        expect(code.match(NAMES)).toBeNull();
        expect(code).not.toMatch(/\brtScene(?:Table|Data)?\b/);
        expect(code).toMatch(/rtShared\[rtShared\[1\]\[0\] \+ \(i >> 2u\)\]\[i & 3u\]/);
        expect(code).toMatch(/rtShared\[(?:record \+ 7u|\w+) \+ 2u\]/);
      }
    }
    const indexed = rtModuleWgsl(caps, { triangleLeaves: 'indexed', walkPacking: 'shared', scene });
    expect(indexed.match(/var<storage[^;]*;/g)?.length).toBe(1);
  });

  it('the walk binding sits at traceSlot', () => {
    const code = rtModuleWgsl(caps, { walkPacking: 'shared', traceSlot: { group: 0, firstBinding: 3 }, scene });
    expect(code).toContain('@group(0) @binding(3) var<storage, read> rtShared: array<vec4u>;');
  });

  it('needs a scene, and a scene built for shared needs a shared module', () => {
    expect(() => rtModuleWgsl(caps, { walkPacking: 'shared' })).toThrow(/needs the scene option/);
    expect(() => rtModuleWgsl(caps, { scene: { ...scene, packing: 'shared' } })).toThrow(/needs walkPacking: 'shared'/);
  });

  it('is off by default: split and packed modules are what they were without the option', () => {
    expect(rtModuleWgsl(caps, { walkPacking: 'split', scene })).toBe(rtModuleWgsl(caps, { scene }));
  });

  it('rtPackSceneAccess(shared) reads the table 2 vec4s in, and keeps the data accessor', () => {
    expect(rtPackSceneAccess('let a = rtSceneTable[2].z;', 'shared')).toBe('let a = rtShared[4u].z;');
    expect(rtPackSceneAccess('let a = rtSceneTable[i & 3u];', 'shared')).toBe('let a = rtShared[(i & 3u) + 2u];');
    expect(rtPackSceneAccess('rtSceneData[rtSceneTable[record + 7u].x + triangle]', 'shared')).toBe('rtSceneWord(rtShared[record + 7u + 2u].x + triangle)');
  });

  it('the budget: 1 storage buffer in all, every leaf format', () => {
    const shared = (extra: object = {}) => ({ walkPacking: 'shared' as const, scene, ...extra });
    expect(rtModuleStorageBuffers(shared())).toBe(1);
    expect(rtModuleStorageBuffers(shared({ triangleLeaves: 'indexed' }))).toBe(1);
    expect(rtModuleStorageBuffers(shared({ scene: { ...scene, packing: 'split' } }))).toBe(1);
    expect(rtWalkEntries({ walkPacking: 'shared' }).length + rtSceneEntries('shared').length).toBe(1);
    expect(rtSceneEntries('shared')).toEqual([]);
    expect(rtSceneStorageBuffers({ format: sceneFormatOf({ triangleLeaves: 'indexed' }), walkPacking: 'shared', scenePacking: 'shared' })).toBe(1);
    expect(rtSceneStorageBuffers({ format: sceneFormatOf({}), walkPacking: 'shared' })).toBe(1);
    expect(rtSceneStorageBuffers({ format: sceneFormatOf({}), walkPacking: 'shared', copy: false })).toBe(1);
  });

  it('scene copy layout entries: no buffers, textures from the first binding', () => {
    const textures = { buckets: [{ width: 4, height: 4, colorSpace: 'srgb', wrap: 'repeat', layers: 1, mipLevels: 1 }] } as never;
    expect(rtSceneBufferBindings('shared')).toBe(0);
    expect(rtSceneCopyLayoutEntries(0, undefined, 'shared')).toEqual([]);
    expect(rtSceneCopyLayoutEntries(2, textures, 'shared').map((e) => e.binding)).toEqual([2, 3]);
    expect(rtSceneCopyLayoutEntries(2, textures, 'packed').map((e) => e.binding)).toEqual([2, 3, 4]);
    const code = rtModuleWgsl(caps, { walkPacking: 'shared', scene: { ...scene, textures, layout: { ...layout } } });
    expect(code).toMatch(/@group\(1\) @binding\(0\) var rtTex0: texture_2d_array<f32>;/);
    expect(code).toMatch(/@group\(1\) @binding\(1\) var rtSmp0: sampler;/);
  });
});

describe('rtSharedLayout', () => {
  it('puts the table at a compile-time base, then the data, then the walk parts; the header says where', () => {
    const l = rtSharedLayout(4 * 10, 4 * 7 + 1, [160, 320, 48, 0]);
    expect(l.tableBase).toBe(SHARED_TABLE_BASE_VEC4S);
    expect(l.dataBase).toBe(2 + 10);
    expect(l.walkBases).toEqual([12 + 8, 12 + 8 + 10, 12 + 8 + 10 + 20, 0]);
    expect(l.totalVec4s).toBe(12 + 8 + 10 + 20 + 3);
    expect(Array.from(l.header)).toEqual([...l.walkBases, l.dataBase, l.tableBase, 4 * 7 + 1, l.totalVec4s]);
    expect(l.byteLength).toBe(l.totalVec4s * 16);
  });
  it('parts do not overlap', () => {
    const l = rtSharedLayout(4 * 3, 5, [100, 200, 300, 400]);
    const b = l.walkBases as number[];
    expect(b[0]).toBe(l.dataBase + 2);
    expect(b[1]).toBe((b[0] as number) + 7);
    expect(b[2]).toBe((b[1] as number) + 13);
    expect(b[3]).toBe((b[2] as number) + 19);
    expect(l.totalVec4s).toBe((b[3] as number) + 25);
  });
});
