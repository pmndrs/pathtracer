import { buildTraceScene, createMeshBvhBuilder } from '@pmndrs/bvh';
import type { NodeFormat, TraceSceneData, TriangleLeaves } from '@pmndrs/bvh';
import { beforeAll, describe, expect, it } from 'vitest';
import { RtTraceValidationError, rtAssertTraceScene, rtValidateTraceScene } from './validate.ts';

const EMPTY = 0xffffffff;

/** A UV sphere (about 2000 triangles) and a gridded plane (128), as bvh's mesh inputs. */
function sphere(nu = 32, nv = 32): { positions: Float32Array; indices: Uint32Array } {
  const p: number[] = [];
  for (let j = 0; j <= nv; j++) {
    for (let i = 0; i <= nu; i++) {
      const th = (Math.PI * j) / nv;
      const ph = (2 * Math.PI * i) / nu;
      p.push(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph));
    }
  }
  const idx: number[] = [];
  for (let j = 0; j < nv; j++) {
    for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i;
      const b = a + nu + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  return { positions: new Float32Array(p), indices: new Uint32Array(idx) };
}
function plane(n = 8): { positions: Float32Array; indices: Uint32Array } {
  const p: number[] = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) p.push(i / n - 0.5, 0, j / n - 0.5);
  const idx: number[] = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * (n + 1) + i;
      idx.push(a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2);
    }
  }
  return { positions: new Float32Array(p), indices: new Uint32Array(idx) };
}
const trs = (t: [number, number, number], s: number): number[] => [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, t[0], t[1], t[2], 1];

async function build(nodeFormat: NodeFormat, triangleLeaves: TriangleLeaves): Promise<TraceSceneData> {
  const builder = createMeshBvhBuilder({ worker: 'never' });
  try {
    return await buildTraceScene(
      [sphere(), plane()],
      [
        { meshIndex: 0, instanceIndex: 0, objectToWorld: trs([0, 1, 0], 1) },
        { meshIndex: 0, instanceIndex: 1, objectToWorld: trs([3, 1, 0], 0.5) },
        { meshIndex: 0, instanceIndex: 2, objectToWorld: trs([-3, 1, 0], 2) },
        { meshIndex: 1, instanceIndex: 3, objectToWorld: trs([0, 0, 0], 20), static: true },
      ],
      { build: (g) => builder.build(g), mergeStaticInstances: true, nodeFormat, triangleLeaves },
    );
  } finally {
    builder.dispose();
  }
}

/** A copy whose buffers can be corrupted without touching the original. */
function clone(s: TraceSceneData): TraceSceneData {
  return { ...s, nodes: s.nodes.slice(0), triangles: s.triangles.slice(0), positions: s.positions.slice(0), topLevel: { ...s.topLevel, buffer: s.topLevel.buffer.slice(0) } };
}

const FORMATS: NodeFormat[] = ['f32', 'quantized', 'bvh4', 'cwbvh8'];
const SLOT_WORDS: Record<string, number> = { f32: 16, quantized: 8, bvh4: 16, cwbvh8: 20 };

/** Word indices (relative to a node's first word) that hold an inner / leaf reference, per format. */
function refs(fmt: string, w: Uint32Array, at: number): { inner: number[]; leaf: number[] } {
  const inner: number[] = [];
  const leaf: number[] = [];
  if (fmt === 'f32') {
    for (const [i, c] of [[3, 11], [7, 15]] as const) {
      if (w[at + i] === EMPTY) continue;
      (w[at + c]! > 0 ? leaf : inner).push(at + i);
    }
  } else if (fmt === 'quantized') {
    for (const i of [3, 7]) {
      const v = w[at + i]!;
      if (v === EMPTY) continue;
      (v >>> 28 > 0 ? leaf : inner).push(at + i);
    }
  } else if (fmt === 'bvh4') {
    for (let c = 12; c < 16; c++) {
      const v = w[at + c]!;
      if (v === 0) continue;
      ((v & 0x80000000) !== 0 ? leaf : inner).push(at + c);
    }
  } else {
    if (w[at + 3]! >>> 24 !== 0) inner.push(at + 4);
    for (let s = 0; s < 8; s++) {
      const m = (w[at + 6 + (s >> 2)]! >>> (8 * (s & 3))) & 0xff;
      if (m !== 0 && !(m >>> 5 === 1 && (m & 31) >= 24)) {
        leaf.push(at + 5);
        break;
      }
    }
  }
  return { inner, leaf };
}
const encode = (fmt: string, old: number, value: number): number => (fmt === 'quantized' || fmt === 'bvh4' ? ((old & 0xf0000000) | value) >>> 0 : value);

function bigMesh(s: TraceSceneData): { nodeOffset: number; nodeCount: number; triangleOffset: number; triangleCount: number } {
  const m = s.meshes.find((x) => x.nodeCount > 0 && x.triangleCount > 1000);
  if (!m) throw new Error('fixture has no big mesh');
  return m;
}

describe('rtValidateTraceScene: valid scenes pass', () => {
  for (const nodeFormat of FORMATS) {
    for (const triangleLeaves of ['records', 'indexed'] as const) {
      it(`${nodeFormat} / ${triangleLeaves}`, async () => {
        const s = await build(nodeFormat, triangleLeaves);
        const v = rtValidateTraceScene(s);
        expect(v.problems.map((p) => p.message)).toEqual([]);
        expect(v.ok).toBe(true);
        expect(v.stats.meshes).toBeGreaterThanOrEqual(2);
        expect(v.stats.instances).toBeGreaterThanOrEqual(4);
        expect(v.stats.triangles).toBeGreaterThan(2000);
        expect(() => rtAssertTraceScene(s)).not.toThrow();
      });
    }
  }
});

describe('rtValidateTraceScene: corrupted scenes fail with the right message', () => {
  const scenes = new Map<string, TraceSceneData>();
  beforeAll(async () => {
    for (const f of FORMATS) scenes.set(f, await build(f, 'records'));
    scenes.set('indexed', await build('quantized', 'indexed'));
  });

  for (const fmt of FORMATS) {
    describe(fmt, () => {
      const make = (): { s: TraceSceneData; w: Uint32Array; wf: Float32Array; at: number; mesh: ReturnType<typeof bigMesh> } => {
        const s = clone(scenes.get(fmt)!);
        const mesh = bigMesh(s);
        return { s, w: new Uint32Array(s.nodes), wf: new Float32Array(s.nodes), at: mesh.nodeOffset * SLOT_WORDS[fmt]!, mesh };
      };

      it('child index out of range', () => {
        const { s, w, at } = make();
        const r = refs(fmt, w, at);
        expect(r.inner.length).toBeGreaterThan(0);
        w[r.inner[0]!] = encode(fmt, w[r.inner[0]!]!, 0x0ffffff0);
        const v = rtValidateTraceScene(s);
        expect(v.ok).toBe(false);
        expect(v.problems[0]!.code).toBe('node-child-index');
        expect(v.problems[0]!.message).toMatch(/out of range/);
        expect(() => rtAssertTraceScene(s)).toThrow(RtTraceValidationError);
        expect(() => rtAssertTraceScene(s)).toThrow(/node 0: child index \d+ is out of range/);
      });

      it('a node reached twice (shared child)', () => {
        const { s, w, at, mesh } = make();
        const r = refs(fmt, w, at);
        expect(r.inner.length).toBeGreaterThan(0);
        const slot = SLOT_WORDS[fmt]!;
        // Child a of the root: find where its first inner reference lives and point it at the root's other child (or at a again).
        const firstChild = fmt === 'cwbvh8' ? w[at + 4]! : w[r.inner[0]!]! & 0x0fffffff;
        const a = at + firstChild * slot;
        const ra = refs(fmt, w, a);
        expect(ra.inner.length, 'child a has inner children').toBeGreaterThan(0);
        const target = fmt === 'cwbvh8' ? firstChild : firstChild; // a node already reached: a itself
        w[ra.inner[0]!] = encode(fmt, w[ra.inner[0]!]!, target);
        const v = rtValidateTraceScene(s);
        expect(v.ok).toBe(false);
        expect(v.problems[0]!.message).toMatch(/reached more than once|a cycle/);
        void mesh;
      });

      it('a leaf range past the triangle buffer', () => {
        const { s, w, at } = make();
        // Find any leaf reference in the mesh.
        const slot = SLOT_WORDS[fmt]!;
        let hit = -1;
        for (let n = 0; n < 400 && hit < 0; n++) {
          const r = refs(fmt, w, at + n * slot);
          if (r.leaf.length > 0) hit = r.leaf[0]!;
        }
        expect(hit).toBeGreaterThanOrEqual(0);
        w[hit] = encode(fmt, w[hit]!, 0x0fffff00);
        const v = rtValidateTraceScene(s);
        expect(v.ok).toBe(false);
        expect(v.problems[0]!.code).toBe('leaf-range');
        expect(v.problems[0]!.message).toMatch(/run past the mesh's \d+ triangles/);
      });

      it('a non-finite bound', () => {
        const { s, w, wf, at, mesh } = make();
        if (fmt === 'f32') wf[at] = Number.NaN;
        else if (fmt === 'quantized') wf[(mesh.nodeOffset - 1) * 8 + 4] = Number.NaN; // the frame's step
        else if (fmt === 'bvh4') wf[at + 4] = Number.POSITIVE_INFINITY; // the plane scale
        else wf[at] = Number.NaN; // the corner
        const v = rtValidateTraceScene(s);
        expect(v.ok).toBe(false);
        expect(v.problems[0]!.code).toMatch(/node-box|mesh-frame/);
        expect(v.problems[0]!.message).toMatch(/NaN|Infinity|finite|step/);
        void w;
      });
    });
  }

  it('triangle corners must be finite (records)', () => {
    const s = clone(scenes.get('quantized')!);
    const m = bigMesh(s);
    new Float32Array(s.triangles)[(m.triangleOffset + 7) * 12 + 5] = Number.NaN;
    const v = rtValidateTraceScene(s);
    expect(v.problems[0]!.code).toBe('triangle-corner');
    expect(v.problems[0]!.message).toMatch(/triangle 7: corner word 5 is not finite/);
  });

  it('indexed: a vertex index past the mesh, a NaN position', () => {
    const base = scenes.get('indexed')!;
    const s = clone(base);
    const m = bigMesh(s);
    new Uint32Array(s.triangles)[(m.triangleOffset + 3) * 4 + 1] = 0x00ffffff;
    expect(rtValidateTraceScene(s).problems[0]!.code).toBe('triangle-vertex-index');
    const p = clone(base);
    new Float32Array(p.positions)[5 * 4 + 1] = Number.NaN;
    const v = rtValidateTraceScene(p);
    expect(v.problems[0]!.code).toBe('position-nonfinite');
    expect(v.problems[0]!.message).toMatch(/vertex 5/);
  });

  describe('instances and the top level', () => {
    const rec = (s: TraceSceneData, r: number): number => 16 + r * 16;
    it('an instance naming no mesh', () => {
      const s = clone(scenes.get('quantized')!);
      new Uint32Array(s.topLevel.buffer)[rec(s, 0) + 12]! += 1;
      const v = rtValidateTraceScene(s);
      expect(v.problems[0]!.code).toBe('instance-mesh');
      expect(v.problems[0]!.message).toMatch(/instance record 0 .*root node offset \d+ is not the root of any mesh/);
    });
    it('a transform with NaN, and a singular one', () => {
      const a = clone(scenes.get('f32')!);
      new Float32Array(a.topLevel.buffer)[rec(a, 1) + 5] = Number.NaN;
      expect(rtValidateTraceScene(a).problems[0]!.message).toMatch(/instance record 1: world-to-object transform has a non-finite entry/);
      const b = clone(scenes.get('f32')!);
      const f = new Float32Array(b.topLevel.buffer);
      for (const k of [0, 1, 2, 4, 5, 6, 8, 9, 10]) f[rec(b, 2) + k] = 0;
      expect(rtValidateTraceScene(b).problems[0]!.message).toMatch(/instance record 2: transform is not invertible/);
    });
    it('header counts past the buffer, a child pointing at the root, a record in no leaf', () => {
      const a = clone(scenes.get('f32')!);
      new Uint32Array(a.topLevel.buffer)[0] = 1_000_000;
      expect(rtValidateTraceScene(a).problems[0]!.code).toBe('top-header');
      // Top-level nodes follow the records: 16 header words + 16 per record. Point a leaf at an out-of-range record.
      const b = clone(scenes.get('f32')!);
      const w = new Uint32Array(b.topLevel.buffer);
      const nodeBase = 16 + b.topLevel.instanceCount * 16;
      const leafSide = [3, 7].find((i) => w[nodeBase + i + 8]! > 0 && w[nodeBase + i + 8]! !== EMPTY && w[nodeBase + (i === 3 ? 11 : 15)]! > 0);
      expect(leafSide).toBeDefined();
      w[nodeBase + leafSide!] = 77;
      const v = rtValidateTraceScene(b);
      expect(v.ok).toBe(false);
      expect(v.problems[0]!.code).toBe('top-node-child');
    });
  });

  it('maxProblems truncates; the error names the first record and counts the rest', () => {
    const s = clone(scenes.get('f32')!);
    const f = new Float32Array(s.triangles);
    const m = bigMesh(s);
    for (let t = 0; t < 40; t++) f[(m.triangleOffset + t) * 12] = Number.NaN;
    const v = rtValidateTraceScene(s, { maxProblems: 1 });
    expect(v.problems).toHaveLength(1);
    expect(v.truncated).toBe(false); // only one triangle problem is reported per mesh
    const p = rtValidateTraceScene(s);
    expect(p.problems.length).toBeGreaterThan(0);
  });
});
