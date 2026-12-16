// P1.13: `rtValidateTraceScene` accepts real scenes in every node format (Cornell and the quad-light box from the Tier 0 descriptions, Sponza from
// the download when present) and the corrupted copies of one real scene fail with a message that names the record.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { buildTraceScene, createMeshBvhBuilder } from '@pmndrs/bvh';
import type { NodeFormat, TraceSceneData, TriangleLeaves } from '@pmndrs/bvh';
import { loadGltf, rtAssertTraceScene, rtValidateTraceScene } from '@pmndrs/raytracer';
import { describe, expect, it } from 'vitest';
import { ASSETS_DIR } from './assets-dir.ts';
import { getScene } from './index.ts';
import { sceneDescToCopyInput } from './to-scene-copy.ts';

type Meshes = Parameters<typeof buildTraceScene>[0];
type Instances = Parameters<typeof buildTraceScene>[1];

async function build(meshes: Meshes, instances: Instances, nodeFormat: NodeFormat, triangleLeaves: TriangleLeaves): Promise<TraceSceneData> {
  const builder = createMeshBvhBuilder({ worker: 'never' });
  try {
    return await buildTraceScene(meshes, instances, { build: (g) => builder.build(g), mergeStaticInstances: true, nodeFormat, triangleLeaves });
  } finally {
    builder.dispose();
  }
}

const FORMATS: NodeFormat[] = ['quantized', 'f32', 'bvh4', 'cwbvh8'];

describe('Tier 0 scenes validate in every node format', () => {
  for (const name of ['cornell', 'quad-light']) {
    for (const nodeFormat of FORMATS) {
      for (const triangleLeaves of ['records', 'indexed'] as const) {
        it(`${name} ${nodeFormat} ${triangleLeaves}`, async () => {
          const input = sceneDescToCopyInput(getScene(name));
          const meshes = input.meshes.map((m) => ({ positions: m.positions, indices: m.indices ? Uint32Array.from(m.indices) : null }));
          const instances = input.instances.map((i) => ({ ...i, static: true })) as unknown as Instances;
          const data = await build(meshes, instances, nodeFormat, triangleLeaves);
          const v = rtValidateTraceScene(data);
          expect(v.problems.map((p) => `${p.scope}: ${p.message}`)).toEqual([]);
          expect(v.stats.triangles).toBeGreaterThan(0);
        });
      }
    }
  }
});

const SPONZA = `${ASSETS_DIR}/downloads/sponza/Sponza.gltf`;
describe.skipIf(!existsSync(SPONZA))('Sponza (file scene)', () => {
  const load = async (nodeFormat: NodeFormat, triangleLeaves: TriangleLeaves) => {
    const localFetch = async (url: string): Promise<Response> => new Response(readFileSync(fileURLToPath(url)));
    const input = await loadGltf(pathToFileURL(SPONZA), { textures: false, fetch: localFetch });
    const meshes = input.meshes.map((m) => ({ positions: m.positions, indices: m.indices ? Uint32Array.from(m.indices) : null }));
    return build(meshes, input.instances.map((i) => ({ ...i, static: true })) as unknown as Instances, nodeFormat, triangleLeaves);
  };

  for (const nodeFormat of FORMATS) {
    it(`valid: ${nodeFormat}`, async () => {
      const data = await load(nodeFormat, 'records');
      const v = rtValidateTraceScene(data);
      expect(v.problems.map((p) => `${p.scope}: ${p.message}`)).toEqual([]);
      expect(v.stats.triangles).toBeGreaterThan(200_000);
    }, 60_000);
  }

  it('a child pointing past the node range fails, naming the node', async () => {
    const data = await load('quantized', 'records');
    const nodes = new Uint32Array(data.nodes.slice(0));
    const g = data.mergedGroups[0] ?? data.meshes.find((m) => m.nodeCount > 0)!;
    nodes[g.nodeOffset * 8 + 3] = 0x0ffffff0; // the root's left reference: inner node 268435440
    expect(() => rtAssertTraceScene({ ...data, nodes: nodes.buffer })).toThrow(/node 0: child index 268435440 is out of range/);
  }, 60_000);
});
