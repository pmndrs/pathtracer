// CPU cost of `rtValidateTraceScene` (P1.13): builds Sponza (and a Cornell-sized synthetic box) in every node format and times the
// validation against the build. Best effort: it prints the load average next to every number; never a result that decides anything.
//   node bench/validate-cost.ts [repeats=7] [formats=quantized,f32,bvh4,cwbvh8] [leaves=records,indexed]
import { readFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { buildTraceScene, createMeshBvhBuilder } from '@pmndrs/bvh';
import type { NodeFormat, TriangleLeaves } from '@pmndrs/bvh';
import { loadGltf, rtValidateTraceScene } from '@pmndrs/raytracer';
import { ASSETS_DIR as assetsDir } from './scenes/assets-dir.ts';

const arg = (k: string, d: string): string => process.argv.find((a) => a.startsWith(`${k}=`))?.slice(k.length + 1) ?? d;
const repeats = Number(arg('repeats', '7'));
const formats = arg('formats', 'quantized,f32,bvh4,cwbvh8').split(',') as NodeFormat[];
const leavesList = arg('leaves', 'records,indexed').split(',') as TriangleLeaves[];

const dir = `${assetsDir}/downloads/sponza`;
const localFetch = async (url: string): Promise<Response> => {
  const path = decodeURIComponent(new URL(url).pathname);
  return new Response(readFileSync(path));
};
const input = await loadGltf(new URL(`file://${dir}/Sponza.gltf`), { textures: false, fetch: localFetch });
const meshes = input.meshes.map((m) => ({ positions: m.positions, indices: m.indices ? Uint32Array.from(m.indices) : null }));
const triangles = meshes.reduce((n, m) => n + (m.indices ? m.indices.length : m.positions.length / 3) / 3, 0);
console.log(`sponza: ${meshes.length} meshes, ${input.instances.length} instances, ${triangles} triangles; load1 ${loadavg()[0]!.toFixed(1)}`);

const median = (v: number[]): number => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)]!;
for (const nodeFormat of formats) {
  for (const triangleLeaves of leavesList) {
    const builder = createMeshBvhBuilder({ worker: 'never' });
    const t0 = performance.now();
    const data = await buildTraceScene(meshes, input.instances.map((i) => ({ ...i, static: true })), { build: (g) => builder.build(g), mergeStaticInstances: true, nodeFormat, triangleLeaves });
    const buildMs = performance.now() - t0;
    builder.dispose();
    const times: number[] = [];
    let last = rtValidateTraceScene(data);
    for (let i = 0; i < repeats; i++) {
      const t = performance.now();
      last = rtValidateTraceScene(data);
      times.push(performance.now() - t);
    }
    const mb = (data.nodes.byteLength + data.triangles.byteLength + data.topLevel.buffer.byteLength + data.positions.byteLength) / 1048576;
    console.log(
      `${nodeFormat.padEnd(9)} ${triangleLeaves.padEnd(8)} ok=${last.ok} buffers ${mb.toFixed(1)} MiB, nodes ${last.stats.nodes}, tris ${last.stats.triangles} | build ${buildMs.toFixed(0)} ms | validate median ${median(times).toFixed(1)} ms (min ${Math.min(...times).toFixed(1)}, max ${Math.max(...times).toFixed(1)}, n=${repeats}) | load1 ${loadavg()[0]!.toFixed(1)}`,
    );
    if (!last.ok) console.log('  first problem:', last.problems[0]!.scope, last.problems[0]!.message);
  }
}
