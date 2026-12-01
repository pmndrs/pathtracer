// CPU cost of moving one instance in a Sponza scene copy: full rebuild vs updateSceneCopyInstances (P1.5a). Needs `node bench/assets/fetch.ts`. Run: node bench/scene-update-timing.ts (quote the load average it prints; best effort only).
import { loadGltfTriangles } from './scenes/gltf-loader.ts';
import { buildSceneCopy } from '../packages/raytracer/src/scene/scene-copy.ts';
import { updateSceneCopyInstances } from '../packages/raytracer/src/scene/scene-update.ts';
import { cpus, loadavg } from 'node:os';

const root = new URL('./assets/downloads/sponza/Sponza.gltf', import.meta.url).pathname;
const plain = loadGltfTriangles(root);
const same = loadGltfTriangles(root, { dedupe: 'same-winding' });
const any = loadGltfTriangles(root, { dedupe: 'any' });
console.log('sponza triangles', plain.stats.triangles, 'duplicates dropped: same-winding', same.stats.duplicatesDropped, 'any', any.stats.duplicatesDropped);

const quad = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), normals: new Float32Array([0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0]) };
const T = (x: number, y: number, z: number, s = 1) => [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1];
const med = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] as number;
const ms = (f: () => void, n: number) => {
  const t: number[] = [];
  for (let i = 0; i < n; i++) {
    const s = performance.now();
    f();
    t.push(performance.now() - s);
  }
  return { med: med(t), min: Math.min(...t), max: Math.max(...t) };
};

for (const emissive of [false, true]) {
  const input = (x: number) => ({
    meshes: [{ positions: plain.mesh.positions, indices: plain.mesh.indices, normals: plain.mesh.normals }, quad],
    instances: [
      { meshIndex: 0, instanceIndex: 0, objectToWorld: T(0, 0, 0), material: 0 },
      { meshIndex: 1, instanceIndex: 1, objectToWorld: T(x, 2, 0, 0.5), material: emissive ? 1 : 0 },
    ],
    materials: [{ baseColor: [0.7, 0.7, 0.7] }, { emissionColor: [20, 20, 20] }],
    sun: { direction: [0.3, -0.8, 0.4] as [number, number, number], irradiance: [3, 3, 3] as [number, number, number] },
    environment: { radiance: [0.5, 0.6, 0.8] as [number, number, number] },
  });
  const copy = buildSceneCopy(input(0));
  let k = 0;
  console.log(`\nmover emissive=${emissive}; table ${copy.table.byteLength} B, data ${(copy.data.byteLength / 2 ** 20).toFixed(1)} MiB`);
  const full = ms(() => buildSceneCopy(input(1 + (k++ % 7) * 0.1)), 7);
  k = 0;
  const upd = ms(() => updateSceneCopyInstances(copy, { meshes: input(0).meshes, instances: input(1 + (k++ % 7) * 0.1).instances, changed: [1] }), 25);
  k = 0;
  const updNoFp = ms(() => updateSceneCopyInstances(copy, { meshes: input(0).meshes, instances: input(1 + (k++ % 7) * 0.1).instances, changed: [1] }, { fingerprint: false }), 25);
  console.log('full rebuild      ms median/min/max', full.med.toFixed(1), full.min.toFixed(1), full.max.toFixed(1));
  console.log('update            ms median/min/max', upd.med.toFixed(2), upd.min.toFixed(2), upd.max.toFixed(2), '(with fingerprint)');
  console.log('update, no fprint ms median/min/max', updNoFp.med.toFixed(3), updNoFp.min.toFixed(3), updNoFp.max.toFixed(3));
  const check = buildSceneCopy(input(1.6));
  updateSceneCopyInstances(copy, { meshes: input(0).meshes, instances: input(1.6).instances, changed: [1] });
  console.log('equal to rebuild:', copy.fingerprint === check.fingerprint);
}
console.log('\nnode', process.version, 'cpus', cpus().length, 'loadavg', loadavg().map((x) => x.toFixed(1)).join(' '));
