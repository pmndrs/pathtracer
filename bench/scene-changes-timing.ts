// CPU cost of the change-list update (P1.4b) on a Sponza scene copy: full rebuild vs updateSceneCopy, per kind of change. Needs `node bench/assets/fetch.ts`.
// Run: node bench/scene-changes-timing.ts (quote the load average it prints; best effort only, not a result). Each case alternates two states A and B, so every call really changes something,
// and checks the final copy against a rebuild (fingerprint).
import { loadGltfTriangles } from './scenes/gltf-loader.ts';
import { buildSceneCopy, type SceneCopyInput } from '../packages/raytracer/src/scene/scene-copy.ts';
import { updateSceneCopy, type SceneCopyChanges } from '../packages/raytracer/src/scene/scene-update.ts';
import { cpus, loadavg } from 'node:os';

const root = new URL('./assets/downloads/sponza/Sponza.gltf', import.meta.url).pathname;
const plain = loadGltfTriangles(root);
const quad = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]), indices: new Uint32Array([0, 1, 2, 0, 2, 3]), normals: new Float32Array([0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0]) };
const T = (x: number, y: number, z: number, s = 1) => [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1];
const meshes = [{ positions: plain.mesh.positions, indices: plain.mesh.indices, normals: plain.mesh.normals }, quad];
const med = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] as number;
const stat = (t: number[]) => `${med(t).toFixed(3)} (${Math.min(...t).toFixed(3)}..${Math.max(...t).toFixed(3)})`;

const scene = (o: { x?: number; wall?: number; lamp?: number; lampVisible?: boolean; sun?: number } = {}): SceneCopyInput => ({
  meshes,
  instances: [
    { meshIndex: 0, instanceIndex: 0, objectToWorld: T(0, 0, 0), material: 0 },
    { meshIndex: 1, instanceIndex: 1, objectToWorld: T(o.x ?? 1, 2, 0, 0.5), material: 1 },
    { meshIndex: 1, instanceIndex: 2, objectToWorld: T(-1, 3, 0, 0.5), material: 1, visible: o.lampVisible ?? true },
  ],
  materials: [{ baseColor: [o.wall ?? 0.7, 0.7, 0.7] }, { emissionColor: [20, 20, o.lamp ?? 20] }],
  sun: { direction: [0.3, -0.8, 0.4], irradiance: [o.sun ?? 3, 3, 3] },
  environment: { radiance: [0.5, 0.6, 0.8] },
});

const cases: Array<{ name: string; a: SceneCopyInput; b: SceneCopyInput; changes: SceneCopyChanges }> = [
  { name: 'move one instance (emissive quad, radius unchanged)', a: scene({ x: 1 }), b: scene({ x: 1.7 }), changes: { instances: [1] } },
  { name: 'plain material edit (the wall colour)', a: scene({ wall: 0.7 }), b: scene({ wall: 0.4 }), changes: { materials: [0] } },
  { name: 'emitter material edit (both lamps relit)', a: scene({ lamp: 20 }), b: scene({ lamp: 8 }), changes: { materials: [1] } },
  { name: 'emissive instance hidden / shown (light table rebuilt)', a: scene({ lampVisible: true }), b: scene({ lampVisible: false }), changes: { instances: [2] } },
  { name: 'sun edit (light table rebuilt)', a: scene({ sun: 3 }), b: scene({ sun: 5 }), changes: { lights: true } },
];

console.log('sponza triangles', plain.stats.triangles);
for (const c of cases) {
  const copy = buildSceneCopy(c.a);
  console.log(`\n${c.name}; table ${copy.table.byteLength} B, data ${(copy.data.byteLength / 2 ** 20).toFixed(1)} MiB`);
  const full: number[] = [];
  const upd: number[] = [];
  const updNoFp: number[] = [];
  let path = '';
  for (let r = 0; r < 12; r++) {
    const target = r % 2 === 0 ? c.b : c.a;
    let t = performance.now();
    buildSceneCopy(target);
    full.push(performance.now() - t);
    t = performance.now();
    const u = updateSceneCopy(copy, target, c.changes);
    upd.push(performance.now() - t);
    path = u.path;
  }
  for (let r = 0; r < 12; r++) {
    const target = r % 2 === 0 ? c.b : c.a;
    const t = performance.now();
    updateSceneCopy(copy, target, c.changes, { fingerprint: false });
    updNoFp.push(performance.now() - t);
  }
  // 12 + 12 alternations end in state A; verify against a rebuild (the no-fingerprint run left the old fingerprint, so compare words).
  const check = buildSceneCopy(c.a);
  const equalWords = copy.table.every((v, i) => v === check.table[i]) && copy.table.length === check.table.length && copy.data.length === check.data.length && copy.data.every((v, i) => v === check.data[i]);
  console.log(`  full rebuild            ms ${stat(full)}`);
  console.log(`  update (${path})${' '.repeat(Math.max(1, 14 - path.length))}ms ${stat(upd)}`);
  console.log(`  update, no fingerprint  ms ${stat(updNoFp)}`);
  console.log('  words equal to a rebuild:', equalWords);
}
console.log('\nnode', process.version, 'cpus', cpus().length, 'loadavg', loadavg().map((x) => x.toFixed(1)).join(' '));
