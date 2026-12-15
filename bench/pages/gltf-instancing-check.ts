/**
 * gltf-instancing-check (S8, V880-V882): `loadGltf` with `instancing: 'bake'` against `'keep'` through the whole renderer. Correctness only, no timing.
 *
 * A Khronos model whose nodes reuse a mesh is read twice, once baked to world space and once as one local-space mesh plus an instance per node, then rendered at the same seed
 * (sky + sun, no emissive mesh, so both images draw the same random numbers and differ only through float rounding of the transformed vertices and the tree shape):
 * per pixel, a pixel is "edge" when a neighbour of the baked image differs a lot (a silhouette or an edge shared by two triangles can pick the other of the two);
 * everything else must agree to float noise. The gates are the image's relMSE, its mean and the share of non-edge pixels that moved by more than 1%
 * (a different last bit of a vertex is a different discrete choice after a glossy bounce: 10 of 36864 at maxDepth 6, 0 at maxDepth 1-2 unmirrored; a mirrored instance at maxDepth 1 still moves ~0.1% of the pixels by 1-5% in a glossy highlight, V882). `mirror=1` turns two instances of the shared mesh into mirrors (one pure, one with a non-uniform scale): the baked scene flips
 * their winding in the loader, the kept one pairs them with the mirror twin of the mesh.
 *
 * Args: model=/bench/assets/downloads/tier1/AnisotropyRotationTest/AnisotropyRotationTest.glb  spp=64  size=256  mirror=1  tol=1e-5 (relMSE keep vs bake)  maxDepth=1
 *       edgeRadius=2 (a pixel within this many pixels of a 25% luminance step of the baked image is an edge pixel)  upload=1 writes the two PFMs
 */
import { buildGpuScene, detectCaps, isGlb, loadGltf, parseGlb, requestDeviceForCaps } from '@pmndrs/raytracer';
import type { GltfJson, GltfSceneInput } from '@pmndrs/raytracer';
import { PtMegakernel, ptSceneOptions } from '@pmndrs/pathtracer';
import type { PtLookAtCamera } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, uploadImage, watchDevice } from '../runner/page-client.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
const problems: string[] = [];
const metrics: Record<string, number> = {};
const notes: Record<string, unknown> = {};

function dataUri(bytes: Uint8Array): string {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return `data:application/octet-stream;base64,${btoa(s)}`;
}

/** The model as a .gltf JSON (its GLB BIN as a data: URI) with the mirror edits applied, so `loadGltf` can read it twice from bytes. */
function asEditedGltf(bytes: Uint8Array, mirror: string): { bytes: Uint8Array; edited: string[] } {
  const edited: string[] = [];
  let json: GltfJson, bin: Uint8Array | undefined;
  if (isGlb(bytes)) ({ json, bin } = parseGlb(bytes));
  else json = JSON.parse(new TextDecoder().decode(bytes)) as GltfJson;
  if (bin && json.buffers?.[0]) json.buffers[0].uri = dataUri(bin);
  if (mirror !== '0') {
    const uses = new Map<number, number[]>();
    json.nodes?.forEach((n, i) => { if (n.mesh !== undefined) uses.set(n.mesh, [...(uses.get(n.mesh) ?? []), i]); });
    const shared = [...uses.values()].find((v) => v.length >= 3);
    if (!shared) throw new Error('mirror=1: the model has no mesh with 3 or more nodes');
    const a = json.nodes![shared[1]!]!, b = json.nodes![shared[2]!]!;
    // mirror=1: a pure mirror (x) and a mirror with a non-uniform scale; mirror=pure / scale: only one of the two ideas (to bisect a difference).
    const sx = mirror === 'scale' ? 1.3 : -1, by = mirror === 'pure' ? 1 : mirror === 'scale' ? 0.8 : -0.8, bx = mirror === 'pure' ? 1 : 1.4;
    a.scale = [sx * (a.scale?.[0] ?? 1), a.scale?.[1] ?? 1, a.scale?.[2] ?? 1];
    b.scale = [bx * (b.scale?.[0] ?? 1), by * (b.scale?.[1] ?? 1), b.scale?.[2] ?? 1];
    edited.push(`node ${shared[1]} scale ${a.scale.join(',')}`, `node ${shared[2]} scale ${b.scale.join(',')}`);
  }
  return { bytes: new TextEncoder().encode(JSON.stringify(json)), edited };
}

function cameraFor(input: GltfSceneInput): PtLookAtCamera {
  const { min, max } = input.bounds;
  const c = [0, 1, 2].map((k) => 0.5 * (min[k]! + max[k]!));
  const r = 0.5 * Math.hypot(max[0]! - min[0]!, max[1]! - min[1]!, max[2]! - min[2]!);
  const d = 2.2 * r;
  return { position: [c[0]! + 0.35 * d, c[1]! + 0.3 * d, c[2]! + 0.9 * d], target: [c[0]!, c[1]!, c[2]!], up: [0, 1, 0], yFovDeg: 40 };
}

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 64);
  const size = numberArg(args, 'size', 256);
  const tol = numberArg(args, 'tol', 1e-5);
  const maxDepth = numberArg(args, 'maxDepth', 1);
  const mirrorArg = args.mirror ?? '0';
  const mirror = mirrorArg !== '0';
  const model = args.model ?? '/bench/assets/downloads/tier1/AnisotropyRotationTest/AnisotropyRotationTest.glb';
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(adapter);
  const { device, caps } = await requestDeviceForCaps(adapter, detectCaps(adapter), { label: 'gltf-instancing-check' });
  deviceErrors = watchDevice(device);

  const response = await fetch(model);
  if (!response.ok) throw new Error(`${model}: HTTP ${response.status}`);
  const { bytes, edited } = asEditedGltf(new Uint8Array(await response.arrayBuffer()), mirrorArg);
  notes.edited = edited;

  const images: Float32Array[] = [];
  let camera: PtLookAtCamera | undefined;
  for (const instancing of ['bake', 'keep'] as const) {
    const input = await loadGltf(bytes, { instancing, normals: (args.normals as 'shading' | 'geometric' | undefined) ?? 'shading', ...(args.tangents ? { tangents: args.tangents === '1' } : {}) });
    input.environment = { radiance: [0.55, 0.65, 0.85] };
    input.sun = { direction: [-0.45, -0.8, -0.35], irradiance: [3, 2.9, 2.6], angularRadius: 0.00465 };
    camera ??= cameraFor(input);
    metrics[`${instancing}_meshes`] = input.meshes.length;
    metrics[`${instancing}_instances`] = input.instances.length;
    metrics[`${instancing}_triangles`] = input.gltf.stats.triangles;
    metrics[`${instancing}_stored_triangles`] = input.meshes.reduce((n, m) => n + (m.indices?.length ?? m.positions.length / 3) / 3, 0);
    const scene = await buildGpuScene(device, input, { label: `gltf-instancing-${instancing}` });
    const pt = await PtMegakernel.create(device, caps, ptSceneOptions(scene, {}));
    pt.setScene(scene.trace, scene.buffers);
    pt.setFilm(size, size);
    pt.setCamera(camera);
    pt.setLimits({ maxDepth });
    pt.setSeed(11);
    let encoder = device.createCommandEncoder();
    pt.reset(encoder);
    device.queue.submit([encoder.finish()]);
    encoder = device.createCommandEncoder();
    pt.encode(encoder, spp);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    const image = await pt.readImage();
    images.push(Float32Array.from(image.data as ArrayLike<number>));
    if (args.upload === '1') await uploadImage(`gltf-instancing-${instancing}`, { width: image.width, height: image.height, channels: 4, data: image.data });
    pt.destroy();
    scene.destroy();
  }

  // Per pixel: relative difference of the largest channel, split into edge pixels (a baked 4-neighbour differs from it by more than 25%) and the rest.
  const [a, b] = images as [Float32Array, Float32Array];
  const n = size * size;
  const lum = (img: Float32Array, i: number) => (img[i * 4]! + img[i * 4 + 1]! + img[i * 4 + 2]!) / 3;
  let edge = 0, off = 0, maxOff = 0, maxEdge = 0, sumA = 0, sumB = 0, nonFinite = 0, differing = 0;
  let offSq = 0, denomSq = 0;
  const over: Record<number, number> = {};
  const edgeRadius = numberArg(args, 'edgeRadius', 2);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      let d = 0;
      for (let c = 0; c < 3; c++) {
        const u = a[i * 4 + c]!, v = b[i * 4 + c]!;
        if (!Number.isFinite(u) || !Number.isFinite(v)) { nonFinite++; continue; }
        d = Math.max(d, Math.abs(u - v) / Math.max(Math.abs(u), Math.abs(v), 0.02));
        offSq += (u - v) ** 2; denomSq += u * u;
      }
      sumA += lum(a, i); sumB += lum(b, i);
      if (d > 0) differing++;
      let isEdge = false;
      for (let dy = -edgeRadius; dy <= edgeRadius && !isEdge; dy++) {
        for (let dx = -edgeRadius; dx <= edgeRadius; dx++) {
          const xx = x + dx, yy = y + dy;
          if ((dx === 0 && dy === 0) || xx < 0 || yy < 0 || xx >= size || yy >= size) continue;
          const j = yy * size + xx;
          if (Math.abs(lum(a, i) - lum(a, j)) > 0.25 * Math.max(lum(a, i), lum(a, j), 0.02)) { isEdge = true; break; }
        }
      }
      if (isEdge) { edge++; maxEdge = Math.max(maxEdge, d); } else { off++; maxOff = Math.max(maxOff, d); for (const t of [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]) if (d > t) over[t] = (over[t] ?? 0) + 1; }
    }
  }
  metrics.pixels = n;
  metrics.pixels_differing = differing;
  metrics.edge_pixels = edge;
  metrics.edge_share = edge / n;
  metrics.max_rel_diff_off_edge = maxOff;
  for (const t of [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]) metrics[`off_edge_over_${t}`] = over[t] ?? 0;
  metrics.max_rel_diff_edge = maxEdge;
  metrics.rel_mse = offSq / Math.max(denomSq, 1e-30);
  metrics.mean_bake = sumA / n;
  metrics.mean_keep = sumB / n;
  metrics.mean_rel_diff = (sumB - sumA) / Math.max(sumA, 1e-30);
  metrics.non_finite = nonFinite;
  if (nonFinite) problems.push(`${nonFinite} non-finite values`);
  // Gates: the image as a whole (relMSE, mean), and the few pixels whose path diverged after a glossy bounce (a different last bit of a vertex is a different discrete choice).
  if (metrics.rel_mse! > tol) problems.push(`relMSE ${metrics.rel_mse!.toExponential(2)} > tol ${tol}`);
  if (Math.abs(metrics.mean_rel_diff!) > 1e-4) problems.push(`mean differs by ${(100 * metrics.mean_rel_diff!).toFixed(4)}%`);
  if ((over[1e-2] ?? 0) / n > 2e-3) problems.push(`${over[1e-2]} pixels away from edges differ by more than 1%`);
  if (metrics.keep_instances! <= metrics.bake_instances!) problems.push('keep produced no extra instances: the model does not reuse a mesh');
  await drainDevice(device);
  reportResult(
    { scene: model.split('/').pop() ?? model, renderer: 'ours', config: { spp, size, mirror, maxDepth, tol }, valid: problems.length === 0 && deviceErrors.length === 0, metrics, notes: { problems, ...notes } },
    { adapter: adapterSummary, deviceErrors },
  );
  if (problems.length) throw new Error(`gltf-instancing-check:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
