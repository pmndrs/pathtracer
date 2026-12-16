/**
 * gltf-instancing-scene-check (S8, V915): the BENCH path's kept instancing against baking, through the whole adapter. Correctness only, no timing.
 *
 * `gltf-instancing-baked` and `gltf-instancing-kept` (bench/scenes/ab/gltf-instancing.ts: Khronos AnisotropyRotationTest, one mesh used by six nodes) go through the `pt-megakernel` adapter:
 * the kept scene's web glb holds the mesh once with six matrix nodes, `readGlbNodes` / `glbInstancedMesh` read them back and the scene copy gets six instances over one mesh. Same seed, sky + sun, no
 * emissive mesh, so both images draw the same random numbers and differ only by float rounding of the transformed vertices and the tree shape; the gates and the edge classification are those of
 * `gltf-instancing-check` (the package loader's twin of this page): a pixel is "edge" when a neighbour of the baked image differs a lot, everything else must agree to float noise.
 *
 * The mirrored pair (`scenes=gltf-instancing-mirror-baked,gltf-instancing-mirror-kept`, analytic geometry, no model) agrees only to noise at one seed (a mirrored placement builds its shading frame from
 * the other handedness, so the same random numbers pick other directions: relMSE 8.9e-4 / 5.6e-5 / 1.4e-5 at 64 / 1024 / 4096 spp, falling as 1/spp, means within 3e-5; DIVERGES V917): use spp=1024 tol=1e-4 share=0.05.
 *
 * Needs `node bench/assets/fetch.ts` (the model). Args: spp=64  maxDepth=1  tol=1e-5 (relMSE kept vs baked)  share=2e-3 (non-edge pixels allowed to move by more than 1%)  edgeRadius=2  upload=1 writes the two PFMs  scenes=a,b (default the pair)
 */
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter, uploadImage } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

let adapterSummary: AdapterSummary | null = null;
const problems: string[] = [];
const metrics: Record<string, number> = {};

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 64);
  const tol = numberArg(args, 'tol', 1e-5);
  const share = numberArg(args, 'share', 2e-3);
  const maxDepth = numberArg(args, 'maxDepth', 1);
  const names = (args.scenes ?? 'gltf-instancing-baked,gltf-instancing-kept').split(',');
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);

  const images: Float32Array[] = [];
  let width = 0;
  const notes: Record<string, unknown> = {};
  for (const name of names) {
    const scene = { ...getScene(name), integrator: { ...getScene(name).integrator, maxDepth } };
    const adapter = new PtMegakernelAdapter({});
    await adapter.load(scene);
    const result = await adapter.render({ spp });
    const image = result.image;
    width = image.width;
    images.push(Float32Array.from(image.data as ArrayLike<number>));
    notes[`${name}_approximations`] = adapter.approximations;
    metrics[`${name}_instances`] = scene.meshes.reduce((c, m) => c + (m.instances?.length ?? 1), 0);
    if (args.upload === '1') await uploadImage(name, { width: image.width, height: image.height, channels: 4, data: image.data });
    adapter.dispose();
  }

  // Per pixel: relative difference of the largest channel, split into edge pixels (a baked 4-neighbour differs from it by more than 25%) and the rest.
  const [a, b] = images as [Float32Array, Float32Array];
  const size = width;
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
  metrics.mean_baked = sumA / n;
  metrics.mean_kept = sumB / n;
  metrics.mean_rel_diff = (sumB - sumA) / Math.max(sumA, 1e-30);
  metrics.non_finite = nonFinite;
  if (nonFinite) problems.push(`${nonFinite} non-finite values`);
  // Gates: the image as a whole (relMSE, mean), and the few pixels whose path diverged after a glossy bounce (a different last bit of a vertex is a different discrete choice).
  if (metrics.rel_mse! > tol) problems.push(`relMSE ${metrics.rel_mse!.toExponential(2)} > tol ${tol}`);
  if (Math.abs(metrics.mean_rel_diff!) > 1e-4) problems.push(`mean differs by ${(100 * metrics.mean_rel_diff!).toFixed(4)}%`);
  if ((over[1e-2] ?? 0) / n > share) problems.push(`${over[1e-2]} pixels away from edges differ by more than 1%`);
  if (metrics['gltf-instancing-kept_instances'] !== undefined && metrics['gltf-instancing-baked_instances'] !== undefined && metrics['gltf-instancing-kept_instances'] <= metrics['gltf-instancing-baked_instances']) problems.push('the kept scene has no extra instances');
  reportResult(
    { scene: names.join(' vs '), renderer: 'ours', config: { spp, maxDepth, tol, share }, valid: problems.length === 0, metrics, notes: { problems, ...notes } },
    { adapter: adapterSummary, deviceErrors: [] },
  );
  if (problems.length) throw new Error(`gltf-instancing-scene-check:\n${problems.join('\n')}`);
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
