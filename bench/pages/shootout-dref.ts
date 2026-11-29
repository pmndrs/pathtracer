/**
 * shootout-dref: the display-resolution reference of a jittered shoot-out capture, for scoring a denoiser's output AFTER the upscaler
 * (den docs/research/rt-denoiser/results/JITTER-NATIVE-BENCH.md, "score after the upscaler").
 *
 *   cd <den> && tools/gpu-lock.sh "<id> dref" timeout 600 env PT_CAPTURE_ROOT=C:/dev/pt-shootout node <pt>/bench/runner/run.ts \
 *     --page shootout-dref --gpu nvidia --no-lock --no-csv --load-wait 0 --timeout 590000 --args scene=sponza-white path=still frames=64 res=640x360
 *
 * Args: scene, path, frames, res, ratio (default 2) as shootout-export (same poses);  spp=<wanted, default 2048>  minSpp=16  budget=470
 *       first=<first pose, default 0>  count=<poses, default all from first>, or poses=<a,b,c> (a list)  (a moving path can be split over several
 *       runs, or only some poses rendered well: the capture of a run that does not start at pose 0 is named ...-dref-p<first>; every frame
 *       carries its `pose` in the manifest)
 *       name=<capture folder, default pt-<scene>-<path>-jitter-dref>
 *
 * Writes one capture at res x ratio with one frame per pose and two buffers, `beauty_ref_a` and `beauty_ref_b` (3 channels each): two INDEPENDENT
 * halves of the reference (spp / 2 samples each, different seeds and different sub-pixel positions). Each is the mean over its samples of
 * diffuse x albedo (planes 0 and 4 of the same sample, so texture and edge detail inside the pixel are averaged as the eye would see them), with the
 * sample positions spread over the DISPLAY pixel's area (a centred Halton(2,3), 4 samples per position). The reference is their mean; a scorer that
 * multiplies (x - a) by (x - b) gets the squared error against the true image with the reference's own noise cancelled (at 1280x720 a 1024-sample
 * reference still reads 6 to 10 % mean absolute error against a noise-free picture). Same kernel as the export (real-time preset, maxDepth 2,
 * no Russian roulette). `camera.jitter` is [0, 0]: the reference has no jitter.
 */
import type { PtLookAtCamera, PtMegakernel } from '@pmndrs/pathtracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { getArgs, numberArg, reportError, reportResult, watchDevice } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getScene } from '../scenes/index.ts';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import { PIPE_FAR, PIPE_NEAR, projectionMatrix, viewMatrix } from '../realtime/chain-math.ts';
import { generateJitterSequence } from '@pmndrs/upscaler/core';
import { captureName, poseCount, shootoutFrames, type ShootoutPath } from '../realtime/shootout-paths.ts';

declare const __BENCH_RT_CAPTURE__: string | null | undefined;

interface CaptureWriterLike {
  begin(meta: Record<string, unknown>): Promise<void>;
  writeFrame(frame: { reset: boolean; camera: Record<string, unknown>; extra?: Record<string, unknown> }, buffers: Record<string, { data: Float32Array; channels: number }>): Promise<void>;
  finish(): Promise<{ path: string; frames: number }>;
}

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

/** sum[i] += diffuse[i] * albedo[i] (planes 0 and 4 of the frame planes; `sum` has one vec4 per pixel). */
const SUM_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> planes : array<vec4f>;
@group(0) @binding(1) var<storage, read_write> sum : array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id : vec3u) {
  let n = arrayLength(&sum);
  if (id.x < n) { sum[id.x] = sum[id.x] + vec4f(planes[id.x].rgb * planes[4u * n + id.x].rgb, 1.0); }
}`;

try {
  const args = getArgs();
  const sceneName = args.scene ?? 'sponza-white';
  const path = (args.path ?? 'still') as ShootoutPath;
  if (!['still', 'orbit', 'strafe'].includes(path)) throw new Error(`path=${path}: still | orbit | strafe`);
  const ratio = numberArg(args, 'ratio', 2);
  const frameCount = numberArg(args, 'frames', 64);
  const wantSpp = numberArg(args, 'spp', 2048);
  const minSpp = numberArg(args, 'minSpp', 16);
  const budget = numberArg(args, 'budget', 470);
  const maxDepth = 2;
  if (typeof __BENCH_RT_CAPTURE__ !== 'string') throw new Error('den checkout not found: the runner could not locate tools/rt-capture (link the denoiser package)');
  const { CaptureWriter } = (await import(/* @vite-ignore */ `${__BENCH_RT_CAPTURE__}/writer.ts`)) as { CaptureWriter: new (device: GPUDevice, name: string) => CaptureWriterLike };

  const scene = isInterior(sceneName) ? await loadInterior(sceneName) : getScene(sceneName);
  const wide = Math.abs(scene.film.width / scene.film.height - 16 / 9) < 0.01;
  const [renderW, renderH] = wide ? ((args.res ?? '960x540').split('x').map(Number) as [number, number]) : [scene.film.width, scene.film.height];
  const width = Math.round(renderW * ratio);
  const height = Math.round(renderH * ratio);
  const n = width * height;
  const list = shootoutFrames(path, scene.camera as PtLookAtCamera, frameCount);
  const poses = poseCount(list);
  const first = numberArg(args, 'first', 0);
  const count = Math.min(numberArg(args, 'count', poses - first), poses - first);
  if (!(first >= 0 && count >= 1)) throw new Error(`first=${first} count=${count}: outside the ${poses} poses`);
  const poseList = args.poses ? args.poses.split(',').map(Number) : Array.from({ length: count }, (_, i) => first + i);
  if (poseList.some((p) => !(p >= 0 && p < poses))) throw new Error(`poses=${args.poses}: outside the ${poses} poses`);
  const name = args.name ?? `${captureName(scene.name, path)}-jitter-dref${poseList[0]! > 0 ? `-p${poseList[0]}` : ''}`;
  const cameraOf = (pose: number): PtLookAtCamera => list.find((f) => f.pose === pose)!.camera;

  const adapter = new PtMegakernelAdapter({ nee: true, mode: 'realtime', scenePacking: 'packed', maxDepth, rrStartDepth: 0, cameraJitter: 'engine' });
  await adapter.load(scene);
  const device = adapter.gpuContext!.device;
  deviceErrors = watchDevice(device);
  adapterSummary = adapter.gpuContext!.summary;
  const kernel = adapter.renderer as PtMegakernel;
  kernel.setFilm(width, height);
  kernel.setLimits({ maxDepth, rrStartDepth: 0 });

  const sumPipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: SUM_WGSL }), entryPoint: 'main' } });
  const sum = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const read = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const sumGroup = device.createBindGroup({ layout: sumPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: kernel.frameBuffers.planes, offset: 0, size: 5 * n * 16 } }, { binding: 1, resource: { buffer: sum } }] });
  const areaSeq = generateJitterSequence(1024);

  /** Mean of `spp` samples of diffuse x albedo at one pose, 4 per sub-pixel position (positions from `offset` on). Returns rgb, `n * 3` floats. */
  const reference = async (camera: PtLookAtCamera, spp: number, seed: number, offset = 0): Promise<Float32Array> => {
    kernel.setCamera(camera);
    kernel.setPrevCamera(camera);
    kernel.setSeed(seed);
    kernel.setFrameIndex(0);
    {
      const e = device.createCommandEncoder();
      e.clearBuffer(sum);
      device.queue.submit([e.finish()]);
    }
    for (let done = 0; done < spp; done += 4) {
      kernel.setCameraJitter(...areaSeq[(offset + done / 4) % areaSeq.length]!);
      const e = device.createCommandEncoder();
      for (let i = 0; i < Math.min(4, spp - done); i++) {
        kernel.encode(e, 1);
        const pass = e.beginComputePass();
        pass.setPipeline(sumPipeline);
        pass.setBindGroup(0, sumGroup);
        pass.dispatchWorkgroups(Math.ceil(n / 64));
        pass.end();
      }
      device.queue.submit([e.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(sum, 0, read, 0, n * 16);
    device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    const out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[3 * i + c] = Number.isFinite(all[4 * i + c]!) ? all[4 * i + c]! / spp : 0;
    return out;
  };

  const pageStart = performance.now();
  const elapsed = () => (performance.now() - pageStart) / 1000;
  await reference(cameraOf(poseList[0]!), 8, 98); // pipeline start
  const tCal = performance.now();
  const CAL = 32;
  await reference(cameraOf(poseList[0]!), CAL, 99);
  const msPerSample = (performance.now() - tCal) / CAL;
  const projected = (spp: number) => elapsed() + (poseList.length * spp * msPerSample) / 1000 + poseList.length * 1.0;
  let spp = Math.max(minSpp, 2 ** Math.floor(Math.log2(wantSpp))); // a power of two >= 16: both halves are whole batches of 4
  while (spp > minSpp && projected(spp) > budget) spp /= 2;
  console.log(`dref ${name}: ${width}x${height}, poses ${poseList.join(',')}; ${msPerSample.toFixed(2)} ms per sample; spp = ${spp} (wanted ${wantSpp}); projected ${projected(spp).toFixed(0)} s of ${budget}`);

  const writer = new CaptureWriter(device, name);
  await writer.begin({
    scene: `pt-${scene.name}`,
    width,
    height,
    generator: 'pathtracer bench/pages/shootout-dref.ts',
    static: true,
    referenceSpp: spp,
    demodulation: { diffuse: 'albedo', specular: 'f0' },
    lights: [],
    extra: { pt: { maxDepth, sampler: 'bluenoise', path, frames: frameCount, renderWidth: renderW, renderHeight: renderH, ratio, firstPose: poseList[0], poses: poseList, refSeedBase: [3000003, 4000003], reference: 'beauty_ref_a / _b = two independent halves (spp / 2 each) of the mean of diffuse x albedo per sample, positions spread over the display pixel (centred Halton(2,3), 4 samples per position); no jitter' } },
  });
  let nonZero = 0;
  for (let i = 0; i < poseList.length; i++) {
    const pose = poseList[i]!;
    const camera = cameraOf(pose);
    const a = await reference(camera, spp / 2, 3000003 + pose, 0);
    const b = await reference(camera, spp / 2, 4000003 + pose, 512);
    if (i === 0) for (let k = 0; k < a.length; k++) if (a[k]! > 0 && b[k]! > 0) nonZero++;
    const projection = projectionMatrix(camera.yFovDeg, width / height, PIPE_NEAR, PIPE_FAR);
    const view = viewMatrix(camera);
    await writer.writeFrame({ reset: i === 0, camera: { view: Array.from(view), projection: Array.from(projection), prevView: Array.from(view), prevProjection: Array.from(projection), jitter: [0, 0], near: PIPE_NEAR, far: PIPE_FAR, position: [...camera.position] }, extra: { pose } }, { beauty_ref_a: { data: a, channels: 3 }, beauty_ref_b: { data: b, channels: 3 } });
    if (i % 8 === 0) console.log(`pose ${pose} at ${elapsed().toFixed(0)} s`);
  }
  const done = await writer.finish();
  if (nonZero === 0) throw new Error('the reference of the first pose is all zero');
  reportResult(
    { scene: scene.name, renderer: 'shootout-dref', config: { name, path, frames: frameCount, spp, maxDepth, width, height, first, count }, valid: deviceErrors.length === 0, metrics: { frames: done.frames, width, height, reference_spp: spp, ms_per_sample: msPerSample, wall_s: elapsed() }, notes: { capture: done.path, wanted_spp: wantSpp } },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
