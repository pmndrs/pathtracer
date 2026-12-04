/**
 * shootout-export: writes one denoiser shoot-out capture (den's CAPTURE-FORMAT) from the real-time kernel, with a many-sample reference per pose.
 * Design: docs/internal/design/denoiser-shootout.md section 2.
 *
 *   cd <den> && tools/gpu-lock.sh "<id> export" timeout 600 env PT_CAPTURE_ROOT=C:/dev/pt-shootout node <pt>/bench/runner/run.ts \
 *     --page shootout-export --gpu nvidia --no-lock --no-csv --load-wait 0 --timeout 590000 --args scene=sponza-lamps path=still frames=48
 *
 * Args: scene=sponza-lamps|sponza-glossy|cornell|...  path=still|orbit|switch  frames=48  refSpp=<max reference spp; default 2048 still / switch, 256 orbit>
 *       minSpp=64  budget=470 (seconds of page wall time the capture may take: the reference spp is lowered to the largest power of two that fits)
 *       jitter=centre|upscaler (upscaler: frame f is traced at offset f of the upscaler's own sequence for `ratio`, default 2; the offset is in the frame's
 *       camera.jitter and the reference is averaged over the pixel area)  path=strafe (sideways move, one pose per frame)
 *       guides=jittered|centre (jitter=upscaler only; centre: the guide buffers depth, viewz, normal, roughness, motion, motion_z, albedo and f0 come from a
 *       second trace at the pixel centre, the radiance stays jittered and demodulated by its own hit; name gets -cguides)
 *       phaseRef=<spp> (jitter=upscaler, path=still: also writes diffuse_phase_ref, the reference traced at the frame's own jitter offset, one per phase)
 *       switchFrame=24  name=<capture folder, default pt-<scene>-<path>>  res=960x540 (a scene whose film is not 16:9 uses its film)
 *
 * The kernel is the real-time preset (frame planes, blue noise, maxDepth 2, no Russian roulette, engine jitter fixed at the pixel centre). Every frame is one
 * 1-spp sample at seed 1 and frame index f; the reference of a pose is the mean of R samples of the same kernel at the same pixel centre (planes 0 and 1), so it is
 * the expectation of the same demodulated estimator. The writer is den's `CaptureWriter`; the runner's create-only endpoint receives the files (`PT_CAPTURE_ROOT`).
 */
import type { PtLookAtCamera, PtMegakernel, PtFrame } from '@pmndrs/pathtracer';
import { DEFAULT_LIGHT_SELECTION, LIGHT_RECORD_VEC4S, MATERIAL_RECORD_VEC4S, PACKED_TABLE_BASE_VEC4S, buildAliasTable, lightSelectionWeights, packLight, packMaterial, type RtLight } from '@pmndrs/raytracer';
import { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';
import { getArgs, numberArg, reportError, reportResult, watchDevice } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getScene } from '../scenes/index.ts';
import { isInterior, loadInterior } from '../scenes/interiors.ts';
import { PIPE_FAR, PIPE_NEAR, projectionMatrix, viewMatrix, worldMatrix } from '../realtime/chain-math.ts';
import { generateJitterSequence, getJitterPhaseCount } from '@pmndrs/upscaler/core';
import { captureName, poseCount, shootoutFrames, type ShootoutPath } from '../realtime/shootout-paths.ts';

declare const __BENCH_RT_CAPTURE__: string | null | undefined;

/** The part of den's `CaptureWriter` (tools/rt-capture/src/writer.ts) this page uses; the module is loaded by URL at run time. */
interface CaptureWriterLike {
  begin(meta: Record<string, unknown>): Promise<void>;
  writeFrame(frame: { reset: boolean; camera: Record<string, unknown>; extra?: Record<string, unknown> }, buffers: Record<string, Float32Array | { data: Float32Array; channels: number }>): Promise<void>;
  finish(): Promise<{ path: string; frames: number }>;
}

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

const scaled = (v: readonly number[], k: number): [number, number, number] => [v[0]! * k, v[1]! * k, v[2]! * k];

/** Scales the interior lamps (triangle lights and the emission of their materials) in the packed scene copy, as `updateDaylight` does (bench/nrc/daylight-controls.ts), with no DOM. */
function setLamps(adapter: PtMegakernelAdapter, device: GPUDevice, scale: number): void {
  const { copy, sceneBuffers } = adapter.debug;
  const packed = sceneBuffers.packed;
  if (!packed || copy.lights.length === 0) throw new Error('setLamps: the scene copy is not packed or has no lights');
  const lights = copy.lights.map((light): RtLight => (light.kind === 'triangle' ? { ...light, radiance: scaled(light.radiance, scale), power: light.power * scale } : light));
  // A light that is off is never picked; if everything is off the table as built stays (every light then returns zero).
  const weights = lightSelectionWeights(lights, DEFAULT_LIGHT_SELECTION);
  const alias = weights.some((w) => w > 0) ? buildAliasTable(weights) : copy.alias;
  const records = new Uint32Array(lights.length * LIGHT_RECORD_VEC4S * 4);
  lights.forEach((light, i) => packLight(light, alias.pmf[i]!, alias.prob[i]!, alias.alias[i]!, records, i * LIGHT_RECORD_VEC4S * 4));
  const tableByte = (vec4: number) => (PACKED_TABLE_BASE_VEC4S + vec4) * 16;
  device.queue.writeBuffer(packed, tableByte(copy.sections.lights), records);
  const record = new Uint32Array(MATERIAL_RECORD_VEC4S * 4);
  copy.materials.forEach((material, i) => {
    if (!(material.emissionLuminance > 0)) return;
    packMaterial(scale === 1 ? material : { ...material, emissionColor: scaled(material.emissionColor, scale), emissionLuminance: material.emissionLuminance * scale }, record, 0);
    device.queue.writeBuffer(packed, tableByte(copy.sections.materials + i * MATERIAL_RECORD_VEC4S), record);
  });
}

const SUM_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> planes : array<vec4f>;
@group(0) @binding(1) var<storage, read_write> sum : array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id : vec3u) {
  if (id.x < arrayLength(&sum)) { sum[id.x] = sum[id.x] + planes[id.x]; }
}`;

interface Converted {
  buffers: Record<string, Float32Array | { data: Float32Array; channels: number }>;
  identityMaxRel: number;
  flippedNormals: number;
  nonFinite: number;
  skyPixels: number;
  beyondFar: number;
}

/** One noisy frame plus its reference means (rgb of planes 0 / 1, `N * 4` floats each) -> den's buffers. */
function convert(frame: PtFrame, refDiffuse: Float32Array, refSpecular: Float32Array, camera: PtLookAtCamera, width: number, height: number): Converted {
  const n = width * height;
  const proj = projectionMatrix(camera.yFovDeg, width / height, PIPE_NEAR, PIPE_FAR);
  const world = worldMatrix(camera);
  const eye = camera.position;
  const depth = new Float32Array(n);
  const viewz = new Float32Array(n);
  const normal = new Float32Array(3 * n);
  const roughness = new Float32Array(n);
  const motion = new Float32Array(2 * n);
  const motionZ = new Float32Array(n);
  const albedo = new Float32Array(3 * n);
  const f0 = new Float32Array(3 * n);
  const diffuse = new Float32Array(3 * n);
  const specular = new Float32Array(3 * n);
  const diffuseHit = new Float32Array(n);
  const specularHit = new Float32Array(n);
  const diffuseRef = new Float32Array(3 * n);
  const specularRef = new Float32Array(3 * n);
  const emission = new Float32Array(3 * n);
  let identityMaxRel = 0;
  let flipped = 0;
  let nonFinite = 0;
  let sky = 0;
  let beyondFar = 0;
  const fin = (v: number) => {
    if (Number.isFinite(v)) return v;
    nonFinite++;
    return 0;
  };
  for (let i = 0; i < n; i++) {
    const px = i % width;
    const py = (i - px) / width;
    for (let c = 0; c < 3; c++) {
      diffuse[3 * i + c] = fin(frame.diffuse[4 * i + c]!);
      specular[3 * i + c] = fin(frame.specular[4 * i + c]!);
      albedo[3 * i + c] = fin(frame.albedo[4 * i + c]!);
      f0[3 * i + c] = fin(frame.specularFactor[4 * i + c]!);
      emission[3 * i + c] = fin(frame.emission[4 * i + c]!);
      diffuseRef[3 * i + c] = fin(refDiffuse[4 * i + c]!);
      specularRef[3 * i + c] = fin(refSpecular[4 * i + c]!);
      // plane identity on the noisy sample: diffuse * albedo + specular * f0 + emission = radiance
      const lhs = frame.radiance[4 * i + c]!;
      const rhs = diffuse[3 * i + c]! * albedo[3 * i + c]! + specular[3 * i + c]! * f0[3 * i + c]! + emission[3 * i + c]!;
      const rel = Math.abs(lhs - rhs) / Math.max(Math.abs(lhs), 1e-2);
      if (rel > identityMaxRel) identityMaxRel = rel;
    }
    diffuseHit[i] = fin(frame.diffuse[4 * i + 3]!);
    specularHit[i] = fin(frame.specular[4 * i + 3]!);
    roughness[i] = Math.min(1, Math.max(0, fin(frame.motionRoughness[4 * i + 2]!)));
    motion[2 * i] = fin(frame.motionRoughness[4 * i]!);
    motion[2 * i + 1] = fin(frame.motionRoughness[4 * i + 1]!);
    motionZ[i] = fin(frame.motionRoughness[4 * i + 3]!);
    const vz = fin(frame.normalViewZ[4 * i + 3]!);
    if (!(vz < 0)) {
      // sky / miss: depth 1, viewz -far, normal 0
      sky++;
      depth[i] = 1;
      viewz[i] = -PIPE_FAR;
      continue;
    }
    if (vz < -PIPE_FAR) beyondFar++;
    viewz[i] = vz;
    depth[i] = Math.min(1, Math.max(0, (proj[10]! * vz + proj[14]!) / -vz));
    // world position of the pixel centre, for the "normal faces the camera" flip
    const nx = ((px + 0.5) / width) * 2 - 1;
    const ny = 1 - ((py + 0.5) / height) * 2;
    const vx = (nx * -vz) / proj[0]!;
    const vy = (ny * -vz) / proj[5]!;
    const wx = world[0]! * vx + world[4]! * vy + world[8]! * vz + world[12]!;
    const wy = world[1]! * vx + world[5]! * vy + world[9]! * vz + world[13]!;
    const wz = world[2]! * vx + world[6]! * vy + world[10]! * vz + world[14]!;
    let nxw = fin(frame.normalViewZ[4 * i]!);
    let nyw = fin(frame.normalViewZ[4 * i + 1]!);
    let nzw = fin(frame.normalViewZ[4 * i + 2]!);
    if (nxw * (eye[0] - wx) + nyw * (eye[1] - wy) + nzw * (eye[2] - wz) < 0) {
      nxw = -nxw;
      nyw = -nyw;
      nzw = -nzw;
      flipped++;
    }
    normal[3 * i] = nxw;
    normal[3 * i + 1] = nyw;
    normal[3 * i + 2] = nzw;
  }
  return {
    buffers: { depth, viewz, normal, roughness, motion, motion_z: motionZ, albedo, f0, diffuse, diffuse_hitt: diffuseHit, diffuse_ref: diffuseRef, specular, specular_hitt: specularHit, specular_ref: specularRef, emission: { data: emission, channels: 3 } },
    identityMaxRel,
    flippedNormals: flipped,
    nonFinite,
    skyPixels: sky,
    beyondFar,
  };
}

try {
  const args = getArgs();
  const sceneName = args.scene ?? 'sponza-lamps';
  const path = (args.path ?? 'still') as ShootoutPath;
  if (!['still', 'orbit', 'switch', 'strafe'].includes(path)) throw new Error(`path=${path}: still | orbit | switch | strafe`);
  const jitterMode = args.jitter ?? 'centre';
  if (jitterMode !== 'centre' && jitterMode !== 'upscaler') throw new Error(`jitter=${jitterMode}: centre | upscaler`);
  const jittered = jitterMode === 'upscaler';
  const ratio = numberArg(args, 'ratio', 2);
  const jitterSeq = jittered ? generateJitterSequence(getJitterPhaseCount(ratio)) : [[0, 0] as [number, number]];
  const jitterOf = (f: number): [number, number] => jitterSeq[f % jitterSeq.length]!;
  const guidesMode = args.guides ?? 'jittered';
  if (guidesMode !== 'jittered' && guidesMode !== 'centre') throw new Error(`guides=${guidesMode}: jittered | centre`);
  const centreGuides = jittered && guidesMode === 'centre';
  const phaseSpp = jittered && path === 'still' ? numberArg(args, 'phaseRef', 0) : 0;
  /** Sample positions of the reference inside the pixel (jittered captures): the pixel-area average is what a history over the jitter converges to. */
  const areaSeq = generateJitterSequence(1024);
  const frameCount = numberArg(args, 'frames', 48);
  const switchFrame = numberArg(args, 'switchFrame', Math.floor(frameCount / 2));
  const wantSpp = numberArg(args, 'refSpp', path === 'orbit' || path === 'strafe' ? 256 : 2048);
  const minSpp = numberArg(args, 'minSpp', 64);
  const budget = numberArg(args, 'budget', 470);
  const maxDepth = 2;
  if (typeof __BENCH_RT_CAPTURE__ !== 'string') throw new Error('den checkout not found: the runner could not locate tools/rt-capture (link the denoiser package)');
  const { CaptureWriter } = (await import(/* @vite-ignore */ `${__BENCH_RT_CAPTURE__}/writer.ts`)) as { CaptureWriter: new (device: GPUDevice, name: string) => CaptureWriterLike };

  const scene = isInterior(sceneName) ? await loadInterior(sceneName) : getScene(sceneName);
  const wide = Math.abs(scene.film.width / scene.film.height - 16 / 9) < 0.01;
  const [width, height] = wide ? ((args.res ?? '960x540').split('x').map(Number) as [number, number]) : [scene.film.width, scene.film.height];
  const n = width * height;
  const list = shootoutFrames(path, scene.camera as PtLookAtCamera, frameCount, switchFrame);
  const poses = poseCount(list);
  const lampsUsed = path === 'switch';
  const name = args.name ?? captureName(scene.name, path) + (jittered ? '-jitter' : '') + (centreGuides ? '-cguides' : '');

  // the kernel: real-time preset, engine jitter (fixed at the pixel centre), megakernel
  const adapter = new PtMegakernelAdapter({ nee: true, mode: 'realtime', scenePacking: 'packed', maxDepth, rrStartDepth: 0, cameraJitter: 'engine' });
  await adapter.load(scene);
  const device = adapter.gpuContext!.device;
  deviceErrors = watchDevice(device);
  adapterSummary = adapter.gpuContext!.summary;
  const kernel = adapter.renderer as PtMegakernel;
  kernel.setFilm(width, height);
  kernel.setLimits({ maxDepth, rrStartDepth: 0 });
  kernel.setCameraJitter(0, 0);

  const sumModule = device.createShaderModule({ code: SUM_WGSL });
  const sumPipeline = device.createComputePipeline({ layout: 'auto', compute: { module: sumModule, entryPoint: 'main' } });
  const refSum = device.createBuffer({ size: 2 * n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const refRead = device.createBuffer({ size: 2 * n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const sumGroup = device.createBindGroup({ layout: sumPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: kernel.frameBuffers.planes, offset: 0, size: 2 * n * 16 } }, { binding: 1, resource: { buffer: refSum } }] });

  let lampsNow = 1;
  const applyLamps = (scale: 0 | 1) => {
    if (!lampsUsed || scale === lampsNow) return;
    setLamps(adapter, device, scale);
    lampsNow = scale;
  };

  /** One noisy 1-spp frame at seed 1, frame index f. */
  const noisy = async (f: number, jitter: [number, number] = jitterOf(f)): Promise<PtFrame> => {
    const fr = list[f]!;
    applyLamps(fr.lamps);
    kernel.setCamera(fr.camera);
    kernel.setPrevCamera(f === 0 ? fr.camera : list[f - 1]!.camera);
    kernel.setCameraJitter(...jitter);
    kernel.setSeed(1);
    kernel.setFrameIndex(f);
    const e = device.createCommandEncoder();
    kernel.encode(e, 1);
    device.queue.submit([e.finish()]);
    return kernel.readFrame();
  };

  /** The mean of `spp` samples of planes 0 and 1 at one pose (8 per submit, one batch in flight). Returns the two planes as `n * 4` floats each. */
  const reference = async (camera: PtLookAtCamera, spp: number, seed: number, at?: [number, number]): Promise<{ diffuse: Float32Array; specular: Float32Array }> => {
    kernel.setCamera(camera);
    kernel.setPrevCamera(camera);
    kernel.setCameraJitter(...(at ?? [0, 0]));
    kernel.setSeed(seed);
    kernel.setFrameIndex(0);
    {
      const e = device.createCommandEncoder();
      e.clearBuffer(refSum);
      device.queue.submit([e.finish()]);
    }
    // the jitter is read once per submit, so a jittered reference uses small batches: spp / 4 positions inside the pixel
    const batch = jittered && !at ? 4 : 8;
    for (let done = 0; done < spp; done += batch) {
      if (jittered && !at) kernel.setCameraJitter(...areaSeq[(done / batch) % areaSeq.length]!);
      const e = device.createCommandEncoder();
      for (let i = 0; i < Math.min(batch, spp - done); i++) {
        kernel.encode(e, 1);
        const pass = e.beginComputePass();
        pass.setPipeline(sumPipeline);
        pass.setBindGroup(0, sumGroup);
        pass.dispatchWorkgroups(Math.ceil((2 * n) / 64));
        pass.end();
      }
      device.queue.submit([e.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(refSum, 0, refRead, 0, 2 * n * 16);
    device.queue.submit([e.finish()]);
    await refRead.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(refRead.getMappedRange().slice(0));
    refRead.unmap();
    for (let i = 0; i < all.length; i++) all[i] = all[i]! / spp;
    return { diffuse: all.subarray(0, n * 4), specular: all.subarray(n * 4) };
  };

  const pageStart = performance.now();
  const elapsed = () => (performance.now() - pageStart) / 1000;

  // frame 0 (noisy), then the calibration that sizes the reference
  const t0 = performance.now();
  const noisy0 = await noisy(0);
  const noisySeconds = (performance.now() - t0) / 1000;
  // warm up with the pose-0 camera so the timing includes no pipeline start, then time one batch
  const tCal = performance.now();
  const CAL = 64;
  await reference(list[0]!.camera, CAL, 99);
  const msPerSample = (performance.now() - tCal) / CAL;
  const convertSeconds = (() => {
    const t = performance.now();
    convert(noisy0, new Float32Array(n * 4), new Float32Array(n * 4), list[0]!.camera, width, height);
    return (performance.now() - t) / 1000;
  })();
  // time per frame outside the reference: noisy render + readback, conversion, upload (about the same as the readback again)
  const perFrameOther = noisySeconds + convertSeconds + 1.5;
  const projected = (spp: number) => elapsed() + ((poses * spp + (phaseSpp > 0 ? Math.min(jitterSeq.length, frameCount) * phaseSpp : 0)) * msPerSample) / 1000 + frameCount * (perFrameOther + (centreGuides ? noisySeconds : 0));
  let refSpp = Math.max(minSpp, 2 ** Math.floor(Math.log2(wantSpp)));
  while (refSpp > minSpp && projected(refSpp) > budget) refSpp /= 2;
  const projectedSeconds = projected(refSpp);
  console.log(`export ${name}: ${width}x${height}, ${frameCount} frames, ${poses} poses; ${msPerSample.toFixed(2)} ms per reference sample; R = ${refSpp} (wanted ${wantSpp}); projected ${projectedSeconds.toFixed(0)} s of ${budget}`);

  const lamp = { id: 'lamps', type: 'sphere', position: [0, 1, 0] as [number, number, number], radius: 0.07, color: [1, 1, 1] as [number, number, number], shadow: false };
  const writer = new CaptureWriter(device, name);
  await writer.begin({
    scene: `pt-${scene.name}`,
    width,
    height,
    generator: 'pathtracer bench/pages/shootout-export.ts',
    static: true,
    referenceSpp: refSpp,
    demodulation: { diffuse: 'albedo', specular: 'f0' },
    lights: lampsUsed ? [{ ...lamp, intensity: 1 }] : [],
    extra: {
      pt: {
        maxDepth,
        sampler: 'bluenoise',
        jitter: jitterMode,
        ...(centreGuides ? { guides: 'pixel centre (second trace); radiance and its demodulation are the jittered hit' } : {}),
        ...(phaseSpp > 0 ? { phaseReference: `diffuse_phase_ref: ${phaseSpp} spp at the frame's own jitter offset, one per phase` } : {}),
        ...(jittered ? { jitterRatio: ratio, jitterPhases: jitterSeq.length, reference: 'pixel-area average (spp / 4 positions of a centred Halton(2,3))' } : {}),
        frameEmission: 'mirror',
        path,
        frames: frameCount,
        refSeedBase: 1000003,
        noisySeed: 1,
        note: 'one class plane per pixel, the other is 0; f0 is the specular factor (F0), not Karis E; viewz of sky is -far; hit distance 0 = miss or other class',
        ...(lampsUsed ? { switchFrame, lampsGroup: '64 quad lamps over the nave; position and radius are a stand-in for the group' } : {}),
      },
    },
  });

  const refs = new Map<number, { diffuse: Float32Array; specular: Float32Array }>();
  const refSeconds: number[] = [];
  const phaseRefs = new Map<number, Float32Array>();
  let identityMax = 0;
  let flippedTotal = 0;
  let nonFiniteTotal = 0;
  let skyFirst = 0;
  let skyLast = 0;
  let beyondFarTotal = 0;
  for (let f = 0; f < frameCount; f++) {
    const fr = list[f]!;
    const frame = f === 0 ? noisy0 : await noisy(f);
    if (!refs.has(fr.pose)) {
      applyLamps(fr.lamps);
      const t = performance.now();
      refs.set(fr.pose, await reference(fr.camera, refSpp, 1000003 + fr.pose));
      refSeconds.push((performance.now() - t) / 1000);
    }
    // the planes of `frame` were read back before the reference ran, so they are still the noisy sample's
    const ref = refs.get(fr.pose)!;
    if (path === 'orbit' || path === 'strafe') refs.delete(fr.pose - 1); // one pose per frame: keep memory flat
    const c = convert(frame, ref.diffuse, ref.specular, fr.camera, width, height);
    if (centreGuides) {
      const g = convert(await noisy(f, [0, 0]), ref.diffuse, ref.specular, fr.camera, width, height).buffers;
      Object.assign(c.buffers, { depth: g.depth, viewz: g.viewz, normal: g.normal, roughness: g.roughness, motion: g.motion, motion_z: g.motion_z, albedo: g.albedo, f0: g.f0 });
    }
    if (phaseSpp > 0) {
      const ph = f % jitterSeq.length;
      if (!phaseRefs.has(ph)) {
        const r = await reference(fr.camera, phaseSpp, 2000003 + ph, jitterOf(f));
        phaseRefs.set(ph, convert(frame, r.diffuse, r.specular, fr.camera, width, height).buffers.diffuse_ref as Float32Array);
      }
      Object.assign(c.buffers, { diffuse_phase_ref: { data: phaseRefs.get(ph)!, channels: 3 } });
    }
    identityMax = Math.max(identityMax, c.identityMaxRel);
    flippedTotal += c.flippedNormals;
    nonFiniteTotal += c.nonFinite;
    beyondFarTotal += c.beyondFar;
    if (f === 0) skyFirst = c.skyPixels / n;
    if (f === frameCount - 1) skyLast = c.skyPixels / n;
    const view = viewMatrix(fr.camera);
    const projection = projectionMatrix(fr.camera.yFovDeg, width / height, PIPE_NEAR, PIPE_FAR);
    const prev = list[f === 0 ? 0 : f - 1]!.camera;
    await writer.writeFrame(
      {
        reset: f === 0,
        camera: { view: Array.from(view), projection: Array.from(projection), prevView: Array.from(viewMatrix(prev)), prevProjection: Array.from(projection), jitter: jitterOf(f), near: PIPE_NEAR, far: PIPE_FAR, position: [...fr.camera.position] },
        extra: { pathFrame: f, lights: lampsUsed ? [{ ...lamp, intensity: fr.lamps }] : [] },
      },
      c.buffers,
    );
    if (f % 8 === 0) console.log(`frame ${f}/${frameCount} at ${elapsed().toFixed(0)} s`);
  }
  const done = await writer.finish();
  const wall = elapsed();

  const fail: string[] = [];
  if (identityMax >= 1e-4) fail.push(`plane identity max relative error ${identityMax} >= 1e-4`);
  if (nonFiniteTotal > 0) fail.push(`${nonFiniteTotal} non-finite values in the planes`);
  if (fail.length) throw new Error(fail.join('; '));

  reportResult(
    {
      scene: scene.name,
      renderer: 'shootout-export',
      config: { name, path, frames: frameCount, refSpp, maxDepth, width, height },
      valid: deviceErrors.length === 0,
      metrics: {
        frames: done.frames,
        width,
        height,
        reference_spp: refSpp,
        poses,
        ms_per_reference_sample: msPerSample,
        reference_seconds_total: refSeconds.reduce((a, b) => a + b, 0),
        wall_s: wall,
        identity_max_rel_err: identityMax,
        flipped_normals_total: flippedTotal,
        nonfinite_total: nonFiniteTotal,
        sky_fraction_first: skyFirst,
        sky_fraction_last: skyLast,
        beyond_far_pixels: beyondFarTotal,
      },
      notes: { capture: done.path, projected_s: projectedSeconds, wanted_spp: wantSpp, per_frame_other_s: perFrameOther },
    },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
