/**
 * Research track N, N5: ORT-Web and WebNN comparison rows for the N2 tables (not a backend). Same network, same weights (exported from
 * our MlpEngine after a few Adam steps), same inputs, every arm checked against the f64 oracle and against our own output.
 *
 *  - Inference: ours (portable tiled kernel, buffer hooks), ORT-Web (WebGPU EP, ONNX graph built in code, sharing our GPUDevice,
 *    input and output stay in GPU buffers), WebNN (one graph of gemm + relu, tensors written / read through script).
 *  - Training step: ours, and WebNN as ONE graph (forward + backward + Adam, weights and moments in, updated ones out).
 *    ORT-Web 1.31 ships no training build (no `onnxruntime-web/training` entry, no `TrainingSession`), so there is no ORT training row.
 *
 * Timing (best effort unless the run record says otherwise): enough dispatches to fill `sampleMs`, queued back to back, then ONE wait (ours and ORT:
 * `onSubmittedWorkDone`; WebNN: `readTensor` of the output), wall clock, rounds interleaved A B B A across arms, min and median over
 * rounds, reported per million queries (inference) and per step (training). Ours also reports GPU timestamps of one pass (the N2 number).
 * The WebNN rows pay the hand-off through script (`writeTensor` once, `readTensor` once per sample) amortised over those dispatches.
 *
 * Args: infer=tiled|portable|sgm (our inference kernel; default tiled)  network=default|compact  type=f32|f16 (operand type of every arm)  rows=16384 (queries per inference dispatch)  batch=16384 (training batch)
 *       warm=20 (Adam steps before the weights are exported)  repeats=5 (rounds)  sampleMs=100 (each sample queues dispatches for at least this long)  maxInner=256  arms=ours,ort,webnn  trainArms=ours,webnn
 *       parityRows=256  parityBatch=1024  paritySteps=3  gemmC=zero|none (WebNN gemm bias; default zero on Windows)  parity=strict|report  seed=1
 */

import {
  AdamState,
  BUFFER_HOOKS_INFER,
  BUFFER_HOOKS_TRAIN,
  DEFAULT_TRAIN,
  MLP_SHAPES,
  MlpEngine,
  Rng,
  batchGradient,
  encodeImage,
  forward,
  initWeights,
  layerCount,
  layerIn,
  layerOffset,
  layerOut,
  type Precision,
  type MlpShape,
} from '@pathtracer/mlp';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { forwardArmOptions, gradientArmOptions, inferArmOptions, networkArg, readBuffer, requestMlpDevice, storageBuffer } from './mlp-common.ts';
import { buildOnnxMlp, floatToHalf, halfBitsToFloat } from '../mlp-arms/onnx-model.ts';
import {
  WEBNN_TRAIN_NAMES,
  buildWebnnInference,
  buildWebnnTrainStep,
  type WebnnBuilder,
  type WebnnContext,
  type WebnnGraph,
  type WebnnTensor,
  type WebnnType,
} from '../mlp-arms/webnn-graphs.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] ?? NaN;

/** max |gpu - cpu| over max |cpu| of the first n values. */
function relError(gpu: ArrayLike<number>, cpu: ArrayLike<number>, n = cpu.length): number {
  let scale = 0;
  let worst = 0;
  for (let i = 0; i < n; i++) {
    scale = Math.max(scale, Math.abs(cpu[i] as number));
    const e = Math.abs((gpu[i] as number) - (cpu[i] as number));
    worst = Number.isFinite(e) ? Math.max(worst, e) : Infinity;
  }
  return worst / Math.max(scale, 1e-30);
}

/** p99 of |gpu - cpu| over max |cpu| (Adam's sign flips near zero gradients make the max noisy, as in mlp-check). */
function p99Error(gpu: ArrayLike<number>, cpu: ArrayLike<number>): number {
  let scale = 0;
  for (let i = 0; i < cpu.length; i++) scale = Math.max(scale, Math.abs(cpu[i] as number));
  const errors = Array.from({ length: cpu.length }, (_, i) => Math.abs((gpu[i] as number) - (cpu[i] as number)) / Math.max(scale, 1e-30)).sort((a, b) => a - b);
  return errors[Math.floor(errors.length * 0.99)] ?? 0;
}

interface TimedArm {
  name: string;
  /** Queues `n` dispatches (no wait). */
  run(n: number): Promise<void>;
  /** Waits until everything queued has finished. */
  sync(): Promise<void>;
}

/**
 * A B B A rounds over the arms; returns wall ms per dispatch, one list per arm. Each arm queues enough dispatches per sample to take at least
 * `sampleMs` (calibrated from a single-dispatch sample), because the page clock steps by 0.1 ms and one wait costs the same for 1 or 50 dispatches.
 */
async function timeArms(arms: TimedArm[], rounds: number, sampleMs: number, maxInner: number): Promise<{ times: Record<string, number[]>; inner: Record<string, number> }> {
  const out: Record<string, number[]> = Object.fromEntries(arms.map((a) => [a.name, []]));
  const inner: Record<string, number> = {};
  for (const arm of arms) {
    await arm.run(2);
    await arm.sync();
    const start = performance.now();
    await arm.run(1);
    await arm.sync();
    inner[arm.name] = Math.min(maxInner, Math.max(1, Math.ceil(sampleMs / Math.max(performance.now() - start, 0.05))));
  }
  for (let r = 0; r < rounds; r++) {
    for (const arm of r % 2 === 0 ? arms : [...arms].reverse()) {
      const count = inner[arm.name] as number;
      const start = performance.now();
      await arm.run(count);
      await arm.sync();
      (out[arm.name] as number[]).push((performance.now() - start) / count);
    }
  }
  return { times: out, inner };
}

try {
  const args = getArgs();
  const network = networkArg(args.network);
  const shape: MlpShape = MLP_SHAPES[network];
  const type = (args.type ?? 'f32') as 'f32' | 'f16';
  if (type !== 'f32' && type !== 'f16') throw new Error('type must be f32 or f16');
  const webnnType: WebnnType = type === 'f16' ? 'float16' : 'float32';
  const rows = numberArg(args, 'rows', 16384);
  const batch = numberArg(args, 'batch', 16384);
  const warm = numberArg(args, 'warm', 20);
  const repeats = numberArg(args, 'repeats', 5);
  const sampleMs = numberArg(args, 'sampleMs', 100);
  const maxInner = numberArg(args, 'maxInner', 256);
  const inner = 8; // bias constants prepared for the WebNN training arm (reused cyclically)
  const parityRows = Math.min(numberArg(args, 'parityRows', 256), rows);
  const parityBatch = Math.min(numberArg(args, 'parityBatch', 1024), batch);
  const paritySteps = numberArg(args, 'paritySteps', 3);
  const seed = numberArg(args, 'seed', 1);
  const strict = (args.parity ?? 'strict') === 'strict';
  const inferNames = (args.arms ?? 'ours,ort,webnn').split(',').filter(Boolean);
  const trainNames = (args.trainArms ?? 'ours,webnn').split(',').filter(Boolean);
  const gemmC = (args.gemmC ?? (/Windows/.test(navigator.userAgent) ? 'zero' : 'none')) as 'zero' | 'none';
  const metrics: Record<string, number> = {};
  const notes: Record<string, unknown> = {};
  const failures: string[] = [];
  const armErrors: Record<string, string> = {};
  const unavailable = (arm: string, error: unknown) => {
    armErrors[arm] = error instanceof Error ? error.message : String(error);
  };

  const { adapter, device } = await requestMlpDevice();
  adapterSummary = summarizeAdapter(adapter);
  deviceErrors = watchDevice(device);

  // Data: image-encoded random (u, v) inputs, smooth HDR-ish targets. The queue is larger than either batch.
  const n = Math.max(rows, batch);
  const rng = new Rng(seed);
  const inputs = new Float32Array(n * shape.inputs);
  const targets = new Float32Array(n * shape.outputs);
  for (let r = 0; r < n; r++) {
    const u = rng.next();
    const v = rng.next();
    inputs.set(encodeImage(u, v, shape.inputs), r * shape.inputs);
    targets.set([0.2 + 3 * u * u, 0.5 + Math.sin(6 * v), 1 + u * v].slice(0, shape.outputs), r * shape.outputs);
  }

  // Our engine, buffer hooks. `infer=portable` is the old per-record kernel (what rows before 2026-12-25 measured), `sgm` the subgroup matrices.
  const precision: Precision = type;
  const arm = inferArmOptions(args.infer ?? 'tiled', adapter, device, shape, precision, { records: 64, subgroups: 1, tile: 8 });
  const fwdArm = forwardArmOptions('tiled', adapter, device, shape, arm.precision, {});
  const gradArm = gradientArmOptions('tiled', adapter, device, shape, fwdArm.precision);
  const mlp = await MlpEngine.create(device, {
    shape,
    precision: fwdArm.precision,
    capacity: batch,
    inferCapacity: rows,
    train: DEFAULT_TRAIN,
    trainHooks: BUFFER_HOOKS_TRAIN,
    inferHooks: BUFFER_HOOKS_INFER,
    gradient: gradArm.gradient,
    forward: fwdArm.forward,
    forwardOptions: {},
    ...(arm.infer ? { infer: arm.infer } : {}),
    ...(arm.sgm ? { sgm: arm.sgm } : {}),
  });
  const inputBuffer = storageBuffer(device, inputs, 'inputs');
  const targetBuffer = storageBuffer(device, targets, 'targets');
  const outputBuffer = storageBuffer(device, rows * shape.outputs * 4, 'outputs');
  const counts = storageBuffer(device, new Uint32Array([batch, rows, parityBatch, 0]), 'counts');
  const trainHooks = device.createBindGroup({ layout: mlp.trainLayout, entries: [{ binding: 0, resource: { buffer: inputBuffer } }, { binding: 1, resource: { buffer: targetBuffer } }] });
  const inferHooks = device.createBindGroup({ layout: mlp.inferLayout, entries: [{ binding: 0, resource: { buffer: inputBuffer } }, { binding: 2, resource: { buffer: outputBuffer } }] });
  const submitOurs = (f: (e: GPUCommandEncoder) => void) => {
    const e = device.createCommandEncoder();
    f(e);
    device.queue.submit([e.finish()]);
  };
  const trainOurs = (count: number, word: number) => {
    for (let i = 0; i < count; i++) submitOurs((e) => mlp.encodeTrainStep(e, counts, word, trainHooks));
  };

  // Export the weights: a few Adam steps from the initial ones, so the network is not the raw He init.
  const initial = initWeights(shape, seed);
  mlp.uploadWeights(initial);
  trainOurs(warm, 0);
  const weights = await mlp.readWeights('master');
  notes.warmSteps = warm;
  // Our inference uses the T copy the last step derived (f16-rounded in f16 mode); read both the f32 master and our output.

  // ---------------------------------------------------------------- inference
  const oracleOut = new Float64Array(parityRows * shape.outputs);
  for (let r = 0; r < parityRows; r++) oracleOut.set(forward(shape, weights, inputs.subarray(r * shape.inputs, (r + 1) * shape.inputs)).output, r * shape.outputs);
  const oursOut = async () => new Float32Array(await readBuffer(device, outputBuffer, rows * shape.outputs * 4));
  const toBits = (data: Float32Array): Uint16Array => Uint16Array.from(data, floatToHalf);
  const toTyped = (data: Float32Array): ArrayBufferView => (type === 'f16' ? toBits(data) : data);
  const fromTyped = (buf: ArrayBuffer): Float32Array => (type === 'f16' ? Float32Array.from(new Uint16Array(buf), halfBitsToFloat) : new Float32Array(buf));
  const parityTol = type === 'f16' ? 3e-2 : 1e-4;

  const inferArms: TimedArm[] = [];
  let ours: Float32Array | null = null;
  const inferParity: Record<string, { oracle: number; ours: number }> = {};
  const record = (name: string, out: Float32Array) => {
    const oracle = relError(out, oracleOut, parityRows * shape.outputs);
    const vsOurs = ours ? relError(out, ours, rows * shape.outputs) : 0;
    inferParity[name] = { oracle, ours: vsOurs };
    metrics[`infer_${name}_rel_vs_oracle`] = oracle;
    metrics[`infer_${name}_rel_vs_ours`] = vsOurs;
    if (!(oracle <= parityTol)) failures.push(`infer ${name}: rel error vs oracle ${oracle.toExponential(2)} > ${parityTol}`);
  };

  if (inferNames.includes('ours')) {
    submitOurs((e) => mlp.encodeInfer(e, counts, 1, inferHooks));
    ours = await oursOut();
    record('ours', ours);
    inferArms.push({
      name: 'ours',
      run: async (count) => {
        submitOurs((e) => {
          for (let i = 0; i < count; i++) mlp.encodeInfer(e, counts, 1, inferHooks);
        });
      },
      sync: () => device.queue.onSubmittedWorkDone(),
    });
    // GPU timestamps of single passes: the N2 number.
    if (device.features.has('timestamp-query')) {
      const passes = 3 + repeats * 3;
      const querySet = device.createQuerySet({ type: 'timestamp', count: 2 * passes });
      for (let i = 0; i < passes; i++) {
        submitOurs((e) => mlp.encodeInfer(e, counts, 1, inferHooks, { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 }));
      }
      const resolve = device.createBuffer({ size: querySet.count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      submitOurs((e) => e.resolveQuerySet(querySet, 0, querySet.count, resolve, 0));
      const t = new BigUint64Array(await readBuffer(device, resolve));
      const ms = Array.from({ length: passes - 3 }, (_, i) => Number((t[2 * (i + 3) + 1] as bigint) - (t[2 * (i + 3)] as bigint)) / 1e6);
      metrics.infer_ours_gpu_ms_per_mquery_median = (median(ms) * 1e6) / rows;
      metrics.infer_ours_gpu_ms_per_mquery_min = (Math.min(...ms) * 1e6) / rows;
    }
  }

  // ORT-Web, WebGPU EP, on our device.
  let ortSession: { release?: () => Promise<void> } | null = null;
  if (inferNames.includes('ort')) {
    try {
      const ort = await import('onnxruntime-web/webgpu');
      ort.env.wasm.numThreads = 1;
      ort.env.webgpu.powerPreference = 'high-performance';
      const model = buildOnnxMlp({ shape, weights, batch: rows, type: type === 'f16' ? 'float16' : 'float32' });
      const session = await ort.InferenceSession.create(model, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', preferredOutputLocation: { y: 'gpu-buffer' } });
      ortSession = session;
      // ORT 1.31's WebGPU EP is native (Dawn in wasm) and creates its OWN device (`env.webgpu.device` is an output now), so its buffers cannot
      // be shared with ours: the input lives in a buffer on ITS device, uploaded once, and it is the one we wait on.
      const ortDevice = (await ort.env.webgpu.device) as GPUDevice;
      const feedData = type === 'f16' ? toBits(inputs.subarray(0, rows * shape.inputs)) : inputs.subarray(0, rows * shape.inputs);
      const feedBuffer = ortDevice.createBuffer({ size: Math.ceil(feedData.byteLength / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      ortDevice.queue.writeBuffer(feedBuffer, 0, feedData.buffer as ArrayBuffer, feedData.byteOffset, feedData.byteLength);
      notes.ortSharesDevice = ortDevice === device;
      const dims = [rows, shape.inputs];
      const dataType = type === 'f16' ? 'float16' : 'float32';
      const feed = () => ({ x: ort.Tensor.fromGpuBuffer(feedBuffer, { dataType, dims }) });
      const runOnce = async () => {
        const result = await session.run(feed());
        return result.y as { getData(): Promise<ArrayBufferView>; dispose(): void; location: string };
      };
      const first = await runOnce();
      const data = await first.getData();
      const raw = data as unknown as { buffer: ArrayBuffer; byteOffset: number; byteLength: number; length: number };
      // float16 tensors come back as Uint16Array bits (or Float16Array where the browser has one).
      const out = type === 'f16' && !(typeof Float16Array !== 'undefined' && data instanceof Float16Array) ? Float32Array.from(data as unknown as Uint16Array, halfBitsToFloat) : Float32Array.from(data as unknown as Float32Array);
      first.dispose();
      notes.ortOutputLocation = first.location;
      notes.ortVersion = ort.env.versions?.web;
      record('ort', out);
      inferArms.push({
        name: 'ort',
        run: async (count) => {
          for (let i = 0; i < count; i++) (await runOnce()).dispose();
        },
        sync: () => ortDevice.queue.onSubmittedWorkDone(),
      });
    } catch (error) {
      unavailable('ort', error);
    }
  }

  // WebNN: one graph, tensors through script.
  type MlGlobals = { MLGraphBuilder?: new (context: WebnnContext) => WebnnBuilder };
  const ml = (navigator as unknown as { ml?: { createContext(options: { deviceType: string }): Promise<WebnnContext> } }).ml;
  let webnnContext: WebnnContext | null = null;
  const webnnTensors: WebnnTensor[] = [];
  const webnnGraphs: WebnnGraph[] = [];
  const tensor = async (dims: number[], dataType: WebnnType) => {
    const t = await (webnnContext as WebnnContext).createTensor({ dataType, shape: dims, readable: true, writable: true });
    webnnTensors.push(t);
    return t;
  };
  const needWebnn = inferNames.includes('webnn') || trainNames.includes('webnn');
  if (needWebnn) {
    try {
      if (!ml) throw new Error('navigator.ml unavailable (Chrome needs --enable-features=WebMachineLearningNeuralNetwork)');
      const Builder = (globalThis as unknown as MlGlobals).MLGraphBuilder;
      if (!Builder) throw new Error('MLGraphBuilder unavailable');
      webnnContext = await ml.createContext({ deviceType: 'gpu' });
    } catch (error) {
      unavailable('webnn', error);
    }
  }
  const newBuilder = () => new ((globalThis as unknown as MlGlobals).MLGraphBuilder as NonNullable<MlGlobals['MLGraphBuilder']>)(webnnContext as WebnnContext);

  if (webnnContext && inferNames.includes('webnn')) {
    try {
      const context = webnnContext;
      const start = performance.now();
      const graph = await buildWebnnInference(newBuilder(), { shape, weights, rows, type: webnnType, gemmC, toType: toTyped });
      webnnGraphs.push(graph);
      metrics.infer_webnn_graph_build_ms = performance.now() - start;
      const x = await tensor([rows, shape.inputs], webnnType);
      const y = await tensor([rows, shape.outputs], webnnType);
      context.writeTensor(x, toTyped(inputs.subarray(0, rows * shape.inputs)));
      context.dispatch(graph, { x }, { y });
      record('webnn', fromTyped(await context.readTensor(y)));
      inferArms.push({
        name: 'webnn',
        run: async (count) => {
          for (let i = 0; i < count; i++) context.dispatch(graph, { x }, { y });
        },
        sync: async () => {
          await context.readTensor(y);
        },
      });
    } catch (error) {
      unavailable('webnn_infer', error);
    }
  }

  if (inferArms.length) {
    const { times, inner: innerCounts } = await timeArms(inferArms, repeats, sampleMs, maxInner);
    notes.infer_inner = innerCounts;
    for (const [name, list] of Object.entries(times)) {
      metrics[`infer_${name}_ms_per_mquery_min`] = (Math.min(...list) * 1e6) / rows;
      metrics[`infer_${name}_ms_per_mquery_median`] = (median(list) * 1e6) / rows;
      notes[`infer_${name}_ms_per_dispatch`] = list;
    }
  }

  // ---------------------------------------------------------------- training
  const trainArms: TimedArm[] = [];
  const stepsOracle = new AdamState(weights);
  const parityInputs = inputs.subarray(0, parityBatch * shape.inputs);
  const parityTargets = targets.subarray(0, parityBatch * shape.outputs);
  const first = batchGradient(shape, stepsOracle.weights, parityInputs, parityTargets, parityBatch);
  stepsOracle.apply(first.gradient);
  for (let s = 1; s < paritySteps; s++) stepsOracle.apply(batchGradient(shape, stepsOracle.weights, parityInputs, parityTargets, parityBatch).gradient);
  const oracleDelta = Float64Array.from(stepsOracle.weights, (w, i) => w - (weights[i] as number));
  // p99 of the update error, as mlp-check: Adam's sign flips where a gradient is ~0 make the max meaningless (f16 sums: 1.36 here).
  const trainTol = { oursP99: type === 'f16' ? 0.5 : 1e-3, p99: 5e-3 };

  // Ours: from the exported weights, `paritySteps` steps on the first parityBatch records.
  mlp.uploadWeights(weights);
  trainOurs(paritySteps, 2);
  const oursAfter = await mlp.readWeights('master');
  const oursDelta = Float64Array.from(oursAfter, (w, i) => w - (weights[i] as number));
  metrics.train_ours_delta_rel_vs_oracle = relError(oursDelta, oracleDelta);
  metrics.train_ours_delta_p99_vs_oracle = p99Error(oursDelta, oracleDelta);
  if (trainNames.includes('ours')) {
    trainArms.push({
      name: 'ours',
      run: async (count) => trainOurs(count, 0),
      sync: () => device.queue.onSubmittedWorkDone(),
    });
  }

  if (webnnContext && trainNames.includes('webnn')) {
    try {
      const context = webnnContext;
      const layers = layerCount(shape);
      const dimsOf = (l: number) => [layerOut(shape, l), layerIn(shape, l)];
      // Two sets of weight / moment tensors: step k reads one set and writes the other (no copies in between).
      const makeSet = async () => {
        const set: Record<string, WebnnTensor> = {};
        for (let l = 0; l < layers; l++) {
          set[WEBNN_TRAIN_NAMES.w(l)] = await tensor(dimsOf(l), 'float32');
          set[WEBNN_TRAIN_NAMES.m(l)] = await tensor(dimsOf(l), 'float32');
          set[WEBNN_TRAIN_NAMES.v(l)] = await tensor(dimsOf(l), 'float32');
        }
        return set;
      };
      const asOutputs = (set: Record<string, WebnnTensor>) => Object.fromEntries(Object.entries(set).map(([k, t]) => [`${k}_out`, t]));
      const initState = (set: Record<string, WebnnTensor>) => {
        for (let l = 0; l < layers; l++) {
          const off = layerOffset(shape, l);
          const count = layerIn(shape, l) * layerOut(shape, l);
          context.writeTensor(set[WEBNN_TRAIN_NAMES.w(l)] as WebnnTensor, weights.subarray(off, off + count));
          context.writeTensor(set[WEBNN_TRAIN_NAMES.m(l)] as WebnnTensor, new Float32Array(count));
          context.writeTensor(set[WEBNN_TRAIN_NAMES.v(l)] as WebnnTensor, new Float32Array(count));
        }
      };
      const bias = async (step: number) => {
        const c1 = await tensor([1], 'float32');
        const c2 = await tensor([1], 'float32');
        context.writeTensor(c1, Float32Array.of(1 / (1 - DEFAULT_TRAIN.beta1 ** step)));
        context.writeTensor(c2, Float32Array.of(1 / (1 - DEFAULT_TRAIN.beta2 ** step)));
        return { c1, c2 };
      };
      const setA = await makeSet();
      const setB = await makeSet();
      const loss = await tensor([1, 1], 'float32');

      // Parity graph (parityBatch records), `paritySteps` steps from the exported weights.
      const t0 = performance.now();
      const parityGraph = await buildWebnnTrainStep(newBuilder(), { shape, rows: parityBatch, settings: DEFAULT_TRAIN });
      metrics.train_webnn_graph_build_ms = performance.now() - t0;
      webnnGraphs.push(parityGraph);
      const px = await tensor([parityBatch, shape.inputs], 'float32');
      const pt = await tensor([parityBatch, shape.outputs], 'float32');
      context.writeTensor(px, parityInputs);
      context.writeTensor(pt, parityTargets);
      initState(setA);
      let from = setA;
      let to = setB;
      let firstLoss = NaN;
      for (let s = 1; s <= paritySteps; s++) {
        const { c1, c2 } = await bias(s);
        context.dispatch(parityGraph, { x: px, t: pt, c1, c2, ...from }, { loss, ...asOutputs(to) });
        if (s === 1) firstLoss = new Float32Array(await context.readTensor(loss))[0] as number;
        [from, to] = [to, from];
      }
      const flat = new Float32Array(mlp.weightCount);
      for (let l = 0; l < layers; l++) flat.set(new Float32Array(await context.readTensor(from[WEBNN_TRAIN_NAMES.w(l)] as WebnnTensor)), layerOffset(shape, l));
      const webnnDelta = Float64Array.from(flat, (w, i) => w - (weights[i] as number));
      metrics.train_webnn_delta_rel_vs_oracle = relError(webnnDelta, oracleDelta);
      metrics.train_webnn_delta_p99_vs_oracle = p99Error(webnnDelta, oracleDelta);
      metrics.train_webnn_delta_rel_vs_ours = relError(webnnDelta, oursDelta);
      metrics.train_webnn_delta_p99_vs_ours = p99Error(webnnDelta, oursDelta);
      metrics.train_webnn_loss_rel_vs_oracle = Math.abs(firstLoss - first.loss) / Math.max(Math.abs(first.loss), 1e-30);
      if (!(metrics.train_webnn_delta_p99_vs_oracle <= trainTol.p99)) failures.push(`train webnn: update p99 vs oracle ${metrics.train_webnn_delta_p99_vs_oracle.toExponential(2)} > ${trainTol.p99}`);
      if (!(metrics.train_webnn_loss_rel_vs_oracle <= 1e-3)) failures.push(`train webnn: loss rel ${metrics.train_webnn_loss_rel_vs_oracle.toExponential(2)} > 1e-3`);

      // Timing graph (batch records).
      const timingGraph = batch === parityBatch ? parityGraph : await buildWebnnTrainStep(newBuilder(), { shape, rows: batch, settings: DEFAULT_TRAIN });
      webnnGraphs.push(timingGraph);
      const tx = batch === parityBatch ? px : await tensor([batch, shape.inputs], 'float32');
      const tt = batch === parityBatch ? pt : await tensor([batch, shape.outputs], 'float32');
      if (batch !== parityBatch) {
        context.writeTensor(tx, inputs.subarray(0, batch * shape.inputs));
        context.writeTensor(tt, targets.subarray(0, batch * shape.outputs));
      }
      initState(setA);
      from = setA;
      to = setB;
      const biasPool: { c1: WebnnTensor; c2: WebnnTensor }[] = [];
      for (let s = 1; s <= inner + 2; s++) biasPool.push(await bias(s));
      let step = 0;
      trainArms.push({
        name: 'webnn',
        run: async (count) => {
          for (let i = 0; i < count; i++) {
            const { c1, c2 } = biasPool[step++ % biasPool.length] as { c1: WebnnTensor; c2: WebnnTensor };
            context.dispatch(timingGraph, { x: tx, t: tt, c1, c2, ...from }, { loss, ...asOutputs(to) });
            [from, to] = [to, from];
          }
        },
        sync: async () => {
          await context.readTensor(loss);
        },
      });
    } catch (error) {
      unavailable('webnn_train', error);
    }
  }

  if (trainNames.includes('ours')) {
    if (!(metrics.train_ours_delta_p99_vs_oracle <= trainTol.oursP99)) failures.push(`train ours: update p99 vs oracle ${metrics.train_ours_delta_p99_vs_oracle.toExponential(2)} > ${trainTol.oursP99}`);
  }
  if (trainArms.length) {
    const { times, inner: innerCounts } = await timeArms(trainArms, repeats, sampleMs, maxInner);
    notes.train_inner = innerCounts;
    for (const [name, list] of Object.entries(times)) {
      metrics[`train_${name}_ms_step_min`] = Math.min(...list);
      metrics[`train_${name}_ms_step_median`] = median(list);
      notes[`train_${name}_ms_per_step`] = list;
    }
  }

  await drainDevice(device);
  for (const t of webnnTensors) t.destroy();
  for (const g of webnnGraphs) g.destroy?.();
  webnnContext?.destroy();
  await ortSession?.release?.();

  notes.armErrors = armErrors;
  notes.failures = failures;
  notes.inferParity = inferParity;
  notes.loadNote = 'wall times from a shared Mac: best effort, see the runner record for the load';
  const software = adapterSummary.isFallbackAdapter || /swiftshader/i.test(`${adapterSummary.architecture} ${adapterSummary.description}`);
  if (strict && failures.length) throw new Error(failures.join('; '));
  reportResult(
    {
      scene: 'mlp-arms',
      renderer: 'mlp-arms',
      config: { network, type, rows, batch, warm, repeats, sampleMs, maxInner, arms: inferNames, trainArms: trainNames, gemmC, ours: arm.description, shape, paritySteps, parityBatch, parityRows },
      metrics,
      valid: !software,
      notes,
    },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
