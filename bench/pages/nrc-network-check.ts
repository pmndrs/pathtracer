/**
 * nrc-network-check (N11.9 follow-up, DIVERGES V475): the saved network's optimiser state round trip, on the engine.
 *
 * Engine A trains `steps` steps on fixed records, its state is read (`readOptimizerState` + the inference weights), engine B (other initial
 * weights, a few steps of its own) is restored from it (`writeOptimizerState`), and both take ONE more step on the same records. The step must
 * be bit-identical: master weights, EMA, moments, the inference copy inference reads, and the step counter. The control restores the weights
 * only (a new optimiser, today's `loadWeights`): it must differ, so the check can fail. Cases: f32 and f16 x EMA on / off (f16 needs shader-f16).
 *
 * Args: network=default|compact  steps=6  records=256  seed=1
 */
import { DEFAULT_TRAIN, BUFFER_HOOKS_INFER, BUFFER_HOOKS_TRAIN, MLP_SHAPES, MlpEngine, Rng, encodeImage, initWeights, type Precision } from '@pathtracer/mlp';
import { readOptimizerState, writeOptimizerState, type OptimizerState } from '../nrc/optimizer-state.ts';
import { decodeNetworkFile, encodeNetworkFile } from '../nrc/network-store.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { networkArg, readBuffer, requestMlpDevice, storageBuffer } from './mlp-common.ts';

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

/** Number of words that differ between two buffers (bit comparison). */
function differing(a: ArrayBuffer, b: ArrayBuffer): number {
  const x = new Uint32Array(a);
  const y = new Uint32Array(b);
  if (x.length !== y.length) return Math.max(x.length, y.length);
  let n = 0;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++;
  return n;
}

try {
  const args = getArgs();
  const steps = numberArg(args, 'steps', 6);
  const n = numberArg(args, 'records', 256);
  const seed = numberArg(args, 'seed', 1);
  const shape = MLP_SHAPES[networkArg(args.network)];
  const { adapter, device } = await requestMlpDevice();
  adapterSummary = summarizeAdapter(adapter);
  deviceErrors = watchDevice(device);

  const rng = new Rng(seed);
  const inputs = new Float32Array(n * shape.inputs);
  const targets = new Float32Array(n * 3);
  for (let r = 0; r < n; r++) {
    const u = rng.next();
    const v = rng.next();
    inputs.set(encodeImage(u, v, shape.inputs), r * shape.inputs);
    targets.set([0.2 + 3 * u * u, 0.5 + Math.sin(6 * v), 1 + u * v], r * 3);
  }
  const inputBuffer = storageBuffer(device, inputs, 'inputs');
  const targetBuffer = storageBuffer(device, targets, 'targets');
  const counts = storageBuffer(device, new Uint32Array([n, n, 0, 0]), 'counts');

  const metrics: Record<string, number> = {};
  const failures: string[] = [];
  const precisions: Precision[] = device.features.has('shader-f16') ? ['f32', 'f16'] : ['f32'];
  for (const precision of precisions) {
    for (const useEma of [true, false]) {
      const tag = `${precision}_${useEma ? 'ema' : 'raw'}`;
      const make = async (initSeed: number) => {
        const mlp = await MlpEngine.create(device, { shape, precision, capacity: n, inferCapacity: n, trainHooks: BUFFER_HOOKS_TRAIN, inferHooks: BUFFER_HOOKS_INFER, useEma, train: { ...DEFAULT_TRAIN, learningRate: 0.01, emaWarmup: true } });
        mlp.uploadWeights(initWeights(shape, initSeed));
        const group = device.createBindGroup({ layout: mlp.trainLayout, entries: [{ binding: 0, resource: { buffer: inputBuffer } }, { binding: 1, resource: { buffer: targetBuffer } }] });
        const step = (k: number) => {
          for (let s = 0; s < k; s++) {
            const encoder = device.createCommandEncoder();
            mlp.encodeTrainStep(encoder, counts, 0, group);
            device.queue.submit([encoder.finish()]);
          }
        };
        return { mlp, step };
      };
      const a = await make(seed);
      a.step(steps);
      const inference = await a.mlp.readWeights(useEma ? 'ema' : 'master');
      // Through the file encoding too: what a saved network file carries must be what the engine gave.
      const optimizer = await readOptimizerState(a.mlp);
      const file = decodeNetworkFile(encodeNetworkFile({ key: 'k', lighting: 'l', weights: inference, trained: { frames: 1, steps }, savedAt: 0, optimizer }));
      if (differing(file.optimizer!.master.buffer as ArrayBuffer, optimizer.master.buffer as ArrayBuffer) || differing(file.optimizer!.moments.buffer as ArrayBuffer, optimizer.moments.buffer as ArrayBuffer) || file.optimizer!.step !== optimizer.step) failures.push(`${tag}: file round trip changed the state`);
      a.step(1);

      const restore = async (state: OptimizerState | null) => {
        const b = await make(seed + 100);
        b.step(3); // some history of its own, which the restore must replace
        if (state) writeOptimizerState(b.mlp, file.weights, file.optimizer!, useEma);
        else b.mlp.uploadWeights(file.weights);
        b.step(1);
        return b.mlp;
      };
      const restored = await restore(optimizer);
      const control = await restore(null);
      const compare = async (other: MlpEngine) => {
        let words = 0;
        // Without EMA the engine still updates its EMA buffer, but nothing reads it (inference uses the master weights), so it is not saved.
        for (const name of (useEma ? ['master', 'ema', 'moments', 'useWeights'] : ['master', 'moments', 'useWeights']) as ('master' | 'ema' | 'moments' | 'useWeights')[]) words += differing(await readBuffer(device, a.mlp[name]), await readBuffer(device, other[name]));
        words += differing(await readBuffer(device, a.mlp.trainState, 16), await readBuffer(device, other.trainState, 16));
        return words;
      };
      const diff = await compare(restored);
      const controlDiff = await compare(control);
      metrics[`${tag}_restored_diff_words`] = diff;
      metrics[`${tag}_control_diff_words`] = controlDiff;
      metrics[`${tag}_optimizer_bytes`] = (optimizer.master.byteLength + optimizer.moments.byteLength);
      if (diff !== 0) failures.push(`${tag}: ${diff} words differ after one step from the restored state`);
      if (controlDiff === 0) failures.push(`${tag}: the weights-only control did not differ, so the check cannot fail`);
    }
  }
  await drainDevice(device);
  if (failures.length) throw new Error(failures.join('; '));
  reportResult(
    { scene: 'mlp-random', renderer: 'nrc-network-check', config: { shape, steps, records: n, precisions }, metrics, notes: { claim: 'a restored network takes the same next step bit for bit; the weights-only control does not' } },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
