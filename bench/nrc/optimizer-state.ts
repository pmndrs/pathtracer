/**
 * Adam state of an `MlpEngine` for a saved network (N11.9 follow-up, DIVERGES V475): the f32 master weights, the (m, v) moments and the step
 * counter (with beta1^t, beta2^t, which the bias correction and the EMA warm-up read). Together with the inference weights (the EMA copy) a
 * network restored through `writeOptimizerState` takes the same next training step as the engine it was read from, bit for bit.
 *
 * Bench side on purpose: it uses only the engine's public buffers and `uploadWeights`, so `packages/mlp` stays untouched.
 */
import type { MlpEngine } from '@pathtracer/mlp';

export interface OptimizerState {
  /** f32 master weights (what Adam updates). The saved network's `weights` are the inference (EMA) copy, not these. */
  master: Float32Array;
  /** (m, v) per weight, interleaved: 2 x weightCount f32. */
  moments: Float32Array;
  /** Adam steps taken, and beta1^step / beta2^step as the GPU accumulated them (f32 products, not recomputed with pow). */
  step: number;
  beta1t: number;
  beta2t: number;
}

/** Bytes of the optimiser part of a saved entry (master + moments), for the size note: 3 x 4 bytes per weight. */
export const optimizerBytes = (weightCount: number): number => weightCount * 12;

/** Whether a stored optimiser block fits an engine with `weightCount` weights and holds only finite numbers. */
export function usableOptimizer(state: OptimizerState | undefined, weightCount: number): state is OptimizerState {
  if (!state || !(state.master instanceof Float32Array) || !(state.moments instanceof Float32Array)) return false;
  if (state.master.length !== weightCount || state.moments.length !== 2 * weightCount) return false;
  if (!Number.isInteger(state.step) || state.step < 1 || !Number.isFinite(state.beta1t) || !Number.isFinite(state.beta2t)) return false;
  return state.master.every(Number.isFinite) && state.moments.every(Number.isFinite);
}

async function readRange(device: GPUDevice, buffers: [GPUBuffer, number][]): Promise<ArrayBuffer[]> {
  const staging = buffers.map(([, bytes]) => device.createBuffer({ label: 'nn optimizer readback', size: Math.ceil(bytes / 16) * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
  const encoder = device.createCommandEncoder({ label: 'nn optimizer readback' });
  buffers.forEach(([source], i) => encoder.copyBufferToBuffer(source, 0, staging[i]!, 0, staging[i]!.size));
  device.queue.submit([encoder.finish()]);
  const out: ArrayBuffer[] = [];
  for (let i = 0; i < staging.length; i++) {
    await staging[i]!.mapAsync(GPUMapMode.READ);
    out.push(staging[i]!.getMappedRange(0, buffers[i]![1]).slice(0));
    staging[i]!.unmap();
    staging[i]!.destroy();
  }
  return out;
}

/** Reads the optimiser state back (copy + `mapAsync`): for saving a network, never inside a timed region. */
export async function readOptimizerState(mlp: MlpEngine): Promise<OptimizerState> {
  const n = mlp.weightCount;
  const [master, moments, state] = await readRange(mlp.device, [[mlp.master, n * 4], [mlp.moments, n * 8], [mlp.trainState, 16]]);
  // NnState: count u32, step u32, beta1t f32, beta2t f32.
  const words = new Uint32Array(state!);
  const floats = new Float32Array(state!);
  return { master: new Float32Array(master!), moments: new Float32Array(moments!), step: words[1]!, beta1t: floats[2]!, beta2t: floats[3]! };
}

/**
 * Restores a network and its optimiser. `inference` are the weights inference reads (the EMA copy; the master weights when the engine runs
 * without EMA, `useEma` false). The T copies (f16 or f32) are derived with the engine's own sync kernel, so they equal what Adam would have written.
 */
export function writeOptimizerState(mlp: MlpEngine, inference: Float32Array, state: OptimizerState, useEma: boolean): void {
  const { device } = mlp;
  const bpe = mlp.precision === 'f16' ? 2 : 4;
  // uploadWeights sets master, EMA and the T copies from one array and zeroes the moments. With EMA the inference copy has to come from `inference`
  // and the training copy from `master`: run it twice and keep the first run's inference copy.
  let scratch: GPUBuffer | undefined;
  if (useEma) {
    mlp.uploadWeights(inference);
    scratch = device.createBuffer({ label: 'nn optimizer scratch', size: Math.ceil((mlp.weightCount * bpe) / 16) * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const encoder = device.createCommandEncoder({ label: 'nn optimizer keep inference' });
    encoder.copyBufferToBuffer(mlp.useWeights, 0, scratch, 0, scratch.size);
    device.queue.submit([encoder.finish()]);
  }
  mlp.uploadWeights(state.master);
  if (scratch) {
    const encoder = device.createCommandEncoder({ label: 'nn optimizer restore inference' });
    encoder.copyBufferToBuffer(scratch, 0, mlp.useWeights, 0, scratch.size);
    device.queue.submit([encoder.finish()]);
    scratch.destroy();
  }
  device.queue.writeBuffer(mlp.ema, 0, inference.buffer, inference.byteOffset, inference.byteLength);
  device.queue.writeBuffer(mlp.moments, 0, state.moments.buffer, state.moments.byteOffset, state.moments.byteLength);
  const words = new ArrayBuffer(16);
  new Uint32Array(words).set([0, state.step]);
  new Float32Array(words).set([state.beta1t, state.beta2t], 2);
  device.queue.writeBuffer(mlp.trainState, 0, words);
}
