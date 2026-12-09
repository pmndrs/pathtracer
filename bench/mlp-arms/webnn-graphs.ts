/**
 * WebNN graphs for the N5 comparison rows (TASKS N5): the MLP's inference as one graph, and one training step (forward, backward,
 * Adam) as ONE graph with the weights and the Adam moments as inputs and the updated ones as outputs. The WebNN API is experimental
 * and has no DOM declarations, so the pieces used are declared here; `bench/nrc/webnn-replay.ts` declares the interop subset.
 *
 * Training graph (f32 only; Adam's epsilon 1e-8 and the second moment do not survive f16), same maths as the f64 oracle
 * (`packages/mlp/src/oracle.ts`):
 *   z_l = a_l W_l^T, a_{l+1} = relu(z_l), y = z_hidden
 *   lum = luma . max(y, 0) (held constant), dy = 2 (y - t) / ((lum^2 + eps) B)
 *   dW_l = dz_l^T a_l, da_l = dz_l W_l, dz_{l-1} = da_l * [a_l > 0]
 *   Adam with the bias corrections 1 / (1 - beta^t) supplied as two [1] inputs (no power op needed in the graph).
 * The graph has no EMA output (the engine's EMA copy is not compared, only the master weights).
 */

import { LUMA, layerCount, layerIn, layerOut, type MlpShape, type TrainSettings } from '@pathtracer/mlp';

export type WebnnType = 'float32' | 'float16';
export interface WebnnDescriptor { dataType: WebnnType; shape: number[]; readable?: boolean; writable?: boolean }
export interface WebnnOperand { readonly dataType: string; readonly shape: number[] }
export interface WebnnTensor { destroy(): void }
export interface WebnnGraph { destroy?(): void }
export interface WebnnContext {
  createTensor(d: WebnnDescriptor): Promise<WebnnTensor>;
  writeTensor(t: WebnnTensor, data: ArrayBufferView): void;
  readTensor(t: WebnnTensor): Promise<ArrayBuffer>;
  dispatch(graph: WebnnGraph, inputs: Record<string, WebnnTensor>, outputs: Record<string, WebnnTensor>): void;
  destroy(): void;
}
export interface WebnnBuilder {
  input(name: string, d: WebnnDescriptor): WebnnOperand;
  constant(d: WebnnDescriptor, data: ArrayBufferView): WebnnOperand;
  gemm(a: WebnnOperand, b: WebnnOperand, options?: { aTranspose?: boolean; bTranspose?: boolean; c?: WebnnOperand }): WebnnOperand;
  matmul(a: WebnnOperand, b: WebnnOperand): WebnnOperand;
  relu(a: WebnnOperand): WebnnOperand;
  greater(a: WebnnOperand, b: WebnnOperand): WebnnOperand;
  cast(a: WebnnOperand, dataType: WebnnType): WebnnOperand;
  add(a: WebnnOperand, b: WebnnOperand): WebnnOperand;
  sub(a: WebnnOperand, b: WebnnOperand): WebnnOperand;
  mul(a: WebnnOperand, b: WebnnOperand): WebnnOperand;
  div(a: WebnnOperand, b: WebnnOperand): WebnnOperand;
  sqrt(a: WebnnOperand): WebnnOperand;
  reduceSum(a: WebnnOperand, options?: { axes?: number[]; keepDimensions?: boolean }): WebnnOperand;
  build(outputs: Record<string, WebnnOperand>): Promise<WebnnGraph>;
}

const f32 = (v: number | number[]): Float32Array => Float32Array.from(Array.isArray(v) ? v : [v]);

/**
 * Inference graph: constants for the weights (like the ONNX model), `x` [rows, inputs] in, `y` [rows, outputs] out.
 * `gemmC` = 'zero' adds a zero bias to every gemm: DirectML refuses a gemm without one before relu (CLAUDE.md Traps).
 */
export function buildWebnnInference(builder: WebnnBuilder, options: { shape: MlpShape; weights: Float32Array; rows: number; type: WebnnType; gemmC: 'zero' | 'none'; toType: (data: Float32Array) => ArrayBufferView }): Promise<WebnnGraph> {
  const { shape, weights, rows, type, gemmC, toType } = options;
  const desc = (dims: number[]): WebnnDescriptor => ({ dataType: type, shape: dims });
  let y = builder.input('x', desc([rows, shape.inputs]));
  let offset = 0;
  for (let l = 0; l < layerCount(shape); l++) {
    const dims = [layerOut(shape, l), layerIn(shape, l)];
    const n = dims[0]! * dims[1]!;
    const w = builder.constant(desc(dims), toType(weights.subarray(offset, offset + n)));
    offset += n;
    const c = gemmC === 'zero' ? builder.constant(desc([dims[0]!]), toType(new Float32Array(dims[0]!))) : undefined;
    y = builder.gemm(y, w, c ? { bTranspose: true, c } : { bTranspose: true });
    if (l < shape.hidden) y = builder.relu(y);
  }
  return builder.build({ y });
}

export interface WebnnTrainNames {
  /** Input / output names of layer l's weight, first moment and second moment. */
  w: (l: number) => string;
  m: (l: number) => string;
  v: (l: number) => string;
}
export const WEBNN_TRAIN_NAMES: WebnnTrainNames = { w: (l) => `w${l}`, m: (l) => `m${l}`, v: (l) => `v${l}` };

/**
 * Training-step graph, f32. Inputs: `x` [rows, inputs], `t` [rows, outputs], `c1` and `c2` ([1], the Adam bias corrections), and
 * `w<l>` `m<l>` `v<l>` per layer. Outputs: `loss` ([1, 1], the mean loss of the weights going IN), `w<l>_out` `m<l>_out` `v<l>_out`.
 */
export function buildWebnnTrainStep(builder: WebnnBuilder, options: { shape: MlpShape; rows: number; settings: TrainSettings }): Promise<WebnnGraph> {
  const { shape, rows, settings } = options;
  const desc = (dims: number[]): WebnnDescriptor => ({ dataType: 'float32', shape: dims });
  const scalar = (v: number) => builder.constant(desc([1]), f32(v));
  const layers = layerCount(shape);
  const x = builder.input('x', desc([rows, shape.inputs]));
  const t = builder.input('t', desc([rows, shape.outputs]));
  const c1 = builder.input('c1', desc([1]));
  const c2 = builder.input('c2', desc([1]));
  const w: WebnnOperand[] = [];
  const m: WebnnOperand[] = [];
  const v: WebnnOperand[] = [];
  for (let l = 0; l < layers; l++) {
    const dims = [layerOut(shape, l), layerIn(shape, l)];
    w.push(builder.input(WEBNN_TRAIN_NAMES.w(l), desc(dims)));
    m.push(builder.input(WEBNN_TRAIN_NAMES.m(l), desc(dims)));
    v.push(builder.input(WEBNN_TRAIN_NAMES.v(l), desc(dims)));
  }
  // Forward, keeping every layer's input a_l.
  const a: WebnnOperand[] = [x];
  let y = x;
  for (let l = 0; l < layers; l++) {
    y = builder.gemm(a[l]!, w[l]!, { bTranspose: true });
    if (l < shape.hidden) {
      y = builder.relu(y);
      a.push(y);
    }
  }
  // Loss and dL/dy. lum uses max(y, 0) and is a plain tensor here (the graph has no autodiff to leak a gradient through it).
  const lum = builder.matmul(builder.relu(y), builder.constant(desc([shape.outputs, 1]), f32([...LUMA].slice(0, shape.outputs))));
  const denom = builder.add(builder.mul(lum, lum), scalar(settings.lossEpsilon));
  const diff = builder.sub(y, t);
  const loss = builder.div(builder.reduceSum(builder.div(builder.mul(diff, diff), denom), { axes: [0, 1], keepDimensions: true }), scalar(rows));
  let dz = builder.mul(diff, builder.div(scalar(2 / rows), denom));
  const outputs: Record<string, WebnnOperand> = { loss };
  const zero = scalar(0);
  const gradients: WebnnOperand[] = new Array(layers);
  for (let l = layers - 1; l >= 0; l--) {
    gradients[l] = builder.gemm(dz, a[l]!, { aTranspose: true });
    if (l === 0) break;
    const da = builder.gemm(dz, w[l]!);
    dz = builder.mul(da, builder.cast(builder.greater(a[l]!, zero), 'float32'));
  }
  // Adam on the f32 master weights.
  const one = (value: number) => scalar(value);
  for (let l = 0; l < layers; l++) {
    const g = gradients[l]!;
    const mNew = builder.add(builder.mul(m[l]!, one(settings.beta1)), builder.mul(g, one(1 - settings.beta1)));
    const vNew = builder.add(builder.mul(v[l]!, one(settings.beta2)), builder.mul(builder.mul(g, g), one(1 - settings.beta2)));
    const step = builder.div(builder.mul(mNew, c1), builder.add(builder.sqrt(builder.mul(vNew, c2)), one(settings.epsilon)));
    outputs[`${WEBNN_TRAIN_NAMES.w(l)}_out`] = builder.sub(w[l]!, builder.mul(step, one(settings.learningRate)));
    outputs[`${WEBNN_TRAIN_NAMES.m(l)}_out`] = mNew;
    outputs[`${WEBNN_TRAIN_NAMES.v(l)}_out`] = vNew;
  }
  return builder.build(outputs);
}
