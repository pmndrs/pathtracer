/**
 * A minimal ONNX writer for the N5 comparison rows (TASKS N5): the MLP's inference graph as an ONNX ModelProto, built in code
 * (no Python, no onnx package). Only the protobuf wire types the file format needs are written (varint, length-delimited,
 * 32-bit); field numbers are from onnx.proto3 (MIT).
 *
 * Graph: x [N, inputs] -> Gemm(transB) W_0 -> Relu -> ... -> Gemm W_hidden -> y [N, outputs]. Our weights are row-major [out][in],
 * which is exactly Gemm's transposed-B layout, so the exported weights are the engine's own values, no repacking. No bias (the
 * network has none).
 */

import { layerCount, layerIn, layerOffset, layerOut, type MlpShape } from '@pathtracer/mlp';

class ProtoWriter {
  private readonly bytes: number[] = [];

  varint(value: number): this {
    let v = BigInt(value);
    if (v < 0n) v += 1n << 64n; // two's complement, as protobuf int64
    while (v > 0x7fn) {
      this.bytes.push(Number(v & 0x7fn) | 0x80);
      v >>= 7n;
    }
    this.bytes.push(Number(v));
    return this;
  }

  tag(field: number, wire: 0 | 1 | 2 | 5): this {
    return this.varint(field * 8 + wire);
  }

  int(field: number, value: number): this {
    return this.tag(field, 0).varint(value);
  }

  bytesField(field: number, data: Uint8Array): this {
    this.tag(field, 2).varint(data.length);
    for (const x of data) this.bytes.push(x);
    return this;
  }

  string(field: number, value: string): this {
    return this.bytesField(field, new TextEncoder().encode(value));
  }

  message(field: number, inner: ProtoWriter): this {
    return this.bytesField(field, inner.finish());
  }

  finish(): Uint8Array {
    return Uint8Array.from(this.bytes);
  }
}

export type OnnxFloat = 'float32' | 'float16';
const ELEM_TYPE: Record<OnnxFloat, number> = { float32: 1, float16: 10 };

function valueInfo(name: string, type: OnnxFloat, shape: number[]): ProtoWriter {
  const dims = new ProtoWriter();
  for (const d of shape) dims.message(1, new ProtoWriter().int(1, d)); // Dimension.dim_value
  const tensor = new ProtoWriter().int(1, ELEM_TYPE[type]).message(2, dims); // elem_type, shape
  return new ProtoWriter().string(1, name).message(2, new ProtoWriter().message(1, tensor)); // TypeProto.tensor_type
}

function node(op: string, name: string, inputs: string[], outputs: string[], attributes: ProtoWriter[] = []): ProtoWriter {
  const n = new ProtoWriter();
  for (const i of inputs) n.string(1, i);
  for (const o of outputs) n.string(2, o);
  n.string(3, name).string(4, op);
  for (const a of attributes) n.message(5, a);
  return n;
}

const intAttribute = (name: string, value: number): ProtoWriter => new ProtoWriter().string(1, name).int(3, value).int(20, 2); // type INT

function initializer(name: string, type: OnnxFloat, dims: number[], raw: Uint8Array): ProtoWriter {
  const t = new ProtoWriter();
  for (const d of dims) t.int(1, d);
  return t.int(2, ELEM_TYPE[type]).string(8, name).bytesField(9, raw);
}

/** Rounds f32 to IEEE half bits (round to nearest even), for an f16 model and f16 WebNN tensors. */
export function floatToHalf(value: number): number {
  const x = new Uint32Array(new Float32Array([value]).buffer)[0] as number;
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    let half = mant >> shift;
    const rem = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && half & 1)) half++;
    return sign | half;
  }
  let half = sign | (e << 10) | (mant >> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && half & 1)) half++;
  return half;
}

/** IEEE half bits to number (the page's `halfToFloat` lives in a page module; this keeps the Node test self-contained). */
export function halfBitsToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export interface OnnxMlpOptions {
  shape: MlpShape;
  /** The engine's flat weights (layer by layer, [out][in]). */
  weights: Float32Array;
  /** Query count baked into the input shape. */
  batch: number;
  /** Tensor type of the model (f16 rounds the weights to half). */
  type?: OnnxFloat;
}

/** The inference graph as serialised ONNX bytes (ir_version 8, opset 17). */
export function buildOnnxMlp(options: OnnxMlpOptions): Uint8Array {
  const { shape, weights, batch } = options;
  const type = options.type ?? 'float32';
  const graph = new ProtoWriter();
  const layers = layerCount(shape);
  let current = 'x';
  for (let l = 0; l < layers; l++) {
    const out = l === layers - 1 ? 'y' : `z${l}`;
    graph.message(1, node('Gemm', `gemm${l}`, [current, `w${l}`], [out], [intAttribute('transB', 1)]));
    current = out;
    if (l < layers - 1) {
      graph.message(1, node('Relu', `relu${l}`, [out], [`a${l}`]));
      current = `a${l}`;
    }
  }
  graph.string(2, 'mlp');
  for (let l = 0; l < layers; l++) {
    const n = layerIn(shape, l) * layerOut(shape, l);
    const slice = weights.subarray(layerOffset(shape, l), layerOffset(shape, l) + n);
    const raw = type === 'float32' ? new Uint8Array(Float32Array.from(slice).buffer) : new Uint8Array(Uint16Array.from(slice, floatToHalf).buffer);
    graph.message(5, initializer(`w${l}`, type, [layerOut(shape, l), layerIn(shape, l)], raw));
  }
  graph.message(11, valueInfo('x', type, [batch, shape.inputs]));
  graph.message(12, valueInfo('y', type, [batch, shape.outputs]));
  const model = new ProtoWriter().int(1, 8).string(2, 'pathtracer-bench').message(7, graph);
  model.message(8, new ProtoWriter().string(1, '').int(2, 17)); // opset_import: default domain, version 17
  return model.finish();
}
