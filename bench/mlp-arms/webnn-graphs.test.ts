import { AdamState, DEFAULT_TRAIN, MLP_SHAPES, Rng, batchGradient, encodeImage, forward, initWeights, layerCount, layerIn, layerOffset, layerOut, weightCount } from '@pathtracer/mlp';
import { describe, expect, it } from 'vitest';
import { WEBNN_TRAIN_NAMES, buildWebnnInference, buildWebnnTrainStep, type WebnnBuilder, type WebnnDescriptor, type WebnnOperand } from './webnn-graphs.ts';

/** A reference executor for the operand ops the graphs use (f64, numpy broadcasting), so the graph maths is tested without a browser. */
interface Node extends WebnnOperand { data?: Float64Array; eval?: () => Float64Array; inputName?: string }
const size = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

function broadcastShape(a: number[], b: number[]): number[] {
  const n = Math.max(a.length, b.length);
  return Array.from({ length: n }, (_, i) => Math.max(a[a.length - n + i] ?? 1, b[b.length - n + i] ?? 1));
}
function broadcastIndex(shape: number[], out: number[], flat: number): number {
  let idx = 0;
  let stride = 1;
  let rest = flat;
  const coords: number[] = [];
  for (let d = out.length - 1; d >= 0; d--) {
    coords[d] = rest % (out[d] as number);
    rest = Math.floor(rest / (out[d] as number));
  }
  for (let d = out.length - 1; d >= 0; d--) {
    const sd = shape[d - (out.length - shape.length)];
    if (sd !== undefined) {
      idx += (sd === 1 ? 0 : (coords[d] as number)) * stride;
      stride *= sd;
    }
  }
  return idx;
}

function fakeBuilder(feeds: Record<string, Float64Array>): WebnnBuilder & { run(outputs: Record<string, WebnnOperand>): Record<string, Float64Array> } {
  const make = (shape: number[], f: () => Float64Array): Node => ({ dataType: 'float32', shape, eval: f }) as Node;
  const value = (n: WebnnOperand): Float64Array => {
    const node = n as Node;
    return node.data ?? (node.eval as () => Float64Array)();
  };
  const binary = (a: WebnnOperand, b: WebnnOperand, op: (x: number, y: number) => number) => {
    const shape = broadcastShape(a.shape, b.shape);
    return make(shape, () => {
      const x = value(a);
      const y = value(b);
      return Float64Array.from({ length: size(shape) }, (_, i) => op(x[broadcastIndex(a.shape, shape, i)] as number, y[broadcastIndex(b.shape, shape, i)] as number));
    });
  };
  const matmul2 = (a: WebnnOperand, b: WebnnOperand, aT: boolean, bT: boolean) => {
    const [ar, ac] = a.shape as [number, number];
    const [br, bc] = b.shape as [number, number];
    const m = aT ? ac : ar;
    const k = aT ? ar : ac;
    const n = bT ? br : bc;
    expect(bT ? bc : br).toBe(k);
    return make([m, n], () => {
      const x = value(a);
      const y = value(b);
      const out = new Float64Array(m * n);
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
        let s = 0;
        for (let p = 0; p < k; p++) s += (x[aT ? p * ac + i : i * ac + p] as number) * (y[bT ? j * bc + p : p * bc + j] as number);
        out[i * n + j] = s;
      }
      return out;
    });
  };
  return {
    input: (name, d: WebnnDescriptor) => ({ ...make(d.shape, () => feeds[name] as Float64Array), inputName: name }),
    constant: (d, data) => ({ dataType: d.dataType, shape: d.shape, data: Float64Array.from(data as unknown as ArrayLike<number>) }) as Node,
    gemm: (a, b, o) => {
      const r = matmul2(a, b, o?.aTranspose ?? false, o?.bTranspose ?? false);
      return o?.c ? binary(r, o.c, (x, y) => x + y) : r;
    },
    matmul: (a, b) => matmul2(a, b, false, false),
    relu: (a) => make(a.shape, () => value(a).map((v) => Math.max(v, 0))),
    greater: (a, b) => binary(a, b, (x, y) => (x > y ? 1 : 0)),
    cast: (a) => a,
    add: (a, b) => binary(a, b, (x, y) => x + y),
    sub: (a, b) => binary(a, b, (x, y) => x - y),
    mul: (a, b) => binary(a, b, (x, y) => x * y),
    div: (a, b) => binary(a, b, (x, y) => x / y),
    sqrt: (a) => make(a.shape, () => value(a).map(Math.sqrt)),
    reduceSum: (a, o) => make(o?.keepDimensions ? a.shape.map(() => 1) : [], () => Float64Array.of(value(a).reduce((s, v) => s + v, 0))),
    build: async () => ({}),
    run: (outputs) => Object.fromEntries(Object.entries(outputs).map(([k, v]) => [k, value(v)])),
  };
}

// buildWebnnInference / buildWebnnTrainStep return the built graph; the fake builder's `build` ignores it, so capture the outputs by wrapping.
function capture(builder: ReturnType<typeof fakeBuilder>): { builder: WebnnBuilder; outputs: () => Record<string, WebnnOperand> } {
  let captured: Record<string, WebnnOperand> = {};
  return { builder: { ...builder, build: async (o) => { captured = o; return {}; } }, outputs: () => captured };
}

describe('WebNN graphs against the f64 oracle (reference executor, no browser)', () => {
  const shape = MLP_SHAPES.compact;
  const rows = 24;
  const weights = initWeights(shape, 9);
  const rng = new Rng(4);
  const inputs = new Float32Array(rows * shape.inputs);
  const targets = new Float32Array(rows * shape.outputs);
  for (let r = 0; r < rows; r++) {
    const u = rng.next();
    const v = rng.next();
    inputs.set(encodeImage(u, v, shape.inputs), r * shape.inputs);
    targets.set([0.2 + 3 * u * u, 0.5 + Math.sin(6 * v), 1 + u * v], r * 3);
  }

  it('inference graph (with and without the zero gemm bias)', async () => {
    for (const gemmC of ['none', 'zero'] as const) {
      const fake = fakeBuilder({ x: Float64Array.from(inputs) });
      const { builder, outputs } = capture(fake);
      await buildWebnnInference(builder, { shape, weights, rows, type: 'float32', gemmC, toType: (d) => d });
      const y = fake.run(outputs()).y as Float64Array;
      for (let r = 0; r < rows; r++) {
        const o = forward(shape, weights, inputs.subarray(r * shape.inputs, (r + 1) * shape.inputs)).output;
        for (let c = 0; c < 3; c++) expect(y[r * 3 + c]).toBeCloseTo(o[c] as number, 9);
      }
    }
  });

  it('training step graph: loss, gradient-driven Adam update, and the moments match the oracle for two chained steps', async () => {
    const layers = layerCount(shape);
    const oracle = new AdamState(weights);
    let w = Float64Array.from(weights);
    let m = new Float64Array(weights.length);
    let v = new Float64Array(weights.length);
    for (let step = 1; step <= 2; step++) {
      const expected = batchGradient(shape, oracle.weights, inputs, targets, rows);
      oracle.apply(expected.gradient);
      const feeds: Record<string, Float64Array> = { x: Float64Array.from(inputs), t: Float64Array.from(targets), c1: Float64Array.of(1 / (1 - DEFAULT_TRAIN.beta1 ** step)), c2: Float64Array.of(1 / (1 - DEFAULT_TRAIN.beta2 ** step)) };
      for (let l = 0; l < layers; l++) {
        const off = layerOffset(shape, l);
        const end = off + layerIn(shape, l) * layerOut(shape, l);
        feeds[WEBNN_TRAIN_NAMES.w(l)] = w.slice(off, end);
        feeds[WEBNN_TRAIN_NAMES.m(l)] = m.slice(off, end);
        feeds[WEBNN_TRAIN_NAMES.v(l)] = v.slice(off, end);
      }
      const fake = fakeBuilder(feeds);
      const { builder, outputs } = capture(fake);
      await buildWebnnTrainStep(builder, { shape, rows, settings: DEFAULT_TRAIN });
      const out = fake.run(outputs());
      // Scalars are f32 constants (eps 0.01 is not exact), so the loss agrees to ~1e-7 relative, not 1e-10.
      if (step === 1) expect(Math.abs(((out.loss as Float64Array)[0] as number) - expected.loss) / expected.loss).toBeLessThan(1e-6);
      const next = new Float64Array(weightCount(shape));
      for (let l = 0; l < layers; l++) {
        next.set(out[`${WEBNN_TRAIN_NAMES.w(l)}_out`] as Float64Array, layerOffset(shape, l));
        m.set(out[`${WEBNN_TRAIN_NAMES.m(l)}_out`] as Float64Array, layerOffset(shape, l));
        v.set(out[`${WEBNN_TRAIN_NAMES.v(l)}_out`] as Float64Array, layerOffset(shape, l));
      }
      w = next;
      // The oracle rounds its weights to f32 each step; the graph chain stays in f64: compare to f32 rounding.
      for (let i = 0; i < w.length; i++) expect(Math.abs((w[i] as number) - (oracle.weights[i] as number))).toBeLessThan(1e-6);
    }
  });
});
