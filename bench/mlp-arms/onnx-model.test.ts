import { MLP_SHAPES, Rng, encodeImage, forward, initWeights } from '@pathtracer/mlp';
import { describe, expect, it } from 'vitest';
import { buildOnnxMlp, floatToHalf, halfBitsToFloat } from './onnx-model.ts';

describe('half conversion', () => {
  it('round trips representable values and rounds to nearest even', () => {
    for (const v of [0, 1, -2, 0.5, 65504, 2 ** -14, 2 ** -24, 1.5, -0.0999755859375]) expect(halfBitsToFloat(floatToHalf(v))).toBeCloseTo(v, 12);
    expect(halfBitsToFloat(floatToHalf(1 + 2 ** -11))).toBe(1); // tie rounds to even
    expect(halfBitsToFloat(floatToHalf(1 + 3 * 2 ** -11))).toBe(1 + 2 ** -9);
    expect(halfBitsToFloat(floatToHalf(1e6))).toBe(Infinity);
  });
});

// The serialised graph is run by onnxruntime-web's wasm CPU provider in Node (no GPU): proves the hand-written protobuf is a valid model
// and that the exported weights are the engine's, before any browser page times it.
describe('ONNX MLP graph', () => {
  for (const network of ['default', 'compact'] as const) {
    it(`${network} network matches the f64 oracle`, async () => {
      const ort = await import('onnxruntime-web');
      const shape = MLP_SHAPES[network];
      const weights = initWeights(shape, 3);
      const n = 32;
      const rng = new Rng(5);
      const inputs = new Float32Array(n * shape.inputs);
      for (let r = 0; r < n; r++) inputs.set(encodeImage(rng.next(), rng.next(), shape.inputs), r * shape.inputs);
      const session = await ort.InferenceSession.create(buildOnnxMlp({ shape, weights, batch: n }), { executionProviders: ['wasm'] });
      const result = await session.run({ x: new ort.Tensor('float32', inputs, [n, shape.inputs]) });
      const y = (result.y as { data: Float32Array }).data;
      let scale = 0;
      let worst = 0;
      for (let r = 0; r < n; r++) {
        const o = forward(shape, weights, inputs.subarray(r * shape.inputs, (r + 1) * shape.inputs)).output;
        for (let c = 0; c < shape.outputs; c++) {
          scale = Math.max(scale, Math.abs(o[c] as number));
          worst = Math.max(worst, Math.abs((y[r * shape.outputs + c] as number) - (o[c] as number)));
        }
      }
      expect(worst / scale).toBeLessThan(1e-5);
    });
  }
});
