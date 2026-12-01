# MLP arms: ORT-Web and WebNN rows for the N2 tables (TASKS N5)

Comparison rows only, not a backend. Page `mlp-arms` (`bench/pages/mlp-arms.ts`), graphs in `bench/mlp-arms/`. Raw rows: `mlp-arms.csv`.

## What is compared

Same network (`default` 64 -> 5 x 64 -> 3, or `compact`), same weights (our `MlpEngine`, exported after `warm` Adam steps), same inputs
(image encoding of random uv), every arm checked against the f64 oracle and against our own output on the same inputs.

| Arm | Inference | Training step |
|---|---|---|
| ours | portable tiled kernel, buffer hooks | forward-backward + gradient + Adam (3 passes) |
| ORT-Web 1.31.1, WebGPU EP | ONNX graph written in code (`onnx-model.ts`, Gemm transB + Relu, weights as initialisers, the engine's own values) | **none**: 1.31 ships no training build (no `onnxruntime-web/training`, no `TrainingSession`), see V485 |
| WebNN (Chrome 158, Core ML) | one graph of gemm + relu, weights constant, tensors through script | ONE graph: forward + backward + Adam, weights and moments in, updated ones out (`webnn-graphs.ts`), f32 |

## Correctness (all runs, `parity=strict` so a miss fails the run)

Max relative error over the largest output, 16,384 queries (oracle: first 256).

| | f32 inference vs oracle | f16 inference vs oracle | training update p99 vs oracle (3 steps, 1024 records) |
|---|---|---|---|
| ours | 1.7e-7 | 8.8e-4 | 1.5e-5 (f32), 4.0e-2 (f16 sums) |
| ORT-Web WebGPU | 1.7e-7 (bit-identical to ours) | 1.6e-3 (2.0e-3 vs ours) | n/a |
| WebNN | 2.5e-7 | 5.9e-4 | 2.5e-6 (loss 6e-8 rel.) |

The WebNN training graph was also run in Node by a CPU reference executor against the oracle for two chained steps
(`bench/mlp-arms/webnn-graphs.test.ts`), and the ONNX bytes by ORT's wasm CPU provider (`onnx-model.test.ts`). In f16 mode ORT and
WebNN run f16 operands for inference; the WebNN training graph is always f32 (Adam's epsilon and second moment do not survive f16),
so the f16 training row compares our f16-sum step with a WebNN f32 step.

## Timing: best effort, NOT a result

Mac M5 Pro, Chrome 158 headless, **load average 44-62 (another project's CPU render), 2-3 Chrome GPU processes, rows marked `loaded`**.
Repeated cells moved by 2-3x between runs (ours, same config: 96 and 280 ms per M queries). Do not read ratios from this table;
the real row is queued in `docs/internal/QUIET-PASS.md` (N5). Method: each sample queues enough dispatches for >= 100 ms, then one wait
(ours and ORT `onSubmittedWorkDone`, WebNN `readTensor`), wall clock, A B B A rounds, min..median over 7 rounds. WebNN pays its
hand-off through script (`writeTensor` once, `readTensor` once per sample).

ms per million queries (`rows=16384`), min / median of the rounds; "ours GPU" is the timestamp of one pass (the N2 number):

| Net, type | ours wall | ours GPU | ORT-Web | WebNN |
|---|---|---|---|---|
| default f32 | 281 / 362 | 142 / 386 | 336 / 426 | 196 / 511 |
| default f16 | 255 / 274 | 132 / 141 | 232 / 311 | 207 / 244 |
| compact f32 | 67 / 88 | 20.6 / 22.2 | 72 / 130 | 84 / 94 |

An earlier, less loaded run (load 46-50, 3 rounds) of the default f32 net read ours 96, ORT 28-31, WebNN 51-53 ms per M: the spread
between runs is larger than the spread between arms, which is why none of it decides anything.

ms per training step (batch 16,384, f32 unless noted), min / median:

| Net, type | ours | WebNN graph |
|---|---|---|
| default f32 | 5.9 / 8.1 | 13.0 / 21.0 |
| default f16 (ours f16 sums, WebNN f32) | 4.2 / 7.1 | 17.0 / 21.2 |
| compact f32 | 3.7 / 4.4 | 11.6 / 12.6 |
| default f32, earlier less loaded run | 0.95 / 1.1 | 1.9 / 2.4 |

## Run it

```
export PT_CHROME_FLAGS="--enable-features=WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU"
node bench/runner/run.ts --page mlp-arms --gpu apple --repeat 3 --args rows=16384 batch=16384 repeats=7 type=f32
```

Args: `network=default|compact type=f32|f16 rows batch warm repeats sampleMs arms=ours,ort,webnn trainArms=ours,webnn parity=strict|report
gemmC=zero|none`. An arm that cannot start (no `navigator.ml`, ORT failure) is listed in `notes.armErrors` and the rest still run.
Windows: pass `gemmC=zero` (it is the default there) and use Chrome stable.
