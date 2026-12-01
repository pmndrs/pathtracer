/**
 * spectral-lambda-check (pmndrs/pathtracer#25, TASKS P5.s9): the hero-wavelength map `ptSpecLambda(u)` on the GPU against its TypeScript twin.
 *
 * One compute kernel evaluates, for a sweep of u (a dense grid, both ends, the stratified rotations `fract(u + 1/3)` and `fract(u + 2/3)`), the SHIPPED
 * `ptSpecLambda` text (cut out of the generated spectral module, so the check compiles what the kernels compile) and two reference arms: `atanh` (the
 * original formula) and `log` (`0.5 log((1 + x) / (1 - x))`). The page reads the f32 results back and compares them with `Math.atanh` of the same f32 argument
 * in f64: the error in nm and in ulps of the result, and how many results are not the correctly rounded f32. Correctness only, no timing.
 *
 * Args: n=1048576 (grid points)  tol=1e-3 (nm: gate for the three shipped arms `current*`).
 */
import { ptSpectralWgsl, resolveSpectralOptions } from '@pmndrs/pathtracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { readBuffer, requestMlpDevice, storageBuffer } from './mlp-common.ts';

const f32 = Math.fround;

/** The shipped `ptSpecLambda` text. */
function shippedLambda(): string {
  const src = ptSpectralWgsl(resolveSpectralOptions({})!);
  const a = src.indexOf('fn ptSpecLambda');
  if (a < 0) throw new Error('ptSpecLambda not found');
  let depth = 0;
  for (let i = src.indexOf('{', a); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(a, i + 1);
  }
  throw new Error('unterminated ptSpecLambda');
}

const kernel = (current: string) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> us: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
${current}
fn lamAtanh(u: f32) -> f32 { return 538.0 - 138.888889 * atanh(0.85691062 - 1.82750197 * u); }
fn lamLog(u: f32) -> f32 {
    let x = 0.85691062 - 1.82750197 * u;
    return 538.0 - 138.888889 * (0.5 * log((1.0 + x) / (1.0 - x)));
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let n = arrayLength(&us);
  if (i >= n) { return; }
  let u = us[i];
  out[i] = ptSpecLambda(u);
  out[n + i] = ptSpecLambda(fract(u + 0.33333334));
  out[2u * n + i] = ptSpecLambda(fract(u + 0.6666667));
  out[3u * n + i] = lamAtanh(u);
  out[4u * n + i] = lamLog(u);
}
`;

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

try {
  const args = getArgs();
  const n = numberArg(args, 'n', 1 << 20);
  const tol = numberArg(args, 'tol', 1e-3);
  const { adapter, device } = await requestMlpDevice();
  adapterSummary = summarizeAdapter(adapter);
  deviceErrors = watchDevice(device);

  const us = new Float32Array(n);
  for (let i = 0; i < n; i++) us[i] = f32((i + 0.5) / n);
  us[0] = 0;
  us[1] = f32(1 - 2 ** -24);
  us[2] = 2 ** -24;
  us[3] = f32(1 / 3);
  us[4] = f32(2 / 3);
  const inBuf = storageBuffer(device, us, 'lambda u');
  const outBuf = storageBuffer(device, 5 * n * 4, 'lambda out');
  const module = device.createShaderModule({ code: kernel(shippedLambda()) });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  device.queue.submit([encoder.finish()]);
  const out = new Float32Array(await readBuffer(device, outBuf, 5 * n * 4));

  const metrics: Record<string, number> = {};
  const failures: string[] = [];
  const ulp = (v: number): number => 2 ** (Math.floor(Math.log2(Math.abs(v))) - 23);
  const names = ['current', 'current_rot1', 'current_rot2', 'atanh', 'log'];
  for (let a = 0; a < names.length; a++) {
    let maxNm = 0, maxUlp = 0, atU = 0, bitsDiffer = 0, nonFinite = 0, outOfRange = 0;
    for (let i = 0; i < n; i++) {
      let u = us[i]!;
      if (a === 1) u = f32(u + f32(0.33333334)) % 1;
      if (a === 2) u = f32(u + f32(0.6666667)) % 1;
      const x = f32(0.85691062 - f32(1.82750197 * u));
      const ref = 538 - 138.888889 * Math.atanh(x);
      const g = out[a * n + i]!;
      if (!Number.isFinite(g)) { nonFinite++; continue; }
      if (g < 359.9 || g > 830.1) outOfRange++;
      const d = Math.abs(g - ref);
      if (d > maxNm) { maxNm = d; atU = u; }
      maxUlp = Math.max(maxUlp, d / ulp(ref));
      if (f32(ref) !== g) bitsDiffer++;
    }
    metrics[`${names[a]}_max_nm`] = maxNm;
    metrics[`${names[a]}_max_ulp`] = maxUlp;
    metrics[`${names[a]}_at_u`] = atU;
    metrics[`${names[a]}_bits_differ`] = bitsDiffer;
    metrics[`${names[a]}_non_finite`] = nonFinite;
    metrics[`${names[a]}_out_of_range`] = outOfRange;
    if (a < 3 && (maxNm > tol || nonFinite > 0)) failures.push(`${names[a]}: max ${maxNm} nm (${maxUlp} ulp) at u = ${atU}, ${nonFinite} non-finite`);
  }
  for (const b of [inBuf, outBuf]) b.destroy();
  await drainDevice(device);
  if (deviceErrors.length) throw new Error(deviceErrors.join('\n'));
  reportResult({
    scene: 'spectral-lambda-check',
    renderer: 'ours',
    config: { n, tol },
    valid: failures.length === 0,
    metrics,
    notes: { failures },
  }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
