/**
 * Non-finite tests on this GPU (P2.36). Raw f32 bit patterns go in through a storage buffer (so nothing is folded at compile time) and
 * are bitcast to f32 inside the kernel. Each test writes one bit of a per-value mask:
 *   bit 0  `rtIsFinite` (exponent bits, the library helper)          bit 1  `x != x`
 *   bit 2  chain-debug's old `bad()`: `x != x || abs(x) > 3.0e38`    bit 3  `abs(x) > 3.4028234e38` (the infinity half alone)
 *   bit 4  `x - x != 0.0`                                            bit 5  `!(x >= -3.4028234e38 && x <= 3.4028234e38)`
 * plus the bit patterns of `rtFiniteOrZero(x)` and `rtFiniteOrZero3(vec3f(x, x, 1))`, and `rtIsFinite3(vec3f(x, 1, 2))`. The expectation is
 * the exponent rule in TS. Only the helper gates the run; the float tests are reported (which values each catches on this device, and
 * which it gets wrong) because their behaviour is the compiler's choice. `node bench/runner/run.ts --page finite-check --no-lock`.
 */
import { rtFiniteWgsl, rtIsFiniteBits } from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { readBuffer, requestMlpDevice, storageBuffer } from './mlp-common.ts';

const VALUES: [string, number][] = [
  ['qnan', 0x7fc00000], ['-qnan', 0xffc00000], ['snan', 0x7f800001], ['-snan', 0xff800001], ['nan_payload', 0x7fffffff], ['nan_low_payload', 0x7fc00001],
  ['+inf', 0x7f800000], ['-inf', 0xff800000],
  ['+0', 0], ['-0', 0x80000000], ['denorm_min', 1], ['denorm_max', 0x007fffff], ['-denorm_min', 0x80000001], ['min_normal', 0x00800000],
  ['1', 0x3f800000], ['-1', 0xbf800000], ['1e30', 0x7149f2ca], ['3.2e38', 0x7f5e8b17], ['max_finite', 0x7f7fffff], ['-max_finite', 0xff7fffff],
];
const TESTS = ['bits', 'x!=x', 'old_bad', 'abs>max', 'x-x!=0', '!in_range'];
const ONE = 0x3f800000;

const kernel = /* wgsl */ `
${rtFiniteWgsl()}
@group(0) @binding(0) var<storage, read> inBits: array<u32>;
@group(0) @binding(1) var<storage, read_write> outMask: array<u32>;
@group(0) @binding(2) var<storage, read_write> outVal: array<u32>;
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&inBits)) { return; }
  let x = bitcast<f32>(inBits[i]);
  var m = 0u;
  if (!rtIsFinite(x)) { m |= 1u; }
  if (x != x) { m |= 2u; }
  if (x != x || abs(x) > 3.0e38) { m |= 4u; }
  if (abs(x) > 3.4028234e38) { m |= 8u; }
  if (x - x != 0.0) { m |= 16u; }
  if (!(x >= -3.4028234e38 && x <= 3.4028234e38)) { m |= 32u; }
  outMask[i] = m;
  let z3 = rtFiniteOrZero3(vec3f(x, x, 1.0));
  outVal[4u * i] = bitcast<u32>(rtFiniteOrZero(x));
  outVal[4u * i + 1u] = bitcast<u32>(z3.x);
  outVal[4u * i + 2u] = bitcast<u32>(z3.z);
  outVal[4u * i + 3u] = select(0u, 1u, rtIsFinite3(vec3f(x, 1.0, 2.0)));
}
`;

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
try {
  const { adapter, device } = await requestMlpDevice();
  adapterSummary = summarizeAdapter(adapter);
  deviceErrors = watchDevice(device);
  const n = VALUES.length;
  const input = storageBuffer(device, new Uint32Array(VALUES.map(([, b]) => b)), 'finite in');
  const outMask = storageBuffer(device, n * 4, 'finite mask');
  const outVal = storageBuffer(device, n * 16, 'finite values');
  const module = device.createShaderModule({ code: kernel });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [input, outMask, outVal].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(1);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const masks = new Uint32Array(await readBuffer(device, outMask, n * 4));
  const vals = new Uint32Array(await readBuffer(device, outVal, n * 16));

  const failures: string[] = [];
  const caught: Record<string, string[]> = {};
  const wrong: Record<string, string[]> = {};
  for (const t of TESTS) { caught[t] = []; wrong[t] = []; }
  VALUES.forEach(([name, bits], i) => {
    const nonFinite = !rtIsFiniteBits(bits);
    TESTS.forEach((t, b) => {
      const flagged = (((masks[i] as number) >>> b) & 1) === 1;
      if (flagged) caught[t]!.push(name);
      if (flagged !== nonFinite) wrong[t]!.push(`${name}(${flagged ? 'false positive' : 'missed'})`);
    });
    const got = [0, 1, 2, 3].map((k) => vals[4 * i + k] as number);
    const want = nonFinite ? [0, 0, ONE, 0] : [bits, bits, ONE, 1];
    if (got.some((g, k) => g !== want[k])) failures.push(`${name}: helper words ${got.map((g) => '0x' + g.toString(16))} expected ${want.map((g) => '0x' + g.toString(16))}`);
  });
  if (wrong.bits!.length) failures.push(`rtIsFinite disagrees with the exponent rule: ${wrong.bits!.join(', ')}`);
  for (const buffer of [input, outMask, outVal]) buffer.destroy();
  await drainDevice(device);
  if (deviceErrors.length) throw new Error(deviceErrors.join('\n'));
  if (failures.length) throw new Error(`finite check failed:\n${failures.join('\n')}`);
  const metrics: Record<string, number> = {};
  for (const t of TESTS) metrics[`${t}_wrong`] = wrong[t]!.length;
  reportResult({
    scene: 'finite-check',
    renderer: 'ours',
    config: { values: n },
    valid: true,
    metrics,
    notes: { caught: JSON.stringify(caught), wrong: JSON.stringify(wrong) },
  }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
