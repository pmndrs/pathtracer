/**
 * How this GPU rounds an f32 value stored to an rgba16float storage texture and through pack2x16float (V905, issue #27: the rest-plane
 * accumulator's history drifted -1.3% until its history was f32). Random f32 values in several binades go in through a storage buffer,
 * come out of a `textureStore` and a `pack2x16float`, and are compared with round-to-nearest-even and round-toward-zero (the two
 * candidates) computed in TS. A device that truncates loses half an ulp per store: an exponential history with weight b then settles at
 * about 0.5 ulp / b below the mean (3.4e-4 / 0.02 = 1.7% for a mantissa uniform in [1, 2)).
 *   node bench/runner/run.ts --page f16-store-check --no-lock
 */
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { halfToFloat, readBuffer, requestMlpDevice, storageBuffer } from './mlp-common.ts';

const N = 65536;
const W = 256;

/** The two candidate roundings of a positive f32 to f16, as values. */
function rounded(x: number): { rtne: number; rtz: number } {
  const e = Math.max(Math.floor(Math.log2(x)), -14);
  const q = Math.pow(2, e - 10);
  const r = x / q;
  const n = Math.floor(r);
  const fr = r - n;
  const up = fr > 0.5 || (fr === 0.5 && (n & 1) === 1) ? n + 1 : n;
  return { rtne: up * q, rtz: n * q };
}

const kernel = /* wgsl */ `
@group(0) @binding(0) var<storage, read> inV: array<f32>;
@group(0) @binding(1) var tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> packed: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.y * ${W}u + gid.x;
  let v = inV[i];
  textureStore(tex, vec2i(gid.xy), vec4f(v, v, v, v));
  packed[i] = pack2x16float(vec2f(v, v));
}
`;

let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];
try {
  const { adapter, device } = await requestMlpDevice();
  adapterSummary = summarizeAdapter(adapter);
  deviceErrors = watchDevice(device);
  let s = 0x1234567;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  const input = new Float32Array(N);
  for (let i = 0; i < N; i++) input[i] = Math.fround((0.05 + 0.9 * rnd()) * Math.pow(2, Math.floor(rnd() * 8) - 6)); // binades 2^-7 .. 2^0, mantissa uniform
  const inBuf = storageBuffer(device, input, 'f16 in');
  const packed = storageBuffer(device, N * 4, 'f16 packed');
  const tex = device.createTexture({ size: { width: W, height: N / W }, format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const module = device.createShaderModule({ code: kernel });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: tex.createView() }, { binding: 2, resource: { buffer: packed } }] });
  const bytesPerRow = W * 8;
  const out = device.createBuffer({ size: bytesPerRow * (N / W), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(W / 8, N / W / 8);
  pass.end();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: out, bytesPerRow }, { width: W, height: N / W });
  device.queue.submit([enc.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const texHalf = new Uint16Array(out.getMappedRange().slice(0));
  out.unmap();
  const pk = new Uint32Array(await readBuffer(device, packed, N * 4));

  const stat = { tex: { rtne: 0, rtz: 0, both: 0, neither: 0, relErr: 0 }, pack: { rtne: 0, rtz: 0, both: 0, neither: 0, relErr: 0 } };
  for (let i = 0; i < N; i++) {
    const x = input[i] as number;
    const c = rounded(x);
    for (const [name, got] of [['tex', halfToFloat(texHalf[i * 4] as number)], ['pack', halfToFloat((pk[i] as number) & 0xffff)]] as const) {
      const st = stat[name];
      const ne = got === c.rtne;
      const z = got === c.rtz;
      if (ne && z) st.both++; else if (ne) st.rtne++; else if (z) st.rtz++; else st.neither++;
      st.relErr += (got - x) / x;
    }
  }
  const metrics: Record<string, number> = { values: N };
  for (const k of ['tex', 'pack'] as const) {
    metrics[`${k}_only_rtne`] = stat[k].rtne / N;
    metrics[`${k}_only_rtz`] = stat[k].rtz / N;
    metrics[`${k}_exact_both`] = stat[k].both / N;
    metrics[`${k}_neither`] = stat[k].neither / N;
    metrics[`${k}_mean_rel_error`] = stat[k].relErr / N;
  }
  for (const b of [input, packed]) (b as unknown as GPUBuffer).destroy?.();
  await drainDevice(device);
  if (deviceErrors.length) throw new Error(deviceErrors.join('\n'));
  reportResult({ scene: 'f16-store-check', renderer: 'ours', config: { values: N }, valid: true, metrics, notes: { verdict: 'only_rtne ~ 0.5 and only_rtz ~ 0: round to nearest; only_rtz ~ 0.5 and only_rtne ~ 0: truncation' } }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
