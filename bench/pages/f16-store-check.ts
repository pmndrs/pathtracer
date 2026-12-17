/**
 * How this GPU rounds an f32 value stored to an rgba16float storage texture and through pack2x16float (V905, issue #27: the rest-plane
 * accumulator's history drifted -1.3% until its history was f32). Random f32 values in several binades go in through a storage buffer,
 * come out of a `textureStore` and a `pack2x16float`, and are compared with round-to-nearest-even and round-toward-zero (the two
 * candidates) computed in TS. A device that truncates loses half an ulp per store: an exponential history with weight b then settles at
 * about 0.5 ulp / b below the mean (3.4e-4 / 0.02 = 1.7% for a mantissa uniform in [1, 2)).
 * The `texBits` lane stores the shipped helper `f16Round` (`bench/realtime/f16-round.ts`, integer rounding of the f32 bits), and a second dispatch runs it on an
 * edge list (ties, f16 subnormals, overflow, inf, NaN, f32 subnormals) and compares its f32 result bit for bit with the TS twin `roundF16Rne` (`edge_*` metrics); the
 * same edge values also go through the plain store and pack2x16float, whose results are listed in the notes (what this GPU does past 65504).
 *   node bench/runner/run.ts --page f16-store-check --no-lock
 */
import type { AdapterSummary } from '../runner/contract.ts';
import { drainDevice, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { halfToFloat, readBuffer, requestMlpDevice, storageBuffer } from './mlp-common.ts';
import { F16_ROUND_WGSL, roundF16Rne } from '../realtime/f16-round.ts';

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
${F16_ROUND_WGSL}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.y * ${W}u + gid.x;
  let v = inV[i];
  // x: v as is; y: integer rounding (f16Round, the shipped helper); z: the unpack(pack()) rounding of the V910-V914 fixes; w: v
  textureStore(tex, vec2i(gid.xy), vec4f(v, f16Round(v), unpack2x16float(pack2x16float(vec2f(v, v))).x, v));
  packed[i] = pack2x16float(vec2f(v, v));
}
`;

/** Edge values: the helper's f32 result (bits), the plain store of the value and of the helper's result (f16 bits), pack2x16float (f16 bits). */
const edgeKernel = /* wgsl */ `
@group(0) @binding(0) var<storage, read> inE: array<u32>;
@group(0) @binding(1) var<storage, read_write> outE: array<vec4u>;
@group(0) @binding(2) var etex: texture_storage_2d<rgba16float, write>;
${F16_ROUND_WGSL}
@compute @workgroup_size(64)
fn edge(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&inE)) { return; }
  let v = bitcast<f32>(inE[i]);
  let r = f16Round(v);
  outE[i] = vec4u(bitcast<u32>(r), pack2x16float(vec2f(v, r)), 0u, 0u);
  textureStore(etex, vec2i(i32(i), 0), vec4f(v, r, 0.0, 0.0));
}
`;

/** f32 bit patterns of the edge list. */
function edgeBits(): number[] {
  const f = new Float32Array(1);
  const u = new Uint32Array(f.buffer);
  const b = (x: number) => { f[0] = x; return u[0] as number; };
  const vals = [
    1, 1 + 2 ** -11, 1 + 3 * 2 ** -11, 1 + 2 ** -11 + 2 ** -23, 1 + 2 ** -11 - 2 ** -23, 0.1, 0.3333, 2 ** -14, 2 ** -14 - 2 ** -25, 2 ** -14 - 2 ** -26,
    0.5 * 2 ** -24, 0.5 * 2 ** -24 + 2 ** -40, 1.5 * 2 ** -24, 2.5 * 2 ** -24, 3.25 * 2 ** -24, 1023.5 * 2 ** -24, 1000.5 * 2 ** -24, 2 ** -30,
    65504, 65519, 65519.99, 65520, 65536, 1e5, 1e9, 3.4e38, Infinity,
  ];
  const out: number[] = [];
  for (const v of vals) { out.push(b(v)); out.push(b(-v)); }
  out.push(0, 0x80000000, 0x00000001, 0x007fffff, 0x80000001, 0x7fc00000, 0xffc00000, 0x7f800001, 0x7f7fffff, 0xff7fffff);
  if (out.length % 4) throw new Error('edge list: keep a multiple of 4 values (arrayLength of the padded storage buffer)');
  return out.map((x) => x >>> 0);
}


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

  const eb = edgeBits();
  const NE = eb.length;
  const eIn = storageBuffer(device, new Uint32Array(eb), 'f16 edge in');
  const eOut = storageBuffer(device, NE * 16, 'f16 edge out');
  const etex = device.createTexture({ size: { width: NE, height: 1 }, format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const epipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: edgeKernel }), entryPoint: 'edge' } });
  const eg = device.createBindGroup({ layout: epipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: eIn } }, { binding: 1, resource: { buffer: eOut } }, { binding: 2, resource: etex.createView() }] });
  const eRow = Math.ceil((NE * 8) / 256) * 256;
  const eTexOut = device.createBuffer({ size: eRow, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc2 = device.createCommandEncoder();
  const pass2 = enc2.beginComputePass();
  pass2.setPipeline(epipe);
  pass2.setBindGroup(0, eg);
  pass2.dispatchWorkgroups(Math.ceil(NE / 64));
  pass2.end();
  enc2.copyTextureToBuffer({ texture: etex }, { buffer: eTexOut, bytesPerRow: eRow }, { width: NE, height: 1 });
  device.queue.submit([enc2.finish()]);
  const eRes = new Uint32Array(await readBuffer(device, eOut, NE * 16));
  await eTexOut.mapAsync(GPUMapMode.READ);
  const eTex = new Uint16Array(eTexOut.getMappedRange().slice(0));
  eTexOut.unmap();
  const fb = new Float32Array(1);
  const ub = new Uint32Array(fb.buffer);
  const asF32 = (bits: number) => { ub[0] = bits >>> 0; return fb[0] as number; };
  const asBits = (x: number) => { fb[0] = x; return ub[0] as number; };
  let edgeMismatch = 0;
  let edgeZeroSign = 0;
  const edgeRows: string[] = [];
  for (let i = 0; i < NE; i++) {
    const x = asF32(eb[i] as number);
    const want = roundF16Rne(x);
    const gotBits = eRes[i * 4] as number;
    const got = asF32(gotBits);
    const exact = gotBits === asBits(want) || (Number.isNaN(got) && Number.isNaN(want));
    // an f32 subnormal input may be flushed to zero by the GPU before the sign is taken: count a +-0 swap separately
    const zeroSwap = !exact && got === 0 && want === 0;
    if (zeroSwap) edgeZeroSign++; else if (!exact) edgeMismatch++;
    const h = (k: number) => (k & 0xffff).toString(16).padStart(4, '0');
    const pkw = eRes[i * 4 + 1] as number;
    edgeRows.push(`${x}: helper ${got}${exact ? '' : zeroSwap ? ' (zero sign)' : ` MISMATCH want ${want}`}, store ${h(eTex[i * 4] as number)} storeHelper ${h(eTex[i * 4 + 1] as number)} pack ${h(pkw)} packHelper ${h(pkw >>> 16)}`);
  }
  for (const b of [eIn, eOut]) b.destroy();
  etex.destroy();

  const z0 = () => ({ rtne: 0, rtz: 0, both: 0, neither: 0, relErr: 0 });
  const stat = { tex: z0(), pack: z0(), texBits: z0(), texPack: z0() };
  for (let i = 0; i < N; i++) {
    const x = input[i] as number;
    const c = rounded(x);
    for (const [name, got] of [
      ['tex', halfToFloat(texHalf[i * 4] as number)],
      ['pack', halfToFloat((pk[i] as number) & 0xffff)],
      ['texBits', halfToFloat(texHalf[i * 4 + 1] as number)],
      ['texPack', halfToFloat(texHalf[i * 4 + 2] as number)],
    ] as const) {
      const st = stat[name];
      const ne = got === c.rtne;
      const z = got === c.rtz;
      if (ne && z) st.both++; else if (ne) st.rtne++; else if (z) st.rtz++; else st.neither++;
      st.relErr += (got - x) / x;
    }
  }
  const metrics: Record<string, number> = { values: N, edge_values: NE, edge_mismatch: edgeMismatch, edge_zero_sign: edgeZeroSign };
  for (const k of ['tex', 'pack', 'texBits', 'texPack'] as const) {
    metrics[`${k}_only_rtne`] = stat[k].rtne / N;
    metrics[`${k}_only_rtz`] = stat[k].rtz / N;
    metrics[`${k}_exact_both`] = stat[k].both / N;
    metrics[`${k}_neither`] = stat[k].neither / N;
    metrics[`${k}_mean_rel_error`] = stat[k].relErr / N;
  }
  for (const b of [input, packed]) (b as unknown as GPUBuffer).destroy?.();
  await drainDevice(device);
  if (deviceErrors.length) throw new Error(deviceErrors.join('\n'));
  reportResult({ scene: 'f16-store-check', renderer: 'ours', config: { values: N }, valid: true, metrics, notes: { verdict: 'only_rtne ~ 0.5 and only_rtz ~ 0: round to nearest; only_rtz ~ 0.5 and only_rtne ~ 0: truncation', lanes: 'tex: plain store; pack: pack2x16float; texBits: store of f16Round(v) (integer rounding, bench/realtime/f16-round.ts); texPack: store of unpack2x16float(pack2x16float(v)) (the pre-1217 chain fixes V910-V914)', edge: 'edge_mismatch = helper f32 result vs TS twin roundF16Rne, bit for bit (0 expected)', edgeRows: edgeRows.join('\n') } }, { adapter: adapterSummary, deviceErrors });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
