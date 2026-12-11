/**
 * OIDN on a progressive accumulator: the sum buffer (`array<vec4f>`, w = samples) becomes a linear HDR texture, `denoiser` runs its `rt_hdr` network on it
 * (colour only), and the result goes back into a buffer with w = 1, which the split view draws like any accumulator. No readback to the CPU.
 */
import type { Denoiser } from 'denoiser';

const WGSL = /* wgsl */ `
struct Size { width: u32, height: u32 }
@group(0) @binding(0) var<uniform> size: Size;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var colorOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var denoised: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> result: array<vec4f>;

@compute @workgroup_size(8, 8) fn meanToTexture(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= size.width || id.y >= size.height) { return; }
  let s = accum[id.y * size.width + id.x];
  // The network wants finite, non-negative HDR: a firefly's NaN or a negative lobe would spread.
  let c = clamp(select(vec3f(0.0), s.rgb / s.w, s.w > 0.0), vec3f(0.0), vec3f(60000.0));
  textureStore(colorOut, vec2i(id.xy), vec4f(c, 1.0));
}

@compute @workgroup_size(8, 8) fn textureToBuffer(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= size.width || id.y >= size.height) { return; }
  let c = textureLoad(denoised, vec2i(id.xy), 0);
  result[id.y * size.width + id.x] = vec4f(max(c.rgb, vec3f(0.0)), 1.0);
}`;

export class Oidn {
  private readonly device: GPUDevice;
  private denoiser: Promise<Denoiser> | null = null;
  private readonly module: GPUShaderModule;
  private readonly size: GPUBuffer;
  private readonly toTexture: GPUComputePipeline;
  private readonly toBuffer: GPUComputePipeline;
  /** Wall time of the last `run` (ms), the first one includes loading the weights and building the network. */
  lastMs = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.module = device.createShaderModule({ label: 'oidn io', code: WGSL });
    this.size = device.createBuffer({ label: 'oidn size', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.toTexture = device.createComputePipeline({ label: 'oidn mean', layout: 'auto', compute: { module: this.module, entryPoint: 'meanToTexture' } });
    this.toBuffer = device.createComputePipeline({ label: 'oidn result', layout: 'auto', compute: { module: this.module, entryPoint: 'textureToBuffer' } });
  }

  /** Loads the network ahead of the first run (weights come from the denoiser's default URL, jsDelivr). */
  warm(): Promise<Denoiser> {
    this.denoiser ??= import('denoiser').then(({ Denoiser }) => Denoiser.create({ device: this.device, precision: this.device.features.has('shader-f16') ? 'fp16' : 'fp32' }));
    return this.denoiser;
  }

  /** Denoises the mean of `accum` (`width` x `height`) into `result` (same layout, w = 1). */
  async run(accum: GPUBuffer, result: GPUBuffer, width: number, height: number): Promise<void> {
    const t0 = performance.now();
    const denoiser = await this.warm();
    const { device } = this;
    const color = device.createTexture({ label: 'oidn color', size: [width, height], format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    const output = device.createTexture({ label: 'oidn output', size: [width, height], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    device.queue.writeBuffer(this.size, 0, new Uint32Array([width, height, 0, 0]));
    const bytes = width * height * 16;
    const groups = [Math.ceil(width / 8), Math.ceil(height / 8)] as const;
    const encoder = device.createCommandEncoder({ label: 'oidn mean' });
    const pass = encoder.beginComputePass({ label: 'oidn mean' });
    pass.setPipeline(this.toTexture);
    pass.setBindGroup(0, device.createBindGroup({
      layout: this.toTexture.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.size } }, { binding: 1, resource: { buffer: accum, size: bytes } }, { binding: 2, resource: color.createView() }],
    }));
    pass.dispatchWorkgroups(...groups);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const out = await denoiser.denoiseTextures({ color, hdr: true, output, transfer: 'linear' });
    if (out) {
      const back = device.createCommandEncoder({ label: 'oidn result' });
      const p = back.beginComputePass({ label: 'oidn result' });
      p.setPipeline(this.toBuffer);
      p.setBindGroup(0, device.createBindGroup({
        layout: this.toBuffer.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.size } }, { binding: 3, resource: out.createView() }, { binding: 4, resource: { buffer: result, size: bytes } }],
      }));
      p.dispatchWorkgroups(...groups);
      p.end();
      device.queue.submit([back.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    color.destroy();
    output.destroy();
    this.lastMs = performance.now() - t0;
  }
}
