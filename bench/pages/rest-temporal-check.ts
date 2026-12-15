/**
 * V890: the rest-plane temporal accumulator (`bench/realtime/rest-temporal.ts`) on the GPU against its CPU twin (`rest-temporal-math.ts`), synthetic planes on a slanted wall:
 * frames 1 (reset), 2-3 static, 4 half-pixel shift (bilinear taps), 5 a depth step (disocclusion on the right half), 6 a normal change on the bottom, 7 reset. Inputs are rounded
 * through f16 first (the textures are rgba16float), so the only differences are the f16 storage of the history and the blur's intermediate images.
 *
 *   node bench/runner/run.ts --page rest-temporal-check --no-lock [--args w=30 h=22 blur=2 sblur=1 extra=2]
 */
import { readTextureRgba16f } from '../realtime/chain.ts';
import type { ArmInputs } from '../realtime/denoiser-arm.ts';
import { RestTemporalArm } from '../realtime/rest-temporal.ts';
import { newRestState, REST_TEMPORAL_DEFAULTS, restFrame, type RestFrame } from '../realtime/rest-temporal-math.ts';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter, watchDevice } from '../runner/page-client.ts';
import { requestMlpDevice } from './mlp-common.ts';

const twinStates: ReturnType<typeof newRestState>[] = [];
let adapterSummary: AdapterSummary | null = null;
let deviceErrors: string[] = [];

/** f32 -> nearest f16 -> f32 (round to nearest even), and the bits. */
function toHalfBits(v: number): number {
  const f = new Float32Array([v]);
  const x = new Uint32Array(f.buffer)[0] as number;
  const sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m |= 0x800000;
    const shift = 14 - e;
    let h = m >> shift;
    const rem = m & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (e << 10) | (m >> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return sign | h;
}
function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const f = h & 1023;
  if (e === 0) return s * f * 2 ** -24;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}
const r16 = (v: number) => halfToFloat(toHalfBits(v));

try {
  const args = getArgs();
  const W = numberArg(args, 'w', 30);
  const H = numberArg(args, 'h', 22);
  const blur = numberArg(args, 'blur', 2);
  const sblur = numberArg(args, 'sblur', 1);
  const extra = numberArg(args, 'extra', 2);
  const { adapter, device } = await requestMlpDevice();
  adapterSummary = summarizeAdapter(adapter);
  deviceErrors = watchDevice(device);
  const o = { ...REST_TEMPORAL_DEFAULTS, blurIterations: blur, specularIterations: sblur, extraIterations: extra, extraBelow: 3.5 };
  const arm = await RestTemporalArm.create(device, o);
  arm.configure(W, H);

  const mkTex = (format: GPUTextureFormat) => device.createTexture({ size: { width: W, height: H }, format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC });
  const tex = { diffuse: mkTex('rgba16float'), specular: mkTex('rgba16float'), motion: mkTex('rgba16float'), normal: mkTex('rgba16float'), viewZ: mkTex('r32float') };
  const upload16 = (t: GPUTexture, data: Float32Array) => device.queue.writeTexture({ texture: t }, new Uint16Array(Array.from(data, toHalfBits)), { bytesPerRow: W * 8 }, { width: W, height: H });
  const uploadZ = (t: GPUTexture, data: Float32Array) => device.queue.writeTexture({ texture: t }, data as Float32Array<ArrayBuffer>, { bytesPerRow: W * 4 }, { width: W, height: H });

  let seed = 12345;
  const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const proj = new Float32Array(16);
  proj[0] = 1.2;
  proj[5] = 1.7;
  const rows: [number[], number[], number[]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const metrics: Record<string, number> = {};
  const failures: string[] = [];
  const names = ['reset', 'static2', 'static3', 'shift', 'depthstep', 'normalchange', 'reset2'];
  const n = W * H;
  for (let f = 0; f < names.length; f++) {
    const cur = [new Float32Array(n * 4), new Float32Array(n * 4)];
    for (const c of cur) for (let i = 0; i < n; i++) { for (let k = 0; k < 3; k++) c[i * 4 + k] = r16(rnd() * 2); c[i * 4 + 3] = 1; }
    const motion = new Float32Array(n * 4);
    const normal = new Float32Array(n * 4);
    const viewZ = new Float32Array(n);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let z = -(4 + 0.05 * x);
        const slant = [-0.2, 0, 1];
        let nn = slant.map((v) => v / Math.hypot(...slant));
        if (names[f] === 'depthstep' && x >= W / 2) z = -8;
        if (names[f] === 'normalchange' && y >= H / 2) nn = [0.6, 0.0, 0.8];
        viewZ[i] = r16(z) as number;
        normal.set(nn.map(r16), i * 4);
        const mx = names[f] === 'shift' ? -(0.5 / W) * 2 : 0;
        motion.set([r16(mx), 0, 2, r16(-z)], i * 4);
      }
    }
    // the previous depth at the shifted taps differs slightly (slanted wall): that is part of the test
    upload16(tex.diffuse, cur[0] as Float32Array);
    upload16(tex.specular, cur[1] as Float32Array);
    upload16(tex.motion, motion);
    upload16(tex.normal, normal);
    uploadZ(tex.viewZ, viewZ);
    const reset = names[f]!.startsWith('reset');
    const out = arm.dispatch({ tex, depth: undefined, camera: { view, projection: proj, prevView: view, prevProjection: proj, near: 0.05, far: 200, jitter: [0, 0], position: [0, 0, 0] }, ptCamera: undefined, reset } as unknown as ArmInputs);
    if (out.kind !== 'split') throw new Error('expected a split output');
    const gD = await readTextureRgba16f(device, out.diffuse);
    const gS = await readTextureRgba16f(device, out.specular);
    const frame = (c: Float32Array): RestFrame => ({ w: W, h: H, cur: c, motion, viewZ, normal, p00: proj[0] as number, p11: proj[5] as number, viewRows: rows, reset });
    const twinD = (twinStates[0] ??= newRestState(W, H));
    const twinS = (twinStates[1] ??= newRestState(W, H));
    const tD = restFrame(twinD, frame(cur[0] as Float32Array), o, blur, extra);
    const tS = restFrame(twinS, frame(cur[1] as Float32Array), o, sblur);
    for (const [label, g, t] of [['diffuse', gD, tD], ['specular', gS, tS]] as const) {
      let worst = 0;
      for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs((g.data[i * 4 + k] as number) - (t[i * 4 + k] as number)) / (Math.abs(t[i * 4 + k] as number) + 0.05));
      metrics[`${label}_${names[f]}_max_rel_err`] = worst;
      if (worst > 4e-3) failures.push(`${label} ${names[f]}: ${worst}`);
    }
  }
  arm.dispose();
  reportResult(
    { scene: 'synthetic', renderer: 'rest-temporal', config: { w: W, h: H, blur, sblur, extra, options: o }, valid: deviceErrors.length === 0 && failures.length === 0, metrics, notes: { failures } },
    { adapter: adapterSummary, deviceErrors },
  );
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors });
}
