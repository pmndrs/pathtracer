/**
 * CPU twin of the rest-plane temporal accumulator (`rest-temporal.ts`, V890, issue #27): the same arithmetic as the WGSL, one signal (an rgba image whose
 * alpha carries the history length in the history buffers), so a unit test and the GPU check page can compare them. No DOM, no GPU.
 *
 *   temporal:  reproject the history with the (jitter-free) motion vector, 4 bilinear taps, each tap kept only if its previous viewZ matches the expected previous
 *              depth (relative `depthTol`) and its previous normal agrees (`normalTol`); renormalise over the kept taps; history count n = min(n_hist + 1, cap),
 *              out = mix(history, current, 1 / n). Fewer than `minWeight` of the bilinear weight kept = disoccluded: out = current, n = 1.
 *   spatial:   `iterations` of a 3 x 3 B3-spline a-trous filter (step 1, 2, 4, ...), weights = spline x normal^power x exp(-plane distance / (planeSigma x depth)).
 *              NO luminance edge-stopping (the point of the arm: SVGF's luminance weight is what darkens the rest plane, V760 / V77).
 */

import { roundF16Rne } from './f16-round.ts';

export interface RestTemporalOptions {
  /** History weight floor: the cap is ceil(1 / alpha) frames (default 0.02 = 50). */
  alpha: number;
  /** a-trous iterations on the diffuse signal / on the specular one. */
  blurIterations: number;
  specularIterations: number;
  /**
   * Further, wider diffuse iterations (steps 2^blurIterations ...) that run only on pixels whose history count is below `extraBelow`: a young history (after a disocclusion or a cut) is
   * noisy and needs the wide blur, an old one is better left sharp (the cloud's edge error doubles with the wide steps on a long history).
   */
  extraIterations: number;
  extraBelow: number;
  /** Relative depth tolerance of a history tap against the expected previous depth. */
  depthTol: number;
  /** Minimum dot of the previous and the current normal. */
  normalTol: number;
  /** Bilinear weight that must survive the taps' tests for the history to be used. */
  minWeight: number;
  /** a-trous: plane distance (relative to the pixel's depth) at which a neighbour's weight falls to 1/e. */
  planeSigma: number;
  /** a-trous: exponent of the normal term. */
  normalPower: number;
  /**
   * How a texture result is stored (V905). 0 = rgba16float written straight from f32: the GPU TRUNCATES toward zero on Apple / Metal (`--page f16-store-check`: textureStore -3.4e-4 mean
   * relative error, pack2x16float exact round-to-nearest), which pulls an exponential history 0.5 ulp / alpha = 1.7% below the mean (the V890 drift); kept for the A/B.
   * D3D12 truncates both the store and pack2x16float (f16-release-1217.md). 1 = rgba16float with the value first rounded to nearest-even in the shader on its f32 bits (`f16Round`, default;
   * it was a pack2x16float round trip, a no-op on D3D12). 2 = rgba32float history, stored unrounded (the blur's intermediates are still rounded f16).
   */
  historyStore: number;
}

export const REST_TEMPORAL_DEFAULTS: RestTemporalOptions = {
  alpha: 0.02,
  blurIterations: 2,
  specularIterations: 1,
  extraIterations: 1,
  extraBelow: 20,
  depthTol: 0.05,
  normalTol: 0.8,
  minWeight: 0.05,
  planeSigma: 0.03,
  normalPower: 16,
  historyStore: 1,
};

/**
 * A value rounded to binary16 toward zero (`mode` 'rtz': what the hardware store does on Metal and D3D12; finite values in the f16 range only) or to nearest even ('rtne': the
 * shaders' integer rounding `f16Round`, bit for bit: the input is taken as an f32 first, overflow gives +-inf, see `f16-round.ts`); 'none' returns it unchanged.
 */
export function roundF16(x: number, mode: 'none' | 'rtne' | 'rtz'): number {
  if (mode === 'rtne') return roundF16Rne(x);
  if (mode === 'none' || x === 0 || !Number.isFinite(x)) return x;
  const a = Math.abs(x);
  const q = Math.pow(2, Math.max(Math.floor(Math.log2(a)), -14) - 10);
  return Math.sign(x) * Math.floor(a / q) * q;
}
/** The rounding of the stored history / of the blur's intermediates for a `historyStore` setting. */
export const historyRounding = (store: number): 'none' | 'rtne' | 'rtz' => (store === 0 ? 'rtz' : store === 1 ? 'rtne' : 'none');
export const blurRounding = (store: number): 'rtne' | 'rtz' => (store === 0 ? 'rtz' : 'rtne');

export const restCap = (alpha: number): number => Math.ceil(1 / Math.max(alpha, 1e-4));

/** The inputs of one frame (render size, row 0 = top). viewZ is negative in front, 0 for no surface. motion = (NDC delta, flag, previous linear depth). */
export interface RestFrame {
  w: number;
  h: number;
  /** rgba, demodulated radiance. */
  cur: Float32Array;
  motion: Float32Array;
  viewZ: Float32Array;
  normal: Float32Array;
  /** Projection (0,0) and (1,1) entries and the rows of the view matrix's 3 x 3 (for rotating the normal to view space). */
  p00: number;
  p11: number;
  viewRows: [number[], number[], number[]];
  reset: boolean;
}

/** What survives a frame: the history (rgb + count in alpha), and the previous viewZ / normal. */
export interface RestState {
  hist: Float32Array;
  prevZ: Float32Array;
  prevN: Float32Array;
  valid: boolean;
}

export const newRestState = (w: number, h: number): RestState => ({ hist: new Float32Array(w * h * 4), prevZ: new Float32Array(w * h), prevN: new Float32Array(w * h * 4), valid: false });

const dot3 = (a: ArrayLike<number>, ai: number, b: ArrayLike<number>, bi: number) => (a[ai] as number) * (b[bi] as number) + (a[ai + 1] as number) * (b[bi + 1] as number) + (a[ai + 2] as number) * (b[bi + 2] as number);

/** Whether history tap `t` (pixel index) is consistent with the current pixel: front-facing, expected depth within `depthTol`, normals agree. */
export function tapConsistent(state: RestState, t: number, expectedDepth: number, normal: Float32Array, ni: number, o: RestTemporalOptions): boolean {
  const z = state.prevZ[t] as number;
  if (z >= 0) return false;
  if (Math.abs(-z - expectedDepth) / Math.max(expectedDepth, 1e-6) > o.depthTol) return false;
  return dot3(state.prevN, t * 4, normal, ni) >= o.normalTol;
}

/** One temporal step: returns the new history image (rgb accumulated, alpha = count). Does not touch `state`. */
export function restTemporal(state: RestState, f: RestFrame, o: RestTemporalOptions): Float32Array {
  const { w, h } = f;
  const cap = restCap(o.alpha);
  const out = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const cur = [f.cur[i * 4] as number, f.cur[i * 4 + 1] as number, f.cur[i * 4 + 2] as number];
      let res = [cur[0] as number, cur[1] as number, cur[2] as number, 1];
      const flag = f.motion[i * 4 + 2] as number;
      if (!f.reset && state.valid && flag === 2 && (f.viewZ[i] as number) < 0) {
        const ndcX = ((x + 0.5) / w) * 2 - 1;
        const ndcY = 1 - ((y + 0.5) / h) * 2;
        const pnx = ndcX - (f.motion[i * 4] as number);
        const pny = ndcY - (f.motion[i * 4 + 1] as number);
        const ppx = (pnx * 0.5 + 0.5) * w - 0.5;
        const ppy = (0.5 - pny * 0.5) * h - 0.5;
        const fx = Math.floor(ppx);
        const fy = Math.floor(ppy);
        const tx = ppx - fx;
        const ty = ppy - fy;
        const expected = f.motion[i * 4 + 3] as number;
        let ws = 0;
        let hn = 0;
        const acc = [0, 0, 0];
        for (let k = 0; k < 4; k++) {
          const dx = k & 1;
          const dy = k >> 1;
          const sx = fx + dx;
          const sy = fy + dy;
          if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
          const t = sy * w + sx;
          if (!tapConsistent(state, t, expected, f.normal, i * 4, o)) continue;
          const wt = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty);
          ws += wt;
          hn += wt * (state.hist[t * 4 + 3] as number);
          for (let c = 0; c < 3; c++) acc[c] = (acc[c] as number) + wt * (state.hist[t * 4 + c] as number);
        }
        if (ws >= o.minWeight) {
          const n = Math.min(hn / ws + 1, cap);
          const b = 1 / n;
          res = [0, 0, 0, n].map((_, c) => (c < 3 ? (acc[c] as number) / ws * (1 - b) + (cur[c] as number) * b : n));
        }
      }
      for (let c = 0; c < 4; c++) out[i * 4 + c] = roundF16(res[c] as number, historyRounding(o.historyStore));
    }
  }
  return out;
}

/** One a-trous iteration (3 x 3, `step` pixels apart) of `src` (rgba) guided by viewZ / normal; alpha is passed through. */
export function restAtrous(src: Float32Array, f: RestFrame, o: RestTemporalOptions, step: number, maxN = Infinity): Float32Array {
  const { w, h } = f;
  const out = new Float32Array(src);
  const K = [1 / 16, 2 / 16, 1 / 16, 2 / 16, 4 / 16, 2 / 16, 1 / 16, 2 / 16, 1 / 16];
  const viewPos = (x: number, y: number, d: number): [number, number, number] => [(((x + 0.5) / w) * 2 - 1) * d / f.p00, (1 - ((y + 0.5) / h) * 2) * d / f.p11, -d];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const zp = f.viewZ[i] as number;
      if (zp >= 0) continue;
      if (!((src[i * 4 + 3] as number) < maxN)) continue;
      const dp = -zp;
      const n = [f.normal[i * 4] as number, f.normal[i * 4 + 1] as number, f.normal[i * 4 + 2] as number];
      const nv = f.viewRows.map((r) => (r[0] as number) * (n[0] as number) + (r[1] as number) * (n[1] as number) + (r[2] as number) * (n[2] as number));
      const pp = viewPos(x, y, dp);
      let ws = 0;
      const acc = [0, 0, 0];
      for (let k = 0; k < 9; k++) {
        const sx = x + ((k % 3) - 1) * step;
        const sy = y + (Math.floor(k / 3) - 1) * step;
        if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
        const t = sy * w + sx;
        const zq = f.viewZ[t] as number;
        if (zq >= 0) continue;
        let wt = K[k] as number;
        if (k !== 4) {
          const nd = Math.max(dot3(f.normal, t * 4, f.normal, i * 4), 0);
          const pq = viewPos(sx, sy, -zq);
          const plane = Math.abs((nv[0] as number) * (pq[0] - pp[0]) + (nv[1] as number) * (pq[1] - pp[1]) + (nv[2] as number) * (pq[2] - pp[2]));
          wt *= Math.pow(nd, o.normalPower) * Math.exp(-plane / (o.planeSigma * dp + 1e-6));
        }
        ws += wt;
        for (let c = 0; c < 3; c++) acc[c] = (acc[c] as number) + wt * (src[t * 4 + c] as number);
      }
      for (let c = 0; c < 3; c++) out[i * 4 + c] = roundF16((acc[c] as number) / ws, blurRounding(o.historyStore));
    }
  }
  return out;
}

/** A frame of one signal: temporal, then `iterations` of a-trous on a copy (the history keeps the unblurred image). Updates `state`; returns the displayed image (alpha 1). */
export function restFrame(state: RestState, f: RestFrame, o: RestTemporalOptions, iterations: number, extra = 0): Float32Array {
  const hist = restTemporal(state, f, o);
  let img = hist;
  for (let k = 0; k < iterations + extra; k++) img = restAtrous(img, f, o, 1 << k, k < iterations ? Infinity : o.extraBelow);
  state.hist = hist;
  state.prevZ = new Float32Array(f.viewZ);
  state.prevN = new Float32Array(f.normal);
  state.valid = true;
  const shown = new Float32Array(img);
  for (let i = 0; i < f.w * f.h; i++) shown[i * 4 + 3] = 1;
  return shown;
}
