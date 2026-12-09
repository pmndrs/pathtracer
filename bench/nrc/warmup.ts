/**
 * The warm-up schedule of `NrcCache` (N11.8 / N11.10), as pure functions so it can be tested without a GPU. `trained` is the number of frames
 * trained since the warm-up window (re)started (`NrcCache.trainedFrames - warmFrom`).
 */
export type NrcWarmupMode = 'gate' | 'share' | 'depth' | 'local';

export interface NrcWarmupSettings {
  warmupMode: NrcWarmupMode;
  warmupFrames: number;
  rampStartFrames: number;
  rampDepthStart: number;
  queryDepth: number;
  trainDepth: number;
  localFrames: number;
}

export interface NrcWarmFrame {
  /** The window is open: training steps are boosted and, in 'gate' mode, the image is plain. */
  warming: boolean;
  /** 0 until `rampStartFrames`, 1 from `warmupFrames` on. */
  progress: number;
  /** Vertex the display queries end at this frame (0xffffffff: none). */
  stopDepth: number;
  /** The 'share' ramp's p in units of 2^-24, quantised to 1/64 (full when the mode is not 'share'). */
  rampShare: number;
  /** The 'local' cell age in frames (0: the test is bypassed). */
  localFrames: number;
}

export const NRC_NO_STOP = 0xffffffff;

export function nrcWarmFrame(s: NrcWarmupSettings, trained: number): NrcWarmFrame {
  const warming = trained < s.warmupFrames;
  let progress = 1;
  if (warming) {
    const start = Math.min(Math.max(0, s.rampStartFrames), s.warmupFrames - 1);
    progress = Math.max(0, Math.min(1, (trained - start) / (s.warmupFrames - start)));
  }
  let stopDepth = s.queryDepth;
  if (s.warmupMode === 'gate') stopDepth = warming ? NRC_NO_STOP : s.queryDepth;
  else if (s.warmupMode === 'depth') {
    const start = Math.min(s.trainDepth, Math.max(s.queryDepth, s.rampDepthStart));
    stopDepth = Math.round(start + (s.queryDepth - start) * progress);
  }
  return {
    warming,
    progress,
    stopDepth,
    rampShare: s.warmupMode === 'share' ? Math.round(progress * 64) * 262144 : 1 << 24,
    localFrames: s.warmupMode === 'local' ? Math.max(1, Math.round(s.localFrames)) : 0,
  };
}
