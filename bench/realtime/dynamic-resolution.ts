/**
 * Dynamic render resolution controller (issue #40 item 4, V873): picks the render size of a real-time session from its measured frame time. Pure logic, no GPU:
 * the caller feeds one frame time per frame and applies the size it returns with `session.setRenderSize` (history is cut by that call, so the controller is slow on purpose).
 *
 *  - frame times are collected into a window (after `settle` frames that follow a change: the first frames at a new size carry the cut and cold history);
 *  - the window's MEDIAN decides (one slow frame, e.g. a shader or a GC pause, moves nothing);
 *  - above `target * (1 + hysteresis)` the linear scale drops by `step`; below `target * (1 - hysteresis)` it rises by `step` only if the time PREDICTED at the larger size
 *    (median * (new area / old area)) still sits below the target by the hysteresis, so a rise cannot be followed by a drop at once (no oscillation);
 *  - the scale is a fraction of the largest render size (`maxWidth` x `maxHeight`), clamped to [`minScale`, 1], the size rounded to a multiple of `quantum`.
 *
 * Off by default everywhere it is offered (`?dynRes=1` on the showcase). The cost model (frame time ~ pixels) is the simple one; the real curve (fixed per-frame cost,
 * the upscaler's output-sized passes) is a QUIET-PASS question (docs/internal/QUIET-PASS.md, "Dynamic render resolution").
 */
export interface DynamicResolutionOptions {
  /** Largest render size (scale 1). */
  maxWidth: number;
  maxHeight: number;
  /** Frame time to hold, milliseconds. */
  targetMs: number;
  /** Dead band around the target, as a fraction (default 0.15). */
  hysteresis?: number;
  /** Smallest linear scale (default 0.5). */
  minScale?: number;
  /** Linear scale change per move (default 0.125). */
  step?: number;
  /** Frames in the median window (default 30). */
  window?: number;
  /** Frames ignored after a change (default 12). */
  settle?: number;
  /** The render size is a multiple of this many pixels (default 8: the training tiles and workgroups are 8 wide). */
  quantum?: number;
  /** Starting linear scale (default 1). */
  startScale?: number;
}

export interface RenderSizeChoice {
  width: number;
  height: number;
  scale: number;
  /** The window median that decided (ms) and the target it was compared with. */
  medianMs: number;
}

export class DynamicResolutionController {
  readonly options: Required<DynamicResolutionOptions>;
  private scaleNow: number;
  private samples: number[] = [];
  private skip: number;

  constructor(options: DynamicResolutionOptions) {
    const o = {
      hysteresis: 0.15,
      minScale: 0.5,
      step: 0.125,
      window: 30,
      settle: 12,
      quantum: 8,
      startScale: 1,
      ...options,
    };
    if (!(o.targetMs > 0)) throw new Error('DynamicResolutionController: targetMs must be positive');
    if (!(o.minScale > 0 && o.minScale <= 1)) throw new Error('DynamicResolutionController: minScale must be in (0, 1]');
    if (!(o.step > 0)) throw new Error('DynamicResolutionController: step must be positive');
    this.options = o;
    this.scaleNow = Math.min(1, Math.max(o.minScale, o.startScale));
    this.skip = o.settle;
  }

  get scale(): number {
    return this.scaleNow;
  }

  /** The render size of a linear scale: a multiple of `quantum`, at least `quantum`, at most the maximum. */
  sizeOf(scale: number): { width: number; height: number } {
    const q = this.options.quantum;
    const snap = (v: number, max: number) => Math.min(max, Math.max(q, Math.round((v * scale) / q) * q));
    return { width: snap(this.options.maxWidth, this.options.maxWidth), height: snap(this.options.maxHeight, this.options.maxHeight) };
  }

  /** Call after the caller applied a size by hand (a user choice): forgets the window and takes `scale` as the current one. */
  reset(scale = this.scaleNow): void {
    this.scaleNow = Math.min(1, Math.max(this.options.minScale, scale));
    this.samples = [];
    this.skip = this.options.settle;
  }

  /** One frame time. Returns the new size when it should change (the caller applies it), else null. */
  update(frameMs: number): RenderSizeChoice | null {
    const o = this.options;
    if (this.skip > 0) {
      this.skip--;
      return null;
    }
    this.samples.push(frameMs);
    if (this.samples.length < o.window) return null;
    const sorted = [...this.samples].sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1] as number;
    this.samples = [];
    const now = this.sizeOf(this.scaleNow);
    let next = this.scaleNow;
    if (median > o.targetMs * (1 + o.hysteresis)) next = Math.max(o.minScale, this.scaleNow - o.step);
    else if (median < o.targetMs * (1 - o.hysteresis) && this.scaleNow < 1) {
      const up = Math.min(1, this.scaleNow + o.step);
      const grown = this.sizeOf(up);
      const predicted = (median * (grown.width * grown.height)) / (now.width * now.height);
      if (predicted < o.targetMs * (1 - o.hysteresis)) next = up;
    }
    const size = this.sizeOf(next);
    if (size.width === now.width && size.height === now.height) {
      this.scaleNow = next;
      return null;
    }
    this.scaleNow = next;
    this.skip = o.settle;
    return { ...size, scale: next, medianMs: median };
  }
}
