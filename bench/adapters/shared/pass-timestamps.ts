/**
 * GPU pass timestamps for a three.js WebGPURenderer without a readback inside the timed loop (P0.21, DIVERGES V551).
 *
 * three's own pool (`trackTimestamp: true`, `renderer.resolveTimestampsAsync('compute')`) cannot time a whole loop: it owns
 * ONE query set of 2048 queries (1024 passes), and when it fills it resolves it by itself with a `mapAsync` readback in the
 * middle of the loop and then forgets the earlier passes; `resolveTimestampsAsync` only reports the last frame's total.
 * A tgpt render is thousands of compute passes, so we replace the allocation hook instead:
 *
 *   - `backend.initTimestampQuery(type, uid, descriptor)` (called by three for every compute / render pass, before
 *     `beginComputePass`) is overridden to hand the pass a pair of queries from a chain of our own query sets
 *     (4096 queries each, the WebGPU maximum). Nothing is resolved while the loop runs.
 *   - after the loop (`await queue.onSubmittedWorkDone()`), `finish()` resolves every set in one command buffer, maps the
 *     result ONCE and returns the sum of (end - begin) over all passes plus the first-begin to last-end span.
 *
 * `trackTimestamp` is not needed on the renderer: the override does not look at it. The device must have the
 * `timestamp-query` feature (`createMaxDevice` requests every adapter feature). This is an internal three API (r187); the
 * adapter checks that the method exists and throws a clear error otherwise. Timestamp writes add a begin/end sample to
 * every pass and may change how a backend batches them (Metal samples at pass boundaries): the wall clock is the primary
 * number and the GPU sum is a second reading, never a replacement.
 */
const QUERIES_PER_SET = 4096;

export interface PassTimestampResult {
  /** Passes that carried a pair of timestamps. */
  passes: number;
  /** Sum of every pass's (end - begin), ms. GPU busy time inside passes (copies and gaps are not counted). */
  passMs: number;
  /** First pass begin to last pass end, ms (includes gaps between passes). */
  spanMs: number;
  /** Pairs skipped because end < begin or a stamp was 0 (a device that disjoints the timestamps). */
  invalidPairs: number;
}

/** Pure: sums begin/end pairs laid out as [b0, e0, b1, e1, ...] (nanoseconds). */
export function summarizeTimestampPairs(sets: readonly BigUint64Array[]): PassTimestampResult {
  let passes = 0;
  let invalidPairs = 0;
  let sumNs = 0n;
  let first: bigint | null = null;
  let last: bigint | null = null;
  for (const times of sets) {
    for (let i = 0; i + 1 < times.length; i += 2) {
      const begin = times[i]!;
      const end = times[i + 1]!;
      if (begin === 0n || end === 0n || end < begin) {
        invalidPairs++;
        continue;
      }
      passes++;
      sumNs += end - begin;
      if (first === null || begin < first) first = begin;
      if (last === null || end > last) last = end;
    }
  }
  return { passes, passMs: Number(sumNs) / 1e6, spanMs: first === null || last === null ? 0 : Number(last - first) / 1e6, invalidPairs };
}

interface ThreeBackendHook {
  initTimestampQuery?: (type: string, uid: string, descriptor: { timestampWrites?: unknown }) => void;
}

interface QuerySetSlot {
  querySet: GPUQuerySet;
  used: number;
}

export class PassTimestamps {
  private readonly backend: ThreeBackendHook;
  private readonly device: GPUDevice;
  private readonly original: ThreeBackendHook['initTimestampQuery'];
  private hadOwn: boolean;
  private slots: QuerySetSlot[] = [];
  private installed = false;

  constructor(device: GPUDevice, backend: unknown) {
    if (!device.features.has('timestamp-query')) throw new Error('device has no timestamp-query feature');
    this.device = device;
    this.backend = backend as ThreeBackendHook;
    if (typeof this.backend.initTimestampQuery !== 'function') throw new Error("three's backend has no initTimestampQuery (internal API changed?)");
    this.original = this.backend.initTimestampQuery;
    this.hadOwn = Object.prototype.hasOwnProperty.call(this.backend, 'initTimestampQuery');
  }

  /** Starts handing out queries to every pass three records from now on. */
  install(): void {
    if (this.installed) return;
    this.installed = true;
    this.backend.initTimestampQuery = (_type, _uid, descriptor) => {
      let slot = this.slots[this.slots.length - 1];
      if (!slot || slot.used + 2 > QUERIES_PER_SET) {
        slot = { querySet: this.device.createQuerySet({ type: 'timestamp', count: QUERIES_PER_SET }), used: 0 };
        this.slots.push(slot);
      }
      descriptor.timestampWrites = { querySet: slot.querySet, beginningOfPassWriteIndex: slot.used, endOfPassWriteIndex: slot.used + 1 };
      slot.used += 2;
    };
  }

  private uninstall(): void {
    if (!this.installed) return;
    this.installed = false;
    if (this.hadOwn) this.backend.initTimestampQuery = this.original;
    else delete this.backend.initTimestampQuery;
  }

  /** Stops allocating, then resolves everything with one readback. Call after `queue.onSubmittedWorkDone()`. */
  async finish(): Promise<PassTimestampResult> {
    this.uninstall();
    const slots = this.slots;
    this.slots = [];
    if (slots.length === 0) return { passes: 0, passMs: 0, spanMs: 0, invalidPairs: 0 };
    const bytes = slots.reduce((n, s) => n + s.used * 8, 0);
    const resolve = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readback = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    let offset = 0;
    for (const s of slots) {
      encoder.resolveQuerySet(s.querySet, 0, s.used, resolve, offset);
      offset += s.used * 8;
    }
    encoder.copyBufferToBuffer(resolve, 0, readback, 0, bytes);
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const all = new BigUint64Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const sets: BigUint64Array[] = [];
    let at = 0;
    for (const s of slots) {
      sets.push(all.subarray(at, at + s.used));
      at += s.used;
      s.querySet.destroy();
    }
    resolve.destroy();
    readback.destroy();
    return summarizeTimestampPairs(sets);
  }
}
