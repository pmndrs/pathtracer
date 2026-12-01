/**
 * P3.8: per-stage GPU time of the wavefront (`PtWavefrontOptions.stageTiming`).
 *
 * Timestamps can only be written at the boundaries of a compute pass (`timestamp-query`; the in-pass form is a Chrome-only experiment), so a stage-timed `encode`
 * puts every dispatch in its OWN compute pass with a begin / end timestamp pair, tagged with the kernel kind (camera, intersect, shade, shadow, args, sorts, ...).
 * `resolveQuerySet` copies the pairs into a mappable buffer at the end of each encode; `collect()` (async, call it after the submit, outside any timed region) reads
 * them and adds `end - begin` to the total of the pass's kind. No `mapAsync` happens inside `encode`.
 *
 * Costs and limits, all deliberate:
 *  - the split changes the GPU schedule a little (one pass boundary per dispatch instead of one per sample pass), so the SUM of the kinds is not the wall time of an
 *    unsplit render: compare the split between scenes / settings, and the sum against an unsplit render only in a paired run (QUIET-PASS.md);
 *  - a query set holds at most 4096 queries = 2048 passes between two `collect()`s; passes past that run normally, untimed, and are counted in `untimed`;
 *  - the pass kind is what the kernel does, not who asked: the R1b secondary shade of a refill queue shares the pass of its first shade kernel.
 * Nothing here is WGSL: with the option off no kernel, bind group or pass changes.
 */

const QUERY_RESOLVE = 0x200;
const COPY_SRC = 0x4;
const COPY_DST = 0x8;
const MAP_READ = 0x1;

/** WebGPU's query set limit (`count` <= 4096). */
export const PTWF_STAGE_MAX_QUERIES = 4096;

export interface PtwfStageTime {
  /** GPU milliseconds summed over every pass of this kind since the last `reset`. */
  ms: number;
  /** Passes (= dispatches) of this kind that were timed. */
  passes: number;
}

/** What `PtWavefront.stageTimes()` returns. */
export interface PtwfStageTimes {
  kinds: Record<string, PtwfStageTime>;
  /** Sum of `kinds[*].ms` (the split's own total, not an unsplit wall time). */
  totalMs: number;
  /** Passes that ran without timestamps because the query set was full between two `collect()` calls. */
  untimed: number;
}

/**
 * Sums `end - begin` per kind. `timestamps` holds one (begin, end) pair per pass in nanoseconds, `kinds[i]` is the kind of pass i. A pair whose end is not after its
 * begin (a device that does not tick between two tiny passes reads equal; a wrapped counter reads smaller) adds 0 ms but still counts as a pass. Pure: unit-tested.
 */
export function accumulateStageTimes(timestamps: ArrayLike<bigint>, kinds: readonly string[], into: Record<string, PtwfStageTime> = {}): Record<string, PtwfStageTime> {
  for (let i = 0; i < kinds.length; i++) {
    const begin = timestamps[2 * i] as bigint;
    const end = timestamps[2 * i + 1] as bigint;
    const kind = kinds[i] as string;
    const entry = (into[kind] ??= { ms: 0, passes: 0 });
    if (end > begin) entry.ms += Number(end - begin) / 1e6;
    entry.passes++;
  }
  return into;
}

export class PtwfStageTimer {
  private readonly querySet: GPUQuerySet;
  private readonly resolveBuffer: GPUBuffer;
  private readonly staging: GPUBuffer;
  private readonly capacity: number;
  /** Kinds of the passes handed a timestamp pair since the last `collect`, in order. */
  private kinds: string[] = [];
  private resolved = 0;
  private totals: Record<string, PtwfStageTime> = {};
  untimed = 0;

  constructor(device: GPUDevice, label = 'ptwf stage timing') {
    if (!device.features.has('timestamp-query')) throw new Error("PtWavefront: stageTiming needs the 'timestamp-query' device feature (request it when creating the device)");
    this.capacity = PTWF_STAGE_MAX_QUERIES / 2;
    this.querySet = device.createQuerySet({ label, type: 'timestamp', count: PTWF_STAGE_MAX_QUERIES });
    const bytes = PTWF_STAGE_MAX_QUERIES * 8;
    this.resolveBuffer = device.createBuffer({ label: `${label} resolve`, size: bytes, usage: QUERY_RESOLVE | COPY_SRC });
    this.staging = device.createBuffer({ label: `${label} staging`, size: bytes, usage: MAP_READ | COPY_DST });
  }

  /** Timestamp writes for the next pass of `kind`, or undefined (and `untimed++`) when the query set is full. */
  next(kind: string): GPUComputePassTimestampWrites | undefined {
    const i = this.kinds.length;
    if (i >= this.capacity) {
      this.untimed++;
      return undefined;
    }
    this.kinds.push(kind);
    return { querySet: this.querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 };
  }

  /** Records the resolve + copy of the pairs handed out since the last call into `encoder` (call once at the end of every encode that used `next`). */
  resolve(encoder: GPUCommandEncoder): void {
    const first = this.resolved * 2;
    const count = this.kinds.length * 2 - first;
    if (count <= 0) return;
    encoder.resolveQuerySet(this.querySet, first, count, this.resolveBuffer, first * 8);
    encoder.copyBufferToBuffer(this.resolveBuffer, first * 8, this.staging, first * 8, count * 8);
    this.resolved = this.kinds.length;
  }

  /** Reads the resolved pairs (the submit that recorded them must have been made; this waits for it), adds them to the totals and frees the slots. */
  async collect(): Promise<void> {
    const used = this.resolved;
    if (used === 0) return;
    await this.staging.mapAsync(MAP_READ, 0, used * 16);
    const stamps = new BigUint64Array(this.staging.getMappedRange(0, used * 16).slice(0));
    this.staging.unmap();
    accumulateStageTimes(stamps, this.kinds.slice(0, used), this.totals);
    this.kinds = [];
    this.resolved = 0;
  }

  get times(): PtwfStageTimes {
    const kinds = Object.fromEntries(Object.entries(this.totals).map(([k, v]) => [k, { ...v }]));
    return { kinds, totalMs: Object.values(this.totals).reduce((a, v) => a + v.ms, 0), untimed: this.untimed };
  }

  reset(): void {
    this.totals = {};
    this.untimed = 0;
    this.kinds = [];
    this.resolved = 0;
  }

  destroy(): void {
    this.querySet.destroy();
    this.resolveBuffer.destroy();
    this.staging.destroy();
  }
}
