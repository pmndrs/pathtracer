/**
 * Walk trip log of the integrators (P1.13a, issue #50): the pathtracer side of `walkTripBudget` (raytracer `trace/walk-trip.ts`).
 *
 * With `integrator.walkTripBudget = n` the kernels that hold a bvh walk (megakernel, wavefront intersect and shadow, the ReSTIR passes) end a ray that
 * runs `n` steps as a miss (the path ends there) and count it. The count is four words that start at ZERO, so a fresh or cleared buffer is an empty
 * log: `[trips, invocations, ~firstId, 0]` where `~firstId` is `0xffffffff - id` kept with `atomicMax` (the lowest `id` with a trip; 0 = none).
 * `id` is the pixel index in the megakernel and the ReSTIR passes, the queue slot of the path in the wavefront intersect / shadow kernels.
 *
 * Where the four words live: the megakernel binds its own 16-byte buffer (group 2 `PT_TRIP_BINDING`); the wavefront keeps them in the TAIL of its
 * counter buffer (`PTWF_TRIP_WORD`), which both kernels with a walk already bind, so no wavefront kernel gets another storage binding (Apple allows 10
 * per stage). Everything is off by default: no walk text, binding, buffer or dispatch changes (`node bench/size-snapshot.ts`).
 */
import { RT_WALK_TRIP_BUDGET, type RtTripLog } from '@pmndrs/raytracer';

export { RT_WALK_TRIP_BUDGET };

/** Group 2 binding of the megakernel's trip log (0-3 params / accumulator / fuzz / counters, 9-22 are the other features'). */
export const PT_TRIP_BINDING = 23;
/** Words and bytes of the log. */
export const PT_TRIP_LOG_WORDS = 4;
export const PT_TRIP_LOG_BYTES = PT_TRIP_LOG_WORDS * 4;
/** Storage buffers per shader stage Chrome allows on Apple GPUs whatever the device requests (see CLAUDE.md Traps). */
export const PT_STORAGE_BUFFERS_PER_STAGE = 10;

/** `var<storage>` of the megakernel's log, as `ptTripFlush` writes it. */
export function ptTripLogDeclWgsl(group = 2, binding = PT_TRIP_BINDING): string {
  return `@group(${group}) @binding(${binding}) var<storage, read_write> ptTripLog: array<atomic<u32>, ${PT_TRIP_LOG_WORDS}>;`;
}

/**
 * `ptTripFlush(id)`: adds this invocation's trips (`rtWalkTrips`, declared by the walk text) to the log at `array[base ..]`. Call it once per invocation,
 * after its last walk and never inside one. `array` is the atomic array to write (`ptTripLog`, or the wavefront's `ptwfCount`).
 */
export function ptTripFlushWgsl(array: string, base: number): string {
  return /* wgsl */ `
fn ptTripFlush(id: u32) {
    let n = rtWalkTrips;
    if (n != 0u) {
        atomicAdd(&${array}[${base}], n);
        atomicAdd(&${array}[${base + 1}], 1u);
        atomicMax(&${array}[${base + 2}], 0xffffffffu - id);
    }
}
`;
}

/** The log as the host reads it: four words from `words` starting at `at`. */
export function ptDecodeTripLog(words: ArrayLike<number>, at = 0): RtTripLog {
  const inv = words[at + 2]!;
  return { trips: words[at]!, invocations: words[at + 1]!, firstId: inv === 0 ? null : (0xffffffff - inv) >>> 0 };
}

/** Adds two logs (a kernel's and its ReSTIR passes'): counts add, `firstId` is the lower of the two ids (each log's ids are pixel indices or queue slots of its own kernels). */
export function ptMergeTripLogs(a: RtTripLog, b: RtTripLog | null): RtTripLog {
  if (!b) return a;
  const ids = [a.firstId, b.firstId].filter((v): v is number => v !== null);
  return { trips: a.trips + b.trips, invocations: a.invocations + b.invocations, firstId: ids.length ? Math.min(...ids) : null };
}

/** Storage buffers a set of bind group layouts declares (one pipeline's groups). */
export function ptStorageBufferCount(groups: readonly (readonly GPUBindGroupLayoutEntry[])[]): number {
  let n = 0;
  for (const entries of groups) for (const e of entries) if (e.buffer && (e.buffer.type === 'storage' || e.buffer.type === 'read-only-storage')) n++;
  return n;
}

/** Throws when a kernel (named) would pass `PT_STORAGE_BUFFERS_PER_STAGE` storage buffers, naming how to cut one. */
export function ptCheckStorageBuffers(kernel: string, groups: readonly (readonly GPUBindGroupLayoutEntry[])[], hint: string): number {
  const n = ptStorageBufferCount(groups);
  if (n > PT_STORAGE_BUFFERS_PER_STAGE) throw new Error(`${kernel}: ${n} storage buffers with integrator.walkTripBudget, past the ${PT_STORAGE_BUFFERS_PER_STAGE} per stage Apple GPUs allow; ${hint}`);
  return n;
}
