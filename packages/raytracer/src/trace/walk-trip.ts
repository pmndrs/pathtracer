/**
 * Walk trip counter (P1.13, issue #50): an opt-in guard for the one loop of bvh's walk that can run away on corrupt tree data.
 *
 * bvh writes its walk loops as `for (var bvhStep = 0u; bvhStep < 0xffffffffu; bvhStep++)` since 0.1.1 (a loop that ends in 2^32 steps
 * is still, for a cyclic tree, a hung dispatch: ThreeRT's took the macOS window server down). With `walkTripBudget` the module rewrites
 * ONLY that loop head, by text, the way `rtPackSceneAccess` rewrites the scene accessors:
 *
 *   - the literal bound becomes the budget (the loop keeps the one shape Tint leaves without a 64-bit counter), so a runaway ray ends
 *     after `budget` steps with the walk's own "never reached" result (a miss) instead of hanging;
 *   - the last permitted step adds one to a `var<private> rtWalkTrips` of the invocation.
 *
 * The count reaches the CPU through a tiny log buffer the kernel flushes once per invocation (`rtWalkTripFlush(id)`, at the end of the
 * kernel, never inside the walk) and the host reads after the frame (`RtBatchTracer.readTripLog()`), never in the frame loop. A step is
 * one node or leaf of either level, so `budget` is a number of nodes: a healthy ray in a million-triangle scene takes hundreds, so the
 * default (`RT_WALK_TRIP_BUDGET`, 65536) is far from a healthy walk and about 1e5 times below a hang.
 *
 * Nothing changes without the option: the walk text and every kernel built without it are byte-identical (`size-snapshot`).
 */

/** Default step budget of a walk when `walkTripBudget` is `true`-like (callers pass a number; this is the suggested one). */
export const RT_WALK_TRIP_BUDGET = 1 << 16;

/** Words of the trip log buffer (`rtTripLog`): see `RT_TRIP_LOG_WORD`. 16 bytes. */
export const RT_TRIP_LOG_WORDS = 4;
export const RT_TRIP_LOG_BYTES = RT_TRIP_LOG_WORDS * 4;
/** What each word of the log holds. Initialise it with `rtTripLogInitial()`. */
export const RT_TRIP_LOG_WORD = {
  /** Walks that reached the budget, summed over every invocation that flushed. */
  trips: 0,
  /** Invocations that had at least one trip. */
  invocations: 1,
  /** The smallest `id` an invocation passed to `rtWalkTripFlush` with a trip (0xffffffff: none). For the batch kernels the ray index. */
  firstId: 2,
  /** Reserved. */
  reserved: 3,
} as const;

/** The log's value before a frame: zero counts and no id. */
export function rtTripLogInitial(): Uint32Array<ArrayBuffer> {
  return new Uint32Array([0, 0, 0xffffffff, 0]);
}

/** The log as the host reads it after a frame. */
export interface RtTripLog {
  /** Walks that hit the budget (one invocation can trip several walks). */
  trips: number;
  /** Invocations (rays, pixels) with a trip. */
  invocations: number;
  /** Lowest id (ray / pixel index the kernel passed) with a trip, or null. */
  firstId: number | null;
}

export function rtDecodeTripLog(words: ArrayLike<number>): RtTripLog {
  return { trips: words[RT_TRIP_LOG_WORD.trips]!, invocations: words[RT_TRIP_LOG_WORD.invocations]!, firstId: words[RT_TRIP_LOG_WORD.firstId] === 0xffffffff ? null : words[RT_TRIP_LOG_WORD.firstId]! };
}

/** The loop head bvh emits (`boundedLoopWgsl('bvhStep')`); the one this transform rewrites. */
const STEP_LOOP = 'for (var bvhStep = 0u; bvhStep < 0xffffffffu; bvhStep++) {';

/** Validates a budget: an integer from 2 to 2^32 - 2. */
export function rtCheckWalkTripBudget(budget: number): number {
  if (!Number.isInteger(budget) || budget < 2 || budget > 0xfffffffe) throw new RangeError(`walkTripBudget must be an integer from 2 to 4294967294, got ${budget}`);
  return budget;
}

/**
 * Rewrites bvh's walk text: every `bvhStep` loop gets `budget` as its literal bound and counts a trip at its last permitted step.
 * Throws if the walk has no such loop (a bvh release changed the loop: the guard must not silently vanish) and declares
 * `rtWalkTrips` once.
 */
export function rtWalkTripWgsl(walk: string, budget: number): string {
  rtCheckWalkTripBudget(budget);
  const parts = walk.split(STEP_LOOP);
  if (parts.length === 1) throw new Error("rtWalkTripWgsl: bvh's walk has no `bvhStep` loop to guard (the walk text changed; update walk-trip.ts)");
  const head = `for (var bvhStep = 0u; bvhStep < ${budget}u; bvhStep++) {\n        if (bvhStep == ${budget - 1}u) { rtWalkTrips += 1u; }`;
  return `${parts.join(head)}\n// P1.13 trip counter: walks of this invocation that ran to the step budget (${budget}), flushed by rtWalkTripFlush.\nvar<private> rtWalkTrips: u32 = 0u;\n`;
}

/**
 * The log binding and the flush function, for a kernel that includes a walk made with `walkTripBudget`. Bindings: `rtTripLog` at
 * `group` / `binding`, `array<atomic<u32>, 4>` read-write storage. Call `rtWalkTripFlush(id)` once per invocation, after its walks.
 */
export function rtWalkTripLogWgsl(slot: { group: number; binding: number }): string {
  return /* wgsl */ `
@group(${slot.group}) @binding(${slot.binding}) var<storage, read_write> rtTripLog: array<atomic<u32>, ${RT_TRIP_LOG_WORDS}>;

fn rtWalkTripFlush(id: u32) {
    let n = rtWalkTrips;
    if (n != 0u) {
        atomicAdd(&rtTripLog[${RT_TRIP_LOG_WORD.trips}], n);
        atomicAdd(&rtTripLog[${RT_TRIP_LOG_WORD.invocations}], 1u);
        atomicMin(&rtTripLog[${RT_TRIP_LOG_WORD.firstId}], id);
        rtWalkTrips = 0u;
    }
}
`;
}
