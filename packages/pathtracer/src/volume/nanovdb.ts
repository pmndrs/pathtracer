/**
 * P1.7 `volumes.gridSource: 'nanovdb'`: the host side of a `@pmndrs/vdb` grid pool. This package does not import `@pmndrs/vdb`: the host creates the pool and the WGSL module
 * (`vdbModuleWgsl`, `volumes.nanovdb.wgsl`) and hands both to the kernel; the types here are structural, so a `VDBGridPool` satisfies `PtNanovdbPool` as it is.
 */
import { PT_VOLUME_BINDING } from './volume-wgsl.ts';

/** What a kernel needs of a `@pmndrs/vdb` `VDBGridPool`. The kernel never owns it: whoever created the pool disposes it, after the kernels that read it. */
export interface PtNanovdbPool {
  /** Moves whenever the pool's buffer was replaced (a growth): bind groups made before are stale. */
  readonly version: number;
  /** Records the pool's pending writes (and GPU majorant builds) into `encoder`; a no-op when nothing is pending. */
  update(encoder: GPUCommandEncoder): unknown;
  bindGroupEntry(slot: { group: number; firstBinding: number }): GPUBindGroupEntry;
}

/** The pool's slot in every kernel: group 2, binding `PT_VOLUME_BINDING` (free in nanovdb mode: the grid, majorant and indirection textures and the sampler do not exist). Pass it to `vdbModuleWgsl({ slot })`. */
export const PT_NANOVDB_SLOT = { group: 2, firstBinding: PT_VOLUME_BINDING } as const;

/** Keeps a kernel's io bind group in step with the pool: update first, rebuild the group when the buffer changed. */
export class PtNanovdbSync {
  private seen: number | null = null;
  readonly pool: PtNanovdbPool;
  constructor(pool: PtNanovdbPool) {
    this.pool = pool;
  }

  /** Call at the top of an `encode`, before a bind group is built or reused. True = the io bind group must be rebuilt (the pool's buffer is a new one). */
  update(encoder: GPUCommandEncoder): boolean {
    this.pool.update(encoder); // before any bind group: a growth replaces the pool's buffer, and a group made earlier would keep reading the retired one
    const moved = this.seen !== null && this.pool.version !== this.seen;
    this.seen = this.pool.version;
    return moved;
  }

  entry(): GPUBindGroupEntry {
    return this.pool.bindGroupEntry(PT_NANOVDB_SLOT);
  }
}
