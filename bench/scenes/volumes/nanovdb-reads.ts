/**
 * VDB-P1.10 counters: how many words of the grid pool one density lookup reads. A line-by-line TS twin of the LEAN reader `@pmndrs/vdb` generates for a FloatGrid
 * (`vdbModuleWgsl({ reader: 'lean', outside: 'zero', cache })`: `vdbAccessorInit`, `vdbReadValue`, `vdb_ln_tap`, `vdbSample`, and the descent: `vdb_ln_find` with cache `'leaf'`,
 * `vdb_ln_lower` + `vdb_ln_down` with `'lower'` / `'lowerLeaf'`), run on the grid image itself, with every `vdb_load` counted. It returns the sample too, so a test can hold it
 * against `vdbSampleTrilinearCpu`: a port that read the wrong word would return the wrong value. Browser-safe, no imports. Counts, never timings.
 *
 * The three caches (pmndrs/vdb P1.16) differ in what the accessor remembers between taps and between lookups:
 *  - `'leaf'` (the first build): the last leaf. A tap in another leaf walks from the root (8 words).
 *  - `'lower'` (what the kernels use): the last lower node (128^3 voxels). Every tap looks its leaf up in it (2 words) and reads the voxel: 24 words per sample, wherever the
 *    taps fall.
 *  - `'lowerLeaf'`: both. 1 word per tap in the cached leaf, 2 more per leaf change inside the cached lower node, 6 more per lower-node change.
 *
 * Words: a NanoVDB image as u32 (little endian), byte address `a` is word `a >> 2`. The root sits at byte `672 + word(696)` (GridData is 672 bytes, the tree's root offset its 4th
 * u64); the root starts with the index bounding box (6 x i32) and the tile count at +24 (PNanoVDB.h layout, the one the WGSL reads).
 */

/** Pool-table words `vdbAccessorInit(g)` reads before any image word: `vdbGridType` (grid count, flags, type) 3, image offset 1, `vdbIndexMin` and `vdbIndexMax` (live check 2 + 3 words) 5 each. */
export const NANOVDB_ACCESSOR_TABLE_READS = 3 + 1 + 5 + 5;
/** Image words `vdbAccessorInit` reads: the root offset. */
export const NANOVDB_ACCESSOR_IMAGE_READS = 1;
/** Words `vdbMajorantInit` reads for a grid with brick bounds: live check 2, value max, flags, range offset, range magic, dims 3, origin 3, range flags. Then 1 word per segment (2 with minima). */
export const NANOVDB_MAJORANT_INIT_READS = 2 + 1 + 1 + 1 + 1 + 3 + 3 + 1;

/** The module option `cache` of the lean reader. */
export type NanovdbCache = 'leaf' | 'lower' | 'lowerLeaf';
export const NANOVDB_CACHES: readonly NanovdbCache[] = ['leaf', 'lower', 'lowerLeaf'];

/** The lean `VdbAccessor`'s cache fields: `la` / `lk` the leaf (with cache `'lower'`: the lower node), `qa` / `qk` the lower node of `'lowerLeaf'`. Address 0 = none. */
export interface NanovdbAccessor {
  la: number;
  lk: [number, number, number];
  qa: number;
  qk: [number, number, number];
}

export class NanovdbReadCounter {
  readonly image: Uint32Array;
  readonly cache: NanovdbCache;
  readonly root: number;
  readonly lo: [number, number, number];
  readonly hi: [number, number, number];
  /** Image words read since construction / `reset()` (accessor creations are NOT in here: add `NANOVDB_ACCESSOR_*` per creation). */
  reads = 0;
  private readonly seen = new Set<number>();

  constructor(image: Uint32Array, cache: NanovdbCache = 'lower') {
    this.image = image;
    this.cache = cache;
    this.root = 672 + (image[696 >> 2] as number);
    const r = this.root >> 2;
    this.lo = [image[r] as number | 0, image[r + 1] as number | 0, image[r + 2] as number | 0];
    this.hi = [image[r + 3] as number | 0, image[r + 4] as number | 0, image[r + 5] as number | 0];
  }

  reset(): void {
    this.reads = 0;
    this.seen.clear();
  }

  /** Different words among `reads` (a word read twice since `reset()` counts once). */
  get distinct(): number {
    return this.seen.size;
  }

  accessor(): NanovdbAccessor {
    return { la: 0, lk: [0, 0, 0], qa: 0, qk: [0, 0, 0] };
  }

  private w(a: number): number {
    this.reads++;
    this.seen.add(a >>> 2);
    return this.image[a >>> 2] as number;
  }

  private bit(m: number, n: number): number {
    return (this.w(m + 4 * (n >>> 5)) >>> (n & 31)) & 1;
  }

  /** `vdb_ln_lower`: root to the lower node. (address, kind) with kind 1 the lower node, 2 upper tile, 3 root tile, 4 background. */
  private lower(i: number, j: number, k: number): [number, number] {
    const ux = i >>> 0, uy = j >>> 0, uz = k >>> 0;
    const kl = ((uz >>> 12) | ((uy >>> 12) << 21)) >>> 0;
    const kh = ((uy >>> 23) | ((ux >>> 12) << 10)) >>> 0;
    const r = this.root;
    const n = this.w(r + 24);
    for (let t = 0; t < n; t++) {
      const e = r + 64 + t * 32;
      if (this.w(e) !== kl || this.w(e + 4) !== kh) continue;
      const c = this.w(e + 8);
      if (c === 0 && this.w(e + 12) === 0) return [e + 20, 3];
      const p = r + c;
      const un = (((ux & 4095) >>> 7) << 10) | (((uy & 4095) >>> 7) << 5) | ((uz & 4095) >>> 7);
      const ue = p + 8256 + 8 * un;
      if (this.bit(p + 4128, un) === 0) return [ue, 2];
      return [p + this.w(ue), 1];
    }
    return [r + 28, 4];
  }

  /** `vdb_ln_down`: the child lookup of the lower node at `q`. (address, kind) with kind 0 leaf, 1 lower tile. */
  private down(q: number, i: number, j: number, k: number): [number, number] {
    const ln = (((i & 127) >>> 3) << 8) | (((j & 127) >>> 3) << 4) | ((k & 127) >>> 3);
    const le = q + 1088 + 8 * ln;
    if (this.bit(q + 544, ln) === 0) return [le, 1];
    return [q + this.w(le), 0];
  }

  /** `vdb_ln_find` (cache `'leaf'`): the whole descent, the same loads as `lower` then `down`. (address, kind) with kind 0 leaf, 1 lower tile, 2 upper tile, 3 root tile, 4 background. */
  private find(i: number, j: number, k: number): [number, number] {
    const f = this.lower(i, j, k);
    return f[1] === 1 ? this.down(f[0], i, j, k) : f;
  }

  private f32(a: number): number {
    this.reads++;
    this.seen.add(a >>> 2);
    return new Float32Array(this.image.buffer, this.image.byteOffset + (a & ~3), 1)[0] as number;
  }

  /** `vdbReadValue(&acc, ijk)` of the module's cache. */
  private read(acc: NanovdbAccessor, i: number, j: number, k: number): number {
    const n = ((i & 7) << 6) | ((j & 7) << 3) | (k & 7);
    const differs = (key: [number, number, number], mask: number): boolean => (i & mask) !== key[0] || (j & mask) !== key[1] || (k & mask) !== key[2];
    if (this.cache === 'lower') {
      if (acc.la === 0 || differs(acc.lk, -128)) {
        const f = this.lower(i, j, k);
        if (f[1] !== 1) return this.f32(f[0]);
        acc.la = f[0];
        acc.lk = [i & -128, j & -128, k & -128];
      }
      const d = this.down(acc.la, i, j, k);
      return d[1] !== 0 ? this.f32(d[0]) : this.f32(d[0] + 96 + 4 * n);
    }
    if (acc.la === 0 || differs(acc.lk, -8)) {
      if (this.cache === 'leaf') {
        const [address, kind] = this.find(i, j, k);
        if (kind !== 0) return this.f32(address);
        acc.la = address;
      } else {
        if (acc.qa === 0 || differs(acc.qk, -128)) {
          const f = this.lower(i, j, k);
          if (f[1] !== 1) return this.f32(f[0]);
          acc.qa = f[0];
          acc.qk = [i & -128, j & -128, k & -128];
        }
        const d = this.down(acc.qa, i, j, k);
        if (d[1] !== 0) return this.f32(d[0]);
        acc.la = d[0];
      }
      acc.lk = [i & -8, j & -8, k & -8];
    }
    return this.f32(acc.la + 96 + 4 * n);
  }

  /** `vdb_ln_tap`: a voxel outside the index bounding box is 0 without a read, else `vdbReadValue`. */
  private tap(acc: NanovdbAccessor, i: number, j: number, k: number): number {
    if (i < this.lo[0] || j < this.lo[1] || k < this.lo[2] || i > this.hi[0] || j > this.hi[1] || k > this.hi[2]) return 0;
    return this.read(acc, i, j, k);
  }

  /** `vdbSample(&acc, (x, y, z))` with `outside: 'zero'`: the trilinear density in index space (f32 arithmetic, the WGSL's mix order). */
  sample(acc: NanovdbAccessor, x: number, y: number, z: number): number {
    const bx = Math.floor(x), by = Math.floor(y), bz = Math.floor(z);
    if (bx < this.lo[0] - 1 || by < this.lo[1] - 1 || bz < this.lo[2] - 1 || bx > this.hi[0] || by > this.hi[1] || bz > this.hi[2]) return 0;
    const f = Math.fround;
    const ux = f(x - bx), uy = f(y - by), uz = f(z - bz);
    const mix = (a: number, b: number, t: number): number => f(f(a * f(1 - t)) + f(b * t));
    const x00 = mix(this.tap(acc, bx, by, bz), this.tap(acc, bx + 1, by, bz), ux);
    const x10 = mix(this.tap(acc, bx, by + 1, bz), this.tap(acc, bx + 1, by + 1, bz), ux);
    const x01 = mix(this.tap(acc, bx, by, bz + 1), this.tap(acc, bx + 1, by, bz + 1), ux);
    const x11 = mix(this.tap(acc, bx, by + 1, bz + 1), this.tap(acc, bx + 1, by + 1, bz + 1), ux);
    return mix(mix(x00, x10, uy), mix(x01, x11, uy), uz);
  }
}
