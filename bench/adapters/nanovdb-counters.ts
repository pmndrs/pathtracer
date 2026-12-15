/**
 * VDB-P1.10 counters (CPU, deterministic, NO timings): what the tracking loops of a grid medium do per ray under each majorant, and what one density lookup reads under each
 * grid storage, on the real scenes. Input for the brick-vs-nodeMax and NanoVDB-vs-atlas decisions; the timing A/B is the quiet pass's (docs/internal/QUIET-PASS.md).
 *
 *   node bench/adapters/nanovdb-counters.ts [--scenes vol-vdb-wdas-cloud,vol-vdb-bunny-cloud,vol-cl-cloud256] [--grid 24] [--repeats 4] [--out bench/results/nanovdb-counters]
 *
 * Needs the scenes' `.f32` density files (`vdb-grid.ts`, `cloud-grid.ts`). Writes `<out>/counters.json` and `<out>/COUNTERS.md`.
 *
 * Rays (the same for every mode), in the scene's own units and with its own sigma_t:
 *  - `camera`: the pixel centres of a `grid` x `grid` lattice over the film, each ray taken through the whole medium (its chord through the grid's support box);
 *  - `sun`: `grid` x `grid` parallel rays towards the scene's directional light through a lattice across the box (the direction of the shadow rays).
 * Per ray and majorant the loops are RUN on the CPU with a seeded generator (`repeats` times), exactly as the kernels' loops are written:
 *  - `transmittance`: ratio tracking over the whole chord (`ptVolTrBrick` / `ptVolTr`): every tentative collision is one density lookup;
 *  - `flight`: delta tracking from the chord's start to the first real collision or the exit (`ptVolSampleBrick` / `ptVolSample`).
 * Counted: `steps` (majorant segments entered: DDA cells for `brick`, 1 for `global`, HDDA spans for `nodeMax`), `lookups` (tentative collisions = density lookups) and `nulls`
 * (tentative collisions that were not real). Next to them the closed-form expectation of the transmittance walk (sigma_t x integral of the bound, of the density), as a check.
 *
 * Majorants: `global` (the grid's max), `brick` (this repo's 8^3 bricks = `@pmndrs/vdb`'s `align: 'pathtracer'` bricks: same cells, same values, so the counts hold for the dense
 * texture, the atlas and the pool alike), `nodeMax` (`@pmndrs/vdb`'s walk over the NanoVDB tree's own node maxima, no extra data; its CPU twin `majorantWalk` is NOT a public
 * export, it is imported by path from the installed package's `dist/tools/internal.js`, and the row is left out when that file is missing).
 *
 * Storage (what ONE density lookup reads, at the positions where the brick walk's tentative collisions fall):
 *  - `dense`: 8 texel loads; `atlas`: 1 indirection load + 8 texel loads (1 when the brick is empty);
 *  - `nanovdb`: words of the pool's storage buffer read by the lean reader (`NanovdbReadCounter`), per accessor cache (`'leaf'`, `'lower'`, `'lowerLeaf'`: pmndrs/vdb P1.16) and
 *    per accessor lifetime: `cold` = a new accessor per lookup (the first build of VDB-P1.7 with cache `'leaf'`: 14 table words + the root offset + the tree descents + 8 values),
 *    `carried` = one accessor per ray segment kept across its lookups (what the kernels do now, with cache `'lower'`; 15 words at the segment's first lookup, counted apart and
 *    also folded in as "incl. the accessor"). Counted on both loops of the brick walk: the transmittance walk (shadow rays: every lookup of the chord) and the free flight (to the first real
 *    collision). When the installed `@pmndrs/vdb` has `dist/tools/internal.js`, its own load-counting twin (`LeanReadCounter`) runs next to ours on every lookup and every
 *    disagreement is counted (`twinMismatch`, 0 expected).
 *  A word of a storage buffer and a texel of a 3D texture do not cost the same; these are counts, the cost is the timing A/B.
 * Memory: the r32float dense texture, the V3.2 atlas + indirection (`buildBrickAtlas`, r32float and r16float), the NanoVDB image + its brick range.
 * Kernel text (`kernels.json`, the last section): bytes of the shipped megakernel and wavefront intersect / shadow kernels of `bench/kernel-variants.ts`'s grid medium, dense
 * against the pool as first built and as built now (the files of `node bench/size-snapshot.ts`: `vol-grid*`, `vol-grid-nanovdb*`).
 */
import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { brickAtlasMemory, brickDims, brickMajorants, buildBrickAtlas, ddaSegments, gridWorldToIndex, ptCameraBasis, ptMegakernelWgsl, ptWavefrontBuild, type PtLookAtCamera } from '@pmndrs/pathtracer';
import { buildCaps } from '@pmndrs/raytracer';
import { vdbBrickMajorant } from '@pmndrs/vdb/tools';
import { getScene } from '../scenes/index.ts';
import { NANOVDB_ACCESSOR_IMAGE_READS, NANOVDB_ACCESSOR_TABLE_READS, NANOVDB_CACHES, NANOVDB_MAJORANT_INIT_READS, NanovdbReadCounter, type NanovdbAccessor, type NanovdbCache } from '../scenes/volumes/nanovdb-reads.ts';
import { nanovdbImageFromDense, nanovdbModuleWgsl } from '../scenes/volumes/vdb-nanovdb.ts';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
type V3 = [number, number, number];
interface Seg { t0: number; t1: number; max: number }
interface Ray { a: V3; b: V3 }

/** mulberry32. */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Trilinear density in index space, zero outside (the twin of `ptVolDensity`; `gridDensity` without the matrix). */
function denseSampler(d: Float32Array, [nx, ny, nz]: readonly [number, number, number]): (x: number, y: number, z: number) => number {
  const at = (i: number, j: number, k: number): number => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : (d[i + nx * (j + ny * k)] as number));
  return (x, y, z) => {
    const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
    const fx = x - i, fy = y - j, fz = z - k;
    const x00 = at(i, j, k) * (1 - fx) + at(i + 1, j, k) * fx, x10 = at(i, j + 1, k) * (1 - fx) + at(i + 1, j + 1, k) * fx;
    const x01 = at(i, j, k + 1) * (1 - fx) + at(i + 1, j, k + 1) * fx, x11 = at(i, j + 1, k + 1) * (1 - fx) + at(i + 1, j + 1, k + 1) * fx;
    return (x00 * (1 - fy) + x10 * fy) * (1 - fz) + (x01 * (1 - fy) + x11 * fy) * fz;
  };
}

type MajorantWalk = (image: Uint32Array, majorant: null, o: V3, d: V3, options: { mode: 'nodeMax'; outside: 'zero'; tMin?: number; tMax?: number }) => { t0: number; t1: number; max: number; lookups: number }[];
/** `@pmndrs/vdb`'s own load counter of its lean reader (P1.16; a tools internal, not a package export). */
interface LeanCounter {
  reset(): void;
  readonly counts: { table: number; image: number; distinct: number };
  accessor(init?: 'checked' | 'unchecked'): unknown;
  sample(acc: unknown, xyz: readonly [number, number, number]): number;
}
type LeanCounterClass = new (image: Uint32Array, options: { cache: NanovdbCache; outside: 'zero' }) => LeanCounter;

/**
 * `@pmndrs/vdb`'s internal CPU twins: its majorant walks (the `nodeMax` mode has no public CPU function) and its lean-reader load counter. Null fields when the installed
 * package has no such file or export.
 */
async function loadInternals(): Promise<{ majorantWalk: MajorantWalk | null; LeanReadCounter: LeanCounterClass | null }> {
  try {
    const file = join(realpathSync(join(REPO, 'bench', 'node_modules', '@pmndrs', 'vdb')), 'dist', 'tools', 'internal.js');
    if (!existsSync(file)) return { majorantWalk: null, LeanReadCounter: null };
    const mod = (await import(pathToFileURL(file).href)) as { majorantWalk?: MajorantWalk; LeanReadCounter?: LeanCounterClass };
    return { majorantWalk: mod.majorantWalk ?? null, LeanReadCounter: mod.LeanReadCounter ?? null };
  } catch {
    return { majorantWalk: null, LeanReadCounter: null };
  }
}

const ACCESSOR_READS = NANOVDB_ACCESSOR_TABLE_READS + NANOVDB_ACCESSOR_IMAGE_READS;
type PerCache = Record<NanovdbCache, number>;
const perCache = (): PerCache => ({ leaf: 0, lower: 0, lowerLeaf: 0 });
/** What the density lookups of one loop (transmittance walk or free flight) over the brick walk read, summed over rays and repeats. */
interface StorageCount {
  /** Ray segments through the grid the loop ran on, and those with no lookup at all (they make no accessor: it is made at the first lookup). */
  segments: number;
  emptySegments: number;
  lookups: number;
  dense: number;
  atlas: number;
  /** NanoVDB pool words, a new accessor per lookup (its 15 words included) / one accessor per segment (its 15 words NOT included), and the distinct words of the latter. */
  cold: PerCache;
  carried: PerCache;
  carriedDistinct: PerCache;
  valueMismatch: number;
  twinMismatch: number;
}
const storageCount = (): StorageCount => ({ segments: 0, emptySegments: 0, lookups: 0, dense: 0, atlas: 0, cold: perCache(), carried: perCache(), carriedDistinct: perCache(), valueMismatch: 0, twinMismatch: 0 });

interface LoopCount { steps: number; lookups: number; nulls: number }
const zero = (): LoopCount => ({ steps: 0, lookups: 0, nulls: 0 });

/**
 * One run of a tracking loop over the segments of a majorant. `stopAtReal`: delta tracking (free flight: ends at the first real collision); else ratio tracking over every segment.
 * `sigma`: the medium's extinction per unit density. `onLookup(t)`: called for every tentative collision (the density lookups), returns the density there.
 */
function track(segs: readonly Seg[], sigma: number, rand: () => number, stopAtReal: boolean, onLookup: (t: number) => number, out: LoopCount): void {
  for (const s of segs) {
    out.steps++;
    const mu = s.max * sigma;
    if (!(mu > 0)) continue;
    let t = s.t0;
    for (;;) {
      t -= Math.log(1 - rand()) / mu;
      if (t >= s.t1) break;
      out.lookups++;
      const real = rand() < (onLookup(t) * sigma) / mu;
      if (!real) out.nulls++;
      else if (stopAtReal) return;
    }
  }
}

interface ModeResult {
  transmittance: LoopCount;
  flight: LoopCount;
  /** sigma_t x integral of the bound over the chord: the expected lookups of the transmittance walk. */
  expectedLookups: number;
  nullShare: number;
  /** nodeMax only: accessor queries the walk itself costs per ray (`MajorantSegment.lookups`). */
  walkQueries?: number;
}

/** Bytes of the shipped kernel text of one grid medium (the scene of `bench/kernel-variants.ts`): dense, the pool as first built, the pool now, and what each module option does. */
function kernelText(): { rows: Record<string, unknown>[]; md: string[] } {
  const caps = buildCaps({ features: new Set(['subgroups', 'shader-f16', 'timestamp-query']), limits: {} }, new Set());
  const layout = { normals: true, uvs: false, positions: true };
  const materials = [{ interior: 0, exterior: 0, boundary: false }, { interior: 1, exterior: 0, boundary: true }];
  const grid = { resolution: [8, 8, 8], worldToIndex: [8, 0, 0, 3.5, 0, 8, 0, 3.5, 0, 0, 8, 3.5], densityMax: 1 };
  const medium = { sigmaT: [1, 1, 1], albedo: [0.9, 0.9, 0.9], g: 0.3 };
  const sizes = (volumes: object, prune = true): { megakernel: number; intersect: number; shadow: number } => {
    const o = { format: {}, layout, integrator: { volumes }, ...(prune ? {} : { prune: false }) };
    const wf = ptWavefrontBuild(caps, o as never);
    return { megakernel: ptMegakernelWgsl(caps, o as never).length, intersect: wf.intersect.code.length, shadow: wf.shadow.code.length };
  };
  const rows: Record<string, unknown>[] = [];
  const kb = (n: number): string => (n / 1000).toFixed(1);
  const md: string[] = ['## Kernel text', '', 'Bytes of the shipped WGSL (pruned, names shortened, minified: what `node bench/size-snapshot.ts` writes as `vol-grid*` and `vol-grid-nanovdb*`), one grid medium, KB = 1000 bytes. "first build": a new accessor per lookup, cache `\'leaf\'`, the whole module API. "now": one accessor per segment, cache `\'lower\'`, `keep`.', '',
    '| kernel | majorant | dense | pool, first build | pool, now | now - first | now - dense | module text first / now |', '|---|---|---:|---:|---:|---:|---:|---:|'];
  const notes: string[] = [];
  for (const [name, brick, minima, extra] of [['global', false, false, {}], ['brick', true, false, { majorant: 'brick' }], ['brick + minima (decomposition)', true, true, { majorant: 'brick', freeFlight: 'decomposition' }]] as const) {
    const pool = (o: { cache: NanovdbCache; keep: boolean; accessor: 'segment' | 'lookup' }): { volumes: object; module: number } => {
      const wgsl = nanovdbModuleWgsl({ brick, minima, cache: o.cache, keep: o.keep });
      return { volumes: { media: [{ ...medium, grid: { ...grid, gridId: 0 } }], materials, gridSource: 'nanovdb', nanovdb: { wgsl, accessor: o.accessor }, ...extra }, module: wgsl.length };
    };
    const dense = sizes({ media: [{ ...medium, grid }], materials, ...extra });
    const first = pool({ cache: 'leaf', keep: false, accessor: 'lookup' });
    const now = pool({ cache: 'lower', keep: true, accessor: 'segment' });
    const firstSizes = sizes(first.volumes), nowSizes = sizes(now.volumes);
    // what each change does on its own, megakernel bytes
    const steps = {
      accessorPerSegment: sizes(pool({ cache: 'leaf', keep: false, accessor: 'segment' }).volumes).megakernel - firstSizes.megakernel,
      cacheLower: sizes(pool({ cache: 'lower', keep: false, accessor: 'lookup' }).volumes).megakernel - firstSizes.megakernel,
      cacheLowerLeaf: sizes(pool({ cache: 'lowerLeaf', keep: false, accessor: 'lookup' }).volumes).megakernel - firstSizes.megakernel,
      keep: sizes(pool({ cache: 'leaf', keep: true, accessor: 'lookup' }).volumes).megakernel - firstSizes.megakernel,
      keepUnpruned: sizes(pool({ cache: 'leaf', keep: true, accessor: 'lookup' }).volumes, false).megakernel - sizes(first.volumes, false).megakernel,
      nowWithLowerLeaf: sizes(pool({ cache: 'lowerLeaf', keep: true, accessor: 'segment' }).volumes).megakernel,
    };
    rows.push({ majorant: name, dense, first: { ...firstSizes, moduleText: first.module }, now: { ...nowSizes, moduleText: now.module }, megakernelSteps: steps });
    for (const k of ['megakernel', 'intersect', 'shadow'] as const) {
      md.push(`| ${k === 'megakernel' ? 'megakernel' : `wavefront ${k}`} | ${name} | ${kb(dense[k])} | ${kb(firstSizes[k])} | ${k === 'megakernel' ? `**${kb(nowSizes[k])}**` : kb(nowSizes[k])} | ${nowSizes[k] - firstSizes[k] >= 0 ? '+' : ''}${nowSizes[k] - firstSizes[k]} B | +${kb(nowSizes[k] - dense[k])} | ${k === 'megakernel' ? `${kb(first.module)} / ${kb(now.module)}` : ''} |`);
    }
    const sg = (n: number): string => `${n >= 0 ? '+' : ''}${n} B`;
    notes.push(`${name}: accessor per segment ${sg(steps.accessorPerSegment)}, cache \`'lower'\` ${sg(steps.cacheLower)}, cache \`'lowerLeaf'\` ${sg(steps.cacheLowerLeaf)}, \`keep\` ${sg(steps.keep)} (${sg(steps.keepUnpruned)} with \`prune: false\`); \`'lowerLeaf'\` with one accessor per segment and \`keep\`: ${kb(steps.nowWithLowerLeaf)} KB`);
  }
  // #70: the walk over the tree's node maxima (vendored reader + march layer, no brick range)
  {
    const wgsl = nanovdbModuleWgsl({ brick: true, minima: false, walk: 'nodeMax' });
    const node = sizes({ media: [{ ...medium, grid: { ...grid, gridId: 0 } }], materials, gridSource: 'nanovdb', nanovdb: { wgsl }, majorant: 'brick' });
    const brickNow = (rows.find((r) => r.majorant === 'brick') as { now: { megakernel: number; intersect: number; shadow: number } }).now;
    rows.push({ majorant: 'nodeMax (#70)', now: { ...node, moduleText: wgsl.length } });
    md.push('', `**nodeMax walk** (#70, \`vol-grid-nanovdb-nodemax*\`, bench \`pt_nvdb_majorant=nodeMax\`; vendored reader + march layer, module text ${kb(wgsl.length)} KB before pruning): megakernel ${kb(node.megakernel)} KB (brick walk ${kb(brickNow.megakernel)}, +${kb(node.megakernel - brickNow.megakernel)}), wavefront intersect ${kb(node.intersect)} KB (+${kb(node.intersect - brickNow.intersect)}), shadow ${kb(node.shadow)} KB (+${kb(node.shadow - brickNow.shadow)}).`);
  }
  md.push('', `Megakernel bytes of each change alone, against the first build: ${notes.join('. ')}.`, '',
    '`keep` cuts the module TEXT by 2.1-2.4 KB, but the kernel builders already drop every function the entry point does not reach (`prune`, on by default), so the shipped kernel had none of that text in the first build either: `keep` moves the shipped bytes by 0-2 (it does shorten an unpruned build, and what a host has to parse before pruning). The lower-node cache and the accessor argument are new text the kernels do call. The pool kernels are therefore 0.2-0.3 KB LARGER than in the first build, not smaller, and every megakernel with the pool stays at or over the ~50 KB DXC class (VDB-P1.13).', '');
  return { rows, md };
}

async function main(): Promise<void> {
  const { values } = parseArgs({ options: { scenes: { type: 'string', default: 'vol-vdb-wdas-cloud,vol-vdb-bunny-cloud,vol-cl-cloud256' }, grid: { type: 'string', default: '24' }, repeats: { type: 'string', default: '4' }, out: { type: 'string', default: 'bench/results/nanovdb-counters' } } });
  const G = Number(values.grid), REPEATS = Number(values.repeats);
  const { majorantWalk, LeanReadCounter } = await loadInternals();
  const report: Record<string, unknown>[] = [];
  const md: string[] = ['# NanoVDB counters (VDB-P1.10)', '', `\`node bench/adapters/nanovdb-counters.ts --grid ${G} --repeats ${REPEATS}\`. CPU, seeded, no timings. Per ray means; the loops are run as the kernels write them (see the script's header).`, '',
    'NanoVDB reads are words of the pool\'s storage buffer, for the lean reader of `@pmndrs/vdb` with `outside: \'zero\'`. **First build** (the PR as opened): a new accessor in every density lookup, cache `\'leaf\'`. **Now**: one accessor per ray segment through the medium, cache `\'lower\'` (bench `pt_nvdb_cache`, `pt_nvdb_accessor` switch). Cache `\'lowerLeaf\'` reads about half the words of `\'lower\'` but is not the default: on Apple Metal the brick megakernel with `volumes.outputs` renders a wrong image with it (TASKS VDB-P1.14; right on SwiftShader, and every other combination is right on Metal). The accessor\'s own set-up is 15 words, read at a segment\'s first lookup (a segment without a lookup reads none); "incl. the accessor" spreads it over the segment\'s lookups.', ''];
  for (const name of values.scenes.split(',').filter(Boolean)) {
    const scene = getScene(name);
    const entry = Object.entries(scene.media ?? {}).find(([, m]) => m.type === 'grid');
    if (!entry) throw new Error(`${name}: no grid medium`);
    const [mediumName, med] = entry;
    if (med.type !== 'grid' || !med.densityFile) throw new Error(`${name}: the grid medium has no densityFile`);
    const file = join(REPO, 'bench', 'assets', med.densityFile);
    if (!existsSync(file)) throw new Error(`${file} is missing: node bench/scenes/volumes/${name.includes('cloud256') ? 'cloud-grid' : 'vdb-grid'}.ts`);
    const raw = readFileSync(file);
    const dense = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    const res = med.resolution as [number, number, number];
    const owner = scene.meshes.find((m) => m.medium?.interior === mediumName);
    const W = gridWorldToIndex(res, med.bounds, owner?.transform);
    const sigma = Math.max(...[0, 1, 2].map((c) => ((med.sigmaA[c] as number) + (med.sigmaS[c] as number)) * (med.scale ?? 1)));
    const toIndex = (o: V3, d: V3): Ray => ({
      a: [0, 1, 2].map((r) => (W[r * 4] as number) * o[0] + (W[r * 4 + 1] as number) * o[1] + (W[r * 4 + 2] as number) * o[2] + (W[r * 4 + 3] as number)) as V3,
      b: [0, 1, 2].map((r) => (W[r * 4] as number) * d[0] + (W[r * 4 + 1] as number) * d[1] + (W[r * 4 + 2] as number) * d[2]) as V3,
    });

    // ---- rays
    const cam = ptCameraBasis(scene.camera as PtLookAtCamera, scene.film.width, scene.film.height);
    const norm = (v: V3): V3 => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
    const sets: Record<string, Ray[]> = { camera: [], sun: [] };
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const u = ((x + 0.5) / G) * 2 - 1, v = 1 - ((y + 0.5) / G) * 2;
      sets.camera!.push(toIndex(cam.origin as V3, norm([0, 1, 2].map((c) => (cam.forward[c] as number) + u * (cam.right[c] as number) + v * (cam.up[c] as number)) as V3)));
    }
    const light = (scene.lights ?? []).find((l) => l.type === 'directional') as { direction: readonly number[] } | undefined;
    if (light) {
      // towards the light = -direction; a lattice on the plane through the box centre, wide enough for the box's diagonal, started behind the box
      const w = norm([-(light.direction[0] as number), -(light.direction[1] as number), -(light.direction[2] as number)]);
      const helper: V3 = Math.abs(w[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const e1 = norm([w[1] * helper[2] - w[2] * helper[1], w[2] * helper[0] - w[0] * helper[2], w[0] * helper[1] - w[1] * helper[0]]);
      const e2: V3 = [w[1] * e1[2] - w[2] * e1[1], w[2] * e1[0] - w[0] * e1[2], w[0] * e1[1] - w[1] * e1[0]];
      const [p0, p1] = med.bounds;
      const centre = [0, 1, 2].map((c) => ((p0[c] as number) + (p1[c] as number)) / 2);
      const half = Math.hypot(...[0, 1, 2].map((c) => ((p1[c] as number) - (p0[c] as number)) / 2));
      const T = owner?.transform;
      const world = (p: number[]): V3 => (T ? [0, 1, 2].map((r) => (T[r] as number) * p[0]! + (T[4 + r] as number) * p[1]! + (T[8 + r] as number) * p[2]! + (T[12 + r] as number)) as V3 : (p as V3));
      for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
        const u = (((x + 0.5) / G) * 2 - 1) * half, v = (((y + 0.5) / G) * 2 - 1) * half;
        const o = world([0, 1, 2].map((c) => (centre[c] as number) + u * e1[c]! + v * e2[c]! - 2 * half * w[c]!));
        sets.sun!.push(toIndex(o, w));
      }
    }

    // ---- majorants and storage
    const dims = brickDims(res);
    const bricks = brickMajorants(res, dense).values;
    const densityMax = dense.reduce((m, v) => Math.max(m, v), 0);
    const image = nanovdbImageFromDense(dense, res);
    const range = vdbBrickMajorant(image, { align: 'pathtracer', resolution: res, outside: 'zero' });
    const sameBricks = range.data.length === bricks.length && range.data.every((v, i) => v === bricks[i]);
    const atlas = buildBrickAtlas(res, dense);
    const density = denseSampler(dense, res);
    const counters = Object.fromEntries(NANOVDB_CACHES.map((c) => [c, new NanovdbReadCounter(image, c)])) as Record<NanovdbCache, NanovdbReadCounter>;
    const leans = LeanReadCounter ? (Object.fromEntries(NANOVDB_CACHES.map((c) => [c, new LeanReadCounter(image, { cache: c, outside: 'zero' })])) as Record<NanovdbCache, LeanCounter>) : null;
    const brickAt = (p: number[]): number => {
      const c = p.map((v) => (Math.floor(v) + 1) >> 3);
      return c.some((v, a) => v < 0 || v >= (dims[a] as number)) ? 0 : (bricks[c[0]! + dims[0] * (c[1]! + dims[1] * c[2]!)] as number);
    };

    const sceneOut: Record<string, unknown> = { scene: name, resolution: res, sigmaT: sigma, densityMax, bricks: dims, occupiedBricks: atlas.occupied, bricksEqualVdb: sameBricks, sets: {} };
    md.push(`## ${name} (${res.join(' x ')}, sigma_t ${sigma} per unit density, ${atlas.occupied} of ${dims[0] * dims[1] * dims[2]} bricks occupied)`, '');
    for (const [setName, rays] of Object.entries(sets)) {
      if (rays.length === 0) continue;
      const modes: Record<string, ModeResult> = {};
      const storage = { transmittance: storageCount(), flight: storageCount() };
      let hit = 0, zeroLength = 0, chord = 0, depth = 0;
      const init = (): ModeResult => ({ transmittance: zero(), flight: zero(), expectedLookups: 0, nullShare: 0 });
      modes.global = init();
      modes.brick = init();
      if (majorantWalk) modes.nodeMax = { ...init(), walkQueries: 0 };
      rays.forEach((ray, index) => {
        const all = ddaSegments(dims, ray.a, ray.b, 1e30);
        const brickSegs: Seg[] = [];
        for (const s of all) {
          if (!(s.t1 > s.t0)) { zeroLength++; continue; }
          brickSegs.push({ t0: s.t0, t1: s.t1, max: bricks[s.cell[0] + dims[0] * (s.cell[1] + dims[1] * s.cell[2])] as number });
        }
        if (brickSegs.length === 0) return;
        hit++;
        const t0 = brickSegs[0]!.t0, t1 = brickSegs[brickSegs.length - 1]!.t1;
        chord += t1 - t0;
        const at = (t: number): V3 => [ray.a[0] + ray.b[0] * t, ray.a[1] + ray.b[1] * t, ray.a[2] + ray.b[2] * t];
        const dens = (t: number): number => { const p = at(t); return density(p[0], p[1], p[2]); };
        // integral of the density over the chord (stratified midpoints): the expected REAL collisions of the transmittance walk / sigma
        const N = 1024;
        let integral = 0;
        for (let s = 0; s < N; s++) integral += dens(t0 + ((s + 0.5) / N) * (t1 - t0));
        integral *= (t1 - t0) / N;
        depth += integral * sigma;
        const segsOf: Record<string, Seg[]> = { global: [{ t0, t1, max: densityMax }], brick: brickSegs };
        if (majorantWalk) {
          const walk = majorantWalk(image, null, ray.a, ray.b, { mode: 'nodeMax', outside: 'zero', tMin: 0, tMax: 1e30 });
          segsOf.nodeMax = walk.map((s) => ({ t0: s.t0, t1: s.t1, max: s.max }));
          modes.nodeMax!.walkQueries! += walk.reduce((n, s) => n + s.lookups, 0);
        }
        for (const [mode, segs] of Object.entries(segsOf)) {
          const m = modes[mode]!;
          m.expectedLookups += segs.reduce((n, s) => n + s.max * (s.t1 - s.t0), 0) * sigma;
          for (let r = 0; r < REPEATS; r++) {
            const rand = rng(0x9e3779b9 ^ (index * 7919 + r * 104729 + mode.length * 31));
            // storage counts ride on the brick walk's lookups (the collisions the shipped kernels look up): one accessor per segment (`carried`) next to a new one per lookup
            const counted = (bucket: StorageCount): ((t: number) => number) => {
              const carried = Object.fromEntries(NANOVDB_CACHES.map((c) => [c, counters[c].accessor()])) as Record<NanovdbCache, NanovdbAccessor>;
              const twins = leans ? (Object.fromEntries(NANOVDB_CACHES.map((c) => { leans[c].reset(); const a = leans[c].accessor('checked'); if (leans[c].counts.table + leans[c].counts.image !== ACCESSOR_READS) bucket.twinMismatch++; return [c, a]; })) as Record<NanovdbCache, unknown>) : null;
              bucket.segments++;
              return (t: number): number => {
                const p = at(t);
                const d = density(p[0], p[1], p[2]);
                bucket.lookups++;
                bucket.dense += 8;
                bucket.atlas += brickAt(p) > 0 ? 9 : 1;
                for (const c of NANOVDB_CACHES) {
                  const counter = counters[c];
                  counter.reset();
                  const cold = counter.sample(counter.accessor(), p[0], p[1], p[2]);
                  bucket.cold[c] += counter.reads + ACCESSOR_READS;
                  counter.reset();
                  const warm = counter.sample(carried[c], p[0], p[1], p[2]);
                  bucket.carried[c] += counter.reads;
                  bucket.carriedDistinct[c] += counter.distinct;
                  if (Math.abs(cold - d) > 1e-5 * Math.max(1, d) || !Object.is(cold, warm)) bucket.valueMismatch++;
                  if (leans && twins) {
                    leans[c].reset();
                    const theirs = leans[c].sample(twins[c], p);
                    if (leans[c].counts.table + leans[c].counts.image !== counter.reads || leans[c].counts.distinct !== counter.distinct || Math.abs(theirs - warm) > 1e-6 * Math.max(1, Math.abs(warm))) bucket.twinMismatch++;
                  }
                }
                return d;
              };
            };
            const run = (bucket: StorageCount | null, random: () => number, stopAtReal: boolean, out: LoopCount): void => {
              if (!bucket) return track(segs, sigma, random, stopAtReal, dens, out);
              const lookupsBefore = bucket.lookups;
              track(segs, sigma, random, stopAtReal, counted(bucket), out);
              if (bucket.lookups === lookupsBefore) bucket.emptySegments++;
            };
            run(mode === 'brick' ? storage.transmittance : null, rand, false, m.transmittance);
            run(mode === 'brick' ? storage.flight : null, rng(0x85ebca6b ^ (index * 7919 + r * 104729 + mode.length * 31)), true, m.flight);
          }
        }
      });
      const perRay = (c: LoopCount): LoopCount => ({ steps: c.steps / (hit * REPEATS), lookups: c.lookups / (hit * REPEATS), nulls: c.nulls / (hit * REPEATS) });
      const outModes: Record<string, unknown> = {};
      for (const [mode, m] of Object.entries(modes)) {
        const tr = perRay(m.transmittance), fl = perRay(m.flight);
        const expected = m.expectedLookups / hit;
        outModes[mode] = { transmittance: tr, flight: fl, expectedLookups: expected, expectedReal: depth / hit, nullShare: expected > 0 ? 1 - depth / hit / expected : 0, ...(m.walkQueries !== undefined ? { walkQueriesPerRay: m.walkQueries / hit } : {}) };
      }
      const loopOut = (b: StorageCount) => ({
        segments: b.segments, emptySegments: b.emptySegments, lookups: b.lookups, lookupsPerSegment: b.lookups / b.segments, densePerLookup: b.dense / b.lookups, atlasPerLookup: b.atlas / b.lookups,
        nanovdb: Object.fromEntries(NANOVDB_CACHES.map((c) => [c, { newAccessorPerLookup: b.cold[c] / b.lookups, oneAccessorPerSegment: b.carried[c] / b.lookups, oneAccessorPerSegmentDistinct: b.carriedDistinct[c] / b.lookups, oneAccessorPerSegmentInclAccessor: (b.carried[c] + ACCESSOR_READS * (b.segments - b.emptySegments)) / b.lookups }])) as Record<NanovdbCache, { newAccessorPerLookup: number; oneAccessorPerSegment: number; oneAccessorPerSegmentDistinct: number; oneAccessorPerSegmentInclAccessor: number }>,
        valueMismatch: b.valueMismatch, twinMismatch: b.twinMismatch,
      });
      const st = { accessorWords: ACCESSOR_READS, vdbTwin: !!leans, transmittance: loopOut(storage.transmittance), flight: loopOut(storage.flight) };
      (sceneOut.sets as Record<string, unknown>)[setName] = { rays: rays.length, raysThroughGrid: hit, meanChord: chord / hit, meanOpticalDepth: depth / hit, zeroLengthDdaSegmentsPerRay: zeroLength / hit, modes: outModes, storage: st };

      const f = (v: number): string => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
      md.push(`### ${setName} rays (${hit} of ${rays.length} through the grid; mean optical depth ${f(depth / hit)})`, '', '| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|');
      for (const [mode, o] of Object.entries(outModes) as [string, { transmittance: LoopCount; flight: LoopCount; expectedLookups: number; nullShare: number; walkQueriesPerRay?: number }][]) {
        md.push(`| ${mode}${o.walkQueriesPerRay !== undefined ? ` (+ ${f(o.walkQueriesPerRay)} tree queries per ray for the walk)` : ''} | ${f(o.transmittance.steps)} | ${f(o.transmittance.lookups)} | ${f(o.transmittance.nulls)} | ${f(o.expectedLookups)} | ${(o.nullShare * 100).toFixed(1)}% | ${f(o.flight.steps)} | ${f(o.flight.lookups)} | ${f(o.flight.nulls)} |`);
      }
      const brickTr = (outModes.brick as { transmittance: LoopCount }).transmittance;
      const tr = st.transmittance, fl = st.flight;
      const row = (label: string, pick: (n: { newAccessorPerLookup: number; oneAccessorPerSegment: number; oneAccessorPerSegmentDistinct: number; oneAccessorPerSegmentInclAccessor: number }) => string, cache: NanovdbCache): string => `| ${label} | ${pick(tr.nanovdb[cache])} | ${pick(fl.nanovdb[cache])} |`;
      md.push('', `Reads per density lookup at the brick walk's collisions (transmittance walk: ${tr.lookups} lookups on ${tr.segments} segments, ${f(tr.lookupsPerSegment)} per segment; free flight: ${fl.lookups} lookups on ${fl.segments} segments, ${f(fl.lookupsPerSegment)} per segment, ${fl.emptySegments} segments without a lookup):`, '',
        '| storage | transmittance walk | free flight |', '|---|---:|---:|',
        `| dense texture, texels | ${f(tr.densePerLookup)} | ${f(fl.densePerLookup)} |`,
        `| atlas, texels | ${f(tr.atlasPerLookup)} | ${f(fl.atlasPerLookup)} |`,
        row("NanoVDB, new accessor per lookup, cache `'leaf'` (**first build**), words", (n) => `**${f(n.newAccessorPerLookup)}**`, 'leaf'),
        row("NanoVDB, new accessor per lookup, `'lower'`", (n) => f(n.newAccessorPerLookup), 'lower'),
        row("NanoVDB, new accessor per lookup, `'lowerLeaf'`", (n) => f(n.newAccessorPerLookup), 'lowerLeaf'),
        row("NanoVDB, one accessor per segment, `'leaf'`: words (distinct) / incl. the accessor", (n) => `${f(n.oneAccessorPerSegment)} (${f(n.oneAccessorPerSegmentDistinct)}) / ${f(n.oneAccessorPerSegmentInclAccessor)}`, 'leaf'),
        row("NanoVDB, one accessor per segment, `'lower'` (**now**)", (n) => `**${f(n.oneAccessorPerSegment)}** (${f(n.oneAccessorPerSegmentDistinct)}) / **${f(n.oneAccessorPerSegmentInclAccessor)}**`, 'lower'),
        row("NanoVDB, one accessor per segment, `'lowerLeaf'` (not the default: VDB-P1.14)", (n) => `${f(n.oneAccessorPerSegment)} (${f(n.oneAccessorPerSegmentDistinct)}) / ${f(n.oneAccessorPerSegmentInclAccessor)}`, 'lowerLeaf'),
        '', `Walk reads per ray: dense / atlas ${f(brickTr.steps)} majorant texels; NanoVDB ${NANOVDB_MAJORANT_INIT_READS} + ${f(brickTr.steps)} words. The dense DDA also emits ${f(zeroLength / hit)} zero-length segments per ray (the pool's walk skips them; V345).${tr.valueMismatch + fl.valueMismatch ? ` **${tr.valueMismatch + fl.valueMismatch} lookups where a NanoVDB twin and the dense lookup disagree.**` : ''}${leans ? (tr.twinMismatch + fl.twinMismatch ? ` **${tr.twinMismatch + fl.twinMismatch} lookups where our read counter and @pmndrs/vdb's LeanReadCounter disagree.**` : ` Our read counter and \`@pmndrs/vdb\`'s own (\`LeanReadCounter\`) agree on every lookup (words, distinct words, value) and on the accessor's ${ACCESSOR_READS} words.`) : ' (`@pmndrs/vdb`\'s `LeanReadCounter` was not found: no cross-check.)'}`, '');
    }
    const a32 = brickAtlasMemory(atlas, 4), a16 = brickAtlasMemory(atlas, 2);
    const memory = { denseR32: dense.byteLength, denseR16: dense.byteLength / 2, brickMajorantTexture: bricks.byteLength, atlasR32: a32.atlasBytes + a32.indirectionBytes, atlasR16: a16.atlasBytes + a16.indirectionBytes, nanovdbImage: image.byteLength, nanovdbBrickRange: range.data.byteLength + 32 };
    sceneOut.memory = memory;
    const mb = (b: number): string => `${(b / 1048576).toFixed(2)} MB`;
    md.push(`Memory: dense r32float ${mb(memory.denseR32)} (r16float ${mb(memory.denseR16)}) + brick majorants ${mb(memory.brickMajorantTexture)}; atlas + indirection r32float ${mb(memory.atlasR32)} (${(memory.atlasR32 / memory.denseR32).toFixed(2)}x dense), r16float ${mb(memory.atlasR16)}; NanoVDB image (f32 values) ${mb(memory.nanovdbImage)} (${(memory.nanovdbImage / memory.denseR32).toFixed(2)}x dense) + brick range ${mb(memory.nanovdbBrickRange)}. The pool's bricks equal ours value for value: ${sameBricks ? 'yes' : '**NO**'}.`, '');
    report.push(sceneOut);
    console.error(`${name} done`);
  }
  if (!majorantWalk) md.push('`nodeMax` rows are missing: the installed `@pmndrs/vdb` has no `dist/tools/internal.js` (`majorantWalk`).', '');
  const kernels = kernelText();
  md.push(...kernels.md);
  const out = resolve(REPO, values.out);
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, 'kernels.json'), `${JSON.stringify(kernels.rows, null, 2)}\n`);
  writeFileSync(join(out, 'counters.json'), `${JSON.stringify(report, null, 2)}\n`);
  writeFileSync(join(out, 'COUNTERS.md'), `${md.join('\n')}\n`);
  console.log(md.join('\n'));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) await main();
