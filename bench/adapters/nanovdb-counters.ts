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
 *  - `nanovdb`: words of the pool's storage buffer read by the lean reader (`NanovdbReadCounter`), `cold` = a new accessor per lookup (what VDB-P1.7 ships: 14 table words + the
 *    root offset + the tree descents + 8 values), `carried` = one accessor per ray kept across its lookups (not built: the V345 revisit).
 *  A word of a storage buffer and a texel of a 3D texture do not cost the same; these are counts, the cost is the timing A/B.
 * Memory: the r32float dense texture, the V3.2 atlas + indirection (`buildBrickAtlas`, r32float and r16float), the NanoVDB image + its brick range.
 */
import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { brickAtlasMemory, brickDims, brickMajorants, buildBrickAtlas, ddaSegments, gridWorldToIndex, ptCameraBasis, type PtLookAtCamera } from '@pmndrs/pathtracer';
import { vdbBrickMajorant } from '@pmndrs/vdb/tools';
import { getScene } from '../scenes/index.ts';
import { NANOVDB_ACCESSOR_IMAGE_READS, NANOVDB_ACCESSOR_TABLE_READS, NANOVDB_MAJORANT_INIT_READS, NanovdbReadCounter } from '../scenes/volumes/nanovdb-reads.ts';
import { nanovdbImageFromDense } from '../scenes/volumes/vdb-nanovdb.ts';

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

/** `@pmndrs/vdb`'s internal CPU twin of its majorant walks (the `nodeMax` mode has no public CPU function). Null when the installed package has no such file. */
async function loadMajorantWalk(): Promise<MajorantWalk | null> {
  try {
    const file = join(realpathSync(join(REPO, 'bench', 'node_modules', '@pmndrs', 'vdb')), 'dist', 'tools', 'internal.js');
    if (!existsSync(file)) return null;
    const mod = (await import(pathToFileURL(file).href)) as { majorantWalk?: MajorantWalk };
    return mod.majorantWalk ?? null;
  } catch {
    return null;
  }
}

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

async function main(): Promise<void> {
  const { values } = parseArgs({ options: { scenes: { type: 'string', default: 'vol-vdb-wdas-cloud,vol-vdb-bunny-cloud,vol-cl-cloud256' }, grid: { type: 'string', default: '24' }, repeats: { type: 'string', default: '4' }, out: { type: 'string', default: 'bench/results/nanovdb-counters' } } });
  const G = Number(values.grid), REPEATS = Number(values.repeats);
  const majorantWalk = await loadMajorantWalk();
  const report: Record<string, unknown>[] = [];
  const md: string[] = ['# NanoVDB counters (VDB-P1.10)', '', `\`node bench/adapters/nanovdb-counters.ts --grid ${G} --repeats ${REPEATS}\`. CPU, seeded, no timings. Per ray means; the loops are run as the kernels write them (see the script's header).`, ''];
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
    const counter = new NanovdbReadCounter(image);
    const brickAt = (p: number[]): number => {
      const c = p.map((v) => (Math.floor(v) + 1) >> 3);
      return c.some((v, a) => v < 0 || v >= (dims[a] as number)) ? 0 : (bricks[c[0]! + dims[0] * (c[1]! + dims[1] * c[2]!)] as number);
    };

    const sceneOut: Record<string, unknown> = { scene: name, resolution: res, sigmaT: sigma, densityMax, bricks: dims, occupiedBricks: atlas.occupied, bricksEqualVdb: sameBricks, sets: {} };
    md.push(`## ${name} (${res.join(' x ')}, sigma_t ${sigma} per unit density, ${atlas.occupied} of ${dims[0] * dims[1] * dims[2]} bricks occupied)`, '');
    for (const [setName, rays] of Object.entries(sets)) {
      if (rays.length === 0) continue;
      const modes: Record<string, ModeResult> = {};
      const storage = { lookups: 0, dense: 0, atlas: 0, nanovdbCold: 0, nanovdbCarried: 0, valueMismatch: 0 };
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
            // storage counts ride on the brick walk's transmittance lookups (the collisions the shipped kernels look up)
            const carried = counter.accessor();
            const onLookup = mode !== 'brick' ? dens : (t: number): number => {
              const p = at(t);
              const d = density(p[0], p[1], p[2]);
              storage.lookups++;
              storage.dense += 8;
              storage.atlas += brickAt(p) > 0 ? 9 : 1;
              counter.reset();
              const cold = counter.sample(counter.accessor(), p[0], p[1], p[2]);
              storage.nanovdbCold += counter.reads + NANOVDB_ACCESSOR_TABLE_READS + NANOVDB_ACCESSOR_IMAGE_READS;
              counter.reset();
              counter.sample(carried, p[0], p[1], p[2]);
              storage.nanovdbCarried += counter.reads;
              if (Math.abs(cold - d) > 1e-5 * Math.max(1, d)) storage.valueMismatch++;
              return d;
            };
            track(segs, sigma, rand, false, onLookup, m.transmittance);
            track(segs, sigma, rng(0x85ebca6b ^ (index * 7919 + r * 104729 + mode.length * 31)), true, dens, m.flight);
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
      const st = { lookups: storage.lookups, densePerLookup: storage.dense / storage.lookups, atlasPerLookup: storage.atlas / storage.lookups, nanovdbColdPerLookup: storage.nanovdbCold / storage.lookups, nanovdbCarriedPerLookup: storage.nanovdbCarried / storage.lookups, nanovdbAccessorPerRay: NANOVDB_ACCESSOR_TABLE_READS + NANOVDB_ACCESSOR_IMAGE_READS, valueMismatch: storage.valueMismatch };
      (sceneOut.sets as Record<string, unknown>)[setName] = { rays: rays.length, raysThroughGrid: hit, meanChord: chord / hit, meanOpticalDepth: depth / hit, zeroLengthDdaSegmentsPerRay: zeroLength / hit, modes: outModes, storage: st };

      const f = (v: number): string => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
      md.push(`### ${setName} rays (${hit} of ${rays.length} through the grid; mean optical depth ${f(depth / hit)})`, '', '| majorant | transmittance: steps | lookups | nulls | expected lookups | null share | free flight: steps | lookups | nulls |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|');
      for (const [mode, o] of Object.entries(outModes) as [string, { transmittance: LoopCount; flight: LoopCount; expectedLookups: number; nullShare: number; walkQueriesPerRay?: number }][]) {
        md.push(`| ${mode}${o.walkQueriesPerRay !== undefined ? ` (+ ${f(o.walkQueriesPerRay)} tree queries per ray for the walk)` : ''} | ${f(o.transmittance.steps)} | ${f(o.transmittance.lookups)} | ${f(o.transmittance.nulls)} | ${f(o.expectedLookups)} | ${(o.nullShare * 100).toFixed(1)}% | ${f(o.flight.steps)} | ${f(o.flight.lookups)} | ${f(o.flight.nulls)} |`);
      }
      const brickTr = (outModes.brick as { transmittance: LoopCount }).transmittance;
      md.push('', `Reads per density lookup at the brick walk's collisions (${storage.lookups} lookups): dense ${f(st.densePerLookup)} texels; atlas ${f(st.atlasPerLookup)} texels; NanoVDB ${f(st.nanovdbColdPerLookup)} words with a new accessor per lookup (as built), ${f(st.nanovdbCarriedPerLookup)} words with one accessor per ray (+ ${st.nanovdbAccessorPerRay} once). Walk reads per ray: dense / atlas ${f(brickTr.steps)} majorant texels; NanoVDB ${NANOVDB_MAJORANT_INIT_READS} + ${f(brickTr.steps)} words. The dense DDA also emits ${f(zeroLength / hit)} zero-length segments per ray (the pool's walk skips them; V345).${storage.valueMismatch ? ` **${storage.valueMismatch} lookups where the NanoVDB twin and the dense lookup disagree.**` : ''}`, '');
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
  const out = resolve(REPO, values.out);
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, 'counters.json'), `${JSON.stringify(report, null, 2)}\n`);
  writeFileSync(join(out, 'COUNTERS.md'), `${md.join('\n')}\n`);
  console.log(md.join('\n'));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) await main();
