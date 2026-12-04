/**
 * VDB-P1.8: a dense density file -> a NanoVDB `.nvdb` asset holding the SAME voxels (Node only). The `.nvdb` of `vdb-smoke` keeps the scene's pbrt / Mitsuba references valid:
 * they were rendered from `vdb-smoke.f32`, and the file written here reads back bit-equal to it at every voxel centre (checked below on the bytes just written, and in
 * `vdb-nanovdb-bake.test.ts`), in the same index space (voxel (i, j, k) of the array is index (i, j, k); background 0), so the scene's world-to-index matrix does not change.
 *
 *   node bench/scenes/volumes/vdb-nanovdb-bake.ts [<name> ...]      default: vdb-smoke   (reads bench/assets/generated/volumes/<name>.{f32,json}, writes <name>.nvdb and <name>.nvdb.json)
 *
 * Any `.f32` + `.json` (`resolution`) pair of that directory works (`cloud256`, `vdb-wdas-cloud`, `vdb-bunny-cloud`). Run `vdb-grid.ts` / `cloud-grid.ts` first.
 * The output is a derivative of its `.f32` (the OpenVDB samples are CC BY-SA 4.0, THIRD_PARTY): generated, git-ignored, never committed.
 * Codec ZIP: zlib, read by `NvdbFile` (the browser page) and by native NanoVDB tools built with zlib. The image itself is a FloatGrid, fog volume, voxel size 1.
 */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { NvdbFile, vdbReadValueF32Cpu, writeNvdb } from '@pmndrs/vdb/tools';
import { GENERATED_DIR } from './vdb-grid.ts';
import { nanovdbImageFromDense } from './vdb-nanovdb.ts';

export interface NvdbBake {
  name: string;
  resolution: [number, number, number];
  voxels: number;
  /** Voxel centres whose value in the written file is not the `.f32` value bit for bit (`Object.is`): always 0, or `bakeNvdbBytes` throws. */
  differing: number;
  /** Bytes of the `.nvdb` file (ZIP), of the NanoVDB image inside it, and of the dense `.f32`. */
  fileBytes: number;
  imageBytes: number;
  denseBytes: number;
  sha256: string;
  /** sha256 of the `.f32` the file was made from. */
  sourceSha256: string;
}

/** Voxel centres of `image` that do not read back `density` (x fastest) bit for bit. `-0` and NaN count as different from `0` (`Object.is`). */
export function nvdbVoxelDifferences(image: Uint32Array, density: Float32Array, [nx, ny, nz]: readonly [number, number, number]): number {
  let differing = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (!Object.is(vdbReadValueF32Cpu(image, [i, j, k]), density[i + nx * (j + ny * k)])) differing++;
  return differing;
}

/** The `.nvdb` bytes of a dense grid, checked against the grid at every voxel centre FROM THE BYTES (the file is parsed again). */
export function bakeNvdbBytes(density: Float32Array, resolution: readonly [number, number, number]): { bytes: ArrayBuffer; imageBytes: number; differing: number } {
  const [nx, ny, nz] = resolution;
  if (density.length !== nx * ny * nz) throw new RangeError(`bakeNvdbBytes: ${density.length} values for ${nx} x ${ny} x ${nz}`);
  const bytes = writeNvdb([nanovdbImageFromDense(density, resolution)], { codec: 'zip' });
  const back = NvdbFile.fromArrayBuffer(bytes).gridImage(0);
  const differing = nvdbVoxelDifferences(back, density, resolution);
  if (differing !== 0) throw new Error(`bakeNvdbBytes: ${differing} of ${density.length} voxel centres differ from the dense grid`);
  return { bytes, imageBytes: back.byteLength, differing };
}

export function readDense(name: string): { density: Float32Array; resolution: [number, number, number]; raw: Buffer } {
  const meta = JSON.parse(readFileSync(join(GENERATED_DIR, `${name}.json`), 'utf8')) as { resolution: [number, number, number] };
  const raw = readFileSync(join(GENERATED_DIR, `${name}.f32`));
  return { density: new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)), resolution: meta.resolution, raw };
}

export function bakeNvdb(name: string): NvdbBake {
  const { density, resolution, raw } = readDense(name);
  const { bytes, imageBytes, differing } = bakeNvdbBytes(density, resolution);
  const out = Buffer.from(bytes);
  writeFileSync(join(GENERATED_DIR, `${name}.nvdb`), out);
  const bake: NvdbBake = { name, resolution, voxels: density.length, differing, fileBytes: out.byteLength, imageBytes, denseBytes: density.byteLength, sha256: createHash('sha256').update(out).digest('hex'), sourceSha256: createHash('sha256').update(raw).digest('hex') };
  writeFileSync(join(GENERATED_DIR, `${name}.nvdb.json`), `${JSON.stringify(bake, null, 2)}\n`);
  return bake;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  for (const name of process.argv.length > 2 ? process.argv.slice(2) : ['vdb-smoke']) console.log(JSON.stringify(bakeNvdb(name)));
}
