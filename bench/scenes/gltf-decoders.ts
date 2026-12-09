/**
 * Decoders for compressed glTF files, initialised once for the bench (Node only; S8 / P1.4c3, docs: the glTF Traps in CLAUDE.md).
 *
 * `@pmndrs/raytracer` takes decoder modules as options and depends on none of them; this module builds them from the bench's dev dependencies
 * and `gltf-loader.ts` (`readGltfFile`) hands them to `gltfDecompress`, so every Node reader of a scene file (`loadGltfScene`, `loadGltfTriangles`,
 * the image decoder, `export-scenes.ts`, hence the web export) reads Draco / meshopt / KTX2 models like plain ones:
 *
 *   - `draco3d` (Apache-2.0): `KHR_draco_mesh_compression`.
 *   - `meshoptimizer` (MIT): `EXT_meshopt_compression` / `KHR_meshopt_compression`.
 *   - `@cwasm/webp` (MIT, libwebp BSD-3-Clause compiled to WebAssembly, synchronous): `EXT_texture_webp`.
 *   - the Basis Universal transcoder shipped in `three/examples/jsm/libs/basis/` (Apache-2.0, BinomialLLC): `KHR_texture_basisu` (KTX2).
 *
 * Initialisation is a top-level await (~100 ms, once per process) because every reader here is synchronous; importing this module is enough.
 */
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname } from 'node:path';
import { createBasisKtx2Decoder } from '@pmndrs/raytracer';
import type { BasisTranscoderModule, GltfDecoders } from '@pmndrs/raytracer';
import { setExtraImageDecoders } from './image-decode.ts';

const require = createRequire(import.meta.url);

async function loadDraco() {
  const draco3d = require('draco3d') as { createDecoderModule(): Promise<unknown> };
  return (await draco3d.createDecoderModule()) as NonNullable<GltfDecoders['draco']>;
}

async function loadMeshopt() {
  const { MeshoptDecoder } = (await import('meshoptimizer')) as unknown as { MeshoptDecoder: NonNullable<GltfDecoders['meshopt']> };
  await MeshoptDecoder.ready;
  return MeshoptDecoder;
}

/** The transcoder file is a plain script (`var BASIS = ...`) that exports nothing under ESM, so it is evaluated with `require` / `__dirname` handed in. */
async function loadBasis(): Promise<BasisTranscoderModule> {
  const file = require.resolve('three/examples/jsm/libs/basis/basis_transcoder.js');
  const factory = new Function('require', '__dirname', `${readFileSync(file, 'utf8')}\nreturn BASIS;`)(require, dirname(file)) as (options: { wasmBinary: Uint8Array }) => Promise<BasisTranscoderModule>;
  return factory({ wasmBinary: readFileSync(file.replace(/\.js$/, '.wasm')) });
}

function loadWebp(): (bytes: Uint8Array) => { width: number; height: number; data: Uint8Array } {
  const { decode } = require('@cwasm/webp') as { decode(source: Uint8Array): { width: number; height: number; data: Uint8ClampedArray } };
  return (bytes) => {
    const image = decode(bytes);
    return { width: image.width, height: image.height, data: new Uint8Array(image.data.buffer, image.data.byteOffset, image.data.byteLength) };
  };
}

const [draco, meshopt, basis] = await Promise.all([loadDraco(), loadMeshopt(), loadBasis()]);
const ktx2 = createBasisKtx2Decoder(basis);

const webp = loadWebp();

/** The bench's decoders (Draco, meshopt, KTX2, WebP). */
export const benchGltfDecoders: GltfDecoders = { draco, meshopt, ktx2, webp };

setExtraImageDecoders({ ktx2, webp });
