/**
 * P1.4e: chunked scene copy data on the bench scenes. Forced small chunks (Cornell: 512 B, 128 B; Sponza: 64 KiB, 8 MiB) on the Cornell box and (when the model is downloaded) Sponza:
 * every data word reads back through its chunk, the generated `rtSceneWord` (parsed back out of the WGSL text) picks the same chunk and word as the twin,
 * the table is not touched, and the stage budget refuses chunk counts the device cannot bind. The GPU check is `--page scene-copy chunk=14`, the render check
 * is `pt_scene_chunk=14` (docs/internal/design in TASKS P1.4e).
 */
import { existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { chooseSceneCopyPacking, chunkSceneData, parseScenePacking, readChunkedDataWord, rtSceneWgsl, type SceneCopy } from '@pmndrs/raytracer';
import { loadFileGeometry } from './file-geometry.ts';
import { cornell } from './tier0/index.ts';
import { sponzaWhite } from './tier2/sponza-white.ts';
import { buildSceneCopyFromDesc } from './to-scene-copy.ts';

const SPONZA = existsSync(new URL('../assets/downloads/sponza', import.meta.url));

const device = (stage = 16) => ({ limits: { maxStorageBufferBindingSize: 128 * 2 ** 20, maxBufferSize: 256 * 2 ** 20, maxStorageBuffersPerShaderStage: stage } });

/** The generated WGSL `rtSceneWord`, evaluated: chunk = the case of `i >> shift` (the last one is the default), word = `i & mask`. */
function generatedWord(packing: Parameters<typeof rtSceneWgsl>[0]['packing'], pieces: readonly Uint32Array[]): (i: number) => number {
  const text = rtSceneWgsl({ group: 0, firstBinding: 0, packing });
  const { chunks } = parseScenePacking(packing!);
  if (chunks === 1) return (i) => (pieces[0] as Uint32Array)[i] as number;
  const mask = Number(/let o = i & (0x[0-9a-f]+)u;/.exec(text)![1]);
  const shift = Number(/switch \(i >> (\d+)u\)/.exec(text)![1]);
  const cases = new Map([...text.matchAll(/case (\d+)u: \{\s*return rtSceneData(\d+)\[o\];/g)].map((m) => [Number(m[1]), Number(m[2])] as const));
  const last = Number(/default: \{\s*return rtSceneData(\d+)\[o\];/.exec(text)![1]);
  return (i) => (pieces[cases.get(i >>> shift) ?? last] as Uint32Array)[i & mask] as number;
}

function check(name: string, copy: SceneCopy, log2: number): void {
  const chunks = Math.max(1, Math.ceil(copy.data.length / 2 ** log2));
  const pieces = chunkSceneData(copy.data, chunks, log2);
  expect(pieces.reduce((n, p) => n + p.length, 0), name).toBe(copy.data.length);
  // The rewrite is the same text for both table placements as far as the data pick goes.
  for (const base of ['split', 'packed'] as const) {
    const packing = `${base}:${chunks}x${log2}` as const;
    const word = generatedWord(packing, pieces);
    for (let i = 0; i < copy.data.length; i++) {
      const w = word(i);
      if (w !== copy.data[i] || readChunkedDataWord(pieces, log2, i) !== w) throw new Error(`${name} ${packing}: data word ${i}`);
    }
  }
}

describe('chunked scene copy on bench scenes', () => {
  it('cornell: tiny chunks (512 B and 128 B) cover every data word', () => {
    const { copy } = buildSceneCopyFromDesc(cornell);
    expect(copy.data.length).toBeGreaterThan(2 ** 8); // the Cornell box is small: 324 words, so chunks of 2^7 and 2^5 words
    check('cornell', copy, 7);
    check('cornell', copy, 5);
    const packing = chooseSceneCopyPacking(device(), copy, { chunkWordsLog2: 7, base: 'split' });
    expect(parseScenePacking(packing)).toEqual({ base: 'split', chunks: Math.ceil(copy.data.length / 128), chunkWordsLog2: 7 });
  });

  it.skipIf(!SPONZA)('sponza-white: the same, and the stage budget refuses a chunk size the device cannot bind', () => {
    const { copy } = buildSceneCopyFromDesc(sponzaWhite, { resolveFile: (g) => loadFileGeometry(g).mesh });
    expect(copy.data.length * 4).toBeGreaterThan(10 * 2 ** 20); // ~12 MiB of data
    check('sponza-white', copy, 14);
    check('sponza-white', copy, 21);
    // 2^21 words = 8 MiB chunks: 2 chunks and the table, fine. 64 KiB chunks would be hundreds of bindings: refused, naming the numbers.
    expect(chooseSceneCopyPacking(device(), copy, { chunkWordsLog2: 21 })).toBe(`packed:${Math.ceil(copy.data.length / 2 ** 21)}x21`);
    expect(() => chooseSceneCopyPacking(device(), copy, { chunkWordsLog2: 14, otherStorageBuffers: 6 })).toThrow(/scene copy storage buffers \+ 6 other = \d+, over the 16 storage buffers/);
  });
});
