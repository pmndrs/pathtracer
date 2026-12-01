/**
 * Compressed glTF against its uncompressed twin (S8 / P1.4c3): geometry as an unordered triangle set within quantisation tolerance, textures
 * texel by texel.
 *
 *   node bench/assets/fetch.ts --only gltf-decoders-<Model>   (Box, Duck, BrainStem, MeshoptCubeTest, CarConcept)
 *   node bench/gltf-decoders-check.ts [--json]
 *
 * Prints one line per pair; exits 1 when a pair has unmatched large triangles or a missing file. The thresholds the unit test applies are in
 * `bench/scenes/gltf-decoders.test.ts`.
 */
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { ASSETS_DIR } from './scenes/assets-dir.ts';
import { compareGltfGeometry, compareGltfTextures, loadGltfFile } from './scenes/gltf-decoders-compare.ts';

export interface DecoderPair { model: string; reference: string; variant: string; file: string; extensions: string; /** Position tolerance as a fraction of the bounding-box diagonal. */ tolerance: number; /** Triangles with a longest edge under this fraction of the diagonal may be missing from the other load (default 4 x tolerance). */ smallEdge?: number; /** Only material groups with equal triangle counts (the variant was simplified by its exporter). */ onlyEqualCounts?: boolean }

export const DECODER_PAIRS: DecoderPair[] = [
  { model: 'Box', reference: 'glTF/Box.gltf', variant: 'glTF-Draco/Box.gltf', file: 'Box', extensions: 'draco', tolerance: 1e-3 },
  { model: 'Duck', reference: 'glTF/Duck.gltf', variant: 'glTF-Draco/Duck.gltf', file: 'Duck', extensions: 'draco', tolerance: 1e-3 },
  { model: 'Duck', reference: 'glTF/Duck.gltf', variant: 'glTF-Quantized/Duck.gltf', file: 'Duck', extensions: 'mesh_quantization', tolerance: 1e-3 },
  { model: 'BrainStem', reference: 'glTF/BrainStem.gltf', variant: 'glTF-Meshopt-EXT/BrainStem.gltf', file: 'BrainStem', extensions: 'EXT_meshopt', tolerance: 1e-3 },
  { model: 'BrainStem', reference: 'glTF/BrainStem.gltf', variant: 'glTF-Meshopt/BrainStem.gltf', file: 'BrainStem', extensions: 'KHR_meshopt', tolerance: 1e-3 },
  { model: 'MeshoptCubeTest', reference: 'glTF/MeshoptCubeTest.gltf', variant: 'glTF-Meshopt/MeshoptCubeTest.gltf', file: 'MeshoptCubeTest', extensions: 'meshopt', tolerance: 1e-3 },
  { model: 'CarConcept', reference: 'glTF/CarConcept.gltf', variant: 'glTF-KTX-BasisU-Draco/CarConcept.gltf', file: 'CarConcept', extensions: 'draco+ktx2', tolerance: 3e-3, onlyEqualCounts: true },
];

export const decoderPairPaths = (p: DecoderPair): { reference: string; variant: string } => ({
  reference: join(ASSETS_DIR, 'downloads/gltf-decoders', p.model, p.reference),
  variant: join(ASSETS_DIR, 'downloads/gltf-decoders', p.model, p.variant),
});

async function main(): Promise<number> {
  const json = process.argv.includes('--json');
  const rows: unknown[] = [];
  let bad = 0;
  for (const pair of DECODER_PAIRS) {
    const { reference, variant } = decoderPairPaths(pair);
    if (!existsSync(reference) || !existsSync(variant)) { console.log(`${pair.model} ${pair.extensions}: missing (node bench/assets/fetch.ts --only gltf-decoders-${pair.model})`); bad++; continue; }
    const a = await loadGltfFile(reference);
    const b = await loadGltfFile(variant);
    const g = compareGltfGeometry(a, b, pair.tolerance, pair.smallEdge, pair.onlyEqualCounts);
    const t = a.textures?.length ? compareGltfTextures(a, b) : [];
    rows.push({ ...pair, geometry: g, textures: t, notes: b.notes });
    if (g.unmatchedLarge || g.attributeMismatch.length) bad++;
    if (!json) {
      console.log(`${pair.model.padEnd(16)} ${pair.extensions.padEnd(18)} tris ${g.triangles}${g.groupsSkipped ? ` (${g.groupsSkipped}/${g.groups} groups skipped)` : ''} unmatched ${g.unmatchedTriangles}/${g.extraTriangles} large-unmatched ${g.unmatchedLarge} posErr ${g.maxPositionError.toExponential(2)} nrmErr ${(g.maxNormalAngle * 57.29578).toFixed(2)}deg uvErr ${g.maxUvError.toExponential(2)}${g.attributeMismatch.length ? ` MISMATCH ${g.attributeMismatch}` : ''}`);
      for (const x of t) console.log(`    ${x.label.padEnd(8)} ${x.width}x${x.height} meanAbs ${x.meanAbs.toFixed(3)} max ${x.maxAbs} psnr ${x.psnr.toFixed(1)} dB`);
      for (const n of b.notes) console.log(`    note: ${n}`);
    }
  }
  if (json) console.log(JSON.stringify(rows, null, 1));
  return bad ? 1 : 0;
}

if (process.argv[1] && import.meta.url === new URL(`file://${process.argv[1]}`).href) {
  main().then((c) => process.exit(c), (e) => { console.error(e); process.exit(1); });
}
