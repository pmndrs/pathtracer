/**
 * D43 (V900): which registered scenes the S12 lobe defaults change. For every scene with an `openpbr` material (the only path the bench adapter applies the defaults on) it prints the lobes
 * `ptDefaultS12Lobes` switches on for the scene's material table, as the adapter and `ptSceneOptions` see it (mode none, ReSTIR off, layering as the adapter's default).
 *
 *   node bench/s12-defaults-scan.ts [--all]     (--all also lists the scenes that do not change)
 */
import { createMaterial } from '@pmndrs/raytracer';
import { ptDefaultS12Lobes } from '@pmndrs/pathtracer';
import { allScenes } from './scenes/index.ts';
import { materialFromDesc } from './scenes/to-scene-copy.ts';

const all = process.argv.includes('--all');
let changed = 0;
let scanned = 0;
for (const scene of allScenes) {
  const descs = Object.values(scene.materials);
  if (!descs.some((m) => m.type === 'openpbr')) continue;
  scanned++;
  let lobes: ReturnType<typeof ptDefaultS12Lobes>;
  try {
    lobes = ptDefaultS12Lobes(descs.map((d) => createMaterial(materialFromDesc(d, () => 0))));
  } catch (e) {
    console.log(`${scene.name}: skipped (${(e as Error).message})`);
    continue;
  }
  const keys = Object.keys(lobes);
  if (keys.length) changed++;
  if (keys.length || all) console.log(`${scene.name.padEnd(44)} ${keys.join(', ') || '-'}`);
}
console.log(`${changed} of ${scanned} openpbr scenes change (${allScenes.length} registered)`);
