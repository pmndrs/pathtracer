#!/usr/bin/env node
/**
 * Mirrors Khronos glTF-Sample-Assets models at the examples' pinned commit into `.cache/assets-mirror/Models/<Model>/...` (git-ignored), for
 * `scripts/examples-smoke.mjs --assets .cache/assets-mirror/Models`. Lists each model folder through GitHub's contents API (no clone) and
 * downloads the files from raw.githubusercontent.com; files already there with the right size are skipped.
 *
 *   node scripts/mirror-assets.mjs Sponza/glTF [DamagedHelmet/glTF-Binary ...]
 */
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const COMMIT = '8f492390ddc7a2ae221a1369ef560589cf8c70fb';
const REPO = 'KhronosGroup/glTF-Sample-Assets';
const out = join(fileURLToPath(new URL('..', import.meta.url)), '.cache', 'assets-mirror', 'Models');
const folders = process.argv.slice(2);
if (!folders.length) {
  console.error('usage: node scripts/mirror-assets.mjs <Model>/<folder> ...   (e.g. Sponza/glTF)');
  process.exit(1);
}

async function list(path) {
  const res = await fetch(`https://api.github.com/repos/${REPO}/contents/Models/${path}?ref=${COMMIT}`, { headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'pathtracer-mirror-assets' } });
  if (!res.ok) throw new Error(`list ${path}: HTTP ${res.status}`);
  const entries = await res.json();
  const files = [];
  for (const e of entries) {
    if (e.type === 'file') files.push({ path: `${path}/${e.name}`, size: e.size });
    else if (e.type === 'dir') files.push(...(await list(`${path}/${e.name}`)));
  }
  return files;
}

for (const folder of folders) {
  const files = await list(folder.replace(/^\/+|\/+$/g, ''));
  let fetched = 0;
  for (const f of files) {
    const dest = join(out, f.path);
    if (existsSync(dest) && statSync(dest).size === f.size) continue;
    for (let attempt = 1; ; attempt++) {
      try {
        const res = await fetch(`https://raw.githubusercontent.com/${REPO}/${COMMIT}/Models/${f.path}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const bytes = Buffer.from(await res.arrayBuffer());
        if (bytes.length !== f.size) throw new Error(`size ${bytes.length}, expected ${f.size}`);
        mkdirSync(dirname(dest), { recursive: true });
        writeFileSync(dest, bytes);
        fetched++;
        break;
      } catch (e) {
        if (attempt >= 5) throw new Error(`${f.path}: ${e.message}`);
      }
    }
  }
  console.log(`${folder}: ${files.length} files, ${fetched} fetched -> ${join(out, folder)}`);
}
