#!/usr/bin/env node
/**
 * Mirrors Khronos glTF-Sample-Assets models at the examples' pinned commit into `.cache/assets-mirror/Models/<Model>/...` (git-ignored), for
 * `scripts/examples-smoke.mjs --assets .cache/assets-mirror/Models`. Lists each model folder through GitHub's contents API (no clone) and
 * downloads the files from raw.githubusercontent.com; files already there with the right size are skipped.
 *
 *   node scripts/mirror-assets.mjs Sponza/glTF [DamagedHelmet/glTF-Binary ...]
 *
 * `sponza:<model>` mirrors a model of `@pmndrs/sponza` (Intel's Sponza; `ultra-light`, `curtains`, `ivy`, `tree`, ...) from jsDelivr at the version
 * `examples/shared/sponza.ts` pins, into `Models/@pmndrs/sponza@<version>/...`: the file list and sizes come from the package's `manifest.json`.
 * The examples read that copy too when they get `?assets=` (the smoke script's `--assets`).
 *
 *   node scripts/mirror-assets.mjs sponza:ultra-light sponza:curtains Sponza/glTF      # everything the god rays example can load
 */
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const COMMIT = '8f492390ddc7a2ae221a1369ef560589cf8c70fb';
const REPO = 'KhronosGroup/glTF-Sample-Assets';
const out = join(fileURLToPath(new URL('..', import.meta.url)), '.cache', 'assets-mirror', 'Models');
const folders = process.argv.slice(2);
if (!folders.length) {
  console.error('usage: node scripts/mirror-assets.mjs <Model>/<folder> | sponza:<model> ...   (e.g. Sponza/glTF sponza:ultra-light sponza:curtains)');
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

/** `@pmndrs/sponza` at the examples' pinned version: its manifest lists every file of a model with its size. */
let sponza = null;
async function sponzaFiles(model) {
  if (!sponza) {
    const source = readFileSync(join(fileURLToPath(new URL('..', import.meta.url)), 'examples', 'shared', 'sponza.ts'), 'utf8');
    const version = /SPONZA_VERSION = '([^']+)'/.exec(source)?.[1];
    if (!version) throw new Error('examples/shared/sponza.ts: no SPONZA_VERSION');
    const base = `https://cdn.jsdelivr.net/npm/@pmndrs/sponza@${version}/`;
    const res = await fetch(`${base}manifest.json`);
    if (!res.ok) throw new Error(`@pmndrs/sponza@${version} manifest: HTTP ${res.status}`);
    sponza = { base, folder: `@pmndrs/sponza@${version}`, manifest: await res.json() };
  }
  const entry = sponza.manifest.models.find((m) => m.name === model);
  if (!entry) throw new Error(`@pmndrs/sponza has no model '${model}' (it has ${sponza.manifest.models.map((m) => m.name).join(', ')})`);
  return entry.files.map((f) => ({ path: `${sponza.folder}/${f.path}`, size: f.bytes, url: sponza.base + f.path }));
}

for (const folder of folders) {
  const files = folder.startsWith('sponza:') ? await sponzaFiles(folder.slice(7)) : await list(folder.replace(/^\/+|\/+$/g, ''));
  let fetched = 0;
  for (const f of files) {
    const dest = join(out, f.path);
    if (existsSync(dest) && statSync(dest).size === f.size) continue;
    for (let attempt = 1; ; attempt++) {
      try {
        const res = await fetch(f.url ?? `https://raw.githubusercontent.com/${REPO}/${COMMIT}/Models/${f.path}`);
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
  console.log(`${folder}: ${files.length} files, ${(files.reduce((n, f) => n + f.size, 0) / 1e6).toFixed(1)} MB, ${fetched} fetched -> ${join(out, folder.startsWith('sponza:') ? sponza.folder : folder)}`);
}
