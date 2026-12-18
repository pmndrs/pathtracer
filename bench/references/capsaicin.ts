/**
 * AMD Capsaicin as a native peer renderer (P0.31, issue #49, D36): Windows / D3D12 / DXR only.
 *
 *   node bench/references/capsaicin.ts prepare <scene,...>
 *   node bench/references/capsaicin.ts render  <scene,...> [--spp 4096] [--spf 16] [--renderer ref|gi1] [--force]
 *                                                          [--name <id>] [--options "k=v k=v"] [--frames N] [--first-frame N]
 *
 * Build Capsaicin first (bench/references/README.md "Capsaicin"). `prepare` turns our web glb export
 * (`node bench/adapters/export-scenes.ts <scene>`) into what Capsaicin loads: a patched glb, a constant RGBE `.hdr`
 * environment for a uniform sky, and a Capsaicin `.yaml` scene that names both (`scene_paths`, `ibl_path`), so no
 * Capsaicin source patch is needed. `render` runs SceneViewer.exe in benchmark mode on the glb camera, converts the
 * dumped EXR (the "Color" AOV, f16) to PFM and writes `bench/references/<scene>/capsaicin-<spp>spp.{pfm,json}`
 * (`--name` changes the id, e.g. `capsaicin-gi1`). The PFM is a cross-check and a timing baseline, never a D15 reference.
 *
 * Capsaicin is MIT (CLEAN-ROOM.md "port with notice"); nothing of it is copied here, we only drive the executable.
 */
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { hostname, platform, release } from 'node:os';
import { allScenes } from '../scenes/index.ts';
import type { SceneDesc } from '../scenes/schema.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
export const REPO = resolve(HERE, '..', '..');

/** `.cache/native` of this checkout, or of the main checkout when run from a git worktree (the build lives there). */
function nativeDir(): string {
  const local = join(REPO, '.cache', 'native');
  if (existsSync(join(local, 'capsaicin'))) return local;
  const r = spawnSync('git', ['rev-parse', '--path-format=absolute', '--git-common-dir'], { cwd: REPO, encoding: 'utf8' });
  const main = r.status === 0 ? join(dirname(r.stdout.trim()), '.cache', 'native') : local;
  return existsSync(join(main, 'capsaicin')) ? main : local;
}
export const NATIVE = process.env.CAPSAICIN_NATIVE ?? nativeDir();
export const CAPSAICIN = process.env.CAPSAICIN_DIR ?? join(NATIVE, 'capsaicin');
export const WORK = join(NATIVE, 'capsaicin-work');
const PYTHON = process.env.CAPSAICIN_PYTHON ?? join(NATIVE, 'cmake-venv', 'Scripts', 'python.exe');

/** gfx divides a KHR_lights_punctual intensity by 683 (lux -> W/m2); our export writes W/m2 as the intensity, so we undo it. */
export const GFX_LUMENS_TO_WATTS = 683;

/** SceneViewer renderer names (`--list-renderers` order is alphabetical in v1.3; we look the index up by name). */
const RENDERER_NAMES: Record<string, string> = { ref: 'Reference Path Tracer', gi1: 'GI-1.2' };

export function sceneViewerExe(): string {
  for (const c of ['build/bin/Release/scene_viewer.exe', 'build/bin/RelWithDebInfo/scene_viewer.exe', 'build/bin/Debug/scene_viewer.exe']) {
    const p = join(CAPSAICIN, c);
    if (existsSync(p)) return p;
  }
  throw new Error(`scene_viewer.exe not found under ${CAPSAICIN}/build/bin (build Capsaicin first)`);
}

// ---------------------------------------------------------------------------------------------------------------
// glb patching

interface Glb { json: Record<string, any>; bin: Uint8Array | null }

export function readGlb(bytes: Uint8Array): Glb {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a glb');
  let p = 12;
  let json: Record<string, any> | null = null;
  let bin: Uint8Array | null = null;
  while (p < bytes.length) {
    const len = dv.getUint32(p, true);
    const type = dv.getUint32(p + 4, true);
    const data = bytes.subarray(p + 8, p + 8 + len);
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(data));
    else if (type === 0x004e4942) bin = data;
    p += 8 + len;
  }
  if (!json) throw new Error('glb without JSON chunk');
  return { json, bin };
}

export function writeGlb(g: Glb): Uint8Array {
  const pad = (n: number) => (n + 3) & ~3;
  const jsonBytes = new TextEncoder().encode(JSON.stringify(g.json));
  const jsonLen = pad(jsonBytes.length);
  const binLen = g.bin ? pad(g.bin.length) : 0;
  const total = 12 + 8 + jsonLen + (g.bin ? 8 + binLen : 0);
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true); dv.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jsonLen); out.set(jsonBytes, 20);
  if (g.bin) {
    const o = 20 + jsonLen;
    dv.setUint32(o, binLen, true); dv.setUint32(o + 4, 0x004e4942, true);
    out.set(g.bin, o + 8);
  }
  return out;
}

/**
 * One-sided emitters (V971): Capsaicin emits from both faces of an emissive mesh, ours from the front only. Like the tgpt
 * adapter, the driver adds a black twin of every one-sided emitter `TWIN_OFFSET` metres behind it (positions moved along
 * -normal, own accessors). Default 5e-5 m: inside Cornell's 1e-4 m lamp-ceiling gap. `CAPSAICIN_TWIN=<m>` overrides it
 * (`0` = no twin) and `CAPSAICIN_TWIN_FIRST=1` puts the twin's node first in the scene; an override prepares into its own
 * work directory (`<scene>-twin<m>[-first]`). Checked on quad-light (P0.31b): with or without the twin, NEE-only,
 * BSDF-only and twin-first all read the closed form to -0.04%; the twin removes the glowing back face.
 */
export const TWIN_DEFAULT = 5e-5;
export const TWIN_OFFSET = process.env.CAPSAICIN_TWIN !== undefined ? Number(process.env.CAPSAICIN_TWIN) : TWIN_DEFAULT;
export const TWIN_FIRST = process.env.CAPSAICIN_TWIN_FIRST === '1';
export function twinSuffix(): string {
  return process.env.CAPSAICIN_TWIN !== undefined || TWIN_FIRST ? `-twin${TWIN_OFFSET}${TWIN_FIRST ? '-first' : ''}` : '';
}

function addEmitterTwins(g: Glb, scene: SceneDesc, offset: number, first: boolean): string[] {
  const oneSided = scene.meshes.filter((m) => m.emission && !m.twoSided).map((m) => m.name);
  if (oneSided.length === 0 || !g.bin) return [];
  const j = g.json;
  const chunks: Uint8Array[] = [g.bin];
  let size = g.bin.length;
  const view = (acc: number, bytesPer: number): Uint8Array => {
    const a = j.accessors[acc];
    const bv = j.bufferViews[a.bufferView];
    if (bv.byteStride && bv.byteStride !== bytesPer * (a.type === 'VEC3' ? 3 : 1)) throw new Error('capsaicin twin: strided accessor');
    const off = (bv.byteOffset ?? 0) + (a.byteOffset ?? 0);
    // Copy: g.bin may be a Node Buffer, whose slice() is a VIEW into a shared pool (its .buffer is the whole pool).
    return Uint8Array.prototype.slice.call(g.bin!, off, off + a.count * bytesPer * (a.type === 'VEC3' ? 3 : 1));
  };
  const add = (bytes: Uint8Array, accessor: Record<string, unknown>): number => {
    const padded = new Uint8Array((bytes.length + 3) & ~3); padded.set(bytes);
    j.bufferViews.push({ buffer: 0, byteOffset: size, byteLength: bytes.length });
    chunks.push(padded); size += padded.length;
    j.accessors.push({ ...accessor, bufferView: j.bufferViews.length - 1, byteOffset: 0 });
    return j.accessors.length - 1;
  };
  j.materials.push({ name: 'capsaicin-emitter-back', pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 }, doubleSided: true });
  const black = j.materials.length - 1;
  for (const name of oneSided) {
    const mi = (j.meshes as { name: string }[]).findIndex((m) => m.name === name);
    if (mi < 0) throw new Error(`capsaicin twin: no glb mesh named ${name}`);
    const prims = j.meshes[mi].primitives.map((pr: { attributes: { POSITION: number; NORMAL: number }; indices: number }) => {
      const pos = new Float32Array(view(pr.attributes.POSITION, 4).buffer);
      const nrm = new Float32Array(view(pr.attributes.NORMAL, 4).buffer);
      const out = new Float32Array(pos.length);
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < pos.length; i++) {
        out[i] = pos[i]! - nrm[i]! * offset;
        min[i % 3] = Math.min(min[i % 3]!, out[i]!); max[i % 3] = Math.max(max[i % 3]!, out[i]!);
      }
      const ia = j.accessors[pr.indices];
      const isz = ia.componentType === 5125 ? 4 : ia.componentType === 5123 ? 2 : 1;
      return {
        attributes: {
          POSITION: add(new Uint8Array(out.buffer), { componentType: 5126, count: out.length / 3, type: 'VEC3', min, max }),
          NORMAL: add(new Uint8Array(nrm.buffer), { componentType: 5126, count: nrm.length / 3, type: 'VEC3' }),
        },
        indices: add(view(pr.indices, isz), { componentType: ia.componentType, count: ia.count, type: 'SCALAR' }),
        material: black,
      };
    });
    j.meshes.push({ name: `${name}-capsaicin-back`, primitives: prims });
    const node = (j.nodes as { mesh?: number; matrix?: number[] }[]).find((n) => n.mesh === mi)!;
    j.nodes.push({ name: `${name}-capsaicin-back`, mesh: j.meshes.length - 1, ...(node.matrix ? { matrix: node.matrix } : {}) });
    const roots = j.scenes[j.scene ?? 0].nodes as number[];
    if (first) roots.unshift(j.nodes.length - 1); else roots.push(j.nodes.length - 1);
  }
  const bin = new Uint8Array(size);
  let o = 0;
  for (const c of chunks) { bin.set(c, o); o += c.length; }
  g.bin = bin;
  j.buffers[0].byteLength = size;
  return [`capsaicin: one-sided emitter(s) ${oneSided.join(', ')} get a black twin ${offset} m behind${first ? ' (node first)' : ''} (Capsaicin emits from both faces; V971).`];
}

/** Changes our web export needs before Capsaicin reads it; each returns the approximation note it implies. */
export function patchForCapsaicin(g: Glb, scene: SceneDesc): string[] {
  const oneSided = scene.meshes.filter((m) => m.emission && !m.twoSided).map((m) => m.name);
  const notes: string[] = TWIN_OFFSET > 0 ? addEmitterTwins(g, scene, TWIN_OFFSET, TWIN_FIRST)
    : oneSided.length ? [`capsaicin: one-sided emitter(s) ${oneSided.join(', ')} emit from both faces (CAPSAICIN_TWIN=0).`] : [];
  const lights = g.json.extensions?.KHR_lights_punctual?.lights as { type: string; intensity: number }[] | undefined;
  for (const l of lights ?? []) {
    if (l.type === 'directional') {
      l.intensity *= GFX_LUMENS_TO_WATTS;
      notes.push(`capsaicin: directional intensity x${GFX_LUMENS_TO_WATTS} (gfx reads glTF lux and divides by 683; our export writes W/m2 1:1).`);
    } else {
      throw new Error(`capsaicin: ${l.type} lights are not mapped yet (gfx multiplies point/spot intensity by 4 pi / 683)`);
    }
  }
  return notes;
}

// ---------------------------------------------------------------------------------------------------------------
// constant environment as Radiance RGBE (.hdr)

/** RGBE of one colour (Greg Ward's encoding); returns the bytes and the value Capsaicin will actually read back. */
export function rgbe(rgb: readonly number[]): { bytes: number[]; decoded: number[] } {
  const v = Math.max(...rgb);
  if (v < 1e-32) return { bytes: [0, 0, 0, 0], decoded: [0, 0, 0] };
  let e = Math.ceil(Math.log2(v));
  if (v / 2 ** e >= 1) e++; // frexp mantissa in [0.5, 1)
  const scale = 256 / 2 ** e;
  const m = rgb.map((c) => Math.min(255, Math.floor(c * scale)));
  // Decoders (stb_image, which gfx uses) read (m + 0.5) / 256 * 2^e? stb reads m * 2^(e-136) i.e. m / 256 * 2^e: no +0.5.
  const decoded = m.map((x) => (x / 256) * 2 ** e);
  return { bytes: [...m, e + 128], decoded };
}

/** A small constant equirect `.hdr` (uncompressed scanlines). Returns what a reader decodes. */
export function writeConstantHdr(path: string, rgb: readonly number[], width = 64, height = 32): number[] {
  const { bytes, decoded } = rgbe(rgb);
  const header = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`;
  const h = new TextEncoder().encode(header);
  const out = new Uint8Array(h.length + width * height * 4);
  out.set(h, 0);
  for (let i = 0; i < width * height; i++) out.set(bytes, h.length + i * 4);
  writeFileSync(path, out);
  return decoded;
}

// ---------------------------------------------------------------------------------------------------------------

export interface Prepared { scene: SceneDesc; dir: string; yaml: string; notes: string[]; envDecoded: number[] | null }

function webGlb(scene: string): string {
  const own = join(REPO, 'bench', 'assets', 'generated', 'web', `${scene}.glb`);
  if (existsSync(own)) return own;
  throw new Error(`${own} missing: run node bench/adapters/export-scenes.ts ${scene}`);
}

export function prepare(name: string): Prepared {
  const scene = allScenes.find((s) => s.name === name);
  if (!scene) throw new Error(`unknown scene ${name}`);
  const dir = join(WORK, name + twinSuffix());
  mkdirSync(dir, { recursive: true });
  const g = readGlb(readFileSync(webGlb(name)));
  const notes = patchForCapsaicin(g, scene);
  const sidecar = webGlb(name).replace(/\.glb$/, '.json');
  if (existsSync(sidecar)) notes.unshift(...((JSON.parse(readFileSync(sidecar, 'utf8')) as { approximations?: string[] }).approximations ?? []));
  writeFileSync(join(dir, `${name}.glb`), writeGlb(g));
  const env = scene.environment;
  let ibl = 'Disabled';
  let envDecoded: number[] | null = null;
  if (env && env.type === 'uniform') {
    envDecoded = writeConstantHdr(join(dir, 'env.hdr'), env.radiance);
    ibl = 'env.hdr';
    const rel = envDecoded.map((d, i) => d / env.radiance[i]! - 1);
    if (rel.some((r) => Math.abs(r) > 1e-7)) {
      notes.push(`capsaicin: uniform sky stored as RGBE ${envDecoded.join(', ')} (requested ${env.radiance.join(', ')}; rel ${rel.map((r) => r.toExponential(2)).join(', ')}).`);
    }
    notes.push('capsaicin: the environment is resampled into a cubemap sized to the render (constant here, so exact).');
  } else if (env) {
    throw new Error(`capsaicin: ${env.type} environments are not mapped yet (write the map as .hdr and point ibl_path at it)`);
  }
  writeFileSync(join(dir, 'scene.yaml'), `scene_paths:\n  - ${name}.glb\nibl_path: ${ibl}\n`);
  return { scene, dir, yaml: join(dir, 'scene.yaml'), notes, envDecoded };
}

// ---------------------------------------------------------------------------------------------------------------

function run(cmd: string, args: string[], cwd: string) {
  const t0 = process.hrtime.bigint();
  const r = spawnSync(cmd, args, { cwd, encoding: 'utf8', maxBuffer: 1 << 28 });
  return { seconds: Number(process.hrtime.bigint() - t0) / 1e9, stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status ?? -1 };
}

/**
 * SceneViewer index of a renderer. `--list-renderers` prints to an attached console, not to stdout, so it cannot be read
 * from a child process; v1.3 registers two renderers in a name-ordered map: "GI-1.2" = 0, "Reference Path Tracer" = 1.
 * The pass names in the timing CSV confirm which one ran (`render` checks them).
 */
export function rendererIndex(name: string): number {
  const idx: Record<string, number> = { 'GI-1.2': 0, 'Reference Path Tracer': 1 };
  if (!(name in idx)) throw new Error(`unknown renderer ${name}`);
  return idx[name]!;
}

function gpuNote(): Record<string, string> {
  const r = spawnSync('nvidia-smi', ['--query-gpu=name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw', '--format=csv,noheader'], { encoding: 'utf8' });
  return r.status === 0 ? { nvidiaSmi: r.stdout.trim() } : {};
}

function git(args: string[], cwd: string): string {
  const r = spawnSync('git', args, { cwd, encoding: 'utf8' });
  return r.status === 0 ? r.stdout.trim() : 'unknown';
}

/**
 * SceneViewer's profiling CSV: one row per pass ("Name,Average,Min,Max,Accumulated,Frame<N>..."), times in ms over the
 * captured frames (`--benchmark-first-frame` sets the first one; by default only the last frame is captured).
 */
export function readTimings(csvPath: string): { passes: Record<string, { avg: number; min: number; max: number }>; captured: number } {
  const lines = readFileSync(csvPath, 'utf8').split(/\r?\n/).filter((l) => l.trim().length > 0);
  const header = lines[0]!.split(',');
  const passes: Record<string, { avg: number; min: number; max: number }> = {};
  for (const l of lines.slice(1)) {
    const c = l.split(',');
    passes[c[0]!] = { avg: Number(c[1]), min: Number(c[2]), max: Number(c[3]) };
  }
  return { passes, captured: header.filter((h) => h.startsWith('Frame')).length };
}

export interface RenderArgs { spp: number; spf: number; renderer: 'ref' | 'gi1'; id: string; force: boolean; options: string[]; frames?: number; firstFrame?: number }

export function render(name: string, a: RenderArgs): void {
  const p = prepare(name);
  const { scene } = p;
  const pfm = join(REPO, 'bench', 'references', name, `${a.id}-${a.spp}spp.pfm`);
  const sidecar = pfm.replace(/\.pfm$/, '.json');
  if (!a.force && existsSync(pfm)) { console.log(`skip ${name} ${a.id} ${a.spp}spp (cached)`); return; }
  const frames = a.frames ?? Math.round(a.spp / a.spf);
  if (a.renderer === 'ref' && frames * a.spf !== a.spp) throw new Error(`spp ${a.spp} is not a multiple of spf ${a.spf}`);
  const maxDepth = scene.integrator.maxDepth;
  const rr = scene.integrator.rrStartDepth;
  // Capsaicin's reference PT counts bounces like our maxDepth (verified on quad-light, maxDepth 1 = direct light only,
  // and Cornell); Russian roulette fires once bounce > min_rr_bounces, so "no RR" is min = max.
  const options = a.renderer === 'ref'
    ? [`reference_pt_bounce_count=${maxDepth}`, `reference_pt_min_rr_bounces=${rr ?? maxDepth}`, `reference_pt_sample_count=${a.spf}`, ...a.options]
    : [...a.options];
  const dump = join(p.dir, `dump-${a.id}`);
  rmSync(dump, { recursive: true, force: true });
  mkdirSync(dump, { recursive: true });
  const exe = sceneViewerExe();
  const args = [
    '--width', String(scene.film.width), '--height', String(scene.film.height),
    '--load-external-scene', p.yaml, '--start-camera-index', '1',
    // Without an ibl in the yaml SceneViewer falls back to its default map (test media, not downloaded): ask for "None".
    ...(p.envDecoded ? [] : ['--start-environment-map-index', '0']),
    '--start-renderer-index', String(rendererIndex(RENDERER_NAMES[a.renderer]!)),
    '--benchmark-mode', '--benchmark-frames', String(frames),
    ...(a.firstFrame !== undefined ? ['--benchmark-first-frame', String(a.firstFrame)] : []),
    '--benchmark-capture-frames', 'true', '--benchmark-capture-timings', 'true',
    '--benchmark-suffix', a.id, '--dump-folder', dump,
    ...(options.length ? ['--render-options', ...options] : []),
  ];
  const before = gpuNote();
  console.log(`render ${name} ${a.id} ${a.spp}spp (${frames} frames x ${a.spf}) ...`);
  const r = run(exe, args, CAPSAICIN);
  const after = gpuNote();
  const files = existsSync(dump) ? readdirSync(dump) : [];
  const exr = files.filter((f) => f.endsWith('.exr')).sort((x, y) => statSync(join(dump, y)).mtimeMs - statSync(join(dump, x)).mtimeMs)[0];
  if (r.status !== 0 || !exr) throw new Error(`SceneViewer failed (${r.status}), dump: [${files.join(', ')}]\n${r.stdout}\n${r.stderr}`);
  mkdirSync(dirname(pfm), { recursive: true });
  const conv = run(PYTHON, ['-I', join(HERE, 'capsaicin_exr.py'), join(dump, exr), pfm], REPO);
  if (conv.status !== 0) throw new Error(`EXR -> PFM failed:\n${conv.stderr}`);
  const csv = files.find((f) => f.endsWith('.csv'));
  const timings = csv ? readTimings(join(dump, csv)) : null;
  if (csv) copyFileSync(join(dump, csv), join(WORK, `${name}-${a.id}-${a.spp}spp-timings.csv`));
  writeFileSync(sidecar, JSON.stringify({
    scene: name, renderer: a.id, version: `Capsaicin ${git(['describe', '--tags', '--always'], CAPSAICIN)} ${git(['rev-parse', '--short', 'HEAD'], CAPSAICIN)}`,
    spp: a.renderer === 'ref' ? a.spp : null, frames, seconds: Number(r.seconds.toFixed(2)),
    command: ['SceneViewer.exe', ...args].join(' ').replaceAll(p.dir, '<work>').replaceAll(CAPSAICIN, '<capsaicin>'),
    settings: {
      renderer: RENDERER_NAMES[a.renderer], maxDepth, rrStartDepth: rr ?? null, samplesPerFrame: a.spf, film: scene.film,
      sampler: 'Capsaicin stratified (frame index x spf + sample)', filter: 'box 0.5 (uniform jitter in the pixel)', output: 'exr-f16 (Color AOV)',
      options, envDecoded: p.envDecoded,
    },
    timings,
    approximations: p.notes,
    host: { hostname: hostname(), platform: `${platform()} ${release()}`, gpuBefore: before, gpuAfter: after },
    date: new Date().toISOString(),
  }, null, 2) + '\n');
  console.log(`done ${name} ${a.id} in ${r.seconds.toFixed(1)} s -> ${pfm}`);
}

function parseArgs(argv: string[]): Record<string, string | true> {
  const o: Record<string, string | true> = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (!a.startsWith('--')) continue;
    const next = argv[i + 1];
    if (next !== undefined && !next.startsWith('--')) { o[a.slice(2)] = next; i++; } else o[a.slice(2)] = true;
  }
  return o;
}

export function main(argv: string[]): void {
  const [cmd, list] = argv;
  if (!cmd || !list) { console.log(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('*/')[0]); return; }
  const o = parseArgs(argv.slice(2));
  for (const name of list.split(',')) {
    if (cmd === 'prepare') { const p = prepare(name); console.log(`${name}: ${p.yaml}\n  ${p.notes.join('\n  ')}`); continue; }
    if (cmd !== 'render') throw new Error(`unknown command ${cmd}`);
    const renderer = (o.renderer as 'ref' | 'gi1' | undefined) ?? 'ref';
    const spp = Number(o.spp ?? 4096);
    render(name, {
      spp, spf: Number(o.spf ?? 16), renderer, force: o.force === true,
      id: typeof o.name === 'string' ? o.name : renderer === 'ref' ? 'capsaicin' : 'capsaicin-gi1',
      options: typeof o.options === 'string' ? o.options.split(/\s+/).filter(Boolean) : [],
      frames: o.frames !== undefined ? Number(o.frames) : undefined,
      firstFrame: o['first-frame'] !== undefined ? Number(o['first-frame']) : undefined,
    });
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) main(process.argv.slice(2));
