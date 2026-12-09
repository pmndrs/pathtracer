/**
 * Serves the repo root with vite's dev server (so a page can import TypeScript and the workspace packages with no
 * build step, as in ~/Developer/bvh/tests/gpu/server.ts, MIT, same author) and adds the image upload endpoint:
 *
 *   POST /__bench/upload?name=<n>&w=<w>&h=<h>&c=<1|3|4>[&token=<t>]   body: raw float32 (row 0 = top)
 *
 * It writes `bench/results/incoming/<run-id>/<slot>/<name>.pfm` and `<name>.json` (header). Big images never go
 * through CDP `Runtime.evaluate`: a 30 MB Float32Array as JSON is slow and blows the message limit.
 */

import { existsSync, mkdirSync, realpathSync, writeFileSync } from 'node:fs';
import { relative, resolve, sep } from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { createServer, searchForWorkspaceRoot, type ViteDevServer } from 'vite';
import { handleCaptureRequest } from './capture-endpoint.ts';
import { EXPORT_SCENE_PATH, MAX_EXPORT_BYTES, exportPostedScene } from './export-endpoint.ts';
import { BLOB_EXTENSIONS, BLOB_PATH, UPLOAD_PATH, type UploadRecord } from './contract.ts';
import { bytesToFloats, countNonFinite, encodePfm, expectedFloats } from './pfm.ts';

export const REPOSITORY_ROOT = resolve(import.meta.dirname, '..', '..');
/**
 * The checkout `@pmndrs/bvh` is linked from (a `pnpm.overrides` / `link:` recipe for development, CLAUDE.md "Developing against local siblings"), or null for the npm install (the default since D33). Vite serves it
 * through `/@fs/`, which is only allowed inside `server.fs.allow`; without it the bvh build workers (loaded by URL
 * from bvh's `dist/`) fail to load. For an npm install the package sits in node_modules (already inside the workspace
 * root) and would also need `optimizeDeps.exclude: ['@pmndrs/bvh']` so the worker URL is not rewritten by pre-bundling.
 */
function linkedBvhRoot(): string | null {
  try {
    const root = realpathSync(resolve(REPOSITORY_ROOT, 'bench', 'node_modules', '@pmndrs', 'bvh'));
    // The npm install (pnpm store, `<repo>/node_modules/.pnpm/...`) is inside the workspace root already: only a real link needs the allowance.
    return root.split(sep).includes('node_modules') ? null : root;
  } catch {
    return null;
  }
}

/**
 * The checkout of the linked `denoiser` package (OIDN on WebGPU, `pt_denoise=oidn`, bench/adapters/shared/oidn.ts), or null when it is not linked.
 * Vite needs it in `server.fs.allow`, and the OIDN weights (`<root>/tzas`) are served through `/@fs/`.
 */
function linkedDenoiserRoot(): string | null {
  try {
    return realpathSync(resolve(REPOSITORY_ROOT, 'bench', 'node_modules', 'denoiser'));
  } catch {
    return null;
  }
}

/**
 * den's capture tool (`tools/rt-capture`, two levels above the linked `denoiser` package): the shoot-out exporter imports its `CaptureWriter` from
 * there through `/@fs/` (bench/pages/shootout-export.ts). Null when the linked Denoiser checkout has no such folder.
 */
function captureToolRoot(): string | null {
  const den = linkedDenoiserRoot();
  if (!den) return null;
  const tool = resolve(den, '..', '..', 'tools', 'rt-capture');
  return existsSync(resolve(tool, 'src', 'writer.ts')) ? tool : null;
}

/** Where `@pmndrs/upscaler` resolves (npm 0.6.0, or a checkout linked with a local override; nrc-pipeline, track N M9), or null when it is missing. */
function linkedUpscalerRoot(): string | null {
  try {
    return realpathSync(resolve(REPOSITORY_ROOT, 'bench', 'node_modules', '@pmndrs', 'upscaler'));
  } catch {
    return null;
  }
}

/**
 * Where `@pmndrs/vdb` resolves (P1.7: the NanoVDB grid pool of `pt_grid_source=nanovdb`, bench/scenes/volumes/vdb-nanovdb.ts): a linked checkout's `packages/vdb` (its built `dist/`),
 * or null when it is missing or installed from npm (inside the workspace root already). Vite needs a linked one in `server.fs.allow`.
 */
function linkedVdbRoot(): string | null {
  try {
    const root = realpathSync(resolve(REPOSITORY_ROOT, 'bench', 'node_modules', '@pmndrs', 'vdb'));
    return root.split(sep).includes('node_modules') ? null : root;
  } catch {
    return null;
  }
}

/** A `/@fs/` URL for an absolute path: forward slashes, one leading slash (Windows `C:\x` becomes `/@fs/C:/x`). */
export function fsUrl(path: string): string {
  const p = path.split('\\').join('/');
  return `/@fs${p.startsWith('/') ? '' : '/'}${p}`;
}

export const RESULTS_DIR = resolve(REPOSITORY_ROOT, 'bench', 'results');
export const INCOMING_DIR = resolve(RESULTS_DIR, 'incoming');

/** A 8192 x 8192 RGBA float image is 1 GiB; nothing in the bench is bigger than a few thousand pixels a side. */
export const MAX_UPLOAD_BYTES = 512 * 1024 * 1024;

export interface BenchServer {
  /** For example http://127.0.0.1:5291 */
  origin: string;
  /** Uploads go to `<incoming>/<runId>/<slot>/`. Call before each page run. */
  setSlot(slot: string): void;
  uploads: UploadRecord[];
  close(): Promise<void>;
}

/** Image names become file names: keep them plain. */
export function safeName(name: string | null): string | null {
  return name !== null && /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/.test(name) ? name : null;
}

export interface UploadParams {
  name: string;
  width: number;
  height: number;
  channels: 1 | 3 | 4;
}

/** Validates the query of an upload; returns a message for the 400 response on failure. */
export function parseUploadQuery(query: URLSearchParams): UploadParams | string {
  const name = safeName(query.get('name'));
  if (!name) return 'name must match [A-Za-z0-9][A-Za-z0-9._-]* (max 100 characters).';
  const width = Number(query.get('w'));
  const height = Number(query.get('h'));
  const channels = Number(query.get('c') ?? '4');
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) return 'w and h must be positive integers.';
  if (channels !== 1 && channels !== 3 && channels !== 4) return 'c must be 1, 3 or 4.';
  return { name, width, height, channels };
}

export interface BlobParams {
  name: string;
  ext: (typeof BLOB_EXTENSIONS)[number];
}

/** Validates the query of a blob upload (`name` a plain stem, `ext` one of the allowed extensions); a message on failure. */
export function parseBlobQuery(query: URLSearchParams): BlobParams | string {
  const name = safeName(query.get('name'));
  if (!name) return 'name must match [A-Za-z0-9][A-Za-z0-9._-]* (max 100 characters).';
  const ext = query.get('ext') ?? '';
  const allowed = BLOB_EXTENSIONS.find((e) => e === ext);
  if (!allowed) return `ext must be one of ${BLOB_EXTENSIONS.join(', ')}.`;
  return { name, ext: allowed };
}

function readBody(request: IncomingMessage, limit: number): Promise<Buffer> {
  return new Promise((resolveBody, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    request.on('data', (chunk: Buffer) => {
      size += chunk.length;
      if (size > limit) {
        reject(new Error(`Upload is larger than ${limit} bytes.`));
        request.destroy();
        return;
      }
      chunks.push(chunk);
    });
    request.on('end', () => resolveBody(Buffer.concat(chunks)));
    request.on('error', reject);
  });
}

function reply(response: ServerResponse, status: number, body: unknown): void {
  response.statusCode = status;
  response.setHeader('Content-Type', 'application/json');
  response.end(JSON.stringify(body));
}

export async function startBenchServer(runId: string): Promise<BenchServer> {
  let slot = 'run';
  const uploads: UploadRecord[] = [];

  const server: ViteDevServer = await createServer({
    root: REPOSITORY_ROOT,
    // Do not pick up a vite config from the repo: the bench site is self-contained.
    configFile: false,
    logLevel: 'warn',
    appType: 'mpa',
    // Pages have no dependencies that need pre-bundling; skipping the scan keeps startup fast and quiet.
    optimizeDeps: { noDiscovery: true, include: [], exclude: ['@pmndrs/bvh', '@pmndrs/vdb'] },
    // Where the page finds the OIDN `.tza` weights of the linked Denoiser checkout (undefined when it is not linked).
    define: { __BENCH_DENOISER_TZAS__: JSON.stringify(linkedDenoiserRoot() ? fsUrl(`${linkedDenoiserRoot()}/tzas`) : null), __BENCH_RT_CAPTURE__: JSON.stringify(captureToolRoot() ? fsUrl(`${captureToolRoot()}/src`) : null) },
    server: {
      host: '127.0.0.1',
      port: 5291,
      strictPort: false,
      // The runner reloads pages itself; hot reload and file watching would only add noise (and watch research/).
      hmr: false,
      // REFLECTIONS_REPO: a reflections checkout the `reflections-ab` page loads by path (P1.5; not a dependency).
      fs: { allow: [REPOSITORY_ROOT, searchForWorkspaceRoot(process.cwd()), ...(linkedBvhRoot() ? [linkedBvhRoot() as string] : []), ...(linkedDenoiserRoot() ? [linkedDenoiserRoot() as string] : []), ...(captureToolRoot() ? [captureToolRoot() as string, resolve(captureToolRoot() as string, '..', '..', 'packages')] : []), ...(linkedUpscalerRoot() ? [linkedUpscalerRoot() as string] : []), ...(linkedVdbRoot() ? [linkedVdbRoot() as string] : []), ...(process.env.REFLECTIONS_REPO ? [process.env.REFLECTIONS_REPO] : [])] },
      watch: null,
    },
    plugins: [
      {
        name: 'bench-upload',
        configureServer(devServer) {
          devServer.middlewares.use(UPLOAD_PATH, (request, response) => {
            void (async () => {
              if (request.method !== 'POST') return reply(response, 405, { error: 'POST only' });
              try {
                const query = new URL(request.url ?? '/', 'http://localhost').searchParams;
                const params = parseUploadQuery(query);
                if (typeof params === 'string') return reply(response, 400, { error: params });
                const body = await readBody(request, MAX_UPLOAD_BYTES);
                const want = expectedFloats(params.width, params.height, params.channels) * 4;
                if (body.length !== want) {
                  return reply(response, 400, { error: `Body is ${body.length} bytes, expected ${want} for ${params.width}x${params.height}x${params.channels} float32.` });
                }
                const data = bytesToFloats(body);
                const dir = resolve(INCOMING_DIR, runId, slot);
                mkdirSync(dir, { recursive: true });
                const pfmPath = resolve(dir, `${params.name}.pfm`);
                writeFileSync(pfmPath, encodePfm({ ...params, data }));
                const record: UploadRecord = {
                  ...params,
                  token: query.get('token'),
                  slot,
                  pfm: relative(REPOSITORY_ROOT, pfmPath),
                  bytes: body.length,
                  nonFinite: countNonFinite(data),
                  receivedAt: new Date().toISOString(),
                };
                writeFileSync(resolve(dir, `${params.name}.json`), `${JSON.stringify(record, null, 2)}\n`);
                uploads.push(record);
                reply(response, 200, record);
              } catch (error) {
                reply(response, 500, { error: error instanceof Error ? error.message : String(error) });
              }
            })();
          });
        },
      },
      {
        // Export on demand (P0.22): the page POSTs the SceneDesc it holds when its web glTF is missing or stale; the Node exporter writes it.
        name: 'bench-export-scene',
        configureServer(devServer) {
          devServer.middlewares.use(EXPORT_SCENE_PATH, (request, response) => {
            void (async () => {
              if (request.method !== 'POST') return reply(response, 405, { error: 'POST only' });
              try {
                const result = await exportPostedScene((await readBody(request, MAX_EXPORT_BYTES)).toString('utf8'));
                if (typeof result === 'string') return reply(response, 400, { error: result });
                reply(response, 200, result);
              } catch (error) {
                reply(response, 500, { error: error instanceof Error ? error.message : String(error) });
              }
            })();
          });
        },
      },
      {
        // The create-only capture endpoint of the shoot-out exporter (only with PT_CAPTURE_ROOT set).
        name: 'bench-capture',
        configureServer(devServer) {
          const root = process.env.PT_CAPTURE_ROOT;
          if (root) devServer.middlewares.use((request, response, next) => (handleCaptureRequest(root, request, response) ? undefined : next()));
        },
      },
      {
        // A binary file next to the run (a saved network): `<incoming>/<runId>/<slot>/<name>.<ext>`, served back by Vite at /bench/results/incoming/...
        name: 'bench-blob',
        configureServer(devServer) {
          devServer.middlewares.use(BLOB_PATH, (request, response) => {
            void (async () => {
              if (request.method !== 'POST') return reply(response, 405, { error: 'POST only' });
              try {
                const params = parseBlobQuery(new URL(request.url ?? '/', 'http://localhost').searchParams);
                if (typeof params === 'string') return reply(response, 400, { error: params });
                const body = await readBody(request, MAX_UPLOAD_BYTES);
                const dir = resolve(INCOMING_DIR, runId, slot);
                mkdirSync(dir, { recursive: true });
                const path = resolve(dir, `${params.name}.${params.ext}`);
                writeFileSync(path, body);
                reply(response, 200, { ...params, slot, path: relative(REPOSITORY_ROOT, path), bytes: body.length });
              } catch (error) {
                reply(response, 500, { error: error instanceof Error ? error.message : String(error) });
              }
            })();
          });
        },
      },
      {
        // Chrome asks for /favicon.ico on every page and logs a 404 as a console error, which the runner would count as a failure.
        name: 'no-favicon-404',
        configureServer(devServer) {
          devServer.middlewares.use('/favicon.ico', (_request, response) => {
            response.statusCode = 204;
            response.end();
          });
        },
      },
    ],
  });
  await server.listen();
  const origin = server.resolvedUrls?.local[0]?.replace(/\/$/, '');
  if (!origin) {
    await server.close();
    throw new Error('The vite bench server started but reported no local address.');
  }
  return {
    origin,
    setSlot: (next) => {
      slot = next;
    },
    uploads,
    close: () => server.close(),
  };
}
