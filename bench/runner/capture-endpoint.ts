/**
 * Create-only capture endpoint for the shoot-out exporter (`bench/pages/shootout-export.ts`). It speaks the protocol of den's `CaptureWriter`
 * (`/__rt-capture/put`, `/rm`, `/list`, `/info`) but can never overwrite or delete anything:
 *
 *   POST /put?path=captures/pt-<name>/...   creates the file (flag 'wx'); 409 when it exists
 *   POST /rm?path=captures/pt-<name>        200 only when the path does not exist (the writer's begin() calls it), else 409
 *   GET  /list?path=captures                the folders under the root
 *   GET  /info                              { root, commit, dirty }
 *
 * Only active when `PT_CAPTURE_ROOT` is set. Paths must look like `captures/pt-<lowercase-name>[/...]`, without `..`.
 */
import { createWriteStream, existsSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';

export const CAPTURE_PREFIX = '/__rt-capture';

const PATH_PATTERN = /^captures\/pt-[a-z0-9-]+(\/[A-Za-z0-9._-]+)*$/;

/** Normalised relative path, or a message for the 400 answer. */
export function parseCapturePath(raw: string | null): string | { error: string } {
  if (!raw) return { error: 'missing path' };
  const path = raw.replace(/\\/g, '/');
  if (path.split('/').includes('..') || !PATH_PATTERN.test(path)) return { error: `path must look like captures/pt-<name>[/file] (got "${raw}")` };
  return path;
}

function reply(response: ServerResponse, status: number, body: unknown): void {
  response.statusCode = status;
  response.setHeader('Content-Type', 'application/json');
  response.end(JSON.stringify(body));
}

/** Handles `request` when it targets the capture endpoint; returns false for any other URL. */
export function handleCaptureRequest(rootDirectory: string, request: IncomingMessage, response: ServerResponse): boolean {
  if (!request.url?.startsWith(`${CAPTURE_PREFIX}/`)) return false;
  const root = resolve(rootDirectory);
  const url = new URL(request.url, 'http://x');
  const route = url.pathname.slice(CAPTURE_PREFIX.length);
  const rel = url.searchParams.get('path');

  if (route === '/put' && request.method === 'POST') {
    const path = parseCapturePath(rel);
    if (typeof path !== 'string') return reply(response, 400, path), true;
    if (path.split('/').length < 3) return reply(response, 400, { error: 'put needs a file inside a capture folder' }), true;
    const file = resolve(root, path);
    if (existsSync(file)) return reply(response, 409, { error: `exists: ${path}` }), true;
    mkdirSync(dirname(file), { recursive: true });
    const stream = createWriteStream(file, { flags: 'wx' });
    request.pipe(stream);
    stream.on('finish', () => reply(response, 200, { ok: true, bytes: stream.bytesWritten }));
    stream.on('error', (error) => reply(response, 409, { error: String(error) }));
    return true;
  }
  if (route === '/rm' && request.method === 'POST') {
    const path = parseCapturePath(rel);
    if (typeof path !== 'string') return reply(response, 400, path), true;
    // Never deletes: "rm" of something that is not there is the writer's way of starting a fresh capture.
    if (existsSync(resolve(root, path))) return reply(response, 409, { error: `exists, refusing to remove: ${path}` }), true;
    return reply(response, 200, { ok: true }), true;
  }
  if (route === '/list' && request.method === 'GET') {
    const dir = resolve(root, 'captures');
    const entries = existsSync(dir) ? readdirSync(dir).sort().map((name) => ({ name, dir: statSync(resolve(dir, name)).isDirectory() })) : [];
    return reply(response, 200, entries), true;
  }
  if (route === '/info' && request.method === 'GET') return reply(response, 200, { root, commit: null, dirty: null }), true;
  return reply(response, 404, { error: `unknown endpoint ${request.method} ${route}` }), true;
}
