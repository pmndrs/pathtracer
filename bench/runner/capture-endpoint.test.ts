import { mkdtempSync, existsSync, readFileSync, rmSync, mkdirSync, writeFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { handleCaptureRequest, parseCapturePath } from './capture-endpoint.ts';

describe('capture path', () => {
  it('accepts pt- capture folders and files inside them', () => {
    expect(parseCapturePath('captures/pt-sponza-lamps-still')).toBe('captures/pt-sponza-lamps-still');
    expect(parseCapturePath('captures/pt-cornell-orbit/frame_0000/depth.f32')).toBe('captures/pt-cornell-orbit/frame_0000/depth.f32');
  });
  it('rejects anything else', () => {
    for (const bad of [null, '', 'captures', 'captures/golden-G2', 'captures/pt-a/../b', 'captures/pt-A', 'outputs/pt-a', '../captures/pt-a', 'captures/pt-a//x']) {
      expect(typeof parseCapturePath(bad)).toBe('object');
    }
  });
});

describe('create-only endpoint', () => {
  let root = '';
  let server: Server;
  let origin = '';
  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), 'pt-capture-'));
    mkdirSync(join(root, 'captures', 'pt-old'), { recursive: true });
    writeFileSync(join(root, 'captures', 'pt-old', 'capture.json'), 'keep');
    server = createServer((request, response) => {
      if (!handleCaptureRequest(root, request, response)) {
        response.statusCode = 404;
        response.end();
      }
    });
    await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
    const address = server.address();
    origin = `http://127.0.0.1:${typeof address === 'object' && address ? address.port : 0}`;
  });
  afterAll(async () => {
    await new Promise((done) => server.close(done));
    rmSync(root, { recursive: true, force: true });
  });
  const post = (route: string, path: string, body?: string) => fetch(`${origin}/__rt-capture/${route}?path=${encodeURIComponent(path)}`, { method: 'POST', ...(body !== undefined ? { body } : {}) });

  it('creates a file once and refuses to overwrite it', async () => {
    expect((await post('put', 'captures/pt-new/frame_0000/a.f32', 'one')).status).toBe(200);
    expect(readFileSync(join(root, 'captures', 'pt-new', 'frame_0000', 'a.f32'), 'utf8')).toBe('one');
    expect((await post('put', 'captures/pt-new/frame_0000/a.f32', 'two')).status).toBe(409);
    expect(readFileSync(join(root, 'captures', 'pt-new', 'frame_0000', 'a.f32'), 'utf8')).toBe('one');
  });
  it('never deletes: rm answers 200 for a missing folder and 409 for an existing one', async () => {
    expect((await post('rm', 'captures/pt-missing')).status).toBe(200);
    expect((await post('rm', 'captures/pt-old')).status).toBe(409);
    expect(existsSync(join(root, 'captures', 'pt-old', 'capture.json'))).toBe(true);
  });
  it('refuses paths outside captures/pt-*', async () => {
    expect((await post('put', 'captures/golden-G2/x.f32', 'x')).status).toBe(400);
    expect((await post('put', 'captures/pt-a/../../x', 'x')).status).toBe(400);
    expect((await post('put', 'captures/pt-a', 'x')).status).toBe(400);
  });
  it('lists the capture folders', async () => {
    const list = (await (await fetch(`${origin}/__rt-capture/list?path=captures`)).json()) as { name: string }[];
    expect(list.map((e) => e.name)).toContain('pt-old');
  });
});
