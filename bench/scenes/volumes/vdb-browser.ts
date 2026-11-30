/**
 * Browser `.vdb` loader (V3.4): `loadVdbDense(bytes)` parses an OpenVDB file in a Web Worker and returns the same `VdbDense` the Node path (`vdb-grid.ts`) writes to a file.
 * The worker imports `parseVdb` from `@pmndrs/vdb/tools` (a bench dependency, VDB-P1.11).
 * Packaging this into a library (a dependency of `@pmndrs/pathtracer` on `@pmndrs/vdb`) is a maintainer decision and not done here.
 */
import type { VdbConvertOptions, VdbDense } from './vdb-convert.ts';
import type { VdbWorkerReply, VdbWorkerRequest } from './vdb-worker.ts';

export interface VdbBrowserResult {
  dense: VdbDense;
  workerParseMs: number;
  workerConvertMs: number;
}

/** `bytes` is transferred to the worker (detached afterwards): pass a copy to keep it. */
export function loadVdbDense(bytes: ArrayBuffer, file: string, options: VdbConvertOptions = {}): Promise<VdbBrowserResult> {
  const worker = new Worker(new URL('./vdb-worker.ts', import.meta.url), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onmessage = (event: MessageEvent<VdbWorkerReply>) => {
      worker.terminate();
      const r = event.data;
      if (r.ok) resolve({ dense: r.dense, workerParseMs: r.parseMs, workerConvertMs: r.convertMs });
      else reject(new Error(r.error));
    };
    worker.onerror = (e) => {
      worker.terminate();
      reject(new Error(`vdb worker failed: ${e.message}`));
    };
    const request: VdbWorkerRequest = { bytes, file, options };
    worker.postMessage(request, [bytes]);
  });
}
