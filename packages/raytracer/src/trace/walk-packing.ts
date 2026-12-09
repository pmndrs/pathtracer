/**
 * Packed walk (issue #36): bvh's walk reads three storage buffers (nodes, triangles, top level; a fourth, positions, with indexed
 * leaves). A host kernel on a default WebGPU device has 8 storage buffers per stage in all, so `walkPacking: 'packed'` makes the walk read
 * ONE `rtWalk: array<vec4u>` = [header | nodes | triangles | top level | positions] instead, the way `packing: 'packed'` does for the scene copy
 * (P3.11). Everything here is OUR side of the line: bvh is unchanged, its buffers are copied (on the GPU, by a compute pass) into the packed one.
 *
 *  - `rtPackWalkAccess(source)` rewrites the finished walk text: the `bvhTrace*` declarations become one `rtWalk` binding and every
 *    `bvhTraceX[e]` becomes `rtWalk[rtWalk[0].k + e]` (bitcast to `vec4f` where the walk declared floats). The header vec4u holds the
 *    first vec4 index of nodes, triangles, top level and positions: one uniform-address load per access (bvh's own walk never calls
 *    `arrayLength`, so the buffer size needs no header word).
 *  - `rtPackWalk(device, trace)` makes the packed buffer from a bvh `TraceSceneBuffers` (`uploadTraceScene`, `SceneTrees.traceBuffers`; the
 *    sources only need STORAGE usage, which the walk binds anyway) and `update(encoder)` copies again after the scene changed.
 *
 * Costs, all opt-in: the packed buffer is a second copy of the walk (the sources stay alive for the batch tracers and for `update`), the four
 * parts must fit one `maxStorageBufferBindingSize` together, and every walk read adds an index add and a header load. Timing: QUIET-PASS.
 */
import type { TraceSceneBuffers } from '@pmndrs/bvh';
import { rtIndexWeakerThanAdd } from '../scene/scene-wgsl.ts';

/** `split`: bvh's own three (four) bindings (default). `packed`: one `rtWalk` binding. */
export type WalkPacking = 'split' | 'packed';
export const DEFAULT_WALK_PACKING: WalkPacking = 'split';
/** Storage buffers the packed walk adds to a kernel. */
export const WALK_PACKED_STORAGE_BUFFERS = 1;
/** The header, in vec4u: first vec4 index of nodes, triangles, top level, positions (positions 0 = none). */
export const WALK_PACKED_HEADER_VEC4S = 1;

const PARTS = ['bvhTraceNodes', 'bvhTraceTriangles', 'bvhTraceTopLevel', 'bvhTracePositions'] as const;
const PART_RE = /bvhTrace(?:Nodes|Triangles|TopLevel|Positions)\b/;
const DECL_RE = /^@group\((\d+)\)[ \t]*@binding\((\d+)\)[ \t]*var<storage,[ \t]*read>[ \t]*(bvhTrace(?:Nodes|Triangles|TopLevel|Positions))[ \t]*:[ \t]*array<(vec4u|vec4f)>[ \t]*;[^\n]*$/gm;

/**
 * Rewrites bvh's walk text (comments stripped or not) so it reads the packed buffer. The first declaration becomes the one binding (same group
 * and binding number as bvh's first), the others become empty lines (error line numbers stay). Throws if a `bvhTrace*` name is left over in code
 * (a new bvh walk that calls `arrayLength`, passes the array on, ...): the packed walk then needs a bvh-side change.
 */
export function rtPackWalkAccess(walk: string): string {
  const element = new Map<string, 'vec4u' | 'vec4f'>();
  let first: { group: string; binding: string } | null = null;
  let source = walk.replace(DECL_RE, (_line, group: string, binding: string, name: string, type: 'vec4u' | 'vec4f') => {
    element.set(name, type);
    if (name === 'bvhTraceNodes') {
      first = { group, binding };
      return `@group(${group}) @binding(${binding}) var<storage, read> rtWalk: array<vec4u>;`;
    }
    return '';
  });
  const nodes = first as { group: string; binding: string } | null;
  if (!nodes || element.size < 3) throw new Error('rtPackWalkAccess: the walk text does not declare the bvhTrace* buffers this packer knows (nodes, triangles, top level)');
  const re = /bvhTrace(Nodes|Triangles|TopLevel|Positions)\[/g;
  const convert = (text: string): string => {
    let out = '';
    let last = 0;
    re.lastIndex = 0;
    for (let m = re.exec(text); m; m = re.exec(text)) {
      const open = m.index + m[0].length;
      let depth = 1;
      let close = open;
      for (; close < text.length && depth > 0; close++) {
        const c = text[close];
        if (c === '[') depth++;
        else if (c === ']') depth--;
      }
      if (depth !== 0) throw new Error('rtPackWalkAccess: unbalanced bracket after ' + m[0]);
      const inner = convert(text.slice(open, close - 1));
      const part = PARTS.indexOf(`bvhTrace${m[1]}` as (typeof PARTS)[number]);
      const lane = 'xyzw'[part] as string;
      const index = `rtWalk[rtWalk[0].${lane} + ${rtIndexWeakerThanAdd(inner) ? `(${inner})` : inner}]`;
      out += text.slice(last, m.index);
      out += element.get(`bvhTrace${m[1]}`) === 'vec4f' ? `bitcast<vec4f>(${index})` : index;
      last = close;
      re.lastIndex = close;
    }
    return out + text.slice(last);
  };
  source = convert(source);
  const code = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
  if (PART_RE.test(code)) throw new Error(`rtPackWalkAccess: the walk still names ${PART_RE.exec(code)?.[0]} outside an index expression`);
  return source;
}

const COPY_DST = 0x8;
const UNIFORM = 0x40;
const STORAGE = 0x80;

const PACK_WGSL = /* wgsl */ `
struct Params { counts: vec4u, bases: vec4u }
@group(0) @binding(0) var<storage, read> src0: array<vec4u>;
@group(0) @binding(1) var<storage, read> src1: array<vec4u>;
@group(0) @binding(2) var<storage, read> src2: array<vec4u>;
@group(0) @binding(3) var<storage, read> src3: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4u>;
@group(0) @binding(5) var<uniform> params: Params;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) w: vec3u, @builtin(num_workgroups) n: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = (w.y * n.x + w.x) * 64u + l;
  if (i < params.counts.x) { dst[params.bases.x + i] = src0[i]; }
  if (i < params.counts.y) { dst[params.bases.y + i] = src1[i]; }
  if (i < params.counts.z) { dst[params.bases.z + i] = src2[i]; }
  if (i < params.counts.w) { dst[params.bases.w + i] = src3[i]; }
}
`;

/** One packed walk buffer and the means to refill it. */
export interface RtPackedWalk {
  /** The `rtWalk` buffer (STORAGE | COPY_DST). Bind it at the walk's first binding (`entries`). */
  readonly buffer: GPUBuffer;
  readonly byteLength: number;
  /** The walk's one bind group entry. */
  entries(firstBinding?: number): GPUBindGroupEntry[];
  /**
   * Records a repack of the source buffers (same sizes and format as at creation) into `buffer`: call it after the scene changed (a
   * `SceneTrees` update, a refit) and before the pass that traces. `trace` replaces the sources when `SceneTrees` made new buffers of the same size;
   * a different size throws (make a new packed walk: the offsets are part of the buffer).
   */
  update(encoder: GPUCommandEncoder, trace?: TraceSceneBuffers): void;
  destroy(): void;
}

const vec4s = (bytes: number): number => Math.ceil(bytes / 16);

/**
 * Packs a bvh scene's walk buffers into one (see the file comment) and submits that first copy. `trace` is read through its STORAGE usage only
 * (a compute pass reads the four sources), so `uploadTraceScene` buffers and `SceneTrees.traceBuffers` both work. Throws a RangeError when the
 * parts together exceed `maxStorageBufferBindingSize`: that scene needs `walkPacking: 'split'`.
 */
export function rtPackWalk(device: GPUDevice, trace: TraceSceneBuffers, options: { label?: string } = {}): RtPackedWalk {
  const label = options.label ?? 'walk';
  const sizesOf = (t: TraceSceneBuffers): number[] => [t.nodes.size, t.triangles.size, t.topLevel.size, t.positions ? t.positions.size : 0];
  const sizes = sizesOf(trace);
  const counts = sizes.map(vec4s);
  const bases: number[] = [];
  let at = WALK_PACKED_HEADER_VEC4S;
  for (const c of counts) {
    bases.push(c > 0 ? at : 0);
    at += c;
  }
  const byteLength = at * 16;
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  if (byteLength > limit) {
    const mib = (n: number): string => (n / 1048576).toFixed(1);
    throw new RangeError(`rtPackWalk: the walk is ${mib(byteLength)} MiB (nodes ${mib(sizes[0] as number)}, triangles ${mib(sizes[1] as number)}, top level ${mib(sizes[2] as number)}, positions ${mib(sizes[3] as number)}), over the ${mib(limit)} MiB storage binding limit: request a larger maxStorageBufferBindingSize or use walkPacking 'split'`);
  }
  const buffer = device.createBuffer({ label: `${label} packed`, size: byteLength, usage: STORAGE | COPY_DST });
  device.queue.writeBuffer(buffer, 0, Uint32Array.from([bases[0] as number, bases[1] as number, bases[2] as number, bases[3] as number]));
  const params = device.createBuffer({ label: `${label} pack params`, size: 32, usage: UNIFORM | COPY_DST });
  device.queue.writeBuffer(params, 0, Uint32Array.from([...counts, ...bases]));
  const empty = device.createBuffer({ label: `${label} pack empty`, size: 16, usage: STORAGE });
  const module = device.createShaderModule({ label: `${label} pack`, code: PACK_WGSL });
  const pipeline = device.createComputePipeline({ label: `${label} pack`, layout: 'auto', compute: { module, entryPoint: 'main' } });
  const longest = Math.max(...counts);
  const groups = Math.ceil(longest / 64);
  const x = Math.min(groups, Math.max(1, device.limits.maxComputeWorkgroupsPerDimension));
  const y = Math.ceil(groups / x);
  let sources = trace;
  const bind = (t: TraceSceneBuffers): GPUBindGroup => device.createBindGroup({
    label: `${label} pack`,
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: t.nodes } },
      { binding: 1, resource: { buffer: t.triangles } },
      { binding: 2, resource: { buffer: t.topLevel } },
      { binding: 3, resource: { buffer: t.positions ?? empty } },
      { binding: 4, resource: { buffer } },
      { binding: 5, resource: { buffer: params } },
    ],
  });
  let group = bind(sources);
  const record = (encoder: GPUCommandEncoder): void => {
    const pass = encoder.beginComputePass({ label: `${label} pack` });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y);
    pass.end();
  };
  const first = device.createCommandEncoder({ label: `${label} pack` });
  record(first);
  device.queue.submit([first.finish()]);
  return {
    buffer,
    byteLength,
    entries: (firstBinding = 0) => [{ binding: firstBinding, resource: { buffer } }],
    update(encoder, next) {
      if (next && next !== sources) {
        const now = sizesOf(next);
        if (now.some((s, i) => s !== sizes[i])) throw new RangeError(`rtPackWalk.update: the scene's buffers changed size (${sizes.join('/')} -> ${now.join('/')} bytes): make a new packed walk`);
        sources = next;
        group = bind(sources);
      } else if (sizesOf(sources).some((s, i) => s !== sizes[i])) {
        throw new RangeError('rtPackWalk.update: the scene\'s buffers changed size: make a new packed walk');
      }
      record(encoder);
    },
    destroy() {
      buffer.destroy();
      params.destroy();
      empty.destroy();
    },
  };
}
