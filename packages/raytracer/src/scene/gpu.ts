/**
 * GPU upload of the scene copy: two storage buffers (table, data; `packing: 'split'`) or one (`'packed'`, see `SceneCopyPacking`) and the bind group helpers.
 * Nothing here runs in the frame loop: a scene change is a rebuild + upload, never a readback.
 */
import { Downsampler } from '@pmndrs/downsampler/webgpu';
import { DEFAULT_SCENE_PACKING, PACKED_HEADER, PACKED_TABLE_BASE_VEC4S, SCENE_CHUNK_LOG2_MAX, SCENE_CHUNK_LOG2_MIN, parseScenePacking, sceneCopyChunkedPacking, sceneCopyStorageBuffers, scenePackingIsPacked, type SceneCopyBinding, type SceneCopyPacking } from './constants.ts';
import type { EnvSampler } from './env-map.ts';
import { chunkSceneData, packSceneCopy, packedSceneCopyBytes, type SceneCopy } from './scene-copy.ts';
import type { SceneCopyUpdate } from './scene-update.ts';
import { mipChainHasOddStep, textureLayoutOf, textureTableSize, type SceneTextures, type TextureLayout, type TextureWrap } from './texture.ts';

// GPUBufferUsage bits, spelled out so this module loads in Node (tests) where the WebGPU globals do not exist.
const STORAGE = 0x80;
const COPY_DST = 0x8;
const COPY_SRC = 0x4;
const COMPUTE = 0x4; // GPUShaderStage.COMPUTE
const TEXTURE_BINDING = 0x4;
const TEXTURE_COPY_DST = 0x2;
const TEXTURE_STORAGE = 0x8;
const TEXTURE_RENDER = 0x10;

const ADDRESS_MODE: Record<TextureWrap, GPUAddressMode> = { repeat: 'repeat', clamp: 'clamp-to-edge', mirror: 'mirror-repeat' };

/**
 * The part of Chrome's `GPUResourceTable` (`chromium-experimental-sampling-resource-table`, not in @webgpu/types yet) the upload uses.
 * Created by `device.createResourceTable({ size })`; a compute pass binds it with `setResourceTable(table)` and a pipeline layout that reads it
 * needs `usesResourceTable: true`.
 */
export interface RtResourceTable {
  insert(resource: GPUTextureView | GPUSampler): number;
  destroy(): void;
  readonly size: number;
  label: string;
}

/** `pass.setResourceTable(table)` (Chrome's resource table): call before the dispatches of a kernel whose textures use `binding: 'table'`. */
export function rtSetResourceTable(pass: GPUComputePassEncoder, table: RtResourceTable): void {
  (pass as unknown as { setResourceTable(t: RtResourceTable): void }).setResourceTable(table);
}

/** The texture arrays of a scene on the GPU: one `texture_2d_array` + one trilinear sampler per bucket (and, for `binding: 'table'`, the table holding them). */
export interface SceneTextureBuffers {
  readonly textures: readonly GPUTexture[];
  readonly views: readonly GPUTextureView[];
  readonly samplers: readonly GPUSampler[];
  readonly layout: TextureLayout;
  readonly byteLength: number;
  /** `binding: 'table'`: views at index = bucket, samplers at index = buckets + bucket (`rtTexturesWgsl`). Bind with `rtSetResourceTable`. */
  readonly table?: RtResourceTable;
}

export interface SceneCopyBuffers {
  /** `shared` (issue #36): no storage buffer, only the textures; the table and data are in `rtPackShared`'s buffer. */
  readonly packing: SceneCopyBinding;
  /** How the environment map is sampled (`SceneCopyOptions.envSampler`): a kernel compiled for another sampler reads garbage, `setScene` throws. */
  readonly envSampler: EnvSampler;
  /** The scene copy carries a light tree section (`lightSelection: 'tree'`); the kernel must be built with `integrator.lightTree` (P2.35). */
  readonly lightTree?: boolean;
  /** The scene copy carries a guide-table light CDF (`lightSampler: 'guide'`); the kernel must be built with `integrator.lightGuide` (P2.35). */
  readonly lightGuide?: boolean;
  /** The environment map's sampling table is compensated; the kernel must be built with `integrator.envSampling: 'compensated'` (P2.8a item 2). */
  readonly envCompensated?: boolean;
  /** `split` only: the table (`rtSceneTable`) and the data (`rtSceneData`; absent with chunked data, see `dataChunks`). */
  readonly table?: GPUBuffer;
  readonly data?: GPUBuffer;
  /** `packed` only: header + table + data in one buffer (`rtScene`); with chunked data header + table only. */
  readonly packed?: GPUBuffer;
  /** Chunked data (P1.4e, `packing: 'split:KxN' | 'packed:KxN'`): the K data buffers `rtSceneData0..K-1`, each `2^N` words except the last (which holds the rest, at least 16 bytes). */
  readonly dataChunks?: readonly GPUBuffer[];
  /** Bytes of the scene copy's storage buffer(s) (the packed one includes its header and the data's padding). */
  readonly storageBytes: number;
  readonly layout: SceneCopy['layout'];
  readonly byteLength: number;
  /** The light table has point or spot lights: the kernel must be built with `integrator.punctual`. Absent otherwise. */
  readonly punctual?: boolean;
  /** Present when the scene copy has textures (bindings `firstBinding + 2` onward, see `rtSceneCopyLayoutEntries`). */
  readonly textures?: SceneTextureBuffers;
  /** The scene copy has textured emitters (`SceneCopyOptions.texturedEmitters`): a kernel must be built with `integrator.texturedEmitters` to render it. */
  readonly texturedEmitters?: boolean;
  /** True when the scene copy carries a light grid (`lightSelection: 'grid'`, R5): the kernel must be built with `integrator.lightGrid`. */
  readonly lightGrid?: boolean;
  destroy(): void;
}

export interface UploadSceneCopyOptions {
  label?: string;
  /** Add COPY_SRC (tests that read the buffers back). Default false. */
  copySrc?: boolean;
  /** Sampler `maxAnisotropy` of the texture arrays (tex-lod, V885-V889; 1-16, default 1 = isotropic). Only a kernel built with `textureFilter.aniso: 'grad'` hands the hardware gradients to use it. */
  textureAnisotropy?: number;
  /**
   * `split` (two buffers) or `packed` (one: frees a storage binding in every kernel, needs the whole scene copy under one binding limit). Default `DEFAULT_SCENE_PACKING`. The kernels must be built with the same packing.
   * A chunked packing (`'split:KxN'` / `'packed:KxN'`, P1.4e) splits the data over K bindings for a scene copy past the binding limit: pick it with `chooseSceneCopyPacking`, build the kernels with the same string.
   */
  packing?: SceneCopyBinding;
  /**
   * Fills mip levels 1+ of the texture arrays on the GPU. Default (a scene copy built with `textures: { mips: 'gpu' }`, the default):
   * `rtMipGenerator(device)`, a `@pmndrs/downsampler` `Downsampler` created once per device. Pass your own (a `Downsampler` with
   * options, or any `RtMipGenerator`) to override it; with a CPU chain (`mips: 'cpu'`) none is used unless given (levels 1+ are then overwritten).
   */
  mipGenerator?: RtMipGenerator;
}

/** The part of `@pmndrs/downsampler`'s `Downsampler` the upload uses: record the mip chain of `texture` (level 0 written) into `encoder`. */
export interface RtMipGenerator {
  /** `options.oddSizes: 'box'` is passed (P1.4c2c) only for a native-size texture whose chain has an odd, non-unit size: area weights, the CPU twin's `downsampleBytes`. */
  encode(encoder: GPUCommandEncoder, texture: GPUTexture, options?: { oddSizes?: 'box' }): unknown;
  /** Drops per-texture state (a `Downsampler` has it): called once the mip work is submitted. */
  release?(texture: GPUTexture): unknown;
}

const mipGenerators = new WeakMap<GPUDevice, Downsampler>();

/**
 * The library's default mip generator for `device`: a `@pmndrs/downsampler` `Downsampler`, created on first use and cached per device
 * (pipelines compile once, repeated uploads reuse them). It holds no GPU resources of its own that outlive the textures it was asked to fill
 * (per-texture state is released after each upload), so there is nothing to dispose: it is garbage collected with the device. The device
 * works with its default limits (fewer levels per dispatch than with `Downsampler.requiredLimits`, same result).
 */
export function rtMipGenerator(device: GPUDevice): RtMipGenerator {
  let generator = mipGenerators.get(device);
  if (!generator) {
    generator = new Downsampler(device);
    mipGenerators.set(device, generator);
  }
  return generator;
}

/** The device's storage binding size cap for one buffer. */
export function sceneCopyBindingLimit(device: GPUDevice): number {
  return Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
}

/** Device facts `chooseSceneCopyPacking` reads (a `GPUDevice` has them). */
export interface SceneCopyDeviceLimits {
  limits: Pick<GPUSupportedLimits, 'maxStorageBufferBindingSize' | 'maxBufferSize'> & Partial<Pick<GPUSupportedLimits, 'maxStorageBuffersPerShaderStage'>>;
}

export interface ChooseScenePackingOptions {
  /** Where the table lives: `split` or `packed` (default: `DEFAULT_SCENE_PACKING`). */
  base?: 'split' | 'packed';
  /** Force chunking with chunks of `2^N` words (tests; also a way to spread a big scene over smaller buffers). Default: chunk only when the unchunked packing does not fit. */
  chunkWordsLog2?: number;
  /** Binding size cap in bytes (default: the device's, `sceneCopyBindingLimit`). */
  bindingLimit?: number;
  /**
   * Storage buffers the rest of the kernel binds in the same stage (the bvh walk 3-4, the integrator's io, hooks...). With `stageLimit` they make the budget: scene buffers + this must
   * not exceed it, else a RangeError names the numbers (chunks cost a binding each; Chrome on Apple allows 10 per stage whatever the device reports, pass `stageLimit: 10` there).
   */
  otherStorageBuffers?: number;
  /** Storage buffers per shader stage the target allows (default: the device's `maxStorageBuffersPerShaderStage`). */
  stageLimit?: number;
}

const mib = (n: number) => `${(n / 2 ** 20).toFixed(1)} MiB`;

/**
 * The packing to build kernels and `uploadSceneCopy` with (P1.4e): the plain `base` while the scene copy fits one binding, else a chunked packing whose chunks are as large as the
 * binding limit allows (a power of two words, `2^N`), as many as the data needs. K is chosen here, from the size and the limit; every kernel for this scene must then be built with
 * the returned string. Throws a RangeError when the table alone is over the limit (the table is not chunked), when a chunk would not fit the binding limit, or when the table +
 * K chunks would not fit the stage's storage buffer budget.
 */
export function chooseSceneCopyPacking(device: SceneCopyDeviceLimits, copy: Pick<SceneCopy, 'table' | 'data'>, options: ChooseScenePackingOptions = {}): SceneCopyPacking {
  const base = options.base ?? (scenePackingIsPacked(DEFAULT_SCENE_PACKING) ? 'packed' : 'split');
  const limit = options.bindingLimit ?? Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  const stageLimit = options.stageLimit ?? device.limits.maxStorageBuffersPerShaderStage;
  const other = options.otherStorageBuffers ?? 0;
  if (options.chunkWordsLog2 === undefined) {
    const bytes = base === 'packed' ? packedSceneCopyBytes(copy) : Math.max(copy.table.byteLength, Math.ceil(copy.data.byteLength / 16) * 16);
    if (bytes <= limit) return base;
  }
  const tableBytes = base === 'packed' ? packedSceneCopyBytes(copy, { dataInline: false }) : Math.max(16, copy.table.byteLength);
  if (tableBytes > limit) throw new RangeError(`the scene copy's table is ${mib(tableBytes)}, over the storage binding limit of ${mib(limit)}; only the data region is chunked`);
  const log2 = options.chunkWordsLog2 ?? Math.min(SCENE_CHUNK_LOG2_MAX, Math.floor(Math.log2(limit / 4)));
  if (!Number.isInteger(log2) || log2 < SCENE_CHUNK_LOG2_MIN || log2 > SCENE_CHUNK_LOG2_MAX) throw new RangeError(`chunk size 2^${log2} words is outside 2^${SCENE_CHUNK_LOG2_MIN}..2^${SCENE_CHUNK_LOG2_MAX}`);
  if (4 * 2 ** log2 > limit) throw new RangeError(`chunks of 2^${log2} words (${mib(4 * 2 ** log2)}) are over the storage binding limit of ${mib(limit)}`);
  const chunks = Math.max(1, Math.ceil(copy.data.length / 2 ** log2));
  const buffers = 1 + chunks;
  if (stageLimit !== undefined && buffers + other > stageLimit) {
    throw new RangeError(`the data (${mib(copy.data.byteLength)}) needs ${chunks} chunks of ${mib(4 * 2 ** log2)}: ${buffers} scene copy storage buffers + ${other} other = ${buffers + other}, over the ${stageLimit} storage buffers per shader stage`);
  }
  return sceneCopyChunkedPacking(base, chunks, log2);
}

/** Writes the scene copy to two new storage buffers (or one, packed; or the table and K data chunks, see `chooseSceneCopyPacking`). Fails clearly when a buffer would exceed the device's binding size. */
export function uploadSceneCopy(device: GPUDevice, copy: SceneCopy, options: UploadSceneCopyOptions = {}): SceneCopyBuffers {
  const label = options.label ?? 'rt scene';
  const limit = sceneCopyBindingLimit(device);
  const packing = options.packing ?? DEFAULT_SCENE_PACKING;
  const byteLength = copy.byteLength + (copy.textures?.byteLength ?? 0);
  if (packing === 'shared') {
    // No buffer of its own: `rtPackShared` writes the table and the data into the walk's buffer. Only the textures are uploaded here.
    const textures = copy.textures ? uploadSceneTextures(device, copy.textures, label, options.mipGenerator, options.copySrc, options.textureAnisotropy) : undefined;
    return {
      packing,
      envSampler: copy.envSampler,
      ...(copy.lightTree ? { lightTree: true } : {}),
      storageBytes: 0,
      layout: copy.layout,
      byteLength,
      ...(copy.punctual ? { punctual: true } : {}),
      ...(textures ? { textures } : {}),
      ...(copy.texturedEmitterCount > 0 ? { texturedEmitters: true } : {}),
      ...(copy.lightGrid ? { lightGrid: true } : {}),
      destroy() {
        destroySceneTextures(textures);
      },
    };
  }
  if (parseScenePacking(packing).chunks > 0) return uploadChunked(device, copy, { ...options, label, packing, limit, byteLength });
  if (packing === 'packed') {
    const bytes = packedSceneCopyBytes(copy);
    if (bytes > limit) {
      const mib = (n: number) => `${(n / 2 ** 20).toFixed(1)} MiB`;
      throw new RangeError(`${label}: the packed scene copy is ${mib(bytes)} (table ${mib(copy.table.byteLength)} + data ${mib(copy.data.byteLength)}), over the device's storage binding limit of ${mib(limit)}; packing: 'split' binds them separately (each under the limit: table ${copy.table.byteLength <= limit ? 'fits' : 'does not fit'}, data ${copy.data.byteLength <= limit ? 'fits' : 'does not fit'}; a chunked packing (chooseSceneCopyPacking, 'packed:KxN') splits the data over several bindings)`);
    }
    const packedCopy = packSceneCopy(copy);
    const packed = device.createBuffer({ label: `${label} packed`, size: Math.max(16, packedCopy.byteLength), usage: STORAGE | COPY_DST | (options.copySrc ? COPY_SRC : 0) });
    device.queue.writeBuffer(packed, 0, packedCopy.words.buffer as ArrayBuffer, packedCopy.words.byteOffset, packedCopy.words.byteLength);
    const textures = copy.textures ? withExtFlag(uploadSceneTextures(device, copy.textures, label, options.mipGenerator, options.copySrc, options.textureAnisotropy), copy.textureLayout) : undefined;
    return {
      packing,
      envSampler: copy.envSampler,
      ...(copy.lightTree ? { lightTree: true } : {}),
      ...(copy.lightGuide ? { lightGuide: true } : {}),
      ...(copy.envCompensated ? { envCompensated: true } : {}),
      packed,
      storageBytes: packedCopy.byteLength,
      layout: copy.layout,
      byteLength,
      ...(copy.punctual ? { punctual: true } : {}),
      ...(textures ? { textures } : {}),
      ...(copy.texturedEmitterCount > 0 ? { texturedEmitters: true } : {}),
      ...(copy.lightGrid ? { lightGrid: true } : {}),
      destroy() {
        packed.destroy();
        destroySceneTextures(textures);
      },
    };
  }
  const make = (name: string, data: Uint32Array) => {
    const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    if (size > limit) throw new RangeError(`${label} ${name}: ${size} bytes exceeds the device's storage binding limit of ${limit} (a chunked packing, see chooseSceneCopyPacking, splits the data over several bindings)`);
    const buffer = device.createBuffer({ label: `${label} ${name}`, size, usage: STORAGE | COPY_DST | (options.copySrc ? COPY_SRC : 0) });
    device.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    return buffer;
  };
  const table = make('table', copy.table);
  const data = make('data', copy.data);
  const textures = copy.textures ? withExtFlag(uploadSceneTextures(device, copy.textures, label, options.mipGenerator, options.copySrc, options.textureAnisotropy), copy.textureLayout) : undefined;
  return {
    packing,
    envSampler: copy.envSampler,
    ...(copy.lightTree ? { lightTree: true } : {}),
    ...(copy.lightGuide ? { lightGuide: true } : {}),
    ...(copy.envCompensated ? { envCompensated: true } : {}),
    table,
    data,
    storageBytes: table.size + data.size,
    layout: copy.layout,
    byteLength,
    ...(copy.punctual ? { punctual: true } : {}),
    ...(textures ? { textures } : {}),
    ...(copy.texturedEmitterCount > 0 ? { texturedEmitters: true } : {}),
    ...(copy.lightGrid ? { lightGrid: true } : {}),
    destroy() {
      table.destroy();
      data.destroy();
      destroySceneTextures(textures);
    },
  };
}

/** `uploadSceneCopy` with chunked data: the table (or header + table) in one buffer, the data in K buffers of `2^N` words (the last holds the rest). */
function uploadChunked(device: GPUDevice, copy: SceneCopy, o: { label: string; packing: SceneCopyPacking; limit: number; byteLength: number; copySrc?: boolean; mipGenerator?: RtMipGenerator; textureAnisotropy?: number }): SceneCopyBuffers {
  const { label, packing, limit } = o;
  const { base, chunks, chunkWordsLog2 } = parseScenePacking(packing);
  const usage = STORAGE | COPY_DST | (o.copySrc ? COPY_SRC : 0);
  const stage = device.limits.maxStorageBuffersPerShaderStage;
  if (stage !== undefined && 1 + chunks > stage) throw new RangeError(`${label}: ${packing} binds ${1 + chunks} storage buffers (table + ${chunks} data chunks), over the device's ${stage} per shader stage`);
  if (4 * 2 ** chunkWordsLog2 > limit) throw new RangeError(`${label}: ${packing} chunks of ${mib(4 * 2 ** chunkWordsLog2)} are over the device's storage binding limit of ${mib(limit)}`);
  const pieces = chunkSceneData(copy.data, chunks, chunkWordsLog2);
  const tableBytes = base === 'packed' ? packedSceneCopyBytes(copy, { dataInline: false }) : Math.max(16, copy.table.byteLength);
  if (tableBytes > limit) throw new RangeError(`${label}: the table is ${mib(tableBytes)}, over the device's storage binding limit of ${mib(limit)} (only the data is chunked)`);
  let table: GPUBuffer | undefined;
  let packed: GPUBuffer | undefined;
  let head: GPUBuffer;
  if (base === 'packed') {
    const words = packSceneCopy(copy, { dataInline: false }).words;
    head = packed = device.createBuffer({ label: `${label} packed table`, size: Math.max(16, words.byteLength), usage });
    device.queue.writeBuffer(packed, 0, words.buffer as ArrayBuffer, words.byteOffset, words.byteLength);
  } else {
    head = table = device.createBuffer({ label: `${label} table`, size: Math.max(16, Math.ceil(copy.table.byteLength / 16) * 16), usage });
    device.queue.writeBuffer(table, 0, copy.table.buffer as ArrayBuffer, copy.table.byteOffset, copy.table.byteLength);
  }
  const dataChunks = pieces.map((piece, c) => {
    const buffer = device.createBuffer({ label: `${label} data ${c}/${chunks}`, size: Math.max(16, Math.ceil(piece.byteLength / 16) * 16), usage });
    if (piece.byteLength) device.queue.writeBuffer(buffer, 0, piece.buffer as ArrayBuffer, piece.byteOffset, piece.byteLength);
    return buffer;
  });
  const textures = copy.textures ? uploadSceneTextures(device, copy.textures, label, o.mipGenerator, o.copySrc, o.textureAnisotropy) : undefined;
  return {
    packing,
    ...(table ? { table } : {}),
    ...(packed ? { packed } : {}),
    dataChunks,
    envSampler: copy.envSampler,
    storageBytes: head.size + dataChunks.reduce((sum, b) => sum + b.size, 0),
    layout: copy.layout,
    byteLength: o.byteLength,
    ...(textures ? { textures } : {}),
    ...(copy.texturedEmitterCount > 0 ? { texturedEmitters: true } : {}),
    destroy() {
      head.destroy();
      dataChunks.forEach((b) => b.destroy());
      destroySceneTextures(textures);
    },
  };
}

/**
 * Rewrites a scene copy into the buffers of an earlier upload when it fits (a rebuilt copy after instances moved or the lights changed: P1.4b has no
 * incremental update yet). Returns false, writing nothing, when the new copy needs bigger buffers or the texture layout changed: upload again then.
 * `split` writes the table and the data in place; `packed` rewrites the whole buffer (the data region moves when the table's length changes, and the
 * header's `dataBase` says where it is). The texture arrays are not touched. Needs `COPY_DST` (always set by `uploadSceneCopy`).
 */
export function writeSceneCopy(device: GPUDevice, buffers: SceneCopyBuffers, copy: SceneCopy): boolean {
  if (buffers.packing === 'shared') throw new Error("writeSceneCopy: a 'shared' scene copy lives in the shared buffer: use its `writeScene(device, copy)` (rtPackShared)");
  if (buffers.dataChunks) {
    // Chunked data: the table region is rewritten in place, every chunk too; a copy whose data needs more chunks than uploaded (or more bytes in one) needs a new upload (and a new kernel: K is in the packing).
    const { base, chunks, chunkWordsLog2 } = parseScenePacking(buffers.packing);
    if (copy.data.length > chunks * 2 ** chunkWordsLog2) return false;
    const pieces = chunkSceneData(copy.data, chunks, chunkWordsLog2);
    const uploaded = buffers.dataChunks;
    if (pieces.some((piece, c) => (uploaded[c] as GPUBuffer).size < Math.max(16, Math.ceil(piece.byteLength / 16) * 16))) return false;
    if (base === 'packed') {
      const head = buffers.packed as GPUBuffer;
      if (head.size < Math.max(16, packedSceneCopyBytes(copy, { dataInline: false }))) return false;
      const words = packSceneCopy(copy, { dataInline: false }).words;
      device.queue.writeBuffer(head, 0, words.buffer as ArrayBuffer, words.byteOffset, words.byteLength);
    } else {
      const head = buffers.table as GPUBuffer;
      if (head.size < Math.max(16, copy.table.byteLength)) return false;
      device.queue.writeBuffer(head, 0, copy.table.buffer as ArrayBuffer, copy.table.byteOffset, copy.table.byteLength);
    }
    pieces.forEach((piece, c) => {
      if (piece.byteLength) device.queue.writeBuffer(uploaded[c] as GPUBuffer, 0, piece.buffer as ArrayBuffer, piece.byteOffset, piece.byteLength);
    });
    return true;
  }
  if (buffers.packing === 'packed') {
    const packed = buffers.packed as GPUBuffer;
    if (packed.size < Math.max(16, packedSceneCopyBytes(copy))) return false;
    const words = packSceneCopy(copy).words;
    device.queue.writeBuffer(packed, 0, words.buffer as ArrayBuffer, words.byteOffset, words.byteLength);
    return true;
  }
  const table = buffers.table as GPUBuffer;
  const data = buffers.data as GPUBuffer;
  if (table.size < Math.max(16, copy.table.byteLength) || data.size < Math.max(16, copy.data.byteLength)) return false;
  device.queue.writeBuffer(table, 0, copy.table.buffer as ArrayBuffer, copy.table.byteOffset, copy.table.byteLength);
  if (copy.data.byteLength) device.queue.writeBuffer(data, 0, copy.data.buffer as ArrayBuffer, copy.data.byteOffset, copy.data.byteLength);
  return true;
}

/**
 * Uploads an update (`updateSceneCopy` / `updateSceneCopyInstances`, scene-update.ts) into the buffers of an earlier upload: one `writeBuffer` per
 * changed run of table words (instance transforms, material records, light records, header words) and, after the rebuild path, per changed run of data
 * words (the light maps and what follows them; the indices and vertices never change). Works for every packing: `split` (table / data buffers),
 * `packed` (header + table + data in one buffer: its 16-byte header is rewritten when the data length changed, and a table that changed length moves the data
 * region, so that case rewrites the whole buffer), and chunked data (each run is cut at the chunk boundaries). `copy` must be the object that was updated, and
 * `buffers` an upload of the copy before the update (or after a previous `writeSceneCopyUpdate`).
 * Returns false, writing nothing, when the new copy needs more room than the buffers have (the light set grew past the uploaded size) or the texture arrays
 * were rebuilt: upload the copy again (`uploadSceneCopy`) then. Bytes past the new end of a buffer that shrank are stale and never read.
 */
export function writeSceneCopyUpdate(device: GPUDevice, buffers: SceneCopyBuffers, copy: SceneCopy, update: SceneCopyUpdate): boolean {
  if (buffers.packing === 'shared') throw new Error("writeSceneCopyUpdate: a 'shared' scene copy lives in the shared buffer: use its `writeScene(device, copy)` (rtPackShared)");
  if (update.texturesChanged) return false;
  const isPacked = scenePackingIsPacked(buffers.packing);
  const chunked = !!buffers.dataChunks;
  const { chunks, chunkWordsLog2 } = parseScenePacking(buffers.packing);
  const head = (isPacked ? buffers.packed : buffers.table) as GPUBuffer;
  const tableBase = isPacked ? PACKED_TABLE_BASE_VEC4S * 16 : 0;
  const resized = update.tableResized || update.dataResized;
  if (resized) {
    // Room first, so a refusal writes nothing.
    if (isPacked && !chunked && update.tableResized) return writeSceneCopy(device, buffers, copy); // the data region moved: rewrite the whole buffer
    if (head.size < (isPacked ? packedSceneCopyBytes(copy, { dataInline: !chunked }) : Math.max(16, copy.table.byteLength))) return false;
    if (chunked) {
      if (copy.data.length > chunks * 2 ** chunkWordsLog2) return false;
      const pieces = chunkSceneData(copy.data, chunks, chunkWordsLog2);
      if (pieces.some((piece, c) => ((buffers.dataChunks as readonly GPUBuffer[])[c] as GPUBuffer).size < Math.max(16, Math.ceil(piece.byteLength / 16) * 16))) return false;
    } else if (!isPacked && (buffers.data as GPUBuffer).size < Math.max(16, copy.data.byteLength)) return false;
  }
  for (const [start, end] of update.tableRanges) {
    device.queue.writeBuffer(head, tableBase + start * 4, copy.table.buffer as ArrayBuffer, copy.table.byteOffset + start * 4, (end - start) * 4);
  }
  if (isPacked && resized) {
    // The header holds the data base, data length and total, which move with a resized table or data.
    const dataBase = PACKED_TABLE_BASE_VEC4S + copy.table.length / 4;
    const words = new Uint32Array(4);
    words[PACKED_HEADER.dataBase] = dataBase;
    words[PACKED_HEADER.tableBase] = PACKED_TABLE_BASE_VEC4S;
    words[PACKED_HEADER.dataWords] = copy.data.length;
    words[PACKED_HEADER.totalVec4s] = dataBase + (chunked ? 0 : Math.ceil(copy.data.length / 4));
    device.queue.writeBuffer(head, 0, words.buffer as ArrayBuffer, 0, 16);
  }
  const dataSource = (start: number, end: number) => [copy.data.buffer as ArrayBuffer, copy.data.byteOffset + start * 4, (end - start) * 4] as const;
  for (const [start, end] of update.dataRanges) {
    if (chunked) {
      const size = 2 ** chunkWordsLog2;
      for (let at = start; at < end; ) {
        const c = Math.floor(at / size);
        const stop = Math.min(end, (c + 1) * size);
        const [buffer, offset, bytes] = dataSource(at, stop);
        device.queue.writeBuffer((buffers.dataChunks as readonly GPUBuffer[])[c] as GPUBuffer, (at - c * size) * 4, buffer, offset, bytes);
        at = stop;
      }
    } else if (isPacked) {
      const [buffer, offset, bytes] = dataSource(start, end);
      device.queue.writeBuffer(head, (PACKED_TABLE_BASE_VEC4S + copy.table.length / 4) * 16 + start * 4, buffer, offset, bytes);
    } else {
      const [buffer, offset, bytes] = dataSource(start, end);
      device.queue.writeBuffer(buffers.data as GPUBuffer, start * 4, buffer, offset, bytes);
    }
  }
  return true;
}

/**
 * Creates one texture array per bucket (`rgba8unorm-srgb` for colour, `rgba8unorm` for data, every mip level written from the CPU
 * chain, or levels 1+ generated here by the default `rtMipGenerator` when the textures were built with `mips: 'gpu'`) with a trilinear sampler whose address mode is the bucket's wrap. Fails clearly when a limit is exceeded.
 */
function destroySceneTextures(textures: SceneTextureBuffers | undefined): void {
  textures?.textures.forEach((t) => t.destroy());
  textures?.table?.destroy();
}

/** Chrome's table cap (no adapter limit yet; gpuweb proposals/bindless.md). */
export const RT_RESOURCE_TABLE_MAX = 65536;

export function uploadSceneTextures(device: GPUDevice, textures: SceneTextures, label = 'rt scene', mipGenerator?: RtMipGenerator, copySrc = false, maxAnisotropy = 1): SceneTextureBuffers {
  const generator = mipGenerator ?? (textures.gpuMips ? rtMipGenerator(device) : undefined);
  const { limits } = device;
  const encoder = generator ? device.createCommandEncoder({ label: `${label} mips` }) : null;
  const count = textures.buckets.length;
  const useTable = textures.binding === 'table';
  // P1.4c2c: native sizes are one plain 2D texture per slot (a `texture_2d` in the kernel), not 1-layer arrays.
  const native = useTable && textures.tableSizes === 'native';
  const dimension: GPUTextureViewDimension = native ? '2d' : '2d-array';
  if (useTable) {
    if (typeof (device as unknown as { createResourceTable?: unknown }).createResourceTable !== 'function') throw new Error(`${label}: textures built with binding 'table' need a device created with the resource-table feature (requestDeviceForCaps requests it when the adapter has it)`);
    if (2 * count > RT_RESOURCE_TABLE_MAX) throw new RangeError(`${label}: ${count} texture arrays need ${2 * count} resource-table entries, over ${RT_RESOURCE_TABLE_MAX}`);
  } else if (count > limits.maxSampledTexturesPerShaderStage || count > limits.maxSamplersPerShaderStage) throw new RangeError(`${label}: ${count} texture arrays exceed the device's limits (${limits.maxSampledTexturesPerShaderStage} sampled textures, ${limits.maxSamplersPerShaderStage} samplers per stage)`);
  const gpuTextures: GPUTexture[] = [];
  const views: GPUTextureView[] = [];
  const samplers: GPUSampler[] = [];
  textures.buckets.forEach((bucket, index) => {
    if (bucket.width > limits.maxTextureDimension2D || bucket.height > limits.maxTextureDimension2D || bucket.layers > limits.maxTextureArrayLayers) {
      throw new RangeError(`${label}: texture array ${index} (${bucket.width}x${bucket.height}x${bucket.layers}) exceeds the device's texture limits (${limits.maxTextureDimension2D}, ${limits.maxTextureArrayLayers} layers)`);
    }
    const texture = device.createTexture({
      label: `${label} textures ${index} ${bucket.width}x${bucket.height}x${bucket.layers} ${bucket.colorSpace} ${bucket.wrap}`,
      size: [bucket.width, bucket.height, bucket.layers],
      mipLevelCount: bucket.mipLevels,
      format: bucket.colorSpace === 'srgb' ? 'rgba8unorm-srgb' : 'rgba8unorm',
      // A mip generator writes levels 1+ with compute (storage texture, unorm only) or render passes (sRGB cannot be a storage texture).
      usage: TEXTURE_BINDING | TEXTURE_COPY_DST | (copySrc ? 0x1 : 0) | (generator && bucket.mipLevels > 1 ? (bucket.colorSpace === 'srgb' ? TEXTURE_RENDER : TEXTURE_STORAGE | TEXTURE_RENDER) : 0),
    });
    bucket.mips.forEach((mip, level) => {
      const w = Math.max(1, bucket.width >> level);
      const h = Math.max(1, bucket.height >> level);
      device.queue.writeTexture({ texture, mipLevel: level }, mip as Uint8Array<ArrayBuffer>, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, bucket.layers]);
    });
    if (encoder && bucket.mipLevels > 1) {
      // Power-of-two chains keep the exact call of the bucket path (bit-identical mips); an odd step needs area weights to match the CPU chain.
      if (native && mipChainHasOddStep(bucket.width, bucket.height)) (generator as RtMipGenerator).encode(encoder, texture, { oddSizes: 'box' });
      else (generator as RtMipGenerator).encode(encoder, texture);
    }
    gpuTextures.push(texture);
    views.push(texture.createView({ dimension }));
    const address = ADDRESS_MODE[bucket.wrap];
    samplers.push(device.createSampler({ label: `${label} sampler ${index}`, magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: address, addressModeV: address, ...(maxAnisotropy > 1 ? { maxAnisotropy: Math.min(16, Math.floor(maxAnisotropy)) } : {}), lodMinClamp: 0, lodMaxClamp: Math.max(0, bucket.mipLevels - 1) }));
  });
  if (encoder) {
    device.queue.submit([encoder.finish()]);
    if (generator?.release) for (const texture of gpuTextures) generator.release(texture);
  }
  const layout: TextureLayout = textureLayoutOf(textures);
  if (!useTable) return { textures: gpuTextures, views, samplers, layout, byteLength: textures.byteLength };
  const table = (device as unknown as { createResourceTable(d: { label?: string; size: number }): RtResourceTable }).createResourceTable({ label: `${label} textures`, size: textureTableSize(layout) });
  // Order is the WGSL's contract: view i at index i, sampler i at index count + i. A fresh table hands out 0, 1, 2, ...; check rather than assume.
  // Dawn (Chrome 157, D3D12 and Vulkan) refuses a view whose usages are not EXACTLY TEXTURE_BINDING, and the refusal is an uncaptured validation
  // error: insert() still returns the index, the slot stays empty and getResource() reads the default (black) texture. GPU mips (D34) add
  // RENDER_ATTACHMENT / STORAGE_BINDING and `copySrc` adds COPY_SRC, so the table gets views restricted to sampling (V-row in DIVERGES).
  const tableViews = gpuTextures.map((texture) => texture.createView({ dimension, usage: TEXTURE_BINDING }));
  [...tableViews, ...samplers].forEach((resource, i) => {
    const index = table.insert(resource);
    if (index !== i) throw new Error(`${label}: resource table put entry ${i} at index ${index}`);
  });
  return { textures: gpuTextures, views, samplers, layout, byteLength: textures.byteLength, table };
}

export function rtSceneCopyBindGroupEntries(buffers: SceneCopyBuffers, firstBinding = 0): GPUBindGroupEntry[] {
  const head = scenePackingIsPacked(buffers.packing) ? (buffers.packed as GPUBuffer) : (buffers.table as GPUBuffer);
  const list = buffers.packing === 'shared' ? [] : buffers.dataChunks ? [head, ...buffers.dataChunks] : buffers.packing === 'packed' ? [head] : [head, buffers.data as GPUBuffer];
  const entries: GPUBindGroupEntry[] = list.map((buffer, i) => ({ binding: firstBinding + i, resource: { buffer } }));
  const t = buffers.textures;
  if (t && !t.table) {
    // Textures after the buffer bindings (2, or 1 packed), then one sampler per texture (the same order as the WGSL declarations).
    const next = firstBinding + list.length;
    t.views.forEach((view, i) => entries.push({ binding: next + i, resource: view }));
    t.samplers.forEach((sampler, i) => entries.push({ binding: next + t.views.length + i, resource: sampler }));
  }
  return entries;
}

/** P1.4c5: the uploaded textures' layout says whether the scene copy has the extension texture table (kernels check it in `setScene`). */
function withExtFlag(textures: SceneTextureBuffers, layout: TextureLayout | null): SceneTextureBuffers {
  if (layout?.ext) Object.assign(textures.layout, { ext: true });
  return textures;
}

/** Layout entries of the scene copy's bindings: table, data (one binding when `packing` is 'packed'), then (when `textures` is given, `arrays` binding) the texture arrays and their samplers. A `table` layout adds none: the pipeline layout needs `usesResourceTable` instead (`rtUsesResourceTable`). */
export function rtSceneCopyLayoutEntries(firstBinding = 0, textures?: TextureLayout | null, packing: SceneCopyBinding = DEFAULT_SCENE_PACKING): GPUBindGroupLayoutEntry[] {
  const count = sceneCopyStorageBuffers(packing);
  const entries: GPUBindGroupLayoutEntry[] = Array.from({ length: count }, (_, i) => ({ binding: firstBinding + i, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }));
  if (textures && textures.binding !== 'table') {
    const n = textures.buckets.length;
    for (let i = 0; i < n; i++) entries.push({ binding: firstBinding + count + i, visibility: COMPUTE, texture: { sampleType: 'float', viewDimension: '2d-array' } });
    for (let i = 0; i < n; i++) entries.push({ binding: firstBinding + count + n + i, visibility: COMPUTE, sampler: { type: 'filtering' } });
  }
  return entries;
}

/** The texture storage of a layout for kernel / scene-copy agreement checks: `arrays`, `table` (buckets) or `table-native` (P1.4c2c). */
export function rtTextureStorage(textures: TextureLayout | null | undefined): 'arrays' | 'table' | 'table-native' {
  return textures?.binding === 'table' ? (textures.tableSizes === 'native' ? 'table-native' : 'table') : 'arrays';
}

/** True when a kernel built for this texture layout reads a resource table: its pipeline layout needs `usesResourceTable: true`. */
export function rtUsesResourceTable(textures: TextureLayout | null | undefined): boolean {
  return textures?.binding === 'table';
}
