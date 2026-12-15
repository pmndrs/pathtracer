/**
 * `buildGpuScene`: a `SceneCopyInput` (from `loadGltf` or your own meshes) -> everything a kernel binds: the bvh trace buffers and the
 * uploaded scene copy, with the formats the kernel must be compiled for. The two-step form (bvh `buildTraceScene` + `uploadTraceScene`,
 * `buildSceneCopy` + `uploadSceneCopy`) stays available for callers that rebuild one half alone.
 *
 * Every instance is static and merged into one tree (bvh `mergeStaticInstances`), the scene copy stores vertex positions (`rtSurface`
 * computes hit positions from barycentrics, the path tracer's default), and the trees are built on the CPU.
 */
import { buildTraceScene, createMeshBvhBuilder, uploadTraceScene } from '@pmndrs/bvh';
import type { NodeFormat, TraceSceneBuffers } from '@pmndrs/bvh';
import { rtAssertTraceScene } from '../trace/validate.ts';
import type { RtTraceValidateOptions } from '../trace/validate.ts';
import { RT_DEFAULT_NODE_FORMAT, rtSceneStorageBuffers, sceneFormatOf } from '../trace/modules.ts';
import { DEFAULT_WALK_PACKING, rtPackShared, rtPackWalk, type RtPackedWalk, type RtSharedBuffer, type WalkPacking } from '../trace/walk-packing.ts';
import type { ResolvedSceneFormat } from '../trace/modules.ts';
import { chooseSceneCopyPacking, uploadSceneCopy } from './gpu.ts';
import type { ChooseScenePackingOptions, RtMipGenerator, SceneCopyBuffers } from './gpu.ts';
import { buildSceneCopy } from './scene-copy.ts';
import type { SceneCopy, SceneCopyInput } from './scene-copy.ts';
import type { SceneCopyBinding, SceneCopyPacking } from './constants.ts';
import { rtSceneBindGroupEntries } from '../trace/batch.ts';

export interface GpuSceneOptions {
  /** Buffer labels. Default `'scene'`. */
  label?: string;
  /** bvh node format: `quantized` (default), `f32`, or the experimental wide `bvh4` / `cwbvh8`. Kernels must be compiled for it (`format`). */
  nodeFormat?: NodeFormat;
  /** Scene copy binding (`DEFAULT_SCENE_PACKING` when omitted). Kernels must be compiled with the same `scenePacking`. */
  packing?: SceneCopyPacking;
  /**
   * `'split'` (default): the walk binds bvh's three buffers (four with indexed leaves). `'packed'` (issue #36): also makes ONE packed walk buffer
   * (`GpuScene.walk`) for host kernels that must stay under a storage-buffer budget; compile with `walkPacking: 'packed'` and bind `rtWalkBindGroupEntries(scene)`.
   * The packed buffer is a copy (`trace` stays for the batch tracers), and must fit one storage binding: see `rtPackWalk`.
   * `'shared'` (issue #36 option 2): ONE buffer (`GpuScene.shared`) holds the walk AND the scene copy, `packing` is then `'shared'` (no scene copy buffer; only the
   * textures are uploaded separately) and a host kernel needs 1 storage buffer in all; compile with `walkPacking: 'shared'`, bind `rtWalkBindGroupEntries(scene)` at
   * the walk's slot and `rtSceneCopyBindGroupEntries(scene.buffers)` (textures only) at the scene slot. `packing` must be left out or `'packed'`. The path tracers
   * (`PtMegakernel`, `PtWavefront`) do not read it. The sum must fit one storage binding: see `rtPackShared`.
   */
  walkPacking?: WalkPacking;
  /**
   * Opt in to chunked data (P1.4e): when the scene copy does not fit one storage binding, split the data over K bindings (`chooseSceneCopyPacking`, base = `packing`'s table placement).
   * `true` = defaults; an object passes `chunkWordsLog2` / `otherStorageBuffers` / `stageLimit` / `bindingLimit`. Kernels then must be built with `scene.packing` (they are, through `ptSceneOptions`).
   * Without it a scene over the binding limit throws as before. Ignored with an explicit chunked `packing`.
   */
  chunkData?: boolean | Omit<ChooseScenePackingOptions, 'base'>;
  /** Hit positions from the triangle's vertices (default true) or from `origin + t * direction` (false: a smaller scene copy). */
  positions?: boolean;
  /**
   * Check the CPU trees (`rtAssertTraceScene`) before anything is uploaded; a bad record throws an `RtTraceValidationError` naming it, instead of
   * a dispatch that never finishes (issue #50). Off by default; one linear pass over the node and triangle buffers.
   */
  validate?: boolean | RtTraceValidateOptions;
  /** Fills texture mip levels 1+ (default: a per-device `@pmndrs/downsampler`). */
  mipGenerator?: RtMipGenerator;
}

/** What a kernel binds for one scene. Call `destroy()` when the scene is no longer drawn. */
export interface GpuScene {
  readonly input: SceneCopyInput;
  /** The CPU scene copy (layout, texture layout, bounds, light table). */
  readonly copy: SceneCopy;
  /** bvh trace buffers (`setScene(trace, buffers)` on a path tracer kernel; `rtSceneBindGroupEntries(trace)` for your own). */
  readonly trace: TraceSceneBuffers;
  /** The uploaded scene copy. */
  readonly buffers: SceneCopyBuffers;
  /** The formats a kernel walking this scene is compiled for (`format` of `PtMegakernel`, `RtBatchTracer`, `rtModuleWgsl`). */
  readonly format: ResolvedSceneFormat;
  /** `'shared'` with `walkPacking: 'shared'` (the scene copy is in `shared`), else the scene copy's packing. */
  readonly packing: SceneCopyBinding;
  /** `'packed'` / `'shared'` when the walk was packed (`walk` / `shared` is set): pass it as `walkPacking` to `rtModuleWgsl` / `rtWalkEntries`. */
  readonly walkPacking: WalkPacking;
  /** The packed walk (`walkPacking: 'packed'`), else null. */
  readonly walk: RtPackedWalk | null;
  /** The shared walk + scene copy buffer (`walkPacking: 'shared'`), else null. */
  readonly shared: RtSharedBuffer | null;
  /**
   * Storage buffers this scene adds to a host kernel's compute stage (walk + scene copy), known before any kernel is compiled; equals
   * `rtModuleStorageBuffers({ ...format, walkPacking, scene: { packing, ... } })`. An indexed-leaf scene (`format.triangleLeaves`) counts its positions binding.
   * `walk` and `copy` give the two parts.
   */
  readonly storageBuffers: { readonly walk: number; readonly copy: number; readonly total: number };
  destroy(): void;
}

/** Builds the trees and the scene copy of `input` on the CPU and uploads both. */
export async function buildGpuScene(device: GPUDevice, input: SceneCopyInput, options: GpuSceneOptions = {}): Promise<GpuScene> {
  const label = options.label ?? 'scene';
  const builder = createMeshBvhBuilder();
  let data;
  try {
    data = await buildTraceScene(
      input.meshes.map((mesh) => ({ positions: mesh.positions, indices: mesh.indices ? Uint32Array.from(mesh.indices) : null })),
      input.instances.map((instance) => ({ ...instance, static: true })),
      { build: (geometry) => builder.build(geometry), mergeStaticInstances: true, nodeFormat: options.nodeFormat ?? RT_DEFAULT_NODE_FORMAT },
    );
  } finally {
    builder.dispose();
  }
  if (options.validate) rtAssertTraceScene(data, options.validate === true ? {} : options.validate);
  const trace = uploadTraceScene(device, data, label);
  const copy = buildSceneCopy({ ...input, options: { ...input.options, surface: { ...input.options?.surface, positions: options.positions ?? true } } });
  const walkPacking = options.walkPacking ?? DEFAULT_WALK_PACKING;
  if (walkPacking === 'shared' && options.packing && options.packing !== 'packed') throw new Error(`buildGpuScene: walkPacking 'shared' puts the scene copy in the walk's buffer; packing '${options.packing}' does not apply (leave it out)`);
  const walk = walkPacking === 'packed' ? rtPackWalk(device, trace, { label }) : null;
  const shared = walkPacking === 'shared' ? rtPackShared(device, trace, copy, { label }) : null;
  const chunk = options.chunkData && walkPacking !== 'shared'
    ? chooseSceneCopyPacking(device, copy, { ...(options.chunkData === true ? {} : options.chunkData), ...(options.packing === 'split' || options.packing === 'packed' ? { base: options.packing } : {}) })
    : undefined;
  const packing = options.packing && options.packing !== 'split' && options.packing !== 'packed' ? options.packing : chunk ?? options.packing;
  const buffers = uploadSceneCopy(device, copy, { label: `${label} copy`, ...(walkPacking === 'shared' ? { packing: 'shared' as const } : packing ? { packing } : {}), ...(options.mipGenerator ? { mipGenerator: options.mipGenerator } : {}) });
  const format = sceneFormatOf({ nodeFormat: trace.nodeFormat, triangleLeaves: trace.triangleLeaves, positionLayout: trace.positionLayout });
  const total = rtSceneStorageBuffers({ format, scenePacking: buffers.packing, walkPacking });
  const copyBuffers = total - rtSceneStorageBuffers({ format, walkPacking, copy: false });
  return {
    input, copy, trace, buffers, packing: buffers.packing, walkPacking, walk, shared,
    format,
    storageBuffers: { walk: total - copyBuffers, copy: copyBuffers, total },
    destroy() {
      walk?.destroy();
      shared?.destroy();
      trace.destroy();
      buffers.destroy();
    },
  };
}

/** The walk's bind group entries for a built scene, packed, shared or split (`rtWalkEntries({ ...scene.format, walkPacking: scene.walkPacking })` is the layout). */
export function rtWalkBindGroupEntries(scene: Pick<GpuScene, 'trace' | 'walk' | 'shared'>, firstBinding = 0): GPUBindGroupEntry[] {
  if (scene.shared) return scene.shared.entries(firstBinding);
  return scene.walk ? scene.walk.entries(firstBinding) : rtSceneBindGroupEntries(scene.trace, firstBinding);
}
