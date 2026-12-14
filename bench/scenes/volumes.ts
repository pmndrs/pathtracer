/**
 * Bench scene media -> the path tracer's `PtVolumeOptions` (P5). Browser-safe (no node imports); the grid of a `grid` medium is the scene's own array.
 *
 * A medium's coefficients are pbrt's: `sigmaA`, `sigmaS` per metre times `scale`. A `grid` medium lives in the object space of the (single) mesh that has it as its
 * `interior`; its density is looked up through that mesh's transform. Several grid media per scene (P5.v11): each reads its own density grid (`grid.gridIndex` in scene order);
 * they need `gridLayout: 'atlas'` (one atlas holds them all), and the adapter refuses them with the other grid formats / sources for now.
 */
import { gridWorldToIndex, ptDetectCameraMedium, ptDetectCameraMediumStack, ptMediumFrom, ptPhaseLobes, type PtMedium, type PtMaterialVolume, type PtVolumeOptions } from '@pmndrs/pathtracer';
import type { DescSceneCopyInput } from './to-scene-copy.ts';
import type { SceneDesc } from './schema.ts';
import { meshToWorld } from './geometry.ts';

export interface SceneVolumes {
  options: PtVolumeOptions;
  /** The density texture (x fastest) of the scene's first grid medium (`grids[0]`). */
  grid?: { resolution: readonly [number, number, number]; density: Float32Array };
  /** P5.v11: the density grids of the scene's grid media in order (entry g is `grid.gridIndex` g when there is more than one; one entry otherwise). */
  grids?: { resolution: readonly [number, number, number]; density: Float32Array }[];
}

export function sceneHasMedia(scene: SceneDesc): boolean {
  return Object.keys(scene.media ?? {}).length > 0 || scene.meshes.some((m) => m.medium) || scene.cameraMedium !== undefined;
}

/** The `densityFile` paths of the scene's grid media (relative to bench/assets): the page fetches them before `sceneVolumes`. */
export function sceneDensityFiles(scene: SceneDesc): string[] {
  return Object.values(scene.media ?? {}).flatMap((m) => (m.type === 'grid' && m.densityFile ? [m.densityFile] : []));
}

/** `mediumStack` (V6.2): nested / overlapping media through the medium stack; `cameraStack` is then every medium containing the camera, outermost first. */
export function sceneVolumes(scene: SceneDesc, input: Pick<DescSceneCopyInput, 'materialVolumes'>, files: ReadonlyMap<string, Float32Array> = new Map(), opts: { mediumStack?: boolean } = {}): SceneVolumes | null {
  if (!sceneHasMedia(scene)) return null;
  const names = Object.keys(scene.media ?? {});
  const grids: NonNullable<SceneVolumes['grids']> = [];
  const media: PtMedium[] = names.map((name) => {
    const d = (scene.media as NonNullable<SceneDesc['media']>)[name]!;
    const lobes = d.phase ? ptPhaseLobes(d.phase) : undefined;
    const g = lobes ? lobes.gA : (d.g ?? 0);
    const withLobes = (m: PtMedium): PtMedium => ({ ...m, ...(lobes ? { lobes } : {}), ...(d.Le && (d.Le[0] > 0 || d.Le[1] > 0 || d.Le[2] > 0) ? { emission: [d.Le[0], d.Le[1], d.Le[2]] as [number, number, number] } : {}) });
    if (d.type === 'homogeneous') return withLobes(ptMediumFrom(d.sigmaA, d.sigmaS, g, d.scale ?? 1));
    if (d.type === 'height') return withLobes(ptMediumFrom(d.sigmaA, d.sigmaS, g, d.scale ?? 1, undefined, { y0: d.y0, H: d.H }));
    const owners = scene.meshes.filter((m) => m.medium?.interior === name);
    if (owners.length !== 1) throw new RangeError(`scene '${scene.name}': grid medium '${name}' must be the interior of exactly one mesh (found ${owners.length}): its transform places the grid`);
    const loaded = d.densityFile ? files.get(d.densityFile) : undefined;
    if (d.densityFile && !loaded) throw new RangeError(`scene '${scene.name}': grid medium '${name}' needs its density file '${d.densityFile}' (run the generator, then pass it in \`files\`)`);
    if (!d.densityFile && !d.density) throw new RangeError(`scene '${scene.name}': grid medium '${name}' has neither density nor densityFile`);
    const density = loaded ?? Float32Array.from(d.density as ArrayLike<number>);
    const [nx, ny, nz] = d.resolution;
    if (density.length !== nx * ny * nz) throw new RangeError(`scene '${scene.name}': grid medium '${name}' has ${density.length} values for ${nx} x ${ny} x ${nz}`);
    let max = 0;
    for (const v of density) max = Math.max(max, v);
    grids.push({ resolution: d.resolution, density });
    return withLobes(ptMediumFrom(d.sigmaA, d.sigmaS, g, d.scale ?? 1, { resolution: d.resolution, worldToIndex: gridWorldToIndex(d.resolution, d.bounds, owners[0]!.transform), densityMax: max, ...(grids.length > 1 ? { gridIndex: grids.length - 1 } : {}) }));
  });
  // the first grid medium has no explicit gridIndex (0 is the default); the later ones carry their own
  const grid = grids[0];
  const materials: PtMaterialVolume[] = input.materialVolumes.map((m) => ({ ...m }));
  let cam = scene.cameraMedium ? names.indexOf(scene.cameraMedium) + 1 : 0;
  if (scene.cameraMedium && cam === 0) throw new RangeError(`scene '${scene.name}': unknown cameraMedium '${scene.cameraMedium}'`);
  if (scene.cameraMedium === undefined) cam = detectCameraMedium(scene, names); // V3.3: an explicit `cameraMedium` stays authoritative
  const stack = opts.mediumStack ? (scene.cameraMedium === undefined ? detectCameraStack(scene, names) : cam ? [cam] : []) : undefined;
  return { options: { media, materials, ...(cam ? { cameraMedium: cam } : {}), ...(stack ? { mediumStack: true, cameraStack: stack } : {}) }, ...(grid ? { grid, grids } : {}) };
}

/**
 * V3.3: the medium the camera starts in when the scene does not say: the innermost medium boundary mesh (a mesh with `medium.interior`; closed, outward wound) that
 * contains the camera position (`ptDetectCameraMedium`: winding number, nesting by smallest bounding box). 0 = vacuum. File meshes are skipped (loaded by the caller).
 */
/** V6.2: every medium boundary mesh that contains the camera, outermost first (`ptDetectCameraMediumStack`). */
export function detectCameraStack(scene: SceneDesc, names: readonly string[]): number[] {
  const boundaries = scene.meshes.flatMap((m) => {
    const id = m.medium?.interior ? names.indexOf(m.medium.interior) + 1 : 0;
    if (id === 0 || m.geometry.type === 'file') return [];
    const tri = meshToWorld(m);
    return [{ medium: id, positions: tri.positions, indices: tri.indices }];
  });
  const c = scene.camera;
  return ptDetectCameraMediumStack([c.position[0], c.position[1], c.position[2]], boundaries);
}

export function detectCameraMedium(scene: SceneDesc, names: readonly string[]): number {
  const boundaries = scene.meshes.flatMap((m) => {
    const id = m.medium?.interior ? names.indexOf(m.medium.interior) + 1 : 0;
    if (id === 0 || m.geometry.type === 'file') return [];
    const tri = meshToWorld(m);
    return [{ medium: id, positions: tri.positions, indices: tri.indices }];
  });
  if (boundaries.length === 0) return 0;
  const c = scene.camera;
  return ptDetectCameraMedium([c.position[0], c.position[1], c.position[2]], boundaries);
}
