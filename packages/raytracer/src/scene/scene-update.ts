/**
 * Instance-only scene-copy update (P1.5a, part of P1.4b): move instances without rebuilding the copy.
 *
 * What a transform change touches in a scene copy, and nothing else:
 *  - the transform words of the instance's 8-vec4u record (object-to-world and normal matrix; `packInstanceTransform`, the same
 *    writer `buildSurfaceTable` uses);
 *  - the scene bounds (a union of per-instance boxes, kept in `SceneCopy.instanceState`), which sets the sun's and the environment's
 *    power (bounding-sphere radius) and the header's `sceneRadius`;
 *  - the light table when an emissive instance moved (its world-space triangle records) or the radius moved a power the selection
 *    weights read: the alias table (pmf, probability, alias of every light) and the header's `totalPower`;
 *  - the fingerprint.
 * The data buffer (indices, vertices, light maps, environment map) never changes, which is why this is cheap: Sponza's data is 21 MiB,
 * its table a few KiB.
 *
 * The result equals `buildSceneCopy` of the moved scene word for word (`scene-update.test.ts`, both packings). Anything that would
 * change the SHAPE of the copy is refused with a clear error instead of producing a different layout: a changed mesh, an unknown or
 * added instance, or a set of emissive triangles that differs (a hidden emissive instance shown or hidden again, a triangle that became
 * degenerate or stopped being degenerate). Those need `buildSceneCopy` + `writeSceneCopy`.
 */
import { LIGHT_RECORD_VEC4S, SCENE_HEADER, SCENE_HEADER_VEC4S, SCENE_NONE, TEXTURE_SLOT_NONE } from './constants.ts';
import { SURFACE_TABLE } from '../trace/constants.ts';
import { packInstanceTransform } from '../trace/surface-table.ts';
import { buildAliasTable, buildTriangleLights, environmentPower, lightSelectionWeights, packLight, sunPower, triangleMaterialOf, type RtEnvironmentLight, type RtLight, type RtSunLight } from './lights.ts';
import { boundsOfBoxes, instanceBox, sceneCopyFingerprint, type SceneCopy, type SceneCopyInstance, type SceneCopyMesh } from './scene-copy.ts';
import { f32Bits } from './material.ts';

export interface SceneCopyInstanceUpdateInput {
  /** The meshes `buildSceneCopy` was given (positions are read for the bounds, and for the triangles of an emissive instance). */
  meshes: readonly SceneCopyMesh[];
  /** The instance list in its NEW state (any order; it need not list every instance, only the changed ones are read). */
  instances: readonly SceneCopyInstance[];
  /** `instanceIndex` of every instance whose `objectToWorld` or `visible` changed. Listing an unchanged instance is harmless. */
  changed: readonly number[];
}

export interface SceneCopyInstanceUpdateOptions {
  /** Recompute `copy.fingerprint` (a hash over the whole data buffer, ~linear in the scene size). Default true; false leaves the OLD fingerprint in place (then it no longer names the content). */
  fingerprint?: boolean;
}

/** Half-open ranges of 32-bit words of `copy.table` that were rewritten, merged and sorted. */
export interface SceneCopyUpdate {
  tableRanges: Array<[start: number, end: number]>;
  /** What moved, for logging and tests. */
  stats: { instances: number; emissiveInstances: number; lightsRewritten: number; boundsChanged: boolean; aliasChanged: boolean };
}

function mergeRanges(ranges: Array<[number, number]>): Array<[number, number]> {
  ranges.sort((a, b) => a[0] - b[0]);
  const out: Array<[number, number]> = [];
  for (const range of ranges) {
    const last = out[out.length - 1];
    if (last && range[0] <= last[1]) last[1] = Math.max(last[1], range[1]);
    else out.push([range[0], range[1]]);
  }
  return out;
}

/**
 * Moves instances in an existing scene copy: rewrites `copy.table` (and the light list, bounds, total power and fingerprint) IN PLACE, leaves
 * `copy.data` untouched, and returns which table words changed. Feed that to `writeSceneCopyUpdate` (gpu.ts) to upload only those words.
 * Throws, leaving the copy untouched, when the update is not an instance-only change (see the file header).
 */
export function updateSceneCopyInstances(copy: SceneCopy, input: SceneCopyInstanceUpdateInput, options: SceneCopyInstanceUpdateOptions = {}): SceneCopyUpdate {
  const state = copy.instanceState;
  if (!state) throw new Error('updateSceneCopyInstances: this scene copy carries no instance state (it was not made by buildSceneCopy)');
  const byIndex = new Map<number, SceneCopyInstance>();
  for (const instance of input.instances) byIndex.set(instance.instanceIndex, instance);
  const changed = [...new Set(input.changed)];

  // Validate and compute everything first; write only when nothing can throw any more.
  interface Planned {
    instance: SceneCopyInstance;
    visible: boolean;
    box: Float64Array | null;
    lights: ReturnType<typeof buildTriangleLights>['lights'] | null;
  }
  const planned = new Map<number, Planned>();
  for (const index of changed) {
    const instance = byIndex.get(index);
    const entry = state.instances.get(index);
    if (!entry) throw new RangeError(`updateSceneCopyInstances: instance ${index} is not in the scene copy (adding or removing instances needs buildSceneCopy)`);
    if (!instance) throw new RangeError(`updateSceneCopyInstances: instance ${index} is listed as changed but is missing from \`instances\``);
    if (instance.meshIndex !== entry.meshIndex) throw new RangeError(`updateSceneCopyInstances: instance ${index} changed mesh (${entry.meshIndex} -> ${instance.meshIndex}); that needs buildSceneCopy`);
    const mesh = input.meshes[instance.meshIndex] as SceneCopyMesh;
    const visible = instance.visible !== false;
    // Emitters: only an instance with at least one constant-emission triangle can carry lights; others skip the triangle loop after the first scan.
    if (entry.emitterCandidate === undefined) {
      entry.emitterCandidate = false;
      const triangles = Math.floor((mesh.indices ? mesh.indices.length : mesh.positions.length / 3) / 3);
      for (let t = 0; t < triangles && !entry.emitterCandidate; t++) {
        const id = triangleMaterialOf(mesh, instance, t);
        const material = id < copy.materials.length ? copy.materials[id] : undefined;
        if (material && material.emissionLuminance > 0 && material.emissionTexture === TEXTURE_SLOT_NONE) entry.emitterCandidate = true;
      }
    }
    let lights: Planned['lights'] = null;
    if (entry.emitterCandidate) {
      const built = buildTriangleLights(input.meshes, [instance], copy.materials, { dedupe: state.dedupeEmitters });
      const per = built.perInstance[0]!;
      const same = per.triangles.length === entry.triangles.length && per.triangles.every((t, k) => t === entry.triangles[k]) && per.duplicates.length === entry.duplicates.length;
      if (!same) throw new RangeError(`updateSceneCopyInstances: the emissive triangles of instance ${index} changed (${entry.triangles.length} -> ${per.triangles.length}: shown/hidden, or a triangle became degenerate); that needs buildSceneCopy`);
      lights = built.lights;
    }
    planned.set(index, { instance, visible, box: visible ? instanceBox(mesh, instance) : null, lights });
  }

  const ranges: Array<[number, number]> = [];
  let lightsRewritten = 0;
  let emissiveInstances = 0;
  let emittersMoved = false;
  for (const [index, plan] of planned) {
    const entry = state.instances.get(index)!;
    const record = (SCENE_HEADER_VEC4S + index * SURFACE_TABLE.INSTANCE_VEC4S) * 4;
    packInstanceTransform(copy.table, record, plan.instance.objectToWorld);
    ranges.push([record, record + SURFACE_TABLE.INSTANCE_META * 4]); // the transform rows; the meta vec4 (mesh, valid, light mode) is unchanged
    entry.visible = plan.visible;
    entry.box = plan.box;
    if (plan.lights && plan.lights.length > 0) {
      plan.lights.forEach((light, k) => (copy.lights[entry.firstLight + k] = light));
      emittersMoved = true;
      emissiveInstances++;
    }
  }

  // Bounds, then everything the radius feeds.
  const oldRadius = copy.bounds.radius;
  const bounds = boundsOfBoxes([...state.instances.values()].map((e) => e.box));
  copy.bounds = bounds;
  const boundsChanged = bounds.radius !== oldRadius;
  const hasInfinite = copy.sunLight !== 0xffffffff || copy.environmentLight !== SCENE_NONE;
  const radiusFeedsPower = boundsChanged && hasInfinite;
  let aliasChanged = false;
  const header = (word: number, value: number) => {
    if ((copy.table[word] as number) !== value >>> 0) {
      copy.table[word] = value >>> 0;
      ranges.push([word, word + 1]);
    }
  };
  if (emittersMoved || radiusFeedsPower) {
    if (copy.sunLight !== SCENE_NONE) {
      const sun = copy.lights[copy.sunLight] as RtSunLight;
      sun.power = sunPower(sun.irradiance, bounds.radius, state.sunPowerScale);
    }
    if (copy.environmentLight !== SCENE_NONE) {
      const env = copy.lights[copy.environmentLight] as RtEnvironmentLight;
      env.power = environmentPower(env.radiance, env.scale, bounds.radius, state.envPowerScale);
    }
    const alias = buildAliasTable(lightSelectionWeights(copy.lights, state.lightSelection));
    copy.totalPower = copy.lights.reduce((sum: number, l: RtLight) => sum + l.power, 0);
    const old = copy.alias;
    // Rewrite a record when its light was replaced or its alias entry moved (a record holds pmf, probability, alias and the light itself).
    const rewrite = new Uint8Array(copy.lights.length);
    for (const [index, plan] of planned) {
      const entry = state.instances.get(index)!;
      if (plan.lights) for (let k = 0; k < plan.lights.length; k++) rewrite[entry.firstLight + k] = 1;
    }
    for (let i = 0; i < copy.lights.length; i++) {
      if (old.pmf[i] !== alias.pmf[i] || old.prob[i] !== alias.prob[i] || old.alias[i] !== alias.alias[i]) {
        rewrite[i] = 1;
        aliasChanged = true;
      }
    }
    copy.alias = alias;
    const first = copy.sections.lights * 4;
    for (let i = 0; i < copy.lights.length; i++) {
      if (!rewrite[i]) continue;
      const at = first + i * LIGHT_RECORD_VEC4S * 4;
      packLight(copy.lights[i] as RtLight, alias.pmf[i] as number, alias.prob[i] as number, alias.alias[i] as number, copy.table, at);
      ranges.push([at, at + LIGHT_RECORD_VEC4S * 4]);
      lightsRewritten++;
    }
    header(SCENE_HEADER.totalPower, f32Bits(copy.totalPower));
  }
  header(SCENE_HEADER.sceneRadius, f32Bits(bounds.radius));
  if (options.fingerprint !== false) copy.fingerprint = sceneCopyFingerprint(copy.table, copy.data, copy.textures);
  return { tableRanges: mergeRanges(ranges), stats: { instances: planned.size, emissiveInstances, lightsRewritten, boundsChanged, aliasChanged } };
}
