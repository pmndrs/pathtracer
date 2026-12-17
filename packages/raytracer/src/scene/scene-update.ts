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
 * degenerate or stopped being degenerate). Those need `buildSceneCopy` + `writeSceneCopy`, or the general `updateSceneCopy` below.
 *
 * `updateSceneCopy` (P1.4b) is the change-list form (webgpu-ddgi's idea, MIT, same author: a small list of what changed, applied to the
 * uploaded buffers without a full rebuild). Its kinds:
 *  - `instances`: the in-place path above (transform, visibility of a plain instance);
 *  - `materials`: one material's record (and extension-texture record) rewritten in place; when the material emits, the lights of the
 *    emissive instances are re-derived (radiance, power, alias table) through the same path;
 *  - `lights`: the sun, environment or punctual inputs changed;
 *  - anything that changes the SHAPE of the copy (an emissive instance shown or hidden, a material that starts or stops emitting, an instance
 *    added or removed, the light grid / tree / guide or textured emitters affected) takes the REBUILD path: `buildSceneCopy` with the packed
 *    indices / vertices, texture arrays and environment-map table of the old copy taken over unchanged (`SceneCopyBuildReuse`), then the words
 *    that differ from the old copy are listed as ranges. It is a full rebuild minus the O(vertices) packing, not a patch, so its cost is the
 *    light / table build plus two linear scans; it is equal to a rebuild by construction.
 * Either way the copy ends word-for-word equal to `buildSceneCopy` of the new scene, and `writeSceneCopyUpdate` uploads only the ranges.
 */
import { EXT_TEXTURE_FIELDS, EXT_TEXTURE_VEC4S, LIGHT_RECORD_VEC4S, OCCLUSION_TABLE_VEC4S, SCENE_HEADER, SCENE_HEADER_VEC4S, SCENE_NONE, TEXTURE_SLOT_NONE } from './constants.ts';
import { SURFACE_TABLE } from '../trace/constants.ts';
import { packInstanceTransform } from '../trace/surface-table.ts';
import { buildAliasTable, buildTriangleLights, environmentPower, lightSelectionWeights, packLight, sunPower, triangleMaterialOf, type RtEnvironmentLight, type RtLight, type RtSunLight } from './lights.ts';
import { boundsOfBoxes, buildSceneCopy, checkMaterialTextures, instanceBox, markNormalMaps, occlusionFields, sceneCopyFingerprint, type SceneCopy, type SceneCopyBuildReuse, type SceneCopyInput, type SceneCopyInstance, type SceneCopyMesh } from './scene-copy.ts';
import { MATERIAL_RECORD_WORDS, MATERIAL_RECORD_VEC4S, createMaterial, f32Bits, packMaterial, packMaterialExt, packMaterialOcclusion, unpackMaterial, usesExtTextures, usesOcclusion, type RtMaterial, type RtMaterialInput } from './material.ts';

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

/** Thrown (before anything is written) when an update changes the SHAPE of the copy: a different set of emissive triangles, or lights the in-place path cannot patch. `updateSceneCopy` answers it with its rebuild path. */
export class SceneCopyShapeError extends RangeError {
  constructor(message: string) {
    super(message);
    this.name = 'SceneCopyShapeError';
  }
}

/** Half-open ranges of 32-bit words of `copy.table` (and, after a rebuild path, of `copy.data`) that were rewritten, merged and sorted. */
export interface SceneCopyUpdate {
  tableRanges: Array<[start: number, end: number]>;
  /** Words of `copy.data` that changed (the rebuild path only; in place nothing in the data changes). */
  dataRanges: Array<[start: number, end: number]>;
  /** `in-place`: patched words; `rebuilt`: `buildSceneCopy` with the heavy parts reused, then diffed. */
  path: 'in-place' | 'rebuilt';
  /** Why the rebuild path ran (`rebuilt` only). */
  reason?: string;
  /** The table / data changed length (the upload needs room; a packed buffer's header and data offset move). */
  tableResized: boolean;
  dataResized: boolean;
  /** The texture arrays were rebuilt (the texture inputs changed): upload the copy again. */
  texturesChanged: boolean;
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
      if (!same) throw new SceneCopyShapeError(`updateSceneCopyInstances: the emissive triangles of instance ${index} changed (${entry.triangles.length} -> ${per.triangles.length}: shown/hidden, or a triangle became degenerate); that needs buildSceneCopy`);
      lights = built.lights;
    }
    planned.set(index, { instance, visible, box: visible ? instanceBox(mesh, instance) : null, lights });
  }

  // What the in-place path cannot patch: the light grid / tree / guide and textured emitters read the lights (and their power) in ways this path does not rewrite.
  {
    const emittersMovedPlanned = [...planned.values()].some((p) => p.lights && p.lights.length > 0);
    const newBounds = boundsOfBoxes([...state.instances].map(([index, e]) => (planned.has(index) ? (planned.get(index) as Planned).box : e.box)));
    const radiusFeedsPowerPlanned = newBounds.radius !== copy.bounds.radius && (copy.sunLight !== 0xffffffff || copy.environmentLight !== SCENE_NONE);
    const selectionSections = !!(copy.lightGrid || copy.lightTree || copy.lightGuide);
    if (emittersMovedPlanned && copy.texturedEmitterCount > 0) throw new SceneCopyShapeError('updateSceneCopyInstances: an emitter moved in a scene copy with textured emitters (their light records carry table bases); that needs buildSceneCopy');
    if ((emittersMovedPlanned || radiusFeedsPowerPlanned) && selectionSections) throw new SceneCopyShapeError('updateSceneCopyInstances: the emitters or the scene radius changed in a scene copy with a light grid / tree / guide (their sections are built from the light powers); that needs buildSceneCopy');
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
  return { tableRanges: mergeRanges(ranges), dataRanges: [], path: 'in-place', tableResized: false, dataResized: false, texturesChanged: false, stats: { instances: planned.size, emissiveInstances, lightsRewritten, boundsChanged, aliasChanged } };
}

// ---------------------------------------------------------------------------------------------------------------
// The change list (P1.4b)
// ---------------------------------------------------------------------------------------------------------------

/** What changed between the scene a copy was built from and the new `SceneCopyInput`. Everything not named is assumed unchanged (same meshes, options, textures). */
export interface SceneCopyChanges {
  /** `instanceIndex` of instances whose `objectToWorld` or `visible` changed (listing an unchanged one is harmless). */
  instances?: readonly number[];
  /** Indices into `SceneCopyInput.materials` of materials whose values changed (same count, same texture arrays). */
  materials?: readonly number[];
  /** The sun, the environment (radiance, scale, map) or the punctual lights changed: the light table is rebuilt (rebuild path). */
  lights?: boolean;
}

/** Half-open runs of `b` that differ from `a` (words past the end of `a` count as different), starting at word `from`; runs closer than `gap` words are merged. */
export function diffWordRanges(a: Uint32Array, b: Uint32Array, from = 0, gap = 16): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  const common = Math.min(a.length, b.length);
  let start = -1;
  let last = -1;
  for (let i = from; i < common; i++) {
    if (a[i] === b[i]) continue;
    if (start >= 0 && i - last > gap) {
      out.push([start, last + 1]);
      start = i;
    } else if (start < 0) start = i;
    last = i;
  }
  if (b.length > Math.max(common, from)) {
    const tail = Math.max(common, from);
    if (start >= 0 && tail - last <= gap) {
      out.push([start, b.length]);
      return out;
    }
    if (start >= 0) out.push([start, last + 1]);
    out.push([tail, b.length]);
    return out;
  }
  if (start >= 0) out.push([start, last + 1]);
  return out;
}

const isConstantEmitter = (m: RtMaterial) => m.emissionLuminance > 0 && m.emissionTexture === TEXTURE_SLOT_NONE;
const sameIdentity = <T>(a: readonly T[], b: readonly T[]) => a.length === b.length && a.every((x, i) => x === b[i]);

/**
 * Applies a change list to a scene copy in place and returns what to upload (see the file header for the two paths). `input` is the NEW scene (the full
 * `SceneCopyInput`: only the named changes are read on the in-place path, all of it on the rebuild path), `copy` an earlier `buildSceneCopy` or update
 * of the old one. On success `copy` equals `buildSceneCopy(input)` word for word (table, data, lights, alias, bounds, fingerprint); on a thrown error
 * (a bad material value, an unknown id) the table and the materials are restored. The data buffer changes only on the rebuild path (the light maps and everything after them).
 * Cost note: it keeps a copy of the old table (a few KiB for Sponza) so the rebuild path can list the changed words.
 */
export function updateSceneCopy(copy: SceneCopy, input: SceneCopyInput, changes: SceneCopyChanges = {}, options: SceneCopyInstanceUpdateOptions = {}): SceneCopyUpdate {
  const state = copy.instanceState;
  const tableBefore = copy.table.slice();
  const dataBefore = copy.data;
  const materialsBefore = copy.materials.slice();
  const extBefore = state.extUsed;
  const occlusionBefore = !!state.occlusionUsed;
  const materialsInput = input.materials;

  const rebuild = (reason: string, noReuse: boolean, texturesSame: boolean): SceneCopyUpdate => {
    const reuse: SceneCopyBuildReuse = noReuse ? {} : { surface: state.reuse.surface, ...(texturesSame ? { textures: state.reuse.textures } : {}), ...(state.reuse.envMap ? { envMap: state.reuse.envMap } : {}) };
    const dataFrom = noReuse ? 0 : (state.reuse.surface?.indices.length ?? 0) + (state.reuse.surface?.vertices.length ?? 0);
    const radius = copy.bounds.radius;
    const fresh = buildSceneCopy(input, reuse);
    const update: SceneCopyUpdate = {
      tableRanges: diffWordRanges(tableBefore, fresh.table, 0),
      dataRanges: diffWordRanges(dataBefore, fresh.data, dataFrom),
      path: 'rebuilt',
      reason,
      tableResized: tableBefore.length !== fresh.table.length,
      dataResized: dataBefore.length !== fresh.data.length,
      texturesChanged: !!(noReuse || !texturesSame),
      stats: { instances: changes.instances?.length ?? 0, emissiveInstances: 0, lightsRewritten: 0, boundsChanged: fresh.bounds.radius !== radius, aliasChanged: true },
    };
    Object.assign(copy, fresh);
    return update;
  };
  const restore = () => {
    copy.table.set(tableBefore);
    for (let i = 0; i < materialsBefore.length; i++) copy.materials[i] = materialsBefore[i] as RtMaterial;
  };

  const meshesSame = sameIdentity(input.meshes, state.meshes);
  const texturesSame = sameIdentity(input.textures ?? [], state.textureInputs);
  if (!meshesSame) return rebuild('the meshes changed (nothing is reused)', true, false);
  if (changes.lights) return rebuild('lights: the sun, environment or punctual lights changed', false, texturesSame);
  if (materialsInput.length !== copy.materials.length) return rebuild(`material count ${copy.materials.length} -> ${materialsInput.length}`, false, texturesSame);
  if (!texturesSame) return rebuild('the texture inputs changed', false, false);
  if (input.instances.length !== state.instances.size || input.instances.some((i) => state.instances.get(i.instanceIndex)?.meshIndex !== i.meshIndex)) return rebuild('instances added, removed or re-meshed', false, texturesSame);

  // ---- materials: plan (no writes) ----
  interface MaterialPlan {
    id: number;
    words: Uint32Array;
    decoded: RtMaterial;
  }
  const plans: MaterialPlan[] = [];
  let relight = false;
  let shape: string | null = null;
  const textureInputs = input.textures ?? [];
  const slotFields = [...EXT_TEXTURE_FIELDS, 'baseColorTexture', 'emissionTexture', 'roughnessMetalTexture', 'normalTexture', 'occlusionTexture'] as const;
  for (const id of new Set(changes.materials ?? [])) {
    if (!Number.isInteger(id) || id < 0 || id >= copy.materials.length) throw new RangeError(`updateSceneCopy: material ${id} is not in the scene copy (${copy.materials.length} materials; adding or removing materials is a change of \`input.materials\`' length, which rebuilds)`);
    const requested = createMaterial(materialsInput[id] as RtMaterialInput);
    const words = new Uint32Array(MATERIAL_RECORD_WORDS);
    packMaterial(requested, words, 0);
    const decoded = { ...unpackMaterial(words, 0), ...Object.fromEntries(EXT_TEXTURE_FIELDS.map((f) => [f, requested[f]])), ...occlusionFields(requested) } as RtMaterial;
    const sparse: RtMaterial[] = [];
    sparse[id] = decoded;
    checkMaterialTextures(sparse, textureInputs);
    const old = copy.materials[id] as RtMaterial;
    plans.push({ id, words, decoded });
    if (copy.textures && (copy.textures.transforms || copy.textures.uvSets) && slotFields.some((f) => old[f] !== decoded[f])) shape ??= `material ${id}: a texture slot changed while the textures carry uv transforms / sets (normal-map marking)`;
    if (copy.texturedEmitterCount > 0 && (old.emissionLuminance > 0 || decoded.emissionLuminance > 0)) shape ??= `material ${id}: emission changed in a scene copy with textured emitters`;
    else if (isConstantEmitter(old) !== isConstantEmitter(decoded)) shape ??= `material ${id}: it ${isConstantEmitter(decoded) ? 'starts' : 'stops'} emitting (the set of emissive triangles changes)`;
    else if (isConstantEmitter(decoded) && (old.emissionColor.some((v, k) => v !== decoded.emissionColor[k]) || old.emissionLuminance !== decoded.emissionLuminance || old.emissionTwoSided !== decoded.emissionTwoSided)) relight = true;
  }
  if (plans.length > 0) {
    const next = copy.materials.slice();
    for (const p of plans) next[p.id] = p.decoded;
    if (next.some((m) => usesExtTextures(m)) !== extBefore) shape ??= 'the extension-texture table appears or disappears';
    if (next.some((m) => usesOcclusion(m)) !== occlusionBefore) shape ??= 'the occlusion table appears or disappears';
    if (copy.textures) markNormalMaps(next, copy.textures);
  }
  if (shape) return rebuild(shape, false, texturesSame);

  // ---- apply ----
  try {
    const ranges: Array<[number, number]> = [];
    // The occlusion table (issue #52) is the last section, the extension table right before it.
    const occlusionBase = copy.sections.vec4s - (occlusionBefore ? (copy.materials.length + 1) * OCCLUSION_TABLE_VEC4S : 0);
    const extBase = occlusionBase - (copy.materials.length + 1) * EXT_TEXTURE_VEC4S;
    for (const p of plans) {
      const at = (copy.sections.materials + p.id * MATERIAL_RECORD_VEC4S) * 4;
      copy.table.set(p.words, at);
      ranges.push([at, at + MATERIAL_RECORD_WORDS]);
      copy.materials[p.id] = p.decoded;
      if (extBefore) {
        const ext = (extBase + p.id * EXT_TEXTURE_VEC4S) * 4;
        packMaterialExt(p.decoded, copy.table, ext);
        ranges.push([ext, ext + EXT_TEXTURE_VEC4S * 4]);
      }
      if (occlusionBefore) {
        const occ = (occlusionBase + p.id * OCCLUSION_TABLE_VEC4S) * 4;
        packMaterialOcclusion(p.decoded, copy.table, occ);
        ranges.push([occ, occ + OCCLUSION_TABLE_VEC4S * 4]);
      }
    }
    const relit = relight ? [...state.instances].filter(([, e]) => e.triangles.length > 0 || e.duplicates.length > 0).map(([index]) => index) : [];
    const changedInstances = [...new Set([...(changes.instances ?? []), ...relit])];
    let stats: SceneCopyUpdate['stats'] = { instances: 0, emissiveInstances: 0, lightsRewritten: 0, boundsChanged: false, aliasChanged: false };
    if (changedInstances.length > 0) {
      const inner = updateSceneCopyInstances(copy, { meshes: input.meshes, instances: input.instances, changed: changedInstances }, { fingerprint: false });
      ranges.push(...inner.tableRanges);
      stats = inner.stats;
    }
    if (options.fingerprint !== false) copy.fingerprint = sceneCopyFingerprint(copy.table, copy.data, copy.textures);
    return { tableRanges: mergeRanges(ranges), dataRanges: [], path: 'in-place', tableResized: false, dataResized: false, texturesChanged: false, stats };
  } catch (error) {
    restore();
    if (error instanceof SceneCopyShapeError) return rebuild(error.message, false, texturesSame);
    throw error;
  }
}
