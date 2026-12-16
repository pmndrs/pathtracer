/**
 * glTF instancing through the bench path (S8, V915): Khronos `AnisotropyRotationTest` (one mesh used by six nodes: the band "Aniso Mesh Tangents Only" at the left / right columns) as the SAME scene twice,
 * `gltf-instancing-baked` (every node baked into the glTF material's one `file` mesh: what every other glTF scene does) and `gltf-instancing-kept` (that mesh stored once with six placements,
 * `MeshDesc.instances`; the web glb has one mesh and six nodes with matrices, pbrt / Mitsuba bake them on export).
 *
 * Without textures: the model's textured bands become one glossy gold (the shared mesh) and grey Lambertians, the label mesh is dropped, so the two scenes differ only by instancing. Sky + sun, no emissive
 * mesh, so both draw the same random numbers at one seed and the images differ only by float rounding of the transformed vertices and the tree shape (page `gltf-instancing-scene-check`).
 *
 * The instance table is the model's (Band 1L, 5L, 1R, 5R, 3L, 3R in node order); `gltf-instancing.test.ts` checks it against the downloaded file (`node bench/assets/fetch.ts`).
 */
import { buildGltfSceneDesc } from '../gltf-desc.ts';
import type { GltfInstancedBuild, GltfModelRef, GltfSceneBuild } from '../gltf-desc.ts';
import { mirrorTwin, multiply, rotationY, scaling, tessellateBox, tessellateSphere, transformMesh, translation } from '../geometry.ts';
import type { TriangleMesh } from '../geometry.ts';
import { goldenMaterials, goldenModelRef, SKY } from '../tier1/gltf-scenes.ts';
import type { GeometryDesc, Mat4, MaterialDesc, SceneDesc } from '../schema.ts';
import golden from '../tier1/golden/AnisotropyRotationTest.json' with { type: 'json' };

const GREY: MaterialDesc = { type: 'diffuse', reflectance: [0.5, 0.5, 0.5] };
const GOLD: MaterialDesc = { type: 'openpbr', baseColor: [0.9, 0.6, 0.25], baseMetalness: 1, specularRoughness: 0.35 };

/** The six nodes that use glTF mesh 0 (material 0), in node order: x = -1.5 / +1.5, y = -2, 2, 0. */
export const ROTATION_TEST_INSTANCES: GltfInstancedBuild = {
  // materials 1-4 keep their single-use bands as baked meshes; the label material (5) is dropped below
  bakedMaterials: [1, 2, 3, 4, 5],
  meshes: [{ instance: 0, material: 0, name: 'Aniso Mesh Tangents Only', matrices: [translation(-1.5, -2, 0), translation(-1.5, 2, 0), translation(1.5, -2, 0), translation(1.5, 2, 0), translation(-1.5, 0, 0), translation(1.5, 0, 0)] }],
};

function make(name: string, purpose: string, instanced: boolean): SceneDesc {
  const model: GltfModelRef = goldenModelRef(golden as never);
  const build: GltfSceneBuild = {
    name, purpose, tier: 1, model, materials: goldenMaterials(golden as never),
    camera: { type: 'perspective', position: [0, 0, 11], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 38 },
    film: { width: 256, height: 256, filter: 'box' },
    integrator: { maxDepth: 4 },
    environment: SKY,
    lights: [{ type: 'directional', direction: [-0.45, -0.8, -0.35], irradiance: [3, 2.9, 2.6], angularRadius: 0.00465 }],
    dropMaterials: [5],
    replace: { 0: GOLD, 1: GREY, 2: GREY, 3: GREY, 4: GREY },
    ...(instanced ? { instanced: ROTATION_TEST_INSTANCES } : {}),
  };
  return buildGltfSceneDesc(build);
}

export const gltfInstancingScenes: readonly SceneDesc[] = [
  make('gltf-instancing-baked', 'Khronos AnisotropyRotationTest without textures, every node baked into one world-space mesh per glTF material (the instancing A/B baseline, S8 / V915).', false),
  make('gltf-instancing-kept', 'The same scene with the mesh six nodes share stored once and placed by six instance matrices (MeshDesc.instances): the web glb carries one mesh and six matrix nodes, pbrt / Mitsuba bake them (S8 / V915).', true),
];

/**
 * The mirrored half of the A/B (no model, no web glb: analytic `triangles` geometry): a skewed box and a lumpy sphere, each placed four times, two of the placements mirrored (a pure mirror and a mirror
 * with a non-uniform scale). `-baked` has the world-space triangles of every placement (`transformMesh` flips the winding of the mirrored ones), `-kept` the local mesh once per shape and the matrices;
 * a mirrored placement uses the mirror twin of the local mesh, exactly what `loadGltf(.., { instancing: 'keep' })` makes (the kernel never reads the matrix sign).
 */
function lumpy(): TriangleMesh {
  const m = tessellateSphere(0.8, 24, 12);
  const positions = Float32Array.from(m.positions);
  for (let i = 0; i < positions.length; i += 3) positions[i] = positions[i]! + 0.25 * Math.sin(3 * positions[i + 1]!); // asymmetric: a wrong handedness or placement shows
  return { ...m, positions };
}
const skewedBox = (): TriangleMesh => {
  const m = tessellateBox([1.2, 2, 1.6]);
  const positions = Float32Array.from(m.positions);
  positions[0] = positions[0]! + 0.35;
  return { ...m, positions };
};
const asGeometry = (m: TriangleMesh): GeometryDesc => ({ type: 'triangles', positions: [...m.positions], indices: [...m.indices], normals: [...m.normals] });
const MIRROR_PLACEMENTS: readonly { shape: 'box' | 'sphere'; mirrored: boolean; matrix: Mat4 }[] = [
  { shape: 'box', mirrored: false, matrix: multiply(translation(-2.2, 0, 0), rotationY(0.5)) },
  { shape: 'box', mirrored: true, matrix: multiply(translation(2.2, 0, 0), multiply(rotationY(-0.4), scaling(-1, 1, 1))) },
  { shape: 'box', mirrored: true, matrix: multiply(translation(0, 2.4, -1), scaling(-1.3, 0.8, 1.1)) },
  { shape: 'box', mirrored: false, matrix: translation(0, -2.4, 0.5) },
  { shape: 'sphere', mirrored: false, matrix: translation(-1, 0.3, 1.8) },
  { shape: 'sphere', mirrored: true, matrix: multiply(translation(1.2, -0.6, 1.8), scaling(1, -1.2, 1)) },
];

function mirrorScene(name: string, purpose: string, kept: boolean): SceneDesc {
  const local = { box: skewedBox(), sphere: lumpy() };
  const meshes: SceneDesc['meshes'] = [];
  if (kept) {
    for (const shape of ['box', 'sphere'] as const) {
      for (const mirrored of [false, true]) {
        const placements = MIRROR_PLACEMENTS.filter((p) => p.shape === shape && p.mirrored === mirrored);
        if (placements.length) meshes.push({ name: `${shape}${mirrored ? '-mirrored' : ''}`, geometry: asGeometry(mirrored ? mirrorTwin(local[shape]) : local[shape]), material: shape, instances: placements.map((p) => p.matrix) });
      }
    }
  } else {
    MIRROR_PLACEMENTS.forEach((p, i) => meshes.push({ name: `${p.shape}-${i}`, geometry: asGeometry(transformMesh(local[p.shape], p.matrix)), material: p.shape }));
  }
  return {
    version: 1, name, purpose, tier: 0,
    camera: { type: 'perspective', position: [0, 0.5, 11], target: [0, 0, 0], up: [0, 1, 0], yFovDeg: 40 },
    film: { width: 256, height: 256, filter: 'box' },
    integrator: { maxDepth: 4 },
    materials: { box: GOLD, sphere: { type: 'openpbr', baseColor: [0.2, 0.5, 0.9], baseMetalness: 0, specularRoughness: 0.3 } },
    meshes,
    lights: [{ type: 'directional', direction: [-0.45, -0.8, -0.35], irradiance: [3, 2.9, 2.6], angularRadius: 0.00465 }],
    environment: SKY,
  };
}

export const gltfInstancingMirrorScenes: readonly SceneDesc[] = [
  mirrorScene('gltf-instancing-mirror-baked', 'Skewed box and lumpy sphere placed six times, three placements mirrored, every placement baked into world-space triangles (the mirrored-instancing A/B baseline, S8 / V915).', false),
  mirrorScene('gltf-instancing-mirror-kept', 'The same six placements as MeshDesc.instances over one local mesh per shape and handedness (a mirrored placement uses the mirror twin): the kernel never reads the matrix sign (S8 / V915).', true),
];
