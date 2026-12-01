import { describe, expect, it } from 'vitest';
import { LIGHT_TREE, SCENE_FLAG, SCENE_HEADER, SCENE_NONE } from './constants.ts';
import { buildLightTree, lightTreeBase, lightTreePmf, lightTreeSelect, lightTreeSelectionPmf, lightTreeVec4s, packLightTree, sampleLightTree, unpackLightTree, type LightTree } from './light-tree.ts';
import { lightSelectionWeights, makeEnvironment, makeSun, parseLightSelection, trianglePower, type RtLight, type RtTriangleLight, type Vec3Tuple } from './lights.ts';
import { buildSceneCopy } from './scene-copy.ts';

/** Small deterministic generator (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalize(v: Vec3Tuple): Vec3Tuple {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
}

function randomTriangles(n: number, seed: number, opts: { twoSided?: boolean; spread?: number } = {}): RtTriangleLight[] {
  const r = rng(seed);
  const spread = opts.spread ?? 10;
  const lights: RtTriangleLight[] = [];
  for (let i = 0; i < n; i++) {
    const p0: Vec3Tuple = [(r() - 0.5) * spread, (r() - 0.5) * spread, (r() - 0.5) * spread];
    const edge1: Vec3Tuple = [(r() - 0.5) * 0.4, (r() - 0.5) * 0.4, (r() - 0.5) * 0.4];
    const edge2: Vec3Tuple = [(r() - 0.5) * 0.4, (r() - 0.5) * 0.4, (r() - 0.5) * 0.4];
    const c: Vec3Tuple = [edge1[1] * edge2[2] - edge1[2] * edge2[1], edge1[2] * edge2[0] - edge1[0] * edge2[2], edge1[0] * edge2[1] - edge1[1] * edge2[0]];
    const area = 0.5 * Math.hypot(c[0], c[1], c[2]);
    const radiance: [number, number, number] = [1 + r() * 20, 1 + r() * 20, 1 + r() * 20];
    const twoSided = opts.twoSided ?? r() < 0.3;
    lights.push({ kind: 'triangle', instance: 0, triangle: i, material: 0, p0, edge1, edge2, normal: normalize(c), area, radiance, twoSided, power: trianglePower(area, radiance, twoSided) });
  }
  return lights;
}

const randomPoint = (r: () => number, spread = 14): Vec3Tuple => [(r() - 0.5) * spread, (r() - 0.5) * spread, (r() - 0.5) * spread];

describe('light tree build', () => {
  it('has every powered triangle once as a leaf, 2n - 1 nodes, and trails that lead to the leaf', () => {
    const lights = randomTriangles(257, 1);
    const tree = buildLightTree(lights);
    expect(tree.nodes.length).toBe(2 * 257 - 1);
    const seen = new Set<number>();
    for (const n of tree.nodes) if (n.child0 === SCENE_NONE) seen.add(n.light);
    expect(seen.size).toBe(257);
    lights.forEach((_, i) => {
      let node = 0;
      for (let s = 0; s < 32; s++) {
        const n = tree.nodes[node]!;
        if (n.child0 === SCENE_NONE) break;
        node = ((tree.trails[i]! >>> s) & 1) === 0 ? n.child0 : n.child1;
      }
      expect(tree.nodes[node]!.light).toBe(i);
    });
    // Power adds up at the root.
    expect(tree.nodes[0]!.phi).toBeCloseTo(lights.reduce((a, l) => a + l.power, 0), 3);
  });

  it('keeps the depth under the trail width even for geometric (worst case for a SAH) layouts and coincident lights', () => {
    const lights = randomTriangles(600, 2);
    lights.forEach((l, i) => {
      // x positions 2^-i -> a chain-like split; the last 100 lights coincide.
      l.p0 = [i < 500 ? 2 ** (-i / 8) * 8 : 1, 0, 0];
    });
    const tree = buildLightTree(lights);
    expect(tree.depth).toBeLessThanOrEqual(LIGHT_TREE.MAX_DEPTH);
    expect(tree.nodes.length).toBe(2 * 600 - 1);
    const unique = new Set<string>();
    lights.forEach((_, i) => unique.add(String(tree.trails[i])));
    // Trails are unique per leaf only together with the leaf's depth; check by walking (done above) and that the walk ends at a leaf within 32 steps.
    let maxSteps = 0;
    lights.forEach((_, i) => {
      let node = 0;
      let steps = 0;
      while (tree.nodes[node]!.child0 !== SCENE_NONE) {
        node = ((tree.trails[i]! >>> steps) & 1) === 0 ? tree.nodes[node]!.child0 : tree.nodes[node]!.child1;
        steps++;
      }
      expect(tree.nodes[node]!.light).toBe(i);
      maxSteps = Math.max(maxSteps, steps);
    });
    expect(maxSteps).toBeLessThanOrEqual(LIGHT_TREE.MAX_DEPTH);
  });

  it('skips lights without power and handles one light and none', () => {
    const lights = randomTriangles(5, 3);
    lights[2]!.power = 0;
    const tree = buildLightTree(lights);
    expect(tree.nodes.length).toBe(2 * 4 - 1);
    expect(lightTreePmf(tree, 2, [0, 0, 0])).toBe(0);
    const one = buildLightTree(randomTriangles(1, 4));
    expect(one.nodes.length).toBe(1);
    expect(buildLightTree([]).slots).toBe(0);
    expect(buildLightTree([]).nodes.length).toBe(0);
  });
});

describe('light tree selection', () => {
  it('two-sided lights: the pmf sums to 1 at every point (tree part and with the infinite lights)', () => {
    const lights: RtLight[] = randomTriangles(180, 5, { twoSided: true });
    lights.push(makeSun({ direction: [0, -1, 0], irradiance: [3, 3, 3] }, 10), makeEnvironment({ radiance: [0.5, 0.5, 0.5] }, 10));
    const tree = buildLightTree(lights);
    expect(tree.slots).toBe(3);
    const r = rng(6);
    for (let k = 0; k < 120; k++) {
      const p = randomPoint(r);
      let sum = 0;
      for (let i = 0; i < 180; i++) sum += lightTreeSelectionPmf(tree, i, p);
      sum += tree.infinite.length / tree.slots;
      expect(sum).toBeCloseTo(1, 9);
    }
  });

  it('one-sided lights: the pmf never exceeds 1, and the sampler returns exactly the pmf of the trail walk', () => {
    const lights: RtLight[] = randomTriangles(150, 7);
    const tree = buildLightTree(lights);
    const r = rng(8);
    let lostSomewhere = false;
    for (let k = 0; k < 150; k++) {
      const p = randomPoint(r, 6);
      let sum = 0;
      for (let i = 0; i < 150; i++) sum += lightTreePmf(tree, i, p);
      expect(sum).toBeLessThanOrEqual(1 + 1e-9);
      if (sum < 1 - 1e-9) lostSomewhere = true;
      for (let j = 0; j < 40; j++) {
        const pick = sampleLightTree(tree, r(), p);
        if (pick.index === SCENE_NONE) continue;
        expect(lightTreePmf(tree, pick.index, p)).toBeCloseTo(pick.pmf, 12);
      }
    }
    // One-sided emitters facing away leave probability on the table at some points: that mass is a failed sample, not a bias.
    expect(lostSomewhere).toBe(true);
  });

  it('sampled frequencies match the pmf (stratified u)', () => {
    const lights: RtLight[] = randomTriangles(24, 9, { spread: 3 });
    lights.push(makeEnvironment({ radiance: [1, 1, 1] }, 5));
    const tree = buildLightTree(lights);
    const p: Vec3Tuple = [0.3, -0.2, 0.5];
    const n = 400_000;
    const counts = new Map<number, number>();
    let none = 0;
    for (let k = 0; k < n; k++) {
      const pick = lightTreeSelect(tree, (k + 0.5) / n, p);
      if (pick.index === SCENE_NONE) none++;
      else counts.set(pick.index, (counts.get(pick.index) ?? 0) + 1);
    }
    let expectedNone = 1;
    for (let i = 0; i < lights.length; i++) {
      const pmf = i < 24 ? lightTreeSelectionPmf(tree, i, p) : 1 / tree.slots;
      expectedNone -= pmf;
      expect((counts.get(i) ?? 0) / n, `light ${i}`).toBeCloseTo(pmf, 3);
    }
    expect(none / n).toBeCloseTo(Math.max(expectedNone, 0), 3);
  });

  it('a light that cannot face the point has probability 0 and nearer, brighter lights get more', () => {
    // Two one-sided lights one metre apart facing +y; a point below them sees neither, a point above sees both (the nearer one more).
    const mk = (x: number, y: number): RtTriangleLight => {
      const edge1: Vec3Tuple = [0.1, 0, 0];
      const edge2: Vec3Tuple = [0, 0, 0.1];
      return { kind: 'triangle', instance: 0, triangle: 0, material: 0, p0: [x, y, 0], edge1, edge2, normal: [0, 1, 0], area: 0.005, radiance: [10, 10, 10], twoSided: false, power: trianglePower(0.005, [10, 10, 10], false) };
    };
    const tree = buildLightTree([mk(0, 0), mk(1, 0)]);
    expect(lightTreeSelectionPmf(tree, 0, [0.5, -3, 0])).toBe(0);
    expect(lightTreeSelectionPmf(tree, 1, [0.5, -3, 0])).toBe(0);
    const above: Vec3Tuple = [-0.2, 1, 0];
    expect(lightTreeSelectionPmf(tree, 0, above)).toBeGreaterThan(lightTreeSelectionPmf(tree, 1, above));
    expect(lightTreeSelectionPmf(tree, 0, above) + lightTreeSelectionPmf(tree, 1, above)).toBeCloseTo(1, 9);
  });
});

describe('light tree in the scene copy', () => {
  const quad = (x: number, z: number, y = 1) => [x - 0.05, y, z - 0.05, x + 0.05, y, z - 0.05, x + 0.05, y, z + 0.05, x - 0.05, y, z + 0.05];
  function lampInput(n: number, lightSelection?: 'tree' | 'pbrt', withSun = false) {
    const positions: number[] = [];
    const indices: number[] = [];
    for (let i = 0; i < n; i++) {
      const base = positions.length / 3;
      positions.push(...quad((i % 8) * 0.5 - 2, Math.floor(i / 8) * 0.5 - 2));
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return {
      meshes: [{ positions: Float32Array.from(positions), indices: Uint32Array.from(indices) }],
      instances: [{ instanceIndex: 0, meshIndex: 0, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], material: 0 }],
      materials: [{ emissionColor: [4, 4, 4] as [number, number, number] }],
      ...(withSun ? { sun: { direction: [0, -1, 0] as const, irradiance: [2, 2, 2] as const } } : {}),
      options: lightSelection ? { lightSelection } : {},
    };
  }

  it('is absent by default (flag clear, table identical to an explicit pbrt copy) and present with lightSelection tree', () => {
    const plain = buildSceneCopy(lampInput(20));
    const pbrt = buildSceneCopy(lampInput(20, 'pbrt'));
    expect(plain.lightTree).toBeNull();
    expect(plain.fingerprint).toBe(pbrt.fingerprint);
    expect((plain.table[SCENE_HEADER.flags]! & SCENE_FLAG.lightTree)).toBe(0);
    const tree = buildSceneCopy(lampInput(20, 'tree', true));
    expect(tree.lightTree).not.toBeNull();
    expect(tree.table[SCENE_HEADER.flags]! & SCENE_FLAG.lightTree).toBe(SCENE_FLAG.lightTree);
    expect(tree.lightTree!.nodes.length).toBe(2 * tree.triangleLightCount - 1);
    expect(tree.lightTree!.slots).toBe(2);
    // The alias table keeps the pbrt weights (infinite lights and the other consumers read it).
    const plainSun = buildSceneCopy(lampInput(20, 'pbrt', true));
    expect(Array.from(tree.alias.pmf)).toEqual(Array.from(plainSun.alias.pmf));
    expect(Array.from(lightSelectionWeightsOf(tree.lights, 'tree'))).toEqual(Array.from(lightSelectionWeightsOf(tree.lights, 'pbrt')));
    // The section sits right after the light records and its size is accounted for.
    const base = lightTreeBase(tree.table[SCENE_HEADER.lightBase]!, tree.lights.length);
    expect(tree.sections.vec4s - plainSun.sections.vec4s).toBe(lightTreeVec4s(tree.lightTree!));
    const back = unpackLightTree(tree.table, base, tree.triangleLightCount);
    expect(back.nodes).toEqual(tree.lightTree!.nodes);
    expect(Array.from(back.trails)).toEqual(Array.from(tree.lightTree!.trails));
    expect(back.slots).toBe(2);
    expect(back.infinite).toEqual([tree.sunLight]);
  });

  it('packs and unpacks a tree without loss', () => {
    const lights = randomTriangles(33, 11);
    const tree: LightTree = buildLightTree(lights);
    const table = new Uint32Array(lightTreeVec4s(tree) * 4 + 40);
    packLightTree(tree, table, 5);
    const back = unpackLightTree(table, 5, 33);
    expect(back.nodes).toEqual(tree.nodes);
    expect(Array.from(back.trails)).toEqual(Array.from(tree.trails));
    const r = rng(12);
    for (let k = 0; k < 50; k++) {
      const p = randomPoint(r, 6);
      const u = r();
      expect(sampleLightTree(back, u, p)).toEqual(sampleLightTree(tree, u, p));
    }
  });

  it('parses the setting', () => {
    expect(parseLightSelection('tree')).toBe('tree');
  });
});

function lightSelectionWeightsOf(lights: readonly RtLight[], selection: 'tree' | 'pbrt'): number[] {
  return lightSelectionWeights(lights, selection);
}
