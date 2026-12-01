/**
 * Compares two loads of the same model (S8 / P1.4c3): a compressed variant (Draco, meshopt, KTX2) against its uncompressed twin.
 *
 * Geometry is compared per glTF material group as an unordered set of triangles, because compressors reorder vertices and triangles
 * (Draco's edgebreaker, meshopt's cache optimisation) and quantise the values: each reference triangle must find a triangle of the other
 * load whose three corners agree within `positionTolerance` IN THE SAME WINDING ORDER (a rotation of the corners is fine, a reflection is
 * not). For matched triangles the corner normals (angle) and uvs are compared in corner order after the same rotation, so the quantisation
 * error of each attribute is read off directly. Textures are compared per texel (mean absolute error, PSNR, max) in the order the two
 * loads list them.
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadGltf } from '@pmndrs/raytracer';
import type { GltfSceneInput, LoadGltfOptions } from '@pmndrs/raytracer';
import { benchGltfDecoders } from './gltf-decoders.ts';
import { decodeImage } from './image-decode.ts';

/** `loadGltf` on a local file with the bench's decoders (Draco, meshopt, KTX2) and its PNG / JPEG decoder. */
export function loadGltfFile(path: string, options: LoadGltfOptions = {}): Promise<GltfSceneInput> {
  return loadGltf(readFileSync(path), {
    baseUrl: pathToFileURL(path),
    fetch: async (url) => (url.startsWith('file:') ? new Response(readFileSync(fileURLToPath(url))) : fetch(url)),
    decodeImage: async (bytes, mimeType) => decodeImage(bytes, mimeType),
    decoders: benchGltfDecoders,
    ...options,
  });
}

export interface GeometryComparison {
  groups: number;
  /** Groups left out because their triangle counts differ (`onlyEqualCounts`). */
  groupsSkipped: number;
  triangles: number;
  /** Reference triangles with no partner in the other load (topology differs). */
  unmatchedTriangles: number;
  /** Triangles of the other load nobody matched. */
  extraTriangles: number;
  /**
   * Of the unmatched triangles (both sides), those whose longest edge is at least `smallEdge`. A quantising compressor welds or drops tiny triangles
   * (CarConcept: 213,347 triangles in the PNG file, 200,182 in the Draco one), so only these say something about the decoder: expect 0.
   */
  unmatchedLarge: number;
  /** Largest corner position error over matched triangles, as a fraction of the model's bounding-box diagonal. */
  maxPositionError: number;
  /** Largest angle between corner normals (radians); 0 when neither load has normals. */
  maxNormalAngle: number;
  /** Largest corner uv error (uv units); 0 when neither load has uvs. */
  maxUvError: number;
  /** One of the two loads has a vertex attribute the other lacks. */
  attributeMismatch: string[];
}

export interface TextureComparison {
  label: string;
  width: number;
  height: number;
  /** Mean absolute difference of the 8-bit channels (0-255). */
  meanAbs: number;
  maxAbs: number;
  /** PSNR over all four channels, dB (Infinity when identical). */
  psnr: number;
}

type Mesh = GltfSceneInput['meshes'][number];

/** The triangles of a mesh as corner arrays. */
function triangles(mesh: Mesh): { count: number; pos: (t: number, k: number) => [number, number, number] } {
  const idx = mesh.indices as ArrayLike<number>;
  const p = mesh.positions as ArrayLike<number>;
  return { count: Math.floor(idx.length / 3), pos: (t, k) => { const v = idx[t * 3 + k]!; return [p[v * 3]!, p[v * 3 + 1]!, p[v * 3 + 2]!]; } };
}

function compareMesh(a: Mesh, b: Mesh, tolerance: number, smallEdge: number, out: GeometryComparison): void {
  const ta = triangles(a), tb = triangles(b);
  const cell = Math.max(tolerance * 8, 1e-12);
  const key = (x: number, y: number, z: number): string => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
  const centroid = (t: ReturnType<typeof triangles>, i: number): [number, number, number] => {
    const p0 = t.pos(i, 0), p1 = t.pos(i, 1), p2 = t.pos(i, 2);
    return [(p0[0] + p1[0] + p2[0]) / 3, (p0[1] + p1[1] + p2[1]) / 3, (p0[2] + p1[2] + p2[2]) / 3];
  };
  const large = (t: ReturnType<typeof triangles>, i: number): boolean => {
    const p0 = t.pos(i, 0), p1 = t.pos(i, 1), p2 = t.pos(i, 2);
    const e = Math.max(Math.hypot(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]), Math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]), Math.hypot(p0[0] - p2[0], p0[1] - p2[1], p0[2] - p2[2]));
    return e >= smallEdge;
  };
  const buckets = new Map<string, number[]>();
  for (let i = 0; i < tb.count; i++) {
    const c = centroid(tb, i);
    const k = key(c[0], c[1], c[2]);
    const list = buckets.get(k);
    if (list) list.push(i); else buckets.set(k, [i]);
  }
  const used = new Uint8Array(tb.count);
  const na = a.normals as ArrayLike<number> | undefined, nb = b.normals as ArrayLike<number> | undefined;
  const ua = a.uvs as ArrayLike<number> | undefined, ub = b.uvs as ArrayLike<number> | undefined;
  if (!!na !== !!nb) out.attributeMismatch.push('normals');
  if (!!ua !== !!ub) out.attributeMismatch.push('uvs');
  const ia = a.indices as ArrayLike<number>, ib = b.indices as ArrayLike<number>;
  for (let i = 0; i < ta.count; i++) {
    const c = centroid(ta, i);
    // The best partner (smallest worst-corner error) among the unused triangles within tolerance: first-fit would pair neighbouring small triangles wrongly.
    let found = -1, rotation = 0, bestError = Infinity;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      const list = buckets.get(key(c[0] + dx * cell, c[1] + dy * cell, c[2] + dz * cell));
      if (!list) continue;
      for (const j of list) {
        if (used[j]) continue;
        for (let r = 0; r < 3; r++) {
          let error = 0;
          for (let k = 0; k < 3; k++) {
            const pa = ta.pos(i, k), pb = tb.pos(j, (k + r) % 3);
            error = Math.max(error, Math.abs(pa[0] - pb[0]), Math.abs(pa[1] - pb[1]), Math.abs(pa[2] - pb[2]));
          }
          if (error <= tolerance && error < bestError) { bestError = error; found = j; rotation = r; }
        }
      }
    }
    if (found < 0) { out.unmatchedTriangles++; if (large(ta, i)) out.unmatchedLarge++; continue; }
    used[found] = 1;
    for (let k = 0; k < 3; k++) {
      const va = ia[i * 3 + k]!, vb = ib[found * 3 + (k + rotation) % 3]!;
      const pa = ta.pos(i, k), pb = tb.pos(found, (k + rotation) % 3);
      out.maxPositionError = Math.max(out.maxPositionError, Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]));
      if (na && nb) {
        const x = na[va * 3]!, y = na[va * 3 + 1]!, z = na[va * 3 + 2]!, u = nb[vb * 3]!, v = nb[vb * 3 + 1]!, w = nb[vb * 3 + 2]!;
        const dot = (x * u + y * v + z * w) / (Math.hypot(x, y, z) * Math.hypot(u, v, w));
        out.maxNormalAngle = Math.max(out.maxNormalAngle, Math.acos(Math.min(1, Math.max(-1, dot))));
      }
      if (ua && ub) out.maxUvError = Math.max(out.maxUvError, Math.abs(ua[va * 2]! - ub[vb * 2]!), Math.abs(ua[va * 2 + 1]! - ub[vb * 2 + 1]!));
    }
  }
  for (let j = 0; j < tb.count; j++) if (!used[j]) { out.extraTriangles++; if (large(tb, j)) out.unmatchedLarge++; }
  out.triangles += ta.count;
}

/** All meshes as one (vertices concatenated, indices offset); an attribute missing from any mesh is dropped. */
function flatten(meshes: Mesh[]): Mesh {
  const cat = <T extends Float32Array | Uint32Array>(parts: ArrayLike<number>[], make: (n: number) => T): T => {
    const out = make(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { out.set(p as ArrayLike<number> as never, o); o += p.length; }
    return out;
  };
  const positions = cat(meshes.map((m) => m.positions as ArrayLike<number>), (n) => new Float32Array(n));
  const hasNormals = meshes.every((m) => m.normals), hasUvs = meshes.every((m) => m.uvs);
  const indexParts: Uint32Array[] = [];
  let base = 0;
  for (const m of meshes) { indexParts.push(Uint32Array.from(m.indices as ArrayLike<number>, (v) => v + base)); base += (m.positions as ArrayLike<number>).length / 3; }
  return {
    positions, indices: cat(indexParts, (n) => new Uint32Array(n)),
    ...(hasNormals ? { normals: cat(meshes.map((m) => m.normals as ArrayLike<number>), (n) => new Float32Array(n)) } : {}),
    ...(hasUvs ? { uvs: cat(meshes.map((m) => m.uvs as ArrayLike<number>), (n) => new Float32Array(n)) } : {}),
  } as Mesh;
}

/**
 * Geometry of `test` against `reference`, group by group (the material tables must list the same names in the same order).
 * `positionTolerance` and `smallEdgeFraction` are fractions of the bounding-box diagonal of the reference.
 */
export function compareGltfGeometry(
  reference: GltfSceneInput, test: GltfSceneInput, positionTolerance: number, smallEdgeFraction = positionTolerance * 4,
  /** Compare only the material groups whose triangle counts agree: the variant was also simplified or welded by its exporter (CarConcept's Draco file). */
  onlyEqualCounts = false,
): GeometryComparison {
  // Material tables can differ (gltfpack merges duplicate materials): then both loads are compared as ONE set of triangles.
  if (reference.meshes.length !== test.meshes.length) {
    const flat = (input: GltfSceneInput): GltfSceneInput => ({ ...input, meshes: [flatten(input.meshes)] });
    return { ...compareGltfGeometry(flat(reference), flat(test), positionTolerance, smallEdgeFraction, onlyEqualCounts), groups: 1 };
  }
  const [lo, hi] = [reference.bounds.min, reference.bounds.max];
  const diagonal = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const tolerance = positionTolerance * diagonal, smallEdge = smallEdgeFraction * diagonal;
  const out: GeometryComparison = { groups: reference.meshes.length, groupsSkipped: 0, triangles: 0, unmatchedTriangles: 0, extraTriangles: 0, unmatchedLarge: 0, maxPositionError: 0, maxNormalAngle: 0, maxUvError: 0, attributeMismatch: [] };
  for (let g = 0; g < reference.meshes.length; g++) {
    const a = reference.meshes[g]!, b = test.meshes[g]!;
    if (onlyEqualCounts && a.indices!.length !== b.indices!.length) { out.groupsSkipped++; continue; }
    compareMesh(a, b, tolerance, smallEdge, out);
  }
  out.maxPositionError /= diagonal || 1;
  return out;
}

/** Texel-wise comparison of the two loads' texture lists (same order and sizes required). */
export function compareGltfTextures(reference: GltfSceneInput, test: GltfSceneInput): TextureComparison[] {
  const a = reference.textures ?? [], b = test.textures ?? [];
  if (a.length !== b.length) throw new Error(`textures: ${a.length} vs ${b.length}`);
  return a.map((ta, i) => {
    const tb = b[i]!;
    if (ta.width !== tb.width || ta.height !== tb.height) throw new Error(`texture ${i}: ${ta.width}x${ta.height} vs ${tb.width}x${tb.height}`);
    const da = ta.data as Uint8Array, db = tb.data as Uint8Array;
    let sum = 0, sq = 0, max = 0;
    for (let k = 0; k < da.length; k++) { const d = Math.abs(da[k]! - db[k]!); sum += d; sq += d * d; if (d > max) max = d; }
    const mse = sq / da.length;
    return { label: ta.label ?? `texture${i}`, width: ta.width, height: ta.height, meanAbs: sum / da.length, maxAbs: max, psnr: mse === 0 ? Infinity : 10 * Math.log10(255 * 255 / mse) };
  });
}
