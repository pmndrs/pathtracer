/**
 * Deterministic tessellation of the schema's analytic shapes into triangles, plus column-major 4×4 helpers.
 *
 * Every renderer (ours, pbrt-v4, Mitsuba, glTF consumers) receives exactly the triangles produced here, so shape
 * discretisation can never be a source of disagreement. Output is float32 positions/normals (what every exporter
 * writes to disk) and uint32 indices, counter-clockwise front faces in the right-handed world of
 * packages/raytracer/src/contract/conventions.ts.
 */
import type { GeometryDesc, Mat4, MeshDesc, Vec3 } from './schema.ts';

export interface TriangleMesh {
  /** xyz per vertex, float32. */
  positions: Float32Array;
  /** Unit normal per vertex (shading normals), float32. */
  normals: Float32Array;
  /** 3 indices per triangle, CCW seen from outside. */
  indices: Uint32Array;
  /** `u, v` per vertex (glTF: origin top-left, v down), only when asked for (`MeshDesc.uv`). */
  uvs?: Float32Array;
  /** A second uv set (`MeshDesc.uv1`, P1.4c1): read by the texture slots whose `TextureDesc.texCoord` is 1. */
  uvs1?: Float32Array;
  /** `x, y, z, w` per vertex (world or object space like the positions; `w` = bitangent sign), glTF `TANGENT`. Only from the glTF scene loader. */
  tangents?: Float32Array;
  /** `r, g, b, a` per vertex, glTF `COLOR_0` (linear, 0-1). Only from the glTF scene loader. */
  colors?: Float32Array;
}

export interface TessellateOptions {
  /**
   * Sphere only: use flat (geometric) normals by un-welding every triangle. Needed when a smooth-shaded facet
   * boundary would perturb a quantitative test (e.g. dielectric furnace). Default false (smooth analytic normals).
   */
  flat?: boolean;
  /** Add uvs (quad and sphere only; see `MeshDesc.uv`). */
  uv?: { scale?: readonly [number, number]; matrix?: readonly [number, number, number, number, number, number] };
  /** A second uv set (P1.4c1, `MeshDesc.uv1`): the same mapping with its own `scale` / `matrix`, returned as `uvs1`. */
  uv1?: { scale?: readonly [number, number]; matrix?: readonly [number, number, number, number, number, number] };
}

// ---------------------------------------------------------------------------------------------------------------
// Mat4 (column-major: element (row r, column c) lives at m[c * 4 + r])
// ---------------------------------------------------------------------------------------------------------------

export const identity = (): number[] => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

export function translation(x: number, y: number, z: number): number[] {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
}

export function scaling(x: number, y: number = x, z: number = x): number[] {
  return [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1];
}

export function rotationX(rad: number): number[] {
  const c = Math.cos(rad), s = Math.sin(rad);
  return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1];
}

export function rotationY(rad: number): number[] {
  const c = Math.cos(rad), s = Math.sin(rad);
  return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1];
}

export function rotationZ(rad: number): number[] {
  const c = Math.cos(rad), s = Math.sin(rad);
  return [c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

/** a · b (apply b first, then a). */
export function multiply(a: Mat4, b: Mat4): number[] {
  const out = new Array<number>(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + r]! * b[c * 4 + k]!;
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

/** Compose left-to-right as written in code order: `compose(T, R, S)` = T·R·S (S applied first). */
export function compose(...ms: Mat4[]): number[] {
  return ms.reduce<number[]>((acc, m) => multiply(acc, m), identity());
}

export function transformPoint(m: Mat4, p: Vec3): [number, number, number] {
  const [x, y, z] = p;
  const w = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
  const iw = w !== 0 && w !== 1 ? 1 / w : 1;
  return [
    (m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) * iw,
    (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) * iw,
    (m[2]! * x + m[6]! * y + m[10]! * z + m[14]!) * iw,
  ];
}

export function transformDirection(m: Mat4, d: Vec3): [number, number, number] {
  const [x, y, z] = d;
  return [
    m[0]! * x + m[4]! * y + m[8]! * z,
    m[1]! * x + m[5]! * y + m[9]! * z,
    m[2]! * x + m[6]! * y + m[10]! * z,
  ];
}

/** Determinant of the upper-left 3×3: negative means the transform mirrors (flips triangle winding). */
export function determinant3(m: Mat4): number {
  return (
    m[0]! * (m[5]! * m[10]! - m[9]! * m[6]!) -
    m[4]! * (m[1]! * m[10]! - m[9]! * m[2]!) +
    m[8]! * (m[1]! * m[6]! - m[5]! * m[2]!)
  );
}

/** Inverse-transpose of the upper-left 3×3, applied to a normal (not renormalised). */
export function transformNormal(m: Mat4, n: Vec3): [number, number, number] {
  // cofactor matrix of the 3x3 == det · inverse-transpose; sign handled by caller through determinant3.
  const a = m[0]!, b = m[4]!, c = m[8]!;
  const d = m[1]!, e = m[5]!, f = m[9]!;
  const g = m[2]!, h = m[6]!, i = m[10]!;
  const c00 = e * i - f * h, c01 = f * g - d * i, c02 = d * h - e * g;
  const c10 = c * h - b * i, c11 = a * i - c * g, c12 = b * g - a * h;
  const c20 = b * f - c * e, c21 = c * d - a * f, c22 = a * e - b * d;
  const det = a * c00 + b * c01 + c * c02;
  const s = det < 0 ? -1 : 1; // keep normals on the "outside" of mirrored geometry after the winding flip
  const [x, y, z] = n;
  return [
    s * (c00 * x + c01 * y + c02 * z),
    s * (c10 * x + c11 * y + c12 * z),
    s * (c20 * x + c21 * y + c22 * z),
  ];
}

/** Right-handed view-style look-at returning the camera-to-world matrix (camera looks down its local −Z). */
export function lookAtCameraToWorld(eye: Vec3, target: Vec3, up: Vec3): number[] {
  const f = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
  const s = normalize3(cross3(f, up));
  const u = cross3(s, f);
  return [s[0], s[1], s[2], 0, u[0], u[1], u[2], 0, -f[0], -f[1], -f[2], 0, eye[0], eye[1], eye[2], 1];
}

export function cross3(a: Vec3, b: Vec3): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function normalize3(v: Vec3): [number, number, number] {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 0 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 0];
}

// ---------------------------------------------------------------------------------------------------------------
// Tessellation
// ---------------------------------------------------------------------------------------------------------------

/** Quad in the local XZ plane, centred on the origin, normal +Y. 4 vertices, 2 triangles. */
export function tessellateQuad(size: readonly [number, number], uv?: TessellateOptions['uv'], segments?: readonly [number, number]): TriangleMesh {
  if (segments && (segments[0] !== 1 || segments[1] !== 1)) return tessellateQuadGrid(size, uv, segments);
  const hx = size[0] / 2, hz = size[1] / 2;
  const mesh: TriangleMesh = {
    positions: new Float32Array([-hx, 0, hz, hx, 0, hz, hx, 0, -hz, -hx, 0, -hz]),
    normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  };
  if (uv) {
    const [su, sv] = uv.scale ?? [1, 1];
    // u = x / size_x + 1/2, v = z / size_z + 1/2: seen from above (+Y down) with -Z up the image, the texture reads upright.
    mesh.uvs = new Float32Array([0, sv, su, sv, su, 0, 0, 0]);
  }
  return mesh;
}

/** `tessellateQuad` as an nx x nz grid (2 nx nz triangles, the cell diagonal runs like the plain quad's), same uv mapping: u = x / size_x + 1/2, v = z / size_z + 1/2. */
function tessellateQuadGrid(size: readonly [number, number], uv: TessellateOptions['uv'] | undefined, segments: readonly [number, number]): TriangleMesh {
  const [nx, nz] = segments;
  if (!Number.isInteger(nx) || !Number.isInteger(nz) || nx < 1 || nz < 1) throw new RangeError(`tessellateQuad: segments must be positive integers, got ${nx} x ${nz}`);
  const hx = size[0] / 2, hz = size[1] / 2;
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const [su, sv] = uv?.scale ?? [1, 1];
  for (let j = 0; j <= nz; j++) {
    for (let i = 0; i <= nx; i++) {
      // vertex (0, 0) is the plain quad's corner (-hx, 0, hz): x grows with i, z falls with j
      positions.push(-hx + (size[0] * i) / nx, 0, hz - (size[1] * j) / nz);
      normals.push(0, 1, 0);
      uvs.push((su * i) / nx, sv * (1 - j / nz));
    }
  }
  const indices: number[] = [];
  const row = nx + 1;
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const a = j * row + i;
      indices.push(a, a + 1, a + 1 + row, a, a + 1 + row, a + row);
    }
  }
  const mesh: TriangleMesh = { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
  if (uv) mesh.uvs = new Float32Array(uvs);
  return mesh;
}

/** Axis-aligned box centred on the origin, flat normals (24 vertices, 12 triangles). */
export function tessellateBox(size: Vec3): TriangleMesh {
  const hx = size[0] / 2, hy = size[1] / 2, hz = size[2] / 2;
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  // Each face: outward normal n, then 4 corners CCW seen from outside.
  const faces: Array<[Vec3, Vec3[]]> = [
    [[1, 0, 0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]],
    [[-1, 0, 0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]],
    [[0, 1, 0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]],
    [[0, -1, 0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]],
    [[0, 0, 1], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]],
    [[0, 0, -1], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]],
  ];
  for (const [n, corners] of faces) {
    const base = positions.length / 3;
    for (const c of corners) {
      positions.push(c[0], c[1], c[2]);
      normals.push(n[0], n[1], n[2]);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

/**
 * UV sphere, poles on ±Y. Vertex layout: north pole, (rings − 1) latitude rings of `segments` vertices (no duplicated
 * seam), south pole. Pole fans are single triangles (no degenerate slivers). `rings` ≥ 2, `segments` ≥ 3.
 * Triangle count = 2 · segments · (rings − 1).
 */
export function tessellateSphere(radius: number, segments: number, rings: number, opts: TessellateOptions = {}): TriangleMesh {
  if (segments < 3 || rings < 2) throw new Error('sphere needs segments >= 3 and rings >= 2');
  const pos: number[] = [];
  const nor: number[] = [];
  const idx: number[] = [];
  const push = (x: number, y: number, z: number) => {
    pos.push(x * radius, y * radius, z * radius);
    nor.push(x, y, z);
  };
  push(0, 1, 0);
  for (let r = 1; r < rings; r++) {
    const theta = (Math.PI * r) / rings; // 0 at the north pole
    const sy = Math.cos(theta), sr = Math.sin(theta);
    for (let s = 0; s < segments; s++) {
      const phi = (2 * Math.PI * s) / segments;
      push(sr * Math.cos(phi), sy, sr * Math.sin(phi));
    }
  }
  push(0, -1, 0);
  const south = pos.length / 3 - 1;
  const ring = (r: number, s: number) => 1 + (r - 1) * segments + (s % segments);
  // Winding: with phi increasing from +X toward +Z (counter-clockwise seen from +Y... which is clockwise seen from
  // outside at the top), triangles below are ordered so the geometric normal points outward; verified by the tests.
  for (let s = 0; s < segments; s++) idx.push(0, ring(1, s + 1), ring(1, s));
  for (let r = 1; r < rings - 1; r++) {
    for (let s = 0; s < segments; s++) {
      const a = ring(r, s), b = ring(r, s + 1), c = ring(r + 1, s + 1), d = ring(r + 1, s);
      idx.push(a, b, c, a, c, d);
    }
  }
  for (let s = 0; s < segments; s++) idx.push(south, ring(rings - 1, s), ring(rings - 1, s + 1));
  const mesh: TriangleMesh = { positions: new Float32Array(pos), normals: new Float32Array(nor), indices: new Uint32Array(idx) };
  if (opts.uv) return sphereWithUvs(mesh, opts.flat ?? false, opts.uv.scale ?? [1, 1]);
  return opts.flat ? unweld(mesh) : mesh;
}

/**
 * Un-welds a UV sphere (every triangle owns its vertices, normals stay the smooth analytic ones unless `flat`) and assigns uvs: u = azimuth
 * from +X toward +Z over 0..1, v = polar angle from the north pole over 0..1. A triangle that straddles the seam gets u + 1 on its low side
 * (repeat wrap does the rest) and a pole vertex takes the mean u of the other two, so no texel smears and no triangle spans the whole texture.
 */
function sphereWithUvs(mesh: TriangleMesh, flat: boolean, scale: readonly [number, number]): TriangleMesh {
  const n = mesh.indices.length;
  const positions = new Float32Array(n * 3);
  const normals = new Float32Array(n * 3);
  const uvs = new Float32Array(n * 2);
  const indices = new Uint32Array(n);
  for (let t = 0; t < n; t += 3) {
    const u: number[] = [];
    const v: number[] = [];
    const pole: boolean[] = [];
    for (let k = 0; k < 3; k++) {
      const i = mesh.indices[t + k]!;
      const x = mesh.normals[i * 3]!, y = mesh.normals[i * 3 + 1]!, z = mesh.normals[i * 3 + 2]!;
      positions.set([mesh.positions[i * 3]!, mesh.positions[i * 3 + 1]!, mesh.positions[i * 3 + 2]!], (t + k) * 3);
      normals.set([x, y, z], (t + k) * 3);
      const isPole = Math.abs(y) > 0.999999;
      pole.push(isPole);
      let a = Math.atan2(z, x) / (2 * Math.PI);
      a -= Math.floor(a);
      u.push(isPole ? 0 : a);
      v.push(Math.acos(Math.min(1, Math.max(-1, y))) / Math.PI);
    }
    const real = [0, 1, 2].filter((k) => !pole[k]);
    const lo = Math.min(...real.map((k) => u[k]!)), hi = Math.max(...real.map((k) => u[k]!));
    if (hi - lo > 0.5) for (const k of real) if (u[k]! < 0.5) u[k] = u[k]! + 1;
    const mean = real.reduce((acc, k) => acc + u[k]!, 0) / real.length;
    for (let k = 0; k < 3; k++) {
      if (pole[k]) u[k] = mean;
      uvs.set([u[k]! * scale[0], v[k]! * scale[1]], (t + k) * 2);
      indices[t + k] = t + k;
    }
  }
  if (flat) {
    const welded = unweld({ positions, normals, indices });
    return { ...welded, uvs };
  }
  return { positions, normals, indices, uvs };
}

/** Duplicate vertices so every triangle has its own, with the geometric normal as the vertex normal. */
export function unweld(mesh: TriangleMesh): TriangleMesh {
  const n = mesh.indices.length;
  const positions = new Float32Array(n * 3);
  const normals = new Float32Array(n * 3);
  const indices = new Uint32Array(n);
  for (let t = 0; t < n; t += 3) {
    const p: number[][] = [];
    for (let k = 0; k < 3; k++) {
      const i = mesh.indices[t + k]!;
      p.push([mesh.positions[i * 3]!, mesh.positions[i * 3 + 1]!, mesh.positions[i * 3 + 2]!]);
    }
    const gn = normalize3(cross3(sub3(p[1] as unknown as Vec3, p[0] as unknown as Vec3), sub3(p[2] as unknown as Vec3, p[0] as unknown as Vec3)));
    for (let k = 0; k < 3; k++) {
      positions.set(p[k]!, (t + k) * 3);
      normals.set(gn, (t + k) * 3);
      indices[t + k] = t + k;
    }
  }
  return { positions, normals, indices };
}

function sub3(a: Vec3, b: Vec3): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

/** Tessellate any schema geometry (except `file`: Node-side loading is in file-geometry.ts) in local space. `uv.matrix` is applied to the uvs after `scale`. */
export function tessellate(geometry: GeometryDesc, opts: TessellateOptions = {}): TriangleMesh {
  const { uv1, ...first } = opts;
  if (uv1) {
    const second = tessellate(geometry, { ...first, uv: uv1 });
    const mesh = tessellate(geometry, first);
    return second.uvs ? { ...mesh, uvs1: second.uvs } : mesh;
  }
  const mesh = tessellateBase(geometry, opts);
  const m = opts.uv?.matrix;
  if (m && mesh.uvs) {
    const uvs = mesh.uvs;
    for (let i = 0; i < uvs.length; i += 2) {
      const u = uvs[i] as number, v = uvs[i + 1] as number;
      uvs[i] = m[0] * u + m[1] * v + m[2];
      uvs[i + 1] = m[3] * u + m[4] * v + m[5];
    }
  }
  return mesh;
}

function tessellateBase(geometry: GeometryDesc, opts: TessellateOptions): TriangleMesh {
  if (opts.uv && geometry.type !== 'quad' && geometry.type !== 'sphere') throw new Error(`tessellate: uvs are only generated for quad and sphere, not '${geometry.type}'`);
  switch (geometry.type) {
    case 'quad':
      return tessellateQuad(geometry.size, opts.uv, geometry.segments);
    case 'box':
      return tessellateBox(geometry.size);
    case 'sphere':
      return tessellateSphere(geometry.radius, geometry.segments, geometry.rings, opts);
    case 'triangles': {
      const positions = Float32Array.from(geometry.positions);
      const indices = Uint32Array.from(geometry.indices);
      const normals = geometry.normals ? Float32Array.from(geometry.normals) : computeVertexNormals(positions, indices);
      return { positions, normals, indices };
    }
    case 'file':
      throw new Error(`tessellate: file geometry '${geometry.path}' must be loaded by the caller`);
  }
}

/** Area-weighted smooth vertex normals (used only when a `triangles` mesh carries none). */
export function computeVertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const acc = new Float64Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const i0 = indices[t]!, i1 = indices[t + 1]!, i2 = indices[t + 2]!;
    const p0: Vec3 = [positions[i0 * 3]!, positions[i0 * 3 + 1]!, positions[i0 * 3 + 2]!];
    const p1: Vec3 = [positions[i1 * 3]!, positions[i1 * 3 + 1]!, positions[i1 * 3 + 2]!];
    const p2: Vec3 = [positions[i2 * 3]!, positions[i2 * 3 + 1]!, positions[i2 * 3 + 2]!];
    const n = cross3(sub3(p1, p0), sub3(p2, p0));
    for (const i of [i0, i1, i2]) for (let k = 0; k < 3; k++) acc[i * 3 + k]! += n[k]!;
  }
  const out = new Float32Array(positions.length);
  for (let i = 0; i < out.length; i += 3) {
    const n = normalize3([acc[i]!, acc[i + 1]!, acc[i + 2]!]);
    out[i] = n[0]; out[i + 1] = n[1]; out[i + 2] = n[2];
  }
  return out;
}

/**
 * World-space triangles for a mesh: tessellate, apply the mesh transform, and flip winding when the transform mirrors.
 * Exporters write exactly this (pbrt/Mitsuba/glTF get identity object transforms; no per-renderer transform maths).
 */
export function meshToWorld(mesh: MeshDesc, opts: TessellateOptions = {}): TriangleMesh {
  return transformMesh(tessellate(mesh.geometry, { ...(mesh.uv ? { uv: mesh.uv } : {}), ...(mesh.uv1 ? { uv1: mesh.uv1 } : {}), ...opts }), mesh.transform);
}

/** Apply a column-major object-to-world matrix to a mesh (normals by the inverse transpose; winding flips on mirror). */
export function transformMesh(local: TriangleMesh, m: Mat4 | undefined, opts: { keepWinding?: boolean } = {}): TriangleMesh {
  if (!m) return local;
  // `keepWinding`: the local mesh is already the mirror twin of an instanced mesh (winding and tangent handedness flipped in local space), so a negative-determinant matrix flips nothing again.
  const mirrors = determinant3(m) < 0 && !opts.keepWinding;
  const n = local.positions.length / 3;
  const positions = new Float32Array(n * 3);
  const normals = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const p = transformPoint(m, [local.positions[i * 3]!, local.positions[i * 3 + 1]!, local.positions[i * 3 + 2]!]);
    const nn = normalize3(transformNormal(m, [local.normals[i * 3]!, local.normals[i * 3 + 1]!, local.normals[i * 3 + 2]!]));
    positions.set(p, i * 3);
    normals.set(nn, i * 3);
  }
  let indices = local.indices;
  if (mirrors) {
    indices = new Uint32Array(local.indices);
    for (let t = 0; t < indices.length; t += 3) {
      const tmp = indices[t + 1]!;
      indices[t + 1] = indices[t + 2]!;
      indices[t + 2] = tmp;
    }
  }
  let tangents: Float32Array | undefined;
  if (local.tangents) {
    // A tangent is a direction (the upper 3x3 of the matrix, renormalised); a mirror flips the winding, so it flips the bitangent sign too.
    const mirror = mirrors ? -1 : 1;
    tangents = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const x = local.tangents[i * 4]!, y = local.tangents[i * 4 + 1]!, z = local.tangents[i * 4 + 2]!;
      const t = normalize3([m[0]! * x + m[4]! * y + m[8]! * z, m[1]! * x + m[5]! * y + m[9]! * z, m[2]! * x + m[6]! * y + m[10]! * z]);
      tangents.set([t[0], t[1], t[2], local.tangents[i * 4 + 3]! * mirror], i * 4);
    }
  }
  return { positions, normals, indices, ...(local.uvs ? { uvs: local.uvs } : {}), ...(local.uvs1 ? { uvs1: local.uvs1 } : {}), ...(tangents ? { tangents } : {}) };
}

/** The mirror twin of a mesh (and of a twin: it is an involution): every triangle's winding flipped and the tangent handedness (w) negated. Instances with a negative-determinant matrix use a twin (`MeshDesc.instances`). */
export function mirrorTwin(mesh: TriangleMesh): TriangleMesh {
  const indices = new Uint32Array(mesh.indices);
  for (let t = 0; t < indices.length; t += 3) {
    const tmp = indices[t + 1]!;
    indices[t + 1] = indices[t + 2]!;
    indices[t + 2] = tmp;
  }
  let tangents: Float32Array | undefined;
  if (mesh.tangents) {
    tangents = new Float32Array(mesh.tangents);
    for (let i = 3; i < tangents.length; i += 4) tangents[i] = -tangents[i]!;
  }
  return { ...mesh, indices, ...(tangents ? { tangents } : {}) };
}

/** Total surface area of a triangle mesh. */
export function surfaceArea(mesh: TriangleMesh): number {
  let a = 0;
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const p = [0, 1, 2].map((k) => {
      const i = mesh.indices[t + k]!;
      return [mesh.positions[i * 3]!, mesh.positions[i * 3 + 1]!, mesh.positions[i * 3 + 2]!] as const;
    }) as [Vec3, Vec3, Vec3];
    const c = cross3(sub3(p[1], p[0]), sub3(p[2], p[0]));
    a += 0.5 * Math.hypot(c[0], c[1], c[2]);
  }
  return a;
}
