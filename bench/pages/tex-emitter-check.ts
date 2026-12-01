/**
 * tex-emitter-check (P1.4c6, V490-V494): textured emitters in next-event estimation. Correctness and noise, no timing.
 *
 * Scene `tex-emitter`: a 1.2 m quad lamp (4 x 4 checker emission, ~110:1 luminance, one coloured cell) 1 m over a Lambertian floor, camera straight down at a
 * floor patch beside the lamp. With `maxDepth` 1 a pixel is direct light only, so it has a closed form:
 *     L = rho / pi * integral over the lamp of  Le(uv) cos(floor) cos(lamp) / r^2  dA
 * evaluated here by a midpoint quadrature (96 x 96 per lamp triangle, through the area-uniform triangle warp) of the lamp's own triangles and uvs, with `Le` the
 * scene copy's `emissionColor * sampleSceneTexture(level 0)` (the CPU twin of the GPU lookup, 1e-2 absolute in the texel).
 *
 *  1. For each scheduler (megakernel, wavefront) and each mode (`off` = BSDF-only V52 baseline, `uniform`, `luminance`): the mean of every 8 x 8 block of the render
 *     against the closed form at the block centre. Reports the mean relative bias, its standard error (spread of the block ratios) and a gate
 *     `|bias| < max(tol, 4 se)`; and the relMSE of single pixels against the closed form (the noise): `noise_ratio_off_<mode>` = relMSE(off) / relMSE(mode), which
 *     must be well above 1 for the NEE modes.
 *  2. Scheduler agreement per pixel (wavefront vs megakernel, same seed, same mode): relMSE and the largest relative difference.
 *  3. Mode agreement on `tex-emitter-d3` (maxDepth 3, inter-reflection): the image mean of `uniform` and `luminance` against `off`, in standard errors of the block spread.
 *
 * The noise gate (`noise_ratio_off_<mode>` > 2) is only applied for spp <= 512 or `sampler=pcg`: the default Owen-Sobol sampler stratifies the BSDF-only estimate of this smooth
 * low-dimensional integrand so well that at 4096 spp uniform NEE is no quieter than it (ratio 1.05; luminance still 2.7x): the ratios are reported at every spp.
 *
 * Args: spp=256  tol=0.01  grid=8 (luminance table side)  scene=tex-emitter  modes=off,uniform,luminance  wf=1  d3=1  quad=96  sampler=owen-sobol|pcg  seed=11  packing=split|packed  refill=batch|inline|ordered (wavefront)
 */
import { buildSceneCopy, sampleSceneTexture, uniformTriangleWeights, type RtTriangleLight } from '@pmndrs/raytracer';
import type { AdapterSummary } from '../runner/contract.ts';
import { getArgs, numberArg, reportError, reportResult, summarizeAdapter } from '../runner/page-client.ts';
import { getScene } from '../scenes/index.ts';
import { sceneDescToCopyInput } from '../scenes/to-scene-copy.ts';
import { PtMegakernelAdapter, type PtAdapterSettings } from '../adapters/pt-megakernel/index.ts';

const problems: string[] = [];
const metrics: Record<string, number> = {};
const note = (m: string) => {
  if (problems.length < 30) problems.push(m);
};
let adapterSummary: AdapterSummary | null = null;

type Mode = 'off' | 'uniform' | 'luminance';
type Rgb = [number, number, number];

/** The closed-form radiance of the floor point seen through pixel centre (px + 0.5, py + 0.5) at maxDepth 1. */
function closedForm(scene: ReturnType<typeof getScene>, quad: number): (px: number, py: number) => Rgb {
  const { copy, input } = (() => {
    const input = sceneDescToCopyInput(scene, { copy: { texturedEmitters: 'uniform' } });
    return { copy: buildSceneCopy(input), input };
  })();
  if (!copy.textures) throw new Error('tex-emitter-check: the scene has no textures');
  const lamp = input.meshNames.indexOf('lamp');
  const mesh = input.meshes[lamp];
  if (!mesh || !mesh.uvs) throw new Error('tex-emitter-check: no lamp mesh with uvs');
  const lights = copy.lights.filter((l): l is RtTriangleLight => l.kind === 'triangle');
  if (lights.length === 0) throw new Error('tex-emitter-check: no triangle lights');
  const floor = scene.materials['floor'];
  if (!floor || floor.type !== 'diffuse') throw new Error('tex-emitter-check: expected a diffuse floor');
  const rho = floor.reflectance;
  const cam = scene.camera;
  if (cam.type !== 'perspective') throw new Error('tex-emitter-check: perspective camera expected');
  const sub = (a: readonly number[], b: readonly number[]): Rgb => [(a[0] as number) - (b[0] as number), (a[1] as number) - (b[1] as number), (a[2] as number) - (b[2] as number)];
  const norm = (a: Rgb): Rgb => {
    const l = Math.hypot(a[0], a[1], a[2]);
    return [a[0] / l, a[1] / l, a[2] / l];
  };
  const cross = (a: Rgb, b: Rgb): Rgb => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const f = norm(sub(cam.target, cam.position));
  const right = norm(cross(f, cam.up as Rgb));
  const up = cross(right, f);
  const tanHalf = Math.tan((cam.yFovDeg * Math.PI) / 360);
  const aspect = scene.film.width / scene.film.height;
  const warp: [number, number][] = [];
  for (let b = 0; b < quad; b++) for (let a = 0; a < quad; a++) warp.push(uniformTriangleWeights((a + 0.5) / quad, (b + 0.5) / quad));
  return (px, py) => {
    const nx = ((px + 0.5) / scene.film.width) * 2 - 1;
    const ny = 1 - ((py + 0.5) / scene.film.height) * 2;
    const dir: Rgb = [f[0] + nx * aspect * tanHalf * right[0] + ny * tanHalf * up[0], f[1] + nx * aspect * tanHalf * right[1] + ny * tanHalf * up[1], f[2] + nx * aspect * tanHalf * right[2] + ny * tanHalf * up[2]];
    const t = (cam.position[1] as number) / -dir[1];
    const p: Rgb = [(cam.position[0] as number) + t * dir[0], 0, (cam.position[2] as number) + t * dir[2]];
    const acc: Rgb = [0, 0, 0];
    for (const light of lights) {
      const m = copy.materials[light.material];
      if (!m) throw new Error('tex-emitter-check: light material missing');
      const idx = [0, 1, 2].map((k) => (mesh.indices as ArrayLike<number>)[light.triangle * 3 + k] as number);
      const uv = idx.map((v) => [(mesh.uvs as ArrayLike<number>)[v * 2] as number, (mesh.uvs as ArrayLike<number>)[v * 2 + 1] as number]) as [number, number][];
      const weight = light.area / warp.length;
      for (const [w1, w2] of warp) {
        const w0 = 1 - w1 - w2;
        const q: Rgb = [light.p0[0] + light.edge1[0] * w1 + light.edge2[0] * w2, light.p0[1] + light.edge1[1] * w1 + light.edge2[1] * w2, light.p0[2] + light.edge1[2] * w1 + light.edge2[2] * w2];
        const d = sub(q, p);
        const r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        const r = Math.sqrt(r2);
        const cosFloor = d[1] / r;
        const cosLamp = -(light.normal[0] * d[0] + light.normal[1] * d[1] + light.normal[2] * d[2]) / r;
        if (!(cosFloor > 0) || !(cosLamp > 0)) continue;
        const tex = sampleSceneTexture(copy.textures as NonNullable<typeof copy.textures>, m.emissionTexture, (uv[0] as number[])[0]! * w0 + (uv[1] as number[])[0]! * w1 + (uv[2] as number[])[0]! * w2, (uv[0] as number[])[1]! * w0 + (uv[1] as number[])[1]! * w1 + (uv[2] as number[])[1]! * w2, 0);
        const k = (weight * cosFloor * cosLamp) / r2;
        for (let c = 0; c < 3; c++) acc[c] = (acc[c] as number) + (m.emissionColor[c] as number) * (tex[c] as number) * k;
      }
    }
    return [(acc[0] * rho[0]) / Math.PI, (acc[1] * rho[1]) / Math.PI, (acc[2] * rho[2]) / Math.PI];
  };
}

async function render(settings: PtAdapterSettings, scene: ReturnType<typeof getScene>, spp: number): Promise<{ data: Float32Array; width: number; height: number; stats: Record<string, number> }> {
  const adapter = new PtMegakernelAdapter(settings);
  await adapter.load(scene);
  const result = await adapter.render({ spp });
  adapter.dispose();
  return { data: result.image.data, width: result.image.width, height: result.image.height, stats: (result.stats ?? {}) as Record<string, number> };
}

const BLOCK = 8;

const LUMA: Rgb = [0.2126, 0.7152, 0.0722];
/** Block mean of the Rec.709 luminance: one value per block for the bias and its standard error (the three channels of a block are strongly correlated, so they are not independent samples). */
function blockLuma(img: { data: Float32Array; width: number }, bx: number, by: number): number {
  return LUMA[0] * blockMean(img, bx, by, 0) + LUMA[1] * blockMean(img, bx, by, 1) + LUMA[2] * blockMean(img, bx, by, 2);
}
const lumaOf = (v: Rgb): number => LUMA[0] * v[0] + LUMA[1] * v[1] + LUMA[2] * v[2];

/** Mean over a BLOCK x BLOCK block (channel c). */
function blockMean(img: { data: Float32Array; width: number }, bx: number, by: number, c: number): number {
  let s = 0;
  for (let y = 0; y < BLOCK; y++) for (let x = 0; x < BLOCK; x++) s += img.data[((by * BLOCK + y) * img.width + bx * BLOCK + x) * 4 + c] as number;
  return s / (BLOCK * BLOCK);
}

try {
  const args = getArgs();
  const spp = numberArg(args, 'spp', 256);
  const tol = numberArg(args, 'tol', 0.01);
  const grid = numberArg(args, 'grid', 8);
  const quad = numberArg(args, 'quad', 96);
  const wavefront = numberArg(args, 'wf', 1) !== 0;
  const d3 = numberArg(args, 'd3', 1) !== 0;
  const sceneName = args['scene'] ?? 'tex-emitter';
  const modes = (args['modes'] ?? 'off,uniform,luminance').split(',') as Mode[];
  if (!navigator.gpu) throw new Error('navigator.gpu is undefined: no WebGPU in this browser.');
  const gpu = await navigator.gpu.requestAdapter();
  if (!gpu) throw new Error('requestAdapter() returned null: no usable GPU.');
  adapterSummary = summarizeAdapter(gpu);

  const scene = getScene(sceneName);
  const cf = closedForm(scene, quad);
  const blocks = scene.film.width / BLOCK;
  const cfBlock: Rgb[] = [];
  const cfPixel: Rgb[] = [];
  for (let by = 0; by < blocks; by++) {
    for (let bx = 0; bx < blocks; bx++) {
      // At the block's own centre (between its four middle pixels) for the block mean, and at the centre of the pixel (BLOCK / 2, BLOCK / 2) for the single-pixel noise.
      cfBlock.push(cf(bx * BLOCK + BLOCK / 2 - 0.5, by * BLOCK + BLOCK / 2 - 0.5));
      cfPixel.push(cf(bx * BLOCK + BLOCK / 2, by * BLOCK + BLOCK / 2));
    }
  }
  metrics['closed_form_mean_g'] = cfBlock.reduce((s, v) => s + v[1], 0) / cfBlock.length;

  // `packing=split|packed` (scene copy packing, default packed), `refill=batch|inline|ordered` (the wavefront's refill mode; the megakernel ignores it).
  const base: PtAdapterSettings = {
    ...(args['sampler'] ? { sampler: args['sampler'] as 'pcg' | 'owen-sobol' } : {}),
    ...(args['packing'] ? { scenePacking: args['packing'] as 'split' | 'packed' } : {}),
  };
  const refill = args['refill'] as 'batch' | 'inline' | 'ordered' | undefined;
  const seed0 = numberArg(args, 'seed', 11);
  const gateNoise = spp <= 512 || args['sampler'] === 'pcg';
  const settingsOf = (mode: Mode, scheduler: 'megakernel' | 'wavefront', seed: number): PtAdapterSettings => ({ ...base, seed, scheduler, ...(scheduler === 'wavefront' && refill ? { refill } : {}), ...(mode === 'off' ? {} : { texEmitters: mode, texEmitterGrid: grid }) });
  const seedOf = (mode: Mode) => seed0 + 12 * modes.indexOf(mode);
  const renders = new Map<string, Awaited<ReturnType<typeof render>>>();
  const noise = new Map<string, number>();
  for (const scheduler of wavefront ? (['megakernel', 'wavefront'] as const) : (['megakernel'] as const)) {
    for (const mode of modes) {
      const img = await render(settingsOf(mode, scheduler, seedOf(mode)), scene, spp);
      renders.set(`${scheduler}/${mode}`, img);
      const tag = `${scheduler}_${mode}`;
      // Block means against the closed form.
      let sum = 0;
      let sumSq = 0;
      let n = 0;
      let worst = 0;
      for (let by = 0; by < blocks; by++) {
        for (let bx = 0; bx < blocks; bx++) {
          const ratio = blockLuma(img, bx, by) / lumaOf(cfBlock[by * blocks + bx] as Rgb) - 1;
          sum += ratio;
          sumSq += ratio * ratio;
          n++;
          worst = Math.max(worst, Math.abs(ratio));
        }
      }
      const bias = sum / n;
      const se = Math.sqrt(Math.max(sumSq / n - bias * bias, 0) / n);
      metrics[`${tag}_rel_bias`] = bias;
      metrics[`${tag}_rel_bias_se`] = se;
      metrics[`${tag}_block_worst`] = worst;
      const bad = Math.abs(bias) > Math.max(tol, 4 * se);
      metrics[`${tag}_mismatch`] = bad ? 1 : 0;
      if (bad) note(`${tag}: mean relative deviation from the closed form ${bias.toExponential(2)} (se ${se.toExponential(2)}, tol ${tol})`);
      // Pixel noise: relMSE of single pixels (probe pixel at each block centre) against the closed form.
      let se2 = 0;
      let ss = 0;
      for (let by = 0; by < blocks; by++) {
        for (let bx = 0; bx < blocks; bx++) {
          const want = cfPixel[by * blocks + bx] as Rgb;
          const px = bx * BLOCK + BLOCK / 2;
          const py = by * BLOCK + BLOCK / 2;
          for (let c = 0; c < 3; c++) {
            const d = (img.data[(py * img.width + px) * 4 + c] as number) - (want[c] as number);
            se2 += d * d;
            ss += (want[c] as number) ** 2;
          }
        }
      }
      noise.set(tag, se2 / ss);
      metrics[`${tag}_relmse`] = se2 / ss;
    }
  }
  for (const scheduler of wavefront ? (['megakernel', 'wavefront'] as const) : (['megakernel'] as const)) {
    for (const mode of modes) {
      if (mode === 'off') continue;
      const ratio = (noise.get(`${scheduler}_off`) ?? NaN) / (noise.get(`${scheduler}_${mode}`) ?? NaN);
      metrics[`${scheduler}_noise_ratio_off_${mode}`] = ratio;
      if (gateNoise && !(ratio > 2)) {
        metrics[`${scheduler}_${mode}_mismatch`] = 1;
        note(`${scheduler} ${mode}: NEE is not much quieter than BSDF-only (relMSE ratio ${ratio.toFixed(2)}, want > 2)`);
      }
    }
  }
  if (modes.includes('uniform') && modes.includes('luminance')) {
    for (const scheduler of wavefront ? (['megakernel', 'wavefront'] as const) : (['megakernel'] as const)) metrics[`${scheduler}_noise_ratio_uniform_luminance`] = (noise.get(`${scheduler}_uniform`) ?? NaN) / (noise.get(`${scheduler}_luminance`) ?? NaN);
  }

  // 2. Scheduler agreement, per pixel.
  if (wavefront) {
    for (const mode of modes) {
      const a = renders.get(`megakernel/${mode}`) as NonNullable<ReturnType<typeof renders.get>>;
      const b = renders.get(`wavefront/${mode}`) as NonNullable<ReturnType<typeof renders.get>>;
      let se2 = 0;
      let ss = 0;
      let worst = 0;
      for (let i = 0; i < a.data.length; i += 4) {
        let mx = 0;
        let dm = 0;
        for (let c = 0; c < 3; c++) {
          const d = (b.data[i + c] as number) - (a.data[i + c] as number);
          se2 += d * d;
          ss += (a.data[i + c] as number) ** 2;
          mx = Math.max(mx, Math.abs(a.data[i + c] as number));
          dm = Math.max(dm, Math.abs(d));
        }
        worst = Math.max(worst, dm / Math.max(mx, 1e-6));
      }
      metrics[`wf_vs_mk_${mode}_relmse`] = se2 / ss;
      metrics[`wf_vs_mk_${mode}_max_rel_px`] = worst;
      if (!(se2 / ss < 1e-9)) {
        metrics[`wf_vs_mk_${mode}_mismatch`] = 1;
        note(`${mode}: wavefront vs megakernel relMSE ${(se2 / ss).toExponential(2)}, worst pixel ${worst.toExponential(2)}`);
      }
    }
  }

  // 3. Mode agreement with inter-reflection (maxDepth 3).
  if (d3) {
    const scene3 = getScene(`${sceneName}-d3`);
    const imgs = new Map<Mode, Awaited<ReturnType<typeof render>>>();
    for (const mode of modes) imgs.set(mode, await render(settingsOf(mode, 'megakernel', seedOf(mode)), scene3, spp));
    const ref = imgs.get('off');
    if (ref) {
      for (const mode of modes) {
        if (mode === 'off') continue;
        const img = imgs.get(mode) as NonNullable<ReturnType<typeof imgs.get>>;
        let sum = 0;
        let sumSq = 0;
        let n = 0;
        for (let by = 0; by < blocks; by++) {
          for (let bx = 0; bx < blocks; bx++) {
            const v = blockLuma(img, bx, by) / blockLuma(ref, bx, by) - 1;
            sum += v;
            sumSq += v * v;
            n++;
          }
        }
        const bias = sum / n;
        const se = Math.sqrt(Math.max(sumSq / n - bias * bias, 0) / n);
        metrics[`d3_${mode}_vs_off_rel_diff`] = bias;
        metrics[`d3_${mode}_vs_off_rel_diff_se`] = se;
        const bad = Math.abs(bias) > Math.max(tol, 4 * se);
        metrics[`d3_${mode}_mismatch`] = bad ? 1 : 0;
        if (bad) note(`d3 ${mode} vs off: mean relative difference ${bias.toExponential(2)} (se ${se.toExponential(2)}, tol ${tol})`);
      }
    }
  }
  const total = Object.entries(metrics).filter(([k]) => k.endsWith('_mismatch')).reduce((sum, [, v]) => sum + v, 0);
  reportResult({ scene: 'tex-emitter-check', renderer: 'ours', config: { spp, tol, grid, quad, scene: sceneName, modes: modes.join(','), sampler: args['sampler'] ?? 'owen-sobol', seed: seed0 }, valid: true, metrics: { ...metrics, mismatches: total }, notes: { problems } }, { adapter: adapterSummary, deviceErrors: [] });
} catch (error) {
  reportError(error, { adapter: adapterSummary, deviceErrors: [] });
}
