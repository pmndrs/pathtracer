/**
 * Render tests as data (P0.33, ThreeRT's idea of a test = {features, analytic, region, tolerance}).
 *
 * A render test names the scene it renders, the renderer features it needs (a renderer without them reports `unsupported`, never a
 * fake pass or fail), an analytic expectation (closed-form image or uniform value), the region of the frame the expectation covers and
 * the tolerance. `evaluateRenderTest` is pure: it takes the renderer's `FeatureSupport`, the scene and the final image, and returns a
 * status plus the text of the verdict, so a report, the viewer and a unit test read the same thing.
 *
 * The format starts with three existing closed-form checks (`render-tests.ts`); the other checks (`checkUniform` / `checkMean` /
 * `checkMaskedImage` calls spread over the agreement scripts) move over as they are touched, nothing is migrated wholesale.
 */
import type { FeatureSupport, Image } from '../src/adapter.ts';
import type { SceneDesc } from '../scenes/schema.ts';
import { checkMaskedImage, checkMean, checkUniform } from './analytic.ts';

/** What the renderer must support for the test to mean anything. Absent fields need nothing. */
export interface RenderTestFeatures {
  materials?: ReadonlyArray<FeatureSupport['materials'][number]>;
  emissiveMeshes?: boolean;
  directionalLight?: boolean;
  punctualLight?: boolean;
  environment?: ReadonlyArray<'uniform' | 'hdri'>;
  /** The test compares raw linear output: the renderer must be able to turn its denoiser / tonemapper off. */
  rawOutput?: boolean;
}

export type RenderTestExpectation =
  /** Every pixel of the region reads `value` (number or RGB). */
  | { kind: 'uniform'; value: number | readonly [number, number, number] }
  /** Per-pixel closed form for the whole frame (RGB triples, NaN = pixel not covered by the test), built from the scene. */
  | { kind: 'image'; expected: (scene: SceneDesc) => Float32Array; channel?: number };

/** The part of the frame the expectation covers (inclusive-exclusive pixel box; absent = the whole frame). NaN pixels of an `image` expectation are dropped on top. */
export interface RenderTestRegion {
  name: string;
  box?: { x0: number; y0: number; x1: number; y1: number };
}

export interface RenderTestTolerance {
  /** Relative deviation allowed for the mean over the region (uniform) or the |mean relative deviation| (image). */
  mean: number;
  /** Relative deviation allowed for every single pixel (uniform only; absent = not gated, like the quad-light check where noise leaves outliers). */
  pixel?: number;
}

export interface RenderTest {
  id: string;
  /** Scene name (`getScene`). */
  scene: string;
  description: string;
  features: RenderTestFeatures;
  analytic: RenderTestExpectation;
  region: RenderTestRegion;
  tolerance: RenderTestTolerance;
}

export type RenderTestStatus = 'pass' | 'fail' | 'unsupported';

export interface RenderTestResult {
  status: RenderTestStatus;
  /** One line, the form the agreement tables already print. */
  detail: string;
  /** For `unsupported`: the features the renderer lacks. */
  missing?: string[];
}

const sci = (v: number): string => (Number.isFinite(v) ? v.toExponential(2) : '-');

/** Features the test needs that the renderer does not offer (empty = supported). */
export function missingFeatures(need: RenderTestFeatures, have: FeatureSupport): string[] {
  const missing: string[] = [];
  for (const m of need.materials ?? []) if (!have.materials.includes(m)) missing.push(`material ${m}`);
  if (need.emissiveMeshes && !have.emissiveMeshes) missing.push('emissive meshes');
  if (need.directionalLight && !have.directionalLight) missing.push('directional light');
  if (need.punctualLight && !have.punctualLight) missing.push('point / spot light');
  for (const e of need.environment ?? []) if (!have.environment.includes(e)) missing.push(`${e} environment`);
  if (need.rawOutput && !have.rawOutput) missing.push('raw output');
  return missing;
}

/** Crops an image to the test's region (the whole frame when there is no box). */
function cropToRegion(image: Image, region: RenderTestRegion): Image {
  const b = region.box;
  if (!b) return image;
  const w = b.x1 - b.x0, h = b.y1 - b.y0;
  if (w <= 0 || h <= 0 || b.x0 < 0 || b.y0 < 0 || b.x1 > image.width || b.y1 > image.height) throw new Error(`render test region "${region.name}" is outside the ${image.width}x${image.height} image`);
  const data = new Float32Array(w * h * image.channels);
  for (let y = 0; y < h; y++) data.set(image.data.subarray(((b.y0 + y) * image.width + b.x0) * image.channels, ((b.y0 + y) * image.width + b.x1) * image.channels), y * w * image.channels);
  return { width: w, height: h, channels: image.channels, data };
}

export function evaluateRenderTest(test: RenderTest, ctx: { scene: SceneDesc; features: FeatureSupport; image: Image }): RenderTestResult {
  const missing = missingFeatures(test.features, ctx.features);
  if (missing.length > 0) return { status: 'unsupported', detail: `unsupported: renderer lacks ${missing.join(', ')}`, missing };
  const region = test.region.name === 'frame' && !test.region.box ? '' : ` [${test.region.name}]`;
  const tol = test.tolerance;
  if (test.analytic.kind === 'uniform') {
    const image = cropToRegion(ctx.image, test.region);
    const value = test.analytic.value;
    const e0 = typeof value === 'number' ? value : value[0];
    const mean = checkMean(image, value, tol.mean, { relative: true });
    if (tol.pixel === undefined) {
      return { status: mean.ok ? 'pass' : 'fail', detail: `expected ${e0}${region} (mean only, tol ${tol.mean}): mean ${mean.mean[0].toFixed(5)}, mean rel dev ${sci(Math.abs(mean.maxDeviation))} -> ${mean.ok ? 'PASS' : 'FAIL (mean out of tolerance)'}` };
    }
    const uniform = checkUniform(image, value, tol.pixel, { relative: true });
    const ok = uniform.ok && mean.ok;
    return {
      status: ok ? 'pass' : 'fail',
      detail: `expected ${e0}${region} (tol ${tol.pixel}): mean ${uniform.mean[0].toFixed(5)}, mean rel dev ${sci(Math.abs(mean.maxDeviation))}, max pixel rel dev ${sci(uniform.maxDeviation)} -> ${ok ? 'PASS' : `FAIL (pixels ${uniform.ok ? 'ok' : 'out of tolerance'}, mean ${mean.ok ? 'ok' : 'out of tolerance'})`}`,
    };
  }
  const expected = test.analytic.expected(ctx.scene);
  const box = test.region.box;
  if (box) {
    // outside the box the expectation is dropped (NaN), inside it is kept as is
    const masked = new Float32Array(expected);
    for (let y = 0; y < ctx.image.height; y++) for (let x = 0; x < ctx.image.width; x++) {
      if (x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1) continue;
      const i = (y * ctx.image.width + x) * 3;
      masked[i] = masked[i + 1] = masked[i + 2] = NaN;
    }
    return reportMasked(ctx.image, masked, tol.mean, test.analytic.channel, region);
  }
  return reportMasked(ctx.image, expected, tol.mean, test.analytic.channel, region);
}

function reportMasked(image: Image, expected: Float32Array, tol: number, channel: number | undefined, region: string): RenderTestResult {
  const r = checkMaskedImage(image, expected, tol, channel === undefined ? {} : { channel });
  return { status: r.ok ? 'pass' : 'fail', detail: `closed form over ${r.n} plane pixels${region}: mean ${r.meanTest.toFixed(5)} vs ${r.meanExpected.toFixed(5)}, mean rel dev ${sci(r.meanRelDev)} -> ${r.ok ? 'PASS' : 'FAIL'}` };
}
