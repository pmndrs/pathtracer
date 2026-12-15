import type { Caps } from '@pmndrs/raytracer';
import { ptMegakernelWgsl, type PtMegakernelOptions } from '../integrator/megakernel.ts';
import { ptApplyMode } from '../integrator/modes.ts';
import { resolveIntegratorOptions } from '../integrator/integrator-wgsl.ts';
import { ptwfAutoPolicy, type PtwfAutoChoice, type PtwfAutoInput } from './auto-policy.ts';

/** What `ptwfAutoPolicyForKernel` fills in itself from the kernel options. */
export type PtwfAutoKernelInput = Omit<PtwfAutoInput, 'kernelBytes' | 'media' | 'materials' | 'frame'>;

export interface PtwfAutoKernelChoice extends PtwfAutoChoice {
  /** The megakernel's WGSL size in bytes for these options (mode applied): what the size rule read. */
  kernelBytes: number;
}

/**
 * P5.v12 (V800): `ptwfAutoPolicy` for a caller that has the kernel OPTIONS, not the kernel text. It builds the megakernel's WGSL once (`ptApplyMode`, so the mode's preset and D38's media defaults are in the
 * text, as `PtMegakernel.create` would compile it) and passes what the policy needs and callers forget: `kernelBytes` (the size rule, D26 / D32), `media` (`integrator.volumes`: the media rule),
 * `frame` (`integrator.frame`) and `materials` (the compile-heavy rule). `input` is the rest (film, `maxDepth`, `subgroups`, `triangles`, `limits` ...). Spread the result like `ptwfAutoPolicy`'s.
 * Building the text costs a few ms on the CPU (no GPU work); a caller that already has `kernel.wgslBytes` can pass `kernelBytes` to `ptwfAutoPolicy` itself.
 */
export function ptwfAutoPolicyForKernel(caps: Caps, options: PtMegakernelOptions, input: PtwfAutoKernelInput): PtwfAutoKernelChoice {
  const applied = ptApplyMode(options);
  const kernelBytes = ptMegakernelWgsl(caps, applied).length;
  const resolved = resolveIntegratorOptions({ ...applied.integrator, ...(applied.textures ? { textures: true } : {}) });
  const materials = applied.integrator?.materials;
  const choice = ptwfAutoPolicy({
    ...input,
    kernelBytes,
    frame: resolved.frame,
    ...(resolved.volumes ? { media: true } : {}),
    ...(materials ? { materials } : {}),
  });
  return { ...choice, kernelBytes };
}
