/**
 * The path tracer's BSDF as the `bsdf: 'external'` hook of `@pmndrs/raytracer`'s `rtShade` (P1.3a).
 */

/**
 * WGSL of `fn rtShadeBsdf(p: RtShadePoint, wi: vec3f) -> vec3f` for `rtModuleWgsl(caps, { scene, shade: { bsdf: 'external' } })`:
 * `ptBsdfEval(ptBsdfFromMaterial(p.material), wo, wi).f` in the shading frame of `p.normal` (f without the cosine, as `rtShade` wants it).
 *
 * It only calls into the pt BSDF text, so append it to a shader that also has `ptBsdfWgsl()` and the LEGACY adapter `ptBsdfAdapterWgsl()`
 * (no OpenPBR table: that adapter's `ptBsdfFromMaterial` takes a second argument). Declaration order is free in WGSL; the text has no
 * `enable` line and no bindings. A non-metal then shades as pure Lambert (the legacy adapter), where the builtin hook adds a 4% specular lobe.
 */
export function ptShadeBsdfHook(): string {
  return /* wgsl */ `
fn rtShadeBsdf(p: RtShadePoint, wi: vec3f) -> vec3f {
    let frame = ptFrameFromNormal(p.normal);
    return ptBsdfEval(ptBsdfFromMaterial(p.material), ptToLocal(frame, p.wo), ptToLocal(frame, wi)).f;
}
`;
}
