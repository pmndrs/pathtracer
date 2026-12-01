/**
 * WGSL twin of `thinfilm.ts` (OpenPBR thin film, P2.27). Compiled into the kernel only when `PtMaterialFeatures.thinFilm` is set (`ptBsdfWgsl`
 * with `thinFilm` for the conductor, `ptLayeredWgsl` with `film` for the dielectric interface, albedo layering). The integrator writes the
 * private `ptFilm` = (weight, thickness in micrometres, ior) once per vertex from the material record (`ptMaterialFilm`).
 * Needs `ptBsdfWgsl` before it (`ptFrComplex`, `ptFrDielectric`).
 */
export function ptThinFilmWgsl(spectral = false): string {
  if (spectral) return ptThinFilmSpectralWgsl();
  return /* wgsl */ `
var<private> ptFilm: vec3f;
const PT_FILM_WHITE: vec3f = vec3f(1.2047843, 0.9483008, 0.9088427);

fn ptMaterialFilm(id: u32) -> vec3f {
  let h1 = rtSceneTable[1];
  let slot = select(h1.x, id, id < h1.x);
  return bitcast<vec3f>(rtSceneTable[h1.y + slot * 8u + 7u].yzw);
}
fn ptFilmActive() -> bool { return ptFilm.x > 0.0 && ptFilm.y > 0.0; }
fn ptFilmFresnelDiel(c: f32, na: f32, nb: f32) -> f32 {
  let eta = nb / na;
  let s2 = (1.0 - c * c) / (eta * eta);
  if (s2 >= 1.0) { return 1.0; }
  let ct = sqrt(1.0 - s2);
  let rp = (eta * c - ct) / (eta * c + ct);
  let rs = (c - eta * ct) / (c + eta * ct);
  return 0.5 * (rp * rp + rs * rs);
}
fn ptFilmSensitivity(opd: f32, shift: vec3f) -> vec3f {
  let phase = 2.0 * PT_PI * opd * 1.0e-9;
  let val = vec3f(5.4856e-13, 4.4201e-13, 5.2481e-13);
  let pos = vec3f(1.6810e+06, 1.7953e+06, 2.2084e+06);
  let vr = vec3f(4.3278e+09, 9.3046e+09, 6.6121e+09);
  var xyz = val * sqrt(2.0 * PT_PI * vr) * cos(pos * phase + shift) * exp(-phase * phase * vr);
  xyz.x = xyz.x + 9.7470e-14 * sqrt(2.0 * PT_PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
  xyz = xyz / 1.0685e-7;
  let rgb = vec3f(
    3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
    -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z,
    0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z);
  return rgb / PT_FILM_WHITE;
}
// Airy reflectance of the film on a base of normal-incidence reflectance f0 (per channel), outside IOR 1.
fn ptFilmAiry(cos1: f32, f0In: vec3f) -> vec3f {
  let th = ptFilm.y * 1000.0;
  let t = clamp(th / 30.0, 0.0, 1.0);
  let eta2 = 1.0 + (ptFilm.z - 1.0) * (t * t * (3.0 - 2.0 * t));
  let c1 = clamp(cos1, 0.0, 1.0);
  let cos2Sq = 1.0 - (1.0 - c1 * c1) / (eta2 * eta2);
  if (cos2Sq < 0.0) { return vec3f(1.0); }
  let cos2 = sqrt(cos2Sq);
  let R12 = ptFilmFresnelDiel(c1, 1.0, eta2);
  let T121 = 1.0 - R12;
  let phi21b = PT_PI - select(0.0, PT_PI, eta2 < 1.0);
  let opd = 2.0 * eta2 * th * cos2;
  let f0 = clamp(f0In, vec3f(0.0), vec3f(0.9999));
  let s = sqrt(f0);
  let baseIor = (vec3f(1.0) + s) / (vec3f(1.0) - s);
  let R23 = vec3f(ptFilmFresnelDiel(cos2, eta2, baseIor.x), ptFilmFresnelDiel(cos2, eta2, baseIor.y), ptFilmFresnelDiel(cos2, eta2, baseIor.z));
  let phi = vec3f(phi21b) + select(vec3f(0.0), vec3f(PT_PI), baseIor < vec3f(eta2));
  let R123 = clamp(R12 * R23, vec3f(1e-12), vec3f(0.9999));
  let r123 = sqrt(R123);
  let Rs = T121 * T121 * R23 / (vec3f(1.0) - R123);
  var I = vec3f(R12) + Rs;
  var Cm = Rs - vec3f(T121);
  for (var m = 1; m <= 2; m = m + 1) {
    Cm = Cm * r123;
    I = I + Cm * 2.0 * ptFilmSensitivity(f32(m) * opd, f32(m) * phi);
  }
  return clamp(I, vec3f(0.0), vec3f(1.0));
}
// The Fresnel with the film at the coverage weight; noFilm is the plain material's at the same angle.
fn ptFilmMix(noFilm: vec3f, c: f32, f0: vec3f) -> vec3f {
  if (!ptFilmActive()) { return noFilm; }
  return noFilm + ptFilm.x * (ptFilmAiry(c, f0) - noFilm);
}
fn ptFrConductor(c: f32, eta: vec3f, k: vec3f) -> vec3f {
  let F = ptFrComplex(c, eta, k);
  if (!ptFilmActive()) { return F; }
  let e1 = eta - vec3f(1.0);
  let e2 = eta + vec3f(1.0);
  return ptFilmMix(F, c, (e1 * e1 + k * k) / (e2 * e2 + k * k));
}
// The dielectric interface's Fresnel per channel (layered top): plain or with the film.
fn ptFilmF(c: f32, ior: f32) -> vec3f {
  let F = ptFrDielectric(c, ior);
  if (!ptFilmActive()) { return vec3f(F); }
  let t = (ior - 1.0) / (ior + 1.0);
  return ptFilmMix(vec3f(F), c, vec3f(t * t));
}
`;
}

/**
 * P5.s6 (DIVERGES V570): in the spectral mode the vec3 lanes are the path's wavelengths (`ptLam`), so the film is the exact Airy sum per lane
 * (the formula of `bench/metrics/thinfilm-airy.ts`: complex Fresnel amplitudes at both interfaces for s and p, unpolarised mean, the base's complex
 * IOR at that lane) instead of the Fourier-space RGB fit, whose CIE curves mean nothing for a single wavelength. No thickness fade: the exact sum
 * is right down to zero thickness.
 */
function ptThinFilmSpectralWgsl(): string {
  return /* wgsl */ `
var<private> ptFilm: vec3f;

fn ptMaterialFilm(id: u32) -> vec3f {
  let h1 = rtSceneTable[1];
  let slot = select(h1.x, id, id < h1.x);
  return bitcast<vec3f>(rtSceneTable[h1.y + slot * 8u + 7u].yzw);
}
fn ptFilmActive() -> bool { return ptFilm.x > 0.0 && ptFilm.y > 0.0; }
fn ptFilmPol(r12: vec2f, r23: vec2f, ph: vec2f) -> f32 {
  let r = ptCDiv(r12 + ptCMul(r23, ph), vec2f(1.0, 0.0) + ptCMul(ptCMul(r12, r23), ph));
  return dot(r, r);
}
// Unpolarised reflectance of the film (index ptFilm.z, thickness ptFilm.y micrometres, outside IOR 1) on the base n3 = n + i k at wavelength lam (nm).
fn ptFilmAiry1(c0: f32, n3: vec2f, lam: f32) -> f32 {
  let c1 = clamp(c0, 0.0, 1.0);
  let sin1 = sqrt(max(0.0, 1.0 - c1 * c1));
  let n2 = ptFilm.z;
  let q2 = sin1 / n2;
  let c2 = ptCSqrt(vec2f(1.0 - q2 * q2, 0.0));
  let q3 = ptCDiv(vec2f(sin1, 0.0), n3);
  let c3 = ptCSqrt(vec2f(1.0, 0.0) - ptCMul(q3, q3));
  let del = (4.0 * PT_PI * n2 * ptFilm.y * 1000.0 / lam) * c2;
  let ph = exp(-del.y) * vec2f(cos(del.x), sin(del.x));
  let a = vec2f(c1, 0.0);
  let b = n2 * c2;
  let d = ptCMul(n3, c3);
  let rs12 = ptCDiv(a - b, a + b);
  let rs23 = ptCDiv(b - d, b + d);
  let e = vec2f(n2 * c1, 0.0);
  let g = ptCMul(n3, c2);
  let h = n2 * c3;
  let rp12 = ptCDiv(e - c2, e + c2);
  let rp23 = ptCDiv(g - h, g + h);
  return clamp(0.5 * (ptFilmPol(rs12, rs23, ph) + ptFilmPol(rp12, rp23, ph)), 0.0, 1.0);
}
fn ptFilmAiryLam(c: f32, eta: vec3f, k: vec3f) -> vec3f {
  return vec3f(ptFilmAiry1(c, vec2f(eta.x, k.x), ptLam.x), ptFilmAiry1(c, vec2f(eta.y, k.y), ptLam.y), ptFilmAiry1(c, vec2f(eta.z, k.z), ptLam.z));
}
fn ptFrConductor(c: f32, eta: vec3f, k: vec3f) -> vec3f {
  let F = ptFrComplex(c, eta, k);
  if (!ptFilmActive()) { return F; }
  return F + ptFilm.x * (ptFilmAiryLam(c, eta, k) - F);
}
// The dielectric interface's Fresnel per lane (layered top): plain or with the film (a real base IOR).
fn ptFilmF(c: f32, ior: f32) -> vec3f {
  let F = vec3f(ptFrDielectric(c, ior));
  if (!ptFilmActive()) { return F; }
  return F + ptFilm.x * (ptFilmAiryLam(c, vec3f(ior), vec3f(0.0)) - F);
}
`;
}
