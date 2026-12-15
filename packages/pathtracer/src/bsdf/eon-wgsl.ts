/**
 * S12: WGSL twin of `eon.ts` (the energy-preserving Oren-Nayar diffuse lobe, OpenPBR `base_diffuse_roughness`; DIVERGES V840). Emitted only when a kernel compiles
 * `diffRough` (`PtBsdfOptions.diffRough`); needs `PT_PI`. Keep line for line with the TypeScript.
 */
import { EON_C1, EON_G_AVG } from './eon.ts';

/** A float literal that WGSL parses as f32 and the TypeScript twin reads back identically (shortest round-trip digits of the f32 value). */
const lit = (x: number): string => {
  const s = String(Math.fround(x));
  return s.includes('.') || s.includes('e') ? s : `${s}.0`;
};

export function ptEonWgsl(): string {
  return /* wgsl */ `
const PT_EON_C1: f32 = ${lit(EON_C1)};
const PT_EON_GAVG: f32 = ${lit(EON_G_AVG)};

// Directional albedo (rho = 1) of the Fujii term: A + B * G(mu).
fn ptEonG(mu0: f32) -> f32 {
    let mu = clamp(mu0, 1e-6, 1.0);
    let s = sqrt(max(0.0, 1.0 - mu * mu));
    let s3 = s * s * s;
    let j = acos(mu) * 0.5 - s * mu * 0.5 - s3 / 3.0 + (1.0 / mu - 1.0) * (1.0 - s3) / 3.0;
    return 2.0 * s * j / PT_PI;
}

fn ptEonF(rho: vec3f, sigma: f32, wo: vec3f, wi: vec3f) -> vec3f {
    let a = 1.0 / (1.0 + PT_EON_C1 * sigma);
    let b = sigma * a;
    let mi = abs(wi.z);
    let mo = abs(wo.z);
    let sNum = wi.x * wo.x + wi.y * wo.y;
    var st = sNum;
    if (sNum > 0.0) {
        st = sNum / max(max(mi, mo), 1e-6);
    }
    let on = a + b * st;
    let eAvg = a + b * PT_EON_GAVG;
    let comp = ((1.0 - (a + b * ptEonG(mi))) * (1.0 - (a + b * ptEonG(mo)))) / (PT_PI * max(1.0 - eAvg, 1e-6));
    let rms = rho * rho * eAvg / (vec3f(1.0) - rho * (1.0 - eAvg));
    return rho / PT_PI * on + rms * comp;
}

// The roughness sigma of the layered Lambert base (module private, set by the integrator once per vertex from the material record).
var<private> ptDr: f32;
fn ptDiffBase(rho: vec3f, wo: vec3f, wi: vec3f) -> vec3f {
    if (ptDr > 0.0) {
        return ptEonF(rho, ptDr, wo, wi);
    }
    return rho / PT_PI;
}

// A diffuse lobe's value: Lambert unless the roughness sigma (alpha.x of a PT_BSDF_DIFFUSE) is above 0.
fn ptDiffuseF(p: PtBsdfParams, wo: vec3f, wi: vec3f) -> vec3f {
    if (p.alpha.x > 0.0) {
        return ptEonF(p.reflectance, p.alpha.x, wo, wi);
    }
    return p.reflectance / PT_PI;
}
`;
}
