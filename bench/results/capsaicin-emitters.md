# Emitters in Capsaicin vs ours (P0.31, issue #49), 2026-12-18 (corrected the same day, P0.31b)

What anyone exporting a scene with lights to AMD Capsaicin v1.3 (`914b915`) needs to know, the GI tools included. It comes from the P0.31 runs on the RTX 3060 laptop:
`bench/references/capsaicin.ts`, `capsaicin-compare.ts` and `bench/results/capsaicin-p0.31.md`. DIVERGES V971 (emitters) and V972 (units).

## Conventions that differ

| what | ours (pathtracer, `bench/scenes/schema.ts`) | Capsaicin / gfx | what the driver does |
|---|---|---|---|
| emissive mesh sides | one-sided (front face, along the stored normal) unless `twoSided` | both faces always emit | a black twin 5e-5 m behind every one-sided emitter (`CAPSAICIN_TWIN` overrides, `0` = off) |
| emitted quantity | radiance `L` (W sr⁻¹ m⁻²), glTF `emissiveFactor` x `KHR_materials_emissive_strength` | the same radiance | none needed: closed forms match |
| directional light | irradiance `E` (W/m²) = glTF `intensity`, 1:1 | glTF `intensity` read as lux, divided by 683 | intensity x 683 |
| point / spot | not exported | intensity x 4 pi / 683 | the driver throws (unmapped) |
| environment | constant radiance / PFM map | RGBE `.hdr` only, resampled to a cubemap | constant 64 x 32 RGBE map; RGBE quantises 2.3 to 2.296875 |
| dim emitters | every emitter is a light | `low_emission_area_lights_disable` drops lights under `low_emission_threshold` (luminance) | defaults kept; our scenes' lamps are far above it |

## Measurements (P0.31b, quad-light, `capsaicin-lambert`, 1024 spp, maxDepth 1)

A black twin behind a one-sided emitter works in Capsaicin, exactly as it does in tgpt. Plane against the closed form (plain mask: only pixels that see the plane):

| variant | all strategies | NEE only | BSDF only (no NEE) |
|---|---|---|---|
| no twin (both faces emit; mask dilated 2 px, else the glowing back face counts) | -0.04% | -0.05% | -0.04% |
| twin 1 mm behind | -0.04% | -0.04% | -0.04% |
| twin 1 mm behind, node first in the scene | -0.04% | | |
| twin 5 m away (nowhere near the light) | -0.04% | | |

The back face matters only where something sees it: without the twin, 3006 pixels that see the lamp's back glow (up to 78x the plane), and a plain-mask check of the plane reads +0.5%. With the twin both are gone.

After the switch to the twin at 4096 spp:

- quad-light (Lambert): whole-image mean 0.20590, against pbrt's and Mitsuba's 0.20588.
- Cornell (Lambert): matches our render to rel bias +1.5e-4 and relMSE 2.9e-5, below our own 1024 spp noise floor; the mean equals Mitsuba's to 4 digits. Without the twin, the lamp's back lit the 0.1 mm gap to the ceiling (+0.1% overall, +6% around the lamp).
- Sponza-white's sun (x 683) and RGBE sky: image mean 0.2459 / 0.2401 / 0.2394, against pbrt's 0.24590 / 0.24024 / 0.23939 and ours 0.2461 / 0.2405 / 0.2396.

## Correction

The first version of this note (commit `7a06007`) said that any extra mesh halves Capsaicin's direct light (-47..-50%), and blamed a light-table index / handle mismatch in its light builder. Both claims were wrong. The driver read the twin's vertices with `new Float32Array(buf.slice(a, b).buffer)` on a Node `Buffer`: `Buffer.slice` is a view, and its `.buffer` is Node's shared 8 KB pool. So the "twin" was garbage triangles that shadowed the plane wherever it was placed. The light-table hypothesis is withdrawn: the twin-first run above, which would have exposed it, reads like the rest.

## For an exporter

- Make one-sided emitters one-sided with a black twin just behind them (closer than any gap to other geometry: Cornell's lamp is 0.1 mm under the ceiling).
- Multiply a glTF directional intensity by 683. Check any light type against a closed form (quad-light) before trusting a render.
- Check one vertex of any glb you write by hand: a broken buffer copy shows up as plausible-looking light loss, not as an error.
- Compare image means against pbrt / Mitsuba (`bench/references/agreement.md`) with the Lambert patch. Stock Capsaicin is +3-7.5% from its material model alone (V970), which hides emitter errors of that size.
