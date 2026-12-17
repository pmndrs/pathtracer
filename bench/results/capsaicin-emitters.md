# Emitters in Capsaicin vs ours (P0.31, issue #49), 2026-12-18

What anyone exporting a scene with lights to AMD Capsaicin v1.3 (`914b915`) needs to know, the GI tools included. It comes from the P0.31 runs on the RTX 3060 laptop:
`bench/references/capsaicin.ts`, `capsaicin-compare.ts` and `bench/results/capsaicin-p0.31.md`. DIVERGES V971 (emitters) and V972 (units).

## Conventions that differ

| what | ours (pathtracer, `bench/scenes/schema.ts`) | Capsaicin / gfx | what the driver does |
|---|---|---|---|
| emissive mesh sides | one-sided (front face, along the stored normal) unless `twoSided` | both faces always emit | nothing (see "black twin" below); checks mask the emitter |
| emitted quantity | radiance `L` (W sr⁻¹ m⁻²), glTF `emissiveFactor` x `KHR_materials_emissive_strength` | the same radiance | none needed: closed forms match |
| directional light | irradiance `E` (W/m²) = glTF `intensity`, 1:1 | glTF `intensity` read as lux, divided by 683 | intensity x 683 |
| point / spot | not exported | intensity x 4 pi / 683 | the driver throws (unmapped) |
| environment | constant radiance / PFM map | RGBE `.hdr` only, resampled to a cubemap | constant 64 x 32 RGBE map; RGBE quantises 2.3 to 2.296875 |
| dim emitters | every emitter is a light | `low_emission_area_lights_disable` drops lights under `low_emission_threshold` (luminance) | defaults kept; our scenes' lamps are far above it |

## Measurements

With the Hammon-free Lambert patch (`capsaicin-lambert`, V970), 4096 spp, maxDepth 1:

| quad-light variant | plane mean vs closed form (emitter mask +2 px) |
|---|---|
| emitter as exported (two-sided in Capsaicin) | **-0.04%** (mean pixel -0.03%, max 3.2%) |
| + black twin 1 mm behind the emitter | -49.7% (plain mask, no +2 px) |
| + black twin 1 cm behind | -48.4% (1024 spp, plain mask) |
| + black twin 5 m away (nowhere near the light) | -47.1% (1024 spp, plain mask) |

- The emitter's back face lights nothing on quad-light and Cornell (its back faces empty space / the ceiling 0.1 mm away), so two-sided emission changes only the pixels that SEE the back of the lamp. Those are masked.
- Cornell's lamp: the whole image matches our render to +0.1%. The two 64 px blocks around the lamp read +6%, because edge pixels mix in the lamp and the ceiling gap.
- Sponza-white's sun (x 683) and RGBE sky give the image mean 0.2459 / 0.2401 / 0.2394. pbrt gives 0.24590 / 0.24024 / 0.23939 and ours 0.2461 / 0.2405 / 0.2396.

## Why the black twin breaks Capsaicin (hypothesis, from its MIT source; GPU test pending, TASKS P0.31b)

The light builder fills `lightInstancePrimitiveOffset` indexed by the gfx scene OBJECT INDEX `i` (`src/core/src/components/light_builder/light_builder.cpp` ~275-288). The GPU reads that table by instance id: `primitiveIndex + g_LightInstanceBuffer[instanceIndex]` (`light_builder.hlsl:123`, `gather_area_lights.comp:163`). There the id is `capsaicin.getInstanceIdData()[i]` = `gfxSceneGetObjectHandle<GfxInstance>(scene, i)` (`capsaicin_internal_scene.cpp:1460`, `light_builder.cpp:359`), a HANDLE.

When handles equal indices (the plain two-mesh scene), the table and the lookup agree. Any extra mesh that makes them differ would send the emitter's light-id lookup to the wrong entry. That would break the BSDF-hit side of MIS, or the gathered light records, and leave about half of the light (one of the two strategies). That the result does not depend on where the extra mesh sits fits this.

The check to run: the twin scene with `reference_pt_disable_nee=true` and with `reference_pt_nee_only=true`. If one strategy alone reads the closed form, the lookup is the fault.

## For an exporter

- Do not add geometry next to emitters to fake one-sidedness. Mask, or accept the back face.
- Multiply a glTF directional intensity by 683. Check any light type against a closed form (quad-light) before trusting a render.
- Compare image means against pbrt / Mitsuba (`bench/references/agreement.md`) with the Lambert patch. Stock Capsaicin is +3-7.5% from its material model alone (V970), which hides emitter errors of that size.
