/**
 * Live emission edits for the real-time gate (R8): scale the emissive triangle lights of a loaded scene by material, without a rebuild, the way the
 * daylight controls do (`bench/nrc/daylight-controls.ts`): the light records (next-event estimation and the MIS pmf) AND the material records
 * (a ray that hits the emitter) are rewritten in the packed scene copy. Unlike the daylight controls it does NOT cut the chain's history: what
 * the history does with the change is the thing under test (R7).
 */
import { DEFAULT_LIGHT_SELECTION, LIGHT_RECORD_VEC4S, MATERIAL_RECORD_VEC4S, PACKED_TABLE_BASE_VEC4S, buildAliasTable, lightSelectionWeights, packLight, packMaterial, type RtLight } from '@pmndrs/raytracer';
import type { PtMegakernelAdapter } from '../adapters/pt-megakernel/index.ts';

const scaled = (v: readonly number[], k: number): [number, number, number] => [v[0]! * k, v[1]! * k, v[2]! * k];

export interface LampEditor {
  /** Emissive material indices, ordered by the smallest world x of their triangle lights (lamp A = -x, lamp B = +x in `rt-gate-lamp`). */
  readonly materials: readonly number[];
  /** Sets the emission scale of every group (`scales[i]` for `materials[i]`; missing = 1). Takes effect on the next encoded frame. */
  set(scales: readonly number[]): void;
}

export function lampEditor(adapter: PtMegakernelAdapter): LampEditor {
  const { copy, sceneBuffers } = adapter.debug;
  const packed = sceneBuffers.packed;
  if (!packed) throw new Error('lampEditor: needs the packed scene copy (scenePacking: packed)');
  const minX = new Map<number, number>();
  for (const light of copy.lights) if (light.kind === 'triangle') minX.set(light.material, Math.min(minX.get(light.material) ?? Infinity, light.p0[0], light.p0[0] + light.edge1[0], light.p0[0] + light.edge2[0]));
  const materials = [...minX.keys()].sort((a, b) => (minX.get(a) as number) - (minX.get(b) as number));
  const tableByte = (vec4: number) => (PACKED_TABLE_BASE_VEC4S + vec4) * 16;
  return {
    materials,
    set(scales) {
      const k = (material: number): number => {
        const i = materials.indexOf(material);
        return i < 0 ? 1 : (scales[i] ?? 1);
      };
      const lights = copy.lights.map((light): RtLight => (light.kind === 'triangle' ? { ...light, radiance: scaled(light.radiance, k(light.material)), power: light.power * k(light.material) } : light));
      const weights = lightSelectionWeights(lights, DEFAULT_LIGHT_SELECTION);
      const alias = weights.some((w) => w > 0) ? buildAliasTable(weights) : copy.alias;
      const records = new Uint32Array(lights.length * LIGHT_RECORD_VEC4S * 4);
      lights.forEach((light, i) => packLight(light, alias.pmf[i]!, alias.prob[i]!, alias.alias[i]!, records, i * LIGHT_RECORD_VEC4S * 4));
      adapter.gpuContext!.device.queue.writeBuffer(packed, tableByte(copy.sections.lights), records);
      const record = new Uint32Array(MATERIAL_RECORD_VEC4S * 4);
      copy.materials.forEach((material, i) => {
        if (!(material.emissionLuminance > 0)) return;
        const s = k(i);
        packMaterial(s === 1 ? material : { ...material, emissionColor: scaled(material.emissionColor, s), emissionLuminance: material.emissionLuminance * s }, record, 0);
        adapter.gpuContext!.device.queue.writeBuffer(packed, tableByte(copy.sections.materials + i * MATERIAL_RECORD_VEC4S), record);
      });
    },
  };
}
