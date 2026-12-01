import type { SceneDesc } from '../schema.ts';
import { manyLampsInterior } from './many-lamps-interior.ts';
import { sponzaGlossy } from './sponza-glossy.ts';
import { sponzaLamps, sponzaLampsVisible } from './sponza-lamps.ts';
import { sponzaWhite, sponzaWhiteAo, sponzaWhiteVknrc } from './sponza-white.ts';

export { manyLampsInterior, sponzaGlossy, sponzaLamps, sponzaLampsVisible, sponzaWhite, sponzaWhiteAo, sponzaWhiteVknrc };

export const tier2Scenes: readonly SceneDesc[] = [sponzaWhite, sponzaWhiteAo, sponzaWhiteVknrc, sponzaGlossy, sponzaLamps, sponzaLampsVisible, manyLampsInterior];
