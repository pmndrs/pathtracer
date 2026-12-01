import type { SceneDesc } from '../schema.ts';
import { sponzaGlossy } from './sponza-glossy.ts';
import { sponzaLamps, sponzaLampsVisible } from './sponza-lamps.ts';
import { sponzaWhite, sponzaWhiteAo, sponzaWhiteVknrc } from './sponza-white.ts';

export { sponzaGlossy, sponzaLamps, sponzaLampsVisible, sponzaWhite, sponzaWhiteAo, sponzaWhiteVknrc };

export const tier2Scenes: readonly SceneDesc[] = [sponzaWhite, sponzaWhiteAo, sponzaWhiteVknrc, sponzaGlossy, sponzaLamps, sponzaLampsVisible];
