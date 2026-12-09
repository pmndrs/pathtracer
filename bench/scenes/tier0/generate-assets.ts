/** Writes the procedural assets the Tier 0 scenes reference. Run: `node bench/scenes/tier0/generate-assets.ts`. */
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { mkdirSync, writeFileSync } from 'node:fs';
import { writePFM } from '../../metrics/pfm.ts';
import { ENV_FILE, ENV_HEIGHT, ENV_WIDTH, generateSkyImage } from './env-sky.ts';
import { ENV_SKY_GREY_FILE, ENV_GREY_FILE, ENV_GREY_HEIGHT, ENV_GREY_VALUE, ENV_GREY_WIDTH } from '../ab/env-checks.ts';

export const ASSETS_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'assets');

export function generateAssets(): string[] {
  const path = join(ASSETS_DIR, ENV_FILE);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, writePFM({ width: ENV_WIDTH, height: ENV_HEIGHT, channels: 3, data: generateSkyImage() }));
  const greyPath = join(ASSETS_DIR, ENV_GREY_FILE);
  writeFileSync(greyPath, writePFM({ width: ENV_GREY_WIDTH, height: ENV_GREY_HEIGHT, channels: 3, data: new Float32Array(ENV_GREY_WIDTH * ENV_GREY_HEIGHT * 3).fill(ENV_GREY_VALUE) }));
  const sky = generateSkyImage();
  const skyGrey = new Float32Array(sky.length);
  for (let i = 0; i < sky.length; i += 3) skyGrey.fill(0.2126 * sky[i]! + 0.7152 * sky[i + 1]! + 0.0722 * sky[i + 2]!, i, i + 3);
  const skyGreyPath = join(ASSETS_DIR, ENV_SKY_GREY_FILE);
  writeFileSync(skyGreyPath, writePFM({ width: ENV_WIDTH, height: ENV_HEIGHT, channels: 3, data: skyGrey }));
  return [path, greyPath, skyGreyPath];
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  for (const p of generateAssets()) console.log('wrote', p);
}
