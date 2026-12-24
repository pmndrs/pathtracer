/**
 * Where streamed models come from: Khronos glTF-Sample-Assets at a pinned commit, or a local mirror of the same files.
 */
const PINNED_ASSETS = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/8f492390ddc7a2ae221a1369ef560589cf8c70fb/Models/';
/**
 * Where the Khronos models come from. `?assets=<base>` swaps in a local mirror of the same pinned files (`node scripts/mirror-assets.mjs`; the smoke
 * script's `--assets <dir>` serves one), so headless checks do not depend on a network that drops large streams. Only a localhost base is accepted.
 */
function assetsBase(): string {
  if (typeof location === 'undefined') return PINNED_ASSETS;
  const asked = new URLSearchParams(location.search).get('assets');
  if (!asked) return PINNED_ASSETS;
  try {
    const url = new URL(asked);
    if (url.hostname === 'localhost' || url.hostname === '127.0.0.1') return url.href.endsWith('/') ? url.href : `${url.href}/`;
  } catch {
    /* not a URL: ignore */
  }
  return PINNED_ASSETS;
}
export const ASSETS = assetsBase();
/** True when `?assets=` swapped in a local mirror (other pinned sources, such as `@pmndrs/sponza`, then read their copy in it too). */
export const ASSETS_MIRRORED = ASSETS !== PINNED_ASSETS;

