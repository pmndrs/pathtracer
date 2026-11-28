/**
 * The denoisers the shoot-out page can put on either side, with the plain words the page shows under each picker.
 *
 * Each entry maps to what `RealtimeChain` (examples/shared) can run: a filter of `denoiser/realtime` or `denoiser/ffx` (`kind: 'svgf'` + a
 * `variant`), the OIDN network (`kind: 'oidn'`), the plain average of a still camera (`'accumulate'`), or nothing (`'none'`, the raw frame).
 * The bench's own list (bench/realtime/arms.ts) has the same entries for the internal page; it cannot be imported here (see DIVERGES).
 */
import type { ChainDenoiser, OidnSettings, SvgfVariant } from '../../shared/realtime-chain.ts';

export interface ShootoutArm {
  /** Value of the picker and of the `?left=` / `?right=` URL parameters. */
  id: string;
  label: string;
  /** Two plain sentences: what kind of denoiser it is and what it is good and bad at, then what to look for on screen. */
  blurb: string;
  kind: ChainDenoiser;
  variant?: SvgfVariant;
  oidn?: Partial<OidnSettings>;
  /** The installed `denoiser` package has to export this (see `chainFeatures`). */
  needs?: 'gi1';
  /** Why the arm cannot be picked (one line). Set here for arms nobody can run yet, and by the page for arms the installed package lacks. */
  disabled?: string;
}

export const ARMS: ShootoutArm[] = [
  {
    id: 'svgf',
    label: 'Temporal filter (SVGF)',
    blurb:
      'A temporal filter: it averages each pixel over the last few frames and blurs the leftover noise along edges, which is calm and cheap but softens detail and lags a little behind change. Orbit and look at the shadow edges and the floor for soft patches and short trails.',
    kind: 'svgf',
    variant: 'default',
  },
  {
    id: 'svgf-paper',
    label: 'Temporal filter (paper settings)',
    blurb:
      'The same kind of filter with the settings from the original paper, with every later addition switched off, which trusts old frames the longest. It is calm when nothing moves but can leave ghosts when light does, so hold still, then orbit, and watch how long the old picture lingers.',
    kind: 'svgf',
    variant: 'paper',
  },
  {
    id: 'svgf-auto',
    label: 'Temporal filter with lag detector',
    blurb:
      'The same filter plus a lag detector that throws old frames away where the light has changed, so it leaves fewer trails at the price of a little more noise right after a change. Orbit and watch how fast the picture settles behind moving shadows.',
    kind: 'svgf',
    variant: 'auto',
  },
  {
    id: 'recurrent',
    label: 'Recurrent filter',
    blurb:
      'A newer temporal filter that keeps one blurred history instead of many frames and follows reflections back to where they came from. Reflections should hold steadier, though edges can go soft, so look at glossy surfaces while you orbit.',
    kind: 'svgf',
    variant: 'recurrent',
  },
  {
    id: 'gi1',
    label: 'AMD GI-1.0 + lag detector',
    blurb:
      "AMD's GI-1.0 denoiser for bounce light, with the lag-detecting filter on reflections: it aims for smooth, stable light on walls and floors, and can look soft on small bright details. Look at the soft light in the corners and under the box.",
    kind: 'svgf',
    variant: 'gi1+auto',
    needs: 'gi1',
  },
  {
    id: 'svgf-ffx',
    label: 'Lag detector + AMD reflections',
    blurb:
      "The lag-detecting filter on bounce light (at its package settings, including its output smoothing) and AMD's reflection denoiser on shiny surfaces, which should keep reflections sharper and steadier than one filter for everything. Pick a glossy model in Scene and watch the mirror-like parts; a plain Cornell box has little to show.",
    kind: 'svgf',
    variant: 'auto+ffx',
  },
  {
    id: 'oidn-fast',
    label: 'Neural network (small, every frame)',
    blurb:
      "Intel's Open Image Denoise, the small network, cleaning every frame on its own with no history: flat areas come out very clean and nothing trails behind, but fine texture can wash out and still frames shimmer a little. Orbit and watch the walls and box edges; the network loads on first use.",
    kind: 'oidn',
    oidn: { moving: 'fast', still: 'fast', hold: false, average: false },
  },
  {
    id: 'oidn-progressive',
    label: 'Neural network (sharpens when still)',
    blurb:
      'The same network, but while the camera is still it averages frames first and switches to the bigger network once there are enough: the sharpest and cleanest picture here when still, and back to the small network the moment you move. Hold still for a second and watch it sharpen; the networks load on first use.',
    kind: 'oidn',
    oidn: { moving: 'fast', still: 'balanced', stillFrames: 8, hold: false, average: true },
  },
  {
    id: 'accumulate',
    label: 'Average of frames (no denoiser)',
    blurb:
      'No denoiser at all, only the running average of the frames while the camera is still: it shows how clean a still picture gets with enough samples, and the moment you move it is raw grain again. Hold still, then nudge the view.',
    kind: 'accumulate',
  },
  {
    id: 'raw',
    label: 'Raw frame (1 sample per pixel)',
    blurb:
      'The noisy frame straight from the path tracer, with no filtering. It is what every other entry starts from, so put it on one side to see how much work the other side is doing.',
    kind: 'none',
  },
  {
    id: 'oidn3',
    label: 'Neural network, next version',
    blurb: 'The next version of the neural denoiser.',
    kind: 'none',
    disabled: 'not released yet',
  },
];

export const armById = (id: string): ShootoutArm | undefined => ARMS.find((a) => a.id === id);

/** What a reader needs to know before comparing: the frames are 1 sample per pixel, and three things to judge. */
export const HOW_TO_READ =
  'Both sides get exactly the same frames, and each frame is just one light sample per pixel, which on its own is heavy grain (pick the raw frame to see it). ' +
  'A denoiser turns that grain into a picture, and you can judge three things: calm (does the light flicker or crawl when nothing moves?), detail (are textures and edges sharp or smeared?) and lag (when you orbit, does the old picture trail behind?). ' +
  'No entry wins all three, and the small numbers under each side show what it costs on your GPU.';
