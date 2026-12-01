/**
 * One-line labels over the canvas for the examples that compare two things (S16): "left: NEE · right: ReSTIR", "Query: rtVisible
 * (any hit)". They are an HTML overlay (a fixed layer above the canvas, pointer-transparent), never drawn into the image: the smoke
 * test and the headless checks read the canvas back, and `?offscreen=1` draws to a texture, so neither sees them.
 *
 *   const labels = canvasLabels(pane);                       // adds a "canvas labels" checkbox; `?labels=0` starts hidden
 *   labels.set([{ text: 'Plain NEE', side: 'left' }, { text: 'ReSTIR DI', side: 'right' }]);
 *   labels.set([{ text: 'rtVisible (any hit)' }]);           // one label, top centre (side 'full')
 *   labels.set(items, { split: 0.3 });                       // the divider at 30% of the width (default 0.5)
 *
 * `set` is cheap (it only touches the DOM when a text, side or split changed), so a frame loop may call it every frame.
 * Use the brief's own words (`catalog.ts`) so the label and the info panel say the same thing.
 */
import type { Pane } from 'tweakpane';

export interface CanvasLabel {
  text: string;
  /** `left` / `right`: a half of a split view, against either side of the divider. `full` (default): the whole view, top centre. */
  side?: 'left' | 'right' | 'full';
}

export interface CanvasLabels {
  /** Replaces the labels. An empty list clears them. */
  set(items: readonly CanvasLabel[], options?: { split?: number }): void;
  /** Shows or hides the layer (the checkbox does the same). */
  visible: boolean;
}

const CSS = `
.ex-labels { position: fixed; inset: 0; z-index: 50; pointer-events: none; --split: 50%; --inset: 0px; }
.ex-labels[hidden] { display: none; }
.ex-labels .ex-label { position: absolute; top: 60px; box-sizing: border-box; max-width: calc(100vw - 24px); padding: 4px 10px; border-radius: 8px;
  /* A dark pill with light text and a light rim reads on a white wall and on a night sky alike. */
  background: rgba(14, 14, 12, 0.78); color: #ecebe4; border: 1px solid rgba(255, 255, 240, 0.28); box-shadow: 0 1px 6px rgba(0, 0, 0, 0.35);
  backdrop-filter: blur(6px); font: 12px/1.4 var(--mono, ui-monospace, Menlo, monospace); overflow-wrap: anywhere; }
/* A half's label sits against the divider (the info panel opens over the left edge on a first visit), a whole-view label is centred. */
/* --inset is the width the open info panel covers (set from its box), so a label centres in the part of the canvas that is visible. */
.ex-labels .ex-label.full { left: calc(var(--inset) + (100vw - var(--inset)) / 2); max-width: calc(100vw - var(--inset) - 24px); transform: translateX(-50%); width: max-content; text-align: center; }
/* Beside the open panel the label starts at the panel's edge and leaves room for the controls pane on the right (about 300px), wrapping if it must. */
.ex-labels.beside .ex-label.full { left: calc(var(--inset) + 12px); transform: none; text-align: left; max-width: max(220px, calc(100vw - var(--inset) - 324px)); }
.ex-labels .ex-label.left { right: calc(100% - var(--split) + 12px); max-width: max(120px, calc(var(--split) - var(--inset) - 24px)); text-align: right; }
.ex-labels .ex-label.right { left: calc(var(--split) + 12px); max-width: calc(100vw - var(--split) - 24px); }
@media (max-width: 720px) { .ex-labels .ex-label { font-size: 11px; padding: 3px 8px; } }
`;

/** True when the URL turns the labels off (`?labels=0`). */
function startsHidden(): boolean {
  const value = new URLSearchParams(location.search).get('labels');
  if (value !== null) return value === '0' || value === 'false';
  try {
    return localStorage.getItem('ex-canvas-labels') === '0';
  } catch {
    return false; // storage can throw (private window, blocked site data)
  }
}

export function canvasLabels(pane?: Pane): CanvasLabels {
  const style = document.createElement('style');
  style.textContent = CSS;
  document.head.append(style);
  const layer = document.createElement('div');
  layer.className = 'ex-labels';
  layer.setAttribute('role', 'note');
  layer.setAttribute('aria-label', 'Comparison labels');
  document.body.append(layer);

  // The info panel (`.ex-info`, opens over the left edge on a first visit) sits above the labels: measure it and keep clear of it.
  // On a phone it spans the width, so there is no room beside it and the labels stay where they are (it is closed by the first tap).
  const place = () => {
    const panel = document.querySelector<HTMLElement>('.ex-info:not([hidden])');
    const right = panel ? panel.getBoundingClientRect().right : 0;
    const beside = right > 0 && right < innerWidth * 0.7;
    layer.style.setProperty('--inset', beside ? `${Math.ceil(right)}px` : '0px');
    layer.classList.toggle('beside', beside);
  };
  new MutationObserver(place).observe(document.body, { attributes: true, attributeFilter: ['hidden'], subtree: true, childList: true });
  addEventListener('resize', place);
  place();

  let shown = '';
  const state = { visible: !startsHidden() };
  const apply = () => {
    layer.hidden = !state.visible;
  };
  apply();
  if (pane) {
    pane.addBinding(state, 'visible', { label: 'canvas labels' }).on('change', () => {
      apply();
      try {
        localStorage.setItem('ex-canvas-labels', state.visible ? '1' : '0');
      } catch {
        // per-viewer convenience only
      }
    });
  }

  return {
    get visible() {
      return state.visible;
    },
    set visible(v: boolean) {
      state.visible = v;
      apply();
      pane?.refresh();
    },
    set(items, options) {
      const split = Math.min(0.98, Math.max(0.02, options?.split ?? 0.5));
      const key = JSON.stringify([split, items]);
      if (key === shown) return;
      shown = key;
      layer.style.setProperty('--split', `${(split * 100).toFixed(2)}%`);
      layer.replaceChildren(
        ...items.map((item) => {
          const el = document.createElement('div');
          el.className = `ex-label ${item.side ?? 'full'}`;
          el.textContent = item.text;
          return el;
        }),
      );
    },
  };
}
