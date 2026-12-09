/**
 * Version of the Node glTF pre-export (P0.22). `node bench/adapters/export-scenes.ts` writes it into every
 * `<scene>.json` sidecar and `fetchSceneGlb` (bench/adapters/shared/glb.ts, runs in the page) refuses a glb whose
 * sidecar carries another one, so an edited exporter cannot silently render the old geometry or materials.
 *
 * Browser-safe on purpose (no imports): the page imports it, the Node test `export-version.test.ts` enforces it.
 * Changing any file listed in `EXPORTER_SOURCES` (same test file) makes that test fail until you bump
 * `EXPORTER_VERSION` and paste the new hash it prints into `EXPORTER_SOURCES_SHA256`.
 */
export const EXPORTER_VERSION = 2;

/** sha256 over the exporter's source files (names + LF-normalised text, in `EXPORTER_SOURCES` order). */
export const EXPORTER_SOURCES_SHA256 = 'a6fe856aaa570a3a0200efb9a4cc79792f020b46983118b4d4b1219eca90b790';
