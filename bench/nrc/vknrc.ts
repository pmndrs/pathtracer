// The VkNRC configuration (N6, issue #46) as page arguments, so a study or demo page starts from it and changes one thing at a time.
//
// VkNRC (AdamYuan/VkNRC, design only, D29): a diffuse path tracer under a constant white sky (radiance 10, no NEE), paths of 8 surface hits with no
// Russian roulette, display paths ended by the area-spread heuristic (c = 0.01) and answered from the cache, sparse training paths chosen per
// SUBGROUP (p = 0.03) whose tail is the cache's own prediction (self-training; the inference pass writes it), 4 batches x 16,384 records per
// frame, Adam lr 0.002, He-initialised weights, EMA off. Everything below is a bench argument that the study pages read; an explicit argument
// overrides the preset, which is how one departure at a time is measured (docs/internal/design/nrc-vknrc.md, DIVERGES V530-V539).
export const VKNRC_ARGS: Readonly<Record<string, string>> = {
  lighting: 'vknrc', // scene `sponza-white-vknrc`: sky 10, no sun, maxDepth 7, no RR
  termination: 'spread',
  spreadThreshold: '0.01',
  trainSelect: 'subgroup', // 8 x 4 pixel units = one 32-lane subgroup, 1 in 32 per frame (p = 0.031)
  steps: '4', // x 16,384 records (`batch` default)
  ema: 'off',
  outputInit: 'he',
  precision: 'f16',
};

/** The arguments with the preset underneath: `config=vknrc` adds `VKNRC_ARGS`, anything the caller passed wins. */
export function withVknrc(args: Record<string, string>): Record<string, string> {
  if (args.config === undefined || args.config === '' || args.config === 'default') return args;
  if (args.config !== 'vknrc') throw new Error(`config must be vknrc or default, got ${args.config}`);
  return { ...VKNRC_ARGS, ...args };
}
