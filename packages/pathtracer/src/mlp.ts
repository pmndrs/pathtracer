/**
 * `@pmndrs/pathtracer/mlp`: the research MLP (fully-fused inference + online training in WGSL, WGSL prefix `nn`).
 * In the workspace this re-exports the private `packages/mlp` source; the published package ships it built under
 * `dist/mlp/` (`tsconfig.mlp.build.json`). The API may change before 1.0.
 */
export * from '../../mlp/src/index.ts';
