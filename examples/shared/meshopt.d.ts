/** three ships meshoptimizer's decoder without types; this is the part `loadGltf`'s `decoders.meshopt` uses. */
declare module 'three/addons/libs/meshopt_decoder.module.js' {
  export const MeshoptDecoder: {
    supported: boolean;
    ready: Promise<void>;
    decodeGltfBuffer(target: Uint8Array, count: number, size: number, source: Uint8Array, mode: string, filter?: string): void;
  };
}
