/**
 * KTX2 (Basis Universal: ETC1S / UASTC) -> RGBA8 through the Basis transcoder's WebAssembly module, which the caller supplies
 * (`BASIS({ wasmBinary })` of `basis_transcoder.js`; three ships one at `three/examples/jsm/libs/basis/`, Apache-2.0). The transcoder is not a
 * dependency of the package. The decode is synchronous once the module exists, so `LoadGltfOptions.decoders.ktx2` can be used from
 * synchronous readers too.
 *
 * Only level 0, layer 0, face 0 is read, as the raw encoded bytes a PNG of the same texture would hold (an sRGB colour texture stays
 * sRGB-encoded, a data texture stays linear).
 */
import type { GltfDecodedImage } from './load.ts';

/** `basist::transcoder_texture_format::cTFRGBA32`. */
const TF_RGBA32 = 13;

/** The part of the Basis transcoder's `KTX2File` that is used. */
export interface BasisKtx2File {
  isValid(): boolean;
  getWidth(): number;
  getHeight(): number;
  getLevels(): number;
  startTranscoding(): boolean;
  getImageTranscodedSizeInBytes(level: number, layer: number, face: number, format: number): number;
  transcodeImage(destination: Uint8Array, level: number, layer: number, face: number, format: number, getAlphaForOpaqueFormats: number, channel0: number, channel1: number): number;
  close(): void;
  delete(): void;
}
export interface BasisTranscoderModule {
  initializeBasis(): void;
  KTX2File: new (data: Uint8Array) => BasisKtx2File;
}

/** Builds the synchronous KTX2 decoder from an initialised Basis transcoder module. */
export function createBasisKtx2Decoder(basis: BasisTranscoderModule): (bytes: Uint8Array) => GltfDecodedImage {
  basis.initializeBasis();
  return (bytes) => {
    const file = new basis.KTX2File(new Uint8Array(bytes));
    try {
      if (!file.isValid()) throw new Error('not a valid KTX2 file');
      const width = file.getWidth(), height = file.getHeight();
      if (!file.startTranscoding()) throw new Error('KTX2: startTranscoding failed');
      const data = new Uint8Array(file.getImageTranscodedSizeInBytes(0, 0, 0, TF_RGBA32));
      if (data.byteLength !== width * height * 4) throw new Error(`KTX2: RGBA32 size ${data.byteLength} for ${width}x${height}`);
      if (!file.transcodeImage(data, 0, 0, 0, TF_RGBA32, 0, -1, -1)) throw new Error('KTX2: transcodeImage failed');
      return { width, height, data };
    } finally {
      file.close();
      file.delete();
    }
  };
}
