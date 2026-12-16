/**
 * Exact JPEG decoder (issue #52): RGBA8 (alpha 255), row 0 = top, no colour management (ICC and EXIF are ignored). Pure TypeScript, synchronous,
 * the same in Node, browsers and workers, so a glTF texture decodes to the same texels everywhere; a canvas does not promise that (browsers differ
 * in their IDCT and chroma upsampling).
 *
 * Baseline, extended (SOF1) and progressive DCT; any sampling factors (4:4:4, 4:2:2, 4:2:0, ...) with nearest-neighbour chroma upsampling;
 * 1 component (grey), 3 (YCbCr, always transformed unless `colorTransform: false`, as jpeg-js does: an Adobe marker with transform 0 does not
 * switch it off) and 4 with an Adobe APP14 marker (CMYK / YCCK, converted to RGB). Lossless, arithmetic-coded and 12-bit files throw.
 *
 * A TypeScript port of the decoder of jpeg-js 0.4.4 (`lib/decoder.js`), so its output is bit-identical to `jpeg.decode(bytes, { formatAsRGBA: true })`
 * (bench/scenes/image-decode.test.ts checks synthetic images and the Tier 1 models' JPEGs). Changes: types, the memory / resolution caps and the
 * XHR loader are replaced by `maxPixels` / `maxMemoryBytes` checks made from the frame header before any allocation, truncated data reads as zero bytes, a scan that names an unknown component and a non-DCT frame throw a named error.
 *
 * jpeg-js: Copyright (c) 2014, Eugene Ware. All rights reserved.
 * Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
 *   1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
 *   2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the
 *      documentation and/or other materials provided with the distribution.
 *   3. Neither the name of Eugene Ware nor the names of its contributors may be used to endorse or promote products derived from this software
 *      without specific prior written permission.
 * THIS SOFTWARE IS PROVIDED BY EUGENE WARE ''AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL EUGENE WARE BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF
 * USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * jpeg-js's decoder derives from pdf.js: Copyright 2011 notmasteryet. Licensed under the Apache License, Version 2.0 (the "License"); you may not
 * use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * References: ITU T.81 (JPEG), JFIF, Adobe Technical Note #5116 (APP14). The IDCT is poppler's, after Loeffler, Ligtenberg and Moschytz,
 * "Practical Fast 1-D DCT Algorithms with 11 Multiplications" (ICASSP 1989).
 */
import type { GltfDecodedImage } from './load.ts';

export function isJpeg(b: Uint8Array): boolean {
  return b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
}

export interface JpegDecodeOptions {
  /** YCbCr -> RGB for 3-component files (default true), YCCK -> CMYK for 4-component ones (default: the Adobe marker's transform code). An Adobe transform code != 0 forces it on. */
  colorTransform?: boolean;
  /** Skip blocks past the image's block rows instead of failing (default true, as jpeg-js). */
  tolerantDecoding?: boolean;
  /** Largest image (width x height) decoded; a larger frame throws a RangeError before anything is allocated. Default 2^28 (16384 x 16384). */
  maxPixels?: number;
  /** Largest working memory in bytes (coefficient blocks + component planes + RGBA output, estimated from the frame header); checked before anything is allocated. Default 1 GiB. */
  maxMemoryBytes?: number;
}

export const JPEG_DEFAULT_MAX_PIXELS = 2 ** 28;
export const JPEG_DEFAULT_MAX_MEMORY_BYTES = 2 ** 30;

/** Bytes a frame will allocate: per component the MCU grid of 64-int coefficient blocks (256 B each) and the 8-bit sample plane, plus the RGBA output. */
function frameMemoryBytes(f: Frame): number {
  let maxH = 1, maxV = 1;
  for (const c of f.components.values()) { maxH = Math.max(maxH, c.h); maxV = Math.max(maxV, c.v); }
  const mcusPerLine = Math.ceil(f.samplesPerLine / 8 / maxH), mcusPerColumn = Math.ceil(f.scanLines / 8 / maxV);
  let bytes = f.samplesPerLine * f.scanLines * 4;
  for (const c of f.components.values()) {
    bytes += mcusPerLine * c.h * mcusPerColumn * c.v * 256;
    bytes += Math.ceil(Math.ceil(f.samplesPerLine / 8) * c.h / maxH) * 8 * Math.ceil(Math.ceil(f.scanLines / 8) * c.v / maxV) * 8;
  }
  return bytes;
}

const ZIGZAG = new Int32Array([
  0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]);

const COS1 = 4017; // cos(pi/16)
const SIN1 = 799; // sin(pi/16)
const COS3 = 3406; // cos(3*pi/16)
const SIN3 = 2276; // sin(3*pi/16)
const COS6 = 1567; // cos(6*pi/16)
const SIN6 = 3784; // sin(6*pi/16)
const SQRT2 = 5793; // sqrt(2)
const SQRT1D2 = 2896; // sqrt(2) / 2

/** Huffman tree: a node's children are a value (leaf) or another node. */
type HuffNode = (number | HuffNode)[];

interface Component {
  h: number; v: number; quantizationIdx: number;
  quantizationTable?: Int32Array;
  blocksPerLine: number; blocksPerColumn: number;
  blocks: Int32Array[][];
  pred: number;
  huffmanTableDC?: HuffNode; huffmanTableAC?: HuffNode;
}

interface Frame {
  progressive: boolean;
  precision: number; scanLines: number; samplesPerLine: number;
  components: Map<number, Component>;
  componentsOrder: number[];
  maxH: number; maxV: number; mcusPerLine: number; mcusPerColumn: number;
}

function buildHuffmanTable(codeLengths: Uint8Array, values: Uint8Array): HuffNode {
  let k = 0, length = 16;
  const code: { children: HuffNode; index: number }[] = [];
  while (length > 0 && !codeLengths[length - 1]) length--;
  code.push({ children: [], index: 0 });
  let p = code[0]!, q: { children: HuffNode; index: number };
  for (let i = 0; i < length; i++) {
    for (let j = 0; j < codeLengths[i]!; j++) {
      p = code.pop()!;
      p.children[p.index] = values[k]!;
      while (p.index > 0) {
        if (code.length === 0) throw new Error('JPEG: could not recreate Huffman table');
        p = code.pop()!;
      }
      p.index++;
      code.push(p);
      while (code.length <= i) {
        code.push(q = { children: [], index: 0 });
        p.children[p.index] = q.children;
        p = q;
      }
      k++;
    }
    if (i + 1 < length) {
      // p here points to the last code
      code.push(q = { children: [], index: 0 });
      p.children[p.index] = q.children;
      p = q;
    }
  }
  return code[0]!.children;
}

function decodeScan(data: Uint8Array, offset: number, frame: Frame, components: Component[], resetIntervalIn: number | undefined,
  spectralStart: number, spectralEnd: number, successivePrev: number, successive: number, tolerant: boolean): number {
  const mcusPerLine = frame.mcusPerLine;
  const progressive = frame.progressive;
  const at = (i: number): number => data[i] ?? 0;

  const startOffset = offset;
  let bitsData = 0, bitsCount = 0;
  function readBit(): number {
    if (bitsCount > 0) {
      bitsCount--;
      return (bitsData >> bitsCount) & 1;
    }
    bitsData = at(offset++);
    if (bitsData === 0xff) {
      const nextByte = at(offset++);
      if (nextByte) throw new Error(`JPEG: unexpected marker ${((bitsData << 8) | nextByte).toString(16)}`);
      // unstuff 0
    }
    bitsCount = 7;
    return bitsData >>> 7;
  }
  function decodeHuffman(tree: HuffNode | undefined): number {
    if (!tree) throw new Error('JPEG: scan uses an undefined Huffman table');
    let node: number | HuffNode | undefined = tree;
    for (;;) {
      node = (node as HuffNode)[readBit()];
      if (typeof node === 'number') return node;
      if (typeof node !== 'object') throw new Error('JPEG: invalid Huffman sequence');
    }
  }
  function receive(length: number): number {
    let n = 0;
    while (length > 0) {
      n = (n << 1) | readBit();
      length--;
    }
    return n;
  }
  function receiveAndExtend(length: number): number {
    const n = receive(length);
    if (n >= 1 << (length - 1)) return n;
    return n + (-1 << length) + 1;
  }
  function decodeBaseline(component: Component, zz: Int32Array): void {
    const t = decodeHuffman(component.huffmanTableDC);
    const diff = t === 0 ? 0 : receiveAndExtend(t);
    zz[0] = (component.pred += diff);
    let k = 1;
    while (k < 64) {
      const rs = decodeHuffman(component.huffmanTableAC);
      const s = rs & 15, r = rs >> 4;
      if (s === 0) {
        if (r < 15) break;
        k += 16;
        continue;
      }
      k += r;
      const z = ZIGZAG[k]!;
      zz[z] = receiveAndExtend(s);
      k++;
    }
  }
  function decodeDCFirst(component: Component, zz: Int32Array): void {
    const t = decodeHuffman(component.huffmanTableDC);
    const diff = t === 0 ? 0 : (receiveAndExtend(t) << successive);
    zz[0] = (component.pred += diff);
  }
  function decodeDCSuccessive(_component: Component, zz: Int32Array): void {
    zz[0] = zz[0]! | (readBit() << successive);
  }
  let eobrun = 0;
  function decodeACFirst(component: Component, zz: Int32Array): void {
    if (eobrun > 0) {
      eobrun--;
      return;
    }
    let k = spectralStart;
    const e = spectralEnd;
    while (k <= e) {
      const rs = decodeHuffman(component.huffmanTableAC);
      const s = rs & 15, r = rs >> 4;
      if (s === 0) {
        if (r < 15) {
          eobrun = receive(r) + (1 << r) - 1;
          break;
        }
        k += 16;
        continue;
      }
      k += r;
      const z = ZIGZAG[k]!;
      zz[z] = receiveAndExtend(s) * (1 << successive);
      k++;
    }
  }
  let successiveACState = 0, successiveACNextValue = 0;
  function decodeACSuccessive(component: Component, zz: Int32Array): void {
    let k = spectralStart, r = 0;
    const e = spectralEnd;
    while (k <= e) {
      const z = ZIGZAG[k]!;
      const direction = zz[z]! < 0 ? -1 : 1;
      switch (successiveACState) {
        case 0: { // initial state
          const rs = decodeHuffman(component.huffmanTableAC);
          const s = rs & 15;
          r = rs >> 4;
          if (s === 0) {
            if (r < 15) {
              eobrun = receive(r) + (1 << r);
              successiveACState = 4;
            } else {
              r = 16;
              successiveACState = 1;
            }
          } else {
            if (s !== 1) throw new Error('JPEG: invalid ACn encoding');
            successiveACNextValue = receiveAndExtend(s);
            successiveACState = r ? 2 : 3;
          }
          continue;
        }
        case 1: // skipping r zero items
        case 2:
          if (zz[z]) zz[z] += (readBit() << successive) * direction;
          else {
            r--;
            if (r === 0) successiveACState = successiveACState === 2 ? 3 : 0;
          }
          break;
        case 3: // set value for a zero item
          if (zz[z]) zz[z] += (readBit() << successive) * direction;
          else {
            zz[z] = successiveACNextValue << successive;
            successiveACState = 0;
          }
          break;
        case 4: // eob
          if (zz[z]) zz[z] += (readBit() << successive) * direction;
          break;
      }
      k++;
    }
    if (successiveACState === 4) {
      eobrun--;
      if (eobrun === 0) successiveACState = 0;
    }
  }
  type DecodeFn = (component: Component, zz: Int32Array) => void;
  const blockOf = (component: Component, blockRow: number, blockCol: number): Int32Array => {
    const block = component.blocks[blockRow]?.[blockCol];
    if (!block) throw new Error('JPEG: scan data past the image');
    return block;
  };
  function decodeMcu(component: Component, decode: DecodeFn, mcu: number, row: number, col: number): void {
    const mcuRow = (mcu / mcusPerLine) | 0;
    const mcuCol = mcu % mcusPerLine;
    const blockRow = mcuRow * component.v + row;
    const blockCol = mcuCol * component.h + col;
    // If the block is missing and we're in tolerant mode, just skip it.
    if (component.blocks[blockRow] === undefined && tolerant) return;
    decode(component, blockOf(component, blockRow, blockCol));
  }
  function decodeBlock(component: Component, decode: DecodeFn, mcu: number): void {
    const blockRow = (mcu / component.blocksPerLine) | 0;
    const blockCol = mcu % component.blocksPerLine;
    // If the block is missing and we're in tolerant mode, just skip it.
    if (component.blocks[blockRow] === undefined && tolerant) return;
    decode(component, blockOf(component, blockRow, blockCol));
  }

  const componentsLength = components.length;
  let decodeFn: DecodeFn;
  if (progressive) {
    if (spectralStart === 0) decodeFn = successivePrev === 0 ? decodeDCFirst : decodeDCSuccessive;
    else decodeFn = successivePrev === 0 ? decodeACFirst : decodeACSuccessive;
  } else {
    decodeFn = decodeBaseline;
  }

  let mcu = 0;
  const mcuExpected = componentsLength === 1 ? components[0]!.blocksPerLine * components[0]!.blocksPerColumn : mcusPerLine * frame.mcusPerColumn;
  const resetInterval = resetIntervalIn || mcuExpected;

  while (mcu < mcuExpected) {
    // reset interval stuff
    for (let i = 0; i < componentsLength; i++) components[i]!.pred = 0;
    eobrun = 0;

    if (componentsLength === 1) {
      const component = components[0]!;
      for (let n = 0; n < resetInterval; n++) {
        decodeBlock(component, decodeFn, mcu);
        mcu++;
      }
    } else {
      for (let n = 0; n < resetInterval; n++) {
        for (let i = 0; i < componentsLength; i++) {
          const component = components[i]!;
          const h = component.h, v = component.v;
          for (let j = 0; j < v; j++) for (let k = 0; k < h; k++) decodeMcu(component, decodeFn, mcu, j, k);
        }
        mcu++;
        // If we've reached our expected MCUs, stop decoding
        if (mcu === mcuExpected) break;
      }
    }

    if (mcu === mcuExpected) {
      // Skip trailing bytes at the end of the scan, until we reach the next marker
      do {
        if (data[offset] === 0xff && data[offset + 1] !== 0x00) break;
        offset += 1;
      } while (offset < data.length - 2);
    }

    // find marker
    bitsCount = 0;
    const marker = (at(offset) << 8) | at(offset + 1);
    if (marker < 0xff00) throw new Error('JPEG: marker was not found');
    if (marker >= 0xffd0 && marker <= 0xffd7) offset += 2; // RSTx
    else break;
  }
  return offset - startOffset;
}

/** Dequantise, inverse DCT and clamp every block of a component: 8-bit sample rows of `blocksPerLine * 8` samples. */
function buildComponentData(component: Component): Uint8Array[] {
  const lines: Uint8Array[] = [];
  const blocksPerLine = component.blocksPerLine;
  const blocksPerColumn = component.blocksPerColumn;
  const samplesPerLine = blocksPerLine << 3;
  const p = new Int32Array(64), r = new Uint8Array(64);
  const qt = component.quantizationTable;
  if (!qt) throw new Error('JPEG: component without a quantization table');

  function quantizeAndInverse(zz: Int32Array): void {
    let v0: number, v1: number, v2: number, v3: number, v4: number, v5: number, v6: number, v7: number, t: number;
    // dequant
    for (let i = 0; i < 64; i++) p[i] = zz[i]! * qt![i]!;

    // inverse DCT on rows
    for (let i = 0; i < 8; ++i) {
      const row = 8 * i;
      // check for all-zero AC coefficients
      if (p[1 + row] === 0 && p[2 + row] === 0 && p[3 + row] === 0 && p[4 + row] === 0 && p[5 + row] === 0 && p[6 + row] === 0 && p[7 + row] === 0) {
        t = (SQRT2 * p[0 + row]! + 512) >> 10;
        p[0 + row] = t; p[1 + row] = t; p[2 + row] = t; p[3 + row] = t;
        p[4 + row] = t; p[5 + row] = t; p[6 + row] = t; p[7 + row] = t;
        continue;
      }
      // stage 4
      v0 = (SQRT2 * p[0 + row]! + 128) >> 8;
      v1 = (SQRT2 * p[4 + row]! + 128) >> 8;
      v2 = p[2 + row]!;
      v3 = p[6 + row]!;
      v4 = (SQRT1D2 * (p[1 + row]! - p[7 + row]!) + 128) >> 8;
      v7 = (SQRT1D2 * (p[1 + row]! + p[7 + row]!) + 128) >> 8;
      v5 = p[3 + row]! << 4;
      v6 = p[5 + row]! << 4;
      // stage 3
      t = (v0 - v1 + 1) >> 1;
      v0 = (v0 + v1 + 1) >> 1;
      v1 = t;
      t = (v2 * SIN6 + v3 * COS6 + 128) >> 8;
      v2 = (v2 * COS6 - v3 * SIN6 + 128) >> 8;
      v3 = t;
      t = (v4 - v6 + 1) >> 1;
      v4 = (v4 + v6 + 1) >> 1;
      v6 = t;
      t = (v7 + v5 + 1) >> 1;
      v5 = (v7 - v5 + 1) >> 1;
      v7 = t;
      // stage 2
      t = (v0 - v3 + 1) >> 1;
      v0 = (v0 + v3 + 1) >> 1;
      v3 = t;
      t = (v1 - v2 + 1) >> 1;
      v1 = (v1 + v2 + 1) >> 1;
      v2 = t;
      t = (v4 * SIN3 + v7 * COS3 + 2048) >> 12;
      v4 = (v4 * COS3 - v7 * SIN3 + 2048) >> 12;
      v7 = t;
      t = (v5 * SIN1 + v6 * COS1 + 2048) >> 12;
      v5 = (v5 * COS1 - v6 * SIN1 + 2048) >> 12;
      v6 = t;
      // stage 1
      p[0 + row] = v0 + v7;
      p[7 + row] = v0 - v7;
      p[1 + row] = v1 + v6;
      p[6 + row] = v1 - v6;
      p[2 + row] = v2 + v5;
      p[5 + row] = v2 - v5;
      p[3 + row] = v3 + v4;
      p[4 + row] = v3 - v4;
    }

    // inverse DCT on columns
    for (let i = 0; i < 8; ++i) {
      const col = i;
      // check for all-zero AC coefficients
      if (p[1 * 8 + col] === 0 && p[2 * 8 + col] === 0 && p[3 * 8 + col] === 0 && p[4 * 8 + col] === 0 && p[5 * 8 + col] === 0 && p[6 * 8 + col] === 0 && p[7 * 8 + col] === 0) {
        t = (SQRT2 * p[i]! + 8192) >> 14;
        p[0 * 8 + col] = t; p[1 * 8 + col] = t; p[2 * 8 + col] = t; p[3 * 8 + col] = t;
        p[4 * 8 + col] = t; p[5 * 8 + col] = t; p[6 * 8 + col] = t; p[7 * 8 + col] = t;
        continue;
      }
      // stage 4
      v0 = (SQRT2 * p[0 * 8 + col]! + 2048) >> 12;
      v1 = (SQRT2 * p[4 * 8 + col]! + 2048) >> 12;
      v2 = p[2 * 8 + col]!;
      v3 = p[6 * 8 + col]!;
      v4 = (SQRT1D2 * (p[1 * 8 + col]! - p[7 * 8 + col]!) + 2048) >> 12;
      v7 = (SQRT1D2 * (p[1 * 8 + col]! + p[7 * 8 + col]!) + 2048) >> 12;
      v5 = p[3 * 8 + col]!;
      v6 = p[5 * 8 + col]!;
      // stage 3
      t = (v0 - v1 + 1) >> 1;
      v0 = (v0 + v1 + 1) >> 1;
      v1 = t;
      t = (v2 * SIN6 + v3 * COS6 + 2048) >> 12;
      v2 = (v2 * COS6 - v3 * SIN6 + 2048) >> 12;
      v3 = t;
      t = (v4 - v6 + 1) >> 1;
      v4 = (v4 + v6 + 1) >> 1;
      v6 = t;
      t = (v7 + v5 + 1) >> 1;
      v5 = (v7 - v5 + 1) >> 1;
      v7 = t;
      // stage 2
      t = (v0 - v3 + 1) >> 1;
      v0 = (v0 + v3 + 1) >> 1;
      v3 = t;
      t = (v1 - v2 + 1) >> 1;
      v1 = (v1 + v2 + 1) >> 1;
      v2 = t;
      t = (v4 * SIN3 + v7 * COS3 + 2048) >> 12;
      v4 = (v4 * COS3 - v7 * SIN3 + 2048) >> 12;
      v7 = t;
      t = (v5 * SIN1 + v6 * COS1 + 2048) >> 12;
      v5 = (v5 * COS1 - v6 * SIN1 + 2048) >> 12;
      v6 = t;
      // stage 1
      p[0 * 8 + col] = v0 + v7;
      p[7 * 8 + col] = v0 - v7;
      p[1 * 8 + col] = v1 + v6;
      p[6 * 8 + col] = v1 - v6;
      p[2 * 8 + col] = v2 + v5;
      p[5 * 8 + col] = v2 - v5;
      p[3 * 8 + col] = v3 + v4;
      p[4 * 8 + col] = v3 - v4;
    }

    // convert to 8-bit integers
    for (let i = 0; i < 64; ++i) {
      const sample = 128 + ((p[i]! + 8) >> 4);
      r[i] = sample < 0 ? 0 : sample > 0xff ? 0xff : sample;
    }
  }

  for (let blockRow = 0; blockRow < blocksPerColumn; blockRow++) {
    const scanLine = blockRow << 3;
    for (let i = 0; i < 8; i++) lines.push(new Uint8Array(samplesPerLine));
    for (let blockCol = 0; blockCol < blocksPerLine; blockCol++) {
      quantizeAndInverse(component.blocks[blockRow]![blockCol]!);
      let offset = 0;
      const sample = blockCol << 3;
      for (let j = 0; j < 8; j++) {
        const line = lines[scanLine + j]!;
        for (let i = 0; i < 8; i++) line[sample + i] = r[offset++]!;
      }
    }
  }
  return lines;
}

function prepareComponents(frame: Frame): void {
  let maxH = 1, maxV = 1;
  for (const c of frame.components.values()) {
    if (maxH < c.h) maxH = c.h;
    if (maxV < c.v) maxV = c.v;
  }
  const mcusPerLine = Math.ceil(frame.samplesPerLine / 8 / maxH);
  const mcusPerColumn = Math.ceil(frame.scanLines / 8 / maxV);
  for (const c of frame.components.values()) {
    const blocksPerLineForMcu = mcusPerLine * c.h;
    const blocksPerColumnForMcu = mcusPerColumn * c.v;
    const blocks: Int32Array[][] = [];
    for (let i = 0; i < blocksPerColumnForMcu; i++) {
      const row: Int32Array[] = [];
      for (let j = 0; j < blocksPerLineForMcu; j++) row.push(new Int32Array(64));
      blocks.push(row);
    }
    c.blocksPerLine = Math.ceil(Math.ceil(frame.samplesPerLine / 8) * c.h / maxH);
    c.blocksPerColumn = Math.ceil(Math.ceil(frame.scanLines / 8) * c.v / maxV);
    c.blocks = blocks;
  }
  frame.maxH = maxH;
  frame.maxV = maxV;
  frame.mcusPerLine = mcusPerLine;
  frame.mcusPerColumn = mcusPerColumn;
}

const clampTo8bit = (a: number): number => (a < 0 ? 0 : a > 255 ? 255 : a);

/** Decodes a JPEG to RGBA8 (alpha 255), row 0 = top. Bit-identical to jpeg-js 0.4.4 (`formatAsRGBA: true`, the same `colorTransform`). */
export function decodeJpeg(data: Uint8Array, options: JpegDecodeOptions = {}): GltfDecodedImage {
  const tolerant = options.tolerantDecoding ?? true;
  const maxPixels = options.maxPixels ?? JPEG_DEFAULT_MAX_PIXELS, maxMemoryBytes = options.maxMemoryBytes ?? JPEG_DEFAULT_MAX_MEMORY_BYTES;
  const at = (i: number): number => data[i] ?? 0;
  let offset = 0;
  const readUint16 = (): number => {
    const value = (at(offset) << 8) | at(offset + 1);
    offset += 2;
    return value;
  };
  const readDataBlock = (): Uint8Array => {
    const length = readUint16();
    const array = data.subarray(offset, offset + length - 2);
    offset += array.length;
    return array;
  };

  let adobe: { transformCode: number } | null = null;
  let frame: Frame | undefined;
  let frames = 0;
  let resetInterval: number | undefined;
  const quantizationTables: Int32Array[] = [];
  const huffmanTablesAC: HuffNode[] = [], huffmanTablesDC: HuffNode[] = [];
  let malformedDataOffset = -1;
  if (readUint16() !== 0xffd8) throw new Error('JPEG: SOI not found');

  let fileMarker = readUint16();
  while (fileMarker !== 0xffd9) { // EOI
    switch (fileMarker) {
      case 0xff00: break;
      case 0xffe0: case 0xffe1: case 0xffe2: case 0xffe3: case 0xffe4: case 0xffe5: case 0xffe6: case 0xffe7: // APPn
      case 0xffe8: case 0xffe9: case 0xffea: case 0xffeb: case 0xffec: case 0xffed: case 0xffee: case 0xffef:
      case 0xfffe: { // COM
        const appData = readDataBlock();
        if (fileMarker === 0xffee && appData[0] === 0x41 && appData[1] === 0x64 && appData[2] === 0x6f && appData[3] === 0x62 && appData[4] === 0x65 && appData[5] === 0) {
          adobe = { transformCode: appData[11] ?? 0 }; // 'Adobe\0'
        }
        break;
      }
      case 0xffdb: { // DQT
        const quantizationTablesLength = readUint16();
        const quantizationTablesEnd = quantizationTablesLength + offset - 2;
        while (offset < quantizationTablesEnd) {
          const spec = at(offset++);
          const tableData = new Int32Array(64);
          if ((spec >> 4) === 0) { // 8-bit values
            for (let j = 0; j < 64; j++) tableData[ZIGZAG[j]!] = at(offset++);
          } else if ((spec >> 4) === 1) { // 16-bit
            for (let j = 0; j < 64; j++) tableData[ZIGZAG[j]!] = readUint16();
          } else throw new Error('JPEG: DQT: invalid table spec');
          quantizationTables[spec & 15] = tableData;
        }
        break;
      }
      case 0xffc0: // SOF0 baseline
      case 0xffc1: // SOF1 extended
      case 0xffc2: { // SOF2 progressive
        readUint16(); // length
        const f: Frame = {
          progressive: fileMarker === 0xffc2, precision: at(offset++), scanLines: readUint16(), samplesPerLine: readUint16(),
          components: new Map(), componentsOrder: [], maxH: 1, maxV: 1, mcusPerLine: 0, mcusPerColumn: 0,
        };
        const componentsCount = at(offset++);
        for (let i = 0; i < componentsCount; i++) {
          const componentId = at(offset);
          const h = at(offset + 1) >> 4, v = at(offset + 1) & 15, qId = at(offset + 2);
          if (h <= 0 || v <= 0) throw new Error('JPEG: invalid sampling factor, expected values above 0');
          f.componentsOrder.push(componentId);
          f.components.set(componentId, { h, v, quantizationIdx: qId, blocksPerLine: 0, blocksPerColumn: 0, blocks: [], pred: 0 });
          offset += 3;
        }
        const pixels = f.samplesPerLine * f.scanLines;
        if (pixels > maxPixels) throw new RangeError(`JPEG: ${f.samplesPerLine} x ${f.scanLines} = ${pixels} pixels is over the limit of ${maxPixels} (maxPixels)`);
        const bytes = frameMemoryBytes(f);
        if (bytes > maxMemoryBytes) throw new RangeError(`JPEG: ${f.samplesPerLine} x ${f.scanLines} needs ${bytes} bytes, over the limit of ${maxMemoryBytes} (maxMemoryBytes)`);
        prepareComponents(f);
        frame = f;
        frames++;
        break;
      }
      case 0xffc3: case 0xffc5: case 0xffc6: case 0xffc7: case 0xffc9: case 0xffca: case 0xffcb: case 0xffcd: case 0xffce: case 0xffcf:
        throw new Error(`JPEG: SOF marker ${fileMarker.toString(16)} (lossless, hierarchical or arithmetic coding) is not supported: baseline and progressive Huffman only`);
      case 0xffc4: { // DHT
        const huffmanLength = readUint16();
        for (let i = 2; i < huffmanLength;) {
          const spec = at(offset++);
          const codeLengths = new Uint8Array(16);
          let codeLengthSum = 0;
          for (let j = 0; j < 16; j++, offset++) codeLengthSum += (codeLengths[j] = at(offset));
          const values = new Uint8Array(codeLengthSum);
          for (let j = 0; j < codeLengthSum; j++, offset++) values[j] = at(offset);
          i += 17 + codeLengthSum;
          ((spec >> 4) === 0 ? huffmanTablesDC : huffmanTablesAC)[spec & 15] = buildHuffmanTable(codeLengths, values);
        }
        break;
      }
      case 0xffdd: // DRI
        readUint16(); // length
        resetInterval = readUint16();
        break;
      case 0xffdc: // DNL
        readUint16(); // length
        readUint16(); // the image height, ignored
        break;
      case 0xffda: { // SOS
        if (!frame) throw new Error('JPEG: scan before the frame header');
        readUint16(); // length
        const selectorsCount = at(offset++);
        const components: Component[] = [];
        for (let i = 0; i < selectorsCount; i++) {
          const id = at(offset++);
          const component = frame.components.get(id);
          if (!component) throw new Error(`JPEG: scan names unknown component ${id}`);
          const tableSpec = at(offset++);
          component.huffmanTableDC = huffmanTablesDC[tableSpec >> 4];
          component.huffmanTableAC = huffmanTablesAC[tableSpec & 15];
          components.push(component);
        }
        const spectralStart = at(offset++);
        const spectralEnd = at(offset++);
        const successiveApproximation = at(offset++);
        offset += decodeScan(data, offset, frame, components, resetInterval, spectralStart, spectralEnd, successiveApproximation >> 4, successiveApproximation & 15, tolerant);
        break;
      }
      case 0xffff: // fill bytes
        if (at(offset) !== 0xff) offset--; // avoid skipping a valid marker
        break;
      default:
        if (at(offset - 3) === 0xff && at(offset - 2) >= 0xc0 && at(offset - 2) <= 0xfe) {
          // could be incorrect encoding: the last 0xFF byte of the previous block was eaten by the encoder
          offset -= 3;
          break;
        } else if (fileMarker === 0xe0 || fileMarker === 0xe1) {
          // Recover from malformed APP1 markers of some phone models (jpeg-js issue #82).
          if (malformedDataOffset !== -1) {
            throw new Error(`JPEG: first unknown marker at offset ${malformedDataOffset.toString(16)}, second unknown marker ${fileMarker.toString(16)} at offset ${(offset - 1).toString(16)}`);
          }
          malformedDataOffset = offset - 1;
          const nextOffset = readUint16();
          if (at(offset + nextOffset - 2) === 0xff) {
            offset += nextOffset - 2;
            break;
          }
        }
        throw new Error(`JPEG: unknown marker ${fileMarker.toString(16)}`);
    }
    fileMarker = readUint16();
  }
  if (frames !== 1 || !frame) throw new Error('JPEG: only single-frame JPEGs are supported');
  if (frame.precision !== 8) throw new Error(`JPEG: ${frame.precision}-bit samples are not supported (8-bit only)`);
  // Each component's quantization table: the last one defined with its index.
  for (const c of frame.components.values()) {
    const qt = quantizationTables[c.quantizationIdx];
    if (qt) c.quantizationTable = qt;
  }

  const width = frame.samplesPerLine, height = frame.scanLines;
  const planes = frame.componentsOrder.map((id) => {
    const c = frame!.components.get(id)!;
    return { lines: buildComponentData(c), scaleX: c.h / frame!.maxH, scaleY: c.v / frame!.maxV };
  });
  const out = new Uint8Array(width * height * 4);
  const n = planes.length;
  if (n !== 1 && n !== 3 && n !== 4) throw new Error(`JPEG: unsupported colour mode (${n} components)`);
  if (n === 4 && !adobe) throw new Error('JPEG: unsupported colour mode (4 components without an Adobe marker)');
  const adobeTransform = !!adobe && !!adobe.transformCode;
  // Default transform: on for 3 components, off for 4; an Adobe transform code != 0 forces it on (jpeg-js's rule).
  const colorTransform = adobeTransform ? true : options.colorTransform ?? (n === 3);
  // Nearest-neighbour upsampling: the same float products as jpeg-js (`0 | (x * scaleX)`).
  const xIndex = planes.map((pl) => Int32Array.from({ length: width }, (_, x) => 0 | (x * pl.scaleX)));
  const rowOf = (pl: (typeof planes)[number], y: number): Uint8Array => pl.lines[0 | (y * pl.scaleY)]!;
  // Values go through a Uint8Array (truncation toward zero), as jpeg-js's intermediate buffer does.
  const tmp = new Uint8Array(4);
  let o = 0;
  for (let y = 0; y < height; y++) {
    const rows = planes.map((pl) => rowOf(pl, y));
    if (n === 1) {
      const l0 = rows[0]!, x0 = xIndex[0]!;
      for (let x = 0; x < width; x++) {
        const Y = l0[x0[x]!]!;
        out[o++] = Y; out[o++] = Y; out[o++] = Y; out[o++] = 255;
      }
    } else if (n === 3) {
      const l0 = rows[0]!, l1 = rows[1]!, l2 = rows[2]!, x0 = xIndex[0]!, x1 = xIndex[1]!, x2 = xIndex[2]!;
      for (let x = 0; x < width; x++) {
        if (!colorTransform) {
          out[o++] = l0[x0[x]!]!; out[o++] = l1[x1[x]!]!; out[o++] = l2[x2[x]!]!;
        } else {
          const Y = l0[x0[x]!]!, Cb = l1[x1[x]!]!, Cr = l2[x2[x]!]!;
          out[o++] = clampTo8bit(Y + 1.402 * (Cr - 128));
          out[o++] = clampTo8bit(Y - 0.3441363 * (Cb - 128) - 0.71413636 * (Cr - 128));
          out[o++] = clampTo8bit(Y + 1.772 * (Cb - 128));
        }
        out[o++] = 255;
      }
    } else {
      const l0 = rows[0]!, l1 = rows[1]!, l2 = rows[2]!, l3 = rows[3]!, x0 = xIndex[0]!, x1 = xIndex[1]!, x2 = xIndex[2]!, x3 = xIndex[3]!;
      for (let x = 0; x < width; x++) {
        let C: number, M: number, Ye: number;
        const K = l3[x3[x]!]!;
        if (!colorTransform) {
          C = l0[x0[x]!]!; M = l1[x1[x]!]!; Ye = l2[x2[x]!]!;
        } else {
          const Y = l0[x0[x]!]!, Cb = l1[x1[x]!]!, Cr = l2[x2[x]!]!;
          C = 255 - clampTo8bit(Y + 1.402 * (Cr - 128));
          M = 255 - clampTo8bit(Y - 0.3441363 * (Cb - 128) - 0.71413636 * (Cr - 128));
          Ye = 255 - clampTo8bit(Y + 1.772 * (Cb - 128));
        }
        // jpeg-js stores 255 - C etc. (inverted CMYK) in its byte buffer, then converts to RGB from those bytes.
        tmp[0] = 255 - C; tmp[1] = 255 - M; tmp[2] = 255 - Ye; tmp[3] = 255 - K;
        const c = tmp[0]!, m = tmp[1]!, ye = tmp[2]!, k = tmp[3]!;
        out[o++] = 255 - clampTo8bit(c * (1 - k / 255) + k);
        out[o++] = 255 - clampTo8bit(m * (1 - k / 255) + k);
        out[o++] = 255 - clampTo8bit(ye * (1 - k / 255) + k);
        out[o++] = 255;
      }
    }
  }
  return { width, height, data: out };
}
