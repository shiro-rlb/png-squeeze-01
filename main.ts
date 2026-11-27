// png-squeeze: lossless PNG recompressor for 1280x720 RGBA screenshots.
//
// Reads every <id>/image.png under the input dir (a stored, unfiltered RGBA
// PNG), and writes the same pixels to the output dir as the smallest PNG it
// can build with Node's built-in zlib:
//   - colour-type reduction (palette / grey / grey+alpha / RGB when lossless)
//   - per-row filter choice among the five PNG filters, scored three ways
//     (minimum sum of absolute signed residuals; and a greedy pass that
//     prices each candidate row by its true deflate cost against the recent
//     output as a preset dictionary)
//   - the best filtered stream is deflated at level 9, with a second pass
//     under the Z_FILTERED strategy when it helps
// Deterministic: the same input always produces the same output bytes.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- CRC32 ----------
const CRC_TABLE = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TABLE[n] = c;
}
function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  out.set(data, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}

// ---------- PNG decode (colour type 6, bit depth 8, non-interlaced) ----------
function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

interface Image {
  width: number;
  height: number;
  rgba: Uint8Array; // width*height*4
}

function decodePng(buf: Buffer): Image {
  let pos = 8; // signature
  let width = 0;
  let height = 0;
  let colorType = -1;
  const idat: Buffer[] = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      colorType = data[9];
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported PNG format');
    } else if (type === 'IDAT') {
      idat.push(Buffer.from(data));
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  if (colorType !== 6) throw new Error('expected colour type 6, got ' + colorType);
  const raw = inflateSync(Buffer.concat(idat));
  const bpp = 4;
  const stride = width * bpp;
  const rgba = new Uint8Array(stride * height);
  let prev: Uint8Array | null = null;
  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    const filter = raw[rowStart];
    const row = rgba.subarray(y * stride, (y + 1) * stride);
    const src = raw.subarray(rowStart + 1, rowStart + 1 + stride);
    for (let i = 0; i < stride; i++) {
      const left = i >= bpp ? row[i - bpp] : 0;
      const up = prev ? prev[i] : 0;
      const upLeft = prev && i >= bpp ? prev[i - bpp] : 0;
      let v = src[i];
      if (filter === 1) v = (v + left) & 0xff;
      else if (filter === 2) v = (v + up) & 0xff;
      else if (filter === 3) v = (v + ((left + up) >> 1)) & 0xff;
      else if (filter === 4) v = (v + paeth(left, up, upLeft)) & 0xff;
      row[i] = v;
    }
    prev = row;
  }
  return { width, height, rgba };
}

// ---------- filtering ----------
// Write row y filtered by f into dst; returns the MSAD score of the result.
function filterRowInto(
  row: Uint8Array,
  prev: Uint8Array | null,
  stride: number,
  bpp: number,
  f: number,
  dst: Uint8Array,
): number {
  let score = 0;
  for (let i = 0; i < stride; i++) {
    const left = i >= bpp ? row[i - bpp] : 0;
    const up = prev ? prev[i] : 0;
    const upLeft = prev && i >= bpp ? prev[i - bpp] : 0;
    let pred = 0;
    if (f === 1) pred = left;
    else if (f === 2) pred = up;
    else if (f === 3) pred = (left + up) >> 1;
    else if (f === 4) pred = paeth(left, up, upLeft);
    const d = (row[i] - pred) & 0xff;
    dst[i] = d;
    score += d < 128 ? d : 256 - d;
  }
  return score;
}

const SCRATCH: Uint8Array[] = [new Uint8Array(0), new Uint8Array(0), new Uint8Array(0), new Uint8Array(0), new Uint8Array(0)];
function scratch(f: number, stride: number): Uint8Array {
  if (SCRATCH[f].length < stride) SCRATCH[f] = new Uint8Array(stride);
  return SCRATCH[f];
}

// mode 'msad': pick the row filter with the smallest residual sum.
// mode 'greedy': pick the row filter whose bytes deflate smallest against
// the recent output stream as a preset dictionary (true marginal cost).
function filterRows(rows: Uint8Array, width: number, height: number, bpp: number, mode: 'msad' | 'greedy'): Buffer {
  const stride = width * bpp;
  const out = Buffer.alloc((stride + 1) * height);
  let prev: Uint8Array | null = null;
  for (let y = 0; y < height; y++) {
    const row = rows.subarray(y * stride, (y + 1) * stride);
    const o = y * (stride + 1);
    let bestFilter = 0;
    if (mode === 'msad') {
      let bestScore = Infinity;
      for (let f = 0; f < 5; f++) {
        const score = filterRowInto(row, prev, stride, bpp, f, scratch(f, stride));
        if (score < bestScore) {
          bestScore = score;
          bestFilter = f;
        }
      }
    } else {
      let bestCost = Infinity;
      const context = o === 0 ? undefined : out.subarray(Math.max(0, o - 32768), o);
      for (let f = 0; f < 5; f++) {
        filterRowInto(row, prev, stride, bpp, f, scratch(f, stride));
        const trial = Buffer.alloc(stride + 1);
        trial[0] = f;
        trial.set(SCRATCH[f].subarray(0, stride), 1);
        const cost = deflateSync(trial, { level: 6, memLevel: 9, dictionary: context }).length;
        if (cost < bestCost) {
          bestCost = cost;
          bestFilter = f;
        }
      }
    }
    out[o] = bestFilter;
    out.set(SCRATCH[bestFilter].subarray(0, stride), o + 1);
    prev = row;
  }
  return out;
}

// Every row filtered with the same fixed filter f. Unfiltered (f = 0) rows
// keep whole pixel patterns intact, which lets deflate's LZ77 stage match
// long repeats in palette-like screenshots -- filtering destroys those.
function fixedFilterRows(rows: Uint8Array, width: number, height: number, bpp: number, f: number): Buffer {
  const stride = width * bpp;
  const out = Buffer.alloc((stride + 1) * height);
  let prev: Uint8Array | null = null;
  for (let y = 0; y < height; y++) {
    const row = rows.subarray(y * stride, (y + 1) * stride);
    const o = y * (stride + 1);
    out[o] = f;
    filterRowInto(row, prev, stride, bpp, f, scratch(0, stride));
    out.set(SCRATCH[0].subarray(0, stride), o + 1);
    prev = row;
  }
  return out;
}

// ---------- PNG encode ----------
function assemblePng(
  width: number,
  height: number,
  colorType: number,
  idat: Buffer,
  palette: Uint8Array | null,
  trns: Uint8Array | null,
): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = colorType;
  const parts: Buffer[] = [Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr)];
  if (palette) parts.push(chunk('PLTE', palette));
  if (trns && trns.length > 0) parts.push(chunk('tRNS', trns));
  parts.push(chunk('IDAT', idat), chunk('IEND', new Uint8Array(0)));
  return Buffer.concat(parts);
}

interface Encoding {
  colorType: number;
  rows: Uint8Array;
  bpp: number;
  palette: Uint8Array | null;
  trns: Uint8Array | null;
}

function encodeBest(width: number, height: number, enc: Encoding): Buffer {
  // Candidate scanline streams: two per-row choosers plus fixed filters.
  const streams: Buffer[] = [
    filterRows(enc.rows, width, height, enc.bpp, 'msad'),
    filterRows(enc.rows, width, height, enc.bpp, 'greedy'),
    fixedFilterRows(enc.rows, width, height, enc.bpp, 0),
    fixedFilterRows(enc.rows, width, height, enc.bpp, 2),
    fixedFilterRows(enc.rows, width, height, enc.bpp, 4),
  ];
  // Screen cheaply at level 6, then finish the two most promising streams
  // at level 9 (the winner also gets a Z_FILTERED attempt).
  const screened = streams
    .map((data) => ({ data, size: deflateSync(data, { level: 6 }).length }))
    .sort((a, b) => a.size - b.size);
  let bestPng: Buffer | null = null;
  for (let i = 0; i < Math.min(2, screened.length); i++) {
    const idat = deflateSync(screened[i].data, { level: 9 });
    const png = assemblePng(width, height, enc.colorType, idat, enc.palette, enc.trns);
    if (!bestPng || png.length < bestPng.length) bestPng = png;
  }
  const winner = screened[0].data;
  const idat = deflateSync(winner, { level: 9, strategy: constants.Z_FILTERED });
  const png = assemblePng(width, height, enc.colorType, idat, enc.palette, enc.trns);
  if (png.length < bestPng!.length) bestPng = png;
  return bestPng!;
}

// ---------- squeeze one image ----------
function squeeze(img: Image): Buffer {
  const { width, height, rgba } = img;
  const pixels = width * height;

  // One analysis pass: colour count (capped), greyness, opacity.
  const colorCount = new Map<number, number>();
  let manyColors = false;
  let allGrey = true;
  let opaque = true;
  for (let i = 0; i < pixels; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const a = rgba[i * 4 + 3];
    if (r !== g || g !== b) allGrey = false;
    if (a !== 255) opaque = false;
    if (!manyColors) {
      const key = (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
      const prevCount = colorCount.get(key);
      if (prevCount === undefined) {
        colorCount.set(key, 1);
        if (colorCount.size > 256) manyColors = true;
      } else {
        colorCount.set(key, prevCount + 1);
      }
    }
  }

  const encodings: Encoding[] = [];

  // Palette encodings when the image has at most 256 distinct colours.
  // Two palette orders: by frequency, and transparent-first then luminance
  // (similar colours get neighbouring indices, which filters exploit).
  if (!manyColors) {
    const byCount = [...colorCount.entries()].sort((x, y) => y[1] - x[1]).map(([key]) => key);
    const lum = (key: number) => 299 * (key & 0xff) + 587 * ((key >>> 8) & 0xff) + 114 * ((key >>> 16) & 0xff);
    const byLuminance = [...colorCount.keys()].sort((a, b) => {
      const aa = (a >>> 24) & 0xff;
      const ab = (b >>> 24) & 0xff;
      const ta = aa === 255 ? 1 : 0;
      const tb = ab === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && aa !== ab) return aa - ab;
      return lum(a) - lum(b) || a - b;
    });
    for (const order of [byCount, byLuminance]) {
      const indexOf = new Map<number, number>();
      const palette = new Uint8Array(order.length * 3);
      const alphas = new Uint8Array(order.length);
      order.forEach((key, idx) => {
        indexOf.set(key, idx);
        palette[idx * 3] = key & 0xff;
        palette[idx * 3 + 1] = (key >>> 8) & 0xff;
        palette[idx * 3 + 2] = (key >>> 16) & 0xff;
        alphas[idx] = (key >>> 24) & 0xff;
      });
      let trnsLen = alphas.length;
      while (trnsLen > 0 && alphas[trnsLen - 1] === 255) trnsLen--;
      const rows = new Uint8Array(pixels);
      for (let i = 0; i < pixels; i++) {
        const key = (rgba[i * 4] | (rgba[i * 4 + 1] << 8) | (rgba[i * 4 + 2] << 16) | (rgba[i * 4 + 3] << 24)) >>> 0;
        rows[i] = indexOf.get(key)!;
      }
      encodings.push({ colorType: 3, rows, bpp: 1, palette, trns: trnsLen > 0 ? alphas.subarray(0, trnsLen) : null });
    }
  }

  if (allGrey) {
    if (opaque) {
      const rows = new Uint8Array(pixels);
      for (let i = 0; i < pixels; i++) rows[i] = rgba[i * 4];
      encodings.push({ colorType: 0, rows, bpp: 1, palette: null, trns: null });
    } else {
      const rows = new Uint8Array(pixels * 2);
      for (let i = 0; i < pixels; i++) {
        rows[i * 2] = rgba[i * 4];
        rows[i * 2 + 1] = rgba[i * 4 + 3];
      }
      encodings.push({ colorType: 4, rows, bpp: 2, palette: null, trns: null });
    }
  } else if (opaque) {
    const rows = new Uint8Array(pixels * 3);
    for (let i = 0; i < pixels; i++) {
      rows[i * 3] = rgba[i * 4];
      rows[i * 3 + 1] = rgba[i * 4 + 1];
      rows[i * 3 + 2] = rgba[i * 4 + 2];
    }
    encodings.push({ colorType: 2, rows, bpp: 3, palette: null, trns: null });
  } else {
    encodings.push({ colorType: 6, rows: rgba, bpp: 4, palette: null, trns: null });
  }

  let best: Buffer | null = null;
  for (const enc of encodings) {
    const png = encodeBest(width, height, enc);
    if (!best || png.length < best.length) best = png;
  }
  return best!;
}

// ---------- main ----------
for (const id of readdirSync(INPUT_DIR).sort()) {
  const src = readFileSync(join(INPUT_DIR, id, 'image.png'));
  let out: Buffer;
  try {
    out = squeeze(decodePng(src));
  } catch {
    out = src; // an exact copy is always a valid (if scoreless) answer
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), out);
}
