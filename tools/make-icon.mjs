#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// Write the bundle icons under src-tauri/icons/.
//
//   node tools/make-icon.mjs
//
// The files are PNGs encoded here rather than drawn in an editor so a reviewer can read
// the bytes back: `tauri::generate_context!` refuses to compile if a listed icon is
// missing, the deb bundle needs them, and a binary blob committed without a generator is
// not reproducible. The three tiles are the first three card colours the engine paints
// (crates/nara-engine/src/lib.rs, step 7): superposition, gate, measurement.
//
// Dependencies: node:zlib only.

import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync, statSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = resolve(repo, "src-tauri", "icons");

const SIZES = [
  ["32x32.png", 32],
  ["128x128.png", 128],
  ["128x128@2x.png", 256],
  ["icon.png", 512],
];

const INK = [10, 12, 20];
const INK_RAISED = [20, 26, 51];
const CARDS = [
  { cx: 0.3, cy: 0.62, rgb: [0, 204, 255] },
  { cx: 0.5, cy: 0.38, rgb: [204, 0, 255] },
  { cx: 0.7, cy: 0.66, rgb: [255, 204, 0] },
];
const CARD_W = 0.26;
const CARD_H = 0.42;
const RADIUS = 0.22;
const CARD_RADIUS = 0.035;

const crcTable = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (const b of bytes) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([length, body, crc]);
}

function encodePng(size, rgba) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // truecolour with alpha
  const raw = Buffer.alloc(size * (size * 4 + 1));
  for (let y = 0; y < size; y += 1) {
    raw[y * (size * 4 + 1)] = 0; // no filtering
    rgba.copy(raw, y * (size * 4 + 1) + 1, y * size * 4, (y + 1) * size * 4);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/// The signed distance to a rounded rectangle's edge, negative inside.
function roundedRectDistance(px, py, cx, cy, half, radius) {
  const qx = Math.abs(px - cx) - (half[0] - radius);
  const qy = Math.abs(py - cy) - (half[1] - radius);
  const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
  return Math.min(Math.max(qx, qy), 0) + outside - radius;
}

function mix(a, b, t) {
  return a.map((channel, index) => Math.round(channel + (b[index] - channel) * t));
}

function blend(base, over) {
  const [r, g, b, alpha] = over;
  if (alpha === 0) return base;
  const t = alpha / 255;
  const [br, bg, bb, ba] = base;
  const out = mix([br, bg, bb], [r, g, b], t);
  return [out[0], out[1], out[2], Math.max(ba, alpha)];
}

function render(size) {
  const pixels = Buffer.alloc(size * size * 4);
  const radius = size * RADIUS;
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const px = x + 0.5;
      const py = y + 0.5;
      const tile = roundedRectDistance(px, py, size / 2, size / 2, [size / 2, size / 2], radius);
      let pixel = [0, 0, 0, 0];
      if (tile < -0.5) {
        pixel = [...mix(INK, INK_RAISED, py / size), 255];
        for (const card of CARDS) {
          const d = roundedRectDistance(
            px,
            py,
            card.cx * size,
            card.cy * size,
            [(CARD_W / 2) * size, (CARD_H / 2) * size],
            CARD_RADIUS * size,
          );
          if (d < -0.5) {
            pixel = blend(pixel, [...card.rgb, 255]);
          } else if (d < 0.5) {
            pixel = blend(pixel, [240, 244, 255, 190]);
          }
        }
      } else if (tile < 0.5) {
        pixel = [150, 170, 220, Math.round(255 * (0.5 - tile))];
      }
      const at = (y * size + x) * 4;
      pixels.writeUInt8(pixel[0], at);
      pixels.writeUInt8(pixel[1], at + 1);
      pixels.writeUInt8(pixel[2], at + 2);
      pixels.writeUInt8(pixel[3], at + 3);
    }
  }
  return encodePng(size, pixels);
}

mkdirSync(outDir, { recursive: true });
for (const [name, size] of SIZES) {
  const path = resolve(outDir, name);
  writeFileSync(path, render(size));
  process.stdout.write(`wrote ${name} ${size}x${size} ${statSync(path).size} bytes\n`);
}
