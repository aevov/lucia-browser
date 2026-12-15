#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// Acceptance row a6's grader: does the front-end's card renderer read the payload the Rust
// command writes, field for field?
//
//   node tools/shell-render-test.mjs <renderer.js> <payload.json> <report.txt>
//
// <payload.json> is stdout from `cargo run -p browser-shell --example draw_json`, and
// <report.txt> is that command's stderr, which carries the card and byte counts the command
// read off its own payload. <renderer.js> is the module under test; a caller that wants to
// grade an edited copy passes that copy's path, which is what tools/shell-render-local.sh
// does.
//
// Nothing here imports a fixture the renderer wrote. The expected colour, position,
// resonance and card order are recomputed from the payload's own numbers, so a renderer
// that agrees with itself but not with the payload fails.
//
// The two name tables below are the contract with the Rust side. They are written here
// rather than read from shell/src/layout.rs because that is what makes a rename on either
// side of the boundary fail: `tools/shell-render-local.sh` renames one serialised field in
// a scratch copy of the crate and requires the rows named for it to report the difference.
//
// For that report to be possible, a row has to state which payload name it reads before it
// compares anything. Absent names on both sides of a comparison agree, and a row that only
// ever sees `undefined === undefined` after a rename grades nothing, so each row below
// requires its own input to be present and of the right kind first.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const PAYLOAD_FIELDS = ["cards", "extent"];
const CARD_FIELDS = ["color", "id", "resonance", "x", "y"];

const [rendererPath, payloadPath, reportPath] = process.argv.slice(2);
if (!rendererPath || !payloadPath || !reportPath) {
  console.error("usage: node tools/shell-render-test.mjs <renderer.js> <payload.json> <report.txt>");
  process.exit(2);
}

const payloadText = readFileSync(payloadPath, "utf8");
const reportText = readFileSync(reportPath, "utf8");
const renderer = await import(pathToFileURL(resolve(rendererPath)).href);

const report = reportText.match(/draw_json: (\d+) cards, payload (\d+) bytes/);
if (report === null) {
  console.error(`the command reported no card count:\n${reportText}`);
  process.exit(2);
}
const reportedCards = Number(report[1]);
const reportedBytes = Number(report[2]);

let failures = 0;

let graded = 0;

function row(name, body) {
  graded += 1;
  let problem = null;
  let detail = "";
  try {
    detail = body() ?? "";
  } catch (error) {
    problem = error;
    detail = `threw: ${error.message}`;
  }
  if (problem === null && detail === "") {
    console.log(`ok   ${name}`);
  } else {
    console.log(`FAIL ${name}: ${detail}`);
    failures += 1;
  }
}

/// A row returns the reason it failed, or an empty string when it held.
function why(reason) {
  return reason;
}

const payload = JSON.parse(payloadText);
const specs = renderer.specs(payload);

row("the_payload_file_holds_the_bytes_the_command_reported", () => {
  const written = Buffer.byteLength(payloadText, "utf8");
  if (written !== reportedBytes) {
    return why(`the command wrote ${reportedBytes} bytes, the file read ${written}`);
  }
  return "";
});

row("the_payload_carries_the_two_names_the_projection_reads", () => {
  const keys = Object.keys(payload).sort();
  if (keys.join(",") !== [...PAYLOAD_FIELDS].sort().join(",")) {
    return why(`the payload carries [${keys}], expected [${PAYLOAD_FIELDS}]`);
  }
  if (!(Number.isFinite(payload.extent) && payload.extent > 0)) {
    return why(`extent must be a positive number, read ${payload.extent}`);
  }
  return "";
});

row("every_card_carries_the_five_names_the_renderer_reads", () => {
  for (const [index, entry] of payload.cards.entries()) {
    const keys = Object.keys(entry).sort();
    if (keys.join(",") !== [...CARD_FIELDS].sort().join(",")) {
      return why(`card ${index} carries [${keys}], expected [${CARD_FIELDS}]`);
    }
  }
  return "";
});

row("one_card_is_painted_per_command_and_in_payload_order", () => {
  for (const [index, entry] of payload.cards.entries()) {
    if (typeof entry.id !== "string" || entry.id === "") {
      return why(`card ${index} id must be a non-empty string, read ${JSON.stringify(entry.id)}`);
    }
  }
  if (specs.length !== payload.cards.length) {
    return why(`${specs.length} specs for ${payload.cards.length} payload cards`);
  }
  if (specs.length !== reportedCards) {
    return why(
      `the command read ${reportedCards} cards off its own queue, the painted set is ${specs.length}`,
    );
  }
  const painted = specs.map((spec) => spec.attrs["data-card"]);
  const written = payload.cards.map((entry) => entry.id);
  if (painted.join(",") !== written.join(",")) {
    return why(`painted ids [${painted}] in a different order than [${written}]`);
  }
  return "";
});

row("each_painted_background_is_the_payload_triple", () => {
  const channel = (value) => Math.round(value * 255);
  for (const [index, entry] of payload.cards.entries()) {
    if (entry.color === null) continue;
    if (!(Array.isArray(entry.color) && entry.color.length === 3 && entry.color.every((c) => Number.isFinite(c)))) {
      return why(`card ${index} color must be three finite numbers, read ${JSON.stringify(entry.color)}`);
    }
    const expected = `rgb(${entry.color.map(channel).join(", ")})`;
    const painted = specs[index].style.background;
    if (painted !== expected) {
      return why(`card ${index} painted ${painted} for colour ${JSON.stringify(entry.color)}, expected ${expected}`);
    }
  }
  return "";
});

row("each_painted_position_is_the_payload_coordinate", () => {
  const projected = (value) =>
    `${(((value + payload.extent) / (2 * payload.extent)) * 100).toFixed(4)}%`;
  for (const [index, entry] of payload.cards.entries()) {
    for (const axis of ["x", "y"]) {
      const value = entry[axis];
      if (!Number.isFinite(value)) {
        return why(`card ${index} ${axis} must be a finite number, read ${JSON.stringify(value)}`);
      }
      const painted = specs[index].style[axis === "x" ? "left" : "top"];
      const expected = projected(value);
      if (painted !== expected) {
        return why(`card ${index} ${axis}: painted ${painted}, expected ${expected}`);
      }
    }
  }
  return "";
});

row("the_resonance_reaches_the_stylesheet_as_a_number", () => {
  for (const [index, entry] of payload.cards.entries()) {
    if (!Number.isFinite(entry.resonance)) {
      return why(
        `card ${index} resonance must be a finite number, read ${JSON.stringify(entry.resonance)}`,
      );
    }
    const painted = specs[index].style["--lucia-resonance"];
    if (painted !== String(entry.resonance)) {
      return why(`card ${index} carried --lucia-resonance ${painted} for ${entry.resonance}`);
    }
  }
  return "";
});

row("a_card_without_a_colour_paints_no_background", () => {
  // Derived from the emitted payload rather than typed: one created card has its colour
  // removed, which is the shape `Placement` carries for an update. The renderer must paint
  // the move and leave the colour to the stylesheet.
  const moved = JSON.parse(payloadText);
  moved.cards[0].color = null;
  const painted = renderer.specs(moved)[0];
  if (Object.prototype.hasOwnProperty.call(painted.style, "background")) {
    return why(`a colourless card painted background ${painted.style.background}`);
  }
  if (!painted.style.left.endsWith("%") || !painted.style.top.endsWith("%")) {
    return why(`a colourless card lost its position: ${JSON.stringify(painted.style)}`);
  }
  return "";
});

console.log(`rows graded: ${graded}, failing: ${failures}`);
process.exit(failures === 0 ? 0 : 1);
