#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// Acceptance row a13's second claim and row a11's second half: does the front-end keep what was
// typed across a refusal, and does the strip print every window the binary holds?
//
//   node tools/nav-front-test.mjs <nav.js> <cases.json> <cases.report> \
//          <tabs.json> <tabs.report> label=title [label=title ...]
//
// <cases.json> is stdout from `cargo run -p browser-shell --example outcome_json`, which runs the
// same two calls `create_tab` and `navigate` in src-tauri/src/main.rs run: `dispatch`, then
// `outcome` over the family it named. <tabs.json> is stdout from the `tabs_json` example, the same
// function `list_tabs` returns. The label and title pairs on the command line are the pairs that
// caller asked for, so the expected count, labels and titles come from the command line rather than
// from either encoder's output.
//
// Nothing here supplies an outcome by hand. The strings under test are the ones Rust wrote, so a
// rename on either side of the boundary disagrees with a row rather than with a fixture that moved
// with it. Each row states the names it reads before it compares anything, for the reason recorded
// at the top of tools/shell-render-test.mjs: absent names on both sides of a comparison agree, and
// a row that only ever saw `undefined === undefined` after a rename grades nothing.
//
// The functions this file calls are the pure ones in src/render/nav.js. `paintStrip` touches a
// document and is not called here.
//
// tools/nav-front-local.sh runs this over unedited emits and then breaks the front-end and the
// encoder in named places, requiring the rows named for each break to fail and no others to.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const TAB_FIELDS = ["label", "title"];
const OUTCOME_FIELDS = ["family", "label", "state"];
const FAMILIES = ["mesh", "external", "refused"];

const [
  rendererPath,
  casesPath,
  casesReportPath,
  tabsPath,
  tabsReportPath,
  ...asked
] = process.argv.slice(2);

if (
  !rendererPath ||
  !casesPath ||
  !casesReportPath ||
  !tabsPath ||
  !tabsReportPath ||
  asked.length === 0
) {
  console.error(
    "usage: node tools/nav-front-test.mjs <nav.js> <cases.json> <cases.report> <tabs.json> <tabs.report> label=title [...]",
  );
  process.exit(2);
}

const wanted = asked.map((entry) => {
  const split = entry.indexOf("=");
  if (split < 0) {
    console.error(`the pair ${entry} names no title, expected label=title`);
    process.exit(2);
  }
  return { label: entry.slice(0, split), title: entry.slice(split + 1) };
});

const renderer = await import(pathToFileURL(resolve(rendererPath)).href);

const casesText = readFileSync(casesPath, "utf8");
const casesReport = readFileSync(casesReportPath, "utf8");
const tabsText = readFileSync(tabsPath, "utf8");
const tabsReport = readFileSync(tabsReportPath, "utf8");

let failures = 0;
let graded = 0;

function row(name, body) {
  graded += 1;
  let detail = "";
  try {
    detail = body() ?? "";
  } catch (error) {
    detail = `threw: ${error.message}`;
  }
  if (detail === "") {
    console.log(`ok   ${name}`);
  } else {
    console.log(`FAIL ${name}: ${detail}`);
    failures += 1;
  }
}

const cases = JSON.parse(casesText);
const list = JSON.parse(tabsText);

row("the_case_file_holds_the_bytes_the_command_reported", () => {
  const match = casesReport.match(/payload (\d+) bytes/);
  if (match === null) {
    return `the report ${casesReportPath} carries no payload figure`;
  }
  const reported = Number(match[1]);
  if (reported !== Buffer.byteLength(casesText, "utf8")) {
    return `the report says ${reported} bytes and the file holds ${Buffer.byteLength(casesText, "utf8")}`;
  }
  if (!Array.isArray(cases)) {
    return `the case file holds ${JSON.stringify(cases).slice(0, 60)}, expected one array`;
  }
  const counted = casesReport.match(/(\d+) cases? over/);
  if (counted === null) {
    return `the report ${casesReportPath} carries no case count`;
  }
  if (Number(counted[1]) !== cases.length) {
    return `the report says ${counted[1]} cases and the file holds ${cases.length}`;
  }
  return "";
});

row("every_case_carries_one_of_the_three_families", () => {
  for (const [index, entry] of cases.entries()) {
    if (typeof entry.outcome !== "string") {
      return `case ${index} carries an outcome of ${typeof entry.outcome}, expected a string`;
    }
    const read = renderer.readOutcome(entry.outcome);
    if (read === null) {
      return `case ${index}'s outcome is not the shape the renderer reads: ${entry.outcome}`;
    }
    const keys = Object.keys(read).sort();
    if (keys.join(",") !== [...OUTCOME_FIELDS].sort().join(",")) {
      return `case ${index} read [${keys}], expected [${OUTCOME_FIELDS}]`;
    }
  }
  return "";
});

row("the_run_supplied_a_case_for_each_family", () => {
  // Attribution: a run with no refusal grades nothing about row a13, and a run with no load grades
  // nothing about what the address field holds after one. Each family is named with its count.
  const seen = { mesh: 0, external: 0, refused: 0 };
  for (const entry of cases) {
    const read = renderer.readOutcome(entry.outcome);
    if (read === null) {
      continue;
    }
    if (seen[read.family] === undefined) {
      return `case ${entry.address} carried the family ${read.family}, which is not one of [${FAMILIES}]`;
    }
    seen[read.family] += 1;
  }
  for (const family of FAMILIES) {
    if (seen[family] === 0) {
      return `no case carried the family ${family}, so this run grades nothing about it`;
    }
  }
  return "";
});

row("a_refusal_keeps_the_typed_address_and_a_load_does_not", () => {
  for (const entry of cases) {
    const read = renderer.readOutcome(entry.outcome);
    if (read === null) {
      continue;
    }
    const held = renderer.barValue(entry.outcome, entry.address);
    if (read.family === "refused") {
      if (held !== entry.address) {
        return `the refusal for ${entry.address} left the field holding ${JSON.stringify(held)}`;
      }
    } else if (held !== null) {
      return `the ${read.family} outcome for ${entry.address} left the field holding ${JSON.stringify(held)}, expected null so the caller reads the window's own address`;
    }
  }
  return "";
});

row("the_status_row_names_the_family_and_a_refusal_carries_its_state", () => {
  for (const entry of cases) {
    const read = renderer.readOutcome(entry.outcome);
    if (read === null) {
      continue;
    }
    const said = renderer.statusText(entry.outcome);
    if (read.family === "refused") {
      if (said !== `refused: ${read.state}`) {
        return `the refusal for ${entry.address} said ${JSON.stringify(said)}, expected ${JSON.stringify(`refused: ${read.state}`)}`;
      }
    } else if (said !== read.family) {
      return `the ${read.family} outcome for ${entry.address} said ${JSON.stringify(said)}`;
    }
  }
  return "";
});

row("the_typed_address_is_not_in_the_outcome_string", () => {
  for (const entry of cases) {
    if (entry.outcome.includes(entry.address)) {
      return `the outcome for ${entry.address} carries the typed address: ${entry.outcome}`;
    }
  }
  return "";
});

row("the_strip_file_holds_the_bytes_the_command_reported", () => {
  const match = tabsReport.match(/payload (\d+) bytes/);
  if (match === null) {
    return `the report ${tabsReportPath} carries no payload figure`;
  }
  const reported = Number(match[1]);
  const held = Buffer.byteLength(tabsText, "utf8");
  if (reported !== held) {
    return `the report says ${reported} bytes and the file holds ${held}`;
  }
  return "";
});

row("the_strip_prints_one_entry_per_window_the_caller_asked_for", () => {
  // Both sides order bytes here, as they do at tools/tab-list-test.mjs:97: `tab_list` emits
  // ascending label order and the labels below are ASCII, where a JavaScript comparison and a byte
  // comparison agree. The order this strip prints is a separate row, because a strip that reordered
  // what it was given would agree with a sorted expectation on both sides of this one.
  const entries = renderer.strip(list);
  if (entries.length !== wanted.length) {
    return `the strip printed ${entries.length} entries for the ${wanted.length} windows asked for`;
  }
  const printed = entries.map((entry) => entry.label).sort();
  const expected = wanted.map((entry) => entry.label).sort();
  if (printed.join(",") !== expected.join(",")) {
    return `the labels printed are [${printed}], the labels asked for are [${expected}]`;
  }
  return "";
});

row("the_strip_prints_the_entries_in_the_order_the_list_gave", () => {
  // The expectation is the emit's own order rather than the command line's, and that is not a
  // fixture grading itself: what `tab_list` puts in that order is graded against the command line by
  // `the_list_is_in_label_order` in tools/tab-list-test.mjs, and this row grades only the second
  // half of the path — that src/render/nav.js sorts nothing, which is rule 2 in its header. A strip
  // that reordered would pass every other row here.
  const entries = renderer.strip(list);
  const given = list.tabs.map((entry) => entry.label);
  const printed = entries.map((entry) => entry.label);
  if (printed.join(",") !== given.join(",")) {
    return `the strip printed [${printed}] and the list gave [${given}]`;
  }
  return "";
});

row("each_entry_carries_the_two_names_the_strip_reads", () => {
  const entries = renderer.strip(list);
  for (const [index, entry] of entries.entries()) {
    const keys = Object.keys(entry).sort();
    if (keys.join(",") !== [...TAB_FIELDS].sort().join(",")) {
      return `entry ${index} carries [${keys}], expected [${TAB_FIELDS}]`;
    }
    const match = wanted.find((pair) => pair.label === entry.label);
    if (match === undefined) {
      return `entry ${index} carries the label ${entry.label}, which was not asked for`;
    }
    if (match.title !== entry.title) {
      return `the label ${entry.label} carries the title ${entry.title}, asked for ${match.title}`;
    }
  }
  return "";
});

console.log(`rows graded: ${graded}, failing: ${failures}`);
process.exit(failures === 0 ? 0 : 1);