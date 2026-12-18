#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// Acceptance row a11's grader: is the tab list one value, and does the front-end read it?
//
//   node tools/tab-list-test.mjs <tabs.json> label=title [label=title ...]
//
// <tabs.json> is stdout from `cargo run -p browser-shell --example tabs_json`, which runs the same
// function `list_tabs` in src-tauri/src/main.rs returns over the windows the binary holds. The
// label and title pairs on the command line are the pairs that caller asked for, so the expected
// count, the expected labels and the expected titles come from the command line rather than from
// the encoder's own output. A list that dropped a window, reordered it, or renamed a field
// disagrees with them.
//
// Each row states the names it reads before it compares anything, for the reason recorded at the
// top of tools/shell-render-test.mjs: absent names on both sides of a comparison agree, and a row
// that only ever saw `undefined === undefined` after a rename grades nothing.
//
// tools/tab-list-local.sh runs this over an unedited emit and then breaks the encoder in three
// places, requiring the rows named for each break to fail and no others to.

import { readFileSync } from "node:fs";

const LIST_FIELDS = ["tabs"];
const TAB_FIELDS = ["label", "title"];

const [listPath, ...asked] = process.argv.slice(2);
if (!listPath || asked.length === 0) {
  console.error(
    "usage: node tools/tab-list-test.mjs <tabs.json> label=title [label=title ...]",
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

let list;
try {
  list = JSON.parse(readFileSync(listPath, "utf8"));
} catch (error) {
  console.error(`the file ${listPath} is not the JSON the command wrote: ${error.message}`);
  process.exit(2);
}
if (list === null || typeof list !== "object" || Array.isArray(list)) {
  console.error(`the file ${listPath} holds ${JSON.stringify(list)}, expected one object`);
  process.exit(2);
}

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

row("the_list_is_one_key_holding_one_array", () => {
  const keys = Object.keys(list).sort();
  if (keys.join(",") !== [...LIST_FIELDS].sort().join(",")) {
    return `the list carries [${keys}], expected [${LIST_FIELDS}]`;
  }
  if (!Array.isArray(list.tabs)) {
    return `tabs is not an array, read ${JSON.stringify(list.tabs)}`;
  }
  return "";
});

row("one_entry_per_window_the_caller_asked_for", () => {
  const entries = list.tabs;
  for (const [index, entry] of entries.entries()) {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
      return `entry ${index} is not an object, read ${JSON.stringify(entry)}`;
    }
  }
  if (entries.length !== wanted.length) {
    return `the list holds ${entries.length} entries for the ${wanted.length} windows asked for`;
  }
  const printed = entries.map((entry) => entry.label).sort();
  const expected = wanted.map((entry) => entry.label).sort();
  if (printed.join(",") !== expected.join(",")) {
    return `the labels printed are [${printed}], the labels asked for are [${expected}]`;
  }
  return "";
});

row("the_list_is_in_label_order", () => {
  // Both sides order bytes: the encoder sorts `String` by its bytes, and the labels below are
  // ASCII, where a JavaScript comparison and a byte comparison agree.
  const labels = list.tabs.map((entry) => entry.label);
  for (let index = 1; index < labels.length; index += 1) {
    if (labels[index - 1] > labels[index]) {
      return `${labels[index - 1]} is printed before ${labels[index]}, which is not ascending`;
    }
  }
  return "";
});

row("each_entry_carries_the_two_names_the_strip_reads", () => {
  for (const [index, entry] of list.tabs.entries()) {
    const keys = Object.keys(entry).sort();
    if (keys.join(",") !== [...TAB_FIELDS].sort().join(",")) {
      return `entry ${index} carries [${keys}], expected [${TAB_FIELDS}]`;
    }
    if (typeof entry.label !== "string" || typeof entry.title !== "string") {
      return `entry ${index} carries a label of ${typeof entry.label} and a title of ${typeof entry.title}`;
    }
    const ask = wanted.find((asked) => asked.label === entry.label);
    if (ask === undefined) {
      return `entry ${index} carries the label ${entry.label}, which was not asked for`;
    }
    if (ask.title !== entry.title) {
      return `the label ${entry.label} carries the title ${entry.title}, asked for ${ask.title}`;
    }
  }
  return "";
});

console.log(`rows graded: ${graded}, failing: ${failures}`);
process.exit(failures === 0 ? 0 : 1);