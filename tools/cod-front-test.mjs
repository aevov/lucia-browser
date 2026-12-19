#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// Acceptance row a16 of docs/cod-integration-plan.md: is the outcome the command returns one the
// front-end parses rather than one it guesses at?
//
//   node tools/cod-front-test.mjs <cod.js> <payload.json> <payload.report>
//
// <payload.json> is stdout from `cargo run -p browser-shell --example cod_json`, which runs the same
// two calls `resolve_conductor` in src-tauri/src/main.rs runs: `browser_shell::resolve_conductor`
// over the gateway URL, the digest and the key, then `browser_shell::cod_outcome` over the outcome
// those calls return. <payload.report> is that command's stderr, which carries the case count, the
// key count and the payload's byte count.
//
// Nothing here supplies an outcome by hand. The strings under test are the ones Rust wrote, so a
// rename on either side of the boundary disagrees with a row rather than with a fixture that moved
// with it. The split between the two readers, read off each row's own body rather than assumed:
// rows 3, 5, 6 and 7 parse the reply with their own `JSON.parse` and so grade what the command
// returned; rows 4 and 11 read it through src/render/cod.js alone and so grade what the page reads;
// rows 9 and 10 read both, taking the expected text from the parse and the printed text from the
// renderer; rows 1, 2 and 8 read neither, one grading the file's bytes against the report, one
// grading the report's key count and one grading that no case carries a field name the page must not
// read. A renderer that refused a family the command sent fails rows 4, 9, 10 and 11 and leaves rows
// 3, 5, 6 and 7 green, which is the attribution the split is for.
//
// Row 11 feeds three strings that are not from the payload, and one of them is the navigation
// outcome shape. That is the claim docs/cod-integration-plan.md section 4 makes and src/render/nav.js
// cannot grade: `readOutcome` refuses this reply's key set and its family list, so this renderer is
// its own reader.
//
// tools/cod-front-local.sh runs this over an unedited emit and then breaks the renderer in named
// places, requiring the rows named for each break to fail and no others to.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const OUTCOME_FIELDS = ["cip", "family", "state"];
const FAMILIES = ["resolved", "unhomed", "refused"];
// The grammar `Registry::from_json` enforces over a `cip`, which PROTOCOLS.md section 5.4 states.
// Single hyphens between alphanumeric segments, so an internal hyphen is admitted here exactly
// as the crate admits it.
const CIP_GRAMMAR = /^cip-[a-z0-9]+(-[a-z0-9]+)*$/;

const [rendererPath, payloadPath, reportPath] = process.argv.slice(2);

if (!rendererPath || !payloadPath || !reportPath) {
  console.error(
    "usage: node tools/cod-front-test.mjs <cod.js> <payload.json> <payload.report>",
  );
  process.exit(2);
}

const renderer = await import(pathToFileURL(resolve(rendererPath)).href);

const payloadText = readFileSync(payloadPath, "utf8");
const report = readFileSync(reportPath, "utf8");

let cases = null;
try {
  cases = JSON.parse(payloadText);
} catch {
  cases = null;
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

/// One case's outcome as the command wrote it, or `null` when it is not JSON text.
function rawOutcome(entry) {
  if (entry === null || typeof entry !== "object" || typeof entry.outcome !== "string") {
    return null;
  }
  try {
    return JSON.parse(entry.outcome);
  } catch {
    return null;
  }
}

/// Every case, or a string saying why the rows below could not read them.
function eachCase(body) {
  if (!Array.isArray(cases)) {
    return `the payload holds ${JSON.stringify(cases).slice(0, 60)}, expected one array`;
  }
  for (const [index, entry] of cases.entries()) {
    const found = body(index, entry);
    if (found !== "") {
      return found;
    }
  }
  return "";
}

row("the_case_file_holds_the_bytes_the_command_reported", () => {
  const held = Buffer.byteLength(payloadText, "utf8");
  const bytes = report.match(/payload (\d+) bytes/);
  if (bytes === null) {
    return `the report ${reportPath} carries no payload figure`;
  }
  if (Number(bytes[1]) !== held) {
    return `the report says ${bytes[1]} bytes and the file holds ${held}`;
  }
  if (!Array.isArray(cases)) {
    return `the payload holds ${JSON.stringify(cases).slice(0, 60)}, expected one array`;
  }
  const counted = report.match(/(\d+) cases over/);
  if (counted === null) {
    return `the report ${reportPath} carries no case count`;
  }
  if (Number(counted[1]) !== cases.length) {
    return `the report says ${counted[1]} cases and the file holds ${cases.length}`;
  }
  return "";
});

row("the_report_counts_one_resolved_case_per_key_it_held", () => {
  const counted = report.match(/(\d+) cases over (\d+) keys/);
  if (counted === null) {
    return `the report ${reportPath} carries no key count`;
  }
  if (!Array.isArray(cases)) {
    return `the payload holds ${JSON.stringify(cases).slice(0, 60)}, expected one array`;
  }
  const resolved = cases.filter((entry) => entry.case === "resolved").length;
  if (Number(counted[2]) !== resolved) {
    return `the report says ${counted[2]} keys and ${resolved} cases are resolved`;
  }
  return "";
});

row("the_run_supplied_a_case_for_each_of_the_three_families", () => {
  if (!Array.isArray(cases)) {
    return `the payload holds ${JSON.stringify(cases).slice(0, 60)}, expected one array`;
  }
  // Attribution: a run with no refusal grades nothing about the state field, and a run with no
  // resolved case grades nothing about the `cip`. Each family is named with its count.
  const seen = { resolved: 0, unhomed: 0, refused: 0 };
  for (const [index, entry] of cases.entries()) {
    const parsed = rawOutcome(entry);
    if (parsed === null) {
      return `case ${index} carries an outcome that is not JSON text: ${
        typeof entry?.outcome
      }`;
    }
    if (seen[parsed.family] === undefined) {
      return `case ${index} carried the family ${parsed.family}, which is not one of [${FAMILIES}]`;
    }
    seen[parsed.family] += 1;
  }
  for (const family of FAMILIES) {
    if (seen[family] === 0) {
      return `no case carried the family ${family}, so this run grades nothing about it`;
    }
  }
  return "";
});

row("every_case_carries_the_three_fields_and_no_fourth", () =>
  eachCase((index, entry) => {
    if (typeof entry.outcome !== "string") {
      return `case ${index} carries an outcome of ${typeof entry.outcome}, expected a string`;
    }
    const read = renderer.readCod(entry.outcome);
    if (read === null) {
      return `case ${index}'s outcome is not the shape the renderer reads: ${entry.outcome.slice(0, 120)}`;
    }
    const keys = Object.keys(read).sort();
    if (keys.join(",") !== [...OUTCOME_FIELDS].sort().join(",")) {
      return `case ${index} read [${keys}], expected [${OUTCOME_FIELDS}]`;
    }
    return "";
  }),
);

row("a_resolved_case_carries_a_conductor_identifier_in_the_registry_grammar", () => {
  let seen = 0;
  const found = eachCase((index, entry) => {
    const parsed = rawOutcome(entry);
    if (parsed === null) {
      return `case ${index} carries an outcome that is not JSON text`;
    }
    if (parsed.family !== "resolved") {
      return "";
    }
    seen += 1;
    if (typeof parsed.cip !== "string" || !CIP_GRAMMAR.test(parsed.cip)) {
      return `case ${index} resolved to the cip ${JSON.stringify(parsed.cip)}, which the registry grammar refuses`;
    }
    if (parsed.state !== "") {
      return `case ${index} resolved and carried the state ${JSON.stringify(parsed.state)}`;
    }
    return "";
  });
  if (found !== "") {
    return found;
  }
  return seen === 0 ? "no case resolved, so this row grades nothing" : "";
});

row("an_unhomed_case_carries_no_conductor_and_no_state", () => {
  let seen = 0;
  const found = eachCase((index, entry) => {
    const parsed = rawOutcome(entry);
    if (parsed === null) {
      return `case ${index} carries an outcome that is not JSON text`;
    }
    if (parsed.family !== "unhomed") {
      return "";
    }
    seen += 1;
    if (parsed.cip !== "") {
      return `case ${index} reported no home and named the conductor ${JSON.stringify(parsed.cip)}`;
    }
    if (parsed.state !== "") {
      return `case ${index} reported no home and carried the state ${JSON.stringify(parsed.state)}`;
    }
    return "";
  });
  if (found !== "") {
    return found;
  }
  return seen === 0 ? "no case reported no home, so this row grades nothing" : "";
});

row("each_refusal_carries_a_state_and_no_conductor", () => {
  let seen = 0;
  const found = eachCase((index, entry) => {
    const parsed = rawOutcome(entry);
    if (parsed === null) {
      return `case ${index} carries an outcome that is not JSON text`;
    }
    if (parsed.family !== "refused") {
      return "";
    }
    seen += 1;
    if (parsed.cip !== "") {
      return `case ${index} was refused and named the conductor ${JSON.stringify(parsed.cip)}`;
    }
    if (typeof parsed.state !== "string" || parsed.state === "") {
      return `case ${index} was refused and carried no state, so the row it prints would say nothing`;
    }
    return "";
  });
  if (found !== "") {
    return found;
  }
  return seen === 0 ? "no case was refused, so this row grades nothing" : "";
});

row("no_case_carries_the_field_the_page_must_not_read", () =>
  eachCase((index, entry) => {
    if (typeof entry.outcome !== "string") {
      return `case ${index} carries an outcome of ${typeof entry.outcome}, expected a string`;
    }
    if (entry.outcome.includes("cod_url")) {
      // The state is not printed: a digest refusal carries two 64-character hex strings and this
      // row is about a field name, not about the text a refusal rendered.
      return `case ${index} (${entry.case}) carries cod_url in its outcome`;
    }
    return "";
  }),
);

row("the_output_row_names_the_family_and_a_resolved_case_names_its_conductor", () =>
  eachCase((index, entry) => {
    const parsed = rawOutcome(entry);
    if (parsed === null) {
      return `case ${index} carries an outcome that is not JSON text`;
    }
    let expected;
    if (parsed.family === "refused") {
      expected = `refused: ${parsed.state}`;
    } else if (parsed.family === "unhomed") {
      expected = "unhomed";
    } else {
      expected = `resolved: ${parsed.cip}`;
    }
    const said = renderer.codText(entry.outcome);
    if (said !== expected) {
      return `case ${index} said ${JSON.stringify(said)}, expected ${JSON.stringify(expected)}`;
    }
    return "";
  }),
);

row("the_output_row_is_coloured_refused_only_for_a_refusal", () =>
  eachCase((index, entry) => {
    const parsed = rawOutcome(entry);
    if (parsed === null) {
      return `case ${index} carries an outcome that is not JSON text`;
    }
    const expected = parsed.family === "refused" ? "refused" : "ok";
    const said = renderer.codState(entry.outcome);
    if (said !== expected) {
      return `case ${index} (${parsed.family}) was coloured ${said}, expected ${expected}`;
    }
    return "";
  }),
);

row("a_reply_the_renderer_cannot_read_is_reported_as_no_reply", () => {
  // The three strings are not from the payload. The third is the navigation outcome shape, and
  // refusing it is the claim src/render/nav.js's `readOutcome` cannot grade: that function takes a
  // key set of family, label and state and a family list of mesh, external and refused, so this
  // renderer has to be its own reader rather than a call to it.
  const refused = ["", "not json", '{"family":"mesh","label":"x","state":""}'];
  for (const [index, text] of refused.entries()) {
    const read = renderer.readCod(text);
    if (read !== null) {
      return `string ${index} read as ${JSON.stringify(read)}, expected null`;
    }
    const said = renderer.codText(text);
    if (said !== "") {
      return `string ${index} printed ${JSON.stringify(said)}, expected an empty row`;
    }
    const state = renderer.codState(text);
    if (state !== "refused") {
      return `string ${index} was coloured ${state}, expected refused`;
    }
  }
  return "";
});

console.log(`rows graded: ${graded}, failing: ${failures}`);
process.exit(failures === 0 ? 0 : 1);