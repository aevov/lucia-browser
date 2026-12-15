#!/usr/bin/env node
// Emits the mesh's own coordinate answers for a synthetic vector file.
//
// This is the JavaScript half of the parity read that tools/parity-local.sh
// diffs against `cargo run -p cod-client --example coordinate-probe`. It imports
// the real conductor module from the private cr8OS checkout, replaces only its
// `CONDUCTORS` row list with the synthetic rows from the vector file, and calls
// the shipped `fnv1a`, `hrw` and `ownerOrder` unchanged. No production identity
// reaches the output: the printed rows are coordinate names, hex-encoded inputs,
// synthetic cips and integer scores.
//
// With --mutant, it also applies one textual edit to that in-memory copy so the
// harness can prove the parity diff is sensitive to each rule. A mutant that
// cannot be applied is an error, not a silent pass.
//
// Usage: node tools/parity-js.mjs --module <cod-conductors.js> --vectors <coordinate-vectors.json> [--mutant <name>]

import { readFileSync, writeFileSync, unlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const MUTANTS = {
  "slot-last": [
    /return fmix32\(fnv1a\(String\(slot\)[\s\S]*?\)\);/,
    "return fmix32(fnv1a(cip + '\\u0000' + key + '\\u0000' + String(slot)));",
  ],
  "sort-ascending": [/\(b\.score - a\.score\)/, "(a.score - b.score)"],
  "degraded-by-cip": [/degradedSet\.has\(c\.qpid\)/, "degradedSet.has(c.cip)"],
  "weight-ignored": [
    /const w = c\.weight > 1 \? c\.weight : 1;/,
    "const w = 1;",
  ],
  "fnv-basis-off-by-one": [/let h = 0x811c9dc5;/, "let h = 0x811c9dc4;"],
};

function fail(message) {
  process.stderr.write(`parity-js: ${message}\n`);
  process.exit(2);
}

function args(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i];
    const value = argv[i + 1];
    if (!flag?.startsWith("--") || value === undefined) fail(`bad argument list: ${argv.join(" ")}`);
    out[flag.slice(2)] = value;
  }
  return out;
}

const opts = args(process.argv.slice(2));
if (!opts.module || !opts.vectors) {
  fail("usage: parity-js.mjs --module <cod-conductors.js> --vectors <coordinate-vectors.json> [--mutant <name>]");
}
const mutant = opts.mutant ?? "";
if (mutant && !Object.hasOwn(MUTANTS, mutant)) {
  fail(`unknown mutant ${mutant}; known: ${Object.keys(MUTANTS).join(", ")}`);
}

const vectors = JSON.parse(readFileSync(opts.vectors, "utf8"));
for (const field of ["comment", "rows", "keys", "fnv1aInputs", "degradedCases"]) {
  if (vectors[field] === undefined) fail(`vector file declares no ${field}`);
}
for (const c of vectors.degradedCases) {
  if (c.by === "none" && c.names.length) fail(`case ${c.id} is by=none but names rows`);
  if ((c.by === "qpid" || c.by === "cip") && !c.names.length) {
    fail(`case ${c.id} names no row, so it cannot grade anything`);
  }
  if (!["none", "qpid", "cip"].includes(c.by)) fail(`case ${c.id} has by=${c.by}`);
}
if (!vectors.keys.length) fail("vector file declares no keys");

let source = readFileSync(opts.module, "utf8");

// Swap the production row list for the synthetic one. The pattern must fire: if
// the module stops declaring CONDUCTORS as a literal array, this harness is
// grading nothing and must say so.
const rowsLiteral = `export const CONDUCTORS = ${JSON.stringify(
  vectors.rows.map((r) => ({ ...r, role: "parity-orbital", compute: false })),
  null,
  2,
)};`;
const declared = /export const CONDUCTORS = \[[\s\S]*?\n\];/;
if (!declared.test(source)) fail(`${opts.module} has no CONDUCTORS array literal to replace`);
source = source.replace(declared, rowsLiteral);

if (mutant) {
  const [pattern, replacement] = MUTANTS[mutant];
  if (!pattern.test(source)) fail(`mutant ${mutant} does not match ${opts.module}`);
  source = source.replace(pattern, replacement);
}

// A coordinate of record that disagrees is a divergence even when both ports
// compute the same order, so check it here rather than lose the row.
const subjectPath = join(
  tmpdir(),
  `cod-subject-${mutant || "baseline"}-${process.pid}-${Date.now()}.mjs`,
);
writeFileSync(subjectPath, source);
let subject;
try {
  subject = await import(`file://${subjectPath}`);
} finally {
  unlinkSync(subjectPath);
}
for (const fn of ["fnv1a", "hrw", "ownerOrder", "COORDINATE"]) {
  if (subject[fn] === undefined) fail(`${opts.module} exports no ${fn}`);
}

const hex = (s) => Buffer.from(s, "utf8").toString("hex");
const lines = [];

lines.push(`coordinate\t${subject.COORDINATE}`);

for (const input of vectors.fnv1aInputs) {
  lines.push(`fnv1a\t${hex(input)}\t${subject.fnv1a(input)}`);
}

for (const key of vectors.keys) {
  for (const row of vectors.rows) {
    const slots = row.weight > 1 ? row.weight : 1;
    for (let slot = 0; slot < slots; slot++) {
      lines.push(
        `hrw\t${slot}\t${hex(row.cip)}\t${hex(key)}\t${subject.hrw(key, row.cip, slot)}`,
      );
    }
  }
}

for (const c of vectors.degradedCases) {
  const degraded = new Set(c.names);
  for (const key of vectors.keys) {
    const order = subject.ownerOrder(key, degraded).map((row) => row.cip).join(",");
    lines.push(`order\t${c.id}\t${hex(key)}\t${order}`);
  }
}

const unfiltered = subject.ownerOrder(vectors.keys[0], new Set());
for (const row of vectors.rows) {
  const held = unfiltered.filter((c) => c.cip === row.cip).length;
  lines.push(`slots\t${row.cip}\t${held}`);
}

process.stdout.write(`${lines.join("\n")}\n`);
