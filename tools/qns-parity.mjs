#!/usr/bin/env node
// QNS record and frame parity: what `qns-client` concludes, against what the schema generator recorded.
//
// The fixture sets under `specs/qns/` and `specs/htq/` are produced by `tools/qschema.mjs` and
// `tools/qns-sign.mjs` in the private cr8OS checkout, and each manifest states, per fixture, the
// codec line both decoders must print, the signed span, the tagged digest, and the BIP-340 verdict
// under each fixture key. Each `cases[]` entry also carries an `ENC` line, the bytes an encoder given
// that case must write, which is what grades this crate's encoder against data this crate did not
// produce. This script drives the Rust probe over those files and diffs the rows.
//
// It is the read that CI cannot run: the schemas and fixtures are not published, so the comparison
// happens on a maintainer host. `tools/qns-parity-local.sh` is the wrapper that builds the probe and
// applies the mutants; this file only compares.
//
// Usage: node tools/qns-parity.mjs --spec <cr8OS checkout> --probe <record-probe binary>

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const WIDTHS = { u8: 1, u16: 2, u32: 4, u64: 8 };

function fail(message) {
  process.stderr.write(`qns-parity: ${message}\n`);
  process.exit(2);
}

function args(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i];
    const value = argv[i + 1];
    if (!flag?.startsWith("--") || value === undefined) fail(`bad argument pair at ${flag}`);
    out[flag.slice(2)] = value;
  }
  return out;
}

const opt = args(process.argv.slice(2));
if (!opt.spec || !opt.probe) fail("usage: --spec <cr8OS checkout> --probe <record-probe>");

const specRoot = resolve(opt.spec);
const qnsRoot = join(specRoot, "specs/qns");
const htqRoot = join(specRoot, "specs/htq");
const read = (p) => {
  try {
    return readFileSync(p, "utf8");
  } catch (e) {
    fail(`cannot read ${p}: ${e.message}`);
  }
};
const readJson = (p) => JSON.parse(read(p));

// A fixture path in a manifest is relative to that manifest's directory, except the cross-checks
// the signer recorded by repository path (`specs/qns/fixtures/good.bin`), which are absolute inside
// the checkout.
function fixturePath(manifestDir, file) {
  return file.startsWith("specs/") ? join(specRoot, file) : join(manifestDir, file);
}

// `signed_span` is prose in the schema ("header plus every body except the signature body"), so the
// width the crate must report is derived the same way the generator derives it: sum the fixed-width
// header fields, then every body ceiling whose length field is not the signature's.
function deriveSignedMax(schema) {
  const lenFields = new Map();
  for (const f of schema.fields) if (f.max !== undefined) lenFields.set(f.id, f.max);
  let signed = 0;
  for (const f of schema.fields) {
    if (f.kind in WIDTHS) signed += WIDTHS[f.kind];
    else if (f.kind === "fixed") {
      const w = f.len ?? schema.abi?.pq_bind_len;
      if (w === undefined) fail(`${schema.name}: fixed field ${f.id} states no width`);
      signed += w;
    } else if (f.id !== "sig") signed += lenFields.get(f.length_ref) ?? 0;
  }
  return signed;
}

const rows = [];
const commands = [];

/* ── layout tables ──────────────────────────────────────────────────────────────── */

// Three generated tables, each with the fixture directory that its own generator wrote beside it. The
// row name comes from the schema and the manifest rather than from a list here, so a renamed table
// shows up as a layout mismatch instead of as a missing row.
const sets = [
  { dir: join(qnsRoot, "fixtures"), schema: join(qnsRoot, "record.v1.json"), label: "v1" },
  { dir: join(qnsRoot, "fixtures-v2"), schema: join(qnsRoot, "record.v2.json"), label: "v2" },
  { dir: join(htqRoot, "fixtures"), schema: join(htqRoot, "frame.v2.json"), label: "frame" },
];

for (const s of sets) {
  const manifest = readJson(join(s.dir, "manifest.json"));
  const schema = readJson(s.schema);
  if (schema.name !== manifest.name) {
    fail(`${s.dir}: the manifest names ${manifest.name} and the schema names ${schema.name}`);
  }
  const name = manifest.name;
  commands.push(["layout", name]);
  s.line = name;
  s.expect = {
    layout: name,
    header_len: manifest.header_len,
    max_bytes: manifest.max_bytes,
    signed_max: deriveSignedMax(schema),
    // A schema with no `abi` block states no digest domain, and the table that mirrors it must carry
    // none: the probe prints `-` and 0 for such a layout, which is what these two reads compare.
    sign_tag: schema.abi?.sign_tag ?? "-",
    signature_len: schema.abi?.register_sig_len ?? 0,
    fields: schema.fields.length,
  };
  s.manifest = manifest;
  s.schema = schema;
}

/* ── decode rows: the mutants each manifest states a rule for ───────────────────── */

// Each `decode` row names the table the generator graded that fixture against. `decode_any` tries the
// layouts in order and, for bytes no layout accepts, reports the first candidate, so a version-2 mutant
// prints a version-1 rule there; the manifest's line is the v2 rule. The table-selection behaviour the
// explicit argument skips is still graded: every SPAN row decodes through `decode_any` and prints the
// layout name the signed manifest recorded.

for (const s of sets) {
  for (const f of s.manifest.fixtures) {
    const path = fixturePath(s.dir, f.file);
    commands.push(["decode", path, s.line]);
    rows.push({
      name: `decode:${s.label}:${f.file}`,
      expected: f.ok_line,
      probeKey: `DECODE\t${path}`,
    });
  }
}

/* ── decode rows: the target-kind cases cases.txt records field by field ────────── */

for (const s of sets) {
  for (const line of read(join(s.dir, "cases.txt")).split("\n")) {
    if (!line.trim()) continue;
    const [label, fields, hexbytes, file] = line.split("\t");
    if (!file) fail(`cases.txt row ${label} carries no file column`);
    const path = fixturePath(s.dir, file);
    commands.push(["decode", path, s.line]);
    rows.push({
      name: `case:${s.label}:${label}`,
      expected: `OK ${s.line} ${hexbytes.length / 2} ${fields}`,
      probeKey: `DECODE\t${path}`,
    });
  }
}

/* ── encoder rows: the ENC line each manifest records ───────────────────────────── */

// The generator states, for every case and for each set's `good.bin`, the exact bytes an encoder given
// that case's field values must write. `roundtrip` reads those fixtures, zeroes each length field, and
// hands the record to `codec::encode`, so what the row grades is the derivation of a length from the
// body it measures plus the write of every field, and the second decode grades the read. Nothing here
// is this crate's own number: `encode_line` and `ok_line` come from the manifests.

for (const s of sets) {
  for (const c of s.manifest.cases) {
    const path = fixturePath(s.dir, c.file);
    commands.push(["roundtrip", path, s.line]);
    rows.push({
      name: `encode:${s.label}:${c.name}`,
      expected: `${c.encode_line} equal ${c.ok_line}`,
      probeKey: `ROUNDTRIP\t${path}`,
      flat: 2,
    });
  }
  const good = s.manifest.fixtures.find((f) => f.outcome === "ok" && f.bytes);
  if (!good) fail(`${s.dir}: no ok fixture carries recorded bytes`);
  const path = fixturePath(s.dir, good.file);
  commands.push(["roundtrip", path, s.line]);
  rows.push({
    name: `encode:${s.label}:${good.file}`,
    expected: `ENC ${s.line} ${good.bytes.length / 2} ${good.bytes} equal ${good.ok_line}`,
    probeKey: `ROUNDTRIP\t${path}`,
    flat: 2,
  });
}

/* ── signed spans and per-key verdicts ─────────────────────────────────────────── */

const signedDir = join(qnsRoot, "fixtures-signed");
const signed = readJson(join(signedDir, "manifest.json"));
const verifyKeys = ["A", "B"].filter((k) => signed.keys[k]?.pubkey);

// The contract's two refusal names, the same mapping `cr8-extension/qns-schnorr.test.mjs` applies:
// an empty signature slot is `nosig` and everything else the curve refuses is `badsig`. A verifier
// that answered a bare "invalid" for both would agree on neither row.
function contractVerdict(verdict, sigLenField) {
  if (verdict === "OK") return "VERIFY OK";
  if (verdict === "ERR") return "VERIFY ERR decode";
  if (sigLenField === 0 && verdict === "signature_not_64_bytes") return "VERIFY ERR nosig";
  return "VERIFY ERR badsig";
}

const sigLenRead = new Map();

for (const c of signed.cases) {
  const path = fixturePath(signedDir, c.file);
  commands.push(["span", path]);
  rows.push({
    name: `span:${c.file}`,
    expected: [
      c.layout,
      c.expect_span,
      c.expect_span_hex,
      c.sig_len_field,
      c.expect_sig.length / 2,
      c.expect_sig,
      c.expect_digest,
    ].join(" "),
    probeKey: `SPAN\t${path}`,
    spanRow: true,
  });
  for (const k of verifyKeys) {
    commands.push(["verify", path, signed.keys[k].pubkey]);
    rows.push({
      name: `verify:${c.file}:${k}`,
      expected: c.expect[k],
      probeKey: `VERIFY\t${path}\t${signed.keys[k].pubkey}`,
      verdict: true,
      sigLenField: c.sig_len_field,
    });
  }
}

/* ── the frame table states no digest domain ────────────────────────────────────── */

// The frame schema has no `abi` block, so a caller that asks it for a span, or for a verdict on one,
// is refused by name instead of being handed a hash of bytes no key was ever meant to cover.
// `qns-native/src/query.rs:226-233` leaves the frame's `sig` body empty for the same reason: the record
// inside an answer is the signed artifact. These two rows grade that through the probe rather than
// through the crate's own types, on both commands that would consume a digest.
{
  const frame = sets.find((s) => s.label === "frame");
  const path = fixturePath(frame.dir, "good.bin");
  commands.push(["span", path, frame.line]);
  rows.push({
    name: "span:frame:unsigned_table",
    expected: `ERR unsigned_table ${frame.line}`,
    probeKey: `SPAN\t${path}`,
    flat: 2,
  });
  const key = verifyKeys[0];
  if (!key) fail("the signed manifest states no key, so the frame's verify refusal row has no pubkey");
  commands.push(["verify", path, signed.keys[key].pubkey, frame.line]);
  rows.push({
    name: `verify:frame:unsigned_table:${key}`,
    expected: `ERR unsigned_table ${frame.line}`,
    probeKey: `VERIFY\t${path}\t${signed.keys[key].pubkey}`,
    flat: 3,
  });
}

/* ── run the probe ─────────────────────────────────────────────────────────────── */

const dir = mkdtempSync(join(tmpdir(), "lucia-qns-parity."));
const script = join(dir, "commands.tsv");
writeFileSync(script, commands.map((c) => c.join("\t")).join("\n") + "\n");
const probeOut = execFileSync(opt.probe, [script], {
  encoding: "utf8",
  maxBuffer: 64 * 1024 * 1024,
});
rmSync(dir, { recursive: true, force: true });

const printed = new Map();
for (const line of probeOut.split("\n")) {
  if (!line.trim()) continue;
  const parts = line.split("\t");
  const key = parts.slice(0, parts[0] === "VERIFY" ? 3 : 2).join("\t");
  printed.set(key, parts);
}

function probeRow(row) {
  const parts = printed.get(row.probeKey);
  if (!parts) fail(`the probe printed no row for ${row.probeKey}`);
  return parts;
}

let bad = 0;
let checked = 0;
const report = [];

for (const s of sets) {
  const parts = printed.get(`LAYOUT\t${s.line}`);
  if (!parts) fail(`the probe printed no LAYOUT row for ${s.line}`);
  const got = parts.slice(2).map((v) => (/^\d+$/.test(v) ? Number(v) : v));
  const want = [
    s.expect.header_len,
    s.expect.max_bytes,
    s.expect.signed_max,
    s.expect.sign_tag,
    s.expect.signature_len,
    s.expect.fields,
  ];
  checked += 1;
  if (got.join(" ") !== want.join(" ")) {
    bad += 1;
    report.push(`FAIL layout:${s.line}: expected ${want.join(" ")} got ${got.join(" ")}`);
  } else {
    report.push(`ok   layout:${s.line} header_len=${want[0]} max_bytes=${want[1]} signed_max=${want[2]}`);
  }
}

for (const row of rows) {
  const parts = probeRow(row);
  let got;
  if (row.spanRow) {
    // SPAN <path> <layout> <span_len> <span_hex> <sig_len_field> <sig_len> <sig_hex> <digest>
    const f = parts.slice(2);
    sigLenRead.set(row.probeKey, Number(f[3]));
    got = f.join(" ");
  } else if (row.verdict) {
    // VERIFY <path> <pubkey> <verdict> <span_len> <digest>, or ERR <codec line>
    const f = parts.slice(3);
    const sigLen = sigLenRead.get(`SPAN\t${row.probeKey.split("\t")[1]}`) ?? row.sigLenField;
    got = contractVerdict(f[0], sigLen);
  } else if (row.flat !== undefined) {
    // ROUNDTRIP <path> ENC <table> <len> <hex> <equal|different> <line>, and the two rows that report
    // `ERR unsigned_table <table>`. The probe separates these columns with tabs; the manifest states
    // one space-separated expectation, so the row is flattened before it is compared.
    got = parts.slice(row.flat).join(" ");
  } else {
    // DECODE <path> <line>
    got = parts.slice(2).join("\t");
  }
  checked += 1;
  if (got === row.expected) {
    report.push(`ok   ${row.name}`);
  } else {
    bad += 1;
    report.push(`FAIL ${row.name}\n       expected ${row.expected}\n       got      ${got}`);
  }
}

for (const line of report) process.stdout.write(line + "\n");
if (checked === 0) fail("no rows were compared, which is not a pass");
if (bad > 0) {
  process.stdout.write(`FAIL qns parity: ${bad} of ${checked} rows differ\n`);
  process.exit(1);
}
process.stdout.write(`PASS qns parity: ${checked} rows agree\n`);
