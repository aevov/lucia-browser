#!/usr/bin/env node
// QNS record and frame parity: what `qns-client` concludes, against what the schema generator recorded.
//
// The fixture sets under `specs/qns/` and `specs/htq/` are produced by `tools/qschema.mjs` and
// `tools/qns-sign.mjs` in the private cr8OS checkout, and each manifest states, per fixture, the
// codec line both decoders must print, the signed span, the tagged digest, and the BIP-340 verdict
// under each fixture key. Each `cases[]` entry also carries an `ENC` line, the bytes an encoder given
// that case must write, which is what grades this crate's encoder against data this crate did not
// produce. The signed manifest additionally states each key's QIK and the name the records carry, so
// the same rows grade the querier's resolution: which key a record is trusted under, what its own
// `ttl` window means at each clock, and what a refusal prints. This script drives the Rust probe over
// those files and diffs the rows.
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

const unhex = (s) => Uint8Array.from({ length: Math.floor(s.length / 2) }, (_, i) =>
  Number.parseInt(s.slice(i * 2, i * 2 + 2), 16));
const hexed = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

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

/* ── the query path: a record inside a frame this crate writes ──────────────────── */

// The signed manifest records, per fixture, which key made its signature, and per key its public half
// and the identifier the mesh knows it by. Those are enough to state what a querier must conclude
// without asking this crate anything: bytes no pinned key made are untrusted whatever they claim, a
// record a pinned key did make is judged on the lifetime in its own header, and the name in a refusal
// is the name the record carries. The clocks come from the span hex the manifest recorded, read at
// the offsets the schema's field widths add up to, so each row sits on a boundary of that fixture
// rather than on a number written in this file.
//
// The precedence is the mesh querier's (`qns-native/src/query.rs:310-326`): the signature is read
// before the record's claims, so a forged record that also claims an expired stamp is expected to
// report `untrusted` here instead of arguing about a timestamp nobody signed.
//
// Two columns of the expected answer are the probe's framing rather than the fixture's: it wraps the
// record in a `qns/answer` frame with `hop_count` 0, so `HOP=0` and `CT=qns/answer` state that frame.
// `CLOCK_SLACK` is the mesh's stated skew allowance — `qns-native/src/query.rs:49` lets a record be
// two seconds ahead of the reader's clock and no more, which these two rows place on either side of.
const CLOCK_SLACK = 2;

const CLOCKS = [
  ["fresh", (ts, ttl) => ts + 1],
  ["last-second", (ts, ttl) => ts + ttl - 1],
  ["expired", (ts, ttl) => ts + ttl],
  ["within-slack", (ts) => ts - CLOCK_SLACK],
  ["ahead-of-slack", (ts) => ts - CLOCK_SLACK - 1],
];

// Each record schema read as a header: the byte offset and width of every fixed field, the offset the
// bodies start at, and the signature width its own `abi` block states.
function headerReads(schema, manifest) {
  const offsets = new Map();
  let at = 0;
  let firstBody = null;
  for (const f of schema.fields) {
    const w = WIDTHS[f.kind] ?? (f.kind === "fixed" ? f.len ?? schema.abi?.pq_bind_len : undefined);
    if (w === undefined) {
      if (firstBody === null) firstBody = f.id;
      continue;
    }
    offsets.set(f.id, { at, w, enum: f.enum });
    at += w;
  }
  if (at !== manifest.header_len) {
    fail(`${schema.name}: the fixed fields add up to ${at} header bytes and the manifest states ${manifest.header_len}`);
  }
  if (firstBody !== "name") {
    fail(`${schema.name}: the first body is ${firstBody}, so a name is not at the end of the header`);
  }
  const sigLen = schema.abi?.register_sig_len;
  if (sigLen === undefined) fail(`${schema.name}: the schema states no signature width`);
  return { offsets, bodyAt: at, sigLen, name: schema.name };
}

const recordReads = new Map();
for (const s of sets) {
  if (!s.schema.fields.some((f) => f.id === "name_len")) continue;
  recordReads.set(s.schema.name, headerReads(s.schema, s.manifest));
}
if (recordReads.size === 0) fail("no record schema in the fixture sets, so a query row has no header to read");

function readRecordSpan(layout, spanHex) {
  const r = recordReads.get(layout);
  if (!r) fail(`the signed manifest names layout ${layout}, which no fixture set's schema carries`);
  const span = unhex(spanHex);
  if (span.length * 2 !== spanHex.length) fail(`${layout}: the span hex has an odd length`);
  const num = (id) => {
    const o = r.offsets.get(id);
    if (!o) fail(`${layout}: the schema states no ${id} field`);
    if (o.at + o.w > span.length) {
      fail(`${layout}: ${id} at ${o.at} runs past the ${span.length}-byte span the manifest recorded`);
    }
    let v = 0n;
    for (let i = o.w - 1; i >= 0; i -= 1) v = v * 256n + BigInt(span[o.at + i]);
    return Number(v);
  };
  let cur = r.bodyAt;
  const take = (id, len) => {
    if (cur + len > span.length) {
      fail(`${layout}: ${id} of ${len} bytes at ${cur} runs past the ${span.length}-byte span`);
    }
    const b = span.slice(cur, cur + len);
    cur += len;
    return b;
  };
  const name = take("name", num("name_len"));
  const target = take("target", num("target_len"));
  const owner = take("owner", num("owner_len"));
  const kind = r.offsets.get("target_kind");
  const kindName = kind?.enum?.[span[kind.at]];
  if (typeof kindName !== "string") {
    fail(`${layout}: target_kind ${span[kind?.at]} is not one of the enum the schema lists`);
  }
  const pq = r.offsets.get("pq_bind");
  return {
    name: Buffer.from(name).toString("utf8"),
    nameHex: hexed(name),
    target: hexed(target),
    owner: hexed(owner),
    targetKind: kindName,
    pqBind: pq ? hexed(span.slice(pq.at, pq.at + pq.w)) : null,
    ttl: num("ttl"),
    timestamp: num("timestamp"),
    reads: r,
  };
}

const queriedName = signed.record_name;
if (typeof queriedName !== "string" || !queriedName) {
  fail("the signed manifest states no record_name, so a query row has no name to ask for");
}

for (const c of signed.cases) {
  // The cross-check fixture is the schema generator's own record, and the manifest flags it read-only
  // because the signer never rewrote it. Its name is not the one the manifest states for a signed
  // record, so the name the querier would ask for is not an externally recorded value here.
  if (c.readonly === true) continue;
  const path = fixturePath(signedDir, c.file);
  const rec = readRecordSpan(c.layout, c.expect_span_hex);
  for (const k of verifyKeys) {
    const pk = signed.keys[k].pubkey;
    const made = c.expect[k] === "VERIFY OK";
    for (const [label, clock] of CLOCKS) {
      const now = clock(rec.timestamp, rec.ttl);
      commands.push(["query", path, pk, String(now), queriedName]);
      rows.push(queryRow(`${c.file}:${k}:${label}`, path, pk, now, c, rec, k, made, queriedName));
    }
    // A validly signed record for one name, asked for another. The manifest states the name the record
    // carries; the asked-for string is this instrument's input, built from it so a row cannot ask for
    // the name it is graded to return.
    const asked = `${queriedName}x`;
    const now = CLOCKS[0][1](rec.timestamp, rec.ttl);
    commands.push(["query", path, pk, String(now), asked]);
    rows.push(queryRow(`${c.file}:${k}:wrong-name`, path, pk, now, c, rec, k, made, asked));
  }
}

// The expected reading of one row, in the order the querier applies the rules: the signature slot the
// header states, whether a pinned key made the bytes, then the record's own claims.
function queryRow(label, path, pk, now, c, rec, k, made, asked) {
  const probeKey = `QUERY\t${path}\t${pk}\t${now}\t${asked}`;
  const line = (expected) => ({ name: `query:${label}`, probeKey, flat: 6, expected });
  const kind = (expected) => ({ name: `query:${label}`, probeKey, at: 5, expected });
  if (c.sig_len_field === 0) return line("QUERY ERR untrusted record is unsigned");
  if (c.sig_len_field !== rec.reads.sigLen) {
    return line(`QUERY ERR untrusted signature field is ${c.sig_len_field} bytes`);
  }
  // The verifier's reason token is this crate's own wording, so an unverified record is graded on which
  // state the querier settled on rather than on how it phrased it.
  if (!made) return kind("untrusted");
  const expiresAt = rec.timestamp + rec.ttl;
  if (now >= expiresAt) return line(`QUERY ERR invalid record expired at ${expiresAt}`);
  if (now < rec.timestamp - CLOCK_SLACK) {
    return line(`QUERY ERR invalid timestamp ${rec.timestamp} is ahead of ${now}`);
  }
  if (rec.name !== asked) {
    return line(`QUERY ERR invalid record names ${rec.name}, queried ${asked}`);
  }
  const qik = signed.keys[k].qik;
  if (typeof qik !== "string") fail(`the manifest states no qik for key ${k}`);
  return line(
    [
      "QUERY OK",
      `NAME=${rec.name}`,
      `SPAN=${c.expect_span}`,
      `DIGEST=${c.expect_digest}`,
      `TTL=${rec.ttl}`,
      `TIMESTAMP=${rec.timestamp}`,
      `AGE=${now - rec.timestamp}`,
      `TARGETKIND=${rec.targetKind}`,
      `TARGET=${rec.target}`,
      `OWNER=${rec.owner}`,
      `KEY=${pk}`,
      `QIKMATCH=${rec.target === qik ? "yes" : "no"}`,
      "HOP=0",
      "CT=qns/answer",
      `LAYOUT=${c.layout}`,
      `PQBIND=${rec.pqBind ?? "none"}`,
    ].join(" "),
  );
}

// The identifier derivation, graded directly against the manifest's recorded value for every key it
// lists, including the one it marks as refusing to sign.
for (const [k, entry] of Object.entries(signed.keys)) {
  if (!entry?.pubkey || !entry?.qik) fail(`key ${k} states no pubkey/qik pair to compare`);
  commands.push(["qik", entry.pubkey]);
  rows.push({
    name: `qik:${k}`,
    expected: entry.qik,
    probeKey: `QIK\t${entry.pubkey}`,
    at: 2,
  });
}

/* ── the querier over frames this crate did not write ───────────────────────────── */

// The `answer` command reads a file's bytes as the frame that arrived, with no framing step, so these
// rows grade the querier on the generator's frames rather than on this crate's own builder. Each
// expectation is the recorded codec line or the recorded `content_type` body: a frame that does not
// decode is refused as that rule, and a frame that decodes but carries some other media type is
// refused as not a name answer. A published frame whose content type ever becomes one of the two the
// querier accepts would need its record bodies derived here as well, so the row states that as an
// abort rather than as silence.
{
  const frame = sets.find((s) => s.label === "frame");
  if (!frame) fail("no frame fixture set, so the querier has no foreign frames to read");
  const anchorKey = signed.keys[verifyKeys[0]]?.pubkey;
  if (!anchorKey) fail("no fixture key carries a pubkey, so a frame row has nothing to pin");
  for (const f of frame.manifest.fixtures) {
    const path = fixturePath(frame.dir, f.file);
    commands.push(["answer", path, anchorKey, "0", queriedName]);
    const probeKey = `ANSWER\t${path}`;
    const name = `answer:${f.file}`;
    const [outcome, , rule, field] = f.ok_line.split(" ");
    if (outcome !== "OK") {
      if (outcome !== "ERR") fail(`${f.file}: the recorded line names neither OK nor ERR`);
      rows.push({ name, probeKey, flat: 6, expected: `QUERY ERR malformed frame: ${rule}` });
      continue;
    }
    const fields = Object.fromEntries(
      f.ok_line.split(";").slice(1).map((kv) => {
        const i = kv.indexOf("=");
        return [kv.slice(0, i), kv.slice(i + 1)];
      }),
    );
    const ct = Buffer.from(fields.content_type ?? "", "hex").toString("utf8");
    if (ct === "qns/answer" || ct === "qns/refused") {
      fail(`${f.file}: a frame the querier accepts is now published, and its record bodies are not derived here`);
    }
    rows.push({
      name,
      probeKey,
      flat: 6,
      expected: `QUERY ERR malformed content_type is ${ct}, not qns/answer or qns/refused`,
    });
  }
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
// A printed row is found by the columns that identify it: `verify` and `query` echo their key, `query`
// also its clock, and the rest are identified by their command and file.
const KEY_COLUMNS = { VERIFY: 3, QUERY: 5 };
for (const line of probeOut.split("\n")) {
  if (!line.trim()) continue;
  const parts = line.split("\t");
  const key = parts.slice(0, KEY_COLUMNS[parts[0]] ?? 2).join("\t");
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
  } else if (row.at !== undefined) {
    // QUERY rows that state only which rule the querier settled on: the refusal's wording after it is
    // this crate's, and the rule it hit is the thing under test.
    got = parts[row.at];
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
