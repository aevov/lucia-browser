#!/usr/bin/env node
// One rule regression, applied to a scratch copy of the qns-client crate.
//
// tools/qns-parity-local.sh uses this to answer one question about the parity instrument: does it
// fail when the crate is wrong? Each named mutant restores a mistake the port has actually made or
// could make — an affine-scaled point sum, a doubling that subtracts 4C instead of 8C, the BIP-340
// challenge built in the wrong byte order, a record digest without its tag, a header field at half
// width, the wrong version discriminator, a trailing-bytes rule that never fires, a charset rule
// that is skipped. Each is a list of text edits applied to files inside the copy.
//
// A pattern that does not match is an error (exit 3), not a silent no-op: an unapplied mutant that
// reads as "the instrument caught it" would be a false pass, and one that reads as "it did not"
// would be a false failure. `--list` prints the names so the caller loops over this file's own set
// instead of keeping a second copy of it in shell.
//
// Usage: node tools/qns-mutate.mjs --crate <copy-of-crates/qns-client> --mutant <name>
//        node tools/qns-mutate.mjs --list

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const MUTANTS = {
  "add-z3-scaled": [
    [
      "src/curve.rs",
      /let z3 = self\.z\.mul\(&other\.z\)\.mul\(&h\);/,
      "let z3 = self.z.add(&other.z).sqr().sub(&z1z1).sub(&z2z2).mul(&h);",
    ],
  ],
  "double-4c": [
    [
      "src/curve.rs",
      /\.sub\(&c\.double\(\)\.double\(\)\.double\(\)\);/,
      ".sub(&c.double().double());",
    ],
  ],
  "digest-untagged": [
    [
      "src/schnorr.rs",
      /tagged_hash\(sign_tag, span\)/,
      "tagged_hash(SCHNORR_TAG, span)",
    ],
  ],
  "challenge-bytes-order": [
    [
      "src/schnorr.rs",
      /buf\[32\.\.64\]\.copy_from_slice\(pubkey\);/,
      "buf[32..64].copy_from_slice(message);",
    ],
    [
      "src/schnorr.rs",
      /buf\[64\.\.\]\.copy_from_slice\(message\);/,
      "buf[64..].copy_from_slice(pubkey);",
    ],
  ],
  "pqbind-half-width": [
    [
      "src/layout.rs",
      /f\[10\] = header\("pq_bind", Fixed, 17, 32, NO_REF\);/,
      'f[10] = header("pq_bind", Fixed, 17, 16, NO_REF);',
    ],
  ],
  "v1-version-discriminator": [
    ["src/layout.rs", /f\[0\]\.must_equal = Some\(1\);/, "f[0].must_equal = Some(2);"],
  ],
  "trailing-bytes-allowed": [
    ["src/codec.rs", /if pos != buf\.len\(\) \{/, "if pos > buf.len() {"],
  ],
  "charset-not-applied": [
    [
      "src/codec.rs",
      /let accepts = \|c: u8\| match charset \{/,
      "let accepts = |c: u8| match Charset::None {",
    ],
  ],
  "encode-no-derived-lengths": [
    [
      "src/codec.rs",
      /        if f\.measures >= 0 \{\n            val\[i\] = in_\.p\[f\.measures as usize\]\.len\(\) as u64;/,
      "        if f.measures >= 0 && false {\n            val[i] = in_.p[f.measures as usize].len() as u64;",
    ],
  ],
};

function fail(message, code) {
  process.stderr.write(`qns-mutate: ${message}\n`);
  process.exit(code);
}

if (process.argv.includes("--list")) {
  process.stdout.write(Object.keys(MUTANTS).join(" ") + "\n");
  process.exit(0);
}

const argv = process.argv.slice(2);
const opt = {};
for (let i = 0; i < argv.length; i += 2) {
  if (!argv[i]?.startsWith("--") || argv[i + 1] === undefined) fail(`bad argument pair at ${argv[i]}`, 2);
  opt[argv[i].slice(2)] = argv[i + 1];
}
if (!opt.crate || !opt.mutant) fail("usage: --crate <dir> --mutant <name> | --list", 2);
const edits = MUTANTS[opt.mutant];
if (!edits) fail(`no mutant named ${opt.mutant}; the set is ${Object.keys(MUTANTS).join(" ")}`, 2);

for (const [rel, pattern, replacement] of edits) {
  const path = join(opt.crate, rel);
  let text;
  try {
    text = readFileSync(path, "utf8");
  } catch (e) {
    fail(`${opt.mutant}: cannot read ${rel}: ${e.message}`, 3);
  }
  const hits = text.split(pattern).length - 1;
  if (hits !== 1) {
    fail(`${opt.mutant}: ${rel} matched ${hits} time(s) for ${pattern}, expected exactly 1`, 3);
  }
  writeFileSync(path, text.replace(pattern, replacement));
}
process.stdout.write(`applied ${opt.mutant} (${edits.length} edit(s))\n`);
