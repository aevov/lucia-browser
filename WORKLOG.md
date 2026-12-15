# Lucia worklog

One row per session task, stamped in UTC. The rows record what was changed, the
command that verified it, and what is still absent. Capability claims that the
code does not support belong here rather than in the README.

## 2026-12-15 — engine, CI and COD integration pass

| Task | Change | Verification read |
| --- | --- | --- |
| #1 Make the repository buildable | Root `Cargo.toml` workspace over five crates with `resolver = "2"`; `crates/io-uring-layer` split out; `Cargo.lock` committed; `NaraRuntime::execute_acl` now parses with `try_parse` and persists the states the AST declares (`collect_superpositions`, `persistable_state`) instead of filtering live variables, so a measured target still stores its pre-measurement state; `ExecutionRecord.states_persisted` added; `MAX_QUBITS` drift guard between `acl-interpreter` and `quantumfs` | `cargo test --workspace --locked` from a clean checkout: 70 passed, 0 failed (acl-interpreter 14, cod-client 25, io-uring-layer 4, nara-engine 20, quantumfs 7); `cargo test -p nara-engine --locked`: 20 passed |
| #2 CI and `package.json` | `.github/workflows/ci.yml` (fmt, `clippy -D warnings`, release build, five-entry feature matrix, licensing job); `package.json` scripts `fmt`, `fmt:check`, `lint`, `test`, `test:cod`, `test:engine`, `test:licensing`, `check`; the false `"main": "index.js"` removed and `"private": true` set | `npm run fmt:check` rc 0, `npm run lint` rc 0, `npm test` rc 0 (70 tests), `npm run test:licensing` rc 0 |
| #3 `cod-client` crate | COD v4 coordinate (`fnv1a32`, `fmix32`, `hrw`, `slot_count`, `owner_order`, `resolve`), registry parse plus validation, sha256 digest pin, `gateway` feature behind a loopback-only fetch | `cargo test -p cod-client --locked`: 25 passed; `--features gateway`: 35 passed |
| #4 Cross-language parity read | `crates/cod-client/examples/coordinate-probe.rs`, `crates/cod-client/testdata/coordinate-vectors.json`, `tools/parity-js.mjs`, `tools/parity-local.sh` | `sh tools/parity-local.sh`: 153 rows agree; five mutants move 58–270 rows; identity sweep harvested 102 production row fields and printed 0 of them |
| #5 QuantumFS claim audit | Module doc now states what the layer does not do; `ErrorCorrectionLevel`, `CompressionType::Zstd`, `CompressionType::MPS`, `ChunkMetadata.{error_correction, replica_nodes, parent_hash}` and the unused `states/` directory deleted; `MAX_QUBITS = 20` with `QuantumState::try_new`; `from_bytes` rejects a width above the bound and an amplitude count that disagrees with it; tests moved to unique directories under `std::env::temp_dir()`; FFI handles gated behind `feature = "ffi"` | `cargo test -p quantumfs --locked --features io_uring,ffi`: 8 passed; `--features io_uring` row also green; no `/tmp/quantumfs_test` left behind |
| #6 Protocol and setup documentation | `PROTOCOLS.md` section 5 (COD coordinate, address contents, degraded keying, registry verification, parity read); `ARCHITECTURE.md` protocol stack plus a path table marking `src/` and `src-tauri/` absent; `README.md` setup section replaced with the commands that exist; `CONTRIBUTING.md` gate list corrected | Prose re-read against `crates/cod-client/src/lib.rs:184-231` and `:247` for the validation and degraded claims; anchor in `README.md` and `ARCHITECTURE.md` matches the `PROTOCOLS.md` heading |
| #7 This log | `WORKLOG.md` added | Rows map to the session task list; each verification read was run in this session |

## 2026-12-15 — QNS record layer (task #8)

| Task | Change | Verification read |
| --- | --- | --- |
| #8 `qns-client` crate | New GPL crate at `crates/qns-client`: `layout.rs` carries the v1 and v2 field tables as data, with `header_len`, `max_bytes` and `signed_max` summed from the table by `derive`; `codec.rs` decodes either layout and picks it from the version byte (`decode_any`); `field.rs`/`curve.rs` are secp256k1 over the p = 2^256 − 2^32 − 977 fold, with Jacobian doubling at `8C` and an addition law whose `z3` is `z1·z2·H`; `schnorr.rs` exposes BIP-340 verification only — the crate holds no signing key, the owner ruling of 2026-12-14 below; `trust.rs` grades a fetched page through the 18 states in the reference verifier's order; `proxy.rs` builds the absolute-form request the `127.0.0.1:47833` forwarder takes and reads its answer with a 32 MiB bound. Two defects found while grading this crate against `qns-native`: `codec::check_match` compared the length field's ceiling instead of its own value, which refused every `ipv4` and `cip` record, and `curve::add` returned `2·z1·z2·H` for a span written for `z1·z2·H`, which scaled every multiplied point by 1/4 in x and 1/8 in y | `cargo test -p qns-client --locked`: 38 passed, 0 failed, plus 1 doctest; `bip340_vector_0_verifies_and_the_signer_reproduces_it` reproduces BIP-340 vector 0 byte for byte; `derived_sizes_reproduce_the_schemas_numbers` asserts (17, 4240, 144) and (49, 4272, 176) and that each body ceiling restates its length field's `max`; `each_mutant_trips_the_rule_it_was_cut_for` runs 17 header/body edits over both layouts and compares the printed `ERR` line; restoring the old `z3` line turns 12 of the 38 rows red, read from `/mnt/cr8os-data/target/lucia-qns-mutant` and reverted by `sha256sum -c` |
| #2 follow-up | `package.json` gained `test:qns` and the `check` script now runs it; `crates/qns-client` added to the workspace members | `cargo fmt --all --check` rc 0; `cargo clippy --workspace --all-targets --locked -- -D warnings` rc 0; `cargo test --workspace --locked` 109 passed, 0 failed (acl-interpreter 14, cod-client 25, io-uring-layer 4, nara-engine 20, qns-client 38, quantumfs 7, 1 doctest); `sh tools/check-licensing.sh` PASS over 6 crates; `sh tools/check-licensing-mutants.sh` 7 of 7 rows fire |
| #10 QNS parity instrument | `crates/qns-client/examples/record-probe.rs` prints one tab-separated line per command (`layout`, `decode <path> [table]`, `span`, `verify <path> <pubkey-hex>`) and decides nothing itself; `tools/qns-parity.mjs` supplies the expectations from `specs/qns/fixtures*/manifest.json` and derives the signed-span ceiling from the schema field table rather than reading a recorded number; `tools/qns-mutate.mjs` holds the eight Rust-side rule breaks; `tools/qns-parity-local.sh` builds the probe, runs the control, then copies the crate to scratch and rebuilds it per mutant; `tools/qns-live-read.sh` reads the running node. `decode` takes a table argument because `decode_any` reports the first candidate's rule for bytes no layout accepts, so a v2 mutant prints a v1 rule; the table selection the argument skips is still graded by every `span` row, which goes through `decode_any` and prints the layout name. | `sh tools/qns-parity-local.sh` (TMPDIR on `/dev/sda1`): PASS, control 87 of 87 rows agree, and the eight mutants move 4, 4, 17, 4, 19, 55, 2 and 2 rows, each with the same 87-row set graded; `sh tools/qns-live-read.sh`: 9 of 10 cells pass, 28 published records inside the v1 ceilings (span 144, total 4240) with `bytes − span = 64` on every one, `proxy_not_absolute_form` on origin-form, status 200 with `x-cr8-proxy: forwarded` and `x-cr8-site` on a published name. The failing cell is `cache-control: no-store` on `/qns/records`: the node binary here is `/home/baba/.local/bin/cr8-client` dated 2026-12-03 and that header entered `cr8-client-rs/src/qns_records.rs` in `fbc6f4f8` on 2026-12-04, so the deployment predates the contract. |
| #11 QNS documentation | `PROTOCOLS.md` gained §6 (record layout as table data, the BIP-340 rule names, §6.1 the no-signing-key ruling with both consequences, §6.2 the two instruments and their reads); `README.md` maintainer-only check section names both scripts; `CONTRIBUTING.md` step 3 asks for them on a QNS change and lists `test:qns`; this worklog's item 7 now states what is left on the QNS path | `grep -c` finds §6 and both subsections in `PROTOCOLS.md`; every new table row carries 4 pipes (3 cells); `sh tools/check-licensing.sh` PASS after the prose change; the commands in §6.2 are the ones this run executed, with the row counts quoted from its own output |
| #12 frame table and encoder (first increment of task #12) | `crates/qns-client/src/layout.rs` gained `FRAME_V2`, the table for `specs/htq/frame.v2.json` — 11 header fields and 4 bodies, `content_type` under printable ASCII, `id` under lowercase hex, `sign_tag` empty and `signature_len` 0 because the schema states no digest domain — plus `Charset::Mime`, `Charset::HexLower`, `COMPRESSIONS`, `LAYOUTS`, `Layout::by_name` and `Layout::is_signed`; `codec::encode` and `codec::encode_vec` write either shape, deriving every length field from the body it measures and refusing a body over its ceiling rather than truncating it; `examples/record-probe.rs` gained `roundtrip <path> <table>` and an optional table on `span` and `verify`, and zeroes each length field before the write so the row grades the derivation; `tools/qns-parity.mjs` reads `specs/htq/fixtures` as a third set and compares 17 encoder rows and 2 `unsigned_table` rows beside the existing decode and verdict rows; `tools/qns-mutate.mjs` gained `encode-no-derived-lengths`, and `charset-not-applied` was re-pointed at the rewritten `check_charset`; `src/tests.rs` gained six tests over the derived sizes, the four manifest cases, 14 single-edit rule refusals and the encoder's own refusals. One defect fixed on the way: `encode` called `check_match` with 3 of its 4 arguments, so every length-vs-discriminator agreement was compared against the field's ceiling instead of its value | `sh tools/qns-parity-local.sh` with `TMPDIR` and `CARGO_TARGET_DIR` on `/dev/sda1`: PASS — control 126 of 126 rows agree, and the nine mutants move 3, 4, 4, 4, 4, 17, 17, 25 and 61 rows each against the same graded total; of those, `encode-no-derived-lengths` moves 5 rows named `encode:frame:*` and `charset-not-applied` moves 2 (`decode:frame:mutant-id-bad-charset.bin`, `decode:frame:mutant-content_type-bad-charset.bin`), so the frame set is graded rather than merely present; `cargo test -p qns-client --locked`: 44 passed, 0 failed, plus 1 doctest; `cargo fmt --all --check` rc 0, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` rc 0, `cargo test --workspace --locked --offline` rc 0 (acl-interpreter 14, cod-client 25, io-uring-layer 4, nara-engine 20, qns-client 44, quantumfs 7, 1 doctest), `sh tools/check-licensing.sh` PASS over 6 crates, `sh tools/check-licensing-mutants.sh` 7 of 7 rows fire |
| #12 query path and a signed resolution (second increment of task #12) | `crates/qns-client/src/query.rs` is new. `qik` and `qik_hex` derive the mesh's key identifier as the plain SHA-256 of the 32-byte x-only public key; `build_frame`, `build_query` and `build_answer` write an `httq_frame_v2` from a `Frame` through `codec::encode`; `decode_frame` reads one back; `frame_branch` and `tag_agrees_with_frame` compare a node's `x-cr8-qns` header with the branch its body takes; `interpret` and `resolve_at` return a `Resolution` of `answer`, `refused`, `invalid`, `untrusted`, `malformed` or `transport`. `trust::verify_record_bytes` now reads the signature before the name and before the clock, matching the order at `qns-native/src/query.rs:310-326`, and a refusal of a claim the record itself made carries the span and digest it was graded on (new `RecordVerdict::claim`), so a forgery is reported `untrusted` rather than argued with as `expired`. `examples/record-probe.rs` gained `qik <pubkey-hex>`, `queryframe <name> <now>`, `query <path> <pubkey-hex> <now> <name>` and `answer <path> <pubkey-hex> <now> <name>`; the last one is the querier over bytes this crate did not write, and every row echoes the name it asked for so two rows over one file cannot collide. `tools/qns-parity.mjs` reads each record's `ttl`, `timestamp`, `name`, `target`, `owner` and `pq_bind` from the manifest's recorded span at the widths `record.v1.json` and `record.v2.json` state, and emits 120 clock rows (five clocks for each of 12 writable records under each of 2 keys), 24 rows that ask for a different name, 3 `qik` rows against the manifest's recorded identifiers and 15 `answer` rows over the frame fixtures. `tools/qns-mutate.mjs` gained `expiry-window-open`, `clock-slack-zero`, `queried-name-ignored`, `target-kind-always-required` and `qik-is-a-tagged-hash`. `src/tests.rs` gained twelve tests over the frame, the precedence, the lifetime boundary second, an independently computed QIK literal, the rotation to a second pinned key and the header disagreement. `tools/qns-parity-local.sh` takes the differing row from `sed` instead of `grep`, because `grep` printed "binary file matches" for the frame fixture whose `content_type` body is not valid UTF-8 and left that mutant's row unnamed, and one probe defect fixed on the way: the wrong-key error line printed a `QUERY` tag on an `ANSWER` row, so the row's tag now comes from the command that asked for it. | `sh tools/qns-parity-local.sh` with `TMPDIR` and `CARGO_TARGET_DIR` on `/dev/sda1`: PASS — control 288 of 288 rows agree, and the fourteen mutants move 28, 28, 41, 28, 49, 181, 4, 6, 161, 4, 4, 4, 24 and 3 rows each against the same graded total, every one naming its first differing row. The four breaks in the record-claim order name `query:station-a.bin:A:expired`, `query:station-a.bin:A:within-slack`, `query:station-a.bin:A:wrong-name` and `query:station-a.bin:A:fresh`, and the QIK break names `qik:A`, so the query path is graded rather than merely present. `cargo test -p qns-client --locked --offline`: 56 passed, 0 failed, plus 1 doctest. `sh tools/qns-live-read.sh`: 11 of 12 cells pass — this crate's QIK of the advertised `key.pubkey` equals the `key.qik` the same advertisement publishes, and `POST /qns/query` answers 401 from the `cr8-peer-v1` gate, which the cell reports as the transport finding §6.1's third consequence states rather than as a refusal of this crate's frame; the failing cell is still the 2026-12-03 node binary missing `cache-control: no-store`. Nothing was written into the private checkout and no site name was printed. |

## Licensing and gate work in the same pass

| Change | Verification read |
| --- | --- |
| `crates/*/LICENSE` added to all five crates with the canonical GPL-3 text; the README link to `crates/nara-engine/LICENSE` resolves | `sha256sum` of each: `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986` |
| `// SPDX-License-Identifier: GPL-3.0-only` and `// SPDX-FileCopyrightText: 2026 WPWakanda LLC` at the top of all seven Rust sources plus the new example | `tools/check-licensing.sh` walks `src`, `examples` and `tests` per crate |
| `description`, `license`, `repository` added to `acl-interpreter`, `nara-engine`, `quantumfs` manifests | `sh tools/check-licensing.sh`: 5 crate rows plus the outside-`crates` row, PASS |
| `tools/check-licensing.sh` and `tools/check-licensing-mutants.sh` | `sh tools/check-licensing-mutants.sh`: 7 of 7 rows fire (license line removed, license text modified, license file deleted, header stripped in `src`, header stripped in `examples`, GPL declared outside `crates`, plus the unmutated control) |

## I/O path evidence

`crates/io-uring-layer` prints its own verdict. When the kernel grants a ring, the
test writes `ring-path row: a ring was acquired, the submission path ran`; when the
kernel or a seccomp policy refuses `io_uring_setup`, it writes
`SKIP ring-path row: ...` and the run stays green.

| Read | Result |
| --- | --- |
| `cargo test -p io-uring-layer --locked --features io_uring -- --nocapture` on this host | 5 passed, and the ring line printed, so the submission path rather than the `spawn_blocking` fallback was exercised here |
| CI matrix entry `io-uring` | same command, with `--nocapture` so the line reaches `test-output.log`; the `io_uring path` summary step greps it, so a green-but-skipped runner is distinguishable from a ring read |

## What is not implemented

Recorded here so the README and ARCHITECTURE can stay shorter than the truth.

1. QuantumFS stores and reads chunks. It does not replicate, erasure-code, or
   correct errors, and it distributes nothing across the mesh. A chunk exists at
   the path it was written to. Compression is LZ4 only; the Zstd and MPS variants
   were removed rather than left aliasing to LZ4.
2. The ACL builtins `anyon_compress` and `ARS_4_0_sync` return fixed strings
   (`compressed_state`, `sync_lock_active`) at `crates/acl-interpreter/src/lib.rs:879-880`.
   They exist so programs using those names parse and evaluate. The anyonic
   locking mechanism is not implemented in this repository.
   `crates/acl-interpreter/src/lib.rs:1096-1106` pins that they are placeholders.
3. `Value::NeuralOutput` carries a fixed activation vector `[0.8, 0.6, 0.9, 0.7]`
   (`crates/acl-interpreter/src/lib.rs:836-839`). No inference runs in this crate.
4. The browser shell is absent: no `src/`, no `src-tauri/`, so no window, tab or
   canvas consumes `NaraRuntime::get_draw_queue`, and `cargo tauri build` has
   nothing to build.
5. Lucia verifies QNS signatures and never makes one. `qns-client` exposes
   `schnorr::verify_schnorr` and `schnorr::verify_record_span`; the BIP-340 signer
   its tests use is a test helper at `crates/qns-client/src/tests.rs:243`, not a
   library export. The owner decision of 2026-12-14 is that the peer identity comes
   from `cr8-client` over loopback, so Lucia holds no signing key and a `.q` name
   resolves only where `cr8-client` is running. `crates/cod-client/src/gateway.rs`
   is loopback-only for the same reason.
6. The conductor row set is not vendored. `tools/parity-local.sh` reads it from a
   private checkout through `CR8OS_PATH` and therefore runs on a maintainer host,
   not in CI.
7. Blocked on the owner: publishing `qns-native` and the schemas under `specs/qns`
   and `specs/htq`. The three layouts exist as a table in
   `crates/qns-client/src/layout.rs`, and `tools/qns-parity-local.sh` compares
   those tables against the schema-generated fixture expectations, but it reads
   both directories from the private checkout, so the comparison runs on a
   maintainer host and nothing in CI grades a table against a published schema.
   The query path exists now: `crates/qns-client/src/query.rs` builds the frame,
   reads an answer's frame, derives the `qik` a node identifies a key by, and
   grades the record inside against a pinned key (`PROTOCOLS.md` §6). What is
   absent on this path is a peer identity. The node's `POST /qns/query` sits behind
   the `cr8-peer-v1` signature gate and answers 401 to an unsigned frame, and Lucia
   holds no key by the owner's ruling, so a signed resolution over the mesh's own
   query protocol needs a peer key the operator supplies. Until then the browser's
   route to a name is the forwarder on `127.0.0.1:47833`, which
   `tools/qns-live-read.sh` reads on this host.

## Storage discipline

The constraint for this pass was no compilation on the system partition. Every
build ran with `CARGO_TARGET_DIR=/mnt/cr8os-data/tmp/lucia-cod/target` (device read
with `df --output=source`, `/dev/sda1`), and `tools/parity-local.sh` defaults
`CARGO_TARGET_DIR` to a scratch directory when the caller leaves it unset so a run
cannot drop a `target/` tree into the checkout. CI compiles on the runner.
