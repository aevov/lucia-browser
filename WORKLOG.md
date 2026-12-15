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
5. Signed QNS reads are not implemented here. The owner decision of
   2026-12-14 is that the peer identity comes from `cr8-client` over loopback, so
   Lucia holds no signing key and a `.q` name resolves only where `cr8-client` is
   running. `crates/cod-client/src/gateway.rs` is loopback-only for the same
   reason.
6. The conductor row set is not vendored. `tools/parity-local.sh` reads it from a
   private checkout through `CR8OS_PATH` and therefore runs on a maintainer host,
   not in CI.
7. Blocked on the owner: publishing `qns-native` and the `specs/qns` record
   schemas. Until that decision, the QNS record layout in this repository is
   described in prose only.

## Storage discipline

The constraint for this pass was no compilation on the system partition. Every
build ran with `CARGO_TARGET_DIR=/mnt/cr8os-data/tmp/lucia-cod/target` (device read
with `df --output=source`, `/dev/sda1`), and `tools/parity-local.sh` defaults
`CARGO_TARGET_DIR` to a scratch directory when the caller leaves it unset so a run
cannot drop a `target/` tree into the checkout. CI compiles on the runner.
