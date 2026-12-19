# Contributing to Lucia Browser

Thank you for your interest in contributing to **Lucia**, the open-source community edition of the Nara Web 4.0 browser!

## 🤝 Code of Conduct
We are committed to providing a friendly, safe, and welcoming environment for all. Please be respectful and considerate in all interactions.

## 🛠️ Getting Started

1.  **Fork the repository** on GitHub.
2.  **Clone your fork** locally:
    ```bash
    git clone https://github.com/YOUR_USERNAME/lucia-browser.git
    cd lucia-browser
    ```
3.  **Install dependencies**:
    - Rust (stable)
    - Node.js (LTS) — for the `npm run` aliases, for the card-renderer gate, which imports
      `src/render/cards.js` directly, and for the bundle-config gate, which reads
      `src-tauri/tauri.conf.json`. Nothing is installed: there is no `node_modules` directory.
    - Tauri CLI and the webkit headers: not needed. `src-tauri/` is excluded from the root
      cargo workspace, so nothing you run at the repository root compiles it; the `bundle` job
      of `.github/workflows/ci.yml` builds the bundle on a runner that installs
      `libwebkit2gtk-4.1-dev`.
4.  **Create a branch** for your feature or fix:
    ```bash
    git checkout -b feature/amazing-new-capability
    ```

## 🏗️ Architecture Awareness
Lucia uses a **Hybrid Licensing Model**. Please be aware of where your code lives:
- **Shell library (`shell/`)**: MIT License. The session over the Nara draw queue, the card layout it paints, the `.q` forwarder path and the COD conductor path. It carries no Tauri, webview or HTTP-stack dependency, so `cargo test -p browser-shell` grades its rules without a window. It depends on `qns-client` and `cod-client`, which are GPL-3.0-only, so a binary linking this directory is distributed under GPL-3.0 and the MIT text covers this directory's own source rather than that combination.
- **UI / Frontend (`src/`)**: MIT License. Logic here should be generic and UI-focused. `src/render/cards.js` is the only reader of the draw payload, and `src-tauri/src/main.rs` names none of its fields: `tools/shell-render-local.sh` counts those names in the binary and requires zero. `src-tauri/Cargo.toml` and `src-tauri/LICENSE` declare MIT for that directory's own source, and because the binary links `browser-shell`, which links two GPL-3.0-only crates, the bundle CI builds is distributed under GPL-3.0.
- **Engine / Core (`crates/`)**: GPL-3.0-only. Logic here (Nara, ACL, QuantumFS, io-uring, COD, QNS) defines the orchestration backplane.

`sh tools/check-licensing.sh` grades that boundary: a crate under `crates/` needs `license = "GPL-3.0-only"` in its manifest, the GPL text at `crates/<name>/LICENSE`, and the two `// SPDX-` header lines at the top of every file under its `src/`, `examples/` and `tests/`; and no manifest outside `crates/` may declare GPL. `shell/Cargo.toml` declares MIT and ships that text at `shell/LICENSE`.

## Pull Request Process
1.  Run the checks. Seven CI jobs grade what `README.md` names, and no job runs this list: `npm run check`
    is the local aggregate, and the maintainer-host reads named below run on a machine holding the
    private checkout. A local compile is optional:
    ```bash
    npm run check     # fmt, clippy -D warnings, the version and bundle-config gates, the engine
                      # tests, the shell mutants, the renderer and licensing gates, the four
                      # maintainer-host front-end reads and the document claims
    ```
    Narrower: `npm test`, `npm run test:cod`, `npm run test:qns`, `npm run test:engine`, `npm run test:shell`, `npm run test:render`, `npm run test:tabs`, `npm run test:webview`, `npm run test:nav`, `npm run test:codfront`, `npm run test:bundle`, `npm run test:version`, `npm run test:licensing`, `npm run test:docs`.
2.  If you touched the COD coordinate, run `sh tools/parity-local.sh` against a cr8OS checkout and include its rows. `cod-client` must agree with the mesh module, and each mutant row must still move. When a registry document is in hand, `cargo run -p cod-client --example registry-probe --locked -- <document> [pin]` reads it through the crate's own rules and prints one line per rule: `bytes`, `pin`, `parse`, then `conductors` and `ring` when the document parses or the name of the rule that refused it when it does not. It prints no conductor name, domain, address or digest. `docs/cod-integration-plan.md` section 7 records what that read found on the document the operator's tooling derives, and it is a maintainer-host read like the two in step 3: it needs the document, not a checkout. When a gateway is running locally that serves `/cod/registry.json`, `npm run cod:live` reads it end to end: the route and its byte count, the parse through the same probe, the count the fetch wrote against the count the probe read, and the digest pin carried in `COD_PIN` as 64 hex, each with a control cell that separates a passing reading from an ungraded one. A further cell calls `cod_client::gateway::fetch_registry` itself through `crates/cod-client/examples/gateway-probe.rs`, so the loopback rule, the status rule and the framing rule are read against the live service by the crate that owns them rather than by a shell pattern's copy of them, and a third control hands that reader a non-loopback URL and requires `not-loopback` with the pin `not-graded`. It is a maintainer-host read in no CI job and prints no hostname, conductor name, domain, address or digest.
3.  If you touched the QNS record, frame or query layer, run `sh tools/qns-parity-local.sh` (same requirement, on the record and frame fixtures) and, when a node is running locally, `sh tools/qns-live-read.sh`. Both are maintainer-host reads: the first needs `specs/qns/` and `specs/htq/`, the second needs `127.0.0.1:47832`.
4.  If you touched `shell/`, run `npm run mutants:shell`. It breaks each rule the acceptance rows in `docs/browser-shell-plan.md` section 5 grade, and requires the rows named for each break to fail and no others; a mutant that leaves the suite green means the row cannot see that rule. That script's job in CI also reads `cargo tree -p browser-shell --locked`, which is row a5: a webview type reaching the shell would make every headless check depend on system libraries.
5.  If you touched `shell/src/wire.rs`, `src/render/cards.js`, `src-tauri/src/main.rs` or `src/index.html`, run `npm run test:render`. It emits the payload through `shell/examples/draw_json.rs`, grades the renderer against it on eight rows, then breaks the renderer four times and one serialised name once, and names the rows each break must move.
    The conductor row has its own gate. If you touched `src/render/cod.js`, the conductor section of `src/index.html`, the `resolveConductor` handler in `src/main.js`, `resolve_conductor` in `src-tauri/src/main.rs` or the `CIP_GRAMMAR` constant in `tools/cod-front-test.mjs`, run `npm run test:codfront`. It builds `shell/examples/cod_json.rs` once in a scratch copy under `TMPDIR`, grades `tools/cod-front-test.mjs`'s eleven rows over the JSON that example emits, breaks the conductor renderer in four named places and the grammar constant in one, and requires the rows named for each to fail and no others, then reads rows a15, a17, a18 and a19 of `docs/cod-integration-plan.md` in `tools/cod-rows-local.sh` — 42 reads, each with a control that plants the edit the row refuses. The first half runs in no CI job. The second does run there, indirectly: the `documents` job runs `tools/check-doc-claims.sh`, which runs `tools/cod-rows-local.sh` over a copy of the tree and grades the read count that script prints.
6.  If you touched `src-tauri/tauri.conf.json`, a file under `src-tauri/capabilities/`, a front-end stylesheet or `src/`'s HTML, `src-tauri/Cargo.toml` or the `bundle` job of `.github/workflows/ci.yml`, run `npm run test:bundle`. It grades thirteen rows the bundler, the page and the shipped binary depend on, and the runner is the only other place that reads them: that the config parses, the bundle target, the category against Tauri's documented list, the deb's webkit dependency, the icon list, `build.frontendDist`, the content security policy, the CSP of the document surface `shell/src/surface.rs` serves, whether the page or any renderer writes an inline style that policy would drop, whether the bundle manifest's own `[profile.release]` strips the symbol table, whether the bundle manifest names `wry` beside `tauri`, whether the bundle job passes `--remap-path-prefix`, and whether each capability names a window that exists. Its self-test then applies sixteen breaks to copies under a scratch directory and requires the row named for each to report it. Run 49632280172 is why this step exists: it compiled the binary and then stopped at a category value nothing in the tree had read.
7.  If you changed a version declaration, run `npm run test:version`. Ten places carry the release number and it must be one number; `src-tauri/tauri.conf.json` must carry none. `docs/release-checklist.md` step 3 is the procedure, including the `lucia-browser` entry in `src-tauri/Cargo.lock`, which `cargo build --locked` in the bundle job refuses to disagree with.
8.  If you added a path, a host name or a registry file name to any tracked file, run
    `npm run test:names`. It needs the register at `../Luci/tools/redaction-names.txt`, which is a
    file of the private checkout, so it runs on a machine holding both repositories and
    `npm run check` does not include it. `docs/release-checklist.md` step 2 states the reason. Four
    rows: the register is reachable, no shipped source carries an absolute user-home path, no entry
    of the register appears in a tracked path, and this repository holds no copy of the register.
    Its self-test then applies four breaks to a scratch repository and requires each to report the
    row named for it and no other.
9.  If you changed a figure in `README.md` or `ARCHITECTURE.md` — a command count, a path, a CI job
    count, a feature-matrix entry count or a row count — run `npm run test:docs`. It reads each figure
    off the file that carries it and compares it against the number the document prints: the manifest's
    script keys, the paths under `src/` and `shell/`, the `#[tauri::command]` registrations in
    `src-tauri/src/main.rs`, the job keys and the matrix entries in `.github/workflows/ci.yml`, the
    sentence naming the machine-only gates, and the two row counts. Nine controls follow the rows. Each
    copies the tree, plants the edit the row refuses, requires the plant to be visible in the copy and
    requires the named row to fail and no other. No compile. The instrument reads those two documents
    and nothing else, so a figure in `CONTRIBUTING.md` or in `docs/` has no gate behind it.
10.  Update documentation if you change behavior.
11.  Open a Pull Request against the `main` branch.
12.  A maintainer from **WPWakanda LLC** will review your code.

## 🐛 Reporting Issues
Please use the GitHub Issue Tracker to report bugs or request features. Be as specific as possible!

Report a vulnerability privately instead: [SECURITY.md](SECURITY.md) states the channel, the
response window and the parts of the design that are recorded absences rather than defects. Do
not open an issue for one.

---
*Welcome to the Mesh.* 🌐
