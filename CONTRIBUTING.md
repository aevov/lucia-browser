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
    - Node.js (LTS) — for the `npm run` aliases and for the card-renderer gate, which imports
      `src/render/cards.js` directly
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
1.  Run the checks. CI runs all of them on the runner, so a local build is optional:
    ```bash
    npm run check     # fmt, clippy -D warnings, the feature matrix, the renderer gate, the licensing gate
    ```
    Narrower: `npm test`, `npm run test:cod`, `npm run test:qns`, `npm run test:engine`, `npm run test:shell`, `npm run test:licensing`.
2.  If you touched the COD coordinate, run `sh tools/parity-local.sh` against a cr8OS checkout and include its rows. `cod-client` must agree with the mesh module, and each mutant row must still move.
3.  If you touched the QNS record, frame or query layer, run `sh tools/qns-parity-local.sh` (same requirement, on the record and frame fixtures) and, when a node is running locally, `sh tools/qns-live-read.sh`. Both are maintainer-host reads: the first needs `specs/qns/` and `specs/htq/`, the second needs `127.0.0.1:47832`.
4.  If you touched `shell/`, run `npm run mutants:shell`. It breaks each rule the acceptance rows in `docs/browser-shell-plan.md` section 5 grade, and requires the rows named for each break to fail and no others; a mutant that leaves the suite green means the row cannot see that rule. That script's job in CI also reads `cargo tree -p browser-shell --locked`, which is row a5: a webview type reaching the shell would make every headless check depend on system libraries.
5.  If you touched `shell/src/wire.rs`, `src/render/cards.js`, `src-tauri/src/main.rs` or `src/index.html`, run `npm run test:render`. It emits the payload through `shell/examples/draw_json.rs`, grades the renderer against it on eight rows, then breaks the renderer four times and one serialised name once, and names the rows each break must move.
6.  Update documentation if you change behavior.
7.  Open a Pull Request against the `main` branch.
8.  A maintainer from **WPWakanda LLC** will review your code.

## 🐛 Reporting Issues
Please use the GitHub Issue Tracker to report bugs or request features. Be as specific as possible!

---
*Welcome to the Mesh.* 🌐
