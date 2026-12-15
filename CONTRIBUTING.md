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
    - Node.js (LTS) — only for the `npm run` aliases, which call `cargo`
    - Tauri CLI (`cargo install tauri-cli`), for the browser shell once `src-tauri/` lands
4.  **Create a branch** for your feature or fix:
    ```bash
    git checkout -b feature/amazing-new-capability
    ```

## 🏗️ Architecture Awareness
Lucia uses a **Hybrid Licensing Model**. Please be aware of where your code lives:
- **UI / Frontend (`src/`)**: MIT License. Logic here should be generic and UI-focused. That directory is not in the tree yet.
- **Engine / Core (`crates/`)**: GPL-3.0-only. Logic here (Nara, ACL, QuantumFS, io-uring, COD) defines the orchestration backplane.

`sh tools/check-licensing.sh` grades that boundary: a crate under `crates/` needs `license = "GPL-3.0-only"` in its manifest, the GPL text at `crates/<name>/LICENSE`, and the two `// SPDX-` header lines at the top of every file under its `src/`, `examples/` and `tests/`.

## Pull Request Process
1.  Run the checks. CI runs all of them on the runner, so a local build is optional:
    ```bash
    npm run check     # fmt, clippy -D warnings, the feature matrix, the licensing gate
    ```
    Narrower: `npm test`, `npm run test:cod`, `npm run test:qns`, `npm run test:engine`, `npm run test:licensing`.
2.  If you touched the COD coordinate, run `sh tools/parity-local.sh` against a cr8OS checkout and include its rows. `cod-client` must agree with the mesh module, and each mutant row must still move.
3.  If you touched the QNS record, frame or query layer, run `sh tools/qns-parity-local.sh` (same requirement, on the record and frame fixtures) and, when a node is running locally, `sh tools/qns-live-read.sh`. Both are maintainer-host reads: the first needs `specs/qns/` and `specs/htq/`, the second needs `127.0.0.1:47832`.
4.  Update documentation if you change behavior.
5.  Open a Pull Request against the `main` branch.
6.  A maintainer from **WPWakanda LLC** will review your code.

## 🐛 Reporting Issues
Please use the GitHub Issue Tracker to report bugs or request features. Be as specific as possible!

---
*Welcome to the Mesh.* 🌐
