// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The Lucia browser shell: a session over the Nara draw queue, the card layout that
//! queue paints, and the forwarder path a `.q` address takes to reach a body.
//!
//! This crate carries no Tauri, webview or HTTP-stack dependency, so
//! `cargo test -p browser-shell` grades the shell's rules on any machine that can
//! build the engine. The binary that exposes it as commands lives in `src-tauri/`,
//! outside the workspace, and CI compiles that; the boundary is graded by
//! acceptance row a5 in `docs/browser-shell-plan.md`.
//!
//! One dependency reaches outside this directory: `qns-client`, which is GPL-3.0-only
//! and supplies the forwarder rules the `resolve` module reads. A binary that links
//! both is therefore distributed under GPL-3.0, and the MIT text at `shell/LICENSE`
//! covers this directory's own source rather than that combination.

mod layout;
mod resolve;
mod session;

pub use layout::{place, LayoutError, Placement, EXTENT};
pub use resolve::{Outcome, Resolver};
pub use session::Session;
