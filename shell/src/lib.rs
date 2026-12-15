// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The Lucia browser shell: a session over the Nara draw queue, and the card layout
//! that queue paints.
//!
//! This crate carries no Tauri, webview or HTTP-stack dependency, so
//! `cargo test -p browser-shell` grades the shell's rules on any machine that can
//! build the engine. The binary that exposes it as commands lives in `src-tauri/`,
//! outside the workspace, and CI compiles that; the boundary is graded by
//! acceptance row a5 in `docs/browser-shell-plan.md`.

mod layout;
mod session;

pub use layout::{place, LayoutError, Placement, EXTENT};
pub use session::Session;
