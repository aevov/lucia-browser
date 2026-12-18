// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The Lucia bundle: one window, one front-end, three commands.
//!
//! No card field is named here. `draw_payload` returns the string `browser_shell::payload`
//! produced, which is the same function `shell/examples/draw_json.rs` runs and the same
//! string `tools/shell-render-test.mjs` grades, so the front-end's contract lives in one
//! crate rather than in three places that can disagree. `tools/shell-render-local.sh`
//! greps this directory for the payload's field names and fails if one appears.
//!
//! `list_tabs` follows the same split one step later: it returns the string
//! `browser_shell::tab_list` produced over the windows the binary holds, and
//! `tools/tab-list-local.sh` greps this directory for that call so the graded text is the
//! text the command returns.

use browser_shell::Session;
use nara_engine::NaraRuntime;
use quantumfs::QuantumFS;
use std::sync::Arc;
use tokio::sync::RwLock;

/// The session, the cursor the window keeps over its draw queue, and the store directory
/// the session was opened against.
struct Shell {
    session: Session,
    cursor: usize,
}

type Shared = tokio::sync::Mutex<Shell>;

#[tauri::command]
async fn run_acl(shell: tauri::State<'_, Shared>, script: String) -> Result<String, String> {
    let mut guard = shell.lock().await;
    guard.session.run_acl(&script).await
}

/// The payload for whatever this window has not read from the queue yet, as JSON.
#[tauri::command]
async fn draw_payload(shell: tauri::State<'_, Shared>) -> Result<String, String> {
    let mut guard = shell.lock().await;
    let state = &mut *guard;
    let drawn = state.session.draw_since(&mut state.cursor).await;
    browser_shell::payload(&drawn).map_err(|e| e.to_string())
}

/// Every window the binary holds, as the labels and titles the front-end reads.
///
/// The order is decided in `browser_shell::tab_list`, not here: `Manager::webview_windows`
/// returns a `HashMap`, so the order this loop reads the windows in is not a rule anything
/// states, and a strip that printed it would move a tab when an unrelated one closed.
#[tauri::command]
async fn list_tabs(app: tauri::AppHandle) -> String {
    use tauri::Manager;
    let mut tabs = Vec::new();
    for (label, window) in app.webview_windows() {
        // A title that cannot be read is reported as the label rather than dropping the entry.
        // The label is what a close command resolves against either way, and a window missing
        // from the list is the defect acceptance row a11 names.
        let title = window.window().title().unwrap_or_else(|_| label.clone());
        tabs.push(browser_shell::Tab { label, title });
    }
    browser_shell::tab_list(&tabs)
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            use tauri::Manager;
            let dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("no data directory: {e}"))?;
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            let store = QuantumFS::new(&dir).map_err(|e| format!("cannot open the store: {e}"))?;
            let session = Session::new(NaraRuntime::new(Arc::new(RwLock::new(store))));
            app.manage(Shared::new(Shell { session, cursor: 0 }));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![run_acl, draw_payload, list_tabs])
        .run(tauri::generate_context!())
        .expect("error while running the Lucia browser");
}
