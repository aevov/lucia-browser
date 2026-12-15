// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
use nara_engine::{DrawCommand, NaraRuntime};
use std::sync::Arc;
use tokio::sync::RwLock;

/// One browsing session: the engine that runs ACL programs, the draw queue that
/// engine fills, and the cursor a reader keeps over that queue.
pub struct Session {
    runtime: NaraRuntime,
    queue: Arc<RwLock<Vec<DrawCommand>>>,
}

impl Session {
    pub fn new(runtime: NaraRuntime) -> Self {
        let queue = runtime.get_draw_queue();
        Self { runtime, queue }
    }

    /// Run one ACL 3.0 program and return the engine's own report for it.
    pub async fn run_acl(&mut self, script: &str) -> Result<String, String> {
        self.runtime.execute_acl(script).await
    }

    /// The commands the draw queue gained since the cursor's length, with the cursor
    /// advanced to the queue's length.
    ///
    /// The engine appends to this queue and never drains it (`get_draw_queue` hands
    /// out a handle by value), so the cursor is the reader's only state and the
    /// second read of one run returns nothing.
    pub async fn draw_since(&self, cursor: &mut usize) -> Vec<DrawCommand> {
        let queue = self.queue.read().await;
        let drawn = queue[*cursor..].to_vec();
        *cursor = queue.len();
        drawn
    }
}

/// The script acceptance row a1 runs: one op of each of three kinds, drawing three
/// cards. Modules other than this one read it through `crate::session::THREE_OPS` so the
/// payload rows are graded over the same commands a1 reads rather than a copy.
#[cfg(test)]
pub(crate) const THREE_OPS: &str = "◬<2> s\n⧈ s \"HADAMARD\"\n⟓ s";

/// A session over a scratch QuantumFS directory, tagged so two modules' rows cannot
/// collide, with the directory it writes to.
#[cfg(test)]
pub(crate) fn test_session(tag: &str) -> (Session, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "browser-shell-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let qfs = std::sync::Arc::new(tokio::sync::RwLock::new(
        quantumfs::QuantumFS::new(&dir).unwrap(),
    ));
    (Session::new(NaraRuntime::new(qfs)), dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nara_engine::DrawCommand::CreateCard;

    fn session() -> (Session, std::path::PathBuf) {
        test_session("session")
    }

    #[tokio::test]
    async fn three_drawn_cards_arrive_once_through_the_cursor() {
        let (mut session, dir) = session();
        let mut cursor = 0usize;

        let before = session.draw_since(&mut cursor).await;
        assert!(
            before.is_empty(),
            "a session that has run nothing has drawn nothing: {before:?}"
        );

        let report = session.run_acl(THREE_OPS).await.unwrap();
        assert!(
            report.starts_with("ACL OK: 3 ops, 3 draw commands"),
            "the engine refused the script: {report}"
        );

        let drawn = session.draw_since(&mut cursor).await;
        assert_eq!(
            drawn.len(),
            3,
            "one card per draw op, read through the cursor: {drawn:?}"
        );
        for (index, command) in drawn.iter().enumerate() {
            match command {
                CreateCard { id, .. } => assert_eq!(
                    id,
                    &format!("acl-s-{index}"),
                    "cards are named after the target and their position"
                ),
                other => panic!("expected a card, read {other:?}"),
            }
        }

        let again = session.draw_since(&mut cursor).await;
        assert!(
            again.is_empty(),
            "the cursor advanced past all three, so nothing repeats: {again:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_second_run_appends_to_the_first_rather_than_replacing_it() {
        let (mut session, dir) = session();
        let mut cursor = 0usize;
        session.run_acl(THREE_OPS).await.unwrap();
        let first = session.draw_since(&mut cursor).await;
        session.run_acl("◬<2> q").await.unwrap();
        let second = session.draw_since(&mut cursor).await;

        assert_eq!(first.len(), 3);
        assert_eq!(second.len(), 1, "the second run draws one card: {second:?}");
        match &second[0] {
            CreateCard { id, .. } => assert_eq!(id, "acl-q-0"),
            other => panic!("expected a card, read {other:?}"),
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
