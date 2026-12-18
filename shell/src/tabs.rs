// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The tab list as one value: every window the binary holds, each as a label and a title.
//!
//! `Manager::webview_windows` (`tauri-2.13.1/src/lib.rs:617`) returns a `HashMap`, so the order the
//! binary reads its windows in is a rule nothing states. A strip that printed that order would move
//! a tab when an unrelated one closed, and two runs of the same set would print two orders, so the
//! entries are sorted by label here and the front-end reads one order for one set.
//!
//! The label travels beside the title rather than instead of it because the two are read by
//! different callers: the operator reads a title, and a close or focus command resolves against a
//! label. A strip that printed titles only would offer the operator a name the binary cannot
//! resolve, which is the failure acceptance row a11 in `docs/navigation-plan.md` names.

use serde::Serialize;

/// One window the binary holds. Tauri requires a label to be unique across the windows it holds,
/// so two entries never carry one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Tab {
    /// The name the binary resolves a command against.
    pub label: String,
    /// The window's title, which is what the operator reads.
    pub title: String,
}

/// The tab list as JSON text, ready to hand to the front-end.
///
/// One top-level key holds one array, in ascending label order. The shape is the card payload's: a
/// name at the top, an array beside it, and no second name for a front-end to read a value from
/// that this crate never wrote. The text cannot fail to build — every field is a string — so the
/// function returns it rather than a result.
pub fn tab_list(tabs: &[Tab]) -> String {
    let mut ordered = tabs.to_vec();
    ordered.sort_by(|left, right| left.label.cmp(&right.label));
    let list = serde_json::json!({ "tabs": ordered });
    serde_json::to_string(&list).expect("a tab entry holds strings, which always serialise")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn tab(label: &str, title: &str) -> Tab {
        Tab {
            label: label.to_string(),
            title: title.to_string(),
        }
    }

    fn entries_of(text: &str) -> Vec<Value> {
        let read: Value = serde_json::from_str(text).expect("the emitted text is JSON");
        let array = read["tabs"]
            .as_array()
            .expect("the one top-level key holds an array");
        array.clone()
    }

    fn labels_of(entries: &[Value]) -> Vec<String> {
        entries
            .iter()
            .map(|e| {
                e["label"]
                    .as_str()
                    .expect("a label is a string")
                    .to_string()
            })
            .collect()
    }

    /// Row a11's first half. The input is in an order no map would produce, so a list that printed
    /// the input order reads three entries in the wrong order and a list that dropped one reads two.
    #[test]
    fn one_entry_per_window_in_label_order_whatever_order_they_were_listed() {
        let listed = vec![
            tab("zulu", "Zulu station"),
            tab("main", "Lucia"),
            tab("alpha", "Alpha station"),
        ];
        let entries = entries_of(&tab_list(&listed));
        assert_eq!(
            labels_of(&entries),
            vec!["alpha".to_string(), "main".to_string(), "zulu".to_string()],
            "one entry per window, ordered by label: {entries:?}"
        );
        for (entry, want) in entries
            .iter()
            .zip(["Alpha station", "Lucia", "Zulu station"])
        {
            assert_eq!(
                entry["title"], want,
                "the title travelled with its own label"
            );
        }
    }

    /// The names the strip reads and no others. A third name is a value the front-end would have to
    /// read and this crate never wrote.
    #[test]
    fn an_entry_carries_a_label_and_a_title_and_no_other_name() {
        let entries = entries_of(&tab_list(&[tab("main", "Lucia")]));
        assert_eq!(entries.len(), 1);
        let mut keys: Vec<&str> = entries[0]
            .as_object()
            .expect("an entry is an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["label", "title"], "the wire form is these two names");
    }

    /// A binary with no windows is an empty list. A missing key would leave the front-end choosing
    /// between a read of `undefined` and a read of nothing at all.
    #[test]
    fn no_windows_is_one_empty_array_rather_than_a_missing_key() {
        let read: Value = serde_json::from_str(&tab_list(&[])).expect("the emitted text is JSON");
        let mut keys: Vec<&str> = read
            .as_object()
            .expect("the list is an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["tabs"],
            "the key is present with no windows behind it"
        );
        assert_eq!(
            read["tabs"]
                .as_array()
                .expect("the value is an array")
                .len(),
            0
        );
    }
}
