// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The payload the front-end paints: one [`Placement`] per draw command, in queue order,
//! beside the canvas extent those coordinates are measured against.
//!
//! This module is the only place the wire form of a card is decided. The Tauri command in
//! `src-tauri/src/main.rs` returns the string [`payload`] produces, and the renderer's
//! test rows in `tools/shell-render-test.mjs` read a payload written by this same
//! function. There is no second encoder for the two to fall out of agreement with, and no
//! card field is named anywhere in the binary.

use crate::layout::{place, LayoutError, Placement, EXTENT};
use nara_engine::DrawCommand;
use serde::{Deserialize, Serialize};

/// A batch of placements as the front-end receives it.
///
/// `extent` travels with the cards because the projection from world coordinates to a
/// painted position needs it: `layout::EXTENT` is the bound a coordinate must fall
/// inside, and a stylesheet that repeated that number would be a second place to keep it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawPayload {
    pub extent: f32,
    pub cards: Vec<Placement>,
}

/// The placements one batch of draw commands yields, in the order the queue holds them.
///
/// A command the canvas refuses aborts the batch instead of being left out: a front-end
/// that received four of five cards would paint a layout the engine never drew, and the
/// run would then report what it painted rather than what the queue carried.
pub fn placements(commands: &[DrawCommand]) -> Result<Vec<Placement>, LayoutError> {
    commands.iter().map(place).collect()
}

/// The payload as JSON text, ready to hand to the front-end.
pub fn payload(commands: &[DrawCommand]) -> Result<String, LayoutError> {
    let cards = placements(commands)?;
    let payload = DrawPayload {
        extent: EXTENT,
        cards,
    };
    // The only way `serde_json` fails over this type is a non-finite float, and every
    // coordinate, colour channel and resonance in a `Placement` passed the range checks
    // in `layout::place`, which refuse a NaN because `RangeInclusive::contains` is false
    // for one.
    Ok(serde_json::to_string(&payload).expect("a placed card holds finite numbers"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::FIVE_OPS;
    use crate::session::{test_session, THREE_OPS};
    use nara_engine::DrawCommand;
    use serde_json::Value;

    /// Run one program through a session and return the commands its cursor read.
    async fn drawn(script: &str) -> (Vec<DrawCommand>, std::path::PathBuf) {
        let (mut session, dir) = test_session("wire");
        session.run_acl(script).await.unwrap();
        let mut cursor = 0usize;
        let commands = session.draw_since(&mut cursor).await;
        (commands, dir)
    }

    fn cards_of(text: &str) -> Vec<Value> {
        let read: Value = serde_json::from_str(text).unwrap();
        read["cards"].as_array().expect("cards is an array").clone()
    }

    fn card(id: &str, x: f32, color: [f32; 3]) -> DrawCommand {
        DrawCommand::CreateCard {
            id: id.to_string(),
            x,
            y: 0.0,
            color,
            resonance: 0.5,
        }
    }

    fn update(id: &str, x: f32) -> DrawCommand {
        DrawCommand::UpdateCard {
            id: id.to_string(),
            x,
            y: 0.0,
            resonance: 0.5,
        }
    }

    fn ids_of(commands: &[DrawCommand]) -> Vec<String> {
        commands
            .iter()
            .map(|c| match c {
                DrawCommand::CreateCard { id, .. } | DrawCommand::UpdateCard { id, .. } => {
                    id.clone()
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn the_payload_holds_one_entry_per_drawn_card_in_queue_order() {
        let (commands, dir) = drawn(THREE_OPS).await;
        assert_eq!(commands.len(), 3, "a1 reads three cards from this program");

        let entries = cards_of(&payload(&commands).unwrap());
        let read: Vec<String> = entries
            .iter()
            .map(|e| e["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            read,
            ids_of(&commands),
            "one entry per command, in the order the queue holds them: {entries:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn the_payload_carries_exactly_the_fields_the_renderer_reads() {
        let (commands, dir) = drawn(THREE_OPS).await;
        let text = payload(&commands).unwrap();
        let read: Value = serde_json::from_str(&text).unwrap();
        let mut top: Vec<&str> = read
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        top.sort_unstable();
        assert_eq!(
            top,
            ["cards", "extent"],
            "the payload is these two names and no others"
        );
        assert_eq!(
            read["extent"].as_f64(),
            Some(f64::from(EXTENT)),
            "the extent the front-end projects against is the one that refused the rest"
        );

        for entry in cards_of(&text) {
            let mut keys: Vec<&str> = entry
                .as_object()
                .expect("an entry is an object")
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                ["color", "id", "resonance", "x", "y"],
                "the wire form of a card is these five names and no others"
            );
            assert!(
                entry["color"].is_array(),
                "a created card carries its colour as three numbers: {entry}"
            );
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_command_the_canvas_refuses_refuses_the_whole_payload() {
        let far = EXTENT * 10.0;
        let mut commands = Vec::new();
        for index in 0..5 {
            commands.push(card(
                &format!("acl-s-{index}"),
                -0.6 + (index as f32 * 0.35),
                [0.0, 0.8, 1.0],
            ));
        }
        commands.push(card("acl-s-5", far, [1.0, 0.0, 0.0]));

        match placements(&commands) {
            Err(LayoutError::Coordinate { field, value }) => {
                assert_eq!(field, "x");
                assert_eq!(value, far, "the refusal names the value it refused");
            }
            other => panic!(
                "six commands where one is outside the extent: expected a refusal, read {other:?}"
            ),
        }
        assert!(
            payload(&commands).is_err(),
            "a refused card leaves no payload text, rather than a shorter one"
        );

        // The control: the same batch without the refused command does produce a payload,
        // so the refusal above is about that one command and not about the batch shape.
        let accepted = payload(&commands[..5]).unwrap();
        assert_eq!(
            cards_of(&accepted).len(),
            5,
            "the five accepted cards are the control for the refusal"
        );
    }

    #[test]
    fn an_update_entry_carries_a_null_colour_rather_than_no_colour() {
        // The engine maps its draw ops to created cards only, so no program reaches this
        // entry shape; `DrawCommand::UpdateCard` is in the enum the queue holds, and the
        // front-end has to read a colourless update as `null` rather than a missing key.
        let commands = vec![
            card("acl-s-0", 0.0, [0.0, 0.8, 1.0]),
            update("acl-s-0", 0.35),
        ];
        let entries = cards_of(&payload(&commands).unwrap());
        assert_eq!(entries.len(), 2);
        assert!(entries[0]["color"].is_array());
        assert!(
            entries[1].get("color").is_some(),
            "the key is present so a front-end can tell an update from a malformed card"
        );
        assert!(entries[1]["color"].is_null(), "an update carries no colour");
        assert_eq!(entries[1]["x"].as_f64(), Some(0.35f64));
    }

    #[tokio::test]
    async fn the_payload_text_reads_back_as_the_placements_it_was_built_from() {
        let (commands, dir) = drawn(FIVE_OPS).await;
        let built = placements(&commands).unwrap();
        let text = payload(&commands).unwrap();
        let read: DrawPayload = serde_json::from_str(&text).unwrap();
        assert_eq!(read.extent, EXTENT);
        assert_eq!(
            read.cards.len(),
            built.len(),
            "the text carries every entry the encoder built"
        );
        for (left, right) in read.cards.iter().zip(&built) {
            assert_eq!(left, right, "no field survives only on one side");
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
