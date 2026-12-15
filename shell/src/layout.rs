// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
use nara_engine::DrawCommand;
use serde::{Deserialize, Serialize};

/// The canvas extent, in world units, that a card's position must fall inside.
///
/// The engine spaces cards at `-0.6 + 0.35 * index` (`crates/nara-engine/src/lib.rs`
/// step 7), so the extent is what bounds how many cards one run may place before a
/// position is refused. It is a product constant of the canvas, not a recorded
/// measurement: the test that grades it reads the commands the engine emits and
/// asserts they fall inside, so a change to the engine's spacing fails that test
/// rather than being absorbed by a number written here.
pub const EXTENT: f32 = 4.0;

/// Where one card sits, ready for the renderer. `color` is absent on an update, which
/// moves a card without repainting it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Placement {
    pub id: String,
    pub x: f32,
    pub y: f32,
    pub color: Option<[f32; 3]>,
    pub resonance: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LayoutError {
    EmptyId,
    Coordinate { field: &'static str, value: f32 },
    Channel { index: usize, value: f32 },
    Resonance(f32),
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayoutError::EmptyId => write!(f, "a card needs an id"),
            LayoutError::Coordinate { field, value } => {
                write!(f, "{field} {value} is outside the canvas extent {EXTENT}")
            }
            LayoutError::Channel { index, value } => {
                write!(f, "colour channel {index} is {value}, outside 0.0 to 1.0")
            }
            LayoutError::Resonance(value) => {
                write!(f, "resonance {value} is outside 0.0 to 1.0")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// Read one draw command as a position, colour and resonance, refusing anything the
/// canvas cannot hold.
///
/// A value outside the extent is refused rather than moved onto it: two cards clamped
/// to the same coordinate are indistinguishable to the renderer, and the run that
/// produced them would then report a layout it never drew.
pub fn place(command: &DrawCommand) -> Result<Placement, LayoutError> {
    match command {
        DrawCommand::CreateCard {
            id,
            x,
            y,
            color,
            resonance,
        } => Ok(Placement {
            id: checked_id(id)?,
            x: checked_coord("x", *x)?,
            y: checked_coord("y", *y)?,
            color: Some(checked_color(*color)?),
            resonance: checked_resonance(*resonance)?,
        }),
        DrawCommand::UpdateCard {
            id,
            x,
            y,
            resonance,
        } => Ok(Placement {
            id: checked_id(id)?,
            x: checked_coord("x", *x)?,
            y: checked_coord("y", *y)?,
            color: None,
            resonance: checked_resonance(*resonance)?,
        }),
    }
}

fn checked_id(id: &str) -> Result<String, LayoutError> {
    if id.is_empty() {
        Err(LayoutError::EmptyId)
    } else {
        Ok(id.to_string())
    }
}

fn checked_coord(field: &'static str, value: f32) -> Result<f32, LayoutError> {
    if (-EXTENT..=EXTENT).contains(&value) {
        Ok(value)
    } else {
        Err(LayoutError::Coordinate { field, value })
    }
}

fn checked_color(color: [f32; 3]) -> Result<[f32; 3], LayoutError> {
    for (index, channel) in color.iter().enumerate() {
        if !in_unit_range(*channel) {
            return Err(LayoutError::Channel {
                index,
                value: *channel,
            });
        }
    }
    Ok(color)
}

fn checked_resonance(value: f32) -> Result<f32, LayoutError> {
    if in_unit_range(value) {
        Ok(value)
    } else {
        Err(LayoutError::Resonance(value))
    }
}

/// `contains` is false for NaN, which is why the range form is used rather than two
/// comparisons that a NaN would pass.
fn in_unit_range(value: f32) -> bool {
    (0.0..=1.0).contains(&value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Session;
    use nara_engine::{DrawCommand, NaraRuntime};
    use quantumfs::QuantumFS;
    use std::sync::Arc;
    use tokio::sync::RwLock;

    /// One op of each kind the engine maps to a card, so the five colours and five
    /// rows this crate reads come from the engine's own mapping rather than from
    /// values typed here.
    const FIVE_OPS: &str = "◬<2> s\n⧈ s \"HADAMARD\"\n☥ s t\n⟓ s\nΨ s \"NET\"";

    fn session() -> (Session, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "browser-shell-layout-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let qfs = Arc::new(RwLock::new(QuantumFS::new(&dir).unwrap()));
        (Session::new(NaraRuntime::new(qfs)), dir)
    }

    #[tokio::test]
    async fn every_op_the_engine_emits_places_inside_the_extent() {
        let (mut session, dir) = session();
        let report = session.run_acl(FIVE_OPS).await.unwrap();
        assert!(
            report.starts_with("ACL OK: 5 ops, 5 draw commands"),
            "the engine refused the five-op script: {report}"
        );

        let mut cursor = 0usize;
        let drawn = session.draw_since(&mut cursor).await;
        assert_eq!(drawn.len(), 5, "one card per op: {drawn:?}");

        let mut rows = Vec::new();
        for command in &drawn {
            let placement = place(command)
                .unwrap_or_else(|e| panic!("the engine emitted an unusable card: {e}"));
            rows.push((placement.x, placement.y, placement.color.unwrap()));
        }

        // f32 carries no Hash or Eq, so distinctness is read on the bit patterns.
        let colours: std::collections::HashSet<[u32; 3]> =
            rows.iter().map(|r| r.2.map(f32::to_bits)).collect();
        assert_eq!(
            colours.len(),
            5,
            "five distinct op colours were painted, read: {colours:?}"
        );
        let ys: std::collections::HashSet<u32> = rows.iter().map(|r| r.1.to_bits()).collect();
        assert_eq!(ys.len(), 5, "five distinct rows, read: {ys:?}");
        assert!(
            rows.iter()
                .all(|r| r.0.abs() <= EXTENT && r.1.abs() <= EXTENT),
            "every position is inside the extent {EXTENT}, read: {rows:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_out_of_range_coordinate_is_refused_and_not_moved() {
        let far = EXTENT * 10.0;
        let command = DrawCommand::CreateCard {
            id: "acl-s-0".to_string(),
            x: far,
            y: 0.0,
            color: [0.0, 0.8, 1.0],
            resonance: 0.9,
        };
        match place(&command) {
            Err(LayoutError::Coordinate { field, value }) => {
                assert_eq!(field, "x");
                assert_eq!(value, far, "the refusal names the value it refused");
            }
            other => panic!("expected a refusal naming x, read {other:?}"),
        }
    }

    #[test]
    fn a_y_beyond_the_extent_is_refused_too() {
        let command = DrawCommand::UpdateCard {
            id: "acl-s-1".to_string(),
            x: 0.0,
            y: -(EXTENT + 0.5),
            resonance: 0.5,
        };
        match place(&command) {
            Err(LayoutError::Coordinate { field, .. }) => assert_eq!(field, "y"),
            other => panic!("expected a refusal naming y, read {other:?}"),
        }
    }

    #[test]
    fn a_colour_channel_outside_the_unit_range_is_refused() {
        let command = DrawCommand::CreateCard {
            id: "acl-s-2".to_string(),
            x: 0.0,
            y: 0.0,
            color: [0.0, 1.4, 0.0],
            resonance: 0.5,
        };
        match place(&command) {
            Err(LayoutError::Channel { index, value }) => {
                assert_eq!(index, 1);
                assert_eq!(value, 1.4);
            }
            other => panic!("expected a refusal naming the channel, read {other:?}"),
        }
    }

    #[test]
    fn a_resonance_outside_the_unit_range_is_refused() {
        let command = DrawCommand::CreateCard {
            id: "acl-s-3".to_string(),
            x: 0.0,
            y: 0.0,
            color: [1.0, 0.0, 0.5],
            resonance: -0.1,
        };
        assert_eq!(
            place(&command),
            Err(LayoutError::Resonance(-0.1)),
            "a negative resonance is refused, not read as zero"
        );
    }

    #[test]
    fn an_empty_id_is_refused() {
        let command = DrawCommand::CreateCard {
            id: String::new(),
            x: 0.0,
            y: 0.0,
            color: [0.0, 0.8, 1.0],
            resonance: 0.9,
        };
        assert_eq!(place(&command), Err(LayoutError::EmptyId));
    }

    #[tokio::test]
    async fn the_layout_a_session_drew_round_trips_and_loses_no_field() {
        let (mut session, dir) = session();
        session.run_acl(FIVE_OPS).await.unwrap();
        let mut cursor = 0usize;
        let drawn = session.draw_since(&mut cursor).await;
        assert_eq!(drawn.len(), 5);

        let wire = serde_json::to_string(&drawn).unwrap();
        let back: Vec<DrawCommand> =
            serde_json::from_str(&wire).expect("the queue serialises and reads back");
        assert_eq!(
            serde_json::to_string(&back).unwrap(),
            wire,
            "a field the session keeps outside the queue would drop here"
        );

        for (command, placement) in back.iter().zip(
            back.iter()
                .map(place)
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
        ) {
            match command {
                DrawCommand::CreateCard {
                    id,
                    x,
                    y,
                    color,
                    resonance,
                } => {
                    assert_eq!(&placement.id, id);
                    assert_eq!(placement.x, *x);
                    assert_eq!(placement.y, *y);
                    assert_eq!(placement.color, Some(*color));
                    assert_eq!(placement.resonance, *resonance);
                }
                DrawCommand::UpdateCard {
                    id,
                    x,
                    y,
                    resonance,
                } => {
                    assert_eq!(&placement.id, id);
                    assert_eq!(placement.x, *x);
                    assert_eq!(placement.y, *y);
                    assert_eq!(placement.color, None);
                    assert_eq!(placement.resonance, *resonance);
                }
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
