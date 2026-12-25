// SPDX-License-Identifier: MPL-2.0
//! Areas: painted like a meadow, seen only in the tool. A game reads what they are for with
//! [`foreplay_bouquet::Areas`].

use super::{Stock, card};
use foreplay_bouquet::{Draw, Family, Grown, Habits, Setting, Shelf, area};

/// Name in plans, name for people, words to find it by, sign and colour.
const ALL: [(&str, &str, &str, &str, [f32; 3]); 10] = [
    ("area.relax", "People relax here", "rest sit lie lean calm bench lounge", "☕", [0.05, 0.55, 0.42]),
    ("area.play", "People play here", "games children sport fun run", "⚽", [0.95, 0.42, 0.02]),
    ("area.meet", "People meet here", "talk crowd gather market square party", "💬", [0.85, 0.12, 0.45]),
    ("area.eat", "People eat here", "food picnic cafe restaurant", "🍴", [0.80, 0.55, 0.05]),
    ("area.sleep", "People sleep here", "bed camp night", "💤", [0.18, 0.16, 0.75]),
    ("area.work", "People work here", "job field shop build", "🔨", [0.45, 0.22, 0.06]),
    ("area.quiet", "Quiet here", "silent whisper sneak library", "🔕", [0.25, 0.45, 0.80]),
    ("area.danger", "Danger here", "afraid flee monster avoid warning", "⚠", [0.90, 0.03, 0.02]),
    ("area.animals", "Animals live here", "wildlife den nest graze herd", "🐾", [0.20, 0.60, 0.04]),
    (area::KEEP_FREE, "Keep this free", "nothing grows empty clear view no plants no trees", "🚫", [0.60, 0.60, 0.60]),
];

/// The sign and the colour an area has in the tool. Areas of other crates get a colour of their
/// own that never changes.
#[must_use]
pub fn sign(kind: &str) -> (&'static str, [f32; 3]) {
    ALL.iter().find(|a| a.0 == kind).map_or_else(
        || {
            let hue = kind.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b))) as f32 * 0.001;
            let c = |k: f32| (0.5 + 0.45 * (std::f32::consts::TAU * (hue + k)).cos()).powi(2);
            ("★", [c(0.0), c(0.33), c(0.67)])
        },
        |a| (a.3, a.4),
    )
}

pub(super) fn put(s: &mut Shelf) {
    for (id, name, words, ..) in ALL {
        s.add(Stock {
            card: card(id, name, Family::Areas, format!("area zone invisible behaviour {words}")),
            settings: area::settings(),
            habits: Box::new(|_, _: &[Setting]| Habits { draws: &[Draw::Area, Draw::Spot, Draw::Line], spacing: 4.0, ..Habits::default() }),
            grow: Box::new(|_, _| Ok(Grown::default())),
        });
    }
}
