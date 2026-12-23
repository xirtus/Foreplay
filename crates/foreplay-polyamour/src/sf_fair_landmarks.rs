// SPDX-License-Identifier: MPL-2.0
//! The San Francisco and World's Fair set (`foreplay-polyamour::sf_fair_landmarks`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Landmarks of San Francisco, of the great fairs (Chicago 1893, San Francisco 1915) and other
//! buildings of the 19th and early 20th century, each sized from published measurements. The
//! Sutro Baths and the Chicago exposition hall live in [`crate::iron_glass_landmarks`] and are
//! listed in the iron-and-glass set.

use crate::landmark_set::{Landmark, built};
use crate::fair_ferris_wheel::{FerrisSpec, ferris_wheel};
use crate::suspension_bridge::{golden_gate, suspension_bridge};

pub const SET: &[Landmark] = &[
    Landmark {
        id: "golden_gate_bridge",
        name: "Golden Gate Bridge",
        place: "San Francisco",
        year: 1937,
        style: "Art Deco suspension bridge",
        build: || built(suspension_bridge(&golden_gate()).map(|r| r.0)),
    },
    Landmark {
        id: "ferris_wheel_1893",
        name: "Ferris Wheel of 1893",
        place: "Chicago",
        year: 1893,
        style: "Iron engineering",
        build: || built(ferris_wheel(&FerrisSpec::default()).map(|r| r.0)),
    },
];
