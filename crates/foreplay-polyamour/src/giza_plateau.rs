// SPDX-License-Identifier: MPL-2.0
//! Where the monuments of Giza stand (`foreplay-polyamour::giza_plateau`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Metres, north = -Z, east = +X, from the middle of the Great Pyramid at the height of its
//! pavement. Places between the pyramids are Petrie's (1883, chapter 13: 13931.6 inches south and
//! 13165.8 west to the second, 29102 south and 22616 west to the third). Heights of the bases are
//! the usual round figures of 60, 70 and 73 m above the sea, and 20 m for the floor round the
//! Sphinx; its place comes from its coordinates and is good to about ten metres. All of them face
//! north to a few minutes of arc, which is left out.

use bevy_math::DVec3;

const IN: f64 = 0.0254;

/// One monument on the plateau.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// Id of the finished one in [`crate::landmark_set`]; `_today` follows it for what is left.
    pub id: &'static str,
    /// Middle of its base.
    pub at: DVec3,
    /// Half of the side of the ground that must be level for it.
    pub half: f64,
}

pub const KHUFU: Place = Place {
    id: "great_pyramid",
    at: DVec3::ZERO,
    half: 128.0,
};
pub const KHAFRE: Place = Place {
    id: "pyramid_of_khafre",
    at: DVec3::new(-13165.8 * IN, 10.0, 13931.6 * IN),
    half: 118.0,
};
pub const MENKAURE: Place = Place {
    id: "pyramid_of_menkaure",
    at: DVec3::new(-22616.0 * IN, 13.0, 29102.0 * IN),
    half: 60.0,
};
/// The body lies east to west, looking east.
pub const SPHINX: Place = Place {
    id: "great_sphinx",
    at: DVec3::new(328.0, -40.0, 432.0),
    half: 45.0,
};

pub const PLACES: [Place; 4] = [KHUFU, KHAFRE, MENKAURE, SPHINX];
