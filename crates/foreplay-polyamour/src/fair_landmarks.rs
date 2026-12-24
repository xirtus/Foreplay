// SPDX-License-Identifier: MPL-2.0
//! Single landmarks of the great fairs (`foreplay-polyamour::fair_landmarks`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The Court of Honor of 1893 has its own set in [`crate::fair_court_of_honor`], the Palace of
//! Fine Arts of 1915 in [`crate::fair_palace_of_fine_arts`]; the Chicago exposition hall is listed
//! with iron and glass.

use crate::fair_ferris_wheel::{FerrisSpec, ferris_wheel};
use crate::landmark_set::{Landmark, built};

pub const CHICAGO: &[Landmark] = &[Landmark {
    id: "ferris_wheel_1893",
    name: "Ferris Wheel of 1893",
    place: "Chicago",
    year: 1893,
    style: "Iron engineering",
    build: || built(ferris_wheel(&FerrisSpec::default()).map(|r| r.0)),
}];
