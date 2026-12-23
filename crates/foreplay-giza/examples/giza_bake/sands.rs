// SPDX-License-Identifier: MPL-2.0
//! The sand of every age.
use super::land::Land;
use foreplay_giza::pack::Age;

pub fn ages(land: &Land, _tops: &[f32], _quick: bool) -> Vec<Age> {
    vec![Age { year: -2620.0, sand: vec![0.0; land.field.len()] }, Age { year: 2026.0, sand: vec![0.0; land.field.len()] }]
}
