// SPDX-License-Identifier: MPL-2.0
//! The valley of Giza through five thousand years: measured land, every stone with the years in
//! which it was laid and taken away, sand that drifts over the tombs and is dug off them again, the
//! arm of the Nile that ran below, and the stars as they stood over it.

pub mod drift;
pub mod green;
pub mod history;
pub mod pack;
pub mod stars;
pub mod stones;
pub mod valley;

pub use pack::{Ages, Mark, Pack};

/// The square on which the wind works: cells, side of one, and its corner in the north-west. Metres
/// from the middle of the Great Pyramid, x east, z south, height above its pavement.
pub const FIELD: (usize, f32) = (1024, 2.5);
pub const CORNER: [f32; 2] = [-1400.0, -900.0];
/// The land all round: cells and side of one, its middle at the Great Pyramid.
pub const WIDE: (usize, f32) = (512, 32.0);
