// SPDX-License-Identifier: MPL-2.0
//! Game firearms and blades of our own design, built part by part: receivers milled from an outline with
//! broken edges, turned barrels, moulded grips and magazines. They are drawings of the outside; no
//! real maker's gun is copied and nothing in them works.
//!
//! The grip frame of every gun: the palm of the firing hand at the origin, +Z along the barrel, +Y
//! up, the gun's right at -X. Long guns all have their fore-end round [`FORE`], so that one pose of
//! the arms fits them. Blades lie along +Z with their edge up.

#![allow(clippy::approx_constant)]

mod blades;
pub mod drone;
pub mod finds;
mod guns;
pub mod hands;
pub mod laundry;
pub mod smash;
pub mod solid;
pub mod spot;

pub use foreplay_polyamour::building_model::BuildingModel;
pub use blades::{Blade, blade};
pub use guns::{Finish, Gun, Marks, colour, gun};

/// Where the left hand holds a long gun, and how thick it is there.
pub const FORE: (bevy_math::DVec3, f64) = (bevy_math::DVec3::new(0.0, 0.058, 0.33), 0.030);
/// The grip's axis, from its foot up.
pub const RAKE: bevy_math::DVec3 = bevy_math::DVec3::new(0.0, 0.955, 0.296);
