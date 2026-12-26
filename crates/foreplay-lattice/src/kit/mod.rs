// SPDX-License-Identifier: MPL-2.0
//! Tools that work on any [`crate::ground::Ground`]: the snow and the sand share them.
use crate::util::{V3, v3};
use bevy_math::Vec3;

pub mod igloo;
pub mod roller;
pub mod shovel;

pub use igloo::Igloo;
pub use roller::{ROLL, Roller, TWIST};
pub use shovel::{LOAD, Shovel};

pub(crate) fn c3(v: Vec3) -> V3 {
    v3(v.x, v.y, v.z)
}
