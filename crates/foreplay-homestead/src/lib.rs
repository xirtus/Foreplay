// SPDX-License-Identifier: MPL-2.0
//! Homestead: whole American houses and main street shops, inside and out.
//!
//! [`plan::house`] turns a short [`plan::HouseBrief`] into a [`foreplay_hometown`] building:
//! rooms, walls, doors, windows, stairs, roofs and furniture as data. That is the model people
//! click on, edit and smash. [`dress::dress`] draws any such building with real carpentry on
//! top of its studs, joists and wires.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub mod breakable;
mod craft;
pub mod dress;
pub mod look;
pub mod mainstreet;
pub mod masonry;
pub mod mesh;
mod never_flat;
pub mod plan;
pub mod roof;
mod shopsigns;
pub mod things;
mod victorian;
pub mod yard;

#[cfg(test)]
mod tests;
