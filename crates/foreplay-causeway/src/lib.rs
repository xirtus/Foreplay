// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Causeway road surfaces: asphalt, concrete pavement and dirt, grown from how they are built
//! and what wears them.
//!
//! [`Road::new`] lays a stretch of road and ages it: wheel load falls in bands, the bands polish
//! and rut, [`fracture`] cracks the tired mat, and pieces that came loose leave potholes.
//! [`Road::contact`] tells a tyre what it stands on. [`ROAD_SURFACE_WGSL`] turns the same field
//! into millimetres: every stone in the asphalt has its own outline, height and mineral, with no
//! repeating tile.
//!
//! Without features nothing here knows about a graphics card.

#[cfg(feature = "render")]
pub mod bank;
pub mod fracture;
pub mod land;
pub mod lie;
#[cfg(feature = "render")]
pub mod pieces;
#[cfg(feature = "render")]
pub mod render;
pub mod ribbon;
pub mod road;
#[cfg(feature = "iguazu")]
pub mod wheel;

pub use fracture::{Broken, Crack, Layer, Net};
pub use land::{Land, Way};
pub use lie::Lie;
pub use road::{Build, Cell, Class, Contact, Loose, Road};

/// WGSL: the dry surface (`road_skin`) from the field: height, colour, roughness. Goes after
/// `foreplay_soil::PIECE_LOOK_WGSL`, whose noise it uses, and [`ROAD_STONE_WGSL`].
pub const ROAD_SURFACE_WGSL: &str = include_str!("../shaders/road_surface.wgsl");

/// WGSL: crushed stone (`stone_colour`) and layers of it (`asphalt`, `gravel_bed`); no bindings.
pub const ROAD_STONE_WGSL: &str = include_str!("../shaders/road_stone.wgsl");
/// WGSL: a finished old asphalt road for live renderers (`live_road`), with all it needs but
/// `foreplay_quarry::ROCK_LOOK_WGSL`; no bindings. Its mesh and chart are [`ribbon::Ribbon`].
pub const ROAD_LIVE_WGSL: &str = concat!(
    include_str!("../../foreplay-soil/shaders/piece_look.wgsl"),
    include_str!("../shaders/road_stone.wgsl"),
    include_str!("../shaders/road_live.wgsl")
);
/// WGSL: finds the road with a ray and lights it. For [`render`].
pub const ROAD_LIGHT_WGSL: &str = include_str!("../shaders/road_light.wgsl");

/// WGSL: the road on real land and the ground beside it. For [`render`].
pub const ROAD_LAND_WGSL: &str = include_str!("../shaders/road_land.wgsl");

#[cfg(test)]
mod tests;
