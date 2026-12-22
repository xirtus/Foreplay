// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Forest-floor dirt, the third sibling of `foreplay-snow` and `foreplay-sand`.
//!
//! Every column of the [`Soil`] field holds the layers a soil pit shows in a damp wood, top
//! down: a living moss mat, leaf litter, near-black humus, brown topsoil and a lighter, warmer
//! subsoil ([`Horizon`]). Digging takes them off in that order and the walls of the hole show
//! them as bands; the dug soil lies as a loose heap that slumps to what its moisture lets it
//! stand at; a step crushes the moss, which squeezes its water into the print and springs back
//! over minutes; rain soaks each surface by its own `foreplay-wetness` preset and the extra
//! runs downhill and pools. The mass books are read back from the cells.
//!
//! [`SOIL_LOOK_WGSL`] is the matching look: layer colours from their Munsell chips, moss
//! cushions, leaves one by one, clods and crumbs, as height, colour, roughness and normal. It
//! gives the DRY surface; callers wet it with `foreplay-wetness`'s `wet_look.wgsl` (Rainline's
//! rain pass already does). [`soil_forest_floor`](SOIL_LOOK_WGSL) needs no field at all, for
//! terrain meshes that only know a world position and a normal.
//!
//! Without features nothing here knows about a graphics card; `render` adds a close-up
//! renderer and the `soilpatch` pictures.

#[cfg(feature = "render")]
pub mod clock;
pub mod field;
pub mod horizon;
#[cfg(feature = "render")]
pub mod live;
pub mod map;
pub mod mulch;
#[cfg(feature = "render")]
pub mod pieces;
#[cfg(feature = "render")]
pub mod render;
pub mod scatter;
pub mod shapes;
#[cfg(feature = "iguazu")]
pub mod throw;

pub use field::{BULK, Soil, Spoil, Stone};
pub use horizon::{ALL, Horizon, LAYERS, Stuff};
pub use mulch::{Handful, Mulch};
pub use scatter::{Floor, Piece, Window, scatter};
pub use shapes::Shapes;

/// WGSL: the dry look of the forest floor (`soil_look`, `soil_forest_floor`, `soil_relief`).
pub const SOIL_LOOK_WGSL: &str = include_str!("../shaders/soil_look.wgsl");

/// WGSL: what each piece looks like, dry (`piece_look`); no bindings.
pub const PIECE_LOOK_WGSL: &str = concat!(
    include_str!("../../foreplay-quarry/shaders/rock_look.wgsl"),
    include_str!("../shaders/piece_look.wgsl")
);

/// WGSL: sun, sky, wetness and tone for a G-buffer of pieces (`light`).
pub const PIECE_LIGHT_WGSL: &str = include_str!("../shaders/piece_light.wgsl");

/// WGSL: sky light remembered by the floor itself, baked from two maps seen from above.
pub const LIGHT_MEMORY_WGSL: &str = include_str!("../shaders/light_memory.wgsl");

/// WGSL: lights a G-buffer of pieces frame by frame ([`live`](crate::live) with `render`).
pub const LIVE_WGSL: &str = include_str!("../shaders/live.wgsl");

/// WGSL: draws the floor piece by piece (moss leaves, litter, clods, stones, twigs, roots).
/// Goes after `WET_LOOK_WGSL`, [`PIECE_LOOK_WGSL`] and [`PIECE_LIGHT_WGSL`].
pub const PIECES_WGSL: &str = include_str!("../shaders/pieces.wgsl");

#[cfg(test)]
mod tests;
