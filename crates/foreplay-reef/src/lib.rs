// SPDX-License-Identifier: MPL-2.0
//! RockForge under water.
//!
//! Reef rock is not broken out of a bed like a boulder. It is built: coral heads grow on dead
//! coral heads, the sea eats hollows under them, worms and clams bore the rock, and crusts grow
//! over all of it. [`reef_rock`] does those things in that order in a distance grid.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_reef::{Form, ReefSpec, reef_rock};
//! let mut spec = ReefSpec::new(Form::Block, Vec3::new(3.0, 2.0, 2.4), 7);
//! spec.cells = 48;
//! let rock = reef_rock(&spec).unwrap();
//! assert!(rock.solid.sample(Vec3::new(0.0, 0.8, 0.0)) < 0.0); // a swimmer is stopped here
//! ```

mod cold;
mod coral;
pub mod kinds;
pub mod piece;
mod rock;
mod settle;
mod twig;

pub use cold::{ColdForm, ColdSpec, cold_rock};
pub use coral::{Coral, CoralSpec, coral};
pub use foreplay_quarry::{GroundGrid, Lod, NO_ROCK, Vertex, grid::Grid};
pub use piece::Piece;
pub use rock::{Form, ReefSpec, reef_rock};
pub use settle::{SettleSpec, Settled, settle, settle_where};

/// The surface look, WGSL: `reef_look(...)`. Paste [`foreplay_quarry::ROCK_LOOK_WGSL`] before it.
pub const REEF_LOOK_WGSL: &str = include_str!("../shaders/reef_look.wgsl");

/// A number that changes with the code that cooks these pieces. Name a file of kept pieces after
/// it, so that a newer cook replaces them by itself.
#[must_use]
pub fn cook_id() -> u64 {
    let code: &[&[u8]] = &[
        include_bytes!("cold.rs"),
        include_bytes!("coral.rs"),
        include_bytes!("piece.rs"),
        include_bytes!("rock.rs"),
        include_bytes!("twig.rs"),
    ];
    code.iter()
        .flat_map(|f| f.iter())
        .fold(foreplay_quarry::cook_id(), |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
}

#[cfg(test)]
mod tests;
