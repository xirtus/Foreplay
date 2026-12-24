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
pub mod piece;
mod rock;
mod settle;
mod twig;

pub use cold::{ColdForm, ColdSpec, cold_rock};
pub use coral::{Coral, CoralSpec, coral};
pub use foreplay_quarry::{GroundGrid, Lod, NO_ROCK, Vertex, grid::Grid};
pub use piece::Piece;
pub use rock::{Form, ReefSpec, reef_rock};
pub use settle::{SettleSpec, Settled, settle};

/// The surface look, WGSL: `reef_look(...)`. Paste [`foreplay_quarry::ROCK_LOOK_WGSL`] before it.
pub const REEF_LOOK_WGSL: &str = include_str!("../shaders/reef_look.wgsl");

#[cfg(test)]
mod tests;
