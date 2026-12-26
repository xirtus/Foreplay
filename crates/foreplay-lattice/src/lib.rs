// SPDX-License-Identifier: MPL-2.0
//! The core that Foreplay's snow (`foreplay-snow`) and sand (`foreplay-sand`) share.
//!
//! Both began as ports of sibling browser simulators and are checked bit for bit against them, so
//! everything here gives exactly the bits both had before. It starts CPU-only and grows, a step at a
//! time, into Lattice: the sparse brick grid that sand, snow, fire, lava and wind will share.
//!
//! - [`util`]: vectors, quaternions, noise, a seeded random source, portable transcendental
//!   functions and the one place where work is shared out over cores.
//! - [`mat3`]: 3x3 matrices with SVD and polar rotation, the MLS-MPM B-spline weights and the
//!   Coulomb contact that both materials use on the grid.
//! - [`volume`]: meshes from signed distance by surface nets, and the brick key hash.
//! - [`ground`]: what a tool needs of the ground it works on, so one tool serves snow and sand.
//! - `kit` (feature): those tools: the big rolled ball, the shovel and the igloo.
//! - [`mpm`]: the MLS-MPM bubble, with what it is made of as a [`mpm::Material`].
//! - [`pile`]: loose pieces that grip, roll and sleep, so clods and chunks lie in heaps.
//! - [`shatter`]: how a piece breaks into blocks, crumbs and powder, by measured size laws.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::approx_constant // 6.283 and the like are the browser versions' own numbers
)]

pub mod ground;
#[cfg(feature = "kit")]
pub mod kit;
pub mod mat3;
pub mod mpm;
pub mod pile;
pub mod shatter;
pub mod util;
pub mod volume;

pub use util::{V3, v3};

#[cfg(test)]
mod tests;
