// SPDX-License-Identifier: MPL-2.0
//! Snow you can dig, pack, throw and build with.
//!
//! The physics (this file's modules down to [`snow`]) depends on no engine, window or graphics card, and
//! gives the same result on every machine. `render` draws it, `play` puts hands on it.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::approx_constant // 6.283 and the like are the browser version's own numbers, checked bit for bit
)]

pub mod cover;
pub mod debris;
pub mod field;
pub mod melt;
pub mod mpm;
#[cfg(feature = "play")]
pub mod play;
#[cfg(feature = "render")]
pub mod render;
pub mod snow;
/// Shared with the sand: [`foreplay_lattice::util`].
pub use foreplay_lattice::util;
pub mod volume;
#[cfg(feature = "app")]
pub mod window;

pub use snow::{Detail, Hit, Ledger, Snow};
pub use util::{V3, v3};

#[cfg(test)]
mod tests;
