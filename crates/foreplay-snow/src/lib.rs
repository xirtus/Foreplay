// SPDX-License-Identifier: MPL-2.0
//! Snow you can dig, pack, throw and build with.
//!
//! The physics (this file's modules down to [`snow`]) depends on no engine, window or graphics card, and
//! gives the same result on every machine. `render` draws it, `play` puts hands on it.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop, clippy::many_single_char_names)]

pub mod debris;
pub mod field;
pub mod mpm;
#[cfg(feature = "play")]
pub mod play;
#[cfg(feature = "render")]
pub mod render;
pub mod snow;
pub mod util;
pub mod volume;

pub use snow::{Detail, Hit, Ledger, Snow};
pub use util::{V3, v3};

#[cfg(test)]
mod tests;
