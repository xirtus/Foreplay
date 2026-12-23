// SPDX-License-Identifier: MPL-2.0
//! Wet sand on a living shore: dig it, squeeze it, drip it, build with it, and let the tide take it back.
//!
//! The physics (this file's modules down to [`shore`]) depends on no engine, window or graphics card, and
//! gives the same result on every machine. `render` draws it, `play` puts hands on it.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::type_complexity,
    clippy::approx_constant // 6.283 and the like are the browser version's own numbers, checked bit for bit
)]

pub mod debris;
pub mod dunes;
pub mod field;
pub mod mpm;
pub mod shore;
pub mod util;
pub mod volume;
pub mod water;

#[cfg(feature = "play")]
pub mod play;
#[cfg(feature = "render")]
pub mod render;

pub use shore::Shore;
pub use util::{V3, v3};

#[cfg(test)]
mod tests;
