// SPDX-License-Identifier: MPL-2.0
//! Metro: an underground railway and the city over it.

#![allow(clippy::too_many_arguments)]

#[cfg(feature = "render")]
pub mod bake;
pub mod building;
pub mod car;
mod cartoon;
pub mod coach;
#[cfg(feature = "play")]
pub mod cook;
#[cfg(feature = "play")]
pub mod draw;
pub mod framing;
pub mod goods;
pub mod grand;
pub mod laying;
pub mod letters;
pub mod line;
pub mod mezzanine;
#[cfg(feature = "play")]
pub mod pack;
pub mod parked;
#[cfg(feature = "play")]
pub mod play;
pub mod rails;
pub mod solid;
#[cfg(feature = "play")]
pub mod sound;
pub mod station;
pub mod street;
pub mod thin;
pub mod tunnel;
pub mod works;

#[cfg(feature = "render")]
pub mod level;
#[cfg(feature = "render")]
pub mod paint;
#[cfg(feature = "render")]
pub mod render;
#[cfg(feature = "play")]
pub mod ride;
#[cfg(feature = "play")]
pub mod tour;
#[cfg(feature = "render")]
pub mod trees;
#[cfg(feature = "play")]
pub mod walk;
