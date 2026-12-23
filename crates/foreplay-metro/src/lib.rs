// SPDX-License-Identifier: MPL-2.0
//! Metro: an underground railway and the city over it.

#![allow(clippy::too_many_arguments)]

#[cfg(feature = "render")]
pub mod bake;
pub mod building;
pub mod car;
#[cfg(feature = "play")]
pub mod cook;
#[cfg(feature = "play")]
pub mod draw;
pub mod framing;
pub mod goods;
pub mod letters;
pub mod line;
#[cfg(feature = "play")]
pub mod pack;
pub mod parked;
pub mod rails;
pub mod solid;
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
#[cfg(feature = "render")]
pub mod trees;
#[cfg(feature = "play")]
pub mod walk;
