// SPDX-License-Identifier: MPL-2.0
//! Metro: an underground railway and the city over it.

#![allow(clippy::too_many_arguments)]

pub mod building;
pub mod car;
pub mod goods;
pub mod letters;
pub mod line;
pub mod parked;
pub mod rails;
pub mod station;
pub mod street;
pub mod thin;
pub mod tunnel;
pub mod works;

#[cfg(feature = "render")]
pub mod paint;
#[cfg(feature = "render")]
pub mod render;
