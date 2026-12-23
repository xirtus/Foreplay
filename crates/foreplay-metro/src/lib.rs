// SPDX-License-Identifier: MPL-2.0
//! Metro: an underground railway and the city over it.

#![allow(clippy::too_many_arguments)]

pub mod car;
pub mod letters;
pub mod station;
pub mod tunnel;
pub mod works;

#[cfg(feature = "render")]
pub mod paint;
#[cfg(feature = "render")]
pub mod render;
