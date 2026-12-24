// SPDX-License-Identifier: MPL-2.0
//! Hometown: whole buildings as data, with everything that is really inside them.

pub mod assembly;
#[cfg(feature = "block")]
pub mod block;
pub mod charges;
#[cfg(feature = "collapse")]
mod chips;
#[cfg(feature = "collapse")]
pub mod creature;
#[cfg(feature = "collapse")]
pub mod creature_skin;
pub mod edit;
pub mod frame;
#[cfg(feature = "collapse")]
pub mod fire;
pub mod furnish;
pub mod ground;
pub mod items;
#[cfg(feature = "landmark")]
pub mod landmark;
pub mod layout;
pub mod model;
pub mod parts;
pub mod pitched;
pub mod solver;
pub mod townhouse;
#[cfg(feature = "collapse")]
pub mod record;
#[cfg(feature = "collapse")]
pub mod wreck;
#[cfg(feature = "render")]
pub mod render;
#[cfg(feature = "studio")]
pub mod studio;

#[cfg(test)]
mod tests;
