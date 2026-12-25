// SPDX-License-Identifier: MPL-2.0
//! Florist: pick anything Foreplay can grow, paint it on a map, and change it while you look.
//!
//! - [`stock::shelf`] holds the kinds: trees, plants, houses, landmarks, land, roads, walls and
//!   animals from this crate, and rocks and sea life from the crates that grow them.
//! - A [`map::Map`] is TerrainForge land to put them on.
//! - A [`world::Grower`] turns a saved [`foreplay_bouquet::Plan`] into everything that stands on
//!   the map. Games call it too: it needs no window and no graphics card.
//! - `look::Painter` (feature `render`) draws the world, and `tool::Tool` (feature `tool`) is the
//!   tool people use, for a window, an editor pane or a test.

#[cfg(feature = "render")]
pub mod look;
pub mod map;
pub mod stock;
#[cfg(feature = "tool")]
pub mod tool;
pub mod world;
