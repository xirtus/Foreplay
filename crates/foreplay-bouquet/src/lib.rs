// SPDX-License-Identifier: MPL-2.0
//! Bouquet: pick anything Foreplay can grow, paint it anywhere, change it any time.
//!
//! Three things meet here, and none of them knows about a graphics card or a window:
//!
//! - A [`Kind`] is something that can be placed: a rock, a kelp, a house, a road. Each builder
//!   crate implements it for what it grows and lists the [`Setting`]s a person can turn. A
//!   [`Shelf`] holds the kinds a program offers.
//! - A [`Plan`] is what a person drew: patches of painted ground, lines and spots, what grows in
//!   each, how its settings stand, and what was moved by hand. It is small, it is text, and it is
//!   the only thing that has to be saved.
//! - A [`Ground`] is the map it stands on.
//!
//! The rule for all of it: a change moves only what it has to. Widen a patch and what stood there
//! stays. Turn up how thickly it grows and new ones come between the old ones. Move one tree by
//! hand and it keeps its place whatever happens to the rest.
//!
//! Units are metres and degrees, y is up, and colours are linear.

pub mod area;
pub mod fill;
pub mod formula;
mod ground;
mod kind;
mod plan;
mod setting;

pub use area::{Area, Areas};
pub use fill::{Around, Place, Why, Window, apply_edits, fill, fill_in, why};
pub use formula::Formula;
pub use ground::{Flat, Ground, Matter};
pub use kind::{
    Ask, Card, Draw, Family, FootGrid, Grown, Habits, Kind, LandChange, Lod, OnLine, Part, Seat,
    Shelf, Skin, Turn, Vertex, grain,
};
pub use plan::{
    Edit, Follow, FollowWhat, Own, Patch, PatchId, Pick, PlacesOf, Plan, Rules, Shape, SlotKey, Spot, Stroke,
};
pub use setting::{Changes, Dial, Setting, SettingKind, Settings, Value};

#[cfg(test)]
mod tests;
