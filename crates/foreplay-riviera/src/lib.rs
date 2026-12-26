// SPDX-License-Identifier: MPL-2.0
//! Riviera: the harbour town of Fernbank Island, built piece by piece.
//!
//! Every recipe here takes a spec and returns a [`BuildingModel`]: real pieces, each a closed solid
//! of one stuff, that can be demolished like any Polymour landmark. [`kinds::stock`] puts them on
//! Bouquet's shelf, so a level names a kind and its settings and never the shapes themselves.
//! [`bake::bake`] turns a model into one mesh with the light that corners lose already in it.
//!
//! Units are metres, y is up, the front looks along +z, and the paving is height 0.

pub mod bake;
pub mod beach;
pub mod boat;
pub mod bridge;
pub mod bunker;
pub mod buoy;
pub mod chapel;
pub mod church;
pub mod fountain;
pub mod hall;
pub mod hospital;
pub mod house;
pub mod jetty;
pub mod kinds;
pub mod lighthouse;

pub mod lookout;
pub mod mill;
pub mod paving;
pub mod pot;
pub mod quay;
pub mod rampart;
pub mod sculpt;
pub mod sea_door;
pub mod spire;
pub mod station;
pub mod street;
pub mod terrace;
pub mod tube;

pub use fountain::{Carrier, Fountain, FountainSpec, Pool, Stream, fountain};
pub use foreplay_polyamour::building_model::{BuildingModel, Stuff};
