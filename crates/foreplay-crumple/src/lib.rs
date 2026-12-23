// SPDX-License-Identifier: MPL-2.0
//! Vehicles made of their real parts.

#![allow(clippy::needless_range_loop)] // corners of triangles read best by number

pub mod brocade;
pub mod coarse;
pub mod corduroy;
pub mod deck;
pub mod kit;
pub mod lab;
pub mod rig;
pub mod roadster;
pub mod shape;
pub mod solver;
#[cfg(feature = "render")]
pub mod trace;
pub mod vehicle;
pub(crate) mod works;

/// Every car that can be built.
pub const CARS: [kit::Car; 3] = [roadster::CAR, brocade::CAR, corduroy::CAR];
