// SPDX-License-Identifier: MPL-2.0
//! Vehicles made of their real parts.

pub mod brocade;
pub mod coarse;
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

/// Every car that can be built.
pub const CARS: [kit::Car; 2] = [roadster::CAR, brocade::CAR];
