// SPDX-License-Identifier: MPL-2.0
//! Old Flame: fire, smoke, dust, explosions, fire breath, and what they do to steel.
//!
//! - [`gas::Gas`]: a box of moving air on the graphics card. It burns, swells, rises and carries
//!   soot and dust. `foreplay-veil` draws it.
//! - [`blast::Blast`]: one explosion: what it feeds the gas, and the pressure wave as numbers, to
//!   push pieces with.
//! - [`breath::Breath`]: a jet of fire from a mouth, and how much heat it brings where.
//! - [`draft`]: the wind that blasts, breath and fires make for everything else in the world.
//! - [`steel`]: how hot a member gets, how much strength it has left, how it glows.
//! - [`frame::Frame`]: masts, trusses and girders that bend, buckle, tear and drip as they heat.
//!
//! Y up; metres, seconds, kilograms, kelvin. `blast`, `breath`, `draft`, `steel` and `frame` work without a graphics
//! card.

#![forbid(unsafe_code)]

pub mod blast;
pub mod draft;
pub mod breath;
pub mod frame;
#[cfg(feature = "gas")]
pub mod flakes;
#[cfg(feature = "gas")]
pub mod gas;
pub mod steel;

#[cfg(test)]
mod tests;
#[cfg(feature = "show")]
pub mod eiffel;
#[cfg(feature = "show")]
pub mod iron;
#[cfg(feature = "show")]
pub mod show;
