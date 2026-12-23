// SPDX-License-Identifier: MPL-2.0
//! Old Flame: fire, smoke, dust, explosions, fire breath, and what they do to steel.
//!
//! - [`gas::Gas`]: a box of moving air on the graphics card. It burns, swells, rises and carries
//!   soot and dust. `foreplay-veil` draws it.
//! - [`blast::Blast`]: one explosion: what it feeds the gas, and the pressure wave as numbers, to
//!   push pieces with.
//! - [`breath::Breath`]: a jet of fire from a mouth, and how much heat it brings where.
//! - [`steel`]: how hot a member gets, how much strength it has left, how it glows, sags and drips.
//!
//! Y up; metres, seconds, kilograms, kelvin. `blast`, `breath` and `steel` work without a graphics
//! card.

#![forbid(unsafe_code)]

pub mod blast;
pub mod breath;
#[cfg(feature = "gas")]
pub mod gas;
pub mod steel;

#[cfg(test)]
mod tests;
