// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Instinct for animals. One way in for all of them ([`Animal`]), and one
//! module for each way of getting about: [`water`], [`fins`], [`land`], [`steps`]
//! (two feet), [`air`], [`arms`] and [`jets`] (squids).
//! [`rest`] lays the four-legged ones down and gets them up,
//! [`sit`] sets dogs and cats on their haunches, [`graze`] crops. [`flock`] says who goes where in a flock or a school.
//!
//! What they share is only that way in. The numbers of a kind are constants
//! of its own, its state lives in the animal itself, and nothing here is
//! learned or blended across kinds: a shark cannot change how a horse walks,
//! nor either of them how a person does.
//!
//! Whoever decides (Eris, a player) says what is wanted in an [`Ask`], and
//! never how. A made-up creature gets a kind of its own, mixed on purpose
//! from the constants of others, which stay as they are.
//!
//! Faces come beside the joints when they move in: a feeling as seven numbers
//! from 0 to 1 (happy, sad, angry, afraid, disgusted, surprised, in pain),
//! answered with the strengths of the face's muscles.

pub mod air;
pub mod arms;
pub mod fins;
pub mod flock;
pub mod graze;
pub mod jets;
pub mod land;
pub mod pounce;
pub mod rest;
pub mod sit;
pub mod steps;
pub mod water;
pub mod wind;

use bevy_math::{Quat, Vec3};

/// What an animal is asked to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ask {
    /// Where to be.
    pub place: Vec3,
    /// As fast as it can, or in its own time.
    pub hurry: bool,
}

/// Any animal that Instinct moves.
pub trait Animal {
    /// On by `dt` seconds.
    fn step(&mut self, dt: f32, ask: Ask);
    /// How each of its bones is turned and where it starts, in the world.
    fn joints(&self) -> Vec<(Quat, Vec3)>;
}
