// SPDX-License-Identifier: MPL-2.0
//! Railways made of their real parts: rails with their joints, sleepers with their fastenings,
//! broken stone, wheels, axleboxes, springs and bogies.
//!
//! Axes for everything that runs on rails: `x` to the left, `y` up from the top of the rail, `z`
//! ahead, in metres. A thing is a [`model::Model`]: shapes, each with a [`look::Finish`], put in
//! place any number of times, some of them on bones that turn.

pub mod alignment;
pub mod apart;
pub mod bench;
pub mod bogie;
pub mod cab;
pub mod carriage;
pub mod engine;
pub mod furniture;
pub mod letters;
pub mod lite;
pub mod thin;
pub mod look;
pub mod model;
pub mod motion;
pub mod ride;
pub mod rooms;
pub mod tender;
pub mod track;
pub mod train;
pub mod works;
