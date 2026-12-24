// SPDX-License-Identifier: MPL-2.0
#![doc = include_str!("../README.md")]

pub mod fat;
pub mod stuff;
pub mod trail;

#[cfg(feature = "water")]
pub mod beads;
#[cfg(feature = "water")]
pub mod cloud;
#[cfg(feature = "water")]
pub mod picture;
#[cfg(feature = "show")]
pub mod show;
#[cfg(all(test, feature = "water"))]
mod tests;
