// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![forbid(unsafe_code)]
//! Swell: breaking waves solved from the equations of water, and a surf game that rides them.

#[cfg(feature = "render")]
pub mod between;
#[cfg(feature = "surfer")]
pub mod body;
#[cfg(feature = "surfer")]
pub mod dive;
pub mod ride;
pub mod sheet;
#[cfg(feature = "surfer")]
pub mod sight;
#[cfg(feature = "surfer")]
pub mod surfer;
#[cfg(feature = "surfer")]
pub mod flock;
#[cfg(feature = "surfer")]
pub mod pod;
pub mod tank;
pub mod wave;
#[cfg(feature = "render")]
pub mod coast;
#[cfg(feature = "render")]
pub mod look;
