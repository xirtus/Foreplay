// SPDX-License-Identifier: MPL-2.0
//! Giants for city-sized scenes. A body is sculpted once from bones and muscles ([`flesh`]),
//! turned into a skinned mesh ([`mesh`]) and moved by its skeleton ([`skeleton`]). The species
//! are our own: [`undertow`], a hauled-out animal of the deep sea.
//!
//! Metres, Y up, a body at rest faces +X.

pub mod flesh;
pub mod mesh;
pub mod skeleton;
pub mod undertow;
pub mod walk;
#[cfg(feature = "yard")]
pub mod yard;
#[cfg(feature = "live")]
pub mod live;
