// SPDX-License-Identifier: MPL-2.0
//! Legacy compatibility re-export for [`crate::rock_forge::WeatheredRock`].
//!
//! Consolidated into [`crate::rock_forge`] as part of the `MandalaEffect`
//! geological pipeline while preserving identical public types and behavior.

pub use crate::rock_forge::{RockError, RockMesh, RockVertex, WeatheredRock};
