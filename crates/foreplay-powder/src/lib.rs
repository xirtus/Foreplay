// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Powder: a mountain where the snow has weight, depth and a memory, and everybody on it skis because of
//! what the snow does to them.
//!
//! | Part | What it does |
//! | --- | --- |
//! | [`foreplay_snow::cover`] | the snow itself, in tiles that exist only where somebody has been |
//! | [`ski`] | two skis, a pair of legs and a weight above them |
//! | [`rider`] | the same with a body on it, by Instinct |
//! | [`spray`] | what they throw up flies and lands |
//! | [`sluff`] | what they set loose on a steep face runs down beside them |
//! | [`slab`] | snow over a weak layer that cracks under a weight, shatters and slides |
//! | [`mountain`] | a winter on a TerrainForge mountain, lines down it and the forest beside them |
//! | [`chasm`] | rock towers with a crack between them that a winter hides |
//! | [`pilot`] | whoever skis by themselves: linked turns down a line, round the trees |
//! | [`race`] | a ski cross course, and racing down it in a pack |
//! | [`slope`] | plain slopes, moguls and soft pits to try them on |

mod cells;
pub mod chasm;
pub mod mountain;
pub mod pilot;
pub mod race;
pub mod rider;
pub mod ski;
pub mod slab;
pub mod slope;
pub mod sluff;
pub mod spray;
