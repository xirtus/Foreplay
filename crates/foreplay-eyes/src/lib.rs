// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Uvea: procedural eyes for Foreplay, shared by Persona, People and Fauna.
//! Published on its own as <https://github.com/xirtus/uvea>, copied from
//! here; edit it in Foreplay.
//!
//! The eye is built the way a real one is, then lit the way light really
//! moves through it:
//!
//! * [`anatomy`]: two shells. The outer one is the sclera sphere with the
//!   steeper corneal dome; the inner one is the iris, nearly flat and resting
//!   on the lens, with the pupil hole. Textbook adult dimensions in mm.
//! * [`pigment`]: iris colour from blue collagen scattering, brown eumelanin
//!   and yellow lipochrome, with fitted presets from blue to dark brown.
//! * [`iris`]: the stroma grown on a polar grid: trabecula strands,
//!   collarette, crypts of Fuchs, contraction furrows, pupillary ruff,
//!   freckles. Height + albedo + cavity.
//! * [`sclera`]: branching conjunctival vessels grown from the corners,
//!   deep episcleral blush, age tint.
//! * [`optics`]: cornea refraction (front and back surface) onto the iris
//!   relief, light caustics through the dome, the limbal ring from the dark
//!   iridocorneal angle and hazy rim, tear-film reflection, wrapped scatter
//!   on the white. Occlusion comes from a [`optics::Surroundings`].
//! * [`socket`]: a stand-in socket (lids, crease, brow) for close-ups and as
//!   the default surroundings.
//! * [`animal`]: the same eye for a horse, a deer, a bear, a wolf, a lynx, a
//!   raccoon and a mouse: bigger corneas, brown whites, bar and slit pupils.
//! * [`bake`]: textures for engines that draw the eyeball with plain PBR.
//! * [`gpu`]: [`optics`] in WGSL, with the pictures it needs, for a game.
//!
//! Nothing here is copied from another product: shapes are from published
//! ocular anatomy and the methods are standard optics.

#![forbid(unsafe_code)]

pub mod anatomy;
pub mod animal;
pub mod bake;
pub mod gpu;
pub mod iris;
pub mod noise;
pub mod optics;
pub mod pigment;
pub mod sclera;
pub mod socket;

pub use animal::AnimalEye;
pub use anatomy::{EyeAnatomy, EyeMesh, Shell};
pub use bake::{EyeTextures, UvLayout};
pub use gpu::{EYE_WGSL, EyePicture};
pub use iris::{Cells, IrisMaps, IrisRecipe};
pub use optics::{Eye, EyeHit, EyeLight, EyeSurface, OpenStudio, Surroundings};
pub use pigment::{IrisPreset, Pigment, stroma_albedo};
pub use sclera::{ScleraMaps, ScleraRecipe};
pub use socket::{LidShape, Socket};

/// Everything needed to make one person's pair of eyes.
#[derive(Debug, Clone, PartialEq)]
pub struct EyeRecipe {
    /// Shape (shared by both eyes).
    pub anatomy: EyeAnatomy,
    /// Iris of the left eye (the right eye uses `seed + 1`).
    pub iris: IrisRecipe,
    /// Whites.
    pub sclera: ScleraRecipe,
}

impl EyeRecipe {
    /// A typical adult eye of a named colour.
    #[must_use]
    pub fn preset(colour: IrisPreset, seed: u32) -> Self {
        Self {
            anatomy: EyeAnatomy::default(),
            iris: IrisRecipe::preset(colour, seed),
            sclera: ScleraRecipe { seed: seed ^ 0xa11, ..ScleraRecipe::default() },
        }
    }

    /// Build the (left, right) eyes: same colour and shape, different detail.
    #[must_use]
    pub fn build_pair(&self) -> (Eye, Eye) {
        let left = Eye::new(self.anatomy, &self.iris, &self.sclera);
        let mut ri = self.iris.clone();
        ri.seed = ri.seed.wrapping_add(1);
        let mut rs = self.sclera.clone();
        rs.seed = rs.seed.wrapping_add(1);
        (left, Eye::new(self.anatomy, &ri, &rs))
    }
}
