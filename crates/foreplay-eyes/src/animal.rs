// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Animal eyes: the same two shells, iris and optics as a person's, with the
//! proportions of the animal.
//!
//! Most of what an animal shows of its eye is cornea. Its white is brown and
//! hides behind the lids. Grazers have a bar for a pupil, which keeps the
//! horizon in view; small cats have a slit.

use bevy_math::Vec3;

use crate::pigment::Pigment;
use crate::{EyeAnatomy, EyeRecipe, IrisRecipe, ScleraRecipe};

/// Whose eye it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnimalEye {
    /// Dark brown, a wide bar.
    Horse,
    /// Nearly black, a wide bar.
    Deer,
    /// Small, dark brown, round.
    Bear,
    /// Small, nearly black, round.
    Raccoon,
    /// A black bead: all pupil.
    Mouse,
    /// Amber to yellow, round.
    Wolf,
    /// Gold green, an upright oval.
    Lynx,
    /// Grey brown, round. Birds' eyes are nearly all iris and pupil.
    Condor,
    /// Pale yellow, a small round pupil.
    Flamingo,
    /// A black bead.
    Hummingbird,
    /// Straw yellow, round.
    Macaw,
    /// Dark brown, round.
    Toucan,
    /// Very large, dark brown.
    SeaLion,
    /// Small and nearly black.
    SeaOtter,
    /// Gold green, round, no lids.
    Garibaldi,
    /// Pale green gold, a lying oval.
    LeopardShark,
    /// Dark gold, a lying oval.
    BatRay,
}

impl AnimalEye {
    /// Globe radius of a grown animal, in millimetres.
    #[must_use]
    pub fn globe(self) -> f32 {
        match self {
            Self::Horse => 21.0,
            Self::Deer => 15.5,
            Self::Bear => 10.0,
            Self::Raccoon => 6.5,
            Self::Mouse => 1.6,
            Self::Wolf => 11.0,
            Self::Lynx => 11.5,
            Self::Condor => 9.0,
            Self::Flamingo => 6.8,
            Self::Hummingbird => 1.7,
            Self::Macaw => 6.2,
            Self::Toucan => 5.8,
            Self::SeaLion => 19.0,
            Self::SeaOtter => 7.0,
            Self::Garibaldi => 8.3,
            Self::LeopardShark => 11.2,
            Self::BatRay => 11.2,
        }
    }
}

impl EyeRecipe {
    /// An animal's eye in daylight.
    #[must_use]
    pub fn animal(who: AnimalEye, seed: u32) -> Self {
        // Share of the globe that is cornea, pupil radius as a share of the
        // cornea, its shape, and the two pigments of the iris.
        let p = Pigment::new;
        let (clear, open, shape, inner, outer) = match who {
            AnimalEye::Horse => (0.80, 0.34, [1.75, 0.80], p(5.0, 5.0), p(3.6, 5.0)),
            AnimalEye::Deer => (0.80, 0.36, [1.65, 0.85], p(7.5, 5.0), p(6.0, 5.0)),
            AnimalEye::Bear => (0.74, 0.36, [1.0, 1.0], p(5.6, 0.9), p(4.6, 1.0)),
            AnimalEye::Raccoon => (0.80, 0.46, [1.0, 1.0], p(5.0, 0.3), p(4.6, 0.4)),
            AnimalEye::Mouse => (0.90, 0.80, [1.0, 1.0], p(6.0, 0.0), p(6.0, 0.0)),
            AnimalEye::Wolf => (0.72, 0.32, [1.0, 1.0], p(1.3, 2.8), p(0.8, 2.6)),
            AnimalEye::Lynx => (0.82, 0.34, [0.72, 1.30], p(0.9, 2.4), p(0.62, 1.7)),
            AnimalEye::Condor => (0.76, 0.42, [1.0, 1.0], p(3.0, 1.8), p(2.6, 1.6)),
            AnimalEye::Flamingo => (0.78, 0.34, [1.0, 1.0], p(0.50, 8.0), p(0.50, 7.0)),
            AnimalEye::Hummingbird => (0.88, 0.80, [1.0, 1.0], p(6.0, 0.0), p(6.0, 0.0)),
            AnimalEye::Macaw => (0.78, 0.38, [1.0, 1.0], p(0.42, 7.0), p(0.40, 6.0)),
            AnimalEye::SeaLion => (0.84, 0.58, [1.0, 1.0], p(5.6, 0.6), p(5.0, 0.8)),
            AnimalEye::SeaOtter => (0.82, 0.56, [1.0, 1.0], p(5.8, 0.4), p(5.4, 0.6)),
            AnimalEye::Garibaldi => (0.88, 0.46, [1.0, 1.0], p(0.35, 3.0), p(0.9, 4.0)),
            AnimalEye::LeopardShark => (0.86, 0.34, [1.55, 0.72], p(0.5, 3.0), p(1.0, 2.4)),
            AnimalEye::BatRay => (0.86, 0.40, [1.40, 0.80], p(2.2, 4.0), p(3.0, 3.0)),
            AnimalEye::Toucan => (0.80, 0.50, [1.0, 1.0], p(4.6, 1.2), p(4.0, 1.4)),
        };
        let man = EyeAnatomy::default();
        let limbus_radius = clear * man.globe_radius;
        let anatomy = EyeAnatomy {
            limbus_radius,
            cornea_radius: limbus_radius * 1.13,
            iris_root_depth: 0.9,
            pupil_radius: open * limbus_radius,
            pupil_shape: shape,
            ..man
        };
        let sclera = ScleraRecipe {
            tint: Vec3::new(0.20, 0.12, 0.08),
            seed: seed ^ 0xa11,
            ..ScleraRecipe::default()
        };
        let iris = IrisRecipe {
            inner,
            outer,
            collarette: 0.22,
            fibres: 3400,
            crypts: 6,
            furrows: 5,
            freckles: 0,
            root_ring: 1.0,
            relief: 0.8,
            seed,
        };
        Self {
            anatomy,
            iris,
            sclera,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_horse_sees_the_horizon_and_a_lynx_the_tree() {
        let up = std::f32::consts::FRAC_PI_2;
        let horse = EyeRecipe::animal(AnimalEye::Horse, 1).anatomy;
        assert!(horse.pupil_edge(0.0) > 1.8 * horse.pupil_edge(up));
        assert!(horse.pupil_edge(0.0) < horse.iris_radius());
        let lynx = EyeRecipe::animal(AnimalEye::Lynx, 1).anatomy;
        assert!(lynx.pupil_edge(up) > 1.5 * lynx.pupil_edge(0.0));
        assert!(
            (EyeAnatomy::default().pupil_edge(0.7) - EyeAnatomy::default().pupil_radius).abs()
                < 1e-6
        );
    }
}
