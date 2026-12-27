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

/// Published textbook adult human pupil diameter bounds (mm) at a 12 mm globe
/// radius (schematic eye; matches [`anatomy`] module doc: 2 to 8 mm).
pub const MIN_PUPIL_DIAMETER_MM: f32 = 2.0;
/// Upper bound of adult human pupil diameter (mm) in full mydriasis.
pub const MAX_PUPIL_DIAMETER_MM: f32 = 8.0;

/// Physiological affect inputs (`0.0..=1.0`) driving dynamic eye appearance.
///
/// [`EyeAffect::default`] (all zeros) is an exact bit-identical no-op across
/// [`EyeRecipe::apply_affect`], [`EyeAffect::apply_surface`], and
/// [`EyeAffect::lid_open`].
///
/// Pupil clamping uses [`MIN_PUPIL_DIAMETER_MM`]..=[`MAX_PUPIL_DIAMETER_MM`]
/// (scaled by `globe_radius / 12.0`). Per-channel gain coefficients below are
/// heuristic mappings (explicit guesses, not clinical regression fits).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EyeAffect {
    /// Sympathetic arousal / excitement (`0..=1`); dilates pupil, slightly widens lids.
    pub arousal: f32,
    /// Acute stress / fear (`0..=1`); strongly dilates pupil, widens lids, adds sclera blush.
    pub stress: f32,
    /// Drowsiness / fatigue (`0..=1`); mildly constricts pupil, droops upper lid, adds sclera redness.
    pub fatigue: f32,
    /// Tearing / wet eye (`0..=1`); reduces tear-film roughness, adds conjunctival redness.
    pub tear: f32,
}

impl EyeAffect {
    fn clean(v: f32) -> f32 {
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Return a copy with non-finite values mapped to `0.0` and channels clamped to `0.0..=1.0`.
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            arousal: Self::clean(self.arousal),
            stress: Self::clean(self.stress),
            fatigue: Self::clean(self.fatigue),
            tear: Self::clean(self.tear),
        }
    }

    fn is_neutral(self) -> bool {
        self.arousal == 0.0 && self.stress == 0.0 && self.fatigue == 0.0 && self.tear == 0.0
    }

    /// Modulate a pupil radius (mm) for the given globe radius (mm), keeping
    /// the result within textbook adult human bounds ([`MIN_PUPIL_DIAMETER_MM`]..=
    /// [`MAX_PUPIL_DIAMETER_MM`] diameter, scaled by `globe_radius / 12.0`).
    ///
    /// Neutral pupil channels (`arousal`, `stress`, `fatigue` all `0.0` after
    /// clamping) or non-positive/non-finite `globe_radius` return `base_radius`
    /// bit-identically.
    ///
    /// Heuristic gains (guess): `+1.15 * arousal + 1.60 * stress - 0.45 * fatigue`
    /// (mm radius @ 12 mm globe).
    #[must_use]
    pub fn pupil_radius(self, base_radius: f32, globe_radius: f32) -> f32 {
        let a = self.clamped();
        if (a.arousal == 0.0 && a.stress == 0.0 && a.fatigue == 0.0)
            || !globe_radius.is_finite()
            || globe_radius <= 0.0
        {
            return base_radius;
        }
        let k = globe_radius / 12.0;
        let min_r = 0.5 * MIN_PUPIL_DIAMETER_MM * k;
        let max_r = 0.5 * MAX_PUPIL_DIAMETER_MM * k;
        let delta = (1.15 * a.arousal + 1.60 * a.stress - 0.45 * a.fatigue) * k;
        (base_radius + delta).clamp(min_r, max_r)
    }

    /// Modulate a [`LidShape::open`] factor (`0.0` closed .. `1.0` normal .. `1.3` wide).
    ///
    /// Heuristic gains (guess): `+0.08 * arousal`, `+0.15 * stress`, `-0.38 * fatigue`.
    #[must_use]
    pub fn lid_open(self, base: f32) -> f32 {
        let a = self.clamped();
        if a.is_neutral() {
            return base;
        }
        (base + 0.08 * a.arousal + 0.15 * a.stress - 0.38 * a.fatigue).clamp(0.0, 1.3)
    }

    /// Modulate tear-film gloss and fatigue lid shadow on an [`EyeSurface`].
    ///
    /// Heuristic gains (guess): `tear` lowers `cornea_roughness` up to `0.020`
    /// (floor `0.012`) and `sclera_roughness` up to `0.030` (floor `0.025`);
    /// `fatigue` lowers `lid_shadow_top` by `0.18 * fatigue`.
    pub fn apply_surface(self, surface: &mut EyeSurface) {
        let a = self.clamped();
        if a.is_neutral() {
            return;
        }
        if a.tear > 0.0 {
            surface.cornea_roughness = (surface.cornea_roughness - 0.020 * a.tear).max(0.012);
            surface.sclera_roughness = (surface.sclera_roughness - 0.030 * a.tear).max(0.025);
        }
        if a.fatigue > 0.0 {
            surface.lid_shadow_top = (surface.lid_shadow_top - 0.18 * a.fatigue).clamp(-0.5, 0.8);
        }
    }
}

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

    /// Apply physiological affect to pupil dilation and sclera redness.
    ///
    /// Default / neutral affect (`0, 0, 0, 0`) returns immediately so `self` is
    /// bit-identical. Pupil radius stays bounded to textbook adult human
    /// pupillometry (`2.0..=8.0 mm` diameter, scaled by `globe_radius / 12.0`).
    ///
    /// Heuristic gains (guess):
    /// * pupil radius delta (mm @ 12 mm globe): `+1.15 * arousal + 1.60 * stress - 0.45 * fatigue`
    /// * sclera redness delta: `+0.22 * stress + 0.35 * fatigue + 0.28 * tear`
    pub fn apply_affect(&mut self, affect: EyeAffect) {
        let a = affect.clamped();
        if a.is_neutral() {
            return;
        }
        self.anatomy.pupil_radius =
            a.pupil_radius(self.anatomy.pupil_radius, self.anatomy.globe_radius);
        let blush = 0.22 * a.stress + 0.35 * a.fatigue + 0.28 * a.tear;
        if blush > 0.0 {
            self.sclera.redness = (self.sclera.redness + blush).clamp(0.0, 1.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_affect_is_bit_identical() {
        let base = EyeRecipe::preset(IrisPreset::Blue, 7);
        let mut got = base.clone();
        got.apply_affect(EyeAffect::default());
        assert_eq!(got, base);
        assert_eq!(got.anatomy.pupil_radius.to_bits(), base.anatomy.pupil_radius.to_bits());
        assert_eq!(got.sclera.redness.to_bits(), base.sclera.redness.to_bits());

        let surf_base = EyeSurface::default();
        let mut surf = surf_base;
        EyeAffect::default().apply_surface(&mut surf);
        assert_eq!(surf, surf_base);
        assert_eq!(EyeAffect::default().lid_open(1.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(
            EyeAffect::default().pupil_radius(1.65, 12.0).to_bits(),
            1.65f32.to_bits()
        );
        assert_eq!(
            EyeAffect { tear: 1.0, ..EyeAffect::default() }.pupil_radius(1.65, 12.0).to_bits(),
            1.65f32.to_bits()
        );
        assert_eq!(
            EyeAffect { arousal: 1.0, ..EyeAffect::default() }.pupil_radius(1.65, 0.0).to_bits(),
            1.65f32.to_bits()
        );
    }

    #[test]
    fn pupil_dilation_is_monotonic_and_bounded() {
        let base = EyeRecipe::preset(IrisPreset::Hazel, 3);
        let mut prev_a = base.anatomy.pupil_radius;
        let mut prev_s = base.anatomy.pupil_radius;
        for step in [0.25, 0.5, 0.75, 1.0] {
            let mut ra = base.clone();
            ra.apply_affect(EyeAffect { arousal: step, ..EyeAffect::default() });
            assert!(ra.anatomy.pupil_radius > prev_a, "arousal={step}");
            assert!((1.0..=4.0).contains(&ra.anatomy.pupil_radius));
            prev_a = ra.anatomy.pupil_radius;

            let mut rs = base.clone();
            rs.apply_affect(EyeAffect { stress: step, ..EyeAffect::default() });
            assert!(rs.anatomy.pupil_radius > prev_s, "stress={step}");
            assert!((1.0..=4.0).contains(&rs.anatomy.pupil_radius));
            prev_s = rs.anatomy.pupil_radius;
        }

        let mut tired = base.clone();
        tired.apply_affect(EyeAffect { fatigue: 1.0, ..EyeAffect::default() });
        let mut fear = base.clone();
        fear.apply_affect(EyeAffect { arousal: 0.6, stress: 1.0, ..EyeAffect::default() });
        assert!(tired.anatomy.pupil_radius < base.anatomy.pupil_radius);
        assert!(fear.anatomy.pupil_radius > base.anatomy.pupil_radius);
        assert!((1.0..=4.0).contains(&tired.anatomy.pupil_radius));
        assert!((1.0..=4.0).contains(&fear.anatomy.pupil_radius));

        let mut extreme = base.clone();
        extreme.apply_affect(EyeAffect { arousal: 5.0, stress: 5.0, fatigue: -2.0, tear: f32::NAN });
        assert_eq!(extreme.anatomy.pupil_radius, 4.0);
        assert!(extreme.sclera.redness.is_finite() && (0.0..=1.0).contains(&extreme.sclera.redness));

        let mut scaled = base.clone();
        scaled.anatomy = scaled.anatomy.scaled_to(24.0);
        scaled.apply_affect(EyeAffect { arousal: 1.0, stress: 1.0, ..EyeAffect::default() });
        assert_eq!(scaled.anatomy.pupil_radius, 8.0);
    }

    #[test]
    fn sclera_blush_lid_and_tear_respond_monotonically() {
        let calm = EyeRecipe {
            sclera: ScleraRecipe { redness: 0.2, seed: 11, ..ScleraRecipe::default() },
            ..EyeRecipe::preset(IrisPreset::Brown, 11)
        };
        let mut stressed = calm.clone();
        stressed.apply_affect(EyeAffect { stress: 1.0, ..EyeAffect::default() });
        let mut exhausted = calm.clone();
        exhausted.apply_affect(EyeAffect { stress: 0.6, fatigue: 1.0, tear: 0.8, ..EyeAffect::default() });
        assert!(calm.sclera.redness < stressed.sclera.redness);
        assert!(stressed.sclera.redness < exhausted.sclera.redness);

        let mean_rg = |r: &ScleraRecipe| {
            let m = ScleraMaps::grow(r, 0.51, 64, 24);
            m.albedo.iter().map(|c| c.x - c.y).sum::<f32>() / m.albedo.len() as f32
        };
        assert!(mean_rg(&exhausted.sclera) > mean_rg(&calm.sclera));

        let neutral_open = EyeAffect::default().lid_open(1.0);
        let wide_open = EyeAffect { stress: 1.0, ..EyeAffect::default() }.lid_open(1.0);
        let drowsy_open = EyeAffect { fatigue: 1.0, ..EyeAffect::default() }.lid_open(1.0);
        assert!(drowsy_open < neutral_open && neutral_open < wide_open);

        let base_surf = EyeSurface::default();
        let mut wet_tired = base_surf;
        EyeAffect { tear: 1.0, fatigue: 1.0, ..EyeAffect::default() }.apply_surface(&mut wet_tired);
        assert!(wet_tired.cornea_roughness < base_surf.cornea_roughness);
        assert!(wet_tired.sclera_roughness < base_surf.sclera_roughness);
        assert!(wet_tired.lid_shadow_top < base_surf.lid_shadow_top);
    }
}
