// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Iris colour from what is in the stroma, not from a picked RGB.
//!
//! Real iris colour has three ingredients:
//! * collagen fibres in the stroma scatter short wavelengths back (Tyndall /
//!   Rayleigh-like): with almost no pigment that alone reads blue or grey;
//! * eumelanin (brown-black) in the anterior border layer absorbs strongest
//!   toward blue and, when dense, its own dark-brown backscatter takes over;
//! * pheomelanin / lipochrome (yellow) absorbs blue; over blue scattering it
//!   makes green, over some eumelanin hazel, and dense it gives amber.
//!
//! [`stroma_albedo`] folds that into a small per-channel model whose two
//! pigment amounts were fitted so the presets land on typical photographed
//! iris colours. Everything is linear RGB reflectance.

use bevy_math::Vec3;

/// Pigment in one part of the stroma.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pigment {
    /// Eumelanin (brown-black), 0 (blue eye) .. ~5 (near-black brown).
    pub eumelanin: f32,
    /// Pheomelanin / lipochrome (yellow), 0 .. ~6.
    pub pheomelanin: f32,
}

impl Pigment {
    /// New pigment amounts.
    #[must_use]
    pub const fn new(eumelanin: f32, pheomelanin: f32) -> Self {
        Self {
            eumelanin,
            pheomelanin,
        }
    }
    /// Mix two pigments.
    #[must_use]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self {
            eumelanin: self.eumelanin + (o.eumelanin - self.eumelanin) * t,
            pheomelanin: self.pheomelanin + (o.pheomelanin - self.pheomelanin) * t,
        }
    }
    /// Scale both amounts.
    #[must_use]
    pub fn scaled(self, k: f32) -> Self {
        Self {
            eumelanin: self.eumelanin * k,
            pheomelanin: self.pheomelanin * k,
        }
    }
}

/// Linear reflectance of the stroma surface.
///
/// `fibre` is the local collagen density (0 thin stroma .. 1 dense
/// trabecula): denser fibres scatter more.
#[must_use]
pub fn stroma_albedo(p: Pigment, fibre: f32) -> Vec3 {
    let me = p.eumelanin.max(0.0);
    let mp = p.pheomelanin.max(0.0);
    let f = fibre.clamp(0.0, 1.5);
    let tyndall = Vec3::new(0.15, 0.30, 0.58) * (0.5 + 0.5 * f);
    let absorb = Vec3::new(0.6, 0.9, 1.4) * me + Vec3::new(0.05, 0.25, 3.0) * mp;
    let through = Vec3::new((-absorb.x).exp(), (-absorb.y).exp(), (-absorb.z).exp());
    let cm = 1.0 - (-0.8 * me).exp();
    let cp = 1.0 - (-0.9 * mp).exp();
    let melanin_own = Vec3::new(0.13, 0.055, 0.018) * (-0.38 * me).exp() * (0.75 + 0.25 * f);
    let lipochrome_own = Vec3::new(0.46, 0.33, 0.03) * (0.7 + 0.3 * f);
    tyndall * through * (1.0 - cm) + melanin_own * cm + lipochrome_own * cp * (1.0 - cm) * 0.6
}

/// The dark posterior pigment epithelium seen at the pupil ruff and in crypts.
pub const POSTERIOR_EPITHELIUM: Vec3 = Vec3::new(0.016, 0.009, 0.006);

/// Named starting points (fitted, see module docs). `inner` is the
/// pupillary zone inside the collarette, `outer` the ciliary zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrisPreset {
    /// Light blue with grey-white fibres.
    Blue,
    /// Steel grey-blue.
    Grey,
    /// Green: blue scatter through yellow lipochrome, golden collarette.
    Green,
    /// Hazel: green-brown outer zone, amber-brown inner burst.
    Hazel,
    /// Amber / honey (strong lipochrome).
    Amber,
    /// Light brown.
    LightBrown,
    /// Medium brown.
    Brown,
    /// Very dark brown.
    DarkBrown,
}

impl IrisPreset {
    /// All presets in light-to-dark order.
    pub const ALL: [IrisPreset; 8] = [
        IrisPreset::Blue,
        IrisPreset::Grey,
        IrisPreset::Green,
        IrisPreset::Hazel,
        IrisPreset::Amber,
        IrisPreset::LightBrown,
        IrisPreset::Brown,
        IrisPreset::DarkBrown,
    ];

    /// Display name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Blue => "Blue",
            Self::Grey => "Grey",
            Self::Green => "Green",
            Self::Hazel => "Hazel",
            Self::Amber => "Amber",
            Self::LightBrown => "Light brown",
            Self::Brown => "Brown",
            Self::DarkBrown => "Dark brown",
        }
    }

    /// (inner pupillary zone, outer ciliary zone) pigment.
    #[must_use]
    pub fn pigments(self) -> (Pigment, Pigment) {
        match self {
            Self::Blue => (Pigment::new(0.35, 0.15), Pigment::new(0.16, 0.0)),
            Self::Grey => (Pigment::new(0.4, 0.25), Pigment::new(0.25, 0.08)),
            Self::Green => (Pigment::new(0.9, 1.6), Pigment::new(0.6, 0.75)),
            Self::Hazel => (Pigment::new(1.6, 2.6), Pigment::new(1.0, 1.1)),
            Self::Amber => (Pigment::new(0.9, 2.6), Pigment::new(0.7, 2.0)),
            Self::LightBrown => (Pigment::new(2.6, 2.5), Pigment::new(1.8, 2.2)),
            Self::Brown => (Pigment::new(2.9, 1.5), Pigment::new(2.4, 1.2)),
            Self::DarkBrown => (Pigment::new(5.2, 0.2), Pigment::new(4.8, 0.0)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_melanin_is_blue_and_high_is_dark_brown() {
        let blue = stroma_albedo(Pigment::new(0.2, 0.0), 0.6);
        assert!(blue.z > blue.y && blue.y > blue.x, "{blue}");
        let brown = stroma_albedo(Pigment::new(4.8, 0.0), 0.6);
        assert!(
            brown.x > brown.y && brown.y > brown.z && brown.x < 0.04,
            "{brown}"
        );
        let green = stroma_albedo(Pigment::new(0.6, 0.4), 0.6);
        assert!(green.z < green.y, "{green}");
    }
}
