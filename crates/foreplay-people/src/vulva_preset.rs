// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Numeric vulva relief presets learned from the authorised friend-made
//! reference surfaces.
//!
//! Only derived numbers are stored: three 121x161 int16 forward-relief maps
//! (`../data/vulva_preset_{vicky,mandy,nicole}.i16`) plus
//! `../data/vulva_preset.json`. No reference vertex, triangle, topology,
//! texture or image is in the repository. See
//! `docs/people/vulva-reference-preset-pass-1.md` for the schema, the
//! calibrated frame and the extraction pipeline.
//!
//! Frame: `dx = x / h` (centred), `t_row = (y - y_pubis) / h` in the
//! registered frame whose reference vertical axis is `height fraction H`.
//! The value is a forward `+z` lift in units of body height `h`. The grid is
//! row-major with `i` (x) ascending and `j` (vertical) ascending, with
//! `j = 0` at `0.494 H` and `j = NY-1` at `0.526 H`.

/// Grid width.
pub const NX: usize = 121;
/// Grid height.
pub const NY: usize = 161;
/// `x / h` at column 0.
pub const X_H0: f32 = -0.013;
/// `x / h` at column `NX - 1`.
pub const X_H1: f32 = 0.013;
/// Registered `t_row` at row 0 (`0.494 - 0.50607`).
pub const T_ROW0: f32 = 0.494 - 0.50607;
/// Registered `t_row` at row `NY - 1` (`0.526 - 0.50607`).
pub const T_ROW1: f32 = 0.526 - 0.50607;
/// Height fraction `H` of the registered `t_row = 0` = our `y_pubis / h`.
pub const Y_PUBIS_OVER_H: f32 = 0.50607;
/// Height units (fraction of body height) per int16 LSB.
pub const LSB_H: f32 = 1e-5;
/// Amplitude calibration of the extracted relief against the registered
/// reference glans anchor (`z` at glans row). Kept separate from the stored
/// integer map so the raw training numbers stay unchanged.
pub const RELIEF_GAIN: f32 = 1.45;

static VICKY: &[u8] = include_bytes!("../data/vulva_preset_vicky.i16");
static MANDY: &[u8] = include_bytes!("../data/vulva_preset_mandy.i16");
static NICOLE: &[u8] = include_bytes!("../data/vulva_preset_nicole.i16");

/// Which captured reference anatomy to sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VulvaPreset {
    /// Average of Vicky, Mandy and Nicole (the default Genny preset).
    #[default]
    Mean,
    /// Vicky — the reference with the most complete calibrated landmarks.
    Vicky,
    /// Mandy — authored vulva folds, nearly identical to Vicky.
    Mandy,
    /// Nicole — lower relief (a central protrusion with two small nubs).
    Nicole,
}

impl VulvaPreset {
    /// Forward lift in units of body height at grid coordinates `(i, j)`.
    fn grid(self, i: usize, j: usize) -> f32 {
        let at = |data: &[u8]| -> f32 {
            let o = (j * NX + i) * 2;
            i16::from_le_bytes([data[o], data[o + 1]]) as f32 * LSB_H * RELIEF_GAIN
        };
        match self {
            VulvaPreset::Vicky => at(VICKY),
            VulvaPreset::Mandy => at(MANDY),
            VulvaPreset::Nicole => at(NICOLE),
            VulvaPreset::Mean => (at(VICKY) + at(MANDY) + at(NICOLE)) / 3.0,
        }
    }

    /// Bilinear sample of the forward lift (units of body height `h`) at
    /// `dx = x / h` and registered `t_row = (y - y_pubis) / h`. Outside the
    /// stored grid the lift is zero, matching the feathered preset border.
    pub fn sample(self, dx: f32, t_row: f32) -> f32 {
        if !dx.is_finite() || !t_row.is_finite() {
            return 0.0;
        }
        let fx = (dx - X_H0) / (X_H1 - X_H0) * (NX - 1) as f32;
        let fy = (t_row - T_ROW0) / (T_ROW1 - T_ROW0) * (NY - 1) as f32;
        if fx < 0.0 || fy < 0.0 || fx > (NX - 1) as f32 || fy > (NY - 1) as f32 {
            return 0.0;
        }
        let i = (fx.floor() as usize).min(NX - 2);
        let j = (fy.floor() as usize).min(NY - 2);
        let u = fx - i as f32;
        let v = fy - j as f32;
        let top = self.grid(i, j) * (1.0 - u) + self.grid(i + 1, j) * u;
        let bot = self.grid(i, j + 1) * (1.0 - u) + self.grid(i + 1, j + 1) * u;
        top * (1.0 - v) + bot * v
    }
}

/// The default population-average preset forward lift at `(dx, t_row)`.
pub fn sample(dx: f32, t_row: f32) -> f32 {
    VulvaPreset::Mean.sample(dx, t_row)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_grids_have_the_documented_size_and_signed_grooves() {
        for data in [VICKY, MANDY, NICOLE] {
            assert_eq!(data.len(), NX * NY * 2);
            let values: Vec<i16> = data
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect();
            assert!(values.iter().any(|&v| v > 0), "preset has no forward mound");
            assert!(
                values.iter().any(|&v| v < 0),
                "preset has no signed groove (recessed) samples"
            );
        }
    }

    #[test]
    fn presets_are_zero_at_and_outside_the_border() {
        for preset in [VulvaPreset::Mean, VulvaPreset::Vicky, VulvaPreset::Mandy, VulvaPreset::Nicole] {
            for t in [T_ROW0, 0.0, 0.01, T_ROW1] {
                assert_eq!(preset.sample(X_H0, t), 0.0);
                assert_eq!(preset.sample(X_H1, t), 0.0);
                assert_eq!(preset.sample(0.0, T_ROW0), 0.0);
                assert_eq!(preset.sample(0.0, T_ROW1), 0.0);
            }
            assert_eq!(preset.sample(0.1, 0.0), 0.0);
        }
    }

    #[test]
    fn presets_capture_the_mound_groove_relief_and_vary_by_reference() {
        // The calibrated clit-group centre row is 0.508905 H -> t_row 0.002835.
        let t = 0.508905 - Y_PUBIS_OVER_H;
        let mut max = [0.0f32; 4];
        for (k, preset) in [VulvaPreset::Mean, VulvaPreset::Vicky, VulvaPreset::Mandy, VulvaPreset::Nicole]
            .into_iter()
            .enumerate()
        {
            for j in 0..NY {
                for i in 0..NX {
                    max[k] = max[k].max(preset.grid(i, j));
                }
            }
            let centre = preset.sample(0.0, t);
            let groove = preset.sample(0.0024, t);
            eprintln!(
                "{preset:?}: max {:.2} mm, clit-row centre {:.2} mm, side {:.2} mm",
                max[k] / LSB_H * 1.7727,
                centre / LSB_H * 1.7727,
                groove / LSB_H * 1.7727
            );
            assert!(centre > 0.0, "{preset:?} has no relief at the clit-group centre");
            assert!(max[k] > 0.002, "{preset:?} has no meaningful mound");
            assert!(
                groove < 0.0,
                "{preset:?} should carry a recessed groove at x=2.4 mm"
            );
        }
        // The corrected NaN-safe extraction no longer ranks Nicole below Vicky
        // by peak (the old Vicky map peak was an artefact). Per-reference
        // variation is what this test protects now.
        assert!(max[1] != max[3], "per-reference presets should differ");
    }
}
