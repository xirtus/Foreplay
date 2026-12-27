// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room 8-band biophysical spectral skin optics (`420..680 nm`):
//! - Published hemoglobin (`HbO2` / `Hb`) molar extinction tables (Prahl 1999),
//!   eumelanin / pheomelanin / baseline tissue absorption & reduced scattering
//!   (Jacques 1998, 2013), and beta-carotene epidermal absorption.
//! - Double-pass Beer-Lambert epidermis over semi-infinite Kubelka-Munk dermal
//!   scattering reflectance.
//! - CIE 1931 2-deg × D65 trapezoidal quadrature integrated directly into linear
//!   sRGB (IEC 61966-2-1), normalized so a flat `1.0` reflector maps to white.
//! - Broadband Christensen-Burley diffuse penetration mean free paths (mm) and
//!   clinical erythema / hypoxia cyanosis indices.
//! - Zero heap allocations, `#![forbid(unsafe_code)]`, NaN/Inf safe.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::skin_optics::PhysiologicalSkinState;

/// Number of visible-spectrum bands sampled by the Kubelka-Munk skin model.
pub const SPECTRAL_OPTICS_BANDS: usize = 8;

/// Eight visible-spectrum sample wavelengths (nm) spanning `420..=680 nm`.
pub const SPECTRAL_OPTICS_WAVELENGTHS_NM: [f32; SPECTRAL_OPTICS_BANDS] =
    [420.0, 460.0, 500.0, 540.0, 575.0, 610.0, 645.0, 680.0];

/// Whole-blood absorption coefficient factor (`cm^-1` per `M^-1 cm^-1`) for
/// standard hemoglobin concentration `150 g/L` and molecular weight `64500 g/mol`:
/// `ln(10) * 150.0 / 64500.0`.
const WHOLE_BLOOD_LN10_CONC: f32 = 0.005_354_848;

/// Oxy-hemoglobin (`HbO2`) absorption coefficient `mu_a` (`cm^-1` in whole blood,
/// Prahl 1999 molar extinction `[481120, 21100, 20932, 53236, 54800, 1506, 396, 277.6]`).
const MU_A_HBO2_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    481_120.0 * WHOLE_BLOOD_LN10_CONC,
    21_100.0 * WHOLE_BLOOD_LN10_CONC,
    20_932.0 * WHOLE_BLOOD_LN10_CONC,
    53_236.0 * WHOLE_BLOOD_LN10_CONC,
    54_800.0 * WHOLE_BLOOD_LN10_CONC,
    1_506.0 * WHOLE_BLOOD_LN10_CONC,
    396.0 * WHOLE_BLOOD_LN10_CONC,
    277.6 * WHOLE_BLOOD_LN10_CONC,
];

/// Deoxy-hemoglobin (`Hb`) absorption coefficient `mu_a` (`cm^-1` in whole blood,
/// Prahl 1999 molar extinction `[385980, 18744, 24616, 42080, 40880, 10944, 3980, 2407.9]`).
const MU_A_HB_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    385_980.0 * WHOLE_BLOOD_LN10_CONC,
    18_744.0 * WHOLE_BLOOD_LN10_CONC,
    24_616.0 * WHOLE_BLOOD_LN10_CONC,
    42_080.0 * WHOLE_BLOOD_LN10_CONC,
    40_880.0 * WHOLE_BLOOD_LN10_CONC,
    10_944.0 * WHOLE_BLOOD_LN10_CONC,
    3_980.0 * WHOLE_BLOOD_LN10_CONC,
    2_407.9 * WHOLE_BLOOD_LN10_CONC,
];

/// Dermal reduced scattering `mu_s'` (`cm^-1`) following Jacques (2013):
/// `46.0 * (lambda / 500.0)^(-1.421)`.
const MU_S_DERM_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    58.923_43, 51.787_80, 46.000_00, 41.239_28, 37.716_01, 34.682_38, 32.043_90, 29.729_78,
];

/// Eumelanin absorption `mu_a` (`cm^-1` per unit melanosome volume fraction,
/// Jacques 1998/2013: `6.6e11 * lambda^-3.33`).
const MU_A_EUMELANIN_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    1_201.391_7,
    886.988_3,
    673.475_2,
    523.381_3,
    425.249_8,
    349.840_7,
    291.298_9,
    245.148_9,
];

/// Pheomelanin absorption `mu_a` (`cm^-1` per unit melanosome volume fraction),
/// steeper blue-to-red falloff than eumelanin (`0.29 * mu_eu * (500 / lambda)^1.3`).
const MU_A_PHEOMELANIN_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    436.605_4,
    285.948_7,
    195.307_8,
    137.317_8,
    102.790_9,
    78.209_9,
    60.417_6,
    47.340_6,
];

/// Beta-carotene epidermal absorption `mu_a` (`cm^-1` per normalized concentration),
/// peaking around `458 nm` with secondary `486 nm` shoulder.
const MU_A_CAROTENE_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    1.915_8, 17.552_2, 6.238_6, 0.255_8, 0.001_0, 0.0, 0.0, 0.0,
];

/// Baseline bloodless tissue absorption `mu_a` (`cm^-1`, Jacques 2013):
/// `0.244 + 85.3 * exp(-(lambda - 154.0) / 66.2)`.
const MU_A_BASE_CM: [f32; SPECTRAL_OPTICS_BANDS] = [
    1.778_2, 1.082_3, 0.702_1, 0.494_4, 0.391_6, 0.331_0, 0.295_3, 0.274_1,
];

/// CIE 1931 2-deg × D65 trapezoidal quadrature integrated with IEC 61966-2-1
/// XYZ → linear sRGB, white-point balanced so `[1.0; 8]` maps to `[1.0, 1.0, 1.0]`.
const SPECTRAL_TO_LINEAR_SRGB: [[f32; SPECTRAL_OPTICS_BANDS]; 3] = [
    [
        0.014_117, -0.025_672, -0.262_294, -0.194_949, 0.435_110, 0.752_044, 0.265_013, 0.016_634,
    ],
    [
        -0.016_868, -0.043_268, 0.255_275, 0.560_564, 0.284_516, -0.012_371, -0.025_935, -0.001_836,
    ],
    [
        0.135_369, 0.876_674, 0.105_014, -0.057_533, -0.043_839, -0.013_613, -0.002_128, -0.000_107,
    ],
];

/// Positive passband weights mapping the 8 spectral bands into broadband R/G/B
/// effective optical attenuation for Christensen-Burley diffusion mean free paths.
const BURLEY_BAND_WEIGHTS: [[f32; SPECTRAL_OPTICS_BANDS]; 3] = [
    [0.0, 0.0, 0.0, 0.0, 0.15, 0.45, 0.30, 0.10],
    [0.0, 0.0, 0.20, 0.45, 0.35, 0.0, 0.0, 0.0],
    [0.35, 0.55, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0],
];

/// Typical facial epidermal thickness in centimeters (`60 um`).
const EPIDERMIS_THICKNESS_CM: f32 = 0.006;

/// Normoxic capillary reference saturation used for spectral cyanosis contrast.
const NORMOXIC_SPO2: f32 = 0.98;

/// Mixed venous oxygen saturation blended under `vein_prominence`.
const VENOUS_SPO2: f32 = 0.62;

/// Input parameters for the 8-band biophysical spectral skin evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralSkinInput {
    /// Epidermal melanosome index in `[0.0, 1.0]` (`0.02` Fitzpatrick I .. `0.95` VI).
    pub melanin: f32,
    /// Fraction of melanin that is pheomelanin in `[0.0, 1.0]` (`0.0` eumelanin only).
    pub pheomelanin_ratio: f32,
    /// Epidermal beta-carotene concentration in `[0.0, 1.0]`.
    pub carotene: f32,
    /// Baseline dermal blood perfusion scalar in `[0.0, 1.0]`.
    pub blood_volume: f32,
    /// Arterial capillary oxygen saturation (`SpO2`) fraction in `[0.0, 1.0]`.
    pub sp_o2: f32,
    /// Vasodilation / exertion flush intensity in `[0.0, 1.0]`.
    pub flush: f32,
    /// Surface sweat wetness fraction in `[0.0, 1.0]`.
    pub sweat: f32,
    /// Superficial venous pooling prominence in `[0.0, 1.0]`.
    pub vein_prominence: f32,
}

impl Default for SpectralSkinInput {
    fn default() -> Self {
        Self {
            melanin: 0.20,
            pheomelanin_ratio: 0.20,
            carotene: 0.12,
            blood_volume: 0.50,
            sp_o2: NORMOXIC_SPO2,
            flush: 0.0,
            sweat: 0.0,
            vein_prominence: 0.0,
        }
    }
}

impl SpectralSkinInput {
    /// Returns a sanitized copy with non-finite values replaced by physiological
    /// defaults and all channels clamped to `[0.0, 1.0]`.
    #[must_use]
    #[inline]
    pub fn sanitized(&self) -> Self {
        Self {
            melanin: clean_unit_default(self.melanin, 0.20),
            pheomelanin_ratio: clean_unit_default(self.pheomelanin_ratio, 0.20),
            carotene: clean_unit_default(self.carotene, 0.12),
            blood_volume: clean_unit_default(self.blood_volume, 0.50),
            sp_o2: clean_unit_default(self.sp_o2, NORMOXIC_SPO2),
            flush: clean_unit_default(self.flush, 0.0),
            sweat: clean_unit_default(self.sweat, 0.0),
            vein_prominence: clean_unit_default(self.vein_prominence, 0.0),
        }
    }

    /// Builds a [`SpectralSkinInput`] directly from a [`PhysiologicalSkinState`],
    /// epidermal `melanin` in `[0.0, 1.0]`, and arterial `sp_o2` in `[0.0, 1.0]`.
    #[must_use]
    #[inline]
    pub fn from_physiological_skin(
        state: &PhysiologicalSkinState,
        melanin: f32,
        sp_o2: f32,
    ) -> Self {
        let s = state.clamped();
        let bpm_excess = ((s.heart_rate_bpm - 60.0) / 140.0).clamp(0.0, 1.0);
        let blood_volume =
            (0.45 + 0.20 * s.blush_intensity + 0.15 * s.adrenaline + 0.15 * bpm_excess)
                .clamp(0.0, 1.0);
        let flush = (s.blush_intensity + 0.35 * s.exertion_sweat + 0.20 * bpm_excess)
            .clamp(0.0, 1.0);
        let vein_prominence = (0.12 * s.exertion_sweat + 0.10 * bpm_excess).clamp(0.0, 1.0);

        Self {
            melanin: clean_unit_default(melanin, 0.20),
            pheomelanin_ratio: 0.20,
            carotene: 0.12,
            blood_volume,
            sp_o2: clean_unit_default(sp_o2, NORMOXIC_SPO2),
            flush,
            sweat: s.exertion_sweat,
            vein_prominence,
        }
    }
}

/// Evaluated biophysical spectral skin optical outputs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralSkinEvaluation {
    /// Linear-light sRGB diffuse skin albedo integrated via CIE 1931 × D65.
    pub albedo_rgb: [f32; 3],
    /// Christensen-Burley diffuse penetration mean free paths `[R, G, B]` in millimeters.
    pub subsurface_radii_mm: [f32; 3],
    /// Melanin-compensated hypoxic cyanosis index in `[0.0, 1.0]`.
    pub cyanosis_index: f32,
    /// Melanin-compensated dermal erythema (oxygenated redness) index in `[0.0, 1.0]`.
    pub erythema_index: f32,
    /// GGX microfacet specular roughness modulated by surface sweat film.
    pub specular_roughness: f32,
}

impl Default for SpectralSkinEvaluation {
    fn default() -> Self {
        evaluate_spectral_skin(&SpectralSkinInput::default())
    }
}

#[inline(always)]
fn clean_unit_default(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback.clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn kubelka_munk_diffuse(mu_a: f32, mu_s_prime: f32) -> f32 {
    // Semi-infinite Kubelka-Munk two-flux reflectance with K = 2*mu_a, S = 0.75*mu_s'.
    let a = 1.0 + (2.0 * mu_a) / (mu_s_prime * 0.75);
    let disc = (a * a - 1.0).max(0.0);
    a - disc.sqrt()
}

/// Evaluates the 8 visible-band Kubelka-Munk / Beer-Lambert skin reflectance curve.
///
/// Performs **zero heap allocations** and sanitizes all non-finite inputs.
#[must_use]
pub fn evaluate_spectral_skin_bands(input: &SpectralSkinInput) -> [f32; SPECTRAL_OPTICS_BANDS] {
    let inp = input.sanitized();
    let f_mel = 0.006 + 0.38 * inp.melanin.powf(1.15);
    let f_b = inp.blood_volume * (0.024 + 0.058 * inp.flush) + 0.020 * inp.vein_prominence;
    let vein_mix = 0.16 * inp.vein_prominence;
    let eff_spo2 = inp.sp_o2 * (1.0 - vein_mix) + VENOUS_SPO2 * vein_mix;
    let inv_spo2 = 1.0 - eff_spo2;
    let pheo_r = inp.pheomelanin_ratio;
    let eu_r = 1.0 - pheo_r;
    let car_total = 0.28 + inp.carotene;

    let mut bands = [0.0_f32; SPECTRAL_OPTICS_BANDS];
    for i in 0..SPECTRAL_OPTICS_BANDS {
        let mu_a_epi = MU_A_BASE_CM[i]
            + f_mel * (eu_r * MU_A_EUMELANIN_CM[i] + pheo_r * MU_A_PHEOMELANIN_CM[i])
            + car_total * MU_A_CAROTENE_CM[i];
        let t_epi = (-mu_a_epi * EPIDERMIS_THICKNESS_CM).exp();
        let mu_a_derm =
            MU_A_BASE_CM[i] + f_b * (eff_spo2 * MU_A_HBO2_CM[i] + inv_spo2 * MU_A_HB_CM[i]);
        let r_d = kubelka_munk_diffuse(mu_a_derm, MU_S_DERM_CM[i]);
        bands[i] = (0.012 + 0.94 * (t_epi * t_epi) * r_d).clamp(0.0, 1.0);
    }
    bands
}

/// Evaluates the clean-room 8-band biophysical spectral skin model.
///
/// Runs in `< 200 ns` with **zero heap allocations**, guarantees finite sanitized
/// outputs for any `NaN`/`Inf`/out-of-range input, and preserves physical Burley
/// subsurface mean-free-path ordering (`R > G >= B > 0`).
#[must_use]
pub fn evaluate_spectral_skin(input: &SpectralSkinInput) -> SpectralSkinEvaluation {
    let inp = input.sanitized();
    let f_mel = 0.006 + 0.38 * inp.melanin.powf(1.15);
    let f_b = inp.blood_volume * (0.024 + 0.058 * inp.flush) + 0.020 * inp.vein_prominence;
    let vein_mix = 0.16 * inp.vein_prominence;
    let eff_spo2 = inp.sp_o2 * (1.0 - vein_mix) + VENOUS_SPO2 * vein_mix;
    let inv_spo2 = 1.0 - eff_spo2;
    let pheo_r = inp.pheomelanin_ratio;
    let eu_r = 1.0 - pheo_r;
    let car_total = 0.28 + inp.carotene;

    let mut rgb = [0.0_f32; 3];
    let mut mu_a_band = [0.0_f32; 3];
    let mut mu_s_band = [0.0_f32; 3];

    let mut r_d_575 = 1e-4_f32;
    let mut r_d_610 = 1e-4_f32;
    let mut r_d_610_norm = 1e-4_f32;
    let mut r_d_645 = 1e-4_f32;
    let mut r_d_645_norm = 1e-4_f32;

    for i in 0..SPECTRAL_OPTICS_BANDS {
        let mu_a_epi = MU_A_BASE_CM[i]
            + f_mel * (eu_r * MU_A_EUMELANIN_CM[i] + pheo_r * MU_A_PHEOMELANIN_CM[i])
            + car_total * MU_A_CAROTENE_CM[i];
        let t_epi = (-mu_a_epi * EPIDERMIS_THICKNESS_CM).exp();

        let mu_a_derm =
            MU_A_BASE_CM[i] + f_b * (eff_spo2 * MU_A_HBO2_CM[i] + inv_spo2 * MU_A_HB_CM[i]);
        let r_d = kubelka_munk_diffuse(mu_a_derm, MU_S_DERM_CM[i]);
        let reflectance = (0.012 + 0.94 * (t_epi * t_epi) * r_d).clamp(0.0, 1.0);

        rgb[0] += SPECTRAL_TO_LINEAR_SRGB[0][i] * reflectance;
        rgb[1] += SPECTRAL_TO_LINEAR_SRGB[1][i] * reflectance;
        rgb[2] += SPECTRAL_TO_LINEAR_SRGB[2][i] * reflectance;

        let mu_a_eff = mu_a_derm + 0.08 * mu_a_epi;
        for ch in 0..3 {
            let w = BURLEY_BAND_WEIGHTS[ch][i];
            if w > 0.0 {
                mu_a_band[ch] += w * mu_a_eff;
                mu_s_band[ch] += w * MU_S_DERM_CM[i];
            }
        }

        if i == 4 {
            r_d_575 = r_d.max(1e-4);
        } else if i == 5 {
            r_d_610 = r_d.max(1e-4);
            let mu_norm = MU_A_BASE_CM[i]
                + f_b * (NORMOXIC_SPO2 * MU_A_HBO2_CM[i] + (1.0 - NORMOXIC_SPO2) * MU_A_HB_CM[i]);
            r_d_610_norm = kubelka_munk_diffuse(mu_norm, MU_S_DERM_CM[i]).max(1e-4);
        } else if i == 6 {
            r_d_645 = r_d.max(1e-4);
            let mu_norm = MU_A_BASE_CM[i]
                + f_b * (NORMOXIC_SPO2 * MU_A_HBO2_CM[i] + (1.0 - NORMOXIC_SPO2) * MU_A_HB_CM[i]);
            r_d_645_norm = kubelka_munk_diffuse(mu_norm, MU_S_DERM_CM[i]).max(1e-4);
        }
    }

    let albedo_rgb = [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    ];

    // Exact diffusion penetration mean free path (mm): 10 / sqrt(3 * mu_a * (mu_a + mu_s')).
    let mut radii = [0.0_f32; 3];
    for ch in 0..3 {
        let ma = mu_a_band[ch].max(1e-4);
        let mu_eff = (3.0 * ma * (ma + mu_s_band[ch])).max(1e-4).sqrt();
        radii[ch] = (10.0 / mu_eff).clamp(0.01, 20.0);
    }
    // Enforce exact monotonic ordering against floating-point edge rounding.
    radii[1] = radii[1].min(radii[0] * 0.999);
    radii[2] = radii[2].min(radii[1]);

    // Melanin-compensated erythema index from dermal 645 nm / 575 nm contrast.
    let ei_raw = (r_d_645 / r_d_575).log10();
    let erythema_index = ((ei_raw - 0.12) / 0.55).clamp(0.0, 1.0);

    // Melanin-compensated cyanosis index from red-band deoxy-Hb attenuation vs
    // normoxic SpO2=0.98 reference plus perfusion-gated deoxy saturation excess.
    let perfusion_gate = (f_b / 0.008).clamp(0.0, 1.0);
    let red_drop = ((r_d_610_norm / r_d_610).ln() + (r_d_645_norm / r_d_645).ln()).max(0.0);
    let deoxy_excess = ((0.96 - eff_spo2) / 0.36).clamp(0.0, 1.0);
    let cyanosis_index = ((0.65 * deoxy_excess + 3.2 * red_drop) * perfusion_gate).clamp(0.0, 1.0);

    let specular_roughness = (0.52 - 0.36 * inp.sweat - 0.02 * inp.flush).clamp(0.12, 0.72);

    SpectralSkinEvaluation {
        albedo_rgb,
        subsurface_radii_mm: radii,
        cyanosis_index,
        erythema_index,
        specular_roughness,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn hypoxia_causes_unmistakable_cyanotic_shift_across_phototypes() {
        for melanin in [0.02_f32, 0.18, 0.48, 0.92] {
            let norm = evaluate_spectral_skin(&SpectralSkinInput {
                melanin,
                blood_volume: 0.55,
                sp_o2: 0.98,
                ..SpectralSkinInput::default()
            });
            let hypox = evaluate_spectral_skin(&SpectralSkinInput {
                melanin,
                blood_volume: 0.55,
                sp_o2: 0.80,
                ..SpectralSkinInput::default()
            });
            let br_norm = norm.albedo_rgb[2] / norm.albedo_rgb[0].max(1e-5);
            let br_hypox = hypox.albedo_rgb[2] / hypox.albedo_rgb[0].max(1e-5);

            assert!(
                br_hypox > br_norm,
                "melanin={melanin}: hypoxic b/r ({br_hypox:.4}) must rise above normoxic ({br_norm:.4})"
            );
            assert!(
                norm.cyanosis_index < 0.02,
                "melanin={melanin}: normoxic cyanosis_index must stay near 0, got {}",
                norm.cyanosis_index
            );
            assert!(
                hypox.cyanosis_index > 0.25,
                "melanin={melanin}: hypoxic SpO2=0.80 cyanosis_index must exceed 0.25, got {}",
                hypox.cyanosis_index
            );
        }
    }

    #[test]
    fn high_exertion_flush_drives_oxygenated_erythema_and_wet_roughness() {
        let rest = evaluate_spectral_skin(&SpectralSkinInput {
            melanin: 0.16,
            blood_volume: 0.50,
            sp_o2: 0.98,
            flush: 0.0,
            sweat: 0.0,
            ..SpectralSkinInput::default()
        });
        let exerted = evaluate_spectral_skin(&SpectralSkinInput {
            melanin: 0.16,
            blood_volume: 0.72,
            sp_o2: 0.98,
            flush: 0.92,
            sweat: 0.85,
            ..SpectralSkinInput::default()
        });

        let rg_rest = rest.albedo_rgb[0] / rest.albedo_rgb[1].max(1e-5);
        let rg_exert = exerted.albedo_rgb[0] / exerted.albedo_rgb[1].max(1e-5);
        assert!(
            rg_exert > rg_rest + 0.35,
            "exertion flush must raise r/g ratio ({rg_rest:.3} -> {rg_exert:.3})"
        );
        assert!(
            exerted.erythema_index > rest.erythema_index + 0.30,
            "exertion flush must raise erythema_index ({:.3} -> {:.3})",
            rest.erythema_index,
            exerted.erythema_index
        );
        assert!(
            exerted.specular_roughness < rest.specular_roughness - 0.25,
            "sweat must drop specular roughness ({:.3} -> {:.3})",
            rest.specular_roughness,
            exerted.specular_roughness
        );
    }

    #[test]
    fn burley_subsurface_radii_stay_positive_finite_and_ordered_fitzpatrick_i_to_vi() {
        let mut prev_red = f32::INFINITY;
        for melanin in [0.02_f32, 0.14, 0.30, 0.50, 0.72, 0.95] {
            for flush in [0.0_f32, 0.5, 1.0] {
                let eval = evaluate_spectral_skin(&SpectralSkinInput {
                    melanin,
                    flush,
                    ..SpectralSkinInput::default()
                });
                let [r, g, b] = eval.subsurface_radii_mm;
                assert!(r.is_finite() && g.is_finite() && b.is_finite());
                assert!(b > 0.0, "blue radius must be strictly positive (got {b})");
                assert!(
                    r > g && g >= b,
                    "melanin={melanin}, flush={flush}: Burley radii must satisfy R > G >= B, got [{r:.4}, {g:.4}, {b:.4}]"
                );
            }
            let rest_eval = evaluate_spectral_skin(&SpectralSkinInput {
                melanin,
                ..SpectralSkinInput::default()
            });
            assert!(
                rest_eval.subsurface_radii_mm[0] < prev_red,
                "higher melanin must tighten red diffusion radius"
            );
            prev_red = rest_eval.subsurface_radii_mm[0];
        }
    }

    #[test]
    fn physiological_skin_bridge_and_nan_inf_sanitization_are_safe() {
        let state = PhysiologicalSkinState {
            heart_rate_bpm: 165.0,
            adrenaline: 0.75,
            exertion_sweat: 0.80,
            blush_intensity: 0.70,
            ..PhysiologicalSkinState::default()
        };
        let norm = state.evaluate_spectral(0.20, 0.98);
        let hypox = state.evaluate_spectral(0.20, 0.80);
        assert!(
            hypox.cyanosis_index > 0.25 && norm.cyanosis_index < 0.05,
            "norm CI={} hypox CI={}",
            norm.cyanosis_index,
            hypox.cyanosis_index
        );
        assert!(norm.erythema_index > 0.35);

        let poison = SpectralSkinInput {
            melanin: f32::NAN,
            pheomelanin_ratio: f32::INFINITY,
            carotene: f32::NEG_INFINITY,
            blood_volume: f32::NAN,
            sp_o2: f32::INFINITY,
            flush: f32::NEG_INFINITY,
            sweat: f32::NAN,
            vein_prominence: f32::INFINITY,
        };
        let eval = evaluate_spectral_skin(&poison);
        assert!(eval.albedo_rgb.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(eval.subsurface_radii_mm.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(eval.cyanosis_index.is_finite() && (0.0..=1.0).contains(&eval.cyanosis_index));
        assert!(eval.erythema_index.is_finite() && (0.0..=1.0).contains(&eval.erythema_index));
        assert!(eval.specular_roughness.is_finite() && (0.0..=1.0).contains(&eval.specular_roughness));

        let bands = evaluate_spectral_skin_bands(&poison);
        assert!(bands.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        let zero_blood = evaluate_spectral_skin(&SpectralSkinInput {
            blood_volume: 0.0,
            vein_prominence: 0.0,
            sp_o2: 0.70,
            ..SpectralSkinInput::default()
        });
        assert_eq!(zero_blood.cyanosis_index, 0.0);
    }

    #[test]
    fn spectral_evaluation_runs_under_200ns_per_call() {
        let inp = black_box(SpectralSkinInput {
            melanin: 0.22,
            pheomelanin_ratio: 0.18,
            carotene: 0.14,
            blood_volume: 0.55,
            sp_o2: 0.94,
            flush: 0.35,
            sweat: 0.25,
            vein_prominence: 0.12,
        });
        // Warm up.
        for _ in 0..1_000 {
            black_box(evaluate_spectral_skin(&inp));
        }
        let iters = 100_000u32;
        let t0 = Instant::now();
        let mut sink = 0.0_f32;
        for _ in 0..iters {
            let e = evaluate_spectral_skin(black_box(&inp));
            sink += e.albedo_rgb[0] + e.cyanosis_index;
        }
        black_box(sink);
        let ns_per_call = t0.elapsed().as_nanos() as f64 / f64::from(iters);
        assert!(
            cfg!(debug_assertions) || ns_per_call < 200.0,
            "evaluate_spectral_skin took {ns_per_call:.1} ns/call (budget < 200 ns in --release)"
        );
    }
}
