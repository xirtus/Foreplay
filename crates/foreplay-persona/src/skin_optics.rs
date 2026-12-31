// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! 2-byte/vertex skin optics vertex packing and 16-byte aligned WGSL uniforms
//! for Separable Subsurface Scattering (SSS) in `foreplay-persona`.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::spectral_optics::{SpectralSkinEvaluation, SpectralSkinInput, evaluate_spectral_skin};

/// Compact 2-byte per-vertex skin optics attributes for GPU vertex streams.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SkinOpticsVertex {
    /// Quantized normalized subsurface scatter radius (`0..=255` -> `[0.0, 1.0]`).
    pub scatter_radius_u8: u8,
    /// Quantized normalized local skin thickness (`0..=255` -> `[0.0, 1.0]`).
    pub thickness_u8: u8,
}

fn quantize_unit_f32(value: f32) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Packs parallel normalized `radii` and `thicknesses` slices into 2-byte [`SkinOpticsVertex`] values.
pub fn pack_skin_optics_vertices(radii: &[f32], thicknesses: &[f32]) -> Vec<SkinOpticsVertex> {
    let count = radii.len().min(thicknesses.len());
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(SkinOpticsVertex {
            scatter_radius_u8: quantize_unit_f32(radii[i]),
            thickness_u8: quantize_unit_f32(thicknesses[i]),
        });
    }
    out
}

/// Unpacks a [`SkinOpticsVertex`] back into normalized `(scatter_radius, thickness)` floats in `[0.0, 1.0]`.
pub fn unpack_vertex(v: SkinOpticsVertex) -> (f32, f32) {
    (
        v.scatter_radius_u8 as f32 / 255.0,
        v.thickness_u8 as f32 / 255.0,
    )
}

/// High-level skin complexion and Separable SSS optical parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkinComplexionParams {
    /// Epidermal melanin concentration in `[0.0, 1.0]`.
    pub melanin: f32,
    /// Dermal hemoglobin flush intensity in `[0.0, 1.0]`.
    pub hemoglobin_flush: f32,
    /// World-space subsurface scatter radius in millimeters.
    pub scatter_radius_mm: f32,
    /// Micro-pore normal/roughness detail scale.
    pub pore_scale: f32,
    /// Sebum/oil specular lobe intensity in `[0.0, 1.0]`.
    pub oil_sheen: f32,
    /// Sweat wetness factor in `[0.0, 1.0]`.
    pub sweat_amount: f32,
    /// Freckle coverage density in `[0.0, 1.0]`.
    pub freckle_density: f32,
    /// Surface index of refraction (typically ~`1.4` for skin).
    pub ior: f32,
    /// 6-tap Separable SSS RGB kernel weights.
    pub separable_sss_weights: [Vec3; 6],
}

impl Default for SkinComplexionParams {
    fn default() -> Self {
        Self {
            melanin: 0.25,
            hemoglobin_flush: 0.3,
            scatter_radius_mm: 1.8,
            pore_scale: 1.0,
            oil_sheen: 0.22,
            sweat_amount: 0.0,
            freckle_density: 0.05,
            ior: 1.4,
            separable_sss_weights: [
                Vec3::new(0.233, 0.455, 0.649),
                Vec3::new(0.100, 0.336, 0.344),
                Vec3::new(0.118, 0.198, 0.000),
                Vec3::new(0.113, 0.007, 0.007),
                Vec3::new(0.358, 0.004, 0.000),
                Vec3::new(0.078, 0.000, 0.000),
            ],
        }
    }
}

impl SkinComplexionParams {
    /// Packs skin parameters into a 16-byte aligned [`SkinWgslUniforms`] GPU uniform block
    /// with legacy zero-padded `.w` lanes on `separable_sss_weights`.
    pub fn pack_wgsl_uniforms(&self) -> SkinWgslUniforms {
        let mut weights = [[0.0_f32; 4]; 6];
        for (dst, src) in weights.iter_mut().zip(self.separable_sss_weights.iter()) {
            *dst = [src.x, src.y, src.z, 0.0];
        }

        SkinWgslUniforms {
            pigment_scatter: [
                self.melanin,
                self.hemoglobin_flush,
                self.scatter_radius_mm,
                self.pore_scale,
            ],
            surface_optics: [
                self.oil_sheen,
                self.sweat_amount,
                self.freckle_density,
                self.ior,
            ],
            separable_sss_weights: weights,
        }
    }

    /// Evaluates the 8-band biophysical spectral skin model from this complexion's
    /// pigment, flush, and sweat parameters at arterial `oxygen_saturation` (`0..=1`).
    #[must_use]
    pub fn evaluate_spectral(&self, oxygen_saturation: f32) -> SpectralSkinEvaluation {
        let melanin = sanitize_unit(self.melanin);
        let flush = sanitize_unit(self.hemoglobin_flush);
        let sweat = sanitize_unit(self.sweat_amount);
        let sp_o2 = sanitize_positive(
            oxygen_saturation,
            PhysiologicalSkinState::DEFAULT_OXYGEN_SATURATION,
            0.0,
            1.0,
        );
        let blood_volume = (0.45 + 0.35 * flush).clamp(0.0, 1.0);
        evaluate_spectral_skin(&SpectralSkinInput {
            melanin,
            blood_volume,
            sp_o2,
            flush,
            sweat,
            ..SpectralSkinInput::default()
        })
    }

    /// Packs skin parameters alongside a live 8-band [`SpectralSkinEvaluation`] into
    /// the exact 128-byte [`SkinWgslUniforms`] uniform block (using the 6 `.w` lanes
    /// of `separable_sss_weights`).
    #[must_use]
    pub fn pack_wgsl_uniforms_with_spectral(
        &self,
        spectral: &SpectralSkinEvaluation,
    ) -> SkinWgslUniforms {
        self.pack_wgsl_uniforms().with_spectral_evaluation(spectral)
    }

    /// Evaluates the 8-band spectral skin model at `oxygen_saturation` and packs
    /// both baseline complexion and live spectral optics into [`SkinWgslUniforms`].
    #[must_use]
    pub fn to_wgsl_uniforms_spectral(&self, oxygen_saturation: f32) -> SkinWgslUniforms {
        let spectral = self.evaluate_spectral(oxygen_saturation);
        self.pack_wgsl_uniforms_with_spectral(&spectral)
    }
}

/// 16-byte aligned WGSL uniform block (`128` bytes exact) for skin shading and
/// Separable SSS passes.
///
/// The `.rgb` lanes of `separable_sss_weights` store the 6-tap Separable SSS kernel
/// weights, while the 6 `.w` lanes pack live 8-band [`SpectralSkinEvaluation`] optics
/// without changing the 128-byte GPU ABI (`0.0` = legacy fallback):
/// - `[0][3]` = `subsurface_radii_mm[0]` (R Burley MFP mm)
/// - `[1][3]` = `subsurface_radii_mm[1]` (G Burley MFP mm)
/// - `[2][3]` = `subsurface_radii_mm[2]` (B Burley MFP mm)
/// - `[3][3]` = `cyanosis_index` (`0..1`)
/// - `[4][3]` = `erythema_index` (`0..1`)
/// - `[5][3]` = `specular_roughness` (`0..1`)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SkinWgslUniforms {
    /// `[melanin, hemoglobin_flush, scatter_radius_mm, pore_scale]`.
    pub pigment_scatter: [f32; 4],
    /// `[oil_sheen, sweat_amount, freckle_density, ior]`.
    pub surface_optics: [f32; 4],
    /// 6-tap Separable SSS RGB kernel weights; `.w` lanes carry optional live
    /// 8-band spectral optics (`0.0` when legacy zero-padded).
    pub separable_sss_weights: [[f32; 4]; 6],
}

const _: () = assert!(std::mem::size_of::<SkinWgslUniforms>() == 128);
const _: () = assert!(std::mem::size_of::<SkinWgslUniforms>().is_multiple_of(16));

impl SkinWgslUniforms {
    /// Packs a live 8-band [`SpectralSkinEvaluation`] into the 6 `.w` padding lanes
    /// of `self.separable_sss_weights`, sanitizing non-finite values.
    pub fn pack_spectral_evaluation(&mut self, spectral: &SpectralSkinEvaluation) {
        self.separable_sss_weights[0][3] =
            sanitize_positive(spectral.subsurface_radii_mm[0], 0.0, 0.0, 20.0);
        self.separable_sss_weights[1][3] =
            sanitize_positive(spectral.subsurface_radii_mm[1], 0.0, 0.0, 20.0);
        self.separable_sss_weights[2][3] =
            sanitize_positive(spectral.subsurface_radii_mm[2], 0.0, 0.0, 20.0);
        self.separable_sss_weights[3][3] = sanitize_unit(spectral.cyanosis_index);
        self.separable_sss_weights[4][3] = sanitize_unit(spectral.erythema_index);
        self.separable_sss_weights[5][3] = sanitize_unit(spectral.specular_roughness);
    }

    /// Returns a copy with `spectral` packed into the 6 `.w` lanes of
    /// `separable_sss_weights`.
    #[must_use]
    pub fn with_spectral_evaluation(mut self, spectral: &SpectralSkinEvaluation) -> Self {
        self.pack_spectral_evaluation(spectral);
        self
    }

    /// Unpacks the Christensen-Burley diffuse penetration mean free paths `[R, G, B]`
    /// in millimeters from `separable_sss_weights[0..3][3]`.
    #[must_use]
    pub const fn spectral_burley_mfp_mm(&self) -> [f32; 3] {
        [
            self.separable_sss_weights[0][3],
            self.separable_sss_weights[1][3],
            self.separable_sss_weights[2][3],
        ]
    }

    /// Unpacks the melanin-compensated hypoxic cyanosis index (`0..=1`) from `[3][3]`.
    #[must_use]
    pub const fn spectral_cyanosis(&self) -> f32 {
        self.separable_sss_weights[3][3]
    }

    /// Unpacks the melanin-compensated dermal erythema index (`0..=1`) from `[4][3]`.
    #[must_use]
    pub const fn spectral_erythema(&self) -> f32 {
        self.separable_sss_weights[4][3]
    }

    /// Unpacks the sweat-modulated GGX specular roughness (`0..=1`) from `[5][3]`.
    #[must_use]
    pub const fn spectral_roughness(&self) -> f32 {
        self.separable_sss_weights[5][3]
    }

    /// Returns `true` when live 8-band spectral optics have been packed into `.w`.
    #[must_use]
    pub fn has_spectral_optics(&self) -> bool {
        self.separable_sss_weights[0][3] > 0.0 || self.separable_sss_weights[5][3] > 0.0
    }
}

#[inline]
fn sanitize_unit(value: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    value.clamp(0.0, 1.0)
}

#[inline]
fn sanitize_positive(value: f32, fallback: f32, min_v: f32, max_v: f32) -> f32 {
    if !value.is_finite() {
        return fallback;
    }
    value.clamp(min_v, max_v)
}

/// Real-time physiological state modulating dermal blood flow, sweating, facial
/// cavity occlusion, blinking tear-film dynamics, and pupillary response.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysiologicalSkinState {
    /// Cardiac pulse rate in beats per minute (typically `45.0..=220.0`).
    pub heart_rate_bpm: f32,
    /// Sympathetic adrenaline drive in `[0.0, 1.0]`.
    pub adrenaline: f32,
    /// Physical exertion sweat drive in `[0.0, 1.0]`.
    pub exertion_sweat: f32,
    /// Vasodilation / emotional cheek & neck blush intensity in `[0.0, 1.0]`.
    pub blush_intensity: f32,
    /// Jaw opening factor in `[0.0, 1.0]` driving oral-cavity AO darkening.
    pub oral_jaw_open: f32,
    /// Left eyelid closure fraction in `[0.0, 1.0]` (`0.0` = open, `1.0` = closed).
    pub eye_blink_left: f32,
    /// Right eyelid closure fraction in `[0.0, 1.0]` (`0.0` = open, `1.0` = closed).
    pub eye_blink_right: f32,
    /// Normalized pupil dilation in `[0.0, 1.0]` (`0.0` = constricted, `1.0` = dilated).
    pub pupil_dilation: f32,
}

impl Default for PhysiologicalSkinState {
    fn default() -> Self {
        Self {
            heart_rate_bpm: 68.0,
            adrenaline: 0.0,
            exertion_sweat: 0.0,
            blush_intensity: 0.0,
            oral_jaw_open: 0.0,
            eye_blink_left: 0.0,
            eye_blink_right: 0.0,
            pupil_dilation: 0.35,
        }
    }
}

impl PhysiologicalSkinState {
    /// Default normoxic arterial oxygen saturation (`SpO2 = 98%`).
    pub const DEFAULT_OXYGEN_SATURATION: f32 = 0.98;

    /// Returns the default normoxic arterial oxygen saturation (`0.98`).
    #[must_use]
    pub const fn default_oxygen_saturation() -> f32 {
        Self::DEFAULT_OXYGEN_SATURATION
    }

    /// What a living body ([`foreplay_skin::Vitals`]) looks like to this
    /// shader, which has one number for the whole skin. Eyes and jaw stay at
    /// their defaults, except that hard panting parts the lips.
    #[must_use]
    pub fn from_vitals(v: &foreplay_skin::Vitals) -> Self {
        use foreplay_skin::{SkinRegion, vitals::DRIP_G_M2};
        let motion = v.motion();
        Self {
            heart_rate_bpm: v.heart_bpm,
            exertion_sweat: v.skin.water[SkinRegion::Forehead] / DRIP_G_M2,
            blush_intensity: v.skin.flush[SkinRegion::Face],
            oral_jaw_open: 0.25 * motion.pant,
            ..Self::default()
        }
        .clamped()
    }

    /// Returns a sanitized copy with all normalized channels clamped to `[0.0, 1.0]`
    /// and `heart_rate_bpm` clamped to `[0.0, 260.0]`.
    #[must_use]
    pub fn clamped(&self) -> Self {
        Self {
            heart_rate_bpm: sanitize_positive(self.heart_rate_bpm, 68.0, 0.0, 260.0),
            adrenaline: sanitize_unit(self.adrenaline),
            exertion_sweat: sanitize_unit(self.exertion_sweat),
            blush_intensity: sanitize_unit(self.blush_intensity),
            oral_jaw_open: sanitize_unit(self.oral_jaw_open),
            eye_blink_left: sanitize_unit(self.eye_blink_left),
            eye_blink_right: sanitize_unit(self.eye_blink_right),
            pupil_dilation: sanitize_unit(self.pupil_dilation),
        }
    }

    /// Modulates a baseline [`SkinComplexionParams`] using cardiac pulse-oscillating
    /// `hemoglobin_flush`, exertion-driven `sweat_amount`, and sebum oil sheen,
    /// clamping normalized optical outputs to `[0.0, 1.0]`.
    #[must_use]
    pub fn modulate_complexion(
        &self,
        base: &SkinComplexionParams,
        time_s: f32,
    ) -> SkinComplexionParams {
        let state = self.clamped();
        let t = if time_s.is_finite() { time_s } else { 0.0 };

        let base_melanin = sanitize_unit(base.melanin);
        let base_flush = sanitize_unit(base.hemoglobin_flush);
        let base_oil = sanitize_unit(base.oil_sheen);
        let base_sweat = sanitize_unit(base.sweat_amount);
        let base_freckle = sanitize_unit(base.freckle_density);

        // Arterial PPG waveform (fundamental systolic wave + second-harmonic dicrotic notch).
        let freq_hz = state.heart_rate_bpm / 60.0;
        let pulse_01 = if freq_hz > 0.0 {
            let phase = TAU * freq_hz * t;
            (0.5 + 0.39 * phase.sin() + 0.11 * (2.0 * phase - 0.6).sin()).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let bpm_elevation = ((state.heart_rate_bpm - 60.0).max(0.0) / 140.0).clamp(0.0, 1.0);
        let pulse_amp = if freq_hz > 0.0 {
            0.04 + 0.06 * state.adrenaline + 0.04 * state.exertion_sweat + 0.04 * bpm_elevation
        } else {
            0.0
        };

        let flush_static = base_flush
            + state.blush_intensity * 0.45
            + state.exertion_sweat * 0.15
            + bpm_elevation * 0.12;
        let hemoglobin_flush = (flush_static + pulse_amp * pulse_01).clamp(0.0, 1.0);

        // Exertion sweat drives surface wetness monotonically alongside sympathetic adrenaline.
        let sweat_amount =
            (base_sweat + state.exertion_sweat * (1.0 - base_sweat) + state.adrenaline * 0.08)
                .clamp(0.0, 1.0);
        let oil_sheen =
            (base_oil + state.exertion_sweat * 0.20 + state.adrenaline * 0.05).clamp(0.0, 1.0);

        SkinComplexionParams {
            melanin: base_melanin,
            hemoglobin_flush,
            scatter_radius_mm: sanitize_positive(base.scatter_radius_mm, 1.8, 0.05, 20.0),
            pore_scale: sanitize_positive(base.pore_scale, 1.0, 0.05, 16.0),
            oil_sheen,
            sweat_amount,
            freckle_density: base_freckle,
            ior: sanitize_positive(base.ior, 1.4, 1.01, 2.5),
            separable_sss_weights: base.separable_sss_weights,
        }
    }

    /// Evaluates the 8-band biophysical spectral skin model directly from this
    /// physiological state, epidermal `melanin` (`0..=1`), and arterial `sp_o2` (`0..=1`).
    #[must_use]
    pub fn evaluate_spectral(&self, melanin: f32, sp_o2: f32) -> SpectralSkinEvaluation {
        evaluate_spectral_skin(&SpectralSkinInput::from_physiological_skin(
            self, melanin, sp_o2,
        ))
    }

    /// Builds a 128-byte [`SkinWgslUniforms`] block combining pulse-modulated
    /// [`SkinComplexionParams`] with live 8-band [`SpectralSkinEvaluation`] optics
    /// packed into the 6 `.w` lanes of `separable_sss_weights` at arterial
    /// `oxygen_saturation` (`0..=1`, e.g. `0.98` normoxic or `0.80` hypoxic).
    #[must_use]
    pub fn build_skin_wgsl_uniforms(
        &self,
        base: &SkinComplexionParams,
        time_s: f32,
        oxygen_saturation: f32,
    ) -> SkinWgslUniforms {
        let modulated = self.modulate_complexion(base, time_s);
        let sp_o2 = sanitize_positive(
            oxygen_saturation,
            Self::DEFAULT_OXYGEN_SATURATION,
            0.0,
            1.0,
        );
        let spectral = self.evaluate_spectral(modulated.melanin, sp_o2);
        modulated.pack_wgsl_uniforms_with_spectral(&spectral)
    }

    /// Convenience wrapper around [`Self::build_skin_wgsl_uniforms`] using the
    /// default normoxic arterial saturation (`SpO2 = 0.98`).
    #[must_use]
    pub fn to_wgsl_uniforms(&self, base: &SkinComplexionParams, time_s: f32) -> SkinWgslUniforms {
        self.build_skin_wgsl_uniforms(base, time_s, Self::DEFAULT_OXYGEN_SATURATION)
    }
}

/// Optional normalized UV rectangles (`[u_min, v_min, u_max, v_max]` in `[0, 1]`)
/// steering anatomical stubble, brow thickening, lip neutralization, and chest
/// shadow flattening inside [`PersonaSkinTextureGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaleTextureUvRegions {
    /// Jaw/chin/cheekbeard stubble zone (`[u_min, v_min, u_max, v_max]`).
    pub stubble_uv: [f32; 4],
    /// Upper-lip philtrum mustache zone.
    pub mustache_uv: [f32; 4],
    /// Left eyebrow UV rect.
    pub brow_left_uv: [f32; 4],
    /// Right eyebrow UV rect.
    pub brow_right_uv: [f32; 4],
    /// Lip region for lipstick/gloss neutralization.
    pub lip_uv: [f32; 4],
    /// Forehead/nose T-zone for realistic sebum/specular variation.
    pub t_zone_uv: [f32; 4],
    /// Optional anterior chest UV region to clear residual female bust/cleavage shading.
    pub chest_uv: Option<[f32; 4]>,
}

impl Default for MaleTextureUvRegions {
    fn default() -> Self {
        Self {
            stubble_uv: [0.22, 0.62, 0.78, 0.90],
            mustache_uv: [0.38, 0.56, 0.62, 0.65],
            brow_left_uv: [0.24, 0.28, 0.46, 0.36],
            brow_right_uv: [0.54, 0.28, 0.76, 0.36],
            lip_uv: [0.39, 0.64, 0.61, 0.73],
            t_zone_uv: [0.36, 0.16, 0.64, 0.58],
            chest_uv: None,
        }
    }
}

/// Parameters guiding clean-room male albedo modulation and 4-channel `SRMF`
/// (`Specular`, `Roughness`, `Micro-Cavity`, `Flush`) texture synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaleSkinSynthesisParams {
    /// Continuous sex spectrum in `[0.0, 1.0]` (`<= 0.5` leaves female/neutral shading untouched).
    pub sex_spectrum: f32,
    /// Chronological age in years (`0.0..=120.0`) affecting stubble graying and pore depth.
    pub age_years: f32,
    /// Jaw, chin, and upper-lip stubble follicle density in `[0.0, 1.0]`.
    pub stubble_density: f32,
    /// Eyebrow thickening and darkening weight in `[0.0, 1.0]`.
    pub brow_density: f32,
    /// Epidermal melanin pigment factor in `[0.0, 1.0]`.
    pub melanin: f32,
    /// Baseline dermal hemoglobin flush intensity in `[0.0, 1.0]`.
    pub hemoglobin_flush: f32,
    /// Epidermal pore/micro-cavity spatial frequency scale (`0.25..=4.0`).
    pub pore_scale: f32,
    /// T-zone sebum oil sheen in `[0.0, 1.0]`.
    pub oil_sheen: f32,
    /// Strength of makeup, lipstick, blush, and residual cleavage-shadow neutralization (`0.0..=1.0`).
    pub makeup_neutralize: f32,
    /// Deterministic seed for procedural pore and follicle synthesis.
    pub seed: u64,
}

impl Default for MaleSkinSynthesisParams {
    fn default() -> Self {
        Self {
            sex_spectrum: 0.92,
            age_years: 30.0,
            stubble_density: 0.55,
            brow_density: 0.50,
            melanin: 0.28,
            hemoglobin_flush: 0.26,
            pore_scale: 1.15,
            oil_sheen: 0.20,
            makeup_neutralize: 0.85,
            seed: 0x5EED_CAFE_1234_5678,
        }
    }
}

impl MaleSkinSynthesisParams {
    /// Derives calibrated male skin synthesis parameters from [`SkinComplexionParams`]
    /// and phenotype scalars (`sex_spectrum`, `age_years`).
    #[must_use]
    pub fn from_complexion_and_phenotype(
        skin: &SkinComplexionParams,
        sex_spectrum: f32,
        age_years: f32,
    ) -> Self {
        let sex = sanitize_unit(sex_spectrum);
        let male_k = ((sex - 0.5) / 0.5).clamp(0.0, 1.0);
        let age = sanitize_positive(age_years, 30.0, 0.0, 120.0);
        let maturity = ((age - 15.0) / 14.0).clamp(0.0, 1.0);
        Self {
            sex_spectrum: sex,
            age_years: age,
            stubble_density: (0.58 * male_k * maturity).clamp(0.0, 1.0),
            brow_density: (0.52 * male_k).clamp(0.0, 1.0),
            melanin: sanitize_unit(skin.melanin),
            hemoglobin_flush: sanitize_unit(skin.hemoglobin_flush),
            pore_scale: sanitize_positive(skin.pore_scale, 1.1, 0.25, 4.0),
            oil_sheen: sanitize_unit(skin.oil_sheen),
            makeup_neutralize: (0.90 * male_k).clamp(0.0, 1.0),
            seed: 0x5EED_CAFE_1234_5678,
        }
    }

    #[must_use]
    fn sanitized(&self) -> Self {
        Self {
            sex_spectrum: sanitize_unit(self.sex_spectrum),
            age_years: sanitize_positive(self.age_years, 30.0, 0.0, 120.0),
            stubble_density: sanitize_unit(self.stubble_density),
            brow_density: sanitize_unit(self.brow_density),
            melanin: sanitize_unit(self.melanin),
            hemoglobin_flush: sanitize_unit(self.hemoglobin_flush),
            pore_scale: sanitize_positive(self.pore_scale, 1.15, 0.25, 4.0),
            oil_sheen: sanitize_unit(self.oil_sheen),
            makeup_neutralize: sanitize_unit(self.makeup_neutralize),
            seed: self.seed,
        }
    }
}

/// Generated clean-room RGBA8 albedo and 4-channel linear `SRMF` texture overrides.
///
/// `srmf_rgba` channel layout:
/// - **R**: Specular (`F0` skin sebum scalar)
/// - **G**: Roughness (GGX microfacet roughness)
/// - **B**: Micro-Cavity (pore/follicle/crease AO; `255` = unoccluded)
/// - **A**: Flush (dermal hemoglobin vascular mask)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaSkinTextureOverrides {
    pub width: u32,
    pub height: u32,
    pub albedo_rgba: Vec<u8>,
    pub srmf_rgba: Vec<u8>,
}

/// Clean-room procedural skin texture synthesizer generating 4-channel `SRMF`
/// (`Specular`, `Roughness`, `Micro-Cavity`, `Flush`) textures and male
/// albedo/stubble/brow/makeup-neutralization overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PersonaSkinTextureGenerator;

impl PersonaSkinTextureGenerator {
    /// Generates a clean-room 4-channel RGBA8 linear `SRMF` texture
    /// (`[Specular, Roughness, Micro-Cavity, Flush]`).
    #[must_use]
    pub fn synthesize_srmf_texture(
        width: u32,
        height: u32,
        params: &MaleSkinSynthesisParams,
    ) -> Vec<u8> {
        Self::synthesize_srmf_texture_with_regions(
            width,
            height,
            params,
            &MaleTextureUvRegions::default(),
        )
    }

    /// Generates a clean-room 4-channel `SRMF` texture using explicit UV masks.
    #[must_use]
    pub fn synthesize_srmf_texture_with_regions(
        width: u32,
        height: u32,
        params: &MaleSkinSynthesisParams,
        regions: &MaleTextureUvRegions,
    ) -> Vec<u8> {
        if width == 0 || height == 0 {
            return Vec::new();
        }
        let p = params.sanitized();
        let male_k = smoothstep_unit((p.sex_spectrum - 0.5) / 0.5);
        let pixel_count = (width as usize).saturating_mul(height as usize);
        let mut srmf = vec![0u8; pixel_count.saturating_mul(4)];
        let inv_w = 1.0 / (width as f32);
        let inv_h = 1.0 / (height as f32);

        for y in 0..height {
            let v = (y as f32 + 0.5) * inv_h;
            for x in 0..width {
                let u = (x as f32 + 0.5) * inv_w;
                let (stubble_m, brow_m, lip_m, tzone_m, chest_m) =
                    evaluate_uv_masks(u, v, regions, p.seed);
                let stubble_hit = stubble_m
                    * p.stubble_density
                    * male_k
                    * follicle_stipple(u, v, 140.0 * p.pore_scale, p.seed);
                let brow_hit = brow_m
                    * p.brow_density
                    * male_k
                    * follicle_stipple(u, v, 110.0, p.seed ^ 0xA5A5);

                let px = eval_srmf_pixel(
                    u,
                    v,
                    &p,
                    male_k,
                    stubble_hit,
                    brow_hit,
                    lip_m,
                    tzone_m,
                    chest_m,
                );
                let base = ((y as usize) * (width as usize) + (x as usize)) * 4;
                srmf[base] = px[0];
                srmf[base + 1] = px[1];
                srmf[base + 2] = px[2];
                srmf[base + 3] = px[3];
            }
        }
        srmf
    }

    /// Synthesizes male-calibrated RGBA8 albedo and 4-channel `SRMF` overrides using
    /// default portrait UV regions. Pass `source_albedo_rgba = Some(...)` to neutralize
    /// residual female makeup/blush/chest shading while preserving skin detail, or `None`
    /// to synthesize clean-room base skin albedo from `params.melanin`.
    #[must_use]
    pub fn synthesize_male_albedo_and_srmf_overrides(
        source_albedo_rgba: Option<&[u8]>,
        width: u32,
        height: u32,
        params: &MaleSkinSynthesisParams,
    ) -> PersonaSkinTextureOverrides {
        Self::synthesize_male_albedo_and_srmf_overrides_with_regions(
            source_albedo_rgba,
            width,
            height,
            params,
            &MaleTextureUvRegions::default(),
        )
    }

    /// Synthesizes male-calibrated RGBA8 albedo and 4-channel `SRMF` overrides using
    /// caller-supplied anatomical UV regions.
    #[must_use]
    pub fn synthesize_male_albedo_and_srmf_overrides_with_regions(
        source_albedo_rgba: Option<&[u8]>,
        width: u32,
        height: u32,
        params: &MaleSkinSynthesisParams,
        regions: &MaleTextureUvRegions,
    ) -> PersonaSkinTextureOverrides {
        if width == 0 || height == 0 {
            return PersonaSkinTextureOverrides {
                width: 0,
                height: 0,
                albedo_rgba: Vec::new(),
                srmf_rgba: Vec::new(),
            };
        }
        let p = params.sanitized();
        let male_k = smoothstep_unit((p.sex_spectrum - 0.5) / 0.5);
        let pixel_count = (width as usize).saturating_mul(height as usize);
        let expected_bytes = pixel_count.saturating_mul(4);
        let valid_src = source_albedo_rgba.filter(|s| s.len() >= expected_bytes);

        let mut albedo_rgba = vec![255u8; expected_bytes];
        let mut srmf_rgba = vec![0u8; expected_bytes];
        let base_skin_rgb =
            melanin_to_skin_rgb(p.melanin, p.hemoglobin_flush * (1.0 - 0.25 * male_k));
        let gray_mix = ((p.age_years - 40.0) / 36.0).clamp(0.0, 0.85);
        let hair_dark_rgb = [
            lerp_f32(0.11 + 0.08 * (1.0 - p.melanin), 0.62, gray_mix),
            lerp_f32(0.085 + 0.07 * (1.0 - p.melanin), 0.61, gray_mix),
            lerp_f32(0.07 + 0.06 * (1.0 - p.melanin), 0.60, gray_mix),
        ];

        let inv_w = 1.0 / (width as f32);
        let inv_h = 1.0 / (height as f32);

        for y in 0..height {
            let v = (y as f32 + 0.5) * inv_h;
            for x in 0..width {
                let u = (x as f32 + 0.5) * inv_w;
                let base_idx = ((y as usize) * (width as usize) + (x as usize)) * 4;

                let (stubble_m, brow_m, lip_m, tzone_m, chest_m) =
                    evaluate_uv_masks(u, v, regions, p.seed);
                let pore_n = fbm2d(u * 28.0 * p.pore_scale, v * 28.0 * p.pore_scale, p.seed);
                let micro_n = value_noise2d(
                    u * 96.0 * p.pore_scale,
                    v * 96.0 * p.pore_scale,
                    p.seed ^ 0x51A7,
                );
                let stubble_stipple = follicle_stipple(u, v, 140.0 * p.pore_scale, p.seed);
                let brow_stipple = follicle_stipple(u, v, 110.0, p.seed ^ 0xA5A5);

                let stubble_cov =
                    (stubble_m * p.stubble_density * male_k * (0.28 + 0.72 * stubble_stipple))
                        .clamp(0.0, 0.90);
                let brow_cov = (brow_m * p.brow_density * male_k * (0.40 + 0.60 * brow_stipple))
                    .clamp(0.0, 0.92);

                let (mut r, mut g, mut b, a) = if let Some(src) = valid_src {
                    (
                        src[base_idx] as f32 / 255.0,
                        src[base_idx + 1] as f32 / 255.0,
                        src[base_idx + 2] as f32 / 255.0,
                        src[base_idx + 3],
                    )
                } else {
                    let tone_var = 0.94 + 0.08 * pore_n + 0.03 * (micro_n - 0.5);
                    (
                        (base_skin_rgb[0] * tone_var).clamp(0.0, 1.0),
                        (base_skin_rgb[1] * tone_var).clamp(0.0, 1.0),
                        (base_skin_rgb[2] * tone_var).clamp(0.0, 1.0),
                        255,
                    )
                };

                // Neutralize residual female blush, lipstick, eyeshadow, and chest cleavage shading.
                let neut_strength = (male_k * p.makeup_neutralize).clamp(0.0, 1.0);
                if neut_strength > 1e-4 {
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let redness_excess = (r - 0.5 * (g + b)).max(0.0);
                    let pink_cast = ((redness_excess - 0.11) / 0.24).clamp(0.0, 1.0);
                    let makeup_w = (neut_strength * (pink_cast.max(lip_m * 0.85))).clamp(0.0, 0.95);
                    let target_tone = [
                        (base_skin_rgb[0] * 0.35 + (luma * 1.12).clamp(0.0, 1.0) * 0.65)
                            .clamp(0.0, 1.0),
                        (base_skin_rgb[1] * 0.35 + (luma * 0.96).clamp(0.0, 1.0) * 0.65)
                            .clamp(0.0, 1.0),
                        (base_skin_rgb[2] * 0.35 + (luma * 0.83).clamp(0.0, 1.0) * 0.65)
                            .clamp(0.0, 1.0),
                    ];
                    r = lerp_f32(r, target_tone[0], makeup_w);
                    g = lerp_f32(g, target_tone[1], makeup_w);
                    b = lerp_f32(b, target_tone[2], makeup_w);

                    // Gently equalize over-dark residual cleavage/under-bust shadows in chest UV rect.
                    if chest_m > 1e-4 {
                        let lift_w = chest_m * neut_strength;
                        let target_chest_luma = luma.max(base_skin_rgb[0] * 0.78);
                        let scale = if luma > 1e-4 {
                            (lerp_f32(luma, target_chest_luma, 0.65 * lift_w) / luma)
                                .clamp(0.85, 1.45)
                        } else {
                            1.0
                        };
                        r = lerp_f32(r, (r * scale).clamp(0.0, 1.0), lift_w);
                        g = lerp_f32(g, (g * scale).clamp(0.0, 1.0), lift_w);
                        b = lerp_f32(b, (b * scale).clamp(0.0, 1.0), lift_w);
                    }
                }

                // Slight cooler/matte epidermal modulation on male skin (less pink-cosmetic sheen).
                if male_k > 1e-4 {
                    let skin_shift = 0.03 * male_k;
                    r = (r - 0.5 * skin_shift * (1.0 - p.hemoglobin_flush)).clamp(0.0, 1.0);
                    g = (g + 0.15 * skin_shift).clamp(0.0, 1.0);
                    b = (b + 0.10 * skin_shift).clamp(0.0, 1.0);
                }

                // Blend procedural stubble and fuller brow follicles.
                if stubble_cov > 1e-4 {
                    let w = stubble_cov * 0.78;
                    r = lerp_f32(r, hair_dark_rgb[0], w);
                    g = lerp_f32(g, hair_dark_rgb[1], w);
                    b = lerp_f32(b, hair_dark_rgb[2], w);
                }
                if brow_cov > 1e-4 {
                    let w = brow_cov * 0.85;
                    r = lerp_f32(r, hair_dark_rgb[0] * 0.90, w);
                    g = lerp_f32(g, hair_dark_rgb[1] * 0.90, w);
                    b = lerp_f32(b, hair_dark_rgb[2] * 0.90, w);
                }

                albedo_rgba[base_idx] = quantize_unit_f32(r);
                albedo_rgba[base_idx + 1] = quantize_unit_f32(g);
                albedo_rgba[base_idx + 2] = quantize_unit_f32(b);
                albedo_rgba[base_idx + 3] = a;

                let srmf_px = eval_srmf_pixel(
                    u,
                    v,
                    &p,
                    male_k,
                    stubble_cov,
                    brow_cov,
                    lip_m,
                    tzone_m,
                    chest_m,
                );
                srmf_rgba[base_idx] = srmf_px[0];
                srmf_rgba[base_idx + 1] = srmf_px[1];
                srmf_rgba[base_idx + 2] = srmf_px[2];
                srmf_rgba[base_idx + 3] = srmf_px[3];
            }
        }

        PersonaSkinTextureOverrides {
            width,
            height,
            albedo_rgba,
            srmf_rgba,
        }
    }
}

/// Top-level convenience wrapper around
/// [`PersonaSkinTextureGenerator::synthesize_male_albedo_and_srmf_overrides`].
#[must_use]
pub fn synthesize_male_albedo_and_srmf_overrides(
    source_albedo_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    params: &MaleSkinSynthesisParams,
) -> PersonaSkinTextureOverrides {
    PersonaSkinTextureGenerator::synthesize_male_albedo_and_srmf_overrides(
        source_albedo_rgba,
        width,
        height,
        params,
    )
}

#[inline]
fn smoothstep_unit(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
fn hash2d_01(ix: i32, iy: i32, seed: u64) -> f32 {
    let s = (seed as u32) ^ ((seed >> 32) as u32).rotate_left(13);
    let h =
        hash_u32((ix as u32).wrapping_mul(0x9E37_79B1) ^ (iy as u32).wrapping_mul(0x85EB_CA6B) ^ s);
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn value_noise2d(x: f32, y: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = smoothstep_unit(x - x.floor());
    let fy = smoothstep_unit(y - y.floor());
    let v00 = hash2d_01(ix, iy, seed);
    let v10 = hash2d_01(ix + 1, iy, seed);
    let v01 = hash2d_01(ix, iy + 1, seed);
    let v11 = hash2d_01(ix + 1, iy + 1, seed);
    lerp_f32(lerp_f32(v00, v10, fx), lerp_f32(v01, v11, fx), fy)
}

#[inline]
fn fbm2d(x: f32, y: f32, seed: u64) -> f32 {
    let n0 = value_noise2d(x, y, seed);
    let n1 = value_noise2d(x * 2.03 + 11.7, y * 2.03 + 4.3, seed ^ 0x1337);
    let n2 = value_noise2d(x * 4.11 + 2.9, y * 4.11 + 19.1, seed ^ 0xC0DE);
    0.58 * n0 + 0.28 * n1 + 0.14 * n2
}

#[inline]
fn follicle_stipple(u: f32, v: f32, freq: f32, seed: u64) -> f32 {
    let gx = (u * freq).floor() as i32;
    let gy = (v * freq).floor() as i32;
    let h = hash2d_01(gx, gy, seed ^ 0xF011_1C1E);
    // Concentrate follicle dots sparsely with organic micro-variation.
    let dot = smoothstep_unit((h - 0.36) / 0.48);
    let fine = value_noise2d(u * freq * 0.5, v * freq * 0.5, seed ^ 0xBEEF);
    (dot * (0.55 + 0.45 * fine)).clamp(0.0, 1.0)
}

#[inline]
fn soft_ellipse_mask(u: f32, v: f32, rect: [f32; 4], softness: f32) -> f32 {
    let cx = 0.5 * (rect[0] + rect[2]);
    let cy = 0.5 * (rect[1] + rect[3]);
    let rx = (0.5 * (rect[2] - rect[0])).max(1e-4);
    let ry = (0.5 * (rect[3] - rect[1])).max(1e-4);
    let dx = (u - cx) / rx;
    let dy = (v - cy) / ry;
    let dist = (dx * dx + dy * dy).sqrt();
    1.0 - smoothstep_unit((dist - (1.0 - softness)) / softness.max(1e-4))
}

#[inline]
fn evaluate_uv_masks(
    u: f32,
    v: f32,
    regions: &MaleTextureUvRegions,
    seed: u64,
) -> (f32, f32, f32, f32, f32) {
    let edge_jitter = (value_noise2d(u * 24.0, v * 24.0, seed ^ 0x7711) - 0.5) * 0.14;
    let jaw_m = soft_ellipse_mask(u, v, regions.stubble_uv, 0.38);
    let lip_m = soft_ellipse_mask(u, v, regions.lip_uv, 0.32);
    let must_m = soft_ellipse_mask(u, v, regions.mustache_uv, 0.40);
    // Keep inner mouth/lip center clear of beard stubble while allowing mustache above.
    let stubble_m = ((jaw_m + edge_jitter * jaw_m).clamp(0.0, 1.0) * (1.0 - 0.92 * lip_m))
        .max(must_m * 0.90)
        .clamp(0.0, 1.0);
    let brow_m = soft_ellipse_mask(u, v, regions.brow_left_uv, 0.42).max(soft_ellipse_mask(
        u,
        v,
        regions.brow_right_uv,
        0.42,
    ));
    let tzone_m = soft_ellipse_mask(u, v, regions.t_zone_uv, 0.55);
    let chest_m = regions
        .chest_uv
        .map_or(0.0, |r| soft_ellipse_mask(u, v, r, 0.40));
    (stubble_m, brow_m, lip_m, tzone_m, chest_m)
}

#[inline]
fn melanin_to_skin_rgb(melanin: f32, flush: f32) -> [f32; 3] {
    let m = melanin.clamp(0.0, 1.0);
    // Clean-room Fitzpatrick I..VI continuous epidermal ramp.
    let r_base = lerp_f32(0.86, 0.25, m.powf(0.88));
    let g_base = lerp_f32(0.71, 0.16, m.powf(0.95));
    let b_base = lerp_f32(0.60, 0.12, m.powf(1.02));
    let f = flush.clamp(0.0, 1.0) * 0.14;
    [
        (r_base + f * 0.55).clamp(0.0, 1.0),
        (g_base - f * 0.20).clamp(0.0, 1.0),
        (b_base - f * 0.15).clamp(0.0, 1.0),
    ]
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_srmf_pixel(
    u: f32,
    v: f32,
    p: &MaleSkinSynthesisParams,
    male_k: f32,
    stubble_cov: f32,
    brow_cov: f32,
    lip_m: f32,
    tzone_m: f32,
    chest_m: f32,
) -> [u8; 4] {
    let macro_n = fbm2d(
        u * 14.0 * p.pore_scale,
        v * 14.0 * p.pore_scale,
        p.seed ^ 0x4141,
    );
    let pore_n = fbm2d(
        u * 42.0 * p.pore_scale,
        v * 42.0 * p.pore_scale,
        p.seed ^ 0x9933,
    );
    let hair_cov = stubble_cov.max(brow_cov).clamp(0.0, 1.0);

    // R: Specular (dielectric skin sebum scalar centered ~0.46, raised in T-zone, muted by stubble).
    let specular = (0.43 + 0.18 * p.oil_sheen * (0.45 + 0.55 * tzone_m) + 0.05 * (macro_n - 0.5)
        - 0.14 * hair_cov
        - 0.04 * male_k * lip_m)
        .clamp(0.18, 0.85);

    // G: Roughness (matte male epidermal micro-roughness ~0.48..0.84; rougher on stubble/pores).
    let roughness = (0.56 - 0.14 * p.oil_sheen * (0.40 + 0.60 * tzone_m)
        + 0.08 * male_k
        + 0.10 * (pore_n - 0.5)
        + 0.22 * hair_cov
        + 0.06 * male_k * lip_m)
        .clamp(0.28, 0.94);

    // B: Micro-Cavity (pore & follicle micro-AO; `1.0` = open skin ridge, lower inside pits).
    let pore_depth = (0.14 + 0.12 * (p.pore_scale - 0.5).clamp(0.0, 2.0)) * (1.0 - pore_n).max(0.0);
    let micro_cavity = (1.0 - pore_depth - 0.26 * hair_cov).clamp(0.35, 1.0);

    // A: Flush (hemoglobin dermal tint, suppressed over hair/beard and neutralized makeup/chest zones).
    let neut_damp =
        (1.0 - 0.55 * male_k * p.makeup_neutralize * lip_m.max(chest_m)).clamp(0.15, 1.0);
    let flush = (p.hemoglobin_flush
        * (0.72 + 0.28 * (1.0 - tzone_m))
        * neut_damp
        * (1.0 - 0.65 * hair_cov)
        + 0.05 * (macro_n - 0.5))
        .clamp(0.0, 1.0);

    [
        quantize_unit_f32(specular),
        quantize_unit_f32(roughness),
        quantize_unit_f32(micro_cavity),
        quantize_unit_f32(flush),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_reaches_the_shader() {
        use foreplay_skin::{Drive, Physique, Surroundings, Vitals};
        let mut v = Vitals::new(Physique::default());
        let calm = PhysiologicalSkinState::from_vitals(&v);
        v.advance(900.0, &Drive::run(3.4), &Surroundings::at(27.0));
        let run = PhysiologicalSkinState::from_vitals(&v);
        assert!(run.heart_rate_bpm > calm.heart_rate_bpm + 60.0);
        assert!(calm.exertion_sweat < 0.05 && run.exertion_sweat > 0.4);
        assert!(calm.blush_intensity < 0.05 && run.blush_intensity > 0.6);
    }

    #[test]
    fn skin_optics_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<SkinOpticsVertex>(), 2);
        assert_eq!(std::mem::size_of::<SkinWgslUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<SkinWgslUniforms>(), 128);
    }

    #[test]
    fn pack_and_unpack_vertex_fidelity() {
        let radii = [0.0, 0.25, 0.5, 0.75, 1.0, -0.5, 1.5];
        let thicknesses = [1.0, 0.8, 0.4, 0.1, 0.0, 0.3, 2.0];
        let packed = pack_skin_optics_vertices(&radii, &thicknesses);
        assert_eq!(packed.len(), radii.len());

        let expected_radii = [0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 1.0];
        let expected_thick = [1.0, 0.8, 0.4, 0.1, 0.0, 0.3, 1.0];

        for (i, v) in packed.iter().enumerate() {
            let (r, t) = unpack_vertex(*v);
            assert!((r - expected_radii[i]).abs() <= 0.5 / 255.0 + 1e-6);
            assert!((t - expected_thick[i]).abs() <= 0.5 / 255.0 + 1e-6);
        }
    }

    #[test]
    fn pack_wgsl_uniforms_preserves_fields() {
        let params = SkinComplexionParams::default();
        let uniforms = params.pack_wgsl_uniforms();
        assert_eq!(uniforms.pigment_scatter[0], params.melanin);
        assert_eq!(uniforms.pigment_scatter[2], params.scatter_radius_mm);
        assert_eq!(uniforms.surface_optics[3], params.ior);
        for i in 0..6 {
            assert_eq!(
                uniforms.separable_sss_weights[i][0],
                params.separable_sss_weights[i].x
            );
            assert_eq!(
                uniforms.separable_sss_weights[i][1],
                params.separable_sss_weights[i].y
            );
            assert_eq!(
                uniforms.separable_sss_weights[i][2],
                params.separable_sss_weights[i].z
            );
            assert_eq!(uniforms.separable_sss_weights[i][3], 0.0);
        }
    }

    #[test]
    fn physiological_state_pulse_oscillation_clamping_and_sweat_modulation() {
        let base = SkinComplexionParams {
            melanin: 0.3,
            hemoglobin_flush: 0.25,
            oil_sheen: 0.2,
            sweat_amount: 0.0,
            freckle_density: 0.1,
            ..Default::default()
        };

        // 120 BPM = 2 Hz (period = 0.5s). Systolic peak near t = 0.125s, trough near t = 0.375s.
        let active = PhysiologicalSkinState {
            heart_rate_bpm: 120.0,
            adrenaline: 0.5,
            exertion_sweat: 0.0,
            blush_intensity: 0.2,
            oral_jaw_open: 0.3,
            eye_blink_left: 0.1,
            eye_blink_right: 0.1,
            pupil_dilation: 0.6,
        };
        let peak = active.modulate_complexion(&base, 0.125);
        let trough = active.modulate_complexion(&base, 0.375);
        let cycle_start = active.modulate_complexion(&base, 0.0);
        let cycle_repeat = active.modulate_complexion(&base, 0.5);

        assert!(
            peak.hemoglobin_flush > trough.hemoglobin_flush + 0.04,
            "hemoglobin_flush must oscillate between systolic peak ({}) and diastolic trough ({})",
            peak.hemoglobin_flush,
            trough.hemoglobin_flush
        );
        assert!(
            (cycle_start.hemoglobin_flush - cycle_repeat.hemoglobin_flush).abs() < 1e-5,
            "pulse oscillation must be periodic at 120 BPM (period = 0.5s)"
        );

        // Higher adrenaline increases pulse oscillation swing.
        let calm = PhysiologicalSkinState {
            adrenaline: 0.0,
            ..active
        };
        let calm_swing = calm.modulate_complexion(&base, 0.125).hemoglobin_flush
            - calm.modulate_complexion(&base, 0.375).hemoglobin_flush;
        let active_swing = peak.hemoglobin_flush - trough.hemoglobin_flush;
        assert!(
            active_swing > calm_swing,
            "adrenaline must amplify pulse flush swing ({active_swing} > {calm_swing})"
        );

        // Sweat modulation increases monotonically with exertion_sweat.
        let mut prev_sweat = -1.0_f32;
        for exertion in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let s = PhysiologicalSkinState {
                exertion_sweat: exertion,
                ..PhysiologicalSkinState::default()
            };
            let mod_p = s.modulate_complexion(&base, 0.1);
            assert!(mod_p.sweat_amount > prev_sweat);
            assert!((0.0..=1.0).contains(&mod_p.sweat_amount));
            prev_sweat = mod_p.sweat_amount;
        }
        assert!((prev_sweat - 1.0).abs() < 1e-6);

        // Extreme out-of-range and non-finite inputs clamp cleanly to [0, 1].
        let extreme_low = PhysiologicalSkinState {
            heart_rate_bpm: -50.0,
            adrenaline: -2.0,
            exertion_sweat: -1.5,
            blush_intensity: -3.0,
            oral_jaw_open: -0.5,
            eye_blink_left: -1.0,
            eye_blink_right: f32::NAN,
            pupil_dilation: f32::NEG_INFINITY,
        };
        let bad_base = SkinComplexionParams {
            melanin: -0.5,
            hemoglobin_flush: -1.0,
            oil_sheen: 2.5,
            sweat_amount: -0.8,
            freckle_density: 1.7,
            ..Default::default()
        };
        let clamped_low = extreme_low.modulate_complexion(&bad_base, f32::NAN);
        assert_eq!(clamped_low.melanin, 0.0);
        assert_eq!(clamped_low.hemoglobin_flush, 0.0);
        assert_eq!(clamped_low.sweat_amount, 0.0);
        assert_eq!(clamped_low.oil_sheen, 1.0);
        assert_eq!(clamped_low.freckle_density, 1.0);

        let extreme_high = PhysiologicalSkinState {
            heart_rate_bpm: 400.0,
            adrenaline: 3.0,
            exertion_sweat: 5.0,
            blush_intensity: 4.0,
            oral_jaw_open: 2.0,
            eye_blink_left: 2.0,
            eye_blink_right: 2.0,
            pupil_dilation: 2.0,
        };
        let high_base = SkinComplexionParams {
            melanin: 1.5,
            hemoglobin_flush: 0.9,
            oil_sheen: 2.5,
            sweat_amount: 1.2,
            freckle_density: 1.7,
            ..Default::default()
        };
        let clamped_high_from_bad = extreme_high.modulate_complexion(&bad_base, 0.125);
        assert!((0.0..=1.0).contains(&clamped_high_from_bad.hemoglobin_flush));
        let clamped_high = extreme_high.modulate_complexion(&high_base, 0.125);
        assert_eq!(clamped_high.melanin, 1.0);
        assert_eq!(clamped_high.hemoglobin_flush, 1.0);
        assert_eq!(clamped_high.sweat_amount, 1.0);
        assert_eq!(clamped_high.oil_sheen, 1.0);
        assert_eq!(clamped_high.freckle_density, 1.0);
    }

    #[test]
    fn male_albedo_and_srmf_synthesis_neutralizes_makeup_and_sculpts_stubble() {
        let w = 64_u32;
        let h = 64_u32;
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let u = (x as f32 + 0.5) / w as f32;
                let v = (y as f32 + 0.5) / h as f32;
                // Rosy red lipstick in lip zone, dark rosy cleavage shadow in chest band, warm skin elsewhere.
                if (0.40..=0.60).contains(&u) && (0.65..=0.72).contains(&v) {
                    src[idx] = 220;
                    src[idx + 1] = 60;
                    src[idx + 2] = 82;
                    src[idx + 3] = 255;
                } else {
                    src[idx] = 205;
                    src[idx + 1] = 162;
                    src[idx + 2] = 140;
                    src[idx + 3] = 255;
                }
            }
        }

        let params = MaleSkinSynthesisParams {
            sex_spectrum: 0.96,
            age_years: 32.0,
            stubble_density: 0.85,
            brow_density: 0.75,
            melanin: 0.25,
            hemoglobin_flush: 0.30,
            pore_scale: 1.2,
            oil_sheen: 0.35,
            makeup_neutralize: 1.0,
            seed: 42,
        };
        let ov_a = synthesize_male_albedo_and_srmf_overrides(Some(&src), w, h, &params);
        let ov_b = PersonaSkinTextureGenerator::synthesize_male_albedo_and_srmf_overrides(
            Some(&src),
            w,
            h,
            &params,
        );
        assert_eq!(ov_a, ov_b, "synthesis must be strictly deterministic");
        assert_eq!(ov_a.albedo_rgba.len(), (w * h * 4) as usize);
        assert_eq!(ov_a.srmf_rgba.len(), (w * h * 4) as usize);

        // Verify lipstick redness excess is sharply reduced in the lip zone.
        let lip_idx = ((44 * w + 32) * 4) as usize;
        let src_red_excess =
            src[lip_idx] as i32 - (src[lip_idx + 1] as i32 + src[lip_idx + 2] as i32) / 2;
        let out_red_excess = ov_a.albedo_rgba[lip_idx] as i32
            - (ov_a.albedo_rgba[lip_idx + 1] as i32 + ov_a.albedo_rgba[lip_idx + 2] as i32) / 2;
        assert!(
            out_red_excess < src_red_excess / 2,
            "lip makeup redness must be neutralized (src={src_red_excess}, out={out_red_excess})"
        );

        // Compare SRMF in stubble jaw region vs forehead T-zone:
        // stubble must have higher average roughness (G), lower cavity (B), and lower specular (R).
        let avg_srmf = |u0: u32, u1: u32, v0: u32, v1: u32| -> [f32; 4] {
            let mut sum = [0.0_f32; 4];
            let mut n = 0.0_f32;
            for y in v0..v1 {
                for x in u0..u1 {
                    let i = ((y * w + x) * 4) as usize;
                    for (c, slot) in sum.iter_mut().enumerate() {
                        *slot += ov_a.srmf_rgba[i + c] as f32;
                    }
                    n += 1.0;
                }
            }
            [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n]
        };
        let tzone = avg_srmf(26, 38, 12, 22);
        let jaw_stubble = avg_srmf(24, 40, 48, 56);
        assert!(
            jaw_stubble[1] > tzone[1],
            "stubble jaw roughness (G) must exceed T-zone ({} vs {})",
            jaw_stubble[1],
            tzone[1]
        );
        assert!(
            jaw_stubble[2] < tzone[2],
            "stubble jaw micro-cavity (B) must be deeper than T-zone ({} vs {})",
            jaw_stubble[2],
            tzone[2]
        );
        assert!(
            jaw_stubble[0] < tzone[0],
            "stubble jaw specular (R) must be lower than oily T-zone ({} vs {})",
            jaw_stubble[0],
            tzone[0]
        );

        // Clean-room `None` synthesis works without source albedo, and zero size returns empty safely.
        let fresh = synthesize_male_albedo_and_srmf_overrides(None, 16, 16, &params);
        assert_eq!(fresh.albedo_rgba.len(), 16 * 16 * 4);
        assert_eq!(fresh.srmf_rgba.len(), 16 * 16 * 4);
        assert!(
            fresh.albedo_rgba.chunks_exact(4).all(|px| px[3] == 255),
            "synthesized albedo alpha must be opaque"
        );
        let empty = synthesize_male_albedo_and_srmf_overrides(None, 0, 16, &params);
        assert!(empty.albedo_rgba.is_empty() && empty.srmf_rgba.is_empty());

        // Chest UV shadow equalization lifts darkened female cleavage pixels on male builds.
        let mut chest_src = vec![200u8; 16 * 16 * 4];
        for y in 4..12 {
            for x in 6..10 {
                let i = ((y * 16 + x) * 4) as usize;
                chest_src[i] = 110;
                chest_src[i + 1] = 75;
                chest_src[i + 2] = 70;
                chest_src[i + 3] = 255;
            }
        }
        let regions = MaleTextureUvRegions {
            chest_uv: Some([0.2, 0.2, 0.8, 0.8]),
            ..Default::default()
        };
        let chest_ov =
            PersonaSkinTextureGenerator::synthesize_male_albedo_and_srmf_overrides_with_regions(
                Some(&chest_src),
                16,
                16,
                &params,
                &regions,
            );
        let center_i = ((8 * 16 + 8) * 4) as usize;
        assert!(
            chest_ov.albedo_rgba[center_i] > chest_src[center_i] + 15,
            "residual dark chest shadow must be lifted on male builds ({} -> {})",
            chest_src[center_i],
            chest_ov.albedo_rgba[center_i]
        );
    }

    #[test]
    fn spectral_wgsl_uniforms_pack_128_bytes_normoxic_hypoxic_and_exerted() {
        assert_eq!(std::mem::size_of::<SkinWgslUniforms>(), 128);
        assert_eq!(std::mem::size_of::<SkinWgslUniforms>() % 16, 0);

        let base = SkinComplexionParams {
            melanin: 0.22,
            hemoglobin_flush: 0.25,
            sweat_amount: 0.0,
            ..Default::default()
        };

        // Legacy pack keeps all `.w` lanes zeroed.
        let legacy = base.pack_wgsl_uniforms();
        assert!(!legacy.has_spectral_optics());
        assert_eq!(legacy.spectral_burley_mfp_mm(), [0.0, 0.0, 0.0]);
        assert_eq!(legacy.spectral_cyanosis(), 0.0);
        assert_eq!(legacy.spectral_erythema(), 0.0);
        assert_eq!(legacy.spectral_roughness(), 0.0);

        // Resting normoxic vs hypoxic (SpO2 = 0.80).
        let rest = PhysiologicalSkinState::default();
        let normoxic = rest.to_wgsl_uniforms(&base, 0.25);
        let hypoxic = rest.build_skin_wgsl_uniforms(&base, 0.25, 0.80);

        assert!(normoxic.has_spectral_optics());
        assert!(hypoxic.has_spectral_optics());

        for (label, u) in [("normoxic", normoxic), ("hypoxic", hypoxic)] {
            let mfp = u.spectral_burley_mfp_mm();
            assert!(
                mfp.iter().all(|v| v.is_finite()),
                "{label} Burley MFP must be finite: {mfp:?}"
            );
            assert!(
                mfp[0] > mfp[1] && mfp[1] >= mfp[2] && mfp[2] > 0.0,
                "{label} Burley MFP must satisfy R > G >= B > 0, got {mfp:?}"
            );
            assert!(u.spectral_cyanosis().is_finite());
            assert!((0.0..=1.0).contains(&u.spectral_cyanosis()));
            assert!(u.spectral_erythema().is_finite());
            assert!((0.0..=1.0).contains(&u.spectral_erythema()));
            assert!(u.spectral_roughness().is_finite());
            assert!((0.0..=1.0).contains(&u.spectral_roughness()));
            // RGB separable SSS weights must remain preserved alongside packed `.w`.
            for i in 0..6 {
                assert_eq!(
                    u.separable_sss_weights[i][0],
                    base.separable_sss_weights[i].x
                );
                assert_eq!(
                    u.separable_sss_weights[i][1],
                    base.separable_sss_weights[i].y
                );
                assert_eq!(
                    u.separable_sss_weights[i][2],
                    base.separable_sss_weights[i].z
                );
            }
        }

        assert!(
            hypoxic.spectral_cyanosis() > normoxic.spectral_cyanosis() + 0.25,
            "hypoxic cyanosis ({}) must rise sharply above normoxic ({})",
            hypoxic.spectral_cyanosis(),
            normoxic.spectral_cyanosis()
        );
        assert_ne!(
            hypoxic.spectral_burley_mfp_mm(),
            normoxic.spectral_burley_mfp_mm(),
            "hypoxia must alter spectral Burley mean free paths"
        );

        // Resting vs exerted (sweat + blush + elevated HR).
        let exerted_state = PhysiologicalSkinState {
            heart_rate_bpm: 165.0,
            adrenaline: 0.70,
            exertion_sweat: 0.85,
            blush_intensity: 0.75,
            ..Default::default()
        };
        let exerted = exerted_state.to_wgsl_uniforms(&base, 0.25);
        let exerted_mfp = exerted.spectral_burley_mfp_mm();
        assert!(
            exerted_mfp[0] > exerted_mfp[1] && exerted_mfp[1] >= exerted_mfp[2] && exerted_mfp[2] > 0.0,
            "exerted Burley MFP must satisfy R > G >= B > 0, got {exerted_mfp:?}"
        );
        assert!(
            exerted.spectral_roughness() < normoxic.spectral_roughness() - 0.15,
            "exertion sweat must drop specular roughness ({} < {})",
            exerted.spectral_roughness(),
            normoxic.spectral_roughness()
        );
        assert!(
            exerted.spectral_erythema() > normoxic.spectral_erythema(),
            "exertion blush/perfusion must raise erythema ({} > {})",
            exerted.spectral_erythema(),
            normoxic.spectral_erythema()
        );
    }
}
