// SPDX-License-Identifier: MPL-2.0

//! Neptune fluid wetness & compression-strain GPU bridge for cloth and skin optics.
//!
//! Provides:
//! - [`PackedClothStrainWetness`]: compact 8-byte GPU payload packing IEEE-754 `f16`
//!   compression strain + `u16` unorm wetness (`strain_wetness_u32`) alongside
//!   4x8-bit `snorm8` wrinkle tangent + bitangent handedness (`wrinkle_tangent_u8`)
//!   for zero-readback GPU transfer into `FABRIC_OPTICS_WGSL` and `PERSONA_SKIN_SSS_WGSL`.
//! - [`NeptuneFluidSample`] & [`NeptuneWetnessField`]: regional body wetness
//!   accumulation (rain, splash, submersion) and evaporation, plus skin sheen /
//!   sweat modulation over [`SkinComplexionParams`].

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use foreplay_core::console_symbolic_math::{f16_bits_to_f32, f32_to_f16_bits};
use serde::{Deserialize, Serialize};

use crate::skin_optics::SkinComplexionParams;

/// Maximum representable finite IEEE-754 binary16 magnitude.
const F16_MAX_FINITE: f32 = 65_504.0;

/// Canonical reference standing height in meters (`BodyMeasurements::default().height_cm * 0.01`).
const DEFAULT_CHARACTER_HEIGHT_M: f32 = 1.75;

/// Indices into [`NeptuneWetnessField::wetness_per_region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum NeptuneBodyRegion {
    /// Head, face, and neck (`[1.50 m, 1.75 m]`).
    Head = 0,
    /// Upper body / torso (`[0.90 m, 1.50 m]`).
    Torso = 1,
    /// Upper and lower legs (`[0.12 m, 0.90 m]`).
    Legs = 2,
    /// Ankles and feet (`[0.00 m, 0.12 m]`).
    Feet = 3,
}

impl NeptuneBodyRegion {
    /// All four regions in canonical `[Head, Torso, Legs, Feet]` order.
    pub const ALL: [Self; 4] = [Self::Head, Self::Torso, Self::Legs, Self::Feet];

    /// Zero-based index into [`NeptuneWetnessField::wetness_per_region`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Compact 8-byte GPU payload bridging cloth compression strain, Neptune fluid
/// wetness, and principal wrinkle tangent direction for zero-readback upload to
/// `FABRIC_OPTICS_WGSL` and `PERSONA_SKIN_SSS_WGSL`.
///
/// Layout:
/// - `strain_wetness_u32`: `pack_2x16(f16_bits(compression_strain), unorm16(wetness))`
///   - low 16 bits (`0..16`): IEEE-754 binary16 compression strain (WGSL `unpack2x16float(w).x`)
///   - high 16 bits (`16..32`): `u16` unorm wetness in `[0.0, 1.0]` (WGSL `unpack2x16unorm(w).y`)
/// - `wrinkle_tangent_u8`: `pack4x8snorm(vec4(tangent.xyz, sign))`
///   - bytes `0..=2`: quantized `snorm8` (`-127..=127`) unit wrinkle tangent `(x, y, z)`
///   - byte `3`: quantized `snorm8` bitangent/tangent handedness sign (`+1.0` / `-1.0`)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Pod, Zeroable, Serialize, Deserialize)]
pub struct PackedClothStrainWetness {
    /// Packed 2x16 word: low 16 bits = `f16` compression strain, high 16 bits = `u16` wetness.
    pub strain_wetness_u32: u32,
    /// Packed 4x8 `snorm8` word: `(tx, ty, tz, tangent_sign)` matching WGSL `unpack4x8snorm`.
    pub wrinkle_tangent_u8: u32,
}

const _: () = assert!(std::mem::size_of::<PackedClothStrainWetness>() == 8);
const _: () = assert!(std::mem::align_of::<PackedClothStrainWetness>() == 4);

impl PackedClothStrainWetness {
    /// Packs two `u16` lanes into a single `u32` (`low | (high << 16)`).
    #[inline]
    #[must_use]
    pub const fn pack_2x16(low: u16, high: u16) -> u32 {
        (low as u32) | ((high as u32) << 16)
    }

    /// Unpacks a `u32` into `(low, high)` 16-bit lanes.
    #[inline]
    #[must_use]
    pub const fn unpack_2x16(word: u32) -> (u16, u16) {
        ((word & 0xFFFF) as u16, (word >> 16) as u16)
    }

    /// Packs `compression_strain` (`f16`), `wetness` (`[0.0, 1.0]` -> `u16`),
    /// normalized `wrinkle_tangent` (`snorm8x3`), and `tangent_sign` (`snorm8`).
    #[must_use]
    pub fn pack(
        compression_strain: f32,
        wetness: f32,
        wrinkle_tangent: Vec3,
        tangent_sign: f32,
    ) -> Self {
        let strain_clean = if compression_strain.is_finite() && compression_strain != 0.0 {
            compression_strain.clamp(-F16_MAX_FINITE, F16_MAX_FINITE)
        } else {
            0.0
        };
        let strain_f16 = f32_to_f16_bits(strain_clean);
        let wetness_u16 = quantize_unorm16(wetness);
        let strain_wetness_u32 = Self::pack_2x16(strain_f16, wetness_u16);

        let unit_t = if wrinkle_tangent.is_finite() && wrinkle_tangent.length_squared() > 1e-12 {
            wrinkle_tangent.normalize()
        } else {
            Vec3::ZERO
        };
        let sign_clean = if tangent_sign.is_finite() {
            tangent_sign.clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let wrinkle_tangent_u8 = pack_snorm8x4([unit_t.x, unit_t.y, unit_t.z, sign_clean]);

        Self {
            strain_wetness_u32,
            wrinkle_tangent_u8,
        }
    }

    /// Packs strain, wetness, and wrinkle tangent with default `+1.0` bitangent handedness.
    #[must_use]
    pub fn from_strain_wetness_tangent(
        compression_strain: f32,
        wetness: f32,
        wrinkle_tangent: Vec3,
    ) -> Self {
        Self::pack(compression_strain, wetness, wrinkle_tangent, 1.0)
    }

    /// Decodes the `f16`-packed compression strain scalar.
    #[inline]
    #[must_use]
    pub fn compression_strain(&self) -> f32 {
        let (strain_bits, _) = Self::unpack_2x16(self.strain_wetness_u32);
        f16_bits_to_f32(strain_bits)
    }

    /// Decodes the `u16`-quantized wetness in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn wetness(&self) -> f32 {
        let (_, wet_bits) = Self::unpack_2x16(self.strain_wetness_u32);
        f32::from(wet_bits) / 65_535.0
    }

    /// Decodes the packed `snorm8x3` wrinkle tangent direction (normalized if non-zero).
    #[must_use]
    pub fn wrinkle_tangent(&self) -> Vec3 {
        let [x, y, z, _] = unpack_snorm8x4(self.wrinkle_tangent_u8);
        let v = Vec3::new(x, y, z);
        if v.length_squared() > 1e-8 {
            v.normalize()
        } else {
            Vec3::ZERO
        }
    }

    /// Decodes the 4th `snorm8` lane (tangent handedness / sign in `[-1.0, 1.0]`).
    #[inline]
    #[must_use]
    pub fn tangent_sign(&self) -> f32 {
        unpack_snorm8x4(self.wrinkle_tangent_u8)[3]
    }

    /// Unpacks `(compression_strain, wetness, wrinkle_tangent, tangent_sign)`.
    #[must_use]
    pub fn unpack(&self) -> (f32, f32, Vec3, f32) {
        (
            self.compression_strain(),
            self.wetness(),
            self.wrinkle_tangent(),
            self.tangent_sign(),
        )
    }
}

/// Batch-packs parallel per-vertex strain, wetness, and wrinkle tangent slices into
/// [`PackedClothStrainWetness`] entries for GPU upload.
#[must_use]
pub fn pack_cloth_strain_wetness_batch(
    strains: &[f32],
    wetnesses: &[f32],
    tangents: &[Vec3],
) -> Vec<PackedClothStrainWetness> {
    let count = strains.len().min(wetnesses.len()).min(tangents.len());
    let mut out = Vec::with_capacity(count);
    for ((&strain, &wetness), &tangent) in strains.iter().zip(wetnesses).zip(tangents) {
        out.push(PackedClothStrainWetness::from_strain_wetness_tangent(
            strain, wetness, tangent,
        ));
    }
    out
}

/// Instantaneous Neptune fluid / weather exposure sampled at a character's position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NeptuneFluidSample {
    /// Local Neptune water column depth in meters (`>= 0.0`).
    pub water_depth_m: f32,
    /// Atmospheric rainfall intensity in `[0.0, 1.0]`.
    pub rain_intensity: f32,
    /// Incoming fluid/wave splash velocity in meters per second (`>= 0.0`).
    pub splash_velocity: f32,
    /// Submersion height measured upward from the character's soles in meters (`>= 0.0`).
    pub submersion_height_m: f32,
}

/// Per-region body wetness state (`[Head, Torso, Legs, Feet]`) driven by Neptune
/// fluid samples and bridged to cloth & `PERSONA_SKIN_SSS_WGSL` optics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NeptuneWetnessField {
    /// Normalized wetness in `[0.0, 1.0]` for `[Head, Torso, Legs, Feet]`.
    pub wetness_per_region: [f32; 4],
}

impl NeptuneWetnessField {
    /// Creates a dry [`NeptuneWetnessField`] with all regions initialized to `0.0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            wetness_per_region: [0.0; 4],
        }
    }

    /// Creates a [`NeptuneWetnessField`] with clamped regional wetness values.
    #[must_use]
    pub fn from_regions(wetness_per_region: [f32; 4]) -> Self {
        Self {
            wetness_per_region: wetness_per_region.map(sanitize_unit),
        }
    }

    /// Returns the wetness for a specific [`NeptuneBodyRegion`].
    #[inline]
    #[must_use]
    pub fn region(&self, region: NeptuneBodyRegion) -> f32 {
        self.wetness_per_region[region.index()]
    }

    /// Returns the arithmetic mean wetness across all four body regions.
    #[must_use]
    pub fn mean_wetness(&self) -> f32 {
        let sum: f32 = self.wetness_per_region.iter().copied().sum();
        (sum * 0.25).clamp(0.0, 1.0)
    }

    /// Returns the peak wetness across all four body regions.
    #[must_use]
    pub fn max_wetness(&self) -> f32 {
        self.wetness_per_region
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0)
    }

    /// Evaluates the interpolated wetness at a body-local height `height_m` (meters above feet).
    #[must_use]
    pub fn wetness_at_height(&self, height_m: f32) -> f32 {
        let h = sanitize_nonneg(height_m);
        if h <= 0.12 {
            self.wetness_per_region[NeptuneBodyRegion::Feet.index()]
        } else if h <= 0.90 {
            let t = (h - 0.12) / (0.90 - 0.12);
            lerp_f32(
                self.wetness_per_region[NeptuneBodyRegion::Feet.index()],
                self.wetness_per_region[NeptuneBodyRegion::Legs.index()],
                t,
            )
        } else if h <= 1.50 {
            let t = (h - 0.90) / (1.50 - 0.90);
            lerp_f32(
                self.wetness_per_region[NeptuneBodyRegion::Legs.index()],
                self.wetness_per_region[NeptuneBodyRegion::Torso.index()],
                t,
            )
        } else {
            let t = ((h - 1.50) / (DEFAULT_CHARACTER_HEIGHT_M - 1.50)).clamp(0.0, 1.0);
            lerp_f32(
                self.wetness_per_region[NeptuneBodyRegion::Torso.index()],
                self.wetness_per_region[NeptuneBodyRegion::Head.index()],
                t,
            )
        }
    }

    /// Advances regional wetness over `dt` seconds from a [`NeptuneFluidSample`] and
    /// passive evaporation `drying_rate` (`1/s`).
    pub fn step_wetness(&mut self, sample: &NeptuneFluidSample, dt: f32, drying_rate: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let water_depth = sanitize_nonneg(sample.water_depth_m);
        let rain = sanitize_unit(sample.rain_intensity);
        let splash = sanitize_nonneg(sample.splash_velocity);
        let submersion_h = sanitize_nonneg(sample.submersion_height_m);
        let dry = sanitize_nonneg(drying_rate);

        // Vertical height bands (meters) for [Head, Torso, Legs, Feet] on a 1.75 m body.
        const REGION_BANDS: [(f32, f32); 4] = [
            (1.50, 1.75), // Head
            (0.90, 1.50), // Torso
            (0.12, 0.90), // Legs
            (0.00, 0.12), // Feet
        ];
        // Rain hits top regions hardest; splash hits lower regions hardest.
        const RAIN_EXPOSURE: [f32; 4] = [1.0, 0.85, 0.55, 0.40];
        const SPLASH_EXPOSURE: [f32; 4] = [0.22, 0.48, 0.82, 1.0];

        let depth_gain = 1.0 + 0.25 * water_depth.min(2.0);
        let splash_norm = (splash / 4.0).clamp(0.0, 1.0);
        let splash_reach_m = splash * 0.45 + water_depth.min(0.6) * 0.25;

        for (idx, w_slot) in self.wetness_per_region.iter_mut().enumerate() {
            let (band_min, band_max) = REGION_BANDS[idx];
            let submerge_frac = ((submersion_h - band_min) / (band_max - band_min)).clamp(0.0, 1.0);

            let mut w = sanitize_unit(*w_slot);

            // 1. Hydrostatic submersion soak toward `submerge_frac`.
            if submerge_frac > 0.0 && w < submerge_frac {
                let immersion_rate = 6.0 * depth_gain;
                w = submerge_frac - (submerge_frac - w) * (-immersion_rate * dt).exp();
            }

            // 2. Rain + splash spray wetting toward saturation `1.0`.
            let rain_rate = rain * RAIN_EXPOSURE[idx] * 0.50;
            let splash_reach_weight = if splash > 0.0 {
                let band_mid = 0.5 * (band_min + band_max);
                if splash_reach_m >= band_min {
                    ((splash_reach_m - band_min) / (band_mid - band_min).max(0.05)).clamp(0.15, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let splash_rate =
                splash_norm * SPLASH_EXPOSURE[idx] * splash_reach_weight * depth_gain * 0.85;
            let wet_gain_rate = rain_rate + splash_rate;
            if wet_gain_rate > 0.0 {
                w = 1.0 - (1.0 - w) * (-wet_gain_rate * dt).exp();
            }

            // 3. Evaporation of excess moisture above the submerged waterline.
            let dry_eff = dry * (1.0 - 0.85 * rain) * (1.0 - submerge_frac);
            if dry_eff > 0.0 && w > submerge_frac {
                let excess = w - submerge_frac;
                w = submerge_frac + excess * (-dry_eff * dt).exp();
            }

            *w_slot = w.clamp(0.0, 1.0);
        }
    }

    /// Computes effective exposed skin wetness weighted toward head & upper body
    /// for [`PERSONA_SKIN_SSS_WGSL`](crate::skin_optics::SkinWgslUniforms) shading.
    #[must_use]
    pub fn effective_skin_wetness(&self) -> f32 {
        const WEIGHTS: [f32; 4] = [0.50, 0.25, 0.15, 0.10];
        let mut weighted = 0.0_f32;
        for (w, &weight) in self.wetness_per_region.iter().zip(WEIGHTS.iter()) {
            weighted += sanitize_unit(*w) * weight;
        }
        weighted.clamp(0.0, 1.0)
    }

    /// Modulates [`SkinComplexionParams`] `sweat_amount` and `oil_sheen` specular lobe
    /// from the current regional wetness field while preserving pigment and SSS kernel weights.
    #[must_use]
    pub fn apply_to_skin(&self, skin: &SkinComplexionParams) -> SkinComplexionParams {
        let w = self.effective_skin_wetness();
        let base_sweat = sanitize_unit(skin.sweat_amount);
        let base_sheen = sanitize_unit(skin.oil_sheen);

        let modulated_sweat = (base_sweat + (1.0 - base_sweat) * w).clamp(0.0, 1.0);
        let modulated_sheen = (base_sheen + (1.0 - base_sheen) * (w * 0.45)).clamp(0.0, 1.0);

        SkinComplexionParams {
            sweat_amount: modulated_sweat,
            oil_sheen: modulated_sheen,
            ..*skin
        }
    }

    /// Packs a single cloth vertex's strain, regional Neptune wetness, and wrinkle tangent
    /// into a GPU-ready [`PackedClothStrainWetness`].
    #[must_use]
    pub fn pack_cloth_vertex(
        &self,
        compression_strain: f32,
        region: NeptuneBodyRegion,
        wrinkle_tangent: Vec3,
        tangent_sign: f32,
    ) -> PackedClothStrainWetness {
        PackedClothStrainWetness::pack(
            compression_strain,
            self.region(region),
            wrinkle_tangent,
            tangent_sign,
        )
    }
}

#[inline]
fn sanitize_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn quantize_unorm16(value: f32) -> u16 {
    (sanitize_unit(value) * 65_535.0).round() as u16
}

#[inline]
fn quantize_snorm8(value: f32) -> u8 {
    let clamped = if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let q = (clamped * 127.0).round() as i8;
    q.to_ne_bytes()[0]
}

#[inline]
fn dequantize_snorm8(byte: u8) -> f32 {
    let signed = i8::from_ne_bytes([byte]);
    (f32::from(signed) / 127.0).clamp(-1.0, 1.0)
}

#[inline]
fn pack_snorm8x4(v: [f32; 4]) -> u32 {
    u32::from_le_bytes([
        quantize_snorm8(v[0]),
        quantize_snorm8(v[1]),
        quantize_snorm8(v[2]),
        quantize_snorm8(v[3]),
    ])
}

#[inline]
fn unpack_snorm8x4(word: u32) -> [f32; 4] {
    let bytes = word.to_le_bytes();
    [
        dequantize_snorm8(bytes[0]),
        dequantize_snorm8(bytes[1]),
        dequantize_snorm8(bytes[2]),
        dequantize_snorm8(bytes[3]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_cloth_strain_wetness_round_trips_and_matches_pod_layout() {
        assert_eq!(std::mem::size_of::<PackedClothStrainWetness>(), 8);
        assert_eq!(std::mem::align_of::<PackedClothStrainWetness>(), 4);

        let samples = [
            (0.0_f32, 0.0_f32, Vec3::ZERO, 1.0_f32),
            (0.35, 0.72, Vec3::new(1.0, 0.0, 0.0), 1.0),
            (-0.42, 0.99, Vec3::new(0.6, -0.8, 0.0), -1.0),
            (1.25, 1.0, Vec3::new(0.3, 0.4, -0.866), 1.0),
            (
                0.005,
                0.125,
                Vec3::new(-0.5, 0.5, std::f32::consts::FRAC_1_SQRT_2),
                -1.0,
            ),
        ];

        for (strain, wetness, tangent, sign) in samples {
            let packed = PackedClothStrainWetness::pack(strain, wetness, tangent, sign);
            let bytes = bytemuck::bytes_of(&packed);
            assert_eq!(bytes.len(), 8);

            let (u_strain, u_wet, u_tangent, u_sign) = packed.unpack();
            assert!(
                (u_strain - strain).abs() <= 2e-3,
                "strain mismatch: got {u_strain}, expected {strain}"
            );
            assert!(
                (u_wet - wetness).abs() <= 1.0 / 65_535.0 + 1e-6,
                "wetness mismatch: got {u_wet}, expected {wetness}"
            );
            if tangent.length_squared() > 0.0 {
                let expected_dir = tangent.normalize();
                assert!(
                    (u_tangent - expected_dir).length() <= 0.02,
                    "tangent mismatch: got {u_tangent:?}, expected {expected_dir:?}"
                );
            } else {
                assert_eq!(u_tangent, Vec3::ZERO);
            }
            assert!((u_sign - sign).abs() <= 1e-5);
        }

        // Clamping and non-finite sanitization.
        let extreme =
            PackedClothStrainWetness::pack(f32::NAN, 2.5, Vec3::splat(f32::INFINITY), -3.0);
        assert_eq!(extreme.compression_strain(), 0.0);
        assert!((extreme.wetness() - 1.0).abs() < 1e-6);
        assert_eq!(extreme.wrinkle_tangent(), Vec3::ZERO);
        assert!((extreme.tangent_sign() + 1.0).abs() < 1e-5);

        // Batch packing matches element count of shortest slice.
        let batch = pack_cloth_strain_wetness_batch(
            &[0.1, 0.5, 0.9],
            &[0.2, 0.8],
            &[Vec3::X, Vec3::Y, Vec3::Z],
        );
        assert_eq!(batch.len(), 2);
        assert!((batch[1].wetness() - 0.8).abs() < 1e-4);
    }

    #[test]
    fn neptune_submersion_wets_by_height_and_dries_when_clear() {
        // 1. Shallow ankle/foot submersion wets Feet without soaking Head.
        let mut field = NeptuneWetnessField::new();
        let shallow_sample = NeptuneFluidSample {
            water_depth_m: 0.25,
            rain_intensity: 0.0,
            splash_velocity: 0.0,
            submersion_height_m: 0.14,
        };
        for _ in 0..20 {
            field.step_wetness(&shallow_sample, 0.05, 0.05);
        }
        assert!(
            field.region(NeptuneBodyRegion::Feet) > 0.95,
            "feet should be soaked at 0.14m submersion, got {}",
            field.region(NeptuneBodyRegion::Feet)
        );
        assert_eq!(
            field.region(NeptuneBodyRegion::Head),
            0.0,
            "head must stay dry during shallow wading"
        );
        assert_eq!(
            field.region(NeptuneBodyRegion::Torso),
            0.0,
            "torso must stay dry during shallow wading"
        );

        // 2. Full submersion saturates every region including Head.
        let deep_sample = NeptuneFluidSample {
            water_depth_m: 2.0,
            rain_intensity: 0.0,
            splash_velocity: 0.5,
            submersion_height_m: 1.80,
        };
        for _ in 0..30 {
            field.step_wetness(&deep_sample, 0.05, 0.05);
        }
        for region in NeptuneBodyRegion::ALL {
            assert!(
                field.region(region) > 0.98,
                "region {region:?} should approach 1.0 under full submersion, got {}",
                field.region(region)
            );
        }

        // 3. Exiting water and drying reduces wetness monotonically toward 0.0.
        let dry_sample = NeptuneFluidSample::default();
        let before_dry = field.mean_wetness();
        for _ in 0..40 {
            field.step_wetness(&dry_sample, 0.1, 0.8);
        }
        let after_dry = field.mean_wetness();
        assert!(
            after_dry < before_dry * 0.1 && after_dry < 0.08,
            "expected exponential drying: before={before_dry}, after={after_dry}"
        );
    }

    #[test]
    fn neptune_rain_wets_top_down_and_modulates_skin_sheen() {
        let mut field = NeptuneWetnessField::new();
        let dry_skin = SkinComplexionParams::default();

        // Dry field preserves skin complexion parameters verbatim.
        let dry_modulated = field.apply_to_skin(&dry_skin);
        assert_eq!(dry_modulated, dry_skin);

        // Heavy rain wets Head > Torso > Legs > Feet.
        let rain_sample = NeptuneFluidSample {
            water_depth_m: 0.0,
            rain_intensity: 0.9,
            splash_velocity: 0.0,
            submersion_height_m: 0.0,
        };
        for _ in 0..20 {
            field.step_wetness(&rain_sample, 0.1, 0.05);
        }
        assert!(field.region(NeptuneBodyRegion::Head) > field.region(NeptuneBodyRegion::Torso));
        assert!(field.region(NeptuneBodyRegion::Torso) > field.region(NeptuneBodyRegion::Legs));
        assert!(field.region(NeptuneBodyRegion::Legs) > field.region(NeptuneBodyRegion::Feet));

        // Wetness increases sweat_amount & oil_sheen while preserving melanin/flush/SSS.
        let wet_skin = field.apply_to_skin(&dry_skin);
        assert!(
            wet_skin.sweat_amount > dry_skin.sweat_amount + 0.3,
            "expected rain to increase skin sweat_amount: dry={}, wet={}",
            dry_skin.sweat_amount,
            wet_skin.sweat_amount
        );
        assert!(
            wet_skin.oil_sheen > dry_skin.oil_sheen,
            "expected rain to boost skin surface oil_sheen: dry={}, wet={}",
            dry_skin.oil_sheen,
            wet_skin.oil_sheen
        );
        assert_eq!(wet_skin.melanin, dry_skin.melanin);
        assert_eq!(wet_skin.hemoglobin_flush, dry_skin.hemoglobin_flush);
        assert_eq!(
            wet_skin.separable_sss_weights,
            dry_skin.separable_sss_weights
        );

        // Packing a cloth vertex from the field mirrors the region's wetness.
        let packed = field.pack_cloth_vertex(0.25, NeptuneBodyRegion::Head, Vec3::Y, 1.0);
        assert!((packed.wetness() - field.region(NeptuneBodyRegion::Head)).abs() < 1e-4);
    }
}
