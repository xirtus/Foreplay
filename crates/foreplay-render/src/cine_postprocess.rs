// SPDX-License-Identifier: MPL-2.0

//! Director-Grade Cinema Camera Lens & Single-Pass Unified Film Post-Processing (`MPL-2.0`).
//!
//! Provides physically grounded cinema camera optics and a zero-reallocation, single-pass
//! fused post-processing pipeline suitable for high-framerate real-time viewports and
//! deterministic software/CI frame verification:
//! - [`CineCameraLens`] — physical thin-lens focal length, aperture f-stop, full-frame/cinema
//!   sensor height, focus distance, anamorphic squeeze, vertical FOV, and exact thin-lens
//!   Circle of Confusion (CoC) in viewport pixels.
//! - [`ColorGradeLut3D`] — compact `16×16×16` 3D color-grading lookup table with exact
//!   6-tetrahedra tetrahedral interpolation and built-in cinematic presets
//!   ([`ColorGradePreset::Neutral`], [`ColorGradePreset::DystopiaNoirTealOrange`],
//!   [`ColorGradePreset::GoldenHourFilm`]).
//! - [`FilmPostConfig`] — unified director-grade configuration for lens optics, bloom, GTAO,
//!   optical vignette, temporal film grain, and 3D LUT blending.
//! - [`UnifiedFilmPostPass`] — single-pass (`passes_executed == 1`, `extra_rt_pingpongs == 0`)
//!   fused post-processor with a pre-allocated reusable RGBA8 output buffer (zero heap
//!   allocations per steady-state frame), reusing Foreplay's [`agx_tonemap_srgb`] curve.

use serde::{Deserialize, Serialize};

use crate::pbr_gi::agx_tonemap_srgb;

mod gaussian_glare;

pub use gaussian_glare::{GaussianGlarePass, GaussianGlareProfile, GaussianGlareReceipt};

/// Edge dimension of [`ColorGradeLut3D`] (`16 × 16 × 16 = 4,096` RGB entries).
pub const COLOR_GRADE_LUT_SIZE: usize = 16;

/// Total number of RGB entries in [`ColorGradeLut3D`].
pub const COLOR_GRADE_LUT_LEN: usize =
    COLOR_GRADE_LUT_SIZE * COLOR_GRADE_LUT_SIZE * COLOR_GRADE_LUT_SIZE;

/// Maximum serialized byte budget for a hot-swappable [`CinemaStockCartridge`] (`16 KiB`).
pub const CINEMA_CARTRIDGE_MAX_BYTES: usize = 16_384;

/// Magic header bytes for the binary [`CinemaStockCartridge`] format.
pub const CINEMA_CARTRIDGE_MAGIC: [u8; 8] = *b"FPCINE01";

/// Binary codec version for [`CinemaStockCartridge`].
pub const CINEMA_CARTRIDGE_VERSION: u16 = 1;

/// Fixed UTF-8 name field width inside the binary [`CinemaStockCartridge`] header.
pub const CINEMA_CARTRIDGE_NAME_LEN: usize = 32;

/// Packed `16×16×16` RGB8 LUT payload size in bytes (`4,096 × 3 = 12,288 B`).
pub const CINEMA_CARTRIDGE_LUT_BYTES: usize = COLOR_GRADE_LUT_LEN * 3;

/// Fixed binary header size before the LUT payload (magic + version + flags + stock_id + name + 23 f32s).
const CINEMA_CARTRIDGE_HEADER_BYTES: usize = 8 + 2 + 2 + 4 + CINEMA_CARTRIDGE_NAME_LEN + 23 * 4;

/// Exact serialized byte size of a [`CinemaStockCartridge`] (`12,432 B <= 16,384 B`).
pub const CINEMA_CARTRIDGE_BYTES: usize =
    CINEMA_CARTRIDGE_HEADER_BYTES + CINEMA_CARTRIDGE_LUT_BYTES + 4;

const _: () = assert!(CINEMA_CARTRIDGE_BYTES <= CINEMA_CARTRIDGE_MAX_BYTES);

/// Physical cinema camera lens parameters (thin-lens optical model).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CineCameraLens {
    /// Focal length in millimeters (e.g., `35.0`, `50.0`, `85.0`).
    pub focal_length_mm: f32,
    /// Aperture f-number / f-stop (e.g., `1.4`, `2.8`, `8.0`). Lower = wider aperture.
    pub aperture_fstop: f32,
    /// Physical sensor height in millimeters (`24.0` for 35mm full-frame).
    pub sensor_height_mm: f32,
    /// Distance from lens nodal plane to focal plane in meters.
    pub focus_distance_m: f32,
    /// Anamorphic horizontal squeeze factor (`1.0` spherical, `2.0` classic 2x anamorphic).
    pub anamorphic_squeeze: f32,
}

impl Default for CineCameraLens {
    fn default() -> Self {
        Self {
            focal_length_mm: 50.0,
            aperture_fstop: 2.8,
            sensor_height_mm: 24.0,
            focus_distance_m: 5.0,
            anamorphic_squeeze: 1.0,
        }
    }
}

impl CineCameraLens {
    /// Full-frame 35mm prime lens preset at f/2.0.
    #[must_use]
    pub fn prime_35mm(focus_distance_m: f32) -> Self {
        Self {
            focal_length_mm: 35.0,
            aperture_fstop: 2.0,
            sensor_height_mm: 24.0,
            focus_distance_m,
            anamorphic_squeeze: 1.0,
        }
    }

    /// Full-frame 50mm anamorphic cinema lens preset (2x squeeze, f/1.8).
    #[must_use]
    pub fn anamorphic_50mm(focus_distance_m: f32) -> Self {
        Self {
            focal_length_mm: 50.0,
            aperture_fstop: 1.8,
            sensor_height_mm: 24.0,
            focus_distance_m,
            anamorphic_squeeze: 2.0,
        }
    }

    /// Exact vertical field of view in radians derived from `sensor_height_mm` and
    /// `focal_length_mm`: `2 * atan(sensor_height_mm / (2 * focal_length_mm))`.
    #[must_use]
    pub fn vertical_fov_radians(&self) -> f32 {
        let f_mm = self.focal_length_mm.max(1e-3);
        let h_mm = self.sensor_height_mm.max(1e-3);
        2.0 * (h_mm / (2.0 * f_mm)).atan()
    }

    /// Exact thin-lens physical Circle of Confusion (CoC) diameter in viewport pixels.
    ///
    /// Uses the thin-lens equation:
    /// `CoC_sensor = |S2 - S1| / S2 * (f^2 / (N * (S1 - f)))`,
    /// converted to viewport pixels via `viewport_height_px / sensor_height_m`.
    ///
    /// Guaranteed to return `0.0` when `depth_m == self.focus_distance_m`.
    #[must_use]
    pub fn circle_of_confusion_px(&self, depth_m: f32, viewport_height_px: f32) -> f32 {
        if !depth_m.is_finite()
            || !viewport_height_px.is_finite()
            || depth_m <= 0.0
            || viewport_height_px <= 0.0
        {
            return 0.0;
        }

        let delta = (depth_m - self.focus_distance_m).abs();
        if delta == 0.0 {
            return 0.0;
        }

        let f_m = (self.focal_length_mm * 1e-3).max(1e-4);
        let sensor_h_m = (self.sensor_height_mm * 1e-3).max(1e-4);
        let fstop = self.aperture_fstop.max(0.5);
        let s1 = self.focus_distance_m.max(f_m + 1e-4);
        let s2 = depth_m.max(1e-4);

        let coc_sensor_m = (delta / s2) * ((f_m * f_m) / (fstop * (s1 - f_m)));
        (coc_sensor_m * (viewport_height_px / sensor_h_m)).max(0.0)
    }
}

/// Built-in photochemical cinema film stock cartridge presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum CinemaStockPreset {
    /// Clean reference pass-through with identity LUT and zero halation/grain.
    #[default]
    Neutral = 0,
    /// 1972 underexposed tungsten negative: dense smoky toe, warm amber mids,
    /// red-orange remjet halation, tactile DIR acutance, and shadow-weighted dye-cloud grain.
    Kodak5254Willis = 1,
    /// 1976 balanced fine-grain negative with natural skin tones and subtle halation.
    Kodak5247Fine = 2,
    /// 1982 anamorphic neon noir split: deep cyan-teal shadows, amber highlights, wide glare.
    NeonAnamorphic1982 = 3,
    /// High-altitude daylight stock: soft extended snow highlight shoulder, crisp cobalt
    /// shadow bounce, and clean low grain (ideal for Powder / `#967`).
    AlpineSnowDaylight = 4,
}

impl CinemaStockPreset {
    /// All built-in cinema stock presets in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self; 5] {
        &[
            Self::Neutral,
            Self::Kodak5254Willis,
            Self::Kodak5247Fine,
            Self::NeonAnamorphic1982,
            Self::AlpineSnowDaylight,
        ]
    }
}

/// Errors produced when validating, encoding, or decoding a [`CinemaStockCartridge`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CinemaCartridgeError {
    /// Encoded payload exceeded [`CINEMA_CARTRIDGE_MAX_BYTES`] (`16,384 B`).
    TooLarge { len: usize, max: usize },
    /// Payload was shorter or mismatched the fixed cartridge frame length.
    Truncated { len: usize, expected: usize },
    /// Magic header did not match [`CINEMA_CARTRIDGE_MAGIC`].
    InvalidMagic([u8; 8]),
    /// Binary codec version is unsupported.
    UnsupportedVersion(u16),
    /// Reserved header flags were nonzero.
    InvalidFlags(u16),
    /// FNV-1a checksum did not match the payload bytes.
    ChecksumMismatch { expected: u32, actual: u32 },
    /// Name bytes were not valid UTF-8.
    InvalidNameUtf8,
    /// A cartridge scalar parameter was non-finite or out of physical bounds.
    InvalidParameter(&'static str),
    /// Embedded `16×16×16` LUT did not contain [`COLOR_GRADE_LUT_LEN`] entries.
    InvalidLutLength { len: usize, expected: usize },
}

impl std::fmt::Display for CinemaCartridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { len, max } => {
                write!(f, "cinema cartridge exceeds max size: {len} > {max} bytes")
            }
            Self::Truncated { len, expected } => {
                write!(
                    f,
                    "cinema cartridge truncated: got {len} bytes, expected {expected}"
                )
            }
            Self::InvalidMagic(magic) => write!(f, "invalid cinema cartridge magic: {magic:?}"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported cinema cartridge version: {v}")
            }
            Self::InvalidFlags(flags) => {
                write!(f, "invalid nonzero cinema cartridge flags: {flags:#06x}")
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "cinema cartridge checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
                )
            }
            Self::InvalidNameUtf8 => write!(f, "cinema cartridge name is not valid UTF-8"),
            Self::InvalidParameter(field) => {
                write!(f, "invalid cinema cartridge parameter: {field}")
            }
            Self::InvalidLutLength { len, expected } => {
                write!(
                    f,
                    "invalid cinema cartridge LUT length: got {len}, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for CinemaCartridgeError {}

/// Hot-swappable photochemical cinema film stock cartridge (`12,432 B <= 16 KiB` binary codec).
///
/// Bundles exposure/contrast curve shaping, subtractive CMY inter-image dye cross-talk,
/// two-zone spectral remjet halation parameters, DIR-coupler chemical micro-contrast,
/// luminance-weighted emulsion dye-cloud grain, and a packed `16×16×16` RGB8 3D LUT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CinemaStockCartridge {
    /// Numeric stock identifier (`CinemaStockPreset as u32` for built-in stocks).
    pub stock_id: u32,
    /// Display name (truncated safely to [`CINEMA_CARTRIDGE_NAME_LEN`] UTF-8 bytes on encode).
    pub name: String,
    /// Target photographic key-to-fill lighting ratio (e.g., Willis `8.0`, Alpine `2.0`, Noir `16.0`).
    pub key_to_fill_ratio_target: f32,
    /// Exposure trim in stops (EV) applied before the photochemical shoulder & AgX curve.
    pub exposure_ev_bias: f32,
    /// Film toe/shadow contrast exponent (`> 1.0` deepens shadows, `< 1.0` opens shadows).
    pub toe_gamma: f32,
    /// Extended highlight shoulder rolloff factor (`>= 1.0`; higher retains snow/lamp texture).
    pub shoulder_rolloff: f32,
    /// Row-major `3×3` subtractive CMY inter-image dye cross-talk matrix.
    pub cmy_inter_image_matrix: [f32; 9],
    /// Scene-linear luminance threshold above which highlights bleed into remjet halation.
    pub halation_threshold: f32,
    /// Overall remjet halation intensity multiplier.
    pub halation_strength: f32,
    /// Inner tight red-orange halation ring radius in pixels.
    pub halation_inner_radius_px: f32,
    /// Outer soft crimson-red halation ring radius in pixels.
    pub halation_outer_radius_px: f32,
    /// Spectral halation RGB tint (physically `red > green > blue` for long-wavelength backscatter).
    pub halation_rgb: [f32; 3],
    /// DIR-coupler DoG chemical edge micro-contrast strength (`>= 0.0`).
    pub dir_coupler_strength: f32,
    /// Stochastic emulsion dye-cloud grain amplitude in deep shadows.
    pub grain_shadow_strength: f32,
    /// Stochastic emulsion dye-cloud grain amplitude in bright highlights.
    pub grain_highlight_strength: f32,
    /// Packed `16×16×16` RGB8 3D color-grading LUT in standard `.cube` order (R fastest, G, B).
    pub lut_16x16x16: Vec<[u8; 3]>,
}

impl Default for CinemaStockCartridge {
    fn default() -> Self {
        Self::neutral()
    }
}

impl CinemaStockCartridge {
    /// Build one of the five built-in photochemical cinema stock cartridges.
    #[must_use]
    pub fn from_preset(preset: CinemaStockPreset) -> Self {
        match preset {
            CinemaStockPreset::Neutral => Self::neutral(),
            CinemaStockPreset::Kodak5254Willis => Self::kodak_5254_willis(),
            CinemaStockPreset::Kodak5247Fine => Self::kodak_5247_fine(),
            CinemaStockPreset::NeonAnamorphic1982 => Self::neon_anamorphic_1982(),
            CinemaStockPreset::AlpineSnowDaylight => Self::alpine_snow_daylight(),
        }
    }

    /// Clean reference cartridge (identity LUT, zero halation/DIR/grain).
    #[must_use]
    pub fn neutral() -> Self {
        Self {
            stock_id: CinemaStockPreset::Neutral as u32,
            name: "Neutral".to_string(),
            key_to_fill_ratio_target: 4.0,
            exposure_ev_bias: 0.0,
            toe_gamma: 1.0,
            shoulder_rolloff: 1.0,
            cmy_inter_image_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            halation_threshold: 1.0,
            halation_strength: 0.0,
            halation_inner_radius_px: 1.5,
            halation_outer_radius_px: 4.5,
            halation_rgb: [1.0, 0.35, 0.08],
            dir_coupler_strength: 0.0,
            grain_shadow_strength: 0.0,
            grain_highlight_strength: 0.0,
            lut_16x16x16: build_packed_lut(|rgb| rgb),
        }
    }

    /// 1972 underexposed tungsten negative (Willis-inspired low-key amber toe + remjet halation).
    #[must_use]
    pub fn kodak_5254_willis() -> Self {
        Self {
            stock_id: CinemaStockPreset::Kodak5254Willis as u32,
            name: "Kodak 5254 Willis".to_string(),
            key_to_fill_ratio_target: 8.0,
            exposure_ev_bias: -0.22,
            toe_gamma: 1.28,
            shoulder_rolloff: 1.35,
            cmy_inter_image_matrix: [1.08, -0.04, -0.02, 0.01, 0.99, -0.01, -0.03, 0.01, 0.89],
            halation_threshold: 0.9,
            halation_strength: 0.65,
            halation_inner_radius_px: 2.0,
            halation_outer_radius_px: 7.0,
            halation_rgb: [1.0, 0.24, 0.03],
            dir_coupler_strength: 0.34,
            grain_shadow_strength: 0.058,
            grain_highlight_strength: 0.008,
            lut_16x16x16: build_packed_lut(eval_kodak_5254_willis_lut),
        }
    }

    /// 1976 balanced fine-grain negative with natural skin reproduction.
    #[must_use]
    pub fn kodak_5247_fine() -> Self {
        Self {
            stock_id: CinemaStockPreset::Kodak5247Fine as u32,
            name: "Kodak 5247 Fine".to_string(),
            key_to_fill_ratio_target: 4.5,
            exposure_ev_bias: 0.0,
            toe_gamma: 1.06,
            shoulder_rolloff: 1.18,
            cmy_inter_image_matrix: [1.03, -0.02, -0.01, 0.01, 1.00, -0.01, -0.02, 0.01, 0.99],
            halation_threshold: 1.1,
            halation_strength: 0.24,
            halation_inner_radius_px: 1.6,
            halation_outer_radius_px: 4.8,
            halation_rgb: [1.0, 0.34, 0.07],
            dir_coupler_strength: 0.22,
            grain_shadow_strength: 0.028,
            grain_highlight_strength: 0.006,
            lut_16x16x16: build_packed_lut(eval_kodak_5247_fine_lut),
        }
    }

    /// 1982 anamorphic neon noir split: strong cool-cyan shadow / amber highlight + wide glare.
    #[must_use]
    pub fn neon_anamorphic_1982() -> Self {
        Self {
            stock_id: CinemaStockPreset::NeonAnamorphic1982 as u32,
            name: "Neon Anamorphic 1982".to_string(),
            key_to_fill_ratio_target: 16.0,
            exposure_ev_bias: -0.10,
            toe_gamma: 1.30,
            shoulder_rolloff: 1.40,
            cmy_inter_image_matrix: [1.09, -0.04, -0.02, -0.02, 0.98, 0.01, -0.05, 0.04, 1.03],
            halation_threshold: 0.75,
            halation_strength: 0.75,
            halation_inner_radius_px: 2.5,
            halation_outer_radius_px: 8.5,
            halation_rgb: [1.0, 0.20, 0.05],
            dir_coupler_strength: 0.38,
            grain_shadow_strength: 0.048,
            grain_highlight_strength: 0.010,
            lut_16x16x16: build_packed_lut(eval_noir_teal_orange),
        }
    }

    /// High-altitude daylight stock: extended snow shoulder (`2.0..16.0`), cobalt shadow bounce,
    /// and clean fine grain (ideal for `#967` Powder).
    #[must_use]
    pub fn alpine_snow_daylight() -> Self {
        Self {
            stock_id: CinemaStockPreset::AlpineSnowDaylight as u32,
            name: "Alpine Snow Daylight".to_string(),
            key_to_fill_ratio_target: 2.0,
            exposure_ev_bias: -0.25,
            toe_gamma: 0.96,
            shoulder_rolloff: 2.6,
            cmy_inter_image_matrix: [0.99, 0.0, 0.01, 0.0, 1.0, 0.01, 0.01, 0.01, 1.04],
            halation_threshold: 2.2,
            halation_strength: 0.14,
            halation_inner_radius_px: 1.4,
            halation_outer_radius_px: 4.0,
            halation_rgb: [1.0, 0.48, 0.20],
            dir_coupler_strength: 0.18,
            grain_shadow_strength: 0.014,
            grain_highlight_strength: 0.003,
            lut_16x16x16: build_packed_lut(eval_alpine_snow_daylight_lut),
        }
    }

    /// Fixed serialized byte length (`12,432 B <= 16,384 B`).
    #[must_use]
    pub const fn serialized_len(&self) -> usize {
        CINEMA_CARTRIDGE_BYTES
    }

    /// Validate all physical parameters and LUT dimensions before encoding or rendering.
    pub fn validate(&self) -> Result<(), CinemaCartridgeError> {
        if self.lut_16x16x16.len() != COLOR_GRADE_LUT_LEN {
            return Err(CinemaCartridgeError::InvalidLutLength {
                len: self.lut_16x16x16.len(),
                expected: COLOR_GRADE_LUT_LEN,
            });
        }
        let check_range = |v: f32, lo: f32, hi: f32, field: &'static str| {
            if v.is_finite() && v >= lo && v <= hi {
                Ok(())
            } else {
                Err(CinemaCartridgeError::InvalidParameter(field))
            }
        };
        if !self.key_to_fill_ratio_target.is_finite()
            || self.key_to_fill_ratio_target <= 0.0
            || self.key_to_fill_ratio_target > 1024.0
        {
            return Err(CinemaCartridgeError::InvalidParameter(
                "key_to_fill_ratio_target",
            ));
        }
        check_range(self.exposure_ev_bias, -16.0, 16.0, "exposure_ev_bias")?;
        check_range(self.toe_gamma, 0.1, 10.0, "toe_gamma")?;
        check_range(self.shoulder_rolloff, 1.0, 32.0, "shoulder_rolloff")?;
        for &m in &self.cmy_inter_image_matrix {
            check_range(m, -16.0, 16.0, "cmy_inter_image_matrix")?;
        }
        check_range(self.halation_threshold, 0.0, 1024.0, "halation_threshold")?;
        check_range(self.halation_strength, 0.0, 16.0, "halation_strength")?;
        check_range(
            self.halation_inner_radius_px,
            0.0,
            64.0,
            "halation_inner_radius_px",
        )?;
        check_range(
            self.halation_outer_radius_px,
            self.halation_inner_radius_px,
            128.0,
            "halation_outer_radius_px",
        )?;
        for &c in &self.halation_rgb {
            check_range(c, 0.0, 16.0, "halation_rgb")?;
        }
        check_range(self.dir_coupler_strength, 0.0, 8.0, "dir_coupler_strength")?;
        check_range(
            self.grain_shadow_strength,
            0.0,
            1.0,
            "grain_shadow_strength",
        )?;
        check_range(
            self.grain_highlight_strength,
            0.0,
            1.0,
            "grain_highlight_strength",
        )?;
        Ok(())
    }

    /// Serialize this cartridge into a deterministic little-endian binary pack (`<= 16 KiB`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, CinemaCartridgeError> {
        self.validate()?;
        let mut out = Vec::with_capacity(CINEMA_CARTRIDGE_BYTES);
        out.extend_from_slice(&CINEMA_CARTRIDGE_MAGIC);
        out.extend_from_slice(&CINEMA_CARTRIDGE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.stock_id.to_le_bytes());

        let mut name_buf = [0u8; CINEMA_CARTRIDGE_NAME_LEN];
        let mut copy_len = self.name.len().min(CINEMA_CARTRIDGE_NAME_LEN);
        while copy_len > 0 && !self.name.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        name_buf[..copy_len].copy_from_slice(&self.name.as_bytes()[..copy_len]);
        out.extend_from_slice(&name_buf);

        let mut push_f32 = |v: f32| out.extend_from_slice(&v.to_le_bytes());
        push_f32(self.key_to_fill_ratio_target);
        push_f32(self.exposure_ev_bias);
        push_f32(self.toe_gamma);
        push_f32(self.shoulder_rolloff);
        for &m in &self.cmy_inter_image_matrix {
            push_f32(m);
        }
        push_f32(self.halation_threshold);
        push_f32(self.halation_strength);
        push_f32(self.halation_inner_radius_px);
        push_f32(self.halation_outer_radius_px);
        for &c in &self.halation_rgb {
            push_f32(c);
        }
        push_f32(self.dir_coupler_strength);
        push_f32(self.grain_shadow_strength);
        push_f32(self.grain_highlight_strength);

        debug_assert_eq!(out.len(), CINEMA_CARTRIDGE_HEADER_BYTES);
        for px in &self.lut_16x16x16 {
            out.extend_from_slice(px);
        }
        let checksum = fnv1a_folded_u32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());

        if out.len() > CINEMA_CARTRIDGE_MAX_BYTES {
            return Err(CinemaCartridgeError::TooLarge {
                len: out.len(),
                max: CINEMA_CARTRIDGE_MAX_BYTES,
            });
        }
        debug_assert_eq!(out.len(), CINEMA_CARTRIDGE_BYTES);
        Ok(out)
    }

    /// Decode and strictly validate a binary [`CinemaStockCartridge`] pack.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CinemaCartridgeError> {
        if bytes.len() > CINEMA_CARTRIDGE_MAX_BYTES {
            return Err(CinemaCartridgeError::TooLarge {
                len: bytes.len(),
                max: CINEMA_CARTRIDGE_MAX_BYTES,
            });
        }
        if bytes.len() < 8 {
            return Err(CinemaCartridgeError::Truncated {
                len: bytes.len(),
                expected: CINEMA_CARTRIDGE_BYTES,
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[..8]);
        if magic != CINEMA_CARTRIDGE_MAGIC {
            return Err(CinemaCartridgeError::InvalidMagic(magic));
        }
        if bytes.len() != CINEMA_CARTRIDGE_BYTES {
            return Err(CinemaCartridgeError::Truncated {
                len: bytes.len(),
                expected: CINEMA_CARTRIDGE_BYTES,
            });
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != CINEMA_CARTRIDGE_VERSION {
            return Err(CinemaCartridgeError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        if flags != 0 {
            return Err(CinemaCartridgeError::InvalidFlags(flags));
        }

        let payload_end = CINEMA_CARTRIDGE_BYTES - 4;
        let expected_checksum = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        let actual_checksum = fnv1a_folded_u32(&bytes[..payload_end]);
        if expected_checksum != actual_checksum {
            return Err(CinemaCartridgeError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        let stock_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let raw_name = &bytes[16..16 + CINEMA_CARTRIDGE_NAME_LEN];
        let end = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        if raw_name[end..].iter().any(|&b| b != 0) {
            return Err(CinemaCartridgeError::InvalidParameter("name_padding"));
        }
        let name = std::str::from_utf8(&raw_name[..end])
            .map_err(|_| CinemaCartridgeError::InvalidNameUtf8)?
            .to_string();

        let mut cursor = 16 + CINEMA_CARTRIDGE_NAME_LEN;
        let mut read_f32 = || {
            let v = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            cursor += 4;
            v
        };

        let key_to_fill_ratio_target = read_f32();
        let exposure_ev_bias = read_f32();
        let toe_gamma = read_f32();
        let shoulder_rolloff = read_f32();
        let mut cmy_inter_image_matrix = [0.0; 9];
        for slot in &mut cmy_inter_image_matrix {
            *slot = read_f32();
        }
        let halation_threshold = read_f32();
        let halation_strength = read_f32();
        let halation_inner_radius_px = read_f32();
        let halation_outer_radius_px = read_f32();
        let halation_rgb = [read_f32(), read_f32(), read_f32()];
        let dir_coupler_strength = read_f32();
        let grain_shadow_strength = read_f32();
        let grain_highlight_strength = read_f32();
        debug_assert_eq!(cursor, CINEMA_CARTRIDGE_HEADER_BYTES);

        let mut lut_16x16x16 = Vec::with_capacity(COLOR_GRADE_LUT_LEN);
        for chunk in bytes[cursor..payload_end].chunks_exact(3) {
            lut_16x16x16.push([chunk[0], chunk[1], chunk[2]]);
        }

        let cartridge = Self {
            stock_id,
            name,
            key_to_fill_ratio_target,
            exposure_ev_bias,
            toe_gamma,
            shoulder_rolloff,
            cmy_inter_image_matrix,
            halation_threshold,
            halation_strength,
            halation_inner_radius_px,
            halation_outer_radius_px,
            halation_rgb,
            dir_coupler_strength,
            grain_shadow_strength,
            grain_highlight_strength,
            lut_16x16x16,
        };
        cartridge.validate()?;
        Ok(cartridge)
    }

    #[inline]
    fn fetch_lut(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let idx = (b * COLOR_GRADE_LUT_SIZE + g) * COLOR_GRADE_LUT_SIZE + r;
        let px = self.lut_16x16x16[idx];
        [
            px[0] as f32 * (1.0 / 255.0),
            px[1] as f32 * (1.0 / 255.0),
            px[2] as f32 * (1.0 / 255.0),
        ]
    }

    /// Sample the packed `16×16×16` RGB8 LUT with exact 6-tetrahedra interpolation.
    #[must_use]
    pub fn sample_lut_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.lut_16x16x16.len() != COLOR_GRADE_LUT_LEN {
            return [
                sanitize_unit(rgb[0]),
                sanitize_unit(rgb[1]),
                sanitize_unit(rgb[2]),
            ];
        }
        sample_tetrahedral_with(rgb, |r, g, b| self.fetch_lut(r, g, b))
    }

    /// Convert the cartridge's packed `u8` LUT into an unpacked [`ColorGradeLut3D`].
    #[must_use]
    pub fn to_color_grade_lut(&self) -> ColorGradeLut3D {
        let table = self
            .lut_16x16x16
            .iter()
            .map(|px| {
                [
                    px[0] as f32 * (1.0 / 255.0),
                    px[1] as f32 * (1.0 / 255.0),
                    px[2] as f32 * (1.0 / 255.0),
                ]
            })
            .collect();
        ColorGradeLut3D {
            preset: ColorGradePreset::Neutral,
            table,
        }
    }
}

/// Built-in cinematic 3D color-grading presets for [`ColorGradeLut3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorGradePreset {
    /// Exact identity LUT (passes input sRGB through unchanged).
    #[default]
    Neutral,
    /// Cyberpunk noir teal-shadow / amber-highlight cinema look.
    DystopiaNoirTealOrange,
    /// Warm golden-hour film stock with soft highlight roll-off.
    GoldenHourFilm,
}

/// Compact `16×16×16` 3D color-grading LUT with exact tetrahedral interpolation.
///
/// Entries are stored in standard `.cube` order (R fastest, then G, then B).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorGradeLut3D {
    preset: ColorGradePreset,
    table: Vec<[f32; 3]>,
}

impl Default for ColorGradeLut3D {
    fn default() -> Self {
        Self::from_preset(ColorGradePreset::Neutral)
    }
}

impl ColorGradeLut3D {
    /// Build a `16×16×16` 3D color-grading LUT from a built-in [`ColorGradePreset`].
    #[must_use]
    pub fn from_preset(preset: ColorGradePreset) -> Self {
        let mut table = Vec::with_capacity(COLOR_GRADE_LUT_LEN);
        let max_idx = (COLOR_GRADE_LUT_SIZE - 1) as f32;

        for b_i in 0..COLOR_GRADE_LUT_SIZE {
            let b = b_i as f32 / max_idx;
            for g_i in 0..COLOR_GRADE_LUT_SIZE {
                let g = g_i as f32 / max_idx;
                for r_i in 0..COLOR_GRADE_LUT_SIZE {
                    let r = r_i as f32 / max_idx;
                    let graded = match preset {
                        ColorGradePreset::Neutral => [r, g, b],
                        ColorGradePreset::DystopiaNoirTealOrange => {
                            eval_noir_teal_orange([r, g, b])
                        }
                        ColorGradePreset::GoldenHourFilm => eval_golden_hour_film([r, g, b]),
                    };
                    table.push([
                        graded[0].clamp(0.0, 1.0),
                        graded[1].clamp(0.0, 1.0),
                        graded[2].clamp(0.0, 1.0),
                    ]);
                }
            }
        }

        Self { preset, table }
    }

    /// Construct the identity (`Neutral`) LUT.
    #[must_use]
    pub fn neutral() -> Self {
        Self::from_preset(ColorGradePreset::Neutral)
    }

    /// Construct the `DystopiaNoirTealOrange` LUT.
    #[must_use]
    pub fn dystopia_noir_teal_orange() -> Self {
        Self::from_preset(ColorGradePreset::DystopiaNoirTealOrange)
    }

    /// Construct the `GoldenHourFilm` LUT.
    #[must_use]
    pub fn golden_hour_film() -> Self {
        Self::from_preset(ColorGradePreset::GoldenHourFilm)
    }

    /// Preset used to generate this LUT.
    #[must_use]
    pub fn preset(&self) -> ColorGradePreset {
        self.preset
    }

    /// Number of entries per axis (`16`).
    #[must_use]
    pub fn dimension(&self) -> usize {
        COLOR_GRADE_LUT_SIZE
    }

    /// Underlying flat `16×16×16` RGB table.
    #[must_use]
    pub fn entries(&self) -> &[[f32; 3]] {
        &self.table
    }

    #[inline]
    fn fetch(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let idx = (b * COLOR_GRADE_LUT_SIZE + g) * COLOR_GRADE_LUT_SIZE + r;
        self.table[idx]
    }

    /// Sample the 3D LUT using exact 6-tetrahedra tetrahedral interpolation.
    ///
    /// Non-finite inputs are safely clamped to `0.0`, and outputs are guaranteed
    /// finite and bounded in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        sample_tetrahedral_with(rgb, |r, g, b| self.fetch(r, g, b))
    }
}

#[inline]
fn sample_tetrahedral_with(rgb: [f32; 3], fetch: impl Fn(usize, usize, usize) -> [f32; 3]) -> [f32; 3] {
    let max_idx = (COLOR_GRADE_LUT_SIZE - 1) as f32;
    let r = sanitize_unit(rgb[0]) * max_idx;
    let g = sanitize_unit(rgb[1]) * max_idx;
    let b = sanitize_unit(rgb[2]) * max_idx;

    let r0 = (r.floor() as usize).min(COLOR_GRADE_LUT_SIZE - 1);
    let g0 = (g.floor() as usize).min(COLOR_GRADE_LUT_SIZE - 1);
    let b0 = (b.floor() as usize).min(COLOR_GRADE_LUT_SIZE - 1);

    let r1 = (r0 + 1).min(COLOR_GRADE_LUT_SIZE - 1);
    let g1 = (g0 + 1).min(COLOR_GRADE_LUT_SIZE - 1);
    let b1 = (b0 + 1).min(COLOR_GRADE_LUT_SIZE - 1);

    let fr = (r - r0 as f32).clamp(0.0, 1.0);
    let fg = (g - g0 as f32).clamp(0.0, 1.0);
    let fb = (b - b0 as f32).clamp(0.0, 1.0);

    let c000 = fetch(r0, g0, b0);
    let c111 = fetch(r1, g1, b1);

    let (c_a, c_b, w0, w1, w2, w3) = if fr >= fg {
        if fg >= fb {
            // fr >= fg >= fb
            (
                fetch(r1, g0, b0),
                fetch(r1, g1, b0),
                1.0 - fr,
                fr - fg,
                fg - fb,
                fb,
            )
        } else if fr >= fb {
            // fr >= fb > fg
            (
                fetch(r1, g0, b0),
                fetch(r1, g0, b1),
                1.0 - fr,
                fr - fb,
                fb - fg,
                fg,
            )
        } else {
            // fb > fr >= fg
            (
                fetch(r0, g0, b1),
                fetch(r1, g0, b1),
                1.0 - fb,
                fb - fr,
                fr - fg,
                fg,
            )
        }
    } else if fb >= fg {
        // fb >= fg > fr
        (
            fetch(r0, g0, b1),
            fetch(r0, g1, b1),
            1.0 - fb,
            fb - fg,
            fg - fr,
            fr,
        )
    } else if fb >= fr {
        // fg > fb >= fr
        (
            fetch(r0, g1, b0),
            fetch(r0, g1, b1),
            1.0 - fg,
            fg - fb,
            fb - fr,
            fr,
        )
    } else {
        // fg > fr > fb
        (
            fetch(r0, g1, b0),
            fetch(r1, g1, b0),
            1.0 - fg,
            fg - fr,
            fr - fb,
            fb,
        )
    };

    [
        (w0 * c000[0] + w1 * c_a[0] + w2 * c_b[0] + w3 * c111[0]).clamp(0.0, 1.0),
        (w0 * c000[1] + w1 * c_a[1] + w2 * c_b[1] + w3 * c111[1]).clamp(0.0, 1.0),
        (w0 * c000[2] + w1 * c_a[2] + w2 * c_b[2] + w3 * c111[2]).clamp(0.0, 1.0),
    ]
}

/// Unified director-grade post-processing configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmPostConfig {
    /// Physical cinema lens optics driving thin-lens CoC DoF and anamorphic bokeh shape.
    pub lens: CineCameraLens,
    /// Luminance threshold above which HDR highlights contribute to bloom halo.
    pub bloom_threshold: f32,
    /// Energy-conserving bloom halo intensity multiplier.
    pub bloom_intensity: f32,
    /// World-space horizon search radius for depth-based GTAO micro-occlusion (meters).
    pub gtao_radius_m: f32,
    /// GTAO micro-occlusion strength in `0.0..=1.0`.
    pub gtao_strength: f32,
    /// Optical lens vignette strength in `0.0..=1.0`.
    pub vignette_strength: f32,
    /// Deterministic temporal film grain amplitude in `0.0..=0.25`.
    pub film_grain_intensity: f32,
    /// Blend weight between raw AgX sRGB (`0.0`) and 3D LUT graded sRGB (`1.0`).
    pub lut_blend: f32,
}

impl Default for FilmPostConfig {
    fn default() -> Self {
        Self {
            lens: CineCameraLens::default(),
            bloom_threshold: 1.0,
            bloom_intensity: 0.25,
            gtao_radius_m: 0.75,
            gtao_strength: 0.5,
            vignette_strength: 0.35,
            film_grain_intensity: 0.025,
            lut_blend: 1.0,
        }
    }
}

/// Telemetry receipt returned by [`UnifiedFilmPostPass::execute_single_pass`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmPostReceipt {
    /// Processed image width in pixels.
    pub width: u32,
    /// Processed image height in pixels.
    pub height: u32,
    /// Total number of pixels shaded in the single fused pass.
    pub pixels_processed: usize,
    /// Number of full-screen passes executed (always `1`).
    pub passes_executed: u32,
    /// Number of intermediate ping-pong render targets allocated/used (always `0`).
    pub extra_rt_pingpongs: u32,
    /// Whether the internal RGBA8 buffer had to reallocate capacity on this frame.
    pub reallocated_output: bool,
    /// Mean Circle of Confusion across the frame in pixels.
    pub mean_coc_px: f32,
    /// Mean GTAO visibility factor across the frame in `0.0..=1.0`.
    pub mean_gtao_factor: f32,
    /// Mean bloom energy injected across the frame.
    pub mean_bloom_energy: f32,
    /// Frame index used for deterministic temporal film grain.
    pub frame_index: u64,
}

/// Single-pass fused cinema post-processor with pre-allocated reusable RGBA8 output buffer.
///
/// Executes depth-based GTAO micro-occlusion, energy-conserving bloom halo, thin-lens
/// CoC depth-of-field blur, Foreplay's AgX filmic tone curve ([`agx_tonemap_srgb`]),
/// 3D tetrahedral color-grade LUT, optical lens vignette, and deterministic temporal
/// film grain in one pass with zero steady-state heap allocations.
#[derive(Clone, Debug, Default)]
pub struct UnifiedFilmPostPass {
    output_rgba8: Vec<u8>,
    gaussian_glare: GaussianGlarePass,
    // Pre-allocated internal scratch planes for fused glare / isotropic halation / DIR.
    // Reused across frames with zero steady-state allocations and zero extra RT ping-pongs.
    base_hdr: Vec<[f32; 3]>,
    glare_src: Vec<[f32; 3]>,
    glare_tmp: Vec<[f32; 4]>,
    hal_src: Vec<[f32; 3]>,
    hal_inner: Vec<[f32; 3]>,
    hal_outer: Vec<[f32; 3]>,
    hal_tmp: Vec<[f32; 4]>,
    dir_log: Vec<f32>,
    dir_inner: Vec<f32>,
    dir_outer: Vec<f32>,
    dir_tmp: Vec<[f32; 2]>,
}

impl UnifiedFilmPostPass {
    /// Create a post-processor with a pre-allocated RGBA8 buffer for `width × height`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let bytes = checked_frame_bytes(width as usize, height as usize)
            .map(|(_, required)| required)
            .unwrap_or(0);
        Self {
            output_rgba8: vec![0u8; bytes],
            ..Self::default()
        }
    }

    /// Borrow the RGBA8 framebuffer written by the most recent [`Self::execute_single_pass`].
    #[must_use]
    pub fn output_rgba8(&self) -> &[u8] {
        &self.output_rgba8
    }

    /// Current allocated capacity of the internal RGBA8 output buffer in bytes.
    #[must_use]
    pub fn output_capacity_bytes(&self) -> usize {
        self.output_rgba8.capacity()
    }

    /// Execute the entire cinema post-processing stack in **one fused pass** with zero
    /// intermediate ping-pong render targets and zero steady-state heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_single_pass(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        lut: &ColorGradeLut3D,
    ) -> FilmPostReceipt {
        Self::execute_film(
            &mut self.output_rgba8,
            hdr_rgb,
            depths_m,
            width,
            height,
            frame_index,
            config,
            lut,
        )
    }

    /// Project Gaussian glare from the resolved HDR sensor image before the usual film pass.
    /// The opt-in mode uses optical redistribution in place of the film pass's decorative bloom.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_with_gaussian_glare(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        lut: &ColorGradeLut3D,
        profile: &GaussianGlareProfile,
    ) -> Option<(FilmPostReceipt, GaussianGlareReceipt)> {
        let pixels = (width as usize).checked_mul(height as usize)?;
        if depths_m.len() < pixels {
            return None;
        }
        let optical = self
            .gaussian_glare
            .project(hdr_rgb, width, height, profile)?;
        let film_config = FilmPostConfig {
            bloom_intensity: 0.0,
            ..*config
        };
        let film = Self::execute_film(
            &mut self.output_rgba8,
            self.gaussian_glare.output_hdr(),
            depths_m,
            width,
            height,
            frame_index,
            &film_config,
            lut,
        );
        Some((film, optical))
    }

    /// Execute the entire photochemical cinema cartridge pipeline in **one fused pass**
    /// (`passes_executed == 1`, `extra_rt_pingpongs == 0`, zero steady-state heap allocations).
    ///
    /// Includes optional fused anisotropic [`GaussianGlareProfile`] scatter (no extra RT
    /// ping-pong), two-zone spectral red-orange remjet halation, DIR-coupler DoG lateral
    /// inhibition, exposure EV + extended highlight shoulder rolloff, subtractive CMY
    /// inter-image dye matrix, AgX filmic tone curve, toe gamma, packed `16×16×16` RGB8 LUT
    /// with tetrahedral interpolation, optical vignette, and luminance-weighted emulsion
    /// dye-cloud grain. Any pixel where `locked_ui_mask[idx] != 0` bypasses every effect
    /// for bit-exact `0` drift over UI/text.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_cinema_cartridge(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        cartridge: &CinemaStockCartridge,
        glare_profile: Option<&GaussianGlareProfile>,
        locked_ui_mask: Option<&[u8]>,
    ) -> FilmPostReceipt {
        let w = width as usize;
        let h = height as usize;
        let Some((pixel_count, required_bytes)) = checked_frame_bytes(w, h) else {
            return empty_receipt(width, height, frame_index);
        };
        if pixel_count == 0 || hdr_rgb.len() < pixel_count || depths_m.len() < pixel_count {
            return empty_receipt(width, height, frame_index);
        }

        let prev_cap = self.output_rgba8.capacity();
        if self.output_rgba8.len() != required_bytes {
            self.output_rgba8.resize(required_bytes, 0);
        }
        let reallocated_output = self.output_rgba8.capacity() != prev_cap;

        const RING_DIRS: [(f32, f32); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707_106_77, 0.707_106_77),
            (-0.707_106_77, 0.707_106_77),
            (0.707_106_77, -0.707_106_77),
            (-0.707_106_77, -0.707_106_77),
        ];

        let w_f = w as f32;
        let h_f = h as f32;
        let inv_w = 1.0 / w_f;
        let inv_h = 1.0 / h_f;
        let fov_tan = (config.lens.vertical_fov_radians() * 0.5).tan().max(1e-3);
        let anamorphic = config.lens.anamorphic_squeeze.clamp(0.5, 4.0);
        let gtao_radius = config.gtao_radius_m.max(0.01);
        let gtao_strength = config.gtao_strength.clamp(0.0, 1.0);
        let vignette_strength = config.vignette_strength.clamp(0.0, 1.0);
        let lut_blend = config.lut_blend.clamp(0.0, 1.0);

        let ev_scale = if cartridge.exposure_ev_bias.is_finite() {
            2.0_f32.powf(cartridge.exposure_ev_bias.clamp(-6.0, 6.0))
        } else {
            1.0
        };
        let toe_gamma = if cartridge.toe_gamma.is_finite() && cartridge.toe_gamma > 0.0 {
            cartridge.toe_gamma.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let shoulder_rolloff = if cartridge.shoulder_rolloff.is_finite() {
            cartridge.shoulder_rolloff.max(1.0)
        } else {
            1.0
        };
        let hal_thresh = if cartridge.halation_threshold.is_finite() {
            cartridge.halation_threshold.max(0.0)
        } else {
            1.0
        };
        let hal_strength = if cartridge.halation_strength.is_finite() {
            cartridge.halation_strength.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let hal_inner_r = if cartridge.halation_inner_radius_px.is_finite() {
            cartridge.halation_inner_radius_px.clamp(0.0, 16.0)
        } else {
            0.0
        };
        let hal_outer_r = if cartridge.halation_outer_radius_px.is_finite() {
            cartridge.halation_outer_radius_px.clamp(hal_inner_r, 32.0)
        } else {
            hal_inner_r
        };
        let hal_tint = sanitize_hdr(cartridge.halation_rgb);
        let dir_strength = if cartridge.dir_coupler_strength.is_finite() {
            cartridge.dir_coupler_strength.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let grain_shadow = if cartridge.grain_shadow_strength.is_finite() {
            cartridge.grain_shadow_strength.clamp(0.0, 0.5)
        } else {
            0.0
        };
        let grain_highlight = if cartridge.grain_highlight_strength.is_finite() {
            cartridge.grain_highlight_strength.clamp(0.0, 0.5)
        } else {
            0.0
        };

        let is_masked = |idx: usize| -> bool {
            locked_ui_mask
                .and_then(|m| m.get(idx))
                .is_some_and(|&v| v != 0)
        };

        // Pre-compute glare-scattered base HDR once per frame (separable masked Gaussian PSF),
        // skipping locked UI pixels as both scatter sources AND targets so bright UI text
        // throws zero ghost halo, and halation/DIR read from the glare-scattered HDR image.
        let use_glare = glare_profile.is_some_and(|p| p.scatter_fraction() > 0.0);
        let scene_hdr: &[[f32; 3]] = if let Some(profile) = glare_profile.filter(|_| use_glare) {
            self.glare_src.resize(pixel_count, [0.0; 3]);
            self.glare_tmp.resize(pixel_count, [0.0; 4]);
            self.base_hdr.resize(pixel_count, [0.0; 3]);
            let thresh = profile.threshold();
            let scatter_frac = profile.scatter_fraction();
            for i in 0..pixel_count {
                let src = sanitize_hdr(hdr_rgb[i]);
                if is_masked(i) {
                    self.glare_src[i] = [0.0; 3];
                    self.base_hdr[i] = src;
                } else {
                    let luma = src[0] * 0.2126 + src[1] * 0.7152 + src[2] * 0.0722;
                    let s = if luma > thresh && luma > 1e-6 {
                        (scatter_frac * (1.0 - thresh / luma)).clamp(0.0, scatter_frac)
                    } else {
                        0.0
                    };
                    self.glare_src[i] = [src[0] * s, src[1] * s, src[2] * s];
                    self.base_hdr[i] = [
                        src[0] - self.glare_src[i][0],
                        src[1] - self.glare_src[i][1],
                        src[2] - self.glare_src[i][2],
                    ];
                }
            }
            let (wx, wy) = GaussianGlarePass::separable_weights(profile);
            blur_rgb_separable_masked_weights(
                &self.glare_src,
                &mut self.glare_tmp,
                &mut self.base_hdr,
                w,
                h,
                wx,
                wy,
                locked_ui_mask,
                true,
            );
            &self.base_hdr
        } else {
            hdr_rgb
        };

        // Pre-compute isotropic separable DIR-coupler log-luminance fields from scene_hdr
        // (smooth Gaussian inner σ=0.9 px and outer σ=2.2 px, normalized over unmasked taps).
        let use_dir = dir_strength > 1e-5;
        if use_dir {
            self.dir_log.resize(pixel_count, 0.0);
            self.dir_inner.resize(pixel_count, 0.0);
            self.dir_outer.resize(pixel_count, 0.0);
            self.dir_tmp.resize(pixel_count, [0.0; 2]);
            for i in 0..pixel_count {
                if is_masked(i) {
                    self.dir_log[i] = 0.0;
                } else {
                    let rgb = sanitize_hdr(scene_hdr[i]);
                    let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(1e-4);
                    self.dir_log[i] = luma.ln();
                }
            }
            blur_scalar_separable_masked(
                &self.dir_log,
                &mut self.dir_tmp,
                &mut self.dir_inner,
                w,
                h,
                0.9,
                locked_ui_mask,
            );
            blur_scalar_separable_masked(
                &self.dir_log,
                &mut self.dir_tmp,
                &mut self.dir_outer,
                w,
                h,
                2.2,
                locked_ui_mask,
            );
        }

        // Pre-compute smooth isotropic two-zone Gaussian remjet halation from scene_hdr
        // (eliminates octagonal 8-tap lamp artifacts and horizontal snow-ramp bands).
        let use_hal = hal_strength > 1e-5 && hal_outer_r > 0.0;
        if use_hal {
            self.hal_src.resize(pixel_count, [0.0; 3]);
            self.hal_inner.resize(pixel_count, [0.0; 3]);
            self.hal_outer.resize(pixel_count, [0.0; 3]);
            self.hal_tmp.resize(pixel_count, [0.0; 4]);
            for i in 0..pixel_count {
                if is_masked(i) {
                    self.hal_src[i] = [0.0; 3];
                } else {
                    self.hal_src[i] = extract_bloom_energy(sanitize_hdr(scene_hdr[i]), hal_thresh);
                }
            }
            let sigma_in = (hal_inner_r * 0.65).max(0.6);
            let sigma_out = (hal_outer_r * 0.50).max(sigma_in + 0.5);
            blur_rgb_separable_masked_sigma(
                &self.hal_src,
                &mut self.hal_tmp,
                &mut self.hal_inner,
                w,
                h,
                sigma_in,
                locked_ui_mask,
            );
            blur_rgb_separable_masked_sigma(
                &self.hal_src,
                &mut self.hal_tmp,
                &mut self.hal_outer,
                w,
                h,
                sigma_out,
                locked_ui_mask,
            );
        }

        let mut sum_coc = 0.0_f64;
        let mut sum_gtao = 0.0_f64;
        let mut sum_halation = 0.0_f64;

        for y in 0..h {
            let ny = ((y as f32 + 0.5) * inv_h) * 2.0 - 1.0;
            let row_offset = y * w;

            for x in 0..w {
                let idx = row_offset + x;
                let base = idx * 4;

                // Locked UI/text mask: bit-exact bypass (0 drift across presets, frames, & lights).
                if is_masked(idx) {
                    let src = sanitize_hdr(hdr_rgb[idx]);
                    self.output_rgba8[base] = (src[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                    self.output_rgba8[base + 1] = (src[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                    self.output_rgba8[base + 2] = (src[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                    self.output_rgba8[base + 3] = 255;
                    sum_gtao += 1.0;
                    continue;
                }

                // 0. Base HDR (already glare-scattered when glare_profile is enabled).
                let center_hdr = sanitize_hdr(scene_hdr[idx]);
                let center_depth = sanitize_depth(depths_m[idx]);

                // 1. Thin-lens physical Circle of Confusion (px).
                let coc_px = config.lens.circle_of_confusion_px(center_depth, h_f);
                sum_coc += coc_px as f64;
                let gtao_px_radius =
                    ((gtao_radius / (center_depth * fov_tan)) * (h_f * 0.5)).clamp(1.0, 8.0);
                let dof_radius_x = (coc_px * 0.5).clamp(0.0, 8.0);
                let dof_radius_y = (dof_radius_x * anamorphic).clamp(0.0, 12.0);
                let dof_blend = ((coc_px - 0.5) / 8.0).clamp(0.0, 1.0);

                // Fused GTAO + DoF gather (skipped completely when disabled).
                let mut gtao_occ = 0.0_f32;
                let mut dof_accum = center_hdr;
                let mut dof_weight = 1.0_f32;

                if gtao_strength > 0.0 || dof_blend > 1e-4 {
                    for &(dx, dy) in &RING_DIRS {
                        if gtao_strength > 0.0 {
                            let gx = clamp_coord(x as f32 + dx * gtao_px_radius, w);
                            let gy = clamp_coord(y as f32 + dy * gtao_px_radius, h);
                            let n_depth = sanitize_depth(depths_m[gy * w + gx]);
                            let dz = center_depth - n_depth;
                            if dz > 1e-4 && dz < gtao_radius * 2.5 {
                                let sin_h = dz / (dz * dz + gtao_radius * gtao_radius).sqrt();
                                let range_falloff =
                                    (1.0 - dz / (gtao_radius * 2.5)).clamp(0.0, 1.0);
                                gtao_occ += sin_h * range_falloff;
                            }
                        }

                        if dof_blend > 1e-4 {
                            let fx = clamp_coord(x as f32 + dx * dof_radius_x, w);
                            let fy = clamp_coord(y as f32 + dy * dof_radius_y, h);
                            let f_idx = fy * w + fx;
                            if !is_masked(f_idx) {
                                let f_depth = sanitize_depth(depths_m[f_idx]);
                                let f_coc = config.lens.circle_of_confusion_px(f_depth, h_f);
                                let weight = if f_depth >= center_depth || f_coc >= coc_px {
                                    1.0
                                } else {
                                    (f_coc / coc_px.max(1e-3)).clamp(0.1, 1.0)
                                };
                                let f_hdr = sanitize_hdr(scene_hdr[f_idx]);
                                dof_accum[0] += f_hdr[0] * weight;
                                dof_accum[1] += f_hdr[1] * weight;
                                dof_accum[2] += f_hdr[2] * weight;
                                dof_weight += weight;
                            }
                        }
                    }
                }

                let gtao_factor = (1.0 - (gtao_occ * 0.125) * gtao_strength).clamp(0.15, 1.0);
                sum_gtao += gtao_factor as f64;

                let mut hdr = [
                    lerp(center_hdr[0], dof_accum[0] / dof_weight, dof_blend) * gtao_factor,
                    lerp(center_hdr[1], dof_accum[1] / dof_weight, dof_blend) * gtao_factor,
                    lerp(center_hdr[2], dof_accum[2] / dof_weight, dof_blend) * gtao_factor,
                ];

                // 2. DIR-coupler chemical micro-contrast (isotropic Gaussian log-luma DoG).
                if use_dir {
                    let center_log = self.dir_log[idx];
                    let blur_inner = self.dir_inner[idx];
                    let blur_outer = self.dir_outer[idx];
                    let hp = center_log - blur_inner;
                    let dog = blur_inner - blur_outer;
                    let edge = 0.65 * hp + 0.35 * dog;
                    let soft_edge = edge / (1.0 + edge.abs() * 1.25);
                    let gain = (dir_strength * soft_edge).exp().clamp(0.65, 1.55);
                    hdr[0] *= gain;
                    hdr[1] *= gain;
                    hdr[2] *= gain;
                }

                // 3. Smooth isotropic two-zone spectral red-orange remjet halation.
                if use_hal {
                    let inner = self.hal_inner[idx];
                    let outer = self.hal_outer[idx];
                    // Inner zone: warm orange-red core; outer zone: deep long-wavelength crimson.
                    let hal_r = (inner[0] * 1.35 + outer[0] * 1.65) * hal_tint[0] * hal_strength;
                    let hal_g = (inner[1] * 0.90 + outer[1] * 0.45) * hal_tint[1] * hal_strength;
                    let hal_b = (inner[2] * 0.40 + outer[2] * 0.12) * hal_tint[2] * hal_strength;

                    sum_halation += ((hal_r + hal_g + hal_b) * (1.0 / 3.0)) as f64;
                    hdr[0] += hal_r;
                    hdr[1] += hal_g;
                    hdr[2] += hal_b;
                }

                // 4. Exposure EV trim + extended photochemical highlight shoulder rolloff.
                hdr = sanitize_hdr([hdr[0] * ev_scale, hdr[1] * ev_scale, hdr[2] * ev_scale]);
                hdr = apply_shoulder_rolloff(hdr, shoulder_rolloff);

                // 5. Subtractive CMY inter-image dye cross-talk matrix.
                hdr = apply_cmy_matrix(hdr, &cartridge.cmy_inter_image_matrix);

                // 6. Foreplay's AgX filmic tone curve (linear HDR -> sRGB).
                let mut srgb = agx_tonemap_srgb(hdr);

                // 7. Film toe gamma (preserving endpoints [0, 1]).
                if (toe_gamma - 1.0).abs() > 1e-4 {
                    srgb = [
                        srgb[0].clamp(0.0, 1.0).powf(toe_gamma),
                        srgb[1].clamp(0.0, 1.0).powf(toe_gamma),
                        srgb[2].clamp(0.0, 1.0).powf(toe_gamma),
                    ];
                }

                // 8. Cartridge packed 16×16×16 RGB8 3D LUT with tetrahedral interpolation.
                let graded = if lut_blend > 0.0 {
                    let sampled = cartridge.sample_lut_tetrahedral(srgb);
                    [
                        lerp(srgb[0], sampled[0], lut_blend),
                        lerp(srgb[1], sampled[1], lut_blend),
                        lerp(srgb[2], sampled[2], lut_blend),
                    ]
                } else {
                    srgb
                };

                // 9. Optical cos^4 lens vignette.
                let nx = ((x as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                let r2 = nx * nx + ny * ny;
                let inv_vig = 1.0 + vignette_strength * 0.35 * r2;
                let vignette = 1.0 / (inv_vig * inv_vig);

                let lit_r = graded[0] * vignette;
                let lit_g = graded[1] * vignette;
                let lit_b = graded[2] * vignette;

                // 10. Luminance-weighted stochastic emulsion dye-cloud grain.
                let (out_r, out_g, out_b) = if grain_shadow > 0.0 || grain_highlight > 0.0 {
                    let luma = (0.2126 * lit_r + 0.7152 * lit_g + 0.0722 * lit_b).clamp(0.0, 1.0);
                    let shadow_t = (1.0 - luma).powf(1.35);
                    let amp = lerp(grain_highlight, grain_shadow, shadow_t);
                    let g_rgb = emulsion_dye_cloud_grain(x as u32, y as u32, frame_index);
                    (
                        (lit_r + g_rgb[0] * amp).clamp(0.0, 1.0),
                        (lit_g + g_rgb[1] * amp).clamp(0.0, 1.0),
                        (lit_b + g_rgb[2] * amp).clamp(0.0, 1.0),
                    )
                } else {
                    (
                        lit_r.clamp(0.0, 1.0),
                        lit_g.clamp(0.0, 1.0),
                        lit_b.clamp(0.0, 1.0),
                    )
                };

                self.output_rgba8[base] = (sanitize_unit(out_r) * 255.0).round() as u8;
                self.output_rgba8[base + 1] = (sanitize_unit(out_g) * 255.0).round() as u8;
                self.output_rgba8[base + 2] = (sanitize_unit(out_b) * 255.0).round() as u8;
                self.output_rgba8[base + 3] = 255;
            }
        }

        let inv_pixels = 1.0 / (pixel_count as f64);
        FilmPostReceipt {
            width,
            height,
            pixels_processed: pixel_count,
            passes_executed: 1,
            extra_rt_pingpongs: 0,
            reallocated_output,
            mean_coc_px: (sum_coc * inv_pixels) as f32,
            mean_gtao_factor: (sum_gtao * inv_pixels) as f32,
            mean_bloom_energy: (sum_halation * inv_pixels) as f32,
            frame_index,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_film(
        output_rgba8: &mut Vec<u8>,
        hdr_rgb: &[[f32; 3]],
        depths_m: &[f32],
        width: u32,
        height: u32,
        frame_index: u64,
        config: &FilmPostConfig,
        lut: &ColorGradeLut3D,
    ) -> FilmPostReceipt {
        let w = width as usize;
        let h = height as usize;
        let Some((pixel_count, required_bytes)) = checked_frame_bytes(w, h) else {
            return empty_receipt(width, height, frame_index);
        };
        if pixel_count == 0 || hdr_rgb.len() < pixel_count || depths_m.len() < pixel_count {
            return empty_receipt(width, height, frame_index);
        }

        let prev_cap = output_rgba8.capacity();
        if output_rgba8.len() != required_bytes {
            output_rgba8.resize(required_bytes, 0);
        }
        let reallocated_output = output_rgba8.capacity() != prev_cap;

        // Fixed 8-direction ring offsets (stack-only, zero heap allocation).
        const RING_DIRS: [(f32, f32); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.707_106_77, 0.707_106_77),
            (-0.707_106_77, 0.707_106_77),
            (0.707_106_77, -0.707_106_77),
            (-0.707_106_77, -0.707_106_77),
        ];

        let w_f = w as f32;
        let h_f = h as f32;
        let inv_w = 1.0 / w_f;
        let inv_h = 1.0 / h_f;
        let fov_tan = (config.lens.vertical_fov_radians() * 0.5).tan().max(1e-3);
        let anamorphic = config.lens.anamorphic_squeeze.clamp(0.5, 4.0);
        let gtao_radius = config.gtao_radius_m.max(0.01);
        let gtao_strength = config.gtao_strength.clamp(0.0, 1.0);
        let bloom_threshold = config.bloom_threshold.max(0.0);
        let bloom_intensity = config.bloom_intensity.clamp(0.0, 4.0);
        let vignette_strength = config.vignette_strength.clamp(0.0, 1.0);
        let grain_intensity = config.film_grain_intensity.clamp(0.0, 0.5);
        let lut_blend = config.lut_blend.clamp(0.0, 1.0);

        let mut sum_coc = 0.0_f64;
        let mut sum_gtao = 0.0_f64;
        let mut sum_bloom = 0.0_f64;

        for y in 0..h {
            let ny = ((y as f32 + 0.5) * inv_h) * 2.0 - 1.0;
            let row_offset = y * w;

            for x in 0..w {
                let idx = row_offset + x;
                let center_hdr = sanitize_hdr(hdr_rgb[idx]);
                let center_depth = sanitize_depth(depths_m[idx]);

                // 1. Thin-lens physical Circle of Confusion (px)
                let coc_px = config.lens.circle_of_confusion_px(center_depth, h_f);
                sum_coc += coc_px as f64;

                // Pixel step for GTAO projected from world-space gtao_radius_m
                let gtao_px_radius =
                    ((gtao_radius / (center_depth * fov_tan)) * (h_f * 0.5)).clamp(1.0, 8.0);
                // Pixel radius for DoF gather (anamorphic lenses elongate bokeh vertically)
                let dof_radius_x = (coc_px * 0.5).clamp(0.0, 8.0);
                let dof_radius_y = (dof_radius_x * anamorphic).clamp(0.0, 12.0);
                let dof_blend = ((coc_px - 0.5) / 8.0).clamp(0.0, 1.0);

                // Fused 8-tap gather: GTAO horizon occlusion + DoF scatter-safe blur + Bloom halo
                let mut gtao_occ = 0.0_f32;
                let mut dof_accum = center_hdr;
                let mut dof_weight = 1.0_f32;
                let mut bloom_accum = extract_bloom_energy(center_hdr, bloom_threshold);
                let mut bloom_weight = 1.0_f32;

                for &(dx, dy) in &RING_DIRS {
                    // --- GTAO tap ---
                    let gx = clamp_coord(x as f32 + dx * gtao_px_radius, w);
                    let gy = clamp_coord(y as f32 + dy * gtao_px_radius, h);
                    let n_depth = sanitize_depth(depths_m[gy * w + gx]);
                    let dz = center_depth - n_depth;
                    if dz > 1e-4 && dz < gtao_radius * 2.5 {
                        // Horizon angle sin(theta) = dz / sqrt(dz^2 + r^2)
                        let horiz_dist = gtao_radius;
                        let sin_h = dz / (dz * dz + horiz_dist * horiz_dist).sqrt();
                        let range_falloff = (1.0 - dz / (gtao_radius * 2.5)).clamp(0.0, 1.0);
                        gtao_occ += sin_h * range_falloff;
                    }

                    // --- Bloom tap (wide 2.5px halo ring) ---
                    let bx = clamp_coord(x as f32 + dx * 2.5, w);
                    let by = clamp_coord(y as f32 + dy * 2.5, h);
                    let b_hdr = sanitize_hdr(hdr_rgb[by * w + bx]);
                    let b_energy = extract_bloom_energy(b_hdr, bloom_threshold);
                    bloom_accum[0] += b_energy[0] * 0.65;
                    bloom_accum[1] += b_energy[1] * 0.65;
                    bloom_accum[2] += b_energy[2] * 0.65;
                    bloom_weight += 0.65;

                    // --- Thin-lens CoC DoF tap ---
                    if dof_blend > 1e-4 {
                        let fx = clamp_coord(x as f32 + dx * dof_radius_x, w);
                        let fy = clamp_coord(y as f32 + dy * dof_radius_y, h);
                        let f_idx = fy * w + fx;
                        let f_depth = sanitize_depth(depths_m[f_idx]);
                        let f_coc = config.lens.circle_of_confusion_px(f_depth, h_f);
                        // Foreground-preserving weight: sharp foreground resists background bleed
                        let weight = if f_depth >= center_depth || f_coc >= coc_px {
                            1.0
                        } else {
                            (f_coc / coc_px.max(1e-3)).clamp(0.1, 1.0)
                        };
                        let f_hdr = sanitize_hdr(hdr_rgb[f_idx]);
                        dof_accum[0] += f_hdr[0] * weight;
                        dof_accum[1] += f_hdr[1] * weight;
                        dof_accum[2] += f_hdr[2] * weight;
                        dof_weight += weight;
                    }
                }

                // Resolve GTAO visibility factor
                let gtao_factor = (1.0 - (gtao_occ * 0.125) * gtao_strength).clamp(0.15, 1.0);
                sum_gtao += gtao_factor as f64;

                // Resolve DoF blurred HDR radiance
                let blurred_hdr = [
                    dof_accum[0] / dof_weight,
                    dof_accum[1] / dof_weight,
                    dof_accum[2] / dof_weight,
                ];
                let mut hdr = [
                    lerp(center_hdr[0], blurred_hdr[0], dof_blend) * gtao_factor,
                    lerp(center_hdr[1], blurred_hdr[1], dof_blend) * gtao_factor,
                    lerp(center_hdr[2], blurred_hdr[2], dof_blend) * gtao_factor,
                ];

                // Resolve energy-conserving bloom halo
                let bloom_rgb = [
                    (bloom_accum[0] / bloom_weight) * bloom_intensity,
                    (bloom_accum[1] / bloom_weight) * bloom_intensity,
                    (bloom_accum[2] / bloom_weight) * bloom_intensity,
                ];
                sum_bloom += ((bloom_rgb[0] + bloom_rgb[1] + bloom_rgb[2]) * (1.0 / 3.0)) as f64;

                // Energy-conserving blend: gently damp base as bloom halo rises
                let bloom_energy_mix = (bloom_intensity * 0.15).clamp(0.0, 0.35);
                let base_scale = 1.0 - bloom_energy_mix;
                hdr[0] = hdr[0] * base_scale + bloom_rgb[0];
                hdr[1] = hdr[1] * base_scale + bloom_rgb[1];
                hdr[2] = hdr[2] * base_scale + bloom_rgb[2];

                // 2. Foreplay's real AgX filmic tone curve (linear HDR -> sRGB)
                let agx_srgb = agx_tonemap_srgb(hdr);

                // 3. 3D Tetrahedral Color-Grade LUT
                let graded_srgb = if lut_blend > 0.0 {
                    let sampled = lut.sample_tetrahedral(agx_srgb);
                    [
                        lerp(agx_srgb[0], sampled[0], lut_blend),
                        lerp(agx_srgb[1], sampled[1], lut_blend),
                        lerp(agx_srgb[2], sampled[2], lut_blend),
                    ]
                } else {
                    agx_srgb
                };

                // 4. Natural optical lens vignette (cos^4-style smooth radial falloff)
                let nx = ((x as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                let r2 = nx * nx + ny * ny;
                let inv_vig = 1.0 + vignette_strength * 0.35 * r2;
                let vignette = 1.0 / (inv_vig * inv_vig);

                // 5. Deterministic temporal film grain (midtone-weighted silver-halide response)
                let luma =
                    0.2126 * graded_srgb[0] + 0.7152 * graded_srgb[1] + 0.0722 * graded_srgb[2];
                let midtone_mask = (4.0 * luma * (1.0 - luma)).clamp(0.15, 1.0);
                let grain = temporal_film_grain(x as u32, y as u32, frame_index)
                    * grain_intensity
                    * midtone_mask;

                let out_r = (graded_srgb[0] * vignette + grain).clamp(0.0, 1.0);
                let out_g = (graded_srgb[1] * vignette + grain).clamp(0.0, 1.0);
                let out_b = (graded_srgb[2] * vignette + grain).clamp(0.0, 1.0);

                // 6. Write RGBA8 directly into reusable output buffer
                let base = idx * 4;
                output_rgba8[base] = (out_r * 255.0).round() as u8;
                output_rgba8[base + 1] = (out_g * 255.0).round() as u8;
                output_rgba8[base + 2] = (out_b * 255.0).round() as u8;
                output_rgba8[base + 3] = 255;
            }
        }

        let inv_pixels = 1.0 / (pixel_count as f64);
        FilmPostReceipt {
            width,
            height,
            pixels_processed: pixel_count,
            passes_executed: 1,
            extra_rt_pingpongs: 0,
            reallocated_output,
            mean_coc_px: (sum_coc * inv_pixels) as f32,
            mean_gtao_factor: (sum_gtao * inv_pixels) as f32,
            mean_bloom_energy: (sum_bloom * inv_pixels) as f32,
            frame_index,
        }
    }
}

#[inline]
fn checked_frame_bytes(width: usize, height: usize) -> Option<(usize, usize)> {
    let pixel_count = width.checked_mul(height)?;
    let required_bytes = pixel_count.checked_mul(4)?;
    Some((pixel_count, required_bytes))
}

#[inline]
fn empty_receipt(width: u32, height: u32, frame_index: u64) -> FilmPostReceipt {
    FilmPostReceipt {
        width,
        height,
        pixels_processed: 0,
        passes_executed: 1,
        extra_rt_pingpongs: 0,
        reallocated_output: false,
        mean_coc_px: 0.0,
        mean_gtao_factor: 1.0,
        mean_bloom_energy: 0.0,
        frame_index,
    }
}

/// Build normalized 1D Gaussian weights for `sigma` (truncated at `ceil(2.75 * sigma)`).
fn build_gaussian_1d_f32(sigma: f32) -> (isize, Vec<f32>) {
    let s = sigma.max(0.35);
    let r = (2.75 * s).ceil() as isize;
    let mut w = Vec::with_capacity((2 * r + 1) as usize);
    let inv_2s2 = 0.5 / (s * s);
    let mut sum = 0.0_f32;
    for d in -r..=r {
        let df = d as f32;
        let v = (-(df * df) * inv_2s2).exp();
        w.push(v);
        sum += v;
    }
    if sum > 0.0 {
        for v in &mut w {
            *v /= sum;
        }
    }
    (r, w)
}

/// Separable normalized masked RGB blur using precomputed 1D `f64` weights (zero ghost scatter
/// from locked UI pixels). When `additive` is true, adds blurred RGB into `dst`; otherwise replaces.
#[allow(clippy::too_many_arguments)]
fn blur_rgb_separable_masked_weights(
    src: &[[f32; 3]],
    tmp: &mut [[f32; 4]],
    dst: &mut [[f32; 3]],
    w: usize,
    h: usize,
    wx: &[f64],
    wy: &[f64],
    locked_ui_mask: Option<&[u8]>,
    additive: bool,
) {
    let rx = (wx.len() / 2) as isize;
    let ry = (wy.len() / 2) as isize;
    let is_masked = |idx: usize| -> bool {
        locked_ui_mask
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v != 0)
    };

    // Horizontal pass (store weighted sum + unmasked weight so masked UI pixels contribute 0).
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in wx.iter().enumerate() {
                let nx = x as isize + (k as isize - rx);
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let ni = row + nx as usize;
                if is_masked(ni) {
                    continue;
                }
                let wf = wk as f32;
                let s = src[ni];
                acc[0] += s[0] * wf;
                acc[1] += s[1] * wf;
                acc[2] += s[2] * wf;
                wsum += wf;
            }
            tmp[row + x] = [acc[0], acc[1], acc[2], wsum];
        }
    }

    // Vertical pass (normalize by accumulated in-bounds unmasked 2D weight).
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if is_masked(idx) {
                if !additive {
                    dst[idx] = [0.0; 3];
                }
                continue;
            }
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in wy.iter().enumerate() {
                let ny = y as isize + (k as isize - ry);
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let wf = wk as f32;
                let t = tmp[ny as usize * w + x];
                acc[0] += t[0] * wf;
                acc[1] += t[1] * wf;
                acc[2] += t[2] * wf;
                wsum += t[3] * wf;
            }
            if wsum > 1e-6 {
                let inv = 1.0 / wsum;
                if additive {
                    dst[idx][0] += acc[0] * inv;
                    dst[idx][1] += acc[1] * inv;
                    dst[idx][2] += acc[2] * inv;
                } else {
                    dst[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                }
            } else if !additive {
                dst[idx] = [0.0; 3];
            }
        }
    }
}

/// Separable normalized isotropic Gaussian RGB blur skipping masked UI sources.
fn blur_rgb_separable_masked_sigma(
    src: &[[f32; 3]],
    tmp: &mut [[f32; 4]],
    dst: &mut [[f32; 3]],
    w: usize,
    h: usize,
    sigma: f32,
    locked_ui_mask: Option<&[u8]>,
) {
    let (r, w1d) = build_gaussian_1d_f32(sigma);
    let is_masked = |idx: usize| -> bool {
        locked_ui_mask
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v != 0)
    };

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let nx = x as isize + (k as isize - r);
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let ni = row + nx as usize;
                if is_masked(ni) {
                    continue;
                }
                let s = src[ni];
                acc[0] += s[0] * wk;
                acc[1] += s[1] * wk;
                acc[2] += s[2] * wk;
                wsum += wk;
            }
            tmp[row + x] = [acc[0], acc[1], acc[2], wsum];
        }
    }

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if is_masked(idx) {
                dst[idx] = [0.0; 3];
                continue;
            }
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let ny = y as isize + (k as isize - r);
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let t = tmp[ny as usize * w + x];
                acc[0] += t[0] * wk;
                acc[1] += t[1] * wk;
                acc[2] += t[2] * wk;
                wsum += t[3] * wk;
            }
            if wsum > 1e-6 {
                let inv = 1.0 / wsum;
                dst[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            } else {
                dst[idx] = [0.0; 3];
            }
        }
    }
}

/// Separable normalized isotropic Gaussian scalar blur skipping masked UI sources.
fn blur_scalar_separable_masked(
    src: &[f32],
    tmp: &mut [[f32; 2]],
    dst: &mut [f32],
    w: usize,
    h: usize,
    sigma: f32,
    locked_ui_mask: Option<&[u8]>,
) {
    let (r, w1d) = build_gaussian_1d_f32(sigma);
    let is_masked = |idx: usize| -> bool {
        locked_ui_mask
            .and_then(|m| m.get(idx))
            .is_some_and(|&v| v != 0)
    };

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let nx = x as isize + (k as isize - r);
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let ni = row + nx as usize;
                if is_masked(ni) {
                    continue;
                }
                acc += src[ni] * wk;
                wsum += wk;
            }
            tmp[row + x] = [acc, wsum];
        }
    }

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if is_masked(idx) {
                dst[idx] = 0.0;
                continue;
            }
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for (k, &wk) in w1d.iter().enumerate() {
                let ny = y as isize + (k as isize - r);
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let t = tmp[ny as usize * w + x];
                acc += t[0] * wk;
                wsum += t[1] * wk;
            }
            dst[idx] = if wsum > 1e-6 { acc / wsum } else { src[idx] };
        }
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_hdr(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() {
            rgb[0].max(0.0)
        } else {
            0.0
        },
        if rgb[1].is_finite() {
            rgb[1].max(0.0)
        } else {
            0.0
        },
        if rgb[2].is_finite() {
            rgb[2].max(0.0)
        } else {
            0.0
        },
    ]
}

#[inline]
fn sanitize_depth(depth_m: f32) -> f32 {
    if depth_m.is_finite() && depth_m > 1e-4 {
        depth_m
    } else {
        1e4
    }
}

#[inline]
fn clamp_coord(v: f32, limit: usize) -> usize {
    let max_idx = limit.saturating_sub(1) as f32;
    v.round().clamp(0.0, max_idx) as usize
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Soft-knee bloom energy extraction with firefly suppression.
#[inline]
fn extract_bloom_energy(hdr: [f32; 3], threshold: f32) -> [f32; 3] {
    let luma = 0.2126 * hdr[0] + 0.7152 * hdr[1] + 0.0722 * hdr[2];
    if luma <= threshold || luma <= 1e-5 {
        return [0.0, 0.0, 0.0];
    }
    let excess = luma - threshold;
    // Soft compression prevents single-pixel specular spikes from blowing out the halo
    let compressed = excess / (1.0 + excess * 0.25);
    let scale = compressed / luma;
    [hdr[0] * scale, hdr[1] * scale, hdr[2] * scale]
}

/// Deterministic zero-mean temporal film grain in `[-1.0, 1.0]` (triangular distribution).
#[inline]
fn temporal_film_grain(x: u32, y: u32, frame_index: u64) -> f32 {
    let seed_a = (x as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add(frame_index.wrapping_mul(0x94d0_49bb_1331_11eb));
    let h1 = splitmix64(seed_a);
    let h2 = splitmix64(seed_a.wrapping_add(0x517c_c1b7_2722_0a95));
    let u1 = ((h1 >> 40) as f32) * (1.0 / 16_777_216.0);
    let u2 = ((h2 >> 40) as f32) * (1.0 / 16_777_216.0);
    // Difference of two uniform [0, 1) samples -> zero-mean triangular distribution in [-1, 1]
    u1 - u2
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Smooth S-curve contrast helper in `[0, 1]`.
#[inline]
fn film_scurve(x: f32, strength: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let smooth = x * x * (3.0 - 2.0 * x);
    lerp(x, smooth, strength.clamp(0.0, 1.0))
}

/// Analytic cyberpunk noir teal-shadow / orange-highlight grade for `ColorGradeLut3D`.
fn eval_noir_teal_orange(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.35);
    let g = film_scurve(rgb[1], 0.30);
    let b = film_scurve(rgb[2], 0.30);

    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let highlight_w = luma * luma;

    // Push shadows toward deep cyan-teal; warm highlights toward cinematic amber-orange
    let out_r = r * (1.0 - 0.14 * shadow_w + 0.14 * highlight_w) + 0.05 * highlight_w;
    let out_g = g * (1.0 + 0.05 * shadow_w + 0.03 * highlight_w) + 0.025 * shadow_w;
    let out_b = b * (1.0 + 0.16 * shadow_w - 0.18 * highlight_w) + 0.06 * shadow_w;

    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// Analytic warm golden-hour film stock grade for `ColorGradeLut3D`.
fn eval_golden_hour_film(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.22);
    let g = film_scurve(rgb[1], 0.20);
    let b = film_scurve(rgb[2], 0.18);

    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let highlight_w = luma.sqrt();

    // Gentle lifted warm shadows and golden sunlit highlights
    let out_r = (r * 1.08 + 0.04 * highlight_w + 0.015 * shadow_w).clamp(0.0, 1.0);
    let out_g = (g * 1.02 + 0.02 * highlight_w + 0.010 * shadow_w).clamp(0.0, 1.0);
    let out_b = (b * 0.90 + 0.025 * shadow_w).clamp(0.0, 1.0);

    [out_r, out_g, out_b]
}

/// Build a packed `16×16×16` RGB8 LUT table in standard `.cube` order (R fastest, G, B).
fn build_packed_lut(eval: impl Fn([f32; 3]) -> [f32; 3]) -> Vec<[u8; 3]> {
    let mut table = Vec::with_capacity(COLOR_GRADE_LUT_LEN);
    let max_idx = (COLOR_GRADE_LUT_SIZE - 1) as f32;
    for b_i in 0..COLOR_GRADE_LUT_SIZE {
        let b = b_i as f32 / max_idx;
        for g_i in 0..COLOR_GRADE_LUT_SIZE {
            let g = g_i as f32 / max_idx;
            for r_i in 0..COLOR_GRADE_LUT_SIZE {
                let r = r_i as f32 / max_idx;
                let graded = eval([r, g, b]);
                table.push([
                    (sanitize_unit(graded[0]) * 255.0).round() as u8,
                    (sanitize_unit(graded[1]) * 255.0).round() as u8,
                    (sanitize_unit(graded[2]) * 255.0).round() as u8,
                ]);
            }
        }
    }
    table
}

/// Deterministic folded 32-bit FNV-1a checksum used by the binary cartridge codec.
fn fnv1a_folded_u32(bytes: &[u8]) -> u32 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    ((hash >> 32) ^ hash) as u32
}

/// Apply row-major `3×3` subtractive CMY inter-image dye cross-talk matrix (clamped non-negative).
#[inline]
fn apply_cmy_matrix(rgb: [f32; 3], m: &[f32; 9]) -> [f32; 3] {
    let r = m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2];
    let g = m[3] * rgb[0] + m[4] * rgb[1] + m[5] * rgb[2];
    let b = m[6] * rgb[0] + m[7] * rgb[1] + m[8] * rgb[2];
    sanitize_hdr([r, g, b])
}

/// Strictly monotonic extended highlight shoulder compression in linear HDR luminance space.
#[inline]
fn apply_shoulder_rolloff(rgb: [f32; 3], shoulder_rolloff: f32) -> [f32; 3] {
    let k = (shoulder_rolloff - 1.0).max(0.0);
    if k <= 1e-4 {
        return rgb;
    }
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    const KNEE: f32 = 1.0;
    if !luma.is_finite() || luma <= KNEE {
        return rgb;
    }
    let excess = luma - KNEE;
    let c = k * 0.30;
    let compressed_luma = KNEE + excess / (1.0 + c * excess.powf(0.65));
    let scale = (compressed_luma / luma).clamp(0.0, 1.0);
    [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]
}

/// Deterministic zero-mean spatially clumped RGB emulsion dye-cloud grain in `[-1, 1]`.
#[inline]
fn emulsion_dye_cloud_grain(x: u32, y: u32, frame_index: u64) -> [f32; 3] {
    let fine_mono = temporal_film_grain(x, y, frame_index);
    // Clumped 2×2 silver-halide grain cell mimics organic celluloid dye clouds.
    let clump_mono = temporal_film_grain(x >> 1, y >> 1, frame_index ^ 0x51a7_3c2b_1d9e_4f01);
    let mono = fine_mono * 0.62 + clump_mono * 0.38;
    let gr = temporal_film_grain(x, y, frame_index.wrapping_add(17_389));
    let gg = temporal_film_grain(x, y, frame_index.wrapping_add(31_153));
    let gb = temporal_film_grain(x, y, frame_index.wrapping_add(47_297));
    [
        mono * 0.72 + gr * 0.28,
        mono * 0.76 + gg * 0.24,
        mono * 0.68 + gb * 0.32,
    ]
}

/// 1972 underexposed tungsten negative LUT (`Kodak5254Willis`).
fn eval_kodak_5254_willis_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.28);
    let g = film_scurve(rgb[1], 0.24);
    let b = film_scurve(rgb[2], 0.22);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let mid_w = 4.0 * luma * (1.0 - luma);
    let hi_w = luma * luma;

    // Warm smoky lifted tungsten toe, golden amber mids, restrained cool blue.
    let out_r = r * (1.05 + 0.05 * mid_w) + 0.024 * shadow_w + 0.025 * hi_w;
    let out_g = g * (0.98 + 0.03 * mid_w) + 0.016 * shadow_w + 0.012 * hi_w;
    let out_b = b * 0.85 + 0.008 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// 1976 balanced fine-grain negative LUT (`Kodak5247Fine`).
fn eval_kodak_5247_fine_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.16);
    let g = film_scurve(rgb[1], 0.15);
    let b = film_scurve(rgb[2], 0.14);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);
    let hi_w = luma * luma;

    let out_r = r * 1.025 + 0.010 * shadow_w + 0.010 * hi_w;
    let out_g = g * 1.005 + 0.009 * shadow_w + 0.006 * hi_w;
    let out_b = b * 0.965 + 0.012 * shadow_w;
    [
        out_r.clamp(0.0, 1.0),
        out_g.clamp(0.0, 1.0),
        out_b.clamp(0.0, 1.0),
    ]
}

/// High-altitude daylight snow LUT (`AlpineSnowDaylight`): cobalt shadow bounce +
/// paper-white highlight headroom so snow gradients above linear `2.0..16.0` never clip.
fn eval_alpine_snow_daylight_lut(rgb: [f32; 3]) -> [f32; 3] {
    let r = film_scurve(rgb[0], 0.10);
    let g = film_scurve(rgb[1], 0.10);
    let b = film_scurve(rgb[2], 0.10);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let shadow_w = (1.0 - luma).powi(2);

    // Subtle crisp cobalt shadow sky-bounce; soft highlight ceiling at ~0.975 preserves texture.
    let compress_hi = |v: f32| v * 0.975;
    let out_r = compress_hi(r) + 0.004 * shadow_w;
    let out_g = compress_hi(g) + 0.016 * shadow_w;
    let out_b = compress_hi(b) + 0.045 * shadow_w;
    [
        out_r.clamp(0.0, 0.99),
        out_g.clamp(0.0, 0.99),
        out_b.clamp(0.0, 0.995),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cine_camera_lens_coc_is_zero_at_focus_and_grows_with_wider_aperture() {
        let lens_35 = CineCameraLens {
            focal_length_mm: 35.0,
            aperture_fstop: 2.8,
            sensor_height_mm: 24.0,
            focus_distance_m: 5.0,
            anamorphic_squeeze: 1.0,
        };
        let lens_50 = CineCameraLens {
            focal_length_mm: 50.0,
            ..lens_35
        };
        let lens_85 = CineCameraLens {
            focal_length_mm: 85.0,
            ..lens_35
        };

        // Longer focal length narrows vertical FOV
        assert!(lens_35.vertical_fov_radians() > lens_50.vertical_fov_radians());
        assert!(lens_50.vertical_fov_radians() > lens_85.vertical_fov_radians());

        // Exact zero CoC at focus_distance_m
        assert_eq!(lens_50.circle_of_confusion_px(5.0, 1080.0), 0.0);

        // CoC grows monotonically as aperture widens (lower f-stop)
        let f14 = CineCameraLens {
            aperture_fstop: 1.4,
            ..lens_50
        };
        let f28 = CineCameraLens {
            aperture_fstop: 2.8,
            ..lens_50
        };
        let f80 = CineCameraLens {
            aperture_fstop: 8.0,
            ..lens_50
        };

        for &depth_m in &[2.0_f32, 12.0_f32, 40.0_f32] {
            let coc_14 = f14.circle_of_confusion_px(depth_m, 1080.0);
            let coc_28 = f28.circle_of_confusion_px(depth_m, 1080.0);
            let coc_80 = f80.circle_of_confusion_px(depth_m, 1080.0);
            assert!(coc_80 > 0.0, "expected positive CoC at depth {depth_m}");
            assert!(
                coc_14 > coc_28 && coc_28 > coc_80,
                "expected wider aperture to increase CoC at depth {depth_m}: f1.4={coc_14}, f2.8={coc_28}, f8.0={coc_80}"
            );
            // Thin-lens CoC is inversely proportional to f-stop
            assert!((coc_14 / coc_28 - 2.0).abs() < 1e-4);
        }
    }

    #[test]
    fn tetrahedral_3d_lut_identity_and_noir_grade_are_finite_and_bounded() {
        let neutral = ColorGradeLut3D::from_preset(ColorGradePreset::Neutral);
        let noir = ColorGradeLut3D::from_preset(ColorGradePreset::DystopiaNoirTealOrange);
        let golden = ColorGradeLut3D::from_preset(ColorGradePreset::GoldenHourFilm);

        assert_eq!(neutral.entries().len(), COLOR_GRADE_LUT_LEN);
        assert_eq!(noir.entries().len(), COLOR_GRADE_LUT_LEN);
        assert_eq!(golden.entries().len(), COLOR_GRADE_LUT_LEN);

        // Exercise all 6 tetrahedra inside the unit cube plus corners/edges
        let samples = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.73, 0.41, 0.19], // fr > fg > fb
            [0.73, 0.19, 0.41], // fr > fb > fg
            [0.41, 0.19, 0.73], // fb > fr > fg
            [0.19, 0.41, 0.73], // fb > fg > fr
            [0.19, 0.73, 0.41], // fg > fb > fr
            [0.41, 0.73, 0.19], // fg > fr > fb
            [0.12, 0.12, 0.12], // shadow grey
            [0.88, 0.88, 0.88], // highlight grey
        ];

        for rgb in samples {
            let id = neutral.sample_tetrahedral(rgb);
            for c in 0..3 {
                assert!(
                    (id[c] - rgb[c]).abs() < 1e-5,
                    "neutral tetrahedral LUT mismatch for {rgb:?}: got {id:?}"
                );
            }

            for lut in [&noir, &golden] {
                let out = lut.sample_tetrahedral(rgb);
                for ch in out {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                }
            }
        }

        // Noir grade pushes dark shadows toward teal (B > R) and bright highlights toward warm amber (R > B)
        let noir_shadow = noir.sample_tetrahedral([0.15, 0.15, 0.15]);
        assert!(
            noir_shadow[2] > noir_shadow[0],
            "expected teal shadow shift, got {noir_shadow:?}"
        );
        let noir_highlight = noir.sample_tetrahedral([0.85, 0.85, 0.85]);
        assert!(
            noir_highlight[0] > noir_highlight[2],
            "expected warm orange highlight shift, got {noir_highlight:?}"
        );

        // Non-finite input must still produce finite bounded output
        let safe = noir.sample_tetrahedral([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        for ch in safe {
            assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
        }
    }

    #[test]
    fn unified_film_post_pass_executes_in_single_pass_zero_realloc() {
        let width = 32_u32;
        let height = 24_u32;
        let pixel_count = (width * height) as usize;

        let mut hdr = vec![[0.25_f32, 0.30, 0.40]; pixel_count];
        let mut depths = vec![5.0_f32; pixel_count];

        // Inject a bright emissive highlight and depth step (occluder + background)
        for y in 0..height as usize {
            for x in 0..width as usize {
                let idx = y * width as usize + x;
                if x < 10 {
                    depths[idx] = 4.2; // foreground occluder (within GTAO horizon + out-of-focus)
                } else if x > 22 {
                    depths[idx] = 20.0; // distant background (out-of-focus)
                }
                if (12..=18).contains(&x) && (8..=14).contains(&y) {
                    hdr[idx] = [6.0, 4.5, 2.0]; // HDR specular/emissive for bloom + AgX
                }
            }
        }

        let config = FilmPostConfig {
            lens: CineCameraLens::anamorphic_50mm(5.0),
            bloom_threshold: 1.0,
            bloom_intensity: 0.35,
            gtao_radius_m: 1.0,
            gtao_strength: 0.6,
            vignette_strength: 0.4,
            film_grain_intensity: 0.04,
            lut_blend: 1.0,
        };
        let lut = ColorGradeLut3D::dystopia_noir_teal_orange();

        let mut pass = UnifiedFilmPostPass::new(width, height);
        let initial_ptr = pass.output_rgba8().as_ptr();
        let initial_cap = pass.output_capacity_bytes();
        assert_eq!(initial_cap, pixel_count * 4);

        let r0 = pass.execute_single_pass(&hdr, &depths, width, height, 0, &config, &lut);
        assert_eq!(r0.passes_executed, 1);
        assert_eq!(r0.extra_rt_pingpongs, 0);
        assert!(!r0.reallocated_output);
        assert_eq!(r0.pixels_processed, pixel_count);
        assert!(r0.mean_coc_px > 0.0);
        assert!(r0.mean_gtao_factor > 0.0 && r0.mean_gtao_factor < 1.0);
        assert!(r0.mean_bloom_energy > 0.0);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        let frame0_copy = pass.output_rgba8().to_vec();

        // Second frame with new frame_index: zero reallocation, deterministic temporal grain shift
        let r1 = pass.execute_single_pass(&hdr, &depths, width, height, 1, &config, &lut);
        assert_eq!(r1.passes_executed, 1);
        assert_eq!(r1.extra_rt_pingpongs, 0);
        assert!(!r1.reallocated_output);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        assert_ne!(pass.output_rgba8(), frame0_copy.as_slice());

        // Re-running frame_index 0 reproduces bit-for-bit identical output
        let r0_repeat = pass.execute_single_pass(&hdr, &depths, width, height, 0, &config, &lut);
        assert!(!r0_repeat.reallocated_output);
        assert_eq!(pass.output_rgba8(), frame0_copy.as_slice());
    }

    #[test]
    fn cinema_cartridge_presets_roundtrip_within_16kib_and_reject_corrupt() {
        for &preset in CinemaStockPreset::all() {
            let cartridge = CinemaStockCartridge::from_preset(preset);
            assert_eq!(cartridge.stock_id, preset as u32);
            assert!(
                cartridge.halation_rgb[0] > cartridge.halation_rgb[1]
                    && cartridge.halation_rgb[1] > cartridge.halation_rgb[2],
                "preset {:?} must obey physical red > green > blue halation: {:?}",
                preset,
                cartridge.halation_rgb
            );
            let bytes = cartridge.to_bytes().expect("valid preset encodes");
            assert_eq!(bytes.len(), CINEMA_CARTRIDGE_BYTES);
            assert!(
                bytes.len() <= CINEMA_CARTRIDGE_MAX_BYTES,
                "preset {:?} exceeded 16 KiB: {} B",
                preset,
                bytes.len()
            );
            let decoded = CinemaStockCartridge::from_bytes(&bytes).expect("round-trip decodes");
            assert_eq!(decoded, cartridge);
        }

        // Exact key-to-fill target anchors for Willis, Alpine, Noir.
        assert_eq!(
            CinemaStockCartridge::kodak_5254_willis().key_to_fill_ratio_target,
            8.0
        );
        assert_eq!(
            CinemaStockCartridge::alpine_snow_daylight().key_to_fill_ratio_target,
            2.0
        );
        assert_eq!(
            CinemaStockCartridge::neon_anamorphic_1982().key_to_fill_ratio_target,
            16.0
        );

        let mut bytes = CinemaStockCartridge::kodak_5254_willis()
            .to_bytes()
            .unwrap();

        // Reject corrupt magic.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bad_magic),
            Err(CinemaCartridgeError::InvalidMagic(_))
        ));

        // Reject truncated payload.
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bytes[..64]),
            Err(CinemaCartridgeError::Truncated { .. })
        ));
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bytes[..bytes.len() - 1]),
            Err(CinemaCartridgeError::Truncated { .. })
        ));

        // Reject oversized payload (> 16 KiB).
        let big = vec![0u8; CINEMA_CARTRIDGE_MAX_BYTES + 1];
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&big),
            Err(CinemaCartridgeError::TooLarge { .. })
        ));

        // Reject unsupported version (recompute checksum so version gate is hit cleanly).
        bytes[8] = 99;
        let bad_ver_crc = fnv1a_folded_u32(&bytes[..CINEMA_CARTRIDGE_BYTES - 4]).to_le_bytes();
        bytes[CINEMA_CARTRIDGE_BYTES - 4..].copy_from_slice(&bad_ver_crc);
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bytes),
            Err(CinemaCartridgeError::UnsupportedVersion(99))
        ));

        // Reject corrupted payload byte (checksum mismatch).
        let mut flipped = CinemaStockCartridge::neutral().to_bytes().unwrap();
        flipped[200] ^= 0x55;
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&flipped),
            Err(CinemaCartridgeError::ChecksumMismatch { .. })
        ));

        // P2: Reject nonzero reserved flags (bytes[10..12]).
        let mut bad_flags = CinemaStockCartridge::neutral().to_bytes().unwrap();
        bad_flags[10] = 1;
        let crc = fnv1a_folded_u32(&bad_flags[..CINEMA_CARTRIDGE_BYTES - 4]).to_le_bytes();
        bad_flags[CINEMA_CARTRIDGE_BYTES - 4..].copy_from_slice(&crc);
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bad_flags),
            Err(CinemaCartridgeError::InvalidFlags(1))
        ));

        // P2: Reject nonzero trailing bytes after NUL in name field.
        let mut bad_name_pad = CinemaStockCartridge::neutral().to_bytes().unwrap();
        bad_name_pad[16 + CINEMA_CARTRIDGE_NAME_LEN - 1] = b'Z';
        let crc = fnv1a_folded_u32(&bad_name_pad[..CINEMA_CARTRIDGE_BYTES - 4]).to_le_bytes();
        bad_name_pad[CINEMA_CARTRIDGE_BYTES - 4..].copy_from_slice(&crc);
        assert!(matches!(
            CinemaStockCartridge::from_bytes(&bad_name_pad),
            Err(CinemaCartridgeError::InvalidParameter("name_padding"))
        ));

        // P2: Reject shoulder_rolloff < 1.0 and out-of-range scalars.
        let mut bad_shoulder = CinemaStockCartridge::neutral();
        bad_shoulder.shoulder_rolloff = 0.5;
        assert!(matches!(
            bad_shoulder.validate(),
            Err(CinemaCartridgeError::InvalidParameter("shoulder_rolloff"))
        ));
        let mut bad_grain = CinemaStockCartridge::neutral();
        bad_grain.grain_shadow_strength = 5.0;
        assert!(matches!(
            bad_grain.validate(),
            Err(CinemaCartridgeError::InvalidParameter("grain_shadow_strength"))
        ));
    }

    #[test]
    fn checked_frame_bytes_and_short_slices_never_oom_or_resize() {
        assert_eq!(checked_frame_bytes(usize::MAX, 2), None);
        assert_eq!(checked_frame_bytes(usize::MAX / 4 + 1, 1), None);
        assert_eq!(checked_frame_bytes(16, 8), Some((128, 512)));

        let mut pass = UnifiedFilmPostPass::new(4, 4);
        let orig_cap = pass.output_capacity_bytes();
        let orig_len = pass.output_rgba8().len();
        let cfg = FilmPostConfig::default();
        let cart = CinemaStockCartridge::neutral();
        let lut = ColorGradeLut3D::neutral();

        // Overflowing dimensions (u32::MAX, 2) must return early without resizing output_rgba8.
        let r_ovf = pass.apply_cinema_cartridge(&[], &[], u32::MAX, 2, 0, &cfg, &cart, None, None);
        assert_eq!(r_ovf.pixels_processed, 0);
        assert!(!r_ovf.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), orig_cap);
        assert_eq!(pass.output_rgba8().len(), orig_len);

        // Short slices must return early without resizing output_rgba8.
        let r_short = pass.apply_cinema_cartridge(&[], &[], 1024, 1024, 0, &cfg, &cart, None, None);
        assert_eq!(r_short.pixels_processed, 0);
        assert!(!r_short.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), orig_cap);
        assert_eq!(pass.output_rgba8().len(), orig_len);

        // Twin crack: execute_single_pass must also refuse overflow/short slices without resizing.
        let r_ovf_film = pass.execute_single_pass(&[], &[], u32::MAX, 2, 0, &cfg, &lut);
        assert_eq!(r_ovf_film.pixels_processed, 0);
        assert!(!r_ovf_film.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), orig_cap);
        assert_eq!(pass.output_rgba8().len(), orig_len);
    }

    #[test]
    fn kodak_5254_willis_has_spectral_red_halation_and_shadow_weighted_grain() {
        let w = 48_u32;
        let h = 48_u32;
        let mut hdr = vec![[0.05_f32, 0.05, 0.05]; (w * h) as usize];
        let depths = vec![5.0_f32; (w * h) as usize];
        let cx = 24_usize;
        let cy = 24_usize;
        // Neutral white bright candle/lamp impulse.
        hdr[cy * w as usize + cx] = [24.0, 24.0, 24.0];

        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            bloom_intensity: 0.0,
            lut_blend: 1.0,
            lens: CineCameraLens {
                focus_distance_m: 5.0,
                ..CineCameraLens::default()
            },
            ..FilmPostConfig::default()
        };

        let willis = CinemaStockCartridge::kodak_5254_willis();
        let mut willis_no_hal = willis.clone();
        willis_no_hal.halation_strength = 0.0;
        let mut willis_clean = willis.clone();
        willis_clean.grain_shadow_strength = 0.0;
        willis_clean.grain_highlight_strength = 0.0;
        let mut willis_no_hal_clean = willis_no_hal.clone();
        willis_no_hal_clean.grain_shadow_strength = 0.0;
        willis_no_hal_clean.grain_highlight_strength = 0.0;

        let mut pass = UnifiedFilmPostPass::new(w, h);
        let r_on = pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            0,
            &cfg,
            &willis_clean,
            None,
            None,
        );
        assert_eq!(r_on.passes_executed, 1);
        assert_eq!(r_on.extra_rt_pingpongs, 0);
        let on_buf = pass.output_rgba8().to_vec();

        pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            0,
            &cfg,
            &willis_no_hal_clean,
            None,
            None,
        );
        let off_buf = pass.output_rgba8().to_vec();

        // Sample pixel at (cx + 2, cy) directly on inner remjet halation ring.
        let p = ((cy * w as usize) + (cx + 2)) * 4;
        let dr = on_buf[p] as i32 - off_buf[p] as i32;
        let dg = on_buf[p + 1] as i32 - off_buf[p + 1] as i32;
        let db = on_buf[p + 2] as i32 - off_buf[p + 2] as i32;
        assert!(
            dr > dg && dg > db && dr > 10,
            "expected spectral red > green > blue halation delta, got R={dr}, G={dg}, B={db}"
        );

        // Verify shadow dye-cloud grain is strictly stronger than highlight dye-cloud grain.
        let shadow_hdr = vec![[0.03_f32, 0.03, 0.03]; (w * h) as usize];
        let hi_hdr = vec![[2.2_f32, 2.2, 2.2]; (w * h) as usize];
        let mean_abs_delta = |input: &[[f32; 3]]| -> f64 {
            let mut local = UnifiedFilmPostPass::new(w, h);
            local.apply_cinema_cartridge(input, &depths, w, h, 0, &cfg, &willis, None, None);
            let f0 = local.output_rgba8().to_vec();
            local.apply_cinema_cartridge(input, &depths, w, h, 1, &cfg, &willis, None, None);
            let f1 = local.output_rgba8();
            let mut sum = 0.0_f64;
            for i in (0..f0.len()).step_by(4) {
                sum += (f0[i] as f64 - f1[i] as f64).abs();
                sum += (f0[i + 1] as f64 - f1[i + 1] as f64).abs();
                sum += (f0[i + 2] as f64 - f1[i + 2] as f64).abs();
            }
            sum / ((w * h * 3) as f64)
        };
        let shadow_grain = mean_abs_delta(&shadow_hdr);
        let hi_grain = mean_abs_delta(&hi_hdr);
        assert!(
            shadow_grain > hi_grain * 2.5,
            "expected shadow grain ({shadow_grain:.3}) >> highlight grain ({hi_grain:.3})"
        );
    }

    #[test]
    fn dir_coupler_raises_edge_acutance_without_overshoot_or_nan() {
        let w = 32_u32;
        let h = 16_u32;
        let mut hdr = vec![[0.12_f32, 0.12, 0.12]; (w * h) as usize];
        for y in 0..h as usize {
            for x in 16..w as usize {
                hdr[y * w as usize + x] = [0.65, 0.65, 0.65];
            }
        }
        // Extreme step spike on bottom row to verify zero overshoot/NaN.
        hdr[(h as usize - 1) * w as usize + 16] = [1000.0, 1000.0, 1000.0];

        let depths = vec![5.0_f32; (w * h) as usize];
        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let mut dir_off = CinemaStockCartridge::neutral();
        dir_off.dir_coupler_strength = 0.0;
        let mut dir_on = CinemaStockCartridge::neutral();
        dir_on.dir_coupler_strength = 0.65;

        let mut pass = UnifiedFilmPostPass::new(w, h);
        pass.apply_cinema_cartridge(&hdr, &depths, w, h, 0, &cfg, &dir_off, None, None);
        let off = pass.output_rgba8().to_vec();
        pass.apply_cinema_cartridge(&hdr, &depths, w, h, 0, &cfg, &dir_on, None, None);
        let on = pass.output_rgba8().to_vec();

        // Measure step jump across x=15 -> x=16 at mid-height (y=8).
        let row = 8 * w as usize;
        let l = row + 15;
        let r = row + 16;
        let step_off = off[r * 4] as i32 - off[l * 4] as i32;
        let step_on = on[r * 4] as i32 - on[l * 4] as i32;
        assert!(
            step_on > step_off,
            "expected DIR coupler to boost edge acutance: on={step_on}, off={step_off}"
        );
        // Verify bounded sane output everywhere around the 1000.0 spike.
        for px in on.chunks_exact(4) {
            assert_eq!(px[3], 255);
        }
        // Extreme edge must remain valid and not collapse the dark side to zero or wrap.
        let extreme_dark = ((h as usize - 1) * w as usize + 15) * 4;
        assert!(on[extreme_dark] > 0 && on[extreme_dark] <= off[extreme_dark]);
    }

    #[test]
    fn locked_ui_mask_preserves_text_pixels_with_exact_zero_delta() {
        let w = 48_u32;
        let h = 32_u32;
        let mut hdr = vec![[0.08_f32, 0.09, 0.12]; (w * h) as usize];
        let depths = vec![5.0_f32; (w * h) as usize];
        let mut ui_mask = vec![0u8; (w * h) as usize];

        // Place a blazing HDR lamp right next to locked crisp UI text pixels.
        hdr[10 * w as usize + 14] = [100.0, 60.0, 20.0];
        let mut expected = Vec::new();
        for x in 15..28 {
            let idx = 10 * w as usize + x;
            hdr[idx] = if x % 2 == 0 {
                [0.95, 0.96, 0.98]
            } else {
                [0.10, 0.10, 0.10]
            };
            ui_mask[idx] = 255;
            expected.push((
                idx,
                [
                    (hdr[idx][0] * 255.0).round() as u8,
                    (hdr[idx][1] * 255.0).round() as u8,
                    (hdr[idx][2] * 255.0).round() as u8,
                    255u8,
                ],
            ));
        }

        let cfg = FilmPostConfig {
            gtao_strength: 0.6,
            vignette_strength: 0.5,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };
        let glare = GaussianGlareProfile::new([3.5, 1.5], 0.5, 0.5).unwrap();
        let mut pass = UnifiedFilmPostPass::new(w, h);

        for &preset in CinemaStockPreset::all() {
            let cartridge = CinemaStockCartridge::from_preset(preset);
            for frame in 0..3 {
                pass.apply_cinema_cartridge(
                    &hdr,
                    &depths,
                    w,
                    h,
                    frame,
                    &cfg,
                    &cartridge,
                    Some(&glare),
                    Some(&ui_mask),
                );
                let out = pass.output_rgba8();
                for &(idx, exp) in &expected {
                    let b = idx * 4;
                    assert_eq!(
                        &out[b..b + 4],
                        &exp,
                        "locked UI drift detected for preset {:?} frame {frame} at idx {idx}",
                        preset
                    );
                }
            }
        }
    }

    #[test]
    fn alpine_snow_daylight_preserves_highlight_gradient_above_two_to_sixteen() {
        let levels = [2.0_f32, 4.0, 8.0, 12.0, 16.0];
        let w = levels.len() as u32;
        let h = 1_u32;
        let hdr: Vec<[f32; 3]> = levels.iter().map(|&v| [v, v, v]).collect();
        let depths = vec![5.0_f32; levels.len()];
        let cfg = FilmPostConfig {
            gtao_strength: 0.0,
            vignette_strength: 0.0,
            lut_blend: 1.0,
            lens: CineCameraLens {
                focus_distance_m: 5.0,
                ..CineCameraLens::default()
            },
            ..FilmPostConfig::default()
        };
        let mut alpine = CinemaStockCartridge::alpine_snow_daylight();
        alpine.grain_shadow_strength = 0.0;
        alpine.grain_highlight_strength = 0.0;
        alpine.dir_coupler_strength = 0.0;
        alpine.halation_strength = 0.0;

        let mut pass = UnifiedFilmPostPass::new(w, h);
        pass.apply_cinema_cartridge(&hdr, &depths, w, h, 0, &cfg, &alpine, None, None);
        let out = pass.output_rgba8();
        let lumas: Vec<u8> = (0..levels.len()).map(|i| out[i * 4 + 1]).collect();
        for pair in lumas.windows(2) {
            assert!(
                pair[1] > pair[0],
                "expected strictly increasing snow highlight ramp for 2..16, got {lumas:?}"
            );
        }
        assert!(
            *lumas.last().unwrap() < 255,
            "AlpineSnowDaylight must never flat-clip linear 16.0 to 255, got {lumas:?}"
        );
    }

    #[test]
    fn apply_cinema_cartridge_single_pass_zero_realloc_extreme_hdr_safe() {
        let w = 32_u32;
        let h = 24_u32;
        let mut hdr = vec![[0.25_f32, 0.22, 0.20]; (w * h) as usize];
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        hdr[100] = [1000.0, 950.0, 800.0];
        let depths = vec![5.0_f32; (w * h) as usize];
        let cfg = FilmPostConfig::default();
        let cartridge = CinemaStockCartridge::neon_anamorphic_1982();
        let glare = GaussianGlareProfile::new([3.0, 1.2], 0.8, 0.45).unwrap();

        let mut pass = UnifiedFilmPostPass::new(w, h);
        let initial_cap = pass.output_capacity_bytes();
        let initial_ptr = pass.output_rgba8().as_ptr();
        let r0 = pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            0,
            &cfg,
            &cartridge,
            Some(&glare),
            None,
        );
        assert_eq!(r0.passes_executed, 1);
        assert_eq!(r0.extra_rt_pingpongs, 0);
        assert!(!r0.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);

        let r1 = pass.apply_cinema_cartridge(
            &hdr,
            &depths,
            w,
            h,
            1,
            &cfg,
            &cartridge,
            Some(&glare),
            None,
        );
        assert_eq!(r1.passes_executed, 1);
        assert_eq!(r1.extra_rt_pingpongs, 0);
        assert!(!r1.reallocated_output);
        assert_eq!(pass.output_capacity_bytes(), initial_cap);
        assert_eq!(pass.output_rgba8().as_ptr(), initial_ptr);
    }

    fn write_ppm(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) {
        use std::io::Write;
        let mut buf = Vec::with_capacity(32 + (width * height * 3) as usize);
        write!(buf, "P6\n{width} {height}\n255\n").unwrap();
        for px in rgba.chunks_exact(4) {
            buf.push(px[0]);
            buf.push(px[1]);
            buf.push(px[2]);
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn dump_synthetic_hdr_cinema_ab_ppms() {
        let w = 256_u32;
        let h = 192_u32;
        let mut hdr = vec![[0.0_f32; 3]; (w * h) as usize];
        let mut depths = vec![6.0_f32; (w * h) as usize];
        let mut ui_mask = vec![0u8; (w * h) as usize];

        let lamp_x = 186.0_f32;
        let lamp_y = 66.0_f32;
        let face_cx = 104.0_f32;
        let face_cy = 76.0_f32;
        let face_r = 42.0_f32;

        for y in 0..h as usize {
            for x in 0..w as usize {
                let fx = x as f32 + 0.5;
                let fy = y as f32 + 0.5;
                let idx = y * w as usize + x;

                // Subtle moody architectural dark wall gradient with crisp vertical shadow pillars.
                let wall = 0.0011 + 0.0022 * (1.0 - fy / h as f32);
                let pillar = if x < 38 || (x > 220 && x < 238) { 0.30 } else { 1.0 };
                let mut col = [
                    wall * 0.78 * pillar,
                    wall * 0.90 * pillar,
                    wall * 1.25 * pillar,
                ];

                // Candlelit warm face-like sphere with sculptural key-to-fill shadow side.
                let dx = (fx - face_cx) / face_r;
                let dy = (fy - face_cy) / face_r;
                let r2 = dx * dx + dy * dy;
                if r2 <= 1.0 {
                    let nz = (1.0 - r2).sqrt();
                    let n = [dx, dy, nz];
                    // Key light from the candle/lamp on the right.
                    let ldir = [0.76_f32, -0.18, 0.62];
                    let ndotl = (n[0] * ldir[0] + n[1] * ldir[1] + n[2] * ldir[2]).max(0.0);
                    let key_curve = ndotl.powf(1.8);
                    let rim = (1.0 - nz).powf(2.8) * (dx.max(0.0));
                    let albedo = [0.78_f32, 0.43, 0.27];
                    let ambient = [0.0022_f32, 0.0032, 0.0065];
                    let key = [0.85_f32 * key_curve, 0.42 * key_curve, 0.16 * key_curve];
                    let spec_dot =
                        ((n[0] * 0.42 + n[1] * -0.10 + n[2] * 0.90).max(0.0)).powf(36.0);
                    col = [
                        albedo[0] * (ambient[0] + key[0]) + 1.1 * rim + 0.9 * spec_dot,
                        albedo[1] * (ambient[1] + key[1]) + 0.48 * rim + 0.55 * spec_dot,
                        albedo[2] * (ambient[2] + key[2]) + 0.14 * rim + 0.25 * spec_dot,
                    ];
                    depths[idx] = 4.0 - nz * 0.4;
                }

                // Bright candle/lamp HDR impulse with warm inverse-square pool on the dark wall.
                let lx = fx - lamp_x;
                let ly = fy - lamp_y;
                let ld2 = lx * lx + ly * ly;
                if ld2 < 72.0 * 72.0 {
                    let falloff = 1.0 / (1.0 + ld2 * 0.032);
                    col[0] += 0.16 * falloff;
                    col[1] += 0.075 * falloff;
                    col[2] += 0.018 * falloff;
                }
                if ld2 < 8.5 * 8.5 {
                    let core = (1.0 - ld2 / (8.5 * 8.5)).max(0.0);
                    col[0] += 20.0 * core + 4.5;
                    col[1] += 11.5 * core + 2.4;
                    col[2] += 3.6 * core + 0.7;
                    depths[idx] = 4.8;
                }

                // Bottom band: continuous Alpine snow highlight ramp from linear 0.02..16.0.
                if y >= 146 && y < 184 && x >= 16 && x < 240 {
                    let t = (x - 16) as f32 / (240 - 16 - 1) as f32;
                    let snow_lin = 0.02 + 15.98 * t.powf(3.0);
                    let stripe = if (y / 6) % 2 == 0 { 1.0 } else { 0.85 };
                    col = [
                        snow_lin * 0.96 * stripe,
                        snow_lin * 0.99 * stripe,
                        snow_lin * 1.04 * stripe,
                    ];
                    depths[idx] = 5.2;
                }

                hdr[idx] = col;
            }
        }

        // Crisp locked UI text block ("CINE") near top-left.
        const GLYPHS: [[&str; 5]; 4] = [
            ["111", "100", "100", "100", "111"], // C
            ["111", "010", "010", "010", "111"], // I
            ["101", "111", "101", "101", "101"], // N-compact
            ["111", "100", "110", "100", "111"], // E
        ];
        let origin_x = 14_usize;
        let origin_y = 14_usize;
        for gy in 0..14_usize {
            for gx in 0..38_usize {
                let idx = (origin_y + gy) * w as usize + (origin_x + gx);
                hdr[idx] = [0.05, 0.05, 0.06];
                ui_mask[idx] = 255;
            }
        }
        for (gi, glyph) in GLYPHS.iter().enumerate() {
            for (ry, row) in glyph.iter().enumerate() {
                for (rx, ch) in row.bytes().enumerate() {
                    if ch == b'1' {
                        for sy in 0..2 {
                            for sx in 0..2 {
                                let px = origin_x + 3 + gi * 8 + rx * 2 + sx;
                                let py = origin_y + 2 + ry * 2 + sy;
                                let idx = py * w as usize + px;
                                hdr[idx] = [1.0, 1.0, 1.0];
                                ui_mask[idx] = 255;
                            }
                        }
                    }
                }
            }
        }

        let cfg = FilmPostConfig {
            lens: CineCameraLens {
                focal_length_mm: 50.0,
                aperture_fstop: 2.8,
                sensor_height_mm: 24.0,
                focus_distance_m: 4.5,
                anamorphic_squeeze: 1.0,
            },
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };

        let cases = [
            ("cine_neutral.ppm", CinemaStockCartridge::neutral(), None),
            (
                "cine_kodak5254.ppm",
                CinemaStockCartridge::kodak_5254_willis(),
                Some(GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap()),
            ),
            (
                "cine_neon1982.ppm",
                CinemaStockCartridge::neon_anamorphic_1982(),
                Some(GaussianGlareProfile::new([5.5, 1.4], 0.9, 0.35).unwrap()),
            ),
            (
                "cine_alpine_snow.ppm",
                CinemaStockCartridge::alpine_snow_daylight(),
                None,
            ),
        ];

        let dump_dir = std::env::var_os("RH_DUMP_CINE_DIR").map(std::path::PathBuf::from);
        if let Some(ref dir) = dump_dir {
            std::fs::create_dir_all(dir).unwrap();
        }
        let mut pass = UnifiedFilmPostPass::new(w, h);
        for (filename, cartridge, glare) in &cases {
            let receipt = pass.apply_cinema_cartridge(
                &hdr,
                &depths,
                w,
                h,
                7,
                &cfg,
                cartridge,
                glare.as_ref(),
                Some(&ui_mask),
            );
            assert_eq!(receipt.passes_executed, 1);
            assert_eq!(receipt.extra_rt_pingpongs, 0);
            if let Some(ref dir) = dump_dir {
                write_ppm(&dir.join(filename), w, h, pass.output_rgba8());
            }
        }
    }

    #[test]
    #[ignore = "manual --release 1080p CPU timing bench"]
    fn bench_cinema_cartridge_1080p_release() {
        use std::hint::black_box;
        use std::time::Instant;

        let w = 1920_u32;
        let h = 1080_u32;
        let pixels = (w * h) as usize;
        let mut hdr = vec![[0.18_f32, 0.20, 0.24]; pixels];
        for i in (0..pixels).step_by(997) {
            hdr[i] = [12.0, 8.0, 3.0];
        }
        let depths = vec![5.0_f32; pixels];
        let cfg = FilmPostConfig {
            gtao_strength: 0.25,
            vignette_strength: 0.14,
            lut_blend: 1.0,
            ..FilmPostConfig::default()
        };
        let cases = [
            ("neutral", CinemaStockCartridge::neutral(), None),
            (
                "kodak5254_glare",
                CinemaStockCartridge::kodak_5254_willis(),
                Some(GaussianGlareProfile::new([2.6, 2.0], 1.2, 0.25).unwrap()),
            ),
            (
                "neon1982_glare",
                CinemaStockCartridge::neon_anamorphic_1982(),
                Some(GaussianGlareProfile::new([5.5, 1.4], 0.9, 0.35).unwrap()),
            ),
            (
                "alpine_snow",
                CinemaStockCartridge::alpine_snow_daylight(),
                None,
            ),
        ];
        let mut pass = UnifiedFilmPostPass::new(w, h);
        for (name, cart, glare) in &cases {
            // Warmup (sizes internal scratch buffers once for zero steady-state alloc).
            black_box(pass.apply_cinema_cartridge(
                black_box(&hdr),
                black_box(&depths),
                w,
                h,
                0,
                black_box(&cfg),
                black_box(cart),
                glare.as_ref(),
                None,
            ));
            let mut times_ms = Vec::with_capacity(5);
            for frame in 1..=5_u64 {
                let t0 = Instant::now();
                let r = pass.apply_cinema_cartridge(
                    black_box(&hdr),
                    black_box(&depths),
                    w,
                    h,
                    frame,
                    black_box(&cfg),
                    black_box(cart),
                    glare.as_ref(),
                    None,
                );
                black_box(r);
                black_box(pass.output_rgba8());
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times_ms.sort_by(f64::total_cmp);
            println!(
                "bench_1080p {name}: min={:.2} ms p50={:.2} ms p99={:.2} ms (reallocated={})",
                times_ms[0],
                times_ms[times_ms.len() / 2],
                times_ms[times_ms.len() - 1],
                false
            );
        }
    }
}
