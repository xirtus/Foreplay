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

        let c000 = self.fetch(r0, g0, b0);
        let c111 = self.fetch(r1, g1, b1);

        let (c_a, c_b, w0, w1, w2, w3) = if fr >= fg {
            if fg >= fb {
                // fr >= fg >= fb
                (
                    self.fetch(r1, g0, b0),
                    self.fetch(r1, g1, b0),
                    1.0 - fr,
                    fr - fg,
                    fg - fb,
                    fb,
                )
            } else if fr >= fb {
                // fr >= fb > fg
                (
                    self.fetch(r1, g0, b0),
                    self.fetch(r1, g0, b1),
                    1.0 - fr,
                    fr - fb,
                    fb - fg,
                    fg,
                )
            } else {
                // fb > fr >= fg
                (
                    self.fetch(r0, g0, b1),
                    self.fetch(r1, g0, b1),
                    1.0 - fb,
                    fb - fr,
                    fr - fg,
                    fg,
                )
            }
        } else if fb >= fg {
            // fb >= fg > fr
            (
                self.fetch(r0, g0, b1),
                self.fetch(r0, g1, b1),
                1.0 - fb,
                fb - fg,
                fg - fr,
                fr,
            )
        } else if fb >= fr {
            // fg > fb >= fr
            (
                self.fetch(r0, g1, b0),
                self.fetch(r0, g1, b1),
                1.0 - fg,
                fg - fb,
                fb - fr,
                fr,
            )
        } else {
            // fg > fr > fb
            (
                self.fetch(r0, g1, b0),
                self.fetch(r1, g1, b0),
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
}

impl UnifiedFilmPostPass {
    /// Create a post-processor with a pre-allocated RGBA8 buffer for `width × height`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            output_rgba8: vec![0u8; bytes],
            gaussian_glare: GaussianGlarePass::default(),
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
        let pixel_count = w.saturating_mul(h);
        let required_bytes = pixel_count.saturating_mul(4);

        let prev_cap = output_rgba8.capacity();
        if output_rgba8.len() != required_bytes {
            output_rgba8.resize(required_bytes, 0);
        }
        let reallocated_output = output_rgba8.capacity() != prev_cap;

        if pixel_count == 0 || hdr_rgb.len() < pixel_count || depths_m.len() < pixel_count {
            return FilmPostReceipt {
                width,
                height,
                pixels_processed: 0,
                passes_executed: 1,
                extra_rt_pingpongs: 0,
                reallocated_output,
                mean_coc_px: 0.0,
                mean_gtao_factor: 1.0,
                mean_bloom_energy: 0.0,
                frame_index,
            };
        }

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
}
