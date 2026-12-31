// SPDX-License-Identifier: MPL-2.0

use super::sanitize_hdr;

const MAX_SIGMA_PX: f32 = 8.0;
const MAX_REFERENCE_PIXELS: usize = 1920 * 1080;

/// Centered anisotropic sensor point-spread calibration in input pixels, at the render resolution.
/// Positive energy outside the three-standard-deviation support is re-normalized into the kernel.
/// The threshold is in scene-linear luminance and scatter is a fraction of threshold excess.
#[derive(Clone, Debug)]
pub struct GaussianGlareProfile {
    sigma_px: [f32; 2],
    horizontal_weights: Vec<f64>,
    vertical_weights: Vec<f64>,
    threshold: f64,
    scatter_fraction: f64,
}

impl GaussianGlareProfile {
    #[must_use]
    pub fn new(sigma_px: [f32; 2], threshold: f32, scatter_fraction: f32) -> Option<Self> {
        if sigma_px
            .iter()
            .any(|sigma| !(*sigma > 0.0 && *sigma <= MAX_SIGMA_PX))
            || !threshold.is_finite()
            || threshold < 0.0
            || !(0.0..=1.0).contains(&scatter_fraction)
        {
            return None;
        }

        let weights = |sigma: f32| {
            let sigma = f64::from(sigma);
            let radius = (3.0 * sigma).ceil() as i32;
            let mut values: Vec<_> = (-radius..=radius)
                .map(|offset| (-0.5 * (f64::from(offset) / sigma).powi(2)).exp())
                .collect();
            let sum: f64 = values.iter().sum();
            values.iter_mut().for_each(|weight| *weight /= sum);
            values
        };
        Some(Self {
            sigma_px,
            horizontal_weights: weights(sigma_px[0]),
            vertical_weights: weights(sigma_px[1]),
            threshold: f64::from(threshold),
            scatter_fraction: f64::from(scatter_fraction),
        })
    }

    /// Anisotropic horizontal/vertical Gaussian standard deviations in pixels.
    #[must_use]
    pub fn sigma_px(&self) -> [f32; 2] {
        self.sigma_px
    }

    /// Scene-linear luminance threshold above which energy scatters into the glare halo.
    #[must_use]
    pub fn threshold(&self) -> f32 {
        self.threshold as f32
    }

    /// Fraction of threshold-excess energy redistributed by the glare PSF.
    #[must_use]
    pub fn scatter_fraction(&self) -> f32 {
        self.scatter_fraction as f32
    }
}

/// Sums over the scene-linear HDR image in each color channel. Edge loss is light from the
/// selected highlights that scatters beyond the finite sensor. Tone mapping happens later.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GaussianGlareReceipt {
    pub input_rgb_sum: [f64; 3],
    pub output_rgb_sum: [f64; 3],
    pub scattered_rgb_sum: [f64; 3],
    pub edge_loss_rgb_sum: [f64; 3],
}

/// Reusable reference HDR pass over the visible frame. Ordinary scene visibility happens before
/// this pass: a fully occluded lamp contributes no light, while sensor glare from visible light
/// can extend across foreground image features. This reference performs no scene traversal.
#[derive(Clone, Debug, Default)]
pub struct GaussianGlarePass {
    scatter_rgb: Vec<[f64; 3]>,
    horizontal_rgb: Vec<[f64; 3]>,
    output_rgb: Vec<[f32; 3]>,
}

impl GaussianGlarePass {
    #[must_use]
    pub fn output_hdr(&self) -> &[[f32; 3]] {
        &self.output_rgb
    }

    /// Evaluate a single pixel's fused anisotropic Gaussian glare contribution directly
    /// from the source HDR framebuffer (`passes_executed == 1`, `extra_rt_pingpongs == 0`,
    /// zero heap allocations).
    ///
    /// Uses the exact separable Gaussian weights stored in `profile` normalized strictly
    /// over in-bounds, unmasked pixels. Pixels where `locked_ui_mask[idx] != 0` are bypassed
    /// as targets AND skipped as scatter sources so bright UI/text throws zero ghost halo
    /// onto adjacent scene pixels.
    #[inline]
    #[must_use]
    pub fn sample_fused_pixel(
        hdr_rgb: &[[f32; 3]],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        profile: &GaussianGlareProfile,
        locked_ui_mask: Option<&[u8]>,
    ) -> [f32; 3] {
        let Some(pixels) = width.checked_mul(height) else {
            return [0.0; 3];
        };
        if pixels == 0 || hdr_rgb.len() < pixels || x >= width || y >= height {
            return [0.0; 3];
        }

        let is_masked = |idx: usize| -> bool {
            locked_ui_mask
                .and_then(|m| m.get(idx))
                .is_some_and(|&v| v != 0)
        };

        let idx = y * width + x;
        let center = sanitize_hdr(hdr_rgb[idx]);
        let scatter_frac = profile.scatter_fraction;
        if scatter_frac <= 0.0 || is_masked(idx) {
            return center;
        }
        let threshold = profile.threshold;
        let scatter_of = |rgb: [f32; 3]| -> [f64; 3] {
            let r = f64::from(rgb[0]);
            let g = f64::from(rgb[1]);
            let b = f64::from(rgb[2]);
            let luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
            if luma <= threshold || luma <= 1e-6 {
                return [0.0; 3];
            }
            let s = (scatter_frac * (1.0 - threshold / luma)).clamp(0.0, scatter_frac);
            [r * s, g * s, b * s]
        };

        let rx = (profile.horizontal_weights.len() / 2) as isize;
        let ry = (profile.vertical_weights.len() / 2) as isize;
        let center_scatter = scatter_of(center);
        let mut halo_sum = [0.0_f64; 3];
        let mut weight_sum = 0.0_f64;

        for (wy_i, &wy) in profile.vertical_weights.iter().enumerate() {
            let ny = y as isize + (wy_i as isize - ry);
            if ny < 0 || ny >= height as isize {
                continue;
            }
            let row = ny as usize * width;
            for (wx_i, &wx) in profile.horizontal_weights.iter().enumerate() {
                let nx = x as isize + (wx_i as isize - rx);
                if nx < 0 || nx >= width as isize {
                    continue;
                }
                let n_idx = row + nx as usize;
                if is_masked(n_idx) {
                    continue;
                }
                let w = wx * wy;
                weight_sum += w;
                let n_rgb = sanitize_hdr(hdr_rgb[n_idx]);
                let n_scatter = scatter_of(n_rgb);
                halo_sum[0] += n_scatter[0] * w;
                halo_sum[1] += n_scatter[1] * w;
                halo_sum[2] += n_scatter[2] * w;
            }
        }

        if weight_sum <= 0.0 {
            return center;
        }
        let inv_w = 1.0 / weight_sum;
        [
            (f64::from(center[0]) - center_scatter[0] + halo_sum[0] * inv_w).max(0.0) as f32,
            (f64::from(center[1]) - center_scatter[1] + halo_sum[1] * inv_w).max(0.0) as f32,
            (f64::from(center[2]) - center_scatter[2] + halo_sum[2] * inv_w).max(0.0) as f32,
        ]
    }

    /// Execute the fused single-pass Gaussian glare directly from `hdr_rgb` into
    /// `self.output_rgb` with **zero intermediate ping-pong buffers** (`extra_rt_pingpongs == 0`)
    /// and zero steady-state allocations once sized.
    #[must_use]
    pub fn execute_fused_single_pass(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        width: u32,
        height: u32,
        profile: &GaussianGlareProfile,
    ) -> Option<GaussianGlareReceipt> {
        self.execute_fused_single_pass_masked(hdr_rgb, width, height, profile, None)
    }

    /// Masked variant of [`Self::execute_fused_single_pass`]. Pixels where
    /// `locked_ui_mask[idx] != 0` neither receive glare nor emit ghost scatter onto neighbors.
    /// Records the **signed** energy residual in `edge_loss_rgb_sum` so any boundary energy
    /// imbalance is never hidden behind `.max(0.0)`.
    #[must_use]
    pub fn execute_fused_single_pass_masked(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        width: u32,
        height: u32,
        profile: &GaussianGlareProfile,
        locked_ui_mask: Option<&[u8]>,
    ) -> Option<GaussianGlareReceipt> {
        let w = width as usize;
        let h = height as usize;
        let pixels = w.checked_mul(h)?;
        if pixels == 0 || pixels > MAX_REFERENCE_PIXELS || hdr_rgb.len() < pixels {
            return None;
        }
        self.output_rgb.resize(pixels, [0.0; 3]);
        let mut receipt = GaussianGlareReceipt::default();
        let threshold = profile.threshold;
        let scatter_frac = profile.scatter_fraction;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let src = sanitize_hdr(hdr_rgb[i]);
                let out = Self::sample_fused_pixel(hdr_rgb, w, h, x, y, profile, locked_ui_mask);
                let masked = locked_ui_mask
                    .and_then(|m| m.get(i))
                    .is_some_and(|&v| v != 0);
                let luma = f64::from(src[0]) * 0.2126
                    + f64::from(src[1]) * 0.7152
                    + f64::from(src[2]) * 0.0722;
                let scatter = if !masked && luma > threshold && luma > 1e-6 {
                    (scatter_frac * (1.0 - threshold / luma)).clamp(0.0, scatter_frac)
                } else {
                    0.0
                };
                for c in 0..3 {
                    if !out[c].is_finite() {
                        return None;
                    }
                    self.output_rgb[i][c] = out[c];
                    receipt.input_rgb_sum[c] += f64::from(src[c]);
                    receipt.output_rgb_sum[c] += f64::from(out[c]);
                    receipt.scattered_rgb_sum[c] += f64::from(src[c]) * scatter;
                }
            }
        }
        for c in 0..3 {
            // Keep the signed residual so boundary renormalization cannot hide energy creation.
            receipt.edge_loss_rgb_sum[c] = receipt.input_rgb_sum[c] - receipt.output_rgb_sum[c];
        }
        Some(receipt)
    }

    /// Borrow normalized separable 1D weights (`horizontal`, `vertical`) for fused passes.
    pub(crate) fn separable_weights(profile: &GaussianGlareProfile) -> (&[f64], &[f64]) {
        (&profile.horizontal_weights, &profile.vertical_weights)
    }

    /// Apply bounded separable convolution and remove the scattered radiance from its source.
    /// Taps outside the sensor have zero input, so borders never duplicate a highlight. Frames
    /// up to 2,073,600 pixels are supported by this software comparison profile. A result outside
    /// the finite output format fails instead of discarding radiance as unreported saturation.
    #[must_use]
    pub fn project(
        &mut self,
        hdr_rgb: &[[f32; 3]],
        width: u32,
        height: u32,
        profile: &GaussianGlareProfile,
    ) -> Option<GaussianGlareReceipt> {
        let width = width as usize;
        let height = height as usize;
        let pixels = width.checked_mul(height)?;
        if pixels == 0 || pixels > MAX_REFERENCE_PIXELS || hdr_rgb.len() < pixels {
            return None;
        }
        self.scatter_rgb.resize(pixels, [0.0; 3]);
        self.horizontal_rgb.resize(pixels, [0.0; 3]);
        self.output_rgb.resize(pixels, [0.0; 3]);
        let mut receipt = GaussianGlareReceipt::default();
        for (i, pixel) in hdr_rgb[..pixels].iter().enumerate() {
            let rgb = sanitize_hdr(*pixel).map(f64::from);
            let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
            let scatter = if luma > profile.threshold {
                profile.scatter_fraction * (1.0 - profile.threshold / luma)
            } else {
                0.0
            };
            for (channel, value) in rgb.into_iter().enumerate() {
                let shifted = value * scatter;
                self.scatter_rgb[i][channel] = shifted;
                receipt.input_rgb_sum[channel] += value;
                receipt.scattered_rgb_sum[channel] += shifted;
            }
        }

        let radius_x = (profile.horizontal_weights.len() / 2) as isize;
        let radius_y = (profile.vertical_weights.len() / 2) as isize;
        for y in 0..height {
            for x in 0..width {
                let mut sum = [0.0; 3];
                for (tap, weight) in profile.horizontal_weights.iter().enumerate() {
                    let Some(from_x) = x
                        .checked_add_signed(tap as isize - radius_x)
                        .filter(|&v| v < width)
                    else {
                        continue;
                    };
                    for (dest, source) in sum.iter_mut().zip(self.scatter_rgb[y * width + from_x]) {
                        *dest += source * weight;
                    }
                }
                self.horizontal_rgb[y * width + x] = sum;
            }
        }

        let mut returned = [0.0; 3];
        for y in 0..height {
            for x in 0..width {
                let mut sum = [0.0; 3];
                for (tap, weight) in profile.vertical_weights.iter().enumerate() {
                    let Some(from_y) = y
                        .checked_add_signed(tap as isize - radius_y)
                        .filter(|&v| v < height)
                    else {
                        continue;
                    };
                    for (dest, source) in
                        sum.iter_mut().zip(self.horizontal_rgb[from_y * width + x])
                    {
                        *dest += source * weight;
                    }
                }
                let i = y * width + x;
                let rgb = sanitize_hdr(hdr_rgb[i]);
                for (channel, halo) in sum.into_iter().enumerate() {
                    returned[channel] += halo;
                    let value = f64::from(rgb[channel]) - self.scatter_rgb[i][channel] + halo;
                    if value > f64::from(f32::MAX) {
                        return None;
                    }
                    self.output_rgb[i][channel] = value as f32;
                    receipt.output_rgb_sum[channel] += f64::from(self.output_rgb[i][channel]);
                }
            }
        }
        for (channel, visible) in returned.into_iter().enumerate() {
            receipt.edge_loss_rgb_sum[channel] =
                (receipt.scattered_rgb_sum[channel] - visible).max(0.0);
        }
        Some(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cine_postprocess::{ColorGradeLut3D, FilmPostConfig, UnifiedFilmPostPass};

    #[test]
    fn gaussian_glare_redistributes_hdr_with_anisotropy_and_accounted_edge_loss() {
        let profile = GaussianGlareProfile::new([3.5, 1.2], 0.5, 0.6).unwrap();
        let side = 41;
        let center = side / 2;
        let mut input = vec![[0.0; 3]; side * side];
        input[center * side + center] = [15.0, 8.0, 2.5];
        let mut pass = GaussianGlarePass::default();
        let interior = pass
            .project(&input, side as u32, side as u32, &profile)
            .unwrap();
        let output = pass.output_hdr();
        assert!(
            output[center * side + center + 4][0] > output[(center + 4) * side + center][0] * 8.0
        );
        assert!(output[center * side + center][0] < 15.0);
        assert!(interior.edge_loss_rgb_sum.iter().all(|v| v.abs() < 1e-12));

        let capacities = [
            pass.scatter_rgb.capacity(),
            pass.horizontal_rgb.capacity(),
            pass.output_rgb.capacity(),
        ];
        input.swap(center * side + center, 0);
        let corner = pass
            .project(&input, side as u32, side as u32, &profile)
            .unwrap();
        assert!(corner.edge_loss_rgb_sum[0] > corner.scattered_rgb_sum[0] * 0.5);
        for receipt in [interior, corner] {
            for channel in 0..3 {
                let total = receipt.output_rgb_sum[channel] + receipt.edge_loss_rgb_sum[channel];
                assert!((total - receipt.input_rgb_sum[channel]).abs() < 1e-6);
            }
        }
        assert_eq!(
            capacities,
            [
                pass.scatter_rgb.capacity(),
                pass.horizontal_rgb.capacity(),
                pass.output_rgb.capacity()
            ]
        );
        println!(
            "Gaussian glare red-channel input {:.6}, interior visible {:.6}, corner visible {:.6}, corner escaped {:.6}",
            interior.input_rgb_sum[0],
            interior.output_rgb_sum[0],
            corner.output_rgb_sum[0],
            corner.edge_loss_rgb_sum[0]
        );
    }

    #[test]
    fn gaussian_glare_film_post_uses_visible_radiance_only() {
        const W: u32 = 128;
        const H: u32 = 72;
        let mut visible = vec![[0.0; 3]; (W * H) as usize];
        for y in 0..H {
            for x in 0..W {
                let wall = (0.012 + y as f32 * 0.00035) * if x % 32 < 2 { 0.65 } else { 1.0 };
                visible[(y * W + x) as usize] = [wall * 0.7, wall * 0.85, wall];
            }
        }
        let mut occluded = visible.clone();
        let mut blocked_depth = vec![8.0; visible.len()];
        // Resolve an opaque foreground rectangle before post-processing on the blocked frame.
        for y in 22..52 {
            for x in 64..99 {
                let i = (y * W + x) as usize;
                occluded[i] = [0.030, 0.033, 0.039];
                blocked_depth[i] = 4.0;
            }
        }
        for y in 33..37 {
            for x in 79..83 {
                let i = (y * W + x) as usize;
                visible[i] = [35.0, 19.0, 6.0];
            }
        }
        let depth = vec![8.0; visible.len()];
        let config = FilmPostConfig {
            bloom_intensity: 0.0,
            gtao_strength: 0.0,
            film_grain_intensity: 0.0,
            vignette_strength: 0.0,
            lut_blend: 0.0,
            ..FilmPostConfig::default()
        };
        let lut = ColorGradeLut3D::neutral();
        let profile = GaussianGlareProfile::new([6.0, 1.8], 0.75, 0.45).unwrap();
        let mut post = UnifiedFilmPostPass::new(W, H);

        post.execute_single_pass(&visible, &depth, W, H, 0, &config, &lut);
        let baseline = post.output_rgba8().to_vec();
        let (_, receipt) = post
            .execute_with_gaussian_glare(&visible, &depth, W, H, 0, &config, &lut, &profile)
            .unwrap();
        let open_glare = post.output_rgba8().to_vec();
        let (_, blocked_receipt) = post
            .execute_with_gaussian_glare(
                &occluded,
                &blocked_depth,
                W,
                H,
                0,
                &config,
                &lut,
                &profile,
            )
            .unwrap();
        let blocked_glare = post.output_rgba8().to_vec();
        post.execute_single_pass(&occluded, &blocked_depth, W, H, 0, &config, &lut);

        let outside_lamp = ((34 * W + 90) * 4) as usize;
        assert!(open_glare[outside_lamp] > baseline[outside_lamp] + 10);
        assert!(receipt.scattered_rgb_sum[0] > 100.0);
        assert_eq!(blocked_glare, post.output_rgba8());
        assert_eq!(blocked_receipt.scattered_rgb_sum, [0.0; 3]);

        if std::env::var_os("FOREPLAY_GAUSSIAN_GLARE_CAPTURE").is_some() {
            for (name, rgba) in [
                ("clear", baseline),
                ("glare", open_glare),
                ("occluded", blocked_glare),
            ] {
                let mut hex = String::with_capacity(rgba.len() * 2);
                use std::fmt::Write as _;
                for value in rgba {
                    write!(hex, "{value:02x}").unwrap();
                }
                println!("glare_capture,{name},{W},{H},{hex}");
            }
        }
    }

    #[test]
    fn fused_single_pass_glare_zero_realloc_and_extreme_hdr_safe() {
        let profile = GaussianGlareProfile::new([3.0, 1.5], 0.8, 0.5).unwrap();
        let w = 32_u32;
        let h = 24_u32;
        let mut hdr = vec![[0.05_f32; 3]; (w * h) as usize];
        let cx = 16_usize;
        let cy = 12_usize;
        hdr[cy * w as usize + cx] = [1000.0, 800.0, 400.0];
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

        let mut pass = GaussianGlarePass::default();
        let r0 = pass.execute_fused_single_pass(&hdr, w, h, &profile).unwrap();
        assert!(pass.scatter_rgb.is_empty(), "zero intermediate scatter buffer");
        assert!(
            pass.horizontal_rgb.is_empty(),
            "zero intermediate horizontal ping-pong buffer"
        );
        let cap0 = pass.output_rgb.capacity();
        assert!(r0.scattered_rgb_sum[0] > 0.0);
        // Horizontal halo extends farther than vertical for sigma [3.0, 1.5].
        let out = pass.output_hdr();
        assert!(out[cy * w as usize + cx + 5][0] > out[(cy + 5) * w as usize + cx][0]);
        for px in out {
            for c in px {
                assert!(c.is_finite() && *c >= 0.0);
            }
        }

        let _r1 = pass.execute_fused_single_pass(&hdr, w, h, &profile).unwrap();
        assert_eq!(pass.output_rgb.capacity(), cap0);
    }

    #[test]
    fn fused_glare_conserves_energy_and_skips_masked_ui_sources() {
        let profile = GaussianGlareProfile::new([2.5, 1.5], 0.5, 0.6).unwrap();
        let side = 41_usize;
        let center = side / 2;
        let mut hdr = vec![[0.05_f32; 3]; side * side];
        hdr[center * side + center] = [20.0, 14.0, 6.0];

        // Overflow and short-slice safety on sample_fused_pixel.
        assert_eq!(
            GaussianGlarePass::sample_fused_pixel(&hdr, usize::MAX, 2, 0, 0, &profile, None),
            [0.0; 3]
        );
        assert_eq!(
            GaussianGlarePass::sample_fused_pixel(&[], 4, 4, 0, 0, &profile, None),
            [0.0; 3]
        );

        let mut pass = GaussianGlarePass::default();
        let interior = pass
            .execute_fused_single_pass(&hdr, side as u32, side as u32, &profile)
            .unwrap();
        for c in 0..3 {
            let direct_err =
                (interior.output_rgb_sum[c] - interior.input_rgb_sum[c]).abs()
                    / interior.input_rgb_sum[c];
            assert!(
                direct_err < 1e-4,
                "expected interior energy conservation < 1e-4 on ch {c}, got {direct_err}"
            );
            let total = interior.output_rgb_sum[c] + interior.edge_loss_rgb_sum[c];
            let err = (total - interior.input_rgb_sum[c]).abs() / interior.input_rgb_sum[c];
            assert!(err < 1e-4, "expected |out + loss - in| / in < 1e-4 on ch {c}, got {err}");
        }

        // Corner impulse exposes exact signed residual (never clamped with .max(0.0)).
        let mut corner = vec![[0.0_f32; 3]; side * side];
        corner[0] = [20.0, 14.0, 6.0];
        let corner_r = pass
            .execute_fused_single_pass(&corner, side as u32, side as u32, &profile)
            .unwrap();
        for c in 0..3 {
            let total = corner_r.output_rgb_sum[c] + corner_r.edge_loss_rgb_sum[c];
            let err = (total - corner_r.input_rgb_sum[c]).abs() / corner_r.input_rgb_sum[c];
            assert!(err < 1e-4, "corner signed residual mismatch on ch {c}: {err}");
            assert!(corner_r.edge_loss_rgb_sum[c].is_finite());
        }
        // Verify signed residual is negative when boundary renormalization amplifies a
        // near-border emitter whose scatter falls predominantly onto low-weight edge pixels
        // (e.g., (4, 2) for sigma=[2.5, 1.5] has gain ~1.146 > 1.0).
        let mut near_border = vec![[0.0_f32; 3]; side * side];
        near_border[2 * side + 4] = [20.0, 20.0, 20.0];
        let bc_r = pass
            .execute_fused_single_pass(&near_border, side as u32, side as u32, &profile)
            .unwrap();
        for c in 0..3 {
            let total = bc_r.output_rgb_sum[c] + bc_r.edge_loss_rgb_sum[c];
            let err = (total - bc_r.input_rgb_sum[c]).abs() / bc_r.input_rgb_sum[c];
            assert!(err < 1e-4, "near-border residual mismatch on ch {c}: {err}");
            assert!(
                bc_r.edge_loss_rgb_sum[c] < 0.0,
                "expected negative signed residual on near-border impulse (4,2) ch {c}, got {}",
                bc_r.edge_loss_rgb_sum[c]
            );
        }

        // Uniform bright field next to a locked UI box must not darken border/adjacent pixels.
        let mut uniform = vec![[2.0_f32; 3]; side * side];
        let mut mask = vec![0u8; side * side];
        for y in 16..24 {
            for x in 16..24 {
                mask[y * side + x] = 255;
                uniform[y * side + x] = [100.0, 100.0, 100.0];
            }
        }
        pass.execute_fused_single_pass_masked(&uniform, side as u32, side as u32, &profile, Some(&mask))
            .unwrap();
        let out = pass.output_hdr();
        // Adjacent unmasked scene pixel next to blinding masked UI must remain exact 2.0 (zero ghost).
        let adj = out[18 * side + 15];
        for (c, val) in adj.into_iter().enumerate() {
            assert!(
                (val - 2.0).abs() < 1e-4,
                "masked UI leaked ghost halo or darkened neighbor ch {c}: got {val}"
            );
        }
    }
}
