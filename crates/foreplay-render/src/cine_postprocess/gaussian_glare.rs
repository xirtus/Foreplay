// SPDX-License-Identifier: MPL-2.0

use super::sanitize_hdr;

const MAX_SIGMA_PX: f32 = 8.0;
const MAX_REFERENCE_PIXELS: usize = 1920 * 1080;

/// Centered anisotropic sensor point-spread calibration in input pixels, at the render resolution.
/// Positive energy outside the three-standard-deviation support is re-normalized into the kernel.
/// The threshold is in scene-linear luminance and scatter is a fraction of threshold excess.
#[derive(Clone, Debug)]
pub struct GaussianGlareProfile {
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
            horizontal_weights: weights(sigma_px[0]),
            vertical_weights: weights(sigma_px[1]),
            threshold: f64::from(threshold),
            scatter_fraction: f64::from(scatter_fraction),
        })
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
}
