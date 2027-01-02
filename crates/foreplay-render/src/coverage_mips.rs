// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room coverage-preserving alpha mipmap pyramid builder.
//!
//! Designed for alpha-tested foliage, pine needles, hair cards, eyelashes, and
//! impostor atlases where naive RGBA box filtering causes both:
//! 1. **Alpha coverage collapse** (thin opaque features average below `alpha_cutoff`
//!    at coarser mips and vanish), and
//! 2. **Dark/chroma-key edge halos** (linear texture filtering and mip downsampling
//!    pull transparent `(0, 0, 0, 0)` border color into visible edges).

/// Configuration for [`build_coverage_preserving_mips`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageMipConfig {
    /// Alpha threshold in `[0.0, 1.0]` used by alpha-testing (`alpha >= alpha_cutoff`).
    pub alpha_cutoff: f32,
    /// When `true`, RGB channels are converted to linear light for filtering and
    /// converted back to sRGB when encoding mip bytes.
    pub srgb_color: bool,
    /// Number of 8-neighbor RGB dilation passes run on mip 0 transparent texels
    /// (without modifying alpha).
    pub dilation_passes: u32,
    /// Upper bound (`>= 1.0`) for per-mip alpha scaling during binary search.
    pub max_alpha_scale: f32,
}

impl Default for CoverageMipConfig {
    fn default() -> Self {
        Self {
            alpha_cutoff: 0.5,
            srgb_color: true,
            dilation_passes: 3,
            max_alpha_scale: 4.0,
        }
    }
}

/// Single RGBA8 mipmap level produced by [`build_coverage_preserving_mips`].
#[derive(Debug, Clone, PartialEq)]
pub struct MipLevelRgba8 {
    /// Width of this mip level in texels (`>= 1`).
    pub width: u32,
    /// Height of this mip level in texels (`>= 1`).
    pub height: u32,
    /// Tightly packed RGBA8 texel bytes (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Measured fraction of texels with `alpha >= alpha_cutoff` in `[0.0, 1.0]`.
    pub coverage_fraction: f32,
    /// Alpha multiplier applied to this mip level (`1.0` for mip 0).
    pub alpha_scale: f32,
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

#[inline]
fn sanitize_cutoff(alpha_cutoff: f32) -> f32 {
    if alpha_cutoff.is_nan() {
        0.5
    } else {
        alpha_cutoff.clamp(0.0, 1.0)
    }
}

/// Converts an sRGB component in `[0.0, 1.0]` to linear light using the exact
/// IEC 61966-2-1 transfer function (NaN/Inf-clamped to `[0.0, 1.0]`).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = clamp_unit(c);
    if c >= 1.0 {
        1.0
    } else if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4).clamp(0.0, 1.0)
    }
}

/// Converts a linear-light component in `[0.0, 1.0]` to sRGB using the exact
/// IEC 61966-2-1 transfer function (NaN/Inf-clamped to `[0.0, 1.0]`).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = clamp_unit(c);
    if c >= 1.0 {
        1.0
    } else if c <= 0.0031308 {
        c * 12.92
    } else {
        (1.055 * c.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

/// Measures the fraction of RGBA8 texels whose normalized alpha is `>= alpha_cutoff`.
///
/// Safe on empty or misaligned slices (trailing incomplete bytes are ignored;
/// returns `0.0` when fewer than 4 bytes are present).
pub fn measure_alpha_coverage(rgba: &[u8], alpha_cutoff: f32) -> f32 {
    let cutoff = sanitize_cutoff(alpha_cutoff);
    let mut covered = 0_usize;
    let mut total = 0_usize;
    for px in rgba.chunks_exact(4) {
        total += 1;
        let a = px[3] as f32 / 255.0;
        if a >= cutoff {
            covered += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        (covered as f32 / total as f32).clamp(0.0, 1.0)
    }
}

/// Fills transparent texels (`a < alpha_cutoff`) with the alpha-weighted RGB average
/// of opaque 8-neighbors over `passes` iterations, leaving the alpha channel intact.
///
/// Prevents bilinear texture filtering from pulling black or chroma-key background
/// colors into foliage, needle, and hair card edges.
pub fn dilate_transparent_texels(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    alpha_cutoff: f32,
    passes: u32,
) {
    if passes == 0 || width == 0 || height == 0 {
        return;
    }
    let Some(texels) = (width as usize).checked_mul(height as usize) else {
        return;
    };
    let Some(byte_len) = texels.checked_mul(4) else {
        return;
    };
    if rgba.len() < byte_len {
        return;
    }

    let cutoff = sanitize_cutoff(alpha_cutoff);
    let rgba = &mut rgba[..byte_len];
    let w = width as usize;
    let h = height as usize;

    let mut filled = vec![false; texels];
    let mut weights = vec![0.0_f32; texels];
    for (i, px) in rgba.chunks_exact(4).enumerate() {
        let a = px[3] as f32 / 255.0;
        if a >= cutoff {
            filled[i] = true;
            weights[i] = a.max(1e-6);
        }
    }

    let mut src_rgba = rgba.to_vec();
    let mut next_filled = filled.clone();
    let mut next_weights = weights.clone();

    for _ in 0..passes {
        src_rgba.copy_from_slice(rgba);
        let mut any_filled = false;

        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if filled[idx] {
                    continue;
                }

                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut r_sum = 0.0_f32;
                let mut g_sum = 0.0_f32;
                let mut b_sum = 0.0_f32;
                let mut w_sum = 0.0_f32;
                let mut count = 0_u32;

                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        if nx == x && ny == y {
                            continue;
                        }
                        let n_idx = ny * w + nx;
                        if !filled[n_idx] {
                            continue;
                        }
                        let nw = weights[n_idx];
                        let n_byte = n_idx * 4;
                        r_sum += src_rgba[n_byte] as f32 * nw;
                        g_sum += src_rgba[n_byte + 1] as f32 * nw;
                        b_sum += src_rgba[n_byte + 2] as f32 * nw;
                        w_sum += nw;
                        count += 1;
                    }
                }

                if count > 0 && w_sum > 0.0 {
                    let out_byte = idx * 4;
                    rgba[out_byte] = (r_sum / w_sum).round().clamp(0.0, 255.0) as u8;
                    rgba[out_byte + 1] = (g_sum / w_sum).round().clamp(0.0, 255.0) as u8;
                    rgba[out_byte + 2] = (b_sum / w_sum).round().clamp(0.0, 255.0) as u8;
                    next_filled[idx] = true;
                    next_weights[idx] = w_sum / count as f32;
                    any_filled = true;
                }
            }
        }

        if !any_filled {
            break;
        }
        filled.copy_from_slice(&next_filled);
        weights.copy_from_slice(&next_weights);
    }
}

/// Builds a full RGBA8 mipmap pyramid from `base_rgba` down to `1x1` while preserving
/// mip 0's alpha-test coverage across coarser levels and avoiding dark edge halos.
pub fn build_coverage_preserving_mips(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    cfg: &CoverageMipConfig,
) -> Result<Vec<MipLevelRgba8>, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".to_string());
    }
    if !cfg.alpha_cutoff.is_finite() {
        return Err("alpha_cutoff must be finite".to_string());
    }
    if !cfg.max_alpha_scale.is_finite() {
        return Err("max_alpha_scale must be finite".to_string());
    }

    let texels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "image dimensions overflow usize".to_string())?;
    let expected_len = texels
        .checked_mul(4)
        .ok_or_else(|| "RGBA buffer length overflows usize".to_string())?;
    if base_rgba.len() != expected_len {
        return Err(format!(
            "expected {} RGBA bytes for {}x{}, got {}",
            expected_len,
            width,
            height,
            base_rgba.len()
        ));
    }

    let alpha_cutoff = cfg.alpha_cutoff.clamp(0.0, 1.0);
    let max_alpha_scale = cfg.max_alpha_scale.max(1.0);

    let mut mip0_rgba = base_rgba.to_vec();
    let target_coverage = measure_alpha_coverage(&mip0_rgba, alpha_cutoff);
    if cfg.dilation_passes > 0 {
        dilate_transparent_texels(&mut mip0_rgba, width, height, alpha_cutoff, cfg.dilation_passes);
    }

    let mut levels = Vec::new();
    levels.push(MipLevelRgba8 {
        width,
        height,
        rgba: mip0_rgba,
        coverage_fraction: target_coverage,
        alpha_scale: 1.0,
    });

    let mut cur_w = width;
    let mut cur_h = height;

    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev_rgba = &levels[levels.len() - 1].rgba;

        let (linear_rgb, raw_alphas, has_color) =
            downsample_area_box(prev_rgba, cur_w, cur_h, next_w, next_h, cfg.srgb_color);

        let filled_rgb = fill_zero_alpha_cells(
            linear_rgb,
            &has_color,
            next_w,
            next_h,
            cfg.dilation_passes.max(1),
        );

        let alpha_scale = solve_alpha_scale(
            &raw_alphas,
            target_coverage,
            alpha_cutoff,
            max_alpha_scale,
        );

        let out_rgba = encode_mip_rgba(&filled_rgb, &raw_alphas, alpha_scale, cfg.srgb_color);
        let coverage_fraction = measure_alpha_coverage(&out_rgba, alpha_cutoff);

        levels.push(MipLevelRgba8 {
            width: next_w,
            height: next_h,
            rgba: out_rgba,
            coverage_fraction,
            alpha_scale,
        });

        cur_w = next_w;
        cur_h = next_h;
    }

    Ok(levels)
}

fn downsample_area_box(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    srgb_color: bool,
) -> (Vec<[f32; 3]>, Vec<f32>, Vec<bool>) {
    const WEIGHT_EPS: f64 = 1e-12;

    let dst_count = (dst_w as usize) * (dst_h as usize);
    let mut rgb_out = Vec::with_capacity(dst_count);
    let mut alpha_out = Vec::with_capacity(dst_count);
    let mut has_color = Vec::with_capacity(dst_count);

    let sw = src_w as usize;
    let sh = src_h as usize;
    let sw_f = src_w as f64;
    let sh_f = src_h as f64;
    let dw_f = dst_w as f64;
    let dh_f = dst_h as f64;

    for ny in 0..(dst_h as usize) {
        let v0 = (ny as f64 * sh_f) / dh_f;
        let v1 = ((ny + 1) as f64 * sh_f) / dh_f;
        let sy_start = (v0.floor() as usize).min(sh - 1);
        let sy_end = (v1.ceil() as usize).min(sh);

        for nx in 0..(dst_w as usize) {
            let u0 = (nx as f64 * sw_f) / dw_f;
            let u1 = ((nx + 1) as f64 * sw_f) / dw_f;
            let sx_start = (u0.floor() as usize).min(sw - 1);
            let sx_end = (u1.ceil() as usize).min(sw);

            let mut r_weighted = 0.0_f64;
            let mut g_weighted = 0.0_f64;
            let mut b_weighted = 0.0_f64;
            let mut a_weighted_sum = 0.0_f64;

            let mut r_plain = 0.0_f64;
            let mut g_plain = 0.0_f64;
            let mut b_plain = 0.0_f64;
            let mut w_sum = 0.0_f64;

            for sy in sy_start..sy_end {
                let sy_f = sy as f64;
                let wy = (v1.min(sy_f + 1.0) - v0.max(sy_f)).max(0.0);
                if wy <= WEIGHT_EPS {
                    continue;
                }
                for sx in sx_start..sx_end {
                    let sx_f = sx as f64;
                    let wx = (u1.min(sx_f + 1.0) - u0.max(sx_f)).max(0.0);
                    if wx <= WEIGHT_EPS {
                        continue;
                    }
                    let area_w = wx * wy;
                    let idx = (sy * sw + sx) * 4;
                    let r_u = src_rgba[idx] as f32 / 255.0;
                    let g_u = src_rgba[idx + 1] as f32 / 255.0;
                    let b_u = src_rgba[idx + 2] as f32 / 255.0;
                    let a = src_rgba[idx + 3] as f64 / 255.0;

                    let (r, g, b) = if srgb_color {
                        (
                            srgb_to_linear(r_u) as f64,
                            srgb_to_linear(g_u) as f64,
                            srgb_to_linear(b_u) as f64,
                        )
                    } else {
                        (r_u as f64, g_u as f64, b_u as f64)
                    };

                    let aw = a * area_w;
                    r_weighted += r * aw;
                    g_weighted += g * aw;
                    b_weighted += b * aw;
                    a_weighted_sum += aw;

                    r_plain += r * area_w;
                    g_plain += g * area_w;
                    b_plain += b * area_w;
                    w_sum += area_w;
                }
            }

            if w_sum > 0.0 {
                alpha_out.push((a_weighted_sum / w_sum).clamp(0.0, 1.0) as f32);
                if a_weighted_sum > 0.0 {
                    rgb_out.push([
                        (r_weighted / a_weighted_sum).clamp(0.0, 1.0) as f32,
                        (g_weighted / a_weighted_sum).clamp(0.0, 1.0) as f32,
                        (b_weighted / a_weighted_sum).clamp(0.0, 1.0) as f32,
                    ]);
                    has_color.push(true);
                } else {
                    rgb_out.push([
                        (r_plain / w_sum).clamp(0.0, 1.0) as f32,
                        (g_plain / w_sum).clamp(0.0, 1.0) as f32,
                        (b_plain / w_sum).clamp(0.0, 1.0) as f32,
                    ]);
                    has_color.push(false);
                }
            } else {
                alpha_out.push(0.0);
                rgb_out.push([0.0, 0.0, 0.0]);
                has_color.push(false);
            }
        }
    }

    (rgb_out, alpha_out, has_color)
}

fn fill_zero_alpha_cells(
    mut rgb: Vec<[f32; 3]>,
    initial_has_color: &[bool],
    width: u32,
    height: u32,
    passes: u32,
) -> Vec<[f32; 3]> {
    let w = width as usize;
    let h = height as usize;
    let mut filled = initial_has_color.to_vec();
    let mut next_filled = filled.clone();
    let mut src = rgb.clone();

    for _ in 0..passes {
        src.copy_from_slice(&rgb);
        let mut changed = false;

        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if filled[idx] {
                    continue;
                }

                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut acc = [0.0_f32; 3];
                let mut count = 0_u32;

                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        if nx == x && ny == y {
                            continue;
                        }
                        let n_idx = ny * w + nx;
                        if !filled[n_idx] {
                            continue;
                        }
                        acc[0] += src[n_idx][0];
                        acc[1] += src[n_idx][1];
                        acc[2] += src[n_idx][2];
                        count += 1;
                    }
                }

                if count > 0 {
                    let inv = 1.0 / count as f32;
                    rgb[idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                    next_filled[idx] = true;
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
        filled.copy_from_slice(&next_filled);
    }

    rgb
}

fn eval_scaled_coverage(raw_alphas: &[f32], scale: f32, alpha_cutoff: f32) -> f32 {
    if raw_alphas.is_empty() {
        return 0.0;
    }
    let mut covered = 0_usize;
    for &a in raw_alphas {
        let scaled_u8 = (a * scale * 255.0).round().clamp(0.0, 255.0) as u8;
        if (scaled_u8 as f32 / 255.0) >= alpha_cutoff {
            covered += 1;
        }
    }
    covered as f32 / raw_alphas.len() as f32
}

fn solve_alpha_scale(
    raw_alphas: &[f32],
    target_coverage: f32,
    alpha_cutoff: f32,
    max_alpha_scale: f32,
) -> f32 {
    let cov_at_1 = eval_scaled_coverage(raw_alphas, 1.0, alpha_cutoff);
    if (cov_at_1 - target_coverage).abs() <= 1e-6 {
        return 1.0;
    }

    let (mut lo, mut hi) = if cov_at_1 < target_coverage {
        (1.0_f32, max_alpha_scale)
    } else {
        (0.25_f32, 1.0_f32)
    };

    let mut best_scale = 1.0_f32;
    let mut best_err = (cov_at_1 - target_coverage).abs();

    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        let cov = eval_scaled_coverage(raw_alphas, mid, alpha_cutoff);
        let err = (cov - target_coverage).abs();
        if err < best_err
            || ((err - best_err).abs() <= 1e-7 && (mid - 1.0).abs() < (best_scale - 1.0).abs())
        {
            best_err = err;
            best_scale = mid;
        }

        if cov < target_coverage {
            lo = mid;
        } else if cov > target_coverage {
            hi = mid;
        } else if mid > 1.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    best_scale
}

fn encode_mip_rgba(
    rgb: &[[f32; 3]],
    raw_alphas: &[f32],
    alpha_scale: f32,
    srgb_color: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() * 4);
    for (&[r, g, b], &a) in rgb.iter().zip(raw_alphas.iter()) {
        let (rc, gc, bc) = if srgb_color {
            (linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b))
        } else {
            (clamp_unit(r), clamp_unit(g), clamp_unit(b))
        };
        out.push((rc * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((gc * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((bc * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((a * alpha_scale * 255.0).round().clamp(0.0, 255.0) as u8);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_unscaled_mips(base_rgba: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
        let mut levels = vec![(width, height, base_rgba.to_vec())];
        let mut cw = width;
        let mut ch = height;
        while cw > 1 || ch > 1 {
            let nw = (cw / 2).max(1);
            let nh = (ch / 2).max(1);
            let prev = &levels[levels.len() - 1].2;
            let mut next = Vec::with_capacity((nw * nh * 4) as usize);
            for ny in 0..nh {
                let sy0 = (ny * 2).min(ch - 1);
                let sy1 = (sy0 + 1).min(ch - 1);
                for nx in 0..nw {
                    let sx0 = (nx * 2).min(cw - 1);
                    let sx1 = (sx0 + 1).min(cw - 1);
                    let mut sum = [0_u32; 4];
                    for &(sx, sy) in &[(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                        let i = ((sy * cw + sx) * 4) as usize;
                        sum[0] += prev[i] as u32;
                        sum[1] += prev[i + 1] as u32;
                        sum[2] += prev[i + 2] as u32;
                        sum[3] += prev[i + 3] as u32;
                    }
                    next.push((sum[0] / 4) as u8);
                    next.push((sum[1] / 4) as u8);
                    next.push((sum[2] / 4) as u8);
                    next.push((sum[3] / 4) as u8);
                }
            }
            levels.push((nw, nh, next));
            cw = nw;
            ch = nh;
        }
        levels
    }

    fn avg_covered_green(rgba: &[u8], cutoff: f32) -> f32 {
        let mut sum = 0_u64;
        let mut count = 0_u64;
        for px in rgba.chunks_exact(4) {
            if (px[3] as f32 / 255.0) >= cutoff {
                sum += px[1] as u64;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum as f32 / count as f32
        }
    }

    #[test]
    fn srgb_linear_round_trip_and_clamping() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert_eq!(srgb_to_linear(1.0), 1.0);
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert_eq!(linear_to_srgb(1.0), 1.0);

        assert_eq!(srgb_to_linear(f32::NAN), 0.0);
        assert_eq!(srgb_to_linear(f32::NEG_INFINITY), 0.0);
        assert_eq!(srgb_to_linear(f32::INFINITY), 1.0);
        assert_eq!(linear_to_srgb(f32::NAN), 0.0);
        assert_eq!(linear_to_srgb(-0.25), 0.0);
        assert_eq!(linear_to_srgb(2.5), 1.0);

        let mid = srgb_to_linear(0.5);
        assert!((mid - 0.214_041_14).abs() < 1e-5, "mid={mid}");

        for step in 0..=100 {
            let x = step as f32 / 100.0;
            let rt = linear_to_srgb(srgb_to_linear(x));
            assert!((rt - x).abs() < 1e-5, "x={x}, rt={rt}");
        }
    }

    #[test]
    fn measure_alpha_coverage_handles_empty_misaligned_and_cutoffs() {
        assert_eq!(measure_alpha_coverage(&[], 0.5), 0.0);
        assert_eq!(measure_alpha_coverage(&[10, 20, 30], 0.5), 0.0);
        assert_eq!(measure_alpha_coverage(&[0, 0, 0, 255, 42], 0.5), 1.0);

        let buf = [
            0, 0, 0, 0, //
            0, 0, 0, 127, //
            0, 0, 0, 128, //
            0, 0, 0, 255, //
        ];
        assert!((measure_alpha_coverage(&buf, 0.5) - 0.5).abs() < 1e-6);
        assert!((measure_alpha_coverage(&buf, f32::NAN) - 0.5).abs() < 1e-6);
        assert!((measure_alpha_coverage(&buf, -1.0) - 1.0).abs() < 1e-6);
        assert!((measure_alpha_coverage(&buf, 2.0) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn dilate_transparent_texels_preserves_alpha_and_removes_black_halo() {
        let mut rgba = vec![0_u8; 5 * 5 * 4];
        let center = (2 * 5 + 2) * 4;
        rgba[center] = 40;
        rgba[center + 1] = 220;
        rgba[center + 2] = 60;
        rgba[center + 3] = 255;

        dilate_transparent_texels(&mut rgba, 5, 5, 0.5, 1);

        // Ring 1 neighbors have green RGB and untouched 0 alpha; ring 2 remains black.
        for y in 0..5 {
            for x in 0..5 {
                let i = (y * 5 + x) * 4;
                if x == 2 && y == 2 {
                    assert_eq!(rgba[i + 3], 255);
                } else {
                    assert_eq!(rgba[i + 3], 0);
                    let in_ring_1 = (x as isize - 2).abs() <= 1 && (y as isize - 2).abs() <= 1;
                    if in_ring_1 {
                        assert_eq!(&rgba[i..i + 3], &[40, 220, 60]);
                    } else {
                        assert_eq!(&rgba[i..i + 3], &[0, 0, 0]);
                    }
                }
            }
        }

        // Two passes in one call propagate to the outer border without changing alpha.
        let mut rgba2 = vec![0_u8; 5 * 5 * 4];
        rgba2[center] = 40;
        rgba2[center + 1] = 220;
        rgba2[center + 2] = 60;
        rgba2[center + 3] = 255;
        dilate_transparent_texels(&mut rgba2, 5, 5, 0.5, 2);
        for px in rgba2.chunks_exact(4).enumerate() {
            assert_eq!(&px.1[0..3], &[40, 220, 60]);
            if px.0 == 2 * 5 + 2 {
                assert_eq!(px.1[3], 255);
            } else {
                assert_eq!(px.1[3], 0);
            }
        }

        // Alpha-weighted blend between two opaque neighbors of different alphas.
        let mut weighted = vec![
            255, 0, 0, 255, // red with weight ~1.0
            0, 0, 0, 0, // transparent center
            0, 255, 0, 128, // green with weight ~0.502
        ];
        dilate_transparent_texels(&mut weighted, 3, 1, 0.5, 1);
        assert_eq!(weighted[7], 0);
        assert!(weighted[4] > weighted[5] && weighted[4] > 160);
    }

    #[test]
    fn sparse_leaf_card_preserves_coverage_and_green_brightness_vs_naive() {
        let width = 128_u32;
        let height = 128_u32;
        let mut base = vec![0_u8; (width * height * 4) as usize];

        let angle = 0.45_f32;
        let dx = angle.cos();
        let dy = angle.sin();

        for y in 0..height {
            for x in 0..width {
                let cx = x / 16;
                let cy = y / 16;
                let t = (cy * 8 + cx) as f32 / 63.0;
                let half_width = 0.70 + 1.05 * t;

                let rx = (x % 16) as f32 + 0.5 - 8.0;
                let ry = (y % 16) as f32 + 0.5 - 8.0;
                let along = (rx * dx + ry * dy).abs();
                let perp = -rx * dy + ry * dx;

                let d_blade1 = (perp + 4.0).abs();
                let d_blade2 = (perp - 4.0).abs();
                let d = d_blade1.min(d_blade2);

                if along <= 6.5 {
                    let alpha_f = (half_width + 0.5 - d).clamp(0.0, 1.0);
                    if alpha_f > 0.0 {
                        let i = ((y * width + x) * 4) as usize;
                        base[i] = 30;
                        base[i + 1] = 210;
                        base[i + 2] = 50;
                        base[i + 3] = (alpha_f * 255.0).round() as u8;
                    }
                }
            }
        }

        let cfg = CoverageMipConfig::default();
        let mips = build_coverage_preserving_mips(&base, width, height, &cfg).unwrap();
        let naive = naive_unscaled_mips(&base, width, height);

        assert_eq!(mips.len(), 8);
        let target = mips[0].coverage_fraction;
        assert!(
            (target - 0.25).abs() < 0.05,
            "expected ~25% base coverage, got {target}"
        );

        for level in 1..=4 {
            let mip = &mips[level];
            let err = (mip.coverage_fraction - target).abs();
            assert!(
                err <= 0.03,
                "mip {level} coverage {} drifted by {err} from target {target}",
                mip.coverage_fraction
            );
            assert!(
                (mip.coverage_fraction - measure_alpha_coverage(&mip.rgba, cfg.alpha_cutoff)).abs()
                    < 1e-6
            );

            let green = avg_covered_green(&mip.rgba, cfg.alpha_cutoff);
            assert!(
                green >= 190.0,
                "mip {level} green darkened to {green} (black-halo bleed)"
            );
        }

        // Explicitly contrast against naive unscaled downsampling at mip 4:
        // naive alpha averaging collapses coverage and darkens leaf RGB.
        let naive_mip4_cov = measure_alpha_coverage(&naive[4].2, cfg.alpha_cutoff);
        let naive_mip1_green = avg_covered_green(&naive[1].2, cfg.alpha_cutoff);
        let kept_mip1_green = avg_covered_green(&mips[1].rgba, cfg.alpha_cutoff);
        let naive_mip4_green = avg_covered_green(&naive[4].2, cfg.alpha_cutoff);
        assert!(
            naive_mip4_cov < target - 0.15,
            "expected naive mip 4 coverage collapse, got {naive_mip4_cov}"
        );
        assert!(
            naive_mip1_green < kept_mip1_green - 10.0 || naive_mip4_green < 150.0,
            "expected naive black-halo darkening vs coverage-preserving mip: naive1={naive_mip1_green} kept1={kept_mip1_green} naive4={naive_mip4_green}"
        );
    }

    #[test]
    fn fully_opaque_and_fully_transparent_textures() {
        let cfg = CoverageMipConfig::default();

        let mut opaque = vec![0_u8; 16 * 16 * 4];
        for px in opaque.chunks_exact_mut(4) {
            px.copy_from_slice(&[80, 160, 90, 255]);
        }
        let opaque_mips = build_coverage_preserving_mips(&opaque, 16, 16, &cfg).unwrap();
        assert_eq!(opaque_mips.len(), 5);
        for mip in &opaque_mips {
            assert_eq!(mip.coverage_fraction, 1.0);
            assert_eq!(mip.alpha_scale, 1.0);
        }

        let transparent = vec![0_u8; 16 * 16 * 4];
        let trans_mips = build_coverage_preserving_mips(&transparent, 16, 16, &cfg).unwrap();
        assert_eq!(trans_mips.len(), 5);
        for mip in &trans_mips {
            assert_eq!(mip.coverage_fraction, 0.0);
            assert_eq!(mip.alpha_scale, 1.0);
            assert!(mip.rgba.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn coverage_inflation_allows_alpha_scale_below_one() {
        // 8x8 texture where 25% of texels are opaque (255) and 75% have sub-cutoff
        // alpha (110) so 2x2 averaging inflates coverage above 25%.
        let mut base = vec![0_u8; 8 * 8 * 4];
        for y in 0..8 {
            for x in 0..8 {
                let i = (y * 8 + x) * 4;
                base[i] = 40;
                base[i + 1] = 200;
                base[i + 2] = 60;
                base[i + 3] = if x % 2 == 0 && y % 2 == 0 { 255 } else { 110 };
            }
        }
        // Make upper-left quadrant slightly denser so mip 1 has varied alpha levels.
        for y in 0..4 {
            for x in 0..4 {
                let i = (y * 8 + x) * 4;
                if x % 2 == 1 && y % 2 == 0 {
                    base[i + 3] = 180;
                }
            }
        }

        let cfg = CoverageMipConfig::default();
        let mips = build_coverage_preserving_mips(&base, 8, 8, &cfg).unwrap();
        assert!(
            mips[1].alpha_scale < 1.0 && mips[1].alpha_scale >= 0.25,
            "expected alpha_scale in [0.25, 1.0), got {}",
            mips[1].alpha_scale
        );
    }

    #[test]
    fn npot_1x1_and_validation_errors() {
        let cfg = CoverageMipConfig::default();

        // 19x13 -> 9x6 -> 4x3 -> 2x1 -> 1x1
        let mut npot = vec![0_u8; 19 * 13 * 4];
        for (idx, px) in npot.chunks_exact_mut(4).enumerate() {
            let a = if idx % 3 == 0 { 255 } else { 0 };
            px.copy_from_slice(&[50, 180, 70, a]);
        }
        let npot_mips = build_coverage_preserving_mips(&npot, 19, 13, &cfg).unwrap();
        let dims: Vec<(u32, u32)> = npot_mips.iter().map(|m| (m.width, m.height)).collect();
        assert_eq!(dims, vec![(19, 13), (9, 6), (4, 3), (2, 1), (1, 1)]);
        for m in &npot_mips {
            assert_eq!(m.rgba.len(), (m.width * m.height * 4) as usize);
        }

        // 1x1
        let single = [10_u8, 200, 30, 255];
        let single_mips = build_coverage_preserving_mips(&single, 1, 1, &cfg).unwrap();
        assert_eq!(single_mips.len(), 1);
        assert_eq!(single_mips[0].coverage_fraction, 1.0);

        // Validation errors
        assert!(build_coverage_preserving_mips(&[], 0, 8, &cfg).is_err());
        assert!(build_coverage_preserving_mips(&[], 8, 0, &cfg).is_err());
        assert!(build_coverage_preserving_mips(&[0; 12], 2, 2, &cfg).is_err());
        assert!(
            build_coverage_preserving_mips(
                &single,
                1,
                1,
                &CoverageMipConfig {
                    alpha_cutoff: f32::NAN,
                    ..cfg
                }
            )
            .is_err()
        );
        assert!(
            build_coverage_preserving_mips(
                &single,
                1,
                1,
                &CoverageMipConfig {
                    max_alpha_scale: f32::INFINITY,
                    ..cfg
                }
            )
            .is_err()
        );
    }

    #[test]
    fn npot_downsample_includes_trailing_texels() {
        // 3x1 opaque red/red/blue in linear mode must average all three texels: (170, 0, 85, 255).
        let linear_cfg = CoverageMipConfig {
            srgb_color: false,
            dilation_passes: 0,
            ..CoverageMipConfig::default()
        };
        let rrb = [
            255, 0, 0, 255, // x=0: red
            255, 0, 0, 255, // x=1: red
            0, 0, 255, 255, // x=2: blue (trailing column)
        ];
        let mips_lin = build_coverage_preserving_mips(&rrb, 3, 1, &linear_cfg).unwrap();
        assert_eq!(mips_lin.len(), 2);
        assert_eq!((mips_lin[1].width, mips_lin[1].height), (1, 1));
        assert_eq!(
            mips_lin[1].rgba,
            vec![170, 0, 85, 255],
            "3x1 linear mip must include trailing blue texel"
        );

        // 3x1 opaque red/red/blue in sRGB mode: linear (2/3, 0, 1/3) encoded back to sRGB.
        let srgb_cfg = CoverageMipConfig {
            srgb_color: true,
            dilation_passes: 0,
            ..CoverageMipConfig::default()
        };
        let mips_srgb = build_coverage_preserving_mips(&rrb, 3, 1, &srgb_cfg).unwrap();
        assert_eq!(mips_srgb[1].rgba[3], 255);
        assert!(
            mips_srgb[1].rgba[2] > 140,
            "3x1 sRGB mip must include trailing blue texel, got {:?}",
            mips_srgb[1].rgba
        );

        // 3x1 with alpha-tested feature strictly on the trailing column (dilation disabled).
        // Raw alpha is 1/3 (85/255), so coverage_scale stays 1.0 (0.0 is closer to 1/3 than 1.0)
        // while preserving the trailing green texel's RGB and alpha instead of dropping it to 0.
        let trailing_col = [
            0, 0, 0, 0, //
            0, 0, 0, 0, //
            0, 255, 0, 255, //
        ];
        let col_mips = build_coverage_preserving_mips(&trailing_col, 3, 1, &linear_cfg).unwrap();
        assert_eq!(col_mips[1].rgba, vec![0, 255, 0, 85]);

        // 1x3 with alpha-tested feature strictly on the trailing row (dilation disabled).
        let trailing_row = [
            0, 0, 0, 0, //
            0, 0, 0, 0, //
            0, 0, 255, 255, //
        ];
        let row_mips = build_coverage_preserving_mips(&trailing_row, 1, 3, &linear_cfg).unwrap();
        assert_eq!(row_mips[1].rgba, vec![0, 0, 255, 85]);

        // 3x1 with 2/3 coverage including the trailing column keeps full coverage in 1x1.
        let two_thirds = [
            0, 0, 0, 0, //
            0, 255, 0, 255, //
            0, 255, 0, 255, //
        ];
        let tt_mips = build_coverage_preserving_mips(&two_thirds, 3, 1, &linear_cfg).unwrap();
        assert_eq!(tt_mips[1].coverage_fraction, 1.0);
        assert_eq!(tt_mips[1].rgba, vec![0, 255, 0, 170]);

        // 5x1 -> 2x1: nx=1 spans [2.5, 5.0], weights x=2: 0.5, x=3: 1.0, x=4: 1.0 (blue = 0.4).
        let rrrrb = [
            255, 0, 0, 255, //
            255, 0, 0, 255, //
            255, 0, 0, 255, //
            255, 0, 0, 255, //
            0, 0, 255, 255, //
        ];
        let mips_5 = build_coverage_preserving_mips(&rrrrb, 5, 1, &linear_cfg).unwrap();
        assert_eq!((mips_5[1].width, mips_5[1].height), (2, 1));
        assert_eq!(&mips_5[1].rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(
            &mips_5[1].rgba[4..8],
            &[153, 0, 102, 255],
            "5x1 -> 2x1 trailing blue texel must contribute exact area weight 0.4"
        );
    }
}
