// SPDX-License-Identifier: MPL-2.0

use image::{GrayImage, RgbaImage};

use super::{MATSYNTH_TILE_DIM, MATSYNTH_TILE_TEXELS, MatsynthCausalTile};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UvPrintReceipt {
    pub updated_texels: usize,
    pub max_seam_delta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum UvPrintError {
    #[error("UV print and mask must match a 16 by 16 MatSynth tile")]
    Dimensions,
    #[error("UV seam tolerance must be finite and within [0, 1]")]
    InvalidTolerance,
    #[error("UV seam pair {0} refers outside the tile")]
    InvalidSeam(usize),
    #[error("UV seam pair {pair} differs by {delta} in linear RGB")]
    SeamMismatch { pair: usize, delta: f32 },
}

/// Apply a de-lit sRGB art candidate inside an author mask. Texture alpha and mask
/// control the blend in linear light. Seam pairs refer to row-major tile texels.
/// The existing metric relief and physical response are preserved.
pub fn apply_matsynth_uv_print(
    tile: &mut MatsynthCausalTile,
    candidate: &RgbaImage,
    mask: &GrayImage,
    seam_pairs: &[[usize; 2]],
    max_seam_delta: f32,
) -> Result<UvPrintReceipt, UvPrintError> {
    let dimension = MATSYNTH_TILE_DIM as u32;
    if candidate.dimensions() != (dimension, dimension)
        || mask.dimensions() != candidate.dimensions()
    {
        return Err(UvPrintError::Dimensions);
    }
    if !max_seam_delta.is_finite() || !(0.0..=1.0).contains(&max_seam_delta) {
        return Err(UvPrintError::InvalidTolerance);
    }

    let mut proposed = tile.texels;
    let mut receipt = UvPrintReceipt::default();
    for ((texel, pixel), allowed) in proposed
        .iter_mut()
        .zip(candidate.pixels())
        .zip(mask.pixels())
    {
        let coverage = (f32::from(pixel.0[3]) / 255.0) * (f32::from(allowed.0[0]) / 255.0);
        if coverage == 0.0 {
            continue;
        }
        let mut changed = false;
        for (dest, source) in texel.albedo_height[..3].iter_mut().zip(pixel.0[..3].iter()) {
            let srgb = f32::from(*source) / 255.0;
            let target = if srgb <= 0.04045 {
                srgb / 12.92
            } else {
                ((srgb + 0.055) / 1.055).powf(2.4)
            };
            let color = *dest + (target - *dest) * coverage;
            changed |= color != *dest;
            *dest = color;
        }
        receipt.updated_texels += usize::from(changed);
    }

    for (pair, &[left, right]) in seam_pairs.iter().enumerate() {
        if left >= MATSYNTH_TILE_TEXELS || right >= MATSYNTH_TILE_TEXELS {
            return Err(UvPrintError::InvalidSeam(pair));
        }
        let a = &proposed[left].albedo_height[..3];
        let b = &proposed[right].albedo_height[..3];
        let delta = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        if delta > max_seam_delta {
            return Err(UvPrintError::SeamMismatch { pair, delta });
        }
        receipt.max_seam_delta = receipt.max_seam_delta.max(delta);
    }

    tile.texels = proposed;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgba};

    #[test]
    fn uv_print_changes_only_masked_albedo_and_rejects_broken_seams_atomically() {
        let dimension = MATSYNTH_TILE_DIM as u32;
        let mut tile = MatsynthCausalTile::default();
        tile.texels[0].albedo_height = [0.5, 0.5, 0.5, -0.02];
        tile.texels[15].albedo_height = [0.5, 0.5, 0.5, 0.01];
        let source = tile;
        let mut print = RgbaImage::from_pixel(dimension, dimension, Rgba([128, 128, 128, 255]));
        let mut mask = GrayImage::new(dimension, dimension);
        mask.put_pixel(0, 0, Luma([255]));
        mask.put_pixel(15, 0, Luma([255]));
        print.put_pixel(15, 0, Rgba([255; 4]));
        assert!(matches!(
            apply_matsynth_uv_print(&mut tile, &print, &mask, &[[0, 15]], 0.001),
            Err(UvPrintError::SeamMismatch { .. })
        ));
        assert_eq!(tile, source);

        print.put_pixel(15, 0, Rgba([128, 128, 128, 255]));
        let receipt = apply_matsynth_uv_print(&mut tile, &print, &mask, &[[0, 15]], 0.001).unwrap();
        assert_eq!(receipt.updated_texels, 2);
        assert!((tile.texels[0].albedo_height[0] - 0.21586).abs() < 0.00001);
        assert_eq!(tile.texels[0].albedo_height[3], -0.02);
        assert_eq!(tile.texels[15].albedo_height[3], 0.01);
        tile.texels[0] = source.texels[0];
        tile.texels[15] = source.texels[15];
        assert_eq!(tile, source);
    }
}
