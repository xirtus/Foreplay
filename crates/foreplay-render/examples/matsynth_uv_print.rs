// SPDX-License-Identifier: MPL-2.0
//! Validate a candidate chart-aligned print and export the merged MatSynth albedo.

use std::{env, error::Error, fs};

use foreplay_render::rays_house::causal_matsynth::{
    MATSYNTH_TILE_DIM, MatsynthCausalTile, apply_matsynth_uv_print,
};
use image::{GrayImage, Luma, Rgba, RgbaImage};

fn srgb8(linear: f32) -> u8 {
    let encoded = if linear <= 0.0031308 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (encoded.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!(
            "matsynth_uv_print BASE.png PRINT.png MASK.png SEAMS.csv MAX_LINEAR_SEAM_DELTA OUT.png"
        );
        println!(
            "Supply a 16×16 sRGB base, an sRGB RGBA candidate, a grayscale author mask, and zero-based row-major seam pairs (left,right), one per line."
        );
        return Ok(());
    }
    let [base, print, mask, seams, max_seam_delta, output] = args.as_slice() else {
        return Err(
            "expected BASE.png PRINT.png MASK.png SEAMS.csv MAX_LINEAR_SEAM_DELTA OUT.png".into(),
        );
    };
    let base = image::open(base)?.into_rgba8();
    let candidate = image::open(print)?.into_rgba8();
    let mask = image::open(mask)?.into_luma8();
    let seam_pairs = fs::read_to_string(seams)?
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| -> Result<[usize; 2], Box<dyn Error>> {
            let (a, b) = line
                .split_once(',')
                .ok_or("expected a comma-separated seam pair")?;
            Ok([a.trim().parse()?, b.trim().parse()?])
        })
        .collect::<Result<Vec<_>, _>>()?;

    let dim = MATSYNTH_TILE_DIM as u32;
    let mut tile = MatsynthCausalTile::default();
    apply_matsynth_uv_print(
        &mut tile,
        &base,
        &GrayImage::from_pixel(dim, dim, Luma([255])),
        &[],
        1.0,
    )?;
    let receipt = apply_matsynth_uv_print(
        &mut tile,
        &candidate,
        &mask,
        &seam_pairs,
        max_seam_delta.parse()?,
    )?;
    let image = RgbaImage::from_fn(dim, dim, |x, y| {
        let [r, g, b, _] = tile.texels[y as usize * MATSYNTH_TILE_DIM + x as usize].albedo_height;
        Rgba([srgb8(r), srgb8(g), srgb8(b), 255])
    });
    image.save(output)?;
    println!(
        "updated_texels={}, max_seam_delta={:.6}",
        receipt.updated_texels, receipt.max_seam_delta
    );
    Ok(())
}
