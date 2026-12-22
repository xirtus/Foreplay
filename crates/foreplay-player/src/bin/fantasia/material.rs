// SPDX-License-Identifier: MPL-2.0
//! The production bark recipe and its comparison to the browser's reference scan.

use foreplay_matsynth::{
    ab,
    field::Field,
    material::{Material, from_srgb, to_srgb},
    presets,
};
use image::{GrayImage, RgbaImage, imageops::FilterType};
use std::path::Path;

const STEM: &str = "metasequoia_bark";
const SIZE: u32 = 512;
pub(super) const WIDTH_METRES: f32 = 1.9;

pub(super) struct Bark {
    pub color_rough: RgbaImage,
    pub normal_ao: RgbaImage,
}

fn grow(side: u32) -> Result<Material, String> {
    let mut preset = presets::get(STEM).ok_or("MatSynth is missing the metasequoia bark preset")?;
    *preset.size_m() = WIDTH_METRES;
    if let foreplay_matsynth::preset::Engine::Bark(profile) = &mut preset.engine {
        profile.mean_len *= 1.24;
        profile.scale_lift = 0.0;
        profile.flake_lift *= 0.58;
    }
    preset.finish.patina_cells = 15.0;
    preset.finish.patina_cover = 0.09;
    preset.finish.patina_col = [0.21, 0.25, 0.19];
    preset.finish.grit = 0.08;
    let mut bark = preset.grow(side as usize);
    let pale_lichen = [0.31, 0.33, 0.28];
    let side_f = side as f32;
    for (index, pixel) in bark.albedo.iter_mut().enumerate() {
        let u = (index % side as usize) as f32 / side_f;
        let v = (index / side as usize) as f32 / side_f;
        let streak = foreplay_matsynth::noise::fbm(u * 3.0, v, 9, 3, 0.56, 19);
        let fleck = foreplay_matsynth::noise::fbm(u, v, 61, 2, 0.58, 753);
        let cover = foreplay_matsynth::noise::smooth(0.29, 0.51, fleck + streak * 0.6) * 0.54;
        for i in 0..3 {
            pixel[i] += (pale_lichen[i] - pixel[i]) * cover;
        }
    }
    // The original scan, filtered to the 512 px match tile, has a mean
    // sRGB triplet of 88/61/42, a brightness spread of 14, and 10.2° mean
    // normal tilt. Keep the grown furrows and tune palette and relief here.
    let target = [88.0 / 255.0, 61.0 / 255.0, 42.0 / 255.0];
    let mut sum = [0.0f64; 3];
    for pixel in &bark.albedo {
        for i in 0..3 {
            sum[i] += f64::from(to_srgb(pixel[i]));
        }
    }
    let average = sum.map(|total| (total / bark.albedo.len() as f64) as f32);
    for pixel in &mut bark.albedo {
        for i in 0..3 {
            pixel[i] =
                from_srgb((target[i] + (to_srgb(pixel[i]) - average[i]) * 0.86).clamp(0.0, 1.0));
        }
    }
    let average_tilt = bark
        .normals()
        .iter()
        .map(|n| n[2].clamp(-1.0, 1.0).acos())
        .sum::<f32>()
        / bark.height.d.len() as f32;
    let relief = (10.2f32.to_radians().tan() / average_tilt.tan().max(0.001)).clamp(0.48, 1.65);
    for height in &mut bark.height.d {
        *height *= relief;
    }
    Ok(bark)
}

fn load_rgb(root: &Path, suffix: &str, side: u32) -> Result<image::RgbImage, String> {
    let path = root.join(format!("bark/metasequoia-{suffix}.jpg"));
    image::open(&path)
        .map(|m| m.resize_exact(side, side, FilterType::Triangle).into_rgb8())
        .map_err(|err| format!("{}: {err}", path.display()))
}

fn scan(root: &Path, side: u32) -> Result<(ab::Layers, Vec<f32>), String> {
    let color = load_rgb(root, "diffuse", side)?;
    let normal = load_rgb(root, "normal-gl", side)?;
    let rough = load_rgb(root, "roughness", side)?;
    let ao = load_rgb(root, "ao", side)?;
    let decode = |value: u8| value as f32 / 255.0;
    let n = side as usize;
    Ok((
        ab::Layers {
            n,
            albedo: color
                .pixels()
                .map(|pixel| pixel.0.map(|c| from_srgb(decode(c))))
                .collect(),
            normal: normal
                .pixels()
                .map(|pixel| {
                    bevy_math::Vec3::from_array(pixel.0.map(|c| 2.0 * decode(c) - 1.0))
                        .normalize_or(bevy_math::Vec3::Z)
                        .to_array()
                })
                .collect(),
            rough: Field {
                n,
                d: rough.pixels().map(|pixel| decode(pixel[0])).collect(),
            },
        },
        ao.pixels().map(|pixel| decode(pixel[0])).collect(),
    ))
}

fn byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

impl Bark {
    pub(super) fn prepare(scan_root: Option<&Path>) -> Result<Self, String> {
        let (maps, ao) = if let Some(root) = scan_root {
            scan(root, SIZE)?
        } else {
            let generated = grow(SIZE)?;
            (ab::Layers::from_material(&generated), generated.ao().d)
        };
        Ok(Self::pack(&maps, &ao))
    }

    fn pack(maps: &ab::Layers, ao: &[f32]) -> Self {
        let side = maps.n as u32;
        let pixel = |x: u32, y: u32| y as usize * maps.n + x as usize;
        let color_rough = RgbaImage::from_fn(side, side, |x, y| {
            let i = pixel(x, y);
            let [r, g, b] = maps.albedo[i].map(|c| byte(to_srgb(c)));
            image::Rgba([r, g, b, byte(maps.rough.d[i])])
        });
        let normal_ao = RgbaImage::from_fn(side, side, |x, y| {
            let i = pixel(x, y);
            let [nx, ny, nz] = maps.normal[i].map(|c| byte(c * 0.5 + 0.5));
            image::Rgba([nx, ny, nz, byte(ao[i])])
        });
        Self {
            color_rough,
            normal_ao,
        }
    }
}

pub(super) fn compare(root: &Path, out: &Path) -> Result<(), String> {
    let (reference, _) = scan(root, SIZE)?;
    let material = grow(SIZE)?;
    let generated = ab::Layers::from_material(&material);
    let report = ab::report(
        "Fantasia · Metasequoia bark",
        &ab::stats(&generated),
        &ab::stats(&reference),
    );
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    material.write(out, STEM).map_err(|e| e.to_string())?;
    let ao = material.ao();
    GrayImage::from_fn(SIZE, SIZE, |x, y| {
        image::Luma([byte(ao.d[(y * SIZE + x) as usize])])
    })
    .save(out.join(format!("{STEM}_ao_{SIZE}.png")))
    .map_err(|e| e.to_string())?;
    ab::sheet(
        &reference,
        &generated,
        &out.join("bark-scan-vs-matsynth.png"),
        STEM,
    );
    std::fs::write(out.join("bark-scorecard.md"), &report).map_err(|e| e.to_string())?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metasequoia_preset_cooks_five_usable_material_layers() {
        let first = grow(64).unwrap();
        let second = grow(64).unwrap();
        assert_eq!(first.albedo, second.albedo);
        assert_eq!(first.height.d, second.height.d);
        assert_eq!(first.rough.d, second.rough.d);
        assert_eq!(first.size_m, WIDTH_METRES);
        assert!(first.height.d.iter().all(|v| v.is_finite()));
        let a = ab::Layers::from_material(&first);
        let bytes = Bark::pack(&a, &first.ao().d);
        assert!(
            bytes
                .color_rough
                .pixels()
                .any(|p| *p != bytes.color_rough[(0, 0)])
        );
        assert!(bytes.normal_ao.pixels().all(|p| p[2] >= 128));
        assert!(bytes.normal_ao.pixels().any(|p| p[3] < 255));
    }
}
