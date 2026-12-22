// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hillshade pictures (binary PPM) of the layered erosion presets on one 1 km map.
//! `layered_erosion_pictures <out dir>`

use bevy_math::Vec2;
use foreplay_terrain::layered_erosion::{
    ErosionMasks, ErosionPreset, LayeredErosionConfig, erode_layered,
};
use foreplay_terrain::noise::generate_noise_heightfield;
use foreplay_terrain::{HeightField, NoiseConfig};

fn map(res: u32) -> HeightField {
    let cfg = NoiseConfig {
        frequency: 0.0022,
        amplitude: 190.0,
        octaves: 6,
        gain: 0.45,
        ..NoiseConfig::default()
    };
    let cell = 1000.0 / (res - 1) as f32;
    generate_noise_heightfield(res, res, Vec2::ZERO, cell, &cfg, 0).expect("noise")
}

fn picture(
    path: &str,
    h: &HeightField,
    sediment: Option<&HeightField>,
    debris: Option<&HeightField>,
) {
    let mut out = format!("P6\n{} {}\n255\n", h.width, h.height).into_bytes();
    let l = bevy_math::Vec3::new(-0.6, 0.62, -0.5).normalize();
    for z in 0..h.height {
        for x in 0..h.width {
            let n = h.normal_at_cell(x, z);
            let i = (z * h.width + x) as usize;
            let s = n.dot(l).max(0.0) * 0.72 + 0.28 * n.y;
            let mut c = [0.62_f32, 0.60, 0.57];
            for (f, tint) in [(debris, [0.50, 0.44, 0.38]), (sediment, [0.78, 0.70, 0.50])] {
                if let Some(f) = f {
                    let k = (f.data[i] / 1.5).clamp(0.0, 0.8);
                    for (a, t) in c.iter_mut().zip(tint) {
                        *a += (t - *a) * k;
                    }
                }
            }
            out.extend(c.map(|v| ((v * s * 1.45).clamp(0.0, 1.0).powf(0.8) * 255.0) as u8));
        }
    }
    std::fs::write(path, out).expect("write picture");
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    let mut jobs: Vec<(ErosionPreset, u32)> = ErosionPreset::ALL.map(|p| (p, 1024)).to_vec();
    jobs.extend([256, 512, 2048].map(|r| (ErosionPreset::Alpine, r)));
    picture(
        &format!("{dir}/erosion_0_before_1024.ppm"),
        &map(1024),
        None,
        None,
    );
    for (preset, res) in jobs {
        let input = map(res);
        let cfg = LayeredErosionConfig::preset(preset);
        let t = std::time::Instant::now();
        let out = erode_layered(&input, &cfg, &ErosionMasks::default()).expect("erode");
        let ms = t.elapsed().as_millis();
        let n = input.data.len() as f32;
        let mean = |f: &HeightField| f.data.iter().sum::<f32>() / n;
        let max = |f: &HeightField| f.data.iter().fold(0.0_f32, |a, b| a.max(*b));
        let depth: f32 = input
            .data
            .iter()
            .zip(&out.rock.data)
            .map(|(a, b)| a - b)
            .sum::<f32>()
            / n;
        let deepest = input
            .data
            .iter()
            .zip(&out.rock.data)
            .map(|(a, b)| a - b)
            .fold(0.0, f32::max);
        println!(
            "{} {res}: {ms} ms, rock dug mean {depth:.3} m max {deepest:.1}, debris {:.3} (max {:.1}), sediment {:.3} (max {:.1}), flow max {:.0}, ledger {:?}",
            preset.label(),
            mean(&out.debris),
            max(&out.debris),
            mean(&out.sediment),
            max(&out.sediment),
            max(&out.flow),
            out.ledger
        );
        picture(
            &format!("{dir}/erosion_{}_{res}.ppm", preset.label()),
            &out.height,
            Some(&out.sediment),
            Some(&out.debris),
        );
    }
}
