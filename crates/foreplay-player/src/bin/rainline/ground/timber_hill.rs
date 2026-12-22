// SPDX-License-Identifier: MPL-2.0
//! One weathered hillside field for terrain support, materials and dressing.

use std::sync::LazyLock;

use bevy_math::Vec2;
use foreplay_terrain::{
    HeightField, HydraulicErosionConfig, MaskField, ThermalErosionConfig,
    erosion::{erode_hydraulic, erode_thermal},
};

use super::{noise, smooth, unweathered_height};

const ORIGIN: Vec2 = Vec2::new(35.5, 19.0);
const WIDTH: u32 = 35;
const HEIGHT: u32 = 99;
const CELL: f32 = 0.5;
const EXTENT: Vec2 = Vec2::new((WIDTH - 1) as f32 * CELL, (HEIGHT - 1) as f32 * CELL);

struct TimberHill {
    relief: HeightField,
    exposure: MaskField,
    runoff: MaskField,
    talus: MaskField,
}

static HILL: LazyLock<TimberHill> = LazyLock::new(TimberHill::cook);

fn footprint(p: Vec2) -> f32 {
    let q = p - ORIGIN;
    let edge = q.min(EXTENT - q);
    smooth(0.0, 2.7, edge.x) * smooth(0.0, 4.5, edge.y)
}

fn bedding(p: Vec2, base: f32) -> (f32, f32) {
    let seam = noise(p.x * 0.23 + 5.9, p.y * 0.17 + 31.2);
    let joint = noise(p.x * 0.46 - p.y * 0.12, p.y * 0.29 + 65.0);
    let exposure = smooth(0.24, 0.75, seam * 0.52 + joint * 0.48);
    let bed_coordinate = p.x * 0.57 + p.y * 0.22 + base * 0.49 + 0.46 * (seam - 0.5);
    let phase = bed_coordinate.rem_euclid(1.0);
    let ledge = smooth(0.21, 0.68, phase) - phase;
    let block = noise(p.x * 0.62 + base * 0.24, p.y * 0.51 + 4.1) - 0.5;
    let shoulder = (noise(p.x * 0.38 + 1.8, p.y * 0.21 - 12.6) - 0.43) * 1.04;
    (
        shoulder + exposure * (1.93 * ledge + 0.75 * block),
        exposure,
    )
}

impl TimberHill {
    fn cook() -> Self {
        let mut raw = HeightField::new(WIDTH, HEIGHT, ORIGIN, CELL).expect("valid hillside grid");
        let mut rock = vec![0.0; raw.data.len()];
        for z in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = (z * WIDTH + x) as usize;
                let p = ORIGIN + Vec2::new(x as f32, z as f32) * CELL;
                let base = unweathered_height(p.x, p.y);
                let (relief, exposure) = bedding(p, base);
                raw.data[i] = base + relief;
                rock[i] = exposure;
            }
        }
        let hydraulic = erode_hydraulic(
            &raw,
            &HydraulicErosionConfig {
                iterations: 12,
                rain_rate: 0.085,
                erode_rate: 0.37,
                sediment_capacity: 1.7,
                ..Default::default()
            },
            0x1b93_7add,
        )
        .expect("bounded hydraulic hillside cook");
        let talus = erode_thermal(
            &hydraulic.eroded_height,
            &ThermalErosionConfig {
                iterations: 5,
                talus_angle_deg: 39.0,
                transfer_rate: 0.26,
            },
        )
        .expect("bounded hillside talus cook");
        let mut relief = raw.clone();
        let mut exposure = hydraulic.erosion_mask.clone();
        for z in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = (z * WIDTH + x) as usize;
                let p = ORIGIN + Vec2::new(x as f32, z as f32) * CELL;
                let eroded = hydraulic.eroded_height.data[i];
                // Tough beds retain some original relief. The transport pass
                // can do more work in the intervening weathered soil.
                let cut = (eroded - raw.data[i]).clamp(-0.72, 0.33);
                let deposit = (talus.height.data[i] - eroded).clamp(-0.36, 0.39);
                relief.data[i] = raw.data[i] - unweathered_height(p.x, p.y)
                    + cut * (1.0 - 0.41 * rock[i])
                    + deposit * (1.0 - 0.30 * rock[i]);
                let uv = Vec2::new(
                    x as f32 / (WIDTH - 1) as f32,
                    z as f32 / (HEIGHT - 1) as f32,
                );
                let scour = hydraulic.erosion_mask.sample_bilinear_uv(uv.x, uv.y);
                let face = (0.48 * rock[i] + 0.58 * scour + 0.18 * (-cut).max(0.0)).min(1.0);
                exposure.set_f32(x, z, face);
            }
        }
        Self {
            relief,
            exposure,
            runoff: hydraulic.flow_mask,
            talus: talus.scree_mask,
        }
    }
}

pub(super) fn weathered_relief(p: Vec2) -> f32 {
    let taper = footprint(p);
    if taper > 0.0 {
        HILL.relief.sample_bilinear(p) * taper
    } else {
        0.0
    }
}

pub(crate) fn timber_hill_masks(p: Vec2) -> [f32; 3] {
    let taper = footprint(p);
    if taper <= 0.0 {
        return [0.0; 3];
    }
    let uv = (p - ORIGIN) / EXTENT;
    [&HILL.exposure, &HILL.runoff, &HILL.talus]
        .map(|mask| mask.sample_bilinear_uv(uv.x, uv.y) * taper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weathering_changes_support_and_exposes_bedrock_at_each_elevation() {
        for x in [39.0, 43.0, 47.0] {
            let mut raised: f32 = 0.0;
            let mut lowered: f32 = 0.0;
            let mut strongest = [0.0_f32; 3];
            for z in 24..=62 {
                let p = Vec2::new(x, z as f32);
                let relief = weathered_relief(p);
                raised = raised.max(relief);
                lowered = lowered.max(-relief);
                for (peak, mask) in strongest.iter_mut().zip(timber_hill_masks(p)) {
                    assert!((0.0..=1.0).contains(&mask), "mask at {p}: {mask}");
                    *peak = peak.max(mask);
                }
            }
            assert!(
                raised > 0.09 && lowered > 0.13,
                "relief near x={x}: {raised}, {lowered}"
            );
            assert!(
                strongest[0] > 0.26 && strongest[1] > 0.0,
                "masks near x={x}: {strongest:?}"
            );
            if x < 45.0 {
                assert!(strongest[2] > 0.0, "no talus below the crest near x={x}");
            }
        }
        for p in [Vec2::new(33.0, 42.0), ORIGIN, ORIGIN + EXTENT] {
            assert_eq!(weathered_relief(p), 0.0);
            assert_eq!(timber_hill_masks(p), [0.0; 3]);
        }
    }
}
