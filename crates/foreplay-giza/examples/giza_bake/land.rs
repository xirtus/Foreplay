// SPDX-License-Identifier: MPL-2.0
//! The shape of the land: heights measured by radar from the Space Shuttle (SRTM, NASA, free to
//! all), with the pyramids and the houses of today taken off, worked over by TerrainForge where one
//! comes close, and levelled where the builders levelled it.

use super::Res;
use bevy_math::Vec2;
use foreplay_giza::{CORNER, FIELD, WIDE};
use foreplay_polyamour::giza_plateau::{PLACES, SPHINX};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{MapConfig, MapPlace};

/// Pavement of the Great Pyramid above the sea.
const SEA: f32 = 60.0;

pub struct Land {
    /// Height and metres from the middle of the arm of the Nile, `WIDE` cells.
    pub wide: Vec<[f32; 2]>,
    /// Bare ground of the field.
    pub field: Vec<f32>,
}

pub fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn cubic(a: &[f32], n: usize, x: f32, z: f32) -> f32 {
    let w = |f: f32| [(1.0 - f).powi(3) / 6.0, 2.0 / 3.0 - f * f + f * f * f / 2.0, (1.0 + 3.0 * (f + f * f - f * f * f)) / 6.0, f * f * f / 6.0];
    let (i, j) = (x.floor(), z.floor());
    let (wx, wz) = (w(x - i), w(z - j));
    let at = |i: i64, j: i64| a[j.clamp(0, n as i64 - 1) as usize * n + i.clamp(0, n as i64 - 1) as usize];
    (0..4).map(|b| wz[b] * (0..4).map(|k| wx[k] * at(i as i64 + k as i64 - 1, j as i64 + b as i64 - 1)).sum::<f32>()).sum()
}

impl Land {
    pub fn at(&self, x: f32, z: f32) -> f32 {
        cubic(&self.field, FIELD.0, (x - CORNER[0]) / FIELD.1 - 0.5, (z - CORNER[1]) / FIELD.1 - 0.5)
    }
}

/// Levels that the builders cut: middle, half sides, height, how far the slope down to it runs.
fn levels() -> Vec<([f32; 2], [f32; 2], f32, f32)> {
    let mut v: Vec<_> = PLACES.iter().filter(|p| p.id != SPHINX.id).map(|p| ([p.at.x as f32, p.at.z as f32], [p.half as f32; 2], p.at.y as f32, 60.0)).collect();
    // the queens' row and the tombs east of Khufu, the tombs in the west, and the queens of Menkaure
    v.push(([255.0, 10.0], [112.0, 112.0], -0.6, 45.0));
    v.push(([-322.0, -66.0], [172.0, 128.0], 1.5, 60.0));
    v.push(([-590.0, 835.0], [70.0, 34.0], 11.5, 40.0));
    // the hollow of the Sphinx with the temples before it
    let s = SPHINX.at;
    v.push(([s.x as f32 + 2.0, s.z as f32 + 2.0], [44.0, 25.0], s.y as f32 + 0.35, 5.0));
    // the terrace of the temples before it, with a slope down to the harbour
    v.push(([s.x as f32 + 76.0, s.z as f32 + 26.0], [34.0, 66.0], s.y as f32 - 0.5, 34.0));
    v
}

pub fn grow() -> Res<Land> {
    let raw = include_bytes!("../../data/giza_srtm.bin");
    let (n, cell) = WIDE;
    let half = n as f32 * cell * 0.5;
    let mut dem: Vec<f32> = raw.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) * 0.1 - SEA).collect();
    // the valley of today is silt that came after the first kings: under it the rock goes on down
    for h in &mut dem {
        *h -= 9.0 * ease(-34.0, -41.0, *h);
    }
    // where the shelf ends, row by row, evened along the valley; the arm of the Nile ran 330 m off it
    let edge: Vec<f32> = (0..n).map(|j| (0..n).rev().find(|i| dem[j * n + i] > -30.0 && (*i as f32) < 0.86 * n as f32).map_or(0.0, |i| (i as f32 + 0.5) * cell - half)).collect();
    let bank: Vec<f32> = (0..n)
        .map(|j| {
            let edge = &edge;
            let near = |r: i64| (-r..=r).map(move |d| edge[(j as i64 + d).clamp(0, n as i64 - 1) as usize]);
            let most = near(9).fold(f32::MIN, f32::max);
            most * 0.5 + near(22).fold(0.0, |a, e| a + e / 45.0) * 0.5
        })
        .collect();
    let bank: Vec<f32> = (0..n).map(|j| (-14i64..=14).map(|d| bank[(j as i64 + d).clamp(0, n as i64 - 1) as usize]).sum::<f32>() / 29.0 + 330.0).collect();
    let river: Vec<[f32; 2]> = (0..n).map(|j| [bank[j], (j as f32 + 0.5) * cell - half]).collect();
    let wide: Vec<[f32; 2]> = (0..n * n)
        .map(|i| {
            let p = [((i % n) as f32 + 0.5) * cell - half, ((i / n) as f32 + 0.5) * cell - half];
            let to = |a: [f32; 2], b: [f32; 2]| {
                let (d, q) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
                let t = ((d[0] * q[0] + d[1] * q[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
                (q[0] - d[0] * t).hypot(q[1] - d[1] * t)
            };
            let j = i / n;
            let near = river[j.saturating_sub(60)..(j + 60).min(n)].windows(2).map(|w| to(w[0], w[1])).fold(f32::MAX, f32::min);
            // the harbour before the temples of the valley, dug from the arm
            let harbour = to([560.0, 470.0], [bank[n / 2 + 14], 470.0]) + 25.0;
            let side = if p[0] < bank[j] { -1.0 } else { 1.0 };
            [dem[i], side * near.min(harbour)]
        })
        .collect();

    // TerrainForge works on the measured shape
    let (cells, size) = (1025u32, 5200.0f32);
    let step = size / (cells - 1) as f32;
    let low = Vec2::new(CORNER[0] + FIELD.0 as f32 * FIELD.1 * 0.5 - size * 0.5, CORNER[1] + FIELD.0 as f32 * FIELD.1 * 0.5 - size * 0.5);
    let far = |x: f32, z: f32| cubic(&dem, n, (x + half) / cell - 0.5, (z + half) / cell - 0.5);
    let level = |x: f32, z: f32, mut y: f32| {
        for (at, h, to, run) in levels() {
            let d = ((x - at[0]).abs() - h[0]).max((z - at[1]).abs() - h[1]);
            y += (to - y) * ease(run, 0.0, d);
        }
        y
    };
    let mut ground = HeightField::new(cells, cells, low, step)?;
    for j in 0..cells {
        for i in 0..cells {
            let (x, z) = (low.x + i as f32 * step, low.y + j as f32 * step);
            // the hill in the south from which one looks over it all; it stands a little higher than it does
            let hill = |at: [f32; 2], r: [f32; 2], tall: f32| tall * (-((x - at[0]) / r[0]).powi(2) - ((z - at[1]) / r[1]).powi(2)).exp();
            let more = hill([90.0, 1215.0], [190.0, 130.0], 40.0) + hill([-190.0, 1330.0], [260.0, 150.0], 26.0);
            ground.data[(j * cells + i) as usize] = level(x, z, far(x, z) + more);
        }
    }
    let mut config = MapConfig { seed: 2560, roads: 1, size_m: size, cells, origin: low, ..MapConfig::new(MapPlace::Highland) };
    config.paths.sea_m = Some(-45.0);
    config.paths.obstacles.extend(PLACES.map(|p| [p.at.x as f32, p.at.z as f32, p.half as f32 * 1.3]));
    let map = config.grow_on(&ground)?;
    let grown = map.height_field();
    let field = (0..FIELD.0 * FIELD.0)
        .map(|i| {
            let p = Vec2::new(CORNER[0] + ((i % FIELD.0) as f32 + 0.5) * FIELD.1, CORNER[1] + ((i / FIELD.0) as f32 + 0.5) * FIELD.1);
            let plan = ground.sample_bilinear(p);
            // keeps the measured shape within a few metres
            let y = plan + 4.0 * ((grown.sample_bilinear(p) - plan) / 4.0).tanh();
            level(p.x, p.y, y)
        })
        .collect();
    Ok(Land { wide, field })
}
