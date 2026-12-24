// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The land behind the wave, grown by TerrainForge (`examples/bake_coast.rs`),
//! and the rocks along it, broken by RockForge (`examples/bake_rocks.rs`).

use crate::look::Corner;
use bevy_math::{Quat, Vec3};

/// The coast as corners and triangles; the sea hides what lies deep.
#[must_use]
pub fn coast() -> Option<(Vec<Corner>, Vec<u32>)> {
    let b = include_bytes!("../assets/coast.swell").strip_prefix(b"COAST01\0")?;
    let word = |i: usize| -> Option<[u8; 4]> { b.get(i * 4..i * 4 + 4)?.try_into().ok() };
    let n = u32::from_le_bytes(word(0)?) as usize;
    let (x0, z0, cell) = (f32::from_le_bytes(word(1)?), f32::from_le_bytes(word(2)?), f32::from_le_bytes(word(3)?));
    let (heights, colours) = b.get(16..)?.split_at_checked(n * n * 2)?;
    if colours.len() != n * n * 3 {
        return None;
    }
    let h: Vec<f32> = heights.chunks_exact(2).map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) / 65535.0 * 1000.0 - 50.0).collect();
    let mut corners = Vec::with_capacity(n * n);
    for z in 0..n {
        for x in 0..n {
            let g = |x: usize, z: usize| h[z.min(n - 1) * n + x.min(n - 1)];
            let (l, r, u, d) = (g(x.saturating_sub(1), z), g(x + 1, z), g(x, z.saturating_sub(1)), g(x, z + 1));
            let i = z * n + x;
            corners.push(Corner {
                at: [x0 + x as f32 * cell, h[i], z0 + z as f32 * cell],
                normal: Vec3::new(l - r, 2.0 * cell, u - d).normalize().to_array(),
                colour: std::array::from_fn(|k| (f32::from(colours[i * 3 + k]) / 255.0).powi(2)),
                kind: 10.0,
            });
        }
    }
    let mut index = Vec::new();
    for z in 0..n - 1 {
        for x in 0..n - 1 {
            let i = z * n + x;
            if [i, i + 1, i + n, i + n + 1].iter().all(|k| h[*k] < -3.0) {
                continue;
            }
            index.extend([i, i + n, i + 1, i + 1, i + n, i + n + 1].map(|v| v as u32));
        }
    }
    strew(&mut corners, &mut index, &h, n, (x0, z0, cell));
    Some((corners, index))
}

struct Rock {
    /// Place, normal, and how hard, how fresh and how open the skin is.
    skin: Vec<(Vec3, Vec3, [f32; 3])>,
    index: Vec<u32>,
}

fn rocks() -> Option<Vec<Rock>> {
    let mut b = include_bytes!("../assets/rocks.swell").strip_prefix(b"ROCKS01\0")?;
    let word = |b: &mut &[u8]| -> Option<[u8; 4]> {
        let (a, rest) = b.split_at_checked(4)?;
        *b = rest;
        a.try_into().ok()
    };
    let count = u32::from_le_bytes(word(&mut b)?);
    (0..count)
        .map(|_| {
            let (corners, corners_of) = (u32::from_le_bytes(word(&mut b)?) as usize, u32::from_le_bytes(word(&mut b)?) as usize);
            let reach = f32::from_le_bytes(word(&mut b)?);
            let (skin, rest) = b.split_at_checked(corners * 12)?;
            let (index, rest) = rest.split_at_checked(corners_of * 2)?;
            b = rest;
            let skin = skin
                .chunks_exact(12)
                .map(|c| {
                    let p = |k: usize| f32::from(i16::from_le_bytes([c[k * 2], c[k * 2 + 1]])) / 32767.0 * reach;
                    let n = |k: usize| f32::from(c[6 + k] as i8);
                    (Vec3::new(p(0), p(1), p(2)), Vec3::new(n(0), n(1), n(2)).normalize_or(Vec3::Y), std::array::from_fn(|k| f32::from(c[9 + k]) / 255.0))
                })
                .collect();
            Some(Rock { skin, index: index.chunks_exact(2).map(|i| u32::from(u16::from_le_bytes([i[0], i[1]]))).collect() })
        })
        .collect()
}

/// Boulders where the land meets the sea, in heaps with sand between, and a few stacks out in the water.
fn strew(corners: &mut Vec<Corner>, index: &mut Vec<u32>, h: &[f32], n: usize, (x0, z0, cell): (f32, f32, f32)) {
    let Some(rocks) = rocks() else { return };
    let luck = |k: usize, s: u32| {
        let v = ((k as f32 * 12.9898 + s as f32 * 78.233).sin() * 43758.547).fract();
        if v < 0.0 { v + 1.0 } else { v }
    };
    let mut put = |rock: &Rock, at: Vec3, turn: Quat, size: f32| {
        let base = corners.len() as u32;
        corners.extend(rock.skin.iter().map(|(p, normal, [hard, fresh, open])| {
            let p = at + turn * (*p * size);
            let normal = turn * *normal;
            // black wet rock by the water, grey above it, green where rain and soil stay
            let dry = ((p.y - 1.5) / 5.0).clamp(0.0, 1.0);
            let stone = Vec3::new(0.030, 0.030, 0.032).lerp(Vec3::new(0.135, 0.122, 0.108), dry * (0.55 + 0.45 * hard)).lerp(Vec3::new(0.20, 0.17, 0.14), fresh * 0.5 * dry);
            let grown = ((normal.y - 0.55) / 0.3).clamp(0.0, 1.0) * ((p.y - 5.0) / 6.0).clamp(0.0, 1.0);
            let stone = stone.lerp(Vec3::new(0.050, 0.105, 0.024), grown) * (0.35 + 0.65 * open);
            // the sea breaks round its foot
            let foam = (1.0 - (p.y - 0.25 - 0.9 * (p.x * 0.9 + p.z * 1.3).sin().abs()) / 0.5).clamp(0.0, 1.0);
            Corner { at: p.to_array(), normal: normal.to_array(), colour: stone.lerp(Vec3::splat(0.80), foam * 0.9).to_array(), kind: 10.0 }
        }));
        index.extend(rock.index.iter().map(|i| i + base));
    };
    let shore = |x: usize| (1..n).find(|z| h[(z - 1) * n + x] < 0.0 && h[z * n + x] >= 0.0);
    for x in 2..n - 2 {
        let Some(z) = shore(x) else { continue };
        // heaps, with open beach between them
        let heap = (x as f32 * 0.21).sin() + 0.6 * (x as f32 * 0.083 + 1.0).sin();
        if heap < 0.55 {
            continue;
        }
        for k in 0..3 {
            let id = x * 8 + k;
            let kind = 2 + (luck(id, 1) * 3.0) as usize % 3;
            let at = Vec3::new(x0 + (x as f32 + luck(id, 2)) * cell, 0.0, z0 + (z as f32 - 1.6 + 2.0 * luck(id, 3)) * cell);
            let turn = Quat::from_rotation_y(luck(id, 4) * std::f32::consts::TAU) * Quat::from_rotation_z((luck(id, 5) - 0.5) * 0.5);
            if let Some(r) = rocks.get(kind) {
                put(r, at - Vec3::Y * 0.4, turn, 0.5 + 1.5 * luck(id, 6).powi(2));
            }
        }
    }
    for (k, (x, off, size)) in [(330.0f32, 95.0f32, 1.0f32), (375.0, 78.0, 0.62), (620.0, 120.0, 1.25), (655.0, 100.0, 0.7), (980.0, 90.0, 0.95), (1240.0, 140.0, 1.35), (1290.0, 118.0, 0.8)].into_iter().enumerate() {
        let i = (((x - x0) / cell) as usize).min(n - 1);
        let Some(z) = shore(i) else { continue };
        if let Some(r) = rocks.get(k % 2) {
            put(r, Vec3::new(x, -2.0, z0 + z as f32 * cell - off), Quat::from_rotation_y(k as f32 * 1.9), size);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_bay_has_rocks_and_every_triangle_has_its_corners() {
        let (corners, index) = super::coast().expect("the bay");
        assert!(super::rocks().expect("the rocks").len() == 5);
        assert!(corners.len() > 200 * 200 && index.iter().all(|i| (*i as usize) < corners.len()));
        println!("{} triangles", index.len() / 3);
    }
}
