// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The land behind the wave, grown by TerrainForge (`examples/bake_coast.rs`).

use crate::look::Corner;
use bevy_math::Vec3;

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
    Some((corners, index))
}
