// SPDX-License-Identifier: MPL-2.0
//! Single blocks of quarried and weathered stone (`foreplay-polyamour::worn_stone`).
//!
//! Licensed under `MPL-2.0`.
//!
//! No two blocks of an old wall are alike: faces lie out of square, corners have broken off, soft
//! beds are washed out and hard ones stand proud, tops are rounded by the feet and the wind of
//! centuries. [`worn_block`] makes one such block as a closed mesh. However worn it is, its box
//! keeps the size asked for, so blocks set side by side still touch, and the open joints between
//! them come from their shape.

use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::soft_box;
use crate::giza_carve::chunk;
use crate::take_apart::lumps;
use bevy_math::DVec3;

/// A number from 0 to 1 that belongs to `seed` and `k`.
pub(crate) fn dice(seed: u64, k: u64) -> f64 {
    let mut h = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ k.wrapping_mul(0xd6e8_feb8_6659_fd93);
    h = (h ^ h >> 32).wrapping_mul(0xd6e8_feb8_6659_fd93);
    h = (h ^ h >> 32).wrapping_mul(0xd6e8_feb8_6659_fd93);
    ((h ^ h >> 32) >> 11) as f64 / (1_u64 << 53) as f64
}

/// Smooth noise from 0 to 1 with one bump a metre.
pub(crate) fn noise(p: DVec3, seed: u64) -> f64 {
    let i = p.floor();
    let t = p - i;
    let s = t * t * (DVec3::splat(3.0) - t * 2.0);
    let h = |x: f64, y: f64, z: f64| {
        let k = ((i.x + x) as i64 as u64).wrapping_mul(73_856_093)
            ^ ((i.y + y) as i64 as u64).wrapping_mul(19_349_663)
            ^ ((i.z + z) as i64 as u64).wrapping_mul(83_492_791);
        dice(seed, k)
    };
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let row = |y: f64, z: f64| mix(h(0.0, y, z), h(1.0, y, z), s.x);
    mix(
        mix(row(0.0, 0.0), row(1.0, 0.0), s.y),
        mix(row(0.0, 1.0), row(1.0, 1.0), s.y),
        s.z,
    )
}

/// The block as a field, below zero inside.
fn field(size: DVec3, wear: f64, seed: u64) -> impl Fn(DVec3) -> f64 + Sync {
    let h = size * 0.5;
    let least = h.min_element();
    // a chip cannot lose as much as a block
    let part = (least / 0.30).min(1.0);
    let d = move |k: u64| dice(seed, k);
    let s = move |k: u64| dice(seed, k) * 2.0 - 1.0;
    // each side leans its own way
    let lean: [[f64; 2]; 6] =
        std::array::from_fn(|i| [s(10 + i as u64) * 0.05, s(20 + i as u64) * 0.05]);
    let back: [f64; 6] =
        std::array::from_fn(|i| least * (0.02 + 0.05 * d(30 + i as u64)) * (0.6 + wear));
    let round = least * (0.05 + 0.06 * d(40) + 0.14 * wear * d(41).powi(3));
    // broken corners and edges: planes that cut across them, mostly at the top
    let chips: Vec<(DVec3, f64)> = (0..(2.0 + 6.0 * wear) as u64)
        .map(|i| {
            let up = if d(50 + i) < 0.75 { 1.0 } else { -1.0 };
            let side = DVec3::new(s(60 + i), up * (0.35 + 0.8 * d(70 + i)), s(80 + i))
                .normalize_or(DVec3::Y);
            // how far out the box reaches that way, less the piece that is gone
            let reach = h.dot(side.abs());
            (
                side,
                reach - least * (0.08 + (0.25 + 0.50 * wear) * d(90 + i).powi(2)) - round * 0.4,
            )
        })
        .collect();
    let beds = 3.2 + 3.5 * d(100);
    move |p: DVec3| {
        let mut out = f64::MIN;
        let mut q = [0.0; 3];
        for k in 0..3 {
            let (u, v) = (p[(k + 1) % 3], p[(k + 2) % 3]);
            let side = |i: usize, x: f64| {
                x - (h[k] - back[i] - (lean[i][0] * u + lean[i][1] * v).abs() * 0.8)
            };
            q[k] = side(k * 2, p[k]).max(side(k * 2 + 1, -p[k])) + round;
            out = out.max(q[k]);
        }
        let mut f = DVec3::from(q).max(DVec3::ZERO).length() + out.min(0.0) - round;
        for (n, r) in &chips {
            // a break is not flat
            f = f
                .max(p.dot(*n) - r + 0.10 * part * ((noise(p * 3.1, seed ^ 5) - 0.5).abs() - 0.15));
        }
        // beds: thin layers, each worn back by its own amount, and wavy
        let y = p.y * beds + 0.5 * noise(p * DVec3::new(0.9, 0.4, 0.9), seed ^ 7);
        let (i, t) = (y.floor(), y - y.floor());
        let bed = |i: f64| dice(seed ^ 11, i as i64 as u64).powi(2);
        let t = ((t - 0.35) / 0.3).clamp(0.0, 1.0);
        let washed = bed(i) + (bed(i + 1.0) - bed(i)) * t * t * (3.0 - 2.0 * t);
        let patch = noise(p * 1.1 + DVec3::splat(3.7), seed ^ 13);
        f += washed * wear * part * 0.20 * patch;
        f += (noise(p * 2.1, seed ^ 17) - 0.45).max(0.0) * (0.03 + 0.10 * wear) * part;
        // creases where flakes split off
        f += (0.22 - (noise(p * 2.7 + DVec3::splat(9.1), seed ^ 29) - 0.5).abs()).max(0.0)
            * 0.16
            * wear
            * part;
        f += (noise(p * 6.5, seed ^ 19) - 0.3).max(0.0) * (0.025 + 0.025 * wear) * part;
        f += (noise(p * 15.0, seed ^ 23) - 0.4).max(0.0) * 0.018 * part;
        f * 0.7
    }
}

/// One block of this size, centred on the origin. `wear` runs from 0 (as it left the quarry) to 1
/// (four and a half thousand years in the open). `cell` is the size of the smallest detail.
#[must_use]
pub fn worn_block(size: DVec3, wear: f64, seed: u64, cell: f64) -> PieceMesh {
    let size = size.max(DVec3::splat(0.05));
    let f = field(size, wear.clamp(0.0, 1.0), seed);
    let h = size * 0.5 + 0.01;
    let mut m = chunk(&f, -h, h, cell.min(size.min_element() * 0.34)).unwrap_or_default();
    // a splinter that came loose is not part of the block
    m = lumps(&m)
        .into_iter()
        .max_by_key(|l| l.indices.len())
        .unwrap_or_default();
    // the box of the block is the one asked for
    let all = || m.vertices.iter().map(|v| DVec3::from(v.pos.map(f64::from)));
    let (lo, hi) = (
        all().fold(DVec3::INFINITY, DVec3::min),
        all().fold(DVec3::NEG_INFINITY, DVec3::max),
    );
    let (c, k) = ((lo + hi) * 0.5, size / (hi - lo).max(DVec3::splat(1e-6)));
    for v in &mut m.vertices {
        v.pos = ((DVec3::from(v.pos.map(f64::from)) - c) * k)
            .as_vec3()
            .to_array();
        v.normal = (DVec3::from(v.normal.map(f64::from)) / k)
            .normalize_or(DVec3::Y)
            .as_vec3()
            .to_array();
    }
    m
}

/// Sand blown against a wall that stands at -z: highest there, running out to nothing at +z.
#[must_use]
pub fn heap(size: DVec3, seed: u64) -> Vec<PieceLod> {
    let h = size * 0.5;
    let f = move |p: DVec3| {
        let t = ((p.z + h.z) / size.z).clamp(0.0, 1.0);
        let side = (1.0 - (p.x / h.x).powi(2) * 0.9
            + 0.5 * (noise(DVec3::new(p.x * 2.3, 5.0, 0.0), seed) - 0.5))
            .clamp(0.0, 1.0);
        let top = size.y
            * (1.0 - t).powf(1.2)
            * side
            * (0.55 + 0.45 * noise(DVec3::new(p.x * 2.6, 0.0, p.z * 2.6), seed))
            - 0.01;
        (p.y + h.y - top) * 0.6
    };
    [(0.05, 120.0), (0.16, 0.0)]
        .into_iter()
        .filter_map(|(cell, min_px)| {
            Some(PieceLod {
                mesh: lumps(&chunk(&f, -h, h, cell)?)
                    .into_iter()
                    .max_by_key(|l| l.indices.len())?,
                min_px,
            })
        })
        .collect()
}

/// The same block for the near, the middle and the far distance.
#[must_use]
pub fn worn_lods(size: DVec3, wear: f64, seed: u64, cell: f64) -> Vec<PieceLod> {
    let mut lods: Vec<PieceLod> = [(1.0, 330.0), (2.2, 120.0), (4.5, 34.0)]
        .map(|(k, min_px)| PieceLod {
            mesh: worn_block(size, wear, seed, cell * k),
            min_px,
        })
        .into();
    // a chip stays a broken shape however far away; a block far off is a box
    let small = size.max_element() < 0.7;
    let far = if small {
        worn_block(size, wear, seed, 1.0)
    } else {
        soft_box(size * -0.5, size * 0.5, size.min_element() * 0.10)
    };
    lods.push(PieceLod {
        mesh: far,
        min_px: 0.0,
    });
    lods
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::take_apart::solid_fault;

    #[test]
    fn blocks_are_closed_and_fill_their_box() {
        for seed in 0..60 {
            let k = if seed % 3 == 0 { 0.2 } else { 1.0 };
            let size = k * DVec3::new(
                0.5 + 1.6 * dice(seed, 1),
                0.5 + 0.9 * dice(seed, 2),
                0.6 + dice(seed, 3),
            );
            for l in worn_lods(size, dice(seed, 4), seed, 0.06) {
                let f = solid_fault(&l.mesh);
                assert_eq!((f.open_edges, f.lumps), (0, 1), "block {seed}");
                let top = l
                    .mesh
                    .vertices
                    .iter()
                    .map(|v| f64::from(v.pos[1]))
                    .fold(f64::MIN, f64::max);
                assert!((top - size.y * 0.5).abs() < 1e-3);
            }
        }
    }
}
