// SPDX-License-Identifier: MPL-2.0
//! Ground, water and neighbours for the pictures of the historic New York buildings.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::soft_box;
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};

use crate::house::Scene;

/// Numbers of the materials in `stone.wgsl`.
pub mod mat {
    pub const GRANITE: u32 = 40;
    pub const STEEL: u32 = 41;
    pub const STONE: u32 = 42;
    pub const ROPE: u32 = 43;
    pub const PAVING: u32 = 44;
    pub const BOARDS: u32 = 45;
    pub const FACADE: u32 = 46;
    pub const STREET: u32 = 47;
    pub const ENAMEL: u32 = 48;
    pub const HALL: u32 = 49;
    pub const LIGHT: u32 = 50;
    pub const RIVER: u32 = 51;
    pub const CANVAS: u32 = 52;
    pub const GOLD: u32 = 53;
}

pub fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

pub fn hash(i: i64, j: i64) -> f64 {
    let mut h = (i as u32).wrapping_mul(0x8da6_b343) ^ (j as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
}
pub fn noise(x: f64, y: f64) -> f64 {
    let (i, j) = (x.floor(), y.floor());
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - i), s(y - j));
    let h = |a: i64, b: i64| hash(i as i64 + a, j as i64 + b);
    let (a, b) = (h(0, 0) + (h(1, 0) - h(0, 0)) * u, h(0, 1) + (h(1, 1) - h(0, 1)) * u);
    a + (b - a) * v
}
pub fn fbm(x: f64, y: f64) -> f64 {
    0.5 * noise(x, y) + 0.25 * noise(x * 2.03 + 7.0, y * 2.03) + 0.15 * noise(x * 4.1, y * 4.1 + 3.0) + 0.1 * noise(x * 8.3, y * 8.3)
}
pub fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Ground as a sheet over `lo`..`hi` with `n` steps each way.
pub fn sheet(s: &mut Scene, lo: DVec2, hi: DVec2, n: [u32; 2], material: u32, a: f32, h: &dyn Fn(f64, f64) -> f64) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for j in 0..=n[1] {
        for i in 0..=n[0] {
            let x = lo.x + (hi.x - lo.x) * f64::from(i) / f64::from(n[0]);
            let z = lo.y + (hi.y - lo.y) * f64::from(j) / f64::from(n[1]);
            let e = 0.15;
            let nr = v3(h(x - e, z) - h(x + e, z), 2.0 * e, h(x, z - e) - h(x, z + e)).normalize();
            vertices.push(ScatterVertex { pos: [x as f32, h(x, z) as f32, z as f32], normal: nr.as_vec3().to_array(), uv: [x as f32, z as f32], aux: 0.0 });
        }
    }
    let w = n[0] + 1;
    for j in 0..n[1] {
        for i in 0..n[0] {
            let q = j * w + i;
            indices.extend([q, q + w, q + 1, q + 1, q + w, q + w + 1]);
        }
    }
    s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices, indices, min_px: 0.0 }], material, two_sided: false });
    let id = (s.protos.len() - 1) as u32;
    s.put(id, DVec3::ZERO, 0.0, DVec3::ONE, a);
}

/// Plain neighbours: a block with a cornice and a step back, windows drawn by the material.
pub fn neighbour(s: &mut Scene, at: DVec3, size: DVec3, seed: i64) {
    let cube: PieceMesh = soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.0);
    let id = s.proto(&cube, mat::FACADE);
    let up = size.y * (0.62 + 0.25 * hash(seed, 3));
    s.put(id, at, 0.0, v3(size.x, up, size.z), 0.0);
    s.put(id, at + DVec3::Y * up, 0.0, v3(size.x + 0.9, 0.7, size.z + 0.9), 0.0);
    s.put(id, at + DVec3::Y * (up + 0.7), 0.0, v3(size.x * 0.8, size.y - up, size.z * 0.8), 0.0);
    s.put(id, at + v3(size.x * 0.12, size.y, 0.0), 0.0, v3(size.x * 0.25, 4.0, size.z * 0.25), 0.0);
}

/// The East River with both shores and the city on them.
pub fn river(s: &mut Scene, tower: f64) {
    let bank = |x: f64, z: f64| {
        let shore = tower + 34.0 + 26.0 * (fbm(z * 0.012, x.signum() * 3.0) - 0.4);
        let up = smooth(shore - 3.0, shore + 3.0, x.abs());
        -3.0 + 5.3 * up + (fbm(x * 0.03, z * 0.03) - 0.4) * 1.6 * up
    };
    for e in [-1.0, 1.0] {
        let (a, b) = (e * (tower - 60.0), e * 1500.0);
        sheet(s, DVec2::new(a.min(b), -1500.0), DVec2::new(a.max(b), 1500.0), [420, 420], mat::STREET, 2.0, &bank);
    }
    sheet(s, DVec2::new(-1500.0, -3000.0), DVec2::new(1500.0, 3000.0), [1, 1], mat::RIVER, 0.0, &|_, _| 0.0);
    for e in [-1.0, 1.0] {
        for i in 0..14i64 {
            for j in -16..16i64 {
                let seed = i * 101 + j * 7 + if e > 0.0 { 5000 } else { 0 };
                let x = e * (tower + 150.0 + 62.0 * i as f64);
                let z = 64.0 * j as f64 + 32.0;
                // the bridge and its approach stay clear
                if z.abs() < 58.0 || hash(seed, 1) < 0.10 {
                    continue;
                }
                let big = e < 0.0 && z < 0.0;
                let h = if big { 24.0 + 150.0 * hash(seed, 2).powi(2) * smooth(0.0, 4.0, i as f64) + 30.0 * hash(seed, 4) } else { 14.0 + 30.0 * hash(seed, 2) };
                neighbour(s, v3(x, bank(x, z) - 0.6, z), v3(38.0 + 12.0 * hash(seed, 5), h, 38.0 + 14.0 * hash(seed, 6)), seed);
            }
        }
    }
}

/// Raised pavement with granite kerbs round it, on ground of the height `h`.
pub fn footway(s: &mut Scene, lo: DVec2, hi: DVec2, h: &dyn Fn(f64, f64) -> f64) {
    let n = ((hi - lo) / 1.5).ceil().max(DVec2::ONE);
    sheet(s, lo + 0.3, hi - 0.3, [n.x as u32, n.y as u32], mat::PAVING, 5.0, h);
    let kerb = soft_box(v3(-0.5, -0.6, -0.15), v3(0.5, 0.004, 0.15), 0.02);
    let id = s.proto(&kerb, mat::PAVING);
    let pts = [v3(lo.x, 0.0, hi.y), v3(hi.x, 0.0, hi.y), v3(hi.x, 0.0, lo.y), v3(lo.x, 0.0, lo.y)];
    for i in 0..4 {
        let (a, b) = (pts[i], pts[(i + 1) % 4]);
        let len = a.distance(b);
        let c = (len / 1.8).round().max(1.0);
        let d = (b - a) / len;
        for j in 0..c as usize {
            let p = a + d * (len * (j as f64 + 0.5) / c) - DVec3::Y.cross(d) * 0.0;
            s.put(id, v3(p.x, h(p.x, p.z), p.z), (-d.z).atan2(d.x), v3(len / c - 0.006, 1.0, 1.0), 1.0);
        }
    }
}

/// Roadway over a whole rectangle, 15 cm under the pavements, a little uneven.
pub fn roadway(s: &mut Scene, lo: DVec2, hi: DVec2, h: &dyn Fn(f64, f64) -> f64) {
    let n = ((hi - lo) / 1.0).ceil();
    let up = |x: f64, z: f64| h(x, z) - 0.15 + 0.05 * (fbm(x * 0.25, z * 0.25) - 0.45);
    sheet(s, lo, hi, [n.x as u32, n.y as u32], mat::STREET, 0.0, &up);
}

/// Wall Street, Nassau Street and Pine Street round Federal Hall.
pub fn wall_street(s: &mut Scene, half: DVec2, steps: f64, rise: f64) {
    let h = move |_x: f64, z: f64| rise * smooth(half.y + 4.0, -half.y - 2.0, z);
    let wall = half.y + steps;
    roadway(s, DVec2::new(-140.0, -120.0), DVec2::new(140.0, 120.0), &h);
    // the lot with its pavement, the blocks across the streets
    footway(s, DVec2::new(-half.x - 4.0, -half.y - 4.5), DVec2::new(120.0, wall + 3.6), &h);
    footway(s, DVec2::new(-130.0, -half.y - 4.5), DVec2::new(-half.x - 12.0, wall + 3.6), &h);
    footway(s, DVec2::new(-130.0, wall + 12.0), DVec2::new(120.0, 115.0), &h);
    footway(s, DVec2::new(-130.0, -115.0), DVec2::new(120.0, -half.y - 11.0), &h);
    let mut put = |x0: f64, x1: f64, z0: f64, z1: f64, up: f64, seed: i64| {
        let (x, z) = ((x0 + x1) * 0.5, (z0 + z1) * 0.5);
        neighbour(s, v3(x, h(x, z) - 1.5, z), v3(x1 - x0, up, z1 - z0), seed);
    };
    put(half.x + 1.5, half.x + 34.0, -half.y, wall - 1.0, 62.0, 11);
    put(half.x + 35.0, half.x + 74.0, -half.y, wall - 1.0, 118.0, 12);
    put(-half.x - 48.0, -half.x - 16.0, -half.y, wall - 1.0, 150.0, 13);
    put(-half.x - 92.0, -half.x - 49.0, -half.y, wall - 1.0, 70.0, 14);
    for (i, (a, b, u)) in [(-92.0, -50.0, 90.0), (-49.0, -14.0, 130.0), (-13.0, 26.0, 105.0), (27.0, 70.0, 160.0)].into_iter().enumerate() {
        put(a, b, -half.y - 50.0, -half.y - 15.0, u, 20 + i as i64);
    }
}

/// City Hall Park: paved square in front, lawns with old trees, the city behind.
pub fn city_hall_park(s: &mut Scene, half: DVec2, front: f64) {
    let h = |x: f64, z: f64| 0.55 * (fbm(x * 0.03, z * 0.03) - 0.45) * smooth(26.0, 60.0, x.abs().max(z - 40.0)) + 0.02 * (fbm(x * 0.4, z * 0.4) - 0.5);
    let low = |x: f64, z: f64| h(x, z) - 0.10;
    // lawns, with the square and the paths on top
    sheet(s, DVec2::new(-150.0, -120.0), DVec2::new(150.0, 130.0), [600, 500], mat::STREET, 1.0, &low);
    footway(s, DVec2::new(-half.x - 5.0, front - 6.0), DVec2::new(half.x + 5.0, front + 46.0), &h);
    footway(s, DVec2::new(-half.x - 5.0, -half.y - 9.0), DVec2::new(-half.x - 1.2, front - 6.2), &h);
    footway(s, DVec2::new(half.x + 1.2, -half.y - 9.0), DVec2::new(half.x + 5.0, front - 6.2), &h);
    let p = crate::mall::Plants::new(s);
    let r = crate::mall::Rng::new(1812);
    for (i, &(x, z, t, w)) in [
        (-45.0, 27.0, 17.0, 13.0), (-52.0, 12.0, 19.0, 14.0), (-44.0, -4.0, 16.0, 12.0), (-58.0, 34.0, 18.0, 14.0), (-50.0, -20.0, 18.0, 13.0),
        (45.0, 24.0, 18.0, 13.0), (53.0, 10.0, 19.0, 14.0), (45.0, -6.0, 17.0, 12.0), (59.0, 32.0, 17.0, 13.0), (50.0, -22.0, 18.0, 13.0),
        (-48.0, 50.0, 17.0, 13.0), (50.0, 52.0, 18.0, 14.0), (-66.0, 60.0, 18.0, 14.0), (68.0, 62.0, 18.0, 14.0),
    ]
    .iter()
    .enumerate()
    {
        p.tree(s, &r, v3(x, low(x, z), z), t, w, if i % 4 == 3 { 1.0 } else { 0.0 });
    }
    let mut put = |x: f64, z: f64, w: f64, d: f64, up: f64, seed: i64| neighbour(s, v3(x, -1.0, z), v3(w, up, d), seed);
    for (x, z, w, d, up, seed) in [
        (-86.0, -96.0, 46.0, 30.0, 58.0, 31), (-34.0, -112.0, 40.0, 30.0, 36.0, 32), (14.0, -118.0, 36.0, 30.0, 44.0, 33), (72.0, -98.0, 44.0, 34.0, 128.0, 34),
        (-118.0, -20.0, 30.0, 70.0, 74.0, 35), (124.0, -10.0, 30.0, 60.0, 52.0, 36), (-118.0, 60.0, 30.0, 60.0, 92.0, 37), (124.0, 62.0, 30.0, 60.0, 80.0, 38),
        (-150.0, -140.0, 50.0, 40.0, 150.0, 39), (140.0, -150.0, 60.0, 40.0, 110.0, 40),
    ] {
        put(x, z, w, d, up, seed);
    }
}

/// Fifth Avenue before the library, 40th and 42nd Street at its sides, Bryant Park behind.
pub fn fifth_avenue(s: &mut Scene, half: DVec2) {
    let h = |x: f64, z: f64| 0.03 * (fbm(x * 0.25, z * 0.25) - 0.45);
    roadway(s, DVec2::new(-220.0, -10.0), DVec2::new(220.0, 170.0), &h);
    roadway(s, DVec2::new(-220.0, -170.0), DVec2::new(220.0, -10.0), &h);
    let front = half.y + 26.0;
    footway(s, DVec2::new(-half.x - 9.0, half.y - 9.0), DVec2::new(half.x + 9.0, front), &h);
    for e in [-1.0, 1.0] {
        let (a, b) = (e * (half.x - 1.0), e * (half.x + 9.0));
        footway(s, DVec2::new(a.min(b), -half.y - 150.0), DVec2::new(a.max(b), half.y - 9.3), &h);
        let (a, b) = (e * (half.x + 24.0), e * 210.0);
        footway(s, DVec2::new(a.min(b), -160.0), DVec2::new(a.max(b), front), &h);
    }
    footway(s, DVec2::new(-210.0, front + 17.0), DVec2::new(210.0, 165.0), &h);
    let lawn = |x: f64, z: f64| h(x, z) + 0.25 * (fbm(x * 0.05, z * 0.05) - 0.3);
    sheet(s, DVec2::new(-half.x + 1.0, -half.y - 150.0), DVec2::new(half.x - 1.0, -half.y - 13.0), [300, 320], mat::STREET, 1.0, &lawn);
    footway(s, DVec2::new(-half.x + 1.0, -half.y - 13.0), DVec2::new(half.x - 1.0, -half.y + 2.0), &h);
    let p = crate::mall::Plants::new(s);
    let r = crate::mall::Rng::new(1911);
    for e in [-1.0, 1.0] {
        // two rows of locust trees on the terrace
        for i in 0..4 {
            for (j, z) in [half.y + 12.0, half.y + 20.0].into_iter().enumerate() {
                let x = e * (33.0 + 9.5 * f64::from(i) + 2.0 * j as f64);
                p.tree(s, &r, v3(x, 0.0, z), 9.5 + hash(i as i64, j as i64) * 1.5, 7.0, 1.0);
            }
        }
        for i in 0..7 {
            for (j, x) in [34.0, 44.0, 54.0].into_iter().enumerate() {
                if i > 1 {
                    p.tree(s, &r, v3(e * x, 0.0, -half.y - 16.0 - 18.0 * f64::from(i) - 5.0 * j as f64), 18.0, 12.0, 0.0);
                }
            }
        }
    }
    let mut put = |x0: f64, x1: f64, z0: f64, z1: f64, up: f64, seed: i64| neighbour(s, v3((x0 + x1) * 0.5, -0.5, (z0 + z1) * 0.5), v3(x1 - x0, up, z1 - z0), seed);
    for (i, up) in [96.0, 58.0, 140.0, 74.0, 118.0].into_iter().enumerate() {
        let z = 55.0 - 42.0 * i as f64;
        // low ones where the sun comes from
        put(-half.x - 66.0, -half.x - 29.0, z - 40.0, z, if i < 3 { 15.0 + 2.0 * i as f64 } else { up }, 51 + i as i64);
        put(half.x + 29.0, half.x + 66.0, z - 40.0, z, 210.0 - up, 61 + i as i64);
    }
    for (i, up) in [120.0, 88.0, 170.0, 66.0, 132.0, 100.0].into_iter().enumerate() {
        let x = -150.0 + 52.0 * i as f64;
        put(x, x + 48.0, -half.y - 210.0, -half.y - 172.0, up * 1.2, 81 + i as i64);
    }
}

/// 42nd Street, Vanderbilt and Park Avenue round Grand Central. `front` is the line of the base on
/// 42nd Street, `back` the north end.
pub fn forty_second_street(s: &mut Scene, half: f64, front: f64, back: f64) {
    let h = |x: f64, z: f64| 0.03 * (fbm(x * 0.25, z * 0.25) - 0.45);
    roadway(s, DVec2::new(-150.0, front - 30.0), DVec2::new(150.0, front + 130.0), &h);
    roadway(s, DVec2::new(-150.0, back - 60.0), DVec2::new(-half - 0.5, front - 30.0), &h);
    roadway(s, DVec2::new(half + 0.5, back - 60.0), DVec2::new(150.0, front - 30.0), &h);
    footway(s, DVec2::new(-half - 5.0, front - 0.5), DVec2::new(half + 5.0, front + 5.5), &h);
    for e in [-1.0, 1.0] {
        let (a, b) = (e * (half - 0.2), e * (half + 5.0));
        footway(s, DVec2::new(a.min(b), back), DVec2::new(a.max(b), front - 0.8), &h);
        let (a, b) = (e * (half + 19.0), e * 145.0);
        footway(s, DVec2::new(a.min(b), back - 40.0), DVec2::new(a.max(b), front + 5.5), &h);
        // both sides of Park Avenue south of the street, with the ramp between them
        let (a, b) = (e * 13.0, e * 145.0);
        footway(s, DVec2::new(a.min(b), front + 24.0), DVec2::new(a.max(b), front + 128.0), &h);
    }
    // the ramp that brings the avenue up to the steel arch
    let z0 = front + 32.0;
    let up = move |x: f64, z: f64| 6.95 * smooth(z0 + 88.0, z0 - 6.0, z) + 0.02 * (fbm(x * 0.4, z * 0.4) - 0.5);
    sheet(s, DVec2::new(-6.6, z0), DVec2::new(6.6, z0 + 90.0), [40, 180], mat::STREET, 0.0, &up);
    let stone = soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.012);
    let id = s.proto(&stone, mat::GRANITE);
    for e in [-1.0, 1.0] {
        for i in 0..58 {
            let z = z0 + 0.75 + 1.5 * f64::from(i);
            s.put(id, v3(e * 6.85, -0.4, z), 0.0, v3(0.5, up(0.0, z) + 1.35, 1.494), 4.0);
            s.put(id, v3(e * 6.85, up(0.0, z) + 0.95, z), 0.0, v3(0.72, 0.16, 1.496), 4.0);
        }
    }
    let mut put = |x0: f64, x1: f64, z0: f64, z1: f64, up: f64, seed: i64| neighbour(s, v3((x0 + x1) * 0.5, -0.5, (z0 + z1) * 0.5), v3(x1 - x0, up, z1 - z0), seed);
    for (i, up) in [18.0, 26.0, 74.0, 120.0, 96.0].into_iter().enumerate() {
        let z = front - 2.0 - 46.0 * i as f64;
        put(-half - 58.0, -half - 22.0, z - 43.0, z, up, 151 + i as i64);
        put(half + 24.0, half + 64.0, z - 43.0, z, 230.0 - up, 161 + i as i64);
    }
    for (i, up) in [140.0, 178.0, 125.0, 160.0].into_iter().enumerate() {
        let x = -92.0 + 46.0 * i as f64;
        put(x, x + 43.0, back - 90.0, back - 24.0, up, 171 + i as i64);
    }
    // low corners to the south-west let the afternoon sun in
    put(20.0, 64.0, front + 29.0, front + 74.0, 92.0, 181);
    put(20.0, 64.0, front + 78.0, front + 122.0, 60.0, 182);
}
