// SPDX-License-Identifier: MPL-2.0
//! What stands around the houses: sloping ground with dug-out plots, the road and pavement,
//! grass, trees and people.

use std::collections::HashMap;

use bevy_math::{DVec2, DVec3, Vec3};
use foreplay_flora::hornbeam::grow_hornbeam;
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_people::{Motion, MotionLibrary, Mover, Person, Style};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::people_bridge::{people_face, people_hair};
use foreplay_polyamour::building_openings::WallFrame;
use foreplay_polyamour::building_pieces::*;
use foreplay_polyamour::building_trim::soft_box;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex, Sway};

use crate::house::{Scene, mat};
use crate::render::Res;
use crate::timeline::{Move, Piece};

pub const EARTH: u32 = 20;
pub const GRASS: u32 = 21;
pub const BARK: u32 = 22;
pub const LEAF: u32 = 23;
pub const PERSON: u32 = 24;
pub const HAIR: u32 = 25;

/// 0..1, always the same for a seed.
pub fn own(i: u32) -> f32 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}
fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn noise(x: f32, z: f32) -> f32 {
    let (i, j) = (x.floor(), z.floor());
    let (f, g) = (step(0.0, 1.0, x - i), step(0.0, 1.0, z - j));
    let c = |a: f32, b: f32| own((((i + a) as i32) as u32).wrapping_mul(73_856_093) ^ (((j + b) as i32) as u32).wrapping_mul(19_349_663));
    let m = |a: f32, b: f32, t: f32| a + (b - a) * t;
    m(m(c(0.0, 0.0), c(1.0, 0.0), f), m(c(0.0, 1.0), c(1.0, 1.0), f), g) * 2.0 - 1.0
}

/// Height of the street at `x`: it runs downhill to the right, and rolls further out.
pub fn lie(x: f32) -> f32 {
    let out = step(10.0, 22.0, (x - 3.65).abs());
    -0.026 * (x - 3.65) + out * 0.35 * (x * 0.21 + 0.8).sin()
}

/// Plots dug out for the houses: from x, to x, and how much they are lifted.
pub type Plots = [(f32, f32)];

pub fn earth_height(x: f32, z: f32, plots: &Plots) -> f32 {
    let y = lie(x);
    for &(a, b) in plots {
        if x > a - 0.16 && x < b + 0.16 && z > -8.3 && z < 1.63 {
            return lie((a + b) * 0.5) - 2.46 + 0.05 * noise(x * 1.3, z * 1.3);
        }
    }
    let rough = 0.05 * noise(x * 0.8, z * 0.8) + 0.02 * noise(x * 2.7, z * 2.7);
    let back = {
        let d = (-9.0 - z).max(0.0);
        d * 0.055 + step(0.0, 45.0, d) * (3.0 + 2.6 * noise(x * 0.045 + 5.0, z * 0.05)) + step(2.0, 12.0, d) * 0.5 * noise(x * 0.16, z * 0.16)
    };
    let verge = step(10.7, 16.0, z) * (0.45 + 0.22 * noise(x * 0.3 + 9.0, z * 0.3)) - step(16.0, 30.0, z) * 0.5;
    let road = step(4.25, 4.45, z) * (1.0 - step(10.6, 10.8, z));
    let walk = step(1.6, 1.7, z) * (1.0 - step(4.3, 4.4, z));
    y - 0.02 + rough * (1.0 - road) * (1.0 - 0.8 * walk) + back + verge - 0.18 * road - 0.095 * walk
}

fn shape(vertices: Vec<ScatterVertex>, indices: Vec<u32>, material: u32, two_sided: bool) -> ScatterPrototype {
    ScatterPrototype { lods: vec![ScatterLod { vertices, indices, min_px: 0.0 }], material, two_sided }
}
fn at(proto: u32, p: Vec3, yaw: f32, scale: Vec3, seed: u32, a: f32) -> ScatterInstance {
    let (s, c) = yaw.sin_cos();
    ScatterInstance {
        m: [[c * scale.x, 0.0, s * scale.z, p.x], [0.0, scale.y, 0.0, p.y], [-s * scale.x, 0.0, c * scale.z, p.z]],
        proto,
        seed: (own(seed) * 4e9) as u32,
        a,
        sat: 0.0,
    }
}
fn vert(p: Vec3, n: Vec3, uv: [f32; 2], aux: f32) -> ScatterVertex {
    ScatterVertex { pos: p.to_array(), normal: n.to_array(), uv, aux }
}

/// Ground, road, grass and trees: always there. Returns how each new shape moves in the wind.
pub fn land(s: &mut Scene, plots: &Plots, out: &mut Vec<Piece>, sway: &mut HashMap<u32, Sway>) -> Res<()> {
    // lines of the ground mesh, close together at the edges of the dug plots
    let mut xs: Vec<f32> = (0..=200).map(|i| -36.0 + 0.4 * i as f32).collect();
    xs.extend((1..=16).flat_map(|i| [-36.0 - 3.0 * i as f32, 44.0 + 3.0 * i as f32]));
    for &(a, b) in plots {
        xs.extend([a - 0.17, a - 0.10, b + 0.10, b + 0.17]);
    }
    let mut zs: Vec<f32> = (0..=105).map(|i| -12.0 + 0.4 * i as f32).collect();
    zs.extend((1..=40).map(|i| -12.0 - 2.0 * i as f32));
    zs.extend([-8.31, -8.24, 1.57, 1.64, 1.7, 4.26, 4.44, 10.62, 10.8]);
    for v in [&mut xs, &mut zs] {
        v.sort_by(f32::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 0.03);
    }
    let h = |x: f32, z: f32| earth_height(x, z, plots);
    let mut vs = Vec::new();
    for &z in &zs {
        for &x in &xs {
            let e = 0.12;
            let n = Vec3::new(h(x - e, z) - h(x + e, z), 2.0 * e, h(x, z - e) - h(x, z + e)).normalize();
            // 1 = grown over, 0 = bare earth
            let near = plots.iter().map(|&(a, b)| (a - x).max(x - b).max(-9.0 - z).max(z - 1.6)).fold(9.0f32, f32::min);
            let street = step(1.2, 1.7, z) * (1.0 - step(10.7, 11.6, z));
            let green = step(0.5, 2.6, near + 0.7 * noise(x * 0.9, z * 0.9)) * (1.0 - street * (1.0 - step(10.0, 14.0, (x - 3.65).abs()) * 0.6));
            vs.push(vert(Vec3::new(x, h(x, z), z), n, [x, z], green));
        }
    }
    let w = xs.len() as u32;
    let ix = (0..zs.len() as u32 - 1).flat_map(|j| (0..w - 1).map(move |i| j * w + i)).flat_map(|k| [k, k + w, k + 1, k + 1, k + w, k + w + 1]).collect();
    s.protos.push(shape(vs, ix, EARTH, false));
    let id = s.protos.len() as u32 - 1;
    out.push(Piece::still(at(id, Vec3::ZERO, 0.0, Vec3::ONE, 1, 0.0)));

    // the road: setts between two kerbs
    let setts: Vec<u32> = (0..8u32)
        .map(|i| {
            let j = |k: u32| f64::from(own(i * 7 + k) - 0.5) * 0.012;
            s.proto(&soft_box(DVec3::new(-0.095 + j(1), -0.1, -0.048 + j(2) * 0.6), DVec3::new(0.095 + j(3), 0.0, 0.048 + j(4) * 0.6), 0.013), mat::SETT)
        })
        .collect();
    let mut k = 5000u32;
    let mut r = || {
        k += 1;
        own(k)
    };
    let mut z = 4.55f32;
    let mut row = 0u32;
    while z < 10.5 {
        let mut x = -27.0 - if row % 2 == 0 { 0.1 } else { 0.0 };
        while x < 42.0 {
            let y = lie(x) - 0.14 + 0.05 * (1.0 - ((z - 7.5) / 3.1).powi(2)) + (r() - 0.5) * 0.010;
            let mut i = at(setts[(r() * 7.99) as usize], Vec3::new(x, y, z), (r() - 0.5) * 0.05, Vec3::new(0.96 + 0.06 * r(), 1.0, 0.97 + 0.05 * r()), (x * 1000.0) as i32 as u32 ^ (row << 20), 0.0);
            i.a = r();
            out.push(Piece::still(i));
            x += 0.205;
        }
        z += 0.108;
        row += 1;
    }
    let kerb = s.proto(&soft_box(DVec3::new(-0.5, -0.3, -0.075), DVec3::new(0.5, 0.0, 0.075), 0.018), mat::STONE);
    let mut x = -28.0;
    while x < 43.0 {
        let l = 0.8 + 0.25 * r();
        out.push(Piece::still(at(kerb, Vec3::new(x + l * 0.5, lie(x + l * 0.5) + 0.01 * r(), 10.62), 0.0, Vec3::new(l - 0.008, 1.0, 1.0), (x * 100.0) as i32 as u32, 6.0)));
        x += l;
    }

    // grass and meadow flowers
    let mut tufts = Vec::new();
    for v in 0..5u32 {
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        let flower = v >= 3;
        for b in 0..if flower { 8 } else { 11 } {
            let q = |n: u32| own(v * 991 + b * 37 + n);
            let (a, d) = (q(1) * 6.283, 0.09 * q(2).sqrt());
            let foot = Vec3::new(a.cos() * d, -0.02, a.sin() * d);
            let turn = q(3) * 6.283;
            let (side, lean) = (Vec3::new(turn.cos(), 0.0, turn.sin()), Vec3::new(-turn.sin(), 0.0, turn.cos()));
            let bloom = flower && b < 4;
            let tall = if bloom { 0.26 + 0.12 * q(4) } else { 0.10 + 0.15 * q(4) };
            let bow = 0.10 * q(5);
            let wide = if bloom { 0.0025 } else { 0.0075 };
            let n = vs.len() as u32;
            let nrm = (lean * 0.5 + Vec3::Y).normalize();
            for (j, t) in [0.0f32, 0.55, 1.0].into_iter().enumerate() {
                let c = foot + Vec3::Y * tall * t + lean * bow * t * t;
                let w = wide * (1.0 - t * if bloom { 0.0 } else { 0.95 });
                for e in [-1.0, 1.0] {
                    vs.push(vert(c + side * e * w, nrm, [0.0, 0.0], t));
                }
                if j > 0 {
                    let m = n + 2 * j as u32;
                    ix.extend([m - 2, m - 1, m, m, m - 1, m + 1]);
                }
            }
            if bloom {
                let c = foot + Vec3::Y * tall + lean * bow;
                let n = vs.len() as u32;
                vs.push(vert(c + Vec3::Y * 0.004, Vec3::Y, [1.0, 0.0], 1.0));
                for j in 0..8 {
                    let a = j as f32 * 0.785;
                    let r = if j % 2 == 0 { 0.021 } else { 0.012 };
                    vs.push(vert(c + (side * a.cos() + lean * a.sin()) * r + Vec3::Y * 0.007, Vec3::Y, [1.0, 1.0], 1.0));
                }
                ix.extend((0..8).flat_map(|j| [n, n + 1 + (j + 1) % 8, n + 1 + j]));
            }
        }
        s.protos.push(shape(vs, ix, GRASS, true));
        let id = s.protos.len() as u32 - 1;
        sway.insert(id, Sway { bend: 2.2, shake: 0.0 });
        tufts.push(id);
    }
    let mut n = 0u32;
    let mut tuft = |x: f32, z: f32, big: f32, out: &mut Vec<Piece>| {
        n += 1;
        let q = own(n * 17 + 3);
        let v = if q > 0.86 && noise(x * 0.35 + 40.0, z * 0.35) > -0.1 { 3 + (n % 2) as usize } else { (n % 3) as usize };
        let k = big * (0.8 + 0.7 * own(n * 5));
        out.push(Piece::still(at(tufts[v], Vec3::new(x, h(x, z), z), own(n * 11) * 6.28, Vec3::splat(k), n * 13, own(n * 23))));
    };
    for i in 0..5200u32 {
        let (x, z) = (-15.0 + 37.0 * own(i * 3 + 100_000), 10.9 + 9.5 * own(i * 3 + 100_001).powf(1.2));
        tuft(x, z, 1.1, out);
    }
    for i in 0..4200u32 {
        let (x, z) = (-24.0 + 56.0 * own(i * 3 + 200_000), -9.2 - 16.0 * own(i * 3 + 200_001).powf(1.4));
        tuft(x, z, 1.9, out);
    }
    for i in 0..1500u32 {
        let (x, z) = (-22.0 + 52.0 * own(i * 3 + 300_000), -8.0 + 9.0 * own(i * 3 + 300_001));
        if plots.iter().all(|&(a, b)| x < a - 1.4 || x > b + 1.4) {
            tuft(x, z, 1.5, out);
        }
    }

    // trees
    let mut kinds = Vec::new();
    for seed in [1337u64, 77] {
        let tree = grow_hornbeam(&FloraRecipe { height_m: 11.5, crown_radius_m: 4.4, wind: [0.2, 0.0, 0.1], ..FloraRecipe::hornbeam(seed) })?;
        let wood = tree.mesh(foreplay_flora::hornbeam::HornbeamLod::Far);
        let mut map = HashMap::new();
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        for t in wood.indices.chunks_exact(3) {
            if t.iter().any(|&i| wood.vertices[i as usize].surface == foreplay_flora::hornbeam::HornbeamSurface::Lamina) {
                continue;
            }
            for &i in t {
                ix.push(*map.entry(i).or_insert_with(|| {
                    let v = &wood.vertices[i as usize];
                    vs.push(ScatterVertex { pos: v.position, normal: v.normal, uv: v.uv, aux: 0.0 });
                    vs.len() as u32 - 1
                }));
            }
        }
        println!("tree {seed}: {} leaves, {} wood triangles", tree.leaves.len(), ix.len() / 3);
        let near: Vec<(Vec3, Vec3, f32)> = vs.iter().map(|v| (v.pos.into(), v.normal.into(), 0.0)).collect();
        let tris: Vec<[u32; 3]> = ix.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let far = thin(&near, &tris, |_| 0.07);
        s.protos.push(ScatterPrototype {
            lods: vec![ScatterLod { vertices: vs, indices: ix, min_px: 230.0 }, ScatterLod { vertices: far.0, indices: far.1, min_px: 0.0 }],
            material: BARK,
            two_sided: false,
        });
        let bark = s.protos.len() as u32 - 1;
        let leaves = |every: usize, grow: f32| {
            let (mut vs, mut ix) = (Vec::new(), Vec::new());
            for (i, l) in tree.leaves.iter().enumerate().filter(|(i, _)| own(*i as u32 * 7 + 1) * every as f32 <= 1.0) {
                let across = l.axis.cross(l.normal).normalize_or(Vec3::X);
                let (len, w) = (l.length_m * grow, l.width_m * grow * 0.5);
                let n = vs.len() as u32;
                // light rolls over the crown as over a ball, a little of the leaf's own tilt on top
                let round = (l.base - Vec3::Y * 5.5).normalize_or(Vec3::Y);
                let up = if l.normal.dot(round) < 0.0 { -l.normal } else { l.normal };
                let nrm = (up * 0.7 + round * 0.6 + Vec3::Y * 0.15).normalize();
                let tone = own(i as u32 + 9);
                vs.push(vert(l.base, nrm, [0.5, 0.0], tone));
                vs.push(vert(l.base + l.axis * len * 0.42 + across * w + up * len * 0.05, nrm, [1.0, 0.4], tone));
                vs.push(vert(l.base + l.axis * len, nrm, [0.5, 1.0], tone));
                vs.push(vert(l.base + l.axis * len * 0.42 - across * w + up * len * 0.05, nrm, [0.0, 0.4], tone));
                ix.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
            }
            (vs, ix)
        };
        // fewer and larger leaves further away
        let sets = [(2usize, 2.0f32, 430.0f32), (4, 2.7, 150.0), (10, 4.0, 0.0)].map(|(every, grow, min_px)| {
            let (vertices, indices) = leaves(every, grow);
            ScatterLod { vertices, indices, min_px }
        });
        s.protos.push(ScatterPrototype {
            lods: sets.to_vec(),
            material: LEAF,
            two_sided: true,
        });
        let leaf = s.protos.len() as u32 - 1;
        sway.insert(leaf, Sway { bend: 0.0, shake: 0.035 });
        kinds.push([bark, leaf]);
    }
    for (i, (x, z, k)) in [(-11.2, 2.9, 1.0), (18.9, 2.7, 1.05), (-15.5, -15.0, 1.25), (-3.8, -19.0, 1.15), (5.2, -24.0, 1.35), (12.0, -17.5, 1.1), (24.0, -14.0, 1.3), (-22.0, -30.0, 1.4), (15.0, -36.0, 1.5), (-9.0, -38.0, 1.5)].into_iter().enumerate() {
        for id in kinds[i % 2] {
            out.push(Piece::still(at(id, Vec3::new(x, h(x, z) - 0.05, z), i as f32 * 1.9, Vec3::splat(k), i as u32 + 50, 0.0)));
        }
    }
    Ok(())
}

/// What is laid last: pavement, kerb and the gates between the houses, on clock 3.
pub fn paving(s: &mut Scene, gaps: &[(f64, f64)], out: &mut Vec<Piece>) -> Res<()> {
    let first = s.instances.len();
    let slabs: Vec<u32> = (0..6u32).map(|i| s.proto(&soft_box(DVec3::new(-0.5, -0.08, -0.5), DVec3::new(0.5, 0.0, 0.5), 0.006 + 0.004 * f64::from(own(i + 900))), mat::PAVING)).collect();
    let mut k = 1000u32;
    let mut r = || {
        k += 1;
        own(k)
    };
    let late = |x: f32| 0.05 * (x + 14.0).max(0.0);
    let lay = |i: ScatterInstance, start: f32, out: &mut Vec<Piece>| {
        let from = Vec3::new(-0.3, 0.55, 0.7);
        out.push(Piece { how: Move::Slide { from, swing: 0.5 }, start, takes: 0.45, clock: 3, ..Piece::still(i) });
    };
    for row in 0..5 {
        let (z0, d) = (1.6 + 0.545 * row as f32, 0.545);
        let mut x = -14.0 - r();
        while x < 21.0 {
            let l = 0.5 + 0.55 * r();
            let mid = x + l * 0.5;
            let mut i = at(slabs[(r() * 5.99) as usize], Vec3::new(mid, lie(mid) + (r() - 0.5) * 0.007, z0 + d * 0.5), 0.0, Vec3::new(l - 0.009, 1.0, d - 0.009), (r() * 1e6) as u32, r());
            i.m[1][0] = -0.026 * (l - 0.009);
            lay(i, late(x) + 0.12 * row as f32 + 0.1 * r(), out);
            x += l;
        }
    }
    let kerb = s.proto(&soft_box(DVec3::new(-0.5, -0.3, -0.075), DVec3::new(0.5, 0.0, 0.075), 0.018), mat::STONE);
    let mut x = -20.0;
    while x < 28.0 {
        let l = 0.8 + 0.25 * r();
        lay(at(kerb, Vec3::new(x + l * 0.5, lie(x + l * 0.5) + 0.004 * r(), 4.41), 0.0, Vec3::new(l - 0.008, 1.0, 1.0), (x * 100.0) as i32 as u32, 6.0), late(x) - 0.25, out);
        x += l;
    }
    s.instances.truncate(first);
    for &(a, b) in gaps {
        let w = b - a;
        let f = WallFrame { origin: DVec2::new(a, 1.6), along: DVec2::X, inward: DVec2::Y };
        let v = DVec2::new;
        let hole = vec![v(w * 0.5 - 0.42, 0.0), v(w * 0.5 + 0.42, 0.0), v(w * 0.5 + 0.42, 2.1), v(w * 0.5 - 0.42, 2.1)];
        let spec = WallCoverSpec { heads: HeadCourse::Soldier, ..WallCoverSpec::brick(BrickBond::English) };
        s.pieces(lay_wall(&f, &[v(0.0, 0.0), v(w, 0.0), v(w, 2.7), v(0.0, 2.7)], &[hole], &spec, 77)?, mat::BRICK, 0.0, 1.0);
        s.block(DVec3::new(a, 2.7, -1.85), DVec3::new(b, 2.78, -1.55), 0.015, mat::STONE, 5.0);
        for i in 0..7 {
            let x = a + w * 0.5 - 0.42 + 0.12 * f64::from(i);
            s.block(DVec3::new(x + 0.002, 0.03, -1.74), DVec3::new(x + 0.118, 2.08, -1.71), 0.004, mat::TIMBER, 0.0);
        }
        s.block(DVec3::new(a, -0.2, -9.0), DVec3::new(b, -0.004, 1.6), 0.004, mat::PAVING, 0.4);
        let dy = lie((a + b) as f32 * 0.5);
        for i in s.instances.drain(first..) {
            let mut p = Piece::still(i);
            p.home.m[1][3] += dy;
            let l = &s.protos[i.proto as usize];
            p.clock = 3;
            p.start = 0.25 + 0.3 * p.mid.y.max(0.0);
            p.takes = 0.5;
            p.how = match l.material {
                mat::MORTAR => Move::Grow { base: Vec3::new(0.0, dy, 0.0), axes: Vec3::Y },
                mat::PAVING => Move::Grow { base: Vec3::new(0.0, dy, -9.0), axes: Vec3::Z },
                _ => Move::Slide { from: Vec3::new(0.0, 1.2, 0.8), swing: 0.4 },
            };
            if l.material == mat::MORTAR {
                (p.start, p.takes) = (0.5, 0.9);
            }
            out.push(p);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- people

/// Someone in the street: one shape per step of their loop.
pub struct Walker {
    /// First of `poses` pairs of shapes (body, hair).
    first: u32,
    poses: usize,
    /// How far one loop carries them. Standing people: 0.
    stride: f32,
    /// Film frames per loop.
    frames: f32,
    pub place: Vec3,
    pub yaw: f32,
    /// Film time at which a walker is at `place`.
    pub when: f32,
    index: usize,
}

fn thin(vs: &[(Vec3, Vec3, f32)], tris: &[[u32; 3]], cell: impl Fn(Vec3) -> f32) -> (Vec<ScatterVertex>, Vec<u32>) {
    let mut map: HashMap<(i32, i32, i32, i32), u32> = HashMap::new();
    let mut sum: Vec<(Vec3, Vec3, f32, f32)> = Vec::new();
    let to: Vec<u32> = vs
        .iter()
        .map(|&(p, n, a)| {
            let c = cell(p);
            // opposite faces of thin parts stay apart
            let side = i32::from(n.x > 0.0) + 2 * i32::from(n.z > 0.0) + 4 * (a as i32);
            let q = (p / c).floor();
            let key = (q.x as i32 * 4 + (c * 1000.0) as i32 * 100_000, q.y as i32, q.z as i32, side);
            let id = *map.entry(key).or_insert_with(|| {
                sum.push((Vec3::ZERO, Vec3::ZERO, 0.0, a));
                sum.len() as u32 - 1
            });
            let s = &mut sum[id as usize];
            s.0 += p;
            s.1 += n;
            s.2 += 1.0;
            id
        })
        .collect();
    let out = sum.iter().map(|s| vert(s.0 / s.2, s.1.normalize_or(Vec3::Y), [0.0; 2], s.3)).collect();
    let ix = tris.iter().map(|t| t.map(|i| to[i as usize])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).flatten().collect();
    (out, ix)
}

/// Cloth hangs off the body and folds.
fn dressed(p: Vec3, n: Vec3, kind: f32, seed: f32) -> Vec3 {
    let fold = (p.y * 46.0 + p.x * 30.0 + 2.0 * (p.z * 25.0 + seed).sin()).sin() * 0.5 + 0.5;
    match kind as i32 {
        2 => p + n * (0.013 + 0.006 * fold),
        3 => p + n * (0.013 + 0.007 * fold),
        4 => p + n * 0.006,
        1 => p + n * 0.004,
        _ => p,
    }
}

pub struct Cast {
    pub people: Vec<Walker>,
    /// WGSL table of their colours: skin, hair, top, bottom, shoes for each.
    pub colours: String,
}

/// `watch`: they all stand behind the barriers at the ends of the street and look at the house.
pub fn people(s: &mut Scene, full: bool, watch: bool) -> Res<Cast> {
    // name, top, trousers, hair colour, walks?, place, facing, when
    let street: [(&str, u32, u32, u32, bool, [f32; 2], f32, f32); 8] = [
        ("Nova", 0xff2d95, 0x20208c, 0x07070a, true, [2.8, 5.5], 1.0, 14.0),
        ("Kwame", 0xffd21a, 0x15233f, 0x060608, true, [-3.1, 6.75], -1.0, 14.0),
        ("Yuki", 0x14c8e8, 0xe8e8f0, 0x08080c, true, [1.7, 7.9], 1.0, 14.0),
        ("Finn", 0xff5a1f, 0x1c2f66, 0xd8a640, true, [1.0, 7.3], -1.0, 14.0),
        ("Amara", 0x7be03a, 0x3a1a8c, 0x050506, true, [7.4, 6.1], 1.0, 14.0),
        ("Luca", 0x2f6bff, 0x14141c, 0x0a0a10, false, [-2.6, 9.7], 0.35, 0.0),
        ("Sky", 0xf6f6ff, 0xc81e78, 0xe06018, false, [-3.4, 9.9], 0.42, 0.0),
        ("Ren", 0xe8303a, 0x1a2a55, 0x070709, false, [10.4, 8.9], -0.35, 0.0),
    ];
    let behind = [[17.0, 5.0], [16.9, 7.1], [18.0, 6.1], [17.3, 8.6], [18.4, 4.0], [17.9, 9.6], [18.9, 7.6], [17.1, 3.1]];
    let street = std::array::from_fn::<_, 8, _>(|i| {
        let mut p = street[i];
        if watch {
            p.4 = false;
            p.5 = behind[i];
            p.6 = (4.0 - p.5[0]).atan2(-2.0 - p.5[1]) - std::f32::consts::PI + 0.3 * (own(i as u32 + 77) - 0.5);
        }
        p
    });
    let lin = |c: u32| [16, 8, 0].map(|k| (((c >> k) & 255) as f32 / 255.0).powf(2.2));
    let mut colours = String::from("const PEOPLE = array<vec3f, 40>(");
    let mut out = Vec::new();
    for (index, (name, top, bottom, hair, walks, place, yaw, when)) in street.into_iter().enumerate() {
        let mut p: Person = cast_person(cast_member(name).ok_or("no such person")?)?;
        p.outfit.top = lin(top);
        p.outfit.bottom = lin(bottom);
        p.outfit.hair_color = lin(hair);
        p.outfit.legs = foreplay_people::Legs::Long;
        p.outfit.sleeves = if index % 2 == 0 { foreplay_people::Sleeves::Long } else { foreplay_people::Sleeves::Short };
        let fit = p.outfit;
        p.set_outfit(fit);
        for c in [p.skin_albedo(), fit.hair_color, fit.top, fit.bottom, [0.75, 0.75, 0.8]] {
            colours += &format!("vec3f({:.4}, {:.4}, {:.4}),", c[0], c[1], c[2]);
        }
        // walkers: one loop of steady steps, with the feet held to the ground by the motion library
        let (mut steps, mut stride, mut frames) = (Vec::new(), 0.0, 96.0);
        if walks {
            let beat = 25 + index % 3;
            let pace = 1.32 + 0.05 * index as f32;
            let library = MotionLibrary::own(&Style { walk_speed: pace, stride_s: beat as f32 / 24.0, ..if index % 2 == 0 { Style::confident() } else { Style::default() } });
            let v = pace * p.height_m / 1.75;
            let mut m = Mover::new(&library, &p, [0.0; 3], 0.0).ok_or("no legs to walk on")?;
            for k in 1..=96 {
                m.follow([0.0, 0.0, v * k as f32 / 24.0], 0.0, [0.0, 0.0, v], 1.0 / 24.0);
            }
            for k in 97..=97 + 170 {
                m.follow([0.0, 0.0, v * k as f32 / 24.0], 0.0, [0.0, 0.0, v], 1.0 / 24.0);
                let mut skin = p.pose(&m.pose(0.0))?;
                skin.iter_mut().for_each(|q| q[2] -= v * k as f32 / 24.0);
                steps.push(skin);
            }
            let miss = |a: usize, n: usize| steps[a].iter().zip(&steps[a + n]).step_by(23).map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b))).sum::<f32>() * 23.0 / steps[0].len() as f32;
            let (from, best) = (0..130usize).flat_map(|a| (20..=34usize).map(move |n| (a, n))).min_by(|a, b| miss(a.0, a.1).total_cmp(&miss(b.0, b.1))).unwrap_or((0, beat));
            println!("{name}: loop of {best} pictures, {:.1} mm off where it closes", miss(from, best) * 1e3);
            // what is left over is spread over the loop
            let (head, tail) = (steps[from].clone(), steps[from + best].clone());
            steps.drain(..from);
            steps.truncate(best);
            for (k, skin) in steps.iter_mut().enumerate() {
                let f = k as f32 / best as f32;
                for ((q, a), b) in skin.iter_mut().zip(&head).zip(&tail) {
                    (0..3).for_each(|c| q[c] += (a[c] - b[c]) * f);
                }
            }
            (stride, frames) = (v * best as f32 / 24.0, best as f32);
        }
        let poses = if !full { 5 } else if walks { steps.len() } else { 12 };
        let first = s.protos.len() as u32;
        for k in 0..poses {
            let skin = if walks {
                steps[k * steps.len() / poses].clone()
            } else {
                let mut pose = Motion::Idle.pose(&p.anatomy, Motion::Idle.period() * k as f32 / poses as f32);
                pose.rotate("cervical_5", [1.0, 0.0, 0.0], -11.0);
                let mut skin = p.pose(&pose)?;
                let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
                skin.iter_mut().for_each(|v| v[1] -= low);
                skin
            };
            let mesh = p.mesh(&skin);
            // one number per triangle for what covers it: colours of the mesh name it
            let code = |c: [f32; 3]| -> f32 {
                let near = |q: [f32; 3]| (0..3).map(|k| (c[k] - q[k]).abs()).sum::<f32>();
                [(0.0, p.skin_albedo()), (1.0, fit.hair_color), (2.0, fit.top), (3.0, fit.bottom), (4.0, fit.shoes)].into_iter().min_by(|a, b| near(a.1).total_cmp(&near(b.1))).map_or(0.0, |x| x.0)
            };
            let of: Vec<f32> = mesh.colors.iter().map(|&c| code(c)).collect();
            let mut map: HashMap<(u32, u32), u32> = HashMap::new();
            let mut vs: Vec<(Vec3, Vec3, f32)> = Vec::new();
            let tris: Vec<[u32; 3]> = mesh
                .indices
                .chunks_exact(3)
                .map(|t| {
                    let cover = [0, 1, 2].map(|k| of[t[k] as usize]).into_iter().fold(0.0f32, f32::max);
                    [t[0], t[1], t[2]].map(|i| {
                        *map.entry((i, cover as u32)).or_insert_with(|| {
                            let (q, n) = (Vec3::from(mesh.positions[i as usize]), Vec3::from(mesh.normals[i as usize]));
                            vs.push((dressed(q, n, cover, index as f32), n, cover));
                            vs.len() as u32 - 1
                        })
                    })
                })
                .collect();
            let mut fine = thin(&vs, &tris, |p| if p.y > 1.38 { 0.0085 } else { 0.0145 });
            let coarse = thin(&vs, &tris, |_| 0.045);
            if let Ok(face) = people_face(&p, &skin, [0.0, 2.0, 5.0]) {
                for e in &face.eyes {
                    let n = fine.0.len() as u32;
                    fine.0.extend(e.positions.iter().map(|&q| {
                        let d = (q - e.centre).normalize_or(Vec3::Z);
                        vert(q, d, [0.0; 2], if d.z > 0.86 { 6.0 } else { 5.0 })
                    }));
                    fine.1.extend(e.indices.iter().map(|&i| i as u32 + n));
                }
            }
            s.protos.push(ScatterPrototype {
                lods: vec![ScatterLod { vertices: fine.0, indices: fine.1, min_px: 60.0 }, ScatterLod { vertices: coarse.0, indices: coarse.1, min_px: 0.0 }],
                material: PERSON,
                two_sided: true,
            });
            // hair as narrow ribbons
            let ribbons = |count: usize, wide: f32| {
                let (mut vs, mut ix) = (Vec::new(), Vec::new());
                for (j, g) in people_hair(&p, &skin, count).iter().enumerate() {
                    let pts = &g.strand.points;
                    if pts.len() < 2 {
                        continue;
                    }
                    let root = pts[0];
                    let head = Vec3::new(0.0, root.y - 0.05, root.z * 0.5);
                    let n = vs.len() as u32;
                    let m = 4.min(pts.len());
                    for k in 0..m {
                        let q = pts[k * (pts.len() - 1) / (m - 1)];
                        let k2 = (k + 1).min(m - 1) * (pts.len() - 1) / (m - 1);
                        let k0 = k.saturating_sub(1) * (pts.len() - 1) / (m - 1);
                        let along = (pts[k2] - pts[k0]).normalize_or(-Vec3::Y);
                        let outward = (q - head).normalize_or(Vec3::Y);
                        let side = along.cross(outward).normalize_or(Vec3::X) * wide * if k + 1 == m { 0.3 } else { 1.0 };
                        for e in [-1.0f32, 1.0] {
                            vs.push(vert(q + side * e, (outward + side.normalize_or(Vec3::X) * e * 0.5).normalize(), [k as f32 / m as f32, 0.0], own(j as u32)));
                        }
                        if k > 0 {
                            let b = n + 2 * k as u32;
                            ix.extend([b - 2, b - 1, b, b, b - 1, b + 1]);
                        }
                    }
                }
                (vs, ix)
            };
            let (mut a, mut b) = (ribbons(1300, 0.0034), ribbons(200, 0.010));
            for l in [&mut a, &mut b] {
                if l.1.is_empty() {
                    l.0 = vec![ScatterVertex::default(); 3];
                    l.1 = vec![0, 1, 2];
                }
            }
            s.protos.push(ScatterPrototype {
                lods: vec![ScatterLod { vertices: a.0, indices: a.1, min_px: 16.0 }, ScatterLod { vertices: b.0, indices: b.1, min_px: 0.0 }],
                material: HAIR,
                two_sided: true,
            });
        }
        let yaw = if walks { yaw * std::f32::consts::FRAC_PI_2 } else { std::f32::consts::PI + yaw };
        out.push(Walker { first, poses, stride, frames, place: Vec3::new(place[0], 0.0, place[1]), yaw, when, index });
    }
    colours.pop();
    colours += ");\n";
    Ok(Cast { people: out, colours })
}

impl Walker {
    /// Every shape this person uses.
    pub fn shapes(&self) -> std::ops::Range<u32> {
        self.first..self.first + 2 * self.poses as u32
    }

    /// The two pieces of this person at film time `t`.
    pub fn at(&self, t: f32, plots: &Plots) -> [ScatterInstance; 2] {
        // the first one steps out a little at the end, to be out of sight when the film starts again
        let hurry = if self.index == 0 { (t - 20.0).clamp(0.0, 4.0) * 7.0 } else { 0.0 };
        let steps = ((t - self.when) * 24.0 + hurry).round();
        let f = steps + self.index as f32 * 7.0;
        let loops = (f / self.frames).floor();
        let u = (f / self.frames - loops) * self.poses as f32;
        let k = (u + 1e-3) as usize % self.poses;
        let d = self.stride * steps / self.frames;
        let mut p = self.place + Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos()) * d;
        p.y = if (4.5..10.5).contains(&p.z) { lie(p.x) - 0.14 + 0.05 * (1.0 - ((p.z - 7.5) / 3.1).powi(2)) + 0.004 } else { earth_height(p.x, p.z, plots) };
        [0, 1].map(|j| at(self.first + 2 * k as u32 + j, p, self.yaw, Vec3::ONE, 700 + self.index as u32, self.index as f32))
    }
}
