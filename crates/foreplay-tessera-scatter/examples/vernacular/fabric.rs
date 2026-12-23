// SPDX-License-Identifier: MPL-2.0
//! What stands up from the cloth: the pile of knotted rugs and the loose hairs on everything woven
//! or felted, as Tessera patches laid over the pieces that are there already.
//!
//! A patch is a square of cloth. It carries its own number on the piece, so the shader asks the
//! same cloth for the colour under every tuft and hair, and the picture stays one with the flat
//! cloth that takes over farther away.
use crate::ground::mat;
use crate::house::Scene;
use bevy_math::{Vec2, Vec3};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use matsynth::strand::{Fuzz, Hairs, Strand, fuzz, ribbons, thin, tuft};

/// Side of a patch of pile and of a patch of loose hairs, metres. The shader knows them too.
pub const PILE: f32 = 0.02;
pub const FUZZ: f32 = 0.03;
/// Different patches of each kind.
const KINDS: u32 = 4;

/// `stand` turns the light on the hairs from their own faces to that of the cloth below.
fn level(h: &Hairs, foot: &dyn Fn(usize) -> [f32; 2], stand: f32, min_px: f32) -> ScatterLod {
    let lit = |n: [f32; 3]| (Vec3::from(n) * (1.0 - stand) + Vec3::Y * stand).normalize_or(Vec3::Y).to_array();
    let vertices = (0..h.pos.len()).map(|i| ScatterVertex { pos: h.pos[i], normal: lit(h.nrm[i]), uv: foot(i), aux: h.uv[i][0] + (h.uv[i][1] * 63.0).floor() * 2.0 }).collect();
    ScatterLod { vertices, indices: h.tris.iter().flatten().copied().collect(), min_px }
}

/// A square of cut pile: `per_side` knots each way, `hairs` strands to a knot.
fn pile(per_side: u32, tall: f32, hairs: usize, wide: f32, seed: u64, min_px: f32) -> ScatterLod {
    let gap = PILE / per_side as f32;
    let (mut all, mut feet) = (Vec::<Strand>::new(), Vec::new());
    for k in 0..per_side * per_side {
        let at = [k % per_side, k / per_side].map(|c| (c as f32 + 0.5) * gap - 0.5 * PILE);
        for mut s in tuft([gap; 2], tall, 0.45, hairs, seed * 1000 + u64::from(k)) {
            s.r *= wide;
            for p in &mut s.at {
                p[0] += at[0];
                p[2] += at[1];
            }
            feet.extend(std::iter::repeat_n(at, s.at.len() * 2));
            all.push(s);
        }
    }
    level(&ribbons(&all), &|i| feet[i], 0.6, min_px)
}

/// Adds the patches of one kind and says where they start.
fn protos(s: &mut Scene, lods: impl Fn(u64) -> Vec<ScatterLod>, material: u32) -> u32 {
    let first = s.protos.len() as u32;
    for k in 0..KINDS {
        s.protos.push(ScatterPrototype { lods: lods(u64::from(k) + 1), material, two_sided: true });
    }
    first
}

/// Bare of pile at both ends of a carpet: the fringe.
const BARE: f32 = matsynth::carpet::FRINGE;

struct Near {
    eye: Vec3,
    reach: f32,
}

/// Lays patches of `side` metres over every face of `piece` that is within reach.
fn cover(s: &mut Scene, piece: usize, first: u32, side: f32, top_only: bool, near: &Near) {
    let host = s.instances[piece];
    let turn = |p: [f32; 3], w: f32| Vec3::from(host.m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3] * w));
    let mesh = &s.protos[host.proto as usize].lods[0];
    // a carpet's pile stops where its fringe begins
    let end = mesh.vertices.iter().fold(0.0f32, |a, v| a.max(v.uv[1]));
    let woolly = if host.a > 99.5 && side == PILE { BARE..end - BARE } else { 0.0..f32::MAX };
    let mut out = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let v = [t[0], t[1], t[2]].map(|i| &mesh.vertices[i as usize]);
        let p = v.map(|v| turn(v.pos, 1.0));
        if p.iter().all(|q| q.distance(near.eye) > near.reach + 0.3) {
            continue;
        }
        let uv = v.map(|v| Vec2::from(v.uv));
        let (e1, e2) = (uv[1] - uv[0], uv[2] - uv[0]);
        let det = e1.perp_dot(e2);
        if det.abs() < 1e-9 {
            continue;
        }
        // which ways u and v run over this face
        let (d1, d2) = (p[1] - p[0], p[2] - p[0]);
        let across = (d1 * e2.y - d2 * e1.y) / det;
        let along = (d2 * e1.x - d1 * e2.x) / det;
        let lo = (uv[0].min(uv[1]).min(uv[2]) / side - 0.5).ceil().as_ivec2();
        let hi = (uv[0].max(uv[1]).max(uv[2]) / side - 0.5).floor().as_ivec2();
        for j in lo.y.max(0)..=hi.y {
            for i in lo.x.max(0)..=hi.x {
                let mid = (Vec2::new(i as f32, j as f32) + 0.5) * side;
                if !woolly.contains(&mid.y) {
                    continue;
                }
                let c = mid - uv[0];
                let (b1, b2) = (c.perp_dot(e2) / det, e1.perp_dot(c) / det);
                if b1 < 0.0 || b2 < 0.0 || b1 + b2 >= 1.0 {
                    continue;
                }
                let at = p[0] + d1 * b1 + d2 * b2;
                let n = turn(v[0].normal, 0.0).lerp(turn(v[1].normal, 0.0), b1 / (1.0 - b2).max(1e-6)).lerp(turn(v[2].normal, 0.0), b2).normalize_or_zero();
                if n == Vec3::ZERO || (top_only && n.y < 0.5) || at.distance(near.eye) > near.reach {
                    continue;
                }
                // The nap runs along the warp: local x is v, local z is u.
                let x = (along - n * along.dot(n)).normalize_or(Vec3::X);
                let z = (across - n * across.dot(n) - x * across.dot(x)).normalize_or(x.cross(n));
                let row = |k: usize| [x[k], n[k], z[k], at[k]];
                let kind = (i * 7 + j * 13 + i * j) as u32 % KINDS;
                out.push(ScatterInstance { m: [row(0), row(1), row(2)], proto: first + kind, seed: host.seed, a: host.a, sat: (i + j * 4096) as f32 });
            }
        }
    }
    s.instances.append(&mut out);
}

/// Dresses all cloth of the scene within `reach` metres of the eye with pile and loose hairs.
pub fn dress(s: &mut Scene, eye: [f32; 3], reach: f32) {
    let near = Near { eye: Vec3::from(eye), reach };
    let hairs = |f: Fuzz| {
        move |seed: u64| {
            let all = fuzz(&f, [FUZZ * 1.1; 2], seed, &|_, _| 0.0);
            // hairs finer than a pixel are drawn as fewer, wider ones
            let at = |keep: f32, px: f32| {
                let h = ribbons(&thin(&all, keep));
                let foot: Vec<[f32; 2]> = h.pos.iter().map(|p| [p[0], p[2]]).collect();
                level(&h, &|i| foot[i], 0.75, px)
            };
            vec![at(0.6, 300.0), at(0.25, 130.0), at(0.12, 85.0)]
        }
    };
    let goat = protos(s, hairs(Fuzz::GOAT), mat::FUZZ);
    let wool = protos(s, hairs(Fuzz::WOOL), mat::FUZZ);
    let felt = protos(s, hairs(Fuzz::FELT), mat::FUZZ);
    let knots = protos(s, |k| vec![pile(9, 0.008, 16, 1.0, k, 150.0), pile(9, 0.008, 5, 1.3, k, 40.0), pile(5, 0.008, 3, 1.3, k, 12.0), pile(2, 0.0075, 3, 1.4, k, 4.0)], mat::PILE);
    let before = s.instances.len();
    for i in 0..before {
        if s.protos[s.instances[i].proto as usize].material != mat::TEXTILE {
            continue;
        }
        match (s.instances[i].a + 0.5) as u32 {
            5 | 100.. => cover(s, i, knots, PILE, true, &near),
            3 => cover(s, i, goat, FUZZ, false, &near),
            7 => {}
            8 => cover(s, i, felt, FUZZ, false, &near),
            _ => cover(s, i, wool, FUZZ, false, &near),
        }
    }
    println!("{} patches of pile and loose hairs", s.instances.len() - before);
}
