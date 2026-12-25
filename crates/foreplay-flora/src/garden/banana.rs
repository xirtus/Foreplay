// SPDX-License-Identifier: MPL-2.0
//! A clump of banana plants: soft stems made of leaf bases, and paddles that the wind tears into
//! strips along their side ribs.
//!
//! The sizes are judged from pictures of dwarf garden bananas: a leaf about 0.6 of the plant's
//! height long and 0.28 of its own length wide, about eight on a stem.
use super::LandLod;
use super::mesh::{LandMesh, Tissue};
use super::palm::{put, tube};
use super::style::{Dial, Style};
use crate::rng::Rng;
use bevy_math::Vec3;

const GOLDEN: f32 = 2.399_963;

pub(super) fn grow(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let mut out = LandMesh::default();
    let mut rng = Rng::new(seed ^ 0xBA_4A);
    let high = style.at(Dial::Height);
    let stems = style.at(Dial::Stems) as usize;
    for i in 0..stems {
        let a = i as f32 * GOLDEN + rng.range(-0.3, 0.3);
        // the first is the mother, the others are her suckers
        let size = if i == 0 { 1.0 } else { rng.range(0.45, 0.88) };
        let r = if i == 0 { 0.0 } else { (0.10 + 0.05 * (i as f32).sqrt()) * high * style.at(Dial::Spread) };
        let mut own = Rng::new(rng.next_u64());
        stem(&mut out, &mut own, style, lod, Vec3::new(a.cos(), 0.0, a.sin()) * r, high * size, a);
    }
    out
}

fn stem(out: &mut LandMesh, rng: &mut Rng, style: &Style, lod: LandLod, foot: Vec3, high: f32, way: f32) {
    let tall = high * 0.50;
    let lean = Vec3::new(way.cos(), 0.0, way.sin()) * tall * rng.range(0.02, 0.14);
    let at = |t: f32| foot + lean * t * t + Vec3::Y * (tall * t - 0.12);
    let (sides, rings) = match lod {
        LandLod::Near => (14, 9),
        LandLod::Middle => (8, 4),
        LandLod::Far => (5, 2),
        LandLod::Distant => (3, 1),
    };
    let thick = high * 0.034;
    let pts: Vec<_> = (0..=rings)
        .map(|i| {
            let t = i as f32 / rings as f32;
            (at(t), thick * (1.25 - 0.72 * t) * rng.range(0.96, 1.04))
        })
        .collect();
    let stain = rng.range(0.6, 1.1);
    tube(
        out,
        &pts,
        sides,
        |t| Vec3::new(0.20, 0.13, 0.055).lerp(Vec3::new(0.17, 0.24, 0.07), (t * 1.5).min(1.0)) * stain,
        Tissue::Stem,
    );
    let count = (8.0 * style.at(Dial::Fullness)).round().max(2.0) as usize;
    let turn = rng.f() * std::f32::consts::TAU;
    for i in 0..count {
        let old = (i as f32 + 0.4) / count as f32;
        let az = turn + i as f32 * GOLDEN + rng.range(-0.2, 0.2);
        let long = high * 0.60 * style.at(Dial::LeafSize) * (0.80 + 0.20 * (old * 3.0).min(1.0)) * rng.range(0.92, 1.06);
        let from = at(1.0) - Vec3::Y * old * tall * 0.16;
        paddle(out, rng, style, lod, from, az, 1.40 - 0.95 * old.powf(0.9), long, old);
    }
}

#[allow(clippy::too_many_arguments)]
fn paddle(out: &mut LandMesh, rng: &mut Rng, style: &Style, lod: LandLod, foot: Vec3, az: f32, up: f32, long: f32, old: f32) {
    let away = Vec3::new(az.cos(), 0.0, az.sin());
    let side = Vec3::new(-az.sin(), 0.0, az.cos());
    let dead = old > 0.93 && rng.f() < 0.6;
    let bow = (0.75 + 1.05 * old) * rng.range(0.85, 1.2) + if dead { 0.9 } else { 0.0 };
    let (yaw, roll) = (rng.range(-0.25, 0.25), rng.range(-0.35, 0.35));
    let bare = 0.20;
    const N: usize = 40;
    let mut spine = Vec::with_capacity(N + 1);
    let mut p = foot;
    for i in 0..=N {
        let t = i as f32 / N as f32;
        let pitch = (up - bow * t.powf(1.6)).max(-1.5);
        let head = (away + side * yaw * t).normalize();
        let along = head * pitch.cos() + Vec3::Y * pitch.sin();
        let flat = side - along * along.dot(side);
        let across = (flat.normalize() + along.cross(flat).normalize() * roll * t).normalize();
        spine.push((p, along, across));
        p += along * long * (1.0 + bare) / N as f32;
    }
    let at = |t: f32| {
        let x = t.clamp(0.0, 1.0) * N as f32;
        let i = (x as usize).min(N - 1);
        let (a, b) = (spine[i], spine[i + 1]);
        let k = x - i as f32;
        (a.0.lerp(b.0, k), a.1.lerp(b.1, k).normalize(), a.2.lerp(b.2, k).normalize())
    };
    let (joints, strips, over) = match lod {
        LandLod::Near => (12, 34, 3),
        LandLod::Middle => (6, 16, 2),
        LandLod::Far => (4, 6, 1),
        LandLod::Distant => (2, 3, 1),
    };
    let fresh = Vec3::new(0.115, 0.235, 0.040);
    let green = Vec3::new(0.060, 0.155, 0.028);
    let brown = Vec3::new(0.20, 0.125, 0.055);
    let tone = if dead { brown } else { fresh.lerp(green, (old * 2.2).min(1.0)) } * rng.range(0.9, 1.1);
    let rib: Vec<_> = (0..=joints)
        .map(|i| {
            let t = i as f32 / joints as f32;
            (at(t).0, long * (0.0135 * (1.0 - t).powf(0.7) + 0.0012))
        })
        .collect();
    let pale = tone.lerp(Vec3::new(0.27, 0.32, 0.11), if dead { 0.1 } else { 0.65 });
    tube(out, &rib, if lod == LandLod::Near { 6 } else { 3 }, |_| pale, Tissue::Stem);

    let wide = long * 0.14 * style.at(Dial::LeafWidth);
    let width = |u: f32| wide * (1.0 - (1.0 - (u * 5.0).min(1.0)).powi(2)).max(0.0).sqrt().max(0.25) * (1.0 - u.powi(5)).max(0.0).sqrt().max(0.06);
    let torn = style.at(Dial::Age) * (0.25 + 0.95 * old);
    let start = bare / (1.0 + bare);
    for s in [-1.0_f32, 1.0] {
        let edge = at;
        let mut slack = rng.range(0.1, 0.4);
        let mut open = false;
        let mut last: Vec<u32> = Vec::new();
        for i in 0..=strips {
            let u = i as f32 / strips as f32;
            let (p, along, across) = edge(start + (1.0 - start) * u);
            let up = across.cross(along);
            let n = if up.y < 0.0 { -up } else { up };
            let stripe = 0.94 + 0.12 * rng.f();
            let row = |out: &mut LandMesh, slack: f32, gap: f32| -> Vec<u32> {
                (0..=over)
                    .map(|j| {
                        let x = j as f32 / over as f32;
                        let w = width(u) * x;
                        // up from the rib like a gutter, then down at the edge
                        let lift = 0.42 * x - (0.40 + slack) * x * x;
                        let q = p + across * s * w * (1.0 - 0.25 * slack * x) + n * w * lift - Vec3::Y * w * slack * 0.8 * x
                            + along * (w * 0.22 + gap * x * wide);
                        let turned = n - across * s * (0.42 - 2.0 * (0.40 + slack) * x);
                        let dry = if x > 0.9 { 0.22 + 0.4 * torn } else { 0.0 };
                        let c = (tone * stripe * (0.86 + 0.14 * x)).lerp(brown, dry * 0.6);
                        put(out, q, turned, c, [s * x, u], Tissue::Leaf)
                    })
                    .collect()
            };
            let here = row(out, slack, if open { 0.02 } else { 0.0 });
            if !last.is_empty() {
                for j in 0..over {
                    out.indices.extend([last[j], here[j], last[j + 1], last[j + 1], here[j], here[j + 1]]);
                }
            }
            // a tear: the next strip starts at the same rib but hangs its own way
            open = i > 1 && i < strips - 1 && rng.f() < torn * 0.62;
            last = if open {
                slack = (rng.range(0.0, 0.75) * (0.35 + torn)).min(1.1);
                row(out, slack, -0.02)
            } else {
                here
            };
        }
    }
}
