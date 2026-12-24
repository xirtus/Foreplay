// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! An old ship on the sand: keel, ribs, what is left of her planks and deck,
//! her masts beside her, her guns and her anchor. Nothing about her is
//! straight any more.

use super::garden::luck;
use super::shape::{Shape, curve, kind};
use super::site::{Beam, Site};
use crate::wave::ease;
use bevy_math::{Quat, Vec2, Vec3};

/// Where she lies, which way her bow points, and how far she leans over.
pub const PLACE: Vec2 = Vec2::new(-56.0, 2.0);
const YAW: f32 = 0.35;
const LEAN: f32 = 0.27;
/// Half her length and half her width (m).
const HALF: f32 = 12.5;
const WIDE: f32 = 3.3;
const DEEP: f32 = 3.7;

/// Her own axes to the world: z to the bow, y up between her ribs.
#[must_use]
pub fn turn() -> Quat {
    Quat::from_rotation_y(YAW) * Quat::from_rotation_x(-0.045) * Quat::from_rotation_z(LEAN)
}

#[must_use]
pub fn middle(site: &Site) -> Vec3 {
    // the sand of centuries reaches to her turn of bilge
    Vec3::new(PLACE.x, site.floor(PLACE.x, PLACE.y) - 0.85, PLACE.y)
}

/// Her side: `z` along her, `a` 0 at the keel to 1 at the rail, `side` -1 or 1.
fn hull(z: f32, a: f32, side: f32) -> Vec3 {
    let t = z / HALF;
    // full amidships, fine at the bow, a round stern
    let fore = if t > 0.0 { (1.0 - t.powf(2.3)).max(0.0).powf(0.75) } else { (1.0 - 0.62 * t.powi(4)).max(0.0) };
    let ang = a * 1.62;
    let out = WIDE * fore * ang.sin().powf(0.80) * (1.0 - 0.10 * ease(0.75, 1.0, a));
    // she sweeps up at both ends
    let sheer = 0.85 * t * t;
    let v = (1.0 - fore) * 0.9;
    Vec3::new(side * out.max(0.07), (DEEP + sheer) * ((1.0 - ang.cos()) / 1.05 * (1.0 - v * 0.35) + v * 0.35 * a) + 0.25 * t * t, z)
}

/// How much of her side still stands there: she lies on her port side, and time took the other.
fn stands(z: f32, side: f32) -> f32 {
    let wear = 0.16 * (z * 0.9 + side).sin() + 0.10 * (z * 2.3 + 2.0 * side).cos();
    let whole = if side < 0.0 { 0.96 } else { 0.70 };
    // her back is broken aft of the middle
    let broken = 0.42 * (1.0 - ease(0.6, 2.6, (z + 3.4).abs()));
    (whole + wear - broken).clamp(0.22, 1.0)
}

fn oak(k: usize) -> Vec3 {
    Vec3::splat(0.35 + 0.65 * luck(k, 301))
}

/// Everything about her that does not move, seen from [`middle`] in her own axes, and her hard parts.
#[must_use]
pub fn ship() -> (Shape, Vec<Beam>) {
    let mut s = Shape::default();
    let mut beams = Vec::new();
    // a timber: never quite straight, and thinner where the worms were
    let timber = |s: &mut Shape, line: &[Vec3], up: &dyn Fn(f32) -> Vec3, size: Vec2, id: usize| {
        let line: Vec<Vec3> = line.iter().enumerate().map(|(i, p)| *p + (Vec3::new(luck(id * 31 + i, 302), luck(id * 31 + i, 303), luck(id * 31 + i, 304)) - 0.5) * 0.045).collect();
        let c = oak(id);
        s.sweep(&curve(&line, line.len() * 3), 9, kind::OAK, up, |t| size * (0.80 + 0.28 * (t * 17.0 + id as f32).sin() * (t * 7.3 + id as f32 * 1.7).sin() + 0.12 * (t * 41.0).cos()), |_, _| c);
    };
    // keel, stem and sternpost
    let keel: Vec<Vec3> = (0..=12).map(|k| { let z = -HALF + k as f32 / 12.0 * 2.0 * HALF; hull(z, 0.0, 1.0).with_x(0.0) - Vec3::Y * 0.12 }).collect();
    timber(&mut s, &keel, &|_| Vec3::Y, Vec2::new(0.17, 0.24), 1);
    let stem = [Vec3::new(0.0, 0.1, HALF - 0.4), Vec3::new(0.0, 1.3, HALF + 0.45), Vec3::new(0.05, 2.9, HALF + 1.0), Vec3::new(0.12, 4.6, HALF + 1.35)];
    timber(&mut s, &stem, &|_| Vec3::X, Vec2::new(0.20, 0.15), 2);
    beams.push(Beam { a: stem[0], b: stem[3], r: 0.20 });
    let post = [Vec3::new(0.0, 0.1, -HALF + 0.1), Vec3::new(0.0, 1.6, -HALF - 0.25), Vec3::new(-0.05, 3.1, -HALF - 0.45)];
    timber(&mut s, &post, &|_| Vec3::X, Vec2::new(0.22, 0.15), 3);
    // ribs, each to where it broke
    for k in 0..34 {
        let z = -HALF + 0.55 + k as f32 * 0.72 + (luck(k, 305) - 0.5) * 0.12;
        for side in [-1.0f32, 1.0] {
            let id = 100 + k * 2 + usize::from(side > 0.0);
            if luck(id, 306) < 0.07 {
                continue;
            }
            let top = (stands(z, side) + 0.10 * (luck(id, 307) - 0.3)).clamp(0.2, 1.02);
            let line: Vec<Vec3> = (0..=8).map(|i| { let p = hull(z, i as f32 / 8.0 * top, side); p - Vec3::new(side, 0.0, 0.0) * 0.05 }).collect();
            timber(&mut s, &line, &|_| Vec3::Z, Vec2::new(0.105, 0.075), id);
        }
    }
    // planks: long strakes that gape, with holes where some fell away
    for row in 0..15 {
        let a = 0.05 + row as f32 * 0.066;
        for side in [-1.0f32, 1.0] {
            let mut z = -HALF + 0.2 + luck(row, 308) * 1.4;
            let mut k = 0;
            while z < HALF - 0.7 {
                let id = 1000 + row * 64 + k * 2 + usize::from(side > 0.0);
                k += 1;
                let long = 2.2 + 3.4 * luck(id, 309);
                let to = (z + long).min(HALF - 0.4);
                let mid = (z + to) * 0.5;
                let gone = luck(id, 310) < 0.13 + 0.25 * ease(0.45, 0.9, a);
                if !gone && a < stands(mid, side) - 0.03 {
                    // one end of some has sprung
                    let sprung = if luck(id, 311) < 0.2 { 0.35 * luck(id, 312) } else { 0.02 };
                    let line: Vec<Vec3> = (0..=5)
                        .map(|i| {
                            let t = i as f32 / 5.0;
                            let p = hull(z + (to - z) * t, a, side);
                            let n = Vec3::new(side, -0.3 * (1.0 - a), 0.0).normalize();
                            p + n * (0.06 + sprung * t.powi(4)) - Vec3::Y * sprung * 0.4 * t.powi(3)
                        })
                        .collect();
                    let skin = |t: f32| { let z = z + (to - z) * t; (hull(z, a + 0.04, side) - hull(z, a - 0.04, side)).normalize_or(Vec3::Y) };
                    timber(&mut s, &line, &skin, Vec2::new(0.028, 0.118), id);
                }
                z = to + 0.03;
            }
        }
    }
    // what is hard for a diver: her two sides, as beams along her
    for side in [-1.0f32, 1.0] {
        for i in 0..14 {
            let z = -HALF + 1.0 + i as f32 * 1.7;
            let top = stands(z + 0.85, side);
            for a in [0.12f32, 0.28, 0.44, 0.60, 0.76, 0.92] {
                if a < top {
                    beams.push(Beam { a: hull(z, a, side), b: hull((z + 1.7).min(HALF - 0.2), a, side), r: 0.26 });
                }
            }
        }
    }
    // deck beams, some down in the hold
    for k in 0..12 {
        let id = 3000 + k;
        let z = -HALF + 2.0 + k as f32 * 1.95;
        if luck(id, 313) < 0.30 || (z + 3.4).abs() < 1.8 {
            continue;
        }
        let (l, r) = (hull(z, 0.72, -1.0), hull(z, 0.72, 1.0));
        let fallen = if luck(id, 314) < 0.45 { Vec3::new(0.0, -1.7 * luck(id, 315), 0.4) } else { Vec3::ZERO };
        let line = [l, l.lerp(r, 0.33) + Vec3::Y * 0.08, l.lerp(r, 0.66) + Vec3::Y * 0.08 + fallen * 0.5, r + fallen];
        timber(&mut s, &line, &|_| Vec3::Y, Vec2::new(0.13, 0.12), id);
        beams.push(Beam { a: line[0], b: line[3], r: 0.17 });
        // and boards on them
        for j in 0..5 {
            let id = 3100 + k * 8 + j;
            if luck(id, 316) < 0.5 || k > 9 {
                continue;
            }
            let x = 0.14 + 0.16 * j as f32;
            let p = l.lerp(r, x) + Vec3::Y * 0.22 + fallen * x;
            timber(&mut s, &[p, p + Vec3::new(0.05, 0.02, 0.8), p + Vec3::new(0.02, -0.03, 1.7 + luck(id, 317))], &|_| Vec3::Y, Vec2::new(0.13, 0.026), id);
        }
    }
    // the main mast lies out over the sand, the fore mast stands broken
    let mast = [Vec3::new(-1.0, 2.6, 1.0), Vec3::new(-4.4, 2.35, 1.9), Vec3::new(-9.0, 2.75, 3.4), Vec3::new(-14.0, 3.75, 4.6)];
    s.sweep(&curve(&mast, 30), 14, kind::OAK, |_| Vec3::Y, |t| Vec2::splat(0.25 - 0.12 * t + 0.012 * (t * 60.0).sin()), |t, _| if (t * 9.0).fract() < 0.07 { Vec3::splat(0.05) } else { Vec3::splat(0.7) });
    beams.push(Beam { a: mast[0], b: mast[1], r: 0.26 });
    beams.push(Beam { a: mast[1], b: mast[3], r: 0.22 });
    let stump = [Vec3::new(0.0, 0.2, 7.2), Vec3::new(0.05, 2.2, 7.3), Vec3::new(0.12, 4.4, 7.55), Vec3::new(0.22, 6.1, 7.85)];
    s.sweep(&curve(&stump, 20), 14, kind::OAK, |_| Vec3::X, |t| Vec2::splat((0.23 - 0.04 * t) * (1.0 - 0.75 * ease(0.90, 1.0, t))), |_, _| Vec3::splat(0.6));
    beams.push(Beam { a: stump[0], b: stump[3], r: 0.23 });
    // guns: two in her, three on the sand
    let gun = cannon();
    for (at, yaw, tilt) in [
        (Vec3::new(1.2, 1.35, 3.2), 1.45, 0.05),
        (Vec3::new(-1.7, 1.70, -0.9), -1.2, 0.22),
        (Vec3::new(-5.8, 0.95, -3.2), 0.5, -0.05),
        (Vec3::new(-6.6, 1.15, 0.2), 2.3, 0.16),
        (Vec3::new(5.0, -0.10, -6.0), -0.7, 0.10),
    ] {
        let q = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-tilt);
        s.add(&gun, at, q);
        beams.push(Beam { a: at - q * Vec3::Z * 0.95, b: at + q * Vec3::Z * 1.2, r: 0.20 });
    }
    s.add(&anchor(), Vec3::new(3.6, 0.35, HALF + 1.2), Quat::from_rotation_y(0.7) * Quat::from_rotation_x(-1.05));
    // barrels that rolled
    let keg = barrel();
    for k in 0..6 {
        let a = Vec3::new(luck(k, 318) * 2.0 - 1.0, 0.62 + 0.1 * luck(k, 319), -8.6 + 1.05 * k as f32);
        s.add(&keg, a, Quat::from_rotation_y(luck(k, 320) * 6.0) * Quat::from_rotation_z(1.3 + 0.4 * luck(k, 321)));
    }
    (s, beams)
}

fn cannon() -> Shape {
    let mut c = Shape::default();
    let l = [
        (0.0, -1.10), (0.045, -1.09), (0.06, -1.04), (0.04, -0.99), (0.05, -0.965), (0.17, -0.94), (0.185, -0.90), (0.185, -0.86), (0.165, -0.84), (0.160, -0.30), (0.172, -0.28), (0.172, -0.23), (0.150, -0.21),
        (0.135, 0.35), (0.147, 0.37), (0.147, 0.42), (0.125, 0.44), (0.105, 1.05), (0.12, 1.12), (0.145, 1.18), (0.135, 1.24), (0.075, 1.25), (0.065, 1.10), (0.0, 1.0),
    ];
    c.lathe(&l.map(|(r, y)| Vec2::new(r, y)), 28, kind::IRON, |_, _| Vec3::splat(0.5));
    let mut out = Shape::default();
    out.add(&c, Vec3::ZERO, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
    out.sweep(&[-0.29, -0.28, 0.28, 0.29].map(|x| Vec3::new(x, -0.02, 0.0)), 14, kind::IRON, |_| Vec3::Y, |_| Vec2::splat(0.055), |_, _| Vec3::splat(0.5));
    out
}

fn barrel() -> Shape {
    let mut b = Shape::default();
    let line: Vec<Vec2> = std::iter::once(Vec2::new(0.0, -0.40)).chain((0..=14).map(|k| { let y = k as f32 / 14.0 * 2.0 - 1.0; Vec2::new(0.30 - 0.075 * y * y, y * 0.44) })).chain([Vec2::new(0.0, 0.40)]).collect();
    b.lathe(&line, 26, kind::OAK, |y, a| if (y.abs() - 0.27).abs() < 0.035 { Vec3::splat(0.02) } else { Vec3::splat(0.55 + 0.4 * (a * 9.0).sin()) });
    b
}

fn anchor() -> Shape {
    let mut s = Shape::default();
    let c = |_: f32, _: f32| Vec3::splat(0.5);
    s.sweep(&[Vec3::new(0.0, -1.5, 0.0), Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.5, 0.0)], 12, kind::IRON, |_| Vec3::Z, |t| Vec2::new(0.10, 0.07) * (1.1 - 0.3 * t), c);
    let arm: Vec<Vec3> = (0..=20).map(|k| { let a = (k as f32 / 20.0 - 0.5) * 2.2; Vec3::new(1.15 * a.sin(), -0.45 - 1.05 * a.cos(), 0.0) }).collect();
    s.sweep(&arm, 12, kind::IRON, |_| Vec3::Z, |t| Vec2::splat(0.05 + 0.055 * (1.0 - (t * 2.0 - 1.0).abs())), c);
    for x in [-1.0f32, 1.0] {
        s.ball(Vec3::new(x * 0.98, -0.88, 0.0), Vec3::new(0.10, 0.23, 0.17), 0.8, 14, kind::IRON, |_| Vec3::splat(0.5));
    }
    s.sweep(&[Vec3::new(0.0, 1.32, -1.25), Vec3::new(0.0, 1.35, 0.0), Vec3::new(0.0, 1.32, 1.25)], 10, kind::OAK, |_| Vec3::Y, |t| Vec2::splat(0.10 - 0.05 * (t * 2.0 - 1.0).abs()), |_, _| Vec3::splat(0.4));
    let ring: Vec<Vec3> = (0..=24).map(|k| { let a = k as f32 / 24.0 * std::f32::consts::TAU; Vec3::new(0.0, 1.75 + 0.25 * a.sin(), 0.25 * a.cos()) }).collect();
    s.sweep(&ring, 8, kind::IRON, |_| Vec3::X, |_| Vec2::splat(0.032), c);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn she_is_hollow_and_her_sides_are_hard() {
        let mut site = Site::reef().expect("the reef");
        let (s, beams) = ship();
        assert!(s.tris.len() / 3 > 20_000 && s.tris.len() / 3 < 400_000, "{}", s.tris.len() / 3);
        assert!(s.corners.iter().all(|c| Vec3::from(c.at).is_finite() && c.at[2].abs() < 17.0));
        let (m, q) = (middle(&site), turn());
        site.set_beams(beams.iter().map(|b| Beam { a: m + q * b.a, b: m + q * b.b, r: b.r }).collect());
        // one can swim along inside her, and not out through the port side
        let inside = |z: f32| m + q * Vec3::new(0.0, 1.75, z);
        assert!(site.stone(inside(4.8)).0 > 0.25, "{}", site.stone(inside(4.8)).0);
        assert!((0..40).any(|k| site.stone(inside(4.8) - q * Vec3::X * k as f32 * 0.1).0 < 0.0));
    }
}
