// SPDX-License-Identifier: MPL-2.0
//! Bigger pieces that more than one car is made with: an engine, a bench to sit on, a bumper
//! blade, box beams, and the closed shape of a cabin.

use crate::kit::{Bench, Finish, at, boxed, bullet, ellipse, resample, rod, turned};
use crate::shape::{Curve, Mesh, ease, path};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// The outside of a cabin: where screen, rear window and side glass stand at a given place, the
/// whole of it as one signed distance, and the heights and places between which it is walked over.
#[derive(Clone, Copy)]
pub(crate) struct Cab {
    pub screen: fn(f32, f32) -> f32,
    pub back: fn(f32, f32) -> f32,
    pub flank: fn(f32) -> f32,
    pub skin: fn(Vec3) -> f32,
    pub low: f32,
    pub high: f32,
    pub from: f32,
    pub to: f32,
}

pub(crate) fn smooth_max(a: f32, b: f32, r: f32) -> f32 {
    let h = (r - (a - b).abs()).max(0.0) / r;
    a.max(b) + h * h * r * 0.25
}

/// The nearest place at least `deep` inside the cabin's skin.
pub(crate) fn inside_by(cabin: fn(Vec3) -> f32, mut p: Vec3, deep: f32) -> Vec3 {
    for _ in 0..60 {
        let d = cabin(p) + deep;
        if d <= 1e-4 {
            break;
        }
        let e = 1e-3;
        let g = Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| cabin(p + a * e) - cabin(p - a * e))) / (2.0 * e);
        p -= g * d / g.length_squared().max(1e-3);
    }
    p
}

/// The left half of roof, pillars and glass.
pub(crate) fn canopy(c: &Cab) -> Mesh {
    let Cab { screen, back, flank, skin: cabin, .. } = *c;
    // walk over the car from screen foot to rear window foot
    let line: Vec<Vec2> = {
        let mut v = vec![];
        for i in 0..=46 {
            let h = c.low + (c.high - c.low) * i as f32 / 46.0;
            v.push(Vec2::new(f32::NAN, h));
        }
        for i in 1..110 {
            v.push(Vec2::new(c.from + (c.to - c.from) * i as f32 / 110.0, c.high + 0.03));
        }
        for i in 0..=46 {
            let h = c.high - (c.high - c.low) * i as f32 / 46.0;
            v.push(Vec2::new(f32::INFINITY, h));
        }
        v
    };
    let heart = |u: f32| Vec3::new(0.0, c.low - 0.23, -u.clamp(c.from + 0.19, c.to - 0.24));
    let hit = |aim: Vec3| {
        let o = heart(-aim.z);
        let d = aim - o;
        let (mut a, mut b) = (0.2, 1.8);
        for _ in 0..34 {
            let m = (a + b) * 0.5;
            if cabin(o + d * m) < 0.0 { a = m } else { b = m }
        }
        o + d * a
    };
    // aim at a sharp-edged cabin, then find the rounded one behind it
    let edge = |q: Vec2| if q.x.is_nan() { screen(flank(q.y), q.y) } else if q.x.is_finite() { q.x } else { back(flank(q.y), q.y) };
    let deep = |q: Vec2, y: f32| if q.x.is_nan() { screen(y, q.y) } else if q.x.is_finite() { q.x } else { back(y, q.y) };
    let n = line.len() - 1;
    let over = Mesh::grid(n, 60, |a, b| {
        let q = line[(a * n as f32).round() as usize];
        let y = flank(q.y) * (1.0 - (1.0 - b).powf(1.25));
        let mut p = hit(at(deep(q, y), y, q.y));
        if b == 0.0 {
            p.x = 0.0;
        }
        p
    });
    let side = Mesh::grid(n, 46, |a, b| {
        let q = line[(a * n as f32).round() as usize];
        let e = at(edge(q), flank(q.y), q.y);
        let foot = at(edge(q), flank(c.low - 0.005), c.low - 0.005);
        hit(e.lerp(foot, b.powf(1.25)))
    });
    over.with(&side).weld(4e-5)
}

/// A closed box beam along `k`, `w` and `h` half its width and height.
pub(crate) fn beam(k: &[Vec3], w: f32, h: f32) -> Mesh {
    let r = 0.012f32.min(w * 0.3);
    let s = [[-w + r, -h], [w - r, -h], [w, -h + r], [w, h - r], [w - r, h], [-w + r, h], [-w, h - r], [-w, -h + r]].map(Vec2::from);
    Mesh::sweep(&path(k, 0.025), &s, true, false, |_| Vec3::Y, |_| 1.0)
}

/// A bumper blade: `plan` runs from the middle outward, the profile gives (out, height).
pub(crate) fn blade(plan: &[[f32; 2]], prof: &[[f32; 2]], s: f32) -> Mesh {
    let c = Curve::new(plan);
    let p = Curve::new(prof);
    // plan runs from the middle outward; the profile gives (out, height)
    Mesh::grid(130, 44, |a, t| {
        let k = c.len() * a;
        let [u, y] = c.at(k);
        let ([u0, y0], [u1, y1]) = (c.at(k - 0.004), c.at(k + 0.004));
        let d = Vec2::new(u1 - u0, y1 - y0).normalize();
        let n = Vec2::new(-d.y, d.x) * s;
        let [o, h] = p.at(p.len() * t);
        let v = Vec2::new(u, y) + n * o;
        at(v.x, if a == 0.0 { 0.0 } else { v.y }, h)
    })
}

/// A bench seat, cushion and back: pleated, rolled at the edges, split in the middle.
pub(crate) fn bench_seat(u: f32, h: f32, deep: f32, tall: f32, wide: f32) -> (Mesh, Mesh) {
    let pleat = |y: f32| {
        let k = (y.abs() - 0.5 * wide).abs() / (0.5 * wide);
        0.0045 * (y * PI / 0.045).cos().abs() * ease(0.86, 0.78, k) + 0.020 * ease(0.74, 0.92, k)
    };
    let round = |p: f32, n: f32| (1.0 - p.abs().powf(n)).max(0.0).powf(0.35);
    let cushion = Mesh::grid(46, 170, |a, t| {
        let (p, y) = (a * 2.0 - 1.0, (t * 2.0 - 1.0) * wide);
        let e = round(p, 6.0) * round(y / wide, 26.0);
        at(u + 0.5 * deep * p, y, h - 0.15 + (0.150 + pleat(y) * ease(0.9, 0.7, p.abs()) - 0.022 * p) * e)
    });
    let back = Mesh::grid(50, 170, |a, t| {
        let (p, y) = (a * 2.0 - 1.0, (t * 2.0 - 1.0) * wide * (1.0 - 0.02 * a));
        let e = round(p, 7.0) * round(y / wide, 26.0);
        at(u + 0.5 * deep + 0.02 + 0.17 * a - (0.115 + pleat(y) * ease(0.9, 0.7, p.abs())) * e, y, h - 0.02 + tall * a)
    });
    let shell = Mesh::grid(20, 60, |a, t| at(u + 0.5 * deep + 0.022 + 0.17 * a, (t * 2.0 - 1.0) * wide * (1.0 - 0.02 * a), h - 0.02 + tall * a));
    (cushion, back.with(&shell))
}

/// Steering wheel with a horn ring round `c`, and its column down to the bulkhead and the box.
pub(crate) fn steering(b: &mut Bench, c: Vec3, axis: Vec3, foot: Vec3, toe: Vec3) {
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring = |r: f32, d: f32, n: usize| (0..n).map(|i| { let a = i as f32 / n as f32 * TAU; c + axis * d + q * Vec3::new(0.0, r * a.cos(), r * a.sin()) }).collect::<Vec<_>>();
    b.lump("steering wheel", Mesh::sweep(&ring(0.200, 0.0, 120), &ellipse(0.0105, 0.0125, 16), true, true, |_| axis, |_| 1.0).with(&turned(c - axis * 0.075, axis, &[[0.0, 0.0], [0.0, 0.032], [0.05, 0.046], [0.065, 0.042], [0.072, 0.02], [0.073, 0.0]], 40)), Finish::Black, 2.6, "steering wheel");
    let mut horn = Mesh::sweep(&ring(0.128, -0.012, 90), &ellipse(0.0035, 0.0035, 10), true, true, |_| axis, |_| 1.0);
    let out = axis.cross(Vec3::Y).normalize();
    for s in [1.0, -1.0] {
        horn.add(&Mesh::tube(&path(&[c - axis * 0.03 + out * s * 0.03, c - axis * 0.025 + out * s * 0.11, c + out * s * 0.196], 0.01), 0.010, 12));
    }
    b.inner("horn ring", horn, Finish::Chrome, 0.8, "steering wheel");
    b.lump("steering column", rod(c - axis * 0.07, foot, 0.024).with(&rod(foot, toe, 0.011)), Finish::Black, 8.0, "steering wheel");
}

/// An iron vee-eight with all that hangs on it, as the lump "engine"; `by` moves it from where it
/// sits in the saloon, its middle 0.03 behind the front axle and its crank 0.44 above the road.
pub(crate) fn vee_eight(b: &mut Bench, by: Vec3) {
    // an iron vee-eight, leaning on its two heads
    let o = |du: f32, y: f32, h: f32| at(0.03 + du, y, h) + by;
    b.lump("engine block", boxed(o(0.0, 0.0, 0.46), [0.150, 0.155, 0.300], 0.03).with(&boxed(o(0.02, 0.0, 0.275), [0.135, 0.050, 0.27], 0.03)).with(&turned(o(-0.31, 0.0, 0.44), Vec3::Z, &[[0.0, 0.10], [0.05, 0.10], [0.055, 0.085], [0.09, 0.085], [0.09, 0.0]], 40)), Finish::Iron, 245.0, "engine");
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let q = Quat::from_rotation_z(-s * 0.70);
        let c = |along: f32, up: f32, du: f32| o(du, 0.0, 0.46) + q * Vec3::new(along, up, 0.0);
        b.lump(&format!("cylinder head {n}"), boxed(Vec3::ZERO, [0.095, 0.060, 0.285], 0.012).turned(q).moved(c(0.0, 0.255, 0.0)), Finish::Iron, 36.0, "engine");
        let cover = Mesh::grid(40, 26, |a, t| {
            let (p, w) = (a * 2.0 - 1.0, t * 2.0 - 1.0);
            let e = (1.0 - p.abs().powi(12)).max(0.0).powf(0.4) * (1.0 - w.abs().powi(6)).max(0.0).powf(0.4);
            Vec3::new(0.080 * w, 0.058 * e + 0.0025 * ((p * 40.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.7, 0.5, w.abs()) * ease(0.9, 0.8, p.abs()), 0.275 * p)
        });
        b.lump(&format!("rocker cover {n}"), cover.turned(q).moved(c(0.0, 0.314, 0.0)), Finish::Paint, 2.0, "engine");
        let mut ex = Mesh::default();
        for i in 0..4 {
            let u = -0.21 + 0.14 * i as f32;
            ex.add(&Mesh::tube(&path(&[c(s * 0.09, 0.235, u), c(s * 0.14, 0.215, u), c(s * 0.155, 0.17, u + 0.03)], 0.01), 0.022, 14));
        }
        ex.add(&Mesh::sweep(&path(&[c(s * 0.155, 0.165, -0.24), c(s * 0.155, 0.165, 0.24), c(s * 0.10, 0.05, 0.36)], 0.012), &ellipse(0.029, 0.029, 18), true, false, |_| Vec3::X, bullet));
        b.lump(&format!("exhaust manifold {n}"), ex, Finish::Iron, 9.0, "engine");
    }
    let mut inlet = boxed(o(0.0, 0.0, 0.665), [0.085, 0.030, 0.20], 0.015).with(&boxed(o(0.0, 0.0, 0.715), [0.085, 0.030, 0.095], 0.01));
    for i in 0..4 {
        for s in [1.0f32, -1.0] {
            let u = -0.20 + 0.133 * i as f32;
            inlet.add(&Mesh::tube(&path(&[o(u * 0.4, s * 0.05, 0.675), o(u, s * 0.11, 0.675), o(u, s * 0.155, 0.645)], 0.01), 0.026, 14));
        }
    }
    b.lump("inlet manifold", inlet, Finish::Iron, 26.0, "engine");
    b.lump("air cleaner", turned(o(-0.02, 0.0, 0.752), Vec3::Y, &[[0.0, 0.0], [0.0, 0.10], [0.006, 0.195], [0.014, 0.205], [0.070, 0.205], [0.078, 0.198], [0.084, 0.150], [0.090, 0.030], [0.104, 0.012], [0.106, 0.0]], 72), Finish::Paint, 2.8, "engine");
    b.lump("alternator", turned(o(-0.30, 0.235, 0.56), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.045], [0.02, 0.045], [0.025, 0.075], [0.13, 0.075], [0.15, 0.05], [0.15, 0.0]], 32), Finish::Alloy, 8.0, "engine");
    b.lump("steering pump", turned(o(-0.30, 0.26, 0.36), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.065], [0.03, 0.065], [0.03, 0.05], [0.14, 0.05], [0.14, 0.0]], 32), Finish::Iron, 6.0, "engine");
    b.lump("cooling compressor", boxed(o(-0.20, -0.255, 0.60), [0.065, 0.075, 0.105], 0.02).with(&turned(o(-0.305, -0.255, 0.60), Vec3::Z, &[[0.0, 0.0], [0.0, 0.080], [0.035, 0.080], [0.035, 0.0]], 32)), Finish::Black, 19.0, "engine");
    let belt = |k: &[(f32, f32, f32)], u: f32| {
        // a loop round the outsides of the pulleys
        let mut pts = vec![];
        for &(y, h, r) in k {
            for i in 0..24 {
                let a = i as f32 / 24.0 * TAU;
                pts.push(Vec2::new(y + r * a.cos(), h + r * a.sin()));
            }
        }
        // hull, walked with the hand on the wall
        let mut at_ = pts.iter().copied().min_by(|a, b| a.x.total_cmp(&b.x)).unwrap_or_default();
        let first = at_;
        let mut hull = vec![];
        for _ in 0..200 {
            hull.push(at_);
            let mut next = pts[0];
            for p in &pts {
                if next == at_ || (next - at_).perp_dot(*p - at_) < 0.0 {
                    next = *p;
                }
            }
            at_ = next;
            if at_ == first {
                break;
            }
        }
        let l: Vec<Vec3> = hull.iter().map(|p| o(u, p.x, p.y)).collect();
        Mesh::sweep(&resample(&l, 160), &ellipse(0.0065, 0.004, 8), true, true, |_| Vec3::Z, |_| 1.0)
    };
    b.inner("belts", belt(&[(0.0, 0.44, 0.085), (0.235, 0.56, 0.045), (0.26, 0.36, 0.065)], -0.385).with(&belt(&[(0.0, 0.44, 0.085), (-0.255, 0.60, 0.080)], -0.400)), Finish::Rubber, 0.6, "engine");
    let mut fan = turned(at(-0.44, 0.0, 0.565) + by, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.055], [0.06, 0.060], [0.09, 0.03], [0.09, 0.0]], 28);
    for i in 0..5 {
        fan.add(&Mesh::grid(8, 6, |a, t| Vec3::new((t - 0.5) * 0.10, 0.05 + 0.175 * a, (t - 0.5) * 0.05)).thick(0.0018).turned(Quat::from_rotation_z(i as f32 * TAU / 5.0)).moved(at(-0.455, 0.0, 0.565) + by));
    }
    b.inner("fan", fan, Finish::Steel, 3.4, "engine");
}
