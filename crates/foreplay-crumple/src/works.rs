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

/// Sewn upholstery laid over a line seen from the side: a cushion drawn from its front edge back, or
/// a backrest from the bottom up.
pub(crate) struct Pad<'a> {
    /// `x` and `z` of the line.
    pub line: &'a [[f32; 2]],
    /// Half the width, `h` along the line.
    pub half: &'a dyn Fn(f32) -> f32,
    /// Radius of the side edges, and how far the sides go on down.
    pub roll: f32,
    pub skirt: f32,
    /// Seams as distance from the middle and place along the line; both sides get them.
    pub seams: &'a [Vec<Vec2>],
    /// How far it stands out there, besides the padding between the seams.
    pub shape: &'a dyn Fn(f32, f32) -> f32,
}

impl Pad<'_> {
    fn sewn(&self, p: Vec2) -> f32 {
        self.seams.iter().flat_map(|s| s.windows(2)).map(|w| {
            let d = w[1] - w[0];
            p.distance(w[0] + d * ((p - w[0]).dot(d) / d.length_squared()).clamp(0.0, 1.0))
        }).fold(1.0, f32::min)
    }

    pub(crate) fn mesh(&self, along: usize, across: usize, place: impl Fn(f32, f32, f32) -> Vec3) -> Mesh {
        let k = Curve::new(self.line);
        Mesh::grid(along, across, |s, t| {
            let h = k.len() * s;
            let ([x, z], [a, b], [e, f]) = (k.at(h), k.at((h - 0.004).max(0.0)), k.at((h + 0.004).min(k.len())));
            let n = Vec2::new(b - f, e - a).normalize_or_zero();
            // closer together where the edge turns; past it, straight down the side
            let w = (2.0 * t - 1.0) * 1.12;
            let half = (self.half)(h);
            let u = w.clamp(-1.0, 1.0);
            let y = half * u * (1.5 - 0.5 * u * u);
            let edge = ((y.abs() - half + self.roll) / self.roll).clamp(0.0, 1.0);
            let down = self.roll * (1.0 - (1.0 - edge * edge).sqrt()) + self.skirt * (w.abs() - 1.0).max(0.0) / 0.12;
            let d = self.sewn(Vec2::new(y.abs(), h));
            // the leather is drawn into a seam and swells away from it
            let puff = -0.0125 * (-(d * d + 2.0e-5).sqrt() / 0.013).exp();
            let out = (puff + (self.shape)(y.abs(), h)) * (1.0 - edge * edge) - down;
            place(x + n.x * out, y, z + n.y * out)
        })
    }
}

/// A headrest: a soft pillow with a seam near each end, leaning back by `lean`.
pub(crate) fn pillow(mid: Vec3, half: [f32; 3], lean: f32) -> Mesh {
    let q = Quat::from_rotation_x(-lean);
    Mesh::grid(72, 64, |s, t| {
        let w = (2.0 * s - 1.0) * (1.5 - 0.5 * (2.0 * s - 1.0).powi(2));
        let (b, a) = (t * TAU).sin_cos();
        let end = (1.0 - w.abs().powi(9)).max(0.0).powf(0.42);
        let seam = 1.0 - 0.035 * (-((w.abs() - 0.80) / 0.022).powi(2)).exp();
        let k = |v: f32| v.signum() * v.abs().powf(0.72);
        // flatter behind than in front, which is where the head goes
        let deep = if a > 0.0 { half[2] } else { half[2] * 0.72 };
        mid + q * Vec3::new(half[0] * w, half[1] * k(b) * end * seam, deep * k(a) * end * seam)
    })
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

/// The outer ring of a 14-inch road wheel: lips, bead seats and the well between them.
fn rim_barrel() -> Mesh {
    let l: Vec<Vec2> = [
        [0.0920, 0.1910], [0.0950, 0.1935], [0.0940, 0.1965], [0.0905, 0.1970], [0.0875, 0.1945], [0.0855, 0.1870], [0.0810, 0.1812], [0.0600, 0.1790], [0.0480, 0.1720], [0.0400, 0.1600], [0.0200, 0.1580],
        [-0.0300, 0.1580], [-0.0420, 0.1700], [-0.0560, 0.1790], [-0.0810, 0.1812], [-0.0855, 0.1870], [-0.0875, 0.1945], [-0.0905, 0.1970], [-0.0950, 0.1955], [-0.0940, 0.1920],
        [-0.0820, 0.1780], [-0.0570, 0.1755], [-0.0440, 0.1670], [-0.0310, 0.1545], [0.0200, 0.1545], [0.0420, 0.1565], [0.0520, 0.1660], [0.0640, 0.1730], [0.0820, 0.1790], [0.0920, 0.1910],
    ].map(Vec2::from).to_vec();
    Mesh::lathe(&l, 140)
}

/// A wheel of `n` broad flat spokes that run out to the lip, with sunk nuts and a plain cap.
/// `half` is a spoke's half width near hub and rim, `face` its outer line at hub and rim (out from the hub).
pub(crate) fn flat_spokes(n: usize, half: [f32; 2], face: [f32; 2], grow: f32) -> (Mesh, Mesh) {
    let (r0, r1) = (0.040, 0.1835);
    let out = |r: f32| face[0] + (face[1] - face[0]) * ((r - r0) / (r1 - r0)).powf(1.6);
    // one spoke: a flat face, sides that fall back at a slant, open ends inside hub and rim
    let section = [[-0.62f32, 1.0f32], [0.62, 1.0], [0.86, 0.965], [0.97, 0.86], [1.12, 0.40], [1.16, 0.0], [-1.16, 0.0], [-1.12, 0.40], [-0.97, 0.86], [-0.86, 0.965]];
    let spoke = Mesh::grid(36, section.len(), |a, t| {
        let r = r0 + (r1 - r0) * a;
        let [w, d] = section[(t * section.len() as f32).round() as usize % section.len()];
        // they widen into each other at the hub, and a little at the rim
        let wide = half[0] + (half[1] - half[0]) * ((r - 0.06) / 0.12).clamp(0.0, 1.0) + 0.013 * ease(0.092, 0.058, r) + 0.007 * ease(0.160, 0.184, r);
        let deep = 0.040 - 0.012 * (r - r0) / (r1 - r0);
        Vec3::new(out(r) - deep * (1.0 - d), r, w * wide)
    }).weld(1e-6);
    let mut wheel = rim_barrel();
    for i in 0..n {
        wheel.add(&spoke.clone().turned(Quat::from_rotation_x(TAU * i as f32 / n as f32)));
    }
    let hub = face[0] + 0.0012;
    // the hub's flat face, dished round each nut
    wheel.add(&Mesh::grid(34, 150, |a, t| {
        let (r, (s, k)) = (0.074 * a, (t * TAU).sin_cos());
        let near = (0..5).map(|i| { let (q, c) = ((i as f32 + 0.5) / 5.0 * TAU).sin_cos(); Vec2::new(r * k - 0.049 * c, r * s - 0.049 * q).length() }).fold(1.0, f32::min);
        Vec3::new(hub - 0.013 * ease(0.0155, 0.0105, near) - 0.018 * ease(0.066, 0.074, r), r * k, r * s)
    }).weld(1e-6));
    let mut nuts = turned(Vec3::X * hub, Vec3::X, &[[-0.002, 0.030], [0.004, 0.029], [0.0065, 0.024], [0.0075, 0.0]], 48);
    for i in 0..5 {
        let (s, k) = ((i as f32 + 0.5) / 5.0 * TAU).sin_cos();
        nuts.add(&turned(Vec3::new(hub - 0.014, 0.049 * k, 0.049 * s), Vec3::X, &[[0.0, 0.0095], [0.009, 0.0092], [0.013, 0.0060], [0.0140, 0.0]], 6));
    }
    let size = |m: Mesh| m.map(|p| Vec3::new(p.x, p.y * grow, p.z * grow));
    (size(wheel), size(nuts))
}

/// `n` fat spokes cast in one with the rim, and the nuts with their cap. A spoke's half width runs
/// from `half[0]` at the hub to `half[1]` at the rim; `face` is its outer line, (out, radius) from
/// the hub; `grow` scales the lot from the 14-inch wheel these numbers are for.
pub(crate) fn cast_wheel(n: usize, half: [f32; 2], face: &Curve<2>, grow: f32) -> (Mesh, Mesh) {
    let step = TAU / n as f32;
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let barrel = rim_barrel();
    // windows between the spokes: wide at the rim, blunt at the hub
    let hole = |r: f32, t: f32| {
        let a = ((t / step).rem_euclid(1.0) - 0.5) * step;
        let q = Vec2::new(r * a.sin(), r * a.cos());
        let spoke = |s: f32| {
            // distance to the spoke's own middle line, less its half width
            let e = Vec2::from_angle(PI * 0.5 - s * step * 0.5);
            (q.perp_dot(e)).abs() - (half[0] - (half[0] - half[1]) * ease(0.06, 0.150, r))
        };
        let inside = spoke(1.0).min(spoke(-1.0)).min(q.length() - 0.0700).min(0.1500 - q.length());
        -inside.clamp(-0.05, 0.012)
    };
    let star = Mesh::grid(90, 520, |a, t| {
        let [x, r] = face.at(face.len() * (0.06 + 0.94 * a));
        let d = hole(r, t * TAU);
        let (s, k) = (t * TAU).sin_cos();
        // soft edges, and a shallow dish down each spoke
        Vec3::new(x - 0.0090 * (1.0 - ease(-0.002, 0.012, d)) - 0.0035 * ease(0.014, 0.034, d) * ease(0.055, 0.08, r) * ease(0.150, 0.13, r), r * k, r * s)
    }).weld(1e-6);
    let star = star.drop(|p| hole(p.y.hypot(p.z), p.z.atan2(p.y))).hem(0.003, 0.026, |p| (0.06..0.155).contains(&p.y.hypot(p.z)));
    let mut nuts = Mesh::lathe(&v(&[[0.024, 0.0300], [0.036, 0.0295], [0.040, 0.0270], [0.041, 0.0]]), 48);
    for i in 0..5 {
        let (s, k) = ((i as f32 + 0.5) / 5.0 * TAU).sin_cos();
        nuts.add(&turned(Vec3::new(0.030, 0.054 * k, 0.054 * s), Vec3::X, &[[0.0, 0.0115], [0.016, 0.0110], [0.022, 0.0080], [0.024, 0.0]], 6));
    }
    let size = |m: Mesh| m.map(|p| Vec3::new(p.x, p.y * grow, p.z * grow));
    (size(barrel.with(&star)), size(nuts))
}

/// A body drawn as half sections along its length. Each row holds: x, then height in the middle,
/// the crest over the wheel (y, z), the widest point (y, z) and the lower edge (y, z).
pub(crate) struct Loft {
    lines: Curve<8>,
    /// How the panel falls (or climbs) from the middle, 0, to the crest, 1.
    over: fn(f32) -> f32,
    /// How late the side tucks under below its widest line.
    tuck: f32,
}

impl Loft {
    pub fn new(rows: &[[f32; 8]], over: fn(f32) -> f32, tuck: f32, steep: f32) -> Self {
        let mut knots = vec![0.0f32];
        for w in rows.windows(2) {
            knots.push(knots[knots.len() - 1] + (w[1][0] - w[0][0]) + steep * (w[1][4] - w[0][4]).abs().max((w[1][1] - w[0][1]).abs()));
        }
        Self { lines: Curve::at_knots(knots, rows.to_vec()), over, tuck }
    }

    /// Half of one section: from the middle, over the crest, down the side, under the edge.
    pub fn section(&self, l: [f32; 8]) -> Curve<2> {
        let [_, hc, yc, crest, ym, hm, ys, hs] = l;
        let mut k = vec![];
        for a in [0.0f32, 0.3, 0.62, 0.84] {
            k.push([yc * a, hc + (crest - hc) * (self.over)(a)]);
        }
        for a in [0.0f32, 0.3, 0.58, 0.82] {
            let (s, c) = (a * PI * 0.5).sin_cos();
            k.push([yc + (ym - yc) * s.max(0.0).powf(0.95), hm + (crest - hm) * c.max(0.0).powf(0.95)]);
        }
        for a in [0.0f32, 0.3, 0.65, 1.0] {
            k.push([ym - (ym - ys) * a.powf(self.tuck), hm - (hm - hs) * a]);
        }
        k.push([ys - 0.018, hs - 0.010]);
        k.push([ys - 0.040, hs - 0.014]);
        Curve::new(&k)
    }

    /// The row at `x`.
    pub fn slice(&self, x: f32) -> [f32; 8] {
        let (mut a, mut b) = (0.0, self.lines.len());
        for _ in 0..36 {
            let m = (a + b) * 0.5;
            if self.lines.at(m)[0] < x { a = m } else { b = m }
        }
        self.lines.at(a)
    }

    /// Height of the skin at a place seen from above.
    pub fn top(&self, x: f32, y: f32) -> f32 {
        let k = self.section(self.slice(x));
        let (mut a, mut b) = (0.0, k.len() * 0.62);
        for _ in 0..36 {
            let m = (a + b) * 0.5;
            if k.at(m)[0] < y.abs() { a = m } else { b = m }
        }
        k.at(a)[1]
    }

    /// How far out the skin stands at a place seen from the side.
    pub fn side(&self, x: f32, z: f32) -> f32 {
        let l = self.slice(x);
        let k = self.section(l);
        let (mut a, mut b) = (l[2] * 1.02, k.len());
        for _ in 0..36 {
            let m = (a + b) * 0.5;
            if k.at(m)[1] > z { a = m } else { b = m }
        }
        k.at(a)[0]
    }

    /// The left half in cells of `cell`, each point put in place by `f(x, y, z)`.
    pub fn half(&self, cell: f32, across: usize, f: impl Fn(f32, f32, f32) -> Vec3) -> Mesh {
        let nu = (self.lines.len() / cell) as usize;
        let rows: Vec<(f32, Curve<2>)> = (0..=nu).map(|i| {
            let l = self.lines.at(self.lines.len() * i as f32 / nu as f32);
            (l[0], self.section(l))
        }).collect();
        Mesh::grid(nu, across, |a, b| {
            let (x, k) = &rows[(a * nu as f32).round() as usize];
            let [y, z] = k.at(k.len() * b);
            f(*x, if b == 0.0 { 0.0 } else { y.max(0.0) }, z)
        })
    }
}

/// A body with everything under one roof, as one signed distance and the box it is cast from:
/// where its nose and tail stand (behind the front axle), half its width, and its lowest and
/// highest line.
#[derive(Clone, Copy)]
pub(crate) struct Hull {
    pub skin: fn(Vec3) -> f32,
    pub nose: f32,
    pub tail: f32,
    pub wide: f32,
    pub low: f32,
    pub high: f32,
}

impl Hull {
    /// From the heart of the body toward `aim`, to the skin.
    fn hit(&self, aim: Vec3) -> Vec3 {
        let o = at((-aim.z).clamp(self.nose + self.wide, self.tail - 0.75 * self.wide), 0.0, aim.y.min(self.high - 0.62));
        let d = aim - o;
        let (mut a, mut b) = (0.1, 1.8);
        for _ in 0..30 {
            let m = (a + b) * 0.5;
            if (self.skin)(o + d * m) < 0.0 { a = m } else { b = m }
        }
        o + d * a
    }

    /// The left half, walked round from nose to tail in steps of `cell`, each strip running from
    /// the middle of the roof down to the lower edge. `press` stands the metal off its plain shape.
    pub fn half(&self, cell: f32, press: impl Fn(Vec3) -> f32) -> Mesh {
        let round: Vec<Vec2> = {
            let k = [Vec2::new(self.nose, 0.0), Vec2::new(self.nose, self.wide), Vec2::new(self.tail, self.wide), Vec2::new(self.tail, 0.0)];
            let mut v = vec![];
            for w in k.windows(2) {
                let n = (w[0].distance(w[1]) / cell) as usize;
                v.extend((0..n).map(|i| w[0].lerp(w[1], i as f32 / n as f32)));
            }
            v.push(k[3]);
            v
        };
        let (over, down) = ((self.wide / (cell * 1.4)) as usize, ((self.high - self.low) / cell) as usize);
        let n = round.len() - 1;
        Mesh::grid(n, over + down, |a, b| {
            let q = round[(a * n as f32).round() as usize];
            let j = (b * (over + down) as f32).round() as usize;
            let aim = if j < over {
                let ridge = Vec2::new(q.x.clamp(self.nose + self.wide, self.tail - 0.75 * self.wide), 0.0);
                let p = ridge.lerp(q, j as f32 / over as f32);
                at(p.x, p.y, self.high)
            } else {
                at(q.x, q.y, self.high - (self.high - self.low) * (j - over) as f32 / down as f32)
            };
            let mut p = self.hit(aim);
            if q.y == 0.0 {
                p.x = 0.0;
            }
            let o = press(p);
            if o != 0.0 {
                let e = 1e-3;
                let g = Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| (self.skin)(p + a * e) - (self.skin)(p - a * e)));
                p += g.normalize_or_zero() * o * if q.y == 0.0 { Vec3::new(0.0, 1.0, 1.0) } else { Vec3::ONE };
            }
            p
        })
    }

    /// The skin straight ahead of (or, with `tail`, behind) a place given by its height and
    /// distance from the middle.
    pub fn end(&self, y: f32, h: f32, tail: bool) -> Vec3 {
        let (mut a, mut b) = if tail { (self.tail - 0.6, self.tail + 0.4) } else { (self.nose + 0.9, self.nose - 0.4) };
        for _ in 0..34 {
            let m = (a + b) * 0.5;
            if (self.skin)(at(m, y, h)) < 0.0 { a = m } else { b = m }
        }
        at(a, y, h)
    }

    /// The skin beside a place `u` behind the front axle and `h` high.
    pub fn side(&self, u: f32, h: f32) -> Vec3 {
        let (mut a, mut b) = (0.0, self.wide + 0.4);
        for _ in 0..34 {
            let m = (a + b) * 0.5;
            if (self.skin)(at(u, m, h)) < 0.0 { a = m } else { b = m }
        }
        at(u, a, h)
    }

    /// Which way the skin faces.
    pub fn out(&self, p: Vec3) -> Vec3 {
        let e = 2e-3;
        Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| (self.skin)(p + a * e) - (self.skin)(p - a * e))).normalize_or(Vec3::Y)
    }
}

/// The longest open edge of a sheet, in `n` even steps.
pub(crate) fn rim_of(m: &Mesh, n: usize) -> Vec<Vec3> {
    let l = m.loops().into_iter().max_by_key(|l| l.0.len()).map(|l| l.0.iter().map(|&i| m.points[i as usize]).collect::<Vec<_>>()).unwrap_or_default();
    resample(&l, n)
}

/// A round bead along a line, `a` across and `b` tall.
pub(crate) fn bead(l: &[Vec3], a: f32, b: f32, shut: bool) -> Mesh {
    Mesh::sweep(l, &ellipse(a, b, 10), true, shut, |_| Vec3::Y, |_| 1.0)
}

/// A pressed steel wheel: the rim and dished disc with `slots` near its edge, and a domed cap.
/// `r` is where the tyre's bead sits, `half` half the width between the flanges.
pub(crate) fn steel_wheel(r: f32, half: f32, slots: usize, slot: [f32; 2], bolts: usize) -> (Mesh, Mesh) {
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::new(p[0] * half, r + p[1])).collect::<Vec<_>>();
    let barrel = Mesh::lathe(&v(&[
        [1.00, 0.0095], [1.04, 0.0125], [1.03, 0.0155], [0.98, 0.0165], [0.93, 0.0130], [0.90, 0.0050], [0.85, -0.0020], [0.58, -0.0045], [0.48, -0.0110], [0.40, -0.0260], [0.28, -0.0300],
        [-0.36, -0.0300], [-0.50, -0.0130], [-0.64, -0.0045], [-0.90, -0.0020], [-0.93, 0.0060], [-0.96, 0.0140], [-1.00, 0.0165], [-1.04, 0.0145], [-1.03, 0.0105],
        [-0.92, -0.0050], [-0.66, -0.0075], [-0.52, -0.0160], [-0.38, -0.0330], [0.28, -0.0330], [0.44, -0.0290], [0.52, -0.0150], [0.62, -0.0080], [0.90, -0.0050], [1.00, 0.0095],
    ]), 110);
    let k = r / 0.190;
    let face = Curve::new(&[[0.010, 0.1605 * k], [0.022, 0.1540 * k], [0.034, 0.1380 * k], [0.038, 0.1200 * k], [0.032, 0.1040 * k], [0.018, 0.0940 * k], [0.014, 0.0800 * k], [0.014, 0.0300]]);
    let disc = Mesh::grid(56, 300, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, q * c, q * s)
    }).weld(1e-6).drop(|p| {
        let a = ((p.z.atan2(p.y) / (TAU / slots as f32)).rem_euclid(1.0) - 0.5) * TAU / slots as f32;
        let q = p.y.hypot(p.z);
        crate::shape::rounded(Vec2::new(a * q, q - 0.1400 * k), Vec2::new(slot[0], slot[1]), slot[1].min(slot[0]) * 0.95)
    }).hem(0.0025, 0.004, |p| (0.10 * k..0.1595 * k).contains(&p.y.hypot(p.z)));
    let mut nuts = Mesh::default();
    for i in 0..bolts {
        let (s, c) = (i as f32 / bolts as f32 * TAU).sin_cos();
        nuts.add(&turned(Vec3::new(0.012, 0.084 * k * c, 0.084 * k * s), Vec3::X, &[[0.0, 0.0115], [0.012, 0.0105], [0.016, 0.005], [0.0165, 0.0]], 6));
    }
    let dome = Mesh::lathe(&[[0.0300, 0.1080 * k], [0.0345, 0.1085 * k], [0.0385, 0.1055 * k], [0.0400, 0.1000 * k], [0.0405, 0.0900 * k], [0.0460, 0.0830 * k], [0.0580, 0.0700 * k], [0.0680, 0.0500 * k], [0.0740, 0.0250 * k], [0.0755, 0.0]].map(Vec2::from), 80);
    (barrel.with(&disc).with(&nuts), dome)
}

/// A smooth line through a short table, quick enough to ask for millions of times.
pub(crate) fn glide(k: &[[f32; 2]], x: f32) -> f32 {
    let n = k.len();
    if x <= k[0][0] {
        return k[0][1];
    }
    if x >= k[n - 1][0] {
        return k[n - 1][1];
    }
    let i = (1..n - 1).find(|&i| k[i][0] > x).unwrap_or(n - 1);
    let (a, b) = (k[i - 1], k[i]);
    let h = b[0] - a[0];
    let slope = |j: usize| if j == 0 || j == n - 1 {
        let j = j.clamp(1, n - 1);
        (k[j][1] - k[j - 1][1]) / (k[j][0] - k[j - 1][0])
    } else {
        (k[j + 1][1] - k[j - 1][1]) / (k[j + 1][0] - k[j - 1][0])
    };
    let t = (x - a[0]) / h;
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * a[1] + (t3 - 2.0 * t2 + t) * h * slope(i - 1) + (3.0 * t2 - 2.0 * t3) * b[1] + (t3 - t2) * h * slope(i)
}

/// A badge: a star of seven points woven from seven bars, in a ring. It faces `z`, one point up.
pub(crate) fn seven_star(radius: f32) -> Mesh {
    let (bar, step) = (0.062 * radius, TAU / 7.0);
    let ring: Vec<Vec3> = (0..84).map(|i| radius * Vec3::new((i as f32 / 84.0 * TAU).cos(), (i as f32 / 84.0 * TAU).sin(), 0.0)).collect();
    let mut m = Mesh::sweep(&ring, &ellipse(1.15 * bar, 1.7 * bar, 14), true, true, |_| Vec3::Z, |_| 1.0);
    // each bar joins a point to the third one on and crosses four others, over and under in turn
    let (off, half) = (radius * (1.5 * step).cos(), radius * (1.5 * step).sin());
    let (near, far) = (off * (0.5 * step).tan(), off * step.tan());
    let weave = |s: f32| {
        if s < near { (0.5 * PI * s / near).sin() } else if s < far { 1.0 - 2.0 * ease(near, far, s) } else { ease(far, half, s) - 1.0 }
    };
    for i in 0..7 {
        let q = Quat::from_rotation_z(i as f32 * step);
        let line: Vec<Vec3> = (0..=64)
            .map(|k| {
                let s = half * (k as f32 / 32.0 - 1.0);
                q * Vec3::new(s, -off, 0.6 * bar * weave(s.abs()) * s.signum())
            })
            .collect();
        m.add(&Mesh::sweep(&line, &ellipse(1.05 * bar, 0.95 * bar, 12), true, false, |_| Vec3::Z, |_| 1.0));
    }
    m
}
