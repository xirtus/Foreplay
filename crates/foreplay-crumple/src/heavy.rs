// SPDX-License-Identifier: MPL-2.0
//! What heavy vehicles share: axles on leaf springs with twin wheels behind, a diesel six, lamps
//! and beacons, handrails, tread plate, lettering, and gear that can be set to a place between
//! stowed and at work.

use crate::kit::{Bench, Finish, Piece, Tyre, at, blob, boxed, bullet, ellipse, metal, ring_for, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, rounded};
use crate::vehicle::Matter;
use crate::works::Hull;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// A vehicle with gear that moves, and how to make it with that gear anywhere from 0, stowed, to
/// 1, at work.
pub type Gear = (&'static str, fn(f32) -> (Vec<Piece>, Vec<Fix>));

pub(crate) fn mild() -> Matter { metal(1.9e8, 3.2e8, 0.75) }
/// Frame steel.
pub(crate) fn frame() -> Matter { metal(3.6e8, 5.2e8, 0.45) }
pub(crate) fn hot() -> Matter { metal(2.5e8, 4.0e8, 0.55) }
/// Aluminium sheet and extrusions.
pub(crate) fn light() -> Matter { Matter { density: 2700.0, young: 7.0e10, poisson: 0.33, ..metal(1.5e8, 2.4e8, 0.22) } }
/// Glass fibre in resin: stiff for its weight, and it cracks.
pub(crate) fn fibre() -> Matter { Matter { density: 1700.0, young: 1.2e10, poisson: 0.3, ..metal(9.0e7, 1.2e8, 0.05) } }

/// Lines given as plain numbers, put in place.
pub(crate) fn line(c: fn(f32, f32, f32) -> Vec3, k: &[[f32; 3]]) -> Vec<Vec3> {
    k.iter().map(|p| c(p[0], p[1], p[2])).collect()
}

/// A bent tube through a few points.
pub(crate) fn pipe(k: &[Vec3], r: f32) -> Mesh {
    Mesh::tube(&path(k, (r * 1.2).max(0.006)), r, 14)
}

/// Straight runs with rounded corners, `bend` the length each corner takes up.
pub(crate) fn elbow(k: &[Vec3], r: f32, bend: f32) -> Mesh {
    let mut l = vec![k[0]];
    for w in k.windows(3) {
        let (a, b) = (w[1] + (w[0] - w[1]).clamp_length_max(bend), w[1] + (w[2] - w[1]).clamp_length_max(bend));
        l.extend((0..=8).map(|i| { let t = i as f32 / 8.0; a.lerp(w[1], t).lerp(w[1].lerp(b, t), t) }));
    }
    l.push(k[k.len() - 1]);
    Mesh::tube(&l, r, 14)
}

/// A handrail from `a` to `b`, standing off by `out`, with a foot at each end.
pub(crate) fn handrail(a: Vec3, b: Vec3, out: Vec3, r: f32) -> Mesh {
    let d = (b - a).normalize();
    let foot = |p: Vec3| turned(p, out, &[[0.0, 0.0], [0.0, r * 2.2], [0.006, r * 2.1], [0.012, r * 1.3], [0.013, 0.0]], 20);
    elbow(&[a, a + out, b + out, b], r, out.length().min(a.distance(b) * 0.3) * 0.7).with(&foot(a)).with(&foot(b)).moved(d * 0.0)
}

/// A square flap or box with round corners, on two axes; negative inside.
pub(crate) fn square(a: f32, b: f32, lo: [f32; 2], hi: [f32; 2], round: f32) -> f32 {
    rounded(Vec2::new(a - 0.5 * (lo[0] + hi[0]), b - 0.5 * (lo[1] + hi[1])), Vec2::new(0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])), round)
}

/// Plate with raised bars, each set across its neighbours. `f` puts metres along and across in place.
pub(crate) fn tread_plate(long: f32, wide: f32, f: impl Fn(f32, f32) -> Vec3) -> Mesh {
    let cell = 0.0075;
    let m = Mesh::grid((long / cell) as usize, (wide / cell) as usize, |a, b| f(a * long, b * wide));
    let n = m.normals();
    let (rows, cols) = ((long / cell) as usize + 1, (wide / cell) as usize + 1);
    let mut m = m;
    if m.points.len() == rows * cols {
        for i in 0..m.points.len() {
            let (a, b) = ((i / cols) as f32 * cell, (i % cols) as f32 * cell);
            let (u, v) = (a / 0.045, b / 0.045);
            let (p, q) = ((u.fract() - 0.5) * 0.045, (v.fract() - 0.5) * 0.045);
            let (p, q) = if (u.floor() + v.floor()).rem_euclid(2.0) < 1.0 { (p + q, p - q) } else { (p - q, p + q) };
            m.points[i] += n[i] * 0.0022 * (1.0 - ease(0.6, 1.1, (p / 0.026).powi(2) + (q / 0.0085).powi(2)));
        }
    }
    m
}

/// A pressed ten-stud truck wheel and its hub. With `s` = 1 the disc stands out, as on a steered
/// wheel; with -1 it lies deep, as on the outer of two.
pub(crate) fn disc_wheel(r: f32, half: f32, s: f32, holes: usize, nuts: usize) -> (Mesh, Mesh) {
    let rim: Vec<Vec2> = [
        [1.00, 0.013], [1.05, 0.019], [1.03, 0.024], [0.98, 0.024], [0.92, 0.012], [0.88, 0.002], [0.80, -0.003], [0.55, -0.012], [0.42, -0.030], [0.25, -0.036],
        [-0.30, -0.036], [-0.45, -0.018], [-0.60, -0.006], [-0.86, 0.000], [-0.92, 0.012], [-0.98, 0.024], [-1.03, 0.024], [-1.05, 0.018],
        [-0.93, -0.008], [-0.62, -0.013], [-0.46, -0.025], [-0.32, -0.043], [0.25, -0.043], [0.44, -0.037], [0.58, -0.019], [0.82, -0.010], [0.93, -0.003], [1.00, 0.013],
    ].iter().map(|p: &[f32; 2]| Vec2::new(p[0] * half, r + p[1])).collect();
    let k = r - 0.036;
    let face = Curve::new(&[[0.10 * half, 0.995 * k], [0.24 * half, 0.940 * k], [0.46 * half, 0.830 * k], [0.64 * half, 0.720 * k], [0.72 * half, 0.640 * k], [0.72 * half, 0.560 * k], [0.72 * half, 0.250 * k]]);
    let disc = Mesh::grid(48, 220, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (n, c) = (t * TAU).sin_cos();
        Vec3::new(x * s, q * c, q * n)
    });
    let disc = if s > 0.0 { disc } else { disc.flipped() }.weld(1e-6).drop(|p| {
        let step = TAU / holes as f32;
        let a = ((p.z.atan2(p.y) / step).rem_euclid(1.0) - 0.5) * step;
        let q = p.y.hypot(p.z);
        Vec2::new(a * q / 1.35, q - 0.790 * k).length() - 0.098 * k
    }).hem(0.003, 0.005, |p| (0.62 * k..0.92 * k).contains(&p.y.hypot(p.z)));
    let on = 0.72 * half * s;
    let mut hub = if s > 0.0 {
        turned(Vec3::X * on, Vec3::X, &[[0.0, 0.33 * k], [0.022, 0.33 * k], [0.030, 0.27 * k], [0.085, 0.25 * k], [0.092, 0.20 * k], [0.104, 0.19 * k], [0.110, 0.0]], 48)
    } else {
        turned(Vec3::X * on, Vec3::X, &[[0.0, 0.36 * k], [0.030, 0.35 * k], [0.036, 0.30 * k], [1.25 * half, 0.28 * k], [1.26 * half, 0.36 * k], [1.36 * half, 0.36 * k], [1.38 * half, 0.22 * k], [1.44 * half, 0.0]], 48)
    };
    for i in 0..nuts {
        let (n, c) = (i as f32 / nuts as f32 * TAU).sin_cos();
        let q = Vec2::new(c, n) * 0.47 * k;
        hub.add(&turned(Vec3::new(on, q.x, q.y), Vec3::X, &[[0.0, 0.018], [0.004, 0.018], [0.005, 0.0150], [0.026, 0.0145], [0.030, 0.008], [0.044, 0.008], [0.046, 0.0]], 6));
        if s < 0.0 && i % 2 == 0 {
            hub.add(&turned(Vec3::new(on + 1.36 * half, q.x * 0.62, q.y * 0.62), Vec3::X, &[[0.0, 0.010], [0.012, 0.009], [0.014, 0.0]], 6));
        }
    }
    (Mesh::lathe(&rim, 120).with(&disc), hub)
}

/// Pads of spring steel in a stack, arched, from the eye ahead to the eye behind.
pub(crate) fn leaves(mid: Vec3, half: f32, wide: f32, n: usize, arch: f32) -> Mesh {
    let mut m = Mesh::default();
    for i in 0..n {
        let part = half * (1.0 - 0.75 * i as f32 / n as f32);
        let l: Vec<Vec3> = (0..=24).map(|k| {
            let d = part * (k as f32 / 12.0 - 1.0);
            mid + Vec3::new(0.0, -0.0125 * i as f32 + arch * (d / half).powi(2), d)
        }).collect();
        m.add(&Mesh::sweep(&l, &[[-wide, -0.0055], [wide, -0.0055], [wide, 0.0055], [-wide, 0.0055]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    for d in [-half, half] {
        m.add(&rod(mid + Vec3::new(-wide * 1.15, arch, d), mid + Vec3::new(wide * 1.15, arch, d), 0.024));
    }
    m
}

/// Two axles, their springs, brakes and six wheels.
#[derive(Clone, Copy)]
pub(crate) struct Gang {
    pub tyre: Tyre,
    /// How far the rear axle stands behind the front one.
    pub base: f32,
    pub track: f32,
    /// Between the middles of the outer rear tyres.
    pub rear_track: f32,
    /// Between the two tyres of a pair.
    pub twin: f32,
    /// Half the distance between the springs, front and rear.
    pub springs: [f32; 2],
    /// Half the length of the springs.
    pub long: [f32; 2],
    /// The weights of everything here against those of a ten-tonner.
    pub kg: f32,
    pub rim: Finish,
    pub hub: Finish,
    /// Hand holes, nuts.
    pub holes: [usize; 2],
    /// Which end of the rear axle the shaft comes from: 1 from ahead, -1 from an engine behind.
    pub drive: f32,
}

impl Gang {
    pub fn put(&self, b: &mut Bench) {
        let Self { tyre, base, track, rear_track, twin, springs, long, kg, .. } = *self;
        let (f, k) = (at(0.0, 0.0, tyre.hub), at(base, 0.0, tyre.hub));
        let z = tyre.r / 0.50;
        b.stage = 1;
        // a forged beam, dropped between the springs
        let half = track * 0.5 - 0.17 * z;
        let drop = -0.075 * z;
        let ibeam = [[-0.045, -0.045], [0.045, -0.045], [0.045, -0.030], [0.012, -0.022], [0.012, 0.022], [0.045, 0.030], [0.045, 0.045], [-0.045, 0.045], [-0.045, 0.030], [-0.012, 0.022], [-0.012, -0.022], [-0.045, -0.030]].map(|p: [f32; 2]| Vec2::from(p) * z);
        let l = path(&[f - Vec3::X * half, f + Vec3::new(-half + 0.10, drop, 0.0), f + Vec3::new(-0.2, drop, 0.0), f + Vec3::new(0.2, drop, 0.0), f + Vec3::new(half - 0.10, drop, 0.0), f + Vec3::X * half], 0.03);
        b.lump("front axle", Mesh::sweep(&l, &ibeam, true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 88.0 * kg, "front axle");
        b.lump("front leaf spring ~", leaves(f + Vec3::new(springs[0], drop + 0.045 * z + 0.075, 0.0), long[0], 0.038 * z, 5, 0.085), Finish::Iron, 34.0 * kg, "front axle");
        let end = f + Vec3::X * half;
        b.inner("steering knuckle ~", rod(end - Vec3::Y * 0.12 * z, end + Vec3::Y * 0.12 * z, 0.032 * z).with(&rod(end - Vec3::X * 0.03, end + Vec3::X * 0.15 * z, 0.045 * z)).with(&pipe(&[end - Vec3::Y * 0.08, end + Vec3::new(-0.04, -0.08, -0.12), end + Vec3::new(-0.07, -0.08, -0.20)], 0.018)), Finish::Iron, 22.0 * kg, "front axle");
        b.inner("tie rod", rod(end + Vec3::new(-0.07, -0.08, -0.20), Vec3::new(0.07 - end.x, end.y - 0.08, end.z - 0.20), 0.016), Finish::Iron, 9.0 * kg, "front axle");
        let clamp = |m: Vec3, y: f32, low: f32, high: f32| {
            let mut g = boxed(m + Vec3::new(y, 0.5 * (low + high), 0.0), [0.050 * z, 0.5 * (high - low), 0.085 * z], 0.008);
            for e in [-0.052f32, 0.052] {
                for d in [-0.06f32, 0.06] {
                    g.add(&rod(m + Vec3::new(y + e * z, low - 0.03, d * z), m + Vec3::new(y + e * z, high + 0.10, d * z), 0.010 * z));
                }
            }
            g
        };
        b.inner("front spring clamps ~", clamp(f, springs[0], drop - 0.01, drop + 0.05), Finish::Iron, 6.0 * kg, "front axle");
        let drum = |p: Vec3| turned(p, Vec3::X, &[[0.0, 0.0], [0.0, 0.200 * z], [0.012, 0.212 * z], [0.040, 0.206 * z], [0.120 * z, 0.206 * z], [0.128 * z, 0.190 * z], [0.135 * z, 0.0]], 56);
        b.inner("front brake ~", drum(end + Vec3::X * 0.035), Finish::Iron, 38.0 * kg, "front axle");
        let pot = |p: Vec3, d: Vec3| turned(p, d, &[[0.0, 0.0], [0.0, 0.050], [0.020, 0.075], [0.055, 0.078], [0.060, 0.086], [0.070, 0.086], [0.075, 0.078], [0.110, 0.070], [0.125, 0.0]], 32).map(|q| p + (q - p) * z).with(&rod(p, p - d * 0.14 * z, 0.010 * z));
        b.inner("front brake chamber ~", pot(end + Vec3::new(-0.10, 0.10, -0.17) * z, Vec3::new(-0.5, 0.4, -0.75).normalize()), Finish::Black, 5.0 * kg, "front axle");
        b.inner("front damper ~", rod(f + Vec3::new(springs[0] + 0.07, 0.0, 0.08), f + Vec3::new(springs[0] + 0.06, 0.20, 0.13), 0.034 * z).with(&rod(f + Vec3::new(springs[0] + 0.06, 0.20, 0.13), f + Vec3::new(springs[0] + 0.05, 0.36, 0.17), 0.012 * z)), Finish::Black, 4.0 * kg, "front axle");
        // the driven one: a round casing swelling in the middle, drums at both ends
        let half = rear_track * 0.5 - twin - 0.02;
        let case = Mesh::sweep(&(0..=48).map(|i| k + Vec3::X * half * (i as f32 / 24.0 - 1.0)).collect::<Vec<_>>(), &ellipse(0.075 * z, 0.075 * z, 32), true, false, |_| Vec3::Y, |t| 1.0 + 1.55 * (-((t - 0.5) / 0.115).powi(4)).exp());
        let nose = turned(k + Vec3::Z * 0.12 * self.drive * z, Vec3::Z * self.drive, &[[0.0, 0.0], [0.0, 0.175], [0.03, 0.175], [0.05, 0.145], [0.14, 0.095], [0.22, 0.080], [0.225, 0.060], [0.26, 0.060], [0.265, 0.0]], 40).map(|p| k + (p - k) * Vec3::new(z, z, 1.0));
        b.lump("rear axle", case.with(&nose), Finish::Black, 260.0 * kg, "rear axle");
        b.lump("rear leaf spring ~", leaves(k + Vec3::new(springs[1], 0.165 * z, 0.0), long[1], 0.042 * z, 8, 0.075), Finish::Iron, 58.0 * kg, "rear axle");
        b.inner("rear spring clamps ~", clamp(k, springs[1], 0.05 * z, 0.09 * z), Finish::Iron, 9.0 * kg, "rear axle");
        b.inner("rear brake ~", drum(k + Vec3::X * (half - 0.05)), Finish::Iron, 52.0 * kg, "rear axle");
        b.inner("rear brake chamber ~", pot(k + Vec3::new(half - 0.22, 0.12 * z, 0.17 * z), Vec3::new(-0.3, 0.3, 0.9).normalize()), Finish::Black, 8.0 * kg, "rear axle");
        b.stage = 9;
        let rubber = tyre.mesh();
        let ring = ring_for(&rubber);
        let r = tyre.bead - 0.003;
        let (steer, cap) = disc_wheel(r, tyre.wide * 0.40, 1.0, self.holes[0], self.holes[1]);
        let (deep, shaft) = disc_wheel(r, tyre.wide * 0.40, -1.0, self.holes[0], self.holes[1]);
        let (fw, rw) = (f + Vec3::X * track * 0.5, k + Vec3::X * rear_track * 0.5);
        b.lump("front tyre ~", rubber.clone().moved(fw), Finish::Tyre, 52.0 * kg, "front axle");
        b.inner("front wheel ~", steer.clone().moved(fw), self.rim, 36.0 * kg, "front axle");
        b.inner("front wheel hub ~", cap.moved(fw), self.hub, 14.0 * kg, "front axle");
        b.lump("rear tyre ~", rubber.moved(rw), Finish::Tyre, 52.0 * kg, "rear axle");
        b.inner("rear wheel ~", deep.moved(rw), self.rim, 36.0 * kg, "rear axle");
        b.inner("rear wheel hub ~", shaft.moved(rw), self.hub, 24.0 * kg, "rear axle");
        let iw = rw - Vec3::X * twin;
        b.lump("inner rear tyre ~", ring.moved(iw), Finish::Rubber, 52.0 * kg, "rear axle");
        b.inner("inner rear wheel ~", steer.moved(iw), self.rim, 36.0 * kg, "rear axle");
    }

    /// Spring eyes to the frame.
    pub fn hang(&self, b: &mut Bench, rail: &str) {
        for d in [-1.0f32, 1.0] {
            b.bolt("front leaf spring ~", rail, at(d * self.long[0], self.springs[0], self.tyre.hub + 0.13), 1240.0 * self.kg);
            b.bolt("rear leaf spring ~", rail, at(self.base + d * self.long[1], self.springs[1], self.tyre.hub + 0.24), 240.0 * self.kg);
        }
    }

    /// The hollow over a wheel, negative inside: `u` behind the front axle, `h` above the road.
    pub fn arch(&self, u: f32, h: f32, rear: bool, wide: f32, tall: f32) -> f32 {
        let mid = if rear { self.base } else { 0.0 };
        (((u - mid).abs() / wide).powf(2.5) + ((h - self.tyre.hub).max(0.0) / tall).powf(2.5)).powf(0.4).mul_add(wide, -wide)
    }
}

/// A big in-line diesel, as the lump "engine", its crank through `crank`. Its fan looks along `z`,
/// or backward when `turned` round. `size` 1 is a seven-litre; `kg` is all of it.
pub(crate) fn diesel_six(b: &mut Bench, crank: Vec3, round: bool, size: f32, kg: f32, fan: bool) {
    let q = if round { Quat::from_rotation_y(PI) } else { Quat::IDENTITY };
    let put = |m: Mesh| m.map(|p| crank + q * (p * size));
    let v = Vec3::new;
    let kg = kg / 640.0;
    b.stage = 2;
    // the block shows its six bores in ribs down its side
    let mut block = boxed(v(0.0, 0.17, 0.0), [0.155, 0.235, 0.50], 0.025);
    for i in 0..7 {
        for s in [-1.0f32, 1.0] {
            block.add(&boxed(v(s * 0.158, 0.20, -0.45 + 0.15 * i as f32), [0.010, 0.17, 0.014], 0.006));
        }
    }
    b.lump("engine block", put(block), Finish::Iron, 290.0 * kg, "engine");
    b.lump("sump", put(boxed(v(0.0, -0.135, 0.10), [0.135, 0.090, 0.38], 0.04).with(&boxed(v(0.0, -0.20, 0.28), [0.125, 0.105, 0.19], 0.05))), Finish::Black, 18.0 * kg, "engine");
    b.lump("cylinder head", put(boxed(v(0.0, 0.462, 0.0), [0.135, 0.058, 0.49], 0.012)), Finish::Iron, 78.0 * kg, "engine");
    let cover = Mesh::grid(60, 22, |a, t| {
        let (p, w) = (a * 2.0 - 1.0, t * 2.0 - 1.0);
        let e = (1.0 - p.abs().powi(16)).max(0.0).powf(0.4) * (1.0 - w.abs().powi(6)).max(0.0).powf(0.4);
        v(0.092 * w, 0.518 + 0.082 * e - 0.006 * ease(0.8, 1.0, (p * 9.0).cos()) * e, 0.475 * p)
    });
    b.lump("rocker cover", put(cover.with(&turned(v(0.02, 0.59, 0.33), Vec3::Y, &[[0.0, 0.030], [0.025, 0.030], [0.03, 0.036], [0.05, 0.034], [0.053, 0.0]], 28))), Finish::Second, 5.0 * kg, "engine");
    b.lump("flywheel housing", put(turned(v(0.0, 0.0, -0.48), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.215], [0.02, 0.232], [0.12, 0.232], [0.13, 0.222], [0.15, 0.222], [0.15, 0.0]], 56)), Finish::Iron, 62.0 * kg, "engine");
    b.lump("timing case", put(boxed(v(0.0, 0.13, 0.525), [0.160, 0.235, 0.030], 0.02)), Finish::Alloy, 20.0 * kg, "engine");
    // hot side
    let mut ex = Mesh::sweep(&path(&[v(-0.235, 0.44, -0.42), v(-0.235, 0.44, 0.42)], 0.03), &ellipse(0.036, 0.040, 20), true, false, |_| Vec3::Y, bullet);
    for i in 0..6 {
        let z = -0.40 + 0.16 * i as f32;
        ex.add(&pipe(&[v(-0.135, 0.465, z), v(-0.19, 0.465, z), v(-0.235, 0.445, z)], 0.026)).add(&boxed(v(-0.142, 0.465, z), [0.008, 0.042, 0.042], 0.005));
    }
    b.lump("exhaust manifold", put(ex), Finish::Iron, 24.0 * kg, "engine");
    let snail = |c: Vec3, r: f32, d: f32| Mesh::sweep(&(0..=40).map(|i| { let a = i as f32 / 40.0 * TAU * 0.95; c + v(r * a.cos(), r * a.sin(), 0.0) }).collect::<Vec<_>>(), &ellipse(d, d, 16), true, false, |_| Vec3::Z, |t| 0.55 + 0.45 * t);
    let t = v(-0.300, 0.535, 0.02);
    b.lump("turbocharger", put(snail(t + Vec3::Z * 0.085, 0.070, 0.034).with(&snail(t - Vec3::Z * 0.075, 0.062, 0.036)).with(&rod(t - Vec3::Z * 0.09, t + Vec3::Z * 0.09, 0.048)).with(&turned(t + Vec3::Z * 0.09, Vec3::Z, &[[0.0, 0.055], [0.06, 0.046], [0.09, 0.050], [0.092, 0.040]], 30)).with(&rod(v(-0.235, 0.45, 0.0), t - Vec3::Y * 0.05, 0.03))), Finish::Iron, 16.0 * kg, "engine");
    // cold side
    let mut inlet = boxed(v(0.190, 0.500, 0.0), [0.050, 0.040, 0.43], 0.022);
    inlet.add(&pipe(&[t + v(0.02, 0.09, 0.085), t + v(0.10, 0.155, 0.10), v(0.05, 0.695, 0.12), v(0.16, 0.655, 0.12), v(0.19, 0.53, 0.12)], 0.036));
    b.lump("inlet manifold", put(inlet), Finish::Alloy, 16.0 * kg, "engine");
    let pump = v(0.255, 0.205, 0.17);
    let mut inj = boxed(pump, [0.055, 0.085, 0.155], 0.015).with(&turned(pump - Vec3::Z * 0.155, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.070], [0.06, 0.075], [0.09, 0.06], [0.095, 0.0]], 28)).with(&rod(pump + Vec3::Z * 0.15, pump + Vec3::Z * 0.34, 0.040));
    let mut pipes = Mesh::default();
    for i in 0..6 {
        let z = pump.z - 0.125 + 0.05 * i as f32;
        let to = v(0.08, 0.545, -0.40 + 0.16 * i as f32);
        inj.add(&rod(v(pump.x, pump.y + 0.08, z), v(pump.x, pump.y + 0.125, z), 0.011));
        pipes.add(&pipe(&[v(pump.x, pump.y + 0.12, z), v(pump.x + 0.012, pump.y + 0.21, z), v(0.262, 0.47, 0.5 * (z + to.z)), v(0.20, 0.575, to.z), to], 0.0042));
    }
    b.lump("injection pump", put(inj), Finish::Alloy, 24.0 * kg, "engine");
    b.inner("injector pipes", put(pipes), Finish::Steel, 2.0 * kg, "engine");
    b.lump("oil filters", put([0.10f32, -0.02].iter().fold(Mesh::default(), |m, z| m.with(&turned(v(-0.215, 0.155, *z), -Vec3::Y, &[[0.0, 0.0], [0.0, 0.048], [0.015, 0.054], [0.17, 0.054], [0.185, 0.040], [0.188, 0.0]], 28))).with(&boxed(v(-0.195, 0.175, 0.04), [0.045, 0.028, 0.12], 0.01))), Finish::Second, 7.0 * kg, "engine");
    b.lump("starter", put(rod(v(-0.215, -0.03, -0.46), v(-0.215, -0.03, -0.12), 0.055).with(&rod(v(-0.215, 0.055, -0.40), v(-0.215, 0.055, -0.22), 0.028))), Finish::Black, 22.0 * kg, "engine");
    b.lump("alternator", put(turned(v(0.235, 0.41, 0.56), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.045], [0.02, 0.045], [0.025, 0.080], [0.15, 0.080], [0.17, 0.05], [0.17, 0.0]], 32)), Finish::Alloy, 13.0 * kg, "engine");
    b.lump("air compressor", put(boxed(v(0.245, 0.10, 0.40), [0.055, 0.10, 0.065], 0.02).with(&(0..6).fold(Mesh::default(), |m, i| m.with(&boxed(v(0.245, 0.145 + 0.014 * i as f32, 0.40), [0.064, 0.0025, 0.074], 0.001))))), Finish::Iron, 18.0 * kg, "engine");
    b.lump("crank damper", put(turned(v(0.0, 0.0, 0.555), Vec3::Z, &[[0.0, 0.0], [0.0, 0.125], [0.035, 0.125], [0.040, 0.105], [0.046, 0.105], [0.050, 0.115], [0.070, 0.115], [0.075, 0.04], [0.09, 0.0]], 48)), Finish::Black, 18.0 * kg, "engine");
    let belt = |a: Vec2, ra: f32, c: Vec2, rc: f32, z: f32| {
        // round the outsides of two pulleys
        let d = (c - a).normalize();
        let n = d.perp();
        let mut l = vec![];
        for i in 0..=24 {
            let t = PI * i as f32 / 24.0;
            l.push(a + (n * t.cos() - d * t.sin()) * ra);
        }
        for i in 0..=24 {
            let t = PI * i as f32 / 24.0;
            l.push(c + (-n * t.cos() + d * t.sin()) * rc);
        }
        let l: Vec<Vec3> = l.iter().map(|p| v(p.x, p.y, z)).collect();
        Mesh::sweep(&l, &ellipse(0.008, 0.005, 8), true, true, |_| Vec3::Z, |_| 1.0)
    };
    b.inner("belts", put(belt(Vec2::ZERO, 0.117, Vec2::new(0.0, 0.33), 0.075, 0.612).with(&belt(Vec2::new(0.0, 0.33), 0.075, Vec2::new(0.235, 0.41), 0.045, 0.585))), Finish::Rubber, 1.0 * kg, "engine");
    b.lump("water pump", put(turned(v(0.0, 0.33, 0.55), Vec3::Z, &[[0.0, 0.0], [0.0, 0.085], [0.03, 0.080], [0.035, 0.074], [0.075, 0.074], [0.08, 0.05], [0.085, 0.0]], 40)), Finish::Iron, 12.0 * kg, "engine");
    if fan {
        let mut m = turned(v(0.0, 0.33, 0.63), Vec3::Z, &[[0.0, 0.0], [0.0, 0.085], [0.05, 0.085], [0.06, 0.06], [0.065, 0.0]], 32);
        for i in 0..7 {
            m.add(&Mesh::grid(10, 6, |a, t| v((t - 0.5) * (0.13 - 0.02 * a), 0.07 + 0.22 * a, (t - 0.5) * 0.055)).thick(0.003).turned(Quat::from_rotation_z(i as f32 * TAU / 7.0)).moved(v(0.0, 0.33, 0.665)));
        }
        b.inner("fan", put(m), Finish::Black, 7.0 * kg, "engine");
    }
}

/// A radiator with its tanks, standing across the vehicle.
pub(crate) fn radiator(b: &mut Bench, mid: Vec3, half: [f32; 2], kg: f32) {
    let mut m = boxed(mid, [half[0], half[1], 0.030], 0.006);
    let n = (half[1] * 2.0 / 0.011) as usize;
    for i in 0..n {
        m.add(&boxed(mid + Vec3::Y * (0.011 * i as f32 - half[1] + 0.005), [half[0] - 0.004, 0.0008, 0.037], 0.0004));
    }
    for s in [-1.0f32, 1.0] {
        m.add(&boxed(mid + Vec3::Y * s * (half[1] + 0.035), [half[0] + 0.012, 0.045, 0.055], 0.018));
        m.add(&boxed(mid + Vec3::X * s * (half[0] + 0.012), [0.012, half[1], 0.045], 0.005));
    }
    b.caged("radiator", m, boxed(mid, [half[0] + 0.02, half[1] + 0.075, 0.034], 0.02), Finish::Black, 1.6, kg, &metal(1.0e8, 2.0e8, 0.4));
}

/// Ring, fluted glass, mirror and bulb of a round lamp of radius `r`.
pub(crate) fn round_lamp(b: &mut Bench, name: &str, m: Vec3, face: Vec3, r: f32, on: &str) {
    b.rides(&format!("{name} ring ~"), turned(m, face, &[[-0.03, r * 1.02], [0.0, r * 1.14], [0.010, r * 1.16], [0.020, r * 1.11], [0.024, r * 1.03], [0.018, r * 0.98]], 60), Finish::Chrome, 0.5, on);
    let lens = |bulge: f32, flute: f32| Mesh::grid(20, 72, move |s, t| {
        let (y, x) = (t * TAU).sin_cos();
        Vec3::new(r * s * x, r * s * y, bulge * (1.0 - s * s) + flute * ((r * s * x * 420.0).sin() * 0.5 + 0.5) * ease(1.0, 0.9, s))
    }).turned(Quat::from_rotation_arc(Vec3::Z, face)).moved(m + face * 0.014);
    b.rides(&format!("{name} ~"), lens(r * 0.22, 0.0012), Finish::LampGlass, 0.6, on);
    b.rides(&format!("{name} reflector ~"), lens(-r * 0.60, 0.0), Finish::Mirror, 0.2, on);
    b.rides(&format!("{name} bulb ~"), blob(Vec3::new(0.012, 0.012, 0.016)).moved(m - face * r * 0.18), Finish::Chrome, 0.05, on);
}

/// An oblong lamp: bezel, glass and mirror. `half` across and up.
pub(crate) fn square_lamp(b: &mut Bench, name: &str, m: Vec3, face: Vec3, half: [f32; 2], on: &str) {
    let q = Quat::from_rotation_arc(Vec3::Z, face);
    let form = |grow: f32, bulge: f32, flute: f32| Mesh::grid(20, 80, move |s, t| {
        let (k, c) = (t * TAU).sin_cos();
        let e = (c.abs().powi(10) + k.abs().powi(10)).powf(-0.1);
        let (x, y) = (s * e * c * (half[0] + grow), s * e * k * (half[1] + grow));
        Vec3::new(x, y, bulge * (1.0 - s * s) + flute * ((x * 330.0).sin() * 0.5 + 0.5) * ease(1.0, 0.92, s))
    }).turned(q).moved(m + face * 0.006);
    let edge: Vec<Vec3> = (0..96).map(|i| {
        let (k, c) = (i as f32 / 96.0 * TAU).sin_cos();
        let e = (c.abs().powi(10) + k.abs().powi(10)).powf(-0.1);
        m + face * 0.006 + q * Vec3::new(e * c * (half[0] + 0.006), e * k * (half[1] + 0.006), 0.0)
    }).collect();
    b.rides(&format!("{name} rim ~"), Mesh::sweep(&edge, &ellipse(0.008, 0.008, 12), true, true, |_| face, |_| 1.0), Finish::Chrome, 0.3, on);
    b.rides(&format!("{name} ~"), form(0.0, 0.006, 0.0012), Finish::LampGlass, 0.6, on);
    b.rides(&format!("{name} reflector ~"), form(-0.002, -0.045, 0.0).moved(-face * 0.004), Finish::Mirror, 0.2, on);
    b.rides(&format!("{name} bulb ~"), blob(Vec3::new(0.012, 0.010, 0.012)).moved(m - face * 0.020), Finish::Chrome, 0.05, on);
}

/// A lens on a plate, `half` across, up and out.
pub(crate) fn lens(m: Vec3, face: Vec3, half: [f32; 3]) -> Mesh {
    let q = Quat::from_rotation_arc(Vec3::Z, face);
    Mesh::grid(18, 48, |s, t| {
        let (k, c) = (t * TAU).sin_cos();
        let e = (c.abs().powi(8) + k.abs().powi(8)).powf(-0.125);
        Vec3::new(s * e * c * half[0], s * e * k * half[1], half[2] * (1.0 - s.powi(6)) + 0.0008 * (s * half[1] * k * 700.0).sin())
    }).turned(q).moved(m)
}

/// A round lens and its rim: radius and rise.
pub(crate) fn button(m: Vec3, face: Vec3, r: f32, rise: f32) -> (Mesh, Mesh) {
    (
        turned(m, face, &[[0.0, r], [rise * 0.35, r * 0.97], [rise * 0.7, r * 0.80], [rise * 0.93, r * 0.45], [rise, 0.0]], 40),
        turned(m, face, &[[-0.004, r * 1.18], [rise * 0.18, r * 1.17], [rise * 0.30, r * 1.09], [rise * 0.22, r * 1.0]], 44),
    )
}

/// A turning beacon: a dome one can see the mirror through, on a bright foot.
pub(crate) fn beacon(b: &mut Bench, name: &str, m: Vec3, r: f32, tall: f32, glass: Finish, on: &str) {
    b.rides(&format!("{name} foot"), turned(m, Vec3::Y, &[[-0.01, 0.0], [-0.01, r * 1.12], [0.022, r * 1.10], [0.030, r * 1.02], [0.032, 0.0]], 48), Finish::Chrome, 1.0, on);
    b.rides(&format!("{name} dome"), turned(m + Vec3::Y * 0.030, Vec3::Y, &(0..=18).map(|i| { let t = i as f32 / 18.0; [tall * (t * PI * 0.5).sin(), r * (t * PI * 0.5).cos().max(0.0).powf(0.42)] }).collect::<Vec<_>>(), 56), glass, 0.6, on);
    b.rides(&format!("{name} mirror"), Mesh::grid(12, 24, |s, t| { let (k, c) = (PI * (t - 0.5) * 0.9).sin_cos(); Vec3::new(r * 0.62 * k, tall * (0.12 + 0.66 * s), r * (0.35 - 0.62 * c)) }).moved(m + Vec3::Y * 0.03).with(&rod(m, m + Vec3::Y * tall * 0.55, 0.012)), Finish::Mirror, 0.6, on);
}

/// Strokes of a plain block alphabet, in a cell one wide and one tall.
fn strokes(ch: char) -> Vec<Vec<[f32; 2]>> {
    let arc = |cx: f32, cy: f32, rx: f32, ry: f32, a: f32, b: f32| (0..=10).map(|i| { let t = (a + (b - a) * i as f32 / 10.0).to_radians(); [cx + rx * t.cos(), cy + ry * t.sin()] }).collect::<Vec<_>>();
    let join = |v: &[Vec<[f32; 2]>]| v.concat();
    match ch {
        'A' => vec![vec![[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], vec![[0.2, 0.36], [0.8, 0.36]]],
        'B' => vec![join(&[vec![[0.0, 0.0], [0.0, 1.0], [0.55, 1.0]], arc(0.55, 0.76, 0.38, 0.24, 90.0, -90.0), vec![[0.0, 0.52]]]), join(&[vec![[0.5, 0.52]], arc(0.58, 0.26, 0.42, 0.26, 90.0, -90.0), vec![[0.0, 0.0]]])],
        'C' => vec![join(&[arc(0.5, 0.65, 0.5, 0.35, 15.0, 180.0), arc(0.5, 0.35, 0.5, 0.35, 180.0, 345.0)])],
        'D' => vec![join(&[vec![[0.0, 0.0], [0.0, 1.0], [0.5, 1.0]], arc(0.5, 0.65, 0.5, 0.35, 90.0, 0.0), arc(0.5, 0.35, 0.5, 0.35, 0.0, -90.0), vec![[0.0, 0.0]]])],
        'E' => vec![vec![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], vec![[0.0, 0.52], [0.8, 0.52]]],
        'F' => vec![vec![[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], vec![[0.0, 0.52], [0.8, 0.52]]],
        'G' => vec![join(&[arc(0.5, 0.65, 0.5, 0.35, 15.0, 180.0), arc(0.5, 0.35, 0.5, 0.35, 180.0, 360.0), vec![[1.0, 0.45], [0.6, 0.45]]])],
        'H' => vec![vec![[0.0, 0.0], [0.0, 1.0]], vec![[1.0, 0.0], [1.0, 1.0]], vec![[0.0, 0.52], [1.0, 0.52]]],
        'I' => vec![vec![[0.5, 0.0], [0.5, 1.0]]],
        'J' => vec![join(&[vec![[1.0, 1.0]], arc(0.5, 0.32, 0.5, 0.32, 0.0, -170.0)])],
        'K' => vec![vec![[0.0, 0.0], [0.0, 1.0]], vec![[1.0, 1.0], [0.02, 0.42]], vec![[0.35, 0.60], [1.0, 0.0]]],
        'L' => vec![vec![[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]],
        'M' => vec![vec![[0.0, 0.0], [0.0, 1.0], [0.5, 0.35], [1.0, 1.0], [1.0, 0.0]]],
        'N' => vec![vec![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]],
        'O' | '0' => vec![join(&[arc(0.5, 0.65, 0.5, 0.35, 0.0, 180.0), arc(0.5, 0.35, 0.5, 0.35, 180.0, 360.0), vec![[1.0, 0.66]]])],
        'P' => vec![join(&[vec![[0.0, 0.0], [0.0, 1.0], [0.55, 1.0]], arc(0.55, 0.73, 0.45, 0.27, 90.0, -90.0), vec![[0.0, 0.46]]])],
        'R' => vec![join(&[vec![[0.0, 0.0], [0.0, 1.0], [0.55, 1.0]], arc(0.55, 0.73, 0.45, 0.27, 90.0, -90.0), vec![[0.0, 0.46]]]), vec![[0.5, 0.46], [1.0, 0.0]]],
        '5' => vec![join(&[vec![[0.92, 1.0], [0.16, 1.0], [0.08, 0.52]], arc(0.48, 0.32, 0.50, 0.32, 130.0, -150.0)])],
        'S' => vec![join(&[arc(0.5, 0.74, 0.48, 0.26, 20.0, 260.0), arc(0.5, 0.26, 0.5, 0.26, 80.0, -160.0)])],
        'T' => vec![vec![[0.0, 1.0], [1.0, 1.0]], vec![[0.5, 0.0], [0.5, 1.0]]],
        'U' => vec![join(&[vec![[0.0, 1.0]], arc(0.5, 0.35, 0.5, 0.35, 180.0, 360.0), vec![[1.0, 1.0]]])],
        'V' => vec![vec![[0.0, 1.0], [0.5, 0.0], [1.0, 1.0]]],
        'W' => vec![vec![[0.0, 1.0], [0.22, 0.0], [0.5, 0.75], [0.78, 0.0], [1.0, 1.0]]],
        'X' => vec![vec![[0.0, 0.0], [1.0, 1.0]], vec![[0.0, 1.0], [1.0, 0.0]]],
        'Y' => vec![vec![[0.0, 1.0], [0.5, 0.48], [1.0, 1.0]], vec![[0.5, 0.48], [0.5, 0.0]]],
        '1' => vec![vec![[0.2, 0.78], [0.55, 1.0], [0.55, 0.0]]],
        '2' => vec![join(&[arc(0.5, 0.70, 0.48, 0.30, 165.0, -30.0), vec![[0.0, 0.0], [1.0, 0.0]]])],
        '3' => vec![join(&[arc(0.48, 0.75, 0.44, 0.25, 160.0, -80.0), arc(0.48, 0.26, 0.50, 0.26, 80.0, -160.0)])],
        '6' => vec![join(&[arc(0.5, 0.66, 0.48, 0.34, 30.0, 180.0), arc(0.5, 0.30, 0.48, 0.30, 180.0, 540.0)])],
        '8' => vec![join(&[arc(0.5, 0.75, 0.42, 0.25, 270.0, -90.0), arc(0.5, 0.26, 0.50, 0.26, 90.0, 450.0)])],
        '9' => vec![join(&[arc(0.5, 0.70, 0.48, 0.30, 0.0, 360.0), arc(0.5, 0.34, 0.48, 0.34, 0.0, -150.0)])],
        '4' => vec![vec![[0.75, 0.0], [0.75, 1.0], [0.0, 0.32], [1.0, 0.32]]],
        '7' => vec![vec![[0.0, 1.0], [1.0, 1.0], [0.35, 0.0]]],
        _ => vec![],
    }
}

/// Block letters `tall` high round a middle. `on` gives the place for metres to the right, as one
/// reads, and up, and which way is out there.
pub(crate) fn letters(text: &str, tall: f32, bold: f32, on: impl Fn(f32, f32) -> (Vec3, Vec3)) -> Mesh {
    let wide = |c: char| tall * match c { 'I' => 0.16, ' ' => 0.36, 'M' | 'W' => 0.80, '1' => 0.40, _ => 0.60 };
    let gap = tall * 0.24;
    let all: f32 = text.chars().map(|c| wide(c) + gap).sum::<f32>() - gap;
    let mut x = -0.5 * all;
    let mut m = Mesh::default();
    for ch in text.chars() {
        for s in strokes(ch) {
            // short steps, so that the stroke follows a curved panel
            let mut l: Vec<Vec2> = vec![];
            for w in s.windows(2) {
                let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
                let n = ((b - a).length() * tall / 0.03).ceil().max(1.0) as usize;
                l.extend((0..n).map(|i| a.lerp(b, i as f32 / n as f32)));
            }
            l.push(Vec2::from(s[s.len() - 1]));
            let p: Vec<(Vec3, Vec3)> = l.iter().map(|q| on(x + q.x * wide(ch), (q.y - 0.5) * tall)).collect();
            let n = p.len();
            for i in 0..n {
                // a flat pad at each joint keeps the corners full
                let (a, o) = p[i];
                if i == 0 || i == n - 1 || { let (d, e) = (l[i] - l[i - 1], l[i + 1] - l[i]); d.normalize_or_zero().dot(e.normalize_or_zero()) < 0.98 } {
                    m.add(&turned(a, o, &[[0.0012, bold * 0.5], [0.0016, 0.0]], 16));
                }
            }
            let k = m.points.len() as u32;
            for i in 0..n {
                let d = (p[(i + 1).min(n - 1)].0 - p[i.saturating_sub(1)].0).normalize_or_zero();
                let side = d.cross(p[i].1).normalize_or_zero() * bold * 0.5;
                let c = p[i].0 + p[i].1 * 0.0015;
                m.points.extend([c - side, c + side]);
                if i > 0 {
                    let j = k + 2 * i as u32;
                    m.tris.extend([[j - 2, j - 1, j + 1], [j - 2, j + 1, j]]);
                }
            }
        }
        x += wide(ch) + gap;
    }
    m
}

/// A bench for two or three in a bus: `foot` on the floor below its middle, `wide` half its width.
/// Gives the upholstery and the legs.
pub(crate) fn pew(foot: Vec3, wide: f32, deep: f32, sit: f32, tall: f32, soft: f32) -> (Mesh, Mesh) {
    let pad = |mid: Vec3, half: [f32; 3], lean: f32| {
        let q = Quat::from_rotation_x(lean);
        Mesh::grid(26, 44, |a, t| {
            // a pillow: two faces meeting in a seam
            let (y, z) = ((a * TAU).sin_cos(), t * 2.0 - 1.0);
            let e = (1.0 - z.abs().powi(14)).max(0.0).powf(0.35);
            let round = |v: f32| v.signum() * v.abs().powf(0.42);
            let pleat = 1.0 - soft * (z * wide * PI / 0.055).cos().abs() * ease(0.9, 0.7, y.0.abs());
            mid + q * Vec3::new(half[0] * z, half[1] * round(y.0) * e, half[2] * round(y.1) * e * pleat)
        })
    };
    let turn = Quat::from_rotation_x(-PI * 0.5);
    let sitting = pad(Vec3::ZERO, [wide, 0.5 * deep, 0.055], 0.0).turned(turn).turned(Quat::from_rotation_x(-0.07)).moved(foot + Vec3::Y * (sit - 0.05));
    let back = pad(foot + Vec3::new(0.0, sit + 0.5 * tall - 0.03, -0.5 * deep - 0.035), [wide, 0.5 * tall, 0.040], -0.16);
    let mut legs = Mesh::default();
    for s in [-1.0f32, 1.0] {
        let x = s * (wide - 0.07);
        let p = |y: f32, z: f32| foot + Vec3::new(x, y, z);
        legs.add(&elbow(&[p(0.0, 0.40 * deep), p(sit - 0.115, 0.40 * deep), p(sit - 0.115, -0.44 * deep), p(0.0, -0.44 * deep)], 0.0125, 0.05));
        legs.add(&elbow(&[p(sit - 0.115, -0.30 * deep), p(sit - 0.08, -0.5 * deep - 0.02), p(sit + tall - 0.12, -0.5 * deep - 0.085)], 0.011, 0.05));
        for z in [0.40f32, -0.44] {
            legs.add(&boxed(p(0.004, z * deep), [0.022, 0.004, 0.030], 0.003));
        }
    }
    legs.add(&rod(foot + Vec3::new(0.07 - wide, sit - 0.115, 0.30 * deep), foot + Vec3::new(wide - 0.07, sit - 0.115, 0.30 * deep), 0.0115));
    (sitting.with(&back), legs)
}

/// Weights of the pressings that were left at nothing: area times thickness times density.
pub(crate) fn weigh(b: &mut Bench) {
    for p in &mut b.parts {
        if let crate::rig::Role::Sheet(m) = &p.role
            && p.mass <= 0.0
        {
            p.mass = p.mesh.area() * p.sheet * m.density;
        }
    }
}

/// Height of a body's roof over a place, `deep` under the skin.
pub(crate) fn roof_at(h: &Hull, u: f32, y: f32, deep: f32) -> f32 {
    let (mut a, mut b) = (h.high - 1.1, h.high + 0.2);
    for _ in 0..26 {
        let m = (a + b) * 0.5;
        if (h.skin)(at(u, y, m)) < -deep { a = m } else { b = m }
    }
    a
}

/// A rib of box section up one side, over the roof and down the other, `deep` under the skin.
pub(crate) fn hoop(h: &Hull, u: f32, low: f32, deep: f32, half: [f32; 2]) -> Mesh {
    let shoulder = h.high - 0.42;
    let mut l: Vec<Vec3> = (0..=40).map(|i| {
        let z = low + (shoulder - low) * i as f32 / 40.0;
        at(u, h.side(u, z).x - deep, z)
    }).collect();
    let side = l[40].x;
    l.extend((1..=30).map(|i| {
        // round the shoulder by angle, so that steps stay even
        let t = i as f32 / 30.0;
        let y = side * (1.0 - t).powf(0.75) * if i == 30 { 0.0 } else { 1.0 };
        at(u, y, roof_at(h, u, y, deep).max(shoulder))
    }));
    let n = l.len();
    let r: Vec<Vec3> = (0..n - 1).rev().map(|i| Vec3::new(-l[i].x, l[i].y, l[i].z)).collect();
    l.extend(r);
    let l = crate::shape::path(&l.iter().step_by(3).copied().chain(l.last().copied()).collect::<Vec<_>>(), 0.03);
    Mesh::sweep(&l, &[[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
}

/// A pane let into a body: the glass, its rubber, and if wanted a bright line in the rubber.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glaze(b: &mut Bench, h: &Hull, name: &str, m: Mesh, on: &str, front: bool, bright: bool) {
    let rim = crate::works::rim_of(&m, 260);
    let (finish, mm, of) = if front { (Finish::Glass, 6.0, crate::kit::laminated()) } else { (Finish::Pane, 4.5, crate::kit::toughened()) };
    b.sheet(name, m.offset(-0.005), finish, mm, 0.0, &of);
    b.rides(&format!("{name} seal"), crate::works::bead(&rim, 0.011, 0.010, true), Finish::Rubber, 0.6, on);
    if bright {
        let up: Vec<Vec3> = rim.iter().map(|p| *p + h.out(*p) * 0.0085).collect();
        b.rides(&format!("{name} bright line"), crate::works::bead(&up, 0.0048, 0.0048, true), Finish::Chrome, 0.2, on);
    }
}

/// A polygon with its corners rounded off, no bigger than the points given.
pub(crate) fn poly(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let k: Vec<Vec2> = v.iter().map(|p| Vec2::from(*p)).collect();
    let n = k.len();
    let area: f32 = (0..n).map(|i| k[i].perp_dot(k[(i + 1) % n])).sum();
    let set: Vec<Vec2> = (0..n).map(|i| {
        let (a, b) = ((k[i] - k[(i + n - 1) % n]).normalize_or_zero(), (k[(i + 1) % n] - k[i]).normalize_or_zero());
        let (na, nb) = (a.perp() * area.signum(), b.perp() * area.signum());
        k[i] + (na + nb) * round / (1.0 + na.dot(nb)).max(0.3)
    }).collect();
    crate::shape::polygon(q, &set, round)
}

/// Points round one end of a body at height `z`, `deep` under the skin: from one side, across the
/// nose (or the tail), to the other. `mid` is where along the body both sides are reached.
pub(crate) fn girdle(h: &Hull, mid: f32, z: f32, deep: f32, tail: bool) -> Vec<Vec3> {
    let k = if tail { 1.0 } else { -1.0 };
    let l: Vec<Vec3> = (0..=90).map(|i| {
        let a = (i as f32 / 45.0 - 1.0) * PI * 0.5;
        let (y, u) = a.sin_cos();
        let (mut lo, mut hi) = (0.0, 4.0);
        for _ in 0..24 {
            let m = (lo + hi) * 0.5;
            if (h.skin)(at(mid + k * u * m, y * m, z)) < -deep { lo = m } else { hi = m }
        }
        at(mid + k * u * lo, y * lo, z)
    }).collect();
    path(&l, 0.03)
}

/// A strip of box section along a level line.
pub(crate) fn belt(l: &[Vec3], half: [f32; 2]) -> Mesh {
    Mesh::sweep(l, &[[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0)
}

/// A wide thin wheel lying nearly flat, on a long column.
pub(crate) fn big_wheel(b: &mut Bench, m: Vec3, axis: Vec3, r: f32, foot: Vec3, toe: Vec3) {
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..120).map(|i| { let a = i as f32 / 120.0 * TAU; m + q * Vec3::new(0.0, r * a.cos(), r * a.sin()) }).collect();
    let mut wheel = Mesh::sweep(&ring, &ellipse(0.0125, 0.0140, 16), true, true, |_| axis, |_| 1.0).with(&turned(m - axis * 0.075, axis, &[[0.0, 0.0], [0.0, 0.034], [0.04, 0.052], [0.060, 0.050], [0.072, 0.034], [0.076, 0.0]], 40));
    for i in 0..3 {
        let a = i as f32 / 3.0 * TAU + PI;
        let d = q * Vec3::new(0.0, a.cos(), a.sin());
        wheel.add(&pipe(&[m - axis * 0.030 + d * 0.03, m - axis * 0.022 + d * r * 0.5, m + d * (r - 0.004)], 0.0095));
    }
    b.lump("steering wheel", wheel, Finish::Black, 4.0, "steering wheel");
    b.inner("horn button", turned(m - axis * 0.002, axis, &[[0.0, 0.030], [0.008, 0.028], [0.013, 0.015], [0.014, 0.0]], 32), Finish::Chrome, 0.2, "steering wheel");
    b.lump("steering column", rod(m - axis * 0.07, foot, 0.028).with(&rod(foot, toe, 0.014)), Finish::Black, 11.0, "steering wheel");
}
