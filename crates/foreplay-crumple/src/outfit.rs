// SPDX-License-Identifier: MPL-2.0
//! What cars with a body on a frame share: one skin from any one signed distance, floors and
//! wheel boxes, axles on arms, coils or leaves, wheels, lamps, and small fittings.

use crate::kit::{Bench, Finish, at, blob, boxed, coil, ellipse, rod, turned};
use crate::shape::{Mesh, ease, path, polygon};
use bevy_math::{Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

/// Which way a signed distance grows.
pub(crate) fn uphill(f: &impl Fn(Vec3) -> f32, p: Vec3) -> Vec3 {
    let e = 1.5e-3;
    Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| f(p + a * e) - f(p - a * e))) / (2.0 * e)
}

/// The nearest place where `f` is `level`.
pub(crate) fn settle(f: &impl Fn(Vec3) -> f32, mut p: Vec3, level: f32) -> Vec3 {
    for _ in 0..6 {
        let d = f(p) - level;
        if d.abs() < 2e-5 {
            break;
        }
        let g = uphill(f, p);
        p -= g * (d / g.length_squared().max(0.05)).clamp(-0.02, 0.02);
    }
    p
}

/// The left half of the surface where `f` is zero, between `lo` and `hi` (`x` from the middle
/// out). Cells of `cell` first; then edges are split until the sheet lies within `fine` of the
/// true shape, so flat doors stay light and tight corners come out round.
pub(crate) fn skin_of(f: impl Fn(Vec3) -> f32, lo: Vec3, hi: Vec3, cell: f32, fine: f32) -> Mesh {
    // one row beyond the middle, cut off again at the end
    let lo = Vec3::new(-1.5 * cell, lo.y, lo.z);
    let n = ((hi - lo) / cell).ceil().as_uvec3() + 1;
    let [nx, ny, nz] = n.to_array().map(|k| k as usize);
    let id = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let place = |i: usize, j: usize, k: usize| lo + Vec3::new(i as f32, j as f32, k as f32) * cell;
    let mut d = vec![1.0f32; nx * ny * nz];
    // whole blocks far from the skin need one look only
    const B: usize = 6;
    let far = cell * B as f32 * 1.4;
    for k0 in (0..nz).step_by(B) {
        for j0 in (0..ny).step_by(B) {
            for i0 in (0..nx).step_by(B) {
                let mid = place(i0, j0, k0) + Vec3::splat(cell * (B as f32 - 1.0) * 0.5);
                let m = f(mid);
                let near = m.abs() < far;
                for k in k0..(k0 + B).min(nz) {
                    for j in j0..(j0 + B).min(ny) {
                        for i in i0..(i0 + B).min(nx) {
                            d[id(i, j, k)] = if near { f(place(i, j, k)) } else { m };
                        }
                    }
                }
            }
        }
    }
    // one point in every cell the skin passes through
    let mut m = Mesh::default();
    let mut own = vec![u32::MAX; d.len()];
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let c: [f32; 8] = std::array::from_fn(|b| d[id(i + (b & 1), j + (b >> 1 & 1), k + (b >> 2))]);
                let inside = c.iter().filter(|v| **v < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    for bit in [1usize, 2, 4] {
                        let b = a | bit;
                        if b != a && (c[a] < 0.0) != (c[b] < 0.0) {
                            let v = |q: usize| Vec3::new((q & 1) as f32, (q >> 1 & 1) as f32, (q >> 2) as f32);
                            sum += v(a).lerp(v(b), c[a] / (c[a] - c[b]));
                            count += 1.0;
                        }
                    }
                }
                own[id(i, j, k)] = m.points.len() as u32;
                m.points.push(settle(&f, place(i, j, k) + sum / count * cell, 0.0));
            }
        }
    }
    let mut quad = |q: [usize; 4], flip: bool| {
        let q = q.map(|k| own[k]);
        if q.contains(&u32::MAX) {
            return;
        }
        let q = if flip { [q[3], q[2], q[1], q[0]] } else { q };
        let l = |a: u32, b: u32| m.points[a as usize].distance_squared(m.points[b as usize]);
        if l(q[0], q[2]) <= l(q[1], q[3]) {
            m.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        } else {
            m.tris.extend([[q[0], q[1], q[3]], [q[1], q[2], q[3]]]);
        }
    };
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let a = d[id(i, j, k)] < 0.0;
                if a != (d[id(i + 1, j, k)] < 0.0) {
                    quad([id(i, j - 1, k - 1), id(i, j, k - 1), id(i, j, k), id(i, j - 1, k)], !a);
                }
                if a != (d[id(i, j + 1, k)] < 0.0) {
                    quad([id(i - 1, j, k - 1), id(i - 1, j, k), id(i, j, k), id(i, j, k - 1)], !a);
                }
                if a != (d[id(i, j, k + 1)] < 0.0) {
                    quad([id(i - 1, j - 1, k), id(i, j - 1, k), id(i, j, k), id(i - 1, j, k)], !a);
                }
            }
        }
    }
    for _ in 0..3 {
        m = finer(m, &f, fine, 0.0025);
    }
    let mut m = m.drop(|p| p.x);
    for p in &mut m.points {
        if p.x < 2e-4 {
            p.x = 0.0;
        }
    }
    m.weld(2e-5)
}

/// Split the edges whose middle is further than `off` from the skin and lay the new points on it.
fn finer(mut m: Mesh, f: &impl Fn(Vec3) -> f32, off: f32, short: f32) -> Mesh {
    let mut mid: HashMap<(u32, u32), Option<u32>> = HashMap::new();
    let mut tris = Vec::with_capacity(m.tris.len());
    for t in std::mem::take(&mut m.tris) {
        let e: [Option<u32>; 3] = std::array::from_fn(|k| {
            let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
            *mid.entry((a, b)).or_insert_with(|| {
                let (p, q) = (m.points[a as usize], m.points[b as usize]);
                let c = (p + q) * 0.5;
                (p.distance(q) > 2.0 * short && f(c).abs() > off).then(|| {
                    m.points.push(settle(f, c, 0.0));
                    m.points.len() as u32 - 1
                })
            })
        });
        match e {
            [None, None, None] => tris.push(t),
            [Some(a), Some(b), Some(c)] => tris.extend([[t[0], a, c], [a, t[1], b], [c, b, t[2]], [a, b, c]]),
            _ => {
                let mut rim = vec![];
                for k in 0..3 {
                    rim.push(t[k]);
                    rim.extend(e[k]);
                }
                let from = rim.iter().position(|i| e.contains(&Some(*i))).unwrap_or(0);
                rim.rotate_left(from);
                for k in 1..rim.len() - 1 {
                    tris.push([rim[0], rim[k], rim[k + 1]]);
                }
            }
        }
    }
    m.tris = tris;
    m
}

/// Distance to a shape with these corners, rounded outward by `round`.
pub(crate) fn corners(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let mut k = [Vec2::ZERO; 32];
    for (a, b) in k.iter_mut().zip(v) {
        *a = Vec2::from(*b);
    }
    polygon(q, &k[..v.len()], round)
}

/// A tube with square corners along a line, `w` and `d` half its size; for posts.
pub(crate) fn post(line: &[Vec3], w: f32, d: f32) -> Mesh {
    Mesh::sweep(&path(line, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
}

/// A ring round `mid`, facing along `axis`.
pub(crate) fn hoop(mid: Vec3, axis: Vec3, r: f32, a: f32, b: f32) -> Mesh {
    let q = Quat::from_rotation_arc(Vec3::X, axis.normalize());
    let l: Vec<Vec3> = (0..96).map(|i| { let (s, c) = (i as f32 / 96.0 * TAU).sin_cos(); mid + q * Vec3::new(0.0, r * c, r * s) }).collect();
    Mesh::sweep(&l, &ellipse(a, b, 12), true, true, |_| axis, |_| 1.0)
}

/// A round sealed lamp with fluted glass, `r` its glass, facing along `axis` (forward for most):
/// glass, reflector, bulb and bright ring, named after `n` and riding on `on`.
pub(crate) fn round_lamp(b: &mut Bench, n: &str, mid: Vec3, axis: Vec3, r: f32, on: &str) {
    let q = Quat::from_rotation_arc(Vec3::Z, axis.normalize());
    let dish = |bulge: f32, deep: f32, flute: f32| Mesh::grid(34, 80, |a, t| {
        let (s, k) = (t * TAU).sin_cos();
        let (x, y) = (r * a * k, r * a * s);
        let f = flute * ((x * 420.0).sin() * 0.5 + 0.5) * ease(1.0, 0.93, a);
        mid + q * Vec3::new(x, y, bulge * (1.0 - a * a) + deep * (1.0 - a * a) + f)
    });
    b.rides(&format!("{n} ~"), dish(0.016 * r / 0.075, 0.0, 0.0011), Finish::LampGlass, 0.5, on);
    b.rides(&format!("{n} reflector ~"), dish(0.0, -0.65 * r, 0.0).moved(q * Vec3::Z * -0.004), Finish::Mirror, 0.25, on);
    b.rides(&format!("{n} bulb ~"), blob(Vec3::new(0.011, 0.009, 0.012)).turned(q).moved(mid - q * Vec3::Z * 0.25 * r), Finish::Chrome, 0.03, on);
    b.rides(&format!("{n} ring ~"), hoop(mid, axis, r + 0.005, 0.0055, 0.0075), Finish::Chrome, 0.2, on);
}

/// How an axle is sprung.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Sprung {
    /// Leaves this far from the middle, half this long, this many, and how high over the hub.
    Leaves { y: f32, half: f32, n: usize, up: f32 },
    /// Coils this far from the middle, with their upper seat this high above the road.
    Coils { y: f32, top: f32 },
    /// No axle: each wheel on arms of its own, see [`arms`].
    #[allow(dead_code, reason = "no car on arms has landed yet")]
    Arms,
}

/// A live axle and all that turns with it but its wheels. `u` behind the front axle, `hub` its
/// height, `track`, where its bevel gear sits, whether it steers, and which way the shaft comes in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Live {
    pub name: &'static str,
    pub u: f32,
    pub hub: f32,
    pub track: f32,
    pub gear: f32,
    pub drives: bool,
    pub steers: bool,
    pub discs: bool,
    pub sprung: Sprung,
    pub kg: f32,
    /// How far the axle runs above the middle of its wheels: a last pair of gears at each wheel
    /// makes up for it. Nought for most.
    pub portal: f32,
}

impl Live {
    pub fn fit(self, b: &mut Bench) {
        let Self { name, u, hub, track, gear, drives, steers, discs, sprung, kg, portal } = self;
        let group = format!("{name} axle");
        let m = at(u, 0.0, hub);
        let half = track * 0.5 - 0.13;
        let o = m + Vec3::X * gear;
        // a front axle is driven from behind, a rear one from ahead
        let s = if steers { -1.0f32 } else { 1.0 };
        let mut case = rod(m - Vec3::X * half, m + Vec3::X * half, 0.040);
        if drives {
            case.add(&blob(Vec3::new(0.140, 0.138, 0.105)).moved(o)).add(&turned(o - Vec3::Z * s * 0.045, -Vec3::Z * s, &[[0.0, 0.120], [0.045, 0.114], [0.062, 0.090], [0.068, 0.0]], 36)).add(&turned(o + Vec3::Z * s * 0.070, Vec3::Z * s, &[[0.0, 0.092], [0.070, 0.060], [0.150, 0.046], [0.158, 0.0]], 28));
            let bolts = (0..10).fold(Mesh::default(), |g, i| { let (q, c) = (i as f32 / 10.0 * TAU).sin_cos(); g.with(&turned(o + Vec3::new(0.103 * c, 0.103 * q, -s * 0.085), -Vec3::Z * s, &[[0.0, 0.009], [0.010, 0.009], [0.011, 0.0]], 6)) });
            b.inner(&format!("{name} axle bolts"), bolts, Finish::Steel, 0.6, &group);
        }
        b.lump(&format!("{name} axle"), case, Finish::Black, kg, &group);
        let end = m + Vec3::X * (track * 0.5 - 0.10);
        if steers {
            b.inner("steering knuckle ~", blob(Vec3::new(0.072, 0.078, 0.078)).moved(end - Vec3::X * 0.055).with(&rod(end + Vec3::new(-0.055, -0.100, 0.0), end + Vec3::new(-0.055, 0.105, 0.0), 0.024)).with(&rod(end - Vec3::X * 0.05, end + Vec3::X * 0.09, 0.045)), Finish::Iron, 14.0, &group);
            b.inner("track rod", rod(m + Vec3::new(track * 0.5 - 0.17, -0.060, -0.145), m + Vec3::new(0.17 - track * 0.5, -0.060, -0.145), 0.014).with(&rod(end + Vec3::new(-0.06, -0.07, 0.0), end + Vec3::new(-0.07, -0.060, -0.145), 0.016)).with(&rod(end * Vec3::new(-1.0, 1.0, 1.0) + Vec3::new(0.06, -0.07, 0.0), end * Vec3::new(-1.0, 1.0, 1.0) + Vec3::new(0.07, -0.060, -0.145), 0.016)), Finish::Iron, 5.0, &group);
        }
        if portal > 0.0 {
            // a tall case holds both gears, one over the other
            let low = end - Vec3::Y * portal - Vec3::X * 0.060;
            b.inner(&format!("{name} wheel gears ~"), turned(low - Vec3::X * 0.050, Vec3::X, &[[0.0, 0.0], [0.0, 0.092], [0.008, 0.100], [0.088, 0.100], [0.096, 0.092], [0.096, 0.0]], 40).with(&turned(low + Vec3::new(-0.050, portal, 0.0), Vec3::X, &[[0.0, 0.0], [0.0, 0.066], [0.008, 0.074], [0.088, 0.074], [0.096, 0.066], [0.096, 0.0]], 36)).with(&boxed(low + Vec3::new(-0.002, 0.5 * portal, 0.0), [0.040, 0.5 * portal, 0.078], 0.012)), Finish::Black, 16.0, &group);
        }
        let end = end - Vec3::Y * portal;
        let brake = if discs {
            turned(end + Vec3::X * 0.018, Vec3::X, &[[0.0, 0.05], [0.0, 0.150], [0.011, 0.150], [0.011, 0.075], [0.05, 0.07], [0.05, 0.0]], 72).with(&boxed(end + Vec3::new(0.024, 0.03, -0.122), [0.042, 0.072, 0.034], 0.012))
        } else {
            turned(end, Vec3::X, &[[0.0, 0.0], [0.0, 0.144], [0.012, 0.148], [0.030, 0.148], [0.034, 0.142], [0.078, 0.140], [0.084, 0.126], [0.086, 0.0]], 64)
        };
        b.inner(&format!("{name} brake ~"), brake, Finish::Iron, if discs { 13.0 } else { 15.0 }, &group);
        match sprung {
            Sprung::Leaves { y, half, n, up } => {
                let mut l = Mesh::default();
                for i in 0..n {
                    let half = half * (1.0 - 0.80 * i as f32 / n as f32);
                    let k: Vec<Vec3> = (0..=30).map(|k| {
                        let d = half * (k as f32 / 15.0 - 1.0);
                        at(u + d, y, hub + up - 0.0080 * i as f32 + 0.105 * (d / 0.62).powi(2))
                    }).collect();
                    l.add(&Mesh::sweep(&k, &[[-0.032, -0.0036], [0.032, -0.0036], [0.032, 0.0036], [-0.032, 0.0036]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
                }
                b.lump(&format!("{name} leaf spring ~"), l, Finish::Iron, 2.6 * n as f32 + 4.0, &group);
                let low = up - 0.0080 * n as f32;
                let bolts = [-1.0f32, 1.0].iter().flat_map(|d| [-0.036f32, 0.036].map(|e| (*d, e))).fold(boxed(m + Vec3::new(y, 0.5 * (low + 0.035), 0.0), [0.032, 0.5 * (low - 0.03).max(0.01), 0.065], 0.004), |g, (d, e)| g.with(&rod(m + Vec3::new(y + e, -0.055, d * 0.048), m + Vec3::new(y + e, up + 0.030, d * 0.048), 0.0070)));
                b.inner(&format!("{name} spring bolts ~"), bolts.with(&boxed(m + Vec3::new(y, up + 0.012, 0.0), [0.046, 0.006, 0.062], 0.003)), Finish::Iron, 3.0, &group);
            }
            Sprung::Arms => {}
            Sprung::Coils { y, top } => {
                b.inner(&format!("{name} spring ~"), coil(m + Vec3::new(y, 0.050, 0.0), at(u, y, top), 0.066, 0.0085, 6.0).with(&turned(m + Vec3::new(y, 0.040, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.080], [0.008, 0.080], [0.008, 0.0]], 32)), Finish::Black, 7.0, &group);
            }
        }
        let (y, lean) = match sprung { Sprung::Leaves { y, .. } => (y + 0.055, -0.05), Sprung::Coils { y, .. } => (y - 0.02, -0.03), Sprung::Arms => (0.4, 0.0) };
        let (p, q) = (m + Vec3::new(y, 0.010, s * -0.10), m + Vec3::new(y + lean, 0.430, s * -0.16));
        b.inner(&format!("{name} damper ~"), rod(p, p.lerp(q, 0.56), 0.027).with(&rod(p, q, 0.009)), Finish::Black, 2.4, &group);
    }
}

/// A radiator with its fins, `half` its width and height over all, and a plain slab to crash.
pub(crate) fn radiator(b: &mut Bench, mid: Vec3, half: [f32; 2], kg: f32) {
    let [w, h] = half;
    let mut core = boxed(mid, [w - 0.05, h - 0.03, 0.020], 0.005);
    let n = (2.0 * (h - 0.035) / 0.0070) as usize;
    for i in 0..n {
        core.add(&boxed(mid + Vec3::Y * (0.0070 * i as f32 - h + 0.035), [w - 0.055, 0.0006, 0.027], 0.0003));
    }
    core.add(&boxed(mid + Vec3::Y * (h - 0.015), [w - 0.01, 0.032, 0.034], 0.014)).add(&boxed(mid - Vec3::Y * (h - 0.015), [w - 0.01, 0.026, 0.034], 0.012));
    core.add(&turned(mid + Vec3::new(0.08, h + 0.014, 0.0), Vec3::Y, &[[0.0, 0.018], [0.014, 0.018], [0.016, 0.027], [0.026, 0.027], [0.028, 0.0]], 28));
    b.caged("radiator", core, boxed(mid, [w, h, 0.024], 0.018), Finish::Black, 1.2, kg, &crate::kit::metal(1.0e8, 2.0e8, 0.4));
}

/// A battery with its caps, posts and cables.
pub(crate) fn battery(b: &mut Bench, mid: Vec3, kg: f32) {
    let mut m = boxed(mid, [0.085, 0.092, 0.125], 0.007).with(&boxed(mid - Vec3::Y * 0.098, [0.095, 0.008, 0.138], 0.004));
    for i in 0..6 {
        m.add(&turned(mid + Vec3::new(0.0, 0.090, -0.100 + 0.040 * i as f32), Vec3::Y, &[[0.0, 0.012], [0.010, 0.011], [0.012, 0.0]], 16));
    }
    for s in [-1.0f32, 1.0] {
        m.add(&turned(mid + Vec3::new(0.055, 0.090, 0.095 * s), Vec3::Y, &[[0.0, 0.016], [0.020, 0.014], [0.022, 0.0]], 16));
    }
    b.lump("battery", m, Finish::Black, kg, "battery");
}

/// The servo and its cylinder on the bulkhead.
pub(crate) fn servo(b: &mut Bench, foot: Vec3, r: f32) {
    b.lump("brake booster", turned(foot, Vec3::Z, &[[0.0, 0.0], [0.0, 0.93 * r], [0.045, r], [0.055, r], [0.105, 0.78 * r], [0.120, 0.05], [0.135, 0.034], [0.250, 0.032], [0.250, 0.0]], 44).with(&boxed(foot + Vec3::new(0.0, 0.052, 0.190), [0.026, 0.026, 0.050], 0.010)), Finish::Black, 7.0, "brake booster");
}

/// Pedals hanging before the bulkhead: (from the middle, half width) for each.
pub(crate) fn pedals(b: &mut Bench, u: f32, h: f32, k: &[[f32; 2]], on: &str) {
    let mut m = Mesh::default();
    for [y, w] in k {
        m.add(&boxed(Vec3::ZERO, [*w, 0.032, 0.006], 0.004).turned(Quat::from_rotation_x(-0.5)).moved(at(u, *y, h))).add(&Mesh::tube(&path(&[at(u - 0.006, *y, h + 0.015), at(u - 0.040, *y, h + 0.13), at(u - 0.055, *y, h + 0.25)], 0.02), 0.0070, 10));
        for i in 0..4 {
            m.add(&boxed(at(u + 0.007, *y, h - 0.018 + 0.012 * i as f32), [*w * 0.9, 0.0022, 0.003], 0.001));
        }
    }
    b.rides("pedals", m, Finish::Rubber, 2.0, on);
}

/// Pressed ribs across a panel, `x` the way over them, `wide` one rib and the next.
fn ribs(x: f32, wide: f32) -> f32 {
    ((x * TAU / wide).sin() * 3.0).clamp(-1.0, 1.0) * 0.006
}

/// A floor from `a` to `z`, `half` wide each side at `h`, with a tunnel `hump(u)` high.
pub(crate) fn floor(a: f32, z: f32, half: f32, h: f32, hump: impl Fn(f32) -> f32) -> Mesh {
    Mesh::grid(((z - a) / 0.024) as usize, (half * 84.0) as usize, |s, t| {
        let (u, y) = (a + (z - a) * s, half * (2.0 * t - 1.0));
        let flat = ease(0.23, 0.27, y.abs()) * ease(half, half - 0.06, y.abs()) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s);
        at(u, y, h + hump(u) * ease(0.22, 0.12, y.abs()) + ribs(y, 0.24) * flat)
    })
}

/// An upright ribbed panel across the car.
pub(crate) fn wall(u: f32, half: f32, lo: f32, hi: f32) -> Mesh {
    Mesh::grid(((hi - lo) / 0.02) as usize, (half * 84.0) as usize, |s, t| {
        let h = lo + (hi - lo) * s;
        at(u + ribs(h, 0.13) * ease(0.0, 0.1, s) * ease(1.0, 0.9, s), half * (2.0 * t - 1.0), h)
    })
}

/// The box round the top of a wheel: from `y[0]`, where its inner wall stands, out to `y[1]`;
/// `half` its half length, from `h[0]` up to `h[1]`.
pub(crate) fn wheel_box(u: f32, y: [f32; 2], half: f32, h: [f32; 2], round: f32) -> Mesh {
    let rim = |s: f32| {
        let (n, c) = (s * PI).sin_cos();
        (u - half * c.signum() * c.abs().powf(round), h[0] + (h[1] - h[0]) * n.max(0.0).powf(round))
    };
    Mesh::grid(48, 14, |s, t| { let (u, h) = rim(s); at(u, y[0] + (y[1] - y[0]) * t, h) })
        .with(&Mesh::grid(48, 12, |s, t| { let (u, k) = rim(s); at(u, y[0], h[0] + (k - h[0]) * t) }).flipped())
        .weld(1e-4)
}

/// A shallow channel across the car under or over a panel, ends at `half`.
pub(crate) fn cross_rib(u: f32, half: f32, wide: f32, tall: f32, line: impl Fn(f32) -> f32) -> Mesh {
    Mesh::grid((half * 74.0) as usize, 8, |s, t| {
        let y = half * (2.0 * s - 1.0);
        at(u + wide * (t * 2.0 - 1.0), y, line(y) - tall * ease(0.0, 0.22, t) * ease(1.0, 0.78, t))
    })
}

/// A front wheel on two arms with a coil between them, as the lump "front ~ corner": `y` where
/// the arms swing on the frame, upper then lower, `h` their heights there.
pub(crate) fn arms(b: &mut Bench, hub: f32, track: f32, y: [f32; 2], h: [f32; 2], discs: bool) {
    let g = "front ~ corner";
    let c = at(0.0, track * 0.5 - 0.085, hub);
    let (up, lo) = (c + Vec3::new(-0.055, 0.150, 0.0), c + Vec3::new(-0.050, -0.125, 0.0));
    b.lump("upper arm ~", rod(at(-0.10, y[0], h[0]), up, 0.016).with(&rod(at(0.11, y[0], h[0] - 0.010), up, 0.016)).with(&rod(at(-0.13, y[0], h[0]), at(0.14, y[0], h[0] - 0.010), 0.018)), Finish::Black, 3.8, g);
    b.lump("lower arm ~", rod(at(-0.11, y[1], h[1]), lo, 0.022).with(&rod(at(0.15, y[1], h[1]), lo, 0.022)).with(&rod(at(-0.14, y[1], h[1]), at(0.18, y[1], h[1]), 0.022)).with(&turned(at(0.0, y[1] + 0.16, h[1] - 0.030), Vec3::Y, &[[0.0, 0.0], [0.0, 0.070], [0.022, 0.074], [0.030, 0.066]], 32)), Finish::Black, 9.0, g);
    b.inner("steering knuckle ~", Mesh::tube(&path(&[lo, c - Vec3::X * 0.055, up], 0.01), 0.023, 14).with(&rod(c - Vec3::X * 0.06, c + Vec3::X * 0.07, 0.032)).with(&rod(c - Vec3::X * 0.05, c + Vec3::new(-0.06, -0.07, -0.13), 0.013)), Finish::Iron, 10.0, g);
    let foot = at(0.0, y[1] + 0.16, h[1] - 0.012);
    let head = at(0.0, y[1] + 0.13, h[1] + 0.300);
    b.inner("front spring ~", coil(foot, head, 0.058, 0.0085, 6.5), Finish::Black, 8.5, g);
    b.inner("front damper ~", rod(foot, foot.lerp(head, 0.6), 0.025).with(&rod(foot, head, 0.009)), Finish::Black, 2.2, g);
    let to = at(0.0, track * 0.5, hub);
    let brake = if discs {
        turned(to + Vec3::X * -0.085, Vec3::X, &[[0.0, 0.05], [0.0, 0.1505], [0.0125, 0.1505], [0.0125, 0.140], [0.0195, 0.140], [0.0195, 0.1505], [0.032, 0.1505], [0.032, 0.075], [0.06, 0.07], [0.06, 0.0]], 72).with(&boxed(to + Vec3::new(-0.07, 0.03, -0.125), [0.045, 0.075, 0.035], 0.012))
    } else {
        turned(to - Vec3::X * 0.090, Vec3::X, &[[0.0, 0.0], [0.0, 0.146], [0.012, 0.150], [0.030, 0.150], [0.034, 0.143], [0.040, 0.150], [0.052, 0.150], [0.056, 0.143], [0.084, 0.142], [0.090, 0.126], [0.092, 0.0]], 72)
    };
    b.inner("front brake ~", brake, Finish::Iron, 18.0, g);
}

/// The steering box on the left rail and the links to both wheels.
pub(crate) fn steering_gear(b: &mut Bench, u: f32, y: f32, h: f32, hub: f32, track: f32) {
    let (low, d) = (h - 0.13, u + 0.05);
    let end = |s: f32| at(0.13, s * (track * 0.5 - 0.145), hub - 0.07);
    b.lump("steering box", boxed(at(u, y, h), [0.048, 0.060, 0.090], 0.02).with(&rod(at(d, y, h), at(d, y - 0.02, low), 0.018)).with(&rod(at(d, y - 0.02, low), at(d, 0.02 - y, low), 0.014)).with(&rod(at(d, y - 0.04, low), end(1.0), 0.011)).with(&rod(at(d, 0.04 - y, low), end(-1.0), 0.011)), Finish::Iron, 22.0, "steering box");
}

/// Four wheels and their tyres. `rim` and `cap` are drawn round the origin, outside +x.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wheels(b: &mut Bench, tyre: crate::kit::Tyre, base: f32, track: [f32; 2], groups: [&str; 2], rim: (&Mesh, Finish, f32), cap: (&Mesh, Finish, f32), white: Option<[f32; 2]>, kg: f32) {
    let t = tyre.mesh();
    for (k, axle) in ["front", "rear"].into_iter().enumerate() {
        let to = at(base * k as f32, track[k] * 0.5, tyre.hub);
        b.lump(&format!("{axle} tyre ~"), t.clone().moved(to), Finish::Tyre, kg, groups[k]);
        if let Some([lo, hi]) = white {
            b.inner(&format!("{axle} tyre band ~"), tyre.band(lo, hi).moved(to), Finish::White, 0.1, groups[k]);
        }
        b.inner(&format!("{axle} wheel ~"), rim.0.clone().moved(to), rim.1, rim.2, groups[k]);
        b.inner(&format!("{axle} hub cap ~"), cap.0.clone().moved(to), cap.1, cap.2, groups[k]);
    }
}

/// A door's lining from `a` to `z`, `lo` to `hi`, its face at `y`: an armrest, pleats above a
/// plain kick panel, a pull and a winder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn casing(b: &mut Bench, name: &str, door: &str, y: f32, u: [f32; 2], h: [f32; 2], kg: f32) {
    let m = Mesh::grid(((h[1] - h[0]) / 0.010) as usize, ((u[1] - u[0]) / 0.0055) as usize, |t, s| {
        let (v, k) = (u[0] + (u[1] - u[0]) * s, h[0] + (h[1] - h[0]) * t);
        let rest = 0.050 * ease(0.54, 0.58, t) * ease(0.72, 0.67, t) * ease(0.20, 0.27, s) * ease(0.96, 0.90, s);
        let pleat = 0.0035 * (v * PI / 0.040).cos().abs().sqrt() * ease(0.26, 0.29, t) * ease(0.53, 0.50, t) * ease(0.03, 0.06, s) * ease(0.97, 0.94, s);
        let seam = 0.004 * (ease(0.010, 0.0, (t - 0.25).abs()) + ease(0.010, 0.0, (t - 0.78).abs()));
        at(v, y - rest - pleat + seam - 0.010 * ease(0.90, 1.0, t), k)
    });
    b.sheet(&format!("{name} ~"), m, Finish::Leather, 1.2, kg, &crate::kit::metal(1.9e8, 3.2e8, 0.6));
    b.weld(&format!("{name} ~"), door, 0.17, 0.10, 3.0);
    let p = |s: f32, t: f32, o: f32| at(u[0] + (u[1] - u[0]) * s, y - o, h[0] + (h[1] - h[0]) * t);
    let crank = turned(p(0.36, 0.40, 0.004), Vec3::NEG_X, &[[0.0, 0.024], [0.006, 0.024], [0.014, 0.014], [0.020, 0.0]], 28).with(&rod(p(0.36, 0.40, 0.016), p(0.36, 0.40, 0.024) + Vec3::new(0.0, -0.075, 0.030), 0.0055)).with(&turned(p(0.36, 0.40, 0.018) + Vec3::new(0.0, -0.075, 0.030), Vec3::NEG_X, &[[0.0, 0.010], [0.028, 0.012], [0.034, 0.0]], 20));
    let pull = turned(p(0.18, 0.70, 0.002), Vec3::NEG_X, &[[0.0, 0.020], [0.008, 0.018], [0.014, 0.0]], 24).with(&rod(p(0.18, 0.70, 0.014), p(0.18, 0.70, 0.020) + Vec3::Z * -0.080, 0.0060));
    b.rides(&format!("{name} winder ~"), crank.with(&pull), Finish::Chrome, 0.35, &format!("{name} ~"));
}

/// An oval silencer with its pipes on one side, following `line`; the box sits between `cut[0]`
/// and `cut[1]` behind the front axle.
pub(crate) fn exhaust(b: &mut Bench, n: &str, line: &[Vec3], cut: [f32; 2], oval: [f32; 2]) {
    let l = path(line, 0.012);
    let (front, rest): (Vec<Vec3>, Vec<Vec3>) = l.iter().partition(|p| -p.z < cut[0]);
    let (box_, tail): (Vec<Vec3>, Vec<Vec3>) = rest.into_iter().partition(|p| -p.z < cut[1]);
    let g = format!("exhaust {n}");
    b.lump(&format!("exhaust pipe {n}"), Mesh::tube(&front, 0.026, 18), Finish::Steel, 5.0, &g);
    b.lump(&format!("silencer {n}"), Mesh::sweep(&box_, &ellipse(oval[0], oval[1], 32), true, false, |_| Vec3::Y, |t| if !(0.02..0.98).contains(&t) { 0.5 } else { 1.0 }), Finish::Steel, 9.0, &g);
    b.lump(&format!("tail pipe {n}"), Mesh::tube(&tail, 0.024, 18), Finish::Steel, 4.5, &g);
}

pub(crate) fn smooth_min(a: f32, b: f32, r: f32) -> f32 {
    -crate::works::smooth_max(-a, -b, r)
}

/// Round dials on a panel, gathered as they are placed: faces, rims, and marks with needles.
pub(crate) struct Dials {
    pub faces: Mesh,
    pub rims: Mesh,
    pub marks: Mesh,
}

impl Dials {
    pub fn new() -> Self {
        Self { faces: Mesh::default(), rims: Mesh::default(), marks: Mesh::default() }
    }

    /// `at` on the panel, `face` toward the driver, a needle turned `turn` from upright.
    pub fn add(&mut self, at: Vec3, face: Vec3, r: f32, turn: f32) {
        let q = Quat::from_rotation_arc(Vec3::NEG_Z, face.normalize());
        let on = |a: f32, l: f32, d: f32| at + q * Vec3::new(-a.sin() * l, a.cos() * l, -d);
        self.faces.add(&turned(at, face, &[[0.0035, r], [0.0035, 0.0]], 48));
        self.rims.add(&hoop(at + face * 0.004, face, r, 0.0040, 0.0030));
        for i in 0..=20 {
            let a = -2.2 + 4.4 * i as f32 / 20.0;
            let long = if i % 5 == 0 { 0.22 } else { 0.11 };
            self.marks.add(&rod(on(a, r * 0.90, 0.0045), on(a, r * (0.90 - long), 0.0045), if i % 5 == 0 { 0.0010 } else { 0.0006 }));
        }
        self.marks.add(&rod(on(turn + PI, r * 0.15, 0.006), on(turn, r * 0.74, 0.006), 0.0011)).add(&turned(on(0.0, 0.0, 0.004), face, &[[0.0, 0.005], [0.004, 0.004], [0.005, 0.0]], 16));
    }

    pub fn fit(self, b: &mut Bench, on: &str) {
        b.rides("dials", self.faces, Finish::Dial, 0.8, on);
        b.rides("dial rims", self.rims, Finish::Chrome, 0.3, on);
        b.rides("dial marks", self.marks, Finish::White, 0.1, on);
    }
}

/// A steering wheel of `r` with `spokes`, and its column down to the bulkhead and the box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn helm(b: &mut Bench, mid: Vec3, axis: Vec3, r: f32, thick: f32, spokes: &[f32], foot: Vec3, toe: Vec3, rim: Finish) {
    let axis = axis.normalize();
    let up = (Vec3::Y - axis * axis.y).normalize();
    let side = up.cross(axis).normalize();
    let dir = |a: f32| up * a.cos() + side * a.sin();
    let mut w = hoop(mid, axis, r, thick, thick * 1.15);
    // the rim is notched behind for the fingers
    for i in 0..36 {
        w.add(&blob(Vec3::splat(thick * 0.55)).moved(mid + dir(i as f32 / 36.0 * TAU) * (r - thick * 0.35) - axis * thick * 0.75));
    }
    b.lump("steering wheel", w, rim, 1.9, "steering wheel");
    let mut arms = turned(mid - axis * 0.075, axis, &[[0.0, 0.0], [0.0, 0.034], [0.040, 0.044], [0.050, 0.046], [0.058, 0.040], [0.064, 0.022], [0.066, 0.0]], 44);
    for a in spokes {
        arms.add(&Mesh::sweep(&path(&[mid - axis * 0.036 + dir(*a) * 0.030, mid - axis * 0.026 + dir(*a) * 0.55 * r, mid - axis * 0.004 + dir(*a) * (r - 0.004)], 0.01), &ellipse(0.013, 0.0055, 14), true, false, |_| axis, |_| 1.0));
    }
    b.inner("steering wheel spokes", arms, Finish::Black, 1.0, "steering wheel");
    b.lump("steering column", rod(mid - axis * 0.070, foot, 0.026).with(&rod(foot, toe, 0.011)), Finish::Black, 6.0, "steering wheel");
    b.rides("stalks", rod(mid - axis * 0.095, mid - axis * 0.080 + side * 0.170 + up * 0.02, 0.0055).with(&rod(mid - axis * 0.095, mid - axis * 0.080 - side * 0.165 + up * 0.02, 0.0055)), Finish::Black, 0.2, "steering column");
}
