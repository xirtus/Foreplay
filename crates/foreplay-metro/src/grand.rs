// SPDX-License-Identifier: MPL-2.0
//! The grand station at the end of the line: one sweep of tiled vaults over a curve, as such a
//! station looked in the year it opened.
//!
//! The model is the closed loop station of 1904 under a New York park: shallow vaults of thin tile
//! that follow the bend, ribs edged in coloured glaze, leaded skylights, chandeliers of brass and
//! nickel, marble and brick below and faience name panels in the arches (Framberger,
//! "Architectural Designs for New York's First Subway", nycsubway.org). Its 240 ft of platform and
//! twelve vaults are kept roughly; bend, span and heights are ours, so that two tracks and today's
//! cars fit, and all ornament and the name are our own.
//!
//! Along the line x is ahead, z to the right, y = 0 the top of the rail. The line bends to the left.

use crate::laying::{Bed, Cut, SLAB, STONE, TILE, came, clip, patch, quad, run};
use crate::cartoon::{Cartoon, bright, ground};
use crate::letters::set_by_hand;
use crate::station::{INVERT, TRACK};
use crate::works::{Coat, Finish as F, Works, coat, luck, moved};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, tube};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Radius of the middle of the line.
pub const BEND: f64 = 100.0;
/// From rib to rib.
pub const BAY: f64 = 6.6;
pub const BAYS: usize = 11;
pub const PLATFORM: f64 = 1.136;
/// Edge of the platform: room for the ends of a 60 ft car on the bend.
pub const EDGE: f64 = TRACK + 1.80;
/// Wall behind the platform and wall across the tracks.
pub const WALL: f64 = 8.55;
pub const ACROSS: f64 = -4.10;
/// Where the vaults spring, and their crown between the ribs.
const SPRING: f64 = 2.40;
const RISE: f64 = 4.0;
/// Rise of the arches along the walls.
const ARCH: f64 = 1.95;
const RIB: f64 = 0.76;
/// How far ribs and piers stand out.
const PROUD: f64 = 0.20;
const HS: f64 = (BAY - RIB) * 0.5;
const ZC: f64 = (WALL + ACROSS) * 0.5;
const HALF: f64 = (WALL - ACROSS) * 0.5;

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

/// A place `s` along the line, `y` up and `z` to the right.
#[must_use]
pub fn bent(s: f64, y: f64, z: f64) -> DVec3 {
    let (a, r) = (s / BEND, BEND + z);
    v(r * a.sin(), y, r * a.cos() - BEND)
}
/// The turn of the line there.
#[must_use]
pub fn turned(s: f64) -> DMat3 {
    DMat3::from_rotation_y(s / BEND)
}
fn right(s: f64) -> DVec3 {
    turned(s) * DVec3::Z
}
/// Its name, which is nobody's.
pub const NAME: &str = "CROWN SQUARE";
/// Half the length of the station along the line.
#[must_use]
pub fn half_length() -> f64 {
    BAY * BAYS as f64 * 0.5 + RIB * 0.5
}

// ---- colours of the ware ----
pub(crate) struct Ware {
    pub cream: Coat,
    pub ivory: Coat,
    pub green: Coat,
    pub sea: Coat,
    pub brown: Coat,
    pub amber: Coat,
    pub cobalt: Coat,
    pub peacock: Coat,
    pub ruby: Coat,
    pub gilt: Coat,
    pub bed: Coat,
    pub white: Coat,
    pub verde: Coat,
    pub sienna: Coat,
    pub brass: Coat,
    pub nickel: Coat,
    pub lead: Coat,
}
pub(crate) const WARE: Ware = Ware {
    cream: ware(F::Faience, 0.70, 0.61, 0.44),
    ivory: ware(F::Faience, 0.80, 0.75, 0.62),
    green: ware(F::Faience, 0.016, 0.105, 0.052),
    sea: ware(F::Faience, 0.10, 0.30, 0.20),
    brown: ware(F::Faience, 0.20, 0.070, 0.020),
    amber: ware(F::Faience, 0.50, 0.22, 0.035),
    cobalt: ware(F::Faience, 0.014, 0.035, 0.22),
    peacock: ware(F::Faience, 0.012, 0.105, 0.13),
    ruby: ware(F::Faience, 0.32, 0.018, 0.020),
    gilt: ware(F::Gilt, 0.95, 0.62, 0.20),
    bed: ware(F::Concrete, 0.46, 0.42, 0.34),
    white: ware(F::Marble, 0.78, 0.76, 0.71),
    verde: ware(F::Marble, 0.035, 0.105, 0.070),
    sienna: ware(F::Marble, 0.70, 0.56, 0.42),
    brass: ware(F::Brass, 0.86, 0.57, 0.22),
    nickel: ware(F::Brass, 0.80, 0.74, 0.63),
    lead: ware(F::Brass, 0.13, 0.12, 0.11),
};
pub(crate) const fn ware(finish: F, r: f32, g: f32, b: f32) -> Coat {
    Coat { finish, color: Vec3::new(r, g, b) }
}
pub(crate) fn jewel(r: f32, g: f32, b: f32) -> Coat {
    coat(F::Jewel, r * 0.62, g * 0.62, b * 0.62)
}

// ---- the vault ----
/// Height of the arch along the wall over the springing.
fn arch(s: f64) -> f64 {
    ARCH * (1.0 - (s / HS).abs().min(1.0).powf(2.2))
}
/// Point of the vault between two ribs; `f` runs from 0 at the far wall to pi at the platform's.
fn vault(s: f64, f: f64) -> DVec3 {
    let h = f.sin();
    bent(s, SPRING + RISE * h + arch(s) * (1.0 - 0.86 * h), ZC - HALF * f.cos())
}
/// Lengths along the vault from wall to wall.
pub(crate) struct Way {
    f: Vec<f64>,
    pub long: f64,
}
impl Way {
    pub(crate) fn new(p: impl Fn(f64) -> DVec3) -> Self {
        let n = 2000;
        let mut far = vec![0.0];
        for i in 0..n {
            let g = |i: usize| p(PI * i as f64 / n as f64);
            far.push(far[i] + g(i).distance(g(i + 1)));
        }
        let long = far[n];
        // equal steps of length
        let mut f = Vec::with_capacity(n + 1);
        let mut k = 0;
        for i in 0..=n {
            let t = long * i as f64 / n as f64;
            while k + 1 < n && far[k + 1] < t {
                k += 1;
            }
            f.push(PI * (k as f64 + ((t - far[k]) / (far[k + 1] - far[k])).clamp(0.0, 1.0)) / n as f64);
        }
        Self { f, long }
    }
    pub(crate) fn at(&self, t: f64) -> f64 {
        let x = (t / self.long).clamp(0.0, 1.0) * (self.f.len() - 1) as f64;
        let i = (x as usize).min(self.f.len() - 2);
        self.f[i] + (self.f[i + 1] - self.f[i]) * (x - i as f64)
    }
}
/// Point and outward direction on a surface given by two numbers.
pub(crate) fn facing(p: impl Fn(f64, f64) -> DVec3, a: f64, b: f64, to: DVec3) -> (DVec3, DVec3) {
    let e = 1e-4;
    let n = (p(a + e, b) - p(a - e, b)).cross(p(a, b + e) - p(a, b - e)).normalize_or(DVec3::NEG_Y);
    let o = p(a, b);
    (o, if n.dot(to - o) < 0.0 { -n } else { n })
}

/// Opening of a skylight around the crown, by angle.
fn oculus(a: f64) -> DVec2 {
    let (c, s) = (a.cos(), a.sin());
    let r = (c.abs().powf(2.5) + s.abs().powf(2.5)).powf(-1.0 / 2.5);
    p2(1.62 * r * c, 3.30 * r * s)
}

fn vault_bay(w: &mut Works, sky: bool) {
    let k = &WARE;
    let way = Way::new(|f| vault(HS * 0.45, f));
    let to = v(0.0, 2.0, ZC);
    let at = |p: DVec2| facing(vault, p.x, way.at(p.y), to);
    let long = way.long;
    let mid = p2(0.0, long * 0.5);
    let mut b = Bed::new(&at, 0.5);
    // courses of colour along the ribs and the arches of the walls
    let (lo, hi) = (p2(-HS, 0.0), p2(HS, long));
    let band = 0.262;
    for (a, c, into) in [(lo, p2(lo.x, hi.y), DVec2::X), (p2(hi.x, lo.y), hi, DVec2::NEG_X)] {
        course(&mut b, w, [a, c], into);
    }
    for (a, c, into) in [(p2(lo.x + band, lo.y), p2(hi.x - band, lo.y), DVec2::Y), (p2(lo.x + band, hi.y), p2(hi.x - band, hi.y), DVec2::NEG_Y)] {
        course(&mut b, w, [a, c], into);
    }
    // thin tiles in herringbone
    let free = |p: Vec<DVec2>| {
        if !sky || p.len() < 3 {
            return p;
        }
        let c = p.iter().sum::<DVec2>() / p.len() as f64 - mid;
        // the edge of the opening is all but straight over the length of a tile
        let (q, n) = rim(c);
        clip(&p, mid + q + n * 0.30, n)
    };
    b.herringbone(w, lo + band, hi - band, 0.094, 3, free, |c, n| {
        let q = luck(n, 5);
        // a few come from another kiln
        if q > 0.965 { ware(F::Faience, 0.60, 0.47, 0.29) } else if q < 0.05 { ware(F::Faience, 0.74, 0.68, 0.54) } else if (c - mid).x.abs() > 9.0 { k.ivory } else { k.cream }
    });
    if sky {
        skylight(w, &mut b, &at, mid, &oculus);
    }
    b.done(w);
    // the shell itself: layers of tile in mortar, in pieces as they were laid
    let n = 18;
    for j in 0..n {
        let (a, c) = (long * f64::from(j) / f64::from(n), long * f64::from(j + 1) / f64::from(n));
        for i in 0..5 {
            let (x0, x1) = (-HS + HS * 0.4 * f64::from(i), -HS + HS * 0.4 * f64::from(i + 1));
            // round a skylight in smaller pieces, none of which reaches into its opening
            let clear = |lo: DVec2, hi: DVec2| {
                let near = mid.clamp(lo, hi) - mid;
                (near.x.abs() / 1.64).powf(2.5) + (near.y.abs() / 3.32).powf(2.5) > 1.0
            };
            if !sky || clear(p2(x0, a), p2(x1, c)) {
                w.add(patch(&at, p2(x0, a), p2(x1, c), [-0.26, -0.002], [4, 5]), k.bed);
                continue;
            }
            let part = |i: u32, j: u32| p2(x0 + (x1 - x0) * f64::from(i) / 8.0, a + (c - a) * f64::from(j) / 3.0);
            for (i, j) in (0..8).flat_map(|i| (0..3).map(move |j| (i, j))) {
                let (lo, hi) = (part(i, j), part(i + 1, j + 1));
                if clear(lo, hi) {
                    w.add(patch(&at, lo, hi, [-0.26, -0.002], [1, 2]), k.bed);
                }
            }
        }
    }
    if !sky {
        let (o, _) = at(mid);
        chandelier(w, o + DVec3::Y * 0.004);
    }
}

/// Bullnose, teeth and line, `0.262` wide in all.
pub(crate) fn course(b: &mut Bed, w: &mut Works, line: [DVec2; 2], into: DVec2) {
    let k = &WARE;
    b.row(w, line, into, [0.0, 0.052], 0.152, |_| k.green);
    b.row(w, line, into, [0.052, 0.076], 0.076, |_| k.gilt);
    b.teeth(w, line, into, [0.076, 0.186], 0.110, k.brown, k.ivory);
    b.row(w, line, into, [0.186, 0.210], 0.076, |_| k.gilt);
    b.row(w, line, into, [0.210, 0.262], 0.152, |_| k.green);
}

/// Nearest point of a skylight's edge, and the way out of it.
fn rim(c: DVec2) -> (DVec2, DVec2) {
    let mut a = c.y.atan2(c.x * 2.0);
    let mut step = 0.3;
    for _ in 0..24 {
        a = [a - step, a, a + step].into_iter().min_by(|x, y| oculus(*x).distance_squared(c).total_cmp(&oculus(*y).distance_squared(c))).unwrap_or(a);
        step *= 0.7;
    }
    let d = oculus(a + 1e-3) - oculus(a - 1e-3);
    (oculus(a), -d.normalize_or_zero().perp())
}

/// Petals, scales and borders of coloured glass in lead, under a bronze frame.
pub(crate) fn skylight(w: &mut Works, b: &mut Bed, at: &dyn Fn(DVec2) -> (DVec3, DVec3), mid: DVec2, oculus: &dyn Fn(f64) -> DVec2) {
    let k = &WARE;
    let on = |a: f64, t: f64| mid + oculus(a) * t;
    // tiles round the opening
    let n = 72;
    let ring = |i: u32, off: f64| {
        let a = TAU * f64::from(i) / f64::from(n);
        let d = oculus(a + 1e-3) - oculus(a - 1e-3);
        mid + oculus(a) - d.normalize_or_zero().perp() * off
    };
    for i in 0..n {
        for (d0, d1, c) in [(0.075, 0.135, k.green), (0.135, 0.158, k.gilt), (0.252, 0.300, k.green)] {
            b.tile(w, &[ring(i, d0), ring(i + 1, d0), ring(i + 1, d1), ring(i, d1)], TILE, c);
        }
        let (a, c) = (ring(i, 0.158), ring(i + 1, 0.158));
        let (e, f) = (ring(i, 0.252), ring(i + 1, 0.252));
        b.tile(w, &[a, c, (e + f) * 0.5], TILE, if i % 2 == 0 { k.cobalt } else { k.peacock });
        b.tile(w, &[a, (e + f) * 0.5, e], TILE, k.ivory);
        b.tile(w, &[c, f, (e + f) * 0.5], TILE, k.ivory);
    }
    // bronze frame, egg and bead
    let line: Vec<[DVec3; 3]> = (0..144).map(|i| {
        let a = TAU * f64::from(i) / 144.0;
        let d = oculus(a + 1e-3) - oculus(a - 1e-3);
        let out = -d.normalize_or_zero().perp();
        let (o, n) = at(mid + oculus(a));
        let q = at(mid + oculus(a) + out * 0.02).0 - o;
        [o, q.normalize_or_zero(), n]
    }).collect();
    w.add(run(&line, &[p2(-0.075, -0.05), p2(0.085, -0.02), p2(0.085, 0.012), p2(0.070, 0.026), p2(0.050, 0.030), p2(0.036, 0.046), p2(0.010, 0.056), p2(-0.018, 0.050), p2(-0.034, 0.034), p2(-0.044, 0.030), p2(-0.050, 0.012), p2(-0.072, 0.008)], true), k.brass);
    let bead = w.shape(lathe(&[p2(0.0, -0.013), p2(0.008, -0.011), p2(0.013, 0.0), p2(0.008, 0.011), p2(0.0, 0.013)], DVec3::ZERO, 8), F::Gilt);
    for l in &line {
        w.put(bead, k.gilt, l[0] - l[1] * 0.058 + l[2] * 0.016, DMat3::IDENTITY);
    }
    // the glass lies a hand's breadth back in its frame
    let deep = |p: DVec2| {
        let (o, n) = at(p);
        (o - n * 0.045, n)
    };
    let mut g = Bed::new(&deep, 0.6);
    let pane = Cut { joint: 0.004, thick: 0.004, bevel: 0.0, lean: 0.012 };
    let mut lines: Vec<(Vec<DVec2>, bool, f64)> = Vec::new();
    let whole = |t: f64| -> Vec<DVec2> { (0..96).map(|i| on(TAU * f64::from(i) / 96.0, t)).collect() };
    let tint = |c: [f32; 3], i: u32, spread: f64| {
        let q = (1.0 + (luck(i, 71) - 0.5) * spread) as f32;
        jewel(c[0] * q, c[1] * (2.0 - q).clamp(0.6, 1.3), c[2] * q)
    };
    let mut seed = 0;
    let mut flower = |g: &mut Bed, w: &mut Works, n: u32, t: [f64; 2], fat: f64, shift: f64, petal: [f32; 3], heart: [f32; 3], ground: [f32; 3]| {
        let d = TAU / f64::from(n);
        let half = |x: f64| d * 0.5 * fat * (PI * x.powf(0.72)).sin().max(0.0).powf(0.8);
        let steps = 9;
        for i in 0..n {
            seed += 1;
            let c = (f64::from(i) + shift) * d;
            let side = |s: f64, k: f64| -> Vec<DVec2> { (0..=steps).map(|j| { let x = f64::from(j) / f64::from(steps); on(c + s * half(x) * k, t[0] + (t[1] - t[0]) * (0.02 + 0.96 * if k < 1.0 { 0.12 + x * 0.62 } else { x })) }).collect() };
            let leaf = |k: f64| -> Vec<DVec2> { side(1.0, k).into_iter().chain(side(-1.0, k).into_iter().rev().skip(1)).collect() };
            // each petal in two glasses, the lighter one at its heart
            let (l, r) = (side(1.0, 1.0), side(-1.0, 1.0));
            let rib: Vec<DVec2> = (0..=steps).map(|j| on(c, t[0] + (t[1] - t[0]) * (0.02 + 0.96 * f64::from(j) / f64::from(steps)))).collect();
            for (k, s) in [l.clone(), r.clone()].into_iter().enumerate() {
                let p: Vec<DVec2> = s.into_iter().chain(rib.iter().rev().skip(1).copied()).collect();
                g.tile(w, &p, pane, tint(if k == 0 { petal } else { heart }, seed * 2 + k as u32, 0.35));
            }
            lines.push((leaf(1.0), true, 0.009));
            lines.push((rib, false, 0.005));
            // what is left between two petals
            let next = c + d;
            let other: Vec<DVec2> = (0..=steps).map(|j| { let x = f64::from(j) / f64::from(steps); on(next - half(x), t[0] + (t[1] - t[0]) * (0.02 + 0.96 * x)) }).collect();
            let (l0, o0) = (&l, &other);
            let m = steps as usize;
            let mut p: Vec<DVec2> = vec![on(c, t[1])];
            p.extend((0..=m).rev().map(|j| l0[j]));
            p.extend((0..=m).map(|j| o0[j]));
            p.push(on(next, t[1]));
            p.extend([0.75, 0.5, 0.25].map(|x| on(c + d * x, t[1])));
            g.tile(w, &p, pane, tint(ground, seed * 7 + 3, 0.5));
        }
    };
    flower(&mut g, w, 8, [0.075, 0.30], 0.93, 0.0, [0.95, 0.20, 0.16], [1.0, 0.52, 0.30], [0.10, 0.42, 0.16]);
    flower(&mut g, w, 16, [0.30, 0.60], 0.92, 0.5, [1.0, 0.70, 0.22], [1.0, 0.86, 0.50], [0.06, 0.34, 0.42]);
    flower(&mut g, w, 24, [0.645, 0.90], 0.90, 0.0, [0.62, 0.44, 0.95], [0.86, 0.78, 1.0], [0.95, 0.90, 0.66]);
    for (i, a) in (0..8).map(|i| (i, TAU * f64::from(i) / 8.0)) {
        g.tile(w, &[mid, on(a, 0.075), on(a + TAU / 16.0, 0.075), on(a + TAU / 8.0, 0.075)], pane, tint([1.0, 0.80, 0.30], i + 500, 0.3));
    }
    for (n, t, one, two) in [(64, [0.60, 0.645], [1.0, 0.42, 0.10], [0.10, 0.45, 0.22]), (72, [0.90, 1.0], [0.08, 0.20, 0.85], [1.0, 0.74, 0.25])] {
        for i in 0..n {
            let (a, c) = (TAU * f64::from(i) / f64::from(n), TAU * f64::from(i + 1) / f64::from(n));
            g.tile(w, &[on(a, t[0]), on(c, t[0]), on(c, t[1]), on(a, t[1])], pane, tint(if i % 2 == 0 { one } else { two }, i + 900, 0.4));
            lines.push((vec![on(a, t[0]), on(a, t[1])], false, 0.006));
        }
    }
    for t in [0.075, 0.30, 0.60, 0.645, 0.90] {
        lines.push((whole(t), true, 0.013));
    }
    g.done(w);
    let mut lead = PieceMesh::default();
    for (l, shut, wide) in &lines {
        join(&mut lead, &came(&deep, l, *wide, 0.0095, *shut));
    }
    w.add(lead, k.lead);
    // ribs of bronze that carry it, and the dark lid of the light shaft
    let reach = p2(oculus(0.0).x, oculus(FRAC_PI_2).y);
    w.add(patch(&deep, mid - reach, mid + reach, [-0.30, -0.22], [6, 10]), k.bed);
    let (o, _) = deep(mid);
    let long = reach.y * 0.47;
    for y in if long > 1.0 { vec![-long, 0.0, long] } else { vec![0.0] } {
        w.lamps.push(crate::works::Lamp { center: o + v(0.0, -0.02 - 0.11 * f64::abs(y), y), half_u: v(reach.x * 0.71, 0.0, 0.0), half_v: v(0.0, 0.0, long.max(reach.y * 0.38) * 0.40), light: Vec3::new(5.6, 4.6, 3.7) });
    }
}

// ---- lamps ----
/// A bulb under a tulip of opal glass, hanging down from its cap at the origin: metal, shade, bulb.
pub(crate) fn tulip() -> [PieceMesh; 3] {
    let cap = lathe(&[p2(0.0, -0.030), p2(0.020, -0.030), p2(0.026, -0.018), p2(0.024, 0.0), p2(0.012, 0.012), p2(0.0, 0.014)], DVec3::ZERO, 16);
    // eight-lobed shade with a turned-out lip: outside, then back up the inside
    let (sides, line) = (48, [(0.024, -0.012), (0.040, -0.032), (0.058, -0.062), (0.064, -0.092), (0.070, -0.112), (0.084, -0.126), (0.0815, -0.1285), (0.067, -0.114), (0.061, -0.092), (0.055, -0.063), (0.037, -0.034), (0.021, -0.014)]);
    let n = line.len();
    let p = |i: usize, j: usize| {
        let (r, y): (f64, f64) = line[i % n];
        let a = TAU * (j % sides) as f64 / sides as f64;
        let lobe = 1.0 + (0.11 * ((-y - 0.03) / 0.10).clamp(0.0, 1.0)) * (a * 8.0).cos();
        v(r * lobe * a.cos(), y + 0.010 * (a * 8.0).cos() * ((-y - 0.10) / 0.03).clamp(0.0, 1.0), r * lobe * a.sin())
    };
    let mut m = PieceMesh::default();
    let mid = v(0.0, -0.06, 0.0);
    for i in 0..n {
        for j in 0..sides {
            let q = [p(i, j), p(i, j + 1), p(i + 1, j + 1), p(i + 1, j)];
            let nor = |i: usize, j: usize| {
                let t = (p(i, j + 1) - p(i, j + sides - 1)).cross(p(i + 1, j) - p(i + n - 1, j)).normalize_or_zero();
                let out = (p(i, j) - mid) * v(1.0, 0.0, 1.0);
                let way = if (5..=5).contains(&(i % n)) { DVec3::NEG_Y } else if i % n < 6 { out } else { -out };
                if t.dot(way) < 0.0 { -t } else { t }
            };
            let id = [(q[0], nor(i, j)), (q[1], nor(i, j + 1)), (q[2], nor(i + 1, j + 1)), (q[3], nor(i + 1, j))].map(|(q, n)| crate::works::vert(&mut m, q, n, DVec2::ZERO));
            crate::works::face(&mut m, [id[0], id[1], id[2]]);
            crate::works::face(&mut m, [id[0], id[2], id[3]]);
        }
    }
    let bulb = lathe(&[p2(0.0, -0.118), p2(0.012, -0.114), p2(0.024, -0.098), p2(0.027, -0.080), p2(0.020, -0.054), p2(0.012, -0.036), p2(0.0, -0.034)], DVec3::ZERO, 16);
    [cap, m, bulb]
}
pub(crate) const OPAL: Coat = ware(F::Lamp, 4.2, 3.3, 2.05);
pub(crate) const BULB: Coat = ware(F::Lamp, 16.0, 11.5, 6.0);

/// A pointed leaf, arched along its length: base at the origin, tip towards +X.
pub(crate) fn leaf(long: f64, wide: f64, droop: f64) -> PieceMesh {
    let (nu, nv) = (10, 4);
    let at = |p: DVec2| {
        let half = wide * 0.5 * (PI * p.x.clamp(0.001, 0.999).powf(0.62)).sin().powf(0.85);
        let o = v(p.x * long, -droop * p.x * p.x + 0.12 * long * (PI * p.x).sin() - p.y.abs() * wide * 0.12, p.y * half);
        (o, DVec3::Y)
    };
    patch(&at, p2(0.0, -1.0), p2(1.0, 1.0), [0.0, 0.0022], [nu, nv])
}

/// Five arms of nickel and brass with flowers, hanging from the crown of a vault at `at`.
fn chandelier(w: &mut Works, at: DVec3) {
    let k = &WARE;
    let drop = 1.42;
    // plaster-like rose of brass, stem, body
    let mut metal = lathe(&[p2(0.0, 0.03), p2(0.0, -0.095), p2(0.022, -0.09), p2(0.03, -0.06), p2(0.085, -0.045), p2(0.10, -0.028), p2(0.15, -0.024), p2(0.165, -0.008), p2(0.19, 0.0), p2(0.19, 0.03), p2(0.0, 0.03)], DVec3::ZERO, 40);
    join(&mut metal, &tube(&[v(0.0, -0.05, 0.0), v(0.0, -drop, 0.0)], 0.011, 12));
    join(&mut metal, &lathe(&[p2(0.0, -drop - 0.33), p2(0.012, -drop - 0.325), p2(0.018, -drop - 0.30), p2(0.008, -drop - 0.285), p2(0.034, -drop - 0.25), p2(0.060, -drop - 0.19), p2(0.050, -drop - 0.13), p2(0.026, -drop - 0.10), p2(0.045, -drop - 0.075), p2(0.075, -drop - 0.05), p2(0.078, -drop - 0.035), p2(0.040, -drop - 0.01), p2(0.024, -drop + 0.06), p2(0.032, -drop + 0.10), p2(0.018, -drop + 0.14), p2(0.0, -drop + 0.145)], DVec3::ZERO, 32));
    for y in [-0.42, -0.84] {
        join(&mut metal, &lathe(&[p2(0.0, y - 0.045), p2(0.014, y - 0.04), p2(0.030, y - 0.012), p2(0.030, y + 0.012), p2(0.014, y + 0.04), p2(0.0, y + 0.045)], DVec3::ZERO, 20));
    }
    w.add(moved(metal, DMat3::IDENTITY, at), k.nickel);
    let mut arm = PieceMesh::default();
    let curve: Vec<DVec3> = (0..=28).map(|i| {
        let t = f64::from(i) / 28.0;
        // out, down, and up into a crook the lamp hangs from
        v(0.05 + 0.50 * t + 0.045 * (TAU * t).sin(), -drop - 0.06 - 0.155 * (PI * (t * 1.35).min(1.0)).sin() + 0.17 * (t - 0.42).max(0.0).powf(1.3), 0.0)
    }).collect();
    join(&mut arm, &tube(&curve, 0.0085, 10));
    let scroll: Vec<DVec3> = (0..=34).map(|i| {
        let t = f64::from(i) / 34.0;
        let (r, a) = (0.085 * (1.0 - t * 0.86), 0.6 + t * 9.6);
        v(0.245 + r * a.cos(), -drop - 0.085 + r * a.sin(), 0.0)
    }).collect();
    join(&mut arm, &tube(&scroll, 0.0048, 8));
    let tip = curve[28];
    for (x, l, a) in [(0.10, 0.16, 0.5), (0.24, 0.13, -0.6), (0.40, 0.12, 0.7)] {
        let o = curve[(x * 28.0 / 0.55_f64).min(27.0) as usize];
        join(&mut arm, &moved(leaf(l, l * 0.42, l * 0.25), DMat3::from_rotation_z(a) * DMat3::from_rotation_x(0.3), o));
    }
    for i in 0..6 {
        join(&mut arm, &moved(leaf(0.052, 0.030, 0.034), DMat3::from_rotation_y(TAU * f64::from(i) / 6.0), tip + v(0.0, -0.006, 0.0)));
    }
    let arm = w.shape(moved(arm, DMat3::IDENTITY, v(0.0, drop, 0.0)), F::Brass);
    let tip = tip + v(0.0, drop - 0.012, 0.0);
    let parts = tulip();
    let shapes = [w.shape(parts[0].clone(), F::Brass), w.shape(parts[1].clone(), F::Lamp), w.shape(parts[2].clone(), F::Lamp)];
    // a ring of eight, and over it one of four, smaller
    for (n, y, size, turn) in [(8, -drop, 1.0, 0.2), (4, -0.80, 0.74, 0.5)] {
        for i in 0..n {
            let t = DMat3::from_rotation_y(TAU * f64::from(i) / f64::from(n) + turn);
            let s = t * size;
            w.put(arm, k.brass, at + v(0.0, y, 0.0), s);
            for (q, c) in shapes.iter().zip([k.brass, OPAL, BULB]) {
                w.put(*q, c, at + v(0.0, y, 0.0) + s * tip, t * (0.5 + 0.5 * size) * 1.15);
            }
        }
    }
    // strings of glass drops from the upper ring to the lower
    let drop_ = w.shape(lathe(&[p2(0.0, -0.013), p2(0.006, -0.009), p2(0.0085, 0.0), p2(0.005, 0.008), p2(0.0, 0.011)], DVec3::ZERO, 7), F::Glass);
    for i in 0..8 {
        let a = TAU * f64::from(i) / 8.0 + 0.2;
        let (p, q) = (v(0.07 * a.cos(), -0.80, -0.07 * a.sin()), v(0.36 * a.cos(), -drop + 0.03, -0.36 * a.sin()));
        for j in 0..=18 {
            let t = f64::from(j) / 18.0;
            w.put(drop_, ware(F::Glass, 1.0, 1.0, 1.0), at + p.lerp(q, t) - DVec3::Y * 0.10 * (PI * t).sin(), DMat3::from_rotation_y(f64::from(j)));
        }
    }
    let glow = Vec3::new(40.0, 30.0, 18.5);
    let o = at - DVec3::Y * (drop + 0.02);
    w.lamps.push(crate::works::Lamp { center: o - DVec3::Y * 0.36, half_u: v(0.40, 0.0, 0.0), half_v: v(0.0, 0.0, 0.40), light: glow });
    w.lamps.push(crate::works::Lamp { center: o + DVec3::Y * 0.02, half_u: v(0.0, 0.0, 0.55), half_v: v(0.55, 0.0, 0.0), light: glow * 0.20 });
}

// ---- ribs and piers ----
fn rib(w: &mut Works) {
    let k = &WARE;
    let (a, h) = (HALF - PROUD, RISE - PROUD);
    let low = |s: f64, f: f64| bent(s, SPRING + h * f.sin(), ZC - a * f.cos());
    let way = Way::new(|f| low(0.0, f));
    let to = v(0.0, 1.0, ZC);
    let at = |p: DVec2| facing(low, p.x, way.at(p.y), to);
    let (long, r) = (way.long, RIB * 0.5);
    let mut b = Bed::new(&at, 0.5);
    for s in [-1.0, 1.0] {
        let line = [p2(s * r, 0.0), p2(s * r, long)];
        let into = DVec2::X * -s;
        b.row(w, line, into, [0.0, 0.055], 0.152, |_| k.green);
        b.row(w, line, into, [0.055, 0.078], 0.076, |_| k.gilt);
        b.teeth(w, line, into, [0.078, 0.150], 0.080, k.cobalt, k.ivory);
        b.row(w, line, into, [0.150, 0.172], 0.076, |_| k.gilt);
    }
    // lozenges within lozenges between them
    let x = r - 0.172;
    let n = (long / (x * 2.0)).round();
    let d = long / n * 0.5;
    for i in 0..n as u32 {
        let c = p2(0.0, (f64::from(i) * 2.0 + 1.0) * d);
        let turn = [p2(1.0, 0.0), p2(0.0, 1.0), p2(-1.0, 0.0), p2(0.0, -1.0)];
        let point = |j: usize, t: f64| c + turn[j % 4] * p2(x, d) * t;
        for j in 0..4 {
            let corner = c + (turn[j] + turn[(j + 1) % 4]) * p2(x, d);
            b.tile(w, &[point(j, 1.0), corner, point(j + 1, 1.0)], TILE, k.green);
            for (t0, t1, q) in [(1.0, 0.80, k.ivory), (0.80, 0.70, k.gilt), (0.70, 0.40, if i % 2 == 0 { k.brown } else { k.sea })] {
                b.tile(w, &[point(j, t0), point(j + 1, t0), point(j + 1, t1), point(j, t1)], TILE, q);
            }
        }
        b.tile(w, &[point(0, 0.40), point(1, 0.40), point(2, 0.40), point(3, 0.40)], TILE, if i % 2 == 0 { k.gilt } else { k.amber });
    }
    b.done(w);
    // the sides, up to the vault
    for s in [-1.0, 1.0] {
        let side = |p: DVec2| {
            let f = way.at(p.y);
            let q = p.x / PROUD;
            (bent(s * r, SPRING + (h + PROUD * q) * f.sin(), ZC - (a + PROUD * q) * f.cos()), turned(s * r) * DVec3::X * s)
        };
        let mut b = Bed::new(&side, 0.5);
        let line = [p2(0.0, 0.0), p2(0.0, long)];
        b.row(w, line, DVec2::X, [0.0, 0.050], 0.152, |_| k.green);
        b.row(w, line, DVec2::X, [0.050, PROUD], 0.076, |i| if i % 8 == 0 { k.amber } else { k.cream });
        b.done(w);
    }
    let stones = 26;
    for i in 0..stones {
        let (y0, y1) = (long * f64::from(i) / f64::from(stones), long * f64::from(i + 1) / f64::from(stones));
        w.add(patch(&at, p2(-r + 0.002, y0), p2(r - 0.002, y1), [-0.46, -0.002], [2, 3]), k.bed);
    }
    for (z, s, floor) in [(WALL, -1.0, PLATFORM), (ACROSS, 1.0, INVERT)] {
        pier(w, z, s, floor);
    }
}

/// Section of a cap: (out, up) from a wall.
pub(crate) fn cap(out: f64, high: f64) -> Vec<DVec2> {
    [(0.0, 0.0), (0.12, 0.0), (0.12, 0.10), (0.28, 0.14), (0.34, 0.22), (0.30, 0.30), (0.42, 0.36), (0.62, 0.42), (0.80, 0.54), (0.86, 0.66), (0.96, 0.68), (1.0, 0.72), (1.0, 0.92), (0.95, 1.0), (0.0, 1.0)].iter().map(|(x, y)| p2(x * out, y * high)).collect()
}
pub(crate) fn foot(out: f64, high: f64) -> Vec<DVec2> {
    [(0.0, 0.0), (1.0, 0.0), (1.0, 0.50), (0.94, 0.56), (0.80, 0.60), (0.72, 0.66), (0.74, 0.74), (0.62, 0.82), (0.40, 0.90), (0.28, 1.0), (0.0, 1.0)].iter().map(|(x, y)| p2(x * out, y * high)).collect()
}
/// Round three sides of a pier: stops for [`run`], mitred at the corners.
fn round_pier(z: f64, s: f64, y: f64, grow: f64) -> Vec<[DVec3; 3]> {
    let (r, p) = (RIB * 0.5 + grow, PROUD + grow);
    let t = |x: f64, z: f64| turned(0.0) * v(x, 0.0, z);
    let o = |x: f64, d: f64| bent(0.0, y, z) + t(x, s * d);
    vec![
        [o(-r, -0.03), t(-1.0, 0.0), DVec3::Y],
        [o(-r, p), t(-1.0, s), DVec3::Y],
        [o(r, p), t(1.0, s), DVec3::Y],
        [o(r, -0.03), t(1.0, 0.0), DVec3::Y],
    ]
}

/// Pier under a rib at the wall `z`, facing `s`.
fn pier(w: &mut Works, z: f64, s: f64, floor: f64) {
    let k = &WARE;
    let r = RIB * 0.5;
    let front = z + s * PROUD;
    let base = PLATFORM.max(floor);
    // core
    let mut y = floor - if floor > 0.0 { 0.30 } else { 0.0 };
    while y < SPRING - 0.01 {
        let y1 = (y + 0.92).min(SPRING);
        let y1 = if SPRING - y1 < 0.3 { SPRING } else { y1 };
        w.block(v(-r + 0.002, y, (front - s * 0.002).min(z - s * 0.42)), v(r - 0.002, y1, (front - s * 0.002).max(z - s * 0.42)), 0.0, k.bed);
        y = y1;
    }
    w.add(run(&round_pier(z, s, base, 0.0), &foot(0.055, 0.24), false), k.verde);
    w.add(run(&round_pier(z, s, SPRING - 0.27, 0.0), &cap(0.085, 0.27), false), k.white);
    // beads and a row of small leaves under the cap
    let bead = w.shape(lathe(&[p2(0.0, -0.011), p2(0.008, -0.008), p2(0.011, 0.0), p2(0.008, 0.008), p2(0.0, 0.011)], DVec3::ZERO, 8), F::Gilt);
    let n = (RIB / 0.030) as i32;
    for i in 0..n {
        w.stand(bead, k.gilt, v(-r + (f64::from(i) + 0.5) * RIB / f64::from(n), SPRING - 0.285, front + s * 0.008), 0.0);
    }
    if floor < 0.0 {
        // below the platform's height nobody looks but the driver
        let at = |p: DVec2| (v(p.x, p.y, front), DVec3::Z * s);
        let mut b = Bed::new(&at, 0.5);
        for i in 0..11 {
            let y = floor + (base - floor) * f64::from(i) / 11.0;
            b.row(w, [p2(-r, y), p2(r, y)], DVec2::Y, [0.0, (base - floor) / 11.0], 0.152, |_| k.green);
        }
        b.done(w);
    }
    let (y0, y1) = (base + 0.24, SPRING - 0.31);
    let at = |p: DVec2| (v(p.x, p.y, front), DVec3::Z * s);
    let mut b = Bed::new(&at, 0.5);
    for t in [-1.0, 1.0] {
        b.row(w, [p2(t * r, y0), p2(t * r, y1)], DVec2::X * -t, [0.0, 0.055], 0.152, |_| k.green);
        b.row(w, [p2(t * r, y0), p2(t * r, y1)], DVec2::X * -t, [0.055, 0.078], 0.076, |_| k.gilt);
    }
    // a long panel of mosaic: a stem with leaves and flowers climbing it
    let (hx, m) = (r - 0.078, (y0 + y1) * 0.5);
    let vine = climbing(hx, y1 - y0);
    b.mosaic(p2(-hx, y0), p2(hx, y1), 0.0128, STONE, |p| Some(vine.at(p - p2(0.0, y0)).unwrap_or(if (p.x.abs() - hx).abs() < 0.014 || (p.y - m).abs() > (y1 - y0) * 0.5 - 0.014 { k.gilt } else { ground(p, k.peacock) })));
    b.done(w);
    for t in [-1.0, 1.0] {
        let side = |p: DVec2| (v(t * r, p.y, z + s * p.x), DVec3::X * t);
        let mut b = Bed::new(&side, 0.5);
        b.row(w, [p2(PROUD, y0), p2(PROUD, y1)], DVec2::NEG_X, [0.0, 0.055], 0.152, |_| k.green);
        b.row(w, [p2(PROUD, y0), p2(PROUD, y1)], DVec2::NEG_X, [0.055, PROUD], 0.076, |_| k.cream);
        b.done(w);
    }
    sconce(w, v(0.0, base + 1.02 + 0.16, front), s);
}

/// Bracket with one tulip on a pier.
fn sconce(w: &mut Works, at: DVec3, s: f64) {
    let k = &WARE;
    let turn = DMat3::from_rotation_y(if s > 0.0 { -FRAC_PI_2 } else { FRAC_PI_2 });
    let mut m = moved(lathe(&[p2(0.0, 0.0), p2(0.062, 0.0), p2(0.062, 0.008), p2(0.045, 0.016), p2(0.030, 0.020), p2(0.022, 0.038), p2(0.0, 0.044)], DVec3::ZERO, 28), DMat3::from_rotation_z(-FRAC_PI_2), DVec3::ZERO);
    let curve: Vec<DVec3> = (0..=24).map(|i| { let t = f64::from(i) / 24.0; v(0.02 + 0.185 * t, -0.075 * (PI * (t * 1.25).min(1.0)).sin() + 0.21 * t * t, 0.0) }).collect();
    join(&mut m, &tube(&curve, 0.0075, 10));
    let scroll: Vec<DVec3> = (0..=30).map(|i| { let t = f64::from(i) / 30.0; let (r, a) = (0.050 * (1.0 - 0.84 * t), 2.4 - t * 8.6); v(0.075 + r * a.cos(), -0.115 + r * a.sin(), 0.0) }).collect();
    join(&mut m, &tube(&scroll, 0.0042, 8));
    for (x, a) in [(0.05, -0.9), (0.10, 0.8), (0.16, 1.2)] {
        join(&mut m, &moved(leaf(0.085, 0.036, 0.02), DMat3::from_rotation_z(a), curve[(x / 0.205 * 24.0) as usize]));
    }
    let tip = curve[24];
    for i in 0..6 {
        join(&mut m, &moved(leaf(0.048, 0.028, 0.030), DMat3::from_rotation_y(TAU * f64::from(i) / 6.0), tip));
    }
    w.add(moved(m, turn, at), k.brass);
    let parts = tulip();
    let o = at + turn * (tip + v(0.0, -0.010, 0.0));
    for (p, c) in parts.into_iter().zip([k.brass, OPAL, BULB]) {
        w.add(moved(p, turn, o), c);
    }
    w.lamps.push(crate::works::Lamp { center: o - DVec3::Y * 0.15, half_u: v(0.075, 0.0, 0.0), half_v: v(0.0, 0.0, 0.075), light: Vec3::new(80.0, 59.0, 35.0) });
}

// ---- pictures in mosaic ----
/// A stem climbing a pier, `hx` to each side and `high`.
fn climbing(hx: f64, high: f64) -> Cartoon {
    let k = &WARE;
    let mut c = Cartoon::default();
    let n = 60;
    let turns = 1.5;
    let x = |t: f64| hx * 0.42 * (TAU * turns * t).sin();
    let line: Vec<DVec2> = (0..=n).map(|i| { let t = f64::from(i) / f64::from(n); p2(x(t), 0.05 + t * (high - 0.14)) }).collect();
    for i in 1..10 {
        let t = f64::from(i) / 10.0;
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let p = p2(x(t), 0.05 + t * (high - 0.14));
        c.leaf(p, p + p2(s * hx * 0.62, 0.055), 0.050, 0.12 * s, if i % 3 == 0 { k.sea } else { bright(k.green) });
    }
    c.stroke(line, vec![0.0085; n as usize + 1], k.gilt);
    for i in 0..3 {
        let t = (f64::from(i) + 0.5) / 3.0;
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        c.flower(p2(s * hx * 0.40, 0.05 + t * (high - 0.14)), hx * 0.36, 6, 0.2, [k.ruby, k.ivory, k.amber][i as usize], k.gilt);
    }
    c
}

/// What fills the arch of a wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Panel {
    Garland,
    Urn,
    Name,
    Door,
}

const PANEL_FOOT: f64 = 2.62;
/// Size of a name tablet.
pub(crate) const TABLET: DVec2 = DVec2::new(2.94, 0.62);

pub(crate) fn picture(kind: Panel) -> Cartoon {
    let k = &WARE;
    let mut c = Cartoon::default();
    let blooms = [k.ruby, k.ivory, bright(k.cobalt)];
    for s in [-1.0, 1.0] {
        let turn = |a: f64| if s > 0.0 { a } else { PI - a };
        match kind {
            Panel::Garland | Panel::Door => {
                c.scroll(p2(s * 0.10, 0.12), turn(0.25), 0.58, s, 2.3, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[0]);
                c.scroll(p2(s * 1.02, 0.14), turn(-0.05), 0.46, s, 2.3, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[1]);
                c.scroll(p2(s * 1.80, 0.12), turn(-0.05), 0.30, s, 2.2, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[2]);
            }
            Panel::Urn => {
                c.scroll(p2(s * 0.12, 0.42), turn(0.9), 0.56, -s, 2.3, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[1]);
                c.scroll(p2(s * 1.12, 0.10), turn(0.45), 0.43, s, 2.3, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[2]);
                c.scroll(p2(s * 1.86, 0.10), turn(0.0), 0.28, s, 2.2, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[0]);
            }
            Panel::Name => {
                c.scroll(p2(s * 1.62, 0.12), turn(0.0), 0.36, s, 2.3, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[0]);
                c.scroll(p2(s * 0.12, 1.00), turn(0.25), 0.27, s, 2.2, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[1]);
                c.scroll(p2(s * 0.70, 0.98), turn(-0.1), 0.20, s, 2.0, [bright(k.green), k.sea, k.gilt, k.ivory, k.amber], blooms[2]);
            }
        }
    }
    if kind == Panel::Name {
        return c;
    }
    // an urn, or a palmette, in the middle
    if kind == Panel::Urn {
        for (y, r) in [(0.03, 0.12), (0.07, 0.05), (0.13, 0.06), (0.22, 0.17), (0.32, 0.21), (0.40, 0.17)] {
            c.stroke(vec![p2(-r, y), p2(r, y)], vec![0.045, 0.045], if y > 0.1 && y < 0.38 { k.amber } else { k.gilt });
        }
        for (i, b) in [k.ruby, k.ivory, bright(k.cobalt), k.ivory, k.ruby].into_iter().enumerate() {
            let a = FRAC_PI_2 + (i as f64 - 2.0) * 0.55;
            c.stroke(vec![p2(0.0, 0.42), p2(0.0, 0.42) + DVec2::from_angle(a) * 0.50], vec![0.012, 0.009], bright(k.green));
            c.flower(p2(0.0, 0.42) + DVec2::from_angle(a) * 0.52, 0.15, 8, a, b, k.gilt);
        }
    } else {
        for i in -3i32..=3 {
            let a = FRAC_PI_2 + f64::from(i) * 0.42;
            let l = 0.92 - 0.13 * f64::from(i.abs());
            c.leaf(p2(0.0, 0.10), p2(0.0, 0.10) + DVec2::from_angle(a) * l, 0.15, 0.10 * f64::from(-i.signum()), if i % 2 == 0 { k.sea } else { k.gilt });
        }
        c.flower(p2(0.0, 0.16), 0.17, 8, 0.0, k.ruby, k.gilt);
    }
    c
}

/// A wall with an arch over it: the plane it lies in and the heights that matter.
pub(crate) struct Face<'a> {
    /// Along the wall and up.
    pub at: &'a dyn Fn(DVec2) -> (DVec3, DVec3),
    /// Half its width.
    pub half: f64,
    pub base: f64,
    /// Where the arch springs, and its height over that along the wall.
    pub spring: f64,
    pub arch: &'a dyn Fn(f64) -> f64,
    /// Foot of the masonry; tiled down to there when it lies below the base.
    pub low: f64,
    /// Half the width of a way through.
    pub door: Option<f64>,
}

/// Wall of a bay of the station at `z`, looking towards `s`.
fn wall_bay(w: &mut Works, z: f64, s: f64, kind: Panel, name: &str) {
    let at = |p: DVec2| (bent(p.x, p.y, z), right(p.x) * s);
    let low = if s > 0.0 { INVERT } else { PLATFORM - 0.30 };
    wall(w, &Face { at: &at, half: HS, base: PLATFORM, spring: SPRING, arch: &arch, low, door: (kind == Panel::Door).then_some(DOOR) }, kind, name);
}

/// Marble, frieze, picture and masonry of a wall.
pub(crate) fn wall(w: &mut Works, f: &Face, kind: Panel, name: &str) {
    let k = &WARE;
    let (at, base, x) = (f.at, f.base, f.half);
    let mut b = Bed::new(at, 0.45);
    let open = |p: DVec2| f.door.is_some_and(|d| in_door(p2(p.x, p.y - base), d + 0.15));
    let cuts: Vec<[f64; 2]> = f.door.map_or(vec![[-x, x]], |d| vec![[-x, -d - 0.16], [d + 0.16, x]]);
    if f.low < base - 1.0 {
        // across the tracks the wall goes down to the stone
        for i in 0..11 {
            let h = (base - f.low) / 11.0;
            let y = f.low + h * f64::from(i);
            let q = if i % 2 == 0 { 0.0 } else { 0.076 };
            b.row(w, [p2(-x - q, y), p2(x + q, y)], DVec2::Y, [0.0, h], 0.152, |_| k.green);
        }
    }
    let stops = |a: f64, c: f64, y: f64| -> Vec<[DVec3; 3]> { (0..=12).map(|i| { let (o, n) = at(p2(a + (c - a) * f64::from(i) / 12.0, y)); [o, n, DVec3::Y] }).collect() };
    let (dado, frieze, lunette) = (base + 1.164, base + 1.294, base + PANEL_FOOT - PLATFORM);
    for [a, c] in &cuts {
        let (a, c) = (*a, *c);
        w.add(run(&stops(a, c, base), &foot(0.05, 0.22), false), k.verde);
        // slabs of marble, opened like a book, in frames
        let (y0, y1) = (base + 0.22, dado);
        let n = ((c - a) / 0.98).round().max(1.0) as u32;
        let wide = (c - a) / f64::from(n);
        for i in 0..n {
            let (l, r) = (a + wide * f64::from(i), a + wide * f64::from(i + 1));
            let (lo, hi) = (p2(l, y0), p2(r, y1));
            let e = 0.075;
            for p in [[lo, p2(hi.x, lo.y), p2(hi.x - e, lo.y + e), lo + e], [p2(hi.x, lo.y), hi, hi - e, p2(hi.x - e, lo.y + e)], [hi, p2(lo.x, hi.y), p2(lo.x + e, hi.y - e), hi - e], [p2(lo.x, hi.y), lo, lo + e, p2(lo.x + e, hi.y - e)]] {
                b.tile(w, &p, SLAB, k.verde);
            }
            // a raised brass bead and the panel, sunk a little, with a band of tesserae in it
            let (lo, hi) = (lo + e, hi - e);
            let mid = (lo + hi) * 0.5;
            let ring: Vec<[DVec3; 3]> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].into_iter().map(|(x, y): (f64, f64)| {
                let p = mid + (hi - lo) * 0.5 * p2(x, y);
                let (o, n) = at(p);
                [o, (at(p + p2(0.01, 0.0)).0 - o).normalize_or_zero() * x + DVec3::Y * y, n]
            }).collect();
            w.add(run(&ring, &[p2(-0.020, 0.0), p2(0.006, 0.0), p2(0.006, 0.016), p2(0.0, 0.022), p2(-0.007, 0.022), p2(-0.012, 0.014), p2(-0.020, 0.010)], true), k.brass);
            let (lo, hi) = (lo + 0.020, hi - 0.020);
            let band = |p: DVec2| ((p - mid).abs() - (hi - lo) * 0.5).max_element();
            b.mosaic(lo, hi, 0.0128, STONE, |p| {
                let d = -band(p);
                if d > 0.0384 { None } else if (0.0128..0.0256).contains(&d) { Some(ground(p, if ((p.x / 0.0384).floor() + (p.y / 0.0384).floor()) as i64 % 2 == 0 { k.cobalt } else { k.ivory })) } else { Some(k.gilt) }
            });
            let (lo, hi) = (lo + 0.040, hi - 0.040);
            b.tile(w, &quad(lo, p2(mid.x, hi.y)), SLAB, k.sienna);
            b.tile(w, &quad(p2(mid.x, lo.y), hi), SLAB, k.sienna);
        }
        w.add(run(&stops(a, c, dado), &cap(0.065, 0.13), false), k.white);
        // running wave in mosaic over the cap
        b.mosaic(p2(a, frieze), p2(c, frieze + 0.17), 0.0131, STONE, |p| Some(wave(p.x, p.y - frieze)));
        w.add(run(&stops(a, c, lunette - 0.028), &[p2(0.0, 0.0), p2(0.012, 0.0), p2(0.020, 0.008), p2(0.020, 0.018), p2(0.012, 0.028), p2(0.0, 0.028)], false), k.gilt);
    }
    // the picture in the arch
    let mut c = picture(kind);
    if x > HS * 1.1 {
        // under the dome the arches are higher
        for s in [-1.0, 1.0] {
            let turn = |a: f64| if s > 0.0 { a } else { PI - a };
            let ware = [bright(k.green), k.sea, k.gilt, k.ivory, k.amber];
            c.scroll(p2(s * 0.10, 1.36), turn(0.35), 0.44, s, 2.3, ware, k.ruby);
            c.scroll(p2(s * 0.92, 1.24), turn(-0.25), 0.30, s, 2.2, ware, k.ivory);
        }
        for i in -2i32..=2 {
            let a = FRAC_PI_2 + f64::from(i) * 0.5;
            c.leaf(p2(0.0, 1.34), p2(0.0, 1.34) + DVec2::from_angle(a) * (0.66 - 0.10 * f64::from(i.abs())), 0.13, 0.0, if i % 2 == 0 { k.gilt } else { k.sea });
        }
        c.flower(p2(0.0, 1.38), 0.16, 8, 0.0, bright(k.cobalt), k.gilt);
    }
    let c = c;
    let top = |s: f64| f.spring + (f.arch)(s);
    // lengths along the arch, for its beads
    let step = |i: i32| { let s = x * f64::from(i) / 200.0; p2(s, top(s)) };
    let mut far = vec![0.0];
    for i in 0..200 {
        far.push(far[i as usize] + step(i).distance(step(i + 1)));
    }
    let tablet = p2(0.0, 0.52);
    let scale = (x / HS).min((top(0.0) - lunette) / (SPRING + ARCH - PANEL_FOOT));
    b.mosaic(p2(-x, lunette), p2(x, top(0.0) + 0.02), 0.0158, STONE, |p| {
        if open(p) {
            return None;
        }
        let q = (p.x / x).abs();
        let e = 1e-3;
        let slope = (top((p.x + e).min(x)) - top((p.x - e).max(-x))) / (2.0 * e);
        let d = (top(p.x) - p.y) / slope.hypot(1.0);
        if d < -0.012 {
            return None;
        }
        let l = far[((q * 200.0) as usize).min(200)];
        Some(if d < 0.030 || (0.150..0.180).contains(&d) { k.gilt } else if d < 0.150 {
            let u = (l / 0.120).fract() - 0.5;
            let r = p2(u * 0.120, d - 0.090).length();
            if r < 0.020 { k.gilt } else if r < 0.044 { ground(p, k.ivory) } else { ground(p, k.cobalt) }
        } else if d < 0.210 { ground(p, k.ruby) } else {
            let q = p - p2(0.0, lunette);
            if kind == Panel::Name && ((q - tablet).abs() - TABLET * 0.5).max_element() < 0.06 {
                return None;
            }
            c.at(q / scale).unwrap_or_else(|| {
                // little gilt crosses strewn over the ground
                let g = p2(p.x / 0.0158, (p.y - lunette) / 0.0158).floor();
                let row = (g.y / 9.0).floor();
                let u = p2((g.x + if row as i64 % 2 == 0 { 0.0 } else { 8.0 }).rem_euclid(16.0) - 8.0, g.y.rem_euclid(9.0) - 4.0).abs();
                if u.x + u.y <= 1.0 { k.gilt } else { ground(p, k.peacock) }
            })
        })
    });
    if kind == Panel::Name {
        tablet_of(w, &mut b, name, p2(0.0, lunette) + tablet, at);
    }
    b.done(w);
    // masonry behind, in columns; a way through leaves only what is over it
    let mut edges: Vec<f64> = Vec::new();
    for [a, c] in &cuts {
        let n = ((c - a) / 1.0).ceil();
        edges.extend((0..=n as i32).map(|i| a + (c - a) * f64::from(i) / n));
    }
    for q in edges.windows(2) {
        let (a, c) = (q[0], q[1]);
        if c - a < 1e-6 || f.door.is_some_and(|d| a.abs() < d + 0.17 && c.abs() < d + 0.17) {
            continue;
        }
        let rows = 5;
        for j in 0..rows {
            let t = |u: f64, j: u32| f.low + (top(u) + 0.02 - f.low) * f64::from(j) / f64::from(rows);
            let on = |p: DVec2| (at(p2(p.x, t(p.x, j) + (t(p.x, j + 1) - t(p.x, j)) * p.y)).0, at(p).1);
            w.add(patch(&on, p2(a, 0.0), p2(c, 1.0), [-0.42, -0.002], [4, 1]), k.bed);
        }
    }
    if let Some(d) = f.door {
        let d = d + 0.16;
        for i in 0..9 {
            let (a, c) = (-d + 2.0 * d * f64::from(i) / 9.0, -d + 2.0 * d * f64::from(i + 1) / 9.0);
            let on = |p: DVec2| { let y0 = base + door_top(p.x, d); (at(p2(p.x, y0 + (top(p.x) + 0.02 - y0) * p.y)).0, at(p).1) };
            w.add(patch(&on, p2(a, 0.0), p2(c, 1.0), [-0.42, -0.002], [3, 1]), k.bed);
        }
        doorway(w, f, d - 0.16);
    }
}

/// Half the width of the way to the stairs.
pub(crate) const DOOR: f64 = 1.45;
/// Height of an arched doorway over its floor, `d` half its width.
pub(crate) fn door_top(x: f64, d: f64) -> f64 {
    1.72 + (0.45 + 0.49 * d) * (1.0 - (x / d).powi(2)).max(0.0).sqrt()
}
fn in_door(p: DVec2, d: f64) -> bool {
    p.x.abs() < d && p.y < door_top(p.x, d)
}

/// Frame of a doorway: moulded ware, a ring of bare bulbs as was the pride of those years, and
/// tiles through the thickness of the wall.
fn doorway(w: &mut Works, f: &Face, d: f64) {
    let k = &WARE;
    let n = 28;
    // up one side, over and down
    let mut line: Vec<(DVec2, DVec2)> = (0..=6).map(|i| (p2(d, 1.72 * f64::from(i) / 6.0), DVec2::X)).collect();
    let rise = door_top(0.0, d) - 1.72;
    line.extend((1..n).map(|i| { let a = PI * f64::from(i) / f64::from(n); (p2(d * a.cos(), 1.72 + rise * a.sin()), p2(a.cos() * rise, a.sin() * d).normalize()) }));
    line.extend((0..=6).rev().map(|i| (p2(-d, 1.72 * f64::from(i) / 6.0), DVec2::NEG_X)));
    let stops: Vec<[DVec3; 3]> = line.iter().map(|(p, out)| {
        let q = p2(p.x, p.y + f.base);
        let (o, n) = (f.at)(q);
        let along = ((f.at)(q + p2(0.01, 0.0)).0 - o).normalize_or_zero();
        [o, along * out.x + DVec3::Y * out.y, n]
    }).collect();
    w.add(run(&stops, &[p2(-0.004, -0.435), p2(0.030, -0.435), p2(0.030, -0.003), p2(0.172, -0.003), p2(0.172, 0.020), p2(0.160, 0.034), p2(0.142, 0.036), p2(0.134, 0.050), p2(0.112, 0.058), p2(0.094, 0.044), p2(0.088, 0.028), p2(0.040, 0.028), p2(0.034, 0.046), p2(0.016, 0.054), p2(-0.004, 0.040)], false), k.sea);
    // leaves climbing the hollow between the rolls up to the crown
    let blade = w.shape(leaf(0.088, 0.040, 0.012), F::Gilt);
    let mut left = 0.05;
    for q in stops.windows(2) {
        let long = q[0][0].distance(q[1][0]);
        while left < long {
            let t = left / long;
            let (o, out, n) = (q[0][0].lerp(q[1][0], t), q[0][1].lerp(q[1][1], t).normalize(), q[0][2]);
            let along = (q[1][0] - q[0][0]) / long;
            for s in [1.0, -1.0] {
                let head = (along * 0.92 + out * s * 0.30).normalize();
                w.put(blade, k.gilt, o + out * 0.146 + n * 0.034, DMat3::from_cols(head, n, head.cross(n)));
            }
            left += 0.112;
        }
        left -= long;
    }
    // bulbs in brass cups between the two rolls
    bulbs(w, &stops, 0.064, 0.026, 0.168);
    let (o, n) = (f.at)(p2(0.0, f.base + door_top(0.0, d) + 0.06));
    let x = ((f.at)(p2(0.01, 0.0)).0 - (f.at)(p2(0.0, 0.0)).0).normalize();
    let (u, t) = (x * d * 0.8, DVec3::Y * 0.10);
    let u = if u.cross(t).dot(n) < 0.0 { -u } else { u };
    w.lamps.push(crate::works::Lamp { center: o + n * 0.10, half_u: u, half_v: t, light: Vec3::new(9.0, 6.6, 3.9) });
}

/// Small bulbs in brass cups along a line, `every` so many metres: `side` along its second
/// direction and `up` along its third.
fn bulbs(w: &mut Works, stops: &[[DVec3; 3]], side: f64, up: f64, every: f64) {
    let cup = w.shape(lathe(&[p2(0.0, 0.0), p2(0.022, 0.0), p2(0.020, 0.010), p2(0.014, 0.016), p2(0.0, 0.016)], DVec3::ZERO, 14), F::Brass);
    let bulb = w.shape(lathe(&[p2(0.0, 0.014), p2(0.010, 0.016), p2(0.021, 0.030), p2(0.023, 0.042), p2(0.016, 0.056), p2(0.0, 0.062)], DVec3::ZERO, 14), F::Lamp);
    let mut left = 0.0;
    for q in stops.windows(2) {
        let long = q[0][0].distance(q[1][0]);
        while left < long {
            let t = left / long;
            let (o, out, n) = (q[0][0].lerp(q[1][0], t), q[0][1].lerp(q[1][1], t).normalize(), q[0][2]);
            let turn = DMat3::from_cols(out, n, out.cross(n));
            w.put(cup, WARE.brass, o + out * side + n * up, turn);
            w.put(bulb, SMALL, o + out * side + n * up, turn);
            left += every;
        }
        left -= long;
    }
}
pub(crate) const SMALL: Coat = ware(F::Lamp, 9.0, 6.6, 3.9);

/// Running wave between two gilt lines, 0.17 high.
pub(crate) fn wave(x: f64, y: f64) -> Coat {
    let k = &WARE;
    if !(0.014..0.157).contains(&y) {
        return k.gilt;
    }
    let u = (x / 0.17).rem_euclid(1.0) * 0.17 - 0.085;
    let q = p2(u, y - 0.085);
    // a crest that rolls over
    let a = q.y.atan2(q.x);
    let r = q.length();
    let coil = (r - 0.012 - 0.0105 * (a + PI)).abs() < 0.011 && r < 0.066;
    let swell = q.y < -0.030 + 0.018 * (q.x * TAU / 0.17).cos();
    ground(p2(x, y), if coil || swell { k.ivory } else { k.cobalt })
}

/// Name in ivory stones on cobalt, in a faience frame with bosses.
fn tablet_of(w: &mut Works, b: &mut Bed, name: &str, mid: DVec2, at: &dyn Fn(DVec2) -> (DVec3, DVec3)) {
    let k = &WARE;
    let half = TABLET * 0.5;
    let [letters, field] = set_by_hand(name, 0.255, TABLET - 0.10, 0.0165);
    let lay = |m: PieceMesh| {
        let mut m = m;
        for q in &mut m.vertices {
            let (p, n) = (DVec3::from(q.pos.map(f64::from)), DVec3::from(q.normal.map(f64::from)));
            let (o, out) = at(mid + p2(p.x, p.y));
            let along = (at(mid + p2(p.x + 0.01, p.y)).0 - o).normalize_or_zero();
            q.pos = (o + out * (p.z + 0.001)).as_vec3().to_array();
            q.normal = (along * n.x + DVec3::Y * n.y + out * n.z).as_vec3().to_array();
        }
        m
    };
    // seen from the platform the plane runs the other way
    let flip = at(p2(0.01, 0.0)).0 - at(p2(0.0, 0.0)).0;
    let mirrored = flip.cross(DVec3::Y).dot(at(p2(0.0, 0.0)).1) < 0.0;
    let lay = |mut m: PieceMesh| {
        if mirrored {
            for q in &mut m.vertices {
                q.pos[0] = -q.pos[0];
                q.normal[0] = -q.normal[0];
            }
        }
        lay(m)
    };
    for (i, m) in letters.into_iter().enumerate() {
        w.add(lay(m), Coat { color: k.ivory.color * [0.90, 1.0, 1.10][i], ..k.ivory });
    }
    for (i, m) in field.into_iter().enumerate() {
        w.add(lay(m), Coat { color: k.cobalt.color * [0.7, 1.0, 1.5][i], ..k.cobalt });
    }
    // frame of moulded ware
    let ring: Vec<[DVec3; 3]> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].into_iter().map(|(x, y): (f64, f64)| {
        let (o, n) = at(mid + half * p2(x, y));
        let q = at(mid + half * p2(x, y) + p2(0.01, 0.0)).0 - o;
        [o, q.normalize_or_zero() * x + DVec3::Y * y, n]
    }).collect();
    w.add(run(&ring, &[p2(-0.055, -0.002), p2(0.062, -0.002), p2(0.062, 0.020), p2(0.050, 0.030), p2(0.030, 0.026), p2(0.020, 0.040), p2(-0.006, 0.050), p2(-0.030, 0.040), p2(-0.040, 0.022), p2(-0.052, 0.018)], true), k.sea);
    let boss = w.shape(lathe(&[p2(0.0, 0.0), p2(0.030, 0.0), p2(0.028, 0.012), p2(0.018, 0.022), p2(0.0, 0.028)], DVec3::ZERO, 14), F::Gilt);
    let n = 15;
    for i in 0..=n {
        for y in [-1.0, 1.0] {
            let (o, out) = at(mid + p2(half.x * (f64::from(i) / f64::from(n) * 2.0 - 1.0), half.y * y));
            w.put(boss, k.gilt, o + out * 0.040, DMat3::from_cols(out.any_orthonormal_vector(), out, out.any_orthonormal_vector().cross(out)));
        }
    }
    let _ = b;
}

// ---- floor ----
fn floor_bay(w: &mut Works) {
    let k = &WARE;
    let (h, e, z1) = (BAY * 0.5, EDGE, WALL);
    let at = |p: DVec2| (bent(p.x, PLATFORM - 0.010, p.y), DVec3::Y);
    let mut b = Bed::new(&at, 0.55);
    // granite along the edge, then borders and a field of small hexagons
    let curb = Cut { joint: 0.004, thick: 0.010, bevel: 0.004, lean: 0.0004 };
    let n = 5;
    for i in 0..n {
        let (a, c) = (-h + BAY * f64::from(i) / f64::from(n), -h + BAY * f64::from(i + 1) / f64::from(n));
        w.add(patch(&at, p2(a + 0.002, e), p2(c - 0.002, e + 0.40), [-0.19, 0.010], [3, 1]), coat(F::Granite, 0.46, 0.45, 0.43));
        let _ = curb;
    }
    let flat = Cut { joint: 0.0022, thick: 0.009, bevel: 0.0, lean: 0.004 };
    let (a, c) = (e + 0.42, z1 - 0.03);
    let tone = |p: DVec2, q: Coat| { let g = ground(p, q); Coat { finish: F::Marble, color: q.color * 0.55 + g.color * 0.45 } };
    let ink = Coat { finish: F::Marble, color: Vec3::new(0.030, 0.045, 0.042) };
    let rose = Coat { finish: F::Marble, color: Vec3::new(0.36, 0.085, 0.050) };
    let bone = Coat { finish: F::Marble, color: Vec3::new(0.70, 0.66, 0.57) };
    let ochre = Coat { finish: F::Marble, color: Vec3::new(0.56, 0.36, 0.13) };
    for (y0, y1) in [(a, a + 0.36), (c - 0.36, c)] {
        b.mosaic(p2(-h, y0), p2(h, y1), 0.024, flat, |p| Some(tone(p, key(p.x + h, p.y - y0, ink, rose, bone))));
    }
    // hexagons: every seventh is the heart of a flower
    let r = 0.0415;
    let (dx, dy) = (BAY / (BAY / (r * 3f64.sqrt())).round(), r * 1.5);
    let (lo, hi) = (p2(-h, a + 0.36), p2(h, c - 0.36));
    let rows = ((hi.y - lo.y) / dy).ceil() as i32 + 1;
    for j in 0..=rows {
        for i in -1..=(BAY / dx) as i32 + 1 {
            let o = p2(lo.x + (f64::from(i) + 0.5 * f64::from(j.rem_euclid(2))) * dx, lo.y + f64::from(j) * dy);
            let p: Vec<DVec2> = (0..6).map(|q| o + DVec2::from_angle(PI / 6.0 + f64::from(q) * PI / 3.0) * p2(dx / 3f64.sqrt(), r)).collect();
            let p = crate::laying::trim(&p, lo, hi);
            if p.len() < 3 {
                continue;
            }
            // flowers on a wider net of the same kind
            let (q, m) = (i - (j - j.rem_euclid(2)) / 2, j);
            let q = q + (j - j.rem_euclid(2)) / 2 - j.div_euclid(2);
            let big = 7;
            let (u, t) = (q.rem_euclid(big), m.rem_euclid(big));
            let near = |a: i32, b: i32| { let (x, y) = ((u - a + 3).rem_euclid(big) - 3, (t - b + 3).rem_euclid(big) - 3); (x.abs() + y.abs() + (x + y).abs()) / 2 };
            let c = match near(0, 0) { 0 => ochre, 1 => rose, 2 if (u + t) % 2 == 0 => bone, _ => if near(3, 3) == 0 { ink } else { bone } };
            b.stone(&p, flat, tone(o, c));
        }
    }
    b.done(w);
    // bed, and the slab it lies on
    for i in 0..3 {
        let (x0, x1) = (-h + BAY / 3.0 * f64::from(i), -h + BAY / 3.0 * f64::from(i + 1));
        for (z0, z2) in [(e + 0.40, 6.3), (6.3, z1)] {
            w.add(patch(&at, p2(x0, z0), p2(x1, z2), [-0.19, -0.001], [3, 1]), k.bed);
        }
        // piers of the platform and the floor under the tracks
        let low = |p: DVec2| (bent(p.x, INVERT, p.y), DVec3::Y);
        for (z0, z2) in [(ACROSS - 0.45, 0.0), (0.0, e + 0.3), (e + 0.3, z1 + 0.45)] {
            w.add(patch(&low, p2(x0, z0), p2(x1, z2), [-0.45, 0.0], [3, 1]), coat(F::Concrete, 0.20, 0.19, 0.17));
        }
        for z in [e + 0.62, z1 - 0.35] {
            w.add(patch(&low, p2(x0, z), p2(x1, z + 0.30), [0.0, PLATFORM - 0.20 - INVERT], [3, 1]), coat(F::Concrete, 0.17, 0.16, 0.14));
        }
    }
    // white tile under the edge, set back so that one can step out of the way of a train
    let face = |p: DVec2| (bent(p.x, p.y, e + 0.62), -right(p.x));
    let mut b = Bed::new(&face, 0.5);
    for i in 0..19 {
        let q = if i % 2 == 0 { 0.0 } else { 0.0762 };
        let y = INVERT + 0.0805 * f64::from(i);
        let _ = q;
        b.row(w, [p2(-h, y), p2(h, y)], DVec2::Y, [0.0, 0.0805], 0.152, |_| k.ivory);
    }
    b.done(w);
}

/// Meander 0.36 wide between plain lines.
pub(crate) fn key(x: f64, y: f64, ink: Coat, rose: Coat, bone: Coat) -> Coat {
    let (i, j) = ((x / 0.024) as i64, (y / 0.024) as i64);
    match j {
        0 | 14 => ink,
        1 | 13 => bone,
        2 | 12 => rose,
        3 | 11 => bone,
        _ => {
            // seven rows, eight columns to a turn
            const MEANDER: [&[u8; 8]; 7] = [b"########", b"#......#", b"#.####.#", b"#.#..#.#", b"#.##.#.#", b"#....#.#", b"######.#"];
            let row = (j - 4) as usize;
            if MEANDER[row.min(6)][(i.rem_euclid(8)) as usize] == b'#' { ink } else { bone }
        }
    }
}

/// Wall at an end of the station, where the tracks go into the tunnel under a flat arch.
fn portal(w: &mut Works, e: f64) {
    let k = &WARE;
    // a hand's breadth into the station: the straight units of the tunnel end askew to the bend
    let s = e * (half_length() - 0.14);
    let look = turned(s) * DVec3::NEG_X * e;
    let at = |p: DVec2| (bent(s, p.y, p.x), look);
    let gate = |z: f64| 2.90 + 0.90 * (1.0 - (z.abs() / PORTAL).powi(3)).max(0.0).sqrt();
    let vault = |z: f64| SPRING + RISE * (1.0 - ((z - ZC) / HALF).powi(2)).max(0.0).sqrt();
    let open = |p: DVec2, d: f64| p.x.abs() < PORTAL + d && p.y < gate(p.x) + d;
    let mut b = Bed::new(&at, 0.5);
    let floor = PLATFORM + 0.20;
    for j in 0..70 {
        let y = floor + 0.0762 * f64::from(j);
        for i in -1..84 {
            let z = ACROSS + 0.152 * (f64::from(i) + 0.5 * f64::from(j % 2));
            let c = p2(z + 0.076, y + 0.038);
            // the ribs and the ring round the arch cover the edges
            if c.x > WALL || c.x < ACROSS || c.y > vault(c.x) || open(c, 0.10) {
                continue;
            }
            let n = j - 13;
            b.tile(w, &quad(p2(z, y), p2(z + 0.152, y + 0.0762)), TILE, if n < 0 { k.green } else if n == 0 || n == 3 { k.gilt } else if n < 3 { k.cobalt } else if (c.x - ZC).hypot(c.y - 4.72) % 0.62 < 0.075 && c.y > 4.1 { k.sea } else { k.cream });
        }
    }
    b.done(w);
    let foot_: Vec<[DVec3; 3]> = [PORTAL, WALL].iter().map(|z| [bent(s, PLATFORM, *z), look, DVec3::Y]).collect();
    w.add(run(&foot_, &foot(0.05, 0.22), false), k.verde);
    // moulded ring, with stones of two colours set across it
    let n = 56;
    let line = |t: f64| -> (DVec2, DVec2) {
        // up one side, over, and down
        let side = 2.90 - INVERT;
        let q = |t: f64| if t < 0.0 { p2(-PORTAL, 2.90 + t * side) } else if t > 1.0 { p2(PORTAL, 2.90 - (t - 1.0) * side) } else { let z = -PORTAL * (PI * t).cos(); p2(z, gate(z)) };
        let d = (q(t + 1e-3) - q(t - 1e-3)).normalize_or_zero();
        (q(t), p2(-d.y, d.x))
    };
    let stop = |t: f64| { let (p, out) = line(t); let o = bent(s, p.y, p.x); let across = (bent(s, p.y, p.x + 0.01) - o).normalize(); [o, across * out.x + DVec3::Y * out.y, look] };
    let ts: Vec<f64> = [-1.0, -0.5, -0.002].into_iter().chain((1..n).map(|i| f64::from(i) / f64::from(n))).chain([1.002, 1.5, 2.0]).collect();
    let stops: Vec<[DVec3; 3]> = ts.iter().map(|t| stop(*t)).collect();
    w.add(run(&stops, &[p2(-0.004, -0.42), p2(0.060, -0.42), p2(0.060, -0.002), p2(0.300, -0.002), p2(0.300, 0.024), p2(0.286, 0.040), p2(0.262, 0.044), p2(0.248, 0.030), p2(0.070, 0.030), p2(0.060, 0.048), p2(0.036, 0.058), p2(-0.004, 0.044)], false), k.green);
    let m = 27;
    for i in 0..m {
        let (a, c) = ((f64::from(i) + 0.03) / f64::from(m), (f64::from(i) + 0.97) / f64::from(m));
        let on = |p: DVec2| { let q = stop(p.x); (q[0] + q[1] * p.y, look) };
        w.add(patch(&on, p2(a, 0.082), p2(c, 0.236), [0.010, 0.040], [3, 1]), if i == m / 2 { k.gilt } else if i % 2 == 0 { k.ivory } else { k.brown });
    }
    // small bulbs round the inside of the ring
    bulbs(w, &stops[2..stops.len() - 2], 0.066, 0.036, 0.21);
    let (o, n) = (bent(s, 2.90 + 0.90 + 0.05, 0.0), look);
    let x = (bent(s, 0.0, 0.01) - bent(s, 0.0, 0.0)).normalize();
    let (u, t) = (x * PORTAL * 0.62, DVec3::Y * 0.10);
    let u = if u.cross(t).dot(n) < 0.0 { -u } else { u };
    w.lamps.push(crate::works::Lamp { center: o + n * 0.10, half_u: u, half_v: t, light: Vec3::new(9.0, 6.6, 3.9) });
    // masonry behind
    let mut cuts: Vec<f64> = (0..=16).map(|i| -PORTAL + PORTAL * f64::from(i) / 8.0).collect();
    cuts.insert(0, ACROSS - 0.40);
    cuts.extend((1..=5).map(|i| PORTAL + (WALL + 0.40 - PORTAL) * f64::from(i) / 5.0));
    for q in cuts.windows(2) {
        let low = |z: f64| if (q[0] + q[1]).abs() * 0.5 < PORTAL { gate(z) } else { INVERT };
        for j in 0..3 {
            let on = |p: DVec2| (bent(s, low(p.x) + (vault(p.x).max(SPRING) + 0.5 - low(p.x)) * p.y, p.x), look);
            w.add(patch(&on, p2(q[0], f64::from(j) / 3.0), p2(q[1], f64::from(j + 1) / 3.0), [-0.42, -0.002], [2, 1]), k.bed);
        }
    }
}
/// Half the width of the way into the tunnel.
const PORTAL: f64 = 4.05;

/// The whole station around the middle of its curve.
#[must_use]
pub fn grand(name: &str) -> Works {
    built(name, &|w| w)
}

/// [`grand`] in the pieces that would come down: tiles in panels, everything closed, and the hall
/// on its footings.
#[must_use]
pub fn grand_whole(name: &str) -> Works {
    let mut w = built(name, &|w| crate::solid::gathered(&w, 0.62));
    crate::mezzanine::footings(&mut w);
    let (x, z) = (half_length() + 6.0, -14.0);
    crate::solid::dismantle(&mut w, vec![p2(-x, z), p2(x, z), p2(x, WALL + 1.0), p2(-x, WALL + 1.0)], INVERT, SPRING + RISE - INVERT);
    w
}

fn built(name: &str, ready: &dyn Fn(Works) -> Works) -> Works {
    let mut out = Works::default();
    let place = |s: f64| (bent(s, 0.0, 0.0), s / BEND);
    let mid = |i: usize| (i as f64 - (BAYS as f64 - 1.0) * 0.5) * BAY;
    let mut kinds: Vec<(Works, Vec<usize>)> = Vec::new();
    let mut part = |draw: &dyn Fn(&mut Works), at: Vec<usize>| {
        let mut w = Works::default();
        draw(&mut w);
        kinds.push((w, at));
    };
    let sky = |i: &usize| i % 3 == 2;
    part(&|w| vault_bay(w, false), (0..BAYS).filter(|i| !sky(i)).collect());
    part(&|w| vault_bay(w, true), (0..BAYS).filter(sky).collect());
    part(&floor_bay, (0..BAYS).collect());
    let panel = |i: usize, far: bool| match (i, far) {
        (5, false) => Panel::Door,
        (2 | 8, false) | (1 | 5 | 9, true) => Panel::Name,
        _ if i % 2 == 0 => Panel::Garland,
        _ => Panel::Urn,
    };
    for kind in [Panel::Garland, Panel::Urn, Panel::Name, Panel::Door] {
        part(&|w| wall_bay(w, WALL, -1.0, kind, name), (0..BAYS).filter(|i| panel(*i, false) == kind).collect());
        if kind != Panel::Door {
            part(&|w| wall_bay(w, ACROSS, 1.0, kind, name), (0..BAYS).filter(|i| panel(*i, true) == kind).collect());
        }
    }
    for (w, at) in kinds {
        out.many(&ready(w), at.iter().map(|i| place(mid(*i))));
    }
    let mut ends = Works::default();
    portal(&mut ends, 1.0);
    portal(&mut ends, -1.0);
    crate::mezzanine::mezzanine(&mut ends, name);
    out.append(&ready(ends), DVec3::ZERO, 0.0);
    // benches under the garlands, clocks over the platform
    let mut bench = Works::default();
    crate::mezzanine::bench(&mut bench);
    out.many(&ready(bench), (0..BAYS).filter(|i| panel(*i, false) == Panel::Urn).map(|i| place(mid(i))));
    let mut clock = Works::default();
    crate::mezzanine::clock(&mut clock, SPRING + (RISE - PROUD) * (1.0 - ((6.0 - ZC) / (HALF - PROUD)).powi(2)).sqrt());
    out.many(&ready(clock), [2, 5, 9].map(|i| place(mid(i) - BAY * 0.5)));
    let mut r = Works::default();
    rib(&mut r);
    out.many(&ready(r), (0..=BAYS).map(|i| place(mid(i) - BAY * 0.5)));
    out
}
