// SPDX-License-Identifier: MPL-2.0
//! The way in to the grand station: a stair under a barrel vault, a domed hall with a ticket booth
//! of carved oak under a skylight, and bronze gates to the stair to the street. Also the things
//! that stand on the platform: benches and clocks.
//!
//! All of it lies on the middle of the curve, where the station's own axes are those of the world.

use crate::coach::{carved, ring};
use crate::cartoon::ground;
use crate::grand::{BULB, DOOR, Face, OPAL, PLATFORM, Panel, WALL, WARE, Way, cap, course, door_top, facing, foot, jewel, key, leaf, skylight, tulip, wall, ware, wave};
use crate::laying::{Bed, Cut, SLAB, STONE, TILE, came, clip, patch, quad, relief, run};
use crate::letters::cut;
use crate::works::{Coat, Finish as F, Lamp, Works, coat, luck, moved, pierced};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_trim::{join, lathe, soft_box, tube};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const OAK: Coat = ware(F::Varnish, 0.235, 0.098, 0.032);
const OAK_UP: Coat = ware(F::VarnishUp, 0.235, 0.098, 0.032);
const BRONZE: Coat = ware(F::Brass, 0.42, 0.25, 0.105);
const INK: Coat = ware(F::Enamel, 0.012, 0.011, 0.010);

const RISER: f64 = 0.16;
const TREAD: f64 = 0.30;
/// First riser of the lower stair and how many there are.
const FIRST: f64 = WALL + 0.90;
const STEPS: u32 = 16;
/// Floor of the hall.
pub const HALL: f64 = PLATFORM + RISER * STEPS as f64;
/// Half the side of the hall, and its middle.
pub const SIDE: f64 = 3.6;
pub const MIDDLE: f64 = FIRST + TREAD * (STEPS - 1) as f64 + 0.80 + SIDE;
/// The dome is part of a ball: its radius, and its middle over the floor.
const BALL: f64 = 5.3;
const SPRING: f64 = 1.90;
/// Radius of the skylight.
const EYE: f64 = 1.25;

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn pts(p: &[(f64, f64)]) -> Vec<DVec2> {
    p.iter().map(|q| p2(q.0, q.1)).collect()
}

/// Everything beyond the arch in the middle of the platform's wall.
pub(crate) fn mezzanine(w: &mut Works, name: &str) {
    let k = &WARE;
    let near = MIDDLE - SIDE;
    Flight { first: FIRST, y: PLATFORM, steps: STEPS, floor: [WALL, near], walls: [WALL + 0.42, near - 0.42] }.build(w);
    let far = MIDDLE + SIDE;
    let up = Flight { first: far + 1.0, y: HALL, steps: 8, floor: [far, far + 4.2], walls: [far + 0.42, far + 4.2] };
    up.build(w);
    street_doors(w, up.line(far + 4.2), far + 4.2);
    gates(w, v(0.0, HALL, far + 0.16));

    // the four walls, each with its arch under the dome
    let low = (2.0 * (SIDE * SIDE)).sqrt();
    let sink = (BALL * BALL - low * low).sqrt();
    let arch = move |s: f64| (BALL * BALL - SIDE * SIDE - s * s).max(0.0).sqrt() - sink;
    let mid = v(0.0, 0.0, MIDDLE);
    for (i, kind) in [Panel::Door, Panel::Urn, Panel::Door, Panel::Name].into_iter().enumerate() {
        let t = DMat3::from_rotation_y(FRAC_PI_2 * i as f64);
        let at = |p: DVec2| (mid + t * v(p.x, p.y, -SIDE), t * DVec3::Z);
        wall(w, &Face { at: &at, half: SIDE, base: HALL, spring: HALL + SPRING, arch: &arch, low: HALL - 0.30, door: (kind == Panel::Door).then_some(DOOR) }, kind, name);
        // a roll of green ware where the wall meets the dome
        let line: Vec<[DVec3; 3]> = (0..=40).map(|j| {
            let s = -SIDE + SIDE * f64::from(j) / 20.0;
            let p = p2(s, HALL + SPRING + arch(s));
            let slope = -s / (sink + arch(s));
            [at(p).0, t * DVec3::Z, (t * v(slope, -1.0, 0.0)).normalize()]
        }).collect();
        w.add(run(&line, &pts(&[(0.0, -0.01), (0.105, 0.012), (0.100, 0.030), (0.082, 0.036), (0.076, 0.060), (0.050, 0.086), (0.022, 0.092), (0.018, 0.110), (0.0, 0.112)]), false), k.green);
        // column in the corner
        let o = mid + t * v(SIDE - 0.15, 0.0, -SIDE + 0.15) + DVec3::Y * HALL;
        column(w, o, SPRING + 0.02);
        torchere(w, mid + t * v(SIDE - 0.72, 0.0, -SIDE + 0.72) + DVec3::Y * HALL);
    }
    dome(w);
    floor(w);
    let mut b = Works::default();
    booth(&mut b);
    w.append(&b, v(-SIDE + 1.05, HALL, MIDDLE), FRAC_PI_2);
    let mut b = Works::default();
    seat(&mut b);
    w.append(&b, v(SIDE - 0.42, HALL, MIDDLE), -FRAC_PI_2);
}

/// Row of tiles `size` high and long at the height `h`; every other one starts with a half.
fn bond(b: &mut Bed, w: &mut Works, [z0, z1]: [f64; 2], h: f64, size: [f64; 2], odd: bool, c: Coat) {
    let half = if odd { size[1] * 0.5 } else { 0.0 };
    if odd {
        b.row(w, [p2(z0, h), p2(z0 + half, h)], DVec2::Y, [0.0, size[0]], half, |_| c);
        b.row(w, [p2(z1 - half, h), p2(z1, h)], DVec2::Y, [0.0, size[0]], half, |_| c);
    }
    b.row(w, [p2(z0 + half, h), p2(z1 - half, h)], DVec2::Y, [0.0, size[0]], size[1], |_| c);
}

/// What the hall and the stairs stand on: walls of concrete a yard and a half long down to the
/// depth of the tracks.
pub(crate) fn footings(w: &mut Works) {
    let c = coat(F::Concrete, 0.20, 0.19, 0.17);
    let low = crate::station::INVERT - 0.45;
    let mut pile = |x: [f64; 2], z: [f64; 2], top: f64| {
        let n = ((top - low) / 1.5).ceil().max(1.0) as u32;
        for i in 0..n {
            let y = |i: u32| low + (top - low) * f64::from(i) / f64::from(n);
            w.block(v(x[0], y(i), z[0]), v(x[1], y(i + 1), z[1]), 0.0, c);
        }
    };
    let s = SIDE + 0.42;
    for i in 0..5 {
        for j in 0..5 {
            let at = |k: i32| -s + 2.0 * s * f64::from(k) / 5.0;
            pile([at(i), at(i + 1)], [MIDDLE + at(j), MIDDLE + at(j + 1)], HALL - 0.30);
        }
    }
    // under the stairs, in steps
    let d = DOOR + 0.26;
    let flight = |from: f64, to: f64, line: &dyn Fn(f64) -> f64, pile: &mut dyn FnMut([f64; 2], [f64; 2], f64)| {
        let n = ((to - from) / 0.9).ceil();
        for i in 0..n as u32 {
            let z = [from + (to - from) * f64::from(i) / n, from + (to - from) * f64::from(i + 1) / n];
            for x in [[-d, 0.0], [0.0, d]] {
                pile(x, z, line(z[0]) - 0.30);
            }
        }
    };
    let slope = |z: f64| PLATFORM + ((z - FIRST) / TREAD * RISER).clamp(0.0, HALL - PLATFORM);
    flight(WALL + 0.42, MIDDLE - s, &slope, &mut pile);
    let far = MIDDLE + SIDE;
    flight(MIDDLE + s, far + 4.4, &|z| HALL + ((z - far - 1.0) / TREAD * RISER).clamp(0.0, 8.0 * RISER), &mut pile);
}

/// A straight stair under a barrel vault that rises with it, towards +Z.
struct Flight {
    /// Where the first riser stands and how high the floor before it lies.
    first: f64,
    y: f64,
    steps: u32,
    floor: [f64; 2],
    walls: [f64; 2],
}
impl Flight {
    fn ends(&self) -> [f64; 2] {
        [self.first - TREAD, self.first + TREAD * f64::from(self.steps - 1)]
    }
    /// Line through the noses of the steps.
    fn line(&self, z: f64) -> f64 {
        let [a, _] = self.ends();
        self.y + ((z - a) / TREAD * RISER).clamp(0.0, RISER * f64::from(self.steps))
    }
    fn build(&self, w: &mut Works) {
        let k = &WARE;
        let d = DOOR;
        let rise = door_top(0.0, d) - 1.72;
        let [z0, z1] = self.walls;
        let [a, c] = self.ends();
        let parts: Vec<[f64; 2]> = [[z0, a], [a, c], [c, z1]].into_iter().flat_map(|[p, q]| {
            let n = ((q - p) / 1.3).ceil().max(1.0);
            (0..n as u32).map(move |i| [p + (q - p) * f64::from(i) / n, p + (q - p) * f64::from(i + 1) / n])
        }).collect();
        for s in [-1.0, 1.0] {
            let at = |p: DVec2| (v(s * d, self.line(p.x) + p.y, p.x), DVec3::X * -s);
            let mut b = Bed::new(&at, 0.45);
            let stops = |h: f64| -> Vec<[DVec3; 3]> { [z0, a, c, z1].iter().map(|z| { let (o, n) = at(p2(*z, h)); [o, n, DVec3::Y] }).collect() };
            w.add(run(&stops(0.0), &foot(0.035, 0.20), false), k.verde);
            for i in 0..5 {
                let h = 0.20 + 0.152 * f64::from(i);
                bond(&mut b, w, [z0, z1], h, [0.152, 0.304], i % 2 == 1, k.green);
            }
            w.add(run(&stops(0.96), &pts(&[(0.0, 0.0), (0.016, 0.0), (0.024, 0.010), (0.024, 0.022), (0.012, 0.032), (0.0, 0.032)]), false), k.gilt);
            b.mosaic(p2(z0, 0.992), p2(z1, 1.162), 0.0131, STONE, |p| Some(wave(p.x, p.y - 0.992)));
            w.add(run(&stops(1.162), &pts(&[(0.0, 0.0), (0.012, 0.0), (0.024, 0.010), (0.024, 0.022), (0.016, 0.032), (0.0, 0.032)]), false), k.gilt);
            for i in 0..7 {
                let h = 1.194 + 0.0751 * f64::from(i);
                bond(&mut b, w, [z0, z1], h, [0.0751, 0.152], i % 2 == 1, k.cream);
            }
            b.done(w);
            for [p, q] in &parts {
                w.add(patch(&at, p2(*p, -0.45), p2(*q, 1.74), [-0.25, -0.002], [1, 1]), k.bed);
            }
            // handrail on brackets with leaves
            let rail = |z: f64| v(s * (d - 0.085), self.line(z) + 0.90, z);
            let mut m = tube(&[rail(z0 + 0.10) + v(s * 0.08, 0.0, 0.0), rail(z0 + 0.10), rail(a), rail(c), rail(z1 - 0.10), rail(z1 - 0.10) + v(s * 0.08, 0.0, 0.0)], 0.022, 16);
            let n = ((z1 - z0) / 1.1).round() as u32;
            for i in 0..n {
                let z = z0 + (z1 - z0) * (f64::from(i) + 0.5) / f64::from(n);
                let o = rail(z);
                join(&mut m, &tube(&[o - DVec3::Y * 0.018, o - DVec3::Y * 0.060, o + v(s * 0.03, -0.095, 0.0), o + v(s * 0.084, -0.100, 0.0)], 0.007, 10));
                join(&mut m, &moved(lathe(&pts(&[(0.0, 0.0), (0.034, 0.0), (0.030, 0.007), (0.016, 0.012), (0.0, 0.014)]), DVec3::ZERO, 20), DMat3::from_rotation_z(FRAC_PI_2 * s), o + v(s * 0.0835, -0.100, 0.0)));
            }
            w.add(m, k.brass);
        }
        // the vault, laid like the station's
        let surf = |z: f64, f: f64| v(d * f.cos(), self.line(z) + 1.72 + rise * f.sin(), z);
        let way = Way::new(|f| surf(z0, f));
        let at = |p: DVec2| facing(surf, p.x, way.at(p.y), v(0.0, self.line(p.x) + 1.4, p.x));
        let long = way.long;
        let mut b = Bed::new(&at, 0.5);
        for (h, into) in [(0.0, DVec2::Y), (long, DVec2::NEG_Y)] {
            course(&mut b, w, [p2(z0, h), p2(z1, h)], into);
        }
        b.herringbone(w, p2(z0, 0.262), p2(z1, long - 0.262), 0.094, 3, |p| p, |_, n| if luck(n, 5) > 0.965 { ware(F::Faience, 0.60, 0.47, 0.29) } else { k.cream });
        b.done(w);
        for [p, q] in &parts {
            for j in 0..6 {
                w.add(patch(&at, p2(*p, long * f64::from(j) / 6.0), p2(*q, long * f64::from(j + 1) / 6.0), [-0.24, -0.002], [1, 4]), k.bed);
            }
        }
        // bowls of opal glass along the crown
        let n = ((z1 - z0) / 1.9).round().max(1.0) as u32;
        for i in 0..n {
            let z = z0 + (z1 - z0) * (f64::from(i) + 0.5) / f64::from(n);
            let o = v(0.0, self.line(z) + 1.72 + rise - 0.012, z);
            w.add(lathe(&pts(&[(0.0, -0.040), (0.120, -0.040), (0.172, -0.034), (0.180, -0.022), (0.168, -0.010), (0.186, 0.0), (0.186, 0.030), (0.0, 0.030)]), o, 40), k.brass);
            w.add(lathe(&pts(&[(0.0, -0.150), (0.050, -0.144), (0.098, -0.120), (0.132, -0.082), (0.146, -0.040), (0.0, -0.040)]), o, 40), OPAL);
            w.add(lathe(&pts(&[(0.0, -0.192), (0.008, -0.186), (0.012, -0.176), (0.006, -0.166), (0.020, -0.156), (0.026, -0.146), (0.0, -0.140)]), o, 20), k.brass);
            w.lamps.push(Lamp { center: o - DVec3::Y * 0.20, half_u: v(0.13, 0.0, 0.0), half_v: v(0.0, 0.0, 0.13), light: Vec3::new(24.0, 18.0, 11.0) });
        }
        self.steps(w);
    }

    fn steps(&self, w: &mut Works) {
        let k = &WARE;
        let d = DOOR;
        let rough = coat(F::Concrete, 0.30, 0.28, 0.25);
        for i in 0..self.steps {
            let (y, z) = (self.y + RISER * f64::from(i + 1), self.first + TREAD * f64::from(i));
            let back = if i + 1 == self.steps { 0.02 } else { TREAD + 0.02 };
            let stops = [-d + 0.036, d - 0.036].map(|x| [v(x, y, z), DVec3::NEG_Z, DVec3::Y]);
            // tread of marble with a round nose and a brass strip let in
            w.add(run(&stops, &pts(&[(-back, -0.045), (0.004, -0.045), (0.004, -0.038), (0.020, -0.034), (0.027, -0.022), (0.025, -0.009), (0.016, 0.0), (-back, 0.0)]), false), k.white);
            w.add(run(&stops.map(|s| [s[0] - s[1] * 0.045, s[1], s[2]]), &pts(&[(-0.017, -0.002), (0.017, -0.002), (0.017, 0.0014), (-0.017, 0.0014)]), false), k.brass);
            // riser set in mosaic: diamonds between two lines
            let at = |p: DVec2| (v(p.x, y - RISER + p.y, z), DVec3::NEG_Z);
            let mut b = Bed::new(&at, 0.4);
            b.mosaic(p2(-d + 0.036, 0.0), p2(d - 0.036, 0.115), 0.0128, STONE, |p| {
                let q = p2((p.x / 0.1536).fract().abs() - 0.5, (p.y - 0.0576) / 0.1536).abs();
                Some(if !(0.0128..0.1024).contains(&p.y) { k.gilt } else if q.x + q.y < 0.11 { ground(p, k.ivory) } else if q.x + q.y < 0.27 { ground(p, k.cobalt) } else { ground(p, k.sea) })
            });
            b.done(w);
            w.block(v(-d, y - RISER - 0.34, z + 0.002), v(d, y - 0.045, z + TREAD + 0.02), 0.0, rough);
        }
        // floors before and after it
        let [a, c] = [self.first, self.first + TREAD * f64::from(self.steps - 1)];
        for (y, z0, z1) in [(self.y, self.floor[0], a), (self.line(c), c + 0.02, self.floor[1])] {
            let at = |p: DVec2| (v(p.x, y - 0.012, p.y), DVec3::Y);
            let mut b = Bed::new(&at, 0.5);
            let (nx, nz) = (10, ((z1 - z0) / 0.29).round().max(1.0) as i32);
            let (dx, dz) = (2.0 * d / f64::from(nx), (z1 - z0) / f64::from(nz));
            for i in 0..nx {
                for j in 0..nz {
                    let o = p2(-d + dx * f64::from(i), z0 + dz * f64::from(j));
                    b.tile(w, &quad(o, o + p2(dx, dz)), SLAB, if (i + j) % 2 == 0 { k.white } else { k.verde });
                }
            }
            b.done(w);
            w.block(v(-d - 0.02, y - 0.34, z0), v(d + 0.02, y - 0.0125, z1), 0.0, rough);
        }
    }
}

/// The vault of the hall: rings of tile, rays, and leaded glass at the crown.
fn dome(w: &mut Works) {
    let k = &WARE;
    let low = (2.0 * SIDE * SIDE).sqrt();
    let base = HALL + SPRING - (BALL * BALL - low * low).sqrt();
    let o = v(0.0, base, MIDDLE);
    let out = |f: f64, t: f64| { let (r, h) = ((t / BALL).sin(), (t / BALL).cos()); v(r * f.cos(), h, r * f.sin()) };
    let at = |p: DVec2| { let n = out(p.x / BALL, p.y); (o + n * BALL, -n) };
    let mut b = Bed::new(&at, 0.5);
    let start = ((EYE + 0.30) / BALL).asin() * BALL;
    let stop = (low / BALL).asin() * BALL;
    let rows = ((stop - start) / 0.094).round() as i32;
    let high = (stop - start) / f64::from(rows);
    for j in 0..rows {
        let (t0, t1) = (start + high * f64::from(j), start + high * f64::from(j + 1));
        let r = BALL * ((t0 + t1) * 0.5 / BALL).sin();
        // a number that the eight rays divide
        let n = ((TAU * r / 0.27 / 16.0).round().max(1.0) * 16.0) as i32;
        let step = TAU * BALL / f64::from(n);
        for i in 0..n {
            let shift = if j % 2 == 0 { 0.0 } else { 0.5 };
            let (a, c) = ((f64::from(i) + shift - 0.5) * step, (f64::from(i) + shift + 0.5) * step);
            let m = p2((a + c) * 0.5, (t0 + t1) * 0.5);
            let mut p = quad(p2(a, t0), p2(c, t1)).to_vec();
            // cut to the walls: over a tile the line is all but straight
            let at_wall = |q: DVec2| { let n = out(q.x / BALL, q.y) * BALL; n.x.abs().max(n.z.abs()) - SIDE + 0.02 };
            let e = 1e-3;
            let g = p2(at_wall(m + p2(e, 0.0)) - at_wall(m - p2(e, 0.0)), at_wall(m + p2(0.0, e)) - at_wall(m - p2(0.0, e))) / (2.0 * e);
            let far = at_wall(m);
            if far > 0.45 {
                continue;
            }
            if far > -0.45 {
                p = clip(&p, m - g * (far / g.length_squared().max(1e-9)), -g.normalize_or_zero());
            }
            if p.len() < 3 {
                continue;
            }
            // rays of lozenges to the corners and the middles of the walls
            let turn = (m.x / BALL / (TAU / 16.0)).rem_euclid(1.0);
            let ray = turn.min(1.0 - turn) * TAU / 16.0 * r;
            let width = 0.30 * (1.0 - (f64::from(j % 8) - 3.5).abs() / 4.5);
            let c = if j % 24 == 0 || j == rows - 1 { k.green } else if j % 24 == 1 { k.gilt }
                else if ray < width * 0.45 { k.amber } else if ray < width { k.green }
                else if luck(i as u32, j as u32) > 0.965 { ware(F::Faience, 0.60, 0.47, 0.29) } else { k.cream };
            b.tile(w, &p, TILE, c);
        }
    }
    b.done(w);
    // over the crown the plane is the floor's
    let flat = |p: DVec2| { let y = (BALL * BALL - p.length_squared()).max(0.0).sqrt(); let n = v(p.x, y, p.y) / BALL; (o + n * BALL, -n) };
    let mut b = Bed::new(&flat, 0.5);
    skylight(w, &mut b, &flat, DVec2::ZERO, &|a| DVec2::from_angle(a) * EYE);
    b.done(w);
    // shell in courses
    let inner = ((EYE + 0.02) / BALL).asin();
    for i in 0..24 {
        let (f0, f1) = (TAU * f64::from(i) / 24.0, TAU * f64::from(i + 1) / 24.0);
        for j in 0..6 {
            let on = |p: DVec2| {
                let reach = (SIDE + 0.36) / p.x.cos().abs().max(p.x.sin().abs());
                let most = (reach / BALL).min(low / BALL).asin();
                let n = out(p.x, (inner + (most - inner) * p.y) * BALL);
                (o + n * BALL, -n)
            };
            w.add(patch(&on, p2(f0, f64::from(j) / 6.0), p2(f1, f64::from(j + 1) / 6.0), [-0.28, -0.002], [4, 3]), k.bed);
        }
    }
}

/// Marble mosaic: a star in rings, a field of small hexagons with flowers, a meander round it.
fn floor(w: &mut Works) {
    let k = &WARE;
    let at = |p: DVec2| (v(p.x, HALL - 0.010, MIDDLE + p.y), DVec3::Y);
    let mut b = Bed::new(&at, 0.55);
    let marble = |r: f32, g: f32, b: f32| ware(F::Marble, r, g, b);
    let (ink, rose, bone, ochre, green) = (marble(0.030, 0.045, 0.042), marble(0.36, 0.085, 0.050), marble(0.70, 0.66, 0.57), marble(0.56, 0.36, 0.13), marble(0.06, 0.17, 0.11));
    let cut_ = Cut { joint: 0.0022, thick: 0.009, bevel: 0.0, lean: 0.004 };
    let tone = |p: DVec2, q: Coat| { let g = ground(p, q); Coat { color: q.color * 0.55 + g.color * 0.45, ..q } };
    let s = SIDE;
    for i in 0..4 {
        // the border, mitred at the corners
        let turn = DVec2::from_angle(FRAC_PI_2 * f64::from(i));
        let on = |p: DVec2| at(turn.rotate(p));
        let mut e = Bed::new(&on, 0.55);
        e.mosaic(p2(-s, -s), p2(s, -s + 0.36), 0.024, cut_, |p| (p.x.abs() <= -p.y).then(|| tone(p, key(p.x + s, p.y + s, ink, rose, bone))));
        e.done(w);
    }
    // the star: courses of wedges
    let big = 1.72;
    let rings = 62;
    for j in 0..rings {
        let (r0, r1) = (big * f64::from(j) / f64::from(rings), big * f64::from(j + 1) / f64::from(rings));
        let r = (r0 + r1) * 0.5;
        let n = ((TAU * r / 0.028 / 16.0).round().max(1.0) * 16.0) as u32;
        for i in 0..n {
            let (a, c) = (TAU * f64::from(i) / f64::from(n), TAU * f64::from(i + 1) / f64::from(n));
            let m = (a + c) * 0.5;
            // two stars of eight points, one turned behind the other
            let near = |turn: f64| { let q = ((m + turn) / (TAU / 8.0)).rem_euclid(1.0); (q - 0.5).abs() * 2.0 };
            let (one, two) = (1.0 - near(0.0), 1.0 - near(TAU / 16.0));
            let side = ((m) / (TAU / 16.0)).rem_euclid(2.0) < 1.0;
            let q = DVec2::from_angle(m) * r;
            let color = if r < 0.10 { ochre } else if r < 0.13 { ink } else if r < 0.30 { if (m * 12.0).sin() > 0.0 { rose } else { bone } } else if r < 0.33 { ink }
                else if r < 1.36 && one < (1.36 - r) * 0.62 { if side { rose } else { ochre } }
                else if r < 1.20 && two < (1.20 - r) * 0.72 { if side { green } else { ink } }
                else if r < 1.40 { bone } else if r < 1.43 { ink } else if r < 1.64 { if ((m * 24.0 / TAU).rem_euclid(1.0) - 0.5).abs() * 2.0 < (r - 1.43) / 0.21 { green } else { bone } } else { ink };
            let p = [DVec2::from_angle(a) * r0, DVec2::from_angle(a) * r1, DVec2::from_angle(c) * r1, DVec2::from_angle(c) * r0];
            let p: Vec<DVec2> = if j == 0 { vec![DVec2::ZERO, p[1], p[2]] } else { p.to_vec() };
            b.stone(&p, cut_, tone(q, color));
        }
    }
    // hexagons between, every seventh the heart of a flower
    let r = 0.0415;
    let (dx, dy) = (r * 3f64.sqrt(), r * 1.5);
    let e = s - 0.36;
    let n = (e / dy) as i32 + 1;
    for j in -n..=n {
        for i in -n..=n {
            let o = p2((f64::from(i) + 0.5 * f64::from(j.rem_euclid(2))) * dx, f64::from(j) * dy);
            let p: Vec<DVec2> = (0..6).map(|q| o + DVec2::from_angle(PI / 6.0 + f64::from(q) * PI / 3.0) * r).collect();
            let mut p = crate::laying::trim(&p, DVec2::splat(-e), DVec2::splat(e));
            if o.length() < big - r {
                continue;
            }
            if o.length() < big + r * 1.1 {
                let d = o.normalize();
                p = clip(&p, d * big, d);
            }
            if p.len() < 3 {
                continue;
            }
            let u = (i - j.div_euclid(2)).rem_euclid(7);
            let t = j.rem_euclid(7);
            let near = |a: i32, b: i32| { let (x, y) = ((u - a + 3).rem_euclid(7) - 3, (t - b + 3).rem_euclid(7) - 3); (x.abs() + y.abs() + (x + y).abs()) / 2 };
            let c = match near(0, 0) { 0 => ochre, 1 => rose, _ if near(3, 3) == 0 => ink, _ => bone };
            b.stone(&p, cut_, tone(o, c));
        }
    }
    b.done(w);
    for i in 0..4 {
        for j in 0..4 {
            let o = v(-s + s * 0.5 * f64::from(i), HALL - 0.34, MIDDLE - s + s * 0.5 * f64::from(j));
            w.block(o, o + v(s * 0.5, 0.329, s * 0.5), 0.0, k.bed);
        }
    }
}

/// Column of green marble with a gilt capital of leaves.
fn column(w: &mut Works, at: DVec3, high: f64) {
    let k = &WARE;
    w.add(lathe(&pts(&[(0.0, 0.0), (0.158, 0.0), (0.158, 0.060), (0.150, 0.070), (0.156, 0.092), (0.146, 0.112), (0.126, 0.120), (0.122, 0.140), (0.134, 0.154), (0.128, 0.170), (0.110, 0.180), (0.0, 0.180)]), at, 40), k.white);
    let top = high - 0.30;
    // the shaft swells a little
    let shaft: Vec<(f64, f64)> = (0..=10).map(|i| { let t = f64::from(i) / 10.0; (0.106 - 0.014 * t + 0.004 * (PI * t).sin(), 0.180 + (top - 0.180) * t) }).collect();
    let line: Vec<(f64, f64)> = [(0.0, 0.180)].into_iter().chain(shaft).chain([(0.0, top)]).collect();
    w.add(lathe(&pts(&line), at, 40), k.verde);
    w.add(lathe(&pts(&[(0.0, 0.0), (0.100, 0.0), (0.108, 0.010), (0.100, 0.022), (0.090, 0.028), (0.092, 0.090), (0.108, 0.170), (0.140, 0.222), (0.0, 0.222)]), at + DVec3::Y * top, 40), k.gilt);
    let big = w.shape(moved(leaf(0.165, 0.066, 0.075), DMat3::from_rotation_z(FRAC_PI_2 * 0.86), v(0.096, 0.0, 0.0)), F::Gilt);
    for (n, y, turn, size) in [(8, 0.026, 0.0, 0.85), (8, 0.060, 0.5, 1.0)] {
        for i in 0..n {
            w.put(big, k.gilt, at + DVec3::Y * (top + y), DMat3::from_rotation_y(TAU * (f64::from(i) + turn) / f64::from(n)) * size);
        }
    }
    w.block(at + v(-0.150, top + 0.222, -0.150), at + v(0.150, high, 0.150), 0.010, k.white);
}

/// Standing lamp of bronze with five flowers of light.
fn torchere(w: &mut Works, at: DVec3) {
    let k = &WARE;
    w.add(lathe(&pts(&[(0.0, 0.0), (0.215, 0.0), (0.215, 0.050), (0.200, 0.066), (0.180, 0.070), (0.176, 0.150), (0.160, 0.165), (0.0, 0.165)]), at, 8), k.verde);
    w.add(lathe(&pts(&[(0.0, 0.165), (0.150, 0.165), (0.140, 0.195), (0.090, 0.215), (0.062, 0.260), (0.080, 0.330), (0.070, 0.395), (0.036, 0.440), (0.044, 0.460), (0.030, 0.480), (0.024, 0.900), (0.036, 0.930), (0.044, 0.950), (0.030, 0.975), (0.022, 1.000), (0.019, 1.640), (0.036, 1.665), (0.056, 1.720), (0.046, 1.775), (0.020, 1.800), (0.030, 1.822), (0.012, 1.850), (0.0, 1.856)]), at, 28), BRONZE);
    let l = w.shape(leaf(0.150, 0.060, 0.050), F::Brass);
    for (y, r, a, n) in [(0.44, 0.034, 1.15, 6), (0.24, 0.085, 0.95, 8), (1.66, 0.030, 0.75, 6)] {
        for i in 0..n {
            let t = DMat3::from_rotation_y(TAU * f64::from(i) / f64::from(n));
            w.put(l, BRONZE, at + t * v(r, y, 0.0), t * DMat3::from_rotation_z(a));
        }
    }
    let curve: Vec<DVec3> = (0..=24).map(|i| { let t = f64::from(i) / 24.0; v(0.03 + 0.225 * t, 1.700 - 0.075 * (PI * t).sin() + 0.16 * t * t, 0.0) }).collect();
    let mut arm = tube(&curve, 0.0085, 10);
    let scroll: Vec<DVec3> = (0..=28).map(|i| { let t = f64::from(i) / 28.0; let (r, a) = (0.046 * (1.0 - 0.82 * t), 1.9 - t * 8.4); v(0.105 + r * a.cos(), 1.610 + r * a.sin(), 0.0) }).collect();
    join(&mut arm, &tube(&scroll, 0.0050, 8));
    let arm = w.shape(arm, F::Brass);
    let parts = tulip();
    let shapes = [w.shape(parts[0].clone(), F::Brass), w.shape(parts[1].clone(), F::Lamp), w.shape(parts[2].clone(), F::Lamp)];
    for i in 0..5 {
        let t = DMat3::from_rotation_y(TAU * f64::from(i) / 5.0 + 0.3);
        w.put(arm, BRONZE, at, t);
        for (q, c) in shapes.iter().zip([k.brass, OPAL, BULB]) {
            w.put(*q, c, at + t * (curve[24] - DVec3::Y * 0.008), t * 1.12);
        }
    }
    let o = at + DVec3::Y * 1.690;
    w.lamps.push(Lamp { center: o, half_u: v(0.22, 0.0, 0.0), half_v: v(0.0, 0.0, 0.22), light: Vec3::new(20.0, 14.8, 8.8) });
    w.lamps.push(Lamp { center: o + DVec3::Y * 0.21, half_u: v(0.0, 0.0, 0.22), half_v: v(0.22, 0.0, 0.0), light: Vec3::new(15.0, 11.1, 6.6) });
}

/// The ticket booth, front towards +Z.
fn booth(w: &mut Works) {
    let k = &WARE;
    let (hx, hz) = (0.98, 0.66);
    let (sill, head) = (1.02, 2.08);
    w.block(v(-hx - 0.03, 0.0, -hz - 0.03), v(hx + 0.03, 0.14, hz + 0.03), 0.012, k.verde);
    let round = |x: f64, z: f64, y: f64| -> Vec<[DVec3; 3]> { [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)].iter().map(|(a, b): &(f64, f64)| [v(a * x, y, b * z), v(*a, 0.0, *b), DVec3::Y]).collect() };
    w.add(run(&round(hx, hz, 0.14), &foot(0.028, 0.11), true), OAK);
    // walls below the counter, with carved boards
    w.block(v(-hx, 0.14, -hz), v(hx, sill, hz), 0.004, OAK_UP);
    let y = (0.27 + sill) * 0.5;
    for s in [-1.0, 1.0] {
        carved(w, v(s * hx * 0.49, y, hz + 0.004), DVec3::X * 0.400, DVec3::Y * 0.300, DVec3::Z, OAK, 0.014);
        carved(w, v(s * (hx + 0.004), y, 0.0), DVec3::Z * -s * 0.500, DVec3::Y * 0.300, DVec3::X * s, OAK, 0.014);
    }
    // counter: marble where the money lies, moulding under it
    w.add(run(&round(hx, hz, sill - 0.06), &cap(0.075, 0.062), true), OAK);
    w.block(v(-hx - 0.09, sill, -hz - 0.09), v(hx + 0.09, sill + 0.032, hz + 0.09), 0.012, k.white);
    let top = sill + 0.032;
    // corner posts, turned
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let o = v(x * (hx - 0.05), top, z * (hz - 0.05));
        let h = head - top;
        w.add(lathe(&pts(&[(0.0, 0.0), (0.048, 0.0), (0.048, 0.050), (0.036, 0.062), (0.042, 0.078), (0.030, 0.094), (0.026, 0.120), (0.034, 0.180), (0.040, 0.260), (0.030, 0.380), (0.024, h - 0.200), (0.034, h - 0.180), (0.026, h - 0.160), (0.036, h - 0.110), (0.050, h - 0.050), (0.050, h), (0.0, h)]), o, 28), OAK_UP);
    }
    // windows: leaded sides, an arch with a brass grille in front
    let light = |w: &mut Works, mid: DVec3, x: DVec3, half: f64, out: DVec3| {
        let h = (head - top) * 0.5;
        ring(w, mid, x * half, DVec3::Y * h, out, &[(-0.045, -0.022), (0.0, -0.022), (0.0, 0.022), (-0.020, 0.022), (-0.030, 0.012), (-0.045, 0.010)], OAK);
        let at = |p: DVec2| (mid + x * p.x + DVec3::Y * p.y, out);
        let mut b = Bed::new(&at, 0.5);
        let pane = Cut { joint: 0.004, thick: 0.004, bevel: 0.0, lean: 0.010 };
        let (a, c) = (half - 0.045, h - 0.045);
        // clear lozenges under a band of colour
        let band = c - 0.20;
        let n = (a * 2.0 / 0.15).round().max(2.0);
        let d = p2(a * 2.0 / n, (band + c) / ((band + c) / 0.22).round());
        for i in 0..=n as i32 {
            for j in 0..=((band + c) / d.y).round() as i32 {
                for half in [0.0, 0.5] {
                    let o = p2(-a + d.x * (f64::from(i) + half), -c + d.y * (f64::from(j) + half));
                    let p = crate::laying::trim(&[o - p2(0.0, d.y * 0.5), o + p2(d.x * 0.5, 0.0), o + p2(0.0, d.y * 0.5), o - p2(d.x * 0.5, 0.0)], p2(-a, -c), p2(a, band));
                    if p.len() > 2 && crate::laying::area(&p).abs() > 2e-4 {
                        b.tile(w, &p, pane, ware(F::Glass, 1.0, 1.0, 1.0));
                        w.add(came(&at, &p, 0.005, 0.004, true), k.lead);
                    }
                }
            }
        }
        let m = (a * 2.0 / 0.11).round() as u32;
        for i in 0..m {
            let (x0, x1) = (-a + 2.0 * a * f64::from(i) / f64::from(m), -a + 2.0 * a * f64::from(i + 1) / f64::from(m));
            let xm = (x0 + x1) * 0.5;
            let tip: Vec<DVec2> = (0..=8).map(|q| { let t = f64::from(q) / 8.0; p2(x1 + (x0 - x1) * t, band + 0.03 + 0.11 * (PI * t).sin()) }).collect();
            let petal: Vec<DVec2> = [p2(x0, band), p2(x1, band)].into_iter().chain(tip.iter().copied()).collect();
            b.tile(w, &petal, pane, if i % 2 == 0 { jewel(0.95, 0.42, 0.06) } else { jewel(0.80, 0.70, 0.42) });
            for (from, to) in [(0, 4), (4, 8)] {
                let q: Vec<DVec2> = tip[from..=to].iter().rev().copied().chain(if from == 0 { [p2(xm, c), p2(x1, c)] } else { [p2(x0, c), p2(xm, c)] }.into_iter().rev()).collect();
                let q = if crate::laying::area(&q) < 0.0 { q.into_iter().rev().collect() } else { q };
                b.tile(w, &q, pane, jewel(0.05, 0.36, 0.20));
            }
            w.add(came(&at, &tip, 0.006, 0.005, false), k.lead);
        }
        w.add(came(&at, &[p2(-a, band), p2(a, band)], 0.008, 0.006, false), k.lead);
        b.done(w);
    };
    let my = (head + top) * 0.5;
    for s in [-1.0, 1.0] {
        light(w, v(s * (hx - 0.05), my, 0.0), DVec3::Z * -s, hz - 0.10, DVec3::X * s);
        light(w, v(s * 0.655, my, hz - 0.05), DVec3::X, 0.270, DVec3::Z);
        light(w, v(s * 0.44, my, -hz + 0.05), DVec3::NEG_X, 0.435, DVec3::NEG_Z);
    }
    // the ticket window: arched board, brass bars, a bowl worn into the marble
    let (a, h) = (0.385, head - top);
    let mut hole = vec![p2(-0.26, 0.0), p2(0.26, 0.0)];
    hole.extend((0..=20).map(|i| { let f = PI * f64::from(i) / 20.0; p2(0.26 * f.cos(), 0.60 + 0.26 * f.sin()) }));
    let out: Vec<DVec2> = [p2(-a, 0.0)].into_iter().chain(hole[..1].iter().copied()).chain(hole[2..].iter().rev().copied()).chain([p2(0.26, 0.0), p2(a, 0.0), p2(a, h), p2(-a, h)]).collect();
    let at = v(0.0, top, hz - 0.05);
    w.add(moved(pierced(&out, &[], -0.020, 0.020), DMat3::IDENTITY, at), OAK_UP);
    let mut line: Vec<[DVec3; 3]> = vec![[at + v(0.26, 0.0, 0.020), DVec3::X, DVec3::Z]];
    line.extend((0..=24).map(|i| { let f = PI * f64::from(i) / 24.0; [at + v(0.26 * f.cos(), 0.60 + 0.26 * f.sin(), 0.020), v(f.cos(), f.sin(), 0.0), DVec3::Z] }));
    line.push([at + v(-0.26, 0.0, 0.020), DVec3::NEG_X, DVec3::Z]);
    w.add(run(&line, &pts(&[(0.0, 0.0), (0.0, 0.010), (0.010, 0.018), (0.026, 0.018), (0.034, 0.010), (0.046, 0.008), (0.046, 0.0)]), false), k.gilt);
    let mut bars = tube(&[at + v(-0.26, 0.17, 0.0), at + v(0.26, 0.17, 0.0)], 0.008, 10);
    join(&mut bars, &tube(&[at + v(-0.26, 0.60, 0.0), at + v(0.26, 0.60, 0.0)], 0.008, 10));
    for i in -4i32..=4 {
        let x = 0.052 * f64::from(i);
        join(&mut bars, &tube(&[at + v(x, 0.17, 0.0), at + v(x, 0.60, 0.0)], 0.0045, 8));
        let f = FRAC_PI_2 - f64::from(i) * PI / 10.0;
        join(&mut bars, &tube(&[at + v(0.05 * f.cos(), 0.60 + 0.05 * f.sin(), 0.0), at + v(0.258 * f.cos(), 0.60 + 0.258 * f.sin(), 0.0)], 0.0045, 8));
    }
    w.add(bars, k.brass);
    w.add(lathe(&pts(&[(0.0, 0.002), (0.075, 0.002), (0.098, 0.006), (0.104, 0.003), (0.104, 0.0), (0.0, 0.0)]), at + v(0.0, 0.0, 0.055), 32), k.brass);
    // frieze with its name, cornice, dome of copper
    w.block(v(-hx + 0.01, head, -hz + 0.01), v(hx - 0.01, head + 0.20, hz - 0.01), 0.003, OAK);
    w.add(moved(cut("TICKETS", 0.115, 0.006), DMat3::IDENTITY, v(0.0, head + 0.042, hz - 0.011)), k.gilt);
    let c = crate::coach::arabesque(0.23, 0.060);
    for s in [-1.0, 1.0] {
        let on = |p: DVec2| (v(s * 0.66 + p.x, head + 0.10 + p.y, hz - 0.010), DVec3::Z);
        w.add(relief(&on, p2(-0.25, -0.066), p2(0.25, 0.066), 0.0024, 0.001, &|p| c.height(p, 0.008)), k.gilt);
        let on = |p: DVec2| (v(s * (hx - 0.010), head + 0.10 + p.y, -s * p.x), DVec3::X * s);
        w.add(relief(&on, p2(-0.25, -0.066), p2(0.25, 0.066), 0.0024, 0.001, &|p| c.height(p, 0.008)), k.gilt);
    }
    w.add(run(&round(hx - 0.01, hz - 0.01, head + 0.20), &cap(0.15, 0.15), true), OAK);
    let roof = head + 0.35;
    w.block(v(-hx - 0.10, roof - 0.02, -hz - 0.10), v(hx + 0.10, roof + 0.02, hz + 0.10), 0.006, OAK);
    // teeth under the cornice
    let tooth = w.shape(soft_box(v(-0.014, -0.034, -0.020), v(0.014, 0.0, 0.020), 0.002), F::Varnish);
    for (n, side) in [(26, 0), (17, 1)] {
        for i in 0..n {
            let t = (f64::from(i) + 0.5) / f64::from(n) * 2.0 - 1.0;
            for s in [-1.0, 1.0] {
                let (o, turn) = if side == 0 { (v(t * hx, head + 0.212, s * (hz + 0.022)), DMat3::IDENTITY) } else { (v(s * (hx + 0.022), head + 0.212, t * hz), DMat3::from_rotation_y(FRAC_PI_2)) };
                w.put(tooth, OAK, o, turn);
            }
        }
    }
    let copper = ware(F::Brass, 0.60, 0.27, 0.13);
    let drum = lathe(&pts(&[(0.0, 0.0), (0.62, 0.0), (0.60, 0.05), (0.52, 0.07), (0.50, 0.12), (0.44, 0.22), (0.32, 0.31), (0.19, 0.36), (0.12, 0.41), (0.09, 0.47), (0.0, 0.48)]), DVec3::ZERO, 8);
    w.add(moved(drum, DMat3::from_diagonal(v(1.28, 1.0, 0.86)) * DMat3::from_rotation_y(PI / 8.0), v(0.0, roof + 0.02, 0.0)), copper);
    w.add(lathe(&pts(&[(0.0, 0.0), (0.050, 0.0), (0.034, 0.020), (0.022, 0.040), (0.052, 0.080), (0.060, 0.110), (0.044, 0.145), (0.016, 0.165), (0.022, 0.180), (0.010, 0.215), (0.0, 0.260)]), v(0.0, roof + 0.49, 0.0), 24), k.gilt);
    // lit inside, with a stool and a rack for the tickets
    w.lamps.push(Lamp { center: v(0.0, head - 0.03, 0.0), half_u: v(0.30, 0.0, 0.0), half_v: v(0.0, 0.0, 0.20), light: Vec3::new(11.0, 8.0, 4.6) });
    w.add(lathe(&pts(&[(0.0, -0.09), (0.05, -0.085), (0.10, -0.06), (0.12, -0.02), (0.12, 0.0), (0.0, 0.0)]), v(0.0, head, 0.0), 28), OPAL);
    w.block(v(-0.50, top, -hz + 0.13), v(0.50, top + 0.42, -hz + 0.24), 0.006, OAK);
    for i in 0..7 {
        for j in 0..3 {
            let o = v(-0.42 + 0.14 * f64::from(i), top + 0.05 + 0.13 * f64::from(j), -hz + 0.241);
            let c = [k.ivory.color, k.ruby.color * 1.6, k.cobalt.color * 2.0, Vec3::new(0.62, 0.48, 0.16)][(luck(i, j) * 3.99) as usize];
            w.block(o + v(-0.045, 0.0, 0.0), o + v(0.045, 0.075, 0.010), 0.002, Coat { finish: F::Print, color: c });
        }
    }
}

/// An oak bench 2.5 m long with carved back and scrolled ends; its back is at z = -0.36, one sits
/// facing +Z.
fn seat(w: &mut Works) {
    let k = &WARE;
    let half = 1.25;
    // ends: one board, sawn in scrolls
    let mut o = pts(&[(0.30, 0.0), (0.30, 0.06), (0.24, 0.10), (0.20, 0.20), (0.24, 0.32), (0.30, 0.38), (0.30, 0.44)]);
    o.extend((0..=14).map(|i| { let a = -0.9 + 3.9 * f64::from(i) / 14.0; p2(0.235 + 0.072 * a.cos(), 0.600 + 0.072 * a.sin()) }));
    o.extend(pts(&[(0.10, 0.575), (-0.02, 0.600), (-0.12, 0.680), (-0.19, 0.800), (-0.235, 0.930)]));
    o.extend((0..=12).map(|i| { let a = 0.1 + 3.4 * f64::from(i) / 12.0; p2(-0.298 + 0.060 * a.cos(), 0.985 + 0.060 * a.sin()) }));
    o.extend(pts(&[(-0.335, 0.880), (-0.300, 0.500), (-0.290, 0.300), (-0.330, 0.060), (-0.330, 0.0), (-0.20, 0.0), (-0.15, 0.060), (0.0, 0.110), (0.12, 0.060), (0.17, 0.0)]));
    let side = DMat3::from_cols(DVec3::Z, DVec3::Y, DVec3::NEG_X);
    let end = pierced(&o, &[], -0.026, 0.026);
    for x in [-half, 0.0, half] {
        w.add(moved(end.clone(), side, v(x, 0.0, 0.0)), OAK_UP);
        for (z, y, r) in [(0.235, 0.600, 0.040), (-0.298, 0.985, 0.032)] {
            for s in [-1.0, 1.0] {
                w.add(moved(lathe(&pts(&[(0.0, 0.0), (r, 0.0), (r * 0.94, 0.007), (r * 0.60, 0.008), (r * 0.42, 0.016), (0.0, 0.019)]), DVec3::ZERO, 24), DMat3::from_rotation_z(-FRAC_PI_2 * s), v(x + s * 0.026, y, z)), OAK);
            }
        }
    }
    // seat of round-edged slats, hollowed a little
    for i in 0..6 {
        let z = -0.215 + 0.088 * f64::from(i);
        let y = 0.440 - 0.020 * (PI * f64::from(i) / 5.0).sin() + 0.004 * f64::from(i);
        w.block(v(-half + 0.026, y - 0.026, z - 0.040), v(half - 0.026, y, z + 0.040), 0.008, OAK);
    }
    w.block(v(-half + 0.026, 0.35, 0.205), v(half - 0.026, 0.418, 0.232), 0.004, OAK);
    // back: slats, a carved board in each half, a rail with a roll
    let lean = |y: f64| v(0.0, y, -0.215 - 0.17 * (y - 0.46));
    let n = v(0.0, 0.17, 1.0).normalize();
    let up = v(0.0, 1.0, -0.17).normalize();
    for s in [-1.0, 1.0] {
        let m = lean(0.700) + DVec3::X * s * half * 0.5;
        let turn = DMat3::from_cols(DVec3::X, up, n);
        w.add(moved(soft_box(v(-half * 0.5 + 0.026, -0.215, -0.012), v(half * 0.5 - 0.026, 0.215, 0.010), 0.004), turn, m), OAK);
        carved(w, m + n * 0.0145, DVec3::X * (half * 0.5 - 0.10), up * 0.125, n, OAK, 0.009);
    }
    let l = [-half + 0.026, half - 0.026].map(|x| [lean(0.915) + DVec3::X * x, n, up]);
    w.add(run(&l, &pts(&[(-0.022, -0.030), (0.020, -0.030), (0.030, -0.012), (0.026, 0.004), (0.034, 0.018), (0.040, 0.044), (0.024, 0.066), (0.0, 0.074), (-0.022, 0.066)]), false), OAK);
    let _ = k;
}

/// The bench in a bay of the platform, back to the wall.
pub(crate) fn bench(w: &mut Works) {
    let mut b = Works::default();
    seat(&mut b);
    w.append(&b, v(0.0, PLATFORM, WALL - 0.47), PI);
}

/// Clock with two faces, hung over the platform from `top`; it is looked at along the line.
pub(crate) fn clock(w: &mut Works, top: f64) {
    let k = &WARE;
    let (y, z, r) = (PLATFORM + 2.62, 6.0, 0.235);
    let o = v(0.0, y, z);
    // stem with knots, rose at the vault
    let hang = top - y;
    w.add(lathe(&pts(&[(0.0, r + 0.02), (0.050, r + 0.02), (0.056, r + 0.045), (0.030, r + 0.070), (0.036, r + 0.090), (0.014, r + 0.120), (0.012, hang * 0.62), (0.026, hang * 0.62 + 0.020), (0.026, hang * 0.62 + 0.036), (0.012, hang * 0.62 + 0.056), (0.012, hang - 0.090), (0.040, hang - 0.060), (0.085, hang - 0.030), (0.095, hang + 0.02), (0.0, hang + 0.02)]), o, 24), k.brass);
    let turn = DMat3::from_rotation_z(-FRAC_PI_2);
    let deep = 0.075;
    // the case: a drum between two moulded rims, open to the dials
    let rim: Vec<[DVec3; 3]> = (0..64).map(|i| { let a = TAU * f64::from(i) / 64.0; let d = v(0.0, a.sin(), a.cos()); [o + d * r, d, DVec3::X] }).collect();
    w.add(run(&rim, &pts(&[(-0.016, -deep - 0.004), (0.004, -deep - 0.016), (0.022, -deep - 0.012), (0.030, -deep + 0.004), (0.022, -deep + 0.018), (0.012, -deep + 0.026), (0.018, 0.0), (0.012, deep - 0.026), (0.022, deep - 0.018), (0.030, deep - 0.004), (0.022, deep + 0.012), (0.004, deep + 0.016), (-0.016, deep + 0.004)]), true), k.brass);
    w.add(moved(lathe(&pts(&[(0.0, -deep), (r - 0.004, -deep), (r - 0.004, deep), (0.0, deep)]), DVec3::ZERO, 64), turn, o), ware(F::Lamp, 1.15, 1.0, 0.72));
    for s in [-1.0, 1.0] {
        // the face as one reads it: x to the right, y up, z towards us
        let face = DMat3::from_cols(DVec3::Z * -s, DVec3::Y, DVec3::X * s);
        let on = |p: DVec2, h: f64| o + face * v(p.x, p.y, deep + h);
        for (i, n) in ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"].into_iter().enumerate() {
            let a = -TAU * i as f64 / 12.0;
            let q = DMat3::from_rotation_z(a);
            w.add(moved(moved(cut(n, 0.052, 0.0015), q, q * v(0.0, r * 0.66, 0.0)), face, on(DVec2::ZERO, 0.0)), INK);
        }
        for i in 0..60 {
            let a = TAU * f64::from(i) / 60.0;
            let d = DVec2::from_angle(a);
            let long = if i % 5 == 0 { 0.018 } else { 0.009 };
            w.add(tube(&[on(d * (r * 0.93), 0.0005), on(d * (r * 0.93 - long), 0.0005)], if i % 5 == 0 { 0.0022 } else { 0.0011 }, 5), INK);
        }
        // nine minutes past ten
        for (a, long, wide) in [(TAU * (0.25 - 10.15 / 12.0), 0.125, 0.020), (TAU * (0.25 - 9.0 / 60.0), 0.190, 0.014)] {
            let d = DVec2::from_angle(a);
            let c = d.perp();
            let p = [d * -0.035 - c * wide * 0.25, d * -0.035 + c * wide * 0.25, d * long * 0.62 + c * wide * 0.22, d * long * 0.74 + c * wide * 0.62, d * long, d * long * 0.74 - c * wide * 0.62, d * long * 0.62 - c * wide * 0.22];
            let p: Vec<DVec2> = p.into_iter().rev().collect();
            w.add(moved(moved(pierced(&p, &[], 0.0040, 0.0056), face, DVec3::ZERO), DMat3::IDENTITY, on(DVec2::ZERO, 0.0)), INK);
        }
        w.add(moved(lathe(&pts(&[(0.0, 0.0), (0.011, 0.0), (0.009, 0.008), (0.0, 0.010)]), DVec3::ZERO, 16), DMat3::from_cols(DVec3::Y, DVec3::X * s, DVec3::Z * s), on(DVec2::ZERO, 0.001)), k.brass);
    }
    // scrolls and leaves above and below
    for s in [-1.0, 1.0] {
        let mut m = foreplay_polyamour::building_pieces::PieceMesh::default();
        for (y0, up, big) in [(r + 0.030, 1.0, 0.078), (-r - 0.024, -1.0, 0.056)] {
            let l: Vec<DVec3> = (0..=36).map(|i| { let t = f64::from(i) / 36.0; let (q, a) = (big * (1.0 - 0.84 * t), -FRAC_PI_2 + t * 9.6); v(0.0, y0 + up * (big + q * a.sin()), s * (0.050 + big + q * a.cos())) }).collect();
            join(&mut m, &tube(&l, 0.0062, 8));
            join(&mut m, &moved(leaf(big * 1.1, big * 0.5, 0.02), DMat3::from_cols(v(0.0, up * 0.35, s).normalize(), v(0.0, up, -s * 0.35).normalize(), DVec3::X), v(0.0, y0 + up * big * 0.2, s * 0.05)));
        }
        w.add(moved(m, DMat3::IDENTITY, o), k.gilt);
    }
    w.add(lathe(&pts(&[(0.0, -r - 0.130), (0.010, -r - 0.122), (0.020, -r - 0.100), (0.010, -r - 0.082), (0.026, -r - 0.060), (0.040, -r - 0.030), (0.034, -r - 0.016), (0.0, -r - 0.014)]), o, 20), k.gilt);
    for s in [-1.0, 1.0] {
        w.lamps.push(Lamp { center: o + DVec3::X * s * (deep + 0.03), half_u: DVec3::Y * 0.15, half_v: DVec3::Z * s * 0.15, light: Vec3::new(1.15, 1.0, 0.72) });
    }
}

/// Two leaves of bronze bars and scrolls, shut across a doorway.
fn gates(w: &mut Works, at: DVec3) {
    let k = &WARE;
    let d = DOOR - 0.03;
    let top = |x: f64| door_top(x, d) - 0.035;
    // frame along the opening
    let mut line = vec![v(d - 0.02, 0.0, 0.0), v(d - 0.02, 1.70, 0.0)];
    line.extend((1..24).map(|i| { let x = (d - 0.02) * (PI * f64::from(i) / 24.0).cos(); v(x, top(x), 0.0) }));
    line.extend([v(-d + 0.02, 1.70, 0.0), v(-d + 0.02, 0.0, 0.0)]);
    let mut m = tube(&line, 0.022, 12);
    for s in [-1.0, 1.0] {
        join(&mut m, &soft_box(v((s * 0.030f64).min(s * 0.004), 0.02, -0.020), v((s * 0.030f64).max(s * 0.004), top(0.0), 0.020), 0.004));
        for y in [0.05, 0.56, 1.10, 1.36] {
            join(&mut m, &soft_box(v((s * 0.02f64).min(s * (d - 0.03)), y - 0.014, -0.012), v((s * 0.02f64).max(s * (d - 0.03)), y + 0.014, 0.012), 0.003));
        }
    }
    w.add(moved(m, DMat3::IDENTITY, at), BRONZE);
    let spear = w.shape(lathe(&pts(&[(0.0, 0.0), (0.010, 0.0), (0.012, 0.014), (0.007, 0.024), (0.020, 0.052), (0.010, 0.090), (0.0, 0.120)]), DVec3::ZERO, 10), F::Gilt);
    let loop_: Vec<DVec3> = (0..=34).map(|i| { let t = f64::from(i) / 34.0; let (r, a) = (0.108 * (1.0 - 0.82 * t), -FRAC_PI_2 + t * 10.2); v(r * a.cos(), r * a.sin(), 0.0) }).collect();
    let curl = w.shape(tube(&loop_, 0.0070, 8), F::Brass);
    let rose = w.shape(moved(lathe(&pts(&[(0.0, -0.012), (0.018, -0.010), (0.026, 0.0), (0.018, 0.010), (0.0, 0.012)]), DVec3::ZERO, 16), DMat3::from_rotation_x(FRAC_PI_2), DVec3::ZERO), F::Gilt);
    let n = 11;
    for s in [-1.0, 1.0] {
        for i in 1..=n {
            let x = s * (0.03 + (d - 0.05) * f64::from(i) / f64::from(n + 1));
            let high = (top(x) - 0.24).max(1.40);
            w.add(moved(tube(&[v(x, 0.56, 0.0), v(x, 1.10, 0.0)], 0.0075, 8), DMat3::IDENTITY, at), BRONZE);
            w.add(moved(tube(&[v(x, 1.36, 0.0), v(x, high, 0.0)], 0.0075, 8), DMat3::IDENTITY, at), BRONZE);
            w.put(spear, k.gilt, at + v(x, high, 0.0), DMat3::IDENTITY);
        }
        for i in 0..5 {
            let x = s * (0.03 + (d - 0.05) * (f64::from(i) + 0.5) / 5.0);
            let flip = DMat3::from_diagonal(v(if i % 2 == 0 { s } else { -s }, if i % 2 == 0 { 1.0 } else { -1.0 }, 1.0));
            let flip = if flip.determinant() < 0.0 { flip * DMat3::from_diagonal(v(1.0, 1.0, -1.0)) } else { flip };
            w.put(curl, BRONZE, at + v(x, 1.23, 0.0), flip);
            w.put(rose, k.gilt, at + v(x, 1.23, 0.0), DMat3::IDENTITY);
        }
        // cast panel below, both sides
        let mid = at + v(s * d * 0.5, 0.305, 0.0);
        w.block(mid + v(-d * 0.5 + 0.04, -0.235, -0.006), mid + v(d * 0.5 - 0.03, 0.235, 0.006), 0.002, BRONZE);
        carved(w, mid - DVec3::Z * 0.0145, DVec3::NEG_X * (d * 0.5 - 0.09), DVec3::Y * 0.185, DVec3::NEG_Z, BRONZE, 0.010);
        w.add(moved(lathe(&pts(&[(0.0, 0.0), (0.020, 0.0), (0.012, 0.012), (0.012, 0.030), (0.026, 0.044), (0.022, 0.062), (0.0, 0.068)]), DVec3::ZERO, 20), DMat3::from_rotation_x(-FRAC_PI_2), at + v(s * 0.10, 1.10, -0.012)), k.brass);
    }
}

/// Oak doors with frosted panes at the head of the stair to the street, daylight behind them.
fn street_doors(w: &mut Works, y: f64, z: f64) {
    let k = &WARE;
    let d = DOOR;
    let day = ware(F::Lamp, 1.9, 2.2, 2.5);
    let turn = DMat3::from_rotation_y(PI);
    let top = door_top(0.0, d);
    for s in [-1.0, 1.0] {
        let o = v(s * d * 0.5, y, z - 0.03);
        let holes = [crate::works::round_rect(p2(-0.50, 0.98), p2(0.50, 1.62), 0.03)];
        w.add(moved(pierced(&quad(p2(-d * 0.5 + 0.003, 0.004), p2(d * 0.5 - 0.003, 1.72)), &holes, 0.0, 0.05), turn, o), OAK_UP);
        w.block(o + v(-0.50, 0.98, -0.022), o + v(0.50, 1.62, -0.014), 0.0, day);
        carved(w, o + v(0.0, 0.52, -0.052), DVec3::NEG_X * 0.50, DVec3::Y * 0.32, DVec3::NEG_Z, OAK, 0.013);
        w.add(tube(&[o + v(-s * 0.62, 0.94, -0.050), o + v(-s * 0.62, 0.96, -0.095), o + v(-s * 0.62, 1.26, -0.095), o + v(-s * 0.62, 1.28, -0.050)], 0.011, 12), k.brass);
    }
    // half-round fan over them
    let at = |p: DVec2| (v(-p.x, y + p.y, z - 0.05), DVec3::NEG_Z);
    let mut b = Bed::new(&at, 0.6);
    let pane = Cut { joint: 0.010, thick: 0.004, bevel: 0.0, lean: 0.006 };
    let edge = |a: f64, t: f64| p2(d * a.cos() * t, 1.78 + (top - 1.78) * a.sin() * t);
    for i in 0..11 {
        let (a, c) = (PI * f64::from(i) / 11.0, PI * f64::from(i + 1) / 11.0);
        b.tile(w, &[edge(a, 0.26), edge(a, 0.80), edge((a + c) * 0.5, 0.82), edge(c, 0.80), edge(c, 0.26)], pane, if i % 2 == 0 { jewel(1.5, 0.95, 0.30) } else { jewel(1.6, 1.65, 1.45) });
        b.tile(w, &[edge(a, 0.82), edge(a, 1.0), edge((a + c) * 0.5, 1.0), edge(c, 1.0), edge(c, 0.82), edge((a + c) * 0.5, 0.84)], pane, jewel(0.10, 0.75, 0.55));
        w.add(came(&at, &[edge(a, 0.24), edge(a, 1.0)], 0.014, 0.008, false), k.brass);
    }
    b.done(w);
    w.add(came(&at, &(0..=30).map(|i| edge(PI * f64::from(i) / 30.0, 0.81)).collect::<Vec<_>>(), 0.014, 0.008, false), k.brass);
    let hub: Vec<DVec2> = (0..=16).map(|i| edge(PI * f64::from(i) / 16.0, 0.25)).collect();
    w.add(patch(&at, p2(-d, 1.72), p2(d, 1.79), [-0.04, 0.030], [1, 1]), OAK);
    b = Bed::new(&at, 0.6);
    b.tile(w, &hub, Cut { joint: 0.0, thick: 0.02, bevel: 0.004, lean: 0.0 }, k.gilt);
    b.done(w);
    // the wall they hang in
    for (x, sx) in [(-d - 0.24, 0.0), (d, 0.24)] {
        let _ = sx;
        w.block(v(x, y - 0.3, z - 0.02), v(x + 0.24, y + top + 0.2, z + 0.2), 0.0, k.bed);
    }
    w.block(v(-d, y - 0.3, z + 0.03), v(d, y + top + 0.2, z + 0.2), 0.0, k.bed);
    w.lamps.push(Lamp { center: v(0.0, y + 1.7, z - 0.16), half_u: v(1.0, 0.0, 0.0), half_v: v(0.0, -0.5, 0.0), light: Vec3::new(3.4, 4.0, 4.6) });
}
