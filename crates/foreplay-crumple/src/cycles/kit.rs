// SPDX-License-Identifier: MPL-2.0
//! What the two-wheelers are made with: round tyres, laced and cast wheels, chains link by link,
//! sprockets, discs, finned cylinders, castings, tanks, mudguards, forks and the small things on
//! a handlebar. A part is `u` behind the front axle, `y` left of the middle, `h` above the road.

use crate::kit::{Bench, Finish, at, blob, coil, ellipse, metal, resample, rod, turned};
use crate::shape::{Curve, Mesh, ease, path};
use crate::vehicle::Matter;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Turn a closed skin the right way out.
pub(crate) fn outward(m: Mesh) -> Mesh {
    let v: f32 = m.tris.iter().map(|t| {
        let c = t.map(|i| m.points[i as usize] - m.points[0]);
        c[0].dot(c[1].cross(c[2]))
    }).sum();
    if v < 0.0 { m.flipped() } else { m }
}

pub(crate) fn tube_steel() -> Matter {
    metal(4.2e8, 6.2e8, 0.35)
}

pub(crate) fn light_alloy() -> Matter {
    Matter { density: 2700.0, young: 7.0e10, ..metal(1.9e8, 3.0e8, 0.22) }
}

/// Bodywork that bends far and then cracks.
pub(crate) fn plastic() -> Matter {
    Matter { kind: crate::vehicle::MatterKind::Plastic, density: 1100.0, young: 2.2e9, poisson: 0.38, yield_curve: vec![[0.0, 3.2e7], [0.3, 4.5e7]], fail_strain: 0.35, ..Matter::default() }
}

/// A tyre and the rim it sits on, given to the crash as one hoop: it goes oval, then folds.
fn hoop(strong: f32) -> Matter {
    Matter { density: 1200.0, ..metal(strong, 1.6 * strong, 0.6) }
}

/// The steering head: how far it leans back, how far behind its line on the road the front tyre
/// touches, and how far the fork stands ahead of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Head {
    pub rake: f32,
    pub trail: f32,
    pub offset: f32,
}

impl Head {
    /// Up along the steering axis.
    pub fn up(self) -> Vec3 {
        let (s, c) = self.rake.to_radians().sin_cos();
        at(s, 0.0, c)
    }

    pub fn ahead(self) -> Vec3 {
        let (s, c) = self.rake.to_radians().sin_cos();
        at(-c, 0.0, s)
    }

    /// Where the axis is `h` above the road.
    pub fn axis(self, h: f32) -> Vec3 {
        at(h * self.rake.to_radians().tan() - self.trail, 0.0, h)
    }

    /// Where the left leg is at that height, `y` from the middle.
    pub fn leg(self, h: f32, y: f32) -> Vec3 {
        self.axis(h) + self.ahead() * self.offset + Vec3::X * y
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tread {
    /// Two or three sweeping grooves a side.
    Sport,
    /// Ribs round and zigzag cuts between them.
    Ribs,
    /// Tall blocks for mud.
    Knobs,
    /// Small square blocks.
    Blocks,
    /// Fine file marks.
    File,
    /// Bare: a racing slick.
    Slick,
}

/// Radius to the crown, width, radius of the bead, how far the weight presses it down.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tyre {
    pub r: f32,
    pub wide: f32,
    pub bead: f32,
    pub sag: f32,
    pub tread: Tread,
}

impl Tyre {
    fn outline() -> Curve<2> {
        let half = [[0.70, 0.0], [0.77, 0.07], [0.92, 0.30], [1.0, 0.54], [0.975, 0.71], [0.86, 0.855], [0.62, 0.950], [0.32, 0.989], [0.0, 1.0]];
        let mut k: Vec<[f32; 2]> = half.iter().map(|p| [-p[0], p[1]]).collect();
        k.extend(half.iter().rev().skip(1).copied());
        Curve::new(&k)
    }

    /// How high the axle rides.
    pub fn hub(self) -> f32 {
        self.r - self.sag
    }

    /// How deep the rubber is cut (below 0) or how high it stands at `s` across and `b` round.
    fn cut(self, s: f32, b: f32) -> f32 {
        let (round, side) = (TAU * self.r, s.abs());
        let half = 0.5 * self.wide;
        let near = |x: f32, w: f32| 1.0 - ease(0.35 * w, 0.65 * w, x.abs());
        match self.tread {
            Tread::Sport => {
                let n = (round / 0.155).round();
                let one = |phase: f32, from: f32, to: f32, lean: f32| {
                    let t = ((b * n + phase + lean * side * side.sqrt()).rem_euclid(1.0) - 0.5) * round / n;
                    near(t, 0.0062) * ease(from - 0.04, from + 0.03, side) * ease(to + 0.03, to - 0.04, side)
                };
                let turn = if s > 0.0 { 0.0 } else { 0.5 };
                -0.0042 * one(turn, 0.10, 0.80, 0.85).max(one(turn + 0.36, 0.42, 0.93, 0.95))
            }
            Tread::Ribs => {
                let zig = ((b * (round / 0.024).round()).fract() - 0.5).abs() * 4.0 - 1.0;
                let mut c = 0.0f32;
                for g in [0.14f32, 0.43, 0.70] {
                    c = c.max(near((side - g) * half - zig * 0.0014, 0.0044));
                }
                let bar = ((b * (round / 0.024).round() + 0.25).fract() - 0.5) * 0.024;
                c = c.max(near(bar, 0.0032) * ease(0.72, 0.76, side) * ease(0.96, 0.92, side));
                -0.0055 * c
            }
            Tread::Knobs => {
                let n = (round / 0.052).round();
                let row = |mid: f32, wide: f32, phase: f32, long: f32| {
                    let t = ((b * n + phase).rem_euclid(1.0) - 0.5) * round / n;
                    ease(wide + 0.0016, wide - 0.0016, ((side - mid) * half).abs()) * ease(long + 0.0018, long - 0.0018, t.abs())
                };
                0.0135 * row(0.17, 0.0068, if s > 0.0 { 0.0 } else { 0.08 }, 0.0085).max(row(0.52, 0.0070, 0.5, 0.0095)).max(row(0.85, 0.0066, 0.04, 0.0110))
            }
            Tread::Blocks => {
                let n = (round / 0.017).round();
                let col = (side * half / 0.0088).floor();
                let across = ((side * half / 0.0088).fract() - 0.5).abs() * 0.0088;
                let t = ((b * n + 0.5 * col.rem_euclid(2.0)).rem_euclid(1.0) - 0.5).abs() * round / n;
                0.0026 * ease(0.0040, 0.0030, across) * ease(0.0074, 0.0062, t) * ease(0.96, 0.90, side)
            }
            Tread::Slick => 0.0,
            Tread::File => {
                let n = (round / 0.0042).round();
                -0.0005 * ((b * n + side * 5.0).fract() - 0.5).abs() * 2.0 * ease(0.30, 0.36, side) * ease(0.92, 0.86, side)
            }
        }
    }

    /// Standing on the road with its middle at the origin.
    pub fn mesh(self) -> Mesh {
        let c = Self::outline();
        let (na, nb) = match self.tread {
            Tread::Knobs => (110, 960),
            Tread::Blocks => (90, 1000),
            Tread::File => (40, 500),
            Tread::Slick => (72, 240),
            _ => (96, 800),
        };
        outward(Mesh::grid(na, nb, |a, b| {
            let [s, k] = c.at(c.len() * a);
            let mut r = self.bead + (self.r - self.bead) * k;
            let mut x = 0.5 * self.wide * s;
            if k > 0.5 {
                let d = self.cut(s, b);
                // blocks on the shoulder stand out sideways as well
                let lean = (1.0 - s * s * 0.72).max(0.0).sqrt();
                r += d * lean;
                x += d * s.signum() * (1.0 - lean * lean).max(0.0).sqrt();
            } else {
                x += x.signum() * 0.0008 * [0.12f32, 0.34].iter().map(|g| 1.0 - ease(0.010, 0.030, (k - g).abs())).fold(0.0, f32::max);
            }
            let (sn, cs) = (b * TAU).sin_cos();
            let mut p = Vec3::new(x, r * cs, r * sn);
            let foot = -self.hub();
            p.x += p.x.signum() * 0.5 * self.sag.max(0.0) * ease(foot + 0.3 * (self.r - self.bead), foot, p.y);
            p.y = p.y.max(foot);
            p
        }))
    }
}

fn lathe(p: &[[f32; 2]], n: usize) -> Mesh {
    outward(Mesh::lathe(&p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>(), n))
}

/// A rolled or drawn rim for a tyre with this bead, `half` its width.
pub(crate) fn rim(bead: f32, half: f32, deep: f32) -> Mesh {
    let (b, h, t) = (bead, half, 0.0022f32.min(half * 0.2));
    lathe(&[
        [h, b + 0.55 * deep], [h + 0.6 * t, b + 0.50 * deep], [h + t, b + 0.30 * deep], [h + 0.4 * t, b - 0.05 * deep], [h * 0.90, b - 0.28 * deep], [h * 0.62, b - 0.42 * deep], [h * 0.40, b - 0.86 * deep], [h * 0.20, b - 0.99 * deep], [0.0, b - deep],
        [-h * 0.20, b - 0.99 * deep], [-h * 0.40, b - 0.86 * deep], [-h * 0.62, b - 0.42 * deep], [-h * 0.90, b - 0.28 * deep], [-h - 0.4 * t, b - 0.05 * deep], [-h - t, b + 0.30 * deep], [-h - 0.6 * t, b + 0.50 * deep], [-h, b + 0.55 * deep],
        [-h + t, b + 0.40 * deep], [-h * 0.92, b], [-h * 0.60, b - 0.20 * deep], [0.0, b - 0.74 * deep], [h * 0.60, b - 0.20 * deep], [h * 0.92, b], [h - t, b + 0.40 * deep], [h, b + 0.55 * deep],
    ], 200)
}

/// Spokes from two flanges at `out` of the middle and `r` from the axle, crossing on their way;
/// and their nipples.
pub(crate) fn spokes(n: usize, r: f32, out: [f32; 2], rim_r: f32, wire: f32, cross: f32) -> (Mesh, Mesh) {
    let (mut wires, mut ends) = (Mesh::default(), Mesh::default());
    for i in 0..n {
        let side = if i % 2 == 0 { out[0] } else { -out[1] };
        let lead = if i / 2 % 2 == 0 { 1.0 } else { -1.0 };
        let a = (i as f32 + 0.5) / n as f32 * TAU;
        let f = a + lead * cross;
        let p = |r: f32, a: f32, x: f32| Vec3::new(x, r * a.cos(), r * a.sin());
        let from = p(r, f, side + lead * wire * 1.2);
        let to = p(rim_r, a, side.signum() * 0.10 * side.abs().min(0.03));
        let d = (to - from).normalize();
        wires.add(&Mesh::tube(&[from - Vec3::X * (lead * wire * 4.0), from, from + d * 0.004, to], wire, 7));
        ends.add(&turned(to - d * 0.013, d, &[[0.0, wire], [0.0, wire * 1.7], [0.012, wire * 1.7], [0.013, wire * 2.4], [0.016, wire * 2.4]], 8));
    }
    (wires, ends)
}

/// Keep the parts of `m` between two radii that are not in one of `n` round holes.
fn holed(m: &Mesh, n: usize, at_r: f32, hole: f32, phase: f32) -> Mesh {
    m.drop(|p| {
        let step = TAU / n as f32;
        let a = ((p.z.atan2(p.y) / step + phase).rem_euclid(1.0) - 0.5) * step;
        let r = p.y.hypot(p.z);
        (Vec2::new(r * a.sin(), r * a.cos() - at_r).length() - hole).clamp(-0.02, 0.02)
    })
}

/// A brake disc round x: outer and inner radius, thickness, drilled when asked.
pub(crate) fn disc(out: f32, inn: f32, thick: f32, drilled: bool) -> Mesh {
    let mut m = Mesh::grid(((out - inn) / 0.0022) as usize, 420, |a, b| {
        let (s, c) = (b * TAU).sin_cos();
        let r = inn + (out - inn) * a;
        Vec3::new(0.5 * thick, r * c, r * s)
    }).weld(1e-6);
    if drilled {
        let rows = ((out - inn) / 0.011) as usize;
        for k in 0..rows {
            m = holed(&m, 30, inn + (out - inn) * (k as f32 + 0.5) / rows as f32, 0.0032, k as f32 * 0.31);
        }
    }
    outward(m.thick(thick))
}

/// A star that carries a disc or a sprocket: hub radius, outer radius, arms.
pub(crate) fn spider(inn: f32, out: f32, thick: f32, arms: usize, half: f32) -> Mesh {
    let m = Mesh::grid(40, 360, |a, b| {
        let (s, c) = (b * TAU).sin_cos();
        let r = 0.45 * inn + (out - 0.45 * inn) * a;
        Vec3::new(0.5 * thick, r * c, r * s)
    }).weld(1e-6);
    let step = TAU / arms as f32;
    outward(m.keep(|p| {
        let r = p.y.hypot(p.z);
        let a = ((p.z.atan2(p.y) / step).rem_euclid(1.0) - 0.5) * step;
        (r - inn).min((r * a.sin()).abs() - half * (1.3 - 0.4 * ease(inn, out, r))).clamp(-0.02, 0.02)
    }).thick(thick))
}

/// Pitch radius of a sprocket.
pub(crate) fn pitch_r(teeth: usize, pitch: f32) -> f32 {
    0.5 * pitch / (PI / teeth as f32).sin()
}

/// A toothed ring or, with `inn` 0, a full sprocket, round x.
pub(crate) fn sprocket(teeth: usize, pitch: f32, inn: f32, thick: f32, holes: usize) -> Mesh {
    let r = pitch_r(teeth, pitch);
    let mut m = Mesh::grid(16, teeth * 14, |a, b| {
        let t = (b * teeth as f32).fract() - 0.5;
        // round seats between short teeth
        let edge = r + pitch * (0.27 - 0.60 * ease(0.16, 0.42, t.abs()));
        let k = inn.max(0.004) + (edge - inn.max(0.004)) * a;
        let (s, c) = (b * TAU).sin_cos();
        Vec3::new(0.5 * thick, k * c, k * s)
    }).weld(1e-6);
    if holes > 0 {
        let (lo, hi) = (inn.max(0.35 * r), r - 0.55 * pitch);
        m = holed(&m, holes, 0.5 * (lo + hi), (0.36 * (hi - lo)).min(0.32 * TAU * 0.5 * (lo + hi) / holes as f32), 0.0);
    }
    outward(m.thick(thick))
}

/// A roller chain running clockwise, seen from the left, round wheels given as (u, h, radius),
/// `y` from the middle. A radius below 0 has the chain pass on its other side.
pub(crate) fn chain(wheels: &[[f32; 3]], y: f32, pitch: f32, wide: f32) -> Mesh {
    let n = wheels.len();
    let c = |i: usize| Vec2::new(wheels[i % n][0], wheels[i % n][1]);
    // the straight runs between neighbours
    let run = |i: usize| {
        let (a, b) = (c(i), c(i + 1));
        let (ra, rb) = (wheels[i % n][2], wheels[(i + 1) % n][2]);
        let d = b - a;
        let l = d.length();
        let along = d / l;
        let lean = ((ra - rb) / l).clamp(-1.0, 1.0);
        let out = along.perp() * (1.0 - lean * lean).sqrt() + along * lean;
        (a + out * ra, b + out * rb)
    };
    let mut line: Vec<Vec3> = vec![];
    for i in 0..n {
        let (from, to) = run(i);
        let steps = (from.distance(to) / 0.01).max(1.0) as usize;
        line.extend((0..=steps).map(|k| { let p = from.lerp(to, k as f32 / steps as f32); at(p.x, y, p.y) }));
        // and round the next wheel
        let (m, r) = (c(i + 1), wheels[(i + 1) % n][2]);
        let (a, b) = (to - m, run(i + 1).0 - m);
        let mut turn = a.angle_to(b);
        if turn * r > 0.0 {
            turn -= TAU * r.signum();
        }
        let k = (turn.abs() * r.abs() / 0.004).max(1.0) as usize;
        line.extend((1..k).map(|j| { let p = m + Vec2::from_angle(turn * j as f32 / k as f32).rotate(a); at(p.x, y, p.y) }));
    }
    let mut goes = vec![0.0f32];
    for i in 0..line.len() {
        goes.push(goes[i] + line[i].distance(line[(i + 1) % line.len()]));
    }
    let all = goes[line.len()];
    let links = 2 * (all / pitch / 2.0).round() as usize;
    let pin = |k: usize| {
        let t = all * (k % links) as f32 / links as f32;
        let i = goes.partition_point(|g| *g <= t).clamp(1, line.len()) - 1;
        line[i].lerp(line[(i + 1) % line.len()], (t - goes[i]) / (goes[i + 1] - goes[i]).max(1e-9))
    };
    let mut m = Mesh::default();
    for k in 0..links {
        let (a, b) = (pin(k), pin(k + 1));
        let d = (b - a).normalize();
        let up = d.cross(Vec3::X);
        let outer = k % 2 == 0;
        let (x, t) = if outer { (0.5 * wide + 0.0022, 0.0016) } else { (0.5 * wide + 0.0002, 0.0016) };
        for s in [1.0f32, -1.0] {
            // a waisted plate
            let ring: Vec<Vec3> = (0..20).map(|i| {
                let (sn, cs) = (i as f32 / 20.0 * TAU).sin_cos();
                let along = cs.signum() * cs.abs().powf(0.6) * (0.5 + 0.36) * pitch;
                let high = sn * 0.40 * pitch * (1.0 - 0.26 * (1.0 - (along / (0.5 * pitch)).abs()).max(0.0));
                0.5 * (a + b) + d * along + up * high + Vec3::X * (s * x)
            }).collect();
            let plate = Mesh::plate(&ring);
            let plate = if s > 0.0 { plate } else { plate.flipped() };
            m.add(&outward(plate.thick(-t * s.signum().abs())));
        }
        let half = 0.5 * wide + if outer { 0.0048 } else { 0.0 };
        m.add(&turned(a - Vec3::X * half, Vec3::X, &[[0.0, 0.0], [0.0, 0.17 * pitch], [2.0 * half, 0.17 * pitch], [2.0 * half, 0.0]], 8));
        m.add(&turned(a - Vec3::X * (0.5 * wide), Vec3::X, &[[0.0, 0.31 * pitch], [wide, 0.31 * pitch]], 10));
    }
    m
}

/// Rounded square: half sizes and how square (2 is an ellipse).
pub(crate) type Round = [f32; 3];

fn round(o: Round, t: f32) -> Vec2 {
    let (s, c) = t.sin_cos();
    Vec2::new(o[0] * c.signum() * c.abs().powf(2.0 / o[2]), o[1] * s.signum() * s.abs().powf(2.0 / o[2]))
}

/// A column along `dir` whose section goes from `inn` (0) to `out` (1) and back as `rows` say:
/// (along, how far out). The first half size of a section lies along `across`.
pub(crate) fn column(from: Vec3, dir: Vec3, across: Vec3, rows: &[[f32; 2]], inn: Round, out: Round) -> Mesh {
    let d = dir.normalize();
    let x = (across - d * across.dot(d)).normalize();
    let z = d.cross(x);
    let n = rows.len();
    outward(Mesh::grid(n + 1, 72, |a, b| {
        let i = (a * (n + 1) as f32).round() as usize;
        let [l, k] = rows[i.clamp(1, n) - 1];
        let e = round(inn, b * TAU).lerp(round(out, b * TAU), k) * if i == 0 || i == n + 1 { 0.0 } else { 1.0 };
        from + d * l + x * e.x + z * e.y
    }).weld(1e-6))
}

/// Rows for `n` thin fins between two places along a cylinder.
pub(crate) fn fins(from: f32, to: f32, n: usize, thick: f32) -> Vec<[f32; 2]> {
    let mut v = vec![[from, 0.0]];
    for i in 0..n {
        let m = from + (to - from) * (i as f32 + 0.5) / n as f32;
        let t = 0.5 * thick;
        v.extend([[m - t * 1.7, 0.0], [m - t * 1.1, 0.75], [m - t * 0.6, 0.985], [m, 1.0], [m + t * 0.6, 0.985], [m + t * 1.1, 0.75], [m + t * 1.7, 0.0]]);
    }
    v.push([to, 0.0]);
    v
}

/// A casting seen from the side: an outline of (u, h), rounded, from `y0` to `y1`, its rims
/// rounded by `r` and its faces bulging by `dome`.
pub(crate) fn casting(outline: &[[f32; 2]], y0: f32, y1: f32, r: f32, dome: f32) -> Mesh {
    let line = |p: &[[f32; 2]]| p.iter().map(|p| at(p[0], 0.0, p[1])).collect::<Vec<_>>();
    let mut ring = line(outline);
    // corners are cut a little before the outline is made even
    ring = (0..ring.len()).flat_map(|i| { let (a, b) = (ring[i], ring[(i + 1) % ring.len()]); [a.lerp(b, 0.12), a.lerp(b, 0.5), a.lerp(b, 0.88)] }).collect();
    let n = 96;
    let ring = resample(&ring, n);
    let mid = ring.iter().sum::<Vec3>() / n as f32;
    let small = ring.iter().map(|p| p.distance(mid)).fold(f32::MAX, f32::min);
    // (size, in from the face)
    let mut rows = vec![];
    for i in 0..=8 {
        let k = i as f32 / 8.0;
        rows.push([k * (1.0 - r / small), -dome * (1.0 - k * k)]);
    }
    for i in 1..=5 {
        let (s, c) = (i as f32 / 5.0 * PI * 0.5).sin_cos();
        rows.push([1.0 - r / small * (1.0 - s), r * (1.0 - c)]);
    }
    let m = rows.len();
    outward(Mesh::grid(2 * m - 1, n, |a, b| {
        let i = (a * (2 * m - 1) as f32).round() as usize;
        let ([k, inward], face, s) = if i < m { (rows[i], y1, -1.0) } else { (rows[2 * m - 1 - i], y0, 1.0) };
        let p = mid.lerp(ring[(b * n as f32).round() as usize % n], k);
        Vec3::new(face + s * inward * (y1 - y0).signum(), p.y, p.z)
    }).weld(1e-6))
}

/// A closed smooth body along the bike. Each row: u, y, h, half width, height above and below, and
/// how square it is.
pub(crate) fn pod(rows: &[[f32; 7]], nu: usize, nv: usize) -> Mesh {
    slices(&Curve::new(rows), nu, nv)
}

/// The same with its rows spaced only by where they are, not by how square they are: it does not
/// swing out between two rows of different squareness.
pub(crate) fn loft(rows: &[[f32; 7]], nu: usize, nv: usize) -> Mesh {
    let mut knots = vec![0.0f32];
    for w in rows.windows(2) {
        let d = (0..6).map(|k| (w[1][k] - w[0][k]).powi(2)).sum::<f32>().sqrt();
        knots.push(knots[knots.len() - 1] + d.max(1e-4));
    }
    slices(&Curve::at_knots(knots, rows.to_vec()), nu, nv)
}

fn slices(c: &Curve<7>, nu: usize, nv: usize) -> Mesh {
    // one row more at each end draws it shut
    outward(Mesh::grid(nu + 2, nv, |a, b| {
        let i = (a * (nu + 2) as f32).round() as usize;
        let a = i.clamp(1, nu + 1) as f32 - 1.0;
        let a = a / nu as f32;
        // finer towards the ends
        let t = 0.5 - 0.5 * (a * PI).cos();
        let [u, y, h, w, up, down, n] = c.at(c.len() * (0.35 * a + 0.65 * t));
        let k = if i == 0 || i == nu + 2 { 0.0 } else { 1.0 };
        let q = round([w.max(0.0), 1.0, n.max(1.6)], b * TAU) * k;
        at(u, y + q.x, h + q.y * if q.y > 0.0 { up.max(0.0) } else { down.max(0.0) })
    }))
}

/// How a mudguard goes round its wheel. Angles are in degrees: 0 ahead of the axle, 90 above it.
pub(crate) struct Guard<'a> {
    pub hub: Vec3,
    pub from: f32,
    pub to: f32,
    /// (angle, radius of the crown, half width, radius the sides reach in to).
    pub rows: &'a [[f32; 4]],
    /// Height of the crown over its shoulders.
    pub crown: f32,
}

impl Guard<'_> {
    /// The second colour on its sides: everything `band` below the crown.
    pub fn sides(&self, band: f32) -> Mesh {
        self.strip(band, 9.0, 0.0014)
    }

    /// The part of its skin between two distances below the crown, laid `out` over it.
    pub fn strip(&self, from: f32, to: f32, out: f32) -> Mesh {
        let c = Curve::at_knots(self.rows.iter().map(|r| r[0]).collect(), self.rows.to_vec());
        let hub = self.hub;
        let m = self.mesh().map(|p| p + Vec3::X * (out * (p.x - hub.x).signum()));
        m.keep(|p| {
            let d = p - hub;
            let mut t = d.y.atan2(d.z).to_degrees();
            if t < -90.0 {
                t += 360.0;
            }
            let below = c.at(t.clamp(self.from, self.to))[1] - d.y.hypot(d.z);
            (from - below).max(below - to).max(0.02 - d.x.abs()).clamp(-0.02, 0.02)
        })
    }

    pub fn mesh(&self) -> Mesh {
        let c = Curve::at_knots(self.rows.iter().map(|r| r[0]).collect(), self.rows.to_vec());
        const SIDE: usize = 18;
        const OVER: usize = 26;
        Mesh::grid(120, 2 * SIDE + OVER, |a, b| {
            let t = self.from + (self.to - self.from) * a;
            let [_, r, w, inn] = c.at(t);
            let j = (b * (2 * SIDE + OVER) as f32).round() as usize;
            let (x, r) = if (SIDE..=SIDE + OVER).contains(&j) {
                let f = ((j - SIDE) as f32 / OVER as f32 - 0.5) * PI;
                (w * f.sin(), r - self.crown * (1.0 - f.cos()))
            } else {
                let (k, s) = if j < SIDE { (1.0 - j as f32 / SIDE as f32, -1.0) } else { ((j - SIDE - OVER) as f32 / SIDE as f32, 1.0) };
                let top = r - self.crown;
                // never without sides: a rim squeezed to nothing tears itself apart
                (s * w * (1.0 + 0.03 * (k * PI).sin()), top + (inn.min(top - 0.012) - top) * k)
            };
            let (s, k) = t.to_radians().sin_cos();
            self.hub + Vec3::new(x, r * s, r * k)
        })
    }
}

/// A run of cable.
pub(crate) fn cable(keys: &[Vec3], r: f32) -> Mesh {
    Mesh::tube(&path(keys, 0.008), r, 8)
}

/// Bent pipe.
pub(crate) fn pipe(keys: &[Vec3], r: f32) -> Mesh {
    Mesh::tube(&path(keys, 0.006), r, 28)
}

/// Pipe with an open end one can look into.
pub(crate) fn hollow(keys: &[Vec3], r: f32) -> Mesh {
    let l = path(keys, 0.006);
    let ring = |r: f32| -> Vec<Vec2> { ellipse(r, r, 30) };
    let up = |_: usize| Vec3::X * 0.02 + Vec3::Y;
    let open = |r: f32| Mesh::sweep(&l, &ring(r), true, false, up, |_| 1.0);
    let (a, b) = (open(r), open(r - 0.0014));
    let caps = 2 * (30 - 2);
    let bare = |mut m: Mesh| { let n = m.tris.len() - caps; m.tris.truncate(n); m };
    let (a, b) = (bare(a), bare(b).flipped());
    let mut m = a.with(&b);
    let (rows, all) = (l.len() as u32, (l.len() * 30) as u32);
    for row in [0, rows - 1] {
        for j in 0..30u32 {
            let (p, q) = (row * 30 + j, row * 30 + (j + 1) % 30);
            if row == 0 { m.tris.extend([[p, q, p + all], [q, q + all, p + all]]) } else { m.tris.extend([[q, p, q + all], [p, p + all, q + all]]) }
        }
    }
    m
}

/// A hex bolt head looking along `n`.
pub(crate) fn hex(p: Vec3, n: Vec3, r: f32) -> Mesh {
    turned(p, n, &[[0.0, 0.0], [0.0, 1.35 * r], [0.12 * r, 1.35 * r], [0.12 * r, 1.05 * r], [0.95 * r, 1.05 * r], [1.1 * r, 0.8 * r], [1.1 * r, 0.0]], 6)
}

pub(crate) fn hexes(places: &[Vec3], n: Vec3, r: f32) -> Mesh {
    places.iter().fold(Mesh::default(), |m, p| m.with(&hex(*p, n, r)))
}

/// Thin-walled frame tubes, each its own part, brazed to every other they run into.
pub(crate) struct Tubes {
    list: Vec<(String, Vec<Vec3>, f32)>,
    finish: Finish,
    of: Matter,
}

impl Tubes {
    pub fn new(finish: Finish, of: Matter) -> Self {
        Self { list: vec![], finish, of }
    }

    /// Take in tubes of another colour, to be brazed with these.
    pub fn join(&mut self, other: Self) {
        self.list.extend(other.list);
    }

    /// A tube through `keys`, `r` thick, with a wall of `mm`. The mass follows from that.
    pub fn put(&mut self, b: &mut Bench, name: &str, keys: &[Vec3], r: f32, mm: f32) {
        self.shaped(b, name, keys, [r, r], mm);
    }

    /// The same, `r[0]` by `r[1]`: oval.
    pub fn shaped(&mut self, b: &mut Bench, name: &str, keys: &[Vec3], r: [f32; 2], mm: f32) {
        let l = if keys.len() == 2 { (0..=12).map(|i| keys[0].lerp(keys[1], i as f32 / 12.0)).collect() } else { path(keys, 0.012) };
        let long: f32 = l.windows(2).map(|w| w[0].distance(w[1])).sum();
        let kg = PI * (r[0] + r[1]) * mm * 1e-3 * long * self.of.density;
        let run = (l[l.len() - 1] - l[0]).normalize_or_zero();
        let up = if run.y.abs() > 0.9 { Vec3::Z } else { Vec3::Y };
        let draw = outward(Mesh::sweep(&l, &ellipse(r[0], r[1], 28), true, false, |_| up, |_| 1.0));
        // six flat sides do the bending
        let cage = outward(Mesh::sweep(&l, &ellipse(r[0], r[1], 6), true, false, |_| up, |_| 1.0));
        b.caged(name, draw, cage, self.finish, mm, kg, &self.of);
        self.list.push((name.into(), l, r[0].max(r[1])));
    }

    /// Braze every joint; `kn` for each spot.
    pub fn braze(&self, b: &mut Bench, kn: f32) {
        let near = |p: Vec3, l: &[Vec3]| l.iter().map(|q| q.distance(p)).fold(f32::MAX, f32::min);
        let twin = |l: &[Vec3]| l.iter().map(|p| Vec3::new(-p.x, p.y, p.z)).collect::<Vec<_>>();
        for (i, (a, la, ra)) in self.list.iter().enumerate() {
            for (j, (c, lc, rc)) in self.list.iter().enumerate() {
                if i == j {
                    continue;
                }
                let reach = ra + rc + 0.016;
                let ends = [la[0], la[la.len() - 1]];
                let mut meets = ends.iter().any(|p| near(*p, lc) < reach);
                if !a.contains('~') && c.contains('~') {
                    meets |= ends.iter().any(|p| near(*p, &twin(lc)) < reach);
                }
                // once is enough where both ends say so
                let back = [lc[0], lc[lc.len() - 1]].iter().any(|p| near(*p, la) < reach);
                if meets && !(back && j < i) {
                    b.weld(a, c, reach + 0.012, 0.02, kn);
                }
            }
        }
    }
}

/// How a laced wheel is built.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Laced {
    pub tyre: Tyre,
    /// Half the width of the rim, and how deep it is.
    pub rim: [f32; 2],
    pub spokes: usize,
    pub wire: f32,
    /// Radius of the flanges the spokes hang in, and how far out they stand left and right.
    pub flange: f32,
    pub out: [f32; 2],
    pub cross: f32,
    pub rim_in: Finish,
    pub wire_in: Finish,
    /// Of tyre with tube, rim, spokes.
    pub kg: [f32; 3],
    /// How hard the hoop is to fold, Pa in a wall of 3 mm.
    pub strong: f32,
}

/// Tyre, rim and spokes of the `end` wheel at `hub`. The hub itself is a lump called
/// `{end} wheel hub`, made by whoever calls; the spokes tie the two together.
pub(crate) fn laced(b: &mut Bench, end: &str, hub: Vec3, w: &Laced) {
    let tyre = w.tyre.mesh().moved(hub);
    b.sheet(&format!("{end} tyre"), tyre, Finish::Rubber, 3.0, w.kg[0], &hoop(w.strong));
    let on = format!("{end} tyre");
    let deep = w.rim[1];
    let r = w.tyre.bead - deep;
    b.rides(&format!("{end} wheel rim"), rim(w.tyre.bead, w.rim[0], deep).moved(hub), w.rim_in, w.kg[1], &on);
    let (wires, ends) = spokes(w.spokes, w.flange, w.out, r + 0.0005, w.wire, w.cross);
    b.rides(&format!("{end} wheel spokes"), wires.moved(hub), w.wire_in, w.kg[2], &on);
    b.rides(&format!("{end} wheel nipples"), ends.moved(hub), Finish::Steel, 0.05, &on);
    b.rides(&format!("{end} wheel valve"), rod(hub + Vec3::Y * r, hub + Vec3::Y * (r - 0.032), 0.0030).with(&rod(hub + Vec3::Y * (r - 0.022), hub + Vec3::Y * (r - 0.036), 0.0042)), Finish::Black, 0.02, &on);
}

/// Tie a laced wheel to its hub with its spokes: `kn` for each of eight bundles.
pub(crate) fn lace(b: &mut Bench, end: &str, hub: Vec3, w: &Laced, kn: f32) {
    for i in 0..8 {
        let (s, c) = ((i as f32 + 0.5) / 8.0 * TAU).sin_cos();
        let r = w.tyre.r - 0.12;
        b.bolt_once(&format!("{end} tyre"), &format!("{end} wheel hub"), hub + Vec3::new(0.0, r * c, r * s), kn);
    }
}

/// A round headlamp looking along `d`: shell, bright ring, bowl with bulb, and glass. It hangs on
/// `on`.
pub(crate) fn headlamp(b: &mut Bench, c: Vec3, d: Vec3, r: f32, shell: Finish, on: &str) {
    b.rides("headlamp shell", turned(c, -d, &[[-0.004, r * 0.97], [0.004, r * 1.02], [0.25 * r, r * 1.0], [0.60 * r, r * 0.88], [0.95 * r, r * 0.62], [1.16 * r, r * 0.28], [1.20 * r, 0.0]], 72), shell, 0.7, on);
    b.rides("headlamp ring", turned(c, d, &[[-0.006, r * 0.99], [-0.004, r * 1.07], [0.006, r * 1.08], [0.014, r * 1.03], [0.015, r * 0.95], [0.008, r * 0.93]], 80), Finish::Chrome, 0.2, on);
    b.rides("headlamp bowl", turned(c, -d, &[[-0.006, r * 0.94], [0.10 * r, r * 0.90], [0.36 * r, r * 0.66], [0.50 * r, r * 0.36], [0.55 * r, r * 0.10]], 64).with(&turned(c - d * (0.5 * r), d, &[[0.0, 0.009], [0.018, 0.010], [0.030, 0.007], [0.034, 0.0]], 16)), Finish::Chrome, 0.2, on);
    let glass = outward(Mesh::grid(20, 90, |a, t| {
        let (s, k) = (t * TAU).sin_cos();
        let y = a * r * 0.95 * s;
        // upright flutes in the glass
        Vec3::new(0.008 + 0.10 * r * (1.0 - a * a) + 0.0007 * (y * 520.0).sin() * ease(0.95, 0.8, a), a * r * 0.95 * k, y)
    }).weld(1e-6).thick(0.003));
    b.rides("headlamp glass", glass.turned(Quat::from_rotation_arc(Vec3::X, d.normalize())).moved(c), Finish::LampGlass, 0.3, on);
}

/// A handlebar grip of rubber from `a` out to `b`, ribbed.
pub(crate) fn grip(a: Vec3, b: Vec3, r: f32) -> Mesh {
    let l = a.distance(b);
    let mut p = vec![[-0.004, 0.0], [-0.004, r * 1.5], [0.0, r * 1.55], [0.004, r * 1.5], [0.005, r]];
    let n = (l / 0.006) as usize;
    for i in 0..n {
        let x = 0.007 + (l - 0.012) * i as f32 / n as f32;
        p.extend([[x, r], [x + 0.0014, r * 1.05], [x + 0.0030, r * 1.05], [x + 0.0042, r]]);
    }
    p.extend([[l, r], [l + 0.004, r * 0.9], [l + 0.005, 0.0]]);
    turned(a, b - a, &p, 32)
}

/// A brake or clutch lever: from its perch `a` along the grip to `b`, with a ball at the end.
pub(crate) fn lever(a: Vec3, b: Vec3, ahead: Vec3, ball: f32) -> Mesh {
    let l = path(&[a, a.lerp(b, 0.22) + ahead * 0.012, a.lerp(b, 0.6) + ahead * 0.004, b], 0.006);
    Mesh::sweep(&l, &ellipse(0.0065, 0.0035, 14), true, false, |_| ahead, |t| 1.15 - 0.35 * t).with(&blob(Vec3::splat(ball)).moved(b))
}

/// Coil spring over a damper from `a` to `c`; the spring's radius, its wire, turns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shock(b: &mut Bench, name: &str, a: Vec3, c: Vec3, r: f32, wire: f32, turns: f32, spring: Finish, kg: f32) {
    let d = (c - a).normalize();
    let l = a.distance(c);
    b.lump(&format!("{name} damper"), turned(a, d, &[[0.0, 0.0], [0.0, 0.012], [0.03, 0.013], [0.032, r * 0.98], [0.038, r * 0.98], [0.04, r * 0.40], [0.42 * l, r * 0.40], [0.42 * l, r * 0.62], [l - 0.045, r * 0.62], [l - 0.043, r * 0.98], [l - 0.034, r * 0.98], [l - 0.03, 0.014], [l, 0.013], [l, 0.0]], 28).with(&rod(a - Vec3::X * 0.016, a + Vec3::X * 0.016, 0.012)).with(&rod(c - Vec3::X * 0.016, c + Vec3::X * 0.016, 0.012)), Finish::Steel, 0.65 * kg, name);
    b.inner(&format!("{name} spring"), coil(a + d * 0.040, c - d * 0.046, r * 0.84, wire, turns), spring, 0.35 * kg, name);
}

/// What the rider holds and stands on, for the seated figure and for steering.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    /// Lowest point of the rider, on top of the seat.
    pub seat: Vec3,
    /// Middle of the left grip; the right one is its mirror image.
    pub grip: Vec3,
    /// Where the ball of the left foot rests; the right one is its mirror image. For pedals this
    /// is where the foot is at the front of its stroke.
    pub peg: Vec3,
    /// A place on the steering axis and the way up along it.
    pub head: Vec3,
    pub up: Vec3,
    /// Pedals go round: their axle and the length of the cranks.
    pub cranks: Option<(Vec3, f32)>,
    /// Suspension stroke at the front and the rear wheel, metres; none where the frame is rigid.
    pub springs: [f32; 2],
}

impl Head {
    pub(crate) const fn new(rake: f32, trail: f32, offset: f32) -> Self {
        Self { rake, trail, offset }
    }
}

/// A moulded cover between rows of points: flat between them, with edges just eased. Places on it
/// are given in rows and columns.
pub(crate) struct Cover {
    rows: Vec<Vec<Vec3>>,
    /// How much of the way to the next row, and to the next column, an edge takes to turn.
    soft: [f32; 2],
    /// Somewhere inside.
    heart: Vec3,
}

impl Cover {
    pub(crate) fn new(rows: Vec<Vec<Vec3>>, soft: [f32; 2], heart: Vec3) -> Self {
        Self { rows, soft, heart }
    }

    /// From rows of the left half that end in the middle: the right half is its mirror image.
    pub(crate) fn both(rows: &[&[[f32; 3]]], soft: [f32; 2], heart: Vec3) -> Self {
        let rows = rows.iter().map(|r| {
            let left: Vec<Vec3> = r.iter().map(|p| at(p[0], p[1], p[2])).collect();
            left.iter().copied().chain(left.iter().rev().skip(1).map(|p| p.with_x(-p.x))).collect()
        }).collect();
        Self::new(rows, soft, heart)
    }

    fn flat(&self, a: f32, t: f32) -> Vec3 {
        let (n, m) = (self.rows.len(), self.rows[0].len());
        let (i, j) = ((a.max(0.0) as usize).min(n - 2), (t.max(0.0) as usize).min(m - 2));
        let (a, t) = (a - i as f32, t - j as f32);
        let r = |i: usize| self.rows[i][j].lerp(self.rows[i][j + 1], t);
        r(i).lerp(r(i + 1), a)
    }

    pub(crate) fn p(&self, a: f32, t: f32) -> Vec3 {
        const W: [f32; 5] = [0.1, 0.24, 0.32, 0.24, 0.1];
        let mut p = Vec3::ZERO;
        for (i, x) in W.iter().enumerate() {
            for (j, y) in W.iter().enumerate() {
                p += self.flat(a + self.soft[0] * (i as f32 - 2.0) * 0.5, t + self.soft[1] * (j as f32 - 2.0) * 0.5) * (x * y);
            }
        }
        p
    }

    /// Outwards at a place.
    pub(crate) fn out(&self, a: f32, t: f32) -> Vec3 {
        let n = (self.p(a + 0.01, t) - self.p(a - 0.01, t)).cross(self.p(a, t + 0.01) - self.p(a, t - 0.01)).normalize_or_zero();
        if n.dot(self.p(a, t) - self.heart) < 0.0 { -n } else { n }
    }

    /// A piece `thick` deep with its back `lift` above the cover. `from` and `to` give the two
    /// ends of the piece in rows and columns for a place 0..1 along the other edge.
    pub(crate) fn piece(&self, n: [usize; 2], lift: f32, thick: f32, place: impl Fn(f32, f32) -> [f32; 2]) -> Mesh {
        let face = |d: f32| Mesh::grid(n[0], n[1], |x, y| { let [a, t] = place(x, y); self.p(a, t) + self.out(a, t) * d });
        let (top, low) = (face(lift + thick), face(lift));
        let k = top.points.len() as u32;
        let mut m = top;
        let edges = m.edges();
        m.add(&low.flipped());
        for [i, j] in edges {
            m.tris.push([j, i, i + k]);
            m.tris.push([j, i + k, j + k]);
        }
        outward(m)
    }

    /// The piece between two rows and two columns.
    pub(crate) fn part(&self, a: [f32; 2], t: [f32; 2], n: [usize; 2], lift: f32, thick: f32) -> Mesh {
        self.piece(n, lift, thick, |x, y| [a[0] + (a[1] - a[0]) * x, t[0] + (t[1] - t[0]) * y])
    }

    /// All of it.
    pub(crate) fn all(&self, n: [usize; 2], lift: f32, thick: f32) -> Mesh {
        self.part([0.0, (self.rows.len() - 1) as f32], [0.0, (self.rows[0].len() - 1) as f32], n, lift, thick)
    }
}

/// The outline of a bar with flat sides and round corners, half as high and half as deep as given.
pub(crate) fn slab(high: f32, deep: f32, n: usize) -> Vec<bevy_math::Vec2> {
    (0..n).map(|i| {
        let (s, c) = (i as f32 / n as f32 * TAU).sin_cos();
        let e = |v: f32| v.abs().powf(0.36).copysign(v);
        bevy_math::Vec2::new(high * e(c), deep * e(s))
    }).collect()
}

/// Straight runs between the points, with each corner rounded over `r` metres to both sides.
pub(crate) fn bent(p: &[Vec3], r: f32) -> Vec<Vec3> {
    let mut out = vec![p[0]];
    for w in p.windows(3) {
        let (a, b, c) = (w[0], w[1], w[2]);
        let (i, o) = (b + (a - b).normalize() * r.min(0.45 * a.distance(b)), b + (c - b).normalize() * r.min(0.45 * c.distance(b)));
        out.extend((0..=8).map(|k| { let t = k as f32 / 8.0; i.lerp(b, t).lerp(b.lerp(o, t), t) }));
    }
    out.push(p[p.len() - 1]);
    // the long runs in between are cut up as well
    out.windows(2).flat_map(|w| { let n = (w[0].distance(w[1]) / 0.012).ceil().max(1.0) as usize; (0..n).map(move |k| w[0].lerp(w[1], k as f32 / n as f32)) }).chain([p[p.len() - 1]]).collect()
}

/// A closed body drawn in level slices, each a rounded oblong. Its rows run upwards: height, where
/// the slice begins in front and ends behind, half its width, how square it is (2 is an ellipse),
/// and which share of its width it loses towards the front.
pub(crate) struct Hull<'a>(pub &'a [[f32; 6]]);

impl Hull<'_> {
    fn slice(&self, h: f32) -> [f32; 5] {
        std::array::from_fn(|i| {
            let col: Vec<[f32; 2]> = self.0.iter().map(|r| [r[0], r[i + 1]]).collect();
            crate::works::glide(&col, h)
        })
    }

    fn reach(s: [f32; 5], u: f32) -> f32 {
        let [a, z, w, n, nip] = s;
        let k = ((2.0 * u - a - z) / (z - a)).clamp(-1.0, 1.0);
        w * (1.0 - nip * ease(0.35, -1.0, k)) * (1.0 - k.abs().powf(n)).max(0.0).powf(1.0 / n)
    }

    /// Half its width at a place seen from the side.
    pub fn flank(&self, u: f32, h: f32) -> f32 {
        Self::reach(self.slice(h), u)
    }

    pub fn mesh(&self, nh: usize, nt: usize) -> Mesh {
        let (lo, hi) = (self.0[0][0], self.0[self.0.len() - 1][0]);
        outward(Mesh::grid(nh + 2, nt, |a, b| {
            let i = (a * (nh + 2) as f32).round() as usize;
            let k = i.clamp(1, nh + 1) as f32 - 1.0;
            let h = lo + (hi - lo) * k / nh as f32;
            let s = self.slice(h);
            let (sn, cs) = (b * TAU).sin_cos();
            // more points where the ends turn
            let c = cs.signum() * cs.abs().powf(2.0 / s[3]);
            let u = 0.5 * (s[0] + s[1]) + 0.5 * (s[1] - s[0]) * c;
            let y = s[2] * sn.signum() * sn.abs().powf(2.0 / s[3]) * (1.0 - s[4] * ease(0.35, -1.0, c));
            if i == 0 || i == nh + 2 { at(0.5 * (s[0] + s[1]), 0.0, h) } else { at(u, y, h) }
        }).weld(1e-6))
    }
}
