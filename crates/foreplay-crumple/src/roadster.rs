// SPDX-License-Identifier: MPL-2.0
//! Sateen: a long-nosed two-seat roadster of the early sixties, built the way such a car is
//! built, out of its own separate pressed, turned and cast parts.
//!
//! The skin is one lofted shape. Its lines are read off as a small table of stations; every
//! panel is then cut from that skin, so neighbours always agree.

use crate::rig::{Fix, Item, Role};
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::vehicle::{Matter, MatterKind};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// What a part is finished in; the renderer and the crash solver both read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finish {
    Paint,
    /// Painted, but out of sight and plain.
    Under,
    Chrome,
    Steel,
    Iron,
    Alloy,
    Tube,
    Glass,
    LampGlass,
    Mirror,
    Red,
    Amber,
    Tyre,
    Rubber,
    Leather,
    Carpet,
    Wood,
    Cloth,
    Black,
    Dial,
}

/// One part, in place on the car.
#[derive(Clone, Debug)]
pub struct Piece {
    pub name: String,
    pub mesh: Mesh,
    pub finish: Finish,
    /// Sheet thickness in metres; 0 for solid parts.
    pub sheet: f32,
    /// Kilograms.
    pub mass: f32,
    /// When it goes on: 0 is first.
    pub stage: u8,
}

/// `u` behind the front axle, `y` left of the middle, `h` above the road.
#[must_use]
pub fn at(u: f32, y: f32, h: f32) -> Vec3 {
    Vec3::new(y, h, -u)
}

pub const WHEELBASE: f32 = 2.438;
pub const TRACK: f32 = 1.270;
pub const HUB: f32 = 0.318;
pub const TYRE: f32 = 0.332;

/// Stations of the skin, nose to tail: u, then centre height, wing crest (y, h), widest
/// point (y, h), and sill (y, h).
const LINES: [[f32; 8]; 19] = [
    [-0.862, 0.508, 0.130, 0.503, 0.270, 0.456, 0.130, 0.402],
    [-0.900, 0.527, 0.150, 0.520, 0.300, 0.456, 0.150, 0.384],
    [-0.884, 0.555, 0.190, 0.549, 0.368, 0.462, 0.220, 0.360],
    [-0.830, 0.592, 0.260, 0.587, 0.455, 0.476, 0.330, 0.325],
    [-0.720, 0.630, 0.360, 0.630, 0.557, 0.496, 0.430, 0.290],
    [-0.550, 0.668, 0.440, 0.688, 0.650, 0.516, 0.520, 0.262],
    [-0.300, 0.716, 0.495, 0.752, 0.728, 0.532, 0.600, 0.240],
    [0.000, 0.752, 0.530, 0.796, 0.780, 0.546, 0.665, 0.225],
    [0.400, 0.778, 0.552, 0.812, 0.810, 0.552, 0.712, 0.216],
    [0.900, 0.788, 0.565, 0.804, 0.826, 0.553, 0.737, 0.213],
    [1.400, 0.784, 0.572, 0.789, 0.8285, 0.553, 0.745, 0.213],
    [1.900, 0.784, 0.575, 0.785, 0.825, 0.555, 0.745, 0.216],
    [2.300, 0.796, 0.566, 0.803, 0.815, 0.556, 0.735, 0.226],
    [2.600, 0.784, 0.545, 0.787, 0.797, 0.555, 0.712, 0.246],
    [2.900, 0.742, 0.500, 0.733, 0.752, 0.545, 0.660, 0.284],
    [3.150, 0.680, 0.440, 0.662, 0.678, 0.526, 0.575, 0.325],
    [3.330, 0.613, 0.375, 0.593, 0.570, 0.500, 0.460, 0.362],
    [3.405, 0.574, 0.325, 0.560, 0.478, 0.482, 0.370, 0.384],
    [3.430, 0.556, 0.290, 0.545, 0.405, 0.472, 0.310, 0.396],
];

/// The bare shape every outer panel is cut from.
#[derive(Clone, Debug)]
pub struct Skin {
    lines: Curve<8>,
}

impl Default for Skin {
    fn default() -> Self {
        // spread knots by the length of the flank line, so nose and tail get room to turn
        let mut knots = vec![0.0f32];
        for w in LINES.windows(2) {
            let d = Vec2::new(w[1][0] - w[0][0], 0.7 * (w[1][4] - w[0][4])).length() + 0.3 * (w[1][1] - w[0][1]).abs();
            knots.push(knots[knots.len() - 1] + d);
        }
        Self { lines: Curve::at_knots(knots, LINES.to_vec()) }
    }
}

impl Skin {
    /// Half of one section: from the middle, over the wing, down the flank, under the sill.
    fn section(l: [f32; 8]) -> Curve<2> {
        let [_, hc, yc, crest, ym, hm, ys, hs] = l;
        let lift = crest - hc;
        let mut k = vec![];
        for a in [0.0f32, 0.3, 0.62] {
            k.push([yc * a, hc + lift * ease(0.05, 1.05, a)]);
        }
        for a in [0.0f32, 0.3, 0.58, 0.82] {
            // over the shoulder: a little fuller than an ellipse
            let (s, c) = (a * PI * 0.5).sin_cos();
            k.push([yc + (ym - yc) * s.max(0.0).powf(0.93), hm + (crest - hm) * c.max(0.0).powf(0.93)]);
        }
        for a in [0.0f32, 0.35, 0.7, 1.0] {
            k.push([ym - (ym - ys) * a.powf(2.1), hm - (hm - hs) * a]);
        }
        // the skin turns under the sill; at nose and tail it runs right across below
        let across = ease(-0.42, -0.62, l[0]).max(ease(3.0, 3.2, l[0]));
        let end = [ys - 0.035 - (ys - 0.035) * across, hs - 0.018];
        k.push([ys + (end[0] - ys) * 0.5, hs - 0.011]);
        k.push(end);
        Curve::new(&k)
    }

    /// Swelling over the engine, starting round behind the nose.
    fn bulge(u: f32, y: f32) -> f32 {
        if !(-0.5..1.0).contains(&u) {
            return 0.0;
        }
        let wide = 0.205 - 0.03 * ease(0.1, 0.9, u);
        // a long lozenge with a round front
        let d = if u < 0.02 { Vec2::new((u - 0.02) * 0.62, y).length() } else { y.abs() } / wide;
        0.046 * ease(-0.40, 0.40, u) * ease(1.02, 0.90, u) * (1.0 - ease(0.66, 1.14, d)) * (1.0 - 0.16 * d.min(1.0).powi(2))
    }

    /// The section at `u` behind the axle.
    fn slice(&self, u: f32) -> [f32; 8] {
        let (mut a, mut b) = (0.12, self.lines.len());
        for _ in 0..40 {
            let m = (a + b) * 0.5;
            if self.lines.at(m)[0] < u { a = m } else { b = m }
        }
        self.lines.at(a)
    }

    /// The skin seen from above.
    #[must_use]
    pub fn top(&self, u: f32, y: f32) -> Vec3 {
        let c = Self::section(self.slice(u));
        let (mut a, mut b) = (0.0, c.len() * 0.55);
        for _ in 0..40 {
            let m = (a + b) * 0.5;
            if c.at(m)[0] < y.abs() { a = m } else { b = m }
        }
        at(u, y, c.at(a)[1] + Self::bulge(u, y))
    }

    /// The skin seen from the side, below the wing crest.
    #[must_use]
    pub fn flank(&self, u: f32, h: f32) -> Vec3 {
        let l = self.slice(u);
        let c = Self::section(l);
        let (mut a, mut b) = (l[2] * 1.02, c.len());
        for _ in 0..40 {
            let m = (a + b) * 0.5;
            if c.at(m)[1] > h { a = m } else { b = m }
        }
        at(u, c.at(a)[0], h)
    }

    /// A line round the car standing `off` clear of the widest part, `u` and height given.
    fn round(&self, keys: &[(f32, f32)], off: f32, step: f32) -> Vec<Vec3> {
        let p: Vec<Vec3> = keys.iter().map(|&(u, h)| {
            let a = self.flank(u, h);
            let (b, c) = (self.flank(u + 0.012, h), self.flank(u - 0.012, h));
            let t = b - c;
            a + Vec3::new(-t.z, 0.0, t.x).normalize_or_zero() * off * if t.z > 0.0 { -1.0 } else { 1.0 }
        }).collect();
        path(&p, step)
    }

    /// The left half of the skin, bulge included.
    #[must_use]
    pub fn half(&self, cell: f32) -> Mesh {
        let nu = (self.lines.len() / cell) as usize;
        let nv = (1.36 / cell) as usize;
        let rows: Vec<(f32, Curve<2>)> = (0..=nu)
            .map(|i| {
                let l = self.lines.at(self.lines.len() * i as f32 / nu as f32);
                (l[0], Self::section(l))
            })
            .collect();
        Mesh::grid(nu, nv, |a, b| {
            let (u, c) = &rows[(a * nu as f32).round() as usize];
            let [y, h] = c.at(c.len() * b);
            let y = if b == 0.0 { 0.0 } else { y.max(0.0) };
            at(*u, y, h + Self::bulge(*u, y))
        })
    }
}

fn side(p: Vec3) -> Vec2 {
    Vec2::new(-p.z, p.y)
}

/// Front wheel opening, seen from the side.
fn front_arch(p: Vec3) -> f32 {
    let c = Vec2::new(0.022, 0.315);
    let q = side(p) - c;
    let reach = if q.x > 0.0 { 0.375 } else { 0.350 };
    let q = Vec2::new(q.x / reach, if q.y > 0.0 { q.y / 0.288 } else { q.y * 0.35 });
    (q.length() - 1.0) * 0.3
}

fn rear_arch(p: Vec3) -> f32 {
    let q = side(p) - Vec2::new(WHEELBASE - 0.02, 0.315);
    let q = Vec2::new(q.x / 0.362, if q.y > 0.0 { q.y / 0.246 } else { q.y * 0.35 });
    // squarer than a circle: the top runs level over the tyre
    ((q.x.abs().powf(2.5) + q.y.abs().powf(2.5)).powf(0.4) - 1.0) * 0.3
}

/// Lamp opening, seen along the way the lamp cover faces.
fn lamp(p: Vec3) -> f32 {
    let c = at(-0.560, 0.545, 0.640);
    let f = Vec3::new(0.30, 0.62, 0.72).normalize();
    let up = (Vec3::new(0.10, 0.66, -0.74) - f * f.dot(Vec3::new(0.10, 0.66, -0.74))).normalize();
    let across = up.cross(f);
    let q = p - c;
    if q.dot(f) < -0.13 {
        return 1.0;
    }
    let (a, b) = (q.dot(up), q.dot(across));
    // egg: round below, drawn out above
    let long = if a > 0.0 { 0.205 } else { 0.150 };
    (Vec2::new(a / long, b / (0.128 - 0.10 * a.max(0.0) * 0.6)).length() - 1.0) * 0.14
}

fn door(p: Vec3) -> f32 {
    polygon(side(p), &[Vec2::new(1.118, 0.44), Vec2::new(1.830, 0.44), Vec2::new(1.905, 0.95), Vec2::new(1.118, 0.95)], 0.0)
        .max(-f32::MAX)
}

/// The hole the people sit in, seen from above.
fn cockpit(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    let q = polygon(Vec2::new(u, y), &[Vec2::new(1.115, -0.1), Vec2::new(1.13, 0.2), Vec2::new(1.20, 0.41), Vec2::new(1.31, 0.56), Vec2::new(1.42, 0.655), Vec2::new(1.92, 0.655), Vec2::new(2.10, 0.56), Vec2::new(2.16, 0.3), Vec2::new(2.18, -0.1)], 0.03);
    if p.y < 0.6 { 1.0 } else { q }
}

fn boot(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    if p.y < 0.5 { 1.0 } else { polygon(Vec2::new(u, y), &[Vec2::new(2.42, -0.5), Vec2::new(2.42, 0.36), Vec2::new(2.95, 0.36), Vec2::new(3.30, 0.26), Vec2::new(3.30, -0.5)], 0.07) }
}

/// The round fuel flap, on the left wing only.
fn flap(p: Vec3) -> f32 {
    if p.y < 0.6 { 1.0 } else { Vec2::new(-p.z - 2.62, p.x - 0.560).length() - 0.068 }
}

/// Half a shut line.
const GAP: f32 = 0.0028;

/// Everything outside: the panels, cut from the skin and folded at their edges.
fn panels(out: &mut Vec<Piece>) {
    let skin = Skin::default().half(0.0085);
    let mut put = |name: &str, mesh: Mesh, mass: f32, stage: u8| out.push(Piece { name: name.into(), mesh, finish: Finish::Paint, sheet: 0.0009, mass, stage });
    let hem = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    // the whole nose is one lid, back to the scuttle and down to its sill line
    let nose = |p: Vec3| {
        let q = side(p);
        let back = q.x - 0.885;
        let low = 0.395 - q.y;
        if q.x > 0.2 { back.max(low) } else { back }
    };
    let (front, rest) = skin.cut(nose);
    let (_, front) = (0, front.keep(|p| nose(p) + GAP));
    let front = front.drop(front_arch).drop(lamp);
    // fourteen slots a side let the heat out: each blade lifts to the rear and is open there
    let vent = |p: Vec3| polygon(Vec2::new(-p.z, p.x.abs()), &[Vec2::new(0.425, 0.262), Vec2::new(0.425, 0.432), Vec2::new(0.812, 0.432), Vec2::new(0.812, 0.262)], 0.0).max(0.6 - p.y);
    let front = front.drop(vent);
    let shape = Skin::default();
    let louvres = Mesh::grid(14 * 12, 28, |a, b| {
        let (u, y) = (0.425 + 0.387 * a, 0.262 + 0.170 * b);
        let k = (a * 14.0 + 1e-4).fract();
        let w = ease(0.0, 0.10, b) * ease(1.0, 0.90, b);
        let lift = 0.0095 * w * ease(0.12, 0.90, k) * if k > 0.95 { 0.0 } else { 1.0 };
        shape.top(u, y) + Vec3::Y * lift
    });
    let louvres = Mesh { tris: louvres.tris.iter().filter(|t| {
        // the step at the back of each blade is the slot itself
        let h = t.map(|i| louvres.points[i as usize]);
        let run = (h[0].z.max(h[1].z).max(h[2].z)) - (h[0].z.min(h[1].z).min(h[2].z));
        let rise = (h[0].y.max(h[1].y).max(h[2].y)) - (h[0].y.min(h[1].y).min(h[2].y));
        !(rise > 0.0035 && run < 0.004)
    }).copied().collect(), points: louvres.points }.tidy();
    put("bonnet louvres left", louvres.clone(), 0.8, 8);
    put("bonnet louvres right", louvres.mirrored(), 0.8, 8);
    put("bonnet", hem(front, 0.003, 0.018).both(), 49.0, 8);
    let rest = rest.keep(|p| GAP - nose(p)).drop(front_arch).drop(rear_arch).drop(cockpit).drop(boot);
    let rest = rest.drop(|p| door(p) - 2.0 * GAP);
    put("body", hem(rest, 0.003, 0.018).both().drop(|p| flap(p) - 2.0 * GAP).hem(0.002, 0.012, |p| flap(p).abs() < 0.012), 60.0, 1);
    put("fuel flap", skin.keep(flap).hem(0.002, 0.008, |_| true), 0.4, 6);
    let d = skin.keep(door).drop(cockpit);
    let d = hem(d, 0.0025, 0.014);
    put("door left", d.clone(), 10.5, 6);
    put("door right", d.mirrored(), 10.5, 6);
    put("boot lid", skin.keep(|p| boot(p) + 2.0 * GAP).hem(0.0025, 0.012, |p| p.x.abs() > 1e-4).both(), 10.0, 6);
    let glass = skin.keep(|p| lamp(p) + 0.004);
    for (n, m) in [("left", glass.clone()), ("right", glass.mirrored())] {
        out.push(Piece { name: format!("lamp cover {n}"), mesh: m, finish: Finish::LampGlass, sheet: 0.004, mass: 1.0, stage: 8 });
    }
}

struct Shop<'a>(&'a mut Vec<Piece>);

impl Shop<'_> {
    fn put(&mut self, name: &str, mesh: Mesh, finish: Finish, sheet: f32, mass: f32, stage: u8) {
        self.0.push(Piece { name: name.into(), mesh, finish, sheet, mass, stage });
    }
    /// One for each side; `mass` is for one.
    fn pair(&mut self, name: &str, mesh: Mesh, finish: Finish, sheet: f32, mass: f32, stage: u8) {
        let other = mesh.mirrored();
        self.put(&format!("{name} left"), mesh, finish, sheet, mass, stage);
        self.put(&format!("{name} right"), other, finish, sheet, mass, stage);
    }
}

fn ellipse(a: f32, b: f32, n: usize) -> Vec<Vec2> {
    (0..n).map(|i| Vec2::from_angle(i as f32 / n as f32 * TAU) * Vec2::new(a, b)).collect()
}

/// Ends of a rod drawn in to a point.
fn bullet(t: f32) -> f32 {
    let e = (1.0 - (2.0 * t - 1.0).abs()) * 6.0;
    if e >= 1.0 { 1.0 } else { (1.0 - (1.0 - e).powi(2)).max(0.0004).sqrt() }
}

fn blob(half: Vec3) -> Mesh {
    Mesh::grid(20, 32, |a, b| {
        let (s, c) = (a * PI).sin_cos();
        let (p, q) = (b * TAU).sin_cos();
        Vec3::new(s * p, c, s * q) * half
    })
}

/// A turned part standing on `from`, its axis along `dir`; the profile runs (along, radius).
fn turned(from: Vec3, dir: Vec3, profile: &[[f32; 2]], n: usize) -> Mesh {
    let p: Vec<Vec2> = profile.iter().map(|p| Vec2::from(*p)).collect();
    Mesh::lathe(&p, n).turned(Quat::from_rotation_arc(Vec3::X, dir.normalize())).moved(from)
}

fn rod(a: Vec3, b: Vec3, r: f32) -> Mesh {
    Mesh::tube(&[a, b], r, 14)
}

fn boxed(mid: Vec3, half: [f32; 3], r: f32) -> Mesh {
    Mesh::block(Vec3::from(half), r).moved(mid)
}

/// Helical spring from `a` to `b`.
fn coil(a: Vec3, b: Vec3, r: f32, wire: f32, turns: f32) -> Mesh {
    let d = (b - a).normalize();
    let x = d.any_orthonormal_vector();
    let y = d.cross(x);
    let n = (turns * 20.0) as usize;
    let line: Vec<Vec3> = (0..=n).map(|i| {
        let t = i as f32 / n as f32;
        let (s, c) = (t * turns * TAU).sin_cos();
        a.lerp(b, t) + (x * c + y * s) * r
    }).collect();
    let ring = ellipse(wire, wire, 8);
    Mesh::sweep(&line, &ring, true, false, |_| d, |_| 1.0)
}

/// Tyre with a ribbed cross-ply tread, standing on the road. The hub is at the origin, outside is +x.
fn tyre() -> Mesh {
    // outline from the inner bead round the tread to the outer bead: x, radius
    let half = [[0.058, 0.190], [0.066, 0.196], [0.071, 0.206], [0.079, 0.232], [0.0835, 0.258], [0.082, 0.284], [0.075, 0.305], [0.066, 0.3165], [0.060, 0.3205], [0.052, 0.3245], [0.036, 0.3288], [0.018, 0.3312], [0.0, 0.332]];
    let mut k: Vec<[f32; 2]> = half.iter().map(|p| [-p[0], p[1]]).collect();
    k.extend(half.iter().rev().skip(1).copied());
    let c = Curve::new(&k);
    let (nu, nv) = (230, 900);
    Mesh::grid(nu, nv, |a, b| {
        let [x, mut r] = c.at(c.len() * a);
        let th = b * TAU;
        // tread: five zigzag ribs, small cuts across them, plain wall below the shoulder
        if r > 0.300 {
            let zig = ((b * 96.0).fract() - 0.5).abs() * 4.0 - 1.0;
            let mut cut: f32 = 0.0;
            for g in [-0.040, -0.0135, 0.0135, 0.040f32] {
                cut = cut.max(1.0 - ease(0.0014, 0.0026, (x - g - zig * 0.0030).abs()));
            }
            let sipe = ((b * 192.0 + 0.25 * (x * 200.0).sin()).fract() - 0.5).abs() * TAU * 0.332 / 192.0;
            cut = cut.max(0.75 * (1.0 - ease(0.0004, 0.0012, sipe)) * ease(0.002, 0.004, ((x / 0.027 + 0.5).rem_euclid(1.0) - 0.5).abs() * 0.027));
            // open shoulder blocks
            let block = ((b * 96.0).fract() - 0.5).abs() * TAU * 0.332 / 96.0;
            cut = cut.max((1.0 - ease(0.0016, 0.0032, block)) * ease(0.050, 0.056, x.abs()) * ease(0.300, 0.306, r));
            r -= cut * 0.0075;
        }
        let wall = [0.236f32, 0.279].iter().map(|g| 1.0 - ease(0.0006, 0.002, (r - g).abs())).fold(0.0, f32::max) * 0.0011;
        let x = x + x.signum() * wall;
        let (s, co) = th.sin_cos();
        let mut p = Vec3::new(x, r * co, r * s);
        // weight on the road: flat foot, and the wall above it swells
        let foot = -HUB;
        if p.y < foot + 0.05 {
            p.x += p.x.signum() * 0.006 * ease(foot + 0.05, foot, p.y) * ease(0.0, 0.06, p.x.abs());
        }
        p.y = p.y.max(foot);
        p
    })
}

/// Wire wheel, hub at the origin, outside +x: rim and shell, spokes and their nipples, and the spinner.
fn wire_wheel() -> (Mesh, Mesh, Mesh) {
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    // rim from outer lip to inner lip, then back along the inside
    let rim = v(&[
        [0.0705, 0.2010], [0.0725, 0.2035], [0.0715, 0.2065], [0.0685, 0.2070], [0.0655, 0.2045], [0.0640, 0.1990], [0.0630, 0.1935], [0.0600, 0.1905],
        [0.0420, 0.1885], [0.0360, 0.1860], [0.0300, 0.1770], [0.0240, 0.1745], [-0.0080, 0.1745], [-0.0140, 0.1770], [-0.0200, 0.1860], [-0.0260, 0.1885],
        [-0.0600, 0.1905], [-0.0630, 0.1935], [-0.0640, 0.1990], [-0.0655, 0.2045], [-0.0685, 0.2070], [-0.0715, 0.2065], [-0.0725, 0.2035], [-0.0705, 0.2010],
        [-0.0665, 0.1990], [-0.0655, 0.1925], [-0.0610, 0.1880], [-0.0270, 0.1860], [-0.0225, 0.1840], [-0.0160, 0.1745], [-0.0090, 0.1722], [0.0250, 0.1722],
        [0.0320, 0.1745], [0.0380, 0.1840], [0.0430, 0.1860], [0.0610, 0.1880], [0.0655, 0.1925], [0.0665, 0.1990], [0.0705, 0.2010],
    ]);
    let shell = v(&[[0.050, 0.0360], [0.054, 0.0400], [0.053, 0.0450], [0.047, 0.0460], [0.040, 0.0430], [0.030, 0.0405], [-0.010, 0.0420], [-0.040, 0.0480], [-0.052, 0.0560], [-0.060, 0.0580], [-0.066, 0.0540], [-0.066, 0.0360], [0.050, 0.0360]]);
    let metal = Mesh::lathe(&rim, 160).with(&Mesh::lathe(&shell, 64));
    let mut wires = Mesh::default();
    let polar = |x: f32, r: f32, a: f32| Vec3::new(x, r * a.cos(), r * a.sin());
    // rows: count, hub (x, r), rim (x, r), lean, phase
    for (n, hub, end, lean, phase) in [
        (24, [-0.050, 0.0565], [0.036, 0.1850], 0.62f32, 0.0f32),
        (24, [0.046, 0.0450], [-0.006, 0.1745], 0.50, 0.25),
        (24, [0.040, 0.0430], [0.018, 0.1745], 0.36, 0.75),
    ] {
        for i in 0..n {
            let a = (i as f32 + phase) / n as f32 * TAU;
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let p = polar(hub[0], hub[1], a);
            let q = polar(end[0], end[1], a + s * lean);
            wires.add(&Mesh::tube(&[p, q], 0.0021, 7));
            let d = (p - q).normalize();
            wires.add(&Mesh::tube(&[q - d * 0.002, q + d * 0.016], 0.0034, 8));
        }
    }
    // spinner: a domed nut with two swept ears
    let mut cap = Mesh::lathe(&v(&[[0.050, 0.047], [0.056, 0.0475], [0.064, 0.0455], [0.071, 0.039], [0.0755, 0.029], [0.0775, 0.024], [0.0765, 0.0225], [0.0770, 0.018], [0.0785, 0.009], [0.0790, 0.0]]), 64);
    for s in [1.0, -1.0] {
        let line = path(&[Vec3::new(0.060, 0.020 * s, 0.0), Vec3::new(0.069, 0.052 * s, 0.003), Vec3::new(0.077, 0.077 * s, 0.009), Vec3::new(0.081, 0.092 * s, 0.013)], 0.003);
        cap.add(&Mesh::sweep(&line, &ellipse(0.0125, 0.0048, 20), true, false, |_| Vec3::X, |t| (1.25 - 0.35 * t) * if t > 0.8 { (1.0 - ((t - 0.8) / 0.2).powi(3)).max(0.02) } else { 1.0 }));
    }
    (metal, wires, cap)
}

fn wheels(s: &mut Shop<'_>) {
    let tyre = tyre();
    let (rim, wires, cap) = wire_wheel();
    let disc = turned(Vec3::new(-0.075, 0.0, 0.0), Vec3::X, &[[0.0, 0.05], [0.0, 0.139], [0.0127, 0.139], [0.0127, 0.06], [0.05, 0.055], [0.05, 0.0]], 72);
    for (axle, u, stage) in [("front", 0.0, 9), ("rear", WHEELBASE, 9)] {
        let to = at(u, TRACK * 0.5, HUB);
        s.pair(&format!("{axle} tyre"), tyre.clone().moved(to), Finish::Tyre, 0.0, 10.5, stage);
        s.pair(&format!("{axle} wheel rim"), rim.clone().moved(to), Finish::Chrome, 0.0025, 5.5, stage);
        s.pair(&format!("{axle} wheel spokes"), wires.clone().moved(to), Finish::Chrome, 0.0, 2.5, stage);
        s.pair(&format!("{axle} spinner"), cap.clone().moved(to), Finish::Chrome, 0.0, 1.25, stage);
        if axle == "front" {
            s.pair("front brake disc", disc.clone().moved(to), Finish::Steel, 0.0, 5.0, 4);
            s.pair("front caliper", boxed(to + Vec3::new(-0.066, 0.045, -0.105), [0.034, 0.062, 0.030], 0.012), Finish::Iron, 0.0, 4.5, 4);
        }
    }
    s.put("spare wheel", tyre.with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).moved(at(2.98, 0.0, 0.34)), Finish::Tyre, 0.0, 18.5, 5);
}

/// Bright trim, lamps, mouth and tail.
fn trim(s: &mut Shop<'_>, skin: &Skin, cover: &Mesh) {
    // blade: bowed face, turned-in lips
    let blade = |h: f32, d: f32| -> Vec<Vec2> {
        let mut v = vec![];
        for i in 0..=16 {
            let a = (i as f32 / 16.0 * 2.0 - 1.0) * PI * 0.5;
            v.push(Vec2::new(d * a.cos().max(0.0).powf(0.7), h * 0.5 * a.sin()));
        }
        v.push(Vec2::new(-0.006, h * 0.40));
        v.push(Vec2::new(-0.006, -h * 0.40));
        v
    };
    let taper = |tip: f32| move |t: f32| 1.0 - (1.0 - tip) * ease(0.72, 1.0, t).powf(1.6) - 0.25 * (1.0 - ease(0.0, 0.04, t));
    let mut line = vec![at(-0.928, 0.290, 0.440), at(-0.922, 0.330, 0.439)];
    line.extend(skin.round(&[(-0.880, 0.438), (-0.840, 0.437), (-0.775, 0.436), (-0.69, 0.435), (-0.59, 0.434), (-0.48, 0.434), (-0.40, 0.434)], 0.022, 0.012));
    let line = path(&line.into_iter().step_by(3).collect::<Vec<_>>(), 0.01);
    s.pair("front bumper", Mesh::sweep(&line, &blade(0.062, 0.030), true, false, |_| Vec3::Y, taper(0.35)), Finish::Chrome, 0.0016, 1.7, 8);
    let mut line = vec![at(3.462, 0.290, 0.511), at(3.456, 0.335, 0.511)];
    line.extend(skin.round(&[(3.405, 0.513), (3.36, 0.515), (3.28, 0.519), (3.15, 0.524), (2.98, 0.528), (2.80, 0.530), (2.66, 0.530)], 0.022, 0.012));
    let line = path(&line.into_iter().step_by(3).collect::<Vec<_>>(), 0.01);
    s.pair("rear bumper", Mesh::sweep(&line, &blade(0.066, -0.030).into_iter().rev().collect::<Vec<_>>(), true, false, |_| Vec3::Y, taper(0.25)), Finish::Chrome, 0.0016, 2.5, 7);
    let post = |k: &[Vec3]| Mesh::sweep(&path(k, 0.006), &ellipse(0.027, 0.034, 28), true, false, |_| Vec3::Z, |t| bullet(t) * (0.86 + 0.14 * (t * PI).sin()));
    s.pair("front overrider", post(&[at(-0.922, 0.296, 0.335), at(-0.942, 0.294, 0.40), at(-0.945, 0.292, 0.48), at(-0.915, 0.289, 0.572)]), Finish::Chrome, 0.0016, 0.9, 8);
    s.pair("rear overrider", post(&[at(3.445, 0.300, 0.415), at(3.470, 0.299, 0.48), at(3.476, 0.298, 0.55), at(3.440, 0.296, 0.640)]), Finish::Chrome, 0.0016, 1.0, 7);
    // mouth: a duct running back from the lip, and the slim bar across it
    let lip = skin.half(0.0085);
    let ring: Vec<Vec3> = {
        let n = lip.points.iter().filter(|p| (-p.z + 0.862).abs() < 1e-4).copied().collect::<Vec<_>>();
        n
    };
    let duct = Mesh::grid(12, ring.len() - 1, |a, b| {
        let p = ring[(b * (ring.len() - 1) as f32).round() as usize];
        let k = 1.0 + 0.12 * a;
        at(-0.862 + 0.34 * a, p.x * k, 0.455 + (p.y - 0.455) * (1.0 + 0.35 * a))
    });
    s.put("intake duct", duct.both(), Finish::Under, 0.0009, 2.4, 8);
    let bar = path(&[at(-0.872, 0.0, 0.456), at(-0.876, 0.12, 0.456), at(-0.872, 0.27, 0.456)], 0.01);
    let bar = Mesh::sweep(&bar, &ellipse(0.007, 0.012, 16), true, false, |_| Vec3::Y, |t| 1.15 - 0.65 * t).both();
    s.put("mouth bar", bar.with(&turned(at(-0.872, 0.0, 0.456), Vec3::Z, &[[0.0, 0.036], [0.010, 0.036], [0.016, 0.034], [0.017, 0.030], [0.013, 0.028], [0.013, 0.0]], 48)), Finish::Chrome, 0.0, 0.8, 8);
    s.put("mouth medallion", turned(at(-0.872, 0.0, 0.456), Vec3::Z, &[[0.0135, 0.0275], [0.0165, 0.018], [0.0175, 0.0]], 40), Finish::Black, 0.0, 0.05, 8);
    // headlamps: a cover flush with the wing, a scoop behind it, and the lamp standing in the scoop
    let edge = cover.loops().into_iter().max_by_key(|l| l.0.len()).map(|l| l.0.iter().map(|&i| cover.points[i as usize]).collect::<Vec<_>>()).unwrap_or_default();
    let normal = cover.normals().iter().sum::<Vec3>().normalize();
    let even = resample(&edge, 180);
    s.pair("lamp cover rim", Mesh::sweep(&even, &ellipse(0.0085, 0.0045, 14), true, true, |_| normal, |_| 1.0), Finish::Chrome, 0.0008, 0.4, 8);
    let lamp = at(-0.505, 0.545, 0.612);
    let face = Vec3::new(0.04, 0.02, 1.0).normalize();
    let scoop = Mesh::grid(16, even.len(), |a, b| {
        let p = even[(b * even.len() as f32).round() as usize % even.len()];
        let q = p - lamp;
        let r = (q - face * q.dot(face)).normalize_or_zero() * 0.097;
        let e = lamp - face * 0.01 + r;
        p.lerp(e, ease(0.0, 1.0, a).powf(0.8)) - normal * (0.012 * (a * PI).sin())
    });
    s.pair("lamp scoop", scoop, Finish::Paint, 0.0009, 0.8, 8);
    s.pair("lamp bowl", turned(lamp - face * 0.10, face, &[[0.0, 0.0], [0.01, 0.04], [0.05, 0.080], [0.085, 0.090], [0.104, 0.099], [0.112, 0.098], [0.114, 0.091], [0.108, 0.089]], 64), Finish::Chrome, 0.0007, 0.6, 8);
    let lens = Mesh::grid(40, 96, |a, b| {
        let r = 0.0885 * a;
        let (sn, c) = (b * TAU).sin_cos();
        let flute = 0.0012 * ((r * c * 420.0).sin() * 0.5 + 0.5) * ease(0.0, 0.01, 0.086 - r);
        Vec3::new(r * c, r * sn, 0.022 * (1.0 - a * a) + flute)
    }).turned(Quat::from_rotation_arc(Vec3::Z, face)).moved(lamp + face * 0.010);
    s.pair("headlamp lens", lens, Finish::LampGlass, 0.004, 0.9, 8);
    s.pair("headlamp reflector", Mesh::grid(20, 64, |a, b| {
        let r = 0.087 * a;
        let (sn, c) = (b * TAU).sin_cos();
        Vec3::new(r * c, r * sn, -0.055 * (1.0 - a * a))
    }).turned(Quat::from_rotation_arc(Vec3::Z, face)).moved(lamp + face * 0.008), Finish::Mirror, 0.0007, 0.3, 8);
    let seam = path(&[(-0.70, 0.355), (-0.45, 0.385), (-0.10, 0.432), (0.35, 0.470), (0.872, 0.488)].map(|(u, y)| skin.top(u, y) + Vec3::Y * 0.0006), 0.01);
    s.pair("nose seam bead", Mesh::sweep(&seam, &ellipse(0.0030, 0.0022, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.0007, 0.2, 8);
    // side lamps over the front bumper
    let l = skin.round(&[(-0.755, 0.478), (-0.70, 0.479), (-0.64, 0.480), (-0.57, 0.481)], 0.002, 0.004);
    s.pair("side lamp base", Mesh::sweep(&l, &ellipse(0.016, 0.027, 24), true, false, |_| Vec3::Y, bullet), Finish::Chrome, 0.0, 0.2, 8);
    let n = l.len();
    let l2: Vec<Vec3> = skin.round(&[(-0.745, 0.478), (-0.70, 0.479), (-0.64, 0.480), (-0.58, 0.481)], 0.008, 0.004);
    let cutat = n * 4 / 10;
    s.pair("side lamp lens", Mesh::sweep(&l2[cutat..], &ellipse(0.017, 0.021, 24), true, false, |_| Vec3::Y, |t| bullet(0.5 + 0.5 * t)), Finish::Amber, 0.003, 0.1, 8);
    s.pair("side lamp clear", Mesh::sweep(&l2[..cutat], &ellipse(0.017, 0.021, 24), true, false, |_| Vec3::Y, |t| bullet(0.5 * t)), Finish::LampGlass, 0.003, 0.05, 8);
    // tail lamps over the rear bumper
    let l = skin.round(&[(3.395, 0.568), (3.34, 0.570), (3.27, 0.572), (3.19, 0.573), (3.12, 0.573)], 0.004, 0.004);
    s.pair("tail lamp base", Mesh::sweep(&l, &ellipse(0.017, 0.034, 24), true, false, |_| Vec3::Y, bullet), Finish::Chrome, 0.0, 0.4, 7);
    let l = skin.round(&[(3.390, 0.568), (3.34, 0.570), (3.27, 0.572), (3.20, 0.573), (3.145, 0.573)], 0.013, 0.004);
    let cutat = l.len() * 62 / 100;
    s.pair("tail lamp red", Mesh::sweep(&l[..cutat], &ellipse(0.019, 0.026, 24), true, false, |_| Vec3::Y, |t| bullet(0.5 * t)), Finish::Red, 0.003, 0.2, 7);
    s.pair("tail lamp amber", Mesh::sweep(&l[cutat..], &ellipse(0.019, 0.026, 24), true, false, |_| Vec3::Y, |t| bullet(0.5 + 0.5 * t)), Finish::Amber, 0.003, 0.2, 7);
    // tail: a dark recess for the plate, bright on three sides
    let ring: Vec<Vec3> = lip.points.iter().filter(|p| (-p.z - 3.430).abs() < 1e-3).copied().collect();
    let box_ = Mesh::grid(8, ring.len() - 1, |a, b| {
        let p = ring[(b * (ring.len() - 1) as f32).round() as usize];
        at(3.430 - 0.05 * a, p.x * (1.0 - 0.06 * a), 0.47 + (p.y - 0.47) * (1.0 - 0.10 * a))
    });
    let back: Vec<Vec3> = ring.iter().map(|p| at(3.380, p.x * 0.94, 0.47 + (p.y - 0.47) * 0.90)).collect();
    let wall = Mesh::grid(6, back.len() - 1, |a, b| {
        let p = back[(b * (back.len() - 1) as f32).round() as usize];
        Vec3::new(p.x * (1.0 - a), p.y, p.z)
    });
    s.put("tail panel", box_.with(&wall).both(), Finish::Under, 0.0009, 3.0, 1);
    s.put("plate", boxed(at(3.405, 0.0, 0.472), [0.255, 0.054, 0.0012], 0.001), Finish::Black, 0.0012, 0.3, 7);
    s.put("plate frame", Mesh::tube(&path(&[at(3.432, -0.285, 0.420), at(3.434, -0.292, 0.50), at(3.434, -0.255, 0.541), at(3.435, 0.0, 0.550), at(3.434, 0.255, 0.541), at(3.434, 0.292, 0.50), at(3.432, 0.285, 0.420)], 0.006), 0.006, 12), Finish::Chrome, 0.0008, 0.4, 7);
    s.put("reversing lamp", turned(at(3.40, 0.0, 0.372), -Vec3::Z, &[[0.0, 0.026], [0.02, 0.026], [0.026, 0.022], [0.028, 0.0]], 32).map(|p| Vec3::new(p.x * 1.6, p.y, p.z)), Finish::LampGlass, 0.0, 0.3, 7);
    // twin pipes rising to the tail
    for (y, n) in [(0.043, "left"), (-0.043, "right")] {
        s.put(&format!("tail pipe {n}"), Mesh::tube(&path(&[at(2.55, y * 2.2, 0.185), at(2.80, y * 2.0, 0.205), at(3.05, y * 1.4, 0.250), at(3.30, y, 0.300), at(3.52, y, 0.338)], 0.01), 0.0235, 28), Finish::Chrome, 0.0012, 2.0, 5);
        s.put(&format!("silencer {n}"), Mesh::sweep(&path(&[at(1.25, y * 3.0, 0.165), at(2.0, y * 3.0, 0.165)], 0.02), &ellipse(0.055, 0.045, 28), true, false, |_| Vec3::Y, |t| if t < 0.03 || t > 0.97 { 0.55 } else { 1.0 }), Finish::Steel, 0.0012, 6.0, 5);
        s.put(&format!("exhaust pipe {n}"), Mesh::tube(&path(&[at(0.30, -0.24, 0.42), at(0.45, -0.22, 0.24), at(0.75, y - 0.15, 0.175), at(1.25, y * 3.0, 0.165)], 0.01), 0.022, 20).with(&Mesh::tube(&path(&[at(2.0, y * 3.0, 0.165), at(2.3, y * 2.6, 0.17), at(2.55, y * 2.2, 0.185)], 0.01), 0.022, 20)), Finish::Steel, 0.0016, 3.0, 5);
    }
    // wiper arms, all lying one way
    let mut w = Mesh::default();
    for y in [-0.36, 0.0, 0.36f32] {
        let a = skin.top(0.955 + 0.25 * y * y, y) + Vec3::Y * 0.008;
        let b = skin.top(1.000 + 0.32 * (y + 0.20) * (y + 0.20), y + 0.20) + Vec3::Y * 0.040;
        w.add(&turned(a - Vec3::Y * 0.01, Vec3::Y, &[[0.0, 0.013], [0.014, 0.011], [0.018, 0.0]], 20));
        w.add(&Mesh::tube(&path(&[a, a.lerp(b, 0.5) + Vec3::Y * 0.016, b], 0.01), 0.0025, 8));
        let d = Vec3::new(0.13, 0.012, -0.02);
        w.add(&Mesh::tube(&[b - d, b + d], 0.0035, 6));
    }
    s.put("wipers", w, Finish::Steel, 0.0, 2.0, 7);
    // door handles
    let d = skin.flank(1.80, 0.700);
    let h = path(&[d + Vec3::new(0.002, 0.0, 0.055), d + Vec3::new(0.022, 0.0, 0.040), d + Vec3::new(0.026, 0.001, 0.0), d + Vec3::new(0.022, 0.0, -0.045), d + Vec3::new(0.004, 0.0, -0.062)], 0.004);
    s.pair("door handle", Mesh::sweep(&h, &ellipse(0.0055, 0.0095, 16), true, false, |_| Vec3::Y, |t| 0.85 + 0.3 * (t * PI).sin()).with(&turned(d + Vec3::new(0.0, 0.0, 0.062), Vec3::X, &[[0.0, 0.014], [0.008, 0.013], [0.011, 0.0]], 24)), Finish::Chrome, 0.0, 0.4, 6);
}

fn resample(ring: &[Vec3], n: usize) -> Vec<Vec3> {
    let mut run = vec![0.0f32];
    for i in 0..ring.len() {
        run.push(run[i] + ring[i].distance(ring[(i + 1) % ring.len()]));
    }
    let all = run[ring.len()];
    let pts: Vec<Vec3> = (0..n).map(|k| {
        let t = all * k as f32 / n as f32;
        let i = run.partition_point(|r| *r <= t).clamp(1, ring.len()) - 1;
        ring[i].lerp(ring[(i + 1) % ring.len()], (t - run[i]) / (run[i + 1] - run[i]).max(1e-9))
    }).collect();
    // the cut leaves a fine zigzag; three rounds take it out
    let mut p = pts;
    for _ in 0..3 {
        p = (0..n).map(|i| p[i] * 0.5 + (p[(i + 1) % n] + p[(i + n - 1) % n]) * 0.25).collect();
    }
    p
}

/// Windscreen, seats, dash and all that is seen inside.
fn cabin(s: &mut Shop<'_>, skin: &Skin) {
    let low: Vec<Vec3> = [(0.985, 0.0), (1.004, 0.20), (1.064, 0.40), (1.175, 0.56), (1.295, 0.640), (1.415, 0.688)].iter().map(|&(u, y)| skin.top(u, y) + Vec3::Y * 0.006).collect();
    let high = [at(1.360, 0.0, 1.082), at(1.368, 0.20, 1.082), at(1.392, 0.38, 1.079), at(1.428, 0.50, 1.074), at(1.462, 0.562, 1.068), at(1.492, 0.598, 1.060)];
    let line = |k: &[Vec3]| Curve::new(&k.iter().map(|p| p.to_array()).collect::<Vec<_>>());
    let (a, b) = (line(&low), line(&high));
    let glass = |t: f32, h: f32| Vec3::from(a.at(a.len() * t)).lerp(Vec3::from(b.at(b.len() * t)), h) + Vec3::new(0.0, 0.012, 0.016) * (h * PI).sin() * (1.0 - t * 0.6);
    s.put("windscreen", Mesh::grid(60, 24, |t, h| glass(t, h)).both().offset(0.0), Finish::Glass, 0.006, 8.0, 7);
    let rail = |f: &dyn Fn(f32) -> Vec3, n: usize| (0..=n).map(|i| f(i as f32 / n as f32)).collect::<Vec<_>>();
    let top = rail(&|t| glass(t, 1.0), 60);
    let foot = rail(&|t| glass(t, 0.0), 60);
    let post = rail(&|h| glass(1.0, h) + Vec3::new(0.004, 0.0, -0.004), 30);
    s.put("screen top rail", Mesh::sweep(&top, &ellipse(0.008, 0.011, 16), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Chrome, 0.0012, 1.5, 7);
    s.put("screen seal", Mesh::sweep(&foot, &ellipse(0.009, 0.010, 12), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Rubber, 0.0, 0.6, 7);
    s.pair("screen pillar", Mesh::sweep(&post, &ellipse(0.0085, 0.0155, 20), true, false, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.0016, 2.0, 7);
    s.put("mirror", blob(Vec3::new(0.085, 0.024, 0.010)).moved(at(1.335, 0.0, 1.005)).with(&rod(glass(0.0, 0.0), glass(0.0, 1.0) - Vec3::Z * 0.012, 0.0028)), Finish::Chrome, 0.0, 0.4, 7);
    // bright strip along the door top
    let strip = path(&[at(1.42, 0.672, 0.790), at(1.55, 0.678, 0.786), at(1.72, 0.678, 0.786), at(1.90, 0.668, 0.790)], 0.01);
    s.pair("door top strip", Mesh::sweep(&strip, &[Vec2::new(-0.012, 0.010), Vec2::new(0.006, 0.012), Vec2::new(0.013, 0.004), Vec2::new(0.014, -0.022), Vec2::new(0.010, -0.024), Vec2::new(-0.012, -0.018)], true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.0008, 0.3, 6);
    // floor, tunnel, bulkheads, sills
    s.put("floor", Mesh::grid(70, 60, |a, b| {
        let (u, y) = (0.98 + 1.05 * a, -0.70 + 1.40 * b);
        let swage = 0.004 * ((y * 60.0).sin() * 4.0).clamp(-1.0, 1.0) * ease(0.17, 0.2, y.abs()) * ease(0.0, 0.05, a) * ease(1.0, 0.95, a);
        at(u, y, 0.195 + swage)
    }), Finish::Under, 0.0009, 12.0, 1);
    s.put("tunnel", Mesh::grid(40, 40, |a, b| {
        let t = (b * 2.0 - 1.0) * PI * 0.5;
        let u = 0.90 + 1.18 * a;
        let k = 1.0 - 0.25 * a;
        at(u, 0.150 * k * t.sin().signum() * t.sin().abs().powf(0.45), 0.20 + 0.27 * k * t.cos().max(0.0).powf(0.45))
    }), Finish::Carpet, 0.0009, 8.0, 1);
    let wall = |u: f32, top: f32, wide: f32| Mesh::grid(36, 60, move |a, b| {
        let y = -wide + 2.0 * wide * b;
        let bead = 0.006 * ((a * 30.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.08, 0.14, a) * ease(0.94, 0.86, a);
        at(u + bead, y, 0.195 + (top - 0.195) * a)
    });
    s.put("bulkhead", wall(0.93, 0.745, 0.700), Finish::Paint, 0.0011, 21.0, 1);
    s.put("rear bulkhead", wall(2.06, 0.740, 0.690), Finish::Carpet, 0.0009, 8.0, 1);
    let sill = [[0.62, 0.20], [0.735, 0.20], [0.742, 0.23], [0.742, 0.345], [0.62, 0.345]];
    s.pair("inner sill", Mesh::sweep(&path(&[at(0.90, 0.0, 0.0), at(2.06, 0.0, 0.0)], 0.03), &sill.map(|p| Vec2::new(-p[0], p[1])), true, false, |_| Vec3::Y, |_| 1.0).mirrored(), Finish::Under, 0.0010, 10.5, 1);
    s.pair("hinge post", boxed(at(1.045, 0.690, 0.475), [0.055, 0.265, 0.050], 0.012), Finish::Under, 0.0012, 5.0, 1);
    s.pair("lock post", boxed(at(1.985, 0.690, 0.470), [0.055, 0.265, 0.045], 0.012), Finish::Under, 0.0012, 3.0, 1);
    // door casings, trimmed inside
    s.pair("door casing", boxed(at(1.52, 0.680, 0.570), [0.022, 0.150, 0.350], 0.012), Finish::Leather, 0.0009, 6.5, 6);
    // seats: bucket shells, padded and piped
    for (y, n) in [(0.335, "left"), (-0.335, "right")] {
        let cushion = Mesh::grid(48, 48, |a, b| {
            let (p, q) = (a * 2.0 - 1.0, b * 2.0 - 1.0);
            let rim = (1.0 - p.abs().powf(5.0)).max(0.0).powf(0.35) * (1.0 - q.abs().powf(5.0)).max(0.0).powf(0.35);
            let roll = 0.045 * ease(0.62, 0.86, q.abs()) + 0.03 * ease(0.4, 1.0, -p);
            let pleat = 0.004 * (q * 17.0).cos().abs() * ease(0.62, 0.52, q.abs()) * ease(0.85, 0.7, p.abs());
            at(1.60 + 0.245 * p, y + 0.235 * q, 0.235 + (0.125 + roll + pleat - 0.03 * p) * rim)
        });
        let back = Mesh::grid(48, 48, |a, b| {
            let (p, q) = (a * 2.0 - 1.0, b * 2.0 - 1.0);
            let wide = 0.225 - 0.045 * ease(0.2, 1.0, p);
            let rim = (1.0 - p.abs().powf(6.0)).max(0.0).powf(0.35) * (1.0 - q.abs().powf(5.0)).max(0.0).powf(0.35);
            let roll = 0.055 * ease(0.58, 0.86, q.abs());
            let pleat = 0.004 * (q * 17.0).cos().abs() * ease(0.58, 0.48, q.abs()) * ease(0.85, 0.7, p.abs());
            let h = 0.61 + 0.265 * p;
            at(1.925 + 0.13 * (p + 1.0) * 0.5 - (0.075 + roll + pleat) * rim, y + wide * q, h)
        });
        let shell = Mesh::grid(24, 24, |a, b| {
            let (p, q) = (a * 2.0 - 1.0, b * 2.0 - 1.0);
            let wide = 0.226 - 0.045 * ease(0.2, 1.0, p);
            at(1.930 + 0.13 * (p + 1.0) * 0.5 + 0.02 * (1.0 - q * q), y + wide * q, 0.61 + 0.268 * p)
        });
        s.put(&format!("seat cushion {n}"), cushion, Finish::Leather, 0.0, 3.5, 7);
        s.put(&format!("seat back {n}"), back.with(&shell), Finish::Leather, 0.0010, 5.0, 7);
    }
    // dash: padded roll, wrinkle-black side, bright centre with a row of dials
    let roll = path(&[at(1.150, -0.60, 0.735), at(1.128, -0.30, 0.765), at(1.122, 0.0, 0.772), at(1.128, 0.30, 0.765), at(1.150, 0.60, 0.735)], 0.02);
    s.put("dash roll", Mesh::sweep(&roll, &ellipse(0.038, 0.020, 20), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.0009, 2.0, 7);
    s.put("dash panel", Mesh::grid(16, 60, |a, b| {
        let y = -0.61 + 1.22 * b;
        at(1.165 + 0.045 * (y / 0.6).powi(2) + 0.02 * a, y, 0.750 - 0.03 * (y / 0.6).powi(4) - 0.165 * a)
    }).thick(0.004), Finish::Black, 0.0009, 3.0, 7);
    s.put("dash centre", boxed(at(1.182, 0.0, 0.668), [0.200, 0.074, 0.004], 0.003), Finish::Alloy, 0.0012, 1.5, 7);
    let mut bezels = Mesh::default();
    let mut dials = Mesh::default();
    let mut dial = |p: Vec3, r: f32| {
        bezels.add(&turned(p, -Vec3::Z, &[[0.0, r], [0.010, r], [0.012, r * 0.95], [0.010, r * 0.88]], 40));
        dials.add(&turned(p, -Vec3::Z, &[[0.004, r * 0.9], [0.004, 0.0]], 40));
        bezels.add(&rod(p - Vec3::Z * 0.006, p - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * r * 0.8, 0.0008));
    };
    for i in 0..4 {
        dial(at(1.186, -0.150 + 0.1 * i as f32, 0.702), 0.026);
    }
    for y in [0.265, 0.425] {
        dial(at(1.196, y, 0.678), 0.053);
    }
    for i in 0..8 {
        let p = at(1.186, -0.154 + 0.044 * i as f32, 0.628);
        bezels.add(&rod(p, p + Vec3::new(0.0, -0.012, -0.020), 0.0035));
    }
    s.put("dial rims and switches", bezels, Finish::Chrome, 0.0, 1.0, 7);
    s.put("dials", dials, Finish::Dial, 0.0, 1.5, 7);
    // steering wheel: thin wood rim, three drilled alloy spokes
    let axis = Vec3::new(0.0, 0.30, -0.95).normalize();
    let c = at(1.475, 0.345, 0.690);
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..96).map(|i| { let a = i as f32 / 96.0 * TAU; c + q * Vec3::new(0.0, 0.192 * a.cos(), 0.192 * a.sin()) }).collect();
    s.put("steering wheel rim", Mesh::sweep(&ring, &ellipse(0.0115, 0.0135, 16), true, true, |_| axis, |_| 1.0), Finish::Wood, 0.0, 0.8, 7);
    let mut sp = turned(c - axis * 0.055, axis, &[[0.0, 0.0], [0.0, 0.030], [0.02, 0.034], [0.035, 0.034], [0.040, 0.026], [0.042, 0.0]], 40);
    let down = (q * Vec3::Y).normalize();
    let out = axis.cross(down).normalize();
    let down = if down.y > 0.0 { -down } else { down };
    for d in [down, out, -out] {
        let side = axis.cross(d).normalize();
        let plate = Mesh::grid(46, 12, |a, b| {
            let r = 0.030 + 0.158 * a;
            c - axis * (0.022 * (1.0 - a).powf(1.5)) + d * r + side * ((b - 0.5) * (0.046 - 0.016 * (a * PI).sin()))
        });
        let holes = plate.keep(|p| {
            let (r, w) = ((p - c).dot(d), (p - c).dot(side));
            [0.066f32, 0.096, 0.126, 0.154].iter().map(|h| 0.0085 - Vec2::new(r - h, w).length()).fold(f32::MIN, f32::max)
        });
        sp.add(&holes.thick(0.003));
    }
    s.put("steering wheel spokes", sp, Finish::Alloy, 0.003, 1.0, 7);
    s.put("steering column", rod(c - axis * 0.05, at(0.93, 0.33, 0.52), 0.018).with(&rod(at(0.93, 0.33, 0.52), at(0.10, 0.22, 0.33), 0.010)), Finish::Black, 0.002, 5.0, 7);
    s.put("console", Mesh::grid(30, 20, |a, b| {
        let y = (b * 2.0 - 1.0) * 0.105;
        at(1.20 + 0.72 * a, y, 0.575 - 0.105 * ease(0.0, 0.35, a) + 0.012 * (1.0 - (y / 0.105).powi(6)))
    }), Finish::Leather, 0.0010, 2.0, 7);
    s.put("gear lever", rod(at(1.47, 0.0, 0.47), at(1.52, 0.0, 0.60), 0.005).with(&blob(Vec3::splat(0.022)).moved(at(1.523, 0.0, 0.612))), Finish::Black, 0.0, 0.4, 7);
    s.put("handbrake", rod(at(1.60, -0.13, 0.33), at(1.36, -0.13, 0.47), 0.010), Finish::Chrome, 0.0, 0.6, 7);
    // hood folded down round the back of the cabin
    let k = [at(1.90, 0.640, 0.792), at(2.03, 0.590, 0.806), at(2.13, 0.440, 0.822), at(2.165, 0.20, 0.830), at(2.17, 0.0, 0.831)];
    let line = path(&k, 0.008);
    let ring: Vec<Vec2> = (0..48).map(|i| Vec2::from_angle(i as f32 / 48.0 * TAU)).collect();
    let mut hood = Mesh::sweep(&line, &ring, true, false, |_| Vec3::Y, |_| 1.0);
    let n = line.len();
    for (i, p) in hood.points.iter_mut().enumerate() {
        let (r, a) = (i / 48, (i % 48) as f32 / 48.0 * TAU);
        let t = r as f32 / (n - 1) as f32;
        let fold = 0.010 * (a * 3.0 + 5.0 * t + (t * 9.0).sin()).sin() + 0.005 * (a * 7.0 - t * 31.0).sin();
        let d = *p - line[r];
        let grow = ease(-0.02, 0.18, t);
        *p = line[r] + d * Vec3::new(0.070, 0.032, 0.070) * grow.max(0.06) + d * fold * grow;
    }
    s.put("folded hood", hood.both(), Finish::Cloth, 0.0012, 14.0, 7);
}

/// What makes it go, and what the front hangs from.
fn works(s: &mut Shop<'_>, skin: &Skin) {
    let tube = |a: Vec3, b: Vec3| {
        let r = 0.0143;
        Mesh::sweep(&path(&[a, b], 0.025), &[Vec2::new(-r, -r), Vec2::new(r, -r), Vec2::new(r, r), Vec2::new(-r, r)], true, false, |_| if (b - a).normalize().y.abs() > 0.9 { Vec3::Z } else { Vec3::Y }, |_| 1.0)
    };
    // side frames run from the bulkhead to an upright picture frame; the lid's hinge frame goes on that
    let (a, b, c, d, e, f, g) = (at(0.93, 0.42, 0.66), at(0.93, 0.36, 0.235), at(0.33, 0.37, 0.57), at(0.33, 0.34, 0.215), at(-0.17, 0.36, 0.56), at(-0.17, 0.34, 0.200), at(0.93, 0.66, 0.58));
    let mut side = Mesh::default();
    for (p, q) in [(a, c), (c, e), (b, d), (d, f), (a, d), (d, e), (c, d), (e, f), (g, c)] {
        side.add(&tube(p, q));
    }
    s.pair("engine frame", side, Finish::Paint, 0.00091, 8.7, 2);
    let m = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
    s.put("picture frame", tube(e, m(e)).with(&tube(f, m(f))).with(&tube(e + Vec3::Z * 0.03, f + Vec3::Z * 0.03)).with(&tube(m(e) + Vec3::Z * 0.03, m(f) + Vec3::Z * 0.03)), Finish::Paint, 0.0016, 7.0, 2);
    let (h, i) = (at(-0.62, 0.27, 0.345), at(-0.62, 0.27, 0.470));
    let mut hinge = tube(h, m(h));
    for (p, q) in [(f, h), (e, i), (h, i)] {
        hinge.add(&tube(p, q)).add(&tube(m(p), m(q)));
    }
    s.put("bonnet frame", hinge, Finish::Paint, 0.00091, 4.5, 2);
    // straight six, two polished cam covers on top, leaning on nothing
    let mid = 0.39;
    s.put("engine block", boxed(at(mid, 0.0, 0.390), [0.115, 0.135, 0.365], 0.02).with(&boxed(at(mid, 0.0, 0.215), [0.120, 0.045, 0.33], 0.025)).with(&boxed(at(mid + 0.42, 0.0, 0.36), [0.19, 0.17, 0.055], 0.05)), Finish::Iron, 0.0, 170.0, 5);
    s.put("cylinder head", boxed(at(mid, 0.0, 0.575), [0.150, 0.055, 0.360], 0.012), Finish::Alloy, 0.0, 45.0, 5);
    s.pair("cam cover", Mesh::sweep(&path(&[at(mid - 0.35, 0.095, 0.640), at(mid + 0.35, 0.095, 0.640)], 0.01), &ellipse(0.052, 0.040, 32), true, false, |_| Vec3::Y, bullet).with(&{
        let mut nuts = Mesh::default();
        for i in 0..7 {
            nuts.add(&turned(at(mid - 0.30 + 0.1 * i as f32, 0.095, 0.678), Vec3::Y, &[[0.0, 0.009], [0.012, 0.008], [0.016, 0.0]], 16));
        }
        nuts
    }), Finish::Alloy, 0.004, 3.0, 5);
    let mut ex = Mesh::default();
    for i in 0..6 {
        let u = mid - 0.29 + 0.116 * i as f32;
        let to = if i < 3 { 0.30 } else { 0.52 };
        ex.add(&Mesh::tube(&path(&[at(u, -0.145, 0.555), at(u, -0.200, 0.545), at(u * 0.4 + to * 0.6, -0.235, 0.485), at(to, -0.240, 0.420)], 0.01), 0.021, 16));
    }
    s.put("exhaust manifold", ex, Finish::Iron, 0.005, 11.0, 5);
    let mut carbs = Mesh::default();
    for i in 0..3 {
        let p = at(mid - 0.22 + 0.22 * i as f32, 0.215, 0.575);
        carbs.add(&turned(p, Vec3::X, &[[-0.07, 0.030], [0.05, 0.030], [0.055, 0.038], [0.095, 0.038], [0.095, 0.0]], 28));
        carbs.add(&turned(p + Vec3::X * 0.02, Vec3::Y, &[[0.0, 0.045], [0.05, 0.047], [0.062, 0.040], [0.066, 0.016], [0.125, 0.015], [0.130, 0.0]], 32));
        carbs.add(&turned(p + Vec3::X * 0.02, -Vec3::Y, &[[0.0, 0.032], [0.075, 0.032], [0.08, 0.0]], 28));
    }
    s.put("carburettors", carbs, Finish::Alloy, 0.0, 13.0, 5);
    s.put("air drum", turned(at(0.76, 0.40, 0.470), Vec3::Y, &[[0.0, 0.0], [0.0, 0.10], [0.22, 0.10], [0.225, 0.0]], 40), Finish::Paint, 0.0008, 3.5, 5);
    s.put("gearbox", turned(at(0.85, 0.0, 0.33), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.17], [0.05, 0.165], [0.17, 0.11], [0.45, 0.10], [0.47, 0.07], [0.62, 0.05], [0.62, 0.0]], 28), Finish::Alloy, 0.0, 62.0, 5);
    s.put("propeller shaft", rod(at(1.47, 0.0, 0.33), at(2.22, 0.0, 0.32), 0.038), Finish::Under, 0.002, 7.0, 5);
    // cooling: core with fins, header tank, fan
    let mut fins = boxed(at(-0.285, 0.0, 0.415), [0.250, 0.200, 0.020], 0.004);
    for i in 0..60 {
        fins.add(&boxed(at(-0.285, 0.0, 0.225 + 0.0064 * i as f32), [0.245, 0.0006, 0.026], 0.0003));
    }
    s.put("radiator", fins, Finish::Under, 0.0003, 9.0, 5);
    s.put("header tank", boxed(at(-0.215, 0.0, 0.640), [0.170, 0.050, 0.045], 0.018), Finish::Alloy, 0.001, 2.0, 5);
    let mut fan = turned(at(-0.20, 0.0, 0.415), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.045], [0.09, 0.045], [0.09, 0.0]], 28);
    for i in 0..4 {
        let r = Quat::from_rotation_z(i as f32 * TAU / 4.0);
        fan.add(&Mesh::grid(8, 6, |a, b| Vec3::new((b - 0.5) * 0.07, 0.04 + 0.125 * a, (b - 0.5) * 0.045)).thick(0.0015).turned(r).moved(at(-0.21, 0.0, 0.415)));
    }
    s.put("fan", fan, Finish::Black, 0.001, 4.0, 5);
    s.put("radiator hoses", Mesh::tube(&path(&[at(-0.22, 0.10, 0.60), at(-0.12, 0.12, 0.63), at(0.02, 0.05, 0.62)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.26, -0.18, 0.24), at(-0.12, -0.17, 0.26), at(0.04, -0.10, 0.34)], 0.01), 0.021, 16)), Finish::Rubber, 0.005, 1.2, 5);
    s.put("battery", boxed(at(0.80, -0.44, 0.52), [0.085, 0.10, 0.13], 0.006), Finish::Black, 0.0, 17.0, 5);
    s.put("dynamo", rod(at(0.10, -0.19, 0.33), at(0.34, -0.19, 0.33), 0.055), Finish::Black, 0.0, 12.0, 5);
    // front legs: wishbones, uprights, torsion bars, dampers
    let hub = at(0.0, TRACK * 0.5 - 0.075, HUB);
    let (up, lo) = (hub + Vec3::new(-0.055, 0.115, 0.0), hub + Vec3::new(-0.045, -0.115, 0.0));
    s.pair("upper wishbone", rod(at(-0.10, 0.37, 0.47), up, 0.010).with(&rod(at(0.11, 0.37, 0.46), up, 0.010)), Finish::Steel, 0.0, 2.0, 4);
    s.pair("lower wishbone", rod(at(-0.13, 0.33, 0.215), lo, 0.013).with(&rod(at(0.16, 0.33, 0.215), lo, 0.013)), Finish::Steel, 0.0, 3.5, 4);
    s.pair("upright", Mesh::tube(&path(&[lo, hub - Vec3::X * 0.05, up], 0.01), 0.019, 14).with(&rod(hub - Vec3::X * 0.06, hub + Vec3::X * 0.09, 0.025)), Finish::Iron, 0.0, 7.5, 4);
    s.pair("torsion bar", rod(at(0.16, 0.33, 0.215), at(1.30, 0.33, 0.205), 0.0100), Finish::Steel, 0.0, 2.5, 4);
    let (p, q) = (lo + Vec3::new(-0.05, 0.02, 0.03), at(-0.04, 0.40, 0.575));
    s.pair("front damper", rod(p, p.lerp(q, 0.55), 0.024).with(&rod(p, q, 0.008)), Finish::Black, 0.0, 2.2, 4);
    s.put("steering rack", rod(at(-0.12, -0.33, 0.265), at(-0.12, 0.33, 0.265), 0.020).with(&rod(at(-0.12, 0.33, 0.265), hub + Vec3::new(-0.04, -0.05, 0.11), 0.008)).with(&rod(at(-0.12, -0.33, 0.265), m(hub) + Vec3::new(0.04, -0.05, 0.11), 0.008)), Finish::Alloy, 0.0, 7.0, 4);
    // rear axle hangs in its own cage: drive, discs, four coil springs
    let r = at(WHEELBASE, 0.0, HUB);
    let bridge = Mesh::grid(30, 20, |a, b| {
        let t = (a * 2.0 - 1.0) * PI * 0.5;
        r + Vec3::new(0.215 * t.sin().signum() * t.sin().abs().powf(0.4), -0.10 + 0.26 * t.cos().max(0.0).powf(0.4), (b - 0.5) * 0.26)
    });
    s.put("rear axle cage", bridge, Finish::Black, 0.0026, 18.0, 3);
    s.put("final drive", blob(Vec3::new(0.135, 0.125, 0.150)).moved(r).with(&rod(r, r + Vec3::Z * 0.22, 0.045)), Finish::Iron, 0.0, 34.0, 3);
    let out = r + Vec3::X * (TRACK * 0.5 - 0.09);
    s.pair("rear brake disc", turned(r + Vec3::X * 0.155, Vec3::X, &[[0.0, 0.0], [0.0, 0.127], [0.0127, 0.127], [0.0127, 0.0]], 56), Finish::Steel, 0.0, 8.0, 3);
    s.pair("half shaft", rod(r + Vec3::X * 0.13, out, 0.025), Finish::Black, 0.004, 5.0, 3);
    s.pair("lower link", rod(r + Vec3::new(0.16, -0.085, 0.09), out + Vec3::new(0.0, -0.105, 0.05), 0.017).with(&rod(r + Vec3::new(0.16, -0.085, -0.09), out + Vec3::new(0.0, -0.105, -0.05), 0.017)), Finish::Black, 0.004, 4.5, 3);
    s.pair("hub carrier", boxed(out + Vec3::Y * -0.045, [0.035, 0.105, 0.055], 0.02), Finish::Alloy, 0.0, 6.0, 3);
    for (z, n) in [(0.105, "front"), (-0.105, "back")] {
        let (p, q) = (out + Vec3::new(-0.10, -0.095, z), r + Vec3::new(0.235, 0.205, z));
        s.pair(&format!("rear spring {n}"), coil(p.lerp(q, 0.22), q, 0.044, 0.0055, 7.0), Finish::Black, 0.0, 1.6, 3);
        s.pair(&format!("rear damper {n}"), rod(p, p.lerp(q, 0.6), 0.024).with(&rod(p, q, 0.008)), Finish::Steel, 0.0, 1.4, 3);
    }
    s.pair("radius arm", rod(out + Vec3::new(-0.02, -0.10, 0.06), at(1.98, 0.50, 0.215), 0.016), Finish::Black, 0.003, 2.0, 3);
    // boot: legs over the axle, floor, tank
    s.pair("rear leg", Mesh::sweep(&path(&[at(2.02, 0.36, 0.30), at(2.20, 0.36, 0.46), at(2.44, 0.36, 0.545), at(2.75, 0.36, 0.47), at(3.36, 0.34, 0.425)], 0.02), &[Vec2::new(-0.045, -0.05), Vec2::new(0.045, -0.05), Vec2::new(0.045, 0.05), Vec2::new(-0.045, 0.05)], true, false, |_| Vec3::Y, |_| 1.0), Finish::Under, 0.0012, 5.5, 1);
    s.put("boot floor", Mesh::grid(50, 60, |a, b| {
        let (u, y) = (2.06 + 1.32 * a, (b * 2.0 - 1.0) * (0.62 - 0.24 * ease(0.55, 1.0, a)));
        at(u, y, 0.60 - 0.13 * ease(0.40, 0.62, a) + 0.003 * ((y * 50.0).sin() * 3.0).clamp(-1.0, 1.0))
    }), Finish::Under, 0.0009, 10.0, 1);
    s.pair("rear wheel arch", Mesh::grid(48, 14, |a, b| {
        let t = a * PI * 1.06 - 0.09;
        let (u, h) = (WHEELBASE - 0.02 - 0.368 * t.cos(), 0.310 + 0.262 * t.sin().max(-0.2));
        at(u, 0.50 + (skin.flank(u, h).x - 0.512) * b, h)
    }), Finish::Under, 0.0009, 3.5, 1);
    s.pair("front splash panel", Mesh::grid(40, 14, |a, b| {
        let t = a * PI * 0.99;
        let (u, h) = (0.022 - 0.385 * t.cos(), 0.300 + 0.318 * t.sin());
        at(u, 0.47 + (skin.flank(u, h).x - 0.482) * b, h)
    }), Finish::Under, 0.0007, 1.4, 8);
    s.put("fuel tank", boxed(at(3.00, 0.20, 0.50), [0.16, 0.09, 0.20], 0.03), Finish::Black, 0.0009, 34.0, 5);
}

/// All the parts of the car.
#[must_use]
pub fn build() -> Vec<Piece> {
    let mut out = vec![];
    let skin = Skin::default();
    panels(&mut out);
    let cover = out.iter().find(|p| p.name == "lamp cover left").map(|p| p.mesh.clone()).unwrap_or_default();
    let mut shop = Shop(&mut out);
    trim(&mut shop, &skin, &cover);
    cabin(&mut shop, &skin);
    works(&mut shop, &skin);
    wheels(&mut shop);
    for p in &mut out {
        if p.sheet > 0.0 {
            p.mesh = std::mem::take(&mut p.mesh).refine(0.03);
        }
    }
    debug_assert!(out.iter().all(|p| p.mesh.points.iter().all(|p| p.is_finite())));
    out
}

fn metal(low: f32, high: f32, tears: f32) -> Matter {
    // mild sheet: hardens as it is worked, and answers harder the faster it is struck
    Matter {
        kind: MatterKind::Metal,
        density: 7850.0,
        young: 2.05e11,
        poisson: 0.3,
        yield_curve: vec![[0.0, low], [0.05, low + 0.45 * (high - low)], [0.15, low + 0.75 * (high - low)], [0.4, high], [1.5, high * 1.15]],
        fail_strain: tears,
        rate_c: 802.0,
        rate_p: 3.585,
        ..Matter::default()
    }
}

fn role(p: &Piece) -> Role {
    let n = p.name.as_str();
    let side = if n.ends_with("right") { "right" } else { "left" };
    let has = |l: &[&str]| l.iter().any(|s| n.contains(s));
    let glass = |strength: f32| Role::Sheet(Matter { kind: MatterKind::Glass, density: 2500.0, young: 7.0e10, poisson: 0.23, yield_curve: vec![[0.0, strength]], ..Matter::default() });
    if has(&["front tyre", "front wheel rim", "front wheel spokes", "front spinner", "front brake", "front caliper", "wishbone", "upright", "front damper"]) {
        return Role::Lump(if side == "left" { "front left corner" } else { "front right corner" }.into(), has(&["tyre", "wishbone"]));
    }
    if has(&["rear tyre", "rear wheel rim", "rear wheel spokes", "rear spinner", "rear brake", "rear axle cage", "final drive", "half shaft", "lower link", "hub carrier", "rear spring", "rear damper", "radius arm"]) {
        return Role::Lump("rear axle".into(), has(&["tyre", "cage", "final drive", "radius arm"]));
    }
    if has(&["engine block", "cylinder head", "cam cover", "exhaust manifold", "carburettors", "gearbox", "dynamo", "propeller", "fan", "air drum"]) {
        return Role::Lump("engine".into(), has(&["block", "head", "gearbox", "air drum", "dynamo"]));
    }
    match n {
        "spare wheel" => return Role::Lump("spare wheel".into(), true),
        "battery" => return Role::Lump("battery".into(), true),
        "fuel tank" => return Role::Lump("fuel tank".into(), true),
        "steering rack" => return Role::Lump("steering rack".into(), true),
        _ => {}
    }
    if has(&["silencer", "exhaust pipe"]) {
        return Role::Lump(if side == "left" { "exhaust left" } else { "exhaust right" }.into(), true);
    }
    if has(&["seat cushion", "seat back"]) {
        return Role::Lump(if side == "left" { "seat left" } else { "seat right" }.into(), true);
    }
    if has(&["steering wheel", "steering column"]) {
        return Role::Lump("steering wheel".into(), n != "steering wheel spokes");
    }
    let rides = |on: &str| Role::Rides(on.into());
    match n {
        "nose seam bead left" | "nose seam bead right" => return rides("bonnet"),
        "mouth bar" | "mouth medallion" => return rides("intake duct"),
        "fuel flap" | "reversing lamp" | "plate" | "plate frame" => return rides(if n == "fuel flap" { "body" } else { "tail panel" }),
        "wipers" | "screen seal" | "folded hood" => return rides("body"),
        "mirror" => return rides("screen top rail"),
        "dash roll" | "dash centre" | "dial rims and switches" | "dials" => return rides("dash panel"),
        "gear lever" | "handbrake" | "console" => return rides("tunnel"),
        "header tank" | "radiator hoses" => return rides("radiator"),
        _ => {}
    }
    let pair = |a: &str| Role::Rides(format!("{a} {side}"));
    if has(&["door handle", "door top strip"]) {
        return pair("door");
    }
    if has(&["headlamp", "lamp bowl"]) {
        return pair("lamp scoop");
    }
    if has(&["lamp cover rim", "side lamp"]) {
        return rides("bonnet");
    }
    if has(&["tail lamp"]) {
        return rides("body");
    }
    if has(&["torsion bar"]) {
        return pair("engine frame");
    }
    if n == "windscreen" {
        // laminated: once it cracks it stays on its film, limp and bent
        return Role::Sheet(Matter { kind: MatterKind::Metal, density: 2500.0, young: 7.0e10, poisson: 0.23, yield_curve: vec![[0.0, 5.5e7], [0.0015, 6.0e6], [0.4, 1.4e7]], fail_strain: 0.45, ..Matter::default() });
    }
    if n.starts_with("lamp cover") {
        return glass(7.0e7);
    }
    if has(&["engine frame", "picture frame", "bonnet frame"]) {
        return Role::Sheet(metal(5.2e8, 7.0e8, 0.30));
    }
    if has(&["bumper", "overrider", "pillar", "rail"]) {
        return Role::Sheet(metal(2.4e8, 4.0e8, 0.6));
    }
    Role::Sheet(metal(1.9e8, 3.6e8, 0.75))
}

/// Plain shapes that crash in place of the finely drawn ones.
fn cage(p: &Piece) -> Option<Mesh> {
    if p.name == "radiator" {
        return Some(boxed(at(-0.285, 0.0, 0.415), [0.250, 0.200, 0.022], 0.02));
    }
    if p.name == "tail panel" {
        // the recess for the plate: four walls and a back
        return Some(Mesh::grid(10, 48, |a, b| {
            let w = std::f32::consts::TAU * b;
            let (c, s) = (w.cos(), w.sin());
            let r = 1.0 / c.abs().max(s.abs());
            let (deep, k) = if a < 0.3 { (a / 0.3 * 0.05, 1.0) } else { (0.05, (1.0 - a) / 0.7) };
            at(3.430 - deep, 0.405 * c * r * k, 0.47 + 0.085 * s * r * k)
        }).weld(1e-4));
    }
    if p.name.contains("tyre") {
        let (lo, hi) = p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
        let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let fat = 0.062;
        return Some(Mesh::grid(36, 12, |a, b| {
            let (a, b) = (std::f32::consts::TAU * a, std::f32::consts::TAU * b);
            // rounder than a circle would be: the tread is nearly flat
            let r = half.y - fat + fat * b.cos().signum() * b.cos().abs().powf(0.7);
            mid + Vec3::new(half.x * b.sin(), r * a.cos(), r * a.sin())
        }).weld(1e-4));
    }
    None
}

/// The car ready to be crashed: every part with its part to play, and everything that holds it
/// together.
#[must_use]
pub fn ready() -> (Vec<Item>, Vec<Fix>) {
    let items: Vec<Item> = build().into_iter().map(|p| Item { cage: cage(&p), role: role(&p), sheet: if p.name == "radiator" { 0.0012 } else { p.sheet }, name: p.name, mesh: p.mesh, mass: p.mass }).collect();
    let mut f = vec![];
    let mut seam = |a: &str, b: &str, reach: f32, pitch: f32, kn: f32| f.push(Fix::Seam { a: a.into(), b: b.into(), reach, pitch, strength: kn * 1e3 });
    seam("intake duct", "bonnet", 0.02, 0.05, 5.0);
    // the shell
    for (a, b, reach) in [
        ("bulkhead", "body", 0.05), ("rear bulkhead", "body", 0.06), ("floor", "bulkhead", 0.06), ("floor", "rear bulkhead", 0.06), ("tunnel", "floor", 0.03), ("tunnel", "bulkhead", 0.05),
        ("boot floor", "rear bulkhead", 0.05), ("tail panel", "body", 0.03), ("boot floor", "tail panel", 0.12), ("dash panel", "body", 0.09),
    ] {
        seam(a, b, reach, 0.045, 7.0);
    }
    for s in ["left", "right"] {
        let n = |a: &str| format!("{a} {s}");
        for (a, b, reach, pitch, kn) in [
            ("bonnet louvres", "bonnet", 0.02, 0.045, 5.0), ("lamp scoop", "bonnet", 0.025, 0.05, 4.0), ("lamp cover", "bonnet", 0.02, 0.06, 1.2), ("front splash panel", "bonnet", 0.03, 0.06, 4.0),
            ("inner sill", "body", 0.05, 0.045, 7.0), ("inner sill", "floor", 0.04, 0.045, 7.0), ("inner sill", "bulkhead", 0.05, 0.045, 7.0), ("inner sill", "rear bulkhead", 0.05, 0.045, 7.0),
            ("hinge post", "body", 0.05, 0.05, 8.0), ("hinge post", "inner sill", 0.05, 0.04, 9.0), ("hinge post", "bulkhead", 0.07, 0.05, 8.0),
            ("lock post", "body", 0.05, 0.05, 8.0), ("lock post", "inner sill", 0.05, 0.04, 9.0), ("lock post", "rear bulkhead", 0.05, 0.05, 8.0),
            ("rear leg", "boot floor", 0.09, 0.05, 8.0), ("rear leg", "rear bulkhead", 0.08, 0.05, 8.0), ("rear wheel arch", "body", 0.03, 0.045, 7.0), ("rear wheel arch", "boot floor", 0.09, 0.05, 6.0),
            ("rear leg", "tail panel", 0.08, 0.05, 7.0),
        ] {
            seam(&n(a), if ["bonnet", "body", "floor", "bulkhead", "rear bulkhead", "boot floor", "tail panel"].contains(&b) { b } else { "" }.to_owned().as_str().is_empty().then(|| n(b)).as_deref().unwrap_or(b), reach, pitch, kn);
        }
        seam(&n("door casing"), &n("door"), 0.09, 0.07, 5.0);
        seam(&n("screen pillar"), "screen top rail", 0.03, 0.02, 9.0);
        seam("windscreen", &n("screen pillar"), 0.03, 0.05, 2.5);
    }
    seam("windscreen", "screen top rail", 0.02, 0.05, 2.5);
    seam("windscreen", "body", 0.03, 0.05, 2.5);
    let mut pin = |a: &str, b: &str, at: Vec3, kn: f32| f.push(Fix::Pin { a: a.into(), b: b.into(), at, strength: kn * 1e3, bridge: 0.36 });
    for (s, y) in [("left", 1.0f32), ("right", -1.0)] {
        let n = |a: &str| format!("{a} {s}");
        let q = |u: f32, w: f32, h: f32| at(u, w * y, h);
        // the lid pivots at the nose and latches at the scuttle
        pin("bonnet frame", "bonnet", q(-0.62, 0.27, 0.345), 14.0);
        pin("bonnet frame", "bonnet", q(-0.62, 0.20, 0.345), 14.0);
        pin("bonnet", "body", q(0.875, 0.80, 0.60), 6.0);
        pin("bonnet", "body", q(0.875, 0.45, 0.80), 3.0);
        for (u, w) in [(-0.90, 0.33), (-0.80, 0.50), (-0.60, 0.64)] {
            pin(&n("front bumper"), "bonnet", q(u, w, 0.436), 9.0);
        }
        for h in [0.40, 0.47] {
            pin(&n("front overrider"), &n("front bumper"), q(-0.93, 0.295, h), 8.0);
            pin(&n("front overrider"), "bonnet", q(-0.90, 0.295, h), 5.0);
            pin(&n("rear overrider"), &n("rear bumper"), q(3.46, 0.30, h + 0.07), 8.0);
            pin(&n("rear overrider"), "body", q(3.42, 0.30, h + 0.07), 5.0);
        }
        for (u, w) in [(3.40, 0.40), (3.20, 0.62), (2.90, 0.74), (2.72, 0.78)] {
            pin(&n("rear bumper"), "body", q(u, w, 0.52), 9.0);
        }
        // frames bolt to the bulkhead and to each other
        for (u, w, h) in [(0.93, 0.42, 0.66), (0.93, 0.36, 0.235), (0.93, 0.66, 0.58)] {
            for d in [-0.014, 0.014] {
                pin(&n("engine frame"), "bulkhead", q(u, w + d, h + d), 28.0);
            }
        }
        for h in [0.56, 0.20] {
            for d in [-0.014, 0.014] {
                pin(&n("engine frame"), "picture frame", q(-0.17, 0.35, h + d), 30.0);
                pin("bonnet frame", "picture frame", q(-0.19, 0.35, h + d), 16.0);
            }
        }
        // engine on its rubber feet
        for u in [0.30, 0.38] {
            pin("engine block", &n("engine frame"), q(u, 0.13, 0.36), 16.0);
        }
        pin("gearbox", "tunnel", q(1.20, 0.10, 0.33), 10.0);
        // front legs
        for (a, u, w, h) in [("upper wishbone", -0.10, 0.37, 0.47), ("upper wishbone", 0.11, 0.37, 0.46), ("lower wishbone", -0.13, 0.33, 0.215), ("lower wishbone", 0.16, 0.33, 0.215)] {
            pin(&n(a), if u < 0.0 { "picture frame" } else { "" }.is_empty().then(|| n("engine frame")).as_deref().unwrap_or("picture frame"), q(u, w, h), 26.0);
        }
        pin("steering rack", "picture frame", q(-0.12, 0.25, 0.265), 12.0);
        pin("radiator", "bonnet frame", q(-0.285, 0.22, 0.24), 5.0);
        pin("radiator", "bonnet frame", q(-0.285, 0.22, 0.52), 4.0);
        // rear axle cage in its four rubber mounts, arms to the floor
        for u in [-0.12, 0.12] {
            pin("rear axle cage", &n("rear leg"), q(WHEELBASE + u, 0.21, 0.44), 22.0);
        }
        pin(&n("radius arm"), "floor", q(1.98, 0.50, 0.215), 14.0);
        // doors: two hinges and a latch
        for h in [0.50, 0.68] {
            pin(&n("door"), &n("hinge post"), q(1.125, 0.80, h), 20.0);
        }
        pin(&n("door"), &n("lock post"), q(1.84, 0.80, 0.62), 11.0);
        // lid
        pin("boot lid", "body", q(2.43, 0.26, 0.79), 8.0);
        for (h, on) in [(0.78, "hinge post"), (0.80, "hinge post"), (0.79, "dash panel")] {
            pin(&n("screen pillar"), &if on == "dash panel" { on.to_owned() } else { n(on) }, q(1.41, 0.67, h), 12.0);
        }
        for (u, w) in [(1.45, 0.20), (1.45, 0.47), (1.78, 0.20), (1.78, 0.47)] {
            pin(&n("seat cushion"), "floor", q(u, w, 0.23), 7.0);
        }
        for u in [1.3, 1.9] {
            pin(&n("silencer"), "floor", q(u, 0.13, 0.20), 2.5);
        }
        pin(&n("tail pipe"), &n("exhaust pipe"), q(2.55, 0.09, 0.185), 4.0);
        pin(&n("tail pipe"), "tail panel", q(3.35, 0.045, 0.32), 1.5);
        pin("spare wheel", "boot floor", q(2.98, 0.20, 0.42), 6.0);
    }
    pin("boot lid", "body", at(3.29, 0.0, 0.63), 5.0);
    pin("battery", "bulkhead", at(0.90, -0.44, 0.45), 4.0);
    pin("battery", "bulkhead", at(0.90, -0.40, 0.60), 4.0);
    for (u, y) in [(2.85, 0.10), (3.12, 0.10), (3.0, 0.30)] {
        pin("fuel tank", "boot floor", at(u, y, 0.46), 6.0);
    }
    pin("steering column", "dash panel", at(1.20, 0.33, 0.62), 5.0);
    pin("steering column", "bulkhead", at(0.93, 0.33, 0.52), 5.0);
    (items, f)
}
