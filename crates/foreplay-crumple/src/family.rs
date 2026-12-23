// SPDX-License-Identifier: MPL-2.0
//! What ordinary family cars have in common under their skins: a welded shell with rails in its
//! nose, four cylinders in a row lying across the car or along it, legs with springs round them,
//! doors with a beam inside, chairs, and the odds and ends of a cabin. Each car says where its own
//! bulkhead, floor, posts and axles stand; `x` runs back from the nose, `z` up from the road.

use crate::kit::{Bench, Finish, Tyre, at, blob, boxed, bullet, coil, ellipse, laminated, metal, rod, toughened, turned};
use crate::rig::Role;
use crate::shape::{Curve, Mesh, ease, path, polygon, rounded};
use crate::vehicle::Matter;
use crate::works::{Hull, bead, beam, glide, rim_of};
use bevy_math::{IVec3, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

/// A body and where its wheels are.
#[derive(Clone, Copy)]
pub(crate) struct Body {
    pub hull: Hull,
    /// Front axle and rear axle, behind the nose.
    pub axle: f32,
    pub rear: f32,
    pub track: [f32; 2],
    pub tyre: Tyre,
}

impl Body {
    /// The left half of the skin. Its strips all start from one point over the nose, where they
    /// lie closer than a hair; joined there, the solver gets no needles that fly off on their own.
    pub fn skin(&self, cell: f32, press: impl Fn(Vec3) -> f32) -> Mesh {
        let near = cell * 0.35;
        self.hull.half(cell, press).map(|p| if p.x < near { p.with_x(0.0) } else { p }).weld(near)
    }

    pub fn c(&self, x: f32, y: f32, z: f32) -> Vec3 {
        at(x - self.axle, y, z)
    }

    /// The skin at the side, `out` proud of it.
    pub fn side(&self, x: f32, z: f32, out: f32) -> Vec3 {
        let p = self.hull.side(x - self.axle, z);
        p + self.hull.out(p) * out
    }

    /// The skin of the nose; `y` may be on either side.
    pub fn nose(&self, y: f32, z: f32, out: f32) -> Vec3 {
        self.end(y, z, out, false)
    }

    pub fn tail(&self, y: f32, z: f32, out: f32) -> Vec3 {
        self.end(y, z, out, true)
    }

    fn end(&self, y: f32, z: f32, out: f32, tail: bool) -> Vec3 {
        let p = self.hull.end(y.abs(), z, tail);
        let p = p + self.hull.out(p) * out;
        if y < 0.0 { Vec3::new(-p.x, p.y, p.z) } else { p }
    }

    /// How far out the inside of the wall is.
    pub fn wall(&self, x: f32, z: f32, deep: f32) -> f32 {
        self.hull.side(x - self.axle, z).x - deep
    }

    /// The skin seen from above, `out` proud of it.
    pub fn top(&self, x: f32, y: f32, out: f32) -> Vec3 {
        let (mut a, mut b) = (0.62, self.hull.high + 0.45);
        for _ in 0..30 {
            let m = (a + b) * 0.5;
            if (self.hull.skin)(self.c(x, y.abs(), m)) < 0.0 { a = m } else { b = m }
        }
        let p = self.c(x, y, a);
        let n = self.hull.out(Vec3::new(p.x.abs(), p.y, p.z));
        p + Vec3::new(n.x * if y < 0.0 { -1.0 } else { 1.0 }, n.y, n.z) * out
    }

    pub fn hub(&self, rear: bool) -> Vec3 {
        let k = usize::from(rear);
        self.c([self.axle, self.rear][k], self.track[k] * 0.5, self.tyre.hub)
    }
}

// ---- lines to cut along ----

/// A rounded rectangle from its corners.
pub(crate) fn square(q: Vec2, lo: [f32; 2], hi: [f32; 2], round: f32) -> f32 {
    let (lo, hi) = (Vec2::from(lo), Vec2::from(hi));
    rounded(q - (lo + hi) * 0.5, (hi - lo) * 0.5, round)
}

pub(crate) fn poly(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let mut k = [Vec2::ZERO; 24];
    for (a, b) in k.iter_mut().zip(v) {
        *a = Vec2::from(*b);
    }
    polygon(q, &k[..v.len()], round)
}

// ---- what they are made of ----

pub(crate) fn mild() -> Matter { metal(1.8e8, 3.1e8, 0.78) }
pub(crate) fn hot() -> Matter { metal(3.0e8, 4.5e8, 0.50) }
pub(crate) fn plastic() -> Matter {
    Matter { density: 950.0, young: 1.5e9, poisson: 0.4, yield_curve: vec![[0.0, 2.2e7], [0.5, 3.4e7]], fail_strain: 0.8, ..metal(1.0, 1.0, 1.0) }
}

/// A folded edge everywhere but along the middle of the car.
pub(crate) fn fold(m: Mesh, r: f32, deep: f32) -> Mesh {
    m.hem(r, deep, |p| p.x.abs() > 1e-4)
}

// ---- the welded shell ----

/// Where the bones of a shell are. Places on the flank are (x, z); the wall says how far out.
pub(crate) struct Frame<'a> {
    /// Front rails: where they start, how far from the middle, how high.
    pub rail: [f32; 3],
    /// Half their width and height, and their gauge in millimetres.
    pub box_: [f32; 3],
    /// Foot of the bulkhead, and the box under the windscreen (x, z).
    pub fire: f32,
    pub cowl: [f32; 2],
    pub floor: f32,
    /// Sills: from, to, how far out, how high.
    pub sill: [f32; 4],
    /// Where the floor steps up, the height it steps to, and where it ends.
    pub kick: f32,
    pub bed: f32,
    pub end: f32,
    /// A round well for the spare wheel: x, radius and depth.
    pub well: [f32; 3],
    /// Height and half width of the tunnel, and how much higher it stands at its front, where a
    /// gearbox behind a lengthways engine has to pass under.
    pub tunnel: [f32; 3],
    /// The two members the front seats stand on.
    pub seats: [f32; 2],
    /// Top of a front leg.
    pub tower: [f32; 3],
    /// The frame round the radiator: x, lower and upper edge, half its width.
    pub brace: [f32; 4],
    pub hinge: &'a [[f32; 2]],
    pub centre: &'a [[f32; 2]],
    pub back: &'a [[f32; 2]],
    pub pillar: &'a [[f32; 2]],
    pub gutter: &'a [[f32; 2]],
    /// Bows under the roof, front to rear, and half the width of the roof there.
    pub bows: &'a [f32],
    pub bow_wide: f32,
    /// Radii of the wheelhouses.
    pub arch: [f32; 2],
    /// Weight of the lot against one of middling size.
    pub heavy: f32,
}

fn post(k: Vec<Vec3>, w: f32, d: f32) -> Mesh {
    Mesh::sweep(&path(&k, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
}

/// Height of the floor pan.
pub(crate) fn pan(f: &Frame, x: f32, y: f32) -> f32 {
    let hump = (f.tunnel[0] + f.tunnel[2] * ease(f.fire + 0.600, f.fire + 0.100, x)) * ease(f.tunnel[1] + 0.045, f.tunnel[1] - 0.030, y.abs()) * ease(f.kick, f.kick - 0.25, x);
    f.floor + hump + 0.150 * ease(f.fire + 0.260, f.fire + 0.030, x) + (f.bed - f.floor) * ease(f.kick - 0.150, f.kick, x)
}

pub(crate) fn shell(b: &mut Bench, o: &Body, f: &Frame) {
    let (mild, hot) = (mild(), hot());
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    let kg = f.heavy;
    let [rx, ry, rz] = f.rail;
    let wide = f.sill[2] - 0.030;
    b.stage = 0;
    // a small kink starts the rails folding where they should
    let knee = f.fire - 0.260;
    b.sheet("front rail ~", beam(&[c(rx, ry, rz), c(rx + (knee - rx) * 0.40, ry + 0.012, rz), c(rx + (knee - rx) * 0.75, ry - 0.006, rz), c(knee + 0.10, ry, rz - 0.004)], f.box_[0], f.box_[1]), Finish::Under, f.box_[2], 11.0 * kg, &hot);
    // where the rail dives under the floor it is doubled, or it would fold there first
    let low = f.floor - 0.006;
    b.sheet("rail foot ~", beam(&[c(knee, ry, rz - 0.002), c(knee + 0.10, ry - 0.002, rz - 0.012), c(f.fire + 0.040, ry - 0.016, rz + (low - rz) * 0.42), c(f.fire + 0.220, ry - 0.040, low + 0.020), c((f.fire + 0.640).max(f.seats[0] + 0.020), ry - 0.070, low)], f.box_[0] + 0.005, f.box_[1] + 0.005), Finish::Under, f.box_[2] + 0.8, 13.0 * kg, &hot);
    let [s0, s1, sy, sz] = f.sill;
    b.sheet("sill ~", beam(&[c(s0, sy, sz), c((s0 + s1) * 0.5, sy, sz), c(s1, sy, sz)], 0.034, 0.062), Finish::Under, 1.5, 6.2 * (s1 - s0) * kg.max(1.0), &hot);
    let q = (o.track[1] * 0.5 - o.tyre.wide * 0.5 - 0.095).min(0.560);
    b.sheet("rear rail ~", beam(&[c(f.kick - 0.420, q, f.floor + 0.010), c(f.kick - 0.200, q, f.floor + 0.050), c(f.kick, q, f.bed - 0.060), c(o.rear, q, f.bed - 0.048), c(f.end - 0.010, q, f.bed - 0.050)], 0.036, 0.046), Finish::Under, 1.6, 11.5 * kg, &hot);
    b.sheet("rear crossmember", beam(&[c(f.kick + 0.010, -q, f.bed - 0.050), c(f.kick + 0.010, 0.0, f.bed - 0.050), c(f.kick + 0.010, q, f.bed - 0.050)], 0.032, 0.032), Finish::Under, 1.4, 5.0 * kg, &hot);
    let ribs = |y: f32| 0.004 * ((y * 30.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(f.tunnel[1] + 0.05, f.tunnel[1] + 0.09, y.abs()) * ease(wide - 0.02, wide - 0.06, y.abs());
    let split = (f.seats[1] + 0.180).min(f.kick - 0.200);
    let sheet = |a: f32, z: f32, half: f32| Mesh::grid(((z - a) / 0.021) as usize, 80, move |s, t| {
        let (x, y) = (a + (z - a) * s, half * (t * 2.0 - 1.0));
        let well = f.well[2] * ease(f.well[1] + 0.035, f.well[1], Vec2::new(x - f.well[0], y).length());
        c(x, y, pan(f, x, y) - well + ribs(y) * ease(0.0, 0.12, s) * ease(1.0, 0.9, s))
    });
    b.sheet("front floor", sheet(f.fire + 0.035, split + 0.012, wide), Finish::Under, 0.8, 21.0 * kg, &mild);
    b.sheet("rear floor", sheet(split, f.kick + 0.020, wide), Finish::Under, 0.8, 13.0 * kg, &mild);
    let inner = o.track[1] * 0.5 - o.tyre.wide * 0.5 - 0.045;
    b.sheet("boot floor", sheet(f.kick + 0.005, f.end, inner), Finish::Under, 0.8, 11.0 * (f.end - f.kick) * kg, &mild);
    for (i, x) in f.seats.into_iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), Mesh::grid(60, 6, |s, t| {
            let y = (wide - 0.010) * (s * 2.0 - 1.0);
            c(x + 0.05 * (t * 2.0 - 1.0), y, pan(f, x, y) + 0.002 + 0.050 * ease(0.0, 0.2, t) * ease(1.0, 0.8, t))
        }), Finish::Under, 1.2, 4.3 * kg, &hot);
    }

    b.stage = 1;
    let [kx, kz] = f.cowl;
    let foot = f.floor + 0.146;
    let over = f.floor + 0.190 + f.tunnel[0] + f.tunnel[2];
    b.sheet("bulkhead", Mesh::grid(34, 70, |s, t| {
        let e = ease(0.0, 0.08, s) * ease(1.0, 0.92, s);
        let z = foot + (kz - 0.010 - foot) * s;
        let y = (wide - 0.012 - 0.050 * s) * (t * 2.0 - 1.0);
        c(f.fire + (kx - 0.050 - f.fire) * s + 0.006 * ((s * 32.0).sin() * 3.0).clamp(-1.0, 1.0) * e, y, z)
    }).drop(|p| if f.tunnel[2] > 0.0 { rounded(Vec2::new(p.x, p.y - f.floor), Vec2::new(f.tunnel[1] + 0.020, over - 0.030 - f.floor), 0.10) } else { 1.0 }), Finish::Under, 1.3, 15.0 * kg, &mild);
    // it steps over the gearbox where there is one
    let step = |y: f32, z: f32| c(f.fire + 0.045, y, z);
    let line = if f.tunnel[2] > 0.0 { let h = f.tunnel[1] + 0.055; vec![step(0.02 - wide, foot), step(-h - 0.05, foot), step(-h, foot + 0.06), step(0.05 - h, over), step(h - 0.05, over), step(h, foot + 0.06), step(h + 0.05, foot), step(wide - 0.02, foot)] } else { vec![step(0.02 - wide, foot), step(0.0, foot + 0.02), step(wide - 0.02, foot)] };
    b.sheet("bulkhead crossmember", beam(&line, 0.030, 0.038), Finish::Under, 1.4, 5.3 * kg, &hot);
    // from the ends of the bulkhead back to the posts the front doors hang on
    let hinge = f.hinge[1][0];
    b.sheet("kick panel ~", Mesh::grid(20, 26, |s, t| {
        let (x, z) = (f.fire + 0.012 + (hinge - f.fire) * s, foot - 0.030 + (kz - 0.030 - foot) * t);
        let y = wide - 0.016 - 0.050 * t;
        c(x + (kx - 0.050 - f.fire) * t * (1.0 - s), y + (o.wall(hinge, z.max(f.hinge[0][1]), 0.085) - y) * ease(0.0, 1.0, s), z)
    }), Finish::Under, 1.1, 3.2 * kg, &hot);
    let kw = o.wall(kx + 0.07, kz - 0.02, 0.075);
    b.sheet("scuttle box", beam(&[c(kx + 0.080, -kw, kz - 0.045), c(kx + 0.022, -kw * 0.6, kz - 0.008), c(kx, 0.0, kz), c(kx + 0.022, kw * 0.6, kz - 0.008), c(kx + 0.080, kw, kz - 0.045)], 0.052, 0.032), Finish::Under, 1.0, 8.0 * kg, &mild);
    b.sheet("tail wall", Mesh::grid(18, 70, |s, t| {
        let y = o.wall(f.end - 0.050, f.bed + 0.100, 0.070) * (t * 2.0 - 1.0);
        let z = f.bed - 0.060 + 0.260 * s;
        let p = o.tail(y, z, -0.030);
        Vec3::new(p.x, z, p.z.max(c(f.end + 0.035, 0.0, 0.0).z))
    }), Finish::Under, 0.9, 5.5 * kg, &mild);
    // on a car with round wings all this has to duck under them
    let duck = |x: f32, y: f32, z: f32| c(x, y, z.min(o.top(x, y + 0.026, 0.0).y - 0.065));
    // towers the front legs push up into, with the aprons either side
    let [tx, ty, tz] = f.tower;
    let from = f.brace[0] - 0.005;
    b.sheet("apron ~", Mesh::grid(66, 34, |s, t| {
        let x = from + (f.fire + 0.005 - from) * s;
        let near = ease(0.215, 0.120, (x - tx).abs());
        let top = tz - 0.040;
        let base = rz + f.box_[1] * 0.4;
        let (y, z) = if t < 0.62 { let k = t / 0.62; (ry + 0.030 + 0.050 * k + (ty - ry - 0.095) * near * ease(0.2, 0.7, k), base + (top - base) * k) } else { let k = (t - 0.62) / 0.38; let y0 = ry + 0.080 + (ty - ry - 0.095) * near; (y0 + (ty + 0.140 - y0) * k, top + 0.045 * near * (1.0 - k) + 0.020 * k) };
        duck(x, y, z)
    }), Finish::Under, 1.4, 8.8 * kg, &hot);
    let shoulder = |x: f32| (o.wall(x, tz - 0.08, 0.075)).min(ty + 0.165);
    b.sheet("upper rail ~", beam(&[duck(from + 0.02, shoulder(from + 0.10) - 0.020, tz - 0.075), duck(tx - 0.20, shoulder(tx - 0.2), tz - 0.035), c(tx + 0.10, shoulder(tx + 0.1), tz - 0.022), c(f.hinge[1][0] - 0.010, o.wall(f.hinge[1][0], tz - 0.05, 0.070), tz - 0.030)], 0.026, 0.028), Finish::Under, 1.5, 4.2 * kg, &hot);
    let [bx, b0, b1, bw] = f.brace;
    let frame = Mesh::grid(26, 80, |s, t| c(bx, bw * (t * 2.0 - 1.0), b0 + (b1 - b0) * s)).drop(|p| rounded(Vec2::new(p.x, p.y - (b0 + b1) * 0.5), Vec2::new(bw * 0.56, (b1 - b0) * 0.5 - 0.050), 0.02));
    b.sheet("radiator support", frame.hem(0.004, 0.028, move |p| p.x.abs() < bw - 0.01), Finish::Under, 1.1, 7.0 * kg, &mild);

    // posts and rails of the cabin
    let line = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| c(p[0], o.wall(p[0], p[1], deep), p[1])).collect::<Vec<_>>();
    b.sheet("hinge post ~", post(line(f.hinge, 0.062), 0.030, 0.040), Finish::Under, 1.6, 6.8 * kg, &hot);
    if !f.centre.is_empty() {
        b.sheet("centre post ~", post(line(f.centre, 0.052), 0.022, 0.038), Finish::Under, 1.7, 7.2 * kg, &hot);
    }
    b.sheet("rear post ~", post(line(f.back, 0.055), 0.022, 0.038), Finish::Under, 1.1, 6.0 * kg, &hot);
    b.sheet("screen pillar ~", post(line(f.pillar, 0.045), 0.017, 0.022), Finish::Under, 1.6, 3.6 * kg, &hot);
    if !f.gutter.is_empty() {
        b.sheet("roof rail ~", post(line(f.gutter, 0.045), 0.020, 0.018), Finish::Under, 1.3, 4.4 * kg, &hot);
    }
    let last = f.bows.len() - 1;
    for (i, &x) in f.bows.iter().enumerate() {
        let w = if i == 0 || i == last { 0.040 } else { 0.028 };
        let bow = Mesh::grid(8, 56, |s, t| {
            let y = f.bow_wide * (t * 2.0 - 1.0);
            let p = o.top(x + w * (s * 2.0 - 1.0), y, 0.0);
            p - Vec3::Y * (0.010 + 0.018 * (s * PI).sin())
        });
        let n = if i == 0 { "screen header".into() } else if i == last { "rear header".into() } else { format!("roof bow {i}") };
        b.sheet(&n, bow, Finish::Under, 0.9, 2.0, &mild);
    }
    let tub = |x: f32, half: f32, y: f32, hub: f32, gap: f32, shut: bool| Mesh::grid(48, 26, move |s, t| {
        let w = PI * (s * 1.04 - 0.02);
        let (k, n) = (w.cos(), w.sin().max(-0.05));
        let (px, pz) = (x - half * k, hub + half * n);
        let out = o.wall(px, pz.max(o.hull.low + 0.06), gap);
        let e = if shut { t / 0.65 } else { t };
        if e <= 1.0 { c(px, out + (y - out) * e, pz) } else { let d = (t - 0.65) / 0.35; c(x + (px - x) * (1.0 - 0.6 * d), y - 0.002, pz - (pz - hub) * 0.8 * d) }
    });
    b.sheet("rear wheelhouse ~", tub(o.rear, f.arch[1], inner - 0.010, o.tyre.hub, 0.016, true), Finish::Under, 0.9, 5.8 * kg, &mild);
    b.stage = 7;
    b.sheet("wheel arch liner ~", tub(o.axle, f.arch[0], o.track[0] * 0.5 - o.tyre.wide * 0.5 - 0.055, o.tyre.hub, 0.014, false), Finish::Black, 1.5, 1.2, &plastic());
}

/// Whether any two corners of two parts are within `reach` of each other.
fn close(a: &Mesh, b: &Mesh, reach: f32) -> bool {
    let cell = |p: Vec3| (p / reach).floor().as_ivec3();
    let mut there: HashMap<IVec3, Vec<Vec3>> = HashMap::new();
    for p in &a.points {
        there.entry(cell(*p)).or_default().push(*p);
    }
    b.points.iter().any(|p| {
        let k = cell(*p);
        (0..27).any(|i| there.get(&(k + IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1))).is_some_and(|l| l.iter().any(|q| q.distance_squared(*p) < reach * reach)))
    })
}

/// A bumper: a steel beam bolted to both rails (or the tail wall) with foam on its face. `k` is
/// the right half of its line, from the middle outward; `ahead` is how far the foam stands off it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bumper(b: &mut Bench, o: &Body, end: &str, k: [[f32; 2]; 3], z: f32, half: [f32; 2], mm: f32, ahead: f32, on: &str, bolts: [f32; 2]) {
    let line = |d: f32, w: f32| [(2usize, -1.0f32), (1, -1.0), (0, 0.0), (1, 1.0), (2, 1.0)].iter().map(|(i, s)| o.c(k[*i][0] + d, k[*i][1] * s * w, z)).collect::<Vec<_>>();
    let n = format!("{end} bumper beam");
    b.sheet(&n, beam(&line(0.0, 1.0), half[0], half[1]), Finish::Under, mm, 3.8 * mm, &hot());
    for d in [-0.025f32, 0.025] {
        b.bolt(&n, on, o.c(bolts[0], bolts[1], z + d), 22.0);
    }
    if ahead != 0.0 {
        let foam = Matter { density: 60.0, young: 2.0e7, yield_curve: vec![[0.0, 4.0e5], [0.8, 9.0e5]], ..plastic() };
        let n2 = format!("{end} bumper foam");
        b.sheet(&n2, beam(&line(ahead, 0.86), 0.018, half[1] * 0.92), Finish::White, 12.0, 0.8, &foam);
        b.weld(&n2, &n, 0.06, 0.12, 0.6);
        b.weld(&format!("{end} bumper cover"), &n2, 0.09, 0.15, 0.8);
    }
}

/// How the shell holds together, and to the panels every such car has: welds wherever two of
/// these meet, two rows of spots to a flange. Bodies differ, so a pair that doesn't meet on this one is passed over.
pub(crate) fn seams(b: &mut Bench) {
    let list = [
        ("front rail ~", "rail foot ~", 0.03, 16.0), ("rail foot ~", "front floor", 0.10, 11.0), ("rail foot ~", "bulkhead", 0.09, 11.0), ("rail foot ~", "bulkhead crossmember", 0.08, 14.0), ("bulkhead crossmember", "bulkhead", 0.05, 8.0), ("bulkhead crossmember", "front floor", 0.07, 8.0), ("bulkhead crossmember", "hinge post ~", 0.11, 10.0), ("front floor", "bulkhead", 0.05, 8.0),
        ("sill ~", "front floor", 0.07, 9.0), ("sill ~", "rear floor", 0.07, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 1", "sill ~", 0.07, 8.0), ("floor crossmember 2", "sill ~", 0.07, 8.0), ("floor crossmember 1", "rail foot ~", 0.09, 10.0),
        ("rear rail ~", "rear floor", 0.09, 9.0), ("rear rail ~", "boot floor", 0.09, 9.0), ("rear crossmember", "rear rail ~", 0.07, 10.0), ("rear crossmember", "rear floor", 0.05, 8.0), ("rear crossmember", "boot floor", 0.05, 8.0), ("boot floor", "rear floor", 0.05, 7.0),
        ("rear seat wall", "boot floor", 0.10, 7.0), ("rear seat wall", "parcel shelf", 0.04, 6.0), ("rear seat wall", "rear wheelhouse ~", 0.12, 6.0), ("tail wall", "boot floor", 0.07, 7.0), ("tail wall", "rear rail ~", 0.09, 10.0), ("tail wall", "tail panel", 0.09, 7.0), ("tail wall", "body side ~", 0.16, 7.0),
        ("scuttle box", "bulkhead", 0.07, 8.0), ("scuttle box", "hinge post ~", 0.10, 10.0), ("hinge post ~", "sill ~", 0.08, 11.0), ("hinge post ~", "bulkhead", 0.17, 9.0), ("hinge post ~", "body side ~", 0.09, 7.0), ("sill ~", "body side ~", 0.08, 7.0), ("sill ~", "rear rail ~", 0.22, 9.0),
        ("centre post ~", "sill ~", 0.08, 11.0), ("centre post ~", "roof rail ~", 0.06, 9.0), ("centre post ~", "body side ~", 0.08, 7.0), ("rear post ~", "sill ~", 0.12, 10.0), ("rear post ~", "roof rail ~", 0.08, 9.0), ("rear post ~", "body side ~", 0.09, 7.0), ("rear post ~", "roof", 0.08, 7.0), ("rear post ~", "parcel shelf", 0.12, 7.0), ("rear post ~", "rear wheelhouse ~", 0.12, 7.0),
        ("kick panel ~", "bulkhead", 0.07, 8.0), ("kick panel ~", "hinge post ~", 0.08, 9.0), ("kick panel ~", "front floor", 0.09, 7.0), ("kick panel ~", "scuttle box", 0.09, 8.0), ("kick panel ~", "bulkhead crossmember", 0.08, 9.0), ("kick panel ~", "apron ~", 0.10, 8.0), ("kick panel ~", "upper rail ~", 0.09, 8.0),
        ("screen pillar ~", "hinge post ~", 0.09, 10.0), ("screen pillar ~", "scuttle box", 0.14, 8.0), ("screen pillar ~", "body side ~", 0.07, 7.0), ("screen pillar ~", "roof rail ~", 0.06, 9.0), ("screen pillar ~", "screen header", 0.11, 8.0), ("roof rail ~", "roof", 0.07, 7.0), ("roof rail ~", "body side ~", 0.06, 7.0), ("roof rail ~", "screen header", 0.10, 7.0), ("roof rail ~", "roof bow 1", 0.10, 7.0), ("roof rail ~", "roof bow 2", 0.10, 7.0), ("roof rail ~", "roof bow 3", 0.10, 7.0), ("roof rail ~", "rear header", 0.12, 7.0),
        ("screen header", "roof", 0.04, 6.0), ("rear header", "roof", 0.04, 6.0), ("roof bow 1", "roof", 0.04, 3.0), ("roof bow 2", "roof", 0.04, 3.0), ("roof bow 3", "roof", 0.04, 3.0), ("body side ~", "roof", 0.05, 7.0), ("body side ~", "tail panel", 0.05, 7.0), ("body side ~", "rear wheelhouse ~", 0.05, 7.0), ("tail panel", "parcel shelf", 0.09, 7.0), ("rear wheelhouse ~", "boot floor", 0.10, 7.0), ("rear wheelhouse ~", "rear rail ~", 0.12, 7.0),
        ("apron ~", "front rail ~", 0.09, 9.0), ("apron ~", "upper rail ~", 0.07, 8.0), ("apron ~", "bulkhead", 0.07, 7.0), ("upper rail ~", "hinge post ~", 0.10, 10.0), ("radiator support", "apron ~", 0.07, 7.0), ("radiator support", "upper rail ~", 0.13, 8.0), ("radiator support", "front rail ~", 0.07, 8.0),
        ("front wing ~", "upper rail ~", 0.10, 3.0), ("wheel arch liner ~", "front wing ~", 0.05, 0.4),
    ];
    for (x, y, reach, kn) in list {
        let find = |n: &str| { let n = n.replace('~', "left"); b.parts.iter().find(|p| p.name == n) };
        if let (Some(p), Some(q)) = (find(x), find(y)) && close(&p.mesh, &q.mesh, 0.75 * reach) {
            b.weld(x, y, reach, 0.045, kn * 1.8);
        }
    }
}

/// Cars of today are pressed from much stronger steel and glued as well as welded. This makes the
/// steel in the bones of a finished shell `steel` times as strong, and all that joins them `join`
/// times; gauge and weight stay.
pub(crate) fn stiffen(b: &mut Bench, steel: f32, join: f32) {
    const BONES: [&str; 14] = ["front rail", "rail foot", "apron", "upper rail", "bulkhead", "bulkhead crossmember", "kick panel", "hinge post", "sill", "front floor", "rear floor", "floor crossmember 1", "floor crossmember 2", "scuttle box"];
    let bone = |n: &str| BONES.contains(&n.trim_end_matches(" left").trim_end_matches(" right"));
    for p in b.parts.iter_mut().filter(|p| bone(&p.name)) {
        if let Role::Sheet(of) = &mut p.role {
            of.yield_curve.iter_mut().for_each(|y| y[1] *= steel);
        }
    }
    for f in &mut b.fixes {
        let (crate::rig::Fix::Seam { a, b, strength, .. } | crate::rig::Fix::Pin { a, b, strength, .. }) = f;
        if bone(a) || bone(b) {
            *strength *= join;
        }
    }
}

// ---- engines ----

/// How a row of four sits: the middle of its crank, and whether it lies across the car (belts to
/// the right, gearbox to the left) or along it (belts ahead, gearbox behind).
#[derive(Clone, Copy)]
pub(crate) struct Four {
    pub at: Vec3,
    pub across: bool,
    pub lean: f32,
    /// Its size against a two-litre's.
    pub size: f32,
    pub cover: Finish,
    pub iron: bool,
}

impl Four {
    /// From the engine's own frame: out to the inlet side, up, and toward the belts.
    fn turn(&self) -> Quat {
        let lean = Quat::from_rotation_z(-self.lean);
        if self.across { Quat::from_rotation_y(-PI * 0.5) * lean } else { lean }
    }

    pub fn p(&self, side: f32, up: f32, along: f32) -> Vec3 {
        self.at + self.turn() * (Vec3::new(side, up, along) * self.size)
    }

    fn set(&self, m: Mesh) -> Mesh {
        let q = self.turn();
        m.map(|p| self.at + q * (p * self.size))
    }
}

/// Block, head and everything bolted to them, as the lump "engine"; about 150 kg.
pub(crate) fn four(b: &mut Bench, e: Four) {
    let v = Vec3::new;
    let body = if e.iron { Finish::Iron } else { Finish::Alloy };
    let mut block = boxed(v(0.0, 0.095, 0.0), [0.082, 0.135, 0.215], 0.018);
    for i in 0..5 {
        // ribs and core plugs down both sides
        let z = -0.180 + 0.090 * i as f32;
        block.add(&boxed(v(0.0, 0.095, z), [0.089, 0.110, 0.005], 0.003));
        if i < 4 {
            block.add(&turned(v(-0.078, 0.120, z + 0.045), -Vec3::X, &[[0.0, 0.020], [0.006, 0.019], [0.006, 0.015], [0.003, 0.0]], 24));
        }
    }
    b.lump("engine block", e.set(block), body, if e.iron { 74.0 } else { 58.0 }, "engine");
    b.lump("oil sump", e.set(boxed(v(0.0, -0.085, 0.015), [0.095, 0.055, 0.195], 0.030).with(&turned(v(0.04, -0.128, -0.10), -Vec3::Y, &[[0.0, 0.012], [0.012, 0.012], [0.014, 0.0]], 6))), Finish::Black, 8.0, "engine");
    b.lump("cylinder head", e.set(boxed(v(0.0, 0.283, 0.0), [0.088, 0.052, 0.222], 0.010).with(&boxed(v(0.0, 0.330, 0.0), [0.080, 0.012, 0.216], 0.006))), Finish::Alloy, 15.0, "engine");
    let cover = Mesh::grid(60, 34, |a, t| {
        let (p, w) = (a * 2.0 - 1.0, t * 2.0 - 1.0);
        let round = (1.0 - p.abs().powi(14)).max(0.0).powf(0.4) * (1.0 - w.abs().powi(8)).max(0.0).powf(0.4);
        let rib = 0.003 * ((w * 14.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.80, 0.70, w.abs()) * ease(0.92, 0.84, p.abs());
        v(0.078 * w, 0.334 + 0.052 * round + rib, 0.212 * p)
    }).flipped();
    b.lump("cam cover", e.set(cover.with(&turned(v(0.030, 0.380, 0.130), Vec3::Y, &[[0.0, 0.026], [0.012, 0.026], [0.018, 0.022], [0.020, 0.0]], 28))), e.cover, 2.6, "engine");
    let mut leads = Mesh::default();
    let (mut inlet, mut ex) = (Mesh::default(), Mesh::default());
    for i in 0..4 {
        let z = -0.142 + 0.094 * i as f32;
        inlet.add(&Mesh::tube(&path(&[v(0.080, 0.290, z), v(0.150, 0.315, z), v(0.215, 0.285, z * 0.94), v(0.225, 0.205, z * 0.90)], 0.01), 0.020, 16));
        ex.add(&Mesh::tube(&path(&[v(-0.080, 0.275, z), v(-0.130, 0.262, z), v(-0.158, 0.205, z * 0.80), v(-0.162, 0.130, z * 0.42)], 0.01), 0.0185, 16));
        leads.add(&turned(v(-0.012, 0.378, z), Vec3::Y, &[[0.0, 0.013], [0.014, 0.012], [0.018, 0.007], [0.018, 0.0]], 16));
        leads.add(&Mesh::tube(&path(&[v(-0.012, 0.390, z), v(-0.020, 0.408, z - 0.03), v(-0.030, 0.405, -0.150 - 0.012 * i as f32), v(-0.040, 0.360, -0.225)], 0.012), 0.0036, 8));
        for s in [-1.0f32, 1.0] {
            inlet.add(&turned(v(0.092, 0.290 + 0.027 * s, z + 0.024 * s), Vec3::X, &[[0.0, 0.007], [0.006, 0.007], [0.007, 0.0]], 6));
        }
    }
    inlet.add(&Mesh::sweep(&path(&[v(0.232, 0.190, -0.185), v(0.232, 0.190, 0.185)], 0.02), &ellipse(0.045, 0.040, 26), true, false, |_| Vec3::Y, bullet));
    ex.add(&Mesh::sweep(&path(&[v(-0.162, 0.150, 0.0), v(-0.160, 0.060, -0.010), v(-0.150, -0.060, -0.030)], 0.01), &ellipse(0.032, 0.032, 22), true, false, |_| Vec3::Z, |_| 1.0));
    b.lump("inlet manifold", e.set(inlet), Finish::Alloy, 6.0, "engine");
    b.lump("exhaust manifold", e.set(ex), Finish::Iron, 6.5, "engine");
    b.inner("plug leads", e.set(leads), Finish::Rubber, 0.6, "engine");
    b.inner("heat shield", e.set(Mesh::grid(14, 24, |s, t| v(-0.182 - 0.010 * (s * PI).sin(), 0.115 + 0.165 * s, -0.165 + 0.330 * t)).thick(0.0015)), Finish::Steel, 0.6, "engine");
    b.lump("throttle body", e.set(turned(v(0.232, 0.190, -0.200), -Vec3::Z, &[[0.0, 0.034], [0.030, 0.034], [0.030, 0.043], [0.042, 0.043], [0.042, 0.031], [0.060, 0.031], [0.060, 0.0]], 32).with(&boxed(v(0.272, 0.195, -0.235), [0.018, 0.026, 0.026], 0.006))), Finish::Alloy, 1.6, "engine");
    b.lump("alternator", e.set(turned(v(0.170, 0.075, 0.205), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.030], [0.022, 0.030], [0.026, 0.063], [0.060, 0.066], [0.120, 0.063], [0.138, 0.040], [0.138, 0.0]], 36)), Finish::Alloy, 5.5, "engine");
    b.lump("cooling compressor", e.set(turned(v(0.165, -0.070, 0.210), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.058], [0.030, 0.060], [0.032, 0.050], [0.150, 0.052], [0.170, 0.035], [0.170, 0.0]], 36)), Finish::Alloy, 6.0, "engine");
    b.lump("steering pump", e.set(turned(v(0.120, 0.245, 0.210), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.052], [0.020, 0.052], [0.022, 0.036], [0.090, 0.038], [0.094, 0.0]], 32)), Finish::Iron, 3.0, "engine");
    b.lump("oil filter", e.set(turned(v(0.075, 0.010, -0.090), Vec3::new(0.9, -0.42, 0.0), &[[0.0, 0.0], [0.0, 0.036], [0.075, 0.037], [0.088, 0.032], [0.092, 0.0]], 32)), Finish::White, 0.7, "engine");
    b.lump("starter motor", e.set(turned(v(0.120, 0.020, -0.200), Vec3::Z, &[[0.0, 0.0], [0.0, 0.040], [0.030, 0.040], [0.034, 0.036], [0.135, 0.036], [0.140, 0.0]], 28).with(&turned(v(0.120, 0.068, -0.170), Vec3::Z, &[[0.0, 0.0], [0.0, 0.021], [0.075, 0.021], [0.080, 0.0]], 20))), Finish::Black, 4.0, "engine");
    let pulley = |x: f32, y: f32, r: f32| turned(v(x, y, 0.218), Vec3::Z, &[[0.0, 0.0], [0.0, r], [0.006, r + 0.004], [0.010, r - 0.003], [0.026, r - 0.003], [0.030, r + 0.004], [0.034, r], [0.034, r * 0.5], [0.026, r * 0.45], [0.026, 0.0]], 40);
    b.inner("pulleys", e.set(pulley(0.0, 0.0, 0.074).with(&pulley(0.170, 0.075, 0.030)).with(&pulley(0.165, -0.070, 0.056)).with(&pulley(0.120, 0.245, 0.050)).with(&pulley(0.0, 0.150, 0.050))), Finish::Black, 4.0, "engine");
    // one ribbed belt round them all
    let round = [(0.0f32, 0.0f32, 0.076f32, 3.35f32, 4.75f32), (0.165, -0.070, 0.058, 4.85, 6.55), (0.170, 0.075, 0.032, 6.00, 6.80), (0.120, 0.245, 0.052, 6.35, 8.70), (0.0, 0.150, 0.052, 8.60, 9.60)];
    let mut loop_ = vec![];
    for (x, y, r, a, z) in round {
        loop_.extend((0..=16).map(|i| { let w = a + (z - a) * i as f32 / 16.0; v(x + r * w.cos(), y + r * w.sin(), 0.236) }));
    }
    b.inner("belt", e.set(Mesh::sweep(&crate::kit::resample(&loop_, 200), &ellipse(0.0035, 0.011, 10), true, true, |_| Vec3::Z, |_| 1.0)), Finish::Rubber, 0.4, "engine");
    b.inner("belt cover", e.set(boxed(v(0.0, 0.255, 0.226), [0.085, 0.120, 0.016], 0.012)), Finish::Black, 0.7, "engine");
    b.inner("dipstick", e.set(Mesh::tube(&path(&[v(0.090, 0.020, 0.060), v(0.120, 0.180, 0.070), v(0.105, 0.360, 0.075)], 0.012), 0.0042, 8).with(&Mesh::tube(&(0..=20).map(|i| { let a = i as f32 / 20.0 * TAU; v(0.105 + 0.013 * a.sin(), 0.376 - 0.013 * a.cos(), 0.075) }).collect::<Vec<_>>(), 0.0035, 8))), Finish::Amber, 0.2, "engine");
}

/// A gearbox beside an engine lying across the car, with the shafts to the front wheels.
pub(crate) fn transaxle(b: &mut Bench, o: &Body, e: Four, kg: f32) {
    let q = e.p(0.0, 0.0, -0.220);
    b.lump("gearbox", turned(q - Vec3::Y * -0.010, Vec3::X, &[[0.0, 0.0], [0.0, 0.165], [0.045, 0.165], [0.085, 0.140], [0.200, 0.118], [0.285, 0.105], [0.300, 0.085], [0.302, 0.0]], 44).with(&blob(Vec3::new(0.110, 0.115, 0.120)).moved(q + Vec3::new(0.055, -0.060, -0.140))).with(&boxed(q + Vec3::new(0.150, 0.110, -0.010), [0.075, 0.035, 0.060], 0.02)), Finish::Alloy, kg, "engine");
    let hub = o.hub(false) - Vec3::X * 0.080;
    let diff = Vec3::new(0.0, (q.y - 0.060).min(o.tyre.hub + 0.03), hub.z - 0.006);
    let boot = |p: Vec3, d: Vec3| turned(p, d, &[[0.0, 0.0], [0.0, 0.046], [0.045, 0.046], [0.052, 0.040], [0.060, 0.043], [0.068, 0.034], [0.076, 0.037], [0.084, 0.027], [0.092, 0.029], [0.104, 0.017], [0.104, 0.0]], 28);
    let a = diff + Vec3::X * 0.215;
    b.inner("drive shaft ~", rod(a, hub, 0.013).with(&boot(a, hub - a)).with(&boot(hub, a - hub)), Finish::Black, 6.5, "engine");
    b.inner("gear linkage", Mesh::tube(&path(&[q + Vec3::new(0.150, 0.140, 0.0), q + Vec3::new(0.120, 0.165, -0.120), q + Vec3::new(0.020, 0.110, -0.260)], 0.012), 0.007, 10), Finish::Black, 1.2, "engine");
}

/// Radiator with its fans, hoses, battery, air box and the small tanks and boxes round an engine.
pub(crate) struct Bay {
    pub radiator: Vec3,
    pub half: [f32; 2],
    pub fans: usize,
    pub hoses: [Vec3; 2],
    pub battery: Vec3,
    pub air: Vec3,
    pub inlet: Vec3,
    pub booster: Vec3,
    pub washer: Vec3,
    pub coolant: Vec3,
    pub fuses: Vec3,
}

pub(crate) fn bay(b: &mut Bench, k: &Bay) {
    let m = k.radiator;
    let [w, h] = k.half;
    let mut fins = boxed(m, [w - 0.040, h, 0.012], 0.004);
    let n = (h * 2.0 / 0.0065) as usize;
    for i in 0..n {
        fins.add(&boxed(m + Vec3::Y * (0.0065 * (i as f32 + 0.5) - h), [w - 0.042, 0.0005, 0.016], 0.0002));
    }
    for s in [1.0f32, -1.0] {
        fins.add(&boxed(m + Vec3::X * (w - 0.022) * s, [0.022, h + 0.008, 0.021], 0.010));
    }
    b.caged("radiator", fins, boxed(m, [w, h, 0.015], 0.012), Finish::Black, 1.0, 11.0, &metal(1.0e8, 2.0e8, 0.4));
    let front = m + Vec3::Z * 0.034;
    b.rides("condenser", boxed(front, [w - 0.055, h - 0.015, 0.007], 0.003).with(&(0..18).fold(Mesh::default(), |g, i| g.with(&boxed(front + Vec3::Y * ((i as f32 + 0.5) / 9.0 - 1.0) * (h - 0.02), [w - 0.050, 0.0016, 0.010], 0.001)))), Finish::Alloy, 3.0, "radiator");
    let mut fans = Mesh::default();
    let r = (h - 0.015).min((w - 0.02) / k.fans as f32);
    for i in 0..k.fans {
        let m = m + Vec3::X * (2.0 * i as f32 + 1.0 - k.fans as f32) * w / k.fans as f32 - Vec3::Z * 0.030;
        fans.add(&turned(m, -Vec3::Z, &[[0.0, r], [0.035, r], [0.035, r - 0.009], [0.004, r - 0.009]], 48)).add(&turned(m - Vec3::Z * 0.004, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.048], [0.035, 0.043], [0.050, 0.0]], 28));
        for j in 0..7 {
            fans.add(&Mesh::grid(8, 5, |a, t| Vec3::new((t - 0.5) * 0.052, 0.044 + (r - 0.058) * a, (t - 0.5) * 0.022)).thick(0.002).turned(Quat::from_rotation_z(j as f32 * TAU / 7.0)).moved(m - Vec3::Z * 0.020));
        }
        for j in 0..3 {
            let d = Quat::from_rotation_z(j as f32 * TAU / 3.0 + 0.4) * Vec3::Y;
            fans.add(&rod(m - Vec3::Z * 0.036 + d * 0.04, m - Vec3::Z * 0.034 + d * (r - 0.004), 0.005));
        }
    }
    b.rides("cooling fans", fans, Finish::Black, 4.0, "radiator");
    let hose = |a: Vec3, z: Vec3| Mesh::tube(&path(&[a, a - Vec3::Z * 0.055, a.lerp(z, 0.55) - Vec3::Z * 0.02, z + Vec3::Z * 0.03, z], 0.01), 0.0175, 14);
    b.rides("top hose", hose(m + Vec3::new(w - 0.05, h - 0.03, -0.018), k.hoses[0]), Finish::Rubber, 0.8, "radiator");
    b.rides("bottom hose", hose(m + Vec3::new(-w + 0.05, -h + 0.03, -0.018), k.hoses[1]), Finish::Rubber, 0.8, "radiator");
    let q = k.battery;
    b.lump("battery", boxed(q, [0.085, 0.090, 0.115], 0.007), Finish::Black, 15.0, "battery");
    b.inner("battery top", boxed(q + Vec3::Y * 0.094, [0.080, 0.006, 0.110], 0.004).with(&[-0.075f32, 0.075].iter().fold(Mesh::default(), |g, z| g.with(&turned(q + Vec3::new(0.055, 0.098, *z), Vec3::Y, &[[0.0, 0.010], [0.018, 0.009], [0.019, 0.0]], 16)).with(&boxed(q + Vec3::new(0.055, 0.108, *z), [0.022, 0.006, 0.013], 0.003)))), Finish::Carpet, 0.8, "battery");
    b.lump("battery tray", boxed(q - Vec3::Y * 0.098, [0.095, 0.008, 0.125], 0.004).with(&boxed(q + Vec3::Y * 0.010, [0.090, 0.006, 0.120], 0.003)), Finish::Under, 1.2, "battery");
    let q = k.air;
    b.lump("air box", boxed(q - Vec3::Y * 0.040, [0.105, 0.055, 0.120], 0.022).with(&boxed(q + Vec3::Y * 0.050, [0.108, 0.032, 0.123], 0.025)), Finish::Black, 2.6, "air box");
    let side = (k.inlet.x - q.x).signum();
    let duct = path(&[q + Vec3::new(0.095 * side, 0.050, 0.0), q.lerp(k.inlet, 0.45) + Vec3::Y * 0.050, k.inlet], 0.006);
    let n = duct.len() as f32;
    b.inner("air duct", Mesh::sweep(&duct, &ellipse(0.034, 0.034, 24), true, false, |_| Vec3::Y, |t| 1.0 + 0.045 * (t * n * 0.9).sin()), Finish::Black, 0.8, "air box");
    let q = k.booster;
    b.lump("brake booster", turned(q, Vec3::Z, &[[0.0, 0.0], [0.0, 0.108], [0.04, 0.118], [0.05, 0.120], [0.056, 0.116], [0.10, 0.088], [0.115, 0.034], [0.120, 0.0]], 44), Finish::Black, 4.0, "brake booster");
    b.lump("master cylinder", turned(q + Vec3::Z * 0.110, Vec3::Z, &[[0.0, 0.0], [0.0, 0.022], [0.14, 0.022], [0.144, 0.0]], 24).with(&boxed(q + Vec3::new(0.0, 0.055, 0.180), [0.030, 0.026, 0.058], 0.010)).with(&turned(q + Vec3::new(0.0, 0.080, 0.205), Vec3::Y, &[[0.0, 0.024], [0.016, 0.024], [0.018, 0.0]], 24)), Finish::Alloy, 2.4, "brake booster");
    b.lump("washer tank", boxed(k.washer, [0.055, 0.085, 0.075], 0.02).with(&turned(k.washer + Vec3::Y * 0.080, Vec3::Y, &[[0.0, 0.020], [0.045, 0.020], [0.046, 0.026], [0.058, 0.026], [0.060, 0.0]], 24)), Finish::White, 3.4, "washer tank");
    b.lump("coolant bottle", boxed(k.coolant, [0.055, 0.060, 0.055], 0.025).with(&turned(k.coolant + Vec3::Y * 0.056, Vec3::Y, &[[0.0, 0.020], [0.020, 0.020], [0.021, 0.028], [0.036, 0.027], [0.038, 0.0]], 24)), Finish::White, 2.4, "coolant bottle");
    b.lump("fuse box", boxed(k.fuses, [0.050, 0.035, 0.095], 0.010).with(&boxed(k.fuses + Vec3::Y * 0.036, [0.044, 0.006, 0.088], 0.005)), Finish::Black, 1.4, "fuse box");
}

// ---- legs and axles ----

/// A disc and what grips it, on the outer end of a hub.
pub(crate) fn brake(b: &mut Bench, axle: &str, hub: Vec3, disc: f32, kg: f32, g: &str) {
    b.inner(&format!("{axle} brake disc ~"), turned(hub + Vec3::X * 0.004, Vec3::X, &[[0.0, 0.062], [0.0, disc], [0.008, disc], [0.008, disc - 0.01], [0.014, disc - 0.01], [0.014, disc], [0.022, disc], [0.022, 0.078], [0.050, 0.074], [0.050, 0.0]], 80), Finish::Steel, kg, g);
    b.inner(&format!("{axle} caliper ~"), boxed(hub + Vec3::new(0.012, 0.030, -disc + 0.026), [0.040, 0.062, 0.030], 0.012).with(&boxed(hub + Vec3::new(-0.018, 0.030, -disc + 0.012), [0.022, 0.046, 0.036], 0.014)), Finish::Iron, 3.2, g);
}

/// Damper and spring in one leg, from the hub up to `top`.
pub(crate) fn leg(b: &mut Bench, axle: &str, foot: Vec3, top: Vec3, coil_r: f32, g: &str) {
    b.lump(&format!("{axle} damper ~"), rod(foot, foot.lerp(top, 0.60), 0.0255).with(&rod(foot, top, 0.0100)), Finish::Black, 4.0, g);
    let (lo, hi) = (foot.lerp(top, 0.42), top - (top - foot).normalize() * 0.025);
    b.inner(&format!("{axle} spring ~"), coil(lo, hi, coil_r, 0.0068, 5.2), Finish::Black, 3.0, g);
    let up = (top - foot).normalize();
    b.inner(&format!("{axle} spring seats ~"), turned(lo - up * 0.008, up, &[[0.0, 0.026], [0.0, coil_r + 0.012], [0.004, coil_r + 0.016], [0.010, coil_r + 0.016]], 40).with(&turned(hi, up, &[[0.0, 0.0], [0.0, coil_r + 0.010], [0.010, coil_r + 0.004], [0.022, 0.032], [0.026, 0.0]], 40)), Finish::Black, 1.4, g);
    let l = foot.distance(top);
    let boots: Vec<[f32; 2]> = (0..=22).map(|i| [l * (0.60 + 0.28 * i as f32 / 22.0), if i % 2 == 0 { 0.026 } else { 0.033 }]).collect();
    b.inner(&format!("{axle} damper boot ~"), turned(foot, up, &boots, 26), Finish::Rubber, 0.3, g);
}

/// Front wheels on struts, with rack, bar and links; `mounts` is where the lower arms swing.
pub(crate) fn struts(b: &mut Bench, o: &Body, f: &Frame, mounts: [Vec3; 2], rack: Vec3, disc: f32) {
    let g = "front ~ corner";
    let hub = o.hub(false) - Vec3::X * 0.080;
    let ball = hub + Vec3::new(-0.025, -0.115, 0.0);
    b.lump("lower arm ~", rod(mounts[0], ball, 0.020).with(&rod(mounts[1], ball, 0.018)).with(&blob(Vec3::splat(0.026)).moved(ball)).with(&rod(mounts[0].lerp(ball, 0.45), mounts[1].lerp(ball, 0.45), 0.012)), Finish::Black, 5.0, g);
    b.inner("arm bushes ~", mounts.iter().fold(Mesh::default(), |m, p| m.with(&turned(*p - Vec3::Z * 0.022, Vec3::Z, &[[0.0, 0.0], [0.0, 0.030], [0.044, 0.030], [0.044, 0.0]], 24))), Finish::Rubber, 0.6, g);
    b.inner("front upright ~", Mesh::tube(&path(&[ball, hub - Vec3::X * 0.020, hub + Vec3::new(-0.055, 0.130, 0.0)], 0.01), 0.027, 16).with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.070, 0.038)), Finish::Iron, 7.0, g);
    let [tx, ty, tz] = f.tower;
    let top = o.c(tx, ty, tz - 0.030);
    leg(b, "front", hub + Vec3::new(-0.060, 0.060, 0.0), top, 0.066, g);
    b.bolt("front damper ~", "apron ~", top, 26.0);
    brake(b, "front", hub, disc, 6.5, g);
    let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
    let (end, tie) = (rack + Vec3::X * 0.340, hub + Vec3::new(-0.020, rack.y - hub.y, if rack.z < hub.z { -0.115 } else { 0.115 }));
    let gaiter = |s: f32| turned(Vec3::new(rack.x + s * 0.250, rack.y, rack.z), Vec3::X * s, &[[0.0, 0.026], [0.012, 0.034], [0.024, 0.026], [0.036, 0.033], [0.048, 0.024], [0.060, 0.030], [0.072, 0.020], [0.090, 0.012]], 24);
    b.lump("steering rack", rod(flip(end), end, 0.021).with(&gaiter(1.0)).with(&gaiter(-1.0)).with(&rod(end, tie, 0.0075)).with(&rod(flip(end), flip(tie), 0.0075)), Finish::Black, 8.0, "steering rack");
    let back = if rack.z < hub.z { -1.0 } else { 1.0 };
    let l = path(&[hub + Vec3::new(-0.110, -0.050, 0.020 * back), Vec3::new(0.500, rack.y - 0.040, hub.z + 0.210 * back), Vec3::new(0.380, rack.y - 0.040, hub.z + 0.250 * back), Vec3::new(0.0, rack.y - 0.040, hub.z + 0.250 * back)], 0.012);
    b.inner("anti-roll bar", Mesh::tube(&l, 0.011, 12).both(), Finish::Black, 4.5, "steering rack");
    b.inner("anti-roll links ~", rod(hub + Vec3::new(-0.110, -0.055, 0.020 * back), hub + Vec3::new(-0.085, 0.120, 0.020 * back), 0.006), Finish::Black, 0.4, g);
}

/// The frame under an engine that lies across: a hoop with a wide back bar.
pub(crate) fn cradle(b: &mut Bench, o: &Body, x: [f32; 2], z: f32, half: f32) {
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    b.stage = 3;
    b.sheet("engine cradle", beam(&[c(x[1], -half, z + 0.008), c(x[0] + 0.080, -half - 0.010, z), c(x[0], -half + 0.060, z), c(x[0], half - 0.060, z), c(x[0] + 0.080, half + 0.010, z), c(x[1], half, z + 0.008)], 0.030, 0.030).with(&beam(&[c(x[1] - 0.010, -half, z + 0.008), c(x[1] - 0.010, 0.0, z), c(x[1] - 0.010, half, z + 0.008)], 0.046, 0.026)).weld(1e-5), Finish::Black, 2.3, 21.0, &hot());
    b.bolt("engine cradle", "front rail ~", c(x[0] + 0.080, half + 0.020, z + 0.030), 24.0);
    b.bolt("engine cradle", "rail foot ~", c(x[1], half + 0.020, z + 0.030), 26.0);
    b.bolt("steering rack", "engine cradle", c(x[1] - 0.03, 0.280, z + 0.04), 14.0);
    b.bolt("lower arm ~", "engine cradle", c(o.axle - 0.02, half, z), 26.0);
    b.bolt("lower arm ~", "engine cradle", c(o.axle + 0.20, half, z), 26.0);
}

/// Engine and gearbox lying across on the cradle and both rails.
pub(crate) fn mounts(b: &mut Bench, o: &Body, f: &Frame, e: Four, x: f32, z: f32) {
    let [_, ry, rz] = f.rail;
    let top = rz + f.box_[1];
    let y = [ry - f.box_[0] - 0.02, -(ry - f.box_[0] - 0.02)];
    for (n, a, s) in [("gearbox mount", e.p(0.0, 0.100, -0.360), 0), ("engine mount", e.p(0.0, 0.100, 0.200), 1)] {
        let to = Vec3::new(y[s], top - 0.020, a.z);
        b.inner(n, boxed(a.lerp(to, 0.5), [(a.x - to.x).abs() * 0.5 + 0.02, 0.022, 0.040], 0.012).with(&turned(to - Vec3::Y * 0.03, Vec3::Y, &[[0.0, 0.0], [0.0, 0.042], [0.060, 0.038], [0.066, 0.0]], 28)), Finish::Black, 2.0, "engine");
    }
    b.bolt_once("oil sump", "engine cradle", e.p(0.09, -0.10, 0.08), 16.0);
    b.bolt_once("gearbox", "engine cradle", o.c(x - 0.04, 0.14, z + 0.05), 18.0);
    b.bolt_once("gearbox", "front rail left", Vec3::new(y[0], rz + 0.05, e.at.z), 20.0);
    b.bolt_once("engine block", "front rail right", Vec3::new(y[1], rz + 0.05, e.at.z), 20.0);
}

/// Rear wheels joined by a beam that twists, on two trailing arms.
pub(crate) fn twist_beam(b: &mut Bench, o: &Body, top: Vec3, disc: f32) {
    let g = "rear axle";
    let hub = o.hub(true) - Vec3::X * 0.080;
    let pivot = Vec3::new(hub.x - 0.130, o.tyre.hub + 0.020, hub.z + 0.400);
    let mid = Vec3::new(hub.x - 0.120, o.tyre.hub + 0.010, hub.z + 0.200);
    b.lump("trailing arm ~", Mesh::sweep(&path(&[pivot, mid, hub - Vec3::X * 0.050], 0.02), &ellipse(0.030, 0.038, 18), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(pivot - Vec3::X * 0.030, Vec3::X, &[[0.0, 0.0], [0.0, 0.036], [0.060, 0.036], [0.060, 0.0]], 28)).with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.050, 0.032)), Finish::Black, 8.0, g);
    let open: Vec<Vec2> = [[-0.045, -0.030], [0.0, 0.034], [0.045, -0.030], [0.040, -0.036], [0.0, 0.026], [-0.040, -0.036]].map(Vec2::from).to_vec();
    b.lump("twist beam", Mesh::sweep(&path(&[Vec3::new(-mid.x, mid.y, mid.z), Vec3::new(0.0, mid.y + 0.010, mid.z + 0.010), mid], 0.03), &open, true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 13.0, g);
    leg(b, "rear", hub + Vec3::new(-0.085, -0.030, -0.045), top, 0.055, g);
    brake(b, "rear", hub, disc, 4.0, g);
    b.inner("hand brake cable ~", Mesh::tube(&path(&[hub + Vec3::new(-0.03, 0.02, 0.10), mid + Vec3::new(-0.04, 0.045, 0.02), pivot + Vec3::new(-0.10, 0.02, 0.05)], 0.02), 0.005, 8), Finish::Rubber, 0.4, g);
    b.bolt("trailing arm ~", "rear rail ~", pivot, 26.0);
    b.bolt("rear damper ~", "rear wheelhouse ~", top, 22.0);
}

/// Each rear wheel on its own: a trailing arm and three links from a crossbeam, with a leg.
pub(crate) fn rear_links(b: &mut Bench, o: &Body, f: &Frame, top: Vec3, disc: f32) {
    let g = "rear ~ corner";
    let hub = o.hub(true) - Vec3::X * 0.080;
    let (bx, bz) = (o.rear + 0.060, o.tyre.hub + 0.010);
    b.sheet("rear cradle", beam(&[o.c(bx, -0.460, bz), o.c(bx, 0.0, bz - 0.010), o.c(bx, 0.460, bz)], 0.042, 0.028), Finish::Black, 2.2, 11.0, &hot());
    b.bolt("rear cradle", "rear rail ~", o.c(bx, 0.450, bz + 0.05), 24.0);
    let lo = hub + Vec3::new(-0.030, -0.110, -0.020);
    b.lump("rear lower link ~", Mesh::sweep(&path(&[o.c(bx, 0.300, bz - 0.050), lo], 0.02), &ellipse(0.034, 0.014, 18), true, false, |_| Vec3::Y, |_| 1.0).with(&blob(Vec3::splat(0.024)).moved(lo)), Finish::Black, 3.0, g);
    b.inner("rear upper link ~", rod(o.c(bx - 0.03, 0.330, bz + 0.090), hub + Vec3::new(-0.045, 0.120, 0.0), 0.014), Finish::Black, 1.4, g);
    b.inner("rear toe link ~", rod(o.c(bx + 0.080, 0.300, bz - 0.030), hub + Vec3::new(-0.030, -0.020, -0.120), 0.010), Finish::Black, 1.0, g);
    let front = Vec3::new(hub.x - 0.100, f.floor + 0.060, hub.z + 0.400);
    b.lump("trailing arm ~", Mesh::sweep(&path(&[front, front.lerp(hub, 0.5) + Vec3::new(-0.050, 0.010, 0.0), hub - Vec3::X * 0.045], 0.02), &ellipse(0.018, 0.034, 18), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(front - Vec3::X * 0.026, Vec3::X, &[[0.0, 0.0], [0.0, 0.034], [0.052, 0.034], [0.052, 0.0]], 24)), Finish::Black, 5.0, g);
    b.inner("rear upright ~", Mesh::tube(&path(&[lo, hub - Vec3::X * 0.020, hub + Vec3::new(-0.045, 0.125, 0.0)], 0.01), 0.024, 16).with(&rod(hub - Vec3::X * 0.04, hub + Vec3::X * 0.055, 0.034)), Finish::Iron, 5.0, g);
    leg(b, "rear", hub + Vec3::new(-0.080, -0.070, -0.030), top, 0.056, g);
    brake(b, "rear", hub, disc, 4.5, g);
    b.bolt("rear lower link ~", "rear cradle", o.c(bx, 0.320, bz - 0.030), 20.0);
    b.bolt("trailing arm ~", "rear rail ~", front, 20.0);
    b.bolt("rear damper ~", "rear wheelhouse ~", top, 22.0);
}

/// A stiff driven axle on two trailing arms and a crossways rod, with springs behind it.
pub(crate) fn live_axle(b: &mut Bench, o: &Body, f: &Frame, disc: f32) {
    let g = "rear axle";
    let hub = o.hub(true) - Vec3::X * 0.080;
    let m = Vec3::new(0.0, hub.y, hub.z);
    let case = blob(Vec3::new(0.125, 0.118, 0.105)).moved(m).with(&turned(m + Vec3::Z * 0.070, Vec3::Z, &[[0.0, 0.080], [0.06, 0.055], [0.085, 0.045], [0.090, 0.0]], 28)).with(&(0..8).fold(Mesh::default(), |k, i| { let (s, n) = (i as f32 * TAU / 8.0).sin_cos(); k.with(&turned(m + Vec3::new(0.092 * n, 0.088 * s, -0.080), -Vec3::Z, &[[0.0, 0.007], [0.010, 0.007], [0.012, 0.0]], 6)) }));
    b.lump("rear axle", rod(Vec3::new(-hub.x, hub.y, hub.z), hub, 0.036).with(&case), Finish::Black, 48.0, g);
    let front = Vec3::new(hub.x - 0.150, f.floor + 0.055, hub.z + 0.520);
    b.lump("trailing arm ~", Mesh::sweep(&path(&[front, hub + Vec3::new(-0.110, -0.075, 0.0), hub + Vec3::new(-0.130, -0.060, -0.210)], 0.02), &ellipse(0.016, 0.034, 18), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 6.0, g);
    b.inner("torque rod ~", rod(Vec3::new(0.200, f.floor + 0.120, hub.z + 0.420), m + Vec3::new(0.160, 0.110, 0.010), 0.012), Finish::Black, 1.4, g);
    b.inner("crossways rod", rod(m + Vec3::new(0.460, 0.040, -0.090), m + Vec3::new(-0.440, 0.100, -0.090), 0.013), Finish::Black, 2.2, g);
    let seat = hub + Vec3::new(-0.130, -0.040, -0.205);
    let up = Vec3::new(seat.x, f.bed - 0.110, seat.z);
    b.inner("rear spring ~", coil(seat, up, 0.056, 0.0066, 5.0).with(&turned(seat - Vec3::Y * 0.012, Vec3::Y, &[[0.0, 0.0], [0.0, 0.068], [0.010, 0.068], [0.012, 0.0]], 32)), Finish::Black, 4.0, g);
    b.inner("rear damper ~", rod(hub + Vec3::new(-0.150, -0.050, 0.150), hub + Vec3::new(-0.150, 0.130, 0.130), 0.024).with(&rod(hub + Vec3::new(-0.150, 0.130, 0.130), Vec3::new(hub.x - 0.150, f.bed - 0.020, hub.z + 0.115), 0.010)), Finish::Black, 2.0, g);
    b.inner("rear anti-roll bar", Mesh::tube(&path(&[hub + Vec3::new(-0.130, -0.085, 0.120), hub + Vec3::new(-0.140, -0.090, -0.130), Vec3::new(0.0, hub.y - 0.095, hub.z - 0.150)], 0.015), 0.010, 10).both(), Finish::Black, 3.0, g);
    brake(b, "rear", hub, disc, 4.5, g);
    b.bolt("trailing arm ~", "rear rail ~", front, 26.0);
    b.bolt("rear axle", "rear rail ~", hub + Vec3::new(-0.12, 0.03, 0.0), 20.0);
}

/// Pipe, silencers and tail pipe; `k` runs from the engine to the tail.
pub(crate) fn exhaust(b: &mut Bench, k: &[Vec3], r: f32, cat: Option<[Vec3; 2]>, can: [Vec3; 2], can_half: [f32; 2], tip: &[Vec3]) {
    b.lump("exhaust pipe", Mesh::tube(&path(k, 0.015), r, 18), Finish::Steel, 7.0, "exhaust");
    if let Some([a, z]) = cat {
        b.lump("catalyst", Mesh::sweep(&path(&[a, z], 0.02), &ellipse(0.070, 0.045, 32), true, false, |_| Vec3::Y, bullet), Finish::Steel, 6.0, "exhaust");
        b.inner("exhaust heat shield", Mesh::grid(20, 14, |s, t| a.lerp(z, s * 1.2 - 0.1) + Vec3::new(0.095 * (t * 2.0 - 1.0), 0.062 - 0.04 * (t * 2.0 - 1.0).powi(4), 0.0)).thick(0.001), Finish::Alloy, 0.5, "exhaust");
    }
    b.lump("silencer", Mesh::sweep(&path(&can, 0.02), &ellipse(can_half[0], can_half[1], 36), true, false, |_| Vec3::Y, bullet), Finish::Steel, 8.5, "exhaust");
    b.inner("tail pipe", Mesh::tube(&path(tip, 0.01), r - 0.002, 24), Finish::Steel, 1.2, "exhaust");
    let hang = |p: Vec3| boxed(p + Vec3::Y * 0.055, [0.012, 0.030, 0.008], 0.006);
    b.inner("exhaust hangers", hang(can[0]).with(&hang(can[1])).with(&hang(k[k.len() / 2])), Finish::Rubber, 0.3, "exhaust");
}

/// Tank under the floor, its straps, and the pipe up to the filler.
pub(crate) fn tank(b: &mut Bench, mid: Vec3, half: [f32; 3], filler: Vec3, kg: f32) {
    b.lump("fuel tank", boxed(mid, half, 0.035).with(&boxed(mid + Vec3::Y * half[1] * 0.4, [half[0] * 0.55, half[1] * 0.8, half[2] * 0.7], 0.03)), Finish::Black, kg, "fuel tank");
    b.inner("tank straps", [-0.6f32, 0.6].iter().fold(Mesh::default(), |m, s| m.with(&boxed(mid + Vec3::X * half[0] * *s, [0.014, half[1] + 0.003, half[2] + 0.003], 0.030))), Finish::Under, 1.2, "fuel tank");
    let a = mid + Vec3::new(half[0] * 0.9 * filler.x.signum(), half[1] * 0.4, 0.0);
    b.inner("filler pipe", Mesh::tube(&path(&[a, a.lerp(filler, 0.4) + Vec3::Y * 0.04, filler], 0.015), 0.021, 16).with(&turned(filler, Vec3::X * filler.x.signum(), &[[0.0, 0.0], [0.0, 0.030], [0.014, 0.030], [0.018, 0.0]], 24)), Finish::Black, 1.4, "fuel tank");
}

/// Four wheels: tyre, rim and whatever else turns with them, given for the left at the origin.
pub(crate) fn wheels(b: &mut Bench, o: &Body, rear: &str, rim: &Mesh, finish: Finish, rest: &[(&str, &Mesh, Finish)], kg: [f32; 2]) {
    let tyre = o.tyre.mesh();
    b.stage = 10;
    for (axle, back, g) in [("front", false, "front ~ corner"), ("rear", true, rear)] {
        let to = o.hub(back);
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, kg[0], g);
        b.inner(&format!("{axle} wheel ~"), rim.clone().moved(to), finish, kg[1], g);
        for (n, m, f) in rest {
            b.inner(&format!("{axle} wheel {n} ~"), (*m).clone().moved(to), *f, 0.5, g);
        }
        b.inner(&format!("{axle} tyre valve ~"), rod(to + Vec3::new(o.tyre.wide * 0.30, o.tyre.bead - 0.018, 0.0), to + Vec3::new(o.tyre.wide * 0.40, o.tyre.bead - 0.030, 0.0), 0.004), Finish::Rubber, 0.05, g);
    }
}

/// A cast wheel of `n` flat arms, for a 16-inch tyre unless `grow` says otherwise. An arm's half
/// width runs through `half` from hub to rim, its face through `face` (radius, out). Returns the
/// casting, and its nuts.
pub(crate) fn star_wheel(n: usize, half: [f32; 3], face: &[[f32; 2]], grow: f32) -> (Mesh, Mesh) {
    let l = |k: &[[f32; 2]]| k.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let mut cast = Mesh::lathe(&l(&[
        [0.098, 0.2150], [0.101, 0.2175], [0.100, 0.2205], [0.096, 0.2210], [0.092, 0.2185], [0.090, 0.2100], [0.086, 0.2045], [0.062, 0.2020], [0.048, 0.1930], [0.020, 0.1800],
        [-0.030, 0.1800], [-0.060, 0.2020], [-0.086, 0.2045], [-0.090, 0.2100], [-0.092, 0.2185], [-0.098, 0.2200], [-0.100, 0.2150],
        [-0.086, 0.2005], [-0.058, 0.1970], [-0.030, 0.1755], [0.022, 0.1755], [0.050, 0.1880], [0.066, 0.1955], [0.088, 0.2010], [0.098, 0.2150],
    ]), 160);
    let out = |r: f32| glide(face, r);
    let (r0, r1) = (0.020f32, 0.1960f32);
    let arm = Mesh::grid(40, 44, |s, t| {
        let r = r0 + (r1 - r0) * s;
        let k = s * 2.0;
        let w = if k < 1.0 { half[0] + (half[1] - half[0]) * ease(0.0, 1.0, k) } else { half[1] + (half[2] - half[1]) * (k - 1.0).powi(2) };
        // across an arm: up one flank, round its edge, over a face that dips a hair, and down
        let u = t * 2.0 - 1.0;
        let (e, a) = (u.abs(), 0.72f32);
        let (y, x) = if e < a { (e / a * (w - 0.005), out(r) - 0.0022 * (1.0 - (e / a).powi(4))) } else if e < 0.86 { let v = (e - a) / (0.86 - a) * PI * 0.5; (w - 0.005 + 0.005 * v.sin(), out(r) - 0.005 * (1.0 - v.cos())) } else { let v = (e - 0.86) / 0.14; (w + 0.002 * v, out(r) - 0.005 - 0.036 * v) };
        Vec3::new(x, r, y * u.signum())
    });
    for i in 0..n {
        cast.add(&arm.clone().turned(Quat::from_rotation_x(TAU * i as f32 / n as f32)));
    }
    let hub = out(0.050);
    cast.add(&turned(Vec3::ZERO, Vec3::X, &[[hub - 0.045, 0.081], [hub - 0.010, 0.080], [hub - 0.0035, 0.0765], [hub - 0.0015, 0.071], [hub - 0.0010, 0.036], [hub - 0.004, 0.034], [hub - 0.004, 0.0]], 72));
    let mut nuts = Mesh::default();
    for i in 0..5 {
        let (s, k) = ((i as f32 + 0.5) / 5.0 * TAU).sin_cos();
        nuts.add(&turned(Vec3::new(hub - 0.004, 0.0572 * k, 0.0572 * s), Vec3::X, &[[0.0, 0.0145], [0.0030, 0.0140], [0.0034, 0.0105], [0.012, 0.0100], [0.016, 0.0070], [0.017, 0.0]], 18));
    }
    let size = |m: Mesh| m.map(|p| Vec3::new(p.x, p.y * grow, p.z * grow));
    (size(cast), size(nuts))
}

/// A pressed cover for a steel wheel: `line` is its face (radius, out) from the middle to the edge,
/// `slots` windows round it, each `slot` (inner radius, outer radius, half width as a share of the
/// space it has at the inner and at the outer end).
pub(crate) fn wheel_cover(line: &[[f32; 2]], slots: usize, slot: [f32; 4]) -> Mesh {
    let face = Curve::new(line);
    let step = TAU / slots as f32;
    let hole = |p: Vec3| {
        let q = p.y.hypot(p.z);
        let a = ((p.z.atan2(p.y) / step).rem_euclid(1.0) - 0.5).abs() * step * q;
        let k = ((q - slot[0]) / (slot[1] - slot[0])).clamp(0.0, 1.0);
        let half = step * 0.5 * q * (slot[2] + (slot[3] - slot[2]) * k);
        let mid = (slot[1] - slot[0]) * 0.5;
        rounded(Vec2::new(a, q - slot[0] - mid), Vec2::new(half, mid), half.min(mid) * 0.75)
    };
    Mesh::grid(60, 60 * slots.div_ceil(3).max(5), |a, t| {
        let [q, x] = face.at(face.len() * (0.04 + 0.96 * a));
        let (s, c) = (t * TAU).sin_cos();
        let p = Vec3::new(x, q * c, q * s);
        // the metal rolls down into each window
        Vec3::new(x - 0.006 * ease(0.012, 0.0, hole(p)), p.y, p.z)
    }).weld(1e-6).drop(hole).hem(0.002, 0.010, move |p| (slot[0] - 0.002..slot[1] + 0.002).contains(&p.y.hypot(p.z)))
}

// ---- skin work ----

/// A pane set in rubber.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glaze(b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, seal: f32, front: bool) {
    let (f, of) = if front { (Finish::Glass, laminated()) } else { (Finish::Pane, toughened()) };
    pane(b, n, m, on, mm, kg, seal, f, &of);
}

/// The same in glass of any kind.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pane(b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, seal: f32, f: Finish, of: &Matter) {
    let rim = rim_of(&m, 260);
    b.sheet(n, m.offset(-0.004), f, mm, kg, of);
    if seal > 0.0 {
        let name = n.strip_suffix(" ~").map_or_else(|| format!("{n} seal"), |n| format!("{n} seal ~"));
        b.rides(&name, bead(&rim, seal, seal * 0.75, true), Finish::Rubber, 0.4, on);
    }
}

/// A lid: its skin and the ribbed frame glued inside; `m` is the left half, `inside` its outline.
pub(crate) fn lid(b: &mut Bench, n: &str, m: Mesh, inside: impl Fn(Vec3) -> f32, brace: impl Fn(Vec3) -> f32, kg: [f32; 2]) {
    let mild = mild();
    b.sheet(n, fold(m.clone(), 0.002, 0.014).both(), Finish::Paint, 0.7, kg[0], &mild);
    let ribs = |p: Vec3| (-(inside(p) + 0.070)).min(brace(p)).max(inside(p) + 0.014);
    b.sheet(&format!("{n} frame"), m.offset(-0.016).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.7, kg[1], &mild);
    b.weld(&format!("{n} frame"), n, 0.035, 0.045, 3.5);
}

/// A door that swings.
pub(crate) struct Leaf<'a> {
    pub name: &'a str,
    /// The painted skin, window cut out, and the pane that goes in it.
    pub skin: Mesh,
    pub glass: Mesh,
    /// The casing inside: front and rear edge, lower edge and belt.
    pub x: [f32; 2],
    pub z: [f32; 2],
    /// Weight of the skin and of the glass.
    pub kg: [f32; 2],
    /// Hinges at the front (or, for a door that opens the other way, at the rear).
    pub hinge: &'a str,
    pub latch: &'a str,
    pub backward: bool,
    pub casing: Finish,
    pub pane: Finish,
    /// Winder handles, not switches.
    pub winder: bool,
}

/// (A door with no latch of its own is held by whoever made it.)
/// Skin, inner pressing, beam, glass, casing and furniture.
pub(crate) fn door(b: &mut Bench, o: &Body, d: Leaf) {
    let n = d.name;
    let on = format!("{n} ~");
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    let ([x0, x1], [z0, z1]) = (d.x, d.z);
    let mild = mild();
    b.stage = 6;
    b.sheet(&on, fold(d.skin, 0.002, 0.022), Finish::Paint, 0.8, d.kg[0], &mild);
    let place = |s: f32, t: f32, deep: f32| { let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t); c(x, o.wall(x, z, deep), z) };
    // the pressing inside: big holes to reach the works through
    let plate = Mesh::grid(34, 30, |s, t| place(s, t, 0.034)).drop(|p| {
        let q = Vec2::new((o.axle - p.z - x0) / (x1 - x0), (p.y - z0) / (z1 - z0));
        rounded(q - Vec2::new(0.32, 0.45), Vec2::new(0.17, 0.26), 0.08).min(rounded(q - Vec2::new(0.72, 0.52), Vec2::new(0.13, 0.22), 0.08)) * 0.5
    });
    b.sheet(&format!("{n} inner panel ~"), plate, Finish::Under, 0.8, d.kg[0] * 0.42, &mild);
    b.weld(&format!("{n} inner panel ~"), &on, 0.065, 0.07, 3.5);
    let bar = |s: f32, t: f32| place(s, t, 0.030);
    b.sheet(&format!("{n} beam ~"), beam(&[bar(0.0, 0.52), bar(0.5, 0.44), bar(1.0, 0.36)], 0.011, 0.022), Finish::Under, 2.0, 3.4, &metal(9.0e8, 1.2e9, 0.15));
    b.weld(&format!("{n} beam ~"), &on, 0.075, 0.09, 9.0);
    b.weld(&format!("{n} beam ~"), &format!("{n} inner panel ~"), 0.060, 0.12, 4.0);
    // the glass runs on a rail, wound up by scissors
    let glass = format!("{n} glass ~");
    pane(b, &glass, d.glass, &on, 4.0, d.kg[1], 0.0070, d.pane, &toughened());
    b.weld(&glass, &on, 0.035, 0.05, 2.0);
    // its arms follow the bulge of the door, or they would show through the casing
    let arm = |[s0, t0]: [f32; 2], [s1, t1]: [f32; 2], deep: f32, thick: f32| Mesh::tube(&(0..=8).map(|i| { let k = i as f32 / 8.0; place(s0 + (s1 - s0) * k, t0 + (t1 - t0) * k, deep) }).collect::<Vec<_>>(), thick, 10);
    let lift = arm([0.25, 0.80], [0.75, 0.25], 0.043, 0.005).with(&arm([0.75, 0.80], [0.25, 0.25], 0.044, 0.005)).with(&arm([0.2, 0.80], [0.8, 0.80], 0.042, 0.006));
    b.rides(&format!("{n} window lift ~"), lift, Finish::Steel, 1.8, &format!("{n} inner panel ~"));
    // casing: a soft roll at the belt, an armrest, a pocket
    let casing = Mesh::grid(56, 40, |s, t| {
        let rest = 0.040 * ease(0.52, 0.58, t) * ease(0.72, 0.66, t) * ease(0.08, 0.18, s) * ease(0.97, 0.86, s);
        let pocket = 0.028 * ease(0.05, 0.10, t) * ease(0.34, 0.30, t) * ease(0.06, 0.12, s) * ease(0.94, 0.88, s);
        place(s, t, 0.052 + rest + pocket + 0.012 * ease(0.90, 0.97, t))
    });
    b.sheet(&format!("{n} casing ~"), casing, d.casing, 2.0, 3.6, &plastic());
    b.weld(&format!("{n} casing ~"), &format!("{n} inner panel ~"), 0.10, 0.10, 1.5);
    let casing = format!("{n} casing ~");
    let mid = place(0.52, 0.66, 0.090);
    b.rides(&format!("{n} armrest ~"), boxed(mid, [0.024, 0.018, (x1 - x0) * 0.25], 0.016), Finish::Black, 0.6, &casing);
    b.rides(&format!("{n} speaker ~"), turned(place(if d.backward { 0.70 } else { 0.18 }, 0.20, 0.078), -Vec3::X, &[[0.0, 0.082], [0.008, 0.080], [0.010, 0.070], [0.006, 0.066], [0.010, 0.040], [0.012, 0.0]], 44), Finish::Black, 1.0, &casing);
    let k = place(if d.backward { 0.80 } else { 0.20 }, 0.80, 0.054);
    b.rides(&format!("{n} inside handle ~"), boxed(k, [0.006, 0.026, 0.060], 0.005).with(&Mesh::tube(&path(&[k + Vec3::new(-0.004, 0.0, 0.038), k + Vec3::new(-0.022, 0.0, 0.020), k + Vec3::new(-0.020, 0.0, -0.038)], 0.006), 0.0065, 12)), Finish::Black, 0.2, &casing);
    if d.winder {
        let k = place(0.36, 0.36, 0.080);
        let e = k + Vec3::new(-0.030, 0.050, -0.085);
        b.rides(&format!("{n} winder ~"), turned(k, -Vec3::X, &[[0.0, 0.022], [0.020, 0.018], [0.026, 0.0]], 24).with(&rod(k - Vec3::X * 0.022, e, 0.007)).with(&rod(e, e - Vec3::X * 0.026, 0.011)), Finish::Black, 0.3, &casing);
    } else {
        b.rides(&format!("{n} switches ~"), boxed(mid + Vec3::new(0.0, 0.019, (x1 - x0) * 0.16), [0.018, 0.004, 0.045], 0.003).with(&(0..2).fold(Mesh::default(), |m, i| m.with(&boxed(mid + Vec3::new(0.0, 0.024, (x1 - x0) * 0.16 - 0.018 + 0.036 * i as f32), [0.009, 0.003, 0.013], 0.002)))), Finish::Rubber, 0.2, &casing);
    }
    let seal: Vec<Vec3> = (0..=70).map(|i| place(0.01 + 0.98 * i as f32 / 70.0, 1.0, 0.012) + Vec3::Y * 0.004).collect();
    b.rides(&format!("{n} belt seal ~"), bead(&seal, 0.0060, 0.0085, false), Finish::Rubber, 0.3, &on);
    // hinges and latch
    let (front, back) = if d.backward { (1.0, 0.0) } else { (0.0, 1.0) };
    let mut irons = Mesh::default();
    for t in [0.22f32, 0.70] {
        let p = place(front, t, 0.034);
        irons.add(&boxed(p, [0.010, 0.032, 0.040], 0.005)).add(&rod(p - Vec3::Y * 0.034, p + Vec3::Y * 0.034, 0.008));
        b.bolt(&on, d.hinge, p, 26.0);
    }
    b.rides(&format!("{n} hinges ~"), irons, Finish::Steel, 1.4, d.hinge);
    let p = place(back, 0.62, 0.040);
    b.rides(&format!("{n} latch ~"), boxed(p, [0.018, 0.045, 0.014], 0.005), Finish::Steel, 0.8, &on);
    if !d.latch.is_empty() {
        b.bolt(&on, d.latch, p, 22.0);
    }
}

/// A pull handle with a scooped dish behind it.
pub(crate) fn pull(b: &mut Bench, o: &Body, n: &str, x: f32, z: f32, finish: Finish) {
    let s = |x: f32, z: f32, out: f32| o.side(x, z, out);
    let l = path(&[s(x - 0.098, z, 0.002), s(x - 0.080, z, 0.024), s(x + 0.045, z + 0.002, 0.029), s(x + 0.076, z + 0.002, 0.003)], 0.008);
    b.rides(&format!("{n} handle ~"), Mesh::sweep(&l, &ellipse(0.0062, 0.0135, 16), true, false, |_| Vec3::Y, |_| 1.0), finish, 0.3, &format!("{n} ~"));
    b.rides(&format!("{n} handle dish ~"), Mesh::grid(20, 26, |a, t| { let w = Vec2::from_angle(t * TAU) * a; s(x - 0.012 + 0.066 * w.x, z - 0.003 + 0.026 * w.y, 0.0014 - 0.0006 * a) }), Finish::Under, 0.05, &format!("{n} ~"));
    b.rides(&format!("{n} lock ~"), turned(s(x + 0.105, z, 0.0), Vec3::X, &[[0.0, 0.011], [0.003, 0.010], [0.004, 0.0]], 24), Finish::Steel, 0.05, &format!("{n} ~"));
}

/// A mirror on its foot; `half` is its size, `at` its middle.
pub(crate) fn mirror(b: &mut Bench, on: &str, mid: Vec3, foot: Vec3, half: Vec3, square: f32, finish: Finish) {
    let egg = Mesh::grid(36, 60, |s, t| {
        let (a, e) = (s * PI, t * TAU);
        let k = |v: f32| v.signum() * v.abs().powf(square);
        let w = a.sin().max(0.0).powf(square);
        mid + Vec3::new(half.x * k(e.cos()) * w, half.y * k(e.sin()) * w, half.z * a.cos().max(-0.32) - 0.10 * half.x * k(e.cos()) * w)
    }).weld(1e-5);
    b.rides("mirror ~", egg, finish, 0.8, on);
    b.rides("mirror foot ~", Mesh::sweep(&path(&[mid + Vec3::new(-half.x * 0.7, -half.y * 0.35, 0.0), mid.lerp(foot, 0.6), foot], 0.01), &ellipse(0.030, 0.017, 18), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.4, on);
    b.rides("mirror glass ~", Mesh::grid(3, 48, |s, t| { let (y, x) = (t * TAU).sin_cos(); let k = |v: f32| v.signum() * v.abs().powf(square); mid + Vec3::new(half.x * 0.88 * k(x) * s, half.y * 0.86 * k(y) * s, -0.35 * half.z - 0.0880 * half.x * k(x) * s) }), Finish::Mirror, 0.2, on);
}

/// Two wiper arms with their blades, `on` being the screen: each a pivot, a tip and how far along
/// its blade reaches.
pub(crate) fn wipers(b: &mut Bench, on: &str, arms: &[[Vec3; 4]]) {
    let (mut a, mut r) = (Mesh::default(), Mesh::default());
    for [pivot, elbow, from, to] in arms {
        a.add(&turned(*pivot - Vec3::Y * 0.014, Vec3::new(0.0, 0.85, 0.5), &[[0.0, 0.013], [0.024, 0.012], [0.032, 0.0]], 20)).add(&Mesh::tube(&path(&[*pivot + Vec3::Y * 0.008, pivot.lerp(*elbow, 0.6) + Vec3::Y * 0.010, *elbow], 0.01), 0.0048, 8));
        r.add(&bead(&(0..=16).map(|i| from.lerp(*to, i as f32 / 16.0)).collect::<Vec<_>>(), 0.0045, 0.0065, false));
    }
    b.rides("wiper arms", a, Finish::Black, 0.8, on);
    b.rides("wiper blades", r, Finish::Rubber, 0.4, on);
}

/// A round lamp: domed glass, bright bowl, bulb, and a ring. `r` outer radius, `dome` how far the
/// glass stands out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn round_lamp(b: &mut Bench, n: &str, on: &str, mid: Vec3, axis: Vec3, r: f32, dome: f32, ring: Finish) {
    let axis = axis.normalize();
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let lens = Mesh::grid(26, 90, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        // fine flutes down the middle of the glass
        let y = r * a * c;
        let z = r * a * s;
        mid + q * Vec3::new(dome * (1.0 - a * a) + 0.0008 * (z * 520.0).sin() * ease(0.86, 0.74, a), y, z)
    });
    b.rides(&format!("{n} glass ~"), lens, Finish::LampGlass, 0.5, on);
    b.rides(&format!("{n} bowl ~"), turned(mid, axis, &[[-0.070, 0.010], [-0.066, 0.030], [-0.050, r * 0.62], [-0.028, r * 0.85], [-0.004, r * 0.985]], 72).flipped(), Finish::Mirror, 0.4, on);
    b.rides(&format!("{n} bulb ~"), turned(mid - axis * 0.066, axis, &[[0.0, 0.012], [0.020, 0.011], [0.036, 0.008], [0.040, 0.0]], 24), Finish::Chrome, 0.05, on);
    b.rides(&format!("{n} ring ~"), turned(mid - axis * 0.006, axis, &[[-0.010, r + 0.004], [0.000, r + 0.009], [0.007, r + 0.007], [0.010, r + 0.001], [0.006, r - 0.003]], 90), ring, 0.2, on);
}

/// A sealed beam as it looks in daylight: a pale bowl behind glass pressed into fine upright flutes
/// and broad blocks, a clear boss in its middle, and a thin bright ring.
pub(crate) fn sealed_beam(b: &mut Bench, n: &str, on: &str, mid: Vec3, axis: Vec3, r: f32, dome: f32) {
    let axis = axis.normalize();
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let lens = Mesh::grid(40, 120, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let v = q * Vec3::new(0.0, a * c, a * s) * r;
        let (up, out) = (v.y / r, v - Vec3::Y * v.y);
        let across = out.length() * if out.x < 0.0 { -1.0 } else { 1.0 };
        let block = if (up * 3.2).floor() as i32 & 1 == 0 { 1.0 } else { 0.55 };
        mid + axis * (dome * (1.0 - a * a) + 0.0011 * block * (across * 900.0).sin() * ease(0.97, 0.86, a) * ease(0.10, 0.16, a)) + v
    });
    b.rides(&format!("{n} glass ~"), lens, Finish::LampGlass, 0.5, on);
    b.rides(&format!("{n} bowl ~"), turned(mid, axis, &[[-0.013, 0.0], [-0.012, r * 0.40], [-0.009, r * 0.78], [-0.004, r * 0.985]], 72).flipped(), Finish::White, 0.4, on);
    // the pressed flutes show as fine upright lines, crossed where the blocks meet, round a clear boss
    let line = |a: [f32; 2], e: [f32; 2]| bead(&(0..=8).map(|i| {
        let k = i as f32 / 8.0;
        let (y, z) = (a[0] + (e[0] - a[0]) * k, a[1] + (e[1] - a[1]) * k);
        mid + Vec3::new(y, z, 0.0) * r + axis * (dome * (1.0 - y * y - z * z).max(0.0) - 0.002)
    }).collect::<Vec<_>>(), 0.0004, 0.0004, false);
    let mut flutes = Mesh::default();
    for i in -13..=13i32 {
        let y = i as f32 * 0.070;
        let top = (0.95f32.powi(2) - y * y).max(0.0).sqrt();
        let gap = (0.24f32.powi(2) - y * y).max(0.0).sqrt();
        if top > 0.05 {
            flutes = flutes.with(&line([y, gap], [y, top])).with(&line([y, -top], [y, -gap]));
        }
    }
    for z in [-0.52f32, 0.42] {
        let w = (0.95f32.powi(2) - z * z).sqrt();
        flutes = flutes.with(&line([-w, z], [w, z]));
    }
    b.rides(&format!("{n} flutes ~"), flutes, Finish::Steel, 0.02, on);
    b.rides(&format!("{n} boss ~"), turned(mid + axis * (dome * 0.94 - 0.004), axis, &[[0.0, r * 0.21], [0.002, r * 0.20], [0.0025, 0.0]], 40), Finish::Mirror, 0.02, on);
    b.rides(&format!("{n} ring ~"), turned(mid - axis * 0.006, axis, &[[-0.010, r + 0.002], [0.000, r + 0.005], [0.006, r + 0.004], [0.008, r + 0.001], [0.005, r - 0.002]], 90), Finish::Chrome, 0.2, on);
}

// ---- cabin ----

/// How a front chair looks: half its width, the height of its back over the cushion.
pub(crate) struct Chair {
    pub x: f32,
    pub y: f32,
    pub h: f32,
    pub floor: f32,
    pub wide: f32,
    pub tall: f32,
    /// Side bolsters, and ribs sewn down the middle.
    pub bolster: f32,
    pub ribs: f32,
    pub cloth: Finish,
}

/// Where the roof ends and the sides begin, and other lines drawn with a smooth corner.
pub(crate) fn smooth_min(a: f32, b: f32, r: f32) -> f32 {
    -crate::works::smooth_max(-a, -b, r)
}

/// Cushion and back in one line, its shell, a headrest on two posts, runners, lever and belt.
pub(crate) fn chair(b: &mut Bench, o: &Body, k: &Chair) {
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    let (x, y, h) = (k.x, k.y, k.h);
    let up = k.tall / 0.560;
    let pad = |line: &[[f32; 2]], n: usize, from: f32, to: f32| {
        let spine = Curve::new(line);
        Mesh::grid(n, 64, |s, t| {
            let q = t * 2.0 - 1.0;
            let l = spine.len() * s;
            let [u, z] = spine.at(l);
            let ([u0, z0], [u1, z1]) = (spine.at((l - 0.004).max(0.0)), spine.at((l + 0.004).min(spine.len())));
            let d = Vec2::new(u1 - u0, z1 - z0).normalize_or_zero();
            let wide = from + (to - from) * s;
            let end = ease(0.0, 0.10, s) * ease(1.0, 0.90, s);
            let bolster = k.bolster * ease(0.56, 0.82, q.abs()) * end;
            let seam = 0.008 * ease(0.022, 0.0, (q.abs() - 0.60).abs()) * end;
            let rib = k.ribs * ((q * 26.0).sin().abs()) * ease(0.56, 0.50, q.abs()) * end;
            let edge = 0.075 * (1.0 - (1.0 - q.abs().powf(6.0)).max(0.0).powf(0.5));
            let p = Vec2::new(u, z) + Vec2::new(-d.y, d.x) * (bolster + rib - seam - edge);
            c(x + p.x, y + wide * q, h + p.y)
        })
    };
    let g = "front seat ~";
    let seat = pad(&[[-0.215, -0.125], [-0.252, -0.070], [-0.238, -0.010], [-0.140, 0.010], [0.060, -0.010], [0.190, -0.020], [0.235, -0.030], [0.240, -0.120]], 70, k.wide, k.wide * 0.97);
    let seat = seat.with(&Mesh::grid(16, 16, |s, t| c(x - 0.215 + 0.455 * s, y + k.wide * 0.92 * (t * 2.0 - 1.0), h - 0.125 - 0.012 * (s * PI).sin())));
    // stitched where the bolsters meet the middle, on the side one sits on
    let side = c(x, y, h).x;
    let foot = h - 0.040;
    let seams = crate::stitch::rows(&seat, |p| (p.x - side).abs() - 0.60 * k.wide * 0.985, |p, n| p.y > foot - 0.05 && n.y > -0.2, 0.0065);
    b.lump("front seat cushion ~", seat, k.cloth, 9.0, g);
    b.rides("front seat cushion stitches ~", seams, Finish::Lining, 0.02, "front seat cushion ~");
    let back = pad(&[[0.190, -0.040], [0.205, 0.020], [0.242, 0.140 * up], [0.292, 0.330 * up], [0.332, 0.480 * up], [0.360, 0.552 * up], [0.392, 0.556 * up], [0.412, 0.500 * up]], 80, k.wide * 0.97, k.wide * 0.80);
    let top = h + 0.552 * up;
    let seams = crate::stitch::rows(&back, |p| (p.x - side).abs() - 0.60 * k.wide * (0.97 - 0.17 * ((p.y - foot) / (top - foot)).clamp(0.0, 1.0)), |p, n| p.y < top - 0.01 && n.z > 0.0, 0.0065);
    b.lump("front seat back ~", back, k.cloth, 9.0, g);
    b.rides("front seat back stitches ~", seams, Finish::Lining, 0.02, "front seat back ~");
    b.inner("front seat shell ~", Mesh::grid(24, 20, |s, t| { let q = t * 2.0 - 1.0; c(x + 0.262 + 0.148 * s - 0.050 * q.powi(4), y + k.wide * (0.93 - 0.15 * s) * q, h - 0.080 + (0.600 * up - 0.040 * q.powi(6)) * s) }), Finish::Carpet, 1.6, g);
    let top = c(x + 0.405, y, h + 0.555 * up + 0.115);
    let rest = Mesh::grid(26, 48, |a, t| {
        let (e, w) = (t * TAU, a * PI);
        let r = |v: f32| v.signum() * v.abs().powf(0.55);
        let s = w.sin().max(0.0).powf(0.5);
        top + Vec3::new(0.128 * w.cos(), 0.078 * r(e.sin()) * s, 0.046 * r(e.cos()) * s - 0.10 * 0.078 * r(e.sin()) * s)
    });
    b.lump("front headrest ~", rest, k.cloth, 1.2, g);
    b.inner("front headrest posts ~", [-0.055f32, 0.055].iter().fold(Mesh::default(), |m, s| m.with(&rod(c(x + 0.386, y + s, h + 0.520 * up), top + Vec3::new(*s, -0.03, 0.0), 0.0060))), Finish::Steel, 0.4, g);
    let mut legs = Mesh::default();
    for s in [-0.175f32, 0.175] {
        let z = h - 0.125;
        legs.add(&boxed(c(x, y + s, k.floor + 0.014), [0.020, 0.012, 0.250], 0.006));
        legs.add(&boxed(c(x, y + s, (k.floor + 0.02 + z) * 0.5), [0.008, (z - k.floor) * 0.5, 0.190], 0.006));
    }
    b.lump("front seat runners ~", legs.with(&rod(c(x - 0.20, y - 0.17, k.floor + 0.05), c(x - 0.20, y + 0.17, k.floor + 0.05), 0.007)), Finish::Black, 4.0, g);
    let out = y + k.wide + 0.012;
    b.inner("front seat side trim ~", boxed(c(x + 0.02, out - 0.010, h - 0.115), [0.014, 0.045, 0.225], 0.013).with(&Mesh::tube(&path(&[c(x + 0.10, out + 0.004, h - 0.115), c(x - 0.02, out + 0.012, h - 0.100)], 0.01), 0.009, 12)).with(&turned(c(x + 0.21, out - 0.002, h - 0.095), Vec3::X, &[[0.0, 0.036], [0.016, 0.033], [0.020, 0.0]], 28)), Finish::Black, 1.0, g);
    b.inner("front belt buckle ~", Mesh::tube(&path(&[c(x + 0.20, y - k.wide - 0.004, k.floor + 0.05), c(x + 0.16, y - k.wide - 0.014, h - 0.02)], 0.02), 0.007, 8).with(&boxed(c(x + 0.155, y - k.wide - 0.014, h + 0.012), [0.010, 0.036, 0.016], 0.006)).with(&boxed(c(x + 0.155, y - k.wide - 0.014, h + 0.050), [0.007, 0.004, 0.012], 0.002)), Finish::Black, 0.4, g);
}

/// The same chair with a back that folds: cushion and back are two bodies on one hinge. As `rear` it
/// is called the rear seat and stands on nothing yet.
pub(crate) fn folding_chair(b: &mut Bench, o: &Body, k: &Chair, rear: bool) {
    let from = b.count();
    chair(b, o, k);
    let behind = |n: &str| ["front seat back", "front seat shell", "front headrest"].iter().any(|w| n.starts_with(w));
    let call = |n: &str| if rear { n.replacen("front", "rear", 1) } else { n.to_owned() };
    for p in &mut b.parts[from..] {
        let side = if p.name.ends_with("left") { "left" } else { "right" };
        match &mut p.role {
            Role::Lump(of, _) => *of = call(&format!("front seat {} {side}", if behind(&p.name) { "back" } else { "base" })),
            Role::Rides(on) => *on = call(on),
            Role::Sheet(_) => {}
        }
        p.name = call(&p.name);
    }
    if rear {
        b.parts.retain(|p| !p.name.starts_with("rear seat runners"));
    }
    let n = if rear { "rear" } else { "front" };
    let (on, back) = (format!("{n} seat cushion ~"), format!("{n} seat back ~"));
    for s in [-0.80f32, 0.80] {
        b.bolt(&back, &on, o.c(k.x + 0.215, k.y + s * k.wide, k.h - 0.030), 14.0);
    }
    // the catch that keeps the back up sits well above the hinge
    b.bolt(&back, &on, o.c(k.x + 0.235, k.y + 0.90 * k.wide, k.h + 0.215), 9.0);
}

/// The belt from the post behind the chair, over its shoulder edge, to the sill.
pub(crate) fn belt(b: &mut Bench, n: &str, on: &str, k: &[Vec3]) {
    let l = path(k, 0.02);
    b.rides(n, Mesh::sweep(&l, &[[-0.023, -0.0008], [0.023, -0.0008], [0.023, 0.0008], [-0.023, 0.0008]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0).with(&boxed(k[0], [0.012, 0.022, 0.030], 0.008)), Finish::Cloth, 0.5, on);
}

/// Rim, `spokes` (angles from the driver's right, up positive), a soft middle, and the column.
pub(crate) struct Helm<'a> {
    pub mid: Vec3,
    pub axis: Vec3,
    pub r: f32,
    pub spokes: &'a [f32],
    pub pad: [f32; 2],
    pub foot: Vec3,
    pub toe: Vec3,
}

pub(crate) fn helm(b: &mut Bench, k: &Helm) {
    let (m, axis, r) = (k.mid, k.axis.normalize(), k.r);
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..120).map(|i| { let a = i as f32 / 120.0 * TAU; m + q * Vec3::new(0.0, r * a.cos(), r * a.sin()) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(0.0135, 0.0150, 16), true, true, |_| axis, |_| 1.0), Finish::Black, 1.8, "steering wheel");
    let up = (Vec3::Y - axis * axis.y).normalize();
    let out = axis.cross(up).normalize();
    let arms = k.spokes.iter().fold(Mesh::default(), |g, a| {
        let d = out * a.cos() + up * a.sin();
        g.with(&Mesh::sweep(&path(&[m - axis * 0.030 + d * 0.050, m - axis * 0.018 + d * r * 0.62, m + d * (r - 0.004)], 0.01), &ellipse(0.018, 0.0080, 14), true, false, |_| axis, |_| 1.0))
    });
    b.inner("steering wheel spokes", arms, Finish::Black, 0.8, "steering wheel");
    let [pw, ph] = k.pad;
    let pad = Mesh::grid(30, 60, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.62);
        let e = (1.0 - (1.0 - a).powi(3)).min(1.0);
        m + axis * (0.008 - 0.050 * a.powi(4)) + out * f(c) * pw * e + up * (f(s) * ph * e - 0.010)
    });
    b.inner("steering wheel pad", pad, Finish::Carpet, 1.0, "steering wheel");
    b.lump("steering column", rod(m - axis * 0.045, k.foot, 0.031).with(&rod(k.foot, k.toe, 0.010)).with(&blob(Vec3::splat(0.020)).moved(k.foot)), Finish::Black, 6.0, "steering wheel");
    b.inner("stalks", [-1.0f32, 1.0].iter().fold(Mesh::default(), |g, s| g.with(&Mesh::tube(&path(&[m - axis * 0.072, m - axis * 0.066 + out * *s * 0.090, m - axis * 0.050 + out * *s * 0.158 + up * 0.010], 0.01), 0.0062, 10)).with(&boxed(m - axis * 0.050 + out * *s * 0.160 + up * 0.010, [0.012, 0.008, 0.008], 0.005))), Finish::Black, 0.3, "steering wheel");
}

/// Carpet up the sides of the footwell, from the bulkhead to the post the door hangs on.
pub(crate) fn kick_trim(b: &mut Bench, o: &Body, f: &Frame) {
    let wide = f.sill[2] - 0.030;
    let foot = f.floor + 0.146;
    let hinge = f.hinge[1][0];
    b.rides("footwell trim ~", Mesh::grid(24, 24, |s, t| {
        let x = f.fire + 0.060 + (hinge + 0.034 - f.fire - 0.060) * s;
        let low = pan(f, x, wide - 0.02) - 0.004;
        let z = low + (foot + 0.310 - low) * t;
        let y = wide - 0.034 - 0.050 * ((z - foot) / (f.cowl[1] - foot)).max(0.0);
        o.c(x, y + (o.wall(hinge, z.max(f.hinge[0][1]), 0.100) - y) * ease(0.25, 1.0, s) * ease(foot - 0.10, foot + 0.02, z), z)
    }), Finish::Carpet, 0.8, "kick panel ~");
}

/// Pedals hung from the bulkhead: brake and accelerator, and a clutch when there is one.
pub(crate) fn pedals(b: &mut Bench, on: &str, brake: Vec3, clutch: bool) {
    let mut pads = Mesh::default();
    let mut arms = Mesh::default();
    let mut one = |dx: f32, w: f32, h: f32| {
        let p = brake + Vec3::X * dx;
        pads.add(&boxed(Vec3::ZERO, [w, h, 0.006], 0.004).turned(Quat::from_rotation_x(-0.45)).moved(p));
        arms.add(&Mesh::tube(&path(&[p + Vec3::Z * 0.010, p + Vec3::new(0.0, 0.110, 0.050), p + Vec3::new(0.0, 0.240, 0.045)], 0.012), 0.0075, 10));
    };
    one(0.0, if clutch { 0.030 } else { 0.048 }, 0.028);
    one(-0.115, 0.024, 0.056);
    if clutch {
        one(0.105, 0.030, 0.028);
    }
    b.rides("pedals", pads, Finish::Rubber, 0.9, on);
    b.rides("pedal arms", arms, Finish::Steel, 1.6, on);
}

/// Dials on a face at `mid`: each (left, up, radius) from it. `right` runs to the driver's left.
pub(crate) fn dials(b: &mut Bench, on: &str, mid: Vec3, face: Quat, k: &[[f32; 3]]) {
    let (mut plate, mut rims, mut marks, mut hands) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    for &[x, y, r] in k {
        let p = |a: Vec3| mid + face * (Vec3::new(x, y, 0.0) + a);
        plate.add(&turned(p(Vec3::ZERO), face * -Vec3::Z, &[[0.0, r], [0.0008, r], [0.001, 0.0]], 48));
        rims.add(&Mesh::sweep(&(0..56).map(|i| { let a = i as f32 / 56.0 * TAU; p(Vec3::new(r * a.cos(), r * a.sin(), -0.002)) }).collect::<Vec<_>>(), &ellipse(0.0014, 0.0014, 6), true, true, |_| face * Vec3::Z, |_| 1.0));
        for i in 0..11 {
            let a = -0.72 + (PI + 1.44) * i as f32 / 10.0;
            let d = Vec3::new(a.cos(), a.sin(), 0.0);
            marks.add(&rod(p(d * r * 0.82 - Vec3::Z * 0.0016), p(d * r * 0.93 - Vec3::Z * 0.0016), 0.0007));
        }
        // at rest a hand lies at its lowest mark, down on the driver's left
        let d = Vec3::new(0.752, -0.659, 0.0);
        hands.add(&rod(p(-Vec3::Z * 0.004 - d * r * 0.12), p(-Vec3::Z * 0.004 + d * r * 0.80), 0.0010)).add(&turned(p(-Vec3::Z * 0.002), face * -Vec3::Z, &[[0.0, r * 0.13], [0.004, r * 0.12], [0.005, 0.0]], 20));
    }
    b.rides("dials", plate, Finish::Black, 0.5, on);
    b.rides("dial rims", rims, Finish::Steel, 0.1, on);
    b.rides("dial marks", marks, Finish::White, 0.05, on);
    b.rides("dial hands", hands, Finish::Amber, 0.05, on);
}

/// An air vent with its slats; the face looks back at the seats.
pub(crate) fn vent(mid: Vec3, half: [f32; 2], slats: usize) -> Mesh {
    let [w, h] = half;
    let mut m = Mesh::default();
    for s in [-1.0f32, 1.0] {
        m.add(&boxed(mid + Vec3::Y * h * s, [w, 0.004, 0.009], 0.003)).add(&boxed(mid + Vec3::X * w * s, [0.004, h, 0.009], 0.003));
    }
    m.add(&boxed(mid + Vec3::Z * 0.008, [w, h, 0.002], 0.001));
    for i in 0..slats {
        m.add(&boxed(mid + Vec3::Y * h * ((i as f32 + 0.5) / slats as f32 * 2.0 - 1.0) - Vec3::Z * 0.003, [w, 0.0014, 0.007], 0.001));
    }
    m
}

/// The same bench with its back upholstered at the sides too, for cars whose rear doors show it.
pub(crate) fn whole_bench(b: &mut Bench, o: &Body, x: f32, h: f32, size: [f32; 3], rests: &[f32], cloth: Finish) {
    rear_bench(b, o, x, h, size, rests, cloth);
    let [deep, tall, wide] = size;
    let side = Mesh::grid(40, 10, |a, t| {
        let e = (1.0 - (a * 2.0 - 1.0).abs().powf(7.0)).max(0.0).powf(0.35);
        o.c(x + 0.5 * deep + 0.023 + 0.17 * a - 0.112 * e * t, wide * (1.0 - 0.02 * a) + 0.001 + 0.006 * e * (1.0 - (2.0 * t - 1.0).powi(4)), h - 0.02 + tall * a)
    }).both();
    if let Some(p) = b.parts.iter_mut().rev().find(|p| p.name == "rear seat back") {
        p.mesh = std::mem::take(&mut p.mesh).with(&side);
    }
}

/// Seat for two or three behind: cushion, back and headrests over a pan.
pub(crate) fn rear_bench(b: &mut Bench, o: &Body, x: f32, h: f32, size: [f32; 3], rests: &[f32], cloth: Finish) {
    let [deep, tall, wide] = size;
    let (seat, back) = crate::works::bench_seat(x - o.axle, h, deep, tall, wide);
    b.lump("rear seat cushion", seat, cloth, 10.0, "rear seat");
    b.lump("rear seat back", back, cloth, 12.0, "rear seat");
    let up = o.c(x + 0.5 * deep + 0.130, 0.0, h + tall + 0.045);
    b.inner("rear headrests", rests.iter().fold(Mesh::default(), |m, y| m.with(&boxed(up + Vec3::X * *y, [0.115, 0.055, 0.040], 0.036))), cloth, 1.6, "rear seat");
    b.inner("rear headrest posts", rests.iter().fold(Mesh::default(), |m, y| m.with(&rod(up + Vec3::new(y - 0.05, -0.11, 0.0), up + Vec3::X * (y - 0.05), 0.006)).with(&rod(up + Vec3::new(y + 0.05, -0.11, 0.0), up + Vec3::X * (y + 0.05), 0.006))), Finish::Steel, 0.4, "rear seat");
    b.inner("rear belt buckles", [-0.16f32, 0.16].iter().fold(Mesh::default(), |m, y| m.with(&boxed(o.c(x + 0.5 * deep - 0.05, *y, h + 0.030), [0.016, 0.034, 0.011], 0.006))), Finish::Black, 0.6, "rear seat");
}
