// SPDX-License-Identifier: MPL-2.0
//! What four-wheel drives share: a ladder frame on two live axles, the shafts between them, an
//! engine with its cylinders in a row, and the posts, rails and floor of an upright cab.

use crate::farm::seat;
use crate::kit::{Bench, Finish, Tyre, at, boxed, ellipse, metal, resample, rod, turned};
use crate::outfit::{Live, Sprung, cross_rib, floor, post, wall};
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, glide};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

/// A ladder frame and the running gear under it. Places are `[u, y, h]`: behind the front axle,
/// out from the middle, above the road.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ladder {
    pub rail: &'static [[f32; 3]],
    /// Half the width and height of a rail, its gauge in mm and its mass.
    pub half: [f32; 2],
    pub mm: f32,
    pub kg: f32,
    /// Ahead of here the rails are of thinner steel, this many mm, and fold first.
    pub horn: [f32; 2],
    /// Crossmembers by name, place and how far below the rails they dip in the middle.
    pub cross: &'static [(&'static str, f32, f32)],
    pub tyre: Tyre,
    pub base: f32,
    pub track: [f32; 2],
    /// Where the bevel gears sit, front and rear, and the shafts leave the transfer case.
    pub gear: [f32; 2],
    pub discs: [bool; 2],
    pub sprung: [Sprung; 2],
    pub axle_kg: [f32; 2],
    /// The transfer case: behind the front axle, and above the road.
    pub transfer: [f32; 2],
    /// How far the axles run above the middle of the wheels.
    pub portal: f32,
}

impl Ladder {
    /// The height of the axles.
    pub fn high(&self) -> f32 {
        self.tyre.hub + self.portal
    }

    /// Out from the middle and height of the rail's line at `u`.
    pub fn line(&self, u: f32) -> [f32; 2] {
        let k = |i: usize| self.rail.iter().map(|p| [p[0], p[i]]).collect::<Vec<_>>();
        [glide(&k(1), u), glide(&k(2), u)]
    }

    /// Which part of the frame lies at `u`.
    pub fn on(&self, u: f32) -> &'static str {
        if u < self.horn[0] { "frame horn ~" } else { "frame rail ~" }
    }

    pub fn fit(&self, b: &mut Bench) {
        let steel = metal(2.6e8, 4.1e8, 0.55);
        let [w, h] = self.half;
        b.stage = 0;
        let [cut, thin] = self.horn;
        let (first, last) = (self.rail[0][0], self.rail[self.rail.len() - 1][0]);
        let run = |a: f32, z: f32| {
            let mut l = vec![a];
            l.extend(self.rail.iter().map(|p| p[0]).filter(|u| *u > a + 0.04 && *u < z - 0.04));
            l.push(z);
            l.into_iter().map(|u| { let [y, r] = self.line(u); at(u, y, r) }).collect::<Vec<_>>()
        };
        let share = (cut - first) * thin / ((cut - first) * thin + (last - cut) * self.mm);
        b.sheet("frame horn ~", beam(&run(first, cut + 0.05), w, h), Finish::Under, thin, self.kg * share, &steel);
        b.sheet("frame rail ~", beam(&run(cut - 0.05, last), w + 0.003, h + 0.003), Finish::Under, self.mm, self.kg * (1.0 - share), &steel);
        b.weld("frame horn ~", "frame rail ~", 0.03, 0.03, 40.0);
        for (n, u, dip) in self.cross {
            let [y, r] = self.line(*u);
            let k = (0..=8).map(|i| { let q = i as f32 / 4.0 - 1.0; at(*u, (y - 0.4 * w) * q, r - dip * ease(1.0, 0.55, q.abs())) }).collect::<Vec<_>>();
            b.sheet(n, beam(&k, 0.044, 0.62 * h), Finish::Under, 0.9 * self.mm, 6.5 + 9.0 * dip, &steel);
            b.weld(n, self.on(*u), 0.09, 0.045, 16.0);
        }
        b.stage = 3;
        for i in 0..2 {
            let name = ["front", "rear"][i];
            let u = self.base * i as f32;
            if matches!(self.sprung[i], Sprung::Arms) {
                // the wheels hang on arms of their own: only the bevel gears sit here
                let g = at(u, self.gear[i], self.high());
                let end = at(u, 0.5 * self.track[i] - 0.12, self.high());
                b.lump(&format!("{name} axle"), crate::kit::blob(Vec3::new(0.115, 0.112, 0.100)).moved(g).with(&rod(g - Vec3::X * 0.170, g + Vec3::X * 0.170, 0.044)), Finish::Alloy, self.axle_kg[i], &format!("{name} axle"));
                for (side, s) in [("left", 1.0f32), ("right", -1.0)] {
                    let (p, q) = (g + Vec3::X * 0.180 * s, Vec3::new(end.x * s, end.y, end.z));
                    let boot = |c: Vec3| turned(c, Vec3::X * s, &[[-0.045, 0.0], [-0.045, 0.034], [-0.025, 0.046], [-0.012, 0.038], [0.0, 0.048], [0.014, 0.034], [0.030, 0.036], [0.045, 0.020], [0.045, 0.0]], 28);
                    b.inner(&format!("{name} half shaft {side}"), rod(p, q, 0.013).with(&boot(p)).with(&boot(q)), Finish::Black, 4.0, &format!("{name} axle"));
                }
                continue;
            }
            Live { name, u, hub: self.high(), track: self.track[i], gear: self.gear[i], drives: true, steers: i == 0, discs: self.discs[i], sprung: self.sprung[i], kg: self.axle_kg[i], portal: self.portal }.fit(b);
            let group = format!("{name} axle");
            match self.sprung[i] {
                Sprung::Leaves { y, half, up, .. } => {
                    // each eye hangs on the rail, one of them by a shackle
                    let eye = self.high() + up + 0.105 * (half / 0.62f32).powi(2);
                    for d in [-half, half] {
                        let [ry, rh] = self.line(u + d);
                        b.inner(&format!("{name} spring eye {} ~", if d < 0.0 { "ahead" } else { "behind" }), rod(at(u + d, y - 0.045, eye), at(u + d, y + 0.045, eye), 0.020).with(&boxed(at(u + d, 0.5 * (y + ry), 0.5 * (eye + rh - h)), [0.040, 0.5 * (rh - h - eye).abs() + 0.010, 0.016], 0.004)), Finish::Iron, 1.4, &group);
                        b.bolt(&format!("{name} leaf spring ~"), self.on(u + d), at(u + d, 0.5 * (y + ry), 0.5 * (eye + rh)), 60.0);
                    }
                }
                Sprung::Arms => {}
                Sprung::Coils { y, top } => {
                    // a long arm each side leads the axle, a rod across it keeps it in the middle
                    let s = if i == 0 { 1.0f32 } else { -1.0 };
                    let far = u + s * 0.86;
                    let [ry, rh] = self.line(far);
                    let foot = rh - h - 0.030;
                    let arm = Mesh::sweep(&path(&[at(u - s * 0.11, y - 0.10, self.high() + 0.010), at(u + s * 0.11, y - 0.10, self.high() - 0.010), at(u + s * 0.42, 0.5 * (y - 0.10 + ry), 0.5 * (self.high() + foot) - 0.03), at(far, ry, foot)], 0.02), &ellipse(0.017, 0.036, 16), true, false, |_| Vec3::Y, |_| 1.0);
                    b.lump(&format!("{name} axle arm ~"), arm.with(&rod(at(far, ry - 0.05, foot), at(far, ry + 0.05, foot), 0.032)), Finish::Black, 7.5, &group);
                    b.bolt(&format!("{name} axle arm ~"), self.on(far), at(far, ry, foot + 0.03), 60.0);
                    b.inner(&format!("{name} cross rod"), rod(at(u - s * 0.15, 0.46, self.high() + 0.13), at(u - s * 0.15, -0.44, self.high() + 0.07), 0.017), Finish::Black, 3.5, &group);
                    // the cup the coil pushes up against
                    let [ry, rh] = self.line(u);
                    let cup = turned(at(u, y, top - 0.050), Vec3::Y, &[[0.0, 0.088], [0.048, 0.088], [0.054, 0.080], [0.054, 0.0]], 40).with(&boxed(at(u, 0.5 * (y + ry), top + 0.004), [0.5 * (y - ry).abs() + 0.02, 0.004, 0.075], 0.002));
                    b.sheet(&format!("{name} spring cup ~"), cup.with(&Mesh::grid(8, 8, |p, q| at(u - 0.075 + 0.15 * p, ry + w + 0.002, rh - 0.5 * h + (top - rh + 0.5 * h) * q))), Finish::Under, 3.0, 2.6, &steel);
                    b.weld(&format!("{name} spring cup ~"), self.on(u), 0.07, 0.045, 14.0);
                }
            }
        }
        let [u, t] = self.transfer;
        let hub = self.high();
        let out = |s: f32, y: f32| at(u + 0.13 * s, y, t);
        let ball = |p: Vec3| crate::kit::blob(Vec3::splat(0.046)).moved(p);
        let (f0, f1) = (out(-1.0, self.gear[0]), at(0.24, self.gear[0], hub + 0.010));
        b.inner("front prop shaft", rod(f0, f1, 0.027).with(&ball(f0)).with(&ball(f1)), Finish::Under, 7.0, "front axle");
        let (r0, r1) = (out(1.0, self.gear[1]), at(self.base - 0.24, self.gear[1], hub + 0.010));
        b.inner("rear prop shaft", rod(r0, r1, 0.034).with(&ball(r0)).with(&ball(r1)), Finish::Under, 10.0, "rear axle");
    }

    /// Gearbox behind an engine whose crank is `crank` high and ends at `end`, and the transfer
    /// case behind that, all one with the engine.
    pub fn boxes(&self, b: &mut Bench, end: f32, crank: f32, kg: f32) {
        let [u, t] = self.transfer;
        let long = (u - 0.10 - end).max(0.2);
        let bell = turned(at(end, 0.0, crank), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.180], [0.05, 0.182], [0.16, 0.120], [0.5 * long + 0.08, 0.098], [long, 0.090], [long, 0.0]], 36);
        let mut gear = bell.with(&boxed(at(end + 0.16 + 0.35 * long, 0.0, crank - 0.03), [0.092, 0.115, 0.30 * long], 0.02));
        for i in 0..5 {
            gear.add(&boxed(at(end + 0.20 + 0.14 * long * i as f32, 0.0, crank - 0.02), [0.102, 0.118, 0.006], 0.003));
        }
        b.lump("gearbox", gear, Finish::Alloy, 0.5 * kg, "engine");
        let low = 0.5 * (crank + t);
        let side = 0.5 * self.gear[0];
        let case = boxed(at(u, side, low), [side.abs() + 0.105, 0.5 * (crank - t).abs() + 0.110, 0.095], 0.035)
            .with(&turned(at(u - 0.09, self.gear[0], t), Vec3::Z, &[[0.0, 0.0], [0.0, 0.072], [0.03, 0.055], [0.045, 0.0]], 28))
            .with(&turned(at(u + 0.09, self.gear[1], t), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.072], [0.03, 0.055], [0.045, 0.0]], 28));
        b.lump("transfer case", case, Finish::Alloy, 0.5 * kg, "engine");
    }
}

/// The hidden steel of an upright cab: posts and rails that follow the skin from inside.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hut {
    pub skin: fn(Vec3) -> f32,
    /// Floor from here to here, half its width, and its height.
    pub floor: [f32; 4],
    /// How high the tunnel stands over the floor.
    pub hump: f32,
    /// Bulkhead: place, half width, foot and top.
    pub bulkhead: [f32; 4],
    /// The sill's middle: `[y, h]`.
    pub sill: [f32; 2],
    /// Where it starts and ends, clear of the wheels.
    pub sill_run: [f32; 2],
    /// Posts by name, foot first: `[u, h]`, with half their width along the car.
    pub posts: &'static [(&'static str, f32, &'static [[f32; 2]])],
    /// The rail over the doors: `[u, h]`.
    pub rail: &'static [[f32; 2]],
    /// Bows under the roof: name, place, how far out they reach.
    pub bows: &'static [(&'static str, f32, f32)],
    /// Where the roof's sheet lies, to hang the bows from.
    pub roof: f32,
    /// How far inside the skin the posts stand, and how thick they are across the car.
    pub deep: [f32; 2],
    pub steel: [f32; 2],
}

impl Hut {
    /// `deep` inside the side of the skin.
    pub fn within(&self, u: f32, h: f32, deep: f32) -> Vec3 {
        let mut y = 1.2f32;
        // walk in level, so that a post keeps its height
        for _ in 0..60 {
            let d = (self.skin)(at(u, y, h)) + deep;
            if d < 5e-4 { break; }
            y -= (0.8 * d).max(5e-4);
        }
        at(u, y.max(0.05), h)
    }

    /// Under the roof, `deep` below its sheet.
    pub fn under(&self, u: f32, y: f32, deep: f32) -> Vec3 {
        let mut h = self.roof + 0.15;
        for _ in 0..60 {
            let d = (self.skin)(at(u, y, h)) + deep;
            if d < 5e-4 { break; }
            h -= (0.8 * d).max(5e-4);
        }
        at(u, y, h)
    }

    pub fn fit(&self, b: &mut Bench) {
        let (mild, hot) = (metal(1.9e8, 3.2e8, 0.70), metal(self.steel[0], self.steel[1], 0.45));
        let [a, z, half, h] = self.floor;
        let [sy, sh] = self.sill;
        let hump = self.hump;
        b.stage = 0;
        let last = self.posts.iter().map(|p| p.2[0][0]).fold(a, f32::max).min(z);
        let [s0, s1] = self.sill_run;
        b.sheet("sill ~", beam(&[at(s0, sy, sh), at(0.5 * (s0 + s1), sy, sh - 0.002), at(s1, sy, sh)], 0.040, 0.050), Finish::Under, 1.6, 7.5 * (s1 - s0), &hot);
        b.sheet("front floor", floor(a, z, half, h, move |_| hump), Finish::Under, 1.0, 17.0 * half * (z - a), &mild);
        b.weld("sill ~", "front floor", 0.09, 0.045, 9.0);
        let n = ((last - a) / 0.55) as usize;
        for i in 0..n {
            let u = a + (last - a) * (i as f32 + 0.7) / n as f32;
            let name = format!("floor crossmember {}", i + 1);
            b.sheet(&name, cross_rib(u, half - 0.01, 0.05, 0.040, move |y| h - 0.002 + hump * ease(0.22, 0.12, y.abs())), Finish::Under, 1.4, 4.0, &hot);
            b.weld(&name, "front floor", 0.02, 0.045, 7.0);
            if s0 < u && u < s1 {
                b.weld(&name, "sill ~", 0.09, 0.045, 9.0);
            }
        }
        b.stage = 1;
        let [bu, by, b0, b1] = self.bulkhead;
        b.sheet("bulkhead", wall(bu, by, b0, b1), Finish::Paint, 1.1, 16.0 * by * (b1 - b0), &mild);
        b.sheet("scuttle box", beam(&[at(bu + 0.055, -by, b1 - 0.035), at(bu + 0.055, 0.0, b1 - 0.032), at(bu + 0.055, by, b1 - 0.035)], 0.050, 0.034), Finish::Under, 1.2, 8.0, &mild);
        for (x, y, r, kn) in [("front floor", "bulkhead", 0.06, 8.0), ("scuttle box", "bulkhead", 0.07, 8.0)] {
            b.weld(x, y, r, 0.045, kn);
        }
        let rail: Vec<Vec3> = path(&self.rail.iter().map(|p| at(p[0], 0.0, p[1])).collect::<Vec<_>>(), 0.05).into_iter().map(|p| self.within(-p.z, p.y, self.deep[0] - 0.008)).collect();
        b.sheet("roof rail ~", post(&rail, 0.020, 0.020), Finish::Under, 1.4, 2.6 * (rail[0] - rail[rail.len() - 1]).length(), &hot);
        for (i, (name, wide, line)) in self.posts.iter().enumerate() {
            let k: Vec<Vec3> = path(&line.iter().map(|p| at(p[0], 0.0, p[1])).collect::<Vec<_>>(), 0.05).into_iter().map(|p| self.within(-p.z, p.y, self.deep[0])).collect();
            let long: f32 = k.windows(2).map(|w| w[0].distance(w[1])).sum();
            let name = format!("{name} ~");
            b.sheet(&name, post(&k, self.deep[1], *wide), Finish::Under, 1.6, 34.0 * (wide + self.deep[1]) * 2.0 * 0.0016 * 7.8 * long * 3.2, &hot);
            for (to, reach, kn) in [("roof rail ~", 0.07, 10.0), ("roof", 0.08, 7.0)] {
                if k[k.len() - 1].y > self.rail[0][1] - 0.12 {
                    b.weld(&name, to, reach, 0.045, kn);
                }
            }
            if line[0][1] < sh + 0.12 {
                b.weld(&name, "sill ~", 0.09, 0.045, 12.0);
            }
            if i == 0 {
                b.weld(&name, "bulkhead", 0.14, 0.045, 10.0);
                b.weld(&name, "scuttle box", 0.12, 0.045, 10.0);
            }
        }
        b.weld("roof rail ~", "roof", 0.07, 0.045, 7.0);
        for (name, u, half) in self.bows {
            let m = Mesh::grid(8, 54, |s, t| self.under(u + 0.034 * (2.0 * s - 1.0), half * (2.0 * t - 1.0), 0.006 + 0.020 * (s * std::f32::consts::PI).sin()));
            b.sheet(name, m, Finish::Under, 1.0, 2.0, &mild);
            b.weld(name, "roof", 0.045, 0.045, 5.0);
            b.weld(name, "roof rail ~", 0.10, 0.045, 7.0);
        }
    }

    /// Carpet or rubber over the floor, and a cloth roof.
    pub fn line(&self, b: &mut Bench, mat: Finish, roof: [f32; 3]) {
        let [a, z, half, h] = self.floor;
        let hump = self.hump;
        b.stage = 5;
        b.rides("floor mat", Mesh::grid(((z - a) / 0.02) as usize, 80, |s, t| {
            let (u, y) = (a + 0.03 + (z - a - 0.05) * s, (half - 0.02) * (2.0 * t - 1.0));
            at(u, y, h + 0.016 + hump * ease(0.235, 0.125, y.abs()))
        }), mat, 9.0, "front floor");
        b.stage = 6;
        let [a, z, half] = roof;
        b.rides("headlining", Mesh::grid(((z - a) / 0.03) as usize, 44, |s, t| self.under(a + (z - a) * s, half * (2.0 * t - 1.0), 0.052 - 0.004 * (s * 5.0 * std::f32::consts::PI).sin().abs())), Finish::Lining, 2.4, "roof");
    }
}

/// A pair of single seats on their runners, bolted to the floor at `h`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_of_seats(b: &mut Bench, name: &str, u: f32, y: f32, top: f32, floor: f32, w: f32, cover: Finish, kg: f32) {
    let (c, k) = seat(u, y, top, w, 0.48, 0.60, 0.26, 7.0);
    let s = format!("{name} ~");
    b.lump(&format!("{name} cushion ~"), c.with(&boxed(at(u, y, 0.5 * (floor + top) - 0.06), [0.80 * w, (0.5 * (top - floor) - 0.075).max(0.01), 0.19], 0.01)), cover, 0.55 * kg, &s);
    b.lump(&format!("{name} back ~"), k, cover, 0.45 * kg, &s);
    let head = boxed(Vec3::ZERO, [0.62 * w, 0.075, 0.034], 0.028).turned(Quat::from_rotation_x(0.22)).moved(at(u + 0.45, y, top + 0.685));
    b.inner(&format!("{name} head rest ~"), head.with(&rod(at(u + 0.425, y - 0.05, top + 0.53), at(u + 0.45, y - 0.05, top + 0.66), 0.006)).with(&rod(at(u + 0.425, y + 0.05, top + 0.53), at(u + 0.45, y + 0.05, top + 0.66), 0.006)), cover, 0.9, &s);
    let mut run = Mesh::default();
    for d in [-0.78f32, 0.78] {
        run.add(&boxed(at(u, y + d * w, floor + 0.022), [0.018, 0.012, 0.23], 0.003));
    }
    b.inner(&format!("{name} runners ~"), run, Finish::Steel, 2.0, &s);
    for d in [-0.17, 0.17] {
        b.bolt(&format!("{name} cushion ~"), "front floor", at(u + d, y, floor + 0.02), 10.0);
    }
}

/// Belts for one seat: from the post, over the shoulder, to the sill.
pub(crate) fn belt(b: &mut Bench, name: &str, post: Vec3, seat: Vec3, foot: Vec3, on: &str) {
    let l = path(&[post, post.lerp(seat, 0.5) + Vec3::Y * 0.01, seat], 0.03);
    let band = |l: &[Vec3]| Mesh::sweep(l, &[[-0.023, -0.0007], [0.023, -0.0007], [0.023, 0.0007], [-0.023, 0.0007]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0);
    b.rides(name, band(&l).with(&band(&path(&[post, post.lerp(foot, 0.5), foot], 0.04))).with(&boxed(post, [0.012, 0.040, 0.026], 0.006)).with(&boxed(foot + Vec3::Y * 0.07, [0.020, 0.075, 0.045], 0.008)), Finish::Black, 1.2, on);
}

/// A black rubber seal round a flat pane, and the pane itself, let into `on`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pane(b: &mut Bench, n: &str, glass: &Mesh, both: bool, laminated: bool, kg: f32, seal: [f32; 2], on: &str) {
    let m = if both { glass.both() } else { glass.clone() };
    // the way the seal's thickness lies: out of a pane in the side, or one in the back
    let (lo, hi) = m.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let up = if both { Vec3::Y } else if hi.z - lo.z < (hi.x - lo.x).max(0.10) { Vec3::Z } else { Vec3::X };
    let (of, look) = if laminated { (crate::kit::laminated(), Finish::Glass) } else { (crate::kit::toughened(), Finish::Pane) };
    // "front door glass ~" has its seal "front door glass seal ~"
    let ring = if let Some(k) = n.strip_suffix(" ~") { format!("{k} seal ~") } else { format!("{n} seal") };
    b.sheet(n, m.clone().offset(-0.004), look, if laminated { 5.0 } else { 4.0 }, kg, &of);
    let square = [[-0.010, -0.010], [0.010, -0.010], [0.010, 0.010], [-0.010, 0.010]].map(Vec2::from);
    b.caged(&ring, Mesh::sweep(&rim(&m, 380), &ellipse(seal[0], seal[1], 12), true, true, |_| up, |_| 1.0), Mesh::sweep(&rim(&m, 64), &square, true, true, |_| up, |_| 1.0), Finish::Rubber, 1.0, 1.1, &metal(2.2e8, 3.6e8, 0.6));
    b.weld(n, &ring, 0.03, 0.06, 1.8);
    b.weld(&ring, on, 0.05, 0.05, 5.0);
}

fn rim(m: &Mesh, n: usize) -> Vec<Vec3> {
    crate::works::rim_of(m, n)
}

/// An engine with its cylinders upright in a row, as the lump "engine". `front` is the middle of
/// its crank pulley; `n` cylinders `pitch` apart; `kg` the lot. The inlet side is the left.
/// Returns where the block ends, behind the front axle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn straight(b: &mut Bench, front: Vec3, n: usize, pitch: f32, tall: f32, kg: f32, paint: Finish) -> f32 {
    let long = n as f32 * pitch + 0.05;
    let o = |du: f32, y: f32, h: f32| front + Vec3::new(y, h, -du);
    let mid = 0.06 + long * 0.5;
    let e = "engine";
    b.lump("engine block", boxed(o(mid, 0.0, 0.10), [0.100, 0.5 * tall * 0.62, 0.5 * long], 0.02).with(&boxed(o(mid, 0.0, -0.045), [0.135, 0.050, 0.5 * long], 0.02)).with(&boxed(o(mid + 0.05, 0.0, -0.130), [0.105, 0.060, 0.42 * long], 0.03)), paint, 0.56 * kg, e);
    let deck = 0.10 + 0.31 * tall;
    b.lump("cylinder head", boxed(o(mid, 0.0, deck + 0.045), [0.092, 0.045, 0.5 * long], 0.008), paint, 0.17 * kg, e);
    let cover = Mesh::grid(50, 26, |a, t| {
        let (p, w) = (a * 2.0 - 1.0, t * 2.0 - 1.0);
        let k = (1.0 - p.abs().powi(14)).max(0.0).powf(0.4) * (1.0 - w.abs().powi(6)).max(0.0).powf(0.4);
        o(mid - 0.47 * long * p, 0.072 * w, deck + 0.088 + 0.075 * k)
    });
    b.lump("rocker cover", cover.with(&turned(o(0.10 + 0.12 * long, 0.0, deck + 0.158), Vec3::Y, &[[0.0, 0.026], [0.018, 0.028], [0.024, 0.024], [0.026, 0.0]], 28)), Finish::Black, 0.015 * kg, e);
    let mut plugs = Mesh::default();
    let mut leads = Mesh::default();
    let cap = o(mid + 0.02, -0.165, 0.19);
    for i in 0..n {
        let u = 0.06 + pitch * (i as f32 + 0.5) + 0.025;
        let p = o(u, -0.092, deck + 0.040);
        plugs.add(&turned(p, Vec3::new(-0.85, 0.5, 0.0), &[[0.0, 0.012], [0.010, 0.012], [0.012, 0.007], [0.045, 0.008], [0.050, 0.0]], 12));
        leads.add(&Mesh::tube(&path(&[p + Vec3::new(-0.040, 0.024, 0.0), p + Vec3::new(-0.075, 0.030, (u - mid) * 0.25), cap + Vec3::new(0.0, 0.085, 0.0)], 0.01), 0.0038, 8));
    }
    b.inner("spark plugs", plugs, Finish::White, 0.4, e);
    b.inner("plug leads", leads, Finish::Rubber, 0.5, e);
    b.lump("distributor", turned(cap - Vec3::Y * 0.10, Vec3::Y, &[[0.0, 0.0], [0.0, 0.020], [0.05, 0.022], [0.07, 0.042], [0.12, 0.044], [0.155, 0.034], [0.158, 0.0]], 28), Finish::Black, 2.0, e);
    // both manifolds hang on the left
    let (mut inlet, mut ex) = (Mesh::default(), Mesh::default());
    let ports = n.div_ceil(2);
    for i in 0..ports {
        let u = 0.06 + (long - 0.05) * (i as f32 + 0.5) / ports as f32 + 0.025;
        let near = mid + (u - mid) * 0.55;
        inlet.add(&Mesh::tube(&path(&[o(u, 0.090, deck + 0.050), o(u * 0.6 + near * 0.4, 0.150, deck + 0.065), o(near, 0.190, deck + 0.055)], 0.01), 0.021, 14));
        for d in [-0.25f32, 0.25] {
            let v = u + d * (long - 0.05) / ports as f32;
            ex.add(&Mesh::tube(&path(&[o(v, 0.090, deck + 0.022), o(v, 0.135, deck + 0.005), o(v, 0.150, deck - 0.040)], 0.01), 0.020, 14));
        }
    }
    inlet.add(&Mesh::sweep(&[o(mid - 0.30 * long, 0.195, deck + 0.055), o(mid + 0.30 * long, 0.195, deck + 0.055)], &ellipse(0.027, 0.027, 20), true, false, |_| Vec3::Y, |_| 1.0));
    ex.add(&Mesh::sweep(&path(&[o(mid - 0.42 * long, 0.152, deck - 0.045), o(mid + 0.40 * long, 0.152, deck - 0.050), o(mid + 0.52 * long, 0.150, deck - 0.150)], 0.012), &ellipse(0.028, 0.028, 18), true, false, |_| Vec3::X, crate::kit::bullet));
    b.lump("inlet manifold", inlet, Finish::Alloy, 0.025 * kg, e);
    b.lump("exhaust manifold", ex, Finish::Iron, 0.045 * kg, e);
    b.lump("carburettor", boxed(o(mid, 0.200, deck + 0.125), [0.036, 0.050, 0.048], 0.012).with(&turned(o(mid, 0.200, deck + 0.165), Vec3::Y, &[[0.0, 0.034], [0.03, 0.040], [0.035, 0.0]], 28)), Finish::Alloy, 3.0, e);
    b.lump("air cleaner", turned(o(mid, 0.185, deck + 0.205), Vec3::Y, &[[0.0, 0.0], [0.0, 0.080], [0.006, 0.128], [0.016, 0.136], [0.075, 0.136], [0.086, 0.126], [0.092, 0.040], [0.104, 0.014], [0.106, 0.0]], 64), Finish::Black, 3.0, e);
    b.lump("alternator", turned(o(0.02, -0.175, 0.115), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.036], [0.020, 0.036], [0.026, 0.066], [0.130, 0.066], [0.145, 0.042], [0.145, 0.0]], 32), Finish::Alloy, 6.5, e);
    b.lump("starter", rod(o(mid + 0.14 * long, 0.145, -0.015), o(mid + 0.50 * long, 0.145, -0.015), 0.042).with(&rod(o(mid + 0.22 * long, 0.150, 0.060), o(mid + 0.46 * long, 0.150, 0.060), 0.024)), Finish::Black, 8.0, e);
    b.lump("oil filter", turned(o(mid - 0.2 * long, -0.110, 0.060), Vec3::new(-0.8, -0.6, 0.0), &[[0.0, 0.0], [0.0, 0.040], [0.012, 0.047], [0.110, 0.047], [0.122, 0.036], [0.124, 0.0]], 32), Finish::Paint, 0.8, e);
    let pulley = |c: Vec3, r: f32| turned(c, -Vec3::Z, &[[0.0, 0.0], [0.0, r], [0.006, r], [0.010, r - 0.008], [0.014, r], [0.022, r], [0.022, 0.0]], 40);
    b.lump("crank pulley", pulley(front, 0.078).with(&pulley(o(-0.010, 0.0, 0.235), 0.062)).with(&turned(o(0.012, 0.0, 0.235), -Vec3::Z, &[[0.0, 0.055], [0.055, 0.050], [0.060, 0.0]], 28)), Finish::Black, 5.0, e);
    // the belt runs over crank, fan and alternator
    let k = [Vec2::new(0.0, 0.0), Vec2::new(-0.175, 0.115), Vec2::new(0.0, 0.235)];
    let q = [0.076f32, 0.036, 0.060];
    let mut loop_ = vec![];
    for i in 0..3 {
        let (p, r) = (k[i], q[i]);
        let j = (i + 1) % 3;
        let d = (k[j] - p).normalize();
        let out = Vec2::new(d.y, -d.x);
        let side = if out.dot(p - (k[0] + k[1] + k[2]) / 3.0) >= 0.0 { out } else { -out };
        loop_.push(p + side * r);
        loop_.push(k[j] + side * q[j]);
    }
    b.inner("fan belt", bead(&resample(&loop_.iter().map(|p| o(0.004, p.x, p.y)).collect::<Vec<_>>(), 120), 0.0050, 0.0050, true), Finish::Rubber, 0.2, e);
    let mut fan = turned(o(-0.012, 0.0, 0.235), Vec3::Z, &[[0.0, 0.040], [0.030, 0.040], [0.034, 0.0]], 24);
    for i in 0..6 {
        fan.add(&Mesh::grid(8, 6, |a, t| Vec3::new((t - 0.5) * (0.075 + 0.03 * a), 0.035 + 0.165 * a, (t - 0.5) * 0.040)).thick(0.0018).turned(Quat::from_rotation_z(i as f32 * TAU / 6.0)).moved(o(-0.034, 0.0, 0.235)));
    }
    b.inner("fan", fan, Finish::Black, 2.6, e);
    -front.z + mid + 0.5 * long
}

/// A small domed lens on a dark foot, facing along `axis`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn button_lamp(b: &mut Bench, n: &str, mid: Vec3, axis: Vec3, r: f32, tall: f32, finish: Finish, on: &str) {
    b.rides(&format!("{n} foot ~"), turned(mid - axis * 0.002, axis, &[[0.0, r + 0.006], [0.008, r + 0.006], [0.011, r + 0.002], [0.011, r]], 40), Finish::Black, 0.05, on);
    b.rides(&format!("{n} ~"), turned(mid, axis, &[[0.004, r], [0.35 * tall, r], [0.65 * tall, r * 0.93], [0.88 * tall, r * 0.74], [0.97 * tall, r * 0.42], [tall, 0.0]], 48), finish, 0.08, on);
}


/// The steering box on the left rail, with its link to the front axle.
pub(crate) fn steering_box(b: &mut Bench, on: &Ladder, u: f32) {
    let [y, h] = on.line(u);
    let hub = on.high();
    let c = at(u, y - on.half[0] - 0.050, h + 0.02);
    let low = at(u + 0.02, c.x, hub + 0.05);
    b.lump("steering box", boxed(c, [0.044, 0.062, 0.080], 0.018).with(&rod(c, low, 0.017)).with(&rod(low, at(u + 0.17, c.x, hub + 0.03), 0.013)).with(&rod(at(u + 0.17, c.x, hub + 0.03), at(0.15, 0.17 - 0.5 * on.track[0], hub - 0.03), 0.012)), Finish::Black, 13.0, "steering box");
    for d in [-0.045, 0.045] {
        b.bolt_once("steering box", &on.on(u + d).replace('~', "left"), at(u + d, y - on.half[0], h + 0.02), 14.0);
    }
}

/// A flat bar grille: slats across an opening `half` wide between `lo` and `hi`, `n` of them.
pub(crate) fn slats(face: impl Fn(f32, f32) -> Vec3, half: f32, lo: f32, hi: f32, n: usize, tall: f32, deep: f32) -> Mesh {
    let mut m = Mesh::default();
    for i in 0..n {
        let h = lo + (hi - lo) * (i as f32 + 0.5) / n as f32;
        let l: Vec<Vec3> = (0..=16).map(|k| face(half * (k as f32 / 8.0 - 1.0), h)).collect();
        m.add(&Mesh::sweep(&l, &[[-deep, -tall], [deep * 0.6, -tall], [deep, -0.4 * tall], [deep, 0.4 * tall], [deep * 0.6, tall], [-deep, tall]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    m
}

/// The inner wing: up from the rail, round the top of the wheel, out to the wing's edge.
pub(crate) fn apron(u: [f32; 2], y: [f32; 2], h: [f32; 3], out: f32) -> Mesh {
    Mesh::grid(((u[1] - u[0]) / 0.022) as usize, 26, |s, t| {
        let v = u[0] + (u[1] - u[0]) * s;
        let (y, h) = if t < 0.65 { let k = t / 0.65; (y[0] + (y[1] - y[0]) * k, h[0] + (h[1] - h[0]) * k) } else { let k = (t - 0.65) / 0.35; (y[1] + (out - y[1]) * k, h[1] + (h[2] - h[1]) * k) };
        at(v, y, h)
    })
}

/// The panel that holds the radiator, with a hole for its air.
pub(crate) fn support(u: f32, half: f32, h: [f32; 2], hole: [f32; 3]) -> Mesh {
    Mesh::grid(((h[1] - h[0]) / 0.018) as usize, (half * 104.0) as usize, |s, t| at(u, half * (2.0 * t - 1.0), h[0] + (h[1] - h[0]) * s))
        .drop(|p| (p.x.abs() - hole[0]).max(hole[1] - p.y).max(p.y - hole[2]))
        .hem(0.004, 0.028, |p| p.x.abs() < half - 0.01)
}

/// A lever on the floor with its knob and gaiter.
pub(crate) fn lever(foot: Vec3, top: Vec3) -> Mesh {
    let mid = foot.lerp(top, 0.55) + Vec3::Z * 0.02;
    Mesh::tube(&path(&[foot, mid, top], 0.01), 0.0065, 12).with(&crate::kit::blob(Vec3::new(0.021, 0.025, 0.021)).moved(top)).with(&turned(foot, Vec3::Y, &[[0.0, 0.062], [0.012, 0.055], [0.022, 0.050], [0.034, 0.038], [0.044, 0.034], [0.060, 0.020], [0.085, 0.012], [0.087, 0.0]], 28))
}

/// A bent line walked in short steps, its corners rounded by `r`.
pub(crate) fn bend(k: &[Vec2], r: f32) -> Vec<Vec2> {
    let mut l = vec![k[0]];
    for w in k.windows(3) {
        let far = |a: Vec2| r.min(0.45 * a.length());
        let (a, c) = (w[0] - w[1], w[2] - w[1]);
        let (a, c) = (a.normalize() * far(a), c.normalize() * far(c));
        for i in 0..=6 {
            let t = i as f32 / 6.0;
            l.push(w[1] + a * (1.0 - t) * (1.0 - t) + c * t * t);
        }
    }
    l.push(k[k.len() - 1]);
    l
}

/// A square lamp: ribbed lens, mirror behind it, dark rim. `out` faces away from the car.
#[allow(clippy::too_many_arguments)]
pub(crate) fn square_lamp(b: &mut Bench, n: &str, c: Vec3, half: [f32; 2], out: f32, lens: Finish, on: &str) {
    b.rides(&format!("{n} ~"), Mesh::grid(30, 40, |s, t| {
        let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        c + Vec3::new(half[0] * p, half[1] * r, out * (0.012 * ((1.0 - p.powi(10)) * (1.0 - r.powi(10))).max(0.0).powf(0.4) + 0.0009 * (p * half[0] * 420.0).sin()))
    }), lens, 0.35, on);
    b.rides(&format!("{n} reflector ~"), Mesh::grid(20, 24, |s, t| {
        let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        c + Vec3::new(half[0] * p, half[1] * r, -out * (0.004 + 0.030 * (1.0 - p * p) * (1.0 - r * r)))
    }), Finish::Mirror, 0.10, on);
    let k = [[-1.0f32, -1.0f32], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|w| c + Vec3::new((half[0] + 0.003) * w[0], (half[1] + 0.003) * w[1], 0.0));
    b.rides(&format!("{n} rim ~"), bead(&resample(&k, 120), 0.0050, 0.0080, true), Finish::Black, 0.1, on);
}
