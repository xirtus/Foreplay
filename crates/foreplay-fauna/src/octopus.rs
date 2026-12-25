// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The giant Pacific octopus: a head with a sack behind it on a skirt of
//! eight arms. It has no bone; its joints are places in the flesh that
//! [`foreplay_motion::animal::arms`] moves.
//!
//! At rest the mouth is the middle, `y` is up, the first pair of arms points
//! ahead along `z`, its left is `x`, and the arms lie dead straight on the
//! level. Metres.
//!
//! Measured: web up to a quarter of the arms, the first three pairs of one
//! length and the fourth shorter, three or four horns over each eye (FAO Species
//! Catalogue 3, Roper 1984); some 280 suckers in two rows on an arm; thickness of
//! arms and web, sucker, eye and siphon against each other from photographs
//! (iNaturalist, viewed only).

use crate::coat::smooth;
use crate::decapod::{cloud, dots};
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::lids::Eyeball;
use crate::shape::{cut, egg, hash, join, limb, nets};
use bevy_math::{Mat3, Quat, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::arms::{Built, Going, Octopus as Moves};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

/// Joints of the body, before those of the arms: the middle, where the sack
/// begins, half way along it, the head and the siphon.
pub const ROOT: usize = 0;
pub const MANTLE: usize = 1;
pub const TIP: usize = 2;
pub const HEAD: usize = 3;
pub const SIPHON: usize = 4;
pub const FIRST: usize = 5;
/// Joints of one arm.
pub const JOINTS: usize = 24;

/// One kind of them.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// Length of each pair of arms, from the front.
    pub arms: [f32; 4],
    /// Half as thick as an arm is at its root and at its tip.
    pub thick: [f32; 2],
    /// How far from the mouth the arms begin.
    pub root: f32,
    /// How far out the web reaches between two arms, and along one.
    pub web: [f32; 2],
    /// How far a sucker stands from the next in its row, against the
    /// thickness of the arm, and how wide it is against that.
    pub row: f32,
    pub sucker: f32,
}

pub static GIANT: Plan = Plan {
    name: "octopus",
    arms: [0.80, 0.80, 0.80, 0.72],
    thick: [0.0290, 0.0012],
    root: 0.045,
    web: [0.250, 0.38],
    row: 0.66,
    sucker: 0.90,
};

pub static ALL: &[&Plan] = &[&GIANT];

#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}

/// The way the sack leans at rest, back from the head.
const LEAN: Vec3 = Vec3::new(0.0, 0.64, -0.768);
const NECK: Vec3 = Vec3::new(0.0, 0.088, -0.026);
const EYE: Vec3 = Vec3::new(0.0410, 0.0945, 0.006);
/// Its ball, and half the opening of the lids.
const BALL: f32 = 0.0118;
const OPEN: [f32; 2] = [0.0086, 0.0078];
const SPOUT: Vec3 = Vec3::new(0.0, 0.066, -0.040);
const JET: Vec3 = Vec3::new(0.0, -0.10, -1.0);

fn gaze() -> Vec3 {
    vec3(0.93, 0.26, 0.24).normalize()
}

fn mirror(p: Vec3) -> Vec3 {
    vec3(p.x.abs(), p.y, p.z)
}

/// What the skin is like at a place.
#[derive(Clone, Copy, Debug)]
struct Hide {
    colour: Vec3,
    rough: f32,
    /// Out from the smooth form, in metres, and how far that leans.
    lift: f32,
    hang: Vec3,
}

/// The body at rest, with the way its joints are turned there.
#[derive(Clone, Debug)]
pub struct Octopus {
    pub plan: &'static Plan,
    pub body: Body,
    turns: Vec<Quat>,
}

/// How it is now: a [`Pose`], and how thick each joint is against rest.
#[derive(Clone, Debug)]
pub struct Posture {
    pub pose: Pose,
    pub thick: Vec<f32>,
}

impl Plan {
    /// The horns over the left eye, the longest first: foot, point, and half
    /// as thick as each is.
    #[must_use]
    pub fn horns() -> [[Vec3; 3]; 4] {
        let horn = |foot: [f32; 3], way: [f32; 3], long: f32, foot_r: f32, tip_r: f32| {
            let foot = Vec3::from(foot);
            let way = Vec3::from(way).normalize();
            [foot, foot + way * (long - tip_r), vec3(foot_r, tip_r, 0.0)]
        };
        [
            horn(
                [0.033, 0.117, 0.008],
                [0.30, 1.0, 0.12],
                0.036,
                0.0076,
                0.0044,
            ),
            horn(
                [0.031, 0.110, 0.024],
                [0.25, 0.75, 0.75],
                0.013,
                0.0044,
                0.0024,
            ),
            horn(
                [0.031, 0.112, -0.013],
                [0.30, 0.9, -0.45],
                0.010,
                0.0042,
                0.0022,
            ),
            horn(
                [0.017, 0.114, 0.012],
                [0.10, 1.0, 0.25],
                0.010,
                0.0040,
                0.0019,
            ),
        ]
    }

    /// The end of the siphon.
    #[must_use]
    pub fn siphon() -> Vec3 {
        SPOUT + JET.normalize() * 0.052
    }

    /// A place on the sack, `along` it from the neck and `round` it from the
    /// back, a quarter on its left.
    #[must_use]
    pub fn sack_at(&self, along: f32, round: f32) -> Vec3 {
        let (s, c) = round.sin_cos();
        let way = Vec3::X * s + vec3(0.0, -LEAN.z, LEAN.y) * c;
        let mid = NECK + LEAN * 0.205 * along;
        let mut far = 0.0;
        while self.sack(mid + way * far) < 0.0 && far < 0.2 {
            far += 0.0005;
        }
        mid + way * far
    }

    /// Which way arm `k` goes: left and right in turn, from the front.
    #[must_use]
    pub fn out(k: usize) -> Vec3 {
        let a = (0.5 + (k / 2) as f32) * PI / 4.0 * if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        vec3(a.sin(), 0.0, a.cos())
    }

    /// Half as thick as arm `k` is, `along` it from 0 to 1.
    #[must_use]
    pub fn round(&self, along: f32) -> f32 {
        let [a, b] = self.thick;
        b + (a - b) * (1.0 - along).clamp(0.0, 1.0).powf(1.12)
    }

    /// Its arms, for [`Moves::new`].
    #[must_use]
    pub fn built(&self) -> Vec<Built> {
        (0..8)
            .map(|k| {
                let gaps: Vec<f32> = (0..JOINTS as i32 - 1).map(|i| 0.93f32.powi(i)).collect();
                let much = self.arms[k / 2] / gaps.iter().sum::<f32>();
                Built {
                    root: Self::out(k) * self.root,
                    out: Self::out(k),
                    gaps: gaps.iter().map(|g| g * much).collect(),
                }
            })
            .collect()
    }

    /// Length of the body without its arms.
    #[must_use]
    pub fn trunk(&self) -> f32 {
        0.30
    }

    fn joints(&self) -> (Vec<Vec3>, Vec<Quat>) {
        let mut at = vec![
            Vec3::ZERO,
            NECK,
            NECK + LEAN * 0.105,
            vec3(0.0, 0.055, 0.0),
            SPOUT,
        ];
        let mut turn = vec![Quat::IDENTITY; FIRST];
        for b in self.built() {
            let mut far = 0.0;
            for i in 0..JOINTS {
                at.push(b.root + b.out * far);
                turn.push(Quat::from_rotation_arc(Vec3::Z, b.out));
                far += b.gaps.get(i).unwrap_or(&0.0);
            }
        }
        (at, turn)
    }

    /// The nearest arm, the next one, how far `p` is round from the first of
    /// them (0 on it, 1 half way to the next) and out from the mouth.
    fn sector(p: Vec3) -> (usize, usize, f32, f32) {
        let a = p.x.atan2(p.z);
        let side = usize::from(a < 0.0);
        let x = a.abs() / (PI / 4.0) - 0.5;
        let near = x.round().clamp(0.0, 3.0);
        let off = x - near;
        let other = near + if off < 0.0 { -1.0 } else { 1.0 };
        let id = |i: f32| {
            // Over the front or the back lies the one of the other side.
            if i < 0.0 {
                1 - side
            } else if i > 3.0 {
                6 + 1 - side
            } else {
                2 * i as usize + side
            }
        };
        (id(near), id(other), 2.0 * off.abs(), p.with_y(0.0).length())
    }

    fn arm(&self, k: usize, p: Vec3) -> f32 {
        let out = Self::out(k);
        let z = p.dot(out);
        let x = (p - out * z).with_y(0.0).length();
        let a = (z - self.root) / self.arms[k / 2];
        let r = self.round(a.max(0.0));
        // Flat below, where the suckers stand.
        let y = p.y + 0.10 * r;
        let y = if y < 0.0 { y * 1.18 } else { y * 0.98 };
        (x.hypot(y) - r).max(-z)
    }

    /// How far it is to the skin, without its folds and warts.
    fn far(&self, p: Vec3) -> f32 {
        let (a, b, u, rho) = Self::sector(p);
        let q = mirror(p);
        let mut d = join(self.arm(a, p), self.arm(b, p), 0.012);
        // The web: a sheet from arm to arm, cut in bows.
        let of = |k: usize| {
            let along = ((rho - self.root) / self.arms[k / 2]).max(0.0);
            vec2(self.round(along), 1.05 - 0.10 * (k / 2) as f32 / 3.0)
        };
        // Half way both arms have the same say.
        let both = of(a).lerp(of(b), 0.5 * u * u);
        let r = both.x;
        let [mid, ridge] = self.web;
        let mid = mid * both.y;
        let edge = mid + (ridge - mid) * (1.0 - u).powf(2.4);
        let high = 0.30 * r - 0.006 * (1.0 - (1.0 - u).powi(2)) * smooth(0.05, 0.15, rho);
        let sheet = ((p.y - high).abs() - 0.0026).max((rho - edge) * 0.75);
        d = join(d, sheet, 0.016);
        // The crown that carries the head.
        d = join(
            d,
            egg(p - vec3(0.0, 0.008, 0.0), vec3(0.072, 0.030, 0.072)),
            0.020,
        );
        d = join(
            d,
            limb(
                p,
                vec3(0.0, 0.012, 0.0),
                vec3(0.0, 0.080, -0.002),
                0.062,
                0.041,
            )
            .max(-0.004 - p.y),
            0.040,
        );
        if p.y > 0.005 {
            let head = egg(p - vec3(0.0, 0.086, 0.0), vec3(0.047, 0.032, 0.040));
            d = join(d, head, 0.022);
            // The siphon lies free under it.
            let way = JET.normalize();
            let room = limb(p, SPOUT, SPOUT + way * 0.080, 0.0250, 0.0250);
            d = join(d, cut(self.sack(p), room, 0.006), 0.012);
            d = join(d, self.sight(q), 0.012);
            d = self.lids(q, d);
        }
        // The mouth, with a lip round it.
        let ring = vec2(rho - 0.0125, p.y + 0.0235).length() - 0.0040;
        d = join(d, ring, 0.004);
        cut(
            d,
            egg(p - vec3(0.0, -0.028, 0.0), vec3(0.0085, 0.016, 0.0085)),
            0.003,
        )
    }

    /// The sack of the guts, and the gap where it breathes.
    fn sack(&self, p: Vec3) -> f32 {
        let q = p - NECK;
        let z = q.dot(LEAN);
        let up = vec3(0.0, -LEAN.z, LEAN.y);
        let (x, y) = (q.x, q.dot(up));
        let local = vec3(x, y + 0.006, z - 0.114);
        // Broad behind the middle, drawn to a soft point at the end.
        let t = (local.z / 0.125).clamp(-1.0, 1.0);
        let wide = 1.0 + 0.16 * t - 0.20 * t * t * t.max(0.0);
        let d = egg(local / vec3(wide, wide, 1.0), vec3(0.092, 0.087, 0.132));
        let neck = limb(p, NECK - LEAN * 0.010, NECK + LEAN * 0.035, 0.036, 0.046);
        let d = join(d, neck, 0.030);
        // The rim of the sack stands off the neck below and at its sides.
        let round = x.abs().atan2(y);
        let slot = (z - 0.026 - 0.010 * round.cos()).abs()
            - 0.0026
            - 0.0060 * smooth(1.3, 1.7, round) * smooth(2.6, 2.2, round);
        // A shallow bag, and lower down only a crease.
        let deep = -0.0025 - 0.0085 * smooth(2.5, 2.0, round) - d;
        let below = 0.016 * (1.15 - round);
        cut(d, slot.max(deep).max(below), 0.005)
    }

    /// The hills that its eyes sit on, and the horns over them.
    fn sight(&self, q: Vec3) -> f32 {
        let mut d = egg(q - vec3(0.033, 0.0955, 0.005), vec3(0.021, 0.021, 0.024));
        for [foot, tip, r] in Self::horns() {
            // Flat, like a leaf, and a little bent.
            let x = q - foot;
            let long = (tip - foot).length();
            let up = (x.dot(tip - foot) / (long * long)).clamp(0.0, 1.0);
            let x = q + Vec3::Z * 0.0022 * (up * PI).sin();
            let flat = vec3((x.x - foot.x) * 1.35 + foot.x, x.y, x.z);
            d = join(d, limb(flat, foot, tip, r.x, r.y) / 1.2, 0.007);
        }
        d
    }

    /// Lids that lie on the ball.
    fn lids(&self, q: Vec3, d: f32) -> f32 {
        let e = q - EYE;
        let far = e.length();
        if far > 0.030 {
            return d;
        }
        let g = gaze();
        let up = (Vec3::Y - g * g.y).normalize();
        let side = up.cross(g);
        let (x, y, z) = (e.dot(side), e.dot(up), e.dot(g));
        let out = (x / OPEN[0]).abs().powf(2.6) + (y / OPEN[1]).abs().powf(2.6);
        let out = out.powf(1.0 / 2.6);
        let rim = smooth(2.3, 1.1, out) * smooth(0.0, 0.006, z);
        let shell = far - BALL - 0.0019;
        let mut d = d + (shell - d) * rim;
        // Rings of soft folds round the opening.
        d -= 0.0003 * (-((out - 1.25) / 0.14).powi(2)).exp() * rim;
        let slit = ((out - 1.0) * OPEN[1] * 0.9).max(-z);
        cut(d, slit, 0.0016).max(BALL + 0.0001 - far)
    }

    /// Which joints hold a place at rest.
    fn held(&self, at: &[Vec3], p: Vec3) -> ([u8; 4], [f32; 4]) {
        let (a, b, u, rho) = Self::sector(p);
        let mut all: Vec<(usize, f32)> = Vec::with_capacity(8);
        // Evenly, so that the web never folds through itself.
        let share = 0.5 * ((u - 0.08) / 0.92).max(0.0);
        for (k, w) in [(a, 1.0 - share), (b, share)] {
            if w < 1e-3 {
                continue;
            }
            let first = FIRST + k * JOINTS;
            // On the web the way out counts, on the arm the way along it.
            let along = rho.lerp_to(p.dot(Self::out(k)), 1.0 - smooth(0.2, 0.6, u));
            let z = along - self.root;
            if z <= 0.0 {
                let f = smooth(0.35, 1.0, along / self.root);
                all.push((ROOT, w * (1.0 - f)));
                all.push((first, w * f));
                continue;
            }
            let far = |i: usize| (at[first + i] - at[first]).length();
            let i = (0..JOINTS - 1).rposition(|i| far(i) <= z).unwrap_or(0);
            let f = ((z - far(i)) / (far(i + 1) - far(i))).clamp(0.0, 1.0);
            all.push((first + i, w * (1.0 - f)));
            all.push((first + i + 1, w * f));
        }
        // The head stands over the arms, the sack leans from it.
        let head = smooth(0.022, 0.060, p.y) * smooth(0.16, 0.10, rho).max(smooth(0.05, 0.07, p.y));
        let z = (p - NECK).dot(LEAN);
        let sack = smooth(0.012, 0.050, z) * smooth(0.045, 0.075, p.y);
        let tip = smooth(0.050, 0.150, z);
        for w in &mut all {
            w.1 *= 1.0 - head;
        }
        all.push((HEAD, head * (1.0 - sack)));
        all.push((MANTLE, head * sack * (1.0 - tip)));
        all.push((TIP, head * sack * tip));
        let mut one: Vec<(usize, f32)> = Vec::with_capacity(8);
        for (j, w) in all {
            if let Some(o) = one.iter_mut().find(|o| o.0 == j) {
                o.1 += w;
            } else {
                one.push((j, w));
            }
        }
        // Four at most. The fifth is taken from all, so that no two neighbours
        // on the skin part where one takes the place of another.
        one.sort_by(|a, b| b.1.total_cmp(&a.1));
        let fifth = one.get(4).map_or(0.0, |o| o.1);
        one.truncate(4);
        for o in &mut one {
            o.1 -= fifth;
        }
        let sum: f32 = one.iter().map(|o| o.1).sum();
        let (mut ids, mut much) = ([0u8; 4], [0.0; 4]);
        for (i, (j, w)) in one.into_iter().enumerate() {
            (ids[i], much[i]) = (j as u8, w / sum);
        }
        (ids, much)
    }

    /// Colour and relief of the skin at `p`, `n` the way out there.
    fn hide(&self, p: Vec3, n: Vec3) -> Hide {
        let q = p * 1000.0;
        let (_, _, u, rho) = Self::sector(p);
        let big = cloud(q * 0.018);
        let mid = cloud(q * 0.060);
        let fine = cloud(q * 0.32);
        let under = smooth(0.15, -0.45, n.y) * smooth(0.012, 0.002, p.y);
        let z = (p - NECK).dot(LEAN);
        let sack = smooth(0.020, 0.055, z) * smooth(0.045, 0.075, p.y);
        let e = mirror(p) - EYE;
        let bald = smooth(0.026, 0.017, e.length());
        let horn = Self::horns()
            .iter()
            .map(|h| limb(mirror(p), h[0], h[1], h[2].x, h[2].y))
            .fold(1.0, f32::min);
        let horn = smooth(0.005, 0.0, horn);
        // Warts of three sizes. The great ones are leaves that hang over.
        let bend = vec3(mid, cloud(q * 0.070 + 21.0), cloud(q * 0.055 + 9.0)) * 5.0;
        let long = LEAN * (0.35 * sack * (q + bend).dot(LEAN));
        let great = mounds((q + bend + long) / 23.0, [0.50, 0.20], 0.10);
        let middling = mounds((q + 0.4 * bend + 5.0) / 10.5, [0.60, 0.16], 0.30);
        let lesser = mounds((q + 0.4 * bend) / 5.6, [0.62, 0.10], 0.35);
        let fines = mounds(q / 2.3, [0.60, 0.05], 0.5);
        let out = (rho - self.root) / self.arms[0];
        let arm = smooth(0.05, 0.12, rho) * (1.0 - sack);
        let bare = (1.0 - under) * (1.0 - bald) * (1.0 - 0.8 * horn);
        let leaf = great * bare * (0.25 + 0.75 * sack) * (1.0 - 0.9 * arm);
        let much = bare * smooth(0.80, 0.08, out) * (1.0 - 0.35 * leaf);
        let wart = (lesser * 0.75).max(middling * (1.0 - 0.5 * arm)) * much;
        // Small leaves stand on the arms and the web too, most over the arms.
        let spike = mounds((q + 0.5 * bend + 11.0) / 14.0, [0.46, 0.16], 0.10);
        let spike = spike * arm * much * (1.0 - 0.55 * smooth(0.25, 0.8, u));
        let grain = fines * bare * smooth(0.8, 0.3, out);
        // Loose skin lies in folds along the sack, and in wrinkles below.
        let round = p.x.atan2((p - NECK).dot(vec3(0.0, -LEAN.z, LEAN.y)));
        let folds = (round * 13.0 + 2.6 * mid + 1.4 * big).sin() * sack * bare;
        // On its sides and below the folds stand up as shelves with a wavy,
        // pale brim, each in lobes.
        // They run level when the sack hangs, not along it.
        let run = 7.0 * round.abs() + 45.0 * z + 1.3 * cloud(q * 0.022 + 5.0) + 0.55 * mid;
        let brim = (0.5 + 0.5 * (run * TAU / 1.25).sin()).powf(2.2);
        let lobe = 0.15 + 0.85 * smooth(-0.30, 0.30, cloud(q * 0.085 + 13.0));
        let shelf = brim * lobe * sack * bare * smooth(0.30, 0.90, round.abs());
        // And in long ones out along the web and the arms.
        let turn = p.x.atan2(p.z);
        let wave =
            (turn * 34.0 + 3.0 * mid + 2.0 * big).sin() + 0.5 * (turn * 71.0 + 4.0 * mid).sin();
        let ridges = wave
            * smooth(0.060, 0.090, rho)
            * smooth(0.27, 0.15, rho)
            * (1.0 - sack)
            * smooth(0.06, 0.03, p.y);
        let small = cloud(vec3(q.x, q.y * 0.6, q.z) * 0.55);
        let lift = 0.0200 * leaf * leaf * (1.0 - 0.55 * shelf)
            + 0.0095 * shelf
            + 0.0030 * wart * (1.0 - 0.7 * sack)
            + 0.0110 * spike
            + 0.00060 * grain
            + 0.0011 * folds * folds.abs()
            + 0.0011 * ridges
            - 0.00035 * smooth(0.18, 0.0, small.abs()) * (1.0 - bald);
        // Brick red with a dark net, pale points, and orange below.
        let brick = vec3(0.255, 0.038, 0.021);
        let wine = vec3(0.115, 0.014, 0.010);
        let rust = vec3(0.350, 0.072, 0.032);
        let mut c = brick.lerp(wine, 0.75 * smooth(-0.05, 0.45, mid + 0.5 * big));
        c = c.lerp(rust, 0.7 * smooth(0.0, 0.5, -mid + 0.4 * big));
        let net = smooth(0.25, 0.0, lesser.max(middling)) * bare;
        c = c.lerp(wine * 0.6, 0.55 * net);
        let pale = vec3(0.50, 0.235, 0.095);
        c = c.lerp(
            pale,
            (0.45 * smooth(0.55, 1.0, leaf) + 0.25 * smooth(0.55, 1.0, wart))
                .max(0.88 * smooth(0.12, 0.70, shelf) * smooth(0.8, 1.7, round.abs())),
        );
        // Cloudy, cream and wine, over head and sack; tan round the eye.
        let above = smooth(0.040, 0.070, p.y);
        let cloudy = cloud(vec3(q.x, q.y * 1.4, q.z) * 0.085 + 31.0) + 0.35 * fine;
        c = c.lerp(
            vec3(0.56, 0.360, 0.235),
            0.42 * smooth(0.15, 0.50, cloudy)
                * (0.12 + 0.88 * above)
                * (1.0 - 0.75 * sack)
                * (1.0 - under),
        );
        c = c.lerp(wine, 0.60 * smooth(-0.08, -0.42, cloudy) * (1.0 - under));
        c = c.lerp(
            vec3(0.46, 0.185, 0.080),
            0.55 * smooth(0.034, 0.016, e.length()),
        );
        c = c.lerp(vec3(0.34, 0.150, 0.095), 0.6 * horn);
        // A pale streak runs down from the eye.
        let streak = smooth(0.016, 0.004, (e.z + 0.15 * e.y).abs())
            * smooth(-0.065, -0.020, e.y)
            * smooth(-0.008, -0.018, e.y)
            * smooth(0.0, 0.25, fine + mid);
        c = c.lerp(vec3(0.60, 0.42, 0.33), 0.75 * streak);
        let low = vec3(0.60, 0.215, 0.125).lerp(vec3(0.46, 0.130, 0.080), smooth(-0.2, 0.4, mid));
        c = c.lerp(low, under);
        // The brim of the lids is white.
        let lid = smooth(BALL + 0.0022, BALL + 0.0014, e.length());
        c = c.lerp(vec3(0.78, 0.68, 0.58), 0.9 * lid);
        // So is the inside of the sack.
        let around = p.x.abs().atan2((p - NECK).dot(vec3(0.0, -LEAN.z, LEAN.y)));
        let slot = (z - 0.026 - 0.010 * around.cos()).abs()
            - 0.0026
            - 0.0060 * smooth(1.3, 1.7, around) * smooth(2.6, 2.2, around);
        let inner = smooth(0.0010, 0.0002, slot)
            * smooth(0.5, 0.9, n.dot(LEAN).abs()).max(smooth(0.0, -0.002, slot))
            // The back of the neck grows on to the sack without a gap.
            * smooth(1.15, 1.35, around)
            * above.max(sack);
        c = c.lerp(vec3(0.80, 0.80, 0.82), 0.92 * inner);
        // Along the arms it is darker above, lighter to the sides.
        c = c.lerp(
            rust * 1.1,
            0.35 * arm * smooth(0.75, 0.1, n.y) * (1.0 - under),
        );
        c = c.lerp(
            wine * 1.4,
            0.35 * smooth(0.4, 0.9, u) * smooth(0.3, 0.1, rho) * (1.0 - under) * arm,
        );
        c *= 1.0 + 0.22 * fine + 0.12 * small;
        c *= 1.0 - (0.28 + 0.30 * smooth(-0.1, 0.4, mid + 0.4 * fine)) * arm * (1.0 - under);
        // Fine dots of colour.
        let dot = smooth(0.42, 0.20, dots(q / 0.62).0);
        c = (c * 1.10).lerp(c * vec3(0.62, 0.42, 0.36), 0.6 * dot);
        let outward = vec3(p.x, 0.0, p.z).normalize_or(Vec3::Z);
        let down = (LEAN - n * n.dot(LEAN)).normalize_or(Vec3::Z);
        Hide {
            colour: c.max(Vec3::splat(0.004)),
            rough: 0.46 + 0.08 * leaf,
            lift,
            hang: down * 0.15 * leaf - Vec3::Y * 0.25 * shelf - outward * 0.55 * spike,
        }
    }

    /// Grown: `fine` is 1 in a game and 6 or more in a portrait.
    #[must_use]
    pub fn body(&'static self, fine: f32) -> Octopus {
        let (rest, turns) = self.joints();
        let mut heap = Heap {
            plan: self,
            rest: &rest,
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        heap.trunk(fine);
        for k in 0..8 {
            heap.arm(k, fine);
        }
        for k in 0..8 {
            heap.suckers(k, fine);
        }
        heap.siphon(fine);
        heap.beak(fine);
        let mut eyes = Vec::new();
        for side in [1.0f32, -1.0] {
            let flip = vec3(side, 1.0, 1.0);
            let from = heap.indices.len();
            heap.ball(EYE * flip, gaze() * flip, fine);
            let g = gaze() * flip;
            eyes.push(Eyeball {
                who: AnimalEye::Octopus,
                bone: HEAD,
                at: EYE * flip,
                gaze: g,
                up: (Vec3::Y - g * g.y).normalize(),
                radius: BALL,
                indices: from..heap.indices.len(),
            });
        }
        let (vertices, indices) = (heap.vertices, heap.indices);
        Octopus {
            plan: self,
            body: Body {
                vertices,
                indices,
                rest,
                eyes,
                ..Body::default()
            },
            turns,
        }
    }
}

trait Lerp {
    fn lerp_to(self, to: f32, t: f32) -> f32;
}

impl Lerp for f32 {
    fn lerp_to(self, to: f32, t: f32) -> f32 {
        self + (to - self) * t
    }
}

/// Where the net of the trunk ends and arms go on as tubes.
const SEAM: f32 = 0.385;

struct Heap<'a> {
    plan: &'static Plan,
    rest: &'a [Vec3],
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Heap<'_> {
    fn vertex(&self, pos: Vec3, h: &Hide, held: ([u8; 4], [f32; 4])) -> Vertex {
        Vertex {
            pos,
            normal: Vec3::ZERO,
            colour: h.colour,
            rough: h.rough,
            hair: 0.0,
            grain: Vec3::Z,
            loose: 0.0,
            bones: held.0,
            weights: held.1,
        }
    }

    /// Ways out from the faces, from vertex `from` and index `first` on.
    fn smooths(&mut self, from: usize, first: usize) {
        for f in self.indices[first..].chunks_exact(3) {
            let [a, b, c] = [f[0], f[1], f[2]].map(|i| self.vertices[i as usize].pos);
            let n = (b - a).cross(c - a);
            for i in f {
                self.vertices[*i as usize].normal += n;
            }
        }
        for v in &mut self.vertices[from..] {
            v.normal = v.normal.normalize_or(Vec3::Y);
        }
    }

    fn trunk(&mut self, fine: f32) {
        let plan = self.plan;
        let far = |p: Vec3| {
            // Cut off where the arms go on.
            plan.far(p).max(p.with_y(0.0).length() - SEAM - 0.004)
        };
        // Those of a portrait are split once more.
        let split = fine > 2.0;
        let cell = 0.0046 / fine.sqrt() * if split { 1.25 } else { 1.0 };
        let (low, high) = (vec3(-0.40, -0.048, -0.40), vec3(0.40, 0.26, 0.40));
        let skin = nets(low, high, cell, &far);
        let mut p = skin.p;
        let mut tris: Vec<[usize; 3]> = skin.tris;
        if split {
            let mut half: HashMap<(usize, usize), usize> = HashMap::new();
            let mut more = Vec::with_capacity(tris.len() * 4);
            for t in tris {
                let m = [0, 1, 2].map(|i| {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    *half.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        p.push(0.5 * (p[a] + p[b]));
                        p.len() - 1
                    })
                });
                more.extend([
                    [t[0], m[0], m[2]],
                    [m[0], t[1], m[1]],
                    [m[2], m[1], t[2]],
                    [m[0], m[1], m[2]],
                ]);
            }
            tris = more;
        }
        let (from, first) = (self.vertices.len(), self.indices.len());
        let step = 0.0006f32.max(0.3 * cell);
        let (rest, seam) = (self.rest, SEAM);
        let made = spread(&p, |&p| {
            let n = crate::shape::slope(&far, p, step);
            let p = p - n * far(p).clamp(-cell, cell);
            let h = plan.hide(p, n);
            // Still where the tubes begin.
            let k = smooth(seam, seam - 0.02, p.with_y(0.0).length()).max(0.0);
            let _ = k;
            (p, n, h, plan.held(rest, p))
        });
        let mut keep = Vec::with_capacity(made.len());
        for (p, n, h, held) in made {
            keep.push(p.with_y(0.0).length() < seam);
            let v = self.vertex(p + (n + h.hang) * h.lift, &h, held);
            self.vertices.push(v);
        }
        for t in tris {
            if t.iter().all(|&i| keep[i]) {
                self.indices.extend(t.map(|i| (from + i) as u32));
            }
        }
        self.smooths(from, first);
    }

    /// The rest of arm `k`, as a tube.
    fn arm(&mut self, k: usize, fine: f32) {
        let plan = self.plan;
        let (out, long) = (Plan::out(k), plan.arms[k / 2]);
        let side = Vec3::Y.cross(out);
        let begin = (SEAM - 0.006 - plan.root) / long;
        let nu = ((26.0 * fine.sqrt()) as usize).max(8);
        let mut stations = Vec::new();
        let mut a = begin;
        while a < 0.9995 {
            stations.push(a);
            a += TAU * plan.round(a) / nu as f32 * 1.1 / long;
        }
        stations.push(1.0);
        let grid: Vec<(f32, usize)> = stations
            .iter()
            .flat_map(|&a| (0..nu).map(move |i| (a, i)))
            .collect();
        let rest = self.rest;
        let made = spread(&grid, |&(a, i)| {
            let r = plan.round(a);
            let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
            let n = (side * s + Vec3::Y * c).normalize();
            let y = c * r / if c < 0.0 { 1.18 } else { 0.98 } - 0.10 * r;
            let round = if a >= 1.0 { 0.0 } else { 1.0 };
            let p = out * (plan.root + a * long) + (side * s * r + Vec3::Y * y) * round;
            let h = plan.hide(p, n);
            let much = h.lift.clamp(-0.1 * r, 0.25 * r) * round;
            (p + n * much, h, plan.held(rest, p))
        });
        let (from, first) = (self.vertices.len(), self.indices.len());
        for (p, h, held) in made {
            let v = self.vertex(p, &h, held);
            self.vertices.push(v);
        }
        let at = |j: usize, i: usize| (from + j * nu + i % nu) as u32;
        for j in 0..stations.len() - 1 {
            for i in 0..nu {
                let [a, b, c, d] = [at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)];
                self.indices.extend([a, c, b, a, d, c]);
            }
        }
        self.smooths(from, first);
    }

    /// The siphon it breathes out and jets with: a soft tube of its own with
    /// its root in the flesh, so that it turns to any side and stays round.
    fn siphon(&mut self, fine: f32) {
        let way = JET.normalize();
        let x = Vec3::X;
        let y = way.cross(x);
        let nu = ((14.0 * fine.sqrt()) as usize).max(10);
        let nv = ((16.0 * fine.sqrt()) as usize).max(12);
        let (from, first) = (self.vertices.len(), self.indices.len());
        let long = 0.052;
        for j in 0..=nv {
            // Out along it, over the lip, and back in.
            let t = j as f32 / nv as f32 * 1.30;
            let out = t.min(1.0);
            let back = (t - 1.0).max(0.0);
            let round = (t / 0.16).min(1.0);
            let r = 0.0140 * (1.0 - (1.0 - round).powi(2)).sqrt() - 0.0038 * smooth(0.25, 0.80, t)
                + 0.0012 * smooth(0.86, 1.0, t)
                - 0.0032 * smooth(0.0, 0.05, back);
            let z =
                (out - 1.6 * back) * long + 0.0012 * smooth(0.97, 1.0, t) * smooth(0.05, 0.0, back);
            for i in 0..nu {
                let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
                let p = SPOUT + way * (z - 0.006) + (x * c + y * s) * r;
                let mid = cloud(p * 170.0);
                let fold = 0.0005 * (z * 900.0 + 3.0 * mid).sin() + 0.0009 * mid;
                let p = p + (x * c + y * s) * fold * smooth(0.0, 0.2, t);
                let rust = vec3(0.36, 0.070, 0.036)
                    .lerp(vec3(0.17, 0.030, 0.022), smooth(-0.1, 0.5, cloud(p * 90.0)));
                let mut colour = rust.lerp(vec3(0.60, 0.33, 0.24), 0.5 * smooth(0.30, 0.55, mid));
                colour = colour.lerp(vec3(0.70, 0.52, 0.46), smooth(0.97, 1.02, t));
                colour = colour.lerp(vec3(0.42, 0.24, 0.22), smooth(0.04, 0.20, back));
                let h = Hide {
                    colour,
                    rough: 0.30,
                    lift: 0.0,
                    hang: Vec3::ZERO,
                };
                let held = ([SIPHON as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
                let v = self.vertex(p, &h, held);
                self.vertices.push(v);
            }
        }
        for j in 0..nv {
            for i in 0..nu {
                let at = |j: usize, i: usize| (from + j * nu + i % nu) as u32;
                let [a, b, c, d] = [at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)];
                self.indices.extend([a, b, c, a, c, d]);
            }
        }
        self.smooths(from, first);
    }

    /// Something round about `way`: rows of how far along it, how far out from
    /// it, and its colour.
    fn turned(
        &mut self,
        foot: Vec3,
        way: Vec3,
        rows: &[(f32, f32, Vec3)],
        nu: usize,
        at: Option<Vec3>,
    ) {
        let x = way.any_orthonormal_vector();
        let y = way.cross(x);
        let (from, first) = (self.vertices.len(), self.indices.len());
        let held = self.plan.held(self.rest, at.unwrap_or(foot));
        for &(z, r, colour) in rows {
            let h = Hide {
                colour,
                rough: 0.26,
                lift: 0.0,
                hang: Vec3::ZERO,
            };
            for i in 0..nu {
                let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
                let v = self.vertex(foot + way * z + (x * c + y * s) * r, &h, held);
                self.vertices.push(v);
            }
        }
        for j in 0..rows.len() - 1 {
            for i in 0..nu {
                let at = |j: usize, i: usize| (from + j * nu + i % nu) as u32;
                let [a, b, c, d] = [at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)];
                self.indices.extend([a, b, c, a, c, d]);
            }
        }
        self.smooths(from, first);
    }

    /// Two rows of cups along arm `k`, each on a short stalk.
    fn suckers(&mut self, k: usize, fine: f32) {
        let plan = self.plan;
        let (out, long) = (Plan::out(k), plan.arms[k / 2]);
        let side = Vec3::Y.cross(out);
        let nu = ((13.0 * fine.sqrt()) as usize).max(6);
        // The first few stand in one row round the mouth.
        let mut z = -0.021;
        let mut i = 0usize;
        while z < long * 0.995 {
            let r = plan.round((z / long).max(0.0));
            let own = cloud(vec3(k as f32 * 7.3, i as f32 * 1.7, 3.1));
            let young = smooth(-0.022, 0.050, z);
            let wide =
                0.5 * plan.row * plan.sucker * r * (0.42 + 0.58 * young) * (1.0 + 0.08 * own);
            let step = plan.row * r * (0.42 + 0.58 * young);
            let row = if i < 3 { 0.0 } else { smooth(-0.01, 0.03, z) };
            let left = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            let x = left * row * 0.47 * r;
            // On the flat side below.
            let low = -(r * r - x * x).max(0.0).sqrt() / 1.18 - 0.10 * r;
            let near = out * (plan.root + z) + side * x;
            let mut low = low;
            if z < 0.30 {
                // On the net it lies where that lies.
                low = -0.046;
                for _ in 0..24 {
                    low += 0.8 * plan.far(near + Vec3::Y * low).max(0.0);
                }
            }
            let foot = near + Vec3::Y * (low + 0.10 * wide);
            let way = (Vec3::NEG_Y + side * left * row * 0.42 + out * 0.10 * own).normalize();
            let skin = vec3(0.60, 0.260, 0.170);
            let rim = vec3(0.55, 0.330, 0.330);
            let pearl = vec3(0.72, 0.660, 0.720);
            let deep = vec3(0.34, 0.220, 0.250);
            let w = wide;
            self.turned(
                foot,
                way,
                &[
                    (-0.30 * w, 0.74 * w, skin),
                    (0.05 * w, 0.70 * w, skin),
                    (0.30 * w, 0.72 * w, skin.lerp(rim, 0.5)),
                    (0.50 * w, 0.86 * w, rim),
                    (0.62 * w, 1.00 * w, rim),
                    (0.70 * w, 1.04 * w, rim * 0.9),
                    (0.76 * w, 0.99 * w, rim),
                    (0.74 * w, 0.88 * w, pearl),
                    (0.68 * w, 0.66 * w, pearl),
                    (0.61 * w, 0.42 * w, pearl),
                    (0.56 * w, 0.29 * w, pearl * 0.9),
                    (0.50 * w, 0.23 * w, deep),
                    (0.20 * w, 0.20 * w, deep * 0.5),
                    (0.05 * w, 0.0, deep * 0.3),
                ],
                if w > 0.0012 {
                    nu
                } else {
                    nu.div_ceil(2).max(6)
                },
                Some(near),
            );
            z += 0.5 * step;
            i += 1;
        }
    }

    /// The beak in its mouth.
    fn beak(&mut self, fine: f32) {
        let horn = vec3(0.020, 0.012, 0.009);
        let nu = ((14.0 * fine.sqrt()) as usize).max(8);
        self.turned(
            vec3(0.0, -0.012, 0.0),
            vec3(0.0, -1.0, 0.12).normalize(),
            &[
                (-0.004, 0.0075, horn),
                (0.003, 0.0070, horn),
                (0.008, 0.0048, horn),
                (0.0115, 0.0020, horn),
                (0.013, 0.0, horn),
            ],
            nu,
            None,
        );
    }

    /// A plain ball for an eye, for whoever draws none of ours.
    fn ball(&mut self, at: Vec3, gaze: Vec3, fine: f32) {
        let nv = ((10.0 * fine.sqrt()) as usize).max(8);
        let rows: Vec<(f32, f32, Vec3)> = (0..=nv)
            .map(|j| {
                let (s, c) = (j as f32 / nv as f32 * PI).sin_cos();
                let iris = AnimalEye::Octopus.glance(s / 0.92, 0.0);
                let colour = if c > 0.0 { iris } else { Vec3::splat(0.3) };
                (c * BALL, s * BALL, colour)
            })
            .rev()
            .collect();
        self.turned(at, gaze, &rows, 2 * nv, Some(vec3(0.0, 0.10, 0.02)));
    }
}

/// Lays the joints of an arm along `path`, from where the first is. `rest` is
/// where they were grown, and `own` how they were turned there. The arm draws
/// out or in to end where the path does, by no less and no more than `give`,
/// and is wrung by `roll` over its first half.
/// Says how long it is now against rest.
pub(crate) fn lay(
    rest: &[Vec3],
    own: Quat,
    joints: &mut [(Quat, Vec3)],
    path: &[Vec3],
    give: [f32; 2],
    roll: f32,
) -> f32 {
    let mut line = vec![joints[0].1];
    line.extend(path);
    // Round through its points.
    let at = |t: f32| {
        let i = (t as usize).min(line.len() - 2);
        let p = |j: isize| line[(i as isize + j).clamp(0, line.len() as isize - 1) as usize];
        let (a, b, c, d) = (p(-1), p(0), p(1), p(2));
        let t = t - i as f32;
        0.5 * (2.0 * b
            + (c - a) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
            + (3.0 * b - a - 3.0 * c + d) * t * t * t)
    };
    let end = (line.len() - 1) as f32;
    let whole: f32 = (0..100)
        .map(|i| at(i as f32 * end * 0.01).distance(at((i + 1) as f32 * end * 0.01)))
        .sum();
    let grown: f32 = rest.windows(2).map(|r| r[0].distance(r[1])).sum();
    let more = (whole / grown).clamp(give[0], give[1]);
    let mut t = 0.0;
    let mut turn = joints[0].0 * own;
    let mut here = line[0];
    for i in 0..joints.len() {
        let next = rest.get(i + 1).map_or(here, |r| {
            let gap = rest[i].distance(*r) * more;
            while t < end && at(t).distance(here) < gap {
                t += 0.004;
            }
            let way = (at(t.min(end)) - here).normalize_or(turn * Vec3::Z);
            turn = Quat::from_rotation_arc(turn * Vec3::Z, way) * turn;
            here + way * gap
        });
        let part = (2.0 * (i + 1) as f32 / joints.len() as f32).min(1.0);
        joints[i] = (
            turn * Quat::from_rotation_z(roll * part) * own.inverse(),
            here,
        );
        here = next;
    }
    more
}

/// Blunt warts in cells of one: each reaches out `wide.0` from its middle and is
/// at its height within `wide.1`. The lowest is `low` against the highest.
fn mounds(q: Vec3, wide: [f32; 2], low: f32) -> f32 {
    let cell = q.floor();
    let mut high = 0.0f32;
    for i in 0..27 {
        let c = cell + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0;
        let own = |salt: f32| hash(c + salt);
        let at = c + 0.2 + 0.6 * vec3(own(0.0), own(17.0), own(41.0));
        let d = (q - at).length();
        if d < wide[0] {
            high = high.max(smooth(wide[0], wide[1], d) * (low + (1.0 - low) * own(73.0)));
        }
    }
    high
}

/// The same for all of them, on all cores.
pub(crate) fn spread<A: Sync, B: Send>(all: &[A], each: impl Fn(&A) -> B + Sync) -> Vec<B> {
    let many = std::thread::available_parallelism().map_or(4, usize::from);
    let part = all.len().div_ceil(many).max(1);
    std::thread::scope(|s| {
        let hands: Vec<_> = all
            .chunks(part)
            .map(|c| s.spawn(|| c.iter().map(&each).collect::<Vec<B>>()))
            .collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().expect("no thread fell over"))
            .collect()
    })
}

impl Octopus {
    /// The movement of one of these at a place.
    #[must_use]
    pub fn moves(&self, at: Vec3, yaw: f32, own: f32) -> Moves {
        Moves::new(self.plan.built(), self.plan.trunk(), at, yaw, own)
    }

    /// Its joints, as `live` has it. `lean` is how far the sack hangs back, in
    /// radians from how it was grown, `breath` 0 to 1 how full it is of water
    /// (below 0 after a jet),
    /// and `aim` where the siphon points, turned from straight back.
    #[must_use]
    pub fn posture(&self, live: &Moves, lean: f32, breath: f32, aim: Quat) -> Posture {
        let (turn, at) = live.trunk();
        let rest = &self.body.rest;
        let head = turn;
        let neck = head * Quat::from_rotation_x(-lean * 0.62);
        let tip = head * Quat::from_rotation_x(-lean);
        let place = |j: usize| at + turn * rest[j];
        let first = place(MANTLE);
        let mut joints = vec![
            (turn, at),
            (neck, first),
            (tip, first + neck * (rest[TIP] - rest[MANTLE])),
            (head, place(HEAD)),
            (head * aim, place(SIPHON)),
        ];
        let full = 0.97 + 0.07 * breath;
        let mut thick = vec![1.0, full, full, 1.0, 1.0];
        for k in 0..8 {
            for (i, b) in live.arm(k).into_iter().enumerate() {
                let own = self.turns[FIRST + k * JOINTS + i];
                joints.push((b.turn * own.inverse(), b.at));
                thick.push(b.thick);
            }
        }
        Posture {
            pose: Pose {
                joints,
                stream: Vec3::ZERO,
                effort: Effort::default(),
            },
            thick,
        }
    }

    /// Lays arm `k` of a posture along `path`, from its joint `from` on: it
    /// keeps its length, and its back turns with it as little as it can.
    pub fn lay(&self, now: &mut Posture, k: usize, from: usize, path: &[Vec3], roll: f32) {
        let first = FIRST + k * JOINTS;
        let part = first + from..first + JOINTS;
        lay(
            &self.body.rest[part.clone()],
            self.turns[first],
            &mut now.pose.joints[part.clone()],
            path,
            [1.0, 1.0],
            roll,
        );
        now.thick[part].fill(1.0);
    }

    /// Its joints as `live` has it, breathing and jetting as that does.
    #[must_use]
    pub fn now(&self, live: &Moves) -> Posture {
        let ways = [Going::Crawls, Going::Swims, Going::Jets];
        let lean = ways
            .iter()
            .zip(live.ways())
            .map(|(g, w)| Self::lean(*g) * w)
            .sum();
        self.posture(live, lean, live.full(), live.aim())
    }

    /// How far its sack hangs back in each way of going.
    #[must_use]
    pub const fn lean(going: Going) -> f32 {
        match going {
            Going::Crawls => 0.75,
            Going::Swims => -0.45,
            Going::Jets => -0.85,
        }
    }

    /// Where every vertex is now, and which way is out there.
    #[must_use]
    pub fn posed(&self, now: &Posture) -> Vec<(Vec3, Vec3)> {
        let mats: Vec<(Mat3, Mat3, Vec3)> = now
            .pose
            .joints
            .iter()
            .enumerate()
            .map(|(j, (q, at))| {
                let own = Mat3::from_quat(self.turns[j]);
                let t = now.thick[j];
                let along = if (MANTLE..=TIP).contains(&j) { t } else { 1.0 };
                let grow =
                    |t: f32, z: f32| own * Mat3::from_diagonal(vec3(t, t, z)) * own.transpose();
                let turn = Mat3::from_quat(*q);
                let m = turn * grow(t, along);
                (
                    m,
                    turn * grow(t.recip(), along.recip()),
                    *at - m * self.body.rest[j],
                )
            })
            .collect();
        spread(&self.body.vertices, |v| {
            let (mut p, mut n) = (Vec3::ZERO, Vec3::ZERO);
            for (b, w) in v.bones.iter().zip(v.weights) {
                if w > 0.0 {
                    let (m, out, s) = &mats[*b as usize];
                    p += (*m * v.pos + *s) * w;
                    n += *out * v.normal * w;
                }
            }
            (p, n.normalize_or(Vec3::Y))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::animal::Ask;

    #[test]
    fn it_holds_together() {
        let body = GIANT.body(0.3);
        assert_eq!(body.body.rest.len(), FIRST + 8 * JOINTS);
        for v in &body.body.vertices {
            let sum: f32 = v.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3 && v.pos.is_finite(), "{v:?}");
        }
        // As it was grown it lies as its joints lie.
        let mut live = body.moves(Vec3::ZERO, 0.0, 0.3);
        let same = body.posture(&live, 0.0, 3.0 / 7.0, Quat::IDENTITY);
        for (v, (p, _)) in body.body.vertices.iter().zip(body.posed(&same)) {
            assert!(v.pos.distance(p) < 2e-3, "{} {p}", v.pos);
        }
        // On its way nothing is torn: no edge grows long.
        live.sits(|_| 0.0);
        let ask = Ask {
            place: vec3(0.0, 0.1, 2.0),
            hurry: false,
        };
        for _ in 0..240 {
            live.step(1.0 / 60.0, ask, |_| 0.0);
        }
        let all = body.posed(&body.now(&live));
        for f in body.body.indices.chunks_exact(3) {
            for (a, b) in [(f[0], f[1]), (f[1], f[2])] {
                let was = body.body.vertices[a as usize]
                    .pos
                    .distance(body.body.vertices[b as usize].pos);
                let is = all[a as usize].0.distance(all[b as usize].0);
                assert!(is < 4.0 * was + 0.02, "{was} {is}");
            }
        }
    }

    #[test]
    fn it_has_its_suckers() {
        // Some 280 on an arm.
        let mut heap = Heap {
            plan: &GIANT,
            rest: &GIANT.joints().0,
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        heap.suckers(0, 0.1);
        let many = heap.vertices.len() / (6 * 14);
        assert!((230..330).contains(&many), "{many}");
    }
}
