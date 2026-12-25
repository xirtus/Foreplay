// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Squids: a mantle like a torpedo with two fins at its end, a head with great
//! eyes, eight arms and two long tentacles with clubs.
//!
//! At rest the mouth is the middle, `y` runs through the head to the tip of
//! the mantle, the back is `z`, its left is `x`, and arms and tentacles hang
//! straight down. All of a [`Plan`] is against the length of the mantle, as
//! squids are measured; a grown [`Squid`] is in metres.
//!
//! Measured from photographs (iNaturalist, viewed only): the opalescent inshore
//! squid of Monterey from its back and its face close by, the Humboldt squid
//! from its back. How long they grow, eight arms and two tentacles, fins of
//! 0.4 to 0.45 of the mantle: FAO Species Catalogue 3 (Roper 1984). Guessed:
//! how thick the arms are towards their tips and how many suckers they bear.

use crate::coat::smooth;
use crate::decapod::cloud;
use crate::dye;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::garibaldi::{Line, along};
use crate::lids::Eyeball;
use crate::shape::{cut, egg, join, limb, nets, slope};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::jets;
use std::f32::consts::{PI, TAU};

/// The head, the front of the mantle, its end, the siphon.
pub const HEAD: usize = 0;
pub const MANTLE: usize = 1;
pub const TIP: usize = 2;
pub const SIPHON: usize = 3;
/// Four joints along the root of each fin, the left one first.
pub const FINS: usize = 4;
const RAYS: usize = 4;
/// Then eight arms, left and right in turn from the back, and two tentacles.
pub const FIRST: usize = FINS + 2 * RAYS;
pub const JOINTS: usize = 14;

/// How its skin is dyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dress {
    /// Milk glass with a blue shine, sown with dots of brown and gold.
    Opal,
    /// Wine red all over, copper where it is thin.
    Wine,
    /// Black slate over dried blood, old, with rings where suckers held it.
    Abyss,
}

/// One kind, against the length of its mantle.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// The mantle, in metres.
    pub long: f32,
    /// Half as thick as the mantle is, from its brim (0) to its tip (1).
    pub mantle: &'static Line,
    /// Half as wide as the head is, and half as deep.
    pub head: [f32; 2],
    /// The eye: how far up from the mouth, how large the ball, how large the
    /// opening of the skin.
    pub eye: [f32; 3],
    pub who: AnimalEye,
    /// The rim of a fin from front to end: how far along the mantle, how far
    /// out.
    pub fin: &'static [[f32; 2]],
    /// Length of each pair of arms, from the back, and of a tentacle.
    pub arms: [f32; 4],
    pub tentacle: f32,
    /// Half as thick as an arm is at its root.
    pub thick: f32,
    /// How soon it thins: 1 evenly from its root, 0.5 late, towards the tip.
    pub taper: f32,
    /// Suckers in each of its two rows.
    pub suckers: u32,
    pub dress: Dress,
    /// How rough its hide is, 0 for a smooth squid, and whether claws stand
    /// among its suckers.
    pub rugged: f32,
    pub claws: bool,
}

/// The opalescent inshore squid, the market squid of Monterey.
pub static MARKET: Plan = Plan {
    name: "marketsquid",
    long: 0.150,
    mantle: &[
        [0.0, 0.098],
        [0.10, 0.105],
        [0.28, 0.112],
        [0.45, 0.108],
        [0.60, 0.094],
        [0.74, 0.070],
        [0.86, 0.043],
        [0.95, 0.020],
        [1.0, 0.004],
    ],
    head: [0.086, 0.074],
    eye: [0.082, 0.056, 0.047],
    who: AnimalEye::Squid,
    fin: &[
        [0.53, 0.092],
        [0.545, 0.125],
        [0.58, 0.182],
        [0.62, 0.226],
        [0.66, 0.245],
        [0.70, 0.238],
        [0.76, 0.205],
        [0.83, 0.155],
        [0.90, 0.098],
        [0.96, 0.040],
        [1.005, 0.0],
    ],
    arms: [0.40, 0.47, 0.52, 0.48],
    tentacle: 0.62,
    thick: 0.0285,
    taper: 0.92,
    suckers: 34,
    dress: Dress::Opal,
    rugged: 0.0,
    claws: false,
};

/// The Humboldt squid, the red devil of the Sea of Cortez.
pub static HUMBOLDT: Plan = Plan {
    name: "humboldtsquid",
    long: 0.750,
    mantle: &[
        [0.0, 0.122],
        [0.10, 0.137],
        [0.28, 0.146],
        [0.45, 0.137],
        [0.60, 0.110],
        [0.74, 0.072],
        [0.86, 0.040],
        [0.95, 0.018],
        [1.0, 0.003],
    ],
    head: [0.092, 0.080],
    eye: [0.070, 0.036, 0.027],
    who: AnimalEye::Squid,
    fin: &[
        [0.505, 0.104],
        [0.515, 0.15],
        [0.555, 0.216],
        [0.605, 0.272],
        [0.65, 0.296],
        [0.69, 0.286],
        [0.78, 0.206],
        [0.87, 0.116],
        [0.95, 0.040],
        [1.005, 0.0],
    ],
    arms: [0.42, 0.50, 0.52, 0.47],
    tentacle: 0.72,
    thick: 0.0330,
    taper: 0.52,
    suckers: 40,
    dress: Dress::Wine,
    rugged: 0.0,
    claws: false,
};

/// Our own Kraken: no animal, so all of it is made up. A squid of the deep
/// with a mantle of 10 m and arms of 15 m, claws as the colossal squid has
/// them, and a hide like a wreck.
pub static KRAKEN: Plan = Plan {
    name: "kraken",
    long: 10.0,
    mantle: &[
        [0.0, 0.148],
        [0.08, 0.176],
        [0.22, 0.196],
        [0.38, 0.186],
        [0.54, 0.152],
        [0.70, 0.106],
        [0.84, 0.062],
        [0.94, 0.028],
        [1.0, 0.004],
    ],
    head: [0.142, 0.122],
    eye: [0.082, 0.046, 0.034],
    who: AnimalEye::Kraken,
    fin: &[
        [0.360, 0.175],
        [0.350, 0.260],
        [0.385, 0.365],
        [0.450, 0.440],
        [0.525, 0.455],
        [0.600, 0.400],
        [0.700, 0.290],
        [0.800, 0.185],
        [0.900, 0.090],
        [0.970, 0.030],
        [1.005, 0.0],
    ],
    arms: [1.30, 1.42, 1.50, 1.40],
    tentacle: 2.10,
    thick: 0.0520,
    taper: 0.92,
    suckers: 58,
    dress: Dress::Abyss,
    rugged: 1.0,
    claws: true,
};

pub static ALL: &[&Plan] = &[&MARKET, &HUMBOLDT, &KRAKEN];

#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}

/// How it holds itself.
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    /// How it is turned, and where its mouth is.
    pub turn: Quat,
    pub at: Vec3,
    /// How far through a wave its fins are, 0 to 1, and how high they beat, in
    /// radians.
    pub wave: f32,
    pub beat: f32,
    /// How full of water the mantle is, -1 just after a jet to 1.
    pub full: f32,
    /// How far the arms open at their roots, how they bend back in along their
    /// length, and how the tips curl out, in radians.
    pub open: f32,
    pub close: f32,
    pub curl: f32,
    /// How far all of them hang to its belly (above 0) or its back.
    pub sag: f32,
    /// How far the end of the mantle bends to the back, and where the siphon
    /// points, turned from straight ahead.
    pub bend: f32,
    /// How far the head nods to the belly against the mantle.
    pub nod: f32,
    pub aim: Quat,
    /// How much longer the tentacles are than at rest, see
    /// [`foreplay_motion::animal::arms::strike`].
    pub strike: f32,
    /// How far the fins are wrapped about the mantle, 0 to 1.
    pub wrap: f32,
    /// How far all arms trail to its left, and how each arm and tentacle drifts of
    /// its own to the left and up, in radians at its tip.
    pub side: f32,
    pub drift: [Vec2; 10],
}

impl Hold {
    /// As Instinct moves it.
    #[must_use]
    pub fn of(live: &jets::Squid) -> Self {
        let now = live.held();
        let loose = Self::default();
        let to = |a: f32, b: f32| a + (b - a) * now.tight;
        Self {
            turn: live.turn,
            at: live.mouth(),
            wave: now.wave,
            beat: now.beat,
            full: (now.wide - 1.0) / 0.06,
            open: to(loose.open, 0.10) + 0.45 * now.flare,
            close: to(loose.close, 0.17) - 0.25 * now.flare,
            curl: to(loose.curl, 0.03),
            sag: now.sag,
            bend: 0.0,
            nod: 0.3 * now.sag,
            aim: Quat::from_rotation_x(now.aim),
            strike: now.strike,
            wrap: now.wrap,
            side: now.side,
            drift: now.drift,
        }
    }
}

impl Default for Hold {
    fn default() -> Self {
        Self {
            turn: Quat::IDENTITY,
            at: Vec3::ZERO,
            wave: 0.0,
            beat: 0.35,
            full: 0.4,
            open: 0.30,
            close: 0.55,
            curl: 0.45,
            sag: 0.0,
            bend: 0.0,
            nod: 0.0,
            aim: Quat::IDENTITY,
            strike: -0.3,
            wrap: 0.0,
            side: 0.0,
            drift: [Vec2::ZERO; 10],
        }
    }
}

/// The body at rest, with the way its joints are turned there.
#[derive(Clone, Debug)]
pub struct Squid {
    pub plan: &'static Plan,
    /// For each vertex how many cells of dye lie over it, how close, how warm
    /// they are, and how much of a thin sheet it is there.
    pub dyed: Vec<[f32; 4]>,
    pub body: Body,
    turns: Vec<Quat>,
}

/// How it is now, and how thick and how long each joint is against rest.
#[derive(Clone, Debug)]
pub struct Posture {
    pub pose: Pose,
    pub thick: Vec<[f32; 2]>,
}

/// What the skin is like at a place.
#[derive(Clone, Copy, Debug)]
struct Hide {
    /// Of the flesh under the dye.
    colour: Vec3,
    rough: f32,
    lift: f32,
    /// How many cells of dye lie in it, and how close.
    dye: f32,
    close: f32,
    /// See [`dye::Place`].
    warm: f32,
    /// 1 at the hem of a fin.
    thin: f32,
}

/// Where the brim of the mantle is, up from the mouth.
const BRIM: f32 = 0.165;

/// The nearest of the cells of dye that lie in a skin facing `n`: how far off
/// it is along the skin, against how far they are apart, and a number of its
/// own.
fn dots(p: Vec3, n: Vec3) -> (f32, f32) {
    let i = p.floor();
    let own = |c: Vec3, k: f32| {
        ((c.dot(vec3(127.1, 311.7, 74.7)) + k).rem_euclid(TAU).sin() * 43_758.547).rem_euclid(1.0)
    };
    let mut best = (f32::MAX, 0.0);
    for k in 0..27 {
        let k = [k % 3, k / 3 % 3, k / 9].map(|v| v as f32 - 1.0);
        let c = i + Vec3::from(k);
        let off = c + 0.5 + 0.62 * (vec3(own(c, 3.7), own(c, 41.3), own(c, 97.1)) - 0.5) - p;
        let deep = off.dot(n);
        let far = (off - n * deep).length();
        if deep.abs() < 0.5 && far < best.0 {
            best = (far, own(c, 77.0));
        }
    }
    best
}

impl Plan {
    /// Which way arm `k` stands off the middle; 8 and 9 are the tentacles.
    #[must_use]
    pub fn out(k: usize) -> Vec3 {
        let side = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let a = if k < 8 {
            (0.5 + (k / 2) as f32) * PI / 4.0
        } else {
            0.75 * PI
        } * side;
        vec3(a.sin(), 0.0, a.cos())
    }

    /// Where arm `k` begins.
    #[must_use]
    pub fn root(&self, k: usize) -> Vec3 {
        let far = if k < 8 { 1.95 } else { 1.20 };
        Self::out(k) * vec3(1.0, 0.0, 0.95) * self.thick * far + vec3(0.0, 0.030, Self::RISE)
    }

    /// How long it is.
    #[must_use]
    pub fn reach(&self, k: usize) -> f32 {
        if k < 8 {
            self.arms[k / 2]
        } else {
            self.tentacle
        }
    }

    /// Half as thick as arm `k` is, `a` of the way along it.
    #[must_use]
    pub fn round(&self, k: usize, a: f32) -> f32 {
        let a = a.clamp(0.0, 1.0);
        if k < 8 {
            self.thick
                * (0.05
                    + 0.95
                        * (1.0 - a).powf(self.taper)
                        * (0.40 + 0.60 * smooth(0.0, 3.2 * self.thick, a * self.reach(k))))
        } else {
            // A thin stalk and a club.
            let club = smooth(0.70, 0.80, a) * smooth(1.02, 0.86, a);
            self.thick * (0.36 + 0.34 * club) * smooth(1.04, 0.97, a).max(0.10)
        }
    }

    /// Half as thick as the mantle is, up from the mouth.
    fn wide(&self, y: f32) -> f32 {
        along(self.mantle, (y - BRIM).clamp(0.0, 1.0))
    }

    /// How far the crown of arms stands to the back of the middle.
    const RISE: f32 = 0.012;

    fn gaze() -> Vec3 {
        vec3(0.985, -0.06, 0.05).normalize()
    }

    /// The middle of its left eye.
    #[must_use]
    pub fn eye_at(&self) -> Vec3 {
        let [y, ball, _] = self.eye;
        // The ball looks a little out of the side of the head.
        vec3(self.head[0] * 1.06 - ball, y, -0.012)
    }

    fn spout() -> [Vec3; 2] {
        [vec3(0.0, 0.175, -0.048), vec3(0.0, 0.005, -0.088)]
    }

    /// How far it is to the skin of head and mantle.
    fn far(&self, p: Vec3) -> f32 {
        let [head, mantle] = self.parts(p);
        head.min(mantle)
    }

    /// How far up the mantle opens at that side: its brim comes forward in the
    /// middle of the back, and in the market squid round the siphon as well.
    fn brim(&self, p: Vec3) -> f32 {
        let up = p.z / p.x.hypot(p.z).max(1e-4);
        let mut lobe = 0.055 * smooth(0.25, 1.0, up) - 0.030;
        if self.dress == Dress::Opal {
            // A point at each side of the siphon, and a lip under it.
            lobe += 0.022 * smooth(0.0, 0.32, -up) * smooth(0.72, 0.42, -up)
                + 0.026 * smooth(0.80, 1.0, -up);
        }
        BRIM - lobe - 0.010
    }

    /// The head with the siphon, and the mantle.
    fn parts(&self, p: Vec3) -> [f32; 2] {
        let q = vec3(p.x.abs(), p.y, p.z);
        let [w, h] = self.head;
        // The head, with the crown that carries the arms.
        let mut d = egg(p - vec3(0.0, self.eye[0] + 0.004, 0.0), vec3(w, 0.078, h));
        let crown = |z: f32| vec3(0.0, z, 0.0);
        // Skin joins the arms at their roots, furthest in the market squid.
        let (web, wide) = if self.dress == Dress::Opal {
            (0.050, 2.50)
        } else {
            (0.010, 1.75)
        };
        d = join(
            d,
            limb(
                p,
                crown(0.060) + Vec3::Z * 0.008,
                crown(-web) + Vec3::Z * Self::RISE,
                h * 1.02,
                self.thick * wide,
            ),
            0.030,
        );
        // The hill that each eye sits in.
        let e = self.eye_at();
        d = join(d, (q - e).length() - self.eye[1] * 1.09, 0.022);
        let neck = limb(
            p,
            crown(0.110),
            crown(0.250) - Vec3::Z * 0.012,
            h * 1.0,
            h * 0.80,
        );
        d = join(d, neck, 0.020);
        // The mantle, open in front. Its brim comes forward over the neck.
        let y = p.y;
        let r = p.x.hypot(p.z);
        let steep = {
            let e = 0.01;
            ((self.wide(y + e) - self.wide(y - e)) / (2.0 * e)).hypot(1.0)
        };
        let brim = self.brim(p);
        let flesh = 0.0085;
        let skin = (r - self.wide(y)) / steep;
        let skin = skin.max(brim - y).max(y - BRIM - 1.004);
        let room = (r - self.wide(y) + 2.0 * flesh)
            .max(y - BRIM - 0.060)
            .max(brim - 0.02 - y);
        let mantle = cut(skin, room, 0.006);
        let mut d = self.lids(q, d);
        if self.rugged > 0.0 {
            // A ridge of gristle hangs over the eye, low in front, and runs back
            // into a horn.
            let [_, ball, open] = self.eye;
            let top = e + vec3(0.92 * ball, 0.0, 0.92 * open);
            let front = top + vec3(-0.004, -1.35 * open, -0.55 * open);
            let high = top + vec3(0.000, 0.5 * open, 0.35 * open);
            let horn = top + vec3(0.012, 2.6 * open, 1.5 * open);
            let ridge = limb(q, front, high, 0.007, 0.015).min(limb(q, high, horn, 0.015, 0.003));
            d = join(d, ridge, 0.016 * self.rugged);
        }
        [d, mantle]
    }

    /// The skin opens round over each eye; the rest of the ball lies in the
    /// flesh.
    fn lids(&self, q: Vec3, d: f32) -> f32 {
        let [_, ball, open] = self.eye;
        let e = q - self.eye_at();
        let g = Self::gaze();
        let z = e.dot(g);
        let out = (e - g * z).length();
        // A thin edge, close over the ball.
        let over = e.length() - ball * (1.006 + 0.075 * smooth(1.0, 1.45, out / open));
        let near = smooth(1.5, 1.15, out / open) * smooth(0.0, 0.3 * ball, z);
        let d = d + (over - d) * near;
        cut(d, (out - open).max(0.30 * ball - z), 0.0022)
    }

    fn joints(&self) -> (Vec<Vec3>, Vec<Quat>) {
        let mut at = vec![
            vec3(0.0, 0.080, 0.0),
            vec3(0.0, BRIM + 0.05, 0.0),
            vec3(0.0, BRIM + 0.52, 0.0),
            Self::spout()[0],
        ];
        let mut turn = vec![Quat::IDENTITY; FINS];
        for side in [1.0, -1.0] {
            for i in 0..RAYS {
                let y = self.ray(i);
                at.push(vec3(side * 0.7 * self.wide(y), y, self.lie(y)));
                turn.push(Quat::IDENTITY);
            }
        }
        for k in 0..10 {
            let own = Self::rest(k);
            for i in 0..JOINTS {
                at.push(self.root(k) - Vec3::Y * self.reach(k) * Self::along(i));
                turn.push(own);
            }
        }
        (at, turn)
    }

    /// How far up fin joint `i` is.
    fn ray(&self, i: usize) -> f32 {
        let (a, b) = (self.fin[0][0], 1.0);
        BRIM + a + (b - a) * (0.10 + 0.24 * i as f32)
    }

    /// How far to the back the fins stand on the mantle.
    fn lie(&self, y: f32) -> f32 {
        0.50 * self.wide(y)
    }

    /// How far along an arm joint `i` is: closer towards the tip.
    fn along(i: usize) -> f32 {
        let sum = |n: i32| (1.0 - 0.93f32.powi(n)) / 0.07;
        sum(i as i32) / sum(JOINTS as i32 - 1)
    }

    /// An arm at rest: `+Z` on along it, `-Y` the suckers, which look inwards.
    fn rest(k: usize) -> Quat {
        let out = Self::out(k);
        Quat::from_rotation_arc(out, Vec3::NEG_Y) * Quat::from_rotation_arc(Vec3::Z, out)
    }

    /// Which joints hold a place of the head and mantle at rest.
    fn held(&self, p: Vec3) -> ([u8; 4], [f32; 4]) {
        let [head, mantle] = self.parts(p);
        let sack = if mantle < head { 1.0 } else { 0.0 };
        let tip = smooth(BRIM + 0.32, BRIM + 0.72, p.y);
        let head = 1.0 - sack;
        (
            [HEAD as u8, MANTLE as u8, TIP as u8, SIPHON as u8],
            [head, sack * (1.0 - tip), sack * tip, 0.0],
        )
    }

    /// Which joints hold a place `a` along arm `k`.
    fn gripped(k: usize, a: f32) -> ([u8; 4], [f32; 4]) {
        let i = (0..JOINTS - 1)
            .rposition(|i| Self::along(i) <= a)
            .unwrap_or(0);
        let f = ((a - Self::along(i)) / (Self::along(i + 1) - Self::along(i))).clamp(0.0, 1.0);
        let first = FIRST + k * JOINTS + i;
        ([first as u8, first as u8 + 1, 0, 0], [1.0 - f, f, 0.0, 0.0])
    }

    /// Colour and relief of the skin at `p`, where `n` is the way out. `thin`
    /// is how much light a place lets through, 1 at the hem of a fin, `close`
    /// how close the cells of dye are against those of the mantle.
    fn hide(&self, p: Vec3, n: Vec3, thin: f32, close: f32) -> Hide {
        // As large as the animal is, its cells of dye stay a millimetre or two.
        let q = p * self.long * 1000.0 * close;
        let up = n.z;
        let big = cloud(p * 9.0);
        let mid = cloud(p * 30.0);
        let fine = cloud(p * 110.0);
        let arm = smooth(0.0, -0.05, p.y);
        let y = (p.y - BRIM).clamp(0.0, 1.0);
        let body = smooth(BRIM - 0.05, BRIM - 0.03, p.y);
        // Dark down the middle of its back.
        let spine = smooth(
            0.070,
            0.010,
            p.x.abs() * (0.105 / self.wide(p.y)) + 0.012 * mid,
        ) * smooth(0.0, 0.4, up)
            * body;
        let e = vec3(p.x.abs(), p.y, p.z) - self.eye_at();
        let g = Self::gaze();
        let out = (e - g * e.dot(g)).length() / self.eye[2];
        let lid = smooth(1.85, 1.45, out) * smooth(0.0, 0.01, e.dot(g));
        // The largest cells are those on top of the head.
        let close = if self.dress == Dress::Opal {
            close
                * (1.0
                    - 0.12
                        * smooth(-0.3, 0.4, up)
                        * smooth(-0.12, -0.02, p.y)
                        * smooth(0.12, 0.06, p.y)
                    + 0.14 * smooth(0.10, 0.17, p.y)
                    + 0.25 * smooth(-0.10, -0.25, p.y))
        } else {
            close
        };
        let dye;
        let (colour, rough) = match self.dress {
            Dress::Opal => {
                let milk = vec3(0.29, 0.36, 0.48);
                let blue = vec3(0.12, 0.17, 0.33);
                let violet = vec3(0.29, 0.28, 0.44);
                let mut c = milk.lerp(blue, 0.55 * smooth(0.0, 0.5, big + 0.3 * mid));
                c = c.lerp(violet, 0.45 * smooth(0.1, 0.5, -big + 0.3 * mid));
                // Gold where the back shines.
                c = c.lerp(
                    vec3(0.52, 0.25, 0.085),
                    0.75 * spine * smooth(0.15, 0.60, y) + 0.25 * spine,
                );
                c = c.lerp(vec3(0.13, 0.13, 0.23), 0.90 * thin);
                // Many cells of dye on the back, few below and on the neck, none
                // on the eye.
                let neck = smooth(
                    self.eye[0] + 0.8 * self.eye[2],
                    self.eye[0] + 1.1 * self.eye[2],
                    p.y,
                ) * (1.0
                    - body
                        * smooth(
                            self.wide(p.y) - 0.010,
                            self.wide(p.y) - 0.004,
                            p.x.hypot(p.z),
                        ));
                dye = (0.60 + 0.40 * smooth(-0.8, 0.2, up + 0.15 * big))
                    * (1.0 - 0.78 * neck)
                    * (1.0 - 0.75 * thin)
                    * smooth(1.01, 1.05, out)
                    * (1.0 + 0.5 * lid * smooth(0.0, 0.5, e.z / self.eye[2]))
                    // They crowd on top of the head and where the arms start.
                    * (1.0
                        + 0.35
                            * smooth(-0.1, 0.6, up)
                            * smooth(-0.10, 0.0, p.y)
                            * smooth(BRIM - 0.03, BRIM - 0.07, p.y));
                // Over the eyes a patch of green gold, dark at the brim.
                let brow = lid * smooth(-0.1, 0.5, e.z / self.eye[2]);
                c = c.lerp(
                    vec3(0.60, 0.52, 0.06),
                    0.35 * brow
                        * smooth(1.85, 1.45, out + 0.25 * mid)
                        * (0.55 + 0.45 * smooth(-0.2, 0.3, fine)),
                );
                c = c.lerp(
                    vec3(0.62, 0.72, 0.70),
                    0.8 * smooth(0.45, 0.65, e.z / self.eye[2] + 0.2 * mid)
                        * smooth(1.60, 1.40, out + 0.10 * mid),
                );
                c = c.lerp(
                    vec3(0.040, 0.052, 0.085),
                    smooth(0.42, 0.56, e.z / self.eye[2] + 0.10 * mid)
                        * smooth(1.33, 1.27, out + 0.10 * mid),
                );
                // A row of cells runs along the brim of the mantle.
                let hem = body
                    * smooth(0.0045, 0.0015, (p.y - self.brim(p)).abs())
                    * smooth(
                        self.wide(p.y) - 0.008,
                        self.wide(p.y) - 0.004,
                        p.x.hypot(p.z),
                    );
                c = c.lerp(
                    vec3(0.62, 0.26, 0.04),
                    0.8 * hem * smooth(-0.35, 0.05, fine),
                );
                // Lines of wine along the arms.
                let stripe = smooth(0.35, 0.10, (up + 0.1).abs())
                    * arm
                    * smooth(0.0, 0.4, cloud(q * vec3(0.4, 0.05, 0.4)));
                c = c.lerp(vec3(0.50, 0.030, 0.110), 0.65 * stripe);
                (
                    c * (1.0 + 0.10 * fine),
                    0.27 + 0.10 * smooth(-0.3, 0.3, big + 0.4 * mid) + 0.1 * lid,
                )
            }
            Dress::Wine => {
                let wine = vec3(0.115, 0.014, 0.013);
                let brick = vec3(0.300, 0.060, 0.022);
                let dusk = vec3(0.022, 0.010, 0.020);
                // Stained: dusk over the back with a torn hem, then violet, then
                // copper below.
                let high = up + 0.45 * big + 0.20 * mid;
                let mut c = wine.lerp(brick, smooth(0.15, -0.55, high));
                c = c.lerp(
                    vec3(0.300, 0.110, 0.140),
                    0.75 * smooth(0.05, 0.35, high) * smooth(0.80, 0.45, high) * body,
                );
                c = c.lerp(dusk, 0.88 * smooth(0.45, 0.90, high) * (0.35 + 0.65 * body));
                c = c.lerp(dusk * 1.5, 0.75 * arm * smooth(-0.3, 0.3, up + 0.3 * mid));
                c = c.lerp(
                    vec3(0.330, 0.105, 0.018),
                    0.8 * arm * smooth(0.0, -0.5, up + 0.3 * mid),
                );
                c = c.lerp(vec3(0.155, 0.036, 0.010), 0.88 * thin);
                // Very small cells close together make it look like velvet; what
                // shows between them is paler.
                c = (c * 2.1).min(Vec3::splat(0.75));
                dye = 1.0 - 0.3 * thin;
                c = c.lerp(vec3(0.42, 0.28, 0.25), 0.55 * smooth(1.35, 1.12, out) * lid);
                (c * (1.0 + 0.16 * fine + 0.10 * mid), 0.20)
            }
            Dress::Abyss => {
                let slate = vec3(0.046, 0.050, 0.060);
                let blood = vec3(0.190, 0.034, 0.026);
                let bone = vec3(0.330, 0.270, 0.215);
                let high = up + 0.55 * big + 0.25 * mid;
                let mut c = slate.lerp(blood, smooth(0.35, -0.35, high));
                c = c.lerp(vec3(0.330, 0.130, 0.095), 0.75 * smooth(-0.35, -0.95, high));
                // Worn pale on every fold and wart.
                let worn = smooth(0.001, 0.008, self.relief(p, n));
                c = c.lerp(bone * vec3(0.75, 0.62, 0.55), 0.42 * worn);
                c = c.lerp(
                    vec3(0.012, 0.010, 0.012),
                    0.7 * smooth(-0.001, -0.006, self.relief(p, n)),
                );
                // Rings that suckers of its own kind left, and long scratches.
                for (size, s) in [(0.085, 2.0), (0.050, 31.0)] {
                    let (d, own) = dots(p / size + s, n);
                    let wide = 0.20 + 0.16 * own;
                    let ring = smooth(0.055, 0.015, (d - wide).abs())
                        * smooth(0.82, 0.86, (own * 9.0).fract());
                    c = c.lerp(bone, 0.60 * ring * smooth(-0.4, 0.1, fine + 0.3));
                }
                let cut = (p.dot(vec3(31.0, 17.0, 9.0)) + 2.0 * cloud(p * 3.0)).sin();
                c = c.lerp(
                    bone,
                    0.50 * smooth(0.9985, 0.9998, cut) * smooth(0.15, 0.4, mid + 0.3 * big),
                );
                c = c.lerp(vec3(0.110, 0.030, 0.026), 0.65 * thin);
                // Raw round the eye.
                c = c.lerp(
                    vec3(0.200, 0.040, 0.026),
                    0.65 * lid * smooth(1.5, 1.05, out),
                );
                dye = 1.0 - 0.6 * worn;
                (c * (1.4 + 0.42 * fine + 0.31 * mid), 0.30 + 0.14 * worn)
            }
        };
        // The brim is pale, and so is the inside of the mantle and the siphon.
        let inside = body
            * smooth(
                self.wide(p.y) - 0.004,
                self.wide(p.y) - 0.010,
                p.x.hypot(p.z),
            );
        let tube = smooth(-0.055, -0.066, p.z)
            * smooth(BRIM - 0.02, BRIM - 0.04, p.y)
            * smooth(-0.01, 0.02, p.y);
        let glass = match self.dress {
            Dress::Opal => vec3(0.40, 0.45, 0.50),
            Dress::Wine => vec3(0.50, 0.34, 0.31),
            Dress::Abyss => vec3(0.24, 0.11, 0.095),
        };
        let mut c = colour.lerp(glass, 0.85 * inside);
        c = c.lerp(glass.lerp(colour, 0.35), 0.6 * tube);
        Hide {
            colour: c.max(Vec3::splat(0.003)),
            rough,
            dye: dye * (1.0 - inside),
            close,
            thin,
            // Orange on the head and arms, yellow on the mantle, purple below.
            warm: 0.75 * smooth(BRIM, BRIM - 0.05, p.y)
                - smooth(-0.35, -0.95, up + 0.2 * big) * body,
            lift: self.rugged * self.relief(p, n) * (1.0 - inside) * (1.0 - lid),
        }
    }

    /// The hide of the rugged: long folds, warts of three sizes and a few
    /// large horny knobs along the back.
    fn relief(&self, p: Vec3, n: Vec3) -> f32 {
        if self.rugged <= 0.0 {
            return 0.0;
        }
        let bend = p + 0.02 * vec3(cloud(p * 6.0), cloud(p * 6.0 + 7.0), cloud(p * 6.0 + 19.0));
        let around = p.x.atan2(p.z);
        let fold = (around * 13.0 + 5.0 * cloud(p * 5.0)).sin().abs();
        let wart = |size: f32, share: f32, s: f32| {
            let (d, own) = dots(bend / size + s, n);
            let wide = 0.25 + 0.25 * own;
            smooth(wide, 0.1 * wide, d)
                * smooth(1.0 - share, 1.05 - share, (own * 5.0).fract())
                * size
        };
        let up = smooth(-0.3, 0.6, n.z);
        0.0045 * (0.6 - fold)
            + 0.0035 * cloud(p * 22.0)
            + 0.0014 * cloud(p * 90.0)
            + 0.24 * wart(0.052, 0.45, 3.0) * up
            + 0.22 * wart(0.021, 0.70, 11.0) * (0.35 + 0.65 * up)
            + 0.20 * wart(0.009, 0.80, 23.0)
    }

    /// The cells of dye that lie over its flesh.
    #[must_use]
    pub fn skin(&self) -> &'static dye::Skin {
        match self.dress {
            Dress::Opal => &dye::OPAL,
            Dress::Wine => &dye::WINE,
            Dress::Abyss => &dye::ABYSS,
        }
    }

    /// Grown: `fine` is 1 in a game and 6 or more in a portrait, whose
    /// vertices have the colour of the flesh alone: [`Squid::dyed`] and
    /// [`Plan::skin`] say what lies over it.
    #[must_use]
    pub fn body(&'static self, fine: f32) -> Squid {
        let (rest, turns) = self.joints();
        let mut heap = Heap {
            plan: self,
            bare: fine > 2.0,
            dyed: Vec::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        heap.trunk(fine);
        heap.siphon(fine);
        for side in [1.0, -1.0] {
            heap.fin(side, fine);
        }
        for k in 0..10 {
            heap.arm(k, fine);
            heap.suckers(k, fine);
        }
        heap.beak(fine);
        let mut eyes = Vec::new();
        for side in [1.0f32, -1.0] {
            let flip = vec3(side, 1.0, 1.0);
            let from = heap.indices.len();
            let (at, g) = (self.eye_at() * flip, Self::gaze() * flip);
            heap.ball(at, g, fine);
            eyes.push(Eyeball {
                who: self.who,
                bone: HEAD,
                at: at * self.long,
                gaze: g,
                up: (Vec3::Z - g * g.z).normalize(),
                radius: self.eye[1] * self.long,
                indices: from..heap.indices.len(),
            });
        }
        let mut vertices = heap.vertices;
        for v in &mut vertices {
            v.pos *= self.long;
        }
        Squid {
            plan: self,
            dyed: heap.dyed,
            body: Body {
                vertices,
                indices: heap.indices,
                rest: rest.into_iter().map(|p| p * self.long).collect(),
                eyes,
                ..Body::default()
            },
            turns,
        }
    }
}

/// How much closer than its form needs the skin is laid out, so that every
/// cell of dye has an edge of its own: only in a portrait.
fn sharp(fine: f32) -> usize {
    match fine {
        f if f >= 40.0 => 4,
        f if f >= 4.0 => 2,
        _ => 1,
    }
}

/// Four faces from each.
fn halve(points: &mut Vec<Vec3>, tris: &mut Vec<[usize; 3]>) {
    let mut made = std::collections::HashMap::with_capacity(tris.len() * 3 / 2);
    let mut mid = |a: usize, b: usize| {
        *made.entry((a.min(b), a.max(b))).or_insert_with(|| {
            points.push(0.5 * (points[a] + points[b]));
            points.len() - 1
        })
    };
    *tris = tris
        .iter()
        .flat_map(|&[a, b, c]| {
            let (x, y, z) = (mid(a, b), mid(b, c), mid(c, a));
            [[a, x, z], [x, b, y], [z, y, c], [x, y, z]]
        })
        .collect();
}

struct Heap {
    plan: &'static Plan,
    /// Leaves the dye to whoever draws it.
    bare: bool,
    dyed: Vec<[f32; 4]>,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

type Held = ([u8; 4], [f32; 4]);

impl Heap {
    /// A place of the skin on its flesh.
    fn hide(&mut self, pos: Vec3, n: Vec3, h: &Hide, held: Held) {
        let mut colour = h.colour;
        if !self.bare && h.dye > 0.0 {
            let q = pos * self.plan.long * 1000.0 * h.close;
            colour *= self
                .plan
                .skin()
                .seen(
                    q,
                    n,
                    &dye::Mood::even(0.5),
                    dye::Place {
                        many: h.dye,
                        warm: h.warm,
                    },
                )
                .through;
        }
        self.put(pos, colour, h.rough, held);
        if let Some(d) = self.dyed.last_mut() {
            *d = [h.dye, h.close, h.warm, h.thin];
        }
    }

    fn put(&mut self, pos: Vec3, colour: Vec3, rough: f32, held: Held) {
        self.dyed.push([0.0, 1.0, 0.0, 0.0]);
        self.vertices.push(Vertex {
            pos,
            normal: Vec3::ZERO,
            colour,
            rough,
            hair: 0.0,
            grain: Vec3::Z,
            loose: 0.0,
            bones: held.0,
            weights: held.1,
        });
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

    /// Joins rows of `nu` places, closed round.
    fn hoops(&mut self, from: usize, rows: usize, nu: usize) {
        let first = self.indices.len();
        for j in 0..rows - 1 {
            for i in 0..nu {
                let at = |j: usize, i: usize| (from + j * nu + i % nu) as u32;
                let [a, b, c, d] = [at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)];
                self.indices.extend([a, b, c, a, c, d]);
            }
        }
        self.smooths(from, first);
    }

    fn trunk(&mut self, fine: f32) {
        let plan = self.plan;
        let far = |p: Vec3| plan.far(p);
        let room = plan.mantle.iter().fold(0.14, |m: f32, p| m.max(p[1])) + 0.03;
        let cell = 0.0100 / fine.sqrt();
        let skin = nets(
            vec3(-room, -0.05 - 2.6 * plan.thick, -room),
            vec3(room, BRIM + 1.02, room),
            cell,
            &far,
        );
        let (from, first) = (self.vertices.len(), self.indices.len());
        let (mut points, mut tris) = (skin.p, skin.tris);
        for i in 0..=sharp(fine).ilog2() {
            if i > 0 {
                halve(&mut points, &mut tris);
            }
            let step = cell / (1 << i) as f32;
            points = crate::octopus::spread(&points, |&p| {
                (0..3).fold(p, |p, _| {
                    p - slope(&far, p, 0.2 * step) * far(p).clamp(-0.6 * step, 0.6 * step)
                })
            });
        }
        let made = crate::octopus::spread(&points, |&p| {
            let n = slope(&far, p, 0.2 * cell);
            let h = plan.hide(p, n, 0.0, 1.0);
            (p + n * h.lift, n, h, plan.held(p))
        });
        for (p, n, h, held) in made {
            self.hide(p, n, &h, held);
        }
        for t in tris {
            self.indices.extend(t.map(|i| (from + i) as u32));
        }
        self.smooths(from, first);
    }

    /// The siphon lies free under the head: a wide bell out of the mantle, a
    /// narrow throat and a soft lip that hangs a little.
    fn siphon(&mut self, fine: f32) {
        let plan = self.plan;
        let [foot, end] = Plan::spout();
        let nu = ((22.0 * fine.sqrt()) as usize).max(12) * sharp(fine).min(2);
        let nv = ((26.0 * fine.sqrt()) as usize).max(14) * sharp(fine).min(2);
        let glass = match plan.dress {
            Dress::Opal => vec3(0.22, 0.25, 0.30),
            Dress::Wine => vec3(0.30, 0.10, 0.075),
            Dress::Abyss => vec3(0.17, 0.060, 0.050),
        };
        let grid: Vec<(usize, usize)> = (0..=nv)
            .flat_map(|j| (0..nu).map(move |i| (j, i)))
            .collect();
        let line = |t: f32| foot.lerp(end, t) - Vec3::Z * 0.012 * smooth(0.45, 1.0, t) * t;
        let made = crate::octopus::spread(&grid, |&(j, i)| {
            // Out along it, over the lip, and back in.
            let t = j as f32 / nv as f32 * 1.35;
            let back = (t - 1.0).max(0.0);
            let out = t.min(1.0) - back;
            let way = (line(out + 0.01) - line(out - 0.01)).normalize();
            let y = way.cross(Vec3::X).normalize();
            let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
            let n = Vec3::X * c + y * s;
            let (waist, lip) = if plan.dress == Dress::Opal {
                (0.022, 0.0100)
            } else {
                (0.029, 0.0060)
            };
            let r = 0.052 - waist * smooth(0.05, 0.72, out)
                + lip * (smooth(0.70, 0.93, out) - 0.55 * smooth(0.92, 1.0, out))
                - 0.0055 * smooth(0.0, 0.06, back);
            // Soft: it lies in shallow folds.
            let fold = 0.0016 * (3.0 * (i as f32 / nu as f32 * TAU) + 5.0 * out).sin()
                + 0.0016 * cloud(vec3(c, s, out * 3.0) * 1.7);
            let p = line(out) + n * (r + fold * smooth(1.05, 0.6, t));
            let mut h = plan.hide(p, n, 0.0, 1.0);
            let few = if plan.dress == Dress::Opal {
                0.72
            } else {
                0.45
            };
            h.colour = h
                .colour
                .lerp(glass, few + (0.95 - few) * smooth(0.0, 0.08, back));
            h.colour = h.colour.lerp(glass * 1.3, 0.6 * smooth(0.96, 1.0, out));
            h.dye *= 0.16 * smooth(0.02, 0.0, back);
            h.close = 2.1;
            let p = p + n * h.lift * smooth(1.0, 0.8, t);
            let free = smooth(0.10, 0.55, out);
            (
                p,
                n,
                h,
                (
                    [HEAD as u8, SIPHON as u8, 0, 0],
                    [1.0 - free, free, 0.0, 0.0],
                ),
            )
        });
        let from = self.vertices.len();
        for (p, n, h, held) in made {
            self.hide(p, n, &h, held);
        }
        self.hoops(from, nv + 1, nu);
    }

    /// A fin: two skins that meet in a sharp hem.
    fn fin(&mut self, side: f32, fine: f32) {
        let plan = self.plan;
        let rim = plan.fin;
        // Evenly along its rim.
        let mut far = vec![0.0];
        for w in rim.windows(2) {
            let step = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            far.push(far[far.len() - 1] + step);
        }
        let all = far[far.len() - 1];
        let on = |u: f32| {
            let i = far
                .partition_point(|f| *f < u * all)
                .clamp(1, rim.len() - 1);
            let t = (u * all - far[i - 1]) / (far[i] - far[i - 1]);
            // Round through its marks.
            let at = |k: isize| {
                let k = (i as isize + k).clamp(0, rim.len() as isize - 1) as usize;
                Vec3::new(rim[k][1], rim[k][0], 0.0)
            };
            let (a, b, c, d) = (at(-2), at(-1), at(0), at(1));
            let (p, q) = (0.5 * (c - a), 0.5 * (d - b));
            let (t2, t3) = (t * t, t * t * t);
            b * (2.0 * t3 - 3.0 * t2 + 1.0)
                + p * (t3 - 2.0 * t2 + t)
                + c * (3.0 * t2 - 2.0 * t3)
                + q * (t3 - t2)
        };
        let nu = ((22.0 * fine.sqrt()) as usize).max(8) * sharp(fine);
        let nv = ((11.0 * fine.sqrt()) as usize).max(5) * sharp(fine);
        let first = FINS + if side < 0.0 { RAYS } else { 0 };
        let begin = rim[0][0];
        for face in [1.0f32, -1.0] {
            let from = self.vertices.len();
            let start = self.indices.len();
            let grid: Vec<(f32, f32)> = (0..=nu)
                .flat_map(|j| (0..=nv).map(move |i| (j as f32 / nu as f32, i as f32 / nv as f32)))
                .collect();
            let made = crate::octopus::spread(&grid, |&(u, v)| {
                let e = on(u);
                let t = begin + (1.0 - begin) * u;
                let y0 = BRIM + t;
                let foot = vec3((0.48 * plan.wide(y0)).min(0.6 * e.x), y0, plan.lie(y0));
                let torn = 1.0
                    - plan.rugged
                        * (0.10 * cloud(vec3(u * 26.0, side * 5.0, 0.0)).max(0.0)
                            + 0.05 * (u * 90.0).sin().max(0.0))
                        * smooth(0.0, 0.1, u);
                let hem = vec3(torn * e.x, BRIM + e.y, plan.lie(BRIM + e.y) * 0.8);
                let mut p = foot.lerp(hem, v);
                let thick = 0.0085
                    * (1.0 - v).powf(0.7)
                    * smooth(0.0, 0.06, u).max(0.3)
                    * smooth(1.0, 0.8, u).max(0.25);
                p.z += face * thick + 0.004 * v * (u * 19.0).sin();
                p.x *= side;
                let thin = smooth(0.0, 0.7, v);
                let n = vec3(0.2 * side, 0.0, 0.95 * face);
                let h = plan.hide(p, n, thin, 1.15);
                // Which ray holds it: by how far up, and near the root the mantle.
                let r = ((p.y - plan.ray(0)) / (plan.ray(1) - plan.ray(0)))
                    .clamp(0.0, RAYS as f32 - 1.001);
                let (i, f) = (r as usize, r.fract());
                let own = smooth(0.0, 0.35, v);
                let tip = smooth(BRIM + 0.32, BRIM + 0.72, p.y);
                let held = (
                    [
                        (first + i) as u8,
                        (first + i + 1) as u8,
                        MANTLE as u8,
                        TIP as u8,
                    ],
                    [
                        own * (1.0 - f),
                        own * f,
                        (1.0 - own) * (1.0 - tip),
                        (1.0 - own) * tip,
                    ],
                );
                (p, n, h, held)
            });
            for (p, n, h, held) in made {
                self.hide(p, n, &h, held);
            }
            let at = |j: usize, i: usize| (from + j * (nv + 1) + i) as u32;
            for j in 0..nu {
                for i in 0..nv {
                    let [a, b, c, d] = [at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)];
                    if face * side > 0.0 {
                        self.indices.extend([a, b, c, a, c, d]);
                    } else {
                        self.indices.extend([a, c, b, a, d, c]);
                    }
                }
            }
            self.smooths(from, start);
        }
    }

    /// An arm or a tentacle, as a tube with a keel outside and flat inside.
    fn arm(&mut self, k: usize, fine: f32) {
        let plan = self.plan;
        let long = plan.reach(k);
        let turn = Plan::rest(k);
        let nu = ((14.0 * fine.sqrt()) as usize).max(7) * sharp(fine).min(3);
        let mut stations = vec![];
        let mut a = 0.0f32;
        while a < 0.9985 {
            stations.push(a);
            a += (TAU * plan.round(k, a) / nu as f32 * 1.3 / long).max(0.0008);
        }
        stations.push(1.0);
        let grid: Vec<(f32, usize)> = stations
            .iter()
            .flat_map(|&a| (0..nu).map(move |i| (a, i)))
            .collect();
        let root = plan.root(k);
        let made = crate::octopus::spread(&grid, |&(a, i)| {
            let r = plan.round(k, a) * if a >= 1.0 { 0.0 } else { 1.0 };
            let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
            let keel = if k < 8 {
                0.22 * c.max(0.0).powi(6)
            } else {
                0.0
            };
            // Webs run along both sides of the suckers.
            let web = 0.16 * (-((c + 0.55) / 0.22).powi(2)).exp();
            // The third arms carry a wide fin outside.
            let sail = if k / 2 == 2 {
                0.9 * c.max(0.0).powi(8) * smooth(0.02, 0.25, a) * smooth(1.0, 0.6, a)
            } else {
                0.0
            };
            let far = r * (1.0 + keel + web + sail);
            let y = if c < 0.0 { c * 0.78 } else { c };
            let n = turn * vec3(s, y, 0.0);
            let p = root - Vec3::Y * a * long + n * far;
            let mut h = plan.hide(p, n, 0.0, 1.35);
            let p = p + n * h.lift * smooth(0.0, 0.3 * plan.thick, r) * smooth(-0.4, 0.0, c);
            // Pale between the suckers.
            let low = smooth(-0.45, -0.75, c);
            let pale = match plan.dress {
                Dress::Opal => vec3(0.46, 0.44, 0.50),
                Dress::Wine => vec3(0.42, 0.165, 0.035),
                Dress::Abyss => vec3(0.25, 0.095, 0.075),
            };
            if plan.dress == Dress::Wine {
                // Dark over the back of an arm, whichever way it lies.
                let back = smooth(-0.35, 0.25, c + 0.35 * cloud(p * 22.0));
                h.colour = h.colour.lerp(pale * 0.8, 0.8 * (1.0 - back));
                h.colour = h.colour.lerp(vec3(0.038, 0.013, 0.022), 0.8 * back);
            }
            h.colour = h.colour.lerp(pale, 0.8 * low);
            h.dye *= 1.0 - low;
            (p, n, h, Plan::gripped(k, a))
        });
        let from = self.vertices.len();
        for (p, n, h, held) in made {
            self.hide(p, n, &h, held);
        }
        self.hoops(from, stations.len(), nu);
    }

    /// Something round about `way`: rows of how far along, how far out, colour.
    fn turned(&mut self, foot: Vec3, way: Vec3, rows: &[(f32, f32, Vec3)], nu: usize, held: Held) {
        let x = way.any_orthonormal_vector();
        let y = way.cross(x);
        let from = self.vertices.len();
        for &(z, r, colour) in rows {
            for i in 0..nu {
                let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
                self.put(foot + way * z + (x * c + y * s) * r, colour, 0.24, held);
            }
        }
        self.hoops(from, rows.len(), nu);
    }

    /// Cups on short stalks, each with a ring of horn: two rows on an arm, four
    /// on a club.
    fn suckers(&mut self, k: usize, fine: f32) {
        let plan = self.plan;
        let long = plan.reach(k);
        let turn = Plan::rest(k);
        let nu = ((6.0 * fine.sqrt()) as usize).max(5);
        let club = k >= 8;
        let many = plan.suckers;
        let rows = if club { 4 } else { 2 };
        for i in 0..many * 2 {
            let t = (i as f32 + 0.5) / (many * 2) as f32;
            let a = if club {
                0.74 + 0.25 * t
            } else {
                0.05 + 0.94 * t.powf(1.12)
            };
            let r = plan.round(k, a);
            let place = (i % rows) as f32 / (rows - 1) as f32 * 2.0 - 1.0;
            let mut w = 0.30 * r.min(0.55 * plan.thick);
            if club {
                // Those in the middle of the club are the largest.
                w *= if place.abs() < 0.5 { 1.5 } else { 0.75 } * (0.45 + 0.55 * (PI * t).sin());
            }
            let x = place * if club { 0.62 } else { 0.42 } * r;
            let foot = plan.root(k) - Vec3::Y * a * long + turn * vec3(x, -0.72 * r, 0.0);
            let way = turn * vec3(0.35 * place, -1.0, 0.0).normalize();
            // The largest have grown into claws, on the clubs and halfway along
            // the arms.
            let clawed = if club {
                place.abs() < 0.5
            } else {
                (0.30..0.62).contains(&t)
            };
            if plan.claws && clawed {
                self.claw(
                    foot,
                    way,
                    turn * Vec3::NEG_Z,
                    if club { 2.6 } else { 1.9 } * w,
                    nu,
                    Plan::gripped(k, a),
                );
                continue;
            }
            let (skin, rim, deep) = match plan.dress {
                Dress::Opal => (
                    vec3(0.50, 0.48, 0.54),
                    vec3(0.58, 0.56, 0.58),
                    vec3(0.20, 0.17, 0.20),
                ),
                Dress::Wine => (
                    vec3(0.40, 0.160, 0.040),
                    vec3(0.46, 0.260, 0.110),
                    vec3(0.12, 0.045, 0.020),
                ),
                Dress::Abyss => (
                    vec3(0.26, 0.10, 0.080),
                    vec3(0.50, 0.40, 0.30),
                    vec3(0.040, 0.016, 0.014),
                ),
            };
            self.turned(
                foot,
                way,
                &[
                    (-0.3 * w, 0.40 * w, skin),
                    (0.25 * w, 0.42 * w, skin),
                    (0.55 * w, 0.88 * w, skin),
                    (0.90 * w, 1.00 * w, skin),
                    (1.15 * w, 0.90 * w, rim),
                    (1.18 * w, 0.72 * w, rim),
                    (0.95 * w, 0.62 * w, deep),
                    (0.70 * w, 0.0, deep * 0.5),
                ],
                nu,
                Plan::gripped(k, a),
            );
        }
    }

    /// A claw out of a sheath of flesh, bent over towards `back`.
    fn claw(&mut self, foot: Vec3, way: Vec3, back: Vec3, long: f32, nu: usize, held: Held) {
        let flesh = vec3(0.24, 0.085, 0.066);
        let horn = vec3(0.30, 0.19, 0.085);
        let side = way.cross(back).normalize();
        let from = self.vertices.len();
        let rows = [
            (-0.15, 0.30, flesh),
            (0.10, 0.31, flesh),
            (0.26, 0.24, flesh),
            (0.27, 0.17, horn),
            (0.45, 0.145, horn),
            (0.62, 0.11, horn * 0.7),
            (0.80, 0.066, horn * 0.4),
            (0.93, 0.028, horn * 0.2),
            (1.0, 0.0, horn * 0.2),
        ];
        for (t, r, colour) in rows {
            let bend = 1.9 * smooth(0.15, 1.1, t);
            let (s, c) = bend.sin_cos();
            // Along a bow.
            let mid = foot + (way * (t * (1.0 - 0.25 * t * t)) + back * 0.62 * t * t) * long;
            let across = back * c - way * s;
            for i in 0..nu {
                let (s, c) = (i as f32 / nu as f32 * TAU).sin_cos();
                self.put(mid + (across * c + side * s) * r * long, colour, 0.22, held);
            }
        }
        self.hoops(from, rows.len(), nu);
    }

    fn beak(&mut self, fine: f32) {
        let t = self.plan.thick;
        let horn = vec3(0.030, 0.015, 0.010);
        let nu = ((10.0 * fine.sqrt()) as usize).max(8);
        self.turned(
            vec3(0.0, 0.0, 0.0),
            Vec3::NEG_Y,
            &[
                (-0.2 * t, 0.75 * t, vec3(0.42, 0.30, 0.28)),
                (0.55 * t, 0.66 * t, vec3(0.42, 0.30, 0.28)),
                (0.75 * t, 0.45 * t, vec3(0.36, 0.22, 0.20)),
                (0.70 * t, 0.38 * t, horn),
                (1.00 * t, 0.22 * t, horn),
                (1.20 * t, 0.0, horn),
            ],
            nu,
            ([HEAD as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        );
    }

    /// A plain ball for an eye, for whoever draws none of ours.
    fn ball(&mut self, at: Vec3, gaze: Vec3, fine: f32) {
        let ball = self.plan.eye[1];
        let nv = ((9.0 * fine.sqrt()) as usize).max(8);
        let rows: Vec<(f32, f32, Vec3)> = (0..=nv)
            .rev()
            .map(|j| {
                let (s, c) = (j as f32 / nv as f32 * PI).sin_cos();
                let iris = self.plan.who.glance(s / 0.92, 0.0);
                (
                    c * ball,
                    s * ball,
                    if c > 0.0 { iris } else { Vec3::splat(0.3) },
                )
            })
            .collect();
        self.turned(
            at,
            gaze,
            &rows,
            2 * nv,
            ([HEAD as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        );
    }
}

impl Squid {
    /// Its joints as it holds itself.
    #[must_use]
    pub fn posture(&self, hold: &Hold) -> Posture {
        let rest = &self.body.rest;
        let plan = self.plan;
        let long = plan.long;
        let Hold { turn, at, .. } = *hold;
        // The mantle hangs loose about the neck, so the head nods round a
        // place over the eyes.
        let neck = vec3(0.0, 0.08, 0.6 * plan.head[1]) * long;
        let nod = Quat::from_rotation_x(hold.nod);
        let place = |j: usize| at + turn * rest[j];
        let front = |p: Vec3| at + turn * (neck + nod * (p - neck));
        let tip = turn * Quat::from_rotation_x(hold.bend);
        // The end bends round the middle of the mantle.
        let mut joints = vec![
            (turn * nod, front(rest[HEAD])),
            (turn, place(MANTLE)),
            (tip, place(TIP)),
            (turn * nod * hold.aim, front(rest[SIPHON])),
        ];
        let wide = 1.0 + 0.06 * hold.full;
        let mut thick = vec![
            [1.0, 1.0],
            [wide, 1.0],
            [1.0 + 0.03 * hold.full, 1.0],
            [1.0, 1.0],
        ];
        for side in [1.0f32, -1.0] {
            for i in 0..RAYS {
                let j = FINS + i + if side < 0.0 { RAYS } else { 0 };
                // The wave runs from the front of the fin to its end.
                let beat = hold.beat * ((hold.wave - 0.22 * i as f32) * TAU).sin();
                let flap = Quat::from_rotation_y(-side * (beat - 1.15 * hold.wrap));
                let hinge = rest[TIP];
                let t = smooth(BRIM + 0.32, BRIM + 0.72, rest[j].y / long);
                let bent = Quat::IDENTITY.slerp(Quat::from_rotation_x(hold.bend), t);
                joints.push((
                    turn * bent * flap,
                    at + turn * (hinge + bent * (rest[j] - hinge)),
                ));
                thick.push([1.0, 1.0]);
            }
        }
        for k in 0..10 {
            let out = Plan::out(k);
            let more = if k >= 8 { 1.0 + hold.strike } else { 1.0 };
            let far = plan.reach(k) * long;
            let axis = Vec3::NEG_Y.cross(out).normalize();
            let mut p = rest[FIRST + k * JOINTS];
            for i in 0..JOINTS {
                let a = Plan::along(i);
                // Tentacles stay between the arms.
                let bow = hold.open * smooth(-0.05, 0.16, a) - hold.close * smooth(0.12, 0.85, a)
                    + hold.curl * a.powi(3) * 2.0;
                let bow = if k >= 8 {
                    0.35 * hold.open * (1.0 - a)
                } else {
                    bow
                };
                let own = hold.drift[k] * a * a;
                let q = Quat::from_rotation_z(-hold.side * smooth(0.0, 0.9, a) - own.x)
                    * Quat::from_rotation_x(hold.sag * smooth(0.0, 0.7, a) - own.y)
                    * Quat::from_axis_angle(axis, bow);
                joints.push((turn * nod * q, front(p)));
                thick.push([more.sqrt().recip(), more]);
                if i + 1 < JOINTS {
                    p += q * Vec3::NEG_Y * far * (Plan::along(i + 1) - a) * more;
                }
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

    /// Lays limb `k` of a posture along `path`, from its joint `from` on. It
    /// draws in or out to end where the path does, as far as muscle can.
    pub fn lay(&self, now: &mut Posture, k: usize, from: usize, path: &[Vec3], roll: f32) {
        let first = FIRST + k * JOINTS;
        let part = first + from..first + JOINTS;
        let more = crate::octopus::lay(
            &self.body.rest[part.clone()],
            self.turns[first],
            &mut now.pose.joints[part.clone()],
            path,
            if k < 8 { [0.55, 1.15] } else { [0.35, 1.6] },
            roll,
        );
        now.thick[part].fill([more.sqrt().recip(), more]);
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
                let [t, z] = now.thick[j];
                // The mantle is round about `y`, an arm about its own `+Z`.
                let grow = |t: f32, z: f32| {
                    let big = if j < FIRST {
                        vec3(t, z, t)
                    } else {
                        vec3(t, t, z)
                    };
                    own * Mat3::from_diagonal(big) * own.transpose()
                };
                let turn = Mat3::from_quat(*q);
                let m = turn * grow(t, z);
                (
                    m,
                    turn * grow(t.recip(), z.recip()),
                    *at - m * self.body.rest[j],
                )
            })
            .collect();
        crate::octopus::spread(&self.body.vertices, |v| {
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

    /// Moved by Instinct, its joints go on without a jump and never leave it.
    #[test]
    fn they_swim_dash_turn_and_strike_smoothly() {
        for plan in ALL {
            let squid = plan.body(0.4);
            let mut live = jets::Squid::new(plan.long, Vec3::ZERO, 0.0, 0.3);
            let r = live.rates();
            let dt = 0.004 / r.jets.max(r.fins);
            let mut last: Option<(Vec3, Vec<(Quat, Vec3)>)> = None;
            for i in 0..12_000 {
                let (go, hurry) = match i / 2000 {
                    0 | 5 => (Vec3::ZERO, false),
                    1 => (Vec3::Z * 0.5 * r.turns_round, false),
                    2 => (Vec3::X * 0.5 * r.turns_round, false),
                    3 => (Vec3::NEG_Z * r.steady, false),
                    _ => (Vec3::NEG_X * r.dash, true),
                };
                if i == 10_500 {
                    assert!(live.strike());
                }
                live.go(dt, go, None, hurry);
                let now = squid.posture(&Hold::of(&live)).pose.joints;
                assert!(
                    now.iter()
                        .all(|(q, p)| q.is_finite() && p.distance(live.at) < 6.0 * plan.long),
                    "{} in step {i}",
                    plan.name
                );
                if let Some((at, then)) = &last {
                    // The clubs of the tentacles go fastest: 0.99 of their length in 30 ms,
                    // at most half as fast again on the way, and slower in a bigger one.
                    let most = 50.0 * plan.reach(8).max(0.8) * dt / (plan.long / 0.15).sqrt();
                    for (k, (a, b)) in then.iter().zip(&now).enumerate() {
                        let by = ((a.1 - *at) - (b.1 - live.at)).length() / plan.long;
                        assert!(
                            by < most,
                            "{}: joint {k} jumps by {by} in step {i}",
                            plan.name
                        );
                        let turns = a.0.angle_between(b.0);
                        assert!(
                            turns < 0.25,
                            "{}: joint {k} turns by {turns} in step {i}",
                            plan.name
                        );
                    }
                }
                last = Some((live.at, now));
            }
        }
    }

    #[test]
    fn they_hold_together() {
        for plan in ALL {
            let squid = plan.body(0.5);
            assert_eq!(squid.body.rest.len(), FIRST + 10 * JOINTS);
            for v in &squid.body.vertices {
                let sum: f32 = v.weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3 && v.pos.is_finite(), "{v:?}");
            }
            let still = Hold {
                beat: 0.0,
                full: 0.0,
                open: 0.0,
                close: 0.0,
                curl: 0.0,
                strike: 0.0,
                ..Hold::default()
            };
            // As it was grown it lies as its joints lie.
            let same = squid.posed(&squid.posture(&still));
            for (v, (p, _)) in squid.body.vertices.iter().zip(same) {
                assert!(v.pos.distance(p) < 2e-3 * plan.long, "{} {p}", v.pos);
            }
            // Nothing tears as it swims, curls and bends.
            for t in 0..6 {
                let now = Hold {
                    wave: t as f32 / 6.0,
                    full: if t % 2 == 0 { -1.0 } else { 1.0 },
                    open: 0.2 * t as f32,
                    bend: 0.1 * t as f32,
                    ..Hold::default()
                };
                let all = squid.posed(&squid.posture(&now));
                for f in squid.body.indices.chunks_exact(3) {
                    let (a, b) = (f[0] as usize, f[1] as usize);
                    let was = squid.body.vertices[a]
                        .pos
                        .distance(squid.body.vertices[b].pos);
                    let is = all[a].0.distance(all[b].0);
                    assert!(is < 3.0 * was + 0.02 * plan.long, "{was} {is}");
                }
            }
        }
    }
}
