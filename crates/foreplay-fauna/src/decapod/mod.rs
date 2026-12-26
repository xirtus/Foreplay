//! Lobsters, crabs and shrimps. One way to build them all: a [`Plan`] holds
//! what was measured of a kind, and grows into [`Piece`]s, the plates and
//! tubes of its armour. Armour does not bend, so every piece rides on one
//! bone, and the animal moves only in its joints, as living ones do.
//!
//! In millimetres; an animal looks along `z`, `y` is up and `x` to its left.
//! Every bone has a frame of its own, in which its limb runs along `z`.

pub mod crab;
mod grow;
pub mod hermit;
pub mod house;
pub mod lobster;
pub mod prawn;
pub mod spider;
pub mod stand;

pub use grow::Near;
pub use house::House;
pub use stand::Crawler;

use crate::garibaldi::{hash, noise};
use crate::coat::smooth;
use bevy_math::{Vec3, vec2, vec3};
use std::f32::consts::TAU;

/// What a piece is, for the rule of its colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The shell over head and breast.
    Shell,
    /// A ring of the tail.
    Ring,
    /// Its side plates.
    Flap,
    /// The fan at its end.
    Fan,
    /// A paddle under the tail.
    Paddle,
    /// A walking leg: which stretch is `seg`, 3 is the claw at its end.
    Leg,
    /// The arm of a great claw.
    Arm,
    /// Its hand with the fixed finger, and the finger that moves.
    Hand,
    Finger,
    /// Knobs on the edges of both.
    Knob,
    /// The stout base of a feeler, and its whip.
    Base,
    Whip,
    /// The stalk of an eye, and the eye.
    Stalk,
    Eye,
    /// A thorn; `seg` says on what it stands, as a [`Part`] would.
    Thorn,
    /// The jaws' feet before the mouth.
    Mouth,
    /// A bristle.
    Hair,
}

/// A place on a piece.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub part: Part,
    /// Which of its like, from the front.
    pub nth: usize,
    /// Which stretch of its limb.
    pub seg: usize,
    /// 1 on its left, -1 on its right, 0 in the middle.
    pub side: f32,
    /// In the frame of its bone.
    pub p: Vec3,
    /// Round it: 0 above, a quarter on its left, a half below.
    pub u: f32,
    /// Along it.
    pub t: f32,
}

/// What a rule of colour says of it.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub colour: Vec3,
    pub rough: f32,
    /// Out from the smooth form, in millimetres.
    pub lift: f32,
    /// How much light goes through.
    pub clear: f32,
}

impl Look {
    #[must_use]
    pub fn of(colour: Vec3) -> Self {
        Self {
            colour,
            rough: 0.34,
            lift: 0.0,
            clear: 0.0,
        }
    }

    #[must_use]
    pub fn over(self, top: Self, k: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * k;
        Self {
            colour: self.colour.lerp(top.colour, k),
            rough: mix(self.rough, top.rough),
            lift: mix(self.lift, top.lift),
            clear: mix(self.clear, top.clear),
        }
    }
}

/// A tube or a plate on one bone.
#[derive(Clone, Debug)]
pub struct Piece {
    pub bone: usize,
    pub part: Part,
    pub nth: usize,
    pub seg: usize,
    pub side: f32,
    /// Its middle, and half its width with its height above and below, at
    /// steps along it.
    pub way: Vec<Vec3>,
    pub size: Vec<Vec3>,
    /// Which way is up on it.
    pub up: Vec3,
    /// 1 is an oval, less is a box, more is a lens.
    pub full: f32,
    /// Where it splits into two horns, and where those end.
    pub fork: Option<[f32; 2]>,
}

/// A smooth line through all of them.
fn through(line: &[Vec3], t: f32) -> Vec3 {
    let n = line.len() - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 1e-4);
    let (i, f) = (x as usize, x.fract());
    let get = |k: isize| line[(i as isize + k).clamp(0, n as isize) as usize];
    let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
    let slope = |a: Vec3, b: Vec3, c: Vec3| {
        // Never past its neighbours.
        let (l, r) = (b - a, c - b);
        let one = |l: f32, r: f32| {
            if l * r <= 0.0 {
                0.0
            } else {
                2.0 * l * r / (l + r)
            }
        };
        vec3(one(l.x, r.x), one(l.y, r.y), one(l.z, r.z))
    };
    let (m, k) = (slope(p, q, r), slope(q, r, s));
    let (m, k) = (
        if i == 0 { r - q } else { m },
        if i + 1 == n { r - q } else { k },
    );
    let (f2, f3) = (f * f, f * f * f);
    q * (2.0 * f3 - 3.0 * f2 + 1.0)
        + m * (f3 - 2.0 * f2 + f)
        + r * (3.0 * f2 - 2.0 * f3)
        + k * (f3 - f2)
}

impl Piece {
    /// The smooth form at `u` round it and `t` along it, and which way is out.
    #[must_use]
    pub fn form(&self, u: f32, t: f32) -> (Vec3, Vec3) {
        let mid = through(&self.way, t);
        let run = (through(&self.way, (t + 0.01).min(1.0))
            - through(&self.way, (t - 0.01).max(0.0)))
        .normalize_or(Vec3::Z);
        let x = self.up.cross(run).normalize_or(Vec3::X);
        let y = run.cross(x);
        let size = through(&self.size, t);
        let (s, c) = (u * TAU).sin_cos();
        let round = |v: f32| v.abs().powf(self.full).copysign(v);
        let high = if c > 0.0 { size.y } else { size.z };
        let out = x * s / size.x.max(0.05) + y * c / high.max(0.05);
        if let Some([from, to]) = self.fork
            && mid.z > from
        {
            // Each half draws together into a horn of its own; the edges
            // between them run back to the notch.
            let far = ((mid.z - from) / (to - from)).clamp(0.0, 1.0);
            let half = 0.5 * size.x * (1.0 - far.powf(1.6)).max(0.0).powf(0.62);
            let (q, side, over) = (round(s).abs(), 1.0f32.copysign(s), 1.0f32.copysign(c));
            let a = 2.0 * q - 1.0;
            let arch = (1.0 - a * a).max(0.0).sqrt();
            let both = smooth(0.0, 0.45, far);
            let tall = high * half / (0.5 * size.x);
            let up = (high * round(c).abs()).min(tall * 1.15);
            let wide = side * (size.x - half + a * half);
            let p = mid + x * wide + y * over * (up + (tall * arch - up) * both);
            // The middle of the snout where it splits.
            let notch = vec3(0.0, mid.y + (mid.z - from) * 0.25, from);
            let own = x * side * a + y * over * arch;
            return (
                notch.lerp(p, smooth(0.0, 0.10, q)),
                out.normalize_or(y).lerp(own, both).normalize_or(y),
            );
        }

        (
            mid + x * round(s) * size.x + y * round(c) * high,
            out.normalize_or(y),
        )
    }

    #[must_use]
    pub fn place(&self, u: f32, t: f32) -> Place {
        let (p, _) = self.form(u, t);
        Place {
            part: self.part,
            nth: self.nth,
            seg: self.seg,
            side: self.side,
            p,
            u,
            t,
        }
    }

    /// The skin with all that stands out of it.
    #[must_use]
    pub fn skin(&self, paint: fn(&Place) -> Look, u: f32, t: f32) -> (Vec3, Look) {
        let (p, out) = self.form(u, t);
        let look = paint(&Place {
            part: self.part,
            nth: self.nth,
            seg: self.seg,
            side: self.side,
            p,
            u,
            t,
        });
        // Nothing stands out where the piece closes.
        let shut = through(&self.size, t);
        let room = shut.x.min(shut.y.max(shut.z)).max(0.0);
        (
            p + out * look.lift.clamp(-0.8 * room, 2.0 * room + 0.02),
            look,
        )
    }

    /// Its length and the most it is round, in millimetres.
    #[must_use]
    pub fn span(&self) -> (f32, f32) {
        let long = self
            .way
            .windows(2)
            .map(|w| w[0].distance(w[1]))
            .sum::<f32>();
        let step = self
            .size
            .windows(2)
            .map(|w| (w[0] - w[1]).abs().max_element())
            .sum::<f32>();
        let round = self
            .size
            .iter()
            .map(|s| 4.0 * s.x + 2.0 * (s.y + s.z))
            .fold(0.0, f32::max);
        (long + 0.5 * step, 0.82 * round)
    }
}

/// A stretch of a limb: how long, and half how wide and high.
#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub long: f32,
    pub wide: f32,
    pub high: f32,
}

pub const fn link(long: f32, wide: f32, high: f32) -> Link {
    Link { long, wide, high }
}

/// A walking leg.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    /// Where it leaves the shell, on the left.
    pub root: [f32; 3],
    /// Thigh, wrist, shin and claw.
    pub links: [Link; 4],
    /// Where it treads: to the side, and ahead.
    pub foot: [f32; 2],
    /// It ends in a small pair of pincers.
    pub nip: bool,
}

/// A great claw.
#[derive(Clone, Copy, Debug)]
pub struct Claw {
    pub root: [f32; 3],
    /// Thigh, wrist and hand.
    pub arm: [Link; 3],
    /// Share of the hand that is palm.
    pub palm: f32,
    /// Directions of thigh, wrist and hand, on the left.
    pub ways: [[f32; 3]; 3],
    /// How far the finger stands open, in radians.
    pub open: f32,
    /// How stout the right one is against the left.
    pub other: f32,
    /// Knobs on the edge, and their size.
    pub knobs: (u32, f32),
    /// How far the fingers bend to each other.
    pub hook: f32,
}

/// The rings of the tail.
#[derive(Clone, Copy, Debug)]
pub struct Tail {
    /// Each: how long, half its width, its height above and below.
    pub rings: [[f32; 4]; 6],
    /// How far each bends down on the one before.
    pub curl: [f32; 6],
    /// How far its side plates hang down.
    pub flap: f32,
    /// The middle blade and those beside it: length and half width.
    pub fan: [[f32; 2]; 2],
    /// How far the outer blades are spread.
    pub spread: f32,
    /// Length of the paddles.
    pub paddle: f32,
}

/// A feeler.
#[derive(Clone, Copy, Debug)]
pub struct Feeler {
    pub root: [f32; 3],
    /// The stretches of its base: length and radius.
    pub base: [[f32; 2]; 3],
    /// Which way they go.
    pub way: [f32; 3],
    /// Length and radius of its whip, and how many it has.
    pub whip: [f32; 2],
    pub whips: usize,
    /// Which way the whip bends off.
    pub bend: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub root: [f32; 3],
    pub way: [f32; 3],
    pub stalk: f32,
    pub ball: f32,
    /// How much longer than wide its ball is.
    pub oval: f32,
}

/// A plate of the face: its middle, half its size, and which it is, for its
/// colour. Off the middle there is one on each side.
#[derive(Clone, Copy, Debug)]
pub struct Plate {
    pub at: [f32; 3],
    pub size: [f32; 3],
    pub tone: usize,
    /// How far its lower end is swung back, in radians.
    pub lean: f32,
    /// How far its lower end is swung outward.
    pub splay: f32,
}

impl Plate {
    #[must_use]
    pub const fn splayed(mut self, by: f32) -> Self {
        self.splay = by;
        self
    }
}

pub const fn plate(tone: usize, at: [f32; 3], size: [f32; 3], lean: f32) -> Plate {
    Plate {
        at,
        size,
        tone,
        lean,
        splay: 0.0,
    }
}

/// How far the shell sinks round a point, with a raised rim.
#[must_use]
pub fn hollow(p: Vec3, at: [f32; 3], r: f32, deep: f32) -> f32 {
    let d = vec3(p.x.abs(), p.y, p.z).distance(at.into()) / r;
    let rim = (-((d - 1.12) / 0.14).powi(2)).exp();
    0.22 * deep * rim - deep * crate::coat::smooth(1.0, 0.45, d)
}

/// A thorn on the shell: along it, round it, where it points, its length and
/// half its width.
#[derive(Clone, Copy, Debug)]
pub struct Thorn {
    pub t: f32,
    pub u: f32,
    pub way: [f32; 3],
    pub long: f32,
    pub wide: f32,
}

pub const fn thorn(t: f32, u: f32, way: [f32; 3], long: f32, wide: f32) -> Thorn {
    Thorn {
        t,
        u,
        way,
        long,
        wide,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// The shell from its hind edge to the front: `z`, `y`, half its width,
    /// its height above and below.
    pub shell: &'static [[f32; 5]],
    pub full: f32,
    /// How high it carries it.
    pub high: f32,
    /// How far its front is raised, in radians.
    pub nose: f32,
    /// Where its snout splits into two horns, and where those end.
    pub fork: Option<[f32; 2]>,
    pub thorns: &'static [Thorn],
    /// Rows of smaller thorns all over the shell: how many, and their length.
    pub rough: (u32, f32),
    pub tail: Option<Tail>,
    pub claw: Option<Claw>,
    pub legs: &'static [Leg],
    pub feelers: &'static [Feeler],
    pub eye: Eye,
    /// The feet before the mouth: root, length, radius; or broad doors.
    pub mouth: ([f32; 3], f32, f32),
    pub doors: bool,
    pub plates: &'static [Plate],
    /// The scale beside the first feeler: its length and half its width.
    pub scale: [f32; 2],
    /// Bristles: share of what a grown one has.
    pub hairy: f32,
    /// Tufts of weed that grow on its back.
    pub moss: u32,
    pub paint: fn(&Place) -> Look,
    /// It walks to its side.
    pub sideways: bool,
    /// The snail shell it lives in and carries about.
    pub house: Option<House>,
}

pub static ALL: &[&Plan] = &[
    &lobster::SPINY,
    &lobster::CLAWED,
    &crab::DUNGENESS,
    &crab::SALLY,
    &spider::SHEEP,
    &prawn::SPOT,
    &hermit::BLUEBAND,
];

#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}

/// Clouds that fill space, about -1 to 1.
#[must_use]
pub fn cloud(p: Vec3) -> f32 {
    let one = |p: Vec3| {
        let k = p.z.floor();
        let f = p.z - k;
        let f = f * f * (3.0 - 2.0 * f);
        let at = |k: f32| noise(vec2(p.x + 37.0 * k, p.y - 19.0 * k));
        at(k) + (at(k + 1.0) - at(k)) * f
    };
    0.60 * one(p) + 0.32 * one(p * 2.17 + 5.1) + 0.18 * one(p * 4.63 + 13.7)
}

/// The nearest of scattered points: how far off it is, and a number of its
/// own.
#[must_use]
pub fn dots(p: Vec3) -> (f32, f32) {
    let i = p.floor();
    let own = |c: Vec3, k: f32| hash(vec2(c.x + 17.0 * c.z, c.y - 31.0 * c.z) + k);
    let mut best = (f32::MAX, 0.0);
    for k in 0..27 {
        let c = i + vec3(
            (k % 3) as f32 - 1.0,
            (k / 3 % 3) as f32 - 1.0,
            (k / 9) as f32 - 1.0,
        );
        let at = c + 0.5 + 0.9 * (vec3(own(c, 3.7), own(c, 41.3), own(c, 97.1)) - 0.5);
        let d = p.distance(at);
        if d < best.0 {
            best = (d, own(c, 77.0));
        }
    }
    best
}
