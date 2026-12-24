//! What the birds of the sea share. A [`Kind`] is one of them on paper, in
//! millimetres: its outline standing and flying, bill, wings, tail, legs and
//! colours, each measured. From it grow the portrait, the body that stands,
//! walks and floats, the one that flies, and a plain one for far away.
//!
//! A bird looks along +z, its left is +x, and the middle is the root of its
//! bill.

use crate::Body;
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT, coated};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat, coat_by};
use crate::shape::luck;
use crate::toucan::trail;
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{EyeAnatomy, EyeRecipe, IrisMaps, IrisRecipe, Pigment, ScleraRecipe};
use std::f32::consts::{PI, TAU};

// Numbered as the owl's, which lays its coat the same way.
pub const DOWNY: u8 = 3;
pub const MANTLE: u8 = 4;
pub const COVERT: u8 = 5;
pub const QUILL: u8 = 6;
pub const TAIL: u8 = 7;
pub const THIGH: u8 = 8;
/// Quills of the arm that lie shut, over those of the hand.
pub const TERTIAL: u8 = 9;

/// Places along a line, each with a value there.
pub type Line = &'static [[f32; 2]];

/// One way to hold the body: from the root of the bill to the tip of the tail.
#[derive(Debug)]
pub struct Shape {
    /// Up, ahead, and from there to the back, the belly and either side.
    pub line: &'static [[f32; 5]],
    /// Where neck, rump and tail begin, along that line.
    pub marks: [f32; 3],
    /// Height of the eye, and how far ahead it is.
    pub eye: Vec2,
    /// How far the bill points down.
    pub bow: f32,
}

/// The bill: ahead of its root, and up.
#[derive(Debug)]
pub struct Bill {
    pub ridge: &'static [[f32; 2]],
    pub mouth: &'static [[f32; 2]],
    pub under: &'static [[f32; 2]],
    /// Half its width along its length.
    pub wide: Line,
    /// Its colour: a place of it, 0 at the edge of the mouth to 1 on the
    /// ridge or below, and whether it is the upper half.
    pub horn: fn(Vec3, f32, bool) -> Vec3,
    /// How much of the light goes through it.
    pub clear: f32,
}

/// The shut wing on its flank.
#[derive(Debug)]
pub struct Shut {
    /// Where its bend is along the standing body, and how long it is.
    pub bend: f32,
    pub long: f32,
    /// Its upper and lower edge, by the share of its length.
    pub top: Line,
    pub low: Line,
    /// Longest quills of hand and arm.
    pub hand: f32,
    pub arm: f32,
    /// How slim and pointed its coverts are, 0..1.
    pub lance: f32,
}

#[derive(Debug)]
pub struct Tail {
    /// Feathers on either side, their length in the middle and outside.
    pub pairs: u64,
    pub long: [f32; 2],
    pub half: f32,
    /// How far they fan out in the air.
    pub fan: f32,
}

#[derive(Debug)]
pub struct Legs {
    pub hip: Vec3,
    pub hock: Vec3,
    pub foot: Vec3,
    /// Half the thickness of the shank, and the longest toe.
    pub thick: f32,
    pub toe: f32,
    /// All four toes in one web, as pelicans and cormorants have them.
    pub four: bool,
    pub colour: Vec3,
    pub web: Vec3,
    /// How far back the feet lie in the air.
    pub tucked: f32,
}

/// A place on the coat, for the paint.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub kind: u8,
    /// 0 at the bill, 1 where the neck ends, 2 at the rump, 3 at the tail; on
    /// the open wing 0 at the shoulder and 1 at the fingertips.
    pub q: f32,
    /// Round the body, 0 on the back; on the wing how far back it lies, 0..1.
    pub r: f32,
    /// 0..1 to the tip of the feather, and -1..1 across it.
    pub u: f32,
    pub v: f32,
    pub below: bool,
    /// Which quill it is, counted outwards from the wrist on the hand and
    /// inwards on the arm.
    pub count: u64,
    /// Every feather's own luck, 0..1.
    pub own: f32,
}

/// How a kind gets its fish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hunt {
    /// Falls on it from so many metres, and goes right under.
    Plunge(f32),
    /// Picks it off the water as it flies by.
    Snatch,
    /// Dives from where it floats and swims after it.
    Chase,
}

#[derive(Debug)]
pub struct Kind {
    pub name: &'static str,
    pub stand: Shape,
    pub fly: Shape,
    pub bill: Bill,
    /// Radius of the ball and of what is seen of it.
    pub ball: f32,
    pub open: f32,
    pub iris: Vec3,
    /// How much of that the pupil takes in daylight, 0..1.
    pub pupil: f32,
    /// The naked ring round it.
    pub ring: Vec3,
    /// Lengths of the small feathers, by the same numbers as [`Spot::q`].
    pub plumes: Line,
    /// Their width, as a share of their length.
    pub slim: f32,
    /// Naked skin: bare where more than 0, by its spot and its place in units
    /// of the eye from there.
    pub bare: fn(Spot, Vec3) -> f32,
    /// And its colour, by its place in units of the eye from there.
    pub naked: fn(Vec3) -> Vec3,
    /// Long feathers at the back of the head: where, how far to either side
    /// of it, and how much longer.
    pub crest: [f32; 3],
    pub shut: Shut,
    pub arm: &'static Arm,
    /// How far back the coverts reach on the open wing.
    pub reach: Line,
    pub hand: &'static [f32],
    /// Quills of the arm: how many, and their length at wrist and elbow.
    pub arms: (u64, [f32; 2]),
    /// How slim and free the fingers are, 0..1.
    pub fingers: f32,
    pub tail: Tail,
    pub legs: Legs,
    pub paint: fn(Spot) -> Vec3,
    pub manner: Manner,
    pub hunt: Hunt,
    /// How deep it lies in the water, as a share of its trunk; 0 for one that
    /// never sits on it.
    pub draft: f32,
}

fn lofted(line: &[[f32; 5]]) -> Loft {
    let line: Vec<Slice> = line
        .iter()
        .map(|&[y, z, up, down, wide]| Slice {
            at: vec3(0.0, y, z),
            up,
            down,
            wide,
        })
        .collect();
    let run = line[0].at - line[1].at;
    let mut l = Loft::new(&line, vec3(0.0, run.z, -run.y).normalize());
    l.square = 0.92;
    l
}

#[must_use]
pub fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise,
        sunk: false,
        dome: 0.09,
        kind,
        seed,
    }
}

#[must_use]
pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.6,
        pitch: (0.24 + 0.005 * long).min(0.75),
        slant: 1.0,
        loose,
        shaft: 0.09 + 0.005 * long,
        down: 0.2,
    }
}

/// What is a feather's own, whatever its number.
#[must_use]
pub fn own(seed: u64) -> f32 {
    let mixed = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 44) as f32 * 1e-3;
    luck(mixed, 5.0)
}

impl Shape {
    /// 0 at the bill, 1 where the neck ends, 2 at the rump, 3 at the tail.
    #[must_use]
    pub fn part(&self, a: f32) -> f32 {
        let [n, r, t] = self.marks;
        level(
            &[[0.0, 0.0], [n, 1.0], [r, 2.0], [t, 3.0], [2.0 * t, 4.0]],
            a,
        )
    }
}

impl Kind {
    #[must_use]
    pub fn shape(&self, flying: bool) -> &Shape {
        if flying { &self.fly } else { &self.stand }
    }

    #[must_use]
    pub fn trunk(&self, flying: bool) -> Loft {
        let shape = self.shape(flying);
        let mut l = lofted(shape.line);
        // A brow over either eye.
        for side in [1.0f32, -1.0] {
            let wide = l.slice(0.35 * shape.marks[0]).wide * 0.8;
            l.swell.push((
                vec3(
                    side * wide,
                    shape.eye.x + 1.25 * self.open,
                    shape.eye.y + 0.3 * self.open,
                ),
                vec3(side * 0.42, 0.05, 0.08) * self.open,
                1.15 * self.open,
            ));
        }
        l
    }

    /// How large its wing is against a crow's.
    fn size(&self) -> f32 {
        self.shut.long / 304.0
    }

    /// The skin of one half of the bill: `v` from root to tip, `u` from the
    /// mouth on its left over its edge to the mouth on its right. Not yet bowed.
    fn sheath(&self, upper: bool, u: f32, v: f32) -> Vec3 {
        let bill = &self.bill;
        let edge = if upper { bill.ridge } else { bill.under };
        let h = 1.0 - (2.0 * u - 1.0).abs();
        let side = if u < 0.5 { 1.0 } else { -1.0 };
        let (s, c) = (h * PI * 0.5).sin_cos();
        let (up, out) = (s.max(0.0).powf(0.9), c.max(0.0).powf(0.80));
        let q = trail(bill.mouth, v).lerp(trail(edge, v), up);
        let mut half = level(bill.wide, q.x);
        half *= if upper {
            1.0 - 0.10 * smooth(0.55, 0.95, up)
        } else {
            0.93
        };
        vec3(side * half * out, q.y, q.x)
    }

    /// The same where it belongs on the bird, and its colour.
    #[must_use]
    pub fn beak(&self, flying: bool, upper: bool, u: f32, v: f32) -> (Vec3, Vec3) {
        let p = self.sheath(upper, u, v);
        let h = 1.0 - (2.0 * u - 1.0).abs();
        (
            Quat::from_rotation_x(self.shape(flying).bow) * p,
            (self.bill.horn)(p, h, upper),
        )
    }

    /// The tip of its bill.
    #[must_use]
    pub fn tip(&self, flying: bool) -> Vec3 {
        self.beak(flying, true, 0.5, 1.0).0
    }

    /// Middle of its left ball, by the skin there, and where it looks.
    #[must_use]
    pub fn eye(&self, body: &Loft, flying: bool) -> (Vec3, Vec3) {
        let want = self.shape(flying).eye;
        let (mut best, mut spot) = (f32::MAX, Vec2::ZERO);
        let far = self.shape(flying).marks[0];
        for i in 0..200 {
            for j in 0..160 {
                let q = vec2(far * i as f32 / 200.0, 0.3 + j as f32 * 0.012);
                let p = body.at(q.x, q.y);
                let d = vec2(p.y - want.x, p.z - want.y).length();
                if d < best {
                    (best, spot) = (d, q);
                }
            }
        }
        let n = (body.out(spot.x, spot.y) + vec3(0.0, -0.05, 0.12)).normalize();
        (body.at(spot.x, spot.y) - n * (self.ball * 0.64), n)
    }

    /// Its eye, to grow and draw with `foreplay_eyes`: the ball has a radius of
    /// 12 there and of [`Kind::ball`] here. Fibres run fine and straight from
    /// the pupil out, without the pits of a person's.
    #[must_use]
    pub fn sight(&self, seed: u32) -> EyeRecipe {
        let man = EyeAnatomy::default();
        let limbus_radius = self.open / self.ball * man.globe_radius;
        // A dark one is full of pigment, a bright one shows its threads.
        let dark = smooth(0.25, 0.02, self.iris.max_element());
        let anatomy = EyeAnatomy {
            limbus_radius,
            cornea_radius: limbus_radius * 1.13,
            iris_root_depth: 0.9,
            pupil_radius: self.pupil * limbus_radius,
            ..man
        };
        let ground = Pigment::new(0.35 + 5.2 * dark, 2.4 - 1.6 * dark);
        let iris = IrisRecipe {
            inner: ground.scaled(1.25),
            outer: ground,
            cells: None,
            collarette: 0.20,
            fibres: 3800,
            crypts: 0,
            furrows: 3,
            freckles: 5,
            root_ring: 1.0,
            relief: 0.8,
            seed,
        };
        let sclera = ScleraRecipe {
            tint: self.ring * 0.5,
            seed: seed ^ 0xa11,
            ..ScleraRecipe::default()
        };
        EyeRecipe {
            anatomy,
            iris,
            sclera,
        }
    }

    /// What to multiply a grown iris with, for the colour measured on the bird.
    #[must_use]
    pub fn dye(&self, iris: &IrisMaps) -> Vec3 {
        let mut mean = Vec3::ZERO;
        for i in 0..400 {
            let i = i as f32;
            mean += iris
                .sample(0.2 + 0.6 * (i * 0.618).fract(), i * 2.399 % TAU)
                .albedo;
        }
        self.iris / (mean / 400.0).max(Vec3::splat(1e-4))
    }

    /// Colour of a feather at `u` and `v`.
    #[must_use]
    pub fn tint(&self, f: &Feather3, flying: bool, u: f32, v: f32, below: bool) -> Vec3 {
        (self.paint)(self.spot(f, flying, u, v, below))
    }

    #[must_use]
    pub fn spot(&self, f: &Feather3, flying: bool, u: f32, v: f32, below: bool) -> Spot {
        let wing = matches!(f.kind, HAND_QUILL | ARM_QUILL | LINING | UPPER_COVERT);
        let (q, r) = if wing {
            let q = f.root.x / self.arm.tips;
            // Where on the wing this very part of the feather lies.
            let on = if matches!(f.kind, LINING | UPPER_COVERT) {
                u * f.vane.long
            } else {
                0.0
            };
            (q, (f.root.y.abs() + on) / level(self.reach, f.root.x))
        } else {
            (self.shape(flying).part(f.root.x), f.root.y.abs())
        };
        Spot {
            kind: f.kind,
            q,
            r,
            u,
            v,
            below,
            count: if matches!(f.kind, HAND_QUILL | ARM_QUILL | QUILL | TERTIAL | TAIL) {
                f.seed % 100
            } else {
                0
            },
            own: own(f.seed),
        }
    }

    /// Upper and lower edge of the shut wing, `x` from its bend back.
    fn edges(&self, x: f32) -> [f32; 2] {
        let t = x / self.shut.long;
        let s = self.size();
        // The front is round.
        let round = smooth(-8.0 * s, 34.0 * s, x).powf(0.6);
        let (top, low) = (level(self.shut.top, t), level(self.shut.low, t));
        let mid = 0.62 * top + 0.38 * low;
        [mid + (top - mid) * round, mid + (low - mid) * round]
    }

    /// Whether the shut wing hides that place.
    #[must_use]
    pub fn covered(&self, a: f32, r: f32) -> bool {
        let x = a - self.shut.bend;
        let [top, low] = self.edges(x);
        let t = x / self.shut.long;
        t > 0.07 && t < 0.72 && r.abs() > top + 0.30 && r.abs() < low - 0.22
    }

    /// The coat of head, trunk and tail, with the wings shut or without them.
    #[must_use]
    pub fn dress(&self, body: &Loft, flying: bool) -> Vec<Feather3> {
        let shape = self.shape(flying);
        let (s, open) = (self.size(), self.open);
        let [neck, _, tail] = shape.marks;
        let mut all = coat_by(
            body,
            21,
            [0.8, tail + 0.22 * (body.long() - tail)],
            0.5,
            |a, r, seed| {
                let p = body.at(a, r);
                let from = if a < neck {
                    vec2(p.y - shape.eye.x, p.z - shape.eye.y).length()
                } else {
                    99.0
                };
                let q = shape.part(a);
                let spot = Spot {
                    kind: DOWNY,
                    q,
                    r: r.abs(),
                    u: 0.0,
                    v: 0.0,
                    below: false,
                    count: 0,
                    own: 0.0,
                };
                if from < 1.26 * open
                    || (!flying && self.covered(a, r))
                    || (self.bare)(
                        spot,
                        vec3(p.x.abs(), p.y - shape.eye.x, p.z - shape.eye.y) / open,
                    ) > 0.0
                {
                    return None;
                }
                let back = smooth(1.45, 1.15, r.abs());
                let stiff = back * smooth(0.92, 1.12, q) * smooth(2.9, 2.6, q);
                let kind = if stiff > 0.5 { MANTLE } else { DOWNY };
                let [at, wide, more] = self.crest;
                let crest = smooth(wide, 0.3 * wide, (q - at).abs()) * smooth(1.0, 0.5, r.abs());
                let long = level(self.plumes, q) * (1.0 + 0.35 * stiff);
                let lance = self.shut.lance * stiff;
                let slim = self.slim * (1.0 + 0.10 * smooth(0.5, 1.5, q)) * (1.0 - 0.38 * lance);
                let mut f = vane(long * 1.2, long * slim, 0.9 - 0.45 * stiff);
                f.long += more * crest * (0.6 + 0.8 * own(seed));
                f.tip += 0.3 * lance;
                let [top, _] = self.edges(a - self.shut.bend);
                let x = (a - self.shut.bend) / self.shut.long;
                // Those of the back lie over the edge of the wing, and those of the
                // breast fold up over its front.
                let over = smooth(top + 0.30, top - 0.05, r.abs())
                    * smooth(-0.08, 0.03, x)
                    * smooth(0.60, 0.48, x);
                let bend =
                    smooth(-0.07, 0.0, x) * smooth(0.14, 0.05, x) * smooth(2.4, 1.9, r.abs());
                let lift = if flying { 0.0 } else { over.max(bend) };
                f.down *= 1.0 - 0.8 * lift;
                let mut one = plume(
                    vec2(a, r),
                    kind,
                    f,
                    [
                        0.2 + 4.0 * s * lift,
                        0.6 + 0.045 * long + 0.8 * more * crest,
                    ],
                    1,
                );
                one.sunk = true;
                // Away round the eye.
                let up = if r.abs() < 1.3 { -1.0 } else { 1.0 };
                one.aim = r.signum() * up * 0.5 * smooth(open + 6.5, open + 1.5, from);
                Some(one)
            },
        );
        let t = &self.tail;
        for side in [1.0f32, -1.0] {
            for i in 0..t.pairs {
                let k = i as f32 / (t.pairs - 1).max(1) as f32;
                let long = t.long[0] + (t.long[1] - t.long[0]) * k.powf(1.4);
                let half = t.half * (1.0 - 0.15 * k);
                let mut f = vane(long, half, 0.15);
                f.half = if side > 0.0 {
                    [half, half * 0.6]
                } else {
                    [half * 0.6, half]
                };
                f.tip = 0.13;
                f.shaft = 0.6 + 0.0025 * long;
                f.slant = 1.3;
                let mut one = plume(
                    vec2(tail, side * (0.14 + 1.35 * k)),
                    TAIL,
                    f,
                    [3.4 - 2.4 * k, 0.8],
                    700 + i + if side > 0.0 { 0 } else { 100 },
                );
                one.dome = 0.05;
                if flying {
                    one.aim = side * t.fan * k;
                }
                all.push(one);
            }
            if !flying {
                self.fold(body, side, &mut all);
            }
        }
        all
    }

    /// The shut wing.
    fn fold(&self, body: &Loft, side: f32, all: &mut Vec<Feather3>) {
        let (w, s) = (&self.shut, self.size());
        let place = |x: f32, q: f32| {
            let [top, low] = self.edges(x);
            vec2(w.bend + x, side * (top + (low - top) * q))
        };
        let mut add =
            |x: f32, q: f32, to: f32, kind: u8, mut f: Vane, rise: [f32; 2], seed: u64| {
                if kind == QUILL {
                    let h = f.half[0];
                    f.half = if side > 0.0 {
                        [h, h * 0.45]
                    } else {
                        [h * 0.45, h]
                    };
                }
                let (a, b) = (place(x, q), place(x + f.long, to));
                let k = body.stretch(a.x + 0.5 * f.long, a.y);
                let seed = seed + if side > 0.0 { 0 } else { 1_000_000 };
                let mut one = plume(a, kind, f, rise.map(|h| h * s), seed);
                one.aim = ((b.y - a.y) * k.y / f.long).atan();
                one.dome = 0.045;
                all.push(one);
            };
        // The hand reaches beyond the rest, one tip behind the other.
        let hands = self.hand.len() as u64;
        for i in 0..hands {
            let t = i as f32 / (hands - 1) as f32;
            let mut f = vane(w.hand * (0.62 + 0.38 * smooth(0.0, 1.0, t)), 13.0 * s, 0.10);
            f.tip = 0.24;
            f.shaft = 1.2 * s;
            f.slant = 1.5;
            add(
                (0.25 - 0.01 * t) * w.long,
                0.66 + 0.30 * t,
                0.36 + 0.42 * t,
                QUILL,
                f,
                [9.6 - 4.0 * t, 2.2],
                500 + i,
            );
        }
        let arms = self.arms.0.min(16);
        for i in 0..arms {
            let t = i as f32 / (arms - 1) as f32;
            let mut f = vane(w.arm * (1.0 - 0.22 * t), 16.0 * s, 0.12);
            f.tip = 0.34;
            f.shaft = 1.0 * s;
            f.slant = 1.4;
            let q = 0.86 - 0.70 * t.powf(1.15);
            add(
                (0.26 - 0.02 * t) * w.long,
                q,
                q * 0.94,
                TERTIAL,
                f,
                [10.6 + 1.0 * t - 3.0 * smooth(0.7, 1.0, t), 2.4],
                600 + i,
            );
        }
        let (mut row, mut x) = (0u64, 0.33 * w.long);
        while x > -8.0 * s {
            let t = smooth(-8.0 * s, 0.33 * w.long, x);
            let long = (17.0 + 60.0 * t.powf(1.3)) * s;
            let half = long * (0.28 - 0.085 * t) * (1.0 - 0.36 * w.lance);
            let [top, low] = self.edges(x);
            let wide = (low - top) * body.stretch(w.bend + x, side * 0.5 * (top + low)).y;
            let count = (wide / (half * 0.95)).ceil() as u64;
            for i in 0..count {
                let seed = 10_000 + row * 100 + i;
                let j = |k: u32| luck(seed as f32 * 0.013, k as f32) - 0.5;
                let q = (i as f32 + 0.25 + 0.5 * (row % 2) as f32 + 0.3 * j(1)) / count as f32;
                let mut f = vane(
                    long * (1.0 + 0.2 * j(2)),
                    half * (1.0 + 0.2 * j(5)),
                    0.20 + 0.35 * (1.0 - t),
                );
                f.tip = 0.55 + 0.35 * w.lance;
                f.down = 0.08 * t;
                let h = (12.0 + 0.8 * (1.0 - t) + 0.35 * j(3) + 0.5 * (i % 2) as f32)
                    * smooth(-14.0 * s, 10.0 * s, x).max(0.25)
                    * (0.30 + 0.70 * smooth(0.0, 0.26, q))
                    * (0.6 + 0.4 * smooth(1.0, 0.85, q));
                let q = q.min(0.985);
                add(
                    x - 12.0 * s * (q - 0.35) + 0.16 * long * j(4),
                    q,
                    q * 0.985,
                    COVERT,
                    f,
                    [h, 0.6 + 0.032 * long / s],
                    seed,
                );
            }
            x -= (0.27 * long).max(4.0);
            row += 1;
        }
    }

    /// Which way the feathers of the open wing lie.
    fn fan(&self, x: f32) -> f32 {
        let Arm { wrist, tips, .. } = *self.arm;
        1.58 - 0.06 * smooth(0.0, wrist, x) - 1.05 * smooth(0.93 * wrist, tips, x)
    }

    /// The feathers of an open wing. `few` leaves out most of the small ones,
    /// for a game.
    #[must_use]
    pub fn wing(&self, side: f32, few: bool) -> Vec<Laid> {
        let mut all = Vec::new();
        let arm = self.arm;
        let s = arm.tips / 262.0;
        let own = if side > 0.0 { 0u64 } else { 1_000_000 };
        let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
        let lone =
            |kind: u8, vane: Vane, seed: u64| plume(Vec2::ZERO, kind, vane, [0.0; 2], seed + own);
        let stiff = |long: f32, half: [f32; 2]| {
            let mut f = vane(long, half[0], 0.15);
            f.half = half;
            f.tip = 0.24;
            f.shaft = 0.7 + 0.0022 * long;
            f.slant = 1.4;
            f.down = 0.02;
            f
        };
        let hands = self.hand.len();
        for (i, &long) in self.hand.iter().enumerate() {
            let (me, t) = (i as u64, i as f32 / (hands - 1) as f32);
            let half = (22.0 - 7.0 * t) * s * 0.88;
            let x = arm.wrist - 3.0 * s + (arm.tips - arm.wrist) * 0.98 * t;
            all.push(Laid {
                feather: lone(
                    HAND_QUILL,
                    stiff(
                        long * (1.0 + 0.02 * chance(me, 1.0)),
                        [half, half * (0.70 - 0.24 * t)],
                    ),
                    300 + me,
                ),
                root: vec2(x, level(arm.front, x) + (27.0 - 14.0 * t) * s),
                quill: true,
                way: 1.46 - (1.02 + 0.12 * self.fingers) * t.powf(0.95) + 0.02 * chance(me, 2.0),
                curve: 0.05 + 0.12 * t,
                high: [-1.1 * s, (-1.1 + 3.4 * t) * s],
                tilt: 1.8 * s,
                flex: (5.0 + (10.0 + 16.0 * self.fingers) * t.powf(1.5)) * s,
                notch: 0.42 * self.fingers * smooth(0.35, 0.65, t),
            });
        }
        let (arms, [far, near]) = self.arms;
        let gap = (arm.wrist - 3.0 * s) / arms as f32;
        for i in 0..arms {
            let k = i as f32 / arms as f32;
            let x = arm.wrist - gap * (i as f32 + 0.9);
            let long = far + (near - far) * smooth(0.55, 1.0, k);
            let half = (gap * 1.55).max(14.0 * s);
            all.push(Laid {
                feather: lone(
                    ARM_QUILL,
                    stiff(
                        long * (1.0 + 0.03 * chance(40 + i, 1.0)),
                        [half, half * 0.62],
                    ),
                    400 + i,
                ),
                root: vec2(x, level(arm.front, x) + (40.0 + 8.0 * k) * s),
                quill: true,
                way: 1.48 + 0.15 * k + 0.02 * chance(40 + i, 2.0),
                curve: 0.05,
                high: [0.0, 0.0],
                tilt: 1.7 * s,
                flex: (3.0 + 3.0 * chance(40 + i, 3.0)) * s,
                notch: 0.0,
            });
        }
        let rows: [(f32, f32); 7] = [
            (74.0, 1.0),
            (52.0, 0.76),
            (41.0, 0.58),
            (33.0, 0.43),
            (27.0, 0.30),
            (22.0, 0.19),
            (18.0, 0.10),
        ];
        for face in [1.0f32, -1.0] {
            for (row, (long, to)) in rows.into_iter().enumerate() {
                let k = row as f32;
                if few && face < 0.0 && row % 2 == 1 {
                    continue;
                }
                let long = long * level(self.reach, 0.3 * arm.tips) / 100.0;
                let half = long
                    * (0.175 + 0.016 * k)
                    * (1.0 - 0.25 * self.shut.lance)
                    * if few { 1.3 } else { 1.0 };
                let gap = half * 1.02;
                for i in 0..((arm.tips + 30.0 * s) / gap) as usize {
                    let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                    let x = -30.0 * s
                        + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                    let far = smooth(0.6 * arm.tips, arm.tips, x);
                    let long = long * (1.0 - 0.28 * far) * (1.0 + 0.14 * chance(me, 2.0));
                    let end = level(self.reach, x) * to * (1.0 + 0.10 * chance(me, 7.0));
                    let mut f = vane(long, half * (1.0 - 0.2 * far), 0.4);
                    f.down = 0.06;
                    let way = self.fan(x);
                    let root = (end - long * way.sin()).max(1.8);
                    // At the front edge they lie close.
                    let near = 0.12 + 0.88 * smooth(0.0, 16.0 * s, root);
                    let high = [(0.6 + 0.48 * k) * near, 1.1 + 0.5 * k]
                        .map(|h| (h + 0.4 * near * chance(me, 3.0)) * s.sqrt());
                    all.push(Laid {
                        feather: lone(if face < 0.0 { LINING } else { UPPER_COVERT }, f, me),
                        root: vec2(x, root * face),
                        quill: false,
                        way: way + 0.12 * chance(me, 4.0),
                        curve: 0.06,
                        high,
                        tilt: 0.5 * s,
                        flex: 0.0,
                        notch: 0.0,
                    });
                }
            }
        }
        all
    }

    /// The feathered leg, from the hip to just above the hock.
    #[must_use]
    pub fn drumstick(&self, side: f32) -> Loft {
        let flip = vec3(side, 1.0, 1.0);
        let (hip, hock) = (self.legs.hip * flip, self.legs.hock * flip);
        let k = hip.distance(hock) / 68.0;
        let ball = |at: Vec3, s: f32| Slice {
            at,
            up: s,
            down: s,
            wide: s,
        };
        Loft::new(
            &[
                ball(hip, 25.0 * k),
                ball(hip.lerp(hock, 0.35), 17.0 * k),
                ball(hip.lerp(hock, 0.62), 10.0 * k),
                ball(hip.lerp(hock, 0.84), self.legs.thick * 1.45),
                ball(hock, self.legs.thick * 1.05),
            ],
            Vec3::Z,
        )
    }

    #[must_use]
    pub fn stocking(&self, l: &Loft, seed: u64) -> Vec<Feather3> {
        let long = level(self.plumes, 1.8) * 0.75;
        coat(l, seed, [2.0, 0.68 * l.long()], |a, r, _| {
            let low = smooth(0.45, 0.95, a / l.long());
            let long = long * (1.0 - 0.55 * low);
            let mut one = plume(
                vec2(a, r),
                THIGH,
                vane(long, long * 0.26, 0.95),
                [0.2, 1.6 - 1.3 * low],
                1,
            );
            one.sunk = true;
            Some(one)
        })
    }

    /// Its toes on flat ground, seen from the sole: which way each runs in the
    /// plane and how long it is. The first is the one inside.
    #[must_use]
    pub fn toes(&self, side: f32) -> Vec<(f32, f32)> {
        let t = self.legs.toe;
        let mut all = vec![(-0.50 * side, 0.80 * t), (0.0, t), (0.47 * side, 0.95 * t)];
        if self.legs.four {
            all.insert(0, (-1.55 * side, 0.55 * t));
        }
        all
    }
}

fn only(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The root of the neck, a bone of one that stands.
const NAPE: u8 = 3;
/// Drumstick, shank and toes of its left leg; those of its right come after.
const LEGS: u8 = 4;

fn thinned(all: Vec<Feather3>) -> Vec<Feather3> {
    all.into_iter()
        .filter_map(|mut f| {
            let small = matches!(f.kind, DOWNY | MANTLE | THIGH);
            let (keep, grow) = if small { (0.5, 1.35) } else { (1.0, 1.0) };
            f.vane.half = f.vane.half.map(|h| h * grow);
            f.vane.long *= 0.5 + 0.5 * grow;
            (own(f.seed ^ 0x55) < keep).then_some(f)
        })
        .collect()
}

pub(crate) fn mid(body: &Loft, a: f32) -> Vec3 {
    (body.at(a, 0.0) + body.at(a, PI)) * 0.5
}

/// Triangles between two toes.
fn web(c: &mut Clay, sole: Vec3, a: Vec3, b: Vec3, colour: Vec3) {
    let at = |k: usize| {
        let (u, v) = ((k % 5) as f32 / 4.0, (k / 5) as f32 / 4.0);
        // Its edge hangs back between the nails.
        let v = v * (1.0 - 0.18 * (u * PI).sin());
        (sole + (a.lerp(b, u) - sole) * v * 0.96, colour)
    };
    let grid: Vec<_> = (0..25).map(at).collect();
    c.sheet(4, 4, &grid, |_| Vec3::Y, [0.45, 0.0], |_| only(TRUNK));
}

impl Kind {
    /// What carries the coat so far from the bill: one that flies has no nape.
    fn held(&self, flying: bool) -> impl Fn(bool, f32) -> Held + use<> {
        let neck = self.shape(flying).marks[0];
        move |tail, a| {
            if tail {
                only(RUDDER)
            } else if flying {
                let head = smooth(0.95 * neck, 0.30 * neck, a);
                ([SKULL, TRUNK, 0, 0], [head, 1.0 - head, 0.0, 0.0])
            } else {
                let (head, chest) = (
                    smooth(0.52 * neck, 0.26 * neck, a),
                    smooth(0.66 * neck, 1.15 * neck, a),
                );
                (
                    [SKULL, TRUNK, NAPE, 0],
                    [head, chest, 1.0 - head - chest, 0.0],
                )
            }
        }
    }

    /// Bill and eyes.
    fn face(&self, c: &mut Clay, body: &Loft, flying: bool, few: bool) {
        let (nu, nv) = if few { (8, 8) } else { (16, 22) };
        for upper in [true, false] {
            let at = |k: usize| {
                let (u, v) = (k % (nu + 1), k / (nu + 1));
                self.beak(flying, upper, u as f32 / nu as f32, v as f32 / nv as f32)
            };
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1)).map(at).collect();
            let turn = Quat::from_rotation_x(self.shape(flying).bow);
            let out = |k: usize| {
                let v = (k / (nu + 1)) as f32 / nv as f32;
                let (m, e) = (
                    trail(self.bill.mouth, v),
                    trail(
                        if upper {
                            self.bill.ridge
                        } else {
                            self.bill.under
                        },
                        v,
                    ),
                );
                // From a line inside of it.
                let q = m.lerp(e, 0.3);
                (grid[k].0 - turn * vec3(0.0, q.y, q.x)).normalize_or(Vec3::Y)
            };
            c.sheet(nu, nv, &grid, out, [0.34, 0.0], |_| only(SKULL));
        }
        let (at, n) = self.eye(body, flying);
        let ball = self.ball;
        let recipe = self.sight(7);
        let sight = recipe.anatomy;
        let iris = IrisMaps::grow(&recipe.iris, 256, 48);
        let dye = self.dye(&iris);
        for side in [1.0f32, -1.0] {
            let flip = vec3(side, 1.0, 1.0);
            let (at, n) = (at * flip, n * flip);
            let x = Vec3::Y.cross(n).normalize();
            let y = n.cross(x);
            let (nu, nv) = if few { (8, 4) } else { (20, 12) };
            let k_ = ball / sight.globe_radius;
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (sin, cos) = ((k / (nu + 1)) as f32 / nv as f32 * 1.25).sin_cos();
                    let a = (k % (nu + 1)) as f32 / nu as f32 * TAU;
                    let (p, _) = sight.outer_point(vec3(a.cos() * sin, a.sin() * sin, cos));
                    let r = p.truncate().length();
                    let rho = r / sight.iris_radius();
                    let grown = iris.sample(sight.iris_rho(r, a).clamp(0.0, 1.0), a);
                    let colour = Vec3::splat(0.002)
                        .lerp(
                            grown.albedo * dye * grown.cavity,
                            smooth(self.pupil - 0.03, self.pupil + 0.04, rho),
                        )
                        .lerp(self.ring, smooth(0.96, 1.04, rho));
                    (at + (x * p.x + y * p.y + n * p.z) * k_, colour)
                })
                .collect();
            let out = |k: usize| (grid[k].0 - at) / ball;
            c.sheet(nu, nv, &grid, out, [0.05, 0.0], |_| only(SKULL));
        }
    }

    /// Colour of its naked skin, where it is naked.
    #[must_use]
    pub fn skin(&self, flying: bool, p: Vec3, a: f32, r: f32) -> Option<Vec3> {
        let shape = self.shape(flying);
        let spot = Spot {
            kind: DOWNY,
            q: shape.part(a),
            r: r.abs(),
            u: 0.0,
            v: 0.0,
            below: false,
            count: 0,
            own: 0.0,
        };
        let from = vec3(p.x.abs(), p.y - shape.eye.x, p.z - shape.eye.y) / self.open;
        ((self.bare)(spot, from) > 0.0).then(|| (self.naked)(from))
    }

    /// The skin between the feathers, or all there is of the coat from afar.
    fn hide(&self, flying: bool) -> impl Fn(Vec3, f32, f32) -> Option<Vec3> + '_ {
        let shape = self.shape(flying);
        move |p, a, r| {
            if let Some(skin) = self.skin(flying, p, a, r) {
                return Some(skin);
            }
            let x = a - self.shut.bend;
            let wing = !flying && x > 0.0 && {
                let [top, low] = self.edges(x);
                r.abs() > top && r.abs() < low
            };
            let q = shape.part(a);
            let back = r.abs() < 1.3 && q > 1.0 && q < 2.75;
            let kind = match (wing, back) {
                (true, _) if x > 0.78 * self.shut.long => TERTIAL,
                (true, _) => COVERT,
                (_, true) => MANTLE,
                _ if q > 3.0 => TAIL,
                _ => DOWNY,
            };
            let spot = Spot {
                kind,
                q,
                r: r.abs(),
                u: 0.6,
                v: 0.4,
                below: false,
                count: 0,
                own: 0.5,
            };
            Some((self.paint)(spot))
        }
    }

    fn cover(&self, c: &mut Clay, body: &Loft, flying: bool, few: bool) {
        let coat = if few {
            let all = self.dress(body, flying);
            all.into_iter()
                .filter(|f| matches!(f.kind, TAIL | QUILL))
                .collect()
        } else {
            thinned(self.dress(body, flying))
        };
        let size = if few { [16, 26] } else { [40, 72] };
        // Its place in the bird decides about the paint, not the skin below.
        let dye = |f: &Feather3, v: f32, _: Vec3, _: f32| self.tint(f, flying, v, 0.45, false);
        let end = self.shape(flying).marks[2] + 12.0;
        coated(
            c,
            body,
            &coat,
            [0.0, end],
            size,
            self.hide(flying),
            dye,
            self.held(flying),
        );
    }

    /// The body of one that flies, in metres. Draw both sides.
    #[must_use]
    pub fn grow(&self) -> Body {
        self.airborne(false)
    }

    /// The same for one far away, some six thousand triangles.
    #[must_use]
    pub fn grow_far(&self) -> Body {
        self.airborne(true)
    }

    fn airborne(&self, few: bool) -> Body {
        let mut c = Clay::default();
        let body = self.trunk(true);
        self.face(&mut c, &body, true, few);
        self.cover(&mut c, &body, true, few);
        let legs = &self.legs;
        for side in [1.0f32, -1.0] {
            self.spread(&mut c, side, few);
            // Feet drawn up under the tail.
            let hock = body.at(legs.tucked, side * 2.75);
            let sole = hock + vec3(0.0, -2.0, -legs.foot.distance(legs.hock) * 0.75);
            c.tube(&[hock, sole], |_| legs.thick, legs.colour);
            let ends = self.toes(side);
            let ends: Vec<Vec3> = ends[ends.len() - 3..]
                .iter()
                .map(|(turn, long)| {
                    sole + vec3((turn * 0.45).sin(), -0.10, -(turn * 0.45).cos()) * *long
                })
                .collect();
            for end in &ends {
                c.tube(
                    &[sole, *end],
                    |t| legs.thick * (0.8 - 0.55 * t),
                    legs.colour,
                );
            }
            for pair in ends.windows(2) {
                web(&mut c, sole, pair[0], pair[1], legs.web);
            }
        }
        c.done(&self.bones())
    }

    fn spread(&self, c: &mut Clay, side: f32, few: bool) {
        let w = Wing {
            arm: self.arm,
            side,
        };
        let s = self.arm.tips / 262.0;
        let (nu, nv) = if few { (8, 14) } else { (16, 28) };
        let spot = |k: usize| {
            let v = (k / (nu + 1)) as f32 / nv as f32;
            let u = (k % (nu + 1)) as f32 / nu as f32 * 2.0 - 1.0;
            let x = -30.0 * s + (self.arm.tips + 26.0 * s) * v;
            // From afar the skin stands for the coverts too.
            let far = if few {
                level(self.reach, x)
            } else {
                self.arm.chord * 0.95 * (1.0 - 0.4 * v)
            };
            (x, u * far)
        };
        let skin = |x: f32, y: f32| {
            let below = y < 0.0;
            (self.paint)(Spot {
                kind: if below { LINING } else { UPPER_COVERT },
                q: x / self.arm.tips,
                r: y.abs() / level(self.reach, x),
                u: 0.6,
                v: 0.4,
                below,
                count: 0,
                own: 0.5,
            })
        };
        let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
            .map(|k| {
                let (x, y) = spot(k);
                (w.skin(x, y), skin(x, y))
            })
            .collect();
        let out = |k: usize| {
            let (x, y) = spot(k);
            w.out(x, y)
        };
        c.sheet(nu, nv, &grid, out, [0.7, 0.0], |k| w.held(spot(k).0));
        for laid in self.wing(side, true) {
            let x = laid.root.x;
            let f = &laid.feather;
            let long = f.vane.long;
            if few && !laid.quill {
                continue;
            }
            let paint = |v: f32, below: bool| {
                // The feather keeps its place on the wing for the paint.
                let mut f = f.clone();
                f.root = laid.root;
                self.tint(&f, true, v, 0.45, below)
            };
            if laid.quill {
                let rows = if few { 4 } else { (long / 9.0) as usize };
                let grid = laid.grid(&w, 2, rows);
                let on = |v: f32| {
                    if f.kind == HAND_QUILL {
                        w.quill(x, v)
                    } else {
                        w.held(x)
                    }
                };
                c.feather(f, [0.45, 0.5], |v| paint(v, false), &grid, Vec3::Y, on);
                c.feather(f, [0.45, 0.5], |v| paint(v, true), &grid, Vec3::NEG_Y, on);
            } else {
                let rows = (long / (8.0 * s)).clamp(2.0, 8.0) as usize;
                let grid = laid.grid(&w, 2, rows);
                let below = laid.root.y < 0.0;
                let out = w.out(x, laid.root.y);
                c.feather(
                    f,
                    [0.55, 0.0],
                    |v| paint(v, below),
                    &grid,
                    out,
                    |_| w.held(x),
                );
            }
        }
    }

    /// Where the bones of one that flies turn.
    #[must_use]
    pub fn bones(&self) -> Vec<Vec3> {
        let body = self.trunk(true);
        let [neck, rump, tail] = self.fly.marks;
        let trunk = neck + 0.25 * (rump - neck);
        hinges(
            self.arm,
            [
                mid(&body, trunk),
                mid(&body, 0.62 * neck),
                mid(&body, tail - 0.06 * body.long()),
            ],
        )
    }

    #[must_use]
    pub fn flight(&self, at: Vec3, yaw: f32, time: f32) -> Flight {
        Flight::new(self.manner, &self.bones(), at, yaw, time)
    }

    /// Rest places of the ten bones of one that stands.
    #[must_use]
    pub fn joints(&self) -> [Vec3; 10] {
        let body = self.trunk(false);
        let Legs {
            hip, hock, foot, ..
        } = self.legs;
        let sole = foot + Vec3::Y * self.thin();
        let flip = |p: Vec3| p * vec3(-1.0, 1.0, 1.0);
        let [neck, _, tail] = self.stand.marks;
        [
            hip.with_x(0.0),
            mid(&body, 0.36 * neck),
            mid(&body, tail),
            mid(&body, 0.92 * neck),
            hip,
            hock,
            sole,
            flip(hip),
            flip(hock),
            flip(sole),
        ]
    }

    /// How high its soles are over the ground.
    fn thin(&self) -> f32 {
        self.legs.thick * 0.9
    }

    /// The body of one that stands, walks and floats, in metres. Draw both
    /// sides.
    #[must_use]
    pub fn standing(&self) -> Body {
        self.ashore(false)
    }

    /// The same for one far away.
    #[must_use]
    pub fn standing_far(&self) -> Body {
        self.ashore(true)
    }

    fn ashore(&self, few: bool) -> Body {
        let mut c = Clay::default();
        let body = self.trunk(false);
        self.face(&mut c, &body, false, few);
        self.cover(&mut c, &body, false, few);
        let joints = self.joints();
        let legs = &self.legs;
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let first = LEGS + 3 * i as u8;
            let [_, hock, sole] = [0, 1, 2].map(|k| joints[usize::from(first) + k]);
            let l = self.drumstick(side);
            let hairs = if few {
                Vec::new()
            } else {
                thinned(self.stocking(&l, 60 + i as u64))
            };
            let under = |_: Vec3, _: f32, _: f32| {
                let f = plume(
                    vec2(self.stand.marks[1], 2.6),
                    THIGH,
                    vane(1.0, 1.0, 0.0),
                    [0.0; 2],
                    1,
                );
                Some(self.tint(&f, false, 0.6, 0.4, false))
            };
            coated(
                &mut c,
                &l,
                &hairs,
                [0.0, l.long()],
                [12, 10],
                under,
                |_, v, _, _| under(Vec3::ZERO, v, 0.0).unwrap_or_default(),
                |_, _| only(first),
            );
            let start = c.count();
            c.tube(
                &[
                    hock + (hock - sole) * 0.12,
                    hock,
                    hock.lerp(sole, 0.5),
                    sole,
                ],
                |t| legs.thick * (0.95 + 0.25 * smooth(0.4, 0.2, t)),
                legs.colour,
            );
            c.hold(start, |_| only(first + 1));
            let start = c.count();
            let ends: Vec<Vec3> = self
                .toes(side)
                .into_iter()
                .map(|(turn, long)| sole + vec3(turn.sin(), -0.015, turn.cos()) * long)
                .collect();
            for end in &ends {
                let knuckle = sole.lerp(*end, 0.5) + Vec3::Y * legs.thick * 0.35;
                c.tube(
                    &[sole, knuckle, *end],
                    |t| legs.thick * (0.92 - 0.45 * t),
                    legs.colour,
                );
                let way = (*end - sole).normalize_or(Vec3::Z) * legs.thick;
                c.tube(
                    &[
                        *end,
                        *end + way * 1.4,
                        *end + way * 2.5 - Vec3::Y * legs.thick * 0.5,
                    ],
                    |t| legs.thick * (0.5 * (1.0 - t) + 0.04),
                    Vec3::splat(0.012),
                );
            }
            for pair in ends.windows(2) {
                web(&mut c, sole, pair[0], pair[1], legs.web);
            }
            c.hold(start, |_| only(first + 2));
        }
        c.done(&joints)
    }
}
