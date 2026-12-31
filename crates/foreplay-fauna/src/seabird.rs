//! What the birds of the sea share. A [`Kind`] is one of them on paper, in
//! millimetres: its outline standing and flying, bill, wings, tail, legs and
//! colours, each measured. From it grow the portrait, the body that stands,
//! walks and floats, the one that flies, and a plain one for far away.
//!
//! A bird looks along +z, its left is +x, and the middle is the root of its
//! bill.

use crate::Body;
use crate::beak::seam;
pub use crate::beak::{Bill, Lid};
use crate::coat::smooth;
use crate::fowl::Fowl;
use crate::lids::Eyeball;
use crate::fowl::BRISTLE;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT, coated, feathered};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat, coat_by};
use crate::shape::{luck, spots};
use crate::toucan::trail;
use crate::webfoot::{FLAT, Fine, Foot, Hold, NONE, Part, Piece, Shape as FootShape, Skin};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{
    AnimalEye, EyeAnatomy, EyeRecipe, IrisMaps, IrisRecipe, Pigment, ScleraRecipe,
};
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
    /// How far the bill points down.
    pub bow: f32,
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
    /// Their size against those of a gull as large.
    pub small: f32,
    /// How long and loose the inner quills of the arm hang over the tail, 0..1.
    pub droop: f32,
}

#[derive(Debug)]
pub struct Tail {
    /// Feathers on either side, their length in the middle and outside.
    pub pairs: u64,
    pub long: [f32; 2],
    pub half: f32,
    /// How far they fan out in the air.
    pub fan: f32,
    /// And when it sits.
    pub rest: f32,
}

#[derive(Debug)]
pub struct Legs {
    pub hip: Vec3,
    pub hock: Vec3,
    pub foot: Vec3,
    /// Half the thickness of the shank, and the longest toe.
    pub thick: f32,
    pub toe: f32,
    /// Its skin, its toes and the web between them.
    pub make: &'static Foot,
    /// How far back the feet lie in the air.
    pub tucked: f32,
    /// Feathered down to the toes.
    pub boots: f32,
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
    /// Its eye among those of `foreplay_eyes`, for a picture that draws them.
    pub who: AnimalEye,
    pub stand: Shape,
    pub fly: Shape,
    pub bill: Bill,
    /// Radius of the ball and of what is seen of it.
    pub ball: f32,
    pub open: f32,
    pub iris: Vec3,
    /// How much of that the pupil takes in daylight, 0..1.
    pub pupil: f32,
    /// Flecks of another colour in it, and how many, 0..1.
    pub fleck: (Vec3, f32),
    /// The rim round it.
    pub lid: Lid,
    /// Lengths of the small feathers, by the same numbers as [`Spot::q`].
    pub plumes: Line,
    /// Their width, as a share of their length.
    pub slim: f32,
    /// More naked skin than that of the face: bare where more than 0, by its
    /// spot and its place in the bill's frame.
    pub bare: fn(Spot, Vec3) -> f32,
    /// How far the brow stands out over the eye; 1 for a mild look.
    pub brow: f32,
    /// How far its throat is filled up between chin and breast, 0..1.
    pub throat: f32,
    /// How far the small feathers of head and neck lie apart as lances, 0..1.
    pub sleek: f32,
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
    /// The make of its face.
    pub face: Face,
    /// A paddle in place of the wing, for one that flies under water only.
    pub flipper: Option<&'static Flipper>,
    /// Comb, hackles, sickles and spurs of a fowl.
    pub fowl: Option<&'static Fowl>,
}

/// The wing of a penguin: bones pressed flat in one stiff blade, with small
/// feathers like scales all over it.
#[derive(Debug)]
pub struct Flipper {
    /// Where it leaves the body: along it, and round it.
    pub root: Vec2,
    /// Down along it: how far it is ahead of its axis there and behind, and
    /// half its thickness.
    pub line: &'static [[f32; 4]],
    /// How far back it hangs, in radians.
    pub lean: f32,
    /// Where its wrist and its outer joint are along it.
    pub joints: [f32; 2],
    /// Length of its feathers.
    pub plume: f32,
}

/// A hair or bristle of a face, for one place of it.
#[derive(Clone, Copy, Debug)]
pub struct Hair {
    /// How many grow in a square millimetre.
    pub many: f32,
    pub long: f32,
    /// Which way it lies, ahead and up, and how far it stands off the skin,
    /// 0 flat to 1 upright.
    pub way: Vec2,
    pub stand: f32,
    pub colour: Vec3,
}

/// What makes the face of one kind its own, beyond bill, eye and lids.
#[derive(Debug)]
pub struct Face {
    /// How deep the middle of the ball lies under the skin, of its radius.
    pub deep: f32,
    /// The ridge of feathers over the eye, front to back, from the middle of
    /// the eye: ahead, up, out of the skin, and its half height and depth.
    pub shelf: &'static [[f32; 5]],
    /// How far the feathers of the neck are lances that lie apart, 0..1.
    pub hackle: f32,
    /// How far the feathers behind a naked head rise round it, 0..1.
    pub ruff: f32,
    /// How far those of a crest stand up, as a share of their length.
    pub crown: f32,
    /// How they shine, 0..1.
    pub sheen: f32,
    /// Hollows and bulges of the head from the middle of the eye: ahead, up,
    /// how far out and how wide.
    pub mould: &'static [[f32; 4]],
    /// Hairs by their place in the bill's frame.
    pub hair: Option<fn(Vec3) -> Hair>,
    /// Where one looks right through the bill, more than 0.
    pub through: fn(Vec3) -> f32,
    /// Naked flaps, long odd feathers and shine in colours of a bird that is
    /// no [`Fowl`](crate::fowl::Fowl), as that has them.
    pub flaps: &'static [crate::fowl::Flap],
    pub train: &'static [crate::fowl::Fan],
    pub film: Option<fn(Spot) -> Vec2>,
    /// The make of the feathers there, along the body and round it, where they
    /// lie closed and each shows, instead of open barbs like down.
    pub closed: Option<fn(f32, f32) -> Option<crate::fowl::Cut>>,
}

impl Face {
    pub const PLAIN: Self = Self {
        deep: 0.64,
        shelf: &[],
        hackle: 0.0,
        ruff: 0.0,
        crown: 0.0,
        sheen: 0.0,
        mould: &[],
        hair: None,
        through: |_| -1.0,
        flaps: &[],
        train: &[],
        film: None,
        closed: None,
    };
}

/// Ahead and up on an eye that looks along `n`.
#[must_use]
pub fn gazing(n: Vec3) -> [Vec3; 2] {
    let x = (Vec3::Z - n * n.z).normalize_or(Vec3::Z);
    let y = x.cross(n) * n.x.signum() * -1.0;
    [x, if y.y < 0.0 { -y } else { y }]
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
        point: 0.0,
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

impl Flipper {
    #[must_use]
    pub fn long(&self) -> f32 {
        self.line[self.line.len() - 1][0]
    }

    /// Its front and rear edge and half its thickness at `s` along it.
    fn at(&self, s: f32) -> [f32; 3] {
        let i = self.line.partition_point(|l| l[0] < s).clamp(1, self.line.len() - 1);
        let (a, b) = (self.line[i - 1], self.line[i]);
        let t = ((s - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
        [1, 2, 3].map(|k| a[k] + (b[k] - a[k]) * t)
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
        // The skin of the head wraps the root of the bill.
        let bill = &self.bill;
        let turn = Quat::from_rotation_x(shape.bow);
        let (lead, back) = (bill.lead(), bill.ridge[0][0]);
        // Where the neck bends right behind the bill, slices lie close.
        let n = if self.flipper.is_some() {
            ((lead - back) / 7.0).round().max(2.0)
        } else {
            2.0
        };
        let mut line: Vec<[f32; 5]> = (0..=n as usize)
            .map(|i| {
                let z = lead + (back - lead) * i as f32 / n;
                let y = Bill::height(bill.mouth, z);
                let p = turn * vec3(0.0, y, z);
                [
                    p.y,
                    p.z,
                    Bill::height(bill.ridge, z) - y,
                    (y - Bill::height(bill.under, z)).min(bill.jaw),
                    level(bill.wide, z),
                ]
            })
            .collect();
        line.extend_from_slice(shape.line);
        let mut l = lofted(&line).unfolded();
        let root = turn * vec3(0.0, Bill::height(bill.mouth, 3.0), 3.0);
        l.start = (0..(2.0 * lead - back) as usize)
            .map(|i| i as f32)
            .min_by(|a, b| {
                let far = |a: f32| l.slice(a).at.distance(root);
                far(*a).total_cmp(&far(*b))
            })
            .unwrap_or(0.0);
        // A brow over either eye.
        let eye = self.sees(flying);
        for side in [1.0f32, -1.0] {
            let wide = l.slice(0.35 * shape.marks[0]).wide * 0.8;
            l.swell.push((
                vec3(
                    side * wide,
                    eye.x + 1.35 * self.open,
                    eye.y + 0.3 * self.open,
                ),
                vec3(side * 0.42, 0.05, 0.08) * self.open * self.brow,
                1.15 * self.open,
            ));
            for &[ahead, up, out, wide] in self.face.mould {
                let at = eye + vec2(up, ahead);
                // On the skin there, or it would push on nothing.
                let near = (0..90)
                    .flat_map(|i| (0..40).map(move |j| (i, j)))
                    .map(|(i, j)| l.at(i as f32, 0.25 + 0.065 * j as f32))
                    .min_by(|p, q| {
                        let far = |p: &Vec3| vec2(p.y - at.x, p.z - at.y).length_squared();
                        far(p).total_cmp(&far(q))
                    })
                    .unwrap_or(Vec3::ZERO);
                l.swell
                    .push((near * vec3(side, 1.0, 1.0), Vec3::X * side * out, wide));
            }
        }
        if self.throat > 0.0 {
            let chin = turn * vec3(0.0, Bill::height(bill.under, 4.0), 4.0);
            // To where the breast stands out most, seen from there.
            let steep = |p: Vec3| (p.z - chin.z) / (chin.y - p.y).max(1.0);
            let breast = (0..60)
                .map(|i| l.at(shape.marks[0] * (0.5 + 0.02 * i as f32), PI))
                .max_by(|p, q| steep(*p).total_cmp(&steep(*q)));
            l.throat = breast.map(|breast| (chin, breast, self.throat));
        }
        l
    }

    /// How large its wing is against a crow's.
    fn size(&self) -> f32 {
        self.shut.long / 304.0
    }

    /// Height of the eye on the body, and how far ahead it is.
    #[must_use]
    pub fn sees(&self, flying: bool) -> Vec2 {
        let eye = self.bill.eye;
        let p = Quat::from_rotation_x(self.shape(flying).bow) * vec3(0.0, eye.x, eye.y);
        vec2(p.y, p.z)
    }

    /// A place of the body in the bill's own frame.
    #[must_use]
    pub fn unbowed(&self, flying: bool, p: Vec3) -> Vec3 {
        Quat::from_rotation_x(-self.shape(flying).bow) * p
    }

    /// A place of the bill on the bird and in its own frame, and how far it is
    /// from the mouth, 0..1: `v` from root to tip, `u` from the mouth on its
    /// left over its edge to the mouth on its right.
    #[must_use]
    pub fn beak(&self, flying: bool, upper: bool, u: f32, v: f32) -> (Vec3, Vec3, f32) {
        let (p, h) = self.bill.sheath(upper, u, v);
        (Quat::from_rotation_x(self.shape(flying).bow) * p, p, h)
    }

    /// The tip of its bill.
    #[must_use]
    pub fn tip(&self, flying: bool) -> Vec3 {
        self.beak(flying, true, 0.5, 1.0).0
    }

    /// Where on the left of the head that height and that place ahead are.
    fn beside(&self, body: &Loft, flying: bool, want: Vec2) -> Vec2 {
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
        spot
    }

    /// The ridges over its eyes, left and right, if it has any.
    #[must_use]
    pub fn shelves(&self, body: &Loft, flying: bool) -> Vec<Loft> {
        if self.face.shelf.is_empty() {
            return Vec::new();
        }
        let turn = Quat::from_rotation_x(self.shape(flying).bow);
        let eye = self.bill.eye;
        let line: Vec<Slice> = self
            .face
            .shelf
            .iter()
            .map(|&[ahead, up, out, high, deep]| {
                let p = turn * vec3(0.0, eye.x + up, eye.y + ahead);
                let q = self.beside(body, flying, vec2(p.y, p.z));
                Slice {
                    at: body.at(q.x, q.y) + body.out(q.x, q.y) * out,
                    up: high,
                    down: 0.55 * high,
                    wide: deep,
                }
            })
            .collect();
        [1.0f32, -1.0]
            .into_iter()
            .map(|side| {
                let line: Vec<Slice> = line
                    .iter()
                    .map(|s| Slice {
                        at: s.at * vec3(side, 1.0, 1.0),
                        ..*s
                    })
                    .collect();
                let run = (line[0].at - line[1].at).normalize();
                Loft::new(&line, (Vec3::Y - run * run.y).normalize())
            })
            .collect()
    }

    /// The small feathers of one of those ridges.
    #[must_use]
    pub fn browed(&self, shelf: &Loft, seed: u64) -> Vec<Feather3> {
        let long = shelf.long();
        coat_by(shelf, seed, [0.2, long - 1.0], 0.35, |a, r, k| {
            // What lies in the head grows nothing.
            let long = (7.5 + 3.5 * own(k)).min(1.25 * (long - a) + 3.0);
            let mut f = vane(long, 0.13 * long, 0.5);
            f.point = 0.8;
            f.tip = 1.0;
            let mut one = plume(vec2(a, r), DOWNY, f, [0.15, 0.5], 1);
            one.sunk = true;
            Some(one)
        })
    }

    /// The hairs of its face: each a line of four places, half its width at
    /// the root, and its colour.
    #[must_use]
    pub fn hairs(&self, body: &Loft, flying: bool) -> Vec<([Vec3; 4], f32, Vec3)> {
        let Some(hair) = self.face.hair else {
            return Vec::new();
        };
        let shape = self.shape(flying);
        let bow = Quat::from_rotation_x(shape.bow);
        let eye = self.eye(body, flying);
        let mut all = Vec::new();
        let mut seed = 0u64;
        let mut next = || {
            seed += 1;
            own(seed.wrapping_mul(0x5851_F42D_4C95_7F2D))
        };
        let (from, to) = (-body.start, 0.75 * shape.marks[0]);
        let step = 1.0;
        let mut a = from;
        while a < to {
            let mut r = -PI;
            while r < PI {
                let run = body.stretch(a, r);
                let turn = (step / run.y).min(0.2);
                let p = body.at(a, r);
                let here = hair(self.unbowed(flying, p));
                let many = here.many * step * run.x * turn * run.y;
                let many = many as usize + usize::from(next() < many.fract());
                for _ in 0..many {
                    let q = vec2(a + step * next(), r + turn * next());
                    let (root, _) = self.hide_at(body, flying, q.x, q.y);
                    if Self::off(eye, root).length() < 1.12 * self.open {
                        continue;
                    }
                    let n = body.out(q.x, q.y);
                    let one = hair(self.unbowed(flying, root));
                    let long = one.long * (0.55 + 0.9 * next());
                    let bend = Vec2::from_angle(1.1 * (next() - 0.5)).rotate(one.way);
                    let way = bow * vec3(0.0, bend.y, bend.x);
                    let way = (way - n * way.dot(n)).normalize_or(Vec3::NEG_Z);
                    let stand = (one.stand * (0.6 + 0.8 * next())).clamp(0.02, 1.0);
                    let line = [0.0f32, 1.0, 2.0, 3.0].map(|k| {
                        let t = k / 3.0;
                        // It rises first and then lies over.
                        let up = stand * (t - 0.35 * t * t);
                        root + (way * t * (1.0 - 0.5 * stand) + n * up) * long
                    });
                    all.push((line, 0.030 + 0.012 * next(), one.colour * (0.7 + 0.6 * next())));
                }
                r += turn;
            }
            a += step;
        }
        all
    }

    /// Middle of its left ball, by the skin there, and where it looks.
    #[must_use]
    pub fn eye(&self, body: &Loft, flying: bool) -> (Vec3, Vec3) {
        let spot = self.beside(body, flying, self.sees(flying));
        // Square to the skin all round it, so that the lids lie in it.
        let mid = body.at(spot.x, spot.y);
        let e = 1.3 * self.open;
        let turn = e / body.slice(spot.x).up.max(e);
        let ahead = body.at(spot.x - e, spot.y) - body.at(spot.x + e, spot.y);
        let up = body.at(spot.x, spot.y - turn) - body.at(spot.x, spot.y + turn);
        let mut n = up.cross(ahead).normalize();
        if n.dot(body.out(spot.x, spot.y)) < 0.0 {
            n = -n;
        }
        (mid - n * (self.ball * self.face.deep), n)
    }

    /// How far a place is from the middle of the eye on its side, as the lids
    /// lie: ahead and up.
    #[must_use]
    pub fn off(eye: (Vec3, Vec3), p: Vec3) -> Vec2 {
        let [x, y] = gazing(eye.1);
        let d = vec3(-p.x.abs(), p.y, p.z) - eye.0;
        vec2(d.dot(x), d.dot(y))
    }

    /// How far feathers at a place have to stand up to lie over the ball: round
    /// an almond they cover all of it but the opening.
    fn over_ball(&self, eye: (Vec3, Vec3), p: Vec3, out: Vec3) -> f32 {
        if self.lid.almond[1] >= 1.0 {
            return 0.0;
        }
        let flip = vec3(-p.x.signum(), 1.0, 1.0);
        let (d, out) = (p * flip - eye.0, out * flip);
        let (along, ball) = (d.dot(out), 1.03 * self.ball);
        let left = ball * ball - (d.length_squared() - along * along);
        if left > 0.0 { (left.sqrt() - along).max(0.0) } else { 0.0 }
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
            arcus: 0.0,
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
            tint: self.lid.ring * 0.25,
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
        let (q, r) = if let Some(blade) = self.flipper {
            if wing {
                (f.root.x / blade.long(), -f.root.y.sin())
            } else {
                // What is seen of one is its end.
                let on = (0.55 + 0.35 * u) * f.vane.long;
                let a = f.root.x + on;
                // A border runs through its barbs, not from one to the next.
                let shape = self.shape(flying);
                let near = |l: &&[f32; 5]| (l[0] + a).abs();
                let wide = shape
                    .line
                    .iter()
                    .min_by(|a, b| near(a).total_cmp(&near(b)))
                    .map_or(1.0, |l| l[4]);
                let across = v * f.vane.half[0] / wide * f.root.y.signum();
                (shape.part(a), (f.root.y + across).abs())
            }
        } else if wing {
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
        if self.flipper.is_some() {
            return false;
        }
        let x = a - self.shut.bend;
        let [top, low] = self.edges(x);
        let t = x / self.shut.long;
        t > 0.07 && t < 0.72 && r.abs() > top + 0.30 && r.abs() < low - 0.22
    }

    /// How the feathers there are made, where that is not as everywhere.
    fn make(&self, q: f32, r: f32) -> Option<crate::fowl::Cut> {
        self.fowl.map(|fowl| fowl.cut).or(self.face.closed).and_then(|cut| cut(q, r))
    }

    /// The coat of head, trunk and tail, with the wings shut or without them.
    #[must_use]
    pub fn dress(&self, body: &Loft, flying: bool) -> Vec<Feather3> {
        self.clad(body, flying, [flying; 2])
    }

    /// The same, but `off` tells which wing is off its flank, the left and the right.
    /// Its right flank is where `r` is more than nothing.
    fn clad(&self, body: &Loft, flying: bool, off: [bool; 2]) -> Vec<Feather3> {
        let shape = self.shape(flying);
        let (s, open) = (self.size(), self.open);
        let [neck, _, tail] = shape.marks;
        let eye = self.eye(body, flying);
        let rim = 1.0 + if self.lid.almond[1] < 1.0 { 1.05 } else { 0.72 } * self.lid.fat;
        let grown = |a, r, seed| {
                let p = body.at(a, r);
                let from = if a < neck {
                    let d = Self::off(eye, p);
                    // Round the points of the opening too.
                    d.length() - open * (rim * self.lid.rim(d.y.atan2(d.x)) - 1.0)
                } else {
                    99.0
                };
                let fowl_down = self.fowl.is_some_and(|f| f.train.is_empty());
                if fowl_down && from < open + 0.4 {
                    // A bare ring round the eye, or the down hangs into it.
                    return None;
                }
                let own_ = self.unbowed(flying, p);
                let edge = if a < neck {
                    -self.bill.naked(own_)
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
                if from < open
                    || edge < 0.0
                    || (!off[usize::from(r > 0.0)] && self.covered(a, r))
                    || (self.bare)(spot, own_) > 0.0
                {
                    return None;
                }
                let back = smooth(1.45, 1.15, r.abs());
                let stiff = back * smooth(0.92, 1.12, q) * smooth(2.9, 2.6, q);
                // All the feathers of a penguin are short, stiff and alike.
                let scaly = self.flipper.is_some();
                let stiff = if scaly {
                    // On head, neck and breast they are as fine as fur.
                    smooth(1.55, 1.25, r.abs()) * smooth(0.80, 1.10, q)
                } else {
                    stiff
                };
                let kind = if stiff > 0.5 { MANTLE } else { DOWNY };
                let [at, wide, more] = self.crest;
                let crest = smooth(wide, 0.3 * wide, (q - at).abs()) * smooth(1.0, 0.5, r.abs());
                // They are short and fine where they meet bill and eye.
                let near = (0.34 + 0.66 * smooth(0.0, 1.7 * open, edge))
                    * (0.42 + 0.58 * smooth(open, 2.2 * open, from));
                // And short in the crook of the throat.
                let least = 0.35 + 0.40 * self.face.hackle;
                let crook = least + (1.0 - least) * smooth(0.10, 0.65, body.stretch(a, r).x);
                let near = near * (crook + (1.3 - crook) * if r.abs() > 2.0 { self.sleek } else { 0.0 });
                // A ruff begins at once, and stands up round the head.
                let ruff = self.face.ruff
                    * smooth(0.10, 0.25, q)
                    * smooth(42.0, 6.0, edge)
                    * smooth(2.6, 1.9, r.abs());
                let near = near + (0.80 - near).max(0.0) * ruff;
                let long =
                    level(self.plumes, q) * (1.0 + if scaly { 0.0 } else { 0.35 * stiff }) * near;
                let lance = self.shut.lance * stiff;
                let hackle = self.face.hackle * smooth(0.10, 0.45, q) * smooth(1.7, 1.25, q);
                let slim = self.slim * (1.0 + 0.10 * smooth(0.5, 1.5, q)) * (1.0 - 0.38 * lance);
                let slim = slim * (1.0 - 0.45 * hackle);
                // The close coat of a penguin has no gaps.
                let loose = if scaly { 0.25 } else { 0.9 - 0.12 * stiff };
                let mut f = vane(long * 1.2, long * slim, loose);
                f.point = hackle;
                let hackle_ = self.make(q, r);
                let kind = if let Some(cut) = hackle_ {
                    // No two of them end at one height.
                    let uneven = 0.80 + 0.34 * own(seed ^ 0x5d);
                    f = vane(cut.long * near.min(1.0) * uneven, cut.half, cut.loose);
                    f.point = cut.point;
                    f.slant = cut.comb;
                    if cut.lock > 0.0 {
                        if own(seed ^ 0x1c3) < 0.55 * cut.lock {
                            return None;
                        }
                        f.tip += 0.3 * cut.lock;
                        f.down *= 1.0 - 0.9 * cut.lock;
                    }
                    if cut.loose >= 1.0 && fowl_down {
                        // Down has no vane: barbs that run on to the tip.
                        (f.down, f.slant, f.shaft) = (2.0, 2.6, 0.03);
                    }
                    if cut.loose < 0.8 { MANTLE } else { DOWNY }
                } else {
                    kind
                };
                f.long += more * crest * (0.6 + 0.8 * own(seed));
                f.tip += 0.3 * lance;
                let sleek = self.sleek * (1.0 - stiff);
                f.loose *= (1.0 - 0.75 * sleek) * (1.0 - 0.5 * hackle);
                f.tip += 0.45 * sleek;
                f.down *= 1.0 - 0.7 * sleek;
                let [top, _] = self.edges(a - self.shut.bend);
                let x = (a - self.shut.bend) / self.shut.long;
                // Those of the back lie over the edge of the wing, and those of the
                // breast fold up over its front.
                let over = smooth(top + 0.30, top - 0.05, r.abs())
                    * smooth(-0.08, 0.03, x)
                    * smooth(0.60, 0.48, x);
                let bend =
                    smooth(-0.07, 0.0, x) * smooth(0.14, 0.05, x) * smooth(2.4, 1.9, r.abs());
                let lift = if off[usize::from(r > 0.0)] || scaly { 0.0 } else { over.max(bend) };
                f.down *= 1.0 - 0.8 * lift;
                // Broad ones lie flatter.
                let flat = (0.32 / self.slim).min(1.0).powi(2);
                let mut one = plume(
                    vec2(a, r),
                    kind,
                    f,
                    [
                        0.2 * near + 6.0 * s * lift,
                        // Those of a penguin lie as close as scales.
                        if scaly { 0.15 * near + 0.012 * long } else { 0.6 * near + 0.045 * long * flat }
                            + 0.8 * more * crest,
                    ],
                    1,
                );
                one.sunk = true;
                one.rise[1] += self.face.crown * more * crest;
                one.dome *= flat;
                one.rise[1] += ruff * (2.0 + 6.0 * own(seed ^ 5));
                // Hackles lie apart, each a little its own way.
                one.dome += 0.30 * hackle;
                one.rise[1] += hackle * near * (1.0 + 4.2 * own(seed ^ 77)) * long / 40.0;
                // Away round the eye.
                let up = if r.abs() < 1.3 { -1.0 } else { 1.0 };
                one.aim = r.signum() * up * 0.5 * smooth(open + 6.5, open + 1.5, from)
                    + (0.34 * hackle + 0.5 * ruff) * (own(seed ^ 991) - 0.5);
                if let Some(cut) = hackle_ {
                    one.aim += r.signum() * cut.fall + 0.10 * (own(seed ^ 991) - 0.5);
                    one.rise = [cut.base * near.min(1.0), cut.lift * (0.75 + 0.5 * own(seed ^ 77)) * near.min(1.0)];
                    // Those of the neck are gutters, with a shadow between two of them.
                    one.dome = 0.16 + 0.34 * smooth(0.22, 0.50, q) * smooth(1.1, 0.8, q) + 0.80 * cut.lock;
                    one.aim += 0.22 * cut.lock * (own(seed ^ 0x2f7) - 0.5);
                    one.rise[1] *= 1.0 + 0.9 * cut.lock * (own(seed ^ 0x51d) - 0.5);
                    one.rise[1] += 0.03 * cut.long * own(seed ^ 0x9e1) * smooth(0.10, 0.25, q) * smooth(0.9, 0.6, q);
                }
                if from < 2.5 * open {
                    for (rise, on) in one.rise.iter_mut().zip([0.0, 0.7 * long]) {
                        let a = a + on;
                        *rise += self.over_ball(eye, body.at(a, r), body.out(a, r));
                    }
                }
                Some(one)
            };
        let range = [0.8 - body.start, tail + 0.22 * (body.long() - tail)];
        let mut all = coat_by(body, 21, range, 0.5, grown);
        if self.fowl.is_some() || self.face.closed.is_some() {
            // Long as they are, hackles stand in close rows.
            for (seed, on) in [(22, 5.0), (23, 11.0), (24, 17.0)] {
                let range = [range[0] + on, range[1]];
                all.extend(coat_by(body, seed, range, 0.5, |a, r, seed| {
                    let q = shape.part(a);
                    ((self.fowl.is_some() || q < 1.0) && own(seed ^ 0x3b) < smooth(if self.fowl.is_some() { 0.45 } else { 0.10 }, 0.90, q) && self.make(q, r).is_some_and(|cut| cut.lock < own(seed ^ 0x77))).then(|| grown(a, r, seed)).flatten()
                }));
            }
        }
        if self.face.ruff > 0.0 {
            self.fringe(body, flying, &mut all);
        }
        let t = &self.tail;
        for side in [1.0f32, -1.0] {
            for i in 0..t.pairs {
                let k = i as f32 / (t.pairs - 1).max(1) as f32;
                let long = t.long[0] + (t.long[1] - t.long[0]) * k.powf(1.4);
                // In a wide fan the two in the middle lie one over the other.
                let wide = body.at(tail + 0.9 * long, 1.57).x.abs();
                let mid = if flying { (0.3 * t.half / wide).min(0.14) } else { 0.14 };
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
                    vec2(tail, side * (mid + 1.35 * k)),
                    TAIL,
                    f,
                    [3.4 - 2.4 * k, 0.8],
                    700 + i + if side > 0.0 { 0 } else { 100 },
                );
                one.dome = 0.05;
                one.aim = side * k * if flying { t.fan } else { t.rest };
                all.push(one);
            }
            if !off[usize::from(side > 0.0)] && self.flipper.is_none() {
                self.fold(body, side, &mut all);
            }
        }
        all
    }

    /// Rows of feathers that follow the border of a naked head.
    fn fringe(&self, body: &Loft, flying: bool, all: &mut Vec<Feather3>) {
        let neck = self.shape(flying).marks[0];
        let edge = |a: f32, r: f32| -self.bill.naked(self.unbowed(flying, body.at(a, r)));
        for row in 0..5u64 {
            let mut r = -2.75f32;
            let mut k = 0;
            while r < 2.75 {
                let seed = 31_000 + row * 977 + k;
                let luck = own(seed);
                // From behind, up to where the skin begins.
                let mut a = neck;
                while a > 0.0 && edge(a, r) > -0.6 + 1.9 * row as f32 + 1.5 * luck {
                    a -= 0.5;
                }
                if a > 1.0 && a < neck {
                    let long = (11.0 + 3.5 * row as f32) * (0.75 + 0.5 * luck);
                    let mut f = vane(long, 0.15 * long, 0.5);
                    f.point = self.face.hackle;
                    f.tip = 1.0;
                    let rise = [0.2, 0.8 + (0.6 + 0.5 * row as f32) * own(seed + 7)];
                    let mut one = plume(vec2(a, r), DOWNY, f, rise, seed);
                    one.sunk = true;
                    one.dome = 0.3;
                    one.aim = 0.6 * (own(seed + 3) - 0.5);
                    all.push(one);
                }
                r += (1.9 + 0.3 * row as f32) / body.stretch(a.max(1.0), r).y;
                k += 1;
            }
        }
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
            let luck = |k: u32| w.droop * (luck(i as f32 * 0.37 + side, k as f32) - 0.5);
            let long = w.arm * (1.0 - 0.22 * t * (1.0 - 1.5 * w.droop) + 0.16 * luck(1));
            let mut f = vane(long, 16.0 * s * (1.0 - 0.35 * w.droop), 0.12 + 0.45 * w.droop);
            f.tip = 0.34 + 0.40 * w.droop;
            f.point = 0.55 * w.droop;
            f.shaft = 1.0 * s;
            f.slant = 1.4;
            let q = 0.86 - 0.70 * t.powf(1.15);
            add(
                (0.26 - 0.02 * t) * w.long,
                q,
                q * 0.94 + 0.14 * luck(2),
                TERTIAL,
                f,
                [10.6 + 1.0 * t - 3.0 * smooth(0.7, 1.0, t), 2.4],
                600 + i,
            );
        }
        let (mut row, mut x) = (0u64, 0.33 * w.long);
        while x > -8.0 * s {
            let t = smooth(-8.0 * s, 0.33 * w.long, x);
            let long = (17.0 + 60.0 * t.powf(1.3)) * s * w.small;
            let rough = if self.fowl.is_some() && !self.downy() { w.lance } else { 0.0 };
            let half = long * (0.28 - 0.085 * t) * (1.0 - 0.36 * w.lance);
            let [top, low] = self.edges(x);
            let wide = (low - top) * body.stretch(w.bend + x, side * 0.5 * (top + low)).y;
            let count = (wide / (half * 0.95)).ceil() as u64;
            for i in 0..count {
                let seed = 10_000 + row * 100 + i;
                let j = |k: u32| luck(seed as f32 * 0.013, k as f32) - 0.5;
                let q = (i as f32 + 0.25 + 0.5 * (row % 2) as f32 + 0.3 * j(1)) / count as f32;
                let mut f = vane(
                    long * (1.0 + (0.2 + 0.5 * rough) * j(2)),
                    half * (1.0 + (0.2 + 0.3 * rough) * j(5)),
                    (0.70 + 0.25 * (1.0 - t)).max(rough),
                );
                f.tip = 0.55 + 0.35 * w.lance;
                f.down = 0.08 * t;
                let h = (12.0 + 0.8 * (1.0 - t) + 0.35 * j(3) + 0.5 * (i % 2) as f32)
                    * smooth(-14.0 * s, 0.26 * w.long, x).max(0.12)
                    * (0.30 + 0.70 * smooth(0.0, 0.26, q))
                    * (0.6 + 0.4 * smooth(1.0, 0.85, q));
                let q = q.min(0.985);
                add(
                    x - 12.0 * s * (q - 0.35) + 0.16 * long * j(4),
                    q,
                    q * 0.985 + 0.10 * rough * j(7),
                    COVERT,
                    f,
                    [h, 0.6 + 0.032 * long / s * (1.0 + 1.6 * rough * j(6).abs())],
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
            let half = if self.who == foreplay_eyes::AnimalEye::Goldfinch {
                crate::goldfinch::primary_half(t)
            } else {
                (22.0 - 7.0 * t) * s * 0.88
            };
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
        let thick = self.legs.thick;
        // Long legs are no thicker for it.
        let k = (hip.distance(hock) / 68.0).min(0.32 * thick);
        // The leg of a penguin is short, and thick with feathers to the toes.
        let scaly = self.flipper.is_some();
        let ball = |at: Vec3, s: f32| Slice {
            at,
            up: s,
            down: s,
            wide: s,
        };
        if scaly {
            let line = [
                ball(hip, 2.5 * thick),
                ball(hip.lerp(hock, 0.35), 2.35 * thick),
                ball(hip.lerp(hock, 0.70), 1.95 * thick),
                ball(hock, 1.45 * thick),
                ball(hock.lerp(self.legs.foot * flip, 0.45), 1.15 * thick),
            ];
            return Loft::new(&line, Vec3::Z);
        }
        if self.legs.boots > 0.0 {
            let low = self.legs.boots;
            // Wide trousers, and a shank in short dense feathers.
            let foot = self.legs.foot * flip;
            let line = [
                ball(hip, 4.6 * thick),
                ball(hip.lerp(hock, 0.40), 5.7 * thick),
                ball(hip.lerp(hock, 0.80), 4.4 * thick),
                ball(hock.lerp(foot, 0.18 * low), 2.7 * thick),
                ball(hock.lerp(foot, 0.50 * low), 1.5 * thick),
                ball(hock.lerp(foot, 0.93 * low), 1.20 * thick),
            ];
            return Loft::new(&line, Vec3::Z);
        }
        if self.fowl.is_some() {
            // Strong legs that scratch, in feathers down to the hock.
            // Round at the top, which shows when it rears up.
            let line = [
                ball(hip.lerp(hock, -0.30), 1.5 * thick),
                ball(hip.lerp(hock, -0.25), 4.6 * thick),
                ball(hip.lerp(hock, -0.14), 7.4 * thick),
                ball(hip, 8.6 * thick),
                ball(hip.lerp(hock, 0.30), 7.6 * thick),
                ball(hip.lerp(hock, 0.58), 5.6 * thick),
                ball(hip.lerp(hock, 0.80), 3.6 * thick),
                ball(hip.lerp(hock, 0.95), 1.8 * thick),
                ball(hock, 0.85 * thick),
            ];
            return Loft::new(&line, Vec3::Z);
        }
        Loft::new(
            &[
                ball(hip, 25.0 * k),
                ball(hip.lerp(hock, 0.35), 17.0 * k),
                ball(hip.lerp(hock, 0.58), (9.0 * k).max(1.25 * self.legs.thick)),
                ball(hip.lerp(hock, 0.78), self.legs.thick * 0.98),
                ball(hock, self.legs.thick * 0.8),
            ],
            Vec3::Z,
        )
    }

    /// How far down its [`Kind::drumstick`] a place is that lies so far from the
    /// hip to the hock.
    fn thigh(&self, q: f32) -> f32 {
        if self.fowl.is_some() { (q + 0.30) / 1.30 } else { q }
    }

    #[must_use]
    pub fn stocking(&self, l: &Loft, seed: u64) -> Vec<Feather3> {
        let long = level(self.plumes, 1.8) * 0.75;
        let scaly = self.flipper.is_some();
        let boots = self.legs.boots > 0.0;
        // A warm water penguin is bare from the hock down.
        let bare = scaly && !boots;
        let end = match (scaly || boots, bare) {
            (true, false) => 0.93,
            (true, true) => 0.76,
            _ if self.fowl.is_some() => self.thigh(0.84),
            _ => 0.68,
        };
        coat(l, seed, [2.0, end * l.long()], |a, r, _| {
            let low = if scaly { 0.35 } else { 1.0 } * smooth(self.thigh(0.45), self.thigh(0.95), a / l.long());
            let trim = if boots && !scaly || bare { 0.72 } else { 0.55 };
            let long = long * (1.0 - trim * low);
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

    /// Its foot, held like that.
    #[must_use]
    pub fn foot(&self, hold: Hold) -> FootShape {
        FootShape {
            make: self.legs.make,
            thick: self.legs.thick,
            toe: self.legs.toe,
            hold,
        }
    }

    /// Shank, toes and web of one leg of one that stands, in the bird's place.
    #[must_use]
    pub fn standing_foot(&self, side: f32, fine: Fine) -> Vec<Piece> {
        let Legs {
            hip, hock, foot, ..
        } = self.legs;
        let foot = foot + Vec3::Y * self.thin();
        // The knee is under the feathers, ahead of the hip's line.
        let up = (hip - hock).normalize_or(Vec3::Y);
        let turn = self.toed();
        let back = turn.inverse();
        let all = self.foot(FLAT).grow(back * (hock - foot), back * up, fine);
        placed(all, foot, turn, side)
    }

    /// Toes out a little, or it would step on its own webs.
    #[must_use]
    pub fn toed(&self) -> Quat {
        Quat::from_rotation_y(0.05 + 0.05 * self.legs.make.toes.len() as f32)
    }

    /// The same of one in the air: laid back under its tail, soles up, toes
    /// together.
    #[must_use]
    pub fn trailing_foot(&self, body: &Loft, side: f32, fine: Fine) -> Vec<Piece> {
        let legs = &self.legs;
        let hock = body.at(legs.tucked, 2.75) * vec3(-1.0, 1.0, 1.0);
        let hock = hock.with_x(hock.x.abs());
        let sole = hock + vec3(0.0, -0.45 * legs.thick, -legs.foot.distance(legs.hock));
        let turn = Quat::from_rotation_x(PI - 0.10);
        let back = turn.inverse() * (hock - sole);
        let hold = Hold {
            spread: 0.12,
            curl: 0.28,
        };
        let all = self.foot(hold).grow(back, back.normalize(), fine);
        placed(all, sole, turn, side)
    }

    /// Hangs those on bones: `leg` are drumstick, shank and foot, and those of
    /// the toes that turn begin at `toes`.
    fn shod(&self, c: &mut Clay, all: &[Piece], held: impl Fn(&Piece, &Skin) -> Held) {
        for one in all {
            let grid: Vec<_> = one.skin.iter().map(|s| (s.p, s.colour)).collect();
            let start = c.count();
            let rough = match one.part {
                Part::Shank | Part::Toe => 0.50,
                Part::Web => 0.44,
                Part::Claw => 0.30,
            };
            c.sheet(
                one.across,
                one.rows,
                &grid,
                |k| one.skin[k].out,
                [rough, 0.0],
                |k| held(one, &one.skin[k]),
            );
            for (k, v) in c.body.vertices[start..].iter_mut().enumerate() {
                v.normal = one.normal(k);
            }
        }
    }
}

/// From round the joint of a left foot to its place on the bird.
fn placed(mut all: Vec<Piece>, at: Vec3, turn: Quat, side: f32) -> Vec<Piece> {
    let flip = vec3(side, 1.0, 1.0);
    for one in &mut all {
        for s in &mut one.skin {
            s.p = (at + turn * s.p) * flip;
            s.out = turn * s.out * flip;
        }
    }
    all
}

fn only(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The root of the neck, a bone of one that stands.
const NAPE: u8 = 3;
/// Drumstick, shank and toes of its left leg; those of its right come after.
const LEGS: u8 = 4;
/// The toes that turn, all but the middle one: left ones first.
const TOES: u8 = 10;

/// The most feathers of a coat in a game.
const MOST: f32 = 6000.0;

fn thinned(all: Vec<Feather3>) -> Vec<Feather3> {
    // The coat of a penguin has several times as many as that of a gull.
    let share = (2.0 * MOST / all.len() as f32).min(1.0);
    all.into_iter()
        .filter_map(|mut f| {
            let small = matches!(f.kind, DOWNY | MANTLE | THIGH);
            // The finest ones round the bill and the eyes are many.
            let (keep, grow) = match f.vane.long {
                _ if !small => (1.0, 1.0),
                long if long < 9.0 => (0.36, 1.6),
                _ => (0.5, 1.35),
            };
            // Between them its skin has the look of a coat, so they need not grow.
            let (keep, grow) = if share < 1.0 {
                f.rise = f.rise.map(|h| 0.8 * h);
                (keep * share, 1.0)
            } else {
                (keep, grow)
            };
            f.vane.half = f.vane.half.map(|h| h * grow);
            f.vane.long *= 0.5 + 0.5 * grow;
            (own(f.seed ^ 0x55) < keep).then_some(f)
        })
        .collect()
}

pub(crate) fn mid(body: &Loft, a: f32) -> Vec3 {
    (body.at(a, 0.0) + body.at(a, PI)) * 0.5
}

impl Kind {
    /// What carries the coat so far from the bill: one that flies has no nape.
    /// Asked with whether it is a feather of the tail, and how far back.
    pub fn held(&self, flying: bool) -> impl Fn(bool, f32) -> Held + use<> {
        let [neck, rump, end] = self.shape(flying).marks;
        let upright = self.flipper.is_some();
        let mallard = self.who == AnimalEye::Mallard;
        move |tail, a| {
            if upright && a > rump {
                // One that lies down lets its whole rump go straight.
                let t = smooth(rump, end, a);
                ([RUDDER, TRUNK, 0, 0], [t, 1.0 - t, 0.0, 0.0])
            } else if tail {
                only(RUDDER)
            } else if flying {
                let head = if mallard {
                    smooth(1.03 * neck, 0.42 * neck, a)
                } else {
                    smooth(0.95 * neck, 0.30 * neck, a)
                };
                ([SKULL, TRUNK, 0, 0], [head, 1.0 - head, 0.0, 0.0])
            } else {
                // The drake turns under the skull and at the shoulder. Carry
                // the intervening neck on the nape, fading over both joints.
                let (head, chest) = if mallard {
                    (smooth(0.65 * neck, 0.30 * neck, a), smooth(0.65 * neck, 1.24 * neck, a))
                } else {
                    (smooth(0.52 * neck, 0.26 * neck, a), smooth(0.66 * neck, 1.15 * neck, a))
                };
                (
                    [SKULL, TRUNK, NAPE, 0],
                    [head, chest, 1.0 - head - chest, 0.0],
                )
            }
        }
    }

    /// Bill, eyes and lids.
    fn face(&self, c: &mut Clay, body: &Loft, flying: bool, few: bool, jaw: u8) {
        let (nu, nv) = if few { (8, 10) } else { (36, 56) };
        let turn = Quat::from_rotation_x(self.shape(flying).bow);
        for upper in [true, false] {
            let place = |k: usize| {
                let (u, v) = (k % (nu + 1), k / (nu + 1));
                (u as f32 / nu as f32, v as f32 / nv as f32)
            };
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (u, v) = place(k);
                    let (p, q, h) = self.beak(flying, upper, u, v);
                    (p, (self.bill.horn)(q, h, upper))
                })
                .collect();
            let out = |k: usize| {
                let (_, v) = place(k);
                let (rim, edge) = if upper {
                    (self.bill.mouth, self.bill.ridge)
                } else {
                    (self.bill.lip, self.bill.under)
                };
                // From a line inside of it.
                let q = trail(rim, v).lerp(trail(edge, v), 0.3);
                (grid[k].0 - turn * vec3(0.0, q.y, q.x)).normalize_or(Vec3::Y)
            };
            let bone = if upper { SKULL } else { jaw };
            c.sheet(nu, nv, &grid, out, [0.34, 0.0], |_| only(bone));
            if few || jaw == SKULL {
                continue;
            }
            // Roof and floor of the mouth, seen when it gapes.
            let inside: Vec<_> = (0..5 * 17)
                .map(|k| {
                    let (u, v) = ((k % 5) as f32 / 4.0, 0.93 * (k / 5) as f32 / 16.0);
                    let [l, r] = [0.02, 0.98].map(|u| self.beak(flying, upper, u, v).0);
                    let vault = (u * PI).sin() * 0.16 * l.distance(r);
                    let p = l.lerp(r, u) + turn * Vec3::Y * if upper { vault } else { -vault };
                    (p, vec3(0.42, 0.115, 0.085) * (0.45 + 0.55 * smooth(0.0, 0.5, v)))
                })
                .collect();
            let face = turn * if upper { Vec3::NEG_Y } else { Vec3::Y };
            c.sheet(4, 16, &inside, |_| face, [0.22, 0.0], |_| only(bone));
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
            let [x, y] = gazing(n);
            let (nu, nv) = if few { (8, 4) } else { (40, 22) };
            let k_ = ball / sight.globe_radius;
            let from = c.body.indices.len();
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (sin, cos) = ((k / (nu + 1)) as f32 / nv as f32 * 1.12).sin_cos();
                    let a = (k % (nu + 1)) as f32 / nu as f32 * TAU;
                    let (p, _) = sight.outer_point(vec3(a.cos() * sin, a.sin() * sin, cos));
                    let r = p.truncate().length();
                    let rho = r / sight.iris_radius();
                    let grown = iris.sample(sight.iris_rho(r, a).clamp(0.0, 1.0), a);
                    let colour = Vec3::splat(0.002)
                        .lerp(
                            self.flecked(
                                grown.albedo * dye * grown.cavity,
                                p.truncate() / sight.iris_radius(),
                            ),
                            smooth(self.pupil - 0.03, self.pupil + 0.04, rho),
                        )
                        .lerp(self.lid.ring * 0.10, smooth(0.94, 1.02, rho));
                    (at + (x * p.x + y * p.y + n * p.z) * k_, colour)
                })
                .collect();
            let out = |k: usize| (grid[k].0 - at) / ball;
            c.sheet(nu, nv, &grid, out, [0.05, 0.0], |_| only(SKULL));
            c.body.eyes.push(Eyeball {
                who: self.who,
                bone: usize::from(SKULL),
                at,
                gaze: n,
                up: y,
                radius: ball,
                indices: from..c.body.indices.len(),
            });
            let (nu, nv) = if few { (12, 2) } else { (84, 8) };
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let a = (k % (nu + 1)) as f32 / nu as f32 * TAU;
                    let (r, h, colour) =
                        self.lid
                            .at(a, (k / (nu + 1)) as f32 / nv as f32, ball, self.open);
                    (at + (x * a.cos() + y * a.sin()) * r + n * h, colour)
                })
                .collect();
            c.sheet(nu, nv, &grid, |_| n, [0.38, 0.0], |_| only(SKULL));
        }
    }

    /// Colour of the iris at `p`, 1 at its rim, where `ground` was grown.
    #[must_use]
    pub fn flecked(&self, ground: Vec3, p: Vec2) -> Vec3 {
        let (colour, many) = self.fleck;
        let (r, a) = (p.length(), p.y.atan2(p.x));
        // Threads run out from the pupil, and grains of pigment lie on them.
        let thread = |k: f32| {
            let c = vec2(a.cos(), a.sin()) * k;
            spots(c + vec2(r * 1.3, 4.0)) * 0.6 + spots(c * 2.3 + vec2(7.0, r * 2.1)) * 0.4
        };
        let grain = spots(p * 13.0) * 0.6 + spots(p * 29.0 + 5.0) * 0.4;
        let mark = 0.65 * thread(11.0) + 0.45 * grain + 0.4 * (r - 0.6);
        let iris = ground.lerp(colour, many * smooth(-0.15, 0.55, mark))
            * (1.0 + 0.16 * thread(17.0))
            * (1.0 - 0.62 * smooth(0.74, 1.0, r));
        if self.who == foreplay_eyes::AnimalEye::Roadrunner {
            crate::roadrunner::collarette(iris, p, self.pupil)
        } else {
            iris
        }
    }

    /// Colour of its naked skin, where it is naked, how high its folds stand
    /// there, and how far it lies within the horn of the bill.
    #[must_use]
    pub fn skin(&self, flying: bool, p: Vec3, a: f32, r: f32) -> Option<(Vec3, f32, f32)> {
        let shape = self.shape(flying);
        let q = self.unbowed(flying, p);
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
        let face = a < shape.marks[0] && self.bill.naked(q) > -0.2;
        // Between the tufts on a vulture's neck the skin runs on under them.
        let least = if self.name == "white-backed vulture" { -0.95 } else { 0.0 };
        (face || (self.bare)(spot, q) > least).then(|| {
            let (colour, high) = (self.bill.skin)(q);
            if !face {
                return (colour, high, -99.0);
            }
            // The mouth goes on as a slit.
            let slit = seam(q.y - level(self.bill.gape, q.z), 0.09 * self.open)
                * smooth(self.bill.gape[0][0] - 1.0, self.bill.gape[0][0] + 3.0, q.z);
            (
                colour * (1.0 - 0.75 * slit),
                high - 0.20 * self.open * slit,
                self.bill.horny(q),
            )
        })
    }

    /// The skin of the face at `a` and `r`: where it is with all its folds,
    /// and its colour, if it is naked there.
    #[must_use]
    pub fn hide_at(&self, body: &Loft, flying: bool, a: f32, r: f32) -> (Vec3, Option<Vec3>) {
        let p = body.at(a, r);
        let n = body.out(a, r);
        // A penguin's lower plate runs on from horn to skin without a step.
        let sill = if self.flipper.is_some() { 0.02 } else { 0.16 };
        match self.skin(flying, p, a, r) {
            // Behind the horn it goes under.
            Some((colour, high, horn)) => (
                p + n
                    * (high
                        - sill * self.open * smooth(-1.0, 0.8, horn)
                        - 0.55 * level(self.bill.wide, 4.0) * smooth(1.0, 3.6, horn)),
                Some(colour),
            ),
            None => (p, None),
        }
    }

    /// The skin between the feathers, or all there is of the coat from afar.
    fn hide(&self, flying: bool) -> impl Fn(Vec3, f32, f32) -> Option<Vec3> + '_ {
        let shape = self.shape(flying);
        move |p, a, r| {
            if let Some((skin, ..)) = self.skin(flying, p, a, r) {
                return Some(skin);
            }
            if self.flipper.is_some() {
                // Its short stiff feathers close to a smooth coat: from place
                // to place another one is on top.
                let step = 0.5 * level(self.plumes, shape.part(a));
                let cell = ((a / step) as i64 as u64) << 20 | ((r + 4.0) * 60.0 / step) as u64;
                let mix = cell.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                return Some((self.paint)(Spot {
                    kind: if shape.part(a) > 3.0 { TAIL } else { MANTLE },
                    q: shape.part(a),
                    r: r.abs(),
                    u: 0.72,
                    v: 0.3,
                    below: false,
                    count: 0,
                    own: own(mix ^ mix >> 29),
                }));
            }
            let x = a - self.shut.bend;
            let wing = !flying && self.flipper.is_none() && x > 0.0 && {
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

    /// Where the lower half of its bill hinges: under the cheek, behind the
    /// corner of the mouth.
    fn jaw(&self) -> Vec3 {
        let back = self.bill.gape[0][0].min(self.bill.ridge[0][0]) - 0.25 * self.open;
        let at = vec3(0.0, Bill::height(self.bill.mouth, back), back);
        Quat::from_rotation_x(self.stand.bow) * at
    }

    /// Its three moving lids to either side, on bones from `first` on.
    fn lids(&self, c: &mut Clay, body: &Loft, first: usize) {
        let (at, n) = self.eye(body, false);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            let eye = (at * flip, n * flip);
            self.socket(eye).grow(c, first + 3 * i);
        }
    }

    /// Whether it wears down instead of feathers.
    pub(crate) fn downy(&self) -> bool {
        self.fowl.is_some_and(|f| f.train.is_empty())
    }

    /// How long its down is there, in metres.
    fn down(&self, flying: bool, a: f32, r: f32) -> f32 {
        let q = self.shape(flying).part(a);
        self.fowl
            .and_then(|f| (f.cut)(q, r))
            .map_or(0.0, |cut| 0.001 * cut.long)
    }

    /// Locks of hair over it where it wears down.
    fn fluffed(&self, body: Body, few: bool) -> Body {
        if self.downy() && !few {
            body.furred_in(16_000, 0.62)
        } else {
            body
        }
    }

    fn cover(&self, c: &mut Clay, body: &Loft, flying: bool, off: [bool; 2], few: bool) {
        let mut coat = if few {
            let all = self.clad(body, flying, off);
            all.into_iter()
                .filter(|f| matches!(f.kind, TAIL | QUILL))
                .collect()
        } else if self.downy() {
            // Its down grows as locks of hair; only its first quills are feathers.
            let mut all = self.clad(body, flying, off);
            all.retain(|f| f.kind == QUILL);
            for f in &mut all {
                f.vane.half = f.vane.half.map(|h| 0.42 * h);
            }
            all
        } else {
            thinned(self.clad(body, flying, off))
        };
        let size = match (few, self.flipper.is_some()) {
            (true, false) => [16, 26],
            (true, true) => [28, 48],
            (false, false) => [40, 72],
            (false, true) => [112, 200],
        };
        // Its place in the bird decides about the paint, not the skin below.
        let dye = |f: &Feather3, v: f32, _: Vec3, _: f32| {
            let spot = self.spot(f, flying, v, 0.45, false);
            (self.paint)(spot) + self.fowl.map_or(Vec3::ZERO, |fowl| (fowl.glow)(spot))
        };
        let end = self.shape(flying).marks[2] + 12.0;
        // The face is finer than the rest.
        // Keep the turkey's raised throat on the face grid until it meets
        // feathers. The coarser body grid carries colour but no skin relief.
        let turkey = self.who == foreplay_eyes::AnimalEye::Turkey;
        let face = self.shape(flying).marks[0] * if turkey { crate::turkey::FACE_END } else { 0.42 };
        let (nu, nv) = if few { (16, 10) } else if turkey { (96, 112) } else { (96, 64) };
        let eye = self.eye(body, flying);
        let place = |k: usize| {
            (
                -body.start + (face + body.start) * (k / (nu + 1)) as f32 / nv as f32,
                (k % (nu + 1)) as f32 / nu as f32 * TAU - PI,
            )
        };
        let hide = self.hide(flying);
        let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
            .map(|k| {
                let (a, r) = place(k);
                let (p, bare) = self.hide_at(body, flying, a, r);
                let d = Self::off(eye, p);
                let near = d.length() / self.lid.clear(d.y.atan2(d.x));
                // It makes room for the ball.
                let sink = 0.45 * self.ball * smooth(self.open * (1.25 - 0.13 * self.lid.corners[0]), self.open * 0.8, near);
                let flesh = bare.or_else(|| hide(p, a, r)).unwrap_or(Vec3::splat(0.02));
                (p - body.out(a, r) * sink, flesh)
            })
            .collect();
        let held = self.held(flying);
        c.sheet(
            nu,
            nv,
            &grid,
            |k| {
                let (a, r) = place(k);
                body.out(a, r)
            },
            [0.6, 0.0],
            |k| held(false, place(k).0),
        );
        if self.downy() && !few {
            let first = c.count() - grid.len();
            for k in 0..grid.len() {
                let ((a, r), p) = (place(k), grid[k].0);
                let d = Self::off(eye, p);
                let clear = d.length() - self.open * self.lid.clear(d.y.atan2(d.x));
                let near = smooth(0.8, 3.0, clear) * smooth(0.0, 1.5, a);
                let bare = self.bill.naked(self.unbowed(flying, p)) > 0.0;
                c.body.vertices[first + k].hair = if bare { 0.0 } else { near * self.down(flying, a, r) };
            }
        }
        // Of the closed coat of a penguin only the tips of feathers stand out.
        let thick = if self.flipper.is_some() && !few {
            0.60 * (0.8 + 0.045 * level(self.plumes, 1.5))
        } else {
            0.0
        };
        let skin = body
            .clone()
            .thicker(|a| thick * smooth(1.0, 1.35, self.shape(flying).part(a)));
        let start = c.count();
        coated(c, &skin, &[], [face - 1.0, end], size, hide, dye, &held);
        if self.downy() && !few {
            let [across, rows] = size;
            for (k, v) in c.body.vertices[start..].iter_mut().enumerate() {
                let t = (k / (across + 1)) as f32 / rows as f32;
                let a = face - 1.0 + (end - face + 1.0) * t * t.sqrt();
                let r = (k % (across + 1)) as f32 / across as f32 * TAU - PI;
                v.hair = self.down(flying, a, r);
            }
        }
        if turkey && !few {
            coat.retain(|f| {
                if f.kind != MANTLE || self.shape(flying).part(f.root.x) >= crate::turkey::BIB_END {
                    return true;
                }
                crate::turkey::mantle(self, c, body, flying, f, &held);
                false
            });
        }
        feathered(c, body, &coat, dye, &held);
        if few {
            return;
        }
        for (i, shelf) in self.shelves(body, flying).iter().enumerate() {
            let brow = thinned(self.browed(shelf, 170 + i as u64));
            // All of it is head.
            feathered(c, shelf, &brow, dye, |_, _| only(SKULL));
        }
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

    /// Comb, wattles, lobes and the long feathers of the tail of a fowl.
    fn adorn(&self, c: &mut Clay, flying: bool, few: bool) {
        let bow = Quat::from_rotation_x(self.shape(flying).bow);
        for flap in self.flaps() {
            let skin = flap.grow(if few { 2.6 } else { 1.0 });
            for side in [1.0f32, -1.0].into_iter().take(1 + usize::from(flap.pair)) {
                let flip = vec3(side, 1.0, 1.0);
                c.lump(&skin, 0.40, only(SKULL), |k| {
                    let p = skin.p[k];
                    (bow * (p * flip), bow * (skin.n[k] * flip), (flap.paint)(p))
                });
            }
        }
        for (i, one) in self.train(flying).into_iter().enumerate() {
            if few && i % 2 == 1 {
                continue;
            }
            let dye = |f: &Feather3, v: f32, _: Vec3, _: f32| {
                // What shines green up close is a dark green from afar.
                let spot = self.spot(f, flying, v, 0.45, false);
                (self.paint)(spot) + self.fowl.map_or(Vec3::ZERO, |fowl| (fowl.glow)(spot))
            };
            let bone = if one.feather.kind == BRISTLE { TRUNK } else { RUDDER };
            feathered(c, &one.way, &[one.feather], dye, |_, _| only(bone));
        }
    }

    fn airborne(&self, few: bool) -> Body {
        if self.flipper.is_some() {
            // Under water it is the same bird, only its bones turn.
            return self.ashore(few, [false; 2]);
        }
        let mut c = Clay::default();
        let body = self.trunk(true);
        self.face(&mut c, &body, true, few, SKULL);
        self.cover(&mut c, &body, true, [true; 2], few);
        self.adorn(&mut c, true, few);
        for side in [1.0f32, -1.0] {
            self.spread(&mut c, side, few);
            let fine = if few { Fine::Few } else { Fine::Rings };
            let foot = self.trailing_foot(&body, side, fine);
            self.shod(&mut c, &foot, |_, _| only(TRUNK));
        }
        self.fluffed(c.done(&self.air_bones(&body)), few)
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
        if self.flipper.is_some() {
            return self.joints();
        }
        self.air_bones(&self.trunk(true))
    }

    fn air_bones(&self, body: &Loft) -> Vec<Vec3> {
        let [neck, rump, tail] = self.fly.marks;
        let trunk = neck + 0.25 * (rump - neck);
        hinges(
            self.arm,
            [
                mid(body, trunk),
                if self.who == AnimalEye::Mallard {
                    crate::duck::neck(body)[0]
                } else {
                    mid(body, 0.62 * neck)
                },
                mid(body, tail - 0.06 * body.long()),
            ],
        )
    }

    #[must_use]
    pub fn flight(&self, at: Vec3, yaw: f32, time: f32) -> Flight {
        Flight::new(self.manner, &self.bones(), at, yaw, time)
    }

    /// Rest places of the bones of one that stands: ten, and one more for
    /// every toe but the middle one of either foot; then three for either
    /// flipper of one that has them: shoulder, wrist and outer joint.
    #[must_use]
    pub fn joints(&self) -> Vec<Vec3> {
        let body = self.trunk(false);
        self.standing_joints(&body, self.eye(&body, false))
    }

    /// Use the same loft and fitted eye that the body or flock already has.
    pub(crate) fn standing_joints(&self, body: &Loft, eye: (Vec3, Vec3)) -> Vec<Vec3> {
        let Legs {
            hip, hock, foot, ..
        } = self.legs;
        let sole = foot + Vec3::Y * self.thin();
        let flip = |p: Vec3| p * vec3(-1.0, 1.0, 1.0);
        let [neck, rump, tail] = self.stand.marks;
        let tail = if self.flipper.is_some() {
            0.5 * (rump + tail)
        } else {
            tail
        };
        let (skull, nape) = if self.who == AnimalEye::Mallard {
            let path = crate::duck::neck(body);
            (path[0], path[6])
        } else {
            (mid(body, 0.36 * neck), mid(body, 0.92 * neck))
        };
        let mut all = vec![
            hip.with_x(0.0),
            skull,
            mid(body, tail),
            nape,
            hip,
            hock,
            sole,
            flip(hip),
            flip(hock),
            flip(sole),
        ];
        for sole in [sole, flip(sole)] {
            all.extend((1..self.legs.make.toes.len()).map(|_| sole));
        }
        if let Some(blade) = self.flipper {
            let l = self.blade(body);
            let at = [0.0, blade.joints[0], blade.joints[1]].map(|s| l.slice(s).at);
            all.extend(at);
            all.extend(at.map(flip));
        }
        // The lower half of the bill, at the corner of the mouth.
        all.push(self.jaw());
        // The lids of the left eye and of the right.
        let at = self.socket(eye).hinge;
        all.extend([at; 3]);
        all.extend([flip(at); 3]);
        all
    }

    /// How high its soles are over the ground.
    fn thin(&self) -> f32 {
        self.foot(FLAT).high()
    }

    /// The body of one that stands, walks and floats, in metres. Draw both
    /// sides.
    #[must_use]
    pub fn standing(&self) -> Body {
        self.ashore(false, [false; 2])
    }

    /// One that stands and opens its left wing, its right one or both: the bones of [`Kind::standing`], and
    /// behind them upper arm, forearm, hand and fingertips of the left wing and of
    /// the right. Swap it in while [`crate::seabird_life::Perch::opens`] says so.
    #[must_use]
    pub fn winged(&self, open: [bool; 2]) -> Body {
        self.ashore(false, open.map(|o| o && self.flipper.is_none()))
    }

    /// How a wing goes from one in the air to one on its feet: the turn, the
    /// middle between its shoulders there, and here, in millimetres.
    pub(crate) fn girdle(&self) -> (Quat, Vec3, Vec3) {
        let [air, land] = [true, false].map(|f| self.trunk(f));
        let place = |flying: bool, body: &Loft, q: f32| {
            let [neck, rump, _] = self.shape(flying).marks;
            mid(body, neck + (rump - neck) * q)
        };
        let shoulder = self.arm.shoulder;
        // How far down the trunk it sits, between neck and rump.
        let at = (0..=60).map(|k| k as f32 / 60.0 - 0.2).min_by(|&a, &b| {
            let far = |q: f32| (place(true, &air, q).z - shoulder.z).abs();
            far(a).total_cmp(&far(b))
        });
        let at = at.unwrap_or(0.0).max(0.10);
        let along = |flying: bool, body: &Loft| place(flying, body, 0.15) - place(flying, body, 0.85);
        let tip = |v: Vec3| v.y.atan2(v.z);
        let turn = Quat::from_rotation_x(tip(along(true, &air)) - tip(along(false, &land)));
        let was = place(true, &air, at);
        let from = shoulder.with_x(0.0);
        (turn, from, place(false, &land, at) + turn * (from - was))
    }

    /// What a place of a standing foot hangs on: `i` is 0 for the left one.
    #[must_use]
    pub fn booted(&self, i: usize, part: Part, s: &Skin) -> Held {
        let first = LEGS + 3 * i as u8;
        if part == Part::Shank {
            let shank = smooth(-0.10, 0.06, s.share);
            return ([first, first + 1, 0, 0], [1.0 - shank, shank, 0.0, 0.0]);
        }
        let make = self.legs.make;
        let turning = make.toes.len() - 1;
        let toe = |k: u8| {
            let k = usize::from(k);
            match k.cmp(&make.middle) {
                // The middle one goes with the foot.
                std::cmp::Ordering::Equal => first + 2,
                _ if k > turning => first + 2,
                o => TOES + (turning * i + k - usize::from(o.is_gt())) as u8,
            }
        };
        let [a, b] = s.toes;
        if a == NONE {
            return only(first + 2);
        }
        let b = if b == NONE { a } else { b };
        ([toe(a), toe(b), 0, 0], [1.0 - s.share, s.share, 0.0, 0.0])
    }

    /// The same for one far away.
    #[must_use]
    pub fn standing_far(&self) -> Body {
        self.ashore(true, [false; 2])
    }

    /// The first bone of its left flipper; those of the right come after.
    #[must_use]
    pub fn paddles(&self) -> u8 {
        TOES + 2 * (self.legs.make.toes.len() as u8 - 1)
    }

    /// Its left flipper as it hangs at its side, clear of the body; the right
    /// one is its mirror image. Round it 0 looks out, and more than 0 back.
    ///
    /// # Panics
    ///
    /// If it has wings.
    #[must_use]
    pub fn blade(&self, body: &Loft) -> Loft {
        let f = self.flipper.expect("it has flippers");
        // Round the trunk more than 0 is to its right.
        let flip = vec3(-1.0, 1.0, 1.0);
        let root = body.at(f.root.x, f.root.y) * flip;
        let run = vec3(0.0, -f.lean.cos(), -f.lean.sin());
        let ahead = vec3(0.0, -f.lean.sin(), f.lean.cos());
        // The flank it lies on, as seen from the side.
        let flank: Vec<Vec3> = (0..90)
            .flat_map(|i| (0..40).map(move |j| (i, j)))
            .map(|(i, j)| {
                let a = f.root.x + (f.long() + 60.0) * i as f32 / 90.0 - 20.0;
                body.at(a, 0.25 + 2.6 * j as f32 / 40.0) * flip
            })
            .collect();
        let out = |p: Vec3| {
            let far = |q: &&Vec3| vec2(q.y - p.y, q.z - p.z).length_squared();
            flank
                .iter()
                .min_by(|a, b| far(a).total_cmp(&far(b)))
                .map_or(0.0, |q| q.x)
        };
        let from = root.x - 0.5 * f.line[0][3];
        // How far out it must be at a place along it to touch nowhere.
        let mut need = vec![Vec2::ZERO];
        need.extend((3..=40).map(|i| {
            let s = f.long() * i as f32 / 40.0;
            let [lead, trail, thick] = f.at(s);
            let far = [lead, trail, 0.0]
                .map(|e| out(root + run * s + ahead * e * 0.8))
                .into_iter()
                .fold(f32::MIN, f32::max);
            vec2(s, far + thick + 0.012 * f.long() - from)
        }));
        // It hangs down over the flank in one bow, as a cord laid over it.
        let bow = |s: f32| {
            let s = s.clamp(0.0, f.long());
            let mut most = f32::MIN;
            for (i, a) in need.iter().enumerate() {
                for b in &need[i..] {
                    if a.x <= s && s <= b.x {
                        let t = (s - a.x) / (b.x - a.x).max(1e-3);
                        most = most.max(a.y + (b.y - a.y) * t);
                    }
                }
            }
            most
        };
        let eased = |s: f32| {
            let far = |k: i32| (0.02 * k as f32 * f.long()).min(s.max(0.0)).min((f.long() - s).max(0.0));
            (-6..=6).map(|k: i32| bow(s + far(k.abs()) * k.signum() as f32)).sum::<f32>() / 13.0
        };
        let way = run;
        let face = (Vec3::X - way * way.x).normalize();
        let ahead = way.cross(face);
        // It comes out of the shoulder in a curve, under the coat of the body.
        let at = |s: f32, lead: f32, trail: f32| {
            let deep = 0.075 * f.long() * smooth(0.20, -0.10, s / f.long());
            root.with_x(from - deep + eased(s)) + way * s + ahead * 0.5 * (lead + trail)
        };
        let [_, lead, trail, thick] = f.line[0];
        let mut line = vec![Slice {
            at: at(-0.10 * f.long(), lead, trail),
            up: thick,
            down: thick,
            wide: 0.42 * (lead - trail),
        }];
        line.extend(f.line.iter().map(|&[s, lead, trail, thick]| Slice {
            at: at(s, lead, trail),
            up: thick,
            down: thick,
            wide: 0.5 * (lead - trail),
        }));
        let mut l = Loft::new(&line, face);
        l.start = 0.10 * f.long();
        l
    }

    /// The small feathers of a flipper.
    #[must_use]
    pub fn scales(&self, l: &Loft, seed: u64) -> Vec<Feather3> {
        let Some(f) = self.flipper else {
            return Vec::new();
        };
        let long = f.long();
        coat_by(l, seed, [-0.08 * long, 0.985 * long], 0.8, |a, r, _| {
            let t = a / long;
            // They run out and back; those of its hind edge stand over it.
            let rear = smooth(0.80, 0.97, r.sin());
            let front = smooth(0.80, 0.97, -r.sin());
            let size = f.plume
                * (1.35 - 0.45 * smooth(0.0, 0.35, t))
                * (1.0 + 0.45 * rear)
                * (1.0 - 0.30 * front);
            let mut v = vane(size, size * 0.21, 0.12);
            v.tip = 0.5;
            let kind = if r.abs() < 0.5 * PI {
                UPPER_COVERT
            } else {
                LINING
            };
            let mut one = plume(vec2(a, r), kind, v, [0.12, 0.05 * size], 1);
            one.sunk = true;
            one.aim = 0.75 * r.cos().clamp(-0.6, 0.6) / 0.6 * smooth(-0.05, 0.2, t);
            Some(one)
        })
    }

    /// What a place `s` along a flipper hangs on.
    #[must_use]
    pub fn paddled(&self, right: bool, s: f32) -> Held {
        let Some(f) = self.flipper else {
            return only(TRUNK);
        };
        let first = self.paddles() + if right { 3 } else { 0 };
        let soft = 0.09 * f.long();
        let body = smooth(0.4 * soft, -1.1 * soft, s);
        let [wrist, outer] = f.joints.map(|j| smooth(j - soft, j + soft, s));
        (
            [TRUNK, first, first + 1, first + 2],
            [body, (1.0 - body) * (1.0 - wrist), wrist - outer, outer],
        )
    }

    /// Both flippers of a body for a game.
    fn paddle(&self, c: &mut Clay, body: &Loft, few: bool) {
        let Some(f) = self.flipper else { return };
        let l = self.blade(body);
        let (nu, nv) = if few { (10, 9) } else { (40, 56) };
        let place = |k: usize| {
            let v = (k / (nu + 1)) as f32 / nv as f32;
            (
                f.long() * (1.08 * v - 0.08),
                (k % (nu + 1)) as f32 / nu as f32 * TAU - PI,
            )
        };
        for right in [false, true] {
            let flip = vec3(if right { -1.0 } else { 1.0 }, 1.0, 1.0);
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (a, r) = place(k);
                    let mut one = plume(vec2(a, r), UPPER_COVERT, vane(1.0, 1.0, 0.0), [0.0; 2], 1);
                    if r.abs() > 0.5 * PI {
                        one.kind = LINING;
                    }
                    let below = one.kind == LINING;
                    (l.at(a, r) * flip, self.tint(&one, false, 0.7, 0.3, below))
                })
                .collect();
            let out = |k: usize| {
                let (a, r) = place(k);
                l.out(a, r) * flip
            };
            c.sheet(nu, nv, &grid, out, [0.62, 0.0], |k| {
                self.paddled(right, place(k).0)
            });
            if few {
                continue;
            }
            for one in self.scales(&l, 90) {
                // Of the many on its faces only some, made larger.
                let edge = one.root.y.sin() > 0.75;
                if !edge && own(one.seed ^ 0x33) > 0.16 {
                    continue;
                }
                let mut one = one;
                if !edge {
                    one.vane.long *= 1.7;
                    one.vane.half = one.vane.half.map(|h| h * 2.0);
                }
                let mut grid = Vec::new();
                one.grid(&l, 2, 2, |p, uv| grid.push((p * flip, uv)));
                let below = one.kind == LINING;
                let long = one.vane.long;
                c.feather(
                    &one,
                    [0.62, 0.0],
                    |v| self.tint(&one, false, v, 0.4, below),
                    &grid,
                    l.out(one.root.x, one.root.y) * flip,
                    |v| self.paddled(right, one.root.x + 0.7 * v * long),
                );
            }
        }
    }

    fn ashore(&self, few: bool, off: [bool; 2]) -> Body {
        let mut c = Clay::default();
        let body = self.trunk(false);
        self.paddle(&mut c, &body, few);
        let joints = self.standing_joints(&body, self.eye(&body, false));
        let jaw = joints.len() as u8 - 7;
        self.face(&mut c, &body, false, few, jaw);
        self.cover(&mut c, &body, false, off, few);
        self.adorn(&mut c, false, few);
        if !few {
            self.lids(&mut c, &body, joints.len() - 6);
        }
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let first = LEGS + 3 * i as u8;
            let l = self.drumstick(side);
            let hairs = if few || self.downy() {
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
            let skin = c.count();
            coated(
                &mut c,
                &l,
                &hairs,
                [0.0, self.thigh(0.76) * l.long()],
                [12, if self.fowl.is_some() { 13 } else { 10 }],
                under,
                |_, v, _, _| under(Vec3::ZERO, v, 0.0).unwrap_or_default(),
                |_, a| {
                    // A thick thigh is one with the flank at its upper end, so
                    // that no edge comes out when it reaches far.
                    let flank = if self.fowl.is_some() { smooth(self.thigh(0.55), self.thigh(0.10), a / l.long()) } else { 0.0 };
                    ([first, TRUNK, 0, 0], [1.0 - flank, flank, 0.0, 0.0])
                },
            );
            if self.downy() && !few {
                // Shorter towards the bare shank.
                for (k, v) in c.body.vertices[skin..].iter_mut().enumerate() {
                    v.hair = 0.0065 - 0.0045 * (k / 13) as f32 / 13.0;
                }
            }
            let fine = if few { Fine::Few } else { Fine::Rings };
            self.shod(&mut c, &self.standing_foot(side, fine), |one, s| {
                self.booted(i, one.part, s)
            });
            let spur: Vec<_> = self.spur().into_iter().map(|(p, r)| (p * vec3(side, 1.0, 1.0), r)).collect();
            if !spur.is_empty() {
                let way: Vec<Vec3> = spur.iter().map(|s| s.0).collect();
                let thick = |t: f32| spur[(t * (spur.len() - 1) as f32).round() as usize].1;
                let start = c.count();
                c.tube(&way, thick, vec3(0.26, 0.205, 0.145));
                c.hold(start, |_| only(first + 1));
            }
        }
        if off == [false; 2] {
            return self.fluffed(c.done(&joints), few);
        }
        let (turn, from, to) = self.girdle();
        let place = |p: Vec3| to + turn * (p - from);
        let first = joints.len() as u8;
        let start = c.count();
        for (side, _) in [1.0f32, -1.0].into_iter().zip(off).filter(|w| w.1) {
            self.spread(&mut c, side, few);
        }
        for v in &mut c.body.vertices[start..] {
            v.pos = place(v.pos);
            (v.normal, v.grain) = (turn * v.normal, turn * v.grain);
            for b in &mut v.bones {
                // The arms come after neck, skull and tail there.
                *b = if *b >= 3 { first + *b - 3 } else { TRUNK };
            }
        }
        let mut joints = joints;
        joints.extend(self.bones()[3..11].iter().map(|&p| place(p)));
        self.fluffed(c.done(&joints), few)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cormorant, crane, eagle, fowl, frigatebird, griffon, gull, hawk, pelican, tern, vulture};

    /// Where slices of a neck cross, its skin runs back into itself.
    #[test]
    fn no_neck_folds_into_itself() {
        let mut bad = Vec::new();
        for kind in [
            &gull::WESTERN,
            &pelican::CALIFORNIAN,
            &cormorant::DOUBLE_CRESTED,
            &crate::goldfinch::MALE,
            &tern::ELEGANT,
            &frigatebird::MAGNIFICENT,
            &eagle::GOLDEN,
            &hawk::RED_TAILED,
            &crane::SANDHILL,
            &crate::roadrunner::ROADRUNNER,
            &crate::duck::MALLARD,
            &crate::goose::GREYLAG,
            &crate::turkey::GOBBLER,
            &vulture::TURKEY,
            &griffon::WHITE_BACKED,
            &fowl::COCK,
            &crate::hen::HEN,
            &crate::chick::CHICK,
        ] {
            for flying in [false, true] {
                let body = kind.trunk(flying);
                // To the tail: rows that suddenly lie farther apart fold it too.
                for i in 0..(kind.shape(flying).marks[2] + body.start) as usize {
                    let a = i as f32 - body.start + 2.0;
                    let run = mid(&body, a + 2.0) - mid(&body, a - 2.0);
                    for j in 0..=8 {
                        let r = j as f32 / 8.0 * PI;
                        let d = body.at(a + 1.0, r) - body.at(a - 1.0, r);
                        let on = d.dot(run.normalize());
                        if on <= -0.2 {
                            let how = if flying { "flying" } else { "standing" };
                            bad.push(format!("{} folds {how} at {a}, {r}: {on}", kind.name));
                        }
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }
}
