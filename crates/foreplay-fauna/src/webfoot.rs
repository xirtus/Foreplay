//! The feet of the birds of the sea.
//!
//! A bird walks on its toes: what looks like its knee is its heel, and the
//! shank below that is one long bone of the foot. The shank is deeper than it
//! is wide, with a row of plates down its front, a net of small scales round
//! the sides, and the ridge of its tendons behind. Every toe has one joint
//! more than the one before it: two in the hind toe, then three, four and five
//! outwards. Rings of horn lie over the top of the toes, each over the next
//! one, small grains cover the sides, and soft pads lie under the joints.
//! Leather is stretched between them, with veins and fine folds that run out
//! like a fan, thicker at its hanging edge. Gulls and terns have three toes in
//! the web and a small free one behind; cormorants, pelicans and frigatebirds
//! have all four in it.
//!
//! All is in millimetres round the joint where the toes begin: `x` out from
//! the body, `y` up, `z` ahead.

use crate::beak::{clouds, pebbles, seam};
use crate::coat::smooth;
use crate::shape::spots;
use crate::wing::level;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

#[derive(Debug)]
pub struct Toe {
    /// Which way it runs when spread: 0 ahead, more is outwards.
    pub turn: f32,
    /// Its length without the claw, as a share of the longest, and how thick
    /// it is against the others.
    pub long: f32,
    pub fat: f32,
    /// The lengths of its bones before the claw, as shares.
    pub bones: &'static [f32],
    /// How far along it the web goes.
    pub web: f32,
}

/// The make of a foot.
#[derive(Debug)]
pub struct Foot {
    /// Those in the web, from the inside out.
    pub toes: &'static [Toe],
    /// Which of them is the middle one, that does not turn.
    pub middle: usize,
    /// Length of a free hind toe, as a share; 0 without one.
    pub free: f32,
    /// How far the edge of the web hangs back between the toes.
    pub cut: f32,
    /// Whether the shank wears broad plates in front, as those of gulls do,
    /// or a net of scales all round.
    pub plates: bool,
    /// How deep the shank is against its width.
    pub deep: f32,
    /// Length of the claws against half the thickness of the shank, and
    /// whether the middle one carries a comb.
    pub claw: f32,
    pub comb: bool,
    /// How high it holds the ends of its toes over long claws: 0 flat, 1 with
    /// only the points of the claws on the ground.
    pub grip: f32,
    /// Plates on top, small scales at the sides, the lines between them, and
    /// their worn edges.
    pub plate: Vec3,
    pub grain: Vec3,
    pub line: Vec3,
    pub worn: Vec3,
    /// Leather between the toes, its veins, and the skin below.
    pub web: Vec3,
    pub vein: Vec3,
    pub sole: Vec3,
    /// Swollen joints.
    pub joint: Vec3,
    pub horn: [Vec3; 2],
    /// Skin without the dark in it, in blots, and how much of it, 0..1.
    pub blot: (Vec3, f32),
}

/// How it holds a foot.
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    /// 1 with its toes spread, 0 with all of them side by side.
    pub spread: f32,
    /// How far the toes roll in, in radians.
    pub curl: f32,
}

/// Flat on the ground.
pub const FLAT: Hold = Hold {
    spread: 1.0,
    curl: 0.0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Shank,
    Toe,
    Web,
    Claw,
}

/// A place on its skin.
#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub p: Vec3,
    pub colour: Vec3,
    /// About which way is out.
    pub out: Vec3,
    /// Where on the piece, in millimetres.
    pub uv: Vec2,
    /// The two toes that carry it, and how much the second does.
    pub toes: [u8; 2],
    pub share: f32,
    /// How much higher it looks than it is, in millimetres: plates lie nearly
    /// flush, so that light shows them and the outline does not.
    pub lift: f32,
}

/// A sheet of `across` by `rows` faces.
#[derive(Clone, Debug)]
pub struct Piece {
    pub part: Part,
    pub across: usize,
    pub rows: usize,
    pub skin: Vec<Skin>,
}

/// How fine to make one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fine {
    /// Every grain, for a portrait.
    All,
    /// Every ring, for a game.
    Rings,
    /// Its outline, from afar.
    Few,
}

/// No toe carries it but the foot itself.
pub const NONE: u8 = 255;

/// A foot of that make, by half the thickness of its shank and the length of
/// its longest toe.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub make: &'static Foot,
    pub thick: f32,
    pub toe: f32,
    pub hold: Hold,
}

impl Shape {
    /// How high the joint is over the ground.
    #[must_use]
    pub fn high(&self) -> f32 {
        0.95 * self.thick
    }

    /// Width of a ring.
    fn ring(&self) -> f32 {
        0.31 * self.thick
    }

    /// Which way toe `i` runs, as it is held.
    #[must_use]
    pub fn turn(&self, i: usize) -> f32 {
        let t = self.make.toes;
        let mid = t[self.make.middle].turn;
        mid + (t[i].turn - mid) * (0.10 + 0.90 * self.hold.spread)
    }

    /// Half its thickness there, without joints.
    #[must_use]
    pub fn slim(&self, i: usize, t: f32) -> f32 {
        self.thick * self.make.toes[i].fat * (0.62 - 0.21 * t)
    }

    /// Where the joints of a toe are, 0..1 along it.
    #[must_use]
    pub fn joints(&self, i: usize) -> impl Iterator<Item = f32> + use<> {
        let bones = self.make.toes[i].bones;
        let all: f32 = bones.iter().sum();
        bones.iter().scan(0.0, move |s, b| {
            *s += b / all;
            Some(*s)
        })
    }

    /// Length of the claw of toe `i`.
    fn claw(&self, i: usize) -> f32 {
        let f = self.make;
        // The middle one is the longest, the outermost the shortest.
        let share = if i == f.middle {
            1.0
        } else if i + 1 == f.toes.len() {
            0.74
        } else {
            0.84
        };
        // Those that kill are longer on stronger toes.
        f.claw * self.thick * (f.toes[i].fat / 1.05).max(1.0) * share
    }

    /// How near a joint that place is, 0..1.
    fn knuckle(&self, i: usize, t: f32) -> f32 {
        let long = self.make.toes[i].long * self.toe;
        self.joints(i)
            .map(|j| {
                let d = (t - j) * long / (0.85 * self.thick);
                (-d * d).exp()
            })
            .fold(0.0, f32::max)
    }

    /// The middle of toe `i` at `t` along it; past 1 is its claw.
    #[must_use]
    pub fn along(&self, i: usize, t: f32) -> Vec3 {
        let toe = &self.make.toes[i];
        let long = toe.long * self.toe;
        let s = t * long + 0.30 * self.thick * smooth(0.0, 0.1, t);
        // No toe is straight: it bows in, and gives a little at every joint.
        let bow = toe.turn - self.make.toes[self.make.middle].turn;
        let mut x = -0.045 * long * (t.clamp(0.0, 1.0) * PI).sin() * (bow.signum() + 0.4 * bow);
        let mut y = 0.0;
        for (k, j) in self.joints(i).enumerate() {
            let d = (t - j) * long / (1.6 * self.thick);
            let hump = (-d * d).exp();
            x += 0.10 * self.thick * hump * if k % 2 == 0 { 1.0 } else { -1.0 };
            y += 0.13 * self.thick * hump * (1.0 - 0.6 * j);
        }
        // Down from the joint on to its pads.
        let floor = -self.high() + 0.86 * self.slim(i, t.min(1.0));
        y += floor * smooth(-0.02, 0.22, t);
        // Long claws carry the end of the toe.
        y += self.make.grip * 0.58 * self.claw(i) * smooth(0.30, 1.0, t);
        let bend = self.hold.curl;
        let (ahead, down) = if bend.abs() > 1e-3 {
            let turn = bend * t;
            let r = s / turn.max(1e-3);
            (r * turn.sin(), r * (1.0 - turn.cos()))
        } else {
            (s, 0.0)
        };
        let p = vec3(x, y - down, ahead);
        Quat::from_rotation_y(self.turn(i)) * p
    }

    fn frame(&self, i: usize, t: f32) -> (Vec3, [Vec3; 3]) {
        let e = 0.012;
        let run = (self.along(i, t + e) - self.along(i, t - e)).normalize_or(Vec3::Z);
        let x = Vec3::Y.cross(run).normalize_or(Vec3::X);
        (self.along(i, t), [x, run.cross(x), run])
    }

    /// Skin of a toe at `t` along and `a` round it, 0 on top.
    fn toe_at(&self, i: usize, t: f32, a: f32, fine: Fine) -> Skin {
        let f = self.make;
        let long = f.toes[i].long * self.toe;
        let (at, [x, y, run]) = self.frame(i, t);
        let (s, c) = a.sin_cos();
        let near = self.knuckle(i, t);
        let claw = smooth(0.93, 1.0, t);
        let mut r = self.slim(i, t) * (1.0 + 0.15 * near * (0.4 + 0.6 * c.abs()));
        r *= 1.0 - 0.48 * claw * claw;
        // Pads below, and a flat back.
        let tall = if c > 0.0 {
            0.96 * c.powf(0.92)
        } else {
            -0.88 * (-c).powf(0.72)
        };
        let w = self.ring();
        let along = t * long;
        let (row, own) = rings(along, w);
        let top = smooth(-0.05, 0.42, c);
        let plate = top * w * (0.15 * row.powf(1.4) - 0.17 * seam(row, 0.14)) * (0.55 + 0.9 * own);
        let mut high = 0.22 * plate;
        let q = vec2(along, a * r);
        let mut colour = f.grain.lerp(f.plate, top);
        colour = colour.lerp(f.sole, smooth(-0.25, -0.75, c));
        if fine == Fine::All {
            let grain = pebbles(q + 0.2 * w * spots(q / w), 0.44 * w);
            high += (1.0 - top) * 0.11 * w * grain;
            // Cracks run along the plates too.
            let crack = seam(spots(vec2(along * 0.9 + own * 7.0, a * 5.0)), 0.10) * top;
            high -= 0.05 * w * crack;
            colour = colour
                .lerp(f.line, (1.0 - top) * 0.60 * (1.0 - grain))
                .lerp(f.line, 0.25 * crack);
        }
        colour = colour
            .lerp(f.line, top * (0.45 + 0.35 * own) * seam(row, 0.17))
            .lerp(
                f.worn,
                top * 0.45 * smooth(0.62, 0.95, row) * (0.6 + 0.4 * own),
            )
            .lerp(f.joint, 0.40 * near)
            * (1.0 + 0.16 * clouds(q * 0.22) + 0.10 * own * top);
        // The skin ends in a cuff round the claw.
        high += 0.07 * self.thick * seam(t - 0.975, 0.03);
        // The leather of the web comes up its sides.
        let s = s * (1.0 + 0.20 * smooth(0.3, -0.35, c) * smooth(-1.0, -0.6, c));
        let out = x * s + y * tall;
        Skin {
            p: at + x * (s * r) + y * (tall * r) + out.normalize_or(y) * high,
            colour: colour * (1.0 - 0.3 * smooth(0.985, 1.0, t)),
            out: out.normalize_or(run),
            uv: q,
            toes: [i as u8, NONE],
            share: 0.0,
            lift: 0.75 * plate,
        }
    }

    /// The claw of toe `i`: pressed flat at its sides, bent down, hollow below.
    fn claw_at(&self, i: usize, t: f32, a: f32) -> Skin {
        let f = self.make;
        let (at, [x, y, run]) = self.frame(i, 0.985);
        let base = self.slim(i, 1.0);
        let long = self.claw(i);
        let bend = 1.35;
        let (sin, cos) = (bend * t).sin_cos();
        let way = run * (sin / bend * long) - y * ((1.0 - cos) / bend * long)
            + y * (0.26 * base * smooth(0.0, 0.3, t) + 0.12 * base);
        let up = y * cos + run * sin;
        let thin = (1.0 - t).max(0.0).powf(0.62);
        let (s, c) = a.sin_cos();
        let half = 0.60 * base * thin * if c < 0.0 { 1.0 - 0.25 * c * c } else { 1.0 };
        let tall = 0.92 * base * thin * if c < 0.0 { 0.75 } else { 1.0 };
        let mut out = x * (s * half) + up * (c * tall);
        if f.comb && i == f.middle {
            // A comb along its inner edge, to preen with.
            let tooth = (t * 16.0).fract();
            let edge = seam(a + 1.75, 0.45) * smooth(0.15, 0.3, t) * smooth(0.9, 0.75, t);
            out -= x * (0.34 * base * edge * smooth(0.25, 0.55, tooth) * smooth(1.0, 0.8, tooth));
        }
        let p = at + way + out;
        let grow = spots(vec2(t * 22.0, a * 0.6)) * 0.5 + spots(vec2(t * 4.0, a * 5.0)) * 0.5;
        Skin {
            p,
            colour: f.horn[0].lerp(f.horn[1], smooth(0.0, 0.55, t)) * (1.0 + 0.25 * grow),
            out: out.normalize_or(run),
            uv: vec2(t * long, a * base),
            toes: [i as u8, NONE],
            share: 0.0,
            lift: 0.0,
        }
    }

    /// Leather between toe `i` and the next, `u` across and `v` out; `face` is
    /// 1 on top and -1 below.
    fn web_at(&self, i: usize, u: f32, v: f32, face: f32, fine: Fine) -> Skin {
        let f = self.make;
        let (a, b) = (&f.toes[i], &f.toes[i + 1]);
        let arch = (4.0 * u * (1.0 - u)).max(0.0);
        let ragged = 0.012 * spots(vec2(u * 9.0, i as f32 * 3.0)) * arch;
        let edge = 1.0 - f.cut * arch.powf(0.75) + ragged;
        let t = v * edge;
        let (p, q) = (self.along(i, t * a.web), self.along(i + 1, t * b.web));
        let mut at = p.lerp(q, u);
        let far = t * self.toe * (a.long + (b.long - a.long) * u);
        // Between the toes it hangs to the ground.
        let floor = -self.high() + 0.10 * self.thick;
        let flat = 1.0 - (self.hold.curl.abs() * 2.0).min(1.0);
        let low = arch.powf(0.55) * smooth(0.10, 0.45, t) * flat;
        at.y += (floor - at.y) * 0.80 * low;
        // It leaves them high on their sides.
        let side = self.slim(i, t) * (1.0 - u) + self.slim(i + 1, t) * u;
        at.y += 0.42 * side * (1.0 - low) * (1.0 - arch).powi(3) * smooth(0.02, 0.12, t);
        let gap = p.distance(q);
        let wide = gap * (u - 0.5);
        let fan = u * PI * 7.0 + 0.9 * spots(vec2(far * 0.05, u * 3.0));
        let slack = 1.0 - self.hold.spread;
        let fold = fan.sin() * arch.powf(0.5) * smooth(0.05, 0.4, t);
        at.y += fold * (0.050 + 0.42 * slack) * self.thick;
        // It is thicker along its edge, and closes there.
        let rim = smooth(0.90, 0.965, v) * smooth(1.0, 0.985, v);
        let half = self.thick * (0.050 + 0.045 * rim) * (1.0 - smooth(0.985, 1.0, v));
        let q = vec2(far, wide);
        let mut colour = if face > 0.0 {
            f.web
        } else {
            f.web.lerp(f.sole, 0.6)
        };
        let mut high = 0.0;
        // Veins branch off from the toes and run out.
        let vein = {
            let wave = u * 5.0 + 0.7 * spots(vec2(far * 0.09, u * 2.0 + i as f32));
            let main = seam((wave - wave.round()).abs(), 0.075) * smooth(0.1, 0.35, t);
            let slant = far * 0.14 + 2.2 * arch + 0.5 * spots(q * 0.16);
            let side =
                seam((slant - slant.round()).abs(), 0.05) * smooth(0.2, 0.6, spots(q * 0.13));
            main.max(0.6 * side) * arch.powf(0.4)
        };
        colour = colour.lerp(f.vein, 0.50 * vein);
        if fine == Fine::All {
            let grain = pebbles(q + 0.3 * spots(q * 0.9), 0.17 * self.thick);
            let line = spots(vec2(far * 0.25, wide * 2.6 / self.thick * 4.0));
            high +=
                0.014 * self.thick * grain + 0.010 * self.thick * line + 0.02 * self.thick * vein;
            colour = colour.lerp(f.line, 0.32 * (1.0 - grain)) * (1.0 + 0.10 * line);
        }
        colour *= 1.0 + 0.14 * clouds(q * 0.10) - 0.10 * rim + 0.10 * fold;
        Skin {
            p: at + Vec3::Y * (face * (half + high)),
            colour,
            out: Vec3::Y * face,
            uv: q,
            toes: [i as u8, i as u8 + 1],
            share: u,
            lift: 0.0,
        }
    }

    /// Skin of the shank at `t`, from the feathers over the heel down to the
    /// toes, and `a` round it, 0 in front. `hock` is where the heel is, and
    /// `up` the way to the knee from there.
    fn shank_at(&self, hock: Vec3, up: Vec3, t: f32, a: f32, fine: Fine) -> Skin {
        let f = self.make;
        let above = 4.2 * self.thick;
        let long = hock.length();
        let all = above + long;
        let s = t * all;
        let way = |s: f32| {
            // Round the heel, not in a corner.
            let e = 1.6 * self.thick;
            let at = |s: f32| {
                if s < above {
                    hock + up * (above - s)
                } else {
                    hock * (1.0 - (s - above) / long)
                }
            };
            (at(s - e) + at(s) * 2.0 + at(s + e)) * 0.25
        };
        let at = if s > all - 1.6 * self.thick {
            hock * (1.0 - (s - above) / long)
        } else {
            way(s)
        };
        let run = (way(s + 0.5) - way(s - 0.5)).normalize_or(Vec3::NEG_Y);
        let x = Vec3::X;
        let front = x.cross(run).normalize_or(Vec3::Z);
        let front = if front.z + 0.5 * front.y < 0.0 {
            -front
        } else {
            front
        };
        // Heel at 0, toes at 1.
        let k = (s - above) / long;
        let d = (s - above) / self.thick;
        let wide = level(
            &[
                [-4.2, 0.78],
                [-2.0, 0.92],
                [-0.7, 1.16],
                [0.3, 1.18],
                [1.8, 0.90],
                [3.2, 0.72],
            ],
            d,
        ) * f.deep.powf(-0.4);
        let deep = level(
            &[
                [-4.2, 0.80],
                [-2.0, 0.96],
                [-0.9, 1.22],
                [0.4, 1.26],
                [2.0, 1.02],
                [3.4, 0.86],
            ],
            d,
        ) * f.deep;
        // It ends as thick as the joint, which turns in it like a ball, so that
        // there is no step however the foot is bent.
        let into = smooth(0.62, 0.98, k);
        let (wide, deep) = (wide + (0.98 - wide) * into, deep + (0.89 - deep) * into);
        let (sin, cos) = a.sin_cos();
        // Bone in front, tendons behind, a furrow on either side between.
        let back = (-cos).max(0.0);
        let furrow =
            0.17 * seam(a.abs() - 1.95, 0.42) * smooth(-0.5, 1.5, d) * smooth(1.0, 0.86, k);
        let heel = 0.30 * back.powi(2) * seam(d + 0.1, 1.3);
        let knob = 0.20 * sin.abs().powi(3) * seam(d - 0.45, 0.8)
            + 0.12 * cos.max(0.0).powi(3) * seam(d - 0.9, 0.7);
        let r = 1.0 - furrow + heel + knob;
        let mut out = x * (sin * wide) + front * (cos * deep);
        out *= r * self.thick;
        let w = 1.6 * self.ring();
        let q = vec2(s, a * self.thick);
        let (row, own) = rings(s + 0.25 * w * sin.powi(2), w);
        let ahead = smooth(0.15, 0.55, cos) * smooth(0.8, 2.4, d);
        let top = match fine {
            _ if f.plates => ahead,
            Fine::All => 0.0,
            // Too coarse for a net, so rings stand for it.
            _ => 0.6 * ahead,
        };
        let bend = seam(d, 1.7);
        let mut high = top * w * (0.08 * row.powf(1.4) - 0.10 * seam(row, 0.12));
        let mut colour = f.grain.lerp(f.plate, top);
        // The skin over the heel lies in wrinkles.
        let wrinkle = (s * 5.2 / self.thick + 1.2 * spots(vec2(a * 1.3, s * 0.2))).sin();
        high += 0.035 * self.thick * bend * wrinkle;
        colour = colour
            .lerp(f.joint, 0.32 * seam(d, 3.4))
            .lerp(f.line, 0.35 * bend * smooth(-0.3, -0.9, wrinkle));
        if fine == Fine::All {
            // The scales are larger in front.
            let size = if f.plates { 0.45 } else { 0.55 + 0.35 * ahead };
            let net = pebbles(
                vec2(s * 0.8, a * self.thick) + 0.25 * w * spots(q / w),
                size * w,
            );
            high += (1.0 - top) * 0.08 * w * net;
            colour = colour.lerp(f.worn, 0.25 * (1.0 - top) * ahead * net);
            colour = colour.lerp(f.line, 0.62 * (1.0 - top) * (1.0 - net));
        }
        let vein = seam(spots(vec2(s * 0.035, a * 1.1 + 4.0)), 0.07) * (1.0 - top);
        high += 0.05 * self.thick * vein;
        colour = colour
            .lerp(f.vein, 0.40 * vein)
            .lerp(f.line, top * (0.30 + 0.3 * own) * seam(row, 0.13))
            .lerp(
                f.worn,
                top * 0.50 * smooth(0.6, 0.95, row) * (0.6 + 0.4 * own),
            )
            * (1.0 + 0.15 * clouds(q * 0.16) - 0.35 * furrow / 0.17);
        Skin {
            p: at + out + out.normalize_or(front) * high,
            colour,
            out: out.normalize_or(front),
            uv: q,
            toes: [NONE; 2],
            share: k,
            lift: 0.0,
        }
    }

    /// The joint over the pad on which it stands: narrow, drawn out over the
    /// roots of the toes, with loose skin in folds over its front.
    fn pad_at(&self, u: f32, v: f32, fine: Fine) -> Skin {
        let f = self.make;
        let (sin, cos) = (v * PI).sin_cos();
        let (s, c) = (u * TAU).sin_cos();
        let n = vec3(s * sin, cos, c * sin);
        let ahead = smooth(-0.6, 0.9, n.z);
        let r = vec3(
            1.02 - 0.10 * ahead,
            if n.y > 0.0 { 0.84 } else { 0.90 },
            if n.z > 0.0 { 2.15 } else { 1.0 },
        ) * self.thick;
        // It slopes down on to the toes.
        let drop = vec3(0.0, -0.30 * self.thick * smooth(0.1, 1.0, n.z), 0.0);
        let q = vec2(n.x * r.x, n.z * r.z);
        let w = self.ring();
        let grain = if fine == Fine::All {
            pebbles(q, 0.5 * w)
        } else {
            0.6
        };
        let above = smooth(-0.1, 0.4, n.y);
        let fold = (q.y * 3.3 / self.thick + 0.9 * n.x * n.x + 0.8 * spots(q * 0.35 / w)).sin();
        let deep = above * seam(q.y / self.thick - 0.3, 1.3);
        let colour = f
            .grain
            .lerp(f.plate, 0.6 * above)
            .lerp(f.sole, smooth(0.1, -0.5, n.y));
        Skin {
            p: n * r + drop + n * (0.10 * w * grain + 0.045 * self.thick * deep * fold),
            colour: colour.lerp(
                f.line,
                0.5 * (1.0 - grain) + 0.45 * deep * smooth(-0.3, -0.95, fold),
            ),
            out: (n / r).normalize_or(n),
            uv: q,
            toes: [NONE; 2],
            share: 1.0,
            lift: 0.0,
        }
    }

    /// The free hind toe: `back` turns with the shank, which comes up `way`.
    fn free_at(&self, way: Vec3, t: f32, a: f32, fine: Fine) -> Skin {
        let f = self.make;
        let long = f.free * self.toe;
        let root = way * (1.25 * self.thick) + vec3(-0.35, 0.0, -0.75) * self.thick;
        let run = vec3(-0.35, -0.42, -0.84).normalize();
        let x = Vec3::Y.cross(run).normalize();
        let y = run.cross(x);
        let (s, c) = a.sin_cos();
        let nail = smooth(0.62, 0.68, t);
        let end = ((1.0 - t) / 0.36).clamp(0.0, 1.0).powf(0.6);
        let r =
            self.thick * (0.42 - 0.10 * t) * (1.0 - 0.35 * nail) * if t > 0.64 { end } else { 1.0 };
        let w = 0.7 * self.ring();
        let (row, _) = rings(t * long, w);
        let top = smooth(0.0, 0.4, c) * (1.0 - nail);
        let bend = y * (-0.55 * self.thick * smooth(0.6, 1.0, t).powi(2));
        let q = vec2(t * long, a * r);
        let grain = if fine == Fine::All {
            pebbles(q, 0.5 * w)
        } else {
            0.7
        };
        let colour = f
            .grain
            .lerp(f.plate, top)
            .lerp(
                f.line,
                (1.0 - nail) * (0.7 * top * seam(row, 0.15) + 0.4 * (1.0 - top) * (1.0 - grain)),
            )
            .lerp(f.horn[1], nail);
        let out = x * s + y * c;
        Skin {
            p: root + run * (t * long) + bend + out * (r + top * w * 0.14 * row),
            colour,
            out,
            uv: q,
            toes: [NONE; 2],
            share: 1.0,
            lift: 0.0,
        }
    }

    /// The whole foot from the feathers over the heel down. `hock` is where
    /// the heel is, `up` the way to the knee.
    #[must_use]
    pub fn grow(&self, hock: Vec3, up: Vec3, fine: Fine) -> Vec<Piece> {
        let f = self.make;
        let mut all = Vec::new();
        let round = |n: usize| match fine {
            Fine::All => n * 9,
            Fine::Rings => n,
            Fine::Few => 5,
        };
        let above = 4.2 * self.thick;
        let long = above + hock.length();
        let rows = self.rows(long, 1.6 * self.ring(), fine);
        all.push(piece(Part::Shank, round(12), &rows, |u, v| {
            self.shank_at(hock, up, v, (u * 2.0 - 1.0) * PI, fine)
        }));
        if fine != Fine::Few {
            let n = if fine == Fine::All { 90 } else { 16 };
            let rows: Vec<f32> = (0..=n).map(|j| j as f32 / n as f32).collect();
            all.push(piece(Part::Toe, round(12), &rows, |u, v| {
                self.pad_at(u, v, fine)
            }));
        }
        for (i, toe) in f.toes.iter().enumerate() {
            let rows = self.rows(toe.long * self.toe, self.ring(), fine);
            all.push(piece(Part::Toe, round(10), &rows, |u, v| {
                self.toe_at(i, v, (u * 2.0 - 1.0) * PI, fine)
            }));
            let n = match fine {
                Fine::All => 160,
                Fine::Rings => 7,
                Fine::Few => 3,
            };
            let rows: Vec<f32> = (0..=n).map(|j| j as f32 / n as f32).collect();
            all.push(piece(Part::Claw, round(8), &rows, |u, v| {
                self.claw_at(i, v, (u * 2.0 - 1.0) * PI)
            }));
        }
        for i in 0..f.toes.len() - 1 {
            let (nu, nv) = match fine {
                Fine::All => (220, 420),
                Fine::Rings => (14, 14),
                Fine::Few => (4, 4),
            };
            // Rows lie closer at its edge.
            let rows: Vec<f32> = (0..=nv)
                .map(|j| 1.0 - (1.0 - j as f32 / nv as f32).powf(1.35))
                .collect();
            for face in [1.0, -1.0] {
                if fine == Fine::Few && face < 0.0 {
                    continue;
                }
                all.push(piece(Part::Web, nu, &rows, |u, v| {
                    self.web_at(i, u, v, face, fine)
                }));
            }
        }
        if f.free > 0.0 && fine != Fine::Few {
            let n = if fine == Fine::All { 160 } else { 12 };
            let rows: Vec<f32> = (0..=n).map(|j| j as f32 / n as f32).collect();
            let way = hock.normalize_or(Vec3::Y);
            all.push(piece(Part::Toe, round(8), &rows, |u, v| {
                self.free_at(way, v, (u * 2.0 - 1.0) * PI, fine)
            }));
        }
        let (pale, much) = f.blot;
        if much > 0.0 {
            for one in all.iter_mut().filter(|one| one.part != Part::Claw) {
                for s in &mut one.skin {
                    let q = vec2(s.p.x + 0.4 * s.p.y, s.p.z - 0.6 * s.p.y) / self.thick;
                    let on = clouds(q * 0.62 + 3.0) + 0.25 * clouds(q * 2.3);
                    // The dark in it still shows as fine grain.
                    let own = 0.75 + 0.25 * s.colour.max_element() / f.plate.max_element();
                    let edge = 0.9 - 1.8 * much;
                    s.colour = s
                        .colour
                        .lerp(pale * own.min(1.1), smooth(edge, edge + 0.14, on));
                }
            }
        }
        all
    }

    /// Rows that catch both edges of every ring.
    fn rows(&self, long: f32, w: f32, fine: Fine) -> Vec<f32> {
        match fine {
            Fine::Few => (0..=5).map(|j| j as f32 / 5.0).collect(),
            Fine::All => {
                let n = (long / w * 11.0) as usize;
                (0..=n).map(|j| j as f32 / n as f32).collect()
            }
            Fine::Rings => {
                let mut rows = vec![0.0];
                let step = w / 40.0;
                let mut was = rings(0.0, w).0;
                for k in 1..(long / step) as usize {
                    let s = k as f32 * step;
                    let now = rings(s, w).0;
                    if (was < 0.86 && now >= 0.86) || now < was {
                        rows.push(s / long);
                    }
                    was = now;
                }
                if 1.0 - rows[rows.len() - 1] < 0.4 * w / long {
                    rows.pop();
                }
                rows.push(1.0);
                rows
            }
        }
    }
}

/// How far on its ring a place is, 0..1 outwards, and that ring's own luck.
/// No two rings are as wide.
fn rings(s: f32, w: f32) -> (f32, f32) {
    let x = s / w + 0.22 * (s / w * 1.9).sin() + 0.13 * (s / w * 0.73 + 1.0).sin();
    let row = x.floor();
    (x - row, 0.5 + 0.5 * spots(vec2(row * 3.3, 2.5)))
}

fn piece(part: Part, across: usize, rows: &[f32], at: impl Fn(f32, f32) -> Skin) -> Piece {
    let skin = rows
        .iter()
        .flat_map(|&v| (0..=across).map(move |i| (i, v)))
        .map(|(i, v)| at(i as f32 / across as f32, v))
        .collect();
    Piece {
        part,
        across,
        rows: rows.len() - 1,
        skin,
    }
}

impl Piece {
    /// Straight out of its skin at corner `k`.
    #[must_use]
    pub fn normal(&self, k: usize) -> Vec3 {
        let n = self.across + 1;
        let (i, j) = (k % n, k / n);
        let at = |i: usize, j: usize| {
            let s = &self.skin[j * n + i];
            s.p + s.out * s.lift
        };
        // A tube closes behind.
        let round = self.part != Part::Web;
        let left = if i > 0 {
            i - 1
        } else if round {
            self.across - 1
        } else {
            0
        };
        let right = if i < self.across {
            i + 1
        } else if round {
            1
        } else {
            i
        };
        let dx = at(right, j) - at(left, j);
        let dy = at(i, (j + 1).min(self.rows)) - at(i, j.saturating_sub(1));
        let out = self.skin[k].out;
        let n = dy.cross(dx).normalize_or(out);
        if n.dot(out) < 0.0 { -n } else { n }
    }
}
