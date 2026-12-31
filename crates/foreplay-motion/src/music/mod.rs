// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! People who play music: piano, guitar and drums, from the notes alone.
//!
//! A [`Score`] is the only thing that goes in, from a MIDI file or written
//! down in code. The same notes make the sound, so what is seen is what is
//! heard. Which finger takes which key, which string and fret give a note and
//! which hand strikes which drum is worked out over the whole piece, by what
//! is easiest; nothing is a recorded or hand-made animation.
//!
//! ```
//! use foreplay_motion::music::{Musician, Note, Piano, Played, Score, Skill};
//! let note = |at, key| Note { at, long: 0.45, key, force: 0.6, hand: Some(1) };
//! let tune = Score::new(vec![note(1.0, 64), note(1.5, 67), note(2.0, 72)], 0.5);
//! let mut pianist = Musician::plain(Skill::Piano, &tune, 1.70);
//! let mut now = Played::default();
//! pianist.at(1.5, &mut now); // any moment, in any order
//! assert!(now.keys[67 - 21] > 0.9 * Piano::DIP); // G is down just now
//! ```
//!
//! Everything is seen from the player's seat: hips over the origin, facing
//! +Z, +X on their left, the floor at y = 0. Metres, seconds, radians.

pub mod fingers;
pub mod frets;
pub mod keys;
pub mod kit;
pub mod score;
pub mod tunes;

pub use fingers::{Bend, Finger, HandShape, Tip};
pub use frets::Guitar;
pub use keys::Piano;
pub use kit::{Drum, Kit, Piece, Stick};
pub use score::{Note, Score};

use crate::duo::Build;
use crate::give::Give;
use crate::limbs::{ANKLE, Aim, One, basis, ease};
use crate::skeleton::Globals;
use bevy_math::{Mat3, Quat, Vec3};
use frets::Frets;
use keys::Keys;
use kit::Strokes;
use std::f32::consts::TAU;

/// What somebody plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Skill {
    Piano,
    Guitar,
    Drums,
}

/// A hand and what its fingertips are to touch, all in the player's space.
#[derive(Clone, Copy, Debug)]
pub struct HandAt {
    pub wrist: Vec3,
    /// From the hand's own axes ([`fingers`]).
    pub turn: Quat,
    /// Thumb first.
    pub tips: [Option<Tip>; 5],
    /// How much each fingertip has to be there, 0 to 1. Below a half it
    /// only has a say in where the hand goes, not the last word.
    matters: [f32; 5],
    /// What stays in its place when the arm can't turn the hand quite as it
    /// should, in the hand's own axes.
    pivot: Vec3,
}

impl Default for HandAt {
    fn default() -> Self {
        Self { wrist: Vec3::ZERO, turn: Quat::IDENTITY, tips: [None; 5], matters: [0.0; 5], pivot: Vec3::ZERO }
    }
}

impl HandAt {
    /// How the fingers of `shape` bend for that, with the wrist where it
    /// really is.
    #[must_use]
    pub fn bends(&self, shape: &HandShape, wrist: Vec3, turn: Quat) -> [Bend; 5] {
        let back = turn.inverse();
        std::array::from_fn(|f| match self.tips[f] {
            Some(tip) => shape.reach(f, Tip { at: back * (tip.at - wrist), like: tip.like }),
            None => [0.0, 0.25, 0.35, 0.2],
        })
    }
}

/// One moment of playing.
#[derive(Clone, Debug, Default)]
pub struct Played {
    pub body: Globals,
    pub hands: [HandAt; 2],
    /// Sticks in the hands.
    pub sticks: [Option<Stick>; 2],
    /// How far each of the 88 keys is down, metres.
    pub keys: Vec<f32>,
    /// The guitar: the middle of its bridge, and its turn ([`Guitar`]).
    pub guitar: Option<(Vec3, Quat)>,
    /// Strings that sound, highest first: for how long, how hard, held at
    /// which fret.
    pub strings: [Option<(f32, f32, u8)>; 6],
    /// How far the pedals are down, 0..1, left and right foot.
    pub pedals: [f32; 2],
    /// How far each piece of the kit tips, as [`Drum::ALL`].
    pub sway: [f32; 9],
    pub look: Vec3,
    /// How loud it is about now, 0..1: for faces.
    pub loud: f32,
}

/// Fingers and hand ways given in the world to the turn from the hand's own
/// axes: `ahead` along the fingers, `back` out of its back.
#[must_use]
pub fn hand_turn(side: f32, ahead: Vec3, back: Vec3) -> Quat {
    let x = ahead.normalize() * side;
    let y = back.reject_from_normalized(x).normalize();
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

/// The mean of `f` about `t`, within about `wide` seconds.
fn smooth(t: f32, wide: f32, f: impl Fn(f32) -> Vec3) -> Vec3 {
    const N: i32 = 6;
    let (mut sum, mut all) = (Vec3::ZERO, 0.0);
    for i in -N..=N {
        let u = i as f32 / N as f32;
        let w = (1.0 - u * u).powi(2);
        sum += f(t + u * wide * 1.6) * w;
        all += w;
    }
    sum / all
}

/// Something that is known all through a piece, evened out over time, and
/// then read without any steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Track(Vec<Vec3>);

impl Track {
    const STEP: f32 = 0.02;

    /// `f` from 0 to `long` seconds, each moment the mean of what is within
    /// `wide` seconds or so.
    pub(crate) fn new(long: f32, wide: f32, f: impl Fn(f32) -> Vec3) -> Self {
        let n = (long / Self::STEP) as usize + 4;
        let raw: Vec<Vec3> = (0..n).map(|i| f(i as f32 * Self::STEP)).collect();
        let half = (wide * 1.6 / Self::STEP).max(1.0) as i32;
        let line = |i: usize| {
            let (mut sum, mut all) = (Vec3::ZERO, 0.0);
            for d in -half..=half {
                let u = d as f32 / (half + 1) as f32;
                let w = (1.0 - u * u).powi(2);
                sum += raw[(i as i32 + d).clamp(0, n as i32 - 1) as usize] * w;
                all += w;
            }
            sum / all
        };
        Self((0..n).map(line).collect())
    }

    pub(crate) fn at(&self, t: f32) -> Vec3 {
        let Some(last) = self.0.len().checked_sub(1) else { return Vec3::ZERO };
        let x = (t / Self::STEP).clamp(0.0, last as f32);
        let (i, u) = (x as i32, x.fract());
        let p = |d: i32| self.0[(i + d).clamp(0, last as i32) as usize];
        let v = 1.0 - u;
        // A cubic B-spline: even its speed has no steps.
        (p(-1) * (v * v * v) + p(0) * (3.0 * u * u * u - 6.0 * u * u + 4.0) + p(1) * (3.0 * v * v * v - 6.0 * v * v + 4.0) + p(2) * (u * u * u)) / 6.0
    }
}

#[derive(Clone, Debug)]
enum Part {
    Piano(Keys),
    Guitar(Box<Frets>, Vec3, Quat),
    Drums(Strokes),
}

/// How they sit.
#[derive(Clone, Copy, Debug)]
struct Sits {
    hips: Vec3,
    /// Bow, lean to the left, turn to the left.
    bend: Vec3,
    /// The head in the world: turned, bowed, leaning.
    head: Vec3,
    /// Balls of the feet, and how far each heel is off the floor (radians).
    toes: [Vec3; 2],
    heels: [f32; 2],
    /// The way the feet point out.
    out: [f32; 2],
    look: Vec3,
}

/// Somebody who plays a piece of music.
#[derive(Clone)]
pub struct Musician {
    one: One,
    shapes: [HandShape; 2],
    part: Part,
    seat: f32,
    /// Start and force of every note.
    notes: Vec<(f32, f32)>,
    pedal: Vec<[f32; 2]>,
    beat: f32,
    feels: Track,
    looks: Track,
    /// Soft waist, back and neck give, plus previous step for idempotent `at(t)`.
    give: Option<Give>,
    prev: Option<(f32, Option<Give>, f32)>,
}

/// Hip joints above the seat.
const SEAT: f32 = 0.095;
/// From the ankle to the ball of the foot, ahead.
const FOOT: f32 = 0.135;

impl Musician {
    /// Somebody of this height and average build.
    #[must_use]
    pub fn plain(skill: Skill, score: &Score, height: f32) -> Self {
        let size = height / 1.75;
        Self::new(skill, score, Build::plain(height), [1.0, -1.0].map(|s| HandShape::plain(s, size)))
    }

    /// `shapes` are their hands, from the wrist joints of `build` in its
    /// T-pose.
    #[must_use]
    pub fn new(skill: Skill, score: &Score, build: Build, shapes: [HandShape; 2]) -> Self {
        let k = build.size;
        let one = One { calm: true, ..One::new(build) };
        let sk = &one.build.sk;
        let give = Give::new(sk).map(|mut g| {
            // Seated players keep a light, natural upper-body give so hands stay planted.
            g.much = 0.45;
            g
        });
        // Upright on the seat, to know where shoulders and elbows are.
        let mut me = Self {
            part: Part::Drums(Strokes::new(Kit::new(k), &Score::default(), [Vec3::X * 0.2, Vec3::X * -0.2])),
            seat: 0.5 * k,
            shapes,
            notes: score.notes.iter().map(|n| (n.at, n.force)).collect(),
            pedal: score.pedal.clone(),
            beat: score.beat.max(0.2),
            one: one.clone(),
            feels: Track::default(),
            looks: Track::default(),
            give,
            prev: None,
        };
        let mut g = Globals::default();
        let upright = me.posture(skill, 0.0, &Played::default());
        me.sit(&upright, &mut g);
        let arms = one.joints.arms;
        let upper = sk.offsets[arms[0][2]].length();
        let shoulders = [0, 1].map(|h| g.pos[arms[h][1]]);
        // The seat is as high as elbows and keys, or knees and pedals, ask.
        match skill {
            Skill::Piano => {
                let piano = Piano { top: 0.725, front: 0.385 * k };
                let above = shoulders[0].y - upper - upright.hips.y;
                me.seat = (piano.top + 0.015 - above - SEAT * k).clamp(0.38, 0.62);
                me.part = Part::Piano(Keys::new(piano, score, me.shapes.clone(), shoulders.map(|s| s.x)));
            }
            Skill::Guitar => {
                me.seat = 0.455 * k;
                let mut s = me.posture(skill, 0.0, &Played::default());
                s.head = Vec3::ZERO;
                me.sit(&s, &mut g);
                // Its waist rests on the raised left thigh, its back against
                // the chest.
                let [thigh, knee, _] = one.joints.legs[0];
                let turn = Quat::from_rotation_y(-0.12) * Quat::from_rotation_z(0.50) * Quat::from_rotation_x(-0.03);
                let along = (g.pos[knee] - g.pos[thigh]).normalize();
                let up = Vec3::Y.reject_from_normalized(along).normalize();
                let on = g.pos[thigh].lerp(g.pos[knee], 0.90) + up * (0.130 * k);
                let waist = Vec3::new(0.150, -Guitar::body(0.150), 0.5 * (Guitar::FRONT + Guitar::BACK));
                me.part = Part::Guitar(Box::new(Frets::new(score, me.shapes.clone())), on - turn * waist, turn);
            }
            Skill::Drums => {
                me.seat = 0.505 * k;
                let elbows = [1.0, -1.0].map(|s| Vec3::new(0.27 * s, 0.0, -0.06) * k);
                me.part = Part::Drums(Strokes::new(Kit::new(k), score, elbows));
            }
        }
        let long = score.seconds() + 2.0;
        me.feels = Track::new(long, 0.6, |t| me.feel(t));
        me.looks = Track::new(long, 0.5, |t| me.look(t));
        me.practise();
        if let Some(g) = &mut me.give {
            g.reset();
        }
        me.prev = None;
        me
    }

    /// Plays every place where a hand stops, and moves the hand until the
    /// fingertips are where they should be, with the arm as it really lies.
    fn practise(&mut self) {
        let mut now = Played::default();
        for _ in 0..4 {
            for h in 0..2 {
                let stops = match &self.part {
                    Part::Piano(k) => k.stops(h),
                    Part::Guitar(f, ..) if h == 0 => f.stops(),
                    _ => vec![],
                };
                let by: Vec<Vec3> = stops
                    .iter()
                    .map(|t| {
                        self.at(*t, &mut now);
                        let (at, turn) = self.wrist(h, &now);
                        let hand = &now.hands[h];
                        let by = self.shapes[h].settle(at, turn, &hand.tips, &hand.matters) - at;
                        now.guitar.map_or(by, |g| g.1.inverse() * by)
                    })
                    .collect();
                match &mut self.part {
                    Part::Piano(k) => k.shift(h, &by),
                    Part::Guitar(f, ..) if h == 0 => f.shift(&by),
                    _ => {}
                }
            }
        }
    }

    #[must_use]
    pub fn skill(&self) -> Skill {
        match self.part {
            Part::Piano(_) => Skill::Piano,
            Part::Guitar(..) => Skill::Guitar,
            Part::Drums(_) => Skill::Drums,
        }
    }

    /// The top of the stool or bench: under the hips, so high.
    #[must_use]
    pub fn seat(&self) -> f32 {
        self.seat
    }

    /// The keyboard in front of a pianist.
    #[must_use]
    pub fn piano(&self) -> Option<Piano> {
        match &self.part {
            Part::Piano(k) => Some(k.piano),
            _ => None,
        }
    }

    /// The drums round a drummer.
    #[must_use]
    pub fn kit(&self) -> Option<&Kit> {
        match &self.part {
            Part::Drums(d) => Some(&d.kit),
            _ => None,
        }
    }

    /// Where a guitarist's raised foot stands.
    #[must_use]
    pub fn footstool(&self) -> Option<Vec3> {
        matches!(self.part, Part::Guitar(..)).then(|| self.posture(Skill::Guitar, 0.0, &Played::default()).toes[0] - Vec3::Z * (0.05 * self.one.build.size))
    }

    /// Their hands, thumb first.
    #[must_use]
    pub fn shapes(&self) -> &[HandShape; 2] {
        &self.shapes
    }

    /// When, which note, and by what: "right 3", "2nd string, fret 5, finger
    /// 4", "left". For those who want to learn it, and for tests.
    #[must_use]
    pub fn fingering(&self) -> Vec<(f32, String)> {
        let side = |h: usize| ["left", "right"][h];
        match &self.part {
            Part::Piano(k) => k.fingering().into_iter().map(|(t, key, h, f)| (t, format!("{key}: {} {f}", side(h)))).collect(),
            Part::Guitar(f, ..) => f
                .fingering()
                .into_iter()
                .map(|(t, key, s, fret, f)| (t, format!("{key}: string {} fret {fret} finger {f}", s + 1)))
                .collect(),
            Part::Drums(d) => d.hits().into_iter().map(|(t, h, drum)| (t, format!("{drum:?}: {}", side(h)))).collect(),
        }
    }

    /// The body, hands and instrument at `t` seconds.
    pub fn at(&mut self, t: f32, out: &mut Played) {
        let valid_t = t.is_finite();
        let t = if valid_t { t } else { 0.0 };
        out.sticks = [None; 2];
        out.guitar = None;
        out.loud = self.feels.at(t).x;
        out.look = self.looks.at(t);
        let s = self.posture(self.skill(), t, out);
        self.sit(&s, &mut out.body);
        let dt = if !valid_t {
            if let Some(g) = &mut self.give {
                g.reset();
            }
            self.prev = None;
            0.0
        } else {
            match &self.prev {
                Some((was, snapshot, prev_dt)) if t == *was => {
                    self.give = snapshot.clone();
                    *prev_dt
                }
                Some((was, _, _)) if t > *was && t - *was <= 0.25 => {
                    let d = t - *was;
                    self.prev = Some((t, self.give.clone(), d));
                    d
                }
                _ => {
                    if let Some(g) = &mut self.give {
                        g.reset();
                    }
                    self.prev = Some((t, self.give.clone(), 0.0));
                    0.0
                }
            }
        };
        if let Some(give) = &mut self.give {
            give.rides(dt, &self.one, &mut out.body);
        }
        out.pedals = [0.0, self.sustain(t)];
        let mut poles = [1.0, -1.0].map(|s| Vec3::new(0.55 * s, -1.0, -0.25));
        match &self.part {
            Part::Piano(keys) => {
                keys.down(t, &mut out.keys);
                for h in 0..2 {
                    out.hands[h] = keys.hand(h, t).unwrap_or_else(|| self.lap(h, &out.body));
                }
            }
            Part::Guitar(frets, at, turn) => {
                // It goes along with the chest, a little.
                let sway = Quat::from_rotation_y(0.5 * s.bend.z) * Quat::from_rotation_z(-0.5 * s.bend.y);
                let (at, turn) = (*at, sway * *turn);
                for h in 0..2 {
                    let mut hand = frets.hand(h, t);
                    hand.wrist = at + turn * hand.wrist;
                    hand.turn = turn * hand.turn;
                    for tip in hand.tips.iter_mut().flatten() {
                        tip.at = at + turn * tip.at;
                    }
                    out.hands[h] = hand;
                }
                out.guitar = Some((at, turn));
                out.strings = frets.swing(t);
                poles = [Vec3::new(0.45, -1.0, -0.20), Vec3::new(-1.0, -0.45, -0.35)];
            }
            Part::Drums(drums) => {
                for h in 0..2 {
                    let stick = drums.stick(h, t);
                    out.hands[h] = self.holds(h, &stick);
                    out.sticks[h] = Some(stick);
                }
                out.pedals = drums.pedals(t);
                out.sway = drums.sway(t);
                // The right arm is over the left one to reach the hat: its
                // elbow goes out for that.
                poles = [Vec3::new(0.90, -0.80, -0.60), Vec3::new(-1.15, -0.68, -0.40)];
            }
        }
        for h in 0..2 {
            // An arm can't turn a hand every way. The way it does turn it,
            // the wrist goes where the fingers still are where they should.
            let HandAt { wrist, turn, pivot, .. } = out.hands[h];
            for _ in 0..4 {
                let hand = out.hands[h];
                let aim = Aim { wrist: hand.wrist, turn: turn * self.shapes[h].own.inverse(), pole: poles[h], palm: 0.0 };
                self.one.arm(h, aim, &mut out.body);
                let real = self.wrist(h, out).1;
                let to = wrist + turn * pivot - real * pivot;
                // As often every time: each round takes the shoulder along a
                // little more, so one fewer would be a twitch of the elbow.
                (out.hands[h].wrist, out.hands[h].turn) = (to, real);
            }
        }
    }

    /// Where a hand really is in `now`, and the turn from its own axes.
    #[must_use]
    pub fn wrist(&self, hand: usize, now: &Played) -> (Vec3, Quat) {
        let j = self.one.joints.arms[hand][3];
        (now.body.pos[j], now.body.rot[j] * self.shapes[hand].own)
    }

    /// Where the fingertips are in `now`.
    #[must_use]
    pub fn fingertips(&self, hand: usize, now: &Played) -> [Vec3; 5] {
        let (wrist, turn) = self.wrist(hand, now);
        let shape = &self.shapes[hand];
        let bends = now.hands[hand].bends(shape, wrist, turn);
        std::array::from_fn(|f| wrist + turn * shape.pad(f, bends[f]))
    }

    /// A hand with nothing to do lies on the thigh.
    fn lap(&self, hand: usize, g: &Globals) -> HandAt {
        let s = self.shapes[hand].side;
        let [thigh, knee, _] = self.one.joints.legs[hand];
        let along = (g.pos[knee] - g.pos[thigh]).normalize();
        let up = Vec3::Y.reject_from_normalized(along).normalize();
        let turn = hand_turn(s, along - Vec3::X * 0.25 * s, up);
        let at = g.pos[thigh].lerp(g.pos[knee], 0.66) + up * 0.09;
        let tips = std::array::from_fn(|f| {
            let like = [[0.2, 0.0, 0.1, 0.1], [0.0, 0.15, 0.2, 0.1]][f.min(1)];
            Some(Tip { at: at + turn * (self.shapes[hand].pad(f, like) - self.shapes[hand].fingers[2].joints[0]), like })
        });
        HandAt { wrist: at - turn * self.shapes[hand].fingers[2].joints[0], turn, tips, matters: [0.0; 5], pivot: self.shapes[hand].fingers[2].joints[0] }
    }

    /// A drummer's hand on a stick: thumb and first finger hold it, the
    /// others lie round it, its end lies in the heel of the hand.
    fn holds(&self, hand: usize, stick: &Stick) -> HandAt {
        let shape = &self.shapes[hand];
        let (s, k) = (shape.side, self.one.build.size);
        let first = &shape.fingers[1];
        let r = Stick::RADIUS;
        // In the hand's own axes: a point under the first finger, and one
        // under the heel of the hand.
        let front = first.joints[0].lerp(first.joints[1], 0.55) + Vec3::new(0.0, -0.030, -0.002) * k;
        let heel = Vec3::new(0.022 * s, -0.030, -0.010) * k;
        let own = (front - heel).normalize();
        let way = (stick.tip - stick.grip).normalize();
        let square = |a: Vec3, b: Vec3| b.reject_from_normalized(a).normalize();
        // Palms down, turned to each other a little.
        let back = Vec3::new(0.42 * s, 1.0, 0.0);
        let turn = basis(own, square(own, Vec3::Y), way, square(way, back));
        let wrist = stick.grip - turn * front;
        let on = |share: f32| front + own * share * k;
        let tips = std::array::from_fn(|f| {
            // Round the stick from below; the thumb from its side.
            let (at, like) = match f {
                0 => (on(0.004) + Vec3::new(0.0, 0.002, r + 0.001), [0.25, 0.10, 0.15, 0.35]),
                1 => (on(0.002) + Vec3::new(0.0, -r, -0.004), [0.0, 0.55, 1.05, 0.55]),
                2 => (on(-0.018) + Vec3::new(0.0, -r, -0.003), [0.0, 0.70, 1.15, 0.60]),
                3 => (on(-0.036) + Vec3::new(0.0, -r, -0.002), [0.0, 0.80, 1.25, 0.65]),
                _ => (on(-0.050) + Vec3::new(0.0, -r - 0.002, 0.0), [0.0, 0.85, 1.25, 0.65]),
            };
            Some(Tip { at: wrist + turn * at, like })
        });
        HandAt { wrist, turn, tips, matters: [0.0; 5], pivot: front }
    }

    /// The sustain pedal: up just as the harmony changes, down again.
    fn sustain(&self, t: f32) -> f32 {
        self.pedal.iter().map(|[a, b]| ease((t - a) / 0.09) * (1.0 - ease((t - b + 0.02) / 0.08))).fold(0.0, f32::max)
    }

    /// How loud it is about `t`, and whether there is a beat to nod to.
    fn feel(&self, t: f32) -> Vec3 {
        let n = self.notes.partition_point(|n| n.0 < t - 1.0);
        let (mut sum, mut all, mut near) = (0.0, 0.25, f32::MAX);
        for (at, force) in self.notes[n..].iter().take_while(|n| n.0 < t + 1.0) {
            let w = (1.0 - (at - t).abs()).powi(2);
            sum += w * force;
            all += w;
            near = near.min((at - t).abs());
        }
        Vec3::new(sum / all, f32::from(near < 1.5 * self.beat), 0.0)
    }

    /// The eyes follow what is hard: a leap of the hand, the next drum.
    fn look(&self, t: f32) -> Vec3 {
        match &self.part {
            Part::Piano(k) => {
                let (mut sum, mut all) = (Vec3::new(0.0, k.piano.top, k.piano.front + 0.10) * 0.02, 0.02);
                for (at, far) in (0..2).filter_map(|h| k.busy(h, t + 0.25)) {
                    let w = 0.01 + far * far;
                    sum += at.with_z(k.piano.front + 0.06) * w;
                    all += w;
                }
                sum / all
            }
            Part::Guitar(f, at, turn) => at + *turn * f.busy(t + 0.3).0,
            Part::Drums(d) => d.busy(t + 0.10).lerp(Vec3::new(0.0, 1.0, 1.2), 0.35),
        }
    }

    /// Nods with the beat, 1 at its lowest, just on it.
    fn nod(&self, t: f32, beats: f32) -> f32 {
        let from = self.notes.first().map_or(0.0, |n| n.0);
        let u = (t - from) / (self.beat * beats);
        let on = self.feels.at(t).y;
        on * (0.5 + 0.5 * (u * TAU).cos()).powf(1.6)
    }

    fn posture(&self, skill: Skill, t: f32, now: &Played) -> Sits {
        let k = self.one.build.size;
        let breath = (t * TAU / 4.1).sin();
        let bar = t * TAU / (self.beat * 8.0);
        let mut s = Sits {
            hips: Vec3::new(0.0, self.seat + SEAT * k, 0.0),
            bend: Vec3::new(0.05 - 0.006 * breath, 0.0, 0.0),
            head: Vec3::ZERO,
            toes: [0.13, -0.13].map(|x| Vec3::new(x, 0.0, 0.44) * k),
            heels: [0.0; 2],
            out: [0.16, -0.16],
            look: now.look,
        };
        let look = now.look;
        match skill {
            Skill::Piano => {
                let over = (0.5 * (look.x)).clamp(-0.22, 0.22);
                s.bend += Vec3::new(0.10 + 0.13 * now.loud + 0.025 * bar.sin(), 0.45 * over + 0.025 * (0.5 * bar).sin(), 0.30 * over);
                s.toes = [Vec3::new(0.13 * k, 0.0, 0.40 * k), Vec3::new(-0.075 * k, 0.030 - 0.022 * now.pedals[1], 0.52 * k)];
                s.toes[1].y = 0.030 - 0.022 * self.sustain(t);
                s.out = [0.14, -0.10];
                s.head.y = 0.03 * self.nod(t, 2.0);
            }
            Skill::Guitar => {
                s.bend += Vec3::new(0.08 + 0.03 * now.loud + 0.015 * bar.sin(), -0.02 + 0.018 * (0.5 * bar).sin(), 0.02 + 0.015 * (0.5 * bar + 0.6).sin());
                // The left foot on a footstool, the right knee well to the
                // side: the guitar goes between them.
                s.toes = [Vec3::new(0.115 * k, 0.145, 0.46 * k), Vec3::new(-0.46 * k, 0.0, 0.26 * k)];
                s.out = [0.05, -0.80];
                s.heels[1] = 0.10 * (1.0 - self.nod(t, 1.0)) * now.loud.min(1.0);
                s.head.y = 0.02 * self.nod(t, 2.0);
            }
            Skill::Drums => {
                let nod = self.nod(t, 1.0);
                s.bend += Vec3::new(0.05 + 0.03 * nod, 0.10 * (0.3 * look.x), (0.55 * look.x).clamp(-0.30, 0.30));
                s.head.y = (0.05 + 0.10 * now.loud) * nod;
                s.head.z = 0.04 * bar.sin();
                if let Part::Drums(d) = &self.part {
                    let (down, up) = (d.pedals(t), d.heels(t));
                    s.toes = [0, 1].map(|f| d.kit.pedals[f] + Vec3::Y * (0.028 * (1.0 - down[f]) + 0.010 * up[f]) * k);
                    // Heels off the plates; the leg lifts for each stamp.
                    s.heels = [0.20 + 0.16 * up[0] + 0.05 * nod, 0.34 + 0.20 * up[1] - 0.06 * down[1]];
                }
                s.out = [0.42, -0.20];
            }
        }
        s
    }

    /// Trunk, legs and head; arms hang as in the T-pose.
    fn sit(&self, s: &Sits, g: &mut Globals) {
        let (b, j, k) = (&self.one.build, &self.one.joints, self.one.build.size);
        let mut rot = vec![Quat::IDENTITY; b.sk.names.len()];
        for (i, share) in j.trunk.into_iter().zip([0.34, 0.20, 0.22, 0.24]) {
            let v = s.bend * share;
            rot[i] = Quat::from_rotation_y(v.z) * Quat::from_rotation_z(-v.y) * Quat::from_rotation_x(v.x);
        }
        b.sk.fk(s.hips, &rot, g);
        for (f, leg) in j.legs.iter().enumerate() {
            let out = Quat::from_rotation_y(s.out[f]);
            let foot = out * Quat::from_rotation_x(s.heels[f]);
            let ankle = s.toes[f] - foot * Vec3::new(0.0, -ANKLE * k, FOOT * k);
            self.one.limb(*leg, ankle, out * Vec3::new(0.0, 0.6, 1.0), Vec3::NEG_Y, Vec3::Z, g);
            self.one.set(leg[2], foot, g);
        }
        let to = (s.look - self.one.eyes(g)).normalize_or(Vec3::Z);
        // The eyes do some of it.
        let side = 0.75 * to.x.atan2(to.z).clamp(-1.1, 1.1) + s.head.x;
        let down = 0.62 * (-to.y.asin()).clamp(-0.6, 1.0) + s.head.y;
        let want = Quat::from_rotation_y(side) * Quat::from_rotation_z(-s.head.z) * Quat::from_rotation_x(down);
        for (i, share) in j.neck.into_iter().zip([0.35, 0.5, 1.0]) {
            let q = want * g.rot[i].inverse();
            self.one.rules.spin(g, i, Quat::IDENTITY.slerp(q, share));
        }
    }
}

#[cfg(test)]
mod tests;
