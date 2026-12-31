// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Feet that walk on the ground somebody believes is there, and meet the one
//! that is.
//!
//! [`Reflex`] sits between a [`Matcher`] and the body. Whoever looks where
//! they go lifts each foot over what is in its way and sets it down whole on
//! one side of an edge. Whoever doesn't ([`Wits`]) swings it as if the ground
//! went on, and if it does not, the toe really runs into the curb or the foot
//! comes down on air. Nothing is played: [`crate::runout::Runout`] saves the
//! body from the pose, speed and moment of the step it is in, over the ground
//! there is, and hands it back to the matcher in stride.
//!
//! No dice are thrown in the open: the same person with the same steps misses
//! the same curb.

use crate::body::{heel_turn, heel_up};
use crate::crutches::{Arms, Crutch, Crutches};
use crate::fall::{self, Fall, Stumbled};
use crate::feeling::Feels;
use crate::ik::{SOLE, two_bone};
use crate::mood::Carriage;
use crate::runout::{Runout, Trip};
use crate::runtime::{Matcher, Output};
use crate::skeleton::{Globals, Skeleton, yaw_quat};
use bevy_math::{Quat, Vec3};
use std::f32::consts::PI;

/// How much somebody has their mind on their feet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wits {
    /// 1 sees every edge in time, 0 none: on the phone, in a talk, in tears.
    pub attention: f32,
    /// 0 fresh, 1 worn out: feet lift less and the saving step comes late.
    pub tired: f32,
}

impl Default for Wits {
    fn default() -> Self {
        Self { attention: 1.0, tired: 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The sole brushed over something low.
    Scuffed,
    /// The toe ran into something and stopped.
    Caught,
    /// The ground was deeper than meant.
    Dropped,
}

/// It happened: once, in the frame it does. Body, face and voice answer the
/// same one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Startle {
    pub kind: Kind,
    /// How far it throws them, 0..1.
    pub strength: f32,
    /// 0 = left.
    pub foot: usize,
    /// How hard the toes hit, 0..1.
    pub stubbed: f32,
    /// What it happened on.
    pub at: Vec3,
}

impl Startle {
    /// Where to look back at it, for [`crate::feeling::Heart::caught`]:
    /// degrees down and to the left of straight ahead, from eyes `eyes` high
    /// over `pos` (`m`), going on at `velocity` until they glance.
    #[must_use]
    pub fn toward(&self, pos: Vec3, yaw: f32, velocity: Vec3, eyes: f32) -> [f32; 2] {
        let then = pos + velocity.with_y(0.0) * 1.3;
        let to = yaw_quat(yaw).inverse() * (self.at - then).with_y(0.0);
        let down = (pos.y + eyes - self.at.y).atan2(to.length());
        [down.to_degrees(), to.x.atan2(to.z).to_degrees()]
    }
}

/// Hip to ankle with the knee folded as far as it goes in a sprint, about 125
/// degrees, as a share of the leg.
const TUCKED: f32 = 0.46;
/// Toes in front of the ankle and heel behind it (`m`, body of 1.75 m).
const TOES: f32 = 0.19;
const HEEL: f32 = 0.055;
/// A rise this high (`m`) within [`REACH`] is an edge, not a slope.
const EDGE: f32 = 0.014;
const REACH: f32 = 0.03;
/// Least height of swinging toes over the ground they expect (`m`): people
/// clear it by one to two centimetres.
const BRUSH: f32 = 0.012;
/// Room left between toes and what they are lifted over (`m`).
const ROOM: f32 = 0.045;

/// Ground of height `h` under `p` as somebody walking at `at` takes it (`m`):
/// higher than a knee is a wall, which nobody steps on or trips over, and
/// further down than a tall step is for falling, not for reaching. Further off
/// there may be more of either: hills.
#[must_use]
pub fn within_reach(at: Vec3, p: Vec3, h: f32) -> f32 {
    let most = 0.45 + 0.6 * (p - at).with_y(0.0).length();
    if h - at.y > most { at.y } else { h.max(at.y - most) }
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn chance(seed: u64, k: u64) -> f32 {
    let mut z = seed.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1_u64 << 24) as f32
}

/// One foot on its way over the ground.
#[derive(Clone, Copy, Debug, Default)]
struct Tread {
    up: bool,
    /// Ground it stands on, or that it thinks is below it.
    level: f32,
    /// The same without what tired legs leave out.
    base: f32,
    from: f32,
    to: f32,
    /// Extra lift over what is in the way, and what tired legs leave out.
    lift: f32,
    sag: f32,
    /// Set down beside where the motion has it, to stand whole on one side.
    shift: Vec3,
    shifts: [Vec3; 2],
    /// Along the slope (`rad`, toes up).
    pitch: f32,
    t: f32,
    share: f32,
    seen: bool,
    /// Over an edge, not along a slope.
    edge: bool,
    /// Where it left the ground.
    start: Vec3,
}

impl Tread {
    /// How much of the way up or down is done after `share` of the swing:
    /// before an edge upwards, after one downwards.
    fn climb(&self, share: f32) -> f32 {
        if self.to > self.from { smooth(share * 1.9) } else { smooth(share * 1.6 - 0.6) }
    }
}

/// What hurts, left and right, from 0 to 1. Each place is spared in its own way: nobody leans
/// over a sore ankle as they do over a sore hip, and a cracked rib is held with the other hand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aches {
    /// Hip and thigh: the trunk comes over that leg.
    pub hip: [f32; 2],
    /// The knee stays bent, and the body goes down on it.
    pub knee: [f32; 2],
    /// Ankle and foot: set down flat, and no push from the toes.
    pub foot: [f32; 2],
    /// Upper arm and shoulder: the forearm lies on the belly, as in a sling.
    pub shoulder: [f32; 2],
    /// Wrist, hand and fingers: held up before the chest.
    pub hand: [f32; 2],
    /// Pressed by the hand of the other side, and the trunk bends over them.
    pub ribs: [f32; 2],
    /// Walks bent forward and stiff.
    pub back: f32,
}

impl Aches {
    /// How much each leg hurts to stand on.
    #[must_use]
    pub fn legs(&self) -> [f32; 2] {
        [0, 1].map(|k| self.hip[k].max(self.knee[k]).max(self.foot[k]).clamp(0.0, 1.0))
    }

    #[must_use]
    pub fn arms(&self) -> [f32; 2] {
        [0, 1].map(|k| self.shoulder[k].max(self.hand[k]).clamp(0.0, 1.0))
    }

    /// Their usual walking speed, times this. GUESS.
    #[must_use]
    pub fn pace(&self) -> f32 {
        let [l, r] = self.legs();
        let trunk = self.back.max(self.ribs[0]).max(self.ribs[1]).clamp(0.0, 1.0);
        (1.0 - 0.45 * l.max(r)) * (1.0 - 0.25 * trunk)
    }
}

/// Sparing a leg that hurts. Whoever has to stand on it lets the knee give a little and brings
/// the trunk over it, so that the hip has less to hold, and both go back once the good leg
/// carries. The feet stay where the steps put them.
///
/// What makes a limp a limp is that its steps are uneven. Measured on somebody who acts a hurt leg
/// (CMU motion capture, take 91_24, against their usual walk, 91_02): alone on the hurt one for
/// 0.39 s and on the good one for 0.80, steps of 0.34 and 0.54 m. In people who really hurt:
///
/// * A sprained ankle takes shorter steps and stands alone on that foot for less long
///   ([Punt and others 2015](https://doi.org/10.1016/j.pmrj.2014.06.014)), and leaves the ground
///   with less push and with the hip less far back
///   ([Doherty and others 2015](https://doi.org/10.1016/j.jelekin.2014.09.004)): so it is the good
///   foot that does not get far ahead.
/// * With a worn hip the trunk leans forward and over that side
///   ([Allison and others 2018](https://doi.org/10.1016/j.gaitpost.2018.02.011)).
/// * A knee that hurts is kept from bending: 40 degrees in the swing of a leg that is dragged along
///   (take 91_25) where the good one bends 71. The hip on that side comes up and the leg goes round.
///
/// GUESS: how much of that a pain of a given size does, how far the trunk leans, how high the hip
/// comes and how far the toes turn out.
#[derive(Clone, Copy, Debug, Default)]
struct Limp {
    /// Hips lower than usual (m), and trunk to the right (`rad`).
    sinks: f32,
    leans: f32,
    /// Trunk forward, `rad`.
    stoops: f32,
    /// How much faster than usual this moment goes by.
    hurries: f32,
    /// The left hip higher than the right one, `rad`.
    hikes: f32,
}

impl Limp {
    /// Hips lower on the worst leg, metres.
    const SINKS: f32 = 0.035;
    /// Trunk over it, `rad` (10 degrees).
    const LEANS: f32 = 0.175;
    /// Trunk forward with a bad back, `rad` (15 degrees).
    const STOOPS: f32 = 0.26;
    /// Trunk forward with a bad hip.
    const HIP_STOOPS: f32 = 0.10;
    /// Seconds in which the body goes over and comes back.
    const EASES: f32 = 0.09;
    /// The pain that was measured.
    const HURT: f32 = 0.85;
    /// The time alone on the hurt leg and on the good one, against that of somebody who is well and
    /// walks as slowly (0.6 s, take 91_36).
    const ALONE: [f32; 2] = [0.65, 1.33];
    /// A foot comes down this much nearer (m): 0.34 and 0.54 m are 0.10 off the middle.
    const NEARER: f32 = 0.10;
    /// A sore knee bends no further than this in the swing, and a good one goes as far as it goes.
    const STIFF: f32 = 0.6;
    /// The hip over a stiff leg comes up, `rad` (5 degrees), and the leg goes round at most so far (m).
    const HIKES: f32 = 0.09;
    const ROUND: f32 = 0.11;
    /// Toes out on a sore foot, `rad` (10 degrees).
    const OUT: f32 = 0.17;

    /// How much more leg `k` hurts than the other one, 1 for what was measured. Who is sore on both
    /// walks evenly.
    fn uneven(a: &Aches, k: usize) -> f32 {
        ((a.legs()[k] - a.legs()[1 - k]) / Self::HURT).clamp(0.0, 1.0)
    }

    /// How fast the steps play now: over the sore leg in a hurry, and on the good one they take
    /// their time.
    fn paces(&mut self, a: &Aches, on: [bool; 2], speed: f32, dt: f32) -> f32 {
        let alone = (0..2).find(|k| on[*k] && !on[1 - *k]);
        let to = alone.map_or(0.0, |k| {
            let (sore, good) = (Self::uneven(a, k), Self::uneven(a, 1 - k));
            sore * (1.0 / Self::ALONE[0] - 1.0) + good * (1.0 / Self::ALONE[1] - 1.0)
        });
        self.hurries += (to * smooth(speed / 0.4) - self.hurries) * (1.0 - (-dt / 0.05).exp());
        // Nothing left of it: exactly the steps as they are.
        if self.hurries.abs() < 1e-3 { 1.0 } else { 1.0 + self.hurries }
    }

    /// How much nearer foot `k` comes down than usual (m): a leg with a sore knee is not trusted far
    /// ahead, and past a sore foot or hip the good one does not get far.
    fn nearer(a: &Aches, k: usize, speed: f32) -> f32 {
        let other = 1 - k;
        let own = Self::uneven(a, k) * a.knee[k] / a.legs()[k].max(1e-3);
        let past = Self::uneven(a, other) * a.hip[other].max(a.foot[other]) / a.legs()[other].max(1e-3);
        // The good foot is in no hurry and makes up for a part of it.
        Self::NEARER * (own - 1.4 * past).abs().min(1.4) * smooth(speed / 0.6) * f32::from(own > 0.0 || past > 0.0)
    }

    fn step(&mut self, a: &Aches, up: [bool; 2], dt: f32) {
        // On both feet the good one takes the weight.
        let on = |k: usize, x: f32| if up[1 - k] && !up[k] { x.clamp(0.0, 1.0) } else { 0.0 };
        let ease = 1.0 - (-dt / Self::EASES).exp();
        let sinks: f32 = (0..2).map(|k| on(k, a.legs()[k]) + 0.5 * on(k, a.knee[k])).sum();
        // The further down it hurts, the less the trunk can do for it.
        let over = |k: usize| on(k, a.hip[k].max(0.45 * a.knee[k]).max(0.3 * a.foot[k]));
        // Over a rib that hurts they stay bent.
        let ribs = 0.5 * (a.ribs[1] - a.ribs[0]).clamp(-1.0, 1.0);
        self.sinks += (Self::SINKS * sinks - self.sinks) * ease;
        self.leans += (Self::LEANS * (over(1) - over(0) + ribs) - self.leans) * ease;
        let slow = 1.0 - (-dt / 0.6).exp();
        let stoop = a.back.max(0.5 * a.ribs[0].max(a.ribs[1])).clamp(0.0, 1.0);
        let stoop = (Self::STOOPS * stoop).max(Self::HIP_STOOPS * a.hip[0].max(a.hip[1]).clamp(0.0, 1.0));
        self.stoops += (stoop - self.stoops) * slow;
        // Up on the side of the stiff knee while that leg swings.
        let swings = |k: usize| if up[k] && !up[1 - k] { a.knee[k].clamp(0.0, 1.0) } else { 0.0 };
        self.hikes += (Self::HIKES * (swings(0) - swings(1)) - self.hikes) * ease;
    }

    fn lean(&self, sk: &Skeleton, g: &mut Globals, ahead: Vec3) {
        let mut turn = |names: &[&str], share: f32| {
            if let Some(j) = sk.find(names) {
                crate::mood::swing(sk, g, j, Quat::from_axis_angle(ahead, share * self.leans) * Quat::from_axis_angle(Vec3::Y.cross(ahead), share * self.stoops));
            }
        };
        turn(&["Spine1"], 0.5);
        turn(&["Chest"], 0.5);
        // The eyes stay level, nearly.
        turn(&["Neck1"], -0.7);
    }
}

/// What the arms do about it: a sore one is held where a sling would have it, a sore hand before
/// the chest, and the arm of the other side goes to a rib that hurts. So it does not swing with
/// the steps. GUESS: just where, and how soon.
#[derive(Clone, Copy, Debug, Default)]
struct Cradle {
    /// How far each arm is in each of [`Self::PLACES`], 0 to 1.
    held: [[f32; 3]; 2],
}

impl Cradle {
    /// The wrist from the shoulder joint: up in upper arms, then ahead, to the other side and up
    /// in forearms. The upper arm hangs, and the forearm goes round the side of the trunk and
    /// not through it.
    const PLACES: [[f32; 4]; 3] = [[-0.86, 0.82, 0.42, 0.0], [-0.84, 0.74, 0.40, 0.42], [-0.86, 0.68, 0.70, 0.16]];
    /// Seconds in which an arm comes up, or is let go.
    const EASES: f32 = 0.5;
    /// From this pain on the arm is held all the time.
    const HELD: f32 = 0.35;

    fn step(&mut self, a: &Aches, dt: f32) {
        let ease = 1.0 - (-dt / Self::EASES).exp();
        for k in 0..2 {
            let [arm, hand] = [a.shoulder[k], a.hand[k]].map(|x| smooth(x / Self::HELD));
            let hand = hand * (1.0 - arm);
            // An arm that hurts itself helps nobody.
            let ribs = smooth(a.ribs[1 - k] / Self::HELD) * (1.0 - arm) * (1.0 - hand);
            for (held, to) in self.held[k].iter_mut().zip([arm, hand, ribs]) {
                *held += (to - *held) * ease;
            }
        }
    }

    /// The joints of an arm, where the wrist is in this place, and which way the elbow goes.
    fn wrist(sk: &Skeleton, g: &Globals, k: usize, place: [f32; 4]) -> Option<([usize; 3], Vec3, Vec3)> {
        let side = ["Left", "Right"][k];
        let [arm, fore, hand] = ["Arm", "ForeArm", "Hand"].map(|j| sk.find(&[&format!("{side}{j}")]));
        let (arm, fore, hand, chest) = (arm?, fore?, hand?, sk.find(&["Chest"])?);
        let turn = g.rot[chest];
        // Left is +x.
        let out = turn * Vec3::X * if k == 0 { 1.0 } else { -1.0 };
        let (up, ahead) = (turn * Vec3::Y, turn * Vec3::Z);
        let (upper, lower) = (sk.offsets[fore].length(), sk.offsets[hand].length());
        let wrist = g.pos[arm] + up * (upper * place[0] + lower * place[3]) + ahead * lower * place[1] - out * lower * place[2];
        Some(([arm, fore, hand], wrist, out * 0.9 - up * 0.3 - ahead * 0.35))
    }

    fn hold(&self, sk: &Skeleton, g: &mut Globals) {
        for k in 0..2 {
            let much: f32 = self.held[k].iter().sum();
            if much < 1e-3 {
                continue;
            }
            let mut to = [0.0; 4];
            for (place, w) in Self::PLACES.iter().zip(self.held[k]) {
                for (t, p) in to.iter_mut().zip(place) {
                    *t += p * w / much;
                }
            }
            let Some(([arm, fore, hand], wrist, pole)) = Self::wrist(sk, g, k, to) else { continue };
            let mut there = g.clone();
            crate::ik::limb(sk, &mut there, [arm, fore, hand], wrist, pole);
            for j in [arm, fore] {
                // The shorter way round.
                let by = there.rot[j] * g.rot[j].inverse();
                let by = if by.w < 0.0 { -by } else { by };
                crate::mood::swing(sk, g, j, Quat::IDENTITY.slerp(by, much.min(1.0)));
            }
        }
    }
}

/// Where a sling has the wrist of the left (0) or right arm on this body, and which way its elbow goes.
pub(crate) fn in_a_sling(sk: &Skeleton, g: &Globals, arm: usize) -> Option<(Vec3, Vec3)> {
    Cradle::wrist(sk, g, arm, Cradle::PLACES[0]).map(|(_, wrist, pole)| (wrist, pole))
}

/// The reactions of one walking body. Lengths are those of the matcher's
/// skeleton.
#[derive(Clone, Debug)]
pub struct Reflex {
    pub wits: Wits,
    /// What shows in how they carry themselves ([`crate::mood`]).
    pub mood: Feels,
    carriage: Carriage,
    /// What hurts. They limp and hold it. Their pace is up to the caller: [`Aches::pace`].
    pub aches: Aches,
    limp: Limp,
    cradle: Cradle,
    crutches: Option<Crutches>,
    stance: Option<[Crutch; 2]>,
    /// Onto crutches or off them: the body it was, seen from its own place, and since when.
    was: Option<(Globals, Vec3, f32, f32)>,
    seed: u64,
    steps: u64,
    flat: Output,
    feet: [Tread; 2],
    /// Ground the body rides over, and how fast that rises.
    level: f32,
    rising: f32,
    /// The last edge that was looked at, or missed.
    edge: Option<(Vec3, bool)>,
    run: Option<Runout>,
    /// They may end up on the ground ([`crate::fall`]). The game then has to
    /// wait for them: see [`Self::lies`].
    pub may_fall: bool,
    fall: Option<Fall>,
    startle: Option<Startle>,
    shown: Globals,
    feels: Feels,
    since: f32,
    fresh: bool,
}

struct Around<'a> {
    ground: &'a dyn Fn(Vec3) -> f32,
    from: f32,
}

impl Around<'_> {
    fn at(&self, p: Vec3) -> f32 {
        (self.ground)(p.with_y(self.from))
    }

    /// The ground a flat foot finds with its ankle over `p`: height below the
    /// ankle and slope. Over an edge it is the higher side that carries.
    fn footing(&self, p: Vec3, ahead: Vec3) -> (f32, f32) {
        let (heel, ball) = (self.at(p - ahead * HEEL), self.at(p + ahead * 0.13));
        let steep = (ball - heel) / (0.13 + HEEL);
        if steep.abs() > 0.6 {
            return (heel.max(ball), 0.0);
        }
        (heel + steep * HEEL, steep.atan())
    }

    /// Is there an edge under a foot with its ankle over `p`?
    fn broken(&self, p: Vec3, ahead: Vec3) -> bool {
        let n = 8;
        let h: Vec<f32> = (0..=n).map(|i| self.at(p + ahead * (-HEEL + (TOES + HEEL) * i as f32 / n as f32))).collect();
        h.windows(2).any(|w| (w[1] - w[0]).abs() > 0.03)
    }
}

impl Reflex {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            wits: Wits::default(),
            mood: [0.0; 7],
            carriage: Carriage::default(),
            aches: Aches::default(),
            limp: Limp::default(),
            cradle: Cradle::default(),
            crutches: None,
            stance: None,
            was: None,
            seed,
            steps: 0,
            flat: Output::default(),
            feet: [Tread::default(); 2],
            level: 0.0,
            rising: 0.0,
            edge: None,
            run: None,
            may_fall: false,
            fall: None,
            startle: None,
            shown: Globals::default(),
            feels: [0.0; 7],
            since: 10.0,
            fresh: true,
        }
    }

    /// What happened in the last [`Self::follow`].
    #[must_use]
    pub fn startle(&self) -> Option<Startle> {
        self.startle
    }

    /// Busy not falling?
    #[must_use]
    pub fn catching(&self) -> bool {
        self.run.is_some() || self.fall.is_some()
    }

    /// Where somebody who fell is, and which way they face, until they stand
    /// again. Put them there, without speed, for as long as this says so.
    #[must_use]
    pub fn lies(&self) -> Option<(Vec3, f32)> {
        self.fall.as_ref().map(|f| {
            let at = f.at();
            (Vec3::new(at.x, f.floor(), at.y), f.facing())
        })
    }

    /// How much the hands have to be just where the pose has them (0..1), for
    /// [`crate::body::BodyDriver::copy`]; 0 for everything but a fall.
    #[must_use]
    pub fn hands(&self) -> f32 {
        self.fall.as_ref().map_or(0.0, Fall::hands)
    }

    /// What it does to the face, for [`crate::feeling::Heart::step`]: take the
    /// larger of this and what they feel anyway, feeling by feeling.
    #[must_use]
    pub fn feels(&self) -> Feels {
        self.feels
    }

    /// Ground the body rides over, and under each foot, for
    /// [`crate::body::BodyDriver::drive_on`].
    #[must_use]
    pub fn floors(&self) -> (f32, [f32; 2]) {
        (self.level, self.feet.map(|f| if f.up { f.base } else { f.level }))
    }

    /// Starts afresh at the next step: put somewhere else, or back from a
    /// swim or a seat.
    pub fn reset(&mut self) {
        self.fresh = true;
        self.run = None;
        self.fall = None;
    }

    /// Gives them two crutches that fit, to spare the left (0) or the right (1) leg, or takes them
    /// away. For somebody who stands. They hold them where [`Self::holds`] says. On crutches
    /// nobody trips yet, and [`crate::crutches::PACE`] is the pace they would choose. `arms` are
    /// theirs, where those are not the skeleton's.
    pub fn on_crutches(&mut self, sk: &Skeleton, spares: Option<usize>, arms: Option<Arms>) {
        if self.crutches.as_ref().map(|c| c.spares) == spares {
            return;
        }
        self.crutches = spares.map(|k| Crutches::with(sk, k, arms.unwrap_or_else(|| Crutches::arms(sk))));
        self.stance = None;
        if !self.shown.pos.is_empty() {
            self.was = Some((self.shown.clone(), self.flat.pos, self.flat.yaw, 0.0));
        }
        self.run = None;
        self.fresh = true;
    }

    /// Their crutches now, left and right.
    #[must_use]
    pub fn holds(&self) -> Option<[Crutch; 2]> {
        self.stance
    }

    /// From grip to tip of the crutches they are on.
    #[must_use]
    pub fn crutch(&self) -> Option<f32> {
        self.crutches.as_ref().map(|c| c.long)
    }

    /// The good leg, the crutches and nothing of the walk but how they stand.
    fn hobble(&mut self, m: &mut Matcher, pos: Vec3, yaw: f32, velocity: Vec3, ground: &dyn Fn(Vec3) -> f32, dt: f32, out: &mut Output) {
        let db = m.db.clone();
        let Some(on) = &mut self.crutches else { return };
        if self.fresh {
            on.restart();
        }
        let flat = pos.with_y(0.0);
        m.pace = 1.0;
        m.set_down(flat, yaw);
        m.follow(flat, yaw, Vec3::ZERO, &mut self.flat);
        out.clone_from(&self.flat);
        let from = pos.y + 1.0;
        let floor = |p: Vec3| ground(p.with_y(from));
        let s = on.step(&db.skeleton, db.rig.legs, flat, yaw, velocity, &floor, dt, &mut out.globals);
        out.contact = s.contact;
        (self.level, self.rising) = (s.level, 0.0);
        for (f, level) in self.feet.iter_mut().zip(s.under) {
            *f = Tread { level, ..Tread::default() };
        }
        self.stance = Some(s.crutches);
        out.pos.y = self.level;
        self.fresh = false;
        self.shown.clone_from(&out.globals);
    }

    /// From one way to go to the other, without a jump.
    fn join(&mut self, sk: &Skeleton, dt: f32, out: &mut Output) {
        const TAKES: f32 = 0.6;
        let Some((was, at, yaw, t)) = &mut self.was else { return };
        *t += dt;
        if *t < TAKES {
            let share = smooth(*t / TAKES);
            let turn = yaw_quat(out.yaw - *yaw);
            let mut from = local(sk, was);
            from[0] = turn * from[0];
            let root = out.pos.with_y(0.0) + turn * (was.pos[0] - at.with_y(0.0));
            let mut rot = local(sk, &out.globals);
            for (a, b) in rot.iter_mut().zip(from) {
                *a = b.slerp(*a, share);
            }
            sk.fk(root.lerp(out.globals.pos[0], share), &rot, &mut out.globals);
        } else {
            self.was = None;
        }
    }

    /// [`Matcher::follow`] on real ground: `ground` is its height below a
    /// point. `out` is in the world, heights included.
    pub fn follow(&mut self, m: &mut Matcher, pos: Vec3, yaw: f32, velocity: Vec3, ground: &dyn Fn(Vec3) -> f32, out: &mut Output) {
        let dt = 1.0 / m.db.fps;
        self.startle = None;
        self.since += dt;
        if self.fall.is_none() && self.shown.pos.first().is_some_and(|h| h.with_y(0.0).distance(pos.with_y(0.0)) > 2.0) {
            self.reset();
        }
        if self.fall.is_some() {
            self.go_down(m, ground, dt, out);
        } else if self.run.is_some() {
            self.save(m, pos, velocity, ground, dt, out);
        } else if self.crutches.is_some() {
            self.hobble(m, pos, yaw, velocity, ground, dt, out);
        } else {
            if self.was.as_ref().is_some_and(|w| w.3 == 0.0) {
                m.set_down(pos.with_y(0.0), yaw);
            }
            self.walk(m, pos, yaw, velocity, ground, dt, out);
        }
        // Who catches their balance has other things to do.
        let mood = if self.catching() { [0.0; 7] } else { self.mood };
        if self.crutches.is_none() {
            // Their arms and back are busy.
            self.carriage.wear(&m.db.skeleton, &mood, dt, &mut out.globals);
        }
        self.join(&m.db.skeleton, dt, out);
        let tip = self.run.as_ref().map_or(0.0, |r| (r.tip() / 0.35).clamp(0.0, 1.0));
        self.feels[3] = if self.fall.as_ref().is_some_and(|f| !f.down()) { 1.0 } else if self.run.is_some() { tip } else { (self.feels[3] - 2.0 * dt).max(0.0) };
        if self.since > 0.35 {
            self.feels[5] = (self.feels[5] - 2.5 * dt).max(0.0);
            self.feels[6] = (self.feels[6] - 0.9 * dt).max(0.0);
        }
    }

    fn walk(&mut self, m: &mut Matcher, pos: Vec3, yaw: f32, velocity: Vec3, ground: &dyn Fn(Vec3) -> f32, dt: f32, out: &mut Output) {
        let db = m.db.clone();
        let (sk, legs) = (&db.skeleton, db.rig.legs);
        let mut flat = std::mem::take(&mut self.flat);
        let speed = velocity.length();
        m.pace = self.limp.paces(&self.aches, flat.contact, speed, dt);
        let dt_played = dt * m.pace;
        m.follow(pos.with_y(0.0), yaw, velocity, &mut flat);
        let ahead = yaw_quat(flat.yaw) * Vec3::Z;
        if self.fresh {
            let near = Around { ground, from: f32::MAX };
            // A game may not know the ground from the sky down: start from
            // the height it gives under the body.
            let base = (near.ground)(flat.pos.with_y(pos.y + 1.0));
            let near = Around { ground, from: base + 1.0 };
            for (f, l) in self.feet.iter_mut().zip(&legs) {
                let (level, pitch) = near.footing(flat.globals.pos[l.ankle], ahead);
                *f = Tread { level, pitch, ..Tread::default() };
            }
            self.level = 0.5 * (self.feet[0].level + self.feet[1].level);
            self.rising = 0.0;
            self.edge = None;
        }
        let near = Around { ground, from: self.level + 1.0 };
        let mut dropped = None;
        for k in 0..2 {
            let ankle = flat.globals.pos[legs[k].ankle];
            let other = self.feet[1 - k];
            let mut f = self.feet[k];
            let (left, place) = if flat.contact[k] { (0.0, ankle) } else { m.landing(k).unwrap_or((0.3, ankle + velocity * 0.3)) };
            // Hopping from one step to a like one can lift a foot for a frame.
            if !flat.contact[k] && (f.up || left > 0.1) {
                if !f.up {
                    self.steps += 1;
                    f = Tread { up: true, start: ankle, from: f.level, to: other.level, shifts: [f.shift, Vec3::ZERO], shift: f.shift, level: f.level, pitch: f.pitch, ..Tread::default() };
                    let slack = chance(self.seed, self.steps);
                    f.sag = self.wits.tired * (0.006 + 0.016 * slack);
                    // Nearer along the way they go, which may be backwards.
                    let spares = -velocity.with_y(0.0).normalize_or_zero() * Limp::nearer(&self.aches, k, speed);
                    self.look(&near, &mut f, ankle, place + spares, ahead);
                    f.shifts[1] += spares;
                } else if f.seen {
                    f.to = near.footing(place + f.shifts[1], ahead).0;
                }
                f.t += dt_played;
                f.share = (f.t / (f.t + left * m.pace).max(1e-3)).clamp(f.share, 1.0);
                // Along a slope as far up as it has come.
                let (gone, all) = ((ankle - f.start).with_y(0.0), (place - f.start).with_y(0.0));
                let climb = if f.edge { f.climb(f.share) } else { (gone.dot(all) / all.length_squared().max(0.01)).clamp(0.0, 1.0) };
                let arc = (PI * f.share).sin();
                f.base = f.from + (f.to - f.from) * climb + f.lift * arc;
                f.level = f.base - f.sag * arc;
                f.shift = f.shifts[0].lerp(f.shifts[1], smooth(f.share));
                f.pitch *= 1.0 - (dt / 0.08).min(1.0);
            } else {
                let (real, pitch) = near.footing(ankle + f.shift, ahead);
                if f.up {
                    let deep = f.level - real;
                    f.up = false;
                    if !f.seen && deep > 0.04 && velocity.length() > 0.4 {
                        dropped = Some((k, deep));
                    } else if deep.abs() < 0.03 {
                        f.level = real;
                    }
                }
                let ease = 1.0 - (-dt / 0.03).exp();
                if dropped.is_none() {
                    f.level += (real - f.level) * ease;
                }
                f.pitch += (pitch - f.pitch) * ease;
            }
            self.feet[k] = f;
        }
        // The body rides over the feet that carry it, on up the slope they
        // feel, and coasts between them at a run.
        let hips = flat.globals.pos[0];
        let carry: Vec<(f32, f32)> = (0..2)
            .filter(|k| !self.feet[*k].up)
            .map(|k| {
                let (f, steep) = (self.feet[k], self.feet[k].pitch.tan());
                let on = (hips - flat.globals.pos[legs[k].ankle]).dot(ahead).clamp(-0.8, 0.8);
                (f.level + steep * on, steep * velocity.dot(ahead))
            })
            .collect();
        if carry.is_empty() {
            self.level += self.rising * dt;
        } else {
            let n = carry.len() as f32;
            let (to, rate) = (carry.iter().map(|c| c.0).sum::<f32>() / n, carry.iter().map(|c| c.1).sum::<f32>() / n);
            let w = 11.0;
            let (off, on) = (self.level + rate * dt - to, (-w * dt).exp());
            let push = self.rising - rate + w * off;
            self.level = to + (off + push * dt) * on;
            self.rising = rate + (self.rising - rate - w * push * dt) * on;
        }
        self.flat = flat;
        self.limp.step(&self.aches, self.feet.map(|f| f.up), dt);
        self.level -= self.limp.sinks;
        self.stand(sk, legs, out);
        self.level += self.limp.sinks;
        if self.limp.leans.abs() + self.limp.stoops > 1e-4 {
            self.limp.lean(sk, &mut out.globals, ahead);
        }
        self.cradle.step(&self.aches, dt);
        self.cradle.hold(sk, &mut out.globals);
        if !std::mem::take(&mut self.fresh) {
            if let Some((k, deep)) = dropped {
                let strength = (0.25 + 3.0 * deep).min(1.0);
                self.begin(m, out.globals.clone(), velocity, Startle { kind: Kind::Dropped, strength, foot: k, stubbed: 0.0, at: out.globals.pos[legs[k].ankle] - Vec3::Y * deep }, deep, ground);
            } else {
                self.meet(m, &near, velocity, dt, out);
            }
        }
        if self.fall.is_some() {
            self.go_down(m, ground, dt, out);
        } else if self.run.is_some() {
            self.save(m, pos, velocity, ground, dt, out);
        }
        self.shown.clone_from(&out.globals);
    }

    /// Before a foot goes: what is in its way, and is it noticed?
    fn look(&mut self, near: &Around, f: &mut Tread, ankle: Vec3, place: Vec3, ahead: Vec3) {
        let way = (place - ankle).with_y(0.0);
        let long = way.length();
        let n = ((long + TOES + HEEL) / REACH).ceil().max(4.0) as usize;
        let start = ankle - ahead * HEEL;
        let line = way + ahead * (TOES + HEEL);
        let h: Vec<f32> = (0..=n).map(|i| near.at(start + line * (i as f32 / n as f32))).collect();
        let steps = || h.windows(2).map(|w| (w[1] - w[0]).abs());
        let mean = (h[n] - h[0]).abs() / n as f32;
        let worst = steps().fold(0.0, f32::max);
        f.seen = true;
        f.edge = worst > EDGE && worst > 2.0 * mean;
        if f.edge {
            let i = steps().position(|s| s == worst).unwrap_or(0);
            let at = start + line * (i as f32 / n as f32);
            // One look per edge, for both feet.
            f.seen = match self.edge {
                Some((was, seen)) if was.with_y(0.0).distance(at.with_y(0.0)) < 1.2 => seen,
                _ => {
                    let mind = self.wits.attention.clamp(0.0, 1.0) * (1.0 - 0.06 * self.wits.tired);
                    let missed = (1.0 - mind).powf(if worst > 0.05 { 1.3 } else { 0.7 });
                    chance(self.seed ^ 0xED6E, self.steps) >= missed
                }
            };
            self.edge = Some((at, f.seen));
        }
        if !f.seen {
            return;
        }
        // Whole on one side of an edge.
        if long > 0.05 && near.broken(place, ahead) {
            let by = (1..=9).flat_map(|i| [0.02 * i as f32, -0.02 * i as f32]).find(|by| !near.broken(place + ahead * *by, ahead));
            f.shifts[1] = ahead * by.unwrap_or(0.0);
        }
        f.to = near.footing(place + f.shifts[1], ahead).0;
        // High enough where it matters.
        let toes = ankle + ahead * TOES;
        let go = way + f.shifts[1];
        let steep = if f.edge { 0.0 } else { (f.to - f.from) / long.max(0.1) };
        for i in 1..20 {
            let s = i as f32 / 20.0;
            let p = toes + go * smooth(s);
            let climb = if f.edge { f.climb(s) } else { smooth(s) };
            let base = f.from + (f.to - f.from) * climb;
            let top = [-0.24, -0.12, 0.0, 0.03].iter().map(|b| near.at(p + ahead * *b) - steep * (TOES + b)).fold(f32::MIN, f32::max);
            if top > base + 0.006 {
                f.lift = f.lift.max((top + ROOM * (1.0 - 0.5 * self.wits.tired) - base) / (PI * s).sin().max(0.35));
            }
        }
        f.lift = f.lift.min(0.32);
    }

    /// Puts the flat motion on the treads.
    fn stand(&self, sk: &Skeleton, legs: [crate::skeleton::Leg; 2], out: &mut Output) {
        let flat = &self.flat;
        out.clone_from(flat);
        out.root.y += self.level;
        out.pos.y = self.level;
        let ahead = yaw_quat(flat.yaw) * Vec3::Z;
        let left = Vec3::Y.cross(ahead);
        if self.limp.hikes.abs() > 1e-4 {
            // The left side up. The back takes it out again.
            let roll = Quat::from_axis_angle(ahead, self.limp.hikes);
            let was = out.rot[0];
            out.rot[0] = (roll * was).normalize();
            if let Some(j) = sk.find(&["Spine1"]).filter(|j| sk.parents[*j] == Some(0)) {
                out.rot[j] = (out.rot[0].inverse() * was * out.rot[j]).normalize();
            }
        }
        sk.fk(out.root, &out.rot, &mut out.globals);
        let leg = sk.offsets[legs[0].knee].length() + sk.offsets[legs[0].ankle].length();
        // A standing leg holds the hips no further than it is long.
        let mut goals = [(Vec3::ZERO, Quat::IDENTITY); 2];
        let mut low: f32 = 0.0;
        for k in 0..2 {
            let (l, f) = (legs[k], self.feet[k]);
            let mut turn = flat.globals.rot[l.ankle];
            if f.pitch.abs() > 1e-3 {
                let side = turn * Vec3::X;
                turn = Quat::from_axis_angle(side.with_y(0.0).normalize_or(Vec3::X), -f.pitch) * turn;
            }
            let mut at = flat.globals.pos[l.ankle] + f.shift + Vec3::Y * f.level;
            let hip = out.globals.pos[l.hip];
            let outward = if k == 0 { left } else { -left };
            let out_toes = Limp::OUT * self.aches.foot[k].clamp(0.0, 1.0);
            if out_toes > 1e-3 {
                turn = Quat::from_axis_angle(Vec3::Y, if k == 0 { out_toes } else { -out_toes }) * turn;
            }
            // Nobody pushes off from an ankle that hurts, or folds a knee that does: the heel stays
            // down longer, and low as the foot goes.
            let sore = self.aches.knee[k].clamp(0.0, 1.0);
            let fades = if f.up { 1.0 - smooth(f.share * 1.4) } else { 1.0 };
            let spared = 0.75 * sore.max(self.aches.foot[k].clamp(0.0, 1.0) * fades);
            let (rest, ball) = (sk.offsets[l.toe], turn * sk.offsets[l.toe]);
            // About the foot's own side: as the toes leave the ground it points nearly straight down.
            let side = (turn * Vec3::X).with_y(0.0).normalize_or(left);
            let raised = (-ball.y).atan2(ball.dot(side.cross(Vec3::Y))) - (-rest.y).atan2(rest.z);
            if spared > 0.0 && raised > 0.0 {
                let down = Quat::from_axis_angle(side, -spared * raised);
                at += ball - down * ball;
                turn = down * turn;
            }
            if f.up && sore > 0.0 {
                // A knee that does not bend: the leg is longer and has to go round.
                let (a, b) = (sk.offsets[l.knee].length(), sk.offsets[l.ankle].length());
                let long = (a * a + b * b + 2.0 * a * b * (Limp::STIFF / sore.max(0.3)).min(PI).cos()).max(0.0).sqrt();
                let d = at - hip;
                let round = (long * long - d.length_squared()).max(0.0).sqrt().min(Limp::ROUND);
                at += outward * round * smooth(f.share * 3.0) * smooth((1.0 - f.share) * 3.0);
                // And the foot goes low over the ground, as far as the toes have room.
                let d = at - hip;
                let side = d.with_y(0.0).length_squared();
                let lower = (d.y + (long * long - side).max(0.0).sqrt()).max(0.0);
                let room = at.y + (turn * sk.offsets[l.toe]).y - SOLE - BRUSH - f.level;
                at.y -= lower.min(room.max(0.0)) * smooth(f.share * 6.0) * smooth((1.0 - f.share) * 4.0);
            }
            if f.up && f.level > self.level {
                // On a steep way up a tucked heel goes no nearer to the hip
                // than a knee folds.
                let d = at - hip;
                let (side, eases) = (d.with_y(0.0).length(), leg * TUCKED * 1.4);
                let least = leg * TUCKED * (1.0 + 0.4 * (d.length() / eases).powi(2));
                if d.length() < eases && side < least {
                    at.y = at.y.min(hip.y - (least * least - side * side).sqrt());
                }
            }
            if !f.up {
                let ball = turn * sk.offsets[l.toe];
                let raise = heel_turn(ball, (1.0 - spared) * heel_up(hip, at, ball, leg * 0.985));
                at += ball - raise * ball;
                turn = raise * turn;
                let d = at - hip;
                let (side, most) = (d.with_y(0.0).length(), leg * 0.996);
                if d.length() > most && side < most {
                    low = low.max(-d.y - (most * most - side * side).sqrt());
                }
            }
            goals[k] = (at, turn);
        }
        out.root.y -= low.min(0.12);
        sk.fk(out.root, &out.rot, &mut out.globals);
        for (l, (at, turn)) in legs.iter().zip(goals) {
            two_bone(sk, &mut out.rot, &mut out.globals, out.root, *l, at);
            out.rot[l.ankle] = (out.globals.rot[l.knee].inverse() * turn).normalize();
        }
        sk.fk(out.root, &out.rot, &mut out.globals);
    }

    /// Does a swinging foot run into something on its way to this frame?
    fn meet(&mut self, m: &Matcher, near: &Around, velocity: Vec3, dt: f32, out: &Output) {
        let (sk, legs) = (&m.db.skeleton, m.db.rig.legs);
        if velocity.length() < 0.4 {
            return;
        }
        for k in 0..2 {
            let f = self.feet[k];
            if !f.up || f.seen {
                continue;
            }
            let tip = sk.parents.iter().position(|p| *p == Some(legs[k].toe)).unwrap_or(legs[k].toe);
            let (a, b) = (self.shown.pos[tip], out.globals.pos[tip]);
            for i in 1..=12 {
                let part = i as f32 / 12.0;
                let p = a.lerp(b, part);
                // The motion lets toes dip a little as they leave the ground;
                // on flat ground they brush along it.
                let deep = near.at(p) - p.y.max(f.base + BRUSH - 0.5 * f.sag);
                if deep < 0.006 {
                    continue;
                }
                let speed = (b - a).length() / dt;
                let kind = if deep < 0.022 { Kind::Scuffed } else { Kind::Caught };
                let (strength, stubbed) = match kind {
                    Kind::Scuffed => (0.18 + 8.0 * deep, 0.0),
                    _ => ((0.55 + 3.0 * deep).min(1.0), (speed / 8.0).min(1.0) * (deep / 0.06).min(1.0)),
                };
                // The moment it touches, between two frames.
                let part = (i - 1) as f32 / 12.0;
                let was = &self.shown;
                let g = Globals {
                    pos: was.pos.iter().zip(&out.globals.pos).map(|(a, b)| a.lerp(*b, part)).collect(),
                    rot: was.rot.iter().zip(&out.globals.rot).map(|(a, b)| a.slerp(*b, part)).collect(),
                };
                let going = (out.globals.pos[0] - was.pos[0]) / dt;
                self.begin(m, g, going, Startle { kind, strength, foot: k, stubbed, at: p }, 0.0, near.ground);
                return;
            }
        }
    }

    fn begin(&mut self, m: &Matcher, from: Globals, velocity: Vec3, s: Startle, drop: f32, ground: &dyn Fn(Vec3) -> f32) {
        let trip = Trip { foot: s.foot, progress: self.feet[s.foot].share, drop, strength: s.strength, weak: self.wits.tired, onward: velocity };
        if self.may_fall && s.kind == Kind::Caught {
            let odds = fall::chance(velocity.with_y(0.0).length(), s.strength, self.wits.tired, trip.progress < 0.6);
            if chance(self.seed ^ 0xFA11, self.steps) < odds {
                let dazed = 0.6 * chance(self.seed ^ 0xDA2E, self.steps);
                self.fall = Fall::new(&m.db.skeleton, &from, velocity, Stumbled { foot: s.foot, strength: s.strength, weak: self.wits.tired, dazed }, ground);
            }
        }
        if self.fall.is_none() {
            self.run = Runout::trip(&m.db.skeleton, &from, velocity, trip);
        }
        if !self.catching() {
            return;
        }
        // Now they know it is there.
        self.edge = Some((s.at, true));
        self.startle = Some(s);
        self.since = 0.0;
        self.feels[5] = self.feels[5].max(if s.kind == Kind::Scuffed { 0.3 } else { 0.35 + 0.65 * s.strength });
        self.feels[6] = self.feels[6].max(0.8 * s.stubbed);
    }

    /// Down, and up again. The game waits.
    fn go_down(&mut self, m: &mut Matcher, ground: &dyn Fn(Vec3) -> f32, dt: f32, out: &mut Output) {
        let Some(f) = &mut self.fall else { return };
        f.step(dt, ground);
        if f.landed(dt) {
            // Hands and knees on stone.
            self.feels[6] = self.feels[6].max(0.75);
            self.since = 0.0;
        }
        let g = f.pose();
        let (soles, down) = (f.soles(), f.lead());
        out.contact = f.planted();
        for (k, t) in self.feet.iter_mut().enumerate() {
            *t = Tread { up: !out.contact[k], level: soles[k], base: soles[k], from: soles[k], to: soles[k], seen: true, ..Tread::default() };
        }
        out.root = g.pos[0];
        out.rot = local(&m.db.skeleton, &g);
        out.yaw = f.facing();
        out.pos = g.pos[0].with_y(f.floor());
        self.level = f.floor();
        self.rising = 0.0;
        out.clip.clear();
        out.clip.push_str("fall");
        if f.over() {
            let lower = |g: &Globals| flat_floor(m, g, soles, down);
            let (before, now) = (lower(&self.shown), lower(&g));
            m.resume("stand", &before, &now, down, Vec3::ZERO);
            self.level = soles[down];
            self.fall = None;
        }
        out.globals = g;
        self.shown.clone_from(&out.globals);
    }

    fn save(&mut self, m: &mut Matcher, pos: Vec3, velocity: Vec3, ground: &dyn Fn(Vec3) -> f32, dt: f32, out: &mut Output) {
        let Some(run) = &mut self.run else { return };
        let legs = m.db.rig.legs;
        // On to where the game has them.
        let lag = (pos - run.hips()).with_y(0.0);
        run.onward(velocity + (lag * 0.8).clamp_length_max(0.35 * velocity.length().max(0.6)));
        for _ in 0..4 {
            run.step(dt / 4.0, ground);
        }
        let g = run.pose();
        let soles = run.soles();
        out.contact = run.planted();
        for (k, f) in self.feet.iter_mut().enumerate() {
            let shown = g.pos[legs[k].ankle].y - 0.1;
            *f = Tread { up: !out.contact[k], level: if out.contact[k] { soles[k] } else { f.level.min(shown) }, base: soles[k].min(shown), from: soles[k], to: soles[k], seen: true, ..Tread::default() };
        }
        out.root = g.pos[0];
        out.rot = local(&m.db.skeleton, &g);
        out.yaw = run.facing();
        out.pos = g.pos[0].with_y(run.floor());
        self.level = run.floor();
        self.rising = 0.0;
        out.clip.clear();
        out.clip.push_str("stumble");
        if let Some(down) = run.steady() {
            let lower = |g: &Globals| flat_floor(m, g, soles, down);
            let speed = run.velocity().with_y(0.0).length();
            let clip = match speed {
                v if v > 5.5 => "run_sprint",
                v if v > 1.95 => "run",
                v if v > 0.4 => "walk",
                _ => "stand",
            };
            let (before, now) = (lower(&self.shown), lower(&g));
            m.resume(clip, &before, &now, down, run.velocity().with_y(0.0));
            self.level = soles[down];
            self.run = None;
        }
        out.globals = g;
        self.shown.clone_from(&out.globals);
    }
}

/// `g` as if on a flat floor at 0, with foot `down` standing: each foot over
/// its own ground.
fn flat_floor(m: &Matcher, g: &Globals, soles: [f32; 2], down: usize) -> Globals {
    let (sk, other) = (&m.db.skeleton, m.db.rig.legs[1 - down]);
    let mut low = Globals { pos: g.pos.iter().map(|p| *p - Vec3::Y * soles[down]).collect(), rot: g.rot.clone() };
    let mut rot = local(sk, &low);
    let (at, turn, root) = (g.pos[other.ankle] - Vec3::Y * soles[1 - down], g.rot[other.ankle], low.pos[0]);
    two_bone(sk, &mut rot, &mut low, root, other, at);
    rot[other.ankle] = (low.rot[other.knee].inverse() * turn).normalize();
    sk.fk(root, &rot, &mut low);
    low
}

fn local(sk: &Skeleton, g: &Globals) -> Vec<Quat> {
    (0..sk.len()).map(|j| sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]).normalize()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::database::Database;
    use crate::own::{self, Style};
    use std::sync::{Arc, OnceLock};

    fn db() -> Arc<Database> {
        static DB: OnceLock<Arc<Database>> = OnceLock::new();
        DB.get_or_init(|| Arc::new(own::database(&Style::default()))).clone()
    }

    const FAST: f32 = 1.35;
    const LOST: Wits = Wits { attention: 0.0, tired: 0.0 };
    const CAREFUL: Wits = Wits { attention: 1.0, tired: 0.0 };

    struct Seen {
        startles: Vec<(f32, Startle)>,
        /// Deepest standing sole under the ground, fastest joint, furthest
        /// slide of a standing foot in a frame, longest catch.
        sunk: f32,
        fastest: f32,
        slid: f32,
        caught_for: f32,
        lag: f32,
        /// How far the hips get from their usual height over the ground.
        hung: [f32; 2],
        catching: bool,
        poses: Vec<Globals>,
    }

    fn walk(seed: u64, wits: Wits, speed: f32, seconds: f32, ground: &dyn Fn(Vec3) -> f32) -> Seen {
        hike(seed, wits, speed, seconds, false, ground)
    }

    /// `game`: the ground as far as [`within_reach`], as games ask for it.
    fn hike(seed: u64, wits: Wits, speed: f32, seconds: f32, game: bool, ground: &dyn Fn(Vec3) -> f32) -> Seen {
        let db = db();
        let dt = 1.0 / db.fps;
        let legs = db.rig.legs;
        let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
        m.allowed = db.names.iter().map(|n| speed > 1.95 || !n.starts_with("run")).collect();
        let mut r = Reflex::new(seed);
        r.wits = wits;
        let mut out = Output::default();
        let mut s = Seen { startles: vec![], sunk: 0.0, fastest: 0.0, slid: 0.0, caught_for: 0.0, lag: 0.0, hung: [f32::MAX, f32::MIN], catching: false, poses: vec![] };
        let mut stood = [false; 2];
        let mut pos = Vec3::ZERO;
        let mut run = 0.0;
        for i in 0..(seconds / dt) as usize {
            pos.z += speed * dt;
            let at = pos.with_y(ground(pos));
            let reach = |p: Vec3| within_reach(at, p, ground(p));
            r.follow(&mut m, at, 0.0, Vec3::Z * speed, if game { &reach } else { ground }, &mut out);
            s.startles.extend(r.startle().map(|s| (i as f32 * dt, s)));
            run = if r.catching() { run + dt } else { 0.0 };
            s.caught_for = s.caught_for.max(run);
            let g = &out.globals;
            assert!(g.pos.iter().all(|p| p.is_finite()));
            let high = g.pos[0].y - ground(g.pos[0]);
            s.hung = [s.hung[0].min(high), s.hung[1].max(high)];
            for k in 0..2 {
                let toe = g.pos[legs[k].toe];
                if out.contact[k] {
                    s.sunk = s.sunk.max(ground(toe) - toe.y);
                }
                if let Some(was) = s.poses.last().filter(|_| out.contact[k] && stood[k]) {
                    s.slid = s.slid.max(was.pos[legs[k].toe].with_y(0.0).distance(toe.with_y(0.0)));
                }
                stood[k] = out.contact[k];
            }
            if let Some(was) = s.poses.last() {
                let most = was.pos.iter().zip(&g.pos).map(|(a, b)| a.distance(*b) / dt).fold(0.0, f32::max);
                s.fastest = s.fastest.max(most);
            }
            s.poses.push(g.clone());
        }
        s.lag = (out.globals.pos[0] - pos).with_y(0.0).length();
        s.catching = r.catching();
        s
    }

    fn curb(at: f32, high: f32) -> impl Fn(Vec3) -> f32 {
        move |p| if p.z > at { high } else { 0.0 }
    }

    /// Slopes, hollows and stones, but no edge.
    fn field(p: Vec3) -> f32 {
        0.05 * p.z + 0.03 * (p.z * 1.7).sin() + 0.004 * (p.z * 9.0 + p.x * 5.0).sin()
    }

    /// On the sore leg the hips sink and the trunk comes over it; the feet stand as ever.
    #[test]
    fn a_sore_leg_is_spared() {
        let db = db();
        let sk = &db.skeleton;
        let (chest, legs) = (sk.find(&["Neck1"]).unwrap(), db.rig.legs);
        let go = |sore: [f32; 2]| {
            let aches = Aches { hip: sore, ..Aches::default() };
            let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
            m.allowed = db.names.iter().map(|n| !n.starts_with("run")).collect();
            let mut r = Reflex::new(3);
            r.aches = aches;
            let (mut out, dt, speed) = (Output::default(), 1.0 / db.fps, 1.2 * aches.pace());
            // Trunk to the right and hips over the ground, on the left and on the right foot alone.
            let mut on = [(0.0, 0.0, 0.0f32); 2];
            let (mut last, mut slid): (Option<([Vec3; 2], [bool; 2])>, f32) = (None, 0.0);
            for i in 0..(12.0 * db.fps) as usize {
                let p = Vec3::Z * speed * dt * i as f32;
                r.follow(&mut m, p, 0.0, Vec3::Z * speed, &|_| 0.0, &mut out);
                if i < 120 {
                    continue;
                }
                let g = &out.globals;
                let feet = [0, 1].map(|k| g.pos[legs[k].toe]);
                for k in 0..2 {
                    if out.contact[k] && !out.contact[1 - k] {
                        let e = &mut on[k];
                        *e = (e.0 - (g.pos[chest].x - g.pos[0].x), e.1 + g.pos[0].y, e.2 + 1.0);
                    }
                    if let Some((was, stood)) = last.filter(|_| out.contact[k]) {
                        if stood[k] {
                            slid = slid.max((feet[k] - was[k]).with_y(0.0).length());
                        }
                    }
                }
                last = Some((feet, out.contact));
            }
            (on.map(|(x, y, n)| (x / n, y / n)), slid)
        };
        let (well, slides) = go([0.0; 2]);
        let (left, slides_left) = go([0.9, 0.0]);
        let (right, _) = go([0.0, 0.9]);
        println!("well {well:?} slides {slides}, left {left:?} slides {slides_left}, right {right:?}");
        assert!(left[0].1 < left[1].1 - 0.012 && right[1].1 < right[0].1 - 0.012, "the hips sink on the sore leg");
        // Left is +x.
        assert!(left[0].0 < well[0].0 - 0.02 && right[1].0 > well[1].0 + 0.02, "the trunk comes over it");
        assert!(slides_left < slides + 0.004, "the feet stand");
    }

    /// A limp has uneven steps, and a sore knee, foot and hip each have their own.
    #[test]
    fn limps_can_be_told_apart() {
        let db = db();
        let (sk, legs) = (&db.skeleton, db.rig.legs);
        let chest = sk.find(&["Neck1"]).unwrap();
        #[derive(Debug, Default)]
        struct Gait {
            /// Seconds alone on each foot a step, how far each comes down ahead of the other (m).
            alone: [f32; 2],
            step: [f32; 2],
            /// Furthest a knee bends in the swing, degrees. Furthest a foot goes out to its side (m).
            knee: [f32; 2],
            round: [f32; 2],
            leans: f32,
            jump: f32,
            slid: f32,
        }
        let go = |aches: Aches, way: f32| {
            let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
            m.allowed = db.names.iter().map(|n| !n.starts_with("run")).collect();
            let mut r = Reflex::new(3);
            r.aches = aches;
            let (mut out, dt, speed) = (Output::default(), 1.0 / db.fps, way * aches.pace());
            let (mut s, mut n, mut on, mut leans) = (Gait::default(), [0.0f32; 2], 0.0f32, 0.0);
            let mut last: Option<(Globals, [bool; 2])> = None;
            let mut swung = [0; 2];
            for i in 0..(16.0 * db.fps) as usize {
                r.follow(&mut m, Vec3::Z * speed * dt * i as f32, 0.0, Vec3::Z * speed, &|_| 0.0, &mut out);
                let g = &out.globals;
                let Some((was, stood)) = last.replace((g.clone(), out.contact)).filter(|_| i as f32 * dt > 3.0) else { continue };
                for k in 0..2 {
                    let l = legs[k];
                    if out.contact[k] && !out.contact[1 - k] {
                        s.alone[k] += dt;
                    }
                    // A foot lifted for a frame or two by a hop to a like step is no step.
                    let steps = out.contact[k] && swung[k] > 4;
                    swung[k] = if out.contact[k] { 0 } else { swung[k] + 1 };
                    if steps {
                        n[k] += 1.0;
                        s.step[k] += (g.pos[l.ankle].z - g.pos[legs[1 - k].ankle].z) * way.signum();
                    }
                    if !out.contact[k] {
                        let (a, b) = (g.pos[l.hip] - g.pos[l.knee], g.pos[l.ankle] - g.pos[l.knee]);
                        s.knee[k] = s.knee[k].max(180.0 - a.angle_between(b).to_degrees());
                        s.round[k] = s.round[k].max((g.pos[l.ankle].x - g.pos[l.hip].x) * if k == 0 { 1.0 } else { -1.0 });
                    } else if stood[k] {
                        s.slid = s.slid.max((g.pos[l.toe] - was.pos[l.toe]).with_y(0.0).length());
                    }
                    s.jump = s.jump.max(g.pos[l.knee].distance(was.pos[l.knee]).max(g.pos[l.ankle].distance(was.pos[l.ankle])) / dt);
                }
                if out.contact == [false, true] {
                    (leans, on) = (leans + g.pos[0].x - g.pos[chest].x, on + 1.0);
                }
            }
            for k in 0..2 {
                (s.alone[k], s.step[k]) = (s.alone[k] / n[k], s.step[k] / n[k]);
            }
            s.leans = leans / on;
            s
        };
        // The right leg, as in the recording.
        let well = go(Aches::default(), 1.2);
        let knee = go(Aches { knee: [0.0, 0.85], ..Aches::default() }, 1.2);
        let foot = go(Aches { foot: [0.0, 0.85], ..Aches::default() }, 1.2);
        let hip = go(Aches { hip: [0.0, 0.85], ..Aches::default() }, 1.2);
        println!("well {well:.2?}\nknee {knee:.2?}\nfoot {foot:.2?}\nhip {hip:.2?}");
        for s in [&knee, &foot, &hip] {
            // 0.39 s against 0.80 s in the recording.
            assert!((0.4..0.68).contains(&(s.alone[1] / s.alone[0])), "hurries over the sore leg: {:?}", s.alone);
            assert!(s.jump < well.jump * 1.35 && s.slid < well.slid + 0.006, "nothing jerks: {s:?}");
        }
        assert!(knee.step[1] < knee.step[0] - 0.10, "the sore leg is not trusted far ahead");
        assert!(foot.step[0] < foot.step[1] - 0.10 && hip.step[0] < hip.step[1] - 0.10, "the good one does not get far past");
        assert!(knee.knee[1] < knee.knee[0] - 12.0 && foot.knee[1] > knee.knee[1] + 5.0, "only a sore knee stays stiff");
        assert!(knee.round[1] > foot.round[1] + 0.03, "and goes round");
        assert!(hip.leans > foot.leans + 0.02 && hip.leans > knee.leans + 0.02, "the trunk comes over a hip");
        // Backwards it is the same, the other way.
        let (well, knee) = (go(Aches::default(), -0.8), go(Aches { knee: [0.0, 0.85], ..Aches::default() }, -0.8));
        println!("backwards: well {:.2?}, knee {:.2?}", well.step, knee.step);
        assert!(knee.step[1] < knee.step[0] - 0.06, "the sore leg is not trusted far back: {:?}", knee.step);
    }

    /// A sore arm lies across the belly and stays there while the other one swings, and it comes
    /// up without a jerk.
    #[test]
    fn a_sore_arm_is_held() {
        let db = db();
        let sk = &db.skeleton;
        let j = |n: &str| sk.find(&[n]).unwrap();
        let (chest, hips) = (j("Chest"), 0);
        for k in 0..2 {
            let side = ["Left", "Right"][k];
            let [arm, fore, hand] = ["Arm", "ForeArm", "Hand"].map(|n| j(&format!("{side}{n}")));
            let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
            m.allowed = db.names.iter().map(|n| !n.starts_with("run")).collect();
            let mut r = Reflex::new(3);
            let (mut out, dt) = (Output::default(), 1.0 / db.fps);
            let (mut lo, mut hi, mut fast, mut last) = (Vec3::MAX, Vec3::MIN, 0.0f32, None);
            let mut bent = 0.0;
            for i in 0..(10.0 * db.fps) as usize {
                let p = Vec3::Z * 1.1 * dt * i as f32;
                // It starts to hurt while they walk.
                r.aches.shoulder[k] = if i > 60 { 0.4 } else { 0.0 };
                r.follow(&mut m, p, 0.0, Vec3::Z * 1.1, &|_| 0.0, &mut out);
                let g = &out.globals;
                let at = g.rot[chest].inverse() * (g.pos[hand] - g.pos[chest]);
                if let Some(l) = last.replace(at).filter(|_| i > 5) {
                    fast = fast.max((at - l).length() / dt);
                }
                if i as f32 * dt > 6.0 {
                    (lo, hi) = (lo.min(at), hi.max(at));
                    bent = (g.pos[fore] - g.pos[arm]).angle_between(g.pos[hand] - g.pos[fore]).to_degrees();
                    // A trunk of 32 by 24 cm: the forearm is outside of it.
                    for t in [0.25, 0.5, 0.75, 1.0] {
                        let q = g.rot[chest].inverse() * (g.pos[fore].lerp(g.pos[hand], t) - g.pos[chest]);
                        assert!((q.x / 0.16).hypot(q.z / 0.12) > 1.0, "the forearm is in the belly: {q} at {t}");
                    }
                    assert!(g.pos[hand].y > g.pos[hips].y - 0.02, "the hand is on the belly, not under it");
                }
            }
            println!("{side}: {lo} to {hi}, elbow bent {bent:.0} degrees, at most {fast:.2} m/s");
            assert!((hi - lo).length() < 0.03, "it swings {} m", (hi - lo).length());
            assert!(lo.z > 0.08 && (hi.x.abs().max(lo.x.abs())) < 0.16, "in front of the body");
            assert!((70.0..115.0).contains(&bent), "{bent}");
            assert!(fast < 2.2, "it jerks: {fast} m/s");
        }
    }

    /// A sore ankle, hip and rib each look like what they are.
    #[test]
    fn each_place_is_spared_in_its_own_way() {
        let db = db();
        let (sk, legs) = (&db.skeleton, db.rig.legs);
        let chest = sk.find(&["Neck1"]).unwrap();
        // Heel highest over the ball while the left foot stands, trunk over the left leg, trunk forward.
        let go = |aches: Aches| {
            let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
            m.allowed = db.names.iter().map(|n| !n.starts_with("run")).collect();
            let mut r = Reflex::new(3);
            r.aches = aches;
            let (mut out, dt, speed) = (Output::default(), 1.0 / db.fps, 1.2 * aches.pace());
            let (mut heel, mut over, mut n, mut stoop, mut all, mut jump) = (0.0f32, 0.0, 0.0f32, 0.0, 0.0, 0.0f32);
            let mut last: Option<Vec<Vec3>> = None;
            for i in 0..(10.0 * db.fps) as usize {
                r.follow(&mut m, Vec3::Z * speed * dt * i as f32, 0.0, Vec3::Z * speed, &|_| 0.0, &mut out);
                let g = &out.globals;
                if i as f32 * dt < 3.0 {
                    continue;
                }
                let l = legs[0];
                if out.contact[0] {
                    heel = heel.max(g.pos[l.ankle].y - g.pos[l.toe].y);
                    if !out.contact[1] {
                        (over, n) = (over + g.pos[chest].x - g.pos[0].x, n + 1.0);
                    }
                }
                (stoop, all) = (stoop + g.pos[chest].z - g.pos[0].z, all + 1.0);
                let now = vec![g.pos[l.ankle], g.pos[l.knee], g.pos[chest], g.pos[0]];
                if let Some(was) = last.replace(now.clone()) {
                    jump = was.iter().zip(&now).fold(jump, |j, (a, b)| j.max(a.distance(*b) / dt));
                }
            }
            (heel, over / n, stoop / all, jump)
        };
        let well = go(Aches::default());
        let foot = go(Aches { foot: [0.85, 0.0], ..Aches::default() });
        let hip = go(Aches { hip: [0.85, 0.0], ..Aches::default() });
        let back = go(Aches { back: 0.8, ..Aches::default() });
        println!("well {well:?}\nfoot {foot:?}\nhip {hip:?}\nback {back:?}");
        assert!(foot.0 < well.0 - 0.02, "the heel stays down");
        assert!(hip.0 > foot.0 + 0.01, "but not with a sore hip");
        assert!(hip.1 > foot.1 + 0.02 && foot.1 > well.1, "the trunk goes over a hip more than over an ankle");
        assert!(back.2 > well.2 + 0.03, "a bad back walks bent");
        for a in [foot, hip, back] {
            assert!(a.3 < well.3 * 1.15, "nothing jerks: {} and {}", a.3, well.3);
        }
    }

    #[test]
    fn who_looks_never_stumbles() {
        for high in [0.03, 0.08, 0.15, 0.19, -0.08, -0.17] {
            for (speed, off) in [(FAST, 0.0), (FAST, 0.23), (FAST, 0.51), (0.9, 0.3), (3.6, 0.4)] {
                let s = walk(3, CAREFUL, speed, 6.0, &curb(4.0 + off, high));
                assert!(s.startles.is_empty(), "{high} at {speed}, {off}: {:?}", s.startles);
            }
        }
    }

    #[test]
    fn ground_without_an_edge_trips_nobody() {
        for wits in [LOST, Wits { attention: 0.0, tired: 1.0 }] {
            for speed in [0.8, FAST, 3.6] {
                for seed in 0..4 {
                    for (what, ground) in [("flat", &(|_| 0.0_f32) as &dyn Fn(Vec3) -> f32), ("field", &field)] {
                        let s = walk(seed, wits, speed, 8.0, ground);
                        assert!(s.startles.is_empty(), "{what} at {speed}: {:?}", s.startles);
                    }
                }
            }
        }
    }

    #[test]
    fn hills_carry_the_body_along() {
        for speed in [0.9, FAST, 3.6, 5.0] {
            let flat = walk(1, CAREFUL, speed, 6.0, &|_| 0.0);
            for steep in [0.1, 0.2, 0.3, -0.1, -0.2, -0.3] {
                let s = hike(1, CAREFUL, speed, 6.0, true, &|p| steep * p.z);
                let what = format!("{steep} at {speed}: hips {:?}, flat {:?}, fastest {} and {}", s.hung, flat.hung, s.fastest, flat.fastest);
                assert!(s.hung[0] > flat.hung[0] - 0.10 && s.hung[1] < flat.hung[1] + 0.10, "{what}");
                assert!(s.fastest < flat.fastest * 1.3, "{what}");
                assert!(s.sunk < flat.sunk + 0.03, "{what}: sunk {} and {}", s.sunk, flat.sunk);
            }
        }
    }

    #[test]
    fn a_missed_curb_is_met_once_and_walked_off() {
        for i in 0..16 {
            let off = i as f32 * 0.09;
            let s = walk(i, LOST, FAST, 7.0, &curb(4.0 + off, 0.15));
            assert_eq!(s.startles.len(), 1, "{off}: {:?}", s.startles);
            let (_, hit) = s.startles[0];
            assert_eq!(hit.kind, Kind::Caught, "{off}");
            assert!((hit.at.z - 4.0 - off).abs() < 0.12, "toes meet the edge itself: {hit:?}");
            assert!(!s.catching && s.caught_for < 2.0, "{off}: {} s", s.caught_for);
            assert!(s.lag < 0.45, "{off}: {} m behind", s.lag);
        }
    }

    #[test]
    fn low_edges_scuff_and_missing_ground_drops() {
        for i in 0..8 {
            let off = i as f32 * 0.17;
            let low = walk(i, LOST, FAST, 7.0, &curb(4.0 + off, 0.03));
            assert!(low.startles.len() <= 1 && low.startles.iter().all(|s| s.1.kind == Kind::Scuffed), "{:?}", low.startles);
            let down = walk(i, LOST, FAST, 7.0, &curb(4.0 + off, -0.15));
            assert!(down.startles.len() == 1 && down.startles[0].1.kind == Kind::Dropped, "{:?}", down.startles);
        }
    }

    #[test]
    fn feet_stay_on_the_ground_and_nothing_jumps() {
        let plain = walk(1, CAREFUL, FAST, 7.0, &|_| 0.0);
        for (wits, high) in [(CAREFUL, 0.15), (CAREFUL, -0.15), (LOST, 0.15), (LOST, -0.15), (LOST, 0.03)] {
            for i in 0..8 {
                let s = walk(i, wits, FAST, 7.0, &curb(4.0 + i as f32 * 0.17, high));
                let what = format!("{wits:?} {high} {i}");
                assert!(s.fastest < plain.fastest.max(7.7) * 1.25, "{what}: {} m/s, plain {}", s.fastest, plain.fastest);
                assert!(s.slid < plain.slid + 0.02, "{what}: slid {}, plain {}", s.slid, plain.slid);
                assert!(s.sunk < plain.sunk + 0.02, "{what}: sunk {}, plain {}", s.sunk, plain.sunk);
            }
        }
    }

    #[test]
    fn looks_back_at_what_it_was() {
        let s = Startle { kind: Kind::Caught, strength: 1.0, foot: 0, stubbed: 0.0, at: Vec3::new(0.0, 0.1, 2.0) };
        let [down, left] = s.toward(Vec3::new(0.0, 0.0, 2.0), 0.0, Vec3::Z * FAST, 1.6);
        assert!(left.abs() > 179.0 && (30.0..60.0).contains(&down), "behind and below: {down} {left}");
        let [_, left] = s.toward(Vec3::new(-1.0, 0.0, 2.0), 0.0, Vec3::ZERO, 1.6);
        assert!((left - 90.0).abs() < 1.0, "their left is +X: {left}");
    }

    #[test]
    fn less_mind_more_stumbles() {
        let count = |attention: f32| (0..40).filter(|i| !walk(*i, Wits { attention, tired: 0.0 }, FAST, 4.5, &curb(3.0, 0.15)).startles.is_empty()).count();
        let (half, little) = (count(0.6), count(0.2));
        assert!((4..=22).contains(&half), "{half}");
        assert!(little > half && little >= 22, "{little}");
    }

    #[test]
    fn the_same_steps_miss_the_same_curb() {
        let ground = curb(4.0, 0.15);
        let go = || walk(5, Wits { attention: 0.4, tired: 0.5 }, FAST, 6.0, &ground);
        let (a, b) = (go(), go());
        assert!(a.poses.iter().zip(&b.poses).all(|(a, b)| a.pos == b.pos));
    }

    #[test]
    fn a_fall_ends_on_two_feet_and_they_walk_on() {
        let db = db();
        let dt = 1.0 / db.fps;
        let mut fell = 0;
        for seed in 0..12 {
            let ground = curb(4.0, 0.15);
            let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
            m.allowed = db.names.iter().map(|n| !n.starts_with("run")).collect();
            let mut r = Reflex::new(seed);
            (r.may_fall, r.wits) = (true, Wits { attention: 0.0, tired: 1.0 });
            let (mut out, mut pos, mut was) = (Output::default(), Vec3::ZERO, None::<Globals>);
            let (mut lay, mut hurt) = (0, 0.0_f32);
            for _ in 0..(12.0 / dt) as usize {
                let v = match r.lies() {
                    Some((at, _)) => {
                        pos = at;
                        lay += 1;
                        0.0
                    }
                    None => 1.8,
                };
                pos.z += v * dt;
                r.follow(&mut m, pos.with_y(ground(pos)), 0.0, Vec3::Z * v, &ground, &mut out);
                hurt = hurt.max(r.feels()[6]);
                if let Some(w) = &was {
                    let fast = w.pos.iter().zip(&out.globals.pos).map(|(a, b)| a.distance(*b) / dt).fold(0.0, f32::max);
                    assert!(fast < 11.0, "seed {seed}: {fast} m/s, {}", out.clip);
                }
                was = Some(out.globals.clone());
            }
            if lay > 0 {
                fell += 1;
                assert!((2.0..6.0).contains(&(lay as f32 * dt)), "down for {}", lay as f32 * dt);
                assert!(hurt >= 0.7);
            }
            assert!(r.lies().is_none());
            let high = out.globals.pos[0].y - ground(out.globals.pos[0]);
            assert!((0.85..1.05).contains(&high) && out.globals.pos[0].distance(pos.with_y(out.globals.pos[0].y)) < 0.4, "seed {seed}: {high}");
        }
        assert!((2..=11).contains(&fell), "{fell} of 12");
    }
}
