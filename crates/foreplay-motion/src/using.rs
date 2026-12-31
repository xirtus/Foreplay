// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Using things: a thing says how it is used, and any body does it.
//!
//! A [`Knack`] is what a thing knows about being used: where to stand, and
//! beat by beat what the hips, feet, hands, lips and eyes are to do. It holds
//! places on the thing, never joint angles, so the same knack fits a short
//! person and a tall one, and a new thing needs a few lines of data and no
//! animation. [`crate::knacks`] has the ready ones.
//!
//! ```
//! use foreplay_motion::knacks;
//! use foreplay_motion::using::{Able, Now, Using};
//! let fountain = knacks::drinking_fountain(1.0);
//! let mut drink = Using::new(&fountain, Able::plain(1.72), 7);
//! let mut now = Now::default();
//! drink.at(3.0, &mut now); // seconds since they stood there
//! assert!(now.body.pos.len() > 20);
//! drink.leave(3.0); // enough; they finish the gulp and straighten up
//! assert!(drink.seconds() < 12.0, "{}", drink.seconds());
//! ```
//!
//! Everything is told from the user's place: feet at the origin, facing +Z,
//! +X on their left, the floor at y = 0. Metres, seconds, radians.

use crate::duo::{Build, Fingers, Place};
use crate::feeling::Feels;
use crate::give::Give;
use crate::limbs::{ANKLE, Aim, One, STAND, Sign, ease};
use crate::skeleton::Globals;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

/// What a thing knows about being used.
#[derive(Clone, Debug, PartialEq)]
pub struct Knack {
    /// Never changes, so that a map or an AI can name it: "drinking fountain".
    pub id: String,
    /// Where people use it, from the thing's own middle: one person each.
    pub spots: Vec<Place>,
    /// Where they stand before and after, seen from their spot: beside a
    /// stool, not in it.
    pub enter: Vec3,
    /// What is picked up.
    pub items: Vec<Item>,
    pub beats: Vec<Beat>,
    /// The beats from the first to the second (included) come again for as
    /// long as somebody stays.
    pub again: Option<[usize; 2]>,
    /// The solid parts, as corners of boxes: bodies keep out of them.
    pub solid: Vec<[Vec3; 2]>,
    /// Minimum age in years required to use this thing (`0.0` for all ages,
    /// `21.0` for adult-only activities such as a bar or smoke break).
    pub min_age: f32,
}

/// Something carried, in its own axes: +Y up, -Z to the one who uses it.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub name: String,
    /// Where it stands when nobody has it. `None` comes out of a pocket and
    /// goes back there.
    pub rest: Option<Vec3>,
    /// The middle of the hand on it.
    pub grip: Vec3,
    /// How thick it is there.
    pub radius: f32,
    /// Held between two fingers instead of in the fist.
    pub pinch: bool,
    /// What meets the lips.
    pub lips: Vec3,
}

/// Where the weight is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weight {
    /// On the feet; the hips this far from over them (left, down, ahead).
    Feet(Vec3),
    /// On a seat; this is the middle of its top.
    Seat(Vec3),
    /// On the back with the legs stretched out ahead: where the hips lie, and how far the
    /// trunk is raised, 0 flat, half a pi sitting up.
    Bed(Vec3, f32),
}

/// Where the face goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Face {
    Ahead,
    /// The eyes on something.
    At(Vec3),
    /// The lips to a place; the body bows as far as it takes.
    Lips(Vec3),
}

/// What a hand does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hand {
    /// Hangs, or lies on the lap.
    Easy,
    /// The palm on something: the place, and the ways palm and fingers face.
    On {
        at: Vec3,
        faces: Vec3,
        fingers: Vec3,
    },
    /// On an item where it is; from the next beat it can be carried.
    Take(usize),
    /// Has the item, with its foot here and leaning so far to the user.
    Carry { item: usize, at: Vec3, tip: f32 },
    /// Has the item where that is easy for them: from the shoulder, out to
    /// the hand's own side, up and ahead, for somebody of 1.75 m; so too the
    /// ways palm and fingers face. The item is turned as the hand has it.
    Keep {
        item: usize,
        at: Vec3,
        faces: Vec3,
        fingers: Vec3,
    },
    /// Has the item at the lips, tipped so far.
    Drink { item: usize, tip: f32 },
    /// In the pocket, or fetching something from it.
    Pocket,
    /// Before the belly with the elbow bent, as a sling has it ([`Able::slung`]).
    Sling,
}

/// What happens in a beat, for face, sound, water, smoke and needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cue {
    #[default]
    None,
    /// The thing runs: water rises from the spout.
    Press,
    /// Mouthfuls go down: thirst goes with them.
    Swallow,
    /// A flame at the tip.
    Light,
    /// Breath drawn in through what is at the lips.
    Draw,
    /// Breath let out, with the smoke.
    BreatheOut,
    /// Ash falls.
    Tap,
    /// Put out for good.
    StubOut,
    /// Nothing but being there: this is what rests and cheers people up.
    Ease,
    /// Says something to whoever is there.
    Talk,
}

/// The emotional tone of a beat while using something.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UseMood {
    #[default]
    Neutral,
    Savor,
    Relief,
    Relaxed,
    Focus,
    Chat,
    Wry,
    Pleased,
}

impl UseMood {
    /// Baseline affect channels `[happy, sad, angry, afraid, disgusted, surprised, pain]`
    /// in `[0.0, 1.0]`.
    #[must_use]
    pub fn feels(self) -> Feels {
        match self {
            Self::Neutral => [0.0; 7],
            Self::Savor => [0.38, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0],
            Self::Relief => [0.28, 0.04, 0.0, 0.0, 0.0, 0.06, 0.0],
            Self::Relaxed => [0.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            Self::Focus => [0.0, 0.0, 0.14, 0.0, 0.0, 0.05, 0.0],
            Self::Chat => [0.30, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0],
            Self::Wry => [0.24, 0.0, 0.06, 0.0, 0.05, 0.0, 0.0],
            Self::Pleased => [0.46, 0.0, 0.0, 0.0, 0.0, 0.06, 0.0],
        }
    }
}

/// One thing after the other.
#[derive(Clone, Debug, PartialEq)]
pub struct Beat {
    pub cue: Cue,
    /// Emotional tone while entering and holding this beat.
    pub mood: UseMood,
    /// Seconds to get into it, and to stay in it.
    pub go: f32,
    pub stay: f32,
    pub weight: Weight,
    /// Soles, when they do not simply stand on the floor.
    pub feet: [Option<Vec3>; 2],
    /// Bow, lean to the left, turn to the left; on top of what the lips ask.
    pub bend: Vec3,
    pub face: Face,
    /// Left, right.
    pub hands: [Hand; 2],
}

impl Default for Beat {
    fn default() -> Self {
        Self {
            cue: Cue::None,
            mood: UseMood::Neutral,
            go: 0.8,
            stay: 0.0,
            weight: Weight::Feet(Vec3::ZERO),
            feet: [None; 2],
            bend: Vec3::ZERO,
            face: Face::Ahead,
            hands: [Hand::Easy; 2],
        }
    }
}

/// Somebody who can use things.
#[derive(Clone, Debug)]
pub struct Able {
    pub build: Build,
    /// Between the lips, from the head joint, in the T-pose.
    pub lips: Vec3,
    /// Between index and middle finger, from each wrist, in the T-pose.
    pub pinch: [Vec3; 2],
    /// The arm in a sling: 0 left, 1 right. The other hand does what it can alone.
    pub slung: Option<usize>,
}

impl Able {
    /// Somebody of this height and average build.
    #[must_use]
    pub fn plain(height: f32) -> Self {
        let build = Build::plain(height);
        let k = build.size;
        Self {
            build,
            lips: Vec3::new(0.0, 0.015, 0.115) * k,
            pinch: [1.0, -1.0].map(|s| Vec3::new(0.135 * s, -0.012, 0.012) * k),
            slung: None,
        }
    }
}

/// A hand round something, for the fingers to close on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Held {
    pub item: usize,
    pub at: Vec3,
    /// Along it, the way the thumb is.
    pub along: Vec3,
    pub radius: f32,
    pub pinch: bool,
    /// 0 the hand is only near, 1 it holds.
    pub share: f32,
    /// 1 it is at the lips and goes where they go.
    pub lips: f32,
}

/// Where an item is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lies {
    pub at: Vec3,
    pub turn: Quat,
    /// In a pocket.
    pub hidden: bool,
}

/// One moment of using something.
#[derive(Clone, Debug, Default)]
pub struct Now {
    pub body: Globals,
    pub fingers: [Fingers; 2],
    pub held: [Option<Held>; 2],
    pub items: Vec<Lies>,
    pub cue: Cue,
    /// How far into the cue, 0..1: 0 while still getting there.
    pub into: f32,
    pub beat: usize,
    /// What the eyes rest on.
    pub look: Option<Vec3>,
    /// How far the jaw is open and the lips are pursed, 0..1.
    pub jaw: f32,
    pub purse: f32,
    /// Where the lips are.
    pub lips: Vec3,
    /// How much it matters that they are just there, 0..1.
    pub meets: f32,
    /// Current beat mood.
    pub mood: UseMood,
    /// Smoothly blended affect across beat transitions, each channel in `[0.0, 1.0]`.
    pub affect: Feels,
}

/// A body worked out for one beat, before the arms.
#[derive(Clone, Copy, Debug, Default)]
struct Stance {
    hips: Vec3,
    bend: Vec3,
    /// The head in the world: to the left, down, leaning.
    head: Vec3,
    soles: [Vec3; 2],
    /// How much of the weight is on a seat.
    sits: f32,
    /// How much the head may not sway.
    fixed: f32,
    /// How much they are in bed, and how far the trunk is raised there.
    lies: f32,
    rise: f32,
}

impl Stance {
    fn toward(&self, to: &Self, share: f32) -> Self {
        let f = |a: f32, b: f32| a + (b - a) * share;
        Self {
            hips: self.hips.lerp(to.hips, share),
            bend: self.bend.lerp(to.bend, share),
            head: self.head.lerp(to.head, share),
            soles: [0, 1].map(|k| self.soles[k].lerp(to.soles[k], share)),
            sits: f(self.sits, to.sits),
            fixed: f(self.fixed, to.fixed),
            lies: f(self.lies, to.lies),
            // Whoever comes to bed sits in it first.
            rise: match (self.lies > 0.0, to.lies > 0.0) {
                (true, false) => self.rise,
                (false, true) => to.rise,
                _ => f(self.rise, to.rise),
            },
        }
    }
}

/// Which way round a thing the hand goes (or how it lies turned on a flat
/// one), and the elbow's swing.
#[derive(Clone, Copy, Debug, Default)]
struct Habit {
    round: f32,
    swing: f32,
    /// How far the fingers point up along what they are closed round: a fist
    /// is not square to what it holds.
    tilt: f32,
}

/// Somebody at a thing, ready to play.
#[derive(Clone)]
pub struct Using {
    knack: Knack,
    one: One,
    lips: Vec3,
    pinch: [Vec3; 2],
    /// One before the first beat and one after the last are plain standing.
    beats: Vec<Beat>,
    stances: Vec<Stance>,
    habits: Vec<[Habit; 2]>,
    /// From one beat to the next: how far out of the way each hand goes.
    lifts: Vec<([usize; 2], [f32; 2])>,
    /// Beats in the order they come, with the time each starts.
    line: Vec<(usize, f32)>,
    end: f32,
    seed: u32,
    /// Waist, back and neck give a little when stepped with [`Self::step`].
    give: Option<Give>,
    /// Previous `(t, root)` for seek and teleport detection.
    give_at: Option<(f32, Vec3)>,
}

/// One arm is in a sling: it stays there, and the other hand takes over what it would have done,
/// as far as it is free for that.
fn one_handed(beats: &mut [Beat], arm: usize) {
    let item = |h: Hand| match h {
        Hand::Take(n) | Hand::Carry { item: n, .. } | Hand::Keep { item: n, .. } | Hand::Drink { item: n, .. } => Some(n),
        _ => None,
    };
    // What the sound hand needs for itself: whoever has the cigarette in it leaves the lighter where it is.
    let taken: Vec<(usize, usize)> = beats
        .iter()
        .filter_map(|b| Some((item(b.hands[arm])?, item(b.hands[1 - arm])?)))
        .collect();
    let free = |n: usize| taken.iter().all(|(mine, other)| *mine != n || *other == n);
    let presses = beats.iter().any(|b| b.cue == Cue::Press && matches!(b.hands[arm], Hand::On { .. }));
    for b in beats {
        let (does, other) = (b.hands[arm], &mut b.hands[1 - arm]);
        let takes = match does {
            Hand::On { .. } => presses && *other == Hand::Easy,
            Hand::Pocket => *other == Hand::Easy,
            _ => item(does).is_some_and(|n| free(n) && item(*other).is_none()),
        };
        if takes {
            *other = does;
        }
        b.hands[arm] = Hand::Sling;
    }
}

/// Moments looked at on the way from beat to beat.
const STEPS: usize = 24;

/// How far above the seat the hip joints are.
const SEAT: f32 = 0.095;

impl Using {
    /// `seed` is the person: their own pace and restlessness.
    #[must_use]
    pub fn new(knack: &Knack, able: Able, seed: u32) -> Self {
        let mut knack = knack.clone();
        let mut beats = vec![Beat {
            go: 0.0,
            ..Beat::default()
        }];
        beats.append(&mut knack.beats);
        let in_bed = beats.last().is_some_and(|b| matches!(b.weight, Weight::Bed(..)));
        let sat = matches!(
            beats.last(),
            Some(Beat {
                weight: Weight::Seat(_),
                ..
            })
        );
        beats.push(Beat {
            go: if in_bed {
                3.0
            } else if sat {
                1.7
            } else {
                1.2
            },
            ..Beat::default()
        });
        if let Some(arm) = able.slung.filter(|a| *a < 2) {
            one_handed(&mut beats, arm);
        }
        let give = Give::new(&able.build.sk);
        let mut me = Self {
            one: One {
                calm: true,
                ..One::new(able.build)
            },
            lips: able.lips,
            pinch: able.pinch,
            beats,
            knack,
            stances: vec![],
            habits: vec![],
            lifts: vec![],
            line: vec![],
            end: 0.0,
            seed,
            give,
            give_at: None,
        };
        for i in 0..me.beats.len() {
            let s = me.stance(i);
            me.stances.push(s);
        }
        for i in 0..me.beats.len() {
            let habits = [0, 1].map(|hand| me.habit(i, hand));
            me.habits.push(habits);
        }
        me.rounds(2);
        let mut steps: Vec<[usize; 2]> = me.line.windows(2).map(|w| [w[0].0, w[1].0]).collect();
        // Whoever leaves early skips to the end from the last of the rounds,
        // which is a step that is there already.
        steps.sort_unstable();
        steps.dedup();
        let mut now = Now::default();
        for step in steps {
            let lifts = [0, 1].map(|hand| me.lift(step, hand, &mut now));
            me.lifts.push((step, lifts));
        }
        me.rounds(1);
        me
    }

    /// Seconds until they stand there again as they came.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.end
    }

    /// They stay about this long in all: whole rounds of what comes again.
    pub fn stay(&mut self, seconds: f32) {
        self.rounds(1);
        let once = self.end;
        self.rounds(2);
        let round = (self.end - once).max(0.1);
        self.rounds(1 + ((seconds - once) / round).round().clamp(0.0, 10_000.0) as usize);
    }

    /// At `t` they have had enough: the round they are in is the last.
    pub fn leave(&mut self, t: f32) {
        let Some([a, b]) = self.knack.again else {
            return;
        };
        let len = b - a + 1;
        let now = self.line.partition_point(|l| l.1 <= t).max(1) - 1;
        let round = now.saturating_sub(a + 1) / len;
        let most = (self.line.len() - (self.beats.len() - len)) / len;
        self.rounds((round + 1).min(most));
    }

    /// They break off at `t`: the rest of this round without a pause, so that
    /// the glass is put down, then away.
    pub fn hurry(&mut self, t: f32) {
        self.leave(t);
        let n = self.line.partition_point(|l| l.1 <= t).max(1) - 1;
        let mut then = t.max(self.line[n].1 + self.beats[self.line[n].0].go) + 0.05;
        for (i, start) in &mut self.line[n + 1..] {
            *start = then.min(*start);
            then = *start + self.beats[*i].go + 0.05;
        }
        self.end = then.min(self.end);
    }

    fn rounds(&mut self, n: usize) {
        self.line.clear();
        let last = self.beats.len() - 1;
        let order: Vec<usize> = match self.knack.again {
            // One further on, as the first beat is the plain standing.
            Some([a, b]) => (0..=a)
                .chain((0..n.max(1)).flat_map(|_| a + 1..=b + 1))
                .chain(b + 2..=last)
                .collect(),
            None => (0..=last).collect(),
        };
        let mut t = 0.0;
        for (n, i) in order.into_iter().enumerate() {
            self.line.push((i, t));
            t += self.beats[i].go + self.beats[i].stay * self.pace(n);
        }
        self.end = t;
    }

    fn dice(&self, a: u32, b: u32) -> f32 {
        let mut x = self.seed.wrapping_mul(0x9E37_79B9)
            ^ a.wrapping_mul(0x85EB_CA6B)
            ^ b.wrapping_mul(0xC2B2_AE35);
        x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
        x = (x ^ (x >> 12)).wrapping_mul(0x297A_2D39);
        ((x ^ (x >> 15)) & 0xFFFF) as f32 / 65535.0
    }

    /// Nobody does the same thing twice in the same time.
    fn pace(&self, n: usize) -> f32 {
        0.8 + 0.45 * self.dice(n as u32, 3)
    }

    /// The body `t` seconds after they stood at their spot.
    pub fn at(&self, t: f32, out: &mut Now) {
        let t = t.clamp(0.0, self.end);
        let (was, i, u, stay, since) = self.locate(t);
        let beat = &self.beats[i];
        (out.beat, out.cue) = (i, if u < 1.0 { Cue::None } else { beat.cue });
        out.into = if u < 1.0 || stay <= 0.0 {
            0.0
        } else {
            ((since - beat.go) / stay).min(1.0)
        };

        let s = self.moving(was, i, u, t);
        self.frame(&s, &mut out.body);
        self.finish_pose(was, i, u, t, since, &s, out);
    }

    /// Like [`Self::at`], stepping waist, back and neck give over `dt` seconds.
    /// Seeks, non-finite inputs, large frame spikes, and teleports reset give safely.
    pub fn step(&mut self, dt: f32, t: f32, out: &mut Now) {
        let t = if t.is_finite() { t.clamp(0.0, self.end) } else { 0.0 };
        let (was, i, u, stay, since) = self.locate(t);
        let beat = &self.beats[i];
        (out.beat, out.cue) = (i, if u < 1.0 { Cue::None } else { beat.cue });
        out.into = if u < 1.0 || stay <= 0.0 {
            0.0
        } else {
            ((since - beat.go) / stay).min(1.0)
        };

        let s = self.moving(was, i, u, t);
        self.frame(&s, &mut out.body);
        if let Some(give) = &mut self.give {
            if dt.is_finite() && dt > 0.0 {
                let root = out.body.pos[0];
                let jumped = !root.is_finite()
                    || dt > 0.25
                    || self.give_at.is_some_and(|(prev_t, prev_root)| {
                        t < prev_t
                            || (t - prev_t - dt).abs() > 0.25
                            || prev_root.distance_squared(root) > (12.0 * dt).max(1.0).powi(2)
                    });
                if jumped {
                    give.reset();
                }
                if root.is_finite() && dt <= 0.25 {
                    self.give_at = Some((t, root));
                    let base = give.much;
                    give.much = base * (1.0 - s.fixed.max(s.lies)).clamp(0.0, 1.0);
                    give.rides(dt, &self.one, &mut out.body);
                    give.much = base;
                } else {
                    self.give_at = root.is_finite().then_some((t, root));
                }
            }
        }
        self.finish_pose(was, i, u, t, since, &s, out);
    }

    fn locate(&self, t: f32) -> (usize, usize, f32, f32, f32) {
        let n = self.line.partition_point(|l| l.1 <= t).max(1) - 1;
        let (i, start) = self.line[n];
        let was = if n == 0 { i } else { self.line[n - 1].0 };
        let beat = &self.beats[i];
        let since = t - start;
        let u = if beat.go > 0.0 {
            (since / beat.go).min(1.0)
        } else {
            1.0
        };
        let stay = beat.stay * self.pace(n);
        (was, i, u, stay, since)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_pose(&self, was: usize, i: usize, u: f32, t: f32, since: f32, s: &Stance, out: &mut Now) {
        let beat = &self.beats[i];
        (out.lips, out.meets) = (self.mouth(&out.body), s.fixed);
        // Hands set off a little after the body and arrive with it; the one
        // with less to do goes first.
        out.items.clear();
        out.items.extend(self.shelf());
        for hand in 0..2 {
            self.hand([was, i], hand, u, out);
            if let Some(held) = &mut out.held[hand] {
                let at = |i: usize| {
                    if matches!(self.beats[i].hands[hand], Hand::Drink { .. }) {
                        1.0
                    } else {
                        0.0
                    }
                };
                held.lips = at(was) + (at(i) - at(was)) * ease(u);
            }
        }
        // A sip is ready before the glass is there.
        let sip = |b: &Beat| match (b.cue, b.face) {
            (Cue::Swallow, _) => [0.16, 0.45],
            (Cue::Draw | Cue::Light, _) => [0.03, 0.55],
            (Cue::BreatheOut, _) => [0.10, 0.75],
            (Cue::Talk, _) => [0.20, 0.25],
            _ => [0.0; 2],
        };
        let (a, b, e) = (sip(&self.beats[was]), sip(beat), ease(u));
        out.jaw = a[0] + (b[0] - a[0]) * e;
        out.purse = a[1] + (b[1] - a[1]) * e;
        let (fa, fb) = (self.beats[was].mood.feels(), beat.mood.feels());
        out.mood = if u < 0.5 {
            self.beats[was].mood
        } else {
            beat.mood
        };
        for k in 0..out.affect.len() {
            let v = fa[k] + (fb[k] - fa[k]) * e;
            out.affect[k] = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        }
        if out.cue == Cue::Swallow {
            // The jaw closes with each gulp.
            out.jaw *= 0.55 + 0.45 * ((since - beat.go) * TAU / 0.85).cos();
        }
        if out.cue == Cue::Talk {
            // Between four and five syllables a second, no two alike.
            let (fast, slow) = ((t * TAU * 4.5).sin(), (t * TAU * 1.7).sin());
            out.jaw *= 0.5 + 0.3 * fast + 0.2 * slow * fast;
            out.purse *= 0.5 + 0.5 * (t * TAU * 1.1).sin();
        }
        out.look = match beat.face {
            Face::Ahead => None,
            Face::At(p) | Face::Lips(p) => Some(p),
        };
    }

    // ---- the body -----------------------------------------------------

    /// The body on its way from one beat to the next.
    fn moving(&self, was: usize, is: usize, u: f32, t: f32) -> Stance {
        let (a, b) = (&self.stances[was], &self.stances[is]);
        let part = |from: f32, to: f32| ease((u - from) / (to - from));
        let up = a.sits != b.sits;
        // The eyes lead, the trunk follows, unless the lips have a goal.
        let head = if b.fixed > 0.0 || a.fixed > 0.0 {
            part(0.0, 1.0)
        } else {
            part(0.0, 0.75)
        };
        let mut s = a.toward(b, part(0.0, 1.0));
        s.head = a.head.lerp(b.head, head);
        if up {
            // Onto a seat: a foot goes up, the hips over the edge, the other
            // foot follows. Down again the other way round.
            let on = b.sits > a.sits;
            let hips = if on {
                part(0.12, 0.86)
            } else {
                part(0.10, 0.84)
            };
            s.hips = a.hips.lerp(b.hips, hips);
            let (low, high) = if on {
                (a.hips.y, b.hips.y)
            } else {
                (b.hips.y, a.hips.y)
            };
            s.hips.y +=
                (0.02 + 0.5 * (low - high).max(0.0)).min(0.05) * (hips * (1.0 - hips) * 4.0);
            // The chest goes forward to carry the weight over.
            s.bend.x += 0.22 * (hips * (1.0 - hips) * 4.0);
        }
        for k in 0..2 {
            let way = a.soles[k].distance(b.soles[k]);
            if way < 1e-3 {
                continue;
            }
            // One foot after the other, over an arc; into bed the one on that side first.
            let first = usize::from(up && b.lies > 0.0 && b.hips.x < a.hips.x);
            let v = if k == first {
                part(0.05, 0.60)
            } else {
                part(0.40, 0.95)
            };
            s.soles[k] = a.soles[k].lerp(b.soles[k], v)
                + Vec3::Y * ((0.03 + 0.15 * way).min(0.07) * 4.0 * v * (1.0 - v));
        }
        // Breath and weight never stop.
        let free = 1.0 - s.fixed;
        let own = self.dice(1, 9) * TAU;
        let breath = (t * TAU / (3.5 + 0.9 * self.dice(2, 9)) + own).sin();
        let sway = (t * TAU / (5.0 + 2.0 * self.dice(3, 9)) + 2.0 * own).sin()
            + 0.5 * (t * TAU / 8.7 + own).sin();
        let k = self.one.build.size;
        s.bend += Vec3::new(
            -0.008 * breath,
            -0.012 * sway * (1.0 - 0.4 * s.sits),
            0.010 * sway,
        ) * free;
        s.hips.x += 0.008 * sway * (1.0 - s.sits) * free * k;
        s.head += Vec3::new(
            0.05 * (t * TAU / 9.3 + own).sin() * sway,
            0.012 * breath,
            0.0,
        ) * free;
        s
    }

    /// Trunk, legs and head of a stance; arms hang as in the T-pose.
    fn frame(&self, s: &Stance, g: &mut Globals) {
        let (b, j) = (&self.one.build, &self.one.joints);
        let mut rot = vec![Quat::IDENTITY; b.sk.names.len()];
        // Standing people bow from the hips, sitting ones from the back too.
        let shares = [0.42 - 0.12 * s.sits, 0.18, 0.20, 0.20];
        for (i, share) in j.trunk.into_iter().zip(shares) {
            let v = s.bend
                * if i == j.trunk[0] {
                    shares[0]
                } else {
                    share / (1.0 - shares[0]) * (1.0 - shares[0])
                };
            rot[i] = Quat::from_rotation_y(v.z)
                * Quat::from_rotation_z(-v.y)
                * Quat::from_rotation_x(v.x);
        }
        // The whole trunk goes back.
        let back = Quat::from_rotation_x(-(FRAC_PI_2 - s.rise) * s.lies);
        rot[j.trunk[0]] = back * rot[j.trunk[0]];
        // Never higher than the legs reach.
        let mut hips = s.hips;
        let leg = (0.43 + 0.41) * 0.992 * b.size;
        let heel = ANKLE + (0.055 - ANKLE) * s.lies;
        for k in 0..2 {
            let side = [1.0, -1.0][k];
            let ankle = s.soles[k] + Vec3::Y * heel * b.size;
            let from = hips + rot[j.trunk[0]] * Vec3::new(0.085 * side, -0.05, 0.0) * b.size;
            let flat = Vec3::new(from.x - ankle.x, 0.0, from.z - ankle.z).length_squared();
            let top = ankle.y + (leg * leg - flat).max(0.0).sqrt();
            if s.lies == 0.0 {
                hips.y -= (from.y - top).max(0.0);
            }
        }
        b.sk.fk(hips, &rot, g);
        for (k, leg) in j.legs.iter().enumerate() {
            let side = [1.0, -1.0][k];
            let ankle = s.soles[k] + Vec3::Y * heel * b.size;
            // Knees fall apart a little on a seat.
            let out = Quat::from_rotation_y((0.14 + 0.10 * s.sits) * side);
            // In bed the knees are up, and the toes fall to the side.
            let knee = (out * Vec3::Z).lerp(Vec3::new(0.35 * side, 1.0, 0.0), s.lies);
            self.one.limb(*leg, ankle, knee, Vec3::NEG_Y, Vec3::Z, g);
            let foot = Quat::from_rotation_y(0.30 * side) * Quat::from_rotation_x(-1.05);
            self.one.set(leg[2], out.slerp(foot, s.lies), g);
        }
        let want = back
            * Quat::from_rotation_y(s.head.x)
            * Quat::from_rotation_z(-s.head.z)
            * Quat::from_rotation_x(s.head.y);
        for (i, share) in j.neck.into_iter().zip([0.35, 0.5, 1.0]) {
            let q = want * g.rot[i].inverse();
            self.one.rules.spin(g, i, Quat::IDENTITY.slerp(q, share));
        }
    }

    fn mouth(&self, g: &Globals) -> Vec3 {
        let head = self.one.joints.neck[2];
        g.pos[head] + g.rot[head] * self.lips
    }

    /// The easiest body that does what beat `i` asks.
    fn stance(&self, i: usize) -> Stance {
        let (beat, k) = (&self.beats[i], self.one.build.size);
        let plain = [0, 1].map(|f| Vec3::new([0.10, -0.10][f] * k, 0.0, 0.0));
        let mut s = Stance {
            bend: Vec3::X * 0.02 + beat.bend,
            soles: [0, 1].map(|f| beat.feet[f].unwrap_or(plain[f])),
            ..Stance::default()
        };
        match beat.weight {
            Weight::Feet(off) => {
                s.hips = Vec3::new(off.x, STAND * k - off.y, off.z - 0.16 * s.bend.x * k)
            }
            Weight::Seat(top) => {
                s.hips = top + Vec3::new(0.0, SEAT * k, -0.02 * k);
                s.sits = 1.0;
                s.bend.x += 0.05;
            }
            Weight::Bed(at, rise) => {
                s.hips = at + Vec3::Y * SEAT * k;
                (s.sits, s.lies, s.rise) = (1.0, 1.0, rise);
                for (f, sole) in s.soles.iter_mut().enumerate() {
                    if beat.feet[f].is_none() {
                        *sole = at + Vec3::new([0.13, -0.13][f], 0.0, 0.875) * k;
                    }
                }
            }
        }
        match beat.face {
            Face::Ahead => s.head.y = 0.03,
            Face::At(_) => {}
            Face::Lips(p) => {
                s.fixed = 1.0;
                self.bow_to(p, &mut s);
            }
        }
        if i == 0 || i + 1 == self.beats.len() {
            s.hips += self.knack.enter;
            s.soles.iter_mut().for_each(|p| *p += self.knack.enter);
        }
        self.come_near(i, &mut s);
        if let Face::At(p) = beat.face {
            let mut g = Globals::default();
            for _ in 0..3 {
                self.frame(&s, &mut g);
                let to = (p - self.one.eyes(&g)).normalize_or(Vec3::Z);
                let to = Quat::from_rotation_x((FRAC_PI_2 - s.rise) * s.lies) * to;
                // The eyes do some of it.
                s.head.x = 0.8 * to.x.atan2(to.z).clamp(-1.2, 1.2);
                s.head.y = 0.75 * (-to.y.asin()).clamp(-0.6, 0.9);
            }
        }
        s
    }

    /// Leans in, from the hips and with the seat, until no arm has to
    /// stretch for what it is to hold.
    fn come_near(&self, i: usize, s: &mut Stance) {
        if s.fixed > 0.0 {
            return;
        }
        let sk = &self.one.build.sk;
        let mut g = Globals::default();
        let mut best = (f32::INFINITY, *s);
        for scoot in 0..=if s.sits > 0.0 { 4 } else { 0 } {
            for bow in 0..=16 {
                for turn in -3..=3 {
                    let (z, b, w) = (scoot as f32 * 0.03, bow as f32 * 0.04, turn as f32 * 0.07);
                    let mut v = *s;
                    v.bend += Vec3::new(b, 0.0, w);
                    v.hips.z += z - 0.16 * b * self.one.build.size * (1.0 - s.sits);
                    let mut c = 0.9 * z + 0.8 * b + 0.5 * w.abs();
                    if c >= best.0 {
                        continue;
                    }
                    self.frame(&v, &mut g);
                    for hand in 0..2 {
                        if !matches!(
                            self.beats[i].hands[hand],
                            Hand::On { .. } | Hand::Take(_) | Hand::Carry { .. }
                        ) {
                            continue;
                        }
                        let [_, arm, fore, wrist] = self.one.joints.arms[hand];
                        let long = sk.offsets[fore].length() + sk.offsets[wrist].length();
                        let far =
                            g.pos[arm].distance(self.aim(i, hand, Habit::default(), &g).wrist);
                        c += 30.0 * (far - 0.90 * long).max(0.0);
                    }
                    if c < best.0 {
                        best = (c, v);
                    }
                }
            }
        }
        *s = best.1;
    }

    /// Bows until the lips are at `p`: how far the back, the knees, the hips
    /// and the head each go is whatever is easiest.
    fn bow_to(&self, p: Vec3, s: &mut Stance) {
        let from = *s;
        let k = self.one.build.size;
        let sits = from.sits;
        let mut g = Globals::default();
        // Bow, knees, hips back beyond balance, head down, lean.
        let put = |v: [f32; 5]| Stance {
            bend: Vec3::new(v[0], v[4], from.bend.z),
            hips: from.hips
                + Vec3::new(
                    0.0,
                    -v[1],
                    -0.17 * k * (v[0] - from.bend.x) * (1.0 - sits) + v[2],
                ) * if sits > 0.0 { Vec3::ZERO } else { Vec3::ONE },
            head: Vec3::new(0.0, v[3], v[4]),
            ..from
        };
        let mut cost = |v: [f32; 5]| {
            self.frame(&put(v), &mut g);
            let off = self.mouth(&g).distance(p);
            // Lips over water look down at it.
            let down = v[0] * 0.75 + 0.18;
            60.0 * off.min(0.05)
                + 14.0 * off
                + 0.55 * v[0] * v[0]
                + 22.0 * v[1] * v[1]
                + 2.6 * v[1].abs()
                + 25.0 * v[2] * v[2]
                + 1.3 * (v[3] - down).powi(2)
                + 2.0 * v[4] * v[4]
        };
        let mut best = [from.bend.x.max(0.4), 0.0, 0.0, 0.5, 0.0];
        let mut least = cost(best);
        let least_of = [-0.1, 0.0, -0.12, -0.3, -0.25];
        let most_of = [1.35, 0.30, 0.12, 1.25, 0.25];
        for step in [1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015] {
            for _ in 0..6 {
                let before = least;
                for i in 0..5 {
                    for way in [-1.0, 1.0] {
                        let mut v = best;
                        v[i] = (v[i] + way * step * [0.3, 0.08, 0.05, 0.3, 0.1][i])
                            .clamp(least_of[i], most_of[i]);
                        // Back and knees trade against each other.
                        for swap in [None, Some(1), Some(3)] {
                            let mut w = v;
                            if let Some(j) = swap.filter(|j| *j != i) {
                                w[j] = (w[j] - way * step * [0.0, 0.06, 0.0, 0.25][j])
                                    .clamp(least_of[j], most_of[j]);
                            }
                            let c = cost(w);
                            if c < least {
                                (least, best) = (c, w);
                            }
                        }
                    }
                }
                if before - least < 1e-5 {
                    break;
                }
            }
        }
        *s = put(best);
    }

    // ---- hands --------------------------------------------------------

    /// Where a hand is to be in beat `i`, for a body as it is in `g`.
    fn aim(&self, i: usize, hand: usize, habit: Habit, g: &Globals) -> Aim {
        let k = self.one.build.size;
        let side = [1.0, -1.0][hand];
        let pole = Vec3::new(0.55 * side, -1.0, -0.35);
        match self.beats[i].hands[hand] {
            Hand::Easy if match self.beats[i].weight {
                Weight::Seat(_) => true,
                Weight::Bed(_, rise) => rise > 0.8,
                Weight::Feet(_) => false,
            } => {
                // On the thigh, near the knee.
                let [thigh, knee, _] = self.one.joints.legs[hand];
                let along = (g.pos[knee] - g.pos[thigh]).normalize();
                let up = Vec3::Y.reject_from_normalized(along).normalize();
                let at = g.pos[thigh].lerp(g.pos[knee], 0.66) + up * (0.072 * k);
                self.one.palm_on(
                    hand,
                    at,
                    -up,
                    along - Vec3::X * 0.25 * side,
                    Vec3::new(0.8 * side, -0.2, -0.6),
                )
            }
            Hand::Easy => self.one.gesture(hand, Sign::Rest, habit.swing, g),
            Hand::On { at, faces, fingers } => {
                let fingers = Quat::from_axis_angle(faces.normalize(), habit.round) * fingers;
                self.one.swung(
                    hand,
                    self.one.palm_on(hand, at, faces, fingers, pole),
                    habit.swing,
                    g,
                )
            }
            Hand::Sling => {
                let (wrist, pole) = crate::reflex::in_a_sling(&self.one.build.sk, g, hand).unwrap_or_default();
                let fore = g.rot[self.one.joints.trunk[3]];
                // The palm on the belly, the fingers on as the forearm goes.
                let (faces, fingers) = (fore * Vec3::new(-0.25 * side, -0.15, -1.0), fore * Vec3::new(-side, 0.0, 0.35));
                Aim { wrist, palm: 0.0, ..self.one.palm_on(hand, wrist, faces, fingers, pole) }
            }
            Hand::Pocket => {
                let hips = self.one.joints.trunk[0];
                let q = g.rot[hips];
                let at = g.pos[hips] + q * Vec3::new(0.155 * side, -0.02, 0.06) * k;
                self.one.palm_on(
                    hand,
                    at,
                    q * Vec3::new(-side, 0.0, -0.1),
                    q * Vec3::new(-0.1 * side, -1.0, 0.25),
                    Vec3::new(0.7 * side, 0.0, -1.0),
                )
            }
            Hand::Keep {
                at, faces, fingers, ..
            } => {
                let [hips, _, _, chest] = self.one.joints.trunk;
                // Turns with them, but does not bow with them.
                let yaw = Quat::from_rotation_y(crate::skeleton::yaw_of(
                    g.rot[hips].slerp(g.rot[chest], 0.6),
                ));
                let own = |v: Vec3| yaw * Vec3::new(v.x * side, v.y, v.z);
                let aim = self.one.palm_on(
                    hand,
                    Vec3::ZERO,
                    own(faces),
                    own(fingers),
                    own(Vec3::new(0.45, -1.0, -0.6)),
                );
                let wrist = g.pos[self.one.joints.arms[hand][1]] + own(at) * k;
                self.one.swung(
                    hand,
                    Aim {
                        wrist,
                        palm: 0.0,
                        ..aim
                    },
                    habit.swing,
                    g,
                )
            }
            Hand::Take(item) | Hand::Carry { item, .. } | Hand::Drink { item, .. } => {
                let lies = self.lies(i, hand, g).unwrap_or_default();
                self.on_item(hand, item, &lies, habit, g)
            }
        }
    }

    /// The hand that has an item where it lies.
    fn on_item(&self, hand: usize, item: usize, lies: &Lies, habit: Habit, g: &Globals) -> Aim {
        let it = &self.knack.items[item];
        let side = [1.0, -1.0][hand];
        let pole = Vec3::new(0.75 * side, -1.0, -0.30);
        let at = lies.at + lies.turn * it.grip;
        let aim = if it.pinch {
            // Its near end sticks out of the palm; the fingers go up and across.
            let near = lies.turn * (it.lips - it.grip).normalize_or(Vec3::NEG_Z);
            let q = Quat::from_axis_angle(near, -habit.round * side);
            let fingers = q * Vec3::new(-0.45 * side, 1.0, 0.0)
                .reject_from_normalized(near)
                .normalize_or(Vec3::Y);
            let aim = self.one.palm_on(hand, at, near, fingers, pole);
            Aim {
                wrist: at - aim.turn * self.pinch[hand],
                palm: 0.0,
                ..aim
            }
        } else {
            let up = lies.turn * Vec3::Y;
            let q = Quat::from_axis_angle(up, habit.round * side);
            let faces = q * Vec3::new(-side, 0.0, 0.0)
                .reject_from_normalized(up)
                .normalize_or(Vec3::Z);
            let fingers = q * Vec3::Z.reject_from_normalized(up).normalize_or(Vec3::Y);
            let fingers = fingers * habit.tilt.cos() + up * habit.tilt.sin();
            self.one
                .palm_on(hand, at - faces * it.radius, faces, fingers, pole)
        };
        self.one.swung(hand, aim, habit.swing, g)
    }

    /// Where the item in a hand is to be in beat `i`.
    fn lies(&self, i: usize, hand: usize, g: &Globals) -> Option<Lies> {
        Some(match self.beats[i].hands[hand] {
            Hand::Take(item) => Lies {
                at: self.knack.items[item].rest.unwrap_or_default(),
                turn: Quat::IDENTITY,
                hidden: false,
            },
            Hand::Carry { at, tip, .. } => Lies {
                at,
                turn: Quat::from_rotation_x(-tip),
                hidden: false,
            },
            Hand::Drink { item, tip } => {
                let head = g.rot[self.one.joints.neck[2]];
                // Level with the lips and square to the face.
                let yaw = crate::skeleton::yaw_of(head);
                let turn = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-tip);
                Lies {
                    at: self.mouth(g) - turn * self.knack.items[item].lips,
                    turn,
                    hidden: false,
                }
            }
            _ => return None,
        })
    }

    fn has(&self, i: usize, hand: usize) -> Option<usize> {
        match self.beats[i].hands[hand] {
            Hand::Take(n)
            | Hand::Carry { item: n, .. }
            | Hand::Keep { item: n, .. }
            | Hand::Drink { item: n, .. } => Some(n),
            _ => None,
        }
    }

    /// The way round a thing and the elbow that are easiest in beat `i`, and
    /// in every other beat in which the hand is to be in the same place: a
    /// hand that stays somewhere does not turn there.
    fn habit(&self, i: usize, hand: usize) -> Habit {
        let does = self.beats[i].hands[hand];
        let (rounds, usual): (&[f32], f32) = match does {
            Hand::Take(_) | Hand::Carry { .. } | Hand::Drink { .. } => {
                (&[-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2, 1.5], 0.3)
            }
            Hand::On { .. } => (&[-1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6], 0.0),
            _ => (&[0.0], 0.0),
        };
        let stays = matches!(
            does,
            Hand::On { .. } | Hand::Take(_) | Hand::Carry { .. } | Hand::Keep { .. }
        );
        let bodies: Vec<(usize, Globals)> = (0..self.beats.len())
            .filter(|n| *n == i || stays && self.beats[*n].hands[hand] == does)
            .map(|n| {
                let mut g = Globals::default();
                self.frame(&self.stances[n], &mut g);
                (n, g)
            })
            .collect();
        let mut room = Globals::default();
        let mut best = (f32::INFINITY, Habit::default());
        // Only on the way to the lips: on a table the arm comes in level.
        let tilts: &[f32] = match does {
            Hand::Drink { item, .. } if !self.knack.items[item].pinch => &[0.0, 0.2, 0.4, 0.55],
            _ => &[0.0],
        };
        for (&round, &tilt) in rounds.iter().flat_map(|r| tilts.iter().map(move |t| (r, t))) {
            for n in -6..=6 {
                let h = Habit {
                    round,
                    swing: n as f32 * 0.2,
                    tilt,
                };
                let mut c = 0.12 * h.swing.abs() + 0.15 * (round - usual).abs() + 0.15 * tilt;
                for (n, g) in &bodies {
                    let share = 1.0 / bodies.len() as f32;
                    let aim = self.aim(*n, hand, h, g);
                    c += share * self.one.effort(hand, aim, g, &mut room);
                    if matches!(self.beats[*n].hands[hand], Hand::Drink { .. }) {
                        // A wrist that does not get there has the rim beside
                        // the mouth, a hand's breadth further up.
                        let wrist = self.one.joints.arms[hand][3];
                        let off = room.pos[wrist].distance(aim.wrist) + 0.1 * room.rot[wrist].angle_between(aim.turn);
                        c += share * 60.0 * off;
                    }
                    c += share * 25.0 * self.inside(hand, &room);
                    // Nobody keeps an elbow jammed against the ribs.
                    let tight = (self.airy(*n, hand) + 0.08 - self.one.splay(hand, &room)).max(0.0);
                    c += share * (4.0 * tight + 16.0 * tight * tight);
                    // An arm held up gets heavy.
                    let [_, arm, elbow, _] = self.one.joints.arms[hand];
                    let up = room.pos[elbow].y - room.pos[arm].y + 0.14 * self.one.build.size;
                    c += share * (6.0 * up.max(0.0) + 40.0 * up.max(0.0).powi(2));
                }
                if c < best.0 {
                    best = (c, h);
                }
            }
        }
        best.1
    }

    /// How far out from the ribs an upper arm at ease is in beat `i`, at
    /// least ([`One::splay`]).
    fn airy(&self, i: usize, hand: usize) -> f32 {
        match self.beats[i].hands[hand] {
            Hand::Drink { item, .. } if !self.held_by_two(i) => if self.knack.items[item].pinch { 0.20 } else { 0.30 },
            Hand::Pocket | Hand::Easy | Hand::Sling => 0.05,
            _ => 0.10,
        }
    }

    fn held_by_two(&self, i: usize) -> bool {
        self.beats[i].hands.iter().all(|h| matches!(h, Hand::Drink { .. }))
    }

    /// How far the arm is inside the solid parts, summed along it.
    fn inside(&self, hand: usize, g: &Globals) -> f32 {
        let [_, arm, fore, wrist] = self.one.joints.arms[hand];
        let k = self.one.build.size;
        let mut sum = 0.0;
        for (a, b, thick) in [(arm, fore, 0.042), (fore, wrist, 0.032)] {
            for n in 1..=6 {
                sum += (thick * k - self.room(g.pos[a].lerp(g.pos[b], n as f32 / 6.0))).max(0.0);
            }
        }
        sum
    }

    /// How far `p` is from everything solid (negative inside).
    #[must_use]
    pub fn room(&self, p: Vec3) -> f32 {
        self.knack
            .solid
            .iter()
            .map(|[a, b]| {
                let (mid, half) = (a.midpoint(*b), (*b - *a) * 0.5);
                let d = (p - mid).abs() - half;
                d.max(Vec3::ZERO).length() + d.max_element().min(0.0)
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// How far out of the way a hand has to go from beat to beat so that it
    /// neither strains nor brushes against anything.
    fn lift(&mut self, [was, is]: [usize; 2], hand: usize, now: &mut Now) -> f32 {
        let does = |i: usize| self.beats[i].hands[hand];
        let far = |h: Hand| matches!(h, Hand::Take(_) | Hand::On { .. });
        if does(was) == does(is) || !(far(does(was)) || far(does(is))) {
            return 1.0;
        }
        let mut best = (f32::INFINITY, 1.0);
        for lift in [1.0, 0.8, 0.6, 0.4, 0.1, 1.3, 1.6, 2.0] {
            self.lifts.push(([was, is], [lift; 2]));
            let mut worst = 0.2 * (lift - 1.0f32).abs();
            let mut last: Option<[Vec3; 2]> = None;
            for n in 1..STEPS {
                let u = n as f32 / STEPS as f32;
                self.frame(&self.moving(was, is, u, 0.0), &mut now.body);
                now.items = self.shelf();
                self.hand([was, is], hand, u, now);
                let [_, _, elbow, wrist] = self.one.joints.arms[hand].map(|j| now.body.pos[j]);
                let way = last
                    .replace([elbow, wrist])
                    .map_or(0.0, |l| l[0].distance(elbow).max(l[1].distance(wrist)));
                worst += (way * STEPS as f32 / self.beats[is].go.max(0.1) - 1.6).max(0.0);
                let pain: f32 = self.one.joints.arms[hand]
                    .iter()
                    .map(|j| self.one.rules.pain(&now.body, *j))
                    .fold(0.0, f32::max);
                worst += 0.1 * pain
                    + pain.powi(4)
                    + 300.0 * self.inside(hand, &now.body).powi(2)
                    + 2.0 * self.inside(hand, &now.body);
            }
            self.lifts.pop();
            if worst < best.0 {
                best = (worst, lift);
            }
        }
        best.1
    }

    /// The items where they are when nobody has them.
    fn shelf(&self) -> Vec<Lies> {
        self.knack
            .items
            .iter()
            .map(|k| Lies {
                at: k.rest.unwrap_or_default(),
                turn: Quat::IDENTITY,
                hidden: k.rest.is_none(),
            })
            .collect()
    }

    /// A hand so far (`u`, 0..1) on its way from beat to beat.
    fn hand(&self, [was, is]: [usize; 2], hand: usize, u: f32, out: &mut Now) {
        // Up onto a seat before anything is reached for, and down from it
        // with the hands already free.
        let (sat, sits) = (self.stances[was].sits, self.stances[is].sits);
        let (from, to) = match self.beats[was].hands[hand] {
            _ if sits > sat => (0.52, 1.0),
            _ if sits < sat => (0.0, 0.72),
            Hand::Easy => (0.0, 1.0),
            _ => (0.10, 1.0),
        };
        let u = ((u - from) / (to - from)).clamp(0.0, 1.0);
        let (a, b) = (self.habits[was][hand], self.habits[is][hand]);
        let share = ease(u);
        let (had, has) = (self.has(was, hand), self.has(is, hand));
        let g = out.body.clone();
        let easy = Fingers {
            curl: 0.28,
            ..Fingers::default()
        };
        let look = |i: usize| match self.beats[i].hands[hand] {
            Hand::On { .. } => Fingers { curl: 0.10, ..easy },
            Hand::Pocket => Fingers { curl: 0.45, ..easy },
            _ => easy,
        };
        let (f, to) = (look(was), look(is));
        out.fingers[hand] = Fingers {
            curl: f.curl + (to.curl - f.curl) * share,
            ..easy
        };
        out.held[hand] = None;
        let pocket = |i: usize| self.beats[i].hands[hand] == Hand::Pocket;

        if let (Some(item), true) = (has, had == has) {
            // The thing itself goes from place to place, level, and the hand
            // with it.
            let (Some(from), Some(to)) = (self.lies(was, hand, &g), self.lies(is, hand, &g)) else {
                // To or from where the hand has it at ease: the hand leads.
                let way = [
                    (self.aim(was, hand, a, &g), 1.0),
                    (self.aim(is, hand, b, &g), share),
                ];
                self.one.arm_along(hand, &way, &mut out.body);
                self.holds(hand, item, a.tilt + (b.tilt - a.tilt) * share, 1.0, out);
                return;
            };
            let far = from.at.distance(to.at);
            let mut lies = Lies {
                at: from.at.lerp(to.at, share),
                turn: from.turn.slerp(to.turn, ease(u * 1.6 - 0.6)),
                hidden: false,
            };
            if to.turn.angle_between(Quat::IDENTITY) < from.turn.angle_between(Quat::IDENTITY) {
                // Upright first, then down.
                lies.turn = from.turn.slerp(to.turn, ease(u * 1.6));
            }
            // Up and a little out, not straight through what is between.
            lies.at += Vec3::new(0.0, 0.10, 0.05) * far * (share * (1.0 - share) * 4.0);
            let habit = Habit {
                round: a.round + (b.round - a.round) * share,
                swing: a.swing + (b.swing - a.swing) * share,
                tilt: a.tilt + (b.tilt - a.tilt) * share,
            };
            let aim = self.on_item(hand, item, &lies, habit, &g);
            self.one.arm(hand, aim, &mut out.body);
            self.holds(hand, item, habit.tilt, 1.0, out);
            return;
        }
        let from = self.aim(was, hand, a, &g);
        let to = self.aim(is, hand, b, &g);
        if self.beats[was].hands[hand] == self.beats[is].hands[hand] {
            self.one
                .arm_along(hand, &[(from, 1.0), (to, share)], &mut out.body);
            return;
        }
        let lift = self
            .lifts
            .iter()
            .find(|l| l.0 == [was, is])
            .map_or(1.0, |l| l.1[hand]);
        // To something, or away from it, in from above and behind, so that
        // nothing is brushed off the table.
        let over = |aim: Aim, i: usize| {
            let off = match self.beats[i].hands[hand] {
                Hand::Take(_) => Vec3::new(0.0, 0.12, -0.16),
                Hand::On { faces, .. } => {
                    let (faces, flat) = (faces.normalize(), (-faces.normalize().y).max(0.0));
                    faces * (-0.06 - 0.10 * flat) - Vec3::Z * (0.14 * flat)
                }
                _ => return None,
            };
            Some(Aim {
                wrist: aim.wrist + off * lift,
                ..aim
            })
        };
        let mut way = vec![(from, 1.0)];
        if let Some(o) = over(from, was) {
            way.push((o, ease(u * 2.6)));
        }
        if let Some(o) = over(to, is) {
            way.push((o, ease(u * 1.35)));
            way.push((to, ease(u * 2.2 - 1.2)));
        } else {
            way.push((
                to,
                if way.len() > 1 {
                    ease(u * 1.25 - 0.25)
                } else {
                    share
                },
            ));
        }
        self.one.arm_along(hand, &way, &mut out.body);
        if let Some(item) = has {
            let out_of = pocket(was);
            if out_of {
                self.holds(hand, item, b.tilt, 1.0, out);
            } else {
                // The hand opens on the way and closes round it.
                out.fingers[hand].curl = 0.28 - 0.16 * ease(u * 3.0);
                self.near(hand, item, ease(u * 6.0 - 5.0), out);
            }
        } else if let Some(item) = had {
            if pocket(is) {
                self.holds(hand, item, a.tilt, 1.0, out);
                out.items[item].hidden |= u >= 1.0;
            } else {
                if self.knack.items[item].rest.is_none() {
                    // It stays where they put it.
                    let mut then = Now {
                        items: out.items.clone(),
                        ..Now::default()
                    };
                    self.frame(&self.stances[was], &mut then.body);
                    self.one.arm_along(
                        hand,
                        &[(self.aim(was, hand, a, &then.body), 1.0)],
                        &mut then.body,
                    );
                    self.holds(hand, item, a.tilt, 1.0, &mut then);
                    out.items[item] = then.items[item];
                }
                self.near(hand, item, 1.0 - ease(u * 6.0), out);
            }
        }
    }

    /// The hand has the item: the item goes where the hand really is.
    /// `tilt` as in [`Habit`].
    fn holds(&self, hand: usize, item: usize, tilt: f32, share: f32, out: &mut Now) {
        let it = &self.knack.items[item];
        let wrist = self.one.joints.arms[hand][3];
        let (p, q) = (out.body.pos[wrist], out.body.rot[wrist]);
        let palm = self.one.build.palms[hand];
        let (at, turn, along);
        if it.pinch {
            at = p + q * self.pinch[hand];
            let near = q * palm.faces;
            turn = Quat::from_rotation_arc((it.lips - it.grip).normalize_or(Vec3::NEG_Z), near);
            along = near;
        } else {
            at = p + q * (palm.at + palm.faces * it.radius);
            let square = Vec3::Z
                .reject_from_normalized(palm.faces)
                .reject_from_normalized(palm.fingers)
                .normalize_or(Vec3::Z);
            along = q * (square * tilt.cos() + palm.fingers * tilt.sin());
            turn = Quat::from_rotation_arc(Vec3::Y, along);
        }
        out.items[item] = Lies {
            at: at - turn * it.grip,
            turn,
            hidden: false,
        };
        out.held[hand] = Some(Held {
            item,
            at,
            along,
            radius: it.radius,
            pinch: it.pinch,
            share,
            lips: 0.0,
        });
    }

    fn near(&self, hand: usize, item: usize, share: f32, out: &mut Now) {
        let (it, lies) = (&self.knack.items[item], out.items[item]);
        out.held[hand] = Some(Held {
            item,
            at: lies.at + lies.turn * it.grip,
            along: lies.turn * Vec3::Y,
            radius: it.radius,
            pinch: it.pinch,
            share,
            lips: 0.0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knacks;

    fn all() -> Vec<Knack> {
        vec![
            knacks::drinking_fountain(0.97),
            knacks::bar(1.07, 3),
            knacks::smoke_break(0.75),
            knacks::cafe_table(vec![Place {
                at: Vec3::new(0.0, 0.0, 0.72),
                yaw: std::f32::consts::PI,
            }]),
            knacks::bench(0.50, 2),
            knacks::chair(0.46, 0.44),
            knacks::chat(1.15, true),
            knacks::chat(1.15, false),
            knacks::bed(0.64),
            knacks::placed("plaza bench", Some(Vec3::new(1.8, 0.88, 0.62))).unwrap(),
            knacks::placed("stone bench", Some(Vec3::new(1.5, 0.48, 0.55))).unwrap(),
            knacks::placed("stool", Some(Vec3::new(0.42, 0.48, 0.42))).unwrap(),
            knacks::placed("counter", Some(Vec3::new(2.2, 1.07, 0.70))).unwrap(),
            knacks::placed("fountain", Some(Vec3::new(0.45, 0.97, 0.50))).unwrap(),
            knacks::placed("ashtray", Some(Vec3::new(0.35, 0.75, 0.35))).unwrap(),
            knacks::placed("table", Some(Vec3::new(0.80, 0.76, 0.80))).unwrap(),
            knacks::placed("bed", Some(Vec3::new(1.60, 0.64, 2.05))).unwrap(),
        ]
    }

    const TALL: [f32; 4] = [1.55, 1.68, 1.80, 1.95];

    /// Every moment of every knack for people of every size.
    fn every(mut f: impl FnMut(&str, f32, &Using, f32, &Now)) {
        for k in all() {
            for h in TALL {
                let mut u = Using::new(&k, Able::plain(h), 11);
                u.stay(25.0);
                let mut now = Now::default();
                for i in 0..=(u.seconds() * 60.0) as usize {
                    let t = i as f32 / 60.0;
                    u.at(t, &mut now);
                    f(&k.id, h, &u, t, &now);
                }
            }
        }
    }

    /// The arm in the sling keeps still against the chest, and the cup still gets to the lips.
    #[test]
    fn an_arm_in_a_sling_stays_there() {
        for k in all() {
            for (h, arm) in [(1.62, 0), (1.62, 1), (1.85, 0), (1.85, 1)] {
                let mut u = Using::new(&k, Able { slung: Some(arm), ..Able::plain(h) }, 11);
                u.stay(25.0);
                let (mut now, mut drank, mut first) = (Now::default(), false, None);
                let mut last: Option<Vec<Vec3>> = None;
                for i in 0..=(u.seconds() * 30.0) as usize {
                    let t = i as f32 / 30.0;
                    u.at(t, &mut now);
                    let g = &now.body;
                    let [_, up, fore, wrist] = u.one.joints.arms[arm];
                    let bent = (g.pos[fore] - g.pos[up]).angle_between(g.pos[wrist] - g.pos[fore]).to_degrees();
                    assert!((60.0..125.0).contains(&bent), "{} {h} m at {t:.2} s: arm {arm} is bent {bent:.0} degrees", k.id);
                    let chest = u.one.joints.trunk[3];
                    let at = g.rot[chest].inverse() * (g.pos[wrist] - g.pos[up]);
                    let first = *first.get_or_insert(at);
                    assert!(at.distance(first) < 0.06, "{} {h} m at {t:.2} s: arm {arm} moved {:.3} m", k.id, at.distance(first));
                    assert!(now.held[arm].is_none());
                    if let Some(was) = last.replace(g.pos.clone()) {
                        let v = was.iter().zip(&g.pos).map(|(a, b)| a.distance(*b) * 30.0).fold(0.0, f32::max);
                        assert!(v < 3.2, "{} {h} m at {t:.2} s: something moves {v:.1} m/s", k.id);
                    }
                    if now.cue == Cue::Swallow && !now.items.is_empty() {
                        let l = &now.items[0];
                        let off = (l.at + l.turn * u.knack.items[0].lips).distance(now.lips);
                        assert!(off < 0.03, "{} {h} m at {t:.2} s: {off:.3} m off the lips", k.id);
                        drank = true;
                    }
                }
                assert!(drank || k.id != "cafe table", "{}: nobody drank", k.id);
            }
        }
    }

    #[test]
    fn lips_meet_what_they_drink() {
        every(|id, h, u, t, now| {
            if !matches!(now.cue, Cue::Swallow | Cue::Draw) {
                return;
            }
            let goal = match u.beats[now.beat].face {
                Face::Lips(p) => p,
                _ => {
                    let l = &now.items[0];
                    l.at + l.turn * u.knack.items[0].lips
                }
            };
            let off = goal.distance(now.lips);
            assert!(
                off < 0.015,
                "{id} {h} m at {t:.2} s: {off:.3} m off the lips"
            );
        });
    }

    #[test]
    fn nothing_jumps() {
        let mut last: Option<(f32, Globals, Vec<Lies>)> = None;
        every(|id, h, _, t, now| {
            if let Some((_, was, items)) = last.take().filter(|l| l.0 < t) {
                for (j, (a, b)) in was.pos.iter().zip(&now.body.pos).enumerate() {
                    let v = a.distance(*b) * 60.0;
                    assert!(
                        v < 2.6,
                        "{id} {h} m at {t:.2} s: joint {j} moves {v:.1} m/s"
                    );
                }
                for (a, b) in items
                    .iter()
                    .zip(&now.items)
                    .filter(|(a, b)| !a.hidden && !b.hidden)
                {
                    let v = a.at.distance(b.at) * 60.0;
                    assert!(v < 2.6, "{id} {h} m at {t:.2} s: an item moves {v:.1} m/s");
                }
            }
            last = Some((t, now.body.clone(), now.items.clone()));
        });
    }

    /// The bone in the middle of a forearm: the skin of one may press against
    /// an edge in passing.
    #[test]
    fn arms_stay_out_of_the_furniture() {
        every(|id, h, u, t, now| {
            for hand in 0..2 {
                let [_, _, fore, wrist] = u.one.joints.arms[hand];
                for n in 0..=6 {
                    let p = now.body.pos[fore].lerp(now.body.pos[wrist], n as f32 / 6.0);
                    let room = u.room(p);
                    assert!(
                        room > -0.02,
                        "{id} {h} m at {t:.2} s: arm {hand} is {room:.3} m inside"
                    );
                }
            }
        });
    }

    #[test]
    fn nothing_hurts() {
        every(|id, h, u, t, now| {
            for j in 0..now.body.pos.len() {
                let pain = u.one.rules.pain(&now.body, j);
                assert!(
                    pain < 1.15,
                    "{id} {h} m at {t:.2} s: {} hurts {pain:.2}",
                    u.one.build.sk.names[j]
                );
            }
        });
    }

    /// Whoever stays in a beat has loose arms: elbows off the ribs, shoulders
    /// down.
    #[test]
    fn arms_are_at_ease() {
        let mut tight: std::collections::BTreeMap<(String, usize, usize), [f32; 4]> = Default::default();
        every(|id, _, u, _, now| {
            if now.into <= 0.0 {
                return;
            }
            for hand in 0..2 {
                let w = tight.entry((id.into(), now.beat, hand)).or_insert([9.0, 9.0, -9.0, -9.0]);
                w[0] = w[0].min(u.one.splay(hand, &now.body) - u.airy(now.beat, hand));
                w[1] = w[1].min(u.one.splay(hand, &now.body));
                w[2] = w[2].max(u.one.shrug(hand, &now.body));
                let [_, arm, elbow, _] = u.one.joints.arms[hand];
                w[3] = w[3].max(now.body.pos[elbow].y - now.body.pos[arm].y);
            }
        });
        for (k, w) in &tight {
            println!("{k:?}: {:.2} spare, {:.2} out, {:.2} up, elbow {:.2} over the shoulder", w[0], w[1], w[2], w[3]);
        }
        assert!(tight.values().all(|w| w[0] > -0.03 && w[2] < 0.14));
    }

    /// The worst of everything, for whoever writes a new knack:
    /// `cargo test -p foreplay-motion --lib worst -- --nocapture --ignored`.
    #[test]
    #[ignore = "prints, does not judge"]
    fn worst() {
        let mut worst: std::collections::BTreeMap<(String, String), (f32, f32, f32, usize)> =
            Default::default();
        let mut last: Option<(f32, Globals)> = None;
        every(|id, h, u, t, now| {
            let mut put = |what: String, v: f32| {
                let w = worst.entry((id.into(), what)).or_default();
                if v > w.0 {
                    *w = (v, h, t, now.beat);
                }
            };
            for (j, name) in u.one.build.sk.names.iter().enumerate() {
                put(format!("pain {name}"), u.one.rules.pain(&now.body, j) - 0.3);
                if let Some((_, was)) = last.as_ref().filter(|l| l.0 < t) {
                    put(
                        format!("speed {name}"),
                        (was.pos[j].distance(now.body.pos[j]) * 60.0 - 1.8).max(0.0),
                    );
                }
            }
            for hand in 0..2 {
                put(format!("inside {hand}"), u.inside(hand, &now.body));
            }
            last = Some((t, now.body.clone()));
        });
        for ((id, what), (v, h, t, beat)) in worst.iter().filter(|w| w.1.0 > 0.0) {
            println!("{id:18} {what:20} {v:.2} at {h} m, {t:.2} s, beat {beat}");
        }
    }

    /// Getting on and off, shins go round the stool's leg and nobody's hips
    /// rise through its seat.
    #[test]
    fn nobody_goes_through_the_stool() {
        let (leg, seat) = (Vec3::new(0.0, 0.0, -0.07), 1.07 - 0.32);
        let mut worst = [f32::INFINITY; 2];
        every(|id, h, u, t, now| {
            if id != "bar" {
                return;
            }
            let (g, j) = (&now.body, &u.one.joints);
            for [_, knee, foot] in j.legs {
                for n in 0..=8 {
                    let p = g.pos[knee].lerp(g.pos[foot], n as f32 / 8.0);
                    if p.y < seat - 0.07 {
                        let d = (p - leg).with_y(0.0).length();
                        worst[0] = worst[0].min(d);
                    }
                }
            }
            let hips = g.pos[j.trunk[0]];
            if (hips - leg).with_y(0.0).length() < 0.16 {
                worst[1] = worst[1].min(hips.y - seat);
            }
        });
        assert!(worst[0] > 0.06 && worst[1] > 0.05, "{worst:?}");
    }

    /// Whenever they break off, they are away in a few seconds and nothing
    /// jumps.
    #[test]
    fn breaking_off_is_quick_and_smooth() {
        for k in all() {
            let mut whole = Using::new(&k, Able::plain(1.75), 3);
            whole.stay(40.0);
            for n in 0..40 {
                let mut u = whole.clone();
                let from = n as f32 * whole.seconds() / 40.0;
                u.hurry(from);
                // Whoever has just gone to bed sits down on it first.
                let long = if k.id == "bed" { 18.0 } else { 12.0 };
                assert!(u.seconds() - from < long, "{} at {from:.1}: {:.1} s", k.id, u.seconds() - from);
                let (mut a, mut b) = (Now::default(), Now::default());
                whole.at(from, &mut a);
                for i in 0..=((u.seconds() - from) * 60.0) as usize {
                    u.at(from + i as f32 / 60.0, &mut b);
                    let v = a.body.pos.iter().zip(&b.body.pos).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max) * 60.0;
                    assert!(v < 2.9, "{} left at {from:.1}, {:.2} s on: {v:.1} m/s", k.id, i as f32 / 60.0);
                    std::mem::swap(&mut a, &mut b);
                }
            }
        }
    }

    /// In bed the back and the head lie on it, the legs are stretched out and nothing sinks in.
    #[test]
    fn they_lie_on_their_back() {
        let high = 0.64;
        for h in TALL {
            let u = Using::new(&knacks::bed(high), Able::plain(h), 3);
            let (mut now, j) = (Now::default(), &u.one.joints);
            let k = h / 1.75;
            u.at(8.0, &mut now);
            let y = |i: usize| (now.body.pos[i].y - high) / k;
            let trunk = j.trunk.map(y);
            println!("{h} m: trunk {trunk:.2?}, head {:.2}, knees {:.2?}, feet {:.2?}", y(j.neck[2]), j.legs.map(|l| y(l[1])), j.legs.map(|l| now.body.pos[l[2]]));
            println!("  wrists {:.2?}, face {:.2?}", j.arms.map(|a| now.body.pos[a[3]]), now.body.rot[j.neck[2]] * Vec3::Z);
            assert!(trunk.iter().all(|y| (0.05..0.16).contains(y)), "{trunk:?}");
            assert!((0.08..0.22).contains(&y(j.neck[2])));
            assert!(j.legs.iter().all(|l| y(l[1]) < 0.16 && y(l[2]) > 0.03));
            assert!((now.body.rot[j.neck[2]] * Vec3::Z).y > 0.8);
        }
    }

    #[test]
    fn they_end_as_they_came() {
        for k in all() {
            let mut u = Using::new(&k, Able::plain(1.75), 3);
            u.stay(60.0);
            assert!(
                (u.seconds() - 60.0).abs() < 12.0,
                "{}: {}",
                k.id,
                u.seconds()
            );
            u.leave(20.0);
            assert!(
                u.seconds() > 20.0 && u.seconds() < 45.0,
                "{}: {}",
                k.id,
                u.seconds()
            );
            let (mut a, mut b) = (Now::default(), Now::default());
            u.at(0.0, &mut a);
            u.at(u.seconds(), &mut b);
            for (a, b) in a.body.pos.iter().zip(&b.body.pos) {
                assert!(a.distance(*b) < 0.06);
            }
        }
    }

    #[test]
    fn mood_and_affect_blend_smoothly_and_stay_bounded() {
        for mood in [
            UseMood::Neutral,
            UseMood::Savor,
            UseMood::Relief,
            UseMood::Relaxed,
            UseMood::Focus,
            UseMood::Chat,
            UseMood::Wry,
            UseMood::Pleased,
        ] {
            for v in mood.feels() {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{mood:?}: {v}");
            }
        }
        let u = Using::new(&knacks::chair(0.46, 0.44), Able::plain(1.75), 7);
        let mut now = Now::default();
        let mut prev: Option<Feels> = None;
        let mut saw_relief = false;
        let mut saw_relaxed = false;
        for i in 0..=(u.seconds() * 30.0) as usize {
            u.at(i as f32 / 30.0, &mut now);
            for v in now.affect {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            }
            if let Some(p) = prev {
                let delta = p
                    .iter()
                    .zip(&now.affect)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(delta < 0.08, "affect jumped by {delta:.3}");
            }
            if now.mood == UseMood::Relief && now.into > 0.0 {
                saw_relief = true;
            }
            if now.mood == UseMood::Relaxed && now.into > 0.0 {
                saw_relaxed = true;
            }
            prev = Some(now.affect);
        }
        assert!(saw_relief && saw_relaxed);
    }

    fn run_using(knack: &Knack, rate: f32, much: f32) -> (Vec<[Quat; 2]>, f32) {
        let mut u = Using::new(knack, Able::plain(1.75), 7);
        if let Some(g) = &mut u.give {
            g.much = much;
        }
        let chest = u.one.joints.trunk[3];
        let head = u.one.joints.neck[2];
        let mut now = Now::default();
        let dt = 1.0 / rate;
        let steps = (u.seconds() * rate) as usize;
        let mut poses = Vec::with_capacity(steps);
        let mut max_lip_off = 0.0f32;
        for i in 0..steps {
            let t = i as f32 * dt;
            u.step(dt, t, &mut now);
            if matches!(now.cue, Cue::Swallow | Cue::Draw) {
                let goal = match u.beats[now.beat].face {
                    Face::Lips(p) => p,
                    _ => {
                        let l = &now.items[0];
                        l.at + l.turn * u.knack.items[0].lips
                    }
                };
                max_lip_off = max_lip_off.max(goal.distance(now.lips));
            }
            poses.push([now.body.rot[chest], now.body.rot[head]]);
        }
        (poses, max_lip_off)
    }

    fn quat_deg(a: Quat, b: Quat) -> f32 {
        let d = a * b.inverse();
        2.0 * d.xyz().length().atan2(d.w.abs()).to_degrees()
    }

    fn max_give_delta(a: &[[Quat; 2]], b: &[[Quat; 2]], range: std::ops::Range<usize>) -> [f32; 2] {
        range.fold([0.0f32; 2], |m, i| {
            [m[0].max(quat_deg(a[i][0], b[i][0])), m[1].max(quat_deg(a[i][1], b[i][1]))]
        })
    }

    #[test]
    fn standing_still() {
        let mut u = Using::new(&knacks::chair(0.46, 0.44), Able::plain(1.75), 7);
        let mut u_stiff = u.clone();
        if let Some(g) = &mut u_stiff.give {
            g.much = 0.0;
        }
        let (chest, head) = (u.one.joints.trunk[3], u.one.joints.neck[2]);
        let (mut a, mut b) = (Now::default(), Now::default());
        let dt = 1.0 / 60.0;
        let mut max_d = [0.0f32; 2];
        for _ in 0..120 {
            u.step(dt, 0.0, &mut a);
            u_stiff.step(dt, 0.0, &mut b);
            max_d[0] = max_d[0].max(quat_deg(a.body.rot[chest], b.body.rot[chest]));
            max_d[1] = max_d[1].max(quat_deg(a.body.rot[head], b.body.rot[head]));
        }
        assert!(max_d[0] < 0.01 && max_d[1] < 0.01, "unexpected sway while still: {max_d:?}");
    }

    #[test]
    fn hard_stop_or_impulse_gives_and_settles() {
        // Quick sit-down impulse followed by holding still on the chair.
        let knack = Knack {
            id: "impulse".into(),
            spots: vec![Place { at: Vec3::ZERO, yaw: 0.0 }],
            enter: Vec3::ZERO,
            items: vec![],
            beats: vec![
                Beat {
                    go: 0.25,
                    stay: 2.0,
                    weight: Weight::Feet(Vec3::new(0.0, 0.0, 0.35)),
                    ..Beat::default()
                },
                Beat {
                    go: 0.25,
                    stay: 2.0,
                    weight: Weight::Feet(Vec3::ZERO),
                    ..Beat::default()
                },
            ],
            again: None,
            solid: vec![],
            min_age: 0.0,
        };
        let (soft, _) = run_using(&knack, 60.0, 1.0);
        let (stiff, _) = run_using(&knack, 60.0, 0.0);
        let peak = max_give_delta(&soft, &stiff, 0..45);
        let settled = max_give_delta(&soft, &stiff, 100..130);
        assert!(peak[0] > 0.3 && peak[1] > 0.3, "expected clear give on brisk lunge/stop: {peak:?}");
        assert!(settled[0] < 0.2 && settled[1] < 0.2, "expected give to settle: {settled:?}");
    }

    #[test]
    fn rate_consistent_and_teleport_safe() {
        let knack = knacks::chair(0.46, 0.44);
        let (soft60, lip60) = run_using(&knack, 60.0, 1.0);
        let (stiff60, _) = run_using(&knack, 60.0, 0.0);
        let (soft120, lip120) = run_using(&knack, 120.0, 1.0);
        let (stiff120, _) = run_using(&knack, 120.0, 0.0);
        let d60 = max_give_delta(&soft60, &stiff60, 0..soft60.len());
        let d120 = max_give_delta(&soft120, &stiff120, 0..soft120.len());
        assert!(d60[0] > 0.05 && d60[1] > 0.05, "expected give during chair use: {d60:?}");
        for k in 0..2 {
            assert!((d60[k] - d120[k]).abs() < 0.35 * d60[k].max(0.5), "rate drift [{k}]: {d60:?} vs {d120:?}");
        }
        assert!(lip60 < 0.015 && lip120 < 0.015, "lip miss: {lip60} {lip120}");

        // Seek backwards / jump forward resets give cleanly with zero spike.
        let mut u = Using::new(&knack, Able::plain(1.75), 7);
        let mut now = Now::default();
        let mut stiff = u.clone();
        if let Some(g) = &mut stiff.give {
            g.much = 0.0;
        }
        let mut s_now = Now::default();
        let (chest, head) = (u.one.joints.trunk[3], u.one.joints.neck[2]);
        for i in 0..40 {
            let t = i as f32 / 60.0;
            u.step(1.0 / 60.0, t, &mut now);
            stiff.step(1.0 / 60.0, t, &mut s_now);
        }
        // Seek backwards to t = 0.0 and forward to t = 3.0.
        u.step(1.0 / 60.0, 0.0, &mut now);
        stiff.step(1.0 / 60.0, 0.0, &mut s_now);
        assert!(now.body.rot[chest].angle_between(s_now.body.rot[chest]).to_degrees() < 0.05);
        assert!(now.body.rot[head].angle_between(s_now.body.rot[head]).to_degrees() < 0.05);
        u.step(1.0 / 60.0, 3.0, &mut now);
        stiff.step(1.0 / 60.0, 3.0, &mut s_now);
        assert!(now.body.rot[chest].angle_between(s_now.body.rot[chest]).to_degrees() < 0.05);
        assert!(now.body.rot[head].angle_between(s_now.body.rot[head]).to_degrees() < 0.05);
    }
}
