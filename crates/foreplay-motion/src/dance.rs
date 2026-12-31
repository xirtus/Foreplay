// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Couple dancing: waltz, Viennese waltz, foxtrot, quickstep and tango round
//! the room, rumba, cha-cha, jive and salsa on the spot. No clips.
//!
//! A figure is written the way dance books write it ([`crate::figures`]):
//! which way each step goes, how far the couple turns by then, how high they
//! rise. Everything else follows from the two bodies and the music: a foot
//! lands on its count of the [`Beat`], the body arrives over it a moment
//! later, the other foot brushes past, heels come up when a leg is not long
//! enough, and the hands stay where they hold the partner.
//!
//! ```
//! use foreplay_motion::dance::{Dance, Floor, Style};
//! use foreplay_motion::duo::{Build, Together};
//! let pair = [Build::plain(1.80), Build::plain(1.68)]; // who leads, who follows
//! let mut waltz = Dance::new(Style::Waltz, pair, Floor::room(9.0, 7.0), Style::Waltz.beat(), 7);
//! let mut now = Together::default();
//! waltz.at(12.0, &mut now); // seconds into the music; bodies are in the room
//! waltz.leave(12.0); // they finish the figure, part and bow
//! assert!(waltz.seconds().unwrap() < 24.0);
//! ```
//!
//! Units: metres, seconds, radians; inside, time counts in beats.

use crate::beat::Beat;
use crate::duo::{Build, Fingers, Together};
use crate::figures::{Hold, Step, next_figure};
use crate::give::Give;
use crate::limbs::{Aim, One, STAND, Sign, Trunk, ease};
use crate::skeleton::Globals;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// A dance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Style {
    Waltz,
    VienneseWaltz,
    Foxtrot,
    Quickstep,
    Tango,
    Rumba,
    ChaCha,
    Jive,
    Salsa,
}

impl Style {
    pub const ALL: [Self; 9] = [
        Self::Waltz, Self::VienneseWaltz, Self::Foxtrot, Self::Quickstep, Self::Tango, Self::Rumba, Self::ChaCha, Self::Jive,
        Self::Salsa,
    ];

    /// Music as it is played for this dance: the middle of the tempos the
    /// World DanceSport Federation allows, and for salsa what a real couple
    /// danced to ([`crate::figures`]).
    #[must_use]
    pub fn beat(self) -> Beat {
        let (bars, per_bar) = match self {
            Self::Waltz => (29.0, 3),
            Self::VienneseWaltz => (59.0, 3),
            Self::Foxtrot => (29.0, 4),
            Self::Quickstep => (51.0, 4),
            Self::Tango => (32.0, 4),
            Self::Rumba => (26.0, 4),
            Self::ChaCha => (31.0, 4),
            Self::Jive => (43.0, 4),
            Self::Salsa => (41.5, 4),
        };
        Beat::new(bars * f64::from(per_bar), per_bar)
    }

    /// Goes round the room; the others stay where they are.
    #[must_use]
    pub fn travels(self) -> bool {
        !self.latin()
    }

    pub(crate) fn latin(self) -> bool {
        matches!(self, Self::Rumba | Self::ChaCha | Self::Jive | Self::Salsa)
    }

    /// The longest a body takes from foot to foot, seconds: a tango waits,
    /// then goes.
    fn quick(self) -> f32 {
        if self == Self::Tango { 0.50 } else { 1.0 }
    }

    /// How far the hips of the leader (0) or follower (1) go to the standing
    /// leg.
    fn hips(self, k: usize) -> f32 {
        match self {
            // Measured: hers tilt 7 degrees each way, his 2.
            Self::Salsa => [0.3, 1.0][k],
            Self::Rumba => 1.0,
            Self::ChaCha => 0.8,
            Self::Jive => 0.5,
            _ => 0.0,
        }
    }

    /// How much higher than a glide the feet come between two steps.
    fn picks_up(self) -> f32 {
        if self == Self::Salsa { 1.0 } else { 0.0 }
    }

    /// The longest a foot is under way, seconds.
    fn swing(self) -> f32 {
        if self == Self::Salsa { 0.55 } else { 1.0 }
    }

    /// How deep the knees stay, metres.
    fn low(self) -> f32 {
        match self {
            Self::Tango => 0.036,
            Self::Jive => 0.045,
            Self::Rumba | Self::ChaCha => 0.012,
            _ => 0.012,
        }
    }
}

/// Where they dance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    /// Middle of the room.
    pub middle: Vec3,
    /// Half its width (x) and half its length (z), free of furniture.
    pub half: [f32; 2],
    /// Where on the way round they start, 0 to 1: several couples share a
    /// floor by starting apart.
    pub from: f32,
}

impl Floor {
    /// A room round the origin.
    #[must_use]
    pub fn room(wide: f32, long: f32) -> Self {
        Self { middle: Vec3::ZERO, half: [0.5 * wide, 0.5 * long], from: 0.0 }
    }

    /// Half sizes of the way round, and the radius of its corners. A couple
    /// needs over a metre between it and the wall.
    fn track(&self) -> (f32, f32, f32) {
        let [x, z] = self.half.map(|h| (h - 1.45).max(0.8));
        (x, z, 0.85 * x.min(z))
    }

    /// The way round, metres.
    #[must_use]
    pub fn round(&self) -> f32 {
        let (x, z, r) = self.track();
        4.0 * (x - r) + 4.0 * (z - r) + TAU * r
    }

    /// The spot `s` metres along the way round, seen from above against the
    /// clock as on every dance floor, `inside` of it towards the middle, and
    /// the way they go there (0 is +Z, positive to the left).
    fn at(&self, s: f32, inside: f32) -> (Vec3, f32) {
        let (x, z, r) = self.track();
        let laps = (s / self.round()).floor();
        let mut s = s - laps * self.round();
        let mut yaw = laps * TAU;
        // Along the wall at -x first, then the corner, then the next wall.
        let mut p = Vec2::new(-x, -(z - r));
        for side in 0..4 {
            let (sin, cos) = yaw.sin_cos();
            let (go, left) = (Vec2::new(sin, cos), Vec2::new(cos, -sin));
            let wall = 2.0 * if side % 2 == 0 { z - r } else { x - r };
            if s <= wall {
                p += go * s;
                break;
            }
            s -= wall;
            p += go * wall;
            let bend = FRAC_PI_2 * r;
            let a = (s / r).min(FRAC_PI_2);
            p += go * (r * a.sin()) + left * (r * (1.0 - a.cos()));
            yaw += a;
            if s <= bend {
                break;
            }
            s -= bend;
        }
        let p = p + Vec2::new(yaw.cos(), -yaw.sin()) * inside;
        (self.middle + Vec3::new(p.x, 0.0, p.y), yaw)
    }
}

// What a body does over time, as numbers that run smoothly from key to key.
const ALONG: usize = 0;
const INSIDE: usize = 1;
const YAW: usize = 2;
/// The leader turned out of the couple; the follower is the next one.
const TWIST: usize = 3;
const GAP: usize = 5;
const RISE: usize = 6;
const SWAY: usize = 7;
/// The leader's weight: 1 on the left foot, -1 on the right.
const BEAR: usize = 8;
const BOW: usize = 9;
const NUMBERS: usize = 10;
type Numbers = [f32; NUMBERS];

#[derive(Clone, Copy, Debug)]
struct Key {
    /// Beats.
    t: f32,
    v: Numbers,
    hold: Hold,
}

/// A foot comes down.
#[derive(Clone, Copy, Debug)]
struct Landing {
    /// The beat it lands on, and when it leaves again after the last place.
    at: f32,
    lift: f32,
    /// The ball of the foot, and the way the toes point.
    ball: Vec3,
    yaw: f32,
    /// Where it passes the other foot.
    by: Vec3,
    /// Lands on the heel (-) or on the toes (+), radians.
    lead: f32,
    /// Beats until the foot is flat or up on its ball.
    settle: f32,
    /// How far it swings to one side on its way there.
    aside: Vec3,
    woven: bool,
}

/// Ankle to ball of the foot and to the heel, along the floor, and how far
/// the ankle and the ball are above it.
const BALL: f32 = 0.13;
const HEEL: f32 = 0.055;
const ANKLE: f32 = 0.08;
const SOLE: f32 = 0.025;
/// Feet this far from the middle, and when they are together.
const APART: f32 = 0.088;
const SHUT: f32 = 0.066;
/// The partner stands this far to the own right, so that knees and feet pass
/// each other.
const ASIDE: f32 = 0.076;
/// Hips to ankle when a knee is as straight as people dance.
const LEG: f32 = 0.972 * (0.43 + 0.41);
/// Heels come up no further than this.
const TIPTOE: f32 = 0.95;

/// Two people dancing.
pub struct Dance {
    pub style: Style,
    pub floor: Floor,
    pub beat: Beat,
    seed: u32,
    ones: [One; 2],
    /// Mean size of the two.
    size: f32,
    /// Between the two: in hold, at arm's length, before they meet.
    gaps: [f32; 3],
    /// How far up and round the follower's back the leader's hand lies.
    blade: [f32; 2],
    /// The easiest swing of each elbow in each hold.
    habits: [[[f32; Hold::COUNT]; 2]; 2],
    keys: Vec<Key>,
    /// Of each person, left and right foot.
    feet: [[Vec<Landing>; 2]; 2],
    /// Beat and leader's foot of the next step, and when the last one landed.
    next: (f32, usize),
    last: f32,
    /// Where each planned figure ends: beat, keys and landings by then.
    ends: Vec<Mark>,
    drawn: u32,
    end: Option<f32>,
    /// Waist, back and neck of each partner, and the previous step for idempotent `at(t)`.
    give: [Option<Give>; 2],
    prev: Option<(f32, [Option<Give>; 2], f32)>,
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    next: (f32, usize),
    last: f32,
    keys: usize,
    feet: [[usize; 2]; 2],
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// `max(x, 0)` without the corner, `w` wide.
fn soft_plus(x: f32, w: f32) -> f32 {
    0.5 * (x + (x * x + w * w).sqrt())
}

/// Hips and feet at some moment.
struct Stance {
    root: Vec3,
    turn: Quat,
    bend: Vec3,
    pelvis: Quat,
    feet: [(Vec3, f32, f32, f32); 2],
    /// Of each foot, how far it is tipped at least, and how much farther it
    /// may be for a leg that is too short.
    least: [f32; 2],
    high: [f32; 2],
    /// How far the hips have to come down.
    need: f32,
}

impl Stance {
    /// So much of the help from the heel is left while the foot rolls down.
    fn rolls(&self, f: usize) -> f32 {
        1.0 - smooth(-self.least[f] / 0.26)
    }
}

/// Bow, lean to the left, turn to the left.
fn bent(v: Vec3) -> Quat {
    Quat::from_rotation_y(v.z) * Quat::from_rotation_z(-v.y) * Quat::from_rotation_x(v.x)
}

/// Hip to ankle at most; a leg in the air keeps a soft knee.
fn leg_length(size: f32, air: f32) -> f32 {
    LEG * size * (1.0 - 0.025 * air)
}

/// How much the legs of the two are the wrong way round. Seen from the
/// leader, right to left: her left foot, his right one between hers, her
/// right, his left.
fn tangle(feet: [[Vec3; 2]; 2], across: Vec3) -> f32 {
    let row = [feet[1][0], feet[0][1], feet[1][1], feet[0][0]].map(|p| p.dot(across));
    let share = across.length_squared().min(1.0);
    row.windows(2).map(|w| (0.06 - (w[1] - w[0])).max(0.0).powi(2)).sum::<f32>() * share
}

/// Two steps aside, each along its two axes, that together cost least: first
/// one of them, then the other, twice.
fn least_of(axes: [[Vec3; 2]; 2], grain: f32, cost: impl Fn([Vec3; 2]) -> f32) -> [Vec3; 2] {
    let mut best = [Vec3::ZERO; 2];
    let mut least = cost(best);
    for k in [0, 1, 0, 1] {
        let from = best;
        for i in 0..49 {
            let [x, z] = [i / 7, i % 7].map(|i| grain * (i as f32 - 3.0));
            let mut now = from;
            now[k] = axes[k][0] * x + axes[k][1] * z;
            let c = cost(now);
            if c < least {
                (least, best) = (c, now);
            }
        }
    }
    best
}

/// The way a joint faces on the floor.
fn turn_of(g: &Globals, joint: usize) -> f32 {
    let z = g.rot[joint] * Vec3::Z;
    z.x.atan2(z.z)
}

/// `max(x, 0)` that starts gently: nothing below 0, `x` itself from `w` on.
fn ramp(x: f32, w: f32) -> f32 {
    if x <= 0.0 { 0.0 } else if x < w { x * x * (2.0 * w - x) / (w * w) } else { x }
}

/// `max(x, 0)` with a round corner, never less than it.
fn round_plus(x: f32, w: f32) -> f32 {
    if x <= -w { 0.0 } else if x < w { (x + w) * (x + w) / (4.0 * w) } else { x }
}

/// The line a foot covers on the floor, heel to ball.
fn sole((ball, toes): (Vec3, f32), size: f32) -> [Vec3; 2] {
    let ahead = Quat::from_rotation_y(toes) * Vec3::Z * size;
    [ball - ahead * (BALL + HEEL - 0.02), ball + ahead * 0.05]
}

/// The shortest way from one stretch to another, both on the floor.
fn apart(a: [Vec3; 2], b: [Vec3; 2]) -> Vec3 {
    let mut least = Vec3::splat(9.0);
    for ([p, q], s) in [(a, 1.0), (b, -1.0)] {
        let other = if s > 0.0 { b } else { a };
        for i in 0..=6 {
            let at = p.lerp(q, i as f32 / 6.0);
            let along = other[1] - other[0];
            let t = ((at - other[0]).dot(along) / along.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let way = (at - other[0] - along * t).with_y(0.0) * s;
            if way.length() < least.length() {
                least = way;
            }
        }
    }
    least
}

impl Dance {
    /// `builds` are the leader and the follower, on our own skeleton at any
    /// size. The first bars of the music go by while they take each other in
    /// their arms ([`Self::first_step`]).
    #[must_use]
    pub fn new(style: Style, builds: [Build; 2], floor: Floor, beat: Beat, seed: u32) -> Self {
        let size = 0.5 * (builds[0].size + builds[1].size);
        let give = builds.each_ref().map(|b| {
            let mut g = Give::new(&b.sk)?;
            // Partners keep a firmer frame in hold than walking solo.
            g.much = if style.latin() { 0.45 } else { 0.65 };
            Some(g)
        });
        let ones = builds.map(|b| {
            let mut one = One::new(b);
            one.calm = true;
            one
        });
        let mut dance = Self {
            style, floor, beat, seed, ones, size,
            gaps: [0.36 * size, 0.70 * size, 1.25 * size], blade: [0.5, 2.50], habits: [[[0.0; Hold::COUNT]; 2]; 2],
            keys: vec![], feet: Default::default(), next: (0.0, 0), last: 0.0, ends: vec![], drawn: 0, end: None,
            give, prev: None,
        };
        dance.fit();
        dance.open();
        dance
    }

    /// Seconds into the music at which the first figure starts.
    #[must_use]
    pub fn first_step(&self) -> f32 {
        self.seconds_at(self.opening())
    }

    /// When it is over, once [`Self::leave`] has been called.
    #[must_use]
    pub fn seconds(&self) -> Option<f32> {
        self.end.map(|b| self.seconds_at(b))
    }

    /// The beats, from the start of the first bar, on which the leader's
    /// (0) or follower's (1) feet land before `seconds`.
    pub fn landings(&mut self, who: usize, seconds: f32) -> Vec<f32> {
        let until = self.beat.beats(f64::from(seconds)) as f32;
        self.plan(until);
        let mut all: Vec<f32> = self.feet[who].iter().flat_map(|f| f[1..].iter().map(|l| l.at)).filter(|b| *b <= until).collect();
        all.sort_by(f32::total_cmp);
        all
    }

    /// From `seconds` on they want to stop: they finish the figure they are
    /// in, let go, bow and stand free at [`Self::seconds`].
    pub fn leave(&mut self, seconds: f32) {
        if self.end.is_some() {
            return;
        }
        let now = self.beat.beats(f64::from(seconds)) as f32;
        self.plan(now);
        // The step after the figure has started to swing before its beat.
        let ends = &self.ends;
        let mark = ends.iter().copied().find(|m| self.keys[m.keys - 2].t >= now).unwrap_or(ends[ends.len() - 1]);
        self.next = mark.next;
        self.last = mark.last;
        self.keys.truncate(mark.keys);
        for k in 0..2 {
            for f in 0..2 {
                self.feet[k][f].truncate(mark.feet[k][f]);
            }
        }
        self.close();
    }

    /// The two at `seconds` into the music, in the room.
    pub fn at(&mut self, seconds: f32, out: &mut Together) {
        let b = self.beat.beats(f64::from(seconds)) as f32;
        self.plan(b);
        let b = self.end.map_or(b, |e| b.min(e));
        let (v, holds, share) = self.numbers(b);
        out.speaks = None;
        out.touching = [[false; 2]; 2];
        for k in 0..2 {
            self.body(k, b, seconds, &v, &mut out.bodies[k]);
        }
        let eyes = [0, 1].map(|k| self.ones[k].eyes(&out.bodies[k]));
        for k in 0..2 {
            self.head(k, &v, eyes[1 - k], &mut out.bodies[k]);
        }
        let dt = match &self.prev {
            Some((was, snapshot, prev_dt)) if seconds == *was => {
                self.give = snapshot.clone();
                *prev_dt
            }
            Some((was, _, _)) if seconds > *was && seconds - *was <= 0.25 => {
                let d = seconds - *was;
                self.prev = Some((seconds, self.give.clone(), d));
                d
            }
            _ => {
                for g in self.give.iter_mut().flatten() {
                    g.reset();
                }
                self.prev = Some((seconds, self.give.clone(), 0.0));
                0.0
            }
        };
        for k in 0..2 {
            if let Some(give) = &mut self.give[k] {
                give.rides(dt, &self.ones[k], &mut out.bodies[k]);
            }
        }
        let still = out.bodies.clone();
        for k in 0..2 {
            for hand in 0..2 {
                self.arm(k, hand, &v, holds, share, &still, out);
            }
        }
    }

    fn seconds_at(&self, beat: f32) -> f32 {
        self.beat.seconds(0, f64::from(beat)) as f32
    }

    // ---- what happens when ---------------------------------------------

    /// Beats before the first figure: whole bars, about four seconds.
    fn opening(&self) -> f32 {
        let bar = self.beat.per_bar as f32;
        let bars = (4.0 / (bar * self.beat.length() as f32)).ceil().max(2.0);
        // Rumba and cha-cha step on two.
        bars * bar + if matches!(self.style, Style::Rumba | Style::ChaCha) { 1.0 } else { 0.0 }
    }

    /// They stand opposite each other, step up and take hold.
    fn open(&mut self) {
        let yaw = self.facing();
        let mut v = [0.0; NUMBERS];
        v[ALONG] = self.floor.from * self.floor.round();
        v[YAW] = yaw.to_radians();
        v[GAP] = self.gaps[2];
        self.keys.push(Key { t: 0.0, v, hold: Hold::Free });
        for k in 0..2 {
            for f in 0..2 {
                let (ball, toes) = self.spot(k, f, &v, APART, [0.0; 2]);
                self.feet[k][f].push(Landing { at: 0.0, lift: 0.0, ball, yaw: toes, by: ball, lead: 0.0, settle: 1.0, aside: Vec3::ZERO, woven: false });
            }
        }
        let n = self.opening();
        let first = self.first_foot();
        let half = 0.5 * (self.gaps[2] + self.closed());
        let up = Step { shut: false, ..Step::on_the_spot(yaw) };
        self.next = (0.30 * n, first);
        self.step(&Step { beats: 0.22 * n, hold: Hold::Offer, ..up }, half);
        self.step(&Step { beats: 0.48 * n, hold: self.usual(), ..up }, self.closed());
    }

    /// They let go, step back and bow.
    fn close(&mut self) {
        let s = 1.0 / self.beat.length() as f32;
        let yaw = self.keys[self.keys.len() - 1].v[YAW].to_degrees();
        let last = self.keys[self.keys.len() - 1].v;
        let twist = [0, 1].map(|k| (last[TWIST + k] / TAU).round() * 360.0);
        let away = Step { hold: Hold::Lead(0), twist, ..Step::on_the_spot(yaw) };
        self.step(&Step { beats: 0.9 * s, ..away }, self.gaps[1]);
        self.step(&Step { beats: 0.8 * s, ..away }, 0.5 * (self.gaps[1] + self.gaps[2]));
        let (at, _) = self.next;
        let mut k = self.keys[self.keys.len() - 1];
        for (t, bow, hold) in [(0.0, 0.0, Hold::Lead(0)), (0.9, 1.0, Hold::Lead(0)), (1.4, 1.0, Hold::Lead(0)), (2.5, 0.0, Hold::Free)] {
            k.t = at + t * s;
            (k.v[BOW], k.v[BEAR], k.hold) = (bow, 0.0, hold);
            self.keys.push(k);
        }
        self.end = Some(k.t + 0.1 * s);
    }

    fn first_foot(&self) -> usize {
        // Left where the first figure goes forward on the left.
        match self.style {
            Style::Waltz | Style::VienneseWaltz | Style::Foxtrot | Style::Quickstep => 1,
            _ => 0,
        }
    }

    fn facing(&self) -> f32 {
        match self.style {
            Style::Waltz | Style::Quickstep => -45.0,
            Style::Foxtrot => 30.0,
            Style::Tango => -75.0,
            _ => 0.0,
        }
    }

    fn usual(&self) -> Hold {
        if matches!(self.style, Style::Rumba | Style::ChaCha | Style::Salsa) { Hold::Both } else { Hold::Closed }
    }

    /// How far apart they dance most of the time.
    fn closed(&self) -> f32 {
        if self.usual() == Hold::Both { self.gaps[1] } else { self.gaps[0] }
    }

    /// Figures up to and past beat `until`.
    fn plan(&mut self, until: f32) {
        while self.end.is_none() && self.last < until + 12.0 {
            let figure = next_figure(self.style, self.drawn, self.seed);
            self.drawn += 1;
            // Turns add up; a figure is written from its own first facing.
            let last = self.keys[self.keys.len() - 1].v;
            let whole = |now: f32, first: f32| ((now.to_degrees() - first) / 360.0).round() * 360.0;
            let first = &figure[0];
            let base = whole(last[YAW], first.yaw);
            let twists = [0, 1].map(|k| whole(last[TWIST + k], first.twist[k]));
            for s in &figure {
                let twist = [0, 1].map(|k| s.twist[k] + twists[k]);
                let gap = match s.hold {
                    Hold::Closed | Hold::Offer | Hold::Free => self.gaps[0],
                    // Close enough to reach over the head.
                    Hold::Over => 0.54 * self.size,
                    _ => self.gaps[1],
                };
                // Jive needs room for the feet in hold too.
                let gap = if self.style.latin() && s.hold == Hold::Closed { gap.max(0.46 * self.size) } else { gap };
                self.step(&Step { yaw: s.yaw + base, twist, ..*s }, gap + s.wide * self.size);
            }
            self.ends.push(Mark {
                next: self.next, last: self.last, keys: self.keys.len(),
                feet: [0, 1].map(|k| [0, 1].map(|f| self.feet[k][f].len())),
            });
        }
    }

    /// Whoever is outside in a turn has the longer way. The two shift so that
    /// it is a step both can take.
    fn in_reach(&self, was: &Numbers, v: &mut Numbers) {
        // At a third of a second a step nobody strides out.
        let most = self.size * if self.style == Style::VienneseWaltz { 0.40 } else { 0.44 };
        let ways = [0, 1].map(|k| self.stands(k, v).0 - self.stands(k, was).0);
        let mut shift = Vec3::ZERO;
        for _ in 0..12 {
            for way in ways {
                let way = way + shift;
                shift -= way.normalize_or_zero() * (way.length() - most).max(0.0);
            }
        }
        if shift == Vec3::ZERO {
            return;
        }
        let middle = |along: f32, inside: f32| {
            let mut there = *v;
            there[ALONG] += along;
            there[INSIDE] += inside;
            self.couple(&there).0
        };
        let at = middle(0.0, 0.0);
        let [a, b] = [middle(0.01, 0.0), middle(0.0, 0.01)].map(|p| (p - at) / 0.01);
        v[ALONG] += shift.dot(a) / a.length_squared().max(0.1);
        v[INSIDE] += shift.dot(b) / b.length_squared().max(0.1);
    }

    /// One step of both: the leader's foot and the follower's other one.
    fn step(&mut self, s: &Step, gap: f32) {
        let (at, foot) = self.next;
        let was = self.keys[self.keys.len() - 1];
        let yaw = s.yaw.to_radians();
        let mut v = was.v;
        let go = Vec2::from(s.go) * self.size;
        // Written along the room, or along the way the leader faces.
        let go = if s.own { Vec2::new(go.x * yaw.cos() - go.y * yaw.sin(), go.x * yaw.sin() + go.y * yaw.cos()) } else { go };
        v[ALONG] += go.x;
        v[INSIDE] += go.y;
        if self.style.travels() {
            // Back to the way round, a little with every step.
            v[INSIDE] -= 0.10 * v[INSIDE];
        }
        v[YAW] = yaw;
        v[TWIST] = s.twist[0].to_radians();
        v[TWIST + 1] = s.twist[1].to_radians();
        v[GAP] = gap;
        self.in_reach(&was.v, &mut v);
        v[RISE] = s.rise * self.size;
        v[SWAY] = s.sway;
        v[BEAR] = if foot == 0 { 1.0 } else { -1.0 };
        let spb = self.beat.length() as f32;
        // The body is over the foot a while after it landed.
        let settle = if self.style == Style::Salsa { (0.55 * s.beats).min(0.24 / spb) } else { (0.36 * s.beats).min(0.34 / spb) };
        let quick = self.style.quick() / spb;
        let t = at + settle;
        if t - was.t > quick {
            self.keys.push(Key { t: t - quick, ..was });
        }
        self.keys.push(Key { t, v, hold: s.hold });
        let spots = self.clear(foot, &v, if s.shut { SHUT } else { APART }, s.nudge);
        for k in 0..2 {
            let f = if k == 0 { foot } else { 1 - foot };
            let (ball, toes) = spots[k];
            let by = self.spot(k, f, &was.v, APART, [0.0; 2]).0;
            let from = self.feet[k][f][self.feet[k][f].len() - 1].ball;
            let (_, facing) = self.stands(k, &v);
            let ahead = (Quat::from_rotation_y(facing).inverse() * (ball - from)).z / self.size;
            // Heel first going forward, toes first going back; Latin feet
            // come down on the ball.
            let lead = if self.style.latin() { 0.22 } else { -0.30 * smooth((ahead - 0.25) / 0.3) + 0.42 * smooth((-0.10 - ahead) / 0.3) };
            let before = self.last;
            let lift = (before + 0.05 * (at - before)).max(at - self.style.swing() / spb);
            // The quickest steps are little hops.
            let lift = lift.min(at - 0.14 / spb);
            self.feet[k][f].push(Landing { at, lift, ball, yaw: toes, by, lead, settle, aside: Vec3::ZERO, woven: false });
        }
        // Only now is it known how the step before this one goes on.
        self.weave(1 - foot);
        self.last = at;
        self.next = (at + s.beats, 1 - foot);
    }

    /// Where the two feet of a step land: in their places, but not on the
    /// partner's.
    fn clear(&self, foot: usize, v: &Numbers, wide: f32, nudge: [f32; 2]) -> [(Vec3, f32); 2] {
        let which = [foot, 1 - foot];
        let mut new = [0, 1].map(|k| self.spot(k, which[k], v, wide, nudge));
        let sizes = [0, 1].map(|k| self.ones[k].build.size);
        let last = |k: usize, f: usize| self.feet[k][f][self.feet[k][f].len() - 1];
        // The partner's foot that stays has the same side as the one that
        // moves here.
        let stays = [0, 1].map(|k| last(1 - k, which[k])).map(|l| (l.ball, l.yaw));
        // The body still has to turn when the foot comes down.
        let turned = [0, 1].map(|k| 0.5 * (last(k, which[k]).yaw - new[k].1));
        let axes = [0, 1].map(|k| {
            let ahead = Quat::from_rotation_y(new[k].1) * Vec3::Z * self.size;
            [Vec3::Y.cross(ahead), ahead]
        });
        let across = self.across(v);
        let aside = least_of(axes, 0.035, |x| {
            let mut sum = 0.35 * (x[0].length_squared() + x[1].length_squared()) / (self.size * self.size);
            for late in [0.0, 1.0] {
                let [a, b] = [0, 1].map(|k| sole((new[k].0 + x[k], new[k].1 + turned[k] * late), sizes[k]));
                for d in [apart(a, sole(stays[0], sizes[1])), apart(b, sole(stays[1], sizes[0])), apart(a, b)] {
                    let short = (0.115 - d.length() / self.size).max(0.0);
                    sum += 6.0 * short * short;
                }
            }
            let mut feet = [[Vec3::ZERO; 2]; 2];
            for k in 0..2 {
                feet[k][which[k]] = new[k].0 + x[k];
                feet[k][1 - which[k]] = last(k, 1 - which[k]).ball;
            }
            sum += 1.5 * tangle(feet, across);
            sum
        });
        for k in 0..2 {
            new[k].0 += aside[k];
        }
        new
    }

    /// The leader's left on the floor per metre of their size, as far as they
    /// stand opposite each other.
    fn across(&self, v: &Numbers) -> Vec3 {
        let facing = smooth((v[TWIST].cos().min(v[TWIST + 1].cos()) - 0.80) / 0.15);
        Quat::from_rotation_y(self.couple(v).1) * Vec3::X * (facing / self.size)
    }

    /// Numbers at beat `b`, and the holds they are between.
    fn numbers(&self, b: f32) -> (Numbers, [Hold; 2], f32) {
        let i = self.keys.partition_point(|k| k.t <= b);
        if i == 0 || i == self.keys.len() {
            let k = self.keys[i.saturating_sub(1)];
            return (k.v, [k.hold; 2], 1.0);
        }
        let (p, q) = (&self.keys[i - 1], &self.keys[i]);
        let h = (q.t - p.t).max(1e-4);
        let u = (b - p.t) / h;
        // Smooth through every key and never past it.
        let slope = |i: usize, n: usize| -> f32 {
            if i == 0 || i + 1 >= self.keys.len() {
                return 0.0;
            }
            let [a, b, c] = [i - 1, i, i + 1].map(|i| &self.keys[i]);
            let (h, k) = ((b.t - a.t).max(1e-4), (c.t - b.t).max(1e-4));
            let (d, e) = ((b.v[n] - a.v[n]) / h, (c.v[n] - b.v[n]) / k);
            if d * e <= 0.0 {
                return 0.0;
            }
            let (w, x) = (2.0 * k + h, k + 2.0 * h);
            (w + x) / (w / d + x / e)
        };
        let v = std::array::from_fn(|n| {
            let (a, c) = (p.v[n], q.v[n]);
            let (m, l) = (slope(i - 1, n) * h, slope(i, n) * h);
            let (u2, u3) = (u * u, u * u * u);
            a * (2.0 * u3 - 3.0 * u2 + 1.0) + m * (u3 - 2.0 * u2 + u) + c * (3.0 * u2 - 2.0 * u3) + l * (u3 - u2)
        });
        (v, [p.hold, q.hold], ease(u))
    }

    // ---- where things are ----------------------------------------------

    /// The middle between the two, and the way the leader faces.
    fn couple(&self, v: &Numbers) -> (Vec3, f32) {
        if self.style.travels() {
            let (p, way) = self.floor.at(v[ALONG], v[INSIDE]);
            return (p, way + v[YAW]);
        }
        let start = self.floor.from * self.floor.round();
        (self.floor.middle + Vec3::new(v[INSIDE], 0.0, v[ALONG] - start), v[YAW])
    }

    /// Where one of them stands on the floor and faces.
    fn stands(&self, k: usize, v: &Numbers) -> (Vec3, f32) {
        let (at, yaw) = self.couple(v);
        let s = if k == 0 { 1.0 } else { -1.0 };
        // Side by side they are not aside of each other.
        let turned = v[TWIST + k].cos().max(0.0);
        let place = Vec3::new(0.5 * ASIDE * self.size * s * turned, 0.0, -0.5 * v[GAP] * s);
        (at + Quat::from_rotation_y(yaw) * place, yaw + v[TWIST + k] + if k == 0 { 0.0 } else { PI })
    }

    /// Where a foot comes to stand: its ball and the way its toes point.
    fn spot(&self, k: usize, foot: usize, v: &Numbers, wide: f32, nudge: [f32; 2]) -> (Vec3, f32) {
        let (at, yaw) = self.stands(k, v);
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let size = self.ones[k].build.size;
        let toes = yaw + s * if self.style.latin() { 0.20 } else { 0.05 };
        let ankle = at + Quat::from_rotation_y(yaw) * Vec3::new(wide * s * size, 0.0, 0.0);
        let along = Quat::from_rotation_y(self.couple(v).1) * Vec3::new(nudge[0], 0.0, nudge[1]) * size;
        (ankle + along + Quat::from_rotation_y(toes) * Vec3::Z * (BALL * size), toes)
    }

    /// A foot at beat `b`: its ball, the way of the toes, how far it is
    /// tipped at least, and how much it is in the air.
    fn foot(&self, k: usize, f: usize, b: f32, yaw: f32) -> (Vec3, f32, f32, f32) {
        let all = &self.feet[k][f];
        let n = all.partition_point(|l| l.at <= b);
        let on = all[n.max(1) - 1];
        // Toes follow a body that turns away over them, on the ball.
        let s = if f == 0 { 1.0 } else { -1.0 };
        let follow = |toes: f32| {
            let off = yaw - toes;
            yaw - crate::joints::soft_limit(off + 0.10 * s, 0.38, 0.30) + 0.10 * s
        };
        let size = self.ones[k].build.size;
        let down = on.lead * (1.0 - smooth((b - on.at) / on.settle.max(0.05)));
        let next = all.get(n).filter(|l| b > l.lift);
        let Some(to) = next else {
            return (on.ball, follow(on.yaw), down, 0.0);
        };
        let u = ((b - to.lift) / (to.at - to.lift).max(1e-3)).clamp(0.0, 1.0);
        let e = smooth(u);
        // Past the standing foot, close to the floor.
        let (a, c) = ((1.0 - e) * (1.0 - e), e * e);
        let far = (to.ball - on.ball).length();
        let m = 1.0 - a - c;
        let by = on.ball.midpoint(to.ball).lerp(to.by, smooth(far / 0.35) * 0.55);
        let mut p = on.ball * a + by * m + to.ball * c + to.aside * (4.0 * e * (1.0 - e));
        let up = self.style.picks_up();
        p.y += (0.010 + (0.022 + 0.030 * up) * smooth(far / 0.5)) * size * 4.0 * e * (1.0 - e);
        let tip = down * (1.0 - e) + (0.34 + 0.30 * up) * smooth(far / 0.4) * 4.0 * e * (1.0 - e) * (1.0 - e) + to.lead * e * e;
        let toes = follow(on.yaw) * (1.0 - e) + follow(to.yaw) * e;
        (p, toes, tip, 4.0 * e * (1.0 - e))
    }

    /// Everybody's feet at beat `b`.
    fn feet_at(&self, b: f32, v: &Numbers) -> [[(Vec3, f32, f32, f32); 2]; 2] {
        [0, 1].map(|k| {
            let (_, yaw) = self.stands(k, v);
            [0, 1].map(|f| self.foot(k, f, b, yaw))
        })
    }

    /// The last step of the leader's `foot` swings round the partner's feet:
    /// each foot a little to one side, whichever keeps the four clearest.
    fn weave(&mut self, foot: usize) {
        let which = [foot, 1 - foot];
        let land = [0, 1].map(|k| self.feet[k][which[k]][self.feet[k][which[k]].len() - 1]);
        if land[0].woven || self.feet[0][foot].len() < 2 {
            return;
        }
        let axes = [0, 1].map(|k| {
            let ahead = Quat::from_rotation_y(land[k].yaw) * Vec3::Z * self.size;
            [Vec3::Y.cross(ahead), ahead]
        });
        let sizes = [0, 1].map(|k| self.ones[k].build.size);
        // The four at a few moments of the swing, and how far a side step
        // counts there.
        let times: Vec<_> = (1..=11).map(|i| {
            let u = i as f32 / 12.0;
            let b = land[0].lift + (land[0].at - land[0].lift) * u;
            let e = smooth(u);
            let v = self.numbers(b).0;
            (self.feet_at(b, &v), 4.0 * e * (1.0 - e), self.across(&v))
        }).collect();
        let cost = |x: [Vec3; 2]| {
            let mut sum = 0.06 * (x[0].length_squared() + x[1].length_squared()) / (self.size * self.size);
            for (feet, share, across) in &times {
                let line = |k: usize, f: usize| {
                    let (ball, toes, ..) = feet[k][f];
                    let aside = if f == which[k] { x[k] * *share } else { Vec3::ZERO };
                    sole((ball + aside, toes), sizes[k])
                };
                for (f, h) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let short = 0.12 - apart(line(0, f), line(1, h)).length() / self.size;
                    sum += short.max(0.0) * short.max(0.0);
                }
                // Nor over the own standing foot.
                for k in 0..2 {
                    let short = 0.085 - apart(line(k, 0), line(k, 1)).length() / self.size;
                    sum += short.max(0.0) * short.max(0.0);
                }
                let at = [0, 1].map(|k| [0, 1].map(|f| feet[k][f].0 + if f == which[k] { x[k] * *share } else { Vec3::ZERO }));
                sum += 0.5 * tangle(at, *across);
            }
            sum
        };
        let best = least_of(axes, 0.05, cost);
        for k in 0..2 {
            if let Some(l) = self.feet[k][which[k]].last_mut() {
                (l.aside, l.woven) = (best[k], true);
            }
        }
    }

    /// How much a foot is the one that is left behind, wherever it stands: 1
    /// from soon after the other one came down until it swings itself.
    fn trails(&self, k: usize, f: usize, b: f32) -> f32 {
        let [mine, other] = [f, 1 - f].map(|f| &self.feet[k][f]);
        let [n, m] = [mine, other].map(|all| all.partition_point(|l| l.at <= b).max(1));
        let since = b - other[m - 1].at;
        if other[m - 1].at <= mine[n - 1].at {
            return 0.0;
        }
        let swing = mine.get(n).map_or(0.0, |to| smooth((b - to.lift) / (to.at - to.lift).max(1e-3)));
        smooth(since / 0.15) * (1.0 - swing)
    }

    /// With the toes up a foot stands on its heel and the ball is in the air.
    fn tipped(&self, ball: Vec3, tip: f32, size: f32) -> Vec3 {
        ball + Vec3::Y * ((BALL + HEEL) * size * ramp(-tip, 0.12).sin())
    }

    /// How one of them bends in the trunk: bow, lean to the left, turn to the
    /// left.
    fn bend(&self, k: usize, v: &Numbers) -> Vec3 {
        let who = if k == 0 { 1.0 } else { -1.0 };
        let mut bend = Vec3::new(0.02, v[SWAY] * who, 0.0);
        // In hold the follower's upper back goes back and to the left a
        // little.
        if !self.style.latin() {
            bend += if k == 0 { Vec3::new(-0.03, 0.0, 0.0) } else { Vec3::new(-0.11, 0.06, 0.0) } * self.hug(v);
        }
        bend.x += v[BOW] * if k == 0 { 0.42 } else { 0.16 };
        bend
    }

    /// Hips and feet of one of them at beat `b`, before the hips come down
    /// for legs that are too short.
    fn stance(&self, k: usize, b: f32, v: &Numbers) -> Stance {
        let one = &self.ones[k];
        let (sk, j, size) = (&one.build.sk, &one.joints, one.build.size);
        let (at, yaw) = self.stands(k, v);
        let turn = Quat::from_rotation_y(yaw);
        let bear = v[BEAR] * if k == 0 { 1.0 } else { -1.0 };
        let hips = self.style.hips(k);
        let bend = self.bend(k, v);
        // Shoulders stay quiet while the hips go over the standing leg and
        // round it.
        let pelvis = Quat::from_rotation_y(0.20 * hips * bear) * Quat::from_rotation_z(0.115 * hips * bear);
        let shift = Vec3::new((0.052 + 0.030 * hips) * bear, 0.0, -0.16 * bend.x) * size;
        // The follower's curtsy goes down in the knees.
        let dip = v[BOW] * if k == 0 { 0.02 } else { 0.13 };
        let low = self.style.low() * (1.0 - v[BOW].max(0.0)) + dip;
        let root = at + turn * shift + Vec3::Y * (STAND * size - low * size + v[RISE]);
        let feet = [0, 1].map(|f| self.foot(k, f, b, yaw));
        // A leg that carries nothing lets its heel go.
        let bearing = [0.5 + 0.5 * bear, 0.5 - 0.5 * bear];
        let least = [0, 1].map(|f| feet[f].2 + (1.0 - feet[f].3) * 0.50 * hips * smooth(1.0 - 1.6 * bearing[f]));
        let mut s = Stance { root, turn, bend, pelvis, feet, least, high: [0.0; 2], need: 0.0 };
        let hip_turn = turn * bent(bend * 0.30) * pelvis;
        for (f, leg) in j.legs.iter().enumerate() {
            let hip = root + hip_turn * sk.offsets[leg[0]];
            // How far a heel may come up to help a leg that is too short: far
            // behind the body, not at all well ahead of it, and never past
            // the point where it stops helping.
            let (ball, toes, _, air) = feet[f];
            let ahead = (Quat::from_rotation_y(toes) * Vec3::Z).dot(ball - hip) - BALL * size;
            let high = (hip.y - ANKLE * size).max(0.1);
            let up = ANKLE - SOLE;
            let helps = (BALL * high - up * ahead).atan2(BALL * ahead + up * high);
            s.high[f] = (TIPTOE.min(helps) - least[f].max(0.0)).max(0.0) * smooth((0.32 * size - ahead) / (0.30 * size)).max(self.trails(k, f, b));
            // Never so high that a leg does not reach the floor that way.
            let (a, _) = self.ankle(k, &s, f, least[f] + s.high[f] * s.rolls(f));
            let flat = (a - hip).with_y(0.0).length();
            let reach = leg_length(size, air);
            let top = a.y + (reach * reach - flat * flat).max(0.0004).sqrt();
            s.need = s.need.max(soft_plus(hip.y - top, 0.020 * size));
        }
        s
    }

    /// Ankle and foot when foot `f` is tipped so far.
    fn ankle(&self, k: usize, s: &Stance, f: usize, tip: f32) -> (Vec3, Quat) {
        let size = self.ones[k].build.size;
        let (ball, toes, ..) = s.feet[f];
        let foot = Quat::from_rotation_y(toes) * Quat::from_rotation_x(tip);
        (self.tipped(ball, tip, size) + Vec3::Y * SOLE * size - foot * Vec3::new(0.0, SOLE - ANKLE, BALL) * size, foot)
    }

    /// Trunk and legs of one of them.
    fn body(&self, k: usize, b: f32, seconds: f32, v: &Numbers, g: &mut Globals) {
        let one = &self.ones[k];
        let (sk, j, size) = (&one.build.sk, &one.joints, one.build.size);
        let mut s = self.stance(k, b, v);
        // The hips start to come down before a leg needs it and take their
        // time to come up again.
        let spb = self.beat.length() as f32;
        let mut down = s.need.powi(6);
        for i in (-6..=6).filter(|i| *i != 0) {
            let aside = i as f32 / 7.0;
            let then = b + aside * 0.22 / spb;
            let need = self.stance(k, then, &self.numbers(then).0).need;
            down += (need * (1.0 - smooth(aside.abs()))).powi(6);
        }
        s.root.y -= down.powf(1.0 / 6.0);
        let breath = (seconds * TAU / (3.7 + 0.6 * k as f32) + 1.9 * k as f32).sin();
        let mut rot = vec![Quat::IDENTITY; sk.names.len()];
        rot[j.trunk[0]] = s.turn * bent(s.bend * 0.30) * s.pelvis;
        let back = Quat::IDENTITY.slerp(s.pelvis.inverse(), 1.0 / 3.0);
        for i in 1..4 {
            rot[j.trunk[i]] = back * bent((s.bend - Vec3::X * 0.006 * breath) * [0.0, 0.20, 0.24, 0.26][i]);
        }
        sk.fk(s.root, &rot, g);
        for (f, leg) in j.legs.iter().enumerate() {
            let hip = g.pos[leg[0]];
            let (_, facing, _, air) = s.feet[f];
            // As little up on the ball as the leg allows.
            let short = |tip: f32| self.ankle(k, &s, f, tip).0.distance(hip) - leg_length(size, air);
            let flat = s.least[f].max(0.0);
            let (mut lo, mut hi) = (flat - 0.2, flat + s.high[f]);
            for _ in 0..15 {
                let mid = 0.5 * (lo + hi);
                if short(mid) > 0.0 { lo = mid } else { hi = mid }
            }
            let tip = s.least[f] + round_plus(hi - flat, 0.12).min(s.high[f]) * s.rolls(f);
            let (a, foot) = self.ankle(k, &s, f, tip);
            // Knees over the toes, a turned-out hip for Latin.
            let toes = Quat::from_rotation_y(facing) * Vec3::Z;
            one.limb(*leg, a, toes + s.turn * Vec3::Z * 0.6, Vec3::NEG_Y, Vec3::Z, g);
            one.set(leg[2], foot, g);
            // The toes stay on the floor.
            let bent = (1.0 - 0.4 * air) * (tip + ramp(-tip, 0.12));
            one.set(leg[2] + 1, Quat::from_rotation_y(facing) * Quat::from_rotation_x(tip - bent), g);
        }
    }

    /// 1 in each other's arms, 0 at arm's length.
    fn hug(&self, v: &Numbers) -> f32 {
        1.0 - smooth((v[GAP] - self.gaps[0]) / (self.gaps[1] - self.gaps[0]).max(0.05))
    }

    /// Ballroom heads go over the partner's shoulder, to the own left; the
    /// others look at each other.
    fn head(&self, k: usize, v: &Numbers, other: Vec3, g: &mut Globals) {
        let one = &self.ones[k];
        let (_, yaw) = self.stands(k, v);
        let turn = Quat::from_rotation_y(yaw);
        let mine = one.eyes(g);
        let to = turn.inverse() * (other - mine);
        let (dist, bearing) = (to.length(), to.x.atan2(to.z));
        // Whoever turns away looks where they go until the partner is there
        // again.
        let sees = smooth((1.9 - bearing.abs()) / 0.9);
        let meet = Vec3::new((bearing * sees).sin(), to.y / dist.max(0.3), (bearing * sees).cos());
        let mut way = meet;
        let mut tilt = 0.0;
        if !self.style.latin() {
            // In promenade both look where they go.
            let open = smooth((-v[TWIST + 1] - 0.30) / 0.45);
            let side = if k == 0 { 0.50 + 0.25 * open } else { 0.72 - 1.00 * open };
            let over = Vec3::new(side.sin(), if k == 0 { 0.03 } else { 0.10 }, side.cos());
            let held = self.hug(v);
            way = meet.lerp(over, held);
            tilt = if k == 0 { 0.02 } else { 0.10 * (1.0 - open) } * held;
        }
        way.y -= 0.55 * v[BOW] * if k == 0 { 1.0 } else { 0.4 };
        let m = Trunk { look: Vec3::ONE, tilt, ..Trunk::default() };
        one.look(turn, &m, mine + turn * way.normalize_or(Vec3::Z) * 2.0, g);
    }

    // ---- hands -----------------------------------------------------------

    /// Shoulder to wrist with the arm straight.
    fn long(&self, k: usize) -> f32 {
        let (sk, arm) = (&self.ones[k].build.sk, self.ones[k].joints.arms[0]);
        sk.offsets[arm[2]].length() + sk.offsets[arm[3]].length()
    }

    fn shoulder(&self, k: usize, hand: usize, g: &[Globals; 2]) -> Vec3 {
        g[k].pos[self.ones[k].joints.arms[hand][1]]
    }

    /// Where the leader's left (0) or right (1) hand meets the follower's
    /// other one, for holds in which it does.
    fn joined(&self, pair: usize, hold: Hold, v: &Numbers, g: &[Globals; 2]) -> Option<Vec3> {
        let (a, b) = (self.shoulder(0, pair, g), self.shoulder(1, 1 - pair, g));
        let turn = Quat::from_rotation_y(self.couple(v).1);
        let side = if pair == 0 { 1.0 } else { -1.0 };
        let mid = a.midpoint(b);
        let s = self.size;
        let mut p = match hold {
            // Out to the side, about as high as the follower's chin.
            Hold::Closed if pair == 0 => mid + turn * Vec3::new(0.42, 0.0, 0.02) * s + Vec3::Y * 0.03 * s,
            Hold::Both => mid + turn * Vec3::X * (0.09 * side * s) - Vec3::Y * 0.27 * s,
            Hold::Lead(h) if h == pair => {
                // Side by side it is out in front of both.
                let ahead = (0..2).map(|k| Quat::from_rotation_y(self.stands(k, v).1) * Vec3::Z).sum::<Vec3>();
                mid + ahead * 0.17 * s - Vec3::Y * 0.12 * s
            }
            Hold::Over if pair == 0 => {
                let head = g[1].pos[self.ones[1].joints.neck[2]];
                let to = (a - head).with_y(0.0).normalize_or(Vec3::Z);
                let ahead = Quat::from_rotation_y(self.stands(1, v).1) * Vec3::Z;
                head + (to * 0.07 + ahead * 0.09) * s + Vec3::Y * 0.31 * self.ones[1].build.size
            }
            _ => return None,
        };
        // Never farther than either arm goes.
        for _ in 0..4 {
            for (k, from) in [(0, a), (1, b)] {
                let to = p - from;
                let most = 0.98 * self.long(k);
                p -= to.normalize_or(Vec3::Y) * round_plus(to.length() - most, 0.03 * s);
            }
        }
        Some(p)
    }

    #[allow(clippy::too_many_arguments)]
    fn arm(&self, k: usize, hand: usize, v: &Numbers, holds: [Hold; 2], share: f32, g: &[Globals; 2], out: &mut Together) {
        let pair = if k == 0 { hand } else { 1 - hand };
        let one = &self.ones[k];
        let points = holds.map(|h| self.joined(pair, h, v, g));
        // Arms round the other let go before the two step apart.
        let share = if holds[0] == Hold::Closed && points[0].is_none() { smooth(1.25 * share) } else { share };
        let aim = |hold: Hold, at: Option<Vec3>| {
            let (aim, fingers, on) = self.aim(k, hand, hold, at, v, g);
            (one.swung(hand, aim, self.habits[k][hand][hold.index()], &g[k]), fingers, on)
        };
        let blend = |a: Fingers, b: Fingers| {
            let m = |a: f32, b: f32| a + (b - a) * share;
            Fingers { curl: m(a.curl, b.curl), point: m(a.point, b.point), clasp: m(a.clasp, b.clasp) }
        };
        // Hands that stay joined go to the same place, whatever the two holds
        // are; others go there in their joints.
        let both = match points {
            [Some(p), Some(q)] => Some(p.lerp(q, share)),
            _ => None,
        };
        let (a, b) = (aim(holds[0], both.or(points[0])), aim(holds[1], both.or(points[1])));
        if both.is_some() {
            one.arm_along(hand, &[(a.0.toward(b.0, share), 1.0)], &mut out.bodies[k]);
        } else if k == 1 && hand == 0 && holds[0] != holds[1] && holds.contains(&Hold::Closed) {
            // On and off the leader's arm on the shortest way.
            one.arm_along(hand, &[(a.0.toward(b.0, share), 1.0)], &mut out.bodies[k]);
        } else if holds[0] == holds[1] {
            one.arm_along(hand, &[(a.0, 1.0)], &mut out.bodies[k]);
        } else {
            one.arm_along(hand, &[(a.0, 1.0), (b.0, share)], &mut out.bodies[k]);
        }
        if both.is_none() {
            // As far as it does not rest there.
            let rests = if holds[0] == holds[1] { 1.0 } else { share.max(1.0 - share) };
            let free = 1.0 - rests * f32::from(if share > 0.5 { b.2 } else { a.2 });
            self.clear_of(k, hand, free, g, &mut out.bodies[k]);
        }
        out.fingers[k][hand] = blend(a.1, b.1);
        out.touching[k][hand] = a.2 && b.2 && (both.is_some() || holds[0] == holds[1]);
    }

    /// A hand on its way does not go through the partner: it is pushed out
    /// to the skin and takes the arm along.
    fn clear_of(&self, k: usize, hand: usize, free: f32, g: &[Globals; 2], now: &mut Globals) {
        let one = &self.ones[k];
        let [_, arm, fore, wrist] = one.joints.arms[hand];
        let palm = now.pos[wrist] + now.rot[wrist] * one.build.palms[hand].at;
        let short = round_plus(0.004 - self.ones[1 - k].build.shape.gap(&g[1 - k], palm), 0.03) * smooth(2.0 * free);
        if short <= 0.0 {
            return;
        }
        let from = g[1 - k].pos[self.ones[1 - k].joints.trunk[2]];
        let to = now.pos[wrist] + (palm - from).with_y(0.0).normalize_or(Vec3::X) * short;
        let (a, b, c, turn) = (now.pos[arm], now.pos[fore], now.pos[wrist], now.rot.clone());
        let mut there = now.clone();
        one.limb([arm, fore, wrist], to, b - a, if hand == 0 { Vec3::X } else { Vec3::NEG_X }, Vec3::NEG_Z, &mut there);
        let q = [(there.pos[fore] - a, b - a, arm), (there.pos[wrist] - there.pos[fore], c - b, fore)]
            .map(|(to, from, j)| (j, Quat::from_rotation_arc(from.normalize(), to.normalize()) * turn[j]));
        for (j, q) in q {
            one.set(j, q, now);
        }
        one.set(wrist, turn[wrist], now);
    }

    /// Where a hand wants to be in a hold, its fingers, and whether it rests
    /// on the partner there.
    fn aim(&self, k: usize, hand: usize, hold: Hold, at: Option<Vec3>, v: &Numbers, g: &[Globals; 2]) -> (Aim, Fingers, bool) {
        let one = &self.ones[k];
        let size = one.build.size;
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let (_, yaw) = self.stands(k, v);
        let turn = Quat::from_rotation_y(yaw);
        let own = |x: f32, y: f32, z: f32| turn * Vec3::new(x * s, y, z);
        let shoulder = self.shoulder(k, hand, g);
        let loose = Fingers { curl: 0.28, ..Fingers::default() };
        if let Some(p) = at {
            // Palms meet; the fingers go on past.
            let way = (p - shoulder).normalize_or(own(0.0, 0.0, 1.0));
            let held = Fingers { curl: 0.24, point: 0.0, clasp: 0.55 };
            let (faces, fingers, pole, short) = match hold {
                Hold::Closed => (own(-0.12, 0.0, 1.0), own(0.55, 0.85, 0.10), own(0.55, -1.0, -0.25), 0.0),
                Hold::Over => (own(-0.35, 0.10, 1.0), Vec3::Y + 0.35 * way, own(0.9, -0.1, 0.45), 0.0),
                _ => {
                    // The leader's hand is under the follower's. An elbow
                    // under a hand that goes up has nowhere to point.
                    let low = if matches!(hold, Hold::Lead(_)) { own(0.9, -0.6, 0.0) } else { own(0.55, -1.0, -0.45) };
                    let high = smooth((way.y + 0.25) / 0.75);
                    let up = if k == 0 { 1.0 } else { -1.0 };
                    (Vec3::Y * up + own(-0.55, 0.0, 0.0), way.with_y(0.35 * way.y + 0.12), low.lerp(own(0.9, -0.1, 0.45), high), 0.035)
                }
            };
            let aim = one.palm_on(hand, p, faces, fingers, pole);
            let back = aim.turn * one.build.palms[hand].fingers * short * size;
            return (Aim { wrist: aim.wrist - back, ..aim }, held, true);
        }
        let other = 1 - k;
        match hold {
            Hold::Closed if k == 0 => {
                // The leader's right hand below the left shoulder blade.
                // Where the arm gets too short it slides towards the side.
                let mut round = self.blade[1];
                for _ in 0..3 {
                    round -= round_plus(self.on_back(round, g).wrist.distance(shoulder) - 0.95 * self.long(k), 0.02 * size) / (0.16 * size);
                    // And farther round when the two are close.
                    round += round_plus(0.78 * self.long(k) - self.on_back(round, g).wrist.distance(shoulder), 0.02 * size) / (0.20 * size);
                    round = round.clamp(1.25, 2.9);
                }
                let aim = self.on_back(round, g);
                (aim, Fingers { curl: 0.10, ..loose }, true)
            }
            Hold::Closed => {
                // The follower's left hand on the leader's upper arm.
                let [_, arm, fore, _] = self.ones[other].joints.arms[1];
                let (a, b) = (g[other].pos[arm], g[other].pos[fore]);
                let (_, facing) = self.stands(other, v);
                let out = Quat::from_rotation_y(facing) * Vec3::new(-0.62, 0.70, 0.36);
                let bone = self.upper_arm(v, g);
                let p = a + bone * (0.40 * a.distance(b)) + out.reject_from_normalized(bone).normalize_or(Vec3::Y) * 0.056 * self.ones[other].build.size;
                let faces = (a + bone * (0.40 * a.distance(b)) - p).normalize_or(Vec3::NEG_Y);
                // Close by it goes on over the shoulder, for the elbow's sake.
                let near = round_plus(0.68 * self.long(k) - p.distance(shoulder), 0.04 * size);
                let p = p - Quat::from_rotation_y(facing) * Vec3::new(0.0, -0.10, 1.0) * near;
                let aim = one.palm_on(hand, p, faces, own(-0.45, 0.25, 1.0), own(1.0, -0.10, -0.15));
                (aim, Fingers { curl: 0.20, ..loose }, true)
            }
            Hold::Offer => {
                let sign = if hand == k { Sign::Offer } else { Sign::Wide };
                (one.gesture(hand, sign, 0.0, &g[k]), Fingers { curl: 0.16, ..loose }, false)
            }
            Hold::Over if k == 1 && self.style != Style::Salsa => {
                // Whoever turns this close keeps the free arm in, before the
                // waist.
                let aim = Aim {
                    wrist: shoulder + own(0.02, -0.27, 0.22) * size,
                    ..one.palm_on(hand, shoulder, own(-0.25, -1.0, 0.1), own(-0.45, 0.1, 0.9), own(0.8, -0.8, -0.3))
                };
                (Aim { palm: 0.0, ..aim }, Fingers { curl: 0.20, ..loose }, false)
            }
            Hold::Lead(_) | Hold::Over if self.style == Style::Salsa => {
                // Social dancers keep it bent, the hand at the waist: the
                // middle of what was measured.
                let aim = Aim {
                    wrist: shoulder + own(0.06, -0.33, 0.20) * size,
                    ..one.palm_on(hand, shoulder, own(-0.8, -0.6, 0.1), own(-0.25, 0.15, 0.95), own(0.6, -0.8, -0.5))
                };
                (Aim { palm: 0.0, ..aim }, Fingers { curl: 0.26, ..loose }, false)
            }
            Hold::Lead(_) | Hold::Over if self.style.latin() => {
                // The free arm goes out to the side, elbow soft.
                let aim = Aim {
                    wrist: shoulder + own(0.40 - 0.22 * v[BOW], 0.02 - 0.42 * v[BOW], 0.17) * size,
                    ..one.palm_on(hand, shoulder, own(-0.1, -1.0, 0.45), own(1.0, 0.22, 0.30), own(0.35, -1.0, -0.5))
                };
                (Aim { palm: 0.0, ..aim }, Fingers { curl: 0.12, ..loose }, false)
            }
            _ => (one.gesture(hand, Sign::Rest, 0.0, &g[k]), loose, false),
        }
    }

    /// The leader's right hand on the follower's back, so far round it.
    fn on_back(&self, round: f32, g: &[Globals; 2]) -> Aim {
        let turn = Quat::from_rotation_y(turn_of(&g[0], self.ones[0].joints.trunk[3]));
        // The hand goes on the way the forearm comes.
        let elbow = self.shoulder(0, 1, g) + turn * Vec3::new(-0.27, -0.06, 0.05) * self.ones[0].build.size;
        let (p, out) = self.ones[1].build.shape.point(&g[1], self.blade[0], round);
        let along = (p - elbow).reject_from_normalized(out).normalize_or(Vec3::NEG_Y);
        self.ones[0].palm_on(1, p, -out, along, turn * Vec3::new(-1.0, -0.20, -0.05))
    }

    /// The way the leader's right upper arm goes in hold, before that arm has
    /// been worked out: the follower's hand lies on it.
    fn upper_arm(&self, v: &Numbers, g: &[Globals; 2]) -> Vec3 {
        let one = &self.ones[0];
        let (aim, ..) = self.aim(0, 1, Hold::Closed, None, v, g);
        let aim = one.swung(1, aim, self.habits[0][1][Hold::Closed.index()], &g[0]);
        let mut now = g[0].clone();
        one.arm(1, aim, &mut now);
        let [_, arm, fore, _] = one.joints.arms[1];
        (now.pos[fore] - now.pos[arm]).normalize_or(Vec3::X)
    }

    // ---- making it fit -----------------------------------------------------

    /// How close they dance, how high the hand on the back lies and where the
    /// elbows go.
    fn fit(&mut self) {
        let mut v = [0.0; NUMBERS];
        for k in 0..2 {
            self.feet[k] = Default::default();
        }
        let pose = |d: &Self, v: &Numbers, g: &mut [Globals; 2]| {
            for (k, g) in g.iter_mut().enumerate() {
                d.torso(k, v, g);
            }
        };
        let mut g = [Globals::default(), Globals::default()];
        // Trunks come as close as a hand's breadth.
        let (mut inside, mut clear) = (0.15 * self.size, 0.75 * self.size);
        for _ in 0..10 {
            v[GAP] = 0.5 * (inside + clear);
            self.gaps[0] = v[GAP];
            pose(self, &v, &mut g);
            let room = (0..2).flat_map(|k| {
                let other = &self.ones[1 - k].build.shape;
                let g = &g;
                self.ones[k].build.shape.skin(&g[k]).map(move |p| other.gap(&g[1 - k], p))
            }).fold(f32::INFINITY, f32::min);
            if room < 0.035 { inside = v[GAP] } else { clear = v[GAP] }
        }
        self.gaps[0] = clear.max(0.44 * self.size);
        v[GAP] = self.gaps[0];
        pose(self, &v, &mut g);
        let near = self.shoulder(0, 1, &g);
        let want = self.shoulder(1, 0, &g).y - 0.13 * self.ones[1].build.size;
        let height = |up: f32| self.ones[1].build.shape.point(&g[1], up, 2.50).0.y;
        self.blade[0] = (0..=30).map(|i| 0.30 + 0.01 * i as f32).min_by(|a, b| (height(*a) - want).abs().total_cmp(&(height(*b) - want).abs())).unwrap_or(0.5);
        // As far round as the arm goes with some to spare.
        let far = |round: f32| self.on_back(round, &g).wrist.distance(near);
        self.blade[1] = (0..=20).map(|i| 2.50 - 0.05 * i as f32).find(|r| far(*r) < 0.93 * self.long(0)).unwrap_or(1.5);
        for hold in Hold::ALL {
            v[GAP] = match hold {
                Hold::Closed => self.closed_gap(),
                Hold::Offer => 0.5 * (self.gaps[1] + self.gaps[2]),
                Hold::Over => 0.54 * self.size,
                Hold::Free => self.gaps[2],
                _ => self.gaps[1],
            };
            pose(self, &v, &mut g);
            for (k, hand) in [(0, 1), (0, 0), (1, 0), (1, 1)] {
                let pair = if k == 0 { hand } else { 1 - hand };
                let at = self.joined(pair, hold, &v, &g);
                let (aim, ..) = self.aim(k, hand, hold, at, &v, &g);
                self.habits[k][hand][hold.index()] = self.ones[k].easiest(hand, aim, &g[k]).clamp(-0.6, 0.6);
            }
        }
    }

    fn closed_gap(&self) -> f32 {
        if self.style.latin() { self.gaps[0].max(0.46 * self.size) } else { self.gaps[0] }
    }

    /// Only the trunk, standing in hold: enough to fit hands to.
    fn torso(&self, k: usize, v: &Numbers, g: &mut Globals) {
        let one = &self.ones[k];
        let (at, yaw) = self.stands(k, v);
        let held = if self.style.latin() { 0.0 } else { self.hug(v) };
        let bend = if k == 0 { Vec3::new(0.02 - 0.03 * held, 0.0, 0.0) } else { Vec3::new(0.02 - 0.11 * held, 0.06 * held, 0.0) };
        let m = Trunk { bend, ..Trunk::default() };
        one.stand((at, Quat::from_rotation_y(yaw)), &m, [[0.0; 3]; 2], g);
    }
}

#[cfg(test)]
#[path = "dance/tests.rs"]
mod tests;
