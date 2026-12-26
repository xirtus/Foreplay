//! What goes on round the eyes of an animal with [lids](crate::Plan::with_lids): it blinks,
//! looks about, and one that has the muscle for it lifts its inner brow.
//!
//! Measured:
//! - Horses: 18.9 blinks a minute. 30 % of them hardly begin, 33 % go half way, 31 % shut the
//!   eye and 6 % squeeze it; 23 % are of one eye alone. They shut in 0.162 s and open in
//!   0.316 s ("Blink patterns and kinematics of eyelid motion in ophthalmologically normal
//!   horses", ten mares). A startled one blinks half as often, 5.8 to 6.2 times in place of
//!   11 (10.1038/s41598-020-78386-z).
//! - Cats: 0.2 to 0.5 whole blinks a minute (Gruart and others 1995,
//!   10.1152/jn.1995.74.1.226), shut in 15 to 20 ms, with a quick start of 30 ms upwards and
//!   200 to 400 ms for the rest (Trigo and others 2003, 10.1113/jphysiol.2002.033258).
//! - Dogs: 22 a minute, of which 2.5 whole and 15 part of the way: Shih-tzus, the only breed we
//!   found counted (10.1186/s13028-024-00724-2).
//! - Dogs lift the inner brow 10 times in two minutes before a person, wolves twice and only a
//!   little: wolves lack the muscle (Kaminski and others 2019, 10.1073/pnas.1820653116).
//! - Horses have that muscle too (Wathan and others 2015, 10.1371/journal.pone.0131738).
//! - An upper lid goes up and down with the eye, by the same angle (Becker and Fuchs 1988,
//!   10.1152/jn.1988.60.4.1227, people and monkeys; cats have such lid saccades too).
//!
//! Guessed: that all wild dogs, bears and raccoons blink like dogs, all hoofed animals like
//! horses, and small prey as seldom as cats; how fast dogs blink; how often and how far they
//! all look about; how long a brow stays up and how far it goes.

use super::{Head, Intent, Walker, ease, toward};
use crate::coat::smooth;
use bevy_math::{Vec2, vec2};
use foreplay_motion::animal::land;

/// How a kind blinks: how often a minute, and which share of that hardly begins, goes half way
/// and shuts the eye (what is left squeezes it). How many are of one eye alone. Seconds to
/// shut and to open, and the share of the way up that goes as quickly as it came down.
struct Blinks {
    often: f32,
    kinds: [f32; 3],
    alone: f32,
    takes: [f32; 2],
    springs: f32,
}

const HORSE: Blinks = Blinks { often: 18.9, kinds: [0.297, 0.335, 0.308], alone: 0.226, takes: [0.162, 0.316], springs: 0.0 };
const DOG: Blinks = Blinks { often: 22.0, kinds: [0.44, 0.44, 0.12], alone: 0.0, takes: [0.08, 0.20], springs: 0.2 };
const CAT: Blinks = Blinks { often: 0.35, kinds: [0.0, 0.0, 1.0], alone: 0.0, takes: [0.018, 0.33], springs: 0.45 };

/// Seconds a brow takes up, stays and takes down.
const BROW: [f32; 3] = [0.18, 0.55, 0.40];

/// What it does with its eyes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Eyes {
    /// Seconds until the next blink, the next look and the next brow, each with how many
    /// there were.
    until: [(f32, u32); 3],
    /// Seconds into a blink, 0 for none, and how far it shuts the left and the right eye.
    blink: f32,
    how: [f32; 2],
    /// Where it looks, in radians from straight ahead: to its left and up; and where to.
    looks: Vec2,
    aim: Vec2,
    /// Seconds with a brow lifted, 0 for none, and how high.
    brow: f32,
    high: f32,
    /// How far its eyes are open in fright.
    wide: f32,
    held: Option<Glance>,
}

/// How the eyes and what is round them stand.
#[derive(Clone, Copy, Debug, Default)]
pub struct Glance {
    /// How far the left and the right eye are shut, 0 to 1, and a little over 1 squeezed.
    pub shut: [f32; 2],
    /// Where it looks, in radians from straight ahead: to its left and up.
    pub looks: Vec2,
    /// How far the inner brow is up, 0 to 1.
    pub brow: f32,
    /// How far the upper lids are drawn back in fright, 0 to 1.
    pub wide: f32,
}

impl Walker {
    fn blinks(&self) -> &'static Blinks {
        match self.way {
            Some(land::HORSE | land::DEER | land::OX | land::CAMEL | land::GIRAFFE | land::PIG | land::HIPPO | land::ELEPHANT) => &HORSE,
            Some(land::DOG | land::BEAR | land::RACCOON) => &DOG,
            _ => &CAT,
        }
    }

    /// How often a minute it lifts its brow, and how high at most: none where no such
    /// muscle is known to us.
    fn brows(&self) -> (f32, f32) {
        match self.plan.name {
            "dog" => (5.0, 1.0),
            // The same muscle is there, but nobody has counted how often.
            "riding horse" | "zebra" => (1.0, 0.6),
            "grey wolf" | "male grey wolf" | "coyote" | "red fox" => (1.0, 0.35),
            _ => (0.0, 0.0),
        }
    }

    /// A throw of the dice from 0 to 1, the same for the same animal each time.
    fn throw(&self, what: u32, count: u32) -> f32 {
        let mut x = self.plan.seed ^ (u64::from(what) << 40) ^ (u64::from(count) << 8);
        for _ in 0..2 {
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
        }
        (x >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Whether it is time again for the `what`th of these; they come at random, so often a
    /// minute.
    fn comes(&mut self, what: usize, dt: f32, often: f32) -> Option<u32> {
        let (left, count) = self.eyes.until[what];
        // The first throw only says when to begin.
        if count > 0 && left > 0.0 {
            self.eyes.until[what].0 = left - dt * often / 60.0;
            return None;
        }
        // Counted in blinks and not in seconds, so that the wait changes with how often.
        let wait = 0.15 - 0.924 * (1.0 - 0.98 * self.throw(what as u32, count)).ln();
        self.eyes.until[what] = (wait, count + 1);
        (count > 0).then_some(count)
    }

    pub(super) fn glances(&mut self, dt: f32, want: &Intent) {
        if !self.plan.first_socket().is_some() {
            return;
        }
        let blinks = self.blinks();
        let sleeps = self.shuts() > 0.5;
        // One that is startled keeps its eyes open.
        let often = blinks.often * (1.0 - 0.45 * want.alarm.clamp(0.0, 1.0));
        let lasts = blinks.takes[0] + 1.5 * blinks.takes[1];
        // Counted from the end of the last one.
        let often = often / (1.0 - often * lasts / 60.0);
        if self.eyes.blink > 0.0 {
            self.eyes.blink += dt;
            if self.eyes.blink > lasts {
                self.eyes.blink = 0.0;
            }
        } else if let Some(n) = self.comes(0, dt, often)
            && !sleeps
        {
            let kind = self.throw(10, n);
            let [least, half, whole] = blinks.kinds;
            let far = if kind < least {
                0.25
            } else if kind < least + half {
                0.55
            } else if kind < least + half + whole {
                1.08
            } else {
                1.15
            };
            let alone = self.throw(11, n) / blinks.alone.max(1e-6);
            self.eyes.how = if alone < 0.5 {
                [far, 0.0]
            } else if alone < 1.0 {
                [0.0, far]
            } else {
                [far; 2]
            };
            self.eyes.blink = f32::MIN_POSITIVE;
        }
        if let Some(n) = self.comes(1, dt, 24.0) {
            // Back to the middle every other time.
            let far = if n % 2 == 0 { 0.0 } else { 1.0 };
            self.eyes.aim = far * vec2(0.24 * (2.0 * self.throw(20, n) - 1.0), 0.14 * (2.0 * self.throw(21, n) - 1.0));
        }
        // The eyes are round a bend before the head is.
        let ahead = if matches!(want.head, Head::Howl) || sleeps { Vec2::ZERO } else { self.eyes.aim + vec2((0.12 * want.turn).clamp(-0.20, 0.20), 0.0) };
        // At 200 degrees a second, as such small looks go.
        self.eyes.looks += (ahead - self.eyes.looks).clamp_length_max(3.5 * dt);
        let (often, most) = self.brows();
        if self.eyes.brow > 0.0 {
            self.eyes.brow += dt;
            if self.eyes.brow > BROW.iter().sum() {
                self.eyes.brow = 0.0;
            }
        } else if let Some(n) = self.comes(2, dt, often)
            && !sleeps
        {
            self.eyes.high = most * (0.3 + 0.7 * self.throw(30, n));
            self.eyes.brow = f32::MIN_POSITIVE;
        }
        self.eyes.wide = toward(self.eyes.wide, want.alarm.clamp(0.0, 1.0), 6.0, dt);
    }

    /// Hold its eyes so, for a scene or a picture, or let them go their own way with `None`.
    /// Only one [with lids](crate::Plan::with_lids) shows it.
    pub fn holds_eyes(&mut self, so: Option<Glance>) {
        self.eyes.held = so;
    }

    /// How its eyes stand now.
    pub fn glance(&self) -> Glance {
        if let Some(so) = self.eyes.held {
            return so;
        }
        let e = &self.eyes;
        let b = self.blinks();
        let [shuts, opens] = b.takes;
        let blink = if e.blink <= 0.0 {
            0.0
        } else if e.blink < shuts {
            ease(e.blink / shuts)
        } else {
            let t = e.blink - shuts;
            let quick = b.springs * smooth(0.0, 2.0 * shuts, t);
            // It runs out slowly, and is all but over when the time is.
            (1.0 - quick) * (1.0 - smooth(0.0, 1.0, (t / (1.5 * opens)).sqrt()))
        };
        let [up, stays, down] = BROW;
        let brow = if e.brow <= 0.0 { 0.0 } else { e.high * smooth(0.0, up, e.brow) * smooth(up + stays + down, up + stays, e.brow) };
        let sleeps = self.shuts();
        Glance { shut: e.how.map(|far| sleeps.max(far * blink)), looks: e.looks * (1.0 - sleeps.min(1.0)), brow, wide: e.wide * (1.0 - sleeps.min(1.0)) }
    }
}
