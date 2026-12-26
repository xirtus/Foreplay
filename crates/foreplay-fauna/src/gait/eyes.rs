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
//! - Apes and monkeys: how often, how long, and how many of their blinks go with a look
//!   elsewhere, each kind as counted in zoos (Tada and others 2013, 71 species,
//!   10.1371/journal.pone.0066018).
//!
//! - Crocodiles and alligators: the lower lid shuts the eye, never the upper one, and the ball
//!   is drawn in; a third lid sweeps over it, alone or with them. Many minutes may pass
//!   between two blinks ("The Various Ways in Which Birds Blink" 2023, which films
//!   crocodilians too, 10.3390/ani13233656; Young and others 2022, 10.1111/joa.13752).
//!
//! Guessed: that a crocodile blinks every five minutes, and how fast; that elephants and hippos blink like horses, a mandrill like a drill; that apes
//! and monkeys shut the eye in a third of the time and always all the way; that all wild dogs, bears and raccoons blink like dogs, all hoofed animals like
//! horses, and small prey as seldom as cats; how fast dogs blink; how often and how far they
//! all look about; how long a brow stays up and how far it goes.

use super::{Head, Intent, Walker, ease, toward};
use crate::coat::smooth;
use bevy_math::{Vec2, vec2};
use foreplay_motion::animal::land;

/// How a kind blinks: how often a minute, and which share of that hardly begins, goes half way
/// and shuts the eye (what is left squeezes it). How many are of one eye alone. Seconds to
/// shut and to open, and the share of the way up that goes as quickly as it came down.
#[derive(Clone, Copy, Debug)]
struct Blinks {
    often: f32,
    kinds: [f32; 3],
    alone: f32,
    takes: [f32; 2],
    springs: f32,
    /// How many of them go with a look elsewhere.
    looks: f32,
    /// Of those with a third lid: how many it does alone, and how many without it.
    third: Option<[f32; 2]>,
}

const HORSE: Blinks = Blinks { often: 18.9, kinds: [0.297, 0.335, 0.308], alone: 0.226, takes: [0.162, 0.316], springs: 0.0, looks: 0.0, third: None };
const DOG: Blinks = Blinks { often: 22.0, kinds: [0.44, 0.44, 0.12], alone: 0.0, takes: [0.08, 0.20], springs: 0.2, looks: 0.0, third: None };
const CAT: Blinks = Blinks { often: 0.35, kinds: [0.0, 0.0, 1.0], alone: 0.0, takes: [0.018, 0.33], springs: 0.45, looks: 0.0, third: None };

const CROC: Blinks = Blinks { often: 0.2, kinds: [0.0, 0.0, 1.0], alone: 0.0, takes: [0.15, 0.40], springs: 0.0, looks: 0.0, third: Some([0.6, 0.2]) };

/// An ape or a monkey: how often a minute, for how long, and how many with a look elsewhere.
const fn ape(often: f32, long: f32, looks: f32) -> Blinks {
    // Whole ones, the last of the way up slow.
    Blinks { often, kinds: [0.0, 0.0, 1.0], alone: 0.0, takes: [long / 3.0, long / 2.25], springs: 0.0, looks, third: None }
}

const APES: [(&str, Blinks); 7] = [
    ("gorilla", ape(29.4, 0.335, 0.392)),
    ("chimpanzee", ape(19.4, 0.272, 0.457)),
    ("orangutan", ape(6.8, 0.276, 0.508)),
    ("gibbon", ape(8.5, 0.244, 0.824)),
    ("mandrill", ape(11.1, 0.223, 0.684)),
    ("macaque", ape(15.1, 0.234, 0.387)),
    ("capuchin", ape(8.5, 0.315, 0.512)),
];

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
    /// And how far the third lid goes over them.
    drawn: f32,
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
    /// How far a third lid is over the eyes, 0 to 1, in crocodiles and alligators.
    pub third: f32,
}

/// What makes one animal's eyes go, besides chance.
struct Mood {
    blinks: Blinks,
    /// How often a minute it lifts its brow, and how high at most.
    brows: (f32, f32),
    seed: u64,
    sleeps: bool,
    alarm: f32,
    /// Where it has to look: ahead round a bend, or straight on.
    bend: f32,
    still: bool,
}

/// A throw of the dice from 0 to 1, the same for the same animal each time.
fn throw(seed: u64, what: u32, count: u32) -> f32 {
    let mut x = seed ^ (u64::from(what) << 40) ^ (u64::from(count) << 8);
    for _ in 0..2 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
    }
    (x >> 40) as f32 / (1u64 << 24) as f32
}

impl Eyes {
    /// Whether it is time again for the `what`th of these; they come at random, so often a
    /// minute.
    fn comes(&mut self, seed: u64, what: usize, dt: f32, often: f32) -> Option<u32> {
        let (left, count) = self.until[what];
        // The first throw only says when to begin.
        if count > 0 && left > 0.0 {
            self.until[what].0 = left - dt * often / 60.0;
            return None;
        }
        // Counted in blinks and not in seconds, so that the wait changes with how often.
        let wait = 0.15 - 0.924 * (1.0 - 0.98 * throw(seed, what as u32, count)).ln();
        self.until[what] = (wait, count + 1);
        (count > 0).then_some(count)
    }

    fn step(&mut self, dt: f32, mood: &Mood) {
        let Mood { blinks, seed, sleeps, .. } = *mood;
        // One that is startled keeps its eyes open.
        let often = blinks.often * (1.0 - 0.45 * mood.alarm);
        let lasts = blinks.takes[0] + 1.5 * blinks.takes[1];
        // Counted from the end of the last one.
        let often = often / (1.0 - often * lasts / 60.0);
        let mut away = false;
        if self.blink > 0.0 {
            self.blink += dt;
            if self.blink > lasts {
                self.blink = 0.0;
            }
        } else if let Some(n) = self.comes(seed, 0, dt, often)
            && !sleeps
        {
            let kind = throw(seed, 10, n);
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
            let alone = throw(seed, 11, n) / blinks.alone.max(1e-6);
            self.how = if alone < 0.5 {
                [far, 0.0]
            } else if alone < 1.0 {
                [0.0, far]
            } else {
                [far; 2]
            };
            self.drawn = 0.0;
            if let Some([only, without]) = blinks.third {
                let which = throw(seed, 13, n);
                self.drawn = f32::from(u8::from(which >= without));
                if which >= 1.0 - only {
                    self.how = [0.0; 2];
                }
            }
            self.blink = f32::MIN_POSITIVE;
            away = throw(seed, 12, n) < blinks.looks;
        }
        if away {
            self.until[1].0 = 0.0;
        }
        if let Some(n) = self.comes(seed, 1, dt, 24.0) {
            // Back to the middle every other time.
            let far = if n % 2 == 0 { 0.0 } else { 1.0 };
            self.aim = far * vec2(0.24 * (2.0 * throw(seed, 20, n) - 1.0), 0.14 * (2.0 * throw(seed, 21, n) - 1.0));
        }
        // The eyes are round a bend before the head is.
        let ahead = if mood.still || sleeps { Vec2::ZERO } else { self.aim + vec2((0.12 * mood.bend).clamp(-0.20, 0.20), 0.0) };
        // At 200 degrees a second, as such small looks go.
        self.looks += (ahead - self.looks).clamp_length_max(3.5 * dt);
        let (often, most) = mood.brows;
        if self.brow > 0.0 {
            self.brow += dt;
            if self.brow > BROW.iter().sum() {
                self.brow = 0.0;
            }
        } else if let Some(n) = self.comes(seed, 2, dt, often)
            && !sleeps
        {
            self.high = most * (0.3 + 0.7 * throw(seed, 30, n));
            self.brow = f32::MIN_POSITIVE;
        }
        self.wide = toward(self.wide, mood.alarm, 6.0, dt);
    }

    /// How they stand now; `sleeps` is how far sleep has shut them.
    fn glance(&self, b: &Blinks, sleeps: f32) -> Glance {
        if let Some(so) = self.held {
            return so;
        }
        let [shuts, opens] = b.takes;
        let blink = if self.blink <= 0.0 {
            0.0
        } else if self.blink < shuts {
            ease(self.blink / shuts)
        } else {
            let t = self.blink - shuts;
            let quick = b.springs * smooth(0.0, 2.0 * shuts, t);
            // It runs out slowly, and is all but over when the time is.
            (1.0 - quick) * (1.0 - smooth(0.0, 1.0, (t / (1.5 * opens)).sqrt()))
        };
        let [up, stays, down] = BROW;
        let brow = if self.brow <= 0.0 { 0.0 } else { self.high * smooth(0.0, up, self.brow) * smooth(up + stays + down, up + stays, self.brow) };
        let awake = 1.0 - sleeps.min(1.0);
        Glance { shut: self.how.map(|far| sleeps.max(far * blink)), looks: self.looks * awake, brow, wide: self.wide * awake, third: if b.third.is_some() { sleeps.clamp(self.drawn * blink, 1.0) } else { 0.0 } }
    }
}

/// The eyes of one that has no [`Walker`]: it blinks and looks about as its kind does. Step it
/// with the world and hand its [`Glance`] to the body.
#[derive(Clone, Debug)]
pub struct Blinker {
    eyes: Eyes,
    blinks: Blinks,
    seed: u64,
    shuts: f32,
}

impl Blinker {
    /// For an ape or a monkey of that [name](crate::primate::Kind::name).
    #[must_use]
    pub fn ape(name: &str, seed: u64) -> Option<Self> {
        let blinks = APES.iter().find(|a| a.0 == name)?.1;
        Some(Self { eyes: Eyes::default(), blinks, seed, shuts: 0.0 })
    }

    /// `alarm` 0 to 1 is how frightened it is.
    pub fn step(&mut self, dt: f32, alarm: f32, asleep: bool) {
        self.shuts = toward(self.shuts, if asleep { 1.08 } else { 0.0 }, 2.0, dt);
        let mood = Mood { blinks: self.blinks, brows: (0.0, 0.0), seed: self.seed, sleeps: self.shuts > 0.5, alarm: alarm.clamp(0.0, 1.0), bend: 0.0, still: false };
        self.eyes.step(dt, &mood);
    }

    #[must_use]
    pub fn glance(&self) -> Glance {
        self.eyes.glance(&self.blinks, self.shuts)
    }
}

impl Walker {
    fn blinks(&self) -> Blinks {
        match self.way {
            Some(land::HORSE | land::DEER | land::OX | land::CAMEL | land::GIRAFFE | land::PIG | land::HIPPO | land::ELEPHANT) => HORSE,
            Some(land::DOG | land::BEAR | land::RACCOON) => DOG,
            Some(land::CROCODILE | land::ALLIGATOR) => CROC,
            _ => CAT,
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

    pub(super) fn glances(&mut self, dt: f32, want: &Intent) {
        if self.plan.first_socket().is_none() {
            return;
        }
        let mood = Mood {
            blinks: self.blinks(),
            brows: self.brows(),
            seed: self.plan.seed,
            sleeps: self.shuts() > 0.5,
            alarm: want.alarm.clamp(0.0, 1.0),
            bend: want.turn,
            still: matches!(want.head, Head::Howl),
        };
        self.eyes.step(dt, &mood);
    }

    /// Hold its eyes so, for a scene or a picture, or let them go their own way with `None`.
    /// Only one [with lids](crate::Plan::with_lids) shows it.
    pub fn holds_eyes(&mut self, so: Option<Glance>) {
        self.eyes.held = so;
    }

    /// How its eyes stand now.
    pub fn glance(&self) -> Glance {
        self.eyes.glance(&self.blinks(), self.shuts())
    }
}
