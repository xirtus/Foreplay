// SPDX-License-Identifier: MPL-2.0
//! The faces of the people in the island's picture. Each of them has a shape for a calm face, one
//! for a blink and a few for every feeling; whoever is near shows what Eris says they feel.

use foreplay_eris::inner::Feels;
use foreplay_eris::living::life::Nature5;
use foreplay_motion::face_instinct::FaceMuscleState;
use foreplay_motion::feeling::{Heart, Manner};
use foreplay_people::FaceMuscles;
use foreplay_persona::face_instinct_bridge::instinct_to_face_muscles;

/// Happy, sad, angry, afraid, disgusted, surprised, in pain.
const FEELINGS: usize = 7;
const STEPS: usize = 3;
const CALM: u32 = 0;
const BLINK: u32 = 1;
/// Who wears makeup shows no more than this: every look needs a layer for every shape, and few
/// in a street ever feel more.
const MADE_UP: usize = 2;
/// A face goes from one step to the next in so many seconds.
const PACE: f32 = 0.045;

/// The muscles of every shape but the calm one, for somebody's own way of showing things.
pub fn all(person: u64) -> impl Iterator<Item = FaceMuscles> {
    let blink = FaceMuscles { blink: [1.0; 2], ..Default::default() };
    let felt = (0..FEELINGS * STEPS).map(move |i| {
        let mut feels = [0.0; FEELINGS];
        feels[i / STEPS] = (i % STEPS + 1) as f32 / STEPS as f32;
        let (mut heart, silent) = (Heart::new(person), FaceMuscleState::neutral());
        let mut face = silent;
        for _ in 0..120 {
            face = heart.step(&feels, &silent, 1.0 / 30.0).face;
        }
        instinct_to_face_muscles(&face)
    });
    std::iter::once(blink).chain(felt)
}

/// Which shapes have layers of makeup, in the order of the layers; the calm one is 0.
pub fn made_up() -> impl Iterator<Item = usize> {
    (0..2 + FEELINGS * STEPS).filter(|&i| i < 2 || (i - 2) % STEPS < MADE_UP)
}

/// What somebody shows, moment by moment.
pub struct Mien {
    heart: Heart,
    /// Which feeling, and how strongly: 0 is calm.
    feeling: usize,
    step: usize,
    since: f32,
    /// Seconds to the next blink; it lasts while this is below nothing.
    blink: f32,
    often: f32,
}

impl Mien {
    /// `own` is 0..1 and theirs alone.
    pub fn new(seed: u64, n: &Nature5, own: f32) -> Self {
        let manner = Manner::of(n.social, n.kind, n.hot, n.bold, n.honest);
        Self { heart: Heart::new(seed).with(manner), feeling: 0, step: 0, since: 0.0, blink: 4.0 * own, often: 2.5 + 3.0 * own }
    }

    pub fn go(&mut self, feels: &Feels, dt: f32) {
        self.heart.step(&feels.all(), &FaceMuscleState::neutral(), dt);
        self.blink -= dt;
        if self.blink < -0.14 {
            self.blink = self.often;
        }
        self.since += dt;
        if self.since < PACE {
            return;
        }
        let shown = self.heart.shown();
        // a face shows one feeling at a time, and lets go of it before it takes up another
        let (most, much) = (0..FEELINGS).map(|k| (k, shown[k])).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or_default();
        if self.step == 0 {
            self.feeling = most;
        }
        let aim = if most == self.feeling { much.sqrt() * STEPS as f32 } else { 0.0 };
        // what is felt quietly is still to be seen, and a little more or less does not make it flicker
        let next = if aim > self.step as f32 + 0.6 { self.step + 1 } else if aim < self.step as f32 - 0.6 { self.step - 1 } else { return };
        (self.step, self.since) = (next.min(STEPS), 0.0);
    }

    /// How much there is to see.
    pub fn much(&self) -> f32 {
        self.heart.shown().into_iter().fold(0.0, f32::max)
    }

    /// Which of the shapes, and of the layers of makeup if they wear any.
    pub fn face(&self, made_up: bool) -> (u32, u32) {
        let at = |step: usize, steps: usize| 2 + (self.feeling * steps + step - 1) as u32;
        match self.step {
            0 if self.blink < 0.0 => (BLINK, BLINK),
            0 => (CALM, CALM),
            s if made_up => (at(s.min(MADE_UP), STEPS), at(s.min(MADE_UP), MADE_UP)),
            s => (at(s, STEPS), 0),
        }
    }
}
