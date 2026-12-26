// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A voice for somebody in a game: what they say or sing, and the face that
//! goes with it.
//!
//! [`SpokenLine`] is the face of one line, made once from the sounds of a voice
//! and their times (`sound,start_s,end_s`, as Ursula writes them). [`NpcVoice`]
//! says lines one after the other. It has no clock of its own: the game asks
//! what is said at a time and gives the *same* time to the sound
//! (`IslandSoundscape::set_voice` in `foreplay-audio`), so lips and voice
//! can't drift apart. Who made the recording doesn't matter here, and nothing
//! here depends on it.

use std::collections::VecDeque;
use std::sync::Arc;

use bevy_ecs::component::Component;
use foreplay_motion::feeling::Felt;
use foreplay_motion::performer::perform;
use foreplay_motion::speech::{Sound, Talk, timed};
use foreplay_motion::{FACE_MUSCLE_CHANNELS, FaceMuscleState};

/// Faces a second in a [`SpokenLine`]; in between they are mixed.
const FPS: f32 = 60.0;
/// The face comes to rest this long after the last sound (s).
const REST: f32 = 0.35;
/// From the face of a line that was cut short into the next (s).
const TURN: f64 = 0.12;

/// How a line is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Delivery {
    #[default]
    Said,
    /// Wider on long notes.
    Sung,
}

/// The face of somebody who says or sings one line: mouth, eyes, brows, head.
#[derive(Clone, Debug)]
pub struct SpokenLine {
    faces: Vec<Felt>,
    seconds: f32,
}

impl SpokenLine {
    /// `person`: whose way of looking around it is, such as their recipe's seed.
    #[must_use]
    pub fn new(sounds: &[Sound], how: Delivery, person: u64) -> Self {
        let last = sounds.iter().map(|s| s.end).filter(|e| e.is_finite()).fold(0.0, f32::max);
        let seconds = last + REST;
        let talk = Talk::builtin();
        let mouth = match how {
            Delivery::Said => talk.say(sounds, seconds, FPS),
            Delivery::Sung => talk.sing(sounds, seconds, FPS),
        };
        Self { faces: perform(&mouth, sounds, FPS, person), seconds }
    }

    /// From lines of `sound,start_s,end_s`. `None` when they can't be read.
    #[must_use]
    pub fn read(sounds: &str, how: Delivery, person: u64) -> Option<Self> {
        timed(sounds).map(|s| Self::new(&s, how, person))
    }

    /// Until the face is at rest again.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.seconds
    }

    /// The face `t` seconds into the line.
    #[must_use]
    pub fn at(&self, t: f32) -> Felt {
        let (Some(last), true) = (self.faces.len().checked_sub(1), t.is_finite()) else { return calm() };
        // Each face is that of the middle of its stretch.
        let x = (t * FPS - 0.5).clamp(0.0, last as f32);
        let i = x as usize;
        mix(&self.faces[i], &self.faces[(i + 1).min(last)], x.fract())
    }
}

fn calm() -> Felt {
    Felt { face: FaceMuscleState::neutral(), head: [0.0; 3] }
}

fn mix(a: &Felt, b: &Felt, by: f32) -> Felt {
    let mut m = *a;
    for i in 0..FACE_MUSCLE_CHANNELS {
        m.face.values[i] += (b.face.values[i] - a.face.values[i]) * by;
    }
    for i in 0..3 {
        m.head[i] += (b.head[i] - a.head[i]) * by;
    }
    m
}

/// When a line is said.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum When {
    /// Cutting short whatever they say.
    #[default]
    Now,
    /// After everything they have to say already.
    Next,
    /// Only if they say nothing.
    IfQuiet,
}

/// A line and what is heard of it: `S` is whatever the game plays sound with.
#[derive(Clone, Debug)]
pub struct Utterance<S> {
    pub line: Arc<SpokenLine>,
    pub sound: S,
}

#[derive(Clone, Debug)]
struct Speaking<S> {
    what: Utterance<S>,
    began: f64,
    /// The face they had when this began.
    from: Option<Felt>,
}

/// What somebody says, on the game's clock (seconds).
#[derive(Clone, Debug, Component)]
pub struct NpcVoice<S: Send + Sync + 'static> {
    now: Option<Speaking<S>>,
    next: VecDeque<Utterance<S>>,
}

impl<S: Send + Sync + 'static> Default for NpcVoice<S> {
    fn default() -> Self {
        Self { now: None, next: VecDeque::new() }
    }
}

impl<S: Send + Sync + 'static> NpcVoice<S> {
    /// Has them say something. `false` when they were asked to say it only if quiet, and aren't.
    pub fn say(&mut self, what: Utterance<S>, when: When, clock: f64) -> bool {
        self.step(clock);
        match when {
            When::IfQuiet if self.now.is_some() => return false,
            When::Next if self.now.is_some() => self.next.push_back(what),
            _ => {
                let from = self.face(clock);
                self.next.clear();
                self.now = Some(Speaking { what, began: clock, from });
            }
        }
        true
    }

    /// Stops them, with what they still wanted to say.
    pub fn hush(&mut self) {
        self.now = None;
        self.next.clear();
    }

    /// Goes on to what they say at `clock`.
    pub fn step(&mut self, clock: f64) {
        while let Some(n) = &self.now {
            let end = n.began + f64::from(n.what.line.seconds());
            if clock < end {
                return;
            }
            self.now = self.next.pop_front().map(|what| Speaking { what, began: end, from: None });
        }
    }

    #[must_use]
    pub fn talks(&self) -> bool {
        self.now.is_some()
    }

    /// What is heard, and how far into it they are at `clock` (s).
    #[must_use]
    pub fn sound(&self, clock: f64) -> Option<(&S, f32)> {
        self.now.as_ref().map(|n| (&n.what.sound, (clock - n.began) as f32))
    }

    /// Their face at `clock`, or `None` while they are quiet.
    #[must_use]
    pub fn face(&self, clock: f64) -> Option<Felt> {
        let n = self.now.as_ref()?;
        let t = clock - n.began;
        let face = n.what.line.at(t as f32);
        Some(match &n.from {
            Some(from) if t < TURN => mix(from, &face, (t / TURN).clamp(0.0, 1.0) as f32),
            _ => face,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str = "sound,start_s,end_s\nsil,0,0.3\nm,0.3,0.42\naa,0.42,0.9\np,0.9,1.0\nah,1.0,1.4\nsil,1.4,1.5\n";
    const JAW: usize = 57;
    const EYES: usize = 52;

    fn line() -> Arc<SpokenLine> {
        Arc::new(SpokenLine::read(LINE, Delivery::Said, 7).unwrap())
    }

    fn says(sound: u8) -> Utterance<u8> {
        Utterance { line: line(), sound }
    }

    /// The jaw is open on the vowels and up for the *m* and the *p*, when the
    /// sounds say so; the eyes don't stand still.
    #[test]
    fn the_face_keeps_the_times_of_the_voice() {
        for how in [Delivery::Said, Delivery::Sung] {
            let l = SpokenLine::read(LINE, how, 7).unwrap();
            let jaw = |t: f32| l.at(t).face.values[JAW];
            assert!(jaw(0.65) > jaw(0.36) + 0.05 && jaw(0.65) > jaw(0.95) + 0.05, "{how:?}: {} {} {}", jaw(0.36), jaw(0.65), jaw(0.95));
            assert!((l.seconds() - 1.85).abs() < 1e-3);
            let looks: Vec<f32> = (0..150).map(|i| l.at(i as f32 * 0.01).face.values[EYES]).collect();
            let (low, high) = looks.iter().fold((1.0f32, -1.0f32), |(a, b), x| (a.min(*x), b.max(*x)));
            assert!(high - low > 0.03, "{how:?}: eyes stand still");
        }
    }

    #[test]
    fn no_jump_between_two_pictures() {
        let l = line();
        for i in 0..1850 {
            let (a, b) = (l.at(i as f32 * 1e-3), l.at((i + 1) as f32 * 1e-3));
            assert!((a.face.values[JAW] - b.face.values[JAW]).abs() < 0.03);
        }
        for t in [-5.0, 99.0, f32::NAN] {
            assert!(l.at(t).face.values.iter().all(|v| v.is_finite()));
        }
        assert!(SpokenLine::new(&[], Delivery::Said, 1).at(0.1).face.values.iter().all(|v| v.is_finite()));
        assert!(SpokenLine::read("aa,zero,1", Delivery::Said, 1).is_none());
    }

    #[test]
    fn one_line_after_the_other() {
        let mut v = NpcVoice::default();
        assert!(v.face(0.0).is_none() && v.sound(0.0).is_none());
        assert!(v.say(says(1), When::Now, 100.0));
        assert!(v.say(says(2), When::Next, 100.5));
        assert!(!v.say(says(3), When::IfQuiet, 100.6));
        assert_eq!(v.sound(101.0), Some((&1, 1.0)));
        // The second begins where the first ends, whenever somebody looks.
        v.step(102.2);
        let (s, t) = v.sound(102.2).unwrap();
        assert!(*s == 2 && (t - 0.35).abs() < 1e-3, "{s} {t}");
        v.step(110.0);
        assert!(!v.talks());
        assert!(v.say(says(3), When::IfQuiet, 110.0));
    }

    /// Cut short: the new line is heard at once, and the face goes over to it.
    #[test]
    fn cut_short_without_a_jump() {
        let mut v = NpcVoice::default();
        v.say(says(1), When::Now, 0.0);
        v.say(says(9), When::Next, 0.1);
        let before = v.face(0.65).unwrap();
        v.say(says(2), When::Now, 0.65);
        assert_eq!(v.sound(0.65), Some((&2, 0.0)));
        let after = v.face(0.65).unwrap();
        assert!((before.face.values[JAW] - after.face.values[JAW]).abs() < 1e-4);
        v.step(3.0);
        assert!(!v.talks(), "what they wanted to say before is forgotten");
        v.say(says(1), When::Now, 5.0);
        v.hush();
        assert!(!v.talks());
    }
}
