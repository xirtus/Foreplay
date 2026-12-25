// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real people at the drums, the guitar and the piano
//! ([`foreplay_motion::music`]): their own fingertips are on the keys and
//! strings that sound, their own fingers lie round the sticks.
//!
//! ```no_run
//! use foreplay_people::{Musician, Person};
//! use foreplay_motion::music::{Skill, tunes};
//!
//! let person = Person::random(3).unwrap();
//! // Any notes: a MIDI file, or a tune of ours.
//! let mut pianist = Musician::new(&person, Skill::Piano, &tunes::fur_elise()).unwrap();
//! pianist.play(2.5); // seconds into the piece
//! let skin = person.pose(&pianist.pose()).unwrap();
//! ```

use crate::face::FaceMuscles;
use crate::grip::Hand;
use crate::together::Partner;
use crate::{Person, PoseSpec, Side};
use bevy_math::{Quat, Vec3};
use foreplay_motion::music::fingers::HandShape;
use foreplay_motion::music::{self, Guitar, Piano, Played, Score, Skill};

fn ease(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Somebody who plays an instrument.
pub struct Musician {
    /// Their piano, guitar or drums, and what they do with them.
    pub playing: music::Musician,
    body: Partner,
    hands: [Hand; 2],
    /// Seen from the rest axes of their own body.
    shapes: [HandShape; 2],
    now: Played,
    at: f32,
}

/// What hands on an instrument hold down ([`Musician::hears`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Held {
    /// The piano keys that are down, as MIDI has them.
    pub keys: Vec<u8>,
    /// The fret each string is held at, highest string first; 0 is open.
    pub frets: [u8; 6],
    /// Strings that skin only touches, which would sound dull.
    pub damped: [bool; 6],
}

impl Musician {
    /// Learns the piece: every note gets its finger or stick (well under a
    /// second for some minutes of music). `None` without leg or finger
    /// joints.
    #[must_use]
    pub fn new(person: &Person, skill: Skill, score: &Score) -> Option<Self> {
        let body = Partner::new(person)?;
        let hands = [Hand::new(person, Side::Left)?, Hand::new(person, Side::Right)?];
        let shapes = [hands[0].shape(), hands[1].shape()];
        // From rest to the flat hand straight out that the motion has.
        let known = [0, 1].map(|h| HandShape { own: body.palm_turn(h) * shapes[h].own, ..shapes[h].clone() });
        let playing = music::Musician::new(skill, score, body.build.clone(), known);
        Some(Self { playing, body, hands, shapes, now: Played::default(), at: 0.0 })
    }

    /// `t` seconds into the piece. Any moment, in any order.
    pub fn play(&mut self, t: f32) -> &Played {
        self.at = t;
        self.playing.at(t, &mut self.now);
        &self.now
    }

    #[must_use]
    pub fn now(&self) -> &Played {
        &self.now
    }

    /// The pose for [`Person::pose`]: the player sits at the origin and looks
    /// to +Z.
    pub fn pose(&mut self) -> PoseSpec {
        self.body.follow(&self.now.body);
        let mut bends = [[[0.0; 4]; 5]; 2];
        for h in 0..2 {
            let (driver, pose) = self.body.parts();
            let bone = driver.hand(h);
            let (wrist, turn) = self.playing.wrist(h, &self.now);
            // To the degree: a fingertip is far from the wrist.
            driver.reach(h, wrist, turn * self.shapes[h].own.inverse(), pose);
            bends[h] = self.now.hands[h].bends(&self.shapes[h], pose.pos[bone], pose.world[bone] * self.shapes[h].own);
        }
        let mut spec = self.body.spec();
        for h in 0..2 {
            self.hands[h].bend(&self.shapes[h], &bends[h], &mut spec);
        }
        spec
    }

    /// Where the skull's joint is after [`Self::pose`], and its turn from
    /// rest: for eyes, hair and hats that ride on the head.
    #[must_use]
    pub fn skull(&self) -> (Vec3, Quat) {
        self.body.skull()
    }

    /// What this skin, of [`Self::pose`], would sound on the real instrument:
    /// nothing is asked of the notes, only which keys are down under it, or
    /// how short it holds each string. For the drums, nothing.
    #[must_use]
    pub fn hears(&self, person: &Person, skin: &[[f32; 3]]) -> Held {
        let mut held = Held::default();
        // The middle and the edges of the triangles too, or a fingertip
        // could slip by a string.
        let points = |on: &dyn Fn(Vec3) -> Vec3, near: &dyn Fn(Vec3) -> bool, each: &mut dyn FnMut(Vec3)| {
            for t in person.triangles() {
                let [a, b, c] = t.map(|i| on(Vec3::from(skin[i as usize])));
                if near(a) {
                    [a, b, c, (a + b) / 2.0, (b + c) / 2.0, (a + c) / 2.0, (a + b + c) / 3.0].into_iter().for_each(&mut *each);
                }
            }
        };
        if let Some(piano) = self.playing.piano() {
            let mut deep = [0.0f32; 128];
            points(&|p| p, &|p| p.z > piano.front - 0.02 && (p.y - piano.top).abs() < 0.05, &mut |p| {
                let back = p.z - piano.front;
                for key in Piano::KEYS {
                    let off = Piano::across(key) - p.x;
                    let (on, top) = if Piano::is_black(key) {
                        (back > Piano::BLACK && off.abs() < 0.0045, piano.top + Piano::RAISED)
                    } else {
                        // White keys are whole in front of the black ones.
                        let [low, high] = if back > Piano::BLACK { Piano::room(key) } else { [-0.5 * Piano::WHITE, 0.5 * Piano::WHITE] };
                        (back > 0.0 && off > low + 0.001 && off < high - 0.001, piano.top)
                    };
                    if on {
                        deep[usize::from(key)] = deep[usize::from(key)].max(top - p.y);
                    }
                }
            });
            held.keys = Piano::KEYS.filter(|k| deep[usize::from(*k)] > 0.5 * Piano::DIP).collect();
        }
        if let Some((at, turn)) = self.now.guitar {
            let back = turn.inverse();
            // How far from the bridge skin presses, and touches, each string.
            let (mut press, mut touch) = ([Guitar::SCALE; 6], [Guitar::SCALE; 6]);
            points(&|p| back * (p - at), &|p| p.x > 0.24 && p.x < Guitar::SCALE && p.y.abs() < 0.05 && p.z.abs() < 0.03, &mut |p| {
                // What is below the board is the thumb behind the neck.
                for s in (0..6).filter(|_| p.z > Guitar::BOARD - 0.002) {
                    if (p.y - Guitar::string(s, p.x)).abs() < 0.0012 {
                        if p.z < 0.5 * Guitar::BOARD {
                            press[s] = press[s].min(p.x);
                        }
                        if p.z < -0.0003 {
                            touch[s] = touch[s].min(p.x);
                        }
                    }
                }
            });
            // It sounds from the first wire on the bridge's side of the finger.
            held.frets = press.map(|x| (1..=Guitar::FRETS).rev().find(|f| Guitar::fret(*f) < x && x < Guitar::SCALE - 1e-4 && Guitar::fret(f - 1) >= x).unwrap_or(0));
            held.damped = std::array::from_fn(|s| touch[s] < press[s] - 0.012);
        }
        held
    }

    /// The face that goes with the music: calm and closed in when it is soft,
    /// brows and mouth at work when it is loud, and a blink now and then.
    #[must_use]
    pub fn face(&self) -> FaceMuscles {
        let (t, loud) = (self.at, self.now.loud);
        let strong = ease((loud - 0.45) / 0.35);
        let wave = 0.5 + 0.5 * (t * 0.9).sin();
        // Every four seconds or so, never on a clock.
        let k = (t / 3.7).floor();
        let since = t - 3.7 * k - 1.3 - 1.1 * (k * 2.4).sin();
        let blink = ease((since + 0.09) / 0.08) * (1.0 - ease((since - 0.03) / 0.16));
        let drums = self.playing.skill() == Skill::Drums;
        let smile = if drums { 0.16 + 0.22 * strong } else { 0.10 + 0.08 * wave };
        FaceMuscles {
            frontalis_inner: [(0.10 + 0.16 * wave) * (1.0 - strong); 2],
            corrugator: [0.05 + 0.20 * strong; 2],
            blink: [(blink + 0.12 * (1.0 - strong) * wave).min(1.0); 2],
            zygomaticus_major: [smile, smile * 0.86],
            cheek_raiser: [0.5 * smile; 2],
            lip_press: [if drums { 0.0 } else { 0.12 + 0.12 * strong }; 2],
            jaw_open: if drums { 0.05 + 0.05 * strong } else { 0.0 },
            ..FaceMuscles::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::music::Guitar;
    use foreplay_motion::music::keys::Piano;
    use foreplay_motion::music::tunes;

    /// On real skin: something of the right hand is on every key that sounds,
    /// nothing is far below the keys, and the sticks are in the fists.
    #[test]
    fn real_people_play() {
        for n in [1, 2, 5] {
            let n = std::env::var("WHO").ok().and_then(|v| v.parse().ok()).unwrap_or(n);
            let person = Person::random(n).unwrap();
            let tune = tunes::fur_elise().later(1.0);
            let mut p = Musician::new(&person, Skill::Piano, &tune).unwrap();
            let piano = p.playing.piano().unwrap();
            let (mut off, mut deep) = (0.0f32, 0.0f32);
            for note in tune.notes.iter().step_by(3) {
                p.play(note.at);
                let skin = person.pose(&p.pose()).unwrap();
                let up = if Piano::is_black(note.key) { Piano::RAISED } else { 0.0 };
                let (x, y) = (Piano::across(note.key), piano.top + up - Piano::DIP);
                let (from, half) = if Piano::is_black(note.key) { (piano.front + Piano::BLACK, 0.006) } else { (piano.front, 0.009) };
                let near = |q: &&[f32; 3]| (q[0] - x).abs() < half && q[2] > from && q[1] > piano.top - 0.06;
                let low = skin.iter().filter(near).map(|q| q[1]).fold(f32::MAX, f32::min);
                off = off.max((low - y).abs());
                let hands = skin.iter().filter(|q| q[2] > piano.front + 0.01 && q[1] > piano.top - 0.06 && q[1] < piano.top + 0.2);
                deep = deep.max(hands.map(|q| piano.top - Piano::DIP - q[1]).fold(0.0, f32::max));
            }
            println!("{n}: piano {off:.4} off, {deep:.4} deep");
            assert!(off < 0.010 && deep < 0.010, "{n}: {off} {deep}");
            let tune = tunes::groove(4);
            let mut p = Musician::new(&person, Skill::Drums, &tune).unwrap();
            let mut gap = 0.0f32;
            for i in 0..40 {
                p.play(0.21 * i as f32);
                let skin = person.pose(&p.pose()).unwrap();
                for s in p.now().sticks.iter().flatten() {
                    let way = (s.tip - s.grip).normalize();
                    let near = |q: &[f32; 3]| {
                        let v = Vec3::from(*q) - s.grip;
                        if v.dot(way).abs() < 0.02 { (v.reject_from_normalized(way).length() - music::kit::Stick::RADIUS).abs() } else { f32::MAX }
                    };
                    gap = gap.max(skin.iter().map(near).fold(f32::MAX, f32::min));
                }
            }
            println!("{n}: stick {gap:.4} from the skin");
            assert!(gap < 0.008, "{n}: {gap}");
            let tune = tunes::romance();
            let mut p = Musician::new(&person, Skill::Guitar, &tune).unwrap();
            let rest = person.pose(&PoseSpec::rest()).unwrap();
            let tall = rest.iter().map(|q| q[1]).fold(0.0, f32::max);
            let part = |q: &[f32; 3]| {
                let (x, y) = (q[0].abs() / tall, q[1] / tall);
                match () {
                    () if y > 0.56 && y < 0.80 && x < 0.085 => Some(0),
                    () if y > 0.30 && y < 0.44 && x < 0.10 => Some(1),
                    () => None,
                }
            };
            let mut worst = [(-1.0f32, 0.0f32, Vec3::ZERO, [0.0; 3]); 2];
            for i in 0..12 {
                p.play(1.7 * i as f32);
                let skin = person.pose(&p.pose()).unwrap();
                let (at, turn) = p.now().guitar.unwrap();
                for (r, w) in rest.iter().zip(&skin) {
                    let Some(part) = part(r) else { continue };
                    let q = turn.inverse() * (Vec3::from(*w) - at);
                    let side = Guitar::body(q.x) - q.y.abs();
                    let back = q.z - Guitar::BACK;
                    let deep = if part == 0 { if side > 0.0 { back } else { -1.0 } } else { side.min(back).min(Guitar::FRONT - q.z) };
                    if deep > worst[part].0 {
                        worst[part] = (deep, 1.7 * i as f32, q, *w);
                    }
                }
            }
            println!("{n}: into the guitar: chest {:?}, thighs {:?}", worst[0], worst[1]);
            assert!(worst[0].0 < 0.008 && worst[1].0 < 0.012, "{n}: {worst:?}");
        }
    }

    /// Only from the skin on strings and keys: which notes would sound? The
    /// very ones that the score has.
    #[test]
    fn the_hands_would_sound_the_notes() {
        let waltz = tunes::plaza_waltz();
        // How many places may be off: at the widest stretch of the Romance,
        // over five frets, small hands don't quite make a note or two, and
        // broad fingers touch the edge of a black key in a chord or two.
        let cases = [
            (1, Skill::Guitar, tunes::romance(), 3),
            (3, Skill::Guitar, tunes::romance(), 3),
            (5, Skill::Guitar, waltz.guitar.clone(), 0),
            (6, Skill::Guitar, waltz.guitar, 0),
            (1, Skill::Piano, tunes::fur_elise(), 2),
            (2, Skill::Piano, tunes::fur_elise(), 2),
            (5, Skill::Piano, waltz.piano, 7),
        ];
        // Only these people, all pieces: `WHO=4 cargo test ... --nocapture`.
        let who = std::env::var("WHO").ok().and_then(|v| v.parse().ok());
        let check = |n: u64, skill: Skill, tune: &Score, off: usize| {
            let person = Person::random(who.unwrap_or(n)).unwrap();
            let tune = tune.clone().later(1.0);
            let mut p = Musician::new(&person, skill, &tune).unwrap();
            let (mut wrong, mut dull, mut extra) = (0, 0, 0);
            let mut far = 0.0f32;
            for note in &tune.notes {
                p.play(note.at);
                let string = p.now().strings.iter().zip(Guitar::OPEN).position(|(s, open)| s.is_some_and(|s| s.0 < 0.002 && open + s.2 == note.key));
                if let (Some(s), Some((at, turn))) = (string, p.now().guitar) {
                    // The plucking finger is on its string when it lets go.
                    let skin = person.pose(&p.pose()).unwrap();
                    let off = |q: &[f32; 3]| {
                        let q = turn.inverse() * (Vec3::from(*q) - at);
                        if (0.05..0.22).contains(&q.x) { (q.y - Guitar::string(s, q.x)).hypot(q.z) } else { f32::MAX }
                    };
                    far = far.max(skin.iter().map(off).fold(f32::MAX, f32::min));
                }
                let t = note.at + (0.4 * note.long).min(0.06);
                p.play(t);
                let skin = person.pose(&p.pose()).unwrap();
                let held = p.hears(&person, &skin);
                if let Some(s) = string {
                    wrong += usize::from(Guitar::OPEN[s] + held.frets[s] != note.key);
                    dull += usize::from(held.damped[s]);
                } else {
                    wrong += usize::from(!held.keys.contains(&note.key));
                    extra += held.keys.iter().filter(|k| !tune.notes.iter().any(|m| m.key == **k && m.at < t + 0.08 && m.end() > t - 0.12)).count();
                }
            }
            println!("{n} {skill:?}: of {} notes {wrong} wrong, {dull} dull, {extra} too many, plucked from {:.1} mm", tune.notes.len(), 1000.0 * far);
            wrong + dull + extra <= off && far < 0.006
        };
        let well: Vec<bool> = std::thread::scope(|s| {
            let all: Vec<_> = cases.iter().map(|(n, skill, tune, off)| s.spawn(|| check(*n, *skill, tune, *off))).collect();
            all.into_iter().map(|a| a.join().unwrap()).collect()
        });
        assert!(who.is_some() || well.iter().all(|w| *w), "{well:?}");
    }
}
