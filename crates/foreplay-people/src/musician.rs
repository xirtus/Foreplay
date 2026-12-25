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
use foreplay_motion::music::{self, Played, Score, Skill};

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
            let (wrist, _) = self.playing.wrist(h, &self.now);
            driver.reach(h, wrist, pose.world[bone], pose);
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
}
