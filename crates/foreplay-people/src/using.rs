// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real people using things ([`foreplay_motion::using`]): their lips, palms
//! and fingers are measured from their own skin, and the fingers close on
//! what they hold.
//!
//! ```no_run
//! use foreplay_motion::{knacks, using::{Now, Using}};
//! use foreplay_people::{Person, using::User};
//! let person = Person::random(1).unwrap();
//! let mut user = User::new(&person).unwrap();
//! let drink = Using::new(&knacks::drinking_fountain(0.97), user.able.clone(), 1);
//! let mut now = Now::default();
//! drink.at(2.5, &mut now);
//! let skin = person.pose(&user.pose(&now)); // seen from where they stand
//! let face = user.face(&now);               // lips, jaw and cheeks that go with it
//! ```

use crate::face::FaceMuscles;
use crate::grip::{Handle, Hands, Place};
use crate::motion::bend_fingers;
use crate::together::Partner;
use crate::{Person, PoseSpec, Side};
use bevy_math::{Quat, Vec3};
use foreplay_motion::using::{Able, Cue, Lies, Now, UseMood};

/// How index and middle finger, thumb and the others bend round a cigarette.
const PINCH: [f32; 5] = [0.35, 0.16, 0.20, 0.42, 0.50];

/// Somebody who can use things.
pub struct User {
    /// For [`foreplay_motion::using::Using::new`].
    pub able: Able,
    body: Partner,
    hands: Hands,
    /// Between the lips, from the skull's joint at rest.
    lips: Vec3,
}

impl User {
    /// Measures `person`. `None` without leg or finger joints.
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        let mut body = Partner::new(person)?;
        let hands = Hands::new(person)?;
        let mut able = Able::plain(person.height_m);
        able.build = body.build.clone();
        let mouth = lips(person)?;
        let (driver, _) = body.parts();
        let bone = |n: &str| driver.bones.iter().position(|b| b.name == n);
        let (skull, wrists) = (bone("skull")?, [driver.hand(0), driver.hand(1)]);
        let lips = mouth - driver.bones[skull].head;
        // Between the two fingers, where they are when they hold something
        // thin.
        let mut spec = PoseSpec::default();
        for side in [Side::Left, Side::Right] {
            bend_fingers(&mut spec, side, PINCH);
        }
        let skin = person.pose(&spec).ok()?;
        let mut between = [Vec3::ZERO; 2];
        for (side, letter) in ["L", "R"].into_iter().enumerate() {
            for finger in ["2", "3"] {
                let b = bone(&format!("finger_middle_{finger}.{letter}"))? as u32;
                let mine = skin
                    .iter()
                    .zip(&person.body.bones)
                    .filter(|(_, o)| o[0] == b);
                let (sum, n) = mine.fold((Vec3::ZERO, 0.0), |(s, n), (p, _)| {
                    (s + Vec3::from(*p), n + 1.0f32)
                });
                between[side] += 0.5 * sum / n.max(1.0);
            }
        }
        able.lips = body.of_joint(skull, "Head", mouth)?;
        for (side, joint) in ["LeftHand", "RightHand"].into_iter().enumerate() {
            able.pinch[side] = body.of_joint(wrists[side], joint, between[side])?;
        }
        Some(Self {
            able,
            body,
            hands,
            lips,
        })
    }

    /// The pose for [`Person::pose`], seen from the user's spot, with the
    /// hands closed on what they hold.
    pub fn pose(&mut self, now: &Now) -> PoseSpec {
        self.body.follow(&now.body);
        if now.meets > 0.0 {
            // Their own neck is not quite the one that was reckoned with:
            // the trunk makes up for it, hands and feet stay.
            let limbs = ["Hand", "Foot", "Toe"];
            let mut body = now.body.clone();
            for _ in 0..2 {
                let off = ((now.lips - self.lips()) * now.meets).clamp_length_max(0.08);
                for (p, name) in body.pos.iter_mut().zip(&self.able.build.sk.names) {
                    if !limbs.iter().any(|l| name.contains(l)) {
                        *p += off;
                    }
                }
                self.body.follow(&body);
            }
        }
        let mut holds = vec![];
        for (side, held) in now.held.iter().enumerate() {
            let Some(h) = held.filter(|h| h.share > 0.0) else {
                continue;
            };
            let shift = (self.lips() - now.lips) * h.lips;
            if h.pinch {
                let (driver, pose) = self.body.parts();
                let hand = driver.hand(side);
                driver.reach(side, pose.pos[hand] + shift, pose.world[hand], pose);
                continue;
            }
            let mut handles = [None; 2];
            handles[side] = Some(Handle::stick(Vec3::ZERO, h.along, h.radius));
            let (driver, pose) = self.body.parts();
            let mut there = pose.clone();
            let grasp = self.hands.take(
                driver,
                &mut there,
                &handles,
                Place::At(h.at + shift, Quat::IDENTITY),
            );
            driver.mix(&there, h.share, pose);
            holds.push((grasp, h.share));
        }
        let mut spec = self.body.spec();
        for (side, which) in [Side::Left, Side::Right].into_iter().enumerate() {
            let f = now.fingers[side];
            let bends = match now.held[side] {
                Some(h) if h.pinch => PINCH.map(|p| f.curl + (p - f.curl) * h.share),
                Some(h) => [f.curl * (1.0 - h.share); 5],
                None => [f.curl, f.curl * (1.0 - f.point), f.curl, f.curl, f.curl],
            };
            bend_fingers(&mut spec, which, bends);
        }
        for (grasp, share) in &holds {
            for hold in grasp.holds.iter().flatten() {
                hold.close(&mut spec, *share);
            }
        }
        spec
    }

    /// Where the items are after [`Self::pose`]: what is at the lips is at
    /// their own.
    #[must_use]
    pub fn items(&self, now: &Now) -> Vec<Lies> {
        let mut out = now.items.clone();
        for h in now.held.iter().flatten() {
            out[h.item].at += (self.lips() - now.lips) * h.lips;
        }
        out
    }

    /// Where the skull's joint is after [`Self::pose`], and its turn: for
    /// eyes, hair and hats.
    #[must_use]
    pub fn skull(&self) -> (Vec3, Quat) {
        self.body.skull()
    }

    /// Where their own lips are after [`Self::pose`].
    #[must_use]
    pub fn lips(&self) -> Vec3 {
        let (at, turn) = self.skull();
        at + turn * self.lips
    }

    /// What the face does with it. Feelings go on top.
    #[must_use]
    pub fn face(&self, now: &Now) -> FaceMuscles {
        let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let add_pair = |dst: &mut [f32; 2], by: [f32; 2]| {
            dst[0] = clamp01(dst[0] + by[0]);
            dst[1] = clamp01(dst[1] + by[1]);
        };
        let mut m = FaceMuscles {
            jaw_open: clamp01(now.jaw),
            ..FaceMuscles::default()
        };
        let purse = clamp01(now.purse);
        m.orbicularis_oris = [clamp01(0.8 * purse); 2];
        m.funnel = [clamp01(0.35 * purse); 2];
        match now.cue {
            Cue::Draw | Cue::Light => m.cheek_suck = [0.55; 2],
            Cue::BreatheOut => m.cheek_puff = [clamp01(0.15 * (1.0 - now.into)); 2],
            Cue::Swallow => m.blink = [0.35; 2],
            _ => {}
        }

        // Layer subtle beat-mood FACS expressions without breaking sip/swallow jaw/lip contact.
        let free_lips = (1.0 - purse).clamp(0.0, 1.0);
        match now.mood {
            UseMood::Neutral => {}
            UseMood::Savor => {
                add_pair(&mut m.blink, [0.22; 2]);
                add_pair(&mut m.zygomaticus_major, [0.18; 2]);
                add_pair(&mut m.cheek_raiser, [0.16; 2]);
                add_pair(&mut m.orbicularis_oculi, [0.10; 2]);
            }
            UseMood::Relief => {
                add_pair(&mut m.frontalis_inner, [0.18; 2]);
                add_pair(&mut m.zygomaticus_major, [0.20; 2]);
                add_pair(&mut m.blink, [0.08; 2]);
                add_pair(&mut m.cheek_puff, [0.08 * (1.0 - 0.5 * clamp01(now.into)); 2]);
            }
            UseMood::Focus => {
                add_pair(&mut m.corrugator, [0.24; 2]);
                add_pair(&mut m.orbicularis_oculi, [0.18; 2]);
                add_pair(&mut m.lip_press, [0.16 * free_lips; 2]);
            }
            UseMood::Relaxed => {
                add_pair(&mut m.zygomaticus_major, [0.12; 2]);
                add_pair(&mut m.cheek_raiser, [0.08; 2]);
                add_pair(&mut m.frontalis_outer, [0.05; 2]);
            }
            UseMood::Pleased => {
                add_pair(&mut m.zygomaticus_major, [0.30; 2]);
                add_pair(&mut m.cheek_raiser, [0.20; 2]);
                add_pair(&mut m.orbicularis_oculi, [0.14; 2]);
            }
            UseMood::Chat => {
                add_pair(&mut m.frontalis_inner, [0.10; 2]);
                add_pair(&mut m.frontalis_outer, [0.14; 2]);
                add_pair(&mut m.zygomaticus_major, [0.22; 2]);
                add_pair(&mut m.cheek_raiser, [0.12; 2]);
            }
            UseMood::Wry => {
                add_pair(&mut m.zygomaticus_major, [0.28, 0.08]);
                add_pair(&mut m.buccinator, [0.12, 0.05]);
                add_pair(&mut m.orbicularis_oculi, [0.14, 0.06]);
                add_pair(&mut m.frontalis_outer, [0.12, 0.0]);
            }
        }

        // Smooth continuous affect modulation across beat transitions.
        let happy = clamp01(now.affect[0]);
        let sad = clamp01(now.affect[1]);
        let angry = clamp01(now.affect[2]);
        let surprised = clamp01(now.affect[5]);
        if happy > 0.0 {
            add_pair(&mut m.zygomaticus_major, [0.14 * happy; 2]);
            add_pair(&mut m.cheek_raiser, [0.10 * happy; 2]);
        }
        if sad > 0.0 {
            add_pair(&mut m.frontalis_inner, [0.12 * sad; 2]);
        }
        if angry > 0.0 {
            add_pair(&mut m.corrugator, [0.18 * angry; 2]);
        }
        if surprised > 0.0 {
            add_pair(&mut m.frontalis_outer, [0.10 * surprised; 2]);
        }
        m
    }
}

/// Between the lips, in the T-pose.
fn lips(person: &Person) -> Option<Vec3> {
    // Where the jaw opens the skin: the line between what goes down and what
    // stays, in the middle of the face.
    let rest = &person.body.rest_positions;
    let mut open = person.clone();
    open.set_face(&FaceMuscles {
        jaw_open: 0.6,
        ..FaceMuscles::default()
    });
    let spec = PoseSpec::default();
    let (shut, wide) = (person.pose(&spec).ok()?, open.pose(&spec).ok()?);
    let front = |down: bool| {
        let mut best: Option<Vec3> = None;
        for (i, (a, b)) in shut.iter().zip(&wide).enumerate() {
            let p = Vec3::from(rest[i]);
            let fell = a[1] - b[1];
            if p.x.abs() > 0.006 || (fell > 0.008) != down || fell < -0.004 {
                continue;
            }
            // Only the face: in front, below the nose.
            let edge = Vec3::from(*a);
            let better = best.is_none_or(|q| if down { edge.y > q.y } else { edge.y < q.y });
            if better && edge.z > 0.0 && edge.y > 0.85 * person.height_m {
                best = Some(edge);
            }
        }
        best
    };
    front(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::knacks;
    use foreplay_motion::using::Using;

    #[test]
    fn real_lips_and_palms_get_there() {
        for n in [1, 2, 5, 6] {
            let person = Person::random(n).unwrap();
            let mut user = User::new(&person).unwrap();
            for knack in [
                knacks::drinking_fountain(0.97),
                knacks::bar(1.07, 1),
                knacks::smoke_break(0.75),
            ] {
                let u = Using::new(&knack, user.able.clone(), n as u32);
                let mut now = Now::default();
                for i in 0..(u.seconds() * 2.0) as usize {
                    u.at(i as f32 * 0.5, &mut now);
                    let skin = person.pose(&user.pose(&now)).unwrap();
                    let near = |p: Vec3| {
                        skin.iter()
                            .map(|q| Vec3::from(*q).distance(p))
                            .fold(f32::MAX, f32::min)
                    };
                    assert!(near(user.lips()) < 0.004, "{n}: lips are not on the face");
                    let items = user.items(&now);
                    if now.cue == Cue::Swallow && now.held == [None; 2] {
                        let off = user.lips().distance(now.lips);
                        assert!(
                            off < 0.015,
                            "{n} {}: lips {off:.3} m from the water",
                            knack.id
                        );
                    }
                    for h in now.held.iter().flatten().filter(|h| h.lips >= 1.0) {
                        let l = &items[h.item];
                        let off = user
                            .lips()
                            .distance(l.at + l.turn * knack.items[h.item].lips);
                        assert!(
                            off < 0.012,
                            "{n} {}: item {} is {off:.3} m off the lips",
                            knack.id,
                            h.item
                        );
                    }
                    for h in now.held.iter().flatten().filter(|h| h.share >= 1.0) {
                        let l = &items[h.item];
                        let gap = near(l.at + l.turn * knack.items[h.item].grip) - h.radius;
                        assert!(
                            gap.abs() < 0.012,
                            "{n} {}: item {} is {gap:.3} m off the hand",
                            knack.id,
                            h.item
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn use_mood_layers_distinct_finite_facs_expressions() {
        let person = Person::random(1).unwrap();
        let user = User::new(&person).unwrap();
        let make = |mood: UseMood| {
            let now = Now {
                mood,
                affect: mood.feels(),
                ..Now::default()
            };
            user.face(&now)
        };
        let neutral = make(UseMood::Neutral);
        let savor = make(UseMood::Savor);
        let relief = make(UseMood::Relief);
        let focus = make(UseMood::Focus);
        let relaxed = make(UseMood::Relaxed);
        let pleased = make(UseMood::Pleased);
        let chat = make(UseMood::Chat);
        let wry = make(UseMood::Wry);

        assert_eq!(neutral, FaceMuscles::default());

        let moods = [
            ("Savor", savor),
            ("Relief", relief),
            ("Focus", focus),
            ("Relaxed", relaxed),
            ("Pleased", pleased),
            ("Chat", chat),
            ("Wry", wry),
        ];
        for (name, f) in &moods {
            assert_ne!(*f, neutral, "{name} should differ from Neutral");
            for v in [
                f.frontalis_inner[0],
                f.frontalis_inner[1],
                f.frontalis_outer[0],
                f.frontalis_outer[1],
                f.corrugator[0],
                f.corrugator[1],
                f.orbicularis_oculi[0],
                f.orbicularis_oculi[1],
                f.blink[0],
                f.blink[1],
                f.zygomaticus_major[0],
                f.zygomaticus_major[1],
                f.buccinator[0],
                f.buccinator[1],
                f.cheek_raiser[0],
                f.cheek_raiser[1],
                f.cheek_puff[0],
                f.cheek_puff[1],
                f.lip_press[0],
                f.lip_press[1],
                f.jaw_open,
            ] {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{name}: {v}");
            }
        }

        // Key mood signatures are distinct from one another.
        assert_ne!(savor, relief);
        assert_ne!(savor, focus);
        assert_ne!(savor, relaxed);
        assert_ne!(relief, focus);
        assert_ne!(relief, relaxed);
        assert_ne!(focus, relaxed);
        assert!(savor.blink[0] > 0.0 && savor.zygomaticus_major[0] > 0.0 && savor.cheek_raiser[0] > 0.0);
        assert!(relief.frontalis_inner[0] > 0.0 && relief.zygomaticus_major[0] > 0.0 && relief.cheek_puff[0] > 0.0);
        assert!(focus.corrugator[0] > 0.0 && focus.orbicularis_oculi[0] > 0.0 && focus.lip_press[0] > 0.0);
        assert!(wry.zygomaticus_major[0] > wry.zygomaticus_major[1]);

        // Drinking sip/swallow lip and jaw muscles are preserved when Savor layers on top.
        let sipping = user.face(&Now {
            cue: Cue::Swallow,
            jaw: 0.16,
            purse: 0.45,
            mood: UseMood::Savor,
            affect: UseMood::Savor.feels(),
            ..Now::default()
        });
        assert!((sipping.jaw_open - 0.16).abs() < 1e-6);
        assert!((sipping.orbicularis_oris[0] - 0.8 * 0.45).abs() < 1e-6);
        assert!((sipping.funnel[0] - 0.35 * 0.45).abs() < 1e-6);
        assert!(sipping.blink[0] > 0.35);
    }
}
