//! What an animal feels, drawn on its own body: a [`Mien`] gives the numbers, and here they
//! move its ears, lids, brows, lips and jaw, on top of what it does anyway.
//!
//! What it does goes first: jaws that hold or tear something do not open for a feeling, and an
//! eye shut in a blink stays shut in a squint.
//!
//! How far an ear turns and a jaw drops at a number of 1 is by eye. No bones for them yet, so
//! nothing shows of them: the tongue, licking, panting and sniffing, whiskers and nostrils, and the
//! lips of all but the wolves.

use super::{Glance, Walker, hunt::WIDE};
use crate::mien::{self, Mien, Mood, Visage};
use crate::coat::smooth;
use crate::muzzle::Grin;
use crate::plan::Plan;
use bevy_math::Quat;

/// How far the jaw drops when it only hangs open, in radians.
const DROPS: f32 = 0.55;

/// The face of its kind.
fn visage(plan: &Plan) -> Option<&'static Visage> {
    Some(match plan.name {
        _ if plan.has_mask() => &mien::CAT,
        "grey wolf" | "male grey wolf" => &mien::WOLF,
        "dog" => &mien::DOG,
        "house cat" => &mien::CAT,
        "riding horse" | "zebra" => &mien::HORSE,
        _ => return None,
    })
}

/// A face with what it feels.
#[derive(Clone, Debug)]
pub(super) struct Face {
    mien: Mien,
    /// `None`: it lets go.
    mood: Option<Mood>,
    /// How much of the animal's face it has, 0 to 1.
    share: f32,
}

/// Seconds in which a face takes over from what the animal does by itself, or gives back.
const TAKES: f32 = 0.5;

impl Face {
    /// `false` once it has let go.
    pub(super) fn step(&mut self, dt: f32) -> bool {
        self.mien.step(dt, &self.mood.unwrap_or_default());
        let to = if self.mood.is_some() || self.mien.utters().is_some() { 1.0 } else { 0.0 };
        self.share += (to - self.share).clamp(-dt / TAKES, dt / TAKES);
        self.share > 0.0
    }

    fn part(&self) -> f32 {
        smooth(0.0, 1.0, self.share)
    }

    /// How far the jaw hangs open, in radians.
    pub(super) fn gape(&self) -> f32 {
        let far = |name| self.mien.get(name)[0];
        self.part() * (DROPS * far(mien::JAW) + (WIDE - DROPS) * far(mien::STRETCH))
    }

    /// Between how its lips are held otherwise and how it feels.
    pub(super) fn grin(&self, own: &Grin) -> Grin {
        let m = &self.mien;
        // Lips that only part show a little of the teeth.
        let part = m.get(mien::LIPS_PART)[0];
        let share = self.part();
        let two = |own: [f32; 2], f: &dyn Fn(usize) -> f32| [0, 1].map(|i| own[i] + (f(i) - own[i]) * share);
        Grin {
            snarl: two(own.snarl, &|i| m.get(mien::SNARL)[i].max(0.12 * part)),
            corner: two(own.corner, &|i| (m.get(mien::LIP_CORNER)[i] - m.get(mien::PUCKER)[i]).clamp(-1.0, 1.0)),
            lower: two(own.lower, &|i| m.get(mien::LOWER_LIP)[i].max(0.35 * part)),
        }
    }

    /// On top of how its eyes stand by themselves.
    pub(super) fn glance(&self, own: Glance) -> Glance {
        let m = &self.mien;
        let share = self.part();
        let shut = m.get(mien::EYE_SHUT).map(|s| s * share);
        let more = |name: &str| share * m.get(name).into_iter().fold(0.0, f32::max);
        Glance {
            shut: [own.shut[0].max(shut[0]), own.shut[1].max(shut[1])],
            brow: own.brow.max(more(mien::BROW)),
            wide: own.wide.max(more(mien::LID)).max(more(mien::EYE_WHITE)),
            ..own
        }
    }

    /// The turn of one ear, 0 the left and 1 the right, from that much of its own turns: aside,
    /// back and hanging.
    pub(super) fn ear(&self, i: usize, own: Quat, [aside, back, hangs]: [f32; 3]) -> Quat {
        let far = |name| self.mien.get(name)[i];
        let (flat, down) = (far(mien::EARS_FLAT), far(mien::EARS_DOWN));
        let (ahead, behind) = (far(mien::EARS_FORWARD) * (1.0 - flat), far(mien::EARS_BACK));
        // One that is held somewhere on purpose does not wander.
        let free = 1.0 - ahead.max(behind).max(flat);
        let side = if i == 0 { 1.0 } else { -1.0 };
        // The broad ears of a cat go down to the sides, others back along the neck.
        let (lies, falls, turns) = if self.mien.visage.name == mien::CAT.name { (0.45, 0.85, 0.6) } else { (1.05, 0.30, 0.95) };
        let feels = Quat::from_rotation_x(back.min(-lies * flat) + 0.10 * ahead)
            * Quat::from_rotation_y(aside * free + side * turns * (behind - 0.2 * ahead))
            * Quat::from_rotation_z(-side * (0.5 * hangs * (1.0 - ahead) + falls * flat + 0.55 * down - 0.16 * far(mien::EARS_IN)));
        own.slerp(feels, self.part())
    }
}

impl Walker {
    /// Shows this in its face from now on, or nothing but what it does with `None`. Its lids and
    /// lips move in one [with lids](crate::Plan::with_lids) and
    /// [with jaws](crate::Plan::with_jaws). `false` when its kind has no such face yet.
    ///
    /// ```
    /// use foreplay_fauna::mien::{Feeling, Mood};
    /// use foreplay_fauna::{Plan, Walker};
    /// let mut wolf = Walker::new(&Plan::wolf(1).with_jaws().with_lids(), Default::default(), 0.0);
    /// assert!(wolf.feels(Some(Mood::of(Feeling::Threat, 1.0))));
    /// ```
    pub fn feels(&mut self, mood: Option<Mood>) -> bool {
        let Some(visage) = visage(&self.plan) else { return false };
        match (mood, &mut self.face) {
            (Some(mood), Some(face)) => face.mood = Some(mood),
            (Some(mood), none) => *none = Some(Face { mien: Mien::new(visage, self.plan.seed), mood: Some(mood), share: 0.0 }),
            // Its face goes back to what it does by itself, and is its own again then.
            (None, Some(face)) => face.mood = None,
            (None, None) => {}
        }
        true
    }

    /// Shapes its mouth for a call such as [`mien::GROWL`] or for none, and opens it with how
    /// loud that is right now, 0 to 1. `false` when its kind does not call so.
    pub fn utters(&mut self, call: Option<&str>, loud: f32) -> bool {
        if call.is_some() && self.face.is_none() {
            // For as long as it calls.
            self.face = visage(&self.plan).map(|kind| Face { mien: Mien::new(kind, self.plan.seed), mood: None, share: 0.0 });
        }
        let Some(face) = &mut self.face else { return false };
        let can = face.mien.utter(call);
        face.mien.loud = loud;
        can
    }

    /// How its lips are drawn now.
    pub(super) fn lips(&self) -> Grin {
        self.face.as_ref().map_or(self.grin, |f| f.grin(&self.grin))
    }

    /// Its face, as long as it was told to [feel](Self::feels) something.
    pub fn mien(&self) -> Option<&Mien> {
        self.face.as_ref().map(|f| &f.mien)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mien::Feeling;
    use crate::plan::bone;
    use crate::Intent;
    use bevy_math::Vec3;

    const DT: f32 = 1.0 / 120.0;

    fn steps(w: &mut Walker, seconds: f32) {
        for _ in 0..(seconds / DT) as usize {
            w.step(DT, &Intent::STAND, |_| 0.0);
        }
    }

    fn wolf(seed: u64) -> Walker {
        let mut w = Walker::new(&Plan::wolf(seed).with_jaws().with_lids(), Vec3::ZERO, 0.0);
        steps(&mut w, 1.0);
        w
    }

    /// Threat bares the teeth, sleep shuts the eyes, play opens the jaws, fright lays the ears
    /// back, and all of it goes away again.
    #[test]
    fn a_wolf_shows_what_it_feels() {
        // How far each muscle is drawn at most over a while, for no two times are alike.
        let most = |feeling, name| {
            (1..5u64)
                .map(|seed| {
                    let mut w = wolf(seed);
                    assert!(w.feels(Some(Mood::of(feeling, 1.0))));
                    steps(&mut w, 6.0);
                    let far = w.mien().map_or(0.0, |m| m.get(name).into_iter().fold(0.0, f32::max));
                    w.feels(None);
                    steps(&mut w, 6.0);
                    assert!(w.mien().is_none(), "{feeling:?} does not go away");
                    // And its lips are where a scene holds them again.
                    let held = Grin { snarl: [0.7; 2], ..Grin::default() };
                    w.grins(held);
                    assert_eq!(w.lips(), held);
                    far
                })
                .fold(0.0, f32::max)
        };
        for (feeling, name) in [
            (Feeling::Threat, mien::SNARL),
            (Feeling::Sleepy, mien::EYE_SHUT),
            (Feeling::Play, mien::JAW),
            (Feeling::Fright, mien::EARS_FLAT),
        ] {
            let far = most(feeling, name);
            assert!(far > 0.5, "{feeling:?} draws {name} only {far}");
        }
    }

    /// Whatever it feels, and however suddenly that changes, no ear, lip or jaw jumps: nothing
    /// goes faster than a muscle can.
    #[test]
    fn no_face_jumps() {
        let mut w = wolf(2);
        w.feels(Some(Mood::default()));
        let mut last = w.pose();
        for i in 0..(24.0 / DT) as usize {
            if i % 240 == 0 {
                w.feels(Some(Mood::of(Feeling::ALL[i / 240 % Feeling::ALL.len()], 1.0)));
            }
            w.utters((i / 600 % 2 == 1).then_some(mien::GROWL), 0.5);
            w.step(DT, &Intent::STAND, |_| 0.0);
            let now = w.pose();
            for id in [bone::EAR_L, bone::EAR_R].into_iter().chain(w.plan.jaw()) {
                let head = |p: &crate::Pose| p.joints[bone::HEAD].0.inverse() * p.joints[id].0;
                let quick = head(&now).angle_between(head(&last)) / DT;
                assert!(quick < 14.0, "bone {id} turns {quick:.1} rad/s at {:.2} s", i as f32 * DT);
            }
            last = now;
        }
    }

    /// One that nobody told anything moves as it did before there were faces, and a kind without
    /// a face says so.
    #[test]
    fn a_face_is_only_for_those_that_have_one() {
        let mut cow = Walker::new(&Plan::cow(1), Vec3::ZERO, 0.0);
        assert!(!cow.feels(Some(Mood::of(Feeling::Threat, 1.0))) && cow.mien().is_none());
        assert!(!cow.utters(Some(mien::GROWL), 1.0));
        let mut w = wolf(1);
        assert!(w.mien().is_none() && w.utters(Some(mien::HOWL), 1.0) && !w.utters(Some(mien::MEOW), 1.0));
        steps(&mut w, 1.0);
        assert!(w.mien().is_none(), "a call that is over leaves its face");
    }
}
