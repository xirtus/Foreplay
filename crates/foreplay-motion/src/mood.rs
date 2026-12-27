// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How feelings show in the way somebody carries themselves: the arms swing
//! less and the head comes forward when they are sad, and the other way round
//! when they are happy.
//!
//! Sad and happy are measured: Michalak et al. 2009, *Embodiment of Sadness
//! and Depression*, Psychosomatic Medicine 71:580. For sad, their depressed
//! patients against people who never were; for happy, half of the difference
//! between the same people in a happy and in a sad mood. Anger and fear have
//! measured directions only (Roether et al. 2009: elbows bent in both, bigger
//! movements in anger and smaller ones in fear); their sizes are guesses.
//!
//! The legs are left alone, so feet stay where they stand.

use crate::feeling::Feels;
use crate::skeleton::{Globals, Skeleton, yaw_of, yaw_quat};
use bevy_math::{Quat, Vec3};

/// What a feeling does to somebody's bearing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bearing {
    /// Their own walking speed, times this.
    pub pace: f32,
    /// Arm swing, times this.
    pub swing: f32,
    /// Neck and head forward (`rad`).
    pub slump: f32,
    /// Elbows bent more (`rad`).
    pub elbow: f32,
}

impl Bearing {
    pub const CALM: Self = Self { pace: 1.0, swing: 1.0, slump: 0.0, elbow: 0.0 };
    /// 1.07 against 1.30 m/s, 274 against 371 mm, 2.0 against -3.2 degrees.
    const SAD: Self = Self { pace: 0.823, swing: 0.740, slump: 0.0897, elbow: 0.0 };
    /// Half way from sad to happy: 0.84 to 1.06 m/s, 219 to 353 mm, -3.3 to
    /// -5.9 degrees.
    const HAPPY: Self = Self { pace: 1.123, swing: 1.270, slump: -0.0230, elbow: 0.0 };
    /// GUESS: the sizes.
    const ANGRY: Self = Self { pace: 1.15, swing: 1.20, slump: 0.03, elbow: 0.26 };
    /// GUESS: the sizes.
    const AFRAID: Self = Self { pace: 1.0, swing: 0.70, slump: 0.05, elbow: 0.35 };

    /// The bearing of somebody who feels `feels`. Several feelings add up, and
    /// together count no more than one at its strongest.
    #[must_use]
    pub fn of(feels: &Feels) -> Self {
        let parts = [(feels[0], Self::HAPPY), (feels[1], Self::SAD), (feels[2], Self::ANGRY), (feels[3], Self::AFRAID)];
        let all: f32 = parts.iter().map(|(s, _)| s.clamp(0.0, 1.0)).sum();
        let share = 1.0 / all.max(1.0);
        let mut b = Self::CALM;
        for (s, m) in parts {
            let s = s.clamp(0.0, 1.0) * share;
            b.pace += s * (m.pace - 1.0);
            b.swing += s * (m.swing - 1.0);
            b.slump += s * m.slump;
            b.elbow += s * m.elbow;
        }
        b
    }

    fn towards(self, to: Self, share: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * share;
        Self { pace: mix(self.pace, to.pace), swing: mix(self.swing, to.swing), slump: mix(self.slump, to.slump), elbow: mix(self.elbow, to.elbow) }
    }
}

/// Part of a wrist's travel comes from the shoulders turning; the arm makes up
/// for it, so that the wrists travel as measured.
const ALONE: f32 = 1.35;
/// Seconds in which a bearing follows a feeling. GUESS.
const SETTLES: f32 = 1.2;

/// Puts a feeling on a walking or standing body, frame by frame.
#[derive(Clone, Debug)]
pub struct Carriage {
    now: Bearing,
    /// Where each upper arm hangs on average (`rad`, forward).
    hangs: [Option<f32>; 2],
}

impl Default for Carriage {
    fn default() -> Self {
        Self { now: Bearing::CALM, hangs: [None; 2] }
    }
}

impl Carriage {
    #[must_use]
    pub fn now(&self) -> Bearing {
        self.now
    }

    /// `dt` seconds later. A calm body stays exactly as it is.
    pub fn wear(&mut self, sk: &Skeleton, feels: &Feels, dt: f32, g: &mut Globals) {
        let want = Bearing::of(feels);
        self.now = self.now.towards(want, 1.0 - (-dt / SETTLES).exp());
        if want == Bearing::CALM && (self.now.swing - 1.0).abs() + self.now.slump.abs() + self.now.elbow.abs() < 1e-3 {
            self.now = Bearing::CALM;
        }
        let facing = yaw_quat(yaw_of(g.rot[0]));
        let (ahead, side) = (facing * Vec3::Z, facing * Vec3::X);
        for (k, name) in ["Left", "Right"].into_iter().enumerate() {
            let [arm, fore] = ["Arm", "ForeArm"].map(|j| sk.find(&[&format!("{name}{j}")]));
            let (Some(arm), Some(fore)) = (arm, fore) else { continue };
            let d = g.pos[fore] - g.pos[arm];
            let at = d.dot(ahead).atan2(-d.y);
            let hang = self.hangs[k].get_or_insert(at);
            // Slower than a stride, so that the swing itself is left.
            *hang += (at - *hang) * (1.0 - (-dt / 1.5).exp());
            if self.now == Bearing::CALM {
                continue;
            }
            // An arm that is raised is doing something.
            let free = (1.0 - (at.abs() - 0.9) / 0.4).clamp(0.0, 1.0);
            // Forward is a turn from down to ahead: about minus the side.
            let turn = |angle: f32| Quat::from_axis_angle(side, -angle);
            swing(sk, g, arm, turn(free * ALONE * (self.now.swing - 1.0) * (at - *hang)));
            swing(sk, g, fore, turn(free * self.now.elbow));
        }
        if self.now == Bearing::CALM {
            return;
        }
        for (joint, share) in [("Chest", 0.4), ("Neck1", 0.6)] {
            if let Some(j) = sk.find(&[joint]) {
                swing(sk, g, j, Quat::from_axis_angle(side, share * self.now.slump));
            }
        }
    }
}

/// Turns joint `j` and all that hangs on it.
pub(crate) fn swing(sk: &Skeleton, g: &mut Globals, j: usize, by: Quat) {
    let pivot = g.pos[j];
    let mut on = vec![false; sk.len()];
    on[j] = true;
    for i in j..sk.len() {
        on[i] |= sk.parents[i].is_some_and(|p| on[p]);
        if on[i] {
            g.rot[i] = (by * g.rot[i]).normalize();
            g.pos[i] = pivot + by * (g.pos[i] - pivot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own::{self, Style};
    use crate::runtime::{Matcher, Output};
    use std::sync::Arc;

    const SAD: Feels = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const HAPPY: Feels = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const ANGRY: Feels = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];

    struct Seen {
        /// Wrist forward and back against the body (`m`).
        swing: f32,
        /// Head over neck, forward (`rad`).
        head: f32,
        elbow: f32,
        fastest: f32,
        legs: f32,
    }

    fn walk(feels: &Feels) -> Seen {
        let db = Arc::new(own::database(&Style::default()));
        let sk = &db.skeleton;
        let j = |n: &str| sk.find(&[n]).unwrap();
        let (hand, fore, arm, neck, head) = (j("LeftHand"), j("LeftForeArm"), j("LeftArm"), j("Neck1"), j("Head"));
        let legs = [j("LeftFoot"), j("RightFoot"), j("LeftShin"), j("RightShin")];
        let mut m = Matcher::new(db.clone(), "walk", Vec3::ZERO, 0.0);
        let mut c = Carriage::default();
        let mut out = Output::default();
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        let (mut heads, mut elbows, mut n, mut fastest, mut moved) = (0.0, 0.0, 0.0, 0.0f32, 0.0f32);
        let mut last: Option<Vec<Quat>> = None;
        let dt = 1.0 / db.fps;
        for f in 0..(12.0 * db.fps) as usize {
            m.follow(Vec3::Z * 1.35 * f as f32 * dt, 0.0, Vec3::Z * 1.35, &mut out);
            let before = out.globals.clone();
            c.wear(sk, feels, dt, &mut out.globals);
            let g = &out.globals;
            moved = legs.iter().map(|l| g.pos[*l].distance(before.pos[*l])).fold(moved, f32::max);
            if let Some(l) = &last {
                fastest = l.iter().zip(&g.rot).map(|(a, b)| a.angle_between(*b)).fold(fastest, f32::max);
            }
            last = Some(g.rot.clone());
            if f as f32 * dt > 8.0 {
                let w = g.pos[hand].z - g.pos[0].z;
                (lo, hi) = (lo.min(w), hi.max(w));
                let up = g.pos[head] - g.pos[neck];
                heads += up.z.atan2(up.y);
                elbows += (g.pos[fore] - g.pos[arm]).angle_between(g.pos[hand] - g.pos[fore]);
                n += 1.0;
            }
        }
        Seen { swing: hi - lo, head: heads / n, elbow: elbows / n, fastest, legs: moved }
    }

    /// Side by side with the measurements.
    #[test]
    fn moods_walk_as_measured() {
        let (calm, sad, happy, angry) = (walk(&[0.0; 7]), walk(&SAD), walk(&HAPPY), walk(&ANGRY));
        for (n, s) in [("calm", &calm), ("sad", &sad), ("happy", &happy), ("angry", &angry)] {
            eprintln!("{n}: wrists {:.0} mm, head {:.1}°, elbow {:.0}°, fastest {:.2} rad, legs {:.4} m", s.swing * 1e3, s.head.to_degrees(), s.elbow.to_degrees(), s.fastest, s.legs);
            assert_eq!(s.legs, 0.0, "{n}: legs moved");
            assert!(s.fastest < calm.fastest * 1.4 + 0.02, "{n} jerks");
        }
        assert!((sad.swing / calm.swing - 0.74).abs() < 0.04, "sad arms {}", sad.swing / calm.swing);
        assert!((happy.swing / calm.swing - 1.27).abs() < 0.04, "happy arms {}", happy.swing / calm.swing);
        assert!(((sad.head - calm.head).to_degrees() - 5.1).abs() < 1.0);
        assert!(((happy.head - calm.head).to_degrees() + 1.3).abs() < 0.6);
        assert!((angry.elbow - calm.elbow).to_degrees() > 10.0);
    }

    #[test]
    fn calm_changes_nothing() {
        let db = Arc::new(own::database(&Style::default()));
        let mut m = Matcher::new(db.clone(), "walk", Vec3::ZERO, 0.0);
        let mut out = Output::default();
        m.follow(Vec3::ZERO, 0.0, Vec3::Z, &mut out);
        let before = out.globals.clone();
        Carriage::default().wear(&db.skeleton, &[0.0; 7], 0.03, &mut out.globals);
        assert!(before.rot == out.globals.rot && before.pos == out.globals.pos);
        assert_eq!(Bearing::of(&[0.0; 7]), Bearing::CALM);
    }
}
