// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How supple somebody is: the ends of their hips and knees.
//!
//! No two people go equally far. A thigh turns inwards by 38 degrees in the mean of men and by 52
//! in that of women, and one man in forty gets to 53
//! ([Svenningsen and others 1989](https://actaorthop.org/actao/article/view/22566); the paper gives
//! the span of two standard deviations). How far other movements of hip and knee spread is from men
//! of 30 to 40
//! ([Roaas and Andersson 1982](https://actaorthop.org/actao/article/view/28654)), and what sex and
//! years do to them from 674 people
//! ([Soucie and others 2011](https://doi.org/10.1111/j.1365-2516.2010.02399.x)). All are how far
//! somebody else can bring a joint that is let loose.
//!
//! A guess: that turning gets less with the years as folding does.
//!
//! ```
//! use foreplay_motion::supple::Supple;
//! let (man, woman) = (Supple { woman: 0.0, ..Supple::default() }, Supple { woman: 1.0, ..Supple::default() });
//! assert!(woman.hip_turns()[0] > man.hip_turns()[0]);
//! ```

use crate::comfort::{Body, Rule, human};
use crate::skeleton::Skeleton;

/// One person among others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Supple {
    /// 0 a man, 1 a woman.
    pub woman: f32,
    pub years: f32,
    /// Standard deviations from the mean of such people: 0 half of them are suppler, 1 one of six,
    /// 2 one of forty. Who kicks high or dances has trained for that.
    pub more: f32,
}

impl Default for Supple {
    fn default() -> Self {
        Self { woman: 0.5, years: 30.0, more: 0.0 }
    }
}

/// Mean of men and women of 20 to 44, what is left of each at 45 to 69, and the standard deviation
/// (degrees).
struct Known {
    mean: [f32; 2],
    left: [f32; 2],
    spread: [f32; 2],
}

const FOLDS: Known = Known { mean: [130.4, 133.8], left: [0.975, 0.978], spread: [8.3; 2] };
const TURNS_IN: Known = Known { mean: [38.0, 52.0], left: FOLDS.left, spread: [7.5, 9.25] };
const TURNS_OUT: Known = Known { mean: [43.0, 41.0], left: FOLDS.left, spread: [6.8, 7.75] };
const KNEE: Known = Known { mean: [137.7, 141.9], left: [0.965, 0.971], spread: [6.4; 2] };
/// The middles of the two groups of years.
const YEARS: [f32; 2] = [32.0, 57.0];

impl Supple {
    fn end(&self, k: &Known) -> f32 {
        let woman = self.woman.clamp(0.0, 1.0);
        let mix = |[a, b]: [f32; 2]| a + (b - a) * woman;
        let old = ((self.years - YEARS[0]) / (YEARS[1] - YEARS[0])).clamp(0.0, 1.5);
        (mix(k.mean) + self.more.clamp(-3.0, 3.0) * mix(k.spread)) * (1.0 + (mix(k.left) - 1.0) * old)
    }

    /// How far a thigh turns about itself, inwards and outwards (rad).
    #[must_use]
    pub fn hip_turns(&self) -> [f32; 2] {
        [&TURNS_IN, &TURNS_OUT].map(|k| self.end(k).to_radians())
    }

    /// Against the mean of all: how much further hip and knee fold.
    #[must_use]
    pub fn folds(&self) -> [f32; 2] {
        [&FOLDS, &KNEE].map(|k| self.end(k) / (0.5 * (k.mean[0] + k.mean[1])))
    }

    /// What a joint of that person does, by the names of [`human`].
    #[must_use]
    pub fn rule(&self, name: &str) -> Option<Rule> {
        let mut r = human(name)?;
        let left = name.starts_with("Left");
        let part = name.trim_start_matches("Left").trim_start_matches("Right");
        let [hip, knee] = self.folds();
        match part {
            "Leg" | "UpLeg" | "Thigh" => {
                let [inward, out] = self.hip_turns();
                // Turned about a bone that points down: inwards is the positive way on the left.
                r.most[2] = if left { [-out, inward] } else { [-inward, out] };
                r.comfort[2] = r.most[2].map(|v| v * 0.6);
                (r.most[0][1], r.comfort[0][1]) = (r.most[0][1] * hip, r.comfort[0][1] * hip);
            }
            "Shin" | "Knee" | "Calf" => (r.most[0][1], r.comfort[0][1]) = (r.most[0][1] * knee, r.comfort[0][1] * knee),
            _ => {}
        }
        Some(r)
    }

    /// The joints of that person.
    #[must_use]
    pub fn body(&self, sk: &Skeleton) -> Body {
        Body::new(sk, |_, n| self.rule(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own;
    use crate::skeleton::Globals;
    use bevy_math::{Quat, Vec3};

    #[test]
    fn people_differ_as_measured() {
        let man = Supple { woman: 0.0, ..Supple::default() };
        let woman = Supple { woman: 1.0, ..Supple::default() };
        let turn = |s: Supple| s.hip_turns()[0].to_degrees();
        assert!((turn(man) - 38.0).abs() < 0.1 && (turn(woman) - 52.0).abs() < 0.1);
        assert!((turn(Supple { more: 2.0, ..man }) - 53.0).abs() < 0.1);
        assert!(turn(Supple { years: 60.0, ..man }) < turn(man));
        assert!((Supple::default().folds()[0] - 1.0).abs() < 1e-4);
    }

    /// A thigh turned in by 47 degrees: within reach of a supple man, past that of another.
    #[test]
    fn what_is_past_the_end_of_one_is_not_past_that_of_another() {
        let sk = own::skeleton();
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let mut g = Globals::default();
        for (name, way) in [("LeftLeg", -1.0), ("RightLeg", 1.0)] {
            let j = sk.find(&[name]).unwrap();
            rot[j] = Quat::from_rotation_y(way * 47.0f32.to_radians());
            sk.fk(Vec3::Y, &rot, &mut g);
            let past = |more: f32| Supple { woman: 0.0, more, ..Supple::default() }.body(&sk).past(&g, j).to_degrees();
            assert!((past(0.0) - 9.0).abs() < 0.2, "{name} {}", past(0.0));
            assert_eq!(past(1.5), 0.0, "{name}");
            rot[j] = Quat::IDENTITY;
        }
    }

    /// What is shown stops where that person does, in the hip and in a knee that bends alone.
    #[test]
    fn a_leg_goes_as_far_as_its_person() {
        use crate::joints::{Joint, limit_of};
        let man = Supple { woman: 0.0, ..Supple::default() };
        let woman = Supple { woman: 1.0, more: 1.0, ..Supple::default() };
        for (left, way) in [(true, -1.0), (false, 1.0)] {
            let turned = |s: Supple| limit_of(Joint::Hip, left, Quat::from_rotation_y(way * 1.3), Some(&s)).to_axis_angle().1.to_degrees();
            assert!((34.0..38.1).contains(&turned(man)), "{}", turned(man));
            assert!((56.0..61.3).contains(&turned(woman)), "{}", turned(woman));
        }
        let bent = |s: Supple| limit_of(Joint::Knee, true, Quat::from_rotation_x(2.75), Some(&s)).to_axis_angle().1;
        assert!(bent(Supple { more: -2.0, ..man }) + 0.15 < bent(woman));
        // Within reach nothing is touched.
        let easy = Quat::from_rotation_y(-0.5);
        assert_eq!(limit_of(Joint::Hip, true, easy, Some(&man)), easy);
    }
}
