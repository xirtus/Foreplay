//! What fowl do between walking and pecking: they scratch, crow, preen, sit
//! and sleep.
//!
//! A hen scratches in a fixed row of four strokes, one foot, twice the other,
//! once the first again, then steps back and looks at what lies bare (Liu 2026,
//! doi:10.21203/rs.3.rs-10362834/v1, CC BY 4.0, a preprint not yet reviewed). A
//! crow has four parts, of which the last is the longest, 0.8 s in kept birds
//! (Wright, Westander and Jensen 2025, doi:10.1098/rstb.2024.0199, CC BY 4.0).
//! Not measured there, and so estimates: how long a stroke and the first three
//! parts of a crow take, all angles of trunk and neck, and all of preening.

use crate::coat::smooth;
use std::f32::consts::PI;

/// Something a bird does on the spot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Habit {
    /// Rakes the ground, steps back and looks.
    Scratch,
    Crow,
    /// Draws the feathers of one shoulder through its bill.
    Preen,
    /// Settles on its belly, as on eggs, until told otherwise.
    Sit,
    /// The same with its eyes shut.
    Sleep,
}

/// Seconds of one stroke of a foot.
const STROKE: f32 = 0.30;
const RAKED: f32 = 4.0 * STROKE;
const BACK: f32 = 0.55;
/// When the parts of a crow start, and when it ends.
const CROW: [f32; 5] = [0.45, 0.70, 0.92, 1.20, 2.00];

impl Habit {
    /// Seconds until it is over, for those that end by themselves.
    #[must_use]
    pub fn lasts(self) -> f32 {
        match self {
            Self::Scratch => RAKED + BACK + 0.9,
            Self::Crow => CROW[4] + 0.35,
            Self::Preen => 6.0,
            Self::Sit | Self::Sleep => f32::INFINITY,
        }
    }

    /// How it holds itself `t` seconds on. `left` is the side it begins with.
    #[must_use]
    pub fn holds(self, t: f32, left: bool) -> Hold {
        let side = if left { 1.0 } else { -1.0 };
        let mut to = Hold::default();
        match self {
            Self::Scratch => {
                let rakes = smooth(0.0, 0.15, t) * smooth(RAKED + 0.1, RAKED - 0.1, t);
                let looks = smooth(RAKED, RAKED + 0.3, t) * smooth(self.lasts(), self.lasts() - 0.3, t);
                to.stoop = 0.30 * rakes + 0.42 * looks;
                to.tilt = 0.25 * rakes + 1.0 * looks;
                to.neck = 0.80 * looks;
                if t < RAKED {
                    let k = (t / STROKE) as usize;
                    // One, two of the other, one.
                    let first = k == 0 || k == 3;
                    let foot = usize::from(first != left);
                    to.rake = Some((foot, (t / STROKE).fract()));
                    // Its weight is on the other leg.
                    to.lean = if foot == 0 { -0.07 } else { 0.07 };
                } else if t < RAKED + BACK {
                    to.pace = -0.55 * smooth(0.0, 0.12, t - RAKED) * smooth(BACK, BACK - 0.12, t - RAKED);
                }
            }
            Self::Crow => {
                let up = smooth(0.0, CROW[0], t) * smooth(self.lasts(), CROW[4], t);
                // Every part a little gape, the last one wide and long.
                let part = (0..4).rev().find(|&k| t >= CROW[k]);
                let gape = part.map_or(0.0, |k| {
                    let s = (t - CROW[k]) / (CROW[k + 1] - CROW[k]);
                    let most = [0.55, 0.45, 0.75, 1.0][k];
                    most * smooth(0.0, 0.18, s) * smooth(1.0, 0.72, s)
                });
                to.stoop = -0.34 * up;
                to.neck = -0.12 * up + 0.22 * up * smooth(CROW[3], CROW[4], t);
                to.tilt = -0.48 * up - 0.16 * gape;
                to.gape = gape;
            }
            Self::Preen => {
                let on = smooth(0.0, 0.6, t) * smooth(self.lasts(), self.lasts() - 0.6, t);
                // Nibbles down a feather, then takes the next.
                let draw = (t / 1.5).fract();
                to.round = side * on * 0.85;
                to.turn = side * on * (1.95 + 0.15 * draw);
                to.neck = -0.10 * on;
                to.tilt = on * (0.45 + 0.30 * draw + 0.035 * (t * 2.0 * PI * 5.0).sin());
                to.gape = on * 0.10 * (0.5 + 0.5 * (t * 2.0 * PI * 5.0).cos());
            }
            Self::Sit => to.sit = 1.0,
            Self::Sleep => {
                to.sit = 1.0;
                to.neck = -0.30;
                to.tilt = 0.50;
                to.doze = 1.0;
            }
        }
        to
    }
}

/// How far a body is out of its plain stand, in radians where not said.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold {
    /// Trunk nose down.
    pub stoop: f32,
    /// Trunk over to its right.
    pub lean: f32,
    /// Neck ahead and down, against the trunk; and round to its left.
    pub neck: f32,
    pub round: f32,
    /// Head round to its left and nose down.
    pub turn: f32,
    pub tilt: f32,
    /// Bill open, 0..1, and on its belly, 0..1.
    pub gape: f32,
    pub sit: f32,
    /// Asleep, 0..1.
    pub doze: f32,
    /// The foot that rakes, 0 the left one, and where in its stroke it is.
    pub rake: Option<(usize, f32)>,
    /// How fast it goes, of its walk.
    pub pace: f32,
}

impl Hold {
    /// Follows `to` softly; feet and bill go as they are told.
    pub fn follow(&mut self, to: &Self, k: f32) {
        let on = |a: &mut f32, b: f32, k: f32| *a += (b - *a) * k;
        on(&mut self.stoop, to.stoop, k);
        on(&mut self.lean, to.lean, k);
        on(&mut self.neck, to.neck, k);
        on(&mut self.round, to.round, k);
        on(&mut self.turn, to.turn, k);
        on(&mut self.tilt, to.tilt, k);
        on(&mut self.gape, to.gape, (3.0 * k).min(1.0));
        on(&mut self.sit, to.sit, 0.35 * k);
        on(&mut self.doze, to.doze, 0.35 * k);
        (self.rake, self.pace) = (to.rake, to.pace);
    }
}

/// A foot raking the ground: how far ahead and up it is at `s` of its stroke,
/// for a leg that is 1 long.
#[must_use]
pub fn raked(s: f32) -> [f32; 2] {
    let ahead = 0.34 * smooth(0.0, 0.32, s) - 0.72 * smooth(0.36, 0.76, s) + 0.38 * smooth(0.78, 1.0, s);
    let up = 0.26 * smooth(0.0, 0.18, s) * smooth(0.42, 0.28, s)
        + 0.10 * smooth(0.74, 0.86, s) * smooth(1.0, 0.90, s);
    [ahead, up]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seabird_life::Perch;
    use crate::{chick, hen};
    use bevy_math::{Vec3, vec3};

    const DT: f32 = 1.0 / 60.0;

    fn on(b: &mut Perch) {
        b.step(DT, |_| 0.0, |_| -9.0);
    }

    #[test]
    fn a_scratch_is_one_foot_twice_the_other_and_the_first_again() {
        for left in [true, false] {
            let feet: Vec<_> = (0..4)
                .map(|k| Habit::Scratch.holds((k as f32 + 0.5) * STROKE, left).rake.unwrap().0)
                .collect();
            let one = usize::from(!left);
            assert_eq!(feet, [one, 1 - one, 1 - one, one]);
        }
        // Then it steps back, and is done.
        let mut b = Perch::new(&hen::HEN, Vec3::ZERO, 0.0, 0.0);
        b.pace = 0.35;
        b.act(Some(Habit::Scratch));
        for _ in 0..240 {
            on(&mut b);
        }
        assert!(b.at.z < -0.03 && b.at.z > -0.3, "{}", b.at.z);
        assert_eq!(b.doing(), None);
    }

    #[test]
    fn a_crow_opens_the_bill_four_times_and_shuts_it() {
        let gape = |i: usize| Habit::Crow.holds(i as f32 * 0.01, true).gape;
        let end = (Habit::Crow.lasts() * 100.0) as usize;
        let opened = (1..end).filter(|&i| gape(i) > 0.2 && gape(i - 1) <= 0.2).count();
        assert_eq!(opened, 4);
        assert!(gape(end) < 1e-3);
    }

    #[test]
    fn it_sits_down_on_its_belly_sleeps_and_gets_up() {
        let mut b = Perch::new(&hen::HEN, Vec3::ZERO, 0.0, 0.0);
        on(&mut b);
        let stood = b.pose().joints[0].1.y;
        b.act(Some(Habit::Sleep));
        for _ in 0..600 {
            on(&mut b);
        }
        let sat = b.pose().joints[0].1.y;
        assert!(sat < 0.75 * stood, "{sat} of {stood}");
        assert!(b.eyes.shut.iter().any(|&s| s > 0.9), "{:?}", b.eyes.shut);
        b.act(None);
        for _ in 0..600 {
            on(&mut b);
        }
        let up = b.pose().joints[0].1.y;
        assert!((up - stood).abs() < 0.02 * stood, "{up} of {stood}");
    }

    #[test]
    fn chicks_keep_near_their_mother() {
        let mut mother = Perch::new(&hen::HEN, Vec3::ZERO, 0.0, 0.0);
        mother.pace = 0.35;
        mother.goal = Some(vec3(1.0, 0.0, 6.0));
        let mut brood: Vec<_> = (0..6)
            .map(|i| {
                let at = vec3(0.3 * (i % 3) as f32 - 0.3, 0.0, -0.3 - 0.2 * (i / 3) as f32);
                Perch::new(&chick::CHICK, at, i as f32, 0.0)
            })
            .collect();
        for _ in 0..1500 {
            on(&mut mother);
            for c in &mut brood {
                c.follow(&mother);
                on(c);
            }
        }
        assert!(mother.at.z > 5.0, "{}", mother.at);
        for (i, c) in brood.iter().enumerate() {
            let far = c.at.distance(mother.at);
            assert!(far < 0.6, "chick {i} is {far} m off");
            assert!(brood[..i].iter().all(|o| o.at.distance(c.at) > 0.03), "chick {i}");
        }
    }
}
