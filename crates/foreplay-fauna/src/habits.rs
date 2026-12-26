//! What fowl do between walking and pecking: they scratch, crow, preen, sit,
//! sleep, drink, flap, stretch and bathe in dust.
//!
//! A hen scratches in a fixed row of four strokes, one foot, twice the other,
//! once the first again, then steps back and looks at what lies bare (Liu 2026,
//! doi:10.21203/rs.3.rs-10362834/v1, CC BY 4.0, a preprint not yet reviewed). A
//! crow has four parts, of which the last is the longest, 0.8 s in kept birds
//! (Wright, Westander and Jensen 2025, doi:10.1098/rstb.2024.0199, CC BY 4.0).
//! Not measured there, and so estimates: how long a stroke and the first three
//! parts of a crow take, all angles of trunk and neck, and all of preening,
//! drinking, flapping, stretching and bathing.
//!
//! For those that open the wings, draw [`Kind::winged`](crate::seabird::Kind::winged)
//! while [`Perch::opens`](crate::seabird_life::Perch::opens) says so.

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
    /// Dips its bill and lets the water run down its throat, three times.
    Drink,
    /// Rears up and beats its wings on the spot.
    Flap,
    /// One wing and the leg of that side, back and down.
    Stretch,
    /// Lies in the dust and shakes it up into its feathers, first on one side
    /// and then on the other, until told otherwise.
    Bathe,
}

/// Seconds of one stroke of a foot.
const STROKE: f32 = 0.30;
const RAKED: f32 = 4.0 * STROKE;
const BACK: f32 = 0.55;
/// When the parts of a crow start, and when it ends.
/// Seconds of one sip.
const SIP: f32 = 2.2;
const CROW: [f32; 5] = [0.45, 0.70, 0.92, 1.20, 2.00];

impl Habit {
    /// Seconds until it is over, for those that end by themselves.
    #[must_use]
    pub fn lasts(self) -> f32 {
        match self {
            Self::Scratch => RAKED + BACK + 0.9,
            Self::Crow => CROW[4] + 0.35,
            Self::Preen => 6.0,
            Self::Drink => 3.0 * SIP,
            Self::Flap => 2.4,
            Self::Stretch => 3.8,
            Self::Sit | Self::Sleep | Self::Bathe => f32::INFINITY,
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
            Self::Drink => {
                let s = t % SIP;
                let down = smooth(0.0, 0.35, s) * smooth(0.95, 0.65, s);
                // Without a pump in its throat it has to lift the bill.
                let up = smooth(0.80, 1.20, s) * smooth(SIP, SIP - 0.35, s);
                to.dip = down;
                to.stoop = -0.06 * up;
                to.neck = -0.08 * up;
                to.tilt = -0.62 * up;
                to.gape = 0.16 * down + 0.05 * up * (0.5 + 0.5 * (s * 2.0 * PI * 3.0).sin());
            }
            Self::Flap => {
                let up = smooth(0.0, 0.35, t) * smooth(self.lasts(), self.lasts() - 0.5, t);
                let open = smooth(0.15, 0.32, t) * smooth(self.lasts(), self.lasts() - 0.35, t);
                to.stoop = -0.40 * up;
                to.neck = -0.10 * up;
                to.tilt = 0.12 * up;
                to.wings = [open; 2];
                to.beat = smooth(0.25, 0.50, t) * smooth(self.lasts() - 0.35, self.lasts() - 0.7, t);
            }
            Self::Stretch => {
                let on = smooth(0.0, 1.0, t) * smooth(self.lasts(), self.lasts() - 0.8, t);
                let own = usize::from(!left);
                to.lean = 0.10 * on * side;
                to.stoop = 0.16 * on;
                to.neck = 0.10 * on;
                // The leg first, then the wing over it.
                to.wings[own] = 0.62 * smooth(0.75, 1.10, t) * smooth(self.lasts(), self.lasts() - 0.4, t);
                to.reach = Some((own, on));
            }
            Self::Bathe => {
                to.sit = 1.0;
                // Eight seconds on one side, then over to the other.
                let turn = (t / 8.0) as u32 % 2 == 0;
                let side = if turn { side } else { -side };
                let s = t % 2.0;
                // A burst of shaking, then a rest in which it lies and rubs.
                let shakes = smooth(0.0, 0.2, s) * smooth(1.1, 0.8, s) * smooth(0.6, 1.4, t);
                to.lean = side * (0.30 + 0.07 * (t * 2.0 * PI * 3.5).sin() * shakes);
                to.neck = 0.35;
                to.round = -side * 0.25 * (1.0 - shakes);
                to.tilt = 0.10;
                to.wings = if side > 0.0 { [0.42, 0.28] } else { [0.28, 0.42] }.map(|w| w * smooth(0.4, 1.2, t) * (0.6 + 0.4 * shakes));
                to.beat = 0.45 * shakes;
                to.doze = 0.35 * (1.0 - shakes);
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
    /// How far its left and right wing are open, 0..1, and how hard they beat.
    pub wings: [f32; 2],
    pub beat: f32,
    /// The leg that is stretched back, and how far.
    pub reach: Option<(usize, f32)>,
    /// How far its bill is down in the water at its feet.
    pub dip: f32,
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
        on(&mut self.wings[0], to.wings[0], k);
        on(&mut self.wings[1], to.wings[1], k);
        on(&mut self.beat, to.beat, k);
        (self.rake, self.pace, self.reach) = (to.rake, to.pace, to.reach);
        self.dip = to.dip;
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
    use crate::seabird::mid;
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

    #[test]
    fn it_opens_its_wings_from_its_shoulders() {
        for kind in [&hen::HEN, &crate::fowl::COCK, &chick::CHICK] {
            // In the air they grow out of its flanks, under its back.
            let trunk = kind.trunk(true);
            let s = kind.arm.shoulder;
            let long = trunk.long();
            let near = (0..=200)
                .map(|i| long * i as f32 / 200.0)
                .min_by(|&a, &b| {
                    let far = |a: f32| (mid(&trunk, a).z - s.z).abs();
                    far(a).total_cmp(&far(b))
                })
                .unwrap();
            let (top, low) = (trunk.at(near, 0.0).y, mid(&trunk, near).y);
            assert!(s.y < top && s.y > low - 0.1 * (top - low), "{}: {s} {top} {low}", kind.name);
        }
        let kind = &hen::HEN;
        let body = kind.winged([true; 2]);
        let mut b = Perch::new(kind, Vec3::ZERO, 0.0, 0.0);
        on(&mut b);
        assert_eq!(b.opens(), [false; 2]);
        b.act(Some(Habit::Flap));
        let (mut wide, mut low, mut high) = (0.0f32, Vec3::MAX, Vec3::MIN);
        while b.doing().is_some() {
            on(&mut b);
            let pose = b.pose_winged();
            assert_eq!(pose.joints.len(), body.rest.len());
            let n = pose.joints.len();
            // Against its own back, which it holds upright.
            let (up, from) = pose.joints[0];
            let [l, r] = [n - 5, n - 1].map(|k| up.inverse() * (pose.joints[k].1 - from));

            if b.hold.beat > 0.8 {
                wide = wide.max(l.x - r.x);
                (low, high) = (low.min(l), high.max(l));
            }
        }
        assert!(wide > 0.3, "{wide}");
        assert!((high - low).with_x(0.0).length() > 0.12, "{low} to {high}");
        for _ in 0..60 {
            on(&mut b);
        }
        assert_eq!(b.opens(), [false; 2]);
    }

    #[test]
    fn it_lifts_its_bill_to_swallow() {
        let mut b = Perch::new(&hen::HEN, Vec3::ZERO, 0.0, 0.0);
        b.act(Some(Habit::Drink));
        let mut seen = Vec::new();
        for _ in 0..(SIP * 60.0) as usize {
            on(&mut b);
            let (q, p) = b.pose().joints[1];
            seen.push((p.y, (q * Vec3::Z).y));
        }
        let down = seen.iter().copied().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        let up = seen.iter().copied().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        assert!(down.1 < -0.3 && up.1 > 0.2 && up.0 > 3.0 * down.0, "{down:?} {up:?}");
    }
}
