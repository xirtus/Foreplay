// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Walking on two forearm crutches with a leg that takes no weight: both
//! crutches are set down together, the good foot swings through between them
//! and lands beyond, and the other leg hangs with its knee bent. Whoever
//! stops stands on the good foot and both tips.
//!
//! Everything that stands stays where it is, and the arms follow from that:
//! forearm and crutch are one stiff piece from the elbow down to the tip, so
//! where shoulder and tip are says how far the elbow is bent.
//!
//! Measured:
//! - One round takes 1.66 to 1.82 s at 0.73 m/s, the good foot stands for
//!   72 % of it and the crutches for 55 %, and for 0.82 s the good foot
//!   stands alone: Goh, Toh & Bose 1986,
//!   <https://www.oandplibrary.org/poi/1986_02_089.asp>.
//! - On forearm crutches people choose 0.47 m/s, the good foot stands for
//!   76 %, its hip never goes behind the body, the body goes up and down more
//!   than in a walk and sideways less: Saffuri et al. 2024,
//!   <https://doi.org/10.1186/s12984-024-01333-w>.
//! - The good foot lands longer before the crutches leave than the crutches
//!   land before it leaves: Rzepnicka et al. 2020 (PubMed 32307449).
//! - In the middle of their stand the elbow is bent by 14 degrees, on
//!   crutches under the arms: Shiokawa 1993 (PubMed 8283113). On these it is
//!   25 to 35 here, as fitters advise 15 to 30 for who stands.
//! - The trunk nods by 9 degrees: <https://doi.org/10.26603/001c.29517>.
//!
//! GUESS, as nobody seems to have written them down: how round and stride
//! share a change of pace, where in the nod the trunk is when, how the other
//! leg hangs, how low they go, how high the tips are lifted, and how wide they stand.

use crate::body::{heel_turn, heel_up};
use crate::ik::limb;
use crate::mood::swing;
use crate::own::smooth;
use crate::skeleton::{Globals, Leg, Skeleton};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// What they choose by themselves, m/s, for somebody of 1.75 m: between the
/// 0.47 of beginners and the 0.73 of those who had practised.
pub const PACE: f32 = 0.6;
/// The upper part of a forearm crutch leans back from the shaft by this
/// (rad), along the forearm. GUESS.
pub const BEND: f32 = 0.28;

/// Seconds and m/s of the measured round.
const ROUND: [f32; 2] = [1.74, 0.73];
/// Shares of a round, which begins as the good foot lands: crutches leave,
/// crutches are down again, the good foot leaves.
const LIFT: f32 = 0.16;
const PLANT: f32 = 0.61;
const LEAVES: f32 = 0.74;
/// Whoever stands is here in the round: about to swing through.
const STANDS: f32 = 0.675;
/// Leg of the measured people, metres: other lengths go with it.
const LEG: f32 = 0.84;
/// The rest are metres and radians for that leg.
/// How much of what the foot travels under the body lies ahead of it.
const AHEAD: f32 = 0.40;
/// Tips from the middle, and ahead of the hips of who stands.
const WIDE: f32 = 0.31;
const TRIPOD: f32 = 0.20;
/// The foot stands nearly under the middle, and the body leans to it.
const FOOT: f32 = 0.045;
const ASIDE: f32 = 0.018;
const TIP_UP: f32 = 0.045;
const FOOT_UP: f32 = 0.075;
/// Up and down, for a stride of a metre.
const DIPS: f32 = 0.045;
const LEANS: f32 = 0.15;
const NODS: f32 = 0.079;
/// Thigh ahead and knee bent of the leg that hangs, and how it swings.
const HANGS: [f32; 3] = [0.30, 1.42, 0.11];
/// From the wrist to the middle of the palm.
const PALM: f32 = 0.085;
/// Elbow of who stands on fitted crutches: 15 to 30 degrees are advised.
const ELBOW: f32 = 0.42;
/// Who walks on them carries the shoulders this much lower than who stands
/// upright: by the lean of the trunk and the bend of the knee, as built here.
const GOES_LOW: f32 = 0.045;

/// The arms of somebody whose body is not the skeleton's own, in its lengths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arms {
    pub upper: f32,
    /// From the elbow to the middle of the palm.
    pub lower: f32,
    /// Where their left shoulder is from the skeleton's, for who faces +Z.
    pub shoulder: Vec3,
}

/// One crutch now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Crutch {
    /// The middle of the palm, on the handle.
    pub grip: Vec3,
    /// +Y runs up the shaft from tip to grip, +Z along the handle to the
    /// front. The part above the grip leans back from +Y by [`BEND`].
    pub turn: Quat,
    /// The end of the rubber tip.
    pub tip: Vec3,
    /// Does it stand on the ground?
    pub stands: bool,
}

/// Something that stands somewhere and then somewhere else.
#[derive(Clone, Copy, Debug, Default)]
struct Step {
    at: Vec3,
    yaw: f32,
    from: Vec3,
    turned: f32,
    to: Vec3,
}

impl Step {
    fn leave(&mut self) {
        (self.from, self.turned) = (self.at, self.yaw);
    }

    /// `share` of the way to `to`, over what is between.
    fn go(&mut self, to: Vec3, yaw: f32, share: f32, up: f32) {
        self.to = to;
        let climbs = to.y - self.from.y;
        // Up before the edge, and down behind it.
        let high = smooth(if climbs > 0.0 { share * 2.2 } else { share * 2.2 - 1.2 });
        self.at = self.from.lerp(to, smooth(share)).with_y(self.from.y + climbs * high + up * (PI * share).sin().powf(0.8));
        self.yaw = self.turned + wrap(yaw - self.turned) * smooth(share);
    }
}

fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

/// Eased between keys in a round.
fn keyed(keys: &[(f32, f32)], at: f32) -> f32 {
    let n = keys.len();
    for k in 0..n {
        let ((a, x), (mut b, y)) = (keys[k], keys[(k + 1) % n]);
        if b <= a {
            b += 1.0;
        }
        let t = if at < a { at + 1.0 } else { at };
        if t < b {
            return x + (y - x) * smooth((t - a) / (b - a));
        }
    }
    keys[0].1
}

/// Somebody on crutches. Lengths are those of the skeleton.
#[derive(Clone, Debug)]
pub struct Crutches {
    /// The leg that takes no weight: 0 left, 1 right.
    pub spares: usize,
    /// From the middle of the grip to the end of the tip; see [`Self::fits`].
    pub long: f32,
    arms: Arms,
    phase: f32,
    pace: Vec3,
    foot: Step,
    heel: f32,
    tips: [Step; 2],
    level: f32,
    /// How much further the other knee is bent, to clear the ground.
    tuck: f32,
    /// How far the hips are down because the good leg is only so long, and how fast
    /// they go down.
    low: [f32; 2],
    fresh: bool,
}

/// The body on crutches, and what carries it.
pub(crate) struct Stance {
    pub contact: [bool; 2],
    pub crutches: [Crutch; 2],
    /// The ground under the body and under each foot.
    pub level: f32,
    pub under: [f32; 2],
}

impl Crutches {
    /// On crutches that fit, sparing the left (0) or the right (1) leg.
    #[must_use]
    pub fn new(sk: &Skeleton, spares: usize) -> Self {
        Self::with(sk, spares, Self::arms(sk))
    }

    /// The same for somebody with arms of their own.
    #[must_use]
    pub fn with(sk: &Skeleton, spares: usize, arms: Arms) -> Self {
        Self { spares, long: Self::fits(sk, &arms), arms, phase: STANDS, pace: Vec3::ZERO, foot: Step::default(), heel: 0.0, tips: [Step::default(); 2], level: 0.0, tuck: 0.0, low: [0.0; 2], fresh: true }
    }

    /// The arms of the skeleton.
    #[must_use]
    pub fn arms(sk: &Skeleton) -> Arms {
        let long = |n: &str| sk.find(&[n]).map_or(0.27, |j| sk.offsets[j].length());
        Arms { upper: long("LeftForeArm"), lower: long("LeftHand") + PALM * size(sk), shoulder: Vec3::ZERO }
    }

    /// Grip to tip for these arms: the elbow is a little bent when the body stands
    /// upright with the tips beside the feet.
    #[must_use]
    pub fn fits(sk: &Skeleton, arms: &Arms) -> f32 {
        let size = size(sk);
        let hip = |k: &str| sk.find(&[k]).map_or(0.0, |j| -sk.offsets[j].y);
        let legs = hip("LeftLeg") + hip("LeftShin") + hip("LeftFoot") + crate::own::ANKLE * size;
        let mut up = arms.shoulder.y;
        let mut j = sk.find(&["LeftArm"]);
        while let Some(i) = j.filter(|i| sk.parents[*i].is_some()) {
            up += sk.offsets[i].y;
            j = sk.parents[i];
        }
        // The upper arm goes back by a part of the bend, and the forearm ahead.
        let reach = legs + up - GOES_LOW * size;
        let out = (WIDE - 0.175) * size;
        let along = (reach * reach - out * out).sqrt();
        along - arms.upper * (ELBOW * 0.75).cos() - arms.lower * (ELBOW * 0.25).cos()
    }

    /// They are somewhere else now.
    pub fn restart(&mut self) {
        self.fresh = true;
    }

    /// Is the good foot in the air?
    #[must_use]
    pub fn swings(&self) -> bool {
        self.phase >= LEAVES
    }

    /// One frame on. `g` is somebody who just stands at `pos`, on a floor at
    /// 0, and becomes the one on crutches.
    pub(crate) fn step(&mut self, sk: &Skeleton, legs: [Leg; 2], pos: Vec3, yaw: f32, velocity: Vec3, ground: &dyn Fn(Vec3) -> f32, dt: f32, g: &mut Globals) -> Stance {
        let size = size(sk);
        let good = 1 - self.spares;
        // Left is +x.
        let aside = [1.0, -1.0];
        let facing = Quat::from_rotation_y(yaw);
        let (ahead, left) = (facing * Vec3::Z, facing * Vec3::X);
        let velocity = velocity.with_y(0.0);
        self.pace = if self.fresh { velocity } else { self.pace + (velocity - self.pace) * (1.0 - (-dt / 0.12).exp()) };
        let speed = velocity.length();
        // Legs are pendulums: times go with the root of their length.
        let slow = size.sqrt();
        let round = if speed < 0.05 { 1.9 } else { (ROUND[0] * (ROUND[1] / (speed / slow).max(0.05)).sqrt()).clamp(1.0, 2.8) } * slow;
        let stride = self.pace * round;
        let far = stride.length() / size;

        let floor = |p: Vec3| p.with_y(ground(p));
        // Where they go, for a body that is at `hips` by then.
        let foot_to = |hips: Vec3| floor(hips + stride * LEAVES * AHEAD + left * aside[good] * FOOT * size);
        let tip_to = |hips: Vec3, k: usize| {
            let half = stride * (1.0 + LIFT - PLANT) * 0.5;
            let least = (TRIPOD * size - half.dot(ahead)).max(0.0) * (1.0 - smooth(far * 2.0 - 0.2));
            floor(hips + half + ahead * least + left * aside[k] * WIDE * size)
        };
        if std::mem::take(&mut self.fresh) {
            self.phase = STANDS;
            self.heel = 0.0;
            self.foot = Step { at: floor(pos + left * aside[good] * FOOT * size), yaw, ..Step::default() };
            self.tips = [0, 1].map(|k| Step { at: floor(pos + ahead * TRIPOD * size + left * aside[k] * WIDE * size), yaw, ..Step::default() });
            self.level = self.foot.at.y;
        }

        // On in the round. Whoever stands well stays there.
        let off = (self.foot.at - pos).with_y(0.0) - left * aside[good] * FOOT * size;
        let turned = wrap(yaw - self.foot.yaw).abs();
        let well = speed < 0.05 && off.length() < 0.10 * size && turned < 0.45;
        let was = self.phase;
        // A foot that is left behind hurries.
        let late = if self.swings() { 0.0 } else { ((off.length() - LEAVES * 0.62 * far.max(0.2) * size) / (0.15 * size)).clamp(0.0, 1.5) };
        let mut now = was + dt / round * (1.0 + late);
        if was <= STANDS && now > STANDS && well {
            now = STANDS;
        }
        if was < LIFT && now >= LIFT {
            self.tips.iter_mut().for_each(Step::leave);
        }
        if was < LEAVES && now >= LEAVES {
            self.foot.leave();
        }
        self.phase = now;
        let lands = now >= 1.0;
        if lands {
            self.phase -= 1.0;
            self.foot.at = floor(self.foot.to);
            self.foot.yaw = yaw;
        }
        let at = self.phase;
        let up = (LIFT..PLANT).contains(&at);
        if up {
            let share = (at - LIFT) / (PLANT - LIFT);
            let hips = pos + velocity * (PLANT - at) * round;
            for (k, tip) in self.tips.iter_mut().enumerate() {
                tip.go(tip_to(hips, k), yaw, share, TIP_UP * size);
            }
        } else if (LIFT..PLANT).contains(&was) {
            for tip in &mut self.tips {
                (tip.at, tip.yaw) = (floor(tip.to), yaw);
            }
        }
        let share = ((at - LEAVES) / (1.0 - LEAVES)).max(0.0);
        if at >= LEAVES {
            let hips = pos + velocity * (1.0 - at) * round;
            self.foot.go(foot_to(hips), yaw, share, FOOT_UP * size);
        }

        // The body rides over what carries it.
        let tips = 0.5 * (self.tips[0].at.y + self.tips[1].at.y);
        let on_foot = if at >= LEAVES { 0.5 - 0.5 * smooth(share * 2.0) + 0.5 * smooth(share * 2.0 - 1.0) } else if up { 1.0 } else { 0.7 };
        let to = if at >= LEAVES { 0.5 * (self.foot.from.y + self.foot.to.y) * (1.0 - on_foot) + self.foot.at.y * on_foot } else { self.foot.at.y * on_foot + tips * (1.0 - on_foot) };
        self.level += (to - self.level) * (1.0 - (-dt / 0.09).exp());

        // Low as weight goes over, high over the foot and over the crutches.
        let dip = |at: f32| DIPS * size * far.min(1.4) * keyed(&[(0.08, 1.0), (0.36, 0.0), (0.68, 1.0), (0.85, 0.2)], at) + 0.008 * size;
        let dips = dip(at);
        let lean = LEANS + NODS * (far * 1.4).min(1.0) * (TAU * (at - 0.66)).cos();
        let stand = g.pos[0].y;
        let hips = pos.with_y(self.level + stand - dips) + left * aside[good] * ASIDE * size - ahead * (0.2 * lean * size);
        let by = hips - g.pos[0];
        g.pos.iter_mut().for_each(|p| *p += by);
        let nod = |x: f32| Quat::from_axis_angle(left, x);
        swing(sk, g, 0, nod(lean * 0.45));
        for (names, share) in [(["Spine1", "Spine2", "Chest"], 0.55 / 3.0), (["Neck1", "Neck2", "Head"], -0.75 / 3.0)] {
            for j in names.iter().filter_map(|n| sk.find(&[n])) {
                swing(sk, g, j, nod(lean * share));
            }
        }

        // Nobody's arms are longer than they are: the body comes down to tips far off, and is down
        // when they get there.
        let (comes, then) = if up { (smooth((at - LIFT) / (PLANT - LIFT)), velocity * (PLANT - at) * round + Vec3::Y * (dips - dip(PLANT))) } else { (1.0, Vec3::ZERO) };
        let short = (0..2).map(|k| self.short(sk, g, k, if up { self.tips[k].to } else { self.tips[k].at } - then, facing)).fold(0.0, f32::max);
        let bows = short.min(0.16 * size) * comes;

        // The good leg. Its heel comes up when the body has gone past it.
        let leg = legs[good];
        let toward = Quat::from_rotation_y(self.foot.yaw);
        let rest = sk.offsets[leg.toe];
        let ball = toward * rest;
        let reach = sk.offsets[leg.knee].length() + sk.offsets[leg.ankle].length();
        let sole = Vec3::Y * crate::own::ANKLE * size;
        let mut down = 0.0;
        if at >= LEAVES {
            // Down in time to where the foot will land.
            let hip = g.pos[leg.hip] + velocity * (1.0 - at) * round + Vec3::Y * (dips - dip(1.0));
            let d = hip - self.foot.to - sole;
            let most = reach * 0.99;
            let side = d.with_y(0.0).length().min(most);
            down = (d.y - (most * most - side * side).sqrt()).clamp(0.0, 0.12 * size) * smooth(share);
        }
        let want = if at < LEAVES {
            // The last of the push comes by itself.
            heel_up(g.pos[leg.hip], self.foot.at + sole, ball, reach * 0.985).max(0.30 * (far * 1.5).min(1.0) * smooth((at - 0.60) / (LEAVES - 0.60)))
        } else {
            0.55 * (far * 1.5).min(1.0) * (1.0 - smooth(share * 1.25 - 0.1)) - 0.16 * smooth(share * 2.0 - 1.0) * far.min(1.0)
        };
        self.heel += (want - self.heel) * (1.0 - (-dt / 0.035).exp());
        let tilt = heel_turn(ball, self.heel);
        // Over the ball as it goes, over the heel as it comes.
        let round_it = if self.heel > 0.0 { ball } else { -ball.with_y(0.0) * 0.4 - sole };
        let mut ankle = self.foot.at + sole + round_it - tilt * round_it;
        // Never further than the leg is long.
        let hip = g.pos[leg.hip];
        let side = (ankle - hip).with_y(0.0).length();
        let most = reach * 0.99;
        if at < LEAVES && ankle.distance(hip) > most && side < most {
            down = (hip.y - ankle.y - (most * most - side * side).sqrt()).min(0.12 * size);
        }
        // And up again no faster than a body rises.
        let down = bows.max(down);
        let [x, v] = &mut self.low;
        let w = if down > *x { 40.0 } else { 14.0 };
        let (off, on) = (*x - down, (-w * dt).exp());
        let push = *v + w * off;
        (*x, *v) = (down + (off + push * dt) * on, (*v - w * push * dt) * on);
        let low = *x;
        g.pos.iter_mut().for_each(|p| p.y -= low);
        let hip = g.pos[leg.hip];
        if at >= LEAVES && ankle.distance(hip) > most {
            ankle = hip + (ankle - hip).normalize() * most;
        }
        let stands = at < LEAVES;
        place(sk, g, leg, ankle, ahead, tilt * toward);

        // The other hangs from the hip, knee bent, and swings a little late.
        let leg = legs[self.spares];
        let hip = g.pos[leg.hip];
        let sways = HANGS[2] * far.min(1.2) * (TAU * (at - 0.95)).cos();
        let out = left * aside[self.spares];
        let (thigh, shin) = (sk.offsets[leg.knee].length(), sk.offsets[leg.ankle].length());
        let bent = HANGS[1] - 0.5 * sways;
        let flex = HANGS[0] + sways;
        let hang = |knee: f32| {
            let down = |a: f32| (-Vec3::Y * a.cos() + ahead * a.sin() + out * 0.05).normalize();
            let foot = Quat::from_axis_angle(left, knee - flex + 0.12) * facing;
            (hip + down(flex) * thigh + down(flex - knee) * shin, foot)
        };
        // Drawn up higher where the ground comes near.
        let mut tuck = 0.0;
        while bent + tuck < 1.9 {
            let (ankle, foot) = hang(bent + tuck);
            let toe = ankle + foot * rest;
            if toe.y.min(ankle.y) > ground(toe + ahead * 0.12 * size).max(ground(ankle)) + 0.115 * size {
                break;
            }
            tuck += 0.05;
        }
        self.tuck += (tuck - self.tuck) * (1.0 - (-dt / 0.10).exp());
        let (ankle, foot) = hang(bent + self.tuck);
        place(sk, g, leg, ankle, ahead + out * 0.1, foot);

        let crutches = [0, 1].map(|k| self.arm(sk, g, k, facing, up));
        let mut contact = [false; 2];
        contact[good] = stands;
        let mut under = [self.level; 2];
        under[good] = self.foot.at.y - if stands { 0.0 } else { FOOT_UP * size * (PI * share).sin().powf(0.8) };
        under[self.spares] = ground(g.pos[leg.ankle]);
        Stance { contact, crutches: crutches.map(|c| Crutch { stands: !up, ..c }), level: self.level, under }
    }

    /// Upper arm, forearm, and elbow to tip past the bend at the grip.
    fn lengths(&self) -> [f32; 3] {
        let Arms { upper, lower, .. } = self.arms;
        [upper, lower, (self.long * self.long + lower * lower + 2.0 * self.long * lower * BEND.cos()).sqrt()]
    }

    /// Their own shoulder.
    fn shoulder(&self, g: &Globals, arm: usize, k: usize, facing: Quat) -> Vec3 {
        g.pos[arm] + facing * (self.arms.shoulder * Vec3::new([1.0, -1.0][k], 1.0, 1.0))
    }

    /// How far the shoulder has to come down for this arm to get to its tip.
    fn short(&self, sk: &Skeleton, g: &Globals, k: usize, tip: Vec3, facing: Quat) -> f32 {
        let [upper, _, piece] = self.lengths();
        let Some(arm) = sk.find(&[["LeftArm", "RightArm"][k]]) else { return 0.0 };
        let d = self.shoulder(g, arm, k, facing) - tip;
        let most = (upper + piece) * 0.998;
        let side = d.with_y(0.0).length().min(most);
        (d.y - (most * most - side * side).sqrt()).max(0.0)
    }

    /// Forearm and crutch are one piece that turns about the tip.
    fn arm(&self, sk: &Skeleton, g: &mut Globals, k: usize, facing: Quat, lifted: bool) -> Crutch {
        let side = ["Left", "Right"][k];
        let tip = self.tips[k].at;
        let [Some(arm), Some(fore), Some(hand)] = ["Arm", "ForeArm", "Hand"].map(|j| sk.find(&[&format!("{side}{j}")])) else {
            return Crutch { tip, ..Crutch::default() };
        };
        let (ahead, out) = (facing * Vec3::Z, facing * Vec3::X * if k == 0 { 1.0 } else { -1.0 });
        let [upper, lower, piece] = self.lengths();
        let shoulder = self.shoulder(g, arm, k, facing);
        // A tip in the air comes along when the arm is at its end.
        let tip = if lifted { shoulder + (tip - shoulder).clamp_length_max((piece + upper) * 0.998) } else { tip };
        let d = tip - shoulder;
        let dir = d.normalize_or(Vec3::NEG_Y);
        let far = d.length().clamp((piece - upper).abs() + 0.01, (piece + upper) * 0.9995);
        let along = (upper * upper - piece * piece + far * far) / (2.0 * far);
        // Elbows go back, and a little out.
        let back = -ahead + out * 0.25;
        let pole = (back - dir * back.dot(dir)).normalize_or(-ahead);
        let elbow = shoulder + dir * along + pole * (upper * upper - along * along).max(0.0).sqrt();
        let down = (tip - elbow).normalize_or(Vec3::NEG_Y);
        let front = (-pole + down * pole.dot(down)).normalize_or(ahead);
        let a = (self.long * BEND.sin() / piece).clamp(-1.0, 1.0).asin();
        let fore_way = (down * a.cos() + front * a.sin()).normalize();
        let grip = elbow + fore_way * lower;
        // The skeleton's own arm lies the same way.
        let wrist = g.pos[arm] + (elbow - shoulder).normalize_or(Vec3::NEG_Y) * sk.offsets[fore].length() + fore_way * sk.offsets[hand].length();
        limb(sk, g, [arm, fore, hand], wrist, pole);
        // Up the shaft of the crutch as it is held, which is as long as it is.
        let up = (elbow + down * piece - grip).normalize_or(Vec3::NEG_Y) * -1.0;
        let fwd = (ahead - up * ahead.dot(up)).normalize_or(front);
        let turn = Quat::from_mat3(&Mat3::from_cols(up.cross(fwd), up, fwd)).normalize();
        // Thumb along the handle, back of the hand outward.
        let s = if k == 0 { 1.0 } else { -1.0 };
        let x = (fore_way - fwd * fore_way.dot(fwd)).normalize() * s;
        g.rot[hand] = Quat::from_mat3(&Mat3::from_cols(x, fwd.cross(x), fwd)).normalize();
        if let Some(end) = sk.find(&[&format!("{side}HandEnd")]) {
            g.pos[end] = g.pos[hand] + g.rot[hand] * sk.offsets[end];
            g.rot[end] = g.rot[hand];
        }
        // A tip stays where it stands; if the arm is a centimetre short, the shoulder goes with it.
        Crutch { grip: tip + up * self.long, turn, tip, stands: false }
    }
}

/// How big somebody is against the measured.
fn size(sk: &Skeleton) -> f32 {
    let long = |n: &str| sk.find(&[n]).map_or(0.42, |j| sk.offsets[j].length());
    (long("LeftShin") + long("LeftFoot")) / LEG
}

/// A leg to its ankle, and the foot turned so.
fn place(sk: &Skeleton, g: &mut Globals, leg: Leg, ankle: Vec3, knee: Vec3, foot: Quat) {
    limb(sk, g, [leg.hip, leg.knee, leg.ankle], ankle, knee);
    g.rot[leg.ankle] = foot;
    for j in leg.ankle + 1..sk.len() {
        let mut up = sk.parents[j];
        while up.is_some_and(|p| p > leg.ankle) {
            up = sk.parents[up.unwrap_or(0)];
        }
        if up == Some(leg.ankle) {
            let p = sk.parents[j].unwrap_or(0);
            g.rot[j] = foot;
            g.pos[j] = g.pos[p] + g.rot[p] * sk.offsets[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own::{self, Style};
    use crate::reflex::Reflex;
    use crate::runtime::{Matcher, Output};
    use std::sync::Arc;

    struct Picture {
        g: Globals,
        contact: [bool; 2],
        crutches: [Crutch; 2],
        pos: Vec3,
    }

    /// `speed` and heading at each time, after a second of standing.
    fn walk(spares: usize, seconds: f32, goes: impl Fn(f32) -> (f32, f32), ground: &dyn Fn(Vec3) -> f32) -> (Vec<Picture>, Arc<crate::database::Database>) {
        let db = Arc::new(own::database(&Style::default()));
        let dt = 1.0 / db.fps;
        let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
        let mut r = Reflex::new(3);
        let mut out = Output::default();
        let mut pos = Vec3::ZERO;
        let mut all = vec![];
        for i in 0..(seconds / dt) as usize {
            let t = i as f32 * dt - 1.0;
            let (speed, yaw) = if t < 0.0 { (0.0, 0.0) } else { goes(t) };
            if i == 5 {
                r.on_crutches(&db.skeleton, Some(spares), None);
            }
            let v = Quat::from_rotation_y(yaw) * Vec3::Z * speed;
            pos += v * dt;
            pos.y = ground(pos.with_y(9.0));
            r.follow(&mut m, pos, yaw, v, ground, &mut out);
            if t >= 0.0 {
                all.push(Picture { g: out.globals.clone(), contact: out.contact, crutches: r.holds().expect("crutches"), pos });
            }
        }
        (all, db)
    }

    fn turn(a: Vec3, b: Vec3) -> f32 {
        a.angle_between(b).to_degrees()
    }

    #[test]
    fn goes_as_measured_people_do() {
        for spares in [0, 1] {
            let (all, db) = walk(spares, 16.0, |_| (0.73, 0.0), &|_| 0.0);
            let (sk, good) = (&db.skeleton, 1 - spares);
            let leg = db.rig.legs[good];
            let all = &all[90..];
            let share = |f: &dyn Fn(&Picture) -> bool| all.iter().filter(|p| f(p)).count() as f32 / all.len() as f32;
            let foot = share(&|p| p.contact[good]);
            let tips = share(&|p| p.crutches[0].stands);
            let alone = share(&|p| p.contact[good] && !p.crutches[0].stands);
            let lands: Vec<usize> = (1..all.len()).filter(|i| all[*i].contact[good] && !all[i - 1].contact[good]).collect();
            let rounds = (lands.len() - 1) as f32;
            let round = (lands[lands.len() - 1] - lands[0]) as f32 / db.fps / rounds;
            println!("round {round:.2} s, foot {foot:.2}, tips {tips:.2}, alone {:.2} s", alone * round);
            assert!((1.60..1.85).contains(&round) && (0.70..0.78).contains(&foot) && (0.50..0.60).contains(&tips));
            assert!((0.70..0.92).contains(&(alone * round)));
            assert!(all.iter().all(|p| !p.contact[spares]));
            // Through between the tips and beyond them.
            for i in &lands {
                let p = &all[*i];
                let beyond = p.g.pos[leg.ankle].z - p.crutches[0].tip.z;
                assert!((0.15..0.75).contains(&beyond), "{beyond}");
            }
            let long = Crutches::fits(sk, &Crutches::arms(sk));
            let (mut high, mut elbows, mut knees, mut trunk) = ([f32::MAX, f32::MIN], [f32::MAX, f32::MIN], [f32::MAX, f32::MIN], [f32::MAX, f32::MIN]);
            let see = |r: &mut [f32; 2], x: f32| *r = [r[0].min(x), r[1].max(x)];
            for (i, p) in all.iter().enumerate() {
                let at = |n: &str| p.g.pos[sk.find(&[n]).unwrap()];
                see(&mut high, p.g.pos[0].y);
                see(&mut trunk, turn(at("Neck1") - at("Hips"), Vec3::Y));
                see(&mut knees, turn(p.g.pos[leg.knee] - p.g.pos[leg.hip], p.g.pos[leg.ankle] - p.g.pos[leg.knee]));
                for (k, side) in ["Left", "Right"].iter().enumerate() {
                    let [a, e, h] = ["Arm", "ForeArm", "Hand"].map(|j| at(&format!("{side}{j}")));
                    see(&mut elbows, turn(e - a, h - e));
                    let c = p.crutches[k];
                    assert!((c.grip.distance(c.tip) - long).abs() < 1e-3);
                    let palm = h + (h - e).normalize() * PALM;
                    assert!(c.grip.distance(palm) < 0.015, "a hand {} m off its grip at {i}", c.grip.distance(palm));
                    assert!(c.tip.y > -0.004, "{}", c.tip.y);
                    if i > 0 && c.stands && all[i - 1].crutches[k].stands {
                        assert!(c.tip.distance(all[i - 1].crutches[k].tip) < 0.004, "a tip slides at {i}: {}", c.tip.distance(all[i - 1].crutches[k].tip));
                    }
                }
                if i > 0 && p.contact[good] && all[i - 1].contact[good] {
                    let slid = p.g.pos[leg.toe].distance(all[i - 1].g.pos[leg.toe]);
                    assert!(slid < 0.012, "the foot slides at {i}: {slid}");
                }
                let hangs = p.g.pos[db.rig.legs[spares].toe].y;
assert!(hangs > 0.08, "{hangs}");
                if i > 1 {
                    let y = |k: usize| all[k].g.pos[0].y;
                    let jolt = (y(i) - 2.0 * y(i - 1) + y(i - 2)).abs();
                    assert!(jolt < 0.009, "the hips jolt at {i}: {jolt}");
                }
            }
            println!("hips {high:.3?}, elbows {elbows:.0?}, knee {knees:.0?}, trunk {trunk:.0?}, crutch {long:.3}");
            assert!((0.04..0.12).contains(&(high[1] - high[0])) && (5.0..14.0).contains(&(trunk[1] - trunk[0])));
            assert!(elbows[1] < 85.0 && knees[1] < 80.0);
        }
    }

    #[test]
    fn stops_on_three_points_and_turns() {
        let goes = |t: f32| if t < 3.3 { (0.55, 0.0) } else if t < 7.0 { (0.0, 0.0) } else { (0.0, ((t - 7.0) * 0.8).min(1.6)) };
        let (all, db) = walk(0, 14.0, goes, &|_| 0.0);
        for (at, yaw) in [(6.8, 0.0), (12.8, 1.6)] {
            let i = (at * db.fps) as usize;
            let (p, before) = (&all[i], &all[i - 9]);
            assert!(p.contact[1] && p.crutches.iter().all(|c| c.stands), "stands at {at}");
            let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
            for c in &p.crutches {
                assert!((0.05..0.40).contains(&(c.tip - p.pos).dot(ahead)), "{}", (c.tip - p.pos).dot(ahead));
            }
            assert!(p.g.pos[0].distance(before.g.pos[0]) < 0.02);
        }
        smooth_all(&all, db.fps, 5.0);
    }

    fn smooth_all(all: &[Picture], fps: f32, most: f32) {
        for (i, w) in all.windows(2).enumerate() {
            for (j, (a, b)) in w[0].g.pos.iter().zip(&w[1].g.pos).enumerate() {
                let v = a.distance(*b) * fps;
                assert!(v < most, "joint {j} jumps at {i}: {v} m/s");
            }
        }
    }

    #[test]
    fn up_and_down_a_kerb() {
        let ground = |p: Vec3| if (1.5..4.0).contains(&p.z) { 0.14 } else { 0.0 };
        let (all, db) = walk(1, 13.0, |_| (0.55, 0.0), &ground);
        let leg = db.rig.legs[0];
        for p in &all {
            for c in p.crutches.iter().filter(|c| c.stands) {
                assert!((c.tip.y - ground(c.tip)).abs() < 0.01, "{:?}", c.tip);
            }
            if p.contact[0] {
                let ankle = p.g.pos[leg.ankle];
                assert!(ankle.y - ground(ankle) > 0.07);
            }
        }
        smooth_all(&all, db.fps, 5.0);
    }
}
