//! How an ostrich gets about: it stands, grazes, walks, and runs as no other
//! bird does. Heights of the ground come from the game, in metres.
//!
//! What it goes by: the thigh hardly swings and stays hidden in the plumes, so
//! the hock does what a knee seems to do. The longer the stride the faster it
//! goes, and the shorter a foot is on the ground: two thirds of a double step
//! at a walk, less than a third at a run (after Rubenson and others, 2004, and
//! Jindrich and others, 2007; the numbers here are drawn through theirs by
//! eye). Trunk and head stay nearly still over the legs, and in a sharp turn
//! it leans in and opens its wings.

use super::body::{BENDS, LEGS, NAPE, SKULL, TRUNK, joints};
use super::{BROW, LEG};
use crate::coat::smooth;
use crate::seabird_life::{ahead, leg, soft, turned};
use crate::shape::luck;
use crate::wing::level;
use crate::{Effort, Pose};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// Metres a second at a walk, and the best it can.
pub const WALK: f32 = 1.3;
pub const FASTEST: f32 = 16.0;
/// Its feet from the middle at a stand.
const WIDTH: f32 = 0.105;

/// What one is after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wish {
    /// To stand there with its head up, and look about.
    Stand,
    /// To peck at the ground before it.
    Graze,
    /// To that place, so many metres a second.
    Go { to: Vec3, pace: f32 },
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// On the ground under the joint over the toes.
    at: Vec3,
    /// Where it left the ground last.
    from: Vec3,
    /// Where it is about to come down.
    goal: Vec3,
    down: bool,
}

/// One ostrich.
#[derive(Clone, Debug)]
pub struct Strider {
    pub wish: Wish,
    /// On the ground between its hips.
    pub at: Vec3,
    pub yaw: f32,
    pub speed: f32,
    /// Where in a double step it is, 0..1; its left foot lands at 0.
    pub phase: f32,
    /// How far its bill is down to the ground, 0..1.
    pub graze: f32,
    /// Its head: round to its left, and down.
    pub look: Vec2,
    /// What it eyes.
    pub mark: Option<Vec3>,
    /// How far it opens its wings.
    pub spread: f32,
    push: f32,
    turning: f32,
    /// How fast its bill goes down.
    dipping: f32,
    bank: f32,
    slope: f32,
    go: f32,
    feet: [Foot; 2],
    time: f32,
    until: f32,
    want: Vec2,
    turns: u32,
    own: f32,
    rest: Vec<Vec3>,
    /// How far its neck has to bend for the bill to touch flat ground.
    dip: f32,
}

/// How long a double step is at that speed, in metres.
fn stride(speed: f32) -> f32 {
    1.25 * speed.max(0.35).powf(0.50)
}

/// How much of a double step one foot is on the ground.
fn duty(speed: f32) -> f32 {
    level(
        &[
            [0.4, 0.70],
            [1.3, 0.63],
            [2.6, 0.50],
            [5.0, 0.38],
            [10.0, 0.25],
            [16.0, 0.22],
        ],
        speed,
    )
}

impl Strider {
    /// One that stands there: `at` is on the ground between its feet, and
    /// `own` sets it apart from the others, 0..1.
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, own: f32) -> Self {
        let mut one = Self {
            wish: Wish::Stand,
            at,
            yaw,
            speed: 0.0,
            phase: 0.0,
            graze: 0.0,
            look: Vec2::ZERO,
            mark: None,
            spread: 0.0,
            push: 0.0,
            turning: 0.0,
            dipping: 0.0,
            bank: 0.0,
            slope: 0.0,
            go: 0.0,
            feet: [Foot {
                at,
                from: at,
                goal: at,
                down: true,
            }; 2],
            time: own * 37.0,
            until: 0.0,
            want: Vec2::ZERO,
            turns: (own * 977.0) as u32,
            own,
            rest: joints().into_iter().map(|p| p * 0.001).collect(),
            dip: 1.0,
        };
        for i in 0..2 {
            one.feet[i].at = one.home(i);
            one.feet[i].from = one.feet[i].at;
        }
        // Far enough down, but not into the ground.
        let (mut low, mut high) = (0.4, 1.3);
        for _ in 0..24 {
            one.dip = 0.5 * (low + high);
            let mut try_ = one.clone();
            try_.graze = 1.0;
            if try_.bill().y > at.y + 0.004 {
                low = one.dip;
            } else {
                high = one.dip;
            }
        }
        one
    }

    /// Under its hip, a little ahead.
    fn home(&self, i: usize) -> Vec3 {
        let s = if i == 0 { 1.0 } else { -1.0 };
        let ankle = LEG[3] * 0.001 - vec3(0.0, 0.0, LEG[0].z * 0.001);
        // Feet come nearly into one line at speed.
        let wide = WIDTH * (1.0 - 0.72 * smooth(0.8, 6.0, self.speed));
        let stagger = if i == 0 { 0.05 } else { -0.05 } * (1.0 - self.go);
        self.at + Quat::from_rotation_y(self.yaw) * vec3(s * wide, 0.0, ankle.z + stagger)
    }

    /// The tip of its bill in the world.
    #[must_use]
    pub fn bill(&self) -> Vec3 {
        let (turn, at) = self.pose().joints[SKULL];
        let tip = (BROW + vec3(0.0, -23.0, 127.0)) * 0.001;
        at + turn * (tip - self.rest[SKULL])
    }

    /// Whether a foot is on the ground, its left one first.
    #[must_use]
    pub fn stands(&self) -> [bool; 2] {
        self.feet.map(|f| f.down)
    }

    pub fn step(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32) {
        self.time += dt;
        let mut pace = 0.0;
        let mut turn = 0.0;
        if let Wish::Go { to, pace: want } = self.wish {
            let off = (to - self.at).with_y(0.0);
            let far = off.length();
            if far > 0.15 {
                turn = turned(self.yaw, off.x.atan2(off.z));
                // Slower for a sharp turn, and before it gets there.
                let calm = 1.0 - 0.75 * smooth(0.5, 1.8, turn.abs());
                pace = (want.min(FASTEST) * calm).min((2.0 * 2.2 * (far - 0.1)).sqrt());
            }
        }
        // Its head comes up before it goes.
        let up = 1.0 - smooth(0.05, 0.5, self.graze);
        pace *= up;
        // It gathers speed, and does not leap into it.
        let push = (8.0 * (pace - self.speed)).clamp(-5.0, 2.6);
        self.push += (push - self.push) * soft(10.0, dt);
        self.speed = (self.speed + self.push * dt).max(0.0);
        let most = 2.2 / (1.0 + 0.32 * self.speed);
        let want = if pace > 0.0 || turn.abs() > 0.3 {
            (turn * 2.4).clamp(-most, most) * up
        } else {
            0.0
        };
        self.turning += (want - self.turning) * soft(5.0, dt);
        self.yaw += self.turning * dt;
        let lean = (self.speed * self.turning / 9.81).atan();
        self.bank += (0.8 * lean - self.bank) * soft(4.0, dt);
        let show = smooth(0.12, 0.45, lean.abs());
        self.spread += (show - self.spread) * soft(3.0, dt);
        self.at += ahead(self.yaw) * self.speed * dt;
        let steps = self.feet.iter().any(|f| !f.down) || self.astray();
        let go =
            smooth(0.0, 0.8, self.speed + 0.6 * self.turning.abs()).max(0.5 * f32::from(steps));
        self.go += (go - self.go) * soft(6.0, dt);
        self.at.y += (ground(self.at) - self.at.y) * soft(9.0, dt);
        let e = 0.5;
        let rise = ground(self.at + ahead(self.yaw) * e) - ground(self.at - ahead(self.yaw) * e);
        self.slope += (rise.atan2(2.0 * e).clamp(-0.4, 0.4) - self.slope) * soft(4.0, dt);

        self.walk(dt, &ground);

        let down = f32::from(self.wish == Wish::Graze && self.speed < 0.05);
        // Eased at both ends, as a neck is heavy.
        self.dipping += ((down - self.graze) * 9.0 - 6.0 * self.dipping) * dt;
        self.graze += self.dipping * dt;
        self.gaze(dt);
    }

    /// Whether a foot is not where it stands well.
    fn astray(&self) -> bool {
        (0..2).any(|i| (self.feet[i].at - self.home(i)).with_y(0.0).length() > 0.09)
    }

    fn walk(&mut self, dt: f32, ground: &impl Fn(Vec3) -> f32) {
        let brisk = self.speed.max(0.45 * self.turning.abs());
        let (long, duty) = (stride(brisk), duty(brisk));
        let lifted = self.feet.iter().any(|f| !f.down);
        let rate = if brisk > 0.06 {
            brisk.max(0.35) / long
        } else if lifted || self.astray() {
            // Sets its feet right before it stands.
            0.55
        } else {
            return;
        };
        self.phase = (self.phase + rate * dt).fract();
        for i in 0..2 {
            let t = (self.phase + 0.5 * i as f32).fract();
            if t < duty {
                if !self.feet[i].down {
                    let at = &mut self.feet[i].at;
                    at.y = ground(*at);
                    self.feet[i].down = true;
                }
                continue;
            }
            let lifts = self.feet[i].down;
            if lifts {
                self.feet[i].down = false;
                self.feet[i].from = self.feet[i].at;
            }
            let s = (t - duty) / (1.0 - duty);
            // It comes down where the hip will be in the middle of its stand.
            let left =
                (1.0 - t) / rate + (0.46 - 0.05 * smooth(2.0, 9.0, self.speed)) * duty / rate;
            let yaw = self.yaw + 0.5 * self.turning * left;
            let round = Quat::from_rotation_y(self.turning * left);
            let to = self.at + round * (self.home(i) - self.at) + ahead(yaw) * (self.speed * left);
            // The later in the swing, the less it changes its mind.
            let mind = if lifts {
                1.0
            } else {
                soft(40.0 * (1.0 - s).powi(2), dt)
            };
            let goal = &mut self.feet[i].goal;
            *goal += (to - *goal) * mind;
            let p = self.feet[i]
                .from
                .lerp(self.feet[i].goal, smooth(0.0, 1.0, s));
            let from = self.feet[i].from;
            let off = (from.y - ground(from)) * (1.0 - smooth(0.0, 1.0, s));
            self.feet[i].at = p.with_y(ground(p) + off);
        }
    }

    fn gaze(&mut self, dt: f32) {
        self.until -= dt;
        if self.until < 0.0 {
            self.turns += 1;
            let k = |o: f32| luck(self.turns as f32, o + self.own * 9.0);
            self.until = 0.8 + 3.5 * k(1.0);
            self.want = vec2(1.7 * (k(2.0) - 0.5), 0.35 * (k(3.0) - 0.45));
        }
        let mut want = self.want * (1.0 - 0.7 * self.go);
        if let Some(mark) = self.mark {
            let eye = self.at + Vec3::Y * 1.9;
            let d = Quat::from_rotation_y(-self.yaw) * (mark - eye);
            let far = vec2(d.x, d.z).length().max(0.2);
            want = vec2(
                d.x.atan2(d.z).clamp(-2.2, 2.2),
                (-d.y).atan2(far).clamp(-0.7, 1.0),
            );
        }
        want *= 1.0 - smooth(0.1, 0.6, self.graze);
        self.look += (want - self.look) * soft(6.0, dt);
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let rest = &self.rest;
        let beat = self.phase * TAU;
        let brisk = self.speed.max(0.45 * self.turning.abs());
        let duty = duty(brisk);
        let run = smooth(2.0, 5.5, self.speed) * self.go;
        let walk = self.go * (1.0 - run);
        // Highest over the standing leg at a walk, lowest at a run.
        let mid = beat - PI * duty;
        let heave = 0.018 * walk * (2.0 * mid).cos() - 0.030 * run * (2.0 * mid).cos();
        let sway = 0.022 * walk * mid.cos();
        let low = 0.012 * walk + 0.105 * run + 0.13 * self.graze;
        let round = Quat::from_rotation_y(self.yaw);
        let breath = 0.005 * (self.time * 1.4).sin();
        let dip = self.graze * self.dip;
        let trunk = round
            * Quat::from_rotation_z(-self.bank - 0.030 * walk * mid.cos())
            * Quat::from_rotation_x(
                -0.7 * self.slope
                    + 0.05 * run
                    + 0.50 * dip
                    + breath
                    + 0.02 * walk * (2.0 * mid).sin(),
            )
            * Quat::from_rotation_y(0.05 * self.go * beat.sin());
        let hip = self.at + round * vec3(sway, rest[TRUNK].y - low + heave, 0.0);
        let mut all = vec![(Quat::IDENTITY, Vec3::ZERO); rest.len()];
        all[TRUNK] = (trunk, hip);
        let on_trunk = |k: usize| hip + trunk * (rest[k] - rest[TRUNK]);
        let tail = trunk
            * Quat::from_rotation_x(0.35 * run - 0.10 * walk * (2.0 * mid).cos())
            * Quat::from_rotation_y(0.10 * self.go * beat.sin());
        all[1] = (tail, on_trunk(1));

        // The neck takes up what the trunk does, so that the head stays still.
        let level_ = round * Quat::from_rotation_z(-0.35 * self.bank);
        let bow = [1.25, 0.75, 0.42, 0.22, 0.10];
        let mut from = hip;
        let mut last = TRUNK;
        let mut turn = trunk;
        for (k, _) in BENDS.iter().enumerate() {
            let u = (k + 1) as f32 / 6.0;
            let bends: f32 = bow[..=k].iter().sum::<f32>() * dip;
            // Upright at a stand, reaching ahead at a run, a wave at a walk.
            let reach = 0.10 * run * (1.0 - u) + 0.05 * walk * (2.0 * mid + 1.6 * u).sin();
            let look = Quat::from_rotation_y(self.look.x * u * 0.55);
            let next = trunk.slerp(level_, u)
                * look
                * Quat::from_rotation_x(bends + reach + 0.10 * self.look.y * u);
            let i = NAPE + k;
            let at = from + turn * (rest[i] - rest[last]);
            all[i] = (next, at);
            (from, last, turn) = (at, i, next);
        }
        let nod =
            Quat::from_rotation_y(self.look.x) * Quat::from_rotation_x(self.look.y + 1.35 * dip);
        all[SKULL] = (level_ * nod, from + turn * (rest[SKULL] - rest[last]));

        for i in 0..2 {
            let s = if i == 0 { 1.0 } else { -1.0 };
            let k = LEGS[i];
            let t = (self.phase + 0.5 * i as f32).fract();
            let foot = &self.feet[i];
            // How its foot rolls off, folds on the way, and comes down.
            let lift = smooth(0.0, 0.6, self.go);
            let (roll, up, curl) = if t < duty {
                let u = t / duty;
                (0.95 * smooth(0.55, 1.0, u), 0.0, 0.0)
            } else {
                let u = (t - duty) / (1.0 - duty);
                // All of it begins and ends without a jerk.
                let hump = |x: f32| (PI * x).sin().powi(2);
                let air = hump(u.powf(0.85));
                (
                    0.95 + (0.35 + 0.25 * run) * hump(u) - 0.95 * smooth(0.15, 1.0, u),
                    (0.15 + 0.17 * run) * air,
                    air,
                )
            };
            let strong = 0.45 + 0.55 * smooth(0.5, 2.5, self.speed);
            let roll = roll * lift * strong;
            let up = up * lift * (0.6 + 0.4 * strong);
            let flat = Quat::from_rotation_y(self.yaw);
            let sole = flat * Quat::from_rotation_x(roll);
            // It rolls over the ball of its toes.
            let ankle = rest[k + 3] - vec3(rest[k + 3].x, 0.0, rest[k + 3].z);
            let ball = rest[k + 4] - vec3(rest[k + 3].x, 0.0, rest[k + 3].z);
            let ball_at = foot.at + flat * ball + Vec3::Y * up;
            let ankle_at = ball_at + sole * (ankle - ball);
            // The thigh goes along a little, more the longer the stride.
            let hip_at = on_trunk(k);
            let off = (round.inverse() * (ankle_at - hip_at)).z;
            let swing = (0.20 + 0.62 * (1.3 * (0.0 - off)).tanh()) * self.go;
            let thigh = trunk * Quat::from_rotation_x(swing);
            let knee_at = hip_at + thigh * (rest[k + 1] - rest[k]);
            all[k] = (thigh, hip_at);
            let bones = [rest[k + 1], rest[k + 2], rest[k + 3]];
            // Before the leg is quite straight the knee gives, softly.
            let whole = bones[0].distance(bones[1]) + bones[1].distance(bones[2]);
            let to = ankle_at - knee_at;
            let soft = 0.040 * whole;
            let give = soft * (1.0 + ((to.length() - 0.950 * whole) / soft).exp()).ln();
            let knee_at = knee_at + to.normalize_or(Vec3::NEG_Y) * give;
            let back = (round, vec3(0.10 * s, 0.0, -1.0));
            let [drum, shank] = leg(bones, knee_at, ankle_at, back);
            all[k + 1] = drum;
            all[k + 2] = shank;
            all[k + 3] = (sole, ankle_at);
            // The toes stay flat while the heel comes up, and curl in the air.
            let toes =
                flat * Quat::from_rotation_x(roll * smooth(0.0, 0.5, curl) + 0.45 * curl * lift);
            all[k + 4] = (toes, ball_at);
        }
        let shake = 0.05 * run * (2.0 * beat).sin();
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let k = super::body::WINGS + i;
            // The one on the outer side opens further.
            let open = self.spread * (0.75 + 0.35 * s * self.bank.signum()) + 0.10 * run + shake;
            let turn =
                Quat::from_rotation_z(s * 0.95 * open) * Quat::from_rotation_y(-s * 0.55 * open);
            all[k] = (trunk * turn, on_trunk(k));
        }
        Pose {
            joints: all,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn hills(p: Vec3) -> f32 {
        0.12 * (0.35 * p.x).sin() + 0.10 * (0.28 * p.z).cos()
    }

    /// A walk, a run with a turn, a stop, and a meal.
    fn day(dt: f32) -> Vec<Strider> {
        let mut one = Strider::new(vec3(0.0, hills(Vec3::ZERO), 0.0), 0.0, 0.4);
        let mut all = vec![one.clone()];
        for (wish, long) in [
            (Wish::Stand, 1.0),
            (
                Wish::Go {
                    to: vec3(0.0, 0.0, 8.0),
                    pace: WALK,
                },
                6.0,
            ),
            (
                Wish::Go {
                    to: vec3(20.0, 0.0, 90.0),
                    pace: 12.0,
                },
                8.0,
            ),
            (
                Wish::Go {
                    to: vec3(90.0, 0.0, 60.0),
                    pace: 12.0,
                },
                12.0,
            ),
            (Wish::Graze, 4.0),
            (Wish::Stand, 3.0),
        ] {
            one.wish = wish;
            for _ in 0..(long / dt) as usize {
                one.step(dt, hills);
                all.push(one.clone());
            }
        }
        all
    }

    #[test]
    fn a_foot_on_the_ground_stays_there() {
        for w in day(DT).windows(2) {
            for i in 0..2 {
                if w[0].feet[i].down && w[1].feet[i].down {
                    assert!(w[0].feet[i].at.distance(w[1].feet[i].at) < 1e-4);
                }
            }
        }
    }

    /// Looked at eight times as often as a game draws it: what goes smoothly
    /// hardly changes its speed in so short a time, and a jump does.
    #[test]
    fn nothing_jumps_or_shakes() {
        let dt = DT / 8.0;
        let all = day(dt);
        let poses: Vec<Pose> = all.iter().map(Strider::pose).collect();
        for k in 0..poses[0].joints.len() {
            let at = |i: usize| poses[i].joints[k].1 - all[i].at;
            for i in 1..poses.len() - 1 {
                let kick = (at(i + 1) - 2.0 * at(i) + at(i - 1)).length() / dt;
                let speed = all[i].speed;
                assert!(
                    kick < 0.60 + 0.07 * speed,
                    "joint {k} jerks by {kick} m/s at {:.2} s, {speed:.1} m/s, phase {:.2}",
                    i as f32 * dt,
                    all[i].phase
                );
                let turn = poses[i].joints[k].0.angle_between(poses[i + 1].joints[k].0);
                assert!(
                    turn < 0.16,
                    "joint {k} spins {turn} at {:.2} s",
                    i as f32 * dt
                );
            }
        }
    }

    #[test]
    fn its_hock_bends_backwards_and_its_foot_is_on_its_leg() {
        for one in day(DT) {
            let pose = one.pose();
            let to = |p: Vec3| Quat::from_rotation_y(-one.yaw) * (p - one.at);
            for k in LEGS {
                let [knee, hock, ankle] = [1, 2, 3].map(|i| to(pose.joints[k + i].1));
                let line = knee.lerp(ankle, (knee.y - hock.y) / (knee.y - ankle.y).max(0.05));
                assert!(
                    hock.z < line.z + 0.03,
                    "{hock} {line} at {:.1} m/s",
                    one.speed
                );
                let (turn, at) = pose.joints[k + 2];
                let end = to(at + turn * (one.rest[k + 3] - one.rest[k + 2]));
                assert!(end.distance(ankle) < 0.01, "{end} {ankle}");
            }
        }
    }

    #[test]
    fn it_gets_there_and_eats() {
        let all = day(DT);
        let top = all.iter().map(|o| o.speed).fold(0.0, f32::max);
        assert!(top > 10.0, "{top}");
        let last = all.last().unwrap();
        let off = (last.at - vec3(90.0, 0.0, 60.0)).with_y(0.0).length();
        assert!(off < 0.4, "{off}");
        assert!(last.feet.iter().all(|f| f.down));
        let low = all
            .iter()
            .map(|o| o.bill().y - hills(o.bill()))
            .fold(f32::MAX, f32::min);
        assert!((-0.05..0.06).contains(&low), "{low}");
    }
}
