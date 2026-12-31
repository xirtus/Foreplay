// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real people at play. Basketball ([`foreplay_motion::hoops`]) is a
//! [`Player`]: palms are where their own are, and the fingers spread over the
//! ball. Soccer, hacky sack and hockey ([`foreplay_motion::soccer`],
//! [`foreplay_motion::footbag`], [`foreplay_motion::hockey`]) move the whole
//! body, and an [`Athlete`] follows it; fingers close round the stick.

use crate::grip::{Handle, Hands, Place};
use crate::motion::bend_fingers;
use crate::mover::Mover;
use crate::together::Partner;
use crate::{Person, PoseSpec, Side};
use bevy_math::{Quat, Vec3};
use foreplay_anatomy::pose::affine_point;
use foreplay_motion::ball::{Ball, Hoop, RADIUS, Touch};
use foreplay_motion::body::BodyPose;
use foreplay_motion::cab::Driving;
use foreplay_motion::duo::{Build, Fingers};
use foreplay_motion::hockey::{Icing, Stick};
use foreplay_motion::hoops::{Hooper, Moving, Playing, Want};
use foreplay_motion::skeleton::Globals;
use foreplay_motion::ski::{Pole, Skiing};

/// Somebody who follows a game that moves the whole body.
///
/// ```no_run
/// use foreplay_motion::footbag::Circle;
/// use foreplay_people::{Person, playing::Athlete};
/// let person = Person::random(1).unwrap();
/// let mut me = Athlete::new(&person).unwrap();
/// let mut game = Circle::new(vec![(me.build().clone(), 0.9)], Default::default(), 1);
/// game.step(1.0 / 60.0);
/// let skin = person.pose(&me.pose(&game.now[0].body, game.now[0].fingers));
/// ```
pub struct Athlete {
    body: Partner,
    hands: Hands,
    held: [f32; 2],
    fingers: [[[(usize, [f32; 3]); 3]; 5]; 2],
    laid: [Option<[f32; 5]>; 2],
}

impl Athlete {
    /// `None` without leg or finger joints.
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        Some(Self { body: Partner::new(person)?, hands: Hands::new(person)?, held: [0.0; 2], fingers: [fingers(person, "L")?, fingers(person, "R")?], laid: [None; 2] })
    }

    /// For whoever moves them: a `Footballer`, a `Hacker`, a `Skater`.
    #[must_use]
    pub fn build(&self) -> &Build {
        &self.body.build
    }

    /// The pose for [`Person::pose`], in the world.
    pub fn pose(&mut self, body: &Globals, fingers: [Fingers; 2]) -> PoseSpec {
        self.body.follow(body);
        let mut spec = self.body.spec();
        for (side, f) in [Side::Left, Side::Right].into_iter().zip(fingers) {
            let c = f.curl;
            bend_fingers(&mut spec, side, [0.6 * c, c, c, c, 1.1 * c]);
        }
        spec
    }

    /// The same with the fingers laid round a big ball at `ball`: how far its skin is from there under
    /// each hand (left, right), and how far the palm is off it. Hands further off hang loose, and
    /// without a ball both do. `dt` seconds after the last time.
    pub fn pose_round(&mut self, person: &Person, body: &Globals, fingers: [Fingers; 2], ball: Option<(Vec3, [[f32; 2]; 2])>, dt: f32) -> PoseSpec {
        let (ball, hands) = ball.unwrap_or((Vec3::ZERO, [[1.0; 2]; 2]));
        self.body.follow(body);
        let mut spec = self.body.spec();
        for (k, side) in [Side::Left, Side::Right].into_iter().enumerate() {
            let [radius, off] = hands[k];
            let near = (1.5 - off / 0.04).clamp(0.0, 1.0);
            let c = fingers[k].curl;
            let mut bends = [0.6 * c, c, c, c, 1.1 * c];
            if near > 0.0 {
                let on = spread(&self.fingers[k], person, &spec, side, ball, radius + GLOVE);
                bends = std::array::from_fn(|i| bends[i] + (on[i] - bends[i]) * near);
            }
            // Fingers follow; they do not jump.
            let laid = self.laid[k].get_or_insert(bends);
            *laid = std::array::from_fn(|i| laid[i] + (1.0 - (-26.0 * dt).exp()) * (bends[i] - laid[i]));
            bend_fingers(&mut spec, side, *laid);
        }
        spec
    }

    /// The same with both hands closed round the stick.
    pub fn pose_on_ice(&mut self, now: &Icing) -> PoseSpec {
        self.body.follow(&now.body);
        let (heel, up) = (now.stick.heel(), now.stick.up);
        let build = &self.body.build;
        let handles = [0, 1].map(|k| {
            // A hand that has let go swings free.
            if now.free[k] >= 1.0 {
                return None;
            }
            let j = build.sk.find(&[["LeftHand", "RightHand"][k]])?;
            let palm = now.body.pos[j] + now.body.rot[j] * build.palms[k].at;
            // Both thumbs point down the shaft.
            Some(Handle::stick(heel + up * (palm - heel).dot(up), -up, Stick::SHAFT))
        });
        let (driver, pose) = self.body.parts();
        let wrists = |pose: &BodyPose| [0, 1].map(|k| (pose.pos[driver.hand(k)], pose.world[driver.hand(k)]));
        let was = wrists(pose);
        let grasp = self.hands.take(driver, pose, &handles, Place::At(Vec3::ZERO, Quat::IDENTITY));
        // One that is letting go, or comes back, is on its way.
        let held = wrists(pose);
        for k in (0..2).filter(|k| now.free[*k] > 0.0 && now.free[*k] < 1.0) {
            let (at, turn) = (held[k].0.lerp(was[k].0, now.free[k]), held[k].1.slerp(was[k].1, now.free[k]));
            driver.reach(k, at, turn, pose);
        }
        self.held = [0, 1].map(|k| if now.free[k] > 0.0 { 0.0 } else { held[k].0.distance(was[k].0) });
        let mut spec = self.body.spec();
        for (hold, free) in grasp.holds.iter().zip(now.free) {
            if let Some(hold) = hold {
                hold.close(&mut spec, 1.0 - free);
            }
        }
        for (side, free) in [Side::Left, Side::Right].into_iter().zip(now.free).filter(|(_, free)| *free > 0.0) {
            bend_fingers(&mut spec, side, [0.32, 0.50, 0.60, 0.66, 0.72].map(|c| c * free));
        }
        spec
    }

    /// The same with a ski pole in each hand.
    pub fn pose_on_snow(&mut self, now: &Skiing) -> PoseSpec {
        self.body.follow(&now.body);
        let build = &self.body.build;
        let handles = [0, 1].map(|k| {
            let j = build.sk.find(&[["LeftHand", "RightHand"][k]])?;
            let palm = now.body.pos[j] + now.body.rot[j] * build.palms[k].at;
            let Pole { top, tip, .. } = now.poles[k];
            let up = (top - tip).normalize_or(Vec3::Y);
            Some(Handle::stick(top + up * (palm - top).dot(up), up, foreplay_motion::ski::GRIP))
        });
        let (driver, pose) = self.body.parts();
        let before = [0, 1].map(|k| pose.pos[driver.hand(k)]);
        let grasp = self.hands.take(driver, pose, &handles, Place::At(Vec3::ZERO, Quat::IDENTITY));
        self.held = [0, 1].map(|k| pose.pos[driver.hand(k)].distance(before[k]));
        let mut spec = self.body.spec();
        grasp.close(&mut spec);
        spec
    }

    /// The same for somebody at the controls of a machine, in its axes: a hand on the wheel, one round
    /// the stick.
    pub fn pose_at_controls(&mut self, now: &Driving) -> PoseSpec {
        self.body.follow(&now.body);
        let handles = now.holds.map(|(at, thumb, radius)| Some(Handle::stick(at, thumb, radius + GLOVE)));
        let (driver, pose) = self.body.parts();
        let before = [0, 1].map(|k| pose.pos[driver.hand(k)]);
        let grasp = self.hands.take(driver, pose, &handles, Place::At(Vec3::ZERO, Quat::IDENTITY));
        self.held = [0, 1].map(|k| pose.pos[driver.hand(k)].distance(before[k]));
        let mut spec = self.body.spec();
        grasp.close(&mut spec);
        spec
    }

    /// How far each wrist had to give for the grip, metres.
    #[must_use]
    pub fn gave(&self) -> [f32; 2] {
        self.held
    }

    /// Where the skull's joint is after [`Self::pose`], and its turn from
    /// rest: for eyes, hair and hats that ride on the head.
    #[must_use]
    pub fn skull(&self) -> (Vec3, Quat) {
        self.body.skull()
    }
}

/// Somebody who plays basketball.
pub struct Player {
    pub hooper: Hooper,
    body: Partner,
    legs: Globals,
    now: Playing,
    fingers: [[[(usize, [f32; 3]); 3]; 5]; 2],
}

impl Player {
    /// `skill` from 0 to 1. `None` without leg or finger joints.
    #[must_use]
    pub fn new(person: &Person, skill: f32, seed: u32) -> Option<Self> {
        let body = Partner::new(person)?;
        Some(Self {
            hooper: Hooper::new(body.build.clone(), skill, seed),
            body,
            legs: Globals::default(),
            now: Playing::default(),
            fingers: [fingers(person, "L")?, fingers(person, "R")?],
        })
    }

    /// `dt` seconds later, at `at` with heading `yaw`: see [`Hooper::step`].
    /// `legs` walks or runs with them; it must have followed them already.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f32,
        (at, yaw, velocity): (Vec3, f32, Vec3),
        legs: Option<&Mover>,
        want: Want,
        ball: &mut Ball,
        ours: bool,
        hoop: Option<&Hoop>,
    ) -> Touch {
        let body = legs.map(|l| {
            l.carries(&self.body.build.sk, at.y, &mut self.legs);
            &self.legs
        });
        let m = Moving { at, yaw, velocity, body };
        self.hooper.step(dt, m, want, ball, ours, hoop, &mut self.now)
    }

    #[must_use]
    pub fn now(&self) -> &Playing {
        &self.now
    }

    /// Where the skull's joint is after [`Self::pose`], and its turn from
    /// rest: for eyes, hair and hats that ride on the head.
    #[must_use]
    pub fn skull(&self) -> (Vec3, Quat) {
        self.body.skull()
    }

    /// The pose for [`Person::pose`], in the world.
    ///
    /// Hands near the ball spread over it: each finger bends until it lies on
    /// it, and none goes in.
    pub fn pose(&mut self, person: &Person) -> PoseSpec {
        self.body.follow(&self.now.body);
        let mut spec = self.body.spec();
        let gaps = self.hooper.gaps();
        for (k, side) in [Side::Left, Side::Right].into_iter().enumerate() {
            let c = self.now.fingers[k].curl;
            let mut bends = [0.6 * c, c, c, c, 1.1 * c];
            let near = (1.5 - gaps[k] / 0.04).clamp(0.0, 1.0);
            if near > 0.0 {
                let on = spread(&self.fingers[k], person, &spec, side, self.now.ball, RADIUS);
                bends = std::array::from_fn(|i| bends[i] + (on[i] - bends[i]) * near);
            }
            bend_fingers(&mut spec, side, bends);
        }
        spec
    }
}

/// How far each finger bends to lie on a ball of `radius`. `bones` are its joints and tip, from the
/// thumb on.
fn spread(bones: &[[(usize, [f32; 3]); 3]; 5], person: &Person, spec: &PoseSpec, side: Side, ball: Vec3, radius: f32) -> [f32; 5] {
    let mut best = [(f32::MAX, 0.0); 5];
    for n in 0..12 {
        let bend = -0.35 + 0.1 * n as f32;
        let mut now = spec.clone();
        bend_fingers(&mut now, side, [bend; 5]);
        let Ok(mats) = person.bone_matrices(&now) else {
            return [0.2; 5];
        };
        for (finger, best) in bones.iter().zip(&mut best) {
            let mut cost = 0.0;
            for (bone, p) in finger {
                let p = Vec3::from(affine_point(&mats[*bone], *p));
                let off = p.distance(ball) - radius - FLESH;
                cost += if off < 0.0 { -5.0 * off } else { off };
            }
            if cost < best.0 {
                *best = (cost, bend);
            }
        }
    }
    best.map(|b| b.1)
}

/// The cloth of a glove.
const GLOVE: f32 = 0.003;
/// From the bones of a finger to its pad.
const FLESH: f32 = 0.009;

/// The last joints and the tip of every finger of a hand, at rest, with the
/// bones they go with.
fn fingers(person: &Person, side: &str) -> Option<[[(usize, [f32; 3]); 3]; 5]> {
    let a = &person.anatomy;
    let bone = |n: &str, f: usize| (0..a.bones().len()).find(|i| a.bone_name(*i) == Some(format!("finger_{n}_{f}.{side}").as_str()));
    let mut out = [[(0, [0.0; 3]); 3]; 5];
    for (f, out) in out.iter_mut().enumerate() {
        let (first, last) = (bone("proximal", f + 1)?, bone("distal", f + 1)?);
        let v = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
        let (root, joint) = (v(a.bones()[first].head), v(a.bones()[last].head));
        // The tip is the skin furthest along.
        let way = (joint - root).normalize_or(Vec3::X);
        let long = person.body.rest_positions.iter().zip(&person.body.bones).filter(|(_, b)| b[0] as usize == last).map(|(p, _)| (Vec3::from(*p) - joint).dot(way)).fold(0.0, f32::max);
        let tip = joint + way * (long - 0.008).max(0.0);
        *out = [(first, root.lerp(joint, 0.6).to_array()), (last, joint.to_array()), (last, tip.to_array())];
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mover::MotionLibrary;
    use foreplay_motion::hoops::Practice;
    use foreplay_motion::own::Style;

    /// On real bodies that walk by themselves the ball does not go into the
    /// hands that hold it, nor float off them, and the shots still fall.
    #[test]
    fn real_people_play() {
        let library = MotionLibrary::own(&Style::relaxed());
        let mut score = [0; 2];
        // Enough people that no lucky or unlucky dribble decides.
        let mut all = [0; 2];
        let mut worst_deep = 0.0f32;
        for n in 1..=10 {
            let person = Person::random(n).unwrap();
            let mut p = Player::new(&person, 0.9, n as u32).unwrap();
            let hoop = Hoop::new(Vec3::ZERO, 0.0);
            let mut go = Practice::new(Vec3::new(0.5, 0.0, 5.0), 3.1, n as u32);
            let mut legs = Mover::new(&library, &person, go.at.to_array(), go.yaw).unwrap();
            let mut ball = Ball::at(go.at + Vec3::new(0.0, 1.1, -0.35));
            p.hooper.give();
            let (mut deep, mut far, mut seen, mut slips) = (0.0f32, 0.0f32, 0, 0);
            for i in 0..60 * 40 {
                let dt = 1.0 / 60.0;
                let want = go.step(dt, &p.hooper, &ball, &hoop);
                legs.follow(go.at.to_array(), go.yaw, go.velocity.to_array(), dt);
                let touch = p.step(dt, (go.at, go.yaw, go.velocity), Some(&legs), want, &mut ball, true, Some(&hoop));
                score[0] += usize::from(p.now().shot);
                score[1] += usize::from(touch.contains(Touch::NET));
                if i % 11 == 0 && p.now().touches.contains(&true) {
                    let skin = person.pose(&p.pose(&person)).unwrap();
                    let gap = skin.iter().map(|q| Vec3::from(*q).distance(ball.at) - RADIUS).fold(f32::MAX, f32::min);
                    (deep, far, seen) = (deep.min(gap), far.max(gap), seen + 1);
                    slips += usize::from(!(-0.04..0.05).contains(&gap));
                }
            }
            worst_deep = worst_deep.min(deep);
            println!("{n}: {deep:.3} deep, {far:.3} off, {slips} slips in {seen} looks");
            assert!(slips * 10 <= seen && deep > -0.05 && far < 0.07, "{n}: {deep} {far} {slips}");
            all = [all[0] + slips, all[1] + seen];
        }
        println!("worst deep: {worst_deep:.3} m");
        // In fast hands now and then a finger is late.
        assert!(all[0] * 40 <= all[1], "{all:?}");
        println!("{} of {}", score[1], score[0]);
        assert!(score[1] * 10 > score[0] * 6 && score[0] > 12, "{score:?}");
    }

    /// Whatever arms and legs people have, they get the bag off the ground, it goes on, and
    /// somebody who joins them kicks it before long and can go when they like.
    #[test]
    fn the_bag_never_lies_for_long() {
        use foreplay_motion::footbag::{Circle, Hacker, Want};
        let builds: Vec<_> = (1..=8).map(|n| Athlete::new(&Person::random(n).unwrap()).unwrap().build().clone()).collect();
        let dt = 1.0 / 60.0;
        for n in 0..64 {
            let build = |k: usize| builds[(n / 8 + k) % 8].clone();
            let mut c = Circle::new((0..3).map(|k| (build(k), 0.93)).collect(), Vec3::ZERO, 6);
            for _ in 0..1 + 83 * n {
                c.step(dt);
            }
            let turn = n as f32;
            let at = Quat::from_rotation_y(turn) * Vec3::Z * (1.5 + 0.2 * (n % 12) as f32);
            let me = c.join(Hacker::new(build(3), at, turn + std::f32::consts::PI, 0.93, 7));
            let (mut first, mut quiet, mut most) = (None, 0.0f32, 0.0f32);
            for i in 0..60 * 40 {
                c.led = Some((me, Want::To(c.players[0].place().0)));
                c.step(dt);
                quiet = if c.now.iter().any(|p| p.kicked) { 0.0 } else { quiet + dt };
                most = most.max(quiet);
                if c.now[me].kicked {
                    first.get_or_insert(i as f32 * dt);
                }
            }
            assert!(first.is_some_and(|t| t < 25.0) && most < 12.0, "{n}: first kick {first:?}, {most:.1} s without one");
            c.going = Some(me);
            let waits = (0..60 * 10).take_while(|_| { c.step(dt); c.players[me].busy() }).count() as f32 * dt;
            assert!(waits < 4.5, "{n}: goes after {waits:.1} s");
        }
    }

    /// Real hands stay round the stick through carrying, passing and shooting,
    /// with next to no change to where the arms were.
    #[test]
    fn hands_stay_on_the_stick() {
        use foreplay_motion::ball::Make;
        use foreplay_motion::hockey::{Skater, Want};
        for n in [1, 2] {
            let person = Person::random(n).unwrap();
            let mut me = Athlete::new(&person).unwrap();
            let mut on = Skater::new(me.build().clone(), Vec3::ZERO, 0.0, 0.95, n as u32);
            let mut puck = Ball::of(Make::PUCK, Vec3::new(-0.2, 0.0127, 1.8));
            let mut now = Icing::default();
            let (mut gave, mut off, mut sent) = (0.0f32, 0.0f32, 0);
            for i in 0..60 * 14 {
                let to = Vec3::new(1.0, 0.6, on.place().0.z + 12.0);
                let want = match i % 280 {
                    _ if !on.has() && !on.busy() => Want::Take,
                    t if t < 160 => Want::Carry(Vec3::Z * 3.0),
                    _ if sent % 2 == 0 => Want::Shoot(to),
                    _ => Want::Slap(to),
                };
                on.step(1.0 / 60.0, want, &mut puck, true, &[], &mut now);
                if now.sent {
                    sent += 1;
                    puck = Ball::of(Make::PUCK, on.place().0 + Vec3::new(0.0, 0.0127, 2.5));
                }
                let pose = me.pose_on_ice(&now);
                if i % 7 == 0 {
                    gave = gave.max(me.gave()[0]).max(me.gave()[1]);
                    // Finger skin lies against the shaft.
                    let skin = person.pose(&pose).unwrap();
                    let d = |p: &[f32; 3]| (Vec3::from(*p) - now.stick.heel()).reject_from_normalized(now.stick.up).length();
                    let near = |x: f32| skin.iter().filter(|p| ((Vec3::from(**p) - now.stick.heel()).dot(now.stick.up) - x).abs() < 0.03).map(d).fold(f32::MAX, f32::min);
                    let size = me.build().size;

                    off = off.max(near(1.20 * size) - Stick::SHAFT);
                }
            }
            println!("{n}: wrists gave {gave:.3}, top hand {off:.3} off the shaft, {sent} sent");
            assert!(sent > 1 && gave < 0.10 && off < 0.01);
        }
    }
}
