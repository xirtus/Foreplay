//! Four-legged ones that swim with the whole body: the wave of a fish runs down
//! the bones of the walker, and the legs lie back along the body, as salamanders
//! hold them.

use crate::coat::smooth;
use crate::gait::{Effort, Intent, Pose, Walker};
use crate::plan::{Bone, Leg, Plan, bone};
use crate::swim::{Stroke, Swimmer};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};
use foreplay_motion::animal::water::Way;

/// One in the water. It moves the bones of its [`Plan`], so the skin that walks
/// swims too.
#[derive(Clone, Debug)]
pub struct Eft {
    bones: Vec<Bone>,
    legs: [Leg; 4],
    /// Which piece of the swimming spine each bone of the trunk and tail goes with.
    on: Vec<Option<usize>>,
    pub swimmer: Swimmer,
    /// In metres, from snout to tail tip.
    pub long: f32,
    /// 0 with its legs down, 1 with them back along the body.
    tuck: f32,
    /// The pose it came from, and how much of that is left.
    from: Option<(Pose, f32)>,
}

impl Eft {
    /// `at` is where its hips are when it stands: the place of a walker.
    #[must_use]
    pub fn new(plan: &Plan, way: &'static Way, at: Vec3, yaw: f32) -> Self {
        let b = &plan.bones;
        let mut spine: Vec<usize> = [bone::HEAD, bone::NAPE, bone::NECK, bone::CHEST, bone::LOIN, bone::PELVIS, bone::TAIL].into_iter().chain(plan.tail_bones()).collect();
        let front = |k: usize| if b[k].head.z > b[k].tail.z { b[k].head } else { b[k].tail };
        spine.sort_by(|&p, &q| front(q).z.total_cmp(&front(p).z));
        let snout = front(spine[0]);
        let end = spine.iter().map(|&k| b[k].head.z.min(b[k].tail.z)).fold(f32::MAX, f32::min);
        let long = snout.z - end;
        let mut on = vec![None; b.len()];
        let mut rest: Vec<Vec3> = vec![];
        for &k in &spine {
            // Bones that start at one place go together.
            if rest.last().is_none_or(|r| r.z - front(k).z > 0.02 * long) {
                rest.push(front(k));
            }
            on[k] = Some(rest.len() - 1);
        }
        // The first piece turns about the middle of the head.
        rest[0] = snout.lerp(rest[1], 0.5);
        let joints: Vec<f32> = rest.iter().map(|r| (snout.z - r.z) / long).collect();
        let first = rest[0];
        rest.extend([first; 2]);
        let stroke = Stroke { fast: 3.0 * long, slow: long, rate: 8.0, sweep: 0.9, lag: 0.8, row: 0.0, turn: 2.5, rises: false };
        let swimmer = Swimmer::new(stroke, rest, at + Quat::from_rotation_y(yaw) * first, yaw, 0.0).by(way, long, &joints);
        Self { bones: b.clone(), legs: plan.legs, on, swimmer, long, tuck: 0.0, from: None }
    }

    /// It goes on out of this pose, that of the walker it was.
    #[must_use]
    pub fn out_of(mut self, pose: Pose) -> Self {
        self.from = Some((pose, 1.0));
        self
    }

    /// Where a walker would be that has its hips there.
    #[must_use]
    pub fn hips(&self) -> Vec3 {
        self.swimmer.at - Quat::from_rotation_y(self.swimmer.yaw) * self.swimmer.rest[0]
    }

    /// On by `dt` seconds towards `place`, in a hurry or not.
    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.swimmer.step(dt, place, hurry);
        let back = smooth(0.1, 0.6, self.swimmer.speed / self.long);
        self.tuck += (back - self.tuck) * (1.0 - (-7.0 * dt).exp());
        if let Some((_, left)) = &mut self.from {
            *left -= dt / 0.4;
            if *left <= 0.0 {
                self.from = None;
            }
        }
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let wave = self.swimmer.pose().joints;
        let mut joints = vec![(Quat::IDENTITY, Vec3::ZERO); self.bones.len()];
        let mut done = vec![false; self.bones.len()];
        let with = |(turn, at): (Quat, Vec3), from: Vec3, p: Vec3| (turn, at + turn * (p - from));
        for (id, on) in self.on.iter().enumerate() {
            if let Some(k) = *on {
                joints[id] = with(wave[k], self.swimmer.rest[k], self.bones[id].head);
                done[id] = true;
            }
        }
        // What is left hangs on the bone it grows from.
        for id in 0..self.bones.len() {
            if let (false, Some(p)) = (done[id], self.bones[id].parent) {
                joints[id] = with(joints[p], self.bones[p].head, self.bones[id].head);
            }
        }
        // The water lays its gills back.
        for (id, side) in [(bone::EAR_L, 1.0f32), (bone::EAR_R, -1.0)] {
            let beat = 0.05 * (self.swimmer.time * 2.1 + side).sin();
            joints[id].0 *= Quat::from_rotation_y(side * (0.26 * (self.swimmer.speed / self.long).min(1.3) + beat));
        }
        for leg in &self.legs {
            let trunk = joints[leg.upper].0;
            let mut at = joints[leg.upper].1;
            for (k, id) in [leg.upper, leg.lower, leg.cannon, leg.foot].into_iter().enumerate() {
                let turn = trunk * self.laid(id, k);
                joints[id] = (turn, at);
                at += turn * (self.bones[id].tail - self.bones[id].head);
            }
        }
        if let Some((was, left)) = &self.from {
            let part = smooth(0.0, 1.0, *left);
            for (now, was) in joints.iter_mut().zip(&was.joints) {
                *now = (now.0.slerp(was.0, part), now.1.lerp(was.1, part));
            }
        }
        Pose { joints, stream: Vec3::ZERO, effort: Effort::default() }
    }

    /// How a bone of a leg turns against the trunk: out and round to the back, piece
    /// `k` from the top.
    fn laid(&self, id: usize, k: usize) -> Quat {
        let rest = (self.bones[id].tail - self.bones[id].head).normalize_or(Vec3::NEG_Z);
        let side = self.bones[id].head.x.signum();
        let back = [vec3(0.34 * side, -0.12, -1.0), vec3(0.10 * side, 0.02, -1.0), vec3(0.06 * side, 0.0, -1.0), vec3(0.10 * side, 0.0, -1.0)][k].normalize();
        // Round by the side it is on, never through the body.
        let round = |v: Vec3| (side * v.x).atan2(v.z);
        let (from, to) = (round(rest), round(back));
        let (low, high) = (rest.y.asin(), back.y.asin());
        let angle = from + (to - from) * self.tuck;
        let up = low + (high - low) * self.tuck;
        let now = vec3(side * angle.sin() * up.cos(), up.sin(), angle.cos() * up.cos());
        let turned = Quat::from_rotation_y(side * (angle - from));
        Quat::from_rotation_arc(turned * rest, now) * turned
    }
}

/// One that walks on the bottom and swims above it, and goes from one to the other
/// by itself.
#[derive(Clone, Debug)]
pub struct Newt {
    plan: Plan,
    way: &'static Way,
    walker: Walker,
    eft: Option<Eft>,
    /// The pose it had in the water as it came down, and how much is left of that.
    from: Option<(Pose, f32)>,
}

impl Newt {
    /// `None` for a plan that does not swim.
    #[must_use]
    pub fn new(plan: &Plan, at: Vec3, yaw: f32) -> Option<Self> {
        let way = super::called(plan.name)?.water()?;
        Some(Self { plan: plan.clone(), way, walker: Walker::new(plan, at, yaw), eft: None, from: None })
    }

    /// Where its hips are, on the ground or above it.
    #[must_use]
    pub fn at(&self) -> Vec3 {
        self.eft.as_ref().map_or(self.walker.at, Eft::hips)
    }

    #[must_use]
    pub fn yaw(&self) -> f32 {
        self.eft.as_ref().map_or(self.walker.yaw, |e| e.swimmer.yaw)
    }

    #[must_use]
    pub fn swims(&self) -> bool {
        self.eft.is_some()
    }

    /// On by `dt` seconds towards `place`, in a hurry or not. `sea` is how high the
    /// water stands. It walks to a place near by on the bottom; it swims to one
    /// above it, to one far off, and in haste, wherever the water covers it.
    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool, ground: impl Fn(Vec2) -> f32, sea: impl Fn(Vec2) -> f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let place = if place.is_finite() { place } else { self.at() };
        if let Some((_, left)) = &mut self.from {
            *left -= dt / 0.5;
            if *left <= 0.0 {
                self.from = None;
            }
        }
        let floor = |p: Vec3| ground(vec2(p.x, p.z));
        let covers = |p: Vec3, much: f32| sea(vec2(p.x, p.z)) - floor(p) > much;
        let tall = 1.6 * self.plan.hip;
        let at = self.at();
        let off = place - at;
        let far = off.with_y(0.0).length();
        if let Some(eft) = &mut self.eft {
            let long = eft.long;
            // Never through the bottom, nor out of the water.
            let bottom = floor(at);
            let top = (sea(vec2(at.x, at.z)) - tall).max(bottom);
            let lands = place.y < floor(place) + 0.3 * long && far < 1.5 * long || !covers(at, 1.2 * tall);
            let high = if lands { bottom } else { place.y.max(floor(place) + 0.35 * long).max(bottom + 0.25 * long) };
            let to = vec3(place.x, high.min(top), place.z) + Vec3::Y * eft.swimmer.rest[0].y;
            // It comes off the bottom level, and points its nose up once its tail is clear.
            let clear = (at.y - bottom).max(0.0) / long;
            let steep = far.max(0.3 * long) * (0.05 + 1.2 * clear);
            let to = to.with_y(to.y.min(eft.swimmer.at.y + if clear < 0.6 { steep } else { f32::MAX }));
            eft.step(dt, to, hurry && !lands);
            if !lands {
                let gone = eft.from.as_ref().map_or(1.0, |f| 1.0 - f.1);
                eft.swimmer.at.y += 0.5 * long * gone * (1.0 - clear / 0.35).max(0.0) * dt;
            }
            // Its feet and its ends clear a slope as well as its middle does.
            let now = eft.hips();
            let ahead = Quat::from_rotation_y(eft.swimmer.yaw) * Vec3::Z * long;
            let least = [-0.3f32, 0.0, 0.3].map(|k| floor(now + ahead * k)).into_iter().fold(f32::MIN, f32::max);
            if now.y < least {
                eft.swimmer.at.y += (least - now.y).min(0.2 * dt);
            }
            let least = floor(now);
            if lands && now.y - least < 0.08 * long {
                let speed = eft.swimmer.speed;
                let pose = eft.pose();
                self.walker = Walker::new(&self.plan, now.with_y(least), eft.swimmer.yaw);
                self.walker.speed = speed.min(0.5 * self.plan.top());
                self.eft = None;
                self.from = Some((pose, 1.0));
            }
            return;
        }
        let long = self.plan.bones[bone::HEAD].tail.z - self.plan.tail_bones().last().map_or(0.0, |k| self.plan.bones[k].tail.z);
        let above = place.y - floor(place) > 0.5 * long;
        if covers(at, 1.5 * tall) && self.from.is_none() && (far > 4.0 * long || above || hurry && far > 1.5 * long) {
            let pose = self.pose();
            self.eft = Some(Eft::new(&self.plan, self.way, self.walker.at, self.walker.yaw).out_of(pose));
            return;
        }
        let miss = (off.x.atan2(off.z) - self.walker.yaw + PI).rem_euclid(TAU) - PI;
        let goes = smooth(0.15 * long, 0.5 * long, far);
        let speed = goes * (0.4 + 0.6 * miss.cos().max(0.0)) * 0.30 * long;
        let turn = (1.5 * miss).clamp(-0.35, 0.35) * goes;
        self.walker.step(dt, &Intent { turn, ..Intent::go(speed) }, ground);
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        if let Some(eft) = &self.eft {
            return eft.pose();
        }
        let mut pose = self.walker.pose();
        if let Some((was, left)) = &self.from {
            let part = smooth(0.0, 1.0, *left);
            for (now, was) in pose.joints.iter_mut().zip(&was.joints) {
                *now = (now.0.slerp(was.0, part), now.1.lerp(was.1, part));
            }
        }
        pose
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::animal::water;

    #[test]
    fn it_walks_near_and_swims_far_without_a_jolt() {
        let plan = Plan::axolotl(3);
        assert!(Newt::new(&Plan::toad(3), Vec3::ZERO, 0.0).is_none());
        // A bottom that is not flat, half a metre down.
        let ground = |p: Vec2| -0.5 + 0.03 * (3.0 * p.x).sin() * (2.0 * p.y).cos();
        let on = |x: f32, z: f32| vec3(x, ground(vec2(x, z)), z);
        let mut one = Newt::new(&plan, on(0.0, 0.0), 0.0).expect("it swims");
        // A walker finds its feet on a slope in its first step.
        for _ in 0..200 {
            one.step(0.004, on(0.0, 0.0), false, ground, |_| 0.0);
        }
        let mut last = one.pose();
        // Near by, far off, above the bottom, and back down.
        let trips = [(on(0.05, 0.25), false, false), (on(0.4, 2.5), false, true), (vec3(1.0, -0.2, 1.0), false, true), (on(0.0, 0.0), true, true)];
        for (n, (place, hurry, wet)) in trips.into_iter().enumerate() {
            let mut swam = false;
            for i in 0..6000 {
                one.step(0.004, place, hurry, ground, |_| 0.0);
                swam |= one.swims();
                let pose = one.pose();
                for (k, (a, b)) in pose.joints.iter().zip(&last.joints).enumerate() {
                    assert!(a.1.distance(b.1) < 0.012, "trip {n}: bone {k} jumps {} m at step {i}", a.1.distance(b.1));
                    assert!(a.0.angle_between(b.0) < 0.35, "trip {n}: bone {k} turns {} at step {i}", a.0.angle_between(b.0));
                    assert!(a.1.y < 0.0 && a.1.y > ground(vec2(a.1.x, a.1.z)) - 0.02, "trip {n}: bone {k} at {} in step {i}", a.1);
                }
                last = pose;
            }
            assert_eq!(swam, wet, "trip {n}");
            assert_eq!(one.swims(), n == 2, "trip {n} ends at {}", one.at());
            assert!(one.at().distance(place) < 0.35, "trip {n}: at {} and not {place}", one.at());
        }
    }

    /// The weights of the gills are one together, or they tear.
    #[test]
    fn its_gills_go_with_it_whole() {
        let body = Plan::axolotl(3).grow(0.0009);
        let mut on_gills = 0;
        for v in &body.vertices {
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3, "{:?} at {}", v.weights, v.pos);
            on_gills += usize::from(v.bones.iter().zip(v.weights).any(|(&b, w)| w > 0.9 && [bone::EAR_L, bone::EAR_R].contains(&usize::from(b))));
        }
        assert!(on_gills > 5000, "{on_gills}");
    }

    #[test]
    fn an_axolotl_swims_as_measured() {
        let plan = Plan::axolotl(3);
        let start = crate::gait::Walker::new(&plan, Vec3::Y, 0.4).pose();
        let mut one = Eft::new(&plan, &water::AXOLOTL, Vec3::Y, 0.4).out_of(start.clone());
        // It does not jump as it sets off, nor on its way.
        let mut last = start;
        let to = vec3(30.0, 1.0, 60.0);
        let (mut wide, mut beats, mut was) = (0.0f32, 0, 0.0f32);
        let (mut at, dt) = (Vec3::ZERO, 0.004);
        let tip = plan.tail_bones().last().expect("it has a tail");
        for i in 0..5000 {
            one.step(dt, to, i > 3000);
            let pose = one.pose();
            for (k, (a, b)) in pose.joints.iter().zip(&last.joints).enumerate() {
                assert!(a.1.distance(b.1) < 0.012, "bone {k} jumps {} m at step {i}", a.1.distance(b.1));
                assert!(a.0.angle_between(b.0) < 0.35, "bone {k} turns {} at step {i}", a.0.angle_between(b.0));
            }
            if (1500..3000).contains(&i) {
                let b = plan.bones[tip];
                let end = pose.joints[tip].1 + pose.joints[tip].0 * (b.tail - b.head);
                let ahead = one.swimmer.ahead();
                let off = (end - one.swimmer.at).dot(vec3(ahead.z, 0.0, -ahead.x)) / one.long;
                wide = wide.max(off.abs());
                beats += usize::from(was < 0.0 && off >= 0.0);
                was = off;
                if i == 1500 {
                    at = one.swimmer.at;
                }
            }
            if i == 2999 {
                let on = one.swimmer.at.distance(at) / one.long;
                let each = on / beats as f32;
                assert!((0.8..1.2).contains(&(on / (1499.0 * dt))), "{} lengths a second", on / (1499.0 * dt));
                assert!((0.32..0.41).contains(&each), "{each} lengths a beat");
                assert!((0.080..0.125).contains(&wide), "its tail goes {wide} lengths aside");
            }
            last = pose;
        }
        assert!(one.swimmer.speed / one.long > 2.4, "in haste {} lengths a second", one.swimmer.speed / one.long);
        // Its legs lie along it.
        for leg in &plan.legs {
            let (turn, _) = last.joints[leg.lower];
            let b = plan.bones[leg.lower];
            let back = (turn * (b.tail - b.head)).normalize().dot(-one.swimmer.ahead());
            assert!(back > 0.85, "{back}");
        }
    }
}
