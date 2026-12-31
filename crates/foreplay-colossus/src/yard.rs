// SPDX-License-Identifier: MPL-2.0
//! A container yard on a quay, for a giant to wade through. Every container is a steel box with
//! its real size and weight; the limbs push them, they push each other.

use crate::skeleton::{Pose, Skeleton};
use crate::undertow::Joints;
use bevy_math::{Affine3A, Quat, Vec3};
use rapier3d::prelude as r3d;

/// ISO containers: 20 and 40 feet long, 8 wide, 8.5 high.
pub const SIZES: [Vec3; 2] = [Vec3::new(6.058, 2.591, 2.438), Vec3::new(12.192, 2.591, 2.438)];

/// Where the quay ends and the sea begins.
pub const EDGE: f32 = -62.0;

#[derive(Clone, Copy, Debug)]
pub struct Container {
    pub size: usize,
    pub paint: u32,
    /// How much of its paint has burnt, 0 to 1, and for how many more seconds it burns.
    pub burnt: f32,
    pub burning: f32,
    speed: Vec3,
    body: r3d::RigidBodyHandle,
}

/// A container that was hit or hit something.
#[derive(Clone, Copy, Debug)]
pub struct Knock {
    pub at: Vec3,
    /// Change of its speed, m/s.
    pub hard: f32,
}

#[allow(missing_debug_implementations)]
pub struct Yard {
    pub boxes: Vec<Container>,
    world: r3d::PhysicsWorld,
    limbs: Vec<(usize, r3d::RigidBodyHandle)>,
    left: f32,
    knocks: Vec<Knock>,
}

fn chance(k: u32) -> f32 {
    let h = k.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

/// One step of the yard's own clock, seconds.
pub const STEP: f32 = 1.0 / 60.0;

impl Yard {
    /// Rows of stacks along the way of a giant that walks down +X, and its limbs in `pose`.
    #[must_use]
    pub fn new(s: &Skeleton, j: &Joints, pose: &Pose) -> Self {
        let mut world = r3d::PhysicsWorld::new();
        world.gravity = Vec3::NEG_Y * 9.81;
        world.integration_parameters.dt = STEP;
        // steel caught between a claw and the quay gives way; it is not shot out like a pip
        world.integration_parameters.normalized_max_corrective_velocity = 1.5;
        world.insert_collider(r3d::ColliderBuilder::cuboid(600.0, 5.0, 300.0).translation(Vec3::new(0.0, -5.0, 300.0 + EDGE)).friction(0.6), None);
        let mut boxes = Vec::new();
        let mut seed = 5;
        // blocks of bays: 40-foot slots side by side, with lanes for the straddle carriers
        for block in 0..4 {
            for row in 0..11 {
                let z = -48.0 + 9.4 * row as f32 + if row > 5 { 6.0 } else { 0.0 };
                for slot in 0..3 {
                    let x = 78.0 + 58.0 * block as f32 + 13.1 * slot as f32;
                    seed += 1;
                    let tall = (chance(seed) * 4.6) as usize;
                    // one 40-foot stack, or two of 20 feet
                    let short = chance(seed + 991) < 0.35;
                    for k in 0..tall {
                        for half in 0..if short { 2 } else { 1 } {
                            seed += 1;
                            let size = usize::from(!short);
                            let h = SIZES[size] * 0.5;
                            let off = if short { (half as f32 - 0.5) * 6.13 } else { 0.0 };
                            let slack = |n: u32| (chance(seed + n) - 0.5) * 0.10;
                            let at = Vec3::new(x + off + slack(1), h.y + k as f32 * SIZES[size].y + 0.002, z + slack(2));
                            let body = r3d::RigidBodyBuilder::dynamic().translation(at).rotation(Vec3::Y * slack(3) * 0.12).sleeping(true).angular_damping(0.15);
                            // empty 2.3 and 3.8 tonnes; most carry goods
                            let mass = [2300.0, 3800.0][size] + 16_000.0 * chance(seed + 4).powi(2);
                            let shape = r3d::ColliderBuilder::cuboid(h.x, h.y, h.z).mass(mass).friction(0.42).restitution(0.05);
                            let body = world.insert_body(body);
                            world.insert_collider(shape, Some(body));
                            boxes.push(Container { size, paint: seed, burnt: 0.0, burning: 0.0, speed: Vec3::ZERO, body });
                        }
                    }
                }
            }
        }
        let moves = pose.moves(s);
        let at = |k: usize| s.joints[k].at;
        let mut limbs = Vec::new();
        let mut limb = |joint: usize, rods: &[(Vec3, Vec3, f32)]| {
            let body = world.insert_body(r3d::RigidBodyBuilder::kinematic_position_based().pose(place(&moves[joint])));
            for (a, b, r) in rods {
                world.insert_collider(r3d::ColliderBuilder::capsule_from_endpoints(*a, *b, *r).friction(0.7), Some(body));
            }
            limbs.push((joint, body));
        };
        for n in 0..2 {
            let a = &j.arm[n];
            limb(a.upper, &[(at(a.upper), at(a.fore), 5.5)]);
            limb(a.fore, &[(at(a.fore), at(a.hand), 4.4)]);
            let palm: Vec<_> = a.fingers.iter().map(|f| (at(a.hand) + Vec3::NEG_Y * 1.8, at(f[0]), 2.6)).collect();
            limb(a.hand, &palm);
            for f in &a.fingers {
                let way = at(f[1]) - at(f[0]);
                limb(f[0], &[(at(f[0]), at(f[1]), 1.6)]);
                limb(f[1], &[(at(f[1]), at(f[1]) + Vec3::new(way.x, -1.6, way.z) * 1.15, 1.3)]);
            }
            let l = &j.leg[n];
            limb(l.thigh, &[(at(l.thigh), at(l.shin), 5.5)]);
            limb(l.shin, &[(at(l.shin), at(l.foot), 3.4)]);
            limb(l.foot, &[(at(l.foot) + Vec3::NEG_Y * 2.0, at(l.foot) + Vec3::new(8.0, -3.0, 0.0), 2.4)]);
        }
        for (k, t) in j.tail.iter().enumerate() {
            let next = j.tail.get(k + 1).map_or(at(*t) + Vec3::new(-11.0, -0.5, 0.0), |n| at(*n));
            limb(*t, &[(at(*t), next, 8.8 * (1.0 - k as f32 / 9.0).powf(0.85) + 0.8)]);
        }
        Self { boxes, world, limbs, left: 0.0, knocks: Vec::new() }
    }

    /// Lets `dt` seconds pass. `pose` gives the giant at a time this many seconds before the end.
    pub fn step(&mut self, dt: f32, s: &Skeleton, mut pose: impl FnMut(f32) -> Pose) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.left = (self.left + dt).min(STEP * 4.0);
        while self.left >= STEP {
            self.left -= STEP;
            let moves = pose(self.left).moves(s);
            for (joint, body) in &self.limbs {
                if let Some(b) = self.world.bodies.get_mut(*body) {
                    b.set_next_kinematic_position(place(&moves[*joint]));
                }
            }
            self.world.step();
            for b in &mut self.boxes {
                let Some(body) = self.world.bodies.get(b.body) else { continue };
                let hard = (body.linvel() - b.speed + Vec3::Y * 9.81 * STEP).length();
                b.speed = body.linvel();
                if hard > 1.6 && !body.is_sleeping() {
                    self.knocks.push(Knock { at: body.translation(), hard });
                }
            }
        }
    }

    /// The knocks since this was last asked.
    pub fn knocks(&mut self) -> std::vec::Drain<'_, Knock> {
        self.knocks.drain(..)
    }

    /// Hot gas over the yard for `dt` seconds; `heat` gives its temperature at a place, kelvin.
    /// Paint blisters and burns from some 600 K, and goes on burning for a while.
    pub fn scorch(&mut self, dt: f32, heat: impl Fn(Vec3) -> f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        for k in 0..self.boxes.len() {
            let hot = heat(self.place(k).0);
            let b = &mut self.boxes[k];
            if hot > 600.0 {
                b.burning = (b.burning + dt * 9.0 * (hot - 600.0) / 1000.0).min(14.0);
            }
            if b.burning > 0.0 {
                b.burning = (b.burning - dt).max(0.0);
                b.burnt = (b.burnt + dt * 0.30 * (b.burning / 3.0).min(1.0)).min(1.0);
            }
        }
    }

    /// Where container `k` lies.
    #[must_use]
    pub fn place(&self, k: usize) -> (Vec3, Quat) {
        self.world.bodies.get(self.boxes[k].body).map_or((Vec3::ZERO, Quat::IDENTITY), |b| (b.translation(), *b.rotation()))
    }

    /// How far something at `p` must rise to be 1.5 m clear of every container.
    #[must_use]
    pub fn room(&self, p: Vec3) -> f32 {
        let mut up = 0.0;
        // one container may stand on another
        for _ in 0..6 {
            let q = p + Vec3::Y * up;
            let inside = (0..self.boxes.len()).find(|k| {
                let (at, turn) = self.place(*k);
                let d = (turn.inverse() * (q - at)).abs() - SIZES[self.boxes[*k].size] * 0.5;
                d.max_element() < 1.5
            });
            let Some(k) = inside else { break };
            up = (self.place(k).0.y + SIZES[self.boxes[k].size].y * 0.5 + 1.6 - p.y).max(up + 0.5);
        }
        up
    }

    /// Containers that move just now.
    #[must_use]
    pub fn moving(&self) -> usize {
        self.boxes.iter().filter(|b| self.world.bodies.get(b.body).is_some_and(|b| !b.is_sleeping())).count()
    }
}

fn place(m: &Affine3A) -> r3d::Pose {
    r3d::Pose::from_parts(m.translation.into(), Quat::from_mat3a(&m.matrix3).normalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::undertow::Undertow;
    use crate::walk::{Mood, Walk};

    #[test]
    fn stacks_stand_until_the_giant_comes() {
        let (s, j) = Undertow::bones();
        let u = Undertow { skeleton: s, joints: j, parts: Vec::new() };
        let w = Walk::default();
        let at = |t: f32| {
            let mut p = w.pose(&u, t, Mood::default(), |_, _| 0.0);
            p.at.x -= 60.0;
            p
        };
        let mut y = Yard::new(&u.skeleton, &u.joints, &at(0.0));
        assert!(y.boxes.len() > 200, "{} boxes", y.boxes.len());
        let before: Vec<_> = (0..y.boxes.len()).map(|k| y.place(k).0).collect();
        let (mut t, clock) = (0.0, std::time::Instant::now());
        let (mut worst, mut high) = (0.0f64, 0.0f32);
        while t < 30.0 {
            t += STEP;
            let one = std::time::Instant::now();
            y.step(STEP, &u.skeleton, |left| at(t - left));
            worst = worst.max(one.elapsed().as_secs_f64());
            high = (0..before.len()).map(|k| y.place(k).0.y).fold(high, f32::max);
            if (t - 3.0).abs() < STEP * 0.5 {
                let far = (0..before.len()).filter(|k| before[*k].x > 150.0).map(|k| (y.place(k).0 - before[k]).length()).fold(0.0, f32::max);
                assert!(far < 0.15, "a stack ahead moved {far} m by itself");
            }
        }
        let hit = (0..before.len()).filter(|k| (y.place(*k).0 - before[*k]).length() > 1.0).count();
        println!("{} boxes, {hit} thrown about; {:.2} ms a step, worst {:.1} ms; highest {high:.1} m", before.len(), clock.elapsed().as_secs_f64() / 1800.0 * 1e3, worst * 1e3);
        assert!(hit > 40, "only {hit} moved");
        assert!(high < 24.0, "a container flew {high} m up");
        let sunk = (0..before.len()).filter(|k| y.place(*k).0.y < -3.0 && y.place(*k).0.z > EDGE + 3.0).count();
        assert_eq!(sunk, 0, "pushed through the quay");
    }
}
