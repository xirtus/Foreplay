// SPDX-License-Identifier: MPL-2.0
//! Windward causeway handling. Behavioral references in RainGame's
//! lluvia-negra: CaimanVehicle.stepFixed (src/physics.js) for progressive
//! steering and surface-dependent combined slip, resolveCarCollision
//! (src/main.js) for rebound and scraping. Independent implementation on
//! Foreplay wheel forces and a continuous separating-axis chassis sweep.

use super::super::{Game, harbor, terrain};
use super::{DT, LabInput, PhysicsWorldState, RaycastVehicle, Vec3, VehicleInput, Zone, mix, vec3};
use bevy_math::Quat;
use foreplay_core::det_math::{
    det_hypot, det_quat_from_rotation_y, det_quat_from_scaled_axis, det_quat_slerp,
};
use foreplay_physics::RayHit3D;

pub(super) const SIZE: Vec3 = Vec3::new(1.8, 1.25, 3.8);
pub(super) const OFFSET: Vec3 = Vec3::new(0., 0.19, 0.);
const SKIN: f32 = 0.001;
const CRASH_SPEED: f32 = 5.0;

// The visible median follows the road relief. Its two side planes form
// one uninterrupted collision surface so panel seams cannot catch a tire.
fn median(z: f32) -> Zone {
    Zone {
        p: vec3(
            harbor::MEDIAN_X,
            harbor::ground(harbor::MEDIAN_X, z) + harbor::MEDIAN_HEIGHT * 0.5,
            (harbor::ROAD_MIN + harbor::ROAD_MAX) * 0.5,
        ),
        size: vec3(
            harbor::MEDIAN_WIDTH,
            harbor::MEDIAN_HEIGHT,
            harbor::ROAD_MAX - harbor::ROAD_MIN,
        ),
    }
}

// The wheel casts are near vertical and short. Intersect the supporting
// triangle plane, then re-query at its projected XZ. Keep a bracket across
// triangle seams so the fallback converges even on the shoulder.
fn ground_cast(from: Vec3, to: Vec3, _mask: u32) -> Option<RayHit3D> {
    let delta = to - from;
    let height = |p: Vec3| p.y - terrain::offset(Game::Driving, p.x, p.z);
    if height(to) > 0. || height(from) < 0. {
        return None;
    }
    let (mut lo, mut hi) = (0., 1.);
    let mut t = 1.;
    for attempt in 0..22 {
        let p = from + delta * t;
        let gap = height(p);
        let normal = terrain::normal(Game::Driving, p.x, p.z);
        if gap.abs() <= 1e-6 || attempt == 21 {
            return Some(RayHit3D {
                body_id: None,
                point: p,
                normal,
                distance: delta.length() * t,
            });
        }
        if gap > 0. {
            lo = t;
        } else {
            hi = t;
        }
        let plane = t - gap * normal.y / delta.dot(normal);
        t = if attempt < 3 && plane > lo && plane < hi {
            plane
        } else {
            (lo + hi) * 0.5
        };
    }
    None
}

// Place the sprung mass at static ride height. The authored spawn is a
// drop point; preloading the springs avoids dropping the wheels through the
// first quarter second of a race. Do not advance the gameplay clock here.
pub(super) fn settle(car: &mut RaycastVehicle, world: &PhysicsWorldState) {
    let load = car.mass * -world.gravity.y / 4.;
    let compression = load / car.feel.spring_stiffness;
    let wheel = car.wheel_configs[0];
    let ride =
        wheel.suspension_rest_length + wheel.wheel_radius - wheel.mount_local.y - compression;
    let heights = car.wheel_configs.map(|w| {
        let p = car.position + w.mount_local;
        terrain::offset(Game::Driving, p.x, p.z)
    });
    let [fl, fr, rl, rr] = heights;
    let across = (fr + rr - fl - rl) / (4. * wheel.mount_local.x.abs());
    let along = (rl + rr - fl - fr) / (4. * wheel.mount_local.z.abs());
    car.rotation = Quat::from_rotation_arc(Vec3::Y, vec3(-across, 1., -along).normalize());
    car.position.y = heights.iter().sum::<f32>() * 0.25 + ride;
    for (w, state) in car.wheel_configs.iter().zip(&mut car.wheel_states) {
        let p = car.position + car.rotation * w.mount_local;
        let len = w.suspension_rest_length + w.wheel_radius;
        if let Some(hit) = ground_cast(p, p - car.rotation * Vec3::Y * len, car.collision_mask) {
            state.contact_point = hit.point;
            state.contact_normal = hit.normal;
            state.grounded = true;
            state.compression = len - hit.distance;
            state.prev_compression = state.compression;
            state.suspension_force = state.compression * car.feel.spring_stiffness;
        }
    }
}

#[derive(Default)]
pub(super) struct Handling {
    rack: f32,
    throttle: f32,
    pub wet: bool,
    pub slip: f32,
    pub impact: f32,
}

impl Handling {
    pub fn hash(&self, h: u64) -> u64 {
        [self.rack, self.throttle, self.slip, self.impact]
            .into_iter()
            .fold(mix(h, self.wet as u32), |a, f| mix(a, f.to_bits()))
    }

    pub fn step(
        &mut self,
        car: &mut RaycastVehicle,
        world: &PhysicsWorldState,
        input: LabInput,
        water: &[Zone],
        walls: &[Zone],
    ) -> bool {
        let start = car.position;
        let rotation = car.rotation;
        // Shorter steering lock at highway speed. The rack travels through
        // centre when alternating keys, including during a replay.
        let speed = car.forward_speed().abs();
        let lock = 0.26 + 0.10 * (1.0 - speed / 8.0).clamp(0., 1.);
        let target = -input.right.clamp(-1., 1.) * lock;
        let travel = DT * 4.5;
        self.rack += (target - self.rack).clamp(-travel, travel);
        // Progressive torque on launch; braking or lifting cuts immediately.
        self.throttle = if input.primary || input.forward == 0. {
            0.
        } else {
            self.throttle + (input.forward - self.throttle).clamp(-1.8 * DT, 1.8 * DT)
        };
        car.step_with_ground_cast(
            DT,
            VehicleInput {
                throttle: self.throttle,
                brake: if input.primary { 1. } else { 0. },
                steer: self.rack,
                handbrake: input.modifier,
            },
            world,
            ground_cast,
        );
        self.limit_grip(car, start, rotation, water);
        // Hold the parked chassis against shallow grades without disabling
        // spring motion. Let go as soon as a driver requests torque.
        if self.throttle == 0.
            && car.grounded_wheel_count() == 4
            && det_hypot(car.linear_velocity.x, car.linear_velocity.z) < super::STOP_SPEED
        {
            car.position.x = start.x;
            car.position.z = start.z;
            car.linear_velocity.x = 0.;
            car.linear_velocity.z = 0.;
        }
        self.impact = (self.impact - 8. * DT).max(0.);
        if let Some(hit) = walls
            .iter()
            .copied()
            .chain([median(start.z)])
            .filter_map(|wall| sweep(start, car.position, rotation, car.rotation, wall))
            .min_by(|a, b| a.time.total_cmp(&b.time))
        {
            let speed = hit.resolve(car, start, rotation);
            self.impact = self.impact.max(speed);
            return speed >= CRASH_SPEED;
        }
        false
    }

    // RaycastVehicle integrates independent longitudinal and lateral forces.
    // Subtract the excess impulse at each tire patch when their resultant
    // exceeds its friction circle. Use the chassis frame at the start of
    // integration for the moment arm, diagonal inertia and steering axes.
    fn limit_grip(
        &mut self,
        car: &mut RaycastVehicle,
        start: Vec3,
        rotation: Quat,
        water: &[Zone],
    ) {
        self.wet = false;
        self.slip = 0.;
        let mut force = Vec3::ZERO;
        let mut torque = Vec3::ZERO;
        for wheel in &mut car.wheel_states {
            if !wheel.grounded {
                continue;
            }
            let p = wheel.contact_point;
            let wet = water
                .iter()
                .map(|zone| terrain::wetness(p.x, p.z, zone.p, zone.size))
                .fold(0.0_f32, f32::max);
            self.wet |= wet > 0.08;
            let friction = 0.72 + (1. - wet) * (1.55 - 0.72);
            let traction = wheel.suspension_force * friction;
            let request = vec3(wheel.lateral_force, 0., -wheel.longitudinal_force);
            let demand = request.length();
            if demand > traction {
                let scale = traction / demand;
                self.slip = self.slip.max(1. - scale);
                wheel.lateral_force *= scale;
                wheel.longitudinal_force *= scale;
                let local =
                    det_quat_from_rotation_y(wheel.steer_angle_rad) * request * (scale - 1.);
                force += rotation * local;
                torque += (rotation.inverse() * (wheel.contact_point - start)).cross(local);
            }
        }
        let dv = force * (DT / car.mass);
        car.linear_velocity += dv;
        car.position += dv * DT;
        let dw = rotation * (torque / car.inertia_diag) * (DT * (1. - 1.5 * DT));
        if dw.length_squared() > 0. {
            car.angular_velocity += dw;
            car.rotation =
                (det_quat_from_scaled_axis(car.angular_velocity * DT) * rotation).normalize();
        }
    }
}

struct Contact {
    time: f32,
    normal: Vec3,
    depth: f32,
    wall: Zone,
}

impl Contact {
    fn resolve(self, car: &mut RaycastVehicle, start: Vec3, rotation: Quat) -> f32 {
        let n = self.normal;
        let center = start.lerp(car.position, self.time);
        car.position = center + n * (self.depth + SKIN);
        car.rotation = det_quat_slerp(rotation, car.rotation, self.time);
        // Project the overlap of the contact faces onto their shared tangent.
        // A centered nose hit has no yaw arm. A clipped bumper twists away.
        let tangent = Vec3::Y.cross(n);
        let right = horizontal(car.right());
        let forward = Vec3::Y.cross(right);
        let support =
            |axis: Vec3| (right.dot(axis).abs() * SIZE.x + forward.dot(axis).abs() * SIZE.z) * 0.5;
        let span = support(tangent);
        let reach = tangent.abs().dot(self.wall.size) * 0.5;
        let offset = tangent.dot(self.wall.p - center);
        let contact = 0.5 * ((offset - reach).max(-span) + (offset + reach).min(span));
        let arm = tangent * contact - n * support(n);
        let velocity = car.linear_velocity + Vec3::Y.cross(arm) * car.angular_velocity.y;
        let closing = -velocity.dot(n);
        if closing <= 0. {
            return 0.;
        }
        let effective_mass =
            |dir: Vec3| 1. / (1. / car.mass + arm.cross(dir).y.powi(2) / car.inertia_diag.y);
        let rebound = if closing < 1. { 0. } else { 0.16 };
        let push = (1. + rebound) * closing * effective_mass(n);
        let drag =
            (-velocity.dot(tangent) * effective_mass(tangent)).clamp(-0.24 * push, 0.24 * push);
        let impulse = n * push + tangent * drag;
        car.linear_velocity += impulse / car.mass;
        car.angular_velocity.y += arm.cross(impulse).y / car.inertia_diag.y;
        closing
    }
}

fn horizontal(v: Vec3) -> Vec3 {
    vec3(v.x, 0., v.z).normalize_or(Vec3::X)
}

// Exact translational sweep for fixed yaw. The midpoint box is expanded
// by a bound on corner travel over either half of this 120 Hz step so
// turning cannot skip a thin obstacle. Pitch/roll stay suspension-only.
fn sweep(start: Vec3, end: Vec3, from: Quat, to: Quat, wall: Zone) -> Option<Contact> {
    let a = horizontal(from * Vec3::X);
    let b = horizontal(to * Vec3::X);
    let right = (a + b).normalize_or(a);
    let forward = Vec3::Y.cross(right);
    let margin = (right - a).length().max((right - b).length()) * 0.5 * det_hypot(SIZE.x, SIZE.z);
    let delta = end - start;
    let distance = start + OFFSET - wall.p;
    let mut enter = f32::NEG_INFINITY;
    let mut exit = 1_f32;
    let mut normal = Vec3::ZERO;
    let mut depth = f32::INFINITY;
    let mut escape = Vec3::ZERO;
    for axis in [Vec3::X, Vec3::Z, right, forward, Vec3::Y] {
        let extent = if axis == Vec3::Y {
            SIZE.y * 0.5
        } else {
            (right.dot(axis).abs() * SIZE.x + forward.dot(axis).abs() * SIZE.z) * 0.5 + margin
        } + axis.abs().dot(wall.size) * 0.5;
        let sep = distance.dot(axis);
        let step = delta.dot(axis);
        if axis != Vec3::Y && extent - sep.abs() < depth {
            depth = extent - sep.abs();
            escape = axis * sep.signum();
        }
        if step.abs() < 1e-8 {
            if sep.abs() > extent {
                return None;
            }
            continue;
        }
        let near = (-step.signum() * extent - sep) / step;
        let far = (step.signum() * extent - sep) / step;
        if near > enter {
            enter = near;
            normal = -step.signum() * axis;
        }
        exit = exit.min(far);
        if enter > exit || exit < 0. {
            return None;
        }
    }
    if enter < 0. {
        return Some(Contact {
            time: 0.,
            normal: escape,
            depth: depth.max(0.),
            wall,
        });
    }
    // Road barriers have vertical faces. The tires own vertical support.
    if normal.y != 0. {
        return None;
    }
    Some(Contact {
        time: enter,
        normal,
        depth: 0.,
        wall,
    })
}

#[cfg(test)]
mod tests {
    use super::super::Driving;
    use super::*;
    use crate::showcase::api::Trial;

    #[test]
    fn courier_median_contact_stops_a_swept_crossing() {
        let mut run = Driving::new().unwrap();
        let q = Quat::from_rotation_y(0.3);
        for z in [-140., -88., -31., 0., 9.] {
            let divider = median(z);
            let from = vec3(-4., divider.p.y + 0.14, z);
            let to = from - Vec3::X * 7.;
            let hit = sweep(from, to, q, q, divider).expect("crossing missed median");
            assert!(hit.time > 0. && hit.time < 1. && hit.normal.x > 0.99);
            run.car.position = to;
            run.car.rotation = q;
            run.car.linear_velocity = Vec3::NEG_X * 22.;
            assert!(hit.resolve(&mut run.car, from, q) > CRASH_SPEED);
            assert!(run.car.position.x > harbor::MEDIAN_X + SIZE.x * 0.5);
        }
        let mut drive = Driving::new().unwrap();
        for _ in 0..600 {
            drive.step(LabInput {
                forward: 1.,
                right: -1.,
                ..Default::default()
            });
            assert!(drive.car.position.x > harbor::MEDIAN_X + SIZE.x * 0.5);
        }
        assert_eq!(drive.track.failed, Some("Barrier collision"));
    }

    #[test]
    fn actual_wheel_contacts_follow_independent_road_triangles() {
        let mut run = Driving::new().unwrap();
        let initial = run.car.position;
        assert_eq!(run.car.grounded_wheel_count(), 4);
        for _ in 0..240 {
            run.step(LabInput::default());
        }
        assert!(run.car.position.distance(initial) < 0.002);
        let mut lo = 0_f32;
        let mut hi = 0_f32;
        for tick in 0..Driving::TICKS {
            run.step(run.script(tick));
            for wheel in run.car.wheel_states {
                if !wheel.grounded {
                    continue;
                }
                let p = wheel.contact_point;
                let h = terrain::offset(Game::Driving, p.x, p.z);
                assert!((p.y - h).abs() < 1e-5);
                assert_eq!(
                    wheel.contact_normal,
                    terrain::normal(Game::Driving, p.x, p.z)
                );
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        assert!(lo < -0.14 && hi > 0.14);
        assert!(run.verify().is_ok(), "{}", run.view().status);
    }

    #[test]
    fn two_simulation_ticks_per_keyboard_frame_park_without_a_tape() {
        let mut run = Driving::new().unwrap();
        for frame in 0..575 {
            let input = LabInput {
                forward: if frame < 425 { 1. } else { 0. },
                primary: frame >= 425,
                right: match frame {
                    83..125 | 260..310 => 1.,
                    145..230 => -1.,
                    _ => 0.,
                },
                ..Default::default()
            };
            run.step(input);
            run.step(input);
        }
        assert!(run.verify().is_ok(), "{}", run.view().status);
    }

    #[test]
    fn nearest_wall_wins_independent_of_ir_order() {
        let mut run = Driving::new().unwrap();
        let wall = |z| Zone {
            p: vec3(0., 0.8, z),
            size: vec3(8., 1.6, 0.01),
        };
        run.track.barriers = vec![wall(-2.04), wall(-1.96)];
        run.car.position = vec3(0., 0.45, 0.);
        run.car.linear_velocity = -Vec3::Z * 20.;
        run.step(LabInput::default());
        assert!(run.finished());
        assert!((run.car.position.z + 0.054).abs() < 0.002);
    }

    #[test]
    fn swept_bumper_stops_even_when_both_endpoints_are_clear() {
        let wall = Zone {
            p: vec3(0., 0.8, -5.),
            size: vec3(8., 1.6, 0.02),
        };
        let start = vec3(0., 0.45, 0.);
        let end = start - Vec3::Z * 10.;
        let q = Quat::IDENTITY;
        let hit = sweep(start, end, q, q, wall).unwrap();
        assert!((hit.time - 0.309).abs() < 1e-5);
        assert_eq!(hit.normal, Vec3::Z);
        let mut car = RaycastVehicle::new(end, Default::default());
        car.linear_velocity = vec3(5., 0., -15.);
        let speed = hit.resolve(&mut car, start, q);
        assert_eq!(speed, 15.);
        assert!(car.position.z > -3.09);
        assert!(car.linear_velocity.z > 0.);
        assert!(car.linear_velocity.x > 0. && car.linear_velocity.x < 5.);
        assert!(car.linear_velocity.length() < 15.);
    }

    #[test]
    fn rotated_chassis_catches_a_corner_and_clears_a_high_overhang() {
        let start = vec3(0., 0.45, 0.);
        let end = start - Vec3::Z * 10.;
        let q = Quat::IDENTITY;
        let turn = Quat::from_rotation_y(0.7);
        let mut wall = Zone {
            p: vec3(-1.6, 0.8, -5.),
            size: vec3(0.3, 1.6, 0.3),
        };
        assert!(sweep(start, end, q, q, wall).is_none());
        let hit = sweep(start, end, turn, turn, wall).unwrap();
        let mut car = RaycastVehicle::new(end, Default::default());
        car.linear_velocity = -Vec3::Z * 12.;
        hit.resolve(&mut car, start, turn);
        assert!(car.angular_velocity.y.abs() > 0.1);
        wall.p.y += 3.;
        assert!(sweep(start, end, turn, turn, wall).is_none());
    }

    #[test]
    fn gentle_contact_can_back_out_and_hard_contact_fails() {
        for (v, crash) in [(2., false), (15., true)] {
            let mut run = Driving::new().unwrap();
            run.car.position = vec3(0., 0.45, -23.34);
            run.car.linear_velocity = -Vec3::Z * v;
            run.step(LabInput::default());
            assert_eq!(run.finished(), crash);
            assert!(run.handling.impact > 1.);
            assert!(run.car.position.z > -23.35);
            if !crash {
                for _ in 0..120 {
                    run.step(LabInput {
                        forward: -1.,
                        ..Default::default()
                    });
                }
                assert!(run.car.position.z > -22.);
            }
        }
    }

    #[test]
    fn wet_combined_braking_and_turning_consumes_available_tire_grip() {
        let mut dry = Driving::new().unwrap();
        let mut wet = Driving::new().unwrap();
        let mut max_slip = 0_f32;
        for run in [&mut dry, &mut wet] {
            for _ in 0..180 {
                run.step(LabInput::default());
            }
            run.car.linear_velocity = -Vec3::Z * 14.;
            run.track.water.clear();
        }
        // Centre the braking run inside the saturated core. The full ground
        // rectangle puts the starting tires in its feathered (drier) margin.
        wet.track.water.push(Zone {
            p: Vec3::new(0., 0., -4.),
            size: Vec3::new(32., 0.02, 48.),
        });
        for _ in 0..65 {
            let input = LabInput {
                primary: true,
                right: 1.,
                ..Default::default()
            };
            dry.step(input);
            wet.step(input);
            max_slip = max_slip.max(wet.handling.slip);
            for wheel in wet.car.wheel_states {
                assert!(wheel.grounded);
                let p = wheel.contact_point;
                let zone = wet.track.water[0];
                assert_eq!(terrain::wetness(p.x, p.z, zone.p, zone.size), 1.);
                let force = wheel.longitudinal_force.hypot(wheel.lateral_force);
                assert!(force <= wheel.suspension_force * 0.72 + 0.01);
            }
        }
        assert!(wet.handling.wet && max_slip > 0.25);
        assert!(wet.car.forward_speed() > dry.car.forward_speed() + 1.);
    }
}
