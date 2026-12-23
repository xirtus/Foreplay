// SPDX-License-Identifier: MPL-2.0
//! Random-access film rig. No frame history or render delta time: seeking
//! straight to a gate yields the same contacts and camera as riding there.
//! Only the rider's own sway has a past ([`FilmedRider`]).

use super::{
    FrameCamera, Route,
    rider::{self, Felt, RiderBody, RiderFrame},
    world::World,
};
use bevy_math::Vec3;

#[path = "camera/timeline.rs"]
mod timeline;
pub use timeline::{Cue, cues, station_at};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum View {
    Edit,
    Pov,
    Chase,
}

#[derive(Clone, Copy, Debug)]
pub struct FilmFrame {
    pub camera: FrameCamera,
    /// Resolved take, including when the edit was requested.
    pub view: View,
    pub station: f32,
    pub speed: f32,
    /// Front and rear contact patches on the authored surface.
    pub front: Vec3,
    pub rear: Vec3,
    /// Radians, positive towards the rider's right.
    pub lean: f32,
    pub steer: f32,
    pub(super) rider: RiderFrame,
    /// Actual mechanically sprung pose on play frames.
    pub(super) mounted: Option<MountedFrame>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MountedFrame {
    pub chassis: Vec3,
    pub forward: Vec3,
    pub hubs: [Vec3; 2],
    pub spin: [f32; 2],
}

const WHEELBASE: f32 = 1.357;

pub(super) fn wheel_stations(world: &World, s: f32) -> [f32; 2] {
    // Stations are horizontal arc length. Correct for both corner chord
    // and slope, including a root under just one wheel. Never project back
    // to a nearest point on a neighbouring switchback.
    let mut half = WHEELBASE * 0.5;
    for _ in 0..3 {
        let a = world.sample(s + half).position;
        let b = world.sample(s - half).position;
        half *= WHEELBASE / a.distance(b);
    }
    [s + half, s - half]
}

fn contacts(world: &World, s: f32) -> (Vec3, Vec3, f32) {
    let [a, b] = wheel_stations(world, s);
    let front = world.sample(a);
    let rear = world.sample(b);
    let right = (front.position - rear.position).cross(Vec3::Y).normalize();
    let steer = right.dot(front.tangent).clamp(-1., 1.).asin();
    (front.position, rear.position, steer)
}

// Symmetric filter for the camera mount only. Preserve staggered wheel
// impacts while taking the edge off the 10–18 cm root strikes.
fn mount(world: &World, s: f32) -> Vec3 {
    let mut p = world.sample(s).position;
    p.y *= 0.25;
    for (step, weight) in [(0.28, 0.21), (0.56, 0.12), (0.84, 0.045)] {
        let before = world.sample(s - step).position.y;
        let after = world.sample(s + step).position.y;
        p.y += (before + after) * weight;
    }
    p
}

fn pov(world: &World, s: f32, lean: f32, speed: f32) -> FrameCamera {
    let center = mount(world, s);
    let behind = mount(world, s - 1.2);
    let ahead = mount(world, s + 1.2);
    let forward = (ahead - behind).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let normal = right.cross(forward);
    let eye = center + normal * 1.42 - forward * 0.055 + right * (lean * 0.66);

    // Look into the bend without pitching the horizon on each fork strike.
    // At walking pace the rider lowers their gaze towards the next contact.
    let release = (speed / 6.).min(1.);
    let line = (mount(world, s + 2. + release) - center).normalize();
    let gaze = forward.lerp(line, 0.42).normalize();
    let down = gaze.cross(gaze.cross(Vec3::Y)).normalize();
    let pitch = (18. - 3. * release).to_radians();
    let aim = gaze * pitch.cos() + down * pitch.sin();
    let roll = lean * 0.30;
    let side = gaze.cross(Vec3::Y).normalize();
    let up = side.cross(aim) * roll.cos() + side * roll.sin();
    FrameCamera {
        eye,
        target: eye + aim,
        up,
        // Source frustum for the renderer's 130° horizontal action lens.
        fov_y: 2. * (65f32.to_radians().tan() * 9. / 16.).atan(),
        fisheye: true,
    }
}

struct Boom {
    pivot: Vec3,
    offset: Vec3,
    compression: f32,
    safe: f32,
}

fn boom(world: &World, s: f32) -> Boom {
    // Follow the arc behind the rider. Backing up along the current tangent
    // swings outside the trail and exposes the next traverse too early.
    let pivot = mount(world, s) + Vec3::Y * 1.56;
    let width = world.sample(s).width;
    let length = 2.36 - 0.32 * ((1.45 - width) / 0.47).clamp(0., 1.);
    let eye = mount(world, s - length) + Vec3::Y * 1.83;
    let offset = (eye - pivot).clamp_length_max(2.4);
    let mut compression = 0.0f32;
    let mut safe = 1.;
    // 15 cm camera sphere with half a step of extra clearance, plus
    // a soft approach margin. A compressed boom falls back to helmet level.
    for i in 1..=16 {
        let t = i as f32 / 16.;
        let p = pivot + offset * t;
        let separation = world.clearance(p).min(p.y - world.height(p.x, p.z));
        let stop = t - 1. / 16.;
        let proximity = ((0.465 - separation) / 0.24).clamp(0., 1.);
        compression = compression.max((1. - stop) * proximity * proximity);
        if separation <= 0.225 {
            safe = stop;
            break;
        }
    }
    Boom {
        pivot,
        offset,
        compression,
        safe,
    }
}

fn chase(world: &World, s: f32) -> FrameCamera {
    let current = boom(world, s);
    let mut sum = current.compression;
    let mut weights = 1.;
    // A spatial envelope gives a short pre-roll, brief hold and longer
    // recovery even for captures that skip frames or start mid-turn.
    for i in 1..=5 {
        for offset in [i as f32 * 0.19, -(i as f32) * 0.36] {
            let t = (i - 1) as f32 / 5.;
            let eased = t * t * (3. - 2. * t);
            let blocked = boom(world, s + offset).compression;
            sum += blocked * (1. - eased);
            weights += 1. - eased;
        }
    }
    let reach = (1. - sum / weights).min(current.safe);
    let eye = current.pivot + current.offset * reach;
    let aim = (mount(world, s + 1.7) - mount(world, s - 0.6)).normalize();
    let target = current.pivot + aim * (0.28 + (1. - reach) * 1.3) - Vec3::Y * (0.66 * reach);
    FrameCamera {
        eye,
        target,
        up: Vec3::Y,
        fov_y: 60f32.to_radians(),
        fisheye: false,
    }
}

pub fn route_frame(world: &World, route: Route, seconds: f32, requested: View) -> FilmFrame {
    let (station, speed) = timeline::motion(route, seconds);
    let (front, rear, steer) = contacts(world, station);
    let a = world.sample(station - 2.4).tangent;
    let b = world.sample(station + 2.4).tangent;
    let track = world.sample(station);
    let right = (front - rear).cross(Vec3::Y).normalize();
    let curvature = (b - a).dot(right) / 4.8;
    // Lean into the turn while reserving space for bar ends in a pinch.
    let limit = (0.07 + (track.width - 1.) * 0.38).clamp(0.06, 0.345);
    let desired = 0.44 * (speed * speed * curvature / 9.81).atan() - 0.08 * track.bank;
    let lean = limit * (desired / limit).tanh();

    let view = match requested {
        View::Edit => timeline::cut(route, seconds),
        other => other,
    };
    let camera = match view {
        View::Pov => pov(world, station, lean, speed),
        View::Chase => chase(world, station),
        View::Edit => unreachable!("resolved above"),
    };
    FilmFrame {
        camera,
        view,
        station,
        speed,
        front,
        rear,
        lean,
        steer,
        rider: RiderFrame::default(),
        mounted: None,
    }
}

/// The rider of a filmed take. His weight has a past, so frames are asked for
/// in order; a jump in time starts a little before it.
pub(super) struct FilmedRider {
    route: Route,
    body: RiderBody,
    at: f32,
    velocity: Vec3,
}

impl FilmedRider {
    const STEP: f32 = 1. / 60.;
    const LEAD: f32 = 3.;

    pub fn new(route: Route) -> Self {
        Self {
            route,
            body: RiderBody::default(),
            at: f32::NEG_INFINITY,
            velocity: Vec3::ZERO,
        }
    }

    /// [`route_frame`] with the rider moving.
    pub fn frame(&mut self, world: &World, seconds: f32, view: View) -> FilmFrame {
        if seconds < self.at || seconds > self.at + 0.5 {
            *self = Self::new(self.route);
            self.at = (seconds - Self::LEAD).max(0.);
            self.velocity = self.velocity_at(world, self.at);
        }
        while self.at + 1e-4 < seconds {
            let dt = Self::STEP.min(seconds - self.at);
            self.at += dt;
            let frame = route_frame(world, self.route, self.at, View::Pov);
            let velocity = self.velocity_at(world, self.at);
            let forward = (frame.front - frame.rear).normalize();
            self.body.step(
                &Felt {
                    velocity,
                    forward,
                    lean: frame.lean,
                    wanted: rider::lean_for(frame.steer, frame.speed, WHEELBASE),
                    steer: frame.steer,
                    pedal: rider::filmed_pedal(self.velocity, velocity, forward, dt),
                    bump: 0.,
                    pump: 0.,
                    flying: false,
                },
                dt,
            );
            self.velocity = velocity;
        }
        FilmFrame {
            rider: self.body.frame(),
            ..route_frame(world, self.route, seconds, view)
        }
    }

    fn velocity_at(&self, world: &World, seconds: f32) -> Vec3 {
        const SPAN: f32 = 0.02;
        let middle = |time: f32| {
            let (station, _) = timeline::motion(self.route, time);
            let (front, rear, _) = contacts(world, station);
            0.5 * (front + rear)
        };
        let from = (seconds - SPAN).max(0.);
        (middle(seconds + SPAN) - middle(from)) / (seconds + SPAN - from)
    }
}

pub(super) fn motion(route: Route, seconds: f32) -> (f32, f32) {
    timeline::motion(route, seconds)
}

pub(super) fn mounted_camera(
    world: &World,
    station: f32,
    view: View,
    actual_forward: Vec3,
    actual_lean: f32,
    speed: f32,
    drift: Vec3,
) -> FrameCamera {
    let mut camera = match view {
        View::Pov => pov(world, station, actual_lean, speed),
        View::Edit | View::Chase => chase(world, station),
    };
    camera.eye += drift;
    camera.target += drift;
    if view == View::Pov {
        let tangent = world.sample(station).tangent;
        let steer = tangent
            .cross(actual_forward)
            .y
            .atan2(tangent.dot(actual_forward));
        let turn = bevy_math::Quat::from_rotation_y(steer.clamp(-0.8, 0.8) * 0.56);
        camera.target = camera.eye + turn * (camera.target - camera.eye);
        camera.up = turn * camera.up;
    } else {
        // Shift the shoulder follow with the actual rider and shorten the
        // shifted boom again. This also covers deliberate off-centre lines.
        let pivot = mount(world, station) + Vec3::Y * 1.56 + drift;
        for i in 1..=16 {
            let t = i as f32 / 16.;
            let p = pivot.lerp(camera.eye, t);
            if world.clearance(p).min(p.y - world.height(p.x, p.z)) < 0.19 {
                camera.eye = pivot.lerp(camera.eye, (t - 0.0625).max(0.10));
                break;
            }
        }
    }
    camera.eye.y = camera
        .eye
        .y
        .max(world.height(camera.eye.x, camera.eye.z) + 0.22);
    camera
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direction(camera: FrameCamera) -> Vec3 {
        (camera.target - camera.eye).normalize()
    }

    #[test]
    fn continuous_takes_share_contacts_and_clear_the_corridor() {
        for route in Route::ALL {
            let world = World::new(route);
            let mut prev_pov = route_frame(&world, route, 0., View::Pov);
            let mut prev_chase = route_frame(&world, route, 0., View::Chase);
            let mut last_step = [Vec3::ZERO; 2];
            for frame in 1..=(route.seconds() * 60.) as u32 {
                let seconds = frame as f32 / 60.;
                let pov = route_frame(&world, route, seconds, View::Pov);
                let chase = route_frame(&world, route, seconds, View::Chase);
                let s = pov.station;
                assert_eq!((pov.front, pov.rear), (chase.front, chase.rear));
                assert_eq!((pov.lean, pov.steer), (chase.lean, chase.steer));
                assert!(pov.camera.fisheye && !chase.camera.fisheye);
                let axis = pov.front - pov.rear;
                assert!((axis.length() - WHEELBASE).abs() < 0.002, "{route:?} {s}");
                assert!((pov.front - prev_pov.front).dot(axis) >= -0.0002);
                assert!((pov.rear - prev_pov.rear).dot(axis) >= -0.0002);

                for (i, (current, previous)) in [(pov, prev_pov), (chase, prev_chase)]
                    .into_iter()
                    .enumerate()
                {
                    let camera = current.camera;
                    let eye = camera.eye;
                    let step = eye - previous.camera.eye;
                    assert!(eye.y > world.height(eye.x, eye.z) + 1.);
                    assert!(world.clearance(eye) > 0.15, "{route:?} {s}");
                    assert!(step.length() < 0.19, "{route:?} {s}");
                    if frame > 1 {
                        assert!(step.distance(last_step[i]) < 0.025, "{route:?} {s}");
                    }
                    last_step[i] = step;
                    let angle = direction(camera).angle_between(direction(previous.camera));
                    assert!(angle < 2.6f32.to_radians(), "{route:?} {s}");
                }
                let pivot = mount(&world, s) + Vec3::Y * 1.56;
                assert!(
                    (1.6..=2.401).contains(&pivot.distance(chase.camera.eye)),
                    "{route:?} {s}"
                );
                // Independently sample the interior of the final arm, including
                // the gaps between the sphere-cast samples.
                for i in 0..32 {
                    let p = pivot.lerp(chase.camera.eye, i as f32 / 32.);
                    assert!(world.clearance(p) > 0.15, "{route:?} {s}");
                }
                prev_pov = pov;
                prev_chase = chase;
            }
        }
    }
}
