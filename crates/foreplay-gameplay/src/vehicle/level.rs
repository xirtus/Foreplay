//! Active suspension that keeps the body level.
//!
//! Soft air springs carry the car. Beside each one a motor-driven pump pushes
//! or pulls on the strut, fast enough to follow a speed bump: the wheel climbs
//! the bump and the pump takes away the extra force the squeezed spring would
//! have put into the body. The controller holds the body to a calm reference
//! (the road with its bumps smoothed away) in height, pitch and roll, and
//! answers braking and cornering forces before the body leans.
//!
//! It is no magic carpet. Every pump has a force limit and a lag, a wheel can
//! only push, travel ends at the rubber stop, and as a wheel nears the end of
//! its travel the reference gives way, so the car still follows real hills.

use super::G;
use crate::math::smoothstep;
use bevy_math::{Mat3, Quat, Vec3};

/// One car's active suspension: its limits, and what it is doing now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelRide {
    /// Rate of the soft air springs (N/m).
    pub air_n_m: f32,
    /// The most one pump pushes or pulls (N).
    pub pump_n: f32,
    /// Time a pump takes to follow an order (s).
    pub lag_s: f32,
    /// How far the parked, empty car kneels to let people in (m).
    pub kneel_m: f32,
    /// Off: the pumps coast and only springs and a light damper are left.
    pub on: bool,
    /// Live force of each pump (N, up on the body).
    pub pump: [f32; 4],
    /// Reference height, forward slope and side slope, and their rates.
    path: Option<([f32; 3], [f32; 3])>,
    kneel: f32,
    /// Everything but the suspension that pushed the body last tick.
    outside: (Vec3, Vec3),
}

/// What the wheels and the body are doing this tick.
pub(super) struct Ride<'a> {
    pub dt: f32,
    pub mass: f32,
    /// Moment of inertia for pitch and for roll.
    pub inertia: [f32; 2],
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang: Vec3,
    /// Wheel centres at rest, from the middle of the car.
    pub hubs: [Vec3; 4],
    /// Height of the ground under each wheel (its lowest reach in the air).
    pub ground: [f32; 4],
    pub touching: [bool; 4],
    /// Squeeze of each strut from its free length, and how fast it changes.
    pub squeeze: &'a [f32; 4],
    pub speed: [f32; 4],
    pub sag: f32,
    pub travel: [f32; 4],
    pub wheel_radius: f32,
    /// Nobody aboard and standing still.
    pub parked: bool,
}

impl LevelRide {
    #[must_use]
    pub fn new(air_n_m: f32, pump_n: f32) -> Self {
        Self {
            air_n_m,
            pump_n,
            lag_s: 0.004,
            kneel_m: 0.05,
            on: true,
            pump: [0.0; 4],
            path: None,
            kneel: 0.0,
            outside: (Vec3::ZERO, Vec3::ZERO),
        }
    }

    /// The same suspension with everything at rest.
    #[must_use]
    pub fn reset(self) -> Self {
        Self { pump: [0.0; 4], path: None, kneel: 0.0, outside: (Vec3::ZERO, Vec3::ZERO), ..self }
    }

    /// Tell it what else pushed the body, so that it leans against braking and cornering.
    pub(super) fn note(&mut self, force: Vec3, torque: Vec3) {
        self.outside = (force, torque);
    }

    /// Force of spring, damper and pump at each wheel, without the rubber stops.
    pub(super) fn loads(&mut self, c: &Ride) -> [f32; 4] {
        let up = c.rot * Vec3::Y;
        let fwd = c.rot * Vec3::Z;
        let side = c.rot * Vec3::X;
        let carried = c.mass * G * 0.25;
        // the damper beside the pump is light: it only calms the wheel
        let damp = 0.12 * 2.0 * (self.air_n_m * c.mass * 0.25).sqrt();
        let spring: [f32; 4] = std::array::from_fn(|i| {
            if c.touching[i] {
                (carried + self.air_n_m * (c.squeeze[i] - c.sag) + damp * c.speed[i].clamp(-2.0, 2.0)).max(0.0)
            } else {
                0.0
            }
        });
        let down = if c.parked { self.kneel_m } else { 0.0 };
        self.kneel += (down - self.kneel).clamp(-0.06 * c.dt, 0.06 * c.dt);

        let mean = |f: &dyn Fn(usize) -> f32| (0..4).map(f).sum::<f32>() * 0.25;
        // pose of the body: height, forward slope, side slope
        let pose = [c.pos.y, fwd.y, side.y];
        let rate = [c.vel.y, c.ang.cross(fwd).y, c.ang.cross(side).y];
        let hub_y = mean(&|i| c.hubs[i].y);
        let (zz, xx) = (mean(&|i| c.hubs[i].z.powi(2)), mean(&|i| c.hubs[i].x.powi(2)));
        let flat = mean(&|i| c.ground[i]);
        let road = [
            flat + c.wheel_radius - hub_y - self.kneel,
            mean(&|i| (c.ground[i] - flat) * c.hubs[i].z) / zz.max(0.1),
            mean(&|i| (c.ground[i] - flat) * c.hubs[i].x) / xx.max(0.1),
        ];
        if !c.touching.contains(&true) {
            // in the air: take the body as it comes, and land from there
            self.path = None;
            self.pump = [0.0; 4];
            return [0.0; 4];
        }
        let (mut at, mut going) = self.path.unwrap_or((pose, rate));
        // how much of its travel the worst wheel has used up
        let used = (0..4)
            .map(|i| (c.squeeze[i] - c.sag + self.kneel).abs() / c.travel[i].max(0.02))
            .fold(0.0, f32::max);
        let w = 1.6 + 12.0 * smoothstep(0.55, 1.0, used);
        let mut pull = [0.0; 3];
        for k in 0..3 {
            pull[k] = w * w * (road[k] - at[k]) - 2.0 * w * going[k];
            going[k] += pull[k] * c.dt;
            at[k] += going[k] * c.dt;
        }
        self.path = Some((at, going));

        // the push that puts the body on the reference
        let (stiff, calm) = (9.0f32, 2.0 * 0.95 * 9.0);
        let want: [f32; 3] =
            std::array::from_fn(|k| pull[k] + stiff * stiff * (at[k] - pose[k]) + calm * (going[k] - rate[k]));
        let (f, t) = self.outside;
        let need = Vec3::new(
            c.mass * (G * up.y + want[0]) - f.dot(up),
            c.inertia[0] * want[1] - t.cross(fwd).dot(up),
            c.inertia[1] * want[2] - t.cross(side).dot(up),
        );
        let order = share(need, &c.hubs, |i| {
            if c.touching[i] {
                ((spring[i] - self.pump_n).max(0.0), spring[i] + self.pump_n)
            } else {
                (0.0, 0.0)
            }
        });
        let follow = 1.0 - (-c.dt / self.lag_s).exp();
        std::array::from_fn(|i| {
            let wish = if self.on { order[i] - spring[i] } else { 0.0 };
            self.pump[i] += (wish - self.pump[i]) * follow;
            (spring[i] + self.pump[i]).max(0.0)
        })
    }
}

/// Share a lift, a pitching and a rolling moment among the wheels as evenly as
/// can be, each within its limits; what one wheel cannot give the others take.
fn share(need: Vec3, hubs: &[Vec3; 4], limits: impl Fn(usize) -> (f32, f32)) -> [f32; 4] {
    let arm = |i: usize| Vec3::new(1.0, hubs[i].z, hubs[i].x);
    let bounds: [(f32, f32); 4] = std::array::from_fn(limits);
    let mut out = [0.0f32; 4];
    let mut fixed = bounds.map(|b| b.1 <= b.0);
    for _ in 0..4 {
        let mut left = need;
        // a trace of slack keeps two or three wheels solvable
        let mut m = Mat3::from_diagonal(Vec3::splat(1e-3));
        for i in 0..4 {
            let a = arm(i);
            if fixed[i] {
                left -= a * out[i];
            } else {
                m += Mat3::from_cols(a * a.x, a * a.y, a * a.z);
            }
        }
        if fixed.iter().all(|&f| f) {
            break;
        }
        let y = m.inverse() * left;
        let mut over = false;
        for i in 0..4 {
            if !fixed[i] {
                let f = arm(i).dot(y);
                out[i] = f.clamp(bounds[i].0, bounds[i].1);
                if out[i] != f {
                    fixed[i] = true;
                    over = true;
                }
            }
        }
        if !over {
            break;
        }
    }
    out
}
