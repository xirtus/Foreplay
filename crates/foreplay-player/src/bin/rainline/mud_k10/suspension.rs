// SPDX-License-Identifier: MPL-2.0
//! Lifted K10703 hardpoints and live axle mechanics from Causeway's native `k10.rs`.

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_physics::{RayHit3D, vehicle::RaycastVehicle};
use serde::{Deserialize, Serialize};

use super::K10Pose;

pub(super) const CG_HEIGHT: f32 = 0.96;
const TRACK: f32 = 1.742;
const WHEELBASE: f32 = 2.9845;
pub(super) const RADIUS: f32 = 0.4445;
const DROOP: f32 = 0.12;
pub(super) const CG: Vec3 = Vec3::new(0.0, CG_HEIGHT, WHEELBASE * 0.38);

fn side(index: usize) -> f32 {
    [-1.0, 1.0][index % 2]
}

fn station(index: usize) -> f32 {
    if index < 2 { 0.0 } else { WHEELBASE }
}

pub fn hub(index: usize) -> Vec3 {
    Vec3::new(side(index) * TRACK * 0.5, RADIUS, station(index))
}

fn shock(index: usize) -> (Vec3, Vec3) {
    let s = side(index);
    if index < 2 {
        (
            Vec3::new(s * 0.470, 0.409, 0.100),
            Vec3::new(s * 0.423, 0.940, 0.280),
        )
    } else {
        (
            Vec3::new(s * 0.572, 0.409, WHEELBASE + s * 0.100),
            Vec3::new(s * 0.525, 0.947, WHEELBASE + s * 0.280),
        )
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Suspension {
    travel_m: [f32; 4],
    shock_length_m: [f32; 4],
    beam: [Mat4; 2],
}

impl Suspension {
    pub(super) fn validate_checkpoint(&self) -> Result<(), String> {
        if self.travel_m.iter().any(|v| !v.is_finite())
            || self.shock_length_m.iter().any(|v| !v.is_finite())
            || self
                .beam
                .iter()
                .any(|matrix| matrix.to_cols_array().iter().any(|v| !v.is_finite()))
        {
            return Err("Rainline K10 save contains an invalid suspension".into());
        }
        Ok(())
    }

    pub(super) fn travel(&self) -> [f32; 4] {
        self.travel_m
    }

    pub(super) fn configure(chassis: &mut RaycastVehicle) -> Self {
        chassis.mass = 2220.0;
        chassis.inertia_diag = Vec3::new(4800.0, 5180.0, 1310.0);
        chassis.feel.max_steer_angle_deg = 30.0;
        chassis.feel.engine_force = 10000.0;
        chassis.feel.brake_force = 20700.0;
        for (index, wheel) in chassis.wheel_configs.iter_mut().enumerate() {
            wheel.mount_local = hub(index) - CG + Vec3::Y * 0.48;
            wheel.is_driven = true;
            wheel.wheel_radius = RADIUS;
            wheel.suspension_rest_length = 0.48 + DROOP;
            wheel.suspension_travel = 0.32;
        }
        Self {
            travel_m: [0.0; 4],
            shock_length_m: std::array::from_fn(|i| {
                let (a, b) = shock(i);
                a.distance(b)
            }),
            beam: [Mat4::IDENTITY; 2],
        }
    }

    pub(super) fn reactions(
        &mut self,
        dt: f32,
        chassis: &RaycastVehicle,
        hits: &[Option<RayHit3D>; 4],
    ) -> [f32; 4] {
        let old = self.shock_length_m;
        self.travel_m = hits
            .map(|hit| hit.map_or(-DROOP, |h| (0.48 + RADIUS - h.distance).clamp(-DROOP, 0.20)));
        self.beam = [beam_pose(0, &self.travel_m), beam_pose(2, &self.travel_m)];
        std::array::from_fn(|i| {
            let front = i < 2;
            let travel = self.travel_m[i];
            let (a, b) = shock(i);
            let lower = self.beam[i / 2].transform_point3(a);
            let length = lower.distance(b);
            self.shock_length_m[i] = length;
            let velocity = ((old[i] - length) / dt).clamp(-4.0, 4.0);
            let damping = match (front, velocity > 0.0) {
                (true, true) => 2850.0,
                (true, false) => 4350.0,
                (false, true) => 2000.0,
                (false, false) => 3050.0,
            };
            let other = self.travel_m[i ^ 1];
            let roll = (travel - other) * if front { 9700.0 } else { 3900.0 };
            let seat = (travel + other) * 0.5 + (travel - other) * pad(i) / TRACK;
            let stop = (seat - 0.100).max(0.0) * 185000.0;
            let spring = if front {
                46000.0 * travel
            } else {
                34000.0 * travel + 20000.0 * (seat - 0.075).max(0.0)
            };
            let preload = chassis.mass * 9.81 * 0.5 * if front { 0.62 } else { 0.38 };
            (preload + spring + velocity * damping * (b.y - lower.y) / length + roll + stop)
                .max(0.0)
        })
    }

    pub(super) fn update_mounts(&self, chassis: &mut RaycastVehicle) {
        for (i, wheel) in chassis.wheel_configs.iter_mut().enumerate() {
            let p = self.beam[i / 2].transform_point3(hub(i)) - CG;
            wheel.mount_local.x = p.x;
            wheel.mount_local.z = p.z;
        }
    }

    pub(super) fn pose(&self, chassis: &RaycastVehicle) -> K10Pose {
        let body = Mat4::from_rotation_translation(
            chassis.rotation,
            chassis.position - chassis.rotation * CG,
        );
        let mut travel = self.travel_m;
        let mut beam = self.beam;
        // Reproject the axles to the existing contact planes at the integrated chassis pose.
        for _ in 0..3 {
            for (i, wheel) in chassis.wheel_states.iter().enumerate() {
                if wheel.grounded {
                    let center = (body * beam[i / 2]).transform_point3(hub(i));
                    let projected = (center - wheel.contact_point).dot(wheel.contact_normal);
                    travel[i] = (travel[i]
                        + (RADIUS - projected) / wheel.contact_normal.dot(chassis.up()).max(0.5))
                    .clamp(-DROOP, 0.20);
                }
            }
            beam = [beam_pose(0, &travel), beam_pose(2, &travel)];
        }
        let axles = beam.map(|local| body * local);
        let wheels = std::array::from_fn(|i| {
            let wheel = chassis.wheel_states[i];
            axles[i / 2]
                * Mat4::from_translation(hub(i))
                * Mat4::from_rotation_y(wheel.steer_angle_rad)
                * Mat4::from_rotation_x(-wheel.spin_angle_rad)
        });
        K10Pose {
            body,
            wheels,
            axles,
        }
    }
}

fn half(index: usize) -> f32 {
    if index < 2 { 0.574 } else { 0.638 }
}

fn pad(index: usize) -> f32 {
    if index < 2 { 0.401 } else { 0.503 }
}

fn leaf_chord(half_m: f32, rise_m: f32) -> f32 {
    (half_m * half_m + 0.118_f32.powi(2) - (0.118 - rise_m).powi(2))
        .max(0.0)
        .sqrt()
        - half_m
}

fn beam_pose(i: usize, travel: &[f32; 4]) -> Mat4 {
    let average = (travel[i] + travel[i + 1]) * 0.5;
    let tilt = (travel[i + 1] - travel[i]) / TRACK;
    let p = pad(i);
    let a = leaf_chord(half(i), average - p * tilt);
    let b = leaf_chord(half(i), average + p * tilt);
    let skew = (b - a) / (2.0 * p);
    let axis = Vec3::new((1.0 - tilt * tilt - skew * skew).sqrt(), tilt, skew);
    let rotation = Quat::from_xyzw(0.0, -axis.z, axis.y, 1.0 + axis.x).normalize();
    let pivot = Vec3::new(0.0, RADIUS, station(i));
    Mat4::from_rotation_translation(
        rotation,
        pivot + Vec3::new(0.0, average, (a + b) * 0.5) - rotation * pivot,
    )
}
