// SPDX-License-Identifier: MPL-2.0
//! Kotor K10 transfer, coupled differentials and finite-inertia tire contact.
//! Mirrors the native Causeway `k10_drive.rs` powertrain and shared tire grip step.

use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::causal_field::GaussianKernel3;
use foreplay_physics::{
    RayHit3D,
    vehicle::{RaycastVehicle, VehicleInput},
};
use serde::{Deserialize, Serialize};

use super::{K10Contact, PowderContact, STEP_S, suspension::RADIUS, terrain, transfer::Range};

const INERTIA: f32 = 5.7;
const FINAL: f32 = 3.73;
const EFFICIENCY: f32 = 0.86;
const GEARS: [f32; 4] = [6.55, 3.58, 1.70, 1.00];
const FOOTPRINT_LONG_M: f32 = 0.135;
const FOOTPRINT_WIDE_M: f32 = 0.092;
// Speed gates follow Eaton's mechanical G80 locking differential description.
const REAR_LOCK_DIFFERENCE_RAD_S: f32 = 100.0 * std::f32::consts::TAU / 60.0;
const REAR_LOCK_MAX_SPEED_MPS: f32 = 20.0 * 0.44704;
const REAR_LOCK_CAPACITY_NM: f32 = 1800.0;

#[derive(Clone, Default, Serialize, Deserialize)]
struct RearLocker {
    engaged: bool,
    clutch: f32,
    transfer_nm: f32,
}

impl RearLocker {
    fn step(&mut self, spin: &mut [f32; 4], vehicle_speed: f32, throttle: f32) {
        let difference = spin[2] - spin[3];
        let powered = throttle.abs() > 0.055 && vehicle_speed.abs() < REAR_LOCK_MAX_SPEED_MPS;
        self.engaged = powered && (self.engaged || difference.abs() >= REAR_LOCK_DIFFERENCE_RAD_S);
        let target = if self.engaged { 1.0 } else { 0.0 };
        self.clutch += (target - self.clutch).clamp(-STEP_S / 0.13, STEP_S / 0.10);
        // Equal and opposite axle impulse. Limit clutch torque and never pass
        // through equal speed. The clutch can dissipate relative motion only.
        let capacity = REAR_LOCK_CAPACITY_NM * self.clutch * STEP_S;
        let impulse = (0.5 * INERTIA * difference).clamp(-capacity, capacity);
        spin[2] -= impulse / INERTIA;
        spin[3] += impulse / INERTIA;
        self.transfer_nm = impulse / STEP_S;
    }
}

#[derive(Clone, Copy, Default)]
struct Soil {
    wetness: f32,
    depth_m: f32,
    compaction: f32,
    rut_m: f32,
    friction: f32,
    saturated_m: f32,
    bog_depth_m: f32,
    bearing_fraction: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Drive {
    pub range: Range,
    pub throttle: f32,
    pub rpm: f32,
    gear: usize,
    torque: [f32; 4],
    spin_rad_s: [f32; 4],
    angle: [f32; 4],
    roll: [f32; 4],
    shafts: [f32; 2],
    rear_locker: Option<RearLocker>,
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            range: Range::FourLow,
            throttle: 0.0,
            rpm: 720.0,
            gear: 0,
            torque: [0.0; 4],
            spin_rad_s: [0.0; 4],
            angle: [0.0; 4],
            roll: [0.0; 4],
            shafts: [0.0; 2],
            rear_locker: None,
        }
    }
}

impl Drive {
    pub(super) fn validate_checkpoint(&self) -> Result<(), String> {
        if self.gear >= 4
            || !self.throttle.is_finite()
            || !self.rpm.is_finite()
            || self.rpm < 0.0
            || [
                self.torque.as_slice(),
                self.spin_rad_s.as_slice(),
                self.angle.as_slice(),
                self.roll.as_slice(),
                self.shafts.as_slice(),
            ]
            .iter()
            .flat_map(|values| values.iter())
            .any(|value| !value.is_finite() || value.abs() > 1_000_000.0)
        {
            return Err("Rainline K10 save contains invalid drivetrain state".into());
        }
        if let Some(locker) = &self.rear_locker
            && (!locker.clutch.is_finite()
                || !locker.transfer_nm.is_finite()
                || !(0.0..=1.0).contains(&locker.clutch))
        {
            return Err("Rainline K10 save contains an invalid rear locker".into());
        }
        Ok(())
    }
}

fn source(range: Range, gear: usize, pedal: f32, carrier: f32) -> (f32, [f32; 4]) {
    let gear_ratio = if pedal < 0.0 { 6.09 } else { GEARS[gear] };
    let ratio = gear_ratio * range.ratio() * FINAL;
    let shaft_rpm = carrier.abs() * ratio * (30.0 / std::f32::consts::PI);
    let rpm = shaft_rpm.max(720.0);
    let clutch = (shaft_rpm / 720.0).clamp(0.0, 1.0);
    let torque = (323.0 - 0.000027 * (rpm - 2000.0).powi(2)).max(0.0)
        * ((3800.0 - rpm) / 540.0).clamp(0.0, 1.0);
    let crank = pedal * torque;
    let coast =
        -(1.0 - pedal.abs()).powi(2) * clutch * carrier.signum() * (18.0 + 0.014 * rpm).min(100.0);
    let wheels = range
        .split((crank + coast) * gear_ratio * EFFICIENCY)
        .map(|t| t * FINAL);
    (rpm, wheels)
}

fn footprint(hit: RayHit3D, tangent: Vec3, load: f32) -> Soil {
    let across = tangent.cross(hit.normal).normalize_or(Vec3::X);
    let kernel = GaussianKernel3::new(
        Vec3::ZERO,
        Vec3::new(FOOTPRINT_WIDE_M, 1.0, FOOTPRINT_LONG_M),
        Quat::IDENTITY,
    )
    .expect("fixed tire footprint radii");
    let compliance = 0.018 + (load / 300_000.0).clamp(0.012, 0.032);
    let mut sum = 0.0;
    let mut soil = Soil::default();
    for along in [-1.6, -0.8, 0.0, 0.8, 1.6] {
        for wide in [-1.35, 0.0, 1.35] {
            let u = along * FOOTPRINT_LONG_M;
            let v = wide * FOOTPRINT_WIDE_M;
            let site = hit.point + tangent * u + across * v;
            let field = terrain(site.xz());
            let error = ((site.y - field.height_m) * hit.normal.y).abs();
            if error >= compliance {
                continue;
            }
            let weight = kernel
                .weight_within_three_sigma(Vec3::new(v, 0.0, u))
                .unwrap_or(0.0) as f32
                * (1.0 - error / compliance).powi(2);
            soil.wetness += field.wetness * weight;
            soil.depth_m += field.water_depth_m * weight;
            soil.rut_m += field.rut_m * weight;
            soil.compaction += field.compaction * weight;
            soil.friction += field.friction * weight;
            soil.saturated_m += field.saturated_substrate_m * weight;
            soil.bog_depth_m += field.bog_water_depth_m * weight;
            soil.bearing_fraction += field.bearing_fraction * weight;
            sum += weight;
        }
    }
    let inv = sum.max(1e-6).recip();
    Soil {
        wetness: soil.wetness * inv,
        depth_m: soil.depth_m * inv,
        compaction: soil.compaction * inv,
        rut_m: soil.rut_m * inv,
        friction: soil.friction * inv,
        saturated_m: soil.saturated_m * inv,
        bog_depth_m: soil.bog_depth_m * inv,
        bearing_fraction: soil.bearing_fraction * inv,
    }
}

#[derive(Clone, Copy)]
pub(super) struct TireForce {
    pub(crate) contact: K10Contact,
    pub(crate) tangent: Vec3,
    pub(crate) across: Vec3,
    pub(crate) longitudinal_force: f32,
    pub(crate) lateral_force: f32,
    pub(crate) slip_angle: f32,
    pub(crate) rolling_loss: f32,
}

impl Drive {
    pub(super) fn fit_rear_locker(&mut self) {
        self.rear_locker.get_or_insert_with(RearLocker::default);
    }

    pub(super) fn rear_locker_state(&self) -> (bool, f32) {
        self.rear_locker
            .as_ref()
            .map_or((false, 0.0), |locker| (locker.engaged, locker.transfer_nm))
    }

    pub(super) fn tread_speed_mps(&self) -> [f32; 4] {
        self.spin_rad_s.map(|spin| spin * RADIUS)
    }

    pub(super) fn request_range(&mut self, chassis: &mut RaycastVehicle, next: Range) -> bool {
        if !self
            .range
            .shift(next, chassis.forward_speed(), self.throttle.abs())
        {
            return false;
        }
        for (index, wheel) in chassis.wheel_configs.iter_mut().enumerate() {
            wheel.is_driven = index >= 2 || next.four_wheel_drive();
        }
        true
    }

    pub(super) fn forces(
        &mut self,
        chassis: &RaycastVehicle,
        hits: [Option<RayHit3D>; 4],
        load: [f32; 4],
        input: VehicleInput,
        cake: [f32; 4],
        powder: Option<&dyn Fn(Vec2) -> PowderContact>,
    ) -> [Option<TireForce>; 4] {
        use std::array::from_fn;
        self.throttle = input.throttle;
        let carrier = (self.spin_rad_s[2] + self.spin_rad_s[3]) * 0.5;
        (self.rpm, self.torque) = source(self.range, self.gear, input.throttle, carrier);
        let (left, right) = chassis.compute_ackermann_angles(input.steer);
        self.roll = [0.0; 4];
        from_fn(|i| {
            let hit = hits[i]?;
            let brake_limit = brake_torque_limit(chassis, input, i);
            let free = self.spin_rad_s[i] + self.torque[i] * STEP_S / INERTIA;
            let brake = -(free * INERTIA / STEP_S).clamp(-brake_limit, brake_limit);
            let f =
                Quat::from_axis_angle(chassis.up(), [left, right, 0.0, 0.0][i]) * chassis.forward();
            let tangent = (f - hit.normal * f.dot(hit.normal)).normalize_or(f);
            let across = tangent.cross(hit.normal).normalize_or(chassis.right());
            let velocity = chassis.linear_velocity
                + chassis.angular_velocity.cross(hit.point - chassis.position);
            let speed = velocity.dot(tangent);
            let lateral = velocity.dot(across);
            let normal_n = load[i];
            let slip_mps = RADIUS * self.spin_rad_s[i] - speed;
            let snow = powder
                .map(|sample| sample(hit.point.xz()))
                .filter(|snow| snow.depth_m > 0.03);
            let soil = if snow.is_some() {
                Soil::default()
            } else {
                footprint(hit, tangent, normal_n)
            };
            let mud = ((soil.wetness - 0.30) * 1.25 + soil.depth_m * 2.1).clamp(0.0, 1.0);
            let gravel = 1.0 - mud;
            let pressure = normal_n / 0.095;
            let yield_fraction = (soil.saturated_m / 0.43).clamp(0.0, 1.0);
            let strength = (26_000.0 + soil.compaction * 44_000.0)
                * (1.0 - soil.wetness * 0.42)
                * (1.0 - 0.38 * yield_fraction);
            let mut sink_m = ((pressure / strength).sqrt() * 0.042 + soil.rut_m * 0.55)
                .min(0.117 + 0.080 * yield_fraction)
                * mud;
            let water_fraction = (soil.depth_m / 0.24).clamp(0.0, 1.0);
            let native_mu = 0.79 - 0.09 * gravel - 0.34 * mud - 0.105 * soil.wetness
                + 0.11 * soil.compaction * mud;
            // The Kotor patch keeps its wet load response while taking locally
            // varying material grip from the same Causal Field as the tread splats.
            let soft_mu = ((0.78 * native_mu + 0.22 * soil.friction)
                * (1.0 - 0.11 * mud * (slip_mps.abs() / 3.5).min(1.0))
                * (1.0 - water_fraction * 0.21 - 0.12 * yield_fraction))
                .clamp(0.18, 1.04);
            let gravel_mu = 0.66 - 0.15 * water_fraction;
            let surface_mu = soft_mu + (gravel_mu - soft_mu) * soil.bearing_fraction;
            // Packed tread loses more bite on firm ground than it does in the
            // already low-grip submerged clay. Shedding the layer restores it.
            let cake = cake[i].clamp(0.0, 1.0);
            let mut mu = surface_mu * tread_grip_scale(cake, water_fraction);
            let mut rolling = (0.020
                + 0.019 * gravel
                + sink_m * (1.18 - 0.50 * yield_fraction) * (1.0 - 0.68 * soil.bearing_fraction)
                + water_fraction
                    * (0.068 + speed.abs().min(8.0) * 0.018 + lateral.abs().min(3.0) * 0.027)
                + 0.014 * yield_fraction
                + 0.019 * soil.bog_depth_m
                + 0.0035 * cake)
                .max(0.008);
            if let Some(snow) = snow {
                let packing = ((snow.density_kg_m3 - 120.0) / 320.0).clamp(0.0, 1.0);
                let trench = (snow.depth_m - snow.support_m).max(0.0);
                sink_m = trench.min(0.92);
                mu = (0.46 + 0.26 * packing - 0.16 * trench - 0.045 * slip_mps.abs().min(2.0))
                    .clamp(0.23, 0.72);
                rolling = 0.026 + 0.103 * trench * (1.0 - 0.55 * packing);
            }
            self.roll[i] = normal_n * rolling * (speed / 0.24).clamp(-1.0, 1.0);

            let stiffness = 8500.0;
            let slip_next = slip_mps + (self.torque[i] + brake) * STEP_S * RADIUS / INERTIA;
            let brake_hold = (speed * chassis.mass / (4.0 * STEP_S))
                .clamp(-brake_limit / RADIUS, brake_limit / RADIUS);
            let mut drive_force =
                stiffness * slip_next / (1.0 + stiffness * STEP_S * RADIUS * RADIUS / INERTIA);
            if brake_limit > 0.0
                && drive_force * speed <= 0.0
                && drive_force.abs() < brake_hold.abs()
            {
                drive_force = -brake_hold;
            }
            let slip_angle = (-lateral).atan2(speed.abs().max(1.0));
            let mut feel = chassis.feel;
            feel.lateral_grip = mu;
            let stop_force = lateral.abs() * chassis.mass / (4.0 * STEP_S);
            let mut lateral_force = feel
                .pacejka_lite_lateral_force(normal_n, slip_angle, i >= 2, input.handbrake)
                .clamp(-stop_force, stop_force);
            let budget = mu * normal_n;
            let demand = drive_force.hypot(lateral_force);
            if demand > budget {
                let scale = budget / demand;
                drive_force *= scale;
                lateral_force *= scale;
            }
            let slip_work_j =
                (drive_force.abs() * slip_mps.abs() + (lateral_force * lateral).abs()) * STEP_S;
            Some(TireForce {
                contact: K10Contact {
                    position: hit.point,
                    normal: hit.normal,
                    velocity,
                    load_n: normal_n,
                    water_depth_m: soil.depth_m,
                    wetness: soil.wetness,
                    mud,
                    mu,
                    sink_m,
                    slip_mps,
                    slip_ratio: slip_mps
                        / speed
                            .abs()
                            .max((self.spin_rad_s[i] * RADIUS).abs())
                            .max(0.25),
                    slip_work_j,
                },
                tangent,
                across,
                longitudinal_force: drive_force,
                lateral_force,
                slip_angle,
                rolling_loss: self.roll[i],
            })
        })
    }

    pub(super) fn apply(&mut self, chassis: &mut RaycastVehicle, input: VehicleInput) {
        for (i, wheel) in chassis.wheel_states.iter().enumerate() {
            let road = wheel.longitudinal_force * RADIUS;
            let predicted = self.spin_rad_s[i] + (self.torque[i] - road) * STEP_S / INERTIA;
            let cap = brake_torque_limit(chassis, input, i);
            let brake = -(predicted * INERTIA / STEP_S).clamp(-cap, cap);
            self.spin_rad_s[i] = predicted + brake * STEP_S / INERTIA;
        }
        let driven = if self.range.four_wheel_drive() { 4 } else { 2 };
        let carrier_before = self.shafts[1] / FINAL;
        let carrier_free = self.spin_rad_s[4 - driven..].iter().sum::<f32>() / driven as f32;
        let ratio = FINAL
            * self.range.ratio()
            * if input.throttle < 0.0 {
                6.09
            } else {
                GEARS[self.gear]
            };
        let reflected = 0.23 * ratio.powi(2);
        let reaction =
            (carrier_before - carrier_free) * reflected / (INERTIA * driven as f32 + reflected);
        for wheel in &mut self.spin_rad_s[4 - driven..] {
            *wheel += reaction;
        }
        if self.range.four_wheel_drive() {
            let [fl, fr, rl, rr] = self.spin_rad_s;
            let difference = (fl + fr - rl - rr) * 0.25;
            for (i, spin) in self.spin_rad_s.iter_mut().enumerate() {
                *spin += if i < 2 { -difference } else { difference };
            }
        }
        if let Some(locker) = &mut self.rear_locker {
            locker.step(
                &mut self.spin_rad_s,
                chassis.forward_speed(),
                input.throttle,
            );
        }
        for (i, wheel) in chassis.wheel_states.iter_mut().enumerate() {
            self.angle[i] += self.spin_rad_s[i] * STEP_S;
            wheel.spin_angle_rad = self.angle[i];
        }
        self.shafts = std::array::from_fn(|i| {
            (self.spin_rad_s[2 * i] + self.spin_rad_s[2 * i + 1]) * FINAL * 0.5
        });
    }
}

pub(crate) fn tread_grip_scale(cake: f32, water_fraction: f32) -> f32 {
    1.0 - cake * (0.026 + 0.114 * (1.0 - water_fraction).powi(2))
}

fn brake_torque_limit(chassis: &RaycastVehicle, input: VehicleInput, i: usize) -> f32 {
    let handbrake = if input.handbrake && i >= 2 { 1.0 } else { 0.0 };
    (input.brake + handbrake).min(1.0) * chassis.feel.brake_force * 0.25 * RADIUS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mud_k10_packed_tread_reduces_grip_until_the_cake_clears() {
        assert!((tread_grip_scale(1.0, 0.0) - 0.86).abs() < 1e-6);
        assert!((tread_grip_scale(1.0, 1.0) - 0.974).abs() < 1e-6);
        assert!(tread_grip_scale(0.2, 0.0) > tread_grip_scale(1.0, 0.0));
        assert_eq!(tread_grip_scale(0.0, 0.0), 1.0);
    }

    #[test]
    fn mud_k10_rear_locker_is_speed_gated_and_conserves_axle_momentum() {
        let mut locker = RearLocker::default();
        let mut spin = [7.0, 3.0, 9.0, 0.0];
        locker.step(&mut spin, 1.0, 0.7);
        assert!(!locker.engaged && locker.transfer_nm == 0.0);
        spin[2] = 12.0;
        locker.step(&mut spin, REAR_LOCK_MAX_SPEED_MPS + 1.0, 0.7);
        assert!(!locker.engaged && locker.transfer_nm == 0.0);
        let [front_left, front_right] = [spin[0], spin[1]];
        let sum = spin[2] + spin[3];
        let energy = spin[2].powi(2) + spin[3].powi(2);
        for _ in 0..32 {
            locker.step(&mut spin, 1.0, 0.7);
        }
        assert!(locker.engaged);
        assert_eq!([spin[0], spin[1]], [front_left, front_right]);
        assert!((spin[2] + spin[3] - sum).abs() < 5e-6);
        assert!((spin[2] - spin[3]).abs() < 1e-5);
        assert!(spin[2].powi(2) + spin[3].powi(2) < energy);
        for _ in 0..32 {
            locker.step(&mut spin, 1.0, 0.0);
        }
        assert!(!locker.engaged && locker.clutch == 0.0);
    }

    #[test]
    fn mud_k10_preserves_low_range_torque_and_coupled_carriers() {
        let high = source(Range::FourHigh, 0, 0.5, 0.0).1;
        let low = source(Range::FourLow, 0, 0.5, 0.0).1;
        assert!((low[0] / high[0] - 2.61).abs() < 0.0001);
        assert_eq!(source(Range::TwoHigh, 0, 1.0, 0.0).1[0], 0.0);
        let mut drive = Drive {
            spin_rad_s: [18.0, 12.0, 10.0, 8.0],
            ..Default::default()
        };
        let mut chassis = RaycastVehicle::default();
        drive.apply(&mut chassis, VehicleInput::default());
        let [fl, fr, rl, rr] = drive.spin_rad_s;
        assert!(((fl + fr) - (rl + rr)).abs() < 0.00001);
        assert!((fl - fr - 6.0).abs() < 0.00001);
        assert!((rl - rr - 2.0).abs() < 0.00001);
    }
}
