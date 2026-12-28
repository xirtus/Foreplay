//! 4-Wheel Raycast Vehicle Suspension & Handling (`foreplay-physics::vehicle`).
//!
//! Deterministic, rollback-safe 4-wheel raycast vehicle physics featuring:
//! - Spring-damper raycast suspension against [`PhysicsWorldState`]
//! - Ackermann front-axle steering geometry
//! - Longitudinal engine acceleration, braking, reverse, rolling resistance, and drag
//! - Pacejka-lite lateral tire grip with rear-axle handbrake drift multiplier
//! - `foreplay-ir::FeelSpecKnob` live tuning export & application
//! - Bit-exact rollback snapshot and canonical FNV-1a state hashing
//!
//! Coordinate convention (matching Godot 4 & Bevy): `-Z` forward, `+X` right, `+Y` up.

use crate::PhysicsWorldState;
use bevy_math::{Quat, Vec3};
use foreplay_core::det_math::{det_atan, det_atan2, det_quat_from_axis_angle, det_sin, det_tan};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

/// Per-wheel static geometry and suspension configuration.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WheelConfig {
    /// Local hardpoint mount position relative to chassis center of mass (`-Z` forward, `+X` right).
    pub mount_local: Vec3,
    /// Unloaded suspension rest length in meters.
    pub suspension_rest_length: f32,
    /// Maximum suspension compression travel in meters.
    pub suspension_travel: f32,
    /// Tire radius in meters.
    pub wheel_radius: f32,
    /// Whether this wheel steers via Ackermann geometry.
    pub is_steerable: bool,
    /// Whether this wheel receives engine drive torque.
    pub is_driven: bool,
    /// Whether this wheel is affected by the handbrake drift grip reduction.
    pub is_handbrake: bool,
}

impl WheelConfig {
    /// Standard 4-wheel passenger/rally layout (`[FL, FR, RL, RR]`, rear-wheel handbrake, AWD).
    #[must_use]
    pub const fn standard_four_wheel() -> [Self; 4] {
        [
            // Front-Left
            Self {
                mount_local: Vec3::new(-0.85, 0.25, -1.35),
                suspension_rest_length: 0.45,
                suspension_travel: 0.35,
                wheel_radius: 0.34,
                is_steerable: true,
                is_driven: true,
                is_handbrake: false,
            },
            // Front-Right
            Self {
                mount_local: Vec3::new(0.85, 0.25, -1.35),
                suspension_rest_length: 0.45,
                suspension_travel: 0.35,
                wheel_radius: 0.34,
                is_steerable: true,
                is_driven: true,
                is_handbrake: false,
            },
            // Rear-Left
            Self {
                mount_local: Vec3::new(-0.85, 0.25, 1.35),
                suspension_rest_length: 0.45,
                suspension_travel: 0.35,
                wheel_radius: 0.34,
                is_steerable: false,
                is_driven: true,
                is_handbrake: true,
            },
            // Rear-Right
            Self {
                mount_local: Vec3::new(0.85, 0.25, 1.35),
                suspension_rest_length: 0.45,
                suspension_travel: 0.35,
                wheel_radius: 0.34,
                is_steerable: false,
                is_driven: true,
                is_handbrake: true,
            },
        ]
    }
}

/// Live per-wheel contact, suspension, and tire-force telemetry.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WheelState {
    /// Whether the wheel raycast hit a drivable surface on the last step.
    pub grounded: bool,
    /// Current suspension compression in meters (`0.0..=suspension_travel`).
    pub compression: f32,
    /// Previous step's suspension compression for damper velocity calculation.
    pub prev_compression: f32,
    /// Current steering yaw angle in radians (positive = left turn).
    pub steer_angle_rad: f32,
    /// Visual wheel spin angle in radians.
    pub spin_angle_rad: f32,
    /// World-space contact point when grounded.
    pub contact_point: Vec3,
    /// World-space contact surface normal when grounded.
    pub contact_normal: Vec3,
    /// Normal suspension load force in Newtons.
    pub suspension_force: f32,
    /// Lateral tire force applied on the last step in Newtons.
    pub lateral_force: f32,
    /// Longitudinal tire force applied on the last step in Newtons.
    pub longitudinal_force: f32,
    /// Tire slip angle in radians on the last step.
    pub slip_angle_rad: f32,
}

/// Per-frame driver control inputs for [`RaycastVehicle`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct VehicleInput {
    /// Accelerator / reverse throttle in `-1.0..=1.0` (`+1.0` forward, `-1.0` reverse).
    pub throttle: f32,
    /// Service brake pressure in `0.0..=1.0`.
    pub brake: f32,
    /// Steering input in `-1.0..=1.0` (`+1.0` left turn, `-1.0` right turn).
    pub steer: f32,
    /// Handbrake engagement (reduces rear lateral grip by `handbrake_drift_multiplier`).
    pub handbrake: bool,
}

/// Data-driven `FeelSpec` tuning parameters for [`RaycastVehicle`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct VehicleFeelSpec {
    /// Suspension spring stiffness (`N/m`).
    pub spring_stiffness: f32,
    /// Suspension rebound/compression damper rate (`N*s/m`).
    pub damper_rate: f32,
    /// Peak longitudinal engine drive force distributed across driven wheels (`N`).
    pub engine_force: f32,
    /// Peak longitudinal service brake force distributed across grounded wheels (`N`).
    pub brake_force: f32,
    /// Maximum front inner/base steering angle in degrees.
    pub max_steer_angle_deg: f32,
    /// Peak Pacejka-lite lateral grip coefficient (`mu`).
    pub lateral_grip: f32,
    /// Pacejka-lite stiffness factor `B` controlling cornering stiffness slope.
    pub pacejka_stiffness: f32,
    /// Pacejka-lite shape factor `C` controlling peak falloff curve.
    pub pacejka_shape: f32,
    /// Multiplier applied to rear lateral grip while handbrake is engaged (`0.05..=1.0`).
    pub handbrake_drift_multiplier: f32,
    /// Aerodynamic quadratic drag coefficient (`N / (m/s)^2`).
    pub drag_coefficient: f32,
    /// Rolling resistance coefficient (`N / (m/s)`).
    pub rolling_resistance: f32,
    /// Top forward speed cap (`m/s`).
    pub max_speed: f32,
}

impl Default for VehicleFeelSpec {
    fn default() -> Self {
        Self {
            spring_stiffness: 32_000.0,
            damper_rate: 4_200.0,
            engine_force: 12_000.0,
            brake_force: 18_000.0,
            max_steer_angle_deg: 32.0,
            lateral_grip: 1.35,
            pacejka_stiffness: 8.5,
            pacejka_shape: 1.35,
            handbrake_drift_multiplier: 0.28,
            drag_coefficient: 0.42,
            rolling_resistance: 25.0,
            max_speed: 48.0,
        }
    }
}

impl VehicleFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s for live editor & agent tuning.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "vehicle.spring_stiffness".into(),
                intent: "Suspension coil spring stiffness controlling ride firmness".into(),
                unit: "N/m".into(),
                min: 8_000.0,
                max: 90_000.0,
                default_value: f64::from(self.spring_stiffness),
            },
            FeelSpecKnob {
                key: "vehicle.damper_rate".into(),
                intent: "Suspension shock absorber damping controlling bounce decay".into(),
                unit: "N*s/m".into(),
                min: 500.0,
                max: 15_000.0,
                default_value: f64::from(self.damper_rate),
            },
            FeelSpecKnob {
                key: "vehicle.engine_force".into(),
                intent: "Total longitudinal engine drive force across driven wheels".into(),
                unit: "N".into(),
                min: 2_000.0,
                max: 40_000.0,
                default_value: f64::from(self.engine_force),
            },
            FeelSpecKnob {
                key: "vehicle.brake_force".into(),
                intent: "Total longitudinal service braking force".into(),
                unit: "N".into(),
                min: 3_000.0,
                max: 50_000.0,
                default_value: f64::from(self.brake_force),
            },
            FeelSpecKnob {
                key: "vehicle.max_steer_angle_deg".into(),
                intent: "Maximum front wheel Ackermann steering angle".into(),
                unit: "deg".into(),
                min: 10.0,
                max: 55.0,
                default_value: f64::from(self.max_steer_angle_deg),
            },
            FeelSpecKnob {
                key: "vehicle.lateral_grip".into(),
                intent: "Peak Pacejka-lite lateral tire friction coefficient".into(),
                unit: "mu".into(),
                min: 0.3,
                max: 3.0,
                default_value: f64::from(self.lateral_grip),
            },
            FeelSpecKnob {
                key: "vehicle.pacejka_stiffness".into(),
                intent: "Pacejka-lite B stiffness factor controlling turn-in sharpness".into(),
                unit: "ratio".into(),
                min: 2.0,
                max: 18.0,
                default_value: f64::from(self.pacejka_stiffness),
            },
            FeelSpecKnob {
                key: "vehicle.pacejka_shape".into(),
                intent: "Pacejka-lite C shape factor controlling post-peak slip falloff".into(),
                unit: "ratio".into(),
                min: 0.8,
                max: 2.2,
                default_value: f64::from(self.pacejka_shape),
            },
            FeelSpecKnob {
                key: "vehicle.handbrake_drift_multiplier".into(),
                intent: "Rear tire lateral grip multiplier during handbrake drift".into(),
                unit: "ratio".into(),
                min: 0.05,
                max: 1.0,
                default_value: f64::from(self.handbrake_drift_multiplier),
            },
            FeelSpecKnob {
                key: "vehicle.drag_coefficient".into(),
                intent: "Quadratic aerodynamic drag coefficient".into(),
                unit: "N/(m/s)^2".into(),
                min: 0.05,
                max: 2.5,
                default_value: f64::from(self.drag_coefficient),
            },
        ]
    }

    /// Apply a live `FeelSpecKnob` update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "vehicle.spring_stiffness" => self.spring_stiffness = v.clamp(8_000.0, 90_000.0),
            "vehicle.damper_rate" => self.damper_rate = v.clamp(500.0, 15_000.0),
            "vehicle.engine_force" => self.engine_force = v.clamp(2_000.0, 40_000.0),
            "vehicle.brake_force" => self.brake_force = v.clamp(3_000.0, 50_000.0),
            "vehicle.max_steer_angle_deg" => self.max_steer_angle_deg = v.clamp(10.0, 55.0),
            "vehicle.lateral_grip" => self.lateral_grip = v.clamp(0.3, 3.0),
            "vehicle.pacejka_stiffness" => self.pacejka_stiffness = v.clamp(2.0, 18.0),
            "vehicle.pacejka_shape" => self.pacejka_shape = v.clamp(0.8, 2.2),
            "vehicle.handbrake_drift_multiplier" => {
                self.handbrake_drift_multiplier = v.clamp(0.05, 1.0);
            }
            "vehicle.drag_coefficient" => self.drag_coefficient = v.clamp(0.05, 2.5),
            _ => return false,
        }
        true
    }
    /// Evaluate Pacejka-lite lateral grip force for a wheel given `normal_load` and `slip_angle_rad`.
    #[must_use]
    pub fn pacejka_lite_lateral_force(
        &self,
        normal_load: f32,
        slip_angle_rad: f32,
        is_handbrake_wheel: bool,
        handbrake: bool,
    ) -> f32 {
        let grip_mult = if handbrake && is_handbrake_wheel {
            self.handbrake_drift_multiplier
        } else {
            1.0
        };
        let peak = normal_load.max(0.0) * self.lateral_grip * grip_mult;
        peak * det_sin(self.pacejka_shape * det_atan(self.pacejka_stiffness * slip_angle_rad))
    }
}

/// Bit-exact rollback snapshot of a [`RaycastVehicle`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct VehicleRollbackSnapshot {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub wheels: [WheelState; 4],
    pub tick: u64,
}

/// 4-wheel raycast suspension vehicle rigid body simulator.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct RaycastVehicle {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    /// Chassis mass in kilograms.
    pub mass: f32,
    /// Local-space diagonal moments of inertia `[Ix, Iy, Iz]` in `kg*m^2`.
    pub inertia_diag: Vec3,
    /// Raycast collision mask used against [`PhysicsWorldState`].
    pub collision_mask: u32,
    /// Static wheel configurations `[FL, FR, RL, RR]`.
    pub wheel_configs: [WheelConfig; 4],
    /// Live wheel states `[FL, FR, RL, RR]`.
    pub wheel_states: [WheelState; 4],
    /// Live tunable feel specification.
    pub feel: VehicleFeelSpec,
    /// Monotonic deterministic simulation tick counter.
    pub tick: u64,
}

impl Default for RaycastVehicle {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 0.85, 0.0), VehicleFeelSpec::default())
    }
}

impl RaycastVehicle {
    /// Construct a new 4-wheel raycast vehicle at `position`.
    #[must_use]
    pub fn new(position: Vec3, feel: VehicleFeelSpec) -> Self {
        let mass = 1_350.0_f32;
        // Solid box inertia for ~1.8m wide x 0.9m tall x 4.2m long chassis.
        let ix = mass * (0.9 * 0.9 + 4.2 * 4.2) / 12.0;
        let iy = mass * (1.8 * 1.8 + 4.2 * 4.2) / 12.0;
        let iz = mass * (1.8 * 1.8 + 0.9 * 0.9) / 12.0;
        Self {
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass,
            inertia_diag: Vec3::new(ix, iy, iz),
            collision_mask: 1,
            wheel_configs: WheelConfig::standard_four_wheel(),
            wheel_states: [WheelState::default(); 4],
            feel,
            tick: 0,
        }
    }

    /// World-space forward vector (`-Z` in local space).
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// World-space right vector (`+X` in local space).
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    /// World-space up vector (`+Y` in local space).
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    /// Forward speed along the chassis forward axis (`m/s`, negative when reversing).
    #[must_use]
    pub fn forward_speed(&self) -> f32 {
        self.linear_velocity.dot(self.forward())
    }

    /// Number of wheels currently touching a surface.
    #[must_use]
    pub fn grounded_wheel_count(&self) -> usize {
        self.wheel_states.iter().filter(|w| w.grounded).count()
    }

    /// Compute `(left_angle_rad, right_angle_rad)` using Ackermann steering geometry.
    ///
    /// Positive `steer_input` turns left (`+Y` yaw), so the left wheel is the inner wheel
    /// with a sharper turn angle than the right outer wheel.
    #[must_use]
    pub fn compute_ackermann_angles(&self, steer_input: f32) -> (f32, f32) {
        let clamped = steer_input.clamp(-1.0, 1.0);
        let base_rad = clamped * self.feel.max_steer_angle_deg.to_radians();
        if base_rad.abs() < 1e-5 {
            return (0.0, 0.0);
        }

        // Derive wheelbase L and front track width W from wheel mounts.
        let fl = self.wheel_configs[0].mount_local;
        let fr = self.wheel_configs[1].mount_local;
        let rl = self.wheel_configs[2].mount_local;
        let wheelbase = (rl.z - fl.z).abs().max(0.5);
        let track_width = (fr.x - fl.x).abs().max(0.4);

        let turn_radius = wheelbase / det_tan(base_rad.abs());
        let inner = det_atan(wheelbase / (turn_radius - track_width * 0.5).max(0.25));
        let outer = det_atan(wheelbase / (turn_radius + track_width * 0.5));

        if base_rad > 0.0 {
            // Turning left: left wheel is inner (larger +angle), right wheel is outer.
            (inner, outer)
        } else {
            // Turning right: right wheel is inner (larger -angle), left wheel is outer.
            (-outer, -inner)
        }
    }

    /// Evaluate Pacejka-lite lateral grip force for a wheel given `normal_load` and `slip_angle_rad`.
    #[must_use]
    pub fn pacejka_lite_lateral_force(
        &self,
        normal_load: f32,
        slip_angle_rad: f32,
        is_handbrake_wheel: bool,
        handbrake: bool,
    ) -> f32 {
        self.feel.pacejka_lite_lateral_force(
            normal_load,
            slip_angle_rad,
            is_handbrake_wheel,
            handbrake,
        )
    }

    /// Capture a bit-exact rollback snapshot of the vehicle's dynamic state.
    #[must_use]
    pub fn capture_snapshot(&self) -> VehicleRollbackSnapshot {
        VehicleRollbackSnapshot {
            position: self.position,
            rotation: self.rotation,
            linear_velocity: self.linear_velocity,
            angular_velocity: self.angular_velocity,
            wheels: self.wheel_states,
            tick: self.tick,
        }
    }

    /// Restore a previously captured rollback snapshot bit-for-bit.
    pub fn restore_snapshot(&mut self, snapshot: VehicleRollbackSnapshot) {
        self.position = snapshot.position;
        self.rotation = snapshot.rotation;
        self.linear_velocity = snapshot.linear_velocity;
        self.angular_velocity = snapshot.angular_velocity;
        self.wheel_states = snapshot.wheels;
        self.tick = snapshot.tick;
    }

    /// Compute a deterministic 64-bit FNV-1a state hash for rollback desync detection.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let write_u64 = |state: &mut u64, v: u64| {
            for b in v.to_le_bytes() {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let write_f32 = |state: &mut u64, v: f32| {
            let bits = if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            };
            write_u64(state, u64::from(bits));
        };
        let write_vec3 = |state: &mut u64, v: Vec3| {
            write_f32(state, v.x);
            write_f32(state, v.y);
            write_f32(state, v.z);
        };

        write_u64(&mut h, self.tick);
        write_vec3(&mut h, self.position);
        write_f32(&mut h, self.rotation.x);
        write_f32(&mut h, self.rotation.y);
        write_f32(&mut h, self.rotation.z);
        write_f32(&mut h, self.rotation.w);
        write_vec3(&mut h, self.linear_velocity);
        write_vec3(&mut h, self.angular_velocity);

        for w in &self.wheel_states {
            write_u64(&mut h, u64::from(w.grounded));
            write_f32(&mut h, w.compression);
            write_f32(&mut h, w.prev_compression);
            write_f32(&mut h, w.steer_angle_rad);
            write_f32(&mut h, w.spin_angle_rad);
            write_vec3(&mut h, w.contact_point);
            write_vec3(&mut h, w.contact_normal);
            write_f32(&mut h, w.suspension_force);
            write_f32(&mut h, w.lateral_force);
            write_f32(&mut h, w.longitudinal_force);
            write_f32(&mut h, w.slip_angle_rad);
        }

        h
    }

    /// Advance the 4-wheel raycast vehicle physics by `dt` seconds against `world`.
    pub fn step(&mut self, dt: f32, input: VehicleInput, world: &PhysicsWorldState) {
        self.step_with_ground_cast(dt, input, world, |a, b, mask| world.ray_cast_3d(a, b, mask));
    }

    /// Advance the same suspension and tire solver with a custom wheel query.
    /// The callback replaces the default ground plane and must return the
    /// closest segment hit, with distance in metres and a unit world normal.
    pub fn step_with_ground_cast(
        &mut self,
        dt: f32,
        input: VehicleInput,
        world: &PhysicsWorldState,
        mut ground_cast: impl FnMut(Vec3, Vec3, u32) -> Option<crate::RayHit3D>,
    ) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }

        let throttle = input.throttle.clamp(-1.0, 1.0);
        let brake = input.brake.clamp(0.0, 1.0);
        let (left_steer, right_steer) = self.compute_ackermann_angles(input.steer);

        let chassis_up = self.up();
        let chassis_fwd = self.forward();
        let chassis_right = self.right();

        let driven_count = self
            .wheel_configs
            .iter()
            .filter(|c| c.is_driven)
            .count()
            .max(1) as f32;

        let mut total_force = world.gravity * self.mass;
        let mut total_torque = Vec3::ZERO;

        for i in 0..4 {
            let cfg = self.wheel_configs[i];
            let state = &mut self.wheel_states[i];

            state.prev_compression = state.compression;
            state.steer_angle_rad = if cfg.is_steerable {
                if cfg.mount_local.x < 0.0 {
                    left_steer
                } else {
                    right_steer
                }
            } else {
                0.0
            };

            let mount_world = self.position + self.rotation * cfg.mount_local;
            let ray_len = cfg.suspension_rest_length + cfg.wheel_radius;
            let ray_end = mount_world - chassis_up * ray_len;

            if let Some(hit) = ground_cast(mount_world, ray_end, self.collision_mask) {
                state.grounded = true;
                state.contact_point = hit.point;
                state.contact_normal = hit.normal;

                let current_len = (hit.distance - cfg.wheel_radius).max(0.0);
                let compression =
                    (cfg.suspension_rest_length - current_len).clamp(0.0, cfg.suspension_travel);
                state.compression = compression;

                let compression_vel = (compression - state.prev_compression) / dt;
                let spring_f = compression * self.feel.spring_stiffness;
                let damper_f = compression_vel * self.feel.damper_rate;
                let susp_force = (spring_f + damper_f).max(0.0);
                state.suspension_force = susp_force;

                // Wheel basis rotated by steering angle around chassis up.
                let steer_rot = det_quat_from_axis_angle(chassis_up, state.steer_angle_rad);
                let wheel_fwd = (steer_rot * chassis_fwd).normalize_or_zero();
                let wheel_right = (steer_rot * chassis_right).normalize_or_zero();

                // Velocity of the chassis at the contact patch.
                let r = hit.point - self.position;
                let contact_vel = self.linear_velocity + self.angular_velocity.cross(r);
                let v_lon = contact_vel.dot(wheel_fwd);
                let v_lat = contact_vel.dot(wheel_right);

                // Visual wheel spin update.
                if cfg.wheel_radius > 1e-4 {
                    state.spin_angle_rad += (v_lon / cfg.wheel_radius) * dt;
                }

                // 1. Suspension normal force.
                let f_susp = hit.normal * susp_force;

                // 2. Longitudinal drive & braking force.
                let mut f_lon_mag = 0.0_f32;
                if cfg.is_driven && throttle.abs() > 1e-4 {
                    let speed_cap_ok = (throttle > 0.0 && v_lon < self.feel.max_speed)
                        || (throttle < 0.0 && v_lon > -self.feel.max_speed * 0.35);
                    if speed_cap_ok {
                        f_lon_mag += throttle * (self.feel.engine_force / driven_count);
                    }
                }
                if brake > 1e-4 && v_lon.abs() > 0.05 {
                    let max_brake_decel = (v_lon.abs() * self.mass) / (4.0 * dt);
                    let brake_mag = (brake * (self.feel.brake_force / 4.0)).min(max_brake_decel);
                    f_lon_mag -= v_lon.signum() * brake_mag;
                }
                if input.handbrake && cfg.is_handbrake && v_lon.abs() > 0.1 {
                    let hb_mag =
                        (self.feel.brake_force * 0.25).min((v_lon.abs() * self.mass) / (4.0 * dt));
                    f_lon_mag -= v_lon.signum() * hb_mag;
                }
                // Rolling resistance.
                f_lon_mag -= v_lon * (self.feel.rolling_resistance / 4.0);
                state.longitudinal_force = f_lon_mag;
                let f_lon = wheel_fwd * f_lon_mag;

                // 3. Pacejka-lite lateral grip force (with handbrake drift multiplier).
                let slip_angle = det_atan2(-v_lat, v_lon.abs().max(1.0));
                state.slip_angle_rad = slip_angle;
                let mut f_lat_mag = self.feel.pacejka_lite_lateral_force(
                    susp_force,
                    slip_angle,
                    cfg.is_handbrake,
                    input.handbrake,
                );
                // Clamp lateral impulse so low-speed tires cannot overshoot & reverse v_lat in one tick.
                let max_stop_lat = (v_lat.abs() * self.mass) / (4.0 * dt);
                f_lat_mag = f_lat_mag.clamp(-max_stop_lat, max_stop_lat);
                state.lateral_force = f_lat_mag;
                let f_lat = wheel_right * f_lat_mag;

                let wheel_total_force = f_susp + f_lon + f_lat;
                total_force += wheel_total_force;
                total_torque += r.cross(wheel_total_force);
            } else {
                state.grounded = false;
                state.compression = 0.0;
                state.contact_point = ray_end;
                state.contact_normal = Vec3::ZERO;
                state.suspension_force = 0.0;
                state.lateral_force = 0.0;
                state.longitudinal_force = 0.0;
                state.slip_angle_rad = 0.0;
            }
        }

        // Aerodynamic quadratic drag.
        let speed = self.linear_velocity.length();
        if speed > 1e-4 {
            total_force -= self.linear_velocity * (speed * self.feel.drag_coefficient);
        }

        // Semi-implicit Euler linear integration.
        let inv_mass = 1.0 / self.mass.max(1.0);
        self.linear_velocity += (total_force * inv_mass) * dt;
        self.position += self.linear_velocity * dt;

        // Semi-implicit Euler angular integration using local diagonal inertia tensor.
        let local_torque = self.rotation.inverse() * total_torque;
        let local_ang_accel = Vec3::new(
            local_torque.x / self.inertia_diag.x.max(1.0),
            local_torque.y / self.inertia_diag.y.max(1.0),
            local_torque.z / self.inertia_diag.z.max(1.0),
        );
        let world_ang_accel = self.rotation * local_ang_accel;
        self.angular_velocity += world_ang_accel * dt;
        // Mild angular damping for numerical stability on uneven terrain.
        self.angular_velocity *= (1.0 - 1.5 * dt).clamp(0.0, 1.0);

        let omega_len = self.angular_velocity.length();
        if omega_len > 1e-6 {
            let delta_q =
                det_quat_from_axis_angle(self.angular_velocity / omega_len, omega_len * dt);
            self.rotation = (delta_q * self.rotation).normalize();
        }

        self.tick += 1;
    }

    /// Advance the 4-wheel raycast vehicle physics using a multi-gear [`TransmissionGearbox`]
    /// for engine torque curves, automatic shifting with RPM hysteresis, aerodynamic drag,
    /// and speed-squared downforce.
    pub fn step_with_powertrain(
        &mut self,
        dt: f32,
        input: VehicleInput,
        world: &PhysicsWorldState,
        gearbox: &mut TransmissionGearbox,
    ) -> PowertrainStepOutput {
        let avg_wheel_radius = self
            .wheel_configs
            .iter()
            .map(|w| w.wheel_radius)
            .sum::<f32>()
            / 4.0;
        let fwd_speed = self.forward_speed();
        let pt_out = gearbox.step(dt, fwd_speed, avg_wheel_radius, input.throttle);

        if dt <= 0.0 || !dt.is_finite() {
            return pt_out;
        }

        let brake = input.brake.clamp(0.0, 1.0);
        let (left_steer, right_steer) = self.compute_ackermann_angles(input.steer);
        let chassis_up = self.up();
        let chassis_fwd = self.forward();
        let chassis_right = self.right();

        let driven_count = self
            .wheel_configs
            .iter()
            .filter(|c| c.is_driven)
            .count()
            .max(1) as f32;

        // Gravity + speed-squared aerodynamic downforce along chassis -up.
        let mut total_force = world.gravity * self.mass - chassis_up * pt_out.downforce_n;
        let mut total_torque = Vec3::ZERO;

        for i in 0..4 {
            let cfg = self.wheel_configs[i];
            let state = &mut self.wheel_states[i];

            state.prev_compression = state.compression;
            state.steer_angle_rad = if cfg.is_steerable {
                if cfg.mount_local.x < 0.0 {
                    left_steer
                } else {
                    right_steer
                }
            } else {
                0.0
            };

            let mount_world = self.position + self.rotation * cfg.mount_local;
            let ray_len = cfg.suspension_rest_length + cfg.wheel_radius;
            let ray_end = mount_world - chassis_up * ray_len;

            if let Some(hit) = world.ray_cast_3d(mount_world, ray_end, self.collision_mask) {
                state.grounded = true;
                state.contact_point = hit.point;
                state.contact_normal = hit.normal;

                let current_len = (hit.distance - cfg.wheel_radius).max(0.0);
                let compression =
                    (cfg.suspension_rest_length - current_len).clamp(0.0, cfg.suspension_travel);
                state.compression = compression;

                let compression_vel = (compression - state.prev_compression) / dt;
                let spring_f = compression * self.feel.spring_stiffness;
                let damper_f = compression_vel * self.feel.damper_rate;
                let susp_force = (spring_f + damper_f).max(0.0);
                state.suspension_force = susp_force;

                let steer_rot = det_quat_from_axis_angle(chassis_up, state.steer_angle_rad);
                let wheel_fwd = (steer_rot * chassis_fwd).normalize_or_zero();
                let wheel_right = (steer_rot * chassis_right).normalize_or_zero();

                let r = hit.point - self.position;
                let contact_vel = self.linear_velocity + self.angular_velocity.cross(r);
                let v_lon = contact_vel.dot(wheel_fwd);
                let v_lat = contact_vel.dot(wheel_right);

                if cfg.wheel_radius > 1e-4 {
                    state.spin_angle_rad += (v_lon / cfg.wheel_radius) * dt;
                }

                let f_susp = hit.normal * susp_force;

                let mut f_lon_mag = 0.0_f32;
                if cfg.is_driven && pt_out.drive_force_n.abs() > 1e-4 {
                    let speed_cap_ok = (pt_out.drive_force_n > 0.0 && v_lon < self.feel.max_speed)
                        || (pt_out.drive_force_n < 0.0 && v_lon > -self.feel.max_speed * 0.35);
                    if speed_cap_ok {
                        f_lon_mag += pt_out.drive_force_n / driven_count;
                    }
                }
                if brake > 1e-4 && v_lon.abs() > 0.05 {
                    let max_brake_decel = (v_lon.abs() * self.mass) / (4.0 * dt);
                    let brake_mag = (brake * (self.feel.brake_force / 4.0)).min(max_brake_decel);
                    f_lon_mag -= v_lon.signum() * brake_mag;
                }
                if input.handbrake && cfg.is_handbrake && v_lon.abs() > 0.1 {
                    let hb_mag =
                        (self.feel.brake_force * 0.25).min((v_lon.abs() * self.mass) / (4.0 * dt));
                    f_lon_mag -= v_lon.signum() * hb_mag;
                }
                f_lon_mag -= v_lon * (self.feel.rolling_resistance / 4.0);
                state.longitudinal_force = f_lon_mag;
                let f_lon = wheel_fwd * f_lon_mag;

                let slip_angle = det_atan2(-v_lat, v_lon.abs().max(1.0));
                state.slip_angle_rad = slip_angle;
                let mut f_lat_mag = self.feel.pacejka_lite_lateral_force(
                    susp_force,
                    slip_angle,
                    cfg.is_handbrake,
                    input.handbrake,
                );
                let max_stop_lat = (v_lat.abs() * self.mass) / (4.0 * dt);
                f_lat_mag = f_lat_mag.clamp(-max_stop_lat, max_stop_lat);
                state.lateral_force = f_lat_mag;
                let f_lat = wheel_right * f_lat_mag;

                let wheel_total_force = f_susp + f_lon + f_lat;
                total_force += wheel_total_force;
                total_torque += r.cross(wheel_total_force);
            } else {
                state.grounded = false;
                state.compression = 0.0;
                state.contact_point = ray_end;
                state.contact_normal = Vec3::ZERO;
                state.suspension_force = 0.0;
                state.lateral_force = 0.0;
                state.longitudinal_force = 0.0;
                state.slip_angle_rad = 0.0;
            }
        }

        let speed = self.linear_velocity.length();
        if speed > 1e-4 {
            total_force -= self.linear_velocity * (speed * gearbox.aero_drag_coeff);
        }

        let inv_mass = 1.0 / self.mass.max(1.0);
        self.linear_velocity += (total_force * inv_mass) * dt;
        self.position += self.linear_velocity * dt;

        let local_torque = self.rotation.inverse() * total_torque;
        let local_ang_accel = Vec3::new(
            local_torque.x / self.inertia_diag.x.max(1.0),
            local_torque.y / self.inertia_diag.y.max(1.0),
            local_torque.z / self.inertia_diag.z.max(1.0),
        );
        let world_ang_accel = self.rotation * local_ang_accel;
        self.angular_velocity += world_ang_accel * dt;
        self.angular_velocity *= (1.0 - 1.5 * dt).clamp(0.0, 1.0);

        let omega_len = self.angular_velocity.length();
        if omega_len > 1e-6 {
            let delta_q =
                det_quat_from_axis_angle(self.angular_velocity / omega_len, omega_len * dt);
            self.rotation = (delta_q * self.rotation).normalize();
        }

        self.tick += 1;
        pt_out
    }
}

/// Telemetry output from one [`TransmissionGearbox::step`] evaluation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PowertrainStepOutput {
    /// Active gear (`-1` Reverse, `0` Neutral, `1..=N` Forward).
    pub gear: i8,
    /// Instantaneous engine RPM.
    pub engine_rpm: f32,
    /// Normalized torque curve factor (`0.0..=1.0`).
    pub normalized_torque: f32,
    /// Longitudinal drive force at the wheels in Newtons.
    pub drive_force_n: f32,
    /// Quadratic aerodynamic drag magnitude in Newtons.
    pub aero_drag_n: f32,
    /// Speed-squared aerodynamic downforce in Newtons.
    pub downforce_n: f32,
}

/// Multi-gear automatic transmission, normalized torque curve, and aero solver
/// modeled after UE5 CitySample `ChaosVehicles` (`FC_torque_curve_*`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TransmissionGearbox {
    /// Forward gear ratios from 1st gear upwards.
    pub gear_ratios: Vec<f32>,
    /// Reverse gear ratio (negative value, e.g. `-3.2`).
    pub reverse_ratio: f32,
    /// Differential final drive ratio.
    pub final_drive: f32,
    /// Drivetrain mechanical efficiency (`0.0..=1.0`).
    pub differential_efficiency: f32,
    /// Engine idle RPM.
    pub idle_rpm: f32,
    /// Engine redline RPM.
    pub redline_rpm: f32,
    /// Nominal automatic upshift RPM threshold.
    pub upshift_rpm: f32,
    /// Nominal automatic downshift RPM threshold.
    pub downshift_rpm: f32,
    /// RPM hysteresis band preventing shift hunting around shift thresholds.
    pub hysteresis_rpm: f32,
    /// Minimum cooldown duration between automatic gear shifts in seconds.
    pub shift_cooldown_s: f32,
    /// Peak engine crankshaft torque in `N*m`.
    pub peak_torque_nm: f32,
    /// Normalized torque curve knots `(rpm_norm in 0..=1, torque_norm in 0..=1)`.
    pub torque_curve: Vec<(f32, f32)>,
    /// Quadratic aerodynamic drag coefficient (`N / (m/s)^2`).
    pub aero_drag_coeff: f32,
    /// Speed-squared aerodynamic downforce coefficient (`N / (m/s)^2`).
    pub downforce_coeff: f32,
    /// Active gear (`-1` Reverse, `0` Neutral, `1..=gear_ratios.len()`).
    pub current_gear: i8,
    /// Current engine RPM.
    pub current_rpm: f32,
    /// Remaining automatic shift cooldown timer in seconds.
    pub shift_timer_s: f32,
}

impl Default for TransmissionGearbox {
    fn default() -> Self {
        Self {
            gear_ratios: vec![3.50, 2.20, 1.52, 1.15, 0.92, 0.76],
            reverse_ratio: -3.20,
            final_drive: 3.73,
            differential_efficiency: 0.90,
            idle_rpm: 850.0,
            redline_rpm: 7_000.0,
            upshift_rpm: 6_100.0,
            downshift_rpm: 2_200.0,
            hysteresis_rpm: 350.0,
            shift_cooldown_s: 0.35,
            peak_torque_nm: 420.0,
            torque_curve: vec![
                (0.00, 0.55),
                (0.25, 0.80),
                (0.55, 1.00),
                (0.80, 0.94),
                (1.00, 0.78),
            ],
            aero_drag_coeff: 0.42,
            downforce_coeff: 1.80,
            current_gear: 1,
            current_rpm: 850.0,
            shift_timer_s: 0.0,
        }
    }
}

impl TransmissionGearbox {
    /// Piecewise-linear evaluation of the normalized torque curve (`0.0..=1.0`) at `rpm`.
    #[must_use]
    pub fn evaluate_normalized_torque(&self, rpm: f32) -> f32 {
        if self.torque_curve.is_empty() {
            return 1.0;
        }
        let norm_rpm = (rpm / self.redline_rpm.max(1.0)).clamp(0.0, 1.0);
        if norm_rpm <= self.torque_curve[0].0 {
            return self.torque_curve[0].1.clamp(0.0, 1.0);
        }
        for pair in self.torque_curve.windows(2) {
            let (x0, y0) = pair[0];
            let (x1, y1) = pair[1];
            if norm_rpm <= x1 {
                let span = (x1 - x0).max(1e-6);
                let t = ((norm_rpm - x0) / span).clamp(0.0, 1.0);
                return (y0 + (y1 - y0) * t).clamp(0.0, 1.0);
            }
        }
        self.torque_curve
            .last()
            .map_or(1.0, |(_, y)| y.clamp(0.0, 1.0))
    }

    /// Mechanical gear ratio for `gear` (`-1` Reverse, `0` Neutral, `1..=N` Forward).
    #[must_use]
    pub fn ratio_for_gear(&self, gear: i8) -> f32 {
        if gear < 0 {
            self.reverse_ratio
        } else if gear == 0 || self.gear_ratios.is_empty() {
            0.0
        } else {
            let idx = ((gear - 1) as usize).min(self.gear_ratios.len() - 1);
            self.gear_ratios[idx]
        }
    }

    /// Estimates engine RPM for a given vehicle speed, wheel radius, and target gear.
    #[must_use]
    pub fn rpm_for_gear(&self, forward_speed_mps: f32, wheel_radius: f32, gear: i8) -> f32 {
        let circumference = 2.0 * std::f32::consts::PI * wheel_radius.max(0.05);
        let wheel_rpm = (forward_speed_mps.abs() / circumference) * 60.0;
        let ratio = self.ratio_for_gear(gear).abs();
        (wheel_rpm * ratio * self.final_drive.max(0.1)).clamp(self.idle_rpm, self.redline_rpm)
    }

    /// Steps automatic gear shifting, engine RPM, wheel drive force, aero drag, and downforce.
    pub fn step(
        &mut self,
        dt: f32,
        forward_speed_mps: f32,
        wheel_radius: f32,
        throttle: f32,
    ) -> PowertrainStepOutput {
        let dt_safe = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.shift_timer_s = (self.shift_timer_s - dt_safe).max(0.0);

        let throttle_clamped = throttle.clamp(-1.0, 1.0);
        let max_gear = self.gear_ratios.len().min(i8::MAX as usize) as i8;

        // Reverse / forward direction transition near standstill.
        if throttle_clamped < -0.1 && forward_speed_mps < 1.0 {
            if self.current_gear != -1 {
                self.current_gear = -1;
                self.shift_timer_s = self.shift_cooldown_s;
            }
        } else if self.current_gear <= 0 && (throttle_clamped >= 0.0 || forward_speed_mps >= 0.5) {
            self.current_gear = if max_gear > 0 { 1 } else { 0 };
            self.shift_timer_s = self.shift_cooldown_s;
        }

        // Compute coupled wheel-to-engine RPM (plus launch rev blend when launching from stop).
        let wheel_coupled_rpm =
            self.rpm_for_gear(forward_speed_mps, wheel_radius, self.current_gear);
        let launch_rpm =
            self.idle_rpm + (self.upshift_rpm - self.idle_rpm) * 0.35 * throttle_clamped.abs();
        self.current_rpm = if forward_speed_mps.abs() < 2.0 && throttle_clamped.abs() > 0.1 {
            wheel_coupled_rpm.max(launch_rpm)
        } else {
            wheel_coupled_rpm
        };

        // Automatic shifting with hysteresis & cooldown to avoid gear hunting.
        if self.shift_timer_s <= 0.0 && self.current_gear >= 1 && max_gear > 1 {
            let up_thresh = (self.upshift_rpm + self.hysteresis_rpm * 0.5).min(self.redline_rpm);
            let down_thresh = (self.downshift_rpm - self.hysteresis_rpm * 0.5).max(self.idle_rpm);

            if self.current_gear < max_gear && self.current_rpm >= up_thresh {
                let next_gear = self.current_gear + 1;
                let next_rpm = self.rpm_for_gear(forward_speed_mps, wheel_radius, next_gear);
                if next_rpm >= self.downshift_rpm + self.hysteresis_rpm * 0.25 {
                    self.current_gear = next_gear;
                    self.current_rpm = next_rpm;
                    self.shift_timer_s = self.shift_cooldown_s;
                }
            } else if self.current_gear > 1 && self.current_rpm <= down_thresh {
                let prev_gear = self.current_gear - 1;
                let prev_rpm = self.rpm_for_gear(forward_speed_mps, wheel_radius, prev_gear);
                if prev_rpm <= self.upshift_rpm - self.hysteresis_rpm * 0.5 {
                    self.current_gear = prev_gear;
                    self.current_rpm = prev_rpm;
                    self.shift_timer_s = self.shift_cooldown_s;
                }
            }
        }

        let norm_torque = self.evaluate_normalized_torque(self.current_rpm);
        let drive_throttle = if self.current_gear < 0 {
            (-throttle_clamped).max(0.0)
        } else {
            throttle_clamped.max(0.0)
        };
        let ratio = self.ratio_for_gear(self.current_gear);
        let engine_torque_nm = norm_torque * self.peak_torque_nm * drive_throttle;
        let drive_force_n = (engine_torque_nm
            * ratio
            * self.final_drive.max(0.1)
            * self.differential_efficiency.clamp(0.1, 1.0))
            / wheel_radius.max(0.05);

        let aero_drag_n =
            self.aero_drag_coeff.max(0.0) * forward_speed_mps * forward_speed_mps.abs();
        let downforce_n = self.downforce_coeff.max(0.0) * forward_speed_mps * forward_speed_mps;

        PowertrainStepOutput {
            gear: self.current_gear,
            engine_rpm: self.current_rpm,
            normalized_torque: norm_torque,
            drive_force_n,
            aero_drag_n,
            downforce_n,
        }
    }
}

/// Observation of the leading vehicle ahead in the same traffic lane.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LeadVehicleObservation {
    /// Net bumper-to-bumper gap ahead in meters.
    pub gap_m: f32,
    /// Longitudinal forward speed of the leading vehicle in `m/s`.
    pub speed_mps: f32,
}

/// Intelligent Driver Model (IDM) tuning parameters for CitySample mass-traffic lanes.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrafficIdmConfig {
    /// Desired free-flow urban lane speed (`m/s`).
    pub desired_speed_mps: f32,
    /// Safe time headway (`s`).
    pub time_headway_s: f32,
    /// Minimum standstill bumper-to-bumper gap (`m`).
    pub min_gap_m: f32,
    /// Maximum comfortable forward acceleration (`m/s^2`).
    pub max_accel_mps2: f32,
    /// Comfortable braking deceleration (`m/s^2`).
    pub comfortable_decel_mps2: f32,
    /// Hard emergency braking deceleration cap (`m/s^2`).
    pub max_emergency_decel_mps2: f32,
    /// Free-road acceleration exponent (`delta`, typically `4.0`).
    pub accel_exponent: f32,
    /// Physical vehicle length in meters for platoon spacing calculations.
    pub vehicle_length_m: f32,
}

impl Default for TrafficIdmConfig {
    fn default() -> Self {
        Self {
            desired_speed_mps: 15.0,
            time_headway_s: 1.5,
            min_gap_m: 2.5,
            max_accel_mps2: 2.5,
            comfortable_decel_mps2: 3.0,
            max_emergency_decel_mps2: 9.0,
            accel_exponent: 4.0,
            vehicle_length_m: 4.6,
        }
    }
}

/// CitySample mass-traffic autonomous lane follower using the Intelligent Driver Model (IDM)
/// to guarantee collision-free headway behind stopped or slowing traffic.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrafficVehicleFollower {
    pub lane_id: u32,
    pub distance_along_lane_m: f32,
    pub speed_mps: f32,
    pub last_accel_mps2: f32,
    pub config: TrafficIdmConfig,
}

impl TrafficVehicleFollower {
    /// Creates a new traffic lane follower.
    #[must_use]
    pub fn new(
        lane_id: u32,
        distance_along_lane_m: f32,
        speed_mps: f32,
        config: TrafficIdmConfig,
    ) -> Self {
        Self {
            lane_id,
            distance_along_lane_m,
            speed_mps: speed_mps.max(0.0),
            last_accel_mps2: 0.0,
            config,
        }
    }

    /// Computes IDM desired dynamic following gap $s^*(v, \Delta v)$ in meters.
    #[must_use]
    pub fn desired_gap_m(&self, ego_speed_mps: f32, lead_speed_mps: f32) -> f32 {
        let v = ego_speed_mps.max(0.0);
        let delta_v = v - lead_speed_mps.max(0.0);
        let a = self.config.max_accel_mps2.max(0.1);
        let b = self.config.comfortable_decel_mps2.max(0.1);
        let dynamic_term =
            v * self.config.time_headway_s.max(0.1) + (v * delta_v) / (2.0 * (a * b).sqrt());
        self.config.min_gap_m.max(0.5) + dynamic_term.max(0.0)
    }

    /// Evaluates continuous IDM longitudinal acceleration (`m/s^2`).
    #[must_use]
    pub fn compute_acceleration(
        &self,
        ego_speed_mps: f32,
        lead: Option<LeadVehicleObservation>,
    ) -> f32 {
        let v = ego_speed_mps.max(0.0);
        let v0 = self.config.desired_speed_mps.max(0.5);
        let a = self.config.max_accel_mps2.max(0.1);
        let delta = self.config.accel_exponent.max(1.0);

        let free_road_term = 1.0 - (v / v0).powf(delta);
        let interaction_term = if let Some(obs) = lead {
            let s = obs.gap_m.max(0.05);
            let s_star = self.desired_gap_m(v, obs.speed_mps);
            (s_star / s).powi(2)
        } else {
            0.0
        };

        let raw_accel = a * (free_road_term - interaction_term);
        raw_accel.clamp(
            -self.config.max_emergency_decel_mps2.max(1.0),
            self.config.max_accel_mps2.max(0.1),
        )
    }

    /// Steps 1D lane kinematics forward by `dt` seconds and returns applied acceleration.
    pub fn step_lane(&mut self, dt: f32, lead: Option<LeadVehicleObservation>) -> f32 {
        if dt <= 0.0 || !dt.is_finite() {
            return 0.0;
        }
        let accel = self.compute_acceleration(self.speed_mps, lead);
        let prev_speed = self.speed_mps;
        self.speed_mps = (self.speed_mps + accel * dt).max(0.0);
        self.distance_along_lane_m += 0.5 * (prev_speed + self.speed_mps) * dt;
        self.last_accel_mps2 = accel;
        accel
    }

    /// Converts IDM longitudinal acceleration and lane tracking errors into [`VehicleInput`].
    #[must_use]
    pub fn to_vehicle_input(
        &self,
        ego_speed_mps: f32,
        lead: Option<LeadVehicleObservation>,
        lateral_error_m: f32,
        heading_error_rad: f32,
    ) -> VehicleInput {
        let accel = self.compute_acceleration(ego_speed_mps, lead);
        let (throttle, brake) = if accel >= 0.0 {
            (
                (accel / self.config.max_accel_mps2.max(0.1)).clamp(0.0, 1.0),
                0.0,
            )
        } else {
            (
                0.0,
                (-accel / self.config.max_emergency_decel_mps2.max(0.5)).clamp(0.0, 1.0),
            )
        };
        let steer = (-heading_error_rad
            - (1.8 * lateral_error_m).atan2(ego_speed_mps.abs().max(1.5)))
        .clamp(-1.0, 1.0);

        VehicleInput {
            throttle,
            brake,
            steer,
            handbrake: false,
        }
    }
}

// ============================================================================
// BurnoutBoostAndTakedown (reburn3 adaptation)
// ============================================================================

/// Near-miss traffic or rival pass observation used to award Burnout boost.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct NearMissObservation {
    /// Lateral clearance distance between vehicle bounding hulls (`m`).
    pub lateral_clearance_m: f32,
    /// Relative closing speed during the pass (`m/s`).
    pub relative_speed_mps: f32,
}

/// Outcome classification of a vehicle-to-vehicle lateral shunt / slam / wall-pin collision.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum TakedownOutcome {
    /// High-energy lateral shunt impact that destabilizes the target without finishing a takedown.
    ShuntHit,
    /// Target was pinned/slammed into an adjacent barrier or canyon/track wall.
    WallTakedown,
    /// Overwhelming lateral/boosted slam impulse knocked out the rival directly.
    SlamTakedown,
}

/// Input contact geometry & kinematics for evaluating a Burnout takedown collision.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TakedownContactInput {
    pub attacker_pos: Vec3,
    pub attacker_vel: Vec3,
    pub attacker_mass: f32,
    pub attacker_boosting: bool,
    pub rival_pos: Vec3,
    pub rival_vel: Vec3,
    pub rival_mass: f32,
    /// Optional explicit distance from rival center to nearest barrier wall along shunt path (`m`).
    pub rival_wall_distance_m: Option<f32>,
    /// Optional outward normal of the adjacent wall/barrier facing back toward the track.
    pub rival_wall_normal: Option<Vec3>,
}

/// Result of evaluating a Burnout vehicle-to-vehicle shunt/slam collision.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TakedownEvaluation {
    /// Classified takedown outcome (`None` if impact energy was below shunt threshold).
    pub outcome: Option<TakedownOutcome>,
    /// Impulse vector applied to the rival vehicle (`N*s`).
    pub impulse_on_rival_ns: Vec3,
    /// Reduced recoil impulse applied to the attacker (`N*s`).
    pub recoil_on_attacker_ns: Vec3,
    /// Scalar impulse magnitude (`N*s`).
    pub impulse_magnitude_ns: f32,
    /// Yaw spin destabilization impulse applied to the rival (`rad/s`).
    pub rival_spin_impulse_rad_s: f32,
    /// Boost meter awarded to the attacker for this hit/takedown.
    pub boost_awarded: f32,
}

/// Data-driven `FeelSpec` configuration for [`BurnoutBoostAndTakedown`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BurnoutBoostConfig {
    /// Maximum boost meter capacity (`0.0..=max_boost_meter`, default `100.0`).
    pub max_boost_meter: f32,
    /// Minimum forward speed required to accumulate drift/oncoming boost (`m/s`).
    pub min_action_speed_mps: f32,
    /// Minimum chassis drift slip angle to earn drift boost (`deg`).
    pub min_drift_angle_deg: f32,
    /// Boost meter gain per second at full drift angle & high speed.
    pub drift_gain_per_s: f32,
    /// Boost meter gain per second while driving in oncoming traffic lanes.
    pub oncoming_gain_per_s: f32,
    /// Maximum lateral clearance qualifying as a near-miss pass (`m`).
    pub near_miss_radius_m: f32,
    /// Minimum relative speed required for a near-miss pass (`m/s`).
    pub min_near_miss_rel_speed_mps: f32,
    /// Peak instant boost awarded for an ultra-close near-miss pass.
    pub near_miss_max_award: f32,
    /// Boost meter drain rate while boost is active (`units/s`).
    pub boost_drain_per_s: f32,
    /// Minimum boost required to initiate a fresh boost burst.
    pub min_engage_boost: f32,
    /// Extra longitudinal engine force added during active boost (`N`).
    pub boost_force_n: f32,
    /// Top speed multiplier applied while boost is active.
    pub boost_speed_multiplier: f32,
    /// Instant boost refill awarded for completing a continuous full-bar burnout chain.
    pub burnout_chain_bonus: f32,
    /// Minimum lateral shunt impulse (`N*s`) to count as [`TakedownOutcome::ShuntHit`].
    pub shunt_min_impulse_ns: f32,
    /// High-energy impulse (`N*s`) required for [`TakedownOutcome::SlamTakedown`].
    pub slam_takedown_impulse_ns: f32,
    /// Maximum rival-to-wall separation (`m`) for a shunt to pin into [`TakedownOutcome::WallTakedown`].
    pub wall_pin_range_m: f32,
    /// Minimum post-impact rival speed toward the wall (`m/s`) to trigger a wall takedown.
    pub wall_pin_speed_threshold_mps: f32,
    /// Shunt impulse multiplier when attacker is actively boosting.
    pub boost_shunt_multiplier: f32,
    /// Boost meter awarded on `ShuntHit`.
    pub shunt_boost_award: f32,
    /// Boost meter awarded on `WallTakedown` or `SlamTakedown`.
    pub takedown_boost_award: f32,
}

impl Default for BurnoutBoostConfig {
    fn default() -> Self {
        Self {
            max_boost_meter: 100.0,
            min_action_speed_mps: 12.0,
            min_drift_angle_deg: 10.0,
            drift_gain_per_s: 26.0,
            oncoming_gain_per_s: 22.0,
            near_miss_radius_m: 2.5,
            min_near_miss_rel_speed_mps: 15.0,
            near_miss_max_award: 18.0,
            boost_drain_per_s: 28.0,
            min_engage_boost: 12.0,
            boost_force_n: 16_000.0,
            boost_speed_multiplier: 1.45,
            burnout_chain_bonus: 25.0,
            shunt_min_impulse_ns: 2_800.0,
            slam_takedown_impulse_ns: 9_500.0,
            wall_pin_range_m: 3.5,
            wall_pin_speed_threshold_mps: 3.5,
            boost_shunt_multiplier: 1.65,
            shunt_boost_award: 12.0,
            takedown_boost_award: 60.0,
        }
    }
}

impl BurnoutBoostConfig {
    /// Export Burnout boost & takedown parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "burnout.drift_gain_per_s".into(),
                intent: "Boost meter charge rate from sustained high-speed drifting".into(),
                unit: "units/s".into(),
                min: 2.0,
                max: 80.0,
                default_value: f64::from(self.drift_gain_per_s),
            },
            FeelSpecKnob {
                key: "burnout.oncoming_gain_per_s".into(),
                intent: "Boost meter charge rate while driving in oncoming traffic lanes".into(),
                unit: "units/s".into(),
                min: 2.0,
                max: 80.0,
                default_value: f64::from(self.oncoming_gain_per_s),
            },
            FeelSpecKnob {
                key: "burnout.boost_force_n".into(),
                intent: "Extra longitudinal thrust force while Burnout boost is engaged".into(),
                unit: "N".into(),
                min: 2_000.0,
                max: 50_000.0,
                default_value: f64::from(self.boost_force_n),
            },
            FeelSpecKnob {
                key: "burnout.slam_takedown_impulse_ns".into(),
                intent: "Impulse threshold for an immediate SlamTakedown".into(),
                unit: "N*s".into(),
                min: 3_000.0,
                max: 30_000.0,
                default_value: f64::from(self.slam_takedown_impulse_ns),
            },
            FeelSpecKnob {
                key: "burnout.wall_pin_range_m".into(),
                intent: "Maximum rival-to-barrier distance for WallTakedown pinning".into(),
                unit: "m".into(),
                min: 1.0,
                max: 10.0,
                default_value: f64::from(self.wall_pin_range_m),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "burnout.drift_gain_per_s" => self.drift_gain_per_s = v.clamp(2.0, 80.0),
            "burnout.oncoming_gain_per_s" => self.oncoming_gain_per_s = v.clamp(2.0, 80.0),
            "burnout.boost_force_n" => self.boost_force_n = v.clamp(2_000.0, 50_000.0),
            "burnout.slam_takedown_impulse_ns" => {
                self.slam_takedown_impulse_ns = v.clamp(3_000.0, 30_000.0);
            }
            "burnout.wall_pin_range_m" => self.wall_pin_range_m = v.clamp(1.0, 10.0),
            _ => return false,
        }
        true
    }
}

/// Telemetry returned per step by [`BurnoutBoostAndTakedown::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BurnoutBoostTelemetry {
    pub boost_meter: f32,
    pub boost_active: bool,
    pub drift_gain_applied: f32,
    pub oncoming_gain_applied: f32,
    pub near_miss_gain_applied: f32,
    pub burnout_chain_triggered: bool,
    pub burnout_chains: u32,
    pub takedowns_scored: u32,
    pub applied_boost_force_n: f32,
}

/// *Burnout 3* (`reburn3`) clean-room risk-boost accumulator and takedown evaluator.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct BurnoutBoostAndTakedown {
    pub config: BurnoutBoostConfig,
    pub boost_meter: f32,
    pub boost_active: bool,
    pub continuous_boost_drained: f32,
    pub burnout_chains: u32,
    pub takedowns_scored: u32,
    pub shunts_scored: u32,
}

impl Default for BurnoutBoostAndTakedown {
    fn default() -> Self {
        Self::new(BurnoutBoostConfig::default())
    }
}

impl BurnoutBoostAndTakedown {
    /// Create a new Burnout boost & takedown tracker with empty boost meter.
    #[must_use]
    pub const fn new(config: BurnoutBoostConfig) -> Self {
        Self {
            config,
            boost_meter: 0.0,
            boost_active: false,
            continuous_boost_drained: 0.0,
            burnout_chains: 0,
            takedowns_scored: 0,
            shunts_scored: 0,
        }
    }

    /// Accumulate boost from drift angle, oncoming-lane risk, and near-miss passes,
    /// and handle boost discharge + continuous burnout chain refills.
    pub fn step(
        &mut self,
        dt: f32,
        forward_speed_mps: f32,
        drift_angle_rad: f32,
        in_oncoming_lane: bool,
        near_misses: &[NearMissObservation],
        boost_pressed: bool,
    ) -> BurnoutBoostTelemetry {
        let max_meter = self.config.max_boost_meter.max(1.0);
        if dt <= 0.0 || !dt.is_finite() {
            return BurnoutBoostTelemetry {
                boost_meter: self.boost_meter,
                boost_active: self.boost_active,
                drift_gain_applied: 0.0,
                oncoming_gain_applied: 0.0,
                near_miss_gain_applied: 0.0,
                burnout_chain_triggered: false,
                burnout_chains: self.burnout_chains,
                takedowns_scored: self.takedowns_scored,
                applied_boost_force_n: 0.0,
            };
        }

        let speed = forward_speed_mps.max(0.0);
        let speed_factor = (speed / self.config.min_action_speed_mps.max(1.0)).clamp(0.0, 2.0);
        let action_ok = speed >= self.config.min_action_speed_mps;

        // 1. Drift-angle accumulation.
        let min_drift_rad = self.config.min_drift_angle_deg.to_radians();
        let abs_drift = drift_angle_rad.abs();
        let drift_gain = if action_ok && abs_drift >= min_drift_rad {
            let drift_ratio = ((abs_drift - min_drift_rad) / 0.55).clamp(0.15, 1.5);
            self.config.drift_gain_per_s * drift_ratio * speed_factor.min(1.4) * dt
        } else {
            0.0
        };

        // 2. Oncoming-lane risk accumulation.
        let oncoming_gain = if action_ok && in_oncoming_lane {
            self.config.oncoming_gain_per_s * speed_factor.min(1.5) * dt
        } else {
            0.0
        };

        // 3. Near-miss pass bonus accumulation.
        let mut near_miss_gain = 0.0_f32;
        let max_r = self.config.near_miss_radius_m.max(0.1);
        for pass in near_misses {
            if pass.lateral_clearance_m >= 0.0
                && pass.lateral_clearance_m <= max_r
                && pass.relative_speed_mps >= self.config.min_near_miss_rel_speed_mps
            {
                let closeness = (1.0 - pass.lateral_clearance_m / max_r).clamp(0.1, 1.0);
                let speed_bonus = (pass.relative_speed_mps
                    / self.config.min_near_miss_rel_speed_mps)
                    .clamp(1.0, 1.8);
                near_miss_gain += self.config.near_miss_max_award * closeness * speed_bonus;
            }
        }

        self.boost_meter =
            (self.boost_meter + drift_gain + oncoming_gain + near_miss_gain).clamp(0.0, max_meter);

        // 4. Boost engagement & Burnout chain refill.
        if boost_pressed {
            if !self.boost_active && self.boost_meter >= self.config.min_engage_boost {
                self.boost_active = true;
                self.continuous_boost_drained = 0.0;
            }
        } else {
            self.boost_active = false;
            self.continuous_boost_drained = 0.0;
        }

        let mut burnout_chain_triggered = false;
        let mut applied_boost_force_n = 0.0_f32;
        if self.boost_active && self.boost_meter > 0.0 {
            let drain = (self.config.boost_drain_per_s * dt).min(self.boost_meter);
            self.boost_meter -= drain;
            self.continuous_boost_drained += drain;
            applied_boost_force_n = self.config.boost_force_n;

            if self.boost_meter <= 1e-4 {
                self.boost_meter = 0.0;
                if self.continuous_boost_drained >= max_meter * 0.85 {
                    self.boost_meter = self.config.burnout_chain_bonus.min(max_meter);
                    self.burnout_chains += 1;
                    burnout_chain_triggered = true;
                } else {
                    self.boost_active = false;
                }
                self.continuous_boost_drained = 0.0;
            }
        }

        BurnoutBoostTelemetry {
            boost_meter: self.boost_meter,
            boost_active: self.boost_active,
            drift_gain_applied: drift_gain,
            oncoming_gain_applied: oncoming_gain,
            near_miss_gain_applied: near_miss_gain,
            burnout_chain_triggered,
            burnout_chains: self.burnout_chains,
            takedowns_scored: self.takedowns_scored,
            applied_boost_force_n,
        }
    }

    /// Evaluate a vehicle-to-vehicle lateral shunt/slam collision and optional wall pin against `world`.
    pub fn evaluate_takedown(
        &mut self,
        contact: TakedownContactInput,
        world: Option<&PhysicsWorldState>,
    ) -> TakedownEvaluation {
        let mut dir = contact.rival_pos - contact.attacker_pos;
        dir.y = 0.0;
        let impact_normal = dir.normalize_or(Vec3::X);

        let rel_vel = contact.attacker_vel - contact.rival_vel;
        let closing_speed = rel_vel.dot(impact_normal).max(0.0);

        let m_a = contact.attacker_mass.max(100.0);
        let m_b = contact.rival_mass.max(100.0);
        let reduced_mass = (m_a * m_b) / (m_a + m_b);
        let boost_mult = if contact.attacker_boosting {
            self.config.boost_shunt_multiplier.max(1.0)
        } else {
            1.0
        };

        // Restitution 0.45 arcade shunt transfer boosted when boosting.
        let impulse_mag = closing_speed * reduced_mass * 1.45 * boost_mult;
        let impulse_on_rival = impact_normal * impulse_mag;
        let recoil_on_attacker = -impact_normal * (impulse_mag * 0.32);

        if impulse_mag < self.config.shunt_min_impulse_ns {
            return TakedownEvaluation {
                outcome: None,
                impulse_on_rival_ns: impulse_on_rival,
                recoil_on_attacker_ns: recoil_on_attacker,
                impulse_magnitude_ns: impulse_mag,
                rival_spin_impulse_rad_s: 0.0,
                boost_awarded: 0.0,
            };
        }

        let rival_post_vel = contact.rival_vel + impulse_on_rival / m_b;

        // Determine wall-pin from explicit wall info or optional world raycast along shunt vector.
        let (wall_dist_opt, wall_normal_opt) =
            if contact.rival_wall_distance_m.is_some() || contact.rival_wall_normal.is_some() {
                (contact.rival_wall_distance_m, contact.rival_wall_normal)
            } else if let Some(w) = world {
                let probe_end =
                    contact.rival_pos + impact_normal * (self.config.wall_pin_range_m + 1.0);
                if let Some(hit) = w.ray_cast_3d(contact.rival_pos, probe_end, 1) {
                    (Some(hit.distance), Some(hit.normal))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        let wall_pinned = match (wall_dist_opt, wall_normal_opt) {
            (Some(dist), Some(n)) => {
                let speed_into_wall = rival_post_vel.dot(-n.normalize_or(impact_normal));
                dist <= self.config.wall_pin_range_m
                    && speed_into_wall >= self.config.wall_pin_speed_threshold_mps
            }
            (Some(dist), None) => {
                dist <= self.config.wall_pin_range_m
                    && rival_post_vel.dot(impact_normal) >= self.config.wall_pin_speed_threshold_mps
            }
            (None, Some(n)) => {
                rival_post_vel.dot(-n.normalize_or(impact_normal))
                    >= self.config.wall_pin_speed_threshold_mps
            }
            (None, None) => false,
        };

        let outcome = if wall_pinned {
            self.takedowns_scored += 1;
            TakedownOutcome::WallTakedown
        } else if impulse_mag >= self.config.slam_takedown_impulse_ns {
            self.takedowns_scored += 1;
            TakedownOutcome::SlamTakedown
        } else {
            self.shunts_scored += 1;
            TakedownOutcome::ShuntHit
        };

        let boost_awarded = match outcome {
            TakedownOutcome::ShuntHit => self.config.shunt_boost_award,
            TakedownOutcome::WallTakedown | TakedownOutcome::SlamTakedown => {
                self.config.takedown_boost_award
            }
        };
        self.boost_meter =
            (self.boost_meter + boost_awarded).clamp(0.0, self.config.max_boost_meter.max(1.0));

        let spin_impulse = (impulse_mag / m_b) * 0.85;
        TakedownEvaluation {
            outcome: Some(outcome),
            impulse_on_rival_ns: impulse_on_rival,
            recoil_on_attacker_ns: recoil_on_attacker,
            impulse_magnitude_ns: impulse_mag,
            rival_spin_impulse_rad_s: spin_impulse,
            boost_awarded,
        }
    }
}

/// Per-step risk/boost context passed to [`RaycastVehicle::step_with_burnout`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct BurnoutDriveContext<'a> {
    pub in_oncoming_lane: bool,
    pub near_misses: &'a [NearMissObservation],
    pub boost_pressed: bool,
}

impl RaycastVehicle {
    /// Step the 4-wheel raycast vehicle with an active [`BurnoutBoostAndTakedown`] system,
    /// injecting boost thrust and accumulating drift/oncoming/near-miss boost automatically.
    pub fn step_with_burnout(
        &mut self,
        dt: f32,
        input: VehicleInput,
        world: &PhysicsWorldState,
        burnout: &mut BurnoutBoostAndTakedown,
        context: BurnoutDriveContext<'_>,
    ) -> BurnoutBoostTelemetry {
        let fwd_speed = self.forward_speed();
        let avg_rear_slip =
            0.5 * (self.wheel_states[2].slip_angle_rad + self.wheel_states[3].slip_angle_rad);

        let tel = burnout.step(
            dt,
            fwd_speed,
            avg_rear_slip,
            context.in_oncoming_lane,
            context.near_misses,
            context.boost_pressed,
        );

        let saved_engine = self.feel.engine_force;
        let saved_max_speed = self.feel.max_speed;
        if tel.boost_active {
            self.feel.engine_force += tel.applied_boost_force_n;
            self.feel.max_speed *= burnout.config.boost_speed_multiplier.max(1.0);
        }

        let effective_input = if tel.boost_active {
            VehicleInput {
                throttle: input.throttle.max(1.0),
                ..input
            }
        } else {
            input
        };
        self.step(dt, effective_input, world);

        self.feel.engine_force = saved_engine;
        self.feel.max_speed = saved_max_speed;
        tel
    }
}

// ============================================================================
// TwoWheelDirtbikeRig (OpenMCM2 adaptation)
// ============================================================================

/// Static geometry for a front or rear dirtbike wheel.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirtbikeWheelConfig {
    pub mount_local: Vec3,
    pub suspension_rest_length: f32,
    pub suspension_travel: f32,
    pub wheel_radius: f32,
    pub is_steerable: bool,
    pub is_driven: bool,
}

impl DirtbikeWheelConfig {
    /// Standard motocross 2-wheel front/rear layout (`[Front, Rear]`).
    #[must_use]
    pub const fn motocross_pair() -> [Self; 2] {
        [
            // Front wheel
            Self {
                mount_local: Vec3::new(0.0, 0.22, -0.78),
                suspension_rest_length: 0.42,
                suspension_travel: 0.32,
                wheel_radius: 0.33,
                is_steerable: true,
                is_driven: false,
            },
            // Rear wheel
            Self {
                mount_local: Vec3::new(0.0, 0.22, 0.78),
                suspension_rest_length: 0.42,
                suspension_travel: 0.32,
                wheel_radius: 0.33,
                is_steerable: false,
                is_driven: true,
            },
        ]
    }
}

/// Live telemetry for one wheel of [`TwoWheelDirtbikeRig`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct DirtbikeWheelState {
    pub grounded: bool,
    pub compression: f32,
    pub prev_compression: f32,
    pub fork_steer_rad: f32,
    pub spin_angle_rad: f32,
    pub contact_point: Vec3,
    pub contact_normal: Vec3,
    pub suspension_force: f32,
}

/// Per-frame rider control inputs for [`TwoWheelDirtbikeRig`].
///
/// Sign conventions (`-Z` forward, `+X` right, `+Y` up):
/// - `throttle`: `+1.0` forward, `-1.0` reverse push
/// - `brake`: `0.0..=1.0`
/// - `steer`: `+1.0` turn left (`-X`, leans left), `-1.0` turn right (`+X`, leans right)
/// - `air_pitch`: `+1.0` backflip / nose-up, `-1.0` endo / frontflip / nose-down
/// - `air_roll`: `+1.0` right gyro roll, `-1.0` left gyro roll
/// - `air_whip`: `+1.0` kick tail left / yaw whip right, `-1.0` opposite whip
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct DirtbikeInput {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub air_pitch: f32,
    pub air_roll: f32,
    pub air_whip: f32,
}

/// Landing alignment verdict emitted when touching down from a jump.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum DirtbikeLandingQuality {
    Clean,
    Sketchy,
    Crashed,
}

/// Wheel-alignment and stunt telemetry evaluated on touchdown.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirtbikeLandingCheck {
    pub quality: DirtbikeLandingQuality,
    pub roll_error_deg: f32,
    pub pitch_error_deg: f32,
    pub yaw_slip_error_deg: f32,
    pub backflips_completed: i32,
    pub frontflips_completed: i32,
    pub whip_performed: bool,
}

/// Data-driven `FeelSpec` parameters for [`TwoWheelDirtbikeRig`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirtbikeFeelSpec {
    /// Combined bike + rider mass (`kg`).
    pub mass_kg: f32,
    /// Long-travel suspension spring stiffness (`N/m`).
    pub spring_stiffness: f32,
    /// Suspension damper rate (`N*s/m`).
    pub damper_rate: f32,
    /// Peak rear-wheel drive force (`N`).
    pub engine_force: f32,
    /// Service braking force (`N`).
    pub brake_force: f32,
    /// Top racing speed (`m/s`).
    pub max_speed_mps: f32,
    /// Handlebar steer angle at standstill/crawl (`deg`).
    pub low_speed_steer_deg: f32,
    /// Speed scale at which steering transitions from handlebar angle to lean-camber (`m/s`).
    pub countersteer_speed_mps: f32,
    /// Speed at which full lean angle is unlocked (`m/s`).
    pub lean_full_speed_mps: f32,
    /// Maximum ground lean/bank angle (`deg`).
    pub max_lean_angle_deg: f32,
    /// Self-stabilizing front-fork caster stiffness (`1/s^2`).
    pub caster_stiffness: f32,
    /// Self-stabilizing roll angular damping (`1/s`).
    pub caster_damping: f32,
    /// Lateral tire grip force multiplier.
    pub lateral_grip: f32,
    /// Mid-air pitch gyro torque authority (`rad/s^2`).
    pub air_pitch_torque: f32,
    /// Mid-air roll gyro torque authority (`rad/s^2`).
    pub air_roll_torque: f32,
    /// Mid-air whip yaw+roll gyro authority (`rad/s^2`).
    pub air_whip_torque: f32,
    /// Clean landing roll threshold (`deg`).
    pub clean_landing_roll_deg: f32,
    /// Clean landing pitch threshold (`deg`).
    pub clean_landing_pitch_deg: f32,
    /// Clean landing yaw velocity-slip threshold (`deg`).
    pub clean_landing_yaw_deg: f32,
    /// Crash landing roll threshold (`deg`).
    pub crash_landing_roll_deg: f32,
    /// Crash landing pitch threshold (`deg`).
    pub crash_landing_pitch_deg: f32,
    /// Crash landing yaw velocity-slip threshold (`deg`).
    pub crash_landing_yaw_deg: f32,
}

impl Default for DirtbikeFeelSpec {
    fn default() -> Self {
        Self {
            mass_kg: 195.0,
            spring_stiffness: 11_000.0,
            damper_rate: 1_650.0,
            engine_force: 2_600.0,
            brake_force: 3_100.0,
            max_speed_mps: 38.0,
            low_speed_steer_deg: 28.0,
            countersteer_speed_mps: 6.5,
            lean_full_speed_mps: 16.0,
            max_lean_angle_deg: 46.0,
            caster_stiffness: 34.0,
            caster_damping: 8.5,
            lateral_grip: 1.45,
            air_pitch_torque: 14.0,
            air_roll_torque: 16.0,
            air_whip_torque: 12.0,
            clean_landing_roll_deg: 22.0,
            clean_landing_pitch_deg: 24.0,
            clean_landing_yaw_deg: 25.0,
            crash_landing_roll_deg: 55.0,
            crash_landing_pitch_deg: 58.0,
            crash_landing_yaw_deg: 65.0,
        }
    }
}

impl DirtbikeFeelSpec {
    /// Export dirtbike tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "dirtbike.max_lean_angle_deg".into(),
                intent: "Maximum speed-dependent cornering lean angle".into(),
                unit: "deg".into(),
                min: 20.0,
                max: 65.0,
                default_value: f64::from(self.max_lean_angle_deg),
            },
            FeelSpecKnob {
                key: "dirtbike.caster_stiffness".into(),
                intent: "Self-stabilizing front-fork caster restoring stiffness".into(),
                unit: "1/s^2".into(),
                min: 5.0,
                max: 90.0,
                default_value: f64::from(self.caster_stiffness),
            },
            FeelSpecKnob {
                key: "dirtbike.air_pitch_torque".into(),
                intent: "Mid-air gyro pitch torque for backflips and endos".into(),
                unit: "rad/s^2".into(),
                min: 2.0,
                max: 40.0,
                default_value: f64::from(self.air_pitch_torque),
            },
            FeelSpecKnob {
                key: "dirtbike.air_whip_torque".into(),
                intent: "Mid-air gyro whip yaw-roll torque".into(),
                unit: "rad/s^2".into(),
                min: 2.0,
                max: 40.0,
                default_value: f64::from(self.air_whip_torque),
            },
            FeelSpecKnob {
                key: "dirtbike.crash_landing_roll_deg".into(),
                intent: "Roll misalignment threshold causing a dirtbike wipeout on landing".into(),
                unit: "deg".into(),
                min: 25.0,
                max: 85.0,
                default_value: f64::from(self.crash_landing_roll_deg),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "dirtbike.max_lean_angle_deg" => self.max_lean_angle_deg = v.clamp(20.0, 65.0),
            "dirtbike.caster_stiffness" => self.caster_stiffness = v.clamp(5.0, 90.0),
            "dirtbike.air_pitch_torque" => self.air_pitch_torque = v.clamp(2.0, 40.0),
            "dirtbike.air_whip_torque" => self.air_whip_torque = v.clamp(2.0, 40.0),
            "dirtbike.crash_landing_roll_deg" => self.crash_landing_roll_deg = v.clamp(25.0, 85.0),
            _ => return false,
        }
        true
    }
}

/// Step telemetry emitted by [`TwoWheelDirtbikeRig::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirtbikeStepOutput {
    pub airborne: bool,
    pub lean_angle_deg: f32,
    pub fork_steer_deg: f32,
    pub forward_speed_mps: f32,
    pub caster_torque_nm: f32,
    pub landing_check: Option<DirtbikeLandingCheck>,
}

/// Bit-exact rollback snapshot for [`TwoWheelDirtbikeRig`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirtbikeRollbackSnapshot {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub wheels: [DirtbikeWheelState; 2],
    pub was_airborne: bool,
    pub air_pitch_accum_rad: f32,
    pub air_whip_peak_rad: f32,
    pub crash_count: u32,
    pub tick: u64,
}

/// `OpenMCM2`-inspired 2-wheel motocross dirtbike simulator featuring speed-dependent
/// lean steering, self-stabilizing caster torque, mid-air gyro whip/endo/backflip control,
/// and landing wheel-alignment crash detection.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TwoWheelDirtbikeRig {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub inertia_diag: Vec3,
    pub collision_mask: u32,
    pub wheel_configs: [DirtbikeWheelConfig; 2],
    pub wheel_states: [DirtbikeWheelState; 2],
    pub feel: DirtbikeFeelSpec,
    pub was_airborne: bool,
    pub air_pitch_accum_rad: f32,
    pub air_whip_peak_rad: f32,
    pub crash_count: u32,
    pub last_landing: Option<DirtbikeLandingCheck>,
    pub tick: u64,
}

impl Default for TwoWheelDirtbikeRig {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 0.55, 0.0), DirtbikeFeelSpec::default())
    }
}

impl TwoWheelDirtbikeRig {
    /// Construct a new 2-wheel dirtbike facing `-Z`.
    #[must_use]
    pub fn new(position: Vec3, feel: DirtbikeFeelSpec) -> Self {
        let m = feel.mass_kg.max(20.0);
        // Compact narrow chassis inertia: small roll inertia Iz, larger pitch/yaw Ix, Iy.
        let ix = m * (0.8 * 0.8 + 1.8 * 1.8) / 12.0;
        let iy = m * (0.4 * 0.4 + 1.8 * 1.8) / 12.0;
        let iz = m * (0.4 * 0.4 + 0.8 * 0.8) / 12.0;
        Self {
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            inertia_diag: Vec3::new(ix, iy, iz),
            collision_mask: 1,
            wheel_configs: DirtbikeWheelConfig::motocross_pair(),
            wheel_states: [DirtbikeWheelState::default(); 2],
            feel,
            was_airborne: false,
            air_pitch_accum_rad: 0.0,
            air_whip_peak_rad: 0.0,
            crash_count: 0,
            last_landing: None,
            tick: 0,
        }
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    #[must_use]
    pub fn forward_speed(&self) -> f32 {
        self.linear_velocity.dot(self.forward())
    }

    /// Current lean angle relative to `ref_up` (`+` right bank, `-` left bank).
    #[must_use]
    pub fn lean_angle_rad(&self, ref_up: Vec3) -> f32 {
        let up_n = ref_up.normalize_or(Vec3::Y);
        (-self.right().dot(up_n)).atan2(self.up().dot(up_n))
    }

    /// Compute `(target_lean_rad, fork_steer_rad)` for a steering command at `forward_speed_mps`.
    #[must_use]
    pub fn speed_dependent_steer_and_lean(
        &self,
        steer_input: f32,
        forward_speed_mps: f32,
    ) -> (f32, f32) {
        let steer = steer_input.clamp(-1.0, 1.0);
        let speed = forward_speed_mps.abs();
        let lean_scale =
            0.15 + 0.85 * (speed / self.feel.lean_full_speed_mps.max(1.0)).clamp(0.0, 1.0);
        // Left turn (+steer) -> left lean (-roll); right turn (-steer) -> right lean (+roll).
        let target_lean_rad = -steer * self.feel.max_lean_angle_deg.to_radians() * lean_scale;
        // Handlebar fork angle narrows as speed rises so high-speed turns rely on lean camber.
        let fork_taper = 1.0 / (1.0 + speed / self.feel.countersteer_speed_mps.max(0.5));
        let fork_steer_rad = steer * self.feel.low_speed_steer_deg.to_radians() * fork_taper;
        (target_lean_rad, fork_steer_rad)
    }

    /// Capture a bit-exact rollback snapshot.
    #[must_use]
    pub fn capture_snapshot(&self) -> DirtbikeRollbackSnapshot {
        DirtbikeRollbackSnapshot {
            position: self.position,
            rotation: self.rotation,
            linear_velocity: self.linear_velocity,
            angular_velocity: self.angular_velocity,
            wheels: self.wheel_states,
            was_airborne: self.was_airborne,
            air_pitch_accum_rad: self.air_pitch_accum_rad,
            air_whip_peak_rad: self.air_whip_peak_rad,
            crash_count: self.crash_count,
            tick: self.tick,
        }
    }

    /// Restore a previously captured rollback snapshot bit-for-bit.
    pub fn restore_snapshot(&mut self, snapshot: DirtbikeRollbackSnapshot) {
        self.position = snapshot.position;
        self.rotation = snapshot.rotation;
        self.linear_velocity = snapshot.linear_velocity;
        self.angular_velocity = snapshot.angular_velocity;
        self.wheel_states = snapshot.wheels;
        self.was_airborne = snapshot.was_airborne;
        self.air_pitch_accum_rad = snapshot.air_pitch_accum_rad;
        self.air_whip_peak_rad = snapshot.air_whip_peak_rad;
        self.crash_count = snapshot.crash_count;
        self.tick = snapshot.tick;
    }

    /// Deterministic 64-bit FNV-1a state hash for rollback desync detection.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let write_u64 = |state: &mut u64, v: u64| {
            for b in v.to_le_bytes() {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let write_f32 = |state: &mut u64, v: f32| {
            let bits = if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            };
            write_u64(state, u64::from(bits));
        };
        let write_vec3 = |state: &mut u64, v: Vec3| {
            write_f32(state, v.x);
            write_f32(state, v.y);
            write_f32(state, v.z);
        };

        write_u64(&mut h, self.tick);
        write_u64(&mut h, u64::from(self.was_airborne));
        write_u64(&mut h, u64::from(self.crash_count));
        write_vec3(&mut h, self.position);
        write_f32(&mut h, self.rotation.x);
        write_f32(&mut h, self.rotation.y);
        write_f32(&mut h, self.rotation.z);
        write_f32(&mut h, self.rotation.w);
        write_vec3(&mut h, self.linear_velocity);
        write_vec3(&mut h, self.angular_velocity);
        write_f32(&mut h, self.air_pitch_accum_rad);
        write_f32(&mut h, self.air_whip_peak_rad);
        for w in &self.wheel_states {
            write_u64(&mut h, u64::from(w.grounded));
            write_f32(&mut h, w.compression);
            write_f32(&mut h, w.fork_steer_rad);
            write_f32(&mut h, w.suspension_force);
        }
        h
    }

    /// Advance the 2-wheel dirtbike simulation by `dt` seconds against `world`.
    pub fn step(
        &mut self,
        dt: f32,
        input: DirtbikeInput,
        world: &PhysicsWorldState,
    ) -> DirtbikeStepOutput {
        if dt <= 0.0 || !dt.is_finite() {
            return DirtbikeStepOutput {
                airborne: self.was_airborne,
                lean_angle_deg: self.lean_angle_rad(Vec3::Y).to_degrees(),
                fork_steer_deg: self.wheel_states[0].fork_steer_rad.to_degrees(),
                forward_speed_mps: self.forward_speed(),
                caster_torque_nm: 0.0,
                landing_check: None,
            };
        }

        let mass = self.feel.mass_kg.max(20.0);
        let throttle = input.throttle.clamp(-1.0, 1.0);
        let brake = input.brake.clamp(0.0, 1.0);
        let steer = input.steer.clamp(-1.0, 1.0);

        let bike_fwd = self.forward();
        let bike_right = self.right();
        let bike_up = self.up();
        let fwd_speed = self.linear_velocity.dot(bike_fwd);
        let (target_lean_rad, fork_steer_rad) =
            self.speed_dependent_steer_and_lean(steer, fwd_speed);

        let mut total_force = world.gravity * mass;
        let mut total_torque = Vec3::ZERO;
        let mut normal_sum = Vec3::ZERO;
        let mut grounded_count = 0_u32;

        for i in 0..2 {
            let cfg = self.wheel_configs[i];
            let state = &mut self.wheel_states[i];

            state.prev_compression = state.compression;
            state.fork_steer_rad = if cfg.is_steerable {
                fork_steer_rad
            } else {
                0.0
            };

            let mount_world = self.position + self.rotation * cfg.mount_local;
            let ray_len = cfg.suspension_rest_length + cfg.wheel_radius;
            let ray_end = mount_world - bike_up * ray_len;

            if let Some(hit) = world.ray_cast_3d(mount_world, ray_end, self.collision_mask) {
                state.grounded = true;
                state.contact_point = hit.point;
                state.contact_normal = hit.normal;
                normal_sum += hit.normal;
                grounded_count += 1;

                let current_len = (hit.distance - cfg.wheel_radius).max(0.0);
                let compression =
                    (cfg.suspension_rest_length - current_len).clamp(0.0, cfg.suspension_travel);
                state.compression = compression;

                let compression_vel = (compression - state.prev_compression) / dt;
                let susp_force = (compression * self.feel.spring_stiffness
                    + compression_vel * self.feel.damper_rate)
                    .max(0.0);
                state.suspension_force = susp_force;

                let steer_rot = Quat::from_axis_angle(bike_up, state.fork_steer_rad);
                let wheel_fwd = (steer_rot * bike_fwd).normalize_or(bike_fwd);
                let wheel_right = (steer_rot * bike_right).normalize_or(bike_right);

                let r = hit.point - self.position;
                let contact_vel = self.linear_velocity + self.angular_velocity.cross(r);
                let v_lon = contact_vel.dot(wheel_fwd);
                let v_lat = contact_vel.dot(wheel_right);

                if cfg.wheel_radius > 1e-4 {
                    state.spin_angle_rad += (v_lon / cfg.wheel_radius) * dt;
                }

                let f_susp = hit.normal * susp_force;

                let mut f_lon_mag = 0.0_f32;
                if cfg.is_driven && throttle.abs() > 1e-4 {
                    let speed_ok = (throttle > 0.0 && v_lon < self.feel.max_speed_mps)
                        || (throttle < 0.0 && v_lon > -self.feel.max_speed_mps * 0.25);
                    if speed_ok {
                        f_lon_mag += throttle * self.feel.engine_force;
                    }
                }
                if brake > 1e-4 && v_lon.abs() > 0.05 {
                    let max_brake = (v_lon.abs() * mass) / (2.0 * dt);
                    f_lon_mag -=
                        v_lon.signum() * (brake * (self.feel.brake_force * 0.5)).min(max_brake);
                }
                f_lon_mag -= v_lon * 3.5;

                // Lateral tire grip (reduced slightly at steep lean angles).
                let slip_angle = (-v_lat).atan2(v_lon.abs().max(1.2));
                let raw_lat =
                    susp_force * self.feel.lateral_grip * (1.3 * (6.0 * slip_angle).atan()).sin();
                let max_stop_lat = (v_lat.abs() * mass) / (2.0 * dt);
                let f_lat_mag = raw_lat.clamp(-max_stop_lat, max_stop_lat);

                let wheel_total = f_susp + wheel_fwd * f_lon_mag + wheel_right * f_lat_mag;
                total_force += wheel_total;

                // Project wheel contact torque onto pitch (local X) and yaw (local Y);
                // roll (local Z) is governed cleanly by speed-dependent caster torque below.
                let raw_wheel_torque = r.cross(wheel_total);
                let local_wt = self.rotation.inverse() * raw_wheel_torque;
                total_torque += self.rotation * Vec3::new(local_wt.x, local_wt.y, 0.0);
            } else {
                state.grounded = false;
                state.compression = 0.0;
                state.contact_point = ray_end;
                state.contact_normal = Vec3::ZERO;
                state.suspension_force = 0.0;
            }
        }

        let airborne = grounded_count == 0;
        let avg_normal = if grounded_count > 0 {
            normal_sum.normalize_or(Vec3::Y)
        } else {
            Vec3::Y
        };

        // Landing wheel-alignment check on airborne -> grounded transition.
        let mut landing_check = None;
        if self.was_airborne && !airborne {
            let check = self.evaluate_landing_alignment(avg_normal);
            if check.quality == DirtbikeLandingQuality::Crashed {
                self.crash_count += 1;
                self.linear_velocity.x *= 0.25;
                self.linear_velocity.z *= 0.25;
            } else if check.quality == DirtbikeLandingQuality::Sketchy {
                self.linear_velocity.x *= 0.82;
                self.linear_velocity.z *= 0.82;
            }
            self.last_landing = Some(check);
            landing_check = Some(check);
            self.air_pitch_accum_rad = 0.0;
            self.air_whip_peak_rad = 0.0;
        }

        let mut caster_torque_nm = 0.0_f32;
        if airborne {
            // Mid-air gyro whip / endo / backflip pitch-roll attitude control.
            let p_in = input.air_pitch.clamp(-1.0, 1.0);
            let r_in = input.air_roll.clamp(-1.0, 1.0);
            let w_in = input.air_whip.clamp(-1.0, 1.0);

            let local_air_accel = Vec3::new(
                p_in * self.feel.air_pitch_torque,
                -w_in * self.feel.air_whip_torque,
                (r_in * self.feel.air_roll_torque) + (w_in * self.feel.air_whip_torque * 0.45),
            );
            let local_ang_vel = self.rotation.inverse() * self.angular_velocity;
            let gyro_damp = -local_ang_vel * 1.4;
            let world_air_torque = self.rotation
                * Vec3::new(
                    (local_air_accel.x + gyro_damp.x) * self.inertia_diag.x,
                    (local_air_accel.y + gyro_damp.y) * self.inertia_diag.y,
                    (local_air_accel.z + gyro_damp.z) * self.inertia_diag.z,
                );
            total_torque += world_air_torque;

            self.air_pitch_accum_rad += local_ang_vel.x * dt;
            if w_in.abs() > 0.1 {
                self.air_whip_peak_rad = self.air_whip_peak_rad.max(local_ang_vel.y.abs());
            }
        } else {
            // Grounded: self-stabilizing caster torque + lean-camber cornering yaw.
            let cur_lean = self.lean_angle_rad(avg_normal);
            let speed_factor =
                (fwd_speed.abs() / self.feel.lean_full_speed_mps.max(1.0)).clamp(0.0, 1.0);
            let caster_gain = self.feel.caster_stiffness * (0.35 + 0.65 * speed_factor);
            let local_ang = self.rotation.inverse() * self.angular_velocity;
            // Roll axis in local space is NEG_Z (`bike_fwd`), so `omega_roll = -local_ang.z`.
            let omega_roll = -local_ang.z;
            let roll_accel =
                (target_lean_rad - cur_lean) * caster_gain - omega_roll * self.feel.caster_damping;
            caster_torque_nm = roll_accel * self.inertia_diag.z;
            total_torque += bike_fwd * caster_torque_nm;

            // Camber centripetal cornering yaw + fork steer assist.
            let g_mag = world.gravity.length().max(0.1);
            let desired_yaw_rate = if fwd_speed.abs() > 0.4 {
                let lean_yaw =
                    -(g_mag * cur_lean.clamp(-1.1, 1.1).tan()) / fwd_speed.abs().max(4.0);
                let fork_yaw = (fwd_speed / 1.56) * fork_steer_rad.tan();
                (lean_yaw + fork_yaw * 0.55).clamp(-3.5, 3.5)
            } else {
                0.0
            };
            let yaw_accel = (desired_yaw_rate - local_ang.y) * 14.0;
            total_torque += bike_up * (yaw_accel * self.inertia_diag.y);

            // Pitch damping when riding on one or both wheels.
            total_torque += bike_right * (-local_ang.x * 4.5 * self.inertia_diag.x);
        }

        // Aerodynamic drag.
        let speed = self.linear_velocity.length();
        if speed > 1e-4 {
            total_force -= self.linear_velocity * (speed * 0.28);
        }

        self.linear_velocity += (total_force / mass) * dt;
        self.position += self.linear_velocity * dt;

        let local_torque = self.rotation.inverse() * total_torque;
        let local_ang_accel = Vec3::new(
            local_torque.x / self.inertia_diag.x.max(1.0),
            local_torque.y / self.inertia_diag.y.max(1.0),
            local_torque.z / self.inertia_diag.z.max(1.0),
        );
        self.angular_velocity += (self.rotation * local_ang_accel) * dt;
        self.angular_velocity *= (1.0 - 0.8 * dt).clamp(0.0, 1.0);

        let omega_len = self.angular_velocity.length();
        if omega_len > 1e-6 {
            let dq = Quat::from_axis_angle(self.angular_velocity / omega_len, omega_len * dt);
            self.rotation = (dq * self.rotation).normalize();
        }

        self.was_airborne = airborne;
        self.tick += 1;

        DirtbikeStepOutput {
            airborne,
            lean_angle_deg: self.lean_angle_rad(avg_normal).to_degrees(),
            fork_steer_deg: fork_steer_rad.to_degrees(),
            forward_speed_mps: self.forward_speed(),
            caster_torque_nm,
            landing_check,
        }
    }

    #[must_use]
    fn evaluate_landing_alignment(&self, surface_normal: Vec3) -> DirtbikeLandingCheck {
        let n = surface_normal.normalize_or(Vec3::Y);
        let fwd = self.forward();
        let right = self.right();
        let up = self.up();

        let roll_error_deg = (-right.dot(n)).atan2(up.dot(n)).abs().to_degrees();
        let pitch_error_deg = fwd.dot(n).clamp(-1.0, 1.0).asin().abs().to_degrees();

        let fwd_proj = (fwd - n * fwd.dot(n)).normalize_or_zero();
        let vel_proj = (self.linear_velocity - n * self.linear_velocity.dot(n)).normalize_or_zero();
        let yaw_slip_error_deg = if self.linear_velocity.length() > 2.0
            && fwd_proj.length_squared() > 0.1
            && vel_proj.length_squared() > 0.1
        {
            fwd_proj.dot(vel_proj).clamp(-1.0, 1.0).acos().to_degrees()
        } else {
            0.0
        };

        let quality = if roll_error_deg > self.feel.crash_landing_roll_deg
            || pitch_error_deg > self.feel.crash_landing_pitch_deg
            || yaw_slip_error_deg > self.feel.crash_landing_yaw_deg
        {
            DirtbikeLandingQuality::Crashed
        } else if roll_error_deg > self.feel.clean_landing_roll_deg
            || pitch_error_deg > self.feel.clean_landing_pitch_deg
            || yaw_slip_error_deg > self.feel.clean_landing_yaw_deg
        {
            DirtbikeLandingQuality::Sketchy
        } else {
            DirtbikeLandingQuality::Clean
        };

        let tau = std::f32::consts::TAU;
        let backflips = ((self.air_pitch_accum_rad + 0.65) / tau).floor().max(0.0) as i32;
        let frontflips = ((-self.air_pitch_accum_rad + 0.65) / tau).floor().max(0.0) as i32;
        let whip_performed = self.air_whip_peak_rad >= 1.5;

        DirtbikeLandingCheck {
            quality,
            roll_error_deg,
            pitch_error_deg,
            yaw_slip_error_deg,
            backflips_completed: backflips,
            frontflips_completed: frontflips,
            whip_performed,
        }
    }
}

// ============================================================================
// 2. ChaosModularVehicle Aerofoils, Thrusters & Differential Drivetrain
// ============================================================================

/// Classification of an aerodynamic control/downforce surface (`Chaos::EAerofoil`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum AerofoilKind {
    /// Fixed wing or rear downforce spoiler.
    FixedSpoiler,
    /// Roll-controlling main wing (aileron response).
    Wing,
    /// Pitch-controlling horizontal stabilizer.
    Elevator,
    /// Yaw-controlling vertical fin.
    Rudder,
}

/// Aerodynamic lifting/spoiler surface attached at a local chassis lever arm.
///
/// Mirrors UE 5.9 `Chaos::FAerofoilSettings` / `FAerofoilSimModule`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AerofoilSurface {
    /// Aerofoil surface role.
    pub kind: AerofoilKind,
    /// Local attachment offset from vehicle center of mass (m).
    pub local_offset: Vec3,
    /// Local normal/lift axis (e.g. `Vec3::Y` for wing/spoiler, `Vec3::X` or `Vec3::Z` for rudder).
    pub force_axis: Vec3,
    /// Planform surface area ($m^2$).
    pub area_m2: f32,
    /// Aerofoil camber bias (degrees).
    pub camber_deg: f32,
    /// Static pitch mounting angle (degrees; negative for downforce spoilers).
    pub pitch_offset_deg: f32,
    /// Maximum active control surface deflection (degrees).
    pub max_control_angle_deg: f32,
    /// Stall angle of attack $\alpha_{\text{stall}}$ (degrees, typically ~`16.0`).
    pub stall_angle_deg: f32,
    /// Scalar multiplier on computed lift coefficient $C_L$.
    pub lift_multiplier: f32,
    /// Scalar multiplier on computed drag coefficient $C_D$.
    pub drag_multiplier: f32,
    /// Medium density ($kg/m^3$, sea-level air = `1.225`).
    pub air_density: f32,
}

impl AerofoilSurface {
    /// Construct a high-downforce rear spoiler surface at `local_offset` with negative pitch angle.
    #[must_use]
    pub fn spoiler(local_offset: Vec3, area_m2: f32, negative_pitch_deg: f32) -> Self {
        Self {
            kind: AerofoilKind::FixedSpoiler,
            local_offset,
            force_axis: Vec3::Y,
            area_m2: area_m2.max(0.01),
            camber_deg: 0.0,
            pitch_offset_deg: -negative_pitch_deg.abs(),
            max_control_angle_deg: 10.0,
            stall_angle_deg: 18.0,
            lift_multiplier: 1.0,
            drag_multiplier: 1.0,
            air_density: 1.225,
        }
    }

    /// Construct an aerodynamic wing/elevator/rudder surface.
    #[must_use]
    pub fn wing(kind: AerofoilKind, local_offset: Vec3, force_axis: Vec3, area_m2: f32) -> Self {
        Self {
            kind,
            local_offset,
            force_axis: force_axis.normalize_or(Vec3::Y),
            area_m2: area_m2.max(0.01),
            camber_deg: 2.5,
            pitch_offset_deg: 0.0,
            max_control_angle_deg: 15.0,
            stall_angle_deg: 16.0,
            lift_multiplier: 1.0,
            drag_multiplier: 1.0,
            air_density: 1.225,
        }
    }

    /// Evaluate UE 5.9 `FAerofoilSimModule::CalcLiftCoefficient` with smooth post-stall dropoff.
    #[must_use]
    pub fn lift_coefficient(&self, angle_of_attack_deg: f32, control_angle_deg: f32) -> f32 {
        let stall = self.stall_angle_deg.max(1.0);
        let total =
            angle_of_attack_deg + self.pitch_offset_deg + self.camber_deg + control_angle_deg;
        if total.abs() > stall * 2.0 {
            return 0.0;
        }
        let peak = 2.0_f32;
        ((total * std::f32::consts::FRAC_PI_2) / stall).sin() * peak * self.lift_multiplier
    }

    /// Evaluate UE 5.9 `FAerofoilSimModule::CalcDragCoefficient` (parasitic + induced drag).
    #[must_use]
    pub fn drag_coefficient(&self, angle_of_attack_deg: f32, control_angle_deg: f32) -> f32 {
        let mut aoa = angle_of_attack_deg + self.pitch_offset_deg;
        if aoa > 90.0 {
            aoa = 180.0 - aoa;
        } else if aoa < -90.0 {
            aoa = -180.0 - aoa;
        }
        let stall = self.stall_angle_deg.max(1.0);
        let total_ctrl = self.camber_deg + control_angle_deg;
        let ratio = (aoa + total_ctrl) / (stall + total_ctrl.abs());
        (0.05 + ratio * ratio) * self.drag_multiplier
    }
}

/// Result of evaluating an [`AerofoilSurface`] in world space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AerofoilWrench {
    /// Net world-space aerodynamic force (N).
    pub force_world: Vec3,
    /// Net world-space torque about vehicle COM (N·m).
    pub torque_world: Vec3,
    /// Computed angle of attack $\alpha$ (degrees).
    pub angle_of_attack_deg: f32,
    /// Lift coefficient $C_L(\alpha)$.
    pub lift_coefficient: f32,
    /// Drag coefficient $C_D(\alpha)$.
    pub drag_coefficient: f32,
    /// Dynamic air pressure $q = \frac{1}{2}\rho v^2$ (Pa).
    pub dynamic_pressure_pa: f32,
}

/// Evaluate world-space aerodynamic force and lever-arm torque for an [`AerofoilSurface`].
///
/// Mirrors UE 5.9 `FAerofoilSimModule::GetForce` + `UChaosVehicleSimulation::ApplyAerofoilForces`.
#[must_use]
pub fn compute_aerofoil_wrench(
    surface: &AerofoilSurface,
    body_orientation: Quat,
    body_velocity: Vec3,
    angular_velocity: Vec3,
    control_input: f32,
) -> AerofoilWrench {
    let world_offset = body_orientation * surface.local_offset;
    let point_vel_world = body_velocity + angular_velocity.cross(world_offset);
    let local_vel = body_orientation.inverse() * point_vel_world;
    let speed_sq = local_vel.length_squared();

    if speed_sq <= 1e-6 {
        return AerofoilWrench {
            force_world: Vec3::ZERO,
            torque_world: Vec3::ZERO,
            angle_of_attack_deg: 0.0,
            lift_coefficient: 0.0,
            drag_coefficient: 0.0,
            dynamic_pressure_pa: 0.0,
        };
    }

    let airflow_normal = -local_vel / speed_sq.sqrt();
    let force_axis = surface.force_axis.normalize_or(Vec3::Y);
    let dot_up = force_axis.dot(airflow_normal).clamp(-1.0, 1.0);
    let aoa_deg = dot_up.asin().to_degrees();
    let ctrl_deg = control_input.clamp(-1.0, 1.0) * surface.max_control_angle_deg;

    let q = 0.5 * surface.air_density.max(0.0) * speed_sq;
    let cl = surface.lift_coefficient(aoa_deg, ctrl_deg);
    let cd = surface.drag_coefficient(aoa_deg, ctrl_deg);

    let common = surface.area_m2.max(0.0) * q;
    let local_force = force_axis * (common * cl) + airflow_normal * (common * cd);
    let force_world = body_orientation * local_force;
    let torque_world = world_offset.cross(force_world);

    AerofoilWrench {
        force_world,
        torque_world,
        angle_of_attack_deg: aoa_deg,
        lift_coefficient: cl,
        drag_coefficient: cd,
        dynamic_pressure_pa: q,
    }
}

/// Vectorable rocket/jet/VTOL thruster module (`Chaos::FThrusterSimModule`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ModularThruster {
    /// Local attachment point relative to COM (m).
    pub local_offset: Vec3,
    /// Nominal thrust direction in vehicle local space.
    pub force_axis: Vec3,
    /// Gimbal pivot axis in vehicle local space.
    pub steering_axis: Vec3,
    /// Maximum continuous thrust force (N).
    pub max_thrust_force: f32,
    /// Maximum gimbal deflection angle (degrees).
    pub max_steering_angle_deg: f32,
    /// Extra multiplier added when boost is active (`1.0 + boost * boost_multiplier`).
    pub boost_multiplier: f32,
    /// Soft speed taper cap (m/s); `0.0` disables speed limiting.
    pub max_speed: f32,
    /// Whether vectoring/gimbal steering is enabled.
    pub steering_enabled: bool,
}

impl ModularThruster {
    /// Evaluate world-space `(force, torque)` produced by this thruster.
    #[must_use]
    pub fn evaluate_wrench(
        &self,
        body_orientation: Quat,
        body_velocity: Vec3,
        throttle: f32,
        boost: f32,
        steering_input: f32,
    ) -> (Vec3, Vec3) {
        let throttle = throttle.clamp(-1.0, 1.0);
        let boost = boost.clamp(0.0, 1.0);
        let steer_rad = if self.steering_enabled {
            (steering_input.clamp(-1.0, 1.0) * self.max_steering_angle_deg).to_radians()
        } else {
            0.0
        };
        let gimbal = Quat::from_axis_angle(self.steering_axis.normalize_or(Vec3::Y), steer_rad);
        let dir_local = gimbal * self.force_axis.normalize_or(Vec3::X);

        let speed_scale = if self.max_speed > 1e-3 {
            let speed = body_velocity.length();
            (1.0 - (speed / self.max_speed).clamp(0.0, 1.0)).max(0.0)
        } else {
            1.0
        };

        let mag =
            self.max_thrust_force * throttle * (1.0 + boost * self.boost_multiplier) * speed_scale;
        let force_world = body_orientation * (dir_local * mag);
        let torque_world = (body_orientation * self.local_offset).cross(force_world);
        (force_world, torque_world)
    }
}

/// Differential torque-routing behavior across an axle (`#043`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum DifferentialSplitMode {
    /// Standard open differential: always divides axle torque 50/50 regardless of wheel slip.
    Open,
    /// Solid locked spool: transfers torque strictly proportional to wheel traction capacity.
    LockedSpool,
    /// Helical/Torsen limited-slip differential routing up to `bias_ratio`:1 toward high-traction wheel.
    LimitedSlipTorsen { bias_ratio: f32 },
}

impl DifferentialSplitMode {
    /// Split `axle_torque` into `(left_torque, right_torque)` conserving `left + right == axle_torque`.
    #[must_use]
    pub fn split_axle_torque(
        &self,
        axle_torque: f32,
        left_traction: f32,
        right_traction: f32,
    ) -> (f32, f32) {
        let tl = left_traction.max(0.0);
        let tr = right_traction.max(0.0);
        match *self {
            Self::Open => (0.5 * axle_torque, 0.5 * axle_torque),
            Self::LockedSpool => {
                let sum = tl + tr;
                if sum <= 1e-6 {
                    (0.5 * axle_torque, 0.5 * axle_torque)
                } else {
                    (axle_torque * (tl / sum), axle_torque * (tr / sum))
                }
            }
            Self::LimitedSlipTorsen { bias_ratio } => {
                let bias = bias_ratio.max(1.0);
                if (tl - tr).abs() <= 1e-6 || (tl + tr) <= 1e-6 {
                    return (0.5 * axle_torque, 0.5 * axle_torque);
                }
                if tl > tr {
                    let ratio = (tl / tr.max(1e-4)).min(bias);
                    let f_l = ratio / (1.0 + ratio);
                    (axle_torque * f_l, axle_torque * (1.0 - f_l))
                } else {
                    let ratio = (tr / tl.max(1e-4)).min(bias);
                    let f_r = ratio / (1.0 + ratio);
                    (axle_torque * (1.0 - f_r), axle_torque * f_r)
                }
            }
        }
    }
}

/// Normalized engine torque-vs-RPM curve point (`FVehicleEngineConfig::TorqueCurve`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TorqueCurvePoint {
    pub rpm: f32,
    pub normalized_torque: f32,
}

/// Piecewise-linear engine torque curve and transmission ratios.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TorqueCurveDrivetrain {
    pub curve: Vec<TorqueCurvePoint>,
    pub max_torque_nm: f32,
    pub idle_rpm: f32,
    pub max_rpm: f32,
    pub gear_ratios: Vec<f32>,
    pub final_drive_ratio: f32,
    /// `0.0` = FWD, `0.5` = 50/50 AWD, `1.0` = RWD.
    pub front_rear_split: f32,
    pub front_diff: DifferentialSplitMode,
    pub rear_diff: DifferentialSplitMode,
}

impl Default for TorqueCurveDrivetrain {
    fn default() -> Self {
        Self {
            curve: vec![
                TorqueCurvePoint {
                    rpm: 1000.0,
                    normalized_torque: 0.65,
                },
                TorqueCurvePoint {
                    rpm: 3500.0,
                    normalized_torque: 0.95,
                },
                TorqueCurvePoint {
                    rpm: 5500.0,
                    normalized_torque: 1.0,
                },
                TorqueCurvePoint {
                    rpm: 7000.0,
                    normalized_torque: 0.72,
                },
            ],
            max_torque_nm: 450.0,
            idle_rpm: 1000.0,
            max_rpm: 7000.0,
            gear_ratios: vec![3.2, 2.1, 1.45, 1.08, 0.85],
            final_drive_ratio: 3.7,
            front_rear_split: 0.6,
            front_diff: DifferentialSplitMode::Open,
            rear_diff: DifferentialSplitMode::LimitedSlipTorsen { bias_ratio: 3.5 },
        }
    }
}

impl TorqueCurveDrivetrain {
    /// Sample engine torque (N·m) at `rpm` and `throttle` $\in [0, 1]$.
    #[must_use]
    pub fn sample_engine_torque(&self, rpm: f32, throttle: f32) -> f32 {
        let throttle = throttle.clamp(0.0, 1.0);
        if self.curve.is_empty() || throttle <= 0.0 {
            return 0.0;
        }
        let clamped_rpm = rpm.clamp(self.idle_rpm, self.max_rpm);
        let norm = if clamped_rpm <= self.curve[0].rpm {
            self.curve[0].normalized_torque
        } else if clamped_rpm >= self.curve[self.curve.len() - 1].rpm {
            self.curve[self.curve.len() - 1].normalized_torque
        } else {
            let mut val = self.curve[0].normalized_torque;
            for win in self.curve.windows(2) {
                let a = win[0];
                let b = win[1];
                if clamped_rpm >= a.rpm && clamped_rpm <= b.rpm {
                    let span = (b.rpm - a.rpm).max(1e-3);
                    let t = (clamped_rpm - a.rpm) / span;
                    val = a.normalized_torque + t * (b.normalized_torque - a.normalized_torque);
                    break;
                }
            }
            val
        };
        throttle * self.max_torque_nm * norm.clamp(0.0, 2.0)
    }

    /// Distribute engine torque through gearbox, center split, and front/rear differentials
    /// to `[front_left, front_right, rear_left, rear_right]`.
    #[must_use]
    pub fn distribute_wheel_torques(
        &self,
        gear_index_1based: usize,
        engine_rpm: f32,
        throttle: f32,
        tractions: [f32; 4],
    ) -> [f32; 4] {
        let ratio = if gear_index_1based == 0 {
            0.0
        } else {
            self.gear_ratios
                .get(gear_index_1based - 1)
                .copied()
                .unwrap_or(1.0)
                * self.final_drive_ratio
        };
        let total_drive = self.sample_engine_torque(engine_rpm, throttle) * ratio;
        let rear_frac = self.front_rear_split.clamp(0.0, 1.0);
        let front_frac = 1.0 - rear_frac;
        let (fl, fr) =
            self.front_diff
                .split_axle_torque(total_drive * front_frac, tractions[0], tractions[1]);
        let (rl, rr) =
            self.rear_diff
                .split_axle_torque(total_drive * rear_frac, tractions[2], tractions[3]);
        [fl, fr, rl, rr]
    }
}

/// Airborne arcade torque & target-up attitude stabilization (`Chaos::FTorqueControlConfig` +
/// `FTargetRotationControlConfig`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ArcadeTorqueControl {
    pub enabled: bool,
    pub roll_torque_scaling: f32,
    pub pitch_torque_scaling: f32,
    pub yaw_torque_scaling: f32,
    pub rotation_damping: f32,
    pub auto_level_stiffness: f32,
    pub auto_level_damping: f32,
    pub max_auto_level_torque: f32,
}

impl Default for ArcadeTorqueControl {
    fn default() -> Self {
        Self {
            enabled: true,
            roll_torque_scaling: 2500.0,
            pitch_torque_scaling: 2500.0,
            yaw_torque_scaling: 1800.0,
            rotation_damping: 350.0,
            auto_level_stiffness: 1800.0,
            auto_level_damping: 300.0,
            max_auto_level_torque: 4500.0,
        }
    }
}

impl ArcadeTorqueControl {
    /// Compute world-space stabilization + pilot roll/pitch/yaw torque (N·m).
    #[must_use]
    pub fn compute_torque(
        &self,
        orientation: Quat,
        angular_velocity: Vec3,
        roll_input: f32,
        pitch_input: f32,
        yaw_input: f32,
    ) -> Vec3 {
        if !self.enabled {
            return Vec3::ZERO;
        }
        // Foreplay vehicle local basis: +X = right, +Y = up, -Z = forward (consistent with Quat identity)
        let local_right = orientation * Vec3::X;
        let local_up = orientation * Vec3::Y;
        let local_forward = orientation * Vec3::NEG_Z;

        let mut torque = local_forward * (roll_input.clamp(-1.0, 1.0) * self.roll_torque_scaling)
            + local_right * (pitch_input.clamp(-1.0, 1.0) * self.pitch_torque_scaling)
            + local_up * (yaw_input.clamp(-1.0, 1.0) * self.yaw_torque_scaling)
            - angular_velocity * self.rotation_damping;

        if self.auto_level_stiffness > 0.0 {
            let align = Quat::from_rotation_arc(local_up.normalize_or(Vec3::Y), Vec3::Y);
            let (axis, angle) = align.to_axis_angle();
            if angle.is_finite() && angle > 1e-5 {
                let rate = angular_velocity.dot(axis);
                let mag = (angle * self.auto_level_stiffness - rate * self.auto_level_damping)
                    .clamp(-self.max_auto_level_torque, self.max_auto_level_torque);
                torque += axis * mag;
            }
        }
        torque
    }
}

/// Control inputs to [`ModularVehicleDynamics::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ModularVehicleInput {
    pub throttle: f32,
    pub boost: f32,
    pub steering: f32,
    pub roll: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub gear_1based: usize,
    pub engine_rpm: f32,
    pub airborne: bool,
    pub wheel_tractions: [f32; 4],
}

/// Telemetry returned from [`ModularVehicleDynamics::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ModularVehicleStepOutput {
    pub net_aero_force: Vec3,
    pub net_aero_torque: Vec3,
    pub net_thruster_force: Vec3,
    pub net_thruster_torque: Vec3,
    pub arcade_torque: Vec3,
    pub wheel_torques: [f32; 4],
}

/// Composable modular vehicle physics body (`ChaosModularVehicle` + `ChaosVehiclesPlugin`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ModularVehicleDynamics {
    pub mass_kg: f32,
    pub inertia_diag: Vec3,
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub gravity: Vec3,
    pub aerofoils: Vec<AerofoilSurface>,
    pub thrusters: Vec<ModularThruster>,
    pub drivetrain: TorqueCurveDrivetrain,
    pub arcade_control: ArcadeTorqueControl,
}

impl ModularVehicleDynamics {
    /// Construct a default modular vehicle chassis at `position`.
    #[must_use]
    pub fn new(mass_kg: f32, inertia_diag: Vec3, position: Vec3) -> Self {
        Self {
            mass_kg: mass_kg.max(1.0),
            inertia_diag: inertia_diag.max(Vec3::splat(10.0)),
            position,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            aerofoils: Vec::new(),
            thrusters: Vec::new(),
            drivetrain: TorqueCurveDrivetrain::default(),
            arcade_control: ArcadeTorqueControl::default(),
        }
    }

    /// Step aerodynamic surfaces, gimbaled thrusters, drivetrain torque splits, and airborne
    /// stabilization forward by `dt_seconds`.
    pub fn step(
        &mut self,
        dt_seconds: f32,
        input: &ModularVehicleInput,
    ) -> ModularVehicleStepOutput {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return ModularVehicleStepOutput::default();
        }

        let mut net_aero_force = Vec3::ZERO;
        let mut net_aero_torque = Vec3::ZERO;
        for foil in &self.aerofoils {
            let ctrl = match foil.kind {
                AerofoilKind::FixedSpoiler => 0.0,
                AerofoilKind::Wing => input.roll,
                AerofoilKind::Elevator => input.pitch,
                AerofoilKind::Rudder => input.yaw,
            };
            let wrench = compute_aerofoil_wrench(
                foil,
                self.orientation,
                self.linear_velocity,
                self.angular_velocity,
                ctrl,
            );
            net_aero_force += wrench.force_world;
            net_aero_torque += wrench.torque_world;
        }

        let mut net_thruster_force = Vec3::ZERO;
        let mut net_thruster_torque = Vec3::ZERO;
        for thruster in &self.thrusters {
            let (f, t) = thruster.evaluate_wrench(
                self.orientation,
                self.linear_velocity,
                input.throttle,
                input.boost,
                input.steering,
            );
            net_thruster_force += f;
            net_thruster_torque += t;
        }

        let arcade_torque = if input.airborne {
            self.arcade_control.compute_torque(
                self.orientation,
                self.angular_velocity,
                input.roll,
                input.pitch,
                input.yaw,
            )
        } else {
            Vec3::ZERO
        };

        let wheel_torques = self.drivetrain.distribute_wheel_torques(
            input.gear_1based,
            input.engine_rpm,
            input.throttle,
            input.wheel_tractions,
        );

        let total_force = self.gravity * self.mass_kg + net_aero_force + net_thruster_force;
        let total_torque = net_aero_torque + net_thruster_torque + arcade_torque;

        self.linear_velocity += (total_force / self.mass_kg) * dt_seconds;
        self.position += self.linear_velocity * dt_seconds;

        let local_torque = self.orientation.inverse() * total_torque;
        let local_alpha = local_torque / self.inertia_diag;
        self.angular_velocity += (self.orientation * local_alpha) * dt_seconds;
        let omega_len = self.angular_velocity.length();
        if omega_len > 1e-6 {
            let dq =
                Quat::from_axis_angle(self.angular_velocity / omega_len, omega_len * dt_seconds);
            self.orientation = (dq * self.orientation).normalize();
        }

        ModularVehicleStepOutput {
            net_aero_force,
            net_aero_torque,
            net_thruster_force,
            net_thruster_torque,
            arcade_torque,
            wheel_torques,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suspension_settles_stably_on_ground_plane() {
        let world = PhysicsWorldState::new();
        let mut vehicle = RaycastVehicle::default();
        let dt = 1.0 / 60.0;

        for _ in 0..180 {
            vehicle.step(dt, VehicleInput::default(), &world);
        }

        assert_eq!(vehicle.grounded_wheel_count(), 4);
        assert!(vehicle.position.y > 0.3 && vehicle.position.y < 1.2);
        assert!(vehicle.linear_velocity.y.abs() < 0.05);
        for w in &vehicle.wheel_states {
            assert!(
                w.suspension_force > 2_000.0,
                "each wheel should carry chassis load"
            );
        }
    }

    #[test]
    fn ackermann_steering_turns_inner_wheel_sharper_than_outer() {
        let vehicle = RaycastVehicle::default();
        let (fl_left, fr_left) = vehicle.compute_ackermann_angles(1.0);
        assert!(
            fl_left > fr_left && fr_left > 0.0,
            "left turn: FL inner > FR outer"
        );

        let (fl_right, fr_right) = vehicle.compute_ackermann_angles(-1.0);
        assert!(
            fr_right < fl_right && fl_right < 0.0,
            "right turn: |FR inner| > |FL outer|"
        );
        assert!(
            (fl_left + fr_right).abs() < 1e-5,
            "Ackermann geometry should be symmetric"
        );
    }

    #[test]
    fn vehicle_accelerates_steers_and_brakes() {
        let world = PhysicsWorldState::new();
        let mut vehicle = RaycastVehicle::default();
        let dt = 1.0 / 60.0;

        // Settle suspension
        for _ in 0..60 {
            vehicle.step(dt, VehicleInput::default(), &world);
        }

        // Accelerate forward
        let accel_input = VehicleInput {
            throttle: 1.0,
            brake: 0.0,
            steer: 0.0,
            handbrake: false,
        };
        for _ in 0..90 {
            vehicle.step(dt, accel_input, &world);
        }
        let speed_after_accel = vehicle.forward_speed();
        assert!(
            speed_after_accel > 8.0,
            "expected speed > 8 m/s, got {speed_after_accel}"
        );

        // Steer left and confirm yaw turns toward -X
        let steer_input = VehicleInput {
            throttle: 0.5,
            brake: 0.0,
            steer: 0.6,
            handbrake: false,
        };
        for _ in 0..45 {
            vehicle.step(dt, steer_input, &world);
        }
        assert!(
            vehicle.position.x < -0.5,
            "left steering should curve toward -X"
        );

        // Brake to slow down
        let speed_before_brake = vehicle.forward_speed();
        let brake_input = VehicleInput {
            throttle: 0.0,
            brake: 1.0,
            steer: 0.0,
            handbrake: false,
        };
        for _ in 0..60 {
            vehicle.step(dt, brake_input, &world);
        }
        assert!(vehicle.forward_speed() < speed_before_brake * 0.4);
    }

    #[test]
    fn handbrake_reduces_rear_lateral_grip_for_drifting() {
        let vehicle = RaycastVehicle::default();
        let normal_force = 3_500.0;
        let slip = 0.25_f32;
        let normal_lat = vehicle.pacejka_lite_lateral_force(normal_force, slip, true, false);
        let drift_lat = vehicle.pacejka_lite_lateral_force(normal_force, slip, true, true);

        assert!(normal_lat > 0.0);
        assert!(
            (drift_lat / normal_lat - vehicle.feel.handbrake_drift_multiplier).abs() < 1e-5,
            "handbrake must scale rear Pacejka lateral grip by handbrake_drift_multiplier"
        );
    }

    #[test]
    fn feel_spec_knobs_export_and_apply_roundtrip() {
        let mut feel = VehicleFeelSpec::default();
        let knobs = feel.to_feel_spec_knobs();
        assert!(knobs.len() >= 10);
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "vehicle.handbrake_drift_multiplier")
        );

        assert!(feel.apply_knob("vehicle.handbrake_drift_multiplier", 0.42));
        assert!((feel.handbrake_drift_multiplier - 0.42).abs() < 1e-5);
        assert!(!feel.apply_knob("vehicle.unknown_knob", 1.0));
    }

    #[test]
    fn rollback_snapshot_reproduces_bit_exact_state_hash() {
        let world = PhysicsWorldState::new();
        let mut vehicle = RaycastVehicle::default();
        let dt = 1.0 / 60.0;

        for _ in 0..40 {
            vehicle.step(
                dt,
                VehicleInput {
                    throttle: 0.8,
                    brake: 0.0,
                    steer: 0.2,
                    handbrake: false,
                },
                &world,
            );
        }

        let snap = vehicle.capture_snapshot();
        let hash_at_snap = vehicle.state_hash();

        let drift_input = VehicleInput {
            throttle: 0.9,
            brake: 0.0,
            steer: 0.7,
            handbrake: true,
        };
        for _ in 0..30 {
            vehicle.step(dt, drift_input, &world);
        }
        let hash_after_run1 = vehicle.state_hash();
        assert_ne!(hash_at_snap, hash_after_run1);

        // Rewind and replay identical inputs -> must yield bit-exact same hash.
        vehicle.restore_snapshot(snap);
        assert_eq!(vehicle.state_hash(), hash_at_snap);

        for _ in 0..30 {
            vehicle.step(dt, drift_input, &world);
        }
        assert_eq!(vehicle.state_hash(), hash_after_run1);
    }

    #[test]
    fn transmission_gearbox_upshifts_downshifts_with_hysteresis_and_downforce() {
        let mut gb = TransmissionGearbox::default();
        let wheel_radius = 0.34;
        let dt = 1.0 / 60.0;

        // Torque curve evaluates smoothly across RPM range.
        let low_t = gb.evaluate_normalized_torque(1_000.0);
        let peak_t = gb.evaluate_normalized_torque(3_850.0);
        assert!(peak_t > low_t && peak_t <= 1.0);

        // High speed in 1st gear triggers upshift after cooldown expires.
        let mut last_out = gb.step(dt, 25.0, wheel_radius, 1.0);
        assert!(
            last_out.gear >= 2,
            "high speed should upshift out of 1st gear"
        );
        assert!(
            last_out.downforce_n > 1_000.0,
            "downforce scales with speed^2"
        );
        assert!(
            last_out.aero_drag_n > 200.0,
            "aero drag scales with speed^2"
        );

        // Rapidly crossing near shift point should not oscillate on consecutive ticks.
        let gear_before = last_out.gear;
        last_out = gb.step(dt, 24.8, wheel_radius, 1.0);
        assert_eq!(
            last_out.gear, gear_before,
            "hysteresis + cooldown prevents gear hunting"
        );

        // Slowing down triggers automatic downshift after cooldown.
        for _ in 0..40 {
            last_out = gb.step(dt, 5.0, wheel_radius, 0.2);
        }
        assert_eq!(
            last_out.gear, 1,
            "low speed should downshift back to 1st gear"
        );

        // Integrates cleanly with RaycastVehicle.
        let world = PhysicsWorldState::new();
        let mut vehicle = RaycastVehicle::default();
        let mut veh_gb = TransmissionGearbox::default();
        for _ in 0..60 {
            vehicle.step_with_powertrain(dt, VehicleInput::default(), &world, &mut veh_gb);
        }
        for _ in 0..180 {
            vehicle.step_with_powertrain(
                dt,
                VehicleInput {
                    throttle: 1.0,
                    brake: 0.0,
                    steer: 0.0,
                    handbrake: false,
                },
                &world,
                &mut veh_gb,
            );
        }
        assert!(vehicle.forward_speed() > 18.0);
        assert!(veh_gb.current_gear >= 2);
    }

    #[test]
    fn traffic_idm_follower_stops_safely_behind_stopped_lead_car() {
        let cfg = TrafficIdmConfig::default();
        let mut follower = TrafficVehicleFollower::new(0, 0.0, 15.0, cfg);
        let stopped_lead_pos = 45.0; // Lead car stopped 45m ahead (bumper-to-bumper gap ~40.4m)
        let dt = 1.0 / 60.0;

        for _ in 0..600 {
            let net_gap =
                (stopped_lead_pos - cfg.vehicle_length_m) - follower.distance_along_lane_m;
            let obs = LeadVehicleObservation {
                gap_m: net_gap,
                speed_mps: 0.0,
            };
            follower.step_lane(dt, Some(obs));
            assert!(
                net_gap > 1.5,
                "follower rear-ended stopped car! net_gap={net_gap}, speed={}",
                follower.speed_mps
            );
        }

        // Follower should settle near standstill respecting minimum headway gap.
        let final_gap = (stopped_lead_pos - cfg.vehicle_length_m) - follower.distance_along_lane_m;
        assert!(
            follower.speed_mps < 0.25,
            "expected near-stop, got {}",
            follower.speed_mps
        );
        assert!(
            final_gap >= cfg.min_gap_m * 0.85,
            "expected final gap >= ~min_gap_m, got {final_gap}"
        );

        // Verify VehicleInput braking signal when approaching a stopped car closely.
        let urgent_input = follower.to_vehicle_input(
            14.0,
            Some(LeadVehicleObservation {
                gap_m: 6.0,
                speed_mps: 0.0,
            }),
            0.0,
            0.0,
        );
        assert_eq!(urgent_input.throttle, 0.0);
        assert!(urgent_input.brake > 0.5);
    }

    #[test]
    fn burnout_boost_accumulates_from_drift_oncoming_nearmiss_and_evaluates_takedowns() {
        let mut burnout = BurnoutBoostAndTakedown::default();
        let dt = 1.0 / 60.0;

        // 1. Drift angle + oncoming-lane + near-miss pass fill boost meter.
        let near_misses = [NearMissObservation {
            lateral_clearance_m: 0.9,
            relative_speed_mps: 32.0,
        }];
        let first_tel = burnout.step(dt, 28.0, 0.45, true, &near_misses, false);
        assert!(first_tel.drift_gain_applied > 0.0);
        assert!(first_tel.oncoming_gain_applied > 0.0);
        assert!(first_tel.near_miss_gain_applied > 5.0);
        assert!(burnout.boost_meter > 10.0);

        // Charge to full 100 and drain continuously to verify Burnout Chain bonus.
        for _ in 0..120 {
            burnout.step(dt, 30.0, 0.5, true, &[], false);
        }
        assert!((burnout.boost_meter - 100.0).abs() < 1e-3);

        let mut chain_seen = false;
        for _ in 0..300 {
            let t = burnout.step(dt, 34.0, 0.0, false, &[], true);
            if t.burnout_chain_triggered {
                chain_seen = true;
                break;
            }
        }
        assert!(
            chain_seen,
            "expected continuous full-bar drain to award Burnout chain"
        );
        assert!(burnout.burnout_chains >= 1);

        // 2. Takedown outcomes: ShuntHit, WallTakedown, SlamTakedown.
        let shunt = burnout.evaluate_takedown(
            TakedownContactInput {
                attacker_pos: Vec3::new(0.0, 0.5, 0.0),
                attacker_vel: Vec3::new(9.0, 0.0, -30.0),
                attacker_mass: 1_400.0,
                attacker_boosting: false,
                rival_pos: Vec3::new(2.0, 0.5, 0.0),
                rival_vel: Vec3::new(2.0, 0.0, -30.0),
                rival_mass: 1_300.0,
                rival_wall_distance_m: None,
                rival_wall_normal: None,
            },
            None,
        );
        assert_eq!(shunt.outcome, Some(TakedownOutcome::ShuntHit));

        let wall_td = burnout.evaluate_takedown(
            TakedownContactInput {
                attacker_pos: Vec3::new(0.0, 0.5, 0.0),
                attacker_vel: Vec3::new(11.0, 0.0, -35.0),
                attacker_mass: 1_400.0,
                attacker_boosting: true,
                rival_pos: Vec3::new(2.0, 0.5, 0.0),
                rival_vel: Vec3::new(1.0, 0.0, -34.0),
                rival_mass: 1_300.0,
                rival_wall_distance_m: Some(1.6),
                rival_wall_normal: Some(Vec3::NEG_X),
            },
            None,
        );
        assert_eq!(wall_td.outcome, Some(TakedownOutcome::WallTakedown));

        let slam_td = burnout.evaluate_takedown(
            TakedownContactInput {
                attacker_pos: Vec3::new(0.0, 0.5, 0.0),
                attacker_vel: Vec3::new(15.0, 0.0, -40.0),
                attacker_mass: 1_500.0,
                attacker_boosting: true,
                rival_pos: Vec3::new(2.0, 0.5, 0.0),
                rival_vel: Vec3::new(-1.0, 0.0, -38.0),
                rival_mass: 1_300.0,
                rival_wall_distance_m: None,
                rival_wall_normal: None,
            },
            None,
        );
        assert_eq!(slam_td.outcome, Some(TakedownOutcome::SlamTakedown));

        // 3. Integration with RaycastVehicle boost acceleration.
        let world = PhysicsWorldState::new();
        let mut car = RaycastVehicle::default();
        let mut boost = BurnoutBoostAndTakedown {
            boost_meter: 100.0,
            ..Default::default()
        };
        for _ in 0..60 {
            car.step(dt, VehicleInput::default(), &world);
        }
        for _ in 0..60 {
            car.step_with_burnout(
                dt,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &world,
                &mut boost,
                BurnoutDriveContext {
                    in_oncoming_lane: false,
                    near_misses: &[],
                    boost_pressed: true,
                },
            );
        }
        assert!(car.forward_speed() > 14.0);
        assert!(boost.boost_meter < 100.0);
    }

    #[test]
    fn two_wheel_dirtbike_lean_caster_air_gyro_and_landing_check() {
        let world = PhysicsWorldState::new();
        let mut bike = TwoWheelDirtbikeRig::default();
        let dt = 1.0 / 60.0;

        // 1. Settle 2-wheel suspension & accelerate forward.
        for _ in 0..60 {
            bike.step(dt, DirtbikeInput::default(), &world);
        }
        assert!(bike.wheel_states[0].grounded && bike.wheel_states[1].grounded);

        for _ in 0..90 {
            bike.step(
                dt,
                DirtbikeInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &world,
            );
        }
        assert!(bike.forward_speed() > 12.0);

        // 2. Speed-dependent lean-angle steering geometry leans left & carves toward -X.
        let mut steer_out = DirtbikeStepOutput {
            airborne: false,
            lean_angle_deg: 0.0,
            fork_steer_deg: 0.0,
            forward_speed_mps: 0.0,
            caster_torque_nm: 0.0,
            landing_check: None,
        };
        for _ in 0..45 {
            steer_out = bike.step(
                dt,
                DirtbikeInput {
                    throttle: 0.8,
                    steer: 1.0,
                    ..Default::default()
                },
                &world,
            );
        }
        assert!(
            steer_out.lean_angle_deg < -10.0,
            "expected left bank lean, got {}",
            steer_out.lean_angle_deg
        );
        assert!(
            bike.position.x < -0.5,
            "expected bike to carve left toward -X, got x={}",
            bike.position.x
        );

        // 3. Self-stabilizing caster torque restores upright balance when steering released.
        for _ in 0..90 {
            steer_out = bike.step(
                dt,
                DirtbikeInput {
                    throttle: 0.5,
                    steer: 0.0,
                    ..Default::default()
                },
                &world,
            );
        }
        assert!(
            steer_out.lean_angle_deg.abs() < 4.0,
            "caster torque should self-stabilize upright, got lean={}",
            steer_out.lean_angle_deg
        );

        // 4. Mid-air gyro backflip + clean landing check vs crashed sideways landing check.
        let mut jumper =
            TwoWheelDirtbikeRig::new(Vec3::new(0.0, 9.5, 0.0), DirtbikeFeelSpec::default());
        jumper.linear_velocity = Vec3::new(0.0, 6.0, -18.0);
        let mut landed = None;
        for _ in 0..240 {
            let out = jumper.step(
                dt,
                DirtbikeInput {
                    air_pitch: 0.75,
                    ..Default::default()
                },
                &world,
            );
            if let Some(check) = out.landing_check {
                landed = Some(check);
                break;
            }
        }
        let clean_check = landed.expect("jumper must land back on ground");
        assert!(
            clean_check.backflips_completed >= 1 || clean_check.pitch_error_deg < 45.0,
            "expected backflip or smooth pitch response: {clean_check:?}"
        );

        // Sideways rolled drop triggers Crashed landing verdict.
        let mut crasher =
            TwoWheelDirtbikeRig::new(Vec3::new(0.0, 2.2, 0.0), DirtbikeFeelSpec::default());
        crasher.rotation = Quat::from_axis_angle(Vec3::NEG_Z, 1.35); // ~77 deg roll misalignment
        crasher.linear_velocity = Vec3::new(0.0, -5.0, -12.0);
        crasher.was_airborne = true;
        let mut crash_land = None;
        for _ in 0..90 {
            let out = crasher.step(dt, DirtbikeInput::default(), &world);
            if let Some(c) = out.landing_check {
                crash_land = Some(c);
                break;
            }
        }
        let crash_verdict = crash_land.expect("crasher must touch down");
        assert_eq!(crash_verdict.quality, DirtbikeLandingQuality::Crashed);
        assert!(crasher.crash_count >= 1);

        // 5. Rollback snapshot & FeelSpecKnob roundtrip.
        let mut feel = DirtbikeFeelSpec::default();
        assert!(!feel.to_feel_spec_knobs().is_empty());
        assert!(feel.apply_knob("dirtbike.max_lean_angle_deg", 52.0));
        assert!(!feel.apply_knob("dirtbike.unknown", 1.0));

        let snap = bike.capture_snapshot();
        let h0 = bike.state_hash();
        for _ in 0..20 {
            bike.step(
                dt,
                DirtbikeInput {
                    throttle: 0.9,
                    steer: -0.5,
                    ..Default::default()
                },
                &world,
            );
        }
        let h1 = bike.state_hash();
        assert_ne!(h0, h1);
        bike.restore_snapshot(snap);
        assert_eq!(bike.state_hash(), h0);
        for _ in 0..20 {
            bike.step(
                dt,
                DirtbikeInput {
                    throttle: 0.9,
                    steer: -0.5,
                    ..Default::default()
                },
                &world,
            );
        }
        assert_eq!(bike.state_hash(), h1);
    }

    #[test]
    fn aerofoil_negative_pitch_spoiler_downforce_scales_with_v_squared() {
        let spoiler = AerofoilSurface::spoiler(Vec3::new(0.0, 0.8, 2.0), 1.5, 12.0);
        let v_slow = Vec3::new(0.0, 0.0, -20.0); // Moving forward (-Z) at 20 m/s
        let v_fast = Vec3::new(0.0, 0.0, -40.0); // Double speed -> 4x downforce

        let w_slow = compute_aerofoil_wrench(&spoiler, Quat::IDENTITY, v_slow, Vec3::ZERO, 0.0);
        let w_fast = compute_aerofoil_wrench(&spoiler, Quat::IDENTITY, v_fast, Vec3::ZERO, 0.0);

        assert!(
            w_slow.force_world.y < -100.0,
            "spoiler must generate downward -Y force"
        );
        assert!(w_fast.force_world.y < w_slow.force_world.y * 3.9);
        let ratio = w_fast.force_world.y / w_slow.force_world.y;
        assert!(
            (ratio - 4.0).abs() < 1e-3,
            "downforce must scale as v^2, ratio={ratio}"
        );
        // Rear spoiler at +Z pushing down (-Y) induces positive X pitch-up torque on front nose.
        assert!(w_fast.torque_world.x.abs() > 1.0);
    }

    #[test]
    fn aerofoil_wing_stalls_gracefully_above_stall_angle() {
        let wing = AerofoilSurface::wing(AerofoilKind::Wing, Vec3::ZERO, Vec3::Y, 10.0);
        let cl_pre_stall = wing.lift_coefficient(15.5, 0.0);
        let cl_peak_stall = wing.lift_coefficient(16.0 - wing.camber_deg, 0.0);
        let cl_post_stall = wing.lift_coefficient(28.0, 0.0);
        let cl_deep_stall = wing.lift_coefficient(40.0, 0.0);
        let cd_pre = wing.drag_coefficient(10.0, 0.0);
        let cd_post = wing.drag_coefficient(28.0, 0.0);

        assert!(cl_pre_stall > 0.5);
        assert!(
            cl_post_stall < cl_peak_stall,
            "post-stall lift must drop off"
        );
        assert_eq!(cl_deep_stall, 0.0);
        assert!(cd_post > cd_pre, "induced drag must increase at high AoA");
    }

    #[test]
    fn differential_torsen_lsd_routes_torque_to_high_traction_wheel() {
        let open = DifferentialSplitMode::Open;
        let locked = DifferentialSplitMode::LockedSpool;
        let torsen = DifferentialSplitMode::LimitedSlipTorsen { bias_ratio: 4.0 };

        let (ol, or) = open.split_axle_torque(1000.0, 1.0, 0.1);
        assert!((ol - 500.0).abs() < 1e-4 && (or - 500.0).abs() < 1e-4);

        let (tl, tr) = torsen.split_axle_torque(1000.0, 1.0, 0.1);
        assert!(
            (tl - 800.0).abs() < 1e-3 && (tr - 200.0).abs() < 1e-3,
            "4:1 Torsen must route 80% torque to gripping wheel, got ({tl}, {tr})"
        );
        assert!(tl > ol && (tl + tr - 1000.0).abs() < 1e-4);

        let (ll, lr) = locked.split_axle_torque(1000.0, 0.9, 0.1);
        assert!((ll - 900.0).abs() < 1e-3 && (lr - 100.0).abs() < 1e-3);
    }

    #[test]
    fn modular_vehicle_thruster_and_arcade_stabilization() {
        let mut veh =
            ModularVehicleDynamics::new(1200.0, Vec3::splat(1500.0), Vec3::new(0.0, 10.0, 0.0));
        veh.orientation = Quat::from_rotation_z(0.5); // Rolled 0.5 rad
        veh.thrusters.push(ModularThruster {
            local_offset: Vec3::new(0.0, 0.0, 1.5),
            force_axis: Vec3::NEG_Z,
            steering_axis: Vec3::Y,
            max_thrust_force: 8000.0,
            max_steering_angle_deg: 20.0,
            boost_multiplier: 1.5,
            max_speed: 120.0,
            steering_enabled: true,
        });
        let input = ModularVehicleInput {
            throttle: 1.0,
            boost: 1.0,
            steering: 0.5,
            gear_1based: 1,
            engine_rpm: 4500.0,
            airborne: true,
            wheel_tractions: [1.0, 1.0, 0.9, 0.2],
            ..Default::default()
        };
        let out = veh.step(1.0 / 60.0, &input);
        assert!(out.net_thruster_force.length() > 15_000.0);
        assert!(
            out.arcade_torque.length() > 100.0,
            "auto-leveling must generate corrective torque"
        );
        assert!(
            out.wheel_torques[2] > out.wheel_torques[3],
            "rear Torsen routes more torque to wheel 2"
        );
        assert!(
            veh.linear_velocity.z < 0.0,
            "forward -Z thrust accelerates forward"
        );
    }

    #[test]
    fn vehicle_torque_curve_interpolates_smoothly() {
        let drivetrain = TorqueCurveDrivetrain::default();
        let t_idle = drivetrain.sample_engine_torque(1000.0, 1.0);
        let t_mid = drivetrain.sample_engine_torque(2250.0, 1.0);
        let t_peak = drivetrain.sample_engine_torque(5500.0, 1.0);
        let t_half = drivetrain.sample_engine_torque(5500.0, 0.5);

        assert!((t_idle - 450.0 * 0.65).abs() < 1e-3);
        assert!((t_mid - 450.0 * 0.80).abs() < 1e-3);
        assert!((t_peak - 450.0).abs() < 1e-3);
        assert!((t_half - 225.0).abs() < 1e-3);
    }
}
