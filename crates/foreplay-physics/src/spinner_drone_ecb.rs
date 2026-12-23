// SPDX-License-Identifier: MPL-2.0
//! Nocturnal Hover-Spinner (`SABLE`), Tethered Recon Drone (`KITE`), and `melee-pc`
//! Environmental Collision Box (ECB) & SDI Knockback (`foreplay-physics::spinner_drone_ecb`).
//!
//! Clean-room `MPL-2.0` Stage B/C physics systems combining:
//! - [`SableSpinnerRig`] (*DYSTOPIA // CODE NULL* Noir Patrol Hover-Spinner):
//!   Repulsor altitude floor-cushion spring + urban street-canyon ceiling clamp, vectored
//!   pitch/roll/yaw thrusters, auto-level horizon stabilization, pursuit siren boost overdrive,
//!   bit-exact rollback snapshot/hash, and `foreplay-ir::FeelSpecKnob` tuning export.
//! - [`KiteDroneController`] (*DYSTOPIA // CODE NULL* Recon/Pursuit Drone):
//!   6-state autonomous tether state machine (`DockedOnSpinner`, `Launching`, `OrbitingSpinner`,
//!   `PursuingSuspect`, `TetheredScan`, `ReturningToDock`) with battery/signal-range tether
//!   envelope auto-recall and `0.0..=1.0` suspect lock-on scan progress.
//! - [`EcbDiamond`] & [`SmashDiKnockback`] (`melee-pc` Platform/3D Fighter Physics):
//!   4-point Environmental Collision Box (`bottom`, `top`, `left`, `right` offsets around bone
//!   centroid, `no_ground_snap_frames` post-jumpsquat lock, ledge-grab sweetspot box check) and
//!   canonical knockback + hitlag-tick SDI displacement + `+-18°` trajectory DI solver.
//!
//! 3D coordinate convention (matching `foreplay-physics::vehicle`): `-Z` forward, `+X` right, `+Y` up.

use crate::PhysicsWorldState;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Shared deterministic FNV-1a mixer for bit-exact rollback hashes.
fn fnv1a_write_u64(state: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *state ^= u64::from(b);
        *state = state.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fnv1a_write_f32(state: &mut u64, v: f32) {
    let bits = if v.is_nan() {
        0x7fc0_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    };
    fnv1a_write_u64(state, u64::from(bits));
}

fn fnv1a_write_vec3(state: &mut u64, v: Vec3) {
    fnv1a_write_f32(state, v.x);
    fnv1a_write_f32(state, v.y);
    fnv1a_write_f32(state, v.z);
}

fn fnv1a_write_quat(state: &mut u64, q: Quat) {
    fnv1a_write_f32(state, q.x);
    fnv1a_write_f32(state, q.y);
    fnv1a_write_f32(state, q.z);
    fnv1a_write_f32(state, q.w);
}

// ============================================================================
// 1. SableSpinnerRig (DYSTOPIA // CODE NULL Noir Patrol Hover-Spinner)
// ============================================================================

/// Per-frame pilot control inputs for [`SableSpinnerRig`].
///
/// Sign conventions (matching `-Z` forward, `+X` right, `+Y` up):
/// - `throttle`: `+1.0` forward, `-1.0` reverse thrust
/// - `strafe`: `+1.0` starboard (`+X`) thrust, `-1.0` port (`-X`) thrust
/// - `vertical`: `+1.0` climb target altitude, `-1.0` descend target altitude
/// - `pitch_cmd`: `+1.0` nose up (`+X`), `-1.0` nose down
/// - `roll_cmd`: `+1.0` bank right (`-Z`), `-1.0` bank left
/// - `yaw_cmd`: `+1.0` yaw right (`-Y`), `-1.0` yaw left (`+Y`)
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct SableSpinnerInput {
    pub throttle: f32,
    pub strafe: f32,
    pub vertical: f32,
    pub pitch_cmd: f32,
    pub roll_cmd: f32,
    pub yaw_cmd: f32,
    /// Engages pursuit siren boost overdrive while overdrive energy remains.
    pub siren_overdrive: bool,
}

/// Data-driven `FeelSpec` tuning parameters for [`SableSpinnerRig`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SableSpinnerFeelSpec {
    /// Spinner hull mass (`kg`).
    pub mass_kg: f32,
    /// Nominal patrol hover altitude above local street/ground (`m`).
    pub target_hover_altitude_m: f32,
    /// Minimum repulsor ground-clearance floor (`m`).
    pub min_hover_altitude_m: f32,
    /// Height above floor within which the inverse-clearance repulsor cushion engages (`m`).
    pub repulsor_cushion_range_m: f32,
    /// Repulsor floor-cushion spring stiffness (`N/m`).
    pub repulsor_stiffness: f32,
    /// Repulsor vertical damping (`N*s/m`).
    pub repulsor_damping: f32,
    /// Urban street-canyon maximum flight ceiling altitude (`m`).
    pub canyon_ceiling_m: f32,
    /// Soft slowdown cushion thickness beneath the street-canyon ceiling (`m`).
    pub ceiling_soft_band_m: f32,
    /// Downward clearance maintained beneath overhead canyon bridges/roofs (`m`).
    pub ceiling_clearance_m: f32,
    /// Peak forward/reverse vectored thruster force (`N`).
    pub forward_thrust_n: f32,
    /// Peak lateral strafe vectored thruster force (`N`).
    pub strafe_thrust_n: f32,
    /// Vertical climb/descend rate applied to target hover altitude (`m/s`).
    pub vertical_climb_speed_mps: f32,
    /// Maximum pitch tilt angle under manual stick or acceleration coupling (`deg`).
    pub max_pitch_deg: f32,
    /// Maximum roll bank angle under manual stick or turn coupling (`deg`).
    pub max_roll_deg: f32,
    /// Yaw angular turn rate (`deg/s`).
    pub yaw_rate_deg_s: f32,
    /// Auto-level horizon spring stiffness (`1/s^2`).
    pub horizon_stiffness: f32,
    /// Auto-level angular velocity damping (`1/s`).
    pub horizon_damping: f32,
    /// Horizontal aerodynamic damping (`1/s`).
    pub horizontal_drag: f32,
    /// Normal patrol cruise top speed (`m/s`).
    pub cruise_speed_mps: f32,
    /// Pursuit siren overdrive thrust multiplier (`>= 1.0`).
    pub siren_boost_multiplier: f32,
    /// Pursuit siren overdrive top speed (`m/s`).
    pub overdrive_max_speed_mps: f32,
    /// Overdrive boost energy drain rate (`%/s`).
    pub overdrive_drain_per_s: f32,
    /// Overdrive boost energy recharge rate (`%/s`).
    pub overdrive_regen_per_s: f32,
    /// Pursuit siren light/audio oscillation frequency (`Hz`).
    pub siren_freq_hz: f32,
}

impl Default for SableSpinnerFeelSpec {
    fn default() -> Self {
        Self {
            mass_kg: 1_650.0,
            target_hover_altitude_m: 2.6,
            min_hover_altitude_m: 1.0,
            repulsor_cushion_range_m: 4.5,
            repulsor_stiffness: 24_000.0,
            repulsor_damping: 7_800.0,
            canyon_ceiling_m: 65.0,
            ceiling_soft_band_m: 6.0,
            ceiling_clearance_m: 1.5,
            forward_thrust_n: 42_000.0,
            strafe_thrust_n: 26_000.0,
            vertical_climb_speed_mps: 16.0,
            max_pitch_deg: 24.0,
            max_roll_deg: 32.0,
            yaw_rate_deg_s: 120.0,
            horizon_stiffness: 38.0,
            horizon_damping: 10.5,
            horizontal_drag: 0.52,
            cruise_speed_mps: 44.0,
            siren_boost_multiplier: 1.85,
            overdrive_max_speed_mps: 78.0,
            overdrive_drain_per_s: 18.0,
            overdrive_regen_per_s: 11.0,
            siren_freq_hz: 2.4,
        }
    }
}

impl SableSpinnerFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s for live tuning.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "sable.target_hover_altitude_m".into(),
                intent: "Nominal street patrol hover altitude above ground".into(),
                unit: "m".into(),
                min: 1.0,
                max: 20.0,
                default_value: f64::from(self.target_hover_altitude_m),
            },
            FeelSpecKnob {
                key: "sable.repulsor_stiffness".into(),
                intent: "Repulsor floor-cushion spring stiffness".into(),
                unit: "N/m".into(),
                min: 4_000.0,
                max: 90_000.0,
                default_value: f64::from(self.repulsor_stiffness),
            },
            FeelSpecKnob {
                key: "sable.repulsor_damping".into(),
                intent: "Repulsor vertical shock damping rate".into(),
                unit: "N*s/m".into(),
                min: 1_000.0,
                max: 30_000.0,
                default_value: f64::from(self.repulsor_damping),
            },
            FeelSpecKnob {
                key: "sable.canyon_ceiling_m".into(),
                intent: "Urban street-canyon hard flight ceiling altitude".into(),
                unit: "m".into(),
                min: 12.0,
                max: 250.0,
                default_value: f64::from(self.canyon_ceiling_m),
            },
            FeelSpecKnob {
                key: "sable.forward_thrust_n".into(),
                intent: "Primary longitudinal vectored thruster force".into(),
                unit: "N".into(),
                min: 5_000.0,
                max: 120_000.0,
                default_value: f64::from(self.forward_thrust_n),
            },
            FeelSpecKnob {
                key: "sable.strafe_thrust_n".into(),
                intent: "Lateral vectored thruster force".into(),
                unit: "N".into(),
                min: 3_000.0,
                max: 80_000.0,
                default_value: f64::from(self.strafe_thrust_n),
            },
            FeelSpecKnob {
                key: "sable.horizon_stiffness".into(),
                intent: "Auto-level horizon pitch/roll restoring spring stiffness".into(),
                unit: "1/s^2".into(),
                min: 5.0,
                max: 120.0,
                default_value: f64::from(self.horizon_stiffness),
            },
            FeelSpecKnob {
                key: "sable.horizon_damping".into(),
                intent: "Auto-level horizon pitch/roll angular damping".into(),
                unit: "1/s".into(),
                min: 1.0,
                max: 40.0,
                default_value: f64::from(self.horizon_damping),
            },
            FeelSpecKnob {
                key: "sable.siren_boost_multiplier".into(),
                intent: "Thrust multiplier during pursuit siren overdrive".into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 3.5,
                default_value: f64::from(self.siren_boost_multiplier),
            },
            FeelSpecKnob {
                key: "sable.cruise_speed_mps".into(),
                intent: "Normal patrol horizontal cruise speed cap".into(),
                unit: "m/s".into(),
                min: 12.0,
                max: 120.0,
                default_value: f64::from(self.cruise_speed_mps),
            },
            FeelSpecKnob {
                key: "sable.overdrive_max_speed_mps".into(),
                intent: "Pursuit siren overdrive top speed cap".into(),
                unit: "m/s".into(),
                min: 20.0,
                max: 200.0,
                default_value: f64::from(self.overdrive_max_speed_mps),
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
            "sable.target_hover_altitude_m" => self.target_hover_altitude_m = v.clamp(1.0, 20.0),
            "sable.repulsor_stiffness" => self.repulsor_stiffness = v.clamp(4_000.0, 90_000.0),
            "sable.repulsor_damping" => self.repulsor_damping = v.clamp(1_000.0, 30_000.0),
            "sable.canyon_ceiling_m" => self.canyon_ceiling_m = v.clamp(12.0, 250.0),
            "sable.forward_thrust_n" => self.forward_thrust_n = v.clamp(5_000.0, 120_000.0),
            "sable.strafe_thrust_n" => self.strafe_thrust_n = v.clamp(3_000.0, 80_000.0),
            "sable.horizon_stiffness" => self.horizon_stiffness = v.clamp(5.0, 120.0),
            "sable.horizon_damping" => self.horizon_damping = v.clamp(1.0, 40.0),
            "sable.siren_boost_multiplier" => self.siren_boost_multiplier = v.clamp(1.0, 3.5),
            "sable.cruise_speed_mps" => self.cruise_speed_mps = v.clamp(12.0, 120.0),
            "sable.overdrive_max_speed_mps" => self.overdrive_max_speed_mps = v.clamp(20.0, 200.0),
            _ => return false,
        }
        true
    }
}

/// Telemetry emitted each simulation step by [`SableSpinnerRig::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SableSpinnerTelemetry {
    pub floor_y_m: f32,
    pub altitude_agl_m: f32,
    pub effective_ceiling_y_m: f32,
    pub repulsor_force_n: f32,
    pub ceiling_clamped: bool,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub speed_mps: f32,
    pub siren_overdrive_active: bool,
    pub overdrive_energy: f32,
    pub siren_phase_rad: f32,
}

/// Bit-exact rollback snapshot for [`SableSpinnerRig`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SableSpinnerSnapshot {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub pitch_vel_rad_s: f32,
    pub roll_vel_rad_s: f32,
    pub desired_clearance_m: f32,
    pub overdrive_energy: f32,
    pub siren_phase_rad: f32,
    pub tick: u64,
}

/// *DYSTOPIA // CODE NULL* `SABLE` Noir Patrol Hover-Spinner flight/repulsor rig.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SableSpinnerRig {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub pitch_vel_rad_s: f32,
    pub roll_vel_rad_s: f32,
    pub desired_clearance_m: f32,
    pub overdrive_energy: f32,
    pub siren_phase_rad: f32,
    pub collision_mask: u32,
    pub feel: SableSpinnerFeelSpec,
    pub tick: u64,
}

impl Default for SableSpinnerRig {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 2.6, 0.0), SableSpinnerFeelSpec::default())
    }
}

impl SableSpinnerRig {
    /// Construct a new `SABLE` hover-spinner facing `-Z`.
    #[must_use]
    pub fn new(position: Vec3, feel: SableSpinnerFeelSpec) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            pitch_vel_rad_s: 0.0,
            roll_vel_rad_s: 0.0,
            desired_clearance_m: feel.target_hover_altitude_m,
            overdrive_energy: 100.0,
            siren_phase_rad: 0.0,
            collision_mask: 1,
            feel,
            tick: 0,
        }
    }

    /// World-space forward axis (`-Z` in local space).
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// World-space right axis (`+X` in local space).
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    /// World-space up axis (`+Y` in local space).
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    /// Extract current `(pitch_rad, roll_rad)` relative to world horizon (`+Y`).
    #[must_use]
    pub fn current_pitch_roll_rad(&self) -> (f32, f32) {
        let fwd = self.forward();
        let right = self.right();
        let up = self.up();
        let pitch_rad = fwd.y.clamp(-1.0, 1.0).asin();
        let roll_rad = (-right.y).atan2(up.y.max(0.05));
        (pitch_rad, roll_rad)
    }

    /// Capture a bit-exact rollback snapshot.
    #[must_use]
    pub fn capture_snapshot(&self) -> SableSpinnerSnapshot {
        SableSpinnerSnapshot {
            position: self.position,
            rotation: self.rotation,
            linear_velocity: self.linear_velocity,
            pitch_vel_rad_s: self.pitch_vel_rad_s,
            roll_vel_rad_s: self.roll_vel_rad_s,
            desired_clearance_m: self.desired_clearance_m,
            overdrive_energy: self.overdrive_energy,
            siren_phase_rad: self.siren_phase_rad,
            tick: self.tick,
        }
    }

    /// Restore a previously captured rollback snapshot bit-for-bit.
    pub fn restore_snapshot(&mut self, snapshot: SableSpinnerSnapshot) {
        self.position = snapshot.position;
        self.rotation = snapshot.rotation;
        self.linear_velocity = snapshot.linear_velocity;
        self.pitch_vel_rad_s = snapshot.pitch_vel_rad_s;
        self.roll_vel_rad_s = snapshot.roll_vel_rad_s;
        self.desired_clearance_m = snapshot.desired_clearance_m;
        self.overdrive_energy = snapshot.overdrive_energy;
        self.siren_phase_rad = snapshot.siren_phase_rad;
        self.tick = snapshot.tick;
    }

    /// Deterministic 64-bit FNV-1a state hash for rollback desync detection.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_write_u64(&mut h, self.tick);
        fnv1a_write_vec3(&mut h, self.position);
        fnv1a_write_quat(&mut h, self.rotation);
        fnv1a_write_vec3(&mut h, self.linear_velocity);
        fnv1a_write_f32(&mut h, self.pitch_vel_rad_s);
        fnv1a_write_f32(&mut h, self.roll_vel_rad_s);
        fnv1a_write_f32(&mut h, self.desired_clearance_m);
        fnv1a_write_f32(&mut h, self.overdrive_energy);
        fnv1a_write_f32(&mut h, self.siren_phase_rad);
        h
    }

    /// Advance the `SABLE` hover-spinner simulation by `dt` seconds against `world`.
    pub fn step(
        &mut self,
        dt: f32,
        input: SableSpinnerInput,
        world: &PhysicsWorldState,
    ) -> SableSpinnerTelemetry {
        if dt <= 0.0 || !dt.is_finite() {
            let (pitch_rad, roll_rad) = self.current_pitch_roll_rad();
            return SableSpinnerTelemetry {
                floor_y_m: 0.0,
                altitude_agl_m: self.position.y,
                effective_ceiling_y_m: self.feel.canyon_ceiling_m,
                repulsor_force_n: 0.0,
                ceiling_clamped: false,
                pitch_deg: pitch_rad.to_degrees(),
                roll_deg: roll_rad.to_degrees(),
                speed_mps: self.linear_velocity.length(),
                siren_overdrive_active: false,
                overdrive_energy: self.overdrive_energy,
                siren_phase_rad: self.siren_phase_rad,
            };
        }

        let mass = self.feel.mass_kg.max(1.0);
        let gravity_mag = world.gravity.length().max(0.1);

        // 1. Pursuit siren overdrive energy management.
        let overdrive_active = input.siren_overdrive && self.overdrive_energy > 0.5;
        if overdrive_active {
            self.overdrive_energy =
                (self.overdrive_energy - self.feel.overdrive_drain_per_s * dt).max(0.0);
            self.siren_phase_rad =
                (self.siren_phase_rad + TAU * self.feel.siren_freq_hz * dt) % TAU;
        } else {
            self.overdrive_energy =
                (self.overdrive_energy + self.feel.overdrive_regen_per_s * dt).min(100.0);
        }
        let thrust_mult = if overdrive_active {
            self.feel.siren_boost_multiplier.max(1.0)
        } else {
            1.0
        };

        // 2. Floor and street-canyon ceiling probes.
        let down_probe_len = (self.feel.canyon_ceiling_m + 20.0).max(20.0);
        let floor_hit = world.ray_cast_3d(
            self.position + Vec3::Y * 0.25,
            self.position - Vec3::Y * down_probe_len,
            self.collision_mask,
        );
        let floor_y = floor_hit.map_or(0.0, |h| h.point.y);

        let up_probe_end =
            self.position + Vec3::Y * (self.feel.canyon_ceiling_m - self.position.y).max(2.0);
        let overhead_hit = world.ray_cast_3d(
            self.position + Vec3::Y * 0.25,
            up_probe_end,
            self.collision_mask,
        );
        let effective_ceiling_y = overhead_hit
            .map_or(self.feel.canyon_ceiling_m, |h| {
                (h.point.y - self.feel.ceiling_clearance_m).min(self.feel.canyon_ceiling_m)
            })
            .max(floor_y + self.feel.min_hover_altitude_m + 0.5);

        // 3. Target hover clearance & repulsor floor-cushion spring.
        let prev_clearance = self.desired_clearance_m;
        let vert_cmd = input.vertical.clamp(-1.0, 1.0);
        let max_clearance = (effective_ceiling_y - floor_y).max(self.feel.min_hover_altitude_m);
        if vert_cmd.abs() > 1e-3 {
            self.desired_clearance_m = (self.desired_clearance_m
                + vert_cmd * self.feel.vertical_climb_speed_mps * dt)
                .clamp(self.feel.min_hover_altitude_m, max_clearance);
        } else {
            self.desired_clearance_m = self
                .desired_clearance_m
                .clamp(self.feel.min_hover_altitude_m, max_clearance);
        }
        let target_vel_y = (self.desired_clearance_m - prev_clearance) / dt;

        let altitude_agl = self.position.y - floor_y;
        let target_world_y = floor_y + self.desired_clearance_m;
        let alt_error = target_world_y - self.position.y;

        // Altitude-hold repulsor thruster balancing gravity + tracking desired clearance.
        let hold_force = mass * gravity_mag + alt_error * (self.feel.repulsor_stiffness * 0.45)
            - (self.linear_velocity.y - target_vel_y) * (self.feel.repulsor_damping * 0.75);

        // Ground-effect inverse-clearance repulsor cushion near the street surface.
        let cushion_force = if altitude_agl < self.feel.repulsor_cushion_range_m {
            let compression = (self.feel.min_hover_altitude_m - altitude_agl).max(0.0);
            let proximity = 1.0
                - (altitude_agl.max(0.0) / self.feel.repulsor_cushion_range_m.max(0.1))
                    .clamp(0.0, 1.0);
            let ground_effect = proximity * proximity * mass * gravity_mag * 0.85;
            let spring = compression * self.feel.repulsor_stiffness
                - self.linear_velocity.y.min(0.0) * self.feel.repulsor_damping * proximity;
            (ground_effect + spring).max(0.0)
        } else {
            0.0
        };

        // Soft street-canyon ceiling cushion damping upward approach near the upper canopy.
        let ceiling_dist = effective_ceiling_y - self.position.y;
        let ceiling_soft_force = if ceiling_dist < self.feel.ceiling_soft_band_m {
            let penetration =
                (1.0 - (ceiling_dist / self.feel.ceiling_soft_band_m.max(0.1))).clamp(0.0, 1.0);
            -self.linear_velocity.y.max(0.0) * (self.feel.repulsor_damping * 0.45 * penetration)
        } else {
            0.0
        };

        let total_repulsor_y = (hold_force + cushion_force).max(0.0) + ceiling_soft_force;

        // 4. Vectored pitch/roll/yaw thrusters + auto-level horizon stabilization.
        let throttle = input.throttle.clamp(-1.0, 1.0);
        let strafe = input.strafe.clamp(-1.0, 1.0);
        let pitch_cmd = input.pitch_cmd.clamp(-1.0, 1.0);
        let roll_cmd = input.roll_cmd.clamp(-1.0, 1.0);
        let yaw_cmd = input.yaw_cmd.clamp(-1.0, 1.0);

        let max_pitch_rad = self.feel.max_pitch_deg.to_radians();
        let max_roll_rad = self.feel.max_roll_deg.to_radians();

        // Couple forward throttle gently into pitch-down, and strafe/yaw into roll bank.
        let target_pitch_rad = (pitch_cmd * max_pitch_rad - throttle * 0.35 * max_pitch_rad)
            .clamp(-max_pitch_rad, max_pitch_rad);
        let target_roll_rad = (roll_cmd * max_roll_rad
            + strafe * 0.45 * max_roll_rad
            + yaw_cmd * 0.35 * max_roll_rad)
            .clamp(-max_roll_rad, max_roll_rad);

        let (cur_pitch_rad, cur_roll_rad) = self.current_pitch_roll_rad();
        let pitch_accel = (target_pitch_rad - cur_pitch_rad) * self.feel.horizon_stiffness
            - self.pitch_vel_rad_s * self.feel.horizon_damping;
        let roll_accel = (target_roll_rad - cur_roll_rad) * self.feel.horizon_stiffness
            - self.roll_vel_rad_s * self.feel.horizon_damping;

        self.pitch_vel_rad_s += pitch_accel * dt;
        self.roll_vel_rad_s += roll_accel * dt;

        // Rebuild orientation with deterministic yaw integration + horizon-stabilized pitch/roll.
        let fwd_xz = Vec3::new(self.forward().x, 0.0, self.forward().z).normalize_or(Vec3::NEG_Z);
        let cur_yaw = (-fwd_xz.x).atan2(-fwd_xz.z);
        let yaw_delta = -yaw_cmd * self.feel.yaw_rate_deg_s.to_radians() * dt;
        let new_yaw = cur_yaw + yaw_delta;
        let new_pitch = (cur_pitch_rad + self.pitch_vel_rad_s * dt)
            .clamp(-max_pitch_rad * 1.15, max_pitch_rad * 1.15);
        let new_roll = (cur_roll_rad + self.roll_vel_rad_s * dt)
            .clamp(-max_roll_rad * 1.15, max_roll_rad * 1.15);

        self.rotation = (Quat::from_axis_angle(Vec3::Y, new_yaw)
            * Quat::from_axis_angle(Vec3::X, new_pitch)
            * Quat::from_axis_angle(Vec3::NEG_Z, new_roll))
        .normalize();

        // Vectored horizontal thrust projected cleanly in XZ while leaning with chassis attitude.
        let body_fwd = self.forward();
        let body_right = self.right();
        let horiz_fwd = Vec3::new(body_fwd.x, 0.0, body_fwd.z).normalize_or(Vec3::NEG_Z);
        let horiz_right = Vec3::new(body_right.x, 0.0, body_right.z).normalize_or(Vec3::X);

        let vectored_thrust = horiz_fwd * (throttle * self.feel.forward_thrust_n * thrust_mult)
            + horiz_right * (strafe * self.feel.strafe_thrust_n * thrust_mult);

        let horiz_vel = Vec3::new(self.linear_velocity.x, 0.0, self.linear_velocity.z);
        let drag_force = -horiz_vel * (mass * self.feel.horizontal_drag);

        let net_force =
            vectored_thrust + drag_force + world.gravity * mass + Vec3::Y * total_repulsor_y;
        self.linear_velocity += (net_force / mass) * dt;

        // Enforce patrol vs. siren overdrive horizontal speed cap.
        let max_horiz_speed = if overdrive_active {
            self.feel.overdrive_max_speed_mps
        } else {
            self.feel.cruise_speed_mps
        };
        let post_horiz = Vec3::new(self.linear_velocity.x, 0.0, self.linear_velocity.z);
        let post_horiz_speed = post_horiz.length();
        if post_horiz_speed > max_horiz_speed && post_horiz_speed > 1e-4 {
            let clamped = post_horiz * (max_horiz_speed / post_horiz_speed);
            self.linear_velocity.x = clamped.x;
            self.linear_velocity.z = clamped.z;
        }

        self.position += self.linear_velocity * dt;

        // Hard floor cushion & urban street-canyon ceiling clamp.
        let hard_floor_y = floor_y + 0.15;
        if self.position.y < hard_floor_y {
            self.position.y = hard_floor_y;
            self.linear_velocity.y = self.linear_velocity.y.max(0.0);
        }
        let mut ceiling_clamped = false;
        if self.position.y >= effective_ceiling_y {
            self.position.y = effective_ceiling_y;
            self.linear_velocity.y = self.linear_velocity.y.min(0.0);
            ceiling_clamped = true;
        }

        self.tick += 1;

        let (final_pitch, final_roll) = self.current_pitch_roll_rad();
        SableSpinnerTelemetry {
            floor_y_m: floor_y,
            altitude_agl_m: self.position.y - floor_y,
            effective_ceiling_y_m: effective_ceiling_y,
            repulsor_force_n: total_repulsor_y,
            ceiling_clamped,
            pitch_deg: final_pitch.to_degrees(),
            roll_deg: final_roll.to_degrees(),
            speed_mps: self.linear_velocity.length(),
            siren_overdrive_active: overdrive_active,
            overdrive_energy: self.overdrive_energy,
            siren_phase_rad: self.siren_phase_rad,
        }
    }
}

// ============================================================================
// 2. KiteDroneController (DYSTOPIA // CODE NULL Recon/Pursuit Drone)
// ============================================================================

/// Autonomous state machine for [`KiteDroneController`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum KiteDroneState {
    #[default]
    DockedOnSpinner,
    Launching,
    OrbitingSpinner,
    PursuingSuspect(Vec3),
    TetheredScan,
    ReturningToDock,
}

/// Per-frame operator commands issued to [`KiteDroneController`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct KiteDroneInput {
    /// Command launch from [`KiteDroneState::DockedOnSpinner`].
    pub launch: bool,
    /// Command immediate return to spinner dock.
    pub recall: bool,
    /// Engage pursuit / scan toward `suspect_target`.
    pub pursue_suspect: bool,
    /// Latest world-space suspect coordinates (updates target during pursuit/scan).
    pub suspect_target: Option<Vec3>,
}

/// Data-driven `FeelSpec` tuning parameters for [`KiteDroneController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct KiteDroneFeelSpec {
    /// Local hardpoint offset relative to parent spinner center (`m`).
    pub dock_offset_local: Vec3,
    /// Maximum RF tether range from parent spinner before auto-recall (`m`).
    pub max_tether_range_m: f32,
    /// Orbit circle radius around parent spinner (`m`).
    pub orbit_radius_m: f32,
    /// Hover altitude above parent spinner during orbit (`m`).
    pub orbit_height_m: f32,
    /// Orbit angular velocity (`rad/s`).
    pub orbit_angular_speed_rad_s: f32,
    /// Duration of launch ascent phase (`s`).
    pub launch_duration_s: f32,
    /// Initial upward boost speed on launch (`m/s`).
    pub launch_speed_mps: f32,
    /// Maximum flight speed during orbit & pursuit (`m/s`).
    pub max_speed_mps: f32,
    /// Emergency return-to-dock speed (`m/s`).
    pub return_speed_mps: f32,
    /// Guidance PD spring gain (`1/s`).
    pub guidance_gain: f32,
    /// Distance from suspect where `PursuingSuspect` locks into `TetheredScan` (`m`).
    pub scan_engage_radius_m: f32,
    /// Maximum suspect distance maintaining active lock-on scan (`m`).
    pub scan_max_radius_m: f32,
    /// Hover altitude held above suspect during `TetheredScan` (`m`).
    pub scan_hover_height_m: f32,
    /// Suspect lock-on scan progress accumulation rate (`progress/s`, `0.0..=1.0`).
    pub scan_rate_per_s: f32,
    /// Dock capture snap radius (`m`).
    pub dock_capture_radius_m: f32,
    /// Normalized battery threshold (`0.0..=1.0`) triggering emergency `ReturningToDock`.
    pub low_battery_threshold: f32,
    /// Normalized battery drain rate while airborne (`1/s`).
    pub battery_drain_per_s: f32,
    /// Normalized battery recharge rate while docked (`1/s`).
    pub dock_recharge_rate_per_s: f32,
}

impl Default for KiteDroneFeelSpec {
    fn default() -> Self {
        Self {
            dock_offset_local: Vec3::new(0.0, 0.75, 1.1),
            max_tether_range_m: 95.0,
            orbit_radius_m: 6.5,
            orbit_height_m: 3.5,
            orbit_angular_speed_rad_s: 1.4,
            launch_duration_s: 0.45,
            launch_speed_mps: 12.0,
            max_speed_mps: 32.0,
            return_speed_mps: 38.0,
            guidance_gain: 5.5,
            scan_engage_radius_m: 8.5,
            scan_max_radius_m: 14.0,
            scan_hover_height_m: 4.5,
            scan_rate_per_s: 0.45,
            dock_capture_radius_m: 1.25,
            low_battery_threshold: 0.18,
            battery_drain_per_s: 0.025,
            dock_recharge_rate_per_s: 0.25,
        }
    }
}

impl KiteDroneFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "kite.max_tether_range_m".into(),
                intent: "Maximum signal tether distance from SABLE spinner before auto-recall"
                    .into(),
                unit: "m".into(),
                min: 20.0,
                max: 300.0,
                default_value: f64::from(self.max_tether_range_m),
            },
            FeelSpecKnob {
                key: "kite.orbit_radius_m".into(),
                intent: "Patrol orbit radius around parent spinner".into(),
                unit: "m".into(),
                min: 2.0,
                max: 25.0,
                default_value: f64::from(self.orbit_radius_m),
            },
            FeelSpecKnob {
                key: "kite.max_speed_mps".into(),
                intent: "Maximum pursuit flight speed".into(),
                unit: "m/s".into(),
                min: 8.0,
                max: 80.0,
                default_value: f64::from(self.max_speed_mps),
            },
            FeelSpecKnob {
                key: "kite.low_battery_threshold".into(),
                intent: "Normalized battery level triggering automatic ReturningToDock".into(),
                unit: "ratio".into(),
                min: 0.05,
                max: 0.50,
                default_value: f64::from(self.low_battery_threshold),
            },
            FeelSpecKnob {
                key: "kite.scan_rate_per_s".into(),
                intent: "Suspect lock-on scan completion rate per second".into(),
                unit: "1/s".into(),
                min: 0.1,
                max: 2.0,
                default_value: f64::from(self.scan_rate_per_s),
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
            "kite.max_tether_range_m" => self.max_tether_range_m = v.clamp(20.0, 300.0),
            "kite.orbit_radius_m" => self.orbit_radius_m = v.clamp(2.0, 25.0),
            "kite.max_speed_mps" => self.max_speed_mps = v.clamp(8.0, 80.0),
            "kite.low_battery_threshold" => self.low_battery_threshold = v.clamp(0.05, 0.50),
            "kite.scan_rate_per_s" => self.scan_rate_per_s = v.clamp(0.1, 2.0),
            _ => return false,
        }
        true
    }
}

/// Telemetry emitted each simulation step by [`KiteDroneController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct KiteDroneTelemetry {
    pub state: KiteDroneState,
    /// Normalized battery charge (`0.0..=1.0`).
    pub battery: f32,
    /// Current distance from parent spinner (`m`).
    pub distance_to_spinner_m: f32,
    /// Normalized signal tether link quality (`0.0..=1.0`, `0.0` beyond `max_tether_range_m`).
    pub signal_strength: f32,
    /// Suspect lock-on scan progress (`0.0..=1.0`).
    pub scan_progress: f32,
    pub scan_complete: bool,
    pub tether_breached: bool,
    pub low_battery_triggered: bool,
    pub auto_recall_triggered: bool,
}

/// Bit-exact rollback snapshot for [`KiteDroneController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct KiteDroneSnapshot {
    pub state: KiteDroneState,
    pub position: Vec3,
    pub velocity: Vec3,
    pub battery: f32,
    pub scan_progress: f32,
    pub orbit_angle_rad: f32,
    pub launch_elapsed_s: f32,
    pub locked_suspect_pos: Option<Vec3>,
    pub tick: u64,
}

/// *DYSTOPIA // CODE NULL* `KITE` recon/pursuit drone controller tethered to [`SableSpinnerRig`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct KiteDroneController {
    pub state: KiteDroneState,
    pub position: Vec3,
    pub velocity: Vec3,
    /// Normalized battery level (`0.0..=1.0`).
    pub battery: f32,
    /// Suspect lock-on scan progress (`0.0..=1.0`).
    pub scan_progress: f32,
    pub orbit_angle_rad: f32,
    pub launch_elapsed_s: f32,
    pub locked_suspect_pos: Option<Vec3>,
    pub feel: KiteDroneFeelSpec,
    pub tick: u64,
}

impl Default for KiteDroneController {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 2.6, 0.0), KiteDroneFeelSpec::default())
    }
}

impl KiteDroneController {
    /// Construct a new `KITE` drone docked at `spinner_position + feel.dock_offset_local`.
    #[must_use]
    pub fn new(spinner_position: Vec3, feel: KiteDroneFeelSpec) -> Self {
        Self {
            state: KiteDroneState::DockedOnSpinner,
            position: spinner_position + feel.dock_offset_local,
            velocity: Vec3::ZERO,
            battery: 1.0,
            scan_progress: 0.0,
            orbit_angle_rad: 0.0,
            launch_elapsed_s: 0.0,
            locked_suspect_pos: None,
            feel,
            tick: 0,
        }
    }

    /// Capture a bit-exact rollback snapshot.
    #[must_use]
    pub fn capture_snapshot(&self) -> KiteDroneSnapshot {
        KiteDroneSnapshot {
            state: self.state,
            position: self.position,
            velocity: self.velocity,
            battery: self.battery,
            scan_progress: self.scan_progress,
            orbit_angle_rad: self.orbit_angle_rad,
            launch_elapsed_s: self.launch_elapsed_s,
            locked_suspect_pos: self.locked_suspect_pos,
            tick: self.tick,
        }
    }

    /// Restore a previously captured rollback snapshot bit-for-bit.
    pub fn restore_snapshot(&mut self, snapshot: KiteDroneSnapshot) {
        self.state = snapshot.state;
        self.position = snapshot.position;
        self.velocity = snapshot.velocity;
        self.battery = snapshot.battery;
        self.scan_progress = snapshot.scan_progress;
        self.orbit_angle_rad = snapshot.orbit_angle_rad;
        self.launch_elapsed_s = snapshot.launch_elapsed_s;
        self.locked_suspect_pos = snapshot.locked_suspect_pos;
        self.tick = snapshot.tick;
    }

    /// Deterministic 64-bit FNV-1a state hash for rollback desync detection.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_write_u64(&mut h, self.tick);
        let state_tag: u64 = match self.state {
            KiteDroneState::DockedOnSpinner => 0,
            KiteDroneState::Launching => 1,
            KiteDroneState::OrbitingSpinner => 2,
            KiteDroneState::PursuingSuspect(_) => 3,
            KiteDroneState::TetheredScan => 4,
            KiteDroneState::ReturningToDock => 5,
        };
        fnv1a_write_u64(&mut h, state_tag);
        if let KiteDroneState::PursuingSuspect(p) = self.state {
            fnv1a_write_vec3(&mut h, p);
        }
        fnv1a_write_vec3(&mut h, self.position);
        fnv1a_write_vec3(&mut h, self.velocity);
        fnv1a_write_f32(&mut h, self.battery);
        fnv1a_write_f32(&mut h, self.scan_progress);
        fnv1a_write_f32(&mut h, self.orbit_angle_rad);
        fnv1a_write_f32(&mut h, self.launch_elapsed_s);
        if let Some(target) = self.locked_suspect_pos {
            fnv1a_write_u64(&mut h, 1);
            fnv1a_write_vec3(&mut h, target);
        } else {
            fnv1a_write_u64(&mut h, 0);
        }
        h
    }

    /// Step the `KITE` drone state machine and kinematics relative to its parent `SABLE` spinner.
    pub fn step(
        &mut self,
        dt: f32,
        input: KiteDroneInput,
        spinner_position: Vec3,
        spinner_rotation: Quat,
        spinner_velocity: Vec3,
    ) -> KiteDroneTelemetry {
        let dock_world = spinner_position + spinner_rotation * self.feel.dock_offset_local;
        let dist_before = (self.position - spinner_position).length();
        let max_range = self.feel.max_tether_range_m.max(1.0);

        if dt <= 0.0 || !dt.is_finite() {
            return KiteDroneTelemetry {
                state: self.state,
                battery: self.battery,
                distance_to_spinner_m: dist_before,
                signal_strength: (1.0 - dist_before / max_range).clamp(0.0, 1.0),
                scan_progress: self.scan_progress,
                scan_complete: self.scan_progress >= 1.0 - 1e-4,
                tether_breached: dist_before > max_range,
                low_battery_triggered: self.battery <= self.feel.low_battery_threshold,
                auto_recall_triggered: false,
            };
        }

        let mut tether_breached = false;
        let mut low_battery_triggered = false;
        let mut auto_recall_triggered = false;

        // 1. Update battery charge & check automatic tether/battery recall envelope.
        if self.state == KiteDroneState::DockedOnSpinner {
            self.battery = (self.battery + self.feel.dock_recharge_rate_per_s * dt).clamp(0.0, 1.0);
        } else {
            let drain_scale = match self.state {
                KiteDroneState::PursuingSuspect(_) | KiteDroneState::TetheredScan => 1.25,
                _ => 1.0,
            };
            self.battery =
                (self.battery - self.feel.battery_drain_per_s * drain_scale * dt).clamp(0.0, 1.0);

            tether_breached = dist_before > max_range;
            low_battery_triggered = self.battery <= self.feel.low_battery_threshold;

            if self.state != KiteDroneState::ReturningToDock
                && (tether_breached || low_battery_triggered)
            {
                self.state = KiteDroneState::ReturningToDock;
                auto_recall_triggered = true;
            }
        }

        // 2. State machine transitions & kinematic steering.
        match self.state {
            KiteDroneState::DockedOnSpinner => {
                self.position = dock_world;
                self.velocity = spinner_velocity;
                self.launch_elapsed_s = 0.0;
                if input.launch && self.battery > (self.feel.low_battery_threshold + 0.05).min(0.95)
                {
                    self.state = KiteDroneState::Launching;
                    self.scan_progress = 0.0;
                    self.locked_suspect_pos = input.suspect_target;
                    let spinner_up = (spinner_rotation * Vec3::Y).normalize_or(Vec3::Y);
                    self.velocity = spinner_velocity + spinner_up * self.feel.launch_speed_mps;
                }
            }
            KiteDroneState::Launching => {
                self.launch_elapsed_s += dt;
                let launch_target = dock_world + Vec3::Y * self.feel.orbit_height_m;
                self.steer_toward(launch_target, spinner_velocity, self.feel.max_speed_mps, dt);
                if self.launch_elapsed_s >= self.feel.launch_duration_s {
                    if input.recall {
                        self.state = KiteDroneState::ReturningToDock;
                    } else if input.pursue_suspect
                        && let Some(target) = input.suspect_target
                    {
                        self.locked_suspect_pos = Some(target);
                        self.state = KiteDroneState::PursuingSuspect(target);
                    } else {
                        self.state = KiteDroneState::OrbitingSpinner;
                    }
                }
            }
            KiteDroneState::OrbitingSpinner => {
                self.orbit_angle_rad =
                    (self.orbit_angle_rad + self.feel.orbit_angular_speed_rad_s * dt) % TAU;
                let orbit_offset = Vec3::new(
                    self.orbit_angle_rad.cos() * self.feel.orbit_radius_m,
                    self.feel.orbit_height_m,
                    self.orbit_angle_rad.sin() * self.feel.orbit_radius_m,
                );
                self.steer_toward(
                    spinner_position + orbit_offset,
                    spinner_velocity,
                    self.feel.max_speed_mps,
                    dt,
                );
                if input.recall {
                    self.state = KiteDroneState::ReturningToDock;
                } else if input.pursue_suspect
                    && let Some(target) = input.suspect_target
                {
                    self.locked_suspect_pos = Some(target);
                    self.state = KiteDroneState::PursuingSuspect(target);
                }
            }
            KiteDroneState::PursuingSuspect(mut target) => {
                if input.recall {
                    self.state = KiteDroneState::ReturningToDock;
                } else {
                    if let Some(updated) = input.suspect_target {
                        target = updated;
                    }
                    self.locked_suspect_pos = Some(target);
                    let vantage = target + Vec3::Y * self.feel.scan_hover_height_m;
                    self.steer_toward(vantage, Vec3::ZERO, self.feel.max_speed_mps, dt);

                    let dist_to_suspect = (self.position - target).length();
                    if dist_to_suspect <= self.feel.scan_engage_radius_m {
                        self.state = KiteDroneState::TetheredScan;
                    } else {
                        self.state = KiteDroneState::PursuingSuspect(target);
                    }
                }
            }
            KiteDroneState::TetheredScan => {
                if input.recall {
                    self.state = KiteDroneState::ReturningToDock;
                } else {
                    if let Some(updated) = input.suspect_target {
                        self.locked_suspect_pos = Some(updated);
                    }
                    if let Some(target) = self.locked_suspect_pos {
                        self.orbit_angle_rad = (self.orbit_angle_rad
                            + self.feel.orbit_angular_speed_rad_s * 1.4 * dt)
                            % TAU;
                        let scan_radius = (self.feel.scan_engage_radius_m * 0.45).max(2.0);
                        let vantage = target
                            + Vec3::new(
                                self.orbit_angle_rad.cos() * scan_radius,
                                self.feel.scan_hover_height_m,
                                self.orbit_angle_rad.sin() * scan_radius,
                            );
                        self.steer_toward(vantage, Vec3::ZERO, self.feel.max_speed_mps, dt);

                        let dist_to_suspect = (self.position - target).length();
                        if dist_to_suspect <= self.feel.scan_max_radius_m {
                            self.scan_progress = (self.scan_progress
                                + self.feel.scan_rate_per_s * dt)
                                .clamp(0.0, 1.0);
                        } else {
                            self.state = KiteDroneState::PursuingSuspect(target);
                        }
                    } else {
                        self.state = KiteDroneState::OrbitingSpinner;
                    }
                }
            }
            KiteDroneState::ReturningToDock => {
                self.steer_toward(dock_world, spinner_velocity, self.feel.return_speed_mps, dt);
                if (self.position - dock_world).length() <= self.feel.dock_capture_radius_m {
                    self.position = dock_world;
                    self.velocity = spinner_velocity;
                    self.state = KiteDroneState::DockedOnSpinner;
                }
            }
        }

        self.tick += 1;

        let dist_after = (self.position - spinner_position).length();
        let signal_strength = (1.0 - dist_after / max_range).clamp(0.0, 1.0);
        KiteDroneTelemetry {
            state: self.state,
            battery: self.battery,
            distance_to_spinner_m: dist_after,
            signal_strength,
            scan_progress: self.scan_progress,
            scan_complete: self.scan_progress >= 1.0 - 1e-4,
            tether_breached: dist_after > max_range || tether_breached,
            low_battery_triggered: low_battery_triggered
                || self.battery <= self.feel.low_battery_threshold,
            auto_recall_triggered,
        }
    }

    fn steer_toward(&mut self, target_pos: Vec3, base_vel: Vec3, max_speed: f32, dt: f32) {
        let to_target = target_pos - self.position;
        let desired_rel = to_target * self.feel.guidance_gain;
        let rel_speed = desired_rel.length();
        let clamped_rel = if rel_speed > max_speed && rel_speed > 1e-4 {
            desired_rel * (max_speed / rel_speed)
        } else {
            desired_rel
        };
        let desired_vel = base_vel + clamped_rel;
        let blend = (self.feel.guidance_gain * dt).clamp(0.0, 1.0);
        self.velocity = self.velocity.lerp(desired_vel, blend);
        self.position += self.velocity * dt;
    }
}

// ============================================================================
// 3. EcbDiamond & SmashDiKnockback (melee-pc Platform/3D Fighter Physics)
// ============================================================================

/// 2D platform stage surface (solid ground/block or one-way pass-through platform).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StagePlatform2D {
    pub min: Vec2,
    pub max: Vec2,
    /// When `true`, fighters can rise through from below and only land from above.
    pub pass_through: bool,
}

impl StagePlatform2D {
    /// Construct a solid rectangular stage geometry block.
    #[must_use]
    pub const fn solid(min: Vec2, max: Vec2) -> Self {
        Self {
            min,
            max,
            pass_through: false,
        }
    }

    /// Construct a one-way pass-through platform surface.
    #[must_use]
    pub const fn one_way(min_x: f32, max_x: f32, y: f32, thickness: f32) -> Self {
        Self {
            min: Vec2::new(min_x, y - thickness.abs()),
            max: Vec2::new(max_x, y),
            pass_through: true,
        }
    }
}

/// Which edge of a stage surface a ledge occupies.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum LedgeSide {
    /// Leftmost corner of the platform; approaches come from the left facing right (`+1.0`).
    Left,
    /// Rightmost corner of the platform; approaches come from the right facing left (`-1.0`).
    Right,
}

/// Stage ledge anchor checked against [`LedgeSweetspotBox`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StageLedge2D {
    pub position: Vec2,
    pub side: LedgeSide,
    pub occupied: bool,
}

/// Fighter-relative ledge-grab sweetspot box around bone centroid/origin.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LedgeSweetspotBox {
    /// Forward horizontal reach along fighter facing direction (`m`).
    pub forward_reach: f32,
    /// Optional backward reach behind fighter (`m`, typically `0.0` unless up-B reverse grab).
    pub backward_reach: f32,
    /// Lowest Y offset relative to fighter origin that can catch a ledge (`m`).
    pub bottom_offset: f32,
    /// Highest Y offset relative to fighter origin that can catch a ledge (`m`).
    pub top_offset: f32,
    /// Maximum upward vertical velocity permitted to snap to the ledge (`m/s`).
    pub max_rising_vel_mps: f32,
    /// Whether facing away from the ledge is allowed (e.g., certain specials).
    pub allow_facing_away: bool,
}

impl Default for LedgeSweetspotBox {
    fn default() -> Self {
        Self {
            forward_reach: 0.85,
            backward_reach: 0.15,
            bottom_offset: 0.10,
            top_offset: 1.55,
            max_rising_vel_mps: 0.25,
            allow_facing_away: false,
        }
    }
}

/// Fighter kinematics & input state evaluated against a [`LedgeSweetspotBox`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LedgeGrabContext {
    pub fighter_pos: Vec2,
    pub fighter_vel: Vec2,
    pub facing_sign: f32,
    pub holding_down: bool,
    pub ledge_regrab_cooldown_frames: u32,
}

/// Result of a ledge-grab sweetspot query.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LedgeGrabResult {
    pub grabbed: bool,
    pub hang_position: Option<Vec2>,
}

/// Outcome of resolving [`EcbDiamond`] against stage platforms.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct EcbCollisionOutcome {
    pub on_ground: bool,
    pub hit_ceiling: bool,
    pub hit_left_wall: bool,
    pub hit_right_wall: bool,
    pub ground_snap_suppressed: bool,
}

/// 4-point Environmental Collision Box (ECB) diamond around a fighter's bone centroid,
/// modeled cleanly after `melee-pc` / `doldecomp/melee`.
///
/// Offsets are relative to the fighter origin/centroid:
/// - `bottom <= top` (vertical bounds)
/// - `left <= 0.0 <= right` (horizontal bounds)
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct EcbDiamond {
    pub bottom: f32,
    pub top: f32,
    pub left: f32,
    pub right: f32,
    /// Remaining frames after jump squat during which downward ground snapping is locked out.
    pub no_ground_snap_frames: u32,
    /// Minimum upward clamp applied to `bottom` while `no_ground_snap_frames > 0`.
    pub locked_air_bottom_offset: f32,
}

impl Default for EcbDiamond {
    fn default() -> Self {
        Self {
            bottom: 0.0,
            top: 1.65,
            left: -0.45,
            right: 0.45,
            no_ground_snap_frames: 0,
            locked_air_bottom_offset: 0.35,
        }
    }
}

impl EcbDiamond {
    /// Construct an ECB diamond from explicit signed offsets around fighter centroid.
    #[must_use]
    pub fn new(bottom: f32, top: f32, left: f32, right: f32) -> Self {
        let min_b = bottom.min(top - 0.1);
        let max_t = top.max(min_b + 0.1);
        let min_l = left.min(-0.05);
        let max_r = right.max(0.05);
        Self {
            bottom: min_b,
            top: max_t,
            left: min_l,
            right: max_r,
            no_ground_snap_frames: 0,
            locked_air_bottom_offset: (min_b + 0.35).min(max_t - 0.15),
        }
    }

    /// World-space 4 diamond vertices `[bottom, right, top, left]` around `origin`.
    #[must_use]
    pub fn vertices(&self, origin: Vec2) -> [Vec2; 4] {
        let mid_y = 0.5 * (self.bottom + self.top);
        let mid_x = 0.5 * (self.left + self.right);
        [
            Vec2::new(origin.x + mid_x, origin.y + self.bottom),
            Vec2::new(origin.x + self.right, origin.y + mid_y),
            Vec2::new(origin.x + mid_x, origin.y + self.top),
            Vec2::new(origin.x + self.left, origin.y + mid_y),
        ]
    }

    /// Enter airborne jump state right after jump squat, setting `no_ground_snap_frames`
    /// (canonically `10` frames in Melee) and lifting the ECB bottom vertex so the fighter
    /// cannot snap back to the floor on frame 1.
    pub fn enter_airborne_from_jumpsquat(
        &mut self,
        no_ground_snap_frames: u32,
        air_bottom_raise: f32,
    ) {
        self.no_ground_snap_frames = no_ground_snap_frames;
        let raised = (self.bottom + air_bottom_raise.max(0.0)).min(self.top - 0.1);
        self.locked_air_bottom_offset = raised;
        if no_ground_snap_frames > 0 {
            self.bottom = self.bottom.max(raised);
        }
    }

    /// Advance ECB state by one 60 Hz frame, decrementing `no_ground_snap_frames`.
    pub fn tick_frame(&mut self) {
        if self.no_ground_snap_frames > 0 {
            self.no_ground_snap_frames -= 1;
        }
    }

    /// Update ECB offsets dynamically from animated skeleton bone bounds relative to centroid,
    /// preserving the `no_ground_snap_frames` bottom lock while active.
    pub fn update_from_bone_extents(
        &mut self,
        bone_bottom: f32,
        bone_top: f32,
        bone_left: f32,
        bone_right: f32,
        min_half_width: f32,
        min_height: f32,
    ) {
        let hw = min_half_width.max(0.05);
        let mh = min_height.max(0.1);
        let mut next_bottom = bone_bottom;
        if self.no_ground_snap_frames > 0 {
            next_bottom = next_bottom.max(self.locked_air_bottom_offset);
        }
        let next_top = bone_top.max(next_bottom + mh);
        let next_left = bone_left.min(-hw);
        let next_right = bone_right.max(hw);
        self.bottom = next_bottom;
        self.top = next_top;
        self.left = next_left;
        self.right = next_right;
    }

    /// Exact asymmetric L1 diamond containment test for world point `p` when ECB is at `origin`.
    #[must_use]
    pub fn contains_point(&self, origin: Vec2, p: Vec2) -> bool {
        let mid = Vec2::new(
            origin.x + 0.5 * (self.left + self.right),
            origin.y + 0.5 * (self.bottom + self.top),
        );
        let dx = p.x - mid.x;
        let dy = p.y - mid.y;
        let hx = if dx >= 0.0 {
            (origin.x + self.right - mid.x).max(1e-4)
        } else {
            (mid.x - (origin.x + self.left)).max(1e-4)
        };
        let hy = if dy >= 0.0 {
            (origin.y + self.top - mid.y).max(1e-4)
        } else {
            (mid.y - (origin.y + self.bottom)).max(1e-4)
        };
        (dx.abs() / hx) + (dy.abs() / hy) <= 1.0 + 1e-5
    }

    /// Resolve ECB diamond stage collisions against `platforms`, updating `position` and `velocity`.
    ///
    /// Respects `no_ground_snap_frames`: while active, pass-through platforms are skipped and
    /// downward floor-snapping is suppressed so early jump frames never stick to the floor.
    pub fn resolve_stage_collision(
        &mut self,
        position: &mut Vec2,
        velocity: &mut Vec2,
        prev_position: Vec2,
        platforms: &[StagePlatform2D],
        ground_snap_dist: f32,
        drop_through_platforms: bool,
    ) -> EcbCollisionOutcome {
        let mut outcome = EcbCollisionOutcome {
            ground_snap_suppressed: self.no_ground_snap_frames > 0,
            ..Default::default()
        };

        let mid_y_offset = 0.5 * (self.bottom + self.top);
        let mid_x_offset = 0.5 * (self.left + self.right);

        for plat in platforms {
            if plat.pass_through {
                if drop_through_platforms || self.no_ground_snap_frames > 0 || velocity.y > 0.0 {
                    continue;
                }
                let foot_x = position.x + mid_x_offset;
                let prev_bottom_y = prev_position.y + self.bottom;
                let cur_bottom_y = position.y + self.bottom;
                if foot_x >= plat.min.x
                    && foot_x <= plat.max.x
                    && prev_bottom_y >= plat.max.y - 0.05
                    && cur_bottom_y <= plat.max.y
                {
                    position.y = plat.max.y - self.bottom;
                    velocity.y = 0.0;
                    outcome.on_ground = true;
                }
                continue;
            }

            // Solid platform: check ECB 4 vertices (wall left/right, ceiling top, floor bottom).
            let vert_y = position.y + mid_y_offset;
            if vert_y > plat.min.y + 0.02 && vert_y < plat.max.y - 0.02 {
                // Right diamond point vs platform left wall
                let right_x = position.x + self.right;
                if right_x > plat.min.x && (position.x + mid_x_offset) < plat.min.x {
                    position.x = plat.min.x - self.right;
                    if velocity.x > 0.0 {
                        velocity.x = 0.0;
                    }
                    outcome.hit_right_wall = true;
                }
                // Left diamond point vs platform right wall
                let left_x = position.x + self.left;
                if left_x < plat.max.x && (position.x + mid_x_offset) > plat.max.x {
                    position.x = plat.max.x - self.left;
                    if velocity.x < 0.0 {
                        velocity.x = 0.0;
                    }
                    outcome.hit_left_wall = true;
                }
            }

            let foot_x = position.x + mid_x_offset;
            if foot_x >= plat.min.x && foot_x <= plat.max.x {
                // Top vertex vs ceiling
                let top_y = position.y + self.top;
                if top_y > plat.min.y
                    && (position.y + mid_y_offset) < plat.min.y
                    && velocity.y > 0.0
                {
                    position.y = plat.min.y - self.top;
                    velocity.y = 0.0;
                    outcome.hit_ceiling = true;
                }

                // Bottom vertex vs floor (respecting no_ground_snap_frames while ascending)
                let bottom_y = position.y + self.bottom;
                let prev_bottom_y = prev_position.y + self.bottom;
                let snap = if self.no_ground_snap_frames > 0 {
                    0.0
                } else {
                    ground_snap_dist.max(0.0)
                };
                let allow_land = self.no_ground_snap_frames == 0 || velocity.y < 0.0;

                if allow_land
                    && velocity.y <= 0.0
                    && prev_bottom_y >= plat.max.y - 0.1
                    && bottom_y <= plat.max.y + snap
                    && bottom_y >= plat.min.y
                {
                    position.y = plat.max.y - self.bottom;
                    velocity.y = 0.0;
                    outcome.on_ground = true;
                }
            }
        }

        outcome
    }

    /// Check whether a fighter matching `ctx` catches `ledge` inside `sweetspot`.
    #[must_use]
    pub fn check_ledge_grab(
        &self,
        ctx: LedgeGrabContext,
        sweetspot: &LedgeSweetspotBox,
        ledge: &StageLedge2D,
    ) -> LedgeGrabResult {
        if ctx.holding_down || ctx.ledge_regrab_cooldown_frames > 0 || ledge.occupied {
            return LedgeGrabResult {
                grabbed: false,
                hang_position: None,
            };
        }
        if ctx.fighter_vel.y > sweetspot.max_rising_vel_mps {
            return LedgeGrabResult {
                grabbed: false,
                hang_position: None,
            };
        }

        let facing = if ctx.facing_sign >= 0.0 { 1.0 } else { -1.0 };
        let needed_facing = match ledge.side {
            LedgeSide::Left => 1.0,
            LedgeSide::Right => -1.0,
        };
        if !sweetspot.allow_facing_away && (facing * needed_facing) < 0.0 {
            return LedgeGrabResult {
                grabbed: false,
                hang_position: None,
            };
        }

        // Convert ledge position into fighter-facing local space.
        let local_fwd = (ledge.position.x - ctx.fighter_pos.x) * facing;
        let local_y = ledge.position.y - ctx.fighter_pos.y;

        let in_x = local_fwd >= -sweetspot.backward_reach && local_fwd <= sweetspot.forward_reach;
        let in_y = local_y >= sweetspot.bottom_offset && local_y <= sweetspot.top_offset;

        if in_x && in_y {
            let hang_offset_x = match ledge.side {
                LedgeSide::Left => self.left - 0.05,
                LedgeSide::Right => self.right + 0.05,
            };
            let hang_pos = Vec2::new(
                ledge.position.x + hang_offset_x,
                ledge.position.y - self.top * 0.75,
            );
            LedgeGrabResult {
                grabbed: true,
                hang_position: Some(hang_pos),
            }
        } else {
            LedgeGrabResult {
                grabbed: false,
                hang_position: None,
            }
        }
    }

    /// Project a 3D fighter position into the 2D stage XY plane `(x, y)` for 3D fighters.
    #[must_use]
    pub const fn to_stage_xy(pos_3d: Vec3) -> Vec2 {
        Vec2::new(pos_3d.x, pos_3d.y)
    }
}

/// Configuration parameters for [`SmashDiKnockback`] (`melee-pc` SDI & DI solver).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SmashDiConfig {
    /// World displacement per valid hitlag-tick SDI stick pulse (`m`).
    pub sdi_distance: f32,
    /// Minimum stick magnitude (`0.0..=1.0`) required to register an SDI pulse.
    pub sdi_stick_threshold: f32,
    /// Minimum stick angular delta (`rad`) between consecutive hitlag ticks to register a fresh SDI pulse.
    pub sdi_angle_delta_rad: f32,
    /// Maximum perpendicular trajectory DI angle deflection (`deg`, canonically `18.0`).
    pub max_di_angle_deg: f32,
    /// Minimum stick magnitude to engage trajectory DI.
    pub di_deadzone: f32,
    /// Conversion factor from canonical knockback units to launch speed (`m/s` per KB unit).
    pub velocity_per_kb: f32,
}

impl Default for SmashDiConfig {
    fn default() -> Self {
        Self {
            sdi_distance: 0.42,
            sdi_stick_threshold: 0.70,
            sdi_angle_delta_rad: 0.30,
            max_di_angle_deg: 18.0,
            di_deadzone: 0.15,
            velocity_per_kb: 0.18,
        }
    }
}

/// Attack & target parameters for canonical `melee-pc` knockback calculation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SmashAttackSpec {
    /// Defender damage percentage evaluated in the canonical knockback formula (`%`).
    pub percent: f32,
    /// Attack damage (`%`).
    pub damage: f32,
    /// Defender weight (Melee canonical `100.0` baseline).
    pub weight: f32,
    /// Normalized knockback growth scalar (e.g., `1.0` = Melee `100` KBG).
    pub growth: f32,
    /// Base knockback (`BKB`).
    pub base: f32,
    /// Base launch angle in degrees (`0°` = horizontal forward, `90°` = straight up).
    pub launch_angle_deg: f32,
    /// Attack horizontal facing (`+1.0` launches rightward, `-1.0` launches leftward).
    pub attacker_facing: f32,
    /// Hitlag duration in 60 Hz frames.
    pub hitlag_ticks: u32,
}

/// Output from [`SmashDiKnockback::solve`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SmashHitSolution {
    /// Raw scalar knockback magnitude from the canonical Melee formula.
    pub knockback: f32,
    /// Total world displacement accumulated from hitlag-tick SDI pulses.
    pub sdi_displacement: Vec2,
    /// Number of valid SDI stick pulses triggered across hitlag ticks.
    pub sdi_pulse_count: u32,
    /// Trajectory DI deflection angle applied (`rad`, bounded within `+-18°`).
    pub di_angle_offset_rad: f32,
    /// Final launch angle in world XY plane (`rad`).
    pub final_launch_angle_rad: f32,
    /// Final launch velocity vector (`m/s`).
    pub launch_velocity: Vec2,
}

/// Stateful per-hitlag-tick SDI & launch tracker for rollback-safe frame-by-frame fighter combat.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SmashHitstunTracker {
    pub remaining_hitlag_ticks: u32,
    pub prev_stick: Vec2,
    pub total_sdi_displacement: Vec2,
    pub sdi_pulse_count: u32,
    pub attack: SmashAttackSpec,
}

/// Canonical `melee-pc` knockback, per-hitlag-tick SDI, and `+-18°` trajectory DI solver.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct SmashDiKnockback {
    pub config: SmashDiConfig,
}

impl SmashDiKnockback {
    /// Construct a solver with explicit [`SmashDiConfig`].
    #[must_use]
    pub const fn new(config: SmashDiConfig) -> Self {
        Self { config }
    }

    /// Canonical *Super Smash Bros. Melee* knockback formula:
    /// `(((percent/10 + percent*damage/20) * (200/(weight+100)) * 1.4 + 18) * growth) + base`
    #[must_use]
    pub fn canonical_knockback(
        percent: f32,
        damage: f32,
        weight: f32,
        growth: f32,
        base: f32,
    ) -> f32 {
        let p = percent.max(0.0);
        let d = damage.max(0.0);
        let w = weight.max(1.0);
        let g = growth.max(0.0);
        let b = base.max(0.0);
        let core = (p / 10.0 + (p * d) / 20.0) * (200.0 / (w + 100.0)) * 1.4 + 18.0;
        (core * g) + b
    }

    /// Standard Melee hitlag tick estimate: `floor(damage / 3.0) + 3` scaled by electric multiplier.
    #[must_use]
    pub fn hitlag_ticks_for_damage(damage: f32, is_electric: bool) -> u32 {
        let base_ticks = (damage.max(0.0) / 3.0).floor() + 3.0;
        let mult = if is_electric { 1.5 } else { 1.0 };
        (base_ticks * mult).floor().clamp(0.0, 60.0) as u32
    }

    /// Compute canonical base launch direction in world XY from `launch_angle_deg` and `attacker_facing`.
    #[must_use]
    pub fn base_launch_direction(launch_angle_deg: f32, attacker_facing: f32) -> Vec2 {
        let rad = launch_angle_deg.to_radians();
        let facing = if attacker_facing >= 0.0 { 1.0 } else { -1.0 };
        Vec2::new(rad.cos() * facing, rad.sin()).normalize_or(Vec2::X)
    }

    /// Compute `+-18°` max perpendicular trajectory DI angle offset (`rad`) for `di_stick`.
    #[must_use]
    pub fn compute_di_angle_offset_rad(&self, base_launch_dir: Vec2, di_stick: Vec2) -> f32 {
        let dir = base_launch_dir.normalize_or_zero();
        if dir.length_squared() <= 1e-6 || di_stick.length() < self.config.di_deadzone {
            return 0.0;
        }
        let stick = if di_stick.length() > 1.0 {
            di_stick.normalize()
        } else {
            di_stick
        };
        let perp = Vec2::new(-dir.y, dir.x);
        let perp_proj = stick.dot(perp).clamp(-1.0, 1.0);
        // Quadratic Melee DI response: 0 deg when parallel, full +-18 deg when perpendicular.
        let shaped = perp_proj * perp_proj.abs();
        shaped * self.config.max_di_angle_deg.to_radians()
    }

    /// Evaluate whether a stick transition from `prev_stick` to `cur_stick` triggers an SDI pulse,
    /// returning the displacement vector when triggered.
    #[must_use]
    pub fn evaluate_sdi_tick_pulse(&self, prev_stick: Vec2, cur_stick: Vec2) -> Option<Vec2> {
        let cur_len = cur_stick.length();
        if cur_len < self.config.sdi_stick_threshold || !cur_stick.is_finite() {
            return None;
        }
        let cur_dir = cur_stick / cur_len;
        let prev_len = prev_stick.length();
        let triggered = if prev_len < self.config.sdi_stick_threshold {
            true
        } else {
            let prev_dir = prev_stick / prev_len;
            let dot = cur_dir.dot(prev_dir).clamp(-1.0, 1.0);
            dot.acos() >= self.config.sdi_angle_delta_rad
        };
        if triggered {
            Some(cur_dir * self.config.sdi_distance.max(0.0))
        } else {
            None
        }
    }

    /// Solve complete knockback, accumulated hitlag-tick SDI pulses, and `+-18°` trajectory DI.
    #[must_use]
    pub fn solve(
        &self,
        attack: SmashAttackSpec,
        hitlag_stick_samples: &[Vec2],
        final_di_stick: Vec2,
    ) -> SmashHitSolution {
        let knockback = Self::canonical_knockback(
            attack.percent,
            attack.damage,
            attack.weight,
            attack.growth,
            attack.base,
        );

        let mut total_sdi = Vec2::ZERO;
        let mut pulse_count = 0_u32;
        let mut prev_stick = Vec2::ZERO;

        for &sample in hitlag_stick_samples
            .iter()
            .take(attack.hitlag_ticks as usize)
        {
            if let Some(disp) = self.evaluate_sdi_tick_pulse(prev_stick, sample) {
                total_sdi += disp;
                pulse_count += 1;
            }
            prev_stick = sample;
        }

        let base_dir = Self::base_launch_direction(attack.launch_angle_deg, attack.attacker_facing);
        let di_offset = self.compute_di_angle_offset_rad(base_dir, final_di_stick);
        let final_dir = Vec2::from_angle(di_offset)
            .rotate(base_dir)
            .normalize_or(base_dir);
        let speed = knockback * self.config.velocity_per_kb.max(0.0);

        SmashHitSolution {
            knockback,
            sdi_displacement: total_sdi,
            sdi_pulse_count: pulse_count,
            di_angle_offset_rad: di_offset,
            final_launch_angle_rad: final_dir.y.atan2(final_dir.x),
            launch_velocity: final_dir * speed,
        }
    }

    /// Begin stateful frame-by-frame hitlag tracking for rollback fighters.
    #[must_use]
    pub const fn begin_hitstun(&self, attack: SmashAttackSpec) -> SmashHitstunTracker {
        SmashHitstunTracker {
            remaining_hitlag_ticks: attack.hitlag_ticks,
            prev_stick: Vec2::ZERO,
            total_sdi_displacement: Vec2::ZERO,
            sdi_pulse_count: 0,
            attack,
        }
    }

    /// Step one hitlag tick on `tracker`, applying SDI displacement if a stick pulse occurred
    /// and returning `Some(launch_velocity)` on the frame hitlag expires.
    pub fn step_hitlag_tick(
        &self,
        tracker: &mut SmashHitstunTracker,
        fighter_pos: &mut Vec2,
        stick: Vec2,
    ) -> Option<SmashHitSolution> {
        if tracker.remaining_hitlag_ticks > 0 {
            if let Some(disp) = self.evaluate_sdi_tick_pulse(tracker.prev_stick, stick) {
                *fighter_pos += disp;
                tracker.total_sdi_displacement += disp;
                tracker.sdi_pulse_count += 1;
            }
            tracker.prev_stick = stick;
            tracker.remaining_hitlag_ticks -= 1;
        }

        if tracker.remaining_hitlag_ticks == 0 {
            let knockback = Self::canonical_knockback(
                tracker.attack.percent,
                tracker.attack.damage,
                tracker.attack.weight,
                tracker.attack.growth,
                tracker.attack.base,
            );
            let base_dir = Self::base_launch_direction(
                tracker.attack.launch_angle_deg,
                tracker.attack.attacker_facing,
            );
            let di_offset = self.compute_di_angle_offset_rad(base_dir, stick);
            let final_dir = Vec2::from_angle(di_offset)
                .rotate(base_dir)
                .normalize_or(base_dir);
            let speed = knockback * self.config.velocity_per_kb.max(0.0);
            Some(SmashHitSolution {
                knockback,
                sdi_displacement: tracker.total_sdi_displacement,
                sdi_pulse_count: tracker.sdi_pulse_count,
                di_angle_offset_rad: di_offset,
                final_launch_angle_rad: final_dir.y.atan2(final_dir.x),
                launch_velocity: final_dir * speed,
            })
        } else {
            None
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sable_spinner_floor_repulsor_canyon_ceiling_and_horizon_stabilization() {
        let world = PhysicsWorldState::new();
        let mut spinner =
            SableSpinnerRig::new(Vec3::new(0.0, 0.7, 0.0), SableSpinnerFeelSpec::default());
        spinner.linear_velocity = Vec3::new(0.0, -4.0, 0.0);
        let dt = 1.0 / 60.0;

        // 1. Repulsor cushion catches downward drop without ground clipping and settles at hover height.
        for _ in 0..180 {
            let tel = spinner.step(dt, SableSpinnerInput::default(), &world);
            assert!(
                spinner.position.y > 0.1,
                "spinner clipped into ground: y={}",
                spinner.position.y
            );
            assert!(tel.repulsor_force_n >= 0.0);
        }
        assert!(
            (spinner.position.y - spinner.feel.target_hover_altitude_m).abs() < 0.25,
            "expected hover settle near {}, got {}",
            spinner.feel.target_hover_altitude_m,
            spinner.position.y
        );

        // 2. Vectored pitch/roll/yaw thrusters bank & advance; releasing auto-levels horizon.
        for _ in 0..45 {
            spinner.step(
                dt,
                SableSpinnerInput {
                    throttle: 1.0,
                    strafe: 0.4,
                    roll_cmd: 0.7,
                    pitch_cmd: 0.5,
                    yaw_cmd: 0.5,
                    ..Default::default()
                },
                &world,
            );
        }
        let speed_before_release = spinner.linear_velocity.length();
        assert!(speed_before_release > 10.0);
        let (_, roll_banked) = spinner.current_pitch_roll_rad();
        assert!(
            roll_banked.abs() > 0.15,
            "expected banked roll while maneuvering"
        );

        for _ in 0..120 {
            spinner.step(dt, SableSpinnerInput::default(), &world);
        }
        let (pitch_leveled, roll_leveled) = spinner.current_pitch_roll_rad();
        assert!(
            pitch_leveled.abs() < 0.04 && roll_leveled.abs() < 0.04,
            "expected auto-level horizon restoration, got pitch={pitch_leveled}, roll={roll_leveled}"
        );

        // 3. Urban street-canyon ceiling clamp blocks vertical climb past canyon_ceiling_m.
        let mut last_tel = spinner.step(dt, SableSpinnerInput::default(), &world);
        for _ in 0..360 {
            last_tel = spinner.step(
                dt,
                SableSpinnerInput {
                    vertical: 1.0,
                    ..Default::default()
                },
                &world,
            );
        }
        assert!(
            spinner.position.y <= spinner.feel.canyon_ceiling_m + 1e-4,
            "exceeded canyon ceiling: y={}",
            spinner.position.y
        );
        assert!(
            last_tel.ceiling_clamped || (spinner.feel.canyon_ceiling_m - spinner.position.y) < 0.5
        );

        // 3b. Overhead canyon bridge static AABB clamps ascent below the bridge soffit.
        let mut canyon_world = PhysicsWorldState::new();
        canyon_world.add_static_aabb(Vec3::new(-20.0, 12.0, -20.0), Vec3::new(20.0, 18.0, 20.0));
        spinner.position = Vec3::new(0.0, 3.0, 0.0);
        spinner.desired_clearance_m = 3.0;
        spinner.linear_velocity = Vec3::ZERO;
        for _ in 0..180 {
            spinner.step(
                dt,
                SableSpinnerInput {
                    vertical: 1.0,
                    ..Default::default()
                },
                &canyon_world,
            );
        }
        assert!(
            spinner.position.y <= 12.0 - spinner.feel.ceiling_clearance_m + 0.05,
            "spinner breached overhead canyon bridge soffit: y={}",
            spinner.position.y
        );

        // 4. Pursuit siren boost overdrive exceeds normal cruise speed and advances siren phase.
        spinner.position = Vec3::new(0.0, 3.0, 0.0);
        spinner.desired_clearance_m = 3.0;
        spinner.linear_velocity = Vec3::ZERO;
        let mut boost_tel = spinner.step(dt, SableSpinnerInput::default(), &world);
        for _ in 0..150 {
            boost_tel = spinner.step(
                dt,
                SableSpinnerInput {
                    throttle: 1.0,
                    siren_overdrive: true,
                    ..Default::default()
                },
                &world,
            );
        }
        assert!(boost_tel.siren_overdrive_active);
        assert!(
            boost_tel.speed_mps > spinner.feel.cruise_speed_mps + 2.0,
            "expected overdrive speed > cruise {}, got {}",
            spinner.feel.cruise_speed_mps,
            boost_tel.speed_mps
        );
        assert!(boost_tel.overdrive_energy < 100.0);
        assert!(boost_tel.siren_phase_rad > 0.0);
    }

    #[test]
    fn sable_feel_knobs_and_rollback_hash_parity() {
        let mut feel = SableSpinnerFeelSpec::default();
        let knobs = feel.to_feel_spec_knobs();
        assert!(knobs.len() >= 10);
        assert!(feel.apply_knob("sable.canyon_ceiling_m", 90.0));
        assert!((feel.canyon_ceiling_m - 90.0).abs() < 1e-4);
        assert!(!feel.apply_knob("sable.unknown", 1.0));

        let world = PhysicsWorldState::new();
        let mut rig = SableSpinnerRig::new(Vec3::new(0.0, 2.5, 0.0), feel);
        let dt = 1.0 / 60.0;
        let drive = SableSpinnerInput {
            throttle: 0.85,
            yaw_cmd: -0.4,
            siren_overdrive: true,
            ..Default::default()
        };
        for _ in 0..30 {
            rig.step(dt, drive, &world);
        }
        let snap = rig.capture_snapshot();
        let hash_snap = rig.state_hash();

        for _ in 0..30 {
            rig.step(dt, drive, &world);
        }
        let hash_end = rig.state_hash();
        assert_ne!(hash_snap, hash_end);

        rig.restore_snapshot(snap);
        assert_eq!(rig.state_hash(), hash_snap);
        for _ in 0..30 {
            rig.step(dt, drive, &world);
        }
        assert_eq!(rig.state_hash(), hash_end);
    }

    #[test]
    fn kite_drone_full_recon_scan_and_tether_battery_auto_recall() {
        let spinner_pos = Vec3::new(0.0, 3.0, 0.0);
        let mut drone = KiteDroneController::new(spinner_pos, KiteDroneFeelSpec::default());
        let dt = 1.0 / 60.0;
        let suspect_pos = Vec3::new(18.0, 1.0, -12.0);

        // 1. Launch from dock -> OrbitingSpinner
        let tel = drone.step(
            dt,
            KiteDroneInput {
                launch: true,
                ..Default::default()
            },
            spinner_pos,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        assert_eq!(tel.state, KiteDroneState::Launching);

        for _ in 0..45 {
            drone.step(
                dt,
                KiteDroneInput::default(),
                spinner_pos,
                Quat::IDENTITY,
                Vec3::ZERO,
            );
        }
        assert_eq!(drone.state, KiteDroneState::OrbitingSpinner);

        // 2. Pursue suspect -> TetheredScan -> scan_progress reaches 1.0
        let mut scan_tel = drone.step(
            dt,
            KiteDroneInput {
                pursue_suspect: true,
                suspect_target: Some(suspect_pos),
                ..Default::default()
            },
            spinner_pos,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        assert_eq!(scan_tel.state, KiteDroneState::PursuingSuspect(suspect_pos));

        let mut entered_scan = false;
        for _ in 0..360 {
            scan_tel = drone.step(
                dt,
                KiteDroneInput {
                    pursue_suspect: true,
                    suspect_target: Some(suspect_pos),
                    ..Default::default()
                },
                spinner_pos,
                Quat::IDENTITY,
                Vec3::ZERO,
            );
            if scan_tel.state == KiteDroneState::TetheredScan {
                entered_scan = true;
            }
            if scan_tel.scan_complete {
                break;
            }
        }
        assert!(
            entered_scan,
            "drone should lock into TetheredScan near suspect"
        );
        assert!(scan_tel.scan_complete && scan_tel.scan_progress >= 0.999);

        // 3. Range breach auto-triggers ReturningToDock
        let far_spinner = Vec3::new(-180.0, 3.0, 0.0);
        let breach_tel = drone.step(
            dt,
            KiteDroneInput::default(),
            far_spinner,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        assert!(breach_tel.tether_breached);
        assert!(breach_tel.auto_recall_triggered);
        assert_eq!(breach_tel.state, KiteDroneState::ReturningToDock);

        // 4. Low battery also auto-triggers ReturningToDock and docks cleanly to recharge
        let mut drone_bat = KiteDroneController::new(spinner_pos, KiteDroneFeelSpec::default());
        drone_bat.state = KiteDroneState::OrbitingSpinner;
        drone_bat.position = spinner_pos + Vec3::new(6.0, 3.0, 0.0);
        drone_bat.battery = drone_bat.feel.low_battery_threshold - 0.01;
        let bat_tel = drone_bat.step(
            dt,
            KiteDroneInput::default(),
            spinner_pos,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        assert!(bat_tel.low_battery_triggered);
        assert!(bat_tel.auto_recall_triggered);
        assert_eq!(bat_tel.state, KiteDroneState::ReturningToDock);

        for _ in 0..180 {
            drone_bat.step(
                dt,
                KiteDroneInput::default(),
                spinner_pos,
                Quat::IDENTITY,
                Vec3::ZERO,
            );
        }
        assert_eq!(drone_bat.state, KiteDroneState::DockedOnSpinner);
        assert!(drone_bat.battery > drone_bat.feel.low_battery_threshold + 0.1);
    }

    #[test]
    fn ecb_diamond_no_ground_snap_and_ledge_grab_sweetspot() {
        let mut ecb = EcbDiamond::default();
        let floor = [StagePlatform2D::solid(
            Vec2::new(-10.0, -2.0),
            Vec2::new(10.0, 0.0),
        )];

        // Enter jump out of jump-squat with canonical 10-frame no-ground-snap window.
        ecb.enter_airborne_from_jumpsquat(10, 0.35);
        assert_eq!(ecb.no_ground_snap_frames, 10);
        assert!((ecb.bottom - 0.35).abs() < 1e-5);

        let mut pos = Vec2::new(0.0, 0.0);
        let mut vel = Vec2::new(0.0, 5.0);
        let prev = pos;
        pos += vel * (1.0 / 60.0);
        let out = ecb.resolve_stage_collision(&mut pos, &mut vel, prev, &floor, 0.25, false);
        assert!(
            !out.on_ground,
            "must not ground-snap while ascending during no_ground_snap_frames"
        );
        assert!(out.ground_snap_suppressed);

        // Ticking 10 frames clears no_ground_snap_frames and allows normal bone floor extension.
        for _ in 0..10 {
            ecb.tick_frame();
        }
        assert_eq!(ecb.no_ground_snap_frames, 0);
        ecb.update_from_bone_extents(0.0, 1.7, -0.45, 0.45, 0.35, 1.0);
        assert!((ecb.bottom - 0.0).abs() < 1e-5);

        // Diamond L1 containment checks
        assert!(ecb.contains_point(Vec2::ZERO, Vec2::new(0.0, 0.85)));
        assert!(!ecb.contains_point(Vec2::ZERO, Vec2::new(0.45, 1.69)));

        // Ledge-grab sweetspot box check
        let ledge = StageLedge2D {
            position: Vec2::new(10.0, 0.0),
            side: LedgeSide::Right,
            occupied: false,
        };
        let sweetspot = LedgeSweetspotBox::default();
        // Fighter approaching right ledge from the right, facing left (-1.0), falling gently
        let grab_ok = ecb.check_ledge_grab(
            LedgeGrabContext {
                fighter_pos: Vec2::new(10.5, -0.8),
                fighter_vel: Vec2::new(-2.0, -3.0),
                facing_sign: -1.0,
                holding_down: false,
                ledge_regrab_cooldown_frames: 0,
            },
            &sweetspot,
            &ledge,
        );
        assert!(grab_ok.grabbed);
        assert!(grab_ok.hang_position.is_some());

        // Holding down prevents ledge grab
        let grab_denied_down = ecb.check_ledge_grab(
            LedgeGrabContext {
                fighter_pos: Vec2::new(10.5, -0.8),
                fighter_vel: Vec2::new(-2.0, -3.0),
                facing_sign: -1.0,
                holding_down: true,
                ledge_regrab_cooldown_frames: 0,
            },
            &sweetspot,
            &ledge,
        );
        assert!(!grab_denied_down.grabbed);

        // Outside sweetspot reach denies grab
        let grab_denied_far = ecb.check_ledge_grab(
            LedgeGrabContext {
                fighter_pos: Vec2::new(12.5, -0.8),
                fighter_vel: Vec2::new(-2.0, -3.0),
                facing_sign: -1.0,
                holding_down: false,
                ledge_regrab_cooldown_frames: 0,
            },
            &sweetspot,
            &ledge,
        );
        assert!(!grab_denied_far.grabbed);
    }

    #[test]
    fn smash_di_knockback_formula_sdi_pulses_and_18_deg_di() {
        // Canonical Melee formula check:
        // percent=100, damage=12, weight=100, growth=1.0, base=30 -> ((10+60)*1.0*1.4 + 18)*1.0 + 30 = 146.0
        let kb = SmashDiKnockback::canonical_knockback(100.0, 12.0, 100.0, 1.0, 30.0);
        assert!((kb - 146.0).abs() < 1e-4, "expected 146.0, got {kb}");

        let solver = SmashDiKnockback::default();
        let attack = SmashAttackSpec {
            percent: 100.0,
            damage: 12.0,
            weight: 100.0,
            growth: 1.0,
            base: 30.0,
            launch_angle_deg: 45.0,
            attacker_facing: 1.0,
            hitlag_ticks: 7,
        };

        // 3 distinct SDI stick pulses separated by > 0.30 rad (or returning from neutral)
        let sticks = vec![
            Vec2::new(0.0, 1.0),
            Vec2::new(0.0, 1.0), // held steady -> no extra pulse
            Vec2::ZERO,
            Vec2::new(-1.0, 0.0),
            Vec2::new(-0.7, 0.7), // > 45 deg rotation -> triggers 3rd SDI pulse
        ];
        // Full perpendicular DI upward-left (-sin45, cos45) yields exact +18 deg deflection
        let base_dir = SmashDiKnockback::base_launch_direction(45.0, 1.0);
        let perp_ccw = Vec2::new(-base_dir.y, base_dir.x);
        let sol = solver.solve(attack, &sticks, perp_ccw);

        assert_eq!(sol.sdi_pulse_count, 3);
        assert!(sol.sdi_displacement.length() > solver.config.sdi_distance * 1.8);
        assert!(
            (sol.di_angle_offset_rad.to_degrees() - 18.0).abs() < 1e-3,
            "expected +18 deg DI, got {}",
            sol.di_angle_offset_rad.to_degrees()
        );
        assert!(
            (sol.final_launch_angle_rad.to_degrees() - 63.0).abs() < 1e-3,
            "expected 45 + 18 = 63 deg launch, got {}",
            sol.final_launch_angle_rad.to_degrees()
        );

        // Parallel DI yields 0 deg deflection; opposite perp yields -18 deg
        let zero_di = solver.compute_di_angle_offset_rad(base_dir, base_dir);
        assert!(zero_di.abs() < 1e-5);
        let neg_di = solver.compute_di_angle_offset_rad(base_dir, -perp_ccw);
        assert!((neg_di.to_degrees() + 18.0).abs() < 1e-3);

        // Stateful hitlag tick tracker matches batch solution
        let mut tracker = solver.begin_hitstun(attack);
        let mut pos = Vec2::ZERO;
        let mut release = None;
        for i in 0..attack.hitlag_ticks {
            let stick = if i < 2 {
                Vec2::new(0.0, 1.0)
            } else if i == 2 {
                Vec2::ZERO
            } else if i == 3 {
                Vec2::new(-1.0, 0.0)
            } else {
                perp_ccw
            };
            release = solver.step_hitlag_tick(&mut tracker, &mut pos, stick);
        }
        let released = release.expect("hitlag expired on final tick");
        assert!(released.sdi_pulse_count >= 2);
        assert!((released.di_angle_offset_rad.to_degrees() - 18.0).abs() < 1e-3);
        assert!((pos - released.sdi_displacement).length() < 1e-5);
    }
}
