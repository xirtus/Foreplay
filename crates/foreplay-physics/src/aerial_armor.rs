//! Aerial Flight & Tracked Armored Vehicle Physics (`foreplay-physics::aerial_armor`).
//!
//! Clean-room `MPL-2.0` Stage C vehicle/aerial physics modules designed for `Heroic Flight`
//! (hover-to-supersonic traversal) and `ModernRPG` (fixed-wing aircraft & tracked armored
//! combat vehicles):
//! - [`AerialFlightController`]: Dual-mode **Superhero Hover-to-Supersonic Flight** and
//!   **Fixed-Wing Aerodynamics** (angle-of-attack lift/drag/stall polar curve, transonic wave
//!   drag, bank-turn coordinated roll/yaw, afterburner/sonic-boom edge event, `FeelSpecKnob` export).
//! - [`TrackedTankDynamics`]: Dual-track differential torque steering (zero-radius neutral pivot
//!   spin + moving turn), lateral track scrub grip, suspension squat/dive/roll, cannon fire hull
//!   recoil impulse, and gyro-stabilized turret/barrel elevation solver (`FeelSpecKnob` export).
//!
//! Coordinate convention (matching `foreplay-physics::vehicle` & Godot 4 / Bevy):
//! `-Z` forward, `+X` right, `+Y` up.

use crate::PhysicsWorldState;
use bevy_math::{Quat, Vec3};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Wrap an angle in radians cleanly into `[-pi, pi]`.
#[inline]
#[must_use]
fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    (angle + PI).rem_euclid(TAU) - PI
}

// ============================================================================
// 1. AerialFlightController (Heroic Flight & Fixed-Wing Airplanes)
// ============================================================================

/// Active aerodynamic flight mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum FlightMode {
    /// Omnidirectional VTOL/superhero hover-to-supersonic flight with altitude stabilization.
    #[default]
    HeroicHover,
    /// Fixed-wing aerodynamic flight driven by AoA lift/drag/stall polar and coordinated bank turns.
    FixedWing,
}

/// Per-frame pilot/hero flight controls.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct FlightInput {
    /// Forward throttle / thrust command (`-1.0..=1.0`; `0.0..=1.0` for jets).
    pub throttle: f32,
    /// Lateral strafe command in `HeroicHover` (`-1.0..=1.0`, `+1.0` right).
    pub strafe: f32,
    /// Vertical hover ascend/descend in `HeroicHover` (`-1.0..=1.0`, `+1.0` up).
    pub vertical_thrust: f32,
    /// Pitch stick (`-1.0..=1.0`, `+1.0` nose up).
    pub pitch: f32,
    /// Roll stick (`-1.0..=1.0`, `+1.0` bank right / starboard wing down).
    pub roll: f32,
    /// Rudder / yaw stick (`-1.0..=1.0`, `+1.0` nose right).
    pub yaw: f32,
    /// Engage afterburner / supersonic sonic-boom boost.
    pub afterburner: bool,
}

/// Environmental atmosphere parameters for [`AerialFlightController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FlightEnvironment {
    /// Air density (`kg/m^3`, standard sea level `1.225`).
    pub air_density: f32,
    /// Speed of sound (`m/s`, standard sea level `343.0`).
    pub speed_of_sound_mps: f32,
    /// World gravity acceleration (`m/s^2`, standard `[0, -9.81, 0]`).
    pub gravity: Vec3,
    /// Ambient wind velocity (`m/s`).
    pub wind_velocity: Vec3,
}

impl Default for FlightEnvironment {
    fn default() -> Self {
        Self {
            air_density: 1.225,
            speed_of_sound_mps: 343.0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind_velocity: Vec3::ZERO,
        }
    }
}

/// Telemetry emitted each simulation step by [`AerialFlightController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FlightTelemetry {
    pub mode: FlightMode,
    /// Airspeed relative to wind (`m/s`).
    pub airspeed_mps: f32,
    /// Mach number (`airspeed / speed_of_sound`).
    pub mach_number: f32,
    /// Angle of attack in degrees.
    pub aoa_deg: f32,
    /// Current lift coefficient `C_L`.
    pub lift_coeff: f32,
    /// Current drag coefficient `C_D` (including induced + wave drag).
    pub drag_coeff: f32,
    /// Whether the wing exceeded `stall_angle_deg` during `FixedWing` flight.
    pub is_stalled: bool,
    /// True on the exact tick the flyer crosses `Mach >= 1.0` upward (one-shot edge event).
    pub sonic_boom_triggered: bool,
    /// Current bank/roll angle in degrees (`+` right wing down).
    pub bank_angle_deg: f32,
    /// Remaining afterburner / sonic boost energy (`0.0..=100.0`).
    pub boost_energy: f32,
}

/// Data-driven `FeelSpec` tuning parameters for [`AerialFlightController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FlightFeelSpec {
    /// Aircraft or superhero mass (`kg`).
    pub mass_kg: f32,
    /// Base engine/propulsion thrust (`N`).
    pub max_thrust_n: f32,
    /// Afterburner thrust multiplier (`>= 1.0`).
    pub afterburner_multiplier: f32,
    /// Reference wing surface area for `FixedWing` lift/drag (`m^2`).
    pub wing_area_m2: f32,
    /// Zero-AoA camber lift coefficient `C_L0`.
    pub cl_0: f32,
    /// Lift curve slope `dC_L / d(alpha)` per radian.
    pub cl_alpha: f32,
    /// Critical Angle of Attack where wing stall begins (`deg`).
    pub stall_angle_deg: f32,
    /// Parasitic zero-lift drag coefficient `C_D0`.
    pub cd_0: f32,
    /// Induced drag factor `K` (`C_D_induced = K * C_L^2`).
    pub induced_drag_k: f32,
    /// Peak transonic wave-drag coefficient around Mach `1.0`.
    pub wave_drag_coeff: f32,
    /// Sideslip weathercock restoring force coefficient.
    pub sideslip_stability: f32,
    /// Coordinated turn yaw coupling gain (`0.0..=2.0`, `1.0` = balanced turn).
    pub coordinated_turn_gain: f32,
    /// Pitch angular rate (`deg/s`).
    pub pitch_rate_deg_s: f32,
    /// Roll angular rate (`deg/s`).
    pub roll_rate_deg_s: f32,
    /// Direct rudder yaw angular rate (`deg/s`).
    pub yaw_rate_deg_s: f32,
    /// Cruise speed cap in `HeroicHover` without afterburner (`m/s`).
    pub hover_cruise_speed_mps: f32,
    /// Top supersonic speed cap with afterburner engaged (`m/s`).
    pub supersonic_max_speed_mps: f32,
    /// Hover linear damping (`1/s`) used in `HeroicHover` mode.
    pub hover_damping: f32,
    /// Optional airspeed threshold above which `HeroicHover` auto-transitions to `FixedWing`.
    pub auto_transition_speed_mps: Option<f32>,
    /// Boost energy drain rate per second while afterburner is active.
    pub boost_drain_per_s: f32,
    /// Boost energy recovery rate per second when afterburner is inactive.
    pub boost_regen_per_s: f32,
}

impl Default for FlightFeelSpec {
    fn default() -> Self {
        Self::heroic_superhero()
    }
}

impl FlightFeelSpec {
    /// Superhero VTOL hover-to-supersonic preset (`Heroic Flight`).
    #[must_use]
    pub fn heroic_superhero() -> Self {
        Self {
            mass_kg: 120.0,
            max_thrust_n: 18_000.0,
            afterburner_multiplier: 3.4,
            wing_area_m2: 2.2,
            cl_0: 0.15,
            cl_alpha: 4.6,
            stall_angle_deg: 20.0,
            cd_0: 0.024,
            induced_drag_k: 0.045,
            wave_drag_coeff: 0.06,
            sideslip_stability: 1.6,
            coordinated_turn_gain: 1.0,
            pitch_rate_deg_s: 110.0,
            roll_rate_deg_s: 180.0,
            yaw_rate_deg_s: 95.0,
            hover_cruise_speed_mps: 65.0,
            supersonic_max_speed_mps: 430.0,
            hover_damping: 3.2,
            auto_transition_speed_mps: None,
            boost_drain_per_s: 12.0,
            boost_regen_per_s: 18.0,
        }
    }

    /// Fixed-wing supersonic jet preset (`ModernRPG` airplane).
    #[must_use]
    pub fn modern_rpg_jet() -> Self {
        Self {
            mass_kg: 9_500.0,
            max_thrust_n: 82_000.0,
            afterburner_multiplier: 1.75,
            wing_area_m2: 28.0,
            cl_0: 0.18,
            cl_alpha: 5.2,
            stall_angle_deg: 16.0,
            cd_0: 0.022,
            induced_drag_k: 0.042,
            wave_drag_coeff: 0.085,
            sideslip_stability: 2.2,
            coordinated_turn_gain: 1.05,
            pitch_rate_deg_s: 70.0,
            roll_rate_deg_s: 145.0,
            yaw_rate_deg_s: 45.0,
            hover_cruise_speed_mps: 80.0,
            supersonic_max_speed_mps: 520.0,
            hover_damping: 1.8,
            auto_transition_speed_mps: None,
            boost_drain_per_s: 10.0,
            boost_regen_per_s: 14.0,
        }
    }

    /// Evaluate the AoA lift/drag/stall polar and transonic wave drag at `(aoa_rad, mach)`.
    #[must_use]
    pub fn evaluate_aero_polar(&self, aoa_rad: f32, mach: f32) -> (f32, f32, bool) {
        let stall_rad = self.stall_angle_deg.to_radians().max(0.08);
        let abs_aoa = aoa_rad.abs();
        let sign = if aoa_rad >= 0.0 { 1.0 } else { -1.0 };

        let (cl, mut cd, is_stalled) = if abs_aoa <= stall_rad {
            let cl_val = self.cl_0 + self.cl_alpha * aoa_rad;
            let cd_val = self.cd_0 + self.induced_drag_k * cl_val * cl_val;
            (cl_val, cd_val, false)
        } else {
            // Smooth post-stall separation: lift collapses from peak C_L toward flat-plate curve.
            let peak_cl = self.cl_0 + self.cl_alpha * (sign * stall_rad);
            let excess = ((abs_aoa - stall_rad) / 0.35).clamp(0.0, 1.0);
            let flat_plate_cl = 0.70 * (2.0 * aoa_rad).sin();
            let cl_val = peak_cl * (1.0 - excess) + flat_plate_cl * excess;
            let stall_drag = 1.45 * aoa_rad.sin().powi(2);
            let cd_val = self.cd_0 + self.induced_drag_k * peak_cl * peak_cl + stall_drag;
            (cl_val, cd_val, true)
        };

        // Transonic Prandtl-Glauert / wave-drag rise near Mach 1.0.
        if mach > 0.78 {
            let transonic_bump = (-((mach - 1.04) / 0.16).powi(2)).exp();
            let supersonic_tail = if mach > 1.12 { 0.35 } else { 0.0 };
            cd += self.wave_drag_coeff * (transonic_bump + supersonic_tail);
        }

        (cl, cd, is_stalled)
    }

    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s for live editor & agent tuning.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "flight.max_thrust_n".into(),
                intent: "Base propulsion thrust force".into(),
                unit: "N".into(),
                min: 500.0,
                max: 250_000.0,
                default_value: f64::from(self.max_thrust_n),
            },
            FeelSpecKnob {
                key: "flight.afterburner_multiplier".into(),
                intent: "Thrust multiplier during afterburner / sonic-boom boost".into(),
                unit: "ratio".into(),
                min: 1.0,
                max: 6.0,
                default_value: f64::from(self.afterburner_multiplier),
            },
            FeelSpecKnob {
                key: "flight.wing_area_m2".into(),
                intent: "Reference aerodynamic wing area".into(),
                unit: "m^2".into(),
                min: 0.5,
                max: 120.0,
                default_value: f64::from(self.wing_area_m2),
            },
            FeelSpecKnob {
                key: "flight.stall_angle_deg".into(),
                intent: "Critical angle of attack where aerodynamic wing stall begins".into(),
                unit: "deg".into(),
                min: 8.0,
                max: 35.0,
                default_value: f64::from(self.stall_angle_deg),
            },
            FeelSpecKnob {
                key: "flight.cl_alpha".into(),
                intent: "Lift curve slope per radian of angle of attack".into(),
                unit: "1/rad".into(),
                min: 1.0,
                max: 8.0,
                default_value: f64::from(self.cl_alpha),
            },
            FeelSpecKnob {
                key: "flight.cd_0".into(),
                intent: "Zero-lift parasitic aerodynamic drag coefficient".into(),
                unit: "ratio".into(),
                min: 0.005,
                max: 0.2,
                default_value: f64::from(self.cd_0),
            },
            FeelSpecKnob {
                key: "flight.coordinated_turn_gain".into(),
                intent: "Coordinated bank-to-yaw coupling gain during fixed-wing turns".into(),
                unit: "ratio".into(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.coordinated_turn_gain),
            },
            FeelSpecKnob {
                key: "flight.hover_cruise_speed_mps".into(),
                intent: "Cruise speed cap in HeroicHover mode without afterburner".into(),
                unit: "m/s".into(),
                min: 10.0,
                max: 300.0,
                default_value: f64::from(self.hover_cruise_speed_mps),
            },
            FeelSpecKnob {
                key: "flight.supersonic_max_speed_mps".into(),
                intent: "Top supersonic flight speed cap with afterburner".into(),
                unit: "m/s".into(),
                min: 150.0,
                max: 900.0,
                default_value: f64::from(self.supersonic_max_speed_mps),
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
            "flight.max_thrust_n" => self.max_thrust_n = v.clamp(500.0, 250_000.0),
            "flight.afterburner_multiplier" => self.afterburner_multiplier = v.clamp(1.0, 6.0),
            "flight.wing_area_m2" => self.wing_area_m2 = v.clamp(0.5, 120.0),
            "flight.stall_angle_deg" => self.stall_angle_deg = v.clamp(8.0, 35.0),
            "flight.cl_alpha" => self.cl_alpha = v.clamp(1.0, 8.0),
            "flight.cd_0" => self.cd_0 = v.clamp(0.005, 0.2),
            "flight.coordinated_turn_gain" => self.coordinated_turn_gain = v.clamp(0.0, 2.0),
            "flight.hover_cruise_speed_mps" => self.hover_cruise_speed_mps = v.clamp(10.0, 300.0),
            "flight.supersonic_max_speed_mps" => {
                self.supersonic_max_speed_mps = v.clamp(150.0, 900.0);
            }
            _ => return false,
        }
        true
    }
}

/// Dual-mode Heroic Hover-to-Supersonic & Fixed-Wing Aerodynamics flight controller.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct AerialFlightController {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub mode: FlightMode,
    pub boost_energy: f32,
    pub feel: FlightFeelSpec,
    supersonic_latched: bool,
}

impl AerialFlightController {
    /// Construct a new flight controller facing `-Z`.
    #[must_use]
    pub fn new(position: Vec3, mode: FlightMode, feel: FlightFeelSpec) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            mode,
            boost_energy: 100.0,
            feel,
            supersonic_latched: false,
        }
    }

    /// Switch flight mode explicitly while seamlessly preserving velocity and attitude.
    pub fn set_mode(&mut self, mode: FlightMode) {
        self.mode = mode;
    }

    /// Advance flight physics and aerodynamics forward by `dt_seconds`.
    pub fn step(
        &mut self,
        dt_seconds: f32,
        input: &FlightInput,
        env: &FlightEnvironment,
    ) -> FlightTelemetry {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return self.sample_telemetry(env, false);
        }

        // Update boost energy & afterburner activation.
        let afterburner_active = input.afterburner && self.boost_energy > 0.5;
        if afterburner_active {
            self.boost_energy =
                (self.boost_energy - self.feel.boost_drain_per_s * dt_seconds).max(0.0);
        } else {
            self.boost_energy =
                (self.boost_energy + self.feel.boost_regen_per_s * dt_seconds).min(100.0);
        }
        let thrust_mul = if afterburner_active {
            self.feel.afterburner_multiplier
        } else {
            1.0
        };

        // Optional airspeed-based auto-transition from HeroicHover to FixedWing.
        if self.mode == FlightMode::HeroicHover
            && let Some(threshold) = self.feel.auto_transition_speed_mps
            && self.linear_velocity.length() >= threshold
        {
            self.mode = FlightMode::FixedWing;
        }

        // Apply pilot rotational inputs in body-local coordinates:
        // +pitch => nose up (+X), +roll => bank right (-Z), +yaw => turn right (-Y).
        let d_pitch =
            input.pitch.clamp(-1.0, 1.0) * self.feel.pitch_rate_deg_s.to_radians() * dt_seconds;
        let d_roll =
            input.roll.clamp(-1.0, 1.0) * self.feel.roll_rate_deg_s.to_radians() * dt_seconds;
        let d_yaw = input.yaw.clamp(-1.0, 1.0) * self.feel.yaw_rate_deg_s.to_radians() * dt_seconds;
        let local_delta = Quat::from_axis_angle(Vec3::Y, -d_yaw)
            * Quat::from_axis_angle(Vec3::X, d_pitch)
            * Quat::from_axis_angle(Vec3::NEG_Z, d_roll);
        self.rotation = (self.rotation * local_delta).normalize();

        let body_forward = self.rotation * Vec3::NEG_Z;
        let body_right = self.rotation * Vec3::X;
        let body_up = self.rotation * Vec3::Y;

        let v_air = self.linear_velocity - env.wind_velocity;
        let airspeed = v_air.length();
        let mach = airspeed / env.speed_of_sound_mps.max(50.0);

        let v_fwd = v_air.dot(body_forward);
        let v_right = v_air.dot(body_right);
        let v_up = v_air.dot(body_up);

        let aoa_rad = if airspeed > 0.5 {
            (-v_up).atan2(v_fwd.abs().max(0.1))
        } else {
            0.0
        };
        let beta_rad = if airspeed > 0.5 {
            v_right.atan2(v_fwd.abs().max(0.1))
        } else {
            0.0
        };
        let (cl, cd, is_stalled) = self.feel.evaluate_aero_polar(aoa_rad, mach);

        let bank_rad = (-body_right.y).atan2(body_up.y.max(0.05));

        match self.mode {
            FlightMode::HeroicHover => {
                // Omnidirectional VTOL/superhero thrust with altitude-hold hover stabilization.
                let mut cmd_vec = body_forward * input.throttle.clamp(-1.0, 1.0)
                    + body_right * input.strafe.clamp(-1.0, 1.0)
                    + Vec3::Y * input.vertical_thrust.clamp(-1.0, 1.0);
                if cmd_vec.length_squared() > 1.0 {
                    cmd_vec = cmd_vec.normalize();
                }

                let thrust_force = cmd_vec * (self.feel.max_thrust_n * thrust_mul);
                // Active anti-gravity hover lift counteracts gravity smoothly when hovering.
                let hover_anti_gravity = -env.gravity * self.feel.mass_kg;
                // Wave drag at transonic speeds while still permitting supersonic dash with afterburner.
                let q = 0.5 * env.air_density * airspeed * airspeed;
                let drag_force = if airspeed > 0.5 {
                    -(v_air / airspeed) * (q * self.feel.wing_area_m2 * cd * 0.35)
                } else {
                    Vec3::ZERO
                };

                let accel =
                    (thrust_force + hover_anti_gravity + drag_force) / self.feel.mass_kg.max(1.0);
                self.linear_velocity += accel * dt_seconds;

                // Damping keeps hover crisp when sticks are neutral.
                if cmd_vec.length_squared() < 0.02 {
                    let damp = (1.0 - self.feel.hover_damping * dt_seconds).clamp(0.0, 1.0);
                    self.linear_velocity *= damp;
                }

                let max_spd = if afterburner_active {
                    self.feel.supersonic_max_speed_mps
                } else {
                    self.feel.hover_cruise_speed_mps
                };
                if self.linear_velocity.length() > max_spd {
                    self.linear_velocity = self.linear_velocity.normalize() * max_spd;
                }

                // Coordinated turn yaw when banked during high-speed superhero flight.
                if airspeed > 12.0 && bank_rad.abs() > 0.03 {
                    let coord_yaw = (env.gravity.length() * bank_rad.sin()
                        / (airspeed * bank_rad.cos().abs().max(0.25)))
                        * self.feel.coordinated_turn_gain;
                    self.rotation = (Quat::from_axis_angle(Vec3::Y, -coord_yaw * dt_seconds)
                        * self.rotation)
                        .normalize();
                }
            }
            FlightMode::FixedWing => {
                // Coordinated bank-turn yaw rate around world Y.
                if airspeed > 8.0 && bank_rad.abs() > 0.02 {
                    let coord_yaw = (env.gravity.length() * bank_rad.sin()
                        / (airspeed.max(15.0) * bank_rad.cos().abs().max(0.25)))
                        * self.feel.coordinated_turn_gain;
                    self.rotation = (Quat::from_axis_angle(Vec3::Y, -coord_yaw * dt_seconds)
                        * self.rotation)
                        .normalize();
                }

                // Stall pitch-down aerodynamic restoring tendency.
                if is_stalled {
                    let nose_drop = 0.45 * dt_seconds;
                    self.rotation =
                        (self.rotation * Quat::from_axis_angle(Vec3::X, -nose_drop)).normalize();
                }

                let body_forward = self.rotation * Vec3::NEG_Z;
                let body_right = self.rotation * Vec3::X;
                let body_up = self.rotation * Vec3::Y;

                let thrust = body_forward
                    * (input.throttle.clamp(0.0, 1.0) * self.feel.max_thrust_n * thrust_mul);
                let q = 0.5 * env.air_density * airspeed * airspeed;

                let (lift, drag, side_force) = if airspeed > 0.5 {
                    let air_dir = v_air / airspeed;
                    let lift_dir = (body_up - air_dir * body_up.dot(air_dir)).normalize_or_zero();
                    let lift_vec = lift_dir * (q * self.feel.wing_area_m2 * cl);
                    let drag_vec = -air_dir * (q * self.feel.wing_area_m2 * cd);
                    let side_vec = -body_right
                        * (q * self.feel.wing_area_m2 * self.feel.sideslip_stability * beta_rad);
                    (lift_vec, drag_vec, side_vec)
                } else {
                    (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
                };

                let weight = env.gravity * self.feel.mass_kg;
                let net_force = thrust + lift + drag + side_force + weight;
                self.linear_velocity += (net_force / self.feel.mass_kg.max(1.0)) * dt_seconds;

                if self.linear_velocity.length() > self.feel.supersonic_max_speed_mps {
                    self.linear_velocity =
                        self.linear_velocity.normalize() * self.feel.supersonic_max_speed_mps;
                }
            }
        }

        self.position += self.linear_velocity * dt_seconds;

        // Edge-triggered sonic boom detection with Mach hysteresis (enter >= 1.0, reset < 0.92).
        let post_mach =
            (self.linear_velocity - env.wind_velocity).length() / env.speed_of_sound_mps.max(50.0);
        let mut sonic_boom = false;
        if post_mach >= 1.0 && !self.supersonic_latched {
            self.supersonic_latched = true;
            sonic_boom = true;
        } else if post_mach < 0.92 {
            self.supersonic_latched = false;
        }

        let _ = (is_stalled, cl, cd);
        self.sample_telemetry(env, sonic_boom)
    }

    #[must_use]
    fn sample_telemetry(
        &self,
        env: &FlightEnvironment,
        sonic_boom_triggered: bool,
    ) -> FlightTelemetry {
        let body_forward = self.rotation * Vec3::NEG_Z;
        let body_right = self.rotation * Vec3::X;
        let body_up = self.rotation * Vec3::Y;

        let v_air = self.linear_velocity - env.wind_velocity;
        let airspeed = v_air.length();
        let mach = airspeed / env.speed_of_sound_mps.max(50.0);
        let v_fwd = v_air.dot(body_forward);
        let v_up = v_air.dot(body_up);

        let aoa_rad = if airspeed > 0.5 {
            (-v_up).atan2(v_fwd.abs().max(0.1))
        } else {
            0.0
        };
        let (cl, cd, is_stalled) = self.feel.evaluate_aero_polar(aoa_rad, mach);
        let bank_rad = (-body_right.y).atan2(body_up.y.max(0.05));

        FlightTelemetry {
            mode: self.mode,
            airspeed_mps: airspeed,
            mach_number: mach,
            aoa_deg: aoa_rad.to_degrees(),
            lift_coeff: cl,
            drag_coeff: cd,
            is_stalled: self.mode == FlightMode::FixedWing && is_stalled,
            sonic_boom_triggered,
            bank_angle_deg: bank_rad.to_degrees(),
            boost_energy: self.boost_energy,
        }
    }
}

// ============================================================================
// 2. TrackedTankDynamics (ModernRPG Tank Physics)
// ============================================================================

/// Per-frame driver + gunner inputs for [`TrackedTankDynamics`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TankInput {
    /// Forward/reverse throttle (`-1.0..=1.0`, ignored when `direct_tracks` is `Some`).
    pub throttle: f32,
    /// Steering input (`-1.0..=1.0`, `+1.0` turn right, `-1.0` turn left).
    pub steer: f32,
    /// Optional direct dual-lever track drive (`[left_track, right_track]` in `-1.0..=1.0`).
    pub direct_tracks: Option<[f32; 2]>,
    /// World-space target aim vector for the gyro-stabilized turret & barrel elevation solver.
    pub desired_world_aim_dir: Vec3,
    /// Fire main cannon (applies hull recoil impulse and resets reload cooldown).
    pub fire_cannon: bool,
}

impl Default for TankInput {
    fn default() -> Self {
        Self {
            throttle: 0.0,
            steer: 0.0,
            direct_tracks: None,
            desired_world_aim_dir: Vec3::NEG_Z,
            fire_cannon: false,
        }
    }
}

/// Data-driven `FeelSpec` tuning parameters for [`TrackedTankDynamics`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TankFeelSpec {
    /// Combat hull mass (`kg`).
    pub hull_mass_kg: f32,
    /// Hull vertical moment of inertia (`kg*m^2`).
    pub yaw_inertia_kg_m2: f32,
    /// Peak longitudinal force per track (`N`).
    pub track_max_force_n: f32,
    /// Half-width spacing between left and right track centerlines (`m`).
    pub track_half_width_m: f32,
    /// Neutral pivot spin multiplier when turning in place (`>= 0.5`).
    pub pivot_spin_multiplier: f32,
    /// Lateral track cleat friction resisting sideways drift (`1/s`).
    pub lateral_track_grip: f32,
    /// Longitudinal rolling drag (`1/s`).
    pub longitudinal_drag: f32,
    /// Rotational track scrub damping (`1/s`).
    pub yaw_scrub_damping: f32,
    /// Maximum tank speed (`m/s`).
    pub max_speed_mps: f32,
    /// Turret azimuth slew speed (`deg/s`).
    pub turret_slew_rate_deg_s: f32,
    /// Gun barrel elevation rate (`deg/s`).
    pub barrel_elevation_rate_deg_s: f32,
    /// Minimum gun depression angle (`deg`, typically negative e.g. `-10.0`).
    pub barrel_min_pitch_deg: f32,
    /// Maximum gun elevation angle (`deg`, e.g. `+25.0`).
    pub barrel_max_pitch_deg: f32,
    /// Main cannon linear recoil impulse (`N*s`).
    pub cannon_recoil_impulse: f32,
    /// Reload cooldown between main cannon shots (`s`).
    pub cannon_cooldown_s: f32,
    /// Chassis height from ground to center of mass (`m`).
    pub hull_ride_height_m: f32,
    /// Suspension pitch/roll angular spring stiffness (`1/s^2`).
    pub suspension_stiffness: f32,
    /// Suspension pitch/roll angular damping (`1/s`).
    pub suspension_damping: f32,
}

impl Default for TankFeelSpec {
    fn default() -> Self {
        Self {
            hull_mass_kg: 48_000.0,
            yaw_inertia_kg_m2: 145_000.0,
            track_max_force_n: 195_000.0,
            track_half_width_m: 1.65,
            pivot_spin_multiplier: 1.0,
            lateral_track_grip: 14.0,
            longitudinal_drag: 0.95,
            yaw_scrub_damping: 3.4,
            max_speed_mps: 20.0,
            turret_slew_rate_deg_s: 42.0,
            barrel_elevation_rate_deg_s: 28.0,
            barrel_min_pitch_deg: -10.0,
            barrel_max_pitch_deg: 25.0,
            cannon_recoil_impulse: 95_000.0,
            cannon_cooldown_s: 3.5,
            hull_ride_height_m: 1.15,
            suspension_stiffness: 42.0,
            suspension_damping: 8.5,
        }
    }
}

impl TankFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "tank.hull_mass_kg".into(),
                intent: "Combat tank hull mass affecting acceleration and recoil".into(),
                unit: "kg".into(),
                min: 10_000.0,
                max: 120_000.0,
                default_value: f64::from(self.hull_mass_kg),
            },
            FeelSpecKnob {
                key: "tank.track_max_force_n".into(),
                intent: "Maximum drive force generated by each individual track".into(),
                unit: "N".into(),
                min: 30_000.0,
                max: 600_000.0,
                default_value: f64::from(self.track_max_force_n),
            },
            FeelSpecKnob {
                key: "tank.track_half_width_m".into(),
                intent: "Half-width moment arm between left and right tracks".into(),
                unit: "m".into(),
                min: 0.8,
                max: 3.5,
                default_value: f64::from(self.track_half_width_m),
            },
            FeelSpecKnob {
                key: "tank.pivot_spin_multiplier".into(),
                intent: "Differential torque multiplier for neutral pivot spins".into(),
                unit: "ratio".into(),
                min: 0.4,
                max: 2.5,
                default_value: f64::from(self.pivot_spin_multiplier),
            },
            FeelSpecKnob {
                key: "tank.turret_slew_rate_deg_s".into(),
                intent: "Gyro-stabilized turret azimuth rotation speed".into(),
                unit: "deg/s".into(),
                min: 10.0,
                max: 180.0,
                default_value: f64::from(self.turret_slew_rate_deg_s),
            },
            FeelSpecKnob {
                key: "tank.barrel_elevation_rate_deg_s".into(),
                intent: "Gyro-stabilized main gun barrel elevation slew speed".into(),
                unit: "deg/s".into(),
                min: 5.0,
                max: 120.0,
                default_value: f64::from(self.barrel_elevation_rate_deg_s),
            },
            FeelSpecKnob {
                key: "tank.cannon_recoil_impulse".into(),
                intent: "Hull recoil impulse generated on main cannon fire".into(),
                unit: "N*s".into(),
                min: 10_000.0,
                max: 350_000.0,
                default_value: f64::from(self.cannon_recoil_impulse),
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
            "tank.hull_mass_kg" => self.hull_mass_kg = v.clamp(10_000.0, 120_000.0),
            "tank.track_max_force_n" => self.track_max_force_n = v.clamp(30_000.0, 600_000.0),
            "tank.track_half_width_m" => self.track_half_width_m = v.clamp(0.8, 3.5),
            "tank.pivot_spin_multiplier" => self.pivot_spin_multiplier = v.clamp(0.4, 2.5),
            "tank.turret_slew_rate_deg_s" => self.turret_slew_rate_deg_s = v.clamp(10.0, 180.0),
            "tank.barrel_elevation_rate_deg_s" => {
                self.barrel_elevation_rate_deg_s = v.clamp(5.0, 120.0);
            }
            "tank.cannon_recoil_impulse" => {
                self.cannon_recoil_impulse = v.clamp(10_000.0, 350_000.0);
            }
            _ => return false,
        }
        true
    }
}

/// Output telemetry emitted by [`TrackedTankDynamics::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TankStepOutput {
    /// Normalized left track drive command (`-1.0..=1.0`).
    pub left_track_drive: f32,
    /// Normalized right track drive command (`-1.0..=1.0`).
    pub right_track_drive: f32,
    /// World-space forward unit vector of the main cannon barrel.
    pub barrel_world_dir: Vec3,
    /// True if the main cannon fired on this step.
    pub cannon_fired: bool,
    /// True when tracks are counter-rotating for a neutral pivot spin.
    pub is_neutral_pivot_spin: bool,
}

/// Tracked armored vehicle dynamics with differential steering, recoil, and gyro-stabilized turret.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrackedTankDynamics {
    pub position: Vec3,
    /// Hull yaw heading in radians (`0.0` = `-Z` forward, negative = right turn).
    pub hull_yaw_rad: f32,
    pub linear_velocity: Vec3,
    /// Hull yaw angular velocity (`rad/s`, negative = right turn).
    pub hull_yaw_rate: f32,
    /// Turret azimuth relative to hull forward (`rad`).
    pub turret_yaw_rad: f32,
    /// Main gun barrel elevation relative to turret horizontal (`rad`, positive = elevated up).
    pub barrel_pitch_rad: f32,
    /// Dynamic suspension pitch rock angle (`rad`, positive = nose up).
    pub suspension_pitch_rad: f32,
    /// Dynamic suspension roll rock angle (`rad`, positive = right side down).
    pub suspension_roll_rad: f32,
    pub cannon_cooldown_remaining: f32,
    pub feel: TankFeelSpec,
    suspension_pitch_vel: f32,
    suspension_roll_vel: f32,
}

impl TrackedTankDynamics {
    /// Construct a new tracked tank facing `-Z`.
    #[must_use]
    pub fn new(position: Vec3, feel: TankFeelSpec) -> Self {
        Self {
            position,
            hull_yaw_rad: 0.0,
            linear_velocity: Vec3::ZERO,
            hull_yaw_rate: 0.0,
            turret_yaw_rad: 0.0,
            barrel_pitch_rad: 0.0,
            suspension_pitch_rad: 0.0,
            suspension_roll_rad: 0.0,
            cannon_cooldown_remaining: 0.0,
            feel,
            suspension_pitch_vel: 0.0,
            suspension_roll_vel: 0.0,
        }
    }

    /// Current hull world orientation combining yaw heading and suspension pitch/roll.
    #[must_use]
    pub fn hull_rotation(&self) -> Quat {
        (Quat::from_rotation_y(self.hull_yaw_rad)
            * Quat::from_rotation_x(self.suspension_pitch_rad)
            * Quat::from_rotation_z(-self.suspension_roll_rad))
        .normalize()
    }

    /// World-space unit direction along the main gun barrel bore.
    #[must_use]
    pub fn barrel_world_dir(&self) -> Vec3 {
        let turret_local = Quat::from_rotation_y(self.turret_yaw_rad)
            * Quat::from_rotation_x(self.barrel_pitch_rad);
        (self.hull_rotation() * turret_local * Vec3::NEG_Z).normalize_or_zero()
    }

    /// Fire the main cannon directly if reload cooldown has elapsed, applying hull recoil impulse.
    pub fn fire_cannon(&mut self) -> bool {
        if self.cannon_cooldown_remaining > 0.0 {
            return false;
        }
        self.cannon_cooldown_remaining = self.feel.cannon_cooldown_s.max(0.0);

        let barrel_world = self.barrel_world_dir();
        let recoil_world = -barrel_world * self.feel.cannon_recoil_impulse;
        self.linear_velocity += recoil_world / self.feel.hull_mass_kg.max(1.0);

        // Compute hull-local recoil reaction on suspension pitch/roll springs.
        let recoil_local = self.hull_rotation().inverse() * recoil_world;
        let torque_scale = 0.000_045;
        // Firing forward (-Z) yields +Z recoil, pitching nose UP (+suspension_pitch_vel).
        self.suspension_pitch_vel += recoil_local.z * torque_scale;
        // Firing right (+X) yields -X recoil, rolling left side down (-suspension_roll_vel).
        self.suspension_roll_vel += recoil_local.x * torque_scale;
        true
    }

    /// Advance tracked steering, terrain height contact, recoil, and gyro-stabilized turret.
    pub fn step(
        &mut self,
        dt_seconds: f32,
        input: &TankInput,
        world: Option<&PhysicsWorldState>,
    ) -> TankStepOutput {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return TankStepOutput {
                left_track_drive: 0.0,
                right_track_drive: 0.0,
                barrel_world_dir: self.barrel_world_dir(),
                cannon_fired: false,
                is_neutral_pivot_spin: false,
            };
        }

        if self.cannon_cooldown_remaining > 0.0 {
            self.cannon_cooldown_remaining = (self.cannon_cooldown_remaining - dt_seconds).max(0.0);
        }

        // 1. Differential Track Mixer
        let (left_drive, right_drive) = if let Some([l, r]) = input.direct_tracks {
            (l.clamp(-1.0, 1.0), r.clamp(-1.0, 1.0))
        } else {
            let t = input.throttle.clamp(-1.0, 1.0);
            let s = input.steer.clamp(-1.0, 1.0);
            if t.abs() < 0.08 && s.abs() > 0.05 {
                // Neutral pivot spin: equal and opposite track drive.
                (s, -s)
            } else {
                let l = (t + s * 0.65).clamp(-1.0, 1.0);
                let r = (t - s * 0.65).clamp(-1.0, 1.0);
                (l, r)
            }
        };

        let is_pivot = left_drive * right_drive < -0.05;
        let pivot_mul = if is_pivot {
            self.feel.pivot_spin_multiplier
        } else {
            1.0
        };

        let hull_rot = self.hull_rotation();
        let hull_forward = hull_rot * Vec3::NEG_Z;
        let hull_right = hull_rot * Vec3::X;
        let flat_forward = Vec3::new(hull_forward.x, 0.0, hull_forward.z).normalize_or_zero();
        let flat_right = Vec3::new(hull_right.x, 0.0, hull_right.z).normalize_or_zero();

        // Track longitudinal thrust forces.
        let force_left = left_drive * self.feel.track_max_force_n;
        let force_right = right_drive * self.feel.track_max_force_n;
        let net_forward_force = force_left + force_right;

        // Differential yaw torque around world +Y:
        // Left track (-X arm, -Z force) => -W * F_L; Right track (+X arm, -Z force) => +W * F_R.
        // Turning right requires F_L > F_R => negative yaw torque around +Y.
        let yaw_torque = (force_right - force_left) * self.feel.track_half_width_m * pivot_mul;

        let forward_accel = net_forward_force / self.feel.hull_mass_kg.max(1.0);
        self.linear_velocity += flat_forward * (forward_accel * dt_seconds);

        // Lateral track cleat grip strongly damps sideways skid velocity.
        let v_fwd = self.linear_velocity.dot(flat_forward);
        let v_lat = self.linear_velocity.dot(flat_right);
        let lat_damp = (1.0 - self.feel.lateral_track_grip * dt_seconds).clamp(0.0, 1.0);
        let fwd_damp = (1.0 - self.feel.longitudinal_drag * dt_seconds).clamp(0.0, 1.0);
        let new_v_fwd = (v_fwd * fwd_damp).clamp(-self.feel.max_speed_mps, self.feel.max_speed_mps);
        let new_v_lat = v_lat * lat_damp;
        self.linear_velocity =
            flat_forward * new_v_fwd + flat_right * new_v_lat + Vec3::Y * self.linear_velocity.y;

        // Integrate hull yaw rate with track scrub damping.
        self.hull_yaw_rate += (yaw_torque / self.feel.yaw_inertia_kg_m2.max(1.0)) * dt_seconds;
        let yaw_damp = (1.0 - self.feel.yaw_scrub_damping * dt_seconds).clamp(0.0, 1.0);
        self.hull_yaw_rate *= yaw_damp;
        self.hull_yaw_rad = wrap_angle_pi(self.hull_yaw_rad + self.hull_yaw_rate * dt_seconds);

        // Integrate position & ground plane / PhysicsWorldState floor height.
        self.position += self.linear_velocity * dt_seconds;
        let ground_y = world
            .and_then(|w| {
                w.ray_cast_3d(
                    self.position + Vec3::Y * 3.0,
                    self.position - Vec3::Y * 4.0,
                    1,
                )
                .map(|hit| hit.point.y)
            })
            .unwrap_or(0.0);
        let target_y = ground_y + self.feel.hull_ride_height_m;
        if self.position.y <= target_y {
            self.position.y = target_y;
            if self.linear_velocity.y < 0.0 {
                self.linear_velocity.y = 0.0;
            }
        } else if let Some(w) = world {
            self.linear_velocity.y += w.gravity.y * dt_seconds;
        } else {
            self.linear_velocity.y -= 9.81 * dt_seconds;
        }

        // 2. Cannon Recoil Impulse (before gyro update or on fire)
        let cannon_fired = if input.fire_cannon {
            self.fire_cannon()
        } else {
            false
        };

        // Update suspension pitch/roll spring-damper angles.
        let k = self.feel.suspension_stiffness;
        let c = self.feel.suspension_damping;
        let pitch_acc = -k * self.suspension_pitch_rad - c * self.suspension_pitch_vel;
        let roll_acc = -k * self.suspension_roll_rad - c * self.suspension_roll_vel;
        self.suspension_pitch_vel += pitch_acc * dt_seconds;
        self.suspension_roll_vel += roll_acc * dt_seconds;
        self.suspension_pitch_rad =
            (self.suspension_pitch_rad + self.suspension_pitch_vel * dt_seconds).clamp(-0.25, 0.25);
        self.suspension_roll_rad =
            (self.suspension_roll_rad + self.suspension_roll_vel * dt_seconds).clamp(-0.25, 0.25);

        // 3. Gyro-Stabilized Turret & Barrel Elevation Solver
        let world_aim = input.desired_world_aim_dir.normalize_or_zero();
        if world_aim.length_squared() > 1e-6 {
            let local_aim = (self.hull_rotation().inverse() * world_aim).normalize_or_zero();
            let target_turret_yaw = (-local_aim.x).atan2(-local_aim.z);
            let yaw_err = wrap_angle_pi(target_turret_yaw - self.turret_yaw_rad);
            let max_yaw_step = self.feel.turret_slew_rate_deg_s.to_radians() * dt_seconds;
            self.turret_yaw_rad =
                wrap_angle_pi(self.turret_yaw_rad + yaw_err.clamp(-max_yaw_step, max_yaw_step));

            let horiz = (local_aim.x * local_aim.x + local_aim.z * local_aim.z)
                .sqrt()
                .max(1e-5);
            let min_p = self.feel.barrel_min_pitch_deg.to_radians();
            let max_p = self.feel.barrel_max_pitch_deg.to_radians();
            let target_barrel_pitch = local_aim.y.atan2(horiz).clamp(min_p, max_p);
            let pitch_err = target_barrel_pitch - self.barrel_pitch_rad;
            let max_pitch_step = self.feel.barrel_elevation_rate_deg_s.to_radians() * dt_seconds;
            self.barrel_pitch_rad = (self.barrel_pitch_rad
                + pitch_err.clamp(-max_pitch_step, max_pitch_step))
            .clamp(min_p, max_p);
        }

        TankStepOutput {
            left_track_drive: left_drive,
            right_track_drive: right_drive,
            barrel_world_dir: self.barrel_world_dir(),
            cannon_fired,
            is_neutral_pivot_spin: is_pivot,
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heroic_hover_to_supersonic_sonic_boom_transition() {
        let env = FlightEnvironment::default();
        let mut flyer = AerialFlightController::new(
            Vec3::new(0.0, 200.0, 0.0),
            FlightMode::HeroicHover,
            FlightFeelSpec::heroic_superhero(),
        );

        let dt = 1.0 / 60.0;
        // Hover in place with zero input stays level without falling.
        let hover_tel = flyer.step(dt, &FlightInput::default(), &env);
        assert_eq!(hover_tel.mode, FlightMode::HeroicHover);
        assert!(flyer.position.y >= 199.9);
        assert!(!hover_tel.sonic_boom_triggered);

        // Engage full throttle + afterburner to accelerate past Mach 1.0 (343 m/s).
        let mut boom_count = 0_u32;
        let mut max_mach = 0.0_f32;
        for _ in 0..300 {
            let tel = flyer.step(
                dt,
                &FlightInput {
                    throttle: 1.0,
                    afterburner: true,
                    ..Default::default()
                },
                &env,
            );
            if tel.sonic_boom_triggered {
                boom_count += 1;
            }
            max_mach = max_mach.max(tel.mach_number);
        }

        assert!(
            max_mach >= 1.05,
            "expected supersonic Mach >= 1.05, got {max_mach}"
        );
        assert_eq!(
            boom_count, 1,
            "expected exactly 1 one-shot sonic boom event"
        );
    }

    #[test]
    fn fixed_wing_polar_stall_and_coordinated_bank_turn() {
        let feel = FlightFeelSpec::modern_rpg_jet();
        // Verify lift increases linearly below stall and drops post-stall while drag spikes.
        let (cl_pre, cd_pre, stalled_pre) = feel.evaluate_aero_polar(10.0_f32.to_radians(), 0.4);
        let (cl_post, cd_post, stalled_post) = feel.evaluate_aero_polar(32.0_f32.to_radians(), 0.4);
        assert!(!stalled_pre);
        assert!(stalled_post);
        assert!(cl_pre > 0.8);
        assert!(
            cl_post < cl_pre,
            "expected post-stall lift drop: {cl_post} < {cl_pre}"
        );
        assert!(
            cd_post > cd_pre * 2.0,
            "expected stall drag spike: {cd_post} vs {cd_pre}"
        );

        // Verify bank-turn coordinated roll/yaw turns smoothly rightward along +X when rolling right.
        let env = FlightEnvironment::default();
        let mut jet =
            AerialFlightController::new(Vec3::new(0.0, 500.0, 0.0), FlightMode::FixedWing, feel);
        jet.linear_velocity = Vec3::new(0.0, 0.0, -140.0);

        let dt = 1.0 / 60.0;
        // Bank right for 0.35s (~50 deg bank), then hold bank while pulling slight back-stick.
        for i in 0..160 {
            let roll_in = if i < 21 { 1.0 } else { 0.0 };
            jet.step(
                dt,
                &FlightInput {
                    throttle: 0.9,
                    roll: roll_in,
                    pitch: 0.16,
                    ..Default::default()
                },
                &env,
            );
        }

        let fwd = jet.rotation * Vec3::NEG_Z;
        assert!(
            fwd.x > 0.35,
            "expected coordinated right turn toward +X, got fwd={fwd:?}"
        );
        assert!(
            jet.position.x > 60.0,
            "expected rightward arc travel, got x={}",
            jet.position.x
        );
    }

    #[test]
    fn tracked_tank_neutral_pivot_moving_turn_recoil_and_gyro() {
        let feel = TankFeelSpec::default();
        let mut tank = TrackedTankDynamics::new(Vec3::new(0.0, 1.15, 0.0), feel);
        let dt = 1.0 / 60.0;

        // 1. Neutral pivot spin right (+steer, zero throttle) rotates hull without forward translation.
        for _ in 0..45 {
            let out = tank.step(
                dt,
                &TankInput {
                    throttle: 0.0,
                    steer: 1.0,
                    desired_world_aim_dir: Vec3::NEG_Z,
                    ..Default::default()
                },
                None,
            );
            assert!(out.is_neutral_pivot_spin);
            assert!(out.left_track_drive > 0.0 && out.right_track_drive < 0.0);
        }
        assert!(
            tank.hull_yaw_rad < -0.15,
            "expected right pivot spin (negative yaw), got {}",
            tank.hull_yaw_rad
        );
        assert!(
            tank.position.x.abs() < 0.05 && tank.position.z.abs() < 0.05,
            "expected zero-radius pivot spin, moved to {:?}",
            tank.position
        );

        // 2. Gyro-stabilized turret counter-slews to stay aimed at -Z while hull spun right!
        let mut aim_tel = TankStepOutput {
            left_track_drive: 0.0,
            right_track_drive: 0.0,
            barrel_world_dir: Vec3::NEG_Z,
            cannon_fired: false,
            is_neutral_pivot_spin: false,
        };
        for _ in 0..45 {
            aim_tel = tank.step(
                dt,
                &TankInput {
                    throttle: 0.0,
                    steer: 0.0,
                    desired_world_aim_dir: Vec3::NEG_Z,
                    ..Default::default()
                },
                None,
            );
        }
        assert!(
            aim_tel.barrel_world_dir.dot(Vec3::NEG_Z) > 0.99,
            "expected gyro-stabilized barrel locked onto -Z, got {:?}",
            aim_tel.barrel_world_dir
        );

        // 3. Moving turn drives tank forward and turns smoothly.
        let pos_before = tank.position;
        let yaw_before = tank.hull_yaw_rad;
        for _ in 0..60 {
            let out = tank.step(
                dt,
                &TankInput {
                    throttle: 1.0,
                    steer: 1.0,
                    desired_world_aim_dir: Vec3::new(0.0, 0.25, -1.0).normalize(),
                    ..Default::default()
                },
                None,
            );
            assert!(!out.is_neutral_pivot_spin);
        }
        assert!((tank.position - pos_before).length() > 1.0);
        assert!(tank.hull_yaw_rad < yaw_before - 0.1);

        // 4. Firing cannon produces backwards hull recoil impulse opposite barrel direction + suspension pitch rock.
        let vel_before = tank.linear_velocity;
        let barrel_before = tank.barrel_world_dir();
        let fire_out = tank.step(
            dt,
            &TankInput {
                desired_world_aim_dir: Vec3::new(0.0, 0.15, -1.0).normalize(),
                fire_cannon: true,
                ..Default::default()
            },
            None,
        );
        assert!(fire_out.cannon_fired);
        let dv = tank.linear_velocity - vel_before;
        assert!(
            dv.dot(-barrel_before) > 0.5,
            "expected recoil delta velocity opposite barrel, dv={dv:?}, barrel={barrel_before:?}"
        );
        assert!(
            tank.suspension_pitch_rad.abs() > 1e-4 || tank.suspension_pitch_vel.abs() > 1e-3,
            "expected suspension pitch recoil reaction"
        );
    }

    #[test]
    fn aerial_armor_feel_knobs_round_trip() {
        let mut flight = FlightFeelSpec::default();
        assert!(!flight.to_feel_spec_knobs().is_empty());
        assert!(flight.apply_knob("flight.stall_angle_deg", 24.0));
        assert!((flight.stall_angle_deg - 24.0).abs() < 1e-4);
        assert!(!flight.apply_knob("flight.unknown", 1.0));

        let mut tank = TankFeelSpec::default();
        assert!(!tank.to_feel_spec_knobs().is_empty());
        assert!(tank.apply_knob("tank.cannon_recoil_impulse", 150_000.0));
        assert!((tank.cannon_recoil_impulse - 150_000.0).abs() < 1e-2);
        assert!(!tank.apply_knob("tank.unknown", 1.0));
    }

    #[test]
    fn wrap_angle_pi_is_o1_and_finite_guarded() {
        assert_eq!(wrap_angle_pi(0.0), 0.0);
        for x in [PI, -PI, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle_pi(x);
            assert!(w.is_finite() && (-PI..=PI).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle_pi(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NAN), 0.0);
    }
}
