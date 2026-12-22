//! Matrix Bullet-Time Dilation & Replicated 6-DOF Physics Grab Handle (`foreplay-physics::grab_and_time`).
//!
//! Clean-room `MPL-2.0` gameplay-physics modules inspired by UE4/UE5 `SliceMeshShootMatrixSlowB`
//! (`BP_SlowTimeControl`, `BP_Player` slow-time sphere & focus meter) and `GrabSystem`
//! (`AC_GrabSystem`, `BP_Master_Grab`):
//! - **Matrix Bullet-Time Dilation** ([`TimeDilationController`], [`TimeBubble`], [`TimeDilationFeelSpec`]):
//!   Global smooth ramp-in/out dilation, localized spherical [`TimeBubble`] domes (projectile/slice
//!   slow zones), per-entity `player_time_immunity` (`0.0..=1.0`, keeping the hero at `70%..=100%`
//!   speed while world/projectiles dilate to `10%`), focus resource drain/regen, and [`FeelSpecKnob`] export.
//! - **Replicated 6-DOF Physics Grab Handle** ([`ReplicatedGrabHandle`], [`ServerGrabArbiter`],
//!   [`GrabOwnershipToken`], [`GrabHandleFeelSpec`]):
//!   Force/torque-clamped spring-damper PD tracking (`kp`, `kd`, `max_force`) so heavy objects lag
//!   and break free realistically when `mass > max_grab_mass` or `distance > break_distance`,
//!   scroll-wheel hold-distance zoom, 90-degree snap and free 6-DOF rotation, charged throw impulse,
//!   and server-authoritative lag-reconciled grab ownership tokens.

use crate::{PhysicsBody3D, PhysicsWorldState};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_ir::{FeelSpecKnob, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

// ============================================================================
// 1. Matrix Bullet-Time Dilation (`TimeDilationController`, `TimeBubble`)
// ============================================================================

/// Data-driven `FeelSpec` tuning parameters for [`TimeDilationController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TimeDilationFeelSpec {
    /// Target global world time scale while bullet-time is active (`0.01..=1.0`, default `0.10`).
    pub bullet_time_scale: f32,
    /// Default hero time immunity factor (`0.0..=1.0`, default `0.85`).
    ///
    /// Effective player scale is `lerp(local_env_scale, 1.0, immunity)`.
    pub default_player_immunity: f32,
    /// Exponential ramp-in rate (`1/s`) when entering bullet-time.
    pub ramp_in_rate: f32,
    /// Exponential ramp-out rate (`1/s`) when exiting bullet-time back to `1.0`.
    pub ramp_out_rate: f32,
    /// Maximum bullet-time focus meter pool.
    pub max_focus_meter: f32,
    /// Focus resource drain rate per unscaled real-time second while bullet-time is active.
    pub focus_drain_per_s: f32,
    /// Focus resource regeneration rate per unscaled second while inactive.
    pub focus_regen_per_s: f32,
    /// Cooldown delay in unscaled seconds after exiting/depleting before focus begins regenerating.
    pub regen_delay_s: f32,
    /// Minimum focus required to trigger bullet-time activation.
    pub min_activation_focus: f32,
}

impl Default for TimeDilationFeelSpec {
    fn default() -> Self {
        Self {
            bullet_time_scale: 0.10,
            default_player_immunity: 0.85,
            ramp_in_rate: 10.0,
            ramp_out_rate: 6.0,
            max_focus_meter: 100.0,
            focus_drain_per_s: 20.0,
            focus_regen_per_s: 12.0,
            regen_delay_s: 0.75,
            min_activation_focus: 10.0,
        }
    }
}

impl TimeDilationFeelSpec {
    /// Export bullet-time tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "bullet_time.bullet_time_scale".into(),
                intent: "Target world time dilation scale when Matrix bullet-time is active".into(),
                unit: "scale".into(),
                min: 0.01,
                max: 1.0,
                default_value: f64::from(self.bullet_time_scale),
            },
            FeelSpecKnob {
                key: "bullet_time.default_player_immunity".into(),
                intent: "Hero time-dilation immunity (0=same as world, 1=100% real-time)".into(),
                unit: "ratio".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.default_player_immunity),
            },
            FeelSpecKnob {
                key: "bullet_time.ramp_in_rate".into(),
                intent: "Exponential transition speed entering bullet-time".into(),
                unit: "1/s".into(),
                min: 0.5,
                max: 40.0,
                default_value: f64::from(self.ramp_in_rate),
            },
            FeelSpecKnob {
                key: "bullet_time.ramp_out_rate".into(),
                intent: "Exponential transition speed returning to normal time".into(),
                unit: "1/s".into(),
                min: 0.5,
                max: 40.0,
                default_value: f64::from(self.ramp_out_rate),
            },
            FeelSpecKnob {
                key: "bullet_time.max_focus_meter".into(),
                intent: "Maximum bullet-time focus energy capacity".into(),
                unit: "focus".into(),
                min: 10.0,
                max: 500.0,
                default_value: f64::from(self.max_focus_meter),
            },
            FeelSpecKnob {
                key: "bullet_time.focus_drain_per_s".into(),
                intent: "Focus meter drain per real-time second while active".into(),
                unit: "focus/s".into(),
                min: 0.0,
                max: 200.0,
                default_value: f64::from(self.focus_drain_per_s),
            },
            FeelSpecKnob {
                key: "bullet_time.focus_regen_per_s".into(),
                intent: "Focus meter recovery per real-time second while inactive".into(),
                unit: "focus/s".into(),
                min: 0.0,
                max: 200.0,
                default_value: f64::from(self.focus_regen_per_s),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] override by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "bullet_time.bullet_time_scale" => self.bullet_time_scale = v.clamp(0.01, 1.0),
            "bullet_time.default_player_immunity" => {
                self.default_player_immunity = v.clamp(0.0, 1.0);
            }
            "bullet_time.ramp_in_rate" => self.ramp_in_rate = v.clamp(0.5, 40.0),
            "bullet_time.ramp_out_rate" => self.ramp_out_rate = v.clamp(0.5, 40.0),
            "bullet_time.max_focus_meter" => self.max_focus_meter = v.clamp(10.0, 500.0),
            "bullet_time.focus_drain_per_s" => self.focus_drain_per_s = v.clamp(0.0, 200.0),
            "bullet_time.focus_regen_per_s" => self.focus_regen_per_s = v.clamp(0.0, 200.0),
            _ => return false,
        }
        true
    }
}

/// Localized spherical slow-motion dome (e.g. blade-mode slice sphere or bullet-dodge field).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TimeBubble {
    pub id: u64,
    pub center: Vec3,
    pub radius: f32,
    /// Time scale inside the bubble core (`0.01..=1.0`).
    pub inner_time_scale: f32,
    /// Outer fraction of `radius` (`0.0..=1.0`) over which scale smoothly blends back to `1.0`.
    pub edge_falloff_fraction: f32,
    /// Optional remaining unscaled lifetime (`None` = persistent until removed).
    pub remaining_lifetime_s: Option<f32>,
    /// Optional owner entity (e.g. player casting the slice dome).
    pub owner_entity: Option<NodeId>,
    pub active: bool,
}

impl TimeBubble {
    /// Evaluate the localized time scale at `world_pos`, returning `None` if outside or inactive.
    #[must_use]
    pub fn evaluate_scale_at(&self, world_pos: Vec3) -> Option<f32> {
        if !self.active || self.radius <= 1e-5 {
            return None;
        }
        let dist = (world_pos - self.center).length();
        if dist > self.radius {
            return None;
        }
        let inner = self.inner_time_scale.clamp(0.01, 1.0);
        let falloff = self.edge_falloff_fraction.clamp(0.0, 1.0);
        if falloff <= 1e-4 {
            return Some(inner);
        }
        let core_radius = self.radius * (1.0 - falloff);
        if dist <= core_radius {
            Some(inner)
        } else {
            let t = ((dist - core_radius) / (self.radius - core_radius)).clamp(0.0, 1.0);
            // Smoothstep edge transition
            let smooth = t * t * (3.0 - 2.0 * t);
            Some(inner + (1.0 - inner) * smooth)
        }
    }
}

/// Per-entity time-dilation configuration supporting hero immunity and custom scales.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TimeEntityConfig {
    /// Immunity factor in `0.0..=1.0` (`0.0` = full world/bubble dilation, `1.0` = full real-time).
    pub player_time_immunity: f32,
    /// Optional per-entity multiplier applied after immunity blending (default `1.0`).
    pub custom_time_scale: f32,
    /// When `true`, localized [`TimeBubble`] fields do not affect this entity.
    pub ignore_bubbles: bool,
}

impl Default for TimeEntityConfig {
    fn default() -> Self {
        Self {
            player_time_immunity: 0.0,
            custom_time_scale: 1.0,
            ignore_bubbles: false,
        }
    }
}

impl TimeEntityConfig {
    /// Convenience constructor for a hero/player with explicit `player_time_immunity` (`0.0..=1.0`).
    #[must_use]
    pub fn player(immunity: f32) -> Self {
        Self {
            player_time_immunity: immunity.clamp(0.0, 1.0),
            custom_time_scale: 1.0,
            ignore_bubbles: false,
        }
    }
}

/// Per-step telemetry emitted by [`TimeDilationController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TimeStepSummary {
    pub active: bool,
    pub global_time_scale: f32,
    pub focus_meter: f32,
    pub active_bubble_count: usize,
    pub depleted_this_step: bool,
}

/// Matrix bullet-time global + localized spherical bubble time-dilation controller.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TimeDilationController {
    pub feel: TimeDilationFeelSpec,
    pub active: bool,
    pub current_global_scale: f32,
    pub focus_meter: f32,
    pub regen_cooldown_s: f32,
    pub bubbles: Vec<TimeBubble>,
    next_bubble_id: u64,
}

impl Default for TimeDilationController {
    fn default() -> Self {
        Self::new(TimeDilationFeelSpec::default())
    }
}

impl TimeDilationController {
    /// Construct a new [`TimeDilationController`] at full focus and `1.0` global time scale.
    #[must_use]
    pub fn new(feel: TimeDilationFeelSpec) -> Self {
        Self {
            focus_meter: feel.max_focus_meter,
            feel,
            active: false,
            current_global_scale: 1.0,
            regen_cooldown_s: 0.0,
            bubbles: Vec::new(),
            next_bubble_id: 1,
        }
    }

    /// Request activating or deactivating global bullet-time.
    ///
    /// Returns the resulting active state (activation is rejected if focus is below `min_activation_focus`).
    pub fn set_bullet_time_active(&mut self, requested: bool) -> bool {
        if requested {
            if self.active || self.focus_meter >= self.feel.min_activation_focus {
                self.active = true;
            }
        } else if self.active {
            self.active = false;
            self.regen_cooldown_s = self.feel.regen_delay_s;
        }
        self.active
    }

    /// Spawn a localized spherical [`TimeBubble`] and return its unique ID.
    pub fn spawn_bubble(
        &mut self,
        center: Vec3,
        radius: f32,
        inner_time_scale: f32,
        edge_falloff_fraction: f32,
        lifetime_s: Option<f32>,
        owner_entity: Option<NodeId>,
    ) -> u64 {
        let id = self.next_bubble_id;
        self.next_bubble_id += 1;
        self.bubbles.push(TimeBubble {
            id,
            center,
            radius: radius.max(0.0),
            inner_time_scale: inner_time_scale.clamp(0.01, 1.0),
            edge_falloff_fraction: edge_falloff_fraction.clamp(0.0, 1.0),
            remaining_lifetime_s: lifetime_s,
            owner_entity,
            active: true,
        });
        id
    }

    /// Remove a [`TimeBubble`] by ID. Returns `true` if found and removed.
    pub fn remove_bubble(&mut self, bubble_id: u64) -> bool {
        let before = self.bubbles.len();
        self.bubbles.retain(|b| b.id != bubble_id);
        self.bubbles.len() != before
    }

    /// Advance bullet-time ramping, focus meter drain/regeneration, and bubble lifetimes using unscaled `raw_dt`.
    pub fn step(&mut self, raw_dt: f32) -> TimeStepSummary {
        if raw_dt <= 0.0 || !raw_dt.is_finite() {
            return TimeStepSummary {
                active: self.active,
                global_time_scale: self.current_global_scale,
                focus_meter: self.focus_meter,
                active_bubble_count: self.bubbles.iter().filter(|b| b.active).count(),
                depleted_this_step: false,
            };
        }

        let mut depleted_this_step = false;
        if self.active {
            self.focus_meter = (self.focus_meter - self.feel.focus_drain_per_s * raw_dt).max(0.0);
            if self.focus_meter <= 1e-5 {
                self.focus_meter = 0.0;
                self.active = false;
                self.regen_cooldown_s = self.feel.regen_delay_s;
                depleted_this_step = true;
            }
        } else if self.regen_cooldown_s > 0.0 {
            self.regen_cooldown_s = (self.regen_cooldown_s - raw_dt).max(0.0);
        } else {
            self.focus_meter = (self.focus_meter + self.feel.focus_regen_per_s * raw_dt)
                .min(self.feel.max_focus_meter);
        }

        let target_scale = if self.active {
            self.feel.bullet_time_scale.clamp(0.01, 1.0)
        } else {
            1.0
        };
        let rate = if target_scale < self.current_global_scale {
            self.feel.ramp_in_rate.max(0.01)
        } else {
            self.feel.ramp_out_rate.max(0.01)
        };
        let alpha = 1.0 - (-rate * raw_dt).exp();
        self.current_global_scale = (self.current_global_scale
            + (target_scale - self.current_global_scale) * alpha)
            .clamp(0.01, 1.0);

        for bubble in &mut self.bubbles {
            if let Some(ref mut rem) = bubble.remaining_lifetime_s {
                *rem -= raw_dt;
                if *rem <= 0.0 {
                    bubble.active = false;
                }
            }
        }
        self.bubbles
            .retain(|b| b.remaining_lifetime_s.is_none_or(|rem| rem > 0.0));

        TimeStepSummary {
            active: self.active,
            global_time_scale: self.current_global_scale,
            focus_meter: self.focus_meter,
            active_bubble_count: self.bubbles.iter().filter(|b| b.active).count(),
            depleted_this_step,
        }
    }

    /// Evaluate the raw dilated environment scale at `world_pos` (global scale combined with overlapping bubbles).
    #[must_use]
    pub fn environment_scale_at(&self, world_pos: Vec3, ignore_bubbles: bool) -> f32 {
        let mut scale = self.current_global_scale.clamp(0.01, 1.0);
        if !ignore_bubbles {
            for bubble in &self.bubbles {
                if let Some(b_scale) = bubble.evaluate_scale_at(world_pos) {
                    scale = scale.min(b_scale);
                }
            }
        }
        scale
    }

    /// Compute the effective time scale for an entity at `world_pos` given its `player_time_immunity`.
    #[must_use]
    pub fn compute_entity_time_scale(&self, world_pos: Vec3, entity: &TimeEntityConfig) -> f32 {
        let env_scale = self.environment_scale_at(world_pos, entity.ignore_bubbles);
        let immunity = entity.player_time_immunity.clamp(0.0, 1.0);
        let immune_scale = env_scale + (1.0 - env_scale) * immunity;
        (immune_scale * entity.custom_time_scale.max(0.0)).max(0.0)
    }

    /// Compute effective simulation delta-time (`raw_dt * effective_scale`) for an arbitrary entity.
    #[must_use]
    pub fn compute_entity_dt(
        &self,
        raw_dt: f32,
        world_pos: Vec3,
        entity: &TimeEntityConfig,
    ) -> f32 {
        if raw_dt <= 0.0 || !raw_dt.is_finite() {
            return 0.0;
        }
        raw_dt * self.compute_entity_time_scale(world_pos, entity)
    }

    /// Convenience helper computing dilated `dt` for the hero using `feel.default_player_immunity`.
    #[must_use]
    pub fn compute_player_dt(&self, raw_dt: f32, world_pos: Vec3) -> f32 {
        let cfg = TimeEntityConfig::player(self.feel.default_player_immunity);
        self.compute_entity_dt(raw_dt, world_pos, &cfg)
    }

    /// Convenience helper computing dilated `dt` for normal world/projectile entities (`immunity = 0.0`).
    #[must_use]
    pub fn compute_world_dt(&self, raw_dt: f32, world_pos: Vec3) -> f32 {
        let cfg = TimeEntityConfig::default();
        self.compute_entity_dt(raw_dt, world_pos, &cfg)
    }

    /// Export tuning parameters as [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        self.feel.to_feel_spec_knobs()
    }

    /// Apply a live [`FeelSpecKnob`] override by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        self.feel.apply_knob(key, value)
    }
}

// ============================================================================
// 2. Replicated 6-DOF Physics Grab Handle (`ReplicatedGrabHandle`)
// ============================================================================

/// Data-driven `FeelSpec` tuning parameters for [`ReplicatedGrabHandle`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrabHandleFeelSpec {
    /// Linear spring stiffness `kp` (`N/m`).
    pub kp: f32,
    /// Linear velocity damping `kd` (`N·s/m`).
    pub kd: f32,
    /// Maximum linear tracking force (`N`) — causes heavy bodies to lag and break free under strain.
    pub max_force: f32,
    /// Angular spring stiffness `angular_kp` (`N·m/rad`).
    pub angular_kp: f32,
    /// Angular damping `angular_kd` (`N·m·s/rad`).
    pub angular_kd: f32,
    /// Maximum rotational tracking torque (`N·m`).
    pub max_torque: f32,
    /// Maximum rigid-body mass (`kg`) permitted for grabbing.
    pub max_grab_mass: f32,
    /// Maximum initial reach distance (`m`) to acquire a grab.
    pub max_grab_reach: f32,
    /// Distance (`m`) between held object and target hold point beyond which the grab snaps free.
    pub break_distance: f32,
    /// Minimum scroll-wheel hold distance (`m`).
    pub min_hold_distance: f32,
    /// Maximum scroll-wheel hold distance (`m`).
    pub max_hold_distance: f32,
    /// Distance change per scroll-wheel notch (`m`).
    pub scroll_zoom_step: f32,
    /// Free-rotation angular sensitivity (`rad` per input unit).
    pub free_rotate_sensitivity: f32,
    /// Discrete snap-rotation increment in degrees (default `90.0`).
    pub snap_rotate_step_deg: f32,
    /// Minimum linear throw impulse (`N·s`) at zero charge.
    pub min_throw_impulse: f32,
    /// Maximum linear throw impulse (`N·s`) at full charge (`1.0`).
    pub max_throw_impulse: f32,
    /// Throw charge accumulation rate (`1/s` from `0.0` to `1.0`).
    pub throw_charge_rate: f32,
    /// Angular spin torque impulse added when throwing.
    pub throw_torque_spin: f32,
    /// Position divergence threshold (`m`) above which client reconciliation hard-snaps to server pose.
    pub reconciliation_snap_threshold: f32,
    /// Smooth exponential blend factor (`0.0..=1.0`) for sub-threshold lag reconciliation.
    pub reconciliation_blend_alpha: f32,
}

impl Default for GrabHandleFeelSpec {
    fn default() -> Self {
        Self {
            kp: 250.0,
            kd: 32.0,
            max_force: 900.0,
            angular_kp: 120.0,
            angular_kd: 22.0,
            max_torque: 500.0,
            max_grab_mass: 50.0,
            max_grab_reach: 5.0,
            break_distance: 3.0,
            min_hold_distance: 0.8,
            max_hold_distance: 6.0,
            scroll_zoom_step: 0.35,
            free_rotate_sensitivity: 0.025,
            snap_rotate_step_deg: 90.0,
            min_throw_impulse: 15.0,
            max_throw_impulse: 80.0,
            throw_charge_rate: 1.0,
            throw_torque_spin: 4.0,
            reconciliation_snap_threshold: 0.75,
            reconciliation_blend_alpha: 0.35,
        }
    }
}

impl GrabHandleFeelSpec {
    /// Export grab-handle parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "grab.kp".into(),
                intent: "Linear spring stiffness tracking the target hold position".into(),
                unit: "N/m".into(),
                min: 20.0,
                max: 5000.0,
                default_value: f64::from(self.kp),
            },
            FeelSpecKnob {
                key: "grab.kd".into(),
                intent: "Linear damping opposing held object oscillation".into(),
                unit: "N*s/m".into(),
                min: 1.0,
                max: 500.0,
                default_value: f64::from(self.kd),
            },
            FeelSpecKnob {
                key: "grab.max_force".into(),
                intent: "Maximum linear force clamp before heavy objects lag or break free".into(),
                unit: "N".into(),
                min: 50.0,
                max: 20_000.0,
                default_value: f64::from(self.max_force),
            },
            FeelSpecKnob {
                key: "grab.max_grab_mass".into(),
                intent: "Maximum body mass allowed to be picked up".into(),
                unit: "kg".into(),
                min: 1.0,
                max: 1000.0,
                default_value: f64::from(self.max_grab_mass),
            },
            FeelSpecKnob {
                key: "grab.break_distance".into(),
                intent: "Separation distance at which the physics grab handle breaks free".into(),
                unit: "m".into(),
                min: 0.5,
                max: 20.0,
                default_value: f64::from(self.break_distance),
            },
            FeelSpecKnob {
                key: "grab.max_throw_impulse".into(),
                intent: "Maximum linear throw impulse at 100% throw charge".into(),
                unit: "N*s".into(),
                min: 5.0,
                max: 1000.0,
                default_value: f64::from(self.max_throw_impulse),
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
            "grab.kp" => self.kp = v.clamp(20.0, 5000.0),
            "grab.kd" => self.kd = v.clamp(1.0, 500.0),
            "grab.max_force" => self.max_force = v.clamp(50.0, 20_000.0),
            "grab.max_grab_mass" => self.max_grab_mass = v.clamp(1.0, 1000.0),
            "grab.break_distance" => self.break_distance = v.clamp(0.5, 20.0),
            "grab.max_throw_impulse" => self.max_throw_impulse = v.clamp(5.0, 1000.0),
            _ => return false,
        }
        true
    }
}

/// Axis selector for discrete 90-degree object rotation while grabbed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum GrabRotationAxis {
    Pitch,
    #[default]
    Yaw,
    Roll,
}

/// Per-axis rotation lock matching `AC_GrabSystem::DisabledRotationAxes`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct DisabledRotationAxes {
    pub lock_pitch: bool,
    pub lock_yaw: bool,
    pub lock_roll: bool,
}

/// Server-authoritative ownership token preventing grab race conditions and stale RPC mutations.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GrabOwnershipToken {
    pub body_id: NodeId,
    pub owner_client_id: u64,
    pub server_sequence: u64,
    pub server_tick: u64,
}

/// Failure modes when attempting to acquire or validate a physics grab.
#[derive(Clone, PartialEq, Debug, Error, Serialize, Deserialize)]
pub enum GrabError {
    #[error("object mass {mass:.2}kg exceeds max_grab_mass {max_grab_mass:.2}kg")]
    Overweight { mass: f32, max_grab_mass: f32 },
    #[error("object distance {distance:.2}m exceeds max_grab_reach {max_reach:.2}m")]
    TooFar { distance: f32, max_reach: f32 },
    #[error("object already grabbed by client {owner_client_id}")]
    AlreadyOwnedByOther { owner_client_id: u64 },
    #[error("stale grab token (expected sequence >= {expected_seq}, got {got_seq})")]
    StaleToken { expected_seq: u64, got_seq: u64 },
    #[error("body {0:?} not found in world")]
    BodyNotFound(NodeId),
}

/// Reason a held object was released.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum GrabReleaseReason {
    ManualDrop,
    Thrown,
    BreakDistanceExceeded,
    Overweight,
    AuthorityRevoked,
    BodyMissing,
}

/// Per-frame player camera/aim & manipulation input for [`ReplicatedGrabHandle`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrabInput {
    /// Camera or hand anchor origin in world space.
    pub hold_origin: Vec3,
    /// Unit aim forward vector (typically camera `-Z` look vector).
    pub hold_forward: Vec3,
    /// Unit camera up vector (defaults to `+Y`).
    pub hold_up: Vec3,
    /// Scroll-wheel zoom delta (`+` pushes further away, `-` pulls closer).
    pub scroll_delta: f32,
    /// Enables continuous free rotation from `free_rotate_delta`.
    pub rotation_mode_active: bool,
    /// `[yaw_delta, pitch_delta]` input while `rotation_mode_active` is `true`.
    pub free_rotate_delta: [f32; 2],
    /// Discrete 90-degree rotation command `(axis, signed_quarter_turns)`.
    pub snap_rotate_90: Option<(GrabRotationAxis, i8)>,
    /// Reset held object orientation offset back to camera-aligned identity.
    pub reset_rotation: bool,
    /// Hold to charge throw meter `0.0..=1.0`.
    pub charging_throw: bool,
    /// Release and launch held object with charged throw impulse.
    pub release_throw: bool,
    /// Release held object gently without throw impulse.
    pub release_drop: bool,
}

impl Default for GrabInput {
    fn default() -> Self {
        Self {
            hold_origin: Vec3::ZERO,
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            scroll_delta: 0.0,
            rotation_mode_active: false,
            free_rotate_delta: [0.0, 0.0],
            snap_rotate_90: None,
            reset_rotation: false,
            charging_throw: false,
            release_throw: false,
            release_drop: false,
        }
    }
}

/// Outcome of stepping [`ReplicatedGrabHandle`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrabStepResult {
    pub is_holding: bool,
    pub release_reason: Option<GrabReleaseReason>,
    pub target_position: Vec3,
    pub target_rotation: Quat,
    pub separation_distance: f32,
    pub applied_force: Vec3,
    pub applied_torque: Vec3,
    pub applied_throw_impulse: Vec3,
    pub throw_charge: f32,
}

/// Authoritative server pose & token snapshot replicated to clients for lag reconciliation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ServerGrabSnapshot {
    pub token: GrabOwnershipToken,
    pub hold_distance: f32,
    pub target_rotation_offset: Quat,
    pub authoritative_position: Vec3,
    pub authoritative_rotation: Quat,
    pub authoritative_velocity: Vec3,
    pub authoritative_angular_velocity: Vec3,
    pub throw_charge: f32,
}

/// Outcome of applying a [`ServerGrabSnapshot`] onto a predicted client [`ReplicatedGrabHandle`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum GrabReconcileResult {
    /// Snapshot sequence was older than the local handle; ignored safely.
    IgnoredStale,
    /// Server transferred or revoked ownership; local grab cleared.
    AuthorityRevoked,
    /// Predicted pose diverged beyond `reconciliation_snap_threshold` and hard-snapped.
    Snapped { error_distance: f32 },
    /// Predicted pose blended smoothly toward authoritative server state.
    Reconciled { error_distance: f32 },
}

/// Server-side authoritative arbiter issuing monotonic [`GrabOwnershipToken`]s.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct ServerGrabArbiter {
    next_sequence: u64,
    server_tick: u64,
    active_owners: BTreeMap<NodeId, GrabOwnershipToken>,
}

impl ServerGrabArbiter {
    /// Construct an empty server grab arbiter.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_sequence: 1,
            server_tick: 0,
            active_owners: BTreeMap::new(),
        }
    }

    /// Advance server tick counter.
    pub fn advance_tick(&mut self) {
        self.server_tick += 1;
    }

    /// Attempt to acquire authoritative ownership of `body` for `client_id`.
    pub fn try_acquire(
        &mut self,
        body: &PhysicsBody3D,
        client_id: u64,
        hold_origin: Vec3,
        feel: &GrabHandleFeelSpec,
    ) -> Result<GrabOwnershipToken, GrabError> {
        if body.mass > feel.max_grab_mass || body.mass <= 0.0 {
            return Err(GrabError::Overweight {
                mass: body.mass,
                max_grab_mass: feel.max_grab_mass,
            });
        }
        let dist = (body.position - hold_origin).length();
        if dist > feel.max_grab_reach {
            return Err(GrabError::TooFar {
                distance: dist,
                max_reach: feel.max_grab_reach,
            });
        }
        if let Some(existing) = self.active_owners.get(&body.id)
            && existing.owner_client_id != client_id
        {
            return Err(GrabError::AlreadyOwnedByOther {
                owner_client_id: existing.owner_client_id,
            });
        }

        let seq = self.next_sequence;
        self.next_sequence += 1;
        let token = GrabOwnershipToken {
            body_id: body.id,
            owner_client_id: client_id,
            server_sequence: seq,
            server_tick: self.server_tick,
        };
        self.active_owners.insert(body.id, token);
        Ok(token)
    }

    /// Validate that `token` is the active authoritative lease for `body_id`.
    pub fn validate_token(&self, token: &GrabOwnershipToken) -> Result<(), GrabError> {
        let Some(active) = self.active_owners.get(&token.body_id) else {
            return Err(GrabError::StaleToken {
                expected_seq: self.next_sequence,
                got_seq: token.server_sequence,
            });
        };
        if active.owner_client_id != token.owner_client_id {
            return Err(GrabError::AlreadyOwnedByOther {
                owner_client_id: active.owner_client_id,
            });
        }
        if token.server_sequence < active.server_sequence {
            return Err(GrabError::StaleToken {
                expected_seq: active.server_sequence,
                got_seq: token.server_sequence,
            });
        }
        Ok(())
    }

    /// Release ownership of `body_id` when matching `token` is presented.
    pub fn release(&mut self, token: &GrabOwnershipToken) -> Result<(), GrabError> {
        self.validate_token(token)?;
        self.active_owners.remove(&token.body_id);
        Ok(())
    }

    /// Inspect current owner token for `body_id`.
    #[must_use]
    pub fn owner_of(&self, body_id: NodeId) -> Option<GrabOwnershipToken> {
        self.active_owners.get(&body_id).copied()
    }
}

/// Replicated 6-DOF spring-damper physics grab handle for holding, rotating, zooming, and throwing props.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ReplicatedGrabHandle {
    pub local_client_id: u64,
    pub feel: GrabHandleFeelSpec,
    pub disabled_axes: DisabledRotationAxes,
    pub active_token: Option<GrabOwnershipToken>,
    pub hold_distance: f32,
    pub target_rotation_offset: Quat,
    pub object_rotation: Quat,
    pub throw_charge: f32,
    local_sequence_counter: u64,
}

impl Default for ReplicatedGrabHandle {
    fn default() -> Self {
        Self::new(0, GrabHandleFeelSpec::default())
    }
}

impl ReplicatedGrabHandle {
    /// Construct a new grab handle belonging to `local_client_id`.
    #[must_use]
    pub fn new(local_client_id: u64, feel: GrabHandleFeelSpec) -> Self {
        Self {
            local_client_id,
            feel,
            disabled_axes: DisabledRotationAxes::default(),
            active_token: None,
            hold_distance: 2.0,
            target_rotation_offset: Quat::IDENTITY,
            object_rotation: Quat::IDENTITY,
            throw_charge: 0.0,
            local_sequence_counter: 1,
        }
    }

    /// Returns `true` if currently holding an object.
    #[must_use]
    pub const fn is_holding(&self) -> bool {
        self.active_token.is_some()
    }

    /// Returns the currently grabbed [`NodeId`], if any.
    #[must_use]
    pub fn held_body_id(&self) -> Option<NodeId> {
        self.active_token.map(|t| t.body_id)
    }

    /// Attempt to grab `body` locally (or with an explicit server-issued token via [`Self::try_grab_with_arbiter`]).
    pub fn try_grab(
        &mut self,
        body: &PhysicsBody3D,
        hold_origin: Vec3,
        initial_rotation: Quat,
    ) -> Result<GrabOwnershipToken, GrabError> {
        if body.mass > self.feel.max_grab_mass || body.mass <= 0.0 {
            return Err(GrabError::Overweight {
                mass: body.mass,
                max_grab_mass: self.feel.max_grab_mass,
            });
        }
        let dist = (body.position - hold_origin).length();
        if dist > self.feel.max_grab_reach {
            return Err(GrabError::TooFar {
                distance: dist,
                max_reach: self.feel.max_grab_reach,
            });
        }

        let seq = self.local_sequence_counter;
        self.local_sequence_counter += 1;
        let token = GrabOwnershipToken {
            body_id: body.id,
            owner_client_id: self.local_client_id,
            server_sequence: seq,
            server_tick: 0,
        };
        self.begin_hold_with_token(token, dist, initial_rotation);
        Ok(token)
    }

    /// Acquire a server-authoritative [`GrabOwnershipToken`] from `arbiter` and bind this handle.
    pub fn try_grab_with_arbiter(
        &mut self,
        arbiter: &mut ServerGrabArbiter,
        body: &PhysicsBody3D,
        hold_origin: Vec3,
        initial_rotation: Quat,
    ) -> Result<GrabOwnershipToken, GrabError> {
        let token = arbiter.try_acquire(body, self.local_client_id, hold_origin, &self.feel)?;
        let dist = (body.position - hold_origin).length();
        self.begin_hold_with_token(token, dist, initial_rotation);
        Ok(token)
    }

    fn begin_hold_with_token(
        &mut self,
        token: GrabOwnershipToken,
        initial_distance: f32,
        initial_rotation: Quat,
    ) {
        self.active_token = Some(token);
        self.hold_distance =
            initial_distance.clamp(self.feel.min_hold_distance, self.feel.max_hold_distance);
        self.object_rotation = initial_rotation.normalize();
        self.target_rotation_offset = Quat::IDENTITY;
        self.throw_charge = 0.0;
    }

    /// Clear local hold state cleanly.
    pub fn clear_hold(&mut self) {
        self.active_token = None;
        self.throw_charge = 0.0;
    }

    /// Build orthonormal hold basis `(right, up, forward)` and quaternion matching `-Z` forward.
    #[must_use]
    pub fn hold_basis(hold_forward: Vec3, hold_up: Vec3) -> (Vec3, Vec3, Vec3, Quat) {
        let fwd = hold_forward.normalize_or_zero();
        let fwd = if fwd.length_squared() > 1e-6 {
            fwd
        } else {
            Vec3::NEG_Z
        };
        let mut right = fwd.cross(hold_up).normalize_or_zero();
        if right.length_squared() < 1e-6 {
            right = fwd.cross(Vec3::Z).normalize_or_zero();
            if right.length_squared() < 1e-6 {
                right = Vec3::X;
            }
        }
        let up = right.cross(fwd).normalize_or_zero();
        let basis_quat = Quat::from_mat3(&Mat3::from_cols(right, up, -fwd)).normalize();
        (right, up, fwd, basis_quat)
    }

    /// Compute clamped 6-DOF PD spring-damper `(linear_force, angular_torque)`.
    #[must_use]
    pub fn compute_pd_forces(
        &self,
        body: &PhysicsBody3D,
        body_rot: Quat,
        target_pos: Vec3,
        target_rot: Quat,
        dt: f32,
    ) -> (Vec3, Vec3) {
        let m = body.mass.max(0.01);
        let safe_dt = dt.max(1e-4);

        // Linear PD tracking with mass-aware stability cap only for ultra-light objects (< ~0.5kg)
        // so normal/heavy objects genuinely lag under max_force clamp.
        let pos_err = target_pos - body.position;
        let max_stable_kp = 0.45 * m / (safe_dt * safe_dt);
        let max_stable_kd = 0.85 * m / safe_dt;
        let kp_eff = self.feel.kp.min(max_stable_kp);
        let kd_eff = self.feel.kd.min(max_stable_kd);

        let raw_force = pos_err * kp_eff - body.velocity * kd_eff;
        let linear_force = raw_force.clamp_length_max(self.feel.max_force.max(0.0));

        // Angular 6-DOF PD tracking along shortest quaternion path
        let current_n = body_rot.normalize();
        let mut target_n = target_rot.normalize();
        if current_n.dot(target_n) < 0.0 {
            target_n = -target_n;
        }
        let err_quat = target_n * current_n.conjugate();
        let (axis, angle) = err_quat.to_axis_angle();
        let rot_err = if angle.is_finite() && angle.abs() > 1e-5 {
            axis * angle
        } else {
            Vec3::ZERO
        };

        let ang_kp_eff = self.feel.angular_kp.min(max_stable_kp);
        let ang_kd_eff = self.feel.angular_kd.min(max_stable_kd);
        let raw_torque = rot_err * ang_kp_eff - body.angular_velocity * ang_kd_eff;
        let angular_torque = raw_torque.clamp_length_max(self.feel.max_torque.max(0.0));

        (linear_force, angular_torque)
    }

    /// Update hold distance, target rotation offset, throw charge, and evaluate PD forces + releases
    /// directly on a [`PhysicsBody3D`] (integrating `body.position` and `self.object_rotation`).
    pub fn step_held_body(
        &mut self,
        dt_seconds: f32,
        body: &mut PhysicsBody3D,
        input: &GrabInput,
        gravity: Option<Vec3>,
    ) -> GrabStepResult {
        self.step_internal(dt_seconds, body, input, gravity, true)
    }

    /// Apply PD forces/throw impulses onto the matching body inside [`PhysicsWorldState`] without
    /// directly advancing `body.position` (for integration inside a full physics server step).
    pub fn step_in_world(
        &mut self,
        dt_seconds: f32,
        world: &mut PhysicsWorldState,
        input: &GrabInput,
    ) -> GrabStepResult {
        let Some(body_id) = self.held_body_id() else {
            return GrabStepResult {
                is_holding: false,
                release_reason: None,
                target_position: Vec3::ZERO,
                target_rotation: Quat::IDENTITY,
                separation_distance: 0.0,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: 0.0,
            };
        };

        let Some(body) = world.get_body_mut(body_id) else {
            self.clear_hold();
            return GrabStepResult {
                is_holding: false,
                release_reason: Some(GrabReleaseReason::BodyMissing),
                target_position: Vec3::ZERO,
                target_rotation: Quat::IDENTITY,
                separation_distance: 0.0,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: 0.0,
            };
        };

        self.step_internal(dt_seconds, body, input, None, false)
    }

    fn step_internal(
        &mut self,
        dt_seconds: f32,
        body: &mut PhysicsBody3D,
        input: &GrabInput,
        gravity: Option<Vec3>,
        integrate_pose: bool,
    ) -> GrabStepResult {
        let Some(token) = self.active_token else {
            return GrabStepResult {
                is_holding: false,
                release_reason: None,
                target_position: Vec3::ZERO,
                target_rotation: self.object_rotation,
                separation_distance: 0.0,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: 0.0,
            };
        };

        if token.body_id != body.id {
            return GrabStepResult {
                is_holding: true,
                release_reason: None,
                target_position: body.position,
                target_rotation: self.object_rotation,
                separation_distance: 0.0,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: self.throw_charge,
            };
        }

        // 1. Scroll-wheel hold-distance adjustment
        if input.scroll_delta.abs() > 1e-6 {
            self.hold_distance = (self.hold_distance
                + input.scroll_delta * self.feel.scroll_zoom_step)
                .clamp(self.feel.min_hold_distance, self.feel.max_hold_distance);
        }

        let (hold_right, hold_up, hold_fwd, hold_basis_quat) =
            Self::hold_basis(input.hold_forward, input.hold_up);

        // 2. 6-DOF Rotation adjustments (reset, 90-degree snap, free mouse/stick delta)
        if input.reset_rotation {
            self.target_rotation_offset = Quat::IDENTITY;
        }
        if let Some((axis, steps)) = input.snap_rotate_90
            && steps != 0
        {
            let allowed = match axis {
                GrabRotationAxis::Pitch => !self.disabled_axes.lock_pitch,
                GrabRotationAxis::Yaw => !self.disabled_axes.lock_yaw,
                GrabRotationAxis::Roll => !self.disabled_axes.lock_roll,
            };
            if allowed {
                let rad = f32::from(steps) * self.feel.snap_rotate_step_deg.to_radians();
                let rot_axis = match axis {
                    GrabRotationAxis::Pitch => hold_right,
                    GrabRotationAxis::Yaw => hold_up,
                    GrabRotationAxis::Roll => hold_fwd,
                };
                let delta = Quat::from_axis_angle(rot_axis, rad);
                self.target_rotation_offset = (delta * self.target_rotation_offset).normalize();
            }
        }
        if input.rotation_mode_active {
            let [dx, dy] = input.free_rotate_delta;
            if !self.disabled_axes.lock_yaw && dx.abs() > 1e-6 {
                let yaw_q = Quat::from_axis_angle(hold_up, dx * self.feel.free_rotate_sensitivity);
                self.target_rotation_offset = (yaw_q * self.target_rotation_offset).normalize();
            }
            if !self.disabled_axes.lock_pitch && dy.abs() > 1e-6 {
                let pitch_q =
                    Quat::from_axis_angle(hold_right, dy * self.feel.free_rotate_sensitivity);
                self.target_rotation_offset = (pitch_q * self.target_rotation_offset).normalize();
            }
        }

        let target_position = input.hold_origin + hold_fwd * self.hold_distance;
        let target_rotation = (self.target_rotation_offset * hold_basis_quat).normalize();
        let separation_distance = (body.position - target_position).length();

        // 3. Throw charge update
        if dt_seconds > 0.0 && dt_seconds.is_finite() && input.charging_throw {
            self.throw_charge =
                (self.throw_charge + self.feel.throw_charge_rate * dt_seconds).clamp(0.0, 1.0);
        }

        // 4. Release checks (overweight, break distance, manual drop, charged throw)
        if body.mass > self.feel.max_grab_mass || body.mass <= 0.0 {
            self.clear_hold();
            return GrabStepResult {
                is_holding: false,
                release_reason: Some(GrabReleaseReason::Overweight),
                target_position,
                target_rotation,
                separation_distance,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: 0.0,
            };
        }

        if separation_distance > self.feel.break_distance {
            self.clear_hold();
            return GrabStepResult {
                is_holding: false,
                release_reason: Some(GrabReleaseReason::BreakDistanceExceeded),
                target_position,
                target_rotation,
                separation_distance,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: 0.0,
            };
        }

        if input.release_throw {
            let charge = self.throw_charge.clamp(0.0, 1.0);
            let mag = self.feel.min_throw_impulse
                + (self.feel.max_throw_impulse - self.feel.min_throw_impulse) * charge;
            let impulse = hold_fwd * mag;
            body.apply_impulse(impulse);
            if self.feel.throw_torque_spin.abs() > 1e-6 {
                body.apply_torque_impulse(
                    hold_right * (self.feel.throw_torque_spin * (0.4 + 0.6 * charge)),
                );
            }
            self.clear_hold();
            return GrabStepResult {
                is_holding: false,
                release_reason: Some(GrabReleaseReason::Thrown),
                target_position,
                target_rotation,
                separation_distance,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: impulse,
                throw_charge: charge,
            };
        }

        if input.release_drop {
            self.clear_hold();
            return GrabStepResult {
                is_holding: false,
                release_reason: Some(GrabReleaseReason::ManualDrop),
                target_position,
                target_rotation,
                separation_distance,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: 0.0,
            };
        }

        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return GrabStepResult {
                is_holding: true,
                release_reason: None,
                target_position,
                target_rotation,
                separation_distance,
                applied_force: Vec3::ZERO,
                applied_torque: Vec3::ZERO,
                applied_throw_impulse: Vec3::ZERO,
                throw_charge: self.throw_charge,
            };
        }

        // 5. Compute and apply PD spring-damper force & angular torque
        let (force, torque) = self.compute_pd_forces(
            body,
            self.object_rotation,
            target_position,
            target_rotation,
            dt_seconds,
        );

        body.apply_impulse(force * dt_seconds);
        if let Some(g) = gravity {
            body.velocity += g * dt_seconds;
        }
        // Treat unit rotational inertia ~ mass * 0.5 for responsive 6-DOF angular damping
        let inertia = (body.mass * 0.5).max(0.05);
        body.apply_torque_impulse((torque / inertia) * dt_seconds);

        if integrate_pose {
            body.position += body.velocity * dt_seconds;
            let ang_step = body.angular_velocity * dt_seconds;
            if ang_step.length_squared() > 1e-10 {
                self.object_rotation =
                    (Quat::from_scaled_axis(ang_step) * self.object_rotation).normalize();
            }
        }

        GrabStepResult {
            is_holding: true,
            release_reason: None,
            target_position,
            target_rotation,
            separation_distance,
            applied_force: force,
            applied_torque: torque,
            applied_throw_impulse: Vec3::ZERO,
            throw_charge: self.throw_charge,
        }
    }

    /// Capture an authoritative server snapshot of the active grab state.
    #[must_use]
    pub fn to_server_snapshot(&self, body: &PhysicsBody3D) -> Option<ServerGrabSnapshot> {
        let token = self.active_token?;
        Some(ServerGrabSnapshot {
            token,
            hold_distance: self.hold_distance,
            target_rotation_offset: self.target_rotation_offset,
            authoritative_position: body.position,
            authoritative_rotation: self.object_rotation,
            authoritative_velocity: body.velocity,
            authoritative_angular_velocity: body.angular_velocity,
            throw_charge: self.throw_charge,
        })
    }

    /// Reconcile local client prediction against an authoritative [`ServerGrabSnapshot`].
    pub fn reconcile_server_snapshot(
        &mut self,
        snapshot: &ServerGrabSnapshot,
        body: &mut PhysicsBody3D,
    ) -> GrabReconcileResult {
        if let Some(local_tok) = self.active_token
            && snapshot.token.server_sequence < local_tok.server_sequence
        {
            return GrabReconcileResult::IgnoredStale;
        }

        if snapshot.token.owner_client_id != self.local_client_id {
            self.clear_hold();
            body.position = snapshot.authoritative_position;
            body.velocity = snapshot.authoritative_velocity;
            body.angular_velocity = snapshot.authoritative_angular_velocity;
            self.object_rotation = snapshot.authoritative_rotation.normalize();
            return GrabReconcileResult::AuthorityRevoked;
        }

        self.active_token = Some(snapshot.token);
        self.hold_distance = snapshot.hold_distance;
        self.target_rotation_offset = snapshot.target_rotation_offset;
        self.throw_charge = snapshot.throw_charge;

        let err = (snapshot.authoritative_position - body.position).length();
        if err > self.feel.reconciliation_snap_threshold {
            body.position = snapshot.authoritative_position;
            body.velocity = snapshot.authoritative_velocity;
            body.angular_velocity = snapshot.authoritative_angular_velocity;
            self.object_rotation = snapshot.authoritative_rotation.normalize();
            GrabReconcileResult::Snapped {
                error_distance: err,
            }
        } else {
            let alpha = self.feel.reconciliation_blend_alpha.clamp(0.0, 1.0);
            body.position = body.position.lerp(snapshot.authoritative_position, alpha);
            body.velocity = body.velocity.lerp(snapshot.authoritative_velocity, alpha);
            body.angular_velocity = body
                .angular_velocity
                .lerp(snapshot.authoritative_angular_velocity, alpha);
            self.object_rotation = self
                .object_rotation
                .slerp(snapshot.authoritative_rotation.normalize(), alpha);
            GrabReconcileResult::Reconciled {
                error_distance: err,
            }
        }
    }

    /// Export grab tuning parameters as [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        self.feel.to_feel_spec_knobs()
    }

    /// Apply a live [`FeelSpecKnob`] update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        self.feel.apply_knob(key, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Collider3D;

    #[test]
    fn bullet_time_player_immunity_differential_dt_and_ramp() {
        let feel = TimeDilationFeelSpec {
            bullet_time_scale: 0.10,
            default_player_immunity: 0.85,
            ramp_in_rate: 25.0,
            ramp_out_rate: 20.0,
            focus_drain_per_s: 15.0,
            ..TimeDilationFeelSpec::default()
        };
        let mut ctrl = TimeDilationController::new(feel);
        assert!(ctrl.set_bullet_time_active(true));

        let raw_dt = 1.0 / 60.0;
        for _ in 0..30 {
            ctrl.step(raw_dt);
        }

        // Global world scale has smoothly ramped close to 0.10
        assert!(ctrl.current_global_scale < 0.12);
        let world_dt = ctrl.compute_world_dt(raw_dt, Vec3::ZERO);
        let player_dt = ctrl.compute_player_dt(raw_dt, Vec3::ZERO);

        // World runs at ~10% speed while hero with 0.85 immunity runs at ~86.5% speed!
        let world_ratio = world_dt / raw_dt;
        let player_ratio = player_dt / raw_dt;
        assert!(
            world_ratio > 0.09 && world_ratio < 0.13,
            "world_ratio={world_ratio}"
        );
        assert!(
            player_ratio > 0.80 && player_ratio < 0.90,
            "player_ratio={player_ratio}"
        );
        assert!(player_dt > world_dt * 6.0);

        // Full immunity = 100% real-time dt
        let full_immune = TimeEntityConfig::player(1.0);
        let full_dt = ctrl.compute_entity_dt(raw_dt, Vec3::ZERO, &full_immune);
        assert!((full_dt - raw_dt).abs() < 1e-6);

        // Focus meter drained during 0.5s of active bullet-time
        assert!(ctrl.focus_meter < 100.0);

        // Ramp back out smoothly when deactivated
        ctrl.set_bullet_time_active(false);
        for _ in 0..45 {
            ctrl.step(raw_dt);
        }
        assert!(ctrl.current_global_scale > 0.95);
    }

    #[test]
    fn bullet_time_spherical_bubble_and_focus_depletion() {
        let feel = TimeDilationFeelSpec {
            bullet_time_scale: 0.10,
            default_player_immunity: 0.75,
            max_focus_meter: 50.0,
            focus_drain_per_s: 50.0,
            min_activation_focus: 10.0,
            ..TimeDilationFeelSpec::default()
        };
        let mut ctrl = TimeDilationController::new(feel);

        // Localized slice/projectile bubble at (10, 0, 0), radius 4m, core 0.05x speed
        let bubble_id =
            ctrl.spawn_bubble(Vec3::new(10.0, 0.0, 0.0), 4.0, 0.05, 0.5, Some(0.5), None);
        let raw_dt = 0.05;

        // Projectile inside bubble core runs at 5% speed even while global time is 1.0
        let inside_dt = ctrl.compute_world_dt(raw_dt, Vec3::new(10.5, 0.0, 0.0));
        assert!((inside_dt / raw_dt - 0.05).abs() < 1e-4);

        // Projectile in outer falloff shell (dist = 3.0 -> halfway through falloff [2.0..4.0])
        let edge_dt = ctrl.compute_world_dt(raw_dt, Vec3::new(13.0, 0.0, 0.0));
        assert!(edge_dt > inside_dt && edge_dt < raw_dt);

        // Projectile outside bubble runs at normal 1.0 speed
        let outside_dt = ctrl.compute_world_dt(raw_dt, Vec3::new(20.0, 0.0, 0.0));
        assert!((outside_dt - raw_dt).abs() < 1e-6);

        // Player inside bubble with 0.80 immunity moves fast even inside slow dome
        let hero_in_dome = ctrl.compute_entity_dt(
            raw_dt,
            Vec3::new(10.0, 0.0, 0.0),
            &TimeEntityConfig::player(0.8),
        );
        assert!((hero_in_dome / raw_dt - 0.81).abs() < 1e-4);

        // Activate global bullet-time and drain focus to depletion (1.0s > 50 / 50)
        assert!(ctrl.set_bullet_time_active(true));
        let mut depleted = false;
        for _ in 0..25 {
            let summary = ctrl.step(0.05);
            if summary.depleted_this_step {
                depleted = true;
            }
        }
        assert!(depleted);
        assert!(!ctrl.active);
        assert_eq!(ctrl.focus_meter, 0.0);
        // Bubble expired after > 0.5s
        assert!(ctrl.bubbles.is_empty());
        assert!(!ctrl.remove_bubble(bubble_id));
    }

    #[test]
    fn grab_handle_spring_convergence_and_heavy_object_lag() {
        let feel = GrabHandleFeelSpec::default();
        let mut handle = ReplicatedGrabHandle::new(1, feel);

        let body_id = NodeId::new(10, 1).unwrap();
        let mut light_box = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        light_box.mass = 2.0;

        handle
            .try_grab(&light_box, Vec3::ZERO, Quat::IDENTITY)
            .expect("grab light box");

        // Move target hold pose 0.8m to the right and step 60 frames
        let input = GrabInput {
            hold_origin: Vec3::new(0.8, 0.0, 0.0),
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            ..GrabInput::default()
        };

        let dt = 1.0 / 60.0;
        let mut last = None;
        for _ in 0..90 {
            last = Some(handle.step_held_body(dt, &mut light_box, &input, None));
        }
        let res = last.unwrap();
        assert!(res.is_holding);
        assert!(
            (light_box.position - Vec3::new(0.8, 0.0, -2.0)).length() < 0.05,
            "spring PD must converge to target hold position, got {:?}",
            light_box.position
        );

        // Heavy object (45kg) under max_force clamp lags significantly compared to light object (2kg)
        let mut heavy_handle = ReplicatedGrabHandle::new(1, feel);
        let mut heavy_box = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        heavy_box.mass = 45.0;
        heavy_handle
            .try_grab(&heavy_box, Vec3::ZERO, Quat::IDENTITY)
            .expect("grab heavy box");

        let mut light_single = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        light_single.mass = 2.0;
        let mut light_handle = ReplicatedGrabHandle::new(1, feel);
        light_handle
            .try_grab(&light_single, Vec3::ZERO, Quat::IDENTITY)
            .unwrap();

        for _ in 0..10 {
            heavy_handle.step_held_body(dt, &mut heavy_box, &input, None);
            light_handle.step_held_body(dt, &mut light_single, &input, None);
        }
        assert!(
            heavy_box.position.x < light_single.position.x * 0.25,
            "heavy box (x={}) must lag far behind light box (x={})",
            heavy_box.position.x,
            light_single.position.x
        );
    }

    #[test]
    fn grab_handle_overweight_rejection_and_break_distance_release() {
        let feel = GrabHandleFeelSpec {
            max_grab_mass: 30.0,
            break_distance: 2.5,
            ..GrabHandleFeelSpec::default()
        };
        let mut handle = ReplicatedGrabHandle::new(1, feel);
        let body_id = NodeId::new(20, 1).unwrap();

        // 1. Overweight rejection
        let mut boulder = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 1.0 },
        );
        boulder.mass = 75.0;
        let err = handle
            .try_grab(&boulder, Vec3::ZERO, Quat::IDENTITY)
            .expect_err("overweight body must be rejected");
        assert!(matches!(err, GrabError::Overweight { .. }));
        assert!(!handle.is_holding());

        // 2. Break-distance release
        let mut crate_body = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        crate_body.mass = 5.0;
        handle
            .try_grab(&crate_body, Vec3::ZERO, Quat::IDENTITY)
            .expect("grab valid crate");

        // Teleport / yank player origin 5m away (> break_distance 2.5m)
        let far_input = GrabInput {
            hold_origin: Vec3::new(5.0, 0.0, 0.0),
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            ..GrabInput::default()
        };
        let step_res = handle.step_held_body(1.0 / 60.0, &mut crate_body, &far_input, None);
        assert!(!step_res.is_holding);
        assert_eq!(
            step_res.release_reason,
            Some(GrabReleaseReason::BreakDistanceExceeded)
        );
        assert!(!handle.is_holding());
    }

    #[test]
    fn grab_handle_scroll_zoom_6dof_rotation_and_charged_throw_velocity() {
        let feel = GrabHandleFeelSpec::default();
        let mut handle = ReplicatedGrabHandle::new(7, feel);
        let body_id = NodeId::new(30, 1).unwrap();
        let mut prop = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 0.3 },
        );
        prop.mass = 2.0;
        handle.try_grab(&prop, Vec3::ZERO, Quat::IDENTITY).unwrap();

        // Scroll wheel out (+2) and snap rotate +90 deg around Yaw
        let manip_input = GrabInput {
            hold_origin: Vec3::ZERO,
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            scroll_delta: 2.0,
            snap_rotate_90: Some((GrabRotationAxis::Yaw, 1)),
            charging_throw: true,
            ..GrabInput::default()
        };
        let res1 = handle.step_held_body(0.5, &mut prop, &manip_input, None);
        assert!(res1.is_holding);
        assert!((handle.hold_distance - (2.0 + 2.0 * feel.scroll_zoom_step)).abs() < 1e-4);
        assert!((res1.throw_charge - 0.5).abs() < 1e-4);

        // Verify target rotation rotated by 90 degrees around +Y
        let expected_fwd = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2) * Vec3::NEG_Z;
        let actual_fwd = res1.target_rotation * Vec3::NEG_Z;
        assert!((actual_fwd - expected_fwd).length() < 1e-4);

        // Charge to 100% and release throw
        let throw_input = GrabInput {
            hold_origin: Vec3::ZERO,
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            charging_throw: true,
            release_throw: true,
            ..GrabInput::default()
        };
        prop.velocity = Vec3::ZERO;
        let res_throw = handle.step_held_body(0.6, &mut prop, &throw_input, None);
        assert!(!res_throw.is_holding);
        assert_eq!(res_throw.release_reason, Some(GrabReleaseReason::Thrown));
        assert!((res_throw.throw_charge - 1.0).abs() < 1e-4);

        // Full-charge throw velocity matches max_throw_impulse / mass along hold_forward (-Z)
        let expected_speed = feel.max_throw_impulse / prop.mass;
        assert!(
            (-prop.velocity.z - expected_speed).abs() < 1e-3,
            "expected throw speed {expected_speed}, got {}",
            -prop.velocity.z
        );
        assert!(prop.angular_velocity.length() > 0.0);
    }

    #[test]
    fn replicated_grab_authority_tokens_and_lag_reconciliation() {
        let feel = GrabHandleFeelSpec::default();
        let mut arbiter = ServerGrabArbiter::new();
        let body_id = NodeId::new(40, 1).unwrap();
        let mut body = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 0.0, -2.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        body.mass = 4.0;

        let mut client_a = ReplicatedGrabHandle::new(101, feel);
        let mut client_b = ReplicatedGrabHandle::new(202, feel);

        // Client A acquires authoritative token
        let token_a = client_a
            .try_grab_with_arbiter(&mut arbiter, &body, Vec3::ZERO, Quat::IDENTITY)
            .expect("client A grabs first");
        assert_eq!(arbiter.owner_of(body_id), Some(token_a));

        // Client B is rejected because A owns the token
        let err_b = client_b
            .try_grab_with_arbiter(&mut arbiter, &body, Vec3::ZERO, Quat::IDENTITY)
            .expect_err("client B cannot steal active grab");
        assert!(matches!(
            err_b,
            GrabError::AlreadyOwnedByOther {
                owner_client_id: 101
            }
        ));

        // Stale sequence token is rejected
        let stale = GrabOwnershipToken {
            server_sequence: token_a.server_sequence - 1,
            ..token_a
        };
        assert!(matches!(
            arbiter.validate_token(&stale),
            Err(GrabError::StaleToken { .. })
        ));

        // Server snapshot reconciles minor prediction error smoothly, and snaps large divergence
        let mut server_body = body.clone();
        server_body.position = Vec3::new(0.2, 0.0, -2.0);
        let snap_minor = client_a.to_server_snapshot(&server_body).unwrap();
        let rec_minor = client_a.reconcile_server_snapshot(&snap_minor, &mut body);
        assert!(matches!(rec_minor, GrabReconcileResult::Reconciled { .. }));
        assert!(body.position.x > 0.0 && body.position.x < 0.2);

        server_body.position = Vec3::new(2.5, 0.0, -2.0);
        let snap_major = client_a.to_server_snapshot(&server_body).unwrap();
        let rec_major = client_a.reconcile_server_snapshot(&snap_major, &mut body);
        assert!(matches!(rec_major, GrabReconcileResult::Snapped { .. }));
        assert!((body.position - server_body.position).length() < 1e-5);

        // Releasing lets Client B acquire a newer sequence token
        arbiter.release(&token_a).unwrap();
        client_a.clear_hold();
        let token_b = client_b
            .try_grab_with_arbiter(
                &mut arbiter,
                &body,
                Vec3::new(2.5, 0.0, 0.0),
                Quat::IDENTITY,
            )
            .expect("client B acquires after A releases");
        assert!(token_b.server_sequence > token_a.server_sequence);
    }

    #[test]
    fn grab_handle_free_rotation_axis_locks_reset_and_world_step() {
        let feel = GrabHandleFeelSpec::default();
        let mut handle = ReplicatedGrabHandle::new(3, feel);
        handle.disabled_axes = DisabledRotationAxes {
            lock_pitch: true,
            lock_yaw: false,
            lock_roll: false,
        };

        let mut world = PhysicsWorldState::new();
        let body_id = NodeId::new(55, 1).unwrap();
        let mut prop = PhysicsBody3D::new(
            body_id,
            Vec3::new(0.0, 1.0, -2.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        prop.mass = 2.0;
        world.add_body(prop.clone());

        handle
            .try_grab(&prop, Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY)
            .unwrap();

        // Free rotation with locked pitch: only yaw changes
        let free_rot_input = GrabInput {
            hold_origin: Vec3::new(0.0, 1.0, 0.0),
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            rotation_mode_active: true,
            free_rotate_delta: [20.0, 50.0],
            ..GrabInput::default()
        };
        let r1 = handle.step_in_world(1.0 / 60.0, &mut world, &free_rot_input);
        assert!(r1.is_holding);
        assert!(r1.applied_force.length() < 1e-4); // already at target pose
        let fwd_after_yaw = handle.target_rotation_offset * Vec3::NEG_Z;
        assert!(
            fwd_after_yaw.y.abs() < 1e-5,
            "pitch was locked, y={}",
            fwd_after_yaw.y
        );
        assert!(fwd_after_yaw.x.abs() > 0.1, "yaw rotated off -Z");

        // Reset rotation restores identity offset
        let reset_input = GrabInput {
            hold_origin: Vec3::new(0.0, 1.0, 0.0),
            hold_forward: Vec3::NEG_Z,
            hold_up: Vec3::Y,
            reset_rotation: true,
            ..GrabInput::default()
        };
        let r2 = handle.step_in_world(1.0 / 60.0, &mut world, &reset_input);
        assert!(r2.is_holding);
        assert!((handle.target_rotation_offset.dot(Quat::IDENTITY)).abs() > 0.9999);
    }

    #[test]
    fn bullet_time_and_grab_feel_spec_knob_roundtrip() {
        let mut time_ctrl = TimeDilationController::default();
        let time_knobs = time_ctrl.to_feel_spec_knobs();
        assert!(!time_knobs.is_empty());
        assert!(time_ctrl.apply_knob("bullet_time.bullet_time_scale", 0.25));
        assert!((time_ctrl.feel.bullet_time_scale - 0.25).abs() < 1e-5);
        assert!(!time_ctrl.apply_knob("bullet_time.unknown", 1.0));

        let mut grab = ReplicatedGrabHandle::default();
        let grab_knobs = grab.to_feel_spec_knobs();
        assert!(!grab_knobs.is_empty());
        assert!(grab.apply_knob("grab.max_grab_mass", 120.0));
        assert!((grab.feel.max_grab_mass - 120.0).abs() < 1e-5);
        assert!(!grab.apply_knob("grab.unknown", 1.0));
    }
}
