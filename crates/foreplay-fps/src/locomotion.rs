//! Tactical FPS/TPS locomotion: free-form Q/E lean (works outside cover!),
//! momentum-preserving sprint-to-crouch slide with downhill slope acceleration,
//! hurdle/mantle/vault traversal state machine, directional dash, and ladder climb.

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::FpsError;
use crate::finite_math::{
    Fnv1a64, safe_clamp_f32, safe_dt, safe_normalize_vec3, sanitize_f32, sanitize_knob_f64,
    sanitize_vec3,
};

/// Free-form tactical lean direction (available anywhere, not locked to cover).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LeanState {
    #[default]
    None,
    Left,
    Right,
}

/// Traversal obstacle classification mirroring Voyager's `E_TraversalActionType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VaultKind {
    /// Low obstacle crossed in stride (e.g., 0.4m - 1.0m, thin depth).
    Hurdle,
    /// Medium waist-high obstacle vaulted cleanly (1.0m - 1.4m).
    Vault,
    /// Chest-to-head-high ledge pull-up (1.4m - 2.3m).
    Mantle,
}

/// Phase of an active hurdle/vault/mantle maneuver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TraversalPhase {
    Approach,
    Active,
    Exit,
}

/// Analytical geometry probe for obstacle traversal classification.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraversalProbe {
    pub obstacle_height: f32,
    pub obstacle_depth: f32,
    #[serde(with = "crate::serde_vec3")]
    pub target_ledge_pos: Vec3,
    pub has_top_clearance: bool,
}

impl TraversalProbe {
    /// Classifies an obstacle into `Hurdle`, `Vault`, or `Mantle` (or `None` if impassable).
    pub fn classify(&self) -> Option<VaultKind> {
        if !self.has_top_clearance
            || !self.obstacle_height.is_finite()
            || !self.obstacle_depth.is_finite()
            || !self.target_ledge_pos.is_finite()
            || self.obstacle_depth < 0.0
            || self.obstacle_height < 0.35
            || self.obstacle_height > 2.35
        {
            return None;
        }
        if self.obstacle_height <= 1.0 && self.obstacle_depth <= 0.75 {
            Some(VaultKind::Hurdle)
        } else if self.obstacle_height <= 1.45 {
            Some(VaultKind::Vault)
        } else {
            Some(VaultKind::Mantle)
        }
    }
}

/// Active tactical locomotion state machine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LocomotionMode {
    Grounded {
        sprinting: bool,
        crouched: bool,
    },
    Sliding {
        elapsed: f32,
        #[serde(with = "crate::serde_vec3")]
        velocity: Vec3,
    },
    Traversing {
        kind: VaultKind,
        phase: TraversalPhase,
        progress: f32,
        #[serde(with = "crate::serde_vec3")]
        start_pos: Vec3,
        #[serde(with = "crate::serde_vec3")]
        target_pos: Vec3,
    },
    Dashing {
        elapsed: f32,
        #[serde(with = "crate::serde_vec3")]
        direction: Vec3,
    },
    LadderClimbing {
        ladder_id: u64,
        height: f32,
        max_height: f32,
    },
}

impl Default for LocomotionMode {
    fn default() -> Self {
        Self::Grounded {
            sprinting: false,
            crouched: false,
        }
    }
}

/// Tunable tactical locomotion parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacticalLocomotionConfig {
    pub walk_speed: f32,
    pub sprint_speed: f32,
    pub crouch_speed: f32,
    /// Maximum camera roll angle when leaning (degrees).
    pub lean_max_roll_deg: f32,
    /// Maximum lateral camera/spine shift when leaning (meters).
    pub lean_max_lateral_offset: f32,
    /// Lean blend speed (alpha per second).
    pub lean_speed: f32,
    /// Minimum horizontal speed required to initiate a sprint-to-crouch slide.
    pub slide_min_entry_speed: f32,
    /// Initial impulse boost applied on slide entry (m/s).
    pub slide_entry_boost: f32,
    /// Flat-ground friction deceleration while sliding (m/s^2).
    pub slide_friction: f32,
    /// Downhill slope acceleration multiplier (m/s^2 at 90 deg, scaled by sin(slope)).
    pub slide_slope_accel: f32,
    /// Maximum slide speed cap (m/s).
    pub slide_max_speed: f32,
    /// Speed below which slide exits into crouch.
    pub slide_exit_speed: f32,
    /// Traversal duration in seconds for Hurdle/Vault/Mantle.
    pub vault_duration: f32,
    /// Dash impulse speed (m/s).
    pub dash_speed: f32,
    /// Dash active duration (s).
    pub dash_duration: f32,
    /// Dash cooldown (s).
    pub dash_cooldown: f32,
    /// Vertical ladder climb speed (m/s).
    pub ladder_climb_speed: f32,
}

impl Default for TacticalLocomotionConfig {
    fn default() -> Self {
        Self {
            walk_speed: 4.5,
            sprint_speed: 7.5,
            crouch_speed: 2.6,
            lean_max_roll_deg: 14.0,
            lean_max_lateral_offset: 0.35,
            lean_speed: 10.0,
            slide_min_entry_speed: 5.5,
            slide_entry_boost: 2.2,
            slide_friction: 5.0,
            slide_slope_accel: 22.0,
            slide_max_speed: 14.0,
            slide_exit_speed: 2.5,
            vault_duration: 0.45,
            dash_speed: 15.0,
            dash_duration: 0.18,
            dash_cooldown: 1.5,
            ladder_climb_speed: 3.2,
        }
    }
}

/// Per-tick input for `TacticalLocomotion::tick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionInput {
    /// Desired horizontal movement direction in world XZ (normalized or zero).
    #[serde(with = "crate::serde_vec3")]
    pub move_dir: Vec3,
    /// Vertical climb input in `[-1.0, 1.0]` when on a ladder.
    pub climb_axis: f32,
    pub sprint_held: bool,
    pub crouch_pressed: bool,
    pub jump_pressed: bool,
    pub dash_pressed: bool,
    pub lean_request: LeanState,
    /// Surface normal of the ground directly under the player (defaults to `Vec3::Y`).
    #[serde(with = "crate::serde_vec3")]
    pub ground_normal: Vec3,
    /// Wall clearance scale `[0.0, 1.0]` for left/right lean.
    pub lean_clearance_left: f32,
    pub lean_clearance_right: f32,
}

impl LocomotionInput {
    /// Helper with flat ground normal and full lean clearance.
    pub fn flat() -> Self {
        Self {
            ground_normal: Vec3::Y,
            lean_clearance_left: 1.0,
            lean_clearance_right: 1.0,
            ..Self::default()
        }
    }
}

/// Deterministic tactical locomotion component.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacticalLocomotion {
    pub config: TacticalLocomotionConfig,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    pub mode: LocomotionMode,
    pub lean: LeanState,
    /// Smooth lean factor in `[-1.0, 1.0]` (`-1.0` = full left, `+1.0` = full right).
    pub lean_alpha: f32,
    pub dash_cooldown_remaining: f32,
}

impl Default for TacticalLocomotion {
    fn default() -> Self {
        Self::new(TacticalLocomotionConfig::default())
    }
}

impl TacticalLocomotion {
    /// Creates a new tactical locomotion component at the origin.
    pub fn new(config: TacticalLocomotionConfig) -> Self {
        Self {
            config,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            mode: LocomotionMode::default(),
            lean: LeanState::None,
            lean_alpha: 0.0,
            dash_cooldown_remaining: 0.0,
        }
    }

    /// Attempts to start a hurdle, vault, or mantle maneuver from a `TraversalProbe`.
    pub fn try_start_traversal(&mut self, probe: TraversalProbe) -> Option<VaultKind> {
        let kind = probe.classify()?;
        self.position = sanitize_vec3(self.position, Vec3::ZERO);
        self.mode = LocomotionMode::Traversing {
            kind,
            phase: TraversalPhase::Approach,
            progress: 0.0,
            start_pos: self.position,
            target_pos: probe.target_ledge_pos,
        };
        self.velocity = Vec3::ZERO;
        Some(kind)
    }

    /// Attaches the character to a vertical ladder.
    pub fn attach_ladder(&mut self, ladder_id: u64, start_height: f32, max_height: f32) {
        let max_height = sanitize_f32(max_height, 0.5).max(0.5);
        let height = safe_clamp_f32(start_height, 0.0, max_height, 0.0);
        self.mode = LocomotionMode::LadderClimbing {
            ladder_id,
            height,
            max_height,
        };
        self.velocity = Vec3::ZERO;
    }

    /// Current procedural camera roll angle from free-form lean (degrees).
    pub fn lean_roll_deg(&self) -> f32 {
        sanitize_f32(self.lean_alpha, 0.0) * sanitize_f32(self.config.lean_max_roll_deg, 14.0)
    }

    /// Current lateral camera/spine shift from free-form lean (meters).
    pub fn lean_lateral_offset(&self) -> f32 {
        sanitize_f32(self.lean_alpha, 0.0) * sanitize_f32(self.config.lean_max_lateral_offset, 0.35)
    }

    /// True if the player's stance is crouched or sliding (used by `PerspectiveRig`).
    pub fn is_low_stance(&self) -> bool {
        matches!(
            self.mode,
            LocomotionMode::Grounded { crouched: true, .. } | LocomotionMode::Sliding { .. }
        )
    }

    /// Advances the tactical locomotion state machine by `dt`.
    pub fn tick(&mut self, dt: f32, input: LocomotionInput) {
        self.position = sanitize_vec3(self.position, Vec3::ZERO);
        self.velocity = sanitize_vec3(self.velocity, Vec3::ZERO);
        self.lean_alpha = safe_clamp_f32(self.lean_alpha, -1.0, 1.0, 0.0);
        self.dash_cooldown_remaining = sanitize_f32(self.dash_cooldown_remaining, 0.0).max(0.0);

        let dt = safe_dt(dt, 0.1);
        if dt <= 0.0 {
            return;
        }

        self.dash_cooldown_remaining = (self.dash_cooldown_remaining - dt).max(0.0);

        // 1. Free-form lean update (works anywhere outside cover, clamped by wall clearance).
        self.lean = input.lean_request;
        let target_lean = match self.lean {
            LeanState::None => 0.0,
            LeanState::Left => -safe_clamp_f32(input.lean_clearance_left, 0.0, 1.0, 0.0),
            LeanState::Right => safe_clamp_f32(input.lean_clearance_right, 0.0, 1.0, 0.0),
        };
        let lean_speed = sanitize_f32(self.config.lean_speed, 10.0).max(0.0);
        let lean_step = safe_clamp_f32(lean_speed * dt, 0.0, 1.0, 0.0);
        self.lean_alpha += (target_lean - self.lean_alpha) * lean_step;
        if (self.lean_alpha - target_lean).abs() < 1e-4 {
            self.lean_alpha = target_lean;
        }

        let ground_normal =
            if input.ground_normal.is_finite() && input.ground_normal.length_squared() > 1e-4 {
                safe_normalize_vec3(input.ground_normal, Vec3::Y)
            } else {
                Vec3::Y
            };

        let walk_speed = sanitize_f32(self.config.walk_speed, 4.5).max(0.0);
        let sprint_speed = sanitize_f32(self.config.sprint_speed, 7.5).max(0.0);
        let crouch_speed = sanitize_f32(self.config.crouch_speed, 2.6).max(0.0);
        let slide_min_entry = sanitize_f32(self.config.slide_min_entry_speed, 5.5).max(0.0);
        let slide_entry_boost = sanitize_f32(self.config.slide_entry_boost, 2.2).max(0.0);
        let slide_friction = sanitize_f32(self.config.slide_friction, 5.0).max(0.0);
        let slide_slope_accel = sanitize_f32(self.config.slide_slope_accel, 22.0).max(0.0);
        let slide_max_speed = sanitize_f32(self.config.slide_max_speed, 14.0).max(0.1);
        let slide_exit_speed = sanitize_f32(self.config.slide_exit_speed, 2.5).max(0.0);
        let dash_speed = sanitize_f32(self.config.dash_speed, 15.0).max(0.0);
        let dash_duration = sanitize_f32(self.config.dash_duration, 0.18).max(1e-3);
        let dash_cooldown = sanitize_f32(self.config.dash_cooldown, 1.5).max(0.0);
        let ladder_climb_speed = sanitize_f32(self.config.ladder_climb_speed, 3.2).max(0.0);

        // 2. Mode state machine.
        match self.mode.clone() {
            LocomotionMode::Grounded {
                sprinting: _,
                crouched,
            } => {
                // Dash trigger.
                if input.dash_pressed && self.dash_cooldown_remaining <= 0.0 {
                    let dash_dir = safe_normalize_vec3(input.move_dir, Vec3::Z);
                    self.mode = LocomotionMode::Dashing {
                        elapsed: 0.0,
                        direction: dash_dir,
                    };
                    self.velocity = dash_dir * dash_speed;
                    self.dash_cooldown_remaining = dash_cooldown;
                    let next_pos = self.position + self.velocity * dt;
                    if next_pos.is_finite() {
                        self.position = next_pos;
                    }
                    return;
                }

                // Sprint-to-crouch slide trigger.
                let horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
                let horiz_speed = sanitize_f32(horiz.length(), 0.0);
                if input.crouch_pressed && horiz_speed >= slide_min_entry {
                    let dir = safe_normalize_vec3(horiz, Vec3::ZERO);
                    let slide_speed = (horiz_speed + slide_entry_boost).min(slide_max_speed);
                    let slide_vel = dir * slide_speed;
                    self.velocity = slide_vel;
                    self.mode = LocomotionMode::Sliding {
                        elapsed: 0.0,
                        velocity: slide_vel,
                    };
                    let next_pos = self.position + self.velocity * dt;
                    if next_pos.is_finite() {
                        self.position = next_pos;
                    }
                    return;
                }

                let next_crouched = if input.crouch_pressed {
                    !crouched
                } else {
                    crouched
                };
                let next_sprinting = input.sprint_held && !next_crouched;
                let target_speed = if next_crouched {
                    crouch_speed
                } else if next_sprinting {
                    sprint_speed
                } else {
                    walk_speed
                };
                let dir = safe_normalize_vec3(
                    Vec3::new(input.move_dir.x, 0.0, input.move_dir.z),
                    Vec3::ZERO,
                );
                self.velocity = dir * target_speed;
                let next_pos = self.position + self.velocity * dt;
                if next_pos.is_finite() {
                    self.position = next_pos;
                }
                self.mode = LocomotionMode::Grounded {
                    sprinting: next_sprinting,
                    crouched: next_crouched,
                };
            }

            LocomotionMode::Sliding { elapsed, velocity } => {
                let elapsed = sanitize_f32(elapsed, 0.0).max(0.0);
                let mut velocity = sanitize_vec3(velocity, Vec3::ZERO);
                if input.jump_pressed {
                    self.mode = LocomotionMode::Grounded {
                        sprinting: true,
                        crouched: false,
                    };
                    let next_pos = self.position + velocity * dt;
                    if next_pos.is_finite() {
                        self.position = next_pos;
                    }
                    return;
                }

                // Compute downhill vector by projecting gravity onto the slope plane.
                let gravity_dir = Vec3::NEG_Y;
                let slope_tangent = gravity_dir - gravity_dir.dot(ground_normal) * ground_normal;
                let slope_sin = sanitize_f32(slope_tangent.length(), 0.0);
                if slope_sin > 1e-4 {
                    let downhill_dir = safe_normalize_vec3(slope_tangent, Vec3::ZERO);
                    velocity += downhill_dir * (slide_slope_accel * slope_sin * dt);
                }

                // Apply slide friction opposing velocity.
                let speed = sanitize_f32(velocity.length(), 0.0);
                if speed > 1e-4 {
                    let friction_drop = slide_friction * dt;
                    let new_speed =
                        safe_clamp_f32(speed - friction_drop, 0.0, slide_max_speed, 0.0);
                    velocity = safe_normalize_vec3(velocity, Vec3::ZERO) * new_speed;
                }

                self.velocity = sanitize_vec3(velocity, Vec3::ZERO);
                let next_pos = self.position + self.velocity * dt;
                if next_pos.is_finite() {
                    self.position = next_pos;
                }

                if self.velocity.length() < slide_exit_speed {
                    self.mode = LocomotionMode::Grounded {
                        sprinting: false,
                        crouched: true,
                    };
                } else {
                    self.mode = LocomotionMode::Sliding {
                        elapsed: elapsed + dt,
                        velocity: self.velocity,
                    };
                }
            }

            LocomotionMode::Traversing {
                kind,
                phase: _,
                progress,
                start_pos,
                target_pos,
            } => {
                let start_pos = sanitize_vec3(start_pos, self.position);
                let target_pos = sanitize_vec3(target_pos, start_pos);
                let progress = safe_clamp_f32(progress, 0.0, 1.0, 0.0);
                let dur = sanitize_f32(self.config.vault_duration, 0.45).max(0.05);
                let next_progress = safe_clamp_f32(progress + dt / dur, 0.0, 1.0, 1.0);
                // Smoothstep interpolation with slight vertical arc.
                let t = next_progress * next_progress * (3.0 - 2.0 * next_progress);
                let mut pos = start_pos.lerp(target_pos, t);
                let arc_height = match kind {
                    VaultKind::Hurdle => 0.35,
                    VaultKind::Vault => 0.45,
                    VaultKind::Mantle => 0.25,
                };
                pos.y += (core::f32::consts::PI * next_progress).sin() * arc_height;
                self.position = sanitize_vec3(pos, target_pos);

                let next_phase = if next_progress < 0.2 {
                    TraversalPhase::Approach
                } else if next_progress < 0.85 {
                    TraversalPhase::Active
                } else {
                    TraversalPhase::Exit
                };

                if next_progress >= 1.0 {
                    self.position = target_pos;
                    self.mode = LocomotionMode::Grounded {
                        sprinting: false,
                        crouched: false,
                    };
                } else {
                    self.mode = LocomotionMode::Traversing {
                        kind,
                        phase: next_phase,
                        progress: next_progress,
                        start_pos,
                        target_pos,
                    };
                }
            }

            LocomotionMode::Dashing { elapsed, direction } => {
                let elapsed = sanitize_f32(elapsed, 0.0).max(0.0);
                let direction = safe_normalize_vec3(direction, Vec3::Z);
                let next_elapsed = elapsed + dt;
                self.velocity = direction * dash_speed;
                let next_pos = self.position + self.velocity * dt;
                if next_pos.is_finite() {
                    self.position = next_pos;
                }
                if next_elapsed >= dash_duration {
                    self.mode = LocomotionMode::Grounded {
                        sprinting: input.sprint_held,
                        crouched: false,
                    };
                } else {
                    self.mode = LocomotionMode::Dashing {
                        elapsed: next_elapsed,
                        direction,
                    };
                }
            }

            LocomotionMode::LadderClimbing {
                ladder_id,
                height,
                max_height,
            } => {
                let max_height = sanitize_f32(max_height, 0.5).max(0.5);
                let height = safe_clamp_f32(height, 0.0, max_height, 0.0);
                if input.jump_pressed {
                    self.mode = LocomotionMode::Grounded {
                        sprinting: false,
                        crouched: false,
                    };
                    return;
                }
                let climb_axis = safe_clamp_f32(input.climb_axis, -1.0, 1.0, 0.0);
                let delta_y = climb_axis * ladder_climb_speed * dt;
                let next_height = height + delta_y;
                let next_pos_y = self.position.y + delta_y;
                if next_pos_y.is_finite() {
                    self.position.y = next_pos_y;
                }
                if next_height >= max_height || next_height < 0.0 {
                    self.mode = LocomotionMode::Grounded {
                        sprinting: false,
                        crouched: false,
                    };
                } else {
                    self.mode = LocomotionMode::LadderClimbing {
                        ladder_id,
                        height: next_height,
                        max_height,
                    };
                }
            }
        }
    }

    /// Canonical 64-bit FNV-1a state digest for deterministic rollback & oracle tracing.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_vec3(self.position);
        h.write_vec3(self.velocity);
        h.write_u8(match self.lean {
            LeanState::None => 0,
            LeanState::Left => 1,
            LeanState::Right => 2,
        });
        h.write_f32(self.lean_alpha);
        h.write_f32(self.dash_cooldown_remaining);
        match &self.mode {
            LocomotionMode::Grounded {
                sprinting,
                crouched,
            } => {
                h.write_u8(0);
                h.write_bool(*sprinting);
                h.write_bool(*crouched);
            }
            LocomotionMode::Sliding { elapsed, velocity } => {
                h.write_u8(1);
                h.write_f32(*elapsed);
                h.write_vec3(*velocity);
            }
            LocomotionMode::Traversing {
                kind,
                phase,
                progress,
                start_pos,
                target_pos,
            } => {
                h.write_u8(2);
                h.write_u8(match kind {
                    VaultKind::Hurdle => 0,
                    VaultKind::Vault => 1,
                    VaultKind::Mantle => 2,
                });
                h.write_u8(match phase {
                    TraversalPhase::Approach => 0,
                    TraversalPhase::Active => 1,
                    TraversalPhase::Exit => 2,
                });
                h.write_f32(*progress);
                h.write_vec3(*start_pos);
                h.write_vec3(*target_pos);
            }
            LocomotionMode::Dashing { elapsed, direction } => {
                h.write_u8(3);
                h.write_f32(*elapsed);
                h.write_vec3(*direction);
            }
            LocomotionMode::LadderClimbing {
                ladder_id,
                height,
                max_height,
            } => {
                h.write_u8(4);
                h.write_u64(*ladder_id);
                h.write_f32(*height);
                h.write_f32(*max_height);
            }
        }
        h.finish()
    }

    /// Exports live-tunable `FeelSpecKnob` descriptors for locomotion tuning.
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "locomotion.lean_max_roll_deg".into(),
                intent: "Camera roll angle at full free-form tactical lean".into(),
                unit: "deg".into(),
                min: 0.0,
                max: 25.0,
                default_value: f64::from(self.config.lean_max_roll_deg),
            },
            FeelSpecKnob {
                key: "locomotion.slide_entry_boost".into(),
                intent: "Initial velocity impulse when entering sprint-to-crouch slide".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 8.0,
                default_value: f64::from(self.config.slide_entry_boost),
            },
            FeelSpecKnob {
                key: "locomotion.slide_slope_accel".into(),
                intent: "Downhill slope acceleration during tactical slide".into(),
                unit: "m/s^2".into(),
                min: 0.0,
                max: 45.0,
                default_value: f64::from(self.config.slide_slope_accel),
            },
            FeelSpecKnob {
                key: "locomotion.dash_speed".into(),
                intent: "Directional dash impulse speed".into(),
                unit: "m/s".into(),
                min: 5.0,
                max: 30.0,
                default_value: f64::from(self.config.dash_speed),
            },
        ]
    }

    /// Applies a `FeelSpecKnob` override by key.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        match key {
            "locomotion.lean_max_roll_deg" => {
                self.config.lean_max_roll_deg =
                    sanitize_knob_f64(value, 0.0, 25.0, self.config.lean_max_roll_deg);
            }
            "locomotion.slide_entry_boost" => {
                self.config.slide_entry_boost =
                    sanitize_knob_f64(value, 0.0, 8.0, self.config.slide_entry_boost);
            }
            "locomotion.slide_slope_accel" => {
                self.config.slide_slope_accel =
                    sanitize_knob_f64(value, 0.0, 45.0, self.config.slide_slope_accel);
            }
            "locomotion.dash_speed" => {
                self.config.dash_speed =
                    sanitize_knob_f64(value, 5.0, 30.0, self.config.dash_speed);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}
