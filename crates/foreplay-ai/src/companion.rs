//! Companion Squad AI & Tactical Formation Controller (`MPL-2.0`).
//!
//! Clean-room Rust port of Unreal `CompanionComponent` (`BP_CompanionComp`,
//! `AIC_CompanionController_Humanoid`, `BP_Companion_Humanoid_Base`, `BPI_Companion`)
//! and `Multipla4529*` (`MAUT_AttributeSet` downed-health / movement-speed attributes).
//!
//! Provides deterministic, rollback-ready squad AI primitives:
//! - [`SquadFormation`] (`Wedge`, `LineAbreast`, `Column`, `ProtectiveCircle`) computing
//!   world-space slot targets relative to leader position and forward yaw.
//! - [`CompanionCommand`] (`FollowLeader`, `HoldPosition`, `MoveToLocation`, `FocusTarget`,
//!   `InteractObject`, `ReviveLeader`) with `previous_command` preservation.
//! - Smooth speed matching across walk/jog/sprint gaits with Schmitt-trigger leash catch-up
//!   hysteresis and an obstructed/extreme-distance unstuck teleport gate.
//! - Downed-leader emergency override that preempts non-critical orders to execute
//!   [`CompanionCommand::ReviveLeader`] (`revive_progress` in `0.0..=1.0`).
//! - `FeelSpecKnob` exports and bit-exact `serde` state.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::TAU;

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f32, mix_u8, mix_u64, mix_usize, mix_vec3, safe_clamp_f32, safe_dt,
    sanitize_f32, sanitize_vec3,
};
use crate::serde_math;

/// Computes a horizontal unit forward vector on the XZ plane from a Y-up yaw angle (radians).
///
/// Matches Bevy's Y-up right-handed coordinate convention where `yaw = 0.0` faces `Vec3::NEG_Z`
/// and positive yaw rotates counter-clockwise around `+Y` (`+FRAC_PI_2` faces `Vec3::NEG_X`).
#[inline]
pub fn forward_from_yaw(yaw_radians: f32) -> Vec3 {
    let yaw = if yaw_radians.is_finite() {
        yaw_radians
    } else {
        0.0
    };
    Vec3::new(-yaw.sin(), 0.0, -yaw.cos())
}

/// Extracts the Y-up yaw angle (radians) from a horizontal forward direction vector.
///
/// Inverse of [`forward_from_yaw`]; returns `0.0` for degenerate/zero horizontal vectors.
#[inline]
pub fn yaw_from_forward(forward: Vec3) -> f32 {
    let horiz_sq = forward.x * forward.x + forward.z * forward.z;
    if !horiz_sq.is_finite() || horiz_sq <= 1e-8 {
        return 0.0;
    }
    (-forward.x).atan2(-forward.z)
}

#[inline]
fn move_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    let cur = sanitize_f32(current, 0.0);
    let tgt = sanitize_f32(target, 0.0);
    let delta = sanitize_f32(max_delta, 0.0).max(0.0);
    let diff = tgt - cur;
    if !diff.is_finite() || diff.abs() <= delta {
        tgt
    } else {
        cur + diff.signum() * delta
    }
}

/// Companion locomotion class.
///
/// Mirrors `E_CompanionClass` (`Humanoid`, `Ground`, `Flying`, `Swimming`) from `CompanionComponent`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CompanionArchetype {
    #[default]
    Humanoid,
    Ground,
    Flying,
    Swimming,
}

/// Companion combat stance.
///
/// Mirrors `E_Companion_BattleState` (`Neutral`, `Passive`, `Flee`, `Aggressive`) from `CompanionComponent`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CompanionStance {
    #[default]
    Neutral,
    Passive,
    Flee,
    Aggressive,
}

/// Locomotion gait tier used for animation blendspace selection and speed matching.
///
/// Mirrors `E_AIExample_MovementSpeeds` / `SetSpeed_BPI` in `CompanionComponent` and
/// `MovementSpeed` in `MAUT_AttributeSet`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CompanionGait {
    #[default]
    Idle,
    Walk,
    Jog,
    Sprint,
    CatchUpSprint,
}

/// Tactical squad formation geometry relative to the leader's position and forward yaw.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SquadFormation {
    /// Symmetric V-chevron trailing behind the leader (`slot 0` left-rear, `slot 1` right-rear, ...).
    #[default]
    Wedge,
    /// Lateral skirmish line flanking left and right abreast of the leader.
    LineAbreast,
    /// Single-file stack trailing behind the leader.
    Column,
    /// 360-degree protective perimeter evenly spaced around the leader.
    ProtectiveCircle,
}

impl SquadFormation {
    /// Computes local `(right_offset, forward_offset)` in meters for `slot_index` in a squad of
    /// `squad_size` companions.
    pub fn local_offset(
        self,
        slot_index: usize,
        squad_size: usize,
        follow_distance: f32,
        spacing: f32,
    ) -> (f32, f32) {
        let follow = sanitize_f32(follow_distance, 0.25).max(0.25);
        let space = sanitize_f32(spacing, 0.25).max(0.25);
        let count = squad_size.max(1);

        let (right, forward) = match self {
            Self::Wedge => {
                let rank = (slot_index / 2) + 1;
                let side = if slot_index.is_multiple_of(2) {
                    -1.0
                } else {
                    1.0
                };
                let right = side * (rank as f32) * space;
                let forward = -(follow + ((rank - 1) as f32) * space);
                (right, forward)
            }
            Self::LineAbreast => {
                let rank = (slot_index / 2) + 1;
                let side = if slot_index.is_multiple_of(2) {
                    -1.0
                } else {
                    1.0
                };
                let right = side * (rank as f32) * space;
                (right, 0.0)
            }
            Self::Column => {
                let forward = -(follow + (slot_index as f32) * space);
                (0.0, forward)
            }
            Self::ProtectiveCircle => {
                let radius = follow.max(space);
                let idx = slot_index % count;
                let angle = (idx as f32) * TAU / (count as f32);
                let right = angle.sin() * radius;
                let forward = angle.cos() * radius;
                (right, forward)
            }
        };
        (sanitize_f32(right, 0.0), sanitize_f32(forward, -follow))
    }

    /// Computes the world-space formation slot position relative to `leader_position` and
    /// `leader_yaw_radians` (Y-up, `0.0` = `Vec3::NEG_Z` forward).
    pub fn compute_slot_world_position(
        self,
        leader_position: Vec3,
        leader_yaw_radians: f32,
        slot_index: usize,
        squad_size: usize,
        follow_distance: f32,
        spacing: f32,
    ) -> Vec3 {
        let leader_pos = sanitize_vec3(leader_position, Vec3::ZERO);
        let forward = forward_from_yaw(leader_yaw_radians);
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let (right_offset, forward_offset) =
            self.local_offset(slot_index, squad_size, follow_distance, spacing);
        sanitize_vec3(
            leader_pos + right * right_offset + forward * forward_offset,
            leader_pos,
        )
    }

    /// Computes world-space slot positions for every companion `0..squad_size`.
    pub fn compute_squad_slots(
        self,
        leader_position: Vec3,
        leader_yaw_radians: f32,
        squad_size: usize,
        follow_distance: f32,
        spacing: f32,
    ) -> Vec<Vec3> {
        (0..squad_size)
            .map(|idx| {
                self.compute_slot_world_position(
                    leader_position,
                    leader_yaw_radians,
                    idx,
                    squad_size,
                    follow_distance,
                    spacing,
                )
            })
            .collect()
    }
}

/// High-level squad orders issued to a [`CompanionController`].
///
/// Mirrors `E_CompanionMode` & `BPI_Companion` order verbs (`SetFollow_BPI`, `SetWaitHere_BPI`,
/// `SetMoveTo_BPI`, `SetFocus`, `InteractWith_BPI`, `SetRevivePlayer_BPI`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum CompanionCommand {
    /// Follow the squad leader in the active [`SquadFormation`].
    #[default]
    FollowLeader,
    /// Hold a fixed world-space anchor without trailing the leader.
    HoldPosition(#[serde(with = "serde_math::vec3")] Vec3),
    /// Move to a specific world-space location.
    MoveToLocation(#[serde(with = "serde_math::vec3")] Vec3),
    /// Move into engagement range of and focus a target entity.
    FocusTarget(EntityId),
    /// Move to and interact with a world object entity.
    InteractObject(EntityId),
    /// Emergency override order: sprint to the downed leader and channel revive.
    ReviveLeader,
}

impl CompanionCommand {
    /// Returns `true` for emergency/critical orders that must not be preempted.
    #[inline]
    pub const fn is_critical(&self) -> bool {
        matches!(self, Self::ReviveLeader)
    }
}

/// Snapshot of the squad leader's kinematic and health state for one simulation tick.
///
/// Mirrors player state read from `BPI_Companion_Player` and `MAUT_AttributeSet`
/// (`CrawlingHealth` / downed state and `MovementSpeed`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeaderState {
    pub entity_id: EntityId,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    /// Facing yaw in radians around `+Y` (`0.0` = `Vec3::NEG_Z`).
    pub yaw_radians: f32,
    /// Current leader ground speed in meters per second.
    pub speed_mps: f32,
    /// `true` when the leader is downed/crawling and requires emergency revival.
    pub downed: bool,
}

impl Default for LeaderState {
    fn default() -> Self {
        Self {
            entity_id: EntityId(1),
            position: Vec3::ZERO,
            yaw_radians: 0.0,
            speed_mps: 0.0,
            downed: false,
        }
    }
}

impl LeaderState {
    /// Creates a [`LeaderState`] with explicit yaw angle in radians.
    pub fn new(
        entity_id: EntityId,
        position: Vec3,
        yaw_radians: f32,
        speed_mps: f32,
        downed: bool,
    ) -> Self {
        Self {
            entity_id,
            position: sanitize_vec3(position, Vec3::ZERO),
            yaw_radians: sanitize_f32(yaw_radians, 0.0),
            speed_mps: sanitize_f32(speed_mps, 0.0).max(0.0),
            downed,
        }
    }

    /// Creates a [`LeaderState`] by deriving yaw from a world-space forward vector.
    pub fn from_forward(
        entity_id: EntityId,
        position: Vec3,
        forward: Vec3,
        speed_mps: f32,
        downed: bool,
    ) -> Self {
        Self {
            entity_id,
            position: sanitize_vec3(position, Vec3::ZERO),
            yaw_radians: yaw_from_forward(forward),
            speed_mps: sanitize_f32(speed_mps, 0.0).max(0.0),
            downed,
        }
    }
}

/// Parametric tuning configuration for [`CompanionController`] with `FeelSpecKnob` export.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompanionConfig {
    /// Longitudinal stand-off distance (meters) behind the leader for trailing formations.
    pub follow_distance: f32,
    /// Lateral/longitudinal spacing (meters) between companion slots.
    pub formation_spacing: f32,
    /// Inner radius (meters) at which the companion considers its slot reached.
    pub arrival_stop_radius: f32,
    /// Outer hysteresis radius (meters) before a stationary companion resumes moving.
    pub resume_move_radius: f32,
    /// Nominal walk speed (m/s).
    pub walk_speed_mps: f32,
    /// Nominal jog speed (m/s).
    pub jog_speed_mps: f32,
    /// Nominal sprint speed (m/s).
    pub sprint_speed_mps: f32,
    /// Catch-up sprint speed (m/s) when leash catch-up hysteresis is active.
    pub catchup_speed_mps: f32,
    /// Maximum linear speed slew rate (m/s^2) for smooth speed matching.
    pub acceleration_mps2: f32,
    /// Proportional slot-closure gain (`s^-1`) added to leader speed when trailing.
    pub closure_gain: f32,
    /// Slot error distance (meters) that engages leash catch-up sprint.
    pub catchup_enter_distance: f32,
    /// Slot error distance (meters) below which leash catch-up sprint disengages.
    pub catchup_exit_distance: f32,
    /// Extreme leash distance (meters) that immediately opens the unstuck teleport gate.
    pub extreme_leash_teleport_distance: f32,
    /// Minimum progress speed (m/s) expected while moving before counting toward stuck timer.
    pub stuck_progress_threshold_mps: f32,
    /// Continuous obstructed/stuck duration (seconds) before triggering unstuck teleport.
    pub stuck_teleport_delay_secs: f32,
    /// Cooldown (seconds) between consecutive unstuck teleports.
    pub teleport_cooldown_secs: f32,
    /// Stand-off range (meters) within which the companion can channel leader revive.
    pub revive_range: f32,
    /// Channel duration (seconds) required to complete leader revive (`0.0..=1.0`).
    pub revive_duration_secs: f32,
    /// Stand-off engagement range (meters) for [`CompanionCommand::FocusTarget`].
    pub focus_engage_range: f32,
    /// Interaction range (meters) for [`CompanionCommand::InteractObject`].
    pub interact_range: f32,
}

impl Default for CompanionConfig {
    fn default() -> Self {
        Self {
            follow_distance: 2.5,
            formation_spacing: 2.2,
            arrival_stop_radius: 0.35,
            resume_move_radius: 0.75,
            walk_speed_mps: 2.2,
            jog_speed_mps: 4.5,
            sprint_speed_mps: 7.2,
            catchup_speed_mps: 9.5,
            acceleration_mps2: 18.0,
            closure_gain: 1.2,
            catchup_enter_distance: 8.0,
            catchup_exit_distance: 3.5,
            extreme_leash_teleport_distance: 35.0,
            stuck_progress_threshold_mps: 0.15,
            stuck_teleport_delay_secs: 3.0,
            teleport_cooldown_secs: 2.0,
            revive_range: 1.8,
            revive_duration_secs: 3.0,
            focus_engage_range: 2.0,
            interact_range: 1.6,
        }
    }
}

impl CompanionConfig {
    /// Exports companion tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        let d = Self::default();
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.companion.follow_distance"),
                intent: "Longitudinal stand-off distance behind squad leader".to_string(),
                unit: "meters".to_string(),
                min: 0.5,
                max: 20.0,
                default_value: f64::from(sanitize_f32(self.follow_distance, d.follow_distance)),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.formation_spacing"),
                intent: "Spacing between squad companion formation slots".to_string(),
                unit: "meters".to_string(),
                min: 0.5,
                max: 15.0,
                default_value: f64::from(sanitize_f32(self.formation_spacing, d.formation_spacing)),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.walk_speed_mps"),
                intent: "Companion baseline walk speed".to_string(),
                unit: "m/s".to_string(),
                min: 0.5,
                max: 10.0,
                default_value: f64::from(sanitize_f32(self.walk_speed_mps, d.walk_speed_mps)),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.sprint_speed_mps"),
                intent: "Companion sprint speed for combat and rapid repositioning".to_string(),
                unit: "m/s".to_string(),
                min: 2.0,
                max: 25.0,
                default_value: f64::from(sanitize_f32(self.sprint_speed_mps, d.sprint_speed_mps)),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.catchup_speed_mps"),
                intent: "Companion catch-up speed when leash hysteresis activates".to_string(),
                unit: "m/s".to_string(),
                min: 2.0,
                max: 30.0,
                default_value: f64::from(sanitize_f32(self.catchup_speed_mps, d.catchup_speed_mps)),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.catchup_enter_distance"),
                intent: "Slot error distance that engages catch-up sprint hysteresis".to_string(),
                unit: "meters".to_string(),
                min: 1.5,
                max: 50.0,
                default_value: f64::from(sanitize_f32(
                    self.catchup_enter_distance,
                    d.catchup_enter_distance,
                )),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.catchup_exit_distance"),
                intent: "Slot error distance that disengages catch-up sprint hysteresis"
                    .to_string(),
                unit: "meters".to_string(),
                min: 0.5,
                max: 30.0,
                default_value: f64::from(sanitize_f32(
                    self.catchup_exit_distance,
                    d.catchup_exit_distance,
                )),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.extreme_leash_teleport_distance"),
                intent: "Extreme distance threshold triggering unstuck catch-up teleport"
                    .to_string(),
                unit: "meters".to_string(),
                min: 5.0,
                max: 200.0,
                default_value: f64::from(sanitize_f32(
                    self.extreme_leash_teleport_distance,
                    d.extreme_leash_teleport_distance,
                )),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.stuck_teleport_delay_secs"),
                intent: "Continuous obstructed/stuck duration before unstuck teleport fires"
                    .to_string(),
                unit: "seconds".to_string(),
                min: 0.25,
                max: 30.0,
                default_value: f64::from(sanitize_f32(
                    self.stuck_teleport_delay_secs,
                    d.stuck_teleport_delay_secs,
                )),
            },
            FeelSpecKnob {
                key: format!("{prefix}.companion.revive_duration_secs"),
                intent: "Channel duration required to revive a downed squad leader".to_string(),
                unit: "seconds".to_string(),
                min: 0.25,
                max: 30.0,
                default_value: f64::from(sanitize_f32(
                    self.revive_duration_secs,
                    d.revive_duration_secs,
                )),
            },
        ]
    }
}

/// Per-tick world observations passed into [`CompanionController::evaluate_tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompanionEnvironmentSample {
    /// World position of the entity targeted by [`CompanionCommand::FocusTarget`].
    #[serde(with = "serde_math::option_vec3")]
    pub focus_target_position: Option<Vec3>,
    /// World position of the object targeted by [`CompanionCommand::InteractObject`].
    #[serde(with = "serde_math::option_vec3")]
    pub interact_object_position: Option<Vec3>,
    /// `true` when navigation/physics reports the route toward the goal is obstructed.
    pub path_obstructed: bool,
}

/// Deterministic decision and steering summary emitted by one [`CompanionController`] tick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompanionTickOutput {
    pub active_command: CompanionCommand,
    #[serde(with = "serde_math::vec3")]
    pub desired_target_position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub desired_velocity: Vec3,
    pub target_speed_mps: f32,
    pub current_speed_mps: f32,
    pub gait: CompanionGait,
    pub slot_error_meters: f32,
    pub at_target: bool,
    pub catchup_active: bool,
    pub teleported: bool,
    pub preempted_for_revive: bool,
    pub revive_active: bool,
    pub revive_progress: f32,
    pub revive_completed: bool,
    pub interact_reached: bool,
}

/// Deterministic, rollback-safe Bevy `0.20` ECS companion squad controller.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompanionController {
    pub archetype: CompanionArchetype,
    pub stance: CompanionStance,
    pub formation: SquadFormation,
    pub slot_index: usize,
    pub squad_size: usize,
    pub command: CompanionCommand,
    pub previous_command: Option<CompanionCommand>,
    /// When `true`, prevents downed-leader automatic preemption of the current order.
    pub critical_order_lock: bool,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub velocity: Vec3,
    pub yaw_radians: f32,
    pub current_speed_mps: f32,
    /// Normalized leader-revive channel progress in `0.0..=1.0`.
    pub revive_progress: f32,
    pub catchup_active: bool,
    pub at_slot_hysteresis: bool,
    pub stuck_timer_secs: f32,
    pub teleport_cooldown_remaining: f32,
    #[serde(with = "serde_math::vec3")]
    last_observed_position: Vec3,
    has_observed_position: bool,
    pub config: CompanionConfig,
}

impl Default for CompanionController {
    fn default() -> Self {
        Self::new(Vec3::ZERO, SquadFormation::Wedge, 0, 1)
    }
}

impl CompanionController {
    /// Creates a new [`CompanionController`] at `position` assigned to `(formation, slot_index)`.
    pub fn new(
        position: Vec3,
        formation: SquadFormation,
        slot_index: usize,
        squad_size: usize,
    ) -> Self {
        let clean_pos = sanitize_vec3(position, Vec3::ZERO);
        Self {
            archetype: CompanionArchetype::Humanoid,
            stance: CompanionStance::Neutral,
            formation,
            slot_index,
            squad_size: squad_size.max(1),
            command: CompanionCommand::FollowLeader,
            previous_command: None,
            critical_order_lock: false,
            position: clean_pos,
            velocity: Vec3::ZERO,
            yaw_radians: 0.0,
            current_speed_mps: 0.0,
            revive_progress: 0.0,
            catchup_active: false,
            at_slot_hysteresis: false,
            stuck_timer_secs: 0.0,
            teleport_cooldown_remaining: 0.0,
            last_observed_position: clean_pos,
            has_observed_position: false,
            config: CompanionConfig::default(),
        }
    }

    /// Assigns a new command, clearing any saved preemption backup and resetting arrival hysteresis.
    pub fn issue_command(&mut self, command: CompanionCommand) {
        if self.command != command {
            self.previous_command = None;
            if command != CompanionCommand::ReviveLeader {
                self.revive_progress = 0.0;
            }
            self.at_slot_hysteresis = false;
            self.stuck_timer_secs = 0.0;
        }
        self.command = command;
    }

    /// Updates squad formation geometry and slot assignment.
    pub fn set_formation(
        &mut self,
        formation: SquadFormation,
        slot_index: usize,
        squad_size: usize,
    ) {
        self.formation = formation;
        self.slot_index = slot_index;
        self.squad_size = squad_size.max(1);
    }

    /// Updates companion combat stance.
    pub fn set_stance(&mut self, stance: CompanionStance) {
        self.stance = stance;
    }

    /// Computes this companion's current world-space formation slot for `leader`.
    pub fn formation_slot_world_position(&self, leader: &LeaderState) -> Vec3 {
        self.formation.compute_slot_world_position(
            leader.position,
            leader.yaw_radians,
            self.slot_index,
            self.squad_size,
            self.config.follow_distance,
            self.config.formation_spacing,
        )
    }

    /// Exports tuning knobs as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        self.config.to_feel_spec_knobs(prefix)
    }

    fn classify_gait(&self, speed_mps: f32) -> CompanionGait {
        let speed = sanitize_f32(speed_mps, 0.0).max(0.0);
        let walk = sanitize_f32(self.config.walk_speed_mps, 2.2).max(0.0);
        let jog = sanitize_f32(self.config.jog_speed_mps, 4.5).max(0.0);
        let sprint = sanitize_f32(self.config.sprint_speed_mps, 7.2).max(0.0);
        if speed < 0.1 {
            CompanionGait::Idle
        } else if speed <= walk + 0.35 {
            CompanionGait::Walk
        } else if speed <= jog + 0.5 {
            CompanionGait::Jog
        } else if speed <= sprint + 0.5 && !self.catchup_active {
            CompanionGait::Sprint
        } else {
            CompanionGait::CatchUpSprint
        }
    }

    /// Evaluates one deterministic simulation tick using `observed_position` from physics/world.
    ///
    /// Updates command preemption, speed-matching & leash catch-up hysteresis, unstuck teleport
    /// gating, and downed-leader revive progression (`0.0..=1.0`). When `output.teleported` is
    /// `true`, `self.position` is snapped to the safe catch-up target and callers should sync their
    /// physics/transform position accordingly.
    pub fn evaluate_tick(
        &mut self,
        dt: f32,
        leader: &LeaderState,
        env: &CompanionEnvironmentSample,
        observed_position: Vec3,
    ) -> CompanionTickOutput {
        let dt = safe_dt(dt);
        self.position = sanitize_vec3(self.position, Vec3::ZERO);
        self.last_observed_position = sanitize_vec3(self.last_observed_position, self.position);
        self.velocity = sanitize_vec3(self.velocity, Vec3::ZERO);
        self.yaw_radians = sanitize_f32(self.yaw_radians, 0.0);
        self.current_speed_mps = sanitize_f32(self.current_speed_mps, 0.0).max(0.0);
        self.revive_progress = safe_clamp_f32(self.revive_progress, 0.0, 1.0);
        self.stuck_timer_secs = sanitize_f32(self.stuck_timer_secs, 0.0).max(0.0);
        self.teleport_cooldown_remaining =
            (sanitize_f32(self.teleport_cooldown_remaining, 0.0).max(0.0) - dt).max(0.0);

        let observed_position = sanitize_vec3(observed_position, self.position);
        let clean_leader = LeaderState {
            entity_id: leader.entity_id,
            position: sanitize_vec3(leader.position, self.position),
            yaw_radians: sanitize_f32(leader.yaw_radians, 0.0),
            speed_mps: sanitize_f32(leader.speed_mps, 0.0).max(0.0),
            downed: leader.downed,
        };

        let arrival_stop = sanitize_f32(self.config.arrival_stop_radius, 0.35).max(0.05);
        let resume_move =
            sanitize_f32(self.config.resume_move_radius, 0.75).max(arrival_stop + 0.05);
        let walk_speed = sanitize_f32(self.config.walk_speed_mps, 2.2).max(0.0);
        let jog_speed = sanitize_f32(self.config.jog_speed_mps, 4.5).max(0.0);
        let sprint_speed = sanitize_f32(self.config.sprint_speed_mps, 7.2).max(0.0);
        let catchup_speed = sanitize_f32(self.config.catchup_speed_mps, 9.5).max(0.0);
        let acceleration = sanitize_f32(self.config.acceleration_mps2, 18.0).max(0.1);
        let closure_gain = sanitize_f32(self.config.closure_gain, 1.2).max(0.0);
        let extreme_leash =
            sanitize_f32(self.config.extreme_leash_teleport_distance, 35.0).max(1.0);
        let stuck_progress_threshold =
            sanitize_f32(self.config.stuck_progress_threshold_mps, 0.15).max(0.0);
        let stuck_teleport_delay =
            sanitize_f32(self.config.stuck_teleport_delay_secs, 3.0).max(0.0);
        let teleport_cooldown = sanitize_f32(self.config.teleport_cooldown_secs, 2.0).max(0.0);
        let revive_range = sanitize_f32(self.config.revive_range, 1.8).max(0.25);
        let revive_duration = sanitize_f32(self.config.revive_duration_secs, 3.0).max(0.05);
        let focus_engage_range = sanitize_f32(self.config.focus_engage_range, 2.0).max(0.25);
        let interact_range = sanitize_f32(self.config.interact_range, 1.6).max(0.25);

        let displacement = if self.has_observed_position {
            sanitize_f32(
                (observed_position - self.last_observed_position).length(),
                0.0,
            )
        } else {
            0.0
        };
        let prev_has_obs = self.has_observed_position;
        self.has_observed_position = true;
        self.last_observed_position = observed_position;
        self.position = observed_position;

        // 1. Downed-leader emergency override.
        let mut preempted_for_revive = false;
        if clean_leader.downed {
            if !self.command.is_critical() && !self.critical_order_lock {
                self.previous_command = Some(self.command);
                self.command = CompanionCommand::ReviveLeader;
                self.revive_progress = 0.0;
                self.at_slot_hysteresis = false;
                self.stuck_timer_secs = 0.0;
                preempted_for_revive = true;
            }
        } else if self.command == CompanionCommand::ReviveLeader {
            self.command = self
                .previous_command
                .take()
                .unwrap_or(CompanionCommand::FollowLeader);
            self.revive_progress = 0.0;
            self.at_slot_hysteresis = false;
            self.stuck_timer_secs = 0.0;
        }

        // 2. Resolve target position & arrival thresholds for the active command.
        let slot_pos = self.formation_slot_world_position(&clean_leader);
        let (desired_target_position, stop_radius, resume_radius, leash_eligible) =
            match self.command {
                CompanionCommand::FollowLeader => (slot_pos, arrival_stop, resume_move, true),
                CompanionCommand::HoldPosition(anchor) => (
                    sanitize_vec3(anchor, self.position),
                    arrival_stop,
                    resume_move,
                    false,
                ),
                CompanionCommand::MoveToLocation(dest) => (
                    sanitize_vec3(dest, self.position),
                    arrival_stop,
                    resume_move,
                    false,
                ),
                CompanionCommand::FocusTarget(_) => {
                    let target = env
                        .focus_target_position
                        .map_or(slot_pos, |p| sanitize_vec3(p, slot_pos));
                    (target, focus_engage_range, focus_engage_range + 0.5, false)
                }
                CompanionCommand::InteractObject(_) => {
                    let target = env
                        .interact_object_position
                        .map_or(self.position, |p| sanitize_vec3(p, self.position));
                    (target, interact_range, interact_range + 0.35, false)
                }
                CompanionCommand::ReviveLeader => (
                    clean_leader.position,
                    revive_range,
                    revive_range + 0.35,
                    true,
                ),
            };

        let to_target = desired_target_position - self.position;
        let dist = sanitize_f32(to_target.length(), 0.0);

        // 3. Arrival hysteresis.
        if self.at_slot_hysteresis {
            if dist > resume_radius {
                self.at_slot_hysteresis = false;
            }
        } else if dist <= stop_radius {
            self.at_slot_hysteresis = true;
        }

        // 4. Leash catch-up hysteresis (Schmitt trigger).
        let catchup_enter =
            sanitize_f32(self.config.catchup_enter_distance, 8.0).max(stop_radius + 0.5);
        if leash_eligible {
            let exit_dist = safe_clamp_f32(
                self.config.catchup_exit_distance,
                stop_radius,
                catchup_enter,
            );
            if self.catchup_active {
                if dist <= exit_dist {
                    self.catchup_active = false;
                }
            } else if dist >= catchup_enter {
                self.catchup_active = true;
            }
        } else {
            self.catchup_active = false;
        }

        // 5. Obstructed / extreme-distance unstuck catch-up teleport gate.
        let wants_to_move = !self.at_slot_hysteresis && dist > resume_radius;
        if leash_eligible && wants_to_move && dt > 0.0 {
            let actual_speed = sanitize_f32(displacement / dt, 0.0);
            let stalled = env.path_obstructed
                || (prev_has_obs
                    && self.current_speed_mps > stuck_progress_threshold
                    && actual_speed < stuck_progress_threshold);
            if stalled {
                let next_stuck = self.stuck_timer_secs + dt;
                self.stuck_timer_secs = if next_stuck.is_finite() {
                    next_stuck
                } else {
                    stuck_teleport_delay
                };
            } else {
                self.stuck_timer_secs = 0.0;
            }
        } else {
            self.stuck_timer_secs = 0.0;
        }

        let mut teleported = false;
        if leash_eligible
            && self.teleport_cooldown_remaining <= 0.0
            && (dist >= extreme_leash || self.stuck_timer_secs >= stuck_teleport_delay)
        {
            let teleport_pos = match self.command {
                CompanionCommand::ReviveLeader => {
                    let standoff = safe_clamp_f32(revive_range * 0.5, 0.25, 1.0);
                    sanitize_vec3(
                        clean_leader.position
                            - forward_from_yaw(clean_leader.yaw_radians) * standoff,
                        clean_leader.position,
                    )
                }
                _ => slot_pos,
            };
            self.position = teleport_pos;
            self.last_observed_position = teleport_pos;
            self.current_speed_mps = 0.0;
            self.velocity = Vec3::ZERO;
            self.stuck_timer_secs = 0.0;
            self.catchup_active = false;
            self.at_slot_hysteresis = true;
            self.teleport_cooldown_remaining = teleport_cooldown;
            teleported = true;
        }

        // 6. Smooth speed matching and velocity computation.
        let mut target_speed_mps = 0.0;
        let mut desired_velocity = Vec3::ZERO;

        if !teleported {
            target_speed_mps = match self.command {
                CompanionCommand::ReviveLeader => {
                    if self.at_slot_hysteresis {
                        0.0
                    } else if self.catchup_active {
                        catchup_speed.max(sprint_speed)
                    } else {
                        sprint_speed
                    }
                }
                CompanionCommand::FollowLeader => {
                    if self.at_slot_hysteresis {
                        if clean_leader.speed_mps > 0.1 {
                            clean_leader.speed_mps.min(catchup_speed)
                        } else {
                            0.0
                        }
                    } else if self.catchup_active {
                        catchup_speed
                            .max(sanitize_f32(clean_leader.speed_mps * 1.25, catchup_speed))
                    } else {
                        let base = clean_leader.speed_mps;
                        let excess = (dist - stop_radius).max(0.0);
                        let closure = sanitize_f32(excess * closure_gain, sprint_speed);
                        let min_close = sanitize_f32(excess * 2.0, walk_speed).min(walk_speed);
                        sanitize_f32(base + closure, sprint_speed)
                            .max(min_close)
                            .min(sprint_speed)
                    }
                }
                CompanionCommand::HoldPosition(_)
                | CompanionCommand::MoveToLocation(_)
                | CompanionCommand::FocusTarget(_)
                | CompanionCommand::InteractObject(_) => {
                    if self.at_slot_hysteresis {
                        0.0
                    } else if dist >= catchup_enter {
                        sprint_speed
                    } else {
                        let min_close = sanitize_f32(dist * 2.0, walk_speed).min(walk_speed);
                        sanitize_f32(dist * closure_gain.max(1.5), jog_speed)
                            .max(min_close)
                            .min(jog_speed)
                    }
                }
            };
            target_speed_mps = sanitize_f32(target_speed_mps, 0.0).max(0.0);

            let max_delta = acceleration * dt;
            self.current_speed_mps = if max_delta.is_finite() {
                move_toward(self.current_speed_mps, target_speed_mps, max_delta)
            } else {
                target_speed_mps
            };

            let dir = if !self.at_slot_hysteresis && dist > 1e-4 {
                sanitize_vec3(to_target / dist, Vec3::ZERO)
            } else if self.command == CompanionCommand::FollowLeader
                && self.at_slot_hysteresis
                && clean_leader.speed_mps > 0.1
            {
                let leader_fwd = forward_from_yaw(clean_leader.yaw_radians);
                sanitize_vec3(
                    (leader_fwd + to_target * 0.5).normalize_or_zero(),
                    Vec3::ZERO,
                )
            } else {
                Vec3::ZERO
            };
            desired_velocity = sanitize_vec3(dir * self.current_speed_mps, Vec3::ZERO);
            self.velocity = desired_velocity;

            if desired_velocity.length_squared() > 1e-4 {
                self.yaw_radians = yaw_from_forward(desired_velocity);
            } else if dist > 1e-4
                && matches!(
                    self.command,
                    CompanionCommand::FocusTarget(_) | CompanionCommand::ReviveLeader
                )
            {
                self.yaw_radians = yaw_from_forward(to_target);
            }
        }

        // 7. Downed-leader revive progression.
        let mut revive_completed = false;
        let revive_active = clean_leader.downed && self.command == CompanionCommand::ReviveLeader;
        if revive_active {
            let dist_to_leader =
                sanitize_f32((clean_leader.position - self.position).length(), 0.0);
            if dist_to_leader <= revive_range + 1e-3 {
                let rate = 1.0 / revive_duration;
                let progress_delta = sanitize_f32(rate * dt, 1.0).max(0.0);
                self.revive_progress =
                    safe_clamp_f32(self.revive_progress + progress_delta, 0.0, 1.0);
                if self.revive_progress >= 1.0 - 1e-6 {
                    self.revive_progress = 1.0;
                    revive_completed = true;
                }
            }
        }

        let post_dist = sanitize_f32((desired_target_position - self.position).length(), 0.0);
        let interact_reached = matches!(self.command, CompanionCommand::InteractObject(_))
            && env.interact_object_position.is_some()
            && post_dist <= stop_radius + 1e-3;

        CompanionTickOutput {
            active_command: self.command,
            desired_target_position,
            desired_velocity,
            target_speed_mps,
            current_speed_mps: self.current_speed_mps,
            gait: self.classify_gait(self.current_speed_mps),
            slot_error_meters: post_dist,
            at_target: self.at_slot_hysteresis,
            catchup_active: self.catchup_active,
            teleported,
            preempted_for_revive,
            revive_active,
            revive_progress: self.revive_progress,
            revive_completed,
            interact_reached,
        }
    }

    /// Evaluates one tick and advances `self.position` kinematically when not obstructed.
    ///
    /// Useful for headless simulations and deterministic unit testing without a full physics step.
    pub fn step_kinematic(
        &mut self,
        dt: f32,
        leader: &LeaderState,
        env: &CompanionEnvironmentSample,
    ) -> CompanionTickOutput {
        let dt = safe_dt(dt);
        let out = self.evaluate_tick(dt, leader, env, self.position);
        if !out.teleported && !env.path_obstructed && dt > 0.0 {
            let step = out.desired_velocity * dt;
            let to_target = out.desired_target_position - self.position;
            let step_len = step.length();
            let dist = to_target.length();
            if step.is_finite() && step_len.is_finite() && dist.is_finite() {
                // Clamp overshoot when approaching a stationary target.
                if !self.at_slot_hysteresis && step_len > dist && dist > 1e-5 {
                    self.position = out.desired_target_position;
                } else {
                    let next_pos = self.position + step;
                    if next_pos.is_finite() {
                        self.position = next_pos;
                    }
                }
            }
        }
        out
    }

    /// Computes a canonical FNV-1a state digest over all controller fields and config.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        fn mix_command(mut h: u64, cmd: CompanionCommand) -> u64 {
            match cmd {
                CompanionCommand::FollowLeader => mix_u8(h, 0),
                CompanionCommand::HoldPosition(v) => {
                    h = mix_u8(h, 1);
                    mix_vec3(h, v)
                }
                CompanionCommand::MoveToLocation(v) => {
                    h = mix_u8(h, 2);
                    mix_vec3(h, v)
                }
                CompanionCommand::FocusTarget(id) => {
                    h = mix_u8(h, 3);
                    mix_u64(h, id.0)
                }
                CompanionCommand::InteractObject(id) => {
                    h = mix_u8(h, 4);
                    mix_u64(h, id.0)
                }
                CompanionCommand::ReviveLeader => mix_u8(h, 5),
            }
        }

        let mut h = fnv1a_init();
        h = mix_u8(h, self.archetype as u8);
        h = mix_u8(h, self.stance as u8);
        h = mix_u8(h, self.formation as u8);
        h = mix_usize(h, self.slot_index);
        h = mix_usize(h, self.squad_size);
        h = mix_command(h, self.command);
        match self.previous_command {
            Some(prev) => {
                h = mix_u8(h, 1);
                h = mix_command(h, prev);
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        h = mix_bool(h, self.critical_order_lock);
        h = mix_vec3(h, self.position);
        h = mix_vec3(h, self.velocity);
        h = mix_f32(h, self.yaw_radians);
        h = mix_f32(h, self.current_speed_mps);
        h = mix_f32(h, self.revive_progress);
        h = mix_bool(h, self.catchup_active);
        h = mix_bool(h, self.at_slot_hysteresis);
        h = mix_f32(h, self.stuck_timer_secs);
        h = mix_f32(h, self.teleport_cooldown_remaining);
        h = mix_vec3(h, self.last_observed_position);
        h = mix_bool(h, self.has_observed_position);
        h = mix_f32(h, self.config.follow_distance);
        h = mix_f32(h, self.config.formation_spacing);
        h = mix_f32(h, self.config.arrival_stop_radius);
        h = mix_f32(h, self.config.resume_move_radius);
        h = mix_f32(h, self.config.walk_speed_mps);
        h = mix_f32(h, self.config.jog_speed_mps);
        h = mix_f32(h, self.config.sprint_speed_mps);
        h = mix_f32(h, self.config.catchup_speed_mps);
        h = mix_f32(h, self.config.acceleration_mps2);
        h = mix_f32(h, self.config.closure_gain);
        h = mix_f32(h, self.config.catchup_enter_distance);
        h = mix_f32(h, self.config.catchup_exit_distance);
        h = mix_f32(h, self.config.extreme_leash_teleport_distance);
        h = mix_f32(h, self.config.stuck_progress_threshold_mps);
        h = mix_f32(h, self.config.stuck_teleport_delay_secs);
        h = mix_f32(h, self.config.teleport_cooldown_secs);
        h = mix_f32(h, self.config.revive_range);
        h = mix_f32(h, self.config.revive_duration_secs);
        h = mix_f32(h, self.config.focus_engage_range);
        mix_f32(h, self.config.interact_range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_vec3(a: Vec3, b: Vec3, eps: f32) -> bool {
        (a - b).length() <= eps
    }

    #[test]
    fn formation_world_slots_rotate_deterministically_with_leader_yaw() {
        let leader_pos = Vec3::new(10.0, 0.0, 5.0);
        let follow = 3.0;
        let spacing = 2.0;

        // Yaw = 0 -> leader faces -Z, right is +X.
        let wedge_0 =
            SquadFormation::Wedge.compute_squad_slots(leader_pos, 0.0, 3, follow, spacing);
        assert!(approx_vec3(wedge_0[0], Vec3::new(8.0, 0.0, 8.0), 1e-4));
        assert!(approx_vec3(wedge_0[1], Vec3::new(12.0, 0.0, 8.0), 1e-4));
        assert!(approx_vec3(wedge_0[2], Vec3::new(6.0, 0.0, 10.0), 1e-4));

        // Rotate leader +90 deg around +Y -> faces -X, right is -Z, rear is +X.
        let yaw_90 = std::f32::consts::FRAC_PI_2;
        let wedge_90 =
            SquadFormation::Wedge.compute_squad_slots(leader_pos, yaw_90, 2, follow, spacing);
        // Slot 0: right=-2 (-Z -> +2 Z), forward=-3 (-X -> +3 X).
        assert!(approx_vec3(wedge_90[0], Vec3::new(13.0, 0.0, 7.0), 1e-4));
        // Slot 1: right=+2 (-Z -> -2 Z), forward=-3 (-X -> +3 X).
        assert!(approx_vec3(wedge_90[1], Vec3::new(13.0, 0.0, 3.0), 1e-4));

        // LineAbreast flanks laterally at forward_offset = 0.0.
        let line =
            SquadFormation::LineAbreast.compute_squad_slots(leader_pos, yaw_90, 2, follow, spacing);
        assert!(approx_vec3(line[0], Vec3::new(10.0, 0.0, 7.0), 1e-4));
        assert!(approx_vec3(line[1], Vec3::new(10.0, 0.0, 3.0), 1e-4));

        // Column trails single-file behind the leader.
        let col =
            SquadFormation::Column.compute_squad_slots(leader_pos, yaw_90, 2, follow, spacing);
        assert!(approx_vec3(col[0], Vec3::new(13.0, 0.0, 5.0), 1e-4));
        assert!(approx_vec3(col[1], Vec3::new(15.0, 0.0, 5.0), 1e-4));

        // ProtectiveCircle distributes 4 slots evenly at radius = follow.max(spacing) = 3.0.
        let circle = SquadFormation::ProtectiveCircle
            .compute_squad_slots(leader_pos, 0.0, 4, follow, spacing);
        assert!(approx_vec3(circle[0], Vec3::new(10.0, 0.0, 2.0), 1e-4));
        assert!(approx_vec3(circle[1], Vec3::new(13.0, 0.0, 5.0), 1e-4));
        assert!(approx_vec3(circle[2], Vec3::new(10.0, 0.0, 8.0), 1e-4));
        assert!(approx_vec3(circle[3], Vec3::new(7.0, 0.0, 5.0), 1e-4));

        // Round-trip forward_from_yaw <-> yaw_from_forward consistency.
        let fwd = forward_from_yaw(yaw_90);
        assert!(approx_vec3(fwd, Vec3::NEG_X, 1e-5));
        assert!((yaw_from_forward(fwd) - yaw_90).abs() < 1e-5);
    }

    #[test]
    fn command_transitions_hold_move_focus_and_interact() {
        let leader = LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 0.0, false);
        let mut ctrl =
            CompanionController::new(Vec3::new(0.0, 0.0, 5.0), SquadFormation::Column, 0, 1);

        // HoldPosition stays anchored even when leader moves far away.
        let hold_anchor = Vec3::new(4.0, 0.0, 4.0);
        ctrl.issue_command(CompanionCommand::HoldPosition(hold_anchor));
        let moved_leader =
            LeaderState::new(EntityId(1), Vec3::new(0.0, 0.0, -40.0), 0.0, 6.0, false);
        for _ in 0..80 {
            ctrl.step_kinematic(0.1, &moved_leader, &CompanionEnvironmentSample::default());
        }
        assert!(approx_vec3(ctrl.position, hold_anchor, 0.4));
        assert_eq!(ctrl.command, CompanionCommand::HoldPosition(hold_anchor));

        // MoveToLocation navigates to explicit coordinate.
        let waypoint = Vec3::new(-3.0, 0.0, 2.0);
        ctrl.issue_command(CompanionCommand::MoveToLocation(waypoint));
        for _ in 0..80 {
            ctrl.step_kinematic(0.1, &leader, &CompanionEnvironmentSample::default());
        }
        assert!(approx_vec3(ctrl.position, waypoint, 0.4));

        // FocusTarget moves within focus_engage_range and faces target.
        let enemy_pos = Vec3::new(-3.0, 0.0, -8.0);
        ctrl.issue_command(CompanionCommand::FocusTarget(EntityId(77)));
        let env_focus = CompanionEnvironmentSample {
            focus_target_position: Some(enemy_pos),
            ..Default::default()
        };
        let mut out = ctrl.step_kinematic(0.1, &leader, &env_focus);
        for _ in 0..80 {
            out = ctrl.step_kinematic(0.1, &leader, &env_focus);
        }
        assert!(out.at_target);
        assert!((ctrl.position - enemy_pos).length() <= ctrl.config.focus_engage_range + 0.1);

        // InteractObject reaches interact_range and flags interact_reached.
        let crate_pos = Vec3::new(2.0, 0.0, -8.0);
        ctrl.issue_command(CompanionCommand::InteractObject(EntityId(88)));
        let env_interact = CompanionEnvironmentSample {
            interact_object_position: Some(crate_pos),
            ..Default::default()
        };
        for _ in 0..80 {
            out = ctrl.step_kinematic(0.1, &leader, &env_interact);
        }
        assert!(out.interact_reached);
    }

    #[test]
    fn speed_matching_leash_catchup_hysteresis_and_unstuck_teleport_gate() {
        let mut ctrl =
            CompanionController::new(Vec3::new(0.0, 0.0, 2.5), SquadFormation::Column, 0, 1);
        ctrl.config.follow_distance = 2.5;
        ctrl.config.walk_speed_mps = 2.2;
        ctrl.config.jog_speed_mps = 4.5;
        ctrl.config.sprint_speed_mps = 7.2;
        ctrl.config.catchup_speed_mps = 9.5;
        ctrl.config.catchup_enter_distance = 8.0;
        ctrl.config.catchup_exit_distance = 3.5;
        ctrl.config.extreme_leash_teleport_distance = 35.0;
        ctrl.config.stuck_teleport_delay_secs = 2.0;

        // 1. At-slot leader walk & jog speed matching while leader advances along -Z.
        let mut walking_leader = LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 2.2, false);
        let mut out =
            ctrl.step_kinematic(0.1, &walking_leader, &CompanionEnvironmentSample::default());
        assert!(out.at_target);
        for _ in 0..20 {
            walking_leader.position +=
                forward_from_yaw(walking_leader.yaw_radians) * walking_leader.speed_mps * 0.1;
            out = ctrl.step_kinematic(0.1, &walking_leader, &CompanionEnvironmentSample::default());
        }
        assert!((out.current_speed_mps - 2.2).abs() < 0.25);
        assert_eq!(out.gait, CompanionGait::Walk);

        // Leader accelerates to jog (4.5 m/s); companion smoothly matches jog speed.
        walking_leader.speed_mps = 4.5;
        for _ in 0..20 {
            walking_leader.position +=
                forward_from_yaw(walking_leader.yaw_radians) * walking_leader.speed_mps * 0.1;
            out = ctrl.step_kinematic(0.1, &walking_leader, &CompanionEnvironmentSample::default());
        }
        assert!((out.current_speed_mps - 4.5).abs() < 0.5);
        assert_eq!(out.gait, CompanionGait::Jog);

        // Reset leader to origin for deterministic distance-band assertions below.
        walking_leader.position = Vec3::ZERO;
        walking_leader.speed_mps = 2.2;

        // 2. Leash catch-up hysteresis: at 9.0 m error -> engages catch-up; at 5.0 m (between exit
        //    3.5 and enter 8.0) -> remains in catch-up; below 3.5 m -> exits catch-up.
        ctrl.position = Vec3::new(0.0, 0.0, 11.5); // 9.0 m behind slot (0, 0, 2.5)
        out = ctrl.evaluate_tick(
            0.1,
            &LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 4.5, false),
            &CompanionEnvironmentSample::default(),
            ctrl.position,
        );
        assert!(out.catchup_active);
        assert!(out.target_speed_mps >= ctrl.config.catchup_speed_mps);

        ctrl.position = Vec3::new(0.0, 0.0, 7.5); // 5.0 m behind slot -> still inside hysteresis band
        out = ctrl.evaluate_tick(
            0.1,
            &LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 4.5, false),
            &CompanionEnvironmentSample::default(),
            ctrl.position,
        );
        assert!(out.catchup_active);

        ctrl.position = Vec3::new(0.0, 0.0, 5.5); // 3.0 m behind slot -> exits catch-up (<= 3.5 m)
        out = ctrl.evaluate_tick(
            0.1,
            &LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 4.5, false),
            &CompanionEnvironmentSample::default(),
            ctrl.position,
        );
        assert!(!out.catchup_active);

        // 3. Obstructed unstuck catch-up teleport gate fires after stuck_teleport_delay_secs.
        ctrl.position = Vec3::new(0.0, 0.0, 8.5);
        let obstructed_env = CompanionEnvironmentSample {
            path_obstructed: true,
            ..Default::default()
        };
        let mut saw_teleport = false;
        for _ in 0..25 {
            out = ctrl.step_kinematic(0.1, &walking_leader, &obstructed_env);
            if out.teleported {
                saw_teleport = true;
                break;
            }
        }
        assert!(saw_teleport);
        assert!(approx_vec3(ctrl.position, Vec3::new(0.0, 0.0, 2.5), 1e-4));

        // 4. Extreme-distance leash teleport fires immediately once cooldown clears.
        ctrl.teleport_cooldown_remaining = 0.0;
        ctrl.position = Vec3::new(0.0, 0.0, 60.0);
        out = ctrl.step_kinematic(0.1, &walking_leader, &CompanionEnvironmentSample::default());
        assert!(out.teleported);
        assert!(approx_vec3(ctrl.position, Vec3::new(0.0, 0.0, 2.5), 1e-4));
    }

    #[test]
    fn downed_leader_preempts_non_critical_orders_channels_revive_and_restores_previous_order() {
        let mut ctrl =
            CompanionController::new(Vec3::new(0.0, 0.0, 6.0), SquadFormation::Wedge, 0, 2);
        let move_dest = Vec3::new(15.0, 0.0, 15.0);
        ctrl.issue_command(CompanionCommand::MoveToLocation(move_dest));

        // Leader enters downed state at origin -> preempts MoveToLocation immediately.
        let downed_leader = LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 0.0, true);
        let mut out =
            ctrl.step_kinematic(0.1, &downed_leader, &CompanionEnvironmentSample::default());
        assert!(out.preempted_for_revive);
        assert_eq!(ctrl.command, CompanionCommand::ReviveLeader);
        assert_eq!(
            ctrl.previous_command,
            Some(CompanionCommand::MoveToLocation(move_dest))
        );
        assert!(out.revive_active);

        // Sprint to downed leader and channel revive until completion (revive_progress 0.0 -> 1.0).
        let mut completed = false;
        for _ in 0..100 {
            out = ctrl.step_kinematic(0.1, &downed_leader, &CompanionEnvironmentSample::default());
            if out.revive_completed {
                completed = true;
                break;
            }
        }
        assert!(completed);
        assert!((out.revive_progress - 1.0).abs() < 1e-6);

        // Once leader recovers (`downed = false`), controller restores previous MoveToLocation order.
        let healthy_leader = LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 0.0, false);
        out = ctrl.step_kinematic(0.1, &healthy_leader, &CompanionEnvironmentSample::default());
        assert_eq!(
            out.active_command,
            CompanionCommand::MoveToLocation(move_dest)
        );
        assert!(!out.revive_active);
        assert_eq!(out.revive_progress, 0.0);
        assert_eq!(ctrl.previous_command, None);
    }

    #[test]
    fn companion_controller_feel_spec_knobs_and_deterministic_serde_roundtrip() {
        let mut ctrl = CompanionController::new(
            Vec3::new(1.5, 0.0, 4.0),
            SquadFormation::ProtectiveCircle,
            1,
            4,
        );
        ctrl.issue_command(CompanionCommand::FocusTarget(EntityId(55)));
        let leader = LeaderState::new(EntityId(1), Vec3::new(0.0, 0.0, -2.0), 0.4, 3.0, false);
        let env = CompanionEnvironmentSample {
            focus_target_position: Some(Vec3::new(5.0, 0.0, -6.0)),
            ..Default::default()
        };
        ctrl.step_kinematic(0.1, &leader, &env);

        let knobs = ctrl.to_feel_spec_knobs("squad_alpha");
        assert_eq!(knobs.len(), 10);
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "squad_alpha.companion.follow_distance")
        );
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "squad_alpha.companion.revive_duration_secs")
        );

        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
        assert_serde::<CompanionController>();
        assert_serde::<SquadFormation>();
        assert_serde::<CompanionCommand>();
        assert_serde::<LeaderState>();
        assert_serde::<CompanionTickOutput>();

        // Verify deterministic Serialize output across two independent identical replays.
        #[derive(Default)]
        struct TokenRecorder(Vec<String>);

        #[derive(Debug)]
        struct RecErr;
        impl std::fmt::Display for RecErr {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("rec err")
            }
        }
        impl std::error::Error for RecErr {}
        impl serde::ser::Error for RecErr {
            fn custom<T: std::fmt::Display>(_: T) -> Self {
                Self
            }
        }

        struct SeqRec<'a>(&'a mut TokenRecorder);
        impl serde::ser::SerializeSeq for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push("]".into());
                Ok(())
            }
        }
        impl serde::ser::SerializeTuple for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push(")".into());
                Ok(())
            }
        }
        impl serde::ser::SerializeTupleStruct for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push(")".into());
                Ok(())
            }
        }
        impl serde::ser::SerializeTupleVariant for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push(")".into());
                Ok(())
            }
        }
        impl serde::ser::SerializeMap for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
                k.serialize(&mut *self.0)
            }
            fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push("}".into());
                Ok(())
            }
        }
        impl serde::ser::SerializeStruct for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                v: &T,
            ) -> Result<(), RecErr> {
                self.0.0.push(format!("field:{key}"));
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push("}".into());
                Ok(())
            }
        }
        impl serde::ser::SerializeStructVariant for SeqRec<'_> {
            type Ok = ();
            type Error = RecErr;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                v: &T,
            ) -> Result<(), RecErr> {
                self.0.0.push(format!("field:{key}"));
                v.serialize(&mut *self.0)
            }
            fn end(self) -> Result<(), RecErr> {
                self.0.0.push("}".into());
                Ok(())
            }
        }
        impl<'a> serde::Serializer for &'a mut TokenRecorder {
            type Ok = ();
            type Error = RecErr;
            type SerializeSeq = SeqRec<'a>;
            type SerializeTuple = SeqRec<'a>;
            type SerializeTupleStruct = SeqRec<'a>;
            type SerializeTupleVariant = SeqRec<'a>;
            type SerializeMap = SeqRec<'a>;
            type SerializeStruct = SeqRec<'a>;
            type SerializeStructVariant = SeqRec<'a>;
            fn serialize_bool(self, v: bool) -> Result<(), RecErr> {
                self.0.push(format!("bool:{v}"));
                Ok(())
            }
            fn serialize_i8(self, v: i8) -> Result<(), RecErr> {
                self.0.push(format!("i8:{v}"));
                Ok(())
            }
            fn serialize_i16(self, v: i16) -> Result<(), RecErr> {
                self.0.push(format!("i16:{v}"));
                Ok(())
            }
            fn serialize_i32(self, v: i32) -> Result<(), RecErr> {
                self.0.push(format!("i32:{v}"));
                Ok(())
            }
            fn serialize_i64(self, v: i64) -> Result<(), RecErr> {
                self.0.push(format!("i64:{v}"));
                Ok(())
            }
            fn serialize_u8(self, v: u8) -> Result<(), RecErr> {
                self.0.push(format!("u8:{v}"));
                Ok(())
            }
            fn serialize_u16(self, v: u16) -> Result<(), RecErr> {
                self.0.push(format!("u16:{v}"));
                Ok(())
            }
            fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
                self.0.push(format!("u32:{v}"));
                Ok(())
            }
            fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
                self.0.push(format!("u64:{v}"));
                Ok(())
            }
            fn serialize_f32(self, v: f32) -> Result<(), RecErr> {
                self.0.push(format!("f32:{:#x}", v.to_bits()));
                Ok(())
            }
            fn serialize_f64(self, v: f64) -> Result<(), RecErr> {
                self.0.push(format!("f64:{:#x}", v.to_bits()));
                Ok(())
            }
            fn serialize_char(self, v: char) -> Result<(), RecErr> {
                self.0.push(format!("char:{v}"));
                Ok(())
            }
            fn serialize_str(self, v: &str) -> Result<(), RecErr> {
                self.0.push(format!("str:{v}"));
                Ok(())
            }
            fn serialize_bytes(self, v: &[u8]) -> Result<(), RecErr> {
                self.0.push(format!("bytes:{}", v.len()));
                Ok(())
            }
            fn serialize_none(self) -> Result<(), RecErr> {
                self.0.push("none".into());
                Ok(())
            }
            fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecErr> {
                self.0.push("some".into());
                v.serialize(self)
            }
            fn serialize_unit(self) -> Result<(), RecErr> {
                self.0.push("unit".into());
                Ok(())
            }
            fn serialize_unit_struct(self, n: &'static str) -> Result<(), RecErr> {
                self.0.push(format!("unit_struct:{n}"));
                Ok(())
            }
            fn serialize_unit_variant(
                self,
                n: &'static str,
                _: u32,
                v: &'static str,
            ) -> Result<(), RecErr> {
                self.0.push(format!("enum:{n}::{v}"));
                Ok(())
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                n: &'static str,
                v: &T,
            ) -> Result<(), RecErr> {
                self.0.push(format!("newtype:{n}"));
                v.serialize(self)
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                n: &'static str,
                _: u32,
                var: &'static str,
                v: &T,
            ) -> Result<(), RecErr> {
                self.0.push(format!("variant:{n}::{var}"));
                v.serialize(self)
            }
            fn serialize_seq(self, _: Option<usize>) -> Result<SeqRec<'a>, RecErr> {
                self.0.push("[".into());
                Ok(SeqRec(self))
            }
            fn serialize_tuple(self, _: usize) -> Result<SeqRec<'a>, RecErr> {
                self.0.push("(".into());
                Ok(SeqRec(self))
            }
            fn serialize_tuple_struct(
                self,
                n: &'static str,
                _: usize,
            ) -> Result<SeqRec<'a>, RecErr> {
                self.0.push(format!("tuple_struct:{n}("));
                Ok(SeqRec(self))
            }
            fn serialize_tuple_variant(
                self,
                n: &'static str,
                _: u32,
                var: &'static str,
                _: usize,
            ) -> Result<SeqRec<'a>, RecErr> {
                self.0.push(format!("tuple_variant:{n}::{var}("));
                Ok(SeqRec(self))
            }
            fn serialize_map(self, _: Option<usize>) -> Result<SeqRec<'a>, RecErr> {
                self.0.push("{".into());
                Ok(SeqRec(self))
            }
            fn serialize_struct(self, n: &'static str, _: usize) -> Result<SeqRec<'a>, RecErr> {
                self.0.push(format!("struct:{n}{{"));
                Ok(SeqRec(self))
            }
            fn serialize_struct_variant(
                self,
                n: &'static str,
                _: u32,
                var: &'static str,
                _: usize,
            ) -> Result<SeqRec<'a>, RecErr> {
                self.0.push(format!("struct_variant:{n}::{var}{{"));
                Ok(SeqRec(self))
            }
        }

        let mut replay = CompanionController::new(
            Vec3::new(1.5, 0.0, 4.0),
            SquadFormation::ProtectiveCircle,
            1,
            4,
        );
        replay.issue_command(CompanionCommand::FocusTarget(EntityId(55)));
        replay.step_kinematic(0.1, &leader, &env);

        let mut rec_a = TokenRecorder::default();
        let mut rec_b = TokenRecorder::default();
        ctrl.serialize(&mut rec_a).expect("serialize ctrl");
        replay.serialize(&mut rec_b).expect("serialize replay");
        assert_eq!(rec_a.0, rec_b.0);
        assert!(!rec_a.0.is_empty());
    }
}
