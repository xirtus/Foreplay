// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 Mover 2.0, ChaosMover & AnimNext (`UAF`) Clean-Room Architecture (`foreplay-physics::mover2`).
//!
//! Zero-allocation, `Copy`, bit-exact rollback movement and composable animation trait stack
//! inspired by Unreal Engine 5.9's `Mover`, `ChaosMover`, `MoverAnimNext`, and `UAF` plugins:
//! - **Strict Sync vs. Aux Separation**:
//!   - [`MoverSyncState`]: Authoritative rollback-replicated kinematics (`position`, `velocity`,
//!     `orientation_yaw`, `active_mode`, `movement_base_id`, `layered_moves`). Mirrors
//!     `FMoverSyncState` (`MoverSyncState.h`) and `FMoverDefaultSyncState` (`MoverDataModelTypes.h`).
//!   - [`MoverAuxState`]: Rarely-changing auxiliary modifiers (`max_speed_override`,
//!     `gravity_scale`, `stamina_exhausted`). Mirrors `FMoverAuxStateContext` (`MoverSyncState.h`).
//! - **Composable [`LayeredMove`] Stack & [`MixMode`]**:
//!   `JumpImpulse`, `LaunchVelocity`, `RootMotionWarp { target_pos, duration_ticks }`,
//!   `DashBurst`, and `KnockbackDecay` blended deterministically into [`ProposedMove`] via
//!   `MixMode::{Additive, Override, OverrideVertical}` before mode simulation. Mirrors
//!   `FLayeredMoveBase` (`LayeredMove.h`) and `FMovementMixer` (`MovementMixer.cpp`).
//! - **Modular [`MoverModeId`] Graph & Mid-Tick Time Refund**:
//!   `Falling`, `Walking`, `Flying`, `Swimming`, `Sliding`, and `RailGrind` with instant mid-tick
//!   [`TransitionEval`] refunding remaining `substep_ms` (e.g., landing mid-frame immediately
//!   simulates the remaining frame slice on the ground without losing horizontal momentum).
//!   Mirrors `UMovementModeStateMachine::OnSimulationTick` (`MovementModeStateMachine.cpp`) and
//!   `UFallingMode::CaptureFinalState` (`FallingMode.cpp`).
//! - **Data-Driven [`AnimNextTraitStack`]**:
//!   Zero-inheritance pose trait stack (`LocomotionGaitTrait`, `InertialBlendTrait`,
//!   `SlopeLeanTrait`, `LookAtAimTrait`) evaluating normalized blend weights and procedural lean
//!   / aim angles. Mirrors `FRigUnit_AnimNextTraitStack` (`RigUnit_AnimNextTraitStack.h`) and
//!   `FBlendSmootherCoreTrait` (`BlendSmoother.h`).
//!
//! Coordinate convention (matching `foreplay-physics::vehicle` & Godot 4 / Bevy):
//! `-Z` forward (yaw = `0.0`), `+X` right, `+Y` up.

use crate::{GrindRail, PhysicsWorldState};
use bevy_math::Vec3;
use foreplay_ir::{FeelSpecKnob, NodeId};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Maximum simultaneous active layered moves stored inline in [`MoverSyncState`].
pub const MAX_LAYERED_MOVES: usize = 16;

/// Maximum composable traits stored inline in [`AnimNextTraitStack`].
pub const MAX_ANIM_TRAITS: usize = 16;

/// Maximum events recorded per simulation step without heap allocation.
pub const MAX_MOVER_EVENTS: usize = 16;

/// Minimum leftover substep time in milliseconds eligible for a mid-tick mode transition refund.
///
/// Mirrors `MinRemainingSecondsToRefund = 0.0001f` (`FallingMode.cpp`).
const MIN_REFUND_MS: f32 = 0.05;

/// Wrap an angle in radians cleanly into `[-PI, PI]`.
#[inline]
#[must_use]
fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    (angle + PI).rem_euclid(TAU) - PI
}

/// Shortest signed angular delta from `from` to `to` in `[-PI, PI]`.
#[must_use]
fn angle_delta_rad(from: f32, to: f32) -> f32 {
    wrap_angle_pi(to - from)
}

/// Unit forward vector on the XZ plane for a given `yaw` (`0` = `-Z`, `+PI/2` = `-X` or `+X`?
/// Using right-handed `+Y` up yaw where yaw = 0 -> `-Z`, positive yaw turns left (`-X`) via
/// `(-sin(yaw), 0, -cos(yaw))`).
#[must_use]
pub fn forward_from_yaw(yaw: f32) -> Vec3 {
    Vec3::new(-yaw.sin(), 0.0, -yaw.cos())
}

/// Yaw angle in radians from an XZ direction vector (`0` = `-Z`).
#[must_use]
pub fn yaw_from_xz(dir: Vec3) -> f32 {
    let horiz = Vec3::new(dir.x, 0.0, dir.z);
    if horiz.length_squared() <= 1e-10 {
        0.0
    } else {
        (-horiz.x).atan2(-horiz.z)
    }
}

/// Exponential frame-rate-independent smoothing factor `1 - exp(-rate_hz * dt_s)`.
#[must_use]
fn exp_alpha(rate_hz: f32, dt_s: f32) -> f32 {
    if rate_hz <= 0.0 || dt_s <= 0.0 {
        return 1.0;
    }
    (1.0 - (-rate_hz * dt_s).exp()).clamp(0.0, 1.0)
}

/// Mix a 64-bit FNV-1a accumulator with raw bytes.
fn fnv1a_mix(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

/// Compare two `Vec3` values bit-for-bit using IEEE-754 bit representations.
#[must_use]
fn vec3_bit_eq(a: Vec3, b: Vec3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

// ============================================================================
// 1. Movement Modes & Mid-Tick Transition Evaluation
// ============================================================================

/// Modular movement mode identifiers.
///
/// Mirrors `DefaultModeNames` (`MoverSimulationTypes.h`) plus `Sliding` and `RailGrind`.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub enum MoverModeId {
    /// Airborne ballistic movement with air control, gravity, and mid-tick landing sweeps.
    #[default]
    Falling,
    /// Grounded locomotion over walkable slopes and moving bases.
    Walking,
    /// Unconstrained 3D flight with zero gravity.
    Flying,
    /// Fluid traversal with immersion buoyancy and quadratic water drag.
    Swimming,
    /// Low-friction slope/crouch momentum sliding.
    Sliding,
    /// Spline/segment rail grinding along [`GrindRail`] geometry.
    RailGrind,
}

/// Outcome of evaluating a movement mode transition or substep hit.
///
/// Mirrors `FTransitionEvalResult` + `FMovementModeTickEndState::RemainingMs`
/// (`MovementModeTransition.h`, `MoverSimulationTypes.h`).
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum TransitionEval {
    /// Remain in the current mode for the remainder of the frame.
    #[default]
    Stay,
    /// Switch immediately to `next_mode` and refund `remaining_ms` within the current frame.
    Transition {
        next_mode: MoverModeId,
        remaining_ms: f32,
    },
}

impl TransitionEval {
    /// Whether this evaluation triggers a mode change.
    #[must_use]
    pub const fn is_transition(&self) -> bool {
        matches!(self, Self::Transition { .. })
    }

    /// Unused substep duration in milliseconds refunded to the next mode.
    #[must_use]
    pub const fn remaining_ms(&self) -> f32 {
        match self {
            Self::Stay => 0.0,
            Self::Transition { remaining_ms, .. } => *remaining_ms,
        }
    }
}

/// Mixing policy controlling how a [`LayeredMove`] or mode output combines into [`ProposedMove`].
///
/// Mirrors `EMoveMixMode` (`MovementUtilsTypes.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum MixMode {
    /// Velocity is summed onto the cumulative proposed velocity.
    #[default]
    Additive,
    /// Replaces the entire linear velocity vector (e.g. root-motion warp or dash burst).
    Override,
    /// Replaces only the vertical (`+Y`) velocity component while preserving horizontal (`XZ`).
    OverrideVertical,
}

/// Intermediate velocity/orientation proposal blended across active layered moves and the active mode.
///
/// Mirrors `FProposedMove` (`MovementUtilsTypes.h`).
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ProposedMove {
    /// Intended world-space linear velocity (`m/s`).
    pub linear_velocity: Vec3,
    /// Intended angular yaw rate (`rad/s`).
    pub angular_yaw_vel: f32,
    /// Normalized world-space directional intent (`[0, 1]` magnitude).
    pub direction_intent: Vec3,
    /// Whether directional intent was supplied this tick.
    pub has_dir_intent: bool,
    /// Optional mode switch requested by a freshly activated layered move.
    pub preferred_mode: Option<MoverModeId>,
    /// Effective mix mode of this proposed move.
    pub mix_mode: MixMode,
}

// ============================================================================
// 2. LayeredMove Stack (Zero-Alloc Fixed Capacity)
// ============================================================================

/// Composable temporary movement contribution ticked before mode simulation.
///
/// Mirrors `FLayeredMoveBase`, `FLayeredMove_Launch`, `FLayeredMove_JumpImpulseOverDuration`,
/// and `FLayeredMove_AnimRootMotion_SimDriven` (`LayeredMove.h`, `BasicLayeredMoves.h`,
/// `LaunchMove.h`, `AnimRootMotionLayeredMove.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum LayeredMove {
    /// Single-tick upward velocity override (`MixMode::OverrideVertical`), preserving horizontal speed.
    JumpImpulse {
        /// Upward launch velocity (`m/s`).
        upward_speed: f32,
    },
    /// Timed velocity injection with configurable [`MixMode`].
    LaunchVelocity {
        /// Velocity vector (`m/s`).
        velocity: Vec3,
        /// Lifetime in fixed ticks (`>= 1`).
        duration_ticks: u32,
        /// How this launch mixes with mode/other moves.
        mix_mode: MixMode,
    },
    /// Deterministic root-motion warp reaching `target_pos` over `duration_ticks`.
    RootMotionWarp {
        /// World-space destination position (`m`).
        target_pos: Vec3,
        /// Duration in fixed ticks (`>= 1`).
        duration_ticks: u32,
    },
    /// High-speed directional burst overriding base velocity for `duration_ticks`.
    DashBurst {
        /// World-space dash direction (normalized on activation).
        direction: Vec3,
        /// Dash speed (`m/s`).
        speed: f32,
        /// Duration in fixed ticks (`>= 1`).
        duration_ticks: u32,
    },
    /// Exponentially decaying additive knockback impulse (`MixMode::Additive`).
    KnockbackDecay {
        /// Initial impulse velocity at `elapsed_ticks == 0` (`m/s`).
        initial_velocity: Vec3,
        /// Exponential decay constant (`1/s`).
        decay_rate: f32,
        /// Duration in fixed ticks (`>= 1`).
        duration_ticks: u32,
    },
}

impl LayeredMove {
    /// Default priority for this move variant.
    #[must_use]
    pub const fn default_priority(&self) -> u8 {
        match self {
            Self::KnockbackDecay { .. } => 5,
            Self::JumpImpulse { .. } => 10,
            Self::LaunchVelocity { .. } | Self::DashBurst { .. } => 15,
            Self::RootMotionWarp { .. } => 20,
        }
    }

    /// Default [`MixMode`] for this move variant.
    #[must_use]
    pub const fn default_mix_mode(&self) -> MixMode {
        match self {
            Self::JumpImpulse { .. } => MixMode::OverrideVertical,
            Self::LaunchVelocity { mix_mode, .. } => *mix_mode,
            Self::RootMotionWarp { .. } | Self::DashBurst { .. } => MixMode::Override,
            Self::KnockbackDecay { .. } => MixMode::Additive,
        }
    }

    /// Default total duration in fixed simulation ticks (`>= 1`).
    #[must_use]
    pub fn duration_ticks(&self) -> u32 {
        match self {
            Self::JumpImpulse { .. } => 1,
            Self::LaunchVelocity { duration_ticks, .. }
            | Self::RootMotionWarp { duration_ticks, .. }
            | Self::DashBurst { duration_ticks, .. }
            | Self::KnockbackDecay { duration_ticks, .. } => (*duration_ticks).max(1),
        }
    }
}

/// Active slot entry stored inline inside [`LayeredMoveStack`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ActiveLayeredMove {
    /// Deterministic local move identifier.
    pub id: u32,
    /// Move payload and parameters.
    pub kind: LayeredMove,
    /// Arbitration mix mode.
    pub mix_mode: MixMode,
    /// Tie-breaking priority (higher overrides lower).
    pub priority: u8,
    /// Simulation tick when this move was queued.
    pub start_tick: u64,
    /// Number of full simulation ticks already consumed (`0..duration_ticks`).
    pub elapsed_ticks: u32,
    /// Actor world position captured when the move started ticking.
    pub start_pos: Vec3,
    /// Whether `start_pos` has been initialized on its first substep.
    pub started: bool,
    /// Optional movement mode requested on the first tick of this move.
    pub preferred_mode: Option<MoverModeId>,
}

impl ActiveLayeredMove {
    /// Compare every field including exact IEEE-754 float bits.
    #[must_use]
    pub fn bit_exact_eq(&self, other: &Self) -> bool {
        let kind_eq = match (self.kind, other.kind) {
            (
                LayeredMove::JumpImpulse { upward_speed: a },
                LayeredMove::JumpImpulse { upward_speed: b },
            ) => a.to_bits() == b.to_bits(),
            (
                LayeredMove::LaunchVelocity {
                    velocity: va,
                    duration_ticks: da,
                    mix_mode: ma,
                },
                LayeredMove::LaunchVelocity {
                    velocity: vb,
                    duration_ticks: db,
                    mix_mode: mb,
                },
            ) => vec3_bit_eq(va, vb) && da == db && ma == mb,
            (
                LayeredMove::RootMotionWarp {
                    target_pos: ta,
                    duration_ticks: da,
                },
                LayeredMove::RootMotionWarp {
                    target_pos: tb,
                    duration_ticks: db,
                },
            ) => vec3_bit_eq(ta, tb) && da == db,
            (
                LayeredMove::DashBurst {
                    direction: da,
                    speed: sa,
                    duration_ticks: ta,
                },
                LayeredMove::DashBurst {
                    direction: db,
                    speed: sb,
                    duration_ticks: tb,
                },
            ) => vec3_bit_eq(da, db) && sa.to_bits() == sb.to_bits() && ta == tb,
            (
                LayeredMove::KnockbackDecay {
                    initial_velocity: va,
                    decay_rate: ra,
                    duration_ticks: ta,
                },
                LayeredMove::KnockbackDecay {
                    initial_velocity: vb,
                    decay_rate: rb,
                    duration_ticks: tb,
                },
            ) => vec3_bit_eq(va, vb) && ra.to_bits() == rb.to_bits() && ta == tb,
            _ => false,
        };

        kind_eq
            && self.id == other.id
            && self.mix_mode == other.mix_mode
            && self.priority == other.priority
            && self.start_tick == other.start_tick
            && self.elapsed_ticks == other.elapsed_ticks
            && vec3_bit_eq(self.start_pos, other.start_pos)
            && self.started == other.started
            && self.preferred_mode == other.preferred_mode
    }

    fn mix_into_hash(&self, hash: &mut u64) {
        fnv1a_mix(hash, &self.id.to_le_bytes());
        fnv1a_mix(hash, &[self.priority]);
        fnv1a_mix(hash, &self.start_tick.to_le_bytes());
        fnv1a_mix(hash, &self.elapsed_ticks.to_le_bytes());
        fnv1a_mix(hash, &self.start_pos.x.to_bits().to_le_bytes());
        fnv1a_mix(hash, &self.start_pos.y.to_bits().to_le_bytes());
        fnv1a_mix(hash, &self.start_pos.z.to_bits().to_le_bytes());
        fnv1a_mix(hash, &[u8::from(self.started)]);
        match self.kind {
            LayeredMove::JumpImpulse { upward_speed } => {
                fnv1a_mix(hash, &[0]);
                fnv1a_mix(hash, &upward_speed.to_bits().to_le_bytes());
            }
            LayeredMove::LaunchVelocity {
                velocity,
                duration_ticks,
                ..
            } => {
                fnv1a_mix(hash, &[1]);
                fnv1a_mix(hash, &velocity.x.to_bits().to_le_bytes());
                fnv1a_mix(hash, &velocity.y.to_bits().to_le_bytes());
                fnv1a_mix(hash, &velocity.z.to_bits().to_le_bytes());
                fnv1a_mix(hash, &duration_ticks.to_le_bytes());
            }
            LayeredMove::RootMotionWarp {
                target_pos,
                duration_ticks,
            } => {
                fnv1a_mix(hash, &[2]);
                fnv1a_mix(hash, &target_pos.x.to_bits().to_le_bytes());
                fnv1a_mix(hash, &target_pos.y.to_bits().to_le_bytes());
                fnv1a_mix(hash, &target_pos.z.to_bits().to_le_bytes());
                fnv1a_mix(hash, &duration_ticks.to_le_bytes());
            }
            LayeredMove::DashBurst {
                direction,
                speed,
                duration_ticks,
            } => {
                fnv1a_mix(hash, &[3]);
                fnv1a_mix(hash, &direction.x.to_bits().to_le_bytes());
                fnv1a_mix(hash, &direction.y.to_bits().to_le_bytes());
                fnv1a_mix(hash, &direction.z.to_bits().to_le_bytes());
                fnv1a_mix(hash, &speed.to_bits().to_le_bytes());
                fnv1a_mix(hash, &duration_ticks.to_le_bytes());
            }
            LayeredMove::KnockbackDecay {
                initial_velocity,
                decay_rate,
                duration_ticks,
            } => {
                fnv1a_mix(hash, &[4]);
                fnv1a_mix(hash, &initial_velocity.x.to_bits().to_le_bytes());
                fnv1a_mix(hash, &initial_velocity.y.to_bits().to_le_bytes());
                fnv1a_mix(hash, &initial_velocity.z.to_bits().to_le_bytes());
                fnv1a_mix(hash, &decay_rate.to_bits().to_le_bytes());
                fnv1a_mix(hash, &duration_ticks.to_le_bytes());
            }
        }
    }
}

/// Fixed-capacity inline stack of active [`LayeredMove`]s (zero heap allocation).
///
/// Mirrors `FLayeredMoveGroup` (`LayeredMoveGroup.h`) and `FMovementMixer` (`MovementMixer.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LayeredMoveStack {
    slots: [Option<ActiveLayeredMove>; MAX_LAYERED_MOVES],
    next_id: u32,
}

impl Default for LayeredMoveStack {
    fn default() -> Self {
        Self::new()
    }
}

impl LayeredMoveStack {
    /// Construct an empty inline layered-move stack.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_LAYERED_MOVES],
            next_id: 1,
        }
    }

    /// Number of currently queued/active layered moves.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Whether the stack contains no active moves.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_count() == 0
    }

    /// Queue a [`LayeredMove`] using its default priority and [`MixMode`].
    pub fn push(&mut self, kind: LayeredMove, current_tick: u64, current_pos: Vec3) -> Option<u32> {
        let preferred_mode = match kind {
            LayeredMove::JumpImpulse { .. } => Some(MoverModeId::Falling),
            LayeredMove::LaunchVelocity { velocity, .. } if velocity.y > 0.0 => {
                Some(MoverModeId::Falling)
            }
            _ => None,
        };
        self.push_with_options(
            kind,
            kind.default_priority(),
            kind.default_mix_mode(),
            current_tick,
            current_pos,
            preferred_mode,
        )
    }

    /// Queue a [`LayeredMove`] with explicit priority, mix mode, and optional preferred mode.
    pub fn push_with_options(
        &mut self,
        kind: LayeredMove,
        priority: u8,
        mix_mode: MixMode,
        current_tick: u64,
        current_pos: Vec3,
        preferred_mode: Option<MoverModeId>,
    ) -> Option<u32> {
        let slot = self.slots.iter_mut().find(|s| s.is_none())?;
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        *slot = Some(ActiveLayeredMove {
            id,
            kind,
            mix_mode,
            priority,
            start_tick: current_tick,
            elapsed_ticks: 0,
            start_pos: current_pos,
            started: false,
            preferred_mode,
        });
        Some(id)
    }

    /// Clear all active layered moves.
    pub fn clear(&mut self) {
        self.slots = [None; MAX_LAYERED_MOVES];
    }

    /// Iterate active move slots in deterministic slot order.
    pub fn iter(&self) -> impl Iterator<Item = &ActiveLayeredMove> {
        self.slots.iter().filter_map(|s| s.as_ref())
    }

    /// Whether any active [`LayeredMove::RootMotionWarp`] is currently running.
    #[must_use]
    pub fn has_root_motion_warp(&self) -> bool {
        self.iter()
            .any(|m| matches!(m.kind, LayeredMove::RootMotionWarp { .. }))
    }

    /// Latch initial `start_pos` for newly active moves prior to generating velocities.
    fn initialize_unstarted(&mut self, current_pos: Vec3) {
        for entry in self.slots.iter_mut().flatten() {
            if !entry.started {
                entry.start_pos = current_pos;
                entry.started = true;
            }
        }
    }

    /// Mix all active layered moves deterministically on top of `mode_move`.
    ///
    /// Priority rules (`FMovementMixer::CheckPriority`, `MovementMixer.cpp`):
    /// 1. Highest `priority` wins conflicting overrides; ties break by earliest `start_tick`, then `id`.
    /// 2. `MixMode::Override` replaces the mode's `linear_velocity`.
    /// 3. `MixMode::OverrideVertical` replaces `linear_velocity.y` while keeping `linear_velocity.xz()`.
    /// 4. `MixMode::Additive` contributions accumulate linearly on top.
    #[must_use]
    pub fn mix_into_proposed_move(
        &self,
        mode_move: ProposedMove,
        orientation_yaw: f32,
        dt_s: f32,
        allow_preferred_mode: bool,
    ) -> ProposedMove {
        let mut active_indices = [0_usize; MAX_LAYERED_MOVES];
        let mut count = 0_usize;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.is_some() {
                active_indices[count] = idx;
                count += 1;
            }
        }

        if count == 0 {
            return mode_move;
        }

        // Deterministic sort: highest priority first, then earliest start_tick, then lowest id.
        let slice = &mut active_indices[..count];
        slice.sort_by(|&ia, &ib| {
            let a = self.slots[ia].as_ref();
            let b = self.slots[ib].as_ref();
            match (a, b) {
                (Some(ma), Some(mb)) => mb
                    .priority
                    .cmp(&ma.priority)
                    .then_with(|| ma.start_tick.cmp(&mb.start_tick))
                    .then_with(|| ma.id.cmp(&mb.id)),
                _ => std::cmp::Ordering::Equal,
            }
        });

        let mut out = mode_move;
        let mut best_override: Option<(u8, Vec3, Option<MoverModeId>)> = None;
        let mut best_override_vertical: Option<(u8, f32, Option<MoverModeId>)> = None;
        let mut additive_vel = Vec3::ZERO;
        let mut additive_preferred: Option<MoverModeId> = None;

        let safe_dt = dt_s.max(1e-6);

        for &idx in slice.iter() {
            let Some(entry) = self.slots[idx].as_ref() else {
                continue;
            };
            let contrib_vel = Self::evaluate_entry_velocity(entry, orientation_yaw, safe_dt);
            let pref = if allow_preferred_mode && entry.elapsed_ticks == 0 {
                entry.preferred_mode
            } else {
                None
            };

            match entry.mix_mode {
                MixMode::Override => {
                    if best_override.is_none() {
                        best_override = Some((entry.priority, contrib_vel, pref));
                    }
                }
                MixMode::OverrideVertical => {
                    if best_override_vertical.is_none() {
                        best_override_vertical = Some((entry.priority, contrib_vel.y, pref));
                    }
                }
                MixMode::Additive => {
                    additive_vel += contrib_vel;
                    if additive_preferred.is_none() {
                        additive_preferred = pref;
                    }
                }
            }
        }

        if let Some((ovr_prio, ovr_vel, ovr_pref)) = best_override {
            out.linear_velocity = ovr_vel;
            out.mix_mode = MixMode::Override;
            if out.preferred_mode.is_none() {
                out.preferred_mode = ovr_pref;
            }
            if let Some((vert_prio, vert_y, vert_pref)) = best_override_vertical
                && vert_prio >= ovr_prio
            {
                out.linear_velocity.y = vert_y;
                if out.preferred_mode.is_none() {
                    out.preferred_mode = vert_pref;
                }
            }
        } else if let Some((_, vert_y, vert_pref)) = best_override_vertical {
            out.linear_velocity.y = vert_y;
            out.mix_mode = MixMode::OverrideVertical;
            if out.preferred_mode.is_none() {
                out.preferred_mode = vert_pref;
            }
        }

        if additive_vel != Vec3::ZERO {
            out.linear_velocity += additive_vel;
        }
        if out.preferred_mode.is_none() {
            out.preferred_mode = additive_preferred;
        }

        out
    }

    #[must_use]
    fn evaluate_entry_velocity(entry: &ActiveLayeredMove, orientation_yaw: f32, dt_s: f32) -> Vec3 {
        match entry.kind {
            LayeredMove::JumpImpulse { upward_speed } => Vec3::new(0.0, upward_speed, 0.0),
            LayeredMove::LaunchVelocity { velocity, .. } => velocity,
            LayeredMove::RootMotionWarp {
                target_pos,
                duration_ticks,
            } => {
                let total_ticks = duration_ticks.max(1) as f32;
                (target_pos - entry.start_pos) / (total_ticks * dt_s)
            }
            LayeredMove::DashBurst {
                direction, speed, ..
            } => {
                let dir = if direction.length_squared() > 1e-8 {
                    direction.normalize()
                } else {
                    forward_from_yaw(orientation_yaw)
                };
                dir * speed
            }
            LayeredMove::KnockbackDecay {
                initial_velocity,
                decay_rate,
                ..
            } => {
                let elapsed_s = entry.elapsed_ticks as f32 * dt_s;
                let attenuation = (-decay_rate.max(0.0) * elapsed_s).exp();
                initial_velocity * attenuation
            }
        }
    }

    /// Advance move lifetimes by 1 simulation tick and retire expired moves.
    ///
    /// Called once per frame after the substep loop consumes `> 0` ms so single-tick moves are
    /// never discarded prematurely on a 0-ms transition substep (`bRemoveFinishedLayeredMoves`).
    fn advance_and_retire(&mut self, events: &mut MoverEventBuffer) {
        for slot in &mut self.slots {
            if let Some(entry) = slot {
                entry.elapsed_ticks = entry.elapsed_ticks.saturating_add(1);
                if entry.elapsed_ticks >= entry.kind.duration_ticks() {
                    let finished_id = entry.id;
                    *slot = None;
                    events.push(MoverEvent::LayeredMoveFinished {
                        move_id: finished_id,
                    });
                }
            }
        }
    }

    /// Bit-exact equality check across every active slot and ID counter.
    #[must_use]
    pub fn bit_exact_eq(&self, other: &Self) -> bool {
        if self.next_id != other.next_id {
            return false;
        }
        for (a, b) in self.slots.iter().zip(other.slots.iter()) {
            match (a, b) {
                (None, None) => {}
                (Some(ea), Some(eb)) => {
                    if !ea.bit_exact_eq(eb) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn mix_into_hash(&self, hash: &mut u64) {
        fnv1a_mix(hash, &self.next_id.to_le_bytes());
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot {
                fnv1a_mix(hash, &[idx as u8]);
                entry.mix_into_hash(hash);
            }
        }
    }
}

// ============================================================================
// 3. MoverSyncState & MoverAuxState (Strict Rollback Partitioning)
// ============================================================================

/// Authoritative, rollback-replicated Mover 2.0 kinematic state.
///
/// Mirrors `FMoverSyncState` + `FMoverDefaultSyncState` (`MoverSyncState.h`,
/// `MoverDataModelTypes.h`). Intentionally `Copy` and zero-allocation so rollback history ring
/// buffers snapshot and restore bit-for-bit without heap clones.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MoverSyncState {
    /// World-space actor center position (`m`).
    pub position: Vec3,
    /// World-space linear velocity (`m/s`).
    pub velocity: Vec3,
    /// Facing yaw angle in radians (`0.0` = `-Z` forward).
    pub orientation_yaw: f32,
    /// Active movement mode at the start/end of the simulation step.
    pub active_mode: MoverModeId,
    /// Optional dynamic or static base node ID the actor is standing on.
    pub movement_base_id: Option<NodeId>,
    /// Whether the actor currently has valid walkable floor contact.
    pub is_grounded: bool,
    /// Normal of the last valid floor or slide surface (`+Y` default).
    pub floor_normal: Vec3,
    /// Monotonic deterministic simulation tick counter.
    pub sim_tick: u64,
    /// Active inline stack of temporary [`LayeredMove`]s.
    pub layered_moves: LayeredMoveStack,
}

impl Default for MoverSyncState {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking)
    }
}

impl MoverSyncState {
    /// Construct a new sync state at `position` in `active_mode`.
    #[must_use]
    pub const fn new(position: Vec3, active_mode: MoverModeId) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            orientation_yaw: 0.0,
            active_mode,
            movement_base_id: None,
            is_grounded: matches!(active_mode, MoverModeId::Walking | MoverModeId::Sliding),
            floor_normal: Vec3::Y,
            sim_tick: 0,
            layered_moves: LayeredMoveStack::new(),
        }
    }

    /// Strict IEEE-754 bit-exact equality comparison for rollback verification.
    #[must_use]
    pub fn bit_exact_eq(&self, other: &Self) -> bool {
        vec3_bit_eq(self.position, other.position)
            && vec3_bit_eq(self.velocity, other.velocity)
            && self.orientation_yaw.to_bits() == other.orientation_yaw.to_bits()
            && self.active_mode == other.active_mode
            && self.movement_base_id == other.movement_base_id
            && self.is_grounded == other.is_grounded
            && vec3_bit_eq(self.floor_normal, other.floor_normal)
            && self.sim_tick == other.sim_tick
            && self.layered_moves.bit_exact_eq(&other.layered_moves)
    }

    /// Deterministic 64-bit hash across all bit-exact sync state fields.
    #[must_use]
    pub fn state_hash_u64(&self) -> u64 {
        let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
        fnv1a_mix(&mut hash, &self.position.x.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.position.y.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.position.z.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.velocity.x.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.velocity.y.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.velocity.z.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.orientation_yaw.to_bits().to_le_bytes());
        let mode_byte = match self.active_mode {
            MoverModeId::Falling => 0_u8,
            MoverModeId::Walking => 1,
            MoverModeId::Flying => 2,
            MoverModeId::Swimming => 3,
            MoverModeId::Sliding => 4,
            MoverModeId::RailGrind => 5,
        };
        fnv1a_mix(&mut hash, &[mode_byte, u8::from(self.is_grounded)]);
        if let Some(base) = self.movement_base_id {
            fnv1a_mix(&mut hash, &[1]);
            fnv1a_mix(&mut hash, &base.index.to_le_bytes());
            fnv1a_mix(&mut hash, &base.generation.get().to_le_bytes());
        } else {
            fnv1a_mix(&mut hash, &[0]);
        }
        fnv1a_mix(&mut hash, &self.floor_normal.x.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.floor_normal.y.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.floor_normal.z.to_bits().to_le_bytes());
        fnv1a_mix(&mut hash, &self.sim_tick.to_le_bytes());
        self.layered_moves.mix_into_hash(&mut hash);
        hash
    }
}

/// Low-frequency auxiliary state controlling speed caps, gravity scale, and resource modifiers.
///
/// Mirrors `FMoverAuxStateContext` (`MoverSyncState.h`), cleanly separated from
/// [`MoverSyncState`] so gameplay modifiers do not pollute per-frame kinematic rollback records.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MoverAuxState {
    /// Optional explicit override for horizontal max speed (`m/s`).
    pub max_speed_override: Option<f32>,
    /// Multiplier applied to world gravity (`1.0` = standard).
    pub gravity_scale: f32,
    /// Whether sprint/stamina is exhausted, scaling max speed downward.
    pub stamina_exhausted: bool,
    /// Speed multiplier applied when `stamina_exhausted == true`.
    pub stamina_exhausted_speed_scale: f32,
    /// Optional world-space water plane elevation (`m`) for [`MoverModeId::Swimming`] transitions.
    pub water_surface_y: Option<f32>,
}

impl Default for MoverAuxState {
    fn default() -> Self {
        Self {
            max_speed_override: None,
            gravity_scale: 1.0,
            stamina_exhausted: false,
            stamina_exhausted_speed_scale: 0.55,
            water_surface_y: None,
        }
    }
}

impl MoverAuxState {
    /// Compute effective maximum speed factoring in `max_speed_override` and `stamina_exhausted`.
    #[must_use]
    pub fn effective_max_speed(&self, base_max_speed: f32) -> f32 {
        let base = self.max_speed_override.unwrap_or(base_max_speed).max(0.0);
        if self.stamina_exhausted {
            base * self.stamina_exhausted_speed_scale.clamp(0.0, 1.0)
        } else {
            base
        }
    }

    /// Compute effective gravity acceleration (`m/s^2`).
    #[must_use]
    pub fn effective_gravity(&self, base_gravity: f32) -> f32 {
        base_gravity * self.gravity_scale
    }
}

// ============================================================================
// 4. Simulation Inputs, Events, FeelSpec & Controller
// ============================================================================

/// Per-tick movement input command.
///
/// Mirrors `FCharacterDefaultInputs` (`MoverDataModelTypes.h`).
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MoverInput {
    /// World-space directional move intent (`[-1, 1]` per axis).
    pub move_intent: Vec3,
    /// Optional target facing yaw in radians (`None` aligns toward `move_intent` if non-zero).
    pub orientation_intent_yaw: Option<f32>,
    /// Rising-edge jump press for this tick.
    pub jump_just_pressed: bool,
    /// Jump button held state.
    pub jump_held: bool,
    /// Slide / crouch trigger.
    pub crouch_or_slide_pressed: bool,
    /// Rising-edge flight toggle.
    pub fly_toggle_pressed: bool,
    /// Request snapping to a nearby [`GrindRail`].
    pub rail_grind_requested: bool,
    /// Optional explicit mode override.
    pub suggested_mode: Option<MoverModeId>,
}

/// Simulation events emitted during a tick.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum MoverEvent {
    /// Movement mode transitioned during a substep.
    ModeChanged {
        from: MoverModeId,
        to: MoverModeId,
        substep_index: u8,
        refunded_ms: f32,
    },
    /// Landed on a walkable floor surface.
    Landed {
        impact_speed_mps: f32,
        floor_normal: Vec3,
        movement_base_id: Option<NodeId>,
        refunded_ms: f32,
    },
    /// Initiated a jump impulse.
    Jumped { start_y: f32 },
    /// Attached to a grind rail.
    RailAttached { rail_index: usize },
    /// A layered move completed its duration and retired.
    LayeredMoveFinished { move_id: u32 },
}

/// Zero-alloc fixed buffer of [`MoverEvent`]s produced by a single simulation step.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MoverEventBuffer {
    items: [Option<MoverEvent>; MAX_MOVER_EVENTS],
    len: usize,
}

impl Default for MoverEventBuffer {
    fn default() -> Self {
        Self {
            items: [None; MAX_MOVER_EVENTS],
            len: 0,
        }
    }
}

impl MoverEventBuffer {
    fn push(&mut self, event: MoverEvent) {
        if self.len < MAX_MOVER_EVENTS {
            self.items[self.len] = Some(event);
            self.len += 1;
        }
    }

    /// Number of recorded events.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether zero events were emitted.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterate recorded events in emission order.
    pub fn iter(&self) -> impl Iterator<Item = &MoverEvent> {
        self.items[..self.len].iter().filter_map(|e| e.as_ref())
    }
}

/// Telemetry returned by [`MoverController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MoverStepOutput {
    /// Number of substeps executed within this frame (>= 1 when `dt_s > 0`).
    pub substeps_executed: u8,
    /// Total milliseconds refunded across mid-tick mode transitions during this frame.
    pub total_refunded_ms: f32,
    /// Final mixed [`ProposedMove`] executed by the last substep.
    pub proposed_move: ProposedMove,
    /// Simulation events emitted during this frame.
    pub events: MoverEventBuffer,
}

/// Data-driven `FeelSpec` parameters for [`MoverController`].
///
/// Mirrors `UCommonLegacyMovementSettings` (`CommonLegacyMovementSettings.h`) and
/// `UMoverDeveloperSettings::MaxTimesToRefundSubstep`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MoverFeelSpec {
    /// Maximum grounded walking speed (`m/s`).
    pub walk_max_speed: f32,
    /// Grounded acceleration rate (`m/s^2`).
    pub walk_acceleration: f32,
    /// Grounded braking deceleration (`m/s^2`).
    pub walk_deceleration: f32,
    /// Ground directional friction (`1/s`).
    pub ground_friction: f32,
    /// Upward jump impulse speed (`m/s`).
    pub jump_upwards_speed: f32,
    /// Fraction of ground acceleration available while airborne (`0.0..=1.0`).
    pub air_control_fraction: f32,
    /// Lateral air drag deceleration when no input is held (`m/s^2`).
    pub air_deceleration: f32,
    /// Standard downward gravity magnitude (`m/s^2`).
    pub gravity_mps2: f32,
    /// Terminal downward falling speed (`m/s`).
    pub terminal_vertical_speed: f32,
    /// Maximum walkable floor slope angle (`deg`).
    pub max_walk_slope_deg: f32,
    /// Character sphere/capsule collision radius (`m`).
    pub capsule_radius: f32,
    /// Downward floor probe distance (`m`).
    pub floor_sweep_distance: f32,
    /// Maximum 3D flying speed (`m/s`).
    pub fly_max_speed: f32,
    /// Maximum swimming speed (`m/s`).
    pub swim_max_speed: f32,
    /// Immersion depth beneath `water_surface_y` triggering [`MoverModeId::Swimming`] (`m`).
    pub swim_immersion_depth: f32,
    /// Ground friction while sliding (`1/s`).
    pub slide_friction: f32,
    /// Slope acceleration boost while sliding downhill (`m/s^2`).
    pub slide_slope_accel: f32,
    /// Minimum horizontal speed to enter or sustain [`MoverModeId::Sliding`] (`m/s`).
    pub slide_min_exit_speed: f32,
    /// Constant speed along a grind rail (`m/s`).
    pub rail_grind_speed: f32,
    /// Snap search radius around [`GrindRail`] segments (`m`).
    pub rail_snap_radius: f32,
    /// Maximum mid-tick substep iterations per frame (guards against ping-pong refunds).
    pub max_substeps_per_tick: u8,
    /// Collision bitmask used when querying [`PhysicsWorldState`].
    pub collision_mask: u32,
}

impl Default for MoverFeelSpec {
    fn default() -> Self {
        Self {
            walk_max_speed: 8.0,
            walk_acceleration: 40.0,
            walk_deceleration: 40.0,
            ground_friction: 8.0,
            jump_upwards_speed: 5.5,
            air_control_fraction: 0.4,
            air_deceleration: 2.0,
            gravity_mps2: 9.81,
            terminal_vertical_speed: 35.0,
            max_walk_slope_deg: 45.0,
            capsule_radius: 0.5,
            floor_sweep_distance: 0.15,
            fly_max_speed: 12.0,
            swim_max_speed: 4.5,
            swim_immersion_depth: 0.5,
            slide_friction: 0.6,
            slide_slope_accel: 14.0,
            slide_min_exit_speed: 2.0,
            rail_grind_speed: 11.0,
            rail_snap_radius: 1.0,
            max_substeps_per_tick: 8,
            collision_mask: 1,
        }
    }
}

impl MoverFeelSpec {
    /// Cosine of `max_walk_slope_deg` clamped cleanly to `[0.0, 1.0]`.
    #[must_use]
    pub fn max_walk_slope_cosine(&self) -> f32 {
        self.max_walk_slope_deg.to_radians().cos().clamp(0.0, 1.0)
    }

    /// Export Mover 2.0 tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "mover2.walk_max_speed".into(),
                intent: "Maximum grounded locomotion speed".into(),
                unit: "m/s".into(),
                min: 0.5,
                max: 30.0,
                default_value: f64::from(self.walk_max_speed),
            },
            FeelSpecKnob {
                key: "mover2.walk_acceleration".into(),
                intent: "Ground horizontal acceleration toward target intent".into(),
                unit: "m/s^2".into(),
                min: 1.0,
                max: 200.0,
                default_value: f64::from(self.walk_acceleration),
            },
            FeelSpecKnob {
                key: "mover2.ground_friction".into(),
                intent: "Ground velocity turning traction and drag".into(),
                unit: "1/s".into(),
                min: 0.0,
                max: 40.0,
                default_value: f64::from(self.ground_friction),
            },
            FeelSpecKnob {
                key: "mover2.jump_upwards_speed".into(),
                intent: "Instantaneous vertical speed applied by JumpImpulse".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 25.0,
                default_value: f64::from(self.jump_upwards_speed),
            },
            FeelSpecKnob {
                key: "mover2.air_control_fraction".into(),
                intent: "Fraction of ground steering authority retained while Falling".into(),
                unit: "ratio".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.air_control_fraction),
            },
            FeelSpecKnob {
                key: "mover2.gravity_mps2".into(),
                intent: "Baseline downward gravitational acceleration".into(),
                unit: "m/s^2".into(),
                min: 0.0,
                max: 50.0,
                default_value: f64::from(self.gravity_mps2),
            },
            FeelSpecKnob {
                key: "mover2.max_walk_slope_deg".into(),
                intent: "Maximum floor inclination walkable without transitioning to Sliding"
                    .into(),
                unit: "deg".into(),
                min: 5.0,
                max: 80.0,
                default_value: f64::from(self.max_walk_slope_deg),
            },
            FeelSpecKnob {
                key: "mover2.capsule_radius".into(),
                intent: "Sweep sphere/capsule radius for floor and obstacle collision".into(),
                unit: "m".into(),
                min: 0.1,
                max: 2.5,
                default_value: f64::from(self.capsule_radius),
            },
            FeelSpecKnob {
                key: "mover2.fly_max_speed".into(),
                intent: "Maximum 3D speed in Flying mode".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 60.0,
                default_value: f64::from(self.fly_max_speed),
            },
            FeelSpecKnob {
                key: "mover2.swim_max_speed".into(),
                intent: "Maximum 3D speed in Swimming mode".into(),
                unit: "m/s".into(),
                min: 0.5,
                max: 20.0,
                default_value: f64::from(self.swim_max_speed),
            },
            FeelSpecKnob {
                key: "mover2.slide_friction".into(),
                intent: "Surface friction while in Sliding mode".into(),
                unit: "1/s".into(),
                min: 0.0,
                max: 15.0,
                default_value: f64::from(self.slide_friction),
            },
            FeelSpecKnob {
                key: "mover2.rail_grind_speed".into(),
                intent: "Traversal speed along GrindRail geometry".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 40.0,
                default_value: f64::from(self.rail_grind_speed),
            },
        ]
    }
}

/// Deterministic Mover 2.0 character & actor controller over [`PhysicsWorldState`].
///
/// Separates authoritative [`MoverSyncState`] from [`MoverAuxState`] and runs a
/// time-refunding substep state machine mirroring `UMovementModeStateMachine::OnSimulationTick`.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MoverController {
    /// Rollback-replicated kinematic state.
    pub sync: MoverSyncState,
    /// Rarely-changing auxiliary simulation modifiers.
    pub aux: MoverAuxState,
    /// Tuning configuration.
    pub feel: MoverFeelSpec,
    /// Active grind rail index when `sync.active_mode == MoverModeId::RailGrind`.
    active_rail_index: Option<usize>,
    /// Sign (+1 or -1) of travel along the active rail segment.
    active_rail_dir_sign: f32,
}

impl MoverController {
    /// Construct a new Mover 2.0 controller at `position` in `initial_mode`.
    #[must_use]
    pub fn new(position: Vec3, initial_mode: MoverModeId, feel: MoverFeelSpec) -> Self {
        Self {
            sync: MoverSyncState::new(position, initial_mode),
            aux: MoverAuxState::default(),
            feel,
            active_rail_index: None,
            active_rail_dir_sign: 1.0,
        }
    }

    /// Queue a [`LayeredMove`] into [`MoverSyncState::layered_moves`].
    pub fn queue_layered_move(&mut self, kind: LayeredMove) -> Option<u32> {
        self.sync
            .layered_moves
            .push(kind, self.sync.sim_tick, self.sync.position)
    }

    /// Queue a [`LayeredMove`] with explicit priority, mix mode, and optional preferred mode.
    pub fn queue_layered_move_with_options(
        &mut self,
        kind: LayeredMove,
        priority: u8,
        mix_mode: MixMode,
        preferred_mode: Option<MoverModeId>,
    ) -> Option<u32> {
        self.sync.layered_moves.push_with_options(
            kind,
            priority,
            mix_mode,
            self.sync.sim_tick,
            self.sync.position,
            preferred_mode,
        )
    }

    /// Capture an exact rollback snapshot of [`MoverSyncState`].
    #[must_use]
    pub const fn snapshot_sync_state(&self) -> MoverSyncState {
        self.sync
    }

    /// Restore an exact rollback snapshot of [`MoverSyncState`].
    pub fn restore_sync_state(&mut self, snapshot: MoverSyncState) {
        self.sync = snapshot;
        if self.sync.active_mode != MoverModeId::RailGrind {
            self.active_rail_index = None;
        }
    }

    /// Advance the Mover 2.0 simulation by `dt_s` seconds against `world`.
    pub fn step(
        &mut self,
        input: &MoverInput,
        world: &PhysicsWorldState,
        dt_s: f32,
    ) -> MoverStepOutput {
        let mut output = MoverStepOutput::default();
        if dt_s <= 0.0 || !dt_s.is_finite() {
            return output;
        }

        // Handle explicit one-shot input requests prior to substepping.
        if input.jump_just_pressed
            && matches!(
                self.sync.active_mode,
                MoverModeId::Walking | MoverModeId::Sliding | MoverModeId::RailGrind
            )
        {
            self.queue_layered_move(LayeredMove::JumpImpulse {
                upward_speed: self.feel.jump_upwards_speed,
            });
            output.events.push(MoverEvent::Jumped {
                start_y: self.sync.position.y,
            });
        }

        if input.fly_toggle_pressed {
            let from = self.sync.active_mode;
            let to = if from == MoverModeId::Flying {
                MoverModeId::Falling
            } else {
                MoverModeId::Flying
            };
            if from != to {
                self.sync.active_mode = to;
                self.sync.is_grounded = false;
                self.sync.movement_base_id = None;
                output.events.push(MoverEvent::ModeChanged {
                    from,
                    to,
                    substep_index: 0,
                    refunded_ms: dt_s * 1000.0,
                });
            }
        }

        if let Some(suggested) = input.suggested_mode
            && suggested != self.sync.active_mode
        {
            let from = self.sync.active_mode;
            self.sync.active_mode = suggested;
            output.events.push(MoverEvent::ModeChanged {
                from,
                to: suggested,
                substep_index: 0,
                refunded_ms: dt_s * 1000.0,
            });
        }

        self.sync
            .layered_moves
            .initialize_unstarted(self.sync.position);

        let mut remaining_ms = dt_s * 1000.0;
        let max_substeps = self.feel.max_substeps_per_tick.max(1);
        let mut substep_idx = 0_u8;
        let mut any_time_consumed = false;

        while remaining_ms > 1e-4 && substep_idx < max_substeps {
            let substep_dt = remaining_ms * 0.001;

            // Pre-sweep mode transition checks (water immersion, rail attach, crouch slide).
            if let TransitionEval::Transition {
                next_mode,
                remaining_ms: refunded,
            } = self.evaluate_pre_sweep_transition(input, world, remaining_ms)
            {
                let from = self.sync.active_mode;
                if from != next_mode {
                    self.sync.active_mode = next_mode;
                    output.events.push(MoverEvent::ModeChanged {
                        from,
                        to: next_mode,
                        substep_index: substep_idx,
                        refunded_ms: refunded,
                    });
                    output.total_refunded_ms += refunded;
                    remaining_ms = refunded;
                    substep_idx = substep_idx.saturating_add(1);
                    continue;
                }
            }

            let mode_move = self.generate_mode_move(input, world, substep_dt);
            let allow_preferred = !any_time_consumed;
            let combined = self.sync.layered_moves.mix_into_proposed_move(
                mode_move,
                self.sync.orientation_yaw,
                dt_s,
                allow_preferred,
            );

            // Apply preferred mode on first activation (e.g. JumpImpulse -> Falling).
            if let Some(pref_mode) = combined.preferred_mode
                && pref_mode != self.sync.active_mode
            {
                let from = self.sync.active_mode;
                self.sync.active_mode = pref_mode;
                self.sync.is_grounded = false;
                self.sync.movement_base_id = None;
                self.active_rail_index = None;
                output.events.push(MoverEvent::ModeChanged {
                    from,
                    to: pref_mode,
                    substep_index: substep_idx,
                    refunded_ms: remaining_ms,
                });
                output.total_refunded_ms += remaining_ms;
                substep_idx = substep_idx.saturating_add(1);
                continue;
            }

            output.proposed_move = combined;
            let transition = self.simulate_mode_substep(
                input,
                world,
                &combined,
                remaining_ms,
                substep_idx,
                &mut output.events,
            );

            let next_remaining = match transition {
                TransitionEval::Stay => {
                    any_time_consumed = true;
                    0.0
                }
                TransitionEval::Transition {
                    next_mode,
                    remaining_ms: refunded,
                } => {
                    let clamped_refund = refunded.clamp(0.0, remaining_ms);
                    if remaining_ms - clamped_refund > 1e-4 {
                        any_time_consumed = true;
                    }
                    let from = self.sync.active_mode;
                    self.sync.active_mode = next_mode;
                    output.events.push(MoverEvent::ModeChanged {
                        from,
                        to: next_mode,
                        substep_index: substep_idx,
                        refunded_ms: clamped_refund,
                    });
                    output.total_refunded_ms += clamped_refund;
                    clamped_refund
                }
            };

            remaining_ms = next_remaining;
            substep_idx = substep_idx.saturating_add(1);
        }

        output.substeps_executed = substep_idx.max(1);
        self.sync.orientation_yaw = wrap_angle_pi(self.sync.orientation_yaw);
        self.sync
            .layered_moves
            .advance_and_retire(&mut output.events);
        self.sync.sim_tick = self.sync.sim_tick.saturating_add(1);
        output
    }

    #[must_use]
    fn evaluate_pre_sweep_transition(
        &mut self,
        input: &MoverInput,
        world: &PhysicsWorldState,
        remaining_ms: f32,
    ) -> TransitionEval {
        // Water volume immersion check.
        if let Some(water_y) = self.aux.water_surface_y {
            let feet_y = self.sync.position.y - self.feel.capsule_radius;
            let immersion = water_y - feet_y;
            if immersion >= self.feel.swim_immersion_depth
                && self.sync.active_mode != MoverModeId::Swimming
                && self.sync.active_mode != MoverModeId::Flying
            {
                return TransitionEval::Transition {
                    next_mode: MoverModeId::Swimming,
                    remaining_ms,
                };
            }
            if immersion < self.feel.swim_immersion_depth * 0.6
                && self.sync.active_mode == MoverModeId::Swimming
            {
                let next_mode = if self.sync.is_grounded {
                    MoverModeId::Walking
                } else {
                    MoverModeId::Falling
                };
                return TransitionEval::Transition {
                    next_mode,
                    remaining_ms,
                };
            }
        } else if self.sync.active_mode == MoverModeId::Swimming {
            return TransitionEval::Transition {
                next_mode: MoverModeId::Falling,
                remaining_ms,
            };
        }

        // Rail attach check when requested.
        if input.rail_grind_requested
            && !matches!(
                self.sync.active_mode,
                MoverModeId::RailGrind | MoverModeId::Flying
            )
            && let Some((idx, snap_pos, sign)) =
                self.find_nearest_rail(world, self.sync.position, self.sync.velocity)
        {
            self.active_rail_index = Some(idx);
            self.active_rail_dir_sign = sign;
            self.sync.position = snap_pos;
            self.sync.is_grounded = false;
            return TransitionEval::Transition {
                next_mode: MoverModeId::RailGrind,
                remaining_ms,
            };
        }

        // Walking -> Sliding when crouch/slide pressed at speed.
        if self.sync.active_mode == MoverModeId::Walking && input.crouch_or_slide_pressed {
            let horiz_speed = Vec3::new(self.sync.velocity.x, 0.0, self.sync.velocity.z).length();
            if horiz_speed >= self.feel.slide_min_exit_speed {
                return TransitionEval::Transition {
                    next_mode: MoverModeId::Sliding,
                    remaining_ms,
                };
            }
        }

        // Sliding -> Walking when slowed down and crouch released.
        if self.sync.active_mode == MoverModeId::Sliding && !input.crouch_or_slide_pressed {
            let horiz_speed = Vec3::new(self.sync.velocity.x, 0.0, self.sync.velocity.z).length();
            if horiz_speed < self.feel.slide_min_exit_speed && self.sync.is_grounded {
                return TransitionEval::Transition {
                    next_mode: MoverModeId::Walking,
                    remaining_ms,
                };
            }
        }

        TransitionEval::Stay
    }

    #[must_use]
    fn generate_mode_move(
        &self,
        input: &MoverInput,
        world: &PhysicsWorldState,
        substep_dt: f32,
    ) -> ProposedMove {
        let mut out = ProposedMove::default();
        let intent_len = input.move_intent.length();
        if intent_len > 1e-5 {
            out.has_dir_intent = true;
            out.direction_intent = if intent_len > 1.0 {
                input.move_intent / intent_len
            } else {
                input.move_intent
            };
        }

        let target_yaw = input.orientation_intent_yaw.unwrap_or_else(|| {
            let horiz = Vec3::new(input.move_intent.x, 0.0, input.move_intent.z);
            if horiz.length_squared() > 1e-5 {
                yaw_from_xz(horiz)
            } else {
                self.sync.orientation_yaw
            }
        });
        let yaw_err = angle_delta_rad(self.sync.orientation_yaw, target_yaw);
        out.angular_yaw_vel = if substep_dt > 1e-6 {
            (yaw_err / substep_dt).clamp(-12.0, 12.0)
        } else {
            0.0
        };

        let max_speed = self.aux.effective_max_speed(self.feel.walk_max_speed);

        match self.sync.active_mode {
            MoverModeId::Walking => {
                let normal = if self.sync.floor_normal.length_squared() > 1e-5 {
                    self.sync.floor_normal.normalize()
                } else {
                    Vec3::Y
                };
                let horiz_intent = Vec3::new(input.move_intent.x, 0.0, input.move_intent.z);
                let clamped_intent = if horiz_intent.length() > 1.0 {
                    horiz_intent.normalize()
                } else {
                    horiz_intent
                };
                // Project intent onto walkable floor plane.
                let slope_intent = (clamped_intent - normal * clamped_intent.dot(normal))
                    .normalize_or_zero()
                    * clamped_intent.length();
                let target_vel = slope_intent * max_speed;
                let cur_planar = self.sync.velocity - normal * self.sync.velocity.dot(normal);
                out.linear_velocity = accelerate_toward(
                    cur_planar,
                    target_vel,
                    self.feel.walk_acceleration,
                    self.feel.walk_deceleration,
                    self.feel.ground_friction,
                    substep_dt,
                );
            }
            MoverModeId::Falling => {
                let horiz_intent = Vec3::new(input.move_intent.x, 0.0, input.move_intent.z);
                let clamped_intent = if horiz_intent.length() > 1.0 {
                    horiz_intent.normalize()
                } else {
                    horiz_intent
                };
                let target_horiz = clamped_intent * max_speed;
                let cur_horiz = Vec3::new(self.sync.velocity.x, 0.0, self.sync.velocity.z);
                let next_horiz = accelerate_toward(
                    cur_horiz,
                    target_horiz,
                    self.feel.walk_acceleration * self.feel.air_control_fraction,
                    self.feel.air_deceleration,
                    0.0,
                    substep_dt,
                );
                let grav = self.aux.effective_gravity(self.feel.gravity_mps2);
                let next_y = (self.sync.velocity.y - grav * substep_dt)
                    .max(-self.feel.terminal_vertical_speed);
                out.linear_velocity = Vec3::new(next_horiz.x, next_y, next_horiz.z);
            }
            MoverModeId::Flying => {
                let fly_max = self.aux.effective_max_speed(self.feel.fly_max_speed);
                let clamped_intent = if input.move_intent.length() > 1.0 {
                    input.move_intent.normalize()
                } else {
                    input.move_intent
                };
                let target_vel = clamped_intent * fly_max;
                out.linear_velocity = accelerate_toward(
                    self.sync.velocity,
                    target_vel,
                    self.feel.walk_acceleration,
                    self.feel.walk_deceleration,
                    4.0,
                    substep_dt,
                );
            }
            MoverModeId::Swimming => {
                let swim_max = self.aux.effective_max_speed(self.feel.swim_max_speed);
                let clamped_intent = if input.move_intent.length() > 1.0 {
                    input.move_intent.normalize()
                } else {
                    input.move_intent
                };
                let mut target_vel = clamped_intent * swim_max;
                if input.jump_held {
                    target_vel.y = swim_max * 0.85;
                } else if let Some(water_y) = self.aux.water_surface_y
                    && input.move_intent.y.abs() < 1e-3
                {
                    // Gentle buoyancy trim toward neutral surface immersion height.
                    let target_y =
                        water_y - self.feel.swim_immersion_depth + self.feel.capsule_radius;
                    target_vel.y = ((target_y - self.sync.position.y) * 3.0).clamp(-2.0, 2.0);
                }
                out.linear_velocity = accelerate_toward(
                    self.sync.velocity,
                    target_vel,
                    self.feel.walk_acceleration * 0.6,
                    self.feel.walk_deceleration * 0.4,
                    3.0,
                    substep_dt,
                );
            }
            MoverModeId::Sliding => {
                let normal = if self.sync.floor_normal.length_squared() > 1e-5 {
                    self.sync.floor_normal.normalize()
                } else {
                    Vec3::Y
                };
                let cur_planar = self.sync.velocity - normal * self.sync.velocity.dot(normal);
                // Downhill gravity component projected onto slope plane.
                let grav_vec = Vec3::new(
                    0.0,
                    -self.aux.effective_gravity(self.feel.gravity_mps2),
                    0.0,
                );
                let slope_grav = grav_vec - normal * grav_vec.dot(normal);
                let slope_boost = if slope_grav.length_squared() > 1e-6 {
                    slope_grav.normalize() * self.feel.slide_slope_accel * substep_dt
                } else {
                    Vec3::ZERO
                };
                let drag = (1.0 - self.feel.slide_friction * substep_dt).max(0.0);
                out.linear_velocity = cur_planar * drag + slope_boost;
            }
            MoverModeId::RailGrind => {
                if let Some(rail_idx) = self.active_rail_index
                    && let Some(rail) = world.grind_rails.get(rail_idx)
                {
                    let seg = rail.end - rail.start;
                    let tangent = seg.normalize_or_zero();
                    out.linear_velocity =
                        tangent * (self.feel.rail_grind_speed * self.active_rail_dir_sign);
                }
            }
        }

        out
    }

    #[must_use]
    fn simulate_mode_substep(
        &mut self,
        input: &MoverInput,
        world: &PhysicsWorldState,
        proposed: &ProposedMove,
        remaining_ms: f32,
        substep_idx: u8,
        events: &mut MoverEventBuffer,
    ) -> TransitionEval {
        let substep_dt = remaining_ms * 0.001;
        self.sync.orientation_yaw =
            wrap_angle_pi(self.sync.orientation_yaw + proposed.angular_yaw_vel * substep_dt);

        match self.sync.active_mode {
            MoverModeId::Falling => {
                let move_delta = proposed.linear_velocity * substep_dt;
                let from = self.sync.position;
                let to = from + move_delta;

                // Check mid-tick water surface crossing before floor hit.
                if let Some(water_y) = self.aux.water_surface_y {
                    let threshold_y =
                        water_y - self.feel.swim_immersion_depth + self.feel.capsule_radius;
                    if from.y > threshold_y && to.y <= threshold_y && (from.y - to.y).abs() > 1e-6 {
                        let frac = ((from.y - threshold_y) / (from.y - to.y)).clamp(0.0, 1.0);
                        self.sync.position = from + move_delta * frac;
                        self.sync.velocity = proposed.linear_velocity;
                        self.sync.is_grounded = false;
                        let used_ms = remaining_ms * frac;
                        let refunded_ms = (remaining_ms - used_ms).max(0.0);
                        if refunded_ms >= MIN_REFUND_MS {
                            return TransitionEval::Transition {
                                next_mode: MoverModeId::Swimming,
                                remaining_ms: refunded_ms,
                            };
                        }
                        self.sync.active_mode = MoverModeId::Swimming;
                        return TransitionEval::Stay;
                    }
                }

                if let Some(hit) = world.shape_cast_sphere_3d(
                    from,
                    to,
                    self.feel.capsule_radius,
                    self.feel.collision_mask,
                ) {
                    let delta_len = move_delta.length();
                    let frac = if delta_len > 1e-6 {
                        (hit.distance / delta_len).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let hit_center = from + move_delta * frac + hit.normal * 1e-4;
                    let used_ms = remaining_ms * frac;
                    let refunded_ms = (remaining_ms - used_ms).max(0.0);

                    if hit.normal.y >= self.feel.max_walk_slope_cosine() && move_delta.y <= 0.0 {
                        // Walkable floor landing: cancel vertical velocity, preserve horizontal momentum!
                        let landing_pos = Vec3::new(
                            hit_center.x,
                            hit.point.y + self.feel.capsule_radius,
                            hit_center.z,
                        );
                        self.sync.position = landing_pos;
                        self.sync.velocity =
                            Vec3::new(proposed.linear_velocity.x, 0.0, proposed.linear_velocity.z);
                        self.sync.is_grounded = true;
                        self.sync.floor_normal = hit.normal;
                        self.sync.movement_base_id = hit.body_id;

                        events.push(MoverEvent::Landed {
                            impact_speed_mps: proposed.linear_velocity.y.abs(),
                            floor_normal: hit.normal,
                            movement_base_id: hit.body_id,
                            refunded_ms,
                        });

                        if refunded_ms >= MIN_REFUND_MS {
                            return TransitionEval::Transition {
                                next_mode: MoverModeId::Walking,
                                remaining_ms: refunded_ms,
                            };
                        }
                        self.sync.active_mode = MoverModeId::Walking;
                        events.push(MoverEvent::ModeChanged {
                            from: MoverModeId::Falling,
                            to: MoverModeId::Walking,
                            substep_index: substep_idx,
                            refunded_ms: 0.0,
                        });
                        return TransitionEval::Stay;
                    }

                    // Non-walkable steep or wall hit: slide remaining fraction along impact plane.
                    self.sync.position = hit_center;
                    let slid_vel = proposed.linear_velocity
                        - hit.normal * proposed.linear_velocity.dot(hit.normal);
                    self.sync.velocity = slid_vel;
                    self.sync.floor_normal = hit.normal;

                    if hit.normal.y > 0.05 && hit.normal.y < self.feel.max_walk_slope_cosine() {
                        self.sync.is_grounded = true;
                        if refunded_ms >= MIN_REFUND_MS {
                            return TransitionEval::Transition {
                                next_mode: MoverModeId::Sliding,
                                remaining_ms: refunded_ms,
                            };
                        }
                        self.sync.active_mode = MoverModeId::Sliding;
                    } else if refunded_ms >= MIN_REFUND_MS {
                        let rem_dt = refunded_ms * 0.001;
                        let slide_end = hit_center + slid_vel * rem_dt;
                        if world
                            .shape_cast_sphere_3d(
                                hit_center,
                                slide_end,
                                self.feel.capsule_radius,
                                self.feel.collision_mask,
                            )
                            .is_none()
                        {
                            self.sync.position = slide_end;
                        }
                    }
                    return TransitionEval::Stay;
                }

                // Unimpeded falling step.
                self.sync.position = to;
                self.sync.velocity = proposed.linear_velocity;
                self.sync.is_grounded = false;
                self.sync.movement_base_id = None;
                TransitionEval::Stay
            }
            MoverModeId::Walking => {
                let mut horiz_delta = Vec3::new(
                    proposed.linear_velocity.x * substep_dt,
                    0.0,
                    proposed.linear_velocity.z * substep_dt,
                );
                let mut pos = self.sync.position;
                let mut final_vel = proposed.linear_velocity;

                if horiz_delta.length_squared() > 1e-12 {
                    if let Some(wall_hit) = world.shape_cast_sphere_3d(
                        pos,
                        pos + horiz_delta,
                        self.feel.capsule_radius,
                        self.feel.collision_mask,
                    ) {
                        let d_len = horiz_delta.length();
                        let frac = if d_len > 1e-6 {
                            (wall_hit.distance / d_len).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        pos += horiz_delta * frac + wall_hit.normal * 1e-4;
                        let rem_delta = horiz_delta * (1.0 - frac);
                        let slide_rem =
                            rem_delta - wall_hit.normal * rem_delta.dot(wall_hit.normal);
                        final_vel = final_vel - wall_hit.normal * final_vel.dot(wall_hit.normal);
                        if slide_rem.length_squared() > 1e-12
                            && world
                                .shape_cast_sphere_3d(
                                    pos,
                                    pos + slide_rem,
                                    self.feel.capsule_radius,
                                    self.feel.collision_mask,
                                )
                                .is_none()
                        {
                            pos += slide_rem;
                        }
                    } else {
                        pos += horiz_delta;
                    }
                }

                // If a vertical velocity override (e.g. RootMotionWarp upward) moved vertically, apply it.
                if proposed.linear_velocity.y.abs() > 1e-4
                    && self.sync.layered_moves.has_root_motion_warp()
                {
                    horiz_delta.y = proposed.linear_velocity.y * substep_dt;
                    pos.y += horiz_delta.y;
                    self.sync.position = pos;
                    self.sync.velocity = proposed.linear_velocity;
                    return TransitionEval::Stay;
                }

                // Floor keep-height check (starts 2cm above center so resting at exact radius hits y = 0).
                let probe_start = pos + Vec3::Y * 0.02;
                let probe_end = pos - Vec3::Y * (self.feel.floor_sweep_distance + 0.02);
                if let Some(floor_hit) = world.shape_cast_sphere_3d(
                    probe_start,
                    probe_end,
                    self.feel.capsule_radius,
                    self.feel.collision_mask,
                ) {
                    if floor_hit.normal.y >= self.feel.max_walk_slope_cosine() {
                        pos.y = floor_hit.point.y + self.feel.capsule_radius;
                        self.sync.position = pos;
                        self.sync.velocity = Vec3::new(final_vel.x, 0.0, final_vel.z);
                        self.sync.is_grounded = true;
                        self.sync.floor_normal = floor_hit.normal;
                        self.sync.movement_base_id = floor_hit.body_id;
                        return TransitionEval::Stay;
                    }
                    // Floor too steep -> transition to Sliding.
                    self.sync.position = pos;
                    self.sync.velocity = final_vel;
                    self.sync.floor_normal = floor_hit.normal;
                    self.sync.is_grounded = true;
                    return TransitionEval::Transition {
                        next_mode: MoverModeId::Sliding,
                        remaining_ms: 0.0,
                    };
                }

                // Walked off a ledge -> transition to Falling.
                self.sync.position = pos;
                self.sync.velocity = final_vel;
                self.sync.is_grounded = false;
                self.sync.movement_base_id = None;
                self.sync.active_mode = MoverModeId::Falling;
                events.push(MoverEvent::ModeChanged {
                    from: MoverModeId::Walking,
                    to: MoverModeId::Falling,
                    substep_index: substep_idx,
                    refunded_ms: 0.0,
                });
                TransitionEval::Stay
            }
            MoverModeId::Flying | MoverModeId::Swimming => {
                let move_delta = proposed.linear_velocity * substep_dt;
                let from = self.sync.position;
                let to = from + move_delta;
                if let Some(hit) = world.shape_cast_sphere_3d(
                    from,
                    to,
                    self.feel.capsule_radius,
                    self.feel.collision_mask,
                ) {
                    let d_len = move_delta.length();
                    let frac = if d_len > 1e-6 {
                        (hit.distance / d_len).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let hit_pos = from + move_delta * frac + hit.normal * 1e-4;
                    let slid_vel = proposed.linear_velocity
                        - hit.normal * proposed.linear_velocity.dot(hit.normal);
                    let rem_pos = hit_pos + slid_vel * substep_dt * (1.0 - frac);
                    self.sync.position = if world
                        .shape_cast_sphere_3d(
                            hit_pos,
                            rem_pos,
                            self.feel.capsule_radius,
                            self.feel.collision_mask,
                        )
                        .is_none()
                    {
                        rem_pos
                    } else {
                        hit_pos
                    };
                    self.sync.velocity = slid_vel;
                } else {
                    self.sync.position = to;
                    self.sync.velocity = proposed.linear_velocity;
                }
                self.sync.is_grounded = false;
                self.sync.movement_base_id = None;
                TransitionEval::Stay
            }
            MoverModeId::Sliding => {
                let mut pos = self.sync.position
                    + Vec3::new(
                        proposed.linear_velocity.x * substep_dt,
                        0.0,
                        proposed.linear_velocity.z * substep_dt,
                    );
                let probe_start = pos + Vec3::Y * 0.02;
                let probe_end = pos - Vec3::Y * (self.feel.floor_sweep_distance + 0.02);
                if let Some(floor_hit) = world.shape_cast_sphere_3d(
                    probe_start,
                    probe_end,
                    self.feel.capsule_radius,
                    self.feel.collision_mask,
                ) {
                    pos.y = floor_hit.point.y + self.feel.capsule_radius;
                    self.sync.position = pos;
                    self.sync.velocity =
                        Vec3::new(proposed.linear_velocity.x, 0.0, proposed.linear_velocity.z);
                    self.sync.floor_normal = floor_hit.normal;
                    self.sync.is_grounded = true;
                    self.sync.movement_base_id = floor_hit.body_id;

                    let horiz_speed =
                        Vec3::new(self.sync.velocity.x, 0.0, self.sync.velocity.z).length();
                    if !input.crouch_or_slide_pressed
                        && horiz_speed < self.feel.slide_min_exit_speed
                        && floor_hit.normal.y >= self.feel.max_walk_slope_cosine()
                    {
                        self.sync.active_mode = MoverModeId::Walking;
                        events.push(MoverEvent::ModeChanged {
                            from: MoverModeId::Sliding,
                            to: MoverModeId::Walking,
                            substep_index: substep_idx,
                            refunded_ms: 0.0,
                        });
                    }
                    TransitionEval::Stay
                } else {
                    self.sync.position = pos;
                    self.sync.velocity = proposed.linear_velocity;
                    self.sync.is_grounded = false;
                    self.sync.active_mode = MoverModeId::Falling;
                    events.push(MoverEvent::ModeChanged {
                        from: MoverModeId::Sliding,
                        to: MoverModeId::Falling,
                        substep_index: substep_idx,
                        refunded_ms: 0.0,
                    });
                    TransitionEval::Stay
                }
            }
            MoverModeId::RailGrind => {
                let Some(rail_idx) = self.active_rail_index else {
                    return TransitionEval::Transition {
                        next_mode: MoverModeId::Falling,
                        remaining_ms,
                    };
                };
                let Some(rail) = world.grind_rails.get(rail_idx) else {
                    self.active_rail_index = None;
                    return TransitionEval::Transition {
                        next_mode: MoverModeId::Falling,
                        remaining_ms,
                    };
                };

                let seg = rail.end - rail.start;
                let seg_len = seg.length();
                if seg_len <= 1e-5 {
                    self.active_rail_index = None;
                    return TransitionEval::Transition {
                        next_mode: MoverModeId::Falling,
                        remaining_ms,
                    };
                }
                let dir = seg / seg_len;
                let rel = self.sync.position - rail.start;
                let cur_dist = rel.dot(dir).clamp(0.0, seg_len);
                let step_dist = self.feel.rail_grind_speed * self.active_rail_dir_sign * substep_dt;
                let next_dist = cur_dist + step_dist;

                if next_dist < 0.0 || next_dist > seg_len {
                    let clamped_dist = next_dist.clamp(0.0, seg_len);
                    let used_ratio = if step_dist.abs() > 1e-6 {
                        ((clamped_dist - cur_dist).abs() / step_dist.abs()).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let end_pt = rail.start + dir * clamped_dist;
                    self.sync.position =
                        end_pt + Vec3::Y * (rail.radius + self.feel.capsule_radius);
                    self.sync.velocity =
                        dir * (self.feel.rail_grind_speed * self.active_rail_dir_sign);
                    self.sync.is_grounded = false;
                    self.active_rail_index = None;
                    let refunded_ms = (remaining_ms * (1.0 - used_ratio)).max(0.0);
                    if refunded_ms >= MIN_REFUND_MS {
                        return TransitionEval::Transition {
                            next_mode: MoverModeId::Falling,
                            remaining_ms: refunded_ms,
                        };
                    }
                    self.sync.active_mode = MoverModeId::Falling;
                    return TransitionEval::Stay;
                }

                let rail_pt = rail.start + dir * next_dist;
                self.sync.position = rail_pt + Vec3::Y * (rail.radius + self.feel.capsule_radius);
                self.sync.velocity = dir * (self.feel.rail_grind_speed * self.active_rail_dir_sign);
                self.sync.orientation_yaw = yaw_from_xz(self.sync.velocity);
                self.sync.is_grounded = false;
                TransitionEval::Stay
            }
        }
    }

    #[must_use]
    fn find_nearest_rail(
        &self,
        world: &PhysicsWorldState,
        pos: Vec3,
        vel: Vec3,
    ) -> Option<(usize, Vec3, f32)> {
        let mut best: Option<(usize, f32, Vec3, f32)> = None;
        for (idx, rail) in world.grind_rails.iter().enumerate() {
            let (dist, closest) = point_to_segment_distance(pos, rail.start, rail.end);
            if dist <= self.feel.rail_snap_radius + rail.radius
                && best.is_none_or(|(_, best_d, _, _)| dist < best_d)
            {
                let seg_dir = (rail.end - rail.start).normalize_or_zero();
                let sign = if vel.dot(seg_dir) < 0.0 { -1.0 } else { 1.0 };
                let snap_pos = closest + Vec3::Y * (rail.radius + self.feel.capsule_radius);
                best = Some((idx, dist, snap_pos, sign));
            }
        }
        best.map(|(idx, _, snap_pos, sign)| (idx, snap_pos, sign))
    }

    /// Attach explicitly to a specific [`GrindRail`] by index (useful for deterministic testing).
    pub fn attach_to_rail(&mut self, rail_index: usize, rail: &GrindRail, forward: bool) {
        self.active_rail_index = Some(rail_index);
        self.active_rail_dir_sign = if forward { 1.0 } else { -1.0 };
        self.sync.active_mode = MoverModeId::RailGrind;
        self.sync.is_grounded = false;
        let seg_dir = (rail.end - rail.start).normalize_or_zero();
        self.sync.velocity = seg_dir * (self.feel.rail_grind_speed * self.active_rail_dir_sign);
    }
}

#[must_use]
fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> (f32, Vec3) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return (p.distance(a), a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (p.distance(closest), closest)
}

#[must_use]
fn accelerate_toward(
    current: Vec3,
    target: Vec3,
    accel: f32,
    decel: f32,
    friction: f32,
    dt_s: f32,
) -> Vec3 {
    if dt_s <= 0.0 {
        return current;
    }
    let mut vel = current;
    if target.length_squared() > 1e-6 {
        // Apply turning friction toward target direction before acceleration.
        if friction > 0.0 {
            let cur_speed = vel.length();
            if cur_speed > 1e-5 {
                let target_dir = target.normalize();
                let vel_delta = target_dir * cur_speed - vel;
                vel += vel_delta * (friction * dt_s).min(1.0);
            }
        }
        let diff = target - vel;
        let max_step = accel * dt_s;
        if diff.length() <= max_step {
            vel = target;
        } else {
            vel += diff.normalize() * max_step;
        }
    } else {
        let drag = (1.0 - friction * dt_s).max(0.0);
        vel *= drag;
        let speed = vel.length();
        let drop = decel * dt_s;
        if speed <= drop {
            vel = Vec3::ZERO;
        } else if speed > 1e-5 {
            vel -= vel * (drop / speed);
        }
    }
    vel
}

// ============================================================================
// 5. AnimNext (`UAF`) Composable Trait Stack (Zero OOP Inheritance)
// ============================================================================

/// Composable pose & motion trait stored in [`AnimNextTraitStack`].
///
/// Replaces UE `UAnimInstance` / `AnimBP` OOP inheritance with flat data-driven value variants.
/// Mirrors `FRigUnit_AnimNextTraitStack`, `FBlendSmootherCoreTrait`, `FInertializationRequest`,
/// and `FSteeringTrait` (`RigUnit_AnimNextTraitStack.h`, `BlendSmoother.h`, `Inertialization.h`,
/// `SteeringTrait.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum AnimNextTrait {
    /// Evaluates normalized idle/walk/run/sprint/airborne gait weights and stride playback rate.
    LocomotionGaitTrait {
        /// Reference walking speed (`m/s`).
        walk_speed_ref: f32,
        /// Reference running speed (`m/s`).
        run_speed_ref: f32,
        /// Reference sprinting speed (`m/s`).
        sprint_speed_ref: f32,
        /// Exponential smoothing rate (`Hz`).
        smoothing_hz: f32,
        /// Smoothed planar speed (`m/s`).
        smoothed_speed: f32,
        /// Smoothed airborne factor (`0.0..=1.0`).
        airborne_alpha: f32,
    },
    /// Triggers C1-smooth inertial pose crossfade weights whenever [`MoverModeId`] transitions.
    InertialBlendTrait {
        /// Blend duration (`s`).
        blend_duration_s: f32,
        /// Time elapsed since last mode change (`s`).
        elapsed_s: f32,
        /// Whether a blend is currently active.
        active: bool,
        /// Last observed movement mode.
        last_mode: MoverModeId,
        /// Velocity difference captured at transition start (`m/s`).
        source_velocity_delta: Vec3,
    },
    /// Computes procedural forward/backward acceleration lean pitch and centripetal bank roll.
    SlopeLeanTrait {
        /// Pitch lean sensitivity to planar acceleration (`rad / (m/s^2)`).
        accel_lean_gain: f32,
        /// Roll lean sensitivity to yaw angular rate * speed (`rad / ((rad/s)*(m/s))`).
        bank_roll_gain: f32,
        /// Maximum absolute lean angle (`rad`).
        max_lean_rad: f32,
        /// Exponential smoothing rate (`Hz`).
        smoothing_hz: f32,
        /// Previous step velocity (`m/s`).
        prev_velocity: Vec3,
        /// Previous step yaw (`rad`).
        prev_yaw: f32,
        /// Whether previous kinematic sample is initialized.
        initialized: bool,
        /// Filtered forward/back lean pitch (`rad`).
        current_pitch_rad: f32,
        /// Filtered bank roll (`rad`).
        current_roll_rad: f32,
    },
    /// Computes clamped head/torso look-at aim offsets relative to facing yaw.
    LookAtAimTrait {
        /// Maximum horizontal aim offset (`rad`).
        max_yaw_rad: f32,
        /// Maximum vertical aim pitch offset (`rad`).
        max_pitch_rad: f32,
        /// Exponential smoothing rate (`Hz`).
        smoothing_hz: f32,
        /// Filtered aim yaw (`rad`).
        current_yaw_rad: f32,
        /// Filtered aim pitch (`rad`).
        current_pitch_rad: f32,
        /// Filtered look-at blend weight (`0.0..=1.0`).
        current_weight: f32,
    },
}

/// External world/gameplay context fed into [`AnimNextTraitStack::evaluate`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct AnimNextEvalContext {
    /// Optional world-space look-at direction (`None` disables aim weight).
    pub aim_target_dir: Option<Vec3>,
    /// Optional surface normal override (`None` uses `MoverSyncState::floor_normal`).
    pub slope_normal: Option<Vec3>,
}

/// Normalized locomotion gait weights (always sum to `1.0`).
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct GaitBlendWeights {
    pub idle: f32,
    pub walk: f32,
    pub run: f32,
    pub sprint: f32,
    pub airborne: f32,
}

impl GaitBlendWeights {
    /// Sum of all gait blend weights.
    #[must_use]
    pub const fn sum(&self) -> f32 {
        self.idle + self.walk + self.run + self.sprint + self.airborne
    }
}

/// Normalized inertial crossfade pose weights (`previous_pose_weight + target_pose_weight == 1.0`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct InertialBlendOutput {
    pub is_blending: bool,
    pub previous_pose_weight: f32,
    pub target_pose_weight: f32,
    pub velocity_residual: Vec3,
}

impl Default for InertialBlendOutput {
    fn default() -> Self {
        Self {
            is_blending: false,
            previous_pose_weight: 0.0,
            target_pose_weight: 1.0,
            velocity_residual: Vec3::ZERO,
        }
    }
}

/// Evaluated pose weights and procedural offsets produced by [`AnimNextTraitStack::evaluate`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AnimNextEvalOutput {
    pub gait: GaitBlendWeights,
    pub inertial: InertialBlendOutput,
    pub lean_pitch_rad: f32,
    pub lean_roll_rad: f32,
    pub aim_yaw_rad: f32,
    pub aim_pitch_rad: f32,
    pub aim_weight: f32,
    pub stride_play_rate: f32,
    pub active_trait_count: usize,
    pub normalized_trait_weights: [f32; MAX_ANIM_TRAITS],
}

impl Default for AnimNextEvalOutput {
    fn default() -> Self {
        Self {
            gait: GaitBlendWeights {
                idle: 1.0,
                ..GaitBlendWeights::default()
            },
            inertial: InertialBlendOutput::default(),
            lean_pitch_rad: 0.0,
            lean_roll_rad: 0.0,
            aim_yaw_rad: 0.0,
            aim_pitch_rad: 0.0,
            aim_weight: 0.0,
            stride_play_rate: 1.0,
            active_trait_count: 0,
            normalized_trait_weights: [0.0; MAX_ANIM_TRAITS],
        }
    }
}

/// Data-driven, zero-inheritance, zero-allocation composable stack of [`AnimNextTrait`]s.
///
/// Mirrors `FRigUnit_AnimNextTraitStack` + `FNodeTemplateBuilder` (`NodeTemplateBuilder.h`,
/// `RigUnit_AnimNextTraitStack.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AnimNextTraitStack {
    traits: [Option<AnimNextTrait>; MAX_ANIM_TRAITS],
    count: usize,
}

impl Default for AnimNextTraitStack {
    fn default() -> Self {
        Self::default_locomotion()
    }
}

impl AnimNextTraitStack {
    /// Construct an empty trait stack.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            traits: [None; MAX_ANIM_TRAITS],
            count: 0,
        }
    }

    /// Construct the standard 4-trait Mover 2.0 locomotion stack:
    /// `LocomotionGaitTrait`, `InertialBlendTrait`, `SlopeLeanTrait`, `LookAtAimTrait`.
    #[must_use]
    pub fn default_locomotion() -> Self {
        let mut stack = Self::new();
        let _ = stack.push(AnimNextTrait::LocomotionGaitTrait {
            walk_speed_ref: 2.2,
            run_speed_ref: 6.0,
            sprint_speed_ref: 9.5,
            smoothing_hz: 14.0,
            smoothed_speed: 0.0,
            airborne_alpha: 0.0,
        });
        let _ = stack.push(AnimNextTrait::InertialBlendTrait {
            blend_duration_s: 0.22,
            elapsed_s: 0.22,
            active: false,
            last_mode: MoverModeId::Walking,
            source_velocity_delta: Vec3::ZERO,
        });
        let _ = stack.push(AnimNextTrait::SlopeLeanTrait {
            accel_lean_gain: 0.015,
            bank_roll_gain: 0.035,
            max_lean_rad: 0.35,
            smoothing_hz: 12.0,
            prev_velocity: Vec3::ZERO,
            prev_yaw: 0.0,
            initialized: false,
            current_pitch_rad: 0.0,
            current_roll_rad: 0.0,
        });
        let _ = stack.push(AnimNextTrait::LookAtAimTrait {
            max_yaw_rad: 1.25,
            max_pitch_rad: 0.90,
            smoothing_hz: 16.0,
            current_yaw_rad: 0.0,
            current_pitch_rad: 0.0,
            current_weight: 0.0,
        });
        stack
    }

    /// Append a trait to the stack, returning `false` if [`MAX_ANIM_TRAITS`] capacity is reached.
    pub fn push(&mut self, anim_trait: AnimNextTrait) -> bool {
        if self.count >= MAX_ANIM_TRAITS {
            return false;
        }
        self.traits[self.count] = Some(anim_trait);
        self.count += 1;
        true
    }

    /// Number of traits currently installed on this stack.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether the stack contains no traits.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Read-only slice view over installed trait slots.
    #[must_use]
    pub fn slots(&self) -> &[Option<AnimNextTrait>] {
        &self.traits[..self.count]
    }

    /// Update and evaluate every trait in the stack from `sync` and `ctx`, returning normalized
    /// blend weights and procedural lean/aim offsets without heap allocation.
    pub fn evaluate(
        &mut self,
        sync: &MoverSyncState,
        ctx: &AnimNextEvalContext,
        dt_s: f32,
    ) -> AnimNextEvalOutput {
        let mut out = AnimNextEvalOutput {
            active_trait_count: self.count,
            ..AnimNextEvalOutput::default()
        };

        let safe_dt = dt_s.max(0.0);
        let mut raw_trait_weights = [0.0_f32; MAX_ANIM_TRAITS];

        for (idx, slot) in self.traits[..self.count].iter_mut().enumerate() {
            let Some(anim_trait) = slot.as_mut() else {
                continue;
            };
            match anim_trait {
                AnimNextTrait::LocomotionGaitTrait {
                    walk_speed_ref,
                    run_speed_ref,
                    sprint_speed_ref,
                    smoothing_hz,
                    smoothed_speed,
                    airborne_alpha,
                } => {
                    let horiz_speed = Vec3::new(sync.velocity.x, 0.0, sync.velocity.z).length();
                    let a = exp_alpha(*smoothing_hz, safe_dt);
                    *smoothed_speed += (horiz_speed - *smoothed_speed) * a;
                    let target_air =
                        if matches!(sync.active_mode, MoverModeId::Falling | MoverModeId::Flying) {
                            1.0
                        } else {
                            0.0
                        };
                    *airborne_alpha += (target_air - *airborne_alpha) * a;

                    let grounded_scale = (1.0 - *airborne_alpha).clamp(0.0, 1.0);
                    let w_ref = (*walk_speed_ref).max(0.1);
                    let r_ref = (*run_speed_ref).max(w_ref + 0.1);
                    let s_ref = (*sprint_speed_ref).max(r_ref + 0.1);

                    let spd = *smoothed_speed;
                    let (mut idle, mut walk, mut run, mut sprint) = if spd < w_ref {
                        let t = (spd / w_ref).clamp(0.0, 1.0);
                        (1.0 - t, t, 0.0, 0.0)
                    } else if spd < r_ref {
                        let t = ((spd - w_ref) / (r_ref - w_ref)).clamp(0.0, 1.0);
                        (0.0, 1.0 - t, t, 0.0)
                    } else {
                        let t = ((spd - r_ref) / (s_ref - r_ref)).clamp(0.0, 1.0);
                        (0.0, 0.0, 1.0 - t, t)
                    };

                    idle *= grounded_scale;
                    walk *= grounded_scale;
                    run *= grounded_scale;
                    sprint *= grounded_scale;
                    let airborne = *airborne_alpha;

                    let total = (idle + walk + run + sprint + airborne).max(1e-6);
                    out.gait = GaitBlendWeights {
                        idle: idle / total,
                        walk: walk / total,
                        run: run / total,
                        sprint: sprint / total,
                        airborne: airborne / total,
                    };
                    out.stride_play_rate = if spd <= 0.15 {
                        1.0
                    } else {
                        (spd / r_ref).clamp(0.5, 1.85)
                    };
                    raw_trait_weights[idx] = 1.0;
                }
                AnimNextTrait::InertialBlendTrait {
                    blend_duration_s,
                    elapsed_s,
                    active,
                    last_mode,
                    source_velocity_delta,
                } => {
                    if *last_mode != sync.active_mode {
                        *active = true;
                        *elapsed_s = 0.0;
                        *source_velocity_delta = sync.velocity;
                        *last_mode = sync.active_mode;
                    } else if *active {
                        *elapsed_s += safe_dt;
                    }

                    let dur = (*blend_duration_s).max(1e-4);
                    if *active && *elapsed_s < dur {
                        let u = (*elapsed_s / dur).clamp(0.0, 1.0);
                        // Quintic smoothstep C2 polynomial: 6u^5 - 15u^4 + 10u^3
                        let alpha = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
                        let prev = (1.0 - alpha).clamp(0.0, 1.0);
                        out.inertial = InertialBlendOutput {
                            is_blending: true,
                            previous_pose_weight: prev,
                            target_pose_weight: 1.0 - prev,
                            velocity_residual: *source_velocity_delta * prev,
                        };
                        raw_trait_weights[idx] = prev.max(0.25);
                    } else {
                        *active = false;
                        *elapsed_s = dur;
                        out.inertial = InertialBlendOutput::default();
                        raw_trait_weights[idx] = 0.25;
                    }
                }
                AnimNextTrait::SlopeLeanTrait {
                    accel_lean_gain,
                    bank_roll_gain,
                    max_lean_rad,
                    smoothing_hz,
                    prev_velocity,
                    prev_yaw,
                    initialized,
                    current_pitch_rad,
                    current_roll_rad,
                } => {
                    let (raw_pitch, raw_roll) = if *initialized && safe_dt > 1e-6 {
                        let accel = (sync.velocity - *prev_velocity) / safe_dt;
                        let fwd = forward_from_yaw(sync.orientation_yaw);
                        let right = Vec3::new(-fwd.z, 0.0, fwd.x);
                        let fwd_accel = accel.dot(fwd);
                        let yaw_rate = angle_delta_rad(*prev_yaw, sync.orientation_yaw) / safe_dt;
                        let horiz_speed = Vec3::new(sync.velocity.x, 0.0, sync.velocity.z).length();

                        // Slope contribution along character forward axis.
                        let n = ctx
                            .slope_normal
                            .unwrap_or(sync.floor_normal)
                            .normalize_or_zero();
                        let slope_pitch = if n.length_squared() > 1e-5 {
                            -n.dot(fwd) * 0.45
                        } else {
                            0.0
                        };
                        let pitch = (fwd_accel * *accel_lean_gain + slope_pitch)
                            .clamp(-*max_lean_rad, *max_lean_rad);
                        let lateral_accel = accel.dot(right);
                        let roll = ((yaw_rate * horiz_speed) * *bank_roll_gain
                            + lateral_accel * (*accel_lean_gain * 0.5))
                            .clamp(-*max_lean_rad, *max_lean_rad);
                        (pitch, roll)
                    } else {
                        *initialized = true;
                        (0.0, 0.0)
                    };

                    *prev_velocity = sync.velocity;
                    *prev_yaw = sync.orientation_yaw;

                    let a = exp_alpha(*smoothing_hz, safe_dt);
                    *current_pitch_rad += (raw_pitch - *current_pitch_rad) * a;
                    *current_roll_rad += (raw_roll - *current_roll_rad) * a;

                    out.lean_pitch_rad = *current_pitch_rad;
                    out.lean_roll_rad = *current_roll_rad;
                    raw_trait_weights[idx] = ((current_pitch_rad.abs() + current_roll_rad.abs())
                        / (*max_lean_rad).max(1e-3))
                    .clamp(0.1, 1.0);
                }
                AnimNextTrait::LookAtAimTrait {
                    max_yaw_rad,
                    max_pitch_rad,
                    smoothing_hz,
                    current_yaw_rad,
                    current_pitch_rad,
                    current_weight,
                } => {
                    let (target_yaw, target_pitch, target_w) =
                        if let Some(aim_dir) = ctx.aim_target_dir {
                            let d = aim_dir.normalize_or_zero();
                            if d.length_squared() > 1e-5 {
                                let world_aim_yaw = yaw_from_xz(d);
                                let rel_yaw = angle_delta_rad(sync.orientation_yaw, world_aim_yaw)
                                    .clamp(-*max_yaw_rad, *max_yaw_rad);
                                let horiz_len = (d.x * d.x + d.z * d.z).sqrt().max(1e-6);
                                let rel_pitch =
                                    d.y.atan2(horiz_len).clamp(-*max_pitch_rad, *max_pitch_rad);
                                let mode_attenuation = match sync.active_mode {
                                    MoverModeId::Sliding => 0.35,
                                    _ => 1.0,
                                };
                                (rel_yaw, rel_pitch, mode_attenuation)
                            } else {
                                (0.0, 0.0, 0.0)
                            }
                        } else {
                            (0.0, 0.0, 0.0)
                        };

                    let a = exp_alpha(*smoothing_hz, safe_dt);
                    *current_yaw_rad += (target_yaw - *current_yaw_rad) * a;
                    *current_pitch_rad += (target_pitch - *current_pitch_rad) * a;
                    *current_weight += (target_w - *current_weight) * a;

                    out.aim_yaw_rad = *current_yaw_rad;
                    out.aim_pitch_rad = *current_pitch_rad;
                    out.aim_weight = (*current_weight).clamp(0.0, 1.0);
                    raw_trait_weights[idx] = out.aim_weight.max(0.05);
                }
            }
        }

        let weight_sum: f32 = raw_trait_weights[..self.count].iter().sum();
        if weight_sum > 1e-6 {
            for (dst, &w) in out.normalized_trait_weights[..self.count]
                .iter_mut()
                .zip(&raw_trait_weights[..self.count])
            {
                *dst = w / weight_sum;
            }
        }

        out
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mid_tick_falling_to_walking_refunds_exact_remaining_ms_and_preserves_momentum() {
        let mut world = PhysicsWorldState::new();
        let feel = MoverFeelSpec {
            walk_max_speed: 10.0,
            walk_acceleration: 40.0,
            capsule_radius: 0.5,
            ..MoverFeelSpec::default()
        };
        // Center at y = 0.55 places bottom of sphere 0.05 m above ground plane y = 0.0.
        let mut ctrl = MoverController::new(Vec3::new(0.0, 0.55, 0.0), MoverModeId::Falling, feel);
        ctrl.aux.gravity_scale = 0.0; // Isolate exact analytic velocity for deterministic check.
        ctrl.sync.velocity = Vec3::new(10.0, -10.0, 0.0);

        let input = MoverInput {
            move_intent: Vec3::X,
            ..MoverInput::default()
        };

        // 20 ms tick: falling at -10 m/s covers 0.20 m vertically, hitting ground at t = 0.05 / 0.20 = 0.25 (5 ms).
        // Remaining 15 ms must refund to Walking in the SAME tick, running +10 m/s for 0.015 s = +0.15 m.
        let out = ctrl.step(&input, &world, 0.020);

        assert_eq!(ctrl.sync.active_mode, MoverModeId::Walking);
        assert!(ctrl.sync.is_grounded);
        assert_eq!(out.substeps_executed, 2);
        assert!(
            (out.total_refunded_ms - 15.0).abs() < 1e-3,
            "expected ~15.0 ms refunded, got {}",
            out.total_refunded_ms
        );
        // Total horizontal distance: 0.05 m (falling) + 0.15 m (walking) = 0.20 m.
        assert!(
            (ctrl.sync.position.x - 0.20).abs() < 1e-3,
            "expected position.x == 0.20 m with zero lost frame time, got {}",
            ctrl.sync.position.x
        );
        assert!((ctrl.sync.position.y - 0.5).abs() < 1e-4);
        assert!((ctrl.sync.velocity.x - 10.0).abs() < 1e-3);
        assert!(ctrl.sync.velocity.y.abs() < 1e-4);
        assert!(
            out.events
                .iter()
                .any(|e| matches!(e, MoverEvent::Landed { .. }))
        );
        assert!(out.events.iter().any(|e| matches!(
            e,
            MoverEvent::ModeChanged {
                from: MoverModeId::Falling,
                to: MoverModeId::Walking,
                ..
            }
        )));

        // Also test landing onto a raised static AABB at y = 2.0.
        world.add_static_aabb(Vec3::new(-5.0, 1.0, -5.0), Vec3::new(5.0, 2.0, 5.0));
        let mut box_ctrl =
            MoverController::new(Vec3::new(0.0, 2.55, 0.0), MoverModeId::Falling, feel);
        box_ctrl.aux.gravity_scale = 0.0;
        box_ctrl.sync.velocity = Vec3::new(8.0, -10.0, 0.0);
        let box_out = box_ctrl.step(&input, &world, 0.020);
        assert_eq!(box_ctrl.sync.active_mode, MoverModeId::Walking);
        assert!((box_ctrl.sync.position.y - 2.5).abs() < 1e-3);
        assert!((box_out.total_refunded_ms - 15.0).abs() < 1e-2);
    }

    #[test]
    fn layered_move_root_motion_warp_reaches_exact_target() {
        let world = PhysicsWorldState::new();
        let feel = MoverFeelSpec::default();
        let mut ctrl = MoverController::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking, feel);
        let target = Vec3::new(3.5, 1.5, -2.25);

        ctrl.queue_layered_move(LayeredMove::RootMotionWarp {
            target_pos: target,
            duration_ticks: 10,
        });

        let dt = 1.0 / 60.0;
        for _ in 0..10 {
            let _ = ctrl.step(&MoverInput::default(), &world, dt);
        }

        assert!(
            ctrl.sync.position.distance(target) < 1e-4,
            "RootMotionWarp expected {}, got {}",
            target,
            ctrl.sync.position
        );
        assert!(ctrl.sync.layered_moves.is_empty());
    }

    #[test]
    fn layered_move_jump_and_additive_knockback_compose_deterministically() {
        let world = PhysicsWorldState::new();
        let feel = MoverFeelSpec {
            walk_max_speed: 6.0,
            ..MoverFeelSpec::default()
        };
        let mut ctrl = MoverController::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking, feel);
        ctrl.aux.gravity_scale = 0.0;
        ctrl.sync.velocity = Vec3::new(4.0, 0.0, 0.0);

        ctrl.queue_layered_move(LayeredMove::JumpImpulse { upward_speed: 5.5 });
        ctrl.queue_layered_move(LayeredMove::KnockbackDecay {
            initial_velocity: Vec3::new(-3.0, 0.5, 2.0),
            decay_rate: 4.0,
            duration_ticks: 6,
        });

        let out = ctrl.step(
            &MoverInput {
                move_intent: Vec3::X,
                ..MoverInput::default()
            },
            &world,
            1.0 / 60.0,
        );

        // JumpImpulse transitions into Falling on tick 0 without losing the 1-tick jump or knockback!
        assert_eq!(ctrl.sync.active_mode, MoverModeId::Falling);
        assert!(
            (out.proposed_move.linear_velocity.y - 6.0).abs() < 1e-3,
            "JumpImpulse (5.5) + KnockbackDecay.y (0.5) should sum to 6.0, got {}",
            out.proposed_move.linear_velocity.y
        );
        assert!(
            (out.proposed_move.linear_velocity.z - 2.0).abs() < 1e-3,
            "Additive knockback Z should apply cleanly"
        );

        // Step tick 1: JumpImpulse has retired; KnockbackDecay stays active and its additive
        // delta attenuates by exp(-decay_rate * dt_s) on top of the mode's dragged velocity.
        let prev_vel = ctrl.sync.velocity;
        let out1 = ctrl.step(&MoverInput::default(), &world, 1.0 / 60.0);
        assert_eq!(ctrl.sync.layered_moves.active_count(), 1);
        let speed_prev_horiz = (prev_vel.x * prev_vel.x + prev_vel.z * prev_vel.z).sqrt();
        let drag_factor =
            ((speed_prev_horiz - feel.air_deceleration / 60.0) / speed_prev_horiz).max(0.0);
        let expected_mode_z = prev_vel.z * drag_factor;
        let expected_knockback_delta_z = 2.0 * (-4.0_f32 / 60.0).exp();
        let observed_delta_z = out1.proposed_move.linear_velocity.z - expected_mode_z;
        assert!(
            (observed_delta_z - expected_knockback_delta_z).abs() < 1e-4,
            "Expected decaying knockback Z contribution {}, got {}",
            expected_knockback_delta_z,
            observed_delta_z
        );
        assert!(observed_delta_z < 2.0);

        // Step ticks 2..6 -> KnockbackDecay completes at tick 6 and retires.
        let mut retired = false;
        for _ in 2..6 {
            let step_out = ctrl.step(&MoverInput::default(), &world, 1.0 / 60.0);
            if step_out
                .events
                .iter()
                .any(|e| matches!(e, MoverEvent::LayeredMoveFinished { .. }))
            {
                retired = true;
            }
        }
        assert!(retired);
        assert!(ctrl.sync.layered_moves.is_empty());
    }

    #[test]
    fn layered_move_priority_tie_breaking_and_dash_burst() {
        let mut stack = LayeredMoveStack::new();
        let base_move = ProposedMove {
            linear_velocity: Vec3::new(5.0, -3.0, 2.0),
            ..ProposedMove::default()
        };

        // Two conflicting Override moves with identical priority: earlier start_tick wins.
        stack.push_with_options(
            LayeredMove::DashBurst {
                direction: Vec3::X,
                speed: 12.0,
                duration_ticks: 3,
            },
            15,
            MixMode::Override,
            10,
            Vec3::ZERO,
            None,
        );
        stack.push_with_options(
            LayeredMove::DashBurst {
                direction: Vec3::NEG_Z,
                speed: 20.0,
                duration_ticks: 3,
            },
            15,
            MixMode::Override,
            12,
            Vec3::ZERO,
            None,
        );
        let mixed_tie = stack.mix_into_proposed_move(base_move, 0.0, 1.0 / 60.0, false);
        assert!((mixed_tie.linear_velocity - Vec3::new(12.0, 0.0, 0.0)).length() < 1e-4);

        // Higher priority Override wins regardless of later start_tick, and OverrideVertical
        // preserves horizontal velocity when no higher-priority full Override blocks it.
        stack.push_with_options(
            LayeredMove::LaunchVelocity {
                velocity: Vec3::new(0.0, 9.0, 0.0),
                duration_ticks: 2,
                mix_mode: MixMode::OverrideVertical,
            },
            25,
            MixMode::OverrideVertical,
            14,
            Vec3::ZERO,
            None,
        );
        let mixed_hi = stack.mix_into_proposed_move(base_move, 0.0, 1.0 / 60.0, false);
        assert!((mixed_hi.linear_velocity - Vec3::new(12.0, 9.0, 0.0)).length() < 1e-4);
    }

    #[test]
    fn bit_exact_mover_sync_state_rollback_determinism() {
        let mut world = PhysicsWorldState::new();
        world.add_static_aabb(Vec3::new(4.0, 0.0, -5.0), Vec3::new(6.0, 3.0, 5.0));
        let feel = MoverFeelSpec::default();
        let mut ctrl = MoverController::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking, feel);
        let dt = 1.0 / 60.0;

        let base_id = NodeId::new(7, 1).expect("valid NodeId");
        ctrl.sync.movement_base_id = Some(base_id);

        let auth_inputs = [
            MoverInput {
                move_intent: Vec3::new(1.0, 0.0, -0.5),
                jump_just_pressed: true,
                jump_held: true,
                ..MoverInput::default()
            },
            MoverInput {
                move_intent: Vec3::new(0.8, 0.0, 0.2),
                jump_held: true,
                ..MoverInput::default()
            },
            MoverInput {
                move_intent: Vec3::new(0.5, 0.0, 0.5),
                crouch_or_slide_pressed: true,
                ..MoverInput::default()
            },
            MoverInput {
                move_intent: Vec3::new(-0.2, 0.0, 1.0),
                ..MoverInput::default()
            },
        ];

        // Snapshot authoritative state at tick 0.
        let snapshot_t0 = ctrl.snapshot_sync_state();
        let hash_t0 = snapshot_t0.state_hash_u64();

        // Run authoritative timeline -> capture ground truth at tick 4.
        for inp in &auth_inputs {
            let _ = ctrl.step(inp, &world, dt);
        }
        let expected_t4 = ctrl.snapshot_sync_state();
        let expected_hash_t4 = expected_t4.state_hash_u64();

        // Mispredict from t0 with wrong inputs + extra DashBurst.
        ctrl.restore_sync_state(snapshot_t0);
        assert_eq!(ctrl.sync.state_hash_u64(), hash_t0);
        ctrl.queue_layered_move(LayeredMove::DashBurst {
            direction: Vec3::NEG_Z,
            speed: 25.0,
            duration_ticks: 4,
        });
        for _ in 0..4 {
            let _ = ctrl.step(
                &MoverInput {
                    move_intent: Vec3::NEG_X,
                    ..MoverInput::default()
                },
                &world,
                dt,
            );
        }
        assert!(!ctrl.sync.bit_exact_eq(&expected_t4));

        // Rollback to t0 and replay authoritative inputs -> bit-for-bit identical!
        ctrl.restore_sync_state(snapshot_t0);
        assert!(ctrl.sync.bit_exact_eq(&snapshot_t0));
        for inp in &auth_inputs {
            let _ = ctrl.step(inp, &world, dt);
        }

        assert!(
            ctrl.sync.bit_exact_eq(&expected_t4),
            "Rollback replay diverged from authoritative sync state"
        );
        assert_eq!(ctrl.sync.state_hash_u64(), expected_hash_t4);
        assert_eq!(ctrl.sync.movement_base_id, expected_t4.movement_base_id);
    }

    #[test]
    fn mover_aux_state_overrides_and_stamina_exhaustion() {
        let world = PhysicsWorldState::new();
        let feel = MoverFeelSpec {
            walk_max_speed: 8.0,
            walk_acceleration: 100.0,
            ..MoverFeelSpec::default()
        };
        let mut ctrl = MoverController::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking, feel);
        ctrl.aux.max_speed_override = Some(12.0);
        ctrl.aux.stamina_exhausted = true;
        ctrl.aux.stamina_exhausted_speed_scale = 0.5;

        // Effective max speed = 12.0 * 0.5 = 6.0 m/s.
        assert!((ctrl.aux.effective_max_speed(feel.walk_max_speed) - 6.0).abs() < 1e-5);
        for _ in 0..30 {
            let _ = ctrl.step(
                &MoverInput {
                    move_intent: Vec3::X,
                    ..MoverInput::default()
                },
                &world,
                1.0 / 60.0,
            );
        }
        assert!((ctrl.sync.velocity.x - 6.0).abs() < 0.05);
    }

    #[test]
    fn remaining_modes_flying_swimming_sliding_and_rail_grind() {
        let mut world = PhysicsWorldState::new();
        let rail = GrindRail {
            start: Vec3::new(0.0, 1.0, 0.0),
            end: Vec3::new(4.0, 1.0, 0.0),
            radius: 0.1,
        };
        world.add_grind_rail(rail.start, rail.end, rail.radius);

        let feel = MoverFeelSpec {
            rail_grind_speed: 10.0,
            capsule_radius: 0.5,
            ..MoverFeelSpec::default()
        };
        let mut ctrl = MoverController::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking, feel);

        // 1. Flying toggle & 3D ascent.
        let _ = ctrl.step(
            &MoverInput {
                fly_toggle_pressed: true,
                move_intent: Vec3::new(0.0, 1.0, 0.0),
                ..MoverInput::default()
            },
            &world,
            0.05,
        );
        assert_eq!(ctrl.sync.active_mode, MoverModeId::Flying);
        assert!(ctrl.sync.position.y > 0.5);

        // 2. Swimming immersion transition.
        ctrl.sync.active_mode = MoverModeId::Walking;
        ctrl.sync.position = Vec3::new(0.0, 0.5, 0.0);
        ctrl.aux.water_surface_y = Some(1.2); // feet at 0.0 -> immersion 1.2 m >= 0.5 m.
        let swim_out = ctrl.step(
            &MoverInput {
                move_intent: Vec3::NEG_Z,
                ..MoverInput::default()
            },
            &world,
            0.02,
        );
        assert_eq!(ctrl.sync.active_mode, MoverModeId::Swimming);
        assert!(swim_out.total_refunded_ms > 0.0);

        // 3. Sliding entry & momentum decay.
        ctrl.aux.water_surface_y = None;
        ctrl.sync.active_mode = MoverModeId::Walking;
        ctrl.sync.position = Vec3::new(0.0, 0.5, 0.0);
        ctrl.sync.velocity = Vec3::new(8.0, 0.0, 0.0);
        ctrl.sync.is_grounded = true;
        let _ = ctrl.step(
            &MoverInput {
                crouch_or_slide_pressed: true,
                ..MoverInput::default()
            },
            &world,
            0.02,
        );
        assert_eq!(ctrl.sync.active_mode, MoverModeId::Sliding);

        // 4. RailGrind traversal & mid-tick end-of-rail transition to Falling with time refund.
        ctrl.sync.position = Vec3::new(3.9, 1.6, 0.0);
        ctrl.attach_to_rail(0, &rail, true);
        let rail_out = ctrl.step(&MoverInput::default(), &world, 0.05); // 0.5 m step over 0.1 m remaining rail.
        assert_eq!(ctrl.sync.active_mode, MoverModeId::Falling);
        assert!(rail_out.total_refunded_ms > 35.0);
    }

    #[test]
    fn anim_next_trait_stack_weights_inertial_blend_lean_and_aim() {
        let mut stack = AnimNextTraitStack::default_locomotion();
        assert_eq!(stack.len(), 4);

        let mut sync = MoverSyncState::new(Vec3::new(0.0, 0.5, 0.0), MoverModeId::Walking);
        let ctx = AnimNextEvalContext {
            aim_target_dir: Some(Vec3::new(0.5, 0.25, -0.8).normalize()),
            slope_normal: None,
        };

        // Run for 0.5s accelerating and turning to build gait, lean, and aim weights.
        let mut last = AnimNextEvalOutput::default();
        for i in 0..30 {
            sync.velocity = Vec3::new(0.0, 0.0, -(i as f32) * 0.25);
            sync.orientation_yaw += 0.03;
            last = stack.evaluate(&sync, &ctx, 1.0 / 60.0);
            assert!(
                (last.gait.sum() - 1.0).abs() < 1e-4,
                "Gait weights must normalize to 1.0, got {}",
                last.gait.sum()
            );
            let trait_sum: f32 = last.normalized_trait_weights[..last.active_trait_count]
                .iter()
                .sum();
            assert!((trait_sum - 1.0).abs() < 1e-4);
        }

        assert!(last.gait.run > 0.3 || last.gait.sprint > 0.0);
        assert!(last.lean_pitch_rad.abs() > 1e-3);
        assert!(last.lean_roll_rad.abs() > 1e-3);
        assert!(last.aim_weight > 0.5);
        assert!(last.aim_pitch_rad > 0.0);

        // Trigger mode transition -> InertialBlendTrait activates normalized crossfade.
        sync.active_mode = MoverModeId::Falling;
        let blend_start = stack.evaluate(&sync, &ctx, 1.0 / 60.0);
        assert!(blend_start.inertial.is_blending);
        assert!(
            (blend_start.inertial.previous_pose_weight + blend_start.inertial.target_pose_weight
                - 1.0)
                .abs()
                < 1e-5
        );
        assert!(blend_start.inertial.previous_pose_weight > 0.99);

        // Step past blend duration (0.22s) -> inertial blend settles cleanly to target = 1.0.
        let mut settled = blend_start;
        for _ in 0..20 {
            settled = stack.evaluate(&sync, &ctx, 1.0 / 60.0);
        }
        assert!(!settled.inertial.is_blending);
        assert!((settled.inertial.target_pose_weight - 1.0).abs() < 1e-5);
        assert!(settled.gait.airborne > 0.8);
    }

    #[test]
    fn mover_feel_spec_exports_valid_knobs() {
        let knobs = MoverFeelSpec::default().to_feel_spec_knobs();
        assert_eq!(knobs.len(), 12);
        for knob in &knobs {
            assert!(knob.key.starts_with("mover2."));
            assert!(knob.min <= knob.default_value && knob.default_value <= knob.max);
        }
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
