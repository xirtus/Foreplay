// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Single-authority `120 Hz` bridge wrapping [`sisko_core`] (`v0.1.0`, `MPL-2.0`) for Foreplay games.
//!
//! Ownership contract (see `docs/ai/COMBAT_SISKO.md`):
//! - **Sisko (`sisko-core`)** owns projectile integration (parabolic gravity + quadratic air drag),
//!   material penetration/ricochet, hit-zone multipliers, feedback classification, and lag-compensated
//!   hitbox history (`HitboxHistoryRing`).
//! - **Foreplay FPS / avatar** supplies authoritative aim rays (`SiskoFireRequest`) after equipment/ammo
//!   checks (e.g. Oxide) and consumes visual/audio telemetry (`SiskoSurfaceEvent`, `SiskoHitFeedbackEvent`).
//! - **Host health authority** supplies immutable [`SiskoTargetSnapshot`]s and applies each returned
//!   [`SiskoHitProposal`] **at most once** (guarded by [`SiskoHitDeliveryGate`]). This module NEVER
//!   mutates host health state directly.

use std::collections::{BTreeSet, VecDeque};

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use sisko_core::ballistics::{
    BallisticEvent as SiskoBallisticEvent, BallisticObstacle as SiskoObstacle,
    BallisticSolver as SiskoBallisticSolver, BallisticTarget as SiskoRawTarget,
    HitZone as SiskoHitZone, HitboxHistoryFrame as SiskoHitboxHistoryFrame,
    HitboxHistoryRing as SiskoHitboxHistoryRing, Projectile as SiskoProjectile,
    RewindHit as SiskoRewindHit, SurfaceMaterial as SiskoSurfaceMaterial,
};
pub use sisko_core::feedback::{
    HitFeedbackEvent as SiskoHitFeedbackEvent, HitFeedbackKind as SiskoHitFeedbackKind,
};

/// Authoritative fixed simulation rate for Sisko ballistics in Foreplay (`120 Hz`).
pub const SISKO_FIXED_TICK_HZ: u32 = 120;

/// Fixed timestep duration in seconds (`1.0 / 120.0`).
pub const SISKO_FIXED_DT: f32 = 1.0 / (SISKO_FIXED_TICK_HZ as f32);

/// Default lag-compensated hitbox history depth (`120` ticks = 1.0 second at `120 Hz`).
pub const SISKO_DEFAULT_HISTORY_FRAMES: usize = 120;

/// Default bounded capacity for [`SiskoHitDeliveryGate`] claimed proposal IDs.
pub const SISKO_DEFAULT_DELIVERY_GATE_CAPACITY: usize = 4096;

const fn default_delivery_gate_capacity() -> usize {
    SISKO_DEFAULT_DELIVERY_GATE_CAPACITY
}

/// Typed errors returned by [`SiskoBallisticWorld`] and [`SiskoWeaponBallisticProfile`].
#[derive(Debug, Error, Clone, PartialEq)]
pub enum SiskoBridgeError {
    #[error("invalid projectile origin: components must be finite")]
    InvalidOrigin,
    #[error("invalid projectile direction: must be finite and non-zero")]
    InvalidDirection,
    #[error("invalid ballistic profile field `{field}`: {reason}")]
    InvalidProfile {
        field: &'static str,
        reason: &'static str,
    },
    #[error("invalid frame delta time `{dt}`: must be finite and >= 0.0")]
    InvalidDeltaTime { dt: f32 },
}

/// Archetypal projectile weapon classes supported out of the box by Foreplay games
/// (including Star Light / TekkaJem's palm pulses, sonic blaster bolts, thrown Twin Blades
/// of the Moon, and heavy turret emplacements).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SiskoWeaponKind {
    /// Palm-mounted kinetic-plasma pulse amplifier (high velocity, light droop, pierces glass/wood).
    PulseAmp,
    /// Rapid sidearm sonic/blaster bolt (flat trajectory, low drag, crisp metallic ricochet).
    SonicPistol,
    /// Thrown Twin Blades of the Moon resonance blade (ballistic arc, high cleave energy, metal ricochet).
    ThrownResonanceBlade,
    /// Heavy emplacement / hull-mounted turret cannon (high muzzle energy, heavy cover penetration).
    TurretCannon,
    /// Custom game-specific projectile archetype identifier.
    Custom(u16),
}

/// Typed ballistic tuning profile fed into [`sisko_core::ballistics::Projectile`].
///
/// Tuning lives in typed data here (or game config assets), never scattered in UI code.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SiskoWeaponBallisticProfile {
    pub kind: SiskoWeaponKind,
    /// Nominal muzzle velocity in meters per second (`> 0.0`).
    pub muzzle_speed: f32,
    /// Base damage at nominal muzzle speed (`>= 0.0`).
    pub base_damage: f32,
    /// Material penetration energy budget (`>= 0.0`).
    pub penetration_energy: f32,
    /// Quadratic aerodynamic drag factor `k` in `a_drag = -k * |v| * v` (`>= 0.0`).
    pub drag_k: f32,
    /// Gravity multiplier applied to solver world gravity (`>= 0.0`).
    pub gravity_scale: f32,
    /// Maximum grazing-angle ricochets allowed during projectile flight.
    pub max_ricochets: u8,
    /// Maximum flight lifetime in seconds (`> 0.0`).
    pub max_lifetime_s: f32,
}

impl SiskoWeaponBallisticProfile {
    /// Preset for TekkaJem / Star Light palm pulse amplifier discharges.
    pub const fn pulse_amp() -> Self {
        Self {
            kind: SiskoWeaponKind::PulseAmp,
            muzzle_speed: 140.0,
            base_damage: 28.0,
            penetration_energy: 240.0,
            drag_k: 0.00025,
            gravity_scale: 0.12,
            max_ricochets: 1,
            max_lifetime_s: 2.5,
        }
    }

    /// Preset for high-velocity sidearm sonic/blaster pistols.
    pub const fn sonic_pistol() -> Self {
        Self {
            kind: SiskoWeaponKind::SonicPistol,
            muzzle_speed: 220.0,
            base_damage: 24.0,
            penetration_energy: 320.0,
            drag_k: 0.00018,
            gravity_scale: 0.05,
            max_ricochets: 2,
            max_lifetime_s: 3.0,
        }
    }

    /// Preset for thrown Twin Blades of the Moon resonance blades.
    pub const fn thrown_resonance_blade() -> Self {
        Self {
            kind: SiskoWeaponKind::ThrownResonanceBlade,
            muzzle_speed: 48.0,
            base_damage: 52.0,
            penetration_energy: 460.0,
            drag_k: 0.0006,
            gravity_scale: 0.85,
            max_ricochets: 2,
            max_lifetime_s: 4.0,
        }
    }

    /// Preset for heavy hull or fortification turret cannons.
    pub const fn turret_cannon() -> Self {
        Self {
            kind: SiskoWeaponKind::TurretCannon,
            muzzle_speed: 420.0,
            base_damage: 85.0,
            penetration_energy: 1400.0,
            drag_k: 0.00035,
            gravity_scale: 1.0,
            max_ricochets: 1,
            max_lifetime_s: 6.0,
        }
    }

    /// Resolves the canonical preset for a [`SiskoWeaponKind`].
    pub const fn for_kind(kind: SiskoWeaponKind) -> Self {
        match kind {
            SiskoWeaponKind::PulseAmp => Self::pulse_amp(),
            SiskoWeaponKind::SonicPistol => Self::sonic_pistol(),
            SiskoWeaponKind::ThrownResonanceBlade => Self::thrown_resonance_blade(),
            SiskoWeaponKind::TurretCannon => Self::turret_cannon(),
            SiskoWeaponKind::Custom(id) => Self {
                kind: SiskoWeaponKind::Custom(id),
                muzzle_speed: 180.0,
                base_damage: 30.0,
                penetration_energy: 300.0,
                drag_k: 0.0003,
                gravity_scale: 0.5,
                max_ricochets: 1,
                max_lifetime_s: 3.0,
            },
        }
    }

    /// Validates all numeric invariants before spawning a projectile.
    pub fn validate(&self) -> Result<(), SiskoBridgeError> {
        if !self.muzzle_speed.is_finite() || self.muzzle_speed <= 0.0 {
            return Err(SiskoBridgeError::InvalidProfile {
                field: "muzzle_speed",
                reason: "must be finite and > 0.0",
            });
        }
        if !self.base_damage.is_finite() || self.base_damage < 0.0 {
            return Err(SiskoBridgeError::InvalidProfile {
                field: "base_damage",
                reason: "must be finite and >= 0.0",
            });
        }
        if !self.penetration_energy.is_finite() || self.penetration_energy < 0.0 {
            return Err(SiskoBridgeError::InvalidProfile {
                field: "penetration_energy",
                reason: "must be finite and >= 0.0",
            });
        }
        if !self.drag_k.is_finite() || self.drag_k < 0.0 {
            return Err(SiskoBridgeError::InvalidProfile {
                field: "drag_k",
                reason: "must be finite and >= 0.0",
            });
        }
        if !self.gravity_scale.is_finite() || self.gravity_scale < 0.0 {
            return Err(SiskoBridgeError::InvalidProfile {
                field: "gravity_scale",
                reason: "must be finite and >= 0.0",
            });
        }
        if !self.max_lifetime_s.is_finite() || self.max_lifetime_s <= 0.0 {
            return Err(SiskoBridgeError::InvalidProfile {
                field: "max_lifetime_s",
                reason: "must be finite and > 0.0",
            });
        }
        Ok(())
    }
}

/// Authoritative fire command submitted by the gameplay/avatar layer after equipment & ammo validation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SiskoFireRequest {
    pub owner_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub origin: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub direction: Vec3,
    pub profile: SiskoWeaponBallisticProfile,
}

/// Read-only snapshot of a shootable target supplied by the host game / Oxide health authority.
///
/// `sisko_bridge` reads this snapshot for intersection and lethality projection only; it NEVER
/// mutates host health state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SiskoTargetSnapshot {
    pub entity_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub center: Vec3,
    pub radius: f32,
    pub hit_zone: SiskoHitZone,
    pub surface: SiskoSurfaceMaterial,
    /// Snapshot of current health from the host authority (read-only).
    pub current_health: f32,
}

impl SiskoTargetSnapshot {
    fn to_raw_target(&self) -> SiskoRawTarget {
        SiskoRawTarget {
            entity_id: self.entity_id,
            center: self.center,
            radius: self.radius,
            hit_zone: self.hit_zone,
            surface: self.surface,
            health: self.current_health,
        }
    }
}

/// Single-delivery damage proposal emitted ONCE when a projectile strikes a target.
///
/// The host health authority (e.g. Oxide or gameplay ECS) must apply this proposal at most once,
/// optionally guarded by [`SiskoHitDeliveryGate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SiskoHitProposal {
    /// Monotonic unique proposal identifier assigned by [`SiskoBallisticWorld`].
    pub proposal_id: u64,
    /// Fixed `120 Hz` tick on which the collision was resolved.
    pub tick: u64,
    pub projectile_id: u64,
    pub owner_id: u64,
    pub weapon_kind: SiskoWeaponKind,
    pub target_id: u64,
    pub hit_zone: SiskoHitZone,
    pub surface: SiskoSurfaceMaterial,
    #[serde(with = "crate::serde_vec3")]
    pub world_point: Vec3,
    /// Proposed damage to apply to `target_id` through the host health authority.
    pub proposed_damage: f32,
    /// True if `proposed_damage` is projected to deplete the target's snapshotted health.
    pub projected_lethal: bool,
    /// Underlying Sisko feedback event for hitmarkers, VFX, and combat audio.
    pub feedback: SiskoHitFeedbackEvent,
}

/// Non-target surface interaction emitted by [`sisko_core`] for sparks, penetration dust, and ricochet audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SiskoSurfaceEvent {
    Penetrated {
        tick: u64,
        projectile_id: u64,
        weapon_kind: SiskoWeaponKind,
        material: SiskoSurfaceMaterial,
        effective_thickness: f32,
        #[serde(with = "crate::serde_vec3")]
        entry_point: Vec3,
        #[serde(with = "crate::serde_vec3")]
        exit_point: Vec3,
        remaining_energy: f32,
    },
    Ricocheted {
        tick: u64,
        projectile_id: u64,
        weapon_kind: SiskoWeaponKind,
        material: SiskoSurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
        grazing_deg: f32,
        #[serde(with = "crate::serde_vec3")]
        new_direction: Vec3,
        feedback: SiskoHitFeedbackEvent,
    },
    Stopped {
        tick: u64,
        projectile_id: u64,
        weapon_kind: SiskoWeaponKind,
        material: SiskoSurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
    },
}

/// Active projectile tracked by [`SiskoBallisticWorld`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SiskoActiveProjectile {
    pub weapon_kind: SiskoWeaponKind,
    pub spawn_tick: u64,
    pub projectile: SiskoProjectile,
}

/// Output produced by one fixed `120 Hz` step of [`SiskoBallisticWorld`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SiskoStepReport {
    pub tick: u64,
    pub hit_proposals: Vec<SiskoHitProposal>,
    pub surface_events: Vec<SiskoSurfaceEvent>,
    pub active_projectiles_after_step: usize,
}

/// Telemetry receipt returned by [`SiskoBallisticWorld::step_accumulated_120hz_with_receipt`],
/// surfacing both executed substeps and any deterministic saturation clamping.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SiskoAccumulatedTickReceipt {
    pub reports: Vec<SiskoStepReport>,
    pub dropped_substeps_this_call: u64,
    pub total_dropped_substeps: u64,
    pub accumulator_clamped: bool,
    pub total_accumulator_clamped_events: u64,
    pub remaining_accumulator_s: f32,
}

/// Host-side idempotence ledger ensuring a [`SiskoHitProposal`] is applied strictly once,
/// even across retry loops or network redelivery, while bounding retained IDs via FIFO ring eviction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiskoHitDeliveryGate {
    claimed_proposal_ids: BTreeSet<u64>,
    #[serde(default)]
    claim_order: VecDeque<u64>,
    #[serde(default = "default_delivery_gate_capacity")]
    max_claimed_ids: usize,
}

impl Default for SiskoHitDeliveryGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SiskoHitDeliveryGate {
    /// Creates an empty delivery gate with the default bounded capacity
    /// ([`SISKO_DEFAULT_DELIVERY_GATE_CAPACITY`]).
    pub fn new() -> Self {
        Self::with_capacity(SISKO_DEFAULT_DELIVERY_GATE_CAPACITY)
    }

    /// Creates an empty delivery gate retaining at most `max_claimed_ids` recent proposal IDs
    /// (clamped to a minimum of `1` so single-delivery protection is never silently disabled).
    pub fn with_capacity(max_claimed_ids: usize) -> Self {
        Self {
            claimed_proposal_ids: BTreeSet::new(),
            claim_order: VecDeque::new(),
            max_claimed_ids: max_claimed_ids.max(1),
        }
    }

    /// Maximum number of claimed proposal IDs retained in the bounded eviction ring.
    pub fn max_claimed_ids(&self) -> usize {
        self.max_claimed_ids
    }

    /// Attempts to claim `proposal` for one-time application.
    ///
    /// Returns `true` strictly on the first observation of `proposal.proposal_id` within the
    /// active retention window, and `false` on any subsequent duplicate or retry. When inserting
    /// a new ID would exceed `max_claimed_ids`, the oldest retained ID is evicted in FIFO order.
    pub fn try_claim(&mut self, proposal: &SiskoHitProposal) -> bool {
        if !self.claimed_proposal_ids.insert(proposal.proposal_id) {
            return false;
        }
        self.claim_order.push_back(proposal.proposal_id);
        let cap = self.max_claimed_ids.max(1);
        while self.claim_order.len() > cap {
            if let Some(evicted) = self.claim_order.pop_front() {
                self.claimed_proposal_ids.remove(&evicted);
            }
        }
        true
    }

    /// Returns `true` if `proposal_id` is currently tracked as claimed.
    pub fn is_claimed(&self, proposal_id: u64) -> bool {
        self.claimed_proposal_ids.contains(&proposal_id)
    }

    /// Number of currently retained unique proposals in the bounded eviction window.
    pub fn claimed_count(&self) -> usize {
        self.claimed_proposal_ids.len()
    }
}

/// Single-authority `120 Hz` ballistic simulation adapter wrapping [`sisko_core::ballistics::BallisticSolver`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SiskoBallisticWorld {
    solver: SiskoBallisticSolver,
    current_tick: u64,
    next_projectile_id: u64,
    next_proposal_id: u64,
    accumulator_s: f32,
    /// Cumulative fixed `120 Hz` substeps deterministically dropped during accumulator saturation
    /// (prevents spiral-of-death without silent time loss).
    #[serde(default)]
    pub dropped_substeps: u64,
    /// Number of frame ticks where the accumulator saturated `max_substeps` and was clamped.
    #[serde(default)]
    pub accumulator_clamped_events: u64,
    projectiles: Vec<SiskoActiveProjectile>,
    emitted_projectile_targets: BTreeSet<(u64, u64)>,
    history: SiskoHitboxHistoryRing,
}

impl Default for SiskoBallisticWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl SiskoBallisticWorld {
    /// Creates a `120 Hz` ballistic world with Earth gravity `(0, -9.81, 0)` and 1 second of rewind history.
    pub fn new() -> Self {
        Self::with_gravity_and_history(Vec3::new(0.0, -9.81, 0.0), SISKO_DEFAULT_HISTORY_FRAMES)
    }

    /// Creates a `120 Hz` ballistic world with custom gravity and rewind ring capacity.
    pub fn with_gravity_and_history(gravity: Vec3, history_frames: usize) -> Self {
        Self {
            solver: SiskoBallisticSolver::with_gravity(gravity),
            current_tick: 0,
            next_projectile_id: 1,
            next_proposal_id: 1,
            accumulator_s: 0.0,
            dropped_substeps: 0,
            accumulator_clamped_events: 0,
            projectiles: Vec::new(),
            emitted_projectile_targets: BTreeSet::new(),
            history: SiskoHitboxHistoryRing::new(history_frames),
        }
    }

    /// Current authoritative `120 Hz` tick index.
    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    /// Current residual sub-tick time accumulated below `SISKO_FIXED_DT`.
    pub fn accumulator_s(&self) -> f32 {
        self.accumulator_s
    }

    /// Slice of currently in-flight projectiles.
    pub fn active_projectiles(&self) -> &[SiskoActiveProjectile] {
        &self.projectiles
    }

    /// Read-only view of the underlying `sisko-core` solver.
    pub fn solver(&self) -> &SiskoBallisticSolver {
        &self.solver
    }

    /// Read-only view of the lag-compensated hitbox history ring.
    pub fn history(&self) -> &SiskoHitboxHistoryRing {
        &self.history
    }

    /// Spawns a new projectile from a validated [`SiskoFireRequest`], returning its unique `projectile_id`.
    pub fn spawn_projectile(&mut self, req: SiskoFireRequest) -> Result<u64, SiskoBridgeError> {
        req.profile.validate()?;
        if !req.origin.is_finite() {
            return Err(SiskoBridgeError::InvalidOrigin);
        }
        if !req.direction.is_finite() || req.direction.length_squared() < 1e-8 {
            return Err(SiskoBridgeError::InvalidDirection);
        }

        let projectile_id = self.next_projectile_id;
        self.next_projectile_id = self.next_projectile_id.saturating_add(1);

        let mut projectile = SiskoProjectile::new(
            projectile_id,
            req.owner_id,
            req.origin,
            req.direction,
            req.profile.muzzle_speed,
            req.profile.base_damage,
            req.profile.penetration_energy,
        );
        projectile.drag_k = req.profile.drag_k;
        projectile.gravity_scale = req.profile.gravity_scale;
        projectile.ricochets_remaining = req.profile.max_ricochets;
        projectile.max_lifetime = req.profile.max_lifetime_s;

        self.projectiles.push(SiskoActiveProjectile {
            weapon_kind: req.profile.kind,
            spawn_tick: self.current_tick,
            projectile,
        });

        Ok(projectile_id)
    }

    /// Advances all active projectiles by exactly one fixed `120 Hz` tick (`SISKO_FIXED_DT`).
    ///
    /// `targets` is strictly read-only: internal scratch copies are handed to `sisko-core` so
    /// host health is never mutated directly. Every target hit produces at most one
    /// [`SiskoHitProposal`].
    pub fn step_fixed_120hz(
        &mut self,
        obstacles: &[SiskoObstacle],
        targets: &[SiskoTargetSnapshot],
    ) -> SiskoStepReport {
        self.current_tick = self.current_tick.saturating_add(1);
        let tick = self.current_tick;

        // Materialize ephemeral scratch targets so sisko-core never mutates host health state.
        let mut scratch_targets: Vec<SiskoRawTarget> =
            targets.iter().map(SiskoTargetSnapshot::to_raw_target).collect();
        self.history.record_tick(tick, scratch_targets.clone());

        let mut hit_proposals = Vec::new();
        let mut surface_events = Vec::new();

        for entry in &mut self.projectiles {
            let projectile_id = entry.projectile.id;
            let owner_id = entry.projectile.owner_id;
            let weapon_kind = entry.weapon_kind;

            let events = self.solver.step_projectile(
                tick,
                &mut entry.projectile,
                SISKO_FIXED_DT,
                obstacles,
                &mut scratch_targets,
            );

            for event in events {
                match event {
                    SiskoBallisticEvent::TargetHit {
                        target_id,
                        hit_zone,
                        surface,
                        point,
                        damage,
                        killed,
                        feedback,
                    } => {
                        if self
                            .emitted_projectile_targets
                            .insert((projectile_id, target_id))
                        {
                            let proposal_id = self.next_proposal_id;
                            self.next_proposal_id = self.next_proposal_id.saturating_add(1);
                            hit_proposals.push(SiskoHitProposal {
                                proposal_id,
                                tick,
                                projectile_id,
                                owner_id,
                                weapon_kind,
                                target_id,
                                hit_zone,
                                surface,
                                world_point: point,
                                proposed_damage: damage,
                                projected_lethal: killed,
                                feedback,
                            });
                        }
                    }
                    SiskoBallisticEvent::Penetrated {
                        material,
                        effective_thickness,
                        entry_point,
                        exit_point,
                        remaining_energy,
                    } => {
                        surface_events.push(SiskoSurfaceEvent::Penetrated {
                            tick,
                            projectile_id,
                            weapon_kind,
                            material,
                            effective_thickness,
                            entry_point,
                            exit_point,
                            remaining_energy,
                        });
                    }
                    SiskoBallisticEvent::Ricocheted {
                        material,
                        point,
                        grazing_deg,
                        new_direction,
                        feedback,
                    } => {
                        surface_events.push(SiskoSurfaceEvent::Ricocheted {
                            tick,
                            projectile_id,
                            weapon_kind,
                            material,
                            point,
                            grazing_deg,
                            new_direction,
                            feedback,
                        });
                    }
                    SiskoBallisticEvent::Stopped { material, point } => {
                        surface_events.push(SiskoSurfaceEvent::Stopped {
                            tick,
                            projectile_id,
                            weapon_kind,
                            material,
                            point,
                        });
                    }
                }
            }
        }

        // Retire dead projectiles immediately so they cannot re-step or re-emit hits,
        // and release their per-projectile deduplication keys to keep memory bounded.
        let mut retired_ids = Vec::new();
        self.projectiles.retain(|entry| {
            if entry.projectile.alive {
                true
            } else {
                retired_ids.push(entry.projectile.id);
                false
            }
        });
        for retired_id in retired_ids {
            self.emitted_projectile_targets
                .retain(|(proj_id, _)| *proj_id != retired_id);
        }

        SiskoStepReport {
            tick,
            hit_proposals,
            surface_events,
            active_projectiles_after_step: self.projectiles.len(),
        }
    }

    /// Accumulates host frame elapsed time and executes zero or more fixed `120 Hz` substeps
    /// (capped at `max_substeps`). Never steps a projectile with a variable render-frame `dt`.
    ///
    /// On saturation (`steps == max_substeps` while `accumulator_s >= SISKO_FIXED_DT`), clamps the
    /// accumulator deterministically to the sub-tick fractional phase remainder `< SISKO_FIXED_DT`
    /// to prevent spiral-of-death while incrementing [`Self::dropped_substeps`] and
    /// [`Self::accumulator_clamped_events`] so excess time is never silently lost.
    pub fn step_accumulated_120hz(
        &mut self,
        frame_dt_s: f32,
        max_substeps: usize,
        obstacles: &[SiskoObstacle],
        targets: &[SiskoTargetSnapshot],
    ) -> Result<Vec<SiskoStepReport>, SiskoBridgeError> {
        let receipt =
            self.step_accumulated_120hz_with_receipt(frame_dt_s, max_substeps, obstacles, targets)?;
        Ok(receipt.reports)
    }

    /// Like [`Self::step_accumulated_120hz`], returning a full [`SiskoAccumulatedTickReceipt`]
    /// detailing executed substeps, dropped substeps, and deterministic saturation clamping.
    pub fn step_accumulated_120hz_with_receipt(
        &mut self,
        frame_dt_s: f32,
        max_substeps: usize,
        obstacles: &[SiskoObstacle],
        targets: &[SiskoTargetSnapshot],
    ) -> Result<SiskoAccumulatedTickReceipt, SiskoBridgeError> {
        if !frame_dt_s.is_finite() || frame_dt_s < 0.0 {
            return Err(SiskoBridgeError::InvalidDeltaTime { dt: frame_dt_s });
        }

        self.accumulator_s += frame_dt_s;
        let mut reports = Vec::new();
        let mut steps = 0;

        while self.accumulator_s >= SISKO_FIXED_DT && steps < max_substeps {
            self.accumulator_s -= SISKO_FIXED_DT;
            reports.push(self.step_fixed_120hz(obstacles, targets));
            steps += 1;
        }

        let mut dropped_this_call = 0_u64;
        let mut clamped = false;
        if self.accumulator_s >= SISKO_FIXED_DT {
            let excess_ticks_f = (self.accumulator_s / SISKO_FIXED_DT).floor();
            let excess_ticks = if excess_ticks_f.is_finite() && excess_ticks_f >= 1.0 {
                excess_ticks_f.min(u64::MAX as f32) as u64
            } else {
                1
            };
            dropped_this_call = excess_ticks;
            clamped = true;
            // Deterministic catch-up clamp: keep only sub-tick phase remainder < SISKO_FIXED_DT.
            let remainder = self.accumulator_s - (excess_ticks as f32) * SISKO_FIXED_DT;
            let max_rem = (SISKO_FIXED_DT - 1e-6_f32).max(0.0);
            self.accumulator_s = if remainder.is_finite() {
                remainder.clamp(0.0, max_rem)
            } else {
                0.0
            };
            self.dropped_substeps = self.dropped_substeps.saturating_add(dropped_this_call);
            self.accumulator_clamped_events = self.accumulator_clamped_events.saturating_add(1);
        }

        Ok(SiskoAccumulatedTickReceipt {
            reports,
            dropped_substeps_this_call: dropped_this_call,
            total_dropped_substeps: self.dropped_substeps,
            accumulator_clamped: clamped,
            total_accumulator_clamped_events: self.accumulator_clamped_events,
            remaining_accumulator_s: self.accumulator_s,
        })
    }

    /// Performs a lag-compensated raycast against historical target snapshots at `rewind_tick`.
    pub fn rewind_raycast(
        &self,
        rewind_tick: u64,
        ray_origin: Vec3,
        ray_dir: Vec3,
        max_dist: f32,
        base_damage: f32,
    ) -> Option<SiskoRewindHit> {
        self.history
            .rewind_raycast(rewind_tick, ray_origin, ray_dir, max_dist, base_damage)
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the simulation state for replay verification.
    pub fn state_hash(&self) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        let mix_u64 = |h: &mut u64, v: u64| {
            for byte in v.to_le_bytes() {
                *h ^= u64::from(byte);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let mix_f32 = |h: &mut u64, v: f32| {
            let bits = if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() };
            mix_u64(h, u64::from(bits));
        };
        let mix_vec3 = |h: &mut u64, v: Vec3| {
            mix_f32(h, v.x);
            mix_f32(h, v.y);
            mix_f32(h, v.z);
        };

        mix_u64(&mut hash, self.current_tick);
        mix_u64(&mut hash, self.next_projectile_id);
        mix_u64(&mut hash, self.next_proposal_id);
        mix_f32(&mut hash, self.accumulator_s);
        mix_u64(&mut hash, self.dropped_substeps);
        mix_u64(&mut hash, self.accumulator_clamped_events);
        mix_vec3(&mut hash, self.solver.gravity);
        mix_u64(&mut hash, self.projectiles.len() as u64);

        for entry in &self.projectiles {
            let kind_tag: u64 = match entry.weapon_kind {
                SiskoWeaponKind::PulseAmp => 1,
                SiskoWeaponKind::SonicPistol => 2,
                SiskoWeaponKind::ThrownResonanceBlade => 3,
                SiskoWeaponKind::TurretCannon => 4,
                SiskoWeaponKind::Custom(id) => 0x1_0000 | u64::from(id),
            };
            mix_u64(&mut hash, kind_tag);
            mix_u64(&mut hash, entry.spawn_tick);
            mix_u64(&mut hash, entry.projectile.id);
            mix_u64(&mut hash, entry.projectile.owner_id);
            mix_vec3(&mut hash, entry.projectile.position);
            mix_vec3(&mut hash, entry.projectile.velocity);
            mix_f32(&mut hash, entry.projectile.penetration_energy);
            mix_u64(&mut hash, u64::from(entry.projectile.ricochets_remaining));
            mix_f32(&mut hash, entry.projectile.age);
            mix_u64(&mut hash, u64::from(entry.projectile.alive));
        }

        hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projectile_flight_advances_all_profiles_at_120hz_and_validates_inputs() {
        let mut world = SiskoBallisticWorld::new();

        // Validation rejects zero direction, NaN origin, and non-positive speed.
        let bad_dir = SiskoFireRequest {
            owner_id: 1,
            origin: Vec3::ZERO,
            direction: Vec3::ZERO,
            profile: SiskoWeaponBallisticProfile::pulse_amp(),
        };
        assert_eq!(
            world.spawn_projectile(bad_dir),
            Err(SiskoBridgeError::InvalidDirection)
        );

        let mut bad_profile = SiskoWeaponBallisticProfile::sonic_pistol();
        bad_profile.muzzle_speed = 0.0;
        assert!(matches!(
            world.spawn_projectile(SiskoFireRequest {
                owner_id: 1,
                origin: Vec3::ZERO,
                direction: Vec3::Z,
                profile: bad_profile,
            }),
            Err(SiskoBridgeError::InvalidProfile {
                field: "muzzle_speed",
                ..
            })
        ));

        // Spawn all four built-in Foreplay weapon archetypes.
        let profiles = [
            SiskoWeaponBallisticProfile::pulse_amp(),
            SiskoWeaponBallisticProfile::sonic_pistol(),
            SiskoWeaponBallisticProfile::thrown_resonance_blade(),
            SiskoWeaponBallisticProfile::turret_cannon(),
        ];
        for (idx, profile) in profiles.iter().enumerate() {
            let id = world
                .spawn_projectile(SiskoFireRequest {
                    owner_id: 10,
                    origin: Vec3::new(idx as f32 * 2.0, 2.0, 0.0),
                    direction: Vec3::Z,
                    profile: *profile,
                })
                .expect("valid preset profile should spawn");
            assert_eq!(id, (idx + 1) as u64);
        }

        // Advance 120 ticks (1.0 full simulated second at 120 Hz).
        for _ in 0..SISKO_FIXED_TICK_HZ {
            let report = world.step_fixed_120hz(&[], &[]);
            assert!(report.hit_proposals.is_empty());
            assert!(report.surface_events.is_empty());
        }
        assert_eq!(world.current_tick(), 120);
        assert_eq!(world.active_projectiles().len(), 4);

        // Thrown resonance blade drops significantly more under gravity than the flat sonic pistol.
        let sonic = &world.active_projectiles()[1].projectile;
        let blade = &world.active_projectiles()[2].projectile;
        let cannon = &world.active_projectiles()[3].projectile;
        assert!(
            blade.position.y < sonic.position.y - 3.0,
            "thrown blade (y={}) must arc lower than sonic pistol (y={})",
            blade.position.y,
            sonic.position.y
        );
        assert!(
            cannon.position.z > sonic.position.z && sonic.position.z > blade.position.z,
            "muzzle speeds must order downrange distance cleanly"
        );
        assert!(
            cannon.velocity.length() < SiskoWeaponBallisticProfile::turret_cannon().muzzle_speed,
            "quadratic air drag must decelerate turret shell"
        );
    }

    #[test]
    fn hit_detection_emits_proposal_without_mutating_host_health_and_enforces_single_delivery() {
        let mut world = SiskoBallisticWorld::with_gravity_and_history(Vec3::ZERO, 64);

        // Host owns health in its own map/struct — Sisko only sees immutable snapshots.
        let mut host_authoritative_hp: f32 = 100.0;
        let target_snapshot = SiskoTargetSnapshot {
            entity_id: 77,
            center: Vec3::new(0.0, 1.6, 5.0),
            radius: 0.35,
            hit_zone: SiskoHitZone::Head,
            surface: SiskoSurfaceMaterial::Flesh,
            current_health: host_authoritative_hp,
        };

        let mut pulse = SiskoWeaponBallisticProfile::pulse_amp();
        pulse.drag_k = 0.0; // exact speed so Head multiplier (2.5x * 28 = 70) is deterministic
        let proj_id = world
            .spawn_projectile(SiskoFireRequest {
                owner_id: 1,
                origin: Vec3::new(0.0, 1.6, 0.0),
                direction: Vec3::Z,
                profile: pulse,
            })
            .expect("spawn pulse amp");

        let mut collected = Vec::new();
        // Step 20 ticks (well past impact at ~tick 4).
        for _ in 0..20 {
            let report = world.step_fixed_120hz(&[], std::slice::from_ref(&target_snapshot));
            collected.extend(report.hit_proposals);
        }

        // Single-delivery invariant #1: exactly ONE proposal emitted across all 20 ticks,
        // projectile retired immediately, and host snapshot/health untouched by Sisko.
        assert_eq!(collected.len(), 1);
        assert_eq!(world.active_projectiles().len(), 0);
        assert_eq!(target_snapshot.current_health, 100.0);
        assert_eq!(host_authoritative_hp, 100.0);

        let proposal = &collected[0];
        assert_eq!(proposal.proposal_id, 1);
        assert_eq!(proposal.projectile_id, proj_id);
        assert_eq!(proposal.owner_id, 1);
        assert_eq!(proposal.weapon_kind, SiskoWeaponKind::PulseAmp);
        assert_eq!(proposal.target_id, 77);
        assert_eq!(proposal.hit_zone, SiskoHitZone::Head);
        assert!((proposal.proposed_damage - 70.0).abs() < 1e-3);
        assert!(!proposal.projected_lethal);
        assert_eq!(proposal.feedback.kind, SiskoHitFeedbackKind::Critical);

        // Single-delivery invariant #2: host applies proposal through SiskoHitDeliveryGate;
        // duplicate retry is rejected so damage cannot double-apply.
        let mut gate = SiskoHitDeliveryGate::new();
        assert!(gate.try_claim(proposal));
        host_authoritative_hp = (host_authoritative_hp - proposal.proposed_damage).max(0.0);
        assert!((host_authoritative_hp - 30.0).abs() < 1e-3);

        // Simulated retry / duplicate network packet MUST be rejected.
        assert!(!gate.try_claim(proposal));
        assert!(gate.is_claimed(proposal.proposal_id));
        assert_eq!(gate.claimed_count(), 1);
    }

    #[test]
    fn ricochet_and_material_penetration_emit_typed_surface_events() {
        // 1. Grazing metal ricochet with a thrown resonance blade.
        let mut ricochet_world = SiskoBallisticWorld::with_gravity_and_history(Vec3::ZERO, 32);
        let metal_floor = SiskoObstacle {
            center: Vec3::new(0.0, 0.0, 4.0),
            normal: Vec3::Y,
            face_radius: 10.0,
            thickness: 0.4,
            material: SiskoSurfaceMaterial::Metal,
        };
        let shallow_dir = Vec3::new(
            0.0,
            -12.0_f32.to_radians().sin(),
            12.0_f32.to_radians().cos(),
        );
        let blade_id = ricochet_world
            .spawn_projectile(SiskoFireRequest {
                owner_id: 2,
                origin: Vec3::new(0.0, 0.65, 0.0),
                direction: shallow_dir,
                profile: SiskoWeaponBallisticProfile::thrown_resonance_blade(),
            })
            .expect("spawn thrown blade");

        let mut saw_ricochet = false;
        for _ in 0..30 {
            let report = ricochet_world.step_fixed_120hz(std::slice::from_ref(&metal_floor), &[]);
            for ev in report.surface_events {
                if let SiskoSurfaceEvent::Ricocheted {
                    projectile_id,
                    weapon_kind,
                    material,
                    new_direction,
                    feedback,
                    ..
                } = ev
                {
                    assert_eq!(projectile_id, blade_id);
                    assert_eq!(weapon_kind, SiskoWeaponKind::ThrownResonanceBlade);
                    assert_eq!(material, SiskoSurfaceMaterial::Metal);
                    assert!(new_direction.y > 0.0, "ricochet must bounce upward");
                    assert_eq!(feedback.kind, SiskoHitFeedbackKind::Ricochet);
                    saw_ricochet = true;
                }
            }
        }
        assert!(saw_ricochet, "expected grazing metal ricochet event");
        assert_eq!(ricochet_world.active_projectiles().len(), 1);

        // 2. Turret cannon penetrates thin wood cover, then stops on thick metal bulkhead.
        let mut pen_world = SiskoBallisticWorld::with_gravity_and_history(Vec3::ZERO, 32);
        let wood_cover = SiskoObstacle {
            center: Vec3::new(0.0, 0.0, 6.0),
            normal: Vec3::NEG_Z,
            face_radius: 5.0,
            thickness: 0.30, // 0.30m * 420 = 126 energy cost (well under 1400)
            material: SiskoSurfaceMaterial::Wood,
        };
        let heavy_bulkhead = SiskoObstacle {
            center: Vec3::new(0.0, 0.0, 12.0),
            normal: Vec3::NEG_Z,
            face_radius: 5.0,
            thickness: 0.80, // 0.80m * 2200 = 1760 energy cost (exceeds remaining ~1274)
            material: SiskoSurfaceMaterial::Metal,
        };
        pen_world
            .spawn_projectile(SiskoFireRequest {
                owner_id: 3,
                origin: Vec3::ZERO,
                direction: Vec3::Z,
                profile: SiskoWeaponBallisticProfile::turret_cannon(),
            })
            .expect("spawn turret cannon");

        let mut penetrated_wood = false;
        let mut stopped_metal = false;
        for _ in 0..20 {
            let report = pen_world.step_fixed_120hz(
                &[wood_cover.clone(), heavy_bulkhead.clone()],
                &[],
            );
            for ev in report.surface_events {
                match ev {
                    SiskoSurfaceEvent::Penetrated {
                        weapon_kind: SiskoWeaponKind::TurretCannon,
                        material: SiskoSurfaceMaterial::Wood,
                        remaining_energy,
                        ..
                    } => {
                        penetrated_wood = true;
                        assert!(remaining_energy > 1200.0 && remaining_energy < 1300.0);
                    }
                    SiskoSurfaceEvent::Stopped {
                        weapon_kind: SiskoWeaponKind::TurretCannon,
                        material: SiskoSurfaceMaterial::Metal,
                        ..
                    } => {
                        stopped_metal = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(penetrated_wood, "turret shell must penetrate thin wood");
        assert!(stopped_metal, "turret shell must stop on thick bulkhead");
        assert_eq!(pen_world.active_projectiles().len(), 0);
    }

    #[test]
    fn deterministic_replay_and_accumulated_120hz_stepping_are_bit_exact() {
        let run_scenario = || -> (Vec<SiskoStepReport>, Vec<u64>, SiskoBallisticWorld) {
            let mut world = SiskoBallisticWorld::new();
            let wood_wall = SiskoObstacle {
                center: Vec3::new(0.0, 1.5, 5.0),
                normal: Vec3::NEG_Z,
                face_radius: 4.0,
                thickness: 0.25,
                material: SiskoSurfaceMaterial::Wood,
            };

            world
                .spawn_projectile(SiskoFireRequest {
                    owner_id: 1,
                    origin: Vec3::new(0.0, 1.5, 0.0),
                    direction: Vec3::Z,
                    profile: SiskoWeaponBallisticProfile::sonic_pistol(),
                })
                .expect("spawn sonic pistol");
            world
                .spawn_projectile(SiskoFireRequest {
                    owner_id: 1,
                    origin: Vec3::new(0.5, 1.8, 0.0),
                    direction: Vec3::new(0.0, 0.08, 1.0),
                    profile: SiskoWeaponBallisticProfile::thrown_resonance_blade(),
                })
                .expect("spawn blade");

            let mut reports = Vec::new();
            let mut hashes = Vec::new();
            for step in 0..40_u64 {
                let target = SiskoTargetSnapshot {
                    entity_id: 500,
                    center: Vec3::new(0.0, 1.5, 10.0 + step as f32 * 0.02),
                    radius: 0.5,
                    hit_zone: SiskoHitZone::Torso,
                    surface: SiskoSurfaceMaterial::Flesh,
                    current_health: 60.0,
                };
                let report = world.step_fixed_120hz(
                    std::slice::from_ref(&wood_wall),
                    std::slice::from_ref(&target),
                );
                hashes.push(world.state_hash());
                reports.push(report);
            }
            (reports, hashes, world)
        };

        let (reports_a, hashes_a, world_a) = run_scenario();
        let (reports_b, hashes_b, world_b) = run_scenario();

        assert_eq!(reports_a, reports_b);
        assert_eq!(hashes_a, hashes_b);
        assert_eq!(world_a, world_b);
        assert!(
            reports_a
                .iter()
                .any(|r| !r.hit_proposals.is_empty()),
            "scenario should exercise a live target hit after wood penetration"
        );
        assert!(
            reports_a
                .iter()
                .any(|r| r.surface_events.iter().any(|e| matches!(
                    e,
                    SiskoSurfaceEvent::Penetrated {
                        material: SiskoSurfaceMaterial::Wood,
                        ..
                    }
                ))),
            "scenario should exercise wood penetration before hitting the target"
        );

        // Verify accumulated 120 Hz stepping rejects bad dt and executes exact substeps.
        let mut acc_world = SiskoBallisticWorld::new();
        assert!(matches!(
            acc_world.step_accumulated_120hz(-0.01, 4, &[], &[]),
            Err(SiskoBridgeError::InvalidDeltaTime { .. })
        ));
        assert!(matches!(
            acc_world.step_accumulated_120hz(f32::NAN, 4, &[], &[]),
            Err(SiskoBridgeError::InvalidDeltaTime { .. })
        ));

        // 1/60s = 2 exact 120 Hz substeps.
        let substeps = acc_world
            .step_accumulated_120hz(2.0 * SISKO_FIXED_DT, 8, &[], &[])
            .expect("valid dt");
        assert_eq!(substeps.len(), 2);
        assert_eq!(acc_world.current_tick(), 2);
    }

    #[test]
    fn lag_compensated_rewind_raycast_reads_120hz_history_ring() {
        let mut world = SiskoBallisticWorld::new();

        // Tick 1: target at X = 0.0
        let snap1 = SiskoTargetSnapshot {
            entity_id: 900,
            center: Vec3::new(0.0, 1.7, 15.0),
            radius: 0.3,
            hit_zone: SiskoHitZone::Vulnerable,
            surface: SiskoSurfaceMaterial::Flesh,
            current_health: 100.0,
        };
        world.step_fixed_120hz(&[], &[snap1]);

        // Tick 2: target moves to X = 2.0
        let snap2 = SiskoTargetSnapshot {
            entity_id: 900,
            center: Vec3::new(2.0, 1.7, 15.0),
            radius: 0.3,
            hit_zone: SiskoHitZone::Vulnerable,
            surface: SiskoSurfaceMaterial::Flesh,
            current_health: 100.0,
        };
        world.step_fixed_120hz(&[], &[snap2]);

        // Shooting down X = 0.0 at current tick 2 misses, but rewinding to tick 1 hits Vulnerable (4x).
        assert!(
            world
                .rewind_raycast(2, Vec3::new(0.0, 1.7, 0.0), Vec3::Z, 30.0, 30.0)
                .is_none()
        );
        let hit = world
            .rewind_raycast(1, Vec3::new(0.0, 1.7, 0.0), Vec3::Z, 30.0, 30.0)
            .expect("rewound raycast at tick 1 should hit target");
        assert_eq!(hit.target_id, 900);
        assert_eq!(hit.hit_zone, SiskoHitZone::Vulnerable);
        assert!((hit.damage - 120.0).abs() < 1e-3);
        assert_eq!(hit.feedback.kind, SiskoHitFeedbackKind::Kill);
    }

    #[test]
    fn delivery_gate_evicts_oldest_ids_above_capacity() {
        let make_proposal = |proposal_id: u64| SiskoHitProposal {
            proposal_id,
            tick: proposal_id,
            projectile_id: proposal_id,
            owner_id: 1,
            weapon_kind: SiskoWeaponKind::PulseAmp,
            target_id: 77,
            hit_zone: SiskoHitZone::Torso,
            surface: SiskoSurfaceMaterial::Flesh,
            world_point: Vec3::ZERO,
            proposed_damage: 25.0,
            projected_lethal: false,
            feedback: SiskoHitFeedbackEvent {
                kind: SiskoHitFeedbackKind::Normal,
                target_id: Some(77),
                hit_zone: Some(SiskoHitZone::Torso),
                surface: SiskoSurfaceMaterial::Flesh,
                damage: 25.0,
                world_point: Vec3::ZERO,
                tick: proposal_id,
            },
        };

        // Default gate uses bounded 4096 capacity and matches Default::default().
        let default_gate = SiskoHitDeliveryGate::new();
        assert_eq!(
            default_gate.max_claimed_ids(),
            SISKO_DEFAULT_DELIVERY_GATE_CAPACITY
        );
        assert_eq!(default_gate, SiskoHitDeliveryGate::default());

        // Small bounded gate verifies exact FIFO eviction + active duplicate rejection.
        let mut small_gate = SiskoHitDeliveryGate::with_capacity(4);
        assert_eq!(small_gate.max_claimed_ids(), 4);

        for id in 1..=10_u64 {
            let proposal = make_proposal(id);
            assert!(small_gate.try_claim(&proposal), "first claim of {id} must succeed");
            assert!(
                !small_gate.try_claim(&proposal),
                "immediate duplicate of {id} must be rejected"
            );
            assert!(
                small_gate.claimed_count() <= 4,
                "retained IDs must never exceed capacity"
            );
            assert_eq!(
                small_gate.claimed_proposal_ids.len(),
                small_gate.claim_order.len(),
                "BTreeSet and VecDeque ring must stay in lockstep"
            );
        }

        assert_eq!(small_gate.claimed_count(), 4);
        for evicted_id in 1..=6_u64 {
            assert!(
                !small_gate.is_claimed(evicted_id),
                "oldest proposal {evicted_id} must be evicted"
            );
        }
        for active_id in 7..=10_u64 {
            assert!(
                small_gate.is_claimed(active_id),
                "recent proposal {active_id} must remain tracked"
            );
            assert!(
                !small_gate.try_claim(&make_proposal(active_id)),
                "duplicate retry for active proposal {active_id} must be rejected"
            );
        }

        // Zero capacity clamps to 1 so single-delivery protection is never silently disabled.
        let mut min_gate = SiskoHitDeliveryGate::with_capacity(0);
        assert_eq!(min_gate.max_claimed_ids(), 1);
        let p1 = make_proposal(100);
        let p2 = make_proposal(101);
        assert!(min_gate.try_claim(&p1));
        assert!(!min_gate.try_claim(&p1));
        assert!(min_gate.try_claim(&p2));
        assert_eq!(min_gate.claimed_count(), 1);
        assert!(!min_gate.is_claimed(100));
        assert!(min_gate.is_claimed(101));

        // Long-session simulation: 10,000 proposals stay strictly capped at default 4096.
        let mut session_gate = SiskoHitDeliveryGate::new();
        for id in 1..=10_000_u64 {
            assert!(session_gate.try_claim(&make_proposal(id)));
        }
        assert_eq!(
            session_gate.claimed_count(),
            SISKO_DEFAULT_DELIVERY_GATE_CAPACITY
        );
        assert_eq!(
            session_gate.claim_order.len(),
            SISKO_DEFAULT_DELIVERY_GATE_CAPACITY
        );
        assert!(!session_gate.is_claimed(1));
        assert!(session_gate.is_claimed(10_000));
        assert!(!session_gate.try_claim(&make_proposal(10_000)));
    }

    #[test]
    fn accumulator_saturation_clamps_without_spiral_of_death_and_records_dropped_substeps() {
        let mut world = SiskoBallisticWorld::new();
        assert_eq!(world.dropped_substeps, 0);
        assert_eq!(world.accumulator_clamped_events, 0);

        // Feed a massive hitch of 10.25 ticks with max_substeps = 4:
        // must execute 4 ticks, deterministically drop 6 whole ticks, keep 0.25-tick phase,
        // and increment both dropped_substeps and accumulator_clamped_events.
        let receipt = world
            .step_accumulated_120hz_with_receipt(10.25 * SISKO_FIXED_DT, 4, &[], &[])
            .expect("valid hitch dt");
        assert_eq!(receipt.reports.len(), 4);
        assert_eq!(world.current_tick(), 4);
        assert!(receipt.accumulator_clamped);
        assert_eq!(receipt.dropped_substeps_this_call, 6);
        assert_eq!(receipt.total_dropped_substeps, 6);
        assert_eq!(receipt.total_accumulator_clamped_events, 1);
        assert_eq!(world.dropped_substeps, 6);
        assert_eq!(world.accumulator_clamped_events, 1);
        assert!(
            world.accumulator_s() < SISKO_FIXED_DT,
            "clamped accumulator ({}) must stay strictly below one fixed tick",
            world.accumulator_s()
        );
        assert!((world.accumulator_s() - 0.25 * SISKO_FIXED_DT).abs() < 1e-5);

        // Next normal frame (1.0 tick) must execute exactly 1 tick with ZERO spiral-of-death
        // carry-over and zero new drops.
        let next = world
            .step_accumulated_120hz_with_receipt(SISKO_FIXED_DT, 4, &[], &[])
            .expect("valid normal dt");
        assert_eq!(next.reports.len(), 1);
        assert_eq!(world.current_tick(), 5);
        assert!(!next.accumulator_clamped);
        assert_eq!(next.dropped_substeps_this_call, 0);
        assert_eq!(world.dropped_substeps, 6);
        assert_eq!(world.accumulator_clamped_events, 1);

        // Second saturation check via step_accumulated_120hz accumulates monotonically.
        let second = world
            .step_accumulated_120hz(5.0 * SISKO_FIXED_DT, 2, &[], &[])
            .expect("valid second hitch");
        assert_eq!(second.len(), 2);
        assert_eq!(world.dropped_substeps, 9);
        assert_eq!(world.accumulator_clamped_events, 2);
    }
}
