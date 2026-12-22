//! *Battalion Wars 2* Consciousness Hotswap & 4-Echelon Tactical Command Ring
//! (`UnitPossessionDirector`, `TacticalUnitClass`, `EchelonGroup`, `SquadOrder`).
//!
//! Clean-room `MPL-2.0` Rust implementation of hybrid third-person action + RTS squad
//! command mechanics:
//! - **Zero-Momentum-Loss Consciousness Hotswap (`hotswap_to_unit`):** Transfers
//!   player control instantaneously to any living friendly unit on the battlefield
//!   while preserving exact velocity, heading, and weapon/ability cooldowns, handing
//!   the vacated unit directly back to autonomous AI control with a smooth
//!   `0.0..=1.0` camera warp blend.
//! - **4-Echelon Tactical Command Ring (`EchelonGroup`, `SquadOrder`):** Issues
//!   orders (`FollowCommander`, `AttackTarget`, `CaptureOrGuardZone`, `SentryHold`)
//!   to either `AllUnits` or a filtered `TacticalUnitClass`.
//! - **Emergency Auto-Swap on Fatal Damage:** If the currently possessed unit is
//!   destroyed, consciousness automatically jumps to the nearest living friendly
//!   squadmate instead of triggering an instant game-over.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::blackboard::EntityId;
use crate::serde_math;

/// Number of echelon slots on the *Battalion Wars 2* tactical command ring.
pub const COMMAND_RING_ECHELON_COUNT: usize = 4;

/// Errors returned by [`UnitPossessionDirector`] operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum TacticalHotswapError {
    #[error("unit `{0:?}` is not registered in the battlefield director")]
    UnknownUnit(EntityId),
    #[error("cannot possess destroyed unit `{0:?}`")]
    UnitDestroyed(EntityId),
    #[error("cannot possess non-friendly unit `{0:?}`")]
    NotFriendlyUnit(EntityId),
    #[error("echelon slot `{0}` is out of bounds (expected 0..4)")]
    InvalidEchelonSlot(usize),
    #[error("invalid damage `{0}`: damage must be finite and non-negative")]
    InvalidDamage(f32),
}

/// *Battalion Wars 2* tactical unit archetypes across infantry, armor, air, and artillery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TacticalUnitClass {
    RifleGrunt,
    BazookaVet,
    HeavyTank,
    GunshipHeli,
    FighterJet,
    Artillery,
}

impl TacticalUnitClass {
    /// Canonical default max health for this unit class.
    pub const fn default_max_health(self) -> f32 {
        match self {
            Self::RifleGrunt => 100.0,
            Self::BazookaVet => 115.0,
            Self::HeavyTank => 450.0,
            Self::GunshipHeli => 280.0,
            Self::FighterJet => 220.0,
            Self::Artillery => 180.0,
        }
    }

    /// Canonical default cruising speed (`m/s`) for this unit class.
    pub const fn default_max_speed_mps(self) -> f32 {
        match self {
            Self::RifleGrunt => 6.5,
            Self::BazookaVet => 5.5,
            Self::HeavyTank => 12.0,
            Self::GunshipHeli => 24.0,
            Self::FighterJet => 48.0,
            Self::Artillery => 7.0,
        }
    }

    /// Canonical default engagement standoff range (`meters`).
    pub const fn default_engagement_range_m(self) -> f32 {
        match self {
            Self::RifleGrunt => 32.0,
            Self::BazookaVet => 42.0,
            Self::HeavyTank => 75.0,
            Self::GunshipHeli => 80.0,
            Self::FighterJet => 110.0,
            Self::Artillery => 140.0,
        }
    }

    /// Returns `true` for airborne classes (`GunshipHeli`, `FighterJet`).
    pub const fn is_airborne(self) -> bool {
        matches!(self, Self::GunshipHeli | Self::FighterJet)
    }
}

/// Allegiance of a battlefield unit.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum UnitFaction {
    #[default]
    Friendly,
    Hostile,
    Neutral,
}

/// Active control mode of a unit on the battlefield.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum UnitControlMode {
    PlayerPossessed,
    #[default]
    AutonomousAi,
    Destroyed,
}

/// Tactical orders issued from the 4-echelon command ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SquadOrder {
    #[default]
    FollowCommander,
    AttackTarget(EntityId),
    CaptureOrGuardZone(#[serde(with = "serde_math::vec3")] Vec3),
    SentryHold,
}

/// Target filter selecting either all friendly units or a specific [`TacticalUnitClass`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum EchelonFilter {
    #[default]
    AllUnits,
    UnitClass(TacticalUnitClass),
}

impl EchelonFilter {
    /// Returns `true` if `class` matches this filter.
    pub const fn matches(self, class: TacticalUnitClass) -> bool {
        match self {
            Self::AllUnits => true,
            Self::UnitClass(target) => matches_unit_class(class, target),
        }
    }
}

impl From<TacticalUnitClass> for EchelonFilter {
    fn from(value: TacticalUnitClass) -> Self {
        Self::UnitClass(value)
    }
}

const fn matches_unit_class(a: TacticalUnitClass, b: TacticalUnitClass) -> bool {
    matches!(
        (a, b),
        (TacticalUnitClass::RifleGrunt, TacticalUnitClass::RifleGrunt)
            | (TacticalUnitClass::BazookaVet, TacticalUnitClass::BazookaVet)
            | (TacticalUnitClass::HeavyTank, TacticalUnitClass::HeavyTank)
            | (
                TacticalUnitClass::GunshipHeli,
                TacticalUnitClass::GunshipHeli
            )
            | (TacticalUnitClass::FighterJet, TacticalUnitClass::FighterJet)
            | (TacticalUnitClass::Artillery, TacticalUnitClass::Artillery)
    )
}

/// Single sector on the 4-Echelon Tactical Command Ring.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EchelonGroup {
    pub slot: usize,
    pub label: String,
    pub filter: EchelonFilter,
    pub active_order: SquadOrder,
}

impl EchelonGroup {
    /// Returns the default 4-echelon command ring layout.
    pub fn default_ring() -> [Self; COMMAND_RING_ECHELON_COUNT] {
        [
            Self {
                slot: 0,
                label: "All Units".to_string(),
                filter: EchelonFilter::AllUnits,
                active_order: SquadOrder::FollowCommander,
            },
            Self {
                slot: 1,
                label: "Armor".to_string(),
                filter: EchelonFilter::UnitClass(TacticalUnitClass::HeavyTank),
                active_order: SquadOrder::FollowCommander,
            },
            Self {
                slot: 2,
                label: "Gunships".to_string(),
                filter: EchelonFilter::UnitClass(TacticalUnitClass::GunshipHeli),
                active_order: SquadOrder::FollowCommander,
            },
            Self {
                slot: 3,
                label: "Artillery".to_string(),
                filter: EchelonFilter::UnitClass(TacticalUnitClass::Artillery),
                active_order: SquadOrder::SentryHold,
            },
        ]
    }
}

/// Smooth camera warp interpolation state (`alpha` in `0.0..=1.0`) triggered on consciousness hotswap.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraWarpBlend {
    pub active: bool,
    /// Normalized warp progress in `0.0..=1.0`.
    pub alpha: f32,
    pub duration_secs: f32,
    #[serde(with = "serde_math::vec3")]
    pub start_position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub target_position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub current_position: Vec3,
}

impl Default for CameraWarpBlend {
    fn default() -> Self {
        Self {
            active: false,
            alpha: 1.0,
            duration_secs: 0.35,
            start_position: Vec3::ZERO,
            target_position: Vec3::ZERO,
            current_position: Vec3::ZERO,
        }
    }
}

impl CameraWarpBlend {
    /// Begins a camera warp from `from` toward `to` over `duration_secs` starting at `alpha = 0.0`.
    pub fn begin(&mut self, from: Vec3, to: Vec3, duration_secs: f32) {
        let dur = if duration_secs.is_finite() && duration_secs > 1e-4 {
            duration_secs
        } else {
            0.0
        };
        if dur == 0.0 {
            self.active = false;
            self.alpha = 1.0;
            self.duration_secs = 0.0;
            self.start_position = from;
            self.target_position = to;
            self.current_position = to;
        } else {
            self.active = true;
            self.alpha = 0.0;
            self.duration_secs = dur;
            self.start_position = from;
            self.target_position = to;
            self.current_position = from;
        }
    }

    /// Advances the warp blend by `dt_secs`, tracking the live `target_position`.
    pub fn step(&mut self, dt_secs: f32, live_target_position: Vec3) {
        self.target_position = live_target_position;
        if !self.active {
            self.alpha = 1.0;
            self.current_position = live_target_position;
            return;
        }
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        if self.duration_secs <= 1e-4 {
            self.alpha = 1.0;
            self.active = false;
            self.current_position = live_target_position;
            return;
        }
        self.alpha = (self.alpha + dt_secs / self.duration_secs).clamp(0.0, 1.0);
        let smooth = self.alpha * self.alpha * (3.0 - 2.0 * self.alpha);
        self.current_position = self.start_position.lerp(live_target_position, smooth);
        if self.alpha >= 1.0 - 1e-6 {
            self.alpha = 1.0;
            self.active = false;
            self.current_position = live_target_position;
        }
    }
}

/// Complete simulation state for a single tactical unit on the battlefield.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacticalUnitState {
    pub id: EntityId,
    pub class: TacticalUnitClass,
    pub faction: UnitFaction,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub velocity: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub heading: Vec3,
    pub health: f32,
    pub max_health: f32,
    pub alive: bool,
    pub weapon_cooldown_secs: f32,
    pub ability_cooldown_secs: f32,
    pub ammo: u32,
    pub max_speed_mps: f32,
    pub engagement_range_m: f32,
    pub control_mode: UnitControlMode,
    pub active_order: SquadOrder,
    #[serde(with = "serde_math::vec3")]
    pub ai_desired_velocity: Vec3,
}

impl TacticalUnitState {
    /// Creates a living unit with class defaults at `position` facing `heading`.
    pub fn new(
        id: EntityId,
        class: TacticalUnitClass,
        faction: UnitFaction,
        position: Vec3,
    ) -> Self {
        let max_health = class.default_max_health();
        Self {
            id,
            class,
            faction,
            position,
            velocity: Vec3::ZERO,
            heading: Vec3::NEG_Z,
            health: max_health,
            max_health,
            alive: true,
            weapon_cooldown_secs: 0.0,
            ability_cooldown_secs: 0.0,
            ammo: 99,
            max_speed_mps: class.default_max_speed_mps(),
            engagement_range_m: class.default_engagement_range_m(),
            control_mode: UnitControlMode::AutonomousAi,
            active_order: SquadOrder::FollowCommander,
            ai_desired_velocity: Vec3::ZERO,
        }
    }

    /// Builder helper setting exact initial velocity and normalized heading.
    pub fn with_kinematics(mut self, velocity: Vec3, heading: Vec3) -> Self {
        self.velocity = velocity;
        if heading.length_squared() > 1e-8 {
            self.heading = heading.normalize();
        }
        self
    }

    /// Builder helper setting active weapon and ability cooldowns.
    pub fn with_cooldowns(mut self, weapon_secs: f32, ability_secs: f32) -> Self {
        self.weapon_cooldown_secs = weapon_secs.max(0.0);
        self.ability_cooldown_secs = ability_secs.max(0.0);
        self
    }
}

/// Result of a [`UnitPossessionDirector::hotswap_to_unit`] transition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HotswapOutcome {
    pub vacated_unit: Option<EntityId>,
    pub possessed_unit: EntityId,
    pub camera_warp_started: bool,
    pub camera_alpha: f32,
}

/// Result of [`UnitPossessionDirector::apply_damage`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DamageOutcome {
    pub target_unit: EntityId,
    pub remaining_health: f32,
    pub destroyed: bool,
    pub emergency_swapped_to: Option<EntityId>,
    pub squad_wiped: bool,
}

/// Per-tick telemetry returned by [`UnitPossessionDirector::step_tick`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectorTickOutput {
    pub tick: u64,
    pub possessed_unit: Option<EntityId>,
    pub camera_alpha: f32,
    #[serde(with = "serde_math::vec3")]
    pub camera_position: Vec3,
    pub emergency_swapped_to: Option<EntityId>,
    pub squad_wiped: bool,
}

/// Tunable parameters for [`UnitPossessionDirector`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacticalHotswapConfig {
    pub camera_warp_duration_secs: f32,
    pub follow_distance_m: f32,
    pub follow_deadzone_m: f32,
    pub capture_zone_radius_m: f32,
    pub ai_accel_mps2: f32,
    pub integrate_player_position: bool,
    pub auto_swap_on_fatal: bool,
}

impl Default for TacticalHotswapConfig {
    fn default() -> Self {
        Self {
            camera_warp_duration_secs: 0.35,
            follow_distance_m: 8.0,
            follow_deadzone_m: 2.5,
            capture_zone_radius_m: 4.5,
            ai_accel_mps2: 24.0,
            integrate_player_position: true,
            auto_swap_on_fatal: true,
        }
    }
}

/// Bit-exact serializable snapshot of [`UnitPossessionDirector`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitPossessionSnapshot {
    pub tick: u64,
    pub possessed_unit: Option<EntityId>,
    pub units: BTreeMap<EntityId, TacticalUnitState>,
    pub echelons: [EchelonGroup; COMMAND_RING_ECHELON_COUNT],
    pub camera_warp: CameraWarpBlend,
    pub config: TacticalHotswapConfig,
}

/// Battlefield possession director & 4-echelon tactical squad commander.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitPossessionDirector {
    pub tick: u64,
    pub possessed_unit: Option<EntityId>,
    pub units: BTreeMap<EntityId, TacticalUnitState>,
    pub echelons: [EchelonGroup; COMMAND_RING_ECHELON_COUNT],
    pub camera_warp: CameraWarpBlend,
    pub config: TacticalHotswapConfig,
}

impl Default for UnitPossessionDirector {
    fn default() -> Self {
        Self::new(TacticalHotswapConfig::default())
    }
}

impl UnitPossessionDirector {
    /// Creates a new director with the canonical 4-echelon command ring.
    pub fn new(config: TacticalHotswapConfig) -> Self {
        Self {
            tick: 0,
            possessed_unit: None,
            units: BTreeMap::new(),
            echelons: EchelonGroup::default_ring(),
            camera_warp: CameraWarpBlend {
                duration_secs: config.camera_warp_duration_secs,
                ..CameraWarpBlend::default()
            },
            config,
        }
    }

    /// Registers a unit onto the battlefield.
    pub fn spawn_unit(&mut self, unit: TacticalUnitState) {
        self.units.insert(unit.id, unit);
    }

    /// Returns an immutable reference to a unit by [`EntityId`].
    pub fn unit(&self, id: EntityId) -> Option<&TacticalUnitState> {
        self.units.get(&id)
    }

    /// Returns a mutable reference to a unit by [`EntityId`].
    pub fn unit_mut(&mut self, id: EntityId) -> Option<&mut TacticalUnitState> {
        self.units.get_mut(&id)
    }

    /// Returns the currently player-possessed unit, if any.
    pub fn possessed(&self) -> Option<&TacticalUnitState> {
        self.possessed_unit.and_then(|id| self.units.get(&id))
    }

    /// Transfers player consciousness instantaneously to `target_id` with **zero momentum loss**:
    /// - Preserves `target_id`'s exact velocity, heading, ammo, and cooldowns.
    /// - Returns the vacated unit immediately to [`UnitControlMode::AutonomousAi`] while
    ///   preserving its velocity, heading, ammo, and cooldowns.
    /// - Starts a [`CameraWarpBlend`] (`0.0..=1.0`) from the previous camera position to `target_id`.
    pub fn hotswap_to_unit(
        &mut self,
        target_id: EntityId,
    ) -> Result<HotswapOutcome, TacticalHotswapError> {
        let (target_faction, target_alive, target_pos) = {
            let target = self
                .units
                .get(&target_id)
                .ok_or(TacticalHotswapError::UnknownUnit(target_id))?;
            (target.faction, target.alive, target.position)
        };

        if !target_alive {
            return Err(TacticalHotswapError::UnitDestroyed(target_id));
        }
        if target_faction != UnitFaction::Friendly {
            return Err(TacticalHotswapError::NotFriendlyUnit(target_id));
        }

        if self.possessed_unit == Some(target_id) {
            if let Some(u) = self.units.get_mut(&target_id) {
                u.control_mode = UnitControlMode::PlayerPossessed;
            }
            return Ok(HotswapOutcome {
                vacated_unit: None,
                possessed_unit: target_id,
                camera_warp_started: false,
                camera_alpha: self.camera_warp.alpha,
            });
        }

        let start_cam_pos = if self.camera_warp.active {
            self.camera_warp.current_position
        } else if let Some(prev_id) = self.possessed_unit
            && let Some(prev) = self.units.get(&prev_id)
        {
            prev.position
        } else {
            target_pos
        };

        let vacated = self.possessed_unit;
        if let Some(prev_id) = vacated
            && let Some(prev) = self.units.get_mut(&prev_id)
            && prev.alive
        {
            prev.control_mode = UnitControlMode::AutonomousAi;
        }

        if let Some(target) = self.units.get_mut(&target_id) {
            target.control_mode = UnitControlMode::PlayerPossessed;
        }
        self.possessed_unit = Some(target_id);
        self.camera_warp.begin(
            start_cam_pos,
            target_pos,
            self.config.camera_warp_duration_secs,
        );

        Ok(HotswapOutcome {
            vacated_unit: vacated,
            possessed_unit: target_id,
            camera_warp_started: self.camera_warp.active,
            camera_alpha: self.camera_warp.alpha,
        })
    }

    /// Reconfigures one of the 4 command-ring echelons (`slot` in `0..4`).
    pub fn configure_echelon(
        &mut self,
        slot: usize,
        label: impl Into<String>,
        filter: EchelonFilter,
    ) -> Result<(), TacticalHotswapError> {
        let echelon = self
            .echelons
            .get_mut(slot)
            .ok_or(TacticalHotswapError::InvalidEchelonSlot(slot))?;
        echelon.label = label.into();
        echelon.filter = filter;
        Ok(())
    }

    /// Issues a [`SquadOrder`] through echelon slot `slot` (`0..4`), updating matching
    /// living friendly units and returning how many units received the order.
    pub fn issue_echelon_order(
        &mut self,
        slot: usize,
        order: SquadOrder,
    ) -> Result<usize, TacticalHotswapError> {
        let filter = self
            .echelons
            .get(slot)
            .ok_or(TacticalHotswapError::InvalidEchelonSlot(slot))?
            .filter;
        self.echelons[slot].active_order = order;
        Ok(self.apply_order_to_matching_units(filter, order))
    }

    /// Issues a [`SquadOrder`] directly to either [`EchelonFilter::AllUnits`] or a filtered
    /// [`EchelonFilter::UnitClass`], keeping matching command-ring echelons synchronized.
    pub fn issue_order(&mut self, filter: EchelonFilter, order: SquadOrder) -> usize {
        for echelon in &mut self.echelons {
            match filter {
                EchelonFilter::AllUnits => echelon.active_order = order,
                EchelonFilter::UnitClass(cls) => {
                    if echelon.filter == EchelonFilter::UnitClass(cls) {
                        echelon.active_order = order;
                    }
                }
            }
        }
        self.apply_order_to_matching_units(filter, order)
    }

    fn apply_order_to_matching_units(&mut self, filter: EchelonFilter, order: SquadOrder) -> usize {
        let mut updated = 0usize;
        for unit in self.units.values_mut() {
            if unit.faction == UnitFaction::Friendly && unit.alive && filter.matches(unit.class) {
                unit.active_order = order;
                updated += 1;
            }
        }
        updated
    }

    /// Applies `damage` to `unit_id`. If `unit_id` is currently possessed by the player and takes
    /// fatal damage, automatically hotswaps player consciousness to the nearest living friendly
    /// squadmate instead of instant game-over.
    pub fn apply_damage(
        &mut self,
        unit_id: EntityId,
        damage: f32,
    ) -> Result<DamageOutcome, TacticalHotswapError> {
        if !damage.is_finite() || damage < 0.0 {
            return Err(TacticalHotswapError::InvalidDamage(damage));
        }

        let (remaining_health, destroyed, pos) = {
            let unit = self
                .units
                .get_mut(&unit_id)
                .ok_or(TacticalHotswapError::UnknownUnit(unit_id))?;
            if unit.alive {
                unit.health = (unit.health - damage).max(0.0);
                if unit.health <= 0.0 {
                    unit.alive = false;
                    unit.control_mode = UnitControlMode::Destroyed;
                    unit.ai_desired_velocity = Vec3::ZERO;
                }
            }
            (unit.health, !unit.alive, unit.position)
        };

        let mut emergency_swapped_to = None;
        let mut squad_wiped = false;

        if destroyed && self.possessed_unit == Some(unit_id) {
            if self.config.auto_swap_on_fatal {
                if let Some(nearest_id) = self.find_nearest_living_friendly(unit_id, pos) {
                    let _ = self.hotswap_to_unit_from_pos(nearest_id, pos);
                    emergency_swapped_to = Some(nearest_id);
                } else {
                    self.possessed_unit = None;
                    squad_wiped = true;
                }
            } else {
                self.possessed_unit = None;
                squad_wiped = self.living_friendly_ids().is_empty();
            }
        }

        Ok(DamageOutcome {
            target_unit: unit_id,
            remaining_health,
            destroyed,
            emergency_swapped_to,
            squad_wiped,
        })
    }

    fn hotswap_to_unit_from_pos(&mut self, target_id: EntityId, from_pos: Vec3) -> bool {
        let Some(target_pos) = self
            .units
            .get(&target_id)
            .filter(|u| u.alive && u.faction == UnitFaction::Friendly)
            .map(|u| u.position)
        else {
            return false;
        };

        if let Some(target) = self.units.get_mut(&target_id) {
            target.control_mode = UnitControlMode::PlayerPossessed;
        }
        self.possessed_unit = Some(target_id);
        self.camera_warp
            .begin(from_pos, target_pos, self.config.camera_warp_duration_secs);
        true
    }

    fn find_nearest_living_friendly(&self, exclude_id: EntityId, origin: Vec3) -> Option<EntityId> {
        self.units
            .values()
            .filter(|u| u.id != exclude_id && u.alive && u.faction == UnitFaction::Friendly)
            .min_by(|a, b| {
                let da = (a.position - origin).length_squared();
                let db = (b.position - origin).length_squared();
                da.total_cmp(&db).then_with(|| a.id.cmp(&b.id))
            })
            .map(|u| u.id)
    }

    /// Returns deterministic ordered list of all living friendly unit IDs.
    pub fn living_friendly_ids(&self) -> Vec<EntityId> {
        self.units
            .values()
            .filter(|u| u.alive && u.faction == UnitFaction::Friendly)
            .map(|u| u.id)
            .collect()
    }

    /// Advances battlefield simulation by `dt_secs`:
    /// 1. Ticks weapon/ability cooldowns across all living units.
    /// 2. Enforces emergency auto-swap if the possessed unit died externally.
    /// 3. Computes AI steering from each autonomous unit's [`SquadOrder`].
    /// 4. Integrates positions while preserving player-possessed unit momentum verbatim.
    /// 5. Advances [`CameraWarpBlend`] (`0.0..=1.0`).
    pub fn step_tick(&mut self, dt_secs: f32) -> DirectorTickOutput {
        self.tick = self.tick.saturating_add(1);
        let dt = if dt_secs.is_finite() && dt_secs > 0.0 {
            dt_secs
        } else {
            0.0
        };

        // 1. Cooldown tick + normalize external health==0 death flags.
        for unit in self.units.values_mut() {
            if unit.health <= 0.0 || !unit.alive {
                unit.health = 0.0;
                unit.alive = false;
                unit.control_mode = UnitControlMode::Destroyed;
                unit.ai_desired_velocity = Vec3::ZERO;
                continue;
            }
            unit.weapon_cooldown_secs = (unit.weapon_cooldown_secs - dt).max(0.0);
            unit.ability_cooldown_secs = (unit.ability_cooldown_secs - dt).max(0.0);
        }

        // 2. Emergency auto-swap guard if possessed unit is destroyed.
        let mut emergency_swapped_to = None;
        let mut squad_wiped = false;
        if let Some(possessed_id) = self.possessed_unit {
            let dead_info = self
                .units
                .get(&possessed_id)
                .filter(|u| !u.alive)
                .map(|u| u.position);
            if let Some(dead_pos) = dead_info {
                if self.config.auto_swap_on_fatal {
                    if let Some(nearest) = self.find_nearest_living_friendly(possessed_id, dead_pos)
                    {
                        let _ = self.hotswap_to_unit_from_pos(nearest, dead_pos);
                        emergency_swapped_to = Some(nearest);
                    } else {
                        self.possessed_unit = None;
                        squad_wiped = true;
                    }
                } else {
                    self.possessed_unit = None;
                    squad_wiped = self.living_friendly_ids().is_empty();
                }
            }
        }

        // 3. Snapshot commander & target positions for deterministic AI order evaluation.
        let commander_pos = self
            .possessed_unit
            .and_then(|id| self.units.get(&id))
            .map(|u| u.position);
        let target_positions: BTreeMap<EntityId, (Vec3, bool)> = self
            .units
            .iter()
            .map(|(&id, u)| (id, (u.position, u.alive)))
            .collect();

        // 4. Steer AutonomousAi units without touching PlayerPossessed velocity/heading.
        let follow_dist = self.config.follow_distance_m.max(0.5);
        let follow_deadzone = self.config.follow_deadzone_m.max(0.1);
        let capture_radius = self.config.capture_zone_radius_m.max(0.5);
        let accel = self.config.ai_accel_mps2.max(1.0);
        let integrate_player = self.config.integrate_player_position;

        for unit in self.units.values_mut() {
            if !unit.alive {
                continue;
            }
            match unit.control_mode {
                UnitControlMode::PlayerPossessed => {
                    if integrate_player && dt > 0.0 {
                        unit.position += unit.velocity * dt;
                    }
                }
                UnitControlMode::AutonomousAi => {
                    let mut desired_vel = Vec3::ZERO;
                    let mut look_dir: Option<Vec3> = None;

                    match unit.active_order {
                        SquadOrder::FollowCommander => {
                            if let Some(cmd_pos) = commander_pos {
                                // Deterministic lateral escort slot around commander by EntityId.
                                let angle = ((unit.id.0 % 8) as f32) * std::f32::consts::FRAC_PI_4;
                                let escort_offset = Vec3::new(
                                    angle.cos() * follow_dist,
                                    0.0,
                                    angle.sin() * follow_dist,
                                );
                                let slot_pos = if unit.class.is_airborne() {
                                    Vec3::new(
                                        cmd_pos.x + escort_offset.x,
                                        unit.position.y.max(cmd_pos.y + 8.0),
                                        cmd_pos.z + escort_offset.z,
                                    )
                                } else {
                                    Vec3::new(
                                        cmd_pos.x + escort_offset.x,
                                        unit.position.y,
                                        cmd_pos.z + escort_offset.z,
                                    )
                                };
                                let delta = slot_pos - unit.position;
                                let dist = delta.length();
                                if dist > follow_deadzone {
                                    let dir = delta / dist;
                                    desired_vel = dir * unit.max_speed_mps;
                                    look_dir = Some(dir);
                                }
                            }
                        }
                        SquadOrder::AttackTarget(target_id) => {
                            if let Some(&(tpos, alive)) = target_positions.get(&target_id)
                                && alive
                            {
                                let delta = tpos - unit.position;
                                let dist = delta.length();
                                if dist > 1e-4 {
                                    let dir = delta / dist;
                                    look_dir = Some(dir);
                                    let standoff = (unit.engagement_range_m * 0.75).max(2.0);
                                    if dist > standoff {
                                        desired_vel = dir * unit.max_speed_mps;
                                    }
                                }
                            }
                        }
                        SquadOrder::CaptureOrGuardZone(zone_pos) => {
                            let goal = if unit.class.is_airborne() {
                                Vec3::new(
                                    zone_pos.x,
                                    unit.position.y.max(zone_pos.y + 8.0),
                                    zone_pos.z,
                                )
                            } else {
                                Vec3::new(zone_pos.x, unit.position.y, zone_pos.z)
                            };
                            let delta = goal - unit.position;
                            let dist = delta.length();
                            if dist > capture_radius {
                                let dir = delta / dist;
                                desired_vel = dir * unit.max_speed_mps;
                                look_dir = Some(dir);
                            }
                        }
                        SquadOrder::SentryHold => {
                            desired_vel = Vec3::ZERO;
                        }
                    }

                    unit.ai_desired_velocity = desired_vel;
                    if dt > 0.0 {
                        let max_dv = accel * dt;
                        let vel_diff = desired_vel - unit.velocity;
                        let diff_len = vel_diff.length();
                        if diff_len <= max_dv {
                            unit.velocity = desired_vel;
                        } else if diff_len > 1e-6 {
                            unit.velocity += (vel_diff / diff_len) * max_dv;
                        }
                        unit.position += unit.velocity * dt;
                    }
                    if let Some(dir) = look_dir
                        && dir.length_squared() > 1e-8
                    {
                        unit.heading = dir.normalize();
                    }
                }
                UnitControlMode::Destroyed => {}
            }
        }

        // 5. Advance camera warp blend toward live possessed unit position.
        if let Some(live_pos) = self
            .possessed_unit
            .and_then(|id| self.units.get(&id))
            .map(|u| u.position)
        {
            self.camera_warp.step(dt, live_pos);
        }

        DirectorTickOutput {
            tick: self.tick,
            possessed_unit: self.possessed_unit,
            camera_alpha: self.camera_warp.alpha,
            camera_position: self.camera_warp.current_position,
            emergency_swapped_to,
            squad_wiped,
        }
    }

    /// Exports tactical hotswap & camera warp tuning knobs as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.camera_warp_duration_secs"),
                intent: "Duration of smooth camera warp blend during consciousness hotswap"
                    .to_string(),
                unit: "s".to_string(),
                min: 0.05,
                max: 1.5,
                default_value: f64::from(self.config.camera_warp_duration_secs),
            },
            FeelSpecKnob {
                key: format!("{prefix}.follow_distance_m"),
                intent: "Escort ring distance around player commander for FollowCommander orders"
                    .to_string(),
                unit: "m".to_string(),
                min: 2.0,
                max: 30.0,
                default_value: f64::from(self.config.follow_distance_m),
            },
            FeelSpecKnob {
                key: format!("{prefix}.capture_zone_radius_m"),
                intent: "Hold radius around CaptureOrGuardZone tactical objectives".to_string(),
                unit: "m".to_string(),
                min: 1.0,
                max: 25.0,
                default_value: f64::from(self.config.capture_zone_radius_m),
            },
        ]
    }

    /// Captures a bit-exact rollback snapshot.
    pub fn snapshot(&self) -> UnitPossessionSnapshot {
        UnitPossessionSnapshot {
            tick: self.tick,
            possessed_unit: self.possessed_unit,
            units: self.units.clone(),
            echelons: self.echelons.clone(),
            camera_warp: self.camera_warp,
            config: self.config,
        }
    }

    /// Restores a bit-exact rollback snapshot.
    pub fn restore(&mut self, snap: UnitPossessionSnapshot) {
        self.tick = snap.tick;
        self.possessed_unit = snap.possessed_unit;
        self.units = snap.units;
        self.echelons = snap.echelons;
        self.camera_warp = snap.camera_warp;
        self.config = snap.config;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_momentum_loss_hotswap_and_camera_warp_blend() {
        let mut director = UnitPossessionDirector::default();

        let grunt = TacticalUnitState::new(
            EntityId(1),
            TacticalUnitClass::RifleGrunt,
            UnitFaction::Friendly,
            Vec3::new(0.0, 0.0, 0.0),
        )
        .with_kinematics(Vec3::new(3.0, 0.0, -4.0), Vec3::new(0.6, 0.0, -0.8))
        .with_cooldowns(1.25, 4.5);

        let jet_vel = Vec3::new(42.0, 3.0, -18.0);
        let jet_heading = jet_vel.normalize();
        let jet = TacticalUnitState::new(
            EntityId(2),
            TacticalUnitClass::FighterJet,
            UnitFaction::Friendly,
            Vec3::new(120.0, 45.0, -60.0),
        )
        .with_kinematics(jet_vel, jet_heading)
        .with_cooldowns(0.75, 2.5);

        director.spawn_unit(grunt);
        director.spawn_unit(jet);

        // Initial possession on RifleGrunt.
        director.hotswap_to_unit(EntityId(1)).unwrap();
        assert_eq!(
            director.unit(EntityId(1)).unwrap().control_mode,
            UnitControlMode::PlayerPossessed
        );

        // Hotswap mid-flight to FighterJet: zero momentum/heading/cooldown loss + AI return on grunt.
        let swap = director.hotswap_to_unit(EntityId(2)).unwrap();
        assert_eq!(swap.vacated_unit, Some(EntityId(1)));
        assert_eq!(swap.possessed_unit, EntityId(2));
        assert!(swap.camera_warp_started);
        assert_eq!(swap.camera_alpha, 0.0);

        let vac = director.unit(EntityId(1)).unwrap();
        assert_eq!(vac.control_mode, UnitControlMode::AutonomousAi);
        assert_eq!(vac.velocity, Vec3::new(3.0, 0.0, -4.0));
        assert!((vac.weapon_cooldown_secs - 1.25).abs() < 1e-6);
        assert!((vac.ability_cooldown_secs - 4.5).abs() < 1e-6);

        let possessed_jet = director.unit(EntityId(2)).unwrap();
        assert_eq!(possessed_jet.control_mode, UnitControlMode::PlayerPossessed);
        assert_eq!(possessed_jet.velocity, jet_vel);
        assert_eq!(possessed_jet.heading, jet_heading);
        assert!((possessed_jet.weapon_cooldown_secs - 0.75).abs() < 1e-6);
        assert!((possessed_jet.ability_cooldown_secs - 2.5).abs() < 1e-6);

        // Advance simulation and verify camera warp blends smoothly 0.0 -> 1.0 while jet keeps momentum.
        let out_mid = director.step_tick(0.175);
        assert!(out_mid.camera_alpha > 0.0 && out_mid.camera_alpha < 1.0);
        assert_eq!(director.unit(EntityId(2)).unwrap().velocity, jet_vel);

        let out_end = director.step_tick(0.25);
        assert_eq!(out_end.camera_alpha, 1.0);
        assert!(!director.camera_warp.active);

        // Reject unknown or hostile targets cleanly.
        director.spawn_unit(TacticalUnitState::new(
            EntityId(99),
            TacticalUnitClass::HeavyTank,
            UnitFaction::Hostile,
            Vec3::new(50.0, 0.0, 0.0),
        ));
        assert_eq!(
            director.hotswap_to_unit(EntityId(99)),
            Err(TacticalHotswapError::NotFriendlyUnit(EntityId(99)))
        );
        assert_eq!(
            director.hotswap_to_unit(EntityId(777)),
            Err(TacticalHotswapError::UnknownUnit(EntityId(777)))
        );
    }

    #[test]
    fn four_echelon_command_ring_all_and_filtered_class_orders() {
        let mut director = UnitPossessionDirector::default();
        let bridge_pos = Vec3::new(80.0, 0.0, 0.0);
        let boss_id = EntityId(900);

        director.spawn_unit(TacticalUnitState::new(
            EntityId(1),
            TacticalUnitClass::RifleGrunt,
            UnitFaction::Friendly,
            Vec3::ZERO,
        ));
        director.spawn_unit(TacticalUnitState::new(
            EntityId(2),
            TacticalUnitClass::BazookaVet,
            UnitFaction::Friendly,
            Vec3::new(2.0, 0.0, 0.0),
        ));
        director.spawn_unit(TacticalUnitState::new(
            EntityId(3),
            TacticalUnitClass::HeavyTank,
            UnitFaction::Friendly,
            Vec3::new(10.0, 0.0, 0.0),
        ));
        director.spawn_unit(TacticalUnitState::new(
            EntityId(4),
            TacticalUnitClass::GunshipHeli,
            UnitFaction::Friendly,
            Vec3::new(0.0, 15.0, 10.0),
        ));
        director.spawn_unit(TacticalUnitState::new(
            EntityId(5),
            TacticalUnitClass::Artillery,
            UnitFaction::Friendly,
            Vec3::new(-20.0, 0.0, 0.0),
        ));
        director.spawn_unit(TacticalUnitState::new(
            boss_id,
            TacticalUnitClass::HeavyTank,
            UnitFaction::Hostile,
            Vec3::new(150.0, 0.0, -40.0),
        ));

        director.hotswap_to_unit(EntityId(1)).unwrap();

        // Command ring: "Tanks hold bridge, Gunships focus boss" + Artillery SentryHold.
        assert_eq!(
            director
                .issue_echelon_order(1, SquadOrder::CaptureOrGuardZone(bridge_pos))
                .unwrap(),
            1
        );
        assert_eq!(
            director
                .issue_echelon_order(2, SquadOrder::AttackTarget(boss_id))
                .unwrap(),
            1
        );
        assert_eq!(
            director
                .issue_echelon_order(3, SquadOrder::SentryHold)
                .unwrap(),
            1
        );

        assert_eq!(
            director.unit(EntityId(3)).unwrap().active_order,
            SquadOrder::CaptureOrGuardZone(bridge_pos)
        );
        assert_eq!(
            director.unit(EntityId(4)).unwrap().active_order,
            SquadOrder::AttackTarget(boss_id)
        );
        assert_eq!(
            director.unit(EntityId(5)).unwrap().active_order,
            SquadOrder::SentryHold
        );
        // BazookaVet unaffected by tank/gunship/artillery class orders.
        assert_eq!(
            director.unit(EntityId(2)).unwrap().active_order,
            SquadOrder::FollowCommander
        );

        // Step simulation and verify class-filtered autonomous movement vectors.
        for _ in 0..5 {
            director.step_tick(0.1);
        }
        assert!(director.unit(EntityId(3)).unwrap().velocity.x > 0.1);
        assert!(director.unit(EntityId(4)).unwrap().velocity.x > 0.1);
        assert_eq!(
            director.unit(EntityId(5)).unwrap().ai_desired_velocity,
            Vec3::ZERO
        );

        // Issue AllUnits order via direct filter -> updates all 5 friendly units (not hostile boss).
        assert_eq!(
            director.issue_order(EchelonFilter::AllUnits, SquadOrder::SentryHold),
            5
        );
        assert_eq!(
            director.unit(EntityId(2)).unwrap().active_order,
            SquadOrder::SentryHold
        );
        assert_eq!(
            director.unit(boss_id).unwrap().active_order,
            SquadOrder::FollowCommander
        );
    }

    #[test]
    fn emergency_autoswap_on_fatal_damage_selects_nearest_living_squadmate() {
        let mut director = UnitPossessionDirector::default();

        director.spawn_unit(TacticalUnitState::new(
            EntityId(10),
            TacticalUnitClass::RifleGrunt,
            UnitFaction::Friendly,
            Vec3::new(0.0, 0.0, 0.0),
        ));
        director.spawn_unit(
            TacticalUnitState::new(
                EntityId(11),
                TacticalUnitClass::BazookaVet,
                UnitFaction::Friendly,
                Vec3::new(14.0, 0.0, 0.0),
            )
            .with_kinematics(Vec3::new(0.0, 0.0, -5.0), Vec3::NEG_Z),
        );
        director.spawn_unit(TacticalUnitState::new(
            EntityId(12),
            TacticalUnitClass::HeavyTank,
            UnitFaction::Friendly,
            Vec3::new(95.0, 0.0, 0.0),
        ));

        director.hotswap_to_unit(EntityId(10)).unwrap();

        // Fatal blow to possessed unit -> emergency hotswap to nearest living unit (11 at 14m, not 12 at 95m).
        let dmg1 = director.apply_damage(EntityId(10), 200.0).unwrap();
        assert!(dmg1.destroyed);
        assert_eq!(dmg1.emergency_swapped_to, Some(EntityId(11)));
        assert!(!dmg1.squad_wiped);
        assert_eq!(director.possessed_unit, Some(EntityId(11)));
        assert_eq!(
            director.unit(EntityId(11)).unwrap().velocity,
            Vec3::new(0.0, 0.0, -5.0)
        );
        assert_eq!(
            director.hotswap_to_unit(EntityId(10)),
            Err(TacticalHotswapError::UnitDestroyed(EntityId(10)))
        );

        // Fatal blow to 11 -> auto-swaps to remaining squadmate 12.
        let dmg2 = director.apply_damage(EntityId(11), 500.0).unwrap();
        assert_eq!(dmg2.emergency_swapped_to, Some(EntityId(12)));
        assert!(!dmg2.squad_wiped);
        assert_eq!(director.possessed_unit, Some(EntityId(12)));

        // Fatal blow to last unit 12 -> true squad wipe.
        let dmg3 = director.apply_damage(EntityId(12), 999.0).unwrap();
        assert!(dmg3.destroyed);
        assert_eq!(dmg3.emergency_swapped_to, None);
        assert!(dmg3.squad_wiped);
        assert_eq!(director.possessed_unit, None);
    }

    #[test]
    fn tactical_hotswap_feel_spec_knobs_and_rollback_snapshot_parity() {
        let mut director = UnitPossessionDirector::default();
        director.spawn_unit(TacticalUnitState::new(
            EntityId(1),
            TacticalUnitClass::GunshipHeli,
            UnitFaction::Friendly,
            Vec3::new(0.0, 20.0, 0.0),
        ));
        director.hotswap_to_unit(EntityId(1)).unwrap();

        let knobs = director.to_feel_spec_knobs("bw2");
        assert_eq!(knobs.len(), 3);
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "bw2.camera_warp_duration_secs")
        );

        let snap = director.snapshot();
        director.step_tick(0.1);
        director.issue_order(EchelonFilter::AllUnits, SquadOrder::SentryHold);
        assert_ne!(director.tick, snap.tick);

        director.restore(snap.clone());
        assert_eq!(director.snapshot(), snap);
    }
}
