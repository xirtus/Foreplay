// SPDX-License-Identifier: MPL-2.0
//! Headless, deterministic 120 Hz Hyper Advanced NPC & Society ECS systems (`foreplay-sim`).
//!
//! Implements five deterministic, rollback-ready gameplay simulation domains with zero
//! rendering, zero `unsafe`, zero `todo!()`, `serde` round-trip support, and canonical
//! FNV-1a 64-bit `SimHasher` state digests:
//!
//! 1. **Reputation**: [`ReputationTier`], [`ReputationLedger`], [`ReputationTierChanged`],
//!    vendor price multipliers in basis points (`12,000` bps unfriendly down to `8,500` bps
//!    exalted), bounty & crime flags, and deterministic decay toward neutral after cooldown.
//! 2. **Enhanced NPC Perception**: [`StealthProfile`], [`SuspicionMeter`],
//!    [`EnhancedPerceptionAgent`], foveal vs. peripheral FOV cones, lighting/weather/crouch/
//!    weapon-drawn attenuation on the canonical 8 Hz (15-tick @ 120 Hz) cadence, and
//!    [`share_squad_alert`] propagation within earshot.
//! 3. **Stealing & Theft Reactions**: [`StolenMarker`], [`OwnedItemTag`], [`TheftSeverity`],
//!    [`TheftIncident`], [`TheftReaction`], [`CrimeWitnessed`], [`evaluate_theft_attempt`],
//!    lawful-vendor resale blocking, bounty/reputation penalties, and surrender/fine clearing.
//! 4. **Routine-Driven NPC Framework**: [`NpcRoutineAgent`] bridging
//!    `foreplay_ai::living_routines` (`RoutineSchedule`, `Chronotype`,
//!    `OrthogonalChannelArbiter`, `SmartObjectAffordanceRegistry`) with an interrupt/resume
//!    stack (`Combat | TheftWitness | Dialogue | WeatherShelter`), hour-of-day scheduling,
//!    and deadlock-free smart-object lease expiry via [`step_npc_routines_system`].
//! 5. **Companion System**: [`CompanionOrder`], [`CompanionRosterEntry`], [`CompanionRoster`],
//!    and [`CompanionController`] bridging `foreplay_ai::companion` formation slots, leash
//!    catch-up, 24-slot [`SimInventory`] companion pack, 120 Hz downed-leader revive progress,
//!    and recruit/dismiss lifecycle.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::{Component, Local, Query, Res, ResMut, Resource, World};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use foreplay_ai::blackboard::EntityId;
use foreplay_ai::companion::{
    CompanionCommand, CompanionController as AiCompanionController, CompanionEnvironmentSample,
    CompanionStance, CompanionTickOutput, LeaderState, SquadFormation,
};
use foreplay_ai::living_routines::{
    ActionChannel, ChannelCandidate, Chronotype, OrthogonalChannelArbiter, RoutineSchedule, Season,
    SmartObjectAffordanceRegistry, SmartObjectReservation, WorldClock, normalize_hour,
};

use crate::SimError;
use crate::clock::SimClock;
use crate::digest::SimHasher;
use crate::events::SimEventQueue;
use crate::finite_math::{
    clamp_finite_f32, finite_nonneg_f32, is_finite_vec3_f32, normalize3_safe, sanitize_f32,
};
use crate::ids::{ItemId, StableSimId};
use crate::inventory::{SimInventory, SimItemCatalog};
use crate::social_economy::{
    AffiliationStanding, AlertnessTier, BASIS_POINTS_DENOM, FactionId, FactionMatrix,
    PERCEPTION_CADENCE_TICKS, PerceivedTargetMemory, PerceptionEvent, PerceptionMemory, Wallet,
};

/// Minimum clamped reputation score per `(actor, faction)`.
pub const MIN_REPUTATION_SCORE: i32 = -1_000;

/// Maximum clamped reputation score per `(actor, faction)`.
pub const MAX_REPUTATION_SCORE: i32 = 1_000;

/// Default 24-slot capacity for a companion's pack [`SimInventory`].
pub const COMPANION_PACK_SLOTS: usize = 24;

/// Default carrying weight capacity (kg) for a companion's pack [`SimInventory`].
pub const DEFAULT_COMPANION_PACK_WEIGHT: f64 = 250.0;

// ============================================================================
// Errors
// ============================================================================

/// Deterministic error type returned by `npc_society` operations.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum NpcSocietyError {
    #[error("companion {0:?} is already recruited")]
    CompanionAlreadyRecruited(StableSimId),
    #[error("companion {0:?} is not recruited")]
    CompanionNotRecruited(StableSimId),
    #[error("unknown companion {0:?} in roster")]
    UnknownCompanion(StableSimId),
    #[error("theft incident {0} is already resolved")]
    IncidentAlreadyResolved(u64),
    #[error("insufficient funds to pay bounty {needed} (have {available})")]
    InsufficientFundsForBounty { needed: u64, available: u64 },
    #[error("stolen item {0:?} cannot be sold to a lawful vendor")]
    StolenItemRefusedByVendor(ItemId),
    #[error("inventory error: {0}")]
    Inventory(#[from] SimError),
}

// ============================================================================
// 1. Reputation System
// ============================================================================

/// Seven-tier reputation standing between an actor and a faction.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ReputationTier {
    Hated,
    Hostile,
    Unfriendly,
    #[default]
    Neutral,
    Friendly,
    Honored,
    Exalted,
}

impl ReputationTier {
    /// Classifies an `i32` reputation score into its discrete [`ReputationTier`].
    #[must_use]
    pub const fn from_score(score: i32) -> Self {
        if score <= -600 {
            Self::Hated
        } else if score <= -300 {
            Self::Hostile
        } else if score <= -100 {
            Self::Unfriendly
        } else if score < 100 {
            Self::Neutral
        } else if score < 300 {
            Self::Friendly
        } else if score < 600 {
            Self::Honored
        } else {
            Self::Exalted
        }
    }

    /// Numeric ordinal rank (`0..=6`) from `Hated` (`0`) to `Exalted` (`6`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Hated => 0,
            Self::Hostile => 1,
            Self::Unfriendly => 2,
            Self::Neutral => 3,
            Self::Friendly => 4,
            Self::Honored => 5,
            Self::Exalted => 6,
        }
    }

    /// Returns the vendor buy-price multiplier in basis points (`10_000` bps = `100%`).
    ///
    /// Scales from `12,000` bps (`Unfriendly`) down to `8,500` bps (`Exalted`), with
    /// steeper surcharges for `Hostile` (`13,500`) and `Hated` (`15,000`).
    #[must_use]
    pub const fn vendor_price_multiplier_bps(self) -> u64 {
        match self {
            Self::Hated => 15_000,
            Self::Hostile => 13_500,
            Self::Unfriendly => 12_000,
            Self::Neutral => 10_000,
            Self::Friendly => 9_500,
            Self::Honored => 9_000,
            Self::Exalted => 8_500,
        }
    }
}

/// Applies a [`ReputationTier`] vendor price multiplier (in bps) to `base_price` using
/// deterministic integer arithmetic (rounding up to at least `1` when `base_price > 0`).
#[must_use]
pub fn apply_reputation_price_bps(base_price: u64, tier: ReputationTier) -> u64 {
    if base_price == 0 {
        return 0;
    }
    let bps = tier.vendor_price_multiplier_bps();
    let scaled = base_price.saturating_mul(bps);
    scaled.div_ceil(BASIS_POINTS_DENOM).max(1)
}

/// Per-`(actor, faction)` reputation score, bounty, crime flag, and decay state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReputationRecord {
    pub score: i32,
    pub bounty: u64,
    pub crime_flag: bool,
    pub decay_cooldown_ticks: u64,
    pub decay_accumulator_ticks: u64,
}

impl ReputationRecord {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_i32(self.score);
        hasher.write_u64(self.bounty);
        hasher.write_bool(self.crime_flag);
        hasher.write_u64(self.decay_cooldown_ticks);
        hasher.write_u64(self.decay_accumulator_ticks);
    }
}

/// Event emitted whenever an `(actor, faction)` reputation crosses a [`ReputationTier`] boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReputationTierChanged {
    pub actor: StableSimId,
    pub faction: FactionId,
    pub previous_tier: ReputationTier,
    pub new_tier: ReputationTier,
    pub new_score: i32,
    pub tick: u64,
}

/// Deterministic ledger storing per-`(actor, faction)` reputation, bounties, and decay config.
#[derive(Resource, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReputationLedger {
    /// Ticks after an adjustment before passive decay toward neutral begins.
    pub default_decay_cooldown_ticks: u64,
    /// Ticks per `decay_step_amount` drift toward `0` once cooldown expires.
    pub decay_interval_ticks: u64,
    /// Magnitude moved toward `0` every `decay_interval_ticks`.
    pub decay_step_amount: i32,
    #[serde(with = "rep_entries_serde")]
    entries: BTreeMap<(StableSimId, FactionId), ReputationRecord>,
}

mod rep_entries_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<(StableSimId, FactionId), ReputationRecord>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let pairs: Vec<((StableSimId, FactionId), &ReputationRecord)> =
            map.iter().map(|(&k, v)| (k, v)).collect();
        pairs.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<(StableSimId, FactionId), ReputationRecord>, D::Error> {
        let pairs: Vec<((StableSimId, FactionId), ReputationRecord)> =
            Vec::deserialize(deserializer)?;
        Ok(pairs.into_iter().collect())
    }
}

impl Default for ReputationLedger {
    fn default() -> Self {
        Self {
            // 10 seconds cooldown @ 120 Hz, then 1 point per 1 second (120 ticks) toward neutral.
            default_decay_cooldown_ticks: 1_200,
            decay_interval_ticks: 120,
            decay_step_amount: 1,
            entries: BTreeMap::new(),
        }
    }
}

impl ReputationLedger {
    /// Creates a new [`ReputationLedger`] with default 120 Hz decay parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a ledger with custom cooldown, interval, and step decay parameters.
    #[must_use]
    pub fn with_decay_config(
        default_decay_cooldown_ticks: u64,
        decay_interval_ticks: u64,
        decay_step_amount: i32,
    ) -> Self {
        Self {
            default_decay_cooldown_ticks,
            decay_interval_ticks: decay_interval_ticks.max(1),
            decay_step_amount: decay_step_amount.max(0),
            entries: BTreeMap::new(),
        }
    }

    /// Returns the raw reputation score for `(actor, faction)` (defaults to `0`).
    #[must_use]
    pub fn score(&self, actor: StableSimId, faction: FactionId) -> i32 {
        self.entries.get(&(actor, faction)).map_or(0, |r| r.score)
    }

    /// Returns the full [`ReputationRecord`] for `(actor, faction)` if present.
    #[must_use]
    pub fn record(&self, actor: StableSimId, faction: FactionId) -> Option<&ReputationRecord> {
        self.entries.get(&(actor, faction))
    }

    /// Returns the discrete [`ReputationTier`] for `(actor, faction)`.
    #[must_use]
    pub fn tier(&self, actor: StableSimId, faction: FactionId) -> ReputationTier {
        ReputationTier::from_score(self.score(actor, faction))
    }

    /// Returns the vendor price multiplier in basis points for `(actor, faction)`.
    #[must_use]
    pub fn vendor_price_multiplier_bps(&self, actor: StableSimId, faction: FactionId) -> u64 {
        self.tier(actor, faction).vendor_price_multiplier_bps()
    }

    /// Returns the active gold bounty owed by `actor` to `faction`.
    #[must_use]
    pub fn bounty(&self, actor: StableSimId, faction: FactionId) -> u64 {
        self.entries.get(&(actor, faction)).map_or(0, |r| r.bounty)
    }

    /// Returns `true` if `actor` currently carries an active crime flag with `faction`.
    #[must_use]
    pub fn has_crime_flag(&self, actor: StableSimId, faction: FactionId) -> bool {
        self.entries
            .get(&(actor, faction))
            .is_some_and(|r| r.crime_flag)
    }

    /// Adjusts reputation for `(actor, faction)` by `delta`, clamped to
    /// `[MIN_REPUTATION_SCORE, MAX_REPUTATION_SCORE]`.
    ///
    /// Resets the decay cooldown and returns [`Some(ReputationTierChanged)`] if the
    /// standing tier transitioned.
    pub fn adjust_reputation(
        &mut self,
        actor: StableSimId,
        faction: FactionId,
        delta: i32,
        tick: u64,
    ) -> Option<ReputationTierChanged> {
        let entry = self.entries.entry((actor, faction)).or_default();
        let previous_tier = ReputationTier::from_score(entry.score);
        let new_score = entry
            .score
            .saturating_add(delta)
            .clamp(MIN_REPUTATION_SCORE, MAX_REPUTATION_SCORE);
        entry.score = new_score;
        entry.decay_cooldown_ticks = self.default_decay_cooldown_ticks;
        entry.decay_accumulator_ticks = 0;
        let new_tier = ReputationTier::from_score(new_score);

        if new_tier != previous_tier {
            Some(ReputationTierChanged {
                actor,
                faction,
                previous_tier,
                new_tier,
                new_score,
                tick,
            })
        } else {
            None
        }
    }

    /// Sets reputation score directly (clamped) and emits [`ReputationTierChanged`] on tier change.
    pub fn set_reputation(
        &mut self,
        actor: StableSimId,
        faction: FactionId,
        score: i32,
        tick: u64,
    ) -> Option<ReputationTierChanged> {
        let current = self.score(actor, faction);
        let clamped = score.clamp(MIN_REPUTATION_SCORE, MAX_REPUTATION_SCORE);
        self.adjust_reputation(actor, faction, clamped.saturating_sub(current), tick)
    }

    /// Adds a bounty amount for `(actor, faction)` and optionally raises the crime flag.
    pub fn add_bounty(
        &mut self,
        actor: StableSimId,
        faction: FactionId,
        amount: u64,
        set_crime_flag: bool,
    ) {
        let entry = self.entries.entry((actor, faction)).or_default();
        entry.bounty = entry.bounty.saturating_add(amount);
        if set_crime_flag {
            entry.crime_flag = true;
        }
        entry.decay_cooldown_ticks = self.default_decay_cooldown_ticks;
    }

    /// Clears the active bounty and crime flag for `(actor, faction)`, returning the cleared bounty.
    pub fn clear_bounty(&mut self, actor: StableSimId, faction: FactionId) -> u64 {
        if let Some(entry) = self.entries.get_mut(&(actor, faction)) {
            let cleared = entry.bounty;
            entry.bounty = 0;
            entry.crime_flag = false;
            cleared
        } else {
            0
        }
    }

    /// Advances deterministic decay toward `0` (neutral) by `elapsed_ticks`, respecting
    /// per-entry cooldowns and emitting [`ReputationTierChanged`] events when tiers cross.
    pub fn step_decay(&mut self, elapsed_ticks: u64, tick: u64) -> Vec<ReputationTierChanged> {
        if elapsed_ticks == 0 || self.decay_interval_ticks == 0 || self.decay_step_amount <= 0 {
            return Vec::new();
        }
        let mut events = Vec::new();
        let interval = self.decay_interval_ticks;
        let step = self.decay_step_amount;

        for (&(actor, faction), entry) in &mut self.entries {
            let mut remaining = elapsed_ticks;
            if entry.decay_cooldown_ticks > 0 {
                let absorbed = remaining.min(entry.decay_cooldown_ticks);
                entry.decay_cooldown_ticks -= absorbed;
                remaining -= absorbed;
            }
            if remaining == 0 || entry.score == 0 {
                continue;
            }

            entry.decay_accumulator_ticks = entry.decay_accumulator_ticks.saturating_add(remaining);
            let steps = entry.decay_accumulator_ticks / interval;
            entry.decay_accumulator_ticks %= interval;
            if steps == 0 {
                continue;
            }

            let total_drift = i32::try_from(steps.saturating_mul(step as u64)).unwrap_or(i32::MAX);
            let previous_tier = ReputationTier::from_score(entry.score);
            if entry.score > 0 {
                entry.score = entry.score.saturating_sub(total_drift).max(0);
            } else {
                entry.score = entry.score.saturating_add(total_drift).min(0);
            }
            let new_tier = ReputationTier::from_score(entry.score);

            if new_tier != previous_tier {
                events.push(ReputationTierChanged {
                    actor,
                    faction,
                    previous_tier,
                    new_tier,
                    new_score: entry.score,
                    tick,
                });
            }
        }

        events
    }

    /// Feeds canonical reputation ledger state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.default_decay_cooldown_ticks);
        hasher.write_u64(self.decay_interval_ticks);
        hasher.write_i32(self.decay_step_amount);
        hasher.write_u32(self.entries.len() as u32);
        for (&(actor, faction), rec) in &self.entries {
            hasher.write_u64(actor.0);
            hasher.write_u32(faction.0);
            rec.hash_into(hasher);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this reputation ledger.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Bevy ECS 120 Hz system stepping reputation cooldowns and neutral decay.
pub fn step_reputation_decay_system(
    clock: Res<SimClock>,
    mut ledger: ResMut<ReputationLedger>,
    mut events: ResMut<SimEventQueue<ReputationTierChanged>>,
) {
    for ev in ledger.step_decay(1, clock.tick) {
        events.push(ev);
    }
}

// ============================================================================
// 2. Enhanced NPC Perception (Stealth, Weather, Weapon-Drawn, Squad Sharing)
// ============================================================================

/// Target stealth & environmental signature evaluated by [`EnhancedPerceptionAgent`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StealthProfile {
    /// `true` when the actor is crouched (lowers visual silhouette & footstep noise).
    pub crouching: bool,
    /// Ambient illumination in `[0.0, 1.0]` (`0.0` pitch dark, `1.0` full daylight).
    pub light_level: f32,
    /// Weather visibility multiplier (`1.0` clear, `< 1.0` fog/rain/blizzard).
    pub weather_visibility_mult: f32,
    /// Ambient acoustic noise floor from weather (`0.0` calm, `> 0.0` storm/wind masking).
    pub weather_noise_floor: f32,
    /// `true` when the actor has a weapon drawn (increases visual conspicuity & threat).
    pub weapon_drawn: bool,
    /// Ground movement speed in meters per second.
    pub speed_mps: f32,
}

impl Default for StealthProfile {
    fn default() -> Self {
        Self {
            crouching: false,
            light_level: 1.0,
            weather_visibility_mult: 1.0,
            weather_noise_floor: 0.0,
            weapon_drawn: false,
            speed_mps: 0.0,
        }
    }
}

impl StealthProfile {
    /// Computes normalized visual conspicuity multiplier combining light, weather, posture,
    /// weapon state, and motion.
    #[must_use]
    pub fn visual_conspicuity(&self) -> f32 {
        let light = clamp_finite_f32(self.light_level, 0.05, 1.0, 0.05);
        let weather = clamp_finite_f32(self.weather_visibility_mult, 0.1, 1.5, 1.0);
        let posture = if self.crouching { 0.50 } else { 1.0 };
        let weapon = if self.weapon_drawn { 1.35 } else { 1.0 };
        let speed = finite_nonneg_f32(self.speed_mps);
        let motion = 1.0 + (speed * 0.05).min(0.40);
        sanitize_f32(light * weather * posture * weapon * motion, 0.05)
    }

    /// Computes net acoustic signature above `weather_noise_floor`.
    #[must_use]
    pub fn acoustic_signature(&self) -> f32 {
        let speed = finite_nonneg_f32(self.speed_mps);
        let base_noise = clamp_finite_f32(speed / 5.0, 0.0, 1.5, 0.0);
        let crouch_mult = if self.crouching { 0.40 } else { 1.0 };
        let weapon_bonus = if self.weapon_drawn { 0.10 } else { 0.0 };
        let raw_noise = base_noise * crouch_mult + weapon_bonus;
        let floor = finite_nonneg_f32(self.weather_noise_floor);
        finite_nonneg_f32(raw_noise - floor)
    }
}

/// Per-target suspicion accumulator driving [`AlertnessTier`] escalation.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SuspicionMeter {
    pub level: f32,
    pub alertness: AlertnessTier,
    pub peak_level: f32,
    pub last_updated_tick: u64,
}

impl SuspicionMeter {
    /// Adds finite `delta` (clamped to `[0.0, 100.0]`) and updates `alertness` using `config`.
    pub fn apply_delta(&mut self, delta: f32, tick: u64, config: &EnhancedPerceptionConfig) {
        self.level = clamp_finite_f32(self.level, 0.0, 100.0, 0.0);
        self.peak_level = clamp_finite_f32(self.peak_level, 0.0, 100.0, self.level);
        if delta.is_finite() {
            let next = self.level + delta;
            self.level = if next.is_infinite() {
                if next.is_sign_positive() { 100.0 } else { 0.0 }
            } else {
                clamp_finite_f32(next, 0.0, 100.0, self.level)
            };
        }
        if self.level > self.peak_level {
            self.peak_level = self.level;
        }
        self.alertness = config.classify_alertness(self.level);
        self.last_updated_tick = tick;
    }

    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_f32(self.level);
        hasher.write_u8(alertness_tag(self.alertness));
        hasher.write_f32(self.peak_level);
        hasher.write_u64(self.last_updated_tick);
    }
}

/// Last known position and suspicion snapshot for a perceived or squad-shared target.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LastKnownTarget {
    pub target: StableSimId,
    pub position: [f32; 3],
    pub suspicion: f32,
    pub alertness: AlertnessTier,
    pub observed_tick: u64,
    pub shared_from: Option<StableSimId>,
    pub weapon_drawn_observed: bool,
}

impl LastKnownTarget {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.target.0);
        for c in self.position {
            hasher.write_f32(c);
        }
        hasher.write_f32(self.suspicion);
        hasher.write_u8(alertness_tag(self.alertness));
        hasher.write_u64(self.observed_tick);
        hasher.write_bool(self.shared_from.is_some());
        if let Some(src) = self.shared_from {
            hasher.write_u64(src.0);
        }
        hasher.write_bool(self.weapon_drawn_observed);
    }
}

/// Sensory configuration for [`EnhancedPerceptionAgent`] with foveal vs. peripheral cones.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnhancedPerceptionConfig {
    /// Maximum foveal (central focus) sight distance in meters.
    pub foveal_range: f32,
    /// Cosine of foveal half-angle (`0.866` ≈ 30° half-angle / 60° central cone).
    pub foveal_half_angle_cos: f32,
    /// Maximum peripheral sight distance in meters.
    pub peripheral_range: f32,
    /// Cosine of peripheral half-angle (`0.2588` ≈ 75° half-angle / 150° total cone).
    pub peripheral_half_angle_cos: f32,
    /// Base suspicion gained per 8 Hz step in foveal sight before environmental attenuation.
    pub foveal_gain_per_step: f32,
    /// Base suspicion gained per 8 Hz step in peripheral sight before environmental attenuation.
    pub peripheral_gain_per_step: f32,
    /// Maximum acoustic detection range in meters.
    pub hearing_range: f32,
    /// Suspicion scale applied to net acoustic signature over distance.
    pub hearing_gain_scale: f32,
    /// Suspicion decay per unsensed 8 Hz step.
    pub decay_per_step: f32,
    /// Maximum distance (meters) over which an alerted NPC propagates squad alerts.
    pub squad_earshot_range: f32,
    /// Suspicion threshold for [`AlertnessTier::Suspicious`].
    pub suspicious_threshold: f32,
    /// Suspicion threshold for [`AlertnessTier::Alerted`].
    pub alerted_threshold: f32,
    /// Suspicion threshold for [`AlertnessTier::Combat`].
    pub combat_threshold: f32,
    /// Number of unsensed 8 Hz steps at zero suspicion before forgetting target memory.
    pub memory_expiry_steps: u32,
}

impl Default for EnhancedPerceptionConfig {
    fn default() -> Self {
        Self {
            foveal_range: 25.0,
            foveal_half_angle_cos: 0.866_025_4, // 30° half-angle
            peripheral_range: 16.0,
            peripheral_half_angle_cos: 0.258_819, // 75° half-angle
            foveal_gain_per_step: 45.0,
            peripheral_gain_per_step: 18.0,
            hearing_range: 18.0,
            hearing_gain_scale: 35.0,
            decay_per_step: 12.0,
            squad_earshot_range: 20.0,
            suspicious_threshold: 25.0,
            alerted_threshold: 60.0,
            combat_threshold: 95.0,
            memory_expiry_steps: 4,
        }
    }
}

impl EnhancedPerceptionConfig {
    /// Classifies suspicion level `[0.0, 100.0]` into [`AlertnessTier`].
    #[must_use]
    pub fn classify_alertness(&self, suspicion: f32) -> AlertnessTier {
        if suspicion >= self.combat_threshold {
            AlertnessTier::Combat
        } else if suspicion >= self.alerted_threshold {
            AlertnessTier::Alerted
        } else if suspicion >= self.suspicious_threshold {
            AlertnessTier::Suspicious
        } else {
            AlertnessTier::Unaware
        }
    }

    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_f32(self.foveal_range);
        hasher.write_f32(self.foveal_half_angle_cos);
        hasher.write_f32(self.peripheral_range);
        hasher.write_f32(self.peripheral_half_angle_cos);
        hasher.write_f32(self.foveal_gain_per_step);
        hasher.write_f32(self.peripheral_gain_per_step);
        hasher.write_f32(self.hearing_range);
        hasher.write_f32(self.hearing_gain_scale);
        hasher.write_f32(self.decay_per_step);
        hasher.write_f32(self.squad_earshot_range);
        hasher.write_f32(self.suspicious_threshold);
        hasher.write_f32(self.alerted_threshold);
        hasher.write_f32(self.combat_threshold);
        hasher.write_u32(self.memory_expiry_steps);
    }
}

/// Sensory stimulus queued for [`EnhancedPerceptionAgent`] on the next 8 Hz boundary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnhancedPerceptionStimulus {
    pub target: StableSimId,
    pub target_faction: FactionId,
    pub position: [f32; 3],
    pub occluded: bool,
    pub stealth: StealthProfile,
    /// Forces evaluation even for neutral factions (e.g., trespassing or weapon drawn in town).
    pub force_suspicious: bool,
}

/// Event emitted when an alerted NPC propagates [`LastKnownTarget`] to an allied squadmate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SquadAlertShared {
    pub sender: StableSimId,
    pub recipient: StableSimId,
    pub target: StableSimId,
    pub last_known_pos: [f32; 3],
    pub shared_suspicion: f32,
    pub tick: u64,
}

/// Enhanced perception component extending [`PerceptionMemory`] on the canonical 8 Hz cadence
/// with foveal vs. peripheral cones, stealth/weather/weapon attenuation, and squad sharing.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnhancedPerceptionAgent {
    pub memory: PerceptionMemory,
    pub config: EnhancedPerceptionConfig,
    pub squad_id: u32,
    pub suspicion_by_target: BTreeMap<StableSimId, SuspicionMeter>,
    pub last_known_targets: BTreeMap<StableSimId, LastKnownTarget>,
    pub pending_enhanced_stimuli: Vec<EnhancedPerceptionStimulus>,
    unsensed_steps: BTreeMap<StableSimId, u32>,
}

impl EnhancedPerceptionAgent {
    /// Creates a new [`EnhancedPerceptionAgent`] at `observer_pos` facing `observer_forward`.
    #[must_use]
    pub fn new(
        observer_pos: [f32; 3],
        observer_forward: [f32; 3],
        faction: FactionId,
        squad_id: u32,
    ) -> Self {
        Self {
            memory: PerceptionMemory::new(observer_pos, observer_forward, faction),
            config: EnhancedPerceptionConfig::default(),
            squad_id,
            suspicion_by_target: BTreeMap::new(),
            last_known_targets: BTreeMap::new(),
            pending_enhanced_stimuli: Vec::new(),
            unsensed_steps: BTreeMap::new(),
        }
    }

    /// Queues an enhanced stimulus to be evaluated on the next 8 Hz (15-tick) boundary.
    pub fn push_stimulus(&mut self, stimulus: EnhancedPerceptionStimulus) {
        self.pending_enhanced_stimuli.push(stimulus);
    }

    /// Evaluates instantaneous visual & acoustic detectability of a point stimulus with
    /// `stealth` attenuation, returning `(suspicion_gain, visible_now)`.
    #[must_use]
    pub fn sample_target_detectability(
        &self,
        target_pos: [f32; 3],
        stealth: &StealthProfile,
        occluded: bool,
    ) -> (f32, bool) {
        if !is_finite_vec3_f32(target_pos) || !is_finite_vec3_f32(self.memory.observer_pos) {
            return (0.0, false);
        }
        let forward = normalize3(self.memory.observer_forward);
        let delta = sub3(target_pos, self.memory.observer_pos);
        let dist = len3(delta);
        if !dist.is_finite() {
            return (0.0, false);
        }
        let weather_vis = clamp_finite_f32(stealth.weather_visibility_mult, 0.1, 1.5, 1.0);
        let conspicuity = stealth.visual_conspicuity();

        let eff_foveal = finite_nonneg_f32(self.config.foveal_range) * weather_vis;
        let eff_peripheral = finite_nonneg_f32(self.config.peripheral_range) * weather_vis;
        let foveal_gain = finite_nonneg_f32(self.config.foveal_gain_per_step);
        let peripheral_gain = finite_nonneg_f32(self.config.peripheral_gain_per_step);

        let mut visual_gain = 0.0_f32;
        let mut visible = false;

        if !occluded {
            if dist <= f32::EPSILON {
                visual_gain = foveal_gain * conspicuity;
                visible = true;
            } else {
                let dir = [delta[0] / dist, delta[1] / dist, delta[2] / dist];
                let cos_angle = dot3(dir, forward);
                if dist <= eff_foveal && cos_angle >= self.config.foveal_half_angle_cos {
                    let range_att =
                        clamp_finite_f32(1.0 - 0.5 * (dist / eff_foveal.max(1e-3)), 0.2, 1.0, 0.2);
                    visual_gain = foveal_gain * conspicuity * range_att;
                    visible = true;
                } else if dist <= eff_peripheral
                    && cos_angle >= self.config.peripheral_half_angle_cos
                {
                    let range_att = clamp_finite_f32(
                        1.0 - 0.5 * (dist / eff_peripheral.max(1e-3)),
                        0.2,
                        1.0,
                        0.2,
                    );
                    visual_gain = peripheral_gain * conspicuity * range_att;
                    visible = true;
                }
            }
        }

        let acoustic_sig = stealth.acoustic_signature();
        let hearing_range = finite_nonneg_f32(self.config.hearing_range);
        let hearing_scale = finite_nonneg_f32(self.config.hearing_gain_scale);
        let sound_gain = if acoustic_sig > 0.0 && hearing_range > 0.0 && dist <= hearing_range {
            let dist_att = clamp_finite_f32(1.0 - dist / hearing_range, 0.0, 1.0, 0.0);
            acoustic_sig * hearing_scale * dist_att
        } else {
            0.0
        };

        (finite_nonneg_f32(visual_gain + sound_gain), visible)
    }

    /// Evaluates whether this NPC detects a crime at `attempt_pos` given the perpetrator's
    /// [`StealthProfile`] and line-of-sight `occluded` flag.
    #[must_use]
    pub fn can_witness_crime(
        &self,
        attempt_pos: [f32; 3],
        stealth: &StealthProfile,
        occluded: bool,
    ) -> bool {
        let (gain, visible) = self.sample_target_detectability(attempt_pos, stealth, occluded);
        (visible && gain >= 5.0) || gain >= 10.0
    }

    /// Evaluates pending enhanced stimuli strictly on the canonical **8 Hz (15-tick @ 120 Hz)**
    /// cadence, updating [`SuspicionMeter`]s, [`LastKnownTarget`]s, and [`PerceptionMemory`].
    pub fn step_8hz(
        &mut self,
        tick: u64,
        observer_id: StableSimId,
        factions: &FactionMatrix,
    ) -> Vec<PerceptionEvent> {
        let mut events = Vec::new();
        let mut scratch = Step8HzScratch::default();
        self.step_8hz_with_scratch(tick, observer_id, factions, &mut scratch, |ev| {
            events.push(ev);
        });
        events
    }

    fn step_8hz_with_scratch(
        &mut self,
        tick: u64,
        observer_id: StableSimId,
        factions: &FactionMatrix,
        scratch: &mut Step8HzScratch,
        mut emit: impl FnMut(PerceptionEvent),
    ) {
        if tick == 0 || !tick.is_multiple_of(PERCEPTION_CADENCE_TICKS) {
            return;
        }

        self.memory.last_eval_tick = tick;
        for entry in self.memory.targets.values_mut() {
            entry.visible_now = false;
        }

        if self.pending_enhanced_stimuli.is_empty() && self.suspicion_by_target.is_empty() {
            let (previous, current) = self.refresh_alertness_summary_quiet();
            if current != previous {
                emit(PerceptionEvent::AlertnessChanged {
                    observer: observer_id,
                    previous,
                    current,
                    primary_target: self.memory.primary_target,
                    tick,
                });
            }
            return;
        }

        let mut stimuli = std::mem::take(&mut self.pending_enhanced_stimuli);
        scratch.sensed_this_step.clear();
        for stim in stimuli.drain(..) {
            let hostile = factions.is_hostile(self.memory.faction, stim.target_faction);
            if !hostile && !stim.force_suspicious && !stim.stealth.weapon_drawn {
                continue;
            }
            let (gain, visible) =
                self.sample_target_detectability(stim.position, &stim.stealth, stim.occluded);
            if gain <= 0.0 {
                continue;
            }
            if !scratch.sensed_this_step.contains(&stim.target) {
                scratch.sensed_this_step.push(stim.target);
            }
            let meter = self.suspicion_by_target.entry(stim.target).or_default();
            meter.apply_delta(gain, tick, &self.config);
            self.unsensed_steps.insert(stim.target, 0);

            self.last_known_targets.insert(
                stim.target,
                LastKnownTarget {
                    target: stim.target,
                    position: stim.position,
                    suspicion: meter.level,
                    alertness: meter.alertness,
                    observed_tick: tick,
                    shared_from: None,
                    weapon_drawn_observed: visible && stim.stealth.weapon_drawn,
                },
            );

            let mem_entry =
                self.memory
                    .targets
                    .entry(stim.target)
                    .or_insert(PerceivedTargetMemory {
                        target: stim.target,
                        threat: 0.0,
                        last_known_pos: stim.position,
                        last_sensed_tick: tick,
                        steps_since_sensed: 0,
                        visible_now: false,
                    });
            mem_entry.threat = meter.level;
            mem_entry.last_known_pos = stim.position;
            mem_entry.last_sensed_tick = tick;
            mem_entry.steps_since_sensed = 0;
            mem_entry.visible_now = visible;
        }
        self.pending_enhanced_stimuli = stimuli;

        scratch.expired.clear();
        for (&target_id, meter) in &mut self.suspicion_by_target {
            if scratch.sensed_this_step.contains(&target_id) {
                continue;
            }
            meter.apply_delta(-self.config.decay_per_step, tick, &self.config);
            let missed = self.unsensed_steps.entry(target_id).or_insert(0);
            *missed = missed.saturating_add(1);
            if let Some(mem) = self.memory.targets.get_mut(&target_id) {
                mem.threat = meter.level;
                mem.steps_since_sensed = *missed;
            }
            if meter.level <= 0.0 && *missed >= self.config.memory_expiry_steps {
                let pos = self
                    .last_known_targets
                    .get(&target_id)
                    .map_or([0.0; 3], |lkt| lkt.position);
                scratch.expired.push((target_id, pos));
            }
        }

        for &(target_id, last_known_pos) in &scratch.expired {
            self.suspicion_by_target.remove(&target_id);
            self.last_known_targets.remove(&target_id);
            self.unsensed_steps.remove(&target_id);
            self.memory.targets.remove(&target_id);
            emit(PerceptionEvent::TargetLost {
                observer: observer_id,
                target: target_id,
                last_known_pos,
                tick,
            });
        }

        let (previous, current) = self.refresh_alertness_summary_quiet();
        if current != previous {
            emit(PerceptionEvent::AlertnessChanged {
                observer: observer_id,
                previous,
                current,
                primary_target: self.memory.primary_target,
                tick,
            });
        }
    }

    #[inline]
    fn refresh_alertness_summary_quiet(&mut self) -> (AlertnessTier, AlertnessTier) {
        let mut best_target: Option<StableSimId> = None;
        let mut peak = 0.0_f32;
        for (&tid, meter) in &self.suspicion_by_target {
            if meter.level > peak {
                peak = meter.level;
                best_target = Some(tid);
            }
        }
        let previous = self.memory.alertness;
        let current = self.config.classify_alertness(peak);
        self.memory.primary_target = if peak > 0.0 { best_target } else { None };
        self.memory.alertness = current;
        (previous, current)
    }

    /// Feeds canonical enhanced perception state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        self.memory.hash_into(hasher);
        self.config.hash_into(hasher);
        hasher.write_u32(self.squad_id);
        hasher.write_u32(self.suspicion_by_target.len() as u32);
        for (&tid, meter) in &self.suspicion_by_target {
            hasher.write_u64(tid.0);
            meter.hash_into(hasher);
        }
        hasher.write_u32(self.last_known_targets.len() as u32);
        for (&tid, lkt) in &self.last_known_targets {
            hasher.write_u64(tid.0);
            lkt.hash_into(hasher);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this perception agent.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Safe quantization ceiling (`1e12` cells) so neighbor offsets `cx ± r_cells` can never
/// overflow `i64` even in debug builds for extreme finite coordinates (`±1e30`, `±f32::MAX`).
const MAX_SPATIAL_GRID_CELL: f64 = 1_000_000_000_000.0;

#[derive(Debug, Default)]
struct Step8HzScratch {
    sensed_this_step: Vec<StableSimId>,
    expired: Vec<(StableSimId, [f32; 3])>,
}

#[derive(Clone, Copy, Debug)]
struct AlertSnapshot {
    sender_idx: u32,
    sender: StableSimId,
    sender_pos: [f32; 3],
    sender_faction: FactionId,
    sender_squad: u32,
    earshot_range: f32,
    range_sq_f64: f64,
    lkt: LastKnownTarget,
}

#[derive(Clone, Copy, Debug)]
struct AgentBroadcastMeta {
    pos: [f32; 3],
    faction: FactionId,
    squad_id: u32,
    finite: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct SpatialCellSlot {
    cx: i64,
    cz: i64,
    start: u32,
    count: u32,
    epoch: u32,
}

/// Reusable scratch buffers and flat open-addressed CSR spatial index for
/// [`step_enhanced_perception_8hz_system`] and [`share_squad_alert`].
#[derive(Debug, Default)]
pub struct PerceptionBroadcastScratch {
    step_scratch: Step8HzScratch,
    broadcasts: Vec<AlertSnapshot>,
    agent_meta: Vec<AgentBroadcastMeta>,
    agent_slot: Vec<u32>,
    overflow_agents: Vec<u32>,
    slots: Vec<SpatialCellSlot>,
    used_slots: Vec<u32>,
    csr_agents: Vec<u32>,
    candidates: Vec<u32>,
    epoch: u32,
}

#[inline]
fn hash_spatial_cell(cx: i64, cz: i64) -> usize {
    let x = (cx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let z = (cz as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let h = x ^ z.rotate_left(31);
    (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd) as usize
}

#[inline]
fn within_earshot_f64(a: [f32; 3], b: [f32; 3], range_sq_f64: f64) -> bool {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    dx * dx + dy * dy + dz * dz <= range_sq_f64
}

#[inline]
fn is_allied_recipient(
    snap: &AlertSnapshot,
    meta: &AgentBroadcastMeta,
    factions: &FactionMatrix,
) -> bool {
    (snap.sender_squad != 0 && meta.squad_id == snap.sender_squad)
        || meta.faction == snap.sender_faction
        || factions.standing(meta.faction, snap.sender_faction) == AffiliationStanding::Allied
}

#[inline]
fn apply_shared_alert(
    tick: u64,
    snap: &AlertSnapshot,
    rec_id: StableSimId,
    rec: &mut EnhancedPerceptionAgent,
    emit: &mut impl FnMut(SquadAlertShared),
) {
    let target_id = snap.lkt.target;
    let propagated_suspicion = (snap.lkt.suspicion * 0.85).max(rec.config.alerted_threshold);
    let current_suspicion = rec
        .suspicion_by_target
        .get(&target_id)
        .map_or(0.0, |m| m.level);

    if propagated_suspicion > current_suspicion {
        let rec_cfg = rec.config;
        let (shared_level, shared_alertness) = {
            let meter = rec.suspicion_by_target.entry(target_id).or_default();
            meter.apply_delta(propagated_suspicion - current_suspicion, tick, &rec_cfg);
            (meter.level, meter.alertness)
        };
        rec.unsensed_steps.insert(target_id, 0);

        let shared_lkt = LastKnownTarget {
            target: target_id,
            position: snap.lkt.position,
            suspicion: shared_level,
            alertness: shared_alertness,
            observed_tick: tick,
            shared_from: Some(snap.sender),
            weapon_drawn_observed: snap.lkt.weapon_drawn_observed,
        };
        rec.last_known_targets.insert(target_id, shared_lkt);
        rec.memory.targets.insert(
            target_id,
            PerceivedTargetMemory {
                target: target_id,
                threat: shared_level,
                last_known_pos: snap.lkt.position,
                last_sensed_tick: tick,
                steps_since_sensed: 0,
                visible_now: false,
            },
        );
        let _ = rec.refresh_alertness_summary_quiet();

        emit(SquadAlertShared {
            sender: snap.sender,
            recipient: rec_id,
            target: target_id,
            last_known_pos: snap.lkt.position,
            shared_suspicion: shared_level,
            tick,
        });
    }
}

/// Core spatial-CSR squad alert propagation operating on an already-`StableSimId`-sorted slice.
fn share_squad_alert_sorted_with_scratch<A>(
    tick: u64,
    factions: &FactionMatrix,
    agents: &mut [(StableSimId, A)],
    scratch: &mut PerceptionBroadcastScratch,
    mut emit: impl FnMut(SquadAlertShared),
) where
    A: std::ops::DerefMut<Target = EnhancedPerceptionAgent>,
{
    let n = agents.len();
    if n < 2 {
        return;
    }

    scratch.broadcasts.clear();
    scratch.agent_meta.clear();
    scratch.agent_meta.reserve(n.saturating_sub(scratch.agent_meta.capacity()));

    let mut min_range = f32::INFINITY;
    let mut max_range = 0.0_f32;

    for (idx, (sender_id, agent_ref)) in agents.iter().enumerate() {
        let agent: &EnhancedPerceptionAgent = agent_ref;
        let pos = agent.memory.observer_pos;
        let finite = is_finite_vec3_f32(pos);
        scratch.agent_meta.push(AgentBroadcastMeta {
            pos,
            faction: agent.memory.faction,
            squad_id: agent.squad_id,
            finite,
        });

        if !finite || agent.memory.alertness < AlertnessTier::Alerted {
            continue;
        }
        let earshot_range = agent.config.squad_earshot_range;
        if !earshot_range.is_finite() || earshot_range < 0.0 {
            continue;
        }
        let Some(primary) = agent.memory.primary_target else {
            continue;
        };
        let Some(&lkt) = agent.last_known_targets.get(&primary) else {
            continue;
        };
        if earshot_range > 0.0 && earshot_range < min_range {
            min_range = earshot_range;
        }
        if earshot_range > max_range {
            max_range = earshot_range;
        }
        let range_f64 = f64::from(earshot_range);
        scratch.broadcasts.push(AlertSnapshot {
            sender_idx: idx as u32,
            sender: *sender_id,
            sender_pos: pos,
            sender_faction: agent.memory.faction,
            sender_squad: agent.squad_id,
            earshot_range,
            range_sq_f64: range_f64 * range_f64,
            lkt,
        });
    }

    if scratch.broadcasts.is_empty() {
        return;
    }

    // Small-problem linear fast path avoids grid setup overhead when B <= 2 or N <= 32.
    if scratch.broadcasts.len() <= 2 || n <= 32 {
        let broadcast_count = scratch.broadcasts.len();
        for b_idx in 0..broadcast_count {
            let snap = scratch.broadcasts[b_idx];
            for (rec_idx, (rec_id, rec_ref)) in agents.iter_mut().enumerate() {
                if rec_idx as u32 == snap.sender_idx {
                    continue;
                }
                let meta = &scratch.agent_meta[rec_idx];
                if !meta.finite || !within_earshot_f64(meta.pos, snap.sender_pos, snap.range_sq_f64)
                {
                    continue;
                }
                if !is_allied_recipient(&snap, meta, factions) {
                    continue;
                }
                apply_shared_alert(tick, &snap, *rec_id, rec_ref, &mut emit);
            }
        }
        return;
    }

    // Choose spatial cell size with a 1e-6 margin above the typical earshot range so
    // `|floor(a / cell) - floor(b / cell)| <= 1` holds strictly even at exact boundaries.
    let base_range = if max_range <= 1e6 && (!min_range.is_finite() || max_range <= min_range * 4.0)
    {
        f64::from(max_range)
    } else if min_range.is_finite() {
        f64::from(min_range).clamp(1.0, 1e6)
    } else {
        1.0
    };
    let cell_size = (base_range * 1.000_001).max(1.0);
    let inv_cell_size = 1.0 / cell_size;

    // Prepare open-addressed spatial hash table (load factor <= 0.5).
    let needed_slots = (n * 2).next_power_of_two().max(64);
    if scratch.slots.len() < needed_slots {
        scratch.slots.resize(needed_slots, SpatialCellSlot::default());
        scratch.epoch = 1;
        for slot in &mut scratch.slots {
            slot.epoch = 0;
        }
    } else {
        scratch.epoch = scratch.epoch.wrapping_add(1);
        if scratch.epoch == 0 {
            scratch.epoch = 1;
            for slot in &mut scratch.slots {
                slot.epoch = 0;
            }
        }
    }
    let cur_epoch = scratch.epoch;
    let mask = scratch.slots.len() - 1;

    scratch.used_slots.clear();
    scratch.overflow_agents.clear();
    scratch.agent_slot.resize(n, u32::MAX);

    // Pass 1: count agents per occupied spatial cell (O(N), zero heap allocation).
    for (idx, meta) in scratch.agent_meta.iter().enumerate() {
        if !meta.finite {
            scratch.agent_slot[idx] = u32::MAX;
            continue;
        }
        let fx = (f64::from(meta.pos[0]) * inv_cell_size).floor();
        let fz = (f64::from(meta.pos[2]) * inv_cell_size).floor();
        if !fx.is_finite()
            || !fz.is_finite()
            || fx.abs() > MAX_SPATIAL_GRID_CELL
            || fz.abs() > MAX_SPATIAL_GRID_CELL
        {
            scratch.agent_slot[idx] = u32::MAX;
            scratch.overflow_agents.push(idx as u32);
            continue;
        }
        let cx = fx as i64;
        let cz = fz as i64;
        let mut pos = hash_spatial_cell(cx, cz) & mask;
        loop {
            let slot = &mut scratch.slots[pos];
            if slot.epoch != cur_epoch {
                *slot = SpatialCellSlot {
                    cx,
                    cz,
                    start: 0,
                    count: 1,
                    epoch: cur_epoch,
                };
                scratch.used_slots.push(pos as u32);
                scratch.agent_slot[idx] = pos as u32;
                break;
            }
            if slot.cx == cx && slot.cz == cz {
                slot.count += 1;
                scratch.agent_slot[idx] = pos as u32;
                break;
            }
            pos = (pos + 1) & mask;
        }
    }

    // Prefix sum over occupied cells to build contiguous CSR spans.
    let mut cursor = 0u32;
    for &slot_idx in &scratch.used_slots {
        let slot = &mut scratch.slots[slot_idx as usize];
        slot.start = cursor;
        cursor += slot.count;
        slot.count = 0;
    }
    scratch.csr_agents.resize(cursor as usize, 0);

    // Pass 2: scatter agent indices in ascending StableSimId order into CSR buckets.
    for (idx, &slot_idx) in scratch.agent_slot.iter().enumerate() {
        if slot_idx != u32::MAX {
            let slot = &mut scratch.slots[slot_idx as usize];
            scratch.csr_agents[(slot.start + slot.count) as usize] = idx as u32;
            slot.count += 1;
        }
    }

    // Query local cells per broadcaster in deterministic ascending sender StableSimId order.
    let broadcast_count = scratch.broadcasts.len();
    for b_idx in 0..broadcast_count {
        let snap = scratch.broadcasts[b_idx];
        scratch.candidates.clear();

        let fx = (f64::from(snap.sender_pos[0]) * inv_cell_size).floor();
        let fz = (f64::from(snap.sender_pos[2]) * inv_cell_size).floor();
        let r_cells_f = (f64::from(snap.earshot_range) * inv_cell_size).ceil();

        if fx.is_finite()
            && fz.is_finite()
            && fx.abs() <= MAX_SPATIAL_GRID_CELL
            && fz.abs() <= MAX_SPATIAL_GRID_CELL
            && r_cells_f <= 2.0
        {
            let cx0 = fx as i64;
            let cz0 = fz as i64;
            let r_cells = (r_cells_f as i64).max(1);
            for dx in -r_cells..=r_cells {
                let tx = cx0 + dx;
                for dz in -r_cells..=r_cells {
                    let tz = cz0 + dz;
                    let mut pos = hash_spatial_cell(tx, tz) & mask;
                    loop {
                        let slot = &scratch.slots[pos];
                        if slot.epoch != cur_epoch {
                            break;
                        }
                        if slot.cx == tx && slot.cz == tz {
                            let start = slot.start as usize;
                            let end = start + slot.count as usize;
                            for &rec_idx_u32 in &scratch.csr_agents[start..end] {
                                if rec_idx_u32 == snap.sender_idx {
                                    continue;
                                }
                                let meta = &scratch.agent_meta[rec_idx_u32 as usize];
                                if !within_earshot_f64(
                                    meta.pos,
                                    snap.sender_pos,
                                    snap.range_sq_f64,
                                ) {
                                    continue;
                                }
                                if !is_allied_recipient(&snap, meta, factions) {
                                    continue;
                                }
                                scratch.candidates.push(rec_idx_u32);
                            }
                            break;
                        }
                        pos = (pos + 1) & mask;
                    }
                }
            }
            if !scratch.overflow_agents.is_empty() {
                for &rec_idx_u32 in &scratch.overflow_agents {
                    if rec_idx_u32 == snap.sender_idx {
                        continue;
                    }
                    let meta = &scratch.agent_meta[rec_idx_u32 as usize];
                    if !within_earshot_f64(meta.pos, snap.sender_pos, snap.range_sq_f64) {
                        continue;
                    }
                    if !is_allied_recipient(&snap, meta, factions) {
                        continue;
                    }
                    scratch.candidates.push(rec_idx_u32);
                }
            }
            scratch.candidates.sort_unstable();
            for &rec_idx_u32 in &scratch.candidates {
                let (rec_id, rec_ref) = &mut agents[rec_idx_u32 as usize];
                apply_shared_alert(tick, &snap, *rec_id, rec_ref, &mut emit);
            }
        } else if (fx.abs() > MAX_SPATIAL_GRID_CELL || fz.abs() > MAX_SPATIAL_GRID_CELL)
            && ((fx.abs() - r_cells_f) > MAX_SPATIAL_GRID_CELL
                || (fz.abs() - r_cells_f) > MAX_SPATIAL_GRID_CELL)
        {
            // Extreme-coordinate broadcaster far beyond the spatial grid: can only reach other
            // overflow agents (already stored in ascending StableSimId index order).
            for &rec_idx_u32 in &scratch.overflow_agents {
                if rec_idx_u32 == snap.sender_idx {
                    continue;
                }
                let meta = &scratch.agent_meta[rec_idx_u32 as usize];
                if !within_earshot_f64(meta.pos, snap.sender_pos, snap.range_sq_f64) {
                    continue;
                }
                if !is_allied_recipient(&snap, meta, factions) {
                    continue;
                }
                let (rec_id, rec_ref) = &mut agents[rec_idx_u32 as usize];
                apply_shared_alert(tick, &snap, *rec_id, rec_ref, &mut emit);
            }
        } else {
            // Rare giant-earshot broadcaster fallback: exact linear scan in ascending order.
            for (rec_idx, (rec_id, rec_ref)) in agents.iter_mut().enumerate() {
                if rec_idx as u32 == snap.sender_idx {
                    continue;
                }
                let meta = &scratch.agent_meta[rec_idx];
                if !meta.finite || !within_earshot_f64(meta.pos, snap.sender_pos, snap.range_sq_f64)
                {
                    continue;
                }
                if !is_allied_recipient(&snap, meta, factions) {
                    continue;
                }
                apply_shared_alert(tick, &snap, *rec_id, rec_ref, &mut emit);
            }
        }
    }
}

/// Propagates [`LastKnownTarget`] intelligence from alerted NPCs to allied NPCs within
/// `squad_earshot_range` in deterministic [`StableSimId`] order.
pub fn share_squad_alert(
    tick: u64,
    factions: &FactionMatrix,
    agents: &mut [(StableSimId, &mut EnhancedPerceptionAgent)],
) -> Vec<SquadAlertShared> {
    agents.sort_unstable_by_key(|(id, _)| *id);
    let mut scratch = PerceptionBroadcastScratch::default();
    let mut shared_events = Vec::new();
    share_squad_alert_sorted_with_scratch(tick, factions, agents, &mut scratch, |ev| {
        shared_events.push(ev);
    });
    shared_events
}

/// Bevy ECS 8 Hz (15-tick @ 120 Hz) system evaluating enhanced perception and squad alerts.
pub fn step_enhanced_perception_8hz_system(
    clock: Res<SimClock>,
    factions: Res<FactionMatrix>,
    mut perception_events: ResMut<SimEventQueue<PerceptionEvent>>,
    mut squad_events: ResMut<SimEventQueue<SquadAlertShared>>,
    mut scratch: Local<PerceptionBroadcastScratch>,
    mut observers: Query<(&StableSimId, &mut EnhancedPerceptionAgent)>,
) {
    if clock.tick == 0 || !clock.tick.is_multiple_of(PERCEPTION_CADENCE_TICKS) {
        return;
    }

    // Sort observers ONCE by deterministic StableSimId so BOTH step_8hz and squad alert
    // propagation are completely independent of ECS archetype iteration order.
    let mut pairs: Vec<(
        StableSimId,
        bevy_ecs::prelude::Mut<'_, EnhancedPerceptionAgent>,
    )> = observers.iter_mut().map(|(id, a)| (*id, a)).collect();
    pairs.sort_unstable_by_key(|(id, _)| *id);

    for (observer_id, agent) in &mut pairs {
        agent.step_8hz_with_scratch(
            clock.tick,
            *observer_id,
            &factions,
            &mut scratch.step_scratch,
            |ev| perception_events.push(ev),
        );
    }

    share_squad_alert_sorted_with_scratch(
        clock.tick,
        &factions,
        &mut pairs,
        &mut scratch,
        |ev| squad_events.push(ev),
    );
}

// ============================================================================
// 3. Stealing & Theft Reactions
// ============================================================================

/// Ownership metadata attached to world items or containers.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OwnedItemTag {
    pub owner_faction: FactionId,
    pub value_gold: u64,
}

/// Provenance marker applied to stolen items so lawful vendors refuse to buy them.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StolenMarker {
    pub original_owner_faction: FactionId,
    pub stolen_by: StableSimId,
    pub stolen_at_tick: u64,
    pub value_gold: u64,
    pub fence_only: bool,
}

/// Per-actor inventory tracking of stolen items so [`SimInventory`] stacks retain provenance.
#[derive(Component, Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StolenInventoryTags {
    pub items: BTreeMap<ItemId, StolenMarker>,
}

impl StolenInventoryTags {
    /// Marks `item` in this inventory as stolen.
    pub fn mark_stolen(&mut self, item: ItemId, marker: StolenMarker) {
        self.items.insert(item, marker);
    }

    /// Clears stolen status for `item` (e.g., returned or laundered by a fence).
    pub fn clear_stolen(&mut self, item: ItemId) -> Option<StolenMarker> {
        self.items.remove(&item)
    }

    /// Returns `true` if `item` currently carries a [`StolenMarker`].
    #[must_use]
    pub fn is_stolen(&self, item: ItemId) -> bool {
        self.items.contains_key(&item)
    }

    /// Returns `true` when `item` can be sold to a vendor (`false` for lawful vendors if stolen).
    #[must_use]
    pub fn can_sell_to_vendor(&self, item: ItemId, vendor_is_fence: bool) -> bool {
        match self.items.get(&item) {
            None => true,
            Some(marker) => vendor_is_fence || !marker.fence_only,
        }
    }

    /// Feeds canonical stolen-inventory tags into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.items.len() as u32);
        for (&item, marker) in &self.items {
            hasher.write_u32(item.0);
            hasher.write_u32(marker.original_owner_faction.0);
            hasher.write_u64(marker.stolen_by.0);
            hasher.write_u64(marker.stolen_at_tick);
            hasher.write_u64(marker.value_gold);
            hasher.write_bool(marker.fence_only);
        }
    }
}

/// Returns `true` if an item with optional [`StolenMarker`] can be sold to a lawful vendor.
#[must_use]
pub const fn is_sellable_to_lawful_vendor(marker: Option<&StolenMarker>) -> bool {
    marker.is_none()
}

/// Classification of a theft or property crime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TheftSeverity {
    Pickpocket,
    Trespass,
    Larceny,
    ArmedRobbery,
}

impl TheftSeverity {
    /// Base gold bounty multiplier / flat fee for this severity.
    #[must_use]
    pub const fn base_bounty(self) -> u64 {
        match self {
            Self::Pickpocket => 25,
            Self::Trespass => 15,
            Self::Larceny => 40,
            Self::ArmedRobbery => 150,
        }
    }

    /// Base negative reputation delta applied when witnessed.
    #[must_use]
    pub const fn reputation_penalty(self) -> i32 {
        match self {
            Self::Pickpocket => -60,
            Self::Trespass => -40,
            Self::Larceny => -80,
            Self::ArmedRobbery => -200,
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Pickpocket => 0,
            Self::Trespass => 1,
            Self::Larceny => 2,
            Self::ArmedRobbery => 3,
        }
    }
}

/// Escalated NPC behavioral reaction to a witnessed theft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TheftReaction {
    Warn,
    DemandReturn,
    CallGuards,
    Attack,
}

impl TheftReaction {
    const fn tag(self) -> u8 {
        match self {
            Self::Warn => 0,
            Self::DemandReturn => 1,
            Self::CallGuards => 2,
            Self::Attack => 3,
        }
    }
}

/// Recorded theft incident with witness list, bounty/reputation impact, and reaction state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TheftIncident {
    pub incident_id: u64,
    pub perpetrator: StableSimId,
    pub victim_faction: FactionId,
    pub item: Option<ItemId>,
    pub severity: TheftSeverity,
    pub value_gold: u64,
    pub position: [f32; 3],
    pub witnessed_by: Vec<StableSimId>,
    pub bounty_assessed: u64,
    pub reputation_penalty: i32,
    pub reaction: Option<TheftReaction>,
    pub resolved: bool,
    pub tick: u64,
}

impl TheftIncident {
    /// Feeds canonical theft incident state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.incident_id);
        hasher.write_u64(self.perpetrator.0);
        hasher.write_u32(self.victim_faction.0);
        hasher.write_bool(self.item.is_some());
        if let Some(item) = self.item {
            hasher.write_u32(item.0);
        }
        hasher.write_u8(self.severity.tag());
        hasher.write_u64(self.value_gold);
        for c in self.position {
            hasher.write_f32(c);
        }
        hasher.write_u32(self.witnessed_by.len() as u32);
        for w in &self.witnessed_by {
            hasher.write_u64(w.0);
        }
        hasher.write_u64(self.bounty_assessed);
        hasher.write_i32(self.reputation_penalty);
        hasher.write_bool(self.reaction.is_some());
        if let Some(r) = self.reaction {
            hasher.write_u8(r.tag());
        }
        hasher.write_bool(self.resolved);
        hasher.write_u64(self.tick);
    }
}

/// Typed event emitted when a witness observes a theft or crime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrimeWitnessed {
    pub incident_id: u64,
    pub witness: StableSimId,
    pub perpetrator: StableSimId,
    pub victim_faction: FactionId,
    pub severity: TheftSeverity,
    pub reaction: TheftReaction,
    pub bounty_assessed: u64,
    pub reputation_delta: i32,
    pub tick: u64,
}

/// Input parameters for [`evaluate_theft_attempt`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TheftAttemptInput {
    pub incident_id: u64,
    pub perpetrator: StableSimId,
    pub item: Option<ItemId>,
    pub ownership: OwnedItemTag,
    pub severity: TheftSeverity,
    pub position: [f32; 3],
    pub stealth: StealthProfile,
    pub occluded_for_all: bool,
}

/// Deterministic witness candidate passed into [`evaluate_theft_attempt`].
#[derive(Debug, Clone, Copy)]
pub struct TheftWitnessCandidate<'a> {
    pub witness_id: StableSimId,
    pub perception: &'a EnhancedPerceptionAgent,
    pub occluded: bool,
}

/// Outcome returned by [`evaluate_theft_attempt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TheftAttemptOutcome {
    pub succeeded: bool,
    pub witnessed: bool,
    pub stolen_marker: Option<StolenMarker>,
    pub incident: TheftIncident,
    pub witness_events: Vec<CrimeWitnessed>,
    pub tier_change: Option<ReputationTierChanged>,
}

fn determine_theft_reaction(
    severity: TheftSeverity,
    value_gold: u64,
    tier: ReputationTier,
) -> TheftReaction {
    if severity == TheftSeverity::ArmedRobbery
        || matches!(tier, ReputationTier::Hated | ReputationTier::Hostile)
    {
        return TheftReaction::Attack;
    }
    if value_gold >= 100 || tier == ReputationTier::Unfriendly {
        return TheftReaction::CallGuards;
    }
    match severity {
        TheftSeverity::Trespass if value_gold < 25 => TheftReaction::Warn,
        TheftSeverity::Pickpocket | TheftSeverity::Larceny | TheftSeverity::Trespass => {
            TheftReaction::DemandReturn
        }
        TheftSeverity::ArmedRobbery => TheftReaction::Attack,
    }
}

/// Evaluates a theft attempt against potential witnesses using [`EnhancedPerceptionAgent`].
///
/// - **Unseen**: succeeds silently, produces a [`StolenMarker`] (unsellable to lawful vendors),
///   records it in `stolen_tags` if provided, and leaves [`ReputationLedger`] untouched.
/// - **Witnessed**: emits [`CrimeWitnessed`], applies bounty + reputation penalty + crime flag,
///   and selects the escalated [`TheftReaction`].
pub fn evaluate_theft_attempt(
    tick: u64,
    input: &TheftAttemptInput,
    witnesses: &[TheftWitnessCandidate<'_>],
    reputation: &mut ReputationLedger,
    stolen_tags: Option<&mut StolenInventoryTags>,
) -> TheftAttemptOutcome {
    let effective_severity = if input.stealth.weapon_drawn {
        TheftSeverity::ArmedRobbery
    } else {
        input.severity
    };

    let mut detected_by: Vec<StableSimId> = Vec::new();
    for candidate in witnesses {
        if candidate.witness_id == input.perpetrator {
            continue;
        }
        let occluded = input.occluded_for_all || candidate.occluded;
        if candidate
            .perception
            .can_witness_crime(input.position, &input.stealth, occluded)
        {
            detected_by.push(candidate.witness_id);
        }
    }
    detected_by.sort();
    detected_by.dedup();

    if detected_by.is_empty() {
        let marker = StolenMarker {
            original_owner_faction: input.ownership.owner_faction,
            stolen_by: input.perpetrator,
            stolen_at_tick: tick,
            value_gold: input.ownership.value_gold,
            fence_only: true,
        };
        if let (Some(tags), Some(item_id)) = (stolen_tags, input.item) {
            tags.mark_stolen(item_id, marker);
        }
        let incident = TheftIncident {
            incident_id: input.incident_id,
            perpetrator: input.perpetrator,
            victim_faction: input.ownership.owner_faction,
            item: input.item,
            severity: effective_severity,
            value_gold: input.ownership.value_gold,
            position: input.position,
            witnessed_by: Vec::new(),
            bounty_assessed: 0,
            reputation_penalty: 0,
            reaction: None,
            resolved: true,
            tick,
        };
        return TheftAttemptOutcome {
            succeeded: true,
            witnessed: false,
            stolen_marker: Some(marker),
            incident,
            witness_events: Vec::new(),
            tier_change: None,
        };
    }

    let bounty = effective_severity
        .base_bounty()
        .saturating_add(input.ownership.value_gold);
    let rep_delta = effective_severity.reputation_penalty();
    let tier_change = reputation.adjust_reputation(
        input.perpetrator,
        input.ownership.owner_faction,
        rep_delta,
        tick,
    );
    reputation.add_bounty(
        input.perpetrator,
        input.ownership.owner_faction,
        bounty,
        true,
    );

    let post_tier = reputation.tier(input.perpetrator, input.ownership.owner_faction);
    let reaction =
        determine_theft_reaction(effective_severity, input.ownership.value_gold, post_tier);

    let witness_events = detected_by
        .iter()
        .map(|&witness| CrimeWitnessed {
            incident_id: input.incident_id,
            witness,
            perpetrator: input.perpetrator,
            victim_faction: input.ownership.owner_faction,
            severity: effective_severity,
            reaction,
            bounty_assessed: bounty,
            reputation_delta: rep_delta,
            tick,
        })
        .collect();

    let incident = TheftIncident {
        incident_id: input.incident_id,
        perpetrator: input.perpetrator,
        victim_faction: input.ownership.owner_faction,
        item: input.item,
        severity: effective_severity,
        value_gold: input.ownership.value_gold,
        position: input.position,
        witnessed_by: detected_by,
        bounty_assessed: bounty,
        reputation_penalty: rep_delta,
        reaction: Some(reaction),
        resolved: false,
        tick,
    };

    TheftAttemptOutcome {
        succeeded: false,
        witnessed: true,
        stolen_marker: None,
        incident,
        witness_events,
        tier_change,
    }
}

/// Resolves a witnessed [`TheftIncident`] when the perpetrator surrenders and pays the faction
/// bounty from `wallet`, clearing the crime flag and optionally stripping stolen tags.
pub fn resolve_theft_surrender(
    incident: &mut TheftIncident,
    reputation: &mut ReputationLedger,
    wallet: &mut Wallet,
    stolen_tags: Option<&mut StolenInventoryTags>,
) -> Result<u64, NpcSocietyError> {
    if incident.resolved {
        return Err(NpcSocietyError::IncidentAlreadyResolved(
            incident.incident_id,
        ));
    }
    let owed = reputation
        .bounty(incident.perpetrator, incident.victim_faction)
        .max(incident.bounty_assessed);
    if wallet.currency < owed {
        return Err(NpcSocietyError::InsufficientFundsForBounty {
            needed: owed,
            available: wallet.currency,
        });
    }
    wallet.currency -= owed;
    reputation.clear_bounty(incident.perpetrator, incident.victim_faction);
    if let (Some(tags), Some(item)) = (stolen_tags, incident.item) {
        tags.clear_stolen(item);
    }
    incident.resolved = true;
    incident.reaction = None;
    Ok(owed)
}

// ============================================================================
// 4. Routine-Driven NPC Framework (bridging foreplay_ai::living_routines)
// ============================================================================

/// Reason an NPC's scheduled routine was interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RoutineInterruptReason {
    Combat,
    TheftWitness,
    Dialogue,
    WeatherShelter,
}

impl RoutineInterruptReason {
    /// Default preemption priority (`Combat > TheftWitness > WeatherShelter > Dialogue`).
    #[must_use]
    pub const fn priority(self) -> u8 {
        match self {
            Self::Dialogue => 20,
            Self::WeatherShelter => 40,
            Self::TheftWitness => 60,
            Self::Combat => 90,
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Combat => 0,
            Self::TheftWitness => 1,
            Self::Dialogue => 2,
            Self::WeatherShelter => 3,
        }
    }
}

/// Stacked interruption entry preserving the interrupted state for clean resumption.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineInterruptEntry {
    pub reason: RoutineInterruptReason,
    pub priority: u8,
    pub interrupted_at_tick: u64,
    pub action_label: String,
}

/// World-time & weather environment resource driving [`step_npc_routines_system`].
#[derive(Resource, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SocietyWorldEnv {
    /// Hour of day in `[0.0, 24.0)`.
    pub hour_of_day: f32,
    pub day: u32,
    pub season: Season,
    /// When `true`, outdoor routines are interrupted for [`RoutineInterruptReason::WeatherShelter`].
    pub weather_shelter_required: bool,
    /// Simulated hours advanced per 120 Hz tick (`0.0` pauses time advancement).
    pub hours_per_tick: f32,
}

impl Default for SocietyWorldEnv {
    fn default() -> Self {
        Self {
            hour_of_day: 8.0,
            day: 1,
            season: Season::Spring,
            weather_shelter_required: false,
            hours_per_tick: 0.0,
        }
    }
}

impl SocietyWorldEnv {
    /// Converts current environment and `tick` into a [`WorldClock`].
    #[must_use]
    pub fn to_world_clock(&self, tick: u64) -> WorldClock {
        let safe_hour = if self.hour_of_day.is_finite() {
            normalize_hour(self.hour_of_day)
        } else {
            0.0
        };
        WorldClock::new(tick, safe_hour, self.day, self.season)
    }

    /// Advances `hour_of_day` and `day` by `hours_per_tick`.
    pub fn step_one_tick(&mut self) {
        self.hour_of_day = if self.hour_of_day.is_finite() {
            normalize_hour(self.hour_of_day)
        } else {
            0.0
        };
        if !self.hours_per_tick.is_finite() || self.hours_per_tick <= 0.0 {
            return;
        }
        let total = f64::from(self.hour_of_day) + f64::from(self.hours_per_tick);
        if !total.is_finite() {
            return;
        }
        let extra_days_f = (total / 24.0).floor();
        let mut extra_days = if extra_days_f >= f64::from(u32::MAX) {
            u32::MAX
        } else if extra_days_f <= 0.0 {
            0
        } else {
            extra_days_f as u32
        };
        let rem = total.rem_euclid(24.0) as f32;
        self.hour_of_day = if rem.is_finite() && (0.0..24.0).contains(&rem) {
            rem
        } else {
            if rem.is_finite() && rem >= 24.0 {
                extra_days = extra_days.saturating_add(1);
            }
            0.0
        };
        self.day = self.day.saturating_add(extra_days);
    }
}

/// Bevy `Resource` wrapper around [`SmartObjectAffordanceRegistry`] for deadlock-free slot leases.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SocietySmartObjectRegistry {
    pub registry: SmartObjectAffordanceRegistry,
}

impl SocietySmartObjectRegistry {
    /// Computes canonical FNV-1a 64-bit digest of the smart-object registry.
    #[must_use]
    pub fn digest(&self) -> u64 {
        self.registry.state_digest()
    }
}

/// Events emitted by [`step_npc_routines_system`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RoutineEvent {
    RoutineInterrupted {
        npc: StableSimId,
        reason: RoutineInterruptReason,
        tick: u64,
    },
    RoutineResumed {
        npc: StableSimId,
        reason: RoutineInterruptReason,
        tick: u64,
    },
    SmartObjectLeaseAcquired {
        npc: StableSimId,
        object_id: u64,
        expires_at_tick: u64,
        tick: u64,
    },
    SmartObjectLeaseExpired {
        npc: StableSimId,
        object_id: u64,
        tick: u64,
    },
    RoutineActionChanged {
        npc: StableSimId,
        channel: ActionChannel,
        action_id: String,
        tick: u64,
    },
}

/// ECS NPC routine agent wrapping `foreplay_ai::living_routines` with an interrupt/resume stack.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpcRoutineAgent {
    pub npc_id: StableSimId,
    pub chronotype: Chronotype,
    pub schedule: RoutineSchedule,
    pub arbiter: OrthogonalChannelArbiter,
    pub position: [f32; 3],
    pub interrupt_stack: Vec<RoutineInterruptEntry>,
    pub active_reservation: Option<SmartObjectReservation>,
    pub shelter_affordance_tag: String,
}

impl NpcRoutineAgent {
    /// Creates a routine agent for `npc_id` with `chronotype` and reconsideration cadence.
    #[must_use]
    pub fn new(
        npc_id: StableSimId,
        chronotype: Chronotype,
        reconsider_interval_ticks: u64,
        position: [f32; 3],
    ) -> Self {
        Self {
            npc_id,
            chronotype,
            schedule: RoutineSchedule::new(chronotype, reconsider_interval_ticks),
            arbiter: OrthogonalChannelArbiter::new(EntityId(npc_id.0), 0.1),
            position,
            interrupt_stack: Vec::new(),
            active_reservation: None,
            shelter_affordance_tag: "shelter".to_string(),
        }
    }

    /// Returns `true` when one or more interrupts are stacked above the base routine.
    #[must_use]
    pub fn is_interrupted(&self) -> bool {
        !self.interrupt_stack.is_empty()
    }

    /// Returns the active top-of-stack interrupt, if any.
    #[must_use]
    pub fn top_interrupt(&self) -> Option<&RoutineInterruptEntry> {
        self.interrupt_stack.last()
    }

    /// Pushes an interrupt onto the stack and releases any active smart-object lease so other
    /// agents are never deadlocked.
    pub fn push_interrupt(
        &mut self,
        reason: RoutineInterruptReason,
        action_label: impl Into<String>,
        tick: u64,
        registry: Option<&mut SmartObjectAffordanceRegistry>,
    ) -> bool {
        if self.interrupt_stack.iter().any(|e| e.reason == reason) {
            return false;
        }
        if let (Some(reg), Some(res)) = (registry, self.active_reservation.take()) {
            reg.release(res.object_id, EntityId(self.npc_id.0));
        } else {
            self.active_reservation = None;
        }
        for ch in ActionChannel::ALL {
            self.arbiter.clear_channel(ch);
        }
        self.interrupt_stack.push(RoutineInterruptEntry {
            reason,
            priority: reason.priority(),
            interrupted_at_tick: tick,
            action_label: action_label.into(),
        });
        // Keep highest-priority interrupt on top.
        self.interrupt_stack.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| a.interrupted_at_tick.cmp(&b.interrupted_at_tick))
        });
        true
    }

    /// Pops the specified `reason` from the interrupt stack and clears channel hysteresis so
    /// the underlying routine resumes cleanly on the next step.
    pub fn pop_interrupt(&mut self, reason: RoutineInterruptReason) -> bool {
        let before = self.interrupt_stack.len();
        self.interrupt_stack.retain(|e| e.reason != reason);
        let removed = self.interrupt_stack.len() < before;
        if removed {
            for ch in ActionChannel::ALL {
                self.arbiter.clear_channel(ch);
            }
        }
        removed
    }

    /// Feeds canonical routine agent state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.npc_id.0);
        hasher.write_u8(self.chronotype as u8);
        for c in self.position {
            hasher.write_f32(c);
        }
        hasher.write_u64(self.arbiter.state_digest());
        hasher.write_u32(self.interrupt_stack.len() as u32);
        for entry in &self.interrupt_stack {
            hasher.write_u8(entry.reason.tag());
            hasher.write_u8(entry.priority);
            hasher.write_u64(entry.interrupted_at_tick);
            hasher.write_bytes(entry.action_label.as_bytes());
        }
        hasher.write_bool(self.active_reservation.is_some());
        if let Some(res) = self.active_reservation {
            hasher.write_u64(res.object_id);
            hasher.write_u64(res.expires_at_tick);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this routine agent.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Steps one [`NpcRoutineAgent`] for `clock` and `weather_shelter_required` against `registry`.
pub fn step_npc_routine_agent(
    agent: &mut NpcRoutineAgent,
    clock: WorldClock,
    weather_shelter_required: bool,
    registry: &mut SmartObjectAffordanceRegistry,
) -> Vec<RoutineEvent> {
    let mut events = Vec::new();
    let entity_id = EntityId(agent.npc_id.0);

    // 1. Expire stale leases across registry and detect if our own lease expired.
    registry.expire_stale_leases(clock.tick);
    if let Some(res) = agent.active_reservation
        && clock.tick >= res.expires_at_tick
    {
        agent.active_reservation = None;
        events.push(RoutineEvent::SmartObjectLeaseExpired {
            npc: agent.npc_id,
            object_id: res.object_id,
            tick: clock.tick,
        });
    }

    // 2. Sync weather shelter interrupt.
    if weather_shelter_required {
        if agent.push_interrupt(
            RoutineInterruptReason::WeatherShelter,
            "seek_weather_shelter",
            clock.tick,
            Some(registry),
        ) {
            events.push(RoutineEvent::RoutineInterrupted {
                npc: agent.npc_id,
                reason: RoutineInterruptReason::WeatherShelter,
                tick: clock.tick,
            });
        }
    } else if agent.pop_interrupt(RoutineInterruptReason::WeatherShelter) {
        if let Some(res) = agent.active_reservation.take() {
            registry.release(res.object_id, entity_id);
        }
        events.push(RoutineEvent::RoutineResumed {
            npc: agent.npc_id,
            reason: RoutineInterruptReason::WeatherShelter,
            tick: clock.tick,
        });
    }

    let prev_actions: [Option<String>; 3] = [
        agent
            .arbiter
            .active_action(ActionChannel::Locomotion)
            .map(|a| a.action_id.clone()),
        agent
            .arbiter
            .active_action(ActionChannel::UpperBody)
            .map(|a| a.action_id.clone()),
        agent
            .arbiter
            .active_action(ActionChannel::Social)
            .map(|a| a.action_id.clone()),
    ];

    // 3. Build candidates from either active top interrupt or scheduled routine blocks.
    let candidates = if let Some(top) = agent.top_interrupt().cloned() {
        let smart_obj_id = if top.reason == RoutineInterruptReason::WeatherShelter {
            if agent.active_reservation.is_none() {
                let tag = agent.shelter_affordance_tag.clone();
                if let Some(res) = registry.reserve_best(
                    entity_id,
                    agent.chronotype,
                    clock,
                    Vec3::from_array(agent.position),
                    Some(tag.as_str()),
                ) {
                    agent.active_reservation = Some(res);
                    events.push(RoutineEvent::SmartObjectLeaseAcquired {
                        npc: agent.npc_id,
                        object_id: res.object_id,
                        expires_at_tick: res.expires_at_tick,
                        tick: clock.tick,
                    });
                }
            }
            agent.active_reservation.map(|r| r.object_id)
        } else {
            None
        };

        vec![ChannelCandidate {
            channel: match top.reason {
                RoutineInterruptReason::Dialogue => ActionChannel::Social,
                RoutineInterruptReason::Combat
                | RoutineInterruptReason::TheftWitness
                | RoutineInterruptReason::WeatherShelter => ActionChannel::Locomotion,
            },
            action_id: top.action_label,
            score: 100.0 + f32::from(top.priority),
            priority: top.priority,
            hesitation_ticks: 0,
            reason: format!("interrupt {:?}", top.reason),
            smart_object_id: smart_obj_id,
        }]
    } else {
        let mut out = agent.schedule.evaluate_candidates(clock);
        let desired_tag = agent
            .schedule
            .blocks
            .iter()
            .find(|b| b.is_active_at(clock.hour_of_day))
            .and_then(|b| b.desired_affordance.as_deref());

        if agent.active_reservation.is_none()
            && let Some(tag) = desired_tag
            && let Some(res) = registry.reserve_best(
                entity_id,
                agent.chronotype,
                clock,
                Vec3::from_array(agent.position),
                Some(tag),
            )
        {
            agent.active_reservation = Some(res);
            events.push(RoutineEvent::SmartObjectLeaseAcquired {
                npc: agent.npc_id,
                object_id: res.object_id,
                expires_at_tick: res.expires_at_tick,
                tick: clock.tick,
            });
        }

        if let Some(res) = agent.active_reservation {
            for c in &mut out {
                if c.smart_object_id.is_none() {
                    c.smart_object_id = Some(res.object_id);
                }
            }
        }
        out
    };

    agent.arbiter.arbitrate(clock, &candidates);

    for ch in ActionChannel::ALL {
        let now_action = agent.arbiter.active_action(ch).map(|a| a.action_id.clone());
        if now_action != prev_actions[ch.index()]
            && let Some(action_id) = now_action
        {
            events.push(RoutineEvent::RoutineActionChanged {
                npc: agent.npc_id,
                channel: ch,
                action_id,
                tick: clock.tick,
            });
        }
    }

    events
}

/// Bevy ECS 120 Hz system stepping [`NpcRoutineAgent`]s, hour-of-day clock, and smart-object
/// leases.
pub fn step_npc_routines_system(
    clock: Res<SimClock>,
    mut env: ResMut<SocietyWorldEnv>,
    mut registry: ResMut<SocietySmartObjectRegistry>,
    mut events: ResMut<SimEventQueue<RoutineEvent>>,
    mut agents: Query<(&StableSimId, &mut NpcRoutineAgent)>,
) {
    env.step_one_tick();
    let world_clock = env.to_world_clock(clock.tick);
    let shelter = env.weather_shelter_required;

    let mut ordered_ids: Vec<StableSimId> = agents.iter().map(|(id, _)| *id).collect();
    ordered_ids.sort();

    for npc_id in ordered_ids {
        if let Some((_, mut agent)) = agents.iter_mut().find(|(id, _)| **id == npc_id) {
            for ev in
                step_npc_routine_agent(&mut agent, world_clock, shelter, &mut registry.registry)
            {
                events.push(ev);
            }
        }
    }
}

// ============================================================================
// 5. Companion System (bridging foreplay_ai::companion)
// ============================================================================

/// Tactical high-level order issued to a companion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum CompanionOrder {
    #[default]
    Follow,
    Hold {
        anchor: [f32; 3],
    },
    MoveTo {
        destination: [f32; 3],
    },
    Attack {
        target: StableSimId,
    },
    Guard {
        anchor: [f32; 3],
        radius_m: f32,
    },
    Interact {
        object: StableSimId,
    },
    Revive,
    Fetch {
        item: ItemId,
        location: [f32; 3],
    },
}

impl CompanionOrder {
    fn to_ai_command(self) -> CompanionCommand {
        match self {
            Self::Follow => CompanionCommand::FollowLeader,
            Self::Hold { anchor } => CompanionCommand::HoldPosition(Vec3::from_array(anchor)),
            Self::MoveTo { destination } => {
                CompanionCommand::MoveToLocation(Vec3::from_array(destination))
            }
            Self::Attack { target } => CompanionCommand::FocusTarget(EntityId(target.0)),
            Self::Guard { anchor, .. } => CompanionCommand::HoldPosition(Vec3::from_array(anchor)),
            Self::Interact { object } => CompanionCommand::InteractObject(EntityId(object.0)),
            Self::Revive => CompanionCommand::ReviveLeader,
            Self::Fetch { location, .. } => {
                CompanionCommand::MoveToLocation(Vec3::from_array(location))
            }
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Follow => 0,
            Self::Hold { .. } => 1,
            Self::MoveTo { .. } => 2,
            Self::Attack { .. } => 3,
            Self::Guard { .. } => 4,
            Self::Interact { .. } => 5,
            Self::Revive => 6,
            Self::Fetch { .. } => 7,
        }
    }
}

/// Roster record tracking a companion's recruitment status, formation slot, and active order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompanionRosterEntry {
    pub companion_id: StableSimId,
    pub leader_id: StableSimId,
    pub name: String,
    pub recruited: bool,
    pub slot_index: usize,
    pub stance: CompanionStance,
    pub formation: SquadFormation,
    pub active_order: CompanionOrder,
    pub recruited_at_tick: u64,
}

impl CompanionRosterEntry {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.companion_id.0);
        hasher.write_u64(self.leader_id.0);
        hasher.write_bytes(self.name.as_bytes());
        hasher.write_bool(self.recruited);
        hasher.write_u32(self.slot_index as u32);
        hasher.write_u8(self.stance as u8);
        hasher.write_u8(self.formation as u8);
        hasher.write_u8(self.active_order.tag());
        hasher.write_u64(self.recruited_at_tick);
    }
}

/// Resource managing companion recruitment, dismissal, and contiguous formation slot indices.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CompanionRoster {
    entries: BTreeMap<StableSimId, CompanionRosterEntry>,
}

impl CompanionRoster {
    /// Creates an empty [`CompanionRoster`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Recruits `companion_id` under `leader_id` and assigns deterministic contiguous slot indices.
    pub fn recruit(
        &mut self,
        companion_id: StableSimId,
        leader_id: StableSimId,
        name: impl Into<String>,
        formation: SquadFormation,
        tick: u64,
    ) -> Result<CompanionRosterEntry, NpcSocietyError> {
        if let Some(existing) = self.entries.get(&companion_id)
            && existing.recruited
        {
            return Err(NpcSocietyError::CompanionAlreadyRecruited(companion_id));
        }
        let entry = CompanionRosterEntry {
            companion_id,
            leader_id,
            name: name.into(),
            recruited: true,
            slot_index: 0,
            stance: CompanionStance::Neutral,
            formation,
            active_order: CompanionOrder::Follow,
            recruited_at_tick: tick,
        };
        self.entries.insert(companion_id, entry);
        self.recompute_slots_for_leader(leader_id);
        Ok(self.entries[&companion_id].clone())
    }

    /// Dismisses `companion_id` and compacts formation slots for remaining active companions.
    pub fn dismiss(
        &mut self,
        companion_id: StableSimId,
    ) -> Result<CompanionRosterEntry, NpcSocietyError> {
        let leader_id = {
            let entry = self
                .entries
                .get_mut(&companion_id)
                .ok_or(NpcSocietyError::UnknownCompanion(companion_id))?;
            if !entry.recruited {
                return Err(NpcSocietyError::CompanionNotRecruited(companion_id));
            }
            entry.recruited = false;
            entry.active_order = CompanionOrder::Hold { anchor: [0.0; 3] };
            entry.leader_id
        };
        self.recompute_slots_for_leader(leader_id);
        Ok(self.entries[&companion_id].clone())
    }

    /// Returns a roster entry by `companion_id`.
    #[must_use]
    pub fn get(&self, companion_id: StableSimId) -> Option<&CompanionRosterEntry> {
        self.entries.get(&companion_id)
    }

    /// Returns the number of actively recruited companions for `leader_id`.
    #[must_use]
    pub fn active_squad_size(&self, leader_id: StableSimId) -> usize {
        self.entries
            .values()
            .filter(|e| e.recruited && e.leader_id == leader_id)
            .count()
    }

    fn recompute_slots_for_leader(&mut self, leader_id: StableSimId) {
        let active_ids: Vec<StableSimId> = self
            .entries
            .iter()
            .filter(|(_, e)| e.recruited && e.leader_id == leader_id)
            .map(|(&id, _)| id)
            .collect();
        for (slot, cid) in active_ids.into_iter().enumerate() {
            if let Some(e) = self.entries.get_mut(&cid) {
                e.slot_index = slot;
            }
        }
    }

    /// Feeds canonical roster state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.entries.len() as u32);
        for entry in self.entries.values() {
            entry.hash_into(hasher);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this companion roster.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Resource providing the squad leader's kinematic & downed state to [`step_companions_120hz_system`].
#[derive(Resource, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LeaderActorState {
    pub leader_id: StableSimId,
    pub state: LeaderState,
}

impl Default for LeaderActorState {
    fn default() -> Self {
        Self {
            leader_id: StableSimId(1),
            state: LeaderState::default(),
        }
    }
}

impl LeaderActorState {
    /// Creates a new [`LeaderActorState`].
    #[must_use]
    pub fn new(
        leader_id: StableSimId,
        position: [f32; 3],
        yaw_radians: f32,
        speed_mps: f32,
        downed: bool,
    ) -> Self {
        Self {
            leader_id,
            state: LeaderState::new(
                EntityId(leader_id.0),
                Vec3::from_array(position),
                yaw_radians,
                speed_mps,
                downed,
            ),
        }
    }

    /// Feeds canonical leader actor state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.leader_id.0);
        hasher.write_u64(self.state.entity_id.0);
        hasher.write_f32(self.state.position.x);
        hasher.write_f32(self.state.position.y);
        hasher.write_f32(self.state.position.z);
        hasher.write_f32(self.state.yaw_radians);
        hasher.write_f32(self.state.speed_mps);
        hasher.write_bool(self.state.downed);
    }

    /// Computes canonical FNV-1a 64-bit digest of this leader actor state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Events emitted by the companion subsystem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CompanionEvent {
    Recruited {
        companion: StableSimId,
        leader: StableSimId,
        slot_index: usize,
        tick: u64,
    },
    Dismissed {
        companion: StableSimId,
        leader: StableSimId,
        tick: u64,
    },
    OrderIssued {
        companion: StableSimId,
        order: CompanionOrder,
        tick: u64,
    },
    ReviveStarted {
        companion: StableSimId,
        leader: StableSimId,
        tick: u64,
    },
    ReviveCompleted {
        companion: StableSimId,
        leader: StableSimId,
        tick: u64,
    },
    FetchArrived {
        companion: StableSimId,
        item: ItemId,
        tick: u64,
    },
    CatchUpTeleported {
        companion: StableSimId,
        position: [f32; 3],
        tick: u64,
    },
}

/// ECS companion controller wrapping `foreplay_ai::companion::CompanionController` and a
/// 24-slot [`SimInventory`] companion pack.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompanionController {
    pub companion_id: StableSimId,
    pub leader_id: StableSimId,
    pub recruited: bool,
    pub order: CompanionOrder,
    pub previous_order: Option<CompanionOrder>,
    pub inner: AiCompanionController,
    /// 24-slot companion pack inventory (`SimInventory`).
    pub pack: SimInventory,
    /// Known world positions for `Attack` / `Interact` targets.
    pub target_positions: BTreeMap<StableSimId, [f32; 3]>,
    pub path_obstructed: bool,
    pub last_output: Option<CompanionTickOutput>,
}

impl CompanionController {
    /// Creates a new companion controller at `position` with a 24-slot [`SimInventory`] pack.
    #[must_use]
    pub fn new(
        companion_id: StableSimId,
        leader_id: StableSimId,
        position: [f32; 3],
        formation: SquadFormation,
        slot_index: usize,
        squad_size: usize,
    ) -> Self {
        Self {
            companion_id,
            leader_id,
            recruited: true,
            order: CompanionOrder::Follow,
            previous_order: None,
            inner: AiCompanionController::new(
                Vec3::from_array(position),
                formation,
                slot_index,
                squad_size,
            ),
            pack: SimInventory::new(COMPANION_PACK_SLOTS, DEFAULT_COMPANION_PACK_WEIGHT),
            target_positions: BTreeMap::new(),
            path_obstructed: false,
            last_output: None,
        }
    }

    /// Issues a [`CompanionOrder`] and synchronizes the wrapped `foreplay_ai::companion` command.
    pub fn issue_order(&mut self, order: CompanionOrder) {
        self.previous_order = None;
        self.order = order;
        self.inner.issue_command(order.to_ai_command());
    }

    /// Marks this companion as recruited under `leader_id` with assigned formation slot.
    pub fn set_recruited(
        &mut self,
        leader_id: StableSimId,
        formation: SquadFormation,
        slot_index: usize,
        squad_size: usize,
    ) {
        self.leader_id = leader_id;
        self.recruited = true;
        self.inner.set_formation(formation, slot_index, squad_size);
        self.issue_order(CompanionOrder::Follow);
    }

    /// Marks this companion as dismissed and holds current position.
    pub fn set_dismissed(&mut self) {
        self.recruited = false;
        let anchor = self.inner.position.to_array();
        self.issue_order(CompanionOrder::Hold { anchor });
    }

    /// Stores `quantity` of `item` into the companion's 24-slot pack.
    pub fn store_in_pack(
        &mut self,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
    ) -> Result<(), NpcSocietyError> {
        self.pack.add(item, quantity, catalog)?;
        Ok(())
    }

    /// Retrieves `quantity` of `item` from the companion's 24-slot pack.
    pub fn take_from_pack(&mut self, item: ItemId, quantity: u32) -> Result<(), NpcSocietyError> {
        self.pack.remove(item, quantity)?;
        Ok(())
    }

    /// Current companion world position `[x, y, z]`.
    #[must_use]
    pub fn position(&self) -> [f32; 3] {
        self.inner.position.to_array()
    }

    /// Current downed-leader revive progress in `0.0..=1.0`.
    #[must_use]
    pub const fn revive_progress(&self) -> f32 {
        self.inner.revive_progress
    }

    /// Advances this companion by one fixed `dt` step (typically `1.0 / 120.0`).
    pub fn step_tick(
        &mut self,
        dt: f32,
        tick: u64,
        leader: &LeaderState,
    ) -> (CompanionTickOutput, Vec<CompanionEvent>) {
        let mut events = Vec::new();
        let focus_target_position = match self.order {
            CompanionOrder::Attack { target } => self
                .target_positions
                .get(&target)
                .map(|p| Vec3::from_array(*p)),
            _ => None,
        };
        let interact_object_position = match self.order {
            CompanionOrder::Interact { object } => self
                .target_positions
                .get(&object)
                .map(|p| Vec3::from_array(*p)),
            _ => None,
        };
        let env = CompanionEnvironmentSample {
            focus_target_position,
            interact_object_position,
            path_obstructed: self.path_obstructed,
        };

        let safe_dt = finite_nonneg_f32(dt);
        let out = self.inner.step_kinematic(safe_dt, leader, &env);
        self.last_output = Some(out);

        if out.preempted_for_revive {
            self.previous_order = Some(self.order);
            self.order = CompanionOrder::Revive;
            events.push(CompanionEvent::ReviveStarted {
                companion: self.companion_id,
                leader: StableSimId(leader.entity_id.0),
                tick,
            });
        } else if !leader.downed && self.order == CompanionOrder::Revive {
            self.order = self.previous_order.take().unwrap_or(CompanionOrder::Follow);
        }

        if out.revive_completed {
            events.push(CompanionEvent::ReviveCompleted {
                companion: self.companion_id,
                leader: StableSimId(leader.entity_id.0),
                tick,
            });
        }

        if out.teleported {
            events.push(CompanionEvent::CatchUpTeleported {
                companion: self.companion_id,
                position: self.inner.position.to_array(),
                tick,
            });
        }

        if let CompanionOrder::Fetch { item, .. } = self.order
            && out.at_target
        {
            events.push(CompanionEvent::FetchArrived {
                companion: self.companion_id,
                item,
                tick,
            });
        }

        (out, events)
    }

    /// Feeds canonical companion controller and 24-slot pack state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.companion_id.0);
        hasher.write_u64(self.leader_id.0);
        hasher.write_bool(self.recruited);
        hasher.write_u8(self.order.tag());
        for c in self.inner.position.to_array() {
            hasher.write_f32(c);
        }
        for c in self.inner.velocity.to_array() {
            hasher.write_f32(c);
        }
        hasher.write_f32(self.inner.current_speed_mps);
        hasher.write_f32(self.inner.revive_progress);
        hasher.write_bool(self.inner.catchup_active);
        hasher.write_u32(self.inner.slot_index as u32);
        hasher.write_u32(self.inner.squad_size as u32);
        hasher.write_u32(self.pack.max_slots as u32);
        hasher.write_u32(self.pack.slots.len() as u32);
        for stack in &self.pack.slots {
            hasher.write_u32(stack.item.0);
            hasher.write_u32(stack.quantity);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this companion controller.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Bevy ECS 120 Hz system stepping all recruited [`CompanionController`]s in [`StableSimId`] order.
pub fn step_companions_120hz_system(
    clock: Res<SimClock>,
    leader: Res<LeaderActorState>,
    roster: Res<CompanionRoster>,
    mut events: ResMut<SimEventQueue<CompanionEvent>>,
    mut companions: Query<(&StableSimId, &mut CompanionController)>,
) {
    let dt = clock.dt_secs() as f32;
    let squad_size = roster.active_squad_size(leader.leader_id).max(1);

    let mut ordered_ids: Vec<StableSimId> = companions.iter().map(|(id, _)| *id).collect();
    ordered_ids.sort();

    for cid in ordered_ids {
        if let Some((_, mut ctrl)) = companions.iter_mut().find(|(id, _)| **id == cid) {
            if let Some(entry) = roster.get(cid) {
                ctrl.recruited = entry.recruited;
                if entry.recruited {
                    ctrl.inner
                        .set_formation(entry.formation, entry.slot_index, squad_size);
                }
            }
            if !ctrl.recruited {
                continue;
            }
            let (_, evs) = ctrl.step_tick(dt, clock.tick, &leader.state);
            for ev in evs {
                events.push(ev);
            }
        }
    }
}

// ============================================================================
// Canonical World-Level NPC & Society Digest
// ============================================================================

/// Computes a canonical FNV-1a 64-bit digest across all `npc_society` resources and entity
/// components in `world`, strictly sorted by [`StableSimId`].
#[must_use]
pub fn compute_npc_society_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(rep) = world.get_resource::<ReputationLedger>() {
        h.write_u8(1);
        rep.hash_into(&mut h);
    } else {
        h.write_u8(0);
    }

    if let Some(reg) = world.get_resource::<SocietySmartObjectRegistry>() {
        h.write_u8(1);
        h.write_u64(reg.digest());
    } else {
        h.write_u8(0);
    }

    if let Some(roster) = world.get_resource::<CompanionRoster>() {
        h.write_u8(1);
        roster.hash_into(&mut h);
    } else {
        h.write_u8(0);
    }

    if let Some(env) = world.get_resource::<SocietyWorldEnv>() {
        h.write_u8(1);
        h.write_f32(env.hour_of_day);
        h.write_u32(env.day);
        h.write_u8(env.season as u8);
        h.write_bool(env.weather_shelter_required);
    } else {
        h.write_u8(0);
    }

    if let Some(leader) = world.get_resource::<LeaderActorState>() {
        h.write_u8(1);
        leader.hash_into(&mut h);
    } else {
        h.write_u8(0);
    }

    let mut ids: Vec<StableSimId> = {
        let mut q = world.query::<&StableSimId>();
        q.iter(world).copied().collect()
    };
    ids.sort();

    h.write_u32(ids.len() as u32);
    for id in ids {
        h.write_u64(id.0);

        let perc_digest = {
            let mut q = world.query::<(&StableSimId, &EnhancedPerceptionAgent)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, p)| p.digest())
        };
        h.write_bool(perc_digest.is_some());
        if let Some(d) = perc_digest {
            h.write_u64(d);
        }

        let routine_digest = {
            let mut q = world.query::<(&StableSimId, &NpcRoutineAgent)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, r)| r.digest())
        };
        h.write_bool(routine_digest.is_some());
        if let Some(d) = routine_digest {
            h.write_u64(d);
        }

        let companion_digest = {
            let mut q = world.query::<(&StableSimId, &CompanionController)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, c)| c.digest())
        };
        h.write_bool(companion_digest.is_some());
        if let Some(d) = companion_digest {
            h.write_u64(d);
        }

        let stolen_digest = {
            let mut q = world.query::<(&StableSimId, &StolenInventoryTags)>();
            q.iter(world).find(|(sid, _)| **sid == id).map(|(_, s)| {
                let mut sh = SimHasher::new();
                s.hash_into(&mut sh);
                sh.finish()
            })
        };
        h.write_bool(stolen_digest.is_some());
        if let Some(d) = stolen_digest {
            h.write_u64(d);
        }
    }

    h.finish()
}

// ============================================================================
// Geometry & Hashing Helpers
// ============================================================================

const fn alertness_tag(tier: AlertnessTier) -> u8 {
    match tier {
        AlertnessTier::Unaware => 0,
        AlertnessTier::Suspicious => 1,
        AlertnessTier::Alerted => 2,
        AlertnessTier::Combat => 3,
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    normalize3_safe(v, [0.0, 0.0, 1.0])
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::SimItemDef;
    use bevy_ecs::prelude::Schedule;
    use foreplay_ai::living_routines::{RoutineBlock, SmartObjectAffordance};

    #[test]
    fn reputation_tiers_vendor_bps_and_decay_toward_neutral() {
        let mut ledger = ReputationLedger::with_decay_config(240, 120, 10);
        let player = StableSimId(1);
        let guild = FactionId(7);

        assert_eq!(ledger.tier(player, guild), ReputationTier::Neutral);
        assert_eq!(ledger.vendor_price_multiplier_bps(player, guild), 10_000);

        // Climb through Friendly -> Honored -> Exalted.
        let ev1 = ledger
            .adjust_reputation(player, guild, 150, 10)
            .expect("should cross to Friendly");
        assert_eq!(ev1.previous_tier, ReputationTier::Neutral);
        assert_eq!(ev1.new_tier, ReputationTier::Friendly);
        assert_eq!(ledger.vendor_price_multiplier_bps(player, guild), 9_500);

        let ev2 = ledger
            .adjust_reputation(player, guild, 200, 20)
            .expect("should cross to Honored");
        assert_eq!(ev2.new_tier, ReputationTier::Honored);
        assert_eq!(ledger.vendor_price_multiplier_bps(player, guild), 9_000);

        let ev3 = ledger
            .adjust_reputation(player, guild, 1_500, 30)
            .expect("should clamp at MAX and cross to Exalted");
        assert_eq!(ev3.new_tier, ReputationTier::Exalted);
        assert_eq!(ledger.score(player, guild), MAX_REPUTATION_SCORE);
        assert_eq!(ledger.vendor_price_multiplier_bps(player, guild), 8_500);
        assert_eq!(apply_reputation_price_bps(100, ReputationTier::Exalted), 85);

        // Drop to Unfriendly -> Hated.
        ledger.set_reputation(player, guild, -150, 40);
        assert_eq!(ledger.tier(player, guild), ReputationTier::Unfriendly);
        assert_eq!(ledger.vendor_price_multiplier_bps(player, guild), 12_000);
        assert_eq!(
            apply_reputation_price_bps(100, ReputationTier::Unfriendly),
            120
        );

        // Cooldown holds score steady for 240 ticks, then decays toward 0.
        assert!(ledger.step_decay(240, 280).is_empty());
        assert_eq!(ledger.score(player, guild), -150);

        // Advance 6 * 120 ticks -> +60 toward neutral => -90 (Neutral!).
        let decay_events = ledger.step_decay(720, 1_000);
        assert_eq!(ledger.score(player, guild), -90);
        assert_eq!(decay_events.len(), 1);
        assert_eq!(decay_events[0].previous_tier, ReputationTier::Unfriendly);
        assert_eq!(decay_events[0].new_tier, ReputationTier::Neutral);

        // Decay clamps cleanly at 0 and never overshoots into positive scores.
        ledger.step_decay(10_000, 11_000);
        assert_eq!(ledger.score(player, guild), 0);
    }

    #[test]
    fn perception_weather_crouch_weapon_drawn_and_squad_alert() {
        let guard_faction = FactionId(1);
        let bandit_faction = FactionId(2);
        let mut factions = FactionMatrix::new();
        factions.set_standing_symmetric(
            guard_faction,
            bandit_faction,
            AffiliationStanding::Hostile,
        );

        let guard_a_id = StableSimId(10);
        let guard_b_id = StableSimId(11);
        let guard_far_id = StableSimId(12);
        let thief_id = StableSimId(99);

        let mut guard_a =
            EnhancedPerceptionAgent::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], guard_faction, 5);
        let mut guard_b =
            EnhancedPerceptionAgent::new([8.0, 0.0, 0.0], [0.0, 0.0, -1.0], guard_faction, 5);
        let mut guard_far =
            EnhancedPerceptionAgent::new([50.0, 0.0, 0.0], [0.0, 0.0, -1.0], guard_faction, 5);

        // Compare conspicuity: stealthy crouch in fog/dark vs. standing weapon drawn in daylight.
        let stealthy = StealthProfile {
            crouching: true,
            light_level: 0.25,
            weather_visibility_mult: 0.45,
            weather_noise_floor: 0.35,
            weapon_drawn: false,
            speed_mps: 1.5,
        };
        let overt = StealthProfile {
            crouching: false,
            light_level: 1.0,
            weather_visibility_mult: 1.0,
            weather_noise_floor: 0.0,
            weapon_drawn: true,
            speed_mps: 4.5,
        };
        let (gain_stealth, _) =
            guard_a.sample_target_detectability([0.0, 0.0, 10.0], &stealthy, false);
        let (gain_overt, _) = guard_a.sample_target_detectability([0.0, 0.0, 10.0], &overt, false);
        assert!(gain_overt > gain_stealth * 4.0);

        // Peripheral vs foveal cone check: same distance, foveal yields higher gain than peripheral.
        let (gain_foveal, vis_foveal) =
            guard_a.sample_target_detectability([0.0, 0.0, 10.0], &overt, false);
        let (gain_periph, vis_periph) =
            guard_a.sample_target_detectability([8.66, 0.0, 5.0], &overt, false);
        assert!(vis_foveal && vis_periph);
        assert!(gain_foveal > gain_periph);

        // Non-8Hz tick does not evaluate.
        guard_a.push_stimulus(EnhancedPerceptionStimulus {
            target: thief_id,
            target_faction: bandit_faction,
            position: [0.0, 0.0, 8.0],
            occluded: false,
            stealth: overt,
            force_suspicious: false,
        });
        assert!(guard_a.step_8hz(14, guard_a_id, &factions).is_empty());

        // Evaluate across two 8 Hz steps (tick 15 and tick 30) to reach Alerted.
        let ev15 = guard_a.step_8hz(15, guard_a_id, &factions);
        assert!(!ev15.is_empty());
        guard_a.push_stimulus(EnhancedPerceptionStimulus {
            target: thief_id,
            target_faction: bandit_faction,
            position: [0.0, 0.0, 7.0],
            occluded: false,
            stealth: overt,
            force_suspicious: false,
        });
        guard_a.step_8hz(30, guard_a_id, &factions);
        assert!(guard_a.memory.alertness >= AlertnessTier::Alerted);
        assert!(
            guard_a
                .last_known_targets
                .get(&thief_id)
                .is_some_and(|lkt| lkt.weapon_drawn_observed)
        );

        // Propagate squad alert: guard_b (8m away) receives LastKnownTarget, guard_far (50m away) does not.
        let mut squad = vec![
            (guard_a_id, &mut guard_a),
            (guard_b_id, &mut guard_b),
            (guard_far_id, &mut guard_far),
        ];
        let shared = share_squad_alert(30, &factions, &mut squad);
        assert_eq!(shared.len(), 1);
        assert_eq!(shared[0].sender, guard_a_id);
        assert_eq!(shared[0].recipient, guard_b_id);
        assert_eq!(shared[0].last_known_pos, [0.0, 0.0, 7.0]);
        assert_eq!(guard_b.memory.alertness, AlertnessTier::Alerted);
        assert_eq!(
            guard_b
                .last_known_targets
                .get(&thief_id)
                .and_then(|l| l.shared_from),
            Some(guard_a_id)
        );
        assert_eq!(guard_far.memory.alertness, AlertnessTier::Unaware);
    }

    #[test]
    fn unseen_vs_witnessed_theft_bounty_and_surrender() {
        let town = FactionId(3);
        let thief = StableSimId(100);
        let guard_id = StableSimId(200);
        let chalice = ItemId(42);

        let guard_perc = EnhancedPerceptionAgent::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], town, 1);
        let mut rep = ReputationLedger::new();
        let mut stolen_tags = StolenInventoryTags::default();

        // 1. Unseen theft behind the guard (and occluded) succeeds silently.
        let unseen_input = TheftAttemptInput {
            incident_id: 1,
            perpetrator: thief,
            item: Some(chalice),
            ownership: OwnedItemTag {
                owner_faction: town,
                value_gold: 120,
            },
            severity: TheftSeverity::Larceny,
            position: [0.0, 0.0, -5.0],
            stealth: StealthProfile {
                crouching: true,
                light_level: 0.3,
                weather_visibility_mult: 1.0,
                weather_noise_floor: 0.2,
                weapon_drawn: false,
                speed_mps: 0.0,
            },
            occluded_for_all: true,
        };
        let unseen = evaluate_theft_attempt(
            120,
            &unseen_input,
            &[TheftWitnessCandidate {
                witness_id: guard_id,
                perception: &guard_perc,
                occluded: true,
            }],
            &mut rep,
            Some(&mut stolen_tags),
        );
        assert!(unseen.succeeded);
        assert!(!unseen.witnessed);
        assert!(unseen.witness_events.is_empty());
        assert_eq!(rep.bounty(thief, town), 0);
        assert!(!rep.has_crime_flag(thief, town));
        assert!(!is_sellable_to_lawful_vendor(unseen.stolen_marker.as_ref()));
        assert!(!stolen_tags.can_sell_to_vendor(chalice, false));
        assert!(stolen_tags.can_sell_to_vendor(chalice, true));

        // 2. Witnessed theft in front of the guard triggers CrimeWitnessed + bounty + reaction.
        let witnessed_input = TheftAttemptInput {
            incident_id: 2,
            perpetrator: thief,
            item: Some(chalice),
            ownership: OwnedItemTag {
                owner_faction: town,
                value_gold: 120,
            },
            severity: TheftSeverity::Larceny,
            position: [0.0, 0.0, 5.0],
            stealth: StealthProfile::default(),
            occluded_for_all: false,
        };
        let mut witnessed = evaluate_theft_attempt(
            240,
            &witnessed_input,
            &[TheftWitnessCandidate {
                witness_id: guard_id,
                perception: &guard_perc,
                occluded: false,
            }],
            &mut rep,
            Some(&mut stolen_tags),
        );
        assert!(!witnessed.succeeded);
        assert!(witnessed.witnessed);
        assert_eq!(witnessed.witness_events.len(), 1);
        assert_eq!(
            witnessed.witness_events[0].reaction,
            TheftReaction::CallGuards
        );
        assert!(rep.has_crime_flag(thief, town));
        assert_eq!(rep.bounty(thief, town), 160);
        assert_eq!(rep.score(thief, town), -80);

        // 3. Armed robbery escalates immediately to Attack.
        let robbery_input = TheftAttemptInput {
            incident_id: 3,
            stealth: StealthProfile {
                weapon_drawn: true,
                ..StealthProfile::default()
            },
            ..witnessed_input
        };
        let robbery = evaluate_theft_attempt(
            360,
            &robbery_input,
            &[TheftWitnessCandidate {
                witness_id: guard_id,
                perception: &guard_perc,
                occluded: false,
            }],
            &mut rep,
            None,
        );
        assert_eq!(
            robbery.witness_events[0].severity,
            TheftSeverity::ArmedRobbery
        );
        assert_eq!(robbery.witness_events[0].reaction, TheftReaction::Attack);

        // 4. Surrender & pay fine clears bounty, crime flag, and stolen tag.
        let mut wallet = Wallet::new(500);
        let paid = resolve_theft_surrender(
            &mut witnessed.incident,
            &mut rep,
            &mut wallet,
            Some(&mut stolen_tags),
        )
        .expect("wallet has enough gold to clear bounty");
        assert_eq!(paid, 430);
        assert_eq!(wallet.currency, 70);
        assert!(!rep.has_crime_flag(thief, town));
        assert_eq!(rep.bounty(thief, town), 0);
        assert!(witnessed.incident.resolved);
        assert!(stolen_tags.can_sell_to_vendor(chalice, false));
    }

    #[test]
    fn routine_interruption_weather_shelter_and_lease_expiry_resume() {
        let mut world = World::new();
        world.insert_resource(SimClock::default());
        world.insert_resource(SocietyWorldEnv {
            hour_of_day: 9.0,
            day: 1,
            season: Season::Autumn,
            weather_shelter_required: false,
            hours_per_tick: 0.0,
        });

        let mut reg = SmartObjectAffordanceRegistry::new();
        reg.register(SmartObjectAffordance::new(
            1,
            "anvil",
            Vec3::new(2.0, 0.0, 0.0),
            1,
            10.0,
            10, // short 10-tick lease to verify deadlock-free expiry
        ));
        reg.register(SmartObjectAffordance::new(
            2,
            "shelter",
            Vec3::new(-4.0, 0.0, 0.0),
            2,
            15.0,
            60,
        ));
        world.insert_resource(SocietySmartObjectRegistry { registry: reg });
        world.insert_resource(SimEventQueue::<RoutineEvent>::new());

        let smith_id = StableSimId(50);
        let mut smith = NpcRoutineAgent::new(smith_id, Chronotype::Diurnal, 1, [0.0, 0.0, 0.0]);
        smith.schedule.add_block(RoutineBlock {
            id: "forge_iron".to_string(),
            start_hour: 7.0,
            end_hour: 18.0,
            channel: ActionChannel::Locomotion,
            desired_affordance: Some("anvil".to_string()),
            base_utility: 12.0,
            preferred_seasons: vec![],
        });
        world.spawn((smith_id, smith));

        let mut schedule = Schedule::default();
        schedule.add_systems(step_npc_routines_system);

        // Ticks 1-2: acquires anvil lease (expires at tick 11) and commits "forge_iron" after 1-tick hesitation.
        for _ in 0..2 {
            world.resource_mut::<SimClock>().advance();
            schedule.run(&mut world);
        }
        {
            let mut q = world.query::<&NpcRoutineAgent>();
            let agent = q.single(&world).expect("single smith");
            assert_eq!(
                agent
                    .arbiter
                    .active_action(ActionChannel::Locomotion)
                    .map(|a| a.action_id.as_str()),
                Some("forge_iron")
            );
            assert_eq!(agent.active_reservation.map(|r| r.object_id), Some(1));
        }

        // Advance to tick 11: anvil lease expires without deadlock and is cleanly re-acquired.
        for _ in 0..9 {
            world.resource_mut::<SimClock>().advance();
            schedule.run(&mut world);
        }
        let events_after_expiry: Vec<RoutineEvent> = world
            .resource_mut::<SimEventQueue<RoutineEvent>>()
            .drain()
            .collect();
        assert!(events_after_expiry.iter().any(|e| matches!(
            e,
            RoutineEvent::SmartObjectLeaseExpired { object_id: 1, .. }
        )));

        // Trigger weather storm: interrupts routine, releases anvil, acquires shelter.
        world
            .resource_mut::<SocietyWorldEnv>()
            .weather_shelter_required = true;
        world.resource_mut::<SimClock>().advance();
        schedule.run(&mut world);
        {
            let mut q = world.query::<&NpcRoutineAgent>();
            let agent = q.single(&world).expect("single smith");
            assert!(agent.is_interrupted());
            assert_eq!(
                agent.top_interrupt().map(|i| i.reason),
                Some(RoutineInterruptReason::WeatherShelter)
            );
            assert_eq!(agent.active_reservation.map(|r| r.object_id), Some(2));
            assert_eq!(
                agent
                    .arbiter
                    .active_action(ActionChannel::Locomotion)
                    .map(|a| a.action_id.as_str()),
                Some("seek_weather_shelter")
            );
        }

        // Clear storm: interrupt pops and smith resumes "forge_iron" (after 1-tick hesitation).
        world
            .resource_mut::<SocietyWorldEnv>()
            .weather_shelter_required = false;
        for _ in 0..2 {
            world.resource_mut::<SimClock>().advance();
            schedule.run(&mut world);
        }
        {
            let mut q = world.query::<&NpcRoutineAgent>();
            let agent = q.single(&world).expect("single smith");
            assert!(!agent.is_interrupted());
            assert_eq!(
                agent
                    .arbiter
                    .active_action(ActionChannel::Locomotion)
                    .map(|a| a.action_id.as_str()),
                Some("forge_iron")
            );
            assert_eq!(agent.active_reservation.map(|r| r.object_id), Some(1));
        }
    }

    #[test]
    fn companion_orders_24slot_pack_revive_and_recruit_dismiss() {
        let leader_id = StableSimId(1);
        let comp_a_id = StableSimId(10);
        let comp_b_id = StableSimId(11);
        let potion = ItemId(9);

        let mut catalog = SimItemCatalog::new();
        catalog.register(SimItemDef {
            id: potion,
            max_stack: 5,
            weight: 0.5,
            equip_slot: None,
        });

        let mut roster = CompanionRoster::new();
        let entry_a = roster
            .recruit(comp_a_id, leader_id, "Lyra", SquadFormation::Wedge, 0)
            .expect("recruit comp A");
        let entry_b = roster
            .recruit(comp_b_id, leader_id, "Bram", SquadFormation::Wedge, 0)
            .expect("recruit comp B");
        assert_eq!(entry_a.slot_index, 0);
        assert_eq!(entry_b.slot_index, 1);
        assert_eq!(roster.active_squad_size(leader_id), 2);

        let mut world = World::new();
        world.insert_resource(SimClock::default());
        world.insert_resource(LeaderActorState::new(
            leader_id,
            [0.0, 0.0, 0.0],
            0.0,
            0.0,
            false,
        ));
        world.insert_resource(roster);
        world.insert_resource(SimEventQueue::<CompanionEvent>::new());

        let mut ctrl_a = CompanionController::new(
            comp_a_id,
            leader_id,
            [-1.0, 0.0, 1.0],
            SquadFormation::Wedge,
            0,
            2,
        );
        assert_eq!(ctrl_a.pack.max_slots, 24);
        ctrl_a
            .store_in_pack(potion, 12, &catalog)
            .expect("store 12 potions in 24-slot pack");
        assert_eq!(ctrl_a.pack.count(potion), 12);

        let mut ctrl_b = CompanionController::new(
            comp_b_id,
            leader_id,
            [2.0, 0.0, 2.0],
            SquadFormation::Wedge,
            1,
            2,
        );
        ctrl_b.issue_order(CompanionOrder::Hold {
            anchor: [5.0, 0.0, 5.0],
        });

        world.spawn((comp_a_id, ctrl_a));
        world.spawn((comp_b_id, ctrl_b));

        let mut schedule = Schedule::default();
        schedule.add_systems(step_companions_120hz_system);

        // Down the leader: both companions preempt current order for Revive at 120 Hz.
        world.resource_mut::<LeaderActorState>().state.downed = true;
        for _ in 0..380 {
            world.resource_mut::<SimClock>().advance();
            schedule.run(&mut world);
        }
        let comp_events: Vec<CompanionEvent> = world
            .resource_mut::<SimEventQueue<CompanionEvent>>()
            .drain()
            .collect();
        assert!(comp_events.iter().any(|e| matches!(
            e,
            CompanionEvent::ReviveStarted { companion, .. } if *companion == comp_a_id
        )));
        assert!(comp_events.iter().any(|e| matches!(
            e,
            CompanionEvent::ReviveCompleted { companion, .. } if *companion == comp_a_id
        )));

        // Revive complete -> leader gets back up -> previous orders restore cleanly.
        world.resource_mut::<LeaderActorState>().state.downed = false;
        world.resource_mut::<SimClock>().advance();
        schedule.run(&mut world);
        {
            let mut q = world.query::<(&StableSimId, &CompanionController)>();
            for (id, c) in q.iter(&world) {
                if *id == comp_a_id {
                    assert_eq!(c.order, CompanionOrder::Follow);
                } else if *id == comp_b_id {
                    assert_eq!(
                        c.order,
                        CompanionOrder::Hold {
                            anchor: [5.0, 0.0, 5.0]
                        }
                    );
                }
            }
        }

        // Dismiss comp_a: comp_b compacts to slot 0.
        world
            .resource_mut::<CompanionRoster>()
            .dismiss(comp_a_id)
            .expect("dismiss comp A");
        assert_eq!(
            world
                .resource::<CompanionRoster>()
                .active_squad_size(leader_id),
            1
        );
        assert_eq!(
            world
                .resource::<CompanionRoster>()
                .get(comp_b_id)
                .map(|e| e.slot_index),
            Some(0)
        );
    }

    #[test]
    fn serde_round_trip_and_bit_exact_determinism() {
        fn build_and_run() -> (u64, String) {
            let mut world = World::new();
            world.insert_resource(SimClock::default());
            world.insert_resource(FactionMatrix::new());
            world.insert_resource(ReputationLedger::new());
            world.insert_resource(SocietyWorldEnv {
                hour_of_day: 10.0,
                day: 2,
                season: Season::Summer,
                weather_shelter_required: false,
                hours_per_tick: 1.0 / 3600.0,
            });
            let mut reg = SmartObjectAffordanceRegistry::new();
            reg.register(SmartObjectAffordance::new(
                10,
                "well",
                Vec3::new(1.0, 0.0, 1.0),
                2,
                8.0,
                30,
            ));
            world.insert_resource(SocietySmartObjectRegistry { registry: reg });
            world.insert_resource(LeaderActorState::new(
                StableSimId(1),
                [0.0, 0.0, 0.0],
                0.0,
                1.5,
                false,
            ));
            let mut roster = CompanionRoster::new();
            let _ = roster.recruit(
                StableSimId(20),
                StableSimId(1),
                "Aria",
                SquadFormation::Column,
                0,
            );
            world.insert_resource(roster);
            world.insert_resource(SimEventQueue::<ReputationTierChanged>::new());
            world.insert_resource(SimEventQueue::<PerceptionEvent>::new());
            world.insert_resource(SimEventQueue::<SquadAlertShared>::new());
            world.insert_resource(SimEventQueue::<RoutineEvent>::new());
            world.insert_resource(SimEventQueue::<CompanionEvent>::new());

            let npc_id = StableSimId(10);
            let mut routine = NpcRoutineAgent::new(npc_id, Chronotype::Diurnal, 1, [0.0; 3]);
            routine.schedule.add_block(RoutineBlock {
                id: "draw_water".to_string(),
                start_hour: 6.0,
                end_hour: 20.0,
                channel: ActionChannel::Locomotion,
                desired_affordance: Some("well".to_string()),
                base_utility: 9.0,
                preferred_seasons: vec![],
            });
            let mut perc =
                EnhancedPerceptionAgent::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], FactionId(1), 1);
            perc.push_stimulus(EnhancedPerceptionStimulus {
                target: StableSimId(99),
                target_faction: FactionId(2),
                position: [0.0, 0.0, 6.0],
                occluded: false,
                stealth: StealthProfile {
                    weapon_drawn: true,
                    ..StealthProfile::default()
                },
                force_suspicious: true,
            });
            world.spawn((npc_id, perc, routine));

            let comp_id = StableSimId(20);
            let comp = CompanionController::new(
                comp_id,
                StableSimId(1),
                [-2.0, 0.0, -2.0],
                SquadFormation::Column,
                0,
                1,
            );
            world.spawn((comp_id, comp));

            world.resource_mut::<ReputationLedger>().adjust_reputation(
                StableSimId(1),
                FactionId(1),
                125,
                0,
            );

            let mut schedule = Schedule::default();
            schedule.add_systems((
                step_reputation_decay_system,
                step_enhanced_perception_8hz_system,
                step_npc_routines_system,
                step_companions_120hz_system,
            ));

            for _ in 0..45 {
                world.resource_mut::<SimClock>().advance();
                schedule.run(&mut world);
            }

            let digest = compute_npc_society_digest(&mut world);
            let rep_json = serde_json::to_string(world.resource::<ReputationLedger>())
                .expect("serialize reputation");
            let rep_back: ReputationLedger =
                serde_json::from_str(&rep_json).expect("deserialize reputation");
            assert_eq!(
                rep_back.digest(),
                world.resource::<ReputationLedger>().digest()
            );

            let roster_json = serde_json::to_string(world.resource::<CompanionRoster>())
                .expect("serialize roster");
            let roster_back: CompanionRoster =
                serde_json::from_str(&roster_json).expect("deserialize roster");
            assert_eq!(
                roster_back.digest(),
                world.resource::<CompanionRoster>().digest()
            );

            (digest, format!("{rep_json}|{roster_json}"))
        }

        let (d1, json1) = build_and_run();
        let (d2, json2) = build_and_run();
        assert_eq!(d1, d2);
        assert_eq!(json1, json2);

        // Also verify serde round-trip on EnhancedPerceptionAgent, NpcRoutineAgent, and CompanionController.
        let perc = EnhancedPerceptionAgent::new([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], FactionId(2), 4);
        let perc_rt: EnhancedPerceptionAgent =
            serde_json::from_str(&serde_json::to_string(&perc).unwrap()).unwrap();
        assert_eq!(perc, perc_rt);
        assert_eq!(perc.digest(), perc_rt.digest());

        let routine = NpcRoutineAgent::new(StableSimId(8), Chronotype::Nocturnal, 5, [0.0; 3]);
        let routine_rt: NpcRoutineAgent =
            serde_json::from_str(&serde_json::to_string(&routine).unwrap()).unwrap();
        assert_eq!(routine, routine_rt);
        assert_eq!(routine.digest(), routine_rt.digest());

        let comp = CompanionController::new(
            StableSimId(9),
            StableSimId(1),
            [0.0; 3],
            SquadFormation::ProtectiveCircle,
            0,
            1,
        );
        let comp_rt: CompanionController =
            serde_json::from_str(&serde_json::to_string(&comp).unwrap()).unwrap();
        assert_eq!(comp, comp_rt);
        assert_eq!(comp.digest(), comp_rt.digest());
    }

    #[test]
    fn society_world_env_carries_day_when_narrowing_rounds_to_midnight() {
        let mut env = SocietyWorldEnv {
            hour_of_day: 23.99972152709961_f32,
            day: 5,
            season: Season::Spring,
            weather_shelter_required: false,
            hours_per_tick: 1.0_f32 / 3600.0_f32,
        };
        env.step_one_tick();
        assert_eq!(env.day, 6);
        assert_eq!(env.hour_of_day, 0.0);

        // Saturated day count does not wrap.
        let mut max_env = SocietyWorldEnv {
            hour_of_day: 23.99972152709961_f32,
            day: u32::MAX,
            season: Season::Winter,
            weather_shelter_required: false,
            hours_per_tick: 1.0_f32 / 3600.0_f32,
        };
        max_env.step_one_tick();
        assert_eq!(max_env.day, u32::MAX);
        assert_eq!(max_env.hour_of_day, 0.0);
    }

    /// Competing Wild Bet S1 (for `--release` head-to-head race & parity oracle):
    /// Single sorted pass + `f64` `dist_sq` + quiet alertness summary helper, linear `O(B * N)` scan.
    fn step_enhanced_perception_8hz_bet_s1(
        clock: Res<SimClock>,
        factions: Res<FactionMatrix>,
        mut perception_events: ResMut<SimEventQueue<PerceptionEvent>>,
        mut squad_events: ResMut<SimEventQueue<SquadAlertShared>>,
        mut scratch: Local<PerceptionBroadcastScratch>,
        mut observers: Query<(&StableSimId, &mut EnhancedPerceptionAgent)>,
    ) {
        if clock.tick == 0 || !clock.tick.is_multiple_of(PERCEPTION_CADENCE_TICKS) {
            return;
        }
        let mut pairs: Vec<(
            StableSimId,
            bevy_ecs::prelude::Mut<'_, EnhancedPerceptionAgent>,
        )> = observers.iter_mut().map(|(id, a)| (*id, a)).collect();
        pairs.sort_unstable_by_key(|(id, _)| *id);

        for (observer_id, agent) in &mut pairs {
            agent.step_8hz_with_scratch(
                clock.tick,
                *observer_id,
                &factions,
                &mut scratch.step_scratch,
                |ev| perception_events.push(ev),
            );
        }

        let n = pairs.len();
        if n < 2 {
            return;
        }
        scratch.broadcasts.clear();
        scratch.agent_meta.clear();
        for (idx, (sender_id, agent)) in pairs.iter().enumerate() {
            let pos = agent.memory.observer_pos;
            let finite = is_finite_vec3_f32(pos);
            scratch.agent_meta.push(AgentBroadcastMeta {
                pos,
                faction: agent.memory.faction,
                squad_id: agent.squad_id,
                finite,
            });
            if !finite || agent.memory.alertness < AlertnessTier::Alerted {
                continue;
            }
            let earshot_range = agent.config.squad_earshot_range;
            if !earshot_range.is_finite() || earshot_range < 0.0 {
                continue;
            }
            let Some(primary) = agent.memory.primary_target else {
                continue;
            };
            let Some(&lkt) = agent.last_known_targets.get(&primary) else {
                continue;
            };
            let range_f64 = f64::from(earshot_range);
            scratch.broadcasts.push(AlertSnapshot {
                sender_idx: idx as u32,
                sender: *sender_id,
                sender_pos: pos,
                sender_faction: agent.memory.faction,
                sender_squad: agent.squad_id,
                earshot_range,
                range_sq_f64: range_f64 * range_f64,
                lkt,
            });
        }
        let b_len = scratch.broadcasts.len();
        for b_idx in 0..b_len {
            let snap = scratch.broadcasts[b_idx];
            for (rec_idx, (rec_id, rec)) in pairs.iter_mut().enumerate() {
                if rec_idx as u32 == snap.sender_idx {
                    continue;
                }
                let meta = &scratch.agent_meta[rec_idx];
                if !meta.finite || !within_earshot_f64(meta.pos, snap.sender_pos, snap.range_sq_f64)
                {
                    continue;
                }
                if !is_allied_recipient(&snap, meta, &factions) {
                    continue;
                }
                apply_shared_alert(clock.tick, &snap, *rec_id, rec, &mut |ev| {
                    squad_events.push(ev);
                });
            }
        }
    }

    #[derive(Component)]
    struct ArchetypeTagA;
    #[derive(Component)]
    struct ArchetypeTagB;
    #[derive(Component)]
    struct ArchetypeTagC;

    #[test]
    fn perception_8hz_archetype_order_determinism() {
        let f0 = FactionId(1);
        let f1 = FactionId(2);
        let enemy = FactionId(9);

        let make_agents = || -> Vec<(StableSimId, EnhancedPerceptionAgent)> {
            let mut out = Vec::new();
            for i in 0..48usize {
                let id = StableSimId((i + 1) as u64);
                let pos = [(i % 8) as f32 * 5.0, 0.0, (i / 8) as f32 * 5.0];
                let faction = if i % 2 == 0 { f0 } else { f1 };
                let squad = ((i / 6) + 1) as u32;
                let mut agent = EnhancedPerceptionAgent::new(pos, [0.0, 0.0, 1.0], faction, squad);
                if i % 7 == 0 {
                    // Competing alert levels for the same target to test sender-order sensitivity.
                    let target = StableSimId(500 + (i % 3) as u64);
                    let mut meter = SuspicionMeter::default();
                    meter.apply_delta(70.0 + (i % 5) as f32 * 6.0, 15, &agent.config);
                    agent.suspicion_by_target.insert(target, meter);
                    agent.last_known_targets.insert(
                        target,
                        LastKnownTarget {
                            target,
                            position: [pos[0], 0.0, pos[2] + 4.0],
                            suspicion: meter.level,
                            alertness: meter.alertness,
                            observed_tick: 15,
                            shared_from: None,
                            weapon_drawn_observed: i % 2 == 0,
                        },
                    );
                    agent.memory.alertness = meter.alertness;
                    agent.memory.primary_target = Some(target);
                }
                if i % 5 == 1 {
                    agent.push_stimulus(EnhancedPerceptionStimulus {
                        target: StableSimId(500 + (i % 3) as u64),
                        target_faction: enemy,
                        position: [pos[0], 0.0, pos[2] + 6.0],
                        occluded: false,
                        stealth: StealthProfile {
                            weapon_drawn: true,
                            speed_mps: 2.5,
                            ..StealthProfile::default()
                        },
                        force_suspicious: false,
                    });
                }
                out.push((id, agent));
            }
            out
        };

        let run_world = |spawn_order: Vec<usize>, spawn_decoys: bool| {
            let mut world = World::new();
            let mut clock = SimClock::new(120);
            clock.tick = PERCEPTION_CADENCE_TICKS;
            world.insert_resource(clock);

            let mut factions = FactionMatrix::new();
            factions.set_standing_symmetric(f0, f1, AffiliationStanding::Allied);
            factions.set_standing_symmetric(f0, enemy, AffiliationStanding::Hostile);
            factions.set_standing_symmetric(f1, enemy, AffiliationStanding::Hostile);
            world.insert_resource(factions);
            world.insert_resource(SimEventQueue::<PerceptionEvent>::new());
            world.insert_resource(SimEventQueue::<SquadAlertShared>::new());

            let template = make_agents();
            let mut decoys = Vec::new();
            for (rank, idx) in spawn_order.into_iter().enumerate() {
                if spawn_decoys && rank % 3 == 0 {
                    let decoy = world
                        .spawn((
                            StableSimId(90_000 + rank as u64),
                            EnhancedPerceptionAgent::new([999.0; 3], [0.0, 0.0, 1.0], f0, 99),
                            ArchetypeTagC,
                        ))
                        .id();
                    decoys.push(decoy);
                }
                let (id, agent) = template[idx].clone();
                // Distribute across distinct ECS archetypes so Bevy archetype order diverges wildly.
                match rank % 4 {
                    0 => {
                        world.spawn((id, agent));
                    }
                    1 => {
                        world.spawn((id, agent, ArchetypeTagA));
                    }
                    2 => {
                        world.spawn((id, agent, ArchetypeTagB));
                    }
                    _ => {
                        world.spawn((id, agent, ArchetypeTagA, ArchetypeTagB));
                    }
                }
            }
            for decoy in decoys {
                world.despawn(decoy);
            }

            let mut schedule = Schedule::default();
            schedule.add_systems(step_enhanced_perception_8hz_system);

            for step in 0..3u64 {
                world.resource_mut::<SimClock>().tick = PERCEPTION_CADENCE_TICKS * (step + 1);
                schedule.run(&mut world);
            }

            type AgentDeterminismRow = (
                StableSimId,
                BTreeMap<StableSimId, SuspicionMeter>,
                BTreeMap<StableSimId, Option<StableSimId>>,
                u64,
            );
            let mut per_agent: Vec<AgentDeterminismRow> = world
                .query::<(&StableSimId, &EnhancedPerceptionAgent)>()
                .iter(&world)
                .map(|(id, a)| {
                    let shared_map = a
                        .last_known_targets
                        .iter()
                        .map(|(&tid, lkt)| (tid, lkt.shared_from))
                        .collect();
                    (*id, a.suspicion_by_target.clone(), shared_map, a.digest())
                })
                .collect();
            per_agent.sort_by_key(|(id, ..)| *id);

            let perc_events = world
                .resource::<SimEventQueue<PerceptionEvent>>()
                .as_slice()
                .to_vec();
            let squad_events = world
                .resource::<SimEventQueue<SquadAlertShared>>()
                .as_slice()
                .to_vec();
            (per_agent, perc_events, squad_events)
        };

        let forward: Vec<usize> = (0..48).collect();
        let reversed: Vec<usize> = (0..48).rev().collect();
        let shuffled: Vec<usize> = (0..48).map(|i| (i * 17 + 11) % 48).collect();

        let r_fwd = run_world(forward, false);
        let r_rev = run_world(reversed, true);
        let r_shuf = run_world(shuffled, true);

        assert!(!r_fwd.2.is_empty(), "expected active SquadAlertShared events");
        assert_eq!(r_fwd.0, r_rev.0, "agent suspicion/shared_from/digest diverged (reversed)");
        assert_eq!(r_fwd.1, r_rev.1, "PerceptionEvent sequence diverged (reversed)");
        assert_eq!(r_fwd.2, r_rev.2, "SquadAlertShared sequence diverged (reversed)");
        assert_eq!(r_fwd.0, r_shuf.0, "agent suspicion/shared_from/digest diverged (shuffled)");
        assert_eq!(r_fwd.1, r_shuf.1, "PerceptionEvent sequence diverged (shuffled)");
        assert_eq!(r_fwd.2, r_shuf.2, "SquadAlertShared sequence diverged (shuffled)");
    }

    #[test]
    fn perception_squad_alert_nan_and_extreme_coords_isolated() {
        let faction = FactionId(1);
        let factions = FactionMatrix::new();
        let target = StableSimId(999);

        let make_alerted = |pos: [f32; 3], range: f32| {
            let mut a = EnhancedPerceptionAgent::new(pos, [0.0, 0.0, 1.0], faction, 1);
            a.config.squad_earshot_range = range;
            let mut m = SuspicionMeter::default();
            m.apply_delta(90.0, 30, &a.config);
            a.suspicion_by_target.insert(target, m);
            a.last_known_targets.insert(
                target,
                LastKnownTarget {
                    target,
                    position: [0.0, 0.0, 5.0],
                    suspicion: m.level,
                    alertness: m.alertness,
                    observed_tick: 30,
                    shared_from: None,
                    weapon_drawn_observed: true,
                },
            );
            a.memory.alertness = m.alertness;
            a.memory.primary_target = Some(target);
            a
        };

        // Include >32 agents so the spatial CSR path (Bet S2) is exercised directly.
        let mut agents_owned: Vec<(StableSimId, EnhancedPerceptionAgent)> = vec![
            // Normal alerted sender at origin & normal nearby ally.
            (StableSimId(1), make_alerted([0.0, 0.0, 0.0], 20.0)),
            (
                StableSimId(2),
                EnhancedPerceptionAgent::new([10.0, 0.0, 0.0], [0.0, 0.0, 1.0], faction, 1),
            ),
            // Non-finite senders & recipients (must NEVER broadcast or receive).
            (StableSimId(3), make_alerted([f32::NAN, 0.0, 0.0], 20.0)),
            (
                StableSimId(4),
                EnhancedPerceptionAgent::new([0.0, f32::NAN, 0.0], [0.0, 0.0, 1.0], faction, 1),
            ),
            (
                StableSimId(5),
                make_alerted([f32::INFINITY, 0.0, 0.0], 20.0),
            ),
            (
                StableSimId(6),
                EnhancedPerceptionAgent::new(
                    [0.0, 0.0, f32::NEG_INFINITY],
                    [0.0, 0.0, 1.0],
                    faction,
                    1,
                ),
            ),
            (StableSimId(7), make_alerted([0.0, 0.0, 0.0], f32::NAN)),
            (StableSimId(8), make_alerted([0.0, 0.0, 0.0], -10.0)),
            // Extreme finite coordinates (±1e30, ±f32::MAX) — must not panic on debug i64 overflow!
            (StableSimId(9), make_alerted([1e30, 0.0, 0.0], 20.0)),
            (
                StableSimId(10),
                EnhancedPerceptionAgent::new([1e30, 0.0, 0.0], [0.0, 0.0, 1.0], faction, 1),
            ),
            (
                StableSimId(11),
                EnhancedPerceptionAgent::new([-1e30, 0.0, 0.0], [0.0, 0.0, 1.0], faction, 1),
            ),
            (
                StableSimId(12),
                make_alerted([f32::MAX * 0.5, 0.0, -f32::MAX * 0.5], 20.0),
            ),
        ];
        // Pad with 30 distant normal agents so N = 42 > 32 and B >= 3 activates CSR grid path.
        for i in 0..30u64 {
            let x = 200.0 + i as f32 * 30.0;
            let a = if i % 10 == 0 {
                make_alerted([x, 0.0, 0.0], 20.0)
            } else {
                EnhancedPerceptionAgent::new([x, 0.0, 0.0], [0.0, 0.0, 1.0], faction, 1)
            };
            agents_owned.push((StableSimId(20 + i), a));
        }

        let mut refs: Vec<(StableSimId, &mut EnhancedPerceptionAgent)> = agents_owned
            .iter_mut()
            .map(|(id, a)| (*id, a))
            .collect();
        let events = share_squad_alert(30, &factions, &mut refs);

        // Expect ONLY (1 -> 2) and (9 -> 10): zero NaN/Inf leaks, zero cross-1e30 leaks!
        let pairs: Vec<(StableSimId, StableSimId)> =
            events.iter().map(|e| (e.sender, e.recipient)).collect();
        assert_eq!(
            pairs,
            vec![
                (StableSimId(1), StableSimId(2)),
                (StableSimId(9), StableSimId(10)),
            ]
        );
        // Non-finite recipients stayed Unaware.
        assert_eq!(agents_owned[3].1.memory.alertness, AlertnessTier::Unaware);
        assert_eq!(agents_owned[5].1.memory.alertness, AlertnessTier::Unaware);
        // Opposite -1e30 agent stayed Unaware.
        assert_eq!(agents_owned[10].1.memory.alertness, AlertnessTier::Unaware);
    }

    #[test]
    fn perception_spatial_csr_matches_linear_bet_s1_exact() {
        let build_case = |use_s1: bool| {
            let mut world = World::new();
            let mut clock = SimClock::new(120);
            clock.tick = PERCEPTION_CADENCE_TICKS;
            world.insert_resource(clock);

            let mut factions = FactionMatrix::new();
            let f0 = FactionId(1);
            let f1 = FactionId(2);
            let f2 = FactionId(3);
            let enemy = FactionId(99);
            factions.set_standing_symmetric(f0, f1, AffiliationStanding::Allied);
            factions.set_standing_symmetric(f0, enemy, AffiliationStanding::Hostile);
            factions.set_standing_symmetric(f1, enemy, AffiliationStanding::Hostile);
            factions.set_standing_symmetric(f2, enemy, AffiliationStanding::Hostile);
            world.insert_resource(factions);
            world.insert_resource(SimEventQueue::<PerceptionEvent>::new());
            world.insert_resource(SimEventQueue::<SquadAlertShared>::new());

            // 80 NPCs with heterogeneous earshot ranges (0m, 15m, 20m, 65m), exact boundary pairs,
            // cross-faction same-squad pairs, and allied-faction different-squad pairs.
            for i in 0..80usize {
                let pos = match i {
                    0 => [0.0, 0.0, 0.0],
                    1 => [20.0, 0.0, 0.0], // exact 20.0m boundary
                    2 => [20.001, 0.0, 0.0], // just outside 20.0m
                    3 => [0.0, 0.0, 0.0], // co-located for 0m range test
                    _ => [
                        ((i * 13) % 120) as f32 - 60.0,
                        (i % 4) as f32 * 2.0,
                        ((i * 29) % 120) as f32 - 60.0,
                    ],
                };
                let faction = [f0, f1, f2][i % 3];
                let squad = if i < 6 { 7 } else { ((i / 8) % 5) as u32 };
                let mut agent = EnhancedPerceptionAgent::new(pos, [0.0, 0.0, 1.0], faction, squad);
                agent.config.squad_earshot_range = match i % 4 {
                    0 => 20.0,
                    1 => 15.0,
                    2 => 65.0,
                    _ => 0.0,
                };
                if i % 6 == 0 {
                    let target = StableSimId(700 + (i % 4) as u64);
                    let mut meter = SuspicionMeter::default();
                    meter.apply_delta(75.0 + (i % 4) as f32 * 5.0, 15, &agent.config);
                    agent.suspicion_by_target.insert(target, meter);
                    agent.last_known_targets.insert(
                        target,
                        LastKnownTarget {
                            target,
                            position: [pos[0], pos[1], pos[2] + 3.0],
                            suspicion: meter.level,
                            alertness: meter.alertness,
                            observed_tick: 15,
                            shared_from: None,
                            weapon_drawn_observed: true,
                        },
                    );
                    agent.memory.alertness = meter.alertness;
                    agent.memory.primary_target = Some(target);
                }
                world.spawn((StableSimId((i + 1) as u64), agent));
            }

            let mut schedule = Schedule::default();
            if use_s1 {
                schedule.add_systems(step_enhanced_perception_8hz_bet_s1);
            } else {
                schedule.add_systems(step_enhanced_perception_8hz_system);
            }
            schedule.run(&mut world);

            let mut agents: Vec<(StableSimId, u64)> = world
                .query::<(&StableSimId, &EnhancedPerceptionAgent)>()
                .iter(&world)
                .map(|(id, a)| (*id, a.digest()))
                .collect();
            agents.sort_by_key(|(id, _)| *id);
            let sq = world
                .resource::<SimEventQueue<SquadAlertShared>>()
                .as_slice()
                .to_vec();
            (agents, sq)
        };

        let s1 = build_case(true);
        let s2 = build_case(false);
        assert!(!s1.1.is_empty(), "expected non-empty squad alerts");
        assert_eq!(s1.0, s2.0, "Bet S2 agent digests diverged from Bet S1");
        assert_eq!(s1.1, s2.1, "Bet S2 SquadAlertShared events diverged from Bet S1");
    }

    #[test]
    #[ignore = "manual release perf benchmark for Wave 12 perception"]
    fn bench_w12_perception_8hz_system() {
        use std::hint::black_box;
        use std::time::Instant;

        // Recorded untouched B0 digests for exact bit-parity verification:
        const B0_DIGEST_200: u64 = 0x52e7354649780430;
        const B0_DIGEST_500: u64 = 0xe6630e1834f50c93;
        const B0_DIGEST_2000: u64 = 0xeb7a90e775be5687;

        fn build_world(n: usize, use_s1: bool) -> (World, Schedule) {
            let mut world = World::new();
            let mut clock = SimClock::new(120);
            clock.tick = PERCEPTION_CADENCE_TICKS;
            world.insert_resource(clock);

            let mut factions = FactionMatrix::new();
            let f0 = FactionId(1);
            let f1 = FactionId(2);
            let f2 = FactionId(3);
            let f3 = FactionId(4);
            let enemy = FactionId(99);
            factions.set_standing_symmetric(f0, f1, AffiliationStanding::Allied);
            factions.set_standing_symmetric(f2, f3, AffiliationStanding::Allied);
            for f in [f0, f1, f2, f3] {
                factions.set_standing_symmetric(f, enemy, AffiliationStanding::Hostile);
            }
            world.insert_resource(factions);
            world.insert_resource(SimEventQueue::<PerceptionEvent>::new());
            world.insert_resource(SimEventQueue::<SquadAlertShared>::new());

            let all_factions = [f0, f1, f2, f3];
            let grid_side = ((n as f32).sqrt().ceil() as usize).max(1);
            let spacing = 14.0_f32; // dense enough for local squad/ally earshot overlaps

            for i in 0..n {
                let gx = (i % grid_side) as f32;
                let gz = (i / grid_side) as f32;
                let pos = [gx * spacing, (i % 3) as f32 * 0.5, gz * spacing];
                let faction = all_factions[i % all_factions.len()];
                let squad_id = ((i / 10) + 1) as u32;
                let mut agent = EnhancedPerceptionAgent::new(pos, [0.0, 0.0, 1.0], faction, squad_id);
                // ~20% of NPCs are alerted with active target intelligence.
                if i % 5 == 0 {
                    let target = StableSimId(100_000 + (i % 7) as u64);
                    let mut meter = SuspicionMeter::default();
                    meter.apply_delta(85.0, 15, &agent.config);
                    agent.suspicion_by_target.insert(target, meter);
                    agent.last_known_targets.insert(
                        target,
                        LastKnownTarget {
                            target,
                            position: [pos[0], pos[1], pos[2] + 5.0],
                            suspicion: meter.level,
                            alertness: meter.alertness,
                            observed_tick: 15,
                            shared_from: None,
                            weapon_drawn_observed: true,
                        },
                    );
                    agent.memory.alertness = meter.alertness;
                    agent.memory.primary_target = Some(target);
                }
                // Give every 4th NPC a fresh stimulus to process in step_8hz.
                if i % 4 == 1 {
                    agent.push_stimulus(EnhancedPerceptionStimulus {
                        target: StableSimId(200_000 + (i % 5) as u64),
                        target_faction: enemy,
                        position: [pos[0], pos[1], pos[2] + 8.0],
                        occluded: false,
                        stealth: StealthProfile {
                            weapon_drawn: true,
                            speed_mps: 3.0,
                            ..StealthProfile::default()
                        },
                        force_suspicious: false,
                    });
                }
                world.spawn((StableSimId((i + 1) as u64), agent));
            }

            let mut schedule = Schedule::default();
            if use_s1 {
                schedule.add_systems(step_enhanced_perception_8hz_bet_s1);
            } else {
                schedule.add_systems(step_enhanced_perception_8hz_system);
            }
            (world, schedule)
        }

        fn snapshot_digest(world: &mut World) -> (u64, usize) {
            let mut h = SimHasher::new();
            let mut pairs: Vec<(StableSimId, u64)> = world
                .query::<(&StableSimId, &EnhancedPerceptionAgent)>()
                .iter(world)
                .map(|(id, a)| (*id, a.digest()))
                .collect();
            pairs.sort_by_key(|(id, _)| *id);
            for (id, d) in pairs {
                h.write_u64(id.0);
                h.write_u64(d);
            }
            let sq = world.resource::<SimEventQueue<SquadAlertShared>>();
            let count = sq.len();
            h.write_u64(count as u64);
            for ev in sq.as_slice() {
                h.write_u64(ev.sender.0);
                h.write_u64(ev.recipient.0);
                h.write_u64(ev.target.0);
                h.write_f32(ev.shared_suspicion);
                h.write_u64(ev.tick);
            }
            (h.finish(), count)
        }

        for &(n, iters, expected_b0) in &[
            (200usize, 100usize, B0_DIGEST_200),
            (500, 40, B0_DIGEST_500),
            (2000, 10, B0_DIGEST_2000),
        ] {
            for &(label, use_s1) in &[("S1_LINEAR", true), ("S2_SPATIAL_CSR", false)] {
                let (mut verify_w, mut verify_s) = build_world(n, use_s1);
                verify_s.run(&mut verify_w);
                let (digest, shared_count) = snapshot_digest(&mut verify_w);
                assert_eq!(
                    digest, expected_b0,
                    "{label} N={n} digest diverged from B0 baseline!"
                );

                // Cold-scratch apples-to-apples timing (fresh World + Schedule per iter, identical to B0 bench).
                let mut worlds: Vec<(World, Schedule)> =
                    (0..iters).map(|_| build_world(n, use_s1)).collect();
                let t0 = Instant::now();
                for (w, s) in &mut worlds {
                    s.run(black_box(w));
                }
                let cold_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                // Warm-scratch steady-state timing (reusing Local<PerceptionBroadcastScratch> across ticks).
                let (mut warm_w, mut warm_s) = build_world(n, use_s1);
                let template_agents: Vec<EnhancedPerceptionAgent> = warm_w
                    .query::<&EnhancedPerceptionAgent>()
                    .iter(&warm_w)
                    .cloned()
                    .collect();
                // Prime scratch once
                warm_s.run(&mut warm_w);
                let mut warm_total_ns = 0u128;
                for _ in 0..iters {
                    for (mut agent, tmpl) in warm_w
                        .query::<&mut EnhancedPerceptionAgent>()
                        .iter_mut(&mut warm_w)
                        .zip(template_agents.iter())
                    {
                        *agent = tmpl.clone();
                    }
                    warm_w
                        .resource_mut::<SimEventQueue<PerceptionEvent>>()
                        .clear();
                    warm_w
                        .resource_mut::<SimEventQueue<SquadAlertShared>>()
                        .clear();
                    let ts = Instant::now();
                    warm_s.run(black_box(&mut warm_w));
                    warm_total_ns += ts.elapsed().as_nanos();
                }
                let warm_us = (warm_total_ns as f64) * 1e-3 / iters as f64;

                println!(
                    "[W12_PERCEPTION_BENCH] {label:14} N={n:4} iters={iters:3} cold={cold_us:8.2} us/step warm={warm_us:8.2} us/step shared={shared_count} digest=0x{digest:016x}"
                );
                black_box(digest);
            }
        }
    }
}
