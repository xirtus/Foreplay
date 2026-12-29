//! Living World M2 & M4 — Circadian/Seasonal Routines, Orthogonal Action Channels,
//! Smart-Object Affordances, Lifespans, Bounded Memetic Culture & Physical Evidence.
//!
//! Implements `PLAN.md` §14 Living World M2 and M4 in a pure-Rust, zero-`unsafe`,
//! deterministic ECS-ready module:
//! - **M2 (Utility AI, Routines & Smart Objects):**
//!   - [`Chronotype`], [`Season`], [`WorldClock`], [`RoutineSchedule`], and
//!     [`SmartObjectAffordanceRegistry`] with bounded capacity slots, lease expiry
//!     (anti-deadlock), and circadian/seasonal utility modifiers.
//!   - [`OrthogonalChannelArbiter`] over [`ActionChannel`] (`Locomotion`, `UpperBody`,
//!     `Social`) supporting simultaneous multi-channel execution, reaction/hesitation
//!     delays, hysteresis, and explainable [`DecisionTrace`]s.
//! - **M4 (Lifespans, Bounded Memes, Culture & Physical Evidence):**
//!   - [`LifeStage`], [`LifeEvent`], and [`AgentLifespan`] tracking age-stage transitions
//!     and visual/animation modifiers with bounded event history.
//!   - [`MemeToken`], bounded [`AgentMemeBank`] (default cap `8`), and [`GossipGraph`]
//!     for deterministic adoption, mutation, decay, and faction-weighted diffusion.
//!   - [`ClueKind`], [`PhysicalClue`], and [`EvidenceLedger`] for decaying physical
//!     clues and chronological off-screen event reconstruction.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f32, mix_str, mix_u8, mix_u16, mix_u64, mix_usize, mix_vec3,
    sanitize_f32, sanitize_vec3,
};
use crate::serde_math;

/// Default hard cap on memes held simultaneously by a single agent.
pub const DEFAULT_MAX_MEMES_PER_AGENT: usize = 8;
/// Default hard cap on recorded life events per agent.
pub const DEFAULT_MAX_LIFE_EVENTS: usize = 32;
/// Default hard cap on physical clues tracked in an [`EvidenceLedger`].
pub const DEFAULT_MAX_EVIDENCE_CLUES: usize = 256;

/// Normalizes an hour-of-day into `[0.0, 24.0)`.
#[inline]
pub fn normalize_hour(hour: f32) -> f32 {
    if !hour.is_finite() {
        return 0.0;
    }
    let wrapped = hour.rem_euclid(24.0);
    if !wrapped.is_finite() || wrapped >= 24.0 || wrapped == 0.0 {
        0.0
    } else {
        wrapped
    }
}

/// Deterministic pseudo-random unit float in `[0.0, 1.0)` derived from FNV-1a.
#[inline]
fn deterministic_unit_f32(seed: u64, salt_a: u64, salt_b: u64, salt_c: u64) -> f32 {
    let mut h = fnv1a_init();
    h = mix_u64(h, seed);
    h = mix_u64(h, salt_a);
    h = mix_u64(h, salt_b);
    h = mix_u64(h, salt_c);
    // Mix high bits into 24-bit mantissa precision.
    let mantissa = (h >> 40) as u32;
    (mantissa as f32) / ((1u32 << 24) as f32)
}

// ============================================================================
// M2: Circadian / Seasonal Routines & Smart-Object Affordances
// ============================================================================

/// Circadian activity profile shared by townsfolk and wildlife.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Chronotype {
    /// Active during daylight hours (roughly 06:00–20:00).
    Diurnal = 0,
    /// Active during night hours (roughly 20:00–06:00).
    Nocturnal = 1,
    /// Active around dawn (04:30–08:30) and dusk (17:30–21:30).
    Crepuscular = 2,
}

impl Chronotype {
    /// Returns a deterministic circadian activity weight in `[0.05, 1.0]` for `hour_of_day`.
    pub fn activity_weight(self, hour_of_day: f32) -> f32 {
        let h = normalize_hour(hour_of_day);
        match self {
            Self::Diurnal => {
                if (7.0..=19.0).contains(&h) {
                    1.0
                } else if (5.0..7.0).contains(&h) {
                    0.15 + 0.85 * ((h - 5.0) / 2.0)
                } else if (19.0..21.0).contains(&h) {
                    1.0 - 0.85 * ((h - 19.0) / 2.0)
                } else {
                    0.15
                }
            }
            Self::Nocturnal => {
                if !(6.0..20.0).contains(&h) {
                    1.0
                } else if (18.0..20.0).contains(&h) {
                    0.15 + 0.85 * ((h - 18.0) / 2.0)
                } else if (6.0..8.0).contains(&h) {
                    1.0 - 0.85 * ((h - 6.0) / 2.0)
                } else {
                    0.15
                }
            }
            Self::Crepuscular => {
                let dawn_dist = (h - 6.5).abs().min(24.0 - (h - 6.5).abs());
                let dusk_dist = (h - 19.5).abs().min(24.0 - (h - 19.5).abs());
                let nearest = dawn_dist.min(dusk_dist);
                if nearest <= 1.5 {
                    1.0
                } else if nearest <= 4.0 {
                    1.0 - 0.80 * ((nearest - 1.5) / 2.5)
                } else {
                    0.20
                }
            }
        }
    }
}

/// Seasonal macro-cycle affecting routines and smart-object affordance utility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Season {
    Spring = 0,
    Summer = 1,
    Autumn = 2,
    Winter = 3,
}

impl Season {
    /// Array index in `0..4`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Snapshot of world simulation time used for circadian and seasonal evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldClock {
    pub tick: u64,
    pub hour_of_day: f32,
    pub day: u32,
    pub season: Season,
}

impl WorldClock {
    pub fn new(tick: u64, hour_of_day: f32, day: u32, season: Season) -> Self {
        Self {
            tick,
            hour_of_day: normalize_hour(hour_of_day),
            day,
            season,
        }
    }

    /// Advances the clock by `delta_ticks` and `delta_hours` deterministically.
    pub fn advance(&mut self, delta_ticks: u64, delta_hours: f32) {
        self.tick = self.tick.saturating_add(delta_ticks);
        let base_hour = normalize_hour(self.hour_of_day);
        if !delta_hours.is_finite() || delta_hours <= 0.0 {
            self.hour_of_day = base_hour;
            return;
        }
        let total_hours = f64::from(base_hour) + f64::from(delta_hours);
        let days_f64 = (total_hours / 24.0).floor();
        let mut extra_days = if days_f64.is_finite() && days_f64 >= 0.0 {
            if days_f64 >= f64::from(u32::MAX) {
                u32::MAX
            } else {
                days_f64 as u32
            }
        } else {
            0
        };
        let rem_hours = total_hours.rem_euclid(24.0) as f32;
        if rem_hours.is_finite() && rem_hours >= 24.0 {
            extra_days = extra_days.saturating_add(1);
        }
        self.day = self.day.saturating_add(extra_days);
        self.hour_of_day = normalize_hour(rem_hours);
    }
}

/// Three orthogonal NPC action channels that can execute simultaneously.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ActionChannel {
    /// Lower-body traversal, pathing, patrolling, fleeing, grazing.
    Locomotion = 0,
    /// Hands/arms/tool use: carrying a lantern, forging, foraging, drawing a weapon.
    UpperBody = 1,
    /// Speech, greetings, barks, gossip, emotes, gaze acknowledgement.
    Social = 2,
}

impl ActionChannel {
    pub const ALL: [Self; 3] = [Self::Locomotion, Self::UpperBody, Self::Social];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// One authored routine block inside a [`RoutineSchedule`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutineBlock {
    pub id: String,
    /// Inclusive start hour in `[0.0, 24.0)`.
    pub start_hour: f32,
    /// Exclusive end hour in `[0.0, 24.0)`. If `start_hour > end_hour`, wraps across midnight.
    pub end_hour: f32,
    pub channel: ActionChannel,
    /// Optional smart-object affordance tag this routine seeks (e.g. `"well"`, `"hearth"`, `"den"`).
    pub desired_affordance: Option<String>,
    pub base_utility: f32,
    /// If non-empty, only active in these seasons; empty means all seasons.
    pub preferred_seasons: Vec<Season>,
}

impl RoutineBlock {
    /// Returns `true` when `hour` falls inside `[start_hour, end_hour)` (handling midnight wrap).
    pub fn is_active_at(&self, hour: f32) -> bool {
        let h = normalize_hour(hour);
        let start = normalize_hour(self.start_hour);
        let end = normalize_hour(self.end_hour);
        if (start - end).abs() < 1e-5 {
            return true;
        }
        if start < end {
            h >= start && h < end
        } else {
            h >= start || h < end
        }
    }

    /// Seasonal multiplier (`1.0` when preferred or unrestricted, `0.35` off-season).
    pub fn season_multiplier(&self, season: Season) -> f32 {
        if self.preferred_seasons.is_empty() || self.preferred_seasons.contains(&season) {
            1.0
        } else {
            0.35
        }
    }
}

/// Circadian and seasonal routine schedule attached to an NPC or wildlife agent.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutineSchedule {
    pub chronotype: Chronotype,
    pub blocks: Vec<RoutineBlock>,
    pub reconsider_interval_ticks: u64,
    pub last_reconsider_tick: u64,
}

impl RoutineSchedule {
    pub fn new(chronotype: Chronotype, reconsider_interval_ticks: u64) -> Self {
        Self {
            chronotype,
            blocks: Vec::new(),
            reconsider_interval_ticks: reconsider_interval_ticks.max(1),
            last_reconsider_tick: 0,
        }
    }

    pub fn add_block(&mut self, block: RoutineBlock) {
        self.blocks.push(block);
    }

    /// Returns `true` if the deterministic reconsider interval has elapsed or `urgent` is set.
    pub fn should_reconsider(&self, current_tick: u64, urgent: bool) -> bool {
        urgent
            || current_tick.saturating_sub(self.last_reconsider_tick)
                >= self.reconsider_interval_ticks
    }

    /// Evaluates active routine blocks for `clock`, returning [`ChannelCandidate`]s scored by
    /// `base_utility * circadian_weight * season_multiplier`.
    pub fn evaluate_candidates(&mut self, clock: WorldClock) -> Vec<ChannelCandidate> {
        self.last_reconsider_tick = clock.tick;
        let circadian = self.chronotype.activity_weight(clock.hour_of_day);
        let mut out = Vec::new();
        for block in &self.blocks {
            if !block.is_active_at(clock.hour_of_day) {
                continue;
            }
            let season_mult = block.season_multiplier(clock.season);
            let base = sanitize_f32(block.base_utility, 0.0).max(0.0);
            let score = sanitize_f32(base * circadian * season_mult, 0.0).max(0.0);
            out.push(ChannelCandidate {
                channel: block.channel,
                action_id: block.id.clone(),
                score,
                priority: 1,
                hesitation_ticks: 1,
                reason: format!(
                    "routine '{}' ({:?}, circadian={:.2}, season={:?}x{:.2})",
                    block.id, self.chronotype, circadian, clock.season, season_mult
                ),
                smart_object_id: None,
            });
        }
        out
    }

    /// Computes a canonical FNV-1a state digest over chronotype, timing, and routine blocks.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_u8(h, self.chronotype as u8);
        h = mix_u64(h, self.reconsider_interval_ticks);
        h = mix_u64(h, self.last_reconsider_tick);
        h = mix_usize(h, self.blocks.len());
        for block in &self.blocks {
            h = mix_str(h, &block.id);
            h = mix_f32(h, block.start_hour);
            h = mix_f32(h, block.end_hour);
            h = mix_u8(h, block.channel as u8);
            match &block.desired_affordance {
                Some(aff) => {
                    h = mix_u8(h, 1);
                    h = mix_str(h, aff);
                }
                None => h = mix_u8(h, 0),
            }
            h = mix_f32(h, block.base_utility);
            h = mix_usize(h, block.preferred_seasons.len());
            for &season in &block.preferred_seasons {
                h = mix_u8(h, season as u8);
            }
        }
        h
    }
}

/// A smart-object affordance in a shared world chunk with bounded capacity slots
/// and lease-based reservation to prevent deadlocks across mixed agents.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectAffordance {
    pub id: u64,
    pub tag: String,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    pub capacity: usize,
    /// Empty means any chronotype may use this affordance.
    pub allowed_chronotypes: Vec<Chronotype>,
    /// Per-season utility multiplier indexed by [`Season::index`].
    pub seasonal_multipliers: [f32; 4],
    pub base_utility: f32,
    /// Maximum ticks a slot lease stays held before automatic expiry.
    pub lease_duration_ticks: u64,
    /// Active reservations: `holder -> lease_expiry_tick`.
    pub reservations: BTreeMap<EntityId, u64>,
}

impl SmartObjectAffordance {
    pub fn new(
        id: u64,
        tag: impl Into<String>,
        position: Vec3,
        capacity: usize,
        base_utility: f32,
        lease_duration_ticks: u64,
    ) -> Self {
        Self {
            id,
            tag: tag.into(),
            position: sanitize_vec3(position, Vec3::ZERO),
            capacity: capacity.max(1),
            allowed_chronotypes: Vec::new(),
            seasonal_multipliers: [1.0; 4],
            base_utility: sanitize_f32(base_utility, 0.0).max(0.0),
            lease_duration_ticks: lease_duration_ticks.max(1),
            reservations: BTreeMap::new(),
        }
    }

    pub fn with_allowed_chronotypes(mut self, chronotypes: Vec<Chronotype>) -> Self {
        self.allowed_chronotypes = chronotypes;
        self
    }

    pub fn with_seasonal_multipliers(mut self, multipliers: [f32; 4]) -> Self {
        self.seasonal_multipliers = multipliers;
        self
    }

    /// Expires any reservations whose lease has reached or passed `current_tick`.
    pub fn expire_leases(&mut self, current_tick: u64) -> usize {
        let before = self.reservations.len();
        self.reservations
            .retain(|_, &mut expiry| expiry > current_tick);
        before.saturating_sub(self.reservations.len())
    }

    /// Returns `true` if `chronotype` is permitted to use this object.
    pub fn allows_chronotype(&self, chronotype: Chronotype) -> bool {
        self.allowed_chronotypes.is_empty() || self.allowed_chronotypes.contains(&chronotype)
    }

    /// Returns `true` if `agent` already holds a slot or a free slot exists.
    pub fn has_slot_for(&self, agent: EntityId) -> bool {
        self.reservations.contains_key(&agent) || self.reservations.len() < self.capacity
    }

    /// Computes circadian + seasonal + distance utility for `agent`.
    pub fn evaluate_utility(
        &self,
        chronotype: Chronotype,
        clock: WorldClock,
        agent_pos: Vec3,
    ) -> f32 {
        if !self.allows_chronotype(chronotype)
            || !agent_pos.is_finite()
            || !self.position.is_finite()
            || !self.base_utility.is_finite()
            || self.base_utility <= 0.0
        {
            return 0.0;
        }
        let circadian = chronotype.activity_weight(clock.hour_of_day);
        let seasonal_raw = self.seasonal_multipliers[clock.season.index()];
        if !seasonal_raw.is_finite() || seasonal_raw <= 0.0 {
            return 0.0;
        }
        let dist = agent_pos.distance(self.position);
        if !dist.is_finite() {
            return 0.0;
        }
        let dist_factor = 1.0 / (1.0 + dist * 0.05);
        let util = self.base_utility * circadian * seasonal_raw * dist_factor;
        if util.is_finite() && util > 0.0 {
            util
        } else {
            0.0
        }
    }
}

/// Receipt returned when an agent successfully reserves a smart-object slot.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectReservation {
    pub object_id: u64,
    pub agent: EntityId,
    pub expires_at_tick: u64,
    pub utility: f32,
}

/// Deterministic chunk-local registry of [`SmartObjectAffordance`]s.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectAffordanceRegistry {
    objects: BTreeMap<u64, SmartObjectAffordance>,
}

impl SmartObjectAffordanceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, affordance: SmartObjectAffordance) {
        self.objects.insert(affordance.id, affordance);
    }

    pub fn get(&self, id: u64) -> Option<&SmartObjectAffordance> {
        self.objects.get(&id)
    }

    /// Expires stale leases across all smart objects; returns total slots reclaimed.
    pub fn expire_stale_leases(&mut self, current_tick: u64) -> usize {
        let mut reclaimed = 0usize;
        for obj in self.objects.values_mut() {
            reclaimed = reclaimed.saturating_add(obj.expire_leases(current_tick));
        }
        reclaimed
    }

    /// Releases a specific agent's reservation on `object_id`.
    pub fn release(&mut self, object_id: u64, agent: EntityId) -> bool {
        self.objects
            .get_mut(&object_id)
            .and_then(|obj| obj.reservations.remove(&agent))
            .is_some()
    }

    /// Releases all reservations currently held by `agent` across the registry.
    pub fn release_all_for(&mut self, agent: EntityId) -> usize {
        let mut count = 0usize;
        for obj in self.objects.values_mut() {
            if obj.reservations.remove(&agent).is_some() {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Reserves the highest-utility available smart object matching `desired_tag` (if `Some`)
    /// for `agent`. Automatically expires stale leases first so agents never deadlock.
    pub fn reserve_best(
        &mut self,
        agent: EntityId,
        chronotype: Chronotype,
        clock: WorldClock,
        agent_pos: Vec3,
        desired_tag: Option<&str>,
    ) -> Option<SmartObjectReservation> {
        self.expire_stale_leases(clock.tick);

        let mut best: Option<(u64, f32)> = None;
        for (&id, obj) in &self.objects {
            if let Some(tag) = desired_tag
                && obj.tag != tag
            {
                continue;
            }
            if !obj.has_slot_for(agent) {
                continue;
            }
            let util = obj.evaluate_utility(chronotype, clock, agent_pos);
            if !util.is_finite() || util <= 0.0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_id, best_u)) => {
                    util > best_u + 1e-6 || ((util - best_u).abs() <= 1e-6 && id < best_id)
                }
            };
            if better {
                best = Some((id, util));
            }
        }

        let (chosen_id, utility) = best?;
        let obj = self.objects.get_mut(&chosen_id)?;
        let expires_at_tick = clock.tick.saturating_add(obj.lease_duration_ticks);
        obj.reservations.insert(agent, expires_at_tick);
        Some(SmartObjectReservation {
            object_id: chosen_id,
            agent,
            expires_at_tick,
            utility,
        })
    }

    /// Returns current active reservation count for `object_id`.
    pub fn active_reservations(&self, object_id: u64) -> usize {
        self.objects
            .get(&object_id)
            .map_or(0, |obj| obj.reservations.len())
    }

    /// Canonical FNV-1a digest of all smart-object reservations and configurations.
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        for (&id, obj) in &self.objects {
            h = mix_u64(h, id);
            h = mix_str(h, &obj.tag);
            h = mix_usize(h, obj.capacity);
            h = mix_f32(h, obj.base_utility);
            for (&holder, &expiry) in &obj.reservations {
                h = mix_u64(h, holder.0);
                h = mix_u64(h, expiry);
            }
        }
        h
    }
}

// ============================================================================
// M2: Orthogonal Action Channel Arbitration & Explainable Decision Traces
// ============================================================================

/// Candidate action targeting one of the three orthogonal [`ActionChannel`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelCandidate {
    pub channel: ActionChannel,
    pub action_id: String,
    pub score: f32,
    /// Higher priority breaks ties and can override lower-priority hesitation.
    pub priority: u8,
    /// Reaction/hesitation delay in ticks before committing to a channel switch (`0` = immediate).
    pub hesitation_ticks: u32,
    pub reason: String,
    pub smart_object_id: Option<u64>,
}

/// Currently executing action on a single [`ActionChannel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveChannelAction {
    pub action_id: String,
    pub score: f32,
    pub priority: u8,
    pub started_tick: u64,
    pub smart_object_id: Option<u64>,
}

/// Pending action waiting out its reaction/hesitation timer on a channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PendingChannelIntent {
    pub candidate: ChannelCandidate,
    pub ready_at_tick: u64,
}

/// Outcome recorded for one channel inside a [`DecisionTrace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChannelDecisionOutcome {
    Idle,
    KeptCurrent(String),
    Hesitating {
        pending_action: String,
        ticks_remaining: u64,
    },
    SwitchedTo(String),
}

/// Explainable per-channel audit entry inside a [`DecisionTrace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelDecisionRecord {
    pub channel: ActionChannel,
    pub considered: Vec<(String, f32)>,
    pub outcome: ChannelDecisionOutcome,
    pub active_action: Option<String>,
    pub reason: String,
}

/// Full explainable decision trace produced by [`OrthogonalChannelArbiter::arbitrate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionTrace {
    pub agent: EntityId,
    pub tick: u64,
    pub hour_of_day: f32,
    pub season: Season,
    pub channels: Vec<ChannelDecisionRecord>,
}

impl DecisionTrace {
    /// Formats a concise human-readable explanation of all 3 channels.
    pub fn summary(&self) -> String {
        let mut parts = Vec::with_capacity(self.channels.len());
        for rec in &self.channels {
            parts.push(format!(
                "{:?}={:?} ({})",
                rec.channel, rec.outcome, rec.reason
            ));
        }
        format!(
            "agent={} tick={} h={:.1} {:?}: {}",
            self.agent.0,
            self.tick,
            self.hour_of_day,
            self.season,
            parts.join(" | ")
        )
    }
}

/// Arbitrates `Locomotion`, `UpperBody`, and `Social` independently so an NPC can
/// walk, carry a lantern, and greet a neighbor on the same tick with hysteresis,
/// reaction/hesitation delay, and full explainability.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrthogonalChannelArbiter {
    pub agent: EntityId,
    /// Minimum score advantage required to switch away from a currently active action.
    pub switch_hysteresis: f32,
    active: [Option<ActiveChannelAction>; 3],
    pending: [Option<PendingChannelIntent>; 3],
}

impl OrthogonalChannelArbiter {
    pub fn new(agent: EntityId, switch_hysteresis: f32) -> Self {
        Self {
            agent,
            switch_hysteresis: sanitize_f32(switch_hysteresis, 0.0).max(0.0),
            active: [None, None, None],
            pending: [None, None, None],
        }
    }

    pub fn active_action(&self, channel: ActionChannel) -> Option<&ActiveChannelAction> {
        self.active[channel.index()].as_ref()
    }

    pub fn pending_intent(&self, channel: ActionChannel) -> Option<&PendingChannelIntent> {
        self.pending[channel.index()].as_ref()
    }

    pub fn clear_channel(&mut self, channel: ActionChannel) {
        self.active[channel.index()] = None;
        self.pending[channel.index()] = None;
    }

    /// Arbitrates all 3 orthogonal channels for `clock` given `candidates`, returning
    /// an explainable [`DecisionTrace`].
    pub fn arbitrate(
        &mut self,
        clock: WorldClock,
        candidates: &[ChannelCandidate],
    ) -> DecisionTrace {
        let hysteresis = sanitize_f32(self.switch_hysteresis, 0.0).max(0.0);
        let mut records = Vec::with_capacity(3);

        for channel in ActionChannel::ALL {
            let idx = channel.index();
            let mut ch_candidates: Vec<&ChannelCandidate> = candidates
                .iter()
                .filter(|c| c.channel == channel && c.score.is_finite() && c.score > 0.0)
                .collect();

            // Deterministic sort: highest score, then highest priority, then lexicographical action_id.
            ch_candidates.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.priority.cmp(&a.priority))
                    .then_with(|| a.action_id.cmp(&b.action_id))
            });

            let considered: Vec<(String, f32)> = ch_candidates
                .iter()
                .map(|c| (c.action_id.clone(), c.score))
                .collect();

            let Some(&best) = ch_candidates.first() else {
                let active_name = self.active[idx].as_ref().map(|a| a.action_id.clone());
                let outcome = match &active_name {
                    Some(name) => ChannelDecisionOutcome::KeptCurrent(name.clone()),
                    None => ChannelDecisionOutcome::Idle,
                };
                records.push(ChannelDecisionRecord {
                    channel,
                    considered,
                    outcome,
                    active_action: active_name,
                    reason: "no positive candidates".into(),
                });
                continue;
            };

            // Check if current active action should be retained via hysteresis.
            if let Some(current) = &mut self.active[idx] {
                if current.action_id == best.action_id {
                    current.score = best.score;
                    self.pending[idx] = None;
                    records.push(ChannelDecisionRecord {
                        channel,
                        considered,
                        outcome: ChannelDecisionOutcome::KeptCurrent(current.action_id.clone()),
                        active_action: Some(current.action_id.clone()),
                        reason: best.reason.clone(),
                    });
                    continue;
                }

                let cur_score = sanitize_f32(current.score, 0.0).max(0.0);
                let override_by_priority = best.priority > current.priority;
                let margin = best.score - cur_score;
                let beats_hysteresis = margin.is_finite() && margin >= hysteresis;
                if !override_by_priority && !beats_hysteresis {
                    self.pending[idx] = None;
                    records.push(ChannelDecisionRecord {
                        channel,
                        considered,
                        outcome: ChannelDecisionOutcome::KeptCurrent(current.action_id.clone()),
                        active_action: Some(current.action_id.clone()),
                        reason: format!(
                            "hysteresis kept '{}' ({:.2}) over '{}' ({:.2})",
                            current.action_id, cur_score, best.action_id, best.score
                        ),
                    });
                    continue;
                }
            }

            // Reaction / hesitation delay gate before switching.
            if best.hesitation_ticks == 0 {
                self.pending[idx] = None;
                self.active[idx] = Some(ActiveChannelAction {
                    action_id: best.action_id.clone(),
                    score: best.score,
                    priority: best.priority,
                    started_tick: clock.tick,
                    smart_object_id: best.smart_object_id,
                });
                records.push(ChannelDecisionRecord {
                    channel,
                    considered,
                    outcome: ChannelDecisionOutcome::SwitchedTo(best.action_id.clone()),
                    active_action: Some(best.action_id.clone()),
                    reason: best.reason.clone(),
                });
                continue;
            }

            let commit_now = match &self.pending[idx] {
                Some(pending) if pending.candidate.action_id == best.action_id => {
                    clock.tick >= pending.ready_at_tick
                }
                _ => {
                    self.pending[idx] = Some(PendingChannelIntent {
                        candidate: best.clone(),
                        ready_at_tick: clock.tick.saturating_add(u64::from(best.hesitation_ticks)),
                    });
                    false
                }
            };

            if commit_now {
                self.pending[idx] = None;
                self.active[idx] = Some(ActiveChannelAction {
                    action_id: best.action_id.clone(),
                    score: best.score,
                    priority: best.priority,
                    started_tick: clock.tick,
                    smart_object_id: best.smart_object_id,
                });
                records.push(ChannelDecisionRecord {
                    channel,
                    considered,
                    outcome: ChannelDecisionOutcome::SwitchedTo(best.action_id.clone()),
                    active_action: Some(best.action_id.clone()),
                    reason: format!("hesitation complete -> {}", best.reason),
                });
            } else {
                let remaining = self.pending[idx]
                    .as_ref()
                    .map_or(0, |p| p.ready_at_tick.saturating_sub(clock.tick));
                let active_name = self.active[idx].as_ref().map(|a| a.action_id.clone());
                records.push(ChannelDecisionRecord {
                    channel,
                    considered,
                    outcome: ChannelDecisionOutcome::Hesitating {
                        pending_action: best.action_id.clone(),
                        ticks_remaining: remaining,
                    },
                    active_action: active_name,
                    reason: format!(
                        "hesitating {} tick(s) before '{}'",
                        remaining, best.action_id
                    ),
                });
            }
        }

        DecisionTrace {
            agent: self.agent,
            tick: clock.tick,
            hour_of_day: clock.hour_of_day,
            season: clock.season,
            channels: records,
        }
    }

    /// Canonical FNV-1a digest of current active and pending channel states.
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_u64(h, self.agent.0);
        h = mix_f32(h, self.switch_hysteresis);
        for ch in ActionChannel::ALL {
            let idx = ch.index();
            h = mix_u8(h, ch as u8);
            if let Some(act) = &self.active[idx] {
                h = mix_u8(h, 1);
                h = mix_str(h, &act.action_id);
                h = mix_f32(h, act.score);
                h = mix_u64(h, act.started_tick);
            } else {
                h = mix_u8(h, 0);
            }
            if let Some(pend) = &self.pending[idx] {
                h = mix_u8(h, 1);
                h = mix_str(h, &pend.candidate.action_id);
                h = mix_u64(h, pend.ready_at_tick);
            } else {
                h = mix_u8(h, 0);
            }
        }
        h
    }
}

// ============================================================================
// M4: Lifespans, Bounded Memetic Culture & Physical Evidence
// ============================================================================

/// Age stage driving visual scale, gait cadence, and routine eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum LifeStage {
    Youth = 0,
    Adult = 1,
    Elder = 2,
}

/// Significant biographical milestone recorded on an [`AgentLifespan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum LifeEventKind {
    Birth = 0,
    CameOfAge = 1,
    EnteredElderhood = 2,
    Milestone = 3,
    Passing = 4,
}

/// Timestamped life event entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifeEvent {
    pub tick: u64,
    pub kind: LifeEventKind,
    pub description: String,
}

/// Tracked NPC / dynasty lifespan state with bounded biographical event history.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentLifespan {
    pub agent: EntityId,
    pub dynasty_id: u64,
    pub birth_tick: u64,
    pub age_ticks: u64,
    pub adult_age_ticks: u64,
    pub elder_age_ticks: u64,
    pub max_age_ticks: u64,
    pub alive: bool,
    pub max_events: usize,
    pub events: Vec<LifeEvent>,
}

impl AgentLifespan {
    pub fn new(
        agent: EntityId,
        dynasty_id: u64,
        birth_tick: u64,
        adult_age_ticks: u64,
        elder_age_ticks: u64,
        max_age_ticks: u64,
    ) -> Self {
        let mut lifespan = Self {
            agent,
            dynasty_id,
            birth_tick,
            age_ticks: 0,
            adult_age_ticks,
            elder_age_ticks: elder_age_ticks.max(adult_age_ticks),
            max_age_ticks: max_age_ticks.max(elder_age_ticks),
            alive: true,
            max_events: DEFAULT_MAX_LIFE_EVENTS,
            events: Vec::new(),
        };
        lifespan.record_event(birth_tick, LifeEventKind::Birth, "born into world");
        lifespan
    }

    pub fn stage(&self) -> LifeStage {
        if self.age_ticks < self.adult_age_ticks {
            LifeStage::Youth
        } else if self.age_ticks < self.elder_age_ticks {
            LifeStage::Adult
        } else {
            LifeStage::Elder
        }
    }

    /// Returns `(visual_height_scale, gait_speed_multiplier)` for the current [`LifeStage`].
    pub fn visual_scale_and_gait(&self) -> (f32, f32) {
        match self.stage() {
            LifeStage::Youth => (0.78, 1.05),
            LifeStage::Adult => (1.00, 1.00),
            LifeStage::Elder => (0.94, 0.78),
        }
    }

    /// Records a bounded life event (evicting oldest non-birth event when at capacity).
    pub fn record_event(&mut self, tick: u64, kind: LifeEventKind, description: impl Into<String>) {
        if self.events.len() >= self.max_events && !self.events.is_empty() {
            let remove_idx = if self.events.len() > 1 { 1 } else { 0 };
            self.events.remove(remove_idx);
        }
        self.events.push(LifeEvent {
            tick,
            kind,
            description: description.into(),
        });
    }

    /// Advances the agent's age by `delta_ticks`, emitting stage transition and passing events.
    pub fn advance(&mut self, delta_ticks: u64, current_tick: u64) -> Vec<LifeEvent> {
        if !self.alive || delta_ticks == 0 {
            return Vec::new();
        }
        let prev_stage = self.stage();
        self.age_ticks = self.age_ticks.saturating_add(delta_ticks);
        let new_stage = self.stage();
        let mut emitted = Vec::new();

        if prev_stage == LifeStage::Youth
            && (new_stage == LifeStage::Adult || new_stage == LifeStage::Elder)
        {
            let ev = LifeEvent {
                tick: current_tick,
                kind: LifeEventKind::CameOfAge,
                description: "entered adulthood".into(),
            };
            self.record_event(ev.tick, ev.kind, ev.description.clone());
            emitted.push(ev);
        }
        if prev_stage != LifeStage::Elder && new_stage == LifeStage::Elder {
            let ev = LifeEvent {
                tick: current_tick,
                kind: LifeEventKind::EnteredElderhood,
                description: "entered elderhood".into(),
            };
            self.record_event(ev.tick, ev.kind, ev.description.clone());
            emitted.push(ev);
        }
        if self.age_ticks >= self.max_age_ticks {
            self.alive = false;
            let ev = LifeEvent {
                tick: current_tick,
                kind: LifeEventKind::Passing,
                description: "passed away of old age".into(),
            };
            self.record_event(ev.tick, ev.kind, ev.description.clone());
            emitted.push(ev);
        }
        emitted
    }

    /// Computes a canonical FNV-1a state digest over lifespan counters, status, and events.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_u64(h, self.agent.0);
        h = mix_u64(h, self.dynasty_id);
        h = mix_u64(h, self.birth_tick);
        h = mix_u64(h, self.age_ticks);
        h = mix_u64(h, self.adult_age_ticks);
        h = mix_u64(h, self.elder_age_ticks);
        h = mix_u64(h, self.max_age_ticks);
        h = mix_bool(h, self.alive);
        h = mix_usize(h, self.max_events);
        h = mix_usize(h, self.events.len());
        for ev in &self.events {
            h = mix_u64(h, ev.tick);
            h = mix_u8(h, ev.kind as u8);
            h = mix_str(h, &ev.description);
        }
        h
    }
}

/// A compact cultural/rumor unit carried by agents and diffused across [`GossipGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemeToken {
    pub id: u64,
    pub origin_id: u64,
    pub generation: u16,
    pub topic: String,
    /// Emotional / cultural stance in `[-1.0, 1.0]`.
    pub valence: f32,
    /// Retention strength in `[0.0, 1.0]`.
    pub salience: f32,
    pub last_reinforced_tick: u64,
    pub mutations: u16,
}

impl MemeToken {
    pub fn new(id: u64, topic: impl Into<String>, valence: f32, salience: f32, tick: u64) -> Self {
        Self {
            id,
            origin_id: id,
            generation: 0,
            topic: topic.into(),
            valence: sanitize_f32(valence, 0.0).clamp(-1.0, 1.0),
            salience: sanitize_f32(salience, 0.0).clamp(0.0, 1.0),
            last_reinforced_tick: tick,
            mutations: 0,
        }
    }

    /// Deterministically derives a mutated variant of this meme.
    pub fn mutate(&self, carrier: EntityId, current_tick: u64, valence_delta: f32) -> Self {
        let next_gen = self.generation.saturating_add(1);
        let mut h = fnv1a_init();
        h = mix_u64(h, self.id);
        h = mix_u16(h, next_gen);
        h = mix_u64(h, carrier.0);
        h = mix_u64(h, current_tick);

        // Keep topic bounded in length (strip prior `#gN` suffix if present).
        let base_topic = self.topic.split("#g").next().unwrap_or(&self.topic);
        let cur_valence = sanitize_f32(self.valence, 0.0).clamp(-1.0, 1.0);
        let delta = sanitize_f32(valence_delta, 0.0);
        let cur_salience = sanitize_f32(self.salience, 0.0).clamp(0.0, 1.0);
        Self {
            id: h,
            origin_id: self.origin_id,
            generation: next_gen,
            topic: format!("{base_topic}#g{next_gen}"),
            valence: sanitize_f32(cur_valence + delta, cur_valence).clamp(-1.0, 1.0),
            salience: (cur_salience * 0.92).clamp(0.05, 1.0),
            last_reinforced_tick: current_tick,
            mutations: self.mutations.saturating_add(1),
        }
    }
}

/// Strictly bounded per-agent meme memory (default capacity `8`) guaranteeing zero
/// unbounded memory growth across long-running simulations.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentMemeBank {
    capacity: usize,
    memes: Vec<MemeToken>,
}

impl Default for AgentMemeBank {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_MEMES_PER_AGENT)
    }
}

impl AgentMemeBank {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            memes: Vec::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.memes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.memes.is_empty()
    }

    pub fn memes(&self) -> &[MemeToken] {
        &self.memes
    }

    /// Returns the highest-salience meme currently held (deterministic tie-break by `id`).
    pub fn dominant_meme(&self) -> Option<&MemeToken> {
        self.memes.iter().max_by(|a, b| {
            sanitize_f32(a.salience, 0.0)
                .total_cmp(&sanitize_f32(b.salience, 0.0))
                .then_with(|| b.id.cmp(&a.id))
        })
    }

    /// Adopts or reinforces `incoming`. If full, evicts the weakest meme only when
    /// `incoming.salience` exceeds the weakest meme's salience. Returns `true` if retained.
    pub fn adopt(&mut self, mut incoming: MemeToken, current_tick: u64) -> bool {
        if !incoming.salience.is_finite() {
            return false;
        }
        incoming.salience = incoming.salience.clamp(0.0, 1.0);
        incoming.valence = sanitize_f32(incoming.valence, 0.0).clamp(-1.0, 1.0);

        if let Some(existing) = self.memes.iter_mut().find(|m| m.id == incoming.id) {
            let prev_sal = sanitize_f32(existing.salience, 0.0).clamp(0.0, 1.0);
            let prev_val = sanitize_f32(existing.valence, 0.0).clamp(-1.0, 1.0);
            existing.salience = (prev_sal + incoming.salience * 0.35).clamp(0.0, 1.0);
            existing.valence = (prev_val * 0.7 + incoming.valence * 0.3).clamp(-1.0, 1.0);
            existing.last_reinforced_tick = current_tick;
            return true;
        }

        if self.memes.len() < self.capacity {
            incoming.last_reinforced_tick = current_tick;
            self.memes.push(incoming);
            return true;
        }

        // Find weakest meme (lowest salience, then oldest tick, then smallest id).
        let weakest_idx = self
            .memes
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                sanitize_f32(a.salience, 0.0)
                    .total_cmp(&sanitize_f32(b.salience, 0.0))
                    .then_with(|| a.last_reinforced_tick.cmp(&b.last_reinforced_tick))
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|(i, _)| i);

        if let Some(idx) = weakest_idx
            && incoming.salience > sanitize_f32(self.memes[idx].salience, 0.0)
        {
            incoming.last_reinforced_tick = current_tick;
            self.memes[idx] = incoming;
            return true;
        }

        false
    }

    /// Decays all held memes and prunes those below `prune_threshold`.
    pub fn decay(&mut self, decay_amount: f32, prune_threshold: f32) -> usize {
        let step = sanitize_f32(decay_amount, 0.0).max(0.0);
        let threshold = sanitize_f32(prune_threshold, 0.0).max(0.0);
        for m in &mut self.memes {
            let prev = sanitize_f32(m.salience, 0.0).clamp(0.0, 1.0);
            m.salience = (prev - step).max(0.0);
        }
        let before = self.memes.len();
        self.memes
            .retain(|m| m.salience.is_finite() && m.salience >= threshold);
        before.saturating_sub(self.memes.len())
    }
}

/// Directed social/faction tie between two agents in [`GossipGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SocialEdge {
    pub from: EntityId,
    pub to: EntityId,
    /// Interpersonal trust in `[0.0, 1.0]`.
    pub trust: f32,
    /// Shared faction cultural alignment in `[0.0, 1.0]`.
    pub faction_affinity: f32,
    /// Reputation standing in `[-1.0, 1.0]`.
    pub reputation: f32,
}

impl SocialEdge {
    pub fn new(
        from: EntityId,
        to: EntityId,
        trust: f32,
        faction_affinity: f32,
        reputation: f32,
    ) -> Self {
        Self {
            from,
            to,
            trust: sanitize_f32(trust, 0.0).clamp(0.0, 1.0),
            faction_affinity: sanitize_f32(faction_affinity, 0.0).clamp(0.0, 1.0),
            reputation: sanitize_f32(reputation, 0.0).clamp(-1.0, 1.0),
        }
    }

    /// Effective transmission probability weight in `[0.0, 1.0]`.
    pub fn transmission_weight(&self) -> f32 {
        let trust = sanitize_f32(self.trust, 0.0).clamp(0.0, 1.0);
        let affinity = sanitize_f32(self.faction_affinity, 0.0).clamp(0.0, 1.0);
        let rep = sanitize_f32(self.reputation, 0.0).clamp(-1.0, 1.0);
        let rep_norm = (rep + 1.0) * 0.5;
        (0.45 * trust + 0.35 * affinity + 0.20 * rep_norm).clamp(0.0, 1.0)
    }
}

/// Summary counters returned by [`GossipGraph::step_diffusion`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GossipStepReport {
    pub transmissions: usize,
    pub mutations: usize,
    pub pruned: usize,
}

/// Deterministic memetic diffusion and culture graph across social/faction edges.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GossipGraph {
    banks: BTreeMap<EntityId, AgentMemeBank>,
    edges: Vec<SocialEdge>,
    pub mutation_chance: f32,
    pub decay_per_step: f32,
    pub prune_threshold: f32,
    pub rng_seed: u64,
}

impl Default for GossipGraph {
    fn default() -> Self {
        Self::new(0x5EED_6055_1F01_u64)
    }
}

impl GossipGraph {
    pub fn new(rng_seed: u64) -> Self {
        Self {
            banks: BTreeMap::new(),
            edges: Vec::new(),
            mutation_chance: 0.20,
            decay_per_step: 0.04,
            prune_threshold: 0.08,
            rng_seed,
        }
    }

    pub fn register_agent(&mut self, agent: EntityId, capacity: usize) {
        self.banks
            .entry(agent)
            .or_insert_with(|| AgentMemeBank::new(capacity));
    }

    pub fn add_edge(&mut self, edge: SocialEdge) {
        self.edges.push(edge);
        self.edges.sort_by_key(|e| (e.from, e.to));
    }

    pub fn seed_meme(&mut self, agent: EntityId, meme: MemeToken, current_tick: u64) -> bool {
        self.banks
            .entry(agent)
            .or_default()
            .adopt(meme, current_tick)
    }

    pub fn bank(&self, agent: EntityId) -> Option<&AgentMemeBank> {
        self.banks.get(&agent)
    }

    /// Executes one deterministic diffusion + mutation + decay pass over all social edges.
    pub fn step_diffusion(&mut self, current_tick: u64) -> GossipStepReport {
        let mut report = GossipStepReport::default();
        let mut deliveries: Vec<(EntityId, MemeToken)> = Vec::new();
        let mutation_chance = sanitize_f32(self.mutation_chance, 0.0).clamp(0.0, 1.0);

        for (edge_idx, edge) in self.edges.iter().enumerate() {
            let Some(sender_bank) = self.banks.get(&edge.from) else {
                continue;
            };
            let Some(meme) = sender_bank.dominant_meme() else {
                continue;
            };
            if !meme.salience.is_finite() {
                continue;
            }

            let weight = edge.transmission_weight() * meme.salience.clamp(0.0, 1.0);
            if !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            let roll = deterministic_unit_f32(
                self.rng_seed,
                current_tick,
                edge.from.0 ^ ((edge_idx as u64) << 16),
                edge.to.0,
            );
            if !roll.is_finite() || roll >= weight {
                continue;
            }

            let mut_roll = deterministic_unit_f32(
                self.rng_seed ^ 0xA5A5_5A5A_u64,
                current_tick,
                meme.id,
                edge.to.0,
            );
            let transmitted = if mut_roll < mutation_chance {
                report.mutations = report.mutations.saturating_add(1);
                let drift = (deterministic_unit_f32(
                    self.rng_seed ^ 0x1234_5678_u64,
                    current_tick,
                    edge.from.0,
                    edge.to.0,
                ) - 0.5)
                    * 0.30;
                meme.mutate(edge.to, current_tick, drift)
            } else {
                let mut copy = meme.clone();
                let trust = sanitize_f32(edge.trust, 0.0).clamp(0.0, 1.0);
                copy.salience =
                    (copy.salience.clamp(0.0, 1.0) * (0.75 + 0.25 * trust)).clamp(0.05, 1.0);
                copy.valence = sanitize_f32(copy.valence, 0.0).clamp(-1.0, 1.0);
                copy
            };

            deliveries.push((edge.to, transmitted));
        }

        for (recipient, token) in deliveries {
            if let Some(bank) = self.banks.get_mut(&recipient)
                && bank.adopt(token, current_tick)
            {
                report.transmissions = report.transmissions.saturating_add(1);
            }
        }

        for bank in self.banks.values_mut() {
            report.pruned = report
                .pruned
                .saturating_add(bank.decay(self.decay_per_step, self.prune_threshold));
        }

        report
    }

    /// Returns a deterministic map of `meme_id -> carrier_count`.
    pub fn culture_snapshot(&self) -> BTreeMap<u64, usize> {
        let mut counts = BTreeMap::new();
        for bank in self.banks.values() {
            for meme in bank.memes() {
                *counts.entry(meme.id).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Canonical FNV-1a digest of all agent meme banks, edges, and diffusion settings.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_u64(h, self.rng_seed);
        h = mix_f32(h, self.mutation_chance);
        h = mix_f32(h, self.decay_per_step);
        h = mix_f32(h, self.prune_threshold);
        h = mix_usize(h, self.edges.len());
        for edge in &self.edges {
            h = mix_u64(h, edge.from.0);
            h = mix_u64(h, edge.to.0);
            h = mix_f32(h, edge.trust);
            h = mix_f32(h, edge.faction_affinity);
            h = mix_f32(h, edge.reputation);
        }
        h = mix_usize(h, self.banks.len());
        for (&agent, bank) in &self.banks {
            h = mix_u64(h, agent.0);
            h = mix_usize(h, bank.len());
            for m in bank.memes() {
                h = mix_u64(h, m.id);
                h = mix_u16(h, m.generation);
                h = mix_f32(h, m.salience);
                h = mix_f32(h, m.valence);
            }
        }
        h
    }
}

// ============================================================================
// M4: Physical Clues & Off-Screen Event Reconstruction
// ============================================================================

/// Category of physical trace left behind by Living World agents and events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ClueKind {
    Footprint = 0,
    CampfireAsh = 1,
    BrokenLock = 2,
    DroppedNote = 3,
}

/// A decaying physical clue spawned into the world so players can investigate
/// past off-screen Living World events.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicalClue {
    pub id: u64,
    pub kind: ClueKind,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    pub created_tick: u64,
    pub ttl_ticks: u64,
    pub remaining_ticks: u64,
    pub actor: Option<EntityId>,
    pub event_tag: String,
    pub detail: String,
}

impl PhysicalClue {
    /// Returns normalized freshness in `[0.0, 1.0]`.
    pub fn freshness(&self) -> f32 {
        if self.ttl_ticks == 0 {
            0.0
        } else {
            (self.remaining_ticks as f32 / self.ttl_ticks as f32).clamp(0.0, 1.0)
        }
    }
}

/// Bounded spatial-temporal ledger of physical clues left by off-screen simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvidenceLedger {
    max_clues: usize,
    next_id: u64,
    clues: Vec<PhysicalClue>,
}

impl Default for EvidenceLedger {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_EVIDENCE_CLUES)
    }
}

impl EvidenceLedger {
    pub fn new(max_clues: usize) -> Self {
        Self {
            max_clues: max_clues.max(1),
            next_id: 1,
            clues: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.clues.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clues.is_empty()
    }

    /// Spawns a new [`PhysicalClue`], evicting the oldest clue if at capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_clue(
        &mut self,
        kind: ClueKind,
        position: Vec3,
        created_tick: u64,
        ttl_ticks: u64,
        actor: Option<EntityId>,
        event_tag: impl Into<String>,
        detail: impl Into<String>,
    ) -> u64 {
        if self.clues.len() >= self.max_clues
            && let Some((evict_idx, _)) = self
                .clues
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (c.remaining_ticks, c.created_tick, c.id))
        {
            self.clues.remove(evict_idx);
        }

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let ttl = ttl_ticks.max(1);
        self.clues.push(PhysicalClue {
            id,
            kind,
            position: sanitize_vec3(position, Vec3::ZERO),
            created_tick,
            ttl_ticks: ttl,
            remaining_ticks: ttl,
            actor,
            event_tag: event_tag.into(),
            detail: detail.into(),
        });
        id
    }

    /// Advances decay timers by `delta_ticks`, removing expired clues. Returns count removed.
    pub fn step_decay(&mut self, delta_ticks: u64) -> usize {
        for clue in &mut self.clues {
            clue.remaining_ticks = clue.remaining_ticks.saturating_sub(delta_ticks);
        }
        let before = self.clues.len();
        self.clues.retain(|c| c.remaining_ticks > 0);
        before.saturating_sub(self.clues.len())
    }

    /// Queries all active clues within `radius` of `origin`, sorted chronologically
    /// (`created_tick` ascending, then `id` ascending) to reconstruct past events.
    pub fn investigate_radius(&self, origin: Vec3, radius: f32) -> Vec<&PhysicalClue> {
        if !origin.is_finite() || !radius.is_finite() || radius < 0.0 {
            return Vec::new();
        }
        let radius_sq = radius.powi(2);
        let mut found: Vec<&PhysicalClue> = self
            .clues
            .iter()
            .filter(|c| c.position.is_finite() && c.position.distance_squared(origin) <= radius_sq)
            .collect();
        found.sort_by_key(|c| (c.created_tick, c.id));
        found
    }

    /// Produces a chronological timeline of human-readable investigation entries.
    pub fn reconstruct_timeline(
        &self,
        origin: Vec3,
        radius: f32,
        actor_filter: Option<EntityId>,
    ) -> Vec<String> {
        self.investigate_radius(origin, radius)
            .into_iter()
            .filter(|c| actor_filter.is_none() || c.actor == actor_filter)
            .map(|c| {
                format!(
                    "[t={}] {:?} ({}) freshness={:.0}%: {}",
                    c.created_tick,
                    c.kind,
                    c.event_tag,
                    c.freshness() * 100.0,
                    c.detail
                )
            })
            .collect()
    }

    /// Canonical FNV-1a digest of all active physical clues.
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        for c in &self.clues {
            h = mix_u64(h, c.id);
            h = mix_u8(h, c.kind as u8);
            h = mix_u64(h, c.created_tick);
            h = mix_u64(h, c.remaining_ticks);
            h = mix_vec3(h, c.position);
            h = mix_str(h, &c.event_tag);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_diurnal_townsfolk_and_nocturnal_wildlife_smart_object_arbitration() {
        let mut registry = SmartObjectAffordanceRegistry::new();
        // Shared watering hole (capacity 2) usable by both townsfolk and wildlife,
        // plus a daytime market stall (capacity 1, diurnal) and a nocturnal foraging patch (capacity 1, nocturnal/crepuscular).
        registry.register(
            SmartObjectAffordance::new(1, "water_source", Vec3::new(0.0, 0.0, 0.0), 2, 1.0, 4)
                .with_seasonal_multipliers([1.0, 1.3, 1.0, 0.6]),
        );
        registry.register(
            SmartObjectAffordance::new(2, "market_stall", Vec3::new(4.0, 0.0, 0.0), 1, 1.2, 4)
                .with_allowed_chronotypes(vec![Chronotype::Diurnal])
                .with_seasonal_multipliers([1.0, 1.2, 1.1, 0.8]),
        );
        registry.register(
            SmartObjectAffordance::new(3, "berry_thicket", Vec3::new(-4.0, 0.0, 0.0), 1, 1.1, 4)
                .with_allowed_chronotypes(vec![Chronotype::Nocturnal, Chronotype::Crepuscular])
                .with_seasonal_multipliers([0.9, 1.2, 1.3, 0.2]),
        );

        let townsfolk_a = EntityId(10);
        let townsfolk_b = EntityId(11);
        let wolf = EntityId(20);
        let deer = EntityId(21);

        // Noon in Summer: Diurnal townsfolk have full activity weight, nocturnal wolf is low.
        let mut clock = WorldClock::new(10, 12.0, 1, Season::Summer);
        let r_ta = registry
            .reserve_best(
                townsfolk_a,
                Chronotype::Diurnal,
                clock,
                Vec3::new(3.0, 0.0, 0.0),
                None,
            )
            .expect("townsfolk_a reserves market stall");
        assert_eq!(r_ta.object_id, 2);

        // Second townsfolk cannot deadlock on full market stall (cap 1); gracefully falls back to water_source.
        let r_tb = registry
            .reserve_best(
                townsfolk_b,
                Chronotype::Diurnal,
                clock,
                Vec3::new(2.0, 0.0, 0.0),
                None,
            )
            .expect("townsfolk_b falls back to water_source");
        assert_eq!(r_tb.object_id, 1);
        assert_eq!(registry.active_reservations(2), 1);
        assert_eq!(registry.active_reservations(1), 1);

        // Midnight in Autumn: advance past lease expiry (4 ticks -> tick 15) so day leases expire cleanly.
        clock.advance(6, 12.0);
        let reclaimed = registry.expire_stale_leases(clock.tick);
        assert_eq!(reclaimed, 2);
        assert_eq!(registry.active_reservations(1), 0);
        assert_eq!(registry.active_reservations(2), 0);

        // Nocturnal wolf claims berry_thicket at midnight; crepuscular deer gets water_source without deadlock.
        let r_wolf = registry
            .reserve_best(
                wolf,
                Chronotype::Nocturnal,
                clock,
                Vec3::new(-3.0, 0.0, 0.0),
                None,
            )
            .expect("wolf reserves berry_thicket");
        assert_eq!(r_wolf.object_id, 3);
        assert!(r_wolf.utility > 1.0);

        let r_deer = registry
            .reserve_best(
                deer,
                Chronotype::Crepuscular,
                clock,
                Vec3::new(-1.0, 0.0, 0.0),
                None,
            )
            .expect("deer reserves water_source");
        assert_eq!(r_deer.object_id, 1);
    }

    #[test]
    fn orthogonal_three_channel_simultaneous_execution_and_decision_trace() {
        let mut arbiter = OrthogonalChannelArbiter::new(EntityId(42), 0.10);
        let mut clock = WorldClock::new(100, 19.5, 3, Season::Autumn);

        let initial_candidates = vec![
            ChannelCandidate {
                channel: ActionChannel::Locomotion,
                action_id: "walk_home".into(),
                score: 0.85,
                priority: 1,
                hesitation_ticks: 0,
                reason: "dusk return route".into(),
                smart_object_id: Some(7),
            },
            ChannelCandidate {
                channel: ActionChannel::UpperBody,
                action_id: "carry_lantern".into(),
                score: 0.90,
                priority: 1,
                hesitation_ticks: 0,
                reason: "low ambient lux".into(),
                smart_object_id: None,
            },
            ChannelCandidate {
                channel: ActionChannel::Social,
                action_id: "greet_neighbor".into(),
                score: 0.75,
                priority: 1,
                hesitation_ticks: 2,
                reason: "friendly acquaintance nearby".into(),
                smart_object_id: None,
            },
        ];

        // Tick 100: Locomotion & UpperBody start immediately; Social hesitates for 2 ticks.
        let t0 = arbiter.arbitrate(clock, &initial_candidates);
        assert_eq!(
            arbiter
                .active_action(ActionChannel::Locomotion)
                .map(|a| a.action_id.as_str()),
            Some("walk_home")
        );
        assert_eq!(
            arbiter
                .active_action(ActionChannel::UpperBody)
                .map(|a| a.action_id.as_str()),
            Some("carry_lantern")
        );
        assert!(arbiter.active_action(ActionChannel::Social).is_none());
        assert!(matches!(
            t0.channels[ActionChannel::Social.index()].outcome,
            ChannelDecisionOutcome::Hesitating {
                ticks_remaining: 2,
                ..
            }
        ));

        // Tick 102: Hesitation completes -> all 3 channels active simultaneously!
        clock.advance(2, 0.05);
        let t2 = arbiter.arbitrate(clock, &initial_candidates);
        assert_eq!(
            arbiter
                .active_action(ActionChannel::Locomotion)
                .map(|a| a.action_id.as_str()),
            Some("walk_home")
        );
        assert_eq!(
            arbiter
                .active_action(ActionChannel::UpperBody)
                .map(|a| a.action_id.as_str()),
            Some("carry_lantern")
        );
        assert_eq!(
            arbiter
                .active_action(ActionChannel::Social)
                .map(|a| a.action_id.as_str()),
            Some("greet_neighbor")
        );
        assert!(matches!(
            t2.channels[ActionChannel::Social.index()].outcome,
            ChannelDecisionOutcome::SwitchedTo(ref s) if s == "greet_neighbor"
        ));
        let summary = t2.summary();
        assert!(summary.contains("walk_home"));
        assert!(summary.contains("carry_lantern"));
        assert!(summary.contains("greet_neighbor"));
    }

    #[test]
    fn lifespan_stage_transitions_and_bounded_event_history() {
        let mut life = AgentLifespan::new(EntityId(7), 99, 0, 100, 300, 450);
        assert_eq!(life.stage(), LifeStage::Youth);
        assert!(life.visual_scale_and_gait().0 < 1.0);

        let ev1 = life.advance(120, 120);
        assert_eq!(life.stage(), LifeStage::Adult);
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].kind, LifeEventKind::CameOfAge);

        let ev2 = life.advance(200, 320);
        assert_eq!(life.stage(), LifeStage::Elder);
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].kind, LifeEventKind::EnteredElderhood);
        assert!(life.visual_scale_and_gait().1 < 1.0);

        // Stress-test bounded event log cap.
        for i in 0..64 {
            life.record_event(330 + i, LifeEventKind::Milestone, format!("milestone_{i}"));
        }
        assert_eq!(life.events.len(), DEFAULT_MAX_LIFE_EVENTS);
        assert_eq!(life.events[0].kind, LifeEventKind::Birth);

        let ev3 = life.advance(150, 470);
        assert!(!life.alive);
        assert_eq!(ev3.len(), 1);
        assert_eq!(ev3[0].kind, LifeEventKind::Passing);
    }

    #[test]
    fn bounded_meme_bank_cap_and_gossip_diffusion_mutation_decay() {
        // 1. Verify hard cap of 8 memes per agent with weakest-salience eviction.
        let mut bank = AgentMemeBank::default();
        for i in 0..16u64 {
            let salience = 0.2 + (i as f32) * 0.05;
            bank.adopt(
                MemeToken::new(100 + i, format!("rumor_{i}"), 0.1, salience.min(1.0), i),
                i,
            );
        }
        assert_eq!(bank.len(), DEFAULT_MAX_MEMES_PER_AGENT);
        // Earliest low-salience meme (100) must have been evicted in favor of higher-salience ones.
        assert!(bank.memes().iter().all(|m| m.id != 100));

        // 2. Verify gossip diffusion, mutation, and decay across a 3-agent chain.
        let mut graph = GossipGraph::new(0xC0FFEE_u64);
        graph.mutation_chance = 0.50;
        graph.decay_per_step = 0.03;
        let a = EntityId(1);
        let b = EntityId(2);
        let c = EntityId(3);
        graph.register_agent(a, DEFAULT_MAX_MEMES_PER_AGENT);
        graph.register_agent(b, DEFAULT_MAX_MEMES_PER_AGENT);
        graph.register_agent(c, DEFAULT_MAX_MEMES_PER_AGENT);
        graph.add_edge(SocialEdge::new(a, b, 0.95, 0.90, 0.80));
        graph.add_edge(SocialEdge::new(b, c, 0.95, 0.90, 0.80));
        graph.add_edge(SocialEdge::new(c, a, 0.90, 0.85, 0.75));

        graph.seed_meme(
            a,
            MemeToken::new(777, "wolf_pack_spotted", -0.6, 0.98, 0),
            0,
        );

        let mut total_transmissions = 0usize;
        let mut total_mutations = 0usize;
        for tick in 1..=20u64 {
            let rep = graph.step_diffusion(tick);
            total_transmissions += rep.transmissions;
            total_mutations += rep.mutations;
            for id in [a, b, c] {
                assert!(graph.bank(id).unwrap().len() <= DEFAULT_MAX_MEMES_PER_AGENT);
            }
        }
        assert!(
            total_transmissions > 0,
            "expected memes to diffuse across edges"
        );
        assert!(total_mutations > 0, "expected deterministic meme mutations");
        assert!(!graph.bank(b).unwrap().is_empty());
        assert!(!graph.bank(c).unwrap().is_empty());

        // Cut transmission by raising decay and verify memes decay & prune cleanly.
        graph.decay_per_step = 0.25;
        let mut total_pruned = 0usize;
        for tick in 21..=40u64 {
            total_pruned += graph.step_diffusion(tick).pruned;
        }
        assert!(total_pruned > 0);
        assert!(graph.culture_snapshot().is_empty());
    }

    #[test]
    fn physical_clue_spawning_decay_and_chronological_investigation() {
        let mut ledger = EvidenceLedger::new(16);
        let bandit = EntityId(501);
        let camp = Vec3::new(10.0, 0.0, 10.0);

        // Spawn clues intentionally out of chronological order to test sorting.
        ledger.spawn_clue(
            ClueKind::BrokenLock,
            camp + Vec3::new(1.5, 0.0, 0.0),
            200,
            50,
            Some(bandit),
            "storehouse_raid",
            "brass padlock forced with a crowbar",
        );
        ledger.spawn_clue(
            ClueKind::Footprint,
            camp + Vec3::new(-2.0, 0.0, 0.5),
            120,
            40,
            Some(bandit),
            "approach",
            "muddy boot prints heading east",
        );
        ledger.spawn_clue(
            ClueKind::CampfireAsh,
            camp + Vec3::new(0.0, 0.0, 1.0),
            150,
            80,
            Some(bandit),
            "staging_camp",
            "cold birch ash and charred twine",
        );
        ledger.spawn_clue(
            ClueKind::DroppedNote,
            camp + Vec3::new(2.0, 0.0, -1.0),
            210,
            100,
            Some(bandit),
            "escape",
            "torn ledger page mentioning the mill",
        );
        // Far away clue outside investigation radius.
        ledger.spawn_clue(
            ClueKind::Footprint,
            Vec3::new(500.0, 0.0, 500.0),
            130,
            100,
            None,
            "unrelated",
            "distant stag tracks",
        );

        let nearby = ledger.investigate_radius(camp, 8.0);
        assert_eq!(nearby.len(), 4);
        let kinds: Vec<ClueKind> = nearby.iter().map(|c| c.kind).collect();
        assert_eq!(
            kinds,
            vec![
                ClueKind::Footprint,
                ClueKind::CampfireAsh,
                ClueKind::BrokenLock,
                ClueKind::DroppedNote,
            ]
        );

        let timeline = ledger.reconstruct_timeline(camp, 8.0, Some(bandit));
        assert_eq!(timeline.len(), 4);
        assert!(timeline[0].starts_with("[t=120] Footprint"));
        assert!(timeline[3].starts_with("[t=210] DroppedNote"));

        // Advance decay by 45 ticks: Footprint (ttl 40) expires, others remain.
        let expired = ledger.step_decay(45);
        assert_eq!(expired, 1);
        assert_eq!(ledger.investigate_radius(camp, 8.0).len(), 3);
    }

    #[test]
    fn routine_schedule_midnight_wrap_and_seasonal_filtering() {
        let mut sched = RoutineSchedule::new(Chronotype::Nocturnal, 5);
        sched.add_block(RoutineBlock {
            id: "night_patrol".into(),
            start_hour: 22.0,
            end_hour: 5.0,
            channel: ActionChannel::Locomotion,
            desired_affordance: Some("watch_post".into()),
            base_utility: 1.0,
            preferred_seasons: vec![Season::Autumn, Season::Winter],
        });

        let autumn_night = WorldClock::new(10, 23.5, 1, Season::Autumn);
        let c_autumn = sched.evaluate_candidates(autumn_night);
        assert_eq!(c_autumn.len(), 1);
        assert!((c_autumn[0].score - 1.0).abs() < 1e-5);

        let summer_night = WorldClock::new(15, 2.0, 1, Season::Summer);
        let c_summer = sched.evaluate_candidates(summer_night);
        assert_eq!(c_summer.len(), 1);
        assert!(c_summer[0].score < c_autumn[0].score);

        let noon = WorldClock::new(20, 12.0, 1, Season::Autumn);
        assert!(sched.evaluate_candidates(noon).is_empty());
    }

    #[test]
    fn bit_exact_fnv1a_determinism_across_identical_runs() {
        fn run_scenario() -> (u64, u64, u64, u64) {
            let mut reg = SmartObjectAffordanceRegistry::new();
            reg.register(SmartObjectAffordance::new(
                1,
                "hearth",
                Vec3::new(1.0, 0.0, 2.0),
                2,
                1.0,
                5,
            ));
            let mut arbiter = OrthogonalChannelArbiter::new(EntityId(1), 0.1);
            let mut gossip = GossipGraph::new(0xDEAD_BEEF_u64);
            gossip.register_agent(EntityId(1), 8);
            gossip.register_agent(EntityId(2), 8);
            gossip.add_edge(SocialEdge::new(EntityId(1), EntityId(2), 0.9, 0.8, 0.5));
            gossip.seed_meme(
                EntityId(1),
                MemeToken::new(42, "harvest_festival", 0.8, 0.95, 0),
                0,
            );
            let mut ledger = EvidenceLedger::new(32);

            let mut clock = WorldClock::new(0, 6.0, 1, Season::Spring);
            for step in 1..=10u64 {
                clock.advance(1, 1.5);
                let _ = reg.reserve_best(
                    EntityId(1),
                    Chronotype::Diurnal,
                    clock,
                    Vec3::ZERO,
                    Some("hearth"),
                );
                let _ = arbiter.arbitrate(
                    clock,
                    &[
                        ChannelCandidate {
                            channel: ActionChannel::Locomotion,
                            action_id: "patrol".into(),
                            score: 0.7,
                            priority: 1,
                            hesitation_ticks: 1,
                            reason: "routine".into(),
                            smart_object_id: Some(1),
                        },
                        ChannelCandidate {
                            channel: ActionChannel::UpperBody,
                            action_id: "hold_torch".into(),
                            score: 0.6,
                            priority: 1,
                            hesitation_ticks: 0,
                            reason: "visibility".into(),
                            smart_object_id: None,
                        },
                    ],
                );
                let _ = gossip.step_diffusion(clock.tick);
                if step % 3 == 0 {
                    ledger.spawn_clue(
                        ClueKind::Footprint,
                        Vec3::new(step as f32, 0.0, 0.0),
                        clock.tick,
                        20,
                        Some(EntityId(1)),
                        "patrol_step",
                        "boot print",
                    );
                }
                ledger.step_decay(1);
            }

            (
                reg.state_digest(),
                arbiter.state_digest(),
                gossip.state_digest(),
                ledger.state_digest(),
            )
        }

        let run_a = run_scenario();
        let run_b = run_scenario();
        assert_eq!(run_a, run_b);
        assert_ne!(run_a.0, 0);
        assert_ne!(run_a.1, 0);
        assert_ne!(run_a.2, 0);
        assert_ne!(run_a.3, 0);
    }

    #[test]
    fn world_clock_advance_carries_day_when_narrowing_rounds_to_midnight() {
        let mut clock = WorldClock::new(10, 23.99972152709961_f32, 5, Season::Autumn);
        clock.advance(1, 1.0_f32 / 3600.0_f32);
        assert_eq!(clock.tick, 11);
        assert_eq!(clock.day, 6);
        assert_eq!(clock.hour_of_day, 0.0);

        let mut max_clock = WorldClock::new(0, 23.99972152709961_f32, u32::MAX, Season::Winter);
        max_clock.advance(1, 1.0_f32 / 3600.0_f32);
        assert_eq!(max_clock.day, u32::MAX);
        assert_eq!(max_clock.hour_of_day, 0.0);
    }
}
