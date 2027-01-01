//! Fixed-rate (120 Hz) survival vitals meters, disabled-meter bitmask, state effects, pulses, and successors.

use bevy_ecs::prelude::{Component, Entity, Local, Query, Res, ResMut, Resource, World};
use bevy_math::Vec3;
use foreplay_core::ForeplayTransform3D;
use foreplay_core::causal_field::ResponseEnv;
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::causal_ecs::{CausalEnvResource, CausalWorldFieldResource, ResponsePaletteResource};
use crate::clock::{SimClock, SimRng};
use crate::events::{SimEventQueue, SimOutcome, VitalsCmd};
use crate::ids::{EffectId, MeterId, StableEntityIndex, StableSimId};
use crate::world_env::RegionMembership;

/// Static definition of a survival meter (e.g. Hunger, Thirst, Health, Stamina, Temperature).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeterDef {
    pub id: MeterId,
    pub min: f64,
    pub max: f64,
    pub initial: f64,
    /// Per-second rate of change (negative = drain, positive = regen). Applied as `rate_per_sec / hz`.
    pub rate_per_sec: f64,
    /// Optional low threshold emitting an edge event when crossed downward.
    pub low_threshold: Option<f64>,
    /// Optional high threshold emitting an edge event when crossed upward.
    pub high_threshold: Option<f64>,
}

/// Static definition of a timed survival state effect (e.g. Poisoned, Dehydrated, FoodPoisoning).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateEffectDef {
    pub id: EffectId,
    /// Duration in seconds; converted to ticks via `(duration_secs * hz).ceil()`.
    pub duration_secs: f64,
    /// Optional periodic pulse cadence in seconds; converted via `(pulse_secs * hz).round().max(1)`.
    pub pulse_interval_secs: Option<f64>,
    /// Meter affected on each pulse.
    pub pulse_meter: Option<MeterId>,
    /// Delta applied to `pulse_meter` on each pulse.
    pub pulse_delta: f64,
    /// Effects cancelled when this effect is applied.
    pub cancels: Vec<EffectId>,
    /// Optional successor effect activated immediately upon natural expiry.
    pub successor: Option<EffectId>,
}

/// Converts a duration in seconds to fixed simulation ticks using half-up rounding
/// (`0` for non-positive or non-finite values, otherwise `max(1, floor(duration * hz + 0.5))`).
#[must_use]
pub fn duration_to_ticks(duration_secs: f64, hz: u32) -> u32 {
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return 0;
    }
    ((duration_secs * f64::from(hz.max(1)) + 0.5)
        .floor()
        .max(1.0)) as u32
}

/// Converts a pulse cadence in seconds to fixed simulation ticks (`(seconds * hz).round().max(1)`).
#[must_use]
pub fn pulse_to_ticks(pulse_secs: f64, hz: u32) -> u32 {
    (pulse_secs.max(0.0) * f64::from(hz.max(1)))
        .round()
        .max(1.0) as u32
}

/// Optional per-meter dynamic survival rules (`regen`, `drain`, default drain mode, and threshold effects).
///
/// Mirrors `AC_CH_Attribute_Manager_Base` non-persistent meter policy (`HYPER_SPEC.md` §5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeterRules {
    /// Per-second regeneration rate when the meter is not draining.
    pub regen: f64,
    /// Per-second drain rate when the meter is draining.
    pub drain: f64,
    /// Whether this meter drains by default every tick (e.g. Food, Hydration, Energy).
    pub default_drains: bool,
    /// Effect activated when crossing `<= low_threshold` and removed when crossing `> low_threshold`.
    pub low_effect: Option<EffectId>,
    /// Effect activated when crossing `<= min` and removed when crossing `> min`.
    pub zero_effect: Option<EffectId>,
}

/// Optional per-effect dynamic survival rules (speed multiplier, multi-pulses, rate modifiers, multi-successors).
///
/// Mirrors `F_State_Effects` / `DT_Attribute_State_Effects` (`HYPER_SPEC.md` §5).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectRules {
    /// Multiplicative movement speed modifier while active (defaults to `1.0`).
    pub speed_multiplier: f64,
    /// All `(interval_secs, delta)` pulses applied to the tick's pulse meter.
    pub pulses: Vec<(f64, f64)>,
    /// Per-meter `(meter, drain_delta, regen_delta)` rate modifiers while active.
    pub rate_modifiers: Vec<(MeterId, f64, f64)>,
    /// Ordered list of successor effects activated on natural expiry (or explicit removal with successors).
    pub successors: Vec<EffectId>,
}

impl Default for EffectRules {
    fn default() -> Self {
        Self {
            speed_multiplier: 1.0,
            pulses: Vec::new(),
            rate_modifiers: Vec::new(),
            successors: Vec::new(),
        }
    }
}

/// Hyper `Bleeding` auto-recovery early chance (`0.75`).
pub const HYPER_BLEEDING_RECOVERY_CHANCE: f32 = 0.75;

/// Hyper `Bleeding` early auto-recovery deadline (`10 s` at `120 Hz`).
pub const HYPER_BLEEDING_EARLY_TICKS: u32 = 1_200;

/// Hyper `Bleeding` late auto-recovery deadline (`120 s` at `120 Hz`).
pub const HYPER_BLEEDING_LATE_TICKS: u32 = 14_400;

/// Deterministic SplitMix64 auto-recovery deadline policy registered on [`SurvivalSchema`].
///
/// Mirrors `BP_State_Effect::Start Auto Recover Timer` (`conditions.rs:41-46`):
/// `Bleeding` draws `early_ticks = 1_200` (10 s) with `chance = 0.75`, else `late_ticks = 14_400` (120 s).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutoRecoveryPolicy {
    pub effect: EffectId,
    pub chance: f32,
    pub early_ticks: u32,
    pub late_ticks: u32,
}

impl AutoRecoveryPolicy {
    /// Returns the canonical Hyper `Bleeding` auto-recovery policy (`0.75`, `1_200`, `14_400`).
    #[must_use]
    pub const fn bleeding_default(effect: EffectId) -> Self {
        Self {
            effect,
            chance: HYPER_BLEEDING_RECOVERY_CHANCE,
            early_ticks: HYPER_BLEEDING_EARLY_TICKS,
            late_ticks: HYPER_BLEEDING_LATE_TICKS,
        }
    }

    /// Deterministic FNV-1a 64-bit signature of this policy.
    #[must_use]
    pub const fn policy_sig(&self) -> u64 {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut h = OFFSET;
        let words = [
            self.effect.0,
            self.chance.to_bits(),
            self.early_ticks,
            self.late_ticks,
        ];
        let mut i = 0;
        while i < words.len() {
            let bytes = words[i].to_le_bytes();
            let mut j = 0;
            while j < 4 {
                h ^= bytes[j] as u64;
                h = h.wrapping_mul(PRIME);
                j += 1;
            }
            i += 1;
        }
        h
    }

    /// Evaluates the exact SplitMix64 counter draw (`conditions.rs:41-46`) for `activation_count`.
    #[must_use]
    pub fn sample_deadline(&self, activation_count: u64) -> u32 {
        let mut x = activation_count.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let sample = ((x ^ (x >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0;
        if sample < f64::from(self.chance) {
            self.early_ticks
        } else {
            self.late_ticks
        }
    }
}

/// Per-entity counter-based SplitMix64 auto-recovery state (`HYPER_SPEC.md` §5).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryRngState {
    pub activation_count: u64,
    pub policy_sig: u64,
    #[serde(default)]
    pub override_deadline: Option<u32>,
}

impl RecoveryRngState {
    /// Records a new effect activation under `policy`, incrementing `activation_count`, updating
    /// `policy_sig`, clearing any prior `override_deadline`, and returning the sampled deadline ticks.
    pub fn record_activation(&mut self, policy: &AutoRecoveryPolicy) -> u32 {
        self.activation_count = self.activation_count.saturating_add(1).max(1);
        self.policy_sig = policy.policy_sig();
        self.override_deadline = None;
        policy.sample_deadline(self.activation_count)
    }

    /// Resolves the active deadline in ticks for `policy`, honoring a persisted `override_deadline`
    /// before falling back to the SplitMix64 draw on `activation_count`.
    #[must_use]
    pub fn deadline_for(&self, policy: &AutoRecoveryPolicy) -> Option<u64> {
        if let Some(override_ticks) = self.override_deadline {
            return Some(u64::from(override_ticks));
        }
        if self.activation_count == 0
            || (self.policy_sig != 0 && self.policy_sig != policy.policy_sig())
        {
            return None;
        }
        Some(u64::from(policy.sample_deadline(self.activation_count)))
    }
}

/// World-prop / actor health component (`AC_Actor_Health_Abstract`, defaults `100.0 / 100.0`).
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActorHealth {
    pub current: f32,
    pub max: f32,
}

impl Default for ActorHealth {
    fn default() -> Self {
        Self {
            current: 100.0,
            max: 100.0,
        }
    }
}

impl ActorHealth {
    /// Creates an `ActorHealth` initialized to `max / max` (sanitizing non-finite or negative inputs).
    #[must_use]
    pub fn new(max: f32) -> Self {
        let clamped_max = if max.is_finite() {
            max.max(0.0)
        } else {
            100.0
        };
        Self {
            current: clamped_max,
            max: clamped_max,
        }
    }

    /// Applies `amount` damage, rejecting non-finite values with [`SimError::NonFiniteVitalValue`].
    /// Returns `Ok(true)` if `current` crossed down to `0.0` on this call.
    pub fn apply_damage(&mut self, amount: f32) -> Result<bool, SimError> {
        if !amount.is_finite() {
            return Err(SimError::NonFiniteVitalValue {
                value: f64::from(amount),
            });
        }
        let max_hp = if self.max.is_finite() {
            self.max.max(0.0)
        } else {
            0.0
        };
        let prev = if self.current.is_finite() {
            self.current.clamp(0.0, max_hp)
        } else {
            0.0
        };
        let dmg = amount.max(0.0);
        self.current = (prev - dmg).clamp(0.0, max_hp);
        Ok(prev > 0.0 && self.current <= 0.0)
    }
}

/// O(1) schema resource holding meter and state-effect definitions indexed by `u32` ID.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurvivalSchema {
    meters: Vec<Option<MeterDef>>,
    effects: Vec<Option<StateEffectDef>>,
    #[serde(default)]
    meter_rules: Vec<Option<MeterRules>>,
    #[serde(default)]
    effect_rules: Vec<Option<EffectRules>>,
    #[serde(default)]
    auto_recovery_policies: Vec<Option<AutoRecoveryPolicy>>,
}

impl SurvivalSchema {
    /// Creates an empty survival schema.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a meter definition at `def.id`.
    pub fn register_meter(&mut self, def: MeterDef) {
        let idx = def.id.index();
        if idx >= self.meters.len() {
            self.meters.resize(idx + 1, None);
        }
        self.meters[idx] = Some(def);
    }

    /// Registers dynamic per-meter rules at `id`.
    pub fn register_meter_rules(&mut self, id: MeterId, rules: MeterRules) {
        let idx = id.index();
        if idx >= self.meter_rules.len() {
            self.meter_rules.resize(idx + 1, None);
        }
        self.meter_rules[idx] = Some(rules);
    }

    /// Registers a state effect definition at `def.id`.
    pub fn register_effect(&mut self, def: StateEffectDef) {
        let idx = def.id.index();
        if idx >= self.effects.len() {
            self.effects.resize(idx + 1, None);
        }
        self.effects[idx] = Some(def);
    }

    /// Registers dynamic per-effect rules at `id`.
    pub fn register_effect_rules(&mut self, id: EffectId, rules: EffectRules) {
        let idx = id.index();
        if idx >= self.effect_rules.len() {
            self.effect_rules.resize(idx + 1, None);
        }
        self.effect_rules[idx] = Some(rules);
    }

    /// Registers an [`AutoRecoveryPolicy`] for `policy.effect`.
    pub fn register_auto_recovery(&mut self, policy: AutoRecoveryPolicy) {
        let idx = policy.effect.index();
        if idx >= self.auto_recovery_policies.len() {
            self.auto_recovery_policies.resize(idx + 1, None);
        }
        self.auto_recovery_policies[idx] = Some(policy);
    }

    /// Looks up the [`AutoRecoveryPolicy`] registered for `id`, if any.
    #[must_use]
    pub fn auto_recovery_policy(&self, id: EffectId) -> Option<&AutoRecoveryPolicy> {
        self.auto_recovery_policies
            .get(id.index())
            .and_then(Option::as_ref)
    }

    /// Looks up a meter definition in O(1).
    #[must_use]
    pub fn meter(&self, id: MeterId) -> Option<&MeterDef> {
        self.meters.get(id.index()).and_then(Option::as_ref)
    }

    /// Mutably looks up a meter definition in O(1).
    #[must_use]
    pub fn meter_mut(&mut self, id: MeterId) -> Option<&mut MeterDef> {
        self.meters.get_mut(id.index()).and_then(Option::as_mut)
    }

    /// Looks up dynamic per-meter rules in O(1).
    #[must_use]
    pub fn meter_rules(&self, id: MeterId) -> Option<&MeterRules> {
        self.meter_rules.get(id.index()).and_then(Option::as_ref)
    }

    /// Mutably looks up dynamic per-meter rules in O(1).
    #[must_use]
    pub fn meter_rules_mut(&mut self, id: MeterId) -> Option<&mut MeterRules> {
        self.meter_rules
            .get_mut(id.index())
            .and_then(Option::as_mut)
    }

    /// Looks up a state effect definition in O(1).
    #[must_use]
    pub fn effect(&self, id: EffectId) -> Option<&StateEffectDef> {
        self.effects.get(id.index()).and_then(Option::as_ref)
    }

    /// Looks up dynamic per-effect rules in O(1).
    #[must_use]
    pub fn effect_rules(&self, id: EffectId) -> Option<&EffectRules> {
        self.effect_rules.get(id.index()).and_then(Option::as_ref)
    }

    /// Iterates over all registered meter definitions in ascending `MeterId` order.
    pub fn all_meters(&self) -> impl Iterator<Item = &MeterDef> {
        self.meters.iter().filter_map(Option::as_ref)
    }
}

/// Runtime state of a single survival meter with edge-detection latches.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeterState {
    pub id: MeterId,
    pub value: f64,
    pub was_below_low: bool,
    pub was_above_high: bool,
}

/// Per-entity survival vital meters with a 64-bit disabled-meter bitmask.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurvivalMeters {
    pub meters: Vec<MeterState>,
    /// Bit `1u64 << meter.0` set means that meter is disabled (no tick drain/regen or pulse).
    pub disabled_mask: u64,
}

impl SurvivalMeters {
    /// Initializes all meters registered in `schema` at their configured initial values.
    #[must_use]
    pub fn from_schema(schema: &SurvivalSchema) -> Self {
        let meters = schema
            .all_meters()
            .map(|def| {
                let value = def.initial.clamp(def.min, def.max);
                MeterState {
                    id: def.id,
                    value,
                    was_below_low: def.low_threshold.is_some_and(|t| value <= t),
                    was_above_high: def.high_threshold.is_some_and(|t| value >= t),
                }
            })
            .collect();
        Self {
            meters,
            disabled_mask: 0,
        }
    }

    /// Returns the bitmask bit for `meter` (for `meter.0 < 64`).
    #[must_use]
    const fn meter_bit(meter: MeterId) -> u64 {
        if meter.0 < 64 { 1u64 << meter.0 } else { 0 }
    }

    /// Returns `true` if `meter` is currently disabled.
    #[must_use]
    pub const fn is_disabled(&self, meter: MeterId) -> bool {
        (self.disabled_mask & Self::meter_bit(meter)) != 0
    }

    /// Enables or disables `meter` in the bitmask.
    pub fn set_enabled(&mut self, meter: MeterId, enabled: bool) {
        let bit = Self::meter_bit(meter);
        if enabled {
            self.disabled_mask &= !bit;
        } else {
            self.disabled_mask |= bit;
        }
    }

    /// Returns the current value of `meter`.
    #[must_use]
    pub fn get(&self, meter: MeterId) -> Option<f64> {
        self.meters.iter().find(|m| m.id == meter).map(|m| m.value)
    }

    /// Adjusts `meter` by `delta` (clamped to `[def.min, def.max]`), emitting threshold edge outcomes.
    pub fn apply_delta(
        &mut self,
        entity: StableSimId,
        meter: MeterId,
        delta: f64,
        schema: &SurvivalSchema,
        outcomes: &mut SimEventQueue<SimOutcome>,
    ) -> Result<f64, SimError> {
        let def = schema.meter(meter).ok_or(SimError::UnknownMeter(meter))?;
        let state = self
            .meters
            .iter_mut()
            .find(|m| m.id == meter)
            .ok_or(SimError::UnknownMeter(meter))?;
        state.value = (state.value + delta).clamp(def.min, def.max);
        check_threshold_edges(entity, state, def, outcomes);
        Ok(state.value)
    }
}

fn check_threshold_edges(
    entity: StableSimId,
    state: &mut MeterState,
    def: &MeterDef,
    outcomes: &mut SimEventQueue<SimOutcome>,
) {
    if let Some(low) = def.low_threshold {
        let now_low = state.value <= low;
        if now_low && !state.was_below_low {
            outcomes.push(SimOutcome::MeterThresholdCrossed {
                entity,
                meter: state.id,
                crossed_low: true,
                value: state.value,
            });
        }
        state.was_below_low = now_low;
    }
    if let Some(high) = def.high_threshold {
        let now_high = state.value >= high;
        if now_high && !state.was_above_high {
            outcomes.push(SimOutcome::MeterThresholdCrossed {
                entity,
                meter: state.id,
                crossed_low: false,
                value: state.value,
            });
        }
        state.was_above_high = now_high;
    }
}

/// Active timed survival state effect instance on an entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveStateEffect {
    pub effect: EffectId,
    pub remaining_ticks: u32,
    pub ticks_until_pulse: Option<u32>,
}

/// Component tracking active survival state effects on an entity.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveStateEffects {
    pub active: Vec<ActiveStateEffect>,
}

impl ActiveStateEffects {
    /// Returns `true` if `effect` is currently active.
    #[must_use]
    pub fn has_effect(&self, effect: EffectId) -> bool {
        self.active.iter().any(|e| e.effect == effect)
    }

    /// Applies `effect` according to `schema` (cancelling conflicting effects and refreshing duration).
    pub fn apply_effect(
        &mut self,
        entity: StableSimId,
        effect_id: EffectId,
        hz: u32,
        schema: &SurvivalSchema,
        outcomes: &mut SimEventQueue<SimOutcome>,
    ) -> Result<(), SimError> {
        let def = schema
            .effect(effect_id)
            .ok_or(SimError::UnknownEffect(effect_id))?;

        if !def.cancels.is_empty() {
            self.active.retain(|a| !def.cancels.contains(&a.effect));
        }

        let remaining_ticks = duration_to_ticks(def.duration_secs, hz);
        let ticks_until_pulse = def.pulse_interval_secs.map(|s| pulse_to_ticks(s, hz));
        let instance = ActiveStateEffect {
            effect: effect_id,
            remaining_ticks,
            ticks_until_pulse,
        };

        if let Some(existing) = self.active.iter_mut().find(|a| a.effect == effect_id) {
            *existing = instance;
        } else {
            self.active.push(instance);
        }
        outcomes.push(SimOutcome::EffectApplied {
            entity,
            effect: effect_id,
        });
        Ok(())
    }

    /// Removes `effect_id` if present.
    pub fn remove_effect(&mut self, effect_id: EffectId) -> bool {
        let before = self.active.len();
        self.active.retain(|a| a.effect != effect_id);
        self.active.len() != before
    }
}

/// Optional component tracking 64-bit elapsed tick ages of active state effects (sorted by `EffectId`).
///
/// Mirrors `BP_State_Effect` elapsed tick counters, supporting infinite-duration effects and
/// dynamic recovery deadlines (`HYPER_SPEC.md` §5).
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectTickAges {
    pub ages: Vec<(EffectId, u64)>,
}

impl EffectTickAges {
    /// Returns the elapsed age in ticks of `effect` if active.
    #[must_use]
    pub fn get(&self, effect: EffectId) -> Option<u64> {
        self.ages
            .binary_search_by_key(&effect, |&(id, _)| id)
            .ok()
            .map(|idx| self.ages[idx].1)
    }

    /// Inserts or updates the elapsed tick age of `effect`, maintaining ascending `EffectId` order.
    pub fn set(&mut self, effect: EffectId, age: u64) {
        match self.ages.binary_search_by_key(&effect, |&(id, _)| id) {
            Ok(idx) => self.ages[idx].1 = age,
            Err(idx) => self.ages.insert(idx, (effect, age)),
        }
    }

    /// Removes `effect` if present, returning `true` if removed.
    pub fn remove(&mut self, effect: EffectId) -> bool {
        match self.ages.binary_search_by_key(&effect, |&(id, _)| id) {
            Ok(idx) => {
                self.ages.remove(idx);
                true
            }
            Err(_) => false,
        }
    }

    /// Clears all tracked effect ages.
    pub fn clear(&mut self) {
        self.ages.clear();
    }
}

/// Per-tick authoritative survival inputs for [`step_vitals_authoritative_in_world`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VitalsTickInput<'a> {
    /// Optional meter forced into drain mode for this tick (e.g. underwater Oxygen or drain pad).
    pub forced_drain: Option<MeterId>,
    /// Meter receiving effect pulses and `external_pulse_delta` (typically Health).
    pub pulse_meter: Option<MeterId>,
    /// External per-tick delta added to pulse sum before negative exposure scaling.
    pub external_pulse_delta: f64,
    /// Multiplier applied to negative net pulse (`if pulse < 0.0 { pulse *= exposure }`).
    pub negative_pulse_scale: f64,
    /// Optional per-effect dynamic expiry deadlines `(effect_id, deadline_ticks)`.
    pub effect_deadlines: &'a [(EffectId, u64)],
}

fn collect_meter_threshold_crossings(
    def: &MeterDef,
    rules: Option<&MeterRules>,
    old: f64,
    new: f64,
    out: &mut Vec<(EffectId, bool)>,
) {
    let Some(rules) = rules else {
        return;
    };
    if let (Some(low_mark), Some(low_tag)) = (def.low_threshold, rules.low_effect)
        && (old <= low_mark) != (new <= low_mark)
    {
        out.push((low_tag, new <= low_mark));
    }
    if let Some(zero_tag) = rules.zero_effect
        && (old <= def.min) != (new <= def.min)
    {
        out.push((zero_tag, new <= def.min));
    }
}

#[allow(clippy::too_many_arguments)]
fn activate_effect_components(
    entity: StableSimId,
    effect_id: EffectId,
    hz: u32,
    schema: &SurvivalSchema,
    effects: &mut ActiveStateEffects,
    mut ages: Option<&mut EffectTickAges>,
    mut recovery: Option<&mut RecoveryRngState>,
    outcomes: &mut SimEventQueue<SimOutcome>,
) -> bool {
    let Some(def) = schema.effect(effect_id) else {
        return false;
    };
    for &cancel in &def.cancels {
        effects.remove_effect(cancel);
        if let Some(a) = ages.as_deref_mut() {
            a.remove(cancel);
        }
        if schema.auto_recovery_policy(cancel).is_some()
            && let Some(rng_state) = recovery.as_deref_mut()
        {
            rng_state.override_deadline = None;
        }
    }
    let auto_deadline = if let (Some(rng_state), Some(policy)) = (
        recovery.as_deref_mut(),
        schema.auto_recovery_policy(effect_id),
    ) {
        Some(rng_state.record_activation(policy))
    } else {
        None
    };
    let remaining_ticks = if def.duration_secs > 0.0 {
        duration_to_ticks(def.duration_secs, hz)
    } else if let Some(deadline) = auto_deadline {
        deadline
    } else {
        u32::MAX
    };
    let ticks_until_pulse = def.pulse_interval_secs.map(|s| pulse_to_ticks(s, hz));
    let instance = ActiveStateEffect {
        effect: effect_id,
        remaining_ticks,
        ticks_until_pulse,
    };
    match effects
        .active
        .binary_search_by_key(&effect_id, |a| a.effect)
    {
        Ok(idx) => effects.active[idx] = instance,
        Err(idx) => effects.active.insert(idx, instance),
    }
    if let Some(a) = ages.as_deref_mut() {
        a.set(effect_id, 0);
    }
    outcomes.push(SimOutcome::EffectApplied {
        entity,
        effect: effect_id,
    });
    true
}

fn remove_effect_components(
    effect_id: EffectId,
    schema: &SurvivalSchema,
    effects: &mut ActiveStateEffects,
    ages: Option<&mut EffectTickAges>,
    recovery: Option<&mut RecoveryRngState>,
) -> bool {
    let removed_a = effects.remove_effect(effect_id);
    let removed_b = ages.is_some_and(|a| a.remove(effect_id));
    let removed = removed_a || removed_b;
    if removed
        && schema.auto_recovery_policy(effect_id).is_some()
        && let Some(rng_state) = recovery
    {
        rng_state.override_deadline = None;
    }
    removed
}

struct VitalsEffectTarget<'a> {
    entity: StableSimId,
    hz: u32,
    schema: &'a SurvivalSchema,
    effects: &'a mut ActiveStateEffects,
    ages: Option<&'a mut EffectTickAges>,
    recovery: Option<&'a mut RecoveryRngState>,
    outcomes: &'a mut SimEventQueue<SimOutcome>,
}

fn apply_crossings_components(
    target: &mut VitalsEffectTarget<'_>,
    crossings: &[(EffectId, bool)],
    activated: &mut Vec<EffectId>,
) {
    for &(effect_id, add) in crossings {
        if add {
            if activate_effect_components(
                target.entity,
                effect_id,
                target.hz,
                target.schema,
                target.effects,
                target.ages.as_deref_mut(),
                target.recovery.as_deref_mut(),
                target.outcomes,
            ) {
                activated.push(effect_id);
            }
        } else {
            remove_effect_components(
                effect_id,
                target.schema,
                target.effects,
                target.ages.as_deref_mut(),
                target.recovery.as_deref_mut(),
            );
        }
    }
}

fn add_meter_pulse(pulses: &mut Vec<(MeterId, f64)>, meter: MeterId, delta: f64) {
    if let Some((_, existing)) = pulses.iter_mut().find(|(id, _)| *id == meter) {
        *existing += delta;
    } else {
        pulses.push((meter, delta));
    }
}

/// Reusable per-system scratch buffers eliminating per-entity, per-tick heap allocations
/// inside [`step_survival_vitals`].
#[derive(Debug, Default)]
pub struct VitalsScratch {
    meter_pulses: Vec<(MeterId, f64)>,
    expired: Vec<EffectId>,
    crossings: Vec<(EffectId, bool)>,
    activated: Vec<EffectId>,
}

impl VitalsScratch {
    #[inline]
    fn clear(&mut self) {
        self.meter_pulses.clear();
        self.expired.clear();
        self.crossings.clear();
        self.activated.clear();
    }
}

/// Unified single-source-of-truth vitals stepper shared by both `step_vitals_authoritative_in_world`
/// and scheduled `step_survival_vitals`.
#[allow(clippy::too_many_arguments)]
fn step_entity_vitals_core(
    stable_id: StableSimId,
    hz: u32,
    schema: &SurvivalSchema,
    meters: &mut SurvivalMeters,
    effects: Option<&mut ActiveStateEffects>,
    ages: Option<&mut EffectTickAges>,
    recovery: Option<&mut RecoveryRngState>,
    input: &VitalsTickInput<'_>,
    outcomes: &mut SimEventQueue<SimOutcome>,
) -> Vec<EffectId> {
    let mut scratch = VitalsScratch::default();
    step_entity_vitals_into(
        stable_id,
        hz,
        schema,
        meters,
        effects,
        ages,
        recovery,
        input,
        outcomes,
        &mut scratch,
    );
    scratch.activated
}

/// Zero-allocation inner stepper writing into caller-owned `scratch` buffers.
#[allow(clippy::too_many_arguments)]
fn step_entity_vitals_into(
    stable_id: StableSimId,
    hz: u32,
    schema: &SurvivalSchema,
    meters: &mut SurvivalMeters,
    mut effects: Option<&mut ActiveStateEffects>,
    mut ages: Option<&mut EffectTickAges>,
    mut recovery: Option<&mut RecoveryRngState>,
    input: &VitalsTickInput<'_>,
    outcomes: &mut SimEventQueue<SimOutcome>,
    scratch: &mut VitalsScratch,
) {
    scratch.clear();
    let hz_f64 = f64::from(hz.max(1));

    // 1. Advance active effect clocks, accumulate per-meter pulses (BEFORE expiry), and collect expired effects.
    let meter_pulses = &mut scratch.meter_pulses;
    if let Some(pm) = input.pulse_meter
        && input.external_pulse_delta != 0.0
    {
        add_meter_pulse(meter_pulses, pm, input.external_pulse_delta);
    }

    let expired = &mut scratch.expired;
    if let Some(ages_comp) = ages.as_deref_mut() {
        // Ensure any effect present in ActiveStateEffects is tracked in EffectTickAges.
        if let Some(effs) = effects.as_deref() {
            for active in &effs.active {
                if ages_comp.get(active.effect).is_none() {
                    ages_comp.set(active.effect, 0);
                }
            }
        }
        for (effect_id, age) in &mut ages_comp.ages {
            *age = age.saturating_add(1);
            let cur_age = *age;
            let target_meter = input
                .pulse_meter
                .or_else(|| schema.effect(*effect_id).and_then(|d| d.pulse_meter));
            if let Some(rules) = schema.effect_rules(*effect_id) {
                for &(seconds, amount) in &rules.pulses {
                    let period = ((seconds * hz_f64).round() as u64).max(1);
                    if cur_age.is_multiple_of(period)
                        && let Some(pm) = target_meter
                    {
                        add_meter_pulse(meter_pulses, pm, amount);
                    }
                }
            } else if let Some(def) = schema.effect(*effect_id)
                && let Some(seconds) = def.pulse_interval_secs
            {
                let period = ((seconds * hz_f64).round() as u64).max(1);
                if cur_age.is_multiple_of(period)
                    && let Some(pm) = target_meter
                {
                    add_meter_pulse(meter_pulses, pm, def.pulse_delta);
                }
            }
            let duration_expired = schema.effect(*effect_id).is_some_and(|def| {
                def.duration_secs > 0.0
                    && cur_age >= u64::from(duration_to_ticks(def.duration_secs, hz))
            });
            let deadline_expired = input
                .effect_deadlines
                .iter()
                .any(|&(id, deadline)| id == *effect_id && cur_age >= deadline);
            let recovery_expired = recovery
                .as_deref()
                .zip(schema.auto_recovery_policy(*effect_id))
                .and_then(|(rng_state, policy)| rng_state.deadline_for(policy))
                .is_some_and(|deadline| cur_age >= deadline);
            if duration_expired || deadline_expired || recovery_expired {
                expired.push(*effect_id);
            }
        }

        // Keep ActiveStateEffects counters synchronized with EffectTickAges.
        if let Some(effs) = effects.as_deref_mut() {
            for active in &mut effs.active {
                if active.remaining_ticks != u32::MAX && active.remaining_ticks > 0 {
                    active.remaining_ticks -= 1;
                }
                if let Some(ref mut pulse_rem) = active.ticks_until_pulse {
                    if *pulse_rem <= 1 {
                        if let Some(interval) = schema
                            .effect(active.effect)
                            .and_then(|d| d.pulse_interval_secs)
                        {
                            *pulse_rem = pulse_to_ticks(interval, hz);
                        }
                    } else {
                        *pulse_rem -= 1;
                    }
                }
            }
        }
    } else if let Some(effs) = effects.as_deref_mut() {
        for active in &mut effs.active {
            let effect_id = active.effect;
            let target_meter = input
                .pulse_meter
                .or_else(|| schema.effect(effect_id).and_then(|d| d.pulse_meter));
            // If an override_deadline was loaded onto RecoveryRngState for an otherwise infinite effect, adopt it.
            if active.remaining_ticks == u32::MAX
                && let Some(deadline) = recovery
                    .as_deref()
                    .zip(schema.auto_recovery_policy(effect_id))
                    .and_then(|(rng_state, policy)| rng_state.deadline_for(policy))
            {
                active.remaining_ticks = deadline.min(u64::from(u32::MAX)) as u32;
            }
            let total_ticks: Option<u64> = schema
                .effect(effect_id)
                .filter(|d| d.duration_secs > 0.0)
                .map(|d| u64::from(duration_to_ticks(d.duration_secs, hz)))
                .or_else(|| {
                    recovery
                        .as_deref()
                        .zip(schema.auto_recovery_policy(effect_id))
                        .and_then(|(rng_state, policy)| rng_state.deadline_for(policy))
                });
            if let Some(rules) = schema.effect_rules(effect_id)
                && !rules.pulses.is_empty()
                && let Some(total) = total_ticks
            {
                let cur_age = total
                    .saturating_sub(u64::from(active.remaining_ticks))
                    .saturating_add(1);
                for &(seconds, amount) in &rules.pulses {
                    let period = ((seconds * hz_f64).round() as u64).max(1);
                    if cur_age.is_multiple_of(period)
                        && let Some(pm) = target_meter
                    {
                        add_meter_pulse(meter_pulses, pm, amount);
                    }
                }
                if let Some(ref mut pulse_rem) = active.ticks_until_pulse {
                    if *pulse_rem <= 1 {
                        if let Some(interval) = schema
                            .effect(effect_id)
                            .and_then(|d| d.pulse_interval_secs)
                        {
                            *pulse_rem = pulse_to_ticks(interval, hz);
                        }
                    } else {
                        *pulse_rem -= 1;
                    }
                }
            } else if let Some(ref mut pulse_rem) = active.ticks_until_pulse {
                if *pulse_rem <= 1 {
                    if let Some(def) = schema.effect(effect_id)
                        && let Some(pm) = target_meter
                    {
                        add_meter_pulse(meter_pulses, pm, def.pulse_delta);
                    }
                    if let Some(interval) = schema
                        .effect(effect_id)
                        .and_then(|d| d.pulse_interval_secs)
                    {
                        *pulse_rem = pulse_to_ticks(interval, hz);
                    }
                } else {
                    *pulse_rem -= 1;
                }
            }

            if active.remaining_ticks != u32::MAX {
                if active.remaining_ticks <= 1 {
                    active.remaining_ticks = 0;
                    expired.push(effect_id);
                } else {
                    active.remaining_ticks -= 1;
                }
            }
        }
    }

    for (_, pulse) in meter_pulses.iter_mut() {
        if *pulse < 0.0 {
            *pulse *= input.negative_pulse_scale;
        }
    }

    // 2. Step each enabled survival meter with active-effect rate modifiers and accumulated pulses.
    let disabled_mask = meters.disabled_mask;
    let crossings = &mut scratch.crossings;
    for state in &mut meters.meters {
        let bit = if state.id.0 < 64 {
            1u64 << state.id.0
        } else {
            0
        };
        if (disabled_mask & bit) != 0 {
            continue;
        }
        let Some(def) = schema.meter(state.id) else {
            continue;
        };
        let rules = schema.meter_rules(state.id);
        let rate = if let Some(r) = rules {
            let mut loss = r.drain;
            let mut regen = r.regen;
            if let Some(ages_comp) = ages.as_deref() {
                for &(eff_id, _) in &ages_comp.ages {
                    if let Some(eff_rules) = schema.effect_rules(eff_id) {
                        for &(m_id, d_loss, d_regen) in &eff_rules.rate_modifiers {
                            if m_id == state.id {
                                loss += d_loss;
                                regen += d_regen;
                            }
                        }
                    }
                }
            } else if let Some(effs) = effects.as_deref() {
                for active in &effs.active {
                    if let Some(eff_rules) = schema.effect_rules(active.effect) {
                        for &(m_id, d_loss, d_regen) in &eff_rules.rate_modifiers {
                            if m_id == state.id {
                                loss += d_loss;
                                regen += d_regen;
                            }
                        }
                    }
                }
            }
            if r.default_drains || input.forced_drain == Some(state.id) {
                -loss.max(0.0)
            } else {
                regen.max(0.0)
            }
        } else {
            def.rate_per_sec
        };

        let pulse_delta = meter_pulses
            .iter()
            .find(|(m_id, _)| *m_id == state.id)
            .map_or(0.0, |(_, delta)| *delta);
        if rate == 0.0 && pulse_delta == 0.0 {
            continue;
        }
        let old = state.value;
        state.value = (old + rate / hz_f64 + pulse_delta).clamp(def.min, def.max);
        let updated = state.value;
        check_threshold_edges(stable_id, state, def, outcomes);
        collect_meter_threshold_crossings(def, rules, old, updated, crossings);
    }

    // 3. Remove expired effects and activate their successors.
    let activated = &mut scratch.activated;
    if let Some(effs) = effects.as_deref_mut() {
        for &effect_id in expired.iter() {
            remove_effect_components(
                effect_id,
                schema,
                effs,
                ages.as_deref_mut(),
                recovery.as_deref_mut(),
            );
            outcomes.push(SimOutcome::EffectExpired {
                entity: stable_id,
                effect: effect_id,
            });
            if let Some(rules) = schema.effect_rules(effect_id) {
                for &next in &rules.successors {
                    if activate_effect_components(
                        stable_id,
                        next,
                        hz,
                        schema,
                        effs,
                        ages.as_deref_mut(),
                        recovery.as_deref_mut(),
                        outcomes,
                    ) {
                        activated.push(next);
                    }
                }
            } else if let Some(next) = schema.effect(effect_id).and_then(|d| d.successor)
                && activate_effect_components(
                    stable_id,
                    next,
                    hz,
                    schema,
                    effs,
                    ages.as_deref_mut(),
                    recovery.as_deref_mut(),
                    outcomes,
                )
            {
                activated.push(next);
            }
        }

        // 4. Apply meter threshold crossings.
        if !crossings.is_empty() {
            let mut target = VitalsEffectTarget {
                entity: stable_id,
                hz,
                schema,
                effects: effs,
                ages: ages.as_deref_mut(),
                recovery: recovery.as_deref_mut(),
                outcomes,
            };
            apply_crossings_components(&mut target, crossings, activated);
        }
    }
}

/// Authoritatively activates `effect_id` on `entity` inside `world`, cancelling conflicting effects
/// and resetting elapsed tick age to `0`. Returns `true` if `effect_id` was registered in [`SurvivalSchema`].
pub fn activate_effect_in_world(
    world: &mut World,
    stable_id: StableSimId,
    effect_id: EffectId,
) -> bool {
    let Some(entity) = world.resource::<StableEntityIndex>().get(stable_id) else {
        return false;
    };
    let hz = world.resource::<SimClock>().hz.max(1);
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let ok = world.resource_scope::<SurvivalSchema, _>(|world, schema| {
        let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
            return false;
        };
        let Ok((mut effects, mut ages, mut recovery)) = entity_mut.get_components_mut::<(
            &mut ActiveStateEffects,
            Option<&mut EffectTickAges>,
            Option<&mut RecoveryRngState>,
        )>() else {
            return false;
        };
        activate_effect_components(
            stable_id,
            effect_id,
            hz,
            &schema,
            &mut effects,
            ages.as_deref_mut(),
            recovery.as_deref_mut(),
            &mut outcomes,
        )
    });
    if !outcomes.is_empty() {
        world
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .extend(outcomes.drain());
    }
    ok
}

/// Authoritatively removes `effect_id` from `entity` inside `world`.
/// When `trigger_successors` is `true` and the effect was active, activates all configured successors
/// and returns their [`EffectId`]s in activation order.
pub fn remove_effect_in_world(
    world: &mut World,
    stable_id: StableSimId,
    effect_id: EffectId,
    trigger_successors: bool,
) -> Vec<EffectId> {
    let Some(entity) = world.resource::<StableEntityIndex>().get(stable_id) else {
        return Vec::new();
    };
    let hz = world.resource::<SimClock>().hz.max(1);
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let activated = world.resource_scope::<SurvivalSchema, _>(|world, schema| {
        let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
            return Vec::new();
        };
        let Ok((mut effects, mut ages, mut recovery)) = entity_mut.get_components_mut::<(
            &mut ActiveStateEffects,
            Option<&mut EffectTickAges>,
            Option<&mut RecoveryRngState>,
        )>() else {
            return Vec::new();
        };

        let mut activated = Vec::new();
        let removed = remove_effect_components(
            effect_id,
            &schema,
            &mut effects,
            ages.as_deref_mut(),
            recovery.as_deref_mut(),
        );
        if removed && trigger_successors {
            if let Some(rules) = schema.effect_rules(effect_id) {
                for &next in &rules.successors {
                    if activate_effect_components(
                        stable_id,
                        next,
                        hz,
                        &schema,
                        &mut effects,
                        ages.as_deref_mut(),
                        recovery.as_deref_mut(),
                        &mut outcomes,
                    ) {
                        activated.push(next);
                    }
                }
            } else if let Some(next) = schema.effect(effect_id).and_then(|d| d.successor)
                && activate_effect_components(
                    stable_id,
                    next,
                    hz,
                    &schema,
                    &mut effects,
                    ages.as_deref_mut(),
                    recovery.as_deref_mut(),
                    &mut outcomes,
                )
            {
                activated.push(next);
            }
        }
        activated
    });
    if !outcomes.is_empty() {
        world
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .extend(outcomes.drain());
    }
    activated
}

/// Authoritatively toggles `meter` in `entity`'s [`SurvivalMeters`] disabled bitmask, returning the
/// new enabled state (`true` = enabled, `false` = disabled).
pub fn toggle_meter_enabled_in_world(
    world: &mut World,
    stable_id: StableSimId,
    meter: MeterId,
) -> Option<bool> {
    let entity = world.resource::<StableEntityIndex>().get(stable_id)?;
    let mut meters = world.get_mut::<SurvivalMeters>(entity)?;
    let new_enabled = meters.is_disabled(meter);
    meters.set_enabled(meter, new_enabled);
    Some(new_enabled)
}

/// Authoritatively adjusts `meter` by `delta` on `entity` inside `world`, applying low/zero threshold
/// crossings and returning `(new_value, activated_effects)`.
pub fn apply_meter_delta_in_world(
    world: &mut World,
    stable_id: StableSimId,
    meter: MeterId,
    delta: f64,
    respect_disabled: bool,
) -> (Option<f64>, Vec<EffectId>) {
    let Some(entity) = world.resource::<StableEntityIndex>().get(stable_id) else {
        return (None, Vec::new());
    };
    let hz = world.resource::<SimClock>().hz.max(1);
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let result = world.resource_scope::<SurvivalSchema, _>(|world, schema| {
        let Some(def) = schema.meter(meter) else {
            return (None, Vec::new());
        };
        let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
            return (None, Vec::new());
        };
        let Ok((mut meters, mut effects, mut ages, mut recovery)) =
            entity_mut.get_components_mut::<(
                &mut SurvivalMeters,
                Option<&mut ActiveStateEffects>,
                Option<&mut EffectTickAges>,
                Option<&mut RecoveryRngState>,
            )>()
        else {
            return (None, Vec::new());
        };
        if respect_disabled && meters.is_disabled(meter) {
            return (meters.get(meter), Vec::new());
        }
        let Some(state) = meters.meters.iter_mut().find(|m| m.id == meter) else {
            return (None, Vec::new());
        };
        let mut crossings = Vec::new();
        let old = state.value;
        state.value = (old + delta).clamp(def.min, def.max);
        let updated = state.value;
        check_threshold_edges(stable_id, state, def, &mut outcomes);
        collect_meter_threshold_crossings(
            def,
            schema.meter_rules(meter),
            old,
            updated,
            &mut crossings,
        );

        let mut activated = Vec::new();
        if !crossings.is_empty()
            && let Some(effs) = effects.as_deref_mut()
        {
            let mut target = VitalsEffectTarget {
                entity: stable_id,
                hz,
                schema: &schema,
                effects: effs,
                ages: ages.as_deref_mut(),
                recovery: recovery.as_deref_mut(),
                outcomes: &mut outcomes,
            };
            apply_crossings_components(&mut target, &crossings, &mut activated);
        }
        (Some(updated), activated)
    });
    if !outcomes.is_empty() {
        world
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .extend(outcomes.drain());
    }
    result
}

/// Authoritatively applies a consumable's meter deltas, ended effects, started effects, and resulting
/// threshold crossings on `entity` inside `world`. Returns all activated [`EffectId`]s in order.
pub fn apply_consumable_in_world(
    world: &mut World,
    stable_id: StableSimId,
    changes: &[(MeterId, f64)],
    end_effects: &[EffectId],
    start_effects: &[EffectId],
) -> Vec<EffectId> {
    let Some(entity) = world.resource::<StableEntityIndex>().get(stable_id) else {
        return Vec::new();
    };
    let hz = world.resource::<SimClock>().hz.max(1);
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let activated = world.resource_scope::<SurvivalSchema, _>(|world, schema| {
        let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
            return Vec::new();
        };
        let Ok((mut meters, mut effects, mut ages, mut recovery)) =
            entity_mut.get_components_mut::<(
                Option<&mut SurvivalMeters>,
                Option<&mut ActiveStateEffects>,
                Option<&mut EffectTickAges>,
                Option<&mut RecoveryRngState>,
            )>()
        else {
            return Vec::new();
        };

        let mut crossings = Vec::new();
        if let Some(m) = meters.as_deref_mut() {
            for &(meter_id, delta) in changes {
                if let Some(def) = schema.meter(meter_id)
                    && let Some(state) = m.meters.iter_mut().find(|st| st.id == meter_id)
                {
                    let old = state.value;
                    state.value = (old + delta).clamp(def.min, def.max);
                    let updated = state.value;
                    check_threshold_edges(stable_id, state, def, &mut outcomes);
                    collect_meter_threshold_crossings(
                        def,
                        schema.meter_rules(meter_id),
                        old,
                        updated,
                        &mut crossings,
                    );
                }
            }
        }

        let mut activated = Vec::new();
        if let Some(effs) = effects.as_deref_mut() {
            for &end_id in end_effects {
                remove_effect_components(
                    end_id,
                    &schema,
                    effs,
                    ages.as_deref_mut(),
                    recovery.as_deref_mut(),
                );
            }
            for &start_id in start_effects {
                if activate_effect_components(
                    stable_id,
                    start_id,
                    hz,
                    &schema,
                    effs,
                    ages.as_deref_mut(),
                    recovery.as_deref_mut(),
                    &mut outcomes,
                ) {
                    activated.push(start_id);
                }
            }
            let mut target = VitalsEffectTarget {
                entity: stable_id,
                hz,
                schema: &schema,
                effects: effs,
                ages: ages.as_deref_mut(),
                recovery: recovery.as_deref_mut(),
                outcomes: &mut outcomes,
            };
            apply_crossings_components(&mut target, &crossings, &mut activated);
        }
        activated
    });
    if !outcomes.is_empty() {
        world
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .extend(outcomes.drain());
    }
    activated
}

/// Authoritatively steps `entity`'s 120 Hz survival vitals inside `world` with bit-exact Hyper
/// floating-point order (pulses, negative-pulse exposure scaling, effect rate modifiers, dynamic
/// drain/regen selection, expiry successors, SplitMix64 auto-recovery, and threshold crossings).
/// Advances `SimClock` by 1 tick and returns all newly activated [`EffectId`]s in exact activation order.
pub fn step_vitals_authoritative_in_world(
    world: &mut World,
    stable_id: StableSimId,
    input: &VitalsTickInput<'_>,
) -> Vec<EffectId> {
    let Some(entity) = world.resource::<StableEntityIndex>().get(stable_id) else {
        return Vec::new();
    };
    let hz = {
        let mut clock = world.resource_mut::<SimClock>();
        clock.advance();
        clock.hz.max(1)
    };
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let stepped = world.resource_scope::<SurvivalSchema, _>(|world, schema| {
        let Ok(mut entity_mut) = world.get_entity_mut(entity) else {
            return None;
        };
        let Ok((mut meters, mut effects, mut ages, mut recovery)) =
            entity_mut.get_components_mut::<(
                &mut SurvivalMeters,
                Option<&mut ActiveStateEffects>,
                Option<&mut EffectTickAges>,
                Option<&mut RecoveryRngState>,
            )>()
        else {
            return None;
        };

        Some(step_entity_vitals_core(
            stable_id,
            hz,
            &schema,
            &mut meters,
            effects.as_deref_mut(),
            ages.as_deref_mut(),
            recovery.as_deref_mut(),
            input,
            &mut outcomes,
        ))
    });

    let Some(activated) = stepped else {
        return Vec::new();
    };
    let mut world_outcomes = world.resource_mut::<SimEventQueue<SimOutcome>>();
    world_outcomes.clear();
    if !outcomes.is_empty() {
        world_outcomes.extend(outcomes.drain());
    }
    activated
}

#[allow(clippy::type_complexity)]
fn find_vitals_entity(
    stable: StableSimId,
    index: &StableEntityIndex,
    query: &Query<(
        Entity,
        &StableSimId,
        &mut SurvivalMeters,
        Option<&mut ActiveStateEffects>,
        Option<&mut EffectTickAges>,
        Option<&mut RecoveryRngState>,
    )>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && query.contains(e)
    {
        return Some(e);
    }
    query
        .iter()
        .find(|(_, id, ..)| **id == stable)
        .map(|(e, ..)| e)
}

fn find_actor_health_entity(
    stable: StableSimId,
    index: &StableEntityIndex,
    query: &Query<(Entity, &StableSimId, &mut ActorHealth)>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && query.contains(e)
    {
        return Some(e);
    }
    query
        .iter()
        .find(|(_, id, _)| **id == stable)
        .map(|(e, _, _)| e)
}

/// `SimPhase::Vitals` system: processes [`VitalsCmd`]s and ticks survival meters & state effects at fixed `clock.hz`
/// using the unified [`step_entity_vitals_core`] path.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn step_survival_vitals(
    clock: Res<SimClock>,
    schema: Res<SurvivalSchema>,
    index: Res<StableEntityIndex>,
    mut rng: ResMut<SimRng>,
    mut cmd_queue: ResMut<SimEventQueue<VitalsCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut scratch: Local<VitalsScratch>,
    mut query: Query<(
        Entity,
        &StableSimId,
        &mut SurvivalMeters,
        Option<&mut ActiveStateEffects>,
        Option<&mut EffectTickAges>,
        Option<&mut RecoveryRngState>,
    )>,
    mut actor_healths: Query<(Entity, &StableSimId, &mut ActorHealth)>,
) {
    let hz = clock.hz.max(1);

    if !cmd_queue.is_empty() {
        for cmd in cmd_queue.drain() {
            match cmd {
                VitalsCmd::ModifyMeter {
                    entity,
                    meter,
                    delta,
                } => {
                    let Some(e) = find_vitals_entity(entity, &index, &query) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, mut meters, effects_opt, ages_opt, recovery_opt)) =
                        query.get_mut(e)
                    {
                        let old = meters.get(meter);
                        match meters.apply_delta(entity, meter, delta, &schema, &mut outcomes) {
                            Ok(new_val) => {
                                if let (Some(old_val), Some(def), Some(mut effects)) =
                                    (old, schema.meter(meter), effects_opt)
                                {
                                    let mut crossings = Vec::new();
                                    collect_meter_threshold_crossings(
                                        def,
                                        schema.meter_rules(meter),
                                        old_val,
                                        new_val,
                                        &mut crossings,
                                    );
                                    if !crossings.is_empty() {
                                        let mut ages_ref = ages_opt;
                                        let mut rec_ref = recovery_opt;
                                        let mut target = VitalsEffectTarget {
                                            entity,
                                            hz,
                                            schema: &schema,
                                            effects: &mut effects,
                                            ages: ages_ref.as_deref_mut(),
                                            recovery: rec_ref.as_deref_mut(),
                                            outcomes: &mut outcomes,
                                        };
                                        let mut activated = Vec::new();
                                        apply_crossings_components(
                                            &mut target,
                                            &crossings,
                                            &mut activated,
                                        );
                                    }
                                }
                            }
                            Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                        }
                    }
                }
                VitalsCmd::SetMeterEnabled {
                    entity,
                    meter,
                    enabled,
                } => {
                    let Some(e) = find_vitals_entity(entity, &index, &query) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, mut meters, _, _, _)) = query.get_mut(e) {
                        meters.set_enabled(meter, enabled);
                    }
                }
                VitalsCmd::ApplyEffect { entity, effect } => {
                    let Some(e) = find_vitals_entity(entity, &index, &query) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, _, Some(mut effects), mut ages_opt, mut recovery_opt)) =
                        query.get_mut(e)
                        && !activate_effect_components(
                            entity,
                            effect,
                            hz,
                            &schema,
                            &mut effects,
                            ages_opt.as_deref_mut(),
                            recovery_opt.as_deref_mut(),
                            &mut outcomes,
                        )
                    {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEffect(effect),
                        });
                    }
                }
                VitalsCmd::RemoveEffect { entity, effect } => {
                    let Some(e) = find_vitals_entity(entity, &index, &query) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, _, Some(mut effects), mut ages_opt, mut recovery_opt)) =
                        query.get_mut(e)
                    {
                        remove_effect_components(
                            effect,
                            &schema,
                            &mut effects,
                            ages_opt.as_deref_mut(),
                            recovery_opt.as_deref_mut(),
                        );
                    }
                }
                VitalsCmd::DrinkWater {
                    entity,
                    meter,
                    hydration_gain,
                    dirty_chance,
                    dirty_effect,
                } => {
                    let Some(e) = find_vitals_entity(entity, &index, &query) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, mut meters, effects_opt, mut ages_opt, mut recovery_opt)) =
                        query.get_mut(e)
                    {
                        if let Err(error) = meters.apply_delta(
                            entity,
                            meter,
                            hydration_gain,
                            &schema,
                            &mut outcomes,
                        ) {
                            outcomes.push(SimOutcome::CommandRejected { error });
                            continue;
                        }
                        if rng.chance(dirty_chance)
                            && let Some(mut effects) = effects_opt
                        {
                            activate_effect_components(
                                entity,
                                dirty_effect,
                                hz,
                                &schema,
                                &mut effects,
                                ages_opt.as_deref_mut(),
                                recovery_opt.as_deref_mut(),
                                &mut outcomes,
                            );
                        }
                    }
                }
                VitalsCmd::DamageActorHealth { entity, amount } => {
                    let Some(e) = find_actor_health_entity(entity, &index, &actor_healths) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, mut hp)) = actor_healths.get_mut(e) {
                        match hp.apply_damage(amount) {
                            Ok(crossed_zero) => {
                                if crossed_zero {
                                    outcomes.push(SimOutcome::HealthZero { entity });
                                }
                            }
                            Err(error) => outcomes.push(SimOutcome::CommandRejected { error }),
                        }
                    }
                }
            }
        }
    }

    let default_input = VitalsTickInput {
        forced_drain: None,
        pulse_meter: None,
        external_pulse_delta: 0.0,
        negative_pulse_scale: 1.0,
        effect_deadlines: &[],
    };

    for (_, &stable_id, mut meters, mut effects_opt, mut ages_opt, mut recovery_opt) in &mut query {
        step_entity_vitals_into(
            stable_id,
            hz,
            &schema,
            &mut meters,
            effects_opt.as_deref_mut(),
            ages_opt.as_deref_mut(),
            recovery_opt.as_deref_mut(),
            &default_input,
            &mut outcomes,
            &mut scratch,
        );
    }
}

/// Configuration mapping [`crate::causal_ecs::CausalWorldFieldResource`] cell hazards
/// (hypothermia, heatstroke, wetness chill, burn damage) onto [`SurvivalMeters`] and [`ActiveStateEffects`].
#[derive(Resource, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalVitalsConfig {
    /// Global enable toggle (entities with [`CausalVitalsExposure`] always update when true or individually tracked).
    pub enabled: bool,
    pub health_meter: Option<MeterId>,
    pub body_temp_meter: Option<MeterId>,
    pub wetness_meter: Option<MeterId>,
    pub hypothermia_effect: Option<EffectId>,
    pub heatstroke_effect: Option<EffectId>,
    pub wet_chill_effect: Option<EffectId>,
    pub burn_effect: Option<EffectId>,
    pub hypothermia_temp_c: f32,
    pub heatstroke_temp_c: f32,
    pub burn_temp_c: f32,
    pub wet_chill_threshold: f32,
    pub wet_chill_max_temp_c: f32,
    pub hypothermia_dps: f64,
    pub heatstroke_dps: f64,
    pub wet_chill_dps: f64,
    pub burn_dps: f64,
}

impl Default for CausalVitalsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            health_meter: None,
            body_temp_meter: None,
            wetness_meter: None,
            hypothermia_effect: None,
            heatstroke_effect: None,
            wet_chill_effect: None,
            burn_effect: None,
            hypothermia_temp_c: 2.0,
            heatstroke_temp_c: 42.0,
            burn_temp_c: 120.0,
            wet_chill_threshold: 0.45,
            wet_chill_max_temp_c: 16.0,
            hypothermia_dps: 1.5,
            heatstroke_dps: 1.2,
            wet_chill_dps: 0.8,
            burn_dps: 12.0,
        }
    }
}

/// Per-entity CausalField environmental exposure telemetry and optional world-position override.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CausalVitalsExposure {
    pub position_override: Option<[f32; 3]>,
    pub last_cell_temp_c: f32,
    pub last_effective_temp_c: f32,
    pub last_wetness: f32,
    pub last_water_depth_m: f32,
    pub last_emissive_intensity: f32,
    pub hypothermia_active: bool,
    pub heatstroke_active: bool,
    pub wet_chill_active: bool,
    pub burn_active: bool,
    pub last_health_delta: f64,
}

impl CausalVitalsExposure {
    /// Creates an exposure tracker pinned to `position`.
    #[must_use]
    pub const fn at(position: [f32; 3]) -> Self {
        Self {
            position_override: Some(position),
            last_cell_temp_c: 18.0,
            last_effective_temp_c: 18.0,
            last_wetness: 0.0,
            last_water_depth_m: 0.0,
            last_emissive_intensity: 0.0,
            hypothermia_active: false,
            heatstroke_active: false,
            wet_chill_active: false,
            burn_active: false,
            last_health_delta: 0.0,
        }
    }
}

/// `SimPhase::Vitals` system reading temperature, wetness, water depth, and combustion emissive
/// directly from [`CausalWorldFieldResource`] at each entity's world coordinate to apply
/// hypothermia, heatstroke, wetness chill, and burn damage/effects.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn step_causal_vitals_exposure_system(
    clock: Res<SimClock>,
    schema: Res<SurvivalSchema>,
    config: Option<Res<CausalVitalsConfig>>,
    world_field: Option<Res<CausalWorldFieldResource>>,
    palette: Option<Res<ResponsePaletteResource>>,
    causal_env: Option<Res<CausalEnvResource>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut query: Query<(
        &StableSimId,
        &mut SurvivalMeters,
        Option<&mut ActiveStateEffects>,
        Option<&ForeplayTransform3D>,
        Option<&RegionMembership>,
        Option<&mut CausalVitalsExposure>,
    )>,
) {
    let (Some(cfg), Some(wf)) = (config.as_deref(), world_field.as_deref()) else {
        return;
    };
    let hz = clock.hz.max(1);
    let inv_hz = 1.0 / f64::from(hz);
    let env_val = causal_env
        .as_deref()
        .map_or_else(ResponseEnv::default, |e| e.0);
    let default_pal;
    let pal = match palette.as_deref() {
        Some(p) => p,
        None => {
            default_pal = ResponsePaletteResource::default();
            &default_pal
        }
    };

    for (&stable_id, mut meters, mut effects_opt, xform_opt, region_opt, mut exposure_opt) in
        &mut query
    {
        if !cfg.enabled && exposure_opt.is_none() {
            continue;
        }

        let pos = if let Some(ref exp) = exposure_opt
            && let Some(p) = exp.position_override
        {
            Vec3::from_array(p)
        } else if let Some(xf) = xform_opt {
            xf.translation
        } else if let Some(reg) = region_opt {
            reg.position
        } else {
            Vec3::ZERO
        };

        let coord = wf.0.world_to_cell(pos);
        let (cell_temp_c, wetness, water_depth_m, emissive_intensity) =
            if let Some(cell) = wf.0.get_cell(coord) {
                let eval = pal
                    .palette
                    .get(cell.response_palette_id())
                    .evaluate(cell, &env_val);
                (
                    cell.temperature_c(),
                    eval.wetness,
                    cell.water_depth_m(),
                    eval.emissive_intensity,
                )
            } else {
                (
                    env_val.ambient_temp_c,
                    (env_val.precip_rate * 0.65).clamp(0.0, 1.0),
                    0.0,
                    0.0,
                )
            };

        let chill_penalty = if cell_temp_c < 20.0 {
            wetness * 6.0 + (env_val.wind_speed_mps.max(0.0) * 0.15).min(6.0)
        } else {
            0.0
        };
        let effective_temp_c = cell_temp_c - chill_penalty;

        let burn_active = cell_temp_c >= cfg.burn_temp_c || emissive_intensity > 0.15;
        let heatstroke_active = !burn_active && cell_temp_c >= cfg.heatstroke_temp_c;
        let hypothermia_active = effective_temp_c <= cfg.hypothermia_temp_c;
        let wet_chill_active = (wetness >= cfg.wet_chill_threshold || water_depth_m > 0.15)
            && cell_temp_c <= cfg.wet_chill_max_temp_c;

        let mut total_dps = 0.0_f64;
        if burn_active {
            let excess = f64::from((cell_temp_c - cfg.burn_temp_c).max(0.0) / 150.0).min(3.0);
            total_dps += cfg.burn_dps * (1.0 + excess);
        }
        if heatstroke_active {
            let excess = f64::from((cell_temp_c - cfg.heatstroke_temp_c) / 20.0).clamp(0.0, 2.0);
            total_dps += cfg.heatstroke_dps * (1.0 + excess);
        }
        if hypothermia_active {
            let deficit =
                f64::from((cfg.hypothermia_temp_c - effective_temp_c) / 15.0).clamp(0.0, 2.5);
            total_dps += cfg.hypothermia_dps * (1.0 + deficit);
        }
        if wet_chill_active {
            total_dps += cfg.wet_chill_dps;
        }

        let health_delta = -(total_dps * inv_hz);
        if total_dps > 0.0
            && let Some(health_id) = cfg.health_meter
            && !meters.is_disabled(health_id)
        {
            let _ = meters.apply_delta(stable_id, health_id, health_delta, &schema, &mut outcomes);
        }

        if let Some(temp_id) = cfg.body_temp_meter
            && !meters.is_disabled(temp_id)
            && let Some(cur) = meters.get(temp_id)
        {
            let target = f64::from(effective_temp_c);
            let step = (target - cur) * 0.25 * inv_hz;
            let _ = meters.apply_delta(stable_id, temp_id, step, &schema, &mut outcomes);
        }

        if let Some(wet_id) = cfg.wetness_meter
            && !meters.is_disabled(wet_id)
            && let Some(cur) = meters.get(wet_id)
        {
            let target = f64::from(wetness * 100.0);
            let step = (target - cur) * 0.8 * inv_hz;
            let _ = meters.apply_delta(stable_id, wet_id, step, &schema, &mut outcomes);
        }

        if let Some(ref mut effects) = effects_opt {
            for (active, eff_opt) in [
                (burn_active, cfg.burn_effect),
                (heatstroke_active, cfg.heatstroke_effect),
                (hypothermia_active, cfg.hypothermia_effect),
                (wet_chill_active, cfg.wet_chill_effect),
            ] {
                if let Some(eff_id) = eff_opt {
                    if active {
                        if !effects.has_effect(eff_id) {
                            let _ =
                                effects.apply_effect(stable_id, eff_id, hz, &schema, &mut outcomes);
                        }
                    } else {
                        effects.remove_effect(eff_id);
                    }
                }
            }
        }

        if let Some(ref mut exp) = exposure_opt {
            exp.last_cell_temp_c = cell_temp_c;
            exp.last_effective_temp_c = effective_temp_c;
            exp.last_wetness = wetness;
            exp.last_water_depth_m = water_depth_m;
            exp.last_emissive_intensity = emissive_intensity;
            exp.hypothermia_active = hypothermia_active;
            exp.heatstroke_active = heatstroke_active;
            exp.wet_chill_active = wet_chill_active;
            exp.burn_active = burn_active;
            exp.last_health_delta = health_delta;
        }
    }
}

/// Pure-data `MPL-2.0` physiological snapshot carried by headless simulation
/// entities (1,000+ NPCs, animals, players) and cleanly consumable by
/// `foreplay-persona`, `foreplay-motion`, `foreplay-player`, and
/// `foreplay-editor` with zero GPL dependencies.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimLivingSnapshot {
    /// Cardiac rate in beats per minute (`35.0..=220.0`).
    pub heart_bpm: f32,
    /// Normalized tidal breath depth (`0.0..=1.0`).
    pub breath_depth: f32,
    /// Respiratory rate in breaths per minute (`6.0..=62.0`).
    pub breath_rate: f32,
    /// Per-group neuromuscular fatigue (`0.0..=1.0`) across 7 body zones.
    pub fatigue_groups: [f32; 7],
    /// Mean of `fatigue_groups` (`0.0..=1.0`).
    pub fatigue_mean: f32,
    /// Acute fear/threat level (`0.0..=1.0`).
    pub fear: f32,
    /// Sympathetic/emotional arousal (`0.0..=1.0`).
    pub arousal: f32,
    /// Normalized physical exertion (`0.0..=1.0`).
    pub effort: f32,
    /// Core body temperature in degrees Celsius (`28.0..=42.5`).
    pub core_temp_c: f32,
    /// Dermal flush (`-1.0` pale .. `1.0` flushed).
    pub flush: f32,
    /// Normalized sweat wetness (`0.0..=1.0`).
    pub sweat: f32,
    /// Arterial oxygen saturation fraction (`0.5..=1.0`).
    pub sp_o2: f32,
}

impl Default for SimLivingSnapshot {
    fn default() -> Self {
        Self {
            heart_bpm: 68.0,
            breath_depth: 0.25,
            breath_rate: 12.0,
            fatigue_groups: [0.0; 7],
            fatigue_mean: 0.0,
            fear: 0.0,
            arousal: 0.15,
            effort: 0.0,
            core_temp_c: 36.8,
            flush: 0.0,
            sweat: 0.0,
            sp_o2: 0.98,
        }
    }
}

#[inline]
fn clean_f32_range(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    }
}

#[inline]
fn ease_asymmetric(cur: f32, target: f32, dt: f32, tau_up: f32, tau_down: f32) -> f32 {
    let tau = if target > cur { tau_up } else { tau_down }.max(1e-3);
    cur + (target - cur) * (1.0 - (-dt / tau).exp())
}

impl SimLivingSnapshot {
    /// Returns a sanitized copy with non-finite values replaced by calm
    /// defaults and all fields clamped to safe physiological bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let mut fatigue_groups = self.fatigue_groups;
        let mut sum = 0.0f32;
        for g in &mut fatigue_groups {
            *g = clean_f32_range(*g, 0.0, 0.0, 1.0);
            sum += *g;
        }
        Self {
            heart_bpm: clean_f32_range(self.heart_bpm, 68.0, 35.0, 220.0),
            breath_depth: clean_f32_range(self.breath_depth, 0.25, 0.0, 1.0),
            breath_rate: clean_f32_range(self.breath_rate, 12.0, 6.0, 62.0),
            fatigue_groups,
            fatigue_mean: (sum / 7.0).clamp(0.0, 1.0),
            fear: clean_f32_range(self.fear, 0.0, 0.0, 1.0),
            arousal: clean_f32_range(self.arousal, 0.15, 0.0, 1.0),
            effort: clean_f32_range(self.effort, 0.0, 0.0, 1.0),
            core_temp_c: clean_f32_range(self.core_temp_c, 36.8, 28.0, 42.5),
            flush: clean_f32_range(self.flush, 0.0, -1.0, 1.0),
            sweat: clean_f32_range(self.sweat, 0.0, 0.0, 1.0),
            sp_o2: clean_f32_range(self.sp_o2, 0.98, 0.5, 1.0),
        }
    }

    /// Derives a [`SimLivingSnapshot`] from existing `foreplay-sim` survival
    /// meters, optional [`CausalVitalsExposure`], and normalized drive scalars.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_survival_vitals(
        meters: &SurvivalMeters,
        health_meter: Option<MeterId>,
        stamina_meter: Option<MeterId>,
        body_temp_meter: Option<MeterId>,
        exposure: Option<&CausalVitalsExposure>,
        effort: f32,
        fear: f32,
        arousal: f32,
    ) -> Self {
        let eff = clean_f32_range(effort, 0.0, 0.0, 1.0);
        let fr = clean_f32_range(fear, 0.0, 0.0, 1.0);
        let ar = clean_f32_range(arousal, 0.0, 0.0, 1.0);

        let health_frac = health_meter
            .and_then(|id| meters.get(id))
            .map_or(1.0, |v| (v as f32 / 100.0).clamp(0.0, 1.0));
        let health_frac = clean_f32_range(health_frac, 1.0, 0.0, 1.0);

        let stamina_frac = stamina_meter
            .and_then(|id| meters.get(id))
            .map_or(1.0 - 0.5 * eff, |v| (v as f32 / 100.0).clamp(0.0, 1.0));
        let stamina_frac = clean_f32_range(stamina_frac, 1.0, 0.0, 1.0);

        let fatigue_base = (1.0 - stamina_frac).max((1.0 - health_frac) * 0.55);
        const GROUP_WEIGHTS: [f32; 7] = [1.0, 0.92, 0.78, 0.72, 0.88, 0.82, 0.62];
        let mut fatigue_groups = [0.0f32; 7];
        for (slot, w) in fatigue_groups.iter_mut().zip(GROUP_WEIGHTS) {
            *slot = (fatigue_base * w).clamp(0.0, 1.0);
        }
        let fatigue_mean = fatigue_groups.iter().sum::<f32>() / 7.0;

        let mut core_temp_c = body_temp_meter
            .and_then(|id| meters.get(id))
            .map_or(36.8 + 0.9 * eff, |v| {
                clean_f32_range(v as f32, 36.8, 32.0, 41.5) + 0.5 * eff
            });
        if let Some(exp) = exposure {
            if exp.burn_active {
                core_temp_c += 2.0;
            } else if exp.heatstroke_active {
                core_temp_c += 1.5;
            }
            if exp.hypothermia_active {
                core_temp_c -= 2.0;
            } else if exp.wet_chill_active {
                core_temp_c -= 0.8;
            }
        }
        let core_temp_c = clean_f32_range(core_temp_c, 36.8, 28.0, 42.5);

        let warm = ((core_temp_c - 37.0).max(0.0) / 2.2).clamp(0.0, 1.0);
        let cold = ((35.8 - core_temp_c).max(0.0) / 3.0).clamp(0.0, 1.0);

        let heart_bpm = 66.0 + 110.0 * eff + 42.0 * fr + 24.0 * ar + 12.0 * (core_temp_c - 36.8).max(0.0);
        let breath_rate = 12.0 + 36.0 * eff + 14.0 * fr + 8.0 * ar + 6.0 * fatigue_mean;
        let breath_depth = 0.24 + 0.62 * eff + 0.18 * fr + 0.14 * fatigue_mean;
        let flush = 0.65 * eff + 0.45 * warm - 0.55 * fr - 0.45 * cold;
        let sweat = 0.65 * eff + 0.55 * warm + 0.12 * fr;
        let sp_o2 = 0.985 - 0.085 * eff * (0.4 + 0.6 * fatigue_mean) - 0.025 * (1.0 - health_frac);

        Self {
            heart_bpm,
            breath_depth,
            breath_rate,
            fatigue_groups,
            fatigue_mean,
            fear: fr,
            arousal: ar,
            effort: eff,
            core_temp_c,
            flush,
            sweat,
            sp_o2,
        }
        .sanitized()
    }

    /// Deterministic, allocation-free lightweight physiological step suitable for
    /// 1,000+ headless NPCs, animals, and players per tick.
    pub fn step_lightweight(&mut self, dt: f32, effort: f32, fear: f32, arousal: f32) {
        *self = self.sanitized();
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let step_dt = dt.min(60.0);
        let t_effort = clean_f32_range(effort, self.effort, 0.0, 1.0);
        let t_fear = clean_f32_range(fear, self.fear, 0.0, 1.0);
        let t_arousal = clean_f32_range(arousal, self.arousal, 0.0, 1.0);

        self.effort = ease_asymmetric(self.effort, t_effort, step_dt, 0.6, 2.5);
        self.fear = ease_asymmetric(self.fear, t_fear, step_dt, 0.4, 6.0);
        self.arousal = ease_asymmetric(self.arousal, t_arousal, step_dt, 0.8, 4.5);

        const LOAD_SHARES: [f32; 7] = [1.0, 0.92, 0.78, 0.72, 0.88, 0.82, 0.62];
        for (g, share) in self.fatigue_groups.iter_mut().zip(LOAD_SHARES) {
            let target_g = (self.effort * share).clamp(0.0, 1.0);
            *g = ease_asymmetric(*g, target_g, step_dt, 22.0, 45.0);
        }
        self.fatigue_mean = self.fatigue_groups.iter().sum::<f32>() / 7.0;

        let target_core = 36.8 + 1.9 * self.effort + 0.45 * self.fatigue_mean;
        self.core_temp_c = ease_asymmetric(self.core_temp_c, target_core, step_dt, 90.0, 140.0);

        let warm = ((self.core_temp_c - 37.0).max(0.0) / 1.8).clamp(0.0, 1.0);
        let target_hr = 66.0
            + 112.0 * self.effort
            + 44.0 * self.fear
            + 22.0 * self.arousal
            + 10.0 * (self.core_temp_c - 36.8).max(0.0);
        let target_br = 12.0
            + 38.0 * self.effort
            + 14.0 * self.fear
            + 8.0 * self.arousal
            + 6.0 * self.fatigue_mean;
        let target_bd = 0.24 + 0.64 * self.effort + 0.16 * self.fear + 0.12 * self.fatigue_mean;
        let target_flush = 0.70 * self.effort + 0.45 * warm - 0.55 * self.fear;
        let target_sweat = 0.78 * self.effort + 0.50 * warm + 0.10 * self.fear;
        let target_spo2 = 0.985 - 0.095 * self.effort * (0.35 + 0.65 * self.fatigue_mean);

        self.heart_bpm = ease_asymmetric(self.heart_bpm, target_hr, step_dt, 8.0, 28.0);
        self.breath_rate = ease_asymmetric(self.breath_rate, target_br, step_dt, 7.0, 22.0);
        self.breath_depth = ease_asymmetric(self.breath_depth, target_bd, step_dt, 6.0, 20.0);
        self.flush = ease_asymmetric(self.flush, target_flush, step_dt, 12.0, 35.0);
        self.sweat = ease_asymmetric(self.sweat, target_sweat, step_dt, 18.0, 60.0);
        self.sp_o2 = ease_asymmetric(self.sp_o2, target_spo2, step_dt, 16.0, 10.0);

        *self = self.sanitized();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimConfig, SimWorld};

    #[test]
    fn vitals_120hz_drain_disabled_mask_pulse_expiry_successor_and_dirty_drink() {
        let mut world = SimWorld::new(SimConfig::default());
        let (health, thirst, poison, recovery) = {
            let mut interner = world.world_mut().resource_mut::<crate::StringInterner>();
            (
                interner.intern_meter("health"),
                interner.intern_meter("thirst"),
                interner.intern_effect("food_poisoning"),
                interner.intern_effect("recovering"),
            )
        };

        {
            let mut schema = world.world_mut().resource_mut::<SurvivalSchema>();
            schema.register_meter(MeterDef {
                id: health,
                min: 0.0,
                max: 100.0,
                initial: 100.0,
                rate_per_sec: 0.0,
                low_threshold: Some(25.0),
                high_threshold: None,
            });
            schema.register_meter(MeterDef {
                id: thirst,
                min: 0.0,
                max: 100.0,
                initial: 50.0,
                rate_per_sec: -12.0, // -0.1 per tick at 120 Hz
                low_threshold: Some(40.0),
                high_threshold: None,
            });
            schema.register_effect(StateEffectDef {
                id: poison,
                duration_secs: 1.0,             // 120 ticks
                pulse_interval_secs: Some(0.5), // 60 ticks -> 2 pulses in 120 ticks
                pulse_meter: Some(health),
                pulse_delta: -5.0,
                cancels: vec![recovery],
                successor: Some(recovery),
            });
            schema.register_effect(StateEffectDef {
                id: recovery,
                duration_secs: 0.5,
                pulse_interval_secs: None,
                pulse_meter: None,
                pulse_delta: 0.0,
                cancels: vec![],
                successor: None,
            });
        }

        let schema_clone = world.world().resource::<SurvivalSchema>().clone();
        let player_id = world.spawn_sim_entity((
            SurvivalMeters::from_schema(&schema_clone),
            ActiveStateEffects::default(),
        ));

        // 1. Run 120 ticks (1 second): thirst drains by 12.0 (50 -> 38), crossing low_threshold 40.0
        world.step_n(120);
        let player_entity = world.entity_of(player_id).unwrap();
        let thirst_val = world
            .world()
            .get::<SurvivalMeters>(player_entity)
            .unwrap()
            .get(thirst)
            .unwrap();
        assert!((thirst_val - 38.0).abs() < 1e-6);

        // 2. Disable thirst meter -> stays frozen over 60 ticks
        world.push_vitals_cmd(VitalsCmd::SetMeterEnabled {
            entity: player_id,
            meter: thirst,
            enabled: false,
        });
        world.step_n(60);
        let thirst_after_disable = world
            .world()
            .get::<SurvivalMeters>(player_entity)
            .unwrap()
            .get(thirst)
            .unwrap();
        assert!((thirst_after_disable - thirst_val).abs() < 1e-9);

        // 3. Drink dirty water with 100% chance -> applies food_poisoning
        world.push_vitals_cmd(VitalsCmd::DrinkWater {
            entity: player_id,
            meter: thirst,
            hydration_gain: 20.0,
            dirty_chance: 1.0,
            dirty_effect: poison,
        });
        world.step_tick();
        assert!(
            world
                .world()
                .get::<ActiveStateEffects>(player_entity)
                .unwrap()
                .has_effect(poison)
        );

        // 4. Advance remaining 119 ticks so 120-tick poison pulses twice (-10 health), expires, and activates recovery
        world.step_n(119);
        let hp = world
            .world()
            .get::<SurvivalMeters>(player_entity)
            .unwrap()
            .get(health)
            .unwrap();
        assert!((hp - 90.0).abs() < 1e-6);
        let effects = world
            .world()
            .get::<ActiveStateEffects>(player_entity)
            .unwrap();
        assert!(!effects.has_effect(poison));
        assert!(effects.has_effect(recovery));
    }

    #[test]
    fn causal_vitals_reads_hypothermia_heatstroke_wet_chill_and_burn_from_world_field() {
        use foreplay_core::causal_field::{
            ActiveTier, FieldCellCoord, PhysTalkCommand, ResponseCardId, WorldFieldCell32,
        };

        let mut world = SimWorld::new(SimConfig::default());
        let (health, body_temp, wetness_m, hypo, heat, chill, burn) = {
            let mut interner = world.world_mut().resource_mut::<crate::StringInterner>();
            (
                interner.intern_meter("health"),
                interner.intern_meter("body_temp"),
                interner.intern_meter("wetness"),
                interner.intern_effect("hypothermia"),
                interner.intern_effect("heatstroke"),
                interner.intern_effect("wet_chill"),
                interner.intern_effect("burn"),
            )
        };

        {
            let mut schema = world.world_mut().resource_mut::<SurvivalSchema>();
            schema.register_meter(MeterDef {
                id: health,
                min: 0.0,
                max: 100.0,
                initial: 100.0,
                rate_per_sec: 0.0,
                low_threshold: Some(20.0),
                high_threshold: None,
            });
            schema.register_meter(MeterDef {
                id: body_temp,
                min: -30.0,
                max: 60.0,
                initial: 37.0,
                rate_per_sec: 0.0,
                low_threshold: None,
                high_threshold: None,
            });
            schema.register_meter(MeterDef {
                id: wetness_m,
                min: 0.0,
                max: 100.0,
                initial: 0.0,
                rate_per_sec: 0.0,
                low_threshold: None,
                high_threshold: None,
            });
            for eff in [hypo, heat, chill, burn] {
                schema.register_effect(StateEffectDef {
                    id: eff,
                    duration_secs: 5.0,
                    pulse_interval_secs: None,
                    pulse_meter: None,
                    pulse_delta: 0.0,
                    cancels: vec![],
                    successor: None,
                });
            }
        }

        *world.world_mut().resource_mut::<CausalVitalsConfig>() = CausalVitalsConfig {
            enabled: true,
            health_meter: Some(health),
            body_temp_meter: Some(body_temp),
            wetness_meter: Some(wetness_m),
            hypothermia_effect: Some(hypo),
            heatstroke_effect: Some(heat),
            wet_chill_effect: Some(chill),
            burn_effect: Some(burn),
            ..CausalVitalsConfig::default()
        };

        // Populate 4 distinct hazard zones in WorldField:
        // Zone A (0,0,0): Arctic snow (-15 C) -> hypothermia
        // Zone B (10,0,0): Desert sun (+52 C) -> heatstroke
        // Zone C (20,0,0): Cold river/mud (+8 C, wet) -> wet chill
        // Zone D (30,0,0): Burning timber (IgniteStimulus 420 C) -> burn damage
        {
            let mut wf = world.world_mut().resource_mut::<CausalWorldFieldResource>();
            let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -15.0);
            snow.set_active_tier(ActiveTier::Dormant);
            wf.0.set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, snow);

            let mut hot = WorldFieldCell32::with_card(ResponseCardId::Granite, 52.0);
            hot.set_active_tier(ActiveTier::Dormant);
            wf.0.set_cell(FieldCellCoord { x: 10, y: 0, z: 0 }, hot);

            let mut wet = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 8.0);
            wet.set_water_depth_m(0.35);
            wet.set_active_tier(ActiveTier::Dormant);
            wf.0.set_cell(FieldCellCoord { x: 20, y: 0, z: 0 }, wet);

            let mut timber = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
            timber.set_active_tier(ActiveTier::Hz30);
            wf.0.set_cell(FieldCellCoord { x: 30, y: 0, z: 0 }, timber);
        }
        world.push_phys_talk_cmd(PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(30.5, 0.5, 0.5),
            radius_m: 1.2,
            temperature_c: 420.0,
            fuel_boost: 0.1,
        });

        let schema_clone = world.world().resource::<SurvivalSchema>().clone();
        let spawn_at = |w: &mut SimWorld, pos: [f32; 3]| {
            w.spawn_sim_entity((
                SurvivalMeters::from_schema(&schema_clone),
                ActiveStateEffects::default(),
                CausalVitalsExposure::at(pos),
            ))
        };

        let a = spawn_at(&mut world, [0.5, 0.5, 0.5]);
        let b = spawn_at(&mut world, [10.5, 0.5, 0.5]);
        let c = spawn_at(&mut world, [20.5, 0.5, 0.5]);
        let d = spawn_at(&mut world, [30.5, 0.5, 0.5]);

        world.step_n(120);

        let inspect = |id| {
            let e = world.entity_of(id).unwrap();
            let m = world.world().get::<SurvivalMeters>(e).unwrap();
            let ef = world.world().get::<ActiveStateEffects>(e).unwrap();
            let ex = world.world().get::<CausalVitalsExposure>(e).unwrap();
            (m.get(health).unwrap(), m.get(wetness_m).unwrap(), ef, ex)
        };

        let (hp_a, _, ef_a, ex_a) = inspect(a);
        assert!(ex_a.hypothermia_active && ef_a.has_effect(hypo) && hp_a < 99.0);

        let (hp_b, _, ef_b, ex_b) = inspect(b);
        assert!(ex_b.heatstroke_active && ef_b.has_effect(heat) && hp_b < 99.0);

        let (hp_c, wet_c, ef_c, ex_c) = inspect(c);
        assert!(ex_c.wet_chill_active && ef_c.has_effect(chill) && wet_c > 10.0 && hp_c < 99.5);

        let (hp_d, _, ef_d, ex_d) = inspect(d);
        assert!(ex_d.burn_active && ef_d.has_effect(burn) && hp_d < 70.0);
    }

    #[test]
    fn sim_living_snapshot_exertion_recovery_and_nan_safety() {
        let mut snap = SimLivingSnapshot::default();
        let baseline_hr = snap.heart_bpm;
        let baseline_br = snap.breath_rate;
        let baseline_temp = snap.core_temp_c;

        // Deterministic exertion phase (30 s at 120 Hz).
        for _ in 0..(30 * 120) {
            snap.step_lightweight(1.0 / 120.0, 1.0, 0.35, 0.85);
        }
        let peak_hr = snap.heart_bpm;
        let peak_br = snap.breath_rate;
        let peak_fatigue = snap.fatigue_mean;
        let peak_sweat = snap.sweat;
        let peak_temp = snap.core_temp_c;

        assert!(peak_hr > baseline_hr + 70.0, "expected sprint HR surge: {peak_hr}");
        assert!(peak_br > baseline_br + 25.0, "expected sprint breathing surge: {peak_br}");
        assert!(peak_fatigue > 0.5, "expected fatigue accumulation: {peak_fatigue}");
        assert!(peak_sweat > 0.4, "expected sweat buildup: {peak_sweat}");
        assert!(peak_temp > baseline_temp + 0.3, "expected thermal rise: {peak_temp}");
        assert!(snap.sp_o2 < 0.98 && snap.sp_o2 >= 0.5);

        // Deterministic replay check.
        let mut replay = SimLivingSnapshot::default();
        for _ in 0..(30 * 120) {
            replay.step_lightweight(1.0 / 120.0, 1.0, 0.35, 0.85);
        }
        assert_eq!(snap, replay, "step_lightweight must be bit-deterministic");

        // Recovery phase (90 s at rest).
        for _ in 0..(90 * 120) {
            snap.step_lightweight(1.0 / 120.0, 0.0, 0.0, 0.1);
        }
        assert!(snap.heart_bpm < peak_hr - 60.0, "expected HR recovery: {}", snap.heart_bpm);
        assert!(snap.breath_rate < peak_br - 20.0, "expected breathing recovery: {}", snap.breath_rate);
        assert!(snap.fatigue_mean < peak_fatigue, "expected fatigue recovery");
        assert!(snap.sweat < peak_sweat, "expected sweat recovery");

        // Derive from survival meters & exposure.
        let mut schema = SurvivalSchema::new();
        let hp = MeterId(0);
        let stam = MeterId(1);
        let temp = MeterId(2);
        for (id, init) in [(hp, 60.0), (stam, 35.0), (temp, 38.2)] {
            schema.register_meter(MeterDef {
                id,
                min: 0.0,
                max: 100.0,
                initial: init,
                rate_per_sec: 0.0,
                low_threshold: None,
                high_threshold: None,
            });
        }
        let meters = SurvivalMeters::from_schema(&schema);
        let exp = CausalVitalsExposure {
            heatstroke_active: true,
            ..CausalVitalsExposure::default()
        };
        let from_m = SimLivingSnapshot::from_survival_vitals(
            &meters,
            Some(hp),
            Some(stam),
            Some(temp),
            Some(&exp),
            0.7,
            0.2,
            0.6,
        );
        assert!(from_m.fatigue_mean > 0.4);
        assert!(from_m.core_temp_c > 39.0);
        assert!(from_m.heart_bpm > 150.0);
        assert!(from_m.sweat > 0.5);

        // NaN / Inf sanitization & bounds check.
        let mut poisoned = SimLivingSnapshot {
            heart_bpm: f32::NAN,
            breath_depth: f32::INFINITY,
            breath_rate: f32::NEG_INFINITY,
            fatigue_groups: [f32::NAN; 7],
            fatigue_mean: f32::NAN,
            fear: f32::INFINITY,
            arousal: f32::NEG_INFINITY,
            effort: f32::NAN,
            core_temp_c: f32::INFINITY,
            flush: f32::NAN,
            sweat: f32::INFINITY,
            sp_o2: f32::NAN,
        };
        poisoned.step_lightweight(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
        assert!(poisoned.heart_bpm.is_finite() && (35.0..=220.0).contains(&poisoned.heart_bpm));
        assert!(poisoned.breath_depth.is_finite() && (0.0..=1.0).contains(&poisoned.breath_depth));
        assert!(poisoned.breath_rate.is_finite() && (6.0..=62.0).contains(&poisoned.breath_rate));
        assert!(poisoned.fatigue_groups.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(poisoned.fatigue_mean.is_finite() && (0.0..=1.0).contains(&poisoned.fatigue_mean));
        assert!(poisoned.fear.is_finite() && (0.0..=1.0).contains(&poisoned.fear));
        assert!(poisoned.arousal.is_finite() && (0.0..=1.0).contains(&poisoned.arousal));
        assert!(poisoned.effort.is_finite() && (0.0..=1.0).contains(&poisoned.effort));
        assert!(poisoned.core_temp_c.is_finite() && (28.0..=42.5).contains(&poisoned.core_temp_c));
        assert!(poisoned.flush.is_finite() && (-1.0..=1.0).contains(&poisoned.flush));
        assert!(poisoned.sweat.is_finite() && (0.0..=1.0).contains(&poisoned.sweat));
        assert!(poisoned.sp_o2.is_finite() && (0.5..=1.0).contains(&poisoned.sp_o2));
        poisoned.step_lightweight(0.25, f32::NAN, 99.0, -5.0);
        assert!((0.0..=1.0).contains(&poisoned.fear));
        assert!((0.0..=1.0).contains(&poisoned.arousal));
        assert!((0.0..=1.0).contains(&poisoned.effort));
    }

    #[test]
    fn vitals_authoritative_in_world_zero_clone_parity_and_edge_cases() {
        let mut sim = crate::SimWorld::new(crate::SimConfig::default());
        let hunger = MeterId(0);
        let starving = EffectId(10);
        let weak = EffectId(11);
        {
            let mut schema = sim.world_mut().resource_mut::<SurvivalSchema>();
            schema.register_meter(MeterDef {
                id: hunger,
                min: 0.0,
                max: 100.0,
                initial: 25.0,
                rate_per_sec: -1.0,
                low_threshold: Some(20.0),
                high_threshold: None,
            });
            schema.register_meter_rules(
                hunger,
                MeterRules {
                    drain: 1.0,
                    regen: 0.0,
                    default_drains: true,
                    low_effect: Some(starving),
                    zero_effect: None,
                },
            );
            schema.register_effect(StateEffectDef {
                id: starving,
                duration_secs: 1.0,
                pulse_interval_secs: None,
                pulse_meter: None,
                pulse_delta: 0.0,
                cancels: vec![],
                successor: Some(weak),
            });
            schema.register_effect(StateEffectDef {
                id: weak,
                duration_secs: 5.0,
                pulse_interval_secs: None,
                pulse_meter: None,
                pulse_delta: 0.0,
                cancels: vec![],
                successor: None,
            });
        }

        // Missing entity / missing SurvivalMeters must leave prior outcomes intact.
        sim.world_mut()
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .push(SimOutcome::HealthZero {
                entity: StableSimId(999),
            });
        let bare = sim.spawn_sim_entity(ActiveStateEffects::default());
        let input = VitalsTickInput {
            forced_drain: None,
            pulse_meter: None,
            external_pulse_delta: 0.0,
            negative_pulse_scale: 1.0,
            effect_deadlines: &[],
        };
        assert!(step_vitals_authoritative_in_world(sim.world_mut(), bare, &input).is_empty());
        assert_eq!(
            sim.world().resource::<SimEventQueue<SimOutcome>>().len(),
            1,
            "entity missing SurvivalMeters must not clear prior outcomes"
        );

        let meters = SurvivalMeters::from_schema(sim.world().resource::<SurvivalSchema>());
        let actor = sim.spawn_sim_entity((
            meters,
            ActiveStateEffects::default(),
            EffectTickAges::default(),
            RecoveryRngState::default(),
        ));

        // Drop hunger across low threshold -> activates `starving`.
        let (new_v, act) =
            apply_meter_delta_in_world(sim.world_mut(), actor, hunger, -10.0, true);
        assert_eq!(new_v, Some(15.0));
        assert_eq!(act, vec![starving]);
        assert!(sim.world().contains_resource::<SurvivalSchema>());

        // Remove with successors -> activates `weak`.
        let succ = remove_effect_in_world(sim.world_mut(), actor, starving, true);
        assert_eq!(succ, vec![weak]);

        // Consumable restores hunger (crossing above low_threshold) & clears `weak`.
        let cons_act = apply_consumable_in_world(
            sim.world_mut(),
            actor,
            &[(hunger, 40.0)],
            &[weak],
            &[],
        );
        assert!(cons_act.is_empty());

        // Activate `starving` directly and step 120 ticks (1.0s) so it expires naturally into `weak`.
        assert!(activate_effect_in_world(sim.world_mut(), actor, starving));
        let mut saw_weak = false;
        for _ in 0..120 {
            let a = step_vitals_authoritative_in_world(sim.world_mut(), actor, &input);
            if a.contains(&weak) {
                saw_weak = true;
            }
        }
        assert!(saw_weak, "expected natural expiry successor activation");
        assert!(sim.world().contains_resource::<SurvivalSchema>());
    }

    #[test]
    #[ignore = "manual release perf benchmark for Wave 12 vitals clone elimination"]
    fn bench_w12_vitals_authoritative_in_world() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut sim = crate::SimWorld::new(crate::SimConfig::default());
        {
            let mut schema = sim.world_mut().resource_mut::<SurvivalSchema>();
            for i in 0..8u32 {
                let id = MeterId(i);
                schema.register_meter(MeterDef {
                    id,
                    min: 0.0,
                    max: 100.0,
                    initial: 80.0,
                    rate_per_sec: -0.05,
                    low_threshold: Some(20.0),
                    high_threshold: Some(90.0),
                });
                schema.register_meter_rules(
                    id,
                    MeterRules {
                        drain: 0.05,
                        regen: 0.02,
                        default_drains: i < 4,
                        low_effect: Some(EffectId(i)),
                        zero_effect: Some(EffectId(i + 8)),
                    },
                );
            }
            for i in 0..16u32 {
                let eff = EffectId(i);
                schema.register_effect(StateEffectDef {
                    id: eff,
                    duration_secs: 600.0,
                    pulse_interval_secs: Some(5.0),
                    pulse_meter: Some(MeterId(i % 8)),
                    pulse_delta: -0.25,
                    cancels: vec![],
                    successor: if i < 8 { Some(EffectId(i + 8)) } else { None },
                });
                schema.register_effect_rules(
                    eff,
                    EffectRules {
                        speed_multiplier: 1.0,
                        rate_modifiers: vec![(MeterId(i % 8), 0.1, 0.0)],
                        pulses: vec![(5.0, -0.25)],
                        successors: if i < 8 { vec![EffectId(i + 8)] } else { vec![] },
                    },
                );
            }
        }
        let meters = SurvivalMeters::from_schema(sim.world().resource::<SurvivalSchema>());
        let actor = sim.spawn_sim_entity((
            meters,
            ActiveStateEffects::default(),
            EffectTickAges::default(),
            RecoveryRngState::default(),
        ));
        assert!(activate_effect_in_world(sim.world_mut(), actor, EffectId(0)));
        assert!(activate_effect_in_world(sim.world_mut(), actor, EffectId(1)));
        assert!(activate_effect_in_world(sim.world_mut(), actor, EffectId(2)));

        let input = VitalsTickInput {
            forced_drain: None,
            pulse_meter: Some(MeterId(0)),
            external_pulse_delta: 0.0,
            negative_pulse_scale: 1.0,
            effect_deadlines: &[],
        };

        let ticks = 50_000usize;
        // Warmup
        for _ in 0..1_000 {
            black_box(step_vitals_authoritative_in_world(
                sim.world_mut(),
                actor,
                &input,
            ));
        }

        let t0 = Instant::now();
        let mut activated_total = 0usize;
        for _ in 0..ticks {
            let act = step_vitals_authoritative_in_world(
                black_box(sim.world_mut()),
                actor,
                black_box(&input),
            );
            activated_total += act.len();
        }
        let elapsed = t0.elapsed();
        let ns_per_tick = elapsed.as_secs_f64() * 1e9 / ticks as f64;
        let tps = ticks as f64 / elapsed.as_secs_f64();
        let digest = sim.digest();
        println!(
            "[W12_VITALS_BENCH] ticks={ticks} avg={ns_per_tick:8.1} ns/tick tps={tps:10.0} activated={activated_total} digest=0x{digest:016x}"
        );
    }
}
