//! Fixed-rate (120 Hz) survival vitals meters, disabled-meter bitmask, state effects, pulses, and successors.

use bevy_ecs::prelude::{Component, Entity, Local, Query, Res, ResMut, Resource, World};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::clock::{SimClock, SimRng};
use crate::events::{SimEventQueue, SimOutcome, VitalsCmd};
use crate::ids::{EffectId, MeterId, StableEntityIndex, StableSimId};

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

/// Converts a duration in seconds to fixed simulation ticks (`(duration * hz).ceil()`).
#[must_use]
pub fn duration_to_ticks(duration_secs: f64, hz: u32) -> u32 {
    if duration_secs <= 0.0 {
        return 0;
    }
    (duration_secs * f64::from(hz.max(1))).ceil() as u32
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

/// O(1) schema resource holding meter and state-effect definitions indexed by `u32` ID.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurvivalSchema {
    meters: Vec<Option<MeterDef>>,
    effects: Vec<Option<StateEffectDef>>,
    #[serde(default)]
    meter_rules: Vec<Option<MeterRules>>,
    #[serde(default)]
    effect_rules: Vec<Option<EffectRules>>,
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
        self.meters
            .iter()
            .find(|m| m.id == meter)
            .map(|m| m.value)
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

fn activate_effect_components(
    entity: StableSimId,
    effect_id: EffectId,
    hz: u32,
    schema: &SurvivalSchema,
    effects: &mut ActiveStateEffects,
    ages: &mut EffectTickAges,
    outcomes: &mut SimEventQueue<SimOutcome>,
) -> bool {
    let Some(def) = schema.effect(effect_id) else {
        return false;
    };
    for &cancel in &def.cancels {
        effects.remove_effect(cancel);
        ages.remove(cancel);
    }
    let remaining_ticks = if def.duration_secs <= 0.0 {
        u32::MAX
    } else {
        duration_to_ticks(def.duration_secs, hz)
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
    ages.set(effect_id, 0);
    outcomes.push(SimOutcome::EffectApplied {
        entity,
        effect: effect_id,
    });
    true
}

fn remove_effect_components(
    effect_id: EffectId,
    effects: &mut ActiveStateEffects,
    ages: &mut EffectTickAges,
) -> bool {
    let removed_a = effects.remove_effect(effect_id);
    let removed_b = ages.remove(effect_id);
    removed_a || removed_b
}

fn apply_crossings_components(
    entity: StableSimId,
    crossings: &[(EffectId, bool)],
    hz: u32,
    schema: &SurvivalSchema,
    effects: &mut ActiveStateEffects,
    ages: &mut EffectTickAges,
    outcomes: &mut SimEventQueue<SimOutcome>,
    activated: &mut Vec<EffectId>,
) {
    for &(effect_id, add) in crossings {
        if add {
            if activate_effect_components(entity, effect_id, hz, schema, effects, ages, outcomes) {
                activated.push(effect_id);
            }
        } else {
            remove_effect_components(effect_id, effects, ages);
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
    let schema = world.resource::<SurvivalSchema>().clone();
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let Some(mut effects) = world.get::<ActiveStateEffects>(entity).cloned() else {
        return false;
    };
    let mut ages = world
        .get::<EffectTickAges>(entity)
        .cloned()
        .unwrap_or_default();
    let ok = activate_effect_components(
        stable_id,
        effect_id,
        hz,
        &schema,
        &mut effects,
        &mut ages,
        &mut outcomes,
    );
    if let Some(mut comp) = world.get_mut::<ActiveStateEffects>(entity) {
        *comp = effects;
    }
    if let Some(mut comp) = world.get_mut::<EffectTickAges>(entity) {
        *comp = ages;
    }
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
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
    let schema = world.resource::<SurvivalSchema>().clone();
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let Some(mut effects) = world.get::<ActiveStateEffects>(entity).cloned() else {
        return Vec::new();
    };
    let mut ages = world
        .get::<EffectTickAges>(entity)
        .cloned()
        .unwrap_or_default();

    let mut activated = Vec::new();
    let removed = remove_effect_components(effect_id, &mut effects, &mut ages);
    if removed && trigger_successors {
        if let Some(rules) = schema.effect_rules(effect_id) {
            for &next in &rules.successors {
                if activate_effect_components(
                    stable_id,
                    next,
                    hz,
                    &schema,
                    &mut effects,
                    &mut ages,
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
                &mut ages,
                &mut outcomes,
            )
        {
            activated.push(next);
        }
    }

    if let Some(mut comp) = world.get_mut::<ActiveStateEffects>(entity) {
        *comp = effects;
    }
    if let Some(mut comp) = world.get_mut::<EffectTickAges>(entity) {
        *comp = ages;
    }
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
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
    let schema = world.resource::<SurvivalSchema>().clone();
    let Some(def) = schema.meter(meter) else {
        return (None, Vec::new());
    };
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let mut crossings = Vec::new();
    let new_val = {
        let Some(mut meters) = world.get_mut::<SurvivalMeters>(entity) else {
            return (None, Vec::new());
        };
        if respect_disabled && meters.is_disabled(meter) {
            return (meters.get(meter), Vec::new());
        }
        let Some(state) = meters.meters.iter_mut().find(|m| m.id == meter) else {
            return (None, Vec::new());
        };
        let old = state.value;
        state.value = (old + delta).clamp(def.min, def.max);
        let updated = state.value;
        check_threshold_edges(stable_id, state, def, &mut outcomes);
        collect_meter_threshold_crossings(def, schema.meter_rules(meter), old, updated, &mut crossings);
        updated
    };

    let mut activated = Vec::new();
    if !crossings.is_empty()
        && let Some(mut effects) = world.get::<ActiveStateEffects>(entity).cloned()
    {
        let mut ages = world
            .get::<EffectTickAges>(entity)
            .cloned()
            .unwrap_or_default();
        apply_crossings_components(
            stable_id,
            &crossings,
            hz,
            &schema,
            &mut effects,
            &mut ages,
            &mut outcomes,
            &mut activated,
        );
        if let Some(mut comp) = world.get_mut::<ActiveStateEffects>(entity) {
            *comp = effects;
        }
        if let Some(mut comp) = world.get_mut::<EffectTickAges>(entity) {
            *comp = ages;
        }
    }
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    (Some(new_val), activated)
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
    let schema = world.resource::<SurvivalSchema>().clone();
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let mut crossings = Vec::new();

    if let Some(mut meters) = world.get_mut::<SurvivalMeters>(entity) {
        for &(meter_id, delta) in changes {
            if let Some(def) = schema.meter(meter_id)
                && let Some(state) = meters.meters.iter_mut().find(|m| m.id == meter_id)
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
    if let Some(mut effects) = world.get::<ActiveStateEffects>(entity).cloned() {
        let mut ages = world
            .get::<EffectTickAges>(entity)
            .cloned()
            .unwrap_or_default();
        for &end_id in end_effects {
            remove_effect_components(end_id, &mut effects, &mut ages);
        }
        for &start_id in start_effects {
            if activate_effect_components(
                stable_id,
                start_id,
                hz,
                &schema,
                &mut effects,
                &mut ages,
                &mut outcomes,
            ) {
                activated.push(start_id);
            }
        }
        apply_crossings_components(
            stable_id,
            &crossings,
            hz,
            &schema,
            &mut effects,
            &mut ages,
            &mut outcomes,
            &mut activated,
        );
        if let Some(mut comp) = world.get_mut::<ActiveStateEffects>(entity) {
            *comp = effects;
        }
        if let Some(mut comp) = world.get_mut::<EffectTickAges>(entity) {
            *comp = ages;
        }
    }

    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    activated
}

/// Authoritatively steps `entity`'s 120 Hz survival vitals inside `world` with bit-exact Hyper
/// floating-point order (pulses, negative-pulse exposure scaling, effect rate modifiers, dynamic
/// drain/regen selection, expiry successors, and threshold crossings). Advances `SimClock` by 1 tick
/// and returns all newly activated [`EffectId`]s in exact activation order.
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
    let hz_f64 = f64::from(hz);
    let schema = world.resource::<SurvivalSchema>().clone();
    let mut outcomes = SimEventQueue::<SimOutcome>::new();

    let Some(mut meters) = world.get::<SurvivalMeters>(entity).cloned() else {
        return Vec::new();
    };
    let mut effects = world
        .get::<ActiveStateEffects>(entity)
        .cloned()
        .unwrap_or_default();
    let mut ages = world
        .get::<EffectTickAges>(entity)
        .cloned()
        .unwrap_or_default();

    // 1. Advance active effect ages, sum scheduled pulses, and collect expired effects.
    let mut pulse = input.external_pulse_delta;
    let mut expired = Vec::new();
    for (effect_id, age) in &mut ages.ages {
        *age = age.saturating_add(1);
        let cur_age = *age;
        if let Some(rules) = schema.effect_rules(*effect_id) {
            for &(seconds, amount) in &rules.pulses {
                let period = ((seconds * hz_f64).round() as u64).max(1);
                if cur_age.is_multiple_of(period) {
                    pulse += amount;
                }
            }
        } else if let Some(def) = schema.effect(*effect_id)
            && let Some(seconds) = def.pulse_interval_secs
        {
            let period = ((seconds * hz_f64).round() as u64).max(1);
            if cur_age.is_multiple_of(period) {
                pulse += def.pulse_delta;
            }
        }
        let duration_expired = schema
            .effect(*effect_id)
            .is_some_and(|def| def.duration_secs > 0.0 && cur_age >= (def.duration_secs * hz_f64).ceil() as u64);
        let deadline_expired = input
            .effect_deadlines
            .iter()
            .any(|&(id, deadline)| id == *effect_id && cur_age >= deadline);
        if duration_expired || deadline_expired {
            expired.push(*effect_id);
        }
    }

    // Keep ActiveStateEffects counters synchronized with EffectTickAges.
    for active in &mut effects.active {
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

    if pulse < 0.0 {
        pulse *= input.negative_pulse_scale;
    }

    // 2. Step each enabled survival meter with active-effect rate modifiers and pulse.
    let disabled_mask = meters.disabled_mask;
    let mut crossings = Vec::new();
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
            for &(eff_id, _) in &ages.ages {
                if let Some(eff_rules) = schema.effect_rules(eff_id) {
                    for &(m_id, d_loss, d_regen) in &eff_rules.rate_modifiers {
                        if m_id == state.id {
                            loss += d_loss;
                            regen += d_regen;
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

        let old = state.value;
        let pulse_delta = if input.pulse_meter == Some(state.id) {
            pulse
        } else {
            0.0
        };
        state.value = (old + rate / hz_f64 + pulse_delta).clamp(def.min, def.max);
        let updated = state.value;
        check_threshold_edges(stable_id, state, def, &mut outcomes);
        collect_meter_threshold_crossings(def, rules, old, updated, &mut crossings);
    }

    // 3. Remove expired effects and activate their successors.
    let mut activated = Vec::new();
    for effect_id in expired {
        remove_effect_components(effect_id, &mut effects, &mut ages);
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
                    &schema,
                    &mut effects,
                    &mut ages,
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
                &mut ages,
                &mut outcomes,
            )
        {
            activated.push(next);
        }
    }

    // 4. Apply meter threshold crossings.
    apply_crossings_components(
        stable_id,
        &crossings,
        hz,
        &schema,
        &mut effects,
        &mut ages,
        &mut outcomes,
        &mut activated,
    );

    if let Some(mut comp) = world.get_mut::<SurvivalMeters>(entity) {
        *comp = meters;
    }
    if let Some(mut comp) = world.get_mut::<ActiveStateEffects>(entity) {
        *comp = effects;
    }
    if let Some(mut comp) = world.get_mut::<EffectTickAges>(entity) {
        *comp = ages;
    }
    let mut world_outcomes = world.resource_mut::<SimEventQueue<SimOutcome>>();
    world_outcomes.clear();
    world_outcomes.extend(outcomes.drain());

    activated
}

fn find_vitals_entity(
    stable: StableSimId,
    index: &StableEntityIndex,
    query: &Query<(
        Entity,
        &StableSimId,
        &mut SurvivalMeters,
        Option<&mut ActiveStateEffects>,
    )>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && query.contains(e) {
            return Some(e);
        }
    query
        .iter()
        .find(|(_, id, _, _)| **id == stable)
        .map(|(e, _, _, _)| e)
}

/// `SimPhase::Vitals` system: processes [`VitalsCmd`]s and ticks survival meters & state effects at fixed `clock.hz`.
#[allow(clippy::too_many_arguments)]
pub fn step_survival_vitals(
    clock: Res<SimClock>,
    schema: Res<SurvivalSchema>,
    index: Res<StableEntityIndex>,
    mut rng: ResMut<SimRng>,
    mut cmd_queue: ResMut<SimEventQueue<VitalsCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut successors_buf: Local<Vec<EffectId>>,
    mut query: Query<(
        Entity,
        &StableSimId,
        &mut SurvivalMeters,
        Option<&mut ActiveStateEffects>,
    )>,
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
                    if let Ok((_, _, mut meters, _)) = query.get_mut(e)
                        && let Err(error) =
                            meters.apply_delta(entity, meter, delta, &schema, &mut outcomes)
                        {
                            outcomes.push(SimOutcome::CommandRejected { error });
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
                    if let Ok((_, _, mut meters, _)) = query.get_mut(e) {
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
                    if let Ok((_, _, _, Some(mut effects))) = query.get_mut(e)
                        && let Err(error) =
                            effects.apply_effect(entity, effect, hz, &schema, &mut outcomes)
                        {
                            outcomes.push(SimOutcome::CommandRejected { error });
                        }
                }
                VitalsCmd::RemoveEffect { entity, effect } => {
                    let Some(e) = find_vitals_entity(entity, &index, &query) else {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::UnknownEntity(entity),
                        });
                        continue;
                    };
                    if let Ok((_, _, _, Some(mut effects))) = query.get_mut(e) {
                        effects.remove_effect(effect);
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
                    if let Ok((_, _, mut meters, effects_opt)) = query.get_mut(e) {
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
                            && let Some(mut effects) = effects_opt {
                                let _ = effects.apply_effect(
                                    entity,
                                    dirty_effect,
                                    hz,
                                    &schema,
                                    &mut outcomes,
                                );
                            }
                    }
                }
            }
        }
    }

    let inv_hz = 1.0 / f64::from(hz);

    for (_, &stable_id, mut meters, effects_opt) in &mut query {
        // 1. Step active state effects (pulses, expiries, successors).
        if let Some(mut effects) = effects_opt
            && !effects.active.is_empty() {
                successors_buf.clear();
                let mut i = 0;
                while i < effects.active.len() {
                    let effect_id = effects.active[i].effect;
                    if let Some(def) = schema.effect(effect_id) {
                        if let Some(ref mut pulse_rem) = effects.active[i].ticks_until_pulse {
                            if *pulse_rem <= 1 {
                                if let Some(pulse_meter) = def.pulse_meter
                                    && !meters.is_disabled(pulse_meter) {
                                        let _ = meters.apply_delta(
                                            stable_id,
                                            pulse_meter,
                                            def.pulse_delta,
                                            &schema,
                                            &mut outcomes,
                                        );
                                    }
                                if let Some(interval) = def.pulse_interval_secs {
                                    *pulse_rem = pulse_to_ticks(interval, hz);
                                }
                            } else {
                                *pulse_rem -= 1;
                            }
                        }

                        if effects.active[i].remaining_ticks <= 1 {
                            effects.active.remove(i);
                            outcomes.push(SimOutcome::EffectExpired {
                                entity: stable_id,
                                effect: effect_id,
                            });
                            if let Some(succ) = def.successor {
                                successors_buf.push(succ);
                            }
                            continue;
                        }
                        effects.active[i].remaining_ticks -= 1;
                    }
                    i += 1;
                }

                for &succ in successors_buf.iter() {
                    let _ = effects.apply_effect(stable_id, succ, hz, &schema, &mut outcomes);
                }
            }

        // 2. Step each enabled survival meter by `rate_per_sec / hz`.
        let disabled_mask = meters.disabled_mask;
        for state in &mut meters.meters {
            let bit = if state.id.0 < 64 {
                1u64 << state.id.0
            } else {
                0
            };
            if (disabled_mask & bit) != 0 {
                continue;
            }
            if let Some(def) = schema.meter(state.id)
                && def.rate_per_sec != 0.0 {
                    state.value = (state.value + def.rate_per_sec * inv_hz).clamp(def.min, def.max);
                    check_threshold_edges(stable_id, state, def, &mut outcomes);
                }
        }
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
}
