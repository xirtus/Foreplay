//! Fixed-rate (120 Hz) survival vitals meters, disabled-meter bitmask, state effects, pulses, and successors.

use bevy_ecs::prelude::{Component, Entity, Local, Query, Res, ResMut, Resource};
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

/// O(1) schema resource holding meter and state-effect definitions indexed by `u32` ID.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurvivalSchema {
    meters: Vec<Option<MeterDef>>,
    effects: Vec<Option<StateEffectDef>>,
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

    /// Registers a state effect definition at `def.id`.
    pub fn register_effect(&mut self, def: StateEffectDef) {
        let idx = def.id.index();
        if idx >= self.effects.len() {
            self.effects.resize(idx + 1, None);
        }
        self.effects[idx] = Some(def);
    }

    /// Looks up a meter definition in O(1).
    #[must_use]
    pub fn meter(&self, id: MeterId) -> Option<&MeterDef> {
        self.meters.get(id.index()).and_then(Option::as_ref)
    }

    /// Looks up a state effect definition in O(1).
    #[must_use]
    pub fn effect(&self, id: EffectId) -> Option<&StateEffectDef> {
        self.effects.get(id.index()).and_then(Option::as_ref)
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
