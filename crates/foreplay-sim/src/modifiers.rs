//! Dirty-flag stat modifier stack reusing `foreplay_abilities::ModifierOp` semantics.
//!
//! `recalculate_dirty_stats` is guarded by `Changed<StatModifierStack>` so idle entities perform zero work.

use bevy_ecs::prelude::{Changed, Component, Entity, Query, Res, ResMut};
use foreplay_abilities::ModifierOp;
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::events::{ModifierCmd, SimEventQueue, SimOutcome};
use crate::ids::{StableEntityIndex, StableSimId, StatId};

/// Single numeric stat modifier tagged with a logical `source_id` for bulk removal.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatModifier {
    pub source_id: u64,
    pub stat: StatId,
    pub op: ModifierOp,
    pub magnitude: f64,
}

/// Authoritative base stats and active modifiers for an entity.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StatModifierStack {
    pub base_values: Vec<(StatId, f64)>,
    pub modifiers: Vec<StatModifier>,
}

impl StatModifierStack {
    /// Creates an empty modifier stack.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets or inserts the base value for `stat`. Non-finite values are ignored.
    pub fn set_base(&mut self, stat: StatId, base: f64) {
        if !base.is_finite() {
            return;
        }
        if let Some(entry) = self.base_values.iter_mut().find(|(id, _)| *id == stat) {
            entry.1 = base;
        } else {
            self.base_values.push((stat, base));
            self.base_values.sort_by_key(|(id, _)| *id);
        }
    }

    /// Returns the base value for `stat` (defaults to `0.0` if unset or non-finite).
    #[must_use]
    pub fn base(&self, stat: StatId) -> f64 {
        self.base_values
            .iter()
            .find(|(id, _)| *id == stat)
            .map_or(0.0, |(_, v)| if v.is_finite() { *v } else { 0.0 })
    }

    /// Appends a finite modifier to the stack. Non-finite magnitudes are ignored.
    pub fn add_modifier(&mut self, modifier: StatModifier) {
        if !modifier.magnitude.is_finite() {
            return;
        }
        self.modifiers.push(modifier);
    }

    /// Removes all modifiers matching `source_id` and returns the count removed.
    pub fn remove_source(&mut self, source_id: u64) -> usize {
        let before = self.modifiers.len();
        self.modifiers.retain(|m| m.source_id != source_id);
        before - self.modifiers.len()
    }

    /// Clears all modifiers while keeping base values intact.
    pub fn clear_modifiers(&mut self) {
        self.modifiers.clear();
    }

    /// Evaluates the effective value of `stat`:
    /// `Override` (last finite wins) > `(base + sum(Add)) * product(Multiply)`.
    /// Non-finite inputs are skipped and overflow falls back to the finite `base`.
    #[must_use]
    pub fn evaluate(&self, stat: StatId) -> f64 {
        let base = self.base(stat);
        let mut add_sum = 0.0_f64;
        let mut mul_prod = 1.0_f64;
        let mut override_val: Option<f64> = None;

        for m in &self.modifiers {
            if m.stat != stat || !m.magnitude.is_finite() {
                continue;
            }
            match m.op {
                ModifierOp::Add => add_sum += m.magnitude,
                ModifierOp::Multiply => mul_prod *= m.magnitude,
                ModifierOp::Override => override_val = Some(m.magnitude),
            }
        }
        let result = override_val.unwrap_or((base + add_sum) * mul_prod);
        if result.is_finite() { result } else { base }
    }
}

/// Cached effective stat values recomputed only when [`StatModifierStack`] changes.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EffectiveStats {
    pub values: Vec<(StatId, f64)>,
    /// Number of times this component has been recomputed (useful for dirty-flag verification).
    pub recalc_count: u64,
}

impl EffectiveStats {
    /// Looks up the cached effective value for `stat`.
    #[must_use]
    pub fn get(&self, stat: StatId) -> Option<f64> {
        self.values
            .binary_search_by_key(&stat, |(id, _)| *id)
            .ok()
            .map(|idx| self.values[idx].1)
    }

    /// Recomputes all effective stats from `stack` in canonical ascending `StatId` order.
    pub fn recompute_from(&mut self, stack: &StatModifierStack) {
        self.values.clear();
        for &(stat, _) in &stack.base_values {
            if self.values.iter().all(|(id, _)| *id != stat) {
                self.values.push((stat, 0.0));
            }
        }
        for m in &stack.modifiers {
            if self.values.iter().all(|(id, _)| *id != m.stat) {
                self.values.push((m.stat, 0.0));
            }
        }
        self.values.sort_by_key(|(id, _)| *id);
        for (stat, val) in &mut self.values {
            *val = stack.evaluate(*stat);
        }
        self.recalc_count = self.recalc_count.wrapping_add(1);
    }
}

fn find_entity_for_stack(
    stable: StableSimId,
    index: &StableEntityIndex,
    stacks: &Query<(Entity, &StableSimId, &mut StatModifierStack)>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && stacks.contains(e)
    {
        return Some(e);
    }
    stacks
        .iter()
        .find(|(_, id, _)| **id == stable)
        .map(|(e, _, _)| e)
}

/// `SimPhase::Modifiers` system: drains [`SimEventQueue<ModifierCmd>`] and mutates matching stacks.
pub fn process_modifier_commands(
    mut queue: ResMut<SimEventQueue<ModifierCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    index: Res<StableEntityIndex>,
    mut stacks: Query<(Entity, &StableSimId, &mut StatModifierStack)>,
) {
    if queue.is_empty() {
        return;
    }
    for cmd in queue.drain() {
        let target = match cmd {
            ModifierCmd::SetBase { entity, .. }
            | ModifierCmd::AddModifier { entity, .. }
            | ModifierCmd::RemoveSource { entity, .. }
            | ModifierCmd::ClearModifiers { entity } => entity,
        };
        let Some(e) = find_entity_for_stack(target, &index, &stacks) else {
            outcomes.push(SimOutcome::CommandRejected {
                error: SimError::UnknownEntity(target),
            });
            continue;
        };
        if let Ok((_, _, mut stack)) = stacks.get_mut(e) {
            match cmd {
                ModifierCmd::SetBase { stat, base, .. } => {
                    if !base.is_finite() {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::NonFiniteStatValue { stat, value: base },
                        });
                        continue;
                    }
                    stack.set_base(stat, base);
                }
                ModifierCmd::AddModifier { modifier, .. } => {
                    if !modifier.magnitude.is_finite() {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::NonFiniteStatValue {
                                stat: modifier.stat,
                                value: modifier.magnitude,
                            },
                        });
                        continue;
                    }
                    stack.add_modifier(modifier);
                }
                ModifierCmd::RemoveSource { source_id, .. } => {
                    stack.remove_source(source_id);
                }
                ModifierCmd::ClearModifiers { .. } => stack.clear_modifiers(),
            }
        }
    }
}

/// `SimPhase::Modifiers` system: recomputes [`EffectiveStats`] ONLY for entities whose
/// [`StatModifierStack`] changed (`Changed<StatModifierStack>`).
pub fn recalculate_dirty_stats(
    mut query: Query<(&StatModifierStack, &mut EffectiveStats), Changed<StatModifierStack>>,
) {
    for (stack, mut effective) in &mut query {
        effective.recompute_from(stack);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::{Schedule, World};

    #[test]
    fn additive_multiplicative_and_override_ordering() {
        let speed = StatId(0);
        let mut stack = StatModifierStack::new();
        stack.set_base(speed, 10.0);
        stack.add_modifier(StatModifier {
            source_id: 1,
            stat: speed,
            op: ModifierOp::Add,
            magnitude: 5.0,
        });
        stack.add_modifier(StatModifier {
            source_id: 2,
            stat: speed,
            op: ModifierOp::Multiply,
            magnitude: 1.5,
        });
        // (10 + 5) * 1.5 = 22.5
        assert!((stack.evaluate(speed) - 22.5).abs() < 1e-12);

        // Override takes precedence over Add and Multiply
        stack.add_modifier(StatModifier {
            source_id: 3,
            stat: speed,
            op: ModifierOp::Override,
            magnitude: 0.0,
        });
        assert!((stack.evaluate(speed) - 0.0).abs() < 1e-12);

        // Removing override restores (10 + 5) * 1.5 = 22.5
        assert_eq!(stack.remove_source(3), 1);
        assert!((stack.evaluate(speed) - 22.5).abs() < 1e-12);
    }

    #[test]
    fn dirty_flag_skips_unchanged_entities() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(recalculate_dirty_stats);

        let stat = StatId(1);
        let mut stack = StatModifierStack::new();
        stack.set_base(stat, 100.0);
        let entity = world.spawn((stack, EffectiveStats::default())).id();

        // First run: newly spawned -> Changed triggers once
        schedule.run(&mut world);
        let eff = world.get::<EffectiveStats>(entity).unwrap();
        assert_eq!(eff.get(stat), Some(100.0));
        assert_eq!(eff.recalc_count, 1);

        // Subsequent idle runs: zero recomputations!
        for _ in 0..10 {
            schedule.run(&mut world);
        }
        let eff = world.get::<EffectiveStats>(entity).unwrap();
        assert_eq!(eff.recalc_count, 1);

        // Mutating stack triggers exactly one recomputation
        world
            .get_mut::<StatModifierStack>(entity)
            .unwrap()
            .add_modifier(StatModifier {
                source_id: 7,
                stat,
                op: ModifierOp::Add,
                magnitude: 25.0,
            });
        schedule.run(&mut world);
        let eff = world.get::<EffectiveStats>(entity).unwrap();
        assert_eq!(eff.get(stat), Some(125.0));
        assert_eq!(eff.recalc_count, 2);
    }
}
