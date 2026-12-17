//! Tactical AI coordination: bounded [`CombatSlotAllocator`] attack-token ring and
//! diurnal 24-hour [`NpcSchedule`].
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;

/// Attack ring category managed by [`CombatSlotAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CombatSlotKind {
    Melee,
    Ranged,
}

/// An active attack-token slot held by an attacker around a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombatSlotAssignment {
    pub attacker: EntityId,
    pub kind: CombatSlotKind,
    /// Deterministic ring index in `0..max_slots` for even angular spacing around the target.
    pub slot_index: usize,
    pub priority: i32,
    pub remaining_ticks: u32,
}

/// Outcome of requesting an attack token from [`CombatSlotAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotRequestOutcome {
    /// Attacker was granted `slot_index` (optionally preempting a lower-priority holder).
    Granted {
        slot_index: usize,
        preempted: Option<EntityId>,
    },
    /// Attacker already holds a slot of this kind.
    AlreadyAssigned { slot_index: usize },
    /// Attacker is on post-turn cooldown and must wait `remaining_ticks` before re-requesting.
    OnCooldown { remaining_ticks: u32 },
    /// Ring is at capacity and no occupant has strictly lower priority.
    DeniedFull,
}

/// Bounded melee/ranged attack-token ring around a target entity.
///
/// Prevents enemy crowds from dogpiling simultaneously by capping active melee and ranged
/// attackers, enforcing deterministic expiry/cooldowns so NPCs take natural turns, and
/// supporting strict priority preemption for elites/bosses.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombatSlotAllocator {
    pub max_melee_slots: usize,
    pub max_ranged_slots: usize,
    pub default_hold_ticks: u32,
    pub default_cooldown_ticks: u32,
    melee_slots: Vec<Option<CombatSlotAssignment>>,
    ranged_slots: Vec<Option<CombatSlotAssignment>>,
    cooldowns: BTreeMap<EntityId, u32>,
}

impl Default for CombatSlotAllocator {
    fn default() -> Self {
        Self::new(2, 3, 60, 45)
    }
}

impl CombatSlotAllocator {
    /// Creates a bounded attack-token allocator with deterministic hold and cooldown durations.
    pub fn new(
        max_melee_slots: usize,
        max_ranged_slots: usize,
        default_hold_ticks: u32,
        default_cooldown_ticks: u32,
    ) -> Self {
        Self {
            max_melee_slots,
            max_ranged_slots,
            default_hold_ticks: default_hold_ticks.max(1),
            default_cooldown_ticks,
            melee_slots: vec![None; max_melee_slots],
            ranged_slots: vec![None; max_ranged_slots],
            cooldowns: BTreeMap::new(),
        }
    }

    fn slots_for(&self, kind: CombatSlotKind) -> &[Option<CombatSlotAssignment>] {
        match kind {
            CombatSlotKind::Melee => &self.melee_slots,
            CombatSlotKind::Ranged => &self.ranged_slots,
        }
    }

    fn slots_for_mut(&mut self, kind: CombatSlotKind) -> &mut [Option<CombatSlotAssignment>] {
        match kind {
            CombatSlotKind::Melee => &mut self.melee_slots,
            CombatSlotKind::Ranged => &mut self.ranged_slots,
        }
    }

    /// Requests a melee or ranged attack token for `attacker` with the given `priority`.
    ///
    /// - If `attacker` already holds a slot of `kind`, returns [`SlotRequestOutcome::AlreadyAssigned`].
    /// - If `attacker` is on cooldown, returns [`SlotRequestOutcome::OnCooldown`].
    /// - If an empty ring slot exists, assigns the lowest-index empty slot.
    /// - If full, preempts the lowest-priority occupant (breaking ties by lowest `remaining_ticks`,
    ///   then lowest `slot_index`) when `priority > occupant.priority`.
    pub fn request_slot(
        &mut self,
        attacker: EntityId,
        kind: CombatSlotKind,
        priority: i32,
    ) -> SlotRequestOutcome {
        if let Some(existing) = self
            .slots_for(kind)
            .iter()
            .flatten()
            .find(|s| s.attacker == attacker)
        {
            return SlotRequestOutcome::AlreadyAssigned {
                slot_index: existing.slot_index,
            };
        }

        if let Some(&remaining_ticks) = self.cooldowns.get(&attacker)
            && remaining_ticks > 0
        {
            return SlotRequestOutcome::OnCooldown { remaining_ticks };
        }

        let hold_ticks = self.default_hold_ticks;
        let cooldown_ticks = self.default_cooldown_ticks;

        // First try to claim the first free ring slot.
        let empty_index = self.slots_for(kind).iter().position(Option::is_none);
        if let Some(slot_index) = empty_index {
            self.slots_for_mut(kind)[slot_index] = Some(CombatSlotAssignment {
                attacker,
                kind,
                slot_index,
                priority,
                remaining_ticks: hold_ticks,
            });
            return SlotRequestOutcome::Granted {
                slot_index,
                preempted: None,
            };
        }

        // Ring is full: find the weakest candidate for deterministic priority preemption.
        let victim = self
            .slots_for(kind)
            .iter()
            .flatten()
            .filter(|occ| occ.priority < priority)
            .min_by_key(|occ| (occ.priority, occ.remaining_ticks, occ.slot_index))
            .copied();

        if let Some(victim) = victim {
            let slot_index = victim.slot_index;
            self.slots_for_mut(kind)[slot_index] = Some(CombatSlotAssignment {
                attacker,
                kind,
                slot_index,
                priority,
                remaining_ticks: hold_ticks,
            });
            if cooldown_ticks > 0 {
                self.cooldowns.insert(victim.attacker, cooldown_ticks);
            }
            return SlotRequestOutcome::Granted {
                slot_index,
                preempted: Some(victim.attacker),
            };
        }

        SlotRequestOutcome::DeniedFull
    }

    /// Explicitly releases any slot held by `attacker` and places them on cooldown.
    pub fn release_slot(&mut self, attacker: EntityId) -> bool {
        let mut released = false;
        for slot in self
            .melee_slots
            .iter_mut()
            .chain(self.ranged_slots.iter_mut())
        {
            if slot.is_some_and(|s| s.attacker == attacker) {
                *slot = None;
                released = true;
            }
        }
        if released && self.default_cooldown_ticks > 0 {
            self.cooldowns.insert(attacker, self.default_cooldown_ticks);
        }
        released
    }

    /// Advances all slot timers and cooldowns by one deterministic simulation tick.
    ///
    /// Returns the list of attackers whose slots expired on this tick (in deterministic ring order).
    pub fn step_tick(&mut self) -> Vec<EntityId> {
        self.cooldowns.retain(|_, rem| {
            *rem = rem.saturating_sub(1);
            *rem > 0
        });

        let cooldown_ticks = self.default_cooldown_ticks;
        let mut expired = Vec::new();

        for slot in self
            .melee_slots
            .iter_mut()
            .chain(self.ranged_slots.iter_mut())
        {
            if let Some(assign) = slot {
                assign.remaining_ticks = assign.remaining_ticks.saturating_sub(1);
                if assign.remaining_ticks == 0 {
                    let attacker = assign.attacker;
                    *slot = None;
                    if cooldown_ticks > 0 {
                        self.cooldowns.insert(attacker, cooldown_ticks);
                    }
                    expired.push(attacker);
                }
            }
        }

        expired
    }

    /// Returns the number of currently occupied slots for `kind`.
    pub fn active_count(&self, kind: CombatSlotKind) -> usize {
        self.slots_for(kind)
            .iter()
            .filter(|s| s.is_some())
            .count()
    }

    /// Returns all active assignments for `kind` in ring-index order.
    pub fn active_assignments(&self, kind: CombatSlotKind) -> Vec<CombatSlotAssignment> {
        self.slots_for(kind).iter().flatten().copied().collect()
    }

    /// Returns the `(kind, slot_index)` currently held by `attacker`, if any.
    pub fn slot_of(&self, attacker: EntityId) -> Option<(CombatSlotKind, usize)> {
        for slot in self.melee_slots.iter().flatten() {
            if slot.attacker == attacker {
                return Some((CombatSlotKind::Melee, slot.slot_index));
            }
        }
        for slot in self.ranged_slots.iter().flatten() {
            if slot.attacker == attacker {
                return Some((CombatSlotKind::Ranged, slot.slot_index));
            }
        }
        None
    }

    /// Returns remaining cooldown ticks for `attacker` (`0` if ready).
    pub fn cooldown_remaining(&self, attacker: EntityId) -> u32 {
        self.cooldowns.get(&attacker).copied().unwrap_or(0)
    }

    /// Returns the deterministic ring angle in radians for `slot_index` in `kind`'s ring.
    pub fn slot_angle_radians(&self, kind: CombatSlotKind, slot_index: usize) -> f32 {
        let cap = match kind {
            CombatSlotKind::Melee => self.max_melee_slots,
            CombatSlotKind::Ranged => self.max_ranged_slots,
        };
        if cap == 0 {
            return 0.0;
        }
        let idx = slot_index % cap;
        (idx as f32) * std::f32::consts::TAU / (cap as f32)
    }
}

/// Normalizes any solar hour into `[0.0, 24.0)` deterministically.
pub fn normalize_solar_hour(solar_hour: f32) -> f32 {
    if !solar_hour.is_finite() {
        return 0.0;
    }
    let wrapped = solar_hour.rem_euclid(24.0);
    if wrapped >= 24.0 { 0.0 } else { wrapped }
}

/// Single time block inside a diurnal 24-hour [`NpcSchedule`].
///
/// Supports both daytime intervals (`start_hour < end_hour`, e.g., `8.0..17.0`) and
/// midnight-wrapping intervals (`start_hour > end_hour`, e.g., `22.0..6.0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScheduleBlock {
    pub start_hour: f32,
    pub end_hour: f32,
    pub activity: String,
    pub location_id: String,
}

impl ScheduleBlock {
    /// Creates a new schedule block with start/end hours in `[0.0, 24.0)`.
    pub fn new(
        start_hour: f32,
        end_hour: f32,
        activity: impl Into<String>,
        location_id: impl Into<String>,
    ) -> Self {
        Self {
            start_hour: normalize_solar_hour(start_hour),
            end_hour: normalize_solar_hour(end_hour),
            activity: activity.into(),
            location_id: location_id.into(),
        }
    }

    /// Returns `true` if `solar_hour` falls within this schedule block.
    pub fn contains_hour(&self, solar_hour: f32) -> bool {
        let h = normalize_solar_hour(solar_hour);
        let start = normalize_solar_hour(self.start_hour);
        let end = normalize_solar_hour(self.end_hour);

        if (start - end).abs() <= f32::EPSILON {
            return false;
        }
        if start < end {
            h >= start && h < end
        } else {
            // Wraps across midnight (e.g., 22:00 -> 06:00).
            h >= start || h < end
        }
    }
}

/// Diurnal 24-hour routine schedule for living-world NPCs.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NpcSchedule {
    pub blocks: Vec<ScheduleBlock>,
    pub fallback: Option<ScheduleBlock>,
}

impl NpcSchedule {
    /// Creates a new schedule from an ordered list of [`ScheduleBlock`]s.
    pub fn new(blocks: Vec<ScheduleBlock>) -> Self {
        Self {
            blocks,
            fallback: None,
        }
    }

    /// Configures a fallback activity returned when no schedule block covers the queried hour.
    pub fn with_fallback(
        mut self,
        activity: impl Into<String>,
        location_id: impl Into<String>,
    ) -> Self {
        self.fallback = Some(ScheduleBlock {
            start_hour: 0.0,
            end_hour: 24.0,
            activity: activity.into(),
            location_id: location_id.into(),
        });
        self
    }

    /// Appends a [`ScheduleBlock`] to the schedule.
    pub fn add_block(&mut self, block: ScheduleBlock) {
        self.blocks.push(block);
    }

    /// Queries the active [`ScheduleBlock`] at `solar_hour` (wrapped cleanly into `[0.0, 24.0)`).
    pub fn active_block(&self, solar_hour: f32) -> Option<&ScheduleBlock> {
        let normalized = normalize_solar_hour(solar_hour);
        self.blocks
            .iter()
            .find(|block| block.contains_hour(normalized))
            .or(self.fallback.as_ref())
    }

    /// Convenience helper returning `(activity, location_id)` at `solar_hour`.
    pub fn active_activity(&self, solar_hour: f32) -> Option<(&str, &str)> {
        self.active_block(solar_hour)
            .map(|b| (b.activity.as_str(), b.location_id.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combat_slot_allocator_bounds_crowd_rotates_turns_and_preempts_by_priority() {
        let mut alloc = CombatSlotAllocator::new(2, 1, 3, 2);

        // Two melee attackers fill the 2-slot melee ring; third is denied.
        assert_eq!(
            alloc.request_slot(EntityId(1), CombatSlotKind::Melee, 10),
            SlotRequestOutcome::Granted {
                slot_index: 0,
                preempted: None,
            }
        );
        assert_eq!(
            alloc.request_slot(EntityId(2), CombatSlotKind::Melee, 10),
            SlotRequestOutcome::Granted {
                slot_index: 1,
                preempted: None,
            }
        );
        assert_eq!(
            alloc.request_slot(EntityId(3), CombatSlotKind::Melee, 10),
            SlotRequestOutcome::DeniedFull
        );
        assert_eq!(alloc.active_count(CombatSlotKind::Melee), 2);

        // Re-requesting an already assigned slot reports AlreadyAssigned.
        assert_eq!(
            alloc.request_slot(EntityId(1), CombatSlotKind::Melee, 10),
            SlotRequestOutcome::AlreadyAssigned { slot_index: 0 }
        );

        // Ranged ring is independent of melee ring.
        assert_eq!(
            alloc.request_slot(EntityId(10), CombatSlotKind::Ranged, 5),
            SlotRequestOutcome::Granted {
                slot_index: 0,
                preempted: None,
            }
        );
        assert_eq!(
            alloc.request_slot(EntityId(11), CombatSlotKind::Ranged, 5),
            SlotRequestOutcome::DeniedFull
        );

        // Higher-priority elite preempts lowest-priority melee holder deterministically (slot 0).
        assert_eq!(
            alloc.request_slot(EntityId(99), CombatSlotKind::Melee, 50),
            SlotRequestOutcome::Granted {
                slot_index: 0,
                preempted: Some(EntityId(1)),
            }
        );
        assert_eq!(alloc.cooldown_remaining(EntityId(1)), 2);
        assert_eq!(
            alloc.request_slot(EntityId(1), CombatSlotKind::Melee, 50),
            SlotRequestOutcome::OnCooldown { remaining_ticks: 2 }
        );

        // Step 3 ticks -> all slots expire and rotate onto cooldown, freeing slots for EntityId(3).
        alloc.step_tick();
        alloc.step_tick();
        let expired = alloc.step_tick();
        assert!(expired.contains(&EntityId(99)));
        assert!(expired.contains(&EntityId(2)));
        assert!(expired.contains(&EntityId(10)));
        assert_eq!(alloc.active_count(CombatSlotKind::Melee), 0);
        assert_eq!(alloc.active_count(CombatSlotKind::Ranged), 0);

        // EntityId(3) was never on cooldown and immediately takes its turn.
        assert_eq!(
            alloc.request_slot(EntityId(3), CombatSlotKind::Melee, 10),
            SlotRequestOutcome::Granted {
                slot_index: 0,
                preempted: None,
            }
        );
        // EntityId(1)'s 2-tick cooldown has finished and can take slot 1.
        assert_eq!(alloc.cooldown_remaining(EntityId(1)), 0);
        assert_eq!(
            alloc.request_slot(EntityId(1), CombatSlotKind::Melee, 10),
            SlotRequestOutcome::Granted {
                slot_index: 1,
                preempted: None,
            }
        );

        // Ring angles space attackers evenly around the target (0 and PI for 2 melee slots).
        assert!((alloc.slot_angle_radians(CombatSlotKind::Melee, 0) - 0.0).abs() < 1e-6);
        assert!(
            (alloc.slot_angle_radians(CombatSlotKind::Melee, 1) - std::f32::consts::PI).abs()
                < 1e-6
        );
    }

    #[test]
    fn npc_schedule_queries_daytime_midnight_wrap_and_out_of_range_solar_hours() {
        let schedule = NpcSchedule::new(vec![
            ScheduleBlock::new(6.0, 8.0, "breakfast", "tavern"),
            ScheduleBlock::new(8.0, 17.0, "forge_weapons", "smithy"),
            ScheduleBlock::new(17.0, 22.0, "socialize", "town_square"),
            ScheduleBlock::new(22.0, 6.0, "sleep", "home_bed"),
        ]);

        assert_eq!(
            schedule.active_activity(7.25),
            Some(("breakfast", "tavern"))
        );
        assert_eq!(
            schedule.active_activity(12.0),
            Some(("forge_weapons", "smithy"))
        );
        assert_eq!(
            schedule.active_activity(19.5),
            Some(("socialize", "town_square"))
        );
        // Midnight-wrapping sleep block works both before and after midnight.
        assert_eq!(schedule.active_activity(23.5), Some(("sleep", "home_bed")));
        assert_eq!(schedule.active_activity(0.0), Some(("sleep", "home_bed")));
        assert_eq!(schedule.active_activity(5.99), Some(("sleep", "home_bed")));

        // Boundary transitions: end_hour is exclusive, start_hour is inclusive.
        assert_eq!(
            schedule.active_activity(6.0),
            Some(("breakfast", "tavern"))
        );
        assert_eq!(
            schedule.active_activity(22.0),
            Some(("sleep", "home_bed"))
        );

        // Wrapped solar hours (>24, negative, 24.0) normalize cleanly.
        assert_eq!(
            schedule.active_activity(24.0),
            Some(("sleep", "home_bed"))
        );
        assert_eq!(
            schedule.active_activity(34.0), // 10:00 next day
            Some(("forge_weapons", "smithy"))
        );
        assert_eq!(
            schedule.active_activity(-1.0), // 23:00 previous day
            Some(("sleep", "home_bed"))
        );

        // Fallback activity fills gaps when schedule has unscheduled hours.
        let partial = NpcSchedule::new(vec![ScheduleBlock::new(9.0, 12.0, "patrol", "gate")])
            .with_fallback("idle", "barracks");
        assert_eq!(partial.active_activity(10.0), Some(("patrol", "gate")));
        assert_eq!(partial.active_activity(15.0), Some(("idle", "barracks")));
    }
}
