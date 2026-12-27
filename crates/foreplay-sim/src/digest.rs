//! Canonical FNV-1a 64-bit simulation hasher (`SimHasher`), world digest, and `SimSnapshot`.
//!
//! Entities are strictly sorted by [`StableSimId`] so digests are invariant to `bevy_ecs::Entity` slot allocation.

use bevy_ecs::prelude::World;
use foreplay_abilities::ModifierOp;
use foreplay_rpg::building_survival::{
    BuildGridGraph, BuildMaterial, BuildPiece, BuildPieceKind, CardinalDir, EdgeAxis, SnapSlot,
};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::building::PlacedStructure;
use crate::causal_ecs::{CausalWorldFieldResource, hash_causal_ecs_state};
use crate::clock::{SimClock, SimRng};
use crate::crafting::{CraftingJob, CraftingQueue, FuelBurner, RecipeKnowledge, StationStorage};
use crate::ids::StableSimId;
use crate::inventory::SimInventory;
use crate::modifiers::{EffectiveStats, StatModifierStack};
use crate::vitals::{
    ActiveStateEffects, ActorHealth, CausalVitalsExposure, EffectTickAges, RecoveryRngState,
    SurvivalMeters,
};

/// Canonical FNV-1a 64-bit offset basis.
pub const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Canonical FNV-1a 64-bit prime.
pub const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Deterministic 64-bit FNV-1a hasher with canonical floating-point bit normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimHasher {
    state: u64,
}

impl Default for SimHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl SimHasher {
    /// Creates a new FNV-1a hasher initialized with [`FNV1A_OFFSET_BASIS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: FNV1A_OFFSET_BASIS,
        }
    }

    /// Feeds raw bytes into the FNV-1a accumulator.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(FNV1A_PRIME);
        }
    }

    /// Feeds a single `u8`.
    pub fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    /// Feeds a `bool` as `0u8` or `1u8`.
    pub fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    /// Feeds a `u32` in little-endian byte order.
    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Feeds an `i32` in little-endian byte order.
    pub fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Feeds a `u64` in little-endian byte order.
    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Feeds an `f64` with canonical bit representation (`-0.0` normalized to `+0.0`, NaN canonicalized).
    pub fn write_f64(&mut self, v: f64) {
        let bits = if v.is_nan() {
            0x7ff8_0000_0000_0000_u64
        } else if v == 0.0 {
            0.0_f64.to_bits()
        } else {
            v.to_bits()
        };
        self.write_u64(bits);
    }

    /// Feeds an `f32` with canonical bit representation (`-0.0` normalized to `+0.0`, NaN canonicalized).
    pub fn write_f32(&mut self, v: f32) {
        let bits = if v.is_nan() {
            0x7fc0_0000_u32
        } else if v == 0.0 {
            0.0_f32.to_bits()
        } else {
            v.to_bits()
        };
        self.write_u32(bits);
    }

    /// Finalizes and returns the 64-bit FNV-1a digest.
    #[must_use]
    pub const fn finish(self) -> u64 {
        self.state
    }
}

fn hash_snap_slot(h: &mut SimHasher, slot: SnapSlot) {
    match slot {
        SnapSlot::Floor(c) => {
            h.write_u8(1);
            h.write_i32(c.x);
            h.write_i32(c.y);
            h.write_i32(c.z);
        }
        SnapSlot::Wall { x, y, z, axis } => {
            h.write_u8(2);
            h.write_i32(x);
            h.write_i32(y);
            h.write_i32(z);
            h.write_u8(match axis {
                EdgeAxis::AlongX => 0,
                EdgeAxis::AlongZ => 1,
            });
        }
        SnapSlot::CornerPillar { x, y, z } => {
            h.write_u8(3);
            h.write_i32(x);
            h.write_i32(y);
            h.write_i32(z);
        }
        SnapSlot::CenterPillar(c) => {
            h.write_u8(4);
            h.write_i32(c.x);
            h.write_i32(c.y);
            h.write_i32(c.z);
        }
        SnapSlot::Interior(c) => {
            h.write_u8(5);
            h.write_i32(c.x);
            h.write_i32(c.y);
            h.write_i32(c.z);
        }
        SnapSlot::Roof(c) => {
            h.write_u8(6);
            h.write_i32(c.x);
            h.write_i32(c.y);
            h.write_i32(c.z);
        }
    }
}

fn hash_facing(h: &mut SimHasher, dir: CardinalDir) {
    h.write_u8(match dir {
        CardinalDir::North => 0,
        CardinalDir::East => 1,
        CardinalDir::South => 2,
        CardinalDir::West => 3,
    });
}

fn hash_kind(h: &mut SimHasher, kind: BuildPieceKind) {
    h.write_u8(match kind {
        BuildPieceKind::Foundation => 0,
        BuildPieceKind::Pillar => 1,
        BuildPieceKind::Wall => 2,
        BuildPieceKind::FloorCeiling => 3,
        BuildPieceKind::Roof => 4,
        BuildPieceKind::Stairs => 5,
    });
}

fn hash_material(h: &mut SimHasher, mat: BuildMaterial) {
    h.write_u8(match mat {
        BuildMaterial::Wood => 0,
        BuildMaterial::Stone => 1,
        BuildMaterial::Metal => 2,
    });
}

fn hash_craft_job(h: &mut SimHasher, job: &CraftingJob) {
    h.write_u64(job.job_id);
    h.write_u32(job.recipe.0);
    h.write_u64(job.owner.0);
    h.write_u32(job.total_batches);
    h.write_u32(job.completed_batches);
    h.write_u32(job.ticks_remaining_in_batch);
    h.write_bool(job.deferred_debit);
    h.write_bool(job.use_station_storage);
    h.write_u32(job.reserved_per_batch.len() as u32);
    for ing in &job.reserved_per_batch {
        h.write_u32(ing.item.0);
        h.write_u32(ing.quantity);
    }
}

fn hash_inventory(h: &mut SimHasher, inv: &SimInventory) {
    h.write_u32(inv.max_slots as u32);
    h.write_f64(inv.max_weight);
    h.write_bool(inv.preserving);
    h.write_bool(inv.dynamic_sizing);
    h.write_bool(inv.is_vendor);
    h.write_u32(inv.slots.len() as u32);
    for s in &inv.slots {
        h.write_u32(s.item.0);
        h.write_u32(s.quantity);
        h.write_u32(s.age_ticks.unwrap_or(u32::MAX));
        h.write_u32(s.durability.unwrap_or(u32::MAX));
        h.write_u64(s.instance_id.unwrap_or(u64::MAX));
    }
    h.write_u32(inv.equipped.len() as u32);
    for (slot, item) in &inv.equipped {
        h.write_bytes(slot.as_str().as_bytes());
        h.write_u32(item.0);
    }
}

/// Computes the canonical FNV-1a 64-bit simulation digest across all authoritative state.
///
/// Entities are sorted by [`StableSimId`] (never raw `Entity` index).
pub fn compute_world_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(clock) = world.get_resource::<SimClock>() {
        h.write_u8(0x01);
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
    }
    if let Some(rng) = world.get_resource::<SimRng>() {
        h.write_u8(0x02);
        h.write_u64(rng.state());
    }
    if let Some(graph) = world.get_resource::<BuildGridGraph>() {
        h.write_u8(0x03);
        h.write_u32(graph.piece_count() as u32);
        for piece in graph.pieces() {
            h.write_u64(piece.id);
            hash_kind(&mut h, piece.kind);
            hash_material(&mut h, piece.material);
            hash_snap_slot(&mut h, piece.slot);
            hash_facing(&mut h, piece.facing);
            h.write_bool(piece.is_grounded);
            h.write_f64(piece.stability);
            h.write_f64(piece.hp);
            h.write_f64(piece.max_hp);
        }
    }

    // Gather entity + all component references in a single archetypal query tuple,
    // sorted strictly by StableSimId (never raw Entity index).
    #[allow(clippy::type_complexity)]
    let mut q = world.query::<(
        &StableSimId,
        Option<&SimInventory>,
        Option<&CraftingQueue>,
        Option<&StatModifierStack>,
        Option<&EffectiveStats>,
        Option<&SurvivalMeters>,
        Option<&ActiveStateEffects>,
        Option<&PlacedStructure>,
        Option<&CausalVitalsExposure>,
        Option<&FuelBurner>,
        Option<&StationStorage>,
        Option<&RecipeKnowledge>,
        Option<&EffectTickAges>,
        Option<&RecoveryRngState>,
        Option<&ActorHealth>,
    )>();
    let mut entities: Vec<_> = q.iter(world).collect();
    entities.sort_by_key(|(id, ..)| **id);

    h.write_u8(0x04);
    h.write_u32(entities.len() as u32);

    for (
        &stable_id,
        inv_opt,
        queue_opt,
        stack_opt,
        eff_opt,
        meters_opt,
        effects_opt,
        placed_opt,
        exp_opt,
        burner_opt,
        storage_opt,
        knowledge_opt,
        ages_opt,
        recovery_opt,
        actor_hp_opt,
    ) in entities
    {
        h.write_u64(stable_id.0);

        if let Some(inv) = inv_opt {
            h.write_u8(0x10);
            hash_inventory(&mut h, inv);
        }

        if let Some(queue) = queue_opt {
            h.write_u8(0x20);
            h.write_bool(queue.is_bench);
            h.write_u32(queue.station_id.map_or(u32::MAX, |s| s.0));
            h.write_u64(queue.next_job_id);
            if let Some(active) = &queue.active {
                h.write_u8(1);
                hash_craft_job(&mut h, active);
            } else {
                h.write_u8(0);
            }
            h.write_u32(queue.waiting.len() as u32);
            for job in &queue.waiting {
                hash_craft_job(&mut h, job);
            }
        }

        if let Some(stack) = stack_opt {
            h.write_u8(0x30);
            h.write_u32(stack.base_values.len() as u32);
            for &(stat, val) in &stack.base_values {
                h.write_u32(stat.0);
                h.write_f64(val);
            }
            h.write_u32(stack.modifiers.len() as u32);
            for m in &stack.modifiers {
                h.write_u64(m.source_id);
                h.write_u32(m.stat.0);
                h.write_u8(match m.op {
                    ModifierOp::Add => 0,
                    ModifierOp::Multiply => 1,
                    ModifierOp::Override => 2,
                });
                h.write_f64(m.magnitude);
            }
        }

        if let Some(eff) = eff_opt {
            h.write_u8(0x31);
            h.write_u32(eff.values.len() as u32);
            for &(stat, val) in &eff.values {
                h.write_u32(stat.0);
                h.write_f64(val);
            }
        }

        if let Some(meters) = meters_opt {
            h.write_u8(0x40);
            h.write_u64(meters.disabled_mask);
            h.write_u32(meters.meters.len() as u32);
            for m in &meters.meters {
                h.write_u32(m.id.0);
                h.write_f64(m.value);
                h.write_bool(m.was_below_low);
                h.write_bool(m.was_above_high);
            }
        }

        if let Some(effects) = effects_opt {
            h.write_u8(0x41);
            h.write_u32(effects.active.len() as u32);
            for e in &effects.active {
                h.write_u32(e.effect.0);
                h.write_u32(e.remaining_ticks);
                h.write_u32(e.ticks_until_pulse.unwrap_or(u32::MAX));
            }
        }

        if let Some(placed) = placed_opt {
            h.write_u8(0x50);
            h.write_u64(placed.piece_id);
            h.write_u32(placed.blueprint.0);
            hash_kind(&mut h, placed.kind);
            hash_material(&mut h, placed.material);
            hash_snap_slot(&mut h, placed.slot);
            hash_facing(&mut h, placed.facing);
        }

        if let Some(exp) = exp_opt {
            h.write_u8(0x51);
            h.write_f32(exp.last_cell_temp_c);
            h.write_f32(exp.last_effective_temp_c);
            h.write_f32(exp.last_wetness);
            h.write_f32(exp.last_water_depth_m);
            h.write_f32(exp.last_emissive_intensity);
            h.write_bool(exp.hypothermia_active);
            h.write_bool(exp.heatstroke_active);
            h.write_bool(exp.wet_chill_active);
            h.write_bool(exp.burn_active);
            h.write_f64(exp.last_health_delta);
        }

        if let Some(burner) = burner_opt {
            h.write_u8(0x60);
            h.write_bool(burner.requires_fuel);
            h.write_bool(burner.lit);
            h.write_u32(burner.remaining_burn_ticks);
            h.write_u32(burner.fuel_durations.len() as u32);
            for &(item, ticks) in &burner.fuel_durations {
                h.write_u32(item.0);
                h.write_u32(ticks);
            }
        }

        if let Some(storage) = storage_opt {
            h.write_u8(0x61);
            hash_inventory(&mut h, &storage.0);
        }

        if let Some(knowledge) = knowledge_opt {
            h.write_u8(0x62);
            h.write_u32(knowledge.bits.len() as u32);
            for &word in &knowledge.bits {
                h.write_u64(word);
            }
        }

        if let Some(ages) = ages_opt {
            h.write_u8(0x63);
            h.write_u32(ages.ages.len() as u32);
            for &(eff, age) in &ages.ages {
                h.write_u32(eff.0);
                h.write_u64(age);
            }
        }

        if let Some(rec) = recovery_opt {
            h.write_u8(0x64);
            h.write_u64(rec.activation_count);
            h.write_u64(rec.policy_sig);
            h.write_u32(rec.override_deadline.unwrap_or(u32::MAX));
        }

        if let Some(hp) = actor_hp_opt {
            h.write_u8(0x65);
            h.write_f32(hp.current);
            h.write_f32(hp.max);
        }
    }

    hash_causal_ecs_state(world, &mut h);

    h.finish()
}

/// Serializable state of a single simulation entity sorted by [`StableSimId`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimEntitySnapshot {
    pub stable_id: StableSimId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inventory: Option<SimInventory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crafting_queue: Option<CraftingQueue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stat_modifiers: Option<StatModifierStack>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_stats: Option<EffectiveStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub survival_meters: Option<SurvivalMeters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_effects: Option<ActiveStateEffects>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placed_structure: Option<PlacedStructure>,
}

/// Canonical serializable snapshot of a [`crate::SimWorld`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimSnapshot {
    pub clock: SimClock,
    pub rng_state: u64,
    pub digest: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_field_digest: Option<u64>,
    pub build_pieces: Vec<BuildPiece>,
    pub entities: Vec<SimEntitySnapshot>,
}

impl SimSnapshot {
    /// Captures a canonical snapshot of `world`.
    pub fn capture(world: &mut World) -> Self {
        let digest = compute_world_digest(world);
        let world_field_digest = world
            .get_resource::<CausalWorldFieldResource>()
            .map(|wf| wf.0.digest_fnv1a());
        let clock = world
            .get_resource::<SimClock>()
            .copied()
            .unwrap_or_default();
        let rng_state = world.get_resource::<SimRng>().map_or(0, SimRng::state);
        let build_pieces = world
            .get_resource::<BuildGridGraph>()
            .map(|g| g.pieces().cloned().collect())
            .unwrap_or_default();

        #[allow(clippy::type_complexity)]
        let mut q = world.query::<(
            &StableSimId,
            Option<&SimInventory>,
            Option<&CraftingQueue>,
            Option<&StatModifierStack>,
            Option<&EffectiveStats>,
            Option<&SurvivalMeters>,
            Option<&ActiveStateEffects>,
            Option<&PlacedStructure>,
        )>();
        let mut rows: Vec<_> = q.iter(world).collect();
        rows.sort_by_key(|(id, ..)| **id);

        let entities = rows
            .into_iter()
            .map(
                |(
                    &stable_id,
                    inventory,
                    crafting_queue,
                    stat_modifiers,
                    effective_stats,
                    survival_meters,
                    active_effects,
                    placed_structure,
                )| SimEntitySnapshot {
                    stable_id,
                    inventory: inventory.cloned(),
                    crafting_queue: crafting_queue.cloned(),
                    stat_modifiers: stat_modifiers.cloned(),
                    effective_stats: effective_stats.cloned(),
                    survival_meters: survival_meters.cloned(),
                    active_effects: active_effects.cloned(),
                    placed_structure: placed_structure.copied(),
                },
            )
            .collect();

        Self {
            clock,
            rng_state,
            digest,
            world_field_digest,
            build_pieces,
            entities,
        }
    }

    /// Serializes the snapshot to canonical JSON (with `float_roundtrip`).
    pub fn to_json(&self) -> Result<String, SimError> {
        serde_json::to_string_pretty(self).map_err(|e| SimError::Serialization(e.to_string()))
    }

    /// Deserializes a snapshot from JSON.
    pub fn from_json(json: &str) -> Result<Self, SimError> {
        serde_json::from_str(json).map_err(|e| SimError::Serialization(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_normalizes_negative_zero_and_nan() {
        let mut a = SimHasher::new();
        a.write_f64(-0.0);
        let mut b = SimHasher::new();
        b.write_f64(0.0);
        assert_eq!(a.finish(), b.finish());

        let mut n1 = SimHasher::new();
        n1.write_f64(f64::NAN);
        let mut n2 = SimHasher::new();
        n2.write_f64(-f64::NAN);
        assert_eq!(n1.finish(), n2.finish());
    }
}
