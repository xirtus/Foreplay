// SPDX-License-Identifier: MPL-2.0
//! Headless, deterministic 120 Hz progression, ability execution, skill tree, class selection,
//! unlock registry, and character selection/preview systems (`foreplay-sim`).
//!
//! Covers the 7 Hyper Advanced progression & character systems:
//! 1. **Ability System** (`AbilityCatalog`, `AbilitySpecId`, `AbilityDelivery`, `AbilityCastStage`,
//!    cooldown ticks, `TagBitSet` gating, cost drain against `SurvivalMeters` / `AbilityResourcePool`).
//! 2. **Ability Effects** (`AbilityEffectPayload` instant stat/vital deltas, periodic/duration
//!    `foreplay_abilities::GameplayEffect` bridge, and `AbilityCueEvent` presentation cues).
//! 3. **Unlock System** (`UnlockId`, `UnlockCategory`, `UnlockPredicate`, `UnlockCatalog`,
//!    `UnlockState` dense bitset + dirty-flag evaluation).
//! 4. **RPG Skill Tree** (`SkillTreeId`, `SkillNodeId`, `SkillNodeDef`, `SkillTreeDef` with DAG cycle
//!    validation, `SkillTreeProgress` `spend_point` / atomic `respec_all`, `ExampleRpgSkillTree`).
//! 5. **Class Selection** (`ClassId`, `ClassDef`, `ClassCatalog` defaulting empty for Track H schema
//!    compliance with `register_class` for Track F/X, `SelectedClass`, `select_class` atomic swap).
//! 6. **Character Selection** (`CharacterSlotId`, `BodyProfile`, `CharacterAppearance`,
//!    `CharacterRosterEntry`, `CharacterRoster` create/delete/select/handoff-to-world).
//! 7. **Character Previewer** (`CharacterPreviewState` turntable `yaw_rad`, clamped `zoom`,
//!    `equipped_override_slots`, `preview_pose`, `dirty` flag for offscreen renderers).

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use bevy_ecs::prelude::{Component, Entity, Query, Res, ResMut, Resource, Schedule, World};
use foreplay_abilities::{AbilitySystemComponent, EffectContext, GameplayEffect, ModifierOp};
use foreplay_rpg::inventory::EquipSlot;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SimError;
use crate::clock::SimClock;
use crate::digest::SimHasher;
use crate::events::{SimEventQueue, SimOutcome};
use crate::finite_math::{finite_pos_f32, sanitize_f32, sanitize_f64};
use crate::ids::{ItemId, MeterId, StableEntityIndex, StableSimId, StatId, TagId};
use crate::inventory::{SimInventory, SimItemCatalog};
use crate::modifiers::{StatModifier, StatModifierStack};
use crate::vitals::{SurvivalMeters, SurvivalSchema};

// ============================================================================
// Interned Identifiers & Bitsets
// ============================================================================

macro_rules! define_progression_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Clone,
            Copy,
            Debug,
            Default,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Serialize,
            Deserialize,
        )]
        pub struct $name(pub u32);

        impl $name {
            /// Returns the underlying `usize` table index.
            #[must_use]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_progression_id!(AbilitySpecId, "Interned ability specification identifier.");
define_progression_id!(
    AbilityResourceId,
    "Interned ability resource pool identifier."
);
define_progression_id!(UnlockId, "Interned unlock registry entry identifier.");
define_progression_id!(SkillTreeId, "Interned skill tree identifier.");
define_progression_id!(SkillNodeId, "Interned skill tree node identifier.");
define_progression_id!(SkillId, "Interned character skill level identifier.");
define_progression_id!(FactionId, "Interned faction reputation identifier.");
define_progression_id!(ClassId, "Interned character class identifier.");
define_progression_id!(
    CharacterSlotId,
    "Interned character roster slot identifier."
);

/// Canonical `source_id` namespace tag for skill-tree-granted `StatModifier`s.
const SKILL_TREE_SOURCE_NAMESPACE: u64 = 0x534B_4C00_0000_0000;
/// Canonical `source_id` namespace tag for class-granted passive `StatModifier`s.
const CLASS_SOURCE_NAMESPACE: u64 = 0x434C_5300_0000_0000;
/// Mask isolating the lower 48 bits for deterministic source IDs.
const SOURCE_NAMESPACE_MASK: u64 = 0xFF00_0000_0000_0000;

/// Computes the deterministic [`StatModifier::source_id`] for a `(SkillTreeId, SkillNodeId)` pair.
#[must_use]
pub const fn skill_node_source_id(tree: SkillTreeId, node: SkillNodeId) -> u64 {
    SKILL_TREE_SOURCE_NAMESPACE
        | ((tree.0 as u64 & 0x00FF_FFFF) << 24)
        | (node.0 as u64 & 0x00FF_FFFF)
}

/// Returns `true` if `source_id` belongs to the skill tree modifier namespace.
#[must_use]
pub const fn is_skill_tree_source_id(source_id: u64) -> bool {
    (source_id & SOURCE_NAMESPACE_MASK) == (SKILL_TREE_SOURCE_NAMESPACE & SOURCE_NAMESPACE_MASK)
}

/// Computes the deterministic [`StatModifier::source_id`] for a [`ClassId`].
#[must_use]
pub const fn class_source_id(class_id: ClassId) -> u64 {
    CLASS_SOURCE_NAMESPACE | (class_id.0 as u64)
}

/// Compact deterministic bitset indexed by [`TagId`] for O(1) ability tag-mask gating.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagBitSet {
    words: Vec<u64>,
}

impl TagBitSet {
    /// Creates an empty tag bitset.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a bitset containing all `tags`.
    #[must_use]
    pub fn from_tags(tags: &[TagId]) -> Self {
        let mut set = Self::new();
        for &tag in tags {
            set.insert(tag);
        }
        set
    }

    /// Inserts `tag` into the bitset.
    pub fn insert(&mut self, tag: TagId) {
        let word_idx = tag.index() / 64;
        let bit_idx = tag.index() % 64;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        self.words[word_idx] |= 1u64 << bit_idx;
    }

    /// Removes `tag` from the bitset and trims trailing zero words for canonical equality/hashing.
    pub fn remove(&mut self, tag: TagId) {
        let word_idx = tag.index() / 64;
        let bit_idx = tag.index() % 64;
        if let Some(word) = self.words.get_mut(word_idx) {
            *word &= !(1u64 << bit_idx);
            self.trim_trailing_zeros();
        }
    }

    /// Clears all tags.
    pub fn clear(&mut self) {
        self.words.clear();
    }

    /// Returns `true` if `tag` is set.
    #[must_use]
    pub fn contains(&self, tag: TagId) -> bool {
        let word_idx = tag.index() / 64;
        let bit_idx = tag.index() % 64;
        self.words
            .get(word_idx)
            .is_some_and(|w| (*w & (1u64 << bit_idx)) != 0)
    }

    /// Returns `true` if `self` contains every tag present in `required`.
    #[must_use]
    pub fn contains_all(&self, required: &Self) -> bool {
        for (idx, &req_word) in required.words.iter().enumerate() {
            if req_word == 0 {
                continue;
            }
            let own_word = self.words.get(idx).copied().unwrap_or(0);
            if (own_word & req_word) != req_word {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `self` shares at least one tag with `other`.
    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        let min_len = self.words.len().min(other.words.len());
        (0..min_len).any(|i| (self.words[i] & other.words[i]) != 0)
    }

    /// Returns `true` if no tags are set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Collects all set [`TagId`]s in ascending order.
    #[must_use]
    pub fn to_tag_ids(&self) -> Vec<TagId> {
        let mut out = Vec::new();
        for (word_idx, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(TagId((word_idx * 64 + tz) as u32));
                w &= w - 1;
            }
        }
        out
    }

    /// Feeds the canonical bitset representation into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        let active_len = self
            .words
            .iter()
            .rposition(|&w| w != 0)
            .map_or(0, |last| last + 1);
        hasher.write_u32(active_len as u32);
        for &w in &self.words[..active_len] {
            hasher.write_u64(w);
        }
    }

    fn trim_trailing_zeros(&mut self) {
        while self.words.last() == Some(&0) {
            self.words.pop();
        }
    }
}

// ============================================================================
// Errors & Command/Outcome Types
// ============================================================================

/// Deterministic error type returned by progression, ability, skill tree, class, and roster operations.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProgressionError {
    #[error("unknown ability spec {0:?}")]
    UnknownAbility(AbilitySpecId),
    #[error("ability {0:?} is not granted to entity")]
    AbilityNotGranted(AbilitySpecId),
    #[error("cannot cast {0:?} while already casting {1:?}")]
    CasterBusy(AbilitySpecId, AbilitySpecId),
    #[error("ability {0:?} is on cooldown ({1} ticks remaining)")]
    AbilityOnCooldown(AbilitySpecId, u32),
    #[error("ability {0:?} missing required tags")]
    MissingRequiredTags(AbilitySpecId),
    #[error("ability {0:?} blocked by active tags")]
    BlockedByTags(AbilitySpecId),
    #[error("insufficient survival meter {meter:?}: need {needed:.2}, have {available:.2}")]
    InsufficientMeter {
        meter: MeterId,
        needed: f64,
        available: f64,
    },
    #[error("insufficient ability resource {resource:?}: need {needed:.2}, have {available:.2}")]
    InsufficientResource {
        resource: AbilityResourceId,
        needed: f64,
        available: f64,
    },
    #[error("unknown ability resource {0:?}")]
    UnknownResource(AbilityResourceId),
    #[error("invalid non-finite or negative ability amount {amount}")]
    InvalidAmount { amount: f64 },
    #[error("unknown skill tree {0:?}")]
    UnknownSkillTree(SkillTreeId),
    #[error("unknown skill node {node:?} in tree {tree:?}")]
    UnknownSkillNode {
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    #[error("duplicate skill node {node:?} in tree {tree:?}")]
    DuplicateSkillNode {
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    #[error("skill node {node:?} in tree {tree:?} has invalid max_rank 0")]
    InvalidNodeMaxRank {
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    #[error("skill node {node:?} in tree {tree:?} references missing node {referenced:?}")]
    MissingNodeReference {
        tree: SkillTreeId,
        node: SkillNodeId,
        referenced: SkillNodeId,
    },
    #[error("skill node {node:?} in tree {tree:?} cannot be mutually exclusive with itself")]
    SelfMutualExclusion {
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    #[error("cycle detected in skill tree {tree:?} involving node {node:?}")]
    SkillTreeCycle {
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    #[error("skill node {node:?} in tree {tree:?} is already at max rank {max_rank}")]
    MaxRankReached {
        tree: SkillTreeId,
        node: SkillNodeId,
        max_rank: u32,
    },
    #[error("skill node {node:?} in tree {tree:?} requires prerequisite {prerequisite:?}")]
    MissingPrerequisite {
        tree: SkillTreeId,
        node: SkillNodeId,
        prerequisite: SkillNodeId,
    },
    #[error(
        "skill node {node:?} in tree {tree:?} is mutually exclusive with invested node {conflict:?}"
    )]
    MutuallyExclusiveActive {
        tree: SkillTreeId,
        node: SkillNodeId,
        conflict: SkillNodeId,
    },
    #[error("insufficient skill points: need {needed}, have {available}")]
    InsufficientSkillPoints { needed: u32, available: u32 },
    #[error("unknown class {0:?}")]
    UnknownClass(ClassId),
    #[error("class inventory swap failed: {0}")]
    ClassInventorySwap(SimError),
    #[error("character name cannot be empty")]
    EmptyCharacterName,
    #[error("character roster full (max slots: {max_slots})")]
    CharacterRosterFull { max_slots: usize },
    #[error("unknown character slot {0:?}")]
    UnknownCharacterSlot(CharacterSlotId),
    #[error("vital meter error: {0}")]
    Vitals(#[from] SimError),
}

// ============================================================================
// 1 & 2. Ability System + Ability Effects
// ============================================================================

/// Delivery geometry / execution mode for an ability.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AbilityDelivery {
    InstantSelf,
    MeleeSweep {
        arc_deg: f32,
        range_m: f32,
    },
    Projectile {
        speed_mps: f32,
        range_m: f32,
        radius_m: f32,
    },
    Beam {
        range_m: f32,
        tick_interval_ticks: u32,
    },
    LineTrace {
        range_m: f32,
    },
    AreaOfEffect {
        radius_m: f32,
    },
}

/// Deterministic lifecycle stage of an executing ability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AbilityCastStage {
    #[default]
    Idle,
    Windup,
    Active,
    Channeled,
    Recovery,
}

/// Resource cost paid atomically on ability activation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AbilityCost {
    Meter {
        meter: MeterId,
        amount: f64,
    },
    Resource {
        resource: AbilityResourceId,
        amount: f64,
    },
}

/// Single regenerating resource slot (e.g., Mana, Focus, Rage).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbilityResourceSlot {
    pub current: f64,
    pub max: f64,
    pub regen_per_sec: f64,
}

/// Per-entity non-survival ability resource pools (Mana, Focus, Energy, etc.).
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AbilityResourcePool {
    pub slots: BTreeMap<AbilityResourceId, AbilityResourceSlot>,
}

impl AbilityResourcePool {
    /// Creates an empty resource pool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Defines or replaces a resource slot, clamping `current` into `[0.0, max]`.
    /// Rejects non-finite or negative `current`/`max`, or non-finite `regen_per_sec`.
    pub fn set_slot(&mut self, id: AbilityResourceId, current: f64, max: f64, regen_per_sec: f64) {
        if !current.is_finite()
            || current < 0.0
            || !max.is_finite()
            || max < 0.0
            || !regen_per_sec.is_finite()
        {
            return;
        }
        let clamped_max = sanitize_f64(max, 0.0);
        let clamped_current = sanitize_f64(current.clamp(0.0, clamped_max), 0.0);
        self.slots.insert(
            id,
            AbilityResourceSlot {
                current: clamped_current,
                max: clamped_max,
                regen_per_sec: sanitize_f64(regen_per_sec, 0.0),
            },
        );
    }

    /// Returns the current value of `id`.
    #[must_use]
    pub fn get(&self, id: AbilityResourceId) -> Option<f64> {
        self.slots.get(&id).map(|s| s.current)
    }

    /// Returns `true` if `id` exists and has at least `amount`.
    #[must_use]
    pub fn has_at_least(&self, id: AbilityResourceId, amount: f64) -> bool {
        if !amount.is_finite() || amount < 0.0 {
            return false;
        }
        self.slots
            .get(&id)
            .is_some_and(|s| s.current.is_finite() && s.current + 1e-9 >= amount)
    }

    /// Applies `delta` (positive or negative finite value) clamped to `[0.0, slot.max]`.
    pub fn apply_delta(
        &mut self,
        id: AbilityResourceId,
        delta: f64,
    ) -> Result<f64, ProgressionError> {
        if !delta.is_finite() {
            return Err(ProgressionError::InvalidAmount { amount: delta });
        }
        let slot = self
            .slots
            .get_mut(&id)
            .ok_or(ProgressionError::UnknownResource(id))?;
        if !slot.current.is_finite() || !slot.max.is_finite() || slot.max < 0.0 {
            return Err(ProgressionError::InvalidAmount {
                amount: if !slot.current.is_finite() {
                    slot.current
                } else {
                    slot.max
                },
            });
        }
        let sum = slot.current + delta;
        slot.current = if sum.is_infinite() {
            if sum.is_sign_positive() {
                slot.max
            } else {
                0.0
            }
        } else {
            sanitize_f64(sum.clamp(0.0, slot.max), 0.0)
        };
        Ok(slot.current)
    }

    /// Consumes non-negative finite `amount`, returning [`ProgressionError::InsufficientResource`] if lacking.
    pub fn consume(&mut self, id: AbilityResourceId, amount: f64) -> Result<f64, ProgressionError> {
        if !amount.is_finite() || amount < 0.0 {
            return Err(ProgressionError::InvalidAmount { amount });
        }
        let slot = self
            .slots
            .get_mut(&id)
            .ok_or(ProgressionError::UnknownResource(id))?;
        if !slot.current.is_finite() || !slot.max.is_finite() || slot.max < 0.0 {
            return Err(ProgressionError::InvalidAmount {
                amount: if !slot.current.is_finite() {
                    slot.current
                } else {
                    slot.max
                },
            });
        }
        if slot.current + 1e-9 < amount {
            return Err(ProgressionError::InsufficientResource {
                resource: id,
                needed: amount,
                available: slot.current,
            });
        }
        slot.current = sanitize_f64((slot.current - amount).clamp(0.0, slot.max), 0.0);
        Ok(slot.current)
    }

    /// Advances all slots by one fixed simulation tick at `hz`.
    pub fn step_regen(&mut self, hz: u32) {
        let dt = 1.0 / f64::from(hz.max(1));
        for slot in self.slots.values_mut() {
            if !slot.max.is_finite() || slot.max < 0.0 {
                slot.max = 0.0;
            }
            if !slot.current.is_finite() || slot.current < 0.0 {
                slot.current = 0.0;
            } else if slot.current > slot.max {
                slot.current = slot.max;
            }
            if !slot.regen_per_sec.is_finite() || slot.regen_per_sec == 0.0 {
                continue;
            }
            let next = slot.current + slot.regen_per_sec * dt;
            if next.is_finite() {
                slot.current = sanitize_f64(next.clamp(0.0, slot.max), 0.0);
            }
        }
    }

    /// Feeds canonical resource pool state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.slots.len() as u32);
        for (&id, slot) in &self.slots {
            hasher.write_u32(id.0);
            hasher.write_f64(slot.current);
            hasher.write_f64(slot.max);
            hasher.write_f64(slot.regen_per_sec);
        }
    }
}

/// Declarative effect payload triggered by an ability on activation or channel pulse.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AbilityEffectPayload {
    /// Instant or tagged stat modifier applied to `StatModifierStack`.
    StatDelta {
        stat: StatId,
        op: ModifierOp,
        magnitude: f64,
        source_id: u64,
    },
    /// Direct vital meter delta applied to `SurvivalMeters`.
    MeterDelta { meter: MeterId, delta: f64 },
    /// Direct resource pool delta applied to `AbilityResourcePool`.
    ResourceDelta {
        resource: AbilityResourceId,
        delta: f64,
    },
    /// Instant, periodic, or duration `GameplayEffect` bridged into `foreplay_abilities::AbilitySystemComponent`.
    GameplayEffect {
        effect: GameplayEffect,
        source_id: Option<String>,
    },
}

/// Declarative presentation cue attached to an ability cast stage.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AbilityCueSpec {
    Vfx {
        cue_id: u32,
        attach_socket: Option<u32>,
    },
    Audio {
        cue_id: u32,
    },
    Montage {
        montage_id: u32,
        play_rate: f32,
    },
}

/// Presentation cue event emitted deterministically into `SimEventQueue<AbilityCueEvent>`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AbilityCueEvent {
    Vfx {
        entity: StableSimId,
        ability: AbilitySpecId,
        stage: AbilityCastStage,
        cue_id: u32,
        attach_socket: Option<u32>,
    },
    Audio {
        entity: StableSimId,
        ability: AbilitySpecId,
        stage: AbilityCastStage,
        cue_id: u32,
    },
    Montage {
        entity: StableSimId,
        ability: AbilitySpecId,
        stage: AbilityCastStage,
        montage_id: u32,
        play_rate: f32,
    },
}

impl AbilityCueSpec {
    fn into_event(
        self,
        entity: StableSimId,
        ability: AbilitySpecId,
        stage: AbilityCastStage,
    ) -> AbilityCueEvent {
        match self {
            Self::Vfx {
                cue_id,
                attach_socket,
            } => AbilityCueEvent::Vfx {
                entity,
                ability,
                stage,
                cue_id,
                attach_socket,
            },
            Self::Audio { cue_id } => AbilityCueEvent::Audio {
                entity,
                ability,
                stage,
                cue_id,
            },
            Self::Montage {
                montage_id,
                play_rate,
            } => AbilityCueEvent::Montage {
                entity,
                ability,
                stage,
                montage_id,
                play_rate: sanitize_f32(play_rate, 1.0),
            },
        }
    }
}

/// Static specification of an ability stored in [`AbilityCatalog`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbilitySpec {
    pub id: AbilitySpecId,
    pub name_key: String,
    pub delivery: AbilityDelivery,
    pub windup_ticks: u32,
    pub active_ticks: u32,
    pub channel_ticks: u32,
    pub recovery_ticks: u32,
    pub cooldown_ticks: u32,
    pub required_tags: TagBitSet,
    pub blocked_tags: TagBitSet,
    pub costs: Vec<AbilityCost>,
    pub on_windup_cues: Vec<AbilityCueSpec>,
    pub on_active_cues: Vec<AbilityCueSpec>,
    pub on_channel_cues: Vec<AbilityCueSpec>,
    pub on_recovery_cues: Vec<AbilityCueSpec>,
    pub effects: Vec<AbilityEffectPayload>,
    pub channel_pulse_interval_ticks: Option<u32>,
    pub channel_pulse_effects: Vec<AbilityEffectPayload>,
}

/// O(1) array-backed ability catalog indexed by [`AbilitySpecId`].
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AbilityCatalog {
    specs: Vec<Option<AbilitySpec>>,
}

impl AbilityCatalog {
    /// Creates an empty ability catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an ability specification at `spec.id`.
    pub fn register(&mut self, spec: AbilitySpec) {
        let idx = spec.id.index();
        if idx >= self.specs.len() {
            self.specs.resize(idx + 1, None);
        }
        self.specs[idx] = Some(spec);
    }

    /// Looks up an ability specification in O(1).
    #[must_use]
    pub fn get(&self, id: AbilitySpecId) -> Option<&AbilitySpec> {
        self.specs.get(id.index()).and_then(Option::as_ref)
    }

    /// Iterates over all registered ability specifications in ascending ID order.
    pub fn iter(&self) -> impl Iterator<Item = &AbilitySpec> {
        self.specs.iter().filter_map(Option::as_ref)
    }

    /// Returns the count of registered ability specifications.
    #[must_use]
    pub fn len(&self) -> usize {
        self.iter().count()
    }

    /// Returns `true` if no abilities are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Provenance tracking why an ability was granted so revoking one source never strips another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AbilityGrantSource {
    Base,
    Class(ClassId),
    SkillNode(SkillTreeId, SkillNodeId),
    Unlock(UnlockId),
}

/// Runtime state of a currently casting ability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveAbilityCast {
    pub ability: AbilitySpecId,
    pub stage: AbilityCastStage,
    pub stage_ticks_remaining: u32,
    pub total_elapsed_ticks: u32,
    pub effects_applied: bool,
    pub target: Option<StableSimId>,
    pub channel_pulse_accum: u32,
}

/// Per-entity ability grants, cooldowns, active cast state, and tag mask.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AbilityCasterState {
    pub granted: BTreeMap<AbilitySpecId, Vec<AbilityGrantSource>>,
    pub cooldowns: BTreeMap<AbilitySpecId, u32>,
    pub active_tags: TagBitSet,
    pub active_cast: Option<ActiveAbilityCast>,
}

impl AbilityCasterState {
    /// Creates an empty caster state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Grants `ability` under `source` (idempotent per source).
    pub fn grant(&mut self, ability: AbilitySpecId, source: AbilityGrantSource) {
        let sources = self.granted.entry(ability).or_default();
        if !sources.contains(&source) {
            sources.push(source);
            sources.sort();
        }
    }

    /// Revokes a specific `source` from all abilities, returning abilities that became completely ungranted.
    pub fn revoke_source(&mut self, source: &AbilityGrantSource) -> Vec<AbilitySpecId> {
        let mut fully_revoked = Vec::new();
        self.granted.retain(|&ability_id, sources| {
            sources.retain(|s| s != source);
            if sources.is_empty() {
                fully_revoked.push(ability_id);
                false
            } else {
                true
            }
        });
        if let Some(active) = self.active_cast
            && fully_revoked.contains(&active.ability)
        {
            self.active_cast = None;
        }
        fully_revoked
    }

    /// Returns `true` if `ability` has at least one active grant source.
    #[must_use]
    pub fn is_granted(&self, ability: AbilitySpecId) -> bool {
        self.granted
            .get(&ability)
            .is_some_and(|sources| !sources.is_empty())
    }

    /// Returns remaining cooldown ticks for `ability` (`0` if ready).
    #[must_use]
    pub fn cooldown_remaining(&self, ability: AbilitySpecId) -> u32 {
        self.cooldowns.get(&ability).copied().unwrap_or(0)
    }

    /// Returns the current [`AbilityCastStage`] (`Idle` when not casting).
    #[must_use]
    pub fn current_stage(&self) -> AbilityCastStage {
        self.active_cast
            .map_or(AbilityCastStage::Idle, |cast| cast.stage)
    }

    /// Feeds canonical caster state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.granted.len() as u32);
        for (&ability, sources) in &self.granted {
            hasher.write_u32(ability.0);
            hasher.write_u32(sources.len() as u32);
            for src in sources {
                match src {
                    AbilityGrantSource::Base => hasher.write_u8(0),
                    AbilityGrantSource::Class(c) => {
                        hasher.write_u8(1);
                        hasher.write_u32(c.0);
                    }
                    AbilityGrantSource::SkillNode(t, n) => {
                        hasher.write_u8(2);
                        hasher.write_u32(t.0);
                        hasher.write_u32(n.0);
                    }
                    AbilityGrantSource::Unlock(u) => {
                        hasher.write_u8(3);
                        hasher.write_u32(u.0);
                    }
                }
            }
        }
        hasher.write_u32(self.cooldowns.len() as u32);
        for (&ability, &rem) in &self.cooldowns {
            hasher.write_u32(ability.0);
            hasher.write_u32(rem);
        }
        self.active_tags.hash_into(hasher);
        match self.active_cast {
            None => hasher.write_bool(false),
            Some(c) => {
                hasher.write_bool(true);
                hasher.write_u32(c.ability.0);
                hasher.write_u8(match c.stage {
                    AbilityCastStage::Idle => 0,
                    AbilityCastStage::Windup => 1,
                    AbilityCastStage::Active => 2,
                    AbilityCastStage::Channeled => 3,
                    AbilityCastStage::Recovery => 4,
                });
                hasher.write_u32(c.stage_ticks_remaining);
                hasher.write_u32(c.total_elapsed_ticks);
                hasher.write_bool(c.effects_applied);
                match c.target {
                    None => hasher.write_bool(false),
                    Some(t) => {
                        hasher.write_bool(true);
                        hasher.write_u64(t.0);
                    }
                }
                hasher.write_u32(c.channel_pulse_accum);
            }
        }
    }
}

/// Target components bundled for applying [`AbilityEffectPayload`]s and draining costs.
pub struct AbilityEffectTargets<'a> {
    pub entity_id: StableSimId,
    pub meters: Option<&'a mut SurvivalMeters>,
    pub survival_schema: Option<&'a SurvivalSchema>,
    pub resources: Option<&'a mut AbilityResourcePool>,
    pub stats: Option<&'a mut StatModifierStack>,
    pub asc: Option<&'a mut AbilitySystemComponent>,
    pub outcomes: &'a mut SimEventQueue<SimOutcome>,
}

impl std::fmt::Debug for AbilityEffectTargets<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AbilityEffectTargets")
            .field("entity_id", &self.entity_id)
            .field("has_meters", &self.meters.is_some())
            .field("has_resources", &self.resources.is_some())
            .field("has_stats", &self.stats.is_some())
            .field("has_asc", &self.asc.is_some())
            .finish()
    }
}

fn validate_costs(
    costs: &[AbilityCost],
    meters: Option<&SurvivalMeters>,
    survival_schema: Option<&SurvivalSchema>,
    resources: Option<&AbilityResourcePool>,
) -> Result<(), ProgressionError> {
    let mut meter_totals: BTreeMap<MeterId, f64> = BTreeMap::new();
    let mut resource_totals: BTreeMap<AbilityResourceId, f64> = BTreeMap::new();

    for cost in costs {
        match *cost {
            AbilityCost::Meter { meter, amount } => {
                if !amount.is_finite() || amount < 0.0 {
                    return Err(ProgressionError::InvalidAmount { amount });
                }
                let entry = meter_totals.entry(meter).or_insert(0.0);
                let sum = *entry + amount;
                if !sum.is_finite() {
                    return Err(ProgressionError::InvalidAmount { amount: sum });
                }
                *entry = sum;
            }
            AbilityCost::Resource { resource, amount } => {
                if !amount.is_finite() || amount < 0.0 {
                    return Err(ProgressionError::InvalidAmount { amount });
                }
                let entry = resource_totals.entry(resource).or_insert(0.0);
                let sum = *entry + amount;
                if !sum.is_finite() {
                    return Err(ProgressionError::InvalidAmount { amount: sum });
                }
                *entry = sum;
            }
        }
    }

    for (meter, needed) in meter_totals {
        let available = meters.and_then(|m| m.get(meter)).unwrap_or(0.0);
        if !available.is_finite() {
            return Err(ProgressionError::InvalidAmount { amount: available });
        }
        if available + 1e-9 < needed {
            return Err(ProgressionError::InsufficientMeter {
                meter,
                needed,
                available,
            });
        }
        if let (Some(m), Some(schema)) = (meters, survival_schema)
            && (schema.meter(meter).is_none() || m.get(meter).is_none())
        {
            return Err(ProgressionError::Vitals(SimError::UnknownMeter(meter)));
        }
    }

    for (resource, needed) in resource_totals {
        let available = resources.and_then(|r| r.get(resource)).unwrap_or(0.0);
        if !available.is_finite() {
            return Err(ProgressionError::InvalidAmount { amount: available });
        }
        if let Some(pool) = resources {
            let Some(slot) = pool.slots.get(&resource) else {
                if needed > 0.0 {
                    return Err(ProgressionError::InsufficientResource {
                        resource,
                        needed,
                        available: 0.0,
                    });
                }
                return Err(ProgressionError::UnknownResource(resource));
            };
            if !slot.current.is_finite() || !slot.max.is_finite() || slot.max < 0.0 {
                return Err(ProgressionError::InvalidAmount {
                    amount: if !slot.current.is_finite() {
                        slot.current
                    } else {
                        slot.max
                    },
                });
            }
        }
        if available + 1e-9 < needed {
            return Err(ProgressionError::InsufficientResource {
                resource,
                needed,
                available,
            });
        }
    }

    Ok(())
}

fn validate_payloads(
    payloads: &[AbilityEffectPayload],
    targets: &AbilityEffectTargets<'_>,
) -> Result<(), ProgressionError> {
    for payload in payloads {
        match payload {
            AbilityEffectPayload::StatDelta {
                stat, magnitude, ..
            } => {
                if !magnitude.is_finite() {
                    return Err(ProgressionError::Vitals(SimError::NonFiniteStatValue {
                        stat: *stat,
                        value: *magnitude,
                    }));
                }
            }
            AbilityEffectPayload::MeterDelta { meter, delta } => {
                if !delta.is_finite() {
                    return Err(ProgressionError::Vitals(SimError::NonFiniteVitalValue {
                        value: *delta,
                    }));
                }
                if let (Some(meters), Some(schema)) =
                    (targets.meters.as_deref(), targets.survival_schema)
                    && (schema.meter(*meter).is_none() || meters.get(*meter).is_none())
                {
                    return Err(ProgressionError::Vitals(SimError::UnknownMeter(*meter)));
                }
            }
            AbilityEffectPayload::ResourceDelta { resource, delta } => {
                if !delta.is_finite() {
                    return Err(ProgressionError::InvalidAmount { amount: *delta });
                }
                if let Some(pool) = targets.resources.as_deref() {
                    let slot = pool
                        .slots
                        .get(resource)
                        .ok_or(ProgressionError::UnknownResource(*resource))?;
                    if !slot.current.is_finite() || !slot.max.is_finite() || slot.max < 0.0 {
                        return Err(ProgressionError::InvalidAmount {
                            amount: if !slot.current.is_finite() {
                                slot.current
                            } else {
                                slot.max
                            },
                        });
                    }
                }
            }
            AbilityEffectPayload::GameplayEffect { .. } => {}
        }
    }
    Ok(())
}

fn drain_costs(
    costs: &[AbilityCost],
    targets: &mut AbilityEffectTargets<'_>,
) -> Result<(), ProgressionError> {
    for cost in costs {
        match *cost {
            AbilityCost::Meter { meter, amount } => {
                if let (Some(meters), Some(schema)) =
                    (targets.meters.as_deref_mut(), targets.survival_schema)
                {
                    meters.apply_delta(
                        targets.entity_id,
                        meter,
                        -amount,
                        schema,
                        targets.outcomes,
                    )?;
                }
            }
            AbilityCost::Resource { resource, amount } => {
                if let Some(pool) = targets.resources.as_deref_mut() {
                    pool.consume(resource, amount)?;
                }
            }
        }
    }
    Ok(())
}

fn apply_payloads(
    payloads: &[AbilityEffectPayload],
    targets: &mut AbilityEffectTargets<'_>,
) -> Result<(), ProgressionError> {
    validate_payloads(payloads, targets)?;
    for payload in payloads {
        match payload {
            AbilityEffectPayload::StatDelta {
                stat,
                op,
                magnitude,
                source_id,
            } => {
                if let Some(stack) = targets.stats.as_deref_mut() {
                    stack.add_modifier(StatModifier {
                        source_id: *source_id,
                        stat: *stat,
                        op: *op,
                        magnitude: *magnitude,
                    });
                }
            }
            AbilityEffectPayload::MeterDelta { meter, delta } => {
                if let (Some(meters), Some(schema)) =
                    (targets.meters.as_deref_mut(), targets.survival_schema)
                {
                    meters.apply_delta(
                        targets.entity_id,
                        *meter,
                        *delta,
                        schema,
                        targets.outcomes,
                    )?;
                }
            }
            AbilityEffectPayload::ResourceDelta { resource, delta } => {
                if let Some(pool) = targets.resources.as_deref_mut() {
                    pool.apply_delta(*resource, *delta)?;
                }
            }
            AbilityEffectPayload::GameplayEffect { effect, source_id } => {
                if let Some(asc) = targets.asc.as_deref_mut() {
                    let ctx = EffectContext {
                        instigator_id: Some(targets.entity_id.0),
                        causer_id: Some(targets.entity_id.0),
                        source_id: source_id.clone(),
                        ..EffectContext::default()
                    };
                    asc.apply_effect_with_context(effect.clone(), &ctx);
                }
            }
        }
    }
    Ok(())
}

fn emit_stage_cues(
    cues: &[AbilityCueSpec],
    entity: StableSimId,
    ability: AbilitySpecId,
    stage: AbilityCastStage,
    cue_queue: &mut SimEventQueue<AbilityCueEvent>,
) {
    for &cue in cues {
        cue_queue.push(cue.into_event(entity, ability, stage));
    }
}

/// Attempts to start casting `ability_id`, checking grants, busy state, cooldowns, tags, and atomic costs.
pub fn try_cast_ability(
    catalog: &AbilityCatalog,
    caster: &mut AbilityCasterState,
    ability_id: AbilitySpecId,
    target: Option<StableSimId>,
    targets: &mut AbilityEffectTargets<'_>,
    cue_queue: &mut SimEventQueue<AbilityCueEvent>,
) -> Result<AbilityCastStage, ProgressionError> {
    let spec = catalog
        .get(ability_id)
        .ok_or(ProgressionError::UnknownAbility(ability_id))?;

    if !caster.is_granted(ability_id) {
        return Err(ProgressionError::AbilityNotGranted(ability_id));
    }
    if let Some(active) = caster.active_cast {
        return Err(ProgressionError::CasterBusy(ability_id, active.ability));
    }
    let rem_cd = caster.cooldown_remaining(ability_id);
    if rem_cd > 0 {
        return Err(ProgressionError::AbilityOnCooldown(ability_id, rem_cd));
    }
    if !caster.active_tags.contains_all(&spec.required_tags) {
        return Err(ProgressionError::MissingRequiredTags(ability_id));
    }
    if caster.active_tags.intersects(&spec.blocked_tags) {
        return Err(ProgressionError::BlockedByTags(ability_id));
    }

    // Atomic cost and payload target pre-checks before mutating cooldowns, meters, resources, or cues.
    validate_costs(
        &spec.costs,
        targets.meters.as_deref(),
        targets.survival_schema,
        targets.resources.as_deref(),
    )?;
    validate_payloads(&spec.effects, targets)?;
    drain_costs(&spec.costs, targets)?;

    if spec.cooldown_ticks > 0 {
        caster.cooldowns.insert(ability_id, spec.cooldown_ticks);
    }

    // Select first non-zero stage.
    if spec.windup_ticks > 0 {
        emit_stage_cues(
            &spec.on_windup_cues,
            targets.entity_id,
            ability_id,
            AbilityCastStage::Windup,
            cue_queue,
        );
        caster.active_cast = Some(ActiveAbilityCast {
            ability: ability_id,
            stage: AbilityCastStage::Windup,
            stage_ticks_remaining: spec.windup_ticks,
            total_elapsed_ticks: 0,
            effects_applied: false,
            target,
            channel_pulse_accum: 0,
        });
        return Ok(AbilityCastStage::Windup);
    }

    if spec.active_ticks > 0 {
        emit_stage_cues(
            &spec.on_active_cues,
            targets.entity_id,
            ability_id,
            AbilityCastStage::Active,
            cue_queue,
        );
        apply_payloads(&spec.effects, targets)?;
        caster.active_cast = Some(ActiveAbilityCast {
            ability: ability_id,
            stage: AbilityCastStage::Active,
            stage_ticks_remaining: spec.active_ticks,
            total_elapsed_ticks: 0,
            effects_applied: true,
            target,
            channel_pulse_accum: 0,
        });
        return Ok(AbilityCastStage::Active);
    }

    if spec.channel_ticks > 0 {
        emit_stage_cues(
            &spec.on_channel_cues,
            targets.entity_id,
            ability_id,
            AbilityCastStage::Channeled,
            cue_queue,
        );
        apply_payloads(&spec.effects, targets)?;
        caster.active_cast = Some(ActiveAbilityCast {
            ability: ability_id,
            stage: AbilityCastStage::Channeled,
            stage_ticks_remaining: spec.channel_ticks,
            total_elapsed_ticks: 0,
            effects_applied: true,
            target,
            channel_pulse_accum: 0,
        });
        return Ok(AbilityCastStage::Channeled);
    }

    if spec.recovery_ticks > 0 {
        emit_stage_cues(
            &spec.on_active_cues,
            targets.entity_id,
            ability_id,
            AbilityCastStage::Active,
            cue_queue,
        );
        apply_payloads(&spec.effects, targets)?;
        emit_stage_cues(
            &spec.on_recovery_cues,
            targets.entity_id,
            ability_id,
            AbilityCastStage::Recovery,
            cue_queue,
        );
        caster.active_cast = Some(ActiveAbilityCast {
            ability: ability_id,
            stage: AbilityCastStage::Recovery,
            stage_ticks_remaining: spec.recovery_ticks,
            total_elapsed_ticks: 0,
            effects_applied: true,
            target,
            channel_pulse_accum: 0,
        });
        return Ok(AbilityCastStage::Recovery);
    }

    // Zero-tick instant ability: emit active cues & apply effects immediately, staying Idle.
    emit_stage_cues(
        &spec.on_active_cues,
        targets.entity_id,
        ability_id,
        AbilityCastStage::Active,
        cue_queue,
    );
    apply_payloads(&spec.effects, targets)?;
    Ok(AbilityCastStage::Idle)
}

/// Advances a single entity's cooldowns, resource regen, active cast stage machine, and `AbilitySystemComponent`.
pub fn step_entity_abilities(
    catalog: &AbilityCatalog,
    hz: u32,
    caster: &mut AbilityCasterState,
    targets: &mut AbilityEffectTargets<'_>,
    cue_queue: &mut SimEventQueue<AbilityCueEvent>,
) -> Result<(), ProgressionError> {
    // 1. Tick cooldowns.
    caster.cooldowns.retain(|_, rem| {
        if *rem > 0 {
            *rem -= 1;
        }
        *rem > 0
    });

    // 2. Tick resource regeneration.
    if let Some(pool) = targets.resources.as_deref_mut() {
        pool.step_regen(hz);
    }

    // 3. Tick GAS active effects & periodic triggers if present.
    if let Some(asc) = targets.asc.as_deref_mut() {
        asc.step_tick();
    }

    // 4. Advance active cast stage machine.
    let Some(mut cast) = caster.active_cast else {
        return Ok(());
    };
    let Some(spec) = catalog.get(cast.ability) else {
        caster.active_cast = None;
        return Ok(());
    };

    cast.total_elapsed_ticks = cast.total_elapsed_ticks.saturating_add(1);
    cast.stage_ticks_remaining = cast.stage_ticks_remaining.saturating_sub(1);

    if cast.stage == AbilityCastStage::Channeled
        && let Some(interval) = spec.channel_pulse_interval_ticks
        && interval > 0
    {
        cast.channel_pulse_accum += 1;
        if cast.channel_pulse_accum >= interval {
            cast.channel_pulse_accum = 0;
            apply_payloads(&spec.channel_pulse_effects, targets)?;
        }
    }

    if cast.stage_ticks_remaining == 0 {
        // Transition to next non-zero stage in Windup -> Active -> Channeled -> Recovery -> Idle.
        let next_stage = match cast.stage {
            AbilityCastStage::Idle => AbilityCastStage::Idle,
            AbilityCastStage::Windup => {
                if spec.active_ticks > 0 {
                    AbilityCastStage::Active
                } else if spec.channel_ticks > 0 {
                    AbilityCastStage::Channeled
                } else if spec.recovery_ticks > 0 {
                    AbilityCastStage::Recovery
                } else {
                    AbilityCastStage::Idle
                }
            }
            AbilityCastStage::Active => {
                if spec.channel_ticks > 0 {
                    AbilityCastStage::Channeled
                } else if spec.recovery_ticks > 0 {
                    AbilityCastStage::Recovery
                } else {
                    AbilityCastStage::Idle
                }
            }
            AbilityCastStage::Channeled => {
                if spec.recovery_ticks > 0 {
                    AbilityCastStage::Recovery
                } else {
                    AbilityCastStage::Idle
                }
            }
            AbilityCastStage::Recovery => AbilityCastStage::Idle,
        };

        match next_stage {
            AbilityCastStage::Active => {
                cast.stage = AbilityCastStage::Active;
                cast.stage_ticks_remaining = spec.active_ticks;
                emit_stage_cues(
                    &spec.on_active_cues,
                    targets.entity_id,
                    spec.id,
                    AbilityCastStage::Active,
                    cue_queue,
                );
                if !cast.effects_applied {
                    apply_payloads(&spec.effects, targets)?;
                    cast.effects_applied = true;
                }
                caster.active_cast = Some(cast);
            }
            AbilityCastStage::Channeled => {
                cast.stage = AbilityCastStage::Channeled;
                cast.stage_ticks_remaining = spec.channel_ticks;
                cast.channel_pulse_accum = 0;
                emit_stage_cues(
                    &spec.on_channel_cues,
                    targets.entity_id,
                    spec.id,
                    AbilityCastStage::Channeled,
                    cue_queue,
                );
                if !cast.effects_applied {
                    apply_payloads(&spec.effects, targets)?;
                    cast.effects_applied = true;
                }
                caster.active_cast = Some(cast);
            }
            AbilityCastStage::Recovery => {
                if !cast.effects_applied {
                    emit_stage_cues(
                        &spec.on_active_cues,
                        targets.entity_id,
                        spec.id,
                        AbilityCastStage::Active,
                        cue_queue,
                    );
                    apply_payloads(&spec.effects, targets)?;
                    cast.effects_applied = true;
                }
                cast.stage = AbilityCastStage::Recovery;
                cast.stage_ticks_remaining = spec.recovery_ticks;
                emit_stage_cues(
                    &spec.on_recovery_cues,
                    targets.entity_id,
                    spec.id,
                    AbilityCastStage::Recovery,
                    cue_queue,
                );
                caster.active_cast = Some(cast);
            }
            AbilityCastStage::Idle | AbilityCastStage::Windup => {
                if !cast.effects_applied {
                    emit_stage_cues(
                        &spec.on_active_cues,
                        targets.entity_id,
                        spec.id,
                        AbilityCastStage::Active,
                        cue_queue,
                    );
                    apply_payloads(&spec.effects, targets)?;
                }
                caster.active_cast = None;
            }
        }
    } else {
        caster.active_cast = Some(cast);
    }

    Ok(())
}

type AbilityStepQueryItem<'a> = (
    &'a StableSimId,
    &'a mut AbilityCasterState,
    Option<&'a mut SurvivalMeters>,
    Option<&'a mut AbilityResourcePool>,
    Option<&'a mut StatModifierStack>,
    Option<&'a mut AbilitySystemComponent>,
);

/// Bevy `0.20` ECS system advancing all [`AbilityCasterState`] entities at `SimClock.hz`.
#[allow(clippy::too_many_arguments)]
pub fn step_abilities_system(
    catalog: Res<AbilityCatalog>,
    clock: Res<SimClock>,
    schema: Option<Res<SurvivalSchema>>,
    mut cue_queue: ResMut<SimEventQueue<AbilityCueEvent>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut query: Query<AbilityStepQueryItem<'_>>,
) {
    let schema_ref = schema.as_deref();
    let mut items: Vec<_> = query.iter_mut().collect();
    items.sort_by_key(|(id, ..)| **id);
    for (&entity_id, mut caster, mut meters, mut resources, mut stats, mut asc) in items {
        let mut targets = AbilityEffectTargets {
            entity_id,
            meters: meters.as_deref_mut(),
            survival_schema: schema_ref,
            resources: resources.as_deref_mut(),
            stats: stats.as_deref_mut(),
            asc: asc.as_deref_mut(),
            outcomes: &mut outcomes,
        };
        let _ = step_entity_abilities(
            &catalog,
            clock.hz,
            &mut caster,
            &mut targets,
            &mut cue_queue,
        );
    }
}

// ============================================================================
// 3. Unlock System
// ============================================================================

/// Classification of an unlockable content entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UnlockCategory {
    Recipe,
    Buildable,
    Ability,
    Region,
    Class,
    Codex,
}

/// Composable declarative predicate guarding an [`UnlockDef`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnlockPredicate {
    Always,
    All(Vec<UnlockPredicate>),
    Any(Vec<UnlockPredicate>),
    MinLevel {
        skill: SkillId,
        level: u32,
    },
    HasUnlock(UnlockId),
    HasNode {
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    MinReputation {
        faction: FactionId,
        score: i32,
    },
}

/// Read-only context supplied when evaluating [`UnlockPredicate`]s.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlockEvalContext {
    pub skill_levels: BTreeMap<SkillId, u32>,
    pub faction_reputations: BTreeMap<FactionId, i32>,
    pub node_ranks: BTreeMap<(SkillTreeId, SkillNodeId), u32>,
}

impl UnlockEvalContext {
    /// Creates an empty evaluation context.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Populates `node_ranks` from a live [`SkillTreeProgress`] component.
    pub fn sync_from_skill_progress(&mut self, progress: &SkillTreeProgress) {
        self.node_ranks = progress.node_ranks.clone();
    }
}

impl UnlockPredicate {
    /// Evaluates this predicate deterministically against `state` and `ctx`.
    #[must_use]
    pub fn evaluate(&self, state: &UnlockState, ctx: &UnlockEvalContext) -> bool {
        match self {
            Self::Always => true,
            Self::All(preds) => preds.iter().all(|p| p.evaluate(state, ctx)),
            Self::Any(preds) => preds.iter().any(|p| p.evaluate(state, ctx)),
            Self::MinLevel { skill, level } => {
                ctx.skill_levels.get(skill).copied().unwrap_or(0) >= *level
            }
            Self::HasUnlock(id) => state.is_unlocked(*id),
            Self::HasNode { tree, node } => {
                ctx.node_ranks.get(&(*tree, *node)).copied().unwrap_or(0) >= 1
            }
            Self::MinReputation { faction, score } => {
                ctx.faction_reputations.get(faction).copied().unwrap_or(0) >= *score
            }
        }
    }
}

/// Static definition of an unlockable entry in [`UnlockCatalog`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlockDef {
    pub id: UnlockId,
    pub category: UnlockCategory,
    pub name_key: String,
    pub predicate: UnlockPredicate,
}

/// O(1) array-backed unlock registry indexed by [`UnlockId`].
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlockCatalog {
    defs: Vec<Option<UnlockDef>>,
}

impl UnlockCatalog {
    /// Creates an empty unlock catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an unlock definition at `def.id`.
    pub fn register(&mut self, def: UnlockDef) {
        let idx = def.id.index();
        if idx >= self.defs.len() {
            self.defs.resize(idx + 1, None);
        }
        self.defs[idx] = Some(def);
    }

    /// Looks up an unlock definition in O(1).
    #[must_use]
    pub fn get(&self, id: UnlockId) -> Option<&UnlockDef> {
        self.defs.get(id.index()).and_then(Option::as_ref)
    }

    /// Iterates over all registered unlock definitions in ascending [`UnlockId`] order.
    pub fn iter(&self) -> impl Iterator<Item = &UnlockDef> {
        self.defs.iter().filter_map(Option::as_ref)
    }

    /// Returns the number of registered unlock definitions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.iter().count()
    }

    /// Returns `true` if no unlock definitions are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Provenance for an explicitly granted unlock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UnlockGrantSource {
    Predicate,
    Manual,
    SkillNode(SkillTreeId, SkillNodeId),
}

/// Event emitted when an entity acquires a new unlock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlockGrantedEvent {
    pub entity: StableSimId,
    pub unlock: UnlockId,
    pub category: UnlockCategory,
}

/// Per-entity dense-bitset unlock tracker with dirty check and provenance-safe grant/revoke.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlockState {
    bits: Vec<u64>,
    dirty: bool,
    grant_sources: BTreeMap<UnlockId, Vec<UnlockGrantSource>>,
}

impl UnlockState {
    /// Creates an empty unlock state (marked dirty so initial `Always` predicates evaluate).
    #[must_use]
    pub fn new() -> Self {
        Self {
            bits: Vec::new(),
            dirty: true,
            grant_sources: BTreeMap::new(),
        }
    }

    /// Marks this unlock state dirty for re-evaluation.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Returns `true` if re-evaluation is pending.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns `true` if `id` is currently unlocked in O(1).
    #[must_use]
    pub fn is_unlocked(&self, id: UnlockId) -> bool {
        let word_idx = id.index() / 64;
        let bit_idx = id.index() % 64;
        self.bits
            .get(word_idx)
            .is_some_and(|w| (*w & (1u64 << bit_idx)) != 0)
    }

    /// Grants `id` under `source`, updating the dense bitset.
    pub fn grant_with_source(&mut self, id: UnlockId, source: UnlockGrantSource) -> bool {
        let was_unlocked = self.is_unlocked(id);
        self.set_bit(id);
        let sources = self.grant_sources.entry(id).or_default();
        if !sources.contains(&source) {
            sources.push(source);
            sources.sort();
        }
        !was_unlocked
    }

    /// Manually grants `id`.
    pub fn grant_manual(&mut self, id: UnlockId) -> bool {
        self.grant_with_source(id, UnlockGrantSource::Manual)
    }

    /// Revokes `source` from all unlocks; clears the bit for any unlock with no remaining sources.
    pub fn revoke_source(&mut self, source: &UnlockGrantSource) -> Vec<UnlockId> {
        let mut revoked = Vec::new();
        self.grant_sources.retain(|&unlock_id, sources| {
            sources.retain(|s| s != source);
            if sources.is_empty() {
                revoked.push(unlock_id);
                false
            } else {
                true
            }
        });
        for &id in &revoked {
            self.clear_bit(id);
        }
        if !revoked.is_empty() {
            self.dirty = true;
        }
        revoked
    }

    /// Returns all currently unlocked [`UnlockId`]s in ascending order.
    #[must_use]
    pub fn unlocked_ids(&self) -> Vec<UnlockId> {
        let mut out = Vec::new();
        for (word_idx, &word) in self.bits.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(UnlockId((word_idx * 64 + tz) as u32));
                w &= w - 1;
            }
        }
        out
    }

    /// Evaluates all predicates in `catalog` (resolving transitive `HasUnlock` chains deterministically)
    /// and clears `dirty`. Returns newly unlocked [`UnlockId`]s in ascending order.
    pub fn evaluate_unlocks(
        &mut self,
        catalog: &UnlockCatalog,
        ctx: &UnlockEvalContext,
    ) -> Vec<UnlockId> {
        let mut newly_unlocked = Vec::new();
        let max_passes = catalog.len().saturating_add(1);
        for _ in 0..max_passes {
            let mut changed_in_pass = false;
            for def in catalog.iter() {
                if !self.is_unlocked(def.id) && def.predicate.evaluate(self, ctx) {
                    self.grant_with_source(def.id, UnlockGrantSource::Predicate);
                    newly_unlocked.push(def.id);
                    changed_in_pass = true;
                }
            }
            if !changed_in_pass {
                break;
            }
        }
        newly_unlocked.sort();
        newly_unlocked.dedup();
        self.dirty = false;
        newly_unlocked
    }

    /// Feeds canonical unlock bitset and source state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        let active_len = self
            .bits
            .iter()
            .rposition(|&w| w != 0)
            .map_or(0, |last| last + 1);
        hasher.write_u32(active_len as u32);
        for &w in &self.bits[..active_len] {
            hasher.write_u64(w);
        }
        hasher.write_bool(self.dirty);
    }

    fn set_bit(&mut self, id: UnlockId) {
        let word_idx = id.index() / 64;
        let bit_idx = id.index() % 64;
        if word_idx >= self.bits.len() {
            self.bits.resize(word_idx + 1, 0);
        }
        self.bits[word_idx] |= 1u64 << bit_idx;
    }

    fn clear_bit(&mut self, id: UnlockId) {
        let word_idx = id.index() / 64;
        let bit_idx = id.index() % 64;
        if let Some(word) = self.bits.get_mut(word_idx) {
            *word &= !(1u64 << bit_idx);
            while self.bits.last() == Some(&0) {
                self.bits.pop();
            }
        }
    }
}

/// Bevy `0.20` ECS system evaluating dirty [`UnlockState`] components and emitting [`UnlockGrantedEvent`].
pub fn evaluate_unlocks_system(
    catalog: Res<UnlockCatalog>,
    mut granted_events: ResMut<SimEventQueue<UnlockGrantedEvent>>,
    mut query: Query<(
        &StableSimId,
        &mut UnlockState,
        Option<&UnlockEvalContext>,
        Option<&SkillTreeProgress>,
    )>,
) {
    let mut dirty_items: Vec<_> = query
        .iter_mut()
        .filter(|(_, unlock_state, _, _)| unlock_state.is_dirty())
        .collect();
    dirty_items.sort_by_key(|(id, ..)| **id);
    for (&entity, mut unlock_state, eval_ctx, skill_progress) in dirty_items {
        let mut ctx = eval_ctx.cloned().unwrap_or_default();
        if let Some(progress) = skill_progress {
            ctx.sync_from_skill_progress(progress);
        }
        for id in unlock_state.evaluate_unlocks(&catalog, &ctx) {
            if let Some(def) = catalog.get(id) {
                granted_events.push(UnlockGrantedEvent {
                    entity,
                    unlock: id,
                    category: def.category,
                });
            }
        }
    }
}

// ============================================================================
// 4. RPG Skill Tree System
// ============================================================================

/// Stat modifier applied per rank invested in a [`SkillNodeDef`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkillStatGrant {
    pub stat: StatId,
    pub op: ModifierOp,
    pub magnitude: f64,
}

/// Definition of a single node inside a [`SkillTreeDef`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkillNodeDef {
    pub id: SkillNodeId,
    pub name_key: String,
    pub max_rank: u32,
    pub cost_per_rank: u32,
    pub prerequisites: Vec<SkillNodeId>,
    pub mutually_exclusive: Vec<SkillNodeId>,
    pub stat_grants_per_rank: Vec<SkillStatGrant>,
    pub ability_grants: Vec<AbilitySpecId>,
    pub unlock_grants: Vec<UnlockId>,
}

/// Directed acyclic skill tree definition validated on registration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkillTreeDef {
    pub id: SkillTreeId,
    pub name_key: String,
    pub nodes: Vec<SkillNodeDef>,
}

impl SkillTreeDef {
    /// Looks up a node definition by [`SkillNodeId`].
    #[must_use]
    pub fn node(&self, id: SkillNodeId) -> Option<&SkillNodeDef> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Validates uniqueness, reference integrity, non-zero ranks, and prerequisite DAG acyclicity.
    pub fn validate(&self) -> Result<(), ProgressionError> {
        let mut by_id: BTreeMap<SkillNodeId, &SkillNodeDef> = BTreeMap::new();
        for node in &self.nodes {
            if node.max_rank == 0 {
                return Err(ProgressionError::InvalidNodeMaxRank {
                    tree: self.id,
                    node: node.id,
                });
            }
            if by_id.insert(node.id, node).is_some() {
                return Err(ProgressionError::DuplicateSkillNode {
                    tree: self.id,
                    node: node.id,
                });
            }
        }

        for node in &self.nodes {
            for &prereq in &node.prerequisites {
                if prereq == node.id {
                    return Err(ProgressionError::SkillTreeCycle {
                        tree: self.id,
                        node: node.id,
                    });
                }
                if !by_id.contains_key(&prereq) {
                    return Err(ProgressionError::MissingNodeReference {
                        tree: self.id,
                        node: node.id,
                        referenced: prereq,
                    });
                }
            }
            for &excl in &node.mutually_exclusive {
                if excl == node.id {
                    return Err(ProgressionError::SelfMutualExclusion {
                        tree: self.id,
                        node: node.id,
                    });
                }
                if !by_id.contains_key(&excl) {
                    return Err(ProgressionError::MissingNodeReference {
                        tree: self.id,
                        node: node.id,
                        referenced: excl,
                    });
                }
            }
        }

        // 3-color DFS over prerequisite edges to detect any cycle in deterministic node order.
        let mut color: BTreeMap<SkillNodeId, u8> = by_id.keys().map(|&id| (id, 0u8)).collect();
        for &node_id in by_id.keys() {
            if color.get(&node_id).copied() == Some(0) {
                dfs_check_cycle(self.id, node_id, &by_id, &mut color)?;
            }
        }

        Ok(())
    }
}

fn dfs_check_cycle(
    tree_id: SkillTreeId,
    node_id: SkillNodeId,
    by_id: &BTreeMap<SkillNodeId, &SkillNodeDef>,
    color: &mut BTreeMap<SkillNodeId, u8>,
) -> Result<(), ProgressionError> {
    color.insert(node_id, 1);
    if let Some(node) = by_id.get(&node_id) {
        for &prereq in &node.prerequisites {
            match color.get(&prereq).copied().unwrap_or(0) {
                1 => {
                    return Err(ProgressionError::SkillTreeCycle {
                        tree: tree_id,
                        node: prereq,
                    });
                }
                0 => dfs_check_cycle(tree_id, prereq, by_id, color)?,
                _ => {}
            }
        }
    }
    color.insert(node_id, 2);
    Ok(())
}

/// Catalog of DAG-validated [`SkillTreeDef`]s.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SkillTreeCatalog {
    trees: BTreeMap<SkillTreeId, SkillTreeDef>,
}

impl SkillTreeCatalog {
    /// Creates an empty skill tree catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates `tree` for DAG acyclicity & referential integrity and registers it.
    pub fn register(&mut self, tree: SkillTreeDef) -> Result<(), ProgressionError> {
        tree.validate()?;
        self.trees.insert(tree.id, tree);
        Ok(())
    }

    /// Looks up a skill tree by ID.
    #[must_use]
    pub fn get(&self, id: SkillTreeId) -> Option<&SkillTreeDef> {
        self.trees.get(&id)
    }

    /// Iterates over all registered trees in ascending [`SkillTreeId`] order.
    pub fn iter(&self) -> impl Iterator<Item = &SkillTreeDef> {
        self.trees.values()
    }
}

/// Per-entity skill point wallet and invested node ranks.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillTreeProgress {
    pub active_tree: Option<SkillTreeId>,
    pub available_points: u32,
    pub spent_points: u32,
    pub node_ranks: BTreeMap<(SkillTreeId, SkillNodeId), u32>,
}

impl SkillTreeProgress {
    /// Creates a new skill tree progress component with `available_points`.
    #[must_use]
    pub fn new(available_points: u32) -> Self {
        Self {
            active_tree: None,
            available_points,
            spent_points: 0,
            node_ranks: BTreeMap::new(),
        }
    }

    /// Returns the invested rank for `(tree, node)`.
    #[must_use]
    pub fn rank(&self, tree: SkillTreeId, node: SkillNodeId) -> u32 {
        self.node_ranks.get(&(tree, node)).copied().unwrap_or(0)
    }

    /// Grants additional unspent skill points.
    pub fn add_points(&mut self, points: u32) {
        self.available_points = self.available_points.saturating_add(points);
    }

    /// Spends points on `node_id` inside `tree`, validating rank cap, prerequisites,
    /// mutual exclusions, and point budget, then applying stat/ability/unlock grants.
    pub fn spend_point(
        &mut self,
        tree: &SkillTreeDef,
        node_id: SkillNodeId,
        stats: Option<&mut StatModifierStack>,
        abilities: Option<&mut AbilityCasterState>,
        unlocks: Option<&mut UnlockState>,
    ) -> Result<u32, ProgressionError> {
        let node = tree
            .node(node_id)
            .ok_or(ProgressionError::UnknownSkillNode {
                tree: tree.id,
                node: node_id,
            })?;

        let current_rank = self.rank(tree.id, node_id);
        if current_rank >= node.max_rank {
            return Err(ProgressionError::MaxRankReached {
                tree: tree.id,
                node: node_id,
                max_rank: node.max_rank,
            });
        }

        if self.available_points < node.cost_per_rank {
            return Err(ProgressionError::InsufficientSkillPoints {
                needed: node.cost_per_rank,
                available: self.available_points,
            });
        }

        for &prereq in &node.prerequisites {
            if self.rank(tree.id, prereq) == 0 {
                return Err(ProgressionError::MissingPrerequisite {
                    tree: tree.id,
                    node: node_id,
                    prerequisite: prereq,
                });
            }
        }

        // Enforce symmetric mutual exclusion across both declared and reverse references.
        for &excl in &node.mutually_exclusive {
            if self.rank(tree.id, excl) > 0 {
                return Err(ProgressionError::MutuallyExclusiveActive {
                    tree: tree.id,
                    node: node_id,
                    conflict: excl,
                });
            }
        }
        for other in &tree.nodes {
            if other.id != node_id
                && other.mutually_exclusive.contains(&node_id)
                && self.rank(tree.id, other.id) > 0
            {
                return Err(ProgressionError::MutuallyExclusiveActive {
                    tree: tree.id,
                    node: node_id,
                    conflict: other.id,
                });
            }
        }

        // Commit point spend.
        self.available_points -= node.cost_per_rank;
        self.spent_points = self.spent_points.saturating_add(node.cost_per_rank);
        let new_rank = current_rank + 1;
        self.node_ranks.insert((tree.id, node_id), new_rank);

        // Apply per-rank stat modifiers under a deterministic node source ID.
        if let Some(stack) = stats {
            let source_id = skill_node_source_id(tree.id, node_id);
            for grant in &node.stat_grants_per_rank {
                stack.add_modifier(StatModifier {
                    source_id,
                    stat: grant.stat,
                    op: grant.op,
                    magnitude: grant.magnitude,
                });
            }
        }

        // Grant node abilities & unlocks (tagged with SkillNode provenance for atomic respec).
        if let Some(caster) = abilities {
            let source = AbilityGrantSource::SkillNode(tree.id, node_id);
            for &ability_id in &node.ability_grants {
                caster.grant(ability_id, source);
            }
        }
        if let Some(unlock_state) = unlocks {
            let source = UnlockGrantSource::SkillNode(tree.id, node_id);
            for &unlock_id in &node.unlock_grants {
                unlock_state.grant_with_source(unlock_id, source);
            }
            unlock_state.mark_dirty();
        }

        Ok(new_rank)
    }

    /// Atomically refunds all spent skill points and cleanly strips all skill-tree-granted
    /// [`StatModifier`]s, abilities, and node-sourced unlocks.
    pub fn respec_all(
        &mut self,
        stats: Option<&mut StatModifierStack>,
        abilities: Option<&mut AbilityCasterState>,
        unlocks: Option<&mut UnlockState>,
    ) -> u32 {
        let refunded = self.spent_points;
        let invested: Vec<(SkillTreeId, SkillNodeId)> = self
            .node_ranks
            .iter()
            .filter_map(|(&key, &rank)| (rank > 0).then_some(key))
            .collect();

        self.available_points = self.available_points.saturating_add(refunded);
        self.spent_points = 0;
        self.node_ranks.clear();

        if let Some(stack) = stats {
            stack
                .modifiers
                .retain(|m| !is_skill_tree_source_id(m.source_id));
        }

        if let Some(caster) = abilities {
            for &(tree_id, node_id) in &invested {
                caster.revoke_source(&AbilityGrantSource::SkillNode(tree_id, node_id));
            }
        }

        if let Some(unlock_state) = unlocks {
            for &(tree_id, node_id) in &invested {
                unlock_state.revoke_source(&UnlockGrantSource::SkillNode(tree_id, node_id));
            }
            unlock_state.mark_dirty();
        }

        refunded
    }

    /// Feeds canonical skill tree progress into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        match self.active_tree {
            None => hasher.write_bool(false),
            Some(t) => {
                hasher.write_bool(true);
                hasher.write_u32(t.0);
            }
        }
        hasher.write_u32(self.available_points);
        hasher.write_u32(self.spent_points);
        hasher.write_u32(self.node_ranks.len() as u32);
        for (&(tree, node), &rank) in &self.node_ranks {
            hasher.write_u32(tree.0);
            hasher.write_u32(node.0);
            hasher.write_u32(rank);
        }
    }
}

/// Builder producing a canonical, DAG-validated example RPG skill tree
/// (root combat mastery -> Vanguard vs. Shadow branches -> mutually exclusive Keystones).
#[derive(Clone, Debug, PartialEq)]
pub struct ExampleRpgSkillTree;

impl ExampleRpgSkillTree {
    pub const ROOT_NODE: SkillNodeId = SkillNodeId(1);
    pub const VANGUARD_FORTITUDE: SkillNodeId = SkillNodeId(2);
    pub const SHADOW_FINESSE: SkillNodeId = SkillNodeId(3);
    pub const KEYSTONE_BASTION: SkillNodeId = SkillNodeId(4);
    pub const KEYSTONE_ASSASSIN: SkillNodeId = SkillNodeId(5);

    /// Constructs a validated 5-node example RPG skill tree with prerequisites,
    /// multi-rank stat scaling, ability/unlock grants, and mutually exclusive keystones.
    #[must_use]
    pub fn build(
        tree_id: SkillTreeId,
        attack_power_stat: StatId,
        max_health_stat: StatId,
        crit_chance_stat: StatId,
        bastion_ability: AbilitySpecId,
        assassin_ability: AbilitySpecId,
        mastery_unlock: UnlockId,
    ) -> SkillTreeDef {
        SkillTreeDef {
            id: tree_id,
            name_key: "skill_tree.rpg_vanguard_shadow".to_string(),
            nodes: vec![
                SkillNodeDef {
                    id: Self::ROOT_NODE,
                    name_key: "node.combat_fundamentals".to_string(),
                    max_rank: 3,
                    cost_per_rank: 1,
                    prerequisites: Vec::new(),
                    mutually_exclusive: Vec::new(),
                    stat_grants_per_rank: vec![SkillStatGrant {
                        stat: attack_power_stat,
                        op: ModifierOp::Add,
                        magnitude: 5.0,
                    }],
                    ability_grants: Vec::new(),
                    unlock_grants: Vec::new(),
                },
                SkillNodeDef {
                    id: Self::VANGUARD_FORTITUDE,
                    name_key: "node.vanguard_fortitude".to_string(),
                    max_rank: 2,
                    cost_per_rank: 1,
                    prerequisites: vec![Self::ROOT_NODE],
                    mutually_exclusive: Vec::new(),
                    stat_grants_per_rank: vec![SkillStatGrant {
                        stat: max_health_stat,
                        op: ModifierOp::Add,
                        magnitude: 25.0,
                    }],
                    ability_grants: Vec::new(),
                    unlock_grants: Vec::new(),
                },
                SkillNodeDef {
                    id: Self::SHADOW_FINESSE,
                    name_key: "node.shadow_finesse".to_string(),
                    max_rank: 2,
                    cost_per_rank: 1,
                    prerequisites: vec![Self::ROOT_NODE],
                    mutually_exclusive: Vec::new(),
                    stat_grants_per_rank: vec![SkillStatGrant {
                        stat: crit_chance_stat,
                        op: ModifierOp::Add,
                        magnitude: 0.05,
                    }],
                    ability_grants: Vec::new(),
                    unlock_grants: Vec::new(),
                },
                SkillNodeDef {
                    id: Self::KEYSTONE_BASTION,
                    name_key: "node.keystone_bastion".to_string(),
                    max_rank: 1,
                    cost_per_rank: 2,
                    prerequisites: vec![Self::VANGUARD_FORTITUDE],
                    mutually_exclusive: vec![Self::KEYSTONE_ASSASSIN],
                    stat_grants_per_rank: vec![SkillStatGrant {
                        stat: max_health_stat,
                        op: ModifierOp::Multiply,
                        magnitude: 1.15,
                    }],
                    ability_grants: vec![bastion_ability],
                    unlock_grants: vec![mastery_unlock],
                },
                SkillNodeDef {
                    id: Self::KEYSTONE_ASSASSIN,
                    name_key: "node.keystone_assassin".to_string(),
                    max_rank: 1,
                    cost_per_rank: 2,
                    prerequisites: vec![Self::SHADOW_FINESSE],
                    mutually_exclusive: vec![Self::KEYSTONE_BASTION],
                    stat_grants_per_rank: vec![SkillStatGrant {
                        stat: attack_power_stat,
                        op: ModifierOp::Multiply,
                        magnitude: 1.20,
                    }],
                    ability_grants: vec![assassin_ability],
                    unlock_grants: vec![mastery_unlock],
                },
            ],
        }
    }
}

// ============================================================================
// 5. Class Selection System
// ============================================================================

/// Static archetype definition for character class selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassDef {
    pub id: ClassId,
    pub name_key: String,
    pub starter_items: Vec<(ItemId, u32)>,
    pub starter_abilities: Vec<AbilitySpecId>,
    pub passive_modifiers: Vec<SkillStatGrant>,
    pub starter_skill_tree: Option<SkillTreeId>,
}

/// Class definition registry.
///
/// Defaults empty (`ClassCatalog::default().is_empty() == true`) for Track H schema-only
/// compliance; use [`ClassCatalog::register_class`] for Track F/X authored classes.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClassCatalog {
    classes: BTreeMap<ClassId, ClassDef>,
}

impl ClassCatalog {
    /// Creates an empty class catalog (Track H schema-only default).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a class definition (Track F/X helper).
    pub fn register_class(&mut self, def: ClassDef) {
        self.classes.insert(def.id, def);
    }

    /// Looks up a class definition by [`ClassId`].
    #[must_use]
    pub fn get(&self, id: ClassId) -> Option<&ClassDef> {
        self.classes.get(&id)
    }

    /// Iterates over all registered classes in ascending [`ClassId`] order.
    pub fn iter(&self) -> impl Iterator<Item = &ClassDef> {
        self.classes.values()
    }

    /// Returns the number of registered classes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.classes.len()
    }

    /// Returns `true` if no classes are registered (Track H default).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }
}

/// Per-entity selected class and starter grant ledger for atomic class swapping.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectedClass {
    pub class_id: Option<ClassId>,
    pub starter_skill_tree: Option<SkillTreeId>,
    pub granted_items: Vec<(ItemId, u32)>,
}

impl SelectedClass {
    /// Feeds canonical selected-class state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        match self.class_id {
            None => hasher.write_bool(false),
            Some(c) => {
                hasher.write_bool(true);
                hasher.write_u32(c.0);
            }
        }
        match self.starter_skill_tree {
            None => hasher.write_bool(false),
            Some(t) => {
                hasher.write_bool(true);
                hasher.write_u32(t.0);
            }
        }
        hasher.write_u32(self.granted_items.len() as u32);
        for &(item, qty) in &self.granted_items {
            hasher.write_u32(item.0);
            hasher.write_u32(qty);
        }
    }
}

/// Atomically swaps an entity's class to `class_id`, stripping any previous class's passive
/// modifiers, starter abilities, and starter items before applying the new class.
#[allow(clippy::too_many_arguments)]
pub fn select_class(
    catalog: &ClassCatalog,
    class_id: ClassId,
    selected: &mut SelectedClass,
    mut stats: Option<&mut StatModifierStack>,
    mut abilities: Option<&mut AbilityCasterState>,
    inventory: Option<&mut SimInventory>,
    item_catalog: Option<&SimItemCatalog>,
    skill_progress: Option<&mut SkillTreeProgress>,
) -> Result<bool, ProgressionError> {
    let new_def = catalog
        .get(class_id)
        .ok_or(ProgressionError::UnknownClass(class_id))?;

    if selected.class_id == Some(class_id) {
        return Ok(false);
    }

    // Validate inventory swap on a scratch clone before mutating any live component.
    let staged_inventory = if let (Some(inv), Some(items)) = (inventory.as_deref(), item_catalog) {
        let mut scratch = inv.clone();
        for &(item, qty) in &selected.granted_items {
            if qty > 0 && scratch.count(item) >= qty {
                scratch
                    .remove(item, qty)
                    .map_err(ProgressionError::ClassInventorySwap)?;
            }
        }
        for &(item, qty) in &new_def.starter_items {
            if qty > 0 {
                scratch
                    .add(item, qty, items)
                    .map_err(ProgressionError::ClassInventorySwap)?;
            }
        }
        Some(scratch)
    } else {
        None
    };

    // Strip previous class grants.
    if let Some(old_id) = selected.class_id {
        if let Some(stack) = stats.as_deref_mut() {
            stack.remove_source(class_source_id(old_id));
        }
        if let Some(caster) = abilities.as_deref_mut() {
            caster.revoke_source(&AbilityGrantSource::Class(old_id));
        }
    }

    // Apply new class grants.
    if let Some(stack) = stats {
        let source_id = class_source_id(class_id);
        for grant in &new_def.passive_modifiers {
            stack.add_modifier(StatModifier {
                source_id,
                stat: grant.stat,
                op: grant.op,
                magnitude: grant.magnitude,
            });
        }
    }
    if let Some(caster) = abilities {
        let source = AbilityGrantSource::Class(class_id);
        for &ability_id in &new_def.starter_abilities {
            caster.grant(ability_id, source);
        }
    }
    if let (Some(inv), Some(next_inv)) = (inventory, staged_inventory) {
        *inv = next_inv;
    }

    selected.class_id = Some(class_id);
    selected.starter_skill_tree = new_def.starter_skill_tree;
    selected.granted_items = new_def.starter_items.clone();

    if let Some(progress) = skill_progress {
        progress.active_tree = new_def.starter_skill_tree;
    }

    Ok(true)
}

// ============================================================================
// 6 & 7. Character Selection + Character Previewer
// ============================================================================

/// Body silhouette profile for character customization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BodyProfile {
    Masculine,
    Feminine,
    #[default]
    Neutral,
}

/// Deterministic character appearance customization payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CharacterAppearance {
    pub body: BodyProfile,
    pub skin_tone: u8,
    pub hair_style: u16,
    pub primary_color_rgba: [u8; 4],
    pub secondary_color_rgba: [u8; 4],
}

impl Default for CharacterAppearance {
    fn default() -> Self {
        Self {
            body: BodyProfile::Neutral,
            skin_tone: 0,
            hair_style: 0,
            primary_color_rgba: [220, 220, 220, 255],
            secondary_color_rgba: [80, 90, 110, 255],
        }
    }
}

impl CharacterAppearance {
    /// Feeds canonical appearance fields into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u8(match self.body {
            BodyProfile::Masculine => 0,
            BodyProfile::Feminine => 1,
            BodyProfile::Neutral => 2,
        });
        hasher.write_u8(self.skin_tone);
        hasher.write_bytes(&self.hair_style.to_le_bytes());
        hasher.write_bytes(&self.primary_color_rgba);
        hasher.write_bytes(&self.secondary_color_rgba);
    }
}

/// Saved character entry in [`CharacterRoster`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterRosterEntry {
    pub slot: CharacterSlotId,
    pub name: String,
    pub appearance: CharacterAppearance,
    pub class_id: Option<ClassId>,
    pub level: u32,
    pub last_played_tick: u64,
    pub handed_off_entity: Option<StableSimId>,
}

/// Handoff snapshot produced when spawning a selected character into the live simulation world.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterWorldHandoff {
    pub slot: CharacterSlotId,
    pub world_entity: StableSimId,
    pub name: String,
    pub appearance: CharacterAppearance,
    pub class_id: Option<ClassId>,
    pub level: u32,
}

/// Persistent character roster resource managing create/delete/select/world-handoff.
#[derive(Resource, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterRoster {
    pub max_slots: usize,
    next_slot_id: u32,
    pub selected_slot: Option<CharacterSlotId>,
    pub entries: BTreeMap<CharacterSlotId, CharacterRosterEntry>,
}

impl Default for CharacterRoster {
    fn default() -> Self {
        Self::new(8)
    }
}

impl CharacterRoster {
    /// Creates an empty character roster with `max_slots` capacity.
    #[must_use]
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.max(1),
            next_slot_id: 1,
            selected_slot: None,
            entries: BTreeMap::new(),
        }
    }

    /// Creates a new character entry and selects it if no slot is currently selected.
    pub fn create_character(
        &mut self,
        name: impl Into<String>,
        appearance: CharacterAppearance,
        class_id: Option<ClassId>,
    ) -> Result<CharacterSlotId, ProgressionError> {
        let trimmed = name.into().trim().to_string();
        if trimmed.is_empty() {
            return Err(ProgressionError::EmptyCharacterName);
        }
        if self.entries.len() >= self.max_slots {
            return Err(ProgressionError::CharacterRosterFull {
                max_slots: self.max_slots,
            });
        }
        let slot = CharacterSlotId(self.next_slot_id);
        self.next_slot_id = self.next_slot_id.saturating_add(1);
        self.entries.insert(
            slot,
            CharacterRosterEntry {
                slot,
                name: trimmed,
                appearance,
                class_id,
                level: 1,
                last_played_tick: 0,
                handed_off_entity: None,
            },
        );
        if self.selected_slot.is_none() {
            self.selected_slot = Some(slot);
        }
        Ok(slot)
    }

    /// Deletes a character slot, clearing `selected_slot` if it pointed to the removed slot.
    pub fn delete_character(
        &mut self,
        slot: CharacterSlotId,
    ) -> Result<CharacterRosterEntry, ProgressionError> {
        let entry = self
            .entries
            .remove(&slot)
            .ok_or(ProgressionError::UnknownCharacterSlot(slot))?;
        if self.selected_slot == Some(slot) {
            self.selected_slot = self.entries.keys().next().copied();
        }
        Ok(entry)
    }

    /// Selects `slot` as active and optionally syncs a [`CharacterPreviewState`].
    pub fn select_character(
        &mut self,
        slot: CharacterSlotId,
        preview: Option<&mut CharacterPreviewState>,
    ) -> Result<&CharacterRosterEntry, ProgressionError> {
        let entry = self
            .entries
            .get(&slot)
            .ok_or(ProgressionError::UnknownCharacterSlot(slot))?;
        self.selected_slot = Some(slot);
        if let Some(prev) = preview {
            prev.load_from_entry(entry);
        }
        Ok(entry)
    }

    /// Hands off `slot` to a live simulation `world_entity`, updating `last_played_tick` and
    /// optionally syncing `preview`.
    pub fn handoff_to_world(
        &mut self,
        slot: CharacterSlotId,
        world_entity: StableSimId,
        current_tick: u64,
        preview: Option<&mut CharacterPreviewState>,
    ) -> Result<CharacterWorldHandoff, ProgressionError> {
        let entry = self
            .entries
            .get_mut(&slot)
            .ok_or(ProgressionError::UnknownCharacterSlot(slot))?;
        entry.handed_off_entity = Some(world_entity);
        entry.last_played_tick = current_tick;
        self.selected_slot = Some(slot);
        if let Some(prev) = preview {
            prev.load_from_entry(entry);
        }
        Ok(CharacterWorldHandoff {
            slot: entry.slot,
            world_entity,
            name: entry.name.clone(),
            appearance: entry.appearance,
            class_id: entry.class_id,
            level: entry.level,
        })
    }

    /// Feeds canonical roster state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.max_slots as u32);
        hasher.write_u32(self.next_slot_id);
        match self.selected_slot {
            None => hasher.write_bool(false),
            Some(s) => {
                hasher.write_bool(true);
                hasher.write_u32(s.0);
            }
        }
        hasher.write_u32(self.entries.len() as u32);
        for (&slot, entry) in &self.entries {
            hasher.write_u32(slot.0);
            hasher.write_u32(entry.name.len() as u32);
            hasher.write_bytes(entry.name.as_bytes());
            entry.appearance.hash_into(hasher);
            match entry.class_id {
                None => hasher.write_bool(false),
                Some(c) => {
                    hasher.write_bool(true);
                    hasher.write_u32(c.0);
                }
            }
            hasher.write_u32(entry.level);
            hasher.write_u64(entry.last_played_tick);
            match entry.handed_off_entity {
                None => hasher.write_bool(false),
                Some(e) => {
                    hasher.write_bool(true);
                    hasher.write_u64(e.0);
                }
            }
        }
    }
}

/// Preview animation pose shown by the character turntable previewer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PreviewPose {
    #[default]
    Idle,
    CombatReady,
    Crafting,
    Emote(u16),
}

/// Default minimum preview camera zoom factor.
pub const DEFAULT_PREVIEW_MIN_ZOOM: f32 = 0.4;
/// Default maximum preview camera zoom factor.
pub const DEFAULT_PREVIEW_MAX_ZOOM: f32 = 3.5;

/// Deterministic character previewer turntable & equipment-override state for offscreen renderers.
///
/// Note: `#[derive(Resource)]` in Bevy `0.20` also provides `Component`.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CharacterPreviewState {
    pub slot: Option<CharacterSlotId>,
    pub appearance: CharacterAppearance,
    pub yaw_rad: f32,
    pub zoom: f32,
    pub min_zoom: f32,
    pub max_zoom: f32,
    pub equipped_override_slots: BTreeMap<EquipSlot, ItemId>,
    pub preview_pose: PreviewPose,
    pub dirty: bool,
}

impl Default for CharacterPreviewState {
    fn default() -> Self {
        Self {
            slot: None,
            appearance: CharacterAppearance::default(),
            yaw_rad: 0.0,
            zoom: 1.0,
            min_zoom: DEFAULT_PREVIEW_MIN_ZOOM,
            max_zoom: DEFAULT_PREVIEW_MAX_ZOOM,
            equipped_override_slots: BTreeMap::new(),
            preview_pose: PreviewPose::Idle,
            dirty: true,
        }
    }
}

impl CharacterPreviewState {
    /// Creates a preview state with default turntable bounds and `dirty = true`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads `entry`'s slot and appearance into the previewer, marking `dirty = true`.
    pub fn load_from_entry(&mut self, entry: &CharacterRosterEntry) {
        self.slot = Some(entry.slot);
        self.appearance = entry.appearance;
        self.dirty = true;
    }

    /// Updates `appearance` and marks `dirty = true`.
    pub fn set_appearance(&mut self, appearance: CharacterAppearance) {
        if self.appearance != appearance {
            self.appearance = appearance;
            self.dirty = true;
        }
    }

    /// Sets turntable yaw in radians, canonically wrapping into `[0.0, TAU)` and filtering non-finite values.
    pub fn set_yaw_rad(&mut self, yaw_rad: f32) {
        let normalized = if yaw_rad.is_finite() {
            let w = yaw_rad.rem_euclid(TAU);
            if !w.is_finite() || w >= TAU || w <= 0.0 {
                0.0
            } else {
                w
            }
        } else {
            0.0
        };
        if !self.yaw_rad.is_finite() || (self.yaw_rad - normalized).abs() > f32::EPSILON {
            self.yaw_rad = normalized;
            self.dirty = true;
        }
    }

    /// Rotates turntable yaw by `delta_rad`, wrapping into `[0.0, TAU)`.
    pub fn rotate_yaw_rad(&mut self, delta_rad: f32) {
        if delta_rad.is_finite() {
            let base = if self.yaw_rad.is_finite() {
                self.yaw_rad
            } else {
                0.0
            };
            self.set_yaw_rad(base + delta_rad);
        }
    }

    /// Sets camera zoom, validating finite positive `[min_zoom, max_zoom]` bounds before clamping.
    pub fn set_zoom(&mut self, zoom: f32) {
        let min_z = finite_pos_f32(self.min_zoom, DEFAULT_PREVIEW_MIN_ZOOM);
        let max_z = finite_pos_f32(self.max_zoom, DEFAULT_PREVIEW_MAX_ZOOM);
        let (lo, hi) = if min_z <= max_z {
            (min_z, max_z)
        } else {
            (max_z, min_z)
        };
        self.min_zoom = lo;
        self.max_zoom = hi;
        let clamped = if zoom.is_finite() {
            zoom.clamp(lo, hi)
        } else if self.zoom.is_finite() {
            self.zoom.clamp(lo, hi)
        } else {
            lo
        };
        if !self.zoom.is_finite() || (self.zoom - clamped).abs() > f32::EPSILON {
            self.zoom = clamped;
            self.dirty = true;
        }
    }

    /// Adjusts camera zoom by `delta` and clamps into `[min_zoom, max_zoom]`.
    pub fn adjust_zoom(&mut self, delta: f32) {
        if delta.is_finite() {
            self.set_zoom(self.zoom + delta);
        }
    }

    /// Overrides an equipment slot in the offscreen preview and marks `dirty = true`.
    pub fn set_equip_override(&mut self, slot: EquipSlot, item: ItemId) {
        let prev = self.equipped_override_slots.insert(slot, item);
        if prev != Some(item) {
            self.dirty = true;
        }
    }

    /// Clears a single equipment override slot, marking `dirty = true` if present.
    pub fn clear_equip_override(&mut self, slot: EquipSlot) -> Option<ItemId> {
        let removed = self.equipped_override_slots.remove(&slot);
        if removed.is_some() {
            self.dirty = true;
        }
        removed
    }

    /// Sets the preview pose and marks `dirty = true` if changed.
    pub fn set_pose(&mut self, pose: PreviewPose) {
        if self.preview_pose != pose {
            self.preview_pose = pose;
            self.dirty = true;
        }
    }

    /// Consumes and clears the `dirty` flag for offscreen renderers, returning whether a re-render is needed.
    pub fn consume_dirty(&mut self) -> bool {
        let was_dirty = self.dirty;
        self.dirty = false;
        was_dirty
    }

    /// Feeds canonical preview state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        match self.slot {
            None => hasher.write_bool(false),
            Some(s) => {
                hasher.write_bool(true);
                hasher.write_u32(s.0);
            }
        }
        self.appearance.hash_into(hasher);
        hasher.write_f32(self.yaw_rad);
        hasher.write_f32(self.zoom);
        hasher.write_f32(self.min_zoom);
        hasher.write_f32(self.max_zoom);
        hasher.write_u32(self.equipped_override_slots.len() as u32);
        for (&slot, &item) in &self.equipped_override_slots {
            hasher.write_u8(equip_slot_ordinal(slot));
            hasher.write_u32(item.0);
        }
        match self.preview_pose {
            PreviewPose::Idle => hasher.write_u8(0),
            PreviewPose::CombatReady => hasher.write_u8(1),
            PreviewPose::Crafting => hasher.write_u8(2),
            PreviewPose::Emote(id) => {
                hasher.write_u8(3);
                hasher.write_bytes(&id.to_le_bytes());
            }
        }
        hasher.write_bool(self.dirty);
    }
}

const fn equip_slot_ordinal(slot: EquipSlot) -> u8 {
    match slot {
        EquipSlot::MainHand => 0,
        EquipSlot::OffHand => 1,
        EquipSlot::Head => 2,
        EquipSlot::Chest => 3,
        EquipSlot::Legs => 4,
        EquipSlot::Feet => 5,
        EquipSlot::Accessory1 => 6,
        EquipSlot::Accessory2 => 7,
        EquipSlot::Consumable1 => 8,
        EquipSlot::Consumable2 => 9,
        EquipSlot::Hands => 10,
        EquipSlot::Necklace => 11,
        EquipSlot::Throwable => 12,
        EquipSlot::Backpack => 13,
        EquipSlot::Ammo => 14,
    }
}

// ============================================================================
// ECS Command Queue, Schedule Wiring, & Canonical Digest Helpers
// ============================================================================

/// Deterministic progression commands processed inside a Bevy `0.20` ECS schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgressionCmd {
    CastAbility {
        entity: StableSimId,
        ability: AbilitySpecId,
        target: Option<StableSimId>,
    },
    SpendSkillPoint {
        entity: StableSimId,
        tree: SkillTreeId,
        node: SkillNodeId,
    },
    RespecAll {
        entity: StableSimId,
    },
    SelectClass {
        entity: StableSimId,
        class_id: ClassId,
    },
}

type ProgressionCmdQueryItem<'a> = (
    Entity,
    &'a StableSimId,
    Option<&'a mut AbilityCasterState>,
    Option<&'a mut SurvivalMeters>,
    Option<&'a mut AbilityResourcePool>,
    Option<&'a mut StatModifierStack>,
    Option<&'a mut AbilitySystemComponent>,
    Option<&'a mut SkillTreeProgress>,
    Option<&'a mut UnlockState>,
    Option<&'a mut SelectedClass>,
    Option<&'a mut SimInventory>,
);

/// Bevy `0.20` ECS system draining [`SimEventQueue<ProgressionCmd>`] deterministically.
#[allow(clippy::too_many_arguments)]
pub fn process_progression_commands_system(
    mut queue: ResMut<SimEventQueue<ProgressionCmd>>,
    ability_catalog: Res<AbilityCatalog>,
    skill_catalog: Res<SkillTreeCatalog>,
    class_catalog: Res<ClassCatalog>,
    item_catalog: Option<Res<SimItemCatalog>>,
    survival_schema: Option<Res<SurvivalSchema>>,
    index: Res<StableEntityIndex>,
    mut cue_queue: ResMut<SimEventQueue<AbilityCueEvent>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut query: Query<ProgressionCmdQueryItem<'_>>,
) {
    if queue.is_empty() {
        return;
    }

    let items_ref = item_catalog.as_deref();
    let schema_ref = survival_schema.as_deref();

    for cmd in queue.drain() {
        let target_id = match cmd {
            ProgressionCmd::CastAbility { entity, .. }
            | ProgressionCmd::SpendSkillPoint { entity, .. }
            | ProgressionCmd::RespecAll { entity }
            | ProgressionCmd::SelectClass { entity, .. } => entity,
        };

        let found_entity = index
            .get(target_id)
            .filter(|&e| query.contains(e))
            .or_else(|| {
                query
                    .iter()
                    .find(|(_, id, ..)| **id == target_id)
                    .map(|(e, ..)| e)
            });

        let Some(entity) = found_entity else {
            outcomes.push(SimOutcome::CommandRejected {
                error: SimError::UnknownEntity(target_id),
            });
            continue;
        };

        let Ok((
            _,
            &stable_id,
            mut caster,
            mut meters,
            mut resources,
            mut stats,
            mut asc,
            mut skill_progress,
            mut unlock_state,
            mut selected_class,
            mut inventory,
        )) = query.get_mut(entity)
        else {
            continue;
        };

        match cmd {
            ProgressionCmd::CastAbility {
                ability, target, ..
            } => {
                if let Some(caster_state) = caster.as_deref_mut() {
                    let mut targets = AbilityEffectTargets {
                        entity_id: stable_id,
                        meters: meters.as_deref_mut(),
                        survival_schema: schema_ref,
                        resources: resources.as_deref_mut(),
                        stats: stats.as_deref_mut(),
                        asc: asc.as_deref_mut(),
                        outcomes: &mut outcomes,
                    };
                    let _ = try_cast_ability(
                        &ability_catalog,
                        caster_state,
                        ability,
                        target,
                        &mut targets,
                        &mut cue_queue,
                    );
                }
            }
            ProgressionCmd::SpendSkillPoint { tree, node, .. } => {
                if let (Some(progress), Some(tree_def)) =
                    (skill_progress.as_deref_mut(), skill_catalog.get(tree))
                {
                    let _ = progress.spend_point(
                        tree_def,
                        node,
                        stats.as_deref_mut(),
                        caster.as_deref_mut(),
                        unlock_state.as_deref_mut(),
                    );
                }
            }
            ProgressionCmd::RespecAll { .. } => {
                if let Some(progress) = skill_progress.as_deref_mut() {
                    progress.respec_all(
                        stats.as_deref_mut(),
                        caster.as_deref_mut(),
                        unlock_state.as_deref_mut(),
                    );
                }
            }
            ProgressionCmd::SelectClass { class_id, .. } => {
                if let Some(selected) = selected_class.as_deref_mut() {
                    let _ = select_class(
                        &class_catalog,
                        class_id,
                        selected,
                        stats.as_deref_mut(),
                        caster.as_deref_mut(),
                        inventory.as_deref_mut(),
                        items_ref,
                        skill_progress.as_deref_mut(),
                    );
                }
            }
        }
    }
}

/// Inserts all progression resources (`AbilityCatalog`, `UnlockCatalog`, `SkillTreeCatalog`,
/// `ClassCatalog` [empty Track H default], `CharacterRoster`, `CharacterPreviewState`, and queues)
/// into `world` if not already present.
pub fn register_progression_resources(world: &mut World) {
    if !world.contains_resource::<AbilityCatalog>() {
        world.insert_resource(AbilityCatalog::new());
    }
    if !world.contains_resource::<UnlockCatalog>() {
        world.insert_resource(UnlockCatalog::new());
    }
    if !world.contains_resource::<SkillTreeCatalog>() {
        world.insert_resource(SkillTreeCatalog::new());
    }
    if !world.contains_resource::<ClassCatalog>() {
        world.insert_resource(ClassCatalog::default());
    }
    if !world.contains_resource::<CharacterRoster>() {
        world.insert_resource(CharacterRoster::default());
    }
    if !world.contains_resource::<CharacterPreviewState>() {
        world.insert_resource(CharacterPreviewState::default());
    }
    if !world.contains_resource::<SimEventQueue<ProgressionCmd>>() {
        world.insert_resource(SimEventQueue::<ProgressionCmd>::new());
    }
    if !world.contains_resource::<SimEventQueue<AbilityCueEvent>>() {
        world.insert_resource(SimEventQueue::<AbilityCueEvent>::new());
    }
    if !world.contains_resource::<SimEventQueue<UnlockGrantedEvent>>() {
        world.insert_resource(SimEventQueue::<UnlockGrantedEvent>::new());
    }
}

/// Registers the deterministic progression ECS systems onto `schedule`.
pub fn register_progression_systems(schedule: &mut Schedule) {
    use bevy_ecs::prelude::IntoScheduleConfigs;
    schedule.add_systems(
        (
            process_progression_commands_system,
            step_abilities_system,
            evaluate_unlocks_system,
        )
            .chain(),
    );
}

type ProgressionDigestQueryItem<'a> = (
    &'a StableSimId,
    Option<&'a AbilityCasterState>,
    Option<&'a AbilityResourcePool>,
    Option<&'a UnlockState>,
    Option<&'a SkillTreeProgress>,
    Option<&'a SelectedClass>,
    Option<&'a CharacterPreviewState>,
);

struct ProgressionDigestRow {
    id: StableSimId,
    caster: Option<AbilityCasterState>,
    pool: Option<AbilityResourcePool>,
    unlock: Option<UnlockState>,
    skill: Option<SkillTreeProgress>,
    class: Option<SelectedClass>,
    preview: Option<CharacterPreviewState>,
}

/// Computes a deterministic 64-bit FNV-1a digest over all progression resources and entity components
/// sorted strictly by [`StableSimId`].
#[must_use]
pub fn compute_progression_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(roster) = world.get_resource::<CharacterRoster>() {
        h.write_u8(0x01);
        roster.hash_into(&mut h);
    }
    if let Some(preview) = world.get_resource::<CharacterPreviewState>() {
        h.write_u8(0x02);
        preview.hash_into(&mut h);
    }

    let mut q = world.query::<ProgressionDigestQueryItem<'_>>();
    let mut rows: Vec<ProgressionDigestRow> = q
        .iter(world)
        .map(
            |(id, caster, pool, unlock, skill, class, prev)| ProgressionDigestRow {
                id: *id,
                caster: caster.cloned(),
                pool: pool.cloned(),
                unlock: unlock.cloned(),
                skill: skill.cloned(),
                class: class.cloned(),
                preview: prev.cloned(),
            },
        )
        .collect();
    rows.sort_by_key(|row| row.id);

    h.write_u32(rows.len() as u32);
    for row in rows {
        h.write_u64(row.id.0);
        if let Some(c) = row.caster {
            h.write_bool(true);
            c.hash_into(&mut h);
        } else {
            h.write_bool(false);
        }
        if let Some(p) = row.pool {
            h.write_bool(true);
            p.hash_into(&mut h);
        } else {
            h.write_bool(false);
        }
        if let Some(u) = row.unlock {
            h.write_bool(true);
            u.hash_into(&mut h);
        } else {
            h.write_bool(false);
        }
        if let Some(s) = row.skill {
            h.write_bool(true);
            s.hash_into(&mut h);
        } else {
            h.write_bool(false);
        }
        if let Some(cl) = row.class {
            h.write_bool(true);
            cl.hash_into(&mut h);
        } else {
            h.write_bool(false);
        }
        if let Some(pr) = row.preview {
            h.write_bool(true);
            pr.hash_into(&mut h);
        } else {
            h.write_bool(false);
        }
    }

    h.finish()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::DEFAULT_SIM_HZ;
    use crate::ids::StableIdAllocator;
    use crate::inventory::SimItemDef;
    use crate::modifiers::{EffectiveStats, recalculate_dirty_stats};
    use crate::vitals::MeterDef;
    use foreplay_abilities::{AttributeModifier, AttributeSet, EffectDuration};

    fn sample_survival_setup() -> (SurvivalSchema, SurvivalMeters, MeterId) {
        let stamina = MeterId(0);
        let mut schema = SurvivalSchema::new();
        schema.register_meter(MeterDef {
            id: stamina,
            min: 0.0,
            max: 100.0,
            initial: 50.0,
            rate_per_sec: 0.0,
            low_threshold: Some(15.0),
            high_threshold: None,
        });
        let meters = SurvivalMeters::from_schema(&schema);
        (schema, meters, stamina)
    }

    #[test]
    fn ability_cast_stages_cooldowns_cost_rejection_and_effect_application() {
        let (schema, mut meters, stamina) = sample_survival_setup();
        let mana = AbilityResourceId(1);
        let mut pool = AbilityResourcePool::new();
        pool.set_slot(mana, 40.0, 100.0, 12.0); // +0.1 per tick @ 120Hz

        let tag_ready = TagId(2);
        let tag_stunned = TagId(70); // > 64 to exercise multi-word TagBitSet

        let atk_stat = StatId(10);
        let mut stats = StatModifierStack::new();
        stats.set_base(atk_stat, 20.0);

        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 100.0);
        let mut asc = AbilitySystemComponent::new(attrs);

        let ability_id = AbilitySpecId(1);
        let mut catalog = AbilityCatalog::new();
        catalog.register(AbilitySpec {
            id: ability_id,
            name_key: "ability.arc_slash".to_string(),
            delivery: AbilityDelivery::MeleeSweep {
                arc_deg: 120.0,
                range_m: 2.5,
            },
            windup_ticks: 2,
            active_ticks: 1,
            channel_ticks: 2,
            recovery_ticks: 1,
            cooldown_ticks: 8,
            required_tags: TagBitSet::from_tags(&[tag_ready]),
            blocked_tags: TagBitSet::from_tags(&[tag_stunned]),
            costs: vec![
                AbilityCost::Meter {
                    meter: stamina,
                    amount: 20.0,
                },
                AbilityCost::Resource {
                    resource: mana,
                    amount: 50.0, // higher than current 40.0 -> must reject atomically!
                },
            ],
            on_windup_cues: vec![AbilityCueSpec::Montage {
                montage_id: 101,
                play_rate: 1.0,
            }],
            on_active_cues: vec![
                AbilityCueSpec::Vfx {
                    cue_id: 202,
                    attach_socket: Some(3),
                },
                AbilityCueSpec::Audio { cue_id: 303 },
            ],
            on_channel_cues: vec![AbilityCueSpec::Vfx {
                cue_id: 204,
                attach_socket: None,
            }],
            on_recovery_cues: vec![AbilityCueSpec::Audio { cue_id: 305 }],
            effects: vec![
                AbilityEffectPayload::StatDelta {
                    stat: atk_stat,
                    op: ModifierOp::Add,
                    magnitude: 15.0,
                    source_id: 99,
                },
                AbilityEffectPayload::GameplayEffect {
                    effect: GameplayEffect {
                        id: "burn_dot".to_string(),
                        duration: EffectDuration::Duration { ticks: 4 },
                        period_ticks: Some(2),
                        modifiers: vec![AttributeModifier {
                            attribute: "Health".to_string(),
                            op: ModifierOp::Add,
                            magnitude: -5.0,
                        }],
                        granted_tags: Default::default(),
                        max_stacks: 1,
                    },
                    source_id: Some("arc_slash".to_string()),
                },
            ],
            channel_pulse_interval_ticks: Some(1),
            channel_pulse_effects: vec![AbilityEffectPayload::MeterDelta {
                meter: stamina,
                delta: 2.0,
            }],
        });

        let mut caster = AbilityCasterState::new();
        let entity_id = StableSimId(1);
        let mut cues = SimEventQueue::new();
        let mut outcomes = SimEventQueue::new();

        // 1. Not granted yet.
        {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            assert_eq!(
                try_cast_ability(
                    &catalog,
                    &mut caster,
                    ability_id,
                    None,
                    &mut targets,
                    &mut cues
                ),
                Err(ProgressionError::AbilityNotGranted(ability_id))
            );
        }

        caster.grant(ability_id, AbilityGrantSource::Base);

        // 2. Missing required tag.
        {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            assert_eq!(
                try_cast_ability(
                    &catalog,
                    &mut caster,
                    ability_id,
                    None,
                    &mut targets,
                    &mut cues
                ),
                Err(ProgressionError::MissingRequiredTags(ability_id))
            );
        }

        caster.active_tags.insert(tag_ready);
        caster.active_tags.insert(tag_stunned);

        // 3. Blocked tag.
        {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            assert_eq!(
                try_cast_ability(
                    &catalog,
                    &mut caster,
                    ability_id,
                    None,
                    &mut targets,
                    &mut cues
                ),
                Err(ProgressionError::BlockedByTags(ability_id))
            );
        }

        caster.active_tags.remove(tag_stunned);

        // 4. Cost rejection on second cost must NOT drain stamina (atomic pre-check).
        {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            assert_eq!(
                try_cast_ability(
                    &catalog,
                    &mut caster,
                    ability_id,
                    None,
                    &mut targets,
                    &mut cues
                ),
                Err(ProgressionError::InsufficientResource {
                    resource: mana,
                    needed: 50.0,
                    available: 40.0,
                })
            );
            assert_eq!(meters.get(stamina), Some(50.0));
            assert_eq!(pool.get(mana), Some(40.0));
        }

        // Top up mana so cost succeeds.
        pool.set_slot(mana, 60.0, 100.0, 12.0);
        {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            let stage = try_cast_ability(
                &catalog,
                &mut caster,
                ability_id,
                None,
                &mut targets,
                &mut cues,
            )
            .expect("cast should start in windup");
            assert_eq!(stage, AbilityCastStage::Windup);
            assert_eq!(meters.get(stamina), Some(30.0));
            assert_eq!(pool.get(mana), Some(10.0));
            assert_eq!(caster.cooldown_remaining(ability_id), 8);
        }

        // Walk through Windup(2) -> Active(1) -> Channeled(2) -> Recovery(1) -> Idle.
        let mut observed_stages = vec![caster.current_stage()];
        for _ in 0..6 {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            step_entity_abilities(
                &catalog,
                DEFAULT_SIM_HZ,
                &mut caster,
                &mut targets,
                &mut cues,
            )
            .unwrap();
            observed_stages.push(caster.current_stage());
        }
        assert_eq!(
            observed_stages,
            vec![
                AbilityCastStage::Windup,
                AbilityCastStage::Windup,
                AbilityCastStage::Active,
                AbilityCastStage::Channeled,
                AbilityCastStage::Channeled,
                AbilityCastStage::Recovery,
                AbilityCastStage::Idle,
            ]
        );
        // Effects applied on Active entry + 2 channel pulses (+2.0 stamina each -> 34.0).
        assert_eq!(stats.evaluate(atk_stat), 35.0);
        assert_eq!(meters.get(stamina), Some(34.0));
        // Periodic GameplayEffect pulsed on tick 2 of active lifetime (Health 100 -> 95 -> 90).
        assert!(asc.attributes.current("Health").unwrap() <= 95.0);

        // Cooldown rejection while 2 ticks remain (started at 8, stepped 6 ticks -> 2 left).
        assert_eq!(caster.cooldown_remaining(ability_id), 2);
        {
            let mut targets = AbilityEffectTargets {
                entity_id,
                meters: Some(&mut meters),
                survival_schema: Some(&schema),
                resources: Some(&mut pool),
                stats: Some(&mut stats),
                asc: Some(&mut asc),
                outcomes: &mut outcomes,
            };
            assert_eq!(
                try_cast_ability(
                    &catalog,
                    &mut caster,
                    ability_id,
                    None,
                    &mut targets,
                    &mut cues
                ),
                Err(ProgressionError::AbilityOnCooldown(ability_id, 2))
            );
        }

        // Verify all 3 presentation cue kinds were emitted.
        let cue_slice = cues.as_slice();
        assert!(
            cue_slice
                .iter()
                .any(|c| matches!(c, AbilityCueEvent::Montage { .. }))
        );
        assert!(
            cue_slice
                .iter()
                .any(|c| matches!(c, AbilityCueEvent::Vfx { .. }))
        );
        assert!(
            cue_slice
                .iter()
                .any(|c| matches!(c, AbilityCueEvent::Audio { .. }))
        );
    }

    #[test]
    fn skill_tree_dag_cycle_rejection_prerequisites_exclusion_and_atomic_respec() {
        let tree_id = SkillTreeId(1);
        let atk = StatId(1);
        let hp = StatId(2);
        let crit = StatId(3);
        let bastion_ab = AbilitySpecId(10);
        let assassin_ab = AbilitySpecId(11);
        let mastery_unlock = UnlockId(5);

        // 1. Cycle rejection on invalid tree.
        let cyclic_tree = SkillTreeDef {
            id: SkillTreeId(99),
            name_key: "cyclic".to_string(),
            nodes: vec![
                SkillNodeDef {
                    id: SkillNodeId(1),
                    name_key: "a".to_string(),
                    max_rank: 1,
                    cost_per_rank: 1,
                    prerequisites: vec![SkillNodeId(2)],
                    mutually_exclusive: Vec::new(),
                    stat_grants_per_rank: Vec::new(),
                    ability_grants: Vec::new(),
                    unlock_grants: Vec::new(),
                },
                SkillNodeDef {
                    id: SkillNodeId(2),
                    name_key: "b".to_string(),
                    max_rank: 1,
                    cost_per_rank: 1,
                    prerequisites: vec![SkillNodeId(1)],
                    mutually_exclusive: Vec::new(),
                    stat_grants_per_rank: Vec::new(),
                    ability_grants: Vec::new(),
                    unlock_grants: Vec::new(),
                },
            ],
        };
        let mut tree_catalog = SkillTreeCatalog::new();
        assert!(matches!(
            tree_catalog.register(cyclic_tree),
            Err(ProgressionError::SkillTreeCycle { .. })
        ));

        // 2. Register valid example RPG skill tree.
        let tree = ExampleRpgSkillTree::build(
            tree_id,
            atk,
            hp,
            crit,
            bastion_ab,
            assassin_ab,
            mastery_unlock,
        );
        tree_catalog.register(tree.clone()).unwrap();

        let mut progress = SkillTreeProgress::new(10);
        let mut stats = StatModifierStack::new();
        stats.set_base(atk, 10.0);
        stats.set_base(hp, 100.0);
        // Add an external equipment modifier that MUST survive respec_all untouched.
        stats.add_modifier(StatModifier {
            source_id: 777,
            stat: atk,
            op: ModifierOp::Add,
            magnitude: 4.0,
        });

        let mut caster = AbilityCasterState::new();
        let class_ability = AbilitySpecId(1);
        caster.grant(class_ability, AbilityGrantSource::Base);

        let mut unlocks = UnlockState::new();

        // Prerequisite gate: cannot invest in Vanguard before Root.
        assert_eq!(
            progress.spend_point(
                &tree,
                ExampleRpgSkillTree::VANGUARD_FORTITUDE,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut unlocks),
            ),
            Err(ProgressionError::MissingPrerequisite {
                tree: tree_id,
                node: ExampleRpgSkillTree::VANGUARD_FORTITUDE,
                prerequisite: ExampleRpgSkillTree::ROOT_NODE,
            })
        );

        // Invest Root (1), Vanguard (1), Shadow (1), Keystone Bastion (2) -> total spent 5.
        progress
            .spend_point(
                &tree,
                ExampleRpgSkillTree::ROOT_NODE,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut unlocks),
            )
            .unwrap();
        progress
            .spend_point(
                &tree,
                ExampleRpgSkillTree::VANGUARD_FORTITUDE,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut unlocks),
            )
            .unwrap();
        progress
            .spend_point(
                &tree,
                ExampleRpgSkillTree::SHADOW_FINESSE,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut unlocks),
            )
            .unwrap();
        progress
            .spend_point(
                &tree,
                ExampleRpgSkillTree::KEYSTONE_BASTION,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut unlocks),
            )
            .unwrap();

        assert_eq!(progress.spent_points, 5);
        assert_eq!(progress.available_points, 5);
        assert!(caster.is_granted(bastion_ab));
        assert!(unlocks.is_unlocked(mastery_unlock));
        assert!((stats.evaluate(hp) - 143.75).abs() < 1e-6); // (100 + 25) * 1.15

        // Mutual exclusion gate: cannot take Assassin keystone while Bastion is active.
        assert_eq!(
            progress.spend_point(
                &tree,
                ExampleRpgSkillTree::KEYSTONE_ASSASSIN,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut unlocks),
            ),
            Err(ProgressionError::MutuallyExclusiveActive {
                tree: tree_id,
                node: ExampleRpgSkillTree::KEYSTONE_ASSASSIN,
                conflict: ExampleRpgSkillTree::KEYSTONE_BASTION,
            })
        );

        // Atomic respec: refunds all 5 points, strips skill stats/abilities/unlocks, preserves base/equip!
        let refunded = progress.respec_all(Some(&mut stats), Some(&mut caster), Some(&mut unlocks));
        assert_eq!(refunded, 5);
        assert_eq!(progress.available_points, 10);
        assert_eq!(progress.spent_points, 0);
        assert!(progress.node_ranks.is_empty());
        assert!(!caster.is_granted(bastion_ab));
        assert!(caster.is_granted(class_ability));
        assert!(!unlocks.is_unlocked(mastery_unlock));
        assert_eq!(stats.evaluate(atk), 14.0); // base 10 + external equip 4
        assert_eq!(stats.evaluate(hp), 100.0);
    }

    #[test]
    fn unlock_predicate_evaluation_and_dirty_bitset() {
        let mut catalog = UnlockCatalog::new();
        let u_always = UnlockId(0);
        let u_level_or_rep = UnlockId(1);
        let u_chained = UnlockId(65); // exercises second bitset word

        catalog.register(UnlockDef {
            id: u_always,
            category: UnlockCategory::Codex,
            name_key: "codex.intro".to_string(),
            predicate: UnlockPredicate::Always,
        });
        catalog.register(UnlockDef {
            id: u_level_or_rep,
            category: UnlockCategory::Recipe,
            name_key: "recipe.elixir".to_string(),
            predicate: UnlockPredicate::All(vec![
                UnlockPredicate::HasUnlock(u_always),
                UnlockPredicate::Any(vec![
                    UnlockPredicate::MinLevel {
                        skill: SkillId(1),
                        level: 5,
                    },
                    UnlockPredicate::MinReputation {
                        faction: FactionId(2),
                        score: 250,
                    },
                ]),
            ]),
        });
        catalog.register(UnlockDef {
            id: u_chained,
            category: UnlockCategory::Region,
            name_key: "region.sanctum".to_string(),
            predicate: UnlockPredicate::All(vec![
                UnlockPredicate::HasUnlock(u_level_or_rep),
                UnlockPredicate::HasNode {
                    tree: SkillTreeId(1),
                    node: SkillNodeId(4),
                },
            ]),
        });

        let mut state = UnlockState::new();
        let mut ctx = UnlockEvalContext::new();
        let first = state.evaluate_unlocks(&catalog, &ctx);
        assert_eq!(first, vec![u_always]);
        assert!(!state.is_dirty());
        assert!(!state.is_unlocked(u_level_or_rep));

        // Satisfy reputation + skill node, mark dirty, evaluate chained unlock in a single pass.
        ctx.faction_reputations.insert(FactionId(2), 300);
        ctx.node_ranks.insert((SkillTreeId(1), SkillNodeId(4)), 1);
        state.mark_dirty();
        let second = state.evaluate_unlocks(&catalog, &ctx);
        assert_eq!(second, vec![u_level_or_rep, u_chained]);
        assert_eq!(
            state.unlocked_ids(),
            vec![u_always, u_level_or_rep, u_chained]
        );
    }

    #[test]
    fn class_selection_track_h_empty_and_atomic_swap() {
        // Track H compliance: default ClassCatalog is empty and rejects selection cleanly.
        let empty_catalog = ClassCatalog::default();
        assert!(empty_catalog.is_empty());
        let mut selected = SelectedClass::default();
        let mut stats = StatModifierStack::new();
        let mut caster = AbilityCasterState::new();
        assert_eq!(
            select_class(
                &empty_catalog,
                ClassId(1),
                &mut selected,
                Some(&mut stats),
                Some(&mut caster),
                None,
                None,
                None,
            ),
            Err(ProgressionError::UnknownClass(ClassId(1)))
        );
        assert_eq!(selected.class_id, None);

        // Track F/X: register two classes and test atomic swap.
        let mut item_catalog = SimItemCatalog::new();
        let sword = ItemId(1);
        let staff = ItemId(2);
        item_catalog.register(SimItemDef {
            id: sword,
            max_stack: 1,
            weight: 3.0,
            equip_slot: Some(EquipSlot::MainHand),
        });
        item_catalog.register(SimItemDef {
            id: staff,
            max_stack: 1,
            weight: 2.5,
            equip_slot: Some(EquipSlot::MainHand),
        });

        let atk = StatId(1);
        let mana_stat = StatId(2);
        stats.set_base(atk, 10.0);
        stats.set_base(mana_stat, 50.0);

        let mut class_catalog = ClassCatalog::new();
        class_catalog.register_class(ClassDef {
            id: ClassId(1),
            name_key: "class.warden".to_string(),
            starter_items: vec![(sword, 1)],
            starter_abilities: vec![AbilitySpecId(10)],
            passive_modifiers: vec![SkillStatGrant {
                stat: atk,
                op: ModifierOp::Add,
                magnitude: 8.0,
            }],
            starter_skill_tree: Some(SkillTreeId(1)),
        });
        class_catalog.register_class(ClassDef {
            id: ClassId(2),
            name_key: "class.arcanist".to_string(),
            starter_items: vec![(staff, 1)],
            starter_abilities: vec![AbilitySpecId(20)],
            passive_modifiers: vec![SkillStatGrant {
                stat: mana_stat,
                op: ModifierOp::Add,
                magnitude: 40.0,
            }],
            starter_skill_tree: Some(SkillTreeId(2)),
        });

        let mut inv = SimInventory::new(8, 50.0);
        let mut progress = SkillTreeProgress::new(3);

        assert_eq!(
            select_class(
                &class_catalog,
                ClassId(1),
                &mut selected,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut inv),
                Some(&item_catalog),
                Some(&mut progress),
            ),
            Ok(true)
        );
        assert_eq!(inv.count(sword), 1);
        assert_eq!(stats.evaluate(atk), 18.0);
        assert!(caster.is_granted(AbilitySpecId(10)));
        assert_eq!(progress.active_tree, Some(SkillTreeId(1)));

        // Swap to Class 2 atomically strips Class 1 items/stats/abilities.
        assert_eq!(
            select_class(
                &class_catalog,
                ClassId(2),
                &mut selected,
                Some(&mut stats),
                Some(&mut caster),
                Some(&mut inv),
                Some(&item_catalog),
                Some(&mut progress),
            ),
            Ok(true)
        );
        assert_eq!(inv.count(sword), 0);
        assert_eq!(inv.count(staff), 1);
        assert_eq!(stats.evaluate(atk), 10.0);
        assert_eq!(stats.evaluate(mana_stat), 90.0);
        assert!(!caster.is_granted(AbilitySpecId(10)));
        assert!(caster.is_granted(AbilitySpecId(20)));
        assert_eq!(progress.active_tree, Some(SkillTreeId(2)));
    }

    #[test]
    fn character_roster_handoff_and_preview_turntable_clamping() {
        let mut roster = CharacterRoster::new(2);
        let mut preview = CharacterPreviewState::new();
        assert!(preview.consume_dirty());
        assert!(!preview.consume_dirty());

        let app1 = CharacterAppearance {
            body: BodyProfile::Feminine,
            skin_tone: 3,
            hair_style: 12,
            primary_color_rgba: [40, 180, 140, 255],
            secondary_color_rgba: [20, 25, 30, 255],
        };
        let app2 = CharacterAppearance {
            body: BodyProfile::Masculine,
            skin_tone: 6,
            hair_style: 4,
            primary_color_rgba: [200, 60, 40, 255],
            secondary_color_rgba: [240, 220, 180, 255],
        };

        assert_eq!(
            roster.create_character("   ", app1, None),
            Err(ProgressionError::EmptyCharacterName)
        );
        let s1 = roster
            .create_character("Aria", app1, Some(ClassId(1)))
            .unwrap();
        let s2 = roster.create_character("Bram", app2, None).unwrap();
        assert_eq!(
            roster.create_character("CapExceeded", app1, None),
            Err(ProgressionError::CharacterRosterFull { max_slots: 2 })
        );

        let handoff = roster
            .handoff_to_world(s2, StableSimId(42), 1200, Some(&mut preview))
            .unwrap();
        assert_eq!(handoff.slot, s2);
        assert_eq!(handoff.world_entity, StableSimId(42));
        assert_eq!(preview.slot, Some(s2));
        assert_eq!(preview.appearance, app2);
        assert!(preview.consume_dirty());

        // Turntable yaw wrap, zoom clamping, override slots, and pose dirty tracking.
        preview.set_yaw_rad(-std::f32::consts::FRAC_PI_2);
        assert!((preview.yaw_rad - (TAU - std::f32::consts::FRAC_PI_2)).abs() < 1e-5);
        preview.set_zoom(99.0);
        assert_eq!(preview.zoom, DEFAULT_PREVIEW_MAX_ZOOM);
        preview.set_zoom(-5.0);
        assert_eq!(preview.zoom, DEFAULT_PREVIEW_MIN_ZOOM);
        preview.set_equip_override(EquipSlot::Head, ItemId(99));
        preview.set_pose(PreviewPose::CombatReady);
        assert!(preview.consume_dirty());
        assert!(!preview.consume_dirty());

        roster.delete_character(s2).unwrap();
        assert_eq!(roster.selected_slot, Some(s1));
    }

    #[test]
    fn ecs_determinism_and_serde_roundtrip() {
        fn run_scenario() -> (u64, Vec<AbilityCueEvent>, Vec<UnlockGrantedEvent>) {
            let mut world = World::new();
            world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
            world.insert_resource(StableIdAllocator::default());
            world.insert_resource(StableEntityIndex::default());
            world.insert_resource(SurvivalSchema::new());
            world.insert_resource(SimItemCatalog::new());
            world.insert_resource(SimEventQueue::<SimOutcome>::new());
            register_progression_resources(&mut world);

            let mut ab_cat = AbilityCatalog::new();
            ab_cat.register(AbilitySpec {
                id: AbilitySpecId(1),
                name_key: "ab.bolt".to_string(),
                delivery: AbilityDelivery::Projectile {
                    speed_mps: 30.0,
                    range_m: 40.0,
                    radius_m: 0.25,
                },
                windup_ticks: 1,
                active_ticks: 1,
                channel_ticks: 0,
                recovery_ticks: 1,
                cooldown_ticks: 5,
                required_tags: TagBitSet::new(),
                blocked_tags: TagBitSet::new(),
                costs: vec![AbilityCost::Resource {
                    resource: AbilityResourceId(0),
                    amount: 10.0,
                }],
                on_windup_cues: vec![AbilityCueSpec::Montage {
                    montage_id: 7,
                    play_rate: 1.0,
                }],
                on_active_cues: vec![AbilityCueSpec::Vfx {
                    cue_id: 8,
                    attach_socket: None,
                }],
                on_channel_cues: Vec::new(),
                on_recovery_cues: vec![AbilityCueSpec::Audio { cue_id: 9 }],
                effects: vec![AbilityEffectPayload::StatDelta {
                    stat: StatId(0),
                    op: ModifierOp::Add,
                    magnitude: 12.0,
                    source_id: 1,
                }],
                channel_pulse_interval_ticks: None,
                channel_pulse_effects: Vec::new(),
            });
            world.insert_resource(ab_cat);

            let mut un_cat = UnlockCatalog::new();
            un_cat.register(UnlockDef {
                id: UnlockId(0),
                category: UnlockCategory::Ability,
                name_key: "unlock.bolt_mastery".to_string(),
                predicate: UnlockPredicate::HasNode {
                    tree: SkillTreeId(1),
                    node: SkillNodeId(1),
                },
            });
            world.insert_resource(un_cat);

            let tree = ExampleRpgSkillTree::build(
                SkillTreeId(1),
                StatId(0),
                StatId(1),
                StatId(2),
                AbilitySpecId(1),
                AbilitySpecId(2),
                UnlockId(0),
            );
            world
                .resource_mut::<SkillTreeCatalog>()
                .register(tree)
                .unwrap();

            let stable = world.resource_mut::<StableIdAllocator>().alloc();
            let mut caster = AbilityCasterState::new();
            caster.grant(AbilitySpecId(1), AbilityGrantSource::Base);
            let mut pool = AbilityResourcePool::new();
            pool.set_slot(AbilityResourceId(0), 50.0, 100.0, 6.0);
            let mut stats = StatModifierStack::new();
            stats.set_base(StatId(0), 10.0);

            let entity = world
                .spawn((
                    stable,
                    caster,
                    pool,
                    stats,
                    EffectiveStats::default(),
                    SkillTreeProgress::new(3),
                    UnlockState::new(),
                    SelectedClass::default(),
                ))
                .id();
            world
                .resource_mut::<StableEntityIndex>()
                .register(stable, entity);

            let mut schedule = Schedule::default();
            register_progression_systems(&mut schedule);
            schedule.add_systems(recalculate_dirty_stats);

            {
                let mut cmds = world.resource_mut::<SimEventQueue<ProgressionCmd>>();
                cmds.push(ProgressionCmd::SpendSkillPoint {
                    entity: stable,
                    tree: SkillTreeId(1),
                    node: SkillNodeId(1),
                });
                cmds.push(ProgressionCmd::CastAbility {
                    entity: stable,
                    ability: AbilitySpecId(1),
                    target: None,
                });
            }

            for _ in 0..5 {
                schedule.run(&mut world);
            }

            let digest = compute_progression_digest(&mut world);
            let cues = world
                .resource_mut::<SimEventQueue<AbilityCueEvent>>()
                .drain()
                .collect();
            let unlocks = world
                .resource_mut::<SimEventQueue<UnlockGrantedEvent>>()
                .drain()
                .collect();

            // Verify serde round-trip on preview & roster & skill tree catalog.
            let preview = world.resource::<CharacterPreviewState>().clone();
            let json = serde_json::to_string(&preview).unwrap();
            let back: CharacterPreviewState = serde_json::from_str(&json).unwrap();
            assert_eq!(preview, back);

            (digest, cues, unlocks)
        }

        let (d1, c1, u1) = run_scenario();
        let (d2, c2, u2) = run_scenario();
        assert_eq!(d1, d2);
        assert_eq!(c1, c2);
        assert_eq!(u1, u2);
        assert_eq!(c1.len(), 3);
        assert_eq!(u1.len(), 1);
    }
}
