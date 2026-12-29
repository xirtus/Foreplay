// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Complete 93-row Hyper GameDev Suite parity registry and read-only audit matrix
//! (`foreplay-porthost::hyper_93_registry`).
//!
//! Encodes all 93 rows of `docs/ports/hyper-gamedev-suite/parity.json` (`id: 1..=93`)
//! with canonical sheet identifiers, legacy and Wave 4 sheet aliases (supporting both
//! 1:1 and composite multi-row oracle sheets), Track H schema-only flags from
//! `docs/ports/hyper-gamedev-suite/HYPER_SPEC.md`, and owning Foreplay crates/modules.
//!
//! # Guarantees
//! - **Zero `unsafe`**, **zero `HashMap`/`HashSet`** (`BTreeMap`/`BTreeSet` everywhere).
//! - **Strictly read-only** on `parity.json`.
//! - **Deterministic canonical JSON** and 64-bit FNV-1a `matrix_digest`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::hyper_batch_oracle::{BatchOracleError, HyperBatchOracleReport, TraceComparisonStatus};

/// Exact number of audited rows in `docs/ports/hyper-gamedev-suite/parity.json`.
pub const HYPER_93_ROW_COUNT: usize = 93;

/// Canonical schema version for [`Hyper93AuditMatrix`] payloads.
pub const HYPER_93_AUDIT_MATRIX_SCHEMA_VERSION: u32 = 1;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv1a_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_u64(hash: u64, value: u64) -> u64 {
    fnv1a_bytes(hash, &value.to_le_bytes())
}

#[inline]
fn fnv1a_u32(hash: u64, value: u32) -> u64 {
    fnv1a_bytes(hash, &value.to_le_bytes())
}

#[inline]
fn fnv1a_str(hash: u64, s: &str) -> u64 {
    let hash = fnv1a_u64(hash, s.len() as u64);
    fnv1a_bytes(hash, s.as_bytes())
}

/// Static registry metadata for one row of `docs/ports/hyper-gamedev-suite/parity.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperParityRowSpec {
    pub id: u32,
    pub name: &'static str,
    pub domain: u8,
    pub canonical_sheet_id: &'static str,
    pub aliases: &'static [&'static str],
    pub schema_only_track_h: bool,
    pub owning_crate: &'static str,
    pub owning_module: &'static str,
}

/// Complete, exact 93-row registry covering `docs/ports/hyper-gamedev-suite/parity.json`
/// rows `1..=93` across Domains 1–14.
pub const HYPER_93_PARITY_REGISTRY: &[HyperParityRowSpec] = &[
    // =========================================================================
    // Domain 1: Movement, Camera, Traversal & Embodiment (rows 1..=7)
    // =========================================================================
    HyperParityRowSpec {
        id: 1,
        name: "Locomotion",
        domain: 1,
        canonical_sheet_id: "sheet_fps_locomotion",
        aliases: &[
            "sheet_1_locomotion",
            "sheet_01_locomotion",
            "sheet_locomotion",
            "sheet_fps_parkour",
            "sheet_fps_wingsuit_aerial",
            "sheet_w4_s3_locomotion",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-fps",
        owning_module: "locomotion",
    },
    HyperParityRowSpec {
        id: 2,
        name: "FirstPerson",
        domain: 1,
        canonical_sheet_id: "sheet_fps_first_person",
        aliases: &[
            "sheet_2_first_person",
            "sheet_02_first_person",
            "sheet_first_person",
            "sheet_fps_first_person_scene",
            "sheet_w4_s3_first_person",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-fps",
        owning_module: "first_person_scene",
    },
    HyperParityRowSpec {
        id: 3,
        name: "HyperFPS",
        domain: 1,
        canonical_sheet_id: "sheet_6_hyper_fps",
        aliases: &[
            "sheet_3_hyper_fps",
            "sheet_03_hyper_fps",
            "sheet_hyper_fps",
            "sheet_fps_hyper_fps_rig",
            "sheet_fps_weapon_rig",
            "sheet_w4_s3_hyper_fps",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-fps",
        owning_module: "hyper_fps_rig",
    },
    HyperParityRowSpec {
        id: 4,
        name: "SwimmingSystem",
        domain: 1,
        canonical_sheet_id: "sheet_sim_swimming",
        aliases: &[
            "sheet_4_swimming_system",
            "sheet_04_swimming_system",
            "sheet_swimming_system",
            "sheet_5_survival_vitals",
            "sheet_w4_s1_swimming",
            "sheet_w4_s1_vitals",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "vitals",
    },
    HyperParityRowSpec {
        id: 5,
        name: "Ragdoll",
        domain: 1,
        canonical_sheet_id: "sheet_fps_ragdoll",
        aliases: &[
            "sheet_5_ragdoll",
            "sheet_05_ragdoll",
            "sheet_ragdoll",
            "sheet_core_ragdoll",
            "sheet_w4_s3_ragdoll",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "ragdoll_reflex_motion",
    },
    HyperParityRowSpec {
        id: 6,
        name: "MountSystem",
        domain: 1,
        canonical_sheet_id: "sheet_16_mount_system",
        aliases: &[
            "sheet_6_mount_system",
            "sheet_06_mount_system",
            "sheet_mount_system",
            "sheet_16_world_interaction",
            "sheet_w4_s1_world_interaction",
            "sheet_w4_s1_mount",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "world_interaction",
    },
    HyperParityRowSpec {
        id: 7,
        name: "Teleport",
        domain: 1,
        canonical_sheet_id: "sheet_w3_s2_teleport",
        aliases: &[
            "sheet_7_teleport",
            "sheet_07_teleport",
            "sheet_teleport",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_teleport",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-rpg",
        owning_module: "building_survival",
    },
    // =========================================================================
    // Domain 2: Abilities, Attributes, Health & Progression (rows 8..=12)
    // =========================================================================
    HyperParityRowSpec {
        id: 8,
        name: "AbilitySystem",
        domain: 2,
        canonical_sheet_id: "sheet_4_hyper_abilities",
        aliases: &[
            "sheet_8_ability_system",
            "sheet_08_ability_system",
            "sheet_ability_system",
            "sheet_15_progression",
            "sheet_15_progression_abilities",
            "sheet_w4_s1_progression",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-abilities",
        owning_module: "lib",
    },
    HyperParityRowSpec {
        id: 9,
        name: "Attribute_System",
        domain: 2,
        canonical_sheet_id: "sheet_4_stat_modifiers",
        aliases: &[
            "sheet_9_attribute_system",
            "sheet_09_attribute_system",
            "sheet_attribute_system",
            "sheet_4_hyper_abilities",
            "sheet_5_survival_vitals",
            "sheet_w4_s1_attributes",
            "sheet_w4_s1_modifiers",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "modifiers",
    },
    HyperParityRowSpec {
        id: 10,
        name: "ActorHealth",
        domain: 2,
        canonical_sheet_id: "sheet_5_actor_health",
        aliases: &[
            "sheet_10_actor_health",
            "sheet_actor_health",
            "sheet_5_survival_vitals",
            "sheet_w4_s1_vitals",
            "sheet_w4_s1_actor_health",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "vitals",
    },
    HyperParityRowSpec {
        id: 11,
        name: "Level_Manager",
        domain: 2,
        canonical_sheet_id: "sheet_w3_s2_level_manager",
        aliases: &[
            "sheet_11_level_manager",
            "sheet_level_manager",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_4_stat_modifiers",
            "sheet_15_progression",
            "sheet_w4_s1_progression",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-rpg",
        owning_module: "progression",
    },
    HyperParityRowSpec {
        id: 12,
        name: "ClassSelection",
        domain: 2,
        canonical_sheet_id: "sheet_15_class_selection",
        aliases: &[
            "sheet_12_class_selection",
            "sheet_class_selection",
            "sheet_15_progression",
            "sheet_15_progression_abilities",
            "sheet_w4_s1_progression",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "progression",
    },
    // =========================================================================
    // Domain 3: Combat, Defense, Equipment & Attachments (rows 13..=18)
    // =========================================================================
    HyperParityRowSpec {
        id: 13,
        name: "CombatSystem",
        domain: 3,
        canonical_sheet_id: "sheet_7_combat_system",
        aliases: &[
            "sheet_13_combat_system",
            "sheet_combat_system",
            "sheet_fps_heroic_combat",
            "sheet_w4_s1_combat",
            "sheet_w4_s3_combat",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "combat_defense",
    },
    HyperParityRowSpec {
        id: 14,
        name: "DefenseSystem",
        domain: 3,
        canonical_sheet_id: "sheet_8_defense_system",
        aliases: &[
            "sheet_14_defense_system",
            "sheet_defense_system",
            "sheet_w4_s1_defense",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "combat_defense",
    },
    HyperParityRowSpec {
        id: 15,
        name: "Equipment_Manager",
        domain: 3,
        canonical_sheet_id: "sheet_1_equipment_manager",
        aliases: &[
            "sheet_15_equipment_manager",
            "sheet_equipment_manager",
            "sheet_1_inventory",
            "sheet_4_stat_modifiers",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_equipment",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-rpg",
        owning_module: "inventory",
    },
    HyperParityRowSpec {
        id: 16,
        name: "AttachmentSystem",
        domain: 3,
        canonical_sheet_id: "sheet_9_attachment_system",
        aliases: &[
            "sheet_16_attachment_system",
            "sheet_attachment_system",
            "sheet_fps_attachments",
            "sheet_w4_s3_attachments",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "combat_defense",
    },
    HyperParityRowSpec {
        id: 17,
        name: "LoadoutManager",
        domain: 3,
        canonical_sheet_id: "sheet_w3_s2_loadout_manager",
        aliases: &[
            "sheet_17_loadout_manager",
            "sheet_loadout_manager",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_loadout",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-rpg",
        owning_module: "perks_upgrades",
    },
    HyperParityRowSpec {
        id: 18,
        name: "TargetLocking",
        domain: 3,
        canonical_sheet_id: "sheet_fps_target_locking",
        aliases: &[
            "sheet_18_target_locking",
            "sheet_target_locking",
            "sheet_w4_s3_target_locking",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-abilities",
        owning_module: "targeting_interaction_autortfm",
    },
    // =========================================================================
    // Domain 4: Inventory, Crafting, Economy & Inspection (rows 19..=25)
    // =========================================================================
    HyperParityRowSpec {
        id: 19,
        name: "Inventory",
        domain: 4,
        canonical_sheet_id: "sheet_1_inventory",
        aliases: &[
            "sheet_19_inventory",
            "sheet_inventory",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_inventory",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "inventory",
    },
    HyperParityRowSpec {
        id: 20,
        name: "ItemAllocator",
        domain: 4,
        canonical_sheet_id: "sheet_w3_s2_item_allocator",
        aliases: &[
            "sheet_20_item_allocator",
            "sheet_item_allocator",
            "sheet_1_inventory",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_loot",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-rpg",
        owning_module: "loot",
    },
    HyperParityRowSpec {
        id: 21,
        name: "Rarity",
        domain: 4,
        canonical_sheet_id: "sheet_w3_s2_rarity",
        aliases: &[
            "sheet_21_rarity",
            "sheet_rarity",
            "sheet_1_inventory",
            "sheet_w3_s2_hyper_rpg_oracle",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-rpg",
        owning_module: "hyper_items",
    },
    HyperParityRowSpec {
        id: 22,
        name: "Crafting",
        domain: 4,
        canonical_sheet_id: "sheet_2_crafting",
        aliases: &[
            "sheet_22_crafting",
            "sheet_crafting",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_crafting",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "crafting",
    },
    HyperParityRowSpec {
        id: 23,
        name: "Vendor",
        domain: 4,
        canonical_sheet_id: "sheet_w3_s2_vendor",
        aliases: &[
            "sheet_23_vendor",
            "sheet_vendor",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_social_economy",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "social_economy",
    },
    HyperParityRowSpec {
        id: 24,
        name: "InspectionSystem",
        domain: 4,
        canonical_sheet_id: "sheet_18_inspection_system",
        aliases: &[
            "sheet_24_inspection_system",
            "sheet_inspection_system",
            "sheet_18_exploration_media",
            "sheet_w4_s1_exploration",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "exploration_media",
    },
    HyperParityRowSpec {
        id: 25,
        name: "UnlockSystem",
        domain: 4,
        canonical_sheet_id: "sheet_2_unlock_system",
        aliases: &[
            "sheet_25_unlock_system",
            "sheet_unlock_system",
            "sheet_2_crafting",
            "sheet_15_progression_abilities",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_unlock",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "crafting",
    },
    // =========================================================================
    // Domain 5: Quests, Dialogue, Narrative & Codex (rows 26..=32)
    // =========================================================================
    HyperParityRowSpec {
        id: 26,
        name: "QuestManager",
        domain: 5,
        canonical_sheet_id: "sheet_w3_s2_quest_manager",
        aliases: &[
            "sheet_26_quest_manager",
            "sheet_quest_manager",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_quest",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-rpg",
        owning_module: "quest",
    },
    HyperParityRowSpec {
        id: 27,
        name: "DialogueSystem",
        domain: 5,
        canonical_sheet_id: "sheet_sim_dialogue_system",
        aliases: &[
            "sheet_27_dialogue_system",
            "sheet_dialogue_system",
            "sheet_w4_s1_dialogue",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "narrative_orchestrator",
    },
    HyperParityRowSpec {
        id: 28,
        name: "World_Dialogue",
        domain: 5,
        canonical_sheet_id: "sheet_sim_world_dialogue",
        aliases: &[
            "sheet_28_world_dialogue",
            "sheet_world_dialogue",
            "sheet_w4_s1_world_dialogue",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "narrative_orchestrator",
    },
    HyperParityRowSpec {
        id: 29,
        name: "VisualNovelSystem",
        domain: 5,
        canonical_sheet_id: "sheet_18_visual_novel",
        aliases: &[
            "sheet_29_visual_novel_system",
            "sheet_visual_novel_system",
            "sheet_18_exploration_media",
            "sheet_w4_s1_exploration",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "exploration_media",
    },
    HyperParityRowSpec {
        id: 30,
        name: "NarrativeOrchestrator",
        domain: 5,
        canonical_sheet_id: "sheet_10_narrative_orchestrator",
        aliases: &[
            "sheet_30_narrative_orchestrator",
            "sheet_narrative_orchestrator",
            "sheet_10_narrative",
            "sheet_w4_s1_narrative",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "narrative_orchestrator",
    },
    HyperParityRowSpec {
        id: 31,
        name: "DatabankSystem",
        domain: 5,
        canonical_sheet_id: "sheet_18_databank_system",
        aliases: &[
            "sheet_31_databank_system",
            "sheet_databank_system",
            "sheet_18_exploration_media",
            "sheet_w4_s1_exploration",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "exploration_media",
    },
    HyperParityRowSpec {
        id: 32,
        name: "Guide_System",
        domain: 5,
        canonical_sheet_id: "sheet_18_guide_system",
        aliases: &[
            "sheet_32_guide_system",
            "sheet_guide_system",
            "sheet_w4_s1_exploration",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "exploration_media",
    },
    // =========================================================================
    // Domain 6: AI, NPC Society, Companions & Perception (rows 33..=38)
    // =========================================================================
    HyperParityRowSpec {
        id: 33,
        name: "AI",
        domain: 6,
        canonical_sheet_id: "sheet_ai_core",
        aliases: &[
            "sheet_33_ai",
            "sheet_ai",
            "sheet_ai_athena",
            "sheet_ai_utility_blackboard",
            "sheet_ai_statetree_smartobjects",
            "sheet_ai_encounter_director",
            "sheet_ai_goap_htn",
            "sheet_w4_s2_ai",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-ai",
        owning_module: "athena_ecs",
    },
    HyperParityRowSpec {
        id: 34,
        name: "NPCBehaviorSystem",
        domain: 6,
        canonical_sheet_id: "sheet_ai_npc_behavior",
        aliases: &[
            "sheet_34_npc_behavior_system",
            "sheet_npc_behavior_system",
            "sheet_ai_living_routines",
            "sheet_ai_statetree_smartobjects",
            "sheet_17_npc_society",
            "sheet_w4_s2_npc_behavior",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-ai",
        owning_module: "living_routines",
    },
    HyperParityRowSpec {
        id: 35,
        name: "CompanionSystem",
        domain: 6,
        canonical_sheet_id: "sheet_ai_companion",
        aliases: &[
            "sheet_35_companion_system",
            "sheet_companion_system",
            "sheet_ai_companion_system",
            "sheet_17_npc_society",
            "sheet_w4_s2_companion",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-ai",
        owning_module: "companion",
    },
    HyperParityRowSpec {
        id: 36,
        name: "Perception",
        domain: 6,
        canonical_sheet_id: "sheet_ai_perception",
        aliases: &[
            "sheet_36_perception",
            "sheet_perception",
            "sheet_ai_perception_memory",
            "sheet_17_npc_society",
            "sheet_w4_s2_perception",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-ai",
        owning_module: "perception",
    },
    HyperParityRowSpec {
        id: 37,
        name: "TeamAffiliation",
        domain: 6,
        canonical_sheet_id: "sheet_ai_team_affiliation",
        aliases: &[
            "sheet_37_team_affiliation",
            "sheet_team_affiliation",
            "sheet_17_npc_society",
            "sheet_w4_s2_team_affiliation",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "npc_society",
    },
    HyperParityRowSpec {
        id: 38,
        name: "Memory",
        domain: 6,
        canonical_sheet_id: "sheet_ai_memory",
        aliases: &[
            "sheet_38_memory",
            "sheet_memory",
            "sheet_ai_perception_memory",
            "sheet_w4_s2_memory",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-ai",
        owning_module: "blackboard",
    },
    // =========================================================================
    // Domain 7: Interaction, Security, Building & Homestead (rows 39..=46)
    // =========================================================================
    HyperParityRowSpec {
        id: 39,
        name: "Interaction",
        domain: 7,
        canonical_sheet_id: "sheet_16_interaction",
        aliases: &[
            "sheet_39_interaction",
            "sheet_interaction",
            "sheet_16_world_interaction",
            "sheet_w4_s1_world_interaction",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_interaction",
    },
    HyperParityRowSpec {
        id: 40,
        name: "LockSystem",
        domain: 7,
        canonical_sheet_id: "sheet_13_lock_system",
        aliases: &[
            "sheet_40_lock_system",
            "sheet_lock_system",
            "sheet_13_security",
            "sheet_w4_s1_security",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "security",
    },
    HyperParityRowSpec {
        id: 41,
        name: "LockpickSystem",
        domain: 7,
        canonical_sheet_id: "sheet_13_lockpick_system",
        aliases: &[
            "sheet_41_lockpick_system",
            "sheet_lockpick_system",
            "sheet_13_lock_system",
            "sheet_13_security",
            "sheet_w4_s1_security",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "security",
    },
    HyperParityRowSpec {
        id: 42,
        name: "BuildingSystem",
        domain: 7,
        canonical_sheet_id: "sheet_3_building_snap",
        aliases: &[
            "sheet_42_building_system",
            "sheet_building_system",
            "sheet_w4_s1_building",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "building",
    },
    HyperParityRowSpec {
        id: 43,
        name: "Environment_Building",
        domain: 7,
        canonical_sheet_id: "sheet_3_environment_building",
        aliases: &[
            "sheet_43_environment_building",
            "sheet_environment_building",
            "sheet_3_building_snap",
            "sheet_w4_s1_building",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "building",
    },
    HyperParityRowSpec {
        id: 44,
        name: "FarmingSystem",
        domain: 7,
        canonical_sheet_id: "sheet_16_farming_system",
        aliases: &[
            "sheet_44_farming_system",
            "sheet_farming_system",
            "sheet_w4_s1_farming",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "world_interaction",
    },
    HyperParityRowSpec {
        id: 45,
        name: "Fishing",
        domain: 7,
        canonical_sheet_id: "sheet_16_fishing",
        aliases: &[
            "sheet_45_fishing",
            "sheet_fishing",
            "sheet_w4_s1_fishing",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "world_interaction",
    },
    HyperParityRowSpec {
        id: 46,
        name: "TreeCutting",
        domain: 7,
        canonical_sheet_id: "sheet_16_tree_cutting",
        aliases: &[
            "sheet_46_tree_cutting",
            "sheet_tree_cutting",
            "sheet_16_world_interaction",
            "sheet_w4_s1_tree_cutting",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "world_interaction",
    },
    // =========================================================================
    // Domain 8: World Environment, Maps, Regions & Power (rows 47..=55)
    // =========================================================================
    HyperParityRowSpec {
        id: 47,
        name: "TimeManager",
        domain: 8,
        canonical_sheet_id: "sheet_14_time_manager",
        aliases: &[
            "sheet_47_time_manager",
            "sheet_time_manager",
            "sheet_14_world_env",
            "sheet_14_time_weather_regions",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 48,
        name: "DayNightCycle",
        domain: 8,
        canonical_sheet_id: "sheet_14_day_night_cycle",
        aliases: &[
            "sheet_48_day_night_cycle",
            "sheet_day_night_cycle",
            "sheet_14_world_env",
            "sheet_14_time_weather_regions",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 49,
        name: "WeatherManager",
        domain: 8,
        canonical_sheet_id: "sheet_14_weather_manager",
        aliases: &[
            "sheet_49_weather_manager",
            "sheet_weather_manager",
            "sheet_14_world_env",
            "sheet_14_time_weather_regions",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 50,
        name: "MapSystem",
        domain: 8,
        canonical_sheet_id: "sheet_14_map_system",
        aliases: &[
            "sheet_50_map_system",
            "sheet_map_system",
            "sheet_14_world_env",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 51,
        name: "MapManagement",
        domain: 8,
        canonical_sheet_id: "sheet_14_map_management",
        aliases: &[
            "sheet_51_map_management",
            "sheet_map_management",
            "sheet_14_world_env",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 52,
        name: "LevelInstanceManager",
        domain: 8,
        canonical_sheet_id: "sheet_14_level_instance_manager",
        aliases: &[
            "sheet_52_level_instance_manager",
            "sheet_level_instance_manager",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "sector_loader",
    },
    HyperParityRowSpec {
        id: 53,
        name: "RegionManager",
        domain: 8,
        canonical_sheet_id: "sheet_14_region_manager",
        aliases: &[
            "sheet_53_region_manager",
            "sheet_region_manager",
            "sheet_14_world_env",
            "sheet_14_time_weather_regions",
            "sheet_w4_s1_world_env",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 54,
        name: "PowerManagment",
        domain: 8,
        canonical_sheet_id: "sheet_14_power_managment",
        aliases: &[
            "sheet_54_power_managment",
            "sheet_54_power_management",
            "sheet_power_managment",
            "sheet_power_management",
            "PowerManagement",
            "sheet_14_world_env",
            "sheet_w4_s1_power",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "world_env",
    },
    HyperParityRowSpec {
        id: 55,
        name: "MeshToActorSwapSystem",
        domain: 8,
        canonical_sheet_id: "sheet_core_mesh_actor_swap",
        aliases: &[
            "sheet_55_mesh_to_actor_swap_system",
            "sheet_mesh_to_actor_swap_system",
            "sheet_mesh_actor_swap",
            "sheet_w4_s3_mesh_swap",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "mesh_actor_swap",
    },
    // =========================================================================
    // Domain 9: UI, Prompts, Outliner, Audio & Loading (rows 56..=64)
    // =========================================================================
    HyperParityRowSpec {
        id: 56,
        name: "UI",
        domain: 9,
        canonical_sheet_id: "sheet_18_ui",
        aliases: &[
            "sheet_56_ui",
            "sheet_ui",
            "sheet_w4_s1_ui",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "ui_layout",
    },
    HyperParityRowSpec {
        id: 57,
        name: "MainMenu",
        domain: 9,
        canonical_sheet_id: "sheet_18_main_menu",
        aliases: &[
            "sheet_57_main_menu",
            "sheet_main_menu",
            "sheet_w4_s1_ui",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "ui_layout",
    },
    HyperParityRowSpec {
        id: 58,
        name: "Information_Prompt",
        domain: 9,
        canonical_sheet_id: "sheet_18_information_prompt",
        aliases: &[
            "sheet_58_information_prompt",
            "sheet_information_prompt",
            "sheet_w4_s1_ui",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "ui_layout",
    },
    HyperParityRowSpec {
        id: 59,
        name: "InputPromptRenderer",
        domain: 9,
        canonical_sheet_id: "sheet_18_input_prompt_renderer",
        aliases: &[
            "sheet_59_input_prompt_renderer",
            "sheet_input_prompt_renderer",
            "sheet_w4_s1_ui",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "mounted_input",
    },
    HyperParityRowSpec {
        id: 60,
        name: "Outliner_System",
        domain: 9,
        canonical_sheet_id: "sheet_render_outliner",
        aliases: &[
            "sheet_60_outliner_system",
            "sheet_outliner_system",
            "sheet_w4_s3_outliner",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-player",
        owning_module: "hyper",
    },
    HyperParityRowSpec {
        id: 61,
        name: "PingSystem",
        domain: 9,
        canonical_sheet_id: "sheet_19_ping_system",
        aliases: &["sheet_61_ping_system", "sheet_ping_system"],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    HyperParityRowSpec {
        id: 62,
        name: "FootstepSystem",
        domain: 9,
        canonical_sheet_id: "sheet_audio_footsteps",
        aliases: &[
            "sheet_62_footstep_system",
            "sheet_footstep_system",
            "sheet_w4_s3_footsteps",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-audio",
        owning_module: "spatial3d",
    },
    HyperParityRowSpec {
        id: 63,
        name: "BackgroundMusicSystem",
        domain: 9,
        canonical_sheet_id: "sheet_18_background_music",
        aliases: &[
            "sheet_63_background_music_system",
            "sheet_background_music_system",
            "sheet_18_exploration_media",
            "sheet_w4_s1_exploration",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "exploration_media",
    },
    HyperParityRowSpec {
        id: 64,
        name: "HyperLoadingScreen",
        domain: 9,
        canonical_sheet_id: "sheet_18_hyper_loading_screen",
        aliases: &[
            "sheet_64_hyper_loading_screen",
            "sheet_hyper_loading_screen",
            "sheet_w4_s1_ui",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "ui_layout",
    },
    // =========================================================================
    // Domain 10: Persistence, Save & Respawn (rows 65..=68)
    // =========================================================================
    HyperParityRowSpec {
        id: 65,
        name: "Save",
        domain: 10,
        canonical_sheet_id: "sheet_w3_s2_save",
        aliases: &[
            "sheet_65_save",
            "sheet_save",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_w4_s1_save",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-rpg",
        owning_module: "save",
    },
    HyperParityRowSpec {
        id: 66,
        name: "HyperGlobalSaveSystemPlugin",
        domain: 10,
        canonical_sheet_id: "sheet_w3_s2_global_save",
        aliases: &[
            "sheet_66_hyper_global_save_system_plugin",
            "sheet_hyper_global_save_system_plugin",
            "sheet_w4_s1_save",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "lib",
    },
    HyperParityRowSpec {
        id: 67,
        name: "Respawn",
        domain: 10,
        canonical_sheet_id: "sheet_19_respawn",
        aliases: &[
            "sheet_67_respawn",
            "sheet_respawn",
            "sheet_w4_s1_respawn",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    HyperParityRowSpec {
        id: 68,
        name: "RespawnActorManager",
        domain: 10,
        canonical_sheet_id: "sheet_19_respawn_actor_manager",
        aliases: &[
            "sheet_68_respawn_actor_manager",
            "sheet_respawn_actor_manager",
            "sheet_w4_s1_respawn",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    // =========================================================================
    // Domain 11: Multiplayer, Sessions, Replication, Chat & Guilds (rows 69..=75)
    // =========================================================================
    HyperParityRowSpec {
        id: 69,
        name: "OnlineMultiplayerFramework",
        domain: 11,
        canonical_sheet_id: "sheet_19_online_multiplayer",
        aliases: &[
            "sheet_69_online_multiplayer_framework",
            "sheet_online_multiplayer_framework",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-net",
        owning_module: "repgraph_netprediction",
    },
    HyperParityRowSpec {
        id: 70,
        name: "HyperOnlineIntegration",
        domain: 11,
        canonical_sheet_id: "sheet_19_hyper_online_integration",
        aliases: &[
            "sheet_70_hyper_online_integration",
            "sheet_hyper_online_integration",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-net",
        owning_module: "survival_server",
    },
    HyperParityRowSpec {
        id: 71,
        name: "SessionManager",
        domain: 11,
        canonical_sheet_id: "sheet_19_session_manager",
        aliases: &["sheet_71_session_manager", "sheet_session_manager"],
        schema_only_track_h: false,
        owning_crate: "foreplay-net",
        owning_module: "relay",
    },
    HyperParityRowSpec {
        id: 72,
        name: "PlayerManager",
        domain: 11,
        canonical_sheet_id: "sheet_19_player_manager",
        aliases: &["sheet_72_player_manager", "sheet_player_manager"],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    HyperParityRowSpec {
        id: 73,
        name: "ReplicationSubSystem",
        domain: 11,
        canonical_sheet_id: "sheet_19_replication_subsystem",
        aliases: &[
            "sheet_73_replication_sub_system",
            "sheet_replication_sub_system",
            "sheet_replication_subsystem",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-net",
        owning_module: "causal_delta_sync",
    },
    HyperParityRowSpec {
        id: 74,
        name: "ChatSystem",
        domain: 11,
        canonical_sheet_id: "sheet_19_chat_system",
        aliases: &[
            "sheet_74_chat_system",
            "sheet_chat_system",
            "sheet_19_multiplayer_ops",
            "sheet_w4_s1_multiplayer",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    HyperParityRowSpec {
        id: 75,
        name: "GuildManager",
        domain: 11,
        canonical_sheet_id: "sheet_19_guild_manager",
        aliases: &[
            "sheet_75_guild_manager",
            "sheet_guild_manager",
            "sheet_19_multiplayer_ops",
            "sheet_w4_s1_multiplayer",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    // =========================================================================
    // Domain 12: Core Framework, Tags, Flows & Console (rows 76..=86)
    // =========================================================================
    HyperParityRowSpec {
        id: 76,
        name: "EventTrigger",
        domain: 12,
        canonical_sheet_id: "sheet_16_event_trigger",
        aliases: &[
            "sheet_76_event_trigger",
            "sheet_event_trigger",
            "sheet_w4_s1_events",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "events",
    },
    HyperParityRowSpec {
        id: 77,
        name: "SequenceManager",
        domain: 12,
        canonical_sheet_id: "sheet_core_sequence_manager",
        aliases: &[
            "sheet_77_sequence_manager",
            "sheet_sequence_manager",
            "sheet_w4_s3_sequence",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "camera_rig",
    },
    HyperParityRowSpec {
        id: 78,
        name: "AvatarContext",
        domain: 12,
        canonical_sheet_id: "sheet_15_avatar_context",
        aliases: &[
            "sheet_78_avatar_context",
            "sheet_avatar_context",
            "sheet_15_progression",
            "sheet_w4_s1_progression",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "progression",
    },
    HyperParityRowSpec {
        id: 79,
        name: "GameModeSystem",
        domain: 12,
        canonical_sheet_id: "sheet_19_game_mode_system",
        aliases: &[
            "sheet_79_game_mode_system",
            "sheet_game_mode_system",
            "sheet_19_multiplayer_ops",
            "sheet_w4_s1_multiplayer",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    HyperParityRowSpec {
        id: 80,
        name: "SelectionFlow",
        domain: 12,
        canonical_sheet_id: "sheet_15_selection_flow",
        aliases: &[
            "sheet_80_selection_flow",
            "sheet_selection_flow",
            "sheet_15_progression",
            "sheet_w4_s1_progression",
        ],
        schema_only_track_h: true,
        owning_crate: "foreplay-sim",
        owning_module: "progression",
    },
    HyperParityRowSpec {
        id: 81,
        name: "GameplayTags",
        domain: 12,
        canonical_sheet_id: "sheet_core_gameplay_tags",
        aliases: &[
            "sheet_81_gameplay_tags",
            "sheet_gameplay_tags",
            "sheet_4_hyper_abilities",
            "sheet_w4_s1_tags",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-abilities",
        owning_module: "lib",
    },
    HyperParityRowSpec {
        id: 82,
        name: "TagMapper",
        domain: 12,
        canonical_sheet_id: "sheet_core_tag_mapper",
        aliases: &[
            "sheet_82_tag_mapper",
            "sheet_tag_mapper",
            "sheet_w4_s1_tags",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "tag_mapper",
    },
    HyperParityRowSpec {
        id: 83,
        name: "Generic",
        domain: 12,
        canonical_sheet_id: "sheet_core_generic",
        aliases: &["sheet_83_generic", "sheet_generic", "sheet_w4_s1_generic"],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "classdb",
    },
    HyperParityRowSpec {
        id: 84,
        name: "ActorIdentifier",
        domain: 12,
        canonical_sheet_id: "sheet_core_actor_identifier",
        aliases: &[
            "sheet_84_actor_identifier",
            "sheet_actor_identifier",
            "sheet_w4_s1_ids",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "ids",
    },
    HyperParityRowSpec {
        id: 85,
        name: "Console_Command_Manager",
        domain: 12,
        canonical_sheet_id: "sheet_19_console_command_manager",
        aliases: &[
            "sheet_85_console_command_manager",
            "sheet_console_command_manager",
            "sheet_19_multiplayer_ops",
            "sheet_w4_s1_multiplayer",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-sim",
        owning_module: "multiplayer_ops",
    },
    HyperParityRowSpec {
        id: 86,
        name: "GameVersion",
        domain: 12,
        canonical_sheet_id: "sheet_core_game_version",
        aliases: &[
            "sheet_86_game_version",
            "sheet_game_version",
            "sheet_w4_s1_version",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-player",
        owning_module: "hyper",
    },
    // =========================================================================
    // Domain 13: Pooling, Proximity & Performance Optimization (rows 87..=92)
    // =========================================================================
    HyperParityRowSpec {
        id: 87,
        name: "ObjectPool",
        domain: 13,
        canonical_sheet_id: "sheet_core_object_pool",
        aliases: &[
            "sheet_87_object_pool",
            "sheet_object_pool",
            "sheet_w4_s3_object_pool",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "object_pool",
    },
    HyperParityRowSpec {
        id: 88,
        name: "PeriodicPlayerDistanceChecker",
        domain: 13,
        canonical_sheet_id: "sheet_ai_periodic_distance",
        aliases: &[
            "sheet_88_periodic_player_distance_checker",
            "sheet_periodic_player_distance_checker",
            "sheet_w4_s2_proximity",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-ai",
        owning_module: "perception",
    },
    HyperParityRowSpec {
        id: 89,
        name: "PlayerProximity",
        domain: 13,
        canonical_sheet_id: "sheet_ai_player_proximity",
        aliases: &[
            "sheet_89_player_proximity",
            "sheet_player_proximity",
            "sheet_w4_s2_proximity",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-ai",
        owning_module: "perception",
    },
    HyperParityRowSpec {
        id: 90,
        name: "Performance",
        domain: 13,
        canonical_sheet_id: "sheet_core_performance",
        aliases: &[
            "sheet_90_performance",
            "sheet_performance",
            "sheet_w4_s3_performance",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "gpu_traffic_tiers",
    },
    HyperParityRowSpec {
        id: 91,
        name: "HyperPSOPrecaching",
        domain: 13,
        canonical_sheet_id: "sheet_render_pso_precaching",
        aliases: &[
            "sheet_91_hyper_pso_precaching",
            "sheet_hyper_pso_precaching",
            "sheet_w4_s3_pso_precaching",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-player",
        owning_module: "hyper",
    },
    HyperParityRowSpec {
        id: 92,
        name: "HyperInstanceOptimizer",
        domain: 13,
        canonical_sheet_id: "sheet_core_instance_optimizer",
        aliases: &[
            "sheet_92_hyper_instance_optimizer",
            "sheet_hyper_instance_optimizer",
            "sheet_w4_s3_instance_optimizer",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-core",
        owning_module: "ue59_world_cameras_mass",
    },
    // =========================================================================
    // Domain 14: Editor AI Bridge (row 93)
    // =========================================================================
    HyperParityRowSpec {
        id: 93,
        name: "HyperAIStudioLite",
        domain: 14,
        canonical_sheet_id: "sheet_11_hyper_ai_studio_lite",
        aliases: &[
            "sheet_93_hyper_ai_studio_lite",
            "sheet_hyper_ai_studio_lite",
            "sheet_w4_s2_ai_studio",
        ],
        schema_only_track_h: false,
        owning_crate: "foreplay-harness",
        owning_module: "hyper_ai_bridge",
    },
];

/// Looks up a static registry row by its 1-based `parity.json` row ID (`1..=93`).
#[must_use]
pub fn lookup_row_spec(row_id: u32) -> Option<&'static HyperParityRowSpec> {
    if row_id == 0 || (row_id as usize) > HYPER_93_PARITY_REGISTRY.len() {
        return None;
    }
    let spec = &HYPER_93_PARITY_REGISTRY[(row_id - 1) as usize];
    if spec.id == row_id {
        Some(spec)
    } else {
        HYPER_93_PARITY_REGISTRY.iter().find(|r| r.id == row_id)
    }
}

/// Looks up a static registry row by its exact (case-insensitive) `parity.json` row name.
#[must_use]
pub fn lookup_row_spec_by_name(name: &str) -> Option<&'static HyperParityRowSpec> {
    let trimmed = name.trim();
    HYPER_93_PARITY_REGISTRY
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case(trimmed))
}

fn strip_wave_slice_prefix(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix('w') {
        let after_w = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        if after_w.len() < rest.len()
            && let Some(after_us) = after_w.strip_prefix("_s")
        {
            let after_s = after_us.trim_start_matches(|c: char| c.is_ascii_digit());
            if after_s.len() < after_us.len()
                && let Some(tail) = after_s.strip_prefix('_')
            {
                return tail;
            }
        }
    }
    s
}

fn strip_sheet_header(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let without_sheet = lower.strip_prefix("sheet_").unwrap_or(lower.as_str());
    let without_wave = strip_wave_slice_prefix(without_sheet);
    let after_digits = without_wave.trim_start_matches(|c: char| c.is_ascii_digit());
    let stripped = if after_digits.len() < without_wave.len() {
        after_digits.strip_prefix('_').unwrap_or(without_wave)
    } else {
        without_wave
    };
    stripped.to_string()
}

fn alnum_lower(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

const DOMAIN_SHEET_PREFIXES: &[&str] = &[
    "sim_", "ai_", "fps_", "core_", "rpg_", "net_", "audio_", "render_", "harness_",
];

/// Resolves a canonical sheet ID, legacy alias, Wave 4 slice sheet ID, or row name
/// into all matching sorted, deduplicated `parity.json` row IDs (`1..=93`).
///
/// Supports both 1:1 mappings (e.g. `"sheet_6_hyper_fps"` -> `[3]`) and composite
/// multi-row oracle sheets (e.g. `"sheet_4_hyper_abilities"` -> `[8, 9, 81]`,
/// `"sheet_w3_s2_hyper_rpg_oracle"` -> `[7, 11, 15, 17, 19, 20, 21, 22, 23, 25, 26, 65]`).
#[must_use]
pub fn resolve_sheet_to_row_ids(sheet_id: &str) -> Vec<u32> {
    let trimmed = sheet_id.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Pass 1: exact (case-insensitive) match against canonical_sheet_id or declared aliases.
    let mut matched = BTreeSet::new();
    for spec in HYPER_93_PARITY_REGISTRY {
        if spec.canonical_sheet_id.eq_ignore_ascii_case(trimmed)
            || spec
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(trimmed))
        {
            matched.insert(spec.id);
        }
    }
    if !matched.is_empty() {
        return matched.into_iter().collect();
    }

    // Pass 2: normalized name match after stripping optional `sheet_`, `w<N>_s<M>_`, and `<N>_`.
    let stripped = strip_sheet_header(trimmed);
    let norm_a = alnum_lower(&stripped);
    if !norm_a.is_empty() {
        for spec in HYPER_93_PARITY_REGISTRY {
            let spec_norm = alnum_lower(spec.name);
            if norm_a == spec_norm || (spec.id == 54 && norm_a == "powermanagement") {
                matched.insert(spec.id);
            }
        }
        if !matched.is_empty() {
            return matched.into_iter().collect();
        }
    }

    // Pass 3: strip one optional crate-domain prefix (`sim_`, `ai_`, `fps_`, ...) and re-match.
    for prefix in DOMAIN_SHEET_PREFIXES {
        if let Some(after_domain) = stripped.strip_prefix(prefix) {
            let norm_b = alnum_lower(after_domain);
            if norm_b.is_empty() {
                continue;
            }
            for spec in HYPER_93_PARITY_REGISTRY {
                let spec_norm = alnum_lower(spec.name);
                if norm_b == spec_norm || (spec.id == 54 && norm_b == "powermanagement") {
                    matched.insert(spec.id);
                }
            }
            if !matched.is_empty() {
                return matched.into_iter().collect();
            }
        }
    }

    Vec::new()
}

/// Per-row status inside a [`Hyper93AuditMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowAuditStatus {
    Passed,
    Diverged,
    MissingActual,
    ParseError,
    SchemaOnly,
    Pending,
}

impl RowAuditStatus {
    /// Stable lowercase identifier for deterministic hashing and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Diverged => "diverged",
            Self::MissingActual => "missing_actual",
            Self::ParseError => "parse_error",
            Self::SchemaOnly => "schema_only",
            Self::Pending => "pending",
        }
    }
}

impl fmt::Display for RowAuditStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One row of the read-only 93-row audit matrix.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hyper93RowAuditEntry {
    pub id: u32,
    pub name: String,
    pub domain: u8,
    pub parity_json_status: String,
    pub canonical_sheet_id: String,
    pub schema_only_track_h: bool,
    pub owning_crate: String,
    pub owning_module: String,
    pub audit_status: RowAuditStatus,
    pub matched_sheets: Vec<String>,
    pub covered_by_harness: bool,
}

/// Complete, read-only 93-row parity audit matrix cross-validated against `parity.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hyper93AuditMatrix {
    pub schema_version: u32,
    pub total: usize,
    pub passed: usize,
    pub diverged: usize,
    pub missing_actual: usize,
    pub parse_errors: usize,
    /// Total rows flagged as `schema_only_track_h == true` on Track H.
    pub schema_only: usize,
    pub pending: usize,
    /// Total rows exercised by at least one trace entry in the supplied batch report.
    pub covered_by_harness: usize,
    pub domain_totals: BTreeMap<u8, usize>,
    pub unmapped_report_sheets: Vec<String>,
    pub rows: Vec<Hyper93RowAuditEntry>,
    pub matrix_digest: u64,
}

impl Hyper93AuditMatrix {
    /// Computes a deterministic 64-bit FNV-1a digest over all matrix fields
    /// (excluding `matrix_digest`).
    #[must_use]
    pub fn compute_matrix_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_u32(h, self.schema_version);
        h = fnv1a_u64(h, self.total as u64);
        h = fnv1a_u64(h, self.passed as u64);
        h = fnv1a_u64(h, self.diverged as u64);
        h = fnv1a_u64(h, self.missing_actual as u64);
        h = fnv1a_u64(h, self.parse_errors as u64);
        h = fnv1a_u64(h, self.schema_only as u64);
        h = fnv1a_u64(h, self.pending as u64);
        h = fnv1a_u64(h, self.covered_by_harness as u64);

        h = fnv1a_u64(h, self.domain_totals.len() as u64);
        for (&domain, &count) in &self.domain_totals {
            h = fnv1a_bytes(h, &[domain]);
            h = fnv1a_u64(h, count as u64);
        }

        let unmapped: BTreeSet<&str> = self
            .unmapped_report_sheets
            .iter()
            .map(String::as_str)
            .collect();
        h = fnv1a_u64(h, unmapped.len() as u64);
        for s in unmapped {
            h = fnv1a_str(h, s);
        }

        let mut sorted_rows: Vec<&Hyper93RowAuditEntry> = self.rows.iter().collect();
        sorted_rows.sort_by_key(|r| r.id);
        h = fnv1a_u64(h, sorted_rows.len() as u64);
        for row in sorted_rows {
            h = fnv1a_u32(h, row.id);
            h = fnv1a_str(h, &row.name);
            h = fnv1a_bytes(h, &[row.domain]);
            h = fnv1a_str(h, &row.parity_json_status);
            h = fnv1a_str(h, &row.canonical_sheet_id);
            h = fnv1a_bytes(h, &[u8::from(row.schema_only_track_h)]);
            h = fnv1a_str(h, &row.owning_crate);
            h = fnv1a_str(h, &row.owning_module);
            h = fnv1a_str(h, row.audit_status.as_str());
            h = fnv1a_bytes(h, &[u8::from(row.covered_by_harness)]);
            let sheets: BTreeSet<&str> = row.matched_sheets.iter().map(String::as_str).collect();
            h = fnv1a_u64(h, sheets.len() as u64);
            for sheet in sheets {
                h = fnv1a_str(h, sheet);
            }
        }
        h
    }

    /// Serializes this audit matrix to deterministic canonical JSON.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        let mut canonical = self.clone();
        canonical.rows.sort_by_key(|r| r.id);
        for row in &mut canonical.rows {
            let dedup: BTreeSet<String> = row.matched_sheets.drain(..).collect();
            row.matched_sheets = dedup.into_iter().collect();
        }
        let unmapped: BTreeSet<String> = canonical.unmapped_report_sheets.drain(..).collect();
        canonical.unmapped_report_sheets = unmapped.into_iter().collect();
        canonical.matrix_digest = canonical.compute_matrix_digest();
        serde_json::to_string(&canonical)
    }
}

#[derive(Debug, Deserialize)]
struct ParityJsonDocument {
    rows: Vec<ParityJsonRow>,
}

#[derive(Debug, Deserialize)]
struct ParityJsonRow {
    id: u32,
    name: String,
    domain: u8,
    #[serde(default)]
    status: String,
}

/// Builds a deterministic, strictly read-only 93-row [`Hyper93AuditMatrix`] from
/// `docs/ports/hyper-gamedev-suite/parity.json` and an optional [`HyperBatchOracleReport`].
///
/// Cross-validates that `parity.json` contains all 93 rows matching IDs `1..=93`, exact
/// names, and exact domain numbers in [`HYPER_93_PARITY_REGISTRY`]. Never writes to
/// `parity.json`.
pub fn build_parity_93_audit_matrix(
    parity_json_path: &Path,
    report: Option<&HyperBatchOracleReport>,
) -> Result<Hyper93AuditMatrix, BatchOracleError> {
    let raw = fs::read_to_string(parity_json_path).map_err(|source| BatchOracleError::Io {
        path: parity_json_path.to_path_buf(),
        source,
    })?;
    let doc: ParityJsonDocument =
        serde_json::from_str(&raw).map_err(|err| BatchOracleError::Json {
            path: parity_json_path.to_path_buf(),
            message: err.to_string(),
        })?;

    if doc.rows.len() != HYPER_93_ROW_COUNT {
        return Err(BatchOracleError::Json {
            path: parity_json_path.to_path_buf(),
            message: format!(
                "expected exactly {HYPER_93_ROW_COUNT} rows in parity.json, found {}",
                doc.rows.len()
            ),
        });
    }

    let mut parity_by_id: BTreeMap<u32, &ParityJsonRow> = BTreeMap::new();
    for row in &doc.rows {
        if row.id == 0 || (row.id as usize) > HYPER_93_ROW_COUNT {
            return Err(BatchOracleError::Json {
                path: parity_json_path.to_path_buf(),
                message: format!("row id {} outside 1..={HYPER_93_ROW_COUNT}", row.id),
            });
        }
        if parity_by_id.insert(row.id, row).is_some() {
            return Err(BatchOracleError::Json {
                path: parity_json_path.to_path_buf(),
                message: format!("duplicate row id {} in parity.json", row.id),
            });
        }
    }

    for spec in HYPER_93_PARITY_REGISTRY {
        let Some(prow) = parity_by_id.get(&spec.id) else {
            return Err(BatchOracleError::Json {
                path: parity_json_path.to_path_buf(),
                message: format!("missing required parity.json row id {}", spec.id),
            });
        };
        if prow.name != spec.name {
            return Err(BatchOracleError::Json {
                path: parity_json_path.to_path_buf(),
                message: format!(
                    "row {} name mismatch: parity.json has '{}', registry expects '{}'",
                    spec.id, prow.name, spec.name
                ),
            });
        }
        if prow.domain != spec.domain {
            return Err(BatchOracleError::Json {
                path: parity_json_path.to_path_buf(),
                message: format!(
                    "row {} ('{}') domain mismatch: parity.json has {}, registry expects {}",
                    spec.id, prow.name, prow.domain, spec.domain
                ),
            });
        }
    }

    let mut row_statuses: BTreeMap<u32, BTreeSet<TraceComparisonStatus>> = BTreeMap::new();
    let mut row_sheets: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    let mut unmapped_sheets: BTreeSet<String> = BTreeSet::new();

    if let Some(rep) = report {
        for entry in &rep.entries {
            let mapped_ids = resolve_sheet_to_row_ids(&entry.sheet_id);
            if mapped_ids.is_empty() {
                unmapped_sheets.insert(entry.sheet_id.clone());
                continue;
            }
            for row_id in mapped_ids {
                if entry.status != TraceComparisonStatus::ExtraActual {
                    row_statuses.entry(row_id).or_default().insert(entry.status);
                    row_sheets
                        .entry(row_id)
                        .or_default()
                        .insert(entry.sheet_id.clone());
                }
            }
        }
    }

    let mut passed = 0_usize;
    let mut diverged = 0_usize;
    let mut missing_actual = 0_usize;
    let mut parse_errors = 0_usize;
    let mut schema_only = 0_usize;
    let mut pending = 0_usize;
    let mut covered_by_harness = 0_usize;
    let mut domain_totals: BTreeMap<u8, usize> = BTreeMap::new();
    let mut rows = Vec::with_capacity(HYPER_93_ROW_COUNT);

    for spec in HYPER_93_PARITY_REGISTRY {
        let prow = parity_by_id[&spec.id];
        *domain_totals.entry(spec.domain).or_insert(0) += 1;
        if spec.schema_only_track_h {
            schema_only += 1;
        }

        let matched_sheets: Vec<String> = row_sheets
            .remove(&spec.id)
            .map(|s| s.into_iter().collect())
            .unwrap_or_default();
        let covered = !matched_sheets.is_empty();
        if covered {
            covered_by_harness += 1;
        }

        let statuses = row_statuses.get(&spec.id);
        let audit_status = if statuses.is_some_and(|s| s.contains(&TraceComparisonStatus::Diverged))
        {
            diverged += 1;
            RowAuditStatus::Diverged
        } else if statuses.is_some_and(|s| s.contains(&TraceComparisonStatus::ParseError)) {
            parse_errors += 1;
            RowAuditStatus::ParseError
        } else if statuses.is_some_and(|s| s.contains(&TraceComparisonStatus::MissingActual)) {
            missing_actual += 1;
            RowAuditStatus::MissingActual
        } else if statuses.is_some_and(|s| s.contains(&TraceComparisonStatus::Passed)) {
            passed += 1;
            RowAuditStatus::Passed
        } else if spec.schema_only_track_h {
            RowAuditStatus::SchemaOnly
        } else {
            pending += 1;
            RowAuditStatus::Pending
        };

        rows.push(Hyper93RowAuditEntry {
            id: spec.id,
            name: spec.name.to_string(),
            domain: spec.domain,
            parity_json_status: prow.status.clone(),
            canonical_sheet_id: spec.canonical_sheet_id.to_string(),
            schema_only_track_h: spec.schema_only_track_h,
            owning_crate: spec.owning_crate.to_string(),
            owning_module: spec.owning_module.to_string(),
            audit_status,
            matched_sheets,
            covered_by_harness: covered,
        });
    }

    let mut matrix = Hyper93AuditMatrix {
        schema_version: HYPER_93_AUDIT_MATRIX_SCHEMA_VERSION,
        total: rows.len(),
        passed,
        diverged,
        missing_actual,
        parse_errors,
        schema_only,
        pending,
        covered_by_harness,
        domain_totals,
        unmapped_report_sheets: unmapped_sheets.into_iter().collect(),
        rows,
        matrix_digest: 0,
    };
    matrix.matrix_digest = matrix.compute_matrix_digest();
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_batch_oracle::{
        BatchDiffTolerance, compare_trace_maps, summarize_parity_coverage_readonly,
    };
    use crate::hyper_oracle_repair::compute_canonical_frame_digest;
    use foreplay_ir::oracle_trace::{OracleFrame, OracleTrace};

    #[test]
    fn registry_93_matches_live_parity_json_strictly_readonly() {
        assert_eq!(HYPER_93_PARITY_REGISTRY.len(), HYPER_93_ROW_COUNT);
        let parity_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/ports/hyper-gamedev-suite/parity.json");
        let bytes_before = fs::read(&parity_path).expect("read parity.json before");
        let matrix =
            build_parity_93_audit_matrix(&parity_path, None).expect("build_parity_93_audit_matrix");
        let bytes_after = fs::read(&parity_path).expect("read parity.json after");
        assert_eq!(
            bytes_before, bytes_after,
            "parity.json must stay byte-identical"
        );
        assert_eq!(matrix.total, 93);
        assert_eq!(matrix.rows.len(), 93);
        assert_eq!(matrix.rows[53].id, 54);
        assert_eq!(matrix.rows[53].name, "PowerManagment");
        assert_ne!(matrix.matrix_digest, 0);
    }

    #[test]
    fn all_wave1_to_wave4_sheets_resolve_and_multi_alias_consumed() {
        let emitted = [
            "sheet_6_hyper_fps",
            "sheet_7_combat_system",
            "sheet_8_defense_system",
            "sheet_9_attachment_system",
            "sheet_10_narrative_orchestrator",
            "sheet_4_hyper_abilities",
            "sheet_w3_s2_hyper_rpg_oracle",
            "sheet_13_lock_system",
            "sheet_14_time_weather_regions",
            "sheet_15_progression_abilities",
            "sheet_16_world_interaction",
            "sheet_17_npc_society",
            "sheet_18_exploration_media",
            "sheet_19_multiplayer_ops",
            "sheet_ai_utility_blackboard",
            "sheet_ai_perception_memory",
            "sheet_ai_companion_system",
            "sheet_ai_statetree_smartobjects",
            "sheet_ai_living_routines",
            "sheet_ai_encounter_director",
            "sheet_ai_goap_htn",
            "sheet_fps_locomotion",
            "sheet_fps_first_person_scene",
            "sheet_fps_parkour",
            "sheet_fps_wingsuit_aerial",
            "sheet_fps_weapon_rig",
            "sheet_fps_heroic_combat",
            "sheet_fps_attachments",
        ];
        for sheet in emitted {
            let ids = resolve_sheet_to_row_ids(sheet);
            assert!(!ids.is_empty(), "emitted sheet '{sheet}' must resolve");
        }
        let lock_rows = resolve_sheet_to_row_ids("sheet_13_lock_system");
        assert!(lock_rows.contains(&40) && lock_rows.contains(&41));

        // AUD-4: co-passing aliases for AttachmentSystem must both be consumed.
        let make_trace = |sid: &str| {
            let mut t = OracleTrace::new(sid, 120, 1);
            let mut f = OracleFrame::new(0, 0).with_scalar("mass", 3.5);
            f.state_digest = compute_canonical_frame_digest(&f);
            t.push_frame(f);
            t
        };
        let mut expected: BTreeMap<String, Result<OracleTrace, String>> = BTreeMap::new();
        let mut actual: BTreeMap<String, Result<OracleTrace, String>> = BTreeMap::new();
        for sid in ["sheet_9_attachment_system", "sheet_fps_attachments"] {
            let t = make_trace(sid);
            expected.insert(sid.to_string(), Ok(t.clone()));
            actual.insert(sid.to_string(), Ok(t));
        }
        let report = compare_trace_maps(&expected, &actual, BatchDiffTolerance::EXACT);
        let parity_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/ports/hyper-gamedev-suite/parity.json");
        let summary = summarize_parity_coverage_readonly(&parity_path, &report).expect("summary");
        assert!(summary.unmatched_passed_candidates.is_empty());
    }

    #[test]
    fn composite_wave4_sheets_only_credit_exercised_rows() {
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_13_lock_system"),
            vec![40, 41]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_14_time_weather_regions"),
            vec![47, 48, 49, 53]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_15_progression_abilities"),
            vec![8, 12, 25]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_16_world_interaction"),
            vec![6, 39, 46]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_17_npc_society"),
            vec![34, 35, 36, 37]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_18_exploration_media"),
            vec![24, 29, 31, 63]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_19_multiplayer_ops"),
            vec![74, 75, 79, 85]
        );
        assert_eq!(
            resolve_sheet_to_row_ids("sheet_w4_s1_multiplayer"),
            vec![74, 75, 79, 85]
        );
    }
}
